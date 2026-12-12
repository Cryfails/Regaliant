//! A draw whose pixel program exports the stencil test value (`DB_SHADER_CONTROL.STENCIL_TEST_VAL_EXPORT_ENABLE`, bit 1) and whose
//! stencil state reads a reference: whether Vulkan's `FragStencilRefEXT` (VK_EXT_shader_stencil_export) is exactly that draw.
//!
//! The register form. The two enables are AMD's (`DB_SHADER_CONTROL`: bit 1 `STENCIL_TEST_VAL_EXPORT_ENABLE`, bit 2
//! `STENCIL_OP_VAL_EXPORT_ENABLE`). AMD's own Vulkan drivers (Mesa `radv_shader_graphics.c`, LLPC `RegisterMetadataBuilder.cpp`) set
//! only bit 1 for a shader that writes `FragStencilRefEXT`, which is the one exported value Vulkan defines: so the form with bit 1 alone
//! is the one Vulkan's output maps to. The exported value sits in the stencil channel of the Z export (`rdna::translate::mem::mrtz`:
//! G of the plain export, X[23:16] of the compressed one, Mesa `ac_shader_util.c` `ac_export_mrt_z`), and the module writes it to
//! `FragStencilRefEXT` where the device offers VK_EXT_shader_stencil_export (`Modes::stencil_export`, `Spec::stencil_dropped`).
//!
//! What Vulkan does with that one value (VK_EXT_shader_stencil_export, `FragStencilRefEXT`): "will make that variable contain the new
//! stencil reference value for all samples covered by the fragment. This value will be used as the stencil reference value used in
//! stencil testing." The Vulkan reference is what the compare reads and what a REPLACE operation stores ("VK_STENCIL_OP_REPLACE sets the
//! value in the stencil buffer to reference"), so the value is the one test value of the compare and the one replace value of every
//! REPLACE. AMD reads the exported test value in the compare (bit 1) and writes the register's STENCILOPVAL for a REPLACE_OP (and 0xFF
//! for ONES), because the op value comes from the export only with bit 2. A draw with an operation that Vulkan makes a REPLACE and that
//! can run with a nonzero write mask therefore stores the exported reference where AMD stores another value: refused by name
//! (`stencil_export_replace_opval`). The ops that never store the reference (KEEP, ZERO, INCR, DECR, INVERT, the wrap forms and the
//! logic forms Vulkan makes of them) are exact, as is a compare that reads the exported value. REPLACE_TEST (AMD's store of the test value)
//! is refused with the others: no source in hand says the stored test value is the exported one.
//!
//! Second pass (covdbs2, rows 70 and 71). The Z export has one stencil channel (Mesa `ac_export_mrt_z`: G of the plain export, X[23:16] of the
//! compressed one), so with either bit set the program exports one value, and the registers say which readers take it from the export: the
//! compare reads it with bit 1 (the test value), a REPLACE_TEST store with bit 1, a REPLACE_OP store with bit 2 (the op value); every other
//! reader (a compare with bit 1 clear, a REPLACE_OP with bit 2 clear, ONES and the logic stores, which store the register-derived value) reads the
//! register. Vulkan has one reference for all of them. So per draw, over the readers that can run:
//! * every reader takes the export and none takes the register: [`Form::Keep`], the module with `FragStencilRefEXT` (one value is all of them);
//! * no reader takes the export: [`Form::Drop`], the module without the export (`Spec::stencil_dropped`, a second form where the device offers
//!   the extension: `forms::kind::STENCIL_DROP`), the reference being the register's, as it is on hardware for every such reader;
//! * both kinds of reader run: two references, which Vulkan has no output for: `stencil_export_replace_opval`.
//!
//! A device that does not offer the extension has no export in any module: [`Form::Drop`] is exact there, [`Form::Keep`] is
//! `stencil_export_unsupported`. Best evidence for the channel (named `op_value_is_stencil_channel`): Mesa's `ac_export_mrt_z` has one stencil
//! channel and RADV, LLPC and radeonsi set bit 2 beside bit 1 or alone for the program that writes it.
//!
//! Cost: nothing for a draw whose program has neither bit; for one that has bit 1 and a stencil state that reads a reference, a few ANDs
//! per face, once per draw decode.

use super::refusal;

/// `DB_SHADER_CONTROL.STENCIL_TEST_VAL_EXPORT_ENABLE`.
const TEST_VALUE_EXPORT: u32 = 1 << 1;

/// `DB_SHADER_CONTROL.STENCIL_OP_VAL_EXPORT_ENABLE`.
const OP_VALUE_EXPORT: u32 = 1 << 2;

/// The words of a draw the decision reads: DB_SHADER_CONTROL, DB_DEPTH_CONTROL (as `drawstate::stencil` takes it: the bounds bit from the
/// planes bound), DB_STENCIL_CONTROL (as `targets::stencil_control` makes it), DB_STENCILREFMASK and _BF, and whether the depth test runs.
#[derive(Clone, Copy, Debug)]
pub(super) struct Words {
    pub shader_control: u32,
    pub dctl: u32,
    pub sctl: u32,
    pub refm: u32,
    pub refm_bf: u32,
    pub z_test: bool,
}

/// The form of the pixel module a draw that tests stencil with a reference-reading state needs (see the module's second pass).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Form {
    /// The module as the program writes it: `FragStencilRefEXT` carries the exported value (the stored form on a device that offers the extension).
    Keep,
    /// The module without the stencil export (`Spec::stencil_dropped`): the reference is the register's.
    Drop,
}

/// The form a draw needs, or the refusal, of a draw that tests stencil with a reference-reading state and whose pixel program exports a stencil value.
/// `offered`: the device offers VK_EXT_shader_stencil_export (`Modes::stencil_export`).
pub(super) fn decide(w: &Words, offered: bool) -> Result<Form, &'static str> {
    let (test_export, op_export) = (w.shader_control & TEST_VALUE_EXPORT != 0, w.shader_control & OP_VALUE_EXPORT != 0);
    // The events an operation runs on, as `drawstate::face` has them: STENCILFAIL when the compare can fail, STENCILZPASS when it can pass,
    // STENCILZFAIL when it can pass and the depth test (or bounds test) can fail.
    let depth_can_fail = (w.z_test && (w.dctl >> 4) & 7 != 7) || w.dctl & (1 << 3) != 0;
    let back_on = w.dctl & (1 << 7) != 0;
    let faces = [(w.sctl & 0xFFF, w.dctl >> 8, w.refm), if back_on { ((w.sctl >> 12) & 0xFFF, w.dctl >> 20, w.refm_bf) } else { (w.sctl & 0xFFF, w.dctl >> 8, w.refm) }];
    let reach = |func: u32| [func & 7 != 7, func & 7 != 0, func & 7 != 0 && depth_can_fail];
    // Whether a reader that can run takes the exported value (true) or the register's (false).
    let (mut takes_export, mut takes_register) = (false, false);
    let mut reader = |export: bool| if export { takes_export = true } else { takes_register = true };
    for (ops, func, refm) in faces {
        let (write_mask, op_value) = ((refm >> 16) & 0xFF, refm >> 24);
        // The compare reads the reference unless it is NEVER or ALWAYS.
        if !matches!(func & 7, 0 | 7) {
            reader(test_export);
        }
        for (k, on) in reach(func).into_iter().enumerate() {
            let sel = (ops >> (4 * k)) & 0xF;
            if on && stores_reference(sel, write_mask, op_value) {
                reader(match sel {
                    3 => test_export,
                    4 => op_export,
                    _ => false,
                });
            }
        }
    }
    match (takes_export, takes_register) {
        (true, true) => Err(refusal::STENCIL_EXPORT_REPLACE_OPVAL),
        (true, false) if offered => Ok(Form::Keep),
        (true, false) => Err(refusal::STENCIL_EXPORT_UNSUPPORTED),
        (false, true) => Ok(Form::Drop),
        (false, false) => Ok(if offered { Form::Keep } else { Form::Drop }),
    }
}

/// Whether an operation selector, under a write mask, is a Vulkan REPLACE that changes some bit of the stencil value: the one operation
/// whose stored value is the reference. ONES (2: REPLACE of 0xFF, `drawstate::face`), REPLACE_TEST (3) and REPLACE_OP (4) are REPLACE
/// under the face's write mask; of the logic operations (`drawstate::logic_stencil_op`, the same cases) OR (11) is a REPLACE of 0xFF
/// under `write_mask & op_value`, and NAND (13) a REPLACE of 0xFF under the write mask when the op value has none of its bits. KEEP, ZERO,
/// INCR, DECR, INVERT, the wrap forms and the other logic forms (INVERT or ZERO) never store the reference. A write mask of 0 changes no bit.
const fn stores_reference(sel: u32, write_mask: u32, op_value: u32) -> bool {
    let vw = (op_value & 0xFF) & write_mask;
    match sel {
        2..=4 => write_mask != 0,
        11 => vw != 0,
        13 => write_mask != 0 && vw == 0,
        _ => false,
    }
}
