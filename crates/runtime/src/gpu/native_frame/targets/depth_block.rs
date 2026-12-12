//! The depth block's control registers (piece covdbs): the rules for DB_RENDER_CONTROL's copy parameters, DB_RENDER_OVERRIDE's colour kill and
//! forced hierarchical tests, DB_RENDER_OVERRIDE2's separate hierarchical functions, DB_DFSM_CONTROL's punch-out mode and the depth-result colour
//! write bits of DB_DEPTH_CONTROL. Every rule is a few bit tests on words the draw decode already reads; nothing here reaches the device.
//!
//! Sources: Mesa `gfx103.json` types DB_RENDER_CONTROL, DB_RENDER_OVERRIDE, DB_RENDER_OVERRIDE2, DB_DFSM_CONTROL and DB_DEPTH_CONTROL (field
//! names, bit positions and the enums ForceControl, ZLimitSumm, CompareFrag, DB_DFSM_CONTROL__PUNCHOUT_MODE); AMD `gc_10_3_0_sh_mask.h`
//! (the same bit positions); PAL `gfx9GraphicsPipeline.cpp` `PsAllowsPunchout` (the punch-out is a culling of the pixel stage the depth block does
//! beside EXEC_ON_HIER_FAIL, EXEC_ON_NOOP and Z_ORDER); Vulkan, Fragment Operations (`fragops.txt`): the per-fragment tests "adhere to rasterization order"
//! and a fragment that fails a test is discarded.

use super::refusal;

/// DB_RENDER_CONTROL.DEPTH_COPY (bit 2) and STENCIL_COPY (bit 3).
pub(super) const COPY_BITS: u32 = 0xC;
/// DB_RENDER_CONTROL.COPY_CENTROID (bit 7) and COPY_SAMPLE (bits 11:8): the centroid and sample a copy reads. Read only by a copy
/// (Mesa `gfx103.json` field names; radeonsi sets them beside DEPTH_COPY and STENCIL_COPY), so with both copy bits clear they name nothing.
pub(super) const COPY_PARAMS: u32 = 0xF80;
/// DB_RENDER_CONTROL.DECOMPRESS_ENABLE (bit 12): an in-place decompress of the plane's HTILE, which a native plane does not have.
pub(super) const DECOMPRESS: u32 = 0x1000;

/// The DB_RENDER_CONTROL bits a draw with a plane bound passes, given `base` (the bits that pass whatever the copy bits say): the copy
/// parameters pass with both copy bits clear. A pure mask, two compares.
#[inline]
pub(super) fn render_control_allowed(db: u32, base: u32) -> u32 {
    if db & COPY_BITS == 0 { base | COPY_PARAMS } else { base }
}

/// Whether the draw's colour is killed (the covdbs rule for rows ctx-0038 and ctx-0478): DB_RENDER_OVERRIDE.FORCE_COLOR_KILL (bit 10), or
/// DB_DEPTH_CONTROL.DISABLE_COLOR_WRITES_ON_DEPTH_PASS (bit 31) with ENABLE_COLOR_WRITES_ON_DEPTH_FAIL (bit 30) clear while a test can fail:
/// a fragment that passes writes no colour by bit 31, and one that fails writes none by default (Vulkan, Fragment Operations: a fragment that
/// fails a test is discarded), so no fragment writes colour. The PS5's result is that every slot's write mask is 0, the path a zero
/// CB_TARGET_MASK nibble takes (`ColorSelect::of`). `tests_can_fail` is asked only for the second form.
#[inline]
pub(super) fn color_killed(dctl: u32, over: u32, tests_can_fail: impl FnOnce() -> bool) -> bool {
    over & (1 << 10) != 0 || (dctl >> 30 == 2 && tests_can_fail())
}

/// DB_DEPTH_CONTROL.ENABLE_COLOR_WRITES_ON_DEPTH_FAIL (bit 30) with a test that can fail: a fragment that fails writes colour (alone, or with
/// DISABLE_COLOR_WRITES_ON_DEPTH_PASS, only the failing ones): Vulkan discards a fragment that fails a test, so no state has that form.
#[inline]
pub(super) fn color_on_fail(dctl: u32, tests_can_fail: bool) -> bool {
    tests_can_fail && dctl & (1 << 30) != 0
}

/// DB_DFSM_CONTROL.PUNCHOUT_MODE (bits 1:0): AUTO (0) and FORCE_OFF (2, what RADV writes) leave the pixel stage launched for every fragment the tests
/// pass; FORCE_ON (1) forces the depth block to cull pixel-stage launches by a rule no source gives, and RESERVED (3) is undefined.
#[inline]
pub(super) fn dfsm_punchout_forced(word: u32) -> bool {
    matches!(word & 3, 1 | 3)
}

const FORCE_ENABLE: u32 = 1;
const FORCE_RESERVED: u32 = 3;

/// The hierarchical-test overrides that have no form (`db_hier_force_unmodeled`, `db_hier_func_separate`), for a draw with a depth or stencil plane
/// bound. DB_RENDER_OVERRIDE FORCE_HIZ_ENABLE (bits 1:0), FORCE_HIS_ENABLE0 (3:2), FORCE_HIS_ENABLE1 (5:4) and FORCE_FULL_Z_RANGE (14:13) are enum
/// ForceControl (0 FORCE_OFF, 1 FORCE_ENABLE, 2 FORCE_DISABLE, 3 FORCE_RESERVED). A disabled or off accelerator, and an enabled one that tests the
/// values the per-pixel test tests, give the same fragments; FORCE_ENABLE of the hierarchical depth or stencil test beside a program that exports the
/// depth (DB_SHADER_CONTROL bit 0) or the stencil value (bits 1, 2) tests interpolated values the export replaces, and FORCE_RESERVED is undefined.
/// DB_RENDER_OVERRIDE2.SEPARATE_HIZS_FUNC_ENABLE (bit 11) gives the hierarchical tests a compare function of their own (HIZ_ZFUNC 14:12,
/// HIS_SFUNC_FF 17:15, HIS_SFUNC_BF 20:18, enum CompareFrag as ZFUNC 6:4, STENCILFUNC 10:8 and STENCILFUNC_BF 22:20): a function that differs from
/// the per-pixel one, for a test that runs, is a second test the native draw does not make. Equal functions are the same test.
pub(super) fn hier_refusal(over: u32, over2: u32, shader: u32, dctl: u32, z_test: bool, s_test: bool) -> Option<&'static str> {
    let exports_z = shader & 1 != 0;
    let exports_s = shader & 6 != 0;
    let fields = [((over, 0), exports_z), ((over, 2), exports_s), ((over, 4), exports_s), ((over >> 13, 0), false)];
    for ((word, lo), exports) in fields {
        let value = (word >> lo) & 3;
        if value == FORCE_RESERVED || (value == FORCE_ENABLE && exports) {
            return Some(refusal::DB_HIER_FORCE_UNMODELED);
        }
    }
    if over2 & (1 << 11) != 0 {
        let differs = |own: u32, per_pixel: u32| own & 7 != per_pixel & 7;
        if (z_test && differs(over2 >> 12, dctl >> 4))
            || (s_test && (differs(over2 >> 15, dctl >> 8) || differs(over2 >> 18, dctl >> 20)))
        {
            return Some(refusal::DB_HIER_FUNC_SEPARATE);
        }
    }
    None
}
