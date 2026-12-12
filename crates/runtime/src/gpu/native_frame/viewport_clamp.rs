//! The depth clamp of a draw beyond what the Z clip disables say (piece covdbs, rows 32 and the two value-0 cases of the same register):
//! DB_RENDER_OVERRIDE.DISABLE_VIEWPORT_CLAMP (bit 16), DB_SHADER_CONTROL.Z_EXPORT_ENABLE (bit 0) and PA_SC_VPORT_ZMIN_0 and ZMAX_0.
//!
//! `drawstate::clip_volume` gives the clamp, clip and discard states from PA_CL_CLIP_CNTL alone (the Z clip disables); this takes what
//! the draw does with its depth and returns the clamp state the PS5 gives for DISABLE_VIEWPORT_CLAMP set. Sources:
//! * PAL `gfx9GraphicsPipeline.cpp` (coverage public `r6c`): the viewport clamp acts on the exported depth (Z_EXPORT_ENABLE) beside the rasterized one.
//! * RADV `radv_cmd_buffer.c` `radv_emit_viewport`: `disable_viewport_clamp` is Vulkan's "no depth clamp" and is dropped (the viewport clamp
//!   stays on, to [0, 1]) when the depth attachment is not float or VK_EXT_depth_range_unrestricted is not enabled: a fixed-point depth cannot
//!   hold a value outside [0, 1], so no source gives the console's result for it with the clamp off.
//! * Vulkan, Fragment Operations (`fragops.txt`, coverage public `vulkan-spec-r18`): without depth clamping, a fragment depth outside
//!   [zmin, zmax] of the viewport is poison unless depthClampZeroOne-class guarantees hold; with `depthClampEnable` it is clamped to
//!   [zmin, zmax], or to the range VK_EXT_depth_clamp_control's `USER_DEFINED_RANGE` names.
//!
//! The native states: clamp off with depth clip on is exact only while the depth cannot leave the viewport's range; a clamp whose range is the
//! unbounded user range [-f32::MAX, f32::MAX] changes no depth that is representable (the PS5's clamp-off result) and is defined in Vulkan; the
//! console's clamp to [ZMIN, ZMAX] is `depthClampEnable` with that range. Per draw: a few compares; the f32 range only for a draw with the clamp
//! off, a depth export, or a ZMIN and ZMAX that do not contain the viewport range, and a depth test.

use super::drawstate::refusal;

/// DB_RENDER_OVERRIDE.DISABLE_VIEWPORT_CLAMP.
pub(super) const DISABLE_VIEWPORT_CLAMP: u32 = 1 << 16;
/// DB_SHADER_CONTROL.Z_EXPORT_ENABLE.
pub(super) const Z_EXPORT_ENABLE: u32 = 1;
/// PA_CL_CLIP_CNTL.ZCLIP_NEAR_DISABLE and ZCLIP_FAR_DISABLE.
const ZCLIP_DISABLES: u32 = 3 << 26;

/// The depth clamp and clip of a draw (Vulkan `depthClampEnable`, `depthClipEnable`, the clamp range of VK_EXT_depth_clamp_control).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ClampForm {
    pub clamp: bool,
    pub clip: bool,
    pub range: Option<[u32; 2]>,
    /// This rule gave a state other than `clip_volume`'s and `clamp_range`'s.
    pub changed: bool,
}

/// The draw's PA_SC_VPORT_ZMIN_0 and ZMAX_0 words for `decide`: the registers' values where the stream wrote both (the driver programs them with the
/// pipeline), else the viewport's own depth words, which clamp nothing (a register never written holds no value of the draw's: no claim is made of it).
pub(super) fn zmin_zmax(regs: &super::regs::Regs, viewport_depth: [u32; 2]) -> [u32; 2] {
    if regs.proven_addr(0x282D0) && regs.proven_addr(0x282D4) {
        [super::targets::ctx(regs, 0x282D0), super::targets::ctx(regs, 0x282D4)]
    } else {
        viewport_depth
    }
}

/// The unbounded user clamp range: no representable depth is moved.
pub(super) fn unbounded() -> [u32; 2] {
    [(-f32::MAX).to_bits(), f32::MAX.to_bits()]
}

/// The clamp of a draw. `base` is `clip_volume`'s (clamp, clip) and `base_range` `clamp_range`'s; `depth_consumed` whether the depth test runs
/// (`DsFacts::z_test`); `float_depth` whether the depth attachment is a 32-bit float (`range_free` of the draw); `zmin_zmax` the draw's PA_SC_VPORT_ZMIN_0
/// and ZMAX_0 words and `viewport_depth` the viewport's two depth words (`viewport` 4 and 5). The device facts
/// (VK_EXT_depth_clamp_control, depth_clamp, depth_clip, VK_EXT_depth_range_unrestricted) are the offer check of the emitted state (`emit.rs`
/// `validate_into`: `state_feature_disabled`, `dynamic.state.depth_clamp_range`), which names the stop when the device lacks the state this gives.
///
/// * DISABLE_VIEWPORT_CLAMP clear (value 0, covdbs2 second pass): the console clamps the depth to [ZMIN, ZMAX]. With a Z clip disable set `base` and
///   `base_range` carry that. With the clip on, the rasterized depth is already inside the viewport's range, so the clamp changes a depth only when
///   the program exports the depth (PAL: the clamp acts on the exported depth, Z_EXPORT_ENABLE) or ZMIN and ZMAX are narrower than the viewport's
///   range: the clamp is then on with the range [ZMIN, ZMAX] (`range` None when that is the viewport's own) and the clip as `clip_volume` says
///   (Vulkan, Fragment Operations: without clamping an exported depth outside the range is poison). The ordinary draw (clip on, no export, ZMIN and
///   ZMAX the viewport's) keeps `base`, the draws of every save. ZMIN above ZMAX is `depth_clamp_range_differs`, as in `clip_volume`.
/// * set (no clamp): the same state as clear when the depth cannot leave the viewport's range (both Z clip disables clear and no depth export)
///   or is not consumed; else, for a float depth, the clamp on with the unbounded range (no representable depth is moved, the PS5's no-clamp
///   result); for a fixed-point depth the clamp on with the range [0, 1], the only values the format holds (best evidence, named
///   `fixed_depth_holds_unit_range`: RADV `radv_emit_viewport` keeps the clamp to [0, 1] for a non-float depth, and Vulkan, Fragment Operations,
///   depthClampZeroOne: "Otherwise, zf is clamped to the range [0, 1]").
pub(super) fn decide(
    clip: u32, render_override: u32, shader_control: u32, base: (bool, bool), base_range: Option<[u32; 2]>, depth_consumed: bool, float_depth: bool,
    zmin_zmax: [u32; 2], viewport_depth: [u32; 2],
) -> Result<ClampForm, &'static str> {
    let same = ClampForm { clamp: base.0, clip: base.1, range: base_range, changed: false };
    if !depth_consumed {
        return Ok(same);
    }
    let export = shader_control & Z_EXPORT_ENABLE != 0;
    let can_leave = clip & ZCLIP_DISABLES != 0 || export;
    if render_override & DISABLE_VIEWPORT_CLAMP == 0 {
        if clip & ZCLIP_DISABLES != 0 {
            return Ok(same);
        }
        let [zmin, zmax] = zmin_zmax.map(f32::from_bits);
        let [a, b] = viewport_depth.map(f32::from_bits);
        let (lo, hi) = (a.min(b), a.max(b));
        let narrower = zmin > lo || zmax < hi;
        if !export && !narrower {
            return Ok(same);
        }
        if !(zmin <= zmax) {
            return Err(refusal::CLAMP_RANGE);
        }
        let own = (zmin, zmax) == (lo, hi);
        return Ok(ClampForm { clamp: true, clip: base.1, range: (!own).then_some(zmin_zmax), changed: true });
    }
    if !can_leave {
        return Ok(same);
    }
    let range = if float_depth { unbounded() } else { [0f32.to_bits(), 1f32.to_bits()] };
    Ok(ClampForm { clamp: true, clip: base.1, range: Some(range), changed: true })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ZERO: u32 = 0;
    const ONE: u32 = 0x3F80_0000;
    const HALF: u32 = 0x3F00_0000;
    const OPEN: u32 = 3 << 26;
    /// `clip_volume`'s answer for a clip word: (clamp, clip).
    fn base(clip: u32) -> (bool, bool) {
        if clip & ZCLIP_DISABLES == 0 { (false, true) } else { (true, false) }
    }
    /// The draw with ZMIN and ZMAX the viewport's range [0, 1].
    fn run(clip: u32, over: u32, shader: u32, consumed: bool, float: bool) -> Result<ClampForm, &'static str> {
        decide(clip, over, shader, base(clip), None, consumed, float, [ZERO, ONE], [ZERO, ONE])
    }

    #[test]
    fn clamp_off_float_unrestricted_is_unbounded_user_range() {
        // Row 32, value 1: a ZCLIP disable set, or a depth export, with a float depth that is tested: the clamp on, no representable depth moved.
        for (clip, shader) in [(OPEN, 0), (1 << 26, 0), (1 << 27, 0), (0, Z_EXPORT_ENABLE), (OPEN, Z_EXPORT_ENABLE)] {
            let f = run(clip, DISABLE_VIEWPORT_CLAMP, shader, true, true).unwrap();
            assert_eq!((f.clamp, f.clip, f.range, f.changed), (true, base(clip).1, Some(unbounded()), true), "clip {clip:#x} shader {shader:#x}");
        }
        assert_eq!(f32::from_bits(unbounded()[0]), -f32::MAX);
        assert_eq!(f32::from_bits(unbounded()[1]), f32::MAX);
    }

    #[test]
    fn clamp_off_fixed_point_clamps_to_the_unit_range() {
        // Row 32 (covdbs2): a fixed-point depth that can leave [0, 1] with the clamp off holds only [0, 1]: the clamp on with that range, best evidence named.
        for (clip, shader) in [(OPEN, 0), (1 << 26, 0), (0, Z_EXPORT_ENABLE), (OPEN, Z_EXPORT_ENABLE)] {
            let f = run(clip, DISABLE_VIEWPORT_CLAMP, shader, true, false).unwrap();
            assert_eq!((f.clamp, f.clip, f.range, f.changed), (true, base(clip).1, Some([ZERO, ONE]), true), "clip {clip:#x} shader {shader:#x}");
        }
    }

    #[test]
    fn clamp_off_clip_on_no_export_unchanged() {
        // The clip keeps the depth in [n, f] and nothing exports it, or the depth is not consumed: the same state as the clamp on.
        for float in [true, false] {
            let a = run(0, DISABLE_VIEWPORT_CLAMP, 0, true, float).unwrap();
            let b = run(0, 0, 0, true, float).unwrap();
            assert_eq!(a, b);
            assert_eq!((a.clamp, a.clip, a.changed), (false, true, false));
            for (clip, shader) in [(OPEN, 0), (0, Z_EXPORT_ENABLE)] {
                let f = run(clip, DISABLE_VIEWPORT_CLAMP, shader, false, float).unwrap();
                assert_eq!(f, run(clip, 0, shader, false, float).unwrap(), "depth not consumed");
            }
        }
    }

    #[test]
    fn value_zero_gaps_depth_export_and_narrow_zmin_zmax_clamp_to_the_range() {
        // Value 0 with the clip on: a depth export clamps to [ZMIN, ZMAX]; a narrower ZMIN and ZMAX clamp too; the viewport's own range is `None`.
        for float in [true, false] {
            let f = run(0, 0, Z_EXPORT_ENABLE, true, float).unwrap();
            assert_eq!((f.clamp, f.clip, f.range, f.changed), (true, true, None, true), "export, own range, float {float}");
            let f = decide(0, 0, 0, base(0), None, true, float, [ZERO, HALF], [ZERO, ONE]).unwrap();
            assert_eq!((f.clamp, f.clip, f.range, f.changed), (true, true, Some([ZERO, HALF]), true), "narrow ZMAX, float {float}");
            let f = decide(0, 0, Z_EXPORT_ENABLE, base(0), None, true, float, [HALF, ONE], [ONE, ZERO]).unwrap();
            assert_eq!((f.clamp, f.range), (true, Some([HALF, ONE])), "narrow ZMIN, reversed viewport words, float {float}");
            // ZMIN and ZMAX wider than the viewport's range clamp nothing the clip leaves: unchanged without an export.
            let f = decide(0, 0, 0, base(0), None, true, float, [ZERO, 0x4000_0000], [ZERO, HALF]).unwrap();
            assert_eq!((f.clamp, f.changed), (false, false), "wider range, float {float}");
            // Unordered ZMIN and ZMAX where the clamp acts: refused as `clip_volume` refuses them.
            assert_eq!(decide(0, 0, Z_EXPORT_ENABLE, base(0), None, true, float, [ONE, ZERO], [ZERO, ONE]), Err(refusal::CLAMP_RANGE));
            // A Z clip disable set: `clip_volume`'s clamp and `clamp_range` stand.
            let f = decide(OPEN, 0, Z_EXPORT_ENABLE, base(OPEN), Some([ZERO, HALF]), true, float, [ZERO, HALF], [ZERO, ONE]).unwrap();
            assert_eq!((f.clamp, f.clip, f.range, f.changed), (true, false, Some([ZERO, HALF]), false));
        }
    }

    #[test]
    fn zmin_zmax_unwritten_claim_nothing_and_written_are_the_registers() {
        use super::super::regs::{Regs, Space};
        let mut r = Regs::unwritten();
        assert_eq!(zmin_zmax(&r, [ZERO, ONE]), [ZERO, ONE], "never written: the viewport's own range");
        r.set(Space::Ctx, (0x282D0 - 0x28000) / 4, ZERO);
        assert_eq!(zmin_zmax(&r, [ZERO, ONE]), [ZERO, ONE], "one of the two written: still no claim");
        r.set(Space::Ctx, (0x282D4 - 0x28000) / 4, HALF);
        assert_eq!(zmin_zmax(&r, [ZERO, ONE]), [ZERO, HALF], "both written: the registers");
    }

    #[test]
    fn clamp_on_ordinary_draw_state_unchanged() {
        // Must change nothing: the clamp bit clear, the clip on or off and no depth export gives `clip_volume`'s and `clamp_range`'s state for every
        // clip word, program word without the export and depth format, whatever ZMIN and ZMAX hold that contains the viewport's range.
        let range = Some([ZERO, HALF]);
        for clip in [0, 1 << 26, OPEN] {
            for shader in [0u32, 0x10, 0x50, 0x52, 0x810, 0x1410, 0x20600] {
                for consumed in [false, true] {
                    for float in [false, true] {
                        let f = decide(clip, 0, shader, base(clip), range, consumed, float, [ZERO, ONE], [ZERO, ONE]).unwrap();
                        assert_eq!((f.clamp, f.clip, f.range, f.changed), (base(clip).0, base(clip).1, range, false), "clip {clip:#x} shader {shader:#x}");
                    }
                }
            }
        }
        // With an export and a Z clip disable the console's own clamp is `base`.
        for float in [false, true] {
            let f = decide(OPEN, 0, Z_EXPORT_ENABLE, base(OPEN), range, true, float, [ZERO, ONE], [ZERO, ONE]).unwrap();
            assert_eq!((f.clamp, f.clip, f.range, f.changed), (true, false, range, false));
        }
    }
}
