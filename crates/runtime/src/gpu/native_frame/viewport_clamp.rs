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

/// The unbounded user clamp range: no representable depth is moved.
pub(super) fn unbounded() -> [u32; 2] {
    [(-f32::MAX).to_bits(), f32::MAX.to_bits()]
}

/// The clamp of a draw. `base` is `clip_volume`'s (clamp, clip) and `base_range` `clamp_range`'s; `depth_consumed` whether the depth test runs
/// (`DsFacts::z_test`); `float_depth` whether the depth attachment is a 32-bit float (`range_free` of the draw). The device facts
/// (VK_EXT_depth_clamp_control, depth_clamp, depth_clip, VK_EXT_depth_range_unrestricted) are the offer check of the emitted state (`emit.rs`
/// `validate_into`: `state_feature_disabled`, `dynamic.state.depth_clamp_range`), which names the stop when the device lacks the state this gives.
///
/// * DISABLE_VIEWPORT_CLAMP clear: `base` (the console clamps to [ZMIN, ZMAX]; `clip_volume` and `clamp_range` carry that for the Z clip disables,
///   and the ordinary draw's [ZMIN, ZMAX] is the viewport's range: unchanged, the draws of every save).
/// * set (no clamp): the same state as clear when the depth cannot leave the viewport's range (both Z clip disables clear and no depth export)
///   or is not consumed; else, for a float depth, the clamp on with the unbounded range (no representable depth is moved, the PS5's no-clamp
///   result); for a fixed-point depth `depth_clip_off_clamp_off` (no source gives the console's result).
pub(super) fn decide(
    clip: u32, render_override: u32, shader_control: u32, base: (bool, bool), base_range: Option<[u32; 2]>, depth_consumed: bool, float_depth: bool,
) -> Result<ClampForm, &'static str> {
    let same = ClampForm { clamp: base.0, clip: base.1, range: base_range, changed: false };
    if render_override & DISABLE_VIEWPORT_CLAMP == 0 || !depth_consumed {
        return Ok(same);
    }
    let can_leave = clip & ZCLIP_DISABLES != 0 || shader_control & Z_EXPORT_ENABLE != 0;
    if !can_leave {
        return Ok(same);
    }
    if float_depth {
        Ok(ClampForm { clamp: true, clip: base.1, range: Some(unbounded()), changed: true })
    } else {
        Err(refusal::CLAMP_OFF)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ZERO: u32 = 0;
    const ONE: u32 = 0x3F80_0000;
    const OPEN: u32 = 3 << 26;
    /// `clip_volume`'s answer for a clip word: (clamp, clip).
    fn base(clip: u32) -> (bool, bool) {
        if clip & ZCLIP_DISABLES == 0 { (false, true) } else { (true, false) }
    }
    fn run(clip: u32, over: u32, shader: u32, consumed: bool, float: bool) -> Result<ClampForm, &'static str> {
        decide(clip, over, shader, base(clip), None, consumed, float)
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
        let _ = (ZERO, ONE);
    }

    #[test]
    fn clamp_off_fixed_point_refused() {
        // A fixed-point depth that can leave [0, 1] with the clamp off: no source gives the console's result.
        for (clip, shader) in [(OPEN, 0), (0, Z_EXPORT_ENABLE)] {
            assert_eq!(run(clip, DISABLE_VIEWPORT_CLAMP, shader, true, false), Err(refusal::CLAMP_OFF));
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
    fn clamp_on_ordinary_draw_state_unchanged() {
        // Must change nothing: the clamp bit clear gives `clip_volume`'s and `clamp_range`'s state for every clip word, program word and depth format.
        let range = Some([ZERO, 0x3F00_0000]);
        for clip in [0, 1 << 26, OPEN] {
            for shader in [0u32, 0x1, 0x10, 0x50, 0x52, 0x810, 0x1410, 0x20600] {
                for consumed in [false, true] {
                    for float in [false, true] {
                        let f = decide(clip, 0, shader, base(clip), range, consumed, float).unwrap();
                        assert_eq!((f.clamp, f.clip, f.range, f.changed), (base(clip).0, base(clip).1, range, false), "clip {clip:#x} shader {shader:#x}");
                    }
                }
            }
        }
    }
}
