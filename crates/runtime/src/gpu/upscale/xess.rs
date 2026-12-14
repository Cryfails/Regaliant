//! Native XeSS-SR 3.0.2 Vulkan parameter mapping.
use super::{MotionUnits, Quality, TemporalFrame, TemporalImage};

const INVERTED_DEPTH: u32 = 1 << 1;
const EXPOSURE_TEXTURE: u32 = 1 << 2;
const RESPONSIVE_MASK: u32 = 1 << 3;
const JITTERED_MOTION: u32 = 1 << 7;

pub(crate) struct Parameters<'a> {
    pub(crate) frame: &'a TemporalFrame,
    /// xess_quality_settings_t. Query xessGetOptimalInputResolution.
    pub(crate) quality: u32,
    pub(crate) init_flags: u32,
    pub(crate) velocity_scale: [f32; 2],
    pub(crate) responsive_mask: Option<&'a TemporalImage>,
}

pub(super) fn prepare(
    frame: &TemporalFrame,
    quality: Quality,
) -> Result<Parameters<'_>, &'static str> {
    if !frame.jitter_pixels.iter().all(|x| (-0.5..=0.5).contains(x)) {
        return Err("native_xess_jitter_out_of_range");
    }
    let responsive_mask = frame.masks.responsive.as_ref();
    // Keep motion in render-resolution pixels. Depth is required for this
    // path. Use the provided exposure texture and the SDK's HDR path.
    let mut init_flags = EXPOSURE_TEXTURE;
    if frame.reversed_depth {
        init_flags |= INVERTED_DEPTH;
    }
    if frame.motion_convention.jittered {
        init_flags |= JITTERED_MOTION;
    }
    if responsive_mask.is_some() {
        init_flags |= RESPONSIVE_MASK;
    }
    let quality = match quality {
        Quality::NativeAa => 106,
        Quality::Quality => 103,
        Quality::Balanced => 102,
        Quality::Performance => 101,
        Quality::UltraPerformance => 100,
    };
    Ok(Parameters {
        frame,
        quality,
        init_flags,
        responsive_mask,
        velocity_scale: frame
            .motion_convention
            .scale(MotionUnits::RenderPixels, frame.render.extent),
    })
}
