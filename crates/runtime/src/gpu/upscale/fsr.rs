//! Native FidelityFX 2.4.0 Vulkan upscaling parameter mapping.
use super::{MotionUnits, Projection, Quality, TemporalFrame, TemporalImage};
use ash::vk;

const HDR: u32 = 1 << 0;
const MOTION_JITTER_CANCELLATION: u32 = 1 << 2;
const DEPTH_INVERTED: u32 = 1 << 3;

pub(crate) struct Parameters<'a> {
    pub(crate) frame: &'a TemporalFrame,
    /// FfxApiUpscaleQualityMode. Query the actual provider's render resolution.
    pub(crate) quality: u32,
    pub(crate) context_flags: u32,
    pub(crate) motion_scale: [f32; 2],
    pub(crate) elapsed_ms: f32,
    pub(crate) reactive: Option<&'a TemporalImage>,
    pub(crate) transparency: Option<&'a TemporalImage>,
}

pub(super) fn prepare(
    frame: &TemporalFrame,
    quality: Quality,
) -> Result<Parameters<'_>, &'static str> {
    // The public dispatch has no subrect origins or orthographic projection
    // parameters. These would need preparation outside the provider.
    if frame.render.offset != vk::Offset2D::default()
        || frame.output.offset != vk::Offset2D::default()
    {
        return Err("native_fsr_subrect_origin_unsupported");
    }
    if frame.camera.projection != Projection::Perspective {
        return Err("native_fsr_projection_unsupported");
    }
    let mut context_flags = HDR;
    if frame.reversed_depth {
        context_flags |= DEPTH_INVERTED;
    }
    if frame.motion_convention.jittered {
        context_flags |= MOTION_JITTER_CANCELLATION;
    }
    // The real exposure image is mandatory in the shared frame. Leave
    // automatic exposure and SDK sharpening disabled.
    let quality = match quality {
        Quality::NativeAa => 0,
        Quality::Quality => 1,
        Quality::Balanced => 2,
        Quality::Performance => 3,
        Quality::UltraPerformance => 4,
    };
    Ok(Parameters {
        frame,
        quality,
        context_flags,
        motion_scale: frame
            .motion_convention
            .scale(MotionUnits::RenderPixels, frame.render.extent),
        elapsed_ms: frame.elapsed.as_secs_f32() * 1000.0,
        reactive: frame.masks.reactive.as_ref(),
        transparency: frame.masks.transparency.as_ref(),
    })
}
