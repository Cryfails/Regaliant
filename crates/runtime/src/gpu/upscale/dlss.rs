//! Native Streamline 2.14.16 SR/DLAA parameter mapping.
use super::{Matrix, MotionUnits, Quality, TemporalFrame, TemporalImage};

pub(crate) struct Parameters<'a> {
    pub(crate) frame: &'a TemporalFrame,
    /// sl::DLSSMode. Query slDLSSGetOptimalSettings for this mode and output.
    pub(crate) mode: u32,
    pub(crate) motion_scale: [f32; 2],
    pub(crate) clip_to_prev_clip: Option<Matrix>,
    pub(crate) prev_clip_to_clip: Option<Matrix>,
    pub(crate) bias_current_color: Option<&'a TemporalImage>,
}

pub(super) fn prepare(
    frame: &TemporalFrame,
    quality: Quality,
) -> Result<Parameters<'_>, &'static str> {
    let mode = match quality {
        Quality::NativeAa => 6,
        Quality::Quality => 3,
        Quality::Balanced => 2,
        Quality::Performance => 1,
        Quality::UltraPerformance => 4,
    };
    let current = &frame.camera.current;
    let previous = frame.camera.previous.as_ref();
    // Common Constants require row-major, unjittered transforms. Missing
    // previous-camera evidence stays absent on a reset frame.
    let reproject = |from: &super::CameraSample, to: &super::CameraSample| {
        mul(
            mul(mul(from.clip_to_view, from.view_to_world), to.world_to_view),
            to.view_to_clip,
        )
    };
    let clip_to_prev_clip = previous.map(|prev| reproject(current, prev));
    let prev_clip_to_clip = previous.map(|prev| reproject(prev, current));
    if [clip_to_prev_clip, prev_clip_to_clip]
        .iter()
        .flatten()
        .any(|matrix| !matrix.iter().flatten().all(|v| v.is_finite()))
    {
        return Err("native_dlss_reprojection_invalid");
    }
    Ok(Parameters {
        frame,
        mode,
        motion_scale: frame
            .motion_convention
            .scale(MotionUnits::ScreenFraction, frame.render.extent),
        clip_to_prev_clip,
        prev_clip_to_clip,
        bias_current_color: frame.masks.bias_current_color.as_ref(),
    })
}

fn mul(left: Matrix, right: Matrix) -> Matrix {
    std::array::from_fn(|row| {
        std::array::from_fn(|col| (0..4).map(|i| left[row][i] * right[i][col]).sum())
    })
}
