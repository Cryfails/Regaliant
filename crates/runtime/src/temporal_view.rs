//! Read-only camera inputs for the native temporal pass. The title hook records
//! construction, the constant uploader proves where the bytes went, and the
//! dispatch supplies the precise reaching version and rendered-view identity.
#![allow(
    dead_code,
    reason = "The native constant uploader and temporal dispatch are wired by their owners"
)]

use crate::gpu::native_frame::compute::At;
use parking_lot::Mutex;
use std::{collections::VecDeque, sync::LazyLock};

/// Columns of the title's projection, in clip x, y, z, w order.
pub(crate) type Projection = [[f32; 4]; 4];

/// The CPU-side source of one camera's render constants. The frame counter is
/// the title's, scoped to its frame object. Presentation counts have no role.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CameraSource {
    pub view: u64,
    pub frame_object: u64,
    pub frame_counter: u32,
    pub projection: u64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CameraRead {
    pub source: CameraSource,
    pub projection: Projection,
    pub clip_jitter: [f32; 2],
}

/// The destination of the proven CPU copy, in the native resource ledger's
/// terms. Carry this across further copies by proven provenance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ConstantVersion {
    pub address: u64,
    pub allocation_generation: u64,
    pub write_version: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DispatchIdentity {
    pub rendered_frame: u64,
    pub view: u64,
    pub at: At,
}

/// Raster-space size of the active viewport. `clip_y_down` describes whether
/// increasing clip y moves down in that viewport's image.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Viewport {
    pub width: f32,
    pub height: f32,
    pub clip_y_down: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CameraLens {
    pub near: f64,
    /// Positive infinity represents a projection with no finite far plane.
    pub far: f64,
    /// Vertical field of view in radians. Orthographic cameras have no angle.
    pub vertical_fov: Option<f64>,
    pub reverse_depth: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TemporalView {
    pub dispatch: DispatchIdentity,
    pub constants: ConstantVersion,
    pub source: CameraSource,
    pub unjittered_projection: Projection,
    pub applied_projection: Projection,
    pub lens: CameraLens,
    /// Offset in render pixels, positive right and down.
    pub jitter_pixels: [f64; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    CameraUncaptured,
    CameraCopyMismatch,
    ConstantVersionMismatch,
    ProjectionUnread,
    ViewportUnread,
    JitterMismatch,
}

impl Refusal {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::CameraUncaptured => "temporal_camera_uncaptured",
            Self::CameraCopyMismatch => "temporal_camera_copy_mismatch",
            Self::ConstantVersionMismatch => "temporal_camera_constant_version_mismatch",
            Self::ProjectionUnread => "temporal_camera_projection_unread",
            Self::ViewportUnread => "temporal_camera_viewport_unread",
            Self::JitterMismatch => "temporal_camera_jitter_mismatch",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CopiedCamera {
    camera: CameraRead,
    constants: ConstantVersion,
}

impl CopiedCamera {
    /// Call with the projection and viewport used by this pass, and the
    /// version of its camera constants resolved by the reader for this command.
    pub(crate) fn for_dispatch(
        self,
        dispatch: DispatchIdentity,
        reached: ConstantVersion,
        applied_projection: Projection,
        viewport: Viewport,
    ) -> Result<TemporalView, Refusal> {
        if self.constants != reached {
            return Err(Refusal::ConstantVersionMismatch);
        }
        let lens = projection_lens(&self.camera.projection)?;
        let (width, height) = (f64::from(viewport.width), f64::from(viewport.height));
        if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
            return Err(Refusal::ViewportUnread);
        }
        let y = if viewport.clip_y_down {
            height
        } else {
            -height
        };
        let jitter_pixels = crate::jitter::projection_pixels(
            &self.camera.projection,
            &applied_projection,
            self.camera.clip_jitter,
            [width * 0.5, y * 0.5],
        )
        .ok_or(Refusal::JitterMismatch)?;
        Ok(TemporalView {
            dispatch,
            constants: reached,
            source: self.camera.source,
            unjittered_projection: self.camera.projection,
            applied_projection,
            lens,
            jitter_pixels,
        })
    }
}

/// The two projection forms used by the title's builders. Perspective
/// supports either direction of view z and off-center frusta. The title's
/// orthographic builder uses positive view z. Both use NDC depth [0, 1].
fn projection_lens(p: &Projection) -> Result<CameraLens, Refusal> {
    if !p.iter().flatten().all(|v| v.is_finite())
        || p[0][0] == 0.0
        || p[1][1] == 0.0
        || p[0][1..] != [0.0; 3]
        || p[1][0] != 0.0
        || p[1][2..] != [0.0; 2]
    {
        return Err(Refusal::ProjectionUnread);
    }
    let depth_scale = f64::from(p[2][2]);
    let depth_bias = f64::from(p[3][2]);
    let (wz, w_bias) = (f64::from(p[2][3]), f64::from(p[3][3]));
    let (z0, z1, vertical_fov) = if w_bias == 0.0
        && wz != 0.0
        && p[3][0] == 0.0
        && p[3][1] == 0.0
        && depth_bias != 0.0
    {
        // ndc_z = (a * distance + b) / distance.
        let a = depth_scale / wz;
        let b = depth_bias / wz.abs();
        let distance = |depth: f64| {
            let denom = depth - a;
            if denom == 0.0 {
                f64::INFINITY
            } else {
                b / denom
            }
        };
        let scale_y = f64::from(p[1][1]).abs() / wz.abs();
        let center_y = f64::from(p[2][1]) / wz;
        let fov = ((1.0 - center_y) / scale_y).atan() - ((-1.0 - center_y) / scale_y).atan();
        if fov <= 0.0 {
            return Err(Refusal::ProjectionUnread);
        }
        (distance(0.0), distance(1.0), Some(fov))
    } else if wz == 0.0 && w_bias > 0.0 && p[2][0] == 0.0 && p[2][1] == 0.0 && depth_scale != 0.0 {
        (
            -depth_bias / depth_scale,
            (w_bias - depth_bias) / depth_scale,
            None,
        )
    } else {
        return Err(Refusal::ProjectionUnread);
    };
    let reverse_depth = z1 < z0;
    let (near, far) = if reverse_depth { (z1, z0) } else { (z0, z1) };
    if !near.is_finite() || near < 0.0 || far <= near || (vertical_fov.is_some() && near == 0.0) {
        return Err(Refusal::ProjectionUnread);
    }
    Ok(CameraLens {
        near,
        far,
        vertical_fov,
        reverse_depth,
    })
}

const MAX_CAPTURES: usize = 128;
static CAPTURES: LazyLock<Mutex<Captures>> = LazyLock::new(|| Mutex::new(Captures::default()));

struct Captures(VecDeque<CameraRead>);

impl Default for Captures {
    fn default() -> Self {
        Self(VecDeque::with_capacity(MAX_CAPTURES))
    }
}

impl Captures {
    fn record(&mut self, camera: CameraRead) {
        if self.0.len() == MAX_CAPTURES {
            self.0.pop_front();
        }
        self.0.push_back(camera);
    }

    fn seal(
        &self,
        read: CameraRead,
        destination: ConstantVersion,
    ) -> Result<CopiedCamera, Refusal> {
        let camera = self
            .0
            .iter()
            .rev()
            .find(|entry| entry.source == read.source)
            .ok_or(Refusal::CameraUncaptured)?;
        if camera.projection.map(|c| c.map(f32::to_bits))
            != read.projection.map(|c| c.map(f32::to_bits))
            || camera.clip_jitter.map(f32::to_bits) != read.clip_jitter.map(f32::to_bits)
        {
            return Err(Refusal::CameraCopyMismatch);
        }
        Ok(CopiedCamera {
            camera: *camera,
            constants: destination,
        })
    }
}

/// Called at the proven copy, while `read.source` still names the title's
/// actual source. Keep the returned receipt with that constant version so
/// later submission readers never have to query a live camera retrospectively.
pub(crate) fn seal_constant_copy(
    read: CameraRead,
    destination: ConstantVersion,
) -> Result<CopiedCamera, Refusal> {
    CAPTURES.lock().seal(read, destination)
}

/// 0x9edb53: r14 is the view and rbx is the first projection column.
pub(super) extern "sysv64" fn jittered_hook(regs: *const u64, _arg: u32) {
    // These registers point at data the title just read or wrote on this thread.
    unsafe { capture(*regs.add(14), *regs.add(3), None) };
}

/// 0x9edb80: rsi is the view and rdx is the first projection column. The
/// displaced store writes the two zero jitter words on this path.
pub(super) extern "sysv64" fn unjittered_hook(regs: *const u64, _arg: u32) {
    unsafe { capture(*regs.add(6), *regs.add(2), Some([0.0; 2])) };
}

unsafe fn capture(view: u64, projection: u64, cleared_jitter: Option<[f32; 2]>) {
    if view == 0 || projection == 0 {
        return;
    }
    // The same title view and frame object used for the sequence counter at
    // 0x9ed915. The projection starts at [view+0x40]+0xc (the camera block).
    let frame_object = unsafe { ((view + 0x10) as *const u64).read_unaligned() };
    let camera_block = unsafe { ((view + 0x40) as *const u64).read_unaligned() };
    if frame_object == 0 || camera_block.checked_add(0xc) != Some(projection) {
        return;
    }
    let frame_counter = unsafe { ((frame_object + 0x78) as *const u32).read_unaligned() };
    let matrix = unsafe { (projection as *const Projection).read_unaligned() };
    let clip_jitter = cleared_jitter
        .unwrap_or_else(|| unsafe { ((projection + 0x80) as *const [f32; 2]).read_unaligned() });
    CAPTURES.lock().record(CameraRead {
        source: CameraSource {
            view,
            frame_object,
            frame_counter,
            projection,
        },
        projection: matrix,
        clip_jitter,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    const REVERSED: Projection = [
        [1.25, 0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, -0.25, 1.0],
        [0.0, 0.0, 0.3125, 0.0],
    ];
    const DESTINATION: ConstantVersion = ConstantVersion {
        address: 0x12000,
        allocation_generation: 2,
        write_version: 7,
    };
    const DISPATCH: DispatchIdentity = DispatchIdentity {
        rendered_frame: 18,
        view: 3,
        at: At {
            queue: 4,
            submit: 12,
            packet: 0x3300,
            seq: 76,
        },
    };
    const VIEWPORT: Viewport = Viewport {
        width: 1600.0,
        height: 900.0,
        clip_y_down: false,
    };

    fn camera(frame_counter: u32, view: u64) -> CameraRead {
        CameraRead {
            source: CameraSource {
                view,
                frame_object: 0x6000,
                frame_counter,
                projection: 0x4200,
            },
            projection: REVERSED,
            clip_jitter: [0.0004, 0.0008],
        }
    }

    fn applied(camera: CameraRead) -> Projection {
        let mut p = camera.projection;
        for column in &mut p {
            column[0] += camera.clip_jitter[0] * column[3];
            column[1] -= camera.clip_jitter[1] * column[3];
        }
        p
    }

    #[test]
    fn reads_distinct_lenses_and_depth_conventions() {
        let lens = projection_lens(&REVERSED).unwrap();
        assert_eq!(
            (lens.near, lens.far, lens.reverse_depth),
            (0.25, 1.25, true)
        );
        assert_eq!(lens.vertical_fov, Some(2.0 * 0.5_f64.atan()));

        let mut forward = REVERSED;
        forward[2] = [0.0, -0.25, -1.25, -1.0];
        forward[3][2] = -2.5;
        let lens = projection_lens(&forward).unwrap();
        assert_eq!(
            (lens.near, lens.far, lens.reverse_depth),
            (2.0, 10.0, false)
        );
        assert_eq!(
            lens.vertical_fov,
            Some(0.375_f64.atan() - (-0.625_f64).atan())
        );

        let mut infinite = REVERSED;
        infinite[2][2] = 0.0;
        let lens = projection_lens(&infinite).unwrap();
        assert_eq!((lens.near, lens.far), (0.3125, f64::INFINITY));

        let mut ortho = REVERSED;
        ortho[2] = [0.0, 0.0, 0.25, 0.0];
        ortho[3] = [0.5, -0.5, -0.125, 1.0];
        let lens = projection_lens(&ortho).unwrap();
        assert_eq!((lens.near, lens.far, lens.vertical_fov), (0.5, 4.5, None));
        assert_eq!(
            projection_lens(&[[0.0; 4]; 4]),
            Err(Refusal::ProjectionUnread)
        );
    }

    #[test]
    fn matches_the_camera_copy_to_the_dispatch_at_its_actual_viewport() {
        let mut captures = Captures::default();
        let scene = camera(23, 0x2000);
        let mut preview = camera(23, 0x3000);
        preview.projection[1][1] = 3.0;
        captures.record(scene);
        captures.record(preview);
        let proof = captures.seal(scene, DESTINATION).unwrap();
        // A subsequent frame reuses the title addresses before the reader consumes the copy.
        captures.record(camera(24, 0x2000));
        let result = proof
            .for_dispatch(DISPATCH, DESTINATION, applied(scene), VIEWPORT)
            .unwrap();
        assert_eq!(result.dispatch, DISPATCH);
        assert_eq!(result.source, scene.source);
        assert_eq!(result.unjittered_projection, scene.projection);
        assert_eq!(result.lens.vertical_fov, Some(2.0 * 0.5_f64.atan()));
        assert!((result.jitter_pixels[0] - 0.32).abs() < 1e-7);
        assert!((result.jitter_pixels[1] - 0.36).abs() < 1e-7);
    }

    #[test]
    fn refuses_missing_stale_and_rewritten_camera_inputs() {
        let mut captures = Captures::default();
        let scene = camera(23, 0x2000);
        captures.record(scene);
        assert_eq!(
            captures
                .seal(camera(24, 0x2000), DESTINATION)
                .unwrap_err()
                .name(),
            "temporal_camera_uncaptured"
        );
        let mut later = scene;
        later.clip_jitter[0] *= 2.0;
        captures.record(later);
        assert_eq!(
            captures.seal(scene, DESTINATION).unwrap_err(),
            Refusal::CameraCopyMismatch
        );
        let proof = captures.seal(later, DESTINATION).unwrap();
        for reached in [
            ConstantVersion {
                address: 0x13000,
                ..DESTINATION
            },
            ConstantVersion {
                allocation_generation: 3,
                ..DESTINATION
            },
            ConstantVersion {
                write_version: 8,
                ..DESTINATION
            },
        ] {
            assert_eq!(
                proof
                    .for_dispatch(DISPATCH, reached, applied(later), VIEWPORT)
                    .unwrap_err(),
                Refusal::ConstantVersionMismatch
            );
        }
        assert_eq!(
            proof
                .for_dispatch(DISPATCH, DESTINATION, applied(scene), VIEWPORT)
                .unwrap_err(),
            Refusal::JitterMismatch
        );
        let mut unrelated_projection = applied(later);
        unrelated_projection[2][2] *= 2.0;
        assert_eq!(
            proof
                .for_dispatch(DISPATCH, DESTINATION, unrelated_projection, VIEWPORT)
                .unwrap_err(),
            Refusal::JitterMismatch
        );
        let unknown_viewport = Viewport {
            height: 0.0,
            ..VIEWPORT
        };
        assert_eq!(
            proof
                .for_dispatch(DISPATCH, DESTINATION, applied(later), unknown_viewport)
                .unwrap_err(),
            Refusal::ViewportUnread
        );
    }

    #[test]
    fn evicted_sources_refuse_without_borrowing_a_neighbor() {
        let mut captures = Captures::default();
        for frame in 0..=MAX_CAPTURES as u32 {
            captures.record(camera(frame, 0x2000));
        }
        assert_eq!(captures.0.len(), MAX_CAPTURES);
        assert_eq!(
            captures.seal(camera(0, 0x2000), DESTINATION).unwrap_err(),
            Refusal::CameraUncaptured
        );
        assert!(captures.seal(camera(1, 0x2000), DESTINATION).is_ok());
    }

    #[test]
    fn hooks_read_the_title_words_and_preserve_the_zero_jitter_case() {
        let mut view = [0u64; 9];
        let mut frame = [0u64; 16];
        let mut constants = [0u32; 37];
        frame[15] = 47;
        for (words, column) in constants[3..19].chunks_exact_mut(4).zip(REVERSED) {
            words.copy_from_slice(&column.map(f32::to_bits));
        }
        constants[35] = 0.0004_f32.to_bits();
        constants[36] = 0.0008_f32.to_bits();
        let base = constants.as_ptr() as u64;
        let projection = base + 0xc;
        let source = CameraSource {
            view: view.as_ptr() as u64,
            frame_object: frame.as_ptr() as u64,
            frame_counter: 47,
            projection,
        };
        view[2] = source.frame_object;
        view[8] = base;
        let mut regs = [0u64; 16];
        regs[14] = source.view;
        regs[3] = projection;
        jittered_hook(regs.as_ptr(), 0);
        let read = CameraRead {
            source,
            ..camera(47, source.view)
        };
        assert!(seal_constant_copy(read, DESTINATION).is_ok());
        regs[6] = source.view;
        regs[2] = projection;
        unjittered_hook(regs.as_ptr(), 0);
        let read = CameraRead {
            clip_jitter: [0.0; 2],
            ..read
        };
        let result = seal_constant_copy(read, DESTINATION)
            .unwrap()
            .for_dispatch(DISPATCH, DESTINATION, REVERSED, VIEWPORT)
            .unwrap();
        assert_eq!(result.jitter_pixels, [0.0; 2]);
        assert_eq!(constants[35], 0.0004_f32.to_bits());
        assert_eq!(constants[36], 0.0008_f32.to_bits());
    }
}
