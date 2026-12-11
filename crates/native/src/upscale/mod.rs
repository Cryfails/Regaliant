//! Native's upscalers (docs/NATIVE-UPSCALERS.md): each vendor's SDK through its C interface, its
//! library loaded at run time from the upscalers folder once its signature names its vendor
//! (`lib`). FSR (`fsr`), DLSS through Streamline (`dlss`), XeSS (`xess`). The executor's side
//! (which images, when, the merge into the title's TAA output) is the runtime's
//! (`native_rt::upscale`); the kernels of native's own are in `kernels`.

pub mod dlss;
pub mod fsr;
pub mod fsrfg;
pub mod kernels;
pub mod lib;
pub mod xess;

use ash::vk;

/// An image an upscaler reads or writes: the executor's (each in GENERAL layout).
#[derive(Clone, Copy, Debug, Default)]
pub struct Img {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
    /// Its mip levels (the SDKs' descriptions of it).
    pub levels: u32,
}

/// One evaluation: the title's TAA inputs at the render size and the output at the upscaler's.
#[derive(Clone, Copy, Debug)]
pub struct Eval {
    pub color: Img,
    pub depth: Img,
    pub motion: Img,
    pub output: Img,
    /// The inputs' area drawn (the render size).
    pub render: (u32, u32),
    /// The camera's jitter in pixels of the render size: the image's shift as drawn (x right,
    /// y down).
    pub jitter: (f32, f32),
    /// The motion vectors' scale to pixels of the render size, current to previous (x right,
    /// y down).
    pub mv_scale: (f32, f32),
    /// A new history (a cut, a load, the choice changed).
    pub reset: bool,
    /// Milliseconds since the evaluation before.
    pub dt_ms: f32,
    /// A 1x1 R32 image holding the exposure the title's tone mapping applies to the colour
    /// (its TAA's), None: the upscaler's own estimate.
    pub exposure: Option<Img>,
    /// The title's own mask of what its TAA takes mostly from the current frame (its red
    /// channel: the transparent effects drawn after the opaque scene, fire, sparks, souls), given
    /// as the upscaler's reactive mask (FSR's reactive mask, DLSS's bias to the current colour,
    /// XeSS's responsive mask); None: none.
    pub reactive: Option<Img>,
    /// The camera's planes and vertical field of view (radians).
    pub near: f32,
    pub far: f32,
    pub fov_y: f32,
}

/// The quality modes (the PC tab's Upscaling), each vendor's per-side ratio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    NativeAa,
    Quality,
    Balanced,
    Performance,
    UltraPerformance,
}

impl Mode {
    /// The per-side ratio of the output to the render size the vendors give each mode.
    pub fn ratio(self) -> f32 {
        match self {
            Mode::NativeAa => 1.0,
            Mode::Quality => 1.5,
            Mode::Balanced => 1.7,
            Mode::Performance => 2.0,
            Mode::UltraPerformance => 3.0,
        }
    }
}
