//! The dynamic range sceVideoOutGetOutputStatus reports to the title.
//!
//! `reported_range` is a pure function of its inputs: SDR unless every condition for HDR holds. The
//! device fact enters only as what the display reports (`monitor`: Some(true) HDR on, Some(false) HDR off,
//! None unknown or no window), with the fallback SDR. HDR is offered to the title only when native can
//! transfer the HDR display word (`hdr_transfer_proven`, from `offscreen::display_for`: the one display rule
//! the live present and the final copy take, asked with the HDR word, the image format that word names and the
//! colour spaces the device offers: the live present carries the word in `HDR10_ST2084_EXT` where the device offers
//! it, else the word is refused `display_transfer:hdr_colour_space_not_offered` and an HDR title would show no picture).
//! While it is false the answer is SDR and the display's HDR state is logged as `hdr_not_offered_to_title`.
//! HDR is reported only when all three hold: the PC tab's HDR setting asks for it (`pcsettings::hdr_allowed`: "HDR" in
//! Graphics & Display, `Setting_PC_HdrOutput`, Automatic asks and is the default, Off does not), Windows' HDR is on for the window's
//! monitor, and the device offers the HDR10 colour space; every other case reports SDR, as it did before the live present
//! carried the word.
//!
//! Source for what a display offers: Vulkan `vkGetPhysicalDeviceSurfaceFormatsKHR` with
//! `VK_EXT_swapchain_colorspace` (HDR10_ST2084 is listed by the surface; the boot log shows the monitor
//! "HDR off (supported)"). Cost: the display is asked at most every 2 s and only when the title calls
//! GetOutputStatus (a few calls per boot); between checks the answer is a cached value. No GPU work.
//!
//! The resolution and refresh codes follow the PC output (`output_codes`): resolution 2 (2160p) when the presenting window's display mode
//! is at least 3840x2160, else 1 (1080p, the PC tab's lower output and the default where no window or mode is known); the refresh code is
//! the SDK enum value of the display's rate (shadPS4 `src/core/libraries/videoout/video_out.h`: `SCE_VIDEO_OUT_REFRESH_RATE_23_98HZ` 1,
//! `_50HZ` 2, `_59_94HZ` 3, `_89_91HZ` 35, `_119_88HZ` 13, `_UNKNOWN` 0). Cost: one display mode query per answer (a few per boot).

use super::names::{self, Rule};
use parking_lot::Mutex;

/// Dynamic range codes of the output status: 1 SDR and 2 HDR (HDR10). Source: the console measurement in AnyPS5's
/// `docs/dev/debt/libSceVideoOut.md` (public, third-party measurements on a console: `dynamicRange` is 2 with HDR on and 1 otherwise;
/// the same document gives `resolution` 2 on a 4K display on Automatic and 1 at 1080p). The title is seen to read only the SDR answer.
pub const RANGE_SDR: u32 = 1;
pub const RANGE_HDR: u32 = 2;

/// The display format word the title registers while the output is reported as HDR (PQ-encoded BT.2020;
/// the SDR word is 0x8100000022000000, see `offscreen`).
pub const HDR_DISPLAY_WORD: u64 = 0x8100_0704_2200_0000;

/// The display is asked again after this long.
pub const RECHECK_MS: u64 = 2000;

/// Whether native can transfer the HDR display word to the screen on a device offering the swapchain colour spaces `offered`: the
/// same `offscreen::display_for` the live present takes, with the image format the word itself names (the layout its decode gives;
/// the live present asks with its image's format, which that decision requires to be the word's). A word outside the twelve public ones
/// has no layout of its own and is not transferred here. True exactly when `offered` lists `HDR10_ST2084_EXT`. Cost: a few shifts and
/// compares, no allocation, no GPU work.
pub fn hdr_transfer_proven_on(offered: &[ash::vk::ColorSpaceKHR]) -> bool {
    use crate::gpu::native_frame::offscreen;
    // (The word's own layout is the image it is asked with; the decision carries the HDR word where the device offers HDR10.)
    match offscreen::decode(HDR_DISPLAY_WORD).layout {
        Some(l) => offscreen::display_for(HDR_DISPLAY_WORD, l.format(), offered).is_ok(),
        None => false,
    }
}

/// Whether native can transfer the HDR display word to the screen now: the colour spaces are those the live present asks of its
/// device (`PresentOps::colour_spaces` of `VkPresentOps`).
pub fn hdr_transfer_proven() -> bool {
    use crate::gpu::native_frame::livepresent::{PresentOps, VkPresentOps};
    hdr_transfer_proven_on(&VkPresentOps.colour_spaces())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangeReport {
    pub range: u32,
    /// The display and the PC setting allow HDR but native cannot transfer it: SDR is reported by name.
    pub hdr_withheld: bool,
    /// A forced test value that is neither SDR nor HDR (`output_code_test_value_invalid`): SDR is reported.
    pub forced_invalid: bool,
}

/// The range to report: `forced` is a test value (`DS_HDR_STATUS`), `pc_hdr_allowed` the PC tab's HDR setting,
/// `monitor` what the display reports, `hdr_transfer_proven` whether native transfers the HDR word.
pub fn reported_range(forced: Option<u32>, pc_hdr_allowed: bool, monitor: Option<bool>, hdr_transfer_proven: bool) -> RangeReport {
    let wants_hdr = match forced {
        Some(RANGE_SDR) => false,
        Some(RANGE_HDR) => pc_hdr_allowed,
        Some(_) => return RangeReport { range: RANGE_SDR, hdr_withheld: false, forced_invalid: true },
        None => pc_hdr_allowed && monitor == Some(true),
    };
    if wants_hdr && hdr_transfer_proven {
        RangeReport { range: RANGE_HDR, hdr_withheld: false, forced_invalid: false }
    } else {
        RangeReport { range: RANGE_SDR, hdr_withheld: wants_hdr, forced_invalid: false }
    }
}

/// The last answer and when the display was asked.
pub struct RangeCache {
    checked_ms: u64,
    last: RangeReport,
}

impl RangeCache {
    pub const fn new() -> Self {
        RangeCache { checked_ms: 0, last: RangeReport { range: RANGE_SDR, hdr_withheld: false, forced_invalid: false } }
    }

    /// The report at `now_ms` (a clock the caller owns): the display is asked (`probe`) on the first call and
    /// then at most every `RECHECK_MS`; between those the cached report is returned and `probe` is not called.
    /// The bool is true when the display was asked now. A forced value is never cached.
    pub fn report(&mut self, now_ms: u64, forced: Option<u32>, pc_hdr_allowed: bool, hdr_transfer_proven: bool, probe: impl FnOnce() -> Option<bool>) -> (RangeReport, bool) {
        if forced.is_some() {
            return (reported_range(forced, pc_hdr_allowed, None, hdr_transfer_proven), false);
        }
        if self.checked_ms == 0 || now_ms.saturating_sub(self.checked_ms) >= RECHECK_MS {
            self.checked_ms = now_ms.max(1);
            self.last = reported_range(None, pc_hdr_allowed, probe(), hdr_transfer_proven);
            return (self.last, true);
        }
        (self.last, false)
    }
}

impl Default for RangeCache {
    fn default() -> Self {
        Self::new()
    }
}

/// The dynamic range reported to the title: SDR unless `reported_range` allows HDR (checked at most every
/// 2 s); `DS_HDR_STATUS=<n>` reports `n` through the same function (tests).
pub fn dynamic_range() -> u32 {
    static FORCED: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    static STATE: Mutex<(RangeCache, Option<(u32, bool)>)> = Mutex::new((RangeCache::new(), None));
    let forced = *FORCED.get_or_init(|| std::env::var("DS_HDR_STATUS").ok().and_then(|v| v.trim().parse().ok()));
    let proven = hdr_transfer_proven();
    let pc = crate::pcsettings::hdr_allowed();
    let now = crate::log::elapsed_ms() as u64;
    let mut g = STATE.lock();
    let (report, fresh) = g.0.report(now, forced, pc, proven, || {
        let monitor = crate::gpu::vk::window::current_monitor();
        let hdr = monitor.as_ref().map(|(_, dev)| crate::display::hdr_now(dev).is_some());
        // The monitor's signal as Windows drives it, logged when it changes (a washed-out
        // picture can be a YCbCr or limited signal the driver chose for a mode).
        if let Some((_, dev)) = monitor {
            static SIGNAL: Mutex<Option<(String, &'static str, u32)>> = Mutex::new(None);
            if let Some((enc, bits)) = dsconfig::display::signal(&dev) {
                let mut s = SIGNAL.lock();
                if s.as_ref() != Some(&(dev.clone(), enc, bits)) {
                    crate::info!("display: {dev} receives {enc} at {bits} bits per channel");
                    *s = Some((dev, enc, bits));
                }
            }
        }
        hdr
    });
    if report.forced_invalid {
        names::note(Rule::OutputCodeTestValueInvalid, format_args!("DS_HDR_STATUS names a dynamic range code that is neither SDR ({RANGE_SDR}) nor HDR ({RANGE_HDR}); SDR is reported"));
    }
    if fresh || forced.is_some() {
        let shown = Some((report.range, report.hdr_withheld));
        if g.1 != shown {
            g.1 = shown;
            crate::info!("videoout: output reported as {}", if report.range == RANGE_HDR { "HDR" } else { "SDR" });
            if report.hdr_withheld {
                names::note(Rule::HdrNotOffered, format_args!("the display and the PC setting allow HDR, the device offers no HDR10 swapchain colour space (display_transfer:hdr_colour_space_not_offered): the title is told SDR"));
            }
        }
    }
    report.range
}

/// The SDK refresh codes (`SCE_VIDEO_OUT_REFRESH_RATE_*`, shadPS4 `video_out.h`): unknown, 23.98, 50, 59.94, 119.88, 89.91 Hz.
pub const REFRESH_CODES: [u64; 6] = [0, 1, 2, 3, 13, 35];

/// Resolution codes of the output status: 1 is 1080p, 2 is 2160p (AnyPS5 `docs/dev/debt/libSceVideoOut.md`: 2 on a 4K display on
/// Automatic, 1 at 1080p).
pub const RESOLUTION_1080P: u32 = 1;
pub const RESOLUTION_2160P: u32 = 2;

/// The SDK refresh code of a display rate in Hz: the rate Windows reports is an integer, which for the NTSC-style rates is the rate below
/// (59 for 59.94, 119 for 119.88, 89 for 89.91, 23 for 23.98), so each code takes the integer below its nominal rate and the nominal
/// one: 23..=24 gives 1, 50 gives 2, 59..=60 gives 3, 89..=90 gives 35, 119..=120 gives 13; any other rate is 0 (unknown).
pub fn refresh_code(hz: u32) -> u64 {
    match hz {
        23..=24 => 1,
        50 => 2,
        59..=60 => 3,
        89..=90 => 35,
        119..=120 => 13,
        _ => 0,
    }
}

/// The resolution and refresh codes for the PC output: `display` is the presenting window's display mode (width, height, rate in Hz) as
/// the display reports it, `None` when there is no window or the mode is not known, which keeps the PC tab's lower output (1080p at
/// 59.94 Hz: codes 1 and 3). Pure function; the device fact enters only as what the display reports.
pub fn output_codes(display: Option<(u32, u32, u32)>) -> (u32, u64) {
    match display {
        Some((w, h, hz)) => (if w >= 3840 && h >= 2160 { RESOLUTION_2160P } else { RESOLUTION_1080P }, refresh_code(hz)),
        None => (RESOLUTION_1080P, 3),
    }
}

/// The presenting window's display mode now: the monitor the window is on and its current mode (None without a window).
pub fn window_display_mode() -> Option<(u32, u32, u32)> {
    let (_, device) = crate::gpu::vk::window::current_monitor()?;
    let m = crate::display::current_mode(&device)?;
    Some((m.w, m.h, m.hz))
}
