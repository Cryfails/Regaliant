//! Frame generation through DLSS-G with Reflex (NATIVE-UPSCALERS.md "Frame generation"), as
//! NVIDIA's guide for Streamline's manual hooking sets it out for Vulkan.
//!
//! - Streamline is started with DLSS-G and Reflex beside DLSS where the upscalers' folder has
//!   their files (`upscale::sl_features`); the device takes their extensions, features and
//!   queues (an optical flow queue of its own where the card has one); DLSS-G is unloaded
//!   while it is off, so the swapchain made then is the window system's own (`start`).
//! - One frame index for every call about a frame: the title's own frame number (`Frames`).
//! - Reflex's sleep and the frame's markers at the points they happen in the port: the
//!   simulation from the title's frame step to its submit, the submission from the executor's
//!   first work for the frame to its flip, the present around the presenter's.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed};

use ::native::upscale::dlss::{FEATURE_DLSS_G, FEATURE_REFLEX, FrameGen, Sl};

/// DLSS-G's, Reflex's and PCL's functions, once the device took Streamline's additions.
static FG: OnceLock<FrameGen> = OnceLock::new();

/// Why frame generation is not offered on this device (empty: it is).
static WHY_NOT: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// DLSS-G loaded in Streamline now (`slSetFeatureLoaded`): the swapchain made while it is loaded
/// is Streamline's frame generation's.
static LOADED: AtomicBool = AtomicBool::new(false);

/// `native set fg <n>` (the PC setting's choice until it has one of its own): 0 off, 1 DLSS-G
/// twice the frames.
pub static AB_FG: AtomicU8 = AtomicU8::new(0);

/// DLSS-G's and Reflex's support on the device's card (in the device's making, after
/// Streamline has it): its reason noted where it is not.
pub fn note_support(sl: &Sl, pdev: ash::vk::PhysicalDevice) {
    let mut why = Vec::new();
    for f in [FEATURE_DLSS_G, FEATURE_REFLEX] {
        if let Err(e) = sl.supported_of(f, pdev) {
            why.push(e);
        }
    }
    *WHY_NOT.lock().unwrap_or_else(|e| e.into_inner()) = why.join("; ");
}

/// Frame generation after the device is made with Streamline's additions: its functions taken,
/// Reflex's options set (its low-latency mode off until frame generation runs), DLSS-G
/// unloaded until it is turned on.
pub fn start(sl: &Sl) {
    if !sl.features.contains(&FEATURE_DLSS_G) {
        return;
    }
    let why = WHY_NOT.lock().unwrap_or_else(|e| e.into_inner()).clone();
    match FrameGen::new(sl) {
        Ok(fg) => {
            if let Err(e) = fg.reflex(false, 0) {
                crate::warn!("native framegen: Reflex's options not set ({e})");
            }
            let _ = FG.set(fg);
        }
        Err(e) => {
            crate::warn!("native framegen: DLSS-G not offered: its functions not found ({e})");
            return;
        }
    }
    let want = AB_FG.load(Relaxed) != 0 && why.is_empty();
    match sl.set_feature_loaded(FEATURE_DLSS_G, want) {
        Ok(()) => LOADED.store(want, Relaxed),
        Err(e) => crate::warn!("native framegen: {e}"),
    }
    if why.is_empty() {
        crate::info!("native framegen: DLSS-G offered on this device ({} now)", if want { "loaded" } else { "unloaded until it is turned on" });
    } else {
        crate::info!("native framegen: DLSS-G not offered on this device: {why}");
    }
}

/// Whether DLSS-G can run here.
pub fn offered() -> bool {
    FG.get().is_some() && WHY_NOT.lock().map(|w| w.is_empty()).unwrap_or(false)
}
