//! Native's upscalers on the executor's side (docs/NATIVE-UPSCALERS.md "The build"): the title's
//! post chain found by its programs' code addresses (`shadow::POST_PROGS`), the images its TAA
//! reads and writes found by the record's handles, and the upscaler's evaluation recorded after the
//! title's TAA (`::native::upscale`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The post chain's known programs (`shadow::POST_PROGS`: SDR's and HDR10's).
pub const POST_SLOTS: usize = 5;

/// The post chain's programs' hashes as the shadow first made them (0: not met yet), in
/// `shadow::POST_PROGS`' order, and each one's place in the chain (`POST_NAMES`).
pub static POST: [(AtomicU64, AtomicU64); POST_SLOTS] = [const { (AtomicU64::new(0), AtomicU64::new(0)) }; POST_SLOTS];

/// Names for the log, by the place in the chain.
pub const POST_NAMES: [&str; 3] = ["TAA", "scene's composite", "output pass"];

/// The shadow made program `hash` for the post chain's known program `slot`, at `place` in the
/// chain.
pub fn note_post(slot: usize, place: usize, hash: u64) {
    if let Some(p) = POST.get(slot) {
        p.1.store(place as u64, Relaxed);
        p.0.store(hash, Relaxed);
    }
}

/// Which of the post chain's programs `hash` is: its place in the chain.
pub fn post_index(hash: u64) -> Option<usize> {
    if hash == 0 {
        return None;
    }
    POST.iter().find(|p| p.0.load(Relaxed) == hash).map(|p| p.1.load(Relaxed) as usize)
}

/// The post chain's programs' dispatches logged (`Front::post_seen`): how many times, and the
/// images' signature last logged.
pub static POST_SEEN: std::sync::Mutex<[(u32, u64); 3]> = std::sync::Mutex::new([(0, 0); 3]);

/// Whether `Front::post_seen` still logs program `i`'s dispatches.
pub fn post_logging(i: usize) -> bool {
    POST_SEEN.lock().map(|s| s.get(i).is_some_and(|e| e.0 < 6)).unwrap_or(false)
}

use ::native::exec::{Exec, ImageDesc, NImage};
use ::native::upscale::dlss::{Dlss, Sl};
use ::native::upscale::fsr::Fsr;
use ::native::upscale::kernels::{MERGE_PC_DWORDS, Merge};
use ::native::upscale::xess::{Xess, XessLib};
use ::native::upscale::{Eval, Img, Mode};
use ash::vk;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// The upscaler native renders with: `native set fsr 0|1|3|4` while a test sets it, else the PC
/// menu's Anti-Aliasing choice (or `DS_UPSCALER`: `gpu::upscale::choice`) where native has that
/// upscaler (NATIVE-UPSCALERS.md "The build"); else none, the title's TAA.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Choice {
    Off = 0,
    Fsr = 1,
    Dlss = 2,
    Xess = 3,
}

impl Choice {
    fn name(self) -> &'static str {
        match self {
            Choice::Off => "the title's TAA",
            Choice::Fsr => "FSR",
            Choice::Dlss => "DLSS",
            Choice::Xess => "XeSS",
        }
    }
}

pub fn choice() -> Choice {
    match AB_FSR.load(Relaxed) {
        0 => Choice::Off,
        1 => Choice::Fsr,
        3 => Choice::Dlss,
        4 => Choice::Xess,
        _ => match crate::gpu::upscale::choice() {
            crate::gpu::upscale::Kind::Fsr => Choice::Fsr,
            crate::gpu::upscale::Kind::Dlss => Choice::Dlss,
            crate::gpu::upscale::Kind::Xess => Choice::Xess,
            crate::gpu::upscale::Kind::Off => Choice::Off,
        },
    }
}

/// Whether native offers upscaler `k` on this PC (the PC menu's choices while native renders,
/// `gpu::upscale::choices`): FSR unless it failed, DLSS and XeSS where the device took their
/// additions (`make_device`) and they have not failed. Before the device is made (the menu's
/// list is made at the game's start, seconds before it) DLSS and XeSS are offered where their
/// files are in the upscalers' folder: a choice the device then cannot run keeps the title's TAA,
/// said in the log (`said_unavailable`).
pub fn offers(k: crate::gpu::upscale::Kind) -> bool {
    use crate::gpu::upscale::Kind;
    let known = UPSCALERS_KNOWN.load(Relaxed);
    let env_off = |v: &str| std::env::var(v).ok().as_deref() == Some("0");
    match k {
        Kind::Fsr => !FAILED[Choice::Fsr as usize].load(Relaxed),
        Kind::Dlss => !FAILED[Choice::Dlss as usize].load(Relaxed) && if known { SL_DEVICE.load(Relaxed) } else { !env_off("DS_NATIVE_DLSS") && DLSS_FILES.iter().all(|n| lib_dir().join(n).is_file()) },
        Kind::Xess => !FAILED[Choice::Xess as usize].load(Relaxed) && if known { XESS_DEVICE.load(Relaxed) } else { !env_off("DS_NATIVE_XESS") && lib_dir().join("libxess.dll").is_file() },
        Kind::Off => false,
    }
}

/// The DLSS Model setting as DLSS's preset for every mode (`DLSSPreset`, Streamline's sl_dlss.h
/// 2.14.16): 0 Default (NVIDIA's choice for each mode: K for Quality, Balanced and DLAA, M for
/// Performance, L for Ultra Performance), 10 J, 11 K, 12 L, 13 M. Taken at the next evaluation.
pub static DLSS_PRESET: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The DLSS Model setting's option (Default, J, K, L, M as 0 to 4): its preset from now.
pub fn set_dlss_model(option: u32) {
    const PRESETS: [u32; 5] = [0, 10, 11, 12, 13];
    let p = PRESETS[option.min(4) as usize];
    if DLSS_PRESET.swap(p, Relaxed) != p {
        crate::info!("native upscaler: DLSS Model {}", ["Default", "J", "K", "L", "M"][option.min(4) as usize]);
    }
}

/// The device was made: the upscalers it runs are known from now (`offers`).
static UPSCALERS_KNOWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The upscaler chosen, where the device just made cannot run it (offered before it was made by
/// its files alone), said in the log: the title's TAA runs while it is chosen.
fn said_unavailable() {
    let c = choice();
    let why = match c {
        Choice::Dlss if !SL_DEVICE.load(Relaxed) => "DLSS did not start on this PC (its reason above)",
        Choice::Xess if !XESS_DEVICE.load(Relaxed) => "XeSS did not start on this PC (its reason above)",
        _ => return,
    };
    crate::warn!("native upscaler: {} chosen, {why}: the title's TAA while it is chosen", c.name());
}

/// The Upscaling modes in the PC tab's order (`dispmode::UPSCALE_MODE`).
const MODES: [Mode; 5] = [Mode::NativeAa, Mode::Quality, Mode::Balanced, Mode::Performance, Mode::UltraPerformance];

/// The render size's factor for Upscaling mode `mode` where the upscaler running has ratios of
/// its own (`dispmode::upscale_factor`): XeSS's, asked of its library when the device was made
/// (`xess_factors`); None: the shared table's.
pub fn own_factor(mode: u32) -> Option<u32> {
    if choice() != Choice::Xess || !active() {
        return None;
    }
    let f = XESS_FACTORS.get(mode as usize)?.load(Relaxed);
    (f != 0).then_some(f)
}

/// The upscalers' texture bias on the title's surface textures (`Reg::samplers_follow`), in
/// 1/16 steps: their guides' log2 of the render size over the output's, less one for FSR and
/// DLSS (XeSS's without), so that surfaces keep the detail the output shows; 0 with the title's
/// own TAA (its own biases at every size).
pub fn mip_bias16() -> i32 {
    if !active() || AB_UP_BIAS.load(Relaxed) == 0 {
        return 0;
    }
    let r = crate::dispmode::render_size();
    let o = crate::dispmode::upscale_output().filter(|o| o.0 >= r.0 && o.1 >= r.1).unwrap_or(r);
    if r.1 == 0 || o.1 == 0 {
        return 0;
    }
    let less = match choice() {
        Choice::Fsr | Choice::Dlss => 1.0,
        Choice::Xess => 0.0,
        Choice::Off => return 0,
    };
    (((r.1 as f32 / o.1 as f32).log2() - less) * 16.0).round() as i32
}

/// `native set upbias 0|1` (live, a test): 0 the upscalers' texture bias left out
/// (`mip_bias16`), 1 given.
pub static AB_UP_BIAS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(1);

/// `native set fsr 0|1|3` (live, for A/Bs and the bursts): the title's TAA, FSR or DLSS while
/// the game runs (2, the boot's value: the settings').
pub static AB_FSR: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);


/// The exposure FSR is given (`native set fsrexpo 0|1`): 1 the title's (its TAA's), 0 FSR's own
/// estimate.
pub static AB_FSR_EXPO: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(1);

/// The exposure XeSS is given (`native set xessexpo 0|1`): 0 its own (XeSS's auto-exposure), 1
/// the title's as DLSS and FSR take it. Its own at Quality on a still camera: the same detail
/// against the title's TAA at 200%, a third of the flicker (0.10 against 0.27-0.34), the turn's
/// detail 5% higher, the brightness the TAA's (runs 20261211-220201 and -221438).
pub static AB_XESS_EXPO: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The motion vectors the upscalers are given (`native set mvclean 0|1`): 1 native's motion
/// kernel's copy of the title's with each component that is not finite made 0, 0 the title's as
/// they are (a test). The title's vectors hold a few NaN texels in many frames, which its own TAA
/// takes; the SDKs are owed finite vectors (NATIVE-FINDINGS.md 2026-12-11: none of them showed a
/// fault from NaN vectors put in on purpose).
pub static AB_MV_CLEAN: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(1);

/// `native set poke <what>` (a test): the next evaluation's input written over in a square
/// before the upscaler reads it (the title's own image, its motion vectors before the motion
/// kernel): 1 colour NaN, 2 colour infinite, 3 colour 65504, 4 depth NaN, 5 exposure NaN,
/// 6 exposure 0, 7 exposure infinite, 8 motion NaN, 9 colour -1, 10 motion 65504, 11 depth
/// infinite. Where: `pokeat` (0 the centre, 1 the top left corner, 2 the top edge's middle, 3 the
/// left edge's middle, 4 the bottom right corner), its side `pokesize` (the exposure: its texel).
pub static AB_POKE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
pub static AB_POKE_AT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
pub static AB_POKE_N: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(8);

/// `native set upfail 1` (a test of the player's notice): the chosen upscaler stops at its next
/// frame as after an error.
pub static AB_UP_FAIL: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The reactive mask the upscaler is given (`native set fsrmask 0|1`, NATIVE-UPSCALERS.md): 1
/// native's kernel's from the title's mask (`MASK_WEIGHTS`), 0 none (a test).
pub static AB_FSR_MASK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(1);

/// The mask kernel's weights of the title's mask's channels (red, green, blue, alpha) and its
/// cap: the red channel is what the title's TAA reads (the embers, faint), its alpha the flame's
/// body, its blue the flame's and the smoke's spread (the title's mask at a torch,
/// NATIVE-FINDINGS.md 2026-12-11). The same image as FSR's composition mask too erased the
/// embers (run -010504, docs/NATIVE-TRIED.md).
const MASK_WEIGHTS: [f32; 5] = [4.0, 0.0, 1.0, 1.0, 0.9];

/// `native set updump <n>` (diagnosis): the next n evaluations' inputs (at the render size) and
/// the upscaler's own output (before the merge) written raw to the run's folder
/// (`up-<flip>-<name>-<w>x<h>-<format>.raw`; n of 2 or more for consecutive frames).
pub static AB_UP_DUMP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `native set maskdump 1` (diagnosis): the title's mask as the next evaluation reads it written
/// raw to the run's folder (`taamask-<flip>-<w>x<h>.rgba8`), once.
pub static AB_MASK_DUMP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The camera's jitter while an upscaler runs (`native set fsrphase <n>`): 0 the title's own
/// (eight phases, its scale `0.5 / render size`), 1 the upscalers' phase count (8 x the ratio
/// squared) at twice the title's scale (the whole pixel), 2 that count at the title's scale,
/// 3 and 4 twice and four times the count at twice the scale, 5 the count cut to the title's
/// table's 47 at twice the scale (as before 2026-12-11 night; tests).
pub static AB_FSR_PHASE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(1);

/// At each flip: the camera's jitter for the upscaler that runs (`crate::jitter`), the title's
/// own otherwise. (A view jittered before a change is told to the upscaler as it was made.)
pub fn jitter_follow() {
    let mode = AB_FSR_PHASE.load(Relaxed);
    let want = if active() && mode != 0 {
        let r = crate::dispmode::render_size();
        let o = crate::dispmode::upscale_output().filter(|&(w, h)| w >= r.0 && h >= r.1).unwrap_or(r);
        // (FSR's own count: 8 x (output / render) squared, its width's ratio, cut to an integer;
        // XeSS's guide asks the same, at least 72 at its Ultra Performance, and DLSS's at
        // least 8 x the ratio squared too.)
        let ratio = o.0 as f32 / r.0.max(1) as f32;
        let phases = ((8.0 * ratio * ratio) as u32).max(8);
        let phases = match mode {
            3 => phases * 2,
            4 => phases * 4,
            5 => phases.min(47),
            _ => phases,
        };
        Some((phases, if mode == 2 { 1.0 } else { 2.0 }))
    } else {
        None
    };
    crate::jitter::set_upscaler_jitter(want);
}

/// Test (`native set fsrjit 9`, at the render size only): the TAA's input colour itself copied
/// in place of the upscaler's picture, to measure the render's shift from frame to frame against
/// the jitter (NATIVE-FINDINGS.md 2026-12-11).
pub static AB_FSR_JIT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Each upscaler that could not run (said once; the title's TAA then while it is chosen, and the
/// display mode's sizes the title's again), by `Choice`.
static FAILED: [std::sync::atomic::AtomicBool; 4] = [const { std::sync::atomic::AtomicBool::new(false) }; 4];

/// Upscaler `c` stops for the session: the player is told once, in gameplay, by a notice in the
/// title's HUD (`pcsettings::popup`), as the menu still shows it chosen.
fn set_failed(c: Choice) {
    if c == Choice::Off || FAILED[c as usize].swap(true, Relaxed) {
        return;
    }
    let small = match c {
        Choice::Dlss => "PC_NOTE_DLSS",
        Choice::Fsr => "PC_NOTE_FSR",
        _ => "PC_NOTE_XESS",
    };
    crate::pcsettings::popup::note(small, "PC_NOTE_TAA");
}

/// Whether native runs an upscaler in the TAA's place (`gpu::upscale::active` while native
/// renders: the display mode then renders below the screen by the Upscaling mode and the
/// upscaler writes the screen's size, `dispmode::upscale_output`).
pub fn active() -> bool {
    let c = choice();
    c != Choice::Off && !FAILED[c as usize].load(Relaxed) && (c != Choice::Dlss || SL_DEVICE.load(Relaxed)) && (c != Choice::Xess || XESS_DEVICE.load(Relaxed))
}

/// Whether the executor stops after the title's TAA (`after_taa`): an upscaler runs in its
/// place, or frame generation (DLSS-G or FSR's) takes the frame's inputs there (the title's TAA
/// keeps its own picture then).
pub fn taa_hooked() -> bool {
    active() || super::framegen::loaded() || super::fsrfg::on()
}

// ---- XeSS (NATIVE-UPSCALERS.md "XeSS") ----

/// XeSS's library, loaded before the executor's device where the upscalers' folder has it
/// (`make_device`), kept for the run.
static XESS_LIB: OnceLock<Arc<XessLib>> = OnceLock::new();
/// The device took XeSS's additions and XeSS made a context on it (`xess_factors`).
static XESS_DEVICE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// XeSS's render-size factors for the Upscaling modes (`MODES`' order; output over render per
/// side, x100; 0: not known), from its library's optimal render sizes at 3840x2160.
static XESS_FACTORS: [std::sync::atomic::AtomicU32; 5] = [const { std::sync::atomic::AtomicU32::new(0) }; 5];
/// Flips a render size outside the chosen mode's range is held before another mode's context is
/// made for it (`xess_run`): a change of mode reaches the display mode's size a few flips later,
/// and those flips take the title's TAA rather than a context made for them alone.
const XESS_SETTLE: u64 = 30;
/// XeSS's log lines logged (its warnings and errors, the first `XESS_LINES`).
static XESS_LOGGED: AtomicU64 = AtomicU64::new(0);
const XESS_LINES: u64 = 200;

/// XeSS made at the device's start with its pipelines built ahead on its own threads where it is
/// the choice then (`xess_factors`), taken by its first use (`Up::ready`).
static XESS_WARM: Mutex<Option<Xess>> = Mutex::new(None);

/// XeSS's log lines into the run's log.
fn xess_messages() {
    for m in ::native::upscale::xess::take_messages() {
        let n = XESS_LOGGED.fetch_add(1, Relaxed);
        if n < XESS_LINES {
            crate::info!("native upscaler: XeSS says {m}");
        } else if n == XESS_LINES {
            crate::info!("native upscaler: XeSS's further lines not logged");
        }
    }
}

/// XeSS's library from the upscalers' folder and the instance extensions it asks for, where it
/// is there, signed by Intel and asks for at most Vulkan 1.3 (`DS_NATIVE_XESS=0`: never).
fn xess_load(dir: &std::path::Path) -> Option<(Arc<XessLib>, Vec<std::ffi::CString>)> {
    if std::env::var("DS_NATIVE_XESS").ok().as_deref() == Some("0") {
        crate::info!("native upscaler: XeSS not offered: DS_NATIVE_XESS=0");
        return None;
    }
    if !dir.join("libxess.dll").is_file() {
        crate::info!("native upscaler: XeSS not offered: libxess.dll is not in {}", dir.display());
        return None;
    }
    let lib = match XessLib::load(dir) {
        Ok(l) => l,
        Err(e) => {
            crate::warn!("native upscaler: XeSS not offered: {e}");
            return None;
        }
    };
    match lib.instance_needs() {
        Ok((exts, api)) if api <= vk::API_VERSION_1_3 => {
            crate::info!(
                "native upscaler: XeSS {} from {} (signed by {}); it asks for Vulkan {}.{} and the instance extensions [{}]",
                lib.version(),
                dir.display(),
                lib.signer,
                vk::api_version_major(api),
                vk::api_version_minor(api),
                exts.iter().map(|c| c.to_string_lossy().into_owned()).collect::<Vec<_>>().join(", ")
            );
            Some((Arc::new(lib), exts))
        }
        Ok((_, api)) => {
            crate::warn!("native upscaler: XeSS not offered: it asks for Vulkan {}.{}, native's instance is 1.3", vk::api_version_major(api), vk::api_version_minor(api));
            None
        }
        Err(e) => {
            crate::warn!("native upscaler: XeSS not offered: {e}");
            None
        }
    }
}

/// Once the device took XeSS's additions: a context made and its render sizes for each mode at
/// 3840x2160 asked (the Upscaling modes' factors while XeSS runs, `own_factor`); XeSS is offered
/// where that works.
fn xess_factors(g: &::native::gpu::Gpu, lib: &Arc<XessLib>) -> bool {
    let t = Instant::now();
    let mut x = Xess::new(lib.clone(), g.instance.handle(), g.pdev, g.device.handle());
    let mut said = Vec::new();
    let mut any = false;
    for (i, m) in MODES.iter().enumerate() {
        match x.render_sizes((3840, 2160), *m) {
            Ok((best, lo, hi)) => {
                let f = (2160.0 * 100.0 / best.1.max(1) as f32).round() as u32;
                XESS_FACTORS[i].store(f.clamp(100, 400), Relaxed);
                said.push(format!("{m:?} {}x{} ({:.2}x; from {}x{} to {}x{})", best.0, best.1, f as f32 / 100.0, lo.0, lo.1, hi.0, hi.1));
                any = true;
            }
            Err(e) => said.push(format!("{m:?}: {e}")),
        }
    }
    x.drop_context();
    xess_messages();
    crate::info!("native upscaler: XeSS's render sizes at 3840x2160: {} (asked in {:.1} ms)", said.join(", "), t.elapsed().as_secs_f64() * 1000.0);
    // (Chosen at the start: its pipelines built while the game starts, for the exposure it runs
    // with (`AB_XESS_EXPO`: its own) and the responsive mask.)
    if any && choice() == Choice::Xess {
        let t = Instant::now();
        match x.prebuild(AB_XESS_EXPO.load(Relaxed) == 0, true, vk::PipelineCache::null()) {
            Ok(()) => {
                crate::info!("native upscaler: XeSS's pipelines being built ahead (started in {:.1} ms)", t.elapsed().as_secs_f64() * 1000.0);
                *XESS_WARM.lock().unwrap_or_else(|e| e.into_inner()) = Some(x);
            }
            Err(e) => crate::warn!("native upscaler: XeSS's pipelines not built ahead: {e}"),
        }
        xess_messages();
    }
    any
}

/// The Upscaling mode chosen (`dispmode::UPSCALE_MODE`).
fn chosen_mode() -> Mode {
    MODES[(crate::dispmode::UPSCALE_MODE.load(Relaxed) as usize).min(MODES.len() - 1)]
}

// ---- DLSS through Streamline (NATIVE-UPSCALERS.md "DLSS") ----

/// Streamline, started before the executor's device where the upscalers' folder has DLSS's files
/// (`make_device`), kept for the run.
/// Streamline's graphics queue (its family and index): DLSS-G presents on it, from a thread of
/// its own (`present::below_capture` takes its frames there).
pub(crate) static SL_GRAPHICS_QUEUE: OnceLock<(u32, u32)> = OnceLock::new();

pub(crate) static SL: OnceLock<Sl> = OnceLock::new();
/// The device took DLSS's additions and Streamline has it (`Gpu::extras_on`).
static SL_DEVICE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// A frame went out through Streamline's vkQueuePresentKHR (`note_present`). DLSS evaluates only
/// after that: its per-frame bookkeeping needs every frame's present, and main's runs that
/// evaluated DLSS without a present through it ended in faults inside the driver (main's notes,
/// 2026-11-25).
static SL_PRESENTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// DLSS's viewports left behind at a change of size or mode (`Dlss::prepare` on the recording
/// side): their resources freed once the GPU is past them (`after_taa`).
static DLSS_STALE: Mutex<Vec<u32>> = Mutex::new(Vec::new());
/// Streamline's log lines logged: its information lines the first `SL_LINES`, its warnings and
/// errors the first `SL_WARNINGS` (its whole log in its own file in the run's folder).
static SL_LOGGED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
const SL_LINES: u64 = 120;
const SL_WARNINGS: u64 = 2000;

/// The files DLSS needs in the upscalers' folder: Streamline's and NVIDIA's DLSS (the player's
/// own copy, never shipped).
const DLSS_FILES: [&str; 4] = ["sl.interposer.dll", "sl.common.dll", "sl.dlss.dll", "nvngx_dlss.dll"];

/// The features Streamline is started with from `dir`: DLSS, and DLSS-G with Reflex where the
/// folder has their files (`DS_NATIVE_DLSSG=0`: never DLSS-G).
pub(crate) fn sl_features(dir: &std::path::Path) -> Vec<u32> {
    use ::native::upscale::dlss::{FEATURE_DLSS, FEATURE_DLSS_G, FEATURE_PCL, FEATURE_REFLEX, files_of};
    let mut v = vec![FEATURE_DLSS];
    let g_off = std::env::var("DS_NATIVE_DLSSG").ok().as_deref() == Some("0");
    if !g_off && [FEATURE_DLSS_G, FEATURE_REFLEX, FEATURE_PCL].iter().all(|&f| files_of(f).iter().all(|n| dir.join(n).is_file())) {
        v.extend([FEATURE_DLSS_G, FEATURE_REFLEX]);
    }
    v
}

/// Streamline's log lines into the run's log.
fn sl_messages() {
    for m in ::native::upscale::dlss::take_messages() {
        let warn = m.starts_with("warning: ") || m.starts_with("error: ");
        let (n, cap) = (SL_LOGGED[warn as usize].fetch_add(1, Relaxed), if warn { SL_WARNINGS } else { SL_LINES });
        if n < cap {
            crate::info!("native upscaler: Streamline says {m}");
        } else if n == cap {
            crate::info!("native upscaler: Streamline's further {} not logged here (its own log file has them)", if warn { "warnings and errors" } else { "lines" });
        }
    }
}

/// Other programs' implicit Vulkan layers (overlays) kept out of Streamline's own instances and
/// devices while it starts: main's players met overlays whose vkCreateDevice used a device
/// Streamline could not make (a fault in vulkan-1.dll, main's notes 2026-12-01). The loader's
/// switch and the two overlays' own; the title's device keeps them.
pub(crate) struct NoForeignLayers(Vec<(&'static str, Option<std::ffi::OsString>)>);

pub(crate) fn no_foreign_layers() -> NoForeignLayers {
    let mut old = Vec::new();
    for (k, v) in [("VK_LOADER_LAYERS_DISABLE", "~implicit~"), ("DISABLE_RTSS_LAYER", "1"), ("DISABLE_VULKAN_OBS_CAPTURE", "1")] {
        old.push((k, std::env::var_os(k)));
        // SAFETY: set by the one thread making the device, before any other thread of the
        // runtime makes Vulkan objects or reads these names.
        unsafe { std::env::set_var(k, v) };
    }
    NoForeignLayers(old)
}

impl Drop for NoForeignLayers {
    fn drop(&mut self) {
        for (k, v) in self.0.drain(..) {
            // SAFETY: as in `no_foreign_layers`.
            match v {
                Some(v) => unsafe { std::env::set_var(k, v) },
                None => unsafe { std::env::remove_var(k) },
            }
        }
    }
}

/// The executor's device: with XeSS's additions where the upscalers' folder has its library and
/// the device takes them (asked once the card is picked, `gpu::Ask`), and with DLSS's where the
/// folder has its files and the card is NVIDIA's (`make_device_dlss`); else as native makes it.
pub fn make_device() -> Result<::native::gpu::Gpu, String> {
    let dir = lib_dir();
    let xess = xess_load(&dir);
    let needs = |i: vk::Instance, p: vk::PhysicalDevice| match &xess {
        Some((lib, _)) => lib.device_needs(i, p),
        None => Err("XeSS's library is not loaded".to_string()),
    };
    let asks: Vec<::native::gpu::Ask> = xess.as_ref().map(|(_, exts)| ::native::gpu::Ask { name: "XeSS", instance_exts: exts.clone(), device: &needs }).into_iter().collect();
    // (AMD's frame generation's own queues where its library is in the folder.)
    let fsrfg = super::fsrfg::library_here(&dir);
    ::native::gpu::WANT_FG_QUEUES.store(fsrfg, Relaxed);
    let g = make_device_dlss(&dir, &asks)?;
    for s in &g.asks_said {
        crate::info!("native upscaler: the device's additions for {s}");
    }
    if fsrfg {
        crate::info!("native framegen: AMD's frame generation's queues: {}", g.fg_queues_said);
    }
    super::fsrfg::set_queues(g.fg_queues);
    super::fsrfg::device_known();
    xess_messages();
    if let Some((lib, _)) = &xess
        && g.asks_on.contains(&"XeSS")
    {
        if xess_factors(&g, lib) {
            let _ = XESS_LIB.set(lib.clone());
            XESS_DEVICE.store(true, Relaxed);
        } else {
            crate::warn!("native upscaler: XeSS not offered: it gave no render size on this device");
        }
    }
    UPSCALERS_KNOWN.store(true, Relaxed);
    said_unavailable();
    Ok(g)
}

/// The device, with DLSS's additions where the upscalers' folder has its files and the card is
/// NVIDIA's (Streamline started first, its manual hooking: native makes the instance and the
/// device with what DLSS asks for, tells Streamline, and presents through its proxies), and the
/// asking SDKs' (`asks`). `DS_NATIVE_DLSS=0`: never DLSS's.
fn make_device_dlss(dir: &std::path::Path, asks: &[::native::gpu::Ask]) -> Result<::native::gpu::Gpu, String> {
    let dir = dir.to_path_buf();
    let off = std::env::var("DS_NATIVE_DLSS").ok().as_deref() == Some("0");
    if let Some(why) = if off { Some("DS_NATIVE_DLSS=0".to_string()) } else { DLSS_FILES.iter().find(|f| !dir.join(f).is_file()).map(|f| format!("{f} is not in {}", dir.display())) } {
        crate::info!("native upscaler: DLSS not offered: {why}");
        return ::native::gpu::Gpu::new_asking(None, asks);
    }
    // (The versions of the player's own DLSS file and Streamline's, for the reports: GitHub issue
    // 61's fault was seen with one player's DLSS only, 2026-12-14.)
    {
        let v = |f: &str| crate::gpu::upscale::file_version(&dir.join(f)).unwrap_or_else(|| "none".into());
        crate::info!("native upscaler: DLSS files: nvngx_dlss.dll {}, sl.dlss.dll {}, nvngx_dlssg.dll {}", v("nvngx_dlss.dll"), v("sl.dlss.dll"), v("nvngx_dlssg.dll"));
    }
    // (Its crash safety: `dlss_check`.)
    if let Err(why) = super::dlss_check::may_load(&dir) {
        crate::warn!("native upscaler: DLSS not offered: {why}");
        return ::native::gpu::Gpu::new_asking(None, asks);
    }
    let features = sl_features(&dir);
    let started = {
        let _t = super::dlss_check::trial("Streamline's load");
        super::dlss_check::crash_test(2);
        let _g = no_foreign_layers();
        Sl::load(&dir, crate::run_dir(), &features).and_then(|sl| sl.requirements().map(|r| (sl, r)))
    };
    sl_messages();
    let (sl, mut req) = match started {
        Ok(x) => x,
        Err(e) => {
            crate::warn!("native upscaler: DLSS not offered: Streamline could not be started: {e}");
            return ::native::gpu::Gpu::new_asking(None, asks);
        }
    };
    let names = |v: &[std::ffi::CString]| v.iter().map(|c| c.to_string_lossy().into_owned()).collect::<Vec<_>>().join(", ");
    // (Frame generation's and Reflex's needs beside DLSS's: each plugin's queues added.)
    for &f in features.iter().filter(|&&f| f != ::native::upscale::dlss::FEATURE_DLSS) {
        match sl.requirements_of(f) {
            Ok(r) => {
                crate::info!(
                    "native upscaler: {} asks for the instance extensions [{}], the device extensions [{}], the features [{}] [{}], {} graphics, {} compute and {} optical flow queues; flags {:#x}; the driver {:?}, it needs {:?}",
                    ::native::upscale::dlss::feature_name(f),
                    names(&r.instance_exts),
                    names(&r.device_exts),
                    r.features12.join(", "),
                    r.features13.join(", "),
                    r.graphics_queues,
                    r.compute_queues,
                    r.optical_flow_queues,
                    r.flags,
                    r.driver.0,
                    r.driver.1
                );
                req.merge(&r);
            }
            Err(e) => crate::warn!("native upscaler: {}'s needs not known ({e}): frame generation not offered", ::native::upscale::dlss::feature_name(f)),
        }
    }
    crate::info!(
        "native upscaler: Streamline started from {} (signed by {}); DLSS asks for the instance extensions [{}], the device extensions [{}], the features [{}] [{}], {} graphics and {} compute queues more; the driver {:?}, DLSS needs {:?}",
        sl.path.display(),
        sl.signer,
        names(&req.instance_exts),
        names(&req.device_exts),
        req.features12.join(", "),
        req.features13.join(", "),
        req.graphics_queues,
        req.compute_queues,
        req.driver.0,
        req.driver.1
    );
    let sl = SL.get_or_init(|| sl);
    let around = |f: &mut dyn FnMut()| {
        let _t = super::dlss_check::trial("the device's making with DLSS's additions");
        super::dlss_check::crash_test(3);
        crate::mem::with_cuda_window("native's Vulkan device with DLSS's extensions", || f())
    };
    let made = |i: vk::Instance, d: vk::Device, p: vk::PhysicalDevice, g: (u32, u32), c: (u32, u32), of: Option<(u32, u32)>| -> Result<(), String> {
        let _t = super::dlss_check::trial("Streamline's start of NGX and DLSS's support query");
        let _g = no_foreign_layers();
        crate::mem::with_cuda_window("Streamline's start of NGX", || sl.set_vulkan_info(i, d, p, g, c, of))?;
        let _ = SL_GRAPHICS_QUEUE.set(g);
        if sl.features.contains(&::native::upscale::dlss::FEATURE_DLSS_G) {
            super::framegen::note_support(sl, p);
        }
        sl.supported(p)
    };
    let x = ::native::gpu::Extras {
        vendor: 0x10de,
        instance_exts: req.instance_exts.clone(),
        device_exts: req.device_exts.clone(),
        features12: req.features12.clone(),
        features13: req.features13.clone(),
        graphics_queues: req.graphics_queues,
        compute_queues: req.compute_queues,
        optical_flow_queues: req.optical_flow_queues,
        around_device: &around,
        made: &made,
        proxies: (sl.get_instance_proc_addr(), sl.get_device_proc_addr()),
    };
    let g = ::native::gpu::Gpu::new_asking(Some(&x), asks);
    sl_messages();
    // (A device Streamline's additions keep from being made (DLSS Frame Generation's and Reflex's
    // extensions and queues): made again without them, frame generation off for the session, the
    // game going on. An RTX 5070 laptop with the driver's own Streamline plugins refused them
    // with ERROR_INITIALIZATION_FAILED and the game ended at its start, GitHub issue 63.)
    // (`DS_NATIVE_SIM_SL_DEVICE_FAIL=1`, a test: the first device taken as refused.)
    let g = if std::env::var("DS_NATIVE_SIM_SL_DEVICE_FAIL").ok().as_deref() == Some("1") {
        drop(g);
        Err("ERROR_INITIALIZATION_FAILED (simulated)".to_string())
    } else {
        g
    };
    let g = match g {
        Ok(g) => g,
        Err(e) => {
            crate::warn!("native upscaler: the device with Streamline's additions was not made ({e}): made without them, DLSS, DLSS Frame Generation and Reflex unavailable this session (the title's TAA, FSR and XeSS remain)");
            super::framegen::refuse("the device could not be made with DLSS Frame Generation's additions");
            return ::native::gpu::Gpu::new_asking(None, asks);
        }
    };
    crate::info!("native upscaler: DLSS's additions to the device {}{}", g.extras_said, if g.extras_on { "; the window's surface and the swapchain through Streamline's proxies" } else { "" });
    SL_DEVICE.store(g.extras_on, Relaxed);
    if g.extras_on {
        super::framegen::start(sl);
    }
    Ok(g)
}

/// The presents through Streamline gone out (its first `TRIAL_PRESENTS` on a trial).
static SL_PRESENTS: AtomicU64 = AtomicU64::new(0);
const TRIAL_PRESENTS: u64 = 3;
/// DLSS's evaluations recorded (its first `TRIAL_EVALS` on a trial until the GPU passed them).
static DLSS_QUEUED: AtomicU64 = AtomicU64::new(0);
const TRIAL_EVALS: u64 = 3;

/// Before a frame goes out through the presenter's swapchain: the first presents through
/// Streamline on a trial (`dlss_check`).
pub fn before_present() {
    if SL_DEVICE.load(Relaxed) && SL_PRESENTS.load(Relaxed) < TRIAL_PRESENTS {
        let mut t = super::dlss_check::PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
        if t.is_none() {
            *t = Some(super::dlss_check::trial("the first presents through Streamline"));
        }
    }
}

/// A frame went out through the presenter's swapchain (`present::queue_present`): through
/// Streamline's proxy while it has the device.
pub fn note_present() {
    if !SL_DEVICE.load(Relaxed) {
        return;
    }
    if !SL_PRESENTED.load(Relaxed) {
        SL_PRESENTED.store(true, Relaxed);
        crate::info!("native upscaler: the first frame presented through Streamline");
    }
    if SL_PRESENTS.fetch_add(1, Relaxed) + 1 == TRIAL_PRESENTS {
        super::dlss_check::PRESENTS.lock().unwrap_or_else(|e| e.into_inner()).take();
    }
}

/// DLSS's mode for an evaluation from `render` to `out`: the one whose per-side ratio is nearest.
/// DLSS's render-size ranges by mode and output size, asked at the first evaluation at each
/// output size (`upscaler_fit`).
static DLSS_RANGES: parking_lot::Mutex<Vec<(Mode, (u32, u32), (u32, u32), (u32, u32))>> = parking_lot::Mutex::new(Vec::new());

/// XeSS's render-size ranges by mode and output size, asked at its first evaluation at each
/// output size (`upscaler_fit`).
static XESS_RANGES: parking_lot::Mutex<Vec<(Mode, (u32, u32), (u32, u32), (u32, u32))>> = parking_lot::Mutex::new(Vec::new());

/// While DLSS or XeSS is the choice: `render`, the display mode's render size for the output
/// `out`, held inside that upscaler's range for its mode there once that range is known. Each
/// takes only its range (the size outside it left to the title's TAA): DLSS's Ultra Performance
/// is one size, 853x480 at 2560x1440, and XeSS's starts at 854x480 there, where the display
/// mode's rounding to 4 pixels gave 852x480 and neither ran (the title's TAA at 480p stretched
/// to the screen, runs 20261211-195711 and -220201).
pub fn upscaler_fit(render: (u32, u32), out: (u32, u32)) -> (u32, u32) {
    if !active() {
        return render;
    }
    let (ranges, mode) = match choice() {
        Choice::Dlss => (&DLSS_RANGES, mode_for(render, out)),
        Choice::Xess => (&XESS_RANGES, chosen_mode()),
        Choice::Fsr | Choice::Off => return render,
    };
    match ranges.lock().iter().find(|r| r.0 == mode && r.1 == out) {
        Some(&(_, _, lo, hi)) if lo.0 > 0 && lo.1 > 0 && hi.0 >= lo.0 && hi.1 >= lo.1 => (render.0.clamp(lo.0, hi.0), render.1.clamp(lo.1, hi.1)),
        _ => render,
    }
}

fn mode_for(render: (u32, u32), out: (u32, u32)) -> Mode {
    let r = out.1 as f32 / render.1.max(1) as f32;
    [Mode::NativeAa, Mode::Quality, Mode::Balanced, Mode::Performance, Mode::UltraPerformance].into_iter().min_by(|a, b| (a.ratio() - r).abs().total_cmp(&(b.ratio() - r).abs())).unwrap_or(Mode::Quality)
}

/// What the TAA's upscaler left for this frame's composite (stage B, the output above the render
/// size): the TAA output's guest base, the render and output sizes, the upscaled image's sampled
/// heap index (`Front::upscale_composite`).
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub flip: u64,
    pub taa_base: u64,
    pub r: (u32, u32),
    pub o: (u32, u32),
    pub up_index: u32,
}

pub static PLAN: Mutex<Option<Plan>> = Mutex::new(None);

/// What the composite drawn again left for the output pass: the title's composite target's guest
/// base, the sizes, our composite's sampled heap index (`Front::upscale_output_pass`), and the
/// title's images at the render size drawn again at the output size this frame (`links`: the
/// composite first, then the targets of the passes after it that read one, `Front::upscale_chain`).
#[derive(Clone, Copy, Debug)]
pub struct Done {
    pub flip: u64,
    pub comp_base: u64,
    pub r: (u32, u32),
    pub o: (u32, u32),
    pub index: u32,
    pub links: [Option<Link>; LINKS],
}

/// A title's image at the render size that stage B drew again at the output size this frame: its
/// guest base, native's image's sampled heap index and its view as a target.
#[derive(Clone, Copy, Debug)]
pub struct Link {
    pub base: u64,
    pub index: u32,
    pub view: vk::ImageView,
}

/// The images a frame's stage B draws again at most: the composite and the passes after it.
pub const LINKS: usize = 4;

impl Done {
    /// The image drawn again for the title's image at `base`, if this frame has one.
    pub fn link(&self, base: u64) -> Option<Link> {
        self.links.iter().flatten().find(|l| l.base == base).copied()
    }
}

pub static DONE: Mutex<Option<Done>> = Mutex::new(None);

/// The title's TAA's plan resources (main's pass map, NATIVE-UPSCALERS.md: colour, depth, motion
/// vectors, output, constants); `DS_NATIVE_TAA_RES=<c>,<d>,<m>,<o>,<k>` for a test of another
/// reading.
pub fn taa_res() -> [usize; 5] {
    static R: OnceLock<[usize; 5]> = OnceLock::new();
    *R.get_or_init(|| {
        let v: Vec<usize> = std::env::var("DS_NATIVE_TAA_RES").ok().map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
        if v.len() == 5 { [v[0], v[1], v[2], v[3], v[4]] } else { [1, 2, 4, 9, 0] }
    })
}

/// Flips a smaller TAA than the scene's last one is left to the title (the menus' and the
/// character creator's backgrounds run their own TAA at a quarter of the character's view in
/// turn with it); after them any size is the scene's.
const VIEW_HOLD: u64 = 120;

/// The upscalers' state on the executor (one executor thread; a static so that the executor's
/// state needs no field for a choice most runs leave off).
pub struct Up {
    /// Menu & HUD Size's scaled HUD layer (`ui_scaled`).
    ui: UiScale,
    fsr: Option<Arc<Mutex<Fsr>>>,
    dlss: Option<Arc<Mutex<Dlss>>>,
    xess: Option<Arc<Mutex<Xess>>>,
    /// Why each upscaler is not used (said once; then the title's TAA alone while it is chosen),
    /// by `Choice`.
    failed: [Option<String>; 4],
    /// The upscaler of the last evaluation (a change: a new history).
    last_choice: Choice,
    /// DLSS's mode, render and output sizes last checked against its range (`render_sizes`) and
    /// whether the render size was in it.
    dlss_range: Option<(Mode, (u32, u32), (u32, u32), bool)>,
    /// XeSS's mode chosen, the render and output sizes last checked against its ranges, the flip
    /// they were first met at, whether the chosen mode's range holds the render size, and
    /// another mode whose range does (`xess_mode`).
    xess_range: Option<(Mode, (u32, u32), (u32, u32), u64, bool, Option<Mode>)>,
    merge: Option<Merge>,
    /// The upscaler's output and its storage view (own), at the output size.
    out: Option<(NImage, vk::ImageView)>,
    last: Option<Instant>,
    /// The flip of the last evaluation and the TAA's inputs then (a change or a gap: a new
    /// history; its output swaps with its history every frame, so it is left out).
    last_flip: u64,
    seen: [vk::Image; 3],
    pub evals: u64,
    /// The output image's sampled view and its heap index (stage B: the composite reads it).
    out_index: Option<(vk::ImageView, u32)>,
    /// The render and output sizes of the last evaluation (a change: a new history) and of the
    /// last logged.
    last_size: ((u32, u32), (u32, u32)),
    last_logged: ((u32, u32), (u32, u32)),
    /// The camera of the last evaluation (a cut against it: a new history).
    last_cam: Option<crate::jitter::Cam>,
    /// The exposure the last evaluation's dispatch was given by the title (0: none yet).
    last_expo: f32,
    /// Cuts seen.
    cuts: u64,
    /// New histories begun (each said with its reasons, the first 64, then at powers of two).
    resets: u64,
    /// The exposure each evaluation was given, copied for the CPU (a slot a flip, 64 of them:
    /// read once the GPU is past it, its jumps said).
    expo_watch: Option<SendBuf>,
    /// The scene's TAA: its size and the flip it last ran (`scene_view`).
    view: (u32, u32, u64),
    /// Stage B's composite at the output size: the image, its view, its sampled heap index.
    pub comp: Option<(NImage, vk::ImageView, u32, vk::ImageView)>,
    /// Stage B's depth-of-field tiles at the output size / 16: the image, its sampled view, its
    /// sampled and storage heap indices (the composite may read them either way).
    pub tiles: Option<(NImage, vk::ImageView, u32, Option<(vk::ImageView, u32)>)>,
    /// Stage B's images of the passes after the composite, by their order in the frame
    /// (`chain_image`): the image, its sampled view, its sampled heap index, its target view.
    pub chain: Vec<Option<(NImage, vk::ImageView, u32, vk::ImageView)>>,
    /// The exposure the upscaler is given: a 1x1 R32 image the title's exposure (its TAA's
    /// constants' first float) is copied into before each evaluation.
    expo: Option<(NImage, vk::ImageView)>,
    /// The mask kernel (None: not made, the upscalers then go without a reactive mask) and the
    /// reactive mask it writes at the render size (its storage view).
    mask_k: Option<Merge>,
    mask_failed: bool,
    react: Option<(NImage, vk::ImageView)>,
    /// The motion kernel (None: not made, the upscalers then take the title's vectors as they
    /// are) and the copy of the vectors it writes (its storage view).
    motion_k: Option<Merge>,
    motion_failed: bool,
    mclean: Option<(NImage, vk::ImageView)>,
    /// Frame generation's HUD-less picture and UI alpha (`fg_in_images`).
    fg_in: FgIn,
}

pub static UP: Mutex<Option<Up>> = Mutex::new(None);

/// Frame generation's HUD-less picture and UI alpha at the title's display size (NATIVE-
/// UPSCALERS.md, DLSS-G): the output pass drawn again into `hudless` with `empty` (zeros) in the
/// HUD's layer's place, and the layer's alpha written into `ui` by the mask kernel
/// (`Front::fg_hudless`); `drawn` the display buffer and the walk's flip of the newest pair,
/// taken by that picture's copy into its slot (`fg_in_take`).
struct FgIn {
    hudless: Option<(NImage, vk::ImageView)>,
    ui: Option<(NImage, vk::ImageView)>,
    empty: Option<(NImage, vk::ImageView, u32)>,
    drawn: Option<(u64, u64)>,
}

/// What the output pass's second draw takes (`fg_in_images`): the HUD-less picture's target
/// view, the empty layer's heap index (sampled), the UI alpha's storage view.
pub struct FgImages {
    pub hudless_view: vk::ImageView,
    pub empty_index: u32,
    pub ui_view: vk::ImageView,
}

/// Frame generation's images for a `size` display picture of `format` (`FgIn`): made at their
/// first use, again at a change of size or format. The UI alpha in R16_SFLOAT where the device
/// takes it as a storage image, else R32_SFLOAT (Streamline knows both, `dlss::sl_knows`).
pub fn fg_in_images(ex: &mut Exec, img: &mut super::images::Reg, format: vk::Format, size: (u32, u32)) -> Result<FgImages, String> {
    use rdna::translate::NumClass;
    use rdna::translate::native::HEAP_SAMPLED;
    let mut g = UP.lock().unwrap_or_else(|e| e.into_inner());
    let up = g.get_or_insert_with(Up::new);
    let f = &mut up.fg_in;
    let desc = |format: vk::Format, (width, height): (u32, u32)| ImageDesc { format, width, height, layers: 1, levels: 1, ty3d: false, cube: false };
    if f.hudless.as_ref().is_some_and(|h| (h.0.desc.format, h.0.desc.width, h.0.desc.height) != (format, size.0, size.1)) {
        let (n, v) = f.hudless.take().expect("checked");
        ex.retire_image(n, vec![v]);
    }
    if f.hudless.is_none() {
        let n = ex.make_image(&desc(format, size))?;
        let a = match ex.attachment_view(&n, format, 0, 0) {
            Ok(a) => a,
            Err(e) => {
                ex.retire_image(n, Vec::new());
                return Err(format!("the HUD-less picture's image at {}x{} as a target: {e}", size.0, size.1));
            }
        };
        crate::info!("native framegen: the HUD-less picture's image made at {}x{} ({format:?})", size.0, size.1);
        f.hudless = Some((n, a));
    }
    if f.ui.as_ref().is_some_and(|u| (u.0.desc.width, u.0.desc.height) != size) {
        let (n, v) = f.ui.take().expect("checked");
        ex.retire_image(n, vec![v]);
    }
    if f.ui.is_none() {
        let mut made = None;
        for uf in [vk::Format::R16_SFLOAT, vk::Format::R32_SFLOAT] {
            let n = ex.make_image(&desc(uf, size))?;
            if n.storage {
                made = Some(n);
                break;
            }
            ex.retire_image(n, Vec::new());
        }
        let Some(n) = made else { return Err("no storage image for the UI alpha".into()) };
        let v = match ex.image_view(&n, vk::ImageViewType::TYPE_2D, n.desc.format, vk::ComponentMapping::default(), 0, 1, 0, 1, true) {
            Ok(v) => v,
            Err(e) => {
                ex.retire_image(n, Vec::new());
                return Err(format!("the UI alpha's storage view: {e}"));
            }
        };
        crate::info!("native framegen: the UI alpha's image made at {}x{} ({:?})", size.0, size.1, n.desc.format);
        f.ui = Some((n, v));
    }
    if f.empty.is_none() {
        let n = ex.make_image(&desc(vk::Format::R16G16B16A16_SFLOAT, (8, 8)))?;
        let v = match ex.image_view(&n, vk::ImageViewType::TYPE_2D, n.desc.format, vk::ComponentMapping::default(), 0, 1, 0, 1, false) {
            Ok(v) => v,
            Err(e) => {
                ex.retire_image(n, Vec::new());
                return Err(format!("the empty layer's view: {e}"));
            }
        };
        let Some(i) = img.own_index(false, NumClass::Float) else {
            ex.retire_image(n, vec![v]);
            return Err("no heap index left for the empty layer".into());
        };
        ex.heap_put_ordered(HEAP_SAMPLED, i, v, vk::Sampler::null());
        // (Zeros whatever new images hold.)
        let (dev, image) = (ex.gpu.device.clone(), n.image);
        ex.hook_tagged(TAG_FG_IN, Box::new(move |cb| {
            let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
            unsafe { dev.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: [0.0; 4] }, &[range]) };
        }))?;
        f.empty = Some((n, v, i));
    }
    let (h, u, e) = (f.hudless.as_ref().expect("made"), f.ui.as_ref().expect("made"), f.empty.as_ref().expect("made"));
    Ok(FgImages { hudless_view: h.1, empty_index: e.2, ui_view: u.1 })
}

/// Menu & HUD Size (the PC setting, `pcsettings::ui_size`): the UI scale kernel and the image
/// the output pass's HUD layer is drawn smaller into (four half floats at the picture's size),
/// with its view as the pass samples it at its heap index and its storage view.
struct UiScale {
    k: Option<Merge>,
    failed: bool,
    img: Option<(NImage, vk::ImageView, u32, vk::ImageView)>,
}

/// The output pass's HUD layer (`layer`, a storage view of it, at `size`) drawn at `factor` of
/// its size about the picture's centre into native's image, by the UI scale kernel in a hook
/// before the pass (`Front::ui_scale`): that image's heap index (sampled), for the pass's record
/// in the layer's place, and its storage view (frame generation's UI alpha is taken from it).
pub fn ui_scaled(ex: &mut Exec, img: &mut super::images::Reg, layer: vk::ImageView, size: (u32, u32), factor: f32) -> Result<(u32, vk::ImageView), String> {
    use rdna::translate::NumClass;
    use rdna::translate::native::HEAP_SAMPLED;
    let mut g = UP.lock().unwrap_or_else(|e| e.into_inner());
    let up = g.get_or_insert_with(Up::new);
    let u = &mut up.ui;
    if u.failed {
        return Err("the UI scale kernel could not be made".into());
    }
    if u.k.is_none() {
        let device = ex.gpu.device.clone();
        let gpu = &ex.gpu;
        match Merge::uiscale(&device, |spirv, layout| gpu.compute_pipeline(spirv, layout).map(|(p, _)| p)) {
            Ok(m) => u.k = Some(m),
            Err(e) => {
                u.failed = true;
                return Err(format!("the UI scale kernel could not be made: {e}"));
            }
        }
    }
    if u.img.as_ref().is_some_and(|i| (i.0.desc.width, i.0.desc.height) != size) {
        let (n, v, _, sv) = u.img.take().expect("checked");
        // (Its heap index stays this kind's: taken again for the next size.)
        ex.retire_image(n, vec![v, sv]);
    }
    if u.img.is_none() {
        let desc = ImageDesc { format: vk::Format::R16G16B16A16_SFLOAT, width: size.0, height: size.1, layers: 1, levels: 1, ty3d: false, cube: false };
        let n = ex.make_image(&desc)?;
        if !n.storage {
            ex.retire_image(n, Vec::new());
            return Err("no storage image for the scaled HUD layer".into());
        }
        let v = match ex.image_view(&n, vk::ImageViewType::TYPE_2D, n.desc.format, vk::ComponentMapping::default(), 0, 1, 0, 1, false) {
            Ok(v) => v,
            Err(e) => {
                ex.retire_image(n, Vec::new());
                return Err(format!("the scaled HUD layer's view: {e}"));
            }
        };
        let sv = match ex.image_view(&n, vk::ImageViewType::TYPE_2D, n.desc.format, vk::ComponentMapping::default(), 0, 1, 0, 1, true) {
            Ok(v) => v,
            Err(e) => {
                ex.retire_image(n, vec![v]);
                return Err(format!("the scaled HUD layer's storage view: {e}"));
            }
        };
        let Some(i) = img.own_index(false, NumClass::Float) else {
            ex.retire_image(n, vec![v, sv]);
            return Err("no heap index left for the scaled HUD layer".into());
        };
        ex.heap_put_ordered(HEAP_SAMPLED, i, v, vk::Sampler::null());
        crate::info!("native exec: Menu & HUD Size: the scaled HUD layer's image made at {}x{}", size.0, size.1);
        u.img = Some((n, v, i, sv));
    }
    let (index, out) = u.img.as_ref().map(|i| (i.2, i.3)).expect("made");
    let k = u.k.as_mut().expect("made");
    let set = k.set_once([layer, out, out])?;
    let (pipeline, layout, pool) = (k.pipeline, k.layout, k.pool());
    let pc = [size.0, size.1, (1.0 / factor).to_bits(), 0, 0, 0, 0];
    let device = ex.gpu.device.clone();
    let dev = device.clone();
    let r = ex.hook_tagged(TAG_UI_SCALE, Box::new(move |cb| unsafe { Merge::record_mask(&dev, cb, pipeline, layout, set, pc) }));
    ex.retire_fn(Box::new(move || Merge::free_sets(&device, pool, &[set])));
    r.map(|()| (index, out))
}

/// The HUD's layer (`layer`, a storage view of it, `size`) into frame generation's UI alpha
/// (`ui`, its storage view) by the mask kernel, in a hook after the output pass's second draw:
/// the largest of the layer's four channels, at most 1 (a HUD element drawn adding light has no
/// alpha of its own, and the guide asks a non-zero alpha wherever the UI is).
pub fn fg_ui_alpha(ex: &mut Exec, layer: vk::ImageView, size: (u32, u32), ui: vk::ImageView) -> Result<(), String> {
    let mut g = UP.lock().unwrap_or_else(|e| e.into_inner());
    let up = g.get_or_insert_with(Up::new);
    if up.mask_failed {
        return Err("the mask kernel could not be made".into());
    }
    if up.mask_k.is_none() {
        let device = ex.gpu.device.clone();
        let gpu = &ex.gpu;
        match Merge::mask(&device, |spirv, layout| gpu.compute_pipeline(spirv, layout).map(|(p, _)| p)) {
            Ok(m) => up.mask_k = Some(m),
            Err(e) => {
                up.mask_failed = true;
                return Err(format!("the mask kernel could not be made: {e}"));
            }
        }
    }
    let k = up.mask_k.as_mut().expect("made");
    let set = k.set_once([layer, ui, ui])?;
    let (pipeline, layout, pool) = (k.pipeline, k.layout, k.pool());
    let one = 1.0f32.to_bits();
    let pc = [size.0, size.1, one, one, one, one, one];
    let device = ex.gpu.device.clone();
    let dev = device.clone();
    let r = ex.hook_tagged(TAG_FG_IN, Box::new(move |cb| unsafe { Merge::record_mask(&dev, cb, pipeline, layout, set, pc) }));
    ex.retire_fn(Box::new(move || Merge::free_sets(&device, pool, &[set])));
    r
}

/// The output pass drew frame generation's inputs of display buffer `base` at flip `flip`.
pub fn fg_in_drawn(base: u64, flip: u64) {
    let mut g = UP.lock().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_with(Up::new).fg_in.drawn = Some((base, flip));
}

/// Frame generation's inputs drawn with display buffer `base`'s picture since its last copy
/// (taken): the HUD-less picture's and the UI alpha's images, their size, the HUD-less
/// picture's format and the UI's.
pub fn fg_in_take(base: u64) -> Option<(vk::Image, vk::Image, (u32, u32), vk::Format, vk::Format)> {
    let mut g = UP.lock().unwrap_or_else(|e| e.into_inner());
    let f = &mut g.as_mut()?.fg_in;
    if f.drawn.is_none_or(|d| d.0 != base) {
        return None;
    }
    f.drawn = None;
    let (h, u) = (f.hudless.as_ref()?, f.ui.as_ref()?);
    Some((h.0.image, u.0.image, (h.0.desc.width, h.0.desc.height), h.0.desc.format, u.0.desc.format))
}

/// The evaluations that failed on the recording side (said there, the first few).
static RECORD_FAILS: AtomicU64 = AtomicU64::new(0);

/// The TAA's images and constants as its record names them (`Front::upscale_taa`).
pub struct TaaInputs {
    pub color: (crate::gpu::images::ImageKey, Img),
    pub depth: (crate::gpu::images::ImageKey, Img),
    pub motion: (crate::gpu::images::ImageKey, Img),
    pub output: (crate::gpu::images::ImageKey, Img),
    /// A storage view of the TAA output made for this evaluation (retired after it).
    pub output_view: vk::ImageView,
    /// The exposure's device address (0: none found).
    pub exposure: u64,
    /// The exposure as the title wrote it for this dispatch (0: not read).
    pub exposure_value: f32,
    /// The title's mask of what its TAA takes mostly from the current frame (`TAA_MASK`).
    pub mask: Option<(crate::gpu::images::ImageKey, Img)>,
    /// A storage view of it made for this evaluation (retired after it).
    pub mask_view: Option<vk::ImageView>,
    /// A storage view of the motion vectors made for this evaluation (retired after it).
    pub motion_view: Option<vk::ImageView>,
}

/// The title's TAA's resource that is its mask (R8G8B8A8_UNORM at the render size, written by
/// the transparent effects drawn after the opaque scene): its red channel narrows the TAA's
/// clamp of its history toward the current frame (`1 - max(red, last frame's)` times the
/// neighbourhood's spread), and the TAA keeps it for the next frame in its output's alpha
/// (eboot's TAA program, 01.007.000; the run log's resource list of the TAA).
pub const TAA_MASK: usize = 8;

pub fn img_of(n: &NImage) -> Img {
    Img { image: n.image, view: vk::ImageView::null(), format: n.desc.format, width: n.desc.width, height: n.desc.height, levels: n.desc.levels }
}

pub(crate) fn lib_dir() -> std::path::PathBuf {
    match std::env::var_os("DS_UPSCALER_DIR") {
        Some(d) => d.into(),
        None => crate::paths().upscalers(),
    }
}

/// Sampled views of an evaluation's inputs for the SDKs that take views (DLSS, XeSS): the
/// colour's, the depth's of its depth aspect, the motion vectors', the reactive mask's; the
/// output's storage view `out_view`. Each view made is pushed to `views` (retired with the frame).
fn input_views(dev: &ash::Device, e: &mut Eval, views: &mut Vec<vk::ImageView>, out_view: vk::ImageView) -> Result<(), String> {
    let view = |i: &Img, aspect: vk::ImageAspectFlags| -> Result<vk::ImageView, String> {
        let range = vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
        let ci = vk::ImageViewCreateInfo::default().image(i.image).view_type(vk::ImageViewType::TYPE_2D).format(i.format).subresource_range(range).push_next(&mut usage);
        // SAFETY: a view of a live image of the executor's, retired with the frame.
        unsafe { dev.create_image_view(&ci, None) }.map_err(|err| format!("a view of an image the upscaler reads ({:?}): {err}", i.format))
    };
    e.color.view = view(&e.color, vk::ImageAspectFlags::COLOR)?;
    views.push(e.color.view);
    e.depth.view = view(&e.depth, vk::ImageAspectFlags::DEPTH)?;
    views.push(e.depth.view);
    e.motion.view = view(&e.motion, vk::ImageAspectFlags::COLOR)?;
    views.push(e.motion.view);
    if let Some(r) = e.reactive.as_mut() {
        r.view = view(r, vk::ImageAspectFlags::COLOR)?;
        views.push(r.view);
    }
    e.output.view = out_view;
    Ok(())
}

/// Sampled views of frame generation's inputs (the depth's of its depth aspect, the motion
/// vectors'), retired with the frame by the caller.
fn fg_views(dev: &ash::Device, depth: Img, motion: Img) -> Result<(Img, Img), String> {
    let view = |i: &Img, aspect: vk::ImageAspectFlags| -> Result<vk::ImageView, String> {
        let range = vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
        let ci = vk::ImageViewCreateInfo::default().image(i.image).view_type(vk::ImageViewType::TYPE_2D).format(i.format).subresource_range(range).push_next(&mut usage);
        // SAFETY: a view of a live image of the executor's, retired with the frame.
        unsafe { dev.create_image_view(&ci, None) }.map_err(|err| format!("a view of an image frame generation reads ({:?}): {err}", i.format))
    };
    let mut d = depth;
    let mut m = motion;
    d.view = view(&depth, vk::ImageAspectFlags::DEPTH)?;
    m.view = match view(&motion, vk::ImageAspectFlags::COLOR) {
        Ok(v) => v,
        Err(e) => {
            // SAFETY: made above, used by nothing yet.
            unsafe { dev.destroy_image_view(d.view, None) };
            return Err(e);
        }
    };
    Ok((d, m))
}

/// The view Streamline's constants take of this frame for frame generation: as DLSS's (the
/// jitter as the image's shift), the title's vectors' scale.
fn fg_view(render: (u32, u32), jitter: (f32, f32), reset: bool, cam: Option<crate::jitter::Cam>) -> ::native::upscale::dlss::View {
    ::native::upscale::dlss::View {
        render,
        jitter,
        mv_scale: (-(render.0 as f32), -(render.1 as f32)),
        near: cam.map_or(0.1, |c| c.near),
        far: cam.map_or(3000.0, |c| c.far),
        fov_y: cam.map_or(0.75, |c| c.fov_y),
        reset,
        camera: cam.map(|c| ::native::upscale::dlss::Camera { proj: c.proj, pos: c.pos, right: c.right, up: c.up, fwd: c.fwd }),
    }
}

/// Frame generation's inputs of a frame whose picture the title's TAA makes (no upscaler runs):
/// the motion vectors' finite copy made by the motion kernel in a hook of its own, then the
/// frame's constants and its depth and copy tagged there (`framegen::tag_frame`).
/// Whether image `i` covers `size` (the upscalers and frame generation read depth and vectors
/// by pixel). (Until 2026-12-11 the menu's character view met its TAA with its background's
/// 640x360 depth under its 2560x1440 colour: not the title's way but the lister's T#s read after
/// the background's block copy had landed, `exec::Run::turn_tsharps`.)
fn covers(i: &Img, size: (u32, u32)) -> bool {
    i.width >= size.0 && i.height >= size.1
}

/// The jitter of view `j` in pixels of a colour of `render` (x right, y down): the title's
/// offset in clip units, its scale half a pixel's width or less, made pixels of the render
/// size.
fn jitter_px(j: Option<crate::jitter::Jitter>, render: (u32, u32)) -> (f32, f32) {
    let p = j.map_or((0.0, 0.0), |j| (j.x * j.scale.0 * render.0 as f32, -j.y * j.scale.1 * render.1 as f32));
    let s = AB_JIT_SIGN.load(Relaxed);
    (if s & 1 != 0 { -p.0 } else { p.0 }, if s & 2 != 0 { -p.1 } else { p.1 })
}

/// Test (`native set jitsign <n>`): the jitter every upscaler and frame generation is told,
/// negated in x (bit 0) and in y (bit 1) on top of each one's own convention.
pub static AB_JIT_SIGN: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The jitter of flip `flip`'s view where it is beyond half a pixel at its colour's size
/// `render`: the view was made for another render size (the frame a change of size reaches
/// first). The upscalers take offsets within half a pixel: XeSS refused such a frame and was not
/// used again (run 20261211-075205).
fn jitter_beyond(flip: u64, render: (u32, u32)) -> Option<(f32, f32)> {
    let j = jitter_px(crate::jitter::for_flip(flip), render);
    (j.0.abs() > 0.5 || j.1.abs() > 0.5).then_some(j)
}

fn fg_alone(ex: &mut Exec, up: &mut Up, flip: u64, t: &TaaInputs) {
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let say = |e: String| {
        if SAID.fetch_add(1, Relaxed) < 4 {
            crate::warn!("native framegen: frame {} without its inputs: {e}", super::framegen::index_at_taa(flip));
        }
    };
    let Some(mvv) = t.motion_view else {
        say(format!("no storage view of the motion vectors ({:?})", t.motion.1.format));
        return;
    };
    let render = (t.color.1.width, t.color.1.height);
    if !covers(&t.depth.1, render) || !covers(&t.motion.1, render) {
        // (Its copies and tags would read past the depth's edge: in run 20261211-072234 the
        // staging's copy of a menu's frame lost the device.)
        super::framegen::inputs_note(format!("a frame whose depth ({}x{}) or vectors ({}x{}) do not cover its {}x{} colour: no inputs", t.depth.1.width, t.depth.1.height, t.motion.1.width, t.motion.1.height, render.0, render.1));
        return;
    }
    let j = crate::jitter::for_flip(flip);
    let jitter = jitter_px(j, render);
    let cam = j.and_then(|j| j.cam).or(up.last_cam);
    let reset = match (cam, up.last_cam) {
        (Some(c), Some(l)) => cut_of(&c, &l).is_some(),
        _ => true,
    };
    up.last_cam = cam;
    let view = fg_view(render, jitter, reset, cam);
    let (ci, cv) = match up.motion_for(ex, (t.motion.1.width, t.motion.1.height)) {
        Ok(x) => x,
        Err(e) => return say(e),
    };
    let k = up.motion_k.as_mut().expect("made by motion_for");
    let set = match k.set_once([mvv, cv, cv]) {
        Ok(s) => s,
        Err(e) => return say(e),
    };
    let (pipeline, layout, pool) = (k.pipeline, k.layout, k.pool());
    let pc = [t.motion.1.width, t.motion.1.height, u32::from(AB_MV_CLEAN.load(Relaxed) != 0), 0, 0, 0, 0];
    let device = ex.gpu.device.clone();
    let (depth, motion) = match fg_views(&device, t.depth.1, ci) {
        Ok(x) => x,
        Err(e) => {
            let d = device.clone();
            ex.retire_fn(Box::new(move || Merge::free_sets(&d, pool, &[set])));
            return say(e);
        }
    };
    let f = super::framegen::index_at_taa(flip);
    let dev = device.clone();
    // (DLSS-G's tags, or FSR frame generation's copies of the depth and the vectors' copy.)
    let dlss_g = super::framegen::loaded();
    let stage = super::fsrfg::stage_for(ex, u64::from(f), &view, depth, motion);
    let r = ex.hook_tagged(TAG_FG, Box::new(move |cb| {
        let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ)];
        unsafe {
            Merge::record_mask(&dev, cb, pipeline, layout, set, pc);
            dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &mb, &[], &[]);
        }
        if dlss_g && let Err(e) = super::framegen::tag_frame(cb, f, &view, depth, motion) {
            super::framegen::tag_failed(f, &e);
        }
        if let Some(s) = &stage {
            s.record(&dev, cb);
        }
        sl_messages();
    }));
    if let Err(e) = r {
        say(format!("the hook could not be recorded: {e}"));
    }
    ex.retire_views(vec![depth.view, motion.view]);
    ex.retire_fn(Box::new(move || Merge::free_sets(&device, pool, &[set])));
}

/// A cut between the camera `c` and the last one `l`: why (a jump of place, direction or field of
/// view), None for none.
fn cut_of(c: &crate::jitter::Cam, l: &crate::jitter::Cam) -> Option<String> {
    let d = ((c.pos[0] - l.pos[0]).powi(2) + (c.pos[1] - l.pos[1]).powi(2) + (c.pos[2] - l.pos[2]).powi(2)).sqrt();
    let dot = c.fwd[0] * l.fwd[0] + c.fwd[1] * l.fwd[1] + c.fwd[2] * l.fwd[2];
    if d > CUT_METRES {
        Some(format!("the camera moved {d:.1} m"))
    } else if dot < CUT_COS {
        Some(format!("the camera turned {:.0} degrees", dot.clamp(-1.0, 1.0).acos().to_degrees()))
    } else if (c.fov_y / l.fov_y - 1.0).abs() > 0.2 {
        Some(format!("the field of view went from {:.1} to {:.1} degrees", l.fov_y.to_degrees(), c.fov_y.to_degrees()))
    } else {
        None
    }
}

impl Up {
    fn new() -> Up {
        Up { ui: UiScale { k: None, failed: false, img: None }, fsr: None, dlss: None, xess: None, failed: [None, None, None, None], last_choice: Choice::Off, dlss_range: None, xess_range: None, merge: None, out: None, last: None, last_flip: 0, seen: [vk::Image::null(); 3], evals: 0, out_index: None, last_size: ((0, 0), (0, 0)), last_logged: ((0, 0), (0, 0)), view: (0, 0, 0), comp: None, tiles: None, chain: Vec::new(), last_cam: None, last_expo: 0.0, cuts: 0, resets: 0, expo_watch: None, expo: None, mask_k: None, mask_failed: false, react: None, motion_k: None, motion_failed: false, mclean: None, fg_in: FgIn { hudless: None, ui: None, empty: None, drawn: None } }
    }

    /// Upscaler `c` cannot run: said once, the title's TAA from now on while it is chosen.
    fn fail(&mut self, c: Choice, e: String) {
        crate::warn!("native upscaler: {e}: the title's TAA while {} is chosen", c.name());
        set_failed(c);
        self.failed[c as usize] = Some(e);
    }

    /// Whether the title's TAA at `w`x`h` in flip `flip` is the scene's: the size the display mode
    /// renders at, the scene's last or a larger one, or any once the scene's has not run for
    /// `VIEW_HOLD` flips.
    fn scene_view(&mut self, w: u32, h: u32, flip: u64) -> bool {
        let (vw, vh, at) = self.view;
        let scene = (w, h) == (vw, vh) || (w, h) == crate::dispmode::render_size() || u64::from(w) * u64::from(h) > u64::from(vw) * u64::from(vh) || flip > at + VIEW_HOLD;
        if scene {
            if (w, h) != (vw, vh) && vw != 0 {
                crate::info!("native upscaler: the scene's view is {w}x{h} now (it was {vw}x{vh}, last at flip {at})");
            }
            self.view = (w, h, flip);
        }
        scene
    }

    /// Upscaler `c` and the merge, made at their first use: Ok(false) while DLSS waits for its
    /// first frame presented through Streamline.
    fn ready(&mut self, ex: &mut Exec, c: Choice) -> Result<bool, String> {
        if let Some(e) = &self.failed[c as usize] {
            return Err(e.clone());
        }
        match c {
            Choice::Off => return Err("no upscaler chosen".into()),
            Choice::Fsr if self.fsr.is_none() => {
                let g = &ex.gpu;
                match Fsr::load(&lib_dir(), &g.instance, g.device.handle(), g.pdev) {
                    Ok(f) => {
                        crate::info!("native upscaler: FSR's loader from {} (signed by {})", lib_dir().display(), f.signer);
                        self.fsr = Some(Arc::new(Mutex::new(f)));
                    }
                    Err(e) => {
                        let e = format!("FSR could not be started: {e}");
                        self.fail(c, e.clone());
                        return Err(e);
                    }
                }
            }
            Choice::Dlss => {
                let Some(sl) = SL.get().filter(|_| SL_DEVICE.load(Relaxed)) else {
                    let e = "DLSS is not offered on this PC".to_string();
                    self.fail(c, e.clone());
                    return Err(e);
                };
                if !SL_PRESENTED.load(Relaxed) {
                    return Ok(false);
                }
                if self.dlss.is_none() {
                    let d = Dlss::new(sl);
                    sl_messages();
                    match d {
                        Ok(d) => {
                            crate::info!("native upscaler: DLSS's functions from Streamline");
                            self.dlss = Some(Arc::new(Mutex::new(d)));
                        }
                        Err(e) => {
                            let e = format!("DLSS could not be started: {e}");
                            self.fail(c, e.clone());
                            return Err(e);
                        }
                    }
                }
            }
            Choice::Xess if self.xess.is_none() => {
                let Some(lib) = XESS_LIB.get().filter(|_| XESS_DEVICE.load(Relaxed)) else {
                    let e = "XeSS is not offered on this PC".to_string();
                    self.fail(c, e.clone());
                    return Err(e);
                };
                let g = &ex.gpu;
                let warm = XESS_WARM.lock().unwrap_or_else(|e| e.into_inner()).take();
                let ahead = warm.is_some();
                self.xess = Some(Arc::new(Mutex::new(warm.unwrap_or_else(|| Xess::new(lib.clone(), g.instance.handle(), g.pdev, g.device.handle())))));
                crate::info!("native upscaler: XeSS's functions from its library (signed by {}){}", lib.signer, if ahead { ", its pipelines built ahead" } else { "" });
            }
            Choice::Fsr | Choice::Xess => {}
        }
        if self.merge.is_none() {
            let device = ex.gpu.device.clone();
            let gpu = &ex.gpu;
            match Merge::new(&device, |spirv, layout| gpu.compute_pipeline(spirv, layout).map(|(p, _)| p)) {
                Ok(m) => self.merge = Some(m),
                Err(e) => {
                    let e = format!("the upscalers' merge kernel could not be made: {e}");
                    self.fail(c, e.clone());
                    return Err(e);
                }
            }
        }
        Ok(true)
    }

    /// The output image at `size` (`format`), made again when the size changes (the old one
    /// retired with its views; its heap index is not given again).
    /// The exposure's image (made once).
    fn expo_img(&mut self, ex: &mut Exec) -> Result<Img, String> {
        if let Some((n, v)) = &self.expo {
            return Ok(Img { view: *v, ..img_of(n) });
        }
        let d = ImageDesc { format: vk::Format::R32_SFLOAT, width: 1, height: 1, layers: 1, levels: 1, ty3d: false, cube: false };
        let n = ex.make_image(&d)?;
        let v = match ex.image_view(&n, vk::ImageViewType::TYPE_2D, d.format, vk::ComponentMapping::default(), 0, 1, 0, 1, false) {
            Ok(v) => v,
            Err(e) => {
                ex.retire_image(n, Vec::new());
                return Err(e);
            }
        };
        let img = Img { view: v, ..img_of(&n) };
        self.expo = Some((n, v));
        Ok(img)
    }

    /// The mask kernel and the reactive mask image at `size` (made at the first use and at a
    /// change of size; R16_SFLOAT where the device takes it as a storage image, else R32_SFLOAT:
    /// Streamline's Vulkan side does not know R8_UNORM, `dlss::sl_knows`).
    fn react_for(&mut self, ex: &mut Exec, size: (u32, u32)) -> Result<(Img, vk::ImageView), String> {
        if self.mask_failed {
            return Err("the mask kernel could not be made".into());
        }
        if self.mask_k.is_none() {
            let device = ex.gpu.device.clone();
            let gpu = &ex.gpu;
            match Merge::mask(&device, |spirv, layout| gpu.compute_pipeline(spirv, layout).map(|(p, _)| p)) {
                Ok(m) => self.mask_k = Some(m),
                Err(e) => {
                    self.mask_failed = true;
                    return Err(format!("the mask kernel could not be made: {e}"));
                }
            }
        }
        if let Some((n, v)) = &self.react
            && (n.desc.width, n.desc.height) == size
        {
            return Ok((img_of(n), *v));
        }
        if let Some((n, v)) = self.react.take() {
            if let Some(m) = self.mask_k.as_mut() {
                let sets = m.forget(v);
                if !sets.is_empty() {
                    let (device, pool) = (ex.gpu.device.clone(), m.pool());
                    ex.retire_fn(Box::new(move || Merge::free_sets(&device, pool, &sets)));
                }
            }
            ex.retire_image(n, vec![v]);
        }
        let mut made = None;
        for format in [vk::Format::R16_SFLOAT, vk::Format::R32_SFLOAT] {
            let d = ImageDesc { format, width: size.0, height: size.1, layers: 1, levels: 1, ty3d: false, cube: false };
            let n = ex.make_image(&d)?;
            if n.storage {
                made = Some((n, d));
                break;
            }
            ex.retire_image(n, Vec::new());
        }
        let Some((n, d)) = made else { return Err("no storage image for the reactive mask".into()) };
        let v = match ex.image_view(&n, vk::ImageViewType::TYPE_2D, d.format, vk::ComponentMapping::default(), 0, 1, 0, 1, true) {
            Ok(v) => v,
            Err(e) => {
                ex.retire_image(n, Vec::new());
                return Err(e);
            }
        };
        crate::info!("native upscaler: the reactive mask's image made at {}x{} ({:?})", size.0, size.1, d.format);
        let img = img_of(&n);
        self.react = Some((n, v));
        Ok((img, v))
    }

    /// The motion kernel and its copy of the motion vectors at `size` (made at the first use and
    /// at a change of size; R16G16_SFLOAT, the title's, where the device takes it as a storage
    /// image, else R32G32_SFLOAT).
    fn motion_for(&mut self, ex: &mut Exec, size: (u32, u32)) -> Result<(Img, vk::ImageView), String> {
        if self.motion_failed {
            return Err("the motion kernel could not be made".into());
        }
        if self.motion_k.is_none() {
            let device = ex.gpu.device.clone();
            let gpu = &ex.gpu;
            match Merge::motion(&device, |spirv, layout| gpu.compute_pipeline(spirv, layout).map(|(p, _)| p)) {
                Ok(m) => self.motion_k = Some(m),
                Err(e) => {
                    self.motion_failed = true;
                    return Err(format!("the motion kernel could not be made: {e}"));
                }
            }
        }
        if let Some((n, v)) = &self.mclean
            && (n.desc.width, n.desc.height) == size
        {
            return Ok((img_of(n), *v));
        }
        if let Some((n, v)) = self.mclean.take() {
            if let Some(m) = self.motion_k.as_mut() {
                let sets = m.forget(v);
                if !sets.is_empty() {
                    let (device, pool) = (ex.gpu.device.clone(), m.pool());
                    ex.retire_fn(Box::new(move || Merge::free_sets(&device, pool, &sets)));
                }
            }
            ex.retire_image(n, vec![v]);
        }
        let mut made = None;
        for format in [vk::Format::R16G16_SFLOAT, vk::Format::R32G32_SFLOAT] {
            let d = ImageDesc { format, width: size.0, height: size.1, layers: 1, levels: 1, ty3d: false, cube: false };
            let n = ex.make_image(&d)?;
            if n.storage {
                made = Some((n, d));
                break;
            }
            ex.retire_image(n, Vec::new());
        }
        let Some((n, d)) = made else { return Err("no storage image for the motion vectors' copy".into()) };
        let v = match ex.image_view(&n, vk::ImageViewType::TYPE_2D, d.format, vk::ComponentMapping::default(), 0, 1, 0, 1, true) {
            Ok(v) => v,
            Err(e) => {
                ex.retire_image(n, Vec::new());
                return Err(e);
            }
        };
        crate::info!("native upscaler: the motion vectors' copy made at {}x{} ({:?})", size.0, size.1, d.format);
        let img = img_of(&n);
        self.mclean = Some((n, v));
        Ok((img, v))
    }

    fn out_for(&mut self, ex: &mut Exec, size: (u32, u32)) -> Result<(Img, vk::ImageView), String> {
        if let Some((n, v)) = &self.out
            && (n.desc.width, n.desc.height) == size
        {
            return Ok((img_of(n), *v));
        }
        if let Some((n, v)) = self.out.take() {
            self.forget_view(ex, v);
            let mut views = vec![v];
            views.extend(self.out_index.take().map(|(sv, _)| sv));
            ex.retire_image(n, views);
        }
        let d = ImageDesc { format: vk::Format::R16G16B16A16_SFLOAT, width: size.0, height: size.1, layers: 1, levels: 1, ty3d: false, cube: false };
        let n = ex.make_image(&d)?;
        if !n.storage {
            ex.retire_image(n, Vec::new());
            return Err("the upscaler's output image cannot be a storage image".into());
        }
        let v = match ex.image_view(&n, vk::ImageViewType::TYPE_2D, d.format, vk::ComponentMapping::default(), 0, 1, 0, 1, true) {
            Ok(v) => v,
            Err(e) => {
                ex.retire_image(n, Vec::new());
                return Err(e);
            }
        };
        crate::info!("native upscaler: its output image made at {}x{}", size.0, size.1);
        let img = img_of(&n);
        self.out = Some((n, v));
        Ok((img, v))
    }

    /// The output image's sampled view in an own heap index (stage B), made once per image.
    fn out_sampled(&mut self, ex: &mut Exec, img: &mut super::images::Reg) -> Result<u32, String> {
        if let Some((_, i)) = self.out_index {
            return Ok(i);
        }
        let Some((n, _)) = self.out.as_ref() else { return Err("no output image".into()) };
        let v = ex.image_view(n, vk::ImageViewType::TYPE_2D, n.desc.format, vk::ComponentMapping::default(), 0, 1, 0, 1, false)?;
        let Some(i) = img.own_index(false, rdna::translate::NumClass::Float) else {
            ex.retire_views(vec![v]);
            return Err("no heap index left for the upscaler's output".into());
        };
        ex.heap_put_ordered(rdna::translate::native::HEAP_SAMPLED, i, v, vk::Sampler::null());
        self.out_index = Some((v, i));
        Ok(i)
    }

    /// The merge's sets that use `view` freed once the GPU is done with them.
    fn forget_view(&mut self, ex: &mut Exec, view: vk::ImageView) {
        if let Some(m) = self.merge.as_mut() {
            let sets = m.forget(view);
            if !sets.is_empty() {
                let (device, pool) = (ex.gpu.device.clone(), m.pool());
                ex.retire_fn(Box::new(move || Merge::free_sets(&device, pool, &sets)));
            }
        }
    }
}

/// After the title's TAA dispatch at flip `flip`: the chosen upscaler's evaluation of the TAA's
/// inputs into its own image, then the merge of its colour (times the exposure) with the TAA
/// output's alpha, recorded as one hook among the executor's commands. At the render size
/// (native anti-aliasing, NATIVE-UPSCALERS.md stage A) the merge writes the TAA output; above it
/// (stage B: the display mode's upscaler output, `dispmode::upscale_output`) the upscaler's own
/// image, which this frame's composite then draws from at that size (`PLAN`,
/// `Front::upscale_composite`).
pub fn after_taa(ex: &mut Exec, img: &mut super::images::Reg, flip: u64, t: &TaaInputs) {
    let taa_view = t.output_view;
    // (FSR frame generation's staging freed once it is off.)
    super::fsrfg::stage_release(ex);
    let ch = choice();
    let mut g = UP.lock().unwrap_or_else(|e| e.into_inner());
    let up = g.get_or_insert_with(Up::new);
    if ch != Choice::Off && AB_UP_FAIL.swap(0, Relaxed) == 1 {
        up.fail(ch, "a test (`native set upfail 1`)".into());
    }
    // (DLSS's viewports left by a change of size, freed once the GPU is past this frame: their
    // last evaluations were recorded before it.)
    let stale = std::mem::take(&mut *DLSS_STALE.lock().unwrap_or_else(|e| e.into_inner()));
    if !stale.is_empty() {
        ex.retire_fn(Box::new(move || {
            if let Some(sl) = SL.get() {
                for v in stale {
                    if let Err(e) = sl.free_viewport(v) {
                        crate::warn!("native upscaler: DLSS's viewport {v}: {e}");
                    }
                }
            }
        }));
    }
    let (c, o) = (&t.color.1, &t.output.1);
    let why = match up.ready(ex, ch) {
        Err(_) => None,
        Ok(false) => Some("DLSS waits for a frame presented through Streamline".to_string()),
        Ok(true) if (c.width, c.height) != (o.width, o.height) => Some(format!("its colour at {}x{} and its output at {}x{}", c.width, c.height, o.width, o.height)),
        Ok(true) if !up.scene_view(o.width, o.height, flip) => Some(format!("at {}x{} not the scene's view ({:?}; the render size {:?})", o.width, o.height, up.view, crate::dispmode::render_size())),
        Ok(true) if !covers(&t.depth.1, (c.width, c.height)) || !covers(&t.motion.1, (c.width, c.height)) => Some(format!("its depth at {}x{} and its vectors at {}x{} under its colour at {}x{}", t.depth.1.width, t.depth.1.height, t.motion.1.width, t.motion.1.height, c.width, c.height)),
        Ok(true) => Some(jitter_beyond(flip, (c.width, c.height)).map_or(String::new(), |j| format!("its jitter {:+.3}, {:+.3} px at {}x{}: beyond half a pixel (its view made for another render size)", j.0, j.1, c.width, c.height))),
    };
    if why.as_ref().is_none_or(|w| !w.is_empty()) {
        // (Passed over: said the first time and then at powers of two.)
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Relaxed) + 1;
        if let Some(w) = why.filter(|_| n.is_power_of_two()) {
            crate::info!("native upscaler: the title's TAA at flip {flip} left alone ({n} so far): {w}");
        }
        ex.retire_views(vec![taa_view]);
        // (Frame generation's inputs all the same, the scene's: the title's TAA makes the
        // picture.)
        let (vw, vh, _) = up.view;
        if (super::framegen::loaded() || super::fsrfg::on()) && ((o.width, o.height) == (vw, vh) || (o.width, o.height) == crate::dispmode::render_size()) {
            fg_alone(ex, up, flip, t);
        }
        return;
    }
    let render = (c.width, c.height);
    // (The output: the display mode's upscaler output above the render size, else the render
    // size itself.)
    let size = crate::dispmode::upscale_output().filter(|&(w, h)| w >= render.0 && h >= render.1 && (w, h) != render).unwrap_or(render);
    let staged = size != render;
    let (out, out_view) = match up.out_for(ex, size) {
        Ok(x) => x,
        Err(e) => {
            up.fail(ch, e);
            ex.retire_views(vec![taa_view]);
            return;
        }
    };
    // (Stage B: the output's sampled view in the heap, where the composite's patched record
    // reads it.)
    let up_index = if staged {
        match up.out_sampled(ex, img) {
            Ok(i) => Some(i),
            Err(e) => {
                up.fail(ch, e);
                ex.retire_views(vec![taa_view]);
                return;
            }
        }
    } else {
        None
    };
    let Some(merge) = up.merge.as_mut() else {
        ex.retire_views(vec![taa_view]);
        return;
    };
    let set = match merge.set_once([out_view, taa_view, if staged { out_view } else { taa_view }]) {
        Ok(s) => s,
        Err(e) => {
            ex.retire_views(vec![taa_view]);
            crate::warn!("native upscaler: {e}");
            return;
        }
    };
    let (pipeline, layout, pool) = (merge.pipeline, merge.layout, merge.pool());
    // (The jitter of the frame whose TAA this is: the title's offset in clip units, its scale
    // half a pixel's width or less, made pixels of the render size; y down.)
    let j = crate::jitter::for_flip(flip);
    let jitter = jitter_px(j, render);
    let now = Instant::now();
    let images = [t.color.1.image, t.depth.1.image, t.motion.1.image];
    // (The view's camera, read once its constants were written whole: the frame before's while
    // it is not yet; a cut, a jump of the camera's place or direction or of its field of view,
    // starts a new history.)
    let cam = j.and_then(|j| j.cam).or(up.last_cam);
    let cut = match (cam, up.last_cam) {
        (Some(c), Some(l)) => {
            let why = cut_of(&c, &l);
            if why.is_some() {
                up.cuts += 1;
            }
            why
        }
        _ => None,
    };
    up.last_cam = cam;
    // (Each new history with its reasons: the first 64, then at powers of two.)
    let mut why_new: Vec<String> = Vec::new();
    if up.evals == 0 {
        why_new.push("the first evaluation".into());
    }
    if let Some(w) = &cut {
        why_new.push(format!("a cut ({w})"));
    }
    if up.evals > 0 && up.seen != images {
        let names = ["colour", "depth", "motion vectors"];
        let changed: Vec<&str> = (0..3).filter(|&i| up.seen[i] != images[i]).map(|i| names[i]).collect();
        why_new.push(format!("other images ({})", changed.join(", ")));
    }
    if up.evals > 0 && flip > up.last_flip + 2 {
        why_new.push(format!("no evaluation since flip {}", up.last_flip));
    }
    if up.evals > 0 && up.last_size != (render, size) {
        why_new.push(format!("the sizes {:?} after {:?}", (render, size), up.last_size));
    }
    if up.evals > 0 && up.last_choice != ch {
        why_new.push(format!("{} after {}", ch.name(), up.last_choice.name()));
    }
    // (A jump of the exposure in one frame, a scene's own against another's, starts a new history
    // too: the title's eye adaptation moves it by a few percent a frame. GitHub issue 61's
    // session went from 82.7 to 833 at character creation two frames before the camera's cut,
    // and its character was then drawn white with black blotches with DLSS.)
    let ev = t.exposure_value;
    if up.evals > 0 && up.last_expo > 0.0 && ev > 0.0 && (ev / up.last_expo > EXPO_JUMP || up.last_expo / ev > EXPO_JUMP) {
        why_new.push(format!("the exposure went from {} to {ev}", up.last_expo));
    }
    if ev > 0.0 && ev.is_finite() {
        up.last_expo = ev;
    }
    let reset = !why_new.is_empty();
    if reset {
        up.resets += 1;
        if up.resets <= 64 || up.resets.is_power_of_two() {
            crate::info!("native upscaler: a new history at flip {flip} ({} so far, {} cuts): {}", up.resets, up.cuts, why_new.join(", "));
        }
    }
    up.last_choice = ch;
    let dt_ms = up.last.map_or(16.7, |l| (now - l).as_secs_f32() * 1000.0);
    up.last = Some(now);
    up.last_flip = flip;
    up.seen = images;
    up.last_size = (render, size);
    // (The title's exposure for the upscaler: copied from its TAA's constants in the mirror into
    // a 1x1 image before the evaluation; without them, the upscaler's own estimate.)
    let xess_own = ch == Choice::Xess && AB_XESS_EXPO.load(Relaxed) == 0;
    let expo = if t.exposure != 0 && AB_FSR_EXPO.load(Relaxed) == 1 && !xess_own {
        match up.expo_img(ex) {
            Ok(x) => Some((x, t.exposure - ex.mirror.address, ex.mirror.buffer)),
            Err(e) => {
                static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !SAID.swap(true, Relaxed) {
                    crate::warn!("native upscaler: no image for the exposure ({e}): FSR's own estimate");
                }
                None
            }
        }
    } else {
        None
    };
    // (The exposure each evaluation is given, copied for the CPU as well: its slot read once the
    // GPU is past this frame, a jump said.)
    if expo.is_some() && up.expo_watch.is_none() {
        match ex.gpu.buffer_cached(4 * EXPO_SLOTS) {
            Ok((b, _)) => up.expo_watch = Some(SendBuf(b)),
            Err(e) => {
                static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !SAID.swap(true, Relaxed) {
                    crate::warn!("native upscaler: no buffer for the exposure's watch: {e}");
                }
            }
        }
    }
    let watch = expo.and(up.expo_watch.as_ref()).map(|b| (b.0.buffer, b.0.ptr as usize, 4 * (flip % EXPO_SLOTS)));
    let mask = t.mask.map(|m| m.1);
    let mask_on = AB_FSR_MASK.load(Relaxed) != 0;
    if up.evals == 0 && (mask.is_none() || t.mask_view.is_none()) {
        crate::warn!("native upscaler: the title's TAA mask (r{TAA_MASK}) not found or without a storage view: no reactive mask");
    }
    // (The reactive mask: the kernel's from the title's mask.)
    let w = MASK_WEIGHTS;
    let kernel = match (mask, t.mask_view) {
        (Some(m), Some(mv)) if mask_on => match up.react_for(ex, (m.width, m.height)) {
            Ok((ri, rv)) => {
                let k = up.mask_k.as_mut().expect("made by react_for");
                match k.set_once([mv, rv, rv]) {
                    Ok(set) => Some((ri, set, k.pipeline, k.layout, k.pool(), [m.width, m.height, w[0].to_bits(), w[1].to_bits(), w[2].to_bits(), w[3].to_bits(), w[4].to_bits()])),
                    Err(e) => {
                        crate::warn!("native upscaler: {e}");
                        None
                    }
                }
            }
            Err(e) => {
                static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !SAID.swap(true, Relaxed) {
                    crate::warn!("native upscaler: no reactive mask: {e}");
                }
                None
            }
        },
        _ => None,
    };
    let reactive = kernel.as_ref().map(|k| k.0);
    let mask_rec = kernel.as_ref().map(|k| (k.1, k.2, k.3, k.5));
    let mask_free = kernel.as_ref().map(|k| (k.4, k.1));
    // (The motion vectors: the motion kernel's copy of the title's, each component that is not
    // finite made 0; without it the upscalers take the title's as they are.)
    let motion_kernel = match t.motion_view {
        Some(mvv) => match up.motion_for(ex, (t.motion.1.width, t.motion.1.height)) {
            Ok((ci, cv)) => {
                let k = up.motion_k.as_mut().expect("made by motion_for");
                match k.set_once([mvv, cv, cv]) {
                    Ok(set) => Some((ci, set, k.pipeline, k.layout, k.pool(), [t.motion.1.width, t.motion.1.height, u32::from(AB_MV_CLEAN.load(Relaxed) != 0), 0, 0, 0, 0])),
                    Err(e) => {
                        crate::warn!("native upscaler: {e}");
                        None
                    }
                }
            }
            Err(e) => {
                static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !SAID.swap(true, Relaxed) {
                    crate::warn!("native upscaler: the title's motion vectors as they are: {e}");
                }
                None
            }
        },
        None => {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                crate::warn!("native upscaler: no storage view of the title's motion vectors ({:?}): the title's as they are", t.motion.1.format);
            }
            None
        }
    };
    let motion_img = motion_kernel.as_ref().map(|k| k.0);
    let motion_rec = motion_kernel.as_ref().map(|k| (k.1, k.2, k.3, k.5));
    let motion_free = motion_kernel.as_ref().map(|k| (k.4, k.1));
    // (`native set maskdump 1`: the mask copied into a buffer the CPU reads once the GPU is past
    // this frame.)
    let dump = match (AB_MASK_DUMP.swap(0, Relaxed), mask) {
        (0, _) | (_, None) => None,
        (_, Some(m)) => match ex.gpu.buffer_cached(u64::from(m.width) * u64::from(m.height) * 4) {
            Ok((b, _)) => Some((SendBuf(b), m)),
            Err(e) => {
                crate::warn!("native upscaler: no buffer for the mask's dump: {e}");
                None
            }
        },
    };
    let dump_copy = dump.as_ref().map(|(b, m)| (b.0.buffer, m.image, m.width, m.height));
    let eval = Eval {
        reactive,
        exposure: expo.map(|x| x.0),
        color: t.color.1,
        depth: t.depth.1,
        motion: motion_img.unwrap_or(t.motion.1),
        output: out,
        render,
        jitter,
        // (The title's vectors: a screen fraction, current minus previous; FSR's: pixels of the
        // render size, from the current place to the previous.)
        mv_scale: (-(render.0 as f32), -(render.1 as f32)),
        reset,
        dt_ms,
        near: cam.map_or(0.1, |c| c.near),
        far: cam.map_or(3000.0, |c| c.far),
        fov_y: cam.map_or(0.75, |c| c.fov_y),
    };
    if up.evals == 0 || reset && up.last_logged != (render, size) {
        up.last_logged = (render, size);
        crate::info!(
            "native upscaler: {} {} at {}x{} from {}x{} after the title's TAA: colour {:?}, depth {:?}, motion {:?}, output {:?}; jitter {:?} (title {:?}, {} phases); exposure at {:#x}; camera {}",
            ch.name(),
            if staged { "upscaling" } else { "native anti-aliasing" },
            size.0, size.1, render.0, render.1, c.format, t.depth.1.format, t.motion.1.format, o.format, jitter, j.map(|j| (j.x, j.y, j.scale)), j.map_or(0, |j| j.phases), t.exposure,
            cam.map_or("not read (stand-ins: near 0.1, far 3000, 43 degrees)".to_string(), |c| format!("near {}, far {}, {:.1} degrees", c.near, c.far, c.fov_y.to_degrees()))
        );
    }
    // (`native set updump 1`: every image the upscaler reads and its output copied into buffers
    // the CPU reads once the GPU is past this frame.)
    let mut updump: Vec<(SendBuf, &'static str, vk::Format, (u32, u32))> = Vec::new();
    let mut updump_copy: Vec<(vk::Buffer, vk::Image, vk::ImageAspectFlags, (u32, u32))> = Vec::new();
    if AB_UP_DUMP.fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1)).is_ok() {
        // (The jitter this evaluation is told and the title's record it comes from, beside the
        // images: the render's own shift between dumped frames tests it.)
        if let Some(d) = crate::run_dir() {
            let j = crate::jitter::for_flip(flip);
            let text = format!("flip {flip} jitter_px {} {} record {:?}\n", eval.jitter.0, eval.jitter.1, j);
            let _ = std::fs::write(d.join(format!("up-{flip}-jitter.txt")), text);
        }
        let mut list: Vec<(&'static str, ::native::upscale::Img, (u32, u32))> = vec![("color", eval.color, render), ("motion", eval.motion, render), ("tmotion", t.motion.1, render), ("depth", eval.depth, render), ("output", eval.output, size)];
        list.extend(eval.reactive.map(|r| ("mask", r, render)));
        list.extend(eval.exposure.map(|x| ("exposure", x, (1, 1))));
        for (name, i, (w, h)) in list {
            let (Some(bpp), aspect) = texel_bytes(i.format) else {
                crate::warn!("native upscaler: the dump skips {name} ({:?})", i.format);
                continue;
            };
            match ex.gpu.buffer_cached(u64::from(w) * u64::from(h) * u64::from(bpp)) {
                Ok((b, _)) => {
                    updump_copy.push((b.buffer, i.image, aspect, (w, h)));
                    updump.push((SendBuf(b), name, i.format, (w, h)));
                }
                Err(e) => crate::warn!("native upscaler: no buffer for the dump of {name}: {e}"),
            }
        }
    }
    // (`native set poke <what>`: a square of an input written over, a test.)
    let poke = match AB_POKE.swap(0, Relaxed) {
        0 => None,
        what => poke_for(ex, what, eval.color, eval.depth, t.motion.1, eval.exposure, render, flip),
    };
    let poke_copy = poke.as_ref().map(|p| (p.0 .0.buffer, p.1, p.2, p.3));
    // (Frame generation's inputs: the frame's depth and the motion vectors' finite copy, with
    // sampled views retired with the frame, tagged after the evaluation in its hook.)
    let fg = if super::framegen::loaded() || super::fsrfg::on() {
        match fg_views(&ex.gpu.device, t.depth.1, motion_img.unwrap_or(t.motion.1)) {
            Ok((d, m)) => {
                ex.retire_views(vec![d.view, m.view]);
                Some((super::framegen::index_at_taa(flip), fg_view(render, jitter, reset, cam), d, m))
            }
            Err(e) => {
                crate::warn!("native framegen: frame {} without its inputs: {e}", super::framegen::index_at_taa(flip));
                None
            }
        }
    } else {
        None
    };
    // (DLSS-G's tags in the hook, or FSR frame generation's copies of the frame's depth and
    // vectors.)
    let dlss_g = super::framegen::loaded();
    let fgx = fg.as_ref().and_then(|(f, view, d, m)| super::fsrfg::stage_for(ex, u64::from(*f), view, *d, *m));
    up.evals += 1;
    // (Frees this evaluation's sets and views where it ends before its hook.)
    let give_up = |ex: &mut Exec, views: Vec<vk::ImageView>| {
        ex.retire_views(views);
        let device = ex.gpu.device.clone();
        ex.retire_fn(Box::new(move || {
            Merge::free_sets(&device, pool, &[set]);
            for (mpool, mset) in mask_free.into_iter().chain(motion_free) {
                Merge::free_sets(&device, mpool, &[mset]);
            }
        }));
    };
    // (FSR: the context for this size, made here; one of another size is destroyed once the GPU
    // is past this frame, its evaluations all before it.)
    let fsr_run = match (ch, up.fsr.clone()) {
        (Choice::Fsr, Some(fsr)) => {
            let made = fsr.lock().map_err(|_| "FSR's lock was poisoned".to_string()).and_then(|mut f| f.ensure(size, expo.is_none()));
            match made {
                Ok((c, stale)) => {
                    if let Some(old) = stale {
                        let f = fsr.clone();
                        ex.retire_fn(Box::new(move || {
                            if let Ok(mut f) = f.lock() {
                                f.destroy(old);
                            }
                        }));
                    }
                    Some((fsr, c))
                }
                Err(e) => {
                    up.fail(ch, e);
                    give_up(ex, vec![taa_view]);
                    return;
                }
            }
        }
        _ => None,
    };
    // (DLSS: its mode by the sizes, the render size checked against its range once per size;
    // sampled views of its inputs, the output's storage view. Its options and viewports are set
    // where it is recorded, in order with its evaluations: `Dlss::prepare`.)
    let mut views: Vec<vk::ImageView> = vec![taa_view];
    let mut deval = eval;
    let dlss_run = match (ch, up.dlss.clone()) {
        (Choice::Dlss, Some(d)) => {
            let mode = mode_for(render, size);
            if up.dlss_range.is_none_or(|r| (r.0, r.1, r.2) != (mode, render, size)) {
                let sizes = d.lock().map_err(|_| "DLSS's lock was poisoned".to_string()).and_then(|d| d.render_sizes(mode, size));
                // (Every mode's range at this output size kept for the display mode's render
                // size, `upscaler_fit`.)
                if !DLSS_RANGES.lock().iter().any(|r| r.1 == size) {
                    if let Ok(d) = d.lock() {
                        for m in MODES {
                            if let Ok((_, lo, hi)) = d.render_sizes(m, size) {
                                DLSS_RANGES.lock().push((m, size, lo, hi));
                            }
                        }
                    }
                }
                sl_messages();
                let ok = match sizes {
                    Ok((best, lo, hi)) => {
                        let ok = render.0 >= lo.0 && render.1 >= lo.1 && render.0 <= hi.0 && render.1 <= hi.1;
                        crate::info!("native upscaler: DLSS {} at {}x{}: its render sizes {}x{} (from {}x{} to {}x{}); this one {}x{}{}", if mode == Mode::NativeAa { "DLAA".to_string() } else { format!("{mode:?}") }, size.0, size.1, best.0, best.1, lo.0, lo.1, hi.0, hi.1, render.0, render.1, if ok { "" } else { ", outside them: the title's TAA at this size" });
                        ok
                    }
                    Err(e) => {
                        crate::warn!("native upscaler: DLSS's render sizes for {mode:?} at {}x{}: {e}", size.0, size.1);
                        true
                    }
                };
                up.dlss_range = Some((mode, render, size, ok));
            }
            if up.dlss_range.is_some_and(|r| !r.3) {
                give_up(ex, views);
                return;
            }
            if let Err(e) = input_views(&ex.gpu.device, &mut deval, &mut views, out_view) {
                up.fail(ch, e);
                give_up(ex, views);
                return;
            }
            let camera = cam.map(|c| ::native::upscale::dlss::Camera { proj: c.proj, pos: c.pos, right: c.right, up: c.up, fwd: c.fwd });
            // (DLSS's first evaluations on a trial until the GPU has passed them, `dlss_check`.)
            let n = DLSS_QUEUED.fetch_add(1, Relaxed);
            if n == 0 {
                *super::dlss_check::EVALS.lock().unwrap_or_else(|e| e.into_inner()) = Some(super::dlss_check::trial("DLSS's first evaluations"));
                super::dlss_check::crash_test(4);
            }
            if n + 1 == TRIAL_EVALS {
                ex.retire_fn(Box::new(|| {
                    super::dlss_check::EVALS.lock().unwrap_or_else(|e| e.into_inner()).take();
                }));
            }
            Some((d, mode, expo.is_none(), camera))
        }
        _ => None,
    };
    // (XeSS: the mode chosen where its range holds the render size; else the title's TAA while
    // the display mode's size follows the mode (a few flips), and once the size has held
    // `XESS_SETTLE` flips the next mode whose range holds it (a window's odd size at Native AA);
    // checked once per size. Its context for the output size, the mode and the inputs' kinds,
    // made here (XeSS initializes it then), one of another kind destroyed once the GPU is past
    // this frame; sampled views of its inputs as DLSS's.)
    let xess_run = match (ch, up.xess.clone()) {
        (Choice::Xess, Some(x)) => {
            let want = chosen_mode();
            if up.xess_range.is_none_or(|r| (r.0, r.1, r.2) != (want, render, size)) {
                // (Every mode's range at this output size kept for the display mode's render
                // size, `upscaler_fit`.)
                if !XESS_RANGES.lock().iter().any(|r| r.1 == size) {
                    if let Ok(mut xl) = x.lock() {
                        for m in MODES {
                            if let Ok((_, lo, hi)) = xl.render_sizes(size, m) {
                                XESS_RANGES.lock().push((m, size, lo, hi));
                            }
                        }
                    }
                }
                let mut tried = Vec::new();
                let (mut own, mut other) = (false, None);
                let order = [want, Mode::Quality, Mode::Balanced, Mode::Performance, Mode::UltraPerformance];
                for (i, m) in order.into_iter().enumerate().filter(|&(i, m)| i == 0 || m != want) {
                    let sizes = x.lock().map_err(|_| "XeSS's lock was poisoned".to_string()).and_then(|mut x| x.render_sizes(size, m));
                    match sizes {
                        Ok((best, lo, hi)) => {
                            tried.push(format!("{m:?} {}x{} (from {}x{} to {}x{})", best.0, best.1, lo.0, lo.1, hi.0, hi.1));
                            if render.0 >= lo.0 && render.1 >= lo.1 && render.0 <= hi.0 && render.1 <= hi.1 {
                                if i == 0 {
                                    own = true;
                                } else {
                                    other = Some(m);
                                }
                                break;
                            }
                        }
                        Err(e) => tried.push(format!("{m:?}: {e}")),
                    }
                }
                xess_messages();
                crate::info!(
                    "native upscaler: XeSS at {}x{} from {}x{}, {want:?} chosen: its render sizes {}; {}",
                    size.0, size.1, render.0, render.1, tried.join(", "),
                    if own { "its range holds this one".to_string() } else { other.map_or("none holds this one: the title's TAA at this size".to_string(), |m| format!("{m:?}'s range holds it (used once the size has held {XESS_SETTLE} flips, the title's TAA until then)")) }
                );
                up.xess_range = Some((want, render, size, flip, own, other));
            }
            let mode = match up.xess_range {
                Some((want, _, _, _, true, _)) => Some(want),
                Some((_, _, _, since, false, other)) if flip >= since + XESS_SETTLE => other,
                _ => None,
            };
            let Some(mode) = mode else {
                give_up(ex, views);
                return;
            };
            let t0 = Instant::now();
            let made = x.lock().map_err(|_| "XeSS's lock was poisoned".to_string()).and_then(|mut x| x.ensure(size, mode, expo.is_none(), reactive.is_some(), vk::PipelineCache::null()).map(|stale| (stale, x.driver_said.clone())));
            xess_messages();
            match made {
                Ok((stale, driver)) => {
                    if let Some(old) = stale {
                        let x2 = x.clone();
                        ex.retire_fn(Box::new(move || {
                            if let Ok(mut x) = x2.lock() {
                                x.destroy(old);
                            }
                        }));
                    }
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if ms > 1.0 {
                        crate::info!("native upscaler: XeSS's context for {mode:?} at {}x{} made in {ms:.1} ms ({}, {}){}", size.0, size.1, if expo.is_none() { "its own exposure" } else { "the title's exposure" }, if reactive.is_some() { "the responsive mask" } else { "no responsive mask" }, driver.map_or(String::new(), |d| format!("; {d}")));
                    }
                }
                Err(e) => {
                    up.fail(ch, e);
                    give_up(ex, views);
                    return;
                }
            }
            if let Err(e) = input_views(&ex.gpu.device, &mut deval, &mut views, out_view) {
                up.fail(ch, e);
                give_up(ex, views);
                return;
            }
            Some(x)
        }
        _ => None,
    };
    if fsr_run.is_none() && dlss_run.is_none() && xess_run.is_none() {
        give_up(ex, views);
        return;
    }
    let device = ex.gpu.device.clone();
    // (The alpha's coordinates per output pixel: the TAA output's nearest pixel.)
    let pc: [u32; MERGE_PC_DWORDS as usize] = [t.exposure as u32, (t.exposure >> 32) as u32, size.0, size.1, (render.0 as f32 / size.0 as f32).to_bits(), (render.1 as f32 / size.1 as f32).to_bits()];
    // (Test, `native set fsrjit 9` at the render size: the TAA's input colour itself in place of
    // FSR's picture, to measure the render's shift from frame to frame against the jitter.)
    let bypass = AB_FSR_JIT.load(Relaxed) == 9 && render == size && eval.color.format == eval.output.format;
    if bypass {
        crate::info!("native upscaler: bypass at flip {flip}: jitter {:?}", j.map(|j| (j.frame, j.index, j.phases, j.x, j.y)));
    }
    let r = ex.hook_tagged(TAG_EVAL, Box::new(move |cb| {
        if let Some((buf, image, w, h)) = dump_copy {
            let sub = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
            let region = vk::BufferImageCopy::default().image_subresource(sub).image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
            let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::COLOR_ATTACHMENT_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
            let mb2 = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
            unsafe {
                device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &mb, &[], &[]);
                device.cmd_copy_image_to_buffer(cb, image, vk::ImageLayout::GENERAL, buf, &[region]);
                device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &mb2, &[], &[]);
            }
        }
        let r = if bypass {
            let sub = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
            let region = vk::ImageCopy::default().src_subresource(sub).dst_subresource(sub).extent(vk::Extent3D { width: render.0, height: render.1, depth: 1 });
            let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)];
            let mb2 = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_WRITE)];
            unsafe {
                device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &mb, &[], &[]);
                device.cmd_copy_image(cb, eval.color.image, vk::ImageLayout::GENERAL, eval.output.image, vk::ImageLayout::GENERAL, &[region]);
                device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &mb2, &[], &[]);
            }
            Ok(())
        } else {
            if let Some((x, off, buf)) = expo {
                // (The exposure as the title's passes before the TAA left it: their writes
                // before the copy, the copy before FSR's reads.)
                let sub = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
                let region = vk::BufferImageCopy::default().buffer_offset(off).image_subresource(sub).image_extent(vk::Extent3D { width: 1, height: 1, depth: 1 });
                let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)];
                let mb2 = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ)];
                unsafe {
                    device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &mb, &[], &[]);
                    device.cmd_copy_buffer_to_image(cb, buf, x.image, vk::ImageLayout::GENERAL, &[region]);
                    if let Some((wb, _, slot)) = watch {
                        let c = vk::BufferCopy { src_offset: off, dst_offset: slot, size: 4 };
                        device.cmd_copy_buffer(cb, buf, wb, &[c]);
                        let mb3 = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
                        device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &mb3, &[], &[]);
                    }
                    device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &mb2, &[], &[]);
                }
            }
            if let Some((b, image, aspect, [x0, y0, w, h])) = poke_copy {
                // (The test's square over the input: after every write before it, before every
                // read after it.)
                let mb1 = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
                let mb2 = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
                let sub = vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1);
                let r = vk::BufferImageCopy::default().image_subresource(sub).image_offset(vk::Offset3D { x: x0 as i32, y: y0 as i32, z: 0 }).image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
                unsafe {
                    device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &mb1, &[], &[]);
                    device.cmd_copy_buffer_to_image(cb, b, image, vk::ImageLayout::GENERAL, &[r]);
                    device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &mb2, &[], &[]);
                }
            }
            if let Some((set, pipeline, layout, pc)) = mask_rec {
                // (The reactive mask from the title's mask, written before FSR reads it.)
                let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ)];
                unsafe {
                    Merge::record_mask(&device, cb, pipeline, layout, set, pc);
                    device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &mb, &[], &[]);
                }
            }
            if let Some((set, pipeline, layout, pc)) = motion_rec {
                // (The motion vectors' copy, written before the upscaler reads it.)
                let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ)];
                unsafe {
                    Merge::record_mask(&device, cb, pipeline, layout, set, pc);
                    device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &mb, &[], &[]);
                }
            }
            match (&fsr_run, &dlss_run, &xess_run) {
                (Some((fsr, ctx)), _, _) => fsr.lock().map_err(|_| "FSR's lock was poisoned".to_string()).and_then(|mut f| f.record(*ctx, cb, &eval)),
                (None, None, Some(x)) => x.lock().map_err(|_| "XeSS's lock was poisoned".to_string()).and_then(|mut x| x.record(&device, cb, &deval)),
                (None, Some((d, mode, auto, camera)), _) => match (SL.get(), d.lock()) {
                    (Some(sl), Ok(mut d)) => {
                        let r = match d.prepare(*mode, size, *auto, DLSS_PRESET.load(Relaxed)) {
                            Ok(Some(old)) => {
                                DLSS_STALE.lock().unwrap_or_else(|e| e.into_inner()).push(old);
                                Ok(())
                            }
                            Ok(None) => Ok(()),
                            Err(e) => Err(e),
                        };
                        // (The frame's number: the walk's flip that ends it, one after the flips
                        // before its TAA: every call about a frame uses it, `framegen`.)
                        let f = ::native::upscale::dlss::Frame { index: super::framegen::index_at_taa(flip), camera: *camera };
                        // (Its first evaluation of a viewport makes DLSS's feature, where NGX may
                        // start CUDA: inside CUDA's address window.)
                        r.and_then(|()| if d.evals == 0 { crate::mem::with_cuda_window("DLSS's first evaluation", || d.record(sl, cb, &deval, &f)) } else { d.record(sl, cb, &deval, &f) })
                    }
                    _ => Err("DLSS's lock was poisoned".into()),
                },
                _ => Err("no upscaler".into()),
            }
        };
        if let Some((f, view, d, m)) = &fg
            && dlss_g
        {
            // (After the motion kernel's copy: Streamline copies the inputs here.)
            if let Err(e) = super::framegen::tag_frame(cb, *f, view, *d, *m) {
                super::framegen::tag_failed(*f, &e);
            }
        }
        if let Some(s) = &fgx {
            s.record(&device, cb);
        }
        for m in ::native::upscale::fsr::take_messages() {
            crate::info!("native upscaler: FSR says {m}");
        }
        sl_messages();
        xess_messages();
        match r {
            Ok(()) => {
                // (FSR's writes of its output before the merge reads it.)
                let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                unsafe {
                    device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &mb, &[], &[]);
                    if !updump_copy.is_empty() {
                        let mb1 = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
                        let mb2 = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
                        device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &mb1, &[], &[]);
                        for &(b, image, aspect, (w, h)) in &updump_copy {
                            let sub = vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1);
                            let r = vk::BufferImageCopy::default().image_subresource(sub).image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
                            device.cmd_copy_image_to_buffer(cb, image, vk::ImageLayout::GENERAL, b, &[r]);
                        }
                        device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &mb2, &[], &[]);
                    }
                    Merge::record(&device, cb, pipeline, layout, set, pc);
                }
            }
            Err(e) => {
                // (The frames after this take the title's TAA: a composite drawn from an image
                // this frame did not write would show an older frame.)
                set_failed(ch);
                if RECORD_FAILS.fetch_add(1, Relaxed) < 4 {
                    crate::warn!("native upscaler: {e}: the title's TAA from now on");
                }
            }
        }
    }));
    if let Err(e) = r {
        crate::warn!("native upscaler: the hook could not be recorded: {e}");
        ex.retire_views(views);
        let device = ex.gpu.device.clone();
        ex.retire_fn(Box::new(move || {
            Merge::free_sets(&device, pool, &[set]);
            for (mpool, mset) in mask_free.into_iter().chain(motion_free) {
                Merge::free_sets(&device, mpool, &[mset]);
            }
        }));
        return;
    }
    if let Some((b, m)) = dump {
        let device = ex.gpu.device.clone();
        let path = crate::run_dir().map(|d| d.join(format!("taamask-{flip}-{}x{}.rgba8", m.width, m.height)));
        ex.retire_fn(Box::new(move || {
            let b = b.into_inner();
            if let Some(p) = path {
                // SAFETY: the buffer is mapped, host-coherent and the GPU is past its copy.
                let bytes = unsafe { std::slice::from_raw_parts(b.ptr, (m.width * m.height * 4) as usize) };
                let nz = bytes.chunks_exact(4).filter(|p| p[0] != 0).count();
                match std::fs::write(&p, bytes) {
                    Ok(()) => crate::info!("native upscaler: the title's TAA mask at flip {flip} written to {} ({nz} pixels with red above 0)", p.display()),
                    Err(e) => crate::warn!("native upscaler: the mask's dump {}: {e}", p.display()),
                }
            }
            ::native::gpu::free_buffer_on(&device, b);
        }));
    }
    if !updump.is_empty() {
        let device = ex.gpu.device.clone();
        let dir = crate::run_dir().map(|d| d.to_path_buf());
        ex.retire_fn(Box::new(move || {
            for (b, name, format, (w, h)) in updump {
                let b = b.into_inner();
                if let Some(d) = &dir {
                    let bpp = texel_bytes(format).0.unwrap_or(0);
                    let p = d.join(format!("up-{flip}-{name}-{w}x{h}-{format:?}.raw"));
                    // SAFETY: the buffer is mapped, host-coherent and the GPU is past its copy.
                    let bytes = unsafe { std::slice::from_raw_parts(b.ptr, (w * h * bpp) as usize) };
                    match std::fs::write(&p, bytes) {
                        Ok(()) => crate::info!("native upscaler: {name} at flip {flip} written to {}", p.display()),
                        Err(e) => crate::warn!("native upscaler: the dump {}: {e}", p.display()),
                    }
                }
                ::native::gpu::free_buffer_on(&device, b);
            }
        }));
    }
    if let Some((b, ..)) = poke {
        let device = ex.gpu.device.clone();
        ex.retire_fn(Box::new(move || ::native::gpu::free_buffer_on(&device, b.into_inner())));
    }
    if let Some((_, ptr, slot)) = watch {
        ex.retire_fn(Box::new(move || {
            // SAFETY: the watch's buffer is mapped and host-coherent, kept for the run, and the
            // GPU is past this frame's copy into the slot (a later one 64 flips away).
            let v = unsafe { std::ptr::read_volatile((ptr + slot as usize) as *const f32) };
            watch_exposure(flip, v);
        }));
    }
    // (The views and the sets are this evaluation's: gone once the GPU has passed it.)
    ex.retire_views(views);
    let device = ex.gpu.device.clone();
    ex.retire_fn(Box::new(move || Merge::free_sets(&device, pool, &[set])));
    for (mpool, mset) in mask_free.into_iter().chain(motion_free) {
        let device = ex.gpu.device.clone();
        ex.retire_fn(Box::new(move || Merge::free_sets(&device, mpool, &[mset])));
    }
    if let Some(i) = up_index {
        let mut g = PLAN.lock().unwrap_or_else(|e| e.into_inner());
        // (The frame before's plan still here: its composite was not drawn again.)
        if g.as_ref().is_some_and(|p| p.flip != flip) {
            plan_missed(flip);
        }
        *g = Some(Plan { flip, taa_base: t.output.0.base, r: render, o: size, up_index: i });
    }
}

/// Plans for the composite left untaken in a row (`plan_missed`, reset by `take_plan`).
static PLANS_MISSED: AtomicU64 = AtomicU64::new(0);

/// A frame's plan for its composite left untaken: the scene's composite was not drawn again from
/// the upscaled image. Said after 600 frames in a row (menus and loads may go without the
/// composite for a while): the program not known (`shadow::POST_PROGS`, as HDR10's were not
/// before 2026-12-11), the upscaler's picture unused and the title's own at the render size
/// shown instead.
fn plan_missed(flip: u64) {
    let n = PLANS_MISSED.fetch_add(1, Relaxed) + 1;
    if n == 600 {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 4 {
            crate::warn!("native upscaler: the scene's composite not drawn again from the upscaled image for {n} frames in a row (to flip {flip}): the upscaler's picture is not shown, the title's own at the render size is (its composite's program not known?)");
        }
    }
}

/// A buffer the CPU maps, handed to the retire list (its mapping is the one thread's that frees
/// it).
/// A format's bytes per texel as a copy to a buffer writes them and the aspect copied (the dump's
/// formats; None: not known).
fn texel_bytes(f: vk::Format) -> (Option<u32>, vk::ImageAspectFlags) {
    match f {
        vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D32_SFLOAT => (Some(4), vk::ImageAspectFlags::DEPTH),
        vk::Format::R16G16B16A16_SFLOAT | vk::Format::R32G32_SFLOAT => (Some(8), vk::ImageAspectFlags::COLOR),
        vk::Format::R16G16_SFLOAT | vk::Format::R32_SFLOAT | vk::Format::R8G8B8A8_UNORM | vk::Format::B10G11R11_UFLOAT_PACK32 | vk::Format::A2B10G10R10_UNORM_PACK32 => (Some(4), vk::ImageAspectFlags::COLOR),
        vk::Format::R16_SFLOAT | vk::Format::R16_UNORM | vk::Format::R8G8_UNORM => (Some(2), vk::ImageAspectFlags::COLOR),
        vk::Format::R8_UNORM => (Some(1), vk::ImageAspectFlags::COLOR),
        _ => (None, vk::ImageAspectFlags::COLOR),
    }
}

/// The poke test's buffer, image, aspect and square (`AB_POKE`), its buffer filled.
#[allow(clippy::too_many_arguments)]
fn poke_for(ex: &mut Exec, what: u8, color: ::native::upscale::Img, depth: ::native::upscale::Img, motion: ::native::upscale::Img, exposure: Option<::native::upscale::Img>, render: (u32, u32), flip: u64) -> Option<(SendBuf, vk::Image, vk::ImageAspectFlags, [u32; 4])> {
    const H_NAN: u16 = 0x7e00;
    const H_INF: u16 = 0x7c00;
    const H_MAX: u16 = 0x7bff;
    const H_ONE: u16 = 0x3c00;
    const H_NEG: u16 = 0xbc00;
    let col = |v: u16| [v, v, v, H_ONE].iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>();
    let (name, img, texel): (&str, Option<::native::upscale::Img>, Vec<u8>) = match what {
        1 => ("colour NaN", Some(color), col(H_NAN)),
        2 => ("colour infinite", Some(color), col(H_INF)),
        3 => ("colour 65504", Some(color), col(H_MAX)),
        9 => ("colour -1", Some(color), col(H_NEG)),
        4 => ("depth NaN", Some(depth), 0x7fc0_0000u32.to_le_bytes().to_vec()),
        11 => ("depth infinite", Some(depth), 0x7f80_0000u32.to_le_bytes().to_vec()),
        5 => ("exposure NaN", exposure, 0x7fc0_0000u32.to_le_bytes().to_vec()),
        6 => ("exposure 0", exposure, 0u32.to_le_bytes().to_vec()),
        7 => ("exposure infinite", exposure, 0x7f80_0000u32.to_le_bytes().to_vec()),
        8 => ("motion NaN", Some(motion), [H_NAN, H_NAN].iter().flat_map(|h| h.to_le_bytes()).collect()),
        10 => ("motion 65504", Some(motion), [H_MAX, H_MAX].iter().flat_map(|h| h.to_le_bytes()).collect()),
        _ => {
            crate::warn!("native upscaler: poke {what} is not a test");
            return None;
        }
    };
    let Some(img) = img else {
        crate::warn!("native upscaler: poke {what} ({name}): that input is not used");
        return None;
    };
    let (Some(bpp), aspect) = texel_bytes(img.format) else {
        crate::warn!("native upscaler: poke {what} ({name}): {:?} not handled", img.format);
        return None;
    };
    let fits = match what {
        1..=3 | 9 => img.format == vk::Format::R16G16B16A16_SFLOAT,
        4 | 11 => matches!(img.format, vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT),
        5..=7 => img.format == vk::Format::R32_SFLOAT,
        _ => img.format == vk::Format::R16G16_SFLOAT,
    };
    if !fits || texel.len() != bpp as usize {
        crate::warn!("native upscaler: poke {what} ({name}): {:?} not handled", img.format);
        return None;
    }
    let (w, h) = if matches!(what, 5..=7) { (1, 1) } else { render };
    let n = if matches!(what, 5..=7) { 1 } else { u32::from(AB_POKE_N.load(Relaxed)).clamp(1, w.min(h)) };
    let at = AB_POKE_AT.load(Relaxed);
    let (x0, y0) = match at {
        1 => (0, 0),
        2 => (w / 2 - n / 2, 0),
        3 => (0, h / 2 - n / 2),
        4 => (w - n, h - n),
        _ => (w / 2 - n / 2, h / 2 - n / 2),
    };
    let bytes = (n * n) as usize * texel.len();
    match ex.gpu.buffer_cached(bytes as u64) {
        Ok((b, _)) => {
            // SAFETY: the buffer is mapped, host-coherent and this size, the GPU not yet using it.
            let dst = unsafe { std::slice::from_raw_parts_mut(b.ptr, bytes) };
            for c in dst.chunks_exact_mut(texel.len()) {
                c.copy_from_slice(&texel);
            }
            crate::info!("native upscaler: poke: {name} in {n}x{n} at ({x0}, {y0}) of {w}x{h} at flip {flip} (a test)");
            Some((SendBuf(b), img.image, aspect, [x0, y0, n, n]))
        }
        Err(e) => {
            crate::warn!("native upscaler: poke {what} ({name}): no buffer: {e}");
            None
        }
    }
}

struct SendBuf(::native::gpu::Buffer);
// SAFETY: the buffer is read and freed on one thread at a time (the retire list's), after the
// GPU's copy into it.
unsafe impl Send for SendBuf {}

impl SendBuf {
    /// The buffer (a closure that calls this takes the whole wrapper, not its field).
    fn into_inner(self) -> ::native::gpu::Buffer {
        self.0
    }
}

/// The factor between two frames' exposures that starts a new history.
const EXPO_JUMP: f32 = 4.0;

/// The exposure watch's slots (one a flip, read once the GPU is past it).
const EXPO_SLOTS: u64 = 64;

/// The exposure an evaluation was given, read back (`Up::expo_watch`): said the first time,
/// every 1,800th, and when it is not a positive finite number or differs from the one before by
/// more than a quarter (the first 64 such, then at powers of two).
fn watch_exposure(flip: u64, v: f32) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static N: AtomicU64 = AtomicU64::new(0);
    static ODD: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Relaxed);
    let last = LAST.swap(u64::from(v.to_bits()) | 1 << 32, Relaxed);
    let prev = (last >> 32 == 1).then(|| f32::from_bits(last as u32));
    let odd = !(v.is_finite() && v > 0.0) || prev.is_some_and(|p| p > 0.0 && (v / p > 1.25 || p / v > 1.25));
    if odd {
        let k = ODD.fetch_add(1, Relaxed) + 1;
        if k <= 64 || k.is_power_of_two() {
            crate::info!("native upscaler: the exposure at flip {flip}: {v} (the evaluation before: {prev:?}; {k} such so far)");
        }
    } else if n == 0 || n % 1800 == 0 {
        crate::info!("native upscaler: the exposure at flip {flip}: {v} ({n} evaluations before)");
    }
}

/// A cut for the upscalers' history: the camera moved further than this in one frame (the
/// title's units, metres: a sprint moves ~0.1 a frame) or turned more than ~50 degrees.
const CUT_METRES: f32 = 2.0;
const CUT_COS: f32 = 0.64;

/// The upscalers' hooks' tags on the GPU profile's marks (`GK_HOOK`): the evaluation with the
/// merge, the depth of field's tiles enlarged, the composite drawn again (the mark after it), the
/// output pass's size constants given and put back.
pub const TAG_EVAL: u64 = 0xa1;
pub const TAG_TILES: u64 = 0xa3;
pub const TAG_COMPOSITE: u64 = 0xa4;
/// Stage B's chain: a target's contents enlarged, a pass after the composite drawn again.
pub const TAG_CHAIN: u64 = 0xaa;
pub const TAG_CONSTS_IN: u64 = 0xa5;
pub const TAG_CONSTS_OUT: u64 = 0xa6;
/// Frame generation's inputs where no upscaler runs (`fg_alone`).
pub const TAG_FG: u64 = 0xa7;
/// Frame generation's HUD-less picture and UI alpha (`fg_ui_alpha`, the empty layer's clear).
pub const TAG_FG_IN: u64 = 0xa8;
/// Menu & HUD Size's scaled HUD layer (`ui_scaled`).
pub const TAG_UI_SCALE: u64 = 0xa9;

/// This frame's plan for its composite (`PLAN`), if one is waiting (`Run::draw` keeps the
/// composite's own loads for its second draw only then).
pub fn plan_for(flip: u64) -> bool {
    PLAN.lock().unwrap_or_else(|e| e.into_inner()).is_some_and(|p| p.flip == flip)
}

/// This frame's plan, taken once (an older frame's is dropped).
pub fn take_plan(flip: u64) -> Option<Plan> {
    let p = PLAN.lock().unwrap_or_else(|e| e.into_inner()).take().filter(|p| p.flip == flip);
    if p.is_some() {
        PLANS_MISSED.store(0, Relaxed);
    }
    p
}

/// Whether this frame's composite was drawn again (`Run::draw` reads the output pass's buffers
/// only then).
pub fn done_for(flip: u64) -> bool {
    DONE.lock().unwrap_or_else(|e| e.into_inner()).is_some_and(|d| d.flip == flip)
}

pub fn take_done(flip: u64) -> Option<Done> {
    DONE.lock().unwrap_or_else(|e| e.into_inner()).take().filter(|d| d.flip == flip)
}

/// This flip's composite drawn again and not yet read (`DONE`): the title's composite's base
/// and the render size.
pub fn done_peek(flip: u64) -> Option<(u64, (u32, u32))> {
    DONE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().filter(|d| d.flip == flip).map(|d| (d.comp_base, d.r))
}

/// This flip's stage B so far (`DONE`), not taken.
pub fn done_get(flip: u64) -> Option<Done> {
    DONE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().filter(|d| d.flip == flip).copied()
}

/// A pass after the composite drawn again at the output size this flip (`Front::upscale_chain`):
/// its target's image added to the frame's links, in place of an earlier one at the same base.
/// False when the frame has no room left (`LINKS`).
pub fn link_add(flip: u64, l: Link) -> bool {
    let mut g = DONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(d) = g.as_mut().filter(|d| d.flip == flip) else { return false };
    let slot = d.links.iter().position(|x| x.is_some_and(|x| x.base == l.base)).or_else(|| d.links.iter().position(Option::is_none));
    match slot {
        Some(k) => {
            d.links[k] = Some(l);
            true
        }
        None => false,
    }
}

/// A pass after the composite not drawn again (`Front::upscale_chain_plan`): said once a program
/// and reason, 32 at most.
pub fn chain_note(hash: u64, why: &str, line: String) {
    static SEEN: Mutex<Vec<(u64, String)>> = Mutex::new(Vec::new());
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if g.len() < 32 && !g.iter().any(|(h, w)| *h == hash && w == why) {
        g.push((hash, why.to_string()));
        crate::warn!("native upscaler: {line}");
    }
}

/// A pass after the composite drawn again at the output size `o` (`Front::upscale_chain_draw`,
/// `linked`: into native's image of its target, else into an image drawn again): counted, said
/// the first time of each kind and at powers of two.
pub fn note_chain(flip: u64, linked: bool, o: (u32, u32)) {
    static N: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    let n = N[linked as usize].fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        let what = if linked { "reading an image drawn again, into native's image of its target" } else { "into an image drawn again" };
        crate::info!("native upscaler: passes after the composite drawn again at {}x{} {what}: {n} so far (flip {flip})", o.0, o.1);
    }
}

/// Native's image for the `slot`th pass after the composite that a frame draws again
/// (`Front::upscale_chain`), at the output size `o` in `format`: its sampled heap index and its
/// view as a target. Kept by slot, not by the title's image (its heap indices are not given
/// again), made again when the size or format changes.
pub fn chain_image(ex: &mut Exec, img: &mut super::images::Reg, slot: usize, format: vk::Format, o: (u32, u32)) -> Result<(u32, vk::ImageView, vk::Image), String> {
    use rdna::translate::NumClass;
    use rdna::translate::native::HEAP_SAMPLED;
    let mut g = UP.lock().unwrap_or_else(|e| e.into_inner());
    let up = g.get_or_insert_with(Up::new);
    if let Some(Some(c)) = up.chain.get(slot) {
        if c.0.desc.format == format && (c.0.desc.width, c.0.desc.height) == o {
            return Ok((c.2, c.3, c.0.image));
        }
    }
    while up.chain.len() <= slot {
        up.chain.push(None);
    }
    if let Some((n, v, _, a)) = up.chain[slot].take() {
        ex.retire_image(n, vec![v, a]);
    }
    let n = ex.make_image(&ImageDesc { format, width: o.0, height: o.1, layers: 1, levels: 1, ty3d: false, cube: false })?;
    let v = match ex.image_view(&n, vk::ImageViewType::TYPE_2D, format, vk::ComponentMapping::default(), 0, 1, 0, 1, false) {
        Ok(v) => v,
        Err(e) => {
            ex.retire_image(n, Vec::new());
            return Err(format!("a pass's image after the composite at {}x{}: {e}", o.0, o.1));
        }
    };
    let a = match ex.attachment_view(&n, format, 0, 0) {
        Ok(a) => a,
        Err(e) => {
            ex.retire_image(n, vec![v]);
            return Err(format!("a pass's image after the composite at {}x{} as a target: {e}", o.0, o.1));
        }
    };
    let Some(i) = img.own_index(false, NumClass::Float) else {
        ex.retire_image(n, vec![v, a]);
        return Err("no heap index left for a pass's image after the composite".into());
    };
    ex.heap_put_ordered(HEAP_SAMPLED, i, v, vk::Sampler::null());
    crate::info!("native upscaler: the image of pass {slot} after the composite made at {}x{} ({format:?})", o.0, o.1);
    let image = n.image;
    up.chain[slot] = Some((n, v, i, a));
    Ok((i, a, image))
}

/// `DS_NATIVE_COMP_READERS=1` (diagnosis): the draws that read the title's composite after
/// native drew it again, each program and target listed once with the images it reads (the
/// menus' character, 2026-12-13: their output pass reads another image).
pub fn comp_readers_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_COMP_READERS").ok().as_deref() == Some("1"))
}

/// The composite drawn again: said the first time and when its sizes change.
pub fn note_done(d: Done, tiles: (u32, u32), taa_n: usize, tile_n: usize) {
    static LAST: Mutex<((u32, u32), (u32, u32))> = Mutex::new(((0, 0), (0, 0)));
    let mut l = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *l != (d.r, d.o) {
        *l = (d.r, d.o);
        crate::info!("native upscaler: the scene's composite drawn again at {}x{} from the upscaled image (render {}x{}; {taa_n} TAA output view(s) and {tile_n} depth-of-field tile view(s) of {}x{} replaced)", d.o.0, d.o.1, d.r.0, d.r.1, tiles.0, tiles.1);
    }
    *DONE.lock().unwrap_or_else(|e| e.into_inner()) = Some(d);
}

/// Something of stage B not as expected this frame (the title's composite and output pass then
/// show it, at the render size): said the first few times.
pub fn stage_b_note(why: String) {
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Relaxed) < 6 {
        crate::warn!("native upscaler: {why}");
    }
}

/// Stage B cannot run (its images or commands could not be made): the upscaler stops, the
/// title's TAA from the next frame.
pub fn stage_b_failed(why: String) {
    let mut g = UP.lock().unwrap_or_else(|e| e.into_inner());
    match g.as_mut() {
        Some(up) => up.fail(choice(), format!("upscaling stopped: {why}")),
        None => set_failed(choice()),
    }
}

/// Stage B's images of this frame: the composite's target and its sampled heap index, the
/// enlarged tiles and theirs.
pub struct StageB {
    pub comp_view: vk::ImageView,
    pub comp_sampled: u32,
    pub tile_image: vk::Image,
    pub tile_sampled: u32,
    pub tile_storage: Option<u32>,
}

/// Stage B's images at the output size `o` (the composite's target in `comp_format`) and the
/// tiles at `tiles` (`tile_format`, with a storage view when `storage_tiles`), made or made
/// again when a size or format changes (the old ones retired with their views; their heap
/// indices are not given again).
pub fn stage_b_images(ex: &mut Exec, img: &mut super::images::Reg, comp_format: vk::Format, o: (u32, u32), tile_format: vk::Format, tiles: (u32, u32), storage_tiles: bool) -> Result<StageB, String> {
    use rdna::translate::NumClass;
    use rdna::translate::native::{HEAP_SAMPLED, HEAP_STORAGE};
    let mut g = UP.lock().unwrap_or_else(|e| e.into_inner());
    let up = g.get_or_insert_with(Up::new);
    let fits = |n: &NImage, f: vk::Format, s: (u32, u32)| n.desc.format == f && (n.desc.width, n.desc.height) == s;
    if up.comp.as_ref().is_some_and(|c| !fits(&c.0, comp_format, o)) {
        let (n, v, _, a) = up.comp.take().expect("checked");
        ex.retire_image(n, vec![v, a]);
    }
    if up.comp.is_none() {
        let n = ex.make_image(&ImageDesc { format: comp_format, width: o.0, height: o.1, layers: 1, levels: 1, ty3d: false, cube: false })?;
        // (Two views: in the heap what the output pass samples, a sampled one; the second draw's
        // target, an attachment one. Until 2026-12-11 the sampled view was the target too, which
        // the validation layer refuses (a view made for sampling only), run -234717.)
        let v = match ex.image_view(&n, vk::ImageViewType::TYPE_2D, comp_format, vk::ComponentMapping::default(), 0, 1, 0, 1, false) {
            Ok(v) => v,
            Err(e) => {
                ex.retire_image(n, Vec::new());
                return Err(format!("the composite's image at {}x{}: {e}", o.0, o.1));
            }
        };
        let a = match ex.attachment_view(&n, comp_format, 0, 0) {
            Ok(a) => a,
            Err(e) => {
                ex.retire_image(n, vec![v]);
                return Err(format!("the composite's image at {}x{} as a target: {e}", o.0, o.1));
            }
        };
        let Some(i) = img.own_index(false, NumClass::Float) else {
            ex.retire_image(n, vec![v, a]);
            return Err("no heap index left for the composite's image".into());
        };
        ex.heap_put_ordered(HEAP_SAMPLED, i, v, vk::Sampler::null());
        crate::info!("native upscaler: the composite's image made at {}x{} ({comp_format:?})", o.0, o.1);
        up.comp = Some((n, v, i, a));
    }
    let tiles_fit = up.tiles.as_ref().is_some_and(|t| fits(&t.0, tile_format, tiles) && (t.3.is_some() || !storage_tiles));
    if !tiles_fit {
        if let Some((n, v, _, st)) = up.tiles.take() {
            let mut views = vec![v];
            views.extend(st.map(|(sv, _)| sv));
            ex.retire_image(n, views);
        }
        let n = ex.make_image(&ImageDesc { format: tile_format, width: tiles.0, height: tiles.1, layers: 1, levels: 1, ty3d: false, cube: false })?;
        let v = match ex.image_view(&n, vk::ImageViewType::TYPE_2D, tile_format, vk::ComponentMapping::default(), 0, 1, 0, 1, false) {
            Ok(v) => v,
            Err(e) => {
                ex.retire_image(n, Vec::new());
                return Err(format!("the tiles' image: {e}"));
            }
        };
        let Some(i) = img.own_index(false, NumClass::Float) else {
            ex.retire_image(n, vec![v]);
            return Err("no heap index left for the tiles".into());
        };
        ex.heap_put_ordered(HEAP_SAMPLED, i, v, vk::Sampler::null());
        let mut st = None;
        if storage_tiles && n.storage {
            if let (Ok(sv), Some(si)) = (ex.image_view(&n, vk::ImageViewType::TYPE_2D, tile_format, vk::ComponentMapping::default(), 0, 1, 0, 1, true), img.own_index(true, NumClass::Float)) {
                ex.heap_put_ordered(HEAP_STORAGE, si, sv, vk::Sampler::null());
                st = Some((sv, si));
            }
        }
        up.tiles = Some((n, v, i, st));
    }
    let c = up.comp.as_ref().expect("made");
    let t = up.tiles.as_ref().expect("made");
    Ok(StageB { comp_view: c.3, comp_sampled: c.2, tile_image: t.0.image, tile_sampled: t.2, tile_storage: t.3.map(|x| x.1) })
}

/// Where `words` hold the size constants of `r` (width, height, their reciprocals, f32), if
/// anywhere.
pub fn size_consts_at(words: &[u32], r: (u32, u32)) -> Option<usize> {
    let (w, h) = ((r.0 as f32).to_bits(), (r.1 as f32).to_bits());
    let near = |x: u32, v: f32| (f32::from_bits(x) - v).abs() <= v * 1e-4;
    (0..words.len().saturating_sub(3)).find(|&i| words[i] == w && words[i + 1] == h && near(words[i + 2], 1.0 / r.0 as f32) && near(words[i + 3], 1.0 / r.1 as f32))
}

/// The size constants of `o` into `words` (four).
pub fn size_consts_put(words: &mut [u32], o: (u32, u32)) {
    let v = [o.0 as f32, o.1 as f32, 1.0 / o.0 as f32, 1.0 / o.1 as f32];
    for (w, x) in words.iter_mut().zip(v) {
        *w = x.to_bits();
    }
}

/// The output pass's size constants in the mirror while it draws: where they are and the
/// buffer their own bytes wait in.
pub struct Stash {
    off: u64,
    buf: vk::Buffer,
}

/// The output pass's size constants at guest address `a` given for `o` in the mirror, their own
/// bytes copied aside first (in stream order, before its draw).
pub fn output_pass_patch(ex: &mut Exec, a: u64, o: (u32, u32)) -> Option<Stash> {
    if !ex.mirror.contains(a, 16) {
        return None;
    }
    static STASH: Mutex<Option<vk::Buffer>> = Mutex::new(None);
    let buf = {
        let mut g = STASH.lock().unwrap_or_else(|e| e.into_inner());
        match *g {
            Some(b) => b,
            None => {
                // (Kept for the run: 16 bytes.)
                let b = ex.gpu.buffer(64, false).ok()?;
                *g = Some(b.buffer);
                b.buffer
            }
        }
    };
    let off = a - ex.mirror.base;
    let (mirror, device) = (ex.mirror.buffer, ex.gpu.device.clone());
    let mut w = [0u32; 4];
    size_consts_put(&mut w, o);
    let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
    let r = ex.hook_tagged(TAG_CONSTS_IN, Box::new(move |cb| unsafe {
        device.cmd_copy_buffer(cb, mirror, buf, &[vk::BufferCopy { src_offset: off, dst_offset: 0, size: 16 }]);
        let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
        device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &mb, &[], &[]);
        device.cmd_update_buffer(cb, mirror, off, &bytes);
    }));
    r.ok().map(|_| Stash { off, buf })
}

/// The output pass's own size constants back in the mirror after its draw.
pub fn output_pass_restore(ex: &mut Exec, s: Stash) {
    let (mirror, device) = (ex.mirror.buffer, ex.gpu.device.clone());
    let r = ex.hook_tagged(TAG_CONSTS_OUT, Box::new(move |cb| unsafe {
        device.cmd_copy_buffer(cb, s.buf, mirror, &[vk::BufferCopy { src_offset: 0, dst_offset: s.off, size: 16 }]);
    }));
    if let Err(e) = r {
        stage_b_failed(format!("the output pass's constants could not be put back: {e}"));
    }
}

/// The output pass reads ours: said the first time and when what it found changes.
pub fn note_output_pass(views: usize, in_rec: usize, at: Option<u64>, patched: bool) {
    static LAST: Mutex<Option<(usize, usize, bool, bool)>> = Mutex::new(None);
    let now = (views, in_rec, at.is_some(), patched);
    let mut l = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *l != Some(now) {
        *l = Some(now);
        if in_rec == 0 && !patched {
            crate::warn!("native upscaler: the output pass reads the upscaled composite ({views} view(s)) but its size constants were not found: it scales it as if at the render size");
        } else {
            crate::info!("native upscaler: the output pass reads the upscaled composite ({views} view(s)); its size constants given for it {} ({in_rec} in its record{})", if patched { "in the mirror around its draw" } else { "in its record" }, at.map_or(String::new(), |a| format!(", at {a:#x}")));
        }
    }
}
