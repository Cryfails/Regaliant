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
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering::Relaxed};

use ::native::upscale::dlss::{FEATURE_DLSS_G, FEATURE_REFLEX, FrameGen, Sl};

/// DLSS-G's, Reflex's and PCL's functions, once the device took Streamline's additions.
static FG: OnceLock<FrameGen> = OnceLock::new();

/// Why frame generation is not offered on this device (empty: it is).
static WHY_NOT: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// DLSS-G loaded in Streamline now (`slSetFeatureLoaded`): the swapchain made while it is loaded
/// is Streamline's frame generation's.
static LOADED: AtomicBool = AtomicBool::new(false);

/// The frames DLSS-G generates for each of the game's: 0 off, 1 (2x), 2 (3x), 3 (4x). Set by
/// the Frame Generation setting when it changes (`set_choice`) and by `native set fg <n>`.
pub static AB_FG: AtomicU8 = AtomicU8::new(0);

/// `native set fgkind n`: which frame generation the setting runs, 0 DLSS-G where it is offered
/// and FSR's elsewhere, 1 FSR's on any card (a test of it on this RTX 4090).
pub static AB_FG_KIND: AtomicU8 = AtomicU8::new(0);

/// The most frames DLSS-G generates between two of the game's on this card (its state once
/// loaded; 0 not known yet).
static MAX_GEN: AtomicU32 = AtomicU32::new(0);

/// The Frame Generation setting (Graphics & Display: Off, 2x, 3x, 4x as 0 to 3), given by the
/// settings each time they are applied: taken when it changes, so a test's `native set fg`
/// holds until the setting itself changes.
pub fn set_choice(v: u32) {
    static LAST: AtomicU32 = AtomicU32::new(u32::MAX);
    let v = v.min(3);
    if LAST.swap(v, Relaxed) == v {
        return;
    }
    AB_FG.store(v as u8, Relaxed);
    crate::info!("native framegen: Frame Generation {} in the settings", ["off", "2x", "3x", "4x"][v as usize]);
}

/// Whether the settings offer Frame Generation: native runs on its own, and DLSS-G's files are
/// in the upscalers folder (the player's own) on a card not found without DLSS-G (known once
/// Streamline has started on it: `note_support`), or FSR's library is there (its queues on the
/// device, once it is made: `fsrfg::may_offer`).
pub fn may_offer() -> bool {
    let dlss_g = super::own() && super::upscale::sl_features(&super::upscale::lib_dir()).contains(&FEATURE_DLSS_G) && WHY_NOT.lock().map(|w| w.is_empty()).unwrap_or(false);
    dlss_g || super::fsrfg::may_offer()
}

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

/// Frame generation refused for the session (`why`): the device was made without Streamline's
/// additions, so the PC menu does not offer it (`may_offer`).
pub fn refuse(why: &str) {
    *WHY_NOT.lock().unwrap_or_else(|e| e.into_inner()) = why.to_string();
}

/// Frame generation after the device is made with Streamline's additions: its functions taken,
/// DLSS-G loaded when the setting has it on and unloaded until it is turned on otherwise, and
/// Reflex's low-latency mode with it, as `set_loaded` has them when the setting changes in play.
/// (Until 0.2.1 the start loaded DLSS-G with Reflex's low-latency mode off: a player's game
/// started with Frame Generation on generated no frame all session, its state saying Reflex was
/// not running, until the setting was turned off and on. Its tests had turned it on in play.)
pub fn start(sl: &Sl) {
    if !sl.features.contains(&FEATURE_DLSS_G) {
        return;
    }
    let why = WHY_NOT.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let fg = match FrameGen::new(sl) {
        Ok(fg) => fg,
        Err(e) => {
            crate::warn!("native framegen: DLSS-G not offered: its functions not found ({e})");
            return;
        }
    };
    let want = AB_FG.load(Relaxed) != 0 && why.is_empty();
    if want {
        test_focus(sl);
    }
    match sl.set_feature_loaded(FEATURE_DLSS_G, want) {
        Ok(()) => LOADED.store(want, Relaxed),
        Err(e) => crate::warn!("native framegen: {e}"),
    }
    let on = LOADED.load(Relaxed);
    if let Err(e) = fg.reflex(on, 0) {
        crate::warn!("native framegen: Reflex's options not set ({e})");
    }
    let _ = FG.set(fg);
    if why.is_empty() {
        crate::info!(
            "native framegen: DLSS-G offered on this device ({} now; Reflex's low-latency mode {})",
            if on { "loaded" } else { "unloaded until it is turned on" },
            if on { "on" } else { "off" }
        );
    } else {
        crate::info!("native framegen: DLSS-G not offered on this device: {why}");
    }
}

/// Whether DLSS-G can run here.
pub fn offered() -> bool {
    FG.get().is_some() && WHY_NOT.lock().map(|w| w.is_empty()).unwrap_or(false)
}

/// `native set fgdiag <n>`: the next n lines of the frames' numbering logged (the walk's flips
/// with the title's flip argument, the title's submits and steps).
pub static AB_FG_DIAG: AtomicU8 = AtomicU8::new(0);

/// `native set fgshow n` (diagnosis): the window shows frame generation's input in place of
/// the picture, 1 the HUD-less picture, 2 the UI alpha (red), as the presenter makes them at
/// the window's size; they are made while it is on, frame generation loaded or not.
pub static AB_FG_SHOW: AtomicU8 = AtomicU8::new(0);

/// `fgshow`'s value.
pub fn show_inputs() -> u8 {
    AB_FG_SHOW.load(Relaxed)
}

/// Whether frame generation's HUD-less picture and UI alpha are made (`Front::fg_hudless`, the
/// presenter's `own_fg_inputs`): while DLSS-G is loaded, FSR's runs or `fgshow` shows them.
pub fn inputs_wanted() -> bool {
    loaded() || super::fsrfg::on() || show_inputs() != 0
}

/// Why a frame went without its HUD-less picture or UI alpha: the first eight and then at
/// powers of two.
pub fn inputs_note(e: String) {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        crate::warn!("native framegen: {e} ({n} so far)");
    }
}

/// A line of `fgdiag` while it has lines left.
pub fn diag(line: impl FnOnce() -> String) {
    if AB_FG_DIAG.load(Relaxed) == 0 {
        return;
    }
    if AB_FG_DIAG.fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1)).is_ok() {
        crate::info!("native framegen: {}", line());
    }
}

/// Reflex's sleep and markers on: its functions loaded (they are called every frame whatever
/// its mode: the guide's rule).
pub fn markers_on() -> bool {
    FG.get().is_some()
}

fn sl() -> Option<&'static Sl> {
    super::upscale::SL.get()
}

/// An error of Reflex's or PCL's calls: the first few said.
fn note(what: &str, r: Result<(), String>) {
    if let Err(e) = r {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, Relaxed) < 8 {
            crate::warn!("native framegen: {what}: {e}");
        }
    }
}

/// After the title's frame step (its main thread): the end of frame `f`'s simulation, then
/// Reflex's sleep and the start of the next frame's simulation, numbered `f + 1`.
pub fn on_step(f: u64) {
    use ::native::upscale::dlss::Marker;
    let (Some(fg), Some(sl)) = (FG.get(), sl()) else { return };
    let f = f as u32;
    note("the simulation's end", fg.marker(sl, Marker::SimulationEnd, f));
    note("Reflex's sleep", fg.sleep(sl, f.wrapping_add(1)));
    note("the simulation's start", fg.marker(sl, Marker::SimulationStart, f.wrapping_add(1)));
    diag(|| format!("the step of the frame ending at flip {f}"));
}

/// The executor's flip `f` (its order thread): the end of its submissions for frame f and the
/// start of the next frame's.
pub fn on_flip(f: u64) {
    use ::native::upscale::dlss::Marker;
    let (Some(fg), Some(sl)) = (FG.get(), sl()) else { return };
    let f = f as u32;
    note("the submissions' end", fg.marker(sl, Marker::RenderSubmitEnd, f));
    note("the submissions' start", fg.marker(sl, Marker::RenderSubmitStart, f.wrapping_add(1)));
}

/// Before the presenter's present of the picture of flip `f` (the presenting thread): the
/// present's start, the frame Streamline's frame generation takes for it.
pub fn before_present(f: u64) {
    use ::native::upscale::dlss::Marker;
    let (Some(fg), Some(sl)) = (FG.get(), sl()) else { return };
    note("the present's start", fg.marker(sl, Marker::PresentStart, f as u32));
}

/// After it: the present's end, and every 600 presents Reflex's reports of the frames.
pub fn after_present(f: u64) {
    use ::native::upscale::dlss::Marker;
    let (Some(fg), Some(sl)) = (FG.get(), sl()) else { return };
    note("the present's end", fg.marker(sl, Marker::PresentEnd, f as u32));
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, Relaxed);
    if n % 600 == 300 {
        match fg.reflex_state(4) {
            Ok(r) => crate::info!(
                "native framegen: Reflex at flip {f}: its low-latency mode {}, its reports {}; the newest frames (frame, simulation start to present end in us, the GPU's render time and frame time in us): {:?}; the swapchain's driver calls that waited for another so far: {}",
                if r.low_latency { "offered" } else { "not offered" },
                if r.reports { "offered" } else { "not offered" },
                r.newest,
                ::native::upscale::dlss::below::swapchain_waits()
            ),
            Err(e) => note("Reflex's state", Err(e)),
        }
    }
}

/// The frame number of the frame whose TAA the executor reaches with `flip` flips done before
/// it: the walk's flip that ends it.
pub fn index_at_taa(flip: u64) -> u32 {
    flip.wrapping_add(1) as u32
}

// ---- DLSS-G's frames ----

/// DLSS-G's viewport (one: the scene's; DLSS's own viewports are numbered from 0).
const VP_G: u32 = 0x4647;

/// DLSS-G to be loaded (Some(true)) or unloaded (Some(false)) now: chosen (`native set fg`,
/// until the PC setting has its own place) and offered here, against what is loaded; a switch
/// that failed not tried again until the choice changes.
pub fn switch_due() -> Option<bool> {
    let chosen = AB_FG.load(Relaxed) != 0;
    let r = REFUSED.load(Relaxed);
    if (r == 1 && !chosen) || (r == 2 && chosen) {
        REFUSED.store(0, Relaxed);
    }
    let want = chosen && offered() && AB_FG_KIND.load(Relaxed) != 1;
    if want == loaded() {
        return None;
    }
    let r = REFUSED.load(Relaxed);
    if (want && r == 1) || (!want && r == 2) {
        return None;
    }
    Some(want)
}

/// A switch of DLSS-G that failed: 1 turning it on, 2 turning it off.
static REFUSED: AtomicU8 = AtomicU8::new(0);

/// Turning DLSS-G on or off failed (the presenter's switch): said, and not tried again until the
/// choice changes.
pub fn refused(on: bool, e: &str) {
    crate::warn!("native framegen: DLSS-G not turned {}: {e}", if on { "on" } else { "off" });
    REFUSED.store(if on { 1 } else { 2 }, Relaxed);
    if on {
        crate::pcsettings::popup::note("PC_NOTE_FG", "PC_NOTE_FG_OFF");
    }
}

/// DLSS-G loaded now: the swapchain made now is frame generation's.
pub fn loaded() -> bool {
    LOADED.load(Relaxed)
}

/// DLSS-G loaded or unloaded (the presenter's thread with its swapchain destroyed: the guide's
/// section 18), Reflex's low-latency mode with it (frame generation runs with it on).
pub fn set_loaded(on: bool) -> Result<(), String> {
    let (Some(fg), Some(sl)) = (FG.get(), sl()) else { return Err("Streamline is not started".into()) };
    if on {
        test_focus(sl);
    }
    below_notes();
    if let Some(m) = super::present::below_summary() {
        crate::info!("native framegen: before DLSS-G was {}: {m}", if on { "loaded" } else { "unloaded" });
    }
    sl.set_feature_loaded(FEATURE_DLSS_G, on)?;
    LOADED.store(on, Relaxed);
    if on {
        max_gen(fg);
    }
    note("Reflex's options", fg.reflex(on, 0));
    *OPTIONS.lock().unwrap_or_else(|e| e.into_inner()) = None;
    crate::info!("native framegen: DLSS-G {}; Reflex's low-latency mode {}", if on { "loaded" } else { "unloaded" }, if on { "on" } else { "off" });
    Ok(())
}

/// The card's most frames generated, from DLSS-G's state (loaded).
fn max_gen(fg: &FrameGen) -> u32 {
    match fg.state(VP_G) {
        Ok(s) => {
            let m = s.max_generated.max(1);
            if MAX_GEN.swap(m, Relaxed) != m {
                crate::info!("native framegen: this card generates {m} frame(s) at most between two of the game's");
            }
            m
        }
        Err(_) => {
            // (Asked again at the next state's note.)
            let _ = MAX_GEN.compare_exchange(0, 1, Relaxed, Relaxed);
            MAX_GEN.load(Relaxed).max(1)
        }
    }
}

/// Test runs keep the game's window behind the user's windows (`DS_WINDOW_BEHIND=1`), where
/// DLSS-G generates no frames ("window not focused"): there Streamline is told the game's
/// window has the focus, as a player's has while playing (`Sl::answer_focus`). Said once.
fn test_focus(sl: &Sl) {
    static DONE: std::sync::Once = std::sync::Once::new();
    if std::env::var("DS_WINDOW_BEHIND").ok().as_deref() != Some("1") {
        return;
    }
    DONE.call_once(|| {
        let Some(w) = crate::gpu::vk::window::get() else {
            crate::warn!("native framegen: no window to tell Streamline has the focus");
            return;
        };
        match sl.answer_focus(w.hwnd as usize) {
            Ok(()) => crate::info!("native framegen: the window kept behind others for a test run: Streamline told it has the focus, as a player's window has"),
            Err(e) => crate::warn!("native framegen: Streamline not told the test run's window has the focus: {e}"),
        }
    });
}

/// The frames whose inputs were tagged: bit `f % 256` set to `f`'s number.
static TAGGED: std::sync::Mutex<[u32; 256]> = std::sync::Mutex::new([0; 256]);

/// The inputs' size and formats at the last tagging (DLSS-G's options).
static INPUTS: std::sync::Mutex<Option<((u32, u32), ash::vk::Format, ash::vk::Format)>> = std::sync::Mutex::new(None);

/// DLSS-G's options as last set (None: to be set at the next present).
static OPTIONS: std::sync::Mutex<Option<::native::upscale::dlss::GOptions>> = std::sync::Mutex::new(None);

/// The view of a frame and the previous frame's view-projection for DLSS-G's constants.
static PREV: std::sync::Mutex<::native::upscale::dlss::Prev> = std::sync::Mutex::new(::native::upscale::dlss::Prev::new());

/// DLSS-G's inputs of frame `f`, recorded into `cb` in the executor's TAA hook: the frame's
/// constants for DLSS-G's viewport, its depth and motion vectors (finite: the motion kernel's
/// copy) copied by Streamline in `cb` (`eOnlyValidNow`: the executor's images are its own
/// again after this frame). Each image with a sampled view.
pub fn tag_frame(cb: ash::vk::CommandBuffer, f: u32, view: &::native::upscale::dlss::View, depth: ::native::upscale::Img, motion: ::native::upscale::Img) -> Result<(), String> {
    use ::native::upscale::dlss::{BT_DEPTH_G, BT_MVEC_G, LIFE_ONLY_VALID_NOW, Tag};
    use ash::vk::ImageUsageFlags as U;
    let sl = sl().ok_or("Streamline is not started")?;
    {
        let mut prev = PREV.lock().unwrap_or_else(|e| e.into_inner());
        sl.set_view(f, VP_G, view, &mut prev)?;
    }
    let area = (0, 0, view.render.0, view.render.1);
    let tags = [
        Tag { img: Some(depth), usage: U::SAMPLED | U::DEPTH_STENCIL_ATTACHMENT, ty: BT_DEPTH_G, life: LIFE_ONLY_VALID_NOW, area },
        Tag { img: Some(motion), usage: U::SAMPLED | U::STORAGE, ty: BT_MVEC_G, life: LIFE_ONLY_VALID_NOW, area },
    ];
    sl.tag(f, VP_G, &tags, cb)?;
    TAGGED.lock().unwrap_or_else(|e| e.into_inner())[f as usize % 256] = f;
    *INPUTS.lock().unwrap_or_else(|e| e.into_inner()) = Some((view.render, motion.format, depth.format));
    diag(|| format!("DLSS-G's inputs of frame {f} tagged ({}x{})", view.render.0, view.render.1));
    Ok(())
}

/// Frame `f`'s HUD-less picture and UI alpha at the back buffer's size (the presenter's, in
/// GENERAL, made the way the picture is brought to the window), tagged in its command buffer
/// before its present: Streamline copies them there.
pub fn tag_inputs(cb: ash::vk::CommandBuffer, f: u64, hudless: ::native::upscale::Img, ui: ::native::upscale::Img) -> Result<(), String> {
    use ::native::upscale::dlss::{BT_HUDLESS, BT_UI_ALPHA, LIFE_ONLY_VALID_NOW, Tag};
    use ash::vk::ImageUsageFlags as U;
    let sl = sl().ok_or("Streamline is not started")?;
    let usage = U::SAMPLED | U::TRANSFER_SRC | U::TRANSFER_DST;
    let tags = [
        Tag { img: Some(hudless), usage, ty: BT_HUDLESS, life: LIFE_ONLY_VALID_NOW, area: (0, 0, 0, 0) },
        Tag { img: Some(ui), usage, ty: BT_UI_ALPHA, life: LIFE_ONLY_VALID_NOW, area: (0, 0, 0, 0) },
    ];
    sl.tag(f as u32, VP_G, &tags, cb)?;
    diag(|| format!("DLSS-G's HUD-less picture and UI alpha of frame {f} tagged ({}x{} {:?}, {:?})", hudless.width, hudless.height, hudless.format, ui.format));
    Ok(())
}

/// Whether frame `f`'s inputs were tagged.
fn was_tagged(f: u64) -> bool {
    TAGGED.lock().unwrap_or_else(|e| e.into_inner())[f as usize % 256] == f as u32
}

/// DLSS-G's options for the present of frame `f`'s picture (the presenting thread, before its
/// present, while DLSS-G is loaded): frames generated for a frame whose inputs were tagged,
/// none for another (menus, loads, videos: the guide's 6.4) with its resources kept; set when
/// they change. `back`: the swapchain's size, format and image count; `ui`: the formats of the
/// HUD-less picture and UI alpha tagged with it (`tag_inputs`), the UI then recomposed by
/// DLSS-G over the scene it generates (the guide's 6.6).
pub fn options_for(f: u64, back: (u32, u32), format: ash::vk::Format, images: u32, ui: Option<(ash::vk::Format, ash::vk::Format)>) {
    use ::native::upscale::dlss::GOptions;
    if !loaded() {
        return;
    }
    let Some(fg) = FG.get() else { return };
    let inputs = *INPUTS.lock().unwrap_or_else(|e| e.into_inner());
    let ((w, h), mf, df) = inputs.unwrap_or(((0, 0), ash::vk::Format::UNDEFINED, ash::vk::Format::UNDEFINED));
    // (The frames chosen, at most the card's: 3x and 4x need an RTX 50.)
    let chosen = (AB_FG.load(Relaxed) as u32).max(1);
    let max = match MAX_GEN.load(Relaxed) {
        0 => max_gen(fg),
        m => m,
    };
    let frames = chosen.min(max);
    if frames < chosen {
        static SAID: AtomicU32 = AtomicU32::new(0);
        if SAID.swap(chosen, Relaxed) != chosen {
            crate::info!("native framegen: Frame Generation {}x chosen: this card generates {max} frame(s) at most between two of the game's ({}x)", chosen + 1, max + 1);
        }
    }
    let o = GOptions {
        on: was_tagged(f) && inputs.is_some(),
        frames,
        retain: true,
        back_buffers: images,
        mvec_depth: (w, h),
        color: back,
        color_format: format,
        mvec_format: mf,
        depth_format: df,
        hudless_format: ui.map_or(ash::vk::Format::UNDEFINED, |u| u.0),
        ui_format: ui.map_or(ash::vk::Format::UNDEFINED, |u| u.1),
        ui_recomposition: ui.is_some(),
    };
    let mut last = OPTIONS.lock().unwrap_or_else(|e| e.into_inner());
    if last.as_ref() == Some(&o) {
        return;
    }
    match fg.set_options(VP_G, &o) {
        Ok(()) => {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let n = N.fetch_add(1, Relaxed);
            if n < 16 || n.is_power_of_two() {
                crate::info!("native framegen: DLSS-G {} from frame {f} ({} so far): the back buffer {}x{} {:?} ({} images), its inputs {}x{} {:?} {:?}, {}", if o.on { "generating" } else { "not generating" }, n + 1, back.0, back.1, format, images, w, h, mf, df, ui.map_or("no HUD-less picture or UI alpha".to_string(), |u| format!("the HUD-less picture in {:?} and the UI alpha in {:?}, the UI recomposed", u.0, u.1)));
            }
            *last = Some(o);
        }
        Err(e) => note("DLSS-G's options", Err(e)),
    }
}

/// What happened below Streamline's present or AMD's swapchain, for the log.
pub(super) fn below_notes() {
    for m in ::native::upscale::dlss::below::take_notes() {
        crate::info!("native framegen: below Streamline: {m}");
    }
}

/// DLSS-G's state each 600 presents while it is loaded (the presenting thread), with the
/// presents below Streamline's since the last time.
pub fn state_note(f: u64) {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if !loaded() || N.fetch_add(1, Relaxed) % 600 != 120 {
        return;
    }
    below_notes();
    if let Some(m) = super::present::below_summary() {
        crate::info!("native framegen: {m}");
    }
    let Some(fg) = FG.get() else { return };
    max_gen(fg);
    match fg.state(VP_G) {
        Ok(s) => crate::info!("native framegen: DLSS-G's state at frame {f}: status {:#x}, {} frames presented since the last call, at most {} generated, its memory {:.0} MiB, its least size {}, vertical sync {}", s.status, s.presented, s.max_generated, s.vram as f64 / 1048576.0, s.min_size, if s.vsync { "offered" } else { "not offered" }),
        Err(e) => note("DLSS-G's state", Err(e)),
    }
}

// ---- The frames' numbers ----

/// The title's submits of its frames not yet paired with the walk's flips: the submissions
/// handed to the walk before each (`shadow::handed`) and the title's number of the frame.
static SUBMITTED: std::sync::Mutex<std::collections::VecDeque<(u64, u32)>> = std::sync::Mutex::new(std::collections::VecDeque::new());

/// The walk's flip of a frame less the title's number of it (u64::MAX: not known yet).
static WALK_LESS_TITLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// The title's submit of its frame `frame` with its flip (the render thread, at
/// CRenderContext::SubmitAndFlip's entry): its submissions come after those handed now.
pub fn note_submit(frame: u32) {
    let mut q = SUBMITTED.lock().unwrap_or_else(|e| e.into_inner());
    if q.len() >= 128 {
        q.clear();
    }
    q.push_back((super::shadow::handed(), frame));
}

/// The walk's flip `flip` (the walk's thread): paired with the newest submit of the title's
/// before the submission it walks (that submit's flip: one submit, one flip), whose number it
/// ends; the difference learned, a change said.
pub fn note_walk_flip(flip: u64) {
    let seq = super::shadow::walking();
    let frame = {
        let mut q = SUBMITTED.lock().unwrap_or_else(|e| e.into_inner());
        let mut last = None;
        while q.front().is_some_and(|&(handed, _)| handed <= seq) {
            last = q.pop_front().map(|e| e.1);
        }
        last
    };
    let Some(frame) = frame else { return };
    let k = flip.wrapping_sub(u64::from(frame));
    let was = WALK_LESS_TITLE.swap(k, Relaxed);
    if was != k {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, Relaxed) < 16 {
            crate::info!("native framegen: the walk's flip of a frame is the title's number of it plus {} (was {}; flip {flip}, the title's frame {frame})", k as i64, if was == u64::MAX { "not known".to_string() } else { (was as i64).to_string() });
        }
    }
}

/// The walk's flip of a frame less the title's number of it, once learned.
pub fn walk_less_title() -> Option<u64> {
    let k = WALK_LESS_TITLE.load(Relaxed);
    (k != u64::MAX).then_some(k)
}

/// Frame `f`'s inputs could not be tagged: the first few said.
pub fn tag_failed(f: u32, e: &str) {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if N.fetch_add(1, Relaxed) < 8 {
        crate::warn!("native framegen: frame {f}'s inputs not tagged: {e}");
    }
}
