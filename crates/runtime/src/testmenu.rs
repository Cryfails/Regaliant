//! The test menu (Home): live switches for the measured changes and a named copy of the save at
//! the spot, drawn as a list box in the game's window (`textbox`; the title's own boxes work as
//! before). Home or Insert, or L3 + R3 pressed together on a pad, opens it in play, the arrows or the
//! d-pad choose, Left/Right, Enter or A change a row, Home, Esc or B close it. The game is not
//! paused. Choices persist in `<user>/testmenu.txt` (`name = on|off`) and apply at the next
//! start (`init`); an env var (diagnostics.txt too) wins over the file. Never pressing Home
//! changes nothing: no box, no swallowed input, and at most one atomic load per key press, pad
//! poll, presented frame and save commit.
//!
//! Lock order: `MENU` is a leaf (nothing else is taken while it is held).

use crate::gpu::tune;
use crate::menubox::{self, Hit};
use parking_lot::Mutex;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// The menu is open (the one thing the hot paths read).
static OPEN: AtomicBool = AtomicBool::new(false);
/// Set by `init` unless headless, safe mode or `DS_TEST_MENU=0`.
static ENABLED: AtomicBool = AtomicBool::new(false);
/// The pad's first poll after opening: a button held then is no press.
static FIRST_POLL: AtomicBool = AtomicBool::new(false);
/// The name box (a host text entry) is up.
static NAMING: AtomicBool = AtomicBool::new(false);
/// A test-save copy waits for the game's save.
static ARMED: AtomicBool = AtomicBool::new(false);
/// The startup preload is off for this session (the file said so at boot) and as chosen now.
static PRELOAD_BOOT_OFF: AtomicBool = AtomicBool::new(false);
static PRELOAD_NOW_OFF: AtomicBool = AtomicBool::new(false);
/// The rainbow fix's choice made in the menu (0 off, 1 on, 2 none yet): it applies at the next start
/// (`Spec::pkrtz_rtz` is read when a shader is translated, so the tune is left alone).
static PKRTZ_CHOICE: AtomicU32 = AtomicU32::new(2);
/// The texture detail feedback choice made in the menu (0 measured, 1 full, 2 none yet): applies at the
/// next start (`Spec::lod_stats` is read when a shader is translated, so the tune is left alone).
static LOD_CHOICE: AtomicU32 = AtomicU32::new(2);
/// A saved On for the 16-byte wait fix waits for the flip counter (`FORWARD_FROM`).
static FWD_PENDING: AtomicBool = AtomicBool::new(false);
/// The flip from which a saved On for the 16-byte wait fix takes effect (30 s at 60 flips/s).
const FORWARD_FROM: u64 = 1800;
/// The flip at which Async compute's On comes on (`tune async_compute_at`'s default).
const ASYNC_AT: u64 = 1800;
/// How long a test-save copy waits for the game's save before taking the latest committed one.
const SAVE_WAIT: Duration = Duration::from_secs(60);

static FILE: OnceLock<PathBuf> = OnceLock::new();
static USER_DIR: OnceLock<PathBuf> = OnceLock::new();

struct State {
    /// The row with the nav focus (`ROWS.len()`: the Close button).
    sel: usize,
    status: String,
    /// The pad's held direction and when it repeats next.
    repeat: Option<(i32, Instant)>,
    /// The choices the player made (key, on): what `testmenu.txt` holds.
    saved: Vec<(String, bool)>,
    /// The part of the window under the pointer, and the one a left press began on.
    hover: Hit,
    held: Hit,
    /// A title-bar drag: where in the window it was grabbed (design units).
    drag: Option<(f32, f32)>,
    /// The window's top left in design units from the picture's top left (this session only).
    pos: (f32, f32),
    /// The open dropdown: its row and the highlighted choice.
    popup: Option<(usize, usize)>,
    /// The nav outline shows (a key or pad press shows it, the pointer hides it).
    nav_visible: bool,
    /// The pointer's last client position and when it last moved; when the nav outline last moved.
    mouse: (f32, f32),
    mouse_at: Option<Instant>,
    nav_at: Option<Instant>,
}

static MENU: Mutex<State> = Mutex::new(State {
    sel: 0,
    status: String::new(),
    repeat: None,
    saved: Vec::new(),
    hover: Hit::None,
    held: Hit::None,
    drag: None,
    pos: (40.0, 40.0),
    popup: None,
    nav_visible: false,
    mouse: (0.0, 0.0),
    mouse_at: None,
    nav_at: None,
});

/// A row's state now: whether it counts as on, and the words shown at the right.
pub struct Val {
    pub on: bool,
    pub text: String,
}

impl Val {
    fn new(on: bool, text: impl Into<String>) -> Val {
        Val { on, text: text.into() }
    }
    fn onoff(on: bool) -> Val {
        Val::new(on, if on { "On" } else { "Off" })
    }
}

#[derive(PartialEq, Eq, Clone, Copy)]
pub enum Kind {
    Toggle,
    Action,
}

pub struct Row {
    /// The name in `testmenu.txt` and the logs.
    pub key: &'static str,
    pub label: &'static str,
    /// One line under the row (at most `HINT_MAX` characters: the box's width).
    pub hint: &'static str,
    pub kind: Kind,
    /// The section's title in the window.
    pub section: &'static str,
    /// A combo's two choices (index 0 is On); none: a checkbox or a button.
    pub choices: Option<[&'static str; 2]>,
    /// The state in effect now.
    pub read: fn() -> Val,
    /// Applies a choice live (logs its own tune lines); persisted-only rows store it.
    pub write: fn(bool),
}

#[cfg(test)]
const LABEL_MAX: usize = 36;
#[cfg(test)]
const HINT_MAX: usize = 70;
#[cfg(test)]
const NOTE_MAX: usize = 30;

static ROWS: [Row; 15] = [
    Row {
        key: "async_compute",
        label: "Async compute",
        hint: "Compute work on its own queue (on from 30 s into play)",
        kind: Kind::Toggle,
        section: "GPU queues",
        choices: None,
        read: read_async,
        write: write_async,
    },
    Row {
        key: "record_defer",
        label: "Compute batch recording",
        hint: "Records compute batches later, in groups (15) or at once (5)",
        kind: Kind::Toggle,
        section: "GPU queues",
        choices: None,
        read: read_defer,
        write: write_defer,
    },
    Row {
        key: "forward_compute",
        label: "16-byte wait fix",
        hint: "Skips a compute queue's wait on a 16-byte value the copy writes",
        kind: Kind::Toggle,
        section: "GPU queues",
        choices: None,
        read: read_forward,
        write: write_forward,
    },
    Row {
        key: "async_cs_groups",
        label: "Background visual compute shaders",
        hint: "Lighting, fog and post passes skip frames instead of stalling",
        kind: Kind::Toggle,
        section: "GPU queues",
        choices: None,
        read: read_cs_groups,
        write: write_cs_groups,
    },
    Row {
        key: "par_min",
        label: "Bigger helper runs",
        hint: "Graphics helpers take runs of 64 commands or more (Off: any size)",
        kind: Kind::Toggle,
        section: "CPU threads",
        choices: None,
        read: read_par_min,
        write: write_par_min,
    },
    Row {
        key: "turn_wake",
        label: "Helper turn wake-up",
        hint: "Wakes only the helper whose turn it is, ready ahead (Off: all)",
        kind: Kind::Toggle,
        section: "CPU threads",
        choices: None,
        read: read_turn_wake,
        write: write_turn_wake,
    },
    Row {
        key: "read_wait_narrow",
        label: "Narrow read wait",
        hint: "A read waits for its one writer batch and keeps recording",
        kind: Kind::Toggle,
        section: "CPU threads",
        choices: None,
        read: read_narrow,
        write: write_narrow,
    },
    Row {
        key: "shader_notice",
        label: "Shader notice during play",
        hint: "A corner note while shaders load or compile",
        kind: Kind::Toggle,
        section: "Shaders",
        choices: None,
        read: read_notice,
        write: write_notice,
    },
    Row {
        key: "startup_preload",
        label: "Startup shader preload",
        hint: "Loads the stored shaders before play (applies at the next start)",
        kind: Kind::Toggle,
        section: "Shaders",
        choices: None,
        read: read_preload,
        write: write_preload,
    },
    Row {
        key: "pkrtz_rtz",
        label: "Rainbow fix (half-float rounding)",
        hint: "Bright pixels stop turning into infinity (applies at the next start)",
        kind: Kind::Toggle,
        section: "Shaders",
        choices: None,
        read: read_pkrtz,
        write: write_pkrtz,
    },
    Row {
        key: "async_gfx_fallback",
        label: "Fallback draw while shaders compile",
        hint: "Draws with the other mode's shader instead of leaving the object out",
        kind: Kind::Toggle,
        section: "Shaders",
        choices: None,
        read: read_fallback,
        write: write_fallback,
    },
    Row {
        key: "uncapped_hz",
        label: "Uncapped frame clock",
        hint: "Uncapped: flips on 1 ms steps (On) or the display's 240 Hz grid (Off)",
        kind: Kind::Toggle,
        section: "Frame and image",
        choices: Some(["1 ms", "240 Hz steps"]),
        read: read_uncapped_hz,
        write: write_uncapped_hz,
    },
    Row {
        key: "upscale_exposure",
        label: "Upscaler exposure from the game",
        hint: "The upscalers get the game's exposure (Off: their own auto exposure)",
        kind: Kind::Toggle,
        section: "Frame and image",
        choices: None,
        read: read_upscale_exposure,
        write: write_upscale_exposure,
    },
    Row {
        key: "lod_stats",
        label: "Texture detail feedback",
        hint: "Full: full-detail textures, more memory; Measured: as drawn",
        kind: Kind::Toggle,
        section: "Frame and image",
        choices: Some(["Full", "Measured"]),
        read: read_lod,
        write: write_lod,
    },
    Row {
        key: "copy_save",
        label: "Copy save for testing",
        hint: "Names a copy of the save the game writes next (click or Enter)",
        kind: Kind::Action,
        section: "Saves",
        choices: None,
        read: read_copy,
        write: |_| {},
    },
];

fn flip() -> u64 {
    crate::gpu::FRAMES.load(Relaxed)
}

/// Sets a GPU switch and logs it in the shape of the control channel's `tune` line.
fn set_tune(name: &str, v: u64) -> bool {
    let ok = tune::set(name, v);
    if ok {
        crate::info!("menu: tune {name} = {v} at flip {}", flip());
    }
    ok
}

fn read_async() -> Val {
    let (ac, at) = (tune::async_compute(), tune::async_compute_at());
    if ac >= 2 {
        Val::new(true, "On")
    } else if at != 0 {
        if !crate::gpu::vk::async_compute_boot() {
            Val::new(true, "On (next start)")
        } else if flip() >= at {
            Val::new(true, "On")
        } else {
            Val::new(true, format!("On from flip {at}"))
        }
    } else {
        Val::onoff(false)
    }
}

fn write_async(on: bool) {
    // (Never `async_compute` 2: it lost the device at boot, FINDINGS 2026-11-18; `async_compute_at`
    // keeps today's default: on in play, off in the boot.)
    set_tune("async_compute", 0);
    set_tune("async_compute_at", if on { ASYNC_AT } else { 0 });
}

fn read_defer() -> Val {
    match tune::record_defer() {
        15 => Val::onoff(true),
        5 => Val::onoff(false),
        v => Val::new(false, format!("Custom ({v})")),
    }
}

fn write_defer(on: bool) {
    set_tune("record_defer", if on { 15 } else { 5 });
}

fn read_forward() -> Val {
    if FWD_PENDING.load(Relaxed) {
        return Val::new(true, "On (from 30 s into play)");
    }
    match tune::value("forward_compute") {
        None => Val::new(false, "Not in this build"),
        Some(0) => Val::onoff(false),
        Some(_) => Val::onoff(true),
    }
}

fn write_forward(on: bool) {
    FWD_PENDING.store(false, Relaxed);
    set_tune("forward_compute", on as u64);
}

fn read_notice() -> Val {
    match crate::perfhud::shader_notice() {
        0 => Val::onoff(false),
        2 => Val::onoff(true),
        _ => Val::new(true, "Compiles only"),
    }
}

fn write_notice(on: bool) {
    let v = if on { 2 } else { 0 };
    crate::perfhud::set_shader_notice(v);
    crate::info!("menu: tune shader_notice = {v} at flip {}", flip());
}

fn read_preload() -> Val {
    let (now, boot) = (PRELOAD_NOW_OFF.load(Relaxed), PRELOAD_BOOT_OFF.load(Relaxed));
    let word = if now { "Off" } else { "On" };
    Val::new(!now, if now != boot { format!("{word} (next start)") } else { word.to_string() })
}

fn write_preload(on: bool) {
    PRELOAD_NOW_OFF.store(!on, Relaxed);
    crate::info!("menu: tune startup_preload = {} at flip {} (next start)", on as u8, flip());
}

fn read_pkrtz() -> Val {
    let boot = tune::value("pkrtz_rtz").is_none_or(|v| v != 0);
    let now = match PKRTZ_CHOICE.load(Relaxed) {
        0 => false,
        1 => true,
        _ => boot,
    };
    let word = if now { "On" } else { "Off" };
    Val::new(now, if now != boot { format!("{word} (next start)") } else { word.to_string() })
}

fn write_pkrtz(on: bool) {
    PKRTZ_CHOICE.store(on as u32, Relaxed);
    crate::info!("menu: tune pkrtz_rtz = {} at flip {} (next start)", on as u8, flip());
}

fn read_fallback() -> Val {
    match tune::value("async_gfx_fallback") {
        None => Val::new(false, "Not in this build"),
        Some(v) => Val::onoff(v != 0),
    }
}

fn write_fallback(on: bool) {
    set_tune("async_gfx_fallback", on as u64);
}

fn read_cs_groups() -> Val {
    match tune::value("async_cs_groups") {
        None => Val::new(false, "Not in this build"),
        Some(v) => Val::onoff(v != 0),
    }
}

fn write_cs_groups(on: bool) {
    set_tune("async_cs_groups", on as u64);
}

fn read_on_tune(name: &str) -> Val {
    match tune::value(name) {
        None => Val::new(false, "Not in this build"),
        Some(v) => Val::onoff(v != 0),
    }
}

fn read_par_min() -> Val {
    read_on_tune("par_min")
}

fn write_par_min(on: bool) {
    set_tune("par_min", if on { 64 } else { 0 });
}

fn read_turn_wake() -> Val {
    read_on_tune("turn_wake")
}

fn write_turn_wake(on: bool) {
    // (Live: read once per run.)
    set_tune("turn_wake", if on { 2 } else { 0 });
}

fn read_narrow() -> Val {
    read_on_tune("read_wait_narrow")
}

fn write_narrow(on: bool) {
    set_tune("read_wait_narrow", on as u64);
}

fn read_uncapped_hz() -> Val {
    match tune::value("uncapped_hz") {
        None => Val::new(false, "Not in this build"),
        Some(0) => Val::new(false, "240 Hz steps"),
        Some(_) => Val::new(true, "1 ms"),
    }
}

fn write_uncapped_hz(on: bool) {
    // (Live: the vblank thread reads it at each pass; only with the frame rate uncapped.)
    set_tune("uncapped_hz", if on { 1000 } else { 0 });
}

fn read_upscale_exposure() -> Val {
    match tune::value("upscale_exposure") {
        None => Val::new(false, "Not in this build"),
        Some(v) => Val::onoff(v != 0),
    }
}

fn write_upscale_exposure(on: bool) {
    // (Live: read at each upscaled frame; FSR and XeSS make a new context.)
    set_tune("upscale_exposure", on as u64);
}

fn read_lod() -> Val {
    let boot = tune::value("lod_stats").unwrap_or(1);
    let now = match LOD_CHOICE.load(Relaxed) {
        0 => 3,
        1 => 1,
        _ => boot,
    };
    let word = match now {
        1 => "Full".to_string(),
        3 => "Measured".to_string(),
        v => format!("Custom ({v})"),
    };
    Val::new(now == 1, if now != boot { format!("{word} (next start)") } else { word })
}

fn write_lod(on: bool) {
    LOD_CHOICE.store(on as u32, Relaxed);
    crate::info!("menu: tune lod_stats = {} at flip {} (next start)", if on { 1 } else { 3 }, flip());
}

fn read_copy() -> Val {
    if ARMED.load(Relaxed) {
        Val::new(false, "Waiting... (Enter cancels)")
    } else {
        Val::new(false, "Enter")
    }
}

/// The preload is off for this start (the file said so; the env var wins: `boot_plan`).
pub fn preload_off() -> bool {
    PRELOAD_BOOT_OFF.load(Relaxed)
}

/// The menu is open (one atomic load).
#[inline]
pub fn open() -> bool {
    OPEN.load(Relaxed)
}

// ---------------------------------------------------------------------------------------------
// Persistence and boot

/// `name = on|off` lines; `#` comments. The names in `known` are kept, others are returned as
/// unknown.
fn parse_file(text: &str, known: &[&str]) -> (Vec<(String, bool)>, Vec<String>) {
    let (mut out, mut unknown): (Vec<(String, bool)>, Vec<String>) = (Vec::new(), Vec::new());
    for line in text.lines().map(|l| l.trim_matches(|c: char| c.is_whitespace() || c == '\u{feff}')).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let Some((k, v)) = line.split_once('=') else {
            unknown.push(line.to_string());
            continue;
        };
        let (k, v) = (k.trim(), v.trim().to_ascii_lowercase());
        let on = match v.as_str() {
            "on" | "1" => true,
            "off" | "0" => false,
            _ => {
                unknown.push(line.to_string());
                continue;
            }
        };
        if !known.contains(&k) {
            unknown.push(k.to_string());
            continue;
        }
        match out.iter_mut().find(|(n, _)| n == k) {
            Some(e) => e.1 = on,
            None => out.push((k.to_string(), on)),
        }
    }
    (out, unknown)
}

fn format_file(saved: &[(String, bool)]) -> String {
    let mut s = String::from("# Test menu (Home); written by the port\n");
    for (k, on) in saved {
        s.push_str(&format!("{k} = {}\n", if *on { "on" } else { "off" }));
    }
    s
}

#[derive(Debug, PartialEq, Eq)]
enum Boot {
    Tune(&'static str, u64),
    Notice(u8),
    PreloadOff,
    /// Saved On for the 16-byte wait fix: applied once the flip counter passes `FORWARD_FROM` (unused since 2026-11-29: on from boot).
    #[allow(dead_code)]
    ForwardLater,
    /// The row's env var is set: it wins.
    EnvWins(&'static str),
}

/// What the saved choices do at boot (pure: `env_set` tells whether an env var is set).
fn boot_plan(saved: &[(String, bool)], env_set: &dyn Fn(&str) -> bool) -> Vec<(String, bool, Boot)> {
    let mut plan = Vec::new();
    for (key, on) in saved {
        let on = *on;
        let mut push = |b: Boot| plan.push((key.clone(), on, b));
        match key.as_str() {
            "async_compute" if !on => {
                // (A true baseline: no switch on, so no compute queue made at boot.)
                for (name, env) in [("async_compute", "DS_ASYNC_COMPUTE"), ("async_compute_at", "DS_ASYNC_COMPUTE_AT")] {
                    push(if env_set(env) { Boot::EnvWins(env) } else { Boot::Tune(name, 0) });
                }
            }
            "record_defer" => push(if env_set("DS_RECORD_DEFER") { Boot::EnvWins("DS_RECORD_DEFER") } else { Boot::Tune("record_defer", if on { 15 } else { 5 }) }),
            "forward_compute" => push(if env_set("DS_FORWARD_COMPUTE") { Boot::EnvWins("DS_FORWARD_COMPUTE") } else { Boot::Tune("forward_compute", on as u64) }),
            "shader_notice" => push(if env_set("DS_SHADER_NOTICE") { Boot::EnvWins("DS_SHADER_NOTICE") } else { Boot::Notice(if on { 2 } else { 0 }) }),
            "startup_preload" if !on => push(if env_set("DS_STARTUP_PRELOAD") { Boot::EnvWins("DS_STARTUP_PRELOAD") } else { Boot::PreloadOff }),
            "pkrtz_rtz" => push(if env_set("DS_PKRTZ_RTZ") { Boot::EnvWins("DS_PKRTZ_RTZ") } else { Boot::Tune("pkrtz_rtz", on as u64) }),
            "uncapped_hz" => push(if env_set("DS_UNCAPPED_HZ") { Boot::EnvWins("DS_UNCAPPED_HZ") } else { Boot::Tune("uncapped_hz", if on { 1000 } else { 0 }) }),
            "async_cs_groups" => push(if env_set("DS_ASYNC_CS_GROUPS") { Boot::EnvWins("DS_ASYNC_CS_GROUPS") } else { Boot::Tune("async_cs_groups", on as u64) }),
            "upscale_exposure" => push(if env_set("DS_UPSCALE_EXPOSURE") { Boot::EnvWins("DS_UPSCALE_EXPOSURE") } else { Boot::Tune("upscale_exposure", on as u64) }),
            "lod_stats" => push(if env_set("DS_LOD_STATS") { Boot::EnvWins("DS_LOD_STATS") } else { Boot::Tune("lod_stats", if on { 1 } else { 3 }) }),
            "par_min" => push(if env_set("DS_PAR_MIN") { Boot::EnvWins("DS_PAR_MIN") } else { Boot::Tune("par_min", if on { 64 } else { 0 }) }),
            "turn_wake" => push(if env_set("DS_TURN_WAKE") { Boot::EnvWins("DS_TURN_WAKE") } else { Boot::Tune("turn_wake", if on { 2 } else { 0 }) }),
            "read_wait_narrow" => push(if env_set("DS_READ_WAIT_NARROW") { Boot::EnvWins("DS_READ_WAIT_NARROW") } else { Boot::Tune("read_wait_narrow", on as u64) }),
            "async_gfx_fallback" => push(if env_set("DS_ASYNC_GFX_FALLBACK") { Boot::EnvWins("DS_ASYNC_GFX_FALLBACK") } else { Boot::Tune("async_gfx_fallback", on as u64) }),
            _ => {}
        }
    }
    plan
}

/// Reads `<user>/testmenu.txt` and applies it (before the device and the title read the switches).
/// Not in safe mode, headless runs (the precompile, bench and check modes are headless) or with
/// `DS_TEST_MENU=0`.
pub fn init(paths: &dsconfig::paths::Paths, headless: bool, safe_mode: bool) {
    if headless || safe_mode || std::env::var("DS_TEST_MENU").ok().as_deref().map(str::trim) == Some("0") {
        return;
    }
    ENABLED.store(true, Relaxed);
    USER_DIR.set(paths.user.clone()).ok();
    let file = paths.user.join("testmenu.txt");
    FILE.set(file.clone()).ok();
    let text = match std::fs::read(&file) {
        Ok(b) => String::from_utf8_lossy(&b).into_owned(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            crate::info!("menu: no testmenu.txt (Home opens the test menu in play)");
            return;
        }
        Err(e) => {
            crate::warn!("menu: testmenu.txt not read: {e}");
            return;
        }
    };
    let known: Vec<&str> = ROWS.iter().filter(|r| r.kind == Kind::Toggle).map(|r| r.key).collect();
    let (saved, unknown) = parse_file(&text, &known);
    for u in &unknown {
        crate::warn!("menu: testmenu.txt: '{u}' left (not a choice of this build)");
    }
    let env_set = |name: &str| std::env::var_os(name).is_some();
    for (key, on, step) in boot_plan(&saved, &env_set) {
        let onoff = if on { "on" } else { "off" };
        match step {
            Boot::Tune(name, v) => {
                tune::set_default(name, v);
                crate::info!("menu: from testmenu.txt: {key} = {onoff} ({name} {v})");
            }
            Boot::Notice(v) => {
                crate::perfhud::set_shader_notice(v);
                crate::info!("menu: from testmenu.txt: {key} = {onoff} (notice mode {v})");
            }
            Boot::PreloadOff => {
                PRELOAD_BOOT_OFF.store(true, Relaxed);
                PRELOAD_NOW_OFF.store(true, Relaxed);
                crate::info!("menu: from testmenu.txt: {key} = {onoff}");
            }
            Boot::ForwardLater => {
                FWD_PENDING.store(true, Relaxed);
                crate::info!("menu: from testmenu.txt: {key} = {onoff} (applied at flip {FORWARD_FROM})");
                let _ = crate::thread::spawn_host("testmenu-wait", 1 << 18, Box::new(forward_later));
            }
            Boot::EnvWins(env) => crate::info!("menu: from testmenu.txt: {key} = {onoff}: env {env} set, row left to it"),
        }
    }
    // (A saved Off for the preload: the session's state is Off from the start.)
    MENU.lock().saved = saved;
}

/// Sets the 16-byte wait fix once the flip counter passes `FORWARD_FROM`, unless the player
/// changed that row meanwhile.
fn forward_later() {
    crate::log::set_thread_name("testmenu-wait");
    loop {
        std::thread::sleep(Duration::from_millis(250));
        if !FWD_PENDING.load(Relaxed) || crate::gpu::shutting_down() {
            return;
        }
        if flip() > FORWARD_FROM {
            if FWD_PENDING.swap(false, Relaxed) {
                set_tune("forward_compute", 1);
            }
            return;
        }
    }
}

fn record_choice(key: &str, on: bool) {
    let content = {
        let mut g = MENU.lock();
        match g.saved.iter_mut().find(|(k, _)| k == key) {
            Some(e) => e.1 = on,
            None => g.saved.push((key.to_string(), on)),
        }
        format_file(&g.saved)
    };
    let Some(file) = FILE.get() else { return };
    let tmp = file.with_extension("txt.tmp");
    match std::fs::write(&tmp, content).and_then(|_| std::fs::rename(&tmp, file)) {
        Ok(()) => crate::info!("menu: wrote testmenu.txt"),
        Err(e) => crate::warn!("menu: testmenu.txt not written: {e}"),
    }
}

// ---------------------------------------------------------------------------------------------
// Input

const VK_HOME: u8 = 0x24;
const VK_NUMPAD7: u8 = 0x67;
const VK_INSERT: u8 = 0x2D;

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Act {
    None,
    Open,
    Close,
    /// Change row `.0` (`.1`: by Left/Right, which an action row ignores).
    Change(usize, bool),
    /// Choice `.1` of row `.0`'s dropdown.
    Pick(usize, usize),
}

/// What a row allows (Left/Right, Enter, A): the keys and the pad read it before the lock.
#[derive(Debug, PartialEq, Eq, Clone, Copy, Default)]
struct RowKind {
    /// A combo: Enter opens its dropdown.
    combo: bool,
    /// A button: Left/Right do nothing.
    action: bool,
    /// Not in this build: ignores every choice.
    disabled: bool,
    /// The choice now in effect (0 is On).
    current: usize,
}

fn row_kinds() -> Vec<RowKind> {
    ROWS.iter()
        .map(|r| {
            let v = (r.read)();
            RowKind { combo: r.choices.is_some(), action: r.kind == Kind::Action, disabled: v.text == NOT_BUILT, current: if v.on { 0 } else { 1 } }
        })
        .collect()
}

/// The selection moves one step (`dir` -1 up, 1 down); in a dropdown the highlighted choice.
fn step(sel: &mut usize, popup: &mut Option<(usize, usize)>, n: usize, dir: i32) {
    match popup {
        Some((_, c)) => *c = 1 - *c,
        None => *sel = (*sel as i32 + dir).rem_euclid(n as i32) as usize,
    }
}

/// Enter, Space or A on the selected row (the Close button is the row after the last).
fn activate(sel: usize, popup: &mut Option<(usize, usize)>, kinds: &[RowKind]) -> Act {
    if let Some((r, c)) = popup.take() {
        return Act::Pick(r, c);
    }
    match kinds.get(sel) {
        None => Act::Close,
        Some(k) if k.disabled => Act::None,
        Some(k) if k.combo => {
            *popup = Some((sel, k.current));
            Act::None
        }
        Some(_) => Act::Change(sel, false),
    }
}

/// Left or Right on the selected row (not in a dropdown, not on a button or a missing row).
fn arrow(sel: usize, popup: &Option<(usize, usize)>, kinds: &[RowKind]) -> Act {
    match kinds.get(sel) {
        Some(k) if popup.is_none() && !k.disabled && !k.action => Act::Change(sel, true),
        _ => Act::None,
    }
}

/// A key while the menu is `open` or not (pure): whether the menu takes it, and what it does.
/// `kinds` are the rows; the Close button is the row after them.
fn key_core(open: bool, sel: &mut usize, popup: &mut Option<(usize, usize)>, kinds: &[RowKind], vk: u8, repeat: bool) -> (bool, Act) {
    if !open {
        return if vk == VK_HOME && !repeat { (true, Act::Open) } else { (false, Act::None) };
    }
    let n = kinds.len() + 1;
    match vk {
        // (F1, F10 and F11 keep their port actions.)
        0x70 | 0x79 | 0x7A => (false, Act::None),
        VK_HOME if !repeat => (true, Act::Close),
        // (Esc closes an open dropdown first.)
        0x1B if !repeat => (true, if popup.take().is_some() { Act::None } else { Act::Close }),
        0x26 | 0x57 => {
            step(sel, popup, n, -1);
            (true, Act::None)
        }
        0x28 | 0x53 => {
            step(sel, popup, n, 1);
            (true, Act::None)
        }
        0x25 | 0x27 if !repeat => (true, arrow(*sel, popup, kinds)),
        0x0D | 0x20 if !repeat => (true, activate(*sel, popup, kinds)),
        _ => (true, Act::None),
    }
}

/// A key pressed in the game's window (WM_KEYDOWN; true: the menu's, not the game's).
pub fn key_down(vk: u8, repeat: bool) -> bool {
    let vk = if vk == VK_NUMPAD7 || vk == VK_INSERT { VK_HOME } else { vk };
    if !OPEN.load(Relaxed) {
        // (Closed: only Home counts, and not while a text box or the save list is up. Number pad 7
        // with Num Lock on counts as Home too; the other keys of the Home cluster and the number
        // pad are logged once each, so a keyboard whose Home sends another code can be found.)
        if vk != VK_HOME && !repeat && matches!(vk, 0x21..=0x2E | 0x60..=0x6F | 0x90) {
            static SEEN: AtomicU64 = AtomicU64::new(0);
            let bit = 1u64 << match vk { 0x21..=0x2E => vk - 0x21, 0x60..=0x6F => vk - 0x60 + 14, _ => 30 };
            if SEEN.fetch_or(bit, Relaxed) & bit == 0 {
                crate::info!("menu: key 0x{vk:02x} pressed (Home is 0x24; not the menu's)");
            }
        }
        if vk != VK_HOME || repeat || !ENABLED.load(Relaxed) || crate::hle::libs::ime_dialog::active() || crate::hle::libs::savedata::list_active() {
            return false;
        }
        do_open();
        return true;
    }
    // (A text box in front of the menu, the name entry, has its own keys.)
    if crate::hle::libs::ime_dialog::active() {
        return false;
    }
    let kinds = row_kinds();
    let (taken, act) = {
        let mut g = MENU.lock();
        let s = &mut *g;
        let before = (s.sel, s.popup);
        let (t, a) = key_core(true, &mut s.sel, &mut s.popup, &kinds, vk, repeat);
        if t && (a != Act::None || before != (s.sel, s.popup)) && a != Act::Close {
            // (A key shows the nav outline again; the tooltip waits for it to rest.)
            s.nav_visible = true;
            s.nav_at = Some(Instant::now());
        }
        (t, a)
    };
    run(act);
    taken
}

fn run(act: Act) {
    match act {
        Act::None => {}
        Act::Open => do_open(),
        Act::Close => do_close(),
        Act::Change(i, by_arrow) => change(i, by_arrow),
        Act::Pick(i, c) => pick(i, c),
    }
}

fn drain_mouse() {
    use crate::gpu::vk::window::{MOUSE_DX, MOUSE_DY, MOUSE_WHEEL};
    MOUSE_DX.store(0, Relaxed);
    MOUSE_DY.store(0, Relaxed);
    MOUSE_WHEEL.store(0, Relaxed);
}

fn do_open() {
    {
        let mut g = MENU.lock();
        g.repeat = None;
        g.status.clear();
        g.hover = Hit::None;
        g.held = Hit::None;
        g.drag = None;
        g.popup = None;
        g.nav_visible = false;
    }
    // (A held key stops, as when the window loses focus; the mouse's motion so far is not the
    // camera's.)
    for k in crate::gpu::vk::window::KEYS.iter() {
        k.store(false, Relaxed);
    }
    drain_mouse();
    FIRST_POLL.store(true, Relaxed);
    OPEN.store(true, Relaxed);
    // (The window frees the cursor for the menu.)
    crate::gpu::vk::window::pointer_mode_changed();
    crate::info!("menu: opened at flip {}", flip());
}

fn do_close() {
    if OPEN.swap(false, Relaxed) {
        {
            let mut g = MENU.lock();
            g.repeat = None;
            g.hover = Hit::None;
            g.held = Hit::None;
            g.drag = None;
            g.popup = None;
        }
        drain_mouse();
        // (The window takes the cursor back for the camera.)
        crate::gpu::vk::window::pointer_mode_changed();
        crate::info!("menu: closed at flip {}", flip());
    }
}

fn change(i: usize, by_arrow: bool) {
    let Some(row) = ROWS.get(i) else { return };
    match row.kind {
        Kind::Toggle => {
            let on = !(row.read)().on;
            apply_choice(row, on);
        }
        Kind::Action if !by_arrow => activate_copy(),
        Kind::Action => {}
    }
}

/// Applies a choice of a toggle row: live, saved, and noted in the status line.
fn apply_choice(row: &Row, on: bool) {
    (row.write)(on);
    record_choice(row.key, on);
    let text = (row.read)().text;
    MENU.lock().status = format!("{}: {text}", row.label);
}

/// Choice `c` of a combo row's dropdown (0 is On).
fn pick(i: usize, c: usize) {
    if let Some(row) = ROWS.get(i).filter(|r| r.kind == Kind::Toggle && r.choices.is_some() && c < 2) {
        apply_choice(row, c == 0);
    }
}

/// The pad's buttons (bit i: `input::PAD_BUTTONS[i]`).
const PAD_A: u32 = 1 << 0;
const PAD_B: u32 = 1 << 1;
const PAD_UP: u32 = 1 << 12;
const PAD_DOWN: u32 = 1 << 13;
const PAD_LEFT: u32 = 1 << 14;
const PAD_RIGHT: u32 = 1 << 15;
/// L3 + R3 (both sticks clicked, as BBFSS): opens the menu.
const PAD_COMBO: u32 = (1 << 8) | (1 << 9);
const REPEAT_FIRST: Duration = Duration::from_millis(400);
const REPEAT_NEXT: Duration = Duration::from_millis(90);

/// One pad poll with the menu open (pure apart from `now`): the selection moves, an action comes
/// back. `held` and `was` are this and the last poll's buttons (the stick folded in).
fn pad_core(sel: &mut usize, popup: &mut Option<(usize, usize)>, kinds: &[RowKind], held: u32, was: u32, repeat: &mut Option<(i32, Instant)>, now: Instant) -> (Act, u32) {
    let n = kinds.len() + 1;
    let pressed = held & !was;
    if pressed & PAD_B != 0 {
        // (B closes an open dropdown first.)
        return (if popup.take().is_some() { Act::None } else { Act::Close }, PAD_B);
    }
    if pressed & PAD_A != 0 {
        let act = activate(*sel, popup, kinds);
        // (A that closes the menu is kept from the game until released.)
        return (act, if act == Act::Close { PAD_A } else { 0 });
    }
    if pressed & (PAD_LEFT | PAD_RIGHT) != 0 {
        return (arrow(*sel, popup, kinds), 0);
    }
    let dir = if held & PAD_UP != 0 {
        -1
    } else if held & PAD_DOWN != 0 {
        1
    } else {
        0
    };
    if dir == 0 {
        *repeat = None;
    } else if pressed & (PAD_UP | PAD_DOWN) != 0 || repeat.is_none_or(|(d, _)| d != dir) {
        step(sel, popup, n, dir);
        *repeat = Some((dir, now + REPEAT_FIRST));
    } else if repeat.is_some_and(|(_, next)| now >= next) {
        step(sel, popup, n, dir);
        *repeat = Some((dir, now + REPEAT_NEXT));
    }
    (Act::None, 0)
}

/// The pad's buttons held (bit i: `input::PAD_BUTTONS[i]`) and its left stick (XInput's range, y
/// up), every poll of the title's pad thread: true while the menu is open (the game gets no
/// input). `other`: a text box or the save list took the pad first.
pub fn pad_input(phys: u32, lx: i16, ly: i16, other: bool) -> bool {
    static LAST: AtomicU32 = AtomicU32::new(0);
    if !OPEN.load(Relaxed) {
        // (Closed: L3 + R3 pressed together opens it; an Xbox pad's middle button is not
        // readable by games. Both are kept from the game until released.)
        static COMBO: AtomicBool = AtomicBool::new(false);
        let both = phys & PAD_COMBO == PAD_COMBO;
        if both == COMBO.load(Relaxed) {
            return false;
        }
        COMBO.store(both, Relaxed);
        if !both || other || !ENABLED.load(Relaxed) {
            return false;
        }
        crate::input::swallow_pad(PAD_COMBO);
        do_open();
        LAST.store(phys, Relaxed);
        return true;
    }
    const HALF: i16 = 16384;
    let mut held = phys;
    if ly > HALF {
        held |= PAD_UP;
    }
    if ly < -HALF {
        held |= PAD_DOWN;
    }
    if lx < -HALF {
        held |= PAD_LEFT;
    }
    if lx > HALF {
        held |= PAD_RIGHT;
    }
    // (Every poll, so that a button held when the menu opens, or the box in front of it closes,
    // is no press.)
    let was = LAST.swap(held, Relaxed);
    if FIRST_POLL.swap(false, Relaxed) {
        return true;
    }
    if other {
        return false;
    }
    crate::input::note_device(crate::input::DEVICE_PAD);
    let kinds = row_kinds();
    let (act, swallow) = {
        let mut g = MENU.lock();
        let s = &mut *g;
        let before = (s.sel, s.popup);
        let (a, sw) = pad_core(&mut s.sel, &mut s.popup, &kinds, held, was, &mut s.repeat, Instant::now());
        if (held & !was) != 0 && a != Act::Close {
            // (A press shows the nav outline again; the tooltip waits for it to rest.)
            if !s.nav_visible || before != (s.sel, s.popup) {
                s.nav_at = Some(Instant::now());
            }
            s.nav_visible = true;
        } else if before != (s.sel, s.popup) {
            s.nav_visible = true;
            s.nav_at = Some(Instant::now());
        }
        (a, sw)
    };
    if swallow != 0 {
        crate::input::swallow_pad(swallow);
    }
    run(act);
    true
}

// ---------------------------------------------------------------------------------------------
// The mouse (the window thread; each returns at once unless the menu is open)

/// Where the presenter put the window: its top left in client pixels, the scale, the picture
/// (x, y, w, h) and the layout drawn (the hit test reads it; one frame old at most).
#[derive(Clone)]
struct Placed {
    origin: (f32, f32),
    s: f32,
    pic: (f32, f32, f32, f32),
    layout: Arc<menubox::Layout>,
}

static PLACED: Mutex<Option<Placed>> = Mutex::new(None);

/// The presenter, on each frame the window is drawn.
pub fn set_placed(origin: (f32, f32), s: f32, pic: (u32, u32, u32, u32), layout: Arc<menubox::Layout>) {
    *PLACED.lock() = Some(Placed { origin, s, pic: (pic.0 as f32, pic.1 as f32, pic.2 as f32, pic.3 as f32), layout });
}

/// The window's position in design units from the picture's top left (before the presenter keeps
/// it on the picture).
pub fn pos() -> (f32, f32) {
    MENU.lock().pos
}

fn placed() -> Option<Placed> {
    PLACED.lock().clone()
}

fn hit_at(pl: &Placed, x: i32, y: i32) -> Hit {
    menubox::hit(&pl.layout, (x as f32 - pl.origin.0) / pl.s, (y as f32 - pl.origin.1) / pl.s)
}

/// The pointer moved to client pixel (`x`, `y`).
pub fn mouse_move(x: i32, y: i32) {
    if !OPEN.load(Relaxed) {
        return;
    }
    let Some(pl) = placed() else { return };
    let naming = crate::hle::libs::ime_dialog::active();
    let (fx, fy) = (x as f32, y as f32);
    let mut g = MENU.lock();
    if g.mouse != (fx, fy) {
        g.mouse = (fx, fy);
        g.mouse_at = Some(Instant::now());
    }
    if let Some(grab) = g.drag {
        // (The window follows: only its blit moves.)
        let at = ((fx - pl.pic.0) / pl.s, (fy - pl.pic.1) / pl.s);
        g.pos = menubox::clamp_pos((at.0 - grab.0, at.1 - grab.1), pl.layout.w, (pl.pic.2 / pl.s, pl.pic.3 / pl.s));
        return;
    }
    if naming {
        return;
    }
    let h = hit_at(&pl, x, y);
    g.nav_visible = false;
    if let (Hit::Entry(c), Some(p)) = (h, g.popup.as_mut()) {
        p.1 = c;
    }
    g.hover = h;
}

/// The left button went down at client pixel (`x`, `y`); true: a title-bar drag began (the window
/// captures the mouse).
pub fn mouse_down(x: i32, y: i32) -> bool {
    if !OPEN.load(Relaxed) || crate::hle::libs::ime_dialog::active() {
        return false;
    }
    let Some(pl) = placed() else { return false };
    let h = hit_at(&pl, x, y);
    let mut g = MENU.lock();
    g.held = h;
    g.hover = h;
    g.nav_visible = false;
    if h == Hit::TitleBar {
        g.drag = Some(((x as f32 - pl.origin.0) / pl.s, (y as f32 - pl.origin.1) / pl.s));
        return true;
    }
    false
}

/// The left button went up at client pixel (`x`, `y`): what it was pressed on acts if it is
/// released on it.
pub fn mouse_up(x: i32, y: i32) {
    if !OPEN.load(Relaxed) {
        return;
    }
    let (held, popup) = {
        let mut g = MENU.lock();
        g.drag = None;
        (std::mem::replace(&mut g.held, Hit::None), g.popup)
    };
    let Some(pl) = placed() else { return };
    if crate::hle::libs::ime_dialog::active() {
        return;
    }
    let h = hit_at(&pl, x, y);
    if let Some((row, _)) = popup {
        // (A dropdown is open: releasing on the entry pressed on picks it; anything else closes
        // the dropdown and is used up.)
        MENU.lock().popup = None;
        if let (Hit::Entry(a), Hit::Entry(b)) = (held, h) {
            if a == b {
                pick(row, a);
            }
        }
        return;
    }
    if held != h {
        return;
    }
    match h {
        Hit::Item(i) => click_item(i),
        Hit::CloseX | Hit::CloseButton => do_close(),
        _ => {}
    }
}

/// A click on row `i`'s widget: a checkbox flips, a combo opens its dropdown, the button acts.
fn click_item(i: usize) {
    let Some(row) = ROWS.get(i) else { return };
    let v = (row.read)();
    {
        // (The nav focus follows a click, as in ImGui.)
        let mut g = MENU.lock();
        g.sel = i;
        g.nav_visible = false;
    }
    if v.text == NOT_BUILT {
        return;
    }
    if row.choices.is_some() {
        MENU.lock().popup = Some((i, if v.on { 0 } else { 1 }));
    } else {
        change(i, false);
    }
}

/// The pointer left the window, or the mouse was taken from it.
pub fn mouse_leave() {
    if !OPEN.load(Relaxed) {
        return;
    }
    let mut g = MENU.lock();
    g.hover = Hit::None;
    g.held = Hit::None;
    g.drag = None;
}

// ---------------------------------------------------------------------------------------------
// Drawing

fn hint() -> String {
    let pad = if crate::pcsettings::prompts::shown_set() == 1 { "Up/Down Choose    Left/Right or Cross Change    Circle Close    Opens: L3 + R3" } else { "Up/Down Choose    Left/Right or (A) Change    (B) Close    Opens: L3 + R3" };
    format!("{pad}\nUp/Down Choose    Left/Right or Enter Change    Home, Insert or Esc Close")
}

const NEXT_NOTE: &str = "Applies at next start";
const NOT_BUILT: &str = "Not in this build";

/// A row's words as the window shows them (pure): (a combo's preview, the grey note, waits for the
/// next start, not in this build). A plain "On" or "Off" has no note; "(next start)" and "Not in
/// this build" have their own; any other text is the note with its On or Off word left off.
fn describe(text: &str, combo: bool) -> (String, String, bool, bool) {
    if text == NOT_BUILT {
        return ("-".into(), NOT_BUILT.into(), false, true);
    }
    let (body, next) = match text.strip_suffix(" (next start)") {
        Some(b) => (b, true),
        None => (text, false),
    };
    if combo {
        return (body.to_string(), if next { NEXT_NOTE.into() } else { String::new() }, next, false);
    }
    let note = if next {
        NEXT_NOTE
    } else if body == "On" || body == "Off" {
        ""
    } else {
        body.strip_prefix("On ").or_else(|| body.strip_prefix("Off ")).unwrap_or(body)
    };
    (String::new(), note.to_string(), next, false)
}

/// The window's content now (the rows read live) with the given interaction state.
fn make_view(sel: usize, status: String, hover: Hit, held: Hit, popup: Option<(usize, usize)>, nav_visible: bool) -> menubox::View {
    let mut restart_note = false;
    let rows = ROWS
        .iter()
        .map(|r| {
            let v = (r.read)();
            let (preview, mut note, next, disabled) = describe(&v.text, r.choices.is_some());
            restart_note |= next;
            let widget = match (r.kind, r.choices) {
                (Kind::Action, _) => {
                    if ARMED.load(Relaxed) {
                        note = "Waiting for the game to save".into();
                        menubox::Widget::Button { label: "Cancel test save copy".into() }
                    } else {
                        menubox::Widget::Button { label: "Copy save for testing...".into() }
                    }
                }
                (_, Some(choices)) => menubox::Widget::Combo { preview, choices, current: if v.text.starts_with("Custom") || disabled { None } else if v.on { Some(0) } else { Some(1) } },
                (_, None) => menubox::Widget::Check { on: v.on },
            };
            menubox::RowView { section: r.section, label: r.label, widget, note, hint: r.hint, disabled }
        })
        .collect();
    menubox::View {
        title: "Test settings  (Home / Insert / L3+R3)".into(),
        status: if status.is_empty() { "The game is not paused".into() } else { status },
        tabs: vec!["Test settings"],
        rows,
        restart_note,
        footer_hint: hint(),
        hover,
        held,
        nav: nav_visible.then_some(sel),
        popup,
    }
}

fn hash_of(v: &impl std::hash::Hash) -> u64 {
    use std::hash::Hasher;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    v.hash(&mut h);
    h.finish()
}

/// What the menu's window shows now and a generation that changes with it (None: closed; one
/// atomic load). The window's position is not in it: a drag only moves the blit.
pub fn view() -> Option<(u64, menubox::View)> {
    if !OPEN.load(Relaxed) {
        return None;
    }
    if NAMING.load(Relaxed) {
        poll_naming();
    }
    // (The name box in front of the menu, if it is up, is drawn after it: `present`.)
    let (sel, status, hover, held, popup, nav) = {
        let g = MENU.lock();
        (g.sel, g.status.clone(), g.hover, g.held, g.popup, g.nav_visible)
    };
    // (Only the parts that are drawn differently under the pointer count: moving over a label, a
    // "(?)" or the panel must not redraw the whole window.)
    let drawn = |h: Hit| match h {
        Hit::Item(_) | Hit::CloseX | Hit::CloseButton => h,
        _ => Hit::None,
    };
    let (hover, held) = (drawn(hover), drawn(held));
    let v = make_view(sel, status, hover, held, popup, nav);
    Some((hash_of(&v), v))
}

/// How long the pointer rests on a setting before its tooltip shows, and the keys' wait.
const TIP_MOUSE: Duration = Duration::from_millis(300);
const TIP_NAV: Duration = Duration::from_millis(400);

/// The tooltip to draw: a generation, the tip, and its top left in client pixels. A setting's
/// hint shows when the pointer rests on it (or its "(?)"), or the nav outline rests on it; never
/// over a dropdown or a drag.
pub fn float() -> Option<(u64, menubox::Float, (f32, f32))> {
    if !OPEN.load(Relaxed) {
        return None;
    }
    let pl = placed()?;
    let g = MENU.lock();
    if g.popup.is_some() || g.drag.is_some() {
        return None;
    }
    let now = Instant::now();
    let row_of = |h: Hit| match h {
        Hit::Item(i) | Hit::Help(i) | Hit::Label(i) if i < ROWS.len() => Some(i),
        _ => None,
    };
    let (i, anchor) = if let Some(i) = row_of(g.hover).filter(|_| g.mouse_at.is_some_and(|t| now.duration_since(t) >= TIP_MOUSE)) {
        (i, (g.mouse.0 + 16.0 * pl.s, g.mouse.1 + 10.0 * pl.s))
    } else if g.nav_visible && g.sel < ROWS.len() && g.nav_at.is_some_and(|t| now.duration_since(t) >= TIP_NAV) {
        let it = pl.layout.rows.get(g.sel)?.item;
        (g.sel, (pl.origin.0 + it.x * pl.s, pl.origin.1 + (it.bottom() + 4.0) * pl.s))
    } else {
        return None;
    };
    let f = menubox::Float { text: ROWS[i].hint.to_string() };
    Some((hash_of(&f), f, anchor))
}

// The notice while a test-save copy waits and just after (a box at the top of the picture).
static NOTE_ON: AtomicBool = AtomicBool::new(false);
static NOTE_FRAME: AtomicU32 = AtomicU32::new(0);
static NOTE_PICTURE: Mutex<Option<Arc<crate::perfhud::Picture>>> = Mutex::new(None);
/// The save worker that owns the notice (the latest started).
static NOTE_OWNER: AtomicU64 = AtomicU64::new(0);

/// The notice to put over a frame `frame_h` lines high (HDR10 or not); None when no copy is
/// waiting (one atomic load) or it is not drawn for this frame yet.
pub fn notice_picture(frame_h: u32, hdr: bool) -> Option<Arc<crate::perfhud::Picture>> {
    if !NOTE_ON.load(Relaxed) {
        return None;
    }
    let key = frame_h.min(0x7fff_ffff) | (hdr as u32) << 31;
    NOTE_FRAME.store(key, Relaxed);
    NOTE_PICTURE.lock().clone().filter(|p| p.frame == key)
}

/// Draws the notice's picture for the frame the presenter asked about, when `text` or that frame
/// changed since `last`.
fn draw_notice(text: &str, last: &mut Option<(String, u32)>, generation: &mut u64) {
    let frame = NOTE_FRAME.load(Relaxed);
    if frame == 0 || last.as_ref().is_some_and(|(t, f)| t == text && *f == frame) {
        return;
    }
    let (h, hdr) = (frame & 0x7fff_ffff, frame >> 31 != 0);
    let lines: Vec<crate::perfhud::Line> = vec![vec![(text.to_string(), false)]];
    let (mut px, w, ph) = crate::perfhud::render(&lines, h);
    if hdr {
        crate::textbox::to_pq(&mut px, 203.0);
    }
    // (One count across copies: the presenter keys its upload on it, so a later copy's first
    // picture must not repeat an earlier one's.)
    static NOTE_GEN: AtomicU64 = AtomicU64::new(0);
    *generation = NOTE_GEN.fetch_add(1, Relaxed) + 1;
    *NOTE_PICTURE.lock() = Some(Arc::new(crate::perfhud::Picture { generation: *generation, frame, w, h: ph, px }));
    *last = Some((text.to_string(), frame));
}

// ---------------------------------------------------------------------------------------------
// Copy save for testing

/// Local time as `test-YYYY-MM-DD-HHMMSS`.
fn stamp_name(y: u16, mo: u16, d: u16, h: u16, mi: u16, s: u16) -> String {
    format!("test-{y:04}-{mo:02}-{d:02}-{h:02}{mi:02}{s:02}")
}

fn default_name() -> String {
    use windows_sys::Win32::Foundation::SYSTEMTIME;
    use windows_sys::Win32::System::SystemInformation::GetLocalTime;
    let mut t: SYSTEMTIME = unsafe { std::mem::zeroed() };
    unsafe { GetLocalTime(&mut t) };
    stamp_name(t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond)
}

const NAME_MAX: usize = 48;

/// A folder name from what the player typed: no characters Windows refuses, no leading or
/// trailing dots or spaces, at most `NAME_MAX` characters, no device names; empty becomes
/// `default`.
fn sanitize(raw: &str, default: &str) -> String {
    let mapped: String = raw.chars().filter(|c| !c.is_control()).map(|c| if "<>:\"/\\|?*%".contains(c) { '_' } else { c }).collect();
    let t = mapped.trim().trim_start_matches('.');
    let capped: String = t.chars().take(NAME_MAX).collect();
    let mut name = capped.trim_end_matches(['.', ' ']).to_string();
    let stem = name.split('.').next().unwrap_or("").trim_end().to_ascii_uppercase();
    let reserved = matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || ((stem.starts_with("COM") || stem.starts_with("LPT")) && stem.len() == 4 && stem.as_bytes()[3].is_ascii_digit() && stem.as_bytes()[3] != b'0');
    if reserved {
        name.push('_');
    }
    if name.is_empty() { default.to_string() } else { name }
}

/// `name`, or `name-2`, `name-3`... the first that `exists` does not take.
fn unique(name: &str, exists: &dyn Fn(&str) -> bool) -> String {
    if !exists(name) {
        return name.to_string();
    }
    (2..).map(|n| format!("{name}-{n}")).find(|c| !exists(c)).unwrap()
}

/// Where test saves go: `DS_TEST_SAVES_DIR` (a line in the player's diagnostics.txt), else
/// `<user>/test-saves`.
fn test_saves_dir() -> PathBuf {
    match std::env::var_os("DS_TEST_SAVES_DIR").filter(|v| !v.is_empty()) {
        Some(d) => PathBuf::from(d),
        None => USER_DIR.get().cloned().unwrap_or_default().join("test-saves"),
    }
}

fn set_status(s: impl Into<String>) {
    MENU.lock().status = s.into();
}

/// The row's Enter: cancels a waiting copy, else opens the name box.
fn activate_copy() {
    if ARMED.load(Relaxed) {
        crate::hle::libs::savedata::disarm_commit_tap();
        set_status("Test save copy cancelled");
        return;
    }
    if NAMING.load(Relaxed) || !crate::hle::libs::ime_dialog::open_host("Name this test save", &default_name(), NAME_MAX as u32) {
        set_status("Text box busy");
        return;
    }
    NAMING.store(true, Relaxed);
    set_status("Name the test save (Enter accepts, Esc cancels)");
}

/// The name box finished (or went away): the copy is armed, or nothing happens.
fn poll_naming() {
    match crate::hle::libs::ime_dialog::host_result() {
        None => {
            if !crate::hle::libs::ime_dialog::host_busy() {
                NAMING.store(false, Relaxed);
                set_status("Name entry closed");
            }
        }
        Some(None) => {
            NAMING.store(false, Relaxed);
            set_status("Name entry cancelled");
        }
        Some(Some(text)) => {
            NAMING.store(false, Relaxed);
            start_copy(&text);
        }
    }
}

fn start_copy(raw: &str) {
    let mut name = sanitize(raw, &default_name());
    if Path::new(&name).components().count() != 1 {
        name = default_name();
    }
    let base = test_saves_dir();
    // (Never inside the game's own saves: `DS_TEST_SAVES_DIR` could name a folder there.)
    if let Some(root) = crate::hle::libs::savedata::saves_root() {
        let low = |p: &Path| p.components().map(|c| c.as_os_str().to_string_lossy().to_lowercase()).collect::<Vec<_>>();
        if low(&base).starts_with(&low(root)) {
            crate::warn!("menu: test save: {} is inside the game's saves; not copied", base.display());
            set_status("Test save: the test-saves folder is inside the game's saves");
            return;
        }
    }
    let name = unique(&name, &|n| base.join(n).exists() || base.join(format!("{n}.partial")).exists());
    let (tx, rx) = std::sync::mpsc::channel();
    crate::hle::libs::savedata::arm_commit_tap(tx);
    ARMED.store(true, Relaxed);
    set_status("Waiting for the game to save...");
    crate::info!("menu: test save '{name}' armed at flip {}", flip());
    let dest = base.join(&name);
    let n2 = name.clone();
    if let Err(e) = crate::thread::spawn_host("testmenu-save", 1 << 20, Box::new(move || save_worker(n2, dest, rx))) {
        crate::warn!("menu: test save '{name}': no thread: {e}");
        crate::hle::libs::savedata::disarm_commit_tap();
        ARMED.store(false, Relaxed);
        set_status("Test save: no thread");
        return;
    }
    // (The menu closes so the player can move; the notice says what is waited for.)
    do_close();
}

/// Waits for the commit's snapshot (or the timeout's), writes the copy, and shows the notice.
fn save_worker(name: String, dest: PathBuf, rx: std::sync::mpsc::Receiver<crate::hle::libs::savedata::Snapshot>) {
    use std::sync::mpsc::RecvTimeoutError;
    crate::log::set_thread_name("testmenu-save");
    let (mut last, mut generation) = (None, 0u64);
    let waiting = format!("Test save '{name}': waiting for the game to save (move, or open the game's menu)");
    // (A later copy's worker takes the notice over: this one then leaves it alone.)
    let me = NOTE_OWNER.fetch_add(1, Relaxed) + 1;
    NOTE_ON.store(true, Relaxed);
    let started = Instant::now();
    let (snap, how): (Option<crate::hle::libs::savedata::Snapshot>, String) = loop {
        match rx.recv_timeout(Duration::from_millis(250)) {
            Ok(s) => {
                let how = format!("after the commit of {}", s.trigger);
                break (Some(s), how);
            }
            Err(RecvTimeoutError::Disconnected) => break (None, "cancelled".into()),
            Err(RecvTimeoutError::Timeout) => {
                if started.elapsed() >= SAVE_WAIT {
                    crate::hle::libs::savedata::disarm_commit_tap();
                    // (A commit that came just before the disarm still counts.)
                    match rx.try_recv() {
                        Ok(s) => {
                            let how = format!("after the commit of {}", s.trigger);
                            break (Some(s), how);
                        }
                        Err(_) => break (crate::hle::libs::savedata::snapshot_committed(), "after the 60 s timeout".into()),
                    }
                }
                draw_notice(&waiting, &mut last, &mut generation);
            }
        }
    };
    ARMED.store(false, Relaxed);
    let timed_out = how.contains("timeout");
    let message = match snap {
        None if how == "cancelled" => {
            crate::info!("menu: test save '{name}' cancelled at flip {}", flip());
            "Test save cancelled".to_string()
        }
        None => {
            crate::warn!("menu: test save '{name}': no saved game found to copy");
            format!("Test save '{name}': no saved game found")
        }
        Some(s) if s.files.is_empty() => {
            crate::warn!("menu: test save '{name}': no files to copy");
            format!("Test save '{name}': no saved game found")
        }
        Some(s) => match write_copy(&dest, &name, &s, &how) {
            Ok((n, bytes)) => {
                crate::info!("menu: test save '{name}' copied ({n} files, {bytes} bytes, at flip {}, {how})", flip());
                if timed_out {
                    format!("No save in 60 s: copied the last committed save ({}) as '{name}'", crate::hle::libs::savedata::local_time(s.newest))
                } else {
                    format!("Test save copied: {name}")
                }
            }
            Err(e) => {
                crate::warn!("menu: test save '{name}' not copied: {e}");
                format!("Test save '{name}' failed: {e}")
            }
        },
    };
    set_status(message.clone());
    let until = Instant::now() + Duration::from_secs(4);
    while Instant::now() < until && NOTE_OWNER.load(Relaxed) == me {
        draw_notice(&message, &mut last, &mut generation);
        std::thread::sleep(Duration::from_millis(250));
    }
    let mut pic = NOTE_PICTURE.lock();
    if NOTE_OWNER.load(Relaxed) == me {
        NOTE_ON.store(false, Relaxed);
        *pic = None;
    }
}

/// Writes `<dest>.partial/<user>/<title>/...` and `info.txt`, then renames it to `dest`: a half
/// copy is never a test save. Returns the files written and their bytes.
fn write_copy(dest: &Path, name: &str, snap: &crate::hle::libs::savedata::Snapshot, how: &str) -> std::io::Result<(usize, u64)> {
    let mut part = dest.as_os_str().to_owned();
    part.push(".partial");
    let part = PathBuf::from(part);
    let _ = std::fs::remove_dir_all(&part);
    std::fs::create_dir_all(&part)?;
    let mut bytes = 0u64;
    let result = (|| {
        for (rel, data) in &snap.files {
            // (Only plain relative names: a path that would leave the copy's folder is refused.)
            if !rel.components().all(|c| matches!(c, std::path::Component::Normal(_))) {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("unexpected save path {}", rel.display())));
            }
            let to = part.join(rel);
            if let Some(p) = to.parent() {
                std::fs::create_dir_all(p)?;
            }
            std::fs::write(&to, data)?;
            bytes += data.len() as u64;
        }
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
        let info = format!(
            "Test save '{name}'\nTaken: {}\nFlip: {}\nTrigger: {how}\nNewest file written: {}\n\nTo use it: with the game closed, copy the title's folder in here\n(the one under each user folder) over the same folder in the game's saves.\n",
            crate::hle::libs::savedata::local_time(now),
            flip(),
            crate::hle::libs::savedata::local_time(snap.newest),
        );
        std::fs::write(part.join("info.txt"), info)?;
        std::fs::rename(&part, dest)
    })();
    match result {
        Ok(()) => Ok((snap.files.len(), bytes)),
        Err(e) => {
            let _ = std::fs::remove_dir_all(&part);
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_sound() {
        let mut keys: Vec<&str> = ROWS.iter().map(|r| r.key).collect();
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), ROWS.len());
        for r in &ROWS {
            assert!(r.label.chars().count() <= LABEL_MAX, "{}", r.label);
            assert!(r.hint.chars().count() <= HINT_MAX, "{}", r.hint);
            assert!((r.read)().text.chars().count() <= NOTE_MAX);
        }
        // (Every toggle has a boot rule or is live-only: the plan knows its key.)
        let on: Vec<(String, bool)> = ROWS.iter().filter(|r| r.kind == Kind::Toggle).flat_map(|r| [(r.key.to_string(), true), (r.key.to_string(), false)]).collect();
        let keys: std::collections::HashSet<String> = boot_plan(&on, &|_| false).into_iter().map(|(k, _, _)| k).collect();
        for r in ROWS.iter().filter(|r| r.kind == Kind::Toggle) {
            assert!(keys.contains(r.key), "{} has no boot rule", r.key);
        }
        assert!(hint().lines().all(|l| l.chars().count() <= 90));
    }

    #[test]
    fn file_round_trip() {
        let known = ["async_compute", "record_defer"];
        let (v, unknown) = parse_file("# c\nasync_compute = off\nrecord_defer=ON\nbogus = on\nasync_compute = on\nrecord_defer = maybe\nnoequals\n", &known);
        assert_eq!(v, vec![("async_compute".to_string(), true), ("record_defer".to_string(), true)]);
        assert_eq!(unknown, vec!["bogus", "record_defer = maybe", "noequals"]);
        let text = format_file(&v);
        assert_eq!(parse_file(&text, &known), (v, Vec::new()));
    }

    #[test]
    fn boot_plan_rules() {
        let none = |_: &str| false;
        let saved = |k: &str, on: bool| vec![(k.to_string(), on)];
        let steps = |s: Vec<(String, bool)>, env: &dyn Fn(&str) -> bool| boot_plan(&s, env).into_iter().map(|(_, _, b)| b).collect::<Vec<_>>();
        // Async Off: both switches 0; On: the defaults stay.
        assert_eq!(steps(saved("async_compute", false), &none), vec![Boot::Tune("async_compute", 0), Boot::Tune("async_compute_at", 0)]);
        assert!(steps(saved("async_compute", true), &none).is_empty());
        // The env var wins, per switch.
        assert_eq!(steps(saved("async_compute", false), &|e| e == "DS_ASYNC_COMPUTE_AT"), vec![Boot::Tune("async_compute", 0), Boot::EnvWins("DS_ASYNC_COMPUTE_AT")]);
        assert_eq!(steps(saved("record_defer", false), &none), vec![Boot::Tune("record_defer", 5)]);
        assert_eq!(steps(saved("record_defer", false), &|e| e == "DS_RECORD_DEFER"), vec![Boot::EnvWins("DS_RECORD_DEFER")]);
        // The 16-byte wait fix: from boot (since 2026-11-29); saved On is 1, Off 0, the env var wins.
        assert_eq!(steps(saved("forward_compute", true), &none), vec![Boot::Tune("forward_compute", 1)]);
        assert_eq!(steps(saved("forward_compute", false), &none), vec![Boot::Tune("forward_compute", 0)]);
        assert_eq!(steps(saved("forward_compute", true), &|e| e == "DS_FORWARD_COMPUTE"), vec![Boot::EnvWins("DS_FORWARD_COMPUTE")]);
        assert_eq!(steps(saved("forward_compute", false), &|e| e == "DS_FORWARD_COMPUTE"), vec![Boot::EnvWins("DS_FORWARD_COMPUTE")]);
        assert_eq!(steps(saved("shader_notice", false), &none), vec![Boot::Notice(0)]);
        assert_eq!(steps(saved("startup_preload", false), &none), vec![Boot::PreloadOff]);
        assert_eq!(steps(saved("startup_preload", false), &|e| e == "DS_STARTUP_PRELOAD"), vec![Boot::EnvWins("DS_STARTUP_PRELOAD")]);
        assert!(steps(saved("startup_preload", true), &none).is_empty());
        assert_eq!(steps(saved("pkrtz_rtz", false), &none), vec![Boot::Tune("pkrtz_rtz", 0)]);
        assert_eq!(steps(saved("pkrtz_rtz", true), &|e| e == "DS_PKRTZ_RTZ"), vec![Boot::EnvWins("DS_PKRTZ_RTZ")]);
        assert_eq!(steps(saved("async_gfx_fallback", false), &none), vec![Boot::Tune("async_gfx_fallback", 0)]);
        assert_eq!(steps(saved("lod_stats", false), &none), vec![Boot::Tune("lod_stats", 3)]);
        assert_eq!(steps(saved("lod_stats", true), &none), vec![Boot::Tune("lod_stats", 1)]);
        assert_eq!(steps(saved("upscale_exposure", false), &none), vec![Boot::Tune("upscale_exposure", 0)]);
        assert_eq!(steps(saved("upscale_exposure", true), &|e| e == "DS_UPSCALE_EXPOSURE"), vec![Boot::EnvWins("DS_UPSCALE_EXPOSURE")]);
        assert_eq!(steps(saved("uncapped_hz", false), &none), vec![Boot::Tune("uncapped_hz", 0)]);
        assert_eq!(steps(saved("uncapped_hz", true), &|e| e == "DS_UNCAPPED_HZ"), vec![Boot::EnvWins("DS_UNCAPPED_HZ")]);
    }

    #[test]
    fn sanitize_names() {
        let d = "test-default";
        assert_eq!(sanitize("a/b:c*?", d), "a_b_c__");
        assert_eq!(sanitize("CON", d), "CON_");
        assert_eq!(sanitize("com1.txt", d), "com1.txt_");
        assert_eq!(sanitize("lpt9", d), "lpt9_");
        assert_eq!(sanitize("COM0", d), "COM0");
        assert_eq!(sanitize(" .x. ", d), "x");
        assert_eq!(sanitize("..", d), d);
        assert_eq!(sanitize("", d), d);
        assert_eq!(sanitize(&"a".repeat(60), d), "a".repeat(48));
        assert_eq!(sanitize("caf\u{e9} 100%", d), "caf\u{e9} 100_");
        assert_eq!(sanitize("a\tb\n", d), "ab");
        let taken = ["x", "x-2"];
        assert_eq!(unique("x", &|n| taken.contains(&n)), "x-3");
        assert_eq!(unique("y", &|n| taken.contains(&n)), "y");
        assert_eq!(stamp_name(2026, 11, 28, 9, 5, 3), "test-2026-11-28-090503");
    }

    fn kinds() -> Vec<RowKind> {
        // (Row 0 a checkbox, 1 a combo, 2 a disabled checkbox, 3 a button.)
        vec![RowKind::default(), RowKind { combo: true, current: 1, ..Default::default() }, RowKind { disabled: true, ..Default::default() }, RowKind { action: true, ..Default::default() }]
    }

    #[test]
    fn key_state_machine() {
        let k = kinds();
        let n = k.len() + 1;
        let (mut sel, mut pop) = (0, None);
        // Closed: only Home (not a repeat) counts.
        assert_eq!(key_core(false, &mut sel, &mut pop, &k, 0x57, false), (false, Act::None));
        assert_eq!(key_core(false, &mut sel, &mut pop, &k, VK_HOME, true), (false, Act::None));
        assert_eq!(key_core(false, &mut sel, &mut pop, &k, VK_HOME, false), (true, Act::Open));
        // Open: Up wraps (the Close button is the last stop), Down moves, repeats of them count.
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, 0x26, false), (true, Act::None));
        assert_eq!(sel, n - 1);
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, 0x28, true), (true, Act::None));
        assert_eq!(sel, 0);
        // Enter changes a checkbox, its repeat does nothing; Left/Right are by arrow.
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, 0x0D, false), (true, Act::Change(0, false)));
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, 0x0D, true), (true, Act::None));
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, 0x27, false), (true, Act::Change(0, true)));
        // A combo: Left/Right flip it, Enter opens its dropdown on the current choice; Up/Down
        // move inside it, Enter picks, Esc closes only the dropdown.
        sel = 1;
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, 0x25, false), (true, Act::Change(1, true)));
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, 0x0D, false), (true, Act::None));
        assert_eq!(pop, Some((1, 1)));
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, 0x25, false), (true, Act::None));
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, 0x26, false), (true, Act::None));
        assert_eq!((sel, pop), (1, Some((1, 0))));
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, 0x0D, false), (true, Act::Pick(1, 0)));
        assert_eq!(pop, None);
        pop = Some((1, 1));
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, 0x1B, false), (true, Act::None));
        assert_eq!(pop, None);
        // Home closes the menu even with a dropdown open.
        pop = Some((1, 0));
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, VK_HOME, false), (true, Act::Close));
        pop = None;
        // A disabled row and a button ignore Left/Right; the disabled row ignores Enter; the
        // button acts on Enter; the Close button closes on Enter.
        sel = 2;
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, 0x27, false), (true, Act::None));
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, 0x0D, false), (true, Act::None));
        sel = 3;
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, 0x27, false), (true, Act::None));
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, 0x20, false), (true, Act::Change(3, false)));
        sel = 4;
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, 0x27, false), (true, Act::None));
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, 0x0D, false), (true, Act::Close));
        // Esc and Home close and are swallowed; F1, F10 and F11 are left to the port; other keys
        // are swallowed.
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, 0x1B, false), (true, Act::Close));
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, VK_HOME, false), (true, Act::Close));
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, 0x7A, false), (false, Act::None));
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, 0x70, false), (false, Act::None));
        assert_eq!(key_core(true, &mut sel, &mut pop, &k, 0x41, false), (true, Act::None));
    }

    #[test]
    fn pad_state_machine() {
        let k = kinds();
        let (mut sel, mut pop, mut rep) = (0usize, None, None);
        let t0 = Instant::now();
        // A press moves once; held, it repeats after the first delay.
        assert_eq!(pad_core(&mut sel, &mut pop, &k, PAD_DOWN, 0, &mut rep, t0).0, Act::None);
        assert_eq!(sel, 1);
        pad_core(&mut sel, &mut pop, &k, PAD_DOWN, PAD_DOWN, &mut rep, t0 + Duration::from_millis(100));
        assert_eq!(sel, 1);
        pad_core(&mut sel, &mut pop, &k, PAD_DOWN, PAD_DOWN, &mut rep, t0 + Duration::from_millis(450));
        assert_eq!(sel, 2);
        assert_eq!(pad_core(&mut sel, &mut pop, &k, PAD_UP, 0, &mut rep, t0).0, Act::None);
        assert_eq!(sel, 1);
        // A on a combo opens its dropdown; Down moves in it, A picks, B closes only it.
        assert_eq!(pad_core(&mut sel, &mut pop, &k, PAD_A, 0, &mut rep, t0), (Act::None, 0));
        assert_eq!(pop, Some((1, 1)));
        assert_eq!(pad_core(&mut sel, &mut pop, &k, PAD_DOWN, 0, &mut rep, t0).0, Act::None);
        assert_eq!((sel, pop), (1, Some((1, 0))));
        assert_eq!(pad_core(&mut sel, &mut pop, &k, PAD_A, 0, &mut rep, t0), (Act::Pick(1, 0), 0));
        assert_eq!(pop, None);
        pop = Some((1, 0));
        assert_eq!(pad_core(&mut sel, &mut pop, &k, PAD_B, 0, &mut rep, t0), (Act::None, PAD_B));
        assert_eq!(pop, None);
        // A changes a checkbox and acts on the button; a disabled row ignores it; a button held
        // already is no press.
        sel = 0;
        assert_eq!(pad_core(&mut sel, &mut pop, &k, PAD_A, 0, &mut rep, t0).0, Act::Change(0, false));
        assert_eq!(pad_core(&mut sel, &mut pop, &k, PAD_A, PAD_A, &mut rep, t0).0, Act::None);
        assert_eq!(pad_core(&mut sel, &mut pop, &k, PAD_RIGHT, 0, &mut rep, t0).0, Act::Change(0, true));
        sel = 2;
        assert_eq!(pad_core(&mut sel, &mut pop, &k, PAD_A, 0, &mut rep, t0).0, Act::None);
        assert_eq!(pad_core(&mut sel, &mut pop, &k, PAD_LEFT, 0, &mut rep, t0).0, Act::None);
        sel = 3;
        assert_eq!(pad_core(&mut sel, &mut pop, &k, PAD_LEFT, 0, &mut rep, t0).0, Act::None);
        // A on the Close button closes and is kept from the game; B closes and is kept too.
        sel = 4;
        assert_eq!(pad_core(&mut sel, &mut pop, &k, PAD_A, 0, &mut rep, t0), (Act::Close, PAD_A));
        assert_eq!(pad_core(&mut sel, &mut pop, &k, PAD_B, 0, &mut rep, t0), (Act::Close, PAD_B));
    }

    #[test]
    fn notes_for_the_window() {
        assert_eq!(describe("On", false), (String::new(), String::new(), false, false));
        assert_eq!(describe("Off", false).1, "");
        assert_eq!(describe("On (next start)", false), (String::new(), NEXT_NOTE.into(), true, false));
        assert_eq!(describe("On from flip 1800", false).1, "from flip 1800");
        assert_eq!(describe("On (from 30 s into play)", false).1, "(from 30 s into play)");
        assert_eq!(describe("Compiles only", false).1, "Compiles only");
        assert_eq!(describe("Custom (7)", false).1, "Custom (7)");
        assert_eq!(describe(NOT_BUILT, false), ("-".into(), NOT_BUILT.into(), false, true));
        // A combo shows its own words as the preview and has no note of them.
        assert_eq!(describe("240 Hz steps", true), ("240 Hz steps".into(), String::new(), false, false));
        assert_eq!(describe("Measured (next start)", true), ("Measured".into(), NEXT_NOTE.into(), true, false));
        assert_eq!(describe(NOT_BUILT, true).3, true);
    }

    #[test]
    fn window_content_is_sound() {
        let v = make_view(0, String::new(), Hit::None, Hit::None, None, false);
        assert_eq!(v.rows.len(), ROWS.len());
        // Sections are contiguous runs.
        let mut seen: Vec<&str> = Vec::new();
        for r in &v.rows {
            if seen.last() != Some(&r.section) {
                assert!(!seen.contains(&r.section), "{} is split", r.section);
                seen.push(r.section);
            }
        }
        // Every row's label, "(?)" and its longest note fit the window's width.
        let l = menubox::layout(&v);
        for (r, rl) in v.rows.iter().zip(&l.rows) {
            let notes: &[&str] = if matches!(r.widget, menubox::Widget::Button { .. }) { &["Waiting for the game to save"] } else { &[NEXT_NOTE, NOT_BUILT, "(from 30 s into play)", "from flip 1800", "Compiles only"] };
            for note in notes.iter().copied() {
                assert!(rl.note_x + menubox::text_w(note) <= menubox::W - 8.0, "{}: {note}", r.label);
            }
        }
        // (BBFSS's window is at most 820 units high at 1080 lines.)
        assert!(l.h < 820.0, "{}", l.h);
        // Disabled rows are the ones not in this build; the others are not.
        assert!(v.rows.iter().all(|r| r.disabled == (r.note == NOT_BUILT)));
        // The title and the footer fit.
        assert!(menubox::text_w(&v.title) < 560.0);
        for line in v.footer_hint.lines() {
            assert!(menubox::text_w(line) <= menubox::W - 16.0, "{line}");
        }
    }
}
