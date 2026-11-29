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
/// Changes the box shows (its generation).
static EDITS: AtomicU64 = AtomicU64::new(0);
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
    sel: usize,
    status: String,
    /// The pad's held direction and when it repeats next.
    repeat: Option<(i32, Instant)>,
    /// The choices the player made (key, on): what `testmenu.txt` holds.
    saved: Vec<(String, bool)>,
}

static MENU: Mutex<State> = Mutex::new(State { sel: 0, status: String::new(), repeat: None, saved: Vec::new() });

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

static ROWS: [Row; 12] = [
    Row {
        key: "async_compute",
        label: "Async compute",
        hint: "Compute work on its own queue (on from 30 s into play)",
        kind: Kind::Toggle,
        read: read_async,
        write: write_async,
    },
    Row {
        key: "record_defer",
        label: "Compute batch recording",
        hint: "Records compute batches later, in groups (15) or at once (5)",
        kind: Kind::Toggle,
        read: read_defer,
        write: write_defer,
    },
    Row {
        key: "forward_compute",
        label: "16-byte wait fix",
        hint: "Skips a compute queue's wait on a 16-byte value the copy writes",
        kind: Kind::Toggle,
        read: read_forward,
        write: write_forward,
    },
    Row {
        key: "shader_notice",
        label: "Shader notice during play",
        hint: "A corner note while shaders load or compile",
        kind: Kind::Toggle,
        read: read_notice,
        write: write_notice,
    },
    Row {
        key: "startup_preload",
        label: "Startup shader preload",
        hint: "Loads the stored shaders before play (applies at the next start)",
        kind: Kind::Toggle,
        read: read_preload,
        write: write_preload,
    },
    Row {
        key: "pkrtz_rtz",
        label: "Rainbow fix (half-float rounding)",
        hint: "Bright pixels stop turning into infinity (applies at the next start)",
        kind: Kind::Toggle,
        read: read_pkrtz,
        write: write_pkrtz,
    },
    Row {
        key: "async_gfx_fallback",
        label: "Fallback draw while shaders compile",
        hint: "Draws with the other mode's shader instead of leaving the object out",
        kind: Kind::Toggle,
        read: read_fallback,
        write: write_fallback,
    },
    Row {
        key: "uncapped_hz",
        label: "Uncapped frame clock",
        hint: "Uncapped: flips on 1 ms steps (On) or the display's 240 Hz grid (Off)",
        kind: Kind::Toggle,
        read: read_uncapped_hz,
        write: write_uncapped_hz,
    },
    Row {
        key: "async_cs_groups",
        label: "Background visual compute shaders",
        hint: "Lighting, fog and post passes skip frames instead of stalling",
        kind: Kind::Toggle,
        read: read_cs_groups,
        write: write_cs_groups,
    },
    Row {
        key: "upscale_exposure",
        label: "Upscaler exposure from the game",
        hint: "The upscalers get the game's exposure (Off: their own auto exposure)",
        kind: Kind::Toggle,
        read: read_upscale_exposure,
        write: write_upscale_exposure,
    },
    Row {
        key: "lod_stats",
        label: "Texture detail feedback",
        hint: "Full: full-detail textures, more memory; Measured: as drawn",
        kind: Kind::Toggle,
        read: read_lod,
        write: write_lod,
    },
    Row {
        key: "copy_save",
        label: "Copy save for testing",
        hint: "Names a copy of the save the game writes next (Enter)",
        kind: Kind::Action,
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
    /// Saved On for the 16-byte wait fix: applied once the flip counter passes `FORWARD_FROM`.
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
            "forward_compute" if on => push(if env_set("DS_FORWARD_COMPUTE") { Boot::EnvWins("DS_FORWARD_COMPUTE") } else { Boot::ForwardLater }),
            "shader_notice" => push(if env_set("DS_SHADER_NOTICE") { Boot::EnvWins("DS_SHADER_NOTICE") } else { Boot::Notice(if on { 2 } else { 0 }) }),
            "startup_preload" if !on => push(if env_set("DS_STARTUP_PRELOAD") { Boot::EnvWins("DS_STARTUP_PRELOAD") } else { Boot::PreloadOff }),
            "pkrtz_rtz" => push(if env_set("DS_PKRTZ_RTZ") { Boot::EnvWins("DS_PKRTZ_RTZ") } else { Boot::Tune("pkrtz_rtz", on as u64) }),
            "uncapped_hz" => push(if env_set("DS_UNCAPPED_HZ") { Boot::EnvWins("DS_UNCAPPED_HZ") } else { Boot::Tune("uncapped_hz", if on { 1000 } else { 0 }) }),
            "async_cs_groups" => push(if env_set("DS_ASYNC_CS_GROUPS") { Boot::EnvWins("DS_ASYNC_CS_GROUPS") } else { Boot::Tune("async_cs_groups", on as u64) }),
            "upscale_exposure" => push(if env_set("DS_UPSCALE_EXPOSURE") { Boot::EnvWins("DS_UPSCALE_EXPOSURE") } else { Boot::Tune("upscale_exposure", on as u64) }),
            "lod_stats" => push(if env_set("DS_LOD_STATS") { Boot::EnvWins("DS_LOD_STATS") } else { Boot::Tune("lod_stats", if on { 1 } else { 3 }) }),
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
}

/// A key while the menu is `open` or not (pure): whether the menu takes it, and what it does.
fn key_core(open: bool, sel: &mut usize, n: usize, vk: u8, repeat: bool) -> (bool, Act) {
    if !open {
        return if vk == VK_HOME && !repeat { (true, Act::Open) } else { (false, Act::None) };
    }
    match vk {
        // (F1, F10 and F11 keep their port actions.)
        0x70 | 0x79 | 0x7A => (false, Act::None),
        VK_HOME | 0x1B if !repeat => (true, Act::Close),
        0x26 | 0x57 => {
            *sel = (*sel + n - 1) % n;
            (true, Act::None)
        }
        0x28 | 0x53 => {
            *sel = (*sel + 1) % n;
            (true, Act::None)
        }
        0x25 | 0x27 if !repeat => (true, Act::Change(*sel, true)),
        0x0D | 0x20 if !repeat => (true, Act::Change(*sel, false)),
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
    let (taken, act, moved) = {
        let mut g = MENU.lock();
        let before = g.sel;
        let (t, a) = key_core(true, &mut g.sel, ROWS.len(), vk, repeat);
        (t, a, g.sel != before)
    };
    run(act);
    if moved {
        EDITS.fetch_add(1, Relaxed);
    }
    taken
}

fn run(act: Act) {
    match act {
        Act::None => {}
        Act::Open => do_open(),
        Act::Close => do_close(),
        Act::Change(i, by_arrow) => change(i, by_arrow),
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
    }
    // (A held key stops, as when the window loses focus; the mouse's motion so far is not the
    // camera's.)
    for k in crate::gpu::vk::window::KEYS.iter() {
        k.store(false, Relaxed);
    }
    drain_mouse();
    FIRST_POLL.store(true, Relaxed);
    EDITS.fetch_add(1, Relaxed);
    OPEN.store(true, Relaxed);
    crate::info!("menu: opened at flip {}", flip());
}

fn do_close() {
    if OPEN.swap(false, Relaxed) {
        MENU.lock().repeat = None;
        drain_mouse();
        EDITS.fetch_add(1, Relaxed);
        crate::info!("menu: closed at flip {}", flip());
    }
}

fn change(i: usize, by_arrow: bool) {
    let Some(row) = ROWS.get(i) else { return };
    match row.kind {
        Kind::Toggle => {
            let on = !(row.read)().on;
            (row.write)(on);
            record_choice(row.key, on);
            let text = (row.read)().text;
            MENU.lock().status = format!("{}: {text}", row.label);
        }
        Kind::Action if !by_arrow => activate_copy(),
        Kind::Action => {}
    }
    EDITS.fetch_add(1, Relaxed);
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
fn pad_core(sel: &mut usize, n: usize, held: u32, was: u32, repeat: &mut Option<(i32, Instant)>, now: Instant) -> (Act, u32) {
    let pressed = held & !was;
    if pressed & PAD_B != 0 {
        return (Act::Close, PAD_B);
    }
    if pressed & PAD_A != 0 {
        return (Act::Change(*sel, false), 0);
    }
    if pressed & (PAD_LEFT | PAD_RIGHT) != 0 {
        return (Act::Change(*sel, true), 0);
    }
    let dir = if held & PAD_UP != 0 {
        -1
    } else if held & PAD_DOWN != 0 {
        1
    } else {
        0
    };
    let step = |sel: &mut usize| *sel = (*sel as i32 + dir).rem_euclid(n as i32) as usize;
    if dir == 0 {
        *repeat = None;
    } else if pressed & (PAD_UP | PAD_DOWN) != 0 || repeat.is_none_or(|(d, _)| d != dir) {
        step(sel);
        *repeat = Some((dir, now + REPEAT_FIRST));
    } else if repeat.is_some_and(|(_, next)| now >= next) {
        step(sel);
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
    let (act, swallow, moved) = {
        let mut g = MENU.lock();
        let before = g.sel;
        let s = &mut *g;
        let (a, sw) = pad_core(&mut s.sel, ROWS.len(), held, was, &mut s.repeat, Instant::now());
        (a, sw, g.sel != before)
    };
    if swallow != 0 {
        crate::input::swallow_pad(swallow);
    }
    run(act);
    if moved {
        EDITS.fetch_add(1, Relaxed);
    }
    true
}

// ---------------------------------------------------------------------------------------------
// Drawing

fn hint() -> String {
    let pad = if crate::pcsettings::prompts::shown_set() == 1 { "Up/Down Choose    Left/Right or Cross Change    Circle Close    Opens: L3 + R3" } else { "Up/Down Choose    Left/Right or (A) Change    (B) Close    Opens: L3 + R3" };
    format!("{pad}\nUp/Down Choose    Left/Right or Enter Change    Home, Insert or Esc Close")
}

/// What the menu's box shows now and a generation that changes with it (None: closed; one atomic
/// load).
pub fn overlay() -> Option<(u64, crate::textbox::Content)> {
    if !OPEN.load(Relaxed) {
        return None;
    }
    if NAMING.load(Relaxed) {
        poll_naming();
    }
    // (The name box in front of the menu, if it is up, is drawn first: `present::draw_text_box`.)
    let (sel, status) = {
        let g = MENU.lock();
        (g.sel, g.status.clone())
    };
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |s: &str| {
        for b in s.bytes().chain(std::iter::once(0)) {
            hash = (hash ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    let rows: Vec<(String, String, String)> = ROWS
        .iter()
        .map(|r| {
            let v = (r.read)().text;
            mix(&v);
            (r.label.to_string(), v, r.hint.to_string())
        })
        .collect();
    mix(&status);
    let content = crate::textbox::Content {
        title: "Test settings".into(),
        text: String::new(),
        placeholder: String::new(),
        max_len: 0,
        caret: false,
        hint: hint(),
        keys: None,
        list: Some(crate::textbox::List {
            rows,
            selected: sel,
            above: false,
            below: false,
            position: if status.is_empty() { "The game is not paused".into() } else { status },
        }),
    };
    let set = crate::pcsettings::prompts::shown_set() as u64;
    Some((1 << 62 | (hash & 0xFFFF_FFFF) << 24 | (EDITS.load(Relaxed) & 0xFFFF) << 8 | set, content))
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
    EDITS.fetch_add(1, Relaxed);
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
        // The 16-byte wait fix: never at boot; saved On waits for the flip counter.
        assert_eq!(steps(saved("forward_compute", true), &none), vec![Boot::ForwardLater]);
        assert!(steps(saved("forward_compute", false), &none).is_empty());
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

    #[test]
    fn key_state_machine() {
        let n = ROWS.len();
        let mut sel = 0;
        // Closed: only Home (not a repeat) counts.
        assert_eq!(key_core(false, &mut sel, n, 0x57, false), (false, Act::None));
        assert_eq!(key_core(false, &mut sel, n, VK_HOME, true), (false, Act::None));
        assert_eq!(key_core(false, &mut sel, n, VK_HOME, false), (true, Act::Open));
        // Open: Up wraps, Down moves, repeats of them count.
        assert_eq!(key_core(true, &mut sel, n, 0x26, false), (true, Act::None));
        assert_eq!(sel, n - 1);
        assert_eq!(key_core(true, &mut sel, n, 0x28, true), (true, Act::None));
        assert_eq!(sel, 0);
        // Enter changes the row, its repeat does nothing; Left/Right are by arrow.
        assert_eq!(key_core(true, &mut sel, n, 0x0D, false), (true, Act::Change(0, false)));
        assert_eq!(key_core(true, &mut sel, n, 0x0D, true), (true, Act::None));
        assert_eq!(key_core(true, &mut sel, n, 0x27, false), (true, Act::Change(0, true)));
        // Esc and Home close and are swallowed; F1, F10 and F11 are left to the port; other keys
        // are swallowed.
        assert_eq!(key_core(true, &mut sel, n, 0x1B, false), (true, Act::Close));
        assert_eq!(key_core(true, &mut sel, n, VK_HOME, false), (true, Act::Close));
        assert_eq!(key_core(true, &mut sel, n, 0x7A, false), (false, Act::None));
        assert_eq!(key_core(true, &mut sel, n, 0x70, false), (false, Act::None));
        assert_eq!(key_core(true, &mut sel, n, 0x41, false), (true, Act::None));
    }

    #[test]
    fn pad_state_machine() {
        let (mut sel, n, mut rep) = (0usize, 6usize, None);
        let t0 = Instant::now();
        // A press moves once; held, it repeats after the first delay.
        assert_eq!(pad_core(&mut sel, n, PAD_DOWN, 0, &mut rep, t0).0, Act::None);
        assert_eq!(sel, 1);
        pad_core(&mut sel, n, PAD_DOWN, PAD_DOWN, &mut rep, t0 + Duration::from_millis(100));
        assert_eq!(sel, 1);
        pad_core(&mut sel, n, PAD_DOWN, PAD_DOWN, &mut rep, t0 + Duration::from_millis(450));
        assert_eq!(sel, 2);
        assert_eq!(pad_core(&mut sel, n, PAD_UP, 0, &mut rep, t0).0, Act::None);
        assert_eq!(sel, 1);
        // A changes, B closes and is held back from the game; a button held already is no press.
        assert_eq!(pad_core(&mut sel, n, PAD_A, 0, &mut rep, t0).0, Act::Change(1, false));
        assert_eq!(pad_core(&mut sel, n, PAD_A, PAD_A, &mut rep, t0).0, Act::None);
        assert_eq!(pad_core(&mut sel, n, PAD_B, 0, &mut rep, t0), (Act::Close, PAD_B));
    }
}
