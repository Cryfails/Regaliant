//! The old core's start-up machinery that a native boot (`DS_NATIVE_FRAME=1`) never starts (owner D171, live plan section 5
//! and 6; STAGE2-PLAN rule 4: the old core never runs beside native).
//!
//! A native live boot loads the whole-game native store once (`live::install`, `DS_NATIVE_STORE`) and compiles nothing in play, so
//! none of the old pipeline machinery has work to do, and some of it does harm: the old pipeline cache opens (and prunes, on a
//! thread) a store of tens of thousands of files, the startup preload makes thousands of old pipelines before the first frame
//! (the 2026-12-06 live boot spent most of its first minutes in it), and the resident mirror and front end 2 arm guest pages the
//! live arena imports in place (the old core lost the device doing that, `g/track.rs`).
//!
//! One switch decides all of it: `native_frame::selected()`. Each gate names itself once in the log (`native_boot: ...`) so a boot
//! log shows what stayed down and why. The source test (`tests::native_boot_reaches_no_old_machinery`) fails when a start site
//! loses its gate.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

/// A piece of the old core's start-up machinery.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Old {
    /// `pcache::set_dir` (opens and prunes the old pipeline store) and the card identity / pipeline binaries that go with it.
    PipelineCache,
    /// `preload::run` (the startup pipeline preload).
    StartupPreload,
    /// `resident::init` (the guest-memory mirror) and its self-tests.
    Resident,
    /// `fe2::init` (front end 2: armed pages, the old coherence scheme).
    FrontEnd2,
    /// The old core's pipeline precompile threads (`gpu::precompile`: a translation and a pipeline per shader object the game
    /// creates, from eight threads, while the store loads): a native boot makes no pipeline in play.
    Precompile,
    /// `particles::start` (the particle-scan thread: every particle bundle and engine shader file read at start, for the old
    /// executor's background compiles and skip-safe groups and the old translator's names): nothing native reads its tables.
    ParticleScan,
    /// `hosted::run_host` (the host: this program relaunched as the debugger of the game's process, there to answer front end 2's
    /// write faults on armed pages): a native boot arms none, and every thread start, exit and library load of a debuggee stops the
    /// whole process until the debugger lets it go on.
    Host,
    /// `trcache::set_dir` (the old translator's store of translations: makes its folder, starts the `trcache-write` thread, and removes
    /// the stores of other translator versions): only the old `shaders.rs` translation path reads or writes it, and a native boot
    /// makes no old translation in play.
    TranslationStore,
}

impl Old {
    pub const ALL: [Old; 8] = [Old::PipelineCache, Old::StartupPreload, Old::Resident, Old::FrontEnd2, Old::Precompile, Old::ParticleScan, Old::Host, Old::TranslationStore];

    /// The log line when a native boot leaves it down (named: what, and what stands in for it).
    pub fn line(self) -> &'static str {
        match self {
            Old::PipelineCache => "native_boot: the old pipeline cache (pcache) is not opened: DS_NATIVE_FRAME=1 loads the native store instead and compiles nothing in play",
            Old::StartupPreload => "native_boot: the startup pipeline preload does not run: DS_NATIVE_FRAME=1 loads the native store instead",
            Old::Resident => "native_boot: the resident mirror (the old core's mirror start-up) is not started: DS_NATIVE_FRAME=1 uses the game's memory in place",
            Old::FrontEnd2 => "native_boot: front end 2 (the old core's front end 2 start-up) is not started: DS_NATIVE_FRAME=1 arms no pages (write-watch is a counted probe only, DS_LIVE_WW_PROBE=1, off by default)",
            Old::Precompile => "native_boot: the old pipeline precompile threads (gpu::precompile) do not start: DS_NATIVE_FRAME=1 loads the native store instead and makes no pipeline in play",
            Old::ParticleScan => "native_boot: the old core's particle and engine shader scan (the particle-scan thread) does not start: DS_NATIVE_FRAME=1 compiles nothing in the background and leaves no dispatch out by group",
            Old::Host => "native_boot: the old core's host (the debugger process that answers write faults on armed pages) is not started: DS_NATIVE_FRAME=1 arms no pages, so the game runs as its own process with no debugger attached",
            Old::TranslationStore => "native_boot: the old translation store (trcache) is not opened: DS_NATIVE_FRAME=1 starts no writer or pruning thread and makes no old translation in play",
        }
    }

    fn bit(self) -> u8 {
        1 << (self as u8)
    }
}

/// Whether `what` stays down when the native reader is `selected`. Pure; every old machinery stays down in a native boot.
pub fn down_by(selected: bool, _what: Old) -> bool {
    selected
}

/// Whether `what` stays down in this process: true in a native boot, which logs the gate's line once; false otherwise, where
/// nothing changes (the old core starts it as it always did).
pub fn down(what: Old) -> bool {
    static SAID: AtomicU8 = AtomicU8::new(0);
    let down = down_by(super::selected(), what);
    if down && SAID.fetch_or(what.bit(), Ordering::Relaxed) & what.bit() == 0 {
        crate::info!("{}", what.line());
    }
    down
}

// ---------------------------------------------------------------------------------------------
// The host is chosen before the log exists
// ---------------------------------------------------------------------------------------------

/// The selector's answer before logging and before `selected` is first read.
/// An explicit value decides alone. Unset follows the install kind and tool route noted at entry.
pub fn native_before_log(value: Option<&str>) -> bool {
    native_before_log_by(value, player_game())
}

/// [`native_before_log`] for a known install kind: a set value decides alone; unset, a player install follows the owner's
/// cutover word (`hostlife::default_native`). Pure.
pub fn native_before_log_by(value: Option<&str>, player_install: bool) -> bool {
    super::hostlife::native_wanted(value, super::hostlife::default_native(player_install))
}

/// The install kind `main` read from the layout: 0 not noted, 1 a development checkout, 2 a player install. The old core's own
/// flag (`gpu::exec::player_install`) is set only when the GPU gate is reached, after the host's choice and the selector's first
/// read, so a default read from it there would be the development answer for a player (the selector caches its first answer).
static INSTALL: AtomicU8 = AtomicU8::new(0);
static REFERENCE_TOOL: AtomicBool = AtomicBool::new(false);

/// Notes the install kind (`main`: early from the layout for the host's choice, again from the parsed paths before the selector's
/// first read). Touches no old-core state.
pub fn note_install(player: bool) {
    INSTALL.store(if player { 2 } else { 1 }, Ordering::Release);
}

/// The noted install kind: None until `main` notes it (a test, a tool that never boots a game).
pub fn noted_install() -> Option<bool> {
    match INSTALL.load(Ordering::Acquire) {
        0 => None,
        n => Some(n == 2),
    }
}

/// A player's install: not a development checkout (`Layout::Dev`) and not started with `--root` (which makes it one, `parse_args`).
/// Pure.
pub fn install_by(layout_dev: bool, root_argument: bool) -> bool {
    !layout_dev && !root_argument
}

/// Notes the install kind from the process's own layout and arguments, before the host's choice (the log and the parsed paths
/// do not exist yet).
pub fn note_install_early() {
    let dev = dsconfig::paths::Paths::current().layout == dsconfig::paths::Layout::Dev;
    note_install(install_by(dev, std::env::args_os().any(|a| a == "--root")));
    REFERENCE_TOOL.store(std::env::args_os().any(|a| reference_tool_argument(&a)), Ordering::Release);
}

fn reference_tool_argument(arg: &std::ffi::OsStr) -> bool {
    matches!(arg.to_str(), Some(
        "--prepare-play" | "--precompile-all" | "--compile-bench" | "--translation-fingerprint"
        | "--pb-check" | "--pb-test" | "--pipeline-test" | "--dispatch-bench" | "--record-bench"
    ))
}

fn player_game() -> bool {
    noted_install().unwrap_or(false) && !REFERENCE_TOOL.load(Ordering::Acquire)
}

/// What an unset `DS_NATIVE_FRAME` means by the noted install kind (`selected`). False for an explicit value (it decides alone)
/// and for an install kind not noted.
pub fn noted_default_native(explicit: bool) -> bool {
    super::unset_default_by(explicit, player_game)
}

/// Whether this process becomes the host of the game's process: it would (`wants_host`) and the boot is not native. Pure.
pub fn hosts_by(wants_host: impl FnOnce() -> bool, native: bool) -> bool {
    !down_by(native, Old::Host) && wants_host()
}

/// [`hosts_by`] on the process environment, before the log exists.
pub fn hosts(wants_host: impl FnOnce() -> bool) -> bool {
    hosts_by(wants_host, native_before_log(std::env::var("DS_NATIVE_FRAME").ok().as_deref()))
}

/// Explicit reference preparation tools keep the shader-spec store they consume.
pub(crate) fn uses_reference_specs(native: bool, translation_tool: bool) -> bool {
    !native || translation_tool
}

/// The host's line for a boot's log once it exists: None in the old core's boot; in a native boot, the gate's line when the game
/// runs unhosted, else a named warning that this native boot was hosted after all (the host answers no fault of it). Pure.
pub fn host_line(native: bool, hosted: bool) -> Option<&'static str> {
    match (native, hosted) {
        (false, _) => None,
        (true, false) => Some(Old::Host.line()),
        (true, true) => Some("native_boot: this native boot runs under the old core's host (its debugger) after all: the host was chosen before the native reader was selected; it arms nothing here and answers no fault"),
    }
}

// ---------------------------------------------------------------------------------------------
// A live boot whose store does not load stops at boot
// ---------------------------------------------------------------------------------------------

/// Count of `saves/*.keys` key lists under a store root (the lists the live store loads, `KeyList::read_all`); 0 when the folder is missing or
/// unreadable. Boot-time only, on the stop path: never in play.
fn key_lists_in(root: &std::path::Path) -> usize {
    std::fs::read_dir(root.join("saves")).map_or(0, |d| d.flatten().filter(|e| e.file_name().to_string_lossy().ends_with(".keys")).count())
}

/// The named reason a live engine did not build from the store root it was given: the root it tried, what the load said, and what the root holds
/// (the live store is every key list under `<root>/saves/*.keys` and the entries they name, so a root with none loads nothing). Pure on its inputs.
pub fn store_stop_reason(root: &std::path::Path, load_error: &str, key_lists: usize) -> String {
    let holds = if key_lists == 0 { "it has no saves/*.keys key list".to_string() } else { format!("it has {key_lists} saves/*.keys key list(s)") };
    format!("the live store at {} did not load ({load_error}); {holds}: the native engine needs the store before the game runs, so the boot stops here", root.display())
}

/// [`store_stop_reason`] for a root on disk (counts its key lists).
pub fn store_stop_reason_at(root: &std::path::Path, load_error: &str) -> String {
    store_stop_reason(root, load_error, key_lists_in(root))
}

/// Whether a failed live install ends the process: a game's boot does (`game`: the host is the game's own, not one a no-game run installed),
/// since a boot that goes on with no engine skips every command and ends in the game's own heap fault minutes later, hiding the cause. A
/// no-game run (a replay) reports the error to its own caller. Pure.
pub fn install_failure_stops(game: bool) -> bool {
    game
}

/// The live boot ends here with `reason` (the STOP text in the log and `crash.txt`, the run kept, the exit code `EXIT_LIVE_BOOT`). The calling
/// thread never returns. A test build sees the text as a panic.
#[cfg(not(test))]
pub fn stop_boot(reason: &str) -> ! {
    crate::fatal_report(&format!("NFRAME LIVE BOOT STOP {reason}"));
    crate::fatal_exit(crate::EXIT_LIVE_BOOT, &format!("native renderer startup failed ({reason})"))
}

#[cfg(test)]
pub fn stop_boot(reason: &str) -> ! {
    panic!("NFRAME LIVE BOOT STOP {reason}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// A made-up empty root: the reason names the root it tried, the load's own words, and that the root has no `saves/*.keys`.
    #[test]
    fn boot_store_stop_reason_names_the_root_and_the_missing_key_lists() {
        let root = Path::new("made-up-store-root-with-nothing-in-it");
        let why = store_stop_reason_at(root, "the shared store has no key list");
        assert!(why.contains("made-up-store-root-with-nothing-in-it"), "{why}");
        assert!(why.contains("the shared store has no key list"), "{why}");
        assert!(why.contains("it has no saves/*.keys key list"), "{why}");
        assert!(why.contains("boot stops here"), "{why}");
        // A root with lists says how many (the load failed for another reason).
        let why = store_stop_reason(root, "VK_EXT_shader_object is unavailable", 3);
        assert!(why.contains("3 saves/*.keys key list(s)") && why.contains("VK_EXT_shader_object is unavailable"), "{why}");
    }

    /// A game's boot ends on an engine that did not build; a no-game run (a replay installs its own host) gets the error instead.
    #[test]
    fn boot_install_failure_stops_a_game_boot_only() {
        assert!(install_failure_stops(true));
        assert!(!install_failure_stops(false));
    }

    /// The stop text (a test build sees it as a panic) carries the reason; the game's worker path calls it on an install error.
    #[test]
    #[should_panic(expected = "NFRAME LIVE BOOT STOP the live store at made-up-root did not load")]
    fn boot_stop_carries_the_named_reason() {
        stop_boot(&store_stop_reason(Path::new("made-up-root"), "x", 0));
    }

    /// The particle scan stays down in a native boot only: the old core's boot keeps it (its background compiles need the tables).
    #[test]
    fn boot_particle_scan_is_down_in_a_native_boot_and_up_in_the_old_one() {
        assert!(down_by(true, Old::ParticleScan));
        assert!(!down_by(false, Old::ParticleScan), "the old core's boot must still scan");
        assert!(Old::ALL.contains(&Old::ParticleScan));
        assert!(Old::ParticleScan.line().starts_with("native_boot: ") && Old::ParticleScan.line().contains("particle-scan"));
        // Its once-only log bit is its own (the bits fit the u8 the log keeps).
        let bits: Vec<u8> = Old::ALL.iter().map(|w| w.bit()).collect();
        assert!(bits.iter().all(|b| bits.iter().filter(|c| *c == b).count() == 1), "{bits:?}");
        // This test process never selected the native reader: the gate is up and the scan starts as before.
        if std::env::var_os("DS_NATIVE_FRAME").is_none() {
            assert!(!down(Old::ParticleScan));
        }
    }

    /// main.rs starts the scan in one place, inside its gate's block, and nowhere else in the crate.
    #[test]
    fn boot_particle_scan_starts_only_behind_its_gate() {
        let code: Vec<&str> = include_str!("../../main.rs").lines().filter(|l| !l.trim_start().starts_with("//")).collect();
        let starts: Vec<usize> = code.iter().enumerate().filter(|(_, l)| l.contains("particles::start(")).map(|(i, _)| i).collect();
        assert_eq!(starts.len(), 1, "one start site in main.rs");
        let s = starts[0];
        assert_eq!(code[s - 1].trim(), "if !gpu::native_frame::boot::down(gpu::native_frame::boot::Old::ParticleScan) {", "the scan is not behind its gate");
        assert_eq!(code[s + 1], "    }", "the gate's block holds only the start");
        // Negative control: the gate's block is a plain `if`, no `else` starting the scan another way.
        assert!(!code[s + 2].trim_start().starts_with("else"), "{}", code[s + 2]);
        // No other file starts it.
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut stack = vec![root.clone()];
        let mut others = Vec::new();
        while let Some(dir) = stack.pop() {
            for e in std::fs::read_dir(&dir).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    let name = p.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/");
                    if name == "main.rs" || name.ends_with("tests.rs") || name.contains("_tests.rs") || name == "gpu/native_frame/boot.rs" {
                        continue;
                    }
                    let text = std::fs::read_to_string(&p).unwrap();
                    if text.lines().filter(|l| !l.trim_start().starts_with("//")).any(|l| l.contains("particles::start(")) {
                        others.push(name);
                    }
                }
            }
        }
        assert!(others.is_empty(), "the scan starts outside main.rs: {others:?}");
    }

    /// What the gate takes away: the scan's tables are read by the old executor and the old translator only, never by the native
    /// engine (a native reader of them would need the scan, and this fails).
    #[test]
    fn boot_particle_scan_tables_have_only_old_core_readers() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let readers = ["particles::is_particle(", "particles::in_background(", "particles::safe_group(", "particles::origin", "particles::known("];
        let mut stack = vec![root.clone()];
        let mut found: Vec<String> = Vec::new();
        while let Some(dir) = stack.pop() {
            for e in std::fs::read_dir(&dir).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    let name = p.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/");
                    if name.ends_with("tests.rs") || name.contains("_tests.rs") || name == "gpu/native_frame/boot.rs" || name == "gpu/particles.rs" {
                        continue;
                    }
                    let text = std::fs::read_to_string(&p).unwrap();
                    if text.lines().filter(|l| !l.trim_start().starts_with("//")).any(|l| readers.iter().any(|r| l.contains(r))) {
                        found.push(name);
                    }
                }
            }
        }
        found.sort();
        assert_eq!(found, ["gpu/exec.rs", "gpu/shaders.rs"], "a new reader of the particle tables: if native, the scan must not stay down");
        assert!(found.iter().all(|f| !f.starts_with("gpu/native_frame/")));
    }

    /// The native shadow (`DS_NATIVE_SHADOW=1`) has one driver, the host loop, and its boot installs the reader sites the
    /// typed walk inputs come from (a source check, as for the particle scan's gate).
    #[test]
    fn boot_native_shadow_ticks_from_the_host_loop_and_installs_its_readers() {
        let main: Vec<&str> = include_str!("../../main.rs").lines().filter(|l| !l.trim_start().starts_with("//")).collect();
        let ticks: Vec<&&str> = main.iter().filter(|l| l.contains("shadow_tick")).collect();
        assert_eq!(ticks.len(), 1, "one shadow tick in main.rs: {ticks:?}");
        assert_eq!(ticks[0].trim(), "gpu::native_pass::report::shadow_tick();");
        // Negative control: no control command reaches the shadow (the npass commands keep the legacy windows only).
        let npass = main.iter().position(|l| l.trim() == "\"npass\" => {").expect("the npass command");
        // The unrelated fault_shadow control changes fault reporting. Check
        // the complete command arm for entries into the capture lifecycle.
        let branch = main[npass..].iter().take_while(|l| l.trim() != "\"profile\" => {")
            .copied().collect::<Vec<_>>().join("\n");
        assert!(branch.contains("Err(npass::USAGE.into())"), "control arm truncated");
        let controls_shadow = |arm: &str| arm.replace("\"fault_shadow\"", "\"\"").contains("shadow");
        assert!(!controls_shadow(&branch), "a control command reaches the shadow");
        assert!(controls_shadow("npass::shadow_tick()"));
        assert!(controls_shadow("(Some(\"fault_shadow\"), _) => npass::shadow_ready()"));
        let titlefix = include_str!("../../titlefix.rs");
        assert!(titlefix.contains("install_native_pass(p, ranges, plan, stop_on_failure || crate::gpu::native_pass::shadow_requested())"));
    }

    /// The worker's install result: an Err stops the boot before the reader loop (a source check of the start site, as
    /// `native_boot_reaches_no_old_machinery` does for the old machinery's gates).
    #[test]
    fn boot_worker_stops_on_an_install_error_before_its_loop() {
        let src = include_str!("mod.rs");
        let at = src.find("live consumers not installed: {e}").expect("the install error arm");
        let arm = &src[at..src[at..].find("loop {").map_or(src.len(), |n| at + n)];
        assert!(arm.contains("boot::install_failure_stops(live::game_host())") && arm.contains("boot::stop_boot("), "{arm}");
    }

    /// A native boot is never hosted; the old core's boot is hosted exactly when it asks for the host (negative control).
    #[test]
    fn boot_host_is_down_in_a_native_boot_and_kept_in_the_old_one() {
        assert!(!hosts_by(|| panic!("native boot queried the reference host"), true));
        assert!(hosts_by(|| true, false), "the old core's boot keeps its host");
        assert!(!hosts_by(|| false, false), "no host is made where none was wanted");
        // The early answer is the selector's rule on a set value: only `1` is native.
        assert!(native_before_log(Some("1")));
        for v in [Some("0"), Some(""), Some("yes"), Some("11"), None] {
            assert!(!native_before_log(v), "{v:?}");
            assert_eq!(native_before_log(v), super::super::enabled_by(v), "{v:?}");
        }
        assert!(Old::ALL.contains(&Old::Host) && Old::Host.line().starts_with("native_boot: "));
    }

    /// The log says what happened: the gate's line only when the native boot really runs unhosted, a warning (not the gate's line)
    /// when it was hosted anyway, nothing in the old core's boot.
    #[test]
    fn boot_host_line_names_what_happened() {
        assert_eq!(host_line(true, false), Some(Old::Host.line()));
        let hosted = host_line(true, true).expect("a hosted native boot is named");
        assert_ne!(hosted, Old::Host.line());
        assert!(hosted.starts_with("native_boot: ") && hosted.contains("after all"), "{hosted}");
        assert_eq!(host_line(false, false), None);
        assert_eq!(host_line(false, true), None);
    }

    /// main.rs starts the host in one place, behind the gate, and logs the host's line once the log and `selected` exist.
    #[test]
    fn boot_host_starts_only_behind_its_gate() {
        let code: Vec<&str> = include_str!("../../main.rs").lines().filter(|l| !l.trim_start().starts_with("//")).collect();
        let starts: Vec<usize> = code.iter().enumerate().filter(|(_, l)| l.contains("hosted::run_host(")).map(|(i, _)| i).collect();
        assert_eq!(starts.len(), 1, "one host start in main.rs");
        let s = starts[0];
        assert_eq!(code[s - 1].trim(), "if gpu::native_frame::boot::hosts(hosted::wants_host) {", "the host is not behind its gate");
        assert_eq!(code[s + 1], "    }");
        // Negative control: the bare question no longer starts it anywhere in main.rs.
        assert!(!code.iter().any(|l| l.trim() == "if hosted::wants_host() {"));
        // The line is logged after the log exists and after `hosted::init` (whether the process is hosted is known then).
        let at = |p: &str| code.iter().position(|l| l.contains(p)).unwrap_or_else(|| panic!("main.rs lost {p}"));
        let line = at("boot::host_line(gpu::native_frame::selected(), hosted::on())");
        assert!(line > at("log::init(") && line > at("hosted::init();") && line > at("Old::ParticleScan"), "the host line is logged too early");
    }

    /// The translation store is down in a native boot only (negative control: the old core's boot keeps it), with a line of its own.
    #[test]
    fn boot_translation_store_is_down_in_a_native_boot_and_up_in_the_old_one() {
        assert!(down_by(true, Old::TranslationStore));
        assert!(!down_by(false, Old::TranslationStore), "the old core's boot keeps its translation store");
        assert!(Old::ALL.contains(&Old::TranslationStore));
        assert!(Old::TranslationStore.line().starts_with("native_boot: ") && Old::TranslationStore.line().contains("trcache"));
        let bits: Vec<u8> = Old::ALL.iter().map(|w| w.bit()).collect();
        assert!(bits.iter().all(|b| bits.iter().filter(|c| *c == b).count() == 1), "{bits:?}");
    }

    /// main.rs opens the translation store in one place, behind the gate; the translation tools (which exit before the game) keep it.
    #[test]
    fn boot_translation_store_opens_only_behind_its_gate() {
        let code: Vec<&str> = include_str!("../../main.rs").lines().filter(|l| !l.trim_start().starts_with("//")).collect();
        let opens: Vec<usize> = code.iter().enumerate().filter(|(_, l)| l.contains("trcache::set_dir(")).map(|(i, _)| i).collect();
        assert_eq!(opens.len(), 1, "one open site in main.rs");
        let gate = code[opens[0] - 1];
        assert!(gate.contains("Old::TranslationStore") && gate.contains("pb_check") && gate.contains("translation_tool ||"), "{gate}");
        assert_eq!(code[opens[0] + 1], "    }");
        assert!(code.iter().any(|l| l.contains("let translation_tool = cfg.compile_bench.is_some() || cfg.precompile_all.is_some();")));
    }

    /// The default comes from the layout noted at startup. An explicit value must never query it.
    #[test]
    fn boot_selector_reads_the_native_layout_only_when_unset() {
        use std::cell::Cell;
        let asked = Cell::new(0);
        let flag = |v: bool| { let asked = &asked; move || { asked.set(asked.get() + 1); v } };
        assert!(!super::super::unset_default_by(true, flag(true)));
        assert_eq!(asked.get(), 0, "an explicit value must not ask the old core");
        // Unset: the flag is asked once and the default follows `default_native`.
        assert_eq!(super::super::unset_default_by(false, flag(true)), super::super::hostlife::default_native(true));
        assert_eq!(super::super::unset_default_by(false, flag(false)), false);
        assert_eq!(asked.get(), 2);
        // Source check: `selected()` goes through the lazy helper and no longer evaluates the flag as an argument.
        let src = include_str!("mod.rs").replace("\r\n", "\n");
        let at = src.find("pub fn selected() -> bool {").expect("selected()");
        let body = &src[at..src[at..].find("\n}\n").map_or(src.len(), |n| at + n)];
        assert!(body.contains("boot::noted_default_native(explicit)"), "{body}");
        assert!(!body.contains("exec::") && !body.contains("::player_install"), "{body}");
        assert!(!body.contains("player_install()"), "{body}");
    }

    /// The install kind is a layout fact, not the old core's flag: a checkout or a `--root` start is a development run (negative
    /// control), anything else a player's. The host's early choice follows it for an unset value and an explicit value wins.
    #[test]
    fn boot_install_kind_follows_the_layout_and_the_early_choice_follows_it() {
        assert!(install_by(false, false));
        assert!(!install_by(true, false), "a development checkout is not a player install");
        assert!(!install_by(false, true), "`--root` makes a development run");
        assert!(!install_by(true, true));
        // Explicit values decide alone whatever the install is.
        for player in [false, true] {
            assert!(native_before_log_by(Some("1"), player));
            for v in [Some("0"), Some(""), Some("11")] {
                assert!(!native_before_log_by(v, player), "{v:?} {player}");
            }
        }
        // Unset: a player install follows the cutover word (`default_native`), a development run is the old core's.
        assert_eq!(native_before_log_by(None, true), super::super::hostlife::default_native(true));
        assert!(!native_before_log_by(None, false));
        assert!(native_before_log_by(None, true), "G478 makes a player game native by default");
        assert!(!hosts_by(|| true, native_before_log_by(None, true)));
        assert!(hosts_by(|| true, native_before_log_by(None, false)), "a development run keeps its host");
        // An explicit value never takes the noted kind's default (`selected`); an install not noted is no player.
        assert!(!noted_default_native(true));
        if noted_install().is_none() {
            assert!(!noted_default_native(false));
        }
    }

    /// `main` notes the install kind before the host's choice and again from the parsed paths before the first read of `selected`
    /// (the old core's flag is set after both, at `default_on`), and the selector reads the noted kind.
    #[test]
    fn boot_install_kind_is_noted_before_the_host_and_the_first_selector_read() {
        let code: Vec<&str> = include_str!("../../main.rs").lines().filter(|l| !l.trim_start().starts_with("//")).collect();
        let at = |p: &str| code.iter().position(|l| l.contains(p)).unwrap_or_else(|| panic!("main.rs lost {p}"));
        let early = at("boot::note_install_early();");
        let parsed = at("boot::note_install(cfg.paths.layout != dsconfig::paths::Layout::Dev);");
        let host = at("boot::hosts(hosted::wants_host)");
        let first_read = at("Old::ParticleScan");
        let old_flag = at("gpu::exec::default_on();");
        assert!(early < host, "the early note must come before the host's choice");
        assert!(parsed < first_read && parsed > at("let mut cfg = parse_args(false);"), "the parsed note must come before the first read");
        assert!(old_flag > first_read, "the old flag is set after the first read, so the selector cannot rely on it");
        assert!(code.iter().filter(|l| l.contains("native_frame::boot::note_install")).count() == 2, "one early note and one parsed note");
        let src = include_str!("mod.rs").replace("\r\n", "\n");
        let sel = src.find("pub fn selected() -> bool {").expect("selected()");
        let body = &src[sel..src[sel..].find("\n}\n").map_or(src.len(), |n| sel + n)];
        assert!(body.contains("boot::noted_default_native(explicit)"), "{body}");
    }

    #[test]
    fn boot_native_services_ignore_reference_settings() {
        for legacy_setting in [None, Some("0"), Some("1")] {
            let native = native_before_log_by(Some("1"), false);
            let old = native_before_log_by(Some("0"), true);
            let wants_host = || legacy_setting != Some("0");
            assert!(!hosts_by(wants_host, native));
            assert_eq!(hosts_by(wants_host, old), wants_host());
            for service in Old::ALL {
                assert!(down_by(native, service));
                assert!(!down_by(old, service));
            }
            assert!(!uses_reference_specs(native, false));
            assert!(uses_reference_specs(old, false));
            assert!(uses_reference_specs(native, true));
        }
    }

    #[test]
    fn boot_reference_queue_diagnostics_are_inside_the_reference_route() {
        let gpu = include_str!("../mod.rs").replace("\r\n", "\n");
        let queue = gpu.split_once("fn queue(id: u32)").unwrap().1.split_once("\n}\n").unwrap().0;
        let reference = queue.split_once("if !native {").unwrap().1.split_once("\n    }\n    qs.push(q);").unwrap().0;
        for call in ["tune::rres_prefix()", "submission_prefix::arm()", "submission_prefix::register(", "obs::register_queue("] {
            assert!(reference.contains(call), "reference route lost {call}");
            assert_eq!(queue.matches(call).count(), 1, "{call} escaped the reference route");
        }
        assert!(queue.contains("fast_register(q);"));
    }

    #[test]
    fn boot_player_default_leaves_reference_preparation_on_its_original_route() {
        for flag in ["--prepare-play", "--precompile-all", "--pb-check", "--pipeline-test"] {
            assert!(reference_tool_argument(flag.as_ref()));
        }
        for flag in ["--headless", "--root", "--native-objects", "--help"] {
            assert!(!reference_tool_argument(flag.as_ref()));
        }
    }
}
