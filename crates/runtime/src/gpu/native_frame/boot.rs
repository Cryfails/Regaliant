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

use std::sync::atomic::{AtomicU8, Ordering};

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
}

impl Old {
    pub const ALL: [Old; 5] = [Old::PipelineCache, Old::StartupPreload, Old::Resident, Old::FrontEnd2, Old::Precompile];

    /// The log line when a native boot leaves it down (named: what, and what stands in for it).
    pub fn line(self) -> &'static str {
        match self {
            Old::PipelineCache => "native_boot: the old pipeline cache (pcache) is not opened: DS_NATIVE_FRAME=1 loads the native store instead and compiles nothing in play",
            Old::StartupPreload => "native_boot: the startup pipeline preload does not run: DS_NATIVE_FRAME=1 loads the native store instead",
            Old::Resident => "native_boot: the resident mirror (the old core's mirror start-up) is not started: DS_NATIVE_FRAME=1 uses the game's memory in place",
            Old::FrontEnd2 => "native_boot: front end 2 (the old core's front end 2 start-up) is not started: DS_NATIVE_FRAME=1 arms no pages (write-watch is a counted probe only, DS_LIVE_WW_PROBE=1, off by default)",
            Old::Precompile => "native_boot: the old pipeline precompile threads (gpu::precompile) do not start: DS_NATIVE_FRAME=1 loads the native store instead and makes no pipeline in play",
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
    crate::fatal_exit(crate::EXIT_LIVE_BOOT, "live engine: the store did not load")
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

    /// The worker's install result: an Err stops the boot before the reader loop (a source check of the start site, as
    /// `native_boot_reaches_no_old_machinery` does for the old machinery's gates).
    #[test]
    fn boot_worker_stops_on_an_install_error_before_its_loop() {
        let src = include_str!("mod.rs");
        let at = src.find("live consumers not installed: {e}").expect("the install error arm");
        let arm = &src[at..src[at..].find("loop {").map_or(src.len(), |n| at + n)];
        assert!(arm.contains("boot::install_failure_stops(live::game_host())") && arm.contains("boot::stop_boot("), "{arm}");
    }
}
