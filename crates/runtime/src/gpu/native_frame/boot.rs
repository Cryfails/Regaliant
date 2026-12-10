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
