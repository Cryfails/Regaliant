//! The native renderer's side of the runtime (the native line,
//! docs/NATIVE.md; its parts in crates/native). Only what needs the
//! running title lives here: the hooks that see its submissions and
//! resources, and the in-game checks.
//!
//! - [`shadow`]: `DS_NATIVE_SHADOW=1`: the native front end walks every
//!   submission beside the translated renderer (packets, programs, the
//!   command records from live guest memory, identities counted) without
//!   executing anything, and reports its CPU cost a command and its coverage.
//! - [`livecheck`]: `DS_NATIVE_LIVECHECK=1` with the shadow: compute programs'
//!   first dispatches run on copies of their live inputs, native module
//!   against the reference interpreter.
//! - [`exec`]: `DS_NATIVE_EXEC=verify` with the shadow: the native executor
//!   runs the frame's compute work beside the translated renderer, checked
//!   against its results at held frame ends; [`images`] its images, views
//!   and samplers (stage 2: filled from main's image cache).

pub mod cmdcheck;
pub mod compare;
pub mod draws;
pub mod exec;
pub mod images;
pub mod importgate;
pub mod imports;
pub mod livecheck;
pub mod present;
pub mod ww;
pub mod shadow;
pub mod tex;
pub mod upscale;
pub mod dlss_check;
pub mod framegen;
pub mod fsrfg;
pub mod prep;
pub mod libprep;
pub mod watch;
pub mod hold;

/// Native runs on its own (NATIVE-DESIGN.md 7o; the user's direction of 2026-12-04 night): alone
/// mode drawing every frame with its own textures (`tex::on`), so from the game's commands to the
/// screen nothing of main's renderer runs. Main's Vulkan device is never made (and with it its
/// mirror, its page table, front end 2 and their self-tests: `gpu::exec::enabled` is false), the
/// executor's pictures are shown through its own device's swapchain (`present`), and the memory
/// system's announcements (file reads into guest memory, mapping changes) reach native's own
/// write tracking (`watch`) instead of main's caches. `DS_NATIVE_MAIN_TEX=1` keeps main's parts
/// (the old way, for an A/B).
/// The executor's device's video memory budget (`perfhud`'s video memory).
pub static BUDGET: std::sync::OnceLock<::native::gpu::Budget> = std::sync::OnceLock::new();

/// This process's use of the executor's device's largest device-local heap and the heap's size,
/// bytes (None before the device or without VK_EXT_memory_budget).
pub fn local_heap_use() -> Option<(u64, u64)> {
    BUDGET.get()?.device_and_size()
}

pub fn own() -> bool {
    tex::on()
}

/// The folder of the native line's caches (the pipeline store, the translations, the kept variants
/// and the pipeline cache's file): `DS_NATIVE_CACHE_DIR` for a test (a new player's caches apart
/// from the line's; a relative path is under the runtime's cache folder), else the shaders folder
/// (a player's: where the launcher keeps prepared shaders and moves them with Move to another
/// folder; a checkout's: its cache folder, as before 2026-12-10).
/// The game's code folder (the runtime's `Config::code_dir`), where its executable is: play reads
/// the executable's own shaders from it (`shadow::exe_hashes`).
pub static CODE_DIR: std::sync::OnceLock<String> = std::sync::OnceLock::new();

pub fn native_cache() -> std::path::PathBuf {
    let base = crate::paths().cache.clone();
    match std::env::var_os("DS_NATIVE_CACHE_DIR").filter(|d| !d.is_empty()).map(std::path::PathBuf::from) {
        Some(d) if d.is_absolute() => d,
        Some(d) => base.join(d),
        None => crate::paths().shaders(),
    }
}
