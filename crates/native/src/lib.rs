//! The native renderer's parts (docs/NATIVE.md, docs/NATIVE-DESIGN.md).
//!
//! - [`shaderlib`]: the game's shader library, the Bluepoint `.csdr` bundles
//!   read whole (their programs and the Agc shader objects that describe
//!   them).
//! - [`survey`]: every program's binding interface, as the native program
//!   compiler (N3) must serve it.
//! - [`compile`]: the program compiler's first form (N3 v0): every program
//!   translated once for the native binding model.
//! - [`gpu`]: the native GPU layer's first form (N1): the device, the
//!   bindless heap, buffers by device address, pipelines from native modules.
//! - [`record`]: a command's SGPR data written by its program's plan (N4's
//!   per-command work); [`guards`]: the images a program reads only under a
//!   flag of its data, which a record leaves out when the flag is off.
//! - [`pm4`]: N4's command processor front: PM4 packets into register state
//!   and commands.
//! - [`capture`]: main's frame captures read back (commands, their reads,
//!   guest memory rebuilt from them).
//! - [`check`]: execution checks of native modules against the reference
//!   interpreter on synthetic memory.
//! - [`exec`]: the executor's GPU side (N4 on N1): the mirror, the record
//!   ring, uploads, dispatches and the CP's writes, fills and copies.
//! - [`pbin`]: VK_KHR_pipeline_binary's structures and commands (the
//!   driver's own cache turned off for the pipeline store; the store bench's
//!   binaries).
//! - [`store`]: the pipeline store, a file of the driver's cache data a
//!   pipeline (NATIVE-DESIGN.md 9 step 3).
//! - [`upscale`]: native's upscalers, each vendor's SDK through its C
//!   interface, and native's own kernels around them (NATIVE-UPSCALERS.md).

pub mod addrbook;
pub mod capture;
pub mod check;
pub mod compile;
pub mod crashguard;
pub mod exec;
pub mod gpu;
pub mod guards;
pub mod pbin;
pub mod pm4;
pub mod record;
pub mod shaderlib;
pub mod store;
pub mod survey;
pub mod upscale;

/// The game's folder as this checkout names it (`local-data/game.txt`, the
/// first line), searched from `start` upwards.
pub fn game_dir_from(start: &std::path::Path) -> Option<std::path::PathBuf> {
    let mut d = Some(start);
    while let Some(dir) = d {
        let f = dir.join("local-data").join("game.txt");
        if let Ok(s) = std::fs::read_to_string(&f) {
            let line = s.lines().next().unwrap_or("").trim();
            if !line.is_empty() {
                return Some(std::path::PathBuf::from(line));
            }
        }
        d = dir.parent();
    }
    None
}
