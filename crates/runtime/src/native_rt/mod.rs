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

pub mod compare;
pub mod draws;
pub mod exec;
pub mod images;
pub mod imports;
pub mod livecheck;
pub mod present;
pub mod ww;
pub mod shadow;
pub mod prep;
