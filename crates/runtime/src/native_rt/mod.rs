//! The native renderer's side of the runtime (the native line,
//! docs/NATIVE.md; its parts in crates/native). Only what needs the
//! running title lives here: the hooks that see its submissions and
//! resources, and the in-game checks.
//!
//! - [`shadow`]: `DS_NATIVE_SHADOW=1`: the native front end walks every
//!   submission beside the translated renderer (packets, programs, the
//!   command records from live guest memory, identities counted) without
//!   executing anything, and reports its CPU cost a command and its coverage.

pub mod shadow;
