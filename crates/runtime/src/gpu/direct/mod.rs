//! Static shadow walk preparation and recording for native pass.
#![allow(dead_code)] // C3 supplies the live entry point.

pub(in crate::gpu::native_pass) mod derive;
pub(in crate::gpu::native_pass) mod record;
#[cfg(test)]
mod record_tests;
