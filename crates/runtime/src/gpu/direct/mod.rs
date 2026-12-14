//! Static shadow walk preparation and recording for native pass.
#![allow(dead_code)] // C3 supplies the live entry point.

pub(crate) mod capture;
pub(crate) mod store_id;
pub(crate) mod store;
pub(crate) mod store_client;
pub(in crate::gpu::native_pass) mod derive;
pub(in crate::gpu::native_pass) mod record;
pub(in crate::gpu::native_pass) mod members;
pub(in crate::gpu) mod part;
pub(in crate::gpu) mod span;
pub(in crate::gpu::native_pass) mod plan;
pub(in crate::gpu::native_pass) mod preset;
pub(in crate::gpu) mod device;
pub(in crate::gpu) mod shaders;
pub(in crate::gpu) mod walk;
pub(in crate::gpu::native_pass) mod walk_live;
pub(in crate::gpu::native_pass) mod bridge;
pub(in crate::gpu) mod native_order;
pub(in crate::gpu::native_pass) mod bindings;
// Native resource ownership has no dependency on the old guest-memory mirror.
#[path = "resident.rs"]
pub(in crate::gpu::native_pass) mod live_resources;
pub(in crate::gpu::native_pass) mod depth_slots;
pub(in crate::gpu) mod ring;
pub(in crate::gpu) mod sgpr_witness;
pub(in crate::gpu) mod counts;
pub(in crate::gpu) mod work;
mod draw;
mod emit;
#[cfg(test)]
mod record_tests;
#[cfg(test)]
mod walk_tests;
#[cfg(test)]
pub(crate) use walk_tests::{alloc_tick, count_allocations};
