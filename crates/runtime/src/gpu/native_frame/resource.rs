//! Shared native resource contracts. Import from `native_frame::resource`.
//!
//! A keeps ONE history in the image store across queue calls and flips.
//! B's recorder tickets, J's timelines and H's map snapshots are evidence
//! for that history. None is independently a source of readable contents.
//! The replay writer log is diagnostic only.
//!
//! 1. L supplies the real At. G/I split outputs by aspect, level and uniform
//!    coverage. B gathers H's resident runs through ImageStore::with_aliases
//!    and declares and reserves each through Recorder::write_claims.
//!    Ask J for order before holding the store lock. A split needs fresh claims.
//! 2. After recording, B gathers H's cuts with with_aliases and passes
//!    the cuts and actual pieces to A in one transaction via
//!    ImageStore::with_history. Cancel unused tickets. Record a skipped or
//!    possible destination separately, even on a failed reservation.
//! 3. C/D/E/F/G/I/M inspect exact pieces under the same lock. Copy out only
//!    needed version ids and bindings. Release the lock to wait or record,
//!    then revalidate every source before committing. A failed second source
//!    publishes nothing. Keep scratch and replaced images pinned until retire.
//! 4. I supplies unresolved stores. B and J use the same visibility decision
//!    for CPU and GPU. Only completion and publication release a CPU effect.
//!
//! Implement traits in the owning package files, leaving these signatures
//! shared. Errors are stable refusal names. Propagate them through the normal
//! hole/stop path. Never synthesize data, retry as success or drop a blocker.
//! Common reads borrow the indexed pieces. No per-frame scan, host readback,
//! device-wide wait or validation log belongs in this contract.

#![allow(dead_code)]

pub(crate) use super::images::version::*;
pub(crate) use super::live::write_claims::{Claim, RecordedWrite};
mod boundary;
mod conversion;
mod device;
mod lookup;
mod memory;
#[allow(unused_imports)] // N, K, L, P, S and V implement these interfaces.
pub(crate) use boundary::*;
pub(crate) use conversion::*;
pub(crate) use device::*;
pub(crate) use lookup::*;
#[allow(unused_imports)] // O supplies the service to A, B, E and J.
pub(crate) use memory::*;
pub use device::DeviceNeeds;
mod order;
mod plans;
mod visibility;
mod writes;
pub(crate) use order::*;
pub(crate) use plans::*;
pub(crate) use visibility::*;
pub(crate) use writes::*;

#[cfg(test)]
mod fixtures;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod stage1b_tests;
