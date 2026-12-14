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

/// A game clear recognized by E. Metadata is still checked through E's
/// ContentState, with A's receipts, H's runs, O's snapshots and J's order.
pub(crate) struct LifetimeClearEvidence<'a> {
    pub value: ClearValue,
    pub metadata: &'a dyn ContentState,
}

pub(crate) struct LifetimeClear {
    value: ClearValue,
    target: ImageId,
    plane: super::compute::GuestRange,
    levels: usize,
    layers: u32,
    pub metadata: Vec<VersionId>,
}

impl LifetimeClear {
    pub(crate) fn from_ordered(
        target: ImageId,
        requested: &ImageLayout,
        request: super::metaclear::TextureClearRequest,
        decision: ViewDecision,
        clear: &super::metaclear::LifetimeClear,
    ) -> Result<Self, &'static str> {
        let value = clear.value_for(request, decision)?;
        if requested.plane != request.plane || requested.format != request.format
            || requested.aspect != ash::vk::ImageAspectFlags::COLOR
            || requested.metadata.as_ref() != [request.metadata_bytes]
        {
            return Err("resource_new_lifetime_clear_unproven");
        }
        Ok(Self {
            value, target, plane: requested.plane, levels: requested.layout.mips.len(),
            layers: requested.layers, metadata: clear.inputs().sources.to_vec(),
        })
    }

    pub(crate) fn prove(
        decision: ViewDecision, target: ImageId, requested: &ImageLayout, evidence: Option<LifetimeClearEvidence<'_>>,
        access: Access,
    ) -> Result<Self, &'static str> {
        use ash::vk;
        if decision != ViewDecision::NewLifetime {
            return Err("resource_clear_lifetime_unchanged");
        }
        let evidence = evidence.ok_or("resource_new_lifetime_clear_missing")?;
        if requested.aspect != vk::ImageAspectFlags::COLOR
            || !matches!(evidence.value, ClearValue::Color { format, .. } if format == requested.format)
            || requested.metadata.is_empty()
        {
            return Err("resource_new_lifetime_clear_unproven");
        }
        let metadata = requested.metadata.iter().map(|&bytes| evidence.metadata.metadata(bytes, access))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            value: evidence.value, target, plane: requested.plane, levels: requested.layout.mips.len(),
            layers: requested.layers, metadata,
        })
    }

    /// E binds the new image after proof and C records its exact native clear.
    /// The caller publishes the actual stores through B only after recording.
    pub(crate) fn record(
        &self, rec: &mut dyn super::issue::seam::Recorder, destination: Region,
    ) -> Result<Store, &'static str> {
        self.record_in(rec, destination, None)
    }

    pub(crate) fn record_in(
        &self, rec: &mut dyn super::issue::seam::Recorder, destination: Region,
        recording: Option<(ash::vk::CommandBuffer, u64)>,
    ) -> Result<Store, &'static str> {
        let Resource::Image { id, span, .. } = destination.resource else {
            return Err("resource_new_lifetime_clear_destination_changed");
        };
        if id != self.target || destination.bytes.base < self.plane.base
            || checked_end(destination.bytes)? > checked_end(self.plane)?
            || span.lo as usize >= self.levels
            || span.first.checked_add(span.count).is_none_or(|end| end > self.layers)
        {
            return Err("resource_new_lifetime_clear_destination_changed");
        }
        super::metaclear::record_color_in(rec, destination, self.value, recording)
    }
}

#[cfg(test)]
pub(super) mod fixtures;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod stage1b_tests;
