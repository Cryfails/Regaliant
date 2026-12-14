//! B owns receipt creation. Implement resource::WriteClaims here for
//! SpineRecorder. Mint a Claim only for a tracked declaration. Compare the
//! command buffer, recording, batch, view, backing and actual operation
//! before converting an active reservation into a RecordedWrite. Invalidate
//! old tickets on cancellation or split. Other packages can inspect a record
//! but cannot construct, edit or clone one to publish an unissued command.

use super::super::resource::{Backing, Store, WriteDeclaration};

/// Opaque reservation key. B assigns unique keys across queues and batches.
/// Holding a key conveys no read authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Claim(pub(super) u64);

/// One actual piece of an issued operation. Preserve both stamps for
/// Arena::ordered_cell_clip. A partial result cannot stand for the whole
/// declaration. A drains each transaction exactly once on publication.
#[derive(Debug)]
pub(crate) struct RecordedWrite {
    pub(super) claim: Claim,
    pub(super) declaration: WriteDeclaration,
    pub(super) backing: Backing,
    pub(super) store: Store,
    pub(super) home_stamp: u64,
    pub(super) layer_stamp: Option<u64>,
}

impl RecordedWrite {
    /// The output's original ticket. Multiple pieces can share one ticket.
    pub(crate) fn claim(&self) -> Claim {
        self.claim
    }
    /// The recording, output identity, required loads and possible reach.
    pub(crate) fn declaration(&self) -> &WriteDeclaration {
        &self.declaration
    }
    /// Physical piece and CPU evidence checked at recording.
    pub(crate) fn backing(&self) -> Backing {
        self.backing
    }
    /// Actual effect, including coverage and any source version.
    pub(crate) fn store(&self) -> &Store {
        &self.store
    }
    /// Home stamp and optional image-layer stamp, never queue order.
    pub(crate) fn stamps(&self) -> (u64, Option<u64>) {
        (self.home_stamp, self.layer_stamp)
    }
}
