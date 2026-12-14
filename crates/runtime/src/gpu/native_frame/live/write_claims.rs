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
    /// None only for prepared inputs. Share a dynamic ticket across pieces.
    pub(super) lookup: Option<std::sync::Arc<super::super::resource::LookupTicket>>,
    pub(super) claim: Claim,
    pub(super) declaration: WriteDeclaration,
    pub(super) backing: Backing,
    pub(super) store: Store,
    pub(super) home_stamp: u64,
    pub(super) layer_stamp: Option<u64>,
}

impl RecordedWrite {
    /// Dynamic tickets survive the end of command buffer recording.
    pub(crate) fn lookup(&self) -> Option<&super::super::resource::LookupTicket> {
        self.lookup.as_deref()
    }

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

#[cfg(test)]
#[test]
fn stage1b_pending_lookup_holds_all_sibling_receipts() {
    use crate::gpu::native_frame::{
        compute::{At, GuestRange},
        issue::seam::{BufRef, RangeMark, Use},
        resource::*,
    };
    use ash::vk::{self, Handle};
    use std::sync::Arc;

    let op = Operation {
        at: At {
            queue: 0,
            submit: 3,
            packet: 4,
            seq: 5,
        },
        batch: Batch {
            timeline: Timeline::Queue(0),
            value: 1,
        },
        recording: 1,
        ordinal: 2,
    };
    let ticket = LookupTicket {
        consumer: op,
        resolver: Operation { ordinal: 1, ..op },
        generation: 1,
        required: 1,
        tables: Arc::from([]),
    };
    let record = |id: u32, lookup| {
        let bytes = GuestRange {
            base: 64 + 4 * u64::from(id),
            len: 4,
        };
        let region = Region {
            resource: Resource::Buffer(BufRef {
                buffer: vk::Buffer::from_raw(1),
                offset: bytes.base,
                len: 4,
            }),
            bytes,
            rect: None,
            z: None,
            samples: None,
        };
        RecordedWrite {
            claim: Claim(u64::from(id)),
            lookup,
            declaration: WriteDeclaration {
                op,
                output: id,
                usage: Use::Write,
                reach: region,
                load: Coverage::None,
                overwrite: Coverage::Whole,
            },
            backing: Backing {
                allocation: 1,
                storage: Storage::Owned {
                    bytes,
                    offset: bytes.base,
                    lifetime: 1,
                },
                mark: RangeMark {
                    touched: 1,
                    image: 1,
                    cp: 1,
                    map: 1,
                    copies: 1,
                },
                watch: 1,
            },
            store: Store {
                region,
                overwrite: Coverage::Whole,
                content: Content::Plain,
                origin: None,
            },
            home_stamp: 1,
            layer_stamp: None,
        }
    };
    let mut writes = vec![record(1, None), record(2, Some(Arc::new(ticket.clone())))];
    let mut result = LookupResult {
        ticket,
        validity: LookupValidity::Pending,
    };
    assert_eq!(
        VerifiedWrites::check(&mut writes, |_| Ok(&result)).err(),
        Some("lookup_pending")
    );
    assert_eq!(writes.len(), 2);
    result.validity = LookupValidity::Valid { resolved: 1 };
    let checked = VerifiedWrites::check(&mut writes, |_| Ok(&result)).unwrap();
    assert_eq!(checked.pieces().len(), 2);
    assert_eq!(checked.drain().count(), 2);
    assert!(writes.is_empty());
}
