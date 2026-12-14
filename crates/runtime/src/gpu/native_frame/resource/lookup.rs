//! T publishes immutable batches of changed entries. I pins only the
//! versions actually referenced. J orders each producer before the lookup,
//! including descriptor copies. W validates the result before B publishes.
//! A flip or a zero failure count in a diagnostic ring proves nothing.

use super::super::bindless::{Key, Value};
use super::{Access, Batch, Dependency, Input, Operation, QueueOrder, SamplerPair, VersionId};
use std::sync::Arc;

/// owner.at identifies the submission. owner.batch is its exact completion
/// timeline and value. Generation never wraps or recycles on replacement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TableVersion {
    pub table: u64,
    pub generation: u64,
    pub owner: Operation,
}

impl TableVersion {
    pub(crate) fn dependency(
        self,
        reader: Access,
        order: &dyn QueueOrder,
    ) -> Result<Dependency, super::super::submit::Stop> {
        order.dependency(self.owner, reader)
    }
}

pub(crate) enum TableChange {
    View { key: Key, value: Value, source: VersionId },
    Samplers(SamplerPair),
    RemoveView(Key),
    RemoveSamplers { ordinary: Key, comparison: Key },
}

/// I supplies S's existing lodfeed ABI from the selected image and
/// sampler. The image word encodes bank, level range and fractional
/// minimum. Use the actual sampler information and border mapping.
/// A missing counted resource taints the interval, never a zero report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SamplingFeedback {
    pub image: TableVersion,
    pub sampler: TableVersion,
    pub image_info: u32,
    pub sampler_info: [u32; 4],
}

/// T keeps the old backing, views and both sampler forms until the owner
/// and ALL pinned readers complete. A pending list cannot be stolen by
/// the first queue to flush. On a split, I reacquires and checks all edges.
pub(crate) trait DescriptorTables {
    fn publish_changes(&mut self, owner: Operation, changes: &[TableChange]) -> Result<TableVersion, &'static str>;
    fn pin(&mut self, key: Key, version: TableVersion, until: Batch) -> Result<(), &'static str>;
    fn completed(&mut self, signal: Batch) -> Result<(), &'static str>;
}

/// Identifies the exact bounded work, including a fresh result slot
/// generation on reuse. Keep versions in binding order. The list may
/// be empty for device buffer addresses resolved without a table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LookupTicket {
    pub consumer: Operation,
    pub resolver: Operation,
    pub generation: u64,
    pub required: u32,
    pub tables: Arc<[TableVersion]>,
}

/// I records prepared bindings only with complete pre-issue proof. For
/// dynamic selections W predicates the actual work on GPU validity. Keep
/// reservations blocked until ordered evidence exists for EVERY lookup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum BindingProof {
    Prepared(Operation),
    Dynamic(LookupTicket),
}

#[derive(Debug)]
#[must_use]
pub(crate) enum LookupValidity {
    Pending,
    Failed {
        binding: u32,
        dependency: Input,
        why: &'static str,
    },
    Valid {
        resolved: u32,
    },
}

#[derive(Debug)]
pub(crate) struct LookupResult {
    pub ticket: LookupTicket,
    pub validity: LookupValidity,
}

pub(crate) trait LookupValidation {
    /// I supplies the original inputs, W records validation and the
    /// bounded indirect guard. Refuse overflow or unbounded execution.
    fn guard(
        &mut self,
        consumer: Operation,
        inputs: &[Input],
        tables: &[TableVersion],
    ) -> Result<LookupTicket, &'static str>;
    /// W reports only ordered device evidence. Missing, truncated or
    /// overwritten results cannot become Valid. Preserve failed inputs
    /// in B's blockers for later CPU and GPU consumers across flips.
    fn result(&self, ticket: &LookupTicket) -> Result<&LookupResult, &'static str>;
}

impl LookupValidation for LookupResult {
    fn guard(
        &mut self,
        _: Operation,
        _: &[Input],
        _: &[TableVersion],
    ) -> Result<LookupTicket, &'static str> {
        Err("lookup_guard_unavailable")
    }

    fn result(&self, ticket: &LookupTicket) -> Result<&LookupResult, &'static str> {
        if &self.ticket == ticket {
            Ok(self)
        } else {
            Err("lookup_ticket_mismatch")
        }
    }
}

/// B checks this for every recorded piece. J requires the same permit
/// for CPU effects plus actual completion. No allocation for static work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PublicationPermit(Operation);

impl BindingProof {
    /// On error leave every output protected and the original dependency
    /// intact. A stale success must never authorize a retried command.
    pub(crate) fn permit(&self, result: Option<&LookupResult>) -> Result<PublicationPermit, &'static str> {
        match self {
            Self::Dynamic(ticket) => ticket.permit(result),
            Self::Prepared(op) if result.is_none() && op.batch.value != 0 => Ok(PublicationPermit(*op)),
            Self::Prepared(_) => Err("lookup_unexpected_result"),
        }
    }
}

impl LookupTicket {
    fn permit(&self, result: Option<&LookupResult>) -> Result<PublicationPermit, &'static str> {
        let ticket = self;
        let result = result.ok_or("lookup_pending")?;
        if ticket != &result.ticket
            || ticket.generation == 0
            || ticket.required == 0
            || ticket.consumer.batch.value == 0
            || ticket.resolver.batch.value == 0
            || ticket
                .tables
                .iter()
                .any(|v| v.generation == 0 || v.owner.batch.value == 0)
        {
            return Err("lookup_stale_or_invalid");
        }
        match &result.validity {
            LookupValidity::Pending => Err("lookup_pending"),
            LookupValidity::Failed { why, .. } => Err(*why),
            LookupValidity::Valid { resolved } if *resolved == ticket.required => {
                Ok(PublicationPermit(ticket.consumer))
            }
            LookupValidity::Valid { .. } => Err("lookup_incomplete"),
        }
    }
}

impl PublicationPermit {
    pub(crate) fn check(self, consumer: Operation) -> Result<(), &'static str> {
        if self.0 == consumer {
            Ok(())
        } else {
            Err("lookup_wrong_consumer")
        }
    }
}

/// The only input to A's GPU publication. B checks completed evidence
/// outside the store lock. No waits, mutation or partial draining here.
/// Preserve any failed lookup in the blocker index before releasing pins.
/// A revalidates the map and all receipts under lock before draining.
pub(crate) struct VerifiedWrites<'a>(&'a mut Vec<super::RecordedWrite>);

impl<'a> VerifiedWrites<'a> {
    /// Fetch the unique result by ticket from W's index. Never scan a
    /// queue or its diagnostic ring for each output. Static paths need none.
    pub(crate) fn check<'r>(
        writes: &'a mut Vec<super::RecordedWrite>,
        mut result: impl FnMut(&LookupTicket) -> Result<&'r LookupResult, &'static str>,
    ) -> Result<Self, &'static str> {
        if writes.is_empty() {
            return Err("publication_empty");
        }
        for write in writes.iter() {
            let op = write.declaration().op;
            if let Some(ticket) = write.lookup() {
                ticket.permit(Some(result(ticket)?))?.check(op)?;
            } else {
                BindingProof::Prepared(op).permit(None)?.check(op)?;
            }
        }
        Ok(Self(writes))
    }

    pub(crate) fn pieces(&self) -> &[super::RecordedWrite] {
        self.0
    }

    pub(crate) fn drain(self) -> std::vec::Drain<'a, super::RecordedWrite> {
        self.0.drain(..)
    }
}
