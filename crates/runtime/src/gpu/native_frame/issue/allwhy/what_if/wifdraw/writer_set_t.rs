//! Executed-writer evidence (T) for draw.refused_writer_set (piece fixm3b1b).
//! The command-ordered writer ledger decides whether a refused writer is in a
//! draw read's set (`writer_range_predicate` over `Unrun::covers`). The same
//! read is asked of the replay's one executed-write log at the draw's read
//! position: the refused notes over its bytes are the refusal delta in the
//! read set (writer occurrence, bytes and epoch); with none, every byte's one
//! known executed producer is the input. Candidates give the named refusal
//! `writer_ambiguous`, no record gives `writer_unrecorded`, and a refused note
//! with no command (a CP operation the walk did not record) gives
//! `writer_owner_unrecorded`. A refusal makes no witness; the native decision
//! still runs on the ledger alone.
use super::super::super::WriterView;
use super::super::super::writer_log::{Attribution, ReadVersion, Resource, Unrecorded, WriteVersion, WriterOwner};
use super::{At, GuestRange, Visit};
use rdna::seal::{Input, Occurrence, Provenance, RowKey, Run, WriterInput};

pub(in crate::gpu::native_frame) const REFUSED_WRITER_SET: RowKey<'static> = RowKey {
    family: "wifdraw",
    owner: "draw.rs::draw_with",
    check: "draw.refused_writer_set",
    part: "route/occurrence",
    prerequisite: "canonical refusal delta; buffer and image spans, writer occurrence and epoch",
};
pub(in crate::gpu::native_frame) const SCENARIO: &str = "ordered_refusal_delta";
/// A refused note with a named command lies over the read: the ledger's blocked arm.
pub(in crate::gpu::native_frame) const REFUSED_CLASS: &str = "refused_writer_in_read";
/// Only executed writes, each byte with one known producer: the ledger's readable arm.
pub(in crate::gpu::native_frame) const EXECUTED_CLASS: &str = "executed_writers_only";
/// The writer-range decision's own occurrence and specialization: a related
/// input must describe the same native operation.
const SPECIALIZATION: &str = "ordered_guest_writer";

/// The T input of one read, or the named attribution refusal.
pub(in crate::gpu::native_frame) fn refused_set_input(
    view: &WriterView, range: GuestRange, at: At, run: Run,
) -> Result<Input, &'static str> {
    let end = range.base.checked_add(range.len).filter(|end| *end > range.base).ok_or("writer_unrecorded")?;
    let prefix = view.prefix().ok_or("writer_unrecorded")?;
    let mut refused = Vec::new();
    let mut known = Vec::new();
    let mut unowned = false;
    let mut refusal = None;
    view.visit_attribution(range.base..end, ReadVersion::Ordered(Resource::Buffer), |piece| {
        let input = |owner: WriterOwner, version: WriteVersion| WriterInput {
            writer: Occurrence { command: owner.at.cmd(), version: version.position, generation: version.frame },
            bytes: piece.bytes.clone(),
            fence_epoch: version.frame,
            run,
        };
        // Every refused note over these bytes, oldest first: the delta the ledger holds for them.
        for note in piece.refused {
            match note.owner {
                Some(owner) => refused.push(input(owner, note.version)),
                None => unowned = true,
            }
        }
        match piece.result {
            Attribution::Known(owner, version) => known.push(input(owner, version)),
            Attribution::Candidates { .. } => {
                refusal = Some("writer_ambiguous");
            }
            Attribution::Unrecorded(_) => {
                refusal.get_or_insert("writer_unrecorded");
            }
        }
    }).map_err(Unrecorded::reason)?;
    let (class, operands) = if unowned {
        return Err("writer_owner_unrecorded");
    } else if !refused.is_empty() {
        (REFUSED_CLASS, refused)
    } else if let Some(refusal) = refusal {
        return Err(refusal);
    } else {
        (EXECUTED_CLASS, known)
    };
    if operands.is_empty() {
        return Err("writer_unrecorded");
    }
    Ok(Input {
        row: REFUSED_WRITER_SET,
        scenario: SCENARIO,
        class,
        occurrence: Occurrence { command: at.cmd(), version: at.seq, generation: 0 },
        run,
        provenance: Provenance::OrderedWriters { frame: prefix.frame(), read_position: prefix.read_position(), operands },
        device_offer: 0,
        specialization: SPECIALIZATION,
    })
}

impl Visit<'_> {
    /// The related T input of a buffer-like writer-range decision of this command, asked of the command's held
    /// executed-write view. `None` when the scope seals nothing, holds no view, or the log gives a named refusal.
    pub(in crate::gpu::native_frame) fn refused_set_related(&self, range: GuestRange) -> Option<Input> {
        let run = self.scope.sealed_run?;
        let view = self.scope.attachment_writers.as_ref()?;
        refused_set_input(view, range, self.at, run).ok()
    }
}
