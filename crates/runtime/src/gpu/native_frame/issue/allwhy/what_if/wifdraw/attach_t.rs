//! Executed-writer evidence (T) for the attachment rows. An attachment is an
//! image, so its producer is asked of the replay's one executed-write log at
//! the consumer's read position, for the attachment's own guest bytes and
//! resident subresource. Known gives the exact writer. Candidates give the
//! named refusal `writer_ambiguous`, and no recorded writer gives
//! `writer_unrecorded`. A refusal makes no witness; the consumer's native
//! decision still runs on its own books.
use super::super::super::WriterView;
use super::super::super::writer_log::{Attribution, ReadVersion, Unrecorded, WriteVersion, WriterOwner};
use super::Scope;
use crate::gpu::native_frame::issue::seam::Unrun;
use rdna::seal::{Evaluation, Input, Occurrence, On, Provenance, RowKey, Run};
use std::ops::Range;

pub(in crate::gpu::native_frame) const CARRIED_COVER: RowKey<'static> = RowKey {
    family: "wifdraw",
    owner: "images/attachment.rs::keeps_cover",
    check: "draw.attachment.carried_cover",
    part: "route/occurrence",
    prerequisite: "prior active or parked cover cell; frame-start changed blocks, writer spans and pending color store",
};
pub(in crate::gpu::native_frame) const CARRIED_SCENARIO: &str = "executed_previous_writer";
pub(in crate::gpu::native_frame) const CARRIED_CLASS: &str = "retained_color_cell";

/// One version over the whole read, from the held view's prefix. The view of
/// the frame that ended holds every write before the next frame's start, so
/// the latest covering write of each byte is its producer there.
pub(in crate::gpu::native_frame) fn image_writer(
    view: &WriterView, bytes: Range<u64>, read: ReadVersion,
) -> Result<(WriterOwner, WriteVersion, u64), &'static str> {
    let prefix = view.prefix().ok_or("writer_unrecorded")?;
    if bytes.is_empty() {
        return Err("writer_unrecorded");
    }
    let mut result = None;
    let (mut unrecorded, mut ambiguous, mut fragmented) = (false, false, false);
    view.visit_attribution(bytes, read, |piece| match piece.result {
        Attribution::Known(owner, version) => {
            if let Some(previous) = result.replace((owner, version)) {
                fragmented |= previous != (owner, version);
            }
        }
        Attribution::Candidates { .. } => ambiguous = true,
        Attribution::Unrecorded(_) => unrecorded = true,
    }).map_err(Unrecorded::reason)?;
    if ambiguous {
        return Err("writer_ambiguous");
    }
    if unrecorded {
        return Err("writer_unrecorded");
    }
    if fragmented {
        return Err("writer_multiple_versions");
    }
    let (owner, version) = result.ok_or("writer_unrecorded")?;
    Ok((owner, version, prefix.read_position()))
}

/// The input of a carried cover decision whose cell bytes have one known
/// producer in the frame that ended. Frame start is no command.
pub(in crate::gpu::native_frame) fn carried_cover_input(
    view: &WriterView, bytes: Range<u64>, read: ReadVersion, run: Run,
) -> Result<Input, &'static str> {
    let (owner, version, read_position) = image_writer(view, bytes.clone(), read)?;
    Ok(Input {
        row: CARRIED_COVER,
        scenario: CARRIED_SCENARIO,
        class: CARRIED_CLASS,
        occurrence: Occurrence { command: Unrun::NO_CMD, version: read_position, generation: version.frame },
        run,
        provenance: Provenance::OrderedImageWriter {
            writer: Occurrence { command: owner.at.cmd(), version: version.position, generation: version.frame },
            bytes,
            read_position,
        },
        device_offer: 0,
        specialization: "carried_cover",
    })
}

/// `Ok(None)` when the scope seals nothing. `Err` is the named attribution refusal.
pub(in crate::gpu::native_frame) fn carried_cover_evaluation<'a>(
    scope: &'a mut Scope, view: &WriterView, bytes: Range<u64>, read: ReadVersion,
) -> Result<Option<Evaluation<'a, On>>, &'static str> {
    let Some(run) = scope.sealed_run else { return Ok(None) };
    let input = carried_cover_input(view, bytes, read, run)?;
    Ok(Some(Evaluation::begin(&mut scope.sealed, || input)))
}

pub(in crate::gpu::native_frame) const ATTACHMENT_SCENARIO: &str = "ordered_attachment_writer";
pub(in crate::gpu::native_frame) const ATTACHMENT_CLASS: &str = "attachment_cells";

/// The known producer of every cell a LOAD reads, as one operand.
#[derive(Clone, Debug)]
pub(in crate::gpu::native_frame) struct AttachmentWriter {
    pub provenance: Provenance,
    pub generation: u64,
}

/// Every cell must have the same producer and contiguous bytes; otherwise the read is no single operand.
pub(in crate::gpu::native_frame) fn attachment_writer(
    view: &WriterView, cells: &[(Range<u64>, ReadVersion)],
) -> Result<AttachmentWriter, &'static str> {
    let mut held: Option<(WriterOwner, WriteVersion, u64, Range<u64>)> = None;
    for (bytes, read) in cells {
        let (owner, version, read_position) = image_writer(view, bytes.clone(), *read)?;
        match &mut held {
            None => held = Some((owner, version, read_position, bytes.clone())),
            Some((known, at, _, span)) => {
                if (*known, *at) != (owner, version) || span.end != bytes.start {
                    return Err("writer_multiple_versions");
                }
                span.end = bytes.end;
            }
        }
    }
    let (owner, version, read_position, bytes) = held.ok_or("writer_unrecorded")?;
    Ok(AttachmentWriter {
        provenance: Provenance::OrderedImageWriter {
            writer: Occurrence { command: owner.at.cmd(), version: version.position, generation: version.frame },
            bytes,
            read_position,
        },
        generation: version.frame,
    })
}
