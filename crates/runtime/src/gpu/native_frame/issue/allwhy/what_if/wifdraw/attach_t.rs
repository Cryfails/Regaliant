//! Executed-writer evidence (T) for the attachment rows. An attachment is an
//! image, so its producer is asked of the replay's one executed-write log at
//! the consumer's read position, for the attachment's own guest bytes and
//! resident subresource. Known gives the exact writer. Candidates give the
//! named refusal `writer_ambiguous`, and no recorded writer gives
//! `writer_unrecorded`. A refusal makes no witness; the consumer's native
//! decision still runs on its own books.
use super::super::super::WriterView;
use super::super::super::writer_log::{Attribution, ReadVersion, Unrecorded, WriteVersion, WriterOwner};
use super::super::game_memory::Tally;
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
/// `game` takes the bytes of the read no executed command wrote (the game's own memory).
pub(in crate::gpu::native_frame) fn image_writer(
    view: &WriterView, bytes: Range<u64>, read: ReadVersion, game: &mut Tally,
) -> Result<(WriterOwner, WriteVersion, u64), &'static str> {
    let prefix = view.prefix().ok_or("writer_unrecorded")?;
    if bytes.is_empty() {
        return Err("writer_unrecorded");
    }
    let mut result = None;
    let (mut unrecorded, mut ambiguous, mut fragmented) = (false, false, false);
    let span = bytes.clone();
    view.visit_attribution(bytes, read, |piece| {
        game.piece(&span, &piece.bytes, &piece.result);
        match piece.result {
            Attribution::Known(owner, version) => {
                if let Some(previous) = result.replace((owner, version)) {
                    fragmented |= previous != (owner, version);
                }
            }
            Attribution::Candidates { .. } => ambiguous = true,
            Attribution::Unrecorded(_) => unrecorded = true,
        }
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
    // The carried cells belong to the frame that ended, no command: its reads are not a command's game memory.
    let (owner, version, read_position) = image_writer(view, bytes.clone(), read, &mut Tally::default())?;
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

/// LEAD DECISION 12-11 (fixm3b1b): a retained cell with no guest span has no
/// writer to attribute. Its T part is a missing input, not a witness: the
/// carry predicate's `missing_span` arm is the native stop that finds the span
/// absent, and the decision is sealed on that absent operand.
pub(in crate::gpu::native_frame) const CARRIED_ABSENT: super::AbsentOperand = super::AbsentOperand {
    row: CARRIED_COVER,
    class: "cell_without_span",
    operand: "carried cover cell guest span",
    stop: "draw.attachment.carried_cover",
};

/// A frame-start carry has no command. Its occurrence is the cell itself: the
/// subresource (level, layer) and the image's guest key, which every cover
/// cell has even when the image has no guest span.
pub(in crate::gpu::native_frame) fn carried_cell_occurrence((base, level, layer): (u64, u32, u32)) -> Occurrence {
    Occurrence { command: Unrun::NO_CMD, version: (u64::from(level) << 32) | u64::from(layer), generation: base }
}

/// The missing-input obligation of a carried cell whose guest span is absent.
pub(in crate::gpu::native_frame) fn carried_cover_absent_input(key: (u64, u32, u32), run: Run) -> Input {
    Input {
        row: CARRIED_ABSENT.row,
        scenario: super::AbsentOperand::SCENARIO,
        class: CARRIED_ABSENT.class,
        occurrence: carried_cell_occurrence(key),
        run,
        provenance: Provenance::Absent { operand: CARRIED_ABSENT.operand, stop: CARRIED_ABSENT.stop, bytes: None },
        device_offer: 0,
        specialization: "carried_cover",
    }
}

/// `None` when the scope seals nothing.
pub(in crate::gpu::native_frame) fn carried_cover_absent_evaluation(
    scope: &mut Scope, key: (u64, u32, u32),
) -> Option<Evaluation<'_, On>> {
    let run = scope.sealed_run?;
    Some(Evaluation::begin(&mut scope.sealed, || carried_cover_absent_input(key, run)))
}

pub(in crate::gpu::native_frame) const CLEAN_INPUTS: RowKey<'static> = RowKey {
    family: "wifdraw",
    owner: "draw.rs::draw_with",
    check: "draw.native.clean_inputs",
    part: "predicate part",
    prerequisite: "canonical command-local taint",
};

impl super::Visit<'_> {
    /// The T evaluation of the draw's clean-inputs decision (fixm3b1b): the one known producer the command's held
    /// executed-write view gave every cell its LOAD slots read. A slot's named refusal (`writer_ambiguous`,
    /// `writer_unrecorded`), different producers across slots (`writer_multiple_versions`) or no LOAD makes no
    /// witness; the native decision still runs on the taint book alone.
    pub(in crate::gpu::native_frame) fn clean_inputs_evaluation(&mut self) -> Option<Evaluation<'_, On>> {
        let writers = std::mem::take(&mut self.scope.command_load_writers);
        let mut held: Option<&AttachmentWriter> = None;
        for writer in &writers {
            let writer = writer.as_ref().ok()?;
            match held {
                None => held = Some(writer),
                Some(prior) if prior.provenance == writer.provenance => {}
                Some(_) => return None,
            }
        }
        let writer = held?.clone();
        self.resource_evaluation(CLEAN_INPUTS, ATTACHMENT_SCENARIO, ATTACHMENT_CLASS, writer.provenance, writer.generation,
            0, "draw_clean_inputs")
    }
}

/// The report line of a refused first-contents plane (fixm4gapc): the rule is `draw.target.initial_contents` with the
/// refusal as its reason and the plane in its source text, the outcome `Unresolved(reason)` at the target's slot, the value
/// the target's base. A pending metadata clear (`CONTENTS_CLEAR_PENDING`) asks no producer: it is a decided no-question, reported as
/// such (`Exact(true)`), not as a refusal. The refusal makes no T witness; the decision runs on its exact input.
impl super::Visit<'_> {
    pub(in crate::gpu::native_frame) fn report_plane_refusal(&mut self, part: u8, base: u64, refusal: PlaneRefusal) {
        let source = match refusal.plane {
            "color" => "first contents of the colour plane: the executed-write log's producer of the bound cells",
            "depth" => "first contents of the depth plane: the executed-write log's producer of the bound cells",
            "stencil" => "first contents of the stencil plane: the executed-write log's producer of the bound cells",
            _ => "first contents of a target with no plane asked: a pending metadata clear gives them",
        };
        let rule = super::DrawRule::new("draw.target.initial_contents", refusal.reason, source);
        let clear = refusal.reason == crate::gpu::native_frame::images::CONTENTS_CLEAR_PENDING;
        let outcome = if clear { super::Outcome::Exact(true) } else { super::Outcome::Unresolved(refusal.reason) };
        self.named(rule, part, outcome, Some(base), refusal.reason);
    }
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
    view: &WriterView, cells: &[(Range<u64>, ReadVersion)], game: &mut Tally,
) -> Result<AttachmentWriter, &'static str> {
    let mut held: Option<(WriterOwner, WriteVersion, u64, Range<u64>)> = None;
    for (bytes, read) in cells {
        let (owner, version, read_position) = image_writer(view, bytes.clone(), *read, game)?;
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

/// One plane's cells (one per bound layer span) as one operand when one command produced them all (fixm4gapc). Like
/// `attachment_writer` (the cells are contiguous, each has a known producer), but a command publishes each layer's write
/// separately (`writer_spans::resident` pushes one write per layer), so the layers of one command's write are distinct log
/// positions: the producer is the command (the same owner in the same frame), and the operand's version is the last of
/// its positions. A layer last written by another command is `writer_multiple_versions`. A plane with one cell gives
/// exactly `attachment_writer`'s answer. Cost: one attribution query per cell, as `attachment_writer`.
fn layers_writer(view: &WriterView, cells: &[(Range<u64>, ReadVersion)], game: &mut Tally) -> Result<AttachmentWriter, &'static str> {
    let mut held: Option<(WriterOwner, WriteVersion, u64, Range<u64>)> = None;
    for (bytes, read) in cells {
        let (owner, version, read_position) = image_writer(view, bytes.clone(), *read, game)?;
        match &mut held {
            None => held = Some((owner, version, read_position, bytes.clone())),
            Some((known, at, _, span)) => {
                if *known != owner || at.frame != version.frame || span.end != bytes.start {
                    return Err("writer_multiple_versions");
                }
                at.position = at.position.max(version.position);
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

/// The plane a producer question was asked for and the named refusal that plane gave (fixm4gapb). `plane` is "color",
/// "depth" or "stencil", or "-" for a refusal that belongs to no plane (a pending metadata clear).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) struct PlaneRefusal {
    pub plane: &'static str,
    pub reason: &'static str,
}

/// One producer question per bound plane (each plane's own cells, `layers_writer`), answered as one operand when
/// every plane's known producer is the same command at the same read position (its operand version is the last of the
/// planes' write positions). A plane whose question is refused (or is given no
/// cell) refuses the operand under that plane's name; planes with different producers refuse it as
/// `writer_multiple_versions` under the later plane's name. The operand's bytes are the smallest range that covers
/// every asked plane (one plane: that plane's own bytes, exactly `attachment_writer`'s answer). Cost: one attribution
/// query per bound cell of every plane, in the what-if replay only.
pub(in crate::gpu::native_frame) fn planes_writer(
    view: &WriterView, planes: &[(&'static str, Vec<(Range<u64>, ReadVersion)>)], game: &mut Tally,
) -> Result<AttachmentWriter, PlaneRefusal> {
    let mut held: Option<AttachmentWriter> = None;
    for &(plane, ref cells) in planes {
        let writer = layers_writer(view, cells, game).map_err(|reason| PlaneRefusal { plane, reason })?;
        let Provenance::OrderedImageWriter { writer: producer, bytes, read_position } = &writer.provenance else {
            return Err(PlaneRefusal { plane, reason: "writer_unrecorded" });
        };
        match &mut held {
            None => held = Some(writer),
            Some(prior) => {
                let Provenance::OrderedImageWriter { writer: known, bytes: span, read_position: at } = &mut prior.provenance else {
                    unreachable!("planes_writer holds only image writers");
                };
                // One command publishes each plane's write separately (`writer_spans::resident`), so its planes' writes
                // are distinct log positions: the producer is the command, and the operand's version is the last of them.
                if known.command != producer.command || known.generation != producer.generation || at != read_position
                    || prior.generation != writer.generation {
                    return Err(PlaneRefusal { plane, reason: "writer_multiple_versions" });
                }
                known.version = known.version.max(producer.version);
                span.start = span.start.min(bytes.start);
                span.end = span.end.max(bytes.end);
            }
        }
    }
    held.ok_or(PlaneRefusal { plane: "-", reason: "writer_unrecorded" })
}
