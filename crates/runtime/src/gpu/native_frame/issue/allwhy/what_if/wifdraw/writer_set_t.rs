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
//! still runs on the ledger alone, and the refusal is a named line of the draw's
//! report (`Visit::refused_set_related`).
//!
//! The operands are bounded: one per distinct writer and contiguous run of its
//! bytes over the read (pieces of one writer that touch are one run, so no byte
//! is over-claimed and none is left out), at most `REFUSED_WRITER_CAP`. A read
//! with more is the named refusal `refused_writer_set_overflow`; nothing is cut
//! short without that name.
use super::super::super::WriterView;
use super::super::super::writer_log::{Attribution, ReadVersion, Resource, Unrecorded, WriteVersion, WriterOwner};
use super::super::game_memory::Tally;
use super::{At, DrawRule, GuestRange, Outcome, Visit};
use rdna::seal::{Input, Occurrence, Provenance, RowKey, Run, WriterInput};
use std::collections::HashMap;
use std::ops::Range;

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
const REFUSED_SOURCE: &str = "command-ordered native Unrun range and image ledger";
/// The most operands one read's input holds (about 72 bytes each in the sealed batch until the report).
pub(in crate::gpu::native_frame) const REFUSED_WRITER_CAP: usize = 1024;
/// The named refusal of a read whose writers and runs exceed the cap.
pub(in crate::gpu::native_frame) const OVERFLOW: &str = "refused_writer_set_overflow";

/// The operands of one read: one per (writer, contiguous run), bounded by `cap`.
struct Operands {
    list: Vec<WriterInput>,
    /// The writer's last operand, the only one a further piece of that writer can extend.
    last: HashMap<(u64, u64, u64), usize>,
    cap: usize,
    overflow: bool,
}

impl Operands {
    fn new(cap: usize) -> Self {
        Self { list: Vec::new(), last: HashMap::new(), cap, overflow: false }
    }

    fn add(&mut self, writer: Occurrence, bytes: Range<u64>, fence_epoch: u64, run: Run) {
        if self.overflow {
            return;
        }
        let key = (writer.command, writer.version, writer.generation);
        if let Some(&index) = self.last.get(&key)
            && self.list[index].bytes.end == bytes.start
        {
            self.list[index].bytes.end = bytes.end;
            return;
        }
        if self.list.len() >= self.cap {
            self.overflow = true;
            return;
        }
        self.last.insert(key, self.list.len());
        self.list.push(WriterInput { writer, bytes, fence_epoch, run });
    }
}

/// The T input of one read, or the named attribution refusal.
pub(in crate::gpu::native_frame) fn refused_set_input(
    view: &WriterView, range: GuestRange, at: At, run: Run,
) -> Result<Input, &'static str> {
    refused_set_input_capped(view, range, at, run, REFUSED_WRITER_CAP)
}

/// `refused_set_input` with the operand cap given (the production cap is `REFUSED_WRITER_CAP`).
pub(in crate::gpu::native_frame) fn refused_set_input_capped(
    view: &WriterView, range: GuestRange, at: At, run: Run, cap: usize,
) -> Result<Input, &'static str> {
    refused_set_input_counted(view, range, at, run, cap, &mut Tally::default())
}

/// `refused_set_input_capped` that also adds the read's bytes no executed command wrote (the game's own memory) to `game`.
pub(in crate::gpu::native_frame) fn refused_set_input_counted(
    view: &WriterView, range: GuestRange, at: At, run: Run, cap: usize, game: &mut Tally,
) -> Result<Input, &'static str> {
    let end = range.base.checked_add(range.len).filter(|end| *end > range.base).ok_or("writer_unrecorded")?;
    let prefix = view.prefix().ok_or("writer_unrecorded")?;
    let mut refused = Operands::new(cap);
    let mut known = Operands::new(cap);
    let mut unowned = false;
    let mut refusal = None;
    let read = range.base..end;
    view.visit_attribution(range.base..end, ReadVersion::Ordered(Resource::Buffer), |piece| {
        game.piece(&read, &piece.bytes, &piece.result);
        let add = |into: &mut Operands, owner: WriterOwner, version: WriteVersion| into.add(
            Occurrence { command: owner.at.cmd(), version: version.position, generation: version.frame },
            piece.bytes.clone(), version.frame, run,
        );
        // Every refused note over these bytes, oldest first: the delta the ledger holds for them.
        for note in piece.refused {
            match note.owner {
                Some(owner) => add(&mut refused, owner, note.version),
                None => unowned = true,
            }
        }
        match piece.result {
            Attribution::Known(owner, version) => add(&mut known, owner, version),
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
    } else if refused.overflow {
        return Err(OVERFLOW);
    } else if !refused.list.is_empty() {
        (REFUSED_CLASS, refused.list)
    } else if let Some(refusal) = refusal {
        return Err(refusal);
    } else if known.overflow {
        return Err(OVERFLOW);
    } else {
        (EXECUTED_CLASS, known.list)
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
        provenance: Provenance::OrderedWriters { frame: prefix.frame(), read_position: prefix.read_position(), operands: operands.into() },
        device_offer: 0,
        specialization: SPECIALIZATION,
    })
}

impl Visit<'_> {
    /// The related T input of a buffer-like writer-range decision of this command, asked of the command's held
    /// executed-write view. `None` when the scope seals nothing or holds no view, or the log gives a named refusal: that
    /// refusal is a named line of the draw's report (`writer_unrecorded` is not: no executed command wrote these bytes, so
    /// they are the game's own memory, which the exact evaluations witness, as for the stage resources).
    pub(in crate::gpu::native_frame) fn refused_set_related(&mut self, range: GuestRange) -> Option<Input> {
        let run = self.scope.sealed_run?;
        let view = self.scope.attachment_writers.as_ref()?;
        let mut game = Tally::default();
        let answer = refused_set_input_counted(view, range, self.at, run, REFUSED_WRITER_CAP, &mut game);
        // Bytes no executed command wrote are the game's own memory: one counted line of the command, whatever else the read answered.
        self.scope.game_memory.add(Some(self.at), &game);
        match answer {
            Ok(input) => Some(input),
            Err("writer_unrecorded") => None,
            Err(name) => {
                self.report_refused_set(range, name);
                None
            }
        }
    }

    pub(in crate::gpu::native_frame) fn report_refused_set(&mut self, range: GuestRange, name: &'static str) {
        let rule = DrawRule::new(REFUSED_WRITER_SET.check, name, REFUSED_SOURCE);
        self.named(rule, 0, Outcome::Unresolved(name), Some(range.base), name);
    }
}
