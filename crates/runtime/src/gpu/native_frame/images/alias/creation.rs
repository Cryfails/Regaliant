//! ALIAS-14: an image made after the writer ran takes the writer's bytes (the creation path).
//!
//! Vulkan, "Memory Aliasing": a write through one alias leaves the contents of another alias undefined where they share bytes. The PS5's
//! memory holds the bytes the newest writer left. An image made at `base` from the save over bytes a held image W wrote this frame
//! (`marks_at_creation`: today it takes the cells W's rows reached as unproven) is the same case as a write over a held partner, seen
//! from the other side: where the homes table (`ledger/homes.rs`, the engine's own write order) says the newest home of the bytes is a
//! cell of W's image, W's image holds them, so the new image's cells are owed those bytes (`alias_owe`) and refilled from the writer's
//! write-back at their first use (the detile kernel and `vkCmdCopyBufferToImage`, `refill_run`), instead of being unproven.
//!
//! A piece of the table gives its cells only when every check of the write-time handoff passes (`alias_handoff`: the writer's layers can be
//! written back, the new image takes the bytes: `partner_takes_bytes`, a compressed one only where nothing else owes the cell
//! (`alias_plain_cells`, ALIAS-12: or its metadata says plain, `metastate.rs`), the transfer between the two shapes is not refused) and each
//! writer cell under the piece holds the memory's newest bytes of the piece (`writer_cell_holds_piece`). The cases of the fourth pass:
//!
//! * A writer cell that is also owed bytes elsewhere (a buffer, CP, DMA or fill write over another part of it, or another surface's write over
//!   another part: `Record::alias`) still holds the bytes of the piece where no alias span of its record meets the piece (the homes table says
//!   the piece's newest home is W, so no later write of any kind reached it): the layer write-back gives only the parts the writer's image owns
//!   (`alias_spans_into`, `sync_to_arena_of`: the bytes another home holds are left out). So a chain W2 to W to P is served by the homes: each piece
//!   of P is owed from its own newest home, never from a copy that is older (`ALIAS-14 g and h`).
//! * A piece whose newest home is the arena (a buffer, CP, DMA or fill write after the writer's): the arena is the newest holder, so the
//!   cells over it are owed from the arena like any image's cells a buffer write left (`refill_mark_cells`), together with the writer's
//!   pieces of the same cell (the refill syncs the writer's layer into the arena first); a compressed image takes it only where its metadata says
//!   plain (ALIAS-12), else it keeps today's mark (`ALIAS-14 a`).
//! * A whole mark from a writer made in an earlier frame (`native_made`, no row names its cells, `ALIAS-14 c`): the memory the homes table has
//!   no piece over this frame is what the writer's image held (it is the engine's own image of those bytes, owed nothing it did not already
//!   owe), so those spans of the writer's range are owed from it where every check above passes; bytes of two such writers, any piece that does
//!   not pass and any other whole mark (an attempted writer with no row, an earlier shape's writer, a partner with no layout) keep the whole mark.
//!
//! * A same-base reshape (ALIAS-14 e): a written image of one shape that a request of another shape replaces (`reshape_of`: `Replace`, or `New` over a
//!   written image) used to leave the new image unproven (`unprove`). Vulkan, "Memory Aliasing": the contents of one alias are defined for the other only
//!   where they were written in consistent ways, so the PC way to move them is the transfer the memory itself is: `reshape_sync` writes the old image's
//!   layers back into the arena (`sync_to_arena_of`, before the old image is parked) and the new image's creation fill reads them from there. A write-back
//!   that refuses (a compressed, repacked or partly unproven old image, a layer a newer buffer write holds in places without order) keeps today's unproven
//!   image and is counted by its refusal name (`alias_reshape_unsynced`).
//!
//! A piece that fails, a piece of another home (an unknown or skipped writer, the image's own cells, a surface that is not held, the writer's
//! stencil or HTILE bytes) and a cell that is not already one of today's marks keep today's mark for every cell they meet.
//!
//! Cost: nothing unless an image is made over bytes a held surface wrote. Then one pass over the homes table's pieces under the image's range
//! (the scan `marks_at_creation` already makes), and per writer piece one `cells_meeting` and, per writer cell under it, one ledger lookup and
//! one owed lookup; for a whole mark one pass over the partners and the gaps of the table inside each writer's range. The GPU work is the
//! existing refill route of a served debt (about 2 times the layer bytes of write-back, 3 times the cell bytes of detile and copy).

use crate::gpu::native_frame::images::*;
use super::{Marks, Reach};
use super::handoff::{partner_takes_bytes, writer_gives_bytes};
use super::super::upload::{Transfer, transfer_between};
use super::super::ledger::{family_of, reshape_of, AskedShape, Reshape};

/// One piece of the homes table over the new image that a writer's cell (or the arena) holds, with the cells of the new image it meets.
struct Piece {
    span: (u64, u64),
    /// The writer's surface; None: the arena holds the bytes.
    writer: Option<u64>,
    cells: BTreeSet<(u32, u32)>,
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// ALIAS-14 e: before a request of another shape parks the written image held at `base` (`reshape`), its layers are written back to the arena so the
    /// image made over the bytes next reads them (`create_reshaped`, which then makes no unproven mark). Only a held image all of whose writers ran (recorded,
    /// no created hole, not itself made over an earlier shape's bytes) is written back; any refusal of the write-back is counted by its name and today's
    /// unproven image follows. Cost: nothing unless a written image is reshaped; then the existing write-back (about 2 times the layer bytes of GPU work).
    pub(in crate::gpu::native_frame::images) fn reshape_sync(&mut self, io: &mut Io<'_>, base: u64, ask: &AskedShape) {
        self.refills.refill.reshape_synced = None;
        let Some(e) = self.active.surfaces.get(&base) else { return };
        if !ask.write || family_of(e) == ask.family || e.bound_writer == Some((self.contents.frame_no, self.contents.ledger.cmd)) {
            return;
        }
        let Some((held, parked)) = self.reshape_facts(base) else { return };
        let parks = match reshape_of(&held, ask, &parked) {
            Reshape::Replace(_) => true,
            Reshape::New { unproven } => unproven,
            Reshape::Keep | Reshape::Restore(_) | Reshape::Refuse => false,
        };
        if !parks || !held.recorded || e.any_created_holes() || e.prior_shape_wrote {
            return;
        }
        let Some((lo, len)) = e.range else { return };
        match self.sync_to_arena_of(io, GuestRange { base: lo, len }) {
            Ok(_) => {
                self.refills.refill.alias_reshape[0] += 1;
                self.refills.refill.reshape_synced = Some(base);
            }
            Err(why) => {
                self.refills.refill.alias_reshape[1] += 1;
                self.refills.refill.reshape_why = Some(why);
            }
        }
    }

    /// The marks the image just made at `base` takes from the writers over its bytes, `marks` being what `marks_at_creation` found: the cells of
    /// `marks` that a held writer's image holds the newest bytes of are owed those bytes and leave the marks; every other cell keeps its mark. See
    /// the module text. Cost: see the module text.
    pub(in crate::gpu::native_frame::images) fn creation_handoff(&mut self, base: u64, marks: Marks) -> Marks {
        let whole = matches!(marks, Marks::Whole);
        let (mut cells, natives) = match marks {
            Marks::Cells(cells) => (cells, Vec::new()),
            Marks::Whole => match self.creation_whole_marks(base) {
                Some(found) => found,
                None => return Marks::Whole,
            },
        };
        if cells.is_empty() {
            return Marks::Cells(cells);
        }
        let Some((pieces, compressed)) = self.creation_pieces(base, &cells, &natives) else { return if whole { Marks::Whole } else { Marks::Cells(cells) } };
        if pieces.is_empty() {
            return if whole { Marks::Whole } else { Marks::Cells(cells) };
        }
        let mut owed: BTreeSet<(u32, u32)> = BTreeSet::new();
        for p in &pieces {
            owed.extend(p.cells.iter().copied());
        }
        for c in &owed {
            cells.remove(c);
        }
        let mut by_writer: Vec<(u64, Vec<(u64, u64)>, BTreeSet<(u32, u32)>)> = Vec::new();
        let mut from_arena: BTreeSet<(u32, u32)> = BTreeSet::new();
        for p in pieces {
            let Some(writer) = p.writer else {
                from_arena.extend(p.cells);
                continue;
            };
            match by_writer.iter_mut().find(|w| w.0 == writer) {
                Some(w) => {
                    w.1.push(p.span);
                    w.2.extend(p.cells);
                }
                None => by_writer.push((writer, vec![p.span], p.cells)),
            }
        }
        for (writer, spans, cells) in by_writer {
            if compressed {
                self.refills.refill.alias_compressed_plain += cells.len() as u64;
            }
            self.alias_owe(writer, base, &spans, cells);
        }
        if !from_arena.is_empty() {
            self.refill_mark_cells(base, &from_arena);
        }
        Marks::Cells(cells)
    }

    /// The cells a whole mark (`Marks::Whole`) is made of when every partner can be placed, and the partners made in an earlier frame whose
    /// bytes no row names (`ALIAS-14 c`): per written partner the cells its rows reach, or all the cells over its range for a writer of an
    /// earlier frame that has no attempt without a row; the cells over the table's `Unknown` pieces. None: a partner that cannot be placed (an
    /// earlier shape's writer, an attempt with no row, a layout the cells are not known for) keeps the whole mark.
    fn creation_whole_marks(&self, base: u64) -> Option<(BTreeSet<(u32, u32)>, Vec<u64>)> {
        let me = self.active.surfaces.get(&base)?;
        let mut cells: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut natives: Vec<u64> = Vec::new();
        for b in self.aliases.overlap.get(&base).map(Vec::as_slice).unwrap_or_default() {
            let Some(p) = self.active.surfaces.get(b).filter(|p| self.wrote(*b, p)) else { continue };
            match self.reached_by_rows(*b, p) {
                Reach::Spans(spans) => cells.extend(me.cells_meeting(&spans)?),
                Reach::Unknown => {
                    if !p.native_made || p.prior_shape_wrote || self.writer_attempted_only(*b) {
                        return None;
                    }
                    let (lo, len) = p.range?;
                    cells.extend(me.cells_meeting(&[(lo, lo.saturating_add(len))])?);
                    natives.push(*b);
                }
            }
        }
        if natives.is_empty() {
            return None;
        }
        if let Some((rb, rl)) = me.range {
            for (a, z, h, _) in self.contents.ledger.homes.pieces(rb, rb.saturating_add(rl)) {
                if matches!(h, Home::Unknown(_)) {
                    cells.extend(me.cells_meeting(&[(a, z)])?);
                }
            }
        }
        Some((cells, natives))
    }

    /// Whether the surface at `b` was fetched for writing at a level no recorded, refused or dropped row names: its extent is not known.
    fn writer_attempted_only(&self, b: u64) -> bool {
        let ledger = &self.contents.ledger;
        let named = |l: u32| [&ledger.recorded, &ledger.refused, &ledger.dropped].iter().any(|set| set.range((b, l, 0)..=(b, l, u32::MAX)).next().is_some());
        ledger.attempted.range((b, 0)..=(b, u32::MAX)).any(|(_, l)| !named(*l))
    }

    /// The pieces of the homes table over the image at `base` that are owed to it, and whether the image is compressed. Every cell of `marks`
    /// that any piece meets and that does not pass is left out of every piece (a fixpoint: a piece whose cells meet a failing piece's fails too).
    /// `natives`: the writers of an earlier frame whose bytes the table has no piece over (`creation_whole_marks`): the gaps of the table inside
    /// their range are their pieces. None: the image cannot place a piece (no range or layer stride), nothing is owed.
    fn creation_pieces(&self, base: u64, marks: &BTreeSet<(u32, u32)>, natives: &[u64]) -> Option<(Vec<Piece>, bool)> {
        let caps = self.transfer_caps();
        let me = self.active.surfaces.get(&base)?;
        let (rb, rl) = me.range?;
        let table = self.contents.ledger.homes.pieces(rb, rb.saturating_add(rl));
        let mut blocked: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut good: Vec<Piece> = Vec::new();
        for &(a, z, home, _) in &table {
            let cells = me.cells_meeting(&[(a, z)])?;
            match home {
                Home::Cell { base: w, .. } | Home::Surface { base: w } if w != base => {
                    if self.creation_piece_holds(base, me, caps, w, home, (a, z), &cells, false) {
                        good.push(Piece { span: (a, z), writer: Some(w), cells });
                    } else {
                        blocked.extend(cells);
                    }
                }
                // The arena holds the newest bytes of the piece: a compressed image's data bytes are plain only where its metadata says so.
                Home::Arena if !me.compressed() || self.meta_plain_of(base, me) => good.push(Piece { span: (a, z), writer: None, cells }),
                _ => blocked.extend(cells),
            }
        }
        // The bytes of a writer of an earlier frame that nothing wrote since: the table has no piece there.
        let mut gaps: Vec<((u64, u64), u64)> = Vec::new();
        for &w in natives {
            let Some((wlo, wlen)) = self.active.surfaces.get(&w).and_then(|e| e.range) else { continue };
            let (lo, hi) = (wlo.max(rb), wlo.saturating_add(wlen).min(rb.saturating_add(rl)));
            let mut at = lo;
            for &(a, z, _, _) in &table {
                if z <= at {
                    continue;
                }
                if a >= hi {
                    break;
                }
                if a > at {
                    gaps.push(((at, a), w));
                }
                at = at.max(z);
            }
            if at < hi {
                gaps.push(((at, hi), w));
            }
        }
        for (i, &(span, w)) in gaps.iter().enumerate() {
            let cells = me.cells_meeting(&[span])?;
            // Two earlier writers over the same bytes: which one holds them is not known.
            let contested = gaps.iter().enumerate().any(|(j, &(t, v))| j != i && v != w && t.0 < span.1 && span.0 < t.1);
            if !contested && self.creation_piece_holds(base, me, caps, w, Home::Surface { base: w }, span, &cells, true) {
                good.push(Piece { span, writer: Some(w), cells });
            } else {
                blocked.extend(cells);
            }
        }
        // A cell that is not one of today's marks keeps what it has: the new image is not made unproven there, nothing is owed it.
        loop {
            let before = good.len();
            let mut kept = Vec::with_capacity(good.len());
            for p in good {
                if p.cells.is_disjoint(&blocked) && p.cells.is_subset(marks) {
                    kept.push(p);
                } else {
                    blocked.extend(p.cells);
                }
            }
            good = kept;
            if good.len() == before {
                break;
            }
        }
        Some((good, me.compressed()))
    }

    /// Whether the piece `span` of the homes table, whose newest home is `home` (a cell, or some cell, of the image of the surface at `w`), gives
    /// the cells `cells` of the new image `me` the writer's bytes: the checks of the write-time handoff, and each writer cell under it holding
    /// the bytes of the piece (`writer_cell_holds_piece`). A held writer only, and one that shares bytes with the image (`aliases.overlap`).
    /// `earlier`: a writer of an earlier frame (`native_made`), whose cells need no row of this frame.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu::native_frame::images) fn creation_piece_holds(&self, base: u64, me: &Entry, caps: TransferCaps, w: u64, home: Home, span: (u64, u64), cells: &BTreeSet<(u32, u32)>, earlier: bool) -> bool {
        let Some(writer) = self.active.surfaces.get(&w) else { return false };
        let linked = self.aliases.overlap.get(&base).is_some_and(|v| v.contains(&w));
        if !linked || cells.is_empty() || !writer_gives_bytes(writer, caps) || !partner_takes_bytes(me, cells, caps) {
            return false;
        }
        if earlier && !writer.native_made {
            return false;
        }
        if matches!(transfer_between(&family_of(writer), &family_of(me), caps), Transfer::Refuse(_)) {
            return false;
        }
        if me.compressed() && !self.alias_plain_cells(base, cells) {
            return false;
        }
        // The writer's cells under the piece: the one cell of a cell's home, else the cells the span meets, and the span lies on the writer's plane
        // bytes (not its stencil or HTILE bytes).
        let writer_cells: BTreeSet<(u32, u32)> = match home {
            Home::Cell { level, layer, .. } => BTreeSet::from([(level, layer)]),
            _ => {
                let Some((lo, len)) = writer.range else { return false };
                if span.0 < lo || span.1 > lo.saturating_add(len) {
                    return false;
                }
                match writer.cells_meeting(&[span]) {
                    Some(c) => c,
                    None => return false,
                }
            }
        };
        !writer_cells.is_empty() && writer_cells.iter().all(|&(l, y)| (earlier || self.contents.ledger.recorded.contains(&(w, l, y))) && self.writer_cell_holds_piece(w, writer, l, y, span))
    }

    /// Whether the cell (`l`, `y`) of the writer `e` at `w` holds the memory's newest bytes of the piece `span`: nothing refused or skipped reached
    /// it and it has no named or created hole (`WriteLedger::unproven` is None), and no other surface's write over the piece is owed to it
    /// (`Record::alias`). A cell that is owed bytes elsewhere (a buffer, CP, DMA or fill write over another part of it, or another surface's write
    /// over another part) still holds the piece's, but only where the table has no arena or unknown piece inside the cell: a newer buffer write
    /// over part of it would make the layer's write-back give way to the arena (`layer_verdict_with`), and the piece would not be written back. A
    /// record that owes every cell (a write whose extent is not known) proves nothing. `ALIAS-14 g and h`: the module text.
    pub(in crate::gpu::native_frame::images) fn writer_cell_holds_piece(&self, w: u64, e: &Entry, l: u32, y: u32, span: (u64, u64)) -> bool {
        if self.contents.ledger.unproven(w, l, l, (y, 1), e.holes(), e.incomplete).is_some() {
            return false;
        }
        let rec = self.alias_record(w);
        if rec.is_some_and(|r| r.owes_every_cell() || r.alias_meets_span(span.0, span.1)) {
            return false;
        }
        if !self.refill_view_owed(w, (l, l), (y, 1)) {
            return true;
        }
        let Some((a, z)) = e.cell_span(l, y) else { return false };
        !self.contents.ledger.homes.pieces(a, z).iter().any(|p| matches!(p.2, Home::Arena | Home::Unknown(_)))
    }
}
