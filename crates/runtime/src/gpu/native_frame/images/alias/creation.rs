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
//! (`alias_plain_cells`, ALIAS-12), the transfer between the two shapes is not refused) and each writer cell under the piece holds the memory's
//! newest bytes (it was recorded, `writer_cell_proven`). A piece that fails, a piece of another home (the arena, an unknown or skipped writer,
//! the image's own cells, a surface that is not held) and a cell that is not already one of today's marks keep today's mark for every cell
//! they meet. A whole mark (`Marks::Whole`: a writer of an earlier frame or an earlier shape, or an unknown extent) is kept whole.
//!
//! Cost: nothing unless an image is made over bytes a held surface wrote. Then one pass over the homes table's pieces under the image's range
//! (the scan `marks_at_creation` already makes), and per writer piece one `cells_meeting` and, per writer cell under it, one ledger lookup and
//! one owed lookup; the GPU work is the existing refill route of a served debt.

use crate::gpu::native_frame::images::*;
use super::Marks;
use super::handoff::{partner_takes_bytes, writer_gives_bytes};
use super::super::upload::{Transfer, transfer_between};
use super::super::ledger::family_of;

/// One piece of the homes table over the new image that a writer's cell holds, with the cells of the new image it meets.
struct Piece {
    span: (u64, u64),
    writer: u64,
    cells: BTreeSet<(u32, u32)>,
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The marks the image just made at `base` takes from the writers over its bytes, `marks` being what `marks_at_creation` found: the cells of
    /// `marks` that a held writer's image holds the newest bytes of are owed those bytes and leave the marks; every other cell keeps its mark. See
    /// the module text. Cost: see the module text.
    pub(in crate::gpu::native_frame::images) fn creation_handoff(&mut self, base: u64, marks: Marks) -> Marks {
        let Marks::Cells(mut cells) = marks else { return marks };
        if cells.is_empty() {
            return Marks::Cells(cells);
        }
        let Some((pieces, compressed)) = self.creation_pieces(base, &cells) else { return Marks::Cells(cells) };
        if pieces.is_empty() {
            return Marks::Cells(cells);
        }
        let mut owed: BTreeSet<(u32, u32)> = BTreeSet::new();
        for p in &pieces {
            owed.extend(p.cells.iter().copied());
        }
        for c in &owed {
            cells.remove(c);
        }
        let mut by_writer: Vec<(u64, Vec<(u64, u64)>, BTreeSet<(u32, u32)>)> = Vec::new();
        for p in pieces {
            match by_writer.iter_mut().find(|w| w.0 == p.writer) {
                Some(w) => {
                    w.1.push(p.span);
                    w.2.extend(p.cells);
                }
                None => by_writer.push((p.writer, vec![p.span], p.cells)),
            }
        }
        for (writer, spans, cells) in by_writer {
            if compressed {
                self.refills.refill.alias_compressed_plain += cells.len() as u64;
            }
            self.alias_owe(writer, base, &spans, cells);
        }
        Marks::Cells(cells)
    }

    /// The pieces of the homes table over the image at `base` that are owed to it, and whether the image is compressed. Every cell of `marks`
    /// that any piece meets and that does not pass is left out of every piece (a fixpoint: a piece whose cells meet a failing piece's fails too).
    /// None: the image cannot place a piece (no range or layer stride), nothing is owed.
    fn creation_pieces(&self, base: u64, marks: &BTreeSet<(u32, u32)>) -> Option<(Vec<Piece>, bool)> {
        let caps = self.transfer_caps();
        let me = self.active.surfaces.get(&base)?;
        let (rb, rl) = me.range?;
        let table = self.contents.ledger.homes.pieces(rb, rb.saturating_add(rl));
        let mut blocked: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut good: Vec<Piece> = Vec::new();
        for (a, z, home, _) in table {
            let cells = me.cells_meeting(&[(a, z)])?;
            let writer = match home {
                Home::Cell { base: w, .. } | Home::Surface { base: w } if w != base => Some(w),
                _ => None,
            };
            match writer {
                Some(w) if self.creation_piece_holds(base, me, caps, w, home, (a, z), &cells) => good.push(Piece { span: (a, z), writer: w, cells }),
                _ => blocked.extend(cells),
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
    /// the cells `cells` of the new image `me` the writer's bytes: the checks of the write-time handoff, and each writer cell under it recorded and
    /// holding the memory's newest bytes. A held writer only, and one that shares bytes with the image (`aliases.overlap`).
    fn creation_piece_holds(&self, base: u64, me: &Entry, caps: TransferCaps, w: u64, home: Home, span: (u64, u64), cells: &BTreeSet<(u32, u32)>) -> bool {
        let Some(writer) = self.active.surfaces.get(&w) else { return false };
        let linked = self.aliases.overlap.get(&base).is_some_and(|v| v.contains(&w));
        if !linked || cells.is_empty() || !writer_gives_bytes(writer) || !partner_takes_bytes(me, cells, caps) {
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
        !writer_cells.is_empty() && writer_cells.iter().all(|&(l, y)| self.contents.ledger.recorded.contains(&(w, l, y)) && self.writer_cell_proven(w, writer, l, y))
    }
}
