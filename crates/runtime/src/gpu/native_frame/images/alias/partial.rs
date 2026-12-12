//! ALIAS-11: a write of part of the cells it names (a rectangle, a store whose extent is not proven, a surface-wide write) is a handoff too.
//!
//! Vulkan, "Memory Aliasing": a write through one alias leaves the contents of the other aliases undefined where they share bytes. The
//! PS5's memory holds the bytes the writer left. For a write of part of a cell of W that is exactly what W's image holds afterwards, as
//! long as the cell held the memory's newest bytes just before the write: the written part is the write's, the rest is what the cell
//! held, and both are in W's image. Then the partner is owed the whole cell from W's image (`alias_handoff`: the writer's layers are
//! written back, the partner's cells refilled by the detile kernel), the same debt a whole-cell write owes.
//!
//! A cell holds the memory's newest bytes when nothing proves otherwise: no refused or skipped writer reached it, it has no named or
//! created hole, it was not carried incomplete (`WriteLedger::unproven` is None, the test any read of it makes) and no other surface's
//! write over its bytes is still owed to it (`refill_view_owed`). A cell that fails keeps today's mark (a cascade of that cell's own
//! root, counted `alias_part_write_over_unproven`).
//!
//! Cost: one ledger lookup and one owed lookup per cell the write names, once per distinct write of a surface that has partners.

use crate::gpu::native_frame::images::*;
use super::Extent;

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Whether every cell `extent` names of the surface at `canon` held the memory's newest bytes just before a write of part of it
    /// (called before the write is recorded). An extent that names no level, or a cell past the image, is not known to.
    pub(in crate::gpu::native_frame::images) fn writer_cells_hold_memory(&mut self, canon: u64, extent: Extent) -> bool {
        let Some((l0, l1, (first, count))) = extent else { return self.part_write_over_unproven() };
        let Some(e) = self.active.surfaces.get(&canon) else { return false };
        let (l1, last) = (l1.max(l0), first.saturating_add(count.max(1)));
        if l1 >= e.levels || last > e.layers {
            return self.part_write_over_unproven();
        }
        let holds = (first..last).all(|y| {
            (l0..=l1).all(|l| self.writer_cell_proven(canon, e, l, y))
        });
        if holds { true } else { self.part_write_over_unproven() }
    }

    /// Whether the cell (`l`, `y`) of the surface `e` at `canon` holds the memory's newest bytes: nothing refused or skipped reached it, it has no
    /// named or created hole, it was not carried incomplete (`WriteLedger::unproven` is None, the test any read of it makes) and no other
    /// surface's write over its bytes is still owed to it (`refill_view_owed`). Shared by the part-cell write (above) and the creation path
    /// (`alias/creation.rs`). Cost: one ledger lookup and one owed lookup.
    pub(in crate::gpu::native_frame::images) fn writer_cell_proven(&self, canon: u64, e: &Entry, l: u32, y: u32) -> bool {
        self.contents.ledger.unproven(canon, l, l, (y, 1), e.holes(), e.incomplete).is_none() && !self.refill_view_owed(canon, (l, l), (y, 1))
    }

    /// Counts one part-cell write that keeps today's mark (the line names it; the first-pass counts are untouched).
    fn part_write_over_unproven(&mut self) -> bool {
        self.refills.refill.alias_part_unproven += 1;
        false
    }
}
