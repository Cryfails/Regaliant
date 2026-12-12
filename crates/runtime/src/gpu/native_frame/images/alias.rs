//! Memory seen through several images, per image subresource.
//!
//! Vulkan, "Memory Aliasing": a write through one alias leaves the contents of another alias undefined where the two share
//! bytes. The store holds one `VkImage` per guest surface, so two surfaces whose guest ranges overlap at different bases are
//! the aliases of this rule, and what a write of one did to the other is a question of bytes: which bytes of the writer the
//! write reached, and which (level, layer) subresources of the other lie on those bytes.
//!
//! The bytes of a subresource are the layout's: array slice `y` starts `slice` bytes after slice `y - 1`, and a level lies
//! between its own offset in the slice and the next larger offset of the chain (`NativeLayout::mips`, AMD's address library
//! as `detile.rs` lays it out; the mip tail's levels share the tail block at offset 0). An extent the layout does not
//! give (no layout, no layer stride, a level or layer past the image, a write that names no level, a stencil plane) is
//! unknown, and an unknown extent keeps the whole image unproven, as the rule did before it was per subresource. A subresource
//! is taken to meet a write when the byte spans meet at all (a superset: never less than what the write reached).
//!
//! Cost. A write whose surface has partners and whose (surface, extent) differs from the last one reported: one span per layer
//! written, then per partner one test per (level, layer) of the partner inside the written spans' reach (a binary search each;
//! one test for a target). A repeat of the same write, and any write of a surface with no partner, costs a comparison and a
//! hash lookup. A recorded row an alias write takes from a partner is kept as one `WriteLedger::dropped` entry (one set insert per row dropped, none per draw; taken and put back with the rows of its base) so that a creation still knows where the writer reached. A read pays one set lookup per (level, layer) asked, and only while the image has subresource marks. GPU: none.
//!
//! Homes (R18 step 1). Each distinct write also puts the bytes it reached into the frame's homes table (`ledger/homes.rs`: which
//! image cell, or the arena, holds the newest bytes of each guest span, by the write clock), one map cut and insert per cell, and
//! shadows the parked images of other bases over those bytes (a parked image over written memory cannot come back by `Restore`).
//! A repeat of the frame's last write, with nothing put since, costs the comparison it did before. A buffer, CP, DMA or fill write
//! (`ImageStore::memory_written`) puts the arena as the newest home of its bytes, and a skipped writer (`ImageStore::skipped_wrote`)
//! puts `Home::Unknown`, which an image made over those bytes is unproven by (mem-0127): one map cut and insert per write. A write
//! through a surface whose layout gives no bytes has no span to put; it reached bytes of unknown place, so every other surface is
//! unproven whole (`unplaced_write`, mem-0014): one pass over the surfaces per distinct such write, and nothing otherwise.

use crate::gpu::native_frame::issue::allwhy::what_if::wifimg::fence::{self as wf, Predicate};
use crate::gpu::native_frame::images::*;
use rdna::seal::{Evaluation, EvaluationPolicy, Off, RowKey};

#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct Overlaps {
    /// The surfaces whose guest memory overlaps another surface's at a different base (a transient resource pool puts
    /// several shapes over one block): each base to the bases it shares bytes with, made when an image is made.
    pub(in crate::gpu::native_frame::images) overlap: HashMap<u64, Vec<u64>>,
    /// The surface and extent a write was last reported for (consecutive writes of one extent of one surface report once).
    pub(in crate::gpu::native_frame::images) alias_last: (u64, Extent),
    /// The DCC range each colour target's recorded draws write (target base to `[lo, hi)`), by `target_meta_written` (`alias/meta.rs`, ALIAS-08):
    /// the bytes of a colour target's compression words are no backing of its Entry (they change every frame), so they are kept here.
    pub(in crate::gpu::native_frame::images) color_meta: HashMap<u64, (u64, u64)>,
    /// Per colour slot, the (target, lo, hi, surface epoch) of the DCC write last put, so a repeat of it is one comparison.
    pub(in crate::gpu::native_frame::images) color_meta_last: [Option<(u64, u64, u64, u64)>; 8],
    /// The layers of a depth partner (by its base) marked by nothing but the HTILE words a write put over them, while the image held proven contents
    /// and no command had written it (`alias/htile.rs`, ALIAS-07b): an uncompressed word over them leaves the plane bytes standing. Any other
    /// mark of the partner forgets the entry (`apply_marks`).
    pub(in crate::gpu::native_frame::images) htile_owed: HashMap<u64, BTreeSet<u32>>,
    /// The colour targets (by base) a draw being recorded writes one constant word into every dword of (`alias/psword.rs`, ALIAS-07c), armed by
    /// `arm_color_word` and gone when the draw's writes are reported.
    pub(in crate::gpu::native_frame::images) write_words: Vec<(u64, u32)>,
    /// The coverproof name of why the draw being recorded has no cover proof (`ImageStore::color_cover_why`), taken by the `cover_unproven` count
    /// and gone with `disarm_color_words`.
    pub(in crate::gpu::native_frame::images) cover_why: Option<&'static str>,
    /// The layers of a depth image (by base) whose stencil plane has HTILE and is known expanded (smem 3 read at a bind, no write since), `alias/stencil_meta.rs`.
    pub(in crate::gpu::native_frame::images) stencil_expanded: HashMap<u64, BTreeSet<u32>>,
}

/// Guest byte spans `[start, end)`, sorted and disjoint.
pub(in crate::gpu::native_frame::images) type Spans = Vec<(u64, u64)>;

/// What another surface's write took from this image: the (level, layer) subresources whose bytes it reached. Reads of
/// those, not of the others, are of unproven contents until a recorded write of their own. The whole image is
/// `Entry::created_holes`.
#[derive(Clone, Debug, Default)]
pub(in crate::gpu::native_frame::images) struct AliasHoles {
    cells: BTreeSet<(u32, u32)>,
}

impl AliasHoles {
    pub(in crate::gpu::native_frame::images) fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    pub(in crate::gpu::native_frame::images) fn clear(&mut self) {
        self.cells.clear();
    }

    /// Test only: marks on these (level, layer) subresources.
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn of(cells: impl IntoIterator<Item = (u32, u32)>) -> Self {
        AliasHoles { cells: cells.into_iter().collect() }
    }

    /// The number of marked subresources.
    pub(in crate::gpu::native_frame::images) fn len(&self) -> usize {
        self.cells.len()
    }

    /// Whether a mark lies on a (level, layer) of `layer`.
    pub(in crate::gpu::native_frame::images) fn has_layer(&self, layer: u32) -> bool {
        self.cells.iter().any(|c| c.1 == layer)
    }

    /// A write that overwrote every byte of `layers` took their marks away.
    pub(in crate::gpu::native_frame::images) fn retain_layers(&mut self, layers: std::ops::Range<u32>) {
        self.cells.retain(|c| !layers.contains(&c.1));
    }
}

/// Which (level, layer) subresources of an image hold contents the image was made or left with unproven: all of them
/// (`created_holes`), or the ones an alias write reached; except the layers it holds as the device's value for a non-resident region
/// (`Layer::DeviceValue`, `Entry::device_value`): their value is the device's, not the hole pattern or what a write through an alias left,
/// so a read of one is proven (and counted, `prt_nonresident_device_value`).
#[derive(Clone, Copy, Default)]
pub(in crate::gpu::native_frame::images) struct CreatedHoles<'a> {
    whole: bool,
    alias: Option<&'a AliasHoles>,
    device: &'a [(u32, u32)],
}

/// Whether `layer` lies in the sorted disjoint runs `[first, end)` of `Entry::device_value`.
pub(in crate::gpu::native_frame::images) fn in_device_runs(runs: &[(u32, u32)], layer: u32) -> bool {
    runs.iter().any(|&(a, b)| a <= layer && layer < b)
}

impl<'a> CreatedHoles<'a> {
    /// Test only: the created holes of an image with `whole` set and `alias` marks.
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn of(whole: bool, alias: Option<&'a AliasHoles>) -> Self {
        CreatedHoles { whole, alias, device: &[] }
    }

    /// Test only: the same with `device` runs of `Layer::DeviceValue` layers.
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn with_device(whole: bool, alias: Option<&'a AliasHoles>, device: &'a [(u32, u32)]) -> Self {
        CreatedHoles { whole, alias, device }
    }

    pub(in crate::gpu::native_frame::images) fn at(&self, level: u32, layer: u32) -> bool {
        (self.whole || self.alias.is_some_and(|a| a.cells.contains(&(level, layer)))) && !in_device_runs(self.device, layer)
    }
}

impl From<bool> for CreatedHoles<'_> {
    fn from(whole: bool) -> Self {
        CreatedHoles { whole, alias: None, device: &[] }
    }
}

/// What a write reached of its surface's guest bytes.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum Reach {
    /// Not known: every byte of the surface.
    Unknown,
    Spans(Spans),
}

/// What an alias write or a creation over written bytes takes from an image.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum Marks {
    Whole,
    Cells(BTreeSet<(u32, u32)>),
}

/// The level and layer extent of a write: levels `lo..=hi` and layers (first, count). None: the levels are not known.
pub(in crate::gpu::native_frame::images) type Extent = Option<(u32, u32, (u32, u32))>;

impl Entry {
    /// Whether the image as a whole, or any subresource of it, holds contents made or left unproven.
    pub(in crate::gpu::native_frame::images) fn any_created_holes(&self) -> bool {
        self.created_holes || !self.alias_holes.is_empty()
    }

    /// The image's created holes for a read of (level, layer).
    pub(in crate::gpu::native_frame::images) fn holes(&self) -> CreatedHoles<'_> {
        CreatedHoles { whole: self.created_holes, alias: (!self.alias_holes.is_empty()).then_some(&self.alias_holes), device: &self.device_value }
    }

    pub(in crate::gpu::native_frame::images) fn holes_for_plane(&self, plane: DsPlane, layers: (u32, u32)) -> CreatedHoles<'_> {
        let mut holes = self.holes();
        if let Some(contents) = &self.depth_contents {
            if self.samples > 1 || (!self.pending.is_empty() && self.pending.iter().all(|n| matches!(n.as_str(), name::TARGET_HTILE | "target_depth" | name::TARGET_STENCIL))) {
                holes.whole = contents.missing(plane, layers);
            }
        }
        holes
    }

    /// The bytes of `level` inside one array slice, as offsets from the slice's start: from the level's own offset to the next
    /// larger offset of the chain (the tail's levels: the tail block). The whole slice where the layout does not say.
    fn level_span(&self, level: u32) -> (u64, u64) {
        let Some(slice) = self.slice else { return (0, 0) };
        if let Ok(l) = &self.layout {
            if l.slice_size == slice && l.mips.len() as u32 == self.levels {
                if let Some(m) = l.mips.get(level as usize) {
                    let end = l.mips.iter().map(|x| x.offset).filter(|o| *o > m.offset).min().unwrap_or(slice).min(slice);
                    if m.offset < end {
                        return (m.offset, end);
                    }
                }
            }
        }
        (0, slice)
    }

    /// The guest bytes of (level, layer): a span of the image's range. None when the image has no range or layer stride.
    pub(in crate::gpu::native_frame::images) fn cell_span(&self, level: u32, layer: u32) -> Option<(u64, u64)> {
        let ((lo, _), slice) = (self.range?, self.slice?);
        let (a, b) = self.level_span(level);
        let start = lo.checked_add(u64::from(layer).checked_mul(slice)?)?.checked_add(a)?;
        Some((start, start.checked_add(b - a)?))
    }

    /// The bytes a write of levels `lo..=hi` and layers (first, count) of this surface reached: per layer the span from the
    /// first of those levels' bytes to the last (a superset where levels between them lie elsewhere). A level or layer past the image,
    /// or no range, layer stride or level: unknown.
    pub(in crate::gpu::native_frame::images) fn reach(&self, extent: Extent) -> Reach {
        let Some((lo, hi, (first, count))) = extent else { return Reach::Unknown };
        let (Some((start, _)), Some(slice)) = (self.range, self.slice) else { return Reach::Unknown };
        let hi = hi.max(lo);
        let layers_end = first.saturating_add(count.max(1));
        if slice == 0 || hi >= self.levels || layers_end > self.layers {
            return Reach::Unknown;
        }
        let (mut a, mut b) = (u64::MAX, 0u64);
        for l in lo..=hi {
            let (s, e) = self.level_span(l);
            a = a.min(s);
            b = b.max(e);
        }
        let mut spans: Spans = Vec::new();
        for y in first..layers_end {
            let Some(at) = u64::from(y).checked_mul(slice).and_then(|o| start.checked_add(o)) else { return Reach::Unknown };
            let (Some(s), Some(e)) = (at.checked_add(a), at.checked_add(b)) else { return Reach::Unknown };
            match spans.last_mut() {
                Some(last) if last.1 >= s => last.1 = last.1.max(e),
                _ => spans.push((s, e)),
            }
        }
        Reach::Spans(spans)
    }

    /// The (level, layer) subresources of this image whose bytes meet `spans`; None when the image's subresources' bytes are not
    /// known (then the whole image is the answer).
    pub(in crate::gpu::native_frame::images) fn cells_meeting(&self, spans: &[(u64, u64)]) -> Option<BTreeSet<(u32, u32)>> {
        let ((lo, len), slice) = (self.range?, self.slice?);
        let (Some(first), Some(last)) = (spans.first(), spans.last()) else { return Some(BTreeSet::new()) };
        if slice == 0 {
            return None;
        }
        let end = lo.saturating_add(len);
        let mut cells = BTreeSet::new();
        if let Some(proof) = self.depth_layout {
            for &(start, stop) in spans {
                let r = GuestRange { base: start, len: stop.saturating_sub(start) };
                for (first, end) in [proof.stencil.and_then(|p| p.layers_meeting(r)), proof.metadata_layers_meeting(r)].into_iter().flatten() {
                    cells.extend((first..end).map(|y| (0, y)));
                }
            }
        }
        if last.1 <= lo || first.0 >= end {
            return Some(cells);
        }
        let y0 = first.0.saturating_sub(lo) / slice;
        let y1 = ((last.1 - 1).saturating_sub(lo) / slice).min(u64::from(self.layers.saturating_sub(1)));
        for y in y0..=y1 {
            for l in 0..self.levels {
                let (s, e) = self.cell_span(l, y as u32)?;
                // The first span that ends after the cell starts: it meets the cell when it starts before the cell ends.
                let i = spans.partition_point(|sp| sp.1 <= s);
                if spans.get(i).is_some_and(|sp| sp.0 < e) {
                    cells.insert((l, y as u32));
                }
            }
        }
        Some(cells)
    }
}

pub(super) fn alias_needs_pending(e: &Entry) -> bool {
    decide_alias_pending(&mut Evaluation::<Off>::off(), e)
}

const ALIAS_RESIDENT_ROW: RowKey<'static> = RowKey {
    family: "wifimg", owner: "images/alias.rs::take_from_partner", check: "image.alias.mark", part: "0",
    prerequisite: "alias cell and retained device-value runs",
};
const ALIAS_WHOLE_ROW: RowKey<'static> = RowKey {
    part: "1", prerequisite: "whole mark rather than cell-list", ..ALIAS_RESIDENT_ROW
};
const ALIAS_CELLS_ROW: RowKey<'static> = RowKey {
    owner: "images/alias.rs::apply_marks", part: "2",
    prerequisite: "nonempty alias-cell mark and held surface", ..ALIAS_WHOLE_ROW
};
const ALIAS_PENDING_ROW: RowKey<'static> = RowKey {
    owner: "images/alias.rs::apply_marks", check: "image.alias.nontexture_pending",
    prerequisite: "held non-texture alias and no existing reason", ..ALIAS_RESIDENT_ROW
};

#[inline(always)]
fn decide_alias_pending<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, e: &Entry) -> bool {
    if e.made == Made::Texture {
        return rdna::decide!(P, evaluation, "image.alias.pending.texture", false);
    }
    if e.pending.iter().any(|n| n == hole::IMAGE_CONTENTS_UNPROVEN) {
        return rdna::decide!(P, evaluation, "image.alias.pending.already_present", false);
    }
    rdna::decide!(P, evaluation, "image.alias.pending.add", true)
}

#[inline(always)]
fn apply_alias_pending<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, e: &mut Entry) -> bool {
    let add = decide_alias_pending(evaluation, e);
    if add {
        e.pending.push(hole::IMAGE_CONTENTS_UNPROVEN.to_string());
    }
    rdna::consume_decision!(P, evaluation, "image.alias.pending.consume", add)
}

#[inline(always)]
pub(super) fn mark_alias_pending<D: ImageDiagnostics>(diagnostics: &D, e: &mut Entry) -> bool {
    if D::WHAT_IF {
        let mut added = None;
        diagnostics.what_if(|v| {
            if let Some(mut evaluation) = v.image_evaluation(ALIAS_PENDING_ROW, ALIAS_PENDING_ROW.prerequisite) {
                added = Some(apply_alias_pending(&mut evaluation, e));
            }
        });
        if let Some(added) = added {
            return added;
        }
    }
    apply_alias_pending(&mut Evaluation::<Off>::off(), e)
}

#[path = "alias/creation.rs"]
mod creation;
#[path = "alias/handoff.rs"]
pub(in crate::gpu::native_frame::images) mod handoff;
#[path = "alias/partial.rs"]
mod partial;
#[path = "alias/meta.rs"]
mod meta;
#[path = "alias/htile.rs"]
mod htile;
#[path = "alias/stencil.rs"]
pub(in crate::gpu::native_frame::images) mod stencil;
#[path = "alias/psword.rs"]
mod psword;
#[path = "alias/stencil_meta.rs"]
mod stencil_meta;
#[path = "alias/htile_part.rs"]
mod htile_part;

/// The names `alias_htile_partial_<why>` counts (`alias/htile_part.rs`).
pub(in crate::gpu::native_frame::images) fn htile_partial_refusals() -> &'static [&'static str; 8] {
    &htile_part::REFUSALS
}

/// The names `alias_htile_word_not_proven_<name>` counts (`alias/psword.rs`).
pub(in crate::gpu::native_frame::images) fn ps_word_refusals() -> &'static [&'static str; 8] {
    &psword::REFUSALS
}
#[path = "alias/stencil_msaa.rs"]
pub(in crate::gpu::native_frame::images) mod stencil_msaa;

#[cfg(test)]
#[path = "alias/fiximgc_witnesses.rs"]
pub(crate) mod fiximgc_witnesses;

#[inline(always)]
fn decide_alias_resident<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, device_value: &[(u32, u32)], layer: u32,
) -> bool {
    if in_device_runs(device_value, layer) {
        return rdna::decide!(P, evaluation, "image.alias.resident.unmapped", false);
    }
    rdna::decide!(P, evaluation, "image.alias.resident.mapped", true)
}

#[inline(always)]
fn take_alias_resident<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, device_value: &[(u32, u32)], layer: u32,
) -> bool {
    let result = decide_alias_resident(evaluation, device_value, layer);
    rdna::consume_decision!(P, evaluation, "image.alias.resident.consume", result)
}

#[inline(always)]
fn decide_alias_extent<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, marks: &'a Marks,
) -> Option<&'a BTreeSet<(u32, u32)>> {
    match marks {
        Marks::Cells(cells) => Some(cells),
        Marks::Whole => rdna::decide!(P, evaluation, "image.alias.whole.selected", None),
    }
}

#[inline(always)]
fn take_alias_extent<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, marks: &'a Marks,
) -> Option<&'a BTreeSet<(u32, u32)>> {
    let result = decide_alias_extent(evaluation, marks);
    rdna::consume_decision!(P, evaluation, "image.alias.whole.consume", result)
}

type AliasCells<'a> = (&'a mut Entry, BTreeSet<(u32, u32)>);

#[inline(always)]
fn decide_alias_cells<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, cells: BTreeSet<(u32, u32)>,
    held: impl FnOnce() -> Option<&'a mut Entry>,
) -> Option<AliasCells<'a>> {
    if cells.is_empty() {
        return None;
    }
    match held() {
        Some(e) => rdna::decide!(P, evaluation, "image.alias.cells.applied", Some((e, cells))),
        None => None,
    }
}

#[inline(always)]
fn take_alias_cells<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, cells: BTreeSet<(u32, u32)>,
    held: impl FnOnce() -> Option<&'a mut Entry>,
) -> Option<AliasCells<'a>> {
    let result = decide_alias_cells(evaluation, cells, held);
    rdna::consume_decision!(P, evaluation, "image.alias.cells.consume", result)
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// A write (recorded, or one a refused or skipped command would have made) of the surface at `base`, of `extent`: the bytes it
    /// reached are no longer those of the surfaces that share them at another base. Those subresources' contents are unproven
    /// until a write of their own is recorded, and what was recorded to them before no longer proves them. The one native rule
    /// for memory seen through several images (Vulkan, Memory Aliasing: a write through one alias leaves the other's
    /// contents undefined unless both are the identical image), applied to the subresources the write reached. The extent
    /// of a stencil plane's write, of a write that names no level and of any surface whose layout does not give its
    /// bytes is unknown: the whole partner image, as before. Cost: see the module text.
    pub(in crate::gpu::native_frame::images) fn alias_write_extent(&mut self, base: u64, extent: Extent) {
        self.alias_write(base, extent, false, false);
    }

    /// A write of the surface at `base` that was recorded (a draw, clear, copy or dispatch that ran): the bytes it reached are in the
    /// surface's image, so a partner over them is owed them (`alias_handoff`, `images/alias/handoff.rs`) where the PC way gives them, and
    /// keeps today's mark where it does not. Cost: see the module text; per partner of a distinct write a few comparisons and one
    /// record insert.
    pub(in crate::gpu::native_frame::images) fn alias_wrote(&mut self, base: u64, extent: Extent) {
        self.alias_write(base, extent, true, true);
    }

    /// A write of the surface at `base` that ran and wrote only part of the cells it names (a rectangle, a store of unproven extent, a
    /// surface-wide write whose cells are not told apart): ALIAS-11. A partner is owed the cells whole when each of those cells held the
    /// memory's newest bytes just before the write (`writer_cells_hold_memory`, `images/alias/partial.rs`), because then the cell of the
    /// writer's image equals the memory after the write; any other cell keeps today's mark. Cost: `alias_wrote`'s, plus one ledger lookup
    /// and one owed lookup per cell named, only while the surface has partners.
    pub(in crate::gpu::native_frame::images) fn alias_wrote_part(&mut self, base: u64, extent: Extent) {
        self.alias_write(base, extent, true, false);
    }

    fn alias_write(&mut self, base: u64, extent: Extent, ran: bool, whole: bool) {
        let canon = self.canon(base);
        // A write of the surface (or its refusal) ends what the engine knew of its metadata: the console may compress it again (ALIAS-12).
        self.meta_reset_image(canon);
        // A write through the depth image's stencil plane (the plane's own T# base, `canon != base`) names the plane's layers, not the depth
        // image's cells: ALIAS-09, a partner is marked by the plane's bytes of those layers (`put_homes`), not the whole image.
        let plane_layers = if canon == base { None } else { extent.map(|(_, _, layers)| layers) };
        let extent = if canon == base { extent } else { None };
        let key = (canon, if canon == base { extent } else { plane_layers.map(|l| (u32::MAX, u32::MAX, l)) });
        // A repeat is skipped only when the homes table says it is a repeat of this frame's last write with nothing put since:
        // `alias_last` outlives the frame, and the first write of a frame by the surface that wrote last in the one before
        // was skipped though the partners made since hold the save's bytes (COVERAGE mem-0016).
        if std::mem::replace(&mut self.aliases.alias_last, key) == key && self.contents.ledger.homes.is_repeat(key) {
            return;
        }
        let Some((spans, exact)) = self.put_homes(canon, extent, canon != base, plane_layers) else {
            // The surface's layout gives no bytes: the write reached bytes nobody can place (COVERAGE mem-0014).
            self.contents.ledger.homes.set_last(key);
            self.unplaced_write(canon);
            return;
        };
        self.contents.ledger.homes.set_last(key);
        self.shadow_parked_by(canon, &spans);
        self.dcc_overwritten(canon, &spans);
        let Some(partners) = self.aliases.overlap.get(&canon).cloned() else { return };
        // The bytes the write reached, cell by cell, when the extent names them (a handoff gives a partner these and no others).
        let exact = (ran && exact && canon == base).then(|| spans.clone());
        let reach = self.active.surfaces.get(&canon).map_or(Reach::Unknown, |e| {
            if e.depth_layout.is_some() {
                Reach::Spans(spans)
            } else {
                e.reach(extent)
            }
        });
        // A write of this surface that reaches bytes it is owed (the refill before the write did not run): those cells keep today's mark.
        if self.refills.refill.stale.get(&canon).is_some_and(|r| !r.alias.is_empty()) {
            // A recorded write of whole cells (`exact`) overwrites every byte of them: the debts over them are simply paid.
            self.alias_own_debt(canon, &reach, exact.is_some() && whole);
        }
        // A write of part of its cells hands them over only when each held the memory's newest bytes before it (Vulkan, Memory Aliasing: the
        // writer's image is the one whose bytes the memory then holds, whole cell by whole cell).
        let exact = exact.filter(|_| whole || self.writer_cells_hold_memory(canon, extent));
        for b in partners {
            let reached = exact.as_deref().or(match &reach { Reach::Spans(s) => Some(s.as_slice()), Reach::Unknown => None });
            let mut htile_only = BTreeSet::new();
            if let Some(spans) = reached {
                self.count_htile_varying(b, spans);
                self.htile_word_owed(canon, b, spans);
                htile_only = self.htile_only_layers(b, spans);
            }
            if let Some(spans) = &exact && let Some(rest) = self.alias_handoff(canon, b, spans) {
                if !rest.is_empty() {
                    self.take_from_partner(b, Marks::Cells(rest));
                }
                self.htile_owed_add(b, htile_only);
                continue;
            }
            // Today's mark of everything the write met, the stencil plane too: counted.
            if let Some(spans) = reached {
                self.count_stencil_kept(b, spans);
            }
            let Some(p) = self.active.surfaces.get(&b) else { continue };
            let marks = match &reach {
                Reach::Unknown => Marks::Whole,
                Reach::Spans(spans) => p.cells_meeting(spans).map_or(Marks::Whole, Marks::Cells),
            };
            self.take_from_partner(b, marks);
            self.htile_owed_add(b, htile_only);
        }
    }

    pub(in crate::gpu::native_frame::images) fn alias_depth_dependencies(&mut self, base: u64, layers: (u32, u32), aspects: vk::ImageAspectFlags) {
        let Some(layout) = self.active.surfaces.get(&base).and_then(|e| e.depth_layout) else { return };
        // `written_dependencies` is [the stencil plane, the HTILE words]: ALIAS-13 counts the HTILE words (index 1) a partner is met by.
        for (index, r) in layout.written_dependencies(layers, aspects).into_iter().enumerate().filter_map(|(i, r)| r.map(|r| (i, r))) {
            let end = r.base + r.len;
            self.contents.ledger.homes.put(r.base, end, Home::Unknown(name::IMAGE_GUEST_DEPTH_UNSERVED), crate::gpu::native_frame::images::issue::arena::write_stamp());
            self.shadow_parked(r.base, end);
            self.fills_subtract(r.base, end);
            self.refills.meta.subtract(r.base, end);
            self.meta_writes_note(r.base, end);
            // The DB's words (the stencil plane's bytes or the HTILE words) over a colour target's DCC words (ALIAS-08b).
            self.dcc_overwritten(base, &[(r.base, end)]);
            if let Some(partners) = self.aliases.overlap.get(&base).cloned() {
                for partner in partners {
                    if let Some(e) = self.active.surfaces.get(&partner) {
                        let marks = e.cells_meeting(&[(r.base, end)]).map_or(Marks::Whole, Marks::Cells);
                        // ALIAS-13: the bytes are the DB's compression words (a native engine does not make them, and a colour or other depth image
                        // over them is unproven by them): the mark is today's, counted. The native answer for the target is the cover proof (fixm6a1).
                        if index == 1 && !matches!(&marks, Marks::Cells(c) if c.is_empty()) {
                            self.refills.refill.alias3.htile_by_db += 1;
                        }
                        // ALIAS-09a: the stencil plane's bytes over a colour partner are owed it by the stencil aspect copy (`alias/stencil.rs`).
                        if index == 0 && self.stencil_owe(base, partner, r.base, end) {
                            continue;
                        }
                        self.take_from_partner(partner, marks);
                    }
                }
            }
        }
    }

    /// What a write that reached `marks` of the surface at `b` takes from it: the recorded rows and covers of those subresources (the whole
    /// image: of every one) no longer prove them, and a read of one is `image_contents_unproven` until a write of its own is recorded.
    pub(in crate::gpu::native_frame::images) fn take_from_partner(&mut self, b: u64, marks: Marks) {
        use crate::gpu::native_frame::issue::allwhy::what_if::wifimg as w;
        // A write through another alias cannot change what a non-resident layer of the partner gives: the memory is not mapped (Vulkan, a sparse
        // image's non-resident region reads "as if the resource was populated with 0"; the write is discarded), so those cells keep the device's value.
        let marks = match marks {
            Marks::Cells(cells) => match self.active.surfaces.get(&b) {
                Some(e) if !e.device_value.is_empty() => Marks::Cells(cells.into_iter().filter(|c| {
                    w::with_image_evaluation(&self.contents.ledger.diagnostics, ALIAS_RESIDENT_ROW,
                        ALIAS_RESIDENT_ROW.prerequisite, |evaluation| take_alias_resident(evaluation, &e.device_value, c.1),
                        || take_alias_resident(&mut Evaluation::<Off>::off(), &e.device_value, c.1))
                }).collect()),
                _ => Marks::Cells(cells),
            },
            whole => whole,
        };
        let cells = w::with_image_evaluation(&self.contents.ledger.diagnostics, ALIAS_WHOLE_ROW,
            ALIAS_WHOLE_ROW.prerequisite, |evaluation| take_alias_extent(evaluation, &marks),
            || take_alias_extent(&mut Evaluation::<Off>::off(), &marks));
        if let Some(cells) = cells {
            for k in cells {
                self.contents.ledger.unprove_cell(&(b, k.0, k.1));
            }
        } else {
            let rows: Vec<(u64, u32, u32)> = self.contents.ledger.recorded.range((b, 0, 0)..=(b, u32::MAX, u32::MAX)).copied().collect();
            for k in rows {
                self.contents.ledger.unprove_cell(&k);
            }
            self.contents.ledger.discard_cover(b);
        }
        self.apply_marks(b, marks);
    }

    /// A write through the surface at `canon`, whose layout gives no bytes (no range or no layer stride): it reached bytes of unknown
    /// place, so no other surface can be said to be unreached (Vulkan, "Memory Aliasing": a write through one alias leaves the contents of
    /// another undefined where they share memory). Every other surface is unproven whole, as a write of unknown extent unproves its
    /// partners. The homes table cannot place the write (counted, `WriteHomes::unplaced`); a read of one of those surfaces is then
    /// refused by the name of its own unproven contents. Cost: one pass over the store's surfaces and their rows, once per distinct
    /// write of such a surface (a repeat with nothing put since is skipped); none while no surface lacks a layout.
    fn unplaced_write(&mut self, canon: u64) {
        self.contents.ledger.homes.unplaced += 1;
        self.contents.ledger.log_removal(canon, "homes: a write through a surface whose layout gives no bytes reached bytes of unknown place: every other surface is unproven whole (COVERAGE mem-0014; the dump counts them)".to_string());
        let others: Vec<u64> = self.active.surfaces.keys().copied().filter(|b| *b != canon).collect();
        for b in others {
            self.take_from_partner(b, Marks::Whole);
        }
    }

    /// Puts the guest bytes a write of `canon` reached into the homes table (`ledger/homes.rs`), at the next stamp of the one write
    /// clock: per (level, layer) cell where the write names its levels and layers (at most [`CELL_LIMIT`] cells), else the surface's
    /// whole range as one piece. None: the surface's layout gives no bytes (no range or layer stride), so the write has no span to
    /// put (`unplaced_write`). Returns the spans put (sorted, may touch). Cost: one map cut and insert per cell, one per write of a
    /// surface not written just before.
    fn put_homes(&mut self, canon: u64, extent: Extent, plane: bool, plane_layers: Option<(u32, u32)>) -> Option<(Spans, bool)> {
        let stamp = crate::gpu::native_frame::images::issue::arena::write_stamp();
        let Some(e) = self.active.surfaces.get(&canon) else { return Some((Vec::new(), false)) };
        // Whether the spans are the bytes of the cells the extent names, one span per cell.
        let mut exact = false;
        let (Some((lo, len)), Some(slice)) = (e.range, e.slice) else { return None };
        let whole = |h: &mut WriteHomes, a: u64, b: u64| h.put(a, b, Home::Surface { base: canon }, stamp);
        let mut spans: Spans = Vec::new();
        match extent {
            Some((l0, l1, (first, count))) if slice > 0 && l1.max(l0) < e.levels && first.saturating_add(count.max(1)) <= e.layers => {
                let (l1, last) = (l1.max(l0), first + count.max(1));
                if ((l1 - l0 + 1) as usize).saturating_mul((last - first) as usize) <= CELL_LIMIT {
                    exact = true;
                    for y in first..last {
                        for l in l0..=l1 {
                            if let Some((a, b)) = e.cell_span(l, y) {
                                self.contents.ledger.homes.put(a, b, Home::Cell { base: canon, level: l, layer: y }, stamp);
                                spans.push((a, b));
                            } else {
                                exact = false;
                            }
                        }
                    }
                } else {
                    // Past the cell limit the homes table gets the merged spans, not one piece a cell; the handoff still gets every cell's
                    // span (one pass over the cells, the order `cells_meeting` already pays), so a big write is exact too (ALIAS-11).
                    exact = true;
                    let mut cells: Vec<(u64, u64)> = Vec::new();
                    for y in first..last {
                        for l in l0..=l1 {
                            match e.cell_span(l, y) {
                                Some(c) => cells.push(c),
                                None => exact = false,
                            }
                        }
                    }
                    cells.sort_unstable();
                    for (a, b) in cells {
                        match spans.last_mut() {
                            Some(last) if last.1 >= a => last.1 = last.1.max(b),
                            _ => spans.push((a, b)),
                        }
                    }
                    for &(a, b) in &spans {
                        whole(&mut self.contents.ledger.homes, a, b);
                    }
                }
            }
            _ => {
                // A stencil plane's write (the canon is the depth image) lies in the plane's memory; any other write that names no
                // level reached the surface's range.
                // With the layers it names, a plain or tiled stencil plane's write reaches those layers' bytes only (`PlaneLayout::layers_range`); a
                // write that names none, or layers the plane does not have, reaches the whole plane as before.
                let (a, b) = if plane {
                    let layers = plane_layers.and_then(|(first, count)| e.depth_layout?.stencil?.layers_range(first, count.max(1)));
                    layers.map(|r| (r.base, r.base + r.len)).unwrap_or_else(|| e.stencil.map_or((lo, lo + len), |(sb, sl)| (sb, sb + sl)))
                } else {
                    (lo, lo + len)
                };
                whole(&mut self.contents.ledger.homes, a, b);
                spans.push((a, b));
            }
        }
        Some((spans, exact))
    }

    /// A recorded buffer, CP, DMA or fill write of `r`: the arena is the newest home of those bytes. The hook is
    /// `ImageStore::memory_written` (images.rs; one call after R5 has merged). Cost: one map cut and insert per write.
    pub(in crate::gpu::native_frame::images) fn homes_memory_written(&mut self, r: GuestRange) {
        let stamp = crate::gpu::native_frame::images::issue::arena::write_stamp();
        self.contents.ledger.homes.put(r.base, r.base.saturating_add(r.len), Home::Arena, stamp);
    }

    /// A skipped command would have written `r` (through an image's own binding or as a buffer store): nobody the engine can prove
    /// holds those bytes, and an image made over them is named by the writer that did not run (`read_before_write`). The hook is
    /// `ImageStore::skipped_wrote` (images.rs; one call after R5 has merged). Cost: as `homes_memory_written`.
    pub(in crate::gpu::native_frame::images) fn homes_skipped_wrote(&mut self, r: GuestRange) {
        let stamp = crate::gpu::native_frame::images::issue::arena::write_stamp();
        self.contents.ledger.homes.put(r.base, r.base.saturating_add(r.len), Home::Unknown(hole::READ_BEFORE_WRITE), stamp);
    }

    /// A write through the surface at `canon` reached `spans`: the parked images (of other bases) whose memory meets them hold
    /// stale bytes and cannot come back by `Restore`. The same mark `shadow_parked` makes for a buffer write or a recorded fill.
    /// Parked images of the writer's own base are decided by `reshape_of` (the held image's `wrote`). Cost: nothing while no image is
    /// parked, else one pass over the parked images per distinct write.
    fn shadow_parked_by(&mut self, canon: u64, spans: &[(u64, u64)]) {
        if self.contents.parked.is_empty() || spans.is_empty() {
            return;
        }
        for (b, list) in self.contents.parked.iter_mut() {
            if *b == canon {
                continue;
            }
            for p in list.iter_mut() {
                if p.e.backing_ranges().any(|(pb, pl)| spans.iter().any(|&(a, e)| pb < e && a < pb.saturating_add(pl))) {
                    p.shadowed = true;
                }
            }
        }
    }

    /// The image at `base` shares bytes another surface's write changed: the subresources of `marks` (the whole image: its
    /// contents) are unproven (a read of one is `image_contents_unproven`) until a write of their own is recorded. It is not a
    /// same-base shape change, so its own base's reshape rule still sees the image as it was.
    pub(in crate::gpu::native_frame::images) fn apply_marks(&mut self, base: u64, marks: Marks) {
        // Any mark of the partner: the HTILE words are no longer the only reason a layer is unproven (`alias/htile.rs`).
        self.aliases.htile_owed.remove(&base);
        // The layers a mark names are no longer known expanded (ALIAS-09-tiled): another surface's write reached their bytes and kept today's mark.
        match &marks {
            Marks::Whole => self.stencil_meta_forget(Some(base)),
            Marks::Cells(cells) => self.stencil_meta_forget_layers(base, cells.iter().map(|c| c.1)),
        }
        match marks {
            Marks::Whole => self.unprove_shared(base),
            Marks::Cells(cells) => {
                if cells.is_empty() {
                    return;
                }
                let mut operands = Some((cells, &mut self.active.surfaces));
                let mut marked = None;
                if D::WHAT_IF {
                    self.contents.ledger.diagnostics.what_if(|v| {
                        if let Some(mut evaluation) = v.image_evaluation(ALIAS_CELLS_ROW, ALIAS_CELLS_ROW.prerequisite) {
                            let (cells, surfaces) = operands.take().expect("one marks consumption");
                            marked = Some(take_alias_cells(&mut evaluation, cells, || surfaces.get_mut(&base)));
                        }
                    });
                }
                let marked = marked.unwrap_or_else(|| {
                    let (cells, surfaces) = operands.expect("unobserved marks");
                    take_alias_cells(&mut Evaluation::<Off>::off(), cells, || surfaces.get_mut(&base))
                });
                if let Some((e, cells)) = marked {
                    e.alias_holes.cells.extend(cells);
                    mark_alias_pending(&self.contents.ledger.diagnostics, e);
                }
            }
        }
    }

    /// What the writers of the surface at `b` have reached so far, from its ledger rows: the spans of every (level, layer) a
    /// writer recorded or was refused, or recorded before an alias write took the row away. Unknown when an earlier frame wrote it, an earlier shape wrote its bytes, a writer
    /// is known only by its attempt (no level, no layer) or there are no rows.
    fn reached_by_rows(&self, b: u64, e: &Entry) -> Reach {
        if e.native_made || e.prior_shape_wrote {
            return Reach::Unknown;
        }
        let key = |k: &(u64, u32, u32)| (k.1, k.2);
        // The rows an alias write took away (`WriteLedger::dropped`) still say where the writer reached.
        let cells: BTreeSet<(u32, u32)> = self.contents.ledger.recorded.range((b, 0, 0)..=(b, u32::MAX, u32::MAX)).chain(self.contents.ledger.refused.range((b, 0, 0)..=(b, u32::MAX, u32::MAX))).chain(self.contents.ledger.dropped.range((b, 0, 0)..=(b, u32::MAX, u32::MAX))).map(key).collect();
        let attempted_only = self.contents.ledger.attempted.range((b, 0)..=(b, u32::MAX)).any(|(_, l)| !cells.iter().any(|c| c.0 == *l));
        if cells.is_empty() || attempted_only {
            return Reach::Unknown;
        }
        let mut spans: Vec<(u64, u64)> = Vec::with_capacity(cells.len());
        for (l, y) in cells {
            match e.cell_span(l, y) {
                Some(s) => spans.push(s),
                None => return Reach::Unknown,
            }
        }
        spans.sort_unstable();
        let mut merged: Spans = Vec::with_capacity(spans.len());
        for (s, e) in spans {
            match merged.last_mut() {
                Some(last) if last.1 >= s => last.1 = last.1.max(e),
                _ => merged.push((s, e)),
            }
        }
        Reach::Spans(merged)
    }

    /// What the image just made at `base` (from the save, over bytes) takes from the surfaces that share its bytes and were written
    /// (`wrote`): the subresources their writers' rows reach, or the whole image where a writer's extent is not known. None:
    /// no partner was written, nothing is taken.
    pub(in crate::gpu::native_frame::images) fn marks_at_creation(&self, base: u64) -> Option<Marks> {
        let me = self.active.surfaces.get(&base)?;
        let mut cells: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut any = false;
        for b in self.aliases.overlap.get(&base).map(Vec::as_slice).unwrap_or_default() {
            let Some(p) = self.active.surfaces.get(b).filter(|p| self.wrote(*b, p)) else { continue };
            any = true;
            match self.reached_by_rows(*b, p) {
                Reach::Unknown => return Some(Marks::Whole),
                Reach::Spans(spans) => match me.cells_meeting(&spans) {
                    Some(c) => cells.extend(c),
                    None => return Some(Marks::Whole),
                },
            }
        }
        // Bytes a skipped command would have written through an image of its own that the store never made (mem-0127): the homes table
        // holds them as `Unknown`; an image made over them cannot say what they hold. Only what the table holds this frame.
        if let Some((rb, rl)) = me.range {
            for (a, b, h, _) in self.contents.ledger.homes.pieces(rb, rb.saturating_add(rl)) {
                if !matches!(h, Home::Unknown(_)) {
                    continue;
                }
                any = true;
                match me.cells_meeting(&[(a, b)]) {
                    Some(c) => cells.extend(c),
                    None => return Some(Marks::Whole),
                }
            }
        }
        any.then_some(Marks::Cells(cells))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::gpu::native_frame::detile::{GAME_PIPES, SurfaceDesc};

    /// The write of the old rule: a recorded whole write that only unproves what it reached (`mark_written_cover_with` without the handoff;
    /// these tests are of that rule, which a write that did not run, a part of a cell and a partner the PC way cannot give still take).
    trait OldRule {
        fn old_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32));
    }

    impl<D: ImageDiagnostics> OldRule for NativeImages<D> {
        fn old_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
            self.mark_written_cover_with(base, lo, hi, layers, Must::Whole, false);
        }
    }

    fn layout_of(sw_mode: u32, width: u32, height: u32, levels: u32, slices: u32) -> NativeLayout {
        NativeLayout::new_evidence(&SurfaceDesc { sw_mode, format: 56, width, height, levels, slices, linear_pitch: (sw_mode == 0).then(|| width.next_multiple_of(64)) }, GAME_PIPES).expect("layout")
    }

    /// A surface at `base` of the layout and `layers` layers with no device image (null handles).
    pub(in crate::gpu::native_frame::images) fn entry(base: u64, layout: NativeLayout, levels: u32, layers: u32, made: Made) -> Entry {
        let ss = layout.slice_size;
        Entry {
            cube_ok: false,
            device_value: Vec::new(),
            sparse: None,
            srgb_pair: None,
            dense: None,
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            format: vk::Format::R8G8B8A8_UNORM,
            width: 512,
            height: 512,
            levels,
            layers,
            sw_mode: layout.sw,
            depth: 1,
            volume: false,
            aspect: vk::ImageAspectFlags::COLOR,
            made,
            views: HashMap::new(),
            last: None,
            bound_writer: None,
            pending: Vec::new(),
            deferred: Vec::new(),
            filled: (0, levels - 1),
            metadata: false,
            dcc: false,
            touched: 0,
            native_made: false,
            created_holes: false,
            prior_shape_wrote: false,
            stale: false,
            incomplete: false,
            saved_gpu: false,
            range: Some((base, ss * u64::from(layers))),
            slice: Some(ss),
            slice_extent: None,
            stencil: None,
            layout: Ok(layout),
            stencil_hole: false,
            stencil_fill: None,
            stencil_absorbed: false,
            stencil_served: None,
            stencil_tiled: false,
            stencil_sw_mode: 0,
            depth_layout: None,
            depth_contents: None,
            samples: 1,
            msaa_storage: false,
            msaa_attach: false,
            feedback: Feedback::No,
            locations: false,
            alias_holes: AliasHoles::default(),
        }
    }

    const A: u64 = 0x1000_0000;

    fn colorload_fixture() -> (std::mem::ManuallyDrop<NativeImages>, Surface, FrameStart) {
        let mut images = NativeImages::new();
        let mut e = entry(A, layout_of(27, 512, 512, 1, 4), 1, 4, Made::Color);
        e.created_holes = true;
        images.surf_insert(A, e);
        let frame = FrameStart { frame: 1, changed: Arc::default(), prev: PrevWrites::default(), memory: Arc::default() };
        let surface = covpairs_binding(&images, A);
        (std::mem::ManuallyDrop::new(images), surface, frame)
    }

    #[test]
    fn what_if_read_view_and_carried_color_check_each_cell() {
        use super::super::super::{
            compute::At,
            issue::allwhy::what_if::{Outcome, Scope, wifdraw::{Visit, test_checks}},
        };
        let (mut images, _, clean) = colorload_fixture();
        images.old_levels(A, 0, 0, (0, 2));
        images.refused_write_levels(A, 0, 0, (1, 1));
        let at = At { queue: 2, submit: 1, seq: 4, packet: 0 };
        let mut scope = Scope::default();
        let mut visit = Visit { at, scope: &mut scope };
        images.visit_read_view(A, 0, 0, (0, 2), &mut visit);
        let rows = test_checks(&scope, at, "draw.attachment.non_attachment_views");
        assert_eq!(rows, [(0, Outcome::Exact(true), Some(0)), (0, Outcome::Exact(false), Some(1))]);
        assert!(images.unproven_view(A, A, 0, 0, (0, 1)).is_none());
        assert!(images.unproven_view(A, A, 0, 0, (1, 1)).is_some());
        images.old_levels(A, 0, 0, (1, 1));
        images.visit_carried_cover(&clean, None, &mut scope);
        assert_eq!(scope.draw_carry.len(), 2);
        assert!(scope.draw_carry.iter().all(|c| c.verdict.is_ok()));
        let mut changed = clean;
        let (base, end) = images.active.surfaces[&A].cell_span(0, 1).expect("second layer span");
        Arc::make_mut(&mut changed.prev.ranges).add(base, end);
        let mut scope = Scope::default();
        images.visit_carried_cover(&changed, None, &mut scope);
        let probed: BTreeMap<_, _> = scope.draw_carry.iter().map(|c| (c.key, c.verdict.is_ok())).collect();
        assert_eq!(probed[&(A, 0, 0)], true);
        assert_eq!(probed[&(A, 0, 1)], false);
        images.begin_write_frame(&changed);
        for (cell, kept) in probed {
            assert_eq!(images.contents.ledger.cover_full(&cell), kept);
        }
    }

    #[test]
    fn colorload_carries_clear_and_scissor_cover_per_layer() {
        let (mut images, surface, frame) = colorload_fixture();
        let full = (0, 0, 512, 512);
        let left = (0, 0, 256, 512);
        let right = (256, 0, 512, 512);
        let rect = |rect| Must::Rect { rect, extent: (512, 512) };
        let check = |images: &NativeImages, layer, rect| images.color_attachment_holes(&surface, layer, rect);

        assert_eq!(check(&images, 1, full)[0].name, hole::IMAGE_CONTENTS_UNPROVEN);
        images.old_levels(A, 0, 0, (0, 2)); // Proved clear of the first two layers.
        images.mark_written_cover(A, 0, 0, (2, 1), rect(left));
        images.refused_write_levels(A, 0, 0, (0, 1));
        assert_eq!(check(&images, 0, full)[0].name, hole::READ_BEFORE_WRITE);
        assert!(check(&images, 1, full).is_empty());

        images.begin_write_frame(&frame);
        assert!(!images.contents.ledger.is_recorded(A), "previous contents are not current-frame writes");
        assert!(!check(&images, 0, full).is_empty());
        assert!(check(&images, 1, full).is_empty());
        assert!(check(&images, 2, left).is_empty());
        assert!(!check(&images, 2, full).is_empty());
        assert!(!check(&images, 3, full).is_empty());
        images.mark_written_cover(A, 0, 0, (2, 1), rect(right));
        assert!(check(&images, 2, full).is_empty(), "disjoint writes to the same layer complete the render area");
        images.refused_write_levels(A, 0, 0, (2, 1));
        images.mark_written_cover(A, 0, 0, (2, 1), rect(right));
        assert_eq!(check(&images, 2, full)[0].name, hole::READ_BEFORE_WRITE);
        assert!(check(&images, 2, right).is_empty());
        done(std::mem::ManuallyDrop::into_inner(images));
    }

    #[test]
    fn colorload_loses_the_cover_on_changed_bytes_alias_or_replacement() {
        let (mut images, surface, mut frame) = colorload_fixture();
        let full = (0, 0, 512, 512);
        let check = |images: &NativeImages, layer| images.color_attachment_holes(&surface, layer, full);
        images.old_levels(A, 0, 0, (0, 4));
        let slice = images.active.surfaces[&A].slice.unwrap();
        Arc::make_mut(&mut frame.changed).insert(A + slice);
        Arc::make_mut(&mut frame.prev.ranges).add(A + 2 * slice, A + 2 * slice + 8);
        images.begin_write_frame(&frame);
        assert!(check(&images, 0).is_empty());
        assert!(!check(&images, 1).is_empty());
        assert!(!check(&images, 2).is_empty());
        assert!(check(&images, 3).is_empty());

        images.take_from_partner(A, Marks::Cells([(0, 0)].into_iter().collect()));
        assert!(!check(&images, 0).is_empty());
        assert!(check(&images, 3).is_empty());
        images.retire(A);
        let mut replacement = entry(A, layout_of(27, 512, 512, 1, 4), 1, 4, Made::Color);
        replacement.created_holes = true;
        images.surf_insert(A, replacement);
        assert!(!check(&images, 3).is_empty());
        images.retirement.graveyard.clear();
        done(std::mem::ManuallyDrop::into_inner(images));
    }

    #[test]
    fn colorload_saved_contents_require_initialization_and_keep_the_same_read_rules() {
        let (mut images, surface, _) = colorload_fixture();
        let full = (0, 0, 512, 512);
        let e = images.active.surfaces.get_mut(&A).unwrap();
        e.created_holes = false;
        assert_eq!(images.color_attachment_holes(&surface, 0, full)[0].name, hole::IMAGE_CONTENTS_UNPROVEN);
        images.contents.ledger.initialize_cell((A, 0, 0));
        assert!(images.color_attachment_holes(&surface, 0, full).is_empty());
        assert!(!images.contents.ledger.is_recorded(A));
        let e = images.active.surfaces.get_mut(&A).unwrap();
        e.levels = 2;
        e.filled = (1, 1);
        assert_eq!(images.color_attachment_holes(&surface, 1, full)[0].name, hole::IMAGE_CONTENTS_UNPROVEN);
        assert!(images.color_attachment_holes(&surface, 0, (16, 16, 16, 16)).is_empty());
        done(std::mem::ManuallyDrop::into_inner(images));
    }

    #[test]
    fn colorload_store_publication_and_all_color_readers_use_the_same_cells() {
        let (mut images, surface, frame) = colorload_fixture();
        let base = surface.base;
        let first = compute::At { queue: 3, submit: 5, packet: 0, seq: 7 };
        let last = compute::At { seq: 8, ..first };
        let end = Arc::new(crate::gpu::native_frame::draw::color_pass::End::new(first, 19));
        let target = crate::gpu::native_frame::draw::color_pass::Read { surface, level: 0, layers: (0, 1), samples: 1 };
        let full = (0, 0, 512, 512);
        let left = (0, 0, 256, 512);
        let right = (256, 0, 512, 512);
        images.active.surfaces.get_mut(&base).unwrap().last = Some(surface);
        images.contents.ledger.initialize_cell((base, 0, 0));
        assert_eq!(images.display_source(base), Ok(None));
        images.record_color_stores(&[Some(target)], &end, last);
        let pending = "color_attachment_store_pending";
        assert_eq!(images.color_attachment_holes(&surface, 0, full)[0].name, pending);
        assert_eq!(images.unproven_contents(base, 0, 0, (0, 1)), Some((pending, 0)));
        assert_eq!(images.dump_facts(base, 0, 0).unwrap().unproven, Some((pending, false)));
        assert_eq!(images.display_source(base), Err(crate::gpu::native_frame::draw::refusal::COLOR_LOAD_UNPROVEN));
        let store = images.contents.ledger.last_color_store((base, 0, 0)).unwrap();
        assert!(matches!(store, ColorStore::Raster { last: a, end } if *a == last && (end.first, end.recording) == (first, 19)));

        end.finish();
        end.finish();
        assert!(images.color_attachment_holes(&surface, 0, full).is_empty());
        assert_eq!(images.unproven_contents(base, 0, 0, (0, 1)), None);
        assert_eq!(images.display_source(base), Ok(Some(surface)));
        assert!(images.unproven_contents(base, 0, 0, (1, 1)).is_some());

        images.refuse_color_area(base, 0, (0, 1), left);
        assert!(images.color_attachment_holes(&surface, 0, right).is_empty());
        assert!(images.color_attachment_holes(&surface, 0, full).iter().any(|h| h.name == hole::READ_BEFORE_WRITE));
        assert!(images.unproven_contents(base, 0, 0, (0, 1)).is_some());
        images.mark_written_cover(base, 0, 0, (0, 1), Must::Rect { rect: left, extent: (512, 512) });
        assert!(images.color_attachment_holes(&surface, 0, full).is_empty());
        images.begin_write_frame(&frame);
        assert_eq!(images.display_source(base), Ok(None));
        assert!(images.color_attachment_holes(&surface, 0, full).is_empty());
        done(std::mem::ManuallyDrop::into_inner(images));
    }

    #[test]
    fn colorload_dcc_slice_clear_is_validated_without_consuming_other_slots() {
        use crate::gpu::native_frame::images::target_spec::{MetaBind, MetaKind};
        let (mut images, surface, _) = colorload_fixture();
        let lo = A + 0x1000_0000;
        let target = TargetSpec { base: A, format: vk::Format::R8G8B8A8_UINT, width: 512, height: 512, layers: 4,
            slice: 1, slice_count: 1, sw_mode: 27, compressed: true, stencil: false, stencil_base: 0,
            stencil_tiled: false, stencil_sw_mode: 0, samples: 1, mip: 0, levels: 1, form: ColorForm::Plain };
        let meta = MetaBind { base: lo, size: Ok(0x400), pipe_aligned: true,
            kind: MetaKind::Dcc { comp_swap: 0, words: [0x0403_0201, 0], shared: false } };
        let mut regs = Regs::unwritten();
        let check = |images: &NativeImages, regs: &Regs| images.color_clear_job(regs, 0, target, surface.image, meta);
        assert!(check(&images, &regs).unwrap().is_none());
        images.refills.meta.add(lo + 0x100, lo + 0x200, 0x2020_2020);
        assert_eq!(check(&images, &regs).err(), Some(metaclear::name::CLEAR_WORD_UNPROVEN));
        assert!(regs.write_by_addr(0x28C8C, 0x0403_0201));
        let clear = check(&images, &regs).unwrap().unwrap();
        assert_eq!(clear.bits(), [1, 2, 3, 4]);
        assert_eq!(images.validate_color_clears(&[clear]), Ok(()));
        assert!(images.validate_color_clears(&[clear, clear]).is_err());
        assert_eq!(images.validate_color_clears(&[clear]), Ok(()), "a rejected plan consumed nothing");
        images.take_color_clear(&clear);
        assert!(check(&images, &regs).unwrap().is_none());
        images.complete_color_clear(clear, None);
        assert!(matches!(images.contents.ledger.last_color_store((A, 0, 1)), Some(ColorStore::Dcc { index: 0, end: None })));
        let area = (0, 0, 512, 512);
        assert!(images.color_attachment_holes(&surface, 1, area).is_empty());
        assert!(!images.color_attachment_holes(&surface, 0, area).is_empty());
        assert!(!images.color_attachment_holes(&surface, 2, area).is_empty());
        done(std::mem::ManuallyDrop::into_inner(images));
    }

    /// covcb2t2m R5: the DCC fill of a chain target is one fill of the chain's whole metadata (`dcc_size_chain`, every level of every layer): taken
    /// whole it is a clear job; a fill of a part of it (one level's blocks) is `fill_partial` by name, never a clear of some of the levels.
    #[test]
    fn covcb2t2m_dcc_chain_fill_is_whole_or_named_partial() {
        use crate::gpu::native_frame::images::target_spec::{MetaBind, MetaKind};
        let (mut images, surface, _) = colorload_fixture();
        let lo = A + 0x1000_0000;
        let target = TargetSpec { base: A, format: vk::Format::R8G8B8A8_UINT, width: 512, height: 512, layers: 4,
            slice: 0, slice_count: 4, sw_mode: 27, compressed: true, stencil: false, stencil_base: 0,
            stencil_tiled: false, stencil_sw_mode: 0, samples: 1, mip: 1, levels: 3, form: ColorForm::Plain };
        let meta = MetaBind { base: lo, size: Ok(0x400), pipe_aligned: true,
            kind: MetaKind::Dcc { comp_swap: 0, words: [0x0403_0201, 0], shared: false } };
        let regs = Regs::unwritten();
        images.refills.meta.add(lo, lo + 0x200, 0x0000_0000);
        assert_eq!(images.color_clear_job(&regs, 0, target, surface.image, meta).err(), Some(metaclear::name::FILL_PARTIAL));
        images.refills.meta.add(lo, lo + 0x400, 0x0000_0000);
        assert!(images.color_clear_job(&regs, 0, target, surface.image, meta).unwrap().is_some());
        done(std::mem::ManuallyDrop::into_inner(images));
    }

    /// covcb (CB_COLOR_CONTROL.MODE 2 and 6): the words a register clear (DCC code 0x20) was applied with are recorded when the clear is completed,
    /// and a fast-clear eliminate or DCC decompress pass over that target with other CB_COLORn_CLEAR_WORD0/1 is told apart from one with the same
    /// words, another target, an unbound slot, and a clear that was not a register clear (a record is dropped by the next clear of the target).
    #[test]
    fn covcb_register_clear_words_are_recorded_and_a_changed_word_is_told() {
        use crate::gpu::native_frame::images::target_spec::{MetaBind, MetaKind};
        let (mut images, surface, _) = colorload_fixture();
        let lo = A + 0x1000_0000;
        let target = TargetSpec { base: A, format: vk::Format::R8G8B8A8_UINT, width: 512, height: 512, layers: 4,
            slice: 1, slice_count: 1, sw_mode: 27, compressed: true, stencil: false, stencil_base: 0,
            stencil_tiled: false, stencil_sw_mode: 0, samples: 1, mip: 0, levels: 1, form: ColorForm::Plain };
        let meta = MetaBind { base: lo, size: Ok(0x400), pipe_aligned: true,
            kind: MetaKind::Dcc { comp_swap: 0, words: [0x0403_0201, 0], shared: false } };
        let mut regs = Regs::unwritten();
        // Slot 0 binds the target, slot 1 another surface, slot 2 is unbound (FORMAT 0).
        for (slot, base, format) in [(0u32, A, 10u32), (1, A + 0x4000_0000, 10), (2, A, 0)] {
            assert!(regs.write_by_addr(0x28C60 + 0x3C * slot, (base >> 8) as u32));
            assert!(regs.write_by_addr(0x28E40 + 4 * slot, ((base >> 40) & 0xFF) as u32));
            assert!(regs.write_by_addr(0x28C70 + 0x3C * slot, format << 2));
            assert!(regs.write_by_addr(0x28C8C + 0x3C * slot, 0x0403_0201));
            assert!(regs.write_by_addr(0x28C90 + 0x3C * slot, 0));
        }
        // No clear applied yet: nothing to differ from.
        assert!(!images.register_clear_words_changed(&regs));
        images.refills.meta.add(lo + 0x100, lo + 0x200, 0x2020_2020);
        let clear = images.color_clear_job(&regs, 0, target, surface.image, meta).unwrap().unwrap();
        images.take_color_clear(&clear);
        images.complete_color_clear(clear, None);
        // The words in force at the fill: the pass expands the same colour.
        assert!(!images.register_clear_words_changed(&regs));
        // Another word0 or word1 on the slot that holds the target, either one: the card would expand it with the new colour.
        for (addr, word) in [(0x28C8Cu32, 0x0403_0202u32), (0x28C90, 1), (0x28C8C, 0)] {
            let mut changed = regs.clone();
            assert!(changed.write_by_addr(addr, word));
            assert!(images.register_clear_words_changed(&changed), "{addr:#x} {word:#x}");
        }
        // The words of a slot that does not hold the target (another surface, or no format) do not matter.
        for slot in [1u32, 2] {
            let mut other = regs.clone();
            assert!(other.write_by_addr(0x28C8C + 0x3C * slot, 0x1111_1111));
            assert!(!images.register_clear_words_changed(&other), "slot {slot}");
        }
        // A clear that is no register clear drops the record of its target: nothing to differ from afterwards.
        images.refills.meta.add(lo + 0x100, lo + 0x200, 0x4040_4040);
        let alpha_clear = images.color_clear_job(&regs, 0, target, surface.image, meta).unwrap().unwrap();
        images.take_color_clear(&alpha_clear);
        images.complete_color_clear(alpha_clear, None);
        let mut changed = regs.clone();
        assert!(changed.write_by_addr(0x28C8C, 0x7777_7777));
        assert!(!images.register_clear_words_changed(&changed));
        done(std::mem::ManuallyDrop::into_inner(images));
    }

    /// covcb2m2, covcb2m3 (fast clears through CMASK): the CMASK plane of a colour target with no DCC is the clearing metadata. The all zero word
    /// (`CMASK_MSAA_FMASK_CLEAR_0_COLOR_CLEAR_REG`, and the one sample `CMASK_NOAA_COLOR_CLEAR_REG`) over the bound slice's bytes is a clear to the colour in
    /// CB_COLORn_CLEAR_WORD0/1 (the words are recorded like DCC code 0x20's, so an eliminate pass over other words is told). The expanded and uncompressed
    /// codes are no clear and no hole (no job; the bind takes the fill); FMASK-cleared-to-0 with no clear beside it and every code no source names are the named
    /// holes, with nothing taken by a rejected plan; a fill that holds part of the slice is partial.
    #[test]
    fn covcb2m2_cmask_fast_clear_is_a_register_clear() {
        use crate::gpu::native_frame::images::target_spec::{MetaBind, MetaKind};
        let (mut images, surface, _) = colorload_fixture();
        let lo = A + 0x1000_0000;
        let target = |samples| TargetSpec { base: A, format: vk::Format::R8G8B8A8_UINT, width: 512, height: 512, layers: 4,
            slice: 1, slice_count: 1, sw_mode: 24, compressed: true, stencil: false, stencil_base: 0,
            stencil_tiled: false, stencil_sw_mode: 0, samples, mip: 0, levels: 1, form: ColorForm::Plain };
        let meta = |samples| MetaBind { base: lo, size: Ok(0x400), pipe_aligned: true,
            kind: MetaKind::Cmask { comp_swap: 0, words: [0x0403_0201, 0], samples } };
        let mut regs = Regs::unwritten();
        for (slot, format) in [(0u32, 10u32)] {
            assert!(regs.write_by_addr(0x28C60 + 0x3C * slot, (A >> 8) as u32));
            assert!(regs.write_by_addr(0x28E40 + 4 * slot, ((A >> 40) & 0xFF) as u32));
            assert!(regs.write_by_addr(0x28C70 + 0x3C * slot, format << 2));
            assert!(regs.write_by_addr(0x28C8C + 0x3C * slot, 0x0403_0201));
            assert!(regs.write_by_addr(0x28C90 + 0x3C * slot, 0));
        }
        let job = |images: &NativeImages, regs: &Regs, samples: u32| images.color_clear_job(regs, 0, target(samples), surface.image, meta(samples));
        assert!(job(&images, &regs, 4).unwrap().is_none(), "no pending fill");
        // The states that leave the colours as they are are no job: the fill is not a clear (the bind takes it).
        for (word, samples) in [(0xDDDD_DDDDu32, 2u32), (0xEEEE_EEEE, 4), (0xFFFF_FFFF, 8), (0xFFFF_FFFF, 1), (0xCCCC_CCCC, 4), (0xCCCC_CCCC, 8)] {
            images.refills.meta.add(lo + 0x100, lo + 0x200, word);
            assert!(job(&images, &regs, samples).unwrap().is_none(), "{word:#x} {samples}x");
        }
        // FMASK cleared to 0 with no clear beside it is no clear (the bind gathers the samples from sample 0, `meta_cmask_unchanged`); every code no source gives a
        // meaning for: named, whatever the count. Tiles in different states are placed tile by tile (covcb2m4, `partclear.rs`): the whole clear job leaves them as a fill of tiles.
        for (word, samples, why) in [(0xDDDD_DDDDu32, 4u32, metaclear::name::CMASK_CODE_UNNAMED),
            (0xEEEE_EEEE, 2, metaclear::name::CMASK_CODE_UNNAMED), (0xFFFF_FFFF, 4, metaclear::name::CMASK_CODE_UNNAMED), (0x1111_1111, 4, metaclear::name::CMASK_CODE_UNNAMED),
            (0xCCCC_CCCC, 1, metaclear::name::CMASK_CODE_UNNAMED), (0x0000_0001, 4, metaclear::name::FILL_PARTIAL)] {
            images.refills.meta.add(lo + 0x100, lo + 0x200, word);
            assert_eq!(job(&images, &regs, samples).err(), Some(why), "{word:#x} {samples}x");
        }
        // The all zero word over slice 1's CMASK bytes: a register clear of that slice (one sample too).
        images.refills.meta.add(lo + 0x100, lo + 0x200, 0);
        assert_eq!(job(&images, &regs, 1).unwrap().unwrap().bits(), [1, 2, 3, 4]);
        let clear = job(&images, &regs, 4).unwrap().unwrap();
        assert_eq!(clear.bits(), [1, 2, 3, 4]);
        assert_eq!(images.validate_color_clears(&[clear]), Ok(()));
        // The words in force at the fill are recorded; an eliminate pass over other words is told.
        images.take_color_clear(&clear);
        images.complete_color_clear(clear, None);
        assert!(!images.register_clear_words_changed(&regs));
        let mut changed = regs.clone();
        assert!(changed.write_by_addr(0x28C8C, 0x0403_0202));
        assert!(images.register_clear_words_changed(&changed));
        // A fill that holds part of the slice: partial.
        images.refills.meta.add(lo + 0x100, lo + 0x180, 0);
        assert_eq!(job(&images, &regs, 4).err(), Some(metaclear::name::FILL_PARTIAL));
        done(std::mem::ManuallyDrop::into_inner(images));
    }

    #[test]
    fn allwhy_clear_claim_reports_both_failed_jobs_without_taking_other_fills() {
        use crate::gpu::native_frame::issue::allwhy::{ImageResult, ImageStage};
        use crate::gpu::native_frame::images::target_spec::{MetaBind, MetaKind};

        let mut images = NativeImages::<ImageDiagnosticsOn>::with_diagnostics();
        let mut held = entry(A, chain(), 4, 2, Made::Color);
        held.image = vk::Image::null();
        images.active.surfaces.insert(A, held);
        let target = TargetSpec { base: A, format: vk::Format::R8G8B8A8_UINT, width: 512, height: 512, layers: 2,
            slice: 0, slice_count: 1, sw_mode: 27, compressed: true, stencil: false, stencil_base: 0,
            stencil_tiled: false, stencil_sw_mode: 0, samples: 1, mip: 0, levels: 1, form: ColorForm::Plain };
        let meta = |base| MetaBind { base, size: Ok(0x200), pipe_aligned: true,
            kind: MetaKind::Dcc { comp_swap: 0, words: [0, 0], shared: false } };
        let mut clear = |base| {
            images.refills.meta.add(base, base + 0x200, 0x0000_0000);
            images.color_clear_job(&Regs::unwritten(), 0, target, vk::Image::null(), meta(base)).unwrap().unwrap()
        };
        let first = clear(A + 0x1000_0000);
        let unaffected = clear(A + 0x2000_0000);
        assert!(images.validate_color_clears(&[first, unaffected]).is_ok());
        images.refills.meta.take(A + 0x1000_0000, A + 0x1000_0200);
        assert!(images.claim_attachment_clears(&[first, first, unaffected], None).is_err());
        let observations = &images.contents.ledger.diagnostics.image_boundary_findings;
        assert_eq!(observations.iter().filter(|entry| entry.stage == ImageStage::ColorClearFill).count(), 2);
        assert!(observations.iter().any(|entry| entry.stage == ImageStage::ColorClearOverlap && matches!(entry.result, ImageResult::Failed(_))));
        assert!(images.validate_color_clears(&[unaffected]).is_ok());
        images.active.surfaces.clear();
    }

    /// 512x512 RGBA8 (64 KiB R_X), 4 levels: levels 0 to 2 lie in blocks of their own, level 3 is in the tail block.
    fn chain() -> NativeLayout {
        layout_of(27, 512, 512, 4, 1)
    }

    /// The writer: three layers of `chain` at `A`. The partner: two layers of `chain` over the writer's layers 1 and 2. All
    /// four levels of the partner have a recorded write.
    fn pair() -> (NativeImages, u64, u64) {
        let ss = chain().slice_size;
        let b = A + ss;
        let mut s = NativeImages::new();
        s.surf_insert(A, entry(A, chain(), 4, 3, Made::Texture));
        s.surf_insert(b, entry(b, chain(), 4, 2, Made::Texture));
        s.link_overlaps(A);
        s.link_overlaps(b);
        s.contents.ledger.record_levels(b, 0, 3, (0, 2));
        (s, A, b)
    }

    fn unproven(s: &NativeImages, b: u64, level: u32, layer: u32) -> Option<(&'static str, u32)> {
        s.unproven_contents(b, level, level, (layer, 1))
    }

    fn done(mut s: NativeImages) {
        s.active.surfaces.clear();
    }

    #[test]
    fn the_levels_of_the_chain_have_bytes_of_their_own_and_the_tail_shares_one_block() {
        let e = entry(A, chain(), 4, 1, Made::Texture);
        let ss = e.slice.unwrap();
        let spans: Vec<(u64, u64)> = (0..4).map(|l| e.level_span(l)).collect();
        assert_eq!(spans[0].1, ss, "level 0 ends the slice");
        assert_eq!(spans[1].1, spans[0].0, "level 1 ends where level 0 starts");
        assert_eq!(spans[2].1, spans[1].0);
        assert_eq!(spans[3], (0, spans[2].0), "the tail level is the tail block");
        assert!(spans.iter().all(|s| s.0 < s.1));
    }

    /// A write through another alias that reaches only a layer the partner holds as the device's value for a non-resident region unproves nothing
    /// there (the memory is not mapped; Vulkan: the write is discarded, the read gives the value of a region populated with 0); the partner's other
    /// layers are unproven as before (the test above: with no device-value layer a write marks every layer it reaches).
    #[test]
    fn a_write_reaching_only_a_device_value_layer_of_a_partner_unproves_nothing_there() {
        let (mut s, a, b) = pair();
        s.active.surfaces.get_mut(&b).unwrap().device_value = vec![(0, 1)];
        // The writer's layer 1 lies on the partner's layer 0, a device-value layer.
        s.old_levels(a, 0, 0, (1, 1));
        assert_eq!(unproven(&s, b, 0, 0), None);
        assert!(s.active.surfaces[&b].alias_holes.is_empty() && !s.active.surfaces[&b].created_holes);
        // The writer's layer 2 lies on the partner's layer 1: marked.
        s.old_levels(a, 0, 0, (2, 1));
        assert_eq!(unproven(&s, b, 0, 1), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        assert_eq!(unproven(&s, b, 0, 0), None, "the device-value layer still reads its value");
        done(s);
    }

    #[test]
    fn a_write_of_level_0_does_not_unprove_the_level_1_of_a_partner() {
        let (mut s, a, b) = pair();
        s.old_levels(a, 0, 0, (1, 1));
        // The partner's layer 0 lies on the writer's layer 1: level 0 meets the write, levels 1 to 3 do not.
        assert_eq!(unproven(&s, b, 0, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        assert_eq!(unproven(&s, b, 1, 0), None);
        assert_eq!(unproven(&s, b, 2, 0), None);
        assert_eq!(unproven(&s, b, 3, 0), None);
        // The partner's layer 1 is on the writer's layer 2: not reached.
        assert_eq!(unproven(&s, b, 0, 1), None);
        assert!(!s.active.surfaces[&b].created_holes);
        done(s);
    }

    #[test]
    fn an_overlapping_read_is_named_and_a_write_of_the_levels_between_reaches_what_it_spans() {
        let (mut s, a, b) = pair();
        s.old_levels(a, 1, 2, (2, 1));
        assert_eq!(unproven(&s, b, 1, 1), Some((hole::IMAGE_CONTENTS_UNPROVEN, 1)));
        assert_eq!(unproven(&s, b, 2, 1), Some((hole::IMAGE_CONTENTS_UNPROVEN, 2)));
        assert_eq!(unproven(&s, b, 0, 1), None);
        assert_eq!(unproven(&s, b, 3, 1), None);
        // A read over several levels names the first that meets.
        assert_eq!(s.unproven_contents(b, 0, 3, (1, 1)), Some((hole::IMAGE_CONTENTS_UNPROVEN, 1)));
        assert_eq!(s.unproven_contents(b, 0, 3, (0, 1)), None);
        done(s);
    }

    #[test]
    fn a_refused_write_reaches_the_same_subresources() {
        let (mut s, a, b) = pair();
        s.refused_write_levels(a, 0, 0, (2, 1));
        assert_eq!(unproven(&s, b, 0, 1), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        assert_eq!(unproven(&s, b, 1, 1), None);
        assert_eq!(unproven(&s, b, 0, 0), None);
        done(s);
    }

    #[test]
    fn an_unknown_extent_unproves_the_whole_partner() {
        let (mut s, a, b) = pair();
        // A write that names no level (the old rule: `mark_written` itself is a write of the whole surface's extent, `alias_wrote_part`).
        s.alias_write_extent(a, None);
        for (l, y) in [(0, 0), (1, 0), (3, 0), (0, 1), (2, 1)] {
            assert_eq!(unproven(&s, b, l, y), Some((hole::IMAGE_CONTENTS_UNPROVEN, l)), "level {l} layer {y}");
        }
        assert!(s.active.surfaces[&b].created_holes);
        done(s);
        // A written image whose layers are not all in the image.
        let (mut s, a, b) = pair();
        s.old_levels(a, 0, 0, (2, 4));
        assert_eq!(unproven(&s, b, 3, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 3)));
        done(s);
        // A partner whose layers have no stride: no subresource has bytes, the whole image is the answer.
        let (mut s, a, b) = pair();
        s.active.surfaces.get_mut(&b).unwrap().slice = None;
        s.old_levels(a, 0, 0, (1, 1));
        assert_eq!(unproven(&s, b, 3, 1), Some((hole::IMAGE_CONTENTS_UNPROVEN, 3)));
        done(s);
        // A written image whose layout is not known (only its layer stride): every level of the layer is reached.
        let (mut s, a, b) = pair();
        s.active.surfaces.get_mut(&a).unwrap().layout = Err(Refusal::SliceXorUnmodeled);
        s.old_levels(a, 0, 0, (1, 1));
        assert_eq!(unproven(&s, b, 3, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 3)));
        assert_eq!(unproven(&s, b, 3, 1), None);
        done(s);
    }

    #[test]
    fn a_write_that_reaches_no_byte_of_the_partner_changes_nothing() {
        let (mut s, a, b) = pair();
        // The writer's layer 0 is under no byte of the partner.
        s.old_levels(a, 0, 3, (0, 1));
        assert!(s.active.surfaces[&b].alias_holes.is_empty() && !s.active.surfaces[&b].created_holes && s.active.surfaces[&b].pending.is_empty());
        for l in 0..4 {
            for y in 0..2 {
                assert_eq!(unproven(&s, b, l, y), None);
                assert!(s.contents.ledger.recorded.contains(&(b, l, y)), "the recorded write of level {l} layer {y} still proves it");
            }
        }
        // A surface that shares no byte with another has no partner: nothing marked.
        let mut t = NativeImages::new();
        t.surf_insert(A, entry(A, chain(), 4, 1, Made::Texture));
        t.link_overlaps(A);
        t.old_levels(A, 0, 0, (0, 1));
        assert!(t.active.surfaces[&A].alias_holes.is_empty());
        done(t);
        done(s);
    }

    #[test]
    fn a_repeat_of_a_write_is_skipped_and_another_extent_is_not() {
        let (mut s, a, b) = pair();
        s.old_levels(a, 0, 0, (1, 1));
        s.contents.ledger.record_levels(b, 0, 3, (0, 2));
        // The same extent again: nothing between, so nothing to do (the rows stay).
        s.old_levels(a, 0, 0, (1, 1));
        assert_eq!(unproven(&s, b, 0, 0), None);
        // Another level of the same surface reaches another subresource.
        s.old_levels(a, 1, 1, (1, 1));
        assert_eq!(unproven(&s, b, 1, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 1)));
        assert_eq!(unproven(&s, b, 2, 0), None);
        done(s);
    }

    #[test]
    fn a_recorded_write_of_the_partner_proves_its_subresource_again() {
        let (mut s, a, b) = pair();
        s.old_levels(a, 0, 0, (2, 1));
        assert_eq!(unproven(&s, b, 0, 1), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        s.old_levels(b, 0, 0, (1, 1));
        assert_eq!(unproven(&s, b, 0, 1), None);
        done(s);
    }

    #[test]
    fn a_target_is_named_when_the_write_reaches_it_and_not_when_it_misses() {
        let ss = chain().slice_size;
        let t = A + ss;
        let mk = || {
            let mut s = NativeImages::new();
            s.surf_insert(A, entry(A, chain(), 4, 3, Made::Texture));
            s.surf_insert(t, entry(t, layout_of(27, 256, 256, 1, 1), 1, 1, Made::Color));
            s.link_overlaps(A);
            s.link_overlaps(t);
            s
        };
        // The target is one level and one layer on the first 256 KiB of the writer's layer 1: the tail block and the small levels.
        // Level 0 of that layer lies after them.
        let mut s = mk();
        s.old_levels(A, 0, 0, (1, 1));
        assert!(s.start_holes(t).is_empty());
        s.old_levels(A, 1, 1, (1, 1));
        assert_eq!(s.start_holes(t).into_iter().map(|h| h.name).collect::<Vec<_>>(), vec![hole::IMAGE_CONTENTS_UNPROVEN.to_string()]);
        done(s);
        let mut s = mk();
        s.mark_written(A);
        assert_eq!(s.start_holes(t).len(), 1);
        done(s);
    }

    #[test]
    fn a_linear_surface_and_a_volume_are_one_level_of_their_whole_slice() {
        let lin = layout_of(0, 256, 64, 1, 1);
        let e = entry(A, lin, 1, 1, Made::Texture);
        assert_eq!(e.level_span(0), (0, e.slice.unwrap()));
        assert_eq!(e.reach(Some((0, 0, (0, 1)))), Reach::Spans(vec![(A, A + e.slice.unwrap())]));
        // Past the image: unknown.
        assert_eq!(e.reach(Some((0, 1, (0, 1)))), Reach::Unknown);
        assert_eq!(e.reach(Some((0, 0, (0, 2)))), Reach::Unknown);
        assert_eq!(e.reach(None), Reach::Unknown);
        let vol = NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: 9, format: 56, width: 64, height: 64, levels: 1, slices: 8, linear_pitch: None });
        if let Ok(v) = vol {
            let e = entry(A, v, 1, 1, Made::Texture);
            assert_eq!(e.reach(Some((0, 0, (0, 1)))), Reach::Spans(vec![(A, A + e.slice.unwrap())]));
        }
    }

    #[test]
    fn a_creation_over_written_bytes_takes_what_the_writers_reached() {
        let ss = chain().slice_size;
        let b = A + ss;
        let mut s = NativeImages::new();
        s.surf_insert(A, entry(A, chain(), 4, 3, Made::Texture));
        s.link_overlaps(A);
        // No partner yet written: nothing is taken.
        s.surf_insert(b, entry(b, chain(), 4, 2, Made::Texture));
        s.link_overlaps(b);
        assert_eq!(s.marks_at_creation(b), None);
        // A recorded write of the writer's layer 1, level 1.
        s.contents.ledger.record_levels(A, 1, 1, (1, 1));
        assert_eq!(s.marks_at_creation(b), Some(Marks::Cells([(1, 0)].into_iter().collect())));
        // Plus a refused write of layer 2, level 0.
        s.contents.ledger.refuse_levels(A, 0, 0, (2, 1));
        assert_eq!(s.marks_at_creation(b), Some(Marks::Cells([(1, 0), (0, 1)].into_iter().collect())));
        // A writer known only by its attempt, or one an earlier frame made: the whole image.
        s.contents.ledger.attempt(A);
        s.contents.ledger.attempted.insert((A, 2));
        assert_eq!(s.marks_at_creation(b), Some(Marks::Whole));
        s.contents.ledger.attempted.remove(&(A, 2));
        s.active.surfaces.get_mut(&A).unwrap().native_made = true;
        assert_eq!(s.marks_at_creation(b), Some(Marks::Whole));
        done(s);
    }

    /// The writer W at `A` has two layers, both written at level 0, so its layer 0 and layer 1 each have a row of level 0. P (another
    /// base) lies over W's level 0 bytes of layer 0 and writes its tail level (`p_writes`), which meets only W's cell (0, 0). C is
    /// then made from the save over the next bytes of that same cell: not P's bytes, not layer 1. W wrote those bytes and the save
    /// does not hold them, so C's tail level is unproven whether or not P's write took W's row of (0, 0).
    /// Returns what a read of C's tail level names, and whether P's write took exactly W's row of (0, 0). (The images hold null
    /// handles: the state is dropped before anything is asserted.)
    fn l1_scenario(p_writes: bool) -> (Option<(&'static str, u32)>, bool) {
        let e0 = entry(A, chain(), 4, 2, Made::Texture);
        let (ss, l0, tail) = (e0.slice.unwrap(), e0.level_span(0).0, e0.level_span(3).1);
        let (p, c) = (A + l0, A + l0 + tail);
        assert!(l0 + 2 * tail <= ss, "the tail blocks of P and C lie inside W's layer 0 level 0 bytes");
        let mut rows_ok = true;
        let mut s = NativeImages::new();
        s.surf_insert(A, e0);
        s.link_overlaps(A);
        s.old_levels(A, 0, 0, (0, 2));
        s.surf_insert(p, entry(p, chain(), 4, 1, Made::Texture));
        s.link_overlaps(p);
        if p_writes {
            s.old_levels(p, 3, 3, (0, 1));
            rows_ok = !s.contents.ledger.recorded.contains(&(A, 0, 0)) && s.contents.ledger.recorded.contains(&(A, 0, 1));
        }
        s.surf_insert(c, entry(c, chain(), 4, 1, Made::Texture));
        s.link_overlaps(c);
        if let Some(marks) = s.marks_at_creation(c) {
            s.apply_marks(c, marks);
        }
        let read = unproven(&s, c, 3, 0);
        done(s);
        (read, rows_ok)
    }

    #[test]
    fn m18_control_a_creation_over_bytes_a_writer_reached_is_marked_when_no_alias_write_dropped_its_row() {
        let (read, _) = l1_scenario(false);
        assert_eq!(read, Some((hole::IMAGE_CONTENTS_UNPROVEN, 3)));
    }

    #[test]
    fn m18_a_creation_over_bytes_a_writer_reached_is_marked_after_an_alias_write_dropped_its_row() {
        let (read, rows_ok) = l1_scenario(true);
        assert!(rows_ok, "P's write took W's row of (0, 0) only");
        assert_eq!(read, Some((hole::IMAGE_CONTENTS_UNPROVEN, 3)));
    }

    #[test]
    fn m18_the_rows_an_alias_write_dropped_go_with_the_rows_of_their_base() {
        let ss = chain().slice_size;
        let b = A + ss;
        let mut s = NativeImages::new();
        s.surf_insert(A, entry(A, chain(), 4, 3, Made::Texture));
        s.surf_insert(b, entry(b, chain(), 4, 2, Made::Texture));
        s.link_overlaps(A);
        s.link_overlaps(b);
        s.contents.ledger.record_levels(b, 0, 0, (0, 2));
        s.old_levels(A, 0, 0, (1, 1));
        let dropped: Vec<_> = s.contents.ledger.dropped.iter().copied().collect();
        let rows = s.contents.ledger.take_rows(b);
        let after_take: Vec<_> = s.contents.ledger.dropped.iter().copied().collect();
        s.contents.ledger.put_rows(b, rows);
        let after_put: Vec<_> = s.contents.ledger.dropped.iter().copied().collect();
        done(s);
        assert_eq!(dropped, vec![(b, 0, 0)], "only the row the write met was dropped");
        assert!(after_take.is_empty(), "taken with the rows of its base");
        assert_eq!(after_put, dropped, "put back with them");
    }

    /// A store-only view owns none of the holes of the old bytes it makes the image over: every one is deferred, but the refusal of
    /// a surface whose layout is not known (about where its bytes lie). A view that reads names every one now, as it did.
    #[test]
    fn a_store_only_maker_defers_every_hole_of_the_old_bytes() {
        let names = || vec![name::TEXTURE_DCC.to_string(), hole::READ_BEFORE_WRITE.to_string(), name::GPU_IMAGE_SAVED_SPEC_DIFFERS.to_string(), "layout_refused".to_string()];
        assert_eq!(defer_start_holes(names(), false, Some("layout_refused")), (names(), Vec::new()));
        let (now, held) = defer_start_holes(names(), true, Some("layout_refused"));
        assert_eq!(now, vec!["layout_refused".to_string()]);
        assert_eq!(held, vec![name::TEXTURE_DCC.to_string(), hole::READ_BEFORE_WRITE.to_string(), name::GPU_IMAGE_SAVED_SPEC_DIFFERS.to_string()]);
        assert_eq!(defer_start_holes(names(), true, None), (Vec::new(), names()));
        assert_eq!(defer_start_holes(Vec::new(), true, None), (Vec::new(), Vec::new()));
    }

    /// The deferred holes are named by the first read that reaches a (level, layer) the ledger finds unproven, once; a read of
    /// what a recorded write covers names nothing, and an image that has none deferred is not asked.
    #[test]
    fn a_read_names_the_deferred_holes_only_where_the_ledger_finds_it_unproven() {
        let held = || vec![hole::READ_BEFORE_WRITE.to_string(), name::GPU_IMAGE_SAVED_SPEC_DIFFERS.to_string()];
        let make = || {
            let mut s = NativeImages::new();
            let mut e = entry(A, chain(), 4, 2, Made::Texture);
            e.created_holes = true;
            e.deferred = held();
            s.surf_insert(A, e);
            s.contents.ledger.named.insert(A);
            // The store-only view's command ran: level 0 of layer 0 is recorded.
            s.contents.ledger.record_levels(A, 0, 0, (0, 1));
            s
        };
        // A read of the level the store wrote: proven, nothing named, the holes stay deferred.
        let mut s = make();
        assert_eq!(s.take_deferred_holes(A, A, 0, 0, (0, 1)), None);
        assert_eq!(s.active.surfaces[&A].deferred, held());
        // A read of a level no write covered: named once, and the ledger's refusal is the named one, as it was.
        assert_eq!(s.unproven_contents(A, 1, 1, (0, 1)), Some((hole::READ_BEFORE_WRITE, 1)));
        let (names, w, h) = s.take_deferred_holes(A, A, 0, 1, (0, 1)).expect("level 1 is unproven");
        assert_eq!((names, w, h), (held(), 512, 512));
        assert_eq!(s.take_deferred_holes(A, A, 0, 1, (0, 1)), None);
        done(s);
        // A layer no write covered.
        let mut s = make();
        assert!(s.take_deferred_holes(A, A, 0, 0, (0, 2)).is_some());
        done(s);
        // A refused writer of the level the store reached: the read is unproven by it.
        let mut s = make();
        s.contents.ledger.refuse_levels(A, 0, 0, (0, 1));
        assert!(s.take_deferred_holes(A, A, 0, 0, (0, 1)).is_some());
        done(s);
        // An image made by a read (nothing deferred): the question is not asked.
        let mut s = make();
        s.active.surfaces.get_mut(&A).unwrap().deferred.clear();
        assert_eq!(s.take_deferred_holes(A, A, 1, 1, (0, 1)), None);
        done(s);
    }

    #[test]
    fn allwhy_delayed_uncovered_read_retains_the_original_initializer_across_frames() {
        use crate::gpu::native_frame::issue::allwhy::{Collect, ReplayDiagnostics};
        use crate::hle::libs::agc_cmd::op::DRAW_INDEX_AUTO;
        use ash::vk::Handle as _;

        let mut store = NativeImages::<ImageDiagnosticsOn>::with_diagnostics();
        let producer = At { queue: 0, submit: 5, packet: 0x2000, seq: 4 };
        let consumer = At { queue: 1, submit: 2, packet: 0x3000, seq: 4 };
        let mut held = entry(A, chain(), 4, 2, Made::Texture);
        held.image = vk::Image::from_raw(1);
        held.created_holes = true;
        held.deferred = vec![name::GPU_IMAGE_SAVED_SPEC_DIFFERS.into()];
        store.observe_image_frame(0);
        store.observe_image_command(producer);
        store.contents.ledger.diagnostics.record(|out| out.note_initial_contents(held.image, &held.deferred));
        store.surf_insert(A, held);
        store.contents.ledger.named.insert(A);
        store.contents.ledger.record_levels(A, 0, 0, (0, 1));
        let mut totals = <Collect as ReplayDiagnostics>::Totals::default();
        let mut frame = Collect::start(&totals, 0);
        let evidence = frame.start(producer, DRAW_INDEX_AUTO);
        store.observe_image_writes(producer.cmd(), true, evidence, None);
        frame.finish(producer, DRAW_INDEX_AUTO, compute::Verdict::Done, None, false, false);
        assert!(!Collect::finish(frame, &mut totals).unwrap().contains(name::GPU_IMAGE_SAVED_SPEC_DIFFERS));

        store.observe_image_frame(1);
        store.observe_image_command(consumer);
        assert!(store.take_deferred_holes(A, A, 0, 0, (0, 1)).is_none());
        assert!(store.take_deferred_holes(A, A, 1, 1, (0, 1)).is_some());
        assert!(store.take_deferred_holes(A, A, 1, 1, (0, 1)).is_none());
        let mut frame = Collect::start(&totals, 1);
        let evidence = frame.start(consumer, DRAW_INDEX_AUTO);
        store.observe_image_writes(consumer.cmd(), true, evidence, None);
        assert!(evidence.contains(name::GPU_IMAGE_SAVED_SPEC_DIFFERS));
        frame.finish(consumer, DRAW_INDEX_AUTO, compute::Verdict::Done, None, false, false);
        let report = Collect::finish(frame, &mut totals).unwrap();
        assert!(report.contains("initial contents frame=0 q0 submit=5 packet=0x2000 seq=4"), "{report}");
        assert!(store.contents.ledger.diagnostics.deferred_contents.is_empty());
        store.active.surfaces.clear();
    }

    /// The bytes of (level, layer) of the surface at `b` (its own layout's span).
    fn cell(s: &NativeImages, b: u64, level: u32, layer: u32) -> (u64, u64) {
        s.active.surfaces[&b].cell_span(level, layer).expect("span")
    }

    #[test]
    fn a_store_through_levels_ends_the_proof_of_a_fill_over_the_bytes_it_wrote_and_no_more() {
        let ss = chain().slice_size;
        let mut s = NativeImages::new();
        s.surf_insert(A, entry(A, chain(), 4, 3, Made::Texture));
        s.fills_add(A, A + 3 * ss, 0);
        let (l0, l1) = (cell(&s, A, 0, 1), cell(&s, A, 1, 1));
        assert_eq!(s.fill_over(l0.0, l0.1), Some(0));
        // A store of level 0 of layer 1: no image made there later is a clear of those bytes.
        s.old_levels(A, 0, 0, (1, 1));
        assert_eq!(s.fill_over(l0.0, l0.1), None, "the bytes written");
        // The fill still stands over the rest: the other levels of that layer and the other layers.
        assert_eq!(s.fill_over(l1.0, l1.1), Some(0));
        assert_eq!(s.fill_over(A, A + ss), Some(0));
        assert_eq!(s.fill_over(A + 2 * ss, A + 3 * ss), Some(0));
        assert_eq!(s.fill_over(A, A + 3 * ss), None, "the whole is no longer one fill");
        // A store of the levels between 1 and 2 of layer 2 cuts those too.
        s.old_levels(A, 1, 2, (2, 1));
        let (a, b) = (cell(&s, A, 1, 2), cell(&s, A, 2, 2));
        assert_eq!((s.fill_over(a.0, a.1), s.fill_over(b.0, b.1)), (None, None));
        assert_eq!(s.fill_over(l1.0, l1.1), Some(0));
        done(s);
    }

    #[test]
    fn a_store_that_names_no_level_or_one_past_the_image_cuts_the_fill_over_the_whole_surface() {
        let ss = chain().slice_size;
        for write in [None, Some((0u32, 0u32, (2u32, 4u32)))] {
            let mut s = NativeImages::new();
            s.surf_insert(A, entry(A, chain(), 4, 3, Made::Texture));
            s.fills_add(A, A + 5 * ss, 0xFF);
            match write {
                None => s.mark_written(A),
                Some((lo, hi, layers)) => s.old_levels(A, lo, hi, layers),
            }
            assert_eq!(s.fill_over(A, A + ss), None);
            assert_eq!(s.fill_over(A + 2 * ss, A + 3 * ss), None);
            // Past the surface's own memory the fill stands.
            assert_eq!(s.fill_over(A + 3 * ss, A + 5 * ss), Some(0xFF));
            done(s);
        }
    }

    #[test]
    fn a_store_of_another_surface_or_with_no_fill_held_changes_nothing() {
        let ss = chain().slice_size;
        let far = A + 0x4000_0000;
        let mut s = NativeImages::new();
        s.surf_insert(A, entry(A, chain(), 4, 3, Made::Texture));
        s.surf_insert(far, entry(far, chain(), 4, 1, Made::Texture));
        s.fills_add(A, A + 3 * ss, 0);
        let before = s.refills.fills.clone();
        s.old_levels(far, 0, 3, (0, 1));
        assert_eq!(s.refills.fills, before, "a store elsewhere leaves the fill");
        // A surface the store does not hold, and one with no range: nothing is cut.
        s.old_levels(far + 0x1000_0000, 0, 0, (0, 1));
        s.active.surfaces.get_mut(&A).unwrap().range = None;
        s.old_levels(A, 0, 0, (0, 1));
        assert_eq!(s.refills.fills, before);
        // No fill held: the held list stays empty.
        let mut e = NativeImages::new();
        e.surf_insert(A, entry(A, chain(), 4, 3, Made::Texture));
        e.old_levels(A, 0, 3, (0, 3));
        assert!(e.refills.fills.is_empty());
        done(e);
        done(s);
    }

    /// An image whose frame-start contents are named holes (`created_holes`), as one made by a store-only view is.
    fn holed(levels: u32, layers: u32) -> NativeImages {
        let mut s = NativeImages::new();
        let mut e = entry(A, chain(), levels, layers, Made::Texture);
        e.created_holes = true;
        s.surf_insert(A, e);
        s
    }

    #[test]
    fn a_store_over_part_of_a_level_proves_only_those_texels() {
        let mut s = holed(4, 1);
        let rect = |x0, x1| Must::Rect { rect: (x0, 0, x1, 1000), extent: (0, 0) };
        // The left half of level 0 (512 x 512): the level is touched, not proven.
        s.mark_written_cover(A, 0, 0, (0, 1), rect(0, 256));
        assert!(s.contents.ledger.recorded.contains(&(A, 0, 0)));
        assert_eq!(s.unproven_contents(A, 0, 0, (0, 1)), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        // The right half completes it.
        s.mark_written_cover(A, 0, 0, (0, 1), rect(256, 512));
        assert_eq!(s.unproven_contents(A, 0, 0, (0, 1)), None);
        // Level 1 is 256 x 256: the same left half of 256 texels is the whole level.
        s.mark_written_cover(A, 1, 1, (0, 1), rect(0, 256));
        assert_eq!(s.unproven_contents(A, 1, 1, (0, 1)), None);
        // A write that proves nothing touches the level and leaves it as it was.
        s.mark_written_cover(A, 2, 2, (0, 1), Must::Nothing);
        assert!(s.contents.ledger.recorded.contains(&(A, 2, 0)));
        assert_eq!(s.unproven_contents(A, 2, 2, (0, 1)), Some((hole::IMAGE_CONTENTS_UNPROVEN, 2)));
        // A write that proves the whole level does.
        s.old_levels(A, 3, 3, (0, 1));
        assert_eq!(s.unproven_contents(A, 3, 3, (0, 1)), None);
        done(s);
    }

    #[test]
    fn a_draw_of_a_three_layer_view_proves_its_first_layer_only() {
        // The view's first layer gets the rectangle, the others are touched and prove nothing (how `draw.rs` records it).
        let mut s = holed(1, 3);
        s.mark_written_cover(A, 0, 0, (0, 1), Must::Rect { rect: (0, 0, 512, 512), extent: (0, 0) });
        s.mark_written_cover(A, 0, 0, (1, 2), Must::Nothing);
        assert_eq!(s.unproven_contents(A, 0, 0, (0, 1)), None);
        assert_eq!(s.unproven_contents(A, 0, 0, (0, 3)), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        assert!(s.contents.ledger.recorded.contains(&(A, 0, 2)));
        done(s);
    }

    #[test]
    fn an_initialized_surface_reads_proven_with_no_writer_and_after_a_partial_one() {
        let mut s = NativeImages::new();
        s.surf_insert(A, entry(A, chain(), 4, 1, Made::Texture));
        assert_eq!(s.unproven_contents(A, 0, 3, (0, 1)), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        for level in 0..4 {
            s.contents.ledger.initialize_cell((A, level, 0));
        }
        assert_eq!(s.unproven_contents(A, 0, 3, (0, 1)), None);
        s.mark_written_cover(A, 0, 0, (0, 1), Must::Rect { rect: (0, 0, 8, 8), extent: (0, 0) });
        assert_eq!(s.unproven_contents(A, 0, 3, (0, 1)), None);
        done(s);
    }

    #[test]
    fn a_refused_writer_stays_until_a_write_proves_the_whole_level() {
        let mut s = holed(1, 1);
        s.old_levels(A, 0, 0, (0, 1));
        s.refused_write_levels(A, 0, 0, (0, 1));
        assert_eq!(s.unproven_contents(A, 0, 0, (0, 1)), Some((hole::READ_BEFORE_WRITE, 0)));
        // A store over a part of the level: what the refused writer would have written is not known to be that part.
        s.mark_written_cover(A, 0, 0, (0, 1), Must::Rect { rect: (0, 0, 512, 256), extent: (0, 0) });
        assert_eq!(s.unproven_contents(A, 0, 0, (0, 1)), Some((hole::READ_BEFORE_WRITE, 0)));
        s.mark_written_cover(A, 0, 0, (0, 1), Must::Rect { rect: (0, 256, 512, 512), extent: (0, 0) });
        assert_eq!(s.unproven_contents(A, 0, 0, (0, 1)), None);
        done(s);
    }

    #[test]
    fn an_alias_write_takes_the_cover_of_the_cells_it_reaches() {
        let (mut s, a, b) = pair();
        // The partner's cells were proven whole by `pair`; a store over its level 0 takes that proof.
        assert_eq!(unproven(&s, b, 0, 0), None);
        s.old_levels(a, 0, 0, (1, 1));
        assert!(!s.contents.ledger.cover.contains_key(&(b, 0, 0)));
        assert!(s.contents.ledger.cover.contains_key(&(b, 1, 0)), "a level the write did not reach keeps its cover");
        done(s);
    }

    fn covpairs_binding(s: &NativeImages, base: u64) -> Surface {
        let e = &s.active.surfaces[&base];
        Surface {
            base, image: e.image, view: vk::ImageView::null(), format: e.format,
            extent: vk::Extent3D { width: e.width, height: e.height, depth: 1 },
            aspect: e.aspect, image_aspect: e.aspect,
        }
    }

    #[test]
    fn covpairs_an_alias_write_takes_the_cover_and_each_cell_keeps_its_own_reason() {
        let (s, a, b) = pair();
        let mut s = std::mem::ManuallyDrop::new(s);
        s.active.surfaces.get_mut(&b).unwrap().made = Made::Color;
        let target = covpairs_binding(&s, b);
        let read = |s: &NativeImages, layer, r| s.color_attachment_holes(&target, layer, r).into_iter().map(|h| h.name).collect::<Vec<_>>();
        let (left, right, whole) = ((0, 0, 256, 512), (256, 0, 512, 512), (0, 0, 512, 512));
        let alias = [hole::IMAGE_CONTENTS_UNPROVEN];
        s.old_levels(a, 0, 0, (1, 2));
        assert_eq!(read(&s, 0, whole), alias);
        assert_eq!(read(&s, 1, whole), alias);
        s.mark_written_cover(b, 0, 0, (0, 1), Must::Rect { rect: left, extent: (0, 0) });
        assert!(read(&s, 0, left).is_empty());
        assert_eq!(read(&s, 0, whole), alias);
        s.mark_written_cover(b, 0, 0, (0, 1), Must::Rect { rect: right, extent: (0, 0) });
        assert!(read(&s, 0, whole).is_empty());
        assert_eq!(unproven(&s, b, 0, 0), None);
        assert_eq!(read(&s, 1, whole), alias);
        assert!(s.active.surfaces[&b].pending.iter().any(|n| n == hole::IMAGE_CONTENTS_UNPROVEN));
        s.old_levels(a, 0, 0, (1, 1));
        assert_eq!(read(&s, 0, left), alias);

        s.refused_write_levels(b, 0, 0, (0, 1));
        assert_eq!(read(&s, 0, left), [hole::READ_BEFORE_WRITE, hole::IMAGE_CONTENTS_UNPROVEN]);
        s.mark_written_cover(b, 0, 0, (0, 1), Must::Rect { rect: left, extent: (0, 0) });
        assert!(read(&s, 0, left).is_empty());
        assert_eq!(read(&s, 0, whole).first().map(String::as_str), Some(hole::READ_BEFORE_WRITE));
        assert_eq!(unproven(&s, b, 0, 0), Some((hole::READ_BEFORE_WRITE, 0)));
        s.active.surfaces.get_mut(&b).unwrap().device_value = vec![(1, 2)];
        s.contents.ledger.initialize_cell((b, 0, 1));
        s.old_levels(a, 0, 0, (2, 1));
        assert!(read(&s, 1, whole).is_empty(), "an alias write cannot change an initialized sparse device-value layer");
        assert!(read(&s, 0, (512, 0, 512, 100)).is_empty(), "an empty area reads nothing");
        assert_eq!(read(&s, 0, (512, 0, 600, 100)), alias, "a LOAD outside the attachment extent cannot be proved");
        done(std::mem::ManuallyDrop::into_inner(s));
    }

    #[test]
    fn covpairs_a_different_shape_cannot_use_the_parked_images_cover() {
        use crate::gpu::native_frame::images::ledger::{AskedShape, family_of};
        let mut s = std::mem::ManuallyDrop::new(NativeImages::new());
        let a = entry(A, layout_of(27, 512, 512, 1, 1), 1, 1, Made::Color);
        let mut b = entry(A, layout_of(27, 256, 512, 1, 1), 1, 1, Made::Color);
        b.width = 256;
        b.created_holes = true;
        let shape_a = AskedShape { family: family_of(&a), stencil: false, plane_of_held: false, write: true };
        let shape_b = AskedShape { family: family_of(&b), ..shape_a };
        s.surf_insert(A, a);
        let rect = (0, 0, 128, 512);
        let target_a = covpairs_binding(&s, A);
        s.apply_marks(A, Marks::Cells([(0, 0)].into_iter().collect()));
        s.mark_written_cover(A, 0, 0, (0, 1), Must::Rect { rect, extent: (0, 0) });
        assert!(s.color_attachment_holes(&target_a, 0, rect).is_empty());
        assert_eq!(s.reshape(A, &shape_b), Ok(Some(true)));
        assert_eq!(s.color_attachment_holes(&target_a, 0, rect)[0].name, hole::IMAGE_CONTENTS_UNPROVEN);
        s.surf_insert(A, b);
        let target_b = covpairs_binding(&s, A);
        assert_eq!(s.color_attachment_holes(&target_b, 0, rect)[0].name, hole::IMAGE_CONTENTS_UNPROVEN);
        assert_eq!(s.reshape(A, &shape_a), Ok(None));
        assert!(s.color_attachment_holes(&target_a, 0, rect).is_empty());
        assert_eq!(s.color_attachment_holes(&target_a, 0, (0, 0, 512, 512))[0].name, hole::IMAGE_CONTENTS_UNPROVEN);
        assert_eq!(s.color_attachment_holes(&target_b, 0, rect)[0].name, hole::IMAGE_CONTENTS_UNPROVEN);
        s.contents.parked.clear();
        done(std::mem::ManuallyDrop::into_inner(s));
    }

    /// The homes table after a write: the pieces over `[lo, hi)`.
    fn homes_over(s: &NativeImages, lo: u64, hi: u64) -> Vec<(u64, u64, Home, u64)> {
        s.contents.ledger.homes.pieces(lo, hi)
    }

    #[test]
    fn a_write_puts_the_cells_it_reached_in_the_homes_table_in_the_order_of_the_writes() {
        let (mut s, a, b) = pair();
        let ea = s.active.surfaces[&a].cell_span(0, 1).unwrap();
        s.old_levels(a, 0, 0, (1, 1));
        let first = homes_over(&s, ea.0, ea.1);
        assert_eq!(first.len(), 1);
        assert_eq!((first[0].0, first[0].1, first[0].2), (ea.0, ea.1, Home::Cell { base: a, level: 0, layer: 1 }));
        // The partner's layer 0 level 0 lies on the same bytes: its write is the newer home of them.
        s.old_levels(b, 0, 0, (0, 1));
        let second = homes_over(&s, ea.0, ea.1);
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].2, Home::Cell { base: b, level: 0, layer: 0 });
        assert!(second[0].3 > first[0].3, "later in the one write clock");
        // A level the writes did not reach has no home.
        let other = s.active.surfaces[&a].cell_span(1, 1).unwrap();
        assert!(homes_over(&s, other.0, other.1).is_empty());
        done(s);
    }

    #[test]
    fn a_write_that_names_no_level_puts_the_whole_range_and_a_long_chain_puts_spans() {
        let mut s = NativeImages::new();
        s.surf_insert(A, entry(A, chain(), 4, 3, Made::Texture));
        let (lo, len) = s.active.surfaces[&A].range.unwrap();
        s.alias_write_extent(A, None);
        assert_eq!(homes_over(&s, 0, u64::MAX).iter().map(|p| (p.0, p.1, p.2)).collect::<Vec<_>>(), vec![(lo, lo + len, Home::Surface { base: A })]);
        done(s);
        // 4 levels of 100 layers is 400 cells, past the limit: one piece per layer span, not one per cell.
        let mut t = NativeImages::new();
        t.surf_insert(A, entry(A, chain(), 4, 100, Made::Texture));
        t.old_levels(A, 0, 3, (0, 100));
        let got = homes_over(&t, 0, u64::MAX);
        assert!(!got.is_empty() && got.len() <= 100, "{}", got.len());
        assert!(got.iter().all(|p| p.2 == Home::Surface { base: A }));
        done(t);
    }

    #[test]
    fn a_write_through_a_surface_with_no_layout_has_no_span_to_put_and_is_counted() {
        let mut s = NativeImages::new();
        s.surf_insert(A, entry(A, chain(), 4, 1, Made::Texture));
        s.active.surfaces.get_mut(&A).unwrap().range = None;
        s.old_levels(A, 0, 0, (0, 1));
        assert!(s.contents.ledger.homes.is_empty());
        assert_eq!(s.contents.ledger.homes.unplaced, 1);
        done(s);
    }

    /// Mem-0014: a write through a surface whose layout gives no bytes reached bytes of unknown place, so every other surface is
    /// unproven whole, wherever its own bytes lie; a write through a surface with a layout still touches only the partners it meets.
    #[test]
    fn a_write_through_a_surface_with_no_layout_unproves_every_other_surface() {
        let ss = chain().slice_size;
        let (near, far) = (A + ss, A + 64 * ss);
        let build = || {
            let mut s = NativeImages::new();
            s.surf_insert(A, entry(A, chain(), 4, 1, Made::Texture));
            s.surf_insert(near, entry(near, chain(), 4, 1, Made::Texture));
            s.surf_insert(far, entry(far, chain(), 4, 1, Made::Texture));
            for b in [A, near, far] {
                s.link_overlaps(b);
            }
            s.contents.ledger.record_levels(near, 0, 3, (0, 1));
            s.contents.ledger.record_levels(far, 0, 3, (0, 1));
            s
        };
        // The case that changes nothing: A has its layout, the writes of its level 0 reach none of the other two (they lie past its bytes).
        let mut s = build();
        s.old_levels(A, 0, 0, (0, 1));
        assert_eq!(s.contents.ledger.homes.unplaced, 0);
        for b in [near, far] {
            assert_eq!(unproven(&s, b, 0, 0), None, "{b:#x}");
        }
        done(s);
        // No layout: the write reached unknown bytes. Every other surface, near or far, is unproven at every level, its recorded rows
        // are taken (a recorded write of its own proves it again), and the surface itself is not marked by its own write.
        let mut s = build();
        s.active.surfaces.get_mut(&A).unwrap().range = None;
        s.old_levels(A, 0, 0, (0, 1));
        assert_eq!(s.contents.ledger.homes.unplaced, 1);
        for b in [near, far] {
            for l in 0..4 {
                assert_eq!(unproven(&s, b, l, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, l)), "{b:#x} level {l}");
            }
            assert!(s.contents.ledger.recorded.range((b, 0, 0)..=(b, u32::MAX, u32::MAX)).next().is_none());
        }
        assert!(!s.active.surfaces[&A].created_holes);
        // The same write again, nothing put since, is a repeat: it is not counted again. A recorded write of `far` proves it again.
        s.old_levels(A, 0, 0, (0, 1));
        assert_eq!(s.contents.ledger.homes.unplaced, 1);
        s.old_levels(far, 0, 3, (0, 1));
        assert_eq!(unproven(&s, far, 0, 0), None, "its own recorded write is proven again");
        // A store of one surface only has no one to take from.
        let mut one = NativeImages::new();
        one.surf_insert(A, entry(A, chain(), 4, 1, Made::Texture));
        one.active.surfaces.get_mut(&A).unwrap().range = None;
        one.old_levels(A, 0, 0, (0, 1));
        assert_eq!(one.contents.ledger.homes.unplaced, 1);
        done(one);
        done(s);
    }

    /// Mem-0018 and mem-0127 through the hooks the walk calls (`ImageStore::memory_written`, `ImageStore::skipped_wrote`).
    #[test]
    fn the_walks_buffer_and_skipped_writes_put_their_homes_and_a_repeat_after_them_is_not_one() {
        let (mut s, a, _b) = pair();
        let span = GuestRange { base: 0x7000_0000, len: 0x2000 };
        s.old_levels(a, 0, 0, (1, 1));
        let key = (s.canon(a), Some((0, 0, (1, 1))));
        assert!(s.contents.ledger.homes.is_repeat(key));
        ImageStore::memory_written(&mut s, span);
        assert_eq!(homes_over(&s, span.base, span.base + span.len).iter().map(|p| (p.0, p.1, p.2)).collect::<Vec<_>>(), vec![(span.base, span.base + span.len, Home::Arena)]);
        assert!(!s.contents.ledger.homes.is_repeat(key), "a buffer write between two writes of one surface: the second is not a repeat");
        let at = s.contents.ledger.homes.puts;
        s.old_levels(a, 0, 0, (1, 1));
        assert!(s.contents.ledger.homes.puts > at, "the write puts its cells again");
        // A skipped writer's span is nobody's the engine proves; a recorded buffer write after it is the arena's again.
        ImageStore::skipped_wrote(&mut s, span, false, &[]);
        assert_eq!(s.contents.ledger.homes.unknown_over(span.base, span.base + span.len), Some(hole::READ_BEFORE_WRITE));
        ImageStore::memory_written(&mut s, GuestRange { base: span.base, len: 0x1000 });
        assert_eq!(s.contents.ledger.homes.unknown_over(span.base, span.base + 0x1000), None);
        assert_eq!(s.contents.ledger.homes.unknown_over(span.base, span.base + span.len), Some(hole::READ_BEFORE_WRITE), "the part not written again is still nobody's");
        // A write of no bytes puts nothing.
        let puts = s.contents.ledger.homes.puts;
        ImageStore::memory_written(&mut s, GuestRange { base: span.base, len: 0 });
        assert_eq!(s.contents.ledger.homes.puts, puts);
        done(s);
    }

    /// Mem-0018: an image made over bytes a recorded buffer write put in the arena is not marked by it (the arena holds what the save
    /// and the buffer wrote; the refill of such a cell is step 2), while one made over a skipped writer's bytes is, at those cells.
    #[test]
    fn an_image_made_over_a_buffer_write_is_not_marked_and_one_made_over_a_skipped_write_is() {
        let mut s = NativeImages::new();
        s.surf_insert(A, entry(A, chain(), 4, 2, Made::Texture));
        let c = s.active.surfaces[&A].cell_span(0, 1).unwrap();
        let r = GuestRange { base: c.0, len: c.1 - c.0 };
        ImageStore::memory_written(&mut s, r);
        assert_eq!(s.marks_at_creation(A), None);
        ImageStore::skipped_wrote(&mut s, r, true, &[]);
        assert_eq!(s.marks_at_creation(A), Some(Marks::Cells([(0, 1)].into_iter().collect())));
        done(s);
    }

    #[test]
    fn a_repeat_of_the_last_write_of_a_frame_puts_nothing_and_a_new_frame_reports_it_again() {
        let (mut s, a, b) = pair();
        s.old_levels(a, 0, 0, (1, 1));
        let puts = s.contents.ledger.homes.puts;
        s.old_levels(a, 0, 0, (1, 1));
        assert_eq!(s.contents.ledger.homes.puts, puts, "the same write again, nothing between: no new home");
        assert_eq!(unproven(&s, b, 0, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        // The frame ends (`begin_frame` makes the ledger new), the partner is made again from the save (nothing marked on it), and
        // the same surface is the first to write in the new frame: it is not a repeat, the partner is marked again (mem-0016).
        s.contents.ledger = WriteLedger::default();
        s.active.surfaces.get_mut(&b).unwrap().alias_holes.clear();
        s.contents.ledger.initialize_cell((b, 0, 0));
        assert_eq!(unproven(&s, b, 0, 0), None);
        s.old_levels(a, 0, 0, (1, 1));
        assert_eq!(unproven(&s, b, 0, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        assert!(s.contents.ledger.homes.puts > 0);
        done(s);
    }

    #[test]
    fn a_write_through_another_surface_over_a_parked_image_stops_it_coming_back() {
        let ask = family_of(&entry(A, chain(), 4, 1, Made::Texture));
        let held = HeldShape { family: Family { width: 1024, ..ask }, stencil: false, wrote: false, recorded: false };
        let read = AskedShape { family: ask, stencil: false, plane_of_held: false, write: false };
        let (mut s, a, b) = pair();
        let ss = chain().slice_size;
        let far = A + 64 * ss;
        for base in [b, far] {
            s.contents.parked.entry(base).or_default().push(Parked { e: entry(base, chain(), 4, 1, Made::Texture), rows: Rows::default(), shadowed: false });
        }
        let facts = |s: &NativeImages, base: u64| s.contents.parked[&base].iter().map(|p| (family_of(&p.e), p.shadowed)).collect::<Vec<_>>();
        assert_eq!(reshape_of(&held, &read, &facts(&s, b)), Reshape::Restore(0), "before any write the parked image is the memory's");
        // The writer at A reaches the partner's bytes (its layer 1); the parked image at b lies on them. The one at `far` does not.
        s.old_levels(a, 0, 0, (1, 1));
        assert!(s.contents.parked[&b][0].shadowed);
        assert!(!s.contents.parked[&far][0].shadowed, "a write elsewhere changes nothing");
        assert_eq!(reshape_of(&held, &read, &facts(&s, b)), Reshape::Refuse);
        assert_eq!(reshape_of(&held, &AskedShape { write: true, ..read }, &facts(&s, b)), Reshape::Replace(0));
        assert_eq!(reshape_of(&held, &read, &facts(&s, far)), Reshape::Restore(0));
        s.contents.parked.clear();
        done(s);
    }

    #[test]
    fn an_image_made_over_bytes_a_skipped_writer_would_have_written_is_unproven_there_only() {
        // The writer's image was never made in the store: only the skipped command's span is known (mem-0127).
        let mut s = NativeImages::new();
        s.surf_insert(A, entry(A, chain(), 4, 2, Made::Texture));
        assert_eq!(s.marks_at_creation(A), None, "nothing was skipped over it");
        let c = s.active.surfaces[&A].cell_span(1, 1).unwrap();
        ImageStore::skipped_wrote(&mut s, GuestRange { base: c.0, len: c.1 - c.0 }, false, &[]);
        assert_eq!(s.marks_at_creation(A), Some(Marks::Cells([(1, 1)].into_iter().collect())));
        // A recorded buffer write after it makes the bytes the arena's again: nothing is taken.
        ImageStore::memory_written(&mut s, GuestRange { base: c.0, len: c.1 - c.0 });
        assert_eq!(s.marks_at_creation(A), None);
        // A span beside the image names nothing of it.
        let end = s.active.surfaces[&A].range.map(|(b, l)| b + l).unwrap();
        ImageStore::skipped_wrote(&mut s, GuestRange { base: end, len: 0x1000 }, false, &[]);
        assert_eq!(s.marks_at_creation(A), None);
        done(s);
    }

    // The transfer decision of R18 step 3 (upload.rs, not called until the read path asks it); its tests sit here with the others of the round.

    fn fam(format: vk::Format, sw_mode: u32, w: u32) -> Family {
        Family { format, width: w, height: w, volume_depth: None, levels: 1, sw_mode, repack: false, samples: 1 }
    }

    #[test]
    fn size_compatible_formats_of_one_addressing_copy_directly_and_the_rest_go_through_the_arena() {
        let c = TransferCaps::default();
        let rgba = fam(vk::Format::R8G8B8A8_UNORM, 27, 256);
        // Same size, other format and numeric type: size-compatible (Vulkan, Size Compatibility).
        assert_eq!(transfer_between(&rgba, &fam(vk::Format::R32_UINT, 27, 256), c), Transfer::Direct);
        assert_eq!(transfer_between(&rgba, &fam(vk::Format::B8G8R8A8_SRGB, 27, 256), c), Transfer::Direct);
        // Another element size, another swizzle mode or another extent: the bytes are not in the same places.
        assert_eq!(transfer_between(&rgba, &fam(vk::Format::R16_UINT, 27, 256), c), Transfer::ViaArena);
        assert_eq!(transfer_between(&rgba, &fam(vk::Format::R8G8B8A8_UNORM, 24, 256), c), Transfer::ViaArena);
        assert_eq!(transfer_between(&rgba, &fam(vk::Format::R8G8B8A8_UNORM, 27, 128), c), Transfer::ViaArena);
        // Compressed and uncompressed formats of one block size differ in block extent: not a direct copy of this engine's.
        assert_eq!(transfer_between(&fam(vk::Format::BC1_RGBA_UNORM_BLOCK, 27, 256), &fam(vk::Format::R32G32_UINT, 27, 256), c), Transfer::ViaArena);
        assert_eq!(transfer_between(&fam(vk::Format::BC1_RGBA_UNORM_BLOCK, 27, 256), &fam(vk::Format::BC4_UNORM_BLOCK, 27, 256), c), Transfer::Direct);
    }

    #[test]
    fn depth_copies_directly_only_to_itself_or_with_maintenance8_to_the_listed_colour_formats() {
        let d32 = fam(vk::Format::D32_SFLOAT, 27, 256);
        let r32 = fam(vk::Format::R32_SFLOAT, 27, 256);
        let off = TransferCaps::default();
        let m8 = TransferCaps { maintenance8: true, ..off };
        assert_eq!(transfer_between(&d32, &d32, off), Transfer::Direct);
        assert!(!size_compatible(vk::Format::D32_SFLOAT_S8_UINT, vk::Format::D32_SFLOAT, off), "depth formats are compatible only with themselves");
        assert_eq!(transfer_between(&fam(vk::Format::D32_SFLOAT_S8_UINT, 27, 256), &d32, off), Transfer::Refuse(IMAGE_REFILL_DEPTH_RANGE));
        assert_eq!(transfer_between(&d32, &r32, m8), Transfer::Direct);
        assert_eq!(transfer_between(&fam(vk::Format::D16_UNORM, 27, 256), &fam(vk::Format::R16_UNORM, 27, 256), m8), Transfer::Direct);
        assert!(!size_compatible(vk::Format::D32_SFLOAT, vk::Format::R32G32_SFLOAT, m8));
        assert!(!size_compatible(vk::Format::D16_UNORM, vk::Format::R32_SFLOAT, m8));
        assert!(!size_compatible(vk::Format::D32_SFLOAT, vk::Format::R32_SFLOAT, off), "without maintenance8 there is no such copy");
    }

    #[test]
    fn a_refill_of_float_depth_without_the_range_extension_is_refused_by_name_and_other_refills_are_not() {
        let off = TransferCaps::default();
        let on = TransferCaps { depth_range_unrestricted: true, ..off };
        let r32 = fam(vk::Format::R32_SFLOAT, 27, 256);
        let d32 = fam(vk::Format::D32_SFLOAT, 24, 256);
        assert_eq!(transfer_between(&r32, &d32, off), Transfer::Refuse(IMAGE_REFILL_DEPTH_RANGE));
        assert_eq!(transfer_between(&r32, &d32, on), Transfer::ViaArena);
        // 16-bit unorm depth lies in [0, 1] whatever the bits.
        assert_eq!(transfer_between(&fam(vk::Format::R16_UNORM, 27, 256), &fam(vk::Format::D16_UNORM, 24, 256), off), Transfer::ViaArena);
        // A 24-bit packing is not one the plane copy defines.
        assert_eq!(transfer_between(&r32, &fam(vk::Format::D24_UNORM_S8_UINT, 24, 256), on), Transfer::Refuse(IMAGE_REFILL_DEPTH_PACKING));
        // The case that must change nothing: a colour cell refilled from a colour cell of another addressing.
        assert_eq!(transfer_between(&r32, &fam(vk::Format::R32_SFLOAT, 24, 256), off), Transfer::ViaArena);
    }

    /// R18b item 2: the decision has a caller. A read of memory a command wrote through another shape is refused by the name of the
    /// transfer the engine would make (`reshape_refusal`, called from `NativeImages::reshape` and the survey), with the device's own
    /// report (a made-up one here): nothing keyed to a card.
    #[test]
    fn a_read_of_another_shape_is_refused_by_the_name_the_transfer_decision_gives() {
        let (without, with) = (TransferCaps::of_device(false), TransferCaps::of_device(true));
        assert!(!without.depth_range_unrestricted && with.depth_range_unrestricted && !with.maintenance8, "the report is the only input");
        let rgba = fam(vk::Format::R8G8B8A8_UNORM, 27, 256);
        let (r32, d32) = (fam(vk::Format::R32_SFLOAT, 27, 256), fam(vk::Format::D32_SFLOAT, 24, 256));
        // A transfer is decided (direct, or through the arena): the read stays `surface_alias_mismatch` until the transfer is made.
        assert_eq!(reshape_refusal(&rgba, &r32, without), name::SURFACE_ALIAS);
        assert_eq!(reshape_refusal(&r32, &d32, with), name::SURFACE_ALIAS);
        // A transfer Vulkan leaves undefined has its own name, and only on a device that does not report the extension.
        assert_eq!(reshape_refusal(&r32, &d32, without), IMAGE_REFILL_DEPTH_RANGE);
        assert_eq!(reshape_refusal(&r32, &fam(vk::Format::D24_UNORM_S8_UINT, 24, 256), with), IMAGE_REFILL_DEPTH_PACKING);
        // Through the store's reshape: the surface at A is a recorded RGBA image; a read of its memory as 32-bit float depth.
        for (caps, want) in [(without, IMAGE_REFILL_DEPTH_RANGE), (with, name::SURFACE_ALIAS)] {
            let mut s = NativeImages::new();
            s.refills.transfer_caps = Some(caps);
            s.surf_insert(A, entry(A, chain(), 4, 1, Made::Texture));
            s.contents.ledger.record_levels(A, 0, 3, (0, 1));
            let held = family_of(&s.active.surfaces[&A]);
            let ask = AskedShape { family: Family { format: vk::Format::D32_SFLOAT, ..held }, stencil: false, plane_of_held: false, write: false };
            assert_eq!(s.reshape(A, &ask), Err(want));
            // A write through the other shape is a new image, not a refusal (the case that changes nothing).
            assert_eq!(s.reshape(A, &AskedShape { write: true, ..ask }), Ok(Some(true)));
            s.contents.parked.clear();
            done(s);
        }
    }

    /// R18b item 4: `keep_rows` and `restore_rows` (a plane image's creation, and the same two steps `grow` does inline) put back the
    /// rows of the cells below `layers`; they do not touch `WriteLedger::dropped`, so where an alias write found a writer is still known.
    #[test]
    fn keeping_and_restoring_rows_across_a_creation_leaves_where_an_alias_write_found_the_writer() {
        let (mut s, a, b) = pair();
        s.old_levels(a, 0, 0, (1, 1));
        assert!(s.contents.ledger.dropped.contains(&(b, 0, 0)) && !s.contents.ledger.recorded.contains(&(b, 0, 0)), "the alias write took the row of (level 0, layer 0)");
        let reach = s.reached_by_rows(b, &s.active.surfaces[&b]);
        assert!(matches!(reach, Reach::Spans(_)));
        let kept = s.keep_rows(b, 2);
        // The creation records every layer again (its clear); the kept rows then go back over what it recorded.
        s.contents.ledger.record_levels(b, 0, 3, (0, 2));
        s.restore_rows(b, kept);
        assert!(!s.contents.ledger.recorded.contains(&(b, 0, 0)), "the proof the alias write took does not come back");
        assert!(s.contents.ledger.recorded.contains(&(b, 1, 0)) && s.contents.ledger.recorded.contains(&(b, 0, 1)));
        assert!(s.contents.ledger.dropped.contains(&(b, 0, 0)), "where the writer reached is still known");
        assert_eq!(s.reached_by_rows(b, &s.active.surfaces[&b]), reach);
        assert_eq!(unproven(&s, b, 0, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        done(s);
    }
}
