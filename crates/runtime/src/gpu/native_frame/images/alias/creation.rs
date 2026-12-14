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
//! * A read of a parked shape whose memory reaches past the held image's range (ALIAS-14 f, `parked_tail`): the write-back gives the arena the held
//!   range only, and past it the newest bytes are the parked image's own, which the arena never got. The parked image comes back and keeps them; its
//!   cells inside the held range are owed from the arena. A cell the range meets in part has its own bytes outside the range written back to the
//!   arena first (`split_tail.rs`), then is owed from the arena whole; where that write-back refuses, the cell is unproven (no whole-cell refill
//!   holds both homes). A write of any frame that shadowed the parked image outside the held range (`Contents::parked_shadow`) refuses the restore,
//!   and so does a cell outside it (kept or split) whose level a writer was fetched for and no recorded row names, or whose recorded proof was dropped.
//!   The CPU proof (`stale`) is the gate's first fact and hides the rest: the live note of a refusal for it also names what the gate says once that proof
//!   held (`parked_tail_after`, a note only) and the surfaces and homes in the tail that decide it (`tail_holders`, `tail_foreign_homes`).
//!
//! * A colour read of another shape of a compressed image (pm12ai L2204, gfx#3511: RGBA8 held, RGBA16F asked at 0x10cf700000): served only where the
//!   engine proved the image's metadata uncompressed (`MetaState::Plain`: the data bytes are texels; a fast-cleared or unknown state is not, as a raw
//!   reader of the memory sees the data bytes) and `reshape_colour::route` says `Reimport` (recorded, clean, the asked image's tail the arena's). The
//!   write-back, the park and the creation fill are then the existing ones. Every other colour read keeps its refusal (`colour_reimport_held`).
//!
//! A piece that fails, a piece of another home (an unknown or skipped writer, the image's own cells, a surface that is not held, the writer's
//! stencil or HTILE bytes) and a cell that is not already one of today's marks keep today's mark for every cell they meet.
//!
//! Cost: nothing unless an image is made over bytes a held surface wrote. Then one pass over the homes table's pieces under the image's range
//! (the scan `marks_at_creation` already makes), and per writer piece one `cells_meeting` and, per writer cell under it, one ledger lookup and
//! one owed lookup; for a whole mark one pass over the partners and the gaps of the table inside each writer's range. The GPU work is the
//! existing refill route of a served debt (about 2 times the layer bytes of write-back, 3 times the cell bytes of detile and copy).

use ash::vk::Handle as _;
use crate::gpu::native_frame::images::*;
use super::{Marks, Reach};
use super::handoff::{partner_takes_bytes, writer_gives_bytes};
use super::super::upload::{Transfer, transfer_between, IMAGE_REFILL_DEPTH_RANGE};
use super::super::ledger::{family_of, reshape_of, AskedShape, Reshape};
use crate::gpu::native_frame::resource as history;
use history::ViewPlanner as _;

/// A supplies the current backing and the registered layout. A caller can
/// only request a view of the same incarnation when it has that identity.
struct ResourceView<'a> {
    versions: &'a dyn history::ResourceHistory,
    depth: Option<&'a dyn history::DepthImport>,
    current: history::Backing,
    target: history::ImageId,
    target_allocation: u64,
    destination: Option<history::Region>,
    mutable_format: Option<vk::Format>,
    parked: Option<(&'a [history::Backing], Option<&'a dyn history::ContentState>)>,
    /// G487 carry (unit N2c): a clip held by more than one retained run is checked against each run, not refused `image_two_homes` (`parked_compare.rs`).
    carry: bool,
}

impl history::ViewPlanner for ResourceView<'_> {
    fn view(&self, held: &history::ResourceVersion, requested: &history::ImageLayout, access: history::Access)
        -> Result<history::ViewDecision, &'static str>
    {
        use history::{Content, DepthRoute, Resource, ViewDecision};
        let Resource::Image { id, surface, .. } = held.region.resource else {
            return Err(name::SURFACE_ALIAS);
        };
        let source = self.versions.layout(id, surface.aspect)?;
        let target = self.versions.layout(self.target, requested.aspect)?;
        NativeImages::<NoDiag>::check_resource_layout(source)?;
        NativeImages::<NoDiag>::check_resource_layout(requested)?;
        if target.plane != requested.plane || !same_layout(target, requested)
            || !declared_format_pair(target.format, requested.format, self.mutable_format)
        {
            return Err(name::SURFACE_ALIAS);
        }
        if id.logical != self.target.logical || held.backing.allocation != self.target_allocation {
            return Ok(ViewDecision::NewLifetime);
        }

        let held = self.versions.revalidate(held.id, held.region, self.current, access)?;
        match held.content {
            Content::Unknown(why) => return Err(why),
            Content::Pending { .. } => return Err("resource_view_pending"),
            _ => {}
        }
        if requested.aspect != vk::ImageAspectFlags::COLOR {
            let destination = self.destination.ok_or("resource_depth_destination_unproven")?;
            let Resource::Image { id: dest_id, surface: dest, span } = destination.resource else {
                return Err(name::SURFACE_ALIAS);
            };
            if dest_id != self.target || dest.aspect != requested.aspect || dest.format != requested.format {
                return Err(name::SURFACE_ALIAS);
            }
            let depth = self.depth.ok_or("resource_depth_import_unavailable")?;
            if let Some((runs, metadata)) = self.parked {
                if id != self.target || surface.image != dest.image {
                    return Err(name::SURFACE_ALIAS);
                }
                return NativeImages::<NoDiag>::plan_parked_depth_compare_in(
                    self.versions, depth, id, dest, span, runs, metadata, access, self.carry,
                );
            }
            return match depth.import(held, requested, destination, access)? {
                DepthRoute::Sample if id == self.target && surface.image == dest.image => Ok(ViewDecision::Compatible),
                DepthRoute::Copy if id != self.target && surface.image != dest.image => Ok(ViewDecision::NativeCopy),
                DepthRoute::Render if id != self.target && surface.image != dest.image => Ok(ViewDecision::Convert),
                _ => Err(name::SURFACE_ALIAS),
            };
        }
        if source.aspect != requested.aspect {
            return Ok(ViewDecision::NewLifetime);
        }

        let pair = declared_format_pair(source.format, requested.format, self.mutable_format);
        if id == self.target {
            return if pair && same_layout(source, requested) && source.plane == requested.plane {
                match self.parked {
                    Some((runs, metadata)) => NativeImages::<NoDiag>::verify_parked_view(self.versions, id, surface, source, runs, metadata, access, self.carry),
                    None => Ok(ViewDecision::Compatible),
                }
            } else {
                Err(name::SURFACE_ALIAS)
            };
        }
        if source.format == requested.format && same_layout(source, requested) {
            return Ok(ViewDecision::NativeCopy);
        }
        let from = super::reshape_colour::byte_form(source, held.content)?;
        let to = super::reshape_colour::byte_form(requested, held.content)?;
        match from.check_pair(to) {
            Ok(()) if same_layout(source, requested) => Ok(ViewDecision::NativeCopy),
            Ok(()) if from == history::ByteForm::PlainLinear => Ok(ViewDecision::Reinterpret { from, to }),
            Ok(()) | Err("resource_new_lifetime_required") => Ok(ViewDecision::NewLifetime),
            Err(why) => Err(why),
        }
    }
}

fn declared_format_pair(source: vk::Format, target: vk::Format, declared: Option<vk::Format>) -> bool {
    source == target || (declared == Some(target)
        && (format_table::srgb_twin(source) == Some(target) || format_table::srgb_twin(target) == Some(source)))
}

/// Physical layout equality, including padding and metadata dependencies.
/// No decoding of tiled addresses is needed to compare two descriptions.
fn same_layout(a: &history::ImageLayout, b: &history::ImageLayout) -> bool {
    let (x, y) = (&a.layout, &b.layout);
    let mip = |m: &detile::MipLayout| (m.width, m.height, m.texel_w, m.texel_h, m.pitch, m.padded_height, m.offset, m.tail);
    a.aspect == b.aspect && a.extent == b.extent && a.layers == b.layers
        && a.samples == b.samples && a.stride == b.stride && a.plane.len == b.plane.len
        && a.metadata == b.metadata && x.linear == y.linear && x.sw == y.sw
        && (x.block_w, x.block_h, x.block_log2) == (y.block_w, y.block_h, y.block_log2)
        && x.elem_log2 == y.elem_log2 && x.repack == y.repack && x.slice_size == y.slice_size
        && x.msaa.as_ref().map(|m| m.frags) == y.msaa.as_ref().map(|m| m.frags)
        && x.mips.len() == y.mips.len() && x.mips.iter().map(mip).eq(y.mips.iter().map(mip))
        && match (&x.thick, &y.thick) {
            (None, None) => true,
            (Some(x), Some(y)) => x.block_d == y.block_d && x.depth == y.depth && x.padded_depth == y.padded_depth
                && x.chain_slice == y.chain_slice && x.mip_depth == y.mip_depth,
            _ => false,
        }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Enter the existing ownership transition only after the caller has
    /// proved the retained native read against history. A live writer or a
    /// shadowed candidate still cannot be displaced by this read.
    pub(in crate::gpu::native_frame::images) fn restore_proven_depth_shape(
        &mut self, base: u64, ask: AskedShape, image: vk::Image,
    ) -> Result<(), &'static str> {
        let (held, parked) = self.reshape_facts(base).ok_or(name::SURFACE_ALIAS)?;
        let Reshape::Restore(index) = reshape_of(&held, &ask, &parked) else { return Err(name::SURFACE_ALIAS) };
        if self.contents.parked.get(&base).and_then(|candidates| candidates.get(index))
            .is_none_or(|candidate| candidate.e.image != image || candidate.shadowed)
        {
            return Err(name::SURFACE_ALIAS);
        }
        self.reshape(base, &ask)?;
        Ok(())
    }

    /// Advance only retained clips whose own producer's CPU window is still
    /// clean. A touched piece keeps its old cursor and cannot prove a read.
    pub(in crate::gpu::native_frame::images) fn refresh_parked_depth_sources(
        &mut self, image: history::ImageId, surface: Surface, view: Span, runs: &[history::Backing],
    ) -> Result<(), &'static str> {
        use crate::gpu::native_frame::cpu_writes::{CpuWrites, revalidate_cpu_clip};
        use history::{Resource, WriteCursor, checked_end};
        let layout = self.image_content_history().layout(image, surface.aspect)?;
        let mut updates = Vec::new();
        let end_layer = view.first.checked_add(view.count).ok_or(name::SURFACE_ALIAS)?;
        for &run in runs {
            let bytes = planes::backing_bytes(run);
            let end = checked_end(bytes)?;
            self.contents.ledger.history.visit_backed(run, &mut |version| {
                let Resource::Image { id, surface: source, span } = version.region.resource else { return Ok(()) };
                let old = version.backing;
                if id != image || source.image != surface.image || source.aspect != surface.aspect
                    || span.lo != span.hi || !(view.lo..=view.hi).contains(&span.lo)
                    || (old.watch, old.mark.map, old.mark.copies) == (run.watch, run.mark.map, run.mark.copies)
                {
                    return Ok(());
                }
                let source_end = span.first.checked_add(span.count).ok_or(name::SURFACE_ALIAS)?;
                let producer_end = checked_end(version.region.bytes)?;
                for layer in view.first.max(span.first)..end_layer.min(source_end) {
                    let cell = Self::resource_cell_bytes(layout, span.lo, layer)?;
                    let start = bytes.base.max(cell.base).max(version.region.bytes.base);
                    let stop = end.min(checked_end(cell)?).min(producer_end);
                    if start >= stop { continue; }
                    let bytes = GuestRange { base: start, len: stop - start };
                    let next = run.clip(bytes)?;
                    let Ok(proof) = revalidate_cpu_clip(&CpuWrites, WriteCursor { run: old }, bytes) else { continue };
                    if proof.run.allocation == next.allocation && proof.run.storage == next.storage
                        && proof.run.mark.map == next.mark.map && proof.run.watch == next.watch
                    {
                        let span = Span { first: layer, count: 1, ..span };
                        let region = history::Region { bytes, resource: Resource::Image { id, surface: source, span }, ..version.region };
                        updates.push((version.id, region, old, next));
                    }
                }
                Ok(())
            })?;
        }
        for (id, region, old, next) in updates {
            self.refresh_resource_backing(id, region, old, next)?;
        }
        Ok(())
    }

    pub(in crate::gpu::native_frame::images) fn check_resource_layout(layout: &history::ImageLayout) -> Result<(), &'static str> {
        history::checked_end(layout.plane)?;
        let first = layout.layout.mips.first().ok_or(name::SURFACE_ALIAS)?;
        if layout.aspect.as_raw().count_ones() != 1 || layout.samples == 0 || layout.samples > 64 || layout.layers == 0
            || layout.stride < layout.layout.slice_size || layout.layout.slice_size == 0
            || layout.stride.checked_mul(u64::from(layout.layers)).is_none_or(|size| size > layout.plane.len)
            || (layout.extent.width, layout.extent.height) != (first.texel_w, first.texel_h)
            || layout.extent.depth != layout.layout.thick.as_ref().map_or(1, |v| v.depth)
        {
            return Err(name::SURFACE_ALIAS);
        }
        for &bytes in layout.metadata.iter() {
            history::checked_end(bytes)?;
        }
        Ok(())
    }

    pub(in crate::gpu::native_frame) fn plan_resource_view(
        versions: &dyn history::ResourceHistory,
        depth: Option<&dyn history::DepthImport>,
        held: &history::ResourceVersion,
        current: history::Backing,
        target: history::ImageId,
        target_allocation: u64,
        requested: &history::ImageLayout,
        mutable_format: Option<vk::Format>,
        parked: Option<(&[history::Backing], Option<&dyn history::ContentState>)>,
        destination: Option<history::Region>,
        access: history::Access,
    ) -> Result<history::ViewDecision, &'static str> {
        Self::plan_resource_view_in(versions, depth, held, current, target, target_allocation, requested, mutable_format, parked, destination, access, false)
    }

    /// [`Self::plan_resource_view`] with the carry rule (unit N2c): `carry` (the store's `carrying()`, live G487 carry) lets a retained view whose clip more than
    /// one run holds be checked against each run instead of refused `image_two_homes`. A caller with a store passes `self.carrying()`; the plain function is
    /// exactly this with `false`.
    pub(in crate::gpu::native_frame) fn plan_resource_view_in(
        versions: &dyn history::ResourceHistory,
        depth: Option<&dyn history::DepthImport>,
        held: &history::ResourceVersion,
        current: history::Backing,
        target: history::ImageId,
        target_allocation: u64,
        requested: &history::ImageLayout,
        mutable_format: Option<vk::Format>,
        parked: Option<(&[history::Backing], Option<&dyn history::ContentState>)>,
        destination: Option<history::Region>,
        access: history::Access,
        carry: bool,
    ) -> Result<history::ViewDecision, &'static str> {
        ResourceView { versions, depth, current, target, target_allocation, destination, mutable_format, parked, carry }
            .view(held, requested, access)
    }

    /// Decide after the draw has proved its output coverage, before asking for any
    /// old contents. H supplies the overlapping incarnation. The binding is
    /// staged. Publish its producer and overlap cuts in the same transaction.
    pub(in crate::gpu::native_frame) fn plan_color_replacement(
        versions: &dyn history::ResourceHistory,
        previous: history::ImageId,
        write: &history::WriteDeclaration,
    ) -> Result<history::ViewDecision, &'static str> {
        use history::{Coverage, Resource, ViewDecision};
        write.validate()?;
        let Resource::Image { id, surface, span } = write.reach.resource else {
            return Err(name::SURFACE_ALIAS);
        };
        let requested = versions.layout(id, surface.aspect)?;
        Self::check_resource_layout(requested)?;
        if write.usage != Use::Color || requested.aspect != vk::ImageAspectFlags::COLOR
            || surface.aspect != requested.aspect || surface.format != requested.format
            || span.base != requested.plane.base
        {
            return Err(name::SURFACE_ALIAS);
        }
        let layers = span.first.checked_add(span.count).filter(|&end| end <= requested.layers)
            .ok_or(name::SURFACE_ALIAS)?;
        let mip = requested.layout.mips.get(span.lo as usize).ok_or(name::SURFACE_ALIAS)?;
        let extent = (mip.texel_w, mip.texel_h);
        let whole = (0, 0, extent.0, extent.1);
        let samples = u64::MAX >> (64 - requested.samples);
        let first = Self::resource_cell_bytes(requested, span.lo, span.first)?;
        let last = Self::resource_cell_bytes(requested, span.lo, layers - 1)?;
        // A single declaration may only cover multiple contiguous layer cells.
        if write.reach.bytes.base != first.base
            || history::checked_end(write.reach.bytes)? != history::checked_end(last)?
            || (span.count > 1 && first.len != requested.stride)
            || write.reach.z.is_some()
            || write.reach.rect.is_some_and(|rect| rect.2 > extent.0 || rect.3 > extent.1)
            || write.reach.samples.is_some_and(|mask| mask & !samples != 0)
        {
            return Err(name::SURFACE_ALIAS);
        }
        if id == previous {
            // The usual load checks apply against this incarnation's contents.
            return Ok(ViewDecision::Compatible);
        }
        if write.load != Coverage::None
            || write.reach.rect.is_some_and(|rect| rect != whole)
            || write.reach.samples.is_some_and(|mask| mask != samples)
            || (write.overwrite != Coverage::Whole && write.overwrite != (Coverage::Texels { rect: whole, extent }))
        {
            return Err("color_attachment_load_unproven");
        }
        Ok(ViewDecision::NewLifetime)
    }

    /// Byte bounds of one native 2D cell. A shared mip tail stays shared,
    /// while history still distinguishes its logical levels.
    pub(in crate::gpu::native_frame::images) fn resource_cell_bytes(
        layout: &history::ImageLayout, level: u32, layer: u32,
    ) -> Result<GuestRange, &'static str> {
        let bad = name::SURFACE_ALIAS;
        if layer >= layout.layers || layout.extent.depth != 1 || layout.layout.thick.is_some() {
            return Err(bad);
        }
        let (offset, len) = match layout.layout.msaa.as_ref() {
            None if layout.samples == 1 => layout.layout.level_bytes(level).ok_or(bad)?,
            Some(msaa) if level == 0 && msaa.frags == layout.samples => {
                let len = if layout.aspect == vk::ImageAspectFlags::COLOR { layout.stride } else { layout.layout.slice_size };
                (0, len)
            }
            _ => return Err(bad),
        };
        if offset.checked_add(len).is_none_or(|end| end > layout.stride) {
            return Err(bad);
        }
        let base = layout.stride.checked_mul(u64::from(layer))
            .and_then(|delta| delta.checked_add(offset))
            .and_then(|delta| layout.plane.base.checked_add(delta)).ok_or(bad)?;
        let bytes = GuestRange { base, len };
        if history::checked_end(bytes)? > history::checked_end(layout.plane)? {
            return Err(bad);
        }
        Ok(bytes)
    }
}

#[path = "split_tail.rs"]
pub(in crate::gpu::native_frame::images) mod split_tail;

/// One piece of the homes table over the new image that a writer's cell (or the arena) holds, with the cells of the new image it meets.
struct Piece {
    span: (u64, u64),
    /// The writer's surface; None: the arena holds the bytes.
    writer: Option<u64>,
    cells: BTreeSet<(u32, u32)>,
}

/// The parked image a served read takes back where its memory reaches past the held image's range (`parked_tail`), and what its cells are owed.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct HeldTail {
    /// Its place in the base's parked list: the first of the asked shape, as `reshape_of` finds it.
    pub(in crate::gpu::native_frame::images) index: usize,
    /// Its cells wholly inside the held range: refilled from the arena the held image was written back to.
    pub(in crate::gpu::native_frame::images) owed: BTreeSet<(u32, u32)>,
    /// Its cells the held range meets in part: the held image's bytes and its own in one cell, which no whole-cell refill gives (unproven).
    pub(in crate::gpu::native_frame::images) split: BTreeSet<(u32, u32)>,
    /// G487 carry (live): the first fact of the gate that carry did not ask (a `parked` fact, `shadow`, `home`, `overlap`, `unrun`, `dropped`), so the
    /// restore is counted (`owe_held_tail`: `stand_in:parked_tail_owed` beside `surface_alias_mismatch`). None: every fact held, and always None with carry off.
    pub(in crate::gpu::native_frame::images) carried: Option<&'static str>,
}

/// The census name of a parked image restored past the held range with facts of its tail unproven (`owe_held_tail`, G487 carry).
pub const PARKED_TAIL_OWED: &str = "parked_tail_owed";

/// The census name of a colour read of another shape of a written image served by the write-back and the creation fill (`reshape_sync_for`, G487 carry).
pub const COLOUR_REIMPORT_OWED: &str = "colour_reimport_owed";

/// The census name of a carried colour read whose held image's write-back the store refused (`reshape_sync_for`, G487 carry, unit N2b): the new image reads the memory
/// as it stands, `stand_in:colour_reimport_unsynced_owed`.
pub const COLOUR_REIMPORT_UNSYNCED_OWED: &str = "colour_reimport_unsynced_owed";

/// The census name of a parked image past the held range that was remade from the memory (its form facts: compressed, stencil, sparse, dense, volume, samples,
/// `parked_form_remake`; G487 carry, unit N2b): `stand_in:parked_tail_remade_owed` beside `surface_alias_mismatch`.
pub const PARKED_TAIL_REMADE_OWED: &str = "parked_tail_remade_owed";

/// The census name of a remake whose write-back of the parked image's bytes was refused or not possible (`carry_remake_parked_tail`): the memory is read as it stands.
pub const PARKED_TAIL_REMADE_UNSYNCED_OWED: &str = "parked_tail_remade_unsynced_owed";

/// The first fact that keeps a parked image from coming back whole under a read past the held range (`parked_tail` names all of them `"parked"`),
/// in the order the gate tests them; None: the image itself is plain and proven. `stale` is the mark of `judge_parked_tails` (`fresh.rs`: no proof
/// the CPU left the memory past the held range alone since the park; its cause is the image's `parked_tail_unproven` row). Pure.
fn parked_unproven_field<D: ImageDiagnostics>(p: &Parked<D>) -> Option<&'static str> {
    parked_unproven_field_with(p, false)
}

/// [`parked_unproven_field`] where `cpu_proven` says the CPU proof (`stale`) is taken as given. Only the live note asks it so, to name the facts
/// that remain once that one holds (`parked_tail_after`); the gate never does. Pure.
fn parked_unproven_field_with<D: ImageDiagnostics>(p: &Parked<D>, cpu_proven: bool) -> Option<&'static str> {
    parked_unproven_facts(p, cpu_proven, false)
}

/// [`parked_unproven_field_with`] where `carry` (G487, live) leaves out the facts that are proofs of the parked image's contents and not what its
/// own image can be made from: the CPU proof (`stale`) and the writers that did not run (`incomplete`, `created_holes`, `prior_shape_wrote`,
/// `pending`, `deferred`, `carried`, `refused_rows`). A restored image whose contents are unproven is read as it is and counted. What stays are the
/// facts of the image's form (compressed, stencil, sparse, dense, volume, samples): the cell refill moves none of them. With `carry` false this is
/// exactly `parked_unproven_field_with`. Pure.
fn parked_unproven_facts<D: ImageDiagnostics>(p: &Parked<D>, cpu_proven: bool, carry: bool) -> Option<&'static str> {
    let e = &p.e;
    Some(if e.stale && !cpu_proven && !carry {
        "stale"
    } else if e.incomplete && !carry {
        "incomplete"
    } else if e.any_created_holes() && !carry {
        "created_holes"
    } else if e.prior_shape_wrote && !carry {
        "prior_shape_wrote"
    } else if e.compressed() {
        "compressed"
    } else if e.stencil.is_some() {
        "stencil"
    } else if e.sparse.is_some() {
        "sparse"
    } else if e.dense.is_some() {
        "dense"
    } else if e.volume {
        "volume"
    } else if e.samples != 1 {
        "samples"
    } else if !e.pending.is_empty() && !carry {
        "pending"
    } else if !e.deferred.is_empty() && !carry {
        "deferred"
    } else if !e.carried.is_empty() && !carry {
        "carried"
    } else if !p.rows.refused.is_empty() && !carry {
        "refused_rows"
    } else {
        return None;
    })
}

/// G487 carry (unit N2b): the first fact of the parked image's form (compressed, stencil, sparse, dense, volume, samples): the facts the cell refill moves
/// none of, so the image does not come back as itself under carry (`parked_tail_after` gives None, the read is made from the memory: `carry_remake_parked_tail`).
/// Pure.
fn parked_form_fact<D: ImageDiagnostics>(p: &Parked<D>) -> Option<&'static str> {
    parked_unproven_facts(p, true, true)
}

/// The parts of a parked image's range `(plo, phi)` outside the held range `(hlo, hhi)`, in address order. Pure.
fn tail_outside((hlo, hhi): (u64, u64), (plo, phi): (u64, u64)) -> Vec<(u64, u64)> {
    [(plo, hlo.min(phi)), (hhi.max(plo), phi)].into_iter().filter(|(a, b)| a < b).collect()
}

/// A surface other than the base's whose memory lies in the part of a parked image past the held range (what the `overlap` fact of `parked_tail`
/// names): its first backing range there, whether it parked, was written (`wrote`) or written in an earlier frame (`session_written`), and whether
/// its bytes are compressed (no texel to write back or compose). A fact for the live note; nothing is decided on it.
#[derive(Debug, PartialEq, Eq)]
struct TailHolder {
    base: u64,
    range: (u64, u64),
    parked: bool,
    wrote: bool,
    session: bool,
    compressed: bool,
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The part of the parked image of the asked shape outside the held range (`tail_outside`); empty where there is no held image, no such parked
    /// image or no range to place. Cost: two map lookups and one list scan.
    fn tail_range_outside(&self, base: u64, ask: &AskedShape) -> Vec<(u64, u64)> {
        let span = |r: Option<(u64, u64)>| r.and_then(|(lo, len)| Some((lo, lo.checked_add(len)?)));
        let held = self.active.surfaces.get(&base).and_then(|e| span(e.range));
        let parked = self.contents.parked.get(&base).and_then(|v| v.iter().find(|p| family_of(&p.e) == ask.family)).and_then(|p| span(p.e.range));
        match (held, parked) {
            (Some(h), Some(p)) => tail_outside(h, p),
            _ => Vec::new(),
        }
    }

    /// The surfaces, held and parked, of other bases that have memory in the tail of the parked image of the asked shape (`TailHolder`), by base,
    /// at most 8. Cost: one pass over the surfaces and the parked lists.
    fn tail_holders(&self, base: u64, ask: &AskedShape) -> Vec<TailHolder> {
        let outside = self.tail_range_outside(base, ask);
        let meeting = |e: &Entry| e.backing_ranges().find(|&(b, l)| outside.iter().any(|&(lo, hi)| b < hi && lo < b.saturating_add(l)));
        let session = |b: u64| self.contents.session_written.contains(&b);
        let mut out = Vec::new();
        for (&b, e) in self.active.surfaces.iter() {
            if let (true, Some((lo, len))) = (b != base, meeting(e)) {
                out.push(TailHolder { base: b, range: (lo, lo.saturating_add(len)), parked: false, wrote: self.wrote(b, e), session: session(b), compressed: e.compressed() });
            }
        }
        for (&b, list) in self.contents.parked.iter().filter(|&(&b, _)| b != base) {
            for q in list {
                if let Some((lo, len)) = meeting(&q.e) {
                    let wrote = q.e.native_made || q.e.prior_shape_wrote || !q.rows.attempted.is_empty();
                    out.push(TailHolder { base: b, range: (lo, lo.saturating_add(len)), parked: true, wrote, session: session(b), compressed: q.e.compressed() });
                }
            }
        }
        out.sort_unstable_by_key(|h| (h.base, h.parked));
        out.truncate(8);
        out
    }

    /// The first pieces of the homes table in the tail that are no home of the base's own (what the `home` fact of `parked_tail` names), at most 4.
    fn tail_foreign_homes(&self, base: u64, ask: &AskedShape) -> Vec<(u64, u64, Home)> {
        let own = |h: &Home| matches!(*h, Home::Cell { base: b, .. } | Home::Surface { base: b } | Home::Stencil { base: b, .. } if b == base);
        self.tail_range_outside(base, ask).into_iter()
            .flat_map(|(lo, hi)| self.contents.ledger.homes.pieces(lo, hi))
            .filter(|piece| !own(&piece.2))
            .map(|piece| (piece.0, piece.1, piece.2))
            .take(4)
            .collect()
    }

    /// The live note of the gate that kept a served read from taking its parked image back (`read_reshape_served_for`, `parked_tail` said `why`):
    /// base, image, the first fact (`parked_unproven_field` for `"parked"`, else `why` itself, which already names one check) and both ranges, so a
    /// `surface_alias_mismatch` over a parked tail says which proof was missing. One line per base, image and first fact, at most 16; a note, never
    /// GPU work. Cost: one comparison unless live; else one parked-list scan and one lock.
    #[cold]
    fn note_parked_tail_refusal(&self, base: u64, ask: &AskedShape, why: &'static str) {
        use std::sync::Mutex;
        static SEEN: Mutex<Vec<(u64, u64, &'static str)>> = Mutex::new(Vec::new());
        if !self.retirement.live_retire {
            return;
        }
        let Some(p) = self.contents.parked.get(&base).and_then(|v| v.iter().find(|p| family_of(&p.e) == ask.family)) else { return };
        let first = if why == "parked" { parked_unproven_field(p).unwrap_or(why) } else { why };
        let image = p.e.image.as_raw();
        let Ok(mut seen) = SEEN.lock() else { return };
        if seen.len() >= 16 || seen.contains(&(base, image, first)) {
            return;
        }
        seen.push((base, image, first));
        let held = self.active.surfaces.get(&base).and_then(|e| e.range);
        // The CPU proof (`stale`) is the first fact in the gate's order and hides every later one: name what the gate says once it held (never an
        // admission), and the memory of other surfaces and homes that decides it where it still refuses (`overlap`, `home`, `shadow`).
        let after = if first == "stale" { self.parked_tail_after(base, ask, true) } else { None };
        let (after, holders, homes) = match &after {
            Some(Ok(t)) => (format!("Ok(owed={:?} split={:?})", t.owed, t.split), Vec::new(), Vec::new()),
            Some(Err(w)) => (format!("Err({w})"), self.tail_holders(base, ask), self.tail_foreign_homes(base, ask)),
            None => ("-".to_string(), Vec::new(), Vec::new()),
        };
        crate::info!("NFRAME LIVE parked_tail_refused cmd={} base={base:#x} image={image:#x} why={why} first={first} after_cpu_proof={after} tail_holders={holders:x?} tail_homes={homes:x?} held_range={held:x?} parked_range={:x?} ask={:?}",
            crate::gpu::native_frame::compute::cmd_name(self.contents.ledger.cmd), p.e.range, ask.family);
    }

    /// ALIAS-14 e: before a request of another shape parks the written image held at `base` (`reshape`), its layers are written back to the arena so the
    /// image made over the bytes next reads them (`create_reshaped`, which then makes no unproven mark). Only a held image all of whose writers ran (recorded,
    /// no created hole, not itself made over an earlier shape's bytes) is written back; any refusal of the write-back is counted by its name and today's
    /// unproven image follows. Cost: nothing unless a written image is reshaped; then the existing write-back (about 2 times the layer bytes of GPU work).
    pub(in crate::gpu::native_frame::images) fn reshape_sync(&mut self, io: &mut Io<'_>, base: u64, ask: &AskedShape) {
        self.reshape_sync_for(io, base, ask, ask.family.format, false)
    }

    /// [`Self::reshape_sync`] for a read the caller knows the image of: `made` is the format the new image is made as (the depth twin of a colour
    /// format a depth comparison samples, else the asked format) and `compared` whether a depth comparison samples it (`read_reshape_served_for`).
    pub(in crate::gpu::native_frame::images) fn reshape_sync_for(&mut self, io: &mut Io<'_>, base: u64, ask: &AskedShape, made: vk::Format, compared: bool) {
        self.refills.refill.reshape_synced = None;
        self.contents.tail_synced = None;
        let Some(e) = self.active.surfaces.get(&base) else { return };
        if family_of(e) == ask.family || e.bound_writer == Some((self.contents.frame_no, self.contents.ledger.cmd)) {
            return;
        }
        let Some((held, parked)) = self.reshape_facts(base) else { return };
        let parks = match reshape_of(&held, ask, &parked) {
            Reshape::Replace(_) => ask.write,
            Reshape::New { unproven } => ask.write && unproven,
            // A read of the bytes a recorded colour image holds, through another shape the device can transfer to (`read_reshape_served`).
            Reshape::Refuse => self.read_reshape_served_for(base, ask, made, compared),
            Reshape::Keep | Reshape::Restore(_) => false,
        };
        // G487 carry: a colour read the carry route serves (`carry_colour_reimport`) is counted once its write-back is made. Unit N2b: it does not need the
        // held image's writers to have run, its image to be free of created holes or an earlier shape's bytes: whatever the engine's image holds is written
        // back and the memory holds the rest as it is.
        let colour = !compared && made == ask.family.format && !matches!(made, vk::Format::D32_SFLOAT | vk::Format::D16_UNORM)
            && self.carry_colour_reimport(base, ask);
        if !parks || (!colour && (!held.recorded || e.any_created_holes() || e.prior_shape_wrote)) {
            return;
        }
        let Some((lo, len)) = e.range else { return };
        let missing = if colour { self.carry_colour_missing(base, ask) } else { None };
        match self.sync_to_arena_of(io, GuestRange { base: lo, len }) {
            Ok(_) => {
                self.refills.refill.alias_reshape[0] += 1;
                self.refills.refill.reshape_synced = Some(base);
                if colour {
                    self.stand_note(COLOUR_REIMPORT_OWED, base, name::SURFACE_ALIAS);
                }
                if !ask.write {
                    self.sync_held_tail(io, base, ask, (lo, lo.saturating_add(len)));
                }
            }
            Err(why) => {
                self.refills.refill.alias_reshape[1] += 1;
                self.refills.refill.reshape_why = Some(why);
                // A carried colour read is made from the memory as it stands when the store gives no write-back (a held image with holes or an earlier shape's
                // bytes, a layer with newer arena parts and no order): the read goes on, counted by the refusal of its own.
                if colour {
                    self.refills.refill.reshape_synced = Some(base);
                    self.stand_note(COLOUR_REIMPORT_OWED, base, name::SURFACE_ALIAS);
                    self.stand_note(COLOUR_REIMPORT_UNSYNCED_OWED, base, name::SURFACE_ALIAS);
                    if !ask.write {
                        self.sync_held_tail(io, base, ask, (lo, lo.saturating_add(len)));
                    }
                }
            }
        }
        if let Some(why) = missing {
            self.stand_note(&format!("colour_reimport_{why}_owed"), base, name::SURFACE_ALIAS);
        }
    }

    /// G487 carry (unit N2b): the form fact (`parked_form_fact`) that makes a read of the parked shape of `base`, whose memory reaches past the held image's range,
    /// a remake from the memory and not a restore. None: carry is off, or no parked image of the shape reaches past the held range, or its form is plain.
    /// Pure; cost: two map lookups and one list scan.
    pub(in crate::gpu::native_frame::images) fn parked_form_remake(&self, base: u64, ask: &AskedShape) -> Option<&'static str> {
        if !self.carrying() {
            return None;
        }
        let held = self.active.surfaces.get(&base)?;
        let (hlo, hhi) = held.range.and_then(|(lo, len)| Some((lo, lo.checked_add(len)?)))?;
        let p = self.contents.parked.get(&base)?.iter().find(|p| family_of(&p.e) == ask.family)?;
        // Unit N2c: a parked image with no memory span to place has no bytes the memory can be compared with, and a cell with no span cannot be
        // placed in the arena: the read is made from the memory too (`parked_tail_after` gives the same answer), counted by the fact's name.
        let Some((plo, phi)) = p.e.range.and_then(|(lo, len)| Some((lo, lo.checked_add(len)?))) else { return Some("range") };
        if hlo <= plo && phi <= hhi {
            return None;
        }
        parked_form_fact(p).or_else(|| {
            let e = &p.e;
            (0..e.layers).any(|y| (0..e.levels).any(|l| e.cell_span(l, y).is_none())).then_some("cell")
        })
    }

    /// G487 carry (unit N2b): a parked image of the asked shape that reaches past the held range and is no plain one-sample image (`parked_form_remake`) is
    /// made again from the memory. Its own bytes outside the held range (every cell the range does not hold whole, in the windows `split_tail::tail_parts`
    /// gives) are written back to the arena where the store can (`sync_parked_tail`: one-sample two-dimensional layers, compressed ones as the plain
    /// texels the engine's image holds); a form the write-back has no route for (multisampled, volume) or a refusal leaves the memory as it is, the game's
    /// own bytes. Counted `stand_in:parked_tail_remade_owed` beside `surface_alias_mismatch`, and `..._unsynced_owed` where nothing was written back. The new
    /// image is then made from the arena like any image over bytes a written image held. Cost: one write-back of the parked image's tail.
    fn carry_remake_parked_tail(&mut self, io: &mut Io<'_>, base: u64, ask: &AskedShape, held: (u64, u64)) {
        let Some(index) = self.contents.parked.get(&base).and_then(|v| v.iter().position(|p| family_of(&p.e) == ask.family)) else { return };
        let parts = {
            let e = &self.contents.parked[&base][index].e;
            let outside: BTreeSet<(u32, u32)> = (0..e.layers).flat_map(|y| (0..e.levels).map(move |l| (l, y)))
                .filter(|&(l, y)| e.cell_span(l, y).is_none_or(|(a, b)| !(held.0 <= a && b <= held.1)))
                .collect();
            split_tail::tail_parts(e, held, &outside)
        };
        let synced = match parts {
            Some(parts) if !parts.is_empty() => self.sync_parked_tail(io, base, index, &parts).is_ok(),
            _ => false,
        };
        self.stand_note(PARKED_TAIL_REMADE_OWED, base, name::SURFACE_ALIAS);
        if !synced {
            self.stand_note(PARKED_TAIL_REMADE_UNSYNCED_OWED, base, name::SURFACE_ALIAS);
        }
    }

    /// ALIAS-14 f, after the held image's write-back over `held`: the split cells of the parked image the read takes back (`parked_tail`) have their
    /// own bytes outside the held range written back to the arena (`sync_parked_tail`), so the restore owes them the arena's bytes whole
    /// (`owe_held_tail`). A refusal is counted by its name and the cells stay unproven. Cost: nothing without a split cell.
    fn sync_held_tail(&mut self, io: &mut Io<'_>, base: u64, ask: &AskedShape, held: (u64, u64)) {
        if self.parked_form_remake(base, ask).is_some() {
            self.carry_remake_parked_tail(io, base, ask, held);
            return;
        }
        let Some(Ok(t)) = self.parked_tail(base, ask) else { return };
        if t.split.is_empty() {
            return;
        }
        let found = self.contents.parked.get(&base).and_then(|v| v.get(t.index))
            .map(|p| (p.e.image.as_raw(), split_tail::tail_parts(&p.e, held, &t.split)));
        let result = match found {
            Some((image, Some(parts))) => self.sync_parked_tail(io, base, t.index, &parts).map(|cells| (image, cells)),
            Some((_, None)) => Err(name::IMAGE_GPU_WRITTEN_RANGE),
            None => Err(name::SURFACE_ALIAS),
        };
        match result {
            Ok((image, cells)) => {
                self.contents.tail_sync[0] += 1;
                self.contents.tail_synced = Some((base, image, cells));
            }
            Err(why) => {
                self.contents.tail_sync[1] += 1;
                self.contents.tail_why = Some(why);
            }
        }
    }

    /// Whether a read of another shape of the memory at `base` is served by the transfer instead of refused as `surface_alias_mismatch`: the held
    /// image is a recorded colour image (all its writers ran, no created hole, not made over an earlier shape's bytes, not compressed, not bound for
    /// writing by this command), `reshape_of` refuses the read only because a writer of the held shape ran, and `transfer_between` decides a
    /// direct copy or a write-back and refill through the arena (a transfer Vulkan leaves undefined keeps its own refusal name). Vulkan, "Memory
    /// Aliasing": another image's bytes are defined only where written in consistent ways, so the PC engine moves them: `reshape_sync` writes the held
    /// image back, `reshape` parks it, and the new image's creation fill reads the bytes from the arena. The survey and the act both ask this; the act
    /// still refuses when the write-back does. Cost: a few comparisons and one fact collection per read of another shape.
    pub(in crate::gpu::native_frame::images) fn read_reshape_served(&self, base: u64, ask: &AskedShape) -> bool {
        self.read_reshape_served_for(base, ask, ask.family.format, false)
    }

    /// [`Self::read_reshape_served`] for a read whose new image is not the asked colour format: `made` is the format the image is made as and
    /// `compared` whether a depth comparison samples it. The read is served where the new image is
    /// * a depth image (an ask of a depth family, or `made` the depth twin of the compared colour format, `depth_twin`: the image Vulkan's `Dref`
    ///   sample needs, made from the arena's bytes, so the transfer decided is the one into that depth image, `IMAGE_REFILL_DEPTH_RANGE` included), or
    /// * a colour image of a format a depth comparison samples (R32 float, R16 unorm), which the shader compares itself (`cmp_emulate`: a colour view
    ///   emulates the comparison), so its bytes need only the colour transfer.
    ///
    /// Any other colour read stays with the declared byte and sRGB view checks (`declared_texture_alias`), which compare nothing here. Cost: as
    /// `read_reshape_served`.
    pub(in crate::gpu::native_frame::images) fn read_reshape_served_for(&self, base: u64, ask: &AskedShape, made: vk::Format, compared: bool) -> bool {
        let made = if matches!(ask.family.format, vk::Format::D32_SFLOAT | vk::Format::D16_UNORM) { ask.family.format } else { made };
        // A colour view must match a declared compatible format. A native
        // depth import (or a compare of a format with a depth twin) is a
        // separate operation backed by a real transfer.
        let depth_made = matches!(made, vk::Format::D32_SFLOAT | vk::Format::D16_UNORM);
        let mut colour_carry = false;
        if ask.write || ask.plane_of_held || ask.stencil || !(depth_made || (compared && depth_twin(made).is_some())) {
            // A colour read of another colour shape stays refused; the note names the proof it lacks (`reshape_colour.rs`).
            // G487 carry (live): a read whose facts give the route `Reimport` is served by the write-back and the creation fill, the transfer the
            // memory itself is (`reshape_colour::carry_colour_reimport`); every other fact keeps the refusal and its note.
            if !self.carry_colour_reimport(base, ask) {
                self.note_colour_reshape(base, ask, made);
                return false;
            }
            colour_carry = true;
        }
        let Some(e) = self.active.surfaces.get(&base) else { return false };
        if e.aspect != vk::ImageAspectFlags::COLOR
            || e.stencil.is_some()
            || (e.compressed() && !colour_carry)
            || (e.any_created_holes() && !colour_carry)
            || (e.prior_shape_wrote && !colour_carry)
            || e.range.is_none()
            || family_of(e) == ask.family
            || e.bound_writer == Some((self.contents.frame_no, self.contents.ledger.cmd))
        {
            return false;
        }
        let Some((held, parked)) = self.reshape_facts(base) else { return false };
        let caps = self.transfer_caps();
        (held.recorded || colour_carry)
            && reshape_of(&held, ask, &parked) == Reshape::Refuse
            && !matches!(transfer_between(&held.family, &Family { format: made, ..ask.family }, caps), Transfer::Refuse(_))
            // A parked image of the shape whose memory reaches past the held range comes back as itself (`parked_tail`): the transfer is into
            // its own format; one whose bytes there are not proven its own is no transfer of the memory.
            && match self.parked_tail(base, ask) {
                None => true,
                Some(Ok(_)) => !matches!(transfer_between(&held.family, &ask.family, caps), Transfer::Refuse(_)),
                Some(Err(why)) => {
                    self.note_parked_tail_refusal(base, ask, why);
                    false
                }
            }
    }

    /// ALIAS-14 f: a read the arena transfer serves (`read_reshape_served_for`) of a shape a parked image of the base has, whose memory reaches past
    /// the held image's range (pm11ni first L1919 and L1920, q48#92: a 1024x1024 four-layer D32 array of 0x1000000 bytes parked under a 1280x720
    /// RGBA16F image of 0x780000). The held image's write-back (`reshape_sync_for`) gives the arena its own range only. Past it, the newest bytes are
    /// still the parked image's where no write since put another home there, and the arena does not hold them (they are the parked image's GPU
    /// contents): an image made from the arena would take stale bytes as proven. So the parked image comes back (`Reshape::Restore`) and keeps them;
    /// its cells inside the held range are owed from the arena, and a cell the range meets in part is marked unproven (`owe_held_tail`).
    /// * None: no parked image of the asked shape reaches past the held range (the arena holds every byte a new image takes);
    /// * Some(Ok): that restore;
    /// * Some(Err(why)): the parked image's bytes outside the held range are not proven its own, so the read is not served (`unrun`: a cell
    ///   outside it of a level a writer was fetched for with no recorded row; `dropped`: a cell outside it whose proof was taken).
    ///
    /// Cost: nothing without a parked image of the shape; else one walk of the homes table outside the held range, one pass over the surfaces
    /// and one span and one pass over the parked rows per cell of the parked image.
    pub(in crate::gpu::native_frame::images) fn parked_tail(&self, base: u64, ask: &AskedShape) -> Option<Result<HeldTail, &'static str>> {
        self.parked_tail_after(base, ask, false)
    }

    /// [`Self::parked_tail`] with the CPU proof of the parked image (`stale`, `judge_parked_tails`) optionally taken as given: what the gate would say
    /// about every other fact once that proof held. `cpu_proven` is only for the live note of a refusal (`note_parked_tail_refusal`); nothing admits a
    /// read on its answer (`parked_tail` passes false), and no other fact is relaxed. Cost: as `parked_tail`.
    fn parked_tail_after(&self, base: u64, ask: &AskedShape, cpu_proven: bool) -> Option<Result<HeldTail, &'static str>> {
        let held = self.active.surfaces.get(&base)?;
        let (hlo, hhi) = held.range.and_then(|(lo, len)| Some((lo, lo.checked_add(len)?)))?;
        let list = self.contents.parked.get(&base)?;
        let index = list.iter().position(|p| family_of(&p.e) == ask.family)?;
        let p = &list[index];
        let Some((plo, phi)) = p.e.range.and_then(|(lo, len)| Some((lo, lo.checked_add(len)?))) else {
            // Unit N2c, G487 carry: no span to place means no tail to compare with the held range: the answer of an image that reaches nowhere past it,
            // the read is made from the memory (`parked_form_remake` names "range" for its count). Strict keeps the refusal.
            return if self.carrying() { None } else { Some(Err("range")) };
        };
        if hlo <= plo && phi <= hhi {
            return None;
        }
        // G487 carry (live): the facts that prove the tail still holds the parked image's own bytes are not required. The image comes back whatever
        // they say (its tail is read as the image holds it, the game's own write of it), and the first fact left out is named (`HeldTail::carried`) so
        // the restore is counted. Every fact of the image's form and of its cells' layout still holds. With carry off nothing here is skipped.
        let carry = self.carrying();
        let mut carried: Option<&'static str> = None;
        // Only a plain image whose whole contents were proven when it was parked, with no stencil plane the cell refill does not move.
        if let Some(first) = parked_unproven_field_with(p, cpu_proven) {
            if !carry {
                return Some(Err("parked"));
            }
            // The facts of the image's form: its cell refill cannot give the bytes back to a restored image, so under carry it does not come back. The read
            // is made from the memory, after the parked image's own bytes past the held range were written back to it (`parked_form_remake`,
            // `carry_remake_parked_tail`): the answer is the one of a parked image that reaches nowhere past the held range, a new image from the arena.
            if parked_form_fact(p).is_some() {
                return None;
            }
            carried = Some(first);
        }
        let outside = tail_outside((hlo, hhi), (plo, phi));
        let meets = |(b, l): (u64, u64)| outside.iter().any(|&(lo, hi)| b < hi && lo < b.saturating_add(l));
        // No write of any frame seen to shadow it since it was parked (a buffer, CP, DMA, fill, CPU-page, skipped or metadata write, a later
        // shape's writer: `Contents::parked_shadow`) reached its memory there: its bytes there would be stale.
        let image = p.e.image.as_raw();
        match self.contents.parked_shadow.get(&(base, image)).filter(|_| image != 0) {
            None if carry => {
                carried.get_or_insert("shadow_untracked");
            }
            None => return Some(Err("shadow_untracked")),
            Some(writes) if writes.iter().any(|&(a, b)| b <= a || meets((a, b - a))) => {
                if !carry {
                    return Some(Err("shadow"));
                }
                carried.get_or_insert("shadow");
            }
            Some(_) => {}
        }
        // No write of this frame put another home there: only the base's own cells (the parked image's writes while it held the base).
        let own = |h: &Home| matches!(*h, Home::Cell { base: b, .. } | Home::Surface { base: b } | Home::Stencil { base: b, .. } if b == base);
        if outside.iter().any(|&(lo, hi)| self.contents.ledger.homes.pieces(lo, hi).iter().any(|piece| !own(&piece.2))) {
            if !carry {
                return Some(Err("home"));
            }
            carried.get_or_insert("home");
        }
        // No other shape of the base, no plane of the held image and no surface of another base written this frame or an earlier one (held or
        // parked: `session_written`) holds memory there.
        let session = |b: u64| self.contents.session_written.contains(&b);
        if list.iter().enumerate().any(|(j, q)| j != index && q.e.backing_ranges().any(meets))
            || held.stencil.into_iter().chain(held.metadata_range()).any(meets)
            || self.active.surfaces.iter().any(|(&b, e)| b != base && e.backing_ranges().any(meets) && (self.wrote(b, e) || session(b)))
            || self.contents.parked.iter().any(|(&b, l)| b != base && session(b) && l.iter().any(|q| q.e.backing_ranges().any(meets)))
        {
            if !carry {
                return Some(Err("overlap"));
            }
            carried.get_or_insert("overlap");
        }
        // Every cell with bytes outside the held range keeps (or, split, writes back) the parked image's own bytes, so they must be proven its own:
        // * a level a writer fetched for writing (`Rows::attempted`: a bind, `attempt`, names no layer) that no recorded row of the image names did
        //   not run here, and any layer of that level may hold its texels in neither the image nor the arena (`unrun`, as `split_tail` and the
        //   layer sync refuse such a level);
        // * a cell whose recorded proof a write through another alias or a creation over it took (`Rows::dropped`) holds bytes nothing proves.
        // A cell wholly inside the held range takes the held image's bytes from the arena, so neither touches it.
        let rows = &p.rows;
        let unrun = |l: u32| rows.attempted.iter().any(|&(_, a)| a == l) && !rows.recorded.iter().any(|&(_, r, _)| r == l);
        let (mut owed, mut split) = (BTreeSet::new(), BTreeSet::new());
        for y in 0..p.e.layers {
            for l in 0..p.e.levels {
                // Unit N2c, G487 carry: a cell with no span cannot be placed in the arena, so the image is not restored as itself: the read is made from the
                // memory (`parked_form_remake` names "cell"). Strict keeps the refusal.
                let Some((a, b)) = p.e.cell_span(l, y) else { return if carry { None } else { Some(Err("cell")) } };
                if hlo <= a && b <= hhi {
                    owed.insert((l, y));
                    continue;
                }
                if unrun(l) {
                    if !carry {
                        return Some(Err("unrun"));
                    }
                    carried.get_or_insert("unrun");
                }
                if rows.dropped.iter().any(|&(_, dl, dy)| (dl, dy) == (l, y)) {
                    if !carry {
                        return Some(Err("dropped"));
                    }
                    carried.get_or_insert("dropped");
                }
                if a < hhi && hlo < b {
                    split.insert((l, y));
                }
            }
        }
        Some(Ok(HeldTail { index, owed, split, carried }))
    }

    /// ALIAS-14 f, the act: `reshape` restored the parked image `parked_tail` named. Its cells inside the held range take the held image's bytes
    /// from the arena at their first use (`refill_mark_cells`: the detile kernel and `vkCmdCopyBufferToImage`). A cell the range meets in part whose
    /// own bytes outside the range this read wrote back to the arena (`tail_synced`, of this base and this image) is owed the arena's bytes whole the
    /// same way; any other is unproven (`apply_marks`). The rest keep the parked image's own bytes. The write-backs were this read's, so no later
    /// creation takes them. Cost: one refill mark and one alias mark.
    pub(in crate::gpu::native_frame::images) fn owe_held_tail(&mut self, base: u64, tail: HeldTail) {
        self.refills.refill.reshape_synced = None;
        // G487 carry: a restore whose tail facts were not asked is counted as an owed read of `surface_alias_mismatch` (R7).
        if tail.carried.is_some() {
            self.stand_note(PARKED_TAIL_OWED, base, name::SURFACE_ALIAS);
        }
        let image = self.active.surfaces.get(&base).map(|e| e.image.as_raw());
        let synced = match self.contents.tail_synced.take() {
            Some((b, i, cells)) if b == base && Some(i) == image => cells,
            _ => BTreeSet::new(),
        };
        let (whole, part): (BTreeSet<(u32, u32)>, BTreeSet<(u32, u32)>) = tail.split.into_iter().partition(|c| synced.contains(c));
        let owed: BTreeSet<(u32, u32)> = tail.owed.into_iter().chain(whole).collect();
        if !owed.is_empty() {
            self.refill_mark_cells(base, &owed);
        }
        if !part.is_empty() {
            self.apply_marks(base, Marks::Cells(part));
        }
    }

    /// After `reshape_sync_for` wrote the held image back (`reshape_synced`): whether the read it served is one of the forms
    /// `read_reshape_served_for` takes, as `reshape` has no more than the ask (the survey and the act asked with the use). Cost: three comparisons.
    pub(in crate::gpu::native_frame::images) fn read_reshape_served_synced(&self, base: u64, ask: &AskedShape) -> bool {
        let colour = ask.family.format;
        self.read_reshape_served(base, ask)
            || depth_twin(colour).is_some_and(|twin| self.read_reshape_served_for(base, ask, twin, true))
            || self.read_reshape_served_for(base, ask, colour, true)
    }

    /// Whether the depth twin `twin` of the compared colour shape `colour` cannot be made from the recorded colour image held at `base` (the transfer
    /// into the depth image is refused, `IMAGE_REFILL_DEPTH_RANGE`: Vulkan writes poison where a copy into a 32-bit depth aspect carries values
    /// outside [0,1], and a float T# holds any bits) while the colour image of `colour` can (`read_reshape_served_for`). The compared read then
    /// takes the colour image and the shader's own comparison instead of a refusal; no depth image is made from bytes it cannot hold. Cost: two
    /// transfer decisions, only where another shape of a written image is read with a comparison.
    pub(in crate::gpu::native_frame::images) fn compare_twin_unfed(&self, base: u64, colour: &Family, twin: vk::Format) -> bool {
        let Some(e) = self.active.surfaces.get(&base) else { return false };
        let ask = AskedShape { family: *colour, stencil: false, plane_of_held: false, write: false };
        matches!(transfer_between(&family_of(e), &Family { format: twin, ..*colour }, self.transfer_caps()), Transfer::Refuse(why) if why == IMAGE_REFILL_DEPTH_RANGE)
            && self.read_reshape_served_for(base, &ask, colour.format, true)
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
                if matches!(h, Home::Unknown(_) | Home::Stencil { .. }) {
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
                Home::Stencil { base: w, .. } if w != base => {
                    if self.stencil_piece_can_owe(w, base, (a, z), &cells).is_ok() {
                        good.push(Piece { span: (a, z), writer: Some(w), cells });
                    } else {
                        blocked.extend(cells);
                    }
                }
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
        self.creation_piece_for(base, me, caps, w, home, span, cells, earlier, None)
    }

    /// Only the mixed transfer supplies a stamp. Its scatter is bounded to the exact
    /// home interval, whereas ordinary write-back consumes a whole image layer.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn creation_piece_for(&self, base: u64, me: &Entry, caps: TransferCaps, w: u64, home: Home, span: (u64, u64), cells: &BTreeSet<(u32, u32)>, earlier: bool, clipped_stamp: Option<u64>) -> bool {
        let Some(writer) = self.active.surfaces.get(&w) else { return false };
        if (earlier && !writer.native_made) || !self.creation_transfer_allowed(base, me, caps, w, writer, cells) {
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
        if let (Some(stamp), Home::Cell { base: owner, level, layer }) = (clipped_stamp, home) {
            let key = (w, level, layer);
            let ledger = &self.contents.ledger;
            if owner == w && !ledger.recorded.contains(&key) && ledger.dropped.contains(&key)
                && !ledger.refused.contains(&key) && ledger.split_owners.get(&key) == Some(&(writer.image, stamp))
            {
                return self.writer_piece_ordered(w, writer, level, layer, span);
            }
        }
        !writer_cells.is_empty() && writer_cells.iter().all(|&(l, y)| (earlier || self.contents.ledger.recorded.contains(&(w, l, y))) && self.writer_cell_holds_piece(w, writer, l, y, span))
    }

    #[allow(clippy::too_many_arguments)]
    fn creation_transfer_allowed(&self, base: u64, me: &Entry, caps: TransferCaps, w: u64, writer: &Entry, cells: &BTreeSet<(u32, u32)>) -> bool {
        if writer.aspect == vk::ImageAspectFlags::COLOR && me.aspect == vk::ImageAspectFlags::COLOR
            && writer.format != me.format
            && !format_table::color(writer.format).zip(format_table::color(me.format)).is_some_and(|(from, to)| from.block == to.block)
        {
            // Native color images do not supply a guest byte stream across a
            // texel size change. C can still compose separately proved bytes.
            return false;
        }
        self.aliases.overlap.get(&base).is_some_and(|v| v.contains(&w))
            && !cells.is_empty() && writer_gives_bytes(writer, caps) && partner_takes_bytes(me, cells, caps)
            && !matches!(transfer_between(&family_of(writer), &family_of(me), caps), Transfer::Refuse(_))
            && (!me.compressed() || self.alias_plain_cells(base, cells))
    }

    /// Use only for a private scatter backed by an exact current receipt.
    /// The source can owe newer bytes elsewhere in its layer. The scatter
    /// leaves them alone, and the plan must prove their own homes separately.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ordered_creation_piece(&self, base: u64, me: &Entry, caps: TransferCaps, w: u64, writer: &Entry,
        layer: u32, span: (u64, u64), cells: &BTreeSet<(u32, u32)>,
    ) -> bool {
        self.creation_transfer_allowed(base, me, caps, w, writer, cells)
            && self.contents.ledger.unproven(w, 0, 0, (layer, 1), writer.holes(), writer.incomplete).is_none()
            && self.writer_alias_clear(w, span)
    }

    fn writer_alias_clear(&self, w: u64, span: (u64, u64)) -> bool {
        self.alias_record(w).is_none_or(|r| !r.owes_every_cell() && !r.alias_meets_span(span.0, span.1))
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
        self.writer_piece_ordered(w, e, l, y, span)
    }

    fn writer_piece_ordered(&self, w: u64, e: &Entry, l: u32, y: u32, span: (u64, u64)) -> bool {
        if !self.writer_alias_clear(w, span) {
            return false;
        }
        if !self.refill_view_owed(w, (l, l), (y, 1)) {
            return true;
        }
        let Some((a, z)) = e.cell_span(l, y) else { return false };
        !self.contents.ledger.homes.pieces(a, z).iter().any(|p| matches!(p.2, Home::Arena | Home::Unknown(_)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::tests::entry;
    use crate::gpu::native_frame::detile::{GAME_PIPES, SurfaceDesc};

    const A: u64 = 0x1000_0000;

    fn layout(height: u32, slices: u32) -> NativeLayout {
        NativeLayout::new_evidence(&SurfaceDesc { sw_mode: 27, format: 56, width: 512, height, levels: 1, slices, linear_pitch: None }, GAME_PIPES).expect("layout")
    }

    /// pm11ni first q48#92 in small: a four-layer D32 array parked at `A` and shadowed, under a recorded colour image of another shape whose range
    /// ends inside the array's layer 1. Returns the store, the compared read of the parked shape and the parked layer stride.
    fn fixture(caps: TransferCaps) -> (NativeImages, AskedShape, u64) {
        let mut s = NativeImages::new();
        s.refills.transfer_caps = Some(caps);
        let mut parked = entry(A, layout(512, 4), 1, 4, Made::Depth);
        parked.format = vk::Format::D32_SFLOAT;
        parked.aspect = vk::ImageAspectFlags::DEPTH;
        let ss = parked.slice.expect("stride");
        let mut held = entry(A, layout(256, 3), 1, 3, Made::Texture);
        held.format = vk::Format::R16G16B16A16_SFLOAT;
        held.height = 256;
        let (_, len) = held.range.expect("range");
        assert!(ss < len && len < 2 * ss, "the held range ends inside the parked layer 1");
        let ask = AskedShape { family: family_of(&parked), stencil: false, plane_of_held: false, write: false };
        s.surf_insert(A, held);
        s.contents.ledger.record_levels(A, 0, 0, (0, 3));
        // A real parked image starts a fresh per-handle book at park_current.
        parked.image = vk::Image::from_raw(0x8d);
        s.contents.parked_shadow.insert((A, parked.image.as_raw()), Vec::new());
        s.contents.parked.entry(A).or_default().push(Parked { e: parked, rows: Rows::default(), shadowed: true });
        (s, ask, ss)
    }

    #[test]
    fn parked_tails_require_their_own_tracking_and_keep_foreign_and_forfeited_ranges() {
        let (mut s, ask, ss) = fixture(TransferCaps::of_device(true));
        let last = A + 3 * ss;
        assert!(matches!(s.parked_tail(A, &ask), Some(Ok(_))));
        s.shadow_parked_by(A + ss, &[(A, A + 4)]);
        assert!(matches!(s.parked_tail(A, &ask), Some(Ok(_))));
        s.shadow_parked_by(A + ss, &[(last, last + 4)]);
        assert_eq!(s.parked_tail(A, &ask), Some(Err("shadow")));
        s.contents.parked_shadow.clear();
        assert_eq!(s.parked_tail(A, &ask), Some(Err("shadow_untracked")));
        done(s);

        let (mut s, ask, ss) = fixture(TransferCaps::of_device(true));
        let held = s.surf_remove(&A).unwrap();
        s.alias_forfeit(A, &[(A + 3 * ss, A + 3 * ss + 4)]);
        s.surf_insert(A, held);
        assert_eq!(s.parked_tail(A, &ask), Some(Err("shadow")));
        done(s);
    }

    fn done(mut s: NativeImages) {
        s.contents.parked.clear();
        s.active.surfaces.clear();
    }

    /// pm12ai L2204 (gfx#3511) in small: a compressed, recorded RGBA8 image at `A` read as an RGBA16F image whose memory reaches past the held
    /// range, nothing parked. Returns the store and the ask.
    fn compressed_rgba8_under_rgba16f() -> (NativeImages, AskedShape) {
        let mut s = NativeImages::new();
        s.refills.transfer_caps = Some(TransferCaps::of_device(true));
        let mut held = entry(A, layout(256, 1), 1, 1, Made::Texture);
        held.format = vk::Format::R8G8B8A8_UNORM;
        held.height = 256;
        held.dcc = true;
        held.image = vk::Image::from_raw(0x51);
        s.surf_insert(A, held);
        s.contents.ledger.record_levels(A, 0, 0, (0, 1));
        let family = Family { format: vk::Format::R16G16B16A16_SFLOAT, ..family_of(&s.active.surfaces[&A]) };
        (s, AskedShape { family, stencil: false, plane_of_held: false, write: false })
    }

    /// Knowing the compression state does not establish a cross-size tiled view.
    #[test]
    fn a_colour_reshape_cannot_use_tiled_bytes_of_a_different_texel_size() {
        use crate::gpu::native_frame::images::refill::metastate::MetaState;
        let plain = |s: &mut NativeImages, state: MetaState| s.meta_set_state(A, 0x2000_0000, 0x2000_1000, state);

        let (mut s, ask) = compressed_rgba8_under_rgba16f();
        assert!(!s.read_reshape_served(A, &ask), "no metadata state: the bytes are the console's compressed bytes");
        plain(&mut s, MetaState::Cleared);
        assert!(!s.read_reshape_served(A, &ask), "a cleared image's data bytes are not its contents");
        plain(&mut s, MetaState::Plain);
        assert!(!s.read_reshape_served(A, &ask), "plain metadata gives no linear byte stream");
        assert!(!s.read_reshape_served_synced(A, &ask));
        assert!(!s.read_reshape_served(A, &AskedShape { write: true, ..ask }), "a write is not a read");
        assert!(!s.read_reshape_served(A, &AskedShape { stencil: true, ..ask }));
        assert!(!s.read_reshape_served(A, &AskedShape { plane_of_held: true, ..ask }));
        assert!(!s.read_reshape_served_for(A, &ask, vk::Format::R16G16B16A16_SFLOAT, true), "a compared read keeps its own route");
        assert!(!s.read_reshape_served(A, &AskedShape { family: family_of(&s.active.surfaces[&A]), ..ask }), "the held shape needs no transfer");

        s.meta_reset_image(A);
        assert!(!s.read_reshape_served(A, &ask), "a write of the image ends the plain state");
        plain(&mut s, MetaState::Plain);
        assert!(!s.read_reshape_served(A, &ask));

        let (_, len) = s.active.surfaces[&A].range.expect("range");
        s.contents.ledger.homes.put(A + len, A + len + 0x100, Home::Surface { base: A + 0x4000_0000 }, 1);
        assert!(!s.read_reshape_served(A, &ask), "bytes past the held range that another surface holds are not the arena's");
        done(s);

        let (mut s, ask) = compressed_rgba8_under_rgba16f();
        plain(&mut s, MetaState::Plain);
        s.active.surfaces.get_mut(&A).unwrap().stale = true;
        assert!(!s.read_reshape_served(A, &ask), "a stale held image is not written back");
        s.active.surfaces.get_mut(&A).unwrap().stale = false;
        s.active.surfaces.get_mut(&A).unwrap().prior_shape_wrote = true;
        assert!(!s.read_reshape_served(A, &ask), "an image made over an earlier shape's bytes is not written back");
        done(s);

        let (mut s, ask) = compressed_rgba8_under_rgba16f();
        s.refills.transfer_caps = Some(TransferCaps::of_device(true));
        s.active.surfaces.get_mut(&A).unwrap().dcc = false;
        assert!(!s.read_reshape_served(A, &ask), "an uncompressed colour read of another colour shape stays refused (declared view checks)");
        done(s);
    }

    /// G487 carry (R7, pm12ci q48#92/#104: a D32 1024x1024 array parked under a held RGBA16F image, `surface_alias_mismatch`): under carry the facts
    /// that only prove the parked tail's bytes (the CPU proof, writers that did not run, a shadow, another home, another surface, a refused or
    /// dropped row) no longer refuse the restore; the first one is named in `HeldTail::carried` and the restore is counted
    /// (`stand_in:parked_tail_owed`). With carry off each keeps its refusal. Unit N2b: every value `HeldTail::carried` can name has a case here (the
    /// facts of the image's form are the remake test's: `n20n2b_a_parked_image_of_another_form_is_remade_from_memory_under_carry`).
    #[test]
    fn n20n2_a_parked_tail_with_unproven_facts_is_restored_under_carry_only() {
        let carried = |s: &NativeImages, ask: &AskedShape| match s.parked_tail(A, ask) {
            Some(Ok(t)) => Ok(t.carried),
            Some(Err(why)) => Err(why),
            None => panic!("a parked image past the held range is a candidate"),
        };
        type Setup = fn(&mut NativeImages, u64);
        let refused_rows: Setup = |s, _| s.contents.parked.get_mut(&A).expect("parked")[0].rows.refused.push((A, 0, 2));
        let stale: Setup = |s, _| s.contents.parked.get_mut(&A).expect("parked")[0].e.stale = true;
        let untracked: Setup = |s, _| s.contents.parked_shadow.clear();
        let home: Setup = |s, ss| s.contents.ledger.homes.put(A + 3 * ss, A + 3 * ss + 0x100, Home::Arena, 1);
        let shadow: Setup = |s, ss| {
            let held = s.surf_remove(&A).unwrap();
            s.alias_forfeit(A, &[(A + 3 * ss, A + 3 * ss + 4)]);
            s.surf_insert(A, held);
        };
        // Unit N2b: the nine values no case named. The writers that did not run (the parked image's own flags) ...
        let incomplete: Setup = |s, _| s.contents.parked.get_mut(&A).expect("parked")[0].e.incomplete = true;
        let created_holes: Setup = |s, _| s.contents.parked.get_mut(&A).expect("parked")[0].e.created_holes = true;
        let prior_shape_wrote: Setup = |s, _| s.contents.parked.get_mut(&A).expect("parked")[0].e.prior_shape_wrote = true;
        let pending: Setup = |s, _| s.contents.parked.get_mut(&A).expect("parked")[0].e.pending.push("x".to_string());
        let deferred: Setup = |s, _| s.contents.parked.get_mut(&A).expect("parked")[0].e.deferred.push("x".to_string());
        let carried_writers: Setup = |s, _| s.contents.parked.get_mut(&A).expect("parked")[0].e.carried.push("x".to_string());
        // ... another shape of the base whose memory lies in the tail, a level a writer was fetched for with no recorded row, and a dropped proof.
        let overlap: Setup = |s, _| {
            let other = entry(A, layout(512, 2), 1, 2, Made::Texture);
            assert!(family_of(&other) != family_of(&s.contents.parked[&A][0].e), "another shape");
            s.contents.parked.get_mut(&A).expect("parked").push(Parked { e: other, rows: Rows::default(), shadowed: false });
        };
        let unrun: Setup = |s, _| s.contents.parked.get_mut(&A).expect("parked")[0].rows.attempted.push((A, 0));
        let dropped: Setup = |s, _| s.contents.parked.get_mut(&A).expect("parked")[0].rows.dropped.push((A, 0, 2));
        let cases = [
            ("refused_rows", refused_rows, "parked"),
            ("stale", stale, "parked"),
            ("shadow_untracked", untracked, "shadow_untracked"),
            ("home", home, "home"),
            ("shadow", shadow, "shadow"),
            ("incomplete", incomplete, "parked"),
            ("created_holes", created_holes, "parked"),
            ("prior_shape_wrote", prior_shape_wrote, "parked"),
            ("pending", pending, "parked"),
            ("deferred", deferred, "parked"),
            ("carried", carried_writers, "parked"),
            ("overlap", overlap, "overlap"),
            ("unrun", unrun, "unrun"),
            ("dropped", dropped, "dropped"),
        ];
        for (fact, setup, strict) in cases {
            let (mut s, ask, ss) = fixture(TransferCaps::of_device(true));
            setup(&mut s, ss);
            assert_eq!(carried(&s, &ask), Err(strict), "carry off: {fact} keeps its refusal");
            assert!(!s.read_reshape_served(A, &ask), "carry off: {fact} is not served");
            s.stand.carry = true;
            assert_eq!(carried(&s, &ask), Ok(Some(fact)), "carry: {fact} is named, not refused");
            assert!(s.read_reshape_served(A, &ask), "carry: a read with {fact} unproven is served");
            // Run-all stand-ins are not carry: the refusal stands.
            s.stand.on = true;
            assert_eq!(carried(&s, &ask), Err(strict), "stand-ins on: {fact} keeps its refusal");
            s.stand.on = false;
            done(s);
        }

        // The facts of the form are not restores under carry (unit N2b): the image is remade from the memory (`parked_tail` says None, as for a parked image
        // that reaches nowhere past the held range); with carry off they keep the refusal.
        let (mut s, _, _) = fixture(TransferCaps::of_device(true));
        s.contents.parked.get_mut(&A).expect("parked")[0].e.samples = 4;
        let ask4 = AskedShape { family: family_of(&s.contents.parked[&A][0].e), stencil: false, plane_of_held: false, write: false };
        assert_eq!(s.parked_tail(A, &ask4), Some(Err("parked")), "carry off: samples is the image's form");
        s.stand.carry = true;
        assert_eq!(s.parked_tail(A, &ask4), None, "carry: remade from the memory");
        assert_eq!(s.parked_form_remake(A, &ask4), Some("samples"));
        done(s);

        // The control with nothing unproven: carry changes nothing.
        let (mut s, ask, _) = fixture(TransferCaps::of_device(true));
        s.stand.carry = true;
        assert_eq!(carried(&s, &ask), Ok(None));
        s.refills.refill.reshape_synced = Some(A);
        assert_eq!(s.reshape(A, &ask), Ok(None));
        assert!(!s.stand.notes.iter().any(|(k, _)| k.contains(PARKED_TAIL_OWED)), "nothing was unproven: nothing is counted");
        done(s);
    }

    /// G487 carry (unit N2b): a parked image past the held range whose form the cell refill moves none of (compressed, stencil, sparse, dense, volume,
    /// samples) does not come back as itself and is not refused: `parked_tail` says None (the read is made from the memory, as for a parked image that
    /// reaches nowhere past the held range) and `parked_form_remake` names the fact. Carry off, and the run-all stand-ins, keep `Err("parked")`; a plain
    /// parked image still comes back; a form fact of a parked image inside the held range changes nothing.
    #[test]
    fn n20n2b_a_parked_image_of_another_form_is_remade_from_memory_under_carry() {
        type Form = fn(&mut Entry);
        let forms: [(&str, Form); 6] = [
            ("compressed", |e| e.dcc = true),
            ("stencil", |e| e.stencil = Some((A + 0x100, 0x100))),
            ("sparse", |e| e.sparse = Some(crate::gpu::native_frame::images::sparse::SparseId(1))),
            ("dense", |e| e.dense = Some(crate::gpu::native_frame::images::sparse::dense::Dense {
                fallback: "test", base: A, slice: 1, layers: 1, lo: 0, hi: 1, view: None, mips: 0..1, spans: Vec::new(), depth_runs: None,
            })),
            ("volume", |e| e.volume = true),
            ("samples", |e| e.samples = 4),
        ];
        for (fact, set) in forms {
            let (mut s, _, _) = fixture(TransferCaps::of_device(true));
            set(&mut s.contents.parked.get_mut(&A).expect("parked")[0].e);
            let ask = AskedShape { family: family_of(&s.contents.parked[&A][0].e), stencil: false, plane_of_held: false, write: false };
            assert_eq!(s.parked_tail(A, &ask), Some(Err("parked")), "carry off: {fact}");
            assert_eq!(s.parked_form_remake(A, &ask), None, "carry off: {fact}");
            s.stand.carry = true;
            s.stand.on = true;
            assert_eq!(s.parked_tail(A, &ask), Some(Err("parked")), "run-all stand-ins are not carry: {fact}");
            assert_eq!(s.parked_form_remake(A, &ask), None);
            s.stand.on = false;
            assert_eq!(s.parked_tail(A, &ask), None, "carry: {fact} is remade from the memory");
            assert_eq!(s.parked_form_remake(A, &ask), Some(fact));
            // The unproven facts of the tail come with it and change nothing: the form is what decides.
            s.contents.parked_shadow.clear();
            assert_eq!(s.parked_tail(A, &ask), None, "{fact} with its tail untracked");
            done(s);
        }

        // Must change nothing: a plain parked image comes back, with carry on as before.
        let (mut s, ask, _) = fixture(TransferCaps::of_device(true));
        s.stand.carry = true;
        assert!(matches!(s.parked_tail(A, &ask), Some(Ok(_))));
        assert_eq!(s.parked_form_remake(A, &ask), None);
        // A parked image inside the held range is no tail at all, whatever its form.
        s.contents.parked.get_mut(&A).expect("parked")[0].e.samples = 4;
        let ask4 = AskedShape { family: family_of(&s.contents.parked[&A][0].e), stencil: false, plane_of_held: false, write: false };
        s.contents.parked.get_mut(&A).expect("parked")[0].e.range = Some((A, 0x1000));
        assert_eq!((s.parked_tail(A, &ask4), s.parked_form_remake(A, &ask4)), (None, None));
        done(s);
    }

    /// G487 carry (unit N2b): the act of the remake. Every cell of the parked image the held range does not hold whole is given to the write-back (the
    /// windows past the range), and the remake is counted `parked_tail_remade_owed`; where the store has no route for the form (a multisampled image) or
    /// refuses, the memory is read as it stands and `..._unsynced_owed` says so. Nothing happens for a plain parked image or with carry off.
    #[test]
    fn n20n2b_the_remake_of_a_parked_image_writes_its_tail_back_or_counts_that_it_could_not() {
        use crate::gpu::native_frame::issue::seam::fakes::{HoleList, NoteRecorder, OneRun};
        let run = |s: &mut NativeImages, ask: &AskedShape, ss: u64| {
            let arena = OneRun { base: A, bytes: vec![0; (4 * ss) as usize], save_holes: Vec::new() };
            let (mut rec, mut holes) = (NoteRecorder::default(), HoleList::default());
            let held = s.active.surfaces[&A].range.map(|(lo, len)| (lo, lo + len)).expect("held range");
            s.sync_held_tail(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, A, ask, held);
        };
        let notes = |s: &NativeImages, what: &str| s.stand.notes.iter().filter(|(k, _)| k == &format!("stand_in:{what}")).count();

        // Multisampled: the write-back has no route for it, so the memory stays as it is and the count says so.
        let (mut s, _, ss) = fixture(TransferCaps::of_device(true));
        s.stand.carry = true;
        s.contents.parked.get_mut(&A).expect("parked")[0].e.samples = 4;
        let ask = AskedShape { family: family_of(&s.contents.parked[&A][0].e), stencil: false, plane_of_held: false, write: false };
        run(&mut s, &ask, ss);
        assert_eq!((notes(&s, PARKED_TAIL_REMADE_OWED), notes(&s, PARKED_TAIL_REMADE_UNSYNCED_OWED)), (1, 1));
        assert!(s.stand.notes.contains(&(name::SURFACE_ALIAS.to_string(), A)));
        done(s);

        // Must change nothing: carry off counts nothing, and a plain parked image is restored, not remade.
        let (mut s, ask, ss) = fixture(TransferCaps::of_device(true));
        s.contents.parked.get_mut(&A).expect("parked")[0].e.dcc = true;
        let ask_dcc = AskedShape { family: family_of(&s.contents.parked[&A][0].e), ..ask };
        run(&mut s, &ask_dcc, ss);
        assert!(s.stand.notes.is_empty(), "carry off");
        s.contents.parked.get_mut(&A).expect("parked")[0].e.dcc = false;
        s.stand.carry = true;
        run(&mut s, &ask, ss);
        assert_eq!(notes(&s, PARKED_TAIL_REMADE_OWED), 0, "a plain image is restored");
        done(s);
    }

    /// G487 carry (unit N2c): a parked image the gate cannot place (no memory span, or a cell with no span) is no refusal under carry: `parked_tail_after`
    /// gives no tail (the answer of an image that reaches nowhere past the held range) and `parked_form_remake` names "range" or "cell", so the act counts
    /// the remake. Strict and run-all stand-ins keep the gate's own refusals, and a plain image with spans is not remade.
    #[test]
    fn n20n2c_a_parked_image_with_no_span_is_remade_from_memory_under_carry_only() {
        let (mut s, ask, _) = fixture(TransferCaps::of_device(true));
        // A plain parked image with every span: not remade, with carry on or off.
        assert_eq!(s.parked_form_remake(A, &ask), None, "carry off");
        s.stand.carry = true;
        assert_eq!(s.parked_form_remake(A, &ask), None, "a plain parked image is restored");
        // No span: carry names it, carry off and the stand-ins name nothing.
        s.contents.parked.get_mut(&A).expect("parked")[0].e.range = None;
        assert_eq!(s.parked_form_remake(A, &ask), Some("range"));
        s.stand.on = true;
        assert_eq!(s.parked_form_remake(A, &ask), None, "run-all stand-ins never carry");
        s.stand.on = false;
        s.stand.carry = false;
        assert_eq!(s.parked_form_remake(A, &ask), None, "carry off");
        done(s);
    }

    /// G487 carry (unit N2b): the colour read of another shape is served whatever the facts of `route` say (an unclean held image, a shape of no known
    /// size), each missing fact named for its count; with carry off the read keeps its refusal.
    #[test]
    fn n20n2b_a_colour_read_goes_without_the_facts_of_the_route_under_carry_only() {
        let (mut s, ask) = compressed_rgba8_under_rgba16f();
        // A native image: its writers ran, so the read of another shape is `Reshape::Refuse`.
        s.active.surfaces.get_mut(&A).unwrap().native_made = true;
        let cases: [fn(&mut NativeImages); 3] = [
            |s| s.active.surfaces.get_mut(&A).unwrap().prior_shape_wrote = true,
            |s| s.active.surfaces.get_mut(&A).unwrap().created_holes = true,
            |s| s.active.surfaces.get_mut(&A).unwrap().incomplete = true,
        ];
        for set in cases {
            set(&mut s);
            assert!(!s.read_reshape_served(A, &ask), "carry off: refused as before");
            s.stand.carry = true;
            assert!(s.carry_colour_reimport(A, &ask), "carry: served");
            assert_eq!(s.carry_colour_missing(A, &ask), Some("held_unproven"));
            assert!(s.read_reshape_served(A, &ask), "carry: served");
            s.stand.carry = false;
            let e = s.active.surfaces.get_mut(&A).unwrap();
            (e.prior_shape_wrote, e.created_holes, e.incomplete) = (false, false, false);
        }
        // A shape of no known size: served, named `asked_size_unknown`.
        let ask_unknown = AskedShape {
            family: Family { format: vk::Format::BC7_UNORM_BLOCK, ..family_of(&s.active.surfaces[&A]) }, stencil: false, plane_of_held: false, write: false,
        };
        s.stand.carry = true;
        assert!(s.carry_colour_reimport(A, &ask_unknown));
        assert_eq!(s.carry_colour_missing(A, &ask_unknown), Some("asked_size_unknown"));
        // Every fact held: nothing is missing, and the read is served as before.
        assert_eq!(s.carry_colour_missing(A, &ask), None);
        assert!(s.carry_colour_reimport(A, &ask));
        // Still not a carry: a write, a stencil or plane read, the held shape, a run-all stand-in.
        assert!(!s.carry_colour_reimport(A, &AskedShape { write: true, ..ask }));
        assert!(!s.carry_colour_reimport(A, &AskedShape { stencil: true, ..ask }));
        assert!(!s.carry_colour_reimport(A, &AskedShape { plane_of_held: true, ..ask }));
        s.stand.on = true;
        assert!(!s.carry_colour_reimport(A, &ask), "run-all stand-ins are not carry");
        s.stand.on = false;
        done(s);

        // An unrecorded held image (no recorded row, not made by a native command) is served too: the memory holds what the writers that did not run left.
        let (mut s, ask) = compressed_rgba8_under_rgba16f();
        s.contents.ledger.recorded.clear();
        assert!(!s.carry_colour_reimport(A, &ask), "carry off");
        s.stand.carry = true;
        assert!(s.carry_colour_reimport(A, &ask));
        assert_eq!(s.carry_colour_missing(A, &ask), Some("held_unrecorded"));
        done(s);
    }

    /// G487 carry: the restore of a parked tail whose facts were not asked is counted as an owed read of `surface_alias_mismatch`, and the cells
    /// inside the held range are owed the arena's bytes as for a proven tail.
    #[test]
    fn n20n2_a_carried_parked_tail_restore_is_counted_owed() {
        let (mut s, ask, _) = fixture(TransferCaps::of_device(true));
        s.stand.carry = true;
        s.contents.parked.get_mut(&A).expect("parked")[0].rows.refused.push((A, 0, 2));
        assert!(s.read_reshape_served(A, &ask));
        s.refills.refill.reshape_synced = Some(A);
        assert_eq!(s.reshape(A, &ask), Ok(None), "restored");
        assert_eq!(s.active.surfaces[&A].format, vk::Format::D32_SFLOAT);
        assert!(s.refill_view_owed(A, (0, 0), (0, 1)), "layer 0 takes the held image's bytes from the arena");
        assert!(!s.refill_view_owed(A, (0, 0), (1, 3)), "the tail keeps the parked bytes");
        assert!(s.stand.notes.contains(&(format!("stand_in:{PARKED_TAIL_OWED}"), A)), "{:?}", s.stand.notes);
        assert!(s.stand.notes.contains(&(name::SURFACE_ALIAS.to_string(), A)));
        done(s);
    }

    /// G487 carry: a colour read of another colour shape of a compressed, recorded image is served by the write-back and the creation fill
    /// (`carry_colour_reimport`), counted `colour_reimport_owed`, and the same read with carry off, as a write, a stencil or plane read, or of
    /// the held shape stays refused.
    #[test]
    fn n20n2_a_colour_read_of_another_shape_is_served_under_carry_only() {
        let (mut s, ask) = compressed_rgba8_under_rgba16f();
        // A native image: its writers ran (`wrote`), so the read of another shape is `Reshape::Refuse` and not a new image.
        s.active.surfaces.get_mut(&A).unwrap().native_made = true;
        assert!(!s.carry_colour_reimport(A, &ask), "carry off");
        assert!(!s.read_reshape_served(A, &ask), "carry off: refused as before");
        s.stand.carry = true;
        s.stand.on = true;
        assert!(!s.carry_colour_reimport(A, &ask), "run-all stand-ins are not carry");
        s.stand.on = false;
        assert!(!s.carry_colour_reimport(A, &AskedShape { write: true, ..ask }), "a write is not a read");
        assert!(!s.carry_colour_reimport(A, &AskedShape { stencil: true, ..ask }));
        assert!(!s.carry_colour_reimport(A, &AskedShape { plane_of_held: true, ..ask }));
        let held = family_of(&s.active.surfaces[&A]);
        assert!(!s.carry_colour_reimport(A, &AskedShape { family: held, ..ask }), "the held shape needs no transfer");
        assert!(s.carry_colour_reimport(A, &ask), "carry: the plain texels are written back and the shape reads the memory");
        assert!(s.read_reshape_served(A, &ask));
        done(s);
    }

    /// ALIAS-14 f: after the held image's write-back the parked array comes back as the base's image, not a new image from the arena. Layer 0
    /// (inside the held range) is owed the written-back bytes, layer 1 (met in part) is unproven, layers 2 and 3 keep the parked bytes, and the
    /// held image is parked, not dropped. Without the write-back the act still refuses.
    #[test]
    fn a_parked_shape_past_the_held_range_comes_back_with_only_the_overlap_owed() {
        let (mut s, ask, _) = fixture(TransferCaps::of_device(true));
        let tail = s.parked_tail(A, &ask).expect("a parked image past the held range").expect("its tail is its own");
        assert_eq!(tail, HeldTail { index: 0, owed: [(0, 0)].into(), split: [(0, 1)].into(), carried: None });
        assert!(s.read_reshape_served(A, &ask), "the survey serves the read");
        assert_eq!(s.reshape(A, &ask), Err(name::SURFACE_ALIAS), "no write-back: the act refuses as before");
        assert_eq!(s.active.surfaces[&A].format, vk::Format::R16G16B16A16_SFLOAT);
        s.refills.refill.reshape_synced = Some(A);
        assert_eq!(s.reshape(A, &ask), Ok(None), "restored: nothing is made");
        let e = &s.active.surfaces[&A];
        assert_eq!((e.format, e.layers), (vk::Format::D32_SFLOAT, 4));
        assert!(e.alias_holes.cells.contains(&(0, 1)) && !e.alias_holes.cells.contains(&(0, 0)) && !e.alias_holes.cells.contains(&(0, 2)));
        assert!(s.refill_view_owed(A, (0, 0), (0, 1)), "layer 0 takes the held image's bytes from the arena");
        assert!(!s.refill_view_owed(A, (0, 0), (1, 3)), "the tail keeps the parked bytes");
        assert_eq!(s.refills.refill.reshape_synced, None, "the write-back was this read's");
        assert_eq!(s.contents.parked[&A].len(), 1);
        assert_eq!(s.contents.parked[&A][0].e.format, vk::Format::R16G16B16A16_SFLOAT, "the held image is parked");
        done(s);
    }

    /// The controls: another home past the held range, a refused writer of the parked image and a device that cannot move the bytes into depth
    /// keep the refusal and the parked image; a parked image inside the held range is the arena's new image as before.
    #[test]
    fn a_parked_tail_that_is_not_its_own_keeps_the_refusal() {
        let (mut s, ask, ss) = fixture(TransferCaps::of_device(true));
        s.contents.ledger.homes.put(A + 3 * ss, A + 3 * ss + 0x100, Home::Arena, 1);
        assert_eq!(s.parked_tail(A, &ask), Some(Err("home")));
        assert!(!s.read_reshape_served(A, &ask));
        s.refills.refill.reshape_synced = Some(A);
        assert_eq!(s.reshape(A, &ask), Err(name::SURFACE_ALIAS));
        assert_eq!((s.active.surfaces[&A].format, s.contents.parked[&A][0].e.format), (vk::Format::R16G16B16A16_SFLOAT, vk::Format::D32_SFLOAT));
        done(s);

        let (mut s, ask, _) = fixture(TransferCaps::of_device(true));
        s.contents.parked.get_mut(&A).expect("parked")[0].rows.refused.push((A, 0, 2));
        assert_eq!(s.parked_tail(A, &ask), Some(Err("parked")));
        assert!(!s.read_reshape_served(A, &ask));
        done(s);

        let (mut s, ask, _) = fixture(TransferCaps::of_device(false));
        assert!(!s.read_reshape_served(A, &ask));
        s.refills.refill.reshape_synced = Some(A);
        assert_eq!(s.reshape(A, &ask), Err(IMAGE_REFILL_DEPTH_RANGE));
        assert_eq!(s.contents.parked[&A][0].e.format, vk::Format::D32_SFLOAT);
        done(s);

        let (mut s, ask, _) = fixture(TransferCaps::of_device(true));
        let held = s.active.surfaces[&A].range;
        s.contents.parked.get_mut(&A).expect("parked")[0].e.range = held;
        assert_eq!(s.parked_tail(A, &ask), None, "inside the held range: the arena holds every byte");
        s.refills.refill.reshape_synced = Some(A);
        assert_eq!(s.reshape(A, &ask), Ok(Some(true)));
        done(s);
    }

    /// pm11vi first L1872 and L1916 (q48#92): the parked D32 array's tail was marked stale (`parked_tail_cpu_writable`), so `parked_tail` said `parked`
    /// and the read stayed `surface_alias_mismatch` with no `parked_tail_sync` row. The gate names the first fact of the parked image itself, in the
    /// gate's order, and a plain proven image names none (the read is served).
    #[test]
    fn a_parked_image_the_tail_gate_refuses_names_its_first_fact() {
        let (mut s, ask, _) = fixture(TransferCaps::of_device(true));
        s.retirement.live_retire = true;
        assert_eq!(parked_unproven_field(&s.contents.parked[&A][0]), None);
        assert!(s.read_reshape_served(A, &ask), "a plain proven parked image is taken back");
        s.contents.parked.get_mut(&A).expect("parked")[0].rows.refused.push((A, 0, 2));
        assert_eq!(parked_unproven_field(&s.contents.parked[&A][0]), Some("refused_rows"));
        s.contents.parked.get_mut(&A).expect("parked")[0].e.stale = true;
        assert_eq!(parked_unproven_field(&s.contents.parked[&A][0]), Some("stale"), "the CPU proof is the first fact");
        assert_eq!(s.parked_tail(A, &ask), Some(Err("parked")));
        assert!(!s.read_reshape_served(A, &ask), "no byte of an unproven tail is served");
        s.contents.parked.get_mut(&A).expect("parked")[0].e.stale = false;
        s.contents.parked.get_mut(&A).expect("parked")[0].rows.refused.clear();
        s.contents.parked.get_mut(&A).expect("parked")[0].e.samples = 4;
        assert_eq!(parked_unproven_field(&s.contents.parked[&A][0]), Some("samples"));
        // `samples` is part of the shape (`Family::samples`): a four-sample parked image is not the one-sample shape asked, so `parked_tail` does not
        // find a candidate at all and never reaches its gate. The read is then the arena's, a new image of the asked shape from the held image's
        // write-back, not a refused tail: the tail gate neither served nor refused it, and that other path is proven by its own checks.
        assert_eq!(s.parked_tail(A, &ask), None, "a parked image of another sample count is no candidate of this ask");
        assert!(s.read_reshape_served(A, &ask), "the asked shape is served from the arena, not from the unproven parked image");
        // The refusal of an unproven tail is a candidate's: the same four-sample image asked for as its own shape is found, and the gate names its
        // first fact. No byte of it is served, whatever the transfer decides.
        let ask4 = AskedShape { family: family_of(&s.contents.parked[&A][0].e), stencil: false, plane_of_held: false, write: false };
        assert_eq!(ask4.family.samples, 4);
        assert_eq!(s.parked_tail(A, &ask4), Some(Err("parked")), "a candidate whose own fact is unproven keeps the refusal");
        assert!(!s.read_reshape_served(A, &ask4), "no byte of an unproven four-sample tail is served");
        // The control reversed: once the parked image is one-sample again it is the candidate of the first ask and is taken back.
        s.contents.parked.get_mut(&A).expect("parked")[0].e.samples = 1;
        assert_eq!(parked_unproven_field(&s.contents.parked[&A][0]), None);
        assert!(matches!(s.parked_tail(A, &ask), Some(Ok(_))));
        assert!(s.read_reshape_served(A, &ask));
        done(s);
    }

    /// ALIAS-14 f, the split cell (q48#92 layer 1): its parts past the held range are the parked image's own bytes, layer-relative. Once they were
    /// written back (`tail_synced` of this base and image), the restore owes the whole cell the arena's bytes and leaves nothing unproven; the
    /// cells past it keep the parked bytes. A write-back of another base is not this cell's: it stays unproven and is owed nothing.
    #[test]
    fn a_split_cell_whose_own_tail_was_written_back_is_owed_whole() {
        let (mut s, ask, ss) = fixture(TransferCaps::of_device(true));
        let (_, len) = s.active.surfaces[&A].range.expect("range");
        let tail = s.parked_tail(A, &ask).expect("a parked image past the held range").expect("its tail is its own");
        let p = &s.contents.parked[&A][0].e;
        let (_, b) = p.cell_span(0, 1).expect("span");
        let parts = split_tail::tail_parts(p, (A, A + len), &tail.split).expect("parts");
        assert_eq!(parts, vec![((0, 1), vec![(len - ss, b - (A + ss))])], "only the bytes past the held range");
        assert!(len - ss < b - (A + ss));
        s.contents.tail_synced = Some((A, p.image.as_raw(), [(0, 1)].into()));
        s.refills.refill.reshape_synced = Some(A);
        assert_eq!(s.reshape(A, &ask), Ok(None), "restored");
        let e = &s.active.surfaces[&A];
        assert_eq!(e.format, vk::Format::D32_SFLOAT);
        assert!(!e.alias_holes.cells.contains(&(0, 1)), "the split cell is not unproven");
        assert!(s.refill_view_owed(A, (0, 0), (0, 1)) && s.refill_view_owed(A, (0, 0), (1, 1)), "layers 0 and 1 take the arena's bytes");
        assert!(!s.refill_view_owed(A, (0, 0), (2, 2)), "the tail keeps the parked bytes");
        assert_eq!(s.contents.tail_synced, None, "the write-back was this read's");
        done(s);

        let (mut s, ask, _) = fixture(TransferCaps::of_device(true));
        s.contents.tail_synced = Some((A + 0x1000, 0, [(0, 1)].into()));
        s.refills.refill.reshape_synced = Some(A);
        assert_eq!(s.reshape(A, &ask), Ok(None));
        assert!(s.active.surfaces[&A].alias_holes.cells.contains(&(0, 1)), "another base's write-back gives this cell nothing");
        assert!(!s.refill_view_owed(A, (0, 0), (1, 1)));
        done(s);
    }

    /// The shadow book: a write of the held range (the held image's own fill) does not stop the restore; a write of any frame past it (a CPU-page
    /// or buffer write, `shadow_parked`) does, and so does an earlier frame's surface of another base over the tail. The stale image stays parked.
    #[test]
    fn a_parked_tail_any_writer_shadowed_is_not_restored() {
        let (mut s, ask, ss) = fixture(TransferCaps::of_device(true));
        let (_, len) = s.active.surfaces[&A].range.expect("range");
        s.shadow_parked(A, A + len);
        assert!(matches!(s.parked_tail(A, &ask), Some(Ok(_))), "the held range is the held image's");
        s.shadow_parked(A + 3 * ss, A + 3 * ss + 4);
        assert_eq!(s.parked_tail(A, &ask), Some(Err("shadow")));
        assert!(!s.read_reshape_served(A, &ask));
        s.refills.refill.reshape_synced = Some(A);
        assert_eq!(s.reshape(A, &ask), Err(name::SURFACE_ALIAS));
        assert_eq!(s.contents.parked[&A][0].e.format, vk::Format::D32_SFLOAT, "the stale image stays parked");
        done(s);

        let (mut s, ask, ss) = fixture(TransferCaps::of_device(true));
        s.surf_insert(A + 3 * ss, entry(A + 3 * ss, layout(64, 1), 1, 1, Made::Texture));
        assert!(matches!(s.parked_tail(A, &ask), Some(Ok(_))), "a surface nothing wrote holds no other bytes");
        s.contents.session_written.insert(A + 3 * ss);
        assert_eq!(s.parked_tail(A, &ask), Some(Err("overlap")), "an earlier frame's write of another surface");
        done(s);
    }

    /// A writer of the parked array that was fetched for writing (`attempt`: level 0, no layer named) and left no recorded row may hold its
    /// texels in any layer, so layers 2 and 3, which the held image's head never touched, are not the parked image's own: the restore refuses
    /// and the image stays parked. The positive case: the same attempt with its recorded row (a layer the writer ran) restores as before.
    /// A dropped proof refuses only for a cell with bytes outside the held range; layer 0 takes the held image's bytes either way.
    #[test]
    fn a_parked_tail_an_unrecorded_attempt_reached_is_not_restored() {
        let (mut s, ask, _) = fixture(TransferCaps::of_device(true));
        s.contents.parked.get_mut(&A).expect("parked")[0].rows.attempted.push((A, 0));
        assert_eq!(s.parked_tail(A, &ask), Some(Err("unrun")));
        assert!(!s.read_reshape_served(A, &ask));
        s.refills.refill.reshape_synced = Some(A);
        assert_eq!(s.reshape(A, &ask), Err(name::SURFACE_ALIAS));
        assert_eq!(s.contents.parked[&A][0].e.format, vk::Format::D32_SFLOAT, "the unproven image stays parked");
        done(s);

        let (mut s, ask, _) = fixture(TransferCaps::of_device(true));
        let rows = &mut s.contents.parked.get_mut(&A).expect("parked")[0].rows;
        rows.attempted.push((A, 0));
        rows.recorded.push((A, 0, 2));
        let tail = s.parked_tail(A, &ask).expect("a parked image past the held range").expect("the writer's row was recorded");
        assert_eq!(tail, HeldTail { index: 0, owed: [(0, 0)].into(), split: [(0, 1)].into(), carried: None });
        assert!(s.read_reshape_served(A, &ask));
        done(s);

        let (mut s, ask, _) = fixture(TransferCaps::of_device(true));
        s.contents.parked.get_mut(&A).expect("parked")[0].rows.dropped.push((A, 0, 0));
        assert!(matches!(s.parked_tail(A, &ask), Some(Ok(_))), "inside the held range: the arena's bytes");
        s.contents.parked.get_mut(&A).expect("parked")[0].rows.dropped.push((A, 0, 3));
        assert_eq!(s.parked_tail(A, &ask), Some(Err("dropped")), "a cell past the head whose proof was taken");
        assert!(!s.read_reshape_served(A, &ask));
        done(s);
    }

    /// pm11wi first q48#92 (L1867, L1912): the parked array's tail was marked stale (`parked_tail_cpu_writable`), the first fact in the gate's order, and
    /// the later facts were never reached. The note asks the gate once more with that one proof given (`parked_tail_after`): the positive case is a tail
    /// nothing else holds, which passes every other fact (the restore the unmarked image gets, nothing admitted: the gate itself still refuses). The
    /// negatives are the surfaces and homes that decide it afterwards, each still refused: a surface compressed (no texel to compose) and written in an
    /// earlier frame over layer 3's last bytes (`overlap`), and an arena write there (`home`). The CPU proof is not relaxed by any of it.
    #[test]
    fn a_stale_parked_tail_names_what_remains_once_the_cpu_proof_holds() {
        let (mut s, ask, ss) = fixture(TransferCaps::of_device(true));
        s.contents.parked.get_mut(&A).expect("parked")[0].e.stale = true;
        assert_eq!(s.parked_tail(A, &ask), Some(Err("parked")), "the gate keeps the CPU proof");
        assert!(!s.read_reshape_served(A, &ask), "nothing is admitted on the note's question");
        let want = HeldTail { index: 0, owed: [(0, 0)].into(), split: [(0, 1)].into(), carried: None };
        assert_eq!(s.parked_tail_after(A, &ask, true), Some(Ok(want)), "every other fact passes");
        assert_eq!(s.parked_tail_after(A, &ask, false), Some(Err("parked")));
        assert!(s.tail_holders(A, &ask).is_empty() && s.tail_foreign_homes(A, &ask).is_empty());

        // Another unproven fact of the image is not the CPU proof: the note's question does not skip it.
        s.contents.parked.get_mut(&A).expect("parked")[0].e.incomplete = true;
        assert_eq!(s.parked_tail_after(A, &ask, true), Some(Err("parked")));
        s.contents.parked.get_mut(&A).expect("parked")[0].e.incomplete = false;

        let at = A + 3 * ss;
        let mut foreign = entry(at, layout(64, 1), 1, 1, Made::Texture);
        foreign.dcc = true;
        let (_, len) = foreign.range.expect("range");
        s.surf_insert(at, foreign);
        assert_eq!(s.parked_tail_after(A, &ask, true), Some(Ok(HeldTail { index: 0, owed: [(0, 0)].into(), split: [(0, 1)].into(), carried: None })), "a surface nothing wrote");
        s.contents.session_written.insert(at);
        assert_eq!(s.parked_tail_after(A, &ask, true), Some(Err("overlap")));
        assert_eq!(s.tail_holders(A, &ask), vec![TailHolder { base: at, range: (at, at + len), parked: false, wrote: false, session: true, compressed: true }]);
        assert_eq!(s.parked_tail(A, &ask), Some(Err("parked")));

        let held = s.surf_remove(&at).expect("foreign");
        s.contents.session_written.clear();
        assert!(s.tail_holders(A, &ask).is_empty());
        s.contents.ledger.homes.put(at, at + 0x100, Home::Arena, 1);
        assert_eq!(s.parked_tail_after(A, &ask, true), Some(Err("home")));
        assert_eq!(s.tail_foreign_homes(A, &ask), vec![(at, at + 0x100, Home::Arena)]);
        // A piece the base's own cell holds is no foreign home: the gate passes again and the note lists nothing.
        s.contents.ledger.homes.put(at, at + 0x100, Home::Cell { base: A, level: 0, layer: 3 }, 2);
        assert_eq!(s.parked_tail_after(A, &ask, true).map(|r| r.is_ok()), Some(true));
        assert!(s.tail_foreign_homes(A, &ask).is_empty());
        drop(held);
        done(s);
    }
}
