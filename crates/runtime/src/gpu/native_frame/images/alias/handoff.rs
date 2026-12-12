//! A write of one surface over bytes another held image covers: the PC way (R18, owner G397).
//!
//! Vulkan, "Memory Aliasing": a write through one alias leaves the contents of another alias undefined where the two share bytes. The PS5's
//! result is that the memory holds exactly the bytes the writer wrote, so where the writer's bytes can be given, a native engine copies
//! them explicitly and does not leave the other image unproven: the writer's image is written back to the arena (`sync_to_arena_of`:
//! `vkCmdCopyImageToBuffer` and the tile kernel, the exact inverse of the detile) and the other image's cells are refilled from the arena by
//! the detile kernel and `vkCmdCopyBufferToImage` (`refill_run`), before the first command that reads, loads or writes them. Nothing is
//! copied while no command asks: the cells are only owed (`Record::alias`, `alias_owe`).
//!
//! Which handoffs this gives (everything else keeps today's mark, `take_from_partner`, the same name and order):
//! - the writer is the surface's own image (not a stencil plane), its write ran and its extent names the cells it wrote: whole (a clear,
//!   a whole cover: `Must::Whole`), so the bytes of those cells are the writer image's and no others; or in part (a rectangle, a store
//!   of unproven extent, a write that names no level: `Must::Rect`, `Must::Nothing`, ALIAS-11), when each cell held the memory's newest
//!   bytes before the write (`writer_cells_hold_memory`, `alias/partial.rs`), so the whole cell of the writer's image is the memory's after it;
//! - the writer's layers can be written back (`writer_gives_bytes`: the static checks of `layer_verdict_with`);
//! - the partner is held with a layout, a range and a layer stride (else `alias_partner_layout_refused`, ALIAS-10: no PC operation places guest
//!   bytes into a non-linear image without that image's own layout, so today's mark stays); a DCC or HTILE partner (ALIAS-12) is
//!   owed only where every owed cell is owed by an alias debt alone (`alias_plain_cells`): the bytes are the writer's plain image and the
//!   engine's own plain image, never compressed words, and the cells are counted `alias_compressed_partner_as_plain`; a sparse partner's non-resident layers keep the device's
//!   value and are left out (ALIAS-12), its resident cells are owed;
//! - a multisampled colour side (writer or partner, ALIAS-12M) is moved by the engine's multisample kernels: the sample count of either side only
//!   decides which kernel moves the bytes (the writer is written back by `msaa_image_load` and the tile kernel, the partner is refilled by
//!   the plane detile and `msaa_image_store`, `refill_msaa.rs`), where the device offers them (`Entry::msaa_storage`, `TransferCaps::msaa_kernels`);
//!   without them, and for a multisampled depth image (a depth format is no storage format: `depth_restore`'s per-sample attachment route is
//!   its native answer, a separate piece), today's mark;
//! - a repacked 10_10_10_2 side (ALIAS-12R) is moved by the same kernels with their rotate bit (`DETILE_NATIVE_ROTATE`, the device twin of
//!   `repack_texel`), in both directions;
//! - the partner's cells can be refilled (`partner_takes_bytes`: the checks of `refill_plan_with` that depend on the image alone, with the
//!   device's own report for depth ranges, `TransferCaps`) and the transfer between the two shapes is not refused (`handoff_transfer`: what
//!   is left of `transfer_between`'s refusals once the sample counts and the repack are the kernels' business, ALIAS-12T: a 32-bit depth
//!   partner on a device without `VK_EXT_depth_range_unrestricted`, `image_refill_depth_range`, and a depth packing no buffer copy defines,
//!   `image_refill_depth_packing`; both are the device's named fallback);
//! - every cell the write meets lies on the partner's plane bytes (a write that also meets a depth image's HTILE keeps today's mark: those bytes
//!   are not texels); a write that meets the stencil plane of a multisampled depth-stencil partner owes it whole layers (fixm6alias5m,
//!   `stencil.rs`: the stencil aspect through an `R8_UINT` scratch and the aspect copy, `msaaroute::stencil_route_of`), and a layer the write covers only
//!   in part keeps today's mark: the engine records no write of the stencil aspect (`WriteLedger` has no planes), so the rest of that layer's bytes in the
//!   image are not proven to be the memory's.
//! A writer that did not run (refused or skipped), a stencil plane, an unknown extent, and a partner without a layout are `alias_write_extent`
//! as before: the cells are unproven and the cascade names the refused writer.
//!
//! Cost. Per distinct recorded write of a surface that has partners: a few comparisons per partner (`transfer_between`, the static checks),
//! the `cells_meeting` call the old mark made too, and one insert into the partner's record. Nothing per draw. At the first use of an owed
//! cell: the writer's layers under it are written back (about 2 times their bytes on the GPU), the partner's own layer less the writer's
//! spans too, and the cells are refilled (about 3 times their bytes); see `guestsync.rs` and `refill.rs`.

use crate::gpu::native_frame::images::*;
use rdna::seal::{Evaluation, Off};
use super::{Spans, in_device_runs};
use super::super::guestsync::{geometry, guest_plane};
use super::super::ledger::{Family, family_of};
use super::super::upload::{Transfer, TransferCaps, transfer_between};
use super::super::refill::{take_color_format, take_depth_format, take_depth_plane, take_layout, take_reach, take_stride};

/// Whether the engine can give the guest bytes of the image of `e` (`guestsync::layer_verdict_with` and `sync_to_arena_of`, the checks
/// that depend on the image alone; the dynamic ones, unproven contents and two homes, refuse by their own names where the layer is
/// written back).
pub(in crate::gpu::native_frame::images) fn writer_gives_bytes(e: &Entry, caps: TransferCaps) -> bool {
    let Some((_, slice, _)) = geometry(e) else { return false };
    let Some((aspect, plane_bytes)) = guest_plane(e) else { return false };
    let Ok(layout) = &e.layout else { return false };
    slice > 0
        // A repacked layout's elements are 4 bytes (`vkformat::is_repacked`): the kernels' rotate bit is for a 32-bit element.
        && (!layout.repack || layout.elem_log2 == 2)
        && u64::from(plane_bytes) == 1u64 << layout.elem_log2
        && !(layout.thick.is_some() && layout.mips.iter().any(|m| m.tail.is_some()))
        && msaaroute::refusal(e, caps, msaaroute::Move::ToGuest).is_none()
        && (aspect != vk::ImageAspectFlags::DEPTH || e.checked_plane(DsPlane::Depth, e.image, (0, e.levels), (0, e.layers)).is_ok())
}

/// Whether the cells `cells` of the image of `p` can be refilled from the arena's bytes (`refill_plan_with`'s checks of the image alone:
/// (a compressed partner is `alias_plain_cells`' to decide), a layout, a range and a layer stride, a depth format the device's report allows, a colour format of the layout's
/// texel, a depth plane proven, each cell's reach), for a device that offers `caps`.
pub(in crate::gpu::native_frame::images) fn partner_takes_bytes(p: &Entry, cells: &BTreeSet<(u32, u32)>, caps: TransferCaps) -> bool {
    let off = || Evaluation::<Off>::off();
    // A sparse partner's non-resident layers are not in `cells` (`alias_handoff` leaves them out, they keep the device's value): only resident cells are asked.
    // A multisampled partner is refilled by the route the device offers it (`msaaroute`: the fused kernels, the attachment pass, a depth plane through a
    // scratch and a copy); one the report gives no route, or a D32 plane without `VK_EXT_depth_range_unrestricted`, keeps today's mark.
    if msaaroute::refusal(p, caps, msaaroute::Move::ToImage).is_some() {
        return false;
    }
    if cells.iter().any(|c| in_device_runs(&p.device_value, c.1)) {
        return false;
    }
    let Some((layout, lo, slice)) = take_layout(&mut off(), p) else { return false };
    if layout.repack && layout.elem_log2 != 2 {
        return false;
    }
    let want: Vec<(u32, u32)> = cells.iter().map(|&(l, y)| (l, y)).collect();
    if !take_stride(&mut off(), slice, layout, p.volume, &want) {
        return false;
    }
    if take_depth_format(&mut off(), p.format, layout.elem_log2, caps).is_some() || !take_color_format(&mut off(), p.format, layout.elem_log2) {
        return false;
    }
    if p.aspect.contains(vk::ImageAspectFlags::DEPTH)
        && take_depth_plane(&mut off(), p, (0, p.levels.saturating_sub(1)), (0, p.layers)).is_err()
    {
        return false;
    }
    cells.iter().all(|&(level, layer)| take_reach(&mut off(), p, level, layer, lo + u64::from(layer) * slice, slice).is_some())
}

/// The transfer between the two shapes of a handoff, once the sample counts and the repack are the kernels' business (`writer_gives_bytes` and
/// `partner_takes_bytes` checked that each side's kernels exist): `transfer_between` of the two families as one-sample, not repacked images. What
/// it refuses is then only what no kernel changes: `image_refill_depth_range` (a 32-bit depth partner on a device without
/// `VK_EXT_depth_range_unrestricted`: Vulkan, "Copying Data Between Buffers and Images", the copied values outside [0,1] "will be written as
/// poison", and the engine does not read GPU memory to prove them) and `image_refill_depth_packing`. Pure; a few comparisons.
pub(in crate::gpu::native_frame::images) fn handoff_transfer(w: &Entry, p: &Entry, caps: TransferCaps) -> Transfer {
    let one = |e: &Entry| Family { samples: 1, repack: false, ..family_of(e) };
    transfer_between(&one(w), &one(p), caps)
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The recorded write of the surface at `canon` reached exactly `spans` (cell by cell, each cell written whole): decides whether the partner
    /// at `b` is owed those bytes from the writer's image instead of being unproven by them, and if so records the debt. True: the partner's
    /// cells are owed (served by `refill_run` after the writer's bytes were written back) and the old mark must not be made. False: the caller
    /// makes today's mark. See the module text. Cost: see the module text.
    pub(in crate::gpu::native_frame::images) fn alias_handoff(&mut self, canon: u64, b: u64, spans: &[(u64, u64)]) -> bool {
        let caps = self.transfer_caps();
        let (Some(w), Some(p)) = (self.active.surfaces.get(&canon), self.active.surfaces.get(&b)) else { return false };
        if !writer_gives_bytes(w, caps) {
            return false;
        }
        // ALIAS-10: a partner whose layout, range or layer stride is not known cannot be given bytes (no PC operation places guest bytes into a
        // non-linear image without its layout: Vulkan makes an image's memory layout implementation-defined, and the engine's detile model is the
        // only map). Today's mark stays, the same name and order; the line names it.
        let (Some((lo, len)), Some(_), Ok(_)) = (p.range, p.slice, &p.layout) else {
            self.refills.refill.alias_layout_refused += 1;
            return false;
        };
        // The bytes of the write over the partner's stencil plane (a multisampled depth-stencil image: whole layers, `stencil::stencil_split`) are owed to its
        // stencil aspect; the rest of the write is what the depth plane's rules below decide. A stencil plane the engine cannot serve is today's mark, as before.
        let Ok(stencil) = super::stencil::stencil_split(p, spans, caps) else { return false };
        let spans = stencil.as_ref().map_or(spans, |part| part.rest.as_slice());
        // The bytes of the write that lie on the partner's plane, and the cells of the partner they meet: the same cells the old mark
        // would make, none of them reached through an HTILE or stencil plane range.
        let on_plane: Spans = spans.iter().filter_map(|&(a, e)| {
            let (a, e) = (a.max(lo), e.min(lo.saturating_add(len)));
            (a < e).then_some((a, e))
        }).collect();
        let (Some(mut all), Some(mut cells)) = (p.cells_meeting(spans), p.cells_meeting(&on_plane)) else {
            self.refills.refill.alias_layout_refused += 1;
            return false;
        };
        // ALIAS-12, device-value partner (a sparse image's non-resident layers): a write through another alias cannot change what a
        // non-resident layer reads (Vulkan, `residencyNonResidentStrict`: "as if the resource was populated with 0", the write is discarded), so those
        // cells are neither owed nor marked (`take_from_partner`'s rule); the resident cells get the handoff, over the bytes of those cells only.
        let on_plane = if p.device_value.is_empty() {
            on_plane
        } else {
            all.retain(|c| !in_device_runs(&p.device_value, c.1));
            cells.retain(|c| !in_device_runs(&p.device_value, c.1));
            let mut spans: Spans = cells.iter().filter_map(|&(l, y)| p.cell_span(l, y)).flat_map(|(ca, cz)| {
                on_plane.iter().filter_map(move |&(a, z)| {
                    let (a, z) = (a.max(ca), z.min(cz));
                    (a < z).then_some((a, z))
                })
            }).collect();
            spans.sort_unstable();
            let mut merged: Spans = Vec::with_capacity(spans.len());
            for (a, z) in spans {
                match merged.last_mut() {
                    Some(last) if last.1 >= a => last.1 = last.1.max(z),
                    _ => merged.push((a, z)),
                }
            }
            merged
        };
        // A write that meets only the stencil plane owes no depth cell (and meets nothing else of the partner: no HTILE, no depth cell).
        let depth_owed = !cells.is_empty();
        if depth_owed {
            if cells != all || !partner_takes_bytes(p, &cells, caps) || matches!(handoff_transfer(w, p, caps), Transfer::Refuse(_)) {
                return false;
            }
        } else if stencil.is_none() || !all.is_empty() {
            return false;
        }
        if depth_owed {
            // ALIAS-12, a compressed partner: every cell it would hold owed must be owed by an alias debt alone (a cell a buffer, CP, DMA or fill
            // write also owes may hold compressed words: it keeps today's mark and the refill's own refusal by name).
            let compressed = p.compressed();
            if compressed && !self.alias_plain_cells(b, &cells) {
                return false;
            }
            let owed = cells.len() as u64;
            self.alias_owe(canon, b, &on_plane, cells);
            if compressed {
                self.refills.refill.alias_compressed_plain += owed;
            }
        }
        if let Some(part) = stencil {
            self.alias_owe_stencil(canon, b, &part);
        }
        true
    }
}
