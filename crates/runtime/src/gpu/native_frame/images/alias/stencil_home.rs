//! Where the newest bytes of a depth image's stencil plane are (fixdwb1): the proof a buffer reader of the plane's memory needs.
//!
//! The PS5's depth block writes the stencil plane's bytes to memory in its tiled layout, and any reader of that memory (an indirect argument, a V#, a
//! pointer, a texel buffer, a vertex fetch, another surface made over it) sees them. A native engine holds the stencil as the stencil ASPECT of one
//! `VkImage` and copies it out explicitly: Vulkan, "Copying Data Between Buffers and Images" (Depth/Stencil Aspect Copies): the stencil aspect has its own copy,
//! `VK_IMAGE_ASPECT_STENCIL_BIT`, read and written as `S8_UINT`, tightly packed (`vkCmdCopyImageToBuffer`, then the tile kernel with the plane's layout, as the
//! depth plane's `sync_to_arena_of`); a multisampled image takes no buffer copy (VUID-vkCmdCopyImageToBuffer-srcImage-00188), so each sample is exported by the
//! engine's own pass (`plane_msaa::record_pass`, Dir::Export, the stencil byte exact through `R8_UINT`) and the fused guest kernels scatter it
//! (`msaamove::msaa_load_stencil_layers`). Vulkan, "Memory Aliasing": a write through one alias leaves another alias undefined where they share bytes, so
//! the bytes are never expected to cross: the newest home of every byte is one of the two (the aspect, or the arena), told apart by the one write clock.
//!
//! The newest-bytes proof. The ledger records no write of a plane (`WriteLedger` has no planes), so the plane has a mark of its own per layer
//! (`StencilMarks`): `Equal(s)` the aspect holds the arena's bytes as of stamp `s` (nothing wrote it since but copies of the arena's bytes); `Newer { from, at }` the
//! DB wrote the aspect at stamp `at`, and the aspect held the arena's bytes at stamp `from` before it; `Lost` the aspect is not proven to hold the memory (a write
//! of another surface that is not owed to it, a write the engine skipped, a hole). Marks are only ever moved at a place that proves them, and a mark that cannot
//! be proven is `Lost`, the refusal the plane always had (`image_guest_depth_unserved`: the same name at the same place).
//!
//! The read verdict of a layer (`stencil_layer_state`) is the stencil twin of the depth layer's (`guestsync::layer_verdict_with`), in the same order:
//! - `Lost`: the refusal named by the mark, unless every byte of the layer is a recorded colour cell of another held surface since
//!   (`stencil_lost_elsewhere`): the aspect is then no home of any byte, and that cell is judged by its own verdict (or names its own refused writer).
//! - a refused or skipped writer of the layer, a created hole, a carry from an incomplete frame (`unproven_of_why`): their own names.
//! - `Equal`: the arena's bytes are the memory's (no image wrote the layer since the aspect equalled them): the arena.
//! - `Newer { from, at }`: the arena's newer pieces after `at` (`gpu_written_newer_pieces`) are buffer writes that came after the DB's: they win where they lie. The
//!   pieces newer than `from` must be the same pieces: a buffer write between `from` and `at` over bytes nothing wrote since lies under the DB's partial write of
//!   the layer, and neither home holds the byte (the aspect holds the old byte beside the DB's, the arena the newer buffer one): `image_guest_depth_unserved`.
//!   Unordered writes (unknown extent): `image_two_homes`. Written over the whole layer: the arena. Else the aspect holds the layer's newest bytes outside the pieces
//!   (less the bytes another surface's write is owed to the plane, `alias_spans_into`) and writes those back.
//!
//! No double home and no stale read. Every DB write moves exactly one layer's mark to `Newer` (or keeps `Lost`); a write-back writes only the parts the aspect owns
//! and is itself the newest arena write (`buffer_use` Write stamps its exact windows), and a whole-layer write-back makes the mark `Equal` at a stamp after it, so a second reader
//! of the layer sees the arena and nothing is written twice; a buffer write after the DB's is newer by the one clock and wins; a DB write over an aspect that is
//! behind the arena (a buffer write between `from` and `at`) is refused at the next read, never written back. A partial write-back keeps the mark `Newer`: its
//! arena write is newer than `at` over the whole layer, so the verdict is the arena's and a later DB write sees the write-back between `from` and itself and is
//! refused. A whole-layer stencil clear is every byte of the layer (`from = at`).
//!
//! Marks live with the surface across frames (the image's handle is part of the mark). The carried homes table preserves arena overrides when the replay
//! drops its write stamps. An attachment that cannot carry its ownership becomes `Lost`.
//! An image made from the save's GPU texels of the plane (`saved_gpu`, or a GPU-image hole the sync has not given back) starts `Newer { 0, 0 }`;
//! one with a stencil hole starts `Lost`; any other starts `Equal(0)`: the aspect was made from the arena's bytes.
//!
//! Cost. Per DB write with the stencil aspect: one map lookup and insert per layer written. Per buffer reader that meets a stencil plane: per layer one mark lookup
//! and, for `Newer`, two walks of the arena's stamped writes inside the layer (the depth layer verdict's cost); a reader that meets no plane pays one binary search
//! of the plane index it already makes. Per frame: one pass over the marks. GPU, only when a reader asks and the aspect is the newest home: one sample, per layer the
//! plane's bytes through `vkCmdCopyImageToBuffer` and the tile kernel (2 MB a layer at 1080p, about 4 MB moved); N samples, per layer one export draw (sample rate; else N
//! sample-masked draws) into an `R8_UINT` scratch and one fused load dispatch per part (1080p, 4 samples: about 16 MB moved), one scratch image per call retired with the
//! frame. The write-backs of one sync are one recording, the one-sample whole layers in one staging buffer.

use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::images::depth_layout::PlaneLayout;
use ash::vk::Handle as _;
use super::super::guestsync::owned_parts;
use super::super::ledger::homes::{Home, WriteHomes};
use super::super::msaaroute::Facts;
use super::super::plane_msaa::{self, PlaneMsaaOffer};
use super::super::upload::TransferCaps;
use super::stencil::stencil_geometry;

/// The census name of a stencil layer given the aspect's bytes over writes of the arena no stamp orders (`stencil_layer_state`, G487 carry, unit N2c):
/// `stand_in:stencil_unordered_owed` beside `read_before_write`.
pub const STENCIL_UNORDERED_OWED: &str = "stencil_unordered_owed";

/// What the stencil aspect of one layer holds against the memory (the module text).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum Mark {
    /// The aspect holds the arena's bytes as of stamp `.0`.
    Equal(u64),
    /// The aspect is ahead of the arena: the DB wrote it at `at`; it held the arena's bytes at `from`.
    Newer { from: u64, at: u64 },
    /// The aspect is not proven to hold the memory: the name a reader is refused by.
    Lost(&'static str),
}

/// The marks of the stencil layers of the depth images: (base, layer) to the image's handle and the mark. Moved only by this module's own functions.
#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct StencilMarks {
    map: HashMap<(u64, u32), (u64, Mark)>,
    /// The path and write stamp that first made a layer `Lost`: (base, layer) to (image, path, stamp). Diagnostic only; no verdict reads it.
    cause: HashMap<(u64, u32), (u64, &'static str, u64)>,
}

impl StencilMarks {
    fn get(&self, base: u64, layer: u32, image: u64) -> Option<Mark> {
        self.map.get(&(base, layer)).filter(|m| m.0 == image).map(|m| m.1)
    }

    /// Any mark that is not `Lost` ends the loss, so a later loss names its own path.
    fn set(&mut self, base: u64, layer: u32, image: u64, mark: Mark) {
        if !matches!(mark, Mark::Lost(_)) {
            self.cause.remove(&(base, layer));
        }
        self.map.insert((base, layer), (image, mark));
    }

    /// `Lost` by `path` at `stamp`; a layer already lost keeps the path that first lost it.
    fn lose(&mut self, base: u64, layer: u32, image: u64, why: &'static str, path: &'static str, stamp: u64) {
        let first = self.cause.get(&(base, layer)).copied().filter(|c| c.0 == image && matches!(self.get(base, layer, image), Some(Mark::Lost(_))));
        self.set(base, layer, image, Mark::Lost(why));
        self.cause.insert((base, layer), first.unwrap_or((image, path, stamp)));
    }

    /// The path and stamp that lost this image's layer (None: not lost, lost before the cause was kept, or another image's).
    pub(in crate::gpu::native_frame::images) fn loss_cause(&self, base: u64, layer: u32, image: u64) -> Option<(&'static str, u64)> {
        self.cause.get(&(base, layer)).filter(|c| c.0 == image && self.lost(base, layer, image)).map(|c| (c.1, c.2))
    }

    pub(in crate::gpu::native_frame::images) fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// An explicit loss of this image's layer. No implicit mark for a missing or different image.
    pub(in crate::gpu::native_frame::images) fn lost(&self, base: u64, layer: u32, image: u64) -> bool {
        matches!(self.get(base, layer, image), Some(Mark::Lost(_)))
    }

    /// The mark of a layer as the entry's own marks give it (a test and census view): None when absent or of another image.
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn peek(&self, base: u64, layer: u32, image: u64) -> Option<Mark> {
        self.get(base, layer, image)
    }
}

/// The answer for one layer of a stencil plane: where its newest bytes are, and whether the aspect's can be given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum StencilLayer {
    /// The arena holds them.
    Arena,
    /// The aspect holds them: the whole layer (None) or the guest byte windows `[a, z)` of it the aspect owns.
    Image(Option<Vec<(u64, u64)>>),
    /// Neither can be proven, or the aspect's cannot be given: the reader is refused by this name.
    Refuse(&'static str),
    /// The aspect holds none of the layer's newest bytes: each is a recorded cell of another held surface, which the reader's sync gives
    /// or refuses by that surface's own layer verdict (`guest_sync_layers`, `guest_cut_of`). Nothing to export from the aspect.
    Elsewhere,
}

/// The layers of one depth image's stencil plane a reader's sync writes back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct StencilSync {
    pub base: u64,
    /// Each layer and its windows (None: the whole layer).
    pub layers: Vec<(u32, Option<Vec<(u64, u64)>>)>,
}

/// The refusal of writing back the stencil aspect of the multisampled image `e` for a device that offers `caps` and `offer`, or None when a route serves it
/// (every byte of every sample, exact through an `R8_UINT` scratch): the plane has a multisample guest layout (not with HTILE: its bytes are not texels), the
/// pass is offered for the stencil plane (`plane_msaa::route`: the push descriptor, the attachment formats), and the device lists the scratch's sample count
/// (`R8_UINT` as a colour attachment and sampled image). Pure: nothing is keyed to a card.
pub(in crate::gpu::native_frame::images) fn stencil_export_refusal(e: &Entry, caps: TransferCaps, offer: PlaneMsaaOffer) -> Option<&'static str> {
    let plane = e.depth_layout.and_then(|d| d.stencil)?;
    if e.samples <= 1 {
        return None;
    }
    if plane.msaa_layout().is_none() {
        return Some(name::IMAGE_GUEST_DEPTH_UNSERVED);
    }
    if let Err(why) = plane_msaa::route(offer, plane_msaa::Dir::Export, DsPlane::Stencil, e.format, vk::Format::R8_UINT, e.samples) {
        return Some(why);
    }
    if !Facts::of(e.samples, e.format, false, false, caps).stencil_attach {
        return Some(name::IMAGE_MSAA_DEPTH);
    }
    None
}

/// Whether `spans` (sorted by start, may touch or overlap) cover every byte of `[lo, hi)`.
fn covered(spans: &[(u64, u64)], lo: u64, hi: u64) -> bool {
    let mut at = lo;
    let mut sorted: Vec<(u64, u64)> = spans.to_vec();
    sorted.sort_unstable();
    for (a, z) in sorted {
        if a <= at && z > at {
            at = z;
        }
    }
    at >= hi
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The mark a layer with none starts from, as far as the entry says (no arena asked): `Lost` for a stencil hole, else `Equal(0)`.
    fn stencil_base_mark(e: &Entry) -> Mark {
        if e.stencil_hole || e.pending.iter().any(|n| n == name::TARGET_STENCIL) {
            Mark::Lost(name::IMAGE_GUEST_DEPTH_UNSERVED)
        } else {
            Mark::Equal(0)
        }
    }

    /// The geometry and device offer for writing the stencil aspect as guest bytes.
    /// The layer decision separately requires expanded HTILE for an export from a tiled aspect.
    pub(in crate::gpu::native_frame::images) fn stencil_serve_refusal(&self, e: &Entry) -> Option<&'static str> {
        if e.samples <= 1 {
            return stencil_geometry(e, true).is_none().then_some(name::IMAGE_GUEST_DEPTH_UNSERVED);
        }
        let caps = self.refills.transfer_caps.unwrap_or_else(|| TransferCaps { msaa_route: super::super::msaaroute::device_caps(), ..TransferCaps::default() });
        let offer = self.refills.plane_msaa.unwrap_or_else(PlaneMsaaOffer::of_device);
        stencil_export_refusal(e, caps, offer)
    }

    fn stencil_contents_refusal(&self, base: u64, e: &Entry, plane: PlaneLayout, y: u32) -> Option<&'static str> {
        self.contents.ledger.unproven_of_why(base, plane.range().base, 0, e.levels.saturating_sub(1), (y, 1), e.holes_for_plane(DsPlane::Stencil, (y, 1)), e.incomplete).map(|(why, _, _)| why)
    }

    /// A lost layer `lr` of the depth image at `base` whose every byte's newest home is a colour cell of another held surface: that
    /// surface's write reached the bytes after the aspect lost them (`stencil_foreign_write` loses the layer at that write; a later DB write
    /// puts the aspect's own or an unknown piece), so the aspect holds none of them. Some(Ok): every cell is recorded and not refused, and
    /// the reader's sync judges it by its own verdict. Some(Err): a cell whose writer was refused or whose proof another alias took, by its
    /// own contents' name. None: any other piece (the arena, unknown, the aspect, a surface not held, a cell nothing names): the loss stands.
    /// Cost: one walk of the homes table inside the layer, three set lookups a piece.
    fn stencil_lost_elsewhere(&self, base: u64, lr: GuestRange) -> Option<Result<(), &'static str>> {
        let ledger = &self.contents.ledger;
        let end = lr.base.saturating_add(lr.len);
        let mut at = lr.base;
        let mut named: Option<&'static str> = None;
        for (a, z, home, _) in ledger.homes.pieces(lr.base, end) {
            let Home::Cell { base: b, level, layer } = home else { return None };
            if a != at || b == base || self.active.surfaces.get(&b).is_none() {
                return None;
            }
            let k = (b, level, layer);
            let refused = ledger.refused.contains(&k);
            if ledger.recorded.contains(&k) && !refused {
                // A recorded cell may itself be waiting for another writer.
                // Only the ordered alias refill can resolve that dependency.
                if self.alias_record(b).is_some_and(|rec| rec.all || rec.cells.contains(&(level, layer))
                    || rec.alias.iter().any(|&(start, end, _)| start < z && a < end))
                {
                    return None;
                }
                // A write that ran reached these bytes after the loss: the cell is their home.
            } else if refused || ledger.dropped.contains(&k) {
                named = named.or_else(|| self.unproven_contents(b, level, level, (layer, 1)).map(|(why, _)| why));
                if named.is_none() {
                    return None;
                }
            } else {
                return None;
            }
            at = z;
        }
        (at >= end).then(|| named.map_or(Ok(()), Err))
    }

    pub(in crate::gpu::native_frame::images) fn stencil_owner_can_export(&self, base: u64, e: &Entry, y: u32) -> bool {
        let Some(plane) = e.depth_layout.and_then(|d| d.stencil) else { return false };
        matches!(self.aliases.stencil_marks.get(base, y, e.image.as_raw()), Some(Mark::Newer { .. }))
            && self.stencil_contents_refusal(base, e, plane, y).is_none()
    }

    /// Where the newest bytes of layer `y` of the stencil plane of the depth image at `base` are (the module text). Cost: one mark lookup, the ledger's
    /// per-layer proof and, for `Newer`, two walks of the arena's stamped writes inside the layer.
    pub(in crate::gpu::native_frame::images) fn stencil_layer_state(&self, arena: &dyn Arena, base: u64, e: &Entry, y: u32) -> StencilLayer {
        let refuse = |site: &'static str, why: &'static str| {
            if why == name::IMAGE_GUEST_DEPTH_UNSERVED {
                self.trace_depth_failure(site, false, || {
                    let plane = e.depth_layout.and_then(|d| d.stencil);
                    let range = plane.and_then(|p| p.layer_range(y));
                    let mark = self.aliases.stencil_marks.get(base, y, e.image.as_raw());
                    let evidence = if site == "stencil_lost" {
                        // `loss_cause`: the path and write stamp that made the mark `Lost` (None: lost before the cause was kept, e.g. the base mark of a hole).
                        // `aspect_home_while_lost`: the homes table still names the aspect over the layer, so the loss came without a write that moved the home.
                        let aspect_home = range.is_some_and(|r| {
                            let own = Home::Stencil { base, layer: y };
                            self.contents.ledger.homes.pieces(r.base, r.base.saturating_add(r.len)).iter().any(|&(_, _, h, _)| h == own)
                        });
                        format!("{} loss_cause={:?} aspect_home_while_lost={aspect_home}", self.trace_stencil_layer_homes(e, y, range),
                            self.aliases.stencil_marks.loss_cause(base, y, e.image.as_raw()))
                    } else {
                        String::new()
                    };
                    format!("owner={base:#x} layer={y} range={range:x?} stencil={:x?} format={:?} samples={} plain={:?} mark={mark:?} hole={} saved={}{evidence}",
                        e.stencil, e.format, e.samples, plane.map(|p| p.is_plain()), e.stencil_hole, e.saved_gpu)
                });
            }
            StencilLayer::Refuse(why)
        };
        let Some(plane) = e.depth_layout.and_then(|d| d.stencil) else { return refuse("stencil_layout", name::IMAGE_GUEST_DEPTH_UNSERVED) };
        let Some(lr) = plane.layer_range(y) else { return StencilLayer::Arena };
        let mark = match self.aliases.stencil_marks.get(base, y, e.image.as_raw()) {
            Some(mark) => mark,
            None => {
                let plane_base = plane.range().base;
                let saved = e.saved_gpu || arena.gpu_image_from(plane_base) == Some(plane_base);
                // A raw buffer reads an unwritten plane as stored, even if its attachment has a hole.
                // A saved aspect or an explicit ownership mark still needs the normal proof.
                if !saved && self.stencil_unwritten(base, e) {
                    return StencilLayer::Arena;
                }
                match Self::stencil_base_mark(e) {
                    Mark::Equal(_) if saved => Mark::Newer { from: 0, at: 0 },
                    mark => mark,
                }
            }
        };
        if let Mark::Lost(why) = mark {
            return match self.stencil_lost_elsewhere(base, lr) {
                Some(Ok(())) => StencilLayer::Elsewhere,
                Some(Err(named)) => StencilLayer::Refuse(named),
                None => refuse("stencil_lost", why),
            };
        }
        // A writer of the layer that was refused or skipped, a hole the image was made with, a carry from a frame that wrote it incompletely: the ledger's own names.
        if let Some(why) = self.stencil_contents_refusal(base, e, plane, y) {
            return refuse("stencil_contents", why);
        }
        let Mark::Newer { from, at } = mark else { return StencilLayer::Arena };
        let end = lr.base.saturating_add(lr.len);
        let homes = self.contents.ledger.homes.pieces(lr.base, end);
        let newer = |stamp| {
            if let Some(pieces) = arena.gpu_written_newer_pieces(lr, stamp) {
                return Some(pieces);
            }
            let pending = arena.gpu_pending_write_pieces(lr).or_else(|| (!arena.gpu_written(lr)).then(Vec::new))?;
            let recorded: Vec<_> = homes.iter().filter_map(|&(a, z, h, written)| (h == Home::Arena && written > stamp).then_some((a, z))).collect();
            pending.iter().all(|&(lo, hi)| covered(&recorded, lo, hi)).then_some(pending)
        };
        // Unit N2c, G487 carry: writes of the arena over the layer that no stamp and no recorded home orders (`newer` None: a buffer write of unknown extent,
        // or a pending one the homes table does not cover) are not a reason to refuse. The aspect's bytes are the newest wherever a recorded write
        // newer than the DB's does not lie (those are `after`, from the homes table alone); an unordered write is taken as older, the aspect written back over
        // it, counted `stand_in:stencil_unordered_owed`. Strict, run-all stand-ins and replays keep `image_two_homes`.
        let carry = self.carrying();
        let recorded_after = |stamp: u64| -> Vec<(u64, u64)> {
            homes.iter().filter_map(|&(a, z, h, written)| (h == Home::Arena && written > stamp).then_some((a, z))).collect()
        };
        let Some(mut after) = newer(at).or_else(|| carry.then(|| {
            self.owe_read(STENCIL_UNORDERED_OWED, lr.base);
            recorded_after(at)
        })) else { return StencilLayer::Refuse(name::IMAGE_TWO_HOMES) };
        if from != at {
            match newer(from) {
                Some(since) if since == after => {}
                Some(_) => return refuse("stencil_intervening_write", name::IMAGE_GUEST_DEPTH_UNSERVED),
                None if carry => {}
                None => return StencilLayer::Refuse(name::IMAGE_TWO_HOMES),
            }
        }
        let own = Home::Stencil { base, layer: y };
        for (a, z, home, stamp) in homes {
            if stamp > at && home != own {
                if let Home::Unknown(why) = home {
                    return refuse("stencil_newer_unknown", why);
                }
                after.push((a, z));
            }
        }
        after.sort_unstable();
        // The bytes another surface's write is owed to the plane are that surface's image's: it writes them back, the aspect's older copy never does.
        let theirs = self.alias_spans_into(base, lr, after);
        let mine = owned_parts(lr, &theirs);
        if !mine.is_empty() {
            if !plane.is_plain() && !self.stencil_expanded(base, y..y + 1) {
                return refuse("stencil_not_expanded", name::IMAGE_GUEST_DEPTH_UNSERVED);
            }
            if let Some(why) = self.stencil_serve_refusal(e) {
                return refuse("stencil_export", why);
            }
        }
        match mine.as_slice() {
            [] => StencilLayer::Arena,
            [(0, len)] if *len == lr.len => StencilLayer::Image(None),
            _ => StencilLayer::Image(Some(mine.into_iter().map(|(a, z)| (lr.base + a, lr.base + z)).collect())),
        }
    }

    /// How the ledger stands on a colour cell that homes lost stencil bytes: the row `stencil_lost_elsewhere` decides by, named for the probe.
    /// "recorded" a command that ran wrote it this frame (a producer); "refused" a writer of it was refused or skipped; "dropped" it was
    /// recorded and a later write unproved it; "unrecorded" nothing that ran wrote it this frame, so no current producer is proven.
    pub(in crate::gpu::native_frame::images) fn stencil_cell_standing(&self, key: (u64, u32, u32)) -> &'static str {
        let ledger = &self.contents.ledger;
        if ledger.refused.contains(&key) {
            "refused"
        } else if ledger.recorded.contains(&key) {
            "recorded"
        } else if ledger.dropped.contains(&key) {
            "dropped"
        } else {
            "unrecorded"
        }
    }

    // Report each guest range independently. A home is an ownership claim and
    // the current cell and store are candidates, even when their spans agree.
    #[cold]
    pub(in crate::gpu::native_frame::images) fn trace_stencil_layer_homes(&self, e: &Entry, layer: u32, stencil: Option<GuestRange>) -> String {
        let ledger = &self.contents.ledger;
        let depth = e.depth_layout.and_then(|d| d.depth).and_then(|p| p.layer_range(layer));
        let htile = e.depth_layout.and_then(|d| d.written_dependencies((layer, 1), vk::ImageAspectFlags::DEPTH)[1]);
        let sample = |range: GuestRange| ledger.homes.trace_sample(range.base, range.base.saturating_add(range.len));
        let stencil_sample = stencil.map(sample);
        let depth_sample = depth.map(sample);
        let htile_sample = htile.map(sample);
        let candidates: Vec<_> = stencil_sample.iter().flat_map(|(pieces, _)| pieces).filter_map(|&(_, _, home, _)| {
            let Home::Cell { base, level, layer } = home else { return None };
            let key = (base, level, layer);
            let held = self.active.surfaces.get(&base);
            Some((key, held.map(|e| e.image.as_raw()), held.and_then(|e| e.cell_span(level, layer)),
                ledger.latest_layer.get(&(base, layer)), ledger.recorded.contains(&key), ledger.cover_full(&key),
                ledger.last_color_store(key).and_then(|store| store.at()),
                self.stencil_cell_standing(key), self.unproven_contents(base, level, level, (layer, 1)).map(|(why, _)| why)))
        }).collect();
        format!(" stencil_homes={stencil_sample:x?} depth_range={depth:x?} depth_homes={depth_sample:x?} htile_range={htile:x?} htile_homes={htile_sample:x?} cell_candidates_key_handle_span_latest_recorded_full_store_standing_unproven={candidates:x?}")
    }

    /// The refusal of a buffer reader of `r` by the stencil plane of the depth image at `owner`, with the first byte of the layer it is named at: the first layer
    /// of the plane that meets `r` and cannot be given (the module text). None: every layer is the arena's or the aspect's and can be written back.
    pub(in crate::gpu::native_frame::images) fn stencil_aux_refusal(&self, arena: &dyn Arena, owner: u64, r: GuestRange) -> Option<(u64, &'static str)> {
        let e = self.active.surfaces.get(&owner)?;
        let Some(plane) = e.depth_layout.and_then(|d| d.stencil) else {
            return e.stencil.map(|(b, len)| {
                self.trace_depth_failure("aux_layout", false, || format!("owner={owner:#x} request={r:x?} plane={b:#x}+{len:#x}"));
                (b.max(r.base), name::IMAGE_GUEST_DEPTH_UNSERVED)
            });
        };
        let (first, end) = plane.layers_meeting(r)?;
        (first..end).find_map(|y| match self.stencil_layer_state(arena, owner, e, y) {
            StencilLayer::Refuse(why) => {
                let layer = plane.layer_range(y);
                if why == name::IMAGE_TWO_HOMES && let Some(p) = layer {
                    self.trace_home_conflict("stencil_buffer", None, (r.base, r.base.saturating_add(r.len)), owner,
                        (p.base, p.base.saturating_add(p.len)), Some(y), None);
                }
                Some((layer.map_or(r.base, |l| l.base.max(r.base)), why))
            }
            _ => None,
        })
    }

    /// The layers of the stencil planes meeting `r` that the aspect holds the newest bytes of (the reader's sync writes them back), by depth image. Nothing when no
    /// plane meets `r` (one lookup of the plane index). A layer that cannot be given is not here: `stencil_aux_refusal` named it before.
    pub(in crate::gpu::native_frame::images) fn stencil_sync_plan(&self, arena: &dyn Arena, r: GuestRange) -> Vec<StencilSync> {
        let mut plan = Vec::new();
        for owner in self.stencil_planes_meeting(r, true) {
            let Some(e) = self.active.surfaces.get(&owner) else { continue };
            let Some(plane) = e.depth_layout.and_then(|d| d.stencil) else { continue };
            let Some((first, end)) = plane.layers_meeting(r) else { continue };
            let layers: Vec<_> = (first..end).filter_map(|y| match self.stencil_layer_state(arena, owner, e, y) {
                StencilLayer::Image(windows) => Some((y, windows)),
                _ => None,
            }).collect();
            if !layers.is_empty() {
                plan.push(StencilSync { base: owner, layers });
            }
        }
        plan
    }

    /// Plans the same stencil export for a texture alias or an owed stencil refill as for a buffer read.
    pub(in crate::gpu::native_frame::images) fn stencil_sync_layers(&self, arena: &dyn Arena, base: u64, layers: impl IntoIterator<Item = u32>) -> Result<StencilSync, &'static str> {
        let e = self.active.surfaces.get(&base).ok_or(name::IMAGE_GUEST_DEPTH_UNSERVED)?;
        let mut plan = StencilSync { base, layers: Vec::new() };
        for y in layers {
            match self.stencil_layer_state(arena, base, e, y) {
                StencilLayer::Arena | StencilLayer::Elsewhere => {}
                StencilLayer::Image(windows) => plan.layers.push((y, windows)),
                StencilLayer::Refuse(why) => return Err(why),
            }
        }
        Ok(plan)
    }

    /// Whether layer `y` of the multisampled partner `p` at `b` can be served in three steps when a write covers it in part (ALIAS-09-part for several samples): the
    /// aspect's own bytes beside the part are the memory's newest (the mark is not `Lost`, the layer's contents are proven) and no other writer's debt lies on the
    /// layer. Cost: one mark lookup and one pass over the record's spans.
    pub(in crate::gpu::native_frame::images) fn stencil_part_ok(&self, b: u64, p: &Entry, y: u32) -> bool {
        let Some(r) = p.depth_layout.and_then(|d| d.stencil).and_then(|s| s.layer_range(y)) else { return false };
        if matches!(self.aliases.stencil_marks.get(b, y, p.image.as_raw()).unwrap_or_else(|| Self::stencil_base_mark(p)), Mark::Lost(_)) {
            return false;
        }
        let debt = self.alias_record(b).is_some_and(|rec| rec.alias.iter().any(|&(a, z, _)| a < r.base + r.len && r.base < z));
        !debt && self.unproven_contents(b, 0, 0, (y, 1)).is_none()
    }

    /// A layer wholly owed by other writers needs no source bytes from its own aspect. Partial
    /// refills use the shared newest-byte verdict before the ordinary sync pays those debts.
    pub(in crate::gpu::native_frame::images) fn stencil_refill_sync_plan(&self, arena: &dyn Arena, base: u64, layers: impl IntoIterator<Item = u32>) -> Result<StencilSync, &'static str> {
        let plane = self.active.surfaces.get(&base).and_then(|e| e.depth_layout).and_then(|d| d.stencil).ok_or(name::IMAGE_GUEST_DEPTH_UNSERVED)?;
        let owed: Vec<_> = self.alias_record(base).into_iter().flat_map(|r| r.alias.iter()).map(|&(a, z, _)| (a, z)).collect();
        self.stencil_sync_layers(arena, base, layers.into_iter().filter(|&y| {
            plane.layer_range(y).is_none_or(|r| !covered(&owed, r.base, r.base.saturating_add(r.len)))
        }))
    }

    /// The first byte at or above `base` where a stencil layer the aspect holds newest begins, inside the window `r` a pointer can reach (the pointer's cut: the
    /// arena's bytes stop being the memory's there), the layers that cannot be given first: the plane index's order, as the surfaces' layers are cut.
    pub(in crate::gpu::native_frame::images) fn stencil_cut(&self, arena: &dyn Arena, base: u64, r: GuestRange) -> Option<u64> {
        let mut best: Option<u64> = None;
        for owner in self.stencil_planes_meeting(r, true) {
            let Some(e) = self.active.surfaces.get(&owner) else { continue };
            let Some(plane) = e.depth_layout.and_then(|d| d.stencil) else { continue };
            let Some((first, end)) = plane.layers_meeting(r) else { continue };
            for y in first..end {
                let Some(lr) = plane.layer_range(y) else { continue };
                if best.is_some_and(|c| lr.base >= c) {
                    break;
                }
                match self.stencil_layer_state(arena, owner, e, y) {
                    // The aspect holds no newest byte; another surface's cell cuts by its own verdict (`guest_cut_of`).
                    StencilLayer::Arena | StencilLayer::Elsewhere => {}
                    // A pointer inside a layer whose bytes cannot be given reads nothing of it.
                    StencilLayer::Refuse(_) if lr.base <= base && base < lr.base + lr.len => return Some(base),
                    StencilLayer::Refuse(_) => {
                        best = Some(lr.base.max(base));
                        break;
                    }
                    StencilLayer::Image(_) if lr.base > base => {
                        best = Some(lr.base);
                        break;
                    }
                    StencilLayer::Image(_) => {}
                }
            }
        }
        best
    }

    /// Writes the plan's layers to the arena (the reader's sync), one sample by the buffer copy and the tile kernel (`stencil_write_back_with`), several by the
    /// export pass and the fused load (`stencil_write_back_msaa`). A whole layer made the arena's marks it `Equal` at a stamp after the write; a part keeps `Newer`
    /// (the module text). Cost: per layer the module text; the whole layers of an image in one run are one call.
    pub(in crate::gpu::native_frame::images) fn stencil_sync_run(&mut self, io: &mut Io<'_>, plan: &[StencilSync]) -> Result<(), &'static str> {
        for s in plan {
            if s.layers.is_empty() {
                continue;
            }
            let multisampled = self.active.surfaces.get(&s.base).is_some_and(|e| e.samples > 1);
            if multisampled {
                self.stencil_write_back_msaa(io, s.base, &s.layers)?;
                continue;
            }
            let mut run: Option<(u32, u32)> = None;
            for (y, windows) in s.layers.iter().map(|(y, w)| (*y, w.as_deref())).chain(std::iter::once((u32::MAX, None))) {
                match (run, windows) {
                    (Some((first, end)), None) if y == end && y != u32::MAX => run = Some((first, end + 1)),
                    _ => {
                        if let Some((first, end)) = run.take() {
                            self.stencil_write_back_with(io, s.base, first, end, None, true)?;
                        }
                        if y == u32::MAX {
                            continue;
                        }
                        match windows {
                            None => run = Some((y, y + 1)),
                            Some(w) => self.stencil_write_back_with(io, s.base, y, y + 1, Some(w), true)?,
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The multisampled write back of the stencil layers `layers` (each with its windows, None: whole) of the depth image at `base`: the guest layer's range is
    /// declared written, every sample of the aspect is exported and scattered into the guest layout in place (`msaamove::msaa_load_stencil_layers`), and the homes
    /// table says the arena holds the bytes now. Cost: see the module text.
    pub(in crate::gpu::native_frame::images) fn stencil_write_back_msaa(&mut self, io: &mut Io<'_>, base: u64, layers: &[(u32, Option<Vec<(u64, u64)>>)]) -> Result<(), &'static str> {
        let Some(e) = self.active.surfaces.get(&base) else { return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED) };
        let Some(plane) = e.depth_layout.and_then(|d| d.stencil) else { return Err(name::IMAGE_GUEST_DEPTH_UNSERVED) };
        let ms = plane.msaa_layout().ok_or(name::IMAGE_GUEST_DEPTH_UNSERVED)?;
        if let Some(why) = self.stencil_serve_refusal(e) {
            return Err(why);
        }
        // The stencil export pass draws. Do not publish buffer writes on a queue that cannot run it.
        if !io.rec.graphics_queue() {
            return Err(name::IMAGE_MSAA_COPY);
        }
        let c = ctx();
        let mut items = Vec::with_capacity(layers.len());
        let mut done: Vec<(u32, GuestRange, BufRef, Vec<(u64, u64)>, bool)> = Vec::with_capacity(layers.len());
        for (y, windows) in layers {
            let range = plane.layer_range(*y).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)?;
            if io.arena.non_resident(range) {
                return Err(name::IMAGE_GPU_WRITTEN_NONRESIDENT);
            }
            let buf = io.arena.locate(range).map_err(|_| name::IMAGE_GPU_WRITTEN_RANGE)?;
            let parts: Vec<(u64, u64)> = match windows {
                None => vec![(0, range.len)],
                Some(w) => w.iter().filter_map(|&(a, z)| {
                    let (a, z) = (a.max(range.base), z.min(range.base + range.len));
                    (a < z).then_some((a - range.base, z - range.base))
                }).collect(),
            };
            let mut words: Vec<[u32; 28]> = Vec::with_capacity(parts.len());
            for &(lo, hi) in &parts {
                words.push(ms.plane_words_all(*y, lo, hi).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)?);
            }
            if words.is_empty() {
                continue;
            }
            items.push(msaamove::LoadItem { layer: *y, dst: c.buffer_address(buf.buffer).wrapping_add(buf.offset), words });
            done.push((*y, range, buf, parts, windows.is_none()));
        }
        for (_, _, buf, parts, _) in &done {
            for &(lo, hi) in parts {
                io.rec.buffer_use(BufRef { offset: buf.offset + lo, len: hi - lo, ..*buf }, Use::Write);
            }
        }
        self.msaa_load_stencil_layers(io, base, &items)?;
        for (y, range, _, parts, whole) in &done {
            for &(lo, hi) in parts {
                self.homes_memory_written(GuestRange { base: range.base + lo, len: hi - lo });
            }
            if *whole {
                self.stencil_mark_equal(base, *y, false);
            }
        }
        if layers.first().is_some_and(|l| l.0 == 0) {
            io.arena.note_synced(plane.range().base);
        }
        self.refills.refill.alias3.stencil_written_back += done.len() as u64;
        self.stand.epoch += 1;
        Ok(())
    }

    /// Sets layer `y`'s mark `Equal` at a stamp after the write that made the arena's bytes the aspect's. A layer that is `Lost` stays so unless `heal` (a fill of
    /// the aspect from the arena makes the aspect the arena's bytes whatever it held).
    pub(in crate::gpu::native_frame::images) fn stencil_mark_equal(&mut self, base: u64, y: u32, heal: bool) {
        let stamp = crate::gpu::native_frame::images::issue::arena::write_stamp();
        self.stencil_mark_equal_at(base, y, heal, stamp);
    }

    pub(in crate::gpu::native_frame::images) fn stencil_mark_equal_at(&mut self, base: u64, y: u32, heal: bool, stamp: u64) {
        let Some(e) = self.active.surfaces.get(&base) else { return };
        if e.depth_layout.and_then(|d| d.stencil).is_none() {
            return;
        }
        let image = e.image.as_raw();
        let current = self.aliases.stencil_marks.get(base, y, image).unwrap_or_else(|| Self::stencil_base_mark(e));
        if matches!(current, Mark::Lost(_)) && !heal {
            return;
        }
        self.aliases.stencil_marks.set(base, y, image, Mark::Equal(stamp));
    }

    /// The DB wrote the stencil aspect of layers `layers` (first, count) of the depth image at `base` (`alias_depth_dependencies`, index 0): each layer's mark
    /// moves to `Newer` (the aspect held the arena's bytes at `from`, the DB's write is at the stamp now); a layer that was `Lost` stays so. A write that covers the
    /// whole layer (`whole`: a clear of the stencil aspect, every byte is the clear's) needs no past: `from` is the write's own stamp. Cost: one map lookup and
    /// insert per layer.
    pub(in crate::gpu::native_frame::images) fn stencil_db_written(&mut self, base: u64, layers: (u32, u32), whole: bool) {
        let Some(e) = self.active.surfaces.get(&base) else { return };
        let Some(plane) = e.depth_layout.and_then(|d| d.stencil) else { return };
        let image = e.image.as_raw();
        let start = Self::stencil_base_mark(e);
        let at = crate::gpu::native_frame::images::issue::arena::write_stamp();
        for y in layers.0..layers.0.saturating_add(layers.1).min(e.layers) {
            let Some(range) = plane.layer_range(y) else { continue };
            let end = range.base.saturating_add(range.len);
            let own = Home::Stencil { base, layer: y };
            let mut fresh_loss = false;
            let mut next = if whole {
                Mark::Newer { from: at, at }
            } else {
                match self.aliases.stencil_marks.get(base, y, image).unwrap_or(start) {
                    Mark::Lost(why) => Mark::Lost(why),
                    Mark::Equal(from) => Mark::Newer { from, at },
                    Mark::Newer { from, .. } => Mark::Newer { from, at },
                }
            };
            if let Mark::Newer { from, .. } = next
                && !whole
                && self.contents.ledger.homes.pieces(range.base, end).iter().any(|&(_, _, h, stamp)| h != own && stamp > from)
            {
                // The partial DB write cannot prove bytes it did not overwrite were in the attachment.
                next = Mark::Lost(name::IMAGE_GUEST_DEPTH_UNSERVED);
                fresh_loss = true;
            }
            let home = match next {
                Mark::Lost(why) => Home::Unknown(why),
                _ => own,
            };
            self.contents.ledger.homes.put(range.base, end, home, at);
            match next {
                Mark::Lost(why) if fresh_loss => self.aliases.stencil_marks.lose(base, y, image, why, "db_partial_over_foreign_home", at),
                // A layer already lost keeps its first cause.
                Mark::Lost(why) => self.aliases.stencil_marks.lose(base, y, image, why, "db_write_while_lost", at),
                _ => self.aliases.stencil_marks.set(base, y, image, next),
            }
        }
    }

    /// The aspect of layers `layers` (first, count) of the depth image at `base` holds bytes nobody proves is the memory's (a write the engine skipped or
    /// another surface's write that is not owed to it, `stencil_foreign_write`): `Lost`. Cost: one insert per layer.
    pub(in crate::gpu::native_frame::images) fn stencil_lose_layers(&mut self, base: u64, layers: std::ops::Range<u32>) {
        self.stencil_lose_layers_by("caller_layers", base, layers);
    }

    /// `stencil_lose_layers` with the path that lost them kept for the probe (`loss_cause`), so the next trace of a refused plane names it.
    fn stencil_lose_layers_by(&mut self, path: &'static str, base: u64, layers: std::ops::Range<u32>) {
        let Some(e) = self.active.surfaces.get(&base) else { return };
        if e.depth_layout.and_then(|d| d.stencil).is_none() {
            return;
        }
        let image = e.image.as_raw();
        let stamp = crate::gpu::native_frame::images::issue::arena::write_stamp();
        for y in layers.start..layers.end.min(e.layers) {
            self.aliases.stencil_marks.lose(base, y, image, name::IMAGE_GUEST_DEPTH_UNSERVED, path, stamp);
        }
    }

    /// Every stencil layer of every held depth image is `Lost`: a write of unknown extent or place reached memory the engine cannot name.
    pub(in crate::gpu::native_frame::images) fn stencil_lose_all(&mut self) {
        let bases: Vec<(u64, u32)> = self.active.surfaces.iter().filter(|(_, e)| e.depth_layout.is_some_and(|d| d.stencil.is_some())).map(|(b, e)| (*b, e.layers)).collect();
        for (base, layers) in bases {
            self.stencil_lose_layers_by("lose_all_unknown_depth_write", base, 0..layers);
        }
    }

    /// Memory `r` was written by a command the engine skipped: the stencil layers of the planes it meets are `Lost`. Cost: one lookup of the plane index.
    pub(in crate::gpu::native_frame::images) fn stencil_lose_range(&mut self, r: GuestRange) {
        for owner in self.stencil_planes_meeting(r, false) {
            let Some(plane) = self.active.surfaces.get(&owner).and_then(|e| e.depth_layout).and_then(|d| d.stencil) else { continue };
            if let Some((first, end)) = plane.layers_meeting(r) {
                self.stencil_lose_layers_by("lose_range_skipped_writer", owner, first..end);
            }
        }
    }

    /// The surface at `canon` wrote `reached` (None: an extent the engine cannot name) over the depth image `b` that shares its bytes: the layers of `b`'s stencil
    /// plane that write met keep their mark only where every byte of the write on the layer is owed to the aspect (a debt of that writer, served before the
    /// aspect is used: `alias/stencil.rs`); the others are `Lost`: the aspect and the memory differ there and neither is the arena's to give. Cost: a few
    /// comparisons per partner of a write that has a stencil plane; nothing otherwise.
    pub(in crate::gpu::native_frame::images) fn stencil_foreign_write(&mut self, b: u64, canon: u64, reached: Option<&[(u64, u64)]>) {
        let Some(e) = self.active.surfaces.get(&b) else { return };
        let Some(plane) = e.depth_layout.and_then(|d| d.stencil) else { return };
        let owed: Vec<(u64, u64)> = self.alias_record(b).map(|r| r.alias.iter().filter(|s| s.2 == canon).map(|s| (s.0, s.1)).collect()).unwrap_or_default();
        let whole_plane = [(plane.range().base, plane.range().base.saturating_add(plane.range().len))];
        let spans: &[(u64, u64)] = reached.unwrap_or(&whole_plane);
        let mut lose: Vec<u32> = Vec::new();
        for &(a, z) in spans {
            let Some((first, end)) = plane.layers_meeting(GuestRange { base: a, len: z.saturating_sub(a) }) else { continue };
            for y in first..end {
                let Some(lr) = plane.layer_range(y) else { continue };
                let on: Vec<(u64, u64)> = spans.iter().filter_map(|&(s, t)| (s.max(lr.base) < t.min(lr.base + lr.len)).then_some((s.max(lr.base), t.min(lr.base + lr.len)))).collect();
                if !on.is_empty() && !on.iter().all(|&(s, t)| covered(&owed, s, t)) && !lose.contains(&y) {
                    lose.push(y);
                }
            }
        }
        for y in lose {
            self.stencil_lose_layers_by("foreign_write_not_owed", b, y..y + 1);
        }
    }

    /// The replay drops arena write stamps at a frame boundary. Carry those buffer overrides in the
    /// homes table with the surviving stencil marks so a later export still excludes them.
    pub(in crate::gpu::native_frame::images) fn stencil_marks_new_frame(&mut self, f: &FrameStart, next: &mut WriteHomes) {
        if self.aliases.stencil_marks.is_empty() {
            return;
        }
        let (surfaces, parked) = (&self.active.surfaces, &self.contents.parked);
        let homes = &self.contents.ledger.homes;
        let carried_loss = &mut self.aliases.stencil_marks.cause;
        self.aliases.stencil_marks.map.retain(|&(base, y), (image, mark)| {
            // The image a mark is of is held (made, or parked and able to come back by `Restore`): else the mark is gone with it.
            let held = surfaces.get(&base).filter(|e| e.image.as_raw() == *image)
                .or_else(|| parked.get(&base).and_then(|list| list.iter().map(|p| &p.e).find(|e| e.image.as_raw() == *image)));
            let Some(e) = held else {
                carried_loss.remove(&(base, y));
                return false;
            };
            let Some(r) = e.depth_layout.and_then(|d| d.stencil).and_then(|p| p.layer_range(y)) else {
                carried_loss.remove(&(base, y));
                return false;
            };
            let end = r.base.saturating_add(r.len);
            let own = Home::Stencil { base, layer: y };
            let pieces = homes.pieces(r.base, end);
            if let Mark::Newer { at, .. } = *mark {
                if !e.native_made || e.incomplete || super::super::ledger::meets_block(&f.changed, r.base, r.len)
                    || pieces.iter().any(|&(_, _, h, _)| h != own && h != Home::Arena)
                {
                    *mark = Mark::Lost(name::IMAGE_GUEST_DEPTH_UNSERVED);
                    let path = if !e.native_made { "new_frame_not_native_made" } else if e.incomplete { "new_frame_incomplete" }
                        else if super::super::ledger::meets_block(&f.changed, r.base, r.len) { "new_frame_guest_changed" } else { "new_frame_foreign_home" };
                    carried_loss.insert((base, y), (*image, path, at));
                }
                for (lo, hi, h, stamp) in pieces {
                    let home = if h == own && matches!(*mark, Mark::Lost(_)) { Home::Unknown(name::IMAGE_GUEST_DEPTH_UNSERVED) } else { h };
                    if h == own || h == Home::Arena {
                        next.put(lo, hi, home, stamp.max(at));
                    }
                }
            } else if let Mark::Equal(from) = *mark {
                // Keep later buffer stores visible to a subsequent partial DB write to a carried aspect.
                for (lo, hi, h, stamp) in pieces {
                    if h == Home::Arena && stamp > from {
                        next.put(lo, hi, h, stamp);
                    }
                }
            } else {
                for (lo, hi, h, stamp) in pieces {
                    if matches!(h, Home::Unknown(_)) {
                        next.put(lo, hi, h, stamp);
                    }
                }
            }
            true
        });
    }
}

#[cfg(test)]
mod loss_cause_tests {
    use super::*;

    const WHY: &str = name::IMAGE_GUEST_DEPTH_UNSERVED;

    #[test]
    fn the_first_path_that_loses_a_layer_is_kept_until_the_loss_ends() {
        let mut m = StencilMarks::default();
        m.set(0x1000, 0, 7, Mark::Newer { from: 1, at: 2 });
        assert_eq!(m.loss_cause(0x1000, 0, 7), None);
        m.lose(0x1000, 0, 7, WHY, "foreign_write_not_owed", 5);
        m.lose(0x1000, 0, 7, WHY, "lose_all_unknown_depth_write", 9);
        assert_eq!(m.loss_cause(0x1000, 0, 7), Some(("foreign_write_not_owed", 5)));
        assert!(m.lost(0x1000, 0, 7));
        // A heal ends the loss; the next loss names its own path.
        m.set(0x1000, 0, 7, Mark::Equal(10));
        assert_eq!(m.loss_cause(0x1000, 0, 7), None);
        m.lose(0x1000, 0, 7, WHY, "lose_range_skipped_writer", 12);
        assert_eq!(m.loss_cause(0x1000, 0, 7), Some(("lose_range_skipped_writer", 12)));
    }

    #[test]
    fn a_cause_is_never_given_to_another_image_layer_or_an_unlost_mark() {
        let mut m = StencilMarks::default();
        m.lose(0x1000, 0, 7, WHY, "caller_layers", 3);
        // Another image at the same base, another layer: no cause, and no mark the cause could stand in for.
        assert_eq!(m.loss_cause(0x1000, 0, 8), None);
        assert_eq!(m.loss_cause(0x1000, 1, 7), None);
        assert!(!m.lost(0x1000, 0, 8));
        // The image is replaced by a new one: the old image's cause does not describe the new mark.
        m.set(0x1000, 0, 8, Mark::Equal(4));
        assert_eq!(m.loss_cause(0x1000, 0, 7), None);
        assert_eq!(m.loss_cause(0x1000, 0, 8), None);
        // A loss of the new image does not inherit the old image's first cause.
        m.lose(0x1000, 0, 8, WHY, "db_partial_over_foreign_home", 6);
        assert_eq!(m.loss_cause(0x1000, 0, 8), Some(("db_partial_over_foreign_home", 6)));
    }
}
