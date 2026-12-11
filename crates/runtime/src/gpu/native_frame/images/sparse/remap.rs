//! What the image store does with the game's map changes (DRAFT-B, piece prtb7join): the change feed's polls (`feed`, at the start of a game submission)
//! leave their work in [`PendingMaps`]; the store takes it at its next texture fetch, which has the recorder the copies are recorded into.
//!
//! - A dense image (route C): `dense_apply` zeroes the layers the change left wholly unmapped and reads again the layers it mapped or cut.
//! - A sparse image (route B): the binds were queued by the feed. The units that became resident have no texels yet (`ImageChange::mapped`): the levels they
//!   hold are read again from the arena and copied into the image, so the texels are there at their next read. The units that became non-resident need
//!   nothing (the device gives their value, `residencyNonResidentStrict`; the data stays in memory the pool takes back). The image's residency record, its
//!   upload mask and the layers it marks as holding the device's value (`Entry::device_value`) follow the change.
//!
//! A multisampled sparse image (piece prtb8msaa) is written by the engine's kernel, never by a buffer-image copy (Vulkan, `vkCmdCopyBufferToImage`: "dstImage must
//! have a sample count equal to VK_SAMPLE_COUNT_1_BIT"): the layers its newly resident units lie in are detiled into fragment planes (`upload_layers_masked`) and
//! written by one `msaa_image_store` dispatch a layer (`msaa_store_layers`); a write to a unit that is still non-resident is discarded by the device. A depth
//! image or a device without multisampled storage images has no kernel: the layers keep what they held and the refusal's name is the image's hole.
//!
//! Per-frame cost: one relaxed atomic load per texture fetch while the engine follows any image (`PendingMaps::waiting`); nothing else unless the game
//! mapped or unmapped inside a followed image: then one `non_resident_spans` query per layer set and one host staging buffer and one copy call per changed
//! image. A combined image stages each remapped stencil level from its own guest layout and mask, in the same buffer and copy call. Per draw and dispatch:
//! nothing more.

use crate::gpu::native_frame::issue::allwhy::what_if::wifimg::{Visits, fence::{self as wf, CheckResult, Predicate}};
use super::dense::{check_copy_depth_range, check_map_copy_queue, copy_aspect, copy_of};
use super::feed::ImageChange;
use super::host::StencilGuest;
use super::units::{self, LevelMask};
use super::{FormatSparse, Part, Residency};
use crate::gpu::native_frame::images::*;
use std::collections::{BTreeMap, BTreeSet, HashMap};

fn observe_remap_layout(
    v: &mut Visits, base: u64, (levels, layers): (u32, u32), result: Result<(), &'static str>,
    which: Option<DsPlane>, held_plane: impl FnOnce(DsPlane) -> Result<depth_layout::PlaneLayout, &'static str>,
) {
    v.native_check(wf::REMAP_LAYOUT, 0, Predicate::Result(CheckResult::RemapLayout, result), Some(base), result.err());
    let domain = match which {
        None => Some(wf::Domain::RemapColour),
        Some(_) if result.is_ok() => Some(wf::Domain::RemapLayout { matching_layout_possible: true }),
        Some(which) => match held_plane(which) {
            Err(_) => Some(wf::Domain::RemapLayout { matching_layout_possible: false }),
            Ok(plane) => plane.remap_reference_layout().ok().filter(|candidate| {
                plane.check_map_layout(which, base, candidate, levels, layers).is_ok()
            }).map(|_| wf::Domain::RemapLayout { matching_layout_possible: true }),
        },
    };
    if let Some(domain) = domain {
        v.native_check(wf::REMAP_LAYOUT, 0, Predicate::Domain(domain), Some(base), None);
    } else {
        wf::residual(v, wf::REMAP_LAYOUT, "matching_native_layout_candidate_unavailable", Some(base));
    }
}

/// The only aspects a staged remap can write are colour, depth or stencil.
fn copy_aspect_domain(graphics_queue: bool) -> wf::Domain {
    let pass_bits = (0..8).filter(|&mask| check_map_copy_queue(vk::ImageAspectFlags::from_raw(mask), graphics_queue).is_ok())
        .fold(0, |bits, mask| bits | (1 << mask));
    wf::Domain::CopyAspects { graphics_queue, pass_bits }
}

/// A saved map generation does not identify the queue of the consuming
/// submission. Test both branches of the real Vulkan copy predicate.
pub(super) fn replay_copy_queues(aspects: vk::ImageAspectFlags) -> wf::Domain {
    let pass_bits = [false, true].into_iter().enumerate()
        .filter(|&(_, graphics)| check_map_copy_queue(aspects, graphics).is_ok())
        .fold(0, |bits, (index, _)| bits | (1 << index));
    wf::Domain::CopyQueues { aspects: aspects.as_raw(), pass_bits }
}

fn observe_remap_copies(v: &mut Visits, aspects: vk::ImageAspectFlags, graphics_queue: bool, result: Result<(), &'static str>) {
    let mask = Some(u64::from(aspects.as_raw()));
    v.native_check(wf::REMAP_COPIES, 0, Predicate::Result(CheckResult::RemapCopies, result), mask, result.err());
    v.native_check(wf::REMAP_COPIES, 0, Predicate::Domain(copy_aspect_domain(graphics_queue)), mask, None);
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Takes the work the change feed left and applies it (`dense_apply`, `sparse_remap`). Nothing waits: one relaxed atomic load. Called with the
    /// recorder of the fetch that follows the game's map change.
    pub(in crate::gpu::native_frame::images) fn apply_map_work(&mut self, io: &mut Io<'_>) -> Result<(), &'static str> {
        use crate::gpu::native_frame::issue::allwhy::what_if::{Outcome, wifimg as w};
        let Some(pending) = self.sparse.pending.clone() else {
            self.contents.ledger.diagnostics.what_if(|v| v.check(w::MAP_WORK, 0, Outcome::NotApplicable("map_work_feed_unattached"), None, None));
            return Ok(());
        };
        if !pending.waiting() {
            self.contents.ledger.diagnostics.what_if(|v| v.check(w::MAP_WORK, 0, Outcome::NotApplicable("no_pending_map_changes"), None, None));
            return Ok(());
        }
        let work = pending.take();
        let dense = self.dense_apply(io, &work.events);
        self.contents.ledger.diagnostics.what_if(|v| {
            v.result(w::MAP_APPLY, 0, &dense, Some(work.events.len() as u64));
            if dense.is_err() {
                v.check(w::MAP_APPLY, 1, Outcome::Unresolved("dense_map_application"), Some(work.changes.len() as u64), None);
            }
        });
        dense?;
        let sparse = self.sparse_remap(io, &work.changes);
        self.contents.ledger.diagnostics.what_if(|v| v.result(w::MAP_APPLY, 1, &sparse, Some(work.changes.len() as u64)));
        sparse
    }

    /// The units of `changes` that became resident are read again from the arena and copied into their image; every change updates the image's record.
    pub(in crate::gpu::native_frame::images) fn sparse_remap(&mut self, io: &mut Io<'_>, changes: &[ImageChange]) -> Result<(), &'static str> {
        use crate::gpu::native_frame::issue::allwhy::what_if::{Outcome, wifimg as w};
        self.depth_bindings.depth_moves.finish(changes);
        for ch in changes {
            let generations = || (ch.generation, ch.generation);
            let Some(base) = self.active.surfaces.iter().find(|(_, e)| e.sparse == Some(ch.id)).map(|(b, _)| *b) else {
                self.contents.ledger.diagnostics.what_if(|v| v.check(w::MAP_APPLY, 2, Outcome::NotApplicable("sparse_remap_image_retired"), Some(ch.generation), None));
                continue;
            };
            let Some(rec) = self.sparse.records.get(&ch.id) else {
                self.contents.ledger.diagnostics.what_if(|v| v.check(w::MAP_APPLY, 2, Outcome::Unresolved("sparse_residency_record"), Some(ch.generation), None));
                continue;
            };
            let e = &self.active.surfaces[&base];
            let color = e.aspect == vk::ImageAspectFlags::COLOR;
            if color && e.image != ch.image {
                self.contents.ledger.diagnostics.what_if(|v| v.check(w::MAP_APPLY, 2, Outcome::NotApplicable("stale_colour_incarnation"), Some(ch.generation), None));
                continue;
            }
            let mapped = mapped_layers(&rec.fs, rec.levels, rec.layers, ch.mapped.iter().copied());
            // Rebinding backing does not transfer texels into newly resident
            // units. Revoke the affected cells before a fallible upload.
            if color {
                for (&layer, &(first, last)) in &mapped {
                    for level in first..=last {
                        self.contents.ledger.unprove_cell(&(base, level, layer));
                    }
                }
            }
            let aspect = copy_aspect(e.format, e.aspect);
            if DsPlane::of_aspect(aspect).is_some() && ch.depth_tracked {
                let restored = self.remap_depth(io, base, ch);
                self.contents.ledger.diagnostics.what_if(|v| v.result(w::MAP_APPLY, 3, &restored, Some(base)));
                if let Err(why) = restored {
                    self.refuse_map_copy(io, base, why, generations);
                }
                continue;
            }
            let layout = match &e.layout {
                Ok(l) => l.clone(),
                Err(why) => {
                    self.contents.ledger.diagnostics.what_if(|v| {
                        // sparse_try requires Ok(Plan::layout), and creation
                        // copies that layout into the entry assigned the ID.
                        // Rebuilds assign a new ID and carry moves the whole
                        // entry. No remap input can repair this invariant.
                        v.native_check(wf::REMAP_LAYOUT, 0, Predicate::Missing("registered_sparse_entry_missing_creation_layout"), Some(base), Some(why.name()));
                        let domain = copy_aspect_domain(io.rec.graphics_queue());
                        v.native_check(wf::REMAP_COPIES, 0, Predicate::Domain(domain), Some(base), None);
                        wf::residual(v, wf::REMAP_COPIES, "actual_regions_of_missing_native_layout", Some(base));
                    });
                    if DsPlane::of_aspect(aspect).is_some() {
                        self.refuse_map_copy(io, base, why.name(), generations);
                    }
                    continue;
                }
            };
            let combined = aspect == vk::ImageAspectFlags::DEPTH && e.aspect.contains(vk::ImageAspectFlags::STENCIL);
            let stencil_check = || {
                e.checked_plane(DsPlane::Stencil, ch.image, (0, rec.levels), (0, rec.layers))?;
                let s = rec.stencil.as_deref().ok_or(DsPlane::Stencil.layout_error())?;
                if ch.mapped.iter().any(|&p| stencil_part(p, s.split.is_some()).is_some()) {
                    e.check_map_plane(ch.image, s.base, &s.layout, vk::ImageAspectFlags::STENCIL, rec.levels, rec.layers)?;
                }
                Ok(())
            };
            let mut changed = ch.mapped.iter().chain(&ch.unmapped).peekable();
            let stencil_only = combined && rec.extra.stencil.is_some() && changed.peek().is_some()
                && changed.all(|p| matches!(p, Part::Stencil(_) | Part::StencilTail(_)));
            let primary_check = if stencil_only {
                // The depth backing may use HTILE. The stencil remap doesn't
                // read its texels, but still checks the registered layout.
                e.checked_plane(DsPlane::Depth, ch.image, (0, rec.levels), (0, rec.layers))
                    .and_then(|p| p.check_map_layout(DsPlane::Depth, base, &layout, rec.levels, rec.layers))
            } else {
                e.check_map_plane(ch.image, base, &layout, aspect, rec.levels, rec.layers)
            };
            let independent_stencil = (D::ENABLED && combined && primary_check.is_err()).then(&stencil_check);
            let layout_check = primary_check.and_then(|()| if combined { stencil_check() } else { Ok(()) });
            self.contents.ledger.diagnostics.what_if(|v| {
                let which = DsPlane::of_aspect(aspect);
                observe_remap_layout(v, base, (rec.levels, rec.layers), layout_check, which, |which| {
                    e.checked_plane(which, ch.image, (0, rec.levels), (0, rec.layers)).and_then(|plane| {
                        if (!stencil_only && !plane.is_plain()) || (combined && stencil_check().is_err()) {
                            return Err(which.layout_error());
                        }
                        Ok(plane)
                    })
                });
                if layout_check.is_err() {
                    let domain = copy_aspect_domain(io.rec.graphics_queue());
                    v.native_check(wf::REMAP_COPIES, 0, Predicate::Domain(domain), Some(base), None);
                    wf::residual(v, wf::REMAP_COPIES, "mapped_regions_and_copy_aspects", Some(base));
                }
            });
            if let Err(why) = layout_check {
                if let Some(Err(stencil)) = independent_stencil {
                    self.observe_map_failure(base, Some(vk::ImageAspectFlags::STENCIL), stencil, generations);
                }
                self.refuse_map_copy(io, base, why, generations);
                continue;
            }
            let rec = self.sparse.records.get_mut(&ch.id).expect("live sparse record");
            // The record follows the change: the unmapped first, then the mapped, as the feed listed them.
            let at: HashMap<Part, usize> = rec.units.iter().enumerate().map(|(i, u)| (u.0, i)).collect();
            for (parts, r) in [(&ch.unmapped, Residency::NonResident), (&ch.mapped, Residency::Resident)] {
                for p in parts {
                    if let Some(&i) = at.get(p) {
                        rec.units[i].1 = r;
                    }
                }
            }
            rec.mask = LevelMask::of_planes(&rec.units, rec.layers, rec.levels, &rec.fs, &rec.extra);
            let (layers, levels, fs, view, mask) = (rec.layers, rec.levels, rec.fs, rec.view, &rec.mask);
            // The layers that hold the device's value for a non-resident region follow the arena (a read of one is counted `prt_nonresident_device_value`).
            let all: BTreeSet<u32> = (0..layers).collect();
            let dv = device_value_layers(0, base, layers, &layout, view.as_ref(), &all, io.arena);
            if color {
                for (layer, (first, last)) in mapped_layers(&fs, levels, layers, ch.unmapped.iter().copied()) {
                    for level in (first..=last).filter(|&level| !mask.resident(layer, level)) {
                        self.contents.ledger.initialize_cell((base, level, layer));
                    }
                }
            }
            let per_layer = mapped;
            let mut upload = RemapUpload::default();
            // A multisampled image whose bytes the kernels cannot write: nothing is read for it.
            let refused = if layout.msaa.is_some() { msaaimg::store_refusal(&self.active.surfaces[&base]) } else { None };
            if let Some(why) = refused {
                if !per_layer.is_empty() {
                    upload.primary_names.insert(why.to_string());
                }
            } else {
                stage_layers(&per_layer, base, &layout, io.arena, mask, &mut upload.bytes, &mut upload.primary, &mut upload.primary_names);
            }
            let primary_bytes = upload.bytes.len();
            let stencil_base = rec.stencil.as_deref().map(|s| {
                upload.stage_stencil(s, &ch.mapped, &per_layer, layers, io.arena, mask);
                s.base
            });
            let format = self.active.surfaces[&base].format;
            if let Err(why) = check_copy_depth_range(format, aspect, &upload.bytes[..primary_bytes], &|| self.transfer_caps()) {
                self.refuse_map_copy(io, base, why, generations);
                continue;
            }
            let Some(e) = self.active.surfaces.get_mut(&base) else { continue };
            e.device_value = dv;
            // Name each unread plane at its own guest base.
            let area = Some(Area { surface: base, x: 0, y: 0, w: e.width, h: e.height });
            for (names, addr) in [(&mut upload.primary_names, base), (&mut upload.stencil_names, stencil_base.unwrap_or(base))] {
                for name in std::mem::take(names) {
                    io.holes.hole(Hole { name, addr, at: None, area, detail: None, span: None });
                }
            }
            if upload.primary.is_empty() && upload.stencil.is_empty() {
                self.contents.ledger.diagnostics.what_if(|v| v.native_check(wf::REMAP_COPIES, 0,
                    Predicate::Outside("no_native_remap_copies"), Some(base), None));
                continue;
            }
            if layout.msaa.is_some() {
                let addr = self.msaa_stage(&upload.bytes)?;
                self.msaa_store_layers(io, base, &msaaimg::fills_of(&upload.primary, addr))?;
                if let Some(why) = io.rec.failed() {
                    return Err(why);
                }
                if color {
                    self.record_remapped_color_cells(base, &upload.primary, io.rec.recording());
                }
                continue;
            }
            let copies = upload.copies(aspect, io.rec.graphics_queue());
            self.contents.ledger.diagnostics.what_if(|v| {
                observe_remap_copies(v, upload.copy_aspects(aspect), io.rec.graphics_queue(),
                    copies.as_ref().map(|_| ()).map_err(|&why| why));
            });
            let copies = match copies {
                Ok(copies) => copies,
                Err(why) => {
                    self.refuse_map_copy(io, base, why, generations);
                    continue;
                }
            };
            let image = e.image;
            let image_aspects = e.aspect;
            let c = ctx();
            let size = upload.bytes.len();
            let (buffer, memory, ptr) = c.host_buffer(size as u64, vk::BufferUsageFlags::TRANSFER_SRC).map_err(|err| {
                crate::warn!("native images: sparse remap staging {size} bytes: {err}");
                name::IMAGE_UPLOAD
            })?;
            unsafe { std::ptr::copy_nonoverlapping(upload.bytes.as_ptr(), ptr, size) };
            self.hold(super::super::memstat::Kind::Upload, buffer, memory, size as u64);
            io.rec.image_use(image, image_aspects, Use::TransferDst);
            let cmd = io.rec.cmd();
            if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(name::IMAGE_UPLOAD)) {
                return Err(why);
            }
            unsafe { c.device.cmd_copy_buffer_to_image(cmd, buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &copies) };
            if color {
                self.record_remapped_color_cells(base, &upload.primary, io.rec.recording());
            }
        }
        Ok(())
    }

    fn record_remapped_color_cells(&mut self, base: u64, regions: &[Region], recording: u64) {
        let Some(e) = self.active.surfaces.get(&base) else { return };
        for r in regions {
            if r.width == (e.width >> r.mip).max(1) && r.height == (e.height >> r.mip).max(1) && r.depth == (e.depth >> r.mip).max(1) {
                self.contents.ledger.initialize_cell((base, r.mip, r.layer));
                self.contents.ledger.color_producer(base, (r.mip, r.mip), (r.layer, 1), ColorStore::Transfer { recording });
            }
        }
    }
}

/// Convert the parts that mapped stencil into the parts of its own layout.
fn stencil_part(part: Part, split: bool) -> Option<Part> {
    match (part, split) {
        (Part::Unit(_) | Part::Tail(_), false) => Some(part),
        (Part::Stencil(u), true) => Some(Part::Unit(u)),
        (Part::StencilTail(t), true) => Some(Part::Tail(t)),
        _ => None,
    }
}

type MappedLayers = BTreeMap<u32, (u32, u32)>;

fn mapped_layers(fs: &FormatSparse, levels: u32, layers: u32, mapped: impl IntoIterator<Item = Part>) -> MappedLayers {
    let mut per_layer = MappedLayers::new();
    for part in mapped {
        let array = match part {
            Part::Unit(u) => u.layer..u.layer + 1,
            Part::Tail(_) if fs.single_miptail() => 0..layers,
            Part::Tail(t) => t.layer..t.layer + 1,
            Part::Stencil(_) | Part::StencilTail(_) | Part::Meta(_) => continue,
        };
        let (first, last) = units::part_levels(fs, levels, part);
        for layer in array {
            let range = per_layer.entry(layer).or_insert((first, last));
            range.0 = range.0.min(first);
            range.1 = range.1.max(last);
        }
    }
    per_layer
}

fn stage_layers(
    per_layer: &MappedLayers, base: u64, layout: &NativeLayout, arena: &dyn Arena, mask: &LevelMask,
    bytes: &mut Vec<u8>, regions: &mut Vec<Region>, names: &mut BTreeSet<String>,
) {
    for (&layer, &(first, last)) in per_layer {
        let (mut lo, mut hi) = (u64::MAX, 0);
        for mip in first..=last {
            if let Some((off, len)) = units::level_range(layout, mip) {
                lo = lo.min(off);
                hi = hi.max(off + len);
            }
        }
        if lo < hi {
            let view = ViewFill { lo, hi, base_level: first, last_level: last };
            upload_layers_masked(layer, base, layer + 1, layout, Some(&view), arena, Some(mask), names, bytes, regions);
        }
    }
}

#[derive(Default)]
struct RemapUpload {
    bytes: Vec<u8>,
    primary: Vec<Region>,
    stencil: Vec<Region>,
    primary_names: BTreeSet<String>,
    stencil_names: BTreeSet<String>,
}

impl RemapUpload {
    fn stage_stencil(
        &mut self, guest: &StencilGuest, mapped: &[Part], primary: &MappedLayers,
        layers: u32, arena: &dyn Arena, mask: &LevelMask,
    ) {
        let split = guest.split.map(|fs| {
            mapped_layers(&fs, guest.layout.mips.len() as u32, layers, mapped.iter().filter_map(|&p| stencil_part(p, true)))
        });
        stage_layers(split.as_ref().unwrap_or(primary), guest.base, &guest.layout, arena, mask.stencil_mask(),
            &mut self.bytes, &mut self.stencil, &mut self.stencil_names);
    }

    fn copy_aspects(&self, primary: vk::ImageAspectFlags) -> vk::ImageAspectFlags {
        let mut aspects = if self.primary.is_empty() { vk::ImageAspectFlags::empty() } else { primary };
        if !self.stencil.is_empty() {
            aspects |= vk::ImageAspectFlags::STENCIL;
        }
        aspects
    }

    fn copies(&self, primary: vk::ImageAspectFlags, graphics_queue: bool) -> Result<Vec<vk::BufferImageCopy>, &'static str> {
        check_map_copy_queue(self.copy_aspects(primary), graphics_queue)?;
        // Vulkan VUID-VkBufferImageCopy-aspectMask-09103: "The aspectMask member
        // of imageSubresource must only have a single bit set".
        Ok(self.primary.iter().map(|r| copy_of(r, primary))
            .chain(self.stencil.iter().map(|r| copy_of(r, vk::ImageAspectFlags::STENCIL)))
            .collect())
    }
}


#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::gpu::native_frame::images::sparse::{Tail, Unit};
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    use crate::gpu::native_frame::submit::family::graphics_for_slot;

    pub(in crate::gpu::native_frame) fn wifimg_fence_layout_proof_checks_the_held_layer_count_and_layout(witnesses: &mut wf::Witnesses) {
        let base = 0x20_0000;
        let desc = SurfaceDesc { sw_mode: 24, format: 56, width: 256, height: 128,
            levels: 1, slices: 3, linear_pitch: None };
        let layout = NativeLayout::for_game(&desc).unwrap();
        let proof = depth_layout::PlaneLayout::from_native(base, desc, &layout, 1);
        let rebuilt = proof.remap_reference_layout().unwrap();
        assert!(proof.check_map_layout(DsPlane::Depth, base, &rebuilt, 1, 3).is_ok());
        let mut visits = Visits::default();
        for layers in [0, 1, 2, 3, 4, 17, u32::MAX] {
            let result = proof.check_map_layout(DsPlane::Depth, base, &layout, 1, layers);
            assert_eq!(result.is_ok(), layers == 3);
            observe_remap_layout(&mut visits, base, (1, layers), result, Some(DsPlane::Depth), |_| Ok(proof));
        }
        witnesses.record(wf::REMAP_LAYOUT, &visits);
        let wrong = NativeLayout::for_game(&SurfaceDesc { width: 257, ..desc }).unwrap();
        assert!(proof.check_map_layout(DsPlane::Depth, base, &wrong, 1, 3).is_err());
        assert_eq!(proof.check_map_layout(DsPlane::Depth, base + 256, &layout, 1, 3),
            Err(DsPlane::Depth.layout_error()));
        assert!(proof.check_map_layout(DsPlane::Depth, base, &layout, 1, 3).is_ok());
    }

    pub(in crate::gpu::native_frame) fn wifimg_fence_queue_domain_covers_every_plane_combination(witnesses: &mut wf::Witnesses) {
        let mut visits = Visits::default();
        for graphics in [false, true] {
            // COLOR, DEPTH and STENCIL bits are 1, 2 and 4.
            for mask in 0..8 {
                let expected = graphics || mask & 6 == 0;
                let aspects = vk::ImageAspectFlags::from_raw(mask);
                let result = check_map_copy_queue(aspects, graphics);
                assert_eq!(result.is_ok(), expected);
                observe_remap_copies(&mut visits, aspects, graphics, result);
                if mask != 0 {
                    super::super::dense::observe_dense_copy_queue(&mut visits, aspects, graphics, false);
                }
            }
        }
        witnesses.record(wf::REMAP_COPIES, &visits);
        witnesses.record(wf::DENSE_QUEUE, &visits);
        let depth = vk::ImageAspectFlags::DEPTH;
        let stencil = vk::ImageAspectFlags::STENCIL;
        let region = Region { buffer_offset: 0, mip: 0, layer: 0, width: 8, height: 8, depth: 1 };
        let mut upload = RemapUpload { stencil: vec![region], ..Default::default() };
        assert_eq!(upload.copy_aspects(depth), stencil);
        assert_eq!(upload.copies(depth, false).err(), Some(name::IMAGE_MAP_DEPTH_STENCIL_COPY_QUEUE));
        assert_eq!(upload.copies(depth, true).unwrap()[0].image_subresource.aspect_mask, stencil);
        upload.stencil.clear();
        assert!(upload.copies(depth, false).unwrap().is_empty());
    }

    #[test]
    fn depthslice6_sparse_remap_stages_split_and_shared_aspects_in_separate_regions() {
        const BASE: u64 = 0x8_0000;
        let depth = NativeLayout::for_game(&SurfaceDesc {
            sw_mode: 24, format: 56, width: 64, height: 64, levels: 1, slices: 2, linear_pitch: None,
        }).unwrap();
        let stencil = NativeLayout::for_game(&SurfaceDesc {
            sw_mode: 27, format: 1, width: 64, height: 64, levels: 1, slices: 2, linear_pitch: None,
        }).unwrap();
        let stencil_base = BASE + depth.size(2);
        let mut bytes = 0.25f32.to_le_bytes().repeat(depth.size(2) as usize / 4);
        bytes.extend(vec![17; stencil.slice_size as usize]);
        bytes.extend(vec![73; stencil.slice_size as usize]);
        let arena = OneRun { base: BASE, bytes, save_holes: Vec::new() };
        let fs = FormatSparse {
            granularity: [128, 128, 1], flags: vk::SparseImageFormatFlags::empty(), first_tail_lod: 1,
            tail_size: 0, tail_offset: 0, tail_stride: 0,
        };
        let tail_fs = FormatSparse { first_tail_lod: 0, tail_size: 65536, tail_stride: 65536, ..fs };
        let single = FormatSparse { flags: vk::SparseImageFormatFlags::SINGLE_MIPTAIL, ..tail_fs };
        let u0 = Unit { layer: 0, level: 0, block: Some((0, 0)), slab: 0 };
        let u1 = Unit { layer: 1, ..u0 };
        let meta = Part::Meta(Tail { layer: 0 });
        let ds = vk::ImageAspectFlags::DEPTH;
        let st = vk::ImageAspectFlags::STENCIL;
        let report = [
            vk::QueueFamilyProperties { queue_flags: vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER, ..Default::default() },
            vk::QueueFamilyProperties { queue_flags: vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE, ..Default::default() },
            vk::QueueFamilyProperties { queue_flags: vk::QueueFlags::TRANSFER, ..Default::default() },
        ];
        let graphics = graphics_for_slot(&report, 0, 1, Some(0));
        for (primary_fs, split, mapped, want) in [
            (fs, None, vec![Part::Unit(u0), meta], vec![(ds, 0), (st, 0)]),
            (tail_fs, None, vec![Part::Tail(Tail { layer: 1 })], vec![(ds, 1), (st, 1)]),
            (single, None, vec![Part::Tail(Tail { layer: 0 })], vec![(ds, 0), (ds, 1), (st, 0), (st, 1)]),
            (fs, Some(fs), vec![Part::Unit(u0), Part::Stencil(u1)], vec![(ds, 0), (st, 1)]),
            (fs, Some(fs), vec![Part::Unit(u1)], vec![(ds, 1)]),
            (fs, Some(fs), vec![Part::Stencil(u1)], vec![(st, 1)]),
            (fs, Some(tail_fs), vec![Part::StencilTail(Tail { layer: 1 })], vec![(st, 1)]),
            (fs, Some(single), vec![Part::StencilTail(Tail { layer: 0 })], vec![(st, 0), (st, 1)]),
            (fs, Some(fs), vec![meta], vec![]),
        ] {
            let units = mapped.iter().map(|&p| (p, Residency::Resident)).collect::<Vec<_>>();
            let extra = units::Aspects { stencil: split.map(|fs| units::PlaneGeom {
                aspect: st.as_raw(), fs, levels: units::LevelGeom::of(&stencil), block_mode: false,
            }), meta: None };
            let mask = LevelMask::of_planes(&units, 2, 1, &primary_fs, &extra);
            let primary = mapped_layers(&primary_fs, 1, 2, mapped.iter().copied());
            let mut upload = RemapUpload::default();
            stage_layers(&primary, BASE, &depth, &arena, &mask, &mut upload.bytes, &mut upload.primary, &mut upload.primary_names);
            let guest = StencilGuest { layout: stencil.clone(), base: stencil_base, split };
            upload.stage_stencil(&guest, &mapped, &primary, 2, &arena, &mask);

            let copies = upload.copies(ds, graphics).unwrap();
            assert!(upload.primary_names.is_empty() && upload.stencil_names.is_empty());
            assert_eq!(copies.len(), want.len());
            for family in [0, 2] {
                let graphics = graphics_for_slot(&report, 1, 1, Some(family));
                if want.is_empty() {
                    assert!(upload.copies(ds, graphics).unwrap().is_empty());
                } else {
                    assert_eq!(upload.copies(ds, graphics).unwrap_err(), "image_map_depth_stencil_copy_queue");
                }
            }
            for (copy, (aspect, layer)) in copies.iter().zip(want) {
                let sub = copy.image_subresource;
                assert_eq!((sub.aspect_mask, sub.base_array_layer, sub.mip_level, sub.layer_count), (aspect, layer, 0, 1));
                assert_eq!((copy.image_extent.width, copy.image_extent.height, copy.image_extent.depth), (64, 64, 1));
                let start = copy.buffer_offset as usize;
                if aspect == ds {
                    assert!(upload.bytes[start..start + 64 * 64 * 4].chunks_exact(4).all(|v| v == 0.25f32.to_le_bytes()));
                } else {
                    let value = if layer == 0 { 17 } else { 73 };
                    assert!(upload.bytes[start..start + 64 * 64].iter().all(|&v| v == value));
                }
            }
        }
    }

    #[test]
    fn depthslice_sparse_remap_keeps_color_and_guards_a_standalone_stencil_copy() {
        let upload = RemapUpload {
            primary: vec![Region { mip: 0, layer: 1, buffer_offset: 4, width: 4, height: 4, depth: 1 }],
            ..Default::default()
        };
        let color = vk::ImageAspectFlags::COLOR;
        let stencil = vk::ImageAspectFlags::STENCIL;
        for graphics in [false, true] {
            let copies = upload.copies(color, graphics).unwrap();
            assert_eq!(copies.len(), 1);
            assert_eq!(copies[0].image_subresource.aspect_mask, color);
            assert_eq!(copies[0].image_subresource.base_array_layer, 1);
            assert_eq!(copies[0].buffer_offset, 4);
        }
        assert_eq!(upload.copies(stencil, false).unwrap_err(), "image_map_depth_stencil_copy_queue");
        assert_eq!(upload.copies(stencil, true).unwrap()[0].image_subresource.aspect_mask, stencil);
    }
}
