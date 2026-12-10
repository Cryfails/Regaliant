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
//! image. Per draw and dispatch: nothing more.

use super::dense::{copy_aspect, copy_of};
use super::feed::ImageChange;
use super::units::{self, LevelMask};
use super::{Part, Residency};
use crate::gpu::native_frame::images::*;
use std::collections::{BTreeSet, HashMap};

impl NativeImages {
    /// Takes the work the change feed left and applies it (`dense_apply`, `sparse_remap`). Nothing waits: one relaxed atomic load. Called with the
    /// recorder of the fetch that follows the game's map change.
    pub(in crate::gpu::native_frame::images) fn apply_map_work(&mut self, io: &mut Io<'_>) -> Result<(), &'static str> {
        let Some(pending) = self.sparse.pending.clone() else { return Ok(()) };
        if !pending.waiting() {
            return Ok(());
        }
        let work = pending.take();
        self.dense_apply(io, &work.events)?;
        self.sparse_remap(io, &work.changes)
    }

    /// The units of `changes` that became resident are read again from the arena and copied into their image; every change updates the image's record.
    pub(in crate::gpu::native_frame::images) fn sparse_remap(&mut self, io: &mut Io<'_>, changes: &[ImageChange]) -> Result<(), &'static str> {
        for ch in changes {
            let Some(base) = self.surfaces.iter().find(|(_, e)| e.sparse == Some(ch.id)).map(|(b, _)| *b) else { continue };
            let layout = match &self.surfaces[&base].layout {
                Ok(l) => l.clone(),
                Err(_) => continue,
            };
            let Some(rec) = self.sparse.records.get_mut(&ch.id) else { continue };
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
            let (layers, levels, fs, view, mask) = (rec.layers, rec.levels, rec.fs, rec.view, rec.mask.clone());
            // The layers that hold the device's value for a non-resident region follow the arena (a read of one is counted `prt_nonresident_device_value`).
            let all: BTreeSet<u32> = (0..layers).collect();
            let dv = device_value_layers(0, base, layers, &layout, view.as_ref(), &all, io.arena);
            // The levels each layer's newly resident parts hold, as one view interval per layer.
            let mut per_layer: std::collections::BTreeMap<u32, (u32, u32)> = std::collections::BTreeMap::new();
            for p in &ch.mapped {
                let (a, b) = units::part_levels(&fs, levels, *p);
                let layers_of: Vec<u32> = match p {
                    // The stencil aspect's units and the metadata have no texels to read from the arena (the engine reads no guest stencil plane: it is a
                    // named hole of the depth image, `target_stencil`; the metadata is the implementation's): a part that became resident takes no upload.
                    Part::Stencil(_) | Part::StencilTail(_) | Part::Meta(_) => continue,
                    Part::Unit(u) => vec![u.layer],
                    // One tail for every layer (SINGLE_MIPTAIL): the levels of every layer's tail became resident.
                    Part::Tail(_) if fs.single_miptail() => (0..layers).collect(),
                    Part::Tail(t) => vec![t.layer],
                };
                for l in layers_of {
                    let e = per_layer.entry(l).or_insert((a, b));
                    e.0 = e.0.min(a);
                    e.1 = e.1.max(b);
                }
            }
            let (mut staging, mut regions): (Vec<u8>, Vec<Region>) = (Vec::new(), Vec::new());
            let mut names: BTreeSet<String> = BTreeSet::new();
            // A multisampled image whose bytes the kernels cannot write: nothing is read for it, and the refusal is named once.
            let refused = if layout.msaa.is_some() { msaaimg::store_refusal(&self.surfaces[&base]) } else { None };
            if let (Some(why), false) = (refused, per_layer.is_empty()) {
                names.insert(why.to_string());
            }
            for (layer, (a, b)) in per_layer.into_iter().filter(|_| refused.is_none()) {
                let (mut lo, mut hi) = (u64::MAX, 0u64);
                for l in a..=b {
                    if let Some((off, len)) = units::level_range(&layout, l) {
                        lo = lo.min(off);
                        hi = hi.max(off + len);
                    }
                }
                if lo >= hi {
                    continue;
                }
                let v = ViewFill { lo, hi, base_level: a, last_level: b };
                upload_layers_masked(layer, base, layer + 1, &layout, Some(&v), io.arena, Some(&mask), &mut names, &mut staging, &mut regions);
            }
            let Some(e) = self.surfaces.get_mut(&base) else { continue };
            e.device_value = dv;
            // A layer the upload could not read keeps what it held, and is named as a hole of the image (the unread layer keeps the texels it had).
            for n in names {
                io.holes.hole(Hole { name: n, addr: base, at: None, area: Some(Area { surface: base, x: 0, y: 0, w: e.width, h: e.height }), detail: None, span: None });
            }
            if regions.is_empty() {
                continue;
            }
            if layout.msaa.is_some() {
                let addr = self.msaa_stage(&staging)?;
                self.msaa_store_layers(io, base, &msaaimg::fills_of(&regions, addr))?;
                continue;
            }
            let (image, aspect) = (e.image, copy_aspect(e.format, e.aspect));
            let c = ctx();
            let (buffer, memory, ptr) = c.host_buffer(staging.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC).map_err(|err| {
                crate::warn!("native images: sparse remap staging {} bytes: {err}", staging.len());
                name::IMAGE_UPLOAD
            })?;
            unsafe { std::ptr::copy_nonoverlapping(staging.as_ptr(), ptr, staging.len()) };
            self.hold(super::super::memstat::Kind::Upload, buffer, memory, staging.len() as u64);
            io.rec.image_use(image, aspect, Use::TransferDst);
            let copies: Vec<vk::BufferImageCopy> = regions.iter().map(|r| copy_of(r, aspect)).collect();
            unsafe { c.device.cmd_copy_buffer_to_image(io.rec.cmd(), buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &copies) };
        }
        Ok(())
    }
}
