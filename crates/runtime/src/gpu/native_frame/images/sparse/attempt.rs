//! The sparse creation path of `NativeImages::build` (DRAFT-B, pieces prtb2make and prtb7join): decide, make the image, read its sparse requirements, form
//! its units, have the binder take pages for the resident ones and queue the initial binds, and let the change feed follow the image.
//!
//! The rule: an image is sparse exactly when its guest span holds non-resident bytes (`Arena::non_resident_spans` is not empty), the device offers sparse
//! images for its format, usage and flags (`Ctx::sparse` and the format's own entry, `make::check_offer`), the binder is attached, its layout names the
//! bytes of its levels, and its units can be bound as they are (`units::units_of`). Any other image is made as before. A reason that sends an image to the
//! dense route (route C, `dense.rs`) is a named fallback ([`Made::Dense`]): counted by name ([`make::State::notes`]) and noted once per image, the image
//! is then made by the unchanged dense path, whole, and a read of it is never refused here.
//!
//! Per-frame cost: one `non_resident_spans` call per image made (a binary search when nothing is non-resident). The rest only for a sparse image, once at
//! its creation: one sparse requirements query, one walk of the spans, one bind change set (pages taken from the pool, binds queued, no wait), one lane
//! registration. Per draw, per dispatch and per submission: nothing.

use super::bind::ImageGeom;
use super::feed::{KernelLog, MapLog};
use super::host::ImageUnits;
use super::make::{self, Ask, SparseRecord};
use super::pool;
use super::units::{self, LevelGeom, LevelMask};
use super::{Part, Residency, SparseId};
use crate::gpu::native_frame::compute::GuestRange;
use crate::gpu::native_frame::images::{Io, NativeImages, Plan, ctx, is_compressed, name};
use ash::vk;

/// A sparse image made by [`NativeImages::sparse_try`].
pub(in crate::gpu::native_frame::images) struct SparseMade {
    pub image: vk::Image,
    pub id: SparseId,
    /// Which levels of which layers hold memory, for the upload.
    pub mask: LevelMask,
}

/// What the creation rule decided for an image.
pub(in crate::gpu::native_frame::images) enum Made {
    /// No non-resident byte: made as it always was.
    Plain,
    /// Made sparse (route B).
    Sparse(SparseMade),
    /// Made dense under the named fallback (route C): one of `dense::FALLBACKS`.
    Dense(&'static str),
}

impl NativeImages {
    /// Makes the image of `ci` sparse when the rule says so; else the named dense route or the plain path (the caller makes the dense image from the same
    /// `ci`). The returned image has no memory yet: its resident units' binds are queued, not done (every batch not yet submitted waits the bind's
    /// semaphore value, `Spine::queue_bind`, so the frame's uses run after it).
    pub(in crate::gpu::native_frame::images) fn sparse_try(&mut self, io: &mut Io<'_>, p: &Plan, ci: &vk::ImageCreateInfo<'_>, aspect: vk::ImageAspectFlags) -> Made {
        let Ok(layout) = p.layout.as_ref() else { return Made::Plain };
        if layout.slice_size == 0 {
            return Made::Plain;
        }
        let whole = GuestRange { base: p.base, len: layout.slice_size.saturating_mul(p.layers as u64) };
        // The generation the feed follows from: read before the spans are asked, so a change after it is applied by the feed's next poll.
        let generation = KernelLog.generation();
        let spans = io.arena.non_resident_spans(whole);
        if spans.is_empty() {
            return Made::Plain;
        }
        // From here the image has bytes the game has not mapped: sparse, or a named dense route.
        let ask = Ask { format: p.format, usage: ci.usage, flags: make::sparse_flags(ci.flags), volume: p.volume, width: p.width, height: p.height, layers: p.layers, levels: p.levels };
        let offer = super::dense::device_offer();
        let attached = self.sparse.attached();
        match make::verdict(true, attached, layout.thick.is_some(), &offer, &ask, &mut self.sparse.probe()) {
            make::Verdict::Sparse => {}
            make::Verdict::Dense(n) => return self.sparse_dense(n),
            make::Verdict::Plain => return Made::Plain,
        }
        let Some(host) = self.sparse.host.clone() else { return self.sparse_dense(name::PRT_SPARSE_UNSUPPORTED) };
        let c = ctx();
        // The queue that binds may be in a family of its own (a device whose graphics family lacks `VK_QUEUE_SPARSE_BINDING_BIT`, prtb8queue): then the
        // image is `CONCURRENT` over the families in use and that one (`imagelife::sparse_sharing_families`); otherwise it is made as the dense image is.
        let mut in_use = vec![c.queue_family];
        if self.live_retire {
            in_use.extend(c.compute.as_ref().map(|k| k.family));
        }
        let sharing = crate::gpu::native_frame::imagelife::sparse_sharing_families(&in_use, offer.queue_family);
        let sci = (*ci).flags(ask.flags);
        let sci = match &sharing {
            Some(f) => sci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(f),
            None => sci,
        };
        let image = match unsafe { c.device.create_image(&sci, None) } {
            Ok(i) => i,
            Err(e) => {
                crate::warn!("native images: sparse vkCreateImage {:?} {}x{} lv{} x{}: {e}", p.format, p.width, p.height, p.levels, p.layers);
                return self.sparse_dense(name::PRT_SPARSE_FORMAT_UNSUPPORTED);
            }
        };
        let fail = |this: &mut NativeImages, why: &'static str| -> Made {
            unsafe { c.device.destroy_image(image, None) };
            this.sparse_dense(why)
        };
        let reqs = unsafe { c.device.get_image_sparse_memory_requirements(image) };
        let props = match self.sparse.probe().entries(&ask) {
            Ok(p) => p,
            Err(n) => return fail(self, n),
        };
        let fs = match make::pick_requirements(&reqs, aspect, &props) {
            Ok(f) => f,
            Err(n) => return fail(self, n),
        };
        let mem = unsafe { c.device.get_image_memory_requirements(image) };
        let mut units = match units::units_of(layout, p.base, p.layers, p.levels, &spans, &fs) {
            Ok(u) => u,
            Err(n) => return fail(self, n),
        };
        if let Some(old) = self.sparse.carry.take() {
            make::carry_units(&mut units, &old);
        }
        let types: Vec<vk::MemoryPropertyFlags> = c.mem_props.memory_types[..c.mem_props.memory_type_count as usize].iter().map(|t| t.property_flags).collect();
        let Some(memory_type) = pool::pick_memory_type(mem.memory_type_bits, &types) else { return fail(self, name::PRT_PAGE_POOL_FULL) };
        let geom = LevelGeom::of(layout);
        let (compressed, block_mode) = (is_compressed(p.format), units::block_mode(layout, &fs));
        let place = |part| units::place_of(part, &fs, &geom, mem.alignment, compressed, block_mode);
        let parts = make::initial_parts(&units, &place);
        let id = self.sparse.next_id();
        {
            let mut h = host.lock();
            h.register(id, image, ImageGeom { levels: geom.clone(), mip_levels: p.levels, array_layers: p.layers, aspect: aspect.as_raw(), fs, block_bytes: mem.alignment, memory_type, compressed, block_mode });
            if let Err(n) = h.set_residency(image, &parts) {
                let _ = h.release(id, image);
                drop(h);
                return fail(self, n);
            }
        }
        let mask = LevelMask::of(&units, p.layers, p.levels, &fs);
        debug_assert!(units.iter().any(|u| u.1 == Residency::Resident) || parts.is_empty());
        // The change feed follows the image: the game's map and unmap calls become its binds (`feed`).
        if let Some(lane) = &self.sparse.lane {
            let map = Box::new(ImageUnits { layout: layout.clone(), base: p.base, layers: p.layers, levels: p.levels, fs });
            lane.with(|feed, _| feed.register(id, image, p.base, p.base + whole.len, map, units.clone(), generation));
        }
        self.sparse.insert(id, SparseRecord { image, fs, block_bytes: mem.alignment, memory_type_bits: mem.memory_type_bits, levels: p.levels, layers: p.layers, compressed, block_mode, geom, units, mask: mask.clone(), view: p.view });
        Made::Sparse(SparseMade { image, id, mask })
    }

    /// The named dense route of an image with non-resident bytes: counted once for the image.
    fn sparse_dense(&mut self, why: &'static str) -> Made {
        self.sparse.note(why);
        Made::Dense(why)
    }

    /// A sparse image the build made and then could not fill: its binds are unbound and its pages go back to the pool; the image is destroyed at once when it
    /// holds nothing, else once the bind timeline has passed its unbinds (a bind that names a destroyed image is invalid), `sparse_reap_discards`.
    pub(in crate::gpu::native_frame::images) fn sparse_discard(&mut self, m: &SparseMade) {
        self.sparse_forget_follow(m.id);
        self.sparse.take(m.id);
        let v = match self.sparse.host.clone() {
            Some(host) => host.lock().release(m.id, m.image).unwrap_or(0),
            None => 0,
        };
        if v == 0 {
            unsafe { ctx().device.destroy_image(m.image, None) };
        } else {
            self.sparse.discarded.push((m.image, v));
        }
    }

    /// Destroys the discarded images whose unbinds the bind timeline has passed. Cost: nothing when none waits.
    pub(in crate::gpu::native_frame::images) fn sparse_reap_discards(&mut self) {
        if self.sparse.discarded.is_empty() {
            return;
        }
        let done = self.sparse.host.as_ref().map_or(u64::MAX, |h| h.lock().bind_done());
        let c = ctx();
        self.sparse.discarded.retain(|&(image, v)| {
            if v > done {
                return true;
            }
            unsafe { c.device.destroy_image(image, None) };
            false
        });
    }

    /// The feed stops following sparse image `id`.
    fn sparse_forget_follow(&self, id: SparseId) {
        if let Some(lane) = &self.sparse.lane {
            lane.with(|feed, _| feed.unregister(id));
        }
    }

    /// The images the store buries are no longer followed by the change feed (a sparse image's units, a dense image's layers). Cost: nothing for a plain image.
    pub(in crate::gpu::native_frame::images) fn sparse_unfollow(&self, e: &super::super::Entry) {
        if let Some(id) = e.sparse {
            self.sparse_forget_follow(id);
        }
        if let (Some(d), Some(lane)) = (&e.dense, &self.sparse.lane) {
            let base = d.base;
            lane.with(|feed, _| feed.unregister_dense(base));
        }
    }

    /// An image the store retires for good (the reaper's batch): its resident units are unbound and their pages go back to the pool once the unbind has
    /// passed, and the image waits for that value before it is destroyed (`hand_off`). Called when no submission can use the image any more (the retire gate
    /// has passed); a plain image does nothing (one `Option` test). Cost: one bind change set for a sparse image.
    pub(in crate::gpu::native_frame::images) fn sparse_release_of(&mut self, image: vk::Image, sparse: Option<SparseId>) {
        let Some(id) = sparse else { return };
        self.sparse.take(id);
        if let Some(host) = self.sparse.host.clone() {
            match host.lock().release(id, image) {
                Ok(0) => {}
                Ok(v) => {
                    self.sparse.retiring.insert(image, v);
                }
                Err(n) => crate::warn!("native images: sparse release of an image: {n}"),
            }
        }
    }

    /// The units of the sparse image `id`, for a larger or reshaped image made over it to carry (`make::carry_units`): the state its binds are in.
    pub(in crate::gpu::native_frame::images) fn sparse_units_of(&self, id: Option<SparseId>) -> Option<Vec<(Part, Residency)>> {
        self.sparse.record(id?).map(|r| r.units.clone())
    }

    /// Whether a retired image still waits for its unbind (the bind timeline has not passed the value its unbinds were queued at): it is not destroyed yet.
    pub(in crate::gpu::native_frame::images) fn sparse_unbind_pending(&mut self, image: vk::Image) -> bool {
        let Some(&v) = self.sparse.retiring.get(&image) else { return false };
        let done = self.sparse.host.as_ref().map_or(u64::MAX, |h| h.lock().bind_done());
        if done >= v {
            self.sparse.retiring.remove(&image);
            return false;
        }
        true
    }
}
