//! The sparse creation path of `NativeImages::build` (DRAFT-B, pieces prtb2make and prtb7join): decide, make the image, read its sparse requirements, form
//! its units, have the binder take pages for the resident ones and queue the initial binds, and let the change feed follow the image.
//!
//! The rule ([`prt_case`], prtb7join gate gaps 1 and 2): an image is a PRT image exactly when its guest span holds non-resident bytes now
//! (`Arena::non_resident_spans` is not empty) or can hold them later, because the span lies in a PRT aperture the game may unmap from
//! (`Arena::prt_region`: only the pages of an aperture can be non-resident, `feed::live_non_resident_spans`, so an image over none can never gain
//! a non-resident byte). A PRT image is sparse when the device offers sparse images for its format, usage and flags (`Ctx::sparse` and the format's
//! own entry, `make::check_offer`), the binder is attached, its layout names the bytes of its levels, and its units can be bound as they are
//! (`units::units_of`); an image fully resident at creation gets all its units resident, and the change feed (route B) or the dense route's events
//! (route C) follow its later unmaps. Any other image is made as before. A reason that sends a PRT image to the dense route (route C, `dense.rs`) is
//! a named fallback ([`Made::Dense`]): counted by name ([`make::State::notes`]) and noted once per image, the image is then made by the unchanged
//! dense path, whole, and a read of it is never refused here.
//!
//! The plain cases, each named or proven empty:
//! - the layout is unavailable (`Plan::layout` is a refusal) and the image's first byte lies in a PRT aperture: [`name::PRT_LAYOUT_UNAVAILABLE`],
//!   counted once for the image. No span can be formed without a layout, so the image is made by the plain path, its contents hole is the layout's own
//!   refusal, and the game's map changes under it are not followed. Outside every aperture the image cannot be a PRT image: plain, no name.
//! - the layout's slice has no byte (`slice_size` 0): an empty range holds no byte (`Arena::non_resident_spans` of one is empty for every arena), so
//!   no byte of the image can be non-resident or become so; plain, nothing to name.
//! - an aperture set after the image was made does not reach it: the image was outside every aperture when the rule asked, and a page outside every
//!   aperture is no PRT page (`ps5::PRT_APERTURES`: "an unmapped page inside an aperture is non-resident"). A title sets its apertures before it
//!   makes textures; the rule asks the apertures as they are at the image's creation.
//!
//! Per-frame cost: per image made, one `non_resident_spans` call (a binary search when nothing is non-resident) and, when none is, one
//! `prt_region` test (one lock of the three-entry aperture table; none for an image with a non-resident byte; false at once on a replay). The rest only
//! for a sparse image, once at its creation: one sparse requirements query, one walk of the spans, one bind change set (pages taken from the pool,
//! binds queued, no wait), one lane registration. Per draw, per dispatch and per submission: nothing.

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

/// What the creation rule says of an image before the device is asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum Case {
    /// Not a PRT image: made as it always was, nothing counted.
    Plain,
    /// Made as it always was, and counted under the name (a PRT image the rule cannot form units for).
    PlainNamed(&'static str),
    /// A PRT image (non-resident bytes now or later): sparse, or a named dense route.
    Prt,
}

/// The creation rule (pure). `slice`: the layout's `slice_size`, None when the layout is unavailable. `has_spans`: the span holds a non-resident byte
/// now (asked only for a layout with bytes). `region`: whether the image's span meets a PRT aperture (asked only when the answer decides: no byte is
/// non-resident now, or the layout is unavailable).
pub(in crate::gpu::native_frame::images) fn prt_case(slice: Option<u64>, has_spans: bool, region: &dyn Fn() -> bool) -> Case {
    match slice {
        None if region() => Case::PlainNamed(name::PRT_LAYOUT_UNAVAILABLE),
        None | Some(0) => Case::Plain,
        Some(_) if has_spans || region() => Case::Prt,
        Some(_) => Case::Plain,
    }
}

impl NativeImages {
    /// Makes the image of `ci` sparse when the rule says so; else the named dense route or the plain path (the caller makes the dense image from the same
    /// `ci`). The returned image has no memory yet: its resident units' binds are queued, not done (every batch not yet submitted waits the bind's
    /// semaphore value, `Spine::queue_bind`, so the frame's uses run after it).
    pub(in crate::gpu::native_frame::images) fn sparse_try(&mut self, io: &mut Io<'_>, p: &Plan, ci: &vk::ImageCreateInfo<'_>, aspect: vk::ImageAspectFlags) -> Made {
        let slice = p.layout.as_ref().ok().map(|l| l.slice_size);
        // The bytes the image's span covers: the layout's, else the extent a layout refusal still names, else its first byte.
        let whole = GuestRange { base: p.base, len: slice.or(p.slice_extent).unwrap_or(1).saturating_mul(p.layers as u64) };
        // The generation the feed follows from: read before the spans are asked, so a change after it is applied by the feed's next poll.
        let generation = KernelLog.generation();
        let spans = if slice.is_some_and(|s| s > 0) { io.arena.non_resident_spans(whole) } else { Vec::new() };
        match prt_case(slice, !spans.is_empty(), &|| io.arena.prt_region(whole)) {
            Case::Plain => return Made::Plain,
            Case::PlainNamed(n) => {
                self.sparse.note(n);
                self.fill_line(format!("{n}: surface {:#x} {:?} {}x{} lv{} x{} made plain, its layout is unavailable and it lies in a PRT aperture", p.base, p.format, p.width, p.height, p.levels, p.layers));
                return Made::Plain;
            }
            Case::Prt => {}
        }
        let Ok(layout) = p.layout.as_ref() else { return Made::Plain };
        // From here the image has bytes the game has not mapped, or may unmap: sparse, or a named dense route.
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
        let sci = (*ci).flags(ask.flags);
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
