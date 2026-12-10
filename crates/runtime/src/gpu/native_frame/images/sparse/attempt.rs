//! The sparse creation path of `NativeImages::build` (DRAFT-B, piece prtb2make): decide, make the image, read its sparse requirements, form its
//! units, take pages for the resident ones and queue the initial binds. See `make.rs` for the sources.
//!
//! The rule: an image is sparse exactly when its guest span holds non-resident bytes (`Arena::non_resident_spans` is not empty), the device offers
//! sparse images for its format, usage and flags (`make::check_offer`), the binder and the page pool are attached, its layout names the bytes of its
//! levels, and its units can be bound as they are (`units::units_of`). Any other image is made as before. A reason that sends an image the dense route
//! is counted by name ([`make::State::notes`]); the image is then made by the unchanged dense path, whole, and a read of it is never refused here.
//!
//! Per-frame cost: one `non_resident_spans` call per image made (a binary search when nothing is non-resident). The rest only for a sparse image,
//! once at its creation.

use super::make::{self, Ask};
use super::units::{self, LevelGeom, LevelMask};
use super::{Residency, SparseId};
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

impl NativeImages {
    /// Makes the image of `ci` sparse when the rule says so, else None (and the caller makes the dense image from the same `ci`). The returned image
    /// has no memory yet: its resident units' binds are queued, not done (they are ordered before the frame's uses by the bind's semaphore value, held in the record).
    pub(in crate::gpu::native_frame::images) fn sparse_try(&mut self, io: &mut Io<'_>, p: &Plan, ci: &vk::ImageCreateInfo<'_>, aspect: vk::ImageAspectFlags) -> Option<SparseMade> {
        let layout = p.layout.as_ref().ok()?;
        if layout.slice_size == 0 {
            return None;
        }
        let whole = GuestRange { base: p.base, len: layout.slice_size.saturating_mul(p.layers as u64) };
        let spans = io.arena.non_resident_spans(whole);
        if spans.is_empty() {
            return None;
        }
        // From here the image has bytes the game has not mapped: sparse, or a named dense route.
        let ask = Ask { format: p.format, usage: ci.usage, flags: make::sparse_flags(ci.flags), volume: p.volume, width: p.width, height: p.height, layers: p.layers, levels: p.levels };
        let offer = self.sparse.offer;
        let attached = self.sparse.attached();
        match make::verdict(true, attached, layout.thick.is_some(), &offer, &ask, &mut self.sparse.probe()) {
            make::Verdict::Sparse => {}
            make::Verdict::Dense(n) => {
                self.sparse.note(n);
                return None;
            }
            make::Verdict::Plain => return None,
        }
        let c = ctx();
        let sci = (*ci).flags(ask.flags);
        let image = match unsafe { c.device.create_image(&sci, None) } {
            Ok(i) => i,
            Err(e) => {
                crate::warn!("native images: sparse vkCreateImage {:?} {}x{} lv{} x{}: {e}", p.format, p.width, p.height, p.levels, p.layers);
                self.sparse.note(name::PRT_SPARSE_FORMAT_UNSUPPORTED);
                return None;
            }
        };
        let fail = |this: &mut NativeImages, why: &'static str| -> Option<SparseMade> {
            unsafe { c.device.destroy_image(image, None) };
            this.sparse.note(why);
            None
        };
        let reqs = unsafe { c.device.get_image_sparse_memory_requirements(image) };
        let fs = match make::pick_requirements(&reqs, aspect) {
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
        let geom = LevelGeom::of(layout);
        let (compressed, block_mode) = (is_compressed(p.format), units::block_mode(layout, &fs));
        let place = |part| units::place_of(part, &fs, &geom, mem.alignment, compressed, block_mode);
        let Some(pool) = self.sparse.pages.as_mut() else { return fail(self, name::PRT_SPARSE_UNSUPPORTED) };
        let (list, pages) = match make::initial_binds(&units, &place, mem.alignment, mem.memory_type_bits, pool.as_mut()) {
            Ok(r) => r,
            Err(n) => return fail(self, n),
        };
        let bind_value = match (list.is_empty(), self.sparse.binds.as_mut()) {
            (false, Some(b)) => b.queue(image, list),
            _ => 0,
        };
        let mask = LevelMask::of(&units, p.layers, p.levels, &fs);
        debug_assert!(units.iter().any(|u| u.1 == Residency::Resident) || pages.is_empty());
        let id = self.sparse.insert(make::SparseRecord { image, fs, block_bytes: mem.alignment, memory_type_bits: mem.memory_type_bits, levels: p.levels, layers: p.layers, compressed, block_mode, geom, units, mask: mask.clone(), pages, bind_value });
        Some(SparseMade { image, id, mask })
    }

    /// A sparse image the build made and then could not fill: destroyed, its pages given back to the pool.
    pub(in crate::gpu::native_frame::images) fn sparse_discard(&mut self, m: &SparseMade) {
        unsafe { ctx().device.destroy_image(m.image, None) };
        self.sparse.release(m.id);
    }

    /// An image the store retires for good (the reaper's batch): its pages go back to the pool. Called when no submission can use the image any
    /// more (the retire gate has passed), before the image is destroyed; a plain image does nothing (one `Option` test). Cost: one map removal.
    pub(in crate::gpu::native_frame::images) fn sparse_release_of(&mut self, sparse: Option<SparseId>) {
        if let Some(id) = sparse {
            self.sparse.release(id);
        }
    }

    /// The units of the sparse image `id`, for a larger or reshaped image made over it to carry (`make::carry_units`): the state its binds are in.
    pub(in crate::gpu::native_frame::images) fn sparse_units_of(&self, id: Option<SparseId>) -> Option<Vec<(super::Part, Residency)>> {
        self.sparse.record(id?).map(|r| r.units.clone())
    }
}
