//! The routes to an image that reach `refill.rs` with no T# the CPU decoded (R18 step 4: every image bind route reaches the refill check,
//! and what cannot be refilled is refused before the rendering instance).
//!
//! 1. A stencil plane. The plane of a depth image is no cell: its aspect is not refilled from a buffer (Vulkan, "Copying Data Between
//!    Buffers and Images": a depth/stencil image takes `VK_IMAGE_ASPECT_STENCIL_BIT` one aspect at a time, and the engine has no such copy
//!    of a stencil plane that is not a proven whole-plane fill, `stencil_plane_in_image`). A recorded write over the plane's memory is
//!    marked here (`Refill::stencil`), a group that reads the plane ends at the next draw that would join it (`refill_owed`), and the
//!    resolve of the new group decides the plane as it always did (`stencil_surface`: served, or refused as `image_plane_buffer_write`),
//!    before any rendering instance begins. Cost: a pass over the depth images with a stencil plane (a few) per recorded write, one set
//!    lookup per stencil use of a joining draw while a plane is marked.
//!
//! 2. A descriptor a shader wrote. The device picks the image slot of the bindless table at run time, so the CPU knows no T# and no cell: any
//!    image a slot views may be read. A command with such a descriptor serves, before it, every cell a write left owed in any slot's view
//!    (the same `refill_view`, outside any rendering instance), or is refused by the name of what cannot be given (the stencil plane of a
//!    slot's view by `image_plane_buffer_write`). The group notes `RefillUse::Slots` with the marks' epoch; a later draw that would join
//!    asks only when a write marked something since (`refill_slots_owed`: the table is walked once per epoch, the answer kept). Cost: nothing
//!    while no cell and no plane is marked (one emptiness test); else one lock of the table and one pass over its slots per group that has such
//!    a descriptor, and one pass per mark epoch for the joins of that group.

use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::bindless::ViewInfo;
use std::collections::HashSet;

/// The views of the slots of the bindless table (every image a descriptor a shader wrote can name); none when the process has no table.
fn bindless_views() -> Vec<ViewInfo> {
    bindless::existing().map(|t| t.slot_views().into_iter().map(|(_, v)| v).collect()).unwrap_or_default()
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// A recorded write `r` over the memory of a stencil plane a depth image holds: the plane is marked. True when one was.
    pub(in crate::gpu::native_frame::images) fn refill_mark_stencil(&mut self, r: GuestRange) -> bool {
        if self.depth_bindings.stencil_of.is_empty() {
            return false;
        }
        let end = r.base.saturating_add(r.len);
        let hit: Vec<u64> = self.depth_bindings
            .stencil_of
            .iter()
            .filter(|&(plane, depth)| self.active.surfaces.get(depth).and_then(|e| e.stencil).is_some_and(|(b, l)| b == *plane && b < end && r.base < b.saturating_add(l)))
            .map(|(plane, _)| *plane)
            .collect();
        let any = !hit.is_empty();
        self.refills.refill.stencil.extend(hit);
        any
    }

    /// Whether a use of the view `v` of a bindless slot owes a refill: a marked cell of its levels and layers, or its stencil plane marked.
    fn refill_slot_owed(&self, v: &ViewInfo) -> bool {
        if v.aspect == vk::ImageAspectFlags::STENCIL.as_raw() {
            return self.active.surfaces.get(&v.base).is_none_or(|e| e.image != v.image || e.stencil.is_none_or(|(plane, _)| self.refills.refill.stencil.contains(&plane)))
                || self.stencil_debt(v.base);
        }
        let hi = v.levels.0.saturating_add(v.levels.1.max(1) - 1);
        self.refill_view_owed(v.base, (v.levels.0, hi), v.layers)
    }

    /// See [`ImageStore::refill_for_slots`]. Cost: see the module text.
    pub(in crate::gpu::native_frame::images) fn refill_for_slots(&mut self, io: &mut Io<'_>) -> Result<(), &'static str> {
        if self.refills.refill.is_idle() {
            if let Some(w) = self.refills.refill.watch.as_mut() {
                w.push(RefillUse::Slots { epoch: self.refills.refill.epoch });
            }
            return Ok(());
        }
        self.refill_for_views(io, &bindless_views())
    }

    /// The slot refills in the native order (`refill_for_views`: each view's plane check, then its plan, stopping at the first refusal).
    /// The first refusal is the native stop; a later view's refusals are research lines (`NativeStop`).
    pub(in crate::gpu::native_frame::images) fn observe_slot_refills(&self, arena: &dyn Arena, evidence: &mut crate::gpu::native_frame::issue::allwhy::Evidence) {
        if self.refills.refill.is_idle() {
            return;
        }
        let mut stop = crate::gpu::native_frame::issue::allwhy::NativeStop::default();
        let mut seen = HashSet::new();
        for v in bindless_views() {
            if !seen.insert((v.image, v.base, v.levels, v.layers, v.aspect)) {
                continue;
            }
            match self.refill_check_plane(arena, &v) {
                Ok(Some(_)) => continue,
                Ok(None) => {
                    let hi = v.levels.0.saturating_add(v.levels.1.max(1) - 1);
                    stop.nested(evidence, |evidence| self.observe_refill_view(arena, v.base, (v.levels.0, hi), v.layers, false, evidence));
                }
                // The act copies a never-held stencil plane's bytes in first (`serve_never_held_stencil`): the survey agrees.
                Err(name) if name == name::IMAGE_PLANE_BUFFER_WRITE && v.aspect == vk::ImageAspectFlags::STENCIL.as_raw()
                    && self.serves_never_held_stencil(arena, v.base) => continue,
                Err(name) => stop.refuse(evidence, name, Some(format!("refill_slot:{:#x}", v.base))),
            }
        }
    }

    fn refill_check_plane(&self, arena: &dyn Arena, v: &ViewInfo) -> Result<Option<u64>, &'static str> {
        let e = self.active.surfaces.get(&v.base);
        if v.aspect == vk::ImageAspectFlags::STENCIL.as_raw() {
            let e = e.ok_or(name::TARGET_STENCIL_LAYOUT_CHANGED)?;
            return e.check_stencil_read(arena, v.image, v.levels, v.layers).map(Some);
        }
        if v.aspect == vk::ImageAspectFlags::DEPTH.as_raw() {
            e.ok_or(name::TARGET_DEPTH_LAYOUT_CHANGED)?.checked_plane(DsPlane::Depth, v.image, v.levels, v.layers)?;
        }
        Ok(None)
    }

    /// Test: whether any of `views` owes a refill.
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn refill_views_owed_for_test(&self, views: &[ViewInfo]) -> bool {
        views.iter().any(|v| self.refill_slot_owed(v))
    }

    /// [`NativeImages::refill_for_slots`] over the views `views` (the slots' views; a test gives its own).
    pub(in crate::gpu::native_frame::images) fn refill_for_views(&mut self, io: &mut Io<'_>, views: &[ViewInfo]) -> Result<(), &'static str> {
        let mut seen = HashSet::new();
        let mut plans = Vec::new();
        let mut served_stencil = Vec::new();
        for v in views {
            if !seen.insert((v.image, v.base, v.levels, v.layers, v.aspect)) {
                continue;
            }
            if v.aspect == vk::ImageAspectFlags::STENCIL.as_raw() {
                // The stencil layers other surfaces' writes left (ALIAS-09b) are filled before the view is read.
                self.stencil_refill(io, v.base)?;
            }
            let mut checked = self.refill_check_plane(io.arena, v);
            // A buffer write over a stencil plane that nothing ever wrote is the arena's to give: copied into the aspect first (`heldstencil.rs`).
            if checked == Err(name::IMAGE_PLANE_BUFFER_WRITE) && v.aspect == vk::ImageAspectFlags::STENCIL.as_raw() && self.serve_never_held_stencil(io, v.base)? {
                checked = self.refill_check_plane(io.arena, v);
            }
            if let Some(base) = checked? {
                served_stencil.push(base);
                continue;
            }
            if self.refill_will_serve(v.base) {
                let hi = v.levels.0.saturating_add(v.levels.1.max(1) - 1);
                if let Some(plan) = self.refill_plan_at(io.arena, v.base, (v.levels.0, hi), v.layers, self.transfer_caps(), &crate::gpu::native_frame::images::gpudetile::available, false, Some(&*io.rec))? {
                    plans.push((v.base, plan));
                }
            }
        }
        for (base, plan) in plans {
            self.refill_run(io, base, plan)?;
        }
        for base in served_stencil {
            self.refills.refill.stencil.remove(&base);
        }
        if let Some(w) = self.refills.refill.watch.as_mut() {
            w.push(RefillUse::Slots { epoch: self.refills.refill.epoch });
        }
        Ok(())
    }

    /// Whether a write since the group's resolve (at `epoch`) left a cell or a plane owed in the view of some slot of the bindless table.
    /// Cost: one comparison when nothing was marked since; else one walk of the table per epoch (the answer is kept).
    pub(in crate::gpu::native_frame::images) fn refill_slots_owed(&self, epoch: u64) -> bool {
        self.refill_slots_owed_of(epoch, &bindless_views)
    }

    pub(in crate::gpu::native_frame::images) fn refill_slots_owed_of(&self, epoch: u64, views: &dyn Fn() -> Vec<ViewInfo>) -> bool {
        if self.refills.refill.epoch == epoch {
            return false;
        }
        if let Some((at, owed)) = self.refills.refill.slots.get() {
            if at == self.refills.refill.epoch {
                return owed;
            }
        }
        let owed = views().iter().any(|v| self.refill_slot_owed(v));
        self.refills.refill.slots.set(Some((self.refills.refill.epoch, owed)));
        owed
    }
}
