//! The routes to an image that reach `refill.rs` with no T# the CPU decoded (R18 step 4: every image bind route reaches the refill check,
//! and what cannot be refilled is refused before the rendering instance).
//!
//! 1. A stencil plane. The plane of a depth image is no cell: its aspect is not refilled from a buffer (Vulkan, "Copying Data Between
//!    Buffers and Images": a depth/stencil image takes `VK_IMAGE_ASPECT_STENCIL_BIT` one aspect at a time, and the engine has no such copy
//!    of a stencil plane that is not a proven whole-plane fill, `stencil_plane_in_image`; the carry copy of a plane whose every layer a buffer write
//!    overwrote after the image's last write is `serve_newer_slot_stencil`). A recorded write over the plane's memory is
//!    marked here (`Refill::stencil`), a group that reads the plane ends at the next draw that would join it (`refill_owed`), and the
//!    resolve of the new group decides the plane as it always did (`stencil_surface`: served, or refused as `image_plane_buffer_write`),
//!    before any rendering instance begins. Cost: a pass over the depth images with a stencil plane (a few) per recorded write, one set
//!    lookup per stencil use of a joining draw while a plane is marked.
//!
//! 2. A descriptor a shader wrote. The device picks the image slot of the bindless table at run time, so the CPU knows no T# and no cell: any
//!    image a slot views may be read. A command with such a descriptor serves, before it, every cell a write left owed in any slot's view
//!    (the same `refill_view`, outside any rendering instance), or is refused by the name of what cannot be given (the stencil plane of a
//!    slot's view by `image_plane_buffer_write`). Under G487 carry (N21-DC) a view that cannot be refilled is counted for that view only and the dispatch
//!    runs (`refill_for_views`), a compressed image's owed cells are kept as held and counted (`refill_keep_compressed`), and a stencil plane the image
//!    wrote and a later buffer write overwrote whole is copied into its aspect (`serve_newer_slot_stencil`). The group notes `RefillUse::Slots` with the marks' epoch; a later draw that would join
//!    asks only when a write marked something since (`refill_slots_owed`: the table is walked once per epoch, the answer kept). Cost: nothing
//!    while no cell and no plane is marked (one emptiness test); else one lock of the table and one pass over its slots per group that has such
//!    a descriptor, and one pass per mark epoch for the joins of that group.

use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::bindless::ViewInfo;
use std::collections::HashSet;

/// G487 carry census name (unit N21-DC, L5): a bindless slot's view that could not be refilled, counted for that view only (`refill_for_views`). Noted as
/// `stand_in:slot_view_refill_owed` beside the reason it names.
pub(super) const SLOT_VIEW_OWED: &str = "slot_view_refill_owed";

/// What one view of the bindless table asks of the refill (`refill_slot_step`): nothing, its stencil plane (served or checked, to be unmarked), or a cell plan.
enum SlotStep {
    Done,
    Stencil(u64),
    Plan(u64, super::Plan),
}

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
    ///
    /// Under G487 carry (unit N21-DC, fixlist L5): a view that cannot be refilled is counted for that view only (`stand_in:slot_view_refill_owed` beside the
    /// reason) and the dispatch runs; the view's image keeps what it holds, as a Vulkan image does when its memory was written through another alias (Vulkan,
    /// "Memory Aliasing"). The device picks the slot at run time, so one bad slot of the table is no reason to refuse the others' reads. The recording of the
    /// plans that were made (`refill_run`) keeps its refusal (a failed recording is the device's, not a view's). Strict replays and every non-carry store stop at
    /// the first refusal, as before. Cost: nothing more than before per view; one note per counted view.
    pub(in crate::gpu::native_frame::images) fn refill_for_views(&mut self, io: &mut Io<'_>, views: &[ViewInfo]) -> Result<(), &'static str> {
        let carry = self.carrying();
        let mut seen = HashSet::new();
        let mut plans = Vec::new();
        let mut served_stencil = Vec::new();
        for v in views {
            if !seen.insert((v.image, v.base, v.levels, v.layers, v.aspect)) {
                continue;
            }
            match self.refill_slot_step(io, v) {
                Ok(SlotStep::Stencil(base)) => served_stencil.push(base),
                Ok(SlotStep::Plan(base, plan)) => plans.push((base, plan)),
                Ok(SlotStep::Done) => {}
                Err(why) if carry => self.stand_note(SLOT_VIEW_OWED, v.base, why),
                Err(why) => return Err(why),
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

    /// One view of `refill_for_views`: its stencil plane served or checked, else its cell plan. Err: the name of what this view cannot be given.
    fn refill_slot_step(&mut self, io: &mut Io<'_>, v: &ViewInfo) -> Result<SlotStep, &'static str> {
        let stencil = v.aspect == vk::ImageAspectFlags::STENCIL.as_raw();
        if stencil {
            // The stencil layers other surfaces' writes left (ALIAS-09b) are filled before the view is read.
            self.stencil_refill(io, v.base)?;
        }
        let mut checked = self.refill_check_plane(io.arena, v);
        // A buffer write over a stencil plane that nothing ever wrote is the arena's to give: copied into the aspect first (`heldstencil.rs`). A plane the
        // image did write, and a buffer write came after every one of its layers' writes, is the same copy under carry (`serve_newer_slot_stencil`).
        if checked == Err(name::IMAGE_PLANE_BUFFER_WRITE) && stencil && (self.serve_never_held_stencil(io, v.base)? || self.serve_newer_slot_stencil(io, v.base)?) {
            checked = self.refill_check_plane(io.arena, v);
        }
        if let Some(base) = checked? {
            return Ok(SlotStep::Stencil(base));
        }
        if !self.refill_will_serve(v.base) {
            return Ok(SlotStep::Done);
        }
        let hi = v.levels.0.saturating_add(v.levels.1.max(1) - 1);
        let planned = match self.refill_plan_at(io.arena, v.base, (v.levels.0, hi), v.layers, self.transfer_caps(), &crate::gpu::native_frame::images::gpudetile::available, false, Some(&*io.rec)) {
            // The owed cells of a compressed image are kept as the image holds them and counted (`refill_keep_compressed`).
            Err(why) if why == name::IMAGE_GUEST_BYTES_COMPRESSED && self.carrying() => {
                self.refill_keep_compressed(v.base, (v.levels.0, hi), v.layers);
                None
            }
            other => other?,
        };
        Ok(planned.map_or(SlotStep::Done, |plan| SlotStep::Plan(v.base, plan)))
    }

    /// Fixlist L13c, under carry only: the stencil plane of the depth image at `base` is the image's own (a draw or a clear wrote its aspect), and a buffer write
    /// came after the image's last write of every layer (`gpu_written_newer` of each layer's range against the layer's stamp), so the arena holds the memory's
    /// newest bytes of the whole plane and the image's aspect holds older ones. The plane's bytes are copied into the STENCIL aspect (`vkCmdCopyBufferToImage`,
    /// aspect STENCIL: the device detile kernel for memory the GPU wrote, the CPU for the rest, `refill_record`; Vulkan "Buffer and Image Addressing": S8_UINT is
    /// one tightly packed byte a texel), the same copy as `serve_never_held_stencil` and `carry_stencil_plane` make. Ok(true): served, the caller checks again.
    /// Ok(false): not this case (carry off, no stencil plane, more than one sample, no layout or memory the carry plan can give, or a layer whose newest bytes are
    /// not known to be the arena's), nothing recorded; the view is then counted by the caller. Cost: one plan and a range lookup per layer; a served plane is
    /// one detile and one copy of the plane, once per buffer write that came after the last copy.
    fn serve_newer_slot_stencil(&mut self, io: &mut Io<'_>, base: u64) -> Result<bool, &'static str> {
        if !self.carrying() {
            return Ok(false);
        }
        let Some(e) = self.active.surfaces.get(&base) else { return Ok(false) };
        if e.stencil.is_none() || !e.aspect.contains(vk::ImageAspectFlags::STENCIL) || e.samples > 1 || e.incomplete {
            return Ok(false);
        }
        let layers = e.layers;
        let Ok(plan) = self.carry_stencil_plan(io.arena, base) else { return Ok(false) };
        let slice = plan.layout.slice_size;
        for y in 0..layers {
            let abs = GuestRange { base: plan.base + u64::from(y) * slice, len: slice };
            let stamp = self.contents.ledger.latest_layer.get(&(base, y)).copied().unwrap_or(0);
            if !io.arena.gpu_written_newer(abs, stamp) {
                return Ok(false);
            }
        }
        let ownership_stamp = crate::gpu::native_frame::issue::arena::write_stamp();
        let stamp = io.arena.stencil_copy_stamp();
        let bytes = self.slot_stencil_copy(io, base, plan.base, &plan.layout)?;
        self.note_stencil_copy(base, stamp, ownership_stamp);
        self.refills.refill.stencil.remove(&plan.base);
        self.refills.refill.counts[2] += bytes;
        self.stand.epoch += 1;
        Ok(true)
    }

    /// The copy of `serve_newer_slot_stencil`: every layer of the plane detiled and copied into the STENCIL aspect, one use of the image and one buffer-to-image
    /// copy per source buffer (`refill_record`). Nothing is recorded before every layer's source is known. Returns the staged bytes.
    fn slot_stencil_copy(&mut self, io: &mut Io<'_>, base: u64, plane_base: u64, layout: &NativeLayout) -> Result<u64, &'static str> {
        let (image, aspect, layers) = {
            let e = &self.active.surfaces[&base];
            (e.image, e.aspect, e.layers)
        };
        let slice = layout.slice_size;
        let mut device: Vec<DeviceLayer> = Vec::new();
        let (mut staging, mut cpu_regions): (Vec<u8>, Vec<Region>) = (Vec::new(), Vec::new());
        for layer in 0..layers {
            let abs = GuestRange { base: plane_base + u64::from(layer) * slice, len: slice };
            if io.arena.gpu_written(abs) {
                if !crate::gpu::native_frame::gpudetile::available() {
                    return Err(name::IMAGE_GPU_DETILE_UNAVAILABLE);
                }
                device.push(device_layer(io.arena, plane_base, layout, None, layer)?);
            } else {
                let mut names = BTreeSet::new();
                let done = upload_layers_from(layer, plane_base, layer + 1, layout, None, io.arena, &mut names, &mut staging, &mut cpu_regions);
                if !done.contains(&layer) {
                    for n in names {
                        io.holes.hole(Hole { name: n, addr: plane_base, at: None, area: None, detail: None, span: None });
                    }
                    return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED);
                }
            }
        }
        self.refill_record(io, base, image, aspect, vk::ImageAspectFlags::STENCIL, DepthConv::Exact, device, staging, cpu_regions)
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

/// Tests of the carry rules of the slot refill (unit N21-DC, fixlist L5 and L13c). Not run by the lane (G484).
#[cfg(test)]
mod carry_slot_tests {
    use super::*;
    use super::super::carry_compressed_tests::{owed_compressed, Quiet, BASE};
    use crate::gpu::native_frame::issue::seam::fakes::NoteRecorder;

    fn view(base: u64, levels: (u32, u32), aspect: vk::ImageAspectFlags) -> ViewInfo {
        ViewInfo { image: vk::Image::null(), base, levels, layers: (0, 1), aspect: aspect.as_raw(), volume: false }
    }

    /// A table with one bad slot (a stencil view of an image the store no longer holds) and one good slot (the owed compressed cell). Strict stops at the first
    /// refusal and leaves the good slot's debt. Carry counts the bad slot for its view only (`stand_in:slot_view_refill_owed` beside the reason), keeps the good
    /// slot's compressed cell as held and counted, and the call is Ok so the dispatch runs.
    #[test]
    fn a_table_with_one_bad_slot_is_counted_for_that_view_and_the_dispatch_runs_under_carry() {
        let bad = view(BASE + 0x1000_0000, (0, 1), vk::ImageAspectFlags::STENCIL);
        let good = view(BASE, (1, 1), vk::ImageAspectFlags::COLOR);

        let (mut s, a) = owed_compressed(false);
        let (mut sink, mut rec) = (Quiet, NoteRecorder::default());
        assert_eq!(s.refill_for_views(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, &[bad, good]), Err(name::TARGET_STENCIL_LAYOUT_CHANGED));
        assert!(s.refills.refill.record(BASE).is_some(), "strict stops at the first refusal");
        assert!(s.take_stand_ins().is_empty());
        s.active.surfaces.clear();

        let (mut s, a) = owed_compressed(true);
        let (mut sink, mut rec) = (Quiet, NoteRecorder::default());
        assert_eq!(s.refill_for_views(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, &[bad, good]), Ok(()));
        assert!(rec.0.is_empty(), "{:?}", rec.0);
        assert!(s.refills.refill.record(BASE).is_none(), "the good slot's owed compressed cell was kept as held");
        let notes = s.take_stand_ins();
        assert!(notes.contains(&(format!("stand_in:{SLOT_VIEW_OWED}"), bad.base)), "{notes:?}");
        assert!(notes.contains(&(name::TARGET_STENCIL_LAYOUT_CHANGED.to_string(), bad.base)), "{notes:?}");
        assert!(notes.contains(&(format!("stand_in:{}", super::super::COMPRESSED_OWED), BASE)), "{notes:?}");
        s.active.surfaces.clear();
    }

    /// The newer-bytes stencil copy (L13c) is a carry route and only for a plane the image holds and the carry plan can give: carry off, no image, and an image
    /// with no stencil plane all answer Ok(false) with nothing recorded.
    #[test]
    fn the_slot_stencil_copy_serves_nothing_without_carry_or_a_stencil_plane() {
        let (mut s, a) = owed_compressed(false);
        let (mut sink, mut rec) = (Quiet, NoteRecorder::default());
        assert_eq!(s.serve_newer_slot_stencil(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE), Ok(false), "carry off");
        s.stand.carry = true;
        assert_eq!(s.serve_newer_slot_stencil(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE), Ok(false), "a colour image holds no stencil plane");
        assert_eq!(s.serve_newer_slot_stencil(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE + 0x1000_0000), Ok(false), "no image");
        assert!(rec.0.is_empty(), "{:?}", rec.0);
        s.active.surfaces.clear();
    }
}
