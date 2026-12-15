//! The routes to an image that reach `refill.rs` with no T# the CPU decoded (R18 step 4: every image bind route reaches the refill check,
//! and what cannot be refilled is refused before the rendering instance).
//!
//! 1. A stencil plane. The plane of a depth image is no cell: its aspect is not refilled from a buffer (Vulkan, "Copying Data Between
//!    Buffers and Images": a depth/stencil image takes `VK_IMAGE_ASPECT_STENCIL_BIT` one aspect at a time, and the engine has no such copy
//!    of a stencil plane that is not a proven whole-plane fill, `stencil_plane_in_image`; the carry copy of a plane a buffer write overwrote in whole or in
//!    part after the image's last write is `serve_newer_slot_stencil`). A recorded write over the plane's memory is
//!    marked here (`Refill::stencil`), a group that reads the plane ends at the next draw that would join it (`refill_owed`), and the
//!    resolve of the new group decides the plane as it always did (`stencil_surface`: served, or refused as `image_plane_buffer_write`),
//!    before any rendering instance begins. Cost: a pass over the depth images with a stencil plane (a few) per recorded write, one set
//!    lookup per stencil use of a joining draw while a plane is marked.
//!
//! 2. A descriptor a shader wrote. The device picks the image slot of the bindless table at run time, so the CPU knows no T# and no cell: any
//!    image a slot views may be read. A command with such a descriptor serves, before it, every cell a write left owed in any slot's view
//!    (the same `refill_view`, outside any rendering instance), or is refused by the name of what cannot be given (the stencil plane of a
//!    slot's view by `image_plane_buffer_write`). Under G487 carry (N21-DC) a view that cannot be refilled is counted for that view only and the dispatch
//!    runs (`refill_for_views`: a lost device alone ends the call, `slot_refill_failure_counted`), a compressed image's owed cells are kept as held and counted
//!    (`refill_keep_compressed`), and a stencil plane the image wrote and a later buffer write overwrote is made the memory's newest first (the other home written
//!    back, the aspect's own parts written back) and then copied into its aspect, one or several samples (`serve_newer_slot_stencil`). The group notes `RefillUse::Slots` with the marks' epoch; a later draw that would join
//!    asks only when a write marked something since (`refill_slots_owed`: the table is walked once per epoch, the answer kept). Cost: nothing
//!    while no cell and no plane is marked (one emptiness test); else one lock of the table and one pass over its slots per group that has such
//!    a descriptor, and one pass per mark epoch for the joins of that group.

use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::bindless::ViewInfo;
use super::heldstencil::StencilServe;
use std::collections::HashSet;

/// G487 carry census name (unit N21-DC, L5): a bindless slot's view that could not be refilled, counted for that view only (`refill_for_views`). Noted as
/// `stand_in:slot_view_refill_owed` beside the reason it names.
pub(super) const SLOT_VIEW_OWED: &str = "slot_view_refill_owed";

/// Whether a failed recording of a slot view's refill (`refill_run`) is counted for that view and the call goes on (G487 carry, owner rule: only a missing proof
/// or a view's own fault is skipped past, never a lost device) or ends the call. Counted exactly when the store carries and the device is not lost. Pure.
pub(super) fn slot_refill_failure_counted(carry: bool, device_lost: bool) -> bool {
    carry && !device_lost
}

/// What one view of the bindless table asks of the refill (`refill_slot_step`): nothing, its stencil plane (served or checked, to be unmarked), or a cell plan.
enum SlotStep {
    Done,
    Stencil(Option<super::StencilDebtToken>),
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
        for plane in hit {
            self.refills.refill.stencil.insert(plane);
        }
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
                // Under carry the act also brings the memory to its newest bytes and copies the plane in (`serve_newer_slot_stencil`): the survey agrees where the plane has a
                // route (a plane whose two homes the act writes back first keeps the refusal line here: that write-back is the act's).
                Err(name) if name == name::IMAGE_PLANE_BUFFER_WRITE && v.aspect == vk::ImageAspectFlags::STENCIL.as_raw()
                    && self.carrying() && self.stencil_route_plan(arena, v.base, true).is_some() => continue,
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
    /// plans that were made (`refill_run`) fails for many reasons that are the view's (a write not applied, no detile kernel, two homes, a multisample route's
    /// name, the recorder's own name): only a lost device (`hostlife::is_lost`, set by every `vk_lost` funnel) ends the call (`slot_refill_failure_counted`); any other
    /// failure is counted for its view and the next view goes on (the dispatch's own recording still refuses by its recorder's name if no command buffer can be
    /// had). `refill_run` records nothing before every source is known, so a failed view leaves no half-served image. Strict replays and every non-carry store
    /// stop at the first refusal, as before. Cost: nothing more than before per view; one note per counted view.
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
                Ok(SlotStep::Stencil(token)) => served_stencil.extend(token),
                Ok(SlotStep::Plan(base, plan)) => plans.push((base, plan)),
                Ok(SlotStep::Done) => {}
                Err(why) if carry => self.stand_note(SLOT_VIEW_OWED, v.base, why),
                Err(why) => return Err(why),
            }
        }
        for (base, plan) in plans {
            match self.refill_run(io, base, plan) {
                Ok(()) => {}
                Err(why) if slot_refill_failure_counted(carry, crate::gpu::native_frame::hostlife::is_lost()) => self.stand_note(SLOT_VIEW_OWED, base, why),
                Err(why) => return Err(why),
            }
        }
        for token in served_stencil {
            self.refills.refill.stencil.retire(token);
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
            return Ok(SlotStep::Stencil(self.refills.refill.stencil.token(base)));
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

    /// Fixlist L13c, under carry only: the stencil plane of the depth image at `base` is brought to the memory's newest bytes and copied into the STENCIL aspect, for
    /// a slot view the check refused `image_plane_buffer_write` (a buffer write over the plane's memory is not in the image). Every case of the plane is served; each
    /// unproven part is counted, none is refused for a missing proof (G487):
    /// 1. Two homes (another image holds newer bytes of the plane's memory): that home is written back to the arena first (`slot_resolve_stencil_homes`, the
    ///    write-back `carry_two_homes` makes, counted `two_homes_owed`).
    /// 2. The arena is not the newest of every layer (the aspect holds newer bytes of some): the aspect's own parts are written back (`stencil_sync_layers`,
    ///    `stencil_sync_run`: one sample by the buffer copy and the tile kernel, several by the export pass and the fused load), so the memory then holds every
    ///    newest byte. A layer the marks cannot order (`Lost`, unordered writes) is taken as the memory stands, counted `stencil_unordered_owed`.
    /// 3. The whole plane is copied in by the plane's own route (`stencil_route_plan`, carry: Plain, Tiled or Msaa; the same acts `serve_never_held_stencil` runs, `serve_stencil_copy`
    ///    and `serve_stencil_msaa`): a plane HTILE carries whose layers are not known expanded takes the memory's bytes as they are, counted `carry_contents_compressed` (the
    ///    engine decodes no HTILE; its encoding is not public), an incomplete image counts `carry_contents_incomplete`, and a skipped or voided writer over the
    ///    memory counts `carry_contents_owed`.
    /// Ok(true): served, the caller checks again. Ok(false): not this case (carry off, no stencil plane of this image, or no route the plane's layout and memory
    /// give: no layout, no memory, a save hole, a multisampled plane with no layout the kernel serves), nothing is copied; the view is then counted by the caller.
    /// Err: the copy's own names (`image_gpu_detile_unavailable`, `image_memory_write_not_applied`, the multisample route's name on a device with none, a recording
    /// failure), counted for the view by the caller. Cost: one write-back of the aspect's own parts and one copy of the plane (both costed in `stencil_home.rs` and
    /// `heldstencil.rs`), once per buffer write that came after the last copy; nothing for a view whose plane is current.
    pub(in crate::gpu::native_frame::images) fn serve_newer_slot_stencil(&mut self, io: &mut Io<'_>, base: u64) -> Result<bool, &'static str> {
        if !self.carrying() {
            return Ok(false);
        }
        let Some(e) = self.active.surfaces.get(&base) else { return Ok(false) };
        if e.stencil.is_none() || !e.aspect.contains(vk::ImageAspectFlags::STENCIL) {
            return Ok(false);
        }
        let (layers, incomplete, tiled) = (e.layers, e.incomplete, e.stencil_tiled);
        self.slot_resolve_stencil_homes(io, base);
        match self.stencil_sync_layers(io.arena, base, 0..layers) {
            Ok(plan) => self.stencil_sync_run(io, std::slice::from_ref(&plan))?,
            Err(why) => self.stand_note(crate::gpu::native_frame::images::alias::stencil_home::STENCIL_UNORDERED_OWED, base, why),
        }
        let compressed = tiled && !self.stencil_expanded(base, 0..layers);
        let Some((serve, plane_base, len)) = self.stencil_route_plan(io.arena, base, true) else { return Ok(false) };
        // Capture the stamp before reading the source so a concurrent write cannot be mistaken for copied bytes.
        let ownership_stamp = crate::gpu::native_frame::issue::arena::write_stamp();
        let stamp = io.arena.stencil_copy_stamp();
        let debt = self.refills.refill.stencil.token(plane_base);
        let bytes = match serve {
            StencilServe::Plain(layout) | StencilServe::Tiled(layout) => self.serve_stencil_copy(io, base, plane_base, &layout)?,
            StencilServe::Msaa(None, ms) => self.serve_stencil_msaa(io, base, plane_base, &ms)?,
            // No device route of the copy: the draw-per-bit fallback (`serve_stencil_bit_draws`; it answers the route's own refusal until the pixel stage's bit module is merged).
            StencilServe::Msaa(Some(why), ms) => self.serve_stencil_bit_draws(io, base, plane_base, &ms, why)?,
        };
        self.note_stencil_copy(base, stamp, ownership_stamp);
        if let Some(debt) = debt {
            self.refills.refill.stencil.retire(debt);
        }
        self.refills.refill.counts[2] += bytes;
        self.stand.epoch += 1;
        if self.contents.ledger.homes.has_skipped_writer(plane_base, plane_base + len) || self.refills.voided.overlaps(plane_base, plane_base + len) {
            self.stand_note(standin::CARRY_CONTENTS_OWED, base, hole::READ_BEFORE_WRITE);
        }
        if incomplete {
            self.stand_note(standin::CARRY_INCOMPLETE_OWED, base, hole::READ_BEFORE_WRITE);
        }
        if compressed {
            self.stand_note(standin::CARRY_COMPRESSED_OWED, base, hole::READ_BEFORE_WRITE);
        }
        Ok(true)
    }

    /// Where another image holds newer bytes of the stencil plane's memory (`two_homes`) and none was written back for this command (`carry_home_resolved`), that
    /// home is written back to the arena (`carry_two_homes`, counted `two_homes_owed`), so the plane's route sees the range resolved. The same act as
    /// `carry_resolve_stencil_homes`, for a plane the image wrote (that one is for a plane nothing wrote). A write-back the store cannot give leaves the memory as it
    /// stands, counted `two_homes_unsynced_owed`. Cost: a few field reads; one `two_homes` scan; one write-back where there is a second home.
    fn slot_resolve_stencil_homes(&mut self, io: &mut Io<'_>, base: u64) {
        let Some((lo, len)) = self.active.surfaces.get(&base).and_then(|e| e.stencil) else { return };
        let hi = lo.saturating_add(len);
        if self.two_homes(io.arena, base, lo, hi) && !self.carry_home_resolved(base, lo, hi) {
            self.carry_two_homes(io, base, GuestRange { base: lo, len });
        }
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

    /// Which failures of a slot view's recording end the call (fixlist L5, unit N20-DC2): every pair of (carry, device lost). Only a store that carries and has a
    /// device still alive counts the failure for its view and goes on.
    #[test]
    fn only_a_lost_device_or_a_store_that_does_not_carry_ends_the_slot_refill_call() {
        assert!(slot_refill_failure_counted(true, false), "carry, device alive: counted for the view");
        assert!(!slot_refill_failure_counted(true, true), "carry, device lost: the frame ends");
        assert!(!slot_refill_failure_counted(false, false), "strict: the first refusal stops, as before");
        assert!(!slot_refill_failure_counted(false, true), "strict and lost: stops");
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
