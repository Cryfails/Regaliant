//! covdbz6, rows COVDBZ-0005, 0007, 0016, 0018: the scratch round trip in the draw lane (`images/prtfault.rs` has the rule, its sources and the plan,
//! `images/prtscratch.rs` the images).
//!
//! A draw the cut, the mirror and the window do not serve is recorded once into a scratch depth/stencil image instead of the real one:
//! 1. `scratch_begin` (before the instance that holds the draw begins): the real instance, if one is open, ends; the draw's region of every plane it
//!    tests or writes is copied from the real image to the scratch (`vkCmdCopyImage`, outside a render pass instance, the sample counts equal); the
//!    group's rendering is then begun with the scratch as its depth attachment (`Group::depth_scratch`, read by `open_group`);
//! 2. `scratch_fill` (inside that instance, before the draw): each plane's holes hold the value a missing page reads (`vkCmdClearAttachments`);
//! 3. the draw, once, with its own state (and its back face's issue);
//! 4. `scratch_end` (after the draw is recorded): the instance ends and the region, without the holes, is copied back to the real image.
//! The group is left paused (not rendering), so the next draw prepares a group of its own against the real image again.
//!
//! Cost per draw it serves: two instance breaks, a copy in of the region of each plane used, a clear per hole rectangle and layer, one issue, a copy back
//! of the region minus the holes of each plane written: about 2 x area x bytes per pixel x samples x layers of image traffic; no CPU read of GPU memory.
use super::*;

/// What `scratch_begin` leaves for `scratch_end`: the plan and the two images.
pub(super) struct ScratchRun {
    plan: super::super::images::PrtScratchPlan,
    real: Surface,
    scratch: Surface,
}

fn aspect_of(plane: usize) -> vk::ImageAspectFlags {
    if plane == 0 { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::STENCIL }
}

/// The copies of `rects_of(plane, layer index)` for every plane in `planes` that the image holds, layer by layer.
fn copies_of(plan: &super::super::images::PrtScratchPlan, image_aspect: vk::ImageAspectFlags, planes: [bool; 2], rects_of: impl Fn(usize, usize) -> Vec<super::super::images::PrtFaultPx>) -> Vec<DsCopy> {
    let mut out = Vec::new();
    for plane in 0..2 {
        if !planes[plane] || !image_aspect.contains(aspect_of(plane)) {
            continue;
        }
        for l in 0..plan.layers as usize {
            for r in rects_of(plane, l) {
                out.push(DsCopy { aspect: aspect_of(plane), layer: plan.first_layer + l as u32, rect: [r.x0, r.y0, r.x1, r.y1] });
            }
        }
    }
    out
}

impl<C: allwhy::Census, P: PicturePolicy, W: allwhy::what_if::Policy> DrawLane<C, P, W> {
    /// Ends the open instance, copies the region in and leaves the group ready to begin its instance on the scratch (see the module). Everything that can
    /// fail is checked before the first command is recorded: the scratch image, and the sample locations of a multisampled image rendered under custom ones.
    pub(super) fn scratch_begin(&mut self, cx: &mut Ctx<'_>, plan: super::super::images::PrtScratchPlan) -> Result<ScratchRun, &'static str> {
        let g = self.group.as_ref().expect("a group is prepared");
        let real = g.depth.ok_or(super::super::images::prt_fault_name::SCRATCH_UNMADE)?;
        let custom = g.depth_draw.is_some_and(|d| d.custom) && g.targets.raster.samples > 1;
        if custom && !cx.io.rec.depth_copy_locations_offered(real.image, self.dev.caps()) {
            return Err(super::super::images::prt_fault_name::SAMPLE_LOCATIONS);
        }
        let scratch = cx.images.prt_fault_scratch(real.base, (plan.first_layer, plan.layers))?;
        let sampled = !g.depth_sampled.is_empty();
        let form = g.form;
        self.pause_group();
        let seen = cx.io.rec.recording();
        cx.io.rec.image_use(real.image, real.image_aspect, Use::TransferSrc);
        cx.io.rec.image_use(scratch.image, scratch.image_aspect, Use::TransferDst);
        let cmd = cx.io.rec.cmd();
        if let Some(why) = cx.io.rec.failed() {
            return Err(why);
        }
        if cmd == vk::CommandBuffer::null() {
            return Err(refusal::DRAW_NO_COMMAND_BUFFER);
        }
        if cx.io.rec.recording() != seen || cmd != self.group.as_ref().map_or(cmd, |g| g.cb) {
            return Err(refusal::DRAW_BATCH_SPLIT);
        }
        let region = plan.region;
        let copies = copies_of(&plan, real.image_aspect, plan.copy_in, |_, _| vec![region]);
        self.dev.ds_copy(cmd, real.image, scratch.image, &copies);
        // The scratch is the instance's attachment: in the form's layout. A plane the instance samples is read from the real image, which goes back to
        // the read-only layout the descriptor names.
        cx.io.rec.image_use(scratch.image, scratch.image_aspect, depth_use(form));
        if sampled {
            cx.io.rec.image_use(real.image, real.image_aspect, Use::Depth { write: false });
        }
        if let Some(why) = cx.io.rec.failed() {
            return Err(why);
        }
        if cx.io.rec.recording() != seen {
            return Err(refusal::DRAW_BATCH_SPLIT);
        }
        if let Some(g) = self.group.as_mut() {
            g.depth_scratch = Some(scratch.view);
        }
        super::super::images::prt_scratch_note_draw();
        Ok(ScratchRun { plan, real, scratch })
    }

    /// Inside the scratch instance, before the draw: the stored value over each plane's holes.
    pub(super) fn scratch_fill(&mut self, cb: vk::CommandBuffer, run: &ScratchRun) {
        for plane in 0..2 {
            let value = if plane == 0 { run.plan.values.depth.map(|d| (d, 0u32)) } else { run.plan.values.stencil.map(|s| (0.0, u32::from(s))) };
            let Some((depth, stencil)) = value else { continue };
            let mut rects: Vec<(u32, [u32; 4])> = Vec::new();
            for l in 0..run.plan.layers as usize {
                rects.extend(run.plan.fill(plane, l).iter().map(|r| (l as u32, [r.x0, r.y0, r.x1, r.y1])));
            }
            self.dev.fault_clear_values(cb, plane == 1, depth, stencil, &rects);
        }
    }

    /// The draw is recorded: the scratch instance ends and the region, without each written plane's holes, is copied to the real image. A write to a page
    /// that is not resident is dropped (best evidence, owner G391; Vulkan Sparse Resources `residencyNonResidentStrict`).
    pub(super) fn scratch_end(&mut self, cx: &mut Ctx<'_>, run: ScratchRun) -> Result<(), &'static str> {
        if let Some(g) = self.group.as_mut() {
            g.depth_scratch = None;
        }
        self.pause_group();
        self.end_group();
        let ScratchRun { plan, real, scratch } = run;
        let copies = copies_of(&plan, real.image_aspect, plan.copy_out, |plane, l| plan.copy_back(plane, l));
        if copies.is_empty() {
            return Ok(());
        }
        let seen = cx.io.rec.recording();
        cx.io.rec.image_use(scratch.image, scratch.image_aspect, Use::TransferSrc);
        cx.io.rec.image_use(real.image, real.image_aspect, Use::TransferDst);
        let cmd = cx.io.rec.cmd();
        if let Some(why) = cx.io.rec.failed() {
            return Err(why);
        }
        if cmd == vk::CommandBuffer::null() {
            return Err(refusal::DRAW_NO_COMMAND_BUFFER);
        }
        if cx.io.rec.recording() != seen {
            return Err(refusal::DRAW_BATCH_SPLIT);
        }
        self.dev.ds_copy(cmd, scratch.image, real.image, &copies);
        Ok(())
    }
}
