//! covdbz6, rows COVDBZ-0005, 0007, 0016, 0018: the scratch round trip in the draw lane (`images/prtfault.rs` has the rule, its sources and the plan,
//! `images/prtscratch.rs` the images).
//!
//! A draw the cut, the mirror and the window do not serve is recorded once into a scratch depth/stencil image instead of the real one:
//! 1. `scratch_begin` (right after the draw's variants are planned, before the draw's state and bindings are recorded): the real instance, if one is
//!    open, ends; the draw's region of every plane it tests or writes (and reads from the real image) is copied from the real image to the scratch
//!    (`vkCmdCopyImage`, outside a render pass instance, the sample counts equal). The copies may start a new recording (a batch split: covdbz7 R3); the
//!    caller then follows the new recording, as the picture batches do, and records the draw's state and bindings into it;
//! 2. `scratch_attach` (after the fallible bindings, before the instance begins): the group's rendering is begun with the scratch as its depth attachment
//!    (`Group::depth_scratch`, read by `open_group`);
//! 3. `scratch_fill` (inside that instance, before the draw): each plane's holes hold the value a missing page reads (`vkCmdClearAttachments`), or,
//!    for a plane whose compare op is replaced (`prtfault::Sub`), the region holds the resident value and the holes the hole value;
//! 4. the draw, once, with its own state (and its back face's issue; a replaced compare op in both);
//! 5. `scratch_end` (after the draw is recorded): the instance ends and the region, without the holes, is copied back to the real image, into whatever
//!    command buffer is current (the copy back follows the draw on the same queue; it needs nothing of the draw's state).
//! A multisampled depth image's sample-locations history (`Recorder::depth_image_created`, `depth_image_copied`, `depth_image_rendered`: Vulkan
//! `VkImageCreateFlagBits::SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_EXT`, a transition of such an image names its sample locations) is kept for the scratch as for the
//! real image: created once per lane, copied with each copy, rendered with the draw (draw.rs).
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
    /// The depth image is multisampled: the recorder holds a sample-locations history for it and for the scratch.
    msaa: bool,
}

impl ScratchRun {
    /// The scratch image (the draw's depth surface for the recorder's `depth_image_rendered`).
    pub(super) fn scratch_image(&self) -> vk::Image {
        self.scratch.image
    }
}

/// The subresources of the plan's view in the recorder's sample-locations ledger.
fn view_range(plan: &super::super::images::PrtScratchPlan) -> Subresources {
    Subresources { mip: plan.level, levels: 1, layer: plan.first_layer, layers: plan.layers }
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
                out.push(DsCopy { aspect: aspect_of(plane), layer: plan.first_layer + l as u32, mip: plan.level, rect: [r.x0, r.y0, r.x1, r.y1] });
            }
        }
    }
    out
}

impl<C: allwhy::Census, P: PicturePolicy, W: allwhy::what_if::Policy> DrawLane<C, P, W> {
    /// Ends the open instance and copies the region in (see the module). Everything that can fail is checked before the first command is recorded: the
    /// scratch image, and the sample locations of a multisampled image rendered under custom ones. The copies can start a new recording (R3): the caller
    /// follows it (`cx.io.rec.cmd()`, `recording()`) before it records the draw's own state; nothing of the draw is recorded yet. The scratch is not yet
    /// the group's attachment (`scratch_attach`), so a draw refused after this leaves the real image as it was (a copy in is harmless).
    pub(super) fn scratch_begin(&mut self, cx: &mut Ctx<'_>, plan: super::super::images::PrtScratchPlan) -> Result<ScratchRun, &'static str> {
        let g = self.group.as_ref().expect("a group is prepared");
        let real = g.depth.ok_or(super::super::images::prt_fault_name::SCRATCH_UNMADE)?;
        let msaa = g.depth_draw.is_some() && g.targets.raster.samples > 1;
        let custom = g.depth_draw.is_some_and(|d| d.custom) && msaa;
        if custom && !cx.io.rec.depth_copy_locations_offered(real.image, self.dev.caps()) {
            return Err(super::super::images::prt_fault_name::SAMPLE_LOCATIONS);
        }
        let scratch = cx.images.prt_fault_scratch(real.base, (plan.first_layer, plan.layers), plan.level)?;
        let sampled = !g.depth_sampled.is_empty();
        let source_layout = g.held_layout(real.image);
        self.pause_group();
        // The recorder holds the sample locations an image was last rendered with (a transition of a depth image made SAMPLE_LOCATIONS_COMPATIBLE_DEPTH
        // names them): the scratch gets its history once, over its whole extent, with the real image's initial pattern.
        if msaa && !self.scratch_seen.contains(&scratch.image) {
            let range = Subresources { mip: 0, levels: plan.shape.levels.max(1), layer: 0, layers: plan.shape.layers.max(1) };
            let initial = cx.io.rec.depth_image_initial(real.image);
            cx.io.rec.depth_image_created(scratch.image, range, plan.shape.locations, initial);
            self.scratch_seen.push(scratch.image);
        }
        cx.io.rec.image_use(real.image, real.image_aspect, Use::TransferSrc);
        cx.io.rec.image_use(scratch.image, scratch.image_aspect, Use::TransferDst);
        let cmd = cx.io.rec.cmd();
        if let Some(why) = cx.io.rec.failed() {
            return Err(why);
        }
        if cmd == vk::CommandBuffer::null() {
            return Err(refusal::DRAW_NO_COMMAND_BUFFER);
        }
        let region = plan.region;
        let copies = copies_of(&plan, real.image_aspect, plan.copy_in, |_, _| vec![region]);
        self.dev.ds_copy(cmd, real.image, scratch.image, &copies);
        if msaa && !copies.is_empty() {
            cx.io.rec.depth_image_copied(real.image, scratch.image, view_range(&plan));
        }
        // The scratch is a writable attachment, even for a read-only test, since its hole fills are writes.
        // Descriptors still point to the real image. Restore the layout they named before the transfer.
        cx.io.rec.image_use(scratch.image, scratch.image_aspect, depth_use(DepthForm::Attachment));
        match source_layout {
            Some(vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT) => {
                cx.io.rec.image_uses(&[ImageUse::depth_loop_optimal(real.image, real.image_aspect)]);
            }
            Some(vk::ImageLayout::GENERAL) => {
                cx.io.rec.image_uses(&[ImageUse::depth_general(real.image, real.image_aspect)]);
            }
            _ if sampled => cx.io.rec.image_use(real.image, real.image_aspect, Use::Depth { write: false }),
            _ => {}
        }
        if let Some(why) = cx.io.rec.failed() {
            return Err(why);
        }
        Ok(ScratchRun { plan, real, scratch, msaa })
    }

    /// The group's rendering will begin on the scratch (after the draw's fallible bindings, right before `open_group`).
    pub(super) fn scratch_attach(&mut self, run: &ScratchRun) {
        if let Some(g) = self.group.as_mut() {
            g.depth_scratch = Some(run.scratch.view);
        }
        super::super::images::prt_scratch_note_draw();
    }

    /// Inside the scratch instance, before the draw: the stored value over each plane's holes; for a plane whose compare is replaced the resident value over the
    /// region minus the holes and the hole value over the holes (the two sets of rectangles do not overlap, so their order does not matter).
    pub(super) fn scratch_fill(&mut self, cb: vk::CommandBuffer, run: &ScratchRun) {
        for plane in 0..2 {
            let (hole, resident): (Option<(f32, u32)>, Option<(f32, u32)>) = if plane == 0 {
                match run.plan.sub.z {
                    Some(z) => (Some((z.hole, 0)), Some((z.resident, 0))),
                    None => (run.plan.values.depth.map(|d| (d, 0u32)), None),
                }
            } else {
                match run.plan.sub.s {
                    Some(_) => (Some((0.0, 1)), Some((0.0, 0))),
                    None => (run.plan.values.stencil.map(|s| (0.0, u32::from(s))), None),
                }
            };
            if let Some((depth, stencil)) = hole {
                let mut rects: Vec<(u32, [u32; 4])> = Vec::new();
                for l in 0..run.plan.layers as usize {
                    rects.extend(run.plan.fill(plane, l).iter().map(|r| (l as u32, [r.x0, r.y0, r.x1, r.y1])));
                }
                self.dev.fault_clear_values(cb, plane == 1, depth, stencil, &rects);
            }
            if let Some((depth, stencil)) = resident {
                let mut rects: Vec<(u32, [u32; 4])> = Vec::new();
                for l in 0..run.plan.layers as usize {
                    rects.extend(run.plan.copy_back(plane, l).iter().map(|r| (l as u32, [r.x0, r.y0, r.x1, r.y1])));
                }
                self.dev.fault_clear_values(cb, plane == 1, depth, stencil, &rects);
            }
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
        let ScratchRun { plan, real, scratch, msaa } = run;
        let copies = copies_of(&plan, real.image_aspect, plan.copy_out, |plane, l| plan.copy_back(plane, l));
        if copies.is_empty() {
            return Ok(());
        }
        cx.io.rec.image_use(scratch.image, scratch.image_aspect, Use::TransferSrc);
        cx.io.rec.image_use(real.image, real.image_aspect, Use::TransferDst);
        // The copy goes into the command buffer that is current now (a batch split between the draw and here is the engine's own: R3).
        let cmd = cx.io.rec.cmd();
        if let Some(why) = cx.io.rec.failed() {
            return Err(why);
        }
        if cmd == vk::CommandBuffer::null() {
            return Err(refusal::DRAW_NO_COMMAND_BUFFER);
        }
        self.dev.ds_copy(cmd, scratch.image, real.image, &copies);
        if msaa {
            cx.io.rec.depth_image_copied(scratch.image, real.image, view_range(&plan));
        }
        Ok(())
    }
}
