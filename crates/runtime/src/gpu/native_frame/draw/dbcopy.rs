//! The draw side of a depth or stencil copy (covdbs4, rows 3 and 4: DB_RENDER_CONTROL.DEPTH_COPY and STENCIL_COPY with a plane bound). The register half of the
//! domain is `targets::depth_block::copy_of` (called by the target decode); this file is the pixel program half, the form lookup and the plane's sampled view.
//!
//! The PS5 result (radeonsi `si_blit_dbcb_copy`, `si_emit_db_render_state`, quoted at `depth_block::COPY_BITS`): the draw writes the bound plane's value at
//! each pixel and sample its geometry covers into the bound colour surface. The PC way: the game's pixel stage is replaced by the plane-fetch stage of the
//! copy form (`forms_copy`), so it must have no effect but its colour (`program_admits`), and the plane the stage fetches is a sampled view of the draw's
//! own depth attachment, held read-only for that plane while the draw runs (`DepthForm`).
//!
//! Cost (CPU, only a draw with a copy bit and a plane bound; every other draw pays two bit tests in `take_pixel`): about 12 bit tests, one form hash lookup,
//! one view-cache lookup, one descriptor set from the frame's pool with one write and one bind; a rendering break only where the depth form changes.

use super::*;
use crate::gpu::native_frame::forms::{self, CopyRequest};
use crate::gpu::native_frame::targets::depth_block;

/// DB_SHADER_CONTROL.Z_EXPORT_ENABLE (bit 0), STENCIL_TEST_VAL_EXPORT_ENABLE (1), STENCIL_OP_VAL_EXPORT_ENABLE (2), KILL_ENABLE (6), COVERAGE_TO_MASK_ENABLE (7)
/// and MASK_EXPORT_ENABLE (8), Mesa `gfx103.json`: the program effects the replaced pixel stage would lose.
const PROGRAM_EFFECTS: u32 = 0b1_1100_0111;

/// Whether the game's pixel program may be replaced by the copy's stage: it has no effect but its colour. The exports and the kill of DB_SHADER_CONTROL clear,
/// alpha to mask off (`drawstate::alpha_to_mask_on`: it would take the coverage from the copied value's alpha), and no memory write (`StageIo::writes_memory`
/// proved false). How a copy meets a kill, an export or a store is in no source (radeonsi's copy program, `bind_fs_write_one_cbuf`, has none).
pub(super) fn program_admits(regs: &Regs, p: &StageIo) -> bool {
    let shader = targets::ctx(regs, 0x2880C);
    shader & PROGRAM_EFFECTS == 0 && !super::super::drawstate::alpha_to_mask_on(targets::ctx(regs, 0x28B70), shader) && p.writes_memory == Some(false)
}

/// The draw is a copy: DEPTH_COPY or STENCIL_COPY with a plane bound. Two register reads.
#[inline]
pub(super) fn is_copy(regs: &Regs) -> bool {
    targets::ctx(regs, 0x28000) & depth_block::COPY_BITS != 0 && super::super::targetstate::plane_bound(regs)
}

/// Takes the game's pixel stage out of the pair of a copy draw (its hash stays in `pixel_off` for the store's key) and marks the pair a copy
/// (`StagePair::copy`). Refused by name: WhatIf on (`db_copy_what_if`: the copy form has no receipt in the seal), a pixel stage that is not invoked
/// (PS_INVOKE_DISABLE: nothing would write the colour) or a program with an effect the copy's stage does not have (`db_copy_program_effects`).
/// A draw that is no copy is returned as it was.
pub(super) fn take_pixel<const WHAT_IF: bool>(pair: &mut StagePair, regs: &Regs) -> Result<(), &'static str> {
    if !is_copy(regs) {
        return Ok(());
    }
    if WHAT_IF {
        return Err(targets::refusal::DB_COPY_WHAT_IF);
    }
    if super::super::targetstate::ps_depth_only(regs) {
        return Err(targets::refusal::DB_COPY_PROGRAM_EFFECTS);
    }
    if let Some(p) = pair.pixel.take() {
        if !program_admits(regs, &p) {
            return Err(targets::refusal::DB_COPY_PROGRAM_EFFECTS);
        }
        pair.pixel_off = Some(p.code_hash);
    }
    pair.copy = true;
    Ok(())
}

/// The copy form of a copy draw's program (`forms_copy`): its vertex stage (and the rect geometry stage of a rect list, types 7 and 17, covvgt2a) with the
/// plane-fetch pixel stage, all made against the program's set 0 and the plane's set 1. One hash lookup; a replay waits for the form, live play holds the draw
/// back (`form_pending`). A layered rendering needs the geometry capability (the fetch reads `Layer`), a rect list the rect's own admission.
pub(super) fn form(
    shaders: &dyn crate::gpu::native_frame::issue::seam::ShaderStore, pair: &StagePair, program: &Arc<GraphicsProgram>, regs: &Regs, tgt: &Targets, indexed: bool, geometry_shader: bool,
) -> Result<Arc<GraphicsProgram>, &'static str> {
    let rect = is_rect_list(regs);
    if rect {
        rect_list_admitted(regs, indexed, geometry_shader)?;
    }
    let layered = tgt.layered.is_some();
    if layered && !geometry_shader {
        return Err(targets::refusal::DB_COPY_LAYERED_UNOFFERED);
    }
    let Some(vertex) = pair.vertex.form.as_ref() else { return Err(forms::refusal::NO_SOURCE) };
    let kernel = forms_copy_kernel(regs, tgt);
    match shaders.copy_form(&CopyRequest { vertex, rect, kernel, base: program }) {
        forms::Form::Ready(f) => Ok(f),
        forms::Form::Pending => Err(forms::refusal::PENDING),
        forms::Form::Refused(name) => Err(name),
    }
}

/// The kernel of a copy draw, from its words and decoded targets (the decode admitted it: exactly one copy bit).
pub(super) fn forms_copy_kernel(regs: &Regs, tgt: &Targets) -> rdna::kernels::plane_copy::CopyKernel {
    let depth = targets::ctx(regs, 0x28000) & 4 != 0;
    super::super::forms_copy::kernel_of(depth, tgt.raster.samples, tgt.layered.is_some(), super::super::images::plane_float32_exact())
}

/// The plane a copy draw reads, as its group holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CopyPlane {
    /// The guest base of the depth image.
    pub base: u64,
    pub aspect: vk::ImageAspectFlags,
    /// The first layer and the layer count of the view.
    pub layers: (u32, u32),
    pub arrayed: bool,
    pub view: vk::ImageView,
}

/// The plane a copy draw reads and the view it is read through, before the view is asked for: (guest base, aspect, layers, arrayed).
pub(super) fn plane_of(regs: &Regs, tgt: &Targets) -> Result<(u64, vk::ImageAspectFlags, (u32, u32), bool), &'static str> {
    let depth = tgt.depth.ok_or(targets::refusal::DB_COPY_PLANE_ABSENT)?;
    let view = super::super::images::depth_target_spec(regs)?;
    let aspect = if targets::ctx(regs, 0x28000) & 4 != 0 { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::STENCIL };
    let arrayed = tgt.layered.is_some();
    Ok((depth.base, aspect, (view.slice, if arrayed { view.slice_count } else { 1 }), arrayed))
}

/// Whether a draw may join the open group as far as its copy goes: a draw that is no copy joins (its writes are the form's to admit, `DepthForm::admits`); a
/// copy joins a group that holds the same plane view of the same image, which is the only group whose depth form holds that plane read-only.
pub(super) fn joins(g: &Group, pair: &StagePair, regs: &Regs, tgt: &Targets) -> bool {
    if !pair.copy {
        return true;
    }
    let Ok((base, aspect, layers, arrayed)) = plane_of(regs, tgt) else { return false };
    g.copy.is_some_and(|c| (c.base, c.aspect, c.layers, c.arrayed) == (base, aspect, layers, arrayed))
}

/// Gives the new group of a copy draw its plane view and marks the plane as sampled, so that the group's depth form (`DepthForm::of`) holds the plane read-only
/// (the draw does not write it: `copy_of`). The view is a sampled view of the image the draw's depth attachment is.
pub(super) fn bind_view(images: &mut dyn ImageStore, regs: &Regs, tgt: &Targets, g: &mut Group) -> Result<(), &'static str> {
    let (base, aspect, layers, arrayed) = plane_of(regs, tgt)?;
    let s = images.depth_plane_view(base, aspect, layers, arrayed)?;
    if g.depth.is_none_or(|d| d.image != s.image) {
        return Err(targets::refusal::DB_COPY_PLANE_UNREADABLE);
    }
    g.depth_sampled |= aspect;
    g.copy = Some(CopyPlane { base, aspect, layers, arrayed, view: s.view });
    Ok(())
}

/// The plane set of a copy draw: one sampled image, the plane's view, in the layout the group's depth form holds it in.
pub(super) fn plane_write(g: &Group) -> Option<DescWrite> {
    g.copy.map(|c| DescWrite::DepthRead { binding: 0, view: c.view })
}
