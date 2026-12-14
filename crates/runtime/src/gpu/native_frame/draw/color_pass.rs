//! Colour load policy shared by raster and fixed-function resolve.

use super::{At, ColorLoad, Ctx, Hole, ImageUse, Surface, Targets, color_cover::Overwrite, refusal};
use super::{DrawVisit, allwhy::what_if::{Outcome, wifdraw::DrawRule}};
use crate::gpu::native_frame::images::{CoverRect, alias_probe};
use super::{ColorSelect, EmitState, Group, Issue, Regs, StagePair, color_cover::Proof};
use super::super::issue::seam::{BufRef, Recorder, Span, Use};
use super::super::resource::{
    Backing, BindingProof, Claim, Content, Coverage, ImageId, ImageLayout, Operation, RecordedWrite, Region,
    Resource, Store, VersionId, WriteDeclaration, checked_end,
};
use std::{cell::Cell, collections::BTreeSet, ops::Range};
use std::sync::atomic::{AtomicBool, Ordering};

const ATTACHMENT: &str = "Vulkan VkAttachmentLoadOp and VkRenderingInfo; ordered attachment contents ledger";
const AREA: DrawRule = DrawRule::new("draw.color_pass.preferred_area", "-", ATTACHMENT);
const LOAD: DrawRule = DrawRule::new("draw.color_pass.load_contents", refusal::COLOR_LOAD_UNPROVEN, ATTACHMENT);
const UNKNOWN_WRITER: DrawRule = DrawRule::new("draw.color_pass.unknown_writer", refusal::UNRUN_WRITER_READ, "command-entry Unrun book");
const HOLE_NAME: DrawRule = DrawRule::new("draw.color_pass.hole_dedup", "-", "draw lane named attachment hole set");
const USE: DrawRule = DrawRule::new("draw.color_pass.attachment_use", "-", ATTACHMENT);
const DIAGNOSTIC: DrawRule = DrawRule::new("draw.color_pass.diagnostic_load", "-", ATTACHMENT);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::gpu::native_frame) struct Read {
    pub surface: Surface,
    /// The level of the surface's image the draw renders to (CB_COLORn_VIEW.MIP_LEVEL): `surface.extent` is that level's.
    pub level: u32,
    pub layers: (u32, u32),
    pub samples: u32,
}

/// A full-cell overwrite proved before the target store chooses a lifetime.
/// The store still supplies the real target identity and checks the overlap.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame) struct AttachmentReplacement {
    at: At,
    target: super::targets::ColorTarget,
}

impl AttachmentReplacement {
    pub(in crate::gpu::native_frame) fn declaration(
        self, op: Operation, id: ImageId, layout: &ImageLayout, surface: Surface,
    ) -> Result<WriteDeclaration, &'static str> {
        let target = self.target;
        if op.at != self.at || surface.base != target.base || surface.format != target.format
            || surface.aspect != ash::vk::ImageAspectFlags::COLOR || surface.image_aspect != surface.aspect
            || (surface.extent.width, surface.extent.height, surface.extent.depth) != (target.width, target.height, 1)
            || target.volume || target.swz != 0 || layout.layout.thick.is_some()
            || layout.format != target.format || layout.samples != 1
        {
            return Err("draw_attachment_replacement_changed");
        }
        let reach = super::super::ranges::image_cell(id, layout, surface, target.mip, target.first_layer())?;
        let declaration = WriteDeclaration { op, output: u32::from(target.slot), usage: Use::Color,
            reach, load: Coverage::None, overwrite: Coverage::Whole };
        declaration.validate()?;
        Ok(declaration)
    }
}

// The current ImageStore bind API only carries deferred-clear parameters.
// Scope the optional overwrite to that synchronous call and its exact slot.
#[derive(Clone, Copy)]
struct ReplacementScope {
    regs: *const Regs,
    proof: AttachmentReplacement,
    used: bool,
}

thread_local! {
    static ATTACHMENT_REPLACEMENT: Cell<Option<ReplacementScope>> = const { Cell::new(None) };
}

/// Call from color binding before any incompatible ownership or refill check.
/// An absent declaration leaves the ordinary attachment load in force.
#[allow(dead_code)] // Consumed by the image store's replacement path.
pub(in crate::gpu::native_frame) fn attachment_replacement(regs: &Regs, slot: u32) -> Option<AttachmentReplacement> {
    ATTACHMENT_REPLACEMENT.with(|current| {
        let mut scope = current.get()?;
        if !std::ptr::eq(scope.regs, regs) || slot != u32::from(scope.proof.target.slot)
            || super::targets::ctx(regs, 0x2880c) & (1 << 6) != 0
        {
            return None;
        }
        scope.used = true;
        current.set(Some(scope));
        Some(scope.proof)
    })
}

/// Guest byte intervals occupied by the texels of a single-sample color
/// store. The caller still reserves the full backing of the declared cell.
/// This is for physical alias cuts, where allocation padding has no store.
/// Unsupported layouts retain their existing bounds and must be handled by
/// the caller's conservative alias path.
pub(in crate::gpu::native_frame) fn attachment_store_bytes(
    layout: &ImageLayout, region: Region,
) -> Result<Option<Vec<super::GuestRange>>, &'static str> {
    let Resource::Image { surface, span, .. } = region.resource else { return Ok(None) };
    let tiled = &layout.layout;
    if surface.aspect != ash::vk::ImageAspectFlags::COLOR || layout.aspect != surface.aspect
        || layout.format != surface.format || layout.samples != 1 || span.lo != span.hi
        || span.count != 1 || span.first >= layout.layers || region.z.is_some() || region.samples.is_some()
        || tiled.thick.is_some() || tiled.msaa.is_some() || layout.stride != tiled.slice_size
    {
        return Ok(None);
    }
    let level = span.lo as usize;
    let bad = "draw_write_layout_unproven";
    let mip = tiled.mips.get(level).ok_or(bad)?;
    if mip.tail.is_some() || (mip.width, mip.height) != (mip.texel_w, mip.texel_h) {
        return Ok(None);
    }
    let whole = (0, 0, mip.width, mip.height);
    let (left, top, right, bottom) = region.rect.unwrap_or(whole);
    if left >= right || top >= bottom || right > mip.width || bottom > mip.height {
        return Err(bad);
    }
    let elem = 1u64.checked_shl(tiled.elem_log2).ok_or(bad)?;
    let end = checked_end(region.bytes)?;
    let mut runs = Vec::<super::GuestRange>::new();
    let mut add = |lo: u64, len: u64| {
        let start = layout.plane.base.checked_add(lo).ok_or(bad)?;
        let lo = start.max(region.bytes.base);
        let hi = start.checked_add(len).ok_or(bad)?.min(end);
        if lo < hi {
            if let Some(prior) = runs.last_mut().filter(|prior| prior.base + prior.len == lo) {
                prior.len = hi - prior.base;
            } else {
                runs.push(super::GuestRange { base: lo, len: hi - lo });
            }
        }
        Ok::<_, &'static str>(())
    };
    if tiled.linear {
        if left == 0 && right == mip.pitch {
            add(tiled.offset(level, span.first, left, top), u64::from(bottom - top) * u64::from(right) * elem)?;
        } else {
            for y in top..bottom {
                add(tiled.offset(level, span.first, left, y), u64::from(right - left) * elem)?;
            }
        }
    } else {
        let (bw, bh) = (tiled.block_w, tiled.block_h);
        let block = 1u64.checked_shl(tiled.block_log2).ok_or(bad)?;
        if bw == 0 || bh == 0 || u64::from(bw) * u64::from(bh) * elem != block {
            return Ok(None);
        }
        let layer = u64::from(span.first).checked_mul(layout.stride).and_then(|at| at.checked_add(mip.offset)).ok_or(bad)?;
        let pitch = u64::from(mip.pitch / bw);
        let mut offsets = Vec::new();
        for row in top / bh..bottom.div_ceil(bh) {
            for col in left / bw..right.div_ceil(bw) {
                let (x, y) = (col * bw, row * bh);
                let (x0, y0, x1, y1) = (left.max(x), top.max(y), right.min(x + bw), bottom.min(y + bh));
                let base = layer + (u64::from(row) * pitch + u64::from(col)) * block;
                let start = layout.plane.base.checked_add(base).ok_or(bad)?;
                if start >= end || start.checked_add(block).ok_or(bad)? <= region.bytes.base {
                    continue;
                }
                if (x0, y0, x1, y1) == (x, y, x + bw, y + bh) {
                    add(base, block)?;
                    continue;
                }
                // Only edge tiles need element addressing. Full tiles add a
                // single interval and adjacent intervals merge as we go.
                offsets.clear();
                offsets.extend((y0..y1).flat_map(|y| (x0..x1).map(move |x| tiled.offset(level, span.first, x, y))));
                offsets.sort_unstable();
                for &offset in &offsets {
                    add(offset, elem)?;
                }
            }
        }
    }
    Ok(Some(runs))
}

pub(super) fn bind_replacement<T>(regs: &Regs, at: At, target: super::targets::ColorTarget, bind: impl FnOnce() -> T) -> (T, bool) {
    struct Restore(Option<ReplacementScope>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ATTACHMENT_REPLACEMENT.set(self.0);
        }
    }
    let _restore = Restore(ATTACHMENT_REPLACEMENT.replace(Some(ReplacementScope {
        regs, proof: AttachmentReplacement { at, target }, used: false,
    })));
    let bound = bind();
    (bound, ATTACHMENT_REPLACEMENT.get().is_some_and(|scope| scope.used))
}

/// The colour attachment uses of an image the draw also samples or stores to on other cells (`Group::shared`) hold the image in GENERAL
/// (`ImageUse::shared`): the one use of that image in the batch, so its sampled view in GENERAL and its attachment agree.
///
/// `looped` are the images among them whose draws read the cell the attachment renders into on a device without `unifiedImageLayouts`
/// (`Capabilities::feedback_loop_optimal`): their one use holds the image in ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT instead (`ImageUse::loop_optimal`).
pub(super) fn share(uses: &mut [ImageUse], shared: &[ash::vk::Image], looped: &[ash::vk::Image]) {
    if shared.is_empty() {
        return;
    }
    for u in uses.iter_mut().filter(|u| u.usage == super::Use::Color && shared.contains(&u.image)) {
        *u = if looped.contains(&u.image) { u.shared().loop_optimal() } else { u.shared() };
    }
}

pub(super) fn attachment_uses<'a>(colors: &'a [Option<Surface>], targets: &'a Targets) -> impl Iterator<Item = ImageUse> + 'a {
    let layers = targets.layered.unwrap_or(1);
    colors.iter().zip(&targets.colors).filter_map(move |(surface, target)| {
        use_attachment(&mut rdna::seal::Evaluation::off(), surface.as_ref(), target.as_ref(), layers)
    })
}

#[inline]
fn attachment_use<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, surface: Option<&Surface>,
    target: Option<&super::targets::ColorTarget>, layers: u32,
) -> Option<ImageUse> {
    let (surface, target) = surface.zip(target)?;
    rdna::decide!(P, evaluation, "draw.color_pass.attachment_use.declared",
        Some(ImageUse::color_level(surface.image, target.mip, (target.first_layer(), target.layers_of(layers)))))
}

#[inline]
fn use_attachment<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, surface: Option<&Surface>,
    target: Option<&super::targets::ColorTarget>, layers: u32,
) -> Option<ImageUse> {
    let used = attachment_use(evaluation, surface, target, layers);
    rdna::consume_decision!(P, evaluation, "draw.color_pass.attachment_use.consume", used)
}

pub(super) fn declare_attachment_uses(colors: &[Option<Surface>], targets: &Targets,
    uses: &mut Vec<ImageUse>, visit: &mut DrawVisit<'_>,
) {
    use rdna::seal::{Provenance, RowKey};
    const SLOTS: [&str; 8] = ["slot0", "slot1", "slot2", "slot3", "slot4", "slot5", "slot6", "slot7"];
    const ROW: RowKey<'static> = RowKey { family: "wifdraw", owner: "draw/color_pass.rs::attachment_uses",
        check: "draw.color_pass.attachment_use", part: "predicate part", prerequisite: "bound surface and target" };

    let layers = targets.layered.unwrap_or(1);
    for (slot, (surface, target)) in colors.iter().zip(&targets.colors).enumerate() {
        let (Some(surface), Some(target)) = (surface.as_ref(), target.as_ref()) else { continue };
        let used = if let Some(mut evaluation) = visit.evaluation(ROW, "bound_color_attachment", SLOTS[slot],
            Provenance::Premise { missing: "rendering will open with this prepared color attachment",
                preserved: "native bound image, target slice and prepared layer count" }, 0, "color_attachment_use")
        {
            use_attachment(&mut evaluation, Some(surface), Some(target), layers)
        } else {
            use_attachment(&mut rdna::seal::Evaluation::off(), Some(surface), Some(target), layers)
        };
        uses.extend(used);
    }
}

pub(super) fn what_if_attachment_uses(colors: &[Option<Surface>], targets: &Targets, visit: &mut DrawVisit<'_>) {
    let layers = targets.layered.unwrap_or(1);
    for (slot, (surface, target)) in colors.iter().zip(&targets.colors).enumerate() {
        let used = use_attachment(&mut rdna::seal::Evaluation::off(), surface.as_ref(), target.as_ref(), layers);
        visit.check(USE, slot as u8, Outcome::Selector {
            taken: used.is_some(), route: "declare_color_attachment_use",
        }, None);
    }
}

/// Signaled by the recorder that ends rendering, including an external live close.
pub(in crate::gpu::native_frame) struct End {
    pub first: At,
    pub recording: u64,
    ended: AtomicBool,
    /// Exact render area initialized by the opening draw in these attachments.
    /// Later draws can touch the same cells without proving any additional texels.
    pub(in crate::gpu::native_frame) opening_area: CoverRect,
    pub(in crate::gpu::native_frame) opening_reads: Vec<Read>,
    /// Only this single-attachment pass may publish an RGB-only store.
    pub(in crate::gpu::native_frame) rgb_image: Option<ash::vk::Image>,
}

impl End {
    pub(in crate::gpu::native_frame) fn new(first: At, recording: u64) -> Self {
        Self { first, recording, ended: AtomicBool::new(false), opening_area: (0, 0, 0, 0),
            opening_reads: Vec::new(), rgb_image: None }
    }

    pub(super) fn retain_opening_covers(&mut self, reads: &[Option<Read>], targets: &Targets,
        plan: &Plan, overwrite: Overwrite,
    ) {
        let area = plan.area;
        if self.rgb_image.is_some() || !overwrite.holds(area) || area.0 >= area.2 || area.1 >= area.3 {
            return;
        }
        self.opening_area = area;
        for (i, read) in reads.iter().enumerate() {
            if let Some(read) = read.filter(|read| overwrite.has(i)
                && plan.colors[i] == Some((read.surface.view, ColorLoad::DontCare))
                && representable_cover(reads, targets, i, area))
            {
                self.opening_reads.push(read);
            }
        }
    }

    pub(in crate::gpu::native_frame) fn first_cover(&self, at: At, write: &Read) -> super::super::images::Must {
        use super::super::images::Must;
        if self.first != at || self.rgb_image.is_some() || !self.opening_reads.contains(write) {
            return Must::Nothing;
        }
        // A texel proof only. Keep the ordinary partial-write handling of
        // aliases, byte ownership, padding and refill debt.
        let extent = (write.surface.extent.width, write.surface.extent.height);
        Must::Rect { rect: self.opening_area, extent }
    }

    pub(in crate::gpu::native_frame) fn finish(&self) {
        self.ended.store(true, Ordering::Release);
    }

    pub(in crate::gpu::native_frame) fn finished(&self) -> bool {
        self.ended.load(Ordering::Acquire)
    }
}

/// The render pass may discard only coverage the live draw can put back
/// into history for the exact attachment view. The history still checks
/// backing, padding and the ownership of the new lifetime independently.
pub(super) fn representable_cover(reads: &[Option<Read>], targets: &Targets, slot: usize, area: CoverRect) -> bool {
    let (Some(read), Some(target)) = (reads[slot], targets.colors[slot]) else { return false };
    !target.volume && target.swz == 0 && target.format == read.surface.format
        && read.surface.view != ash::vk::ImageView::null() && read.samples == 1 && read.layers.1 == 1
        && area.2 <= read.surface.extent.width && area.3 <= read.surface.extent.height
        && !reads.iter().enumerate().any(|(j, other)| j != slot && other.is_some_and(|other| {
            other.surface.base == read.surface.base || other.surface.image == read.surface.image
        }))
}

/// A selected live attachment's final plan, kept separate from speculative area queries.
pub(super) struct OpeningTrace<'a> {
    base: u64,
    pair: &'a StagePair,
    regs: &'a Regs,
    issue: &'a Issue,
    instances: u32,
    select: ColorSelect,
    pub coverage: Option<(Proof, bool)>,
    /// The draw's geometric reach as the proof asked for it. `None` is not "no geometry": it means nothing asked
    /// (see `geometry_note`).
    pub geometry: Option<Result<super::reads::Rect, &'static str>>,
    /// The render-area narrowing outcome (`reach_area`), when the draw was refused its overwrite proof before geometry
    /// and a load was owed over its scissors' area.
    pub reach: Option<Result<CoverRect, &'static str>>,
    rejection: Option<(usize, Span, CoverRect, String)>,
}

/// Census names of the render-area narrowing to a draw's geometric reach (`reach_area`, `Group::color_overwrite`).
pub(super) mod reach_name {
    pub const NARROWED: &str = "color_reach_narrowed";
    pub const NOT_EXACT: &str = "color_reach_not_exact";
    pub const NO_SMALLER: &str = "color_reach_no_smaller_area";
    pub const NO_GAIN: &str = "color_reach_no_load_gain";
}

/// The render area a draw's geometry alone gives its instance. `rect` is the pixel rectangle `coverproof::must_rect_reach` found and
/// `inside` its answer that the draw can cover no sample outside it, so every cell of `area` (the scissors' box) outside `rect`
/// is untouched by the draw and keeps its bytes (VkRenderingInfo: renderArea is the area "affected by the render pass instance").
/// Where `rect` sticks out of `area` only the part inside `area` is reached. Any other shape answers by name, never a guess.
pub(super) fn reach_area(rect: super::reads::Rect, inside: bool, area: CoverRect) -> Result<CoverRect, &'static str> {
    if !inside {
        return Err(reach_name::NOT_EXACT);
    }
    let clipped = (rect.0.max(i64::from(area.0)), rect.1.max(i64::from(area.1)), rect.2.min(i64::from(area.2)), rect.3.min(i64::from(area.3)));
    super::narrowed_area(clipped, area).ok_or(reach_name::NO_SMALLER)
}

/// `reach_area` for the box the draw's own viewports and scissors hold (`reads::viewport_reach`): the render area a triangle draw gives its
/// instance where the vertex data cannot be read. Only the part of `area` the box reaches is opened; every pixel of `area` outside it is
/// written by nothing of this draw and keeps its bytes. Where the draw's primitives are not held by the viewport the answer is its name.
pub(super) fn viewport_area(state: &EmitState, area: CoverRect) -> Result<CoverRect, &'static str> {
    let (rect, inside) = super::reads::viewport_reach(state)?;
    reach_area(rect, inside, area)
}

#[cfg(test)]
#[test]
fn the_viewport_area_is_the_box_inside_the_render_area_and_a_named_refusal_otherwise() {
    let mut state = EmitState::default();
    state.topology = ash::vk::PrimitiveTopology::TRIANGLE_LIST;
    state.viewport = ash::vk::Viewport { x: 0.0, y: 0.0, width: 534.0, height: 98.0, min_depth: 0.0, max_depth: 1.0 }.into();
    state.scissor = ash::vk::Rect2D { offset: ash::vk::Offset2D { x: 0, y: 0 }, extent: ash::vk::Extent2D { width: 1920, height: 540 } };
    assert_eq!(viewport_area(&state, (0, 0, 1920, 540)), Ok((0, 0, 534, 98)));
    // The viewport already is the whole area: nothing smaller to open.
    assert_eq!(viewport_area(&state, (0, 0, 534, 98)), Err(reach_name::NO_SMALLER));
    // The same draw as a point list is not held by its viewport.
    state.topology = ash::vk::PrimitiveTopology::POINT_LIST;
    assert_eq!(viewport_area(&state, (0, 0, 1920, 540)), Err(super::reads::reach_why::PRIMITIVE));
}

/// Whether narrowing removed a refusal: some slot had holes over the wide area and has none over the narrow one.
/// A slot that still has holes keeps its refusal (`Plan::open` checks the narrow area again); nothing is hidden here.
pub(super) fn reach_gain(wide: &[Vec<Hole>], narrow: &[Vec<Hole>]) -> bool {
    wide.iter().zip(narrow).any(|(wide, narrow)| !wide.is_empty() && narrow.is_empty())
}

impl<'a> OpeningTrace<'a> {
    pub(super) fn new(cx: &Ctx<'_>, group: Option<&Group>, pair: &'a StagePair, regs: &'a Regs, issue: &'a Issue, instances: u32, select: ColorSelect) -> Option<Self> {
        if !cx.unrun.is_live() { return None; }
        let base = alias_probe::first_load_target()?;
        if !group?.colors.iter().flatten().any(|surface| surface.base == base) { return None; }
        Some(Self { base, pair, regs, issue, instances, select, coverage: None, geometry: None, reach: None, rejection: None })
    }

    /// What the log says of the geometry. The overwrite proof asks for it only after its register facts passed, so an
    /// unasked geometry is named with the proof's own refusal instead of looking like a failed geometry.
    fn geometry_note(&self) -> String {
        geometry_text(&self.geometry, self.coverage.as_ref().map(|(proof, _)| proof.draw))
    }

    pub(super) fn selects(&self, base: u64) -> bool {
        base == self.base
    }

    fn refuse(&mut self, slot: usize, read: Read, needed: CoverRect, preferred: CoverRect, area: CoverRect, holes: &[Hole]) {
        let Some(first) = holes.first() else { return };
        let extent = (read.surface.extent.width, read.surface.extent.height);
        // The whole attachment, or the exact reach the draw's geometry narrowed its render area to (`reach_area`): both are a load
        // the draw itself needs. Any other area is a speculative query.
        let narrowed = read.surface.base == self.base && matches!(self.reach, Some(Ok(reach)) if reach == area);
        if self.rejection.is_some() || !(selected_full_load(self.base, read.surface.base, extent, area) || narrowed) { return; }
        let request = Span { base: read.surface.base, lo: read.level, hi: read.level, first: read.layers.0, count: read.layers.1 };
        let affected = first.span.unwrap_or(request);
        let reasons: Vec<_> = holes.iter().take(4).map(|h| (h.name.as_str(), h.span, h.at)).collect();
        let facts = format!("request={request:x?} op=Load needed={needed:?} preferred={preferred:?} area={area:?} samples={} format={:?} reasons={reasons:x?} holes={}",
            read.samples, read.surface.format, holes.len());
        self.rejection = Some((slot, affected, area, facts));
    }

    pub(super) fn finish(&mut self, at: At, group: &Group, state: Option<&EmitState>, overwrite: Overwrite, rgb: bool, publish_cover: bool) {
        let Some((slot, affected, area, load)) = self.rejection.take() else { return };
        let kind = match self.issue {
            Issue::Auto(n) => ("auto", *n),
            Issue::Indexed { count, .. } => ("indexed", *count),
            Issue::Indirect { count, .. } => ("indirect", *count),
            Issue::Generated { count, .. } => ("generated", *count),
        };
        let blend_addr = 0x28780 + 4 * slot as u32;
        let blend_reg = self.regs.proven_addr(blend_addr).then(|| self.regs.ctx[((blend_addr - 0x28000) / 4) as usize]);
        let blend = state.map(|s| (s.colors[slot].enable, s.colors[slot].write_mask.as_raw()));
        let coverage = self.coverage.as_ref().map(|(proof, late)| (proof.draw, proof.slots[slot], proof.overwrite, proof.rgb, late));
        // These are prepared descriptor candidates. The refused draw never executes a shader invocation.
        let textures: Vec<_> = group.textures.iter().take(8).map(|((desc, array), surface)| (surface.base, array, desc)).collect();
        let buffers: Vec<_> = group.buffers.iter().take(8).map(|(range, _)| range).collect();
        let (vs, ps, presence) = (self.pair.vertex.code_hash, self.pair.pixel.as_ref().map(|p| p.code_hash), self.pair.presence);
        // The draw's own viewport and scissor and the render area they alone would give (`viewport_area`): the control for a load refused over
        // the whole scissors' box while the draw's pixels lie in a smaller proved part of it.
        let bounds = state.map(|s| (ash::vk::Viewport::from(s.viewport), s.scissor, s.topology, s.polygon_mode, viewport_area(s, area)));
        let facts = format!("{load} slot={slot} kind={kind:?} instances={} vs={vs:016x} ps={ps:016x?} pixel_input_presence={presence:#x} resolved_textures={textures:x?}/{} resolved_buffers={buffers:x?}/{} blend={blend:x?} blend_reg={blend_reg:x?} target_mask={:x} proof={coverage:?} geometry={} reach={:?} viewport_bounds={bounds:?} effective_overwrite={overwrite:?} rgb_allowed={rgb} publish_cover={publish_cover}",
            self.instances, group.textures.len(), group.buffers.len(), self.select.mask(slot), self.geometry_note(), self.reach);
        alias_probe::capture_first_load(at, affected, area, facts);
    }
}

fn geometry_text(geometry: &Option<Result<super::reads::Rect, &'static str>>, proof_draw: Option<&'static str>) -> String {
    match (geometry, proof_draw) {
        (Some(geometry), _) => format!("{geometry:?}"),
        (None, Some(draw)) => format!("not_asked_after_{draw}"),
        (None, None) => "not_evaluated".to_owned(),
    }
}

fn selected_full_load(selected: u64, base: u64, (width, height): (u32, u32), area: CoverRect) -> bool {
    base == selected && width != 0 && height != 0 && area == (0, 0, width, height)
}

#[cfg(test)]
#[test]
fn selected_full_load_requires_the_exact_attachment_area_and_base() {
    assert!(selected_full_load(0x1000, 0x1000, (3840, 2160), (0, 0, 3840, 2160)));
    assert!(!selected_full_load(0x1000, 0x2000, (3840, 2160), (0, 0, 3840, 2160)));
    assert!(!selected_full_load(0x1000, 0x1000, (3840, 2160), (0, 0, 3840, 1080)));
    assert!(!selected_full_load(0x1000, 0x1000, (3840, 2160), (1, 0, 3840, 2160)));
    assert!(!selected_full_load(0x1000, 0x1000, (0, 0), (0, 0, 0, 0)));
}

pub(super) struct Plan {
    pub area: CoverRect,
    pub colors: Vec<Option<(ash::vk::ImageView, ColorLoad)>>,
}

fn image_region(images: &mut dyn super::ImageStore, read: Read, layer: u32, area: Option<CoverRect>)
    -> Result<Option<(Region, CoverRect, (u32, u32))>, &'static str>
{
    let mut result = None;
    images.with_history(&mut |history| {
        let id = history.identity(read.surface)?;
        let layout = history.layout(id, read.surface.aspect)?;
        if layer >= layout.layers || layout.samples != read.samples || layout.layout.thick.is_some() {
            return Err("draw_write_layout_unproven");
        }
        let mip = layout.layout.mips.get(read.level as usize).ok_or("draw_write_layout_unproven")?;
        let extent = (mip.texel_w, mip.texel_h);
        let whole = (0, 0, extent.0, extent.1);
        let Some(reach) = super::color_cover::intersection(area.unwrap_or(whole), whole) else { return Ok(()) };
        let (offset, len) = if layout.layout.msaa.is_some() && read.level == 0 {
            (0, layout.stride)
        } else {
            layout.layout.level_bytes(read.level).ok_or("draw_write_layout_unproven")?
        };
        let base = u64::from(layer).checked_mul(layout.stride)
            .and_then(|delta| delta.checked_add(offset))
            .and_then(|delta| layout.plane.base.checked_add(delta))
            .ok_or("draw_write_layout_unproven")?;
        let bytes = super::GuestRange { base, len };
        if checked_end(bytes)? > checked_end(layout.plane)? {
            return Err("draw_write_layout_unproven");
        }
        let resource = Resource::Image { id, surface: read.surface,
            span: Span { base: read.surface.base, lo: read.level, hi: read.level, first: layer, count: 1 } };
        result = Some((Region { resource, bytes, rect: (reach != whole).then_some(reach), z: None, samples: None }, reach, extent));
        Ok(())
    })?;
    Ok(result)
}

fn layers_of(read: Read) -> Result<Range<u32>, &'static str> {
    let end = read.layers.0.checked_add(read.layers.1).filter(|end| *end > read.layers.0)
        .ok_or("draw_write_layers_unproven")?;
    Ok(read.layers.0..end)
}

/// Pins the colour attachments the pass loads (image regions only). No buffer is read here, so there is no upload of the CPU's bytes into an
/// engine-owned copy (`resolve::upload_cpu_bytes` answers 0 for an image region: a Vulkan image holds no bytes the CPU wrote into guest
/// memory, only the image store's own upload, `images`). `buffer_use(TransferDst)` therefore never runs from this file, so none runs inside a
/// rendering instance (vkCmdCopyBuffer is not allowed inside one). A buffer pin added here must record its upload before the instance begins,
/// or refuse as before.
///
/// G487 carry (a live call): a region whose history pin answers with a proof name (`resolve::carries`: a writer the engine skipped, no
/// version, a writer the game did not order before the load, `draw_attachment_input_pending`) is a reason the draw is tainted, with the
/// commands behind it as roots, and the next region is pinned. The load itself reads what the image holds in queue order, with no edge to
/// that writer. Any other name refuses as before (the draw's layout is not proven: no PC form). With no error the result is today's.
pub(super) fn pin_loads(cx: &mut Ctx<'_>, at: At, loads: &[Option<Read>], area: CoverRect) -> Result<(), &'static str> {
    use super::super::resource::{Access, Dependency};
    if loads.iter().all(Option::is_none) { return Ok(()); }
    let op = cx.io.rec.write_claims()?.operation(at, 1)?;
    let access = Access::Gpu { op, usage: Use::Color };
    let visibility = cx.io.arena.visibility()?;
    let carry = cx.unrun.carry();
    for &read in loads.iter().flatten() {
        for layer in layers_of(read)? {
            if let Some((region, _, _)) = image_region(cx.images, read, layer, Some(area))? {
                // The map can move between the declaration and this check: one retake after the map work, as the pins do.
                let ready = super::super::compute::retake_after_map_work(cx, "draw_attachment_load", |cx| {
                    let runs = super::super::resolve::resident_runs(cx.io.arena, cx.images, region)?;
                    visibility.check(access, region, &runs)
                }).and_then(|ready| if ready == Dependency::Ready { Ok(()) } else { Err("draw_attachment_input_pending") });
                if let Err(why) = ready {
                    if carry && (super::super::resolve::carries(why) || why == "draw_attachment_input_pending") {
                        let roots = cx.unrun.roots_or_unknown(region.bytes);
                        cx.unrun.taint_note(why, region.bytes.base, &roots);
                        continue;
                    }
                    return Err(why);
                }
            }
        }
    }
    Ok(())
}

/// A recorded draw with DCC on writes its compression words over the DCC range its registers name: tell the store of every colour slot
/// the draw writes (ALIAS-08). The same call follows an ordinary and a guarded draw: if the guard skips the draw, the words stay marked as
/// possibly rewritten, which only makes the store more careful.
pub(super) fn target_metas(images: &mut dyn super::super::issue::seam::ImageStore, regs: &Regs, writes: &[Option<Read>]) {
    for (slot, write) in writes.iter().enumerate() {
        if write.is_some() {
            images.target_meta_written(regs, slot as u32);
        }
    }
}

/// The live image store returns these under the same lock as its store.
/// Hold the legacy notification until the complete draw publishes successfully.
#[derive(Clone, Copy)]
struct ColorStamp {
    surface: Surface,
    range: super::GuestRange,
    layer: u64,
    home: u64,
}

#[derive(Default)]
pub(super) struct RecordedColors {
    stamps: [Option<ColorStamp>; 8],
}

impl RecordedColors {
    pub(super) fn record(&mut self, cx: &mut Ctx<'_>, cb: ash::vk::CommandBuffer,
        writes: &[Option<Read>], end: &std::sync::Arc<End>, at: At,
    ) {
        let mut recorder = ColorStampRecorder { rec: cx.io.rec, stamps: &mut self.stamps };
        cx.images.record_draw_stores(&mut recorder, cb, writes, end, at);
    }

    pub(super) fn publish(self, rec: &mut dyn Recorder, cb: ash::vk::CommandBuffer) {
        for stamp in self.stamps.into_iter().flatten() {
            rec.recorded_cell(cb, stamp.surface, 0, stamp.range, stamp.layer, stamp.home);
        }
    }
}

struct ColorStampRecorder<'a> {
    rec: &'a mut dyn Recorder,
    stamps: &'a mut [Option<ColorStamp>; 8],
}

impl Recorder for ColorStampRecorder<'_> {
    fn reserved_color(&self, surface: Surface) -> bool { self.rec.reserved_color(surface) }

    fn recorded_cell(&mut self, _: ash::vk::CommandBuffer, surface: Surface, index: u32,
        range: super::GuestRange, layer: u64, home: u64,
    ) {
        // record_draw_stores emits at most one cell for each of the eight MRTs.
        if index == 0 && let Some(slot) = self.stamps.iter_mut().find(|stamp| stamp.is_none()) {
            *slot = Some(ColorStamp { surface, range, layer, home });
        }
    }

    fn cmd(&mut self) -> ash::vk::CommandBuffer { self.rec.cmd() }
    fn buffer_use(&mut self, b: BufRef, u: Use) { self.rec.buffer_use(b, u); }
    fn image_use(&mut self, image: ash::vk::Image, aspect: ash::vk::ImageAspectFlags, u: Use) { self.rec.image_use(image, aspect, u); }
    fn cp_write(&mut self, dst: BufRef, words: &[u32]) -> Result<(), &'static str> { self.rec.cp_write(dst, words) }
    fn cp_copy(&mut self, src: BufRef, dst: BufRef) -> Result<(), &'static str> { self.rec.cp_copy(src, dst) }
    fn cp_fill(&mut self, dst: BufRef, value: u32) -> Result<(), &'static str> { self.rec.cp_fill(dst, value) }
    fn read_back(&mut self, src: BufRef, out: &mut [u8]) -> Result<(), &'static str> { self.rec.read_back(src, out) }
}

/// Reused across draws. The recorder checks the open batch at reservation and
/// again at issue. Keep reservations for the whole draw until its outputs
/// can be published together.
#[derive(Default)]
pub(super) struct DrawWrites {
    first: Option<(Claim, Range<usize>)>,
    pending: Vec<(Claim, Range<usize>)>,
    stores: Vec<Store>,
    /// The bytes each held claim pins (first pin's base to last pin's end), kept while its stores are. A colour attachment's pins are the
    /// whole resident cell, its stores only the texel bytes (`collect_stores`), so the stamp test compares against these.
    pinned: Vec<(Claim, super::GuestRange)>,
    bindings: Option<BindingProof>,
    backing: Vec<Backing>,
    recorded: Vec<RecordedWrite>,
    published: Vec<VersionId>,
}

impl DrawWrites {
    pub(super) fn set_bindings(&mut self, bindings: BindingProof) {
        debug_assert!(self.first.is_none() && self.bindings.is_none());
        self.bindings = Some(bindings);
    }

    pub(super) fn stamp_colors(&self, rec: &mut dyn Recorder, colors: &RecordedColors) -> Result<(), &'static str> {
        for (claim, stores) in self.first.iter().chain(&self.pending) {
            let pieces = &self.stores[stores.clone()];
            let Some(Store { region: Region { resource: Resource::Image { surface, span, .. }, .. }, .. }) = pieces.first() else { continue };
            if (span.lo, span.hi, span.first, span.count) != (0, 0, 0, 1) { continue; }
            // The stamp is the image's whole live cell: it is matched by what the claim pins (the full resident cell), not by its stores,
            // which are the texel bytes only and end short of the cell wherever the cell has allocation padding.
            let pins = self.pinned.iter().find(|(held, _)| held == claim).map(|&(_, bytes)| bytes);
            if let Some(stamp) = colors.stamps.iter().flatten().find(|stamp| stamp.surface == *surface)
                && pins_are_the_cell(pins, stamp.range)
            {
                rec.write_image_stamps(*claim, stamp.home, stamp.layer)?;
            }
        }
        Ok(())
    }

    pub(super) fn image(
        &mut self, cx: &mut Ctx<'_>, cb: ash::vk::CommandBuffer, op: Operation, output: u32,
        usage: Use, read: Read, area: Option<CoverRect>, overwrite: super::super::images::Must, content: Content,
    ) -> Result<(), &'static str> {
        self.image_access(cx, cb, op, output, usage, read, area, overwrite, content, false)
    }

    pub(super) fn image_access(
        &mut self, cx: &mut Ctx<'_>, cb: ash::vk::CommandBuffer, op: Operation, output: u32,
        usage: Use, read: Read, area: Option<CoverRect>, overwrite: super::super::images::Must, content: Content,
        reads_old: bool,
    ) -> Result<(), &'static str> {
        for layer in layers_of(read)? {
            if let Some((region, reach, extent)) = image_region(cx.images, read, layer, area)? {
                let coverage = super::color_cover::write_coverage(overwrite, reach, extent);
                let load = super::reads::storage_load(reads_old || coverage != Coverage::Whole);
                self.reserve(cx, cb, WriteDeclaration { op, output, usage, reach: region, load, overwrite: coverage }, content)?;
            }
        }
        Ok(())
    }

    pub(super) fn reserve(
        &mut self, cx: &mut Ctx<'_>, cb: ash::vk::CommandBuffer, declaration: WriteDeclaration, content: Content,
    ) -> Result<(), &'static str> {
        declaration.validate()?;
        self.backing.clear();
        let start = self.stores.len();
        // A color attachment's store is the bytes its texels occupy, never the allocation padding around them: another image's
        // live version over the padding keeps its contents (`AliasInvalidation::resident_stores`). Its pins are still the whole resident
        // cell (Vulkan binds the attachment's memory whole). Anything else is the whole cell for both.
        let color = declaration.usage == Use::Color;
        let mut dropped = false;
        let result = cx.images.with_aliases(&mut |aliases| {
            dropped = collect_stores(aliases, cx.io.arena, &declaration, content, color, &mut self.stores, &mut self.backing)?;
            Ok(())
        });
        if result.is_ok() && dropped {
            // A write wholly over blocks of a sparse image that have no memory: the device drops it (Vulkan `residencyNonResidentStrict`), so it has no
            // store, no claim and publishes no version. The draw runs; a later read of those blocks is the device's value (`SourceFrom::DeviceValue`).
            note_dropped_write(declaration.reach);
            return Ok(());
        }
        let claim = result.and_then(|()| {
            if self.stores.len() == start {
                return Err("resource_missing_backing");
            }
            let claims = cx.io.rec.write_claims()?;
            let prepared = BindingProof::Prepared(declaration.op);
            let claim = claims.declare(declaration, self.bindings.as_ref().unwrap_or(&prepared))?;
            if let Err(why) = claims.reserve(claim, cb, &self.backing) {
                let _ = claims.cancel(claim);
                return Err(why);
            }
            Ok(claim)
        }).inspect_err(|_| self.stores.truncate(start))?;
        self.pinned.push((claim, pinned_bytes(&self.backing)));
        let pending = (claim, start..self.stores.len());
        if self.first.is_none() {
            self.first = Some(pending);
        } else {
            self.pending.push(pending);
        }
        Ok(())
    }

    pub(super) fn cancel(&mut self, rec: &mut dyn super::Recorder) {
        self.bindings = None;
        self.stores.clear();
        self.pinned.clear();
        if self.first.is_none() && self.pending.is_empty() {
            return;
        }
        if let Ok(claims) = rec.write_claims() {
            for (claim, _) in self.first.take().into_iter().chain(self.pending.drain(..)) {
                let _ = claims.cancel(claim);
            }
        } else {
            self.first = None;
            self.pending.clear();
        }
    }

    pub(super) fn finish(&mut self, cx: &mut Ctx<'_>, cb: ash::vk::CommandBuffer) -> Result<(), &'static str> {
        self.finish_checked(cx, cb, None)
    }

    pub(super) fn finish_checked(
        &mut self, cx: &mut Ctx<'_>, cb: ash::vk::CommandBuffer, lookup: Option<super::resolve::validation::SharedLookup>,
    ) -> Result<(), &'static str> {
        let bindings = self.bindings.take();
        if self.first.is_none() {
            return Ok(());
        }
        self.recorded.clear();
        let claims = match cx.io.rec.write_claims() {
            Ok(claims) => claims,
            Err(why) => {
                self.first = None;
                self.pending.clear();
                self.stores.clear();
                self.pinned.clear();
                return Err(why);
            }
        };
        self.pending.reverse();
        while let Some((claim, stores)) = self.first.take().or_else(|| self.pending.pop()) {
            let first = self.recorded.len();
            let expected = stores.len();
            if let Err(why) = claims.recorded(claim, cb, &self.stores[stores], &mut self.recorded) {
                let _ = claims.cancel(claim);
                self.cancel(cx.io.rec);
                self.recorded.clear();
                return Err(why);
            }
            if self.recorded.len() - first != expected {
                self.cancel(cx.io.rec);
                self.recorded.clear();
                return Err("draw_store_receipt_missing");
            }
        }
        self.stores.clear();
        self.pinned.clear();
        let expected_ticket = match &bindings {
            Some(BindingProof::Dynamic(ticket)) => Some(ticket),
            _ => None,
        };
        if self.recorded.iter().any(|write| write.lookup() != expected_ticket) {
            self.recorded.clear();
            return Err("draw_store_lookup_receipt_mismatch");
        }
        if let Some(storage) = lookup {
            let ticket = expected_ticket.ok_or("draw_store_lookup_receipt_mismatch")?.clone();
            let writes = std::mem::take(&mut self.recorded);
            return cx.io.rec.defer_lookup(super::resolve::validation::DeferredLookup { storage, ticket, writes });
        }
        if expected_ticket.is_some() {
            return Err("draw_store_lookup_receipt_mismatch");
        }
        let count = self.recorded.len();
        self.published.clear();
        cx.io.rec.publish_resource_writes(&mut self.recorded, None, &mut self.published)?;
        if !self.recorded.is_empty() || self.published.len() != count {
            return Err("draw_store_receipt_missing");
        }
        Ok(())
    }
}

impl Plan {
    /// Preserve the full common area when every loaded slot has proof for it.
    /// A restricted render area is safe only if it contains every active scissor.
    pub(super) fn open<const OBSERVE: bool>(
        cx: &mut Ctx<'_>, named: &mut BTreeSet<(u64, String)>, reads: &[Option<Read>],
        clears: &[Option<[u32; 4]>], needed: CoverRect, preferred: CoverRect,
        evidence: Option<&mut super::allwhy::Evidence>,
        shadow: Option<&mut DrawVisit<'_>>,
    ) -> Result<Self, &'static str> {
        Self::open_with_load_check::<OBSERVE>(cx, named, reads, clears, needed, preferred, evidence, shadow,
            diagnostic_load::<OBSERVE>)
    }

    /// `open`, for a draw whose proof says which uncleared slots it overwrites whole (`color_cover::prove`): those take
    /// `ColorLoad::DontCare`. `Overwrite::NONE` is `open` exactly.
    pub(super) fn open_proved<const OBSERVE: bool>(
        cx: &mut Ctx<'_>, named: &mut BTreeSet<(u64, String)>, reads: &[Option<Read>],
        clears: &[Option<[u32; 4]>], needed: CoverRect, preferred: CoverRect, overwrite: Overwrite,
        evidence: Option<&mut super::allwhy::Evidence>,
        shadow: Option<&mut DrawVisit<'_>>, trace: Option<&mut OpeningTrace<'_>>,
    ) -> Result<Self, &'static str> {
        Self::open_with_overwrite::<OBSERVE>(cx, named, reads, clears, needed, preferred, overwrite, evidence, shadow,
            diagnostic_load::<OBSERVE>, trace)
    }

    pub(super) fn open_with_load_check<const OBSERVE: bool>(
        cx: &mut Ctx<'_>, named: &mut BTreeSet<(u64, String)>, reads: &[Option<Read>],
        clears: &[Option<[u32; 4]>], needed: CoverRect, preferred: CoverRect,
        evidence: Option<&mut super::allwhy::Evidence>,
        shadow: Option<&mut DrawVisit<'_>>,
        check_load: impl FnMut(bool, bool, &[Hole], u8, u64, Option<&AttachmentRead>, Option<&mut DrawVisit<'_>>) -> bool,
    ) -> Result<Self, &'static str> {
        Self::open_with_overwrite::<OBSERVE>(cx, named, reads, clears, needed, preferred, Overwrite::NONE, evidence, shadow, check_load, None)
    }

    fn open_with_overwrite<const OBSERVE: bool>(
        cx: &mut Ctx<'_>, named: &mut BTreeSet<(u64, String)>, reads: &[Option<Read>],
        clears: &[Option<[u32; 4]>], needed: CoverRect, preferred: CoverRect, overwrite: Overwrite,
        mut evidence: Option<&mut super::allwhy::Evidence>,
        mut shadow: Option<&mut DrawVisit<'_>>,
        mut check_load: impl FnMut(bool, bool, &[Hole], u8, u64, Option<&AttachmentRead>, Option<&mut DrawVisit<'_>>) -> bool,
        mut trace: Option<&mut OpeningTrace<'_>>,
    ) -> Result<Self, &'static str> {
        // A slot the draw is proved to overwrite whole, with no game clear (a clear always wins), whose area lies inside the
        // proved cover: it reads nothing, so it has no load to prove. Any other slot keeps today's decision.
        // When the cover does not hold the preferred (wider) area and the slot's old contents are fully proved there, the load
        // stays: DONT_CARE would narrow the instance to the needed area and end the sharing of one pass between scissors.
        let candidate: [bool; 8] = std::array::from_fn(|i| {
            overwrite.has(i) && clears.get(i).is_some_and(Option::is_none) && reads.get(i).is_some_and(Option::is_some) && overwrite.holds(needed)
        });
        let dont_care: [bool; 8] = if candidate.contains(&true) {
            let all: [Option<Read>; 8] = std::array::from_fn(|i| {
                reads.get(i).copied().flatten().filter(|_| clears.get(i).is_some_and(Option::is_none))
            });
            let held = overwrite.holds(preferred);
            let proved_wide = if held { Vec::new() } else { cx.images.color_pass_holes(&all[..reads.len()], preferred) };
            std::array::from_fn(|i| candidate[i] && (held || proved_wide.get(i).is_some_and(|holes| !holes.is_empty())))
        } else {
            [false; 8]
        };
        // The area the loaded slots prefer may be wider than the cover: a DONT_CARE slot is proved for the needed area only.
        let preferred = if dont_care.iter().any(|&d| d) && !overwrite.holds(preferred) { needed } else { preferred };
        let loads: [Option<Read>; 8] = std::array::from_fn(|i| {
            reads.get(i).copied().flatten().filter(|_| clears[i].is_none() && !dont_care[i])
        });
        let loads = &loads[..reads.len()];
        if reads.is_empty() {
            if OBSERVE && let Some(visit) = &mut shadow {
                visit.check(AREA, 0, Outcome::NotApplicable("no_color_attachments"), None);
            }
            return Ok(Self { area: needed, colors: Vec::new() });
        }
        let full = cx.images.color_pass_holes(loads, preferred);
        let (area, holes) = if prefer_area::<OBSERVE>(needed, preferred, &full, shadow.as_deref_mut()) {
            if OBSERVE && needed != preferred && let Some(visit) = &mut shadow {
                let narrow = cx.images.color_pass_holes(loads, needed);
                visit.guarded("preferred_area_not_selected", |visit| what_if_loads(cx, loads, needed, &narrow, false, visit));
            }
            (preferred, full)
        } else {
            if OBSERVE && let Some(visit) = &mut shadow {
                what_if_loads(cx, loads, preferred, &full, true, visit);
            }
            (needed, cx.images.color_pass_holes(loads, needed))
        };
        let mut refused = false;
        let unknown = if loads.iter().any(Option::is_some) {
            let writers = cx.unrun.unknown();
            !load_writers_known::<OBSERVE>(writers, shadow.as_deref_mut())
        } else {
            if OBSERVE && let Some(visit) = &mut shadow {
                visit.check(UNKNOWN_WRITER, 0, Outcome::NotApplicable("no_color_load"), Some(cx.unrun.unknown()));
            }
            false
        };
        if OBSERVE && let Some(visit) = &mut shadow {
            what_if_loads(cx, loads, area, &holes, area == preferred, visit);
        }
        // G487: the commands behind an unknown writer are the roots of the reason when the load carries (a live call, or `--run-all`).
        let carry = cx.unrun.carry();
        let live_carry = carry && !cx.unrun.run_all();
        let unknown_roots = if unknown && carry { cx.unrun.unknown_roots() } else { Vec::new() };
        // WhatIf: the command's executed-write view at its read position (absent in every other replay).
        let writers = if OBSERVE { shadow.as_deref().and_then(|visit| visit.scope.attachment_writers.clone()) } else { None };
        let mut colors = Vec::with_capacity(reads.len());
        for (slot, ((read, clear), holes)) in reads.iter().zip(clears).zip(holes).enumerate() {
            let Some(read) = read else {
                colors.push(None);
                continue;
            };
            if dont_care[slot] {
                if OBSERVE && let Some(visit) = shadow.as_deref_mut() {
                    report_diagnostic_load(visit, slot as u8, read.surface.base, false);
                }
                colors.push(Some((read.surface.view, ColorLoad::DontCare)));
                continue;
            }
            if OBSERVE && clear.is_none() && cx.unrun.run_all()
                && cx.images.replay_map_order_unproven(read.surface.base, Some(read.surface.image))
            {
                cx.unrun.taint_note(crate::gpu::native_frame::images::name::PRT_REPLAY_MAP_ORDER_UNPROVEN, read.surface.base, &[]);
            }
            if OBSERVE && clear.is_none() {
                let evidence = evidence.as_deref_mut().expect("run-all evidence");
                for layer in read.layers.0..read.layers.0.saturating_add(read.layers.1) {
                    cx.images.observe_attachment_history(&read.surface, read.level, layer, area, evidence);
                }
                if unknown {
                    evidence.dependency(refusal::UNRUN_WRITER_READ, cx.unrun.unknown_roots());
                }
                for hole in &holes {
                    evidence.attachment_hole(hole);
                    evidence.caused_by(refusal::COLOR_LOAD_UNPROVEN, &hole.name);
                }
            }
            // A LOAD reads the attachment's cells: ask the log for their producer. A CLEAR reads nothing.
            let mut game = super::allwhy::what_if::game_memory::Tally::default();
            let writer = writers.as_ref().filter(|_| OBSERVE && clear.is_none()).map(|view| {
                super::allwhy::what_if::wifdraw::attach_t::attachment_writer(view, &cx.images.attachment_cells(&read.surface, read.layers), &mut game)
            });
            // The LOAD's cells no executed command wrote are the game's own memory: one counted line of the command.
            if let Some(visit) = shadow.as_deref_mut() {
                visit.scope.game_memory.add(Some(visit.at), &game);
            }
            // fixm3b1b: the same answer is the T input of the command's clean-inputs decision.
            if let (Some(writer), Some(visit)) = (writer.as_ref(), shadow.as_deref_mut()) {
                visit.scope.command_load_writers.push(writer.clone());
            }
            let diagnostic = check_load(clear.is_some(), unknown, &holes, slot as u8,
                read.surface.base, writer.as_ref(), shadow.as_deref_mut());
            if diagnostic && live_carry {
                // G487: a live LOAD whose old contents nothing proved is a real LOAD of what the image holds in queue order (never the
                // diagnostic clear, which is `--run-all`'s). The reasons are noted and the draw runs: no hole is booked (a booked hole
                // would make the command a refusal) and `refused` stays false.
                carry_load::<OBSERVE>(cx, named, *read, unknown, &unknown_roots, holes, evidence.as_deref_mut(),
                    shadow.as_deref_mut().map(|visit| (visit, slot as u8)));
                colors.push(Some((read.surface.view, ColorLoad::Load)));
                continue;
            }
            let load = if diagnostic {
                if !unknown && let Some(trace) = trace.as_deref_mut() {
                    trace.refuse(slot, *read, needed, preferred, area, &holes);
                }
                if unknown {
                    let base = read.surface.base;
                    if cx.unrun.run_all() {
                        cx.unrun.taint_note(refusal::UNRUN_WRITER_READ, base, &unknown_roots);
                    }
                    if named.insert((base, refusal::UNRUN_WRITER_READ.into())) {
                        let mut hole = Hole::new(refusal::UNRUN_WRITER_READ, base);
                        hole.span = Some(super::super::issue::seam::Span {
                            base, lo: 0, hi: 0, first: read.layers.0, count: read.layers.1,
                        });
                        if OBSERVE {
                            evidence.as_deref_mut().expect("run-all evidence").emitted_attachment(&hole);
                        }
                        cx.io.holes.hole(hole);
                    }
                }
                if !color_load_proved::<false>(&holes, 0, None, None) {
                    name_holes::<OBSERVE>(cx, named, *read, holes, evidence.as_deref_mut(), shadow.as_deref_mut().map(|visit| (visit, slot as u8)));
                }
                super::super::live::trace_attachment(if unknown { refusal::UNRUN_WRITER_READ } else { refusal::COLOR_LOAD_UNPROVEN }, "attachment_load",
                    read.surface.base, read.level, read.layers);
                refused = true;
                ColorLoad::Diagnostic
            } else {
                clear.map_or(ColorLoad::Load, ColorLoad::Clear)
            };
            colors.push(Some((read.surface.view, load)));
        }
        if refused && !cx.unrun.run_all() {
            return Err(if unknown { refusal::UNRUN_WRITER_READ } else { refusal::COLOR_LOAD_UNPROVEN });
        }
        Ok(Self { area, colors })
    }
}

#[inline]
fn preferred_area_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, needed: CoverRect, preferred: CoverRect, holes: &[Vec<Hole>],
) -> bool {
    if needed == preferred {
        return rdna::decide!(P, evaluation, "draw.color_pass.preferred_area.same_area", true);
    }
    if holes.iter().all(|holes| color_load_proved::<false>(holes, 0, None, None)) {
        rdna::decide!(P, evaluation, "draw.color_pass.preferred_area.full_area", true)
    } else {
        rdna::decide!(P, evaluation, "draw.color_pass.preferred_area.required_area", false)
    }
}

#[inline]
fn choose_preferred_area<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, needed: CoverRect, preferred: CoverRect, holes: &[Vec<Hole>],
) -> bool {
    let chosen = preferred_area_predicate(evaluation, needed, preferred, holes);
    rdna::consume_decision!(P, evaluation, "draw.color_pass.preferred_area.consume", chosen)
}

fn prefer_area<const REPORT: bool>(needed: CoverRect, preferred: CoverRect, holes: &[Vec<Hole>], visit: Option<&mut DrawVisit<'_>>) -> bool {
    if REPORT && let Some(visit) = visit {
        let class = if needed == preferred { "same_area" } else { "larger_area" };
        let preserve = if let Some(mut evaluation) = visit.exact_guard_evaluation(AREA.id(), 0, Some(class)) {
            choose_preferred_area(&mut evaluation, needed, preferred, holes)
        } else {
            choose_preferred_area(&mut rdna::seal::Evaluation::off(), needed, preferred, holes)
        };
        visit.check(AREA, 0, Outcome::Selector { taken: preserve, route: "preferred_color_area" }, None);
        return preserve;
    }
    choose_preferred_area(&mut rdna::seal::Evaluation::off(), needed, preferred, holes)
}

#[inline]
fn color_writer_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, unknown_writers: u64,
) -> bool {
    if unknown_writers == 0 {
        rdna::decide!(P, evaluation, "draw.color_pass.unknown_writer.bounded", true)
    } else {
        rdna::decide!(P, evaluation, "draw.color_pass.unknown_writer.unbounded", false)
    }
}

#[inline]
fn color_writer_admission<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, unknown_writers: u64,
) -> bool {
    let known = color_writer_predicate(evaluation, unknown_writers);
    rdna::consume_decision!(P, evaluation, "draw.color_pass.unknown_writer.consume", known)
}

#[inline]
fn load_writers_known<const OBSERVE: bool>(writers: u64, visit: Option<&mut DrawVisit<'_>>) -> bool {
    use rdna::seal::{Provenance, RowKey};
    const ROW: RowKey<'static> = RowKey { family: "wifdraw", owner: "draw/color_pass.rs::Plan::open",
        check: "draw.color_pass.unknown_writer", part: "predicate part", prerequisite: "at least one LOAD slot" };
    if OBSERVE && let Some(visit) = visit {
        let known = if let Some(mut evaluation) = visit.evaluation(ROW, "command_entry_writer_book", "load_writers",
            Provenance::Exact { facts: "unknown refused-writer count in the actual command-entry book" },
            0, "color_load_writer")
        {
            color_writer_admission(&mut evaluation, writers)
        } else {
            color_writer_admission(&mut rdna::seal::Evaluation::off(), writers)
        };
        visit.check(UNKNOWN_WRITER, 0, Outcome::Exact(known), Some(writers));
        return known;
    }
    color_writer_admission(&mut rdna::seal::Evaluation::off(), writers)
}

pub(super) const DIAGNOSTIC_LOAD_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifdraw", owner: "draw/color_pass.rs::Plan::open", check: "draw.color_pass.diagnostic_load",
    part: "predicate part", prerequisite: "bound slot and strict LOAD result",
};
const DIAGNOSTIC_LOAD_SLOTS: [&str; 8] = [
    "slot0", "slot1", "slot2", "slot3", "slot4", "slot5", "slot6", "slot7",
];

#[inline]
fn diagnostic_color_load<P: rdna::seal::EvaluationPolicy, const RESOLVE: bool>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, clear: bool, unknown: bool, holes: &[Hole],
) -> bool {
    // VkAttachmentLoadOp: LOAD preserves "the previous contents of the image
    // within the render area". CLEAR sets that area "to a uniform value".
    if clear {
        if RESOLVE {
            return rdna::decide!(P, evaluation, "draw.resolve.source_load_plan.game_clear", false);
        }
        return rdna::decide!(P, evaluation, "draw.color_pass.diagnostic_load.clear", false);
    }
    if unknown || !color_load_proved::<false>(holes, 0, None, None) {
        if RESOLVE {
            return rdna::decide!(P, evaluation, "draw.resolve.source_load_plan.diagnostic_clear", true);
        }
        rdna::decide!(P, evaluation, "draw.color_pass.diagnostic_load.diagnostic", true)
    } else {
        if RESOLVE {
            return rdna::decide!(P, evaluation, "draw.resolve.source_load_plan.load", false);
        }
        rdna::decide!(P, evaluation, "draw.color_pass.diagnostic_load.proved", false)
    }
}

#[inline]
fn adopt_diagnostic_color_load<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, clear: bool, unknown: bool, holes: &[Hole],
) -> bool {
    let diagnostic = diagnostic_color_load::<P, false>(evaluation, clear, unknown, holes);
    rdna::consume_decision!(P, evaluation, "draw.color_pass.diagnostic_load.consume", diagnostic)
}

#[inline]
pub(super) fn adopt_resolve_load<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, clear: bool, unknown: bool, holes: &[Hole],
) -> bool {
    let diagnostic = diagnostic_color_load::<P, true>(evaluation, clear, unknown, holes);
    rdna::consume_decision!(P, evaluation, "draw.resolve.source_load_plan.consume", diagnostic)
}

/// A LOAD slot's producer in the executed-write log, or the named attribution refusal.
pub(super) type AttachmentRead = Result<super::allwhy::what_if::wifdraw::attach_t::AttachmentWriter, &'static str>;

/// The T evaluation of a load decision when its cells have one known producer; the refusal is reported.
pub(super) fn attachment_evaluation<'a>(
    visit: &'a mut DrawVisit<'_>, row: rdna::seal::RowKey<'static>, writer: Option<&AttachmentRead>, slot: u8, base: u64,
    specialization: &'static str,
) -> Option<rdna::seal::Evaluation<'a, rdna::seal::On>> {
    use super::allwhy::what_if::wifdraw::attach_t::{ATTACHMENT_CLASS, ATTACHMENT_SCENARIO};
    match writer? {
        Ok(writer) => visit.resource_evaluation(row, ATTACHMENT_SCENARIO, ATTACHMENT_CLASS, writer.provenance.clone(),
            writer.generation, 0, specialization),
        Err(why) => {
            visit.check(DIAGNOSTIC, slot, Outcome::Unresolved(why), Some(base));
            None
        }
    }
}

pub(super) fn report_diagnostic_load(visit: &mut DrawVisit<'_>, slot: u8, base: u64, diagnostic: bool) {
    visit.check(DIAGNOSTIC, slot, Outcome::Selector { taken: diagnostic, route: "color_load_diagnostic" }, Some(base));
}

fn diagnostic_load<const REPORT: bool>(clear: bool, unknown: bool, holes: &[Hole], slot: u8, base: u64,
    writer: Option<&AttachmentRead>, visit: Option<&mut DrawVisit<'_>>,
) -> bool {
    if REPORT && let Some(visit) = visit {
        let diagnostic = if let Some(mut evaluation) = attachment_evaluation(visit, DIAGNOSTIC_LOAD_ROW, writer, slot, base, "color_pass_load") {
            adopt_diagnostic_color_load(&mut evaluation, clear, unknown, holes)
        } else if let Some(mut evaluation) = visit.evaluation(
            DIAGNOSTIC_LOAD_ROW, "observed_load_plan", DIAGNOSTIC_LOAD_SLOTS[slot as usize],
            rdna::seal::Provenance::Exact { facts: "bound slot, clear availability and current native LOAD proof" },
            0, "color_pass_load",
        ) {
            adopt_diagnostic_color_load(&mut evaluation, clear, unknown, holes)
        } else {
            adopt_diagnostic_color_load(&mut rdna::seal::Evaluation::off(), clear, unknown, holes)
        };
        report_diagnostic_load(visit, slot, base, diagnostic);
        return diagnostic;
    }
    adopt_diagnostic_color_load(&mut rdna::seal::Evaluation::off(), clear, unknown, holes)
}

#[inline]
fn color_load_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, holes: &[Hole],
) -> bool {
    if holes.is_empty() {
        rdna::decide!(P, evaluation, "draw.color_pass.load.covered", true)
    } else {
        rdna::decide!(P, evaluation, "draw.color_pass.load.uncovered", false)
    }
}

#[inline]
fn admit_color_load<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, holes: &[Hole],
) -> bool {
    let loaded = color_load_predicate(evaluation, holes);
    rdna::consume_decision!(P, evaluation, "draw.color_pass.load.admission", loaded)
}

#[inline]
fn color_load_proved<const REPORT: bool>(holes: &[Hole], part: u8, base: Option<u64>, visit: Option<&mut DrawVisit<'_>>) -> bool {
    let proved = admit_color_load(&mut rdna::seal::Evaluation::off(), holes);
    if REPORT && let Some(visit) = visit {
        visit.check(LOAD, part, Outcome::Exact(proved), base);
    }
    proved
}

fn what_if_missing_color_writer(holes: &[Hole], part: u8, base: u64, visit: &mut DrawVisit<'_>) {
    // The writer output can cover every cell in the proved view, area and
    // layers, or can leave at least one hole. LOAD only inspects emptiness.
    // A pending store with known coverage is handled by the attachment ledger.
    let mut probe = |holes: &[Hole], class| {
        if let Some(mut evaluation) = visit.color_load_evaluation(part, class) {
            admit_color_load(&mut evaluation, holes)
        } else {
            color_load_proved::<false>(holes, 0, None, None)
        }
    };
    let covered = probe(&[], "all_cells_covered");
    let uncovered = probe(&holes[..1], "uncovered_cell");
    visit.check(LOAD, part, Outcome::Assumed {
        pass: covered, proof: "ordered_store_covers_same_attachment_cells",
    }, Some(base));
    visit.guarded("ordered_store_output_for_same_attachment_cells", |visit| {
        let pass_bits = u64::from(covered) | (u64::from(uncovered) << 1);
        visit.check(LOAD, part, Outcome::Finite { encodings: 2, pass_bits }, Some(base));
    });
}

fn what_if_loads(cx: &Ctx<'_>, loads: &[Option<Read>], area: CoverRect, holes: &[Vec<Hole>], preferred: bool, visit: &mut DrawVisit<'_>) {
    // VkAttachmentLoadOp: "the previous contents of the image within the render area will be preserved".
    for (slot, (read, holes)) in loads.iter().zip(holes).enumerate() {
        let part = slot as u8 | (u8::from(preferred) << 3);
        let Some(read) = read else {
            visit.check(LOAD, part, Outcome::NotApplicable("attachment_clear_or_unbound"), None);
            continue;
        };
        cx.images.what_if_color_attachment(&read.surface, read.level, read.layers, area, part, visit);
        let proved = color_load_proved::<true>(holes, part, Some(read.surface.base), Some(visit));
        if !proved && holes.iter().all(|hole| hole.name == super::hole::READ_BEFORE_WRITE) {
            what_if_missing_color_writer(holes, part, read.surface.base, visit);
        }
    }
}

/// G487 carry (a live call): a colour LOAD whose old contents nothing proved. The draw loads what the image holds as the queue left it and
/// is tainted by the reasons noted here: `unrun_writer_read` when a writer of unknown reach was skipped (roots: those commands), and
/// `color_attachment_load_unproven` (roots: the commands that may have written the image). A level no command wrote at all (no roots) is
/// uploaded once from the game's memory (`ImageStore::carry_contents`, the image store's existing upload route); a store that cannot
/// give it answers by name, and that name is a reason too. The colour pass is opened outside a rendering instance, so the upload is
/// recorded before the instance begins. Cost: one image-roots lookup per unproven loaded slot; nothing for a proven load.
#[allow(clippy::too_many_arguments)]
fn carry_load<const OBSERVE: bool>(
    cx: &mut Ctx<'_>, named: &mut BTreeSet<(u64, String)>, read: Read, unknown: bool, unknown_roots: &[u64], holes: Vec<Hole>,
    evidence: Option<&mut super::allwhy::Evidence>, shadow: Option<(&mut DrawVisit<'_>, u8)>,
) {
    let base = read.surface.base;
    if unknown {
        cx.unrun.taint_note(refusal::UNRUN_WRITER_READ, base, unknown_roots);
    }
    if !color_load_proved::<false>(&holes, 0, None, None) {
        let rootless = super::image_roots(cx, base, None).is_empty();
        name_holes::<OBSERVE>(cx, named, read, holes, evidence, shadow);
        if rootless && let Err(why) = cx.images.carry_contents(&mut cx.io, base, read.level, read.level, read.layers) {
            cx.unrun.taint_note(why, base, &[]);
        }
    }
}

fn name_holes<const OBSERVE: bool>(cx: &mut Ctx<'_>, named: &mut BTreeSet<(u64, String)>, read: Read, holes: Vec<Hole>, mut evidence: Option<&mut super::allwhy::Evidence>, mut shadow: Option<(&mut DrawVisit<'_>, u8)>) {
    if cx.unrun.carry() {
        // G487: the load carries (`--run-all`, or a live call): its reason is noted with the commands that may have written the image.
        let roots = super::image_roots(cx, read.surface.base, None);
        cx.unrun.taint_note(refusal::COLOR_LOAD_UNPROVEN, read.surface.base, &roots);
        if !cx.unrun.run_all() {
            // A live draw runs on it: a hole booked for it would make the command a refusal, and the census counts the reason instead.
            return;
        }
    } else if cx.unrun.is_replay() && !cx.unrun.records_uses() && let Some(h) = holes.iter().find(|h| h.name == super::hole::READ_BEFORE_WRITE || h.name == super::hole::IMAGE_CONTENTS_UNPROVEN) {
        // A live draw: the commands that may have written the image its load refused over go to the live engine, which hands them to the census with
        // the command's first hole when that hole is this image's (`live::note_load_roots`; this pass does not hold the command). Only a refused load,
        // so one image-contents lookup on the refusal path.
        let roots = super::image_roots(cx, h.addr, None);
        super::super::live::note_load_roots(h.addr, &roots);
    }
    for h in holes {
        let reported = if OBSERVE {
            shadow.as_mut().map(|(visit, slot)| (&mut **visit, *slot))
        } else { None };
        let key = (h.addr, h.name.clone());
        let new = if let Some((visit, slot)) = reported {
            let new = if let Some(mut evaluation) = visit.color_hole_evaluation(slot) {
                admit_hole_name(&mut evaluation, named, key)
            } else {
                admit_hole_name(&mut rdna::seal::Evaluation::off(), named, key)
            };
            visit.check(HOLE_NAME, slot, Outcome::Selector { taken: new, route: "emit_attachment_hole" }, Some(h.addr));
            new
        } else {
            admit_hole_name(&mut rdna::seal::Evaluation::off(), named, key)
        };
        if new {
            if OBSERVE {
                evidence.as_deref_mut().expect("run-all evidence").emitted_attachment(&h);
            }
            cx.io.holes.hole(h);
        }
    }
}

#[inline]
fn first_hole_name<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>,
    named: &mut BTreeSet<(u64, String)>, key: (u64, String),
) -> bool {
    if named.insert(key) {
        rdna::decide!(P, evaluation, "draw.color_pass.hole.first", true)
    } else {
        rdna::decide!(P, evaluation, "draw.color_pass.hole.duplicate", false)
    }
}

#[inline]
fn admit_hole_name<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>,
    named: &mut BTreeSet<(u64, String)>, key: (u64, String),
) -> bool {
    let first = first_hole_name(evaluation, named, key);
    rdna::consume_decision!(P, evaluation, "draw.color_pass.hole.admission", first)
}

#[cfg(test)]
pub(in crate::gpu::native_frame) fn seal_color_load_fixtures() -> rdna::seal::WitnessBatch {
    use super::allwhy::what_if::Scope;
    let at = At { queue: 0, submit: 1, seq: 2, packet: 0x20 };
    let mut scope = Scope::seal_fixture();
    let mut visit = DrawVisit { at, scope: &mut scope };
    let read = [Hole::new(super::hole::READ_BEFORE_WRITE, 0x4000)];
    let needed = (0, 0, 4, 4);
    let preferred = (0, 0, 8, 8);
    assert!(prefer_area::<true>(needed, needed, &[read.to_vec()], Some(&mut visit)));
    assert!(prefer_area::<true>(needed, preferred, &[Vec::new(), Vec::new()], Some(&mut visit)));
    assert!(!prefer_area::<true>(needed, preferred, &[Vec::new(), read.to_vec()], Some(&mut visit)));
    for part in 0..16 {
        what_if_missing_color_writer(&read, part, read[0].addr, &mut visit);
    }
    for slot in 0..8 {
        let mut named = BTreeSet::new();
        for (addr, name, first) in [(0x4000, "coverage", true), (0x4000, "coverage", false),
            (0x5000, "coverage", true), (0x4000, "refill", true)] {
            let mut evaluation = visit.color_hole_evaluation(slot).unwrap();
            assert_eq!(admit_hole_name(&mut evaluation, &mut named, (addr, name.to_owned())), first);
        }
    }
    scope.take_sealed()
}

/// The stores and the pins of one declared write. The pins (`backing`) are the runs of `declaration.reach` that have memory: the whole resident
/// cell, padding included, for every write (a Vulkan attachment's memory is bound whole, and the claim reserves and protects what is bound).
/// The stores are what the write publishes, one `Store` for each run: a colour attachment's are the bytes its texels occupy, never the
/// allocation padding around them (another image's live version over the padding keeps its contents,
/// `AliasInvalidation::resident_stores`); anything else is the whole cell. A write with no other image over its cell has the same runs for
/// both. Returns true when the declaration made no store because the whole reach is the device's value (`AliasInvalidation::device_value`):
/// the write is dropped, not refused. Any other declaration with no store keeps its refusal with the caller (`resource_missing_backing`).
/// `stores` and `backing` are only appended to. A colour write walks the map twice (pins, then stores); if the map moved between the two
/// walks the write is a retake (`cpu_write_mapping_changed`), never stores over one map and pins over another.
fn collect_stores(
    aliases: &dyn super::super::resource::AliasInvalidation, arena: &dyn super::super::issue::seam::Arena, declaration: &WriteDeclaration,
    content: Content, color: bool, stores: &mut Vec<Store>, backing: &mut Vec<Backing>,
) -> Result<bool, &'static str> {
    let start = stores.len();
    let mut push = |region: Region| {
        let overwrite = match (declaration.overwrite, region.rect) {
            (Coverage::Texels { rect, extent }, Some(piece)) => {
                super::color_cover::write_coverage(super::super::images::Must::Rect { rect, extent }, piece, extent)
            }
            (coverage, _) => coverage,
        };
        stores.push(Store { region, overwrite, content, origin: None });
    };
    if color {
        let first = backing.len();
        aliases.resident(arena, declaration.reach, &mut |_, run| { backing.push(run); Ok(()) })?;
        let map = backing.get(first).map(|run| run.mark.map);
        aliases.resident_stores(arena, declaration.reach, &mut |region, run| {
            if map != Some(run.mark.map) {
                return Err("cpu_write_mapping_changed");
            }
            push(region);
            Ok(())
        })?;
    } else {
        aliases.resident(arena, declaration.reach, &mut |region, run| {
            backing.push(run);
            push(region);
            Ok(())
        })?;
    }
    if stores.len() == start {
        return aliases.device_value(arena, declaration.reach);
    }
    Ok(false)
}

/// The bytes a claim's pins span: the first pin's base to the last pin's end (an empty range when it pins nothing, which no stamp matches).
fn pinned_bytes(pins: &[Backing]) -> super::GuestRange {
    let (Some(first), Some(last)) = (pins.first(), pins.last()) else { return super::GuestRange { base: 0, len: 0 } };
    let base = first.guest_range().base;
    let end = checked_end(last.guest_range()).unwrap_or(base);
    super::GuestRange { base, len: end.saturating_sub(base) }
}

/// Whether a claim's pins are exactly an image's live cell (a stamp's range): the stamp may be written for the claim only then.
fn pins_are_the_cell(pins: Option<super::GuestRange>, cell: super::GuestRange) -> bool {
    pins.is_some_and(|pins| pins.len != 0 && pins.base == cell.base
        && matches!((checked_end(pins), checked_end(cell)), (Ok(a), Ok(b)) if a == b))
}

/// One capped line per dropped write: which image and bytes, so a run shows how often the game writes blocks it holds no memory for.
fn note_dropped_write(reach: Region) {
    static LINES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    if LINES.fetch_add(1, Ordering::Relaxed) < 8 {
        crate::info!("NFRAME LIVE write_dropped_device_value reach={:#x}+{:#x} (every byte is a block of a sparse image with no memory bound)",
            reach.bytes.base, reach.bytes.len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::{self, Handle};

    #[test]
    fn n16f_color_handoff_distinguishes_fog_stores_from_tile_padding() {
        use super::super::super::detile::{NativeLayout, SurfaceDesc};
        let fog = NativeLayout::for_game(&SurfaceDesc { sw_mode: 9, format: 22, width: 27, height: 15,
            levels: 1, slices: 1, linear_pitch: None }).unwrap();
        let base = 0x10cbaf0000;
        let plane = super::super::GuestRange { base, len: fog.slice_size };
        let extent = vk::Extent3D { width: 27, height: 15, depth: 1 };
        let format = vk::Format::R32_UINT;
        let aspect = vk::ImageAspectFlags::COLOR;
        let layout = ImageLayout { format, aspect, extent, layers: 1, samples: 1,
            stride: fog.slice_size, plane, layout: std::sync::Arc::new(fog), metadata: [].into() };
        let surface = Surface { base, image: vk::Image::from_raw(7), view: vk::ImageView::from_raw(8),
            format, aspect, image_aspect: aspect, extent };
        let id = ImageId { logical: 1, incarnation: 1 };
        let cell = super::super::super::ranges::image_cell(id, &layout, surface, 0, 0).unwrap();
        assert_eq!(cell.bytes.len, 0x10000);
        let check = |rect, bytes| {
            let actual = attachment_store_bytes(&layout, Region { rect, bytes, ..cell }).unwrap().unwrap();
            let mut occupied = vec![false; cell.bytes.len as usize];
            let (x0, y0, x1, y1) = rect.unwrap_or((0, 0, 27, 15));
            for y in y0..y1 {
                for x in x0..x1 {
                    let offset = layout.layout.offset(0, 0, x, y);
                    for address in base + offset..base + offset + 4 {
                        if (bytes.base..bytes.base + bytes.len).contains(&address) {
                            occupied[(address - base) as usize] = true;
                        }
                    }
                }
            }
            let mut represented = vec![false; occupied.len()];
            for range in actual {
                for address in range.base..range.base + range.len {
                    let byte = &mut represented[(address - base) as usize];
                    assert!(!*byte);
                    *byte = true;
                }
            }
            assert_eq!(represented, occupied);
            represented.into_iter().filter(|byte| *byte).count()
        };
        assert_eq!(check(None, cell.bytes), 27 * 15 * 4);
        assert_eq!(check(Some((1, 1, 26, 14)), cell.bytes), 25 * 13 * 4);
        assert_eq!(check(None, super::super::GuestRange { base: base + 0xff00, len: 0x100 }), 0);
    }

    #[test]
    fn n16f_color_handoff_replacement_keeps_the_discard_guard() {
        use super::super::targets::ColorTarget;
        let mut regs = Regs::new();
        let other = Regs::new();
        let at = At { queue: 0, submit: 1, seq: 2, packet: 0x20 };
        let target = ColorTarget { slot: 0, base: 0x10000, width: 1280, height: 720,
            format: vk::Format::R16G16B16A16_SFLOAT, swz: 0, sw_mode: 27,
            slices: (0, 0), mip: 0, volume: false };
        let checked = || bind_replacement(&regs, at, target, || {
            assert!(attachment_replacement(&other, 0).is_none());
            assert!(attachment_replacement(&regs, 1).is_none());
            attachment_replacement(&regs, 0).is_some()
        });
        assert_eq!(checked(), (true, true));
        assert!(attachment_replacement(&regs, 0).is_none());
        regs.ctx[((0x2880c - 0x28000) / 4) as usize] = 0x50;
        let (proof, used) = bind_replacement(&regs, at, target, || attachment_replacement(&regs, 0));
        assert!(proof.is_none());
        assert!(!used);
    }

    #[test]
    fn colorload_opening_certificate_is_for_the_exact_slot_view_and_draw() {
        use super::super::super::images::Must;
        use super::super::targets::ColorTarget;
        let at = At { queue: 0, submit: 1, seq: 2, packet: 0x20 };
        let area = (4, 2, 12, 10);
        let surface = |base, handle| Surface {
            base,
            image: vk::Image::from_raw(handle),
            view: vk::ImageView::from_raw(handle + 1),
            format: vk::Format::R8_UNORM,
            extent: vk::Extent3D { width: 16, height: 16, depth: 1 },
            aspect: vk::ImageAspectFlags::COLOR,
            image_aspect: vk::ImageAspectFlags::COLOR,
        };
        let make_read = |base, handle| Read { surface: surface(base, handle), level: 1, layers: (2, 1), samples: 1 };
        let a = make_read(0x1000, 4);
        let b = make_read(0x2000, 6);
        let mut targets = Targets::default();
        for (i, r) in [a, b].iter().enumerate() {
            targets.colors[i] = Some(ColorTarget { slot: i as u8, base: r.surface.base,
                width: 16, height: 16, format: r.surface.format, swz: 0, sw_mode: 0,
                slices: (2, 2), mip: 1, volume: false });
        }
        let rect = Must::Rect { rect: area, extent: (16, 16) };
        for (ops, slots, written) in [
            ([ColorLoad::DontCare, ColorLoad::DontCare], 3, [rect, rect]),
            ([ColorLoad::DontCare, ColorLoad::Load], 3, [rect, Must::Nothing]),
            ([ColorLoad::Clear([0; 4]), ColorLoad::DontCare], 3, [Must::Nothing, rect]),
            ([ColorLoad::DontCare, ColorLoad::DontCare], 2, [Must::Nothing, rect]),
        ] {
            let plan = Plan { area, colors: vec![Some((a.surface.view, ops[0])), Some((b.surface.view, ops[1]))] };
            let mut end = End::new(at, 9);
            end.retain_opening_covers(&[Some(a), Some(b)], &targets, &plan, Overwrite { slots, cover: area });
            assert_eq!([end.first_cover(at, &a), end.first_cover(at, &b)], written);
            assert_eq!(end.first_cover(At { seq: 3, ..at }, &b), Must::Nothing);
            assert_eq!(end.first_cover(at, &Read { level: 0, ..b }), Must::Nothing);
            assert_eq!(end.first_cover(at, &Read { layers: (1, 1), ..b }), Must::Nothing);
            assert_eq!(end.first_cover(at, &Read { samples: 4, ..b }), Must::Nothing);
            let wrong_view = Surface { view: a.surface.view, ..b.surface };
            assert_eq!(end.first_cover(at, &Read { surface: wrong_view, ..b }), Must::Nothing);
        }
    }

    #[test]
    fn reach_area_is_the_geometry_clipped_to_the_scissors_and_only_when_exact() {
        let area = (0, 0, 1920, 540);
        // Positive: an exact rectangle inside the box, and one sticking out of it (only the part inside is reached).
        assert_eq!(reach_area((0, 0, 515, 73), true, area), Ok((0, 0, 515, 73)));
        assert_eq!(reach_area((-40, 10, 100, 80), true, area), Ok((0, 10, 100, 80)));
        assert_eq!(reach_area((1900, 500, 2400, 900), true, area), Ok((1900, 500, 1920, 540)));
        // Negative: a bound that is not exact never narrows, however small it looks.
        assert_eq!(reach_area((0, 0, 515, 73), false, area), Err(reach_name::NOT_EXACT));
        // The whole box, a rectangle covering more than the box, and a rectangle outside it leave nothing smaller.
        assert_eq!(reach_area((0, 0, 1920, 540), true, area), Err(reach_name::NO_SMALLER));
        assert_eq!(reach_area((-5, -5, 4000, 4000), true, area), Err(reach_name::NO_SMALLER));
        assert_eq!(reach_area((2000, 0, 2100, 10), true, area), Err(reach_name::NO_SMALLER));
        assert_eq!(reach_area((10, 10, 10, 50), true, area), Err(reach_name::NO_SMALLER));
    }

    #[test]
    fn reach_gain_needs_a_slot_whose_holes_the_narrow_area_removes() {
        let hole = || vec![Hole::new(super::super::hole::READ_BEFORE_WRITE, 0x4000)];
        // Positive: the only owed slot is proved over the narrow area.
        assert!(reach_gain(&[hole()], &[Vec::new()]));
        // Positive: one of two owed slots is enough to take the narrow area (the other keeps its refusal in `Plan::open`).
        assert!(reach_gain(&[hole(), hole()], &[hole(), Vec::new()]));
        // Negative: the holes are inside the reach, a slot with no hole owes nothing, and an empty request gains nothing.
        assert!(!reach_gain(&[hole()], &[hole()]));
        assert!(!reach_gain(&[Vec::new()], &[Vec::new()]));
        assert!(!reach_gain(&[], &[]));
    }

    #[test]
    fn an_unasked_geometry_is_named_by_the_refusal_that_came_first() {
        assert_eq!(geometry_text(&None, Some("color_cover_export")), "not_asked_after_color_cover_export");
        assert_eq!(geometry_text(&None, None), "not_evaluated");
        assert_eq!(geometry_text(&Some(Ok((0, 0, 4, 4))), Some("color_cover_export")), "Ok((0, 0, 4, 4))");
        assert_eq!(geometry_text(&Some(Err("cover_shape")), None), "Err(\"cover_shape\")");
    }

    #[test]
    fn colour_attachment_ops_encode_load_and_the_exact_clear_union() {
        let view = vk::ImageView::from_raw(7);
        let layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        let load = ColorLoad::Load.attachment(view, layout, None);
        assert_eq!(load.load_op, vk::AttachmentLoadOp::LOAD);
        assert_eq!(load.store_op, vk::AttachmentStoreOp::STORE);
        for bits in [
            [0.5f32, -1.0, 0.25, 1.0].map(f32::to_bits),
            [-128, -1, 4, 127].map(|x| x as u32),
            [0, 1, 128, 255],
        ] {
            let clear = ColorLoad::Clear(bits).attachment(view, layout, None);
            assert_eq!(clear.load_op, vk::AttachmentLoadOp::CLEAR);
            assert_eq!(clear.store_op, vk::AttachmentStoreOp::STORE);
            assert_eq!(unsafe { clear.clear_value.color.uint32 }, bits);
        }
        let diagnostic = ColorLoad::Diagnostic.attachment(view, layout, None);
        assert_eq!(unsafe { diagnostic.clear_value.color.uint32 }, [0; 4]);
        assert_eq!(super::super::targets::attachment(None, layout).image_view, vk::ImageView::null());
    }
}

#[cfg(test)]
mod n20vx_tests {
    use super::*;
    use super::super::super::compute::GuestRange;
    use super::super::super::issue::seam::{Arena, RangeMark, fakes::OneRun};
    use super::super::super::resource::{AliasInvalidation, Invalidation, Storage, Timeline, Batch};
    use std::cell::Cell;

    const BASE: u64 = 0x4_0000;

    fn declaration() -> WriteDeclaration {
        let op = Operation { at: At { queue: 0, submit: 1, packet: 1, seq: 1 }, batch: Batch { timeline: Timeline::Queue(0), value: 1 }, recording: 1, ordinal: 0 };
        let reach = Region { resource: Resource::Host, bytes: GuestRange { base: BASE, len: 128 }, rect: None, z: None, samples: None };
        WriteDeclaration { op, output: 0, usage: Use::Write, reach, load: Coverage::None, overwrite: Coverage::None }
    }

    fn run(bytes: GuestRange) -> Backing {
        let mark = RangeMark { map: 1, touched: 0, image: 0, cp: 0, copies: 0 };
        Backing { allocation: 1, storage: Storage::Owned { bytes, offset: 0, lifetime: 1 }, mark, watch: 0 }
    }

    /// A plan whose runs and device answer are given; `asked` counts the device questions.
    struct Plan {
        runs: Vec<(GuestRange, Backing)>,
        device: Result<bool, &'static str>,
        asked: Cell<u32>,
    }

    impl AliasInvalidation for Plan {
        fn resident(&self, _: &dyn Arena, reach: Region, visit: &mut dyn FnMut(Region, Backing) -> Result<(), &'static str>) -> Result<(), &'static str> {
            for &(bytes, backing) in &self.runs {
                visit(Region { bytes, ..reach }, backing)?;
            }
            Ok(())
        }
        fn device_value(&self, _: &dyn Arena, _: Region) -> Result<bool, &'static str> {
            self.asked.set(self.asked.get() + 1);
            self.device
        }
        fn cuts(&self, _: Region, _: &[Backing], _: &mut Vec<Invalidation>) -> Result<(), &'static str> { unreachable!() }
        fn remap(&self, _: GuestRange, _: &[Backing], _: &[Backing], _: &mut Vec<Invalidation>) -> Result<(), &'static str> { unreachable!() }
    }

    fn collect(plan: &Plan, color: bool) -> (Result<bool, &'static str>, usize, usize) {
        let arena = OneRun { base: BASE, bytes: vec![0; 128], save_holes: Vec::new() };
        let (mut stores, mut backing) = (Vec::new(), Vec::new());
        let result = collect_stores(plan, &arena, &declaration(), Content::Native, color, &mut stores, &mut backing);
        (result, stores.len(), backing.len())
    }

    /// A write whose whole reach is the device's value has no store and is dropped (true); one with no run that is not is the caller's refusal (false);
    /// one with a bound run is stored over it and the device is never asked.
    #[test]
    fn a_write_wholly_in_the_devices_value_is_dropped_and_every_other_write_keeps_its_stores_or_its_refusal() {
        let bytes = GuestRange { base: BASE, len: 64 };
        let bound = (bytes, run(bytes));
        for color in [false, true] {
            // No run, the whole reach is the device's value: dropped, nothing stored.
            let plan = Plan { runs: Vec::new(), device: Ok(true), asked: Cell::new(0) };
            assert_eq!(collect(&plan, color), (Ok(true), 0, 0), "color {color}");
            assert_eq!(plan.asked.get(), 1);
            // No run and not the device's value (a plan with no provider answers no): no store, not dropped: the caller refuses `resource_missing_backing`.
            let plan = Plan { runs: Vec::new(), device: Ok(false), asked: Cell::new(0) };
            assert_eq!(collect(&plan, color), (Ok(false), 0, 0), "color {color}");
            // A write partly over unbound blocks: stored over the bound run only, and the device is not asked.
            let plan = Plan { runs: vec![bound], device: Ok(true), asked: Cell::new(0) };
            assert_eq!(collect(&plan, color), (Ok(false), 1, 1), "color {color}");
            assert_eq!(plan.asked.get(), 0);
            // A retake from the provider is a retake, never a drop.
            let plan = Plan { runs: Vec::new(), device: Err("cpu_write_mapping_changed"), asked: Cell::new(0) };
            assert_eq!(collect(&plan, color).0, Err("cpu_write_mapping_changed"), "color {color}");
        }
    }

    /// The trait's default answer is no, so a plan that cannot say (every plan but the live one) keeps `resource_missing_backing` for a reach with no run.
    #[test]
    fn the_default_plan_never_takes_a_write_for_the_devices_value() {
        struct Bare;
        impl AliasInvalidation for Bare {
            fn resident(&self, _: &dyn Arena, _: Region, _: &mut dyn FnMut(Region, Backing) -> Result<(), &'static str>) -> Result<(), &'static str> { Ok(()) }
            fn cuts(&self, _: Region, _: &[Backing], _: &mut Vec<Invalidation>) -> Result<(), &'static str> { unreachable!() }
            fn remap(&self, _: GuestRange, _: &[Backing], _: &[Backing], _: &mut Vec<Invalidation>) -> Result<(), &'static str> { unreachable!() }
        }
        let arena = OneRun { base: BASE, bytes: vec![0; 128], save_holes: Vec::new() };
        let (mut stores, mut backing) = (Vec::new(), Vec::new());
        assert_eq!(collect_stores(&Bare, &arena, &declaration(), Content::Native, false, &mut stores, &mut backing), Ok(false));
        assert!(stores.is_empty() && backing.is_empty());
    }
}

#[cfg(test)]
mod n22k3_tests {
    //! N22-K3: a colour attachment write pins the whole resident cell and stores only the bytes its texels occupy.
    use super::*;
    use ash::vk::{self, Handle};
    use super::super::GuestRange;
    use super::super::super::detile::{NativeLayout, SurfaceDesc};
    use super::super::super::issue::seam::{Arena, RangeMark, fakes::OneRun};
    use super::super::super::resource::{AliasInvalidation, Batch, Invalidation, Storage, Timeline};

    /// One 4-byte-texel colour cell: the image, its surface and the cell over the whole of level 0.
    struct Fix {
        layout: ImageLayout,
        cell: Region,
        width: u32,
        height: u32,
    }

    fn cell(width: u32, height: u32) -> Fix {
        let native = NativeLayout::for_game(&SurfaceDesc { sw_mode: 9, format: 22, width, height, levels: 1, slices: 1, linear_pitch: None }).unwrap();
        let base = 0x10cbaf0000;
        let plane = GuestRange { base, len: native.slice_size };
        let extent = vk::Extent3D { width, height, depth: 1 };
        let (format, aspect) = (vk::Format::R32_UINT, vk::ImageAspectFlags::COLOR);
        let layout = ImageLayout { format, aspect, extent, layers: 1, samples: 1, stride: native.slice_size, plane,
            layout: std::sync::Arc::new(native), metadata: [].into() };
        let surface = Surface { base, image: vk::Image::from_raw(7), view: vk::ImageView::from_raw(8), format, aspect, image_aspect: aspect, extent };
        let id = ImageId { logical: 1, incarnation: 1 };
        let cell = super::super::super::ranges::image_cell(id, &layout, surface, 0, 0).unwrap();
        Fix { layout, cell, width, height }
    }

    fn run(bytes: GuestRange) -> Backing {
        let mark = RangeMark { map: 1, touched: 0, image: 0, cp: 0, copies: 0 };
        Backing { allocation: 1, storage: Storage::Owned { bytes, offset: 0, lifetime: 1 }, mark, watch: 0 }
    }

    /// A plan whose whole reach is one resident run. `alias`: another image's version lies over the cell, so `resident_stores` answers the
    /// texel intervals of the layout (as `AliasPlan::resident_stores` does). Without it `resident_stores` is the trait default.
    struct Plan<'a> {
        alias: Option<&'a ImageLayout>,
    }

    impl AliasInvalidation for Plan<'_> {
        fn resident(&self, _: &dyn Arena, reach: Region, visit: &mut dyn FnMut(Region, Backing) -> Result<(), &'static str>) -> Result<(), &'static str> {
            visit(reach, run(reach.bytes))
        }
        fn resident_stores(&self, arena: &dyn Arena, reach: Region, visit: &mut dyn FnMut(Region, Backing) -> Result<(), &'static str>) -> Result<(), &'static str> {
            let Some(layout) = self.alias else { return self.resident(arena, reach, visit) };
            let mut pieces = Vec::new();
            self.resident(arena, reach, &mut |region, backing| { pieces.push((region, backing)); Ok(()) })?;
            match attachment_store_bytes(layout, reach)? {
                None => for (region, backing) in pieces { visit(region, backing)?; },
                Some(texels) => for (region, backing) in pieces {
                    for texel in &texels {
                        let lo = region.bytes.base.max(texel.base);
                        let hi = (region.bytes.base + region.bytes.len).min(texel.base + texel.len);
                        if lo < hi {
                            let bytes = GuestRange { base: lo, len: hi - lo };
                            visit(Region { bytes, ..region }, backing.clip(bytes)?)?;
                        }
                    }
                },
            }
            Ok(())
        }
        fn cuts(&self, _: Region, _: &[Backing], _: &mut Vec<Invalidation>) -> Result<(), &'static str> { unreachable!() }
        fn remap(&self, _: GuestRange, _: &[Backing], _: &[Backing], _: &mut Vec<Invalidation>) -> Result<(), &'static str> { unreachable!() }
    }

    fn declaration(cell: &Fix, rect: CoverRect) -> WriteDeclaration {
        let op = Operation { at: At { queue: 0, submit: 1, packet: 1, seq: 1 }, batch: Batch { timeline: Timeline::Queue(0), value: 1 }, recording: 1, ordinal: 0 };
        let whole = (0, 0, cell.width, cell.height);
        let reach = Region { rect: (rect != whole).then_some(rect), ..cell.cell };
        let overwrite = if rect == whole { Coverage::Whole } else { Coverage::Texels { rect, extent: (cell.width, cell.height) } };
        WriteDeclaration { op, output: 0, usage: Use::Color, reach, load: Coverage::None, overwrite }
    }

    /// (result, stores, pins) of `collect_stores` for a colour write.
    fn collect(cell: &Fix, plan: &Plan<'_>, rect: CoverRect, color: bool) -> (Result<bool, &'static str>, Vec<Store>, Vec<Backing>) {
        let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
        let (mut stores, mut backing) = (Vec::new(), Vec::new());
        let result = collect_stores(plan, &arena, &declaration(cell, rect), Content::Native, color, &mut stores, &mut backing);
        (result, stores, backing)
    }

    /// Every extent: a cell that is exactly its tiles (no padding), one texel, a partial edge tile in each axis, and several tiles with an edge tile.
    const EXTENTS: [(u32, u32); 7] = [(128, 128), (1, 1), (27, 15), (128, 127), (129, 128), (129, 129), (200, 100)];

    /// Every scissor extent of a `w` by `h` target: none (the whole), the interior, the first texel, the last texel, the first row, the last column,
    /// the last row and the first column.
    fn scissors(w: u32, h: u32) -> Vec<CoverRect> {
        let mut out = vec![(0, 0, w, h), (0, 0, 1, 1), (w - 1, h - 1, w, h), (0, 0, w, 1), (w - 1, 0, w, h), (0, h - 1, w, h), (0, 0, 1, h)];
        if w > 2 && h > 2 {
            out.push((1, 1, w - 1, h - 1));
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The bytes the texels of `rect` occupy, by the layout's own offset function.
    fn occupied(cell: &Fix, rect: CoverRect) -> Vec<bool> {
        let bytes = cell.cell.bytes;
        let mut taken = vec![false; bytes.len as usize];
        for y in rect.1..rect.3 {
            for x in rect.0..rect.2 {
                let at = cell.layout.plane.base + cell.layout.layout.offset(0, 0, x, y);
                for address in at..at + 4 {
                    taken[(address - bytes.base) as usize] = true;
                }
            }
        }
        taken
    }

    /// The pins are one run over the whole cell: no gap, no overrun, one allocation, one map. (This is what `covered_backing_over` asks of the pins.)
    fn assert_pins_are_the_cell(cell: &Fix, pins: &[Backing], why: &str) {
        assert_eq!(pins.len(), 1, "{why}");
        assert_eq!(pins[0].guest_range(), cell.cell.bytes, "{why}");
        assert_ne!(pins[0].allocation, 0, "{why}");
        assert_eq!(pinned_bytes(pins), cell.cell.bytes, "{why}");
    }

    /// K3 (aliased): another image over the cell. For every extent and every scissor the pins are the whole cell (padding included) and the stores are
    /// exactly the bytes the texels occupy, each inside one pin, none overlapping, each over the declared reach and rect.
    #[test]
    fn an_aliased_colour_write_pins_the_cell_and_stores_only_its_texels_for_every_extent_and_scissor() {
        for (w, h) in EXTENTS {
            let cell = cell(w, h);
            let plan = Plan { alias: Some(&cell.layout) };
            for rect in scissors(w, h) {
                let why = format!("{w}x{h} scissor {rect:?}");
                let (result, stores, pins) = collect(&cell, &plan, rect, true);
                assert_eq!(result, Ok(false), "{why}");
                assert_pins_are_the_cell(&cell, &pins, &why);
                let mut seen = vec![false; cell.cell.bytes.len as usize];
                for store in &stores {
                    assert_eq!(store.region.rect, (rect != (0, 0, w, h)).then_some(rect), "{why}");
                    assert_eq!(store.region.resource, cell.cell.resource, "{why}");
                    assert_eq!(store.overwrite, Coverage::Whole, "{why}");
                    for address in store.region.bytes.base..store.region.bytes.base + store.region.bytes.len {
                        let byte = &mut seen[(address - cell.cell.bytes.base) as usize];
                        assert!(!*byte, "{why}: stores overlap");
                        *byte = true;
                    }
                    assert!(pins[0].clip(store.region.bytes).is_ok(), "{why}: a store outside its pin");
                }
                assert_eq!(seen, occupied(&cell, rect), "{why}: the stores are the texel bytes");
            }
        }
    }

    /// K3, the padding case by name: a partial edge tile leaves allocation padding, which the pins hold and the stores do not; a cell that is
    /// exactly its tiles has none, so its one store is the whole cell.
    #[test]
    fn a_partial_edge_tile_leaves_padding_in_the_pins_and_out_of_the_stores() {
        let total = |stores: &[Store]| stores.iter().map(|store| store.region.bytes.len).sum::<u64>();
        let cell_27 = cell(27, 15);
        let (_, stores, pins) = collect(&cell_27, &Plan { alias: Some(&cell_27.layout) }, (0, 0, 27, 15), true);
        assert_pins_are_the_cell(&cell_27, &pins, "27x15");
        assert_eq!(total(&stores), 27 * 15 * 4);
        assert!(total(&stores) < cell_27.cell.bytes.len);
        let exact = cell(128, 128);
        let (_, stores, pins) = collect(&exact, &Plan { alias: Some(&exact.layout) }, (0, 0, 128, 128), true);
        assert_pins_are_the_cell(&exact, &pins, "128x128");
        assert_eq!((stores.len(), total(&stores)), (1, exact.cell.bytes.len));
    }

    /// Must change nothing: with no other image over the cell (`resident_stores` is `resident`), a colour write has the stores and the pins it
    /// had before, which are those of a write that is not a colour write: the one resident run, as store and as pin.
    #[test]
    fn a_colour_write_with_no_alias_has_the_stores_and_pins_it_had() {
        for (w, h) in EXTENTS {
            let cell = cell(w, h);
            for rect in scissors(w, h) {
                let why = format!("{w}x{h} scissor {rect:?}");
                let (result, stores, pins) = collect(&cell, &Plan { alias: None }, rect, true);
                let (result_plain, stores_plain, pins_plain) = collect(&cell, &Plan { alias: None }, rect, false);
                assert_eq!((result, result_plain), (Ok(false), Ok(false)), "{why}");
                assert_eq!(pins, pins_plain, "{why}");
                assert_pins_are_the_cell(&cell, &pins, &why);
                assert_eq!(stores.len(), 1, "{why}");
                assert_eq!(stores.len(), stores_plain.len(), "{why}");
                for (a, b) in stores.iter().zip(&stores_plain) {
                    assert_eq!((a.region.bytes, a.region.rect, a.overwrite), (b.region.bytes, b.region.rect, b.overwrite), "{why}");
                }
                assert_eq!(stores[0].region.bytes, cell.cell.bytes, "{why}");
            }
        }
    }

    /// A map that moved between the pin walk and the store walk is a retake, never stores over one map and pins over another.
    #[test]
    fn a_map_that_moves_between_the_pin_walk_and_the_store_walk_is_a_retake() {
        struct Moving(Cell2);
        type Cell2 = std::cell::Cell<u64>;
        impl AliasInvalidation for Moving {
            fn resident(&self, _: &dyn Arena, reach: Region, visit: &mut dyn FnMut(Region, Backing) -> Result<(), &'static str>) -> Result<(), &'static str> {
                self.0.set(self.0.get() + 1);
                let mut backing = run(reach.bytes);
                backing.mark.map = self.0.get();
                visit(reach, backing)
            }
            fn cuts(&self, _: Region, _: &[Backing], _: &mut Vec<Invalidation>) -> Result<(), &'static str> { unreachable!() }
            fn remap(&self, _: GuestRange, _: &[Backing], _: &[Backing], _: &mut Vec<Invalidation>) -> Result<(), &'static str> { unreachable!() }
        }
        let cell = cell(27, 15);
        let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
        let (mut stores, mut backing) = (Vec::new(), Vec::new());
        let moved = collect_stores(&Moving(Cell2::new(0)), &arena, &declaration(&cell, (0, 0, 27, 15)), Content::Native, true, &mut stores, &mut backing);
        assert_eq!(moved, Err("cpu_write_mapping_changed"));
        // A write that is not a colour write walks once and never meets the check.
        let (mut stores, mut backing) = (Vec::new(), Vec::new());
        assert_eq!(collect_stores(&Moving(Cell2::new(0)), &arena, &declaration(&cell, (0, 0, 27, 15)), Content::Native, false, &mut stores, &mut backing), Ok(false));
        assert_eq!((stores.len(), backing.len()), (1, 1));
    }

    /// The stamp is the image's live cell. It is written for a claim whose pins are exactly that cell, even when its stores (texels only) end
    /// short of it; it is not written for a claim whose pins stop short (a device-value gap) or that pins nothing.
    #[test]
    fn the_stamp_is_matched_by_the_pins_not_by_the_texel_stores() {
        let cell = cell(27, 15);
        let plan = Plan { alias: Some(&cell.layout) };
        let (_, stores, pins) = collect(&cell, &plan, (0, 0, 27, 15), true);
        let stamp = cell.cell.bytes;
        let first = stores.first().unwrap().region.bytes;
        let last = stores.last().unwrap().region.bytes;
        // What the old test compared: the first and last texel store. It misses the cell wherever the cell has padding at an end.
        assert!(first.base != stamp.base || checked_end(last) != checked_end(stamp), "the texel stores do not span the cell");
        assert!(pins_are_the_cell(Some(pinned_bytes(&pins)), stamp));
        assert!(!pins_are_the_cell(None, stamp));
        assert!(!pins_are_the_cell(Some(GuestRange { base: stamp.base, len: stamp.len - 1 }), stamp));
        assert!(!pins_are_the_cell(Some(GuestRange { base: stamp.base + 1, len: stamp.len - 1 }), stamp));
        assert!(!pins_are_the_cell(Some(pinned_bytes(&[])), stamp));
    }

    /// Several runs span from the first run's base to the last run's end, whatever lies between (as the stores' first and last did).
    #[test]
    fn the_pinned_bytes_span_the_first_pin_to_the_last() {
        let a = run(GuestRange { base: 0x1000, len: 0x1000 });
        let b = run(GuestRange { base: 0x2000, len: 0x3000 });
        assert_eq!(pinned_bytes(&[a, b]), GuestRange { base: 0x1000, len: 0x4000 });
        assert_eq!(pinned_bytes(&[b]), GuestRange { base: 0x2000, len: 0x3000 });
        assert_eq!(pinned_bytes(&[]).len, 0);
    }
}

#[cfg(test)]
mod wq_tests {
    use super::*;
    use crate::gpu::native_frame::images::Fixm3b1AttachmentRig as Rig;
    use crate::gpu::native_frame::issue::seam::{Io, LiveBook, Unrun, UnrunBook, fakes::{HoleList, NoShaders, NoteRecorder, OneRun}};
    use crate::gpu::native_frame::issue::taint;

    /// WQ2 (G487): a live draw carries an unproven attachment load. The commands that may have written the image are the roots of the reason
    /// `color_attachment_load_unproven` (noted on the call's taint book, for the census); nothing is handed to the live engine's refusal note
    /// (`live::note_load_roots`: no refusal is booked) and no hole is named, whatever the hole's name. A replay hands nothing either.
    #[test]
    fn carry_wq2_a_live_load_notes_its_image_roots_as_a_reason_and_books_no_refusal() {
        let mut rig = Rig::new(false);
        let base = rig.surface.base;
        let read = Read { surface: rig.surface, level: 0, layers: (0, 1), samples: 1 };
        let arena = OneRun { base: 0x10_0000, bytes: vec![0; 0x1000], save_holes: Vec::new() };
        let (mut rec, mut holes) = (NoteRecorder(Vec::new()), HoleList::default());
        let book = LiveBook::default();
        let mut delta = Unrun::default();
        delta.taint.image_note(base, taint::ALL, 8);
        let _ = super::super::super::live::take_noted_load_roots();
        for name in [super::super::hole::READ_BEFORE_WRITE, super::super::hole::IMAGE_CONTENTS_UNPROVEN, "other_refusal"] {
            delta.taint.begin();
            let mut cx = Ctx::live_call(Io { arena: &arena, rec: &mut rec, holes: &mut holes }, rig.images(), &NoShaders, UnrunBook::live_call(&book, &mut delta));
            name_holes::<false>(&mut cx, &mut BTreeSet::new(), read, vec![Hole::new(name, base)], None, None);
            drop(cx);
            assert_eq!(super::super::super::live::take_noted_load_roots(), None, "{name}");
            let reasons: Vec<_> = delta.taint.cur.iter().map(|r| (r.kind.as_str(), r.addr, r.roots.clone())).collect();
            assert_eq!(reasons, vec![(refusal::COLOR_LOAD_UNPROVEN, base, vec![8u64])], "{name}");
            assert!(holes.0.is_empty(), "{name}: a live call that carries books no hole");
        }
        let mut replay = Unrun::default();
        replay.taint.image_note(base, taint::ALL, 8);
        let mut cx = Ctx::replay(Io { arena: &arena, rec: &mut rec, holes: &mut holes }, rig.images(), &NoShaders, &mut replay);
        name_holes::<false>(&mut cx, &mut BTreeSet::new(), read, vec![Hole::new(super::super::hole::READ_BEFORE_WRITE, base)], None, None);
        drop(cx);
        assert_eq!(super::super::super::live::take_noted_load_roots(), None, "a replay notes nothing");
        assert!(replay.taint.cur.is_empty(), "a strict replay carries nothing");
        assert_eq!(holes.0.len(), 1, "a strict replay names the hole as before");
    }

    const OPEN_AREA: CoverRect = (0, 0, 16, 8);

    /// One colour pass opening of slot 0 over the rig's colour target. `mode`: 0 a live call, 1 a strict replay, 2 a `--run-all` replay.
    /// Returns the adopted load (or the refusal), the names of the holes booked, the reasons noted and the surface's base.
    fn open_slot(proved: bool, roots: bool, mode: u8) -> (Result<ColorLoad, &'static str>, Vec<String>, Vec<(String, u64, Vec<u64>)>, u64) {
        let mut rig = Rig::new(proved);
        let base = rig.surface.base;
        let read = Read { surface: rig.surface, level: 0, layers: (0, 1), samples: 1 };
        let arena = OneRun { base: 0x10_0000, bytes: vec![0; 0x1000], save_holes: Vec::new() };
        let (mut rec, mut holes) = (NoteRecorder(Vec::new()), HoleList::default());
        let book = LiveBook::default();
        let mut delta = Unrun { run_all: mode == 2, ..Unrun::default() };
        if roots {
            delta.taint.image_note(base, taint::ALL, 8);
        }
        let loaded = {
            let mut cx = if mode == 0 {
                Ctx::live_call(Io { arena: &arena, rec: &mut rec, holes: &mut holes }, rig.images(), &NoShaders, UnrunBook::live_call(&book, &mut delta))
            } else {
                Ctx::replay(Io { arena: &arena, rec: &mut rec, holes: &mut holes }, rig.images(), &NoShaders, &mut delta)
            };
            Plan::open::<false>(&mut cx, &mut BTreeSet::new(), &[Some(read)], &[None], OPEN_AREA, OPEN_AREA, None, None)
                .map(|plan| plan.colors[0].unwrap().1)
        };
        let names = holes.0.iter().map(|h| h.name.clone()).collect();
        let reasons = delta.taint.cur.iter().map(|r| (r.kind.clone(), r.addr, r.roots.clone())).collect();
        (loaded, names, reasons, base)
    }

    /// G487: a tainted live colour load is a real LOAD (never the diagnostic clear), with its reason and its roots noted and no hole booked,
    /// so the draw runs and the census counts it. Must change nothing: a proved live load is a LOAD with no reason; a strict replay refuses
    /// the draw by the same name and names its holes; a `--run-all` replay still loads the diagnostic clear, tainted, with its holes.
    #[test]
    fn carry_an_unproven_live_colour_load_is_a_load_and_a_reason_and_every_replay_answers_as_before() {
        let (load, names, reasons, base) = open_slot(false, true, 0);
        assert_eq!(load, Ok(ColorLoad::Load));
        assert!(names.is_empty(), "{names:?}");
        assert_eq!(reasons, vec![(refusal::COLOR_LOAD_UNPROVEN.to_string(), base, vec![8u64])]);

        let (load, names, reasons, _) = open_slot(true, true, 0);
        assert_eq!(load, Ok(ColorLoad::Load));
        assert!(names.is_empty() && reasons.is_empty(), "a proved live load is clean: {names:?} {reasons:?}");

        let (load, names, reasons, _) = open_slot(false, true, 1);
        assert_eq!(load, Err(refusal::COLOR_LOAD_UNPROVEN));
        assert!(!names.is_empty() && reasons.is_empty(), "{names:?} {reasons:?}");

        let (load, names, reasons, base) = open_slot(false, true, 2);
        assert_eq!(load, Ok(ColorLoad::Diagnostic));
        assert!(!names.is_empty(), "{names:?}");
        assert!(reasons.contains(&(refusal::COLOR_LOAD_UNPROVEN.to_string(), base, vec![8u64])), "{reasons:?}");
    }
}
