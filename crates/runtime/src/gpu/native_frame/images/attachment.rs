use crate::gpu::native_frame::images::{Area, CoverRect, Entry, FrameStart, Hole, ImageDiagnostics, NativeImages, Surface, cover, hole, name};
use ash::vk;
use super::ledger::Ledger;
use super::predicate::ImagePredicate;
use crate::gpu::native_frame::issue::allwhy::what_if::{Outcome, wifdraw::{DrawRule, Visit}};

const LOAD_SOURCE: &str = "Vulkan VkAttachmentLoadOp and VkRenderingInfo; current native image incarnation and ledger";
const VIEW_CONTENTS: DrawRule = DrawRule::new("draw.attachment.non_attachment_views", hole::IMAGE_CONTENTS_UNPROVEN, "Vulkan VkImageSubresourceRange; NativeImages::unproven_view and image ledger");
const CELL_CONTENTS: DrawRule = DrawRule::new("draw.attachment.cell_contents", hole::IMAGE_CONTENTS_UNPROVEN, LOAD_SOURCE);

fn identity_matches(e: &Entry, surface: &Surface) -> bool {
    e.image == surface.image && e.format == surface.format && (e.width, e.height) == (surface.extent.width, surface.extent.height)
}

fn is_color(e: &Entry, surface: &Surface) -> bool {
    e.aspect == vk::ImageAspectFlags::COLOR && surface.aspect == e.aspect && surface.image_aspect == e.aspect
}

fn extent_nonzero((width, height): (u32, u32)) -> bool {
    width != 0 && height != 0
}

fn image_shape(e: &Entry) -> bool {
    !e.volume && e.levels != 0
}

fn area_inside(rect: CoverRect, extent: (u32, u32)) -> bool {
    cover::clip(rect, extent) == Some(rect)
}

fn inside_layers(first: u32, count: u32, layers: u32) -> Option<u32> {
    first.checked_add(count).filter(|&end| count != 0 && end <= layers)
}

#[inline(always)]
fn cell_contents<const MARK: bool, D: ImageDiagnostics>(
    ledger: &Ledger<D>, cell: (u64, u32, u32), rect: CoverRect, extent: (u32, u32),
    created: bool, incomplete: bool, part: u8, shadow: Option<&mut Visit<'_>>,
) -> Option<&'static str> {
    let reason = ledger.unproven_attachment(cell, rect, extent, created, incomplete);
    if MARK && let Some(visit) = shadow {
        let arm = reason.unwrap_or(hole::IMAGE_CONTENTS_UNPROVEN);
        ImagePredicate::legacy_branch::<MARK>(CELL_CONTENTS.id(), reason.is_none(), "proved", arm, |marker| {
            visit.image_predicate(CELL_CONTENTS, part, Some(u64::from(cell.2)), arm, marker);
        });
    }
    reason
}

fn what_if_completed_store<D: ImageDiagnostics>(
    ledger: &Ledger<D>, cell: (u64, u32, u32), rect: CoverRect, extent: (u32, u32),
    created: bool, incomplete: bool, part: u8, visit: &mut Visit<'_>,
) {
    // Settling the store changes its completion state. Coverage is an
    // independent ledger entry and must be retained, including a partial cover.
    let mut settled = Ledger::<super::NoDiag>::default();
    if ledger.refused.contains(&cell) { settled.refused.insert(cell); }
    if ledger.named.contains(&cell.0) { settled.named.insert(cell.0); }
    if let Some(covered) = ledger.cover.get(&cell) {
        settled.cover.insert(cell, covered.clone());
    }
    let reason = if let Some(mut evaluation) = visit.settled_attachment_evaluation() {
        settled.settled_attachment_contents(&mut evaluation, cell, rect, extent, created, incomplete)
    } else {
        settled.unproven_attachment(cell, rect, extent, created, incomplete)
    };
    visit.report_settled_attachment(CELL_CONTENTS, part, cell.2, reason);
}

#[cfg(test)]
impl NativeImages {
    pub(in crate::gpu::native_frame::images) fn color_attachment_holes(&self, surface: &Surface, layer: u32, rect: CoverRect) -> Vec<Hole> {
        holes(self, surface, (layer, 1), rect)
    }
}

/// VkAttachmentLoadOp: “the previous contents of the image within the
/// render area will be preserved as the initial values.” LOAD preserves the bound image; it cannot
/// recover the result of a newer write through another image at overlapping guest addresses.
/// https://docs.vulkan.org/refpages/latest/refpages/source/VkAttachmentLoadOp.html
pub(in crate::gpu::native_frame::images) fn holes<D: ImageDiagnostics>(images: &NativeImages<D>, surface: &Surface, layers: (u32, u32), rect: CoverRect) -> Vec<Hole> {
    holes_with::<false, D>(images, surface, layers, rect, 0, None)
}

fn holes_with<const MARK: bool, D: ImageDiagnostics>(
    images: &NativeImages<D>, surface: &Surface, (first, count): (u32, u32), rect: CoverRect,
    part: u8, mut shadow: Option<&mut Visit<'_>>,
) -> Vec<Hole> {
    let unproven = || if MARK { Vec::new() } else { vec![Hole::new(hole::IMAGE_CONTENTS_UNPROVEN, surface.base)] };
    let base = images.canon(surface.base);
    macro_rules! load_gate {
        ($id:literal, $pass:expr, $value:expr, $reason:expr, $accept:literal, $refuse:literal) => {
            ImagePredicate::legacy_branch::<MARK>($id, $pass, $accept, $refuse, |marker| {
                if let Some(visit) = &mut shadow {
                    let rule = DrawRule::new($id, hole::IMAGE_CONTENTS_UNPROVEN, LOAD_SOURCE);
                    visit.image_predicate(rule, part, $value, $reason, marker);
                }
            })
        };
    }
    let entry = images.active.surfaces.get(&base);
    let held = load_gate!("draw.attachment.incarnation_present", entry.is_some(), Some(base), hole::IMAGE_CONTENTS_UNPROVEN, "held", "missing");
    let Some(e) = entry.filter(|_| held) else { return unproven() };
    let extent = (surface.extent.width, surface.extent.height);
    let end = inside_layers(first, count, e.layers);
    let inside = load_gate!("draw.attachment.layer_span", end.is_some(), Some(base), hole::IMAGE_CONTENTS_UNPROVEN, "inside", "outside");
    let Some(end) = end.filter(|_| inside) else { return unproven() };
    if !load_gate!("draw.attachment.surface_identity", identity_matches(e, surface), Some(base), hole::IMAGE_CONTENTS_UNPROVEN, "matches", "different")
        || !load_gate!("draw.attachment.extent_nonzero", extent_nonzero(extent), Some(base), hole::IMAGE_CONTENTS_UNPROVEN, "nonzero", "zero")
        || !load_gate!("draw.attachment.image_shape", image_shape(e), Some(base), hole::IMAGE_CONTENTS_UNPROVEN, "layered", "unsupported_shape")
        || !load_gate!("draw.attachment.color_aspect", is_color(e, surface), Some(base), hole::IMAGE_CONTENTS_UNPROVEN, "color", "wrong_aspect")
    {
        return unproven();
    }
    if rect.0 >= rect.2 || rect.1 >= rect.3 {
        if MARK && let Some(visit) = &mut shadow {
            let rule = DrawRule::new("draw.attachment.area_inside_extent", hole::IMAGE_CONTENTS_UNPROVEN, LOAD_SOURCE);
            visit.check(rule, part, Outcome::NotApplicable("empty_render_area"), None);
        }
        return Vec::new();
    }
    if !load_gate!("draw.attachment.area_inside_extent", area_inside(rect, extent), None, hole::IMAGE_CONTENTS_UNPROVEN, "inside", "outside") {
        return unproven();
    }
    let make = |n: &str, layer| Hole {
        name: n.to_owned(), addr: surface.base, at: images.contents.ledger.last_color_store((base, 0, layer)).and_then(crate::gpu::native_frame::images::ColorStore::at),
        area: Some(Area { surface: surface.base, x: rect.0, y: rect.1, w: rect.2 - rect.0, h: rect.3 - rect.1 }), detail: Some(layer), span: Some(crate::gpu::native_frame::images::Span { base, lo: 0, hi: 0, first: layer, count: 1 }),
    };
    let mut holes = Vec::new();
    for layer in first..end {
        // A clean upload interval is initial content evidence. Binding the image or finding its
        // pending list empty is insufficient, including at the first touch of a carried image.
        let created = e.filled.0 != 0 || e.holes().at(0, layer);
        let owed = !load_gate!("draw.attachment.refill_current", !images.refill_view_owed(base, (0, 0), (layer, 1)),
            Some(u64::from(layer)), name::IMAGE_MEMORY_WRITE_NOT_APPLIED, "current", "refill_owed");
        let reason = if owed {
            if MARK && let Some(visit) = &mut shadow {
                visit.check(CELL_CONTENTS, part, Outcome::Unresolved("attachment_cell_refill_owed"), Some(u64::from(layer)));
            }
            name::IMAGE_MEMORY_WRITE_NOT_APPLIED
        } else {
            let cell = (base, 0, layer);
            let ledger = &images.contents.ledger;
            let Some(reason) = cell_contents::<MARK, _>(ledger, cell, rect, extent, created, e.incomplete, part, shadow.as_deref_mut()) else { continue };
            if MARK && reason == "color_attachment_store_pending" && let Some(visit) = &mut shadow {
                what_if_completed_store(ledger, cell, rect, extent, created, e.incomplete, part, visit);
            }
            reason
        };
        if MARK { continue; }
        let prior = holes.len();
        if reason == hole::READ_BEFORE_WRITE || reason == "color_attachment_store_pending" || owed {
            holes.push(make(reason, layer));
        }
        for n in &e.pending {
            // The alias name is image-wide, while the alias mark and the device-value exception are per cell.
            let applies = match n.as_str() {
                name::CARRY_INCOMPLETE => e.incomplete,
                hole::IMAGE_CONTENTS_UNPROVEN => created,
                _ => created && e.created_holes,
            };
            if applies && (n != reason || reason != hole::READ_BEFORE_WRITE) {
                holes.push(make(n, layer));
            }
        }
        if holes.len() == prior {
            holes.push(make(reason, layer));
        }
    }
    holes
}

/// A cover belongs to the retained image. The next capture can invalidate it through a changed
/// backing block or a previous-frame writer the image ledger could not account for.
pub(in crate::gpu::native_frame::images) fn keeps_cover(e: &Entry, (base, level, layer): (u64, u32, u32), f: &FrameStart) -> bool {
    cover_carry(e, (base, level, layer), f).is_ok()
}

pub(super) fn cover_carry(e: &Entry, (base, level, layer): (u64, u32, u32), f: &FrameStart) -> Result<(), &'static str> {
    if e.aspect != vk::ImageAspectFlags::COLOR || e.volume || level >= e.levels || layer >= e.layers {
        return Err("carried_cover_cell_outside_color_image");
    }
    if f.prev.unknown_writer {
        return Err("carried_cover_previous_writer_extent_unknown");
    }
    if f.prev.surfaces.contains(&base) {
        return Err("carried_cover_previous_surface_writer");
    }
    if f.prev.ranges.len() == 0 && f.changed.is_empty() {
        return Ok(());
    }
    let bytes = e.cell_span(level, layer).map(|(start, end)| (start, end - start)).or(e.range);
    let (base, len) = bytes.ok_or("carried_cover_cell_backing_span_missing")?;
    if f.prev.ranges.overlaps(base, base.saturating_add(len)) {
        return Err("carried_cover_previous_range_writer");
    }
    if crate::gpu::native_frame::images::ledger::meets_block(&f.changed, base, len) {
        return Err("carried_cover_backing_block_changed");
    }
    Ok(())
}

impl<D: ImageDiagnostics> NativeImages<D> {
    pub(in crate::gpu::native_frame::images) fn visit_read_view(&self, key: u64, lo: u32, hi: u32, layers: (u32, u32), visit: &mut Visit<'_>) {
        let image = self.canon(key);
        let Some(entry) = self.active.surfaces.get(&image) else {
            visit.check(VIEW_CONTENTS, 0, Outcome::Unresolved("read_view_incarnation_not_bound"), Some(key));
            return;
        };
        let Some(end) = inside_layers(layers.0, layers.1, entry.layers).filter(|_| lo <= hi && hi < entry.levels) else {
            visit.check(VIEW_CONTENTS, 0, Outcome::Unresolved("requested_view_outside_held_incarnation"), Some(key));
            return;
        };
        let part = if entry.aspect == vk::ImageAspectFlags::COLOR { 0 } else if image == key { 1 } else { 2 };
        visit.guarded("read_uses_held_image_incarnation", |visit| {
            for mip in lo..=hi {
                for layer in layers.0..end {
                    self.unproven_view_with::<true>(image, key, mip, mip, (layer, 1), |marker, status| {
                        let cell = (u64::from(mip) << 32) | u64::from(layer);
                        visit.image_predicate(VIEW_CONTENTS, part, Some(cell), status.map_or("-", |(why, _, _)| why), marker);
                    });
                }
            }
        });
    }

    pub(in crate::gpu::native_frame::images) fn what_if_color_load(&self, surface: &Surface, layers: (u32, u32), rect: CoverRect, part: u8, visit: &mut Visit<'_>) {
        holes_with::<true, D>(self, surface, layers, rect, part, Some(visit));
    }

    /// Full subresources share the attachment ledger. A read of a view can reach
    /// every texel, sample and channel in the subresources it names.
    pub(in crate::gpu::native_frame::images) fn unproven_view(&self, image: u64, key: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Option<(&'static str, u32, bool)> {
        self.unproven_view_with::<false>(image, key, lo, hi, layers, |_, _| {})
    }

    #[inline(always)]
    fn unproven_view_with<const MARK: bool>(&self, image: u64, key: u64, lo: u32, hi: u32, layers: (u32, u32),
        mark: impl FnOnce(ImagePredicate, Option<(&'static str, u32, bool)>)) -> Option<(&'static str, u32, bool)> {
        let status = self.read_view_contents(image, key, lo, hi, layers);
        if ImagePredicate::legacy_branch::<MARK>(VIEW_CONTENTS.id(), status.is_none(), "readable",
            status.map_or(hole::IMAGE_CONTENTS_UNPROVEN, |(why, _, _)| why), |marker| mark(marker, status)) {
            None
        } else {
            status
        }
    }

    #[inline]
    fn read_view_contents(&self, image: u64, key: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Option<(&'static str, u32, bool)> {
        let entry = self.active.surfaces.get(&image)?;
        self.admit_view_contents(&mut rdna::seal::Evaluation::off(), entry, image, key, (lo, hi), layers)
    }

    #[inline]
    pub(in crate::gpu::native_frame::images) fn admit_view_contents<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>, entry: &Entry,
        image: u64, key: u64, levels: (u32, u32), layers: (u32, u32),
    ) -> Option<(&'static str, u32, bool)> {
        let result = self.view_contents_predicate(evaluation, entry, image, key, levels, layers);
        rdna::consume_decision!(P, evaluation, "draw.writer.texture_view.consume", result)
    }

    #[inline]
    fn view_contents_predicate<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>, entry: &Entry,
        image: u64, key: u64, (lo, hi): (u32, u32), layers: (u32, u32),
    ) -> Option<(&'static str, u32, bool)> {
        if entry.aspect != vk::ImageAspectFlags::COLOR {
            let plane = if image == key { super::DsPlane::Depth } else { super::DsPlane::Stencil };
            if let Some(blocked) = self.contents.ledger.unproven_of_why(image, key, lo, hi, layers, entry.holes_for_plane(plane, layers), entry.incomplete) {
                return rdna::decide!(P, evaluation, "draw.writer.texture_view.plane_unproven", Some(blocked));
            }
            return rdna::decide!(P, evaluation, "draw.writer.texture_view.plane_proven", None);
        }
        let (first, count) = layers;
        let Some(end) = inside_layers(first, count, entry.layers) else {
            return rdna::decide!(P, evaluation, "draw.writer.texture_view.invalid_layers", Some((hole::IMAGE_CONTENTS_UNPROVEN, lo, false)));
        };
        if hi >= entry.levels || hi < lo {
            return rdna::decide!(P, evaluation, "draw.writer.texture_view.invalid_levels", Some((hole::IMAGE_CONTENTS_UNPROVEN, lo, false)));
        }
        for mip in lo..=hi {
            let extent = ((entry.width >> mip).max(1), (entry.height >> mip).max(1));
            let rect = (0, 0, extent.0, extent.1);
            for layer in first..end {
                let cell = (image, mip, layer);
                let created = entry.holes().at(mip, layer);
                if let Some(why) = self.contents.ledger.unproven_attachment(cell, rect, extent, created, entry.incomplete) {
                    let refused = self.contents.ledger.refused.contains(&cell);
                    return rdna::decide!(P, evaluation, "draw.writer.texture_view.color_unproven", Some((why, mip, refused)));
                }
            }
        }
        rdna::decide!(P, evaluation, "draw.writer.texture_view.color_proven", None)
    }
}
