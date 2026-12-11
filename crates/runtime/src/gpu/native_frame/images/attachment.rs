use crate::gpu::native_frame::images::{Area, CoverRect, Entry, FrameStart, Hole, ImageDiagnostics, NativeImages, Surface, cover, hole, name};
use ash::vk;
use super::predicate::ImagePredicate;
use crate::gpu::native_frame::issue::allwhy::what_if::{Outcome, wifdraw::{DrawRule, Visit}};

const LOAD_SOURCE: &str = "Vulkan VkAttachmentLoadOp and VkRenderingInfo; current native image incarnation and ledger";
const VIEW_CONTENTS: DrawRule = DrawRule::new("draw.attachment.non_attachment_views", hole::IMAGE_CONTENTS_UNPROVEN, "Vulkan VkImageSubresourceRange; NativeImages::unproven_view and image ledger");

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

fn record(visit: &mut Visit<'_>, rule: DrawRule, part: u8, value: Option<u64>, result: Option<bool>, reason: &'static str) {
    if let Some(passed) = result {
        visit.image_predicate(rule, part, value, reason, ImagePredicate::evaluated(rule.id(), passed));
    } else {
        visit.check(rule, part, Outcome::Unresolved("attachment_incarnation_absent"), value);
    }
}

fn inside_layers(first: u32, count: u32, layers: u32) -> Option<u32> {
    first.checked_add(count).filter(|&end| count != 0 && end <= layers)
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
pub(in crate::gpu::native_frame::images) fn holes<D: ImageDiagnostics>(images: &NativeImages<D>, surface: &Surface, (first, count): (u32, u32), rect: CoverRect) -> Vec<Hole> {
    let unproven = || vec![Hole::new(hole::IMAGE_CONTENTS_UNPROVEN, surface.base)];
    let base = images.canon(surface.base);
    let Some(e) = images.active.surfaces.get(&base) else { return unproven() };
    let extent = (surface.extent.width, surface.extent.height);
    let Some(end) = inside_layers(first, count, e.layers) else { return unproven() };
    if !identity_matches(e, surface) || !extent_nonzero(extent) || !image_shape(e) || !is_color(e, surface)
    {
        return unproven();
    }
    if rect.0 >= rect.2 || rect.1 >= rect.3 {
        return Vec::new();
    }
    if !area_inside(rect, extent) {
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
        let owed = images.refill_view_owed(base, (0, 0), (layer, 1));
        let reason = if owed {
            name::IMAGE_MEMORY_WRITE_NOT_APPLIED
        } else {
            let Some(reason) = images.contents.ledger.unproven_attachment((base, 0, layer), rect, extent, created, e.incomplete) else { continue };
            reason
        };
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
                    let status = self.unproven_view(image, key, mip, mip, (layer, 1));
                    let cell = (u64::from(mip) << 32) | u64::from(layer);
                    record(visit, VIEW_CONTENTS, part, Some(cell), Some(status.is_none()), status.map_or("-", |(why, _, _)| why));
                }
            }
        });
    }

    pub(in crate::gpu::native_frame::images) fn what_if_color_load(&self, surface: &Surface, (first, count): (u32, u32), rect: CoverRect, part: u8, visit: &mut Visit<'_>) {
        let base = self.canon(surface.base);
        let e = self.active.surfaces.get(&base);
        let extent = (surface.extent.width, surface.extent.height);
        let checks = [
            ("draw.attachment.incarnation_present", Some(e.is_some())),
            ("draw.attachment.surface_identity", e.map(|e| identity_matches(e, surface))),
            ("draw.attachment.extent_nonzero", Some(extent_nonzero(extent))),
            ("draw.attachment.image_shape", e.map(image_shape)),
            ("draw.attachment.layer_span", e.map(|e| inside_layers(first, count, e.layers).is_some())),
            ("draw.attachment.color_aspect", e.map(|e| is_color(e, surface))),
        ];
        for (id, value) in checks {
            record(visit, DrawRule::new(id, hole::IMAGE_CONTENTS_UNPROVEN, LOAD_SOURCE), part, Some(base), value, hole::IMAGE_CONTENTS_UNPROVEN);
        }
        let nonempty = rect.0 < rect.2 && rect.1 < rect.3;
        let area = DrawRule::new("draw.attachment.area_inside_extent", hole::IMAGE_CONTENTS_UNPROVEN, LOAD_SOURCE);
        if nonempty {
            record(visit, area, part, None, Some(area_inside(rect, extent)), area.reason());
        } else {
            visit.check(area, part, Outcome::NotApplicable("empty_render_area"), None);
        }
        const REFILL: DrawRule = DrawRule::new("draw.attachment.refill_current", name::IMAGE_MEMORY_WRITE_NOT_APPLIED, LOAD_SOURCE);
        const CONTENTS: DrawRule = DrawRule::new("draw.attachment.cell_contents", hole::IMAGE_CONTENTS_UNPROVEN, LOAD_SOURCE);
        if !nonempty {
            visit.check(CONTENTS, part, Outcome::NotApplicable("empty_render_area"), None);
            return;
        }
        let Some((e, end)) = e.and_then(|e| inside_layers(first, count, e.layers).map(|end| (e, end))) else {
            visit.check(CONTENTS, part, Outcome::Unresolved("attachment_cell_identity_unproved"), None);
            return;
        };
        if !identity_matches(e, surface) || !is_color(e, surface) || !image_shape(e) || !area_inside(rect, extent) {
            visit.check(CONTENTS, part, Outcome::Unresolved("attachment_geometry_or_incarnation_unproved"), None);
            return;
        }
        for layer in first..end {
            let owed = self.refill_view_owed(base, (0, 0), (layer, 1));
            record(visit, REFILL, part, Some(u64::from(layer)), Some(!owed), REFILL.reason());
            let created = e.filled.0 != 0 || e.holes().at(0, layer);
            let unproven = self.contents.ledger.unproven_attachment((base, 0, layer), rect, extent, created, e.incomplete);
            record(visit, CONTENTS, part, Some(u64::from(layer)), Some(unproven.is_none()), unproven.unwrap_or("-"));
        }
    }

    /// Full subresources share the attachment ledger. A read of a view can reach
    /// every texel, sample and channel in the subresources it names.
    pub(in crate::gpu::native_frame::images) fn unproven_view(&self, image: u64, key: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Option<(&'static str, u32, bool)> {
        let e = self.active.surfaces.get(&image)?;
        if e.aspect != vk::ImageAspectFlags::COLOR {
            let plane = if image == key { crate::gpu::native_frame::images::DsPlane::Depth } else { crate::gpu::native_frame::images::DsPlane::Stencil };
            return self.contents.ledger.unproven_of_why(image, key, lo, hi, layers, e.holes_for_plane(plane, layers), e.incomplete);
        }
        let (first, count) = layers;
        let Some(end) = inside_layers(first, count, e.layers) else {
            return Some((hole::IMAGE_CONTENTS_UNPROVEN, lo, false));
        };
        if hi >= e.levels || hi < lo {
            return Some((hole::IMAGE_CONTENTS_UNPROVEN, lo, false));
        }
        (lo..=hi).find_map(|mip| {
            let extent = ((e.width >> mip).max(1), (e.height >> mip).max(1));
            let rect = (0, 0, extent.0, extent.1);
            (first..end).find_map(|layer| {
                let k = (image, mip, layer);
                let created = e.holes().at(mip, layer);
                self.contents.ledger.unproven_attachment(k, rect, extent, created, e.incomplete)
                    .map(|why| (why, mip, self.contents.ledger.refused.contains(&k)))
            })
        })
    }
}
