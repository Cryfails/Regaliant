use crate::gpu::native_frame::images::{Area, CoverRect, Entry, FrameStart, Hole, ImageDiagnostics, NativeImages, Surface, cover, hole, name};
use ash::vk;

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
    let Some(end) = first.checked_add(count) else { return unproven() };
    if e.image != surface.image || e.format != surface.format || (e.width, e.height) != extent || extent.0 == 0 || extent.1 == 0
        || e.volume || e.levels == 0 || count == 0 || end > e.layers || e.aspect != vk::ImageAspectFlags::COLOR || surface.aspect != e.aspect || surface.image_aspect != e.aspect
    {
        return unproven();
    }
    if rect.0 >= rect.2 || rect.1 >= rect.3 {
        return Vec::new();
    }
    if cover::clip(rect, extent) != Some(rect) {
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
    if e.aspect != vk::ImageAspectFlags::COLOR || e.volume || level >= e.levels || layer >= e.layers {
        return false;
    }
    if f.prev.unknown_writer || f.prev.surfaces.contains(&base) {
        return false;
    }
    if f.prev.ranges.len() == 0 && f.changed.is_empty() {
        return true;
    }
    let bytes = e.cell_span(level, layer).map(|(start, end)| (start, end - start)).or(e.range);
    bytes.is_some_and(|(b, l)| {
        !f.prev.ranges.overlaps(b, b.saturating_add(l)) && !crate::gpu::native_frame::images::ledger::meets_block(&f.changed, b, l)
    })
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Full subresources share the attachment ledger. A read of a view can reach
    /// every texel, sample and channel in the subresources it names.
    pub(in crate::gpu::native_frame::images) fn unproven_view(&self, image: u64, key: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Option<(&'static str, u32, bool)> {
        let e = self.active.surfaces.get(&image)?;
        if e.aspect != vk::ImageAspectFlags::COLOR {
            let plane = if image == key { crate::gpu::native_frame::images::DsPlane::Depth } else { crate::gpu::native_frame::images::DsPlane::Stencil };
            return self.contents.ledger.unproven_of_why(image, key, lo, hi, layers, e.holes_for_plane(plane, layers), e.incomplete);
        }
        let (first, count) = layers;
        let Some(end) = first.checked_add(count).filter(|&end| end <= e.layers && count != 0) else {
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
