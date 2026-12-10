use super::{Area, CoverRect, Entry, FrameStart, Hole, NativeImages, Surface, cover, hole, name};
use ash::vk;

/// VkAttachmentLoadOp: “the previous contents of the image within the
/// render area will be preserved as the initial values.” LOAD preserves the bound image; it cannot
/// recover the result of a newer write through another image at overlapping guest addresses.
/// https://docs.vulkan.org/refpages/latest/refpages/source/VkAttachmentLoadOp.html
pub(super) fn holes(images: &NativeImages, surface: &Surface, layer: u32, rect: CoverRect) -> Vec<Hole> {
    let base = images.canon(surface.base);
    let Some(e) = images.surfaces.get(&base) else { return vec![Hole::new(hole::IMAGE_CONTENTS_UNPROVEN, surface.base)] };
    let extent = (surface.extent.width, surface.extent.height);
    if e.image != surface.image || e.format != surface.format || (e.width, e.height) != extent || extent.0 == 0 || extent.1 == 0
        || e.volume || e.levels == 0 || layer >= e.layers || e.aspect != vk::ImageAspectFlags::COLOR || surface.aspect != e.aspect || surface.image_aspect != e.aspect
    {
        return vec![Hole::new(hole::IMAGE_CONTENTS_UNPROVEN, surface.base)];
    }
    let Some(rect) = cover::clip(rect, extent) else { return Vec::new() };
    let key = (base, 0, layer);
    // A clean upload interval is evidence of initial contents. A bind or an empty pending
    // list alone is insufficient, including after the first touch of a carried image.
    let created = e.filled.0 != 0 || e.holes().at(0, layer);
    let Some(reason) = images.ledger.unproven_attachment(key, rect, extent, created, e.incomplete) else { return Vec::new() };
    let make = |n: &str| Hole {
        name: n.to_owned(), addr: surface.base, at: None,
        area: Some(Area { surface: surface.base, x: rect.0, y: rect.1, w: rect.2 - rect.0, h: rect.3 - rect.1 }), detail: None, span: None,
    };
    let mut holes = Vec::new();
    if reason == hole::READ_BEFORE_WRITE {
        holes.push(make(reason));
    }
    for n in &e.pending {
        // The alias name is image-wide, while the alias mark and the device-value exception are per cell.
        let applies = match n.as_str() {
            name::CARRY_INCOMPLETE => e.incomplete,
            hole::IMAGE_CONTENTS_UNPROVEN => created,
            _ => created && e.created_holes,
        };
        if applies && (n != reason || reason != hole::READ_BEFORE_WRITE) {
            holes.push(make(n));
        }
    }
    if holes.is_empty() {
        holes.push(make(reason));
    }
    holes
}

/// A cover belongs to the retained image. The next capture can invalidate it through a changed
/// backing block or a previous-frame writer the image ledger could not account for.
pub(super) fn keeps_cover(e: &Entry, (base, level, layer): (u64, u32, u32), f: &FrameStart) -> bool {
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
        !f.prev.ranges.overlaps(b, b.saturating_add(l)) && !super::ledger::meets_block(&f.changed, b, l)
    })
}
