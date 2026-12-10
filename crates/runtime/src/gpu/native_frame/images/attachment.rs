use super::{Area, CoverRect, Hole, ImageDiagnostics, NativeImages, Surface, cover, hole, name};
use ash::vk;

/// Vulkan Render Pass, Attachment Load Operations: “the previous contents of the image within the
/// render area will be preserved as the initial values.” LOAD preserves the bound image; it cannot
/// recover the result of a newer write through another image at overlapping guest addresses.
pub(super) fn holes<D: ImageDiagnostics>(images: &NativeImages<D>, surface: &Surface, layer: u32, rect: CoverRect) -> Vec<Hole> {
    let base = images.canon(surface.base);
    let Some(e) = images.surfaces.get(&base) else { return vec![Hole::new(hole::IMAGE_CONTENTS_UNPROVEN, surface.base)] };
    let extent = (surface.extent.width, surface.extent.height);
    if e.image != surface.image || e.format != surface.format || (e.width, e.height) != extent || extent.0 == 0 || extent.1 == 0
        || e.volume || e.levels == 0 || layer >= e.layers || e.aspect != vk::ImageAspectFlags::COLOR || surface.aspect != e.aspect
    {
        return vec![Hole::new(hole::IMAGE_CONTENTS_UNPROVEN, surface.base)];
    }
    // The scissor is an outer bound on reads. The prior draw's must-write rectangle is an inner bound on writes.
    let Some(rect) = cover::clip(rect, extent) else { return Vec::new() };
    let key = (base, 0, layer);
    let created = e.holes().at(0, layer);
    let Some(reason) = images.ledger.unproven_attachment(key, rect, extent, created, e.incomplete) else { return Vec::new() };
    let make = |n: &str| Hole {
        name: n.to_owned(), addr: surface.base, at: None,
        area: Some(Area { surface: surface.base, x: 0, y: 0, w: extent.0, h: extent.1 }), detail: None, span: None,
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
