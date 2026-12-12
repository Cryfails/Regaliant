use super::super::images::{self, CoverRect, ImageWrite};
use super::allwhy::writer_log::{RecordedWrites, Strength};
use super::{ColorSelect, DsFacts, Group, ImageStore, Issue, Item, Regs, StageIo, Surface, Targets, Tsharp, color_enabled, is_null_buffer, reads, rect_to_taint, vk};

pub(super) fn possible_work(issue: &Issue, instances: u32) -> bool {
    match issue {
        Issue::Auto(count) | Issue::Indexed { count, .. } | Issue::Generated { count, .. } => instances != 0 && *count != 0,
        // The resolver supplies the device's argument and possible count word.
        Issue::Indirect { count, .. } => *count != 0,
    }
}

/// The diagnostic LOAD really clears the area, but its stand-in value cannot
/// establish a guest producer for an image read or the dependent resolve.
pub(super) fn diagnostic_clear(log: &mut RecordedWrites<'_>, images: &dyn ImageStore, surface: Surface, level: u32, layers: (u32, u32), area: CoverRect) {
    let mut write = ImageWrite::new(surface.aspect, level, layers, Strength::May);
    write.area = Some(area);
    images.publish_image_write(log, surface, write);
}

pub(super) fn shader(
    log: &mut RecordedWrites<'_>, images: &dyn ImageStore, group: &Group,
    stages: [(Option<&StageIo>, &[Item]); 2],
) {
    let mut buffers = Vec::new();
    let mut stores = Vec::new();
    for (stage, items) in stages {
        let Some(stage) = stage else { continue };
        for item in items {
            match *item {
                Item::Buffer { res, .. } | Item::Address { res } | Item::Formatted { res } if stage.is_written(res) => {
                    if let Ok((range, ..)) = stage.buffer(res)
                        && group.buffers.iter().any(|(key, buf)| *key == (range.base, range.len) && !is_null_buffer(buf))
                    {
                        buffers.push(range);
                    }
                }
                Item::StorageImage { res, .. } if stage.is_written(res) => {
                    if let Ok(words) = stage.storage_texture(res)
                        && let Some((_, surface)) = group.storage.iter().find(|(key, _)| *key == (words, stage.image_uses_of(res).array_form))
                        && surface.view != vk::ImageView::null()
                    {
                        let level = images::view_base_level(&Tsharp::decode(&words));
                        let layers = images::texture_layers(&words);
                        let store = (*surface, level, layers);
                        if !stores.contains(&store) {
                            stores.push(store);
                        }
                    }
                }
                _ => {}
            }
        }
        if stage.unbounded_store.is_some() || stage.gpu_res.iter().any(|g| g.written && !g.table) {
            log.unknown();
        }
    }
    log.may_buffers(buffers);
    for (surface, level, layers) in stores {
        images.publish_image_write(log, surface, ImageWrite::new(surface.aspect, level, layers, Strength::May));
    }
}

pub(super) fn attachments(
    log: &mut RecordedWrites<'_>, images: &dyn ImageStore, group: &Group, regs: &Regs, targets: &Targets,
    colors: ColorSelect, facts: &DsFacts, area: CoverRect, overwrites: Option<&reads::Overwrites>,
    covered: Option<reads::Rect>, tainted: bool,
) {
    let area = (area.0.max(group.area.0), area.1.max(group.area.1), area.2.min(group.area.2), area.3.min(group.area.3));
    let layer_count = targets.layered.unwrap_or(1);
    for (i, entry) in group.colors.iter().enumerate() {
        let mask = colors.mask(i);
        if let (Some(surface), Some(target)) = (entry.filter(|s| color_enabled(mask, targets.colors[i].map_or(0, |t| t.swz), s)), targets.colors[i]) {
            let mut write = ImageWrite::new(surface.aspect, target.mip, (target.first_layer(), target.layers_of(layer_count)), Strength::May);
            write.area = Some(area);
            write.channels = Some((surface.format, super::super::images::format_table::stored_write_mask(mask, target.swz, super::super::images::format_table::target_channels(surface.format))));
            images.publish_image_write(log, surface, write);
        }
    }
    let Some(surface) = group.depth.filter(|_| facts.z_write || facts.s_write || facts.clear_z || facts.clear_s) else { return };
    let Ok(target) = images::depth_target_spec(regs) else { log.unknown(); return };
    for (aspect, writes, proves) in [
        (vk::ImageAspectFlags::DEPTH, facts.z_write || facts.clear_z, !facts.clear_z && overwrites.is_some_and(|o| o.depth)),
        (vk::ImageAspectFlags::STENCIL, facts.s_write || facts.clear_s, !facts.clear_s && overwrites.is_some_and(|o| o.stencil)),
    ] {
        if !writes { continue; }
        let mut write = ImageWrite::new(aspect, target.mip, (target.slice, layer_count), Strength::May);
        write.area = Some(area);
        images.publish_image_write(log, surface, write);
        if proves && !tainted && log.unconditionally_launched() && let Some(rect) = covered {
            // coverproof proves one layer and excludes the modes that can send
            // the primitive to a different layer.
            write.range.layer_count = 1;
            write.area = Some(rect_to_taint(rect));
            write.strength = Strength::Definite;
            images.publish_image_write(log, surface, write);
        }
    }
}
