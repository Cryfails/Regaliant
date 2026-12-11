//! Layout evidence available at each save hold without executing its commands.

use super::{Plane, Span};
use crate::gpu::native_frame::{
    file_host::Save,
    images::{self, target_spec},
    regs::Regs,
};
use ash::vk;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum PlaneSource {
    Chronology,
    ColourSlot(u32),
    DepthTarget,
    PackedImage(usize),
    Metadata(usize),
}

/// A record identity is scoped to its hold. The base alone identifies neither
/// a layout nor an incarnation. Packed records sharing a base, format and
/// dimensions can have separate records even within the same hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct SavedPlaneKey {
    pub generation: u64,
    pub source: PlaneSource,
    pub image: u64,
    pub aspect: u32,
    pub start: u64,
    pub end: Option<u64>,
}

impl SavedPlaneKey {
    pub(super) fn chronology(generation: u64, plane: Plane) -> Self {
        Self {
            generation,
            source: PlaneSource::Chronology,
            image: plane.image,
            aspect: plane.aspect,
            start: plane.start,
            end: Some(plane.end),
        }
    }
}

#[derive(Default)]
pub(super) struct SavedPlaneIndex {
    holds: BTreeMap<u64, Vec<SavedPlaneKey>>,
}

impl SavedPlaneIndex {
    pub(super) fn read(save: &Save, frames: impl IntoIterator<Item = usize>) -> Self {
        let mut index = Self::default();
        for frame in frames {
            let Some(maps) = &save.meta.maps[frame] else {
                continue;
            };
            let generation = maps.gen0;
            let hold = index.holds.entry(generation).or_default();
            let mut add = |source, image, aspect: vk::ImageAspectFlags, start, end: Option<u64>| {
                hold.push(SavedPlaneKey {
                    generation,
                    source,
                    image,
                    aspect: aspect.as_raw(),
                    start,
                    end: end.filter(|&end| start < end),
                });
            };
            // NFSAVE3 GimgRec::bytes is a packed readback length. Only the
            // explicit guest layout carries an allocation length.
            if let Some(gimg) = &save.meta.gimg[frame] {
                for (record, image) in gimg.recs.iter().enumerate() {
                    let source = PlaneSource::PackedImage(record);
                    let aspect = if image.stencil_layout.is_some() {
                        vk::ImageAspectFlags::STENCIL
                    } else {
                        vk::ImageAspectFlags::empty()
                    };
                    let end = image
                        .stencil_layout
                        .and_then(|s| image.base.checked_add(s.bytes));
                    add(source, image.base, aspect, image.base, end);
                    if let Some(h) = image.stencil_layout.and_then(|s| s.htile) {
                        add(
                            source,
                            image.base,
                            vk::ImageAspectFlags::METADATA,
                            h.base,
                            h.base.checked_add(h.bytes),
                        );
                    }
                }
            }
            // The hold's graphics register file can prove a target's own
            // guest geometry using the same decoders as the native bind.
            // This never supplies a layout for an unrelated packed record.
            if let Ok(Some(seeds)) = save.regs(frame) {
                let mut gfx = seeds.iter().filter(|(q, _)| *q == crate::gpu::GFX);
                if let (Some((_, seed)), None) = (gfx.next(), gfx.next()) {
                    let mut regs = Regs::new();
                    regs.ctx.clone_from(&seed.ctx);
                    for slot in 0..8 {
                        let Ok(target) = images::color_target_spec(&regs, slot) else {
                            continue;
                        };
                        if target.base == 0 {
                            continue;
                        }
                        let source = PlaneSource::ColourSlot(slot);
                        let end = images::target_bytes(&target, false)
                            .ok()
                            .and_then(|r| r.base.checked_add(r.len));
                        add(
                            source,
                            target.base,
                            vk::ImageAspectFlags::COLOR,
                            target.base,
                            end,
                        );
                        if target.compressed {
                            let meta = target_spec::dcc_bind(&regs, slot, &target);
                            add(
                                source,
                                target.base,
                                vk::ImageAspectFlags::METADATA,
                                meta.base,
                                meta.size.ok().and_then(|len| meta.base.checked_add(len)),
                            );
                        }
                    }
                    if let Ok(target) = images::depth_target_spec(&regs) {
                        let source = PlaneSource::DepthTarget;
                        let end = images::target_bytes(&target, true)
                            .ok()
                            .and_then(|r| r.base.checked_add(r.len));
                        add(
                            source,
                            target.base,
                            vk::ImageAspectFlags::DEPTH,
                            target.base,
                            end,
                        );
                        if target.stencil {
                            let end = images::stencil_bytes(
                                &target,
                                target.stencil_sw_mode << 4,
                                target.stencil_base,
                            )
                            .ok()
                            .and_then(|r| r.base.checked_add(r.len));
                            add(
                                source,
                                target.base,
                                vk::ImageAspectFlags::STENCIL,
                                target.stencil_base,
                                end,
                            );
                        }
                        if target.compressed {
                            let meta = target_spec::htile_bind(&regs, &target);
                            add(
                                source,
                                target.base,
                                vk::ImageAspectFlags::METADATA,
                                meta.base,
                                meta.size.ok().and_then(|len| meta.base.checked_add(len)),
                            );
                        }
                    }
                }
            }
            for (record, &(base, image, _)) in save.meta.metab[frame].iter().enumerate() {
                add(
                    PlaneSource::Metadata(record),
                    image,
                    vk::ImageAspectFlags::METADATA,
                    base,
                    None,
                );
            }
        }
        index
    }

    pub(super) fn at_hold(&self, generation: u64) -> &[SavedPlaneKey] {
        self.holds.get(&generation).map_or(&[], Vec::as_slice)
    }

    /// A missing end can only rule out events wholly below the plane base.
    pub(super) fn possibly_touches(key: SavedPlaneKey, (lo, hi): Span) -> bool {
        key.start < hi && key.end.is_none_or(|end| lo < end)
    }
}
