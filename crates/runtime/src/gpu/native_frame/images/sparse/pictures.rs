//! Residency and backing facts for the saved-replay picture tool.
use super::super::{Entry, NativeImages, bindless::ViewInfo};
use super::units::{self, Place};
use super::{Part, Residency};
use crate::gpu::native_frame::compute::GuestRange;
use crate::gpu::native_frame::issue::seam::Arena;
use crate::gpu::native_frame::prtpics::{Facts, ImageKey, Region, ResidencyMap};
use crate::gpu::native_frame::savefmt::level_extent3;
use ash::vk::{self, Handle};

impl NativeImages {
    pub fn enable_prt_pictures(&mut self) {
        self.log_writers();
        self.prt_reads = Some(Default::default());
    }

    pub(in crate::gpu::native_frame::images) fn picture_key(
        &self,
        arena: &dyn Arena,
        read_base: u64,
    ) -> Option<ImageKey> {
        let base = self.canon(read_base);
        let entry = self.surfaces.get(&base)?;
        if !is_prt(arena, base, entry) {
            return None;
        }
        let aspect = if base != read_base {
            vk::ImageAspectFlags::STENCIL
        } else {
            super::dense::copy_aspect(entry.format, entry.aspect)
        };
        Some(ImageKey {
            base: read_base,
            image_base: base,
            image: entry.image.as_raw(),
            aspect: aspect.as_raw(),
        })
    }

    pub(in crate::gpu::native_frame::images) fn picture_slot(
        &self,
        arena: &dyn Arena,
        view: ViewInfo,
    ) -> Option<ImageKey> {
        let (entry, _) = self.picture_entry(view.base, view.image.as_raw())?;
        if !is_prt(arena, view.base, entry) {
            return None;
        }
        let aspect = vk::ImageAspectFlags::from_raw(view.aspect);
        if !entry.aspect.contains(aspect) {
            return None;
        }
        let base = if aspect == vk::ImageAspectFlags::STENCIL {
            entry.stencil.map_or(view.base, |(base, _)| base)
        } else {
            view.base
        };
        Some(ImageKey {
            base,
            image_base: view.base,
            image: view.image.as_raw(),
            aspect: view.aspect,
        })
    }

    fn picture_entry(
        &self,
        base: u64,
        image: u64,
    ) -> Option<(&Entry, Option<&super::super::Parked>)> {
        if let Some(entry) = self
            .surfaces
            .get(&base)
            .filter(|e| e.image.as_raw() == image)
        {
            return Some((entry, None));
        }
        let parked = self
            .parked
            .get(&base)?
            .iter()
            .find(|p| p.e.image.as_raw() == image)?;
        Some((&parked.e, Some(parked)))
    }

    pub(in crate::gpu::native_frame::images) fn picture_facts(
        &self,
        key: ImageKey,
    ) -> Option<Facts> {
        let base = key.image_base;
        let (entry, parked) = self.picture_entry(base, key.image)?;
        let stencil = key.base != base;
        let depth = if entry.volume { entry.depth } else { 1 };
        let mut layout = if stencil {
            None
        } else {
            entry.layout.as_ref().ok().cloned()
        };
        let (route, residency) = if let Some(record) =
            entry.sparse.and_then(|id| self.sparse.records.get(&id))
        {
            if stencil {
                layout = record.stencil.as_ref().map(|s| s.layout.clone());
            }
            let separate_stencil = stencil && record.extra.stencil.is_some();
            let fs = if separate_stencil {
                &record.extra.stencil.as_ref()?.fs
            } else {
                &record.fs
            };
            let mut regions = Vec::new();
            // Vulkan Sparse Resources: "All mip subresources with a mip level greater than or equal
            // to imageMipTailFirstLod are packed into the mip tail region."
            for &(part, state) in &record.units {
                if state != Residency::Resident {
                    continue;
                }
                match (part, separate_stencil) {
                    (Part::Unit(_), false) | (Part::Stencil(_), true) => {
                        let Some(Place::Blocks {
                            mip_level,
                            array_layer,
                            offset,
                            extent,
                            ..
                        }) = record.place(part)
                        else {
                            return None;
                        };
                        regions.push(Region {
                            mip: mip_level,
                            layer: array_layer,
                            offset,
                            extent,
                        });
                    }
                    (Part::Tail(tail), false) | (Part::StencilTail(tail), true) => {
                        let layers = if fs.single_miptail() {
                            0..entry.layers
                        } else {
                            tail.layer..tail.layer + 1
                        };
                        for mip in units::tail_first(fs, entry.levels)..entry.levels {
                            let (w, h, d) = level_extent3(entry.width, entry.height, mip, depth);
                            for layer in layers.clone() {
                                regions.push(Region {
                                    mip,
                                    layer,
                                    offset: [0; 3],
                                    extent: [w, h, d],
                                });
                            }
                        }
                    }
                    _ => {}
                }
            }
            ("sparse", ResidencyMap::Sparse(regions))
        } else if let Some(dense) = &entry.dense {
            let residency = if stencil {
                ResidencyMap::Unavailable("prt_picture_dense_stencil_residency_unserved")
            } else {
                ResidencyMap::Dense(dense.spans.clone())
            };
            (dense.fallback, residency)
        } else {
            let reason = crate::gpu::native_frame::images::name::PRT_LAYOUT_UNAVAILABLE;
            (reason, ResidencyMap::Unavailable(reason))
        };
        let written_levels = (0..entry.levels)
            .filter(|&mip| {
                !stencil
                    && parked.is_none()
                    && self.ledger.level_recorded(base, mip, (0, entry.layers))
            })
            .collect();
        let image_written = match parked {
            Some(p) => !p.rows.writers.is_empty(),
            None => self.ledger.is_recorded(base),
        };
        Some(Facts {
            format: entry.format,
            aspects: entry.aspect,
            size: [entry.width, entry.height, depth],
            volume: entry.volume,
            levels: entry.levels,
            layers: entry.layers,
            samples: entry.samples,
            filled: entry.filled,
            written_levels,
            route,
            layout,
            residency,
            compressed_guest: entry.compressed(),
            backing_ranges: entry.backing_ranges().collect(),
            image_written,
            write_unproven: entry.prior_shape_wrote || parked.is_some_and(|p| p.shadowed),
        })
    }
}

fn is_prt(arena: &dyn Arena, base: u64, entry: &Entry) -> bool {
    // The image store records every supported sparse or dense route. The plain
    // PRT route with no layout uses the same aperture test as sparse_try.
    entry.sparse.is_some()
        || entry.dense.is_some()
        || (entry.layout.is_err()
            && arena.prt_region(GuestRange {
                base,
                len: entry
                    .slice_extent
                    .unwrap_or(1)
                    .saturating_mul(u64::from(entry.layers)),
            }))
}
