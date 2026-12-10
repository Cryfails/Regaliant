//! Residency and backing facts for the saved-replay picture tool.
use super::super::NativeImages;
use super::units::{self, Place};
use super::{Part, Residency};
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
        read_base: u64,
    ) -> Option<ImageKey> {
        let base = self.canon(read_base);
        let entry = self.surfaces.get(&base)?;
        if entry.sparse.is_none() && entry.dense.is_none() {
            return None;
        }
        let aspect = if base != read_base {
            vk::ImageAspectFlags::STENCIL
        } else {
            super::dense::copy_aspect(entry.format, entry.aspect)
        };
        Some(ImageKey {
            base: read_base,
            image: entry.image.as_raw(),
            aspect: aspect.as_raw(),
        })
    }

    pub(in crate::gpu::native_frame::images) fn picture_facts(
        &self,
        key: ImageKey,
    ) -> Option<Facts> {
        let base = self.canon(key.base);
        let entry = self.surfaces.get(&base)?;
        if entry.image.as_raw() != key.image {
            return None;
        }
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
        } else {
            let dense = entry.dense.as_ref()?;
            let residency = if stencil {
                ResidencyMap::Unavailable("prt_picture_dense_stencil_residency_unserved")
            } else {
                ResidencyMap::Dense(dense.spans.clone())
            };
            (dense.fallback, residency)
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
            route,
            layout,
            residency,
            compressed_guest: entry.compressed(),
        })
    }
}
