//! Bounded texel regions shared by the native fetch and the saved-format upload.
use super::Block;
use ash::vk;

pub(super) const LOCAL: u32 = 8;
pub(super) const PIXEL_BYTES: u64 = 16; // the shader's vec4 in StorageBuffer

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Rect {
    pub origin: [u32; 2],
    pub size: [u32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ReadbackRegion {
    pub rect: Rect,
    pub first_plane: u32,
    pub planes: u32,
}

impl ReadbackRegion {
    pub fn split(self, block: Block) -> Option<[Self; 2]> {
        let mut first = self;
        let mut second = self;
        if self.planes > 1 {
            first.planes /= 2;
            second.first_plane += first.planes;
            second.planes -= first.planes;
        } else {
            // Vulkan Copies, VUID-vkCmdCopyBufferToImage-dstImage-00207/00208:
            // the new interior edge must fall on a texel-block boundary.
            let [w, h] = self.rect.size;
            let cuts = [
                w.div_ceil(block.width) / 2 * block.width,
                h.div_ceil(block.height) / 2 * block.height,
            ];
            let axis = usize::from(cuts[1] > cuts[0]);
            let cut = cuts[axis];
            if cut == 0 {
                return None;
            }
            first.rect.size[axis] = cut;
            second.rect.origin[axis] += cut;
            second.rect.size[axis] -= cut;
        }
        Some([first, second])
    }
}

#[derive(Clone, Copy)]
pub(super) struct Limits {
    pub buffer: u64,
    pub storage: u32,
    pub dimension: u32,
    pub groups: [u32; 3],
    pub reference: Option<vk::ImageFormatProperties>,
}

pub(super) struct Plan {
    full: [u32; 2],
    tile: [u32; 2],
    pub planes: u32,
}

impl Plan {
    pub fn new(full: [u32; 2], block: Block, limits: Limits) -> Option<Self> {
        let [w, h] = full;
        if w == 0 || h == 0 {
            return None;
        }
        // Vulkan Limits: maxBufferSize is the "maximum size of a buffer that
        // can be created"; maxStorageBufferRange bounds "the range that can
        // be specified in the descriptor" of a storage buffer.
        // Each packed upload has at most one format block per texel, even
        // when a compressed image ends in a one-texel edge.
        let pixels = (limits.buffer / PIXEL_BYTES.max(u64::from(block.bytes)))
            .min(u64::from(limits.storage) / PIXEL_BYTES);
        let [gx, gy, gz] = limits.groups;
        let (mut x, mut y) = (
            w.min(limits.dimension).min(gx.saturating_mul(LOCAL)),
            h.min(limits.dimension).min(gy.saturating_mul(LOCAL)),
        );
        let mut layers = gz;
        if let Some(offer) = limits.reference {
            x = x.min(offer.max_extent.width);
            y = y.min(offer.max_extent.height);
            layers = layers.min(offer.max_array_layers);
        }
        // Vulkan Copies, VUID-vkCmdCopyBufferToImage-dstImage-00207/00208:
        // a partial compressed copy's extent is a multiple of its texel block
        // extent unless the region reaches the subresource edge. Keeping starts
        // block-aligned lets each reference region be one tightly packed image.
        let extent = |bound: u64, full: u32, block: u32| {
            if bound >= u64::from(full) {
                full
            } else {
                (bound as u32 / block) * block
            }
        };
        let min_rows = h.min(block.height);
        let tw = extent(
            u64::from(x).min(pixels / u64::from(min_rows)),
            w,
            block.width,
        );
        let th = extent(
            u64::from(y).min(pixels / u64::from(tw.max(1))),
            h,
            block.height,
        );
        if tw == 0 || th == 0 || layers == 0 {
            return None;
        }
        let area = u64::from(tw) * u64::from(th);
        // Keep the existing 16 MiB target for coalescing extra layers. Every
        // region that fits the device can still run, including a larger single plane.
        let target_planes = ((16 << 20) / PIXEL_BYTES / area).max(1);
        let planes = (pixels / area).min(target_planes).min(u64::from(layers)) as u32;
        Some(Self {
            full,
            tile: [tw, th],
            planes,
        })
    }

    pub fn plane_batches(&self, slices: u32, samples: u32) -> impl Iterator<Item = (u32, u32)> {
        let mut first = 0;
        let total = slices * samples;
        let planes = self.planes;
        std::iter::from_fn(move || {
            if first == total {
                return None;
            }
            let remaining = if samples > 1 {
                samples - first % samples
            } else {
                total - first
            };
            let count = remaining.min(planes);
            let batch = (first, count);
            first += count;
            Some(batch)
        })
    }

    pub fn regions(&self) -> impl Iterator<Item = Rect> + '_ {
        let [w, h] = self.full;
        let [tw, th] = self.tile;
        (0..h).step_by(th as usize).flat_map(move |y| {
            (0..w).step_by(tw as usize).map(move |x| Rect {
                origin: [x, y],
                size: [tw.min(w - x), th.min(h - y)],
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fabricated_device_limits_split_each_axis_and_cover_partial_blocks_once() {
        let full = [19, 17];
        let block = Block {
            width: 4,
            height: 4,
            bytes: 16,
        };
        let generous = Limits {
            buffer: 1 << 20,
            storage: 1 << 20,
            dimension: 128,
            groups: [128; 3],
            reference: None,
        };
        let whole = Rect {
            origin: [0, 0],
            size: full,
        };
        let plan = Plan::new(full, block, generous).unwrap();
        assert_eq!(plan.regions().collect::<Vec<_>>(), [whole]);
        for limits in [
            Limits {
                buffer: 16 * 8 * 8,
                ..generous
            },
            Limits {
                storage: 16 * 8 * 8,
                ..generous
            },
            Limits {
                dimension: 9,
                ..generous
            },
            Limits {
                groups: [1, 1, 2],
                ..generous
            },
            Limits {
                reference: Some(
                    vk::ImageFormatProperties::default()
                        .max_extent(vk::Extent3D {
                            width: 8,
                            height: 8,
                            depth: 1,
                        })
                        .max_array_layers(2),
                ),
                ..generous
            },
        ] {
            let plan = Plan::new(full, block, limits).unwrap();
            let mut seen = [[0; 19]; 17];
            let regions = plan.regions().collect::<Vec<_>>();
            assert!(regions.len() > 1);
            for Rect {
                origin: [x, y],
                size: [w, h],
            } in regions
            {
                assert_eq!((x % 4, y % 4), (0, 0));
                assert!(w % 4 == 0 || x + w == full[0]);
                assert!(h % 4 == 0 || y + h == full[1]);
                assert!(w <= limits.dimension && h <= limits.dimension);
                assert!(w.div_ceil(LOCAL) <= limits.groups[0]);
                assert!(h.div_ceil(LOCAL) <= limits.groups[1]);
                assert!(plan.planes <= limits.groups[2]);
                if let Some(offer) = limits.reference {
                    assert!(w <= offer.max_extent.width && h <= offer.max_extent.height);
                    assert!(plan.planes <= offer.max_array_layers);
                }
                let bytes = u64::from(w * h * plan.planes) * PIXEL_BYTES;
                assert!(bytes <= limits.buffer && bytes <= u64::from(limits.storage));
                for row in &mut seen[y as usize..(y + h) as usize] {
                    for texel in &mut row[x as usize..(x + w) as usize] {
                        *texel += 1;
                    }
                }
            }
            assert_eq!(seen, [[1; 19]; 17]);
        }
        assert!(
            Plan::new(
                full,
                block,
                Limits {
                    buffer: 255,
                    ..generous
                }
            )
            .is_none()
        );
    }
}
