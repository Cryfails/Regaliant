//! covdbz6, rows COVDBZ-0005, 0007, 0016, 0018: the scratch depth/stencil images of the PRT fault round trip (`prtfault::ScratchPlan`).
//!
//! One scratch per (format, samples, width, height, layers, levels, sample locations flag) of a depth image that needed one, made on the first draw that
//! asks and kept by the store until it is dropped (the device is idle then). It is used on the graphics queue only, by commands recorded in the one
//! command buffer of the draw (`draw/prtscratch.rs`), so the recorder orders every use. The usage is the store's own rule for a depth image (Vulkan
//! `VkImageUsageFlagBits`: `DEPTH_STENCIL_ATTACHMENT` to render, `TRANSFER_SRC` and `TRANSFER_DST` to copy, no sampling) and the create flags are the
//! real image's (`SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_EXT` where it was rendered under custom locations). Its contents are always overwritten over the
//! region the draw reaches before the draw (the copy in and the fill of the holes), so nothing of a former draw is read.
//!
//! The scratch has the real image's mip level count (covdbz7 R2: a draw into level m is recorded into level m of the scratch, the copies are between the same
//! level of both images, so the recorder's same-level barrier rule holds), up to 4/3 of the memory of one level.
//!
//! Cost: one image per distinct shape (counted in the census row, no cap: nothing is dropped silently) and one view per distinct (layer range, level).
use super::*;

/// One scratch image and the views made of it, by the layer range they cover.
struct Scratch {
    key: (vk::Format, u32, u32, u32, u32, u32, bool),
    image: vk::Image,
    memory: vk::DeviceMemory,
    bytes: u64,
    aspect: vk::ImageAspectFlags,
    views: Vec<((u32, u32, u32), vk::ImageView)>,
}

/// The scratch images of a store.
#[derive(Default)]
pub(super) struct PrtScratches {
    items: Vec<Scratch>,
}

static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static IMAGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A draw recorded through the scratch round trip (counted by the draw lane).
pub fn note_draw() {
    DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The census row of the round trip: ` prt_fault_scratch_draws=n prt_fault_scratch_images=n prt_fault_scratch_bytes=b`.
pub fn census_row() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    format!(" prt_fault_scratch_draws={} prt_fault_scratch_images={} prt_fault_scratch_bytes={}", DRAWS.load(Relaxed), IMAGES.load(Relaxed), BYTES.load(Relaxed))
}

impl PrtScratches {
    pub(super) fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Destroys every scratch image: the device is idle (the store's drop).
    pub(super) fn free(&mut self, placer: &memplace::SharedPlacer) {
        let c = ctx();
        for s in self.items.drain(..) {
            unsafe {
                for (_, v) in &s.views {
                    c.device.destroy_image_view(*v, None);
                }
                crate::gpu::native_frame::bindless::destroy_owned_image(&c.device, s.image);
                if !placer.release_on(c, s.image) {
                    c.device.free_memory(s.memory, None);
                }
            }
            IMAGES.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            BYTES.fetch_sub(s.bytes, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The scratch for the depth image at `base` (its format, samples, extent, layer and level count) and a view of it over the layers `layers` (first,
    /// count) at mip level `level`, made on the first call: the surface the round trip renders into (`image_aspect` as the real image's). Err `target_prt_fault_scratch_unmade` where
    /// the image or its view cannot be made.
    pub(in crate::gpu::native_frame) fn prt_fault_scratch(&mut self, base: u64, layers: (u32, u32), level: u32) -> Result<Surface, &'static str> {
        let Some(e) = self.active.surfaces.get(&base) else { return Err(prtfault::name::SCRATCH_UNMADE) };
        let (format, samples, width, height, array_layers, levels, aspect, locations) = (e.format, e.samples, e.width, e.height, e.layers, e.levels.max(1), e.aspect, e.locations);
        if level >= levels {
            return Err(prtfault::name::SCRATCH_UNMADE);
        }
        let key = (format, samples, width, height, array_layers, levels, locations);
        let at = match self.depth_bindings.prt_scratch.items.iter().position(|s| s.key == key) {
            Some(i) => i,
            None => {
                let count = if samples <= 1 { vk::SampleCountFlags::TYPE_1 } else { msaaimg::count_flag(samples).ok_or(prtfault::name::SCRATCH_UNMADE)? };
                let spec = createinfo::CreateSpec {
                    flags: msaaimg::create_flags(true, false, locations), image_type: vk::ImageType::TYPE_2D, format,
                    extent: vk::Extent3D { width, height, depth: 1 }, mip_levels: levels, array_layers, samples: count, tiling: vk::ImageTiling::OPTIMAL,
                    usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
                    initial_layout: vk::ImageLayout::UNDEFINED, cube_ok: false,
                };
                let (image, memory) = self.make_image(&spec, None, &None).map_err(|_| prtfault::name::SCRATCH_UNMADE)?;
                let bytes = self.active.placer.placed_of(&[image])[0].map_or(0, |p| p.size);
                IMAGES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                BYTES.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
                self.depth_bindings.prt_scratch.items.push(Scratch { key, image, memory, bytes, aspect, views: Vec::new() });
                self.depth_bindings.prt_scratch.items.len() - 1
            }
        };
        let s = &mut self.depth_bindings.prt_scratch.items[at];
        let view = match s.views.iter().find(|(l, _)| *l == (layers.0, layers.1, level)) {
            Some((_, v)) => *v,
            None => {
                let vi = vk::ImageViewCreateInfo::default().image(s.image).view_type(vk::ImageViewType::TYPE_2D_ARRAY).format(format)
                    .subresource_range(vk::ImageSubresourceRange { aspect_mask: s.aspect, base_mip_level: level, level_count: 1, base_array_layer: layers.0, layer_count: layers.1.max(1) });
                let v = unsafe { ctx().device.create_image_view(&vi, None) }
                    .map_err(crate::gpu::native_frame::hostlife::vk_lost("vkCreateImageView"))
                    .map_err(|_| prtfault::name::SCRATCH_UNMADE)?;
                s.views.push(((layers.0, layers.1, level), v));
                v
            }
        };
        Ok(Surface { base, image: s.image, view, format, extent: vk::Extent3D { width, height, depth: 1 }, aspect: s.aspect, image_aspect: s.aspect })
    }
}
