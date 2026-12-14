//! The fragment shading rate attachment of a pass, built on the device from the guest's own HTILE (covdbz4, row COVDBZ-0034).
//!
//! The console's depth surface can hold a shading rate per 8 x 8 pixels in its HTILE (`DB_HTILE_SURFACE.VRS_HTILE_ENCODING`, the `zs_vrs`
//! dword of Mesa `ac_descriptors.c`: `vrs_x` bits 7:6 and `vrs_y` bits 11:10), and `PA_CL_VRS_CNTL.HTILE_RATE_COMBINER_MODE` combines it with
//! the draw's rate. Vulkan's form of that surface is the fragment shading rate attachment (VK_KHR_fragment_shading_rate: one `R8_UINT` texel per
//! texel size of pixels, `(log2 width << 2) | log2 height`), combined by the pipeline's second combiner op (`vkCmdSetFragmentShadingRateKHR`).
//!
//! The attachment is made by two kernels the engine already has the shape of, neither reading HTILE on the CPU nor decoding it in a pixel
//! program: `gpudetile`'s gather puts the guest's HTILE dwords of the depth surface in tight rows of one dword a tile (the HTILE address rule is
//! the same XOR-linear rule as a surface's: `sparse::depth_remap::htile_rate_gather`), `gpuword`'s kernel turns four of them into the four texels
//! of a dword, and one buffer to image copy puts the texels in the attachment image. Per pass that has an HTILE rate: three dispatches' worth of
//! work over `width / 8 x height / 8` dwords (about 32 KiB for 1920 x 1080), two barriers each, one copy, two image barriers, a staging buffer
//! held until the frame's fence. Nothing per draw; draws of a pass with no HTILE rate (every draw of the saved frames) cost nothing.
//!
//! Where the device cannot (no shading rate attachment feature, a texel size other than 8 x 8, no buffer device addresses, an HTILE the arena
//! cannot place on the device, more than one array layer, a mipped target) the pass has no attachment and each draw is told the HTILE rate was 1x1,
//! the finest (`vrs_htile_rate_full`): `Fsr::resolve` folds the combiner with a 1x1 HTILE rate, so a draw is never shaded coarser than the console.

use super::*;
use crate::gpu::native_frame::hostlife::vk_lost;
use std::sync::Mutex;

/// The HTILE of the pass's depth surface: its guest base, extent and sample count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RateSource {
    /// DB_HTILE_SURFACE.VRS_HTILE_ENCODING of the surface: 1 the 2 bit form (x rate bit 10, y rate bit 11), 2 the 4 bit form (x bits 7:6, y bits 11:10).
    pub encoding: u8,
    pub base: u64,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
}

/// The attachment of a pass: the view to bind and its texel size in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RateAttachment {
    pub view: vk::ImageView,
    pub texel: u32,
}

struct RateImage {
    width: u32,
    height: u32,
    image: vk::Image,
    view: vk::ImageView,
}

/// The images made so far, one per size, written whole before every pass that uses one (a barrier from all earlier commands orders the new
/// write after the reads of the earlier passes in the one queue); at most `POOL_SIZES` sizes, a pass of another size has no attachment.
static POOL: Mutex<Vec<RateImage>> = Mutex::new(Vec::new());
const POOL_SIZES: usize = 8;

/// The texel size the engine's attachment has: the HTILE rate is per 8 x 8 pixels, so a device whose attachment texel size range includes 8 x 8 takes
/// it as it is. (A device that only has larger texels is `vrs_htile_rate_full`.)
pub fn texel_of(caps: &crate::gpu::offer::FsrCaps) -> Option<u32> {
    crate::gpu::native_pass::direct::part::attachment_texel(caps)
}

fn rate_image(width: u32, height: u32) -> Result<(vk::Image, vk::ImageView), &'static str> {
    let c = ctx();
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(r) = pool.iter().find(|r| r.width == width && r.height == height) {
        return Ok((r.image, r.view));
    }
    if pool.len() >= POOL_SIZES {
        return Err("vrs_rate_pool_full");
    }
    let ici = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R8_UINT)
        .extent(vk::Extent3D { width, height, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR | vk::ImageUsageFlags::TRANSFER_DST);
    unsafe {
        let image = c.device.create_image(&ici, None).map_err(vk_lost("vkCreateImage")).map_err(|e| {
            crate::warn!("native images: shading rate attachment {width}x{height}: {e}");
            "vrs_rate_image"
        })?;
        let placer = memplace::SharedPlacer::default();
        let placed = match placer.place_on(c, image) {
            Ok(p) => p,
            Err(e) => {
                crate::warn!("native images: shading rate attachment memory: {e}");
                crate::gpu::native_frame::bindless::destroy_owned_image(&c.device, image);
                return Err("vrs_rate_image");
            }
        };
        if c.device.bind_image_memory(image, placed.memory, placed.offset).map_err(vk_lost("vkBindImageMemory")).is_err() {
            crate::gpu::native_frame::bindless::destroy_owned_image(&c.device, image);
            placer.release_on(c, image);
            return Err("vrs_rate_image");
        }
        let vi = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8_UINT)
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 });
        let Ok(view) = c.device.create_image_view(&vi, None).map_err(vk_lost("vkCreateImageView")) else {
            crate::gpu::native_frame::bindless::destroy_owned_image(&c.device, image);
            placer.release_on(c, image);
            return Err("vrs_rate_image");
        };
        pool.push(RateImage { width, height, image, view });
        Ok((image, view))
    }
}

fn barrier(cmd: vk::CommandBuffer, image: vk::Image, new: vk::ImageLayout, dst_stage: vk::PipelineStageFlags2, dst_access: vk::AccessFlags2) {
    let c = ctx();
    let b = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        // The whole image is written before it is read: the earlier contents are not wanted.
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 })];
    unsafe { c.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b)) };
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The attachment of a pass whose depth surface has an HTILE rate: recorded into the command buffer outside a rendering instance (the caller
    /// begins the rendering after this), or the name of what the device or the arena could not give (`vrs_htile_rate_full`).
    pub fn build_htile_rate(&mut self, io: &mut Io<'_>, source: RateSource, caps: &crate::gpu::offer::FsrCaps) -> Result<RateAttachment, &'static str> {
        let Some(texel) = texel_of(caps) else { return Err("vrs_attachment_texel") };
        if !super::super::gpudetile::available() || !super::super::gpuword::available() {
            return Err("vrs_kernel_unavailable");
        }
        let words = super::sparse::depth_remap::htile_rate_gather(source.width, source.height, source.samples, 0).ok_or("vrs_htile_extent")?;
        let (tw, th, n, bytes) = (words[1], words[2], words[7], u64::from(words[10]));
        let range = GuestRange { base: source.base, len: bytes };
        if io.arena.non_resident(range) {
            return Err("vrs_htile_nonresident");
        }
        let guest = io.arena.locate(range).map_err(|_| "vrs_htile_unlocated")?;
        if guest.offset % 4 != 0 {
            return Err("vrs_htile_unaligned");
        }
        let (image, view) = rate_image(tw, th)?;
        let c = ctx();
        // The gathered dwords (a slot of the gather's rounding), then the texels (a dword a four tiles, rounded to 16 bytes).
        let gathered = super::super::gpudetile::slot_bytes(n);
        let total = gathered + u64::from(n).next_multiple_of(16).max(16);
        let (buffer, memory, addr) = c.device_buffer_addressed(total, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC).map_err(|e| {
            crate::warn!("native images: shading rate staging {total} bytes: {e}");
            "vrs_rate_staging"
        })?;
        self.hold(super::super::memstat::Kind::Upload, buffer, memory, total);
        io.rec.buffer_use(guest, Use::Read);
        let src = c.buffer_address(guest.buffer).wrapping_add(guest.offset);
        let cmd = io.rec.cmd();
        super::super::gpudetile::record(cmd, &[super::super::gpudetile::Job { src, dst: addr, words }])?;
        super::super::gpuword::record(cmd, &[super::super::gpuword::Job { src: addr, dst: addr + gathered, count: n.div_ceil(4), mode: if source.encoding == 1 { super::super::gpuword::Mode::HtileRate2Bit } else { super::super::gpuword::Mode::HtileRate }, aux: n }])?;
        barrier(cmd, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE);
        let region = vk::BufferImageCopy::default()
            .buffer_offset(gathered)
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
            .image_extent(vk::Extent3D { width: tw, height: th, depth: 1 });
        unsafe { c.device.cmd_copy_buffer_to_image(cmd, buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]) };
        // Between the copy and the fragment shading rate attachment read: a transition from the copy's layout.
        let to_read = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR)
            .dst_access_mask(vk::AccessFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_KHR)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 })];
        unsafe { c.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_read)) };
        Ok(RateAttachment { view, texel })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::offer::{FsrCaps, Report};

    /// The attachment's texel size is 8 x 8 where the device's range holds it, with the feature on: made-up reports of a device that offers
    /// 8 to 32, one that only has 16 and larger, one that lacks the feature, and one without the extension.
    #[test]
    fn covdbz4_the_attachment_texel_is_eight_where_the_device_offers_it() {
        let mut r = Report::everything();
        assert_eq!(texel_of(&FsrCaps::of(&r)), Some(8));
        r.limits.fsr.min_attachment_texel_size = [16, 16];
        assert_eq!(texel_of(&FsrCaps::of(&r)), None);
        let mut r = Report::everything();
        r.limits.fsr.max_attachment_texel_size = [4, 4];
        assert_eq!(texel_of(&FsrCaps::of(&r)), None);
        let mut r = Report::everything();
        r.features.attachment_fragment_shading_rate = false;
        assert_eq!(texel_of(&FsrCaps::of(&r)), None);
        let mut r = Report::everything();
        r.extensions.remove("VK_KHR_fragment_shading_rate");
        assert_eq!(texel_of(&FsrCaps::of(&r)), None);
        assert_eq!(texel_of(&FsrCaps::OFF), None);
    }
}
