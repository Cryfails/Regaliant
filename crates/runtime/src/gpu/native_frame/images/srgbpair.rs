//! The sRGB view of an image, paid only by the images a force-degamma sampler reads (piece cgshdsampler3, on cgshdsampler2).
//!
//! A force-degamma S# (word 0 bit 20, RDNA2 ISA Table 46: "force format to srgb if data_format allows") reads its image through the sRGB
//! twin of the T#'s format. Vulkan, "Format Compatibility Classes" and `VkImageCreateInfo`: an image is viewable as a compatible format of
//! another interpretation only when it is made with `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT`, and `VkImageFormatListCreateInfo` (Vulkan 1.2
//! core) names the formats it will be viewed as, which lets a driver keep a mutable image compressed. A mutable image costs on drivers that
//! do not keep it compressed, and the saves hold no force-degamma sampler use in any of their sampler uses, so no image is made so up
//! front. The rule here:
//!
//! * An image is made plain (no flag, no list), unless its guest base is in `NativeImages::srgb_family`.
//! * The first time a force-degamma sampler reads a T# whose format has an sRGB twin, the guest base joins `srgb_family`. An image made
//!   after that is made viewable as the twin (`create.rs`), so a grown image, a new shape of the memory or an evicted image made again
//!   keeps it; an image of that base held plain is made again by [`NativeImages::srgb_remake`]: a new image of the same shape, viewable as
//!   the twin, every level and layer copied on the GPU (`vkCmdCopyImage`, same format: VUID-vkCmdCopyImage-srcImage-01548), the old image
//!   retired through `bury`. The copy is recorded before the draw or dispatch that reads the image (the caller is making that command's
//!   view and the recorder orders the transfer write before the sampled read), so the command samples the new image.
//! * A format without a twin, an image that is not a 2D colour image, and a device that offers no image format lists (or no such image of
//!   the shape) are not made again: the use keeps its named refusal (`degamma_view_format`).
//!
//! Cost: nothing per frame for an image no force-degamma sampler reads (the one set lookup at creation); for each image one that reads, one
//! image creation, one copy of its levels and one view for each view it had, once. A bind of an image already viewable as the twin pays
//! only the comparison in `needs_srgb_pair`.

use crate::gpu::native_frame::images::*;

#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct ViewFamily {
    /// What the device gives an image made viewable as its format's sRGB twin, by (format, usage, cube compatible): the extent, layer and
    /// level limits, or None when no such image can be made (`srgb_pair_for`). One driver call the first time a combination is asked.
    pub(in crate::gpu::native_frame::images) srgb_limits: HashMap<(i32, u32, bool), Option<(u32, u32, u32)>>,
    /// The guest images (by base) a force-degamma sampler has read: every image the store makes of such a base is made viewable as the sRGB
    /// twin of its format (`srgbpair.rs`), so a re-creation (a grown image, a new shape of the memory, an evicted image made again) keeps it.
    /// Every other image is made plain. Cleared for a base the guest gave back (`retire_gone`).
    pub(in crate::gpu::native_frame::images) srgb_family: BTreeSet<u64>,
    /// Images made again viewable as their sRGB twin (`srgb_remake`), for the tests: each is once per image.
    pub(in crate::gpu::native_frame::images) srgb_remade: u64,
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The image at `base` made again viewable as its format's sRGB twin, its contents carried over on the GPU (see the module doc). Ok with
    /// nothing changed where the image cannot be (or need not be) made so: the caller's `degamma_view_format` names the refusal. `Err`: the
    /// image is bound as a render target by the current command (`surface_alias`), or a Vulkan call failed (`image_create`).
    pub(in crate::gpu::native_frame::images) fn srgb_remake(&mut self, io: &mut Io<'_>, base: u64) -> Result<(), &'static str> {
        let Some(old) = self.active.surfaces.get(&base) else { return Ok(()) };
        // Only a one-sample dense 2D colour image of a format with a twin: a volume, a depth or stencil image has none (`srgb_pair_for` answers a
        // volume), a multisampled image is made with no twin (`build`), and a sparse one is not copied to a dense one here.
        let (Some(twin), true) = (srgb_twin(old.format), old.aspect == vk::ImageAspectFlags::COLOR && old.made != Made::Depth && old.stencil.is_none() && !old.volume && old.samples == 1 && old.sparse.is_none()) else { return Ok(()) };
        let usage = Self::usage_of(old.format, false);
        let (old_image, aspect, levels, layers, format, width, height, cube_ok, depth, frame) = (old.image, old.aspect, old.levels, old.layers, old.format, old.width, old.height, old.cube_ok, old.depth, self.contents.frame_no);
        // An image this command renders into stays as it is (the copy is outside a rendering instance, as `grow`'s).
        let bound = old.bound_writer == Some((frame, self.contents.ledger.cmd));
        if self.srgb_pair_for(format, usage, cube_ok, false, (width, height, layers, levels)) != Some(twin) {
            return Ok(());
        }
        if bound {
            return Err(name::SURFACE_ALIAS);
        }
        let c = ctx();
        // The same create info `create_spec` makes of a one-sample 2D colour image of this shape (`createinfo::decide`), with the twin.
        let spec = createinfo::CreateSpec {
            flags: if cube_ok { vk::ImageCreateFlags::CUBE_COMPATIBLE } else { vk::ImageCreateFlags::empty() },
            image_type: vk::ImageType::TYPE_2D,
            format,
            extent: vk::Extent3D { width, height, depth },
            mip_levels: levels,
            array_layers: layers,
            samples: vk::SampleCountFlags::TYPE_1,
            tiling: vk::ImageTiling::OPTIMAL,
            usage,
            initial_layout: vk::ImageLayout::UNDEFINED,
            cube_ok,
        };
        let sharing = self.sharing_for_new_image();
        let (image, memory) = self.make_image(&spec, Some(twin), &sharing)?;
        let old = &self.active.surfaces[&base];
        let mut new = twin_of(old, image, memory, twin, frame);
        // The views the image had, made again on the new image (the representative surface of the base points at one of them).
        let mut moved: Vec<(vk::ImageView, vk::ImageView)> = Vec::new();
        for (key, v) in &old.views {
            match Self::view_recorded(&mut new, base, *key, &mut self.contents.ledger.diagnostics) {
                Ok(nv) => moved.push((*v, nv)),
                Err(e) => {
                    for nv in new.views.values() {
                        unsafe { c.device.destroy_image_view(*nv, None) };
                        crate::gpu::native_frame::images::bindless::forget_view(*nv);
                    }
                    unsafe { c.device.destroy_image(image, None) };
                    self.active.placer.release_on(c, image);
                    return Err(e);
                }
            }
        }
        new.last = old.last.map(|s| Surface { image, view: moved.iter().find(|m| m.0 == s.view).map_or(s.view, |m| m.1), ..s });
        let bytes = old.range.map_or(0, |(_, l)| l);
        // The copy: every level and layer, the same format. The old image is read, the new one written; the recorder orders both before the
        // command that samples the new image.
        io.rec.image_use(old_image, aspect, Use::TransferSrc);
        io.rec.image_use(image, aspect, Use::TransferDst);
        let regions: Vec<vk::ImageCopy> = (0..levels)
            .map(|level| {
                let sub = vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: level, base_array_layer: 0, layer_count: layers };
                vk::ImageCopy { src_subresource: sub, src_offset: vk::Offset3D::default(), dst_subresource: sub, dst_offset: vk::Offset3D::default(), extent: vk::Extent3D { width: (width >> level).max(1), height: (height >> level).max(1), depth: 1 } }
            })
            .collect();
        let cmd = io.rec.cmd();
        unsafe { c.device.cmd_copy_image(cmd, old_image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regions) };
        self.srgb_views.srgb_family.insert(base);
        // The new image takes the base's place; the old one is retired (a use of it from now on is refused by name when live).
        self.contents.ledger.diagnostics.record(|out| out.copy_initial_contents(old_image, image, &new.deferred));
        if let Some(gone) = self.surf_insert(base, new) {
            self.bury(gone);
        }
        self.srgb_views.srgb_remade += 1;
        self.fill_line(format!("srgb pair {base:#x}: {format:?} made again viewable as {twin:?}, {} MiB copied on the GPU", bytes >> 20));
        Ok(())
    }
}

/// An entry for the image `image` (made viewable as `twin`) with everything the held entry `e` knows about the guest image: the same shape,
/// holes, proofs and ledger standing (the ledger is keyed by base and stays); no views yet, no representative surface.
fn twin_of(e: &Entry, image: vk::Image, memory: vk::DeviceMemory, twin: vk::Format, frame: u64) -> Entry {
    let mut t = Entry {
        cube_ok: e.cube_ok,
        device_value: e.device_value.clone(),
        sparse: None,
        srgb_pair: Some(twin),
        dense: e.dense.clone(),
        image,
        memory,
        format: e.format,
        width: e.width,
        height: e.height,
        levels: e.levels,
        layers: e.layers,
        sw_mode: e.sw_mode,
        depth: e.depth,
        volume: e.volume,
        aspect: e.aspect,
        made: e.made,
        views: HashMap::new(),
        last: None,
        bound_writer: e.bound_writer,
        pending: e.pending.clone(),
        deferred: e.deferred.clone(),
        filled: e.filled,
        metadata: e.metadata,
        dcc: false,
        touched: frame,
        native_made: e.native_made,
        created_holes: e.created_holes,
        alias_holes: e.alias_holes.clone(),
        prior_shape_wrote: e.prior_shape_wrote,
        stale: e.stale,
        incomplete: e.incomplete,
        saved_gpu: e.saved_gpu,
        range: e.range,
        slice: e.slice,
        slice_extent: e.slice_extent,
        stencil: e.stencil,
        layout: e.layout.clone(),
        stencil_hole: e.stencil_hole,
        stencil_fill: e.stencil_fill,
        stencil_absorbed: e.stencil_absorbed,
        stencil_tiled: e.stencil_tiled,
        stencil_sw_mode: e.stencil_sw_mode,
        depth_layout: e.depth_layout,
        depth_contents: e.depth_contents.clone(),
        samples: e.samples,
        msaa_storage: e.msaa_storage,
        locations: e.locations,
    };
    // The compression flag is kept through the one method that does it (`dccflag.rs`), as for a grown surface.
    t.keep_compression_of(e);
    t
}
