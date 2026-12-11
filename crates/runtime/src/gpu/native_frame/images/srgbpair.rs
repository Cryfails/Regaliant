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
//!   the shape) are not made again: the use keeps its named refusal (`held_view_format`).
//!
//! Cost: nothing per frame for an image no force-degamma sampler reads (the one set lookup at creation); for each image one that reads, one
//! image creation, one copy of its levels and one view for each view it had, once. A bind of an image already viewable as the twin pays
//! only the existing view-format decision.

use crate::gpu::native_frame::{hostlife::vk_lost, images::*};
use crate::gpu::native_frame::issue::allwhy::what_if::{Outcome, wifrange::{RangeRule, Watch}};

type PairLimits = (u32, u32, u32);
type PairShape = (u32, u32, u32, u32);

type PairKey = (vk::Format, vk::ImageUsageFlags, bool);
type PairOffer = Result<Option<PairLimits>, vk::Result>;
type PairOffers = HashMap<PairKey, PairOffer>;

/// Replay borrows the same offer cache as the image it is inspecting.
pub struct HeldSrgbOffers<'a>(&'a PairOffers);

pub type HeldSrgbVisitor<'a> = dyn for<'cache> FnMut(HeldSrgbImage, HeldSrgbOffers<'cache>) + 'a;

fn cached_offer(cache: &mut PairOffers, key: PairKey, query: impl FnOnce() -> Result<PairLimits, vk::Result>) -> PairOffer {
    // Keep the original native cache's stable refusal on any error, while
    // retaining which result Vulkan actually supplied for replay.
    *cache.entry(key).or_insert_with(|| match query() {
        Ok(limits) => Ok(Some(limits)),
        Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED) => Ok(None),
        Err(why) => Err(why),
    })
}

#[test]
fn srgb_offer_cache_preserves_the_driver_verdict() {
    let mut cache = PairOffers::new();
    let format = vk::Format::R8G8B8A8_UNORM;
    let usage = vk::ImageUsageFlags::SAMPLED;
    for (cube, usage, returned, expected) in [
        (false, usage, Ok((16, 6, 3)), Ok(Some((16, 6, 3)))),
        (true, usage, Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED), Ok(None)),
        (false, usage | vk::ImageUsageFlags::STORAGE, Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
            Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)),
    ] {
        let key = (format, usage, cube);
        assert_eq!(cached_offer(&mut cache, key, || returned), expected);
        assert_eq!(cached_offer(&mut cache, key, || panic!("offer already queried")), expected);
    }
}

fn pair_candidate(format: vk::Format, volume: bool, lists: bool) -> Option<vk::Format> {
    srgb_pair_of(format, lists, !volume)
}

fn pair_fits((width, height, layers, levels): PairShape, (extent, max_layers, mips): PairLimits) -> bool {
    width <= extent && height <= extent && layers <= max_layers && levels <= mips
}

fn pair_limits(c: &crate::gpu::vk::Ctx, format: vk::Format, twin: vk::Format,
    usage: vk::ImageUsageFlags, cube_ok: bool,
) -> Result<PairLimits, vk::Result> {
    // Vulkan VkImageCreateInfo-pNext-06722:
    // each listed format must be compatible with the image format (or its
    // block-compatible class when permitted). The query tests the exact
    // mutable image, usage, and list offered by this physical device.
    let formats = [format, twin];
    let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&formats);
    let info = vk::PhysicalDeviceImageFormatInfo2::default()
        .format(format)
        .ty(vk::ImageType::TYPE_2D)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .flags(vk::ImageCreateFlags::MUTABLE_FORMAT
            | if cube_ok { vk::ImageCreateFlags::CUBE_COMPATIBLE } else { vk::ImageCreateFlags::empty() })
        .push_next(&mut list);
    let mut out = vk::ImageFormatProperties2::default();
    unsafe { c.instance.get_physical_device_image_format_properties2(c.pdev, &info, &mut out).map_err(vk_lost("vkGetPhysicalDeviceImageFormatProperties2")) }?;
    let p = out.image_format_properties;
    Ok((p.max_extent.width.min(p.max_extent.height), p.max_array_layers, p.max_mip_levels))
}

/// The state that matters to a force-degamma view of the current image.
#[derive(Clone, Copy)]
pub struct HeldSrgbImage {
    pub(crate) format: vk::Format,
    pub(crate) pair: Option<vk::Format>,
    pub(crate) sparse: bool,
    pub(crate) volume: bool,
    pub(crate) samples: u32,
    pub(crate) color: bool,
    pub(crate) cube_ok: bool,
    pub(crate) bound_writer: bool,
    pub(crate) shape: PairShape,
}

impl HeldSrgbImage {
    fn of(entry: &Entry, bound_writer: bool) -> Self {
        Self {
            format: entry.format, pair: entry.srgb_pair, sparse: entry.sparse.is_some(),
            volume: entry.volume, samples: entry.samples, cube_ok: entry.cube_ok,
            color: entry.aspect == vk::ImageAspectFlags::COLOR && entry.made != Made::Depth && entry.stencil.is_none(),
            bound_writer, shape: (entry.width, entry.height, entry.layers, entry.levels),
        }
    }

    fn view_formats(self) -> (vk::Format, Option<vk::Format>) {
        (self.format, self.pair)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(in crate::gpu::native_frame) enum PairBranch {
    NoHeldImage,
    NoSrgbFormat,
    OwnFormat,
    DeclaredView,
    MismatchedView,
    Sparse,
    ImageShape,
    NoDeviceOffer,
    NoFormatList,
    UnsupportedFormat,
    ShapeOverLimit,
    BoundWriter,
    QueryFailed,
    Remake,
}

type PairRefusal = (PairBranch, &'static str);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) enum HeldView {
    Existing(vk::Format),
    Remake { format: vk::Format, usage: vk::ImageUsageFlags },
}

/// Decide the view on the current incarnation. A successful remake plan
/// still needs Vulkan to create the image and carry over its contents.
#[inline(always)]
pub(in crate::gpu::native_frame) fn held_view_format(
    requested: vk::Format,
    held: Option<(vk::Format, Option<vk::Format>)>,
    plan_remake: impl FnOnce(vk::Format) -> Result<vk::ImageUsageFlags, PairRefusal>,
    watch: impl Watch,
) -> Result<HeldView, &'static str> {
    use PairBranch as B;

    let watch = watch.predicate("images::srgbpair::held_view_format");
    let decide = |branch, result: Result<HeldView, &'static str>| {
        if watch.enabled() {
            let outcome = match (branch, result) {
                (B::NoHeldImage | B::NoDeviceOffer, Err(why)) => Outcome::Unresolved(why),
                (B::QueryFailed, Err(_)) => Outcome::Unresolved("srgb_pair_format_properties_query_failed"),
                _ => Outcome::Exact(result.is_ok()),
            };
            watch.record(RangeRule::ImageSrgbPair, branch as u8, outcome, None, result.err());
        }
        result
    };

    let Some((image, pair)) = held else {
        return decide(B::NoHeldImage, Err("srgb_pair_image_incarnation_unavailable"));
    };
    // RDNA2 ISA Table 46: "force format to srgb if data_format allows".
    let view = if is_srgb_format(requested) {
        requested
    } else if let Some(twin) = srgb_twin(requested) {
        twin
    } else {
        return decide(B::NoSrgbFormat, Err(name::TEXTURE_DEGAMMA_NO_PAIR));
    };

    if image == view {
        return decide(B::OwnFormat, Ok(HeldView::Existing(view)));
    }
    // VkImageViewCreateInfo-image-01761: "format must be compatible with
    // the format used to create image". VUID-pNext-01585 requires the view
    // format to be in the format list, when one was supplied.
    // An image of the requested linear format and its twin already have the
    // same compatibility class. Other incarnations need the format check.
    if pair == Some(view) {
        return if image == requested || sampled_view_declared(image, pair, view) {
            decide(B::DeclaredView, Ok(HeldView::Existing(view)))
        } else {
            decide(B::MismatchedView, Err(name::IMAGE_FORMAT_USAGE))
        };
    }
    if view == requested {
        return decide(B::MismatchedView, Err(name::IMAGE_FORMAT_USAGE));
    }
    if image != requested {
        return decide(B::MismatchedView, Err(name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT));
    }
    match plan_remake(view) {
        Ok(usage) => decide(B::Remake, Ok(HeldView::Remake { format: view, usage })),
        Err((branch, why)) => decide(branch, Err(why)),
    }
}

#[inline]
pub(super) fn sampled_view_declared(image: vk::Format, pair: Option<vk::Format>, view: vk::Format) -> bool {
    image == view || (format_table::view_compatible(image, view) && pair == Some(view))
}

/// The only remake route is a dense single-sample 2D color image whose
/// exact mutable Vulkan image description fits the physical device's offer.
pub(in crate::gpu::native_frame) fn plan_held_remake(
    held: HeldSrgbImage, lists: impl FnOnce() -> Option<bool>,
    query: impl FnOnce(vk::Format, bool) -> (PairOffer, vk::ImageUsageFlags),
) -> Result<vk::ImageUsageFlags, PairRefusal> {
    use PairBranch as B;
    if held.sparse {
        return Err((B::Sparse, name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT));
    }
    if held.volume || held.samples != 1 || !held.color {
        return Err((B::ImageShape, name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT));
    }
    match lists() {
        None => return Err((B::NoDeviceOffer, "physical_device_image_format_list_offer_unavailable")),
        Some(false) => return Err((B::NoFormatList, name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT)),
        Some(true) => {}
    }
    let (offer, usage) = query(held.format, held.cube_ok);
    let Some(limits) = offer.map_err(|_| (B::QueryFailed, name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT))?
    else {
        return Err((B::UnsupportedFormat, name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT));
    };
    if !pair_fits(held.shape, limits) {
        return Err((B::ShapeOverLimit, name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT));
    }
    if held.bound_writer {
        return Err((B::BoundWriter, name::SURFACE_ALIAS));
    }
    Ok(usage)
}

pub(super) fn observe_pair(spec: &TextureSpec, store: Option<&dyn ImageStore>, watch: impl Watch) {
    use std::sync::{Mutex, OnceLock};

    let found = store.is_some_and(|store| store.held_srgb_image(spec.t.base, &mut |held, native_offers| {
        let _ = held_view_format(spec.format, Some(held.view_formats()), |twin| {
            let context = crate::gpu::vk::try_ctx();
            plan_held_remake(held, || context.map(|_| crate::gpu::vk::image_format_list()), |format, cube| {
                let usage = NativeImages::<NoDiag>::usage_of(format, false);
                let key = (format, usage, cube);
                let offer = native_offers.0.get(&key).copied().unwrap_or_else(|| {
                    static OFFERS: OnceLock<Mutex<PairOffers>> = OnceLock::new();
                    let mut offers = OFFERS.get_or_init(Default::default).lock().unwrap();
                    cached_offer(&mut offers, key, || {
                        pair_limits(context.expect("format list offer needs a device"), format, twin, usage, cube)
                    })
                });
                (offer, usage)
            })
        }, watch);
    }));
    if !found {
        let _ = held_view_format(spec.format, None, |_| unreachable!(), watch);
        observe_unheld_view_domain(spec.format, watch);
    }
}

fn observe_unheld_view_domain(requested: vk::Format, watch: impl Watch) {
    // A request without an sRGB format refuses for every incarnation.
    // Otherwise an own-format image or a compatible declared view passes.
    // A matching linear image that lacks the view needs a remake: eligibility
    // contributes a pass if its shape, offer and writer allow it, or a refusal
    // if any known check denies it. An incompatible image refuses. The
    // declared and incompatible representatives cover those two outcomes;
    // an unobserved offer/incarnation has no exact outcome to add.
    let declared = (requested, srgb_twin(requested));
    let incompatible = (vk::Format::R32_UINT, None);
    let eligible = |held| held_view_format(requested, Some(held), |_| unreachable!(), ()).is_ok();
    let pass_bits = u64::from(eligible(incompatible)) | (u64::from(eligible(declared)) << 1);
    let (encodings, pass_bits) = if pass_bits == 0 { (1, 0) } else { (2, pass_bits) };
    watch.under_proof("an_image_incarnation_is_materialized", || {
        watch.record(RangeRule::ImageSrgbPair, u8::MAX, Outcome::Finite { encodings, pass_bits },
            None, Some("srgb_pair_eligibility_if_image_materialized"));
    });
}

#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct ViewFamily {
    /// What the device gives an image made viewable as its format's sRGB twin, by (format, usage, cube compatible): the extent, layer and
    /// level limits, or None when no such image can be made (`srgb_pair_for`). One driver call the first time a combination is asked.
    pub(in crate::gpu::native_frame::images) srgb_limits: PairOffers,
    /// The guest images (by base) a force-degamma sampler has read: every image the store makes of such a base is made viewable as the sRGB
    /// twin of its format (`srgbpair.rs`), so a re-creation (a grown image, a new shape of the memory, an evicted image made again) keeps it.
    /// Every other image is made plain. Cleared for a base the guest gave back (`retire_gone`).
    pub(in crate::gpu::native_frame::images) srgb_family: BTreeSet<u64>,
    /// Images made again viewable as their sRGB twin (`srgb_remake`), for the tests: each is once per image.
    pub(in crate::gpu::native_frame::images) srgb_remade: u64,
}

impl<D: ImageDiagnostics> NativeImages<D> {
    pub(in crate::gpu::native_frame::images) fn held_srgb_image_at(&self, base: u64) -> Option<(HeldSrgbImage, HeldSrgbOffers<'_>)> {
        let entry = self.active.surfaces.get(&self.canon(base))?;
        let writer = Some((self.contents.frame_no, self.contents.ledger.cmd));
        Some((HeldSrgbImage::of(entry, entry.bound_writer == writer), HeldSrgbOffers(&self.srgb_views.srgb_limits)))
    }

    /// Decide a mutable-format pair from the exact Vulkan offer. Properties
    /// are queried once per format, usage and cube-compatible flag.
    pub(in crate::gpu::native_frame::images) fn srgb_pair_for(&mut self, format: vk::Format, usage: vk::ImageUsageFlags,
        cube_ok: bool, volume: bool, shape: PairShape,
    ) -> Option<vk::Format> {
        let twin = pair_candidate(format, volume, crate::gpu::vk::image_format_list())?;
        self.cached_pair_offer(format, twin, usage, cube_ok).ok().flatten()
            .filter(|&limits| pair_fits(shape, limits)).map(|_| twin)
    }

    fn cached_pair_offer(&mut self, format: vk::Format, twin: vk::Format,
        usage: vk::ImageUsageFlags, cube_ok: bool,
    ) -> PairOffer {
        cached_offer(&mut self.srgb_views.srgb_limits, (format, usage, cube_ok), || {
            pair_limits(ctx(), format, twin, usage, cube_ok)
        })
    }

    #[inline]
    pub(super) fn degamma_held_view(&mut self, io: &mut Io<'_>, base: u64, requested: vk::Format) -> Result<vk::Format, &'static str> {
        let held = self.active.surfaces.get(&base).map(|e| (e.format, e.srgb_pair));
        let view = held_view_format(requested, held, |twin| {
            let entry = &self.active.surfaces[&base];
            let writer = Some((self.contents.frame_no, self.contents.ledger.cmd));
            let held = HeldSrgbImage::of(entry, entry.bound_writer == writer);
            plan_held_remake(held, || Some(crate::gpu::vk::image_format_list()), |format, cube| {
                let usage = Self::usage_of(format, false);
                (self.cached_pair_offer(format, twin, usage, cube), usage)
            })
        }, ())?;
        match view {
            HeldView::Existing(format) => Ok(format),
            HeldView::Remake { format, usage } => {
                self.srgb_remake(io, base, format, usage)?;
                Ok(format)
            }
        }
    }

    /// Execute the already eligible remake and retain the same format, shape and contents.
    fn srgb_remake(&mut self, io: &mut Io<'_>, base: u64, twin: vk::Format, usage: vk::ImageUsageFlags) -> Result<(), &'static str> {
        let old = &self.active.surfaces[&base];
        let (old_image, aspect, levels, layers, format, width, height, cube_ok, depth, frame) = (old.image, old.aspect, old.levels, old.layers, old.format, old.width, old.height, old.cube_ok, old.depth, self.contents.frame_no);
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
