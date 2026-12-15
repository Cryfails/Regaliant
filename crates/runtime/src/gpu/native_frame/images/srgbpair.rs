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
use rdna::seal::{Evaluation, EvaluationPolicy};

type PairLimits = (u32, u32, u32);
type PairShape = (u32, u32, u32, u32);

type PairKey = (vk::Format, vk::Format, vk::ImageUsageFlags, vk::ImageCreateFlags);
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
    let twin = vk::Format::R8G8B8A8_SRGB;
    let plain = pair_flags(false);
    let sparse = sparse::make::sparse_flags(plain);
    for (flags, usage, returned, expected) in [
        (plain, usage, Ok((16, 6, 3)), Ok(Some((16, 6, 3)))),
        (sparse, usage, Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED), Ok(None)),
        (plain, usage | vk::ImageUsageFlags::STORAGE, Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
            Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)),
    ] {
        let key = (format, twin, usage, flags);
        assert_eq!(cached_offer(&mut cache, key, || returned), expected);
        assert_eq!(cached_offer(&mut cache, key, || panic!("offer already queried")), expected);
    }
}

fn pair_candidate(format: vk::Format, volume: bool, lists: bool) -> Option<vk::Format> {
    srgb_pair_of(format, lists, !volume)
}

/// The view a sampler asks of an image: the sRGB twin (a force-degamma S#) or the UNORM couple of an sRGB format (a skip-degamma S#: the stored bytes
/// without the sRGB curve, RDNA2 ISA Table 46 "disabled degamma (sRGBLinear) conversion").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) enum Want {
    Srgb,
    Unorm,
}

/// The format a mutable-format image of `format` is declared viewable as: the sRGB twin of a UNORM format (`Want::Srgb`) or the UNORM couple of an sRGB
/// format (`Want::Unorm`). One function for the creation of the image (`create.rs`) and the decision of the view.
pub(in crate::gpu::native_frame) fn couple_of(format: vk::Format, want: Want) -> Option<vk::Format> {
    match want {
        Want::Srgb => srgb_twin(format),
        Want::Unorm => unorm_couple_of(format),
    }
}

/// The UNORM format of the same texel layout as an sRGB format (the reverse of `srgb_twin`); None for a format that is not sRGB or has no couple.
pub(in crate::gpu::native_frame) fn unorm_couple_of(format: vk::Format) -> Option<vk::Format> {
    if is_srgb_format(format) { linear_format_of(format) } else { None }
}

/// `pair_candidate` for an image read through UNORM views of its sRGB format (`NativeImages::unorm_family`).
fn unorm_pair_candidate(format: vk::Format, volume: bool, lists: bool) -> Option<vk::Format> {
    unorm_couple_of(format).filter(|_| lists && !volume)
}

/// Keep each 8-bit channel in place between unsigned storage and normalized sampling.
/// Class compatibility alone would also admit a different channel layout.
/// Only declare this pair for the flat, single-subresource path whose read
/// admission can prove the entire current writer. No integer conversion pass.
pub(in crate::gpu::native_frame::images) fn byte_sample_format(format: vk::Format, volume: bool, layers: u32, levels: u32) -> Option<vk::Format> {
    if volume || (layers, levels) != (1, 1) {
        return None;
    }
    let sampled = match format {
        vk::Format::R8_UINT => vk::Format::R8_UNORM,
        vk::Format::R8G8_UINT => vk::Format::R8G8_UNORM,
        _ => return None,
    };
    format_table::view_compatible(format, sampled).then_some(sampled)
}

#[test]
fn byte_sample_pair_requires_a_compatible_single_surface() {
    use vk::Format as F;
    assert_eq!(byte_sample_format(F::R8_UINT, false, 1, 1), Some(F::R8_UNORM));
    assert_eq!(byte_sample_format(F::R8_UINT, true, 1, 1), None);
    assert_eq!(byte_sample_format(F::R8_UINT, false, 2, 1), None);
    assert_eq!(byte_sample_format(F::R8_UINT, false, 1, 2), None);
    assert_eq!(byte_sample_format(F::R8_UNORM, false, 1, 1), None);
    assert_eq!(byte_sample_format(F::R8_SINT, false, 1, 1), None);
    assert_eq!(byte_sample_format(F::R16_UINT, false, 1, 1), None);
    assert_eq!(byte_sample_format(F::R8G8_UINT, false, 1, 1), Some(F::R8G8_UNORM));
    assert_eq!(byte_sample_format(F::R8G8_UINT, true, 1, 1), None);
    assert_eq!(byte_sample_format(F::R8G8_UINT, false, 2, 1), None);
    assert_eq!(byte_sample_format(F::R8G8_UINT, false, 1, 2), None);
    assert_eq!(byte_sample_format(F::R8G8_SINT, false, 1, 1), None);
    assert_eq!(byte_sample_format(F::R8G8_UNORM, false, 1, 1), None);
    assert_eq!(srgb_twin(F::R8G8_UINT), None);
    assert_eq!(srgb_twin(F::R8_UINT), None);
}

fn pair_fits((width, height, layers, levels): PairShape, (extent, max_layers, mips): PairLimits) -> bool {
    width <= extent && height <= extent && layers <= max_layers && levels <= mips
}

fn pair_flags(cube_ok: bool) -> vk::ImageCreateFlags {
    vk::ImageCreateFlags::MUTABLE_FORMAT
        | if cube_ok { vk::ImageCreateFlags::CUBE_COMPATIBLE } else { vk::ImageCreateFlags::empty() }
}

fn pair_limits(c: &crate::gpu::vk::Ctx, key: PairKey) -> Result<PairLimits, vk::Result> {
    let (format, twin, usage, flags) = key;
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
        .flags(flags)
        .push_next(&mut list);
    let mut out = vk::ImageFormatProperties2::default();
    unsafe { c.instance.get_physical_device_image_format_properties2(c.pdev, &info, &mut out).map_err(vk_lost("vkGetPhysicalDeviceImageFormatProperties2")) }?;
    if flags.contains(vk::ImageCreateFlags::SPARSE_RESIDENCY) {
        let properties = unsafe { c.instance.get_physical_device_format_properties(c.pdev, twin) };
        if !properties.optimal_tiling_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
            return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
        }
    }
    let p = out.image_format_properties;
    if !p.sample_counts.contains(vk::SampleCountFlags::TYPE_1) {
        return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    }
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
    held_view_decision(Want::Srgb, requested, held, |view, _| plan_remake(view), watch, &mut Evaluation::off())
}

/// `held_view_format` for the view `want` (`Want::Srgb` is `held_view_format`).
pub(in crate::gpu::native_frame) fn held_view_format_for(
    want: Want,
    requested: vk::Format,
    held: Option<(vk::Format, Option<vk::Format>)>,
    plan_remake: impl FnOnce(vk::Format) -> Result<vk::ImageUsageFlags, PairRefusal>,
    watch: impl Watch,
) -> Result<HeldView, &'static str> {
    held_view_decision(want, requested, held, |view, _| plan_remake(view), watch, &mut Evaluation::off())
}

type HeldViewResult = Result<HeldView, &'static str>;

/// The decision of the held view of `want` (`Want::Srgb`: the sRGB twin of a force-degamma use). With `Want::Unorm` the view is the UNORM couple of an sRGB format (`unorm_couple_of`), and a format that
/// is not sRGB is its own view (the S# bit has nothing to disable); every later step (own format, declared in the image's format list, a remake that
/// declares the couple) is the one of the sRGB twin, the formats swapped. Vulkan VUID-VkImageViewCreateInfo-pNext-01585: the view format must be in the
/// image's format list; VkImageCreateInfo-pNext-06722: each listed format compatible with the image's.
#[inline(always)]
pub(in crate::gpu::native_frame) fn held_view_decision<P: EvaluationPolicy>(
    want: Want,
    requested: vk::Format,
    held: Option<(vk::Format, Option<vk::Format>)>,
    plan_remake: impl FnOnce(vk::Format, &mut Evaluation<'_, P>) -> Result<vk::ImageUsageFlags, PairRefusal>,
    watch: impl Watch,
    evaluation: &mut Evaluation<'_, P>,
) -> HeldViewResult {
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
    let view = match want {
        Want::Unorm if !is_srgb_format(requested) => Some(requested),
        Want::Unorm => unorm_couple_of(requested),
        Want::Srgb if is_srgb_format(requested) => Some(requested),
        Want::Srgb => srgb_twin(requested),
    };
    let Some(view) = view else {
        let why = if want == Want::Unorm { name::TEXTURE_SKIP_DEGAMMA_NO_PAIR } else { name::TEXTURE_DEGAMMA_NO_PAIR };
        let result = decide(B::NoSrgbFormat, Err(why));
        return rdna::decide!(P, evaluation, "descriptor.srgb_pair.no_twin", result);
    };

    if image == view {
        let result = decide(B::OwnFormat, Ok(HeldView::Existing(view)));
        return rdna::decide!(P, evaluation, "descriptor.srgb_pair.own_format", result);
    }
    // VkImageViewCreateInfo-image-01761: "format must be compatible with
    // the format used to create image". VUID-pNext-01585 requires the view
    // format to be in the format list, when one was supplied.
    // An image of the requested linear format and its twin already have the
    // same compatibility class. Other incarnations need the format check.
    if pair == Some(view) {
        return if image == requested || sampled_view_declared(image, pair, view) {
            let result = decide(B::DeclaredView, Ok(HeldView::Existing(view)));
            rdna::decide!(P, evaluation, "descriptor.srgb_pair.declared_view", result)
        } else {
            decide(B::MismatchedView, Err(name::IMAGE_FORMAT_USAGE))
        };
    }
    if view == requested {
        let result = decide(B::MismatchedView, Err(name::IMAGE_FORMAT_USAGE));
        return rdna::decide!(P, evaluation, "descriptor.srgb_pair.undeclared_view", result);
    }
    if image != requested {
        let result = decide(B::MismatchedView, Err(name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT));
        return rdna::decide!(P, evaluation, "descriptor.srgb_pair.unrelated_image", result);
    }
    match plan_remake(view, evaluation) {
        Ok(usage) => decide(B::Remake, Ok(HeldView::Remake { format: view, usage })),
        Err((branch, why)) => decide(branch, Err(why)),
    }
}

#[inline(always)]
pub(in crate::gpu::native_frame) fn adopt_held_view<P: EvaluationPolicy>(
    result: HeldViewResult, evaluation: &mut Evaluation<'_, P>,
) -> HeldViewResult {
    rdna::consume_decision!(P, evaluation, "descriptor.srgb_pair.use", result)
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
    plan_held_remake_evaluated(held, lists, query, &mut Evaluation::off())
}

#[inline(always)]
pub(in crate::gpu::native_frame) fn plan_held_remake_evaluated<P: EvaluationPolicy>(
    held: HeldSrgbImage, lists: impl FnOnce() -> Option<bool>,
    query: impl FnOnce(vk::Format, bool) -> (PairOffer, vk::ImageUsageFlags),
    evaluation: &mut Evaluation<'_, P>,
) -> Result<vk::ImageUsageFlags, PairRefusal> {
    use PairBranch as B;
    if held.sparse {
        return rdna::decide!(P, evaluation, "descriptor.srgb_pair.sparse", Err((B::Sparse, name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT)));
    }
    if held.volume || held.samples != 1 || !held.color {
        return rdna::decide!(P, evaluation, "descriptor.srgb_pair.shape", Err((B::ImageShape, name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT)));
    }
    match lists() {
        None => return Err((B::NoDeviceOffer, "physical_device_image_format_list_offer_unavailable")),
        Some(false) => return rdna::decide!(P, evaluation, "descriptor.srgb_pair.no_format_list", Err((B::NoFormatList, name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT))),
        Some(true) => {}
    }
    let (offer, usage) = query(held.format, held.cube_ok);
    let limits = match offer {
        Ok(Some(limits)) => limits,
        Ok(None) => return rdna::decide!(P, evaluation, "descriptor.srgb_pair.unsupported_format", Err((B::UnsupportedFormat, name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT))),
        Err(_) => return rdna::decide!(P, evaluation, "descriptor.srgb_pair.query_failed", Err((B::QueryFailed, name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT))),
    };
    if !pair_fits(held.shape, limits) {
        return rdna::decide!(P, evaluation, "descriptor.srgb_pair.over_limits", Err((B::ShapeOverLimit, name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT)));
    }
    if held.bound_writer {
        return rdna::decide!(P, evaluation, "descriptor.srgb_pair.bound_writer", Err((B::BoundWriter, name::SURFACE_ALIAS)));
    }
    rdna::decide!(P, evaluation, "descriptor.srgb_pair.remake", Ok(usage))
}

pub(super) fn observe_pair(spec: &TextureSpec, store: Option<&dyn ImageStore>, watch: impl Watch) {
    use std::sync::{Mutex, OnceLock};

    let found = store.is_some_and(|store| store.held_srgb_image(spec.t.base, &mut |held, native_offers| {
        let _ = held_view_format(spec.format, Some(held.view_formats()), |twin| {
            let context = crate::gpu::vk::try_ctx();
            plan_held_remake(held, || context.map(|_| crate::gpu::vk::image_format_list()), |format, cube| {
                let usage = NativeImages::<NoDiag>::usage_of(format, false);
                let key = (format, twin, usage, pair_flags(cube));
                let offer = native_offers.0.get(&key).copied().unwrap_or_else(|| {
                    static OFFERS: OnceLock<Mutex<PairOffers>> = OnceLock::new();
                    let mut offers = OFFERS.get_or_init(Default::default).lock().unwrap();
                    cached_offer(&mut offers, key, || {
                        pair_limits(context.expect("format list offer needs a device"), key)
                    })
                });
                (offer, usage)
            })
        }, watch);
    }));
    if !found {
        let lists = crate::gpu::vk::try_ctx().map(|_| crate::gpu::vk::image_format_list());
        observe_unheld_view_domain(spec.format, lists, watch);
    }
}

pub(in crate::gpu::native_frame) fn observe_unheld_view_domain(
    requested: vk::Format, lists: Option<bool>, watch: impl Watch,
) {
    let _ = held_view_format(requested, None, |_| unreachable!(), watch);
    let existing = |proof, held| watch.under_proof(proof, || {
        let _ = held_view_format(requested, Some(held), |_| unreachable!(), watch);
    });

    // `Entry::srgb_pair` comes from `srgb_pair_for` or `srgb_remake` and
    // always points from a linear format to its own sRGB twin. Vulkan
    // VkImageViewCreateInfo-pNext-01585: "format must be one of the formats
    // in VkImageFormatListCreateInfo::pViewFormats". Thus a held image can
    // have the target format itself, declare it from that linear format, or
    // lack the view. Only a plain image matching a linear request can reach
    // the remake checks. Without an sRGB target all held formats refuse alike.
    let linear_request = srgb_twin(requested);
    let Some(view) = linear_request.or_else(|| is_srgb_format(requested).then_some(requested)) else {
        existing("an_image_incarnation_is_materialized", (requested, None));
        return;
    };
    let linear = if linear_request.is_some() { Some(requested) } else { linear_format_of(view) };
    existing("held_image_has_the_requested_srgb_format", (view, None));
    if let Some(linear) = linear.filter(|_| lists == Some(true)) {
        existing("held_dense_image_was_created_with_the_srgb_twin",
            (linear, pair_candidate(linear, false, true)));
    }
    if linear_request.is_none() {
        // With an sRGB request all images lacking the view refuse alike.
        existing("held_image_lacks_the_requested_srgb_view", (linear.unwrap_or(vk::Format::D32_SFLOAT), None));
        return;
    }
    existing("held_image_has_an_unrelated_format", (vk::Format::D32_SFLOAT, None));

    // The remaining class is a matching plain linear image. The proof names
    // each first failing remake condition, or the conjunction needed to pass.
    // Size and query values represent the stated conditions. Without the
    // incarnation, its shape, writer and format-property result are unknown.
    let plain = HeldSrgbImage {
        format: requested, pair: None, sparse: false, volume: false, samples: 1,
        color: true, cube_ok: false, bound_writer: false, shape: (16, 16, 1, 1),
    };
    let usage = createinfo::usage_by_features(vk::FormatFeatureFlags::SAMPLED_IMAGE, requested, false);
    let remake = |proof, held: HeldSrgbImage, offer| watch.under_proof(proof, || {
        let _ = held_view_format(requested, Some(held.view_formats()), |_| {
            plan_held_remake(held, || lists, |_, _| (offer, usage))
        }, watch);
    });
    remake("held_plain_linear_image_is_sparse", HeldSrgbImage { sparse: true, ..plain }, Ok(None));
    // `volume_format_allowed` and `MsaaLayout::for_game` refuse blocks,
    // and a matching linear format cannot be a depth or stencil target.
    if !is_compressed(requested) {
        remake("held_plain_linear_image_is_dense_but_has_an_ineligible_shape",
            HeldSrgbImage { volume: true, ..plain }, Ok(None));
    }
    if lists != Some(true) {
        remake("held_plain_linear_image_is_dense_and_has_an_eligible_shape", plain, Ok(None));
        return;
    }
    remake("held_eligible_plain_linear_image_has_an_unsupported_mutable_format", plain, Ok(None));
    remake("held_eligible_plain_linear_image_mutable_format_query_fails", plain, Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
    remake("held_eligible_plain_linear_image_exceeds_mutable_format_limits", plain, Ok(Some((15, 1, 1))));
    let fitting = Ok(Some((16, 1, 1)));
    remake("held_eligible_plain_linear_image_fits_limits_and_has_a_bound_writer",
        HeldSrgbImage { bound_writer: true, ..plain }, fitting);
    remake("held_eligible_plain_linear_image_fits_limits_and_has_no_bound_writer", plain, fitting);
}

pub(super) fn linear_format_of(srgb: vk::Format) -> Option<vk::Format> {
    use vk::Format as F;
    // The linear formats of the native twin map. Resolve the actual mapping
    // through `srgb_twin`, which also supplies the live decision.
    [F::R8_UNORM, F::R8G8_UNORM, F::R8G8B8A8_UNORM, F::B8G8R8A8_UNORM, F::A8B8G8R8_UNORM_PACK32,
        F::BC1_RGB_UNORM_BLOCK, F::BC1_RGBA_UNORM_BLOCK, F::BC2_UNORM_BLOCK, F::BC3_UNORM_BLOCK,
        F::BC7_UNORM_BLOCK].into_iter().find(|&format| srgb_twin(format) == Some(srgb))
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
    /// The guest images (by base) a skip-degamma sampler has read as sRGB: every image the store makes of such a base whose format is sRGB is made viewable as
    /// its UNORM couple (`unorm_pair_candidate`), so a re-creation keeps it. Cleared with `srgb_family`.
    pub(in crate::gpu::native_frame::images) unorm_family: BTreeSet<u64>,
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
        cube_ok: bool, volume: bool, shape: PairShape, unorm: bool,
    ) -> Option<vk::Format> {
        let lists = crate::gpu::vk::image_format_list();
        let twin = pair_candidate(format, volume, lists)
            .or_else(|| unorm.then(|| unorm_pair_candidate(format, volume, lists)).flatten())
            .or_else(|| lists.then(|| byte_sample_format(format, volume, shape.2, shape.3)).flatten())?;
        self.offered_pair((format, twin, usage, pair_flags(cube_ok)), shape)
    }

    pub(in crate::gpu::native_frame::images) fn sparse_byte_pair_for(&mut self, ask: &super::sparse::make::Ask) -> Option<vk::Format> {
        let twin = byte_sample_format(ask.format, ask.volume, ask.layers, ask.levels)?;
        if ask.samples != vk::SampleCountFlags::TYPE_1 || !crate::gpu::vk::image_format_list() {
            return None;
        }
        let flags = ask.flags | vk::ImageCreateFlags::MUTABLE_FORMAT;
        self.offered_pair((ask.format, twin, ask.usage, flags), (ask.width, ask.height, ask.layers, ask.levels))
    }

    fn offered_pair(&mut self, key: PairKey, shape: PairShape) -> Option<vk::Format> {
        cached_offer(&mut self.srgb_views.srgb_limits, key, || pair_limits(ctx(), key))
            .ok().flatten().filter(|&limits| pair_fits(shape, limits)).map(|_| key.1)
    }

    #[inline]
    pub(super) fn degamma_held_view(&mut self, io: &mut Io<'_>, base: u64, requested: vk::Format) -> Result<vk::Format, &'static str> {
        self.couple_held_view(io, base, requested, Want::Srgb)
    }

    /// The view of the image at `base` a skip-degamma sampler reads: the UNORM couple of the sRGB format (`Want::Unorm`).
    pub(super) fn unorm_held_view(&mut self, io: &mut Io<'_>, base: u64, requested: vk::Format) -> Result<vk::Format, &'static str> {
        self.couple_held_view(io, base, requested, Want::Unorm)
    }

    fn couple_held_view(&mut self, io: &mut Io<'_>, base: u64, requested: vk::Format, want: Want) -> Result<vk::Format, &'static str> {
        use rdna::seal::{Input, Occurrence, On, Provenance, Run};
        let entry = self.active.surfaces.get(&base);
        let offers = &mut self.srgb_views.srgb_limits;
        let writer = || (self.contents.frame_no, self.contents.ledger.cmd);
        let view = if let Some(recording) = self.contents.ledger.diagnostics.range_replay()
            && let Some(entry) = entry
        {
            use super::super::issue::allwhy::what_if::wifrange::replay_row;
            let mut evaluation = Evaluation::<On>::begin(&mut recording.batch, || Input {
                row: replay_row("images/srgbpair.rs::held_view_format", "descriptor.tsharp.srgb_pair"),
                scenario: "observed", class: "command-input",
                occurrence: Occurrence { command: writer().1, version: 0, generation: ash::vk::Handle::as_raw(entry.image) },
                run: Run::Replay { capture: recording.capture },
                provenance: Provenance::Exact { facts: "the current held image incarnation, requested format and immutable format offer" },
                device_offer: recording.device_offer,
                specialization: "force-degamma image view",
            });
            select_held_view::<D, On>(want, Some(entry), requested, writer, offers, &mut evaluation)
        } else {
            select_held_view::<D, rdna::seal::Off>(want, entry, requested, writer, offers, &mut Evaluation::off())
        };
        match view? {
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
        let c = self.device();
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
                        unsafe { super::bindless::destroy_view(&c.device, *nv) };
                    }
                    unsafe { super::bindless::destroy_owned_image(&c.device, image) };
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
        // (The remake declares the couple of the format: an sRGB image made again as UNORM-viewable belongs to the UNORM family, a UNORM one to the sRGB family.)
        if is_srgb_format(format) { self.srgb_views.unorm_family.insert(base); } else { self.srgb_views.srgb_family.insert(base); }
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

#[inline(always)]
fn select_held_view<D: ImageDiagnostics, P: EvaluationPolicy>(
    want: Want, entry: Option<&Entry>, requested: vk::Format, writer: impl FnOnce() -> (u64, u64), offers: &mut PairOffers,
    evaluation: &mut Evaluation<'_, P>,
) -> HeldViewResult {
    let held = entry.map(|entry| (entry.format, entry.srgb_pair));
    let view = held_view_decision(want, requested, held, |twin, evaluation| {
        let entry = entry.expect("a remake requires a held image");
        let held = HeldSrgbImage::of(entry, entry.bound_writer == Some(writer()));
        plan_held_remake_evaluated(held, || Some(crate::gpu::vk::image_format_list()), |format, cube| {
            let usage = NativeImages::<D>::usage_of(format, false);
            let key = (format, twin, usage, pair_flags(cube));
            let offer = cached_offer(offers, key, || pair_limits(ctx(), key));
            (offer, usage)
        }, evaluation)
    }, (), evaluation);
    adopt_held_view(view, evaluation)
}

/// An entry for the image `image` (made viewable as `twin`) with everything the held entry `e` knows about the guest image: the same shape,
/// holes, proofs and ledger standing (the ledger is keyed by base and stays); no views yet, no representative surface.
fn twin_of(e: &Entry, image: vk::Image, memory: vk::DeviceMemory, twin: vk::Format, frame: u64) -> Entry {
    let mut t = Entry {
        cube_ok: e.cube_ok,
        // The remade image is a 2D colour image made from a spec of its own (`srgb_remake`): never a volume, never 2D-view compatible.
        view2d_ok: false,
        device_value: e.device_value.clone(),
        sparse: None,
        srgb_pair: Some(twin),
        class_list: None,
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
        carried: e.carried.clone(),
        stencil_served: e.stencil_served,
        stencil_tiled: e.stencil_tiled,
        stencil_sw_mode: e.stencil_sw_mode,
        depth_layout: e.depth_layout,
        depth_contents: e.depth_contents.clone(),
        samples: e.samples,
        msaa_storage: e.msaa_storage,
        msaa_attach: e.msaa_attach,
        feedback: e.feedback,
        locations: e.locations,
    };
    // The compression flag is kept through the one method that does it (`dccflag.rs`), as for a grown surface.
    t.keep_compression_of(e);
    t
}
