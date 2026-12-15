use crate::gpu::native_frame::hostlife::vk_lost;
use super::super::issue::allwhy::what_if::{Outcome, wifimg as w};
use w::wifimg_create as wi;
use createinfo::{ExtentCheck, FORMAT_NOT_OFFERED};
use rdna::seal::{Evaluation, EvaluationPolicy, Off as SealOff};

// The constructor is local to the producer. Ordinary diagnostic visits carry no proof.
pub(crate) struct CreateProof(());
#[cfg(test)]
impl CreateProof {
    pub(crate) const SOURCE: &'static str = file!();
}
use super::*;
use super::super::issue::allwhy::what_if::wifdraw::{DrawRule, Visit};
use super::upload::{first_depth_for_fill, first_upload_for_fill, upload_layers_for_fill, INITIAL_MSAA_LAYER, INITIAL_VALUE};

pub(super) const TARGET_EXTENT: DrawRule = DrawRule::new(
    "draw.target.creation_extent_offer", name::IMAGE_OVER_LIMIT,
    "Vulkan VkPhysicalDeviceLimits image extent and array layer limits",
);

// VkPhysicalDeviceLimits: maxImageDimension2D is the maximum 2D width or height.
// The Offer also checks the dimension-specific limit and the array layer limit.
#[inline(always)]
pub(super) fn target_extent_fits<const MARK: bool>(req: &Request, offer: &crate::gpu::offer::Offer, cube: bool,
    shadow: Option<(u8, u64, &mut Visit<'_>)>) -> bool {
    if MARK && let Some((part, base, visit)) = shadow {
        let limits = &offer.report.limits;
        let dimension_limit = if req.volume { limits.max_image_dimension_3d }
            else if cube { limits.max_image_dimension_cube } else { limits.max_image_dimension_2d };
        let offer_id = (u64::from(dimension_limit) << 32) | u64::from(limits.max_image_array_layers);
        let row = rdna::seal::RowKey { family: "wifdraw", owner: "images/target_spec.rs::observe_target_bind",
            check: "draw.target.creation_extent_offer", part: "color slot or depth plane", prerequisite: "applicable target bind descendant" };
        let fits = if let Some(mut evaluation) = visit.evaluation(row, super::target_spec::target_slot(part), "image_limits",
            rdna::seal::Provenance::Exact { facts: "target width, height, array layers and reported device limits" },
            offer_id, "draw_target_extent") {
            admit_target_extent(&mut evaluation, req, offer, cube)
        } else {
            admit_target_extent(&mut rdna::seal::Evaluation::off(), req, offer, cube)
        };
        visit.check(TARGET_EXTENT, part, Outcome::Exact(fits), Some(base));
        return fits;
    }
    admit_target_extent(&mut rdna::seal::Evaluation::off(), req, offer, cube)
}

#[inline(always)]
fn target_extent_predicate<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>,
    req: &Request, offer: &crate::gpu::offer::Offer, cube: bool,
) -> bool {
    if req.extent_fits(offer, cube) {
        rdna::decide!(P, evaluation, "draw.target.extent.within_offer", true)
    } else {
        rdna::decide!(P, evaluation, "draw.target.extent.exceeds_offer", false)
    }
}

#[inline(always)]
fn admit_target_extent<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>,
    req: &Request, offer: &crate::gpu::offer::Offer, cube: bool,
) -> bool {
    let fits = target_extent_predicate(evaluation, req, offer, cube);
    rdna::consume_decision!(P, evaluation, "draw.target.extent.admission", fits)
}



#[path = "createinfo.rs"]
pub(super) mod createinfo;
#[path = "memplace.rs"]
pub(super) mod memplace;

#[derive(Default)]
pub(super) struct ActiveImages {
    /// The image being made is made by a store-only view (a view that reads nothing): the holes of its old bytes are not holes of
    /// the storing command, only of a later read of what the store did not write (`defer_start_holes`).
    pub(super) store_only_maker: bool,
    /// The image being made is the new image of a feedback remake (`NativeImages::regrow` with the entry's `feedback_wanted`): made with
    /// `ATTACHMENT_FEEDBACK_LOOP` in its usage (`build_with_target`), once; read and cleared there like `store_only_maker`.
    pub(super) feedback_maker: bool,
    pub(super) surfaces: HashMap<u64, Entry>,
    /// Where the images' device memory is (`memplace`): blocks with free lists, dedicated allocations where the device asks. The
    /// one placer of the process, shared with the worker's and the picture's images (the allocation count is the device's).
    pub(super) placer: SharedPlacer,
    /// What the device allows of a cube-compatible 2D image by (format, usage): (largest side, array layers, mip levels), or none.
    pub(super) cube_limits: HashMap<(i32, u32), Option<(u32, u32, u32)>>,
    /// What the device says of a colour target's volume by (format, usage): its `vkGetPhysicalDeviceImageFormatProperties` for `TYPE_3D`, OPTIMAL and
    /// `2D_ARRAY_COMPATIBLE` (`volume_target_offer`), or None where it returned an error.
    pub(super) volume_offers: HashMap<(i32, u32), Option<vk::ImageFormatProperties>>,
    /// The CB_COLORn_CLEAR_WORD0/1 a colour target's register clear (DCC code 0x20) was applied with, by the target's guest base: what a later
    /// fast-clear eliminate or DCC decompress pass over that target would expand with on the card (`register_clear_words_changed`), and (fixlive5c)
    /// the colour a texture's 0x20 keys stand for (`dcckeys.rs`: the words with the writer's format and swap, so the words are read as the writer read them).
    pub(super) register_clear_words: HashMap<u64, RegisterClear>,
    #[cfg(test)]
    pub(super) create_offer: Option<crate::gpu::offer::Offer>,
}

use crate::gpu::native_frame::issue::allwhy::writer_log::{ReadVersion, Resource};

/// A colour target's register clear (DCC code 0x20) as the engine applied it: the CB_COLORn_CLEAR_WORD0/1 in force, the target's format and the
/// CB_COLORn_INFO component swap they were packed for (`metaclear::dcc_clear` reads the words with exactly these two).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct RegisterClear {
    pub words: [u32; 2],
    pub format: vk::Format,
    pub comp_swap: u32,
}

/// Whether an image made as a colour target has the usage a rendering instance needs: the spec leaves `COLOR_ATTACHMENT` out where the device's
/// `optimalTilingFeatures` of the format do not hold `COLOR_ATTACHMENT` (`createinfo::usage_by_features`). Every other kind of image (a texture, a
/// depth target, a volume a texture made, which never has the usage) is admitted here; a volume made as a colour target's image is asked for it like any
/// colour target (`Request::target`). Pure; one bit test per image made.
pub(super) fn color_target_usage_offered(made: Made, _volume: bool, usage: vk::ImageUsageFlags) -> bool {
    made != Made::Color || usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
}

pub(super) const FILL_VOIDED_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::fill", check: "image.fill.route", part: "2",
    prerequisite: "known layout and current writer span", ..w::HOST_STAGING_ROW
};
pub(super) const MSAA_VOIDED_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::fill_msaa", check: "image.create.msaa_voided_source", part: "0",
    prerequisite: "MSAA layout and source writer", ..FILL_VOIDED_ROW
};
pub(super) const MSAA_DEVICE_INPUT_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::fill_msaa", check: "image.create.msaa_device_source", part: "0",
    prerequisite: "GPU-written source", ..FILL_VOIDED_ROW
};
pub(super) const DEVICE_ROUTE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    check: "image.create.device_source_route", part: "0", prerequisite: "current version device-written", ..FILL_VOIDED_ROW
};

pub(super) const DEVICE_STAGE_COPY_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    check: "image.create.device_staging_copy", part: "0", prerequisite: "nonempty device-detiled copy regions", ..FILL_VOIDED_ROW
};

#[inline(always)]
fn decide_device_stage_copy<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    stage: Option<&'a (vk::Buffer, Vec<Region>)>,
) -> Option<&'a (vk::Buffer, Vec<Region>)> {
    match stage {
        Some(copy) => rdna::decide!(P, evaluation, "image.fill.device_stage_copy.ready", Some(copy)),
        None => rdna::decide!(P, evaluation, "image.fill.device_stage_copy.no_regions", None),
    }
}

#[inline(always)]
fn take_device_stage_copy<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    stage: Option<&'a (vk::Buffer, Vec<Region>)>,
) -> Option<&'a (vk::Buffer, Vec<Region>)> {
    let copy = decide_device_stage_copy(evaluation, stage);
    rdna::consume_decision!(P, evaluation, "image.fill.device_stage_copy.consume", copy)
}

/// The device-detiled copy regions the fill records, taken where the executed-write index names the writer of the source bytes.
#[inline(always)]
pub(super) fn select_device_stage_copy<'a, D: ImageDiagnostics>(diag: &D, rec: &dyn Recorder,
    source: Option<GuestRange>, stage: Option<&'a (vk::Buffer, Vec<Region>)>,
) -> Option<&'a (vk::Buffer, Vec<Region>)> {
    match source {
        Some(source) if D::WHAT_IF => w::with_image_writer(diag, Some(rec), DEVICE_STAGE_COPY_ROW, source,
            ReadVersion::Ordered(Resource::Buffer), |evaluation| match evaluation {
                Some(evaluation) => take_device_stage_copy(evaluation, stage),
                None => stage,
            }),
        _ => stage,
    }
}

#[inline(always)]
pub(super) fn select_linear_device_copies<D: ImageDiagnostics>(diag: &D, rec: &dyn Recorder, arena: &dyn Arena, p: &Plan,
    layout: &NativeLayout, done: &BTreeSet<u32>,
) -> Option<Vec<(u32, BufRef, vk::BufferImageCopy)>> {
    if !D::WHAT_IF {
        return take_linear_device_copies(&mut Evaluation::<SealOff>::off(), arena, p, layout, done);
    }
    // The native direct route uses every missing layer. A witness using one
    // uniform writer must cover that entire range, including holes between layers.
    let range = GuestRange { base: p.base, len: layout.slice_size.saturating_mul(u64::from(p.layers)) };
    w::with_image_writer(diag, Some(rec), DEVICE_ROUTE_ROW, range, ReadVersion::Ordered(Resource::Buffer),
        |evaluation| match evaluation {
            Some(evaluation) => take_linear_device_copies(evaluation, arena, p, layout, done),
            None => take_linear_device_copies(&mut Evaluation::<SealOff>::off(), arena, p, layout, done),
        })
}

#[inline(always)]
fn decide_linear_device_copies<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, arena: &dyn Arena, p: &Plan,
    layout: &NativeLayout, done: &BTreeSet<u32>,
) -> Option<Vec<(u32, BufRef, vk::BufferImageCopy)>> {
    match linear_device_copies(arena, p, layout, done) {
        Some(copies) => rdna::decide!(P, evaluation, "image.fill.device_route.direct", Some(copies)),
        None => rdna::decide!(P, evaluation, "image.fill.device_route.detile", None),
    }
}

#[inline(always)]
fn take_linear_device_copies<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, arena: &dyn Arena, p: &Plan,
    layout: &NativeLayout, done: &BTreeSet<u32>,
) -> Option<Vec<(u32, BufRef, vk::BufferImageCopy)>> {
    let copies = decide_linear_device_copies(evaluation, arena, p, layout, done);
    rdna::consume_decision!(P, evaluation, "image.fill.device_route.consume", copies)
}

fn initial_region(p: &Plan, image: vk::Image, aspect: vk::ImageAspectFlags) -> super::super::issue::allwhy::ImageRegion {
    super::super::issue::allwhy::ImageRegion { base: p.base, image, aspect: aspect.as_raw(), levels: (0, p.levels),
        layers: (p.skip_layers, p.layers.saturating_sub(p.skip_layers)), rect: None, samples: None }
}

fn create_info_stand_ins(v: &mut w::Visits, format: vk::Format, twin: Option<vk::Format>,
    sharing: Option<&[u32]>, queue_count: usize,
) {
    // VkImageFormatListCreateInfo: "viewFormatCount is the number of entries in the pViewFormats array."
    // This builder's entire list domain is no list or the base format plus its sRGB-compatible twin.
    // VUID-VkImageCreateInfo-pNext-06722 constrains the formats in the list to the base compatibility class.
    wi::partition(v, CreateProof(()), wi::MUTABLE_FORMAT_LIST, 0, "native_srgb_pair",
        "base_and_compatible_srgb_twin", "no_twin||incompatible_candidate",
        twin.is_some() && (tsharp::srgb_twin(format) == twin || srgbpair::unorm_couple_of(format) == twin), twin.map(|f| f.as_raw() as u64));
    // VUID-VkImageCreateInfo-sharingMode-00942: "queueFamilyIndexCount must be greater than 1".
    // VUID-VkImageCreateInfo-sharingMode-01420 also requires unique, reported family indices.
    let concurrent = sharing.is_some_and(|f| f.len() > 1 && f.iter().enumerate()
        .all(|(i, &family)| (family as usize) < queue_count && !f[..i].contains(&family)));
    wi::partition(v, CreateProof(()), wi::SHARING_FAMILIES, 0, "queue_family_list",
        "concurrent&&count>1&&indices_unique&&max_index<queue_count",
        "exclusive||count<=1||duplicate_index||index>=queue_count", concurrent, sharing.map(|f| f.len() as u64));
}

fn format_offer(v: &mut w::Visits, usage: vk::ImageUsageFlags, features: vk::FormatFeatureFlags) {
    let refusal = crate::gpu::offer::Offer::image_usage_refusal(usage, features);
    wi::assumed(v, CreateProof(()), wi::FORMAT_OFFER, 0, "format_feature_report_matches_request", refusal.is_none(),
        Some(u64::from(features.as_raw())), refusal);
}

fn cube_offer(v: &mut w::Visits, req: &Request, usage: vk::ImageUsageFlags,
    limits: Option<Option<createinfo::CubeLimits>>,
) {
    let key = u64::from(usage.as_raw());
    if let Some(limits) = limits {
        let pass = limits.is_some_and(|l| l.fits(req.width, req.height, req.layers, req.levels));
        wi::assumed(v, CreateProof(()), wi::CUBE_OFFER_CACHE, 0, "cube_query_matches_format_and_usage", pass, Some(key),
            (!pass).then_some(name::IMAGE_CUBE_UNSUPPORTED));
    } else {
        v.check(wi::CUBE_OFFER_CACHE, 0, Outcome::Unresolved("cube_image_format_properties_unavailable"), Some(key), None);
    }
}

fn msaa_offer(v: &mut w::Visits, samples: u32, usage: vk::ImageUsageFlags, flags: vk::ImageCreateFlags,
    counts: Option<vk::SampleCountFlags>,
) {
    let key = (u64::from(usage.as_raw()) << 32) | u64::from(flags.as_raw());
    if let Some(counts) = counts {
        let pass = msaaimg::count_flag(samples).is_some_and(|flag| counts.contains(flag));
        wi::assumed(v, CreateProof(()), wi::MSAA_OFFER_CACHE, 0, "sample_query_matches_format_usage_and_flags", pass, Some(key),
            (!pass).then_some(name::IMAGE_MSAA_SAMPLES));
    } else {
        v.check(wi::MSAA_OFFER_CACHE, 0, Outcome::Unresolved("msaa_image_format_properties_unavailable"), Some(key), None);
    }
}

/// Keyed by the exact image parameters the production create route selected.
/// All native create routes at this site use optimal tiling.
use wi::ImageOfferKey as ImageOfferQuery;

fn fetch_image_offer(query: ImageOfferQuery, c: &crate::gpu::vk::Ctx) -> Result<vk::ImageFormatProperties, vk::Result> {
    // vkGetPhysicalDeviceImageFormatProperties2 "Lists physical device's image format capabilities".
    let mut info = vk::PhysicalDeviceImageFormatInfo2::default().format(query.format).ty(query.kind)
        .tiling(vk::ImageTiling::OPTIMAL).usage(query.usage).flags(query.flags);
    let formats = [query.format, query.twin.unwrap_or(query.format)];
    let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&formats);
    if query.twin.is_some() {
        info = info.push_next(&mut list);
    }
    let mut output = vk::ImageFormatProperties2::default();
    unsafe {
        c.instance.get_physical_device_image_format_properties2(c.pdev, &info, &mut output)
            .map_err(vk_lost("vkGetPhysicalDeviceImageFormatProperties2"))
    }?;
    Ok(output.image_format_properties)
}

fn cached_image_offer(v: &mut w::Visits, key: ImageOfferQuery,
    query: impl FnOnce(ImageOfferQuery) -> Result<vk::ImageFormatProperties, vk::Result>,
) -> Option<Option<vk::ImageFormatProperties>> {
    wi::cached_image_offer(v, key, || query(key)).ok()
}

fn reported_cube_limits(info: vk::ImageFormatProperties) -> createinfo::CubeLimits {
    createinfo::CubeLimits {
        extent: info.max_extent.width.min(info.max_extent.height),
        layers: info.max_array_layers,
        mips: info.max_mip_levels,
    }
}

pub(super) fn format_extent_fits(req: &Request, info: vk::ImageFormatProperties) -> bool {
    // VkImageFormatProperties: "maxExtent are the maximum image dimensions".
    req.width <= info.max_extent.width && req.height <= info.max_extent.height && req.depth <= info.max_extent.depth
        && req.layers <= info.max_array_layers && req.levels <= info.max_mip_levels
}

const CREATE_FORMAT_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/createinfo.rs::observe_request_with", check: "image.create.format",
    part: "0", prerequisite: "plain request and decoded format", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_create_aspects<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, format: vk::Format,
) -> Result<vk::ImageAspectFlags, &'static str> {
    // VkImageCreateInfo::format supplies the format whose aspects the engine binds.
    match format_table::aspects(format) {
        Some(aspects) => rdna::decide!(P, evaluation, "image.create.format.known", Ok(aspects)),
        None => rdna::decide!(P, evaluation, "image.create.format.unknown", Err(name::IMAGE_FORMAT_USAGE)),
    }
}

#[inline(always)]
fn adopt_create_aspects<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, format: vk::Format,
) -> Result<vk::ImageAspectFlags, &'static str> {
    let aspects = decide_create_aspects(evaluation, format);
    rdna::consume_decision!(P, evaluation, "image.create.format.consume", aspects)
}

#[inline(always)]
fn create_aspects<D: ImageDiagnostics>(diag: &D, format: vk::Format, samples: u32) -> Result<vk::ImageAspectFlags, &'static str> {
    if D::WHAT_IF && samples <= 1 {
        w::with_image_evaluation(diag, CREATE_FORMAT_ROW, CREATE_FORMAT_ROW.prerequisite,
            |evaluation| adopt_create_aspects(evaluation, format),
            || adopt_create_aspects(&mut Evaluation::<SealOff>::off(), format))
    } else {
        adopt_create_aspects(&mut Evaluation::<SealOff>::off(), format)
    }
}

const CREATE_EXTENT_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/createinfo.rs::observe_extent", check: "image.create.extent",
    part: "0", prerequisite: "route and device limits known", ..w::HOST_STAGING_ROW
};

const STENCIL_VALUE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::fill", check: "image.fill.value",
    part: "1", prerequisite: "missing stencil payload", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_stencil_payload<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, source: depth_layout::SavedPlane<'a>,
) -> &'a SavedTexels {
    // Vulkan Depth/Stencil Aspect Copy: S8_UINT is an 8-bit unsigned
    // integer; every payload bit pattern goes unchanged to the copy.
    rdna::decide!(P, evaluation, "image.fill.stencil_payload.copy", source.texels)
}

#[inline(always)]
fn take_stencil_payload<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, source: depth_layout::SavedPlane<'a>,
) -> &'a SavedTexels {
    let texels = decide_stencil_payload(evaluation, source);
    rdna::consume_decision!(P, evaluation, "image.fill.stencil_payload.consume", texels)
}

#[inline(always)]
fn stencil_payload<'a>(diag: &impl ImageDiagnostics, source: depth_layout::SavedPlane<'a>) -> &'a SavedTexels {
    w::with_image_evaluation(diag, STENCIL_VALUE_ROW, STENCIL_VALUE_ROW.prerequisite,
        |evaluation| take_stencil_payload(evaluation, source),
        || take_stencil_payload(&mut Evaluation::<SealOff>::off(), source))
}

#[inline(always)]
fn decide_create_extent<const MARK: bool, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, req: &Request, offer: &crate::gpu::offer::Offer, cube: bool,
    target: Option<(u8, u64, &mut Visit<'_>)>,
) -> bool {
    // VkPhysicalDeviceLimits: select the dimension limit of the actual image type and flags.
    let fits = if MARK {
        target_extent_fits::<true>(req, offer, cube, target)
    } else {
        target_extent_fits::<false>(req, offer, cube, None)
    };
    if fits {
        rdna::decide!(P, evaluation, "image.create.extent.within_limits", true)
    } else {
        rdna::decide!(P, evaluation, "image.create.extent.exceeds_limits", false)
    }
}

#[inline(always)]
fn adopt_create_extent<const MARK: bool, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, req: &Request, offer: &crate::gpu::offer::Offer, cube: bool,
    target: Option<(u8, u64, &mut Visit<'_>)>,
) -> bool {
    let fits = decide_create_extent::<MARK, P>(evaluation, req, offer, cube, target);
    rdna::consume_decision!(P, evaluation, "image.create.extent.consume", fits)
}

#[inline(always)]
fn create_extent<const MARK: bool>(diag: &impl ImageDiagnostics, req: &Request, offer: &crate::gpu::offer::Offer, cube: bool,
    target: Option<(u8, u64, &mut Visit<'_>)>,
) -> bool {
    let mut target = target;
    let mut fits = None;
    diag.what_if(|visits| {
        if let Some(mut evaluation) = visits.image_evaluation(CREATE_EXTENT_ROW, CREATE_EXTENT_ROW.prerequisite) {
            fits = Some(adopt_create_extent::<MARK, _>(&mut evaluation, req, offer, cube, target.take()));
        }
    });
    fits.unwrap_or_else(|| adopt_create_extent::<MARK, _>(&mut Evaluation::<SealOff>::off(), req, offer, cube, target))
}

pub(super) fn surveyed_image_extent(req: &Request, cube: bool, general: Option<bool>, offer: Option<Option<vk::ImageFormatProperties>>) -> ExtentCheck {
    match (general, offer) {
        (Some(false), _) => ExtentCheck::OverLimit,
        (_, Some(None)) if !cube => ExtentCheck::FormatUnsupported,
        (_, Some(Some(info))) if !format_extent_fits(req, info) => ExtentCheck::OverLimit,
        (Some(true), Some(Some(_))) => ExtentCheck::Fits,
        _ => ExtentCheck::Missing,
    }
}

const CUBE_CACHE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::observe_create_request", check: "image.create.cube_offer_cache",
    part: "0", prerequisite: "cached query matched by format and usage", ..w::HOST_STAGING_ROW
};

const CUBE_EXTENT_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    check: "image.create.cube_extent_selector",
    prerequisite: "effective image type, flags, usage and reported extent limits",
    ..CUBE_CACHE_ROW
};

#[inline(always)]
fn cube_extent_predicate<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    req: &Request, report: Option<createinfo::CubeLimits>,
) -> Option<createinfo::CubeLimits> {
    // VkImageFormatProperties: maxExtent, maxMipLevels and maxArrayLayers are
    // bounds for this format, image type, tiling, usage and creation flags.
    match report {
        Some(limits) if limits.fits(req.width, req.height, req.layers, req.levels) =>
            rdna::decide!(P, evaluation, "image.create.cube_extent.within", Some(limits)),
        Some(_) => rdna::decide!(P, evaluation, "image.create.cube_extent.exceeds", None),
        None => rdna::decide!(P, evaluation, "image.create.cube_extent.unoffered", None),
    }
}

#[inline(always)]
fn take_cube_extent<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    req: &Request, report: Option<createinfo::CubeLimits>,
) -> Option<createinfo::CubeLimits> {
    let limits = cube_extent_predicate(evaluation, req, report);
    rdna::consume_decision!(P, evaluation, "image.create.cube_extent.consume", limits)
}

const MSAA_CACHE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    check: "image.create.msaa_offer_cache", prerequisite: "cached query matched by format, usage and flags",
    ..CUBE_CACHE_ROW
};

const CREATE_MSAA_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/createinfo.rs::observe_request_with", check: "image.create.msaa",
    part: "0", prerequisite: "multisample route or sample-count offer", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_msaa_create<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, shape: Result<msaaimg::Shape, &'static str>,
) -> Result<msaaimg::Shape, &'static str> {
    match shape {
        Ok(shape) => rdna::decide!(P, evaluation, "image.create.msaa.use_shape", Ok(shape)),
        Err(why) => rdna::decide!(P, evaluation, "image.create.msaa.stop", Err(why)),
    }
}

#[inline(always)]
fn take_msaa_create<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, shape: Result<msaaimg::Shape, &'static str>,
) -> Result<msaaimg::Shape, &'static str> {
    let shape = decide_msaa_create(evaluation, shape);
    rdna::consume_decision!(P, evaluation, "image.create.msaa.consume", shape)
}

#[inline(always)]
fn create_msaa_shape(
    diag: &impl ImageDiagnostics, samples: u32, depth: bool, locations: bool, attach: bool, storage: bool, uint: bool,
    counts: impl Fn(vk::ImageUsageFlags, vk::ImageCreateFlags) -> vk::SampleCountFlags,
) -> Result<msaaimg::Shape, &'static str> {
    create_msaa_shape_routed(diag, samples, depth, locations, attach, storage, uint, false, counts)
}

/// [`create_msaa_shape`] on a device that may offer the attachment route (`msaaroute::attachment_offered`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn create_msaa_shape_routed(
    diag: &impl ImageDiagnostics, samples: u32, depth: bool, locations: bool, attach: bool, storage: bool, uint: bool, attachment_route: bool,
    counts: impl Fn(vk::ImageUsageFlags, vk::ImageCreateFlags) -> vk::SampleCountFlags,
) -> Result<msaaimg::Shape, &'static str> {
    let shape = msaaimg::shape_with_offer(samples, depth, locations, attach, storage, uint, attachment_route, counts, |samples, depth, report| {
        w::with_image_evaluation(diag, MSAA_CACHE_ROW, MSAA_CACHE_ROW.prerequisite,
            |evaluation| msaaimg::take_sample_offer(evaluation, samples, depth, report),
            || msaaimg::offer(samples, depth, report))
    });
    w::with_image_evaluation(diag, CREATE_MSAA_ROW, CREATE_MSAA_ROW.prerequisite,
        |evaluation| take_msaa_create(evaluation, shape),
        || take_msaa_create(&mut Evaluation::<SealOff>::off(), shape))
}

#[inline(always)]
fn decide_cube_offer<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, limits: Option<createinfo::CubeLimits>) -> Option<createinfo::CubeLimits> {
    match limits {
        Some(limits) => {
            rdna::decide!(P, evaluation, "image.seal.create.cube.offer.offered", Some(limits))
        }
        _ => rdna::decide!(P, evaluation, "image.seal.create.cube.offer.unavailable", None),
    }
}

#[inline(always)]
fn take_cube_offer<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, limits: Option<createinfo::CubeLimits>) -> Option<createinfo::CubeLimits> {
    let result = decide_cube_offer(evaluation, limits);
    rdna::consume_decision!(P, evaluation, "image.seal.create.cube.offer.consume", result)
}

fn observe_extent_offer(v: &mut w::Visits, req: &Request, cube: bool, general: Option<bool>,
    offer: Option<Option<vk::ImageFormatProperties>>,
) -> ExtentCheck {
    // vkGetPhysicalDeviceImageFormatProperties (also the *2 form): when the
    // combination "is not supported for images", it returns VK_ERROR_FORMAT_NOT_SUPPORTED.
    // Other failures do not establish a format offer.
    let extent = surveyed_image_extent(req, cube, general, offer);
    let operand = Some(u64::from(cube));
    let (fits, reason) = match extent {
        ExtentCheck::Fits => (true, None),
        ExtentCheck::OverLimit => (false, None),
        ExtentCheck::FormatUnsupported => (false, Some(FORMAT_NOT_OFFERED)),
        ExtentCheck::Missing => {
            v.check(wi::CUBE_EXTENT_SELECTOR, 0, Outcome::Unresolved("effective_create_flags_or_reported_image_limits"), operand, None);
            return extent;
        }
    };
    let outcome = Outcome::ImageValues {
        set: wi::Set::Encodings { domain: "proved_effective_cube_flag", count: 1, passing: u64::from(fits) },
        actual: Some(fits),
    };
    v.image_shadow(wi::CUBE_EXTENT_SELECTOR, 0, outcome, operand, reason);
    extent
}

fn d32_stand_in(v: &mut w::Visits, unrestricted: bool, base: u64, bits: Option<u32>) {
    // VUID-vkCmdCopyBufferToImage-pRegions-07931: without unrestricted depth,
    // "each data element in its buffer region must be in the range [0,1]".
    // The range predicate admits both zeros, positive subnormals and finite values through 1.
    // This is the value partition for that VUID. The native gate still requires the extension for uninspected data.
    wi::values(v, CreateProof(()), wi::D32_DEVICE_RANGE, 0, wi::Set::Relation {
        domain: "every_D32_SFLOAT_word",
        pass: if unrestricted { "all" } else { "bits=0x80000000||bits<=0x3f800000" },
        fail: if unrestricted { "empty" } else { "bits>0x3f800000&&bits!=0x80000000" },
    }, bits.map(|bits| unrestricted || depth_layout::depth_floats_in_range(&bits.to_le_bytes())),
        bits.map(u64::from).or(Some(base)));
}

fn record_stage(v: &mut w::Visits, rule: w::Rule, bytes: usize, result: Option<bool>) {
    let proof = "nonempty_host_copy_regions";
    let outcome = result.map_or(Outcome::Unresolved(proof), |pass| Outcome::Assumed { proof, pass });
    v.check(rule, 0, outcome, Some(bytes as u64), match result {
        Some(true) => None,
        Some(false) => Some(name::IMAGE_UPLOAD),
        None => Some("unattempted_host_buffer_result"),
    });
}

const FORMAT_LIST_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::make_image_with", check: "image.create.mutable_format_list",
    part: "0", prerequisite: "sRGB twin offered", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_format_list<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, twin: Option<vk::Format>) -> Option<vk::Format> {
    match twin {
        Some(twin) => rdna::decide!(P, evaluation, "image.seal.create.format.list.mutable", Some(twin)),
        None => rdna::decide!(P, evaluation, "image.seal.create.format.list.plain", None),
    }
}

#[inline(always)]
fn take_format_list<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, twin: Option<vk::Format>) -> Option<vk::Format> {
    let result = decide_format_list(evaluation, twin);
    rdna::consume_decision!(P, evaluation, "image.seal.create.format.list.consume", result)
}

const SHARING_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::make_image_with", check: "image.create.sharing_families",
    part: "0", prerequisite: "sharing families supplied", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_sharing<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, families: Option<&'a [u32]>) -> Option<&'a [u32]> {
    match families {
        Some(families) => rdna::decide!(P, evaluation, "image.seal.create.sharing.concurrent", Some(families)),
        None => rdna::decide!(P, evaluation, "image.seal.create.sharing.exclusive", None),
    }
}

#[inline(always)]
fn take_sharing<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, families: Option<&'a [u32]>) -> Option<&'a [u32]> {
    let result = decide_sharing(evaluation, families);
    rdna::consume_decision!(P, evaluation, "image.seal.create.sharing.consume", result)
}

const FILL_START_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::fill", check: "image.fill.route",
    part: "0", prerequisite: "start bytes proof", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_start_bytes<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, hole: Option<&'static str>) -> Option<&'static str> {
    match hole {
        None => rdna::decide!(P, evaluation, "image.seal.create.start.bytes.known", None),
        Some(why) => rdna::decide!(P, evaluation, "image.seal.create.start.bytes.hole", Some(why)),
    }
}

#[inline(always)]
fn take_start_bytes<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, hole: Option<&'static str>) -> Option<&'static str> {
    let result = decide_start_bytes(evaluation, hole);
    rdna::consume_decision!(P, evaluation, "image.seal.create.start.bytes.consume", result)
}

const MSAA_START_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::fill_msaa", check: "image.create.msaa_start_hole",
    part: "0", prerequisite: "MSAA plan saved/current bytes", ..w::HOST_STAGING_ROW
};

const FILL_LAYOUT_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::fill", check: "image.fill.route",
    part: "1", prerequisite: "guest layout", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_source_layout<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, layout: &'a Result<NativeLayout, Refusal>) -> Result<&'a NativeLayout, &'a Refusal> {
    match layout {
        Ok(layout) => rdna::decide!(P, evaluation, "image.seal.create.source.layout.laid_out", Ok(layout)),
        Err(why) => rdna::decide!(P, evaluation, "image.seal.create.source.layout.refused", Err(why)),
    }
}

#[inline(always)]
fn take_source_layout<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, layout: &'a Result<NativeLayout, Refusal>) -> Result<&'a NativeLayout, &'a Refusal> {
    let result = decide_source_layout(evaluation, layout);
    rdna::consume_decision!(P, evaluation, "image.seal.create.source.layout.consume", result)
}

const MSAA_LAYOUT_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::fill_msaa", check: "image.fill.msaa",
    part: "1", prerequisite: "MSAA plan layout", ..w::HOST_STAGING_ROW
};

const STENCIL_SOURCE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::fill", check: "image.fill.stencil_source",
    part: "0", prerequisite: "saved stencil plane requested", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_stencil_source<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, stencil: Option<depth_layout::SavedPlane<'a>>) -> Option<depth_layout::SavedPlane<'a>> {
    match stencil {
        Some(plane) => rdna::decide!(P, evaluation, "image.seal.create.stencil.source.present", Some(plane)),
        None => rdna::decide!(P, evaluation, "image.seal.create.stencil.source.missing", None),
    }
}

#[inline(always)]
fn take_stencil_source<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, stencil: Option<depth_layout::SavedPlane<'a>>) -> Option<depth_layout::SavedPlane<'a>> {
    let result = decide_stencil_source(evaluation, stencil);
    rdna::consume_decision!(P, evaluation, "image.seal.create.stencil.source.consume", result)
}

const FILL_RECORD_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::fill", check: "image.fill.record",
    part: "0", prerequisite: "native image-use applied", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_recording<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, rec: &dyn Recorder, cmd: vk::CommandBuffer) -> Option<&'static str> {
    match rec.failed() {
        Some(why) => Some(why),
        None if cmd == vk::CommandBuffer::null() => Some(name::IMAGE_UPLOAD),
        None => rdna::decide!(P, evaluation, "image.seal.create.recording.ready", None),
    }
}

#[inline(always)]
fn take_recording<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, rec: &dyn Recorder, cmd: vk::CommandBuffer) -> Option<&'static str> {
    let result = decide_recording(evaluation, rec, cmd);
    rdna::consume_decision!(P, evaluation, "image.seal.create.recording.consume", result)
}

const FILL_QUEUE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::fill", check: "image.fill.copy_queue",
    part: "0", prerequisite: "depth image and sparse/dense PRT path", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_copy_queue<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, result: Result<(), &'static str>) -> Result<(), &'static str> {
    match result {
        Ok(()) => rdna::decide!(P, evaluation, "image.seal.create.copy.queue.allowed", Ok(())),
        Err(why) => rdna::decide!(P, evaluation, "image.seal.create.copy.queue.refused", Err(why)),
    }
}

#[inline(always)]
fn take_copy_queue<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, result: Result<(), &'static str>) -> Result<(), &'static str> {
    let result = decide_copy_queue(evaluation, result);
    rdna::consume_decision!(P, evaluation, "image.seal.create.copy.queue.consume", result)
}

const D32_RANGE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::fill", check: "image.create.d32_device_range",
    part: "0", prerequisite: "device-written D32 fallback", ..w::HOST_STAGING_ROW
};

// Vulkan Copying Data Between Buffers and Images uses texel blocks of
// the specified aspect. Color copy consumes the packed bytes as they
// stand. A depth/stencil image's first regions supply only the depth
// aspect; its stencil regions are a separate copy interpretation.
#[inline(always)]
fn decide_initial_copy_aspect<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    depth: bool, aspect: vk::ImageAspectFlags,
) -> vk::ImageAspectFlags {
    if depth {
        return rdna::decide!(P, evaluation, "image.fill.copy_aspect.depth", vk::ImageAspectFlags::DEPTH);
    }
    rdna::decide!(P, evaluation, "image.fill.copy_aspect.created", aspect)
}

#[inline(always)]
fn take_initial_copy_aspect<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    depth: bool, aspect: vk::ImageAspectFlags,
) -> vk::ImageAspectFlags {
    let aspect = decide_initial_copy_aspect(evaluation, depth, aspect);
    rdna::consume_decision!(P, evaluation, "image.fill.copy_aspect.consume", aspect)
}

#[inline(always)]
fn initial_copy_aspect<D: ImageDiagnostics>(diag: &D, depth: bool, aspect: vk::ImageAspectFlags) -> vk::ImageAspectFlags {
    if D::WHAT_IF && (depth || aspect == vk::ImageAspectFlags::COLOR) {
        w::with_image_evaluation(diag, INITIAL_VALUE, INITIAL_VALUE.prerequisite,
            |evaluation| take_initial_copy_aspect(evaluation, depth, aspect),
            || take_initial_copy_aspect(&mut Evaluation::<SealOff>::off(), depth, aspect))
    } else {
        take_initial_copy_aspect(&mut Evaluation::<SealOff>::off(), depth, aspect)
    }
}

#[inline(always)]
fn decide_device_depth_range<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, unrestricted: bool) -> bool {
    if unrestricted {
        rdna::decide!(P, evaluation, "image.seal.create.device.depth.range.unrestricted", true)
    } else {
        rdna::decide!(P, evaluation, "image.seal.create.device.depth.range.uninspected", false)
    }
}

#[inline(always)]
fn take_device_depth_range<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, unrestricted: bool) -> bool {
    let result = decide_device_depth_range(evaluation, unrestricted);
    rdna::consume_decision!(P, evaluation, "image.seal.create.device.depth.range.consume", result)
}

const OUTSIDE_MIP_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::fill", check: "image.create.outside_mips",
    part: "0", prerequisite: "view narrower than layout and not fully covered", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_outside_mip<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, mip: u32, view: (u32, u32), uploaded: Option<(u32, u32)>) -> bool {
    if mip_outside(mip, view, uploaded) {
        rdna::decide!(P, evaluation, "image.seal.create.outside.mip.outside", true)
    } else {
        rdna::decide!(P, evaluation, "image.seal.create.outside.mip.covered", false)
    }
}

#[inline(always)]
fn take_outside_mip<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, mip: u32, view: (u32, u32), uploaded: Option<(u32, u32)>) -> bool {
    let result = decide_outside_mip(evaluation, mip, view, uploaded);
    rdna::consume_decision!(P, evaluation, "image.seal.create.outside.mip.consume", result)
}

const COMPLETE_COLOR_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::fill", check: "image.create.partial_value_exclusions",
    part: "0", prerequisite: "PS5 layer/residency and Vulkan copied regions", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_color_cell<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, plan: &Plan, mask: Option<&sparse::units::LevelMask>, region: &Region) -> bool {
    if region.width == (plan.width >> region.mip).max(1) && region.height == (plan.height >> region.mip).max(1)
        && region.depth == (plan.depth >> region.mip).max(1)
        && mask.is_none_or(|mask| mask.resident(region.layer, region.mip)) {
        rdna::decide!(P, evaluation, "image.seal.create.color.cell.complete", true)
    } else {
        rdna::decide!(P, evaluation, "image.seal.create.color.cell.incomplete", false)
    }
}

#[inline(always)]
fn take_color_cell<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, plan: &Plan, mask: Option<&sparse::units::LevelMask>, region: &Region) -> bool {
    let result = decide_color_cell(evaluation, plan, mask, region);
    rdna::consume_decision!(P, evaluation, "image.seal.create.color.cell.consume", result)
}

const START_PATTERN_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::fill", check: "image.create.start_pattern",
    part: "0", prerequisite: "unproved cells after uploads", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_start_pattern<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, format: vk::Format, whole: bool, outside: bool, stencil_open: bool) -> Option<HolePattern> {
    match start_pattern(format, whole, outside, stencil_open) {
        Some(pattern) => rdna::decide!(P, evaluation, "image.seal.create.start.pattern.pattern", Some(pattern)),
        None => rdna::decide!(P, evaluation, "image.seal.create.start.pattern.none", None),
    }
}

#[inline(always)]
fn take_start_pattern<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, format: vk::Format, whole: bool, outside: bool, stencil_open: bool) -> Option<HolePattern> {
    let result = decide_start_pattern(evaluation, format, whole, outside, stencil_open);
    rdna::consume_decision!(P, evaluation, "image.seal.create.start.pattern.consume", result)
}

const CLEAR_QUEUE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::fill", check: "image.create.clear_queue",
    part: "0", prerequisite: "depth hole-pattern clear", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_clear_queue<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, graphics: bool) -> bool {
    if graphics {
        rdna::decide!(P, evaluation, "image.seal.create.clear.queue.offered", true)
    } else {
        rdna::decide!(P, evaluation, "image.seal.create.clear.queue.unsupported", false)
    }
}

#[inline(always)]
fn take_clear_queue<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, graphics: bool) -> bool {
    let result = decide_clear_queue(evaluation, graphics);
    rdna::consume_decision!(P, evaluation, "image.seal.create.clear.queue.consume", result)
}

const COLOR_PATTERN_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::fill", check: "image.create.color_pattern_value",
    part: "0", prerequisite: "float or integer hole pattern", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_clear_color<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, pattern: HolePattern) -> Option<vk::ClearColorValue> {
    match pattern {
        HolePattern::ColorInt => rdna::decide!(P, evaluation, "image.seal.create.clear.color.uint", pattern.color_value()),
        HolePattern::ColorFloat => rdna::decide!(P, evaluation, "image.seal.create.clear.color.float", pattern.color_value()),
        _ => None,
    }
}

#[inline(always)]
fn take_clear_color<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, pattern: HolePattern) -> Option<vk::ClearColorValue> {
    let result = decide_clear_color(evaluation, pattern);
    rdna::consume_decision!(P, evaluation, "image.seal.create.clear.color.consume", result)
}

const COMPRESSED_PATTERN_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::fill", check: "image.create.compressed_pattern",
    part: "0", prerequisite: "block-compressed fill", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_compressed_pattern<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, format: vk::Format) -> Result<u32, &'static str> {
    match format_table::color(format).filter(|f| f.compressed()) {
        Some(format) => rdna::decide!(P, evaluation, "image.seal.create.compressed.pattern.compressed", Ok(format.block.bytes)),
        None => Err(name::IMAGE_GUEST_FORMAT),
    }
}

#[inline(always)]
fn take_compressed_pattern<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, format: vk::Format) -> Result<u32, &'static str> {
    let result = decide_compressed_pattern(evaluation, format);
    rdna::consume_decision!(P, evaluation, "image.seal.create.compressed.pattern.consume", result)
}

const MSAA_OFFER_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::fill_msaa", check: "image.fill.msaa",
    part: "0", prerequisite: "MSAA contents offer", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_contents_offer<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, result: Result<(), &'static str>) -> Result<(), &'static str> {
    match result {
        Ok(()) => rdna::decide!(P, evaluation, "image.seal.create.contents.offer.offered", Ok(())),
        Err(why) => rdna::decide!(P, evaluation, "image.seal.create.contents.offer.refused", Err(why)),
    }
}

#[inline(always)]
fn take_contents_offer<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, result: Result<(), &'static str>) -> Result<(), &'static str> {
    let result = decide_contents_offer(evaluation, result);
    rdna::consume_decision!(P, evaluation, "image.seal.create.contents.offer.consume", result)
}

const MSAA_UTILITY_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::fill_msaa", check: "image.fill.msaa",
    part: "2", prerequisite: "contents offer and fragment layout", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_msaa_utility<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, layout: &'a NativeLayout,
    available: impl FnOnce() -> bool,
) -> Result<&'a detile::MsaaLayout, &'static str> {
    match layout.msaa.as_deref() {
        Some(ms) if available() => rdna::decide!(P, evaluation, "image.seal.create.msaa.utility.offered", Ok(ms)),
        Some(_) => rdna::decide!(P, evaluation, "image.seal.create.msaa.utility.unavailable", Err(name::IMAGE_MSAA_STORAGE)),
        None => rdna::decide!(P, evaluation, "image.seal.create.msaa.utility.missing_layout", Err(name::IMAGE_MSAA_STORAGE)),
    }
}

#[inline(always)]
fn take_msaa_utility<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, layout: &'a NativeLayout,
    available: impl FnOnce() -> bool,
) -> Result<&'a detile::MsaaLayout, &'static str> {
    let result = decide_msaa_utility(evaluation, layout, available);
    rdna::consume_decision!(P, evaluation, "image.seal.create.msaa.utility.consume", result)
}

const MSAA_PATTERN_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::fill_msaa", check: "image.create.msaa_pattern",
    part: "0", prerequisite: "partial and uncompressed image", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_msaa_pattern<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, whole: bool, format: vk::Format) -> bool {
    if !whole && !is_compressed(format) {
        rdna::decide!(P, evaluation, "image.seal.create.msaa.pattern.needed", true)
    } else {
        rdna::decide!(P, evaluation, "image.seal.create.msaa.pattern.unneeded", false)
    }
}

#[inline(always)]
fn take_msaa_pattern<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, whole: bool, format: vk::Format) -> bool {
    let result = decide_msaa_pattern(evaluation, whole, format);
    rdna::consume_decision!(P, evaluation, "image.seal.create.msaa.pattern.consume", result)
}

const CREATE_USAGE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/createinfo.rs::observe_request_with", check: "image.create.usage",
    part: "0", prerequisite: "known create usage (also after rejected mandatory cube)", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_usage_spec<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, spec: CreateSpec, refusal: Option<&'static str>,
) -> Result<CreateSpec, &'static str> {
    // VkFormatProperties::optimalTilingFeatures is the offer that constrains
    // the usage in the VkImageCreateInfo actually used below.
    match refusal {
        Some(why) => rdna::decide!(P, evaluation, "image.create.usage.refused", Err(why)),
        None => rdna::decide!(P, evaluation, "image.create.usage.accepted", Ok(spec)),
    }
}

#[inline(always)]
fn take_usage_spec<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, spec: CreateSpec, refusal: Option<&'static str>,
) -> Result<CreateSpec, &'static str> {
    let spec = decide_usage_spec(evaluation, spec, refusal);
    rdna::consume_decision!(P, evaluation, "image.create.usage.consume", spec)
}

#[inline(always)]
fn create_usage(
    diag: &impl ImageDiagnostics, spec: CreateSpec, features: vk::FormatFeatureFlags,
) -> Result<CreateSpec, &'static str> {
    let refusal = w::with_image_evaluation(diag, FORMAT_USAGE_ROW, FORMAT_USAGE_ROW.prerequisite,
        |evaluation| take_format_usage(evaluation, spec.usage, features),
        || take_format_usage(&mut Evaluation::<SealOff>::off(), spec.usage, features));
    diag.what_if(|v| v.check(w::CREATE_USAGE, 0, Outcome::Exact(refusal.is_none()), Some(u64::from(spec.usage.as_raw())), refusal));
    w::with_image_evaluation(diag, CREATE_USAGE_ROW, CREATE_USAGE_ROW.prerequisite,
        |evaluation| take_usage_spec(evaluation, spec, refusal),
        || take_usage_spec(&mut Evaluation::<SealOff>::off(), spec, refusal))
}

const FORMAT_USAGE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::observe_create_request", check: "image.create.format_offer",
    part: "0", prerequisite: "matching optimal-tiling features queried or cached in run-all", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_format_usage<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, usage: vk::ImageUsageFlags, features: vk::FormatFeatureFlags) -> Option<&'static str> {
    match crate::gpu::offer::Offer::image_usage_refusal(usage, features) {
        None => rdna::decide!(P, evaluation, "image.seal.create.format.usage.offered", None),
        Some(why) => rdna::decide!(P, evaluation, "image.seal.create.format.usage.refused", Some(why)),
    }
}

#[inline(always)]
fn take_format_usage<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, usage: vk::ImageUsageFlags, features: vk::FormatFeatureFlags) -> Option<&'static str> {
    let result = decide_format_usage(evaluation, usage, features);
    rdna::consume_decision!(P, evaluation, "image.seal.create.format.usage.consume", result)
}

type HostStage = (vk::Buffer, vk::DeviceMemory, *mut u8);

#[inline(always)]
fn allocate_host_stage<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    device: &crate::gpu::vk::Ctx, bytes: u64, usage: vk::BufferUsageFlags,
) -> Result<HostStage, String> {
    match device.host_buffer(bytes, usage) {
        Ok(stage) => rdna::decide!(P, evaluation, "image.stage.host.allocated", Ok(stage)),
        Err(error) => rdna::decide!(P, evaluation, "image.stage.host.failed", Err(error)),
    }
}

#[inline(always)]
fn consume_host_stage<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    device: &crate::gpu::vk::Ctx, bytes: u64, usage: vk::BufferUsageFlags,
) -> Result<HostStage, String> {
    let stage = allocate_host_stage(evaluation, device, bytes, usage);
    rdna::consume_decision!(P, evaluation, "image.stage.host.consume", stage)
}

#[inline(always)]
fn host_stage<D: ImageDiagnostics>(diag: &D, device: &crate::gpu::vk::Ctx, bytes: usize,
    usage: vk::BufferUsageFlags, multisampled: bool,
) -> Result<HostStage, &'static str> {
    let row = if multisampled { w::MSAA_HOST_STAGING_ROW } else { w::HOST_STAGING_ROW };
    w::with_image_evaluation(diag, row, row.prerequisite,
        |evaluation| consume_host_stage(evaluation, device, bytes as u64, usage),
        || consume_host_stage(&mut Evaluation::<SealOff>::off(), device, bytes as u64, usage))
        .map_err(|e| {
            crate::warn!("native images: staging {} bytes: {e}", bytes);
            name::IMAGE_UPLOAD
        })
}

#[inline(always)]
fn create_image_on_device<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    device: &crate::gpu::vk::Ctx, info: &vk::ImageCreateInfo<'_>,
) -> Result<vk::Image, vk::Result> {
    // Vulkan vkCreateImage returns a VkImage only for VK_SUCCESS.
    let call = || unsafe { device.device.create_image(info, None).map_err(vk_lost("vkCreateImage")) };
    #[cfg(test)]
    let call = || crate::gpu::vk::test_failure::take(crate::gpu::vk::test_failure::Call::CreateImage)
        .map_or_else(call, Err);
    match call() {
        Ok(image) => rdna::decide!(P, evaluation, "image.create.vulkan.created", Ok(image)),
        Err(why) => rdna::decide!(P, evaluation, "image.create.vulkan.failed", Err(why)),
    }
}

#[inline(always)]
fn take_created_image<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    device: &crate::gpu::vk::Ctx, info: &vk::ImageCreateInfo<'_>,
) -> Result<vk::Image, vk::Result> {
    let result = create_image_on_device(evaluation, device, info);
    rdna::consume_decision!(P, evaluation, "image.create.vulkan.consume", result)
}

fn color_pattern<D: ImageDiagnostics>(diag: &D, pattern: HolePattern, base: u64) -> Option<vk::ClearColorValue> {
    // VkClearColorValue chooses float32/uint32 here according to the format's numeric representation.
    // The native pattern has two forms, with the same four components in each.
    let value = w::with_image_evaluation(diag, COLOR_PATTERN_ROW, COLOR_PATTERN_ROW.prerequisite,
            |evaluation| take_clear_color(evaluation, pattern),
            || take_clear_color(&mut Evaluation::<SealOff>::off(), pattern));
    diag.what_if(|v| wi::partition(v, CreateProof(()), wi::COLOR_PATTERN_VALUE, 0, "native_uncompressed_color_clear",
        "unsigned_integer_format", "float_or_normalized_format",
        matches!(pattern, HolePattern::ColorInt), Some(base)));
    value
}

fn compressed_pattern<D: ImageDiagnostics>(diag: &D, format: vk::Format) -> Result<u32, &'static str> {
    // Vulkan Formats: compressed texel blocks have an implementation-independent format-defined byte size.
    let block = w::with_image_evaluation(diag, COMPRESSED_PATTERN_ROW, COMPRESSED_PATTERN_ROW.prerequisite,
            |evaluation| take_compressed_pattern(evaluation, format),
            || take_compressed_pattern(&mut Evaluation::<SealOff>::off(), format));
    diag.what_if(|v| wi::partition(v, CreateProof(()), wi::COMPRESSED_PATTERN, 0, "native_color_format_table",
        "supported_block_compressed_format", "other_or_unsupported_format",
        block.is_ok(), block.as_ref().ok().map(|&bytes| u64::from(bytes))));
    block
}

fn complete_color_region<D: ImageDiagnostics>(diag: &D, p: &Plan, mask: Option<&sparse::units::LevelMask>, r: &Region) -> bool {
    let complete = w::with_image_evaluation(diag, COMPLETE_COLOR_ROW, COMPLETE_COLOR_ROW.prerequisite,
            |evaluation| take_color_cell(evaluation, p, mask, r),
            || take_color_cell(&mut Evaluation::<SealOff>::off(), p, mask, r));
    diag.what_if(|v| wi::partition(v, CreateProof(()), wi::PARTIAL_VALUE_EXCLUSIONS, 0, "copied_cell",
        "whole_mip_extent&&resident", "partial_extent||nonresident", complete,
        Some((u64::from(r.layer) << 32) | u64::from(r.mip))));
    complete
}

fn mip_outside(mip: u32, view: (u32, u32), uploaded: Option<(u32, u32)>) -> bool {
    (mip < view.0 || mip > view.1) && uploaded.is_none_or(|(a, b)| mip < a || mip > b)
}

fn outside_mip<D: ImageDiagnostics>(diag: &D, mip: u32, view: (u32, u32), uploaded: Option<(u32, u32)>) -> bool {
    // AMD RDNA2 ISA table 45, BASE_LEVEL and LAST_LEVEL. Both ends are inclusive.
    let outside = w::with_image_evaluation(diag, OUTSIDE_MIP_ROW, OUTSIDE_MIP_ROW.prerequisite,
            |evaluation| take_outside_mip(evaluation, mip, view, uploaded),
            || take_outside_mip(&mut Evaluation::<SealOff>::off(), mip, view, uploaded));
    diag.what_if(|v| wi::partition(v, CreateProof(()), wi::OUTSIDE_MIPS, 0, "layout_mip,BASE_LEVEL,LAST_LEVEL,uploaded_interval",
        "mip_outside_view&&mip_outside_upload", "mip_in_view||mip_in_upload", outside, Some(u64::from(mip))));
    outside
}

fn select_start_pattern<D: ImageDiagnostics>(diag: &D, format: vk::Format, whole: bool, outside: bool,
    outside_if_proven: impl FnOnce() -> bool, stencil_open: bool, graphics: impl FnOnce() -> bool, base: u64,
) -> (Option<HolePattern>, bool) {
    let pattern = w::with_image_evaluation(diag, START_PATTERN_ROW, START_PATTERN_ROW.prerequisite,
            |evaluation| take_start_pattern(evaluation, format, whole, outside, stencil_open),
            || take_start_pattern(&mut Evaluation::<SealOff>::off(), format, whole, outside, stencil_open));
    let depth_clear = matches!(pattern, Some(HolePattern::Depth { .. }));
    let queue_ok = !depth_clear || {
        let offered = graphics();
        w::with_image_evaluation(diag, CLEAR_QUEUE_ROW, CLEAR_QUEUE_ROW.prerequisite,
            |evaluation| take_clear_queue(evaluation, offered),
            || take_clear_queue(&mut Evaluation::<SealOff>::off(), offered))
    };
    diag.what_if(|v| {
        // Vary only source proof. Independent view and stencil inputs stay fixed.
        let shadow = start_pattern(format, true, outside_if_proven(), stencil_open);
        wi::assumed(v, CreateProof(()), wi::START_PATTERN, 0, "source_cells_proven", shadow.is_some(), Some(base), None);
        if depth_clear {
            // Vulkan Clear Commands: the command pool "must support VK_QUEUE_GRAPHICS_BIT".
            wi::assumed(v, CreateProof(()), wi::CLEAR_QUEUE, 0, "depth_pattern_needed", queue_ok, Some(base), None);
        } else {
            wi::na(v, &[wi::CLEAR_QUEUE], "no_depth_clear");
        }
    });
    (pattern, queue_ok)
}

fn msaa_source_layout<'a, D: ImageDiagnostics>(diag: &D, p: &'a Plan, layout: &'a NativeLayout,
    contents: Result<(), &'static str>,
) -> Result<&'a detile::MsaaLayout, &'static str> {
    let contents = w::with_image_evaluation(diag, MSAA_OFFER_ROW, MSAA_OFFER_ROW.prerequisite,
            |evaluation| take_contents_offer(evaluation, contents),
            || take_contents_offer(&mut Evaluation::<SealOff>::off(), contents));
    let source = contents.and_then(|()| w::with_image_evaluation(diag, MSAA_UTILITY_ROW, MSAA_UTILITY_ROW.prerequisite,
            |evaluation| take_msaa_utility(evaluation, layout, msaaroute::contents_kernels),
            || take_msaa_utility(&mut Evaluation::<SealOff>::off(), layout, msaaroute::contents_kernels)));
    diag.what_if(|v| wi::assumed(v, CreateProof(()), wi::MSAA_START_HOLE, 0, "msaa_source_bytes_proven",
        source.is_ok(), Some(p.base), source.as_ref().err().copied()));
    source
}

#[inline(always)]
pub(super) fn source_voided<D: ImageDiagnostics>(images: &NativeImages<D>, io: &Io<'_>, p: &Plan, layout: &NativeLayout,
    row: rdna::seal::RowKey<'static>,
) -> bool {
    let range = GuestRange { base: p.base, len: layout.slice_size.saturating_mul(u64::from(p.layers)) };
    w::with_image_writer(&images.contents.ledger.diagnostics, Some(&*io.rec), row, range,
        ReadVersion::Ordered(Resource::Buffer), |evaluation| match evaluation {
            Some(evaluation) => images.take_voided_source(evaluation, io.arena, range),
            None => images.take_voided_source(&mut Evaluation::<SealOff>::off(), io.arena, range),
        })
}

fn msaa_pattern<D: ImageDiagnostics>(diag: &D, whole: bool, format: vk::Format, base: u64) -> bool {
    let needed = w::with_image_evaluation(diag, MSAA_PATTERN_ROW, MSAA_PATTERN_ROW.prerequisite,
            |evaluation| take_msaa_pattern(evaluation, whole, format),
            || take_msaa_pattern(&mut Evaluation::<SealOff>::off(), whole, format));
    diag.what_if(|v| wi::partition(v, CreateProof(()), wi::MSAA_PATTERN, 0, "coverage,format_class",
        "missing_cells&&uncompressed", "all_cells_covered||compressed", needed, Some(base)));
    needed
}

pub(in crate::gpu::native_frame::images) const TARGET_CREATE_ATTEMPT_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifdraw", owner: "images/target_spec.rs::observe_target_bind", check: "draw.target.create_attempt",
    part: "slot or 8", prerequisite: "target requires allocation and binding",
};

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The families a new image is `CONCURRENT` over (`imagelife::sharing_families`; None: `EXCLUSIVE`), counted as made (`imagelife::note_made`).
    /// The live engine runs its compute queues on a family of their own where the device has one: an image used by queues of more than one
    /// family is `CONCURRENT` over exactly those families; the replay's one queue keeps `EXCLUSIVE`. Once for each image made.
    pub(super) fn sharing_for_new_image(&self) -> Option<Vec<u32>> {
        let c = ctx();
        let mut families = vec![c.queue_family];
        families.extend(c.compute.as_ref().map(|k| k.family));
        let sharing = super::imagelife::sharing_families(self.retirement.live_retire, &families);
        super::imagelife::note_made(&sharing);
        sharing
    }

    /// The Vulkan image of `spec` and its device-local memory (from a block, or an allocation of its own where the device requires one,
    /// `memplace`), with nothing in it. `srgb_pair`: the image is made viewable as that format (Vulkan: `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT`
    /// and a `VkImageFormatListCreateInfo` naming exactly the format and its twin, which lets the driver keep the image compressed); None:
    /// a plain image, no flag and no list. `sharing`: `sharing_for_new_image`'s answer. Cost: one image creation and one binding.
    pub(super) fn make_image(&mut self, spec: &createinfo::CreateSpec, srgb_pair: Option<vk::Format>, sharing: &Option<Vec<u32>>) -> Result<(vk::Image, vk::DeviceMemory), &'static str> {
        self.make_image_with(spec, srgb_pair, sharing, |_, _, _| {})
    }

    #[inline(always)]
    fn make_image_with(&mut self, spec: &createinfo::CreateSpec, srgb_pair: Option<vk::Format>,
        sharing: &Option<Vec<u32>>, failure: impl FnMut(&mut D, CreateStage, vk::Image),
    ) -> Result<(vk::Image, vk::DeviceMemory), &'static str> {
        self.admit_image_allocation(&mut Evaluation::off(), spec, srgb_pair, sharing, failure)
    }

    #[inline(always)]
    fn admit_image_allocation<P: EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>, spec: &createinfo::CreateSpec,
        srgb_pair: Option<vk::Format>, sharing: &Option<Vec<u32>>, failure: impl FnMut(&mut D, CreateStage, vk::Image),
    ) -> Result<(vk::Image, vk::DeviceMemory), &'static str> {
        let placed = self.make_image_predicate(evaluation, spec, srgb_pair, sharing, failure);
        rdna::consume_decision!(P, evaluation, "draw.target.create_attempt.consume", placed)
    }

    fn make_image_predicate<P: EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>, spec: &createinfo::CreateSpec, srgb_pair: Option<vk::Format>, sharing: &Option<Vec<u32>>,
        mut failure: impl FnMut(&mut D, CreateStage, vk::Image)) -> Result<(vk::Image, vk::DeviceMemory), &'static str> {
        let c = self.device();
        let srgb_pair = w::with_image_evaluation(&self.contents.ledger.diagnostics, FORMAT_LIST_ROW, FORMAT_LIST_ROW.prerequisite,
            |evaluation| take_format_list(evaluation, srgb_pair),
            || take_format_list(&mut Evaluation::<SealOff>::off(), srgb_pair));
        let class_list = storage_class_list(spec, srgb_pair);
        let pair_formats = [spec.format, srgb_pair.unwrap_or(spec.format)];
        let view_formats = class_list.as_ref().map_or(&pair_formats[..], |list| &list[..]);
        let mut format_list = vk::ImageFormatListCreateInfo::default().view_formats(view_formats);
        let ci = spec.info();
        let ci = if srgb_pair.is_some() || class_list.is_some() { ci.flags(spec.flags | vk::ImageCreateFlags::MUTABLE_FORMAT) } else { ci };
        let ci = match w::with_image_evaluation(&self.contents.ledger.diagnostics, SHARING_ROW, SHARING_ROW.prerequisite,
            |evaluation| take_sharing(evaluation, sharing.as_deref()),
            || take_sharing(&mut Evaluation::<SealOff>::off(), sharing.as_deref())) {
            Some(f) => ci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(f),
            None => ci,
        };
        let ci = if srgb_pair.is_some() || (class_list.is_some() && crate::gpu::vk::image_format_list()) {
            ci.push_next(&mut format_list)
        } else {
            ci
        };
        let image = w::with_image_evaluation(&self.contents.ledger.diagnostics, w::CREATE_IMAGE_ROW,
            "legal Vulkan create info", |evaluation| take_created_image(evaluation, c, &ci),
            || take_created_image(&mut Evaluation::<SealOff>::off(), c, &ci));
        self.contents.ledger.diagnostics.what_if(|v| {
            create_info_stand_ins(v, spec.format, srgb_pair, sharing.as_deref(), c.queue_family_properties.len());
            v.check(w::CREATE_CALL, 0, Outcome::Exact(image.is_ok()), None, None);
            if image.is_err() {
                wi::blocked(v, wi::PLACEMENT_RULES, "vkCreateImage_success");
                for rule in [w::CREATE_MEMORY, w::CREATE_BIND] {
                    v.check(rule, 0, Outcome::Unresolved("vkCreateImage_success"), None, None);
                }
            }
        });
        let image = match image {
            Ok(image) => image,
            Err(why) => {
                crate::warn!("native images: vkCreateImage {:?} {}x{} lv{} x{}: {why}", spec.format, spec.extent.width, spec.extent.height, spec.mip_levels, spec.array_layers);
                failure(&mut self.contents.ledger.diagnostics, CreateStage::Image, vk::Image::null());
                return rdna::decide!(P, evaluation, "draw.target.create_attempt.image_refused", Err(failure_name(CreateStage::Image)));
            }
        };
        let diagnostics = &mut self.contents.ledger.diagnostics;
        match self.active.placer.bind_on_with(c, image, diagnostics, |diagnostics, stage, pass| {
            diagnostics.what_if(|v| {
                let rule = if stage == CreateStage::Memory { w::CREATE_MEMORY } else { w::CREATE_BIND };
                v.check(rule, 0, Outcome::Exact(pass), None, None);
                if !pass && stage == CreateStage::Memory {
                    v.check(w::CREATE_BIND, 0, Outcome::Unresolved("image_placement"), None, None);
                }
            });
            if !pass { failure(diagnostics, stage, image); }
        }) {
            Ok(memory) => rdna::decide!(P, evaluation, "draw.target.create_attempt.bound", Ok((image, memory))),
            Err(why) => {
                crate::warn!("native images: image memory: {why}");
                unsafe { bindless::destroy_owned_image(&c.device, image) };
                rdna::decide!(P, evaluation, "draw.target.create_attempt.placement_refused", Err(failure_name(CreateStage::Memory)))
            }
        }
    }
}

pub(super) fn storage_class_list(spec: &createinfo::CreateSpec, srgb_pair: Option<vk::Format>) -> Option<[vk::Format; 3]> {
    if spec.image_type != vk::ImageType::TYPE_2D {
        return None;
    }
    createinfo::storage_class_formats(spec.format, spec.samples, spec.usage, srgb_pair)
}

#[cfg(test)]
#[test]
fn n23int5_class_list_only_applies_to_single_sample_2d_r32_storage() {
    let spec = createinfo::CreateSpec {
        flags: vk::ImageCreateFlags::empty(),
        image_type: vk::ImageType::TYPE_2D,
        format: vk::Format::R32_SFLOAT,
        extent: vk::Extent3D { width: 16, height: 16, depth: 1 },
        mip_levels: 1,
        array_layers: 1,
        samples: vk::SampleCountFlags::TYPE_1,
        tiling: vk::ImageTiling::OPTIMAL,
        usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
        initial_layout: vk::ImageLayout::UNDEFINED,
        cube_ok: false,
    };
    let expected = Some([vk::Format::R32_SFLOAT, vk::Format::R32_UINT, vk::Format::R32_SINT]);
    for format in expected.unwrap() {
        assert_eq!(storage_class_list(&createinfo::CreateSpec { format, ..spec }, None), expected);
    }
    for image_type in [vk::ImageType::TYPE_1D, vk::ImageType::TYPE_3D] {
        assert_eq!(storage_class_list(&createinfo::CreateSpec { image_type, ..spec }, None), None);
    }
    assert_eq!(storage_class_list(&createinfo::CreateSpec { samples: vk::SampleCountFlags::TYPE_4, ..spec }, None), None);
    assert_eq!(storage_class_list(&createinfo::CreateSpec { usage: vk::ImageUsageFlags::SAMPLED, ..spec }, None), None);
    let rgba = createinfo::CreateSpec { format: vk::Format::R8G8B8A8_UNORM, ..spec };
    assert_eq!(storage_class_list(&rgba, Some(vk::Format::R8G8B8A8_SRGB)), None);
    assert_eq!(storage_class_list(&rgba, None), None);
}

// A single live R16 source of a possible D16 comparison. Sample before sparse
// allocation, inside fill and after recording. A later bind cannot supply this.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InitialCopy { None, Host, Saved, Device }

enum InitialClear {
    None,
    Arena(u8),
    Other,
}

struct SnapshotUpload {
    before: u64,
    during: Option<u64>,
    source: InitialCopy,
}

impl SnapshotUpload {
    fn begin(p: &Plan, live: bool) -> Option<Self> {
        if !live || p.made != Made::Texture || p.format != vk::Format::R16_UNORM
            || (p.levels, p.layers, p.samples, p.depth, p.skip_layers) != (1, 1, 1, 1, 0)
            || p.volume || p.depth_layout.is_some() || p.start_hole.is_some() || p.dcc_clear.is_some() || p.dcc_saved
        {
            return None;
        }
        Some(Self { before: crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire),
            during: None, source: InitialCopy::None })
    }

    fn generation(&self, after: u64, clean: bool) -> Option<u64> {
        (clean && self.source == InitialCopy::Host && self.during == Some(self.before)
            && self.before == after).then_some(self.before)
    }
}

/// What `fill` recorded of a new image's first contents, for its image home (`stagingretire::GuestUpload`).
#[derive(Default)]
struct GuestFill {
    host_whole: bool,
}

/// The sources `fill` used for an image's first contents.
#[derive(Clone, Copy, Default)]
struct HostFillFacts {
    depth: bool,
    /// Every layer was read (`done` holds them all).
    whole: bool,
    /// A sparse image's mask, or the dense route's zero bytes under non-resident spans.
    sparse: bool,
    start_hole: bool,
    /// The old core's saved texels (`first_upload_range`).
    saved: bool,
    /// Device copies or device-detiled layers of memory recorded work wrote.
    device: bool,
    /// Layers read as the device's value for a non-resident region.
    device_value: bool,
    pattern: bool,
    named: bool,
    /// Levels outside the view interval, never read.
    outside: bool,
    stencil: bool,
    regions: usize,
}

/// Whether the image's first contents are host copies of the arena's guest bytes alone, over every layer and level.
fn host_whole_fill(f: HostFillFacts) -> bool {
    f.whole && f.regions > 0 && !f.depth && !f.sparse && !f.start_hole && !f.saved && !f.device && !f.device_value && !f.pattern
        && !f.named && !f.outside && !f.stencil
}

/// Whether the texture `e` made by plan `p` holds nothing but its first upload, over every (level, layer) (`cells`, the cells the copy regions
/// covered whole): one colour sample, no stencil, DCC, sparse or dense route, hole, carry or deferred name.
fn guest_whole(p: &Plan, e: &Entry, cells: &[(u32, u32)]) -> bool {
    p.made == Made::Texture && p.samples == 1 && p.skip_layers == 0 && p.depth_layout.is_none() && p.start_hole.is_none()
        && p.dcc_clear.is_none() && !p.dcc_saved && e.aspect == vk::ImageAspectFlags::COLOR && e.stencil.is_none()
        && e.sparse.is_none() && e.dense.is_none() && !e.created_holes && !e.incomplete && !e.saved_gpu && !e.metadata
        && e.device_value.is_empty() && e.deferred.is_empty() && e.pending.is_empty() && e.levels > 0 && e.layers > 0
        && e.filled == (0, e.levels - 1)
        && (0..e.levels).all(|l| (0..e.layers).all(|y| cells.contains(&(l, y))))
}

impl<D: ImageDiagnostics> NativeImages<D> {
    // A whole color cell alone is insufficient. Strict nonresident zero also
    // initializes a cell, and a pending device write is a different source.
    fn snapshot_upload_map(&self, arena: &dyn Arena, p: &Plan, entry: &Entry, uploaded: &[(u32, u32)],
        upload: SnapshotUpload) -> Option<u64> {
        let (base, len) = entry.range?;
        let range = GuestRange { base, len };
        let end = base.checked_add(len)?;
        let resident = match (entry.sparse, &entry.dense) {
            (Some(id), None) => self.sparse.record(id).is_some_and(|rec| rec.image == entry.image
                && !rec.units.is_empty() && rec.mask.resident(0, 0) && rec.resident_count() == rec.units.len()),
            (None, Some(d)) => d.base == base && d.slice == len && d.layers == 1 && d.spans.is_empty(),
            _ => return None,
        };
        let ledger = &self.contents.ledger;
        let k = (base, 0, 0);
        let clean = resident && base == p.base && len > 0 && entry.slice == Some(len)
            && uploaded == [(0, 0)] && !entry.created_holes && !entry.incomplete && !entry.saved_gpu
            && entry.device_value.is_empty() && entry.deferred.is_empty() && entry.pending.is_empty()
            && !self.active.surfaces.contains_key(&base) && !ledger.recorded.contains(&k)
            && !ledger.refused.contains(&k) && !ledger.dropped.contains(&k) && !ledger.named.contains(&base)
            && self.sparse.pending.as_ref().is_some_and(|pending| !pending.waiting())
            && arena.save_hole(range).is_none() && !arena.unordered_sparse_map(range, false)
            && !arena.gpu_written(range) && !arena.non_resident(range) && arena.non_resident_spans(range).is_empty()
            && crate::mem::mapped(base, len);
        let after = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
        let since = upload.generation(after, clean);
        if ledger.traces_snapshot(base) {
            use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
            static COUNT: AtomicUsize = AtomicUsize::new(0);
            if COUNT.fetch_add(1, Relaxed) < 8 {
                let backing = crate::mem::direct_backing_runs(after, &[(base, end)])
                    .map(|runs| (runs.len(), runs.first().copied()));
                crate::info!("NFRAME LIVE snapshot_upload base={base:#x} cmd={} len={len:#x} source={:?} resident={resident} clean={clean} before={} during={:?} after={after} since={since:?} backing={backing:?}",
                    super::compute::cmd_name(ledger.cmd), upload.source, upload.before, upload.during);
            }
        }
        since
    }

    /// Makes the image and fills it: clear and upload recorded through `io.rec`, holes named through `io.holes`.
    pub(super) fn create(&mut self, io: &mut Io<'_>, p: Plan) -> Result<(), &'static str> {
        self.create_with_target::<false>(io, p, None)
    }

    pub(super) fn create_with_target<const MARK: bool>(&mut self, io: &mut Io<'_>, p: Plan, target: Option<(u8, &mut Visit<'_>)>) -> Result<(), &'static str> {
        let mut upload = SnapshotUpload::begin(&p, self.contents.ledger.track && !D::SAVED_REPLAY && !self.stand.on);
        // The arena's content clock, taken before `fill` reads a byte: a later change only makes the image's home stale, never fresh.
        let stamp = io.arena.content_stamp();
        let mut guest = GuestFill::default();
        let (entry, clear, _, uploaded) = self.build_with_target::<MARK>(io, &p, true, target, upload.as_mut(), Some(&mut guest))?;
        let cleared = !matches!(clear, InitialClear::None);
        let whole = !cleared && guest.host_whole && guest_whole(&p, &entry, &uploaded) && entry.range.is_some_and(|(base, len)| {
            let r = GuestRange { base, len };
            !io.arena.gpu_written(r) && io.arena.save_hole(r).is_none() && !io.arena.non_resident(r)
        });
        // Keyed by the surface the entry goes in at (`surf_insert` below), the key the tie and the flip's prune look the image up by.
        self.note_guest_upload_at(p.base, entry.image, entry.range, stamp, whole);
        let since = upload.filter(|_| !cleared).and_then(|u| self.snapshot_upload_map(io.arena, &p, &entry, &uploaded, u));
        // `--compare-gimg` only (the recorder's default does nothing): the frame-start contents, before any command writes the image.
        if !entry.volume && entry.samples == 1 {
            io.rec.frame_start_snapshot(p.base, entry.image, entry.format, entry.aspect, entry.width, entry.height, entry.levels, entry.layers);
        }
        self.surf_insert(p.base, entry);
        if cleared {
            // Grow's old layers are initialized by its copy, outside this creation.
            self.contents.ledger.record_levels(p.base, 0, p.levels.saturating_sub(1), (p.skip_layers, p.layers - p.skip_layers));
        }
        let recording = io.rec.recording();
        for (level, layer) in uploaded {
            self.contents.ledger.initialize_created_cell((p.base, level, layer), since);
            self.contents.ledger.color_producer(p.base, (level, level), (layer, 1), ColorStore::Transfer { recording });
        }
        self.link_overlaps(p.base);
        if let InitialClear::Arena(byte) = clear {
            self.remember_created_arena_mirror(io.arena, p.base, byte);
        }
        Ok(())
    }

    /// [`NativeImages::create`] without taking the surface into the store: the entry, whether a recorded fill made it by a
    /// clear, and (with `name_holes` false: a `--run-all` stand-in's image) the names of the holes it was made with, which the
    /// caller notes as reasons of its command instead of naming them as holes of the frame.
    pub(super) fn build(&mut self, io: &mut Io<'_>, p: &Plan, name_holes: bool) -> Result<(Entry, bool, Vec<String>, Vec<(u32, u32)>), &'static str> {
        let (entry, clear, names, uploaded) = self.build_with_target::<false>(io, p, name_holes, None, None, None)?;
        Ok((entry, !matches!(clear, InitialClear::None), names, uploaded))
    }

    fn build_with_target<const MARK: bool>(&mut self, io: &mut Io<'_>, p: &Plan, name_holes: bool, mut target: Option<(u8, &mut Visit<'_>)>, upload: Option<&mut SnapshotUpload>,
        guest: Option<&mut GuestFill>)
        -> Result<(Entry, InitialClear, Vec<String>, Vec<(u32, u32)>), &'static str> {
        use super::super::issue::allwhy::{ImageRegion, ImageResult, ImageStage};
        let stencil = if p.stencil_hole && p.depth_layout.and_then(|d| d.stencil).is_some()
            && matches!(io.arena.save_hole_at(p.stencil_plane.map_or(0, |s| s.0)), Some(GPU_IMAGE_HOLE | "target_stencil"))
        {
            let result = depth_layout::select_saved_plane(io.arena, p, DsPlane::Stencil, &TransferCaps::default, None);
            if name_holes {
                self.observe_image_result(ImageStage::SavedPlane, &result, || Some(initial_region(p, vk::Image::null(), vk::ImageAspectFlags::STENCIL)));
            }
            result?
        } else {
            None
        };
        // A stencil-only guest has no depth plane to take saved depth from.
        let depth_priority = p.depth_layout.and_then(|d| d.depth).is_some_and(|z| {
            let range = z.range();
            self.fill_over(range.base, range.base + range.len).is_none()
        }) && p.depth_layout.is_some_and(|d| d.guest_bytes_are_texels())
            && saved_kind_ok(io.arena.save_hole_at(p.base),
            if p.made == Made::Depth { &["target_depth"] } else { &["target_contents"] });
        let saved_depth = if depth_priority {
            let result = depth_layout::select_saved_plane(io.arena, p, DsPlane::Depth, &|| self.transfer_caps(), None);
            if name_holes {
                self.observe_image_result(ImageStage::SavedPlane, &result, || Some(initial_region(p, vk::Image::null(), vk::ImageAspectFlags::DEPTH)));
            }
            result?
        } else {
            None
        };
        let start_hole = if saved_depth.is_some() { None } else { p.start_hole };
        let c = self.device();
        let store_only = std::mem::take(&mut self.active.store_only_maker);
        let aspect = create_aspects(&self.contents.ledger.diagnostics, p.format, p.samples)?;
        let depth = aspect != vk::ImageAspectFlags::COLOR;
        let caps = if depth { self.transfer_caps() } else { TransferCaps::default() };
        // The create info is a pure function of the plan and the device's offer (`createinfo.rs`): usage by the format's features, no
        // COLOR_ATTACHMENT for a volume or a block format, `CUBE_COMPATIBLE` only where the device supports the format and usage with it
        // (a cube T# that cannot have it is refused by name; a square array that only could be read as a cube is made without it, and a
        // cube view of it is refused by the same name, `view_in`), one sample, OPTIMAL, UNDEFINED.
        // A multisampled image is made with a sample count the device lists for it (`msaaimg::shape`); it is never cube compatible (Vulkan
        // VUID-VkImageCreateInfo-samples-02257: samples above one need `TYPE_2D`, one level, no `CUBE_COMPATIBLE`).
        let ms = if p.samples > 1 {
            let features = unsafe { c.instance.get_physical_device_format_properties(c.pdev, p.format) }.optimal_tiling_features;
            self.contents.ledger.diagnostics.record(|out| { out.format_features.insert(p.format.as_raw(), features); });
            let attach = features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) && !is_compressed(p.format);
            let uint = format_table::color(p.format).filter(|f| !f.compressed()).and_then(|f| msaaimg::uint_format(f.block.bytes)).is_some();
            // The attachment route (`msaaroute`): offered for a colour element of this size when the device lists the count for integer attachments.
            let attachment_route = !depth && format_table::color(p.format).is_some_and(|f| msaaroute::attachment_offered(p.samples, f.block.bytes.trailing_zeros()));
            let shape = create_msaa_shape_routed(&self.contents.ledger.diagnostics, p.samples, depth, p.locations, attach,
                c.storage_image_multisample, uint, attachment_route, |u, f| msaaimg::sample_counts(p.format, u, f));
            self.contents.ledger.diagnostics.what_if(|v| v.result(w::CREATE_MSAA, 0, &shape, Some(u64::from(p.samples))));
            Some(shape?)
        } else {
            None
        };
        // The create info of a multisampled image is the plan's shape with the usage, flags and count the device listed (`createinfo::decide_msaa`:
        // never cube compatible); every other image is made as `create_spec` decides, as before.
        let req = Request::of(p);
        let spec = match &ms {
            Some(m) => createinfo::create_msaa_spec(&self.contents.ledger.diagnostics, &req, m),
            None => self.create_spec(&req)?,
        };
        let cube_ok = spec.cube_ok;
        // A square depth image of six layers or more is made cube compatible so a cube view of it can be made later (VUID-
        // VkImageViewCreateInfo-image-01003); where the device does not offer the format and usage with the flag it is made
        // plain, as before, and the fill line names it (a cube view of it is refused `image_cube_compatible_unsupported`).
        if depth && ms.is_none() && !cube_ok && createinfo::cube_shape(req.cube, req.volume, req.depth, req.layers, req.width, req.height) {
            self.fill_line(format!("{}: {:#x} {:?} {}x{} x{} made plain", name::DEPTH_CUBE_NOT_OFFERED, p.base, p.format, p.width, p.height, p.layers));
        }
        // A colour target's volume: the device is asked once per (format, usage) whether it makes the 3D image with the colour attachment usage and
        // `2D_ARRAY_COMPATIBLE` (`createinfo::decide_volume_target`), before the sparse route or any memory is asked for.
        if req.volume && req.target && ms.is_none() {
            self.volume_target_offer(&req, spec.usage, |usage| {
                // vkGetPhysicalDeviceImageFormatProperties: "returns VK_ERROR_FORMAT_NOT_SUPPORTED if the combination of parameters is not supported".
                unsafe {
                    c.instance.get_physical_device_image_format_properties(c.pdev, req.format, vk::ImageType::TYPE_3D, vk::ImageTiling::OPTIMAL, usage,
                        vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE | (spec.flags & vk::ImageCreateFlags::TYPE_2D_VIEW_COMPATIBLE_EXT))
                        .map_err(vk_lost("vkGetPhysicalDeviceImageFormatProperties")).ok()
                }
            })?;
        }
        // The device's own limits first (`maxImageDimension2D`, `3D`, `Cube`, `maxImageArrayLayers`), by name.
        let offer = crate::gpu::offer::current();
        #[cfg(test)]
        let offer = self.active.create_offer.as_ref().or(offer);
        if let Some(o) = offer {
            let draw = if MARK { target.as_mut().map(|(part, visit)| (*part, p.base, &mut **visit)) } else { None };
            let fits = create_extent::<MARK>(&self.contents.ledger.diagnostics, &req, o, cube_ok, draw);
            self.contents.ledger.diagnostics.what_if(|v| v.check(w::CREATE_EXTENT, 0, Outcome::Exact(fits), None, None));
            if !fits {
                crate::warn!("native images: {:?} {}x{}x{} x{} layers is above the device's image limits", p.format, p.width, p.height, p.depth, p.layers);
                return Err(name::IMAGE_OVER_LIMIT);
            }
        } else {
            self.contents.ledger.diagnostics.what_if(|v| v.check(w::CREATE_EXTENT, 0, Outcome::Unresolved("device_extent_limits"), None, None));
        }
        let target_offer = if MARK {
            offer.map_or(0, |o| u64::from(o.report.limits.max_image_array_layers) << 32
                | u64::from(o.report.limits.max_image_dimension_2d))
        } else {
            0
        };
        // The format's features against the usage (`Offer::image_usage_refusal`); the spec has already left out what they lack, except the
        // sampled usage every image asks for.
        let spec = {
            let features = unsafe { c.instance.get_physical_device_format_properties(c.pdev, p.format) }.optimal_tiling_features;
            self.contents.ledger.diagnostics.record(|out| { out.format_features.insert(p.format.as_raw(), features); });
            match create_usage(&self.contents.ledger.diagnostics, spec, features) {
                // A colour target needs the format's COLOR_ATTACHMENT feature (Vulkan, `VkFormatProperties`: `optimalTilingFeatures` lists what
                // `VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT` may be used with; the spec's mandatory colour attachment formats do not include every
                // format a CB FORMAT and NUMBER_TYPE name, e.g. R8_SRGB, R8G8_SRGB and E5B9G9R9_UFLOAT_PACK32). The usage the spec was made with
                // leaves the bit out where the device does not offer it, so a bind of such a format stops here by name, whatever the device.
                Ok(spec) if !color_target_usage_offered(p.made, p.volume, spec.usage) => {
                    crate::warn!("native images: {:?} is not a colour attachment format on this device", p.format);
                    return Err(name::IMAGE_FORMAT_USAGE);
                }
                Ok(spec) => spec,
                Err(refusal) => {
                    crate::warn!("native images: {:?} lacks a feature of the usage {:?}", p.format, spec.usage);
                    debug_assert_eq!(refusal, name::IMAGE_FORMAT_USAGE);
                    return Err(name::IMAGE_FORMAT_USAGE);
                }
            }
        };
        // The image of a feedback remake (`regrow` of an entry whose `feedback` is `Asked`) takes ATTACHMENT_FEEDBACK_LOOP too (Vulkan,
        // VK_EXT_attachment_feedback_loop_layout: "VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT specifies that an image can be used as a color
        // or depth/stencil attachment with feedback loop enabled", valid with COLOR_ATTACHMENT or DEPTH_STENCIL_ATTACHMENT and SAMPLED,
        // VUID-VkRenderingAttachmentInfo-imageView-10780): a colour image of any sample count, or a one-sample depth/stencil image, a volume made as a target's image included (a 3D image has no limit of its own in the loop's rules), where
        // the device lists the usage for the shape and the sample count (one `vkGetPhysicalDeviceImageFormatProperties` call, once per image remade). Every other
        // image is made as it always was. The entry's `feedback` says whether it took it.
        let feedback_maker = std::mem::take(&mut self.active.feedback_maker);
        let spec = {
            let loop_offered = c.direct.as_ref().is_some_and(|d| d.capabilities.attachment_feedback_loop);
            let usage = createinfo::feedback_usage(spec.usage, feedback_maker && (!depth || ms.is_none()), loop_offered, spec.samples, |with| unsafe {
                c.instance.get_physical_device_image_format_properties(c.pdev, spec.format, spec.image_type, spec.tiling, with, spec.flags)
                    .map_err(vk_lost("vkGetPhysicalDeviceImageFormatProperties")).ok().map(|f| f.sample_counts)
            });
            CreateSpec { usage, ..spec }
        };
        // Be ready for a normalized read of an integer byte writer at the
        // first bind. The same exact mutable-format driver query and limits
        // as the sampler pairs apply. Sparse creation checks its own flags below.
        let srgb_pair = if depth || ms.is_some() {
            None
        } else {
            let byte = srgbpair::byte_sample_format(p.format, p.volume, p.layers, p.levels);
            let unorm = self.srgb_views.unorm_family.contains(&p.base);
            if byte.is_none() && !unorm && !self.srgb_views.srgb_family.contains(&p.base) {
                None
            } else {
                self.srgb_pair_for(p.format, spec.usage, cube_ok, p.volume, (p.width, p.height, p.layers, p.levels), unorm)
            }
        };
        // The live engine runs its compute queues on a family of their own where the device has one: an image used by queues of more than one
        // family is `CONCURRENT` over exactly those families (`imagelife::sharing_families`); the replay's one queue keeps `EXCLUSIVE`.
        let sharing = self.sharing_for_new_image();
        let ci = match &sharing {
            Some(f) => spec.info().sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(f),
            None => spec.info(),
        };
        // The sparse route makes its image from this create info with the sparse flags, and Vulkan forbids a sparse flag with `2D_VIEW_COMPATIBLE`
        // (VUID-VkImageCreateInfo-imageType-10197): the sparse route is asked without it, and an image it makes is not 2D-view compatible
        // (`view2d_ok` below). A dense image (plain, or the named dense route) is made from `spec` and keeps the flag.
        let sparse_ci = ci.flags(createinfo::sparse_create_flags(ci.flags));
        // An image whose guest span holds bytes the game has not mapped is made sparse where the device offers it (route B, `images/sparse`): it takes no
        // placer bind, its resident units' memory is bound from the sparse page pool. Where the device or the image cannot (one of the named fallbacks,
        // `sparse::dense::FALLBACKS`) it is made dense with the zero bytes under every non-resident span (route C, `sparse/dense.rs`); every other image
        // is made as it always was.
        let sparse = if MARK && let Some((part, visit)) = target.as_mut() {
            let sparse = if let Some(mut evaluation) = visit.evaluation(TARGET_CREATE_ATTEMPT_ROW,
                "target_create", super::target_spec::target_slot(*part),
                rdna::seal::Provenance::Device { offer: target_offer, observation: "native sparse image allocation and initial residency" },
                target_offer, "draw_target") {
                self.admit_sparse_target(&mut evaluation, io, p, &sparse_ci, aspect)
            } else {
                self.admit_sparse_target(&mut Evaluation::off(), io, p, &sparse_ci, aspect)
            };
            match &sparse {
                sparse::attempt::Made::Sparse(_) => visit.named(super::target_spec::CREATE, *part, Outcome::Exact(true), Some(p.base), "-"),
                sparse::attempt::Made::Refused(why) => visit.named(super::target_spec::CREATE, *part, Outcome::Exact(false), Some(p.base), why),
                sparse::attempt::Made::Dense(_) | sparse::attempt::Made::Plain => {}
            }
            sparse
        } else {
            self.sparse_try(&mut Evaluation::off(), io, p, &sparse_ci, aspect)
        };
        let (sparse_made, route) = match sparse {
            sparse::attempt::Made::Sparse(m) => (Some(m), sparse::dense::Route::Normal),
            sparse::attempt::Made::Dense(n) => (None, sparse::dense::route_of(Some(n))),
            sparse::attempt::Made::Plain => (None, sparse::dense::Route::Normal),
            sparse::attempt::Made::Refused(why) => return Err(why),
        };
        let srgb_pair = sparse_made.as_ref().map_or(srgb_pair, |made| made.sampled_pair);
        let (image, memory) = if let Some(made) = &sparse_made {
            (made.image, vk::DeviceMemory::null())
        } else {
            let failure = |diagnostics: &mut D, stage, image| {
                if D::ENABLED && name_holes {
                    diagnostics.record(|out| {
                        let region: Option<ImageRegion> = Some(initial_region(p, image, aspect));
                        let observed = match stage {
                            CreateStage::Image => ImageStage::CreateImage,
                            CreateStage::Memory => ImageStage::PlaceImageMemory,
                            CreateStage::Bind => ImageStage::BindImageMemory,
                        };
                        out.image_finding(observed, region, ImageResult::Failed(failure_name(stage)));
                        if stage != CreateStage::Bind {
                            out.image_finding(ImageStage::BindImageMemory, region, ImageResult::Blocked(observed));
                        }
                    });
                }
            };
            let mut off = Evaluation::off();
            if MARK && let Some((part, visit)) = target {
                let observed = if let Some(mut evaluation) = visit.evaluation(TARGET_CREATE_ATTEMPT_ROW,
                    "target_create", super::target_spec::target_slot(part),
                    rdna::seal::Provenance::Device { offer: target_offer, observation: "actual Vulkan image creation and placement" },
                    target_offer, "draw_target") {
                    self.admit_image_allocation(&mut evaluation, &spec, srgb_pair, &sharing, failure)
                } else {
                    self.admit_image_allocation(&mut off, &spec, srgb_pair, &sharing, failure)
                };
                visit.named(super::target_spec::CREATE, part, Outcome::Exact(observed.is_ok()), Some(p.base),
                    observed.as_ref().err().copied().unwrap_or("-"));
                observed?
            } else {
                self.admit_image_allocation(&mut off, &spec, srgb_pair, &sharing, failure)?
            }
        };
        let (range, slice) = match &p.layout {
            Ok(l) => (Some((p.base, l.slice_size * p.layers as u64)), Some(l.slice_size)),
            Err(_) => (None, None),
        };
        if depth && p.samples > 1 {
            let range = issue::barrier::Subresources { mip: 0, levels: p.levels, layer: 0, layers: p.layers };
            let pattern = self.depth_bindings.depth_pattern.map(|(pattern, _)| pattern);
            io.rec.depth_image_created(image, range, p.locations, pattern);
        }
        // The extent of a layout that refused only as `detile_slice_xor_unmodeled`: enough to say whether one byte fills
        // the whole surface, since a surface whose every byte is one value reads the same under any address order.
        let free = p.slice_extent.map(|sz| ((p.base, sz * p.layers as u64), sz));
        // Memory a recorded dispatch filled with one byte over the surface's whole extent: the clear value that byte
        // means in the format, recorded instead of an upload (nothing of the save or the hole pattern is in it).
        let fill_byte = match range.or(free.map(|f| f.0)) {
            Some((base, len)) if start_hole.is_none() && p.dcc_clear.is_none() => match (p.skip_layers, slice) {
                (0, _) => self.fill_over(base, base + len),
                (n, Some(sl)) if (n as u64) * sl < len => self.fill_over(base + n as u64 * sl, base + len),
                _ => None,
            },
            _ => None,
        };
        let filled_with = if p.dcc_clear.is_some() { p.dcc_clear } else { match fill_byte.map(|b| (b, fill_clear_value(p.format, b))) {
            Some((b, Ok(v))) => {
                self.fill_line(format!("fill byte {b:#04x}: surface {:#x} {:?} made by a clear", p.base, p.format));
                Some(v)
            }
            Some((b, Err(why))) => {
                self.fill_line(format!("fill byte {b:#04x}: surface {:#x} {:?} made from the save, not cleared ({why})", p.base, p.format));
                None
            }
            None => None,
        } };
        let mut msaa_fills: Vec<msaaimg::Fill> = Vec::new();
        let mut uploaded_cells = Vec::new();
        let names = match filled_with {
            Some(value) => {
                // The depth stand-in's clear is graphics-only work (VUID-vkCmdClearDepthStencilImage-commandBuffer-cmdpool: the pool "must support
                // VK_QUEUE_GRAPHICS_BIT operations"): one scope, a graphics side batch on a live compute queue that offers them (`submit::side`).
                let clear_depth = aspect.contains(vk::ImageAspectFlags::DEPTH);
                if clear_depth {
                    io.rec.side_scope_begin();
                }
                let graphics = !clear_depth || io.rec.graphics_work();
                io.rec.image_use(image, aspect, Use::TransferDst);
                let cmd = io.rec.cmd();
                if let Some(why) = io.rec.failed().or_else(|| if !graphics { Some(name::IMAGE_DEPTH_CLEAR_QUEUE) } else { (cmd == vk::CommandBuffer::null()).then_some(name::IMAGE_UPLOAD) }) {
                    if clear_depth {
                        let _ = io.rec.side_scope_end();
                    }
                    match &sparse_made {
                        Some(m) => self.sparse_discard(m),
                        None => {
                            unsafe { bindless::destroy_owned_image(&c.device, image) };
                            self.active.placer.release_on(c, image);
                        }
                    }
                    return Err(why);
                }
                let mut range = full_range(aspect, p.levels, p.layers);
                if p.dcc_clear.is_none() && p.skip_layers > 0 {
                    // The layers a copy overwrites after this are not cleared.
                    range.base_array_layer = p.skip_layers;
                    range.layer_count = p.layers - p.skip_layers;
                }
                if aspect.contains(vk::ImageAspectFlags::DEPTH) {
                    // The depth stand-in of an unbound resource (`StandIn::Depth`, covdesc2t3): its depth is the zero of the colour clear (vkCmdClearDepthStencilImage,
                    // "aspectMask ... DEPTH_BIT": the aspect is the one the image has; nothing else makes a depth image by a colour clear value).
                    let depth_value = vk::ClearDepthStencilValue { depth: unsafe { value.float32[0] }, stencil: 0 };
                    unsafe { c.device.cmd_clear_depth_stencil_image(cmd, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &depth_value, &[range]) };
                } else {
                    unsafe { c.device.cmd_clear_color_image(cmd, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &value, &[range]) };
                }
                match if clear_depth { io.rec.side_scope_end() } else { Ok(()) } {
                    Ok(()) => Ok((Vec::new(), None, Vec::new())),
                    Err(why) => Err(why),
                }
            }
            None => {
                let mask = sparse_made.as_ref().map(|m| &m.mask);
                match &ms {
                    Some(_) if depth => Ok((Vec::new(), None, Vec::new())),
                    Some(m) => self.fill_msaa(io, image, p, aspect, m, mask).map(|(names, uploaded, device_value, fills)| {
                        msaa_fills = fills;
                        (names, uploaded, device_value)
                    }),
                    None => {
                        // The fill of a new image is one map-work scope (`Recorder::side_scope_begin`): a PRT depth or stencil upload that the queue's
                        // family cannot record goes to a graphics side batch, closed with the scope (`submit::side`).
                        io.rec.side_scope_begin();
                        let filled = self.fill(io, image, p, aspect, depth, stencil, mask, route.is_dense(), start_hole, depth_priority, saved_depth, caps, &mut uploaded_cells, upload, guest);
                        let closed = io.rec.side_scope_end();
                        match (filled, closed) {
                            (Ok(f), Ok(())) => Ok(f),
                            (Err(why), _) | (Ok(_), Err(why)) => Err(why),
                        }
                    }
                }
            }
        };
        let (names, uploaded, device_value) = match names {
            Ok(n) => n,
            Err(e) => {
                match &sparse_made {
                    Some(m) => self.sparse_discard(m),
                    None => {
                        unsafe {
                            bindless::destroy_owned_image(&c.device, image);
                        }
                        self.active.placer.release_on(c, image);
                    }
                }
                return Err(e);
            }
        };
        // The stencil plane came from the save's texels (`saved_stencil`): it is no hole.
        let stencil_taken = depth && p.stencil_hole && !names.iter().any(|n| n == name::TARGET_STENCIL);
        // A surface a recorded fill made by a clear is whole; else the upload's interval (the ledger proves the rest).
        let filled = if filled_with.is_some() {
            (0, p.levels.saturating_sub(1))
        } else if let Some(all) = uploaded.filter(|_| names.is_empty()) {
            // The saved image was the whole chain: every level it holds was uploaded.
            all
        } else {
            filled_interval(p.view.as_ref().map(|v| (v.base_level, v.last_level)), p.layout.is_ok(), start_hole.is_some(), !names.is_empty(), p.levels)
        };
        // Made whole from the GPU texels the save holds (`first_upload_range` took them: a depth image's plane is another rule).
        let saved_gpu = p.made != Made::Depth && uploaded.is_some() && filled_with.is_none() && start_hole.is_none() && names.is_empty();
        // The texels are the session's start, and a command of an earlier frame that did not run may have written the surface since:
        // what it holds is the save's texels where nothing wrote it, so it is made as the save's, and named `carry_incomplete`.
        let had_holes = !names.is_empty();
        let carry_dirty = uploaded.is_some() && filled_with.is_none() && start_hole.is_none() && !had_holes && match &p.layout {
            Ok(l) => io.arena.gpu_image_dirty(GuestRange { base: p.base, len: l.slice_size.saturating_mul(p.layers as u64) }),
            Err(_) => false,
        };
        let mut named_any = false;
        let mut unnamed: Vec<String> = Vec::new();
        let mut deferred: Vec<String> = Vec::new();
        let pending = if p.made == Made::Texture {
            // A texture is made by its first read: its holes are named now. The holes of the old bytes of an image a store-only view
            // makes are named by the first read that reaches what no recorded write covers (`defer_start_holes`); the ledger names
            // `read_before_write` for such a read from the creation on, as it did when the hole was named here.
            named_any = !names.is_empty();
            let read_before_write = names.iter().any(|n| n == hole::READ_BEFORE_WRITE);
            if name_holes {
                let layout_name = p.layout.as_ref().err().map(|r| r.name());
                let (now, held) = defer_start_holes(names, store_only, layout_name);
                deferred = held;
                if read_before_write {
                    self.contents.ledger.named.insert(p.base);
                }
                for n in now {
                    io.holes.hole(Hole { name: n, addr: p.base, at: None, area: Some(Area { surface: p.base, x: 0, y: 0, w: p.width, h: p.height }), detail: None, span: None });
                }
            } else {
                unnamed = defer_dcc_hole(names, store_only);
            }
            Vec::new()
        } else if carry_dirty {
            vec![name::CARRY_INCOMPLETE.to_string()]
        } else {
            names
        };
        let created_holes = if p.made == Made::Texture { named_any } else { had_holes };
        let dense = match route {
            sparse::dense::Route::Dense(fallback) => self.dense_record(io.arena, p, fallback),
            sparse::dense::Route::Normal => None,
        };
        let mut entry =
            Entry {
                image,
                memory,
                format: p.format,
                width: p.width,
                height: p.height,
                levels: p.levels,
                layers: p.layers,
                sw_mode: p.sw_mode,
                depth: p.depth,
                volume: p.volume,
                aspect,
                made: p.made,
                views: HashMap::new(),
                last: None,
                bound_writer: None,
                pending,
                deferred,
                filled,
                metadata: start_hole.is_some() && start_hole != Some(hole::IMAGE_CONTENTS_UNPROVEN),
                dcc: start_hole.is_some() && start_hole != Some(hole::IMAGE_CONTENTS_UNPROVEN),
                touched: self.contents.frame_no,
                native_made: false,
                cube_ok,
                // A volume made from `spec` carries the flag the spec has; one the sparse route made does not (see `sparse_ci`).
                view2d_ok: createinfo::entry_view2d_ok(&spec, sparse_made.is_some()),
                device_value,
                sparse: sparse_made.as_ref().map(|m| m.id),
                srgb_pair,
                class_list: if sparse_made.is_none() { storage_class_list(&spec, srgb_pair) } else { None },
                dense,
                created_holes,
                alias_holes: AliasHoles::default(),
                prior_shape_wrote: false,
                stale: false,
                incomplete: carry_dirty,
                saved_gpu,
                range: range.or(free.filter(|_| filled_with.is_some()).map(|f| f.0)),
                slice: slice.or(free.filter(|_| filled_with.is_some()).map(|f| f.1)),
                slice_extent: p.slice_extent,
                stencil: p.depth_layout.and_then(|d| d.stencil).map(|p| {
                    let r = p.range();
                    (r.base, r.len)
                }),
                layout: p.layout.clone(),
                stencil_hole: p.stencil_hole && !stencil_taken,
                stencil_fill: None,
                stencil_absorbed: false,
                // A carried surface whose earlier frames may have written it incompletely is carried by its own hole (`heldlevels.rs`, `hole_owner`).
                carried: if carry_dirty { vec![name::CARRY_INCOMPLETE.to_string()] } else { Vec::new() },
                stencil_served: None,
                stencil_tiled: p.depth_layout.and_then(|d| d.stencil).is_some_and(|p| !p.is_plain()),
                stencil_sw_mode: p.depth_layout.and_then(|d| d.stencil).map_or(0, |p| p.sw_mode()),
                depth_layout: p.depth_layout,
                depth_contents: DepthContents::initial(p, start_hole.is_some() || (depth && ms.is_some()),
                    if depth && ms.is_some() { aspect.contains(vk::ImageAspectFlags::STENCIL) } else { p.stencil_hole && !stencil_taken }),
                samples: p.samples,
                locations: ms.is_some() && p.locations,
                msaa_storage: ms.is_some_and(|m| m.usage.contains(vk::ImageUsageFlags::STORAGE)),
                msaa_attach: ms.is_some_and(|m| m.attach),
                feedback: if spec.usage.contains(vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT) { Feedback::Made } else if feedback_maker { Feedback::Unavailable } else { Feedback::No },
            };
        if depth && p.depth_layout.is_none_or(|d| d.guest_bytes_are_texels())
            && (p.samples > 1 || (start_hole.is_some() && p.depth_layout.is_some_and(|d| d.htile_plane().is_some_and(|p| !p.is_plain())))) {
            self.restore_saved_depth(io, p, &mut entry);
        }
        // A multisampled image's first planes go in through the engine's own kernel (`msaaimg`), once the image has its entry (its storage view).
        if let (false, Some(ms)) = (msaa_fills.is_empty(), p.layout.as_ref().ok().and_then(|l| l.msaa.as_deref())) {
            if let Err(why) = self.record_msaa_store(io, &mut entry, p.base, ms, &msaa_fills) {
                for (_, v) in entry.views.drain() {
                    unsafe { bindless::destroy_view(&c.device, v) };
                }
                // The change feed no longer follows a dense image that is not kept; a sparse image's binds are released and its pages go back.
                if entry.dense.is_some() {
                    self.sparse_unfollow(&entry);
                }
                match &sparse_made {
                    Some(m) => self.sparse_discard(m),
                    None => {
                        unsafe { bindless::destroy_owned_image(&c.device, image) };
                        self.active.placer.release_on(c, image);
                    }
                }
                return Err(why);
            }
        }
        if let Some(why) = io.rec.failed() {
            self.bury(entry);
            return Err(why);
        }
        if D::WHAT_IF && filled_with.is_some() && p.dcc_clear.is_none() {
            let mut clear = full_range(aspect, p.levels, p.layers);
            clear.base_array_layer = p.skip_layers;
            clear.layer_count -= p.skip_layers;
            let source = entry.range.and_then(|(base, len)| {
                let first = if p.skip_layers == 0 { base } else { base.checked_add(u64::from(p.skip_layers).checked_mul(entry.slice?)?)? };
                Some((first, base.checked_add(len)?))
            });
            writer_spans::transfer_clear(io.rec, &entry, clear, source);
        }
        if !depth && !carry_dirty {
            uploaded_cells.extend(msaa_fills.iter().map(|f| (0, f.layer)));
            // This sparse route requires residencyNonResidentStrict. Vulkan
            // guarantees that an entirely unbound subresource reads as zero.
            if let Some(sparse) = &sparse_made {
                for layer in p.skip_layers..p.layers {
                    uploaded_cells.extend((0..p.levels).filter(|&level| !sparse.mask.resident(layer, level)).map(|level| (level, layer)));
                }
            }
        }
        if carry_dirty {
            uploaded_cells.clear();
        }
        self.contents.ledger.diagnostics.record(|out| {
            out.note_initial_contents(image, &entry.deferred);
            if name_holes && let sparse::dense::Route::Dense(why) = route {
                out.image_finding(ImageStage::ResidencyRoute, Some(initial_region(p, image, aspect)), ImageResult::Fallback(why));
            }
        });
        let clear = if filled_with.is_none() {
            InitialClear::None
        } else if let Some(byte) = fill_byte && p.dcc_clear.is_none() && p.skip_layers == 0 {
            InitialClear::Arena(byte)
        } else {
            InitialClear::Other
        };
        Ok((entry, clear, unnamed, uploaded_cells))
    }

    /// Names the deferred frame-start holes of the texture at `image` (made by a store-only view, `defer_start_holes`) once, when
    /// a read of the levels `lo..=hi` and `layers` (through `key`) reaches a (level, layer) the ledger finds unproven: nothing
    /// that ran wrote it and a refused or skipped writer or the hole pattern is what it holds. A read of what a recorded write
    /// covers names nothing. Cost: nothing for an image with no deferred holes; for one, a ledger lookup per level and layer
    /// of the read, once per bind of a read of it.
    pub(super) fn name_deferred_holes(&mut self, io: &mut Io<'_>, image: u64, key: u64, lo: u32, hi: u32, layers: (u32, u32)) {
        let Some((names, w, h)) = self.take_deferred_holes(image, key, lo, hi, layers) else { return };
        for n in names {
            io.holes.hole(Hole { name: n, addr: image, at: None, area: Some(Area { surface: image, x: 0, y: 0, w, h }), detail: None, span: None });
        }
    }

    /// The deferred holes `name_deferred_holes` names (taken: each is named once) and the image's size, or None when the read
    /// reaches only what the ledger proves or the image has none.
    pub(super) fn take_deferred_holes(&mut self, image: u64, key: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Option<(Vec<String>, u32, u32)> {
        let e = self.active.surfaces.get(&image)?;
        if e.deferred.is_empty() || self.unproven_view(image, key, lo, hi, layers).is_none() {
            return None;
        }
        let e = self.active.surfaces.get_mut(&image)?;
        self.contents.ledger.diagnostics.record(|out| {
            let region = super::super::issue::allwhy::ImageRegion { base: key, image: e.image, aspect: e.aspect.as_raw(),
                levels: (lo, hi.saturating_sub(lo).saturating_add(1)), layers, rect: None, samples: None };
            out.use_initial_contents(region, &e.deferred);
        });
        Some((std::mem::take(&mut e.deferred), e.width, e.height))
    }

    /// The first contents of a new image: the proven bytes of each layer detiled, the hole pattern under everything
    /// that is not proven, the holes named.
    fn fill<'a>(&mut self, io: &mut Io<'a>, image: vk::Image, p: &Plan, aspect: vk::ImageAspectFlags, depth: bool, mut stencil: Option<depth_layout::SavedPlane<'_>>, mask: Option<&super::sparse::units::LevelMask>, dense_prt: bool, start_hole: Option<&'static str>, depth_priority: bool, mut saved_depth: Option<depth_layout::SavedPlane<'a>>, caps: TransferCaps, uploaded_cells: &mut Vec<(u32, u32)>, upload: Option<&mut SnapshotUpload>, guest: Option<&mut GuestFill>) -> Result<(Vec<String>, Option<(u32, u32)>, Vec<(u32, u32)>), &'static str> {
        let stencil_only = p.depth_layout.is_some_and(|d| d.depth.is_none() && d.stencil.is_some());
        // Barrier ranges still use the held image's aspects. A stencil-only guest's primary copy uses one-byte
        // stencil texels even when its holder also has a depth aspect.
        let copy_plane = if stencil_only { vk::ImageAspectFlags::STENCIL } else { aspect };
        // A refused map refill can retire the image. A bind that makes it again must
        // prove the same queue capability for its new PRT upload.
        let check_prt_queue = depth && (mask.is_some() || dense_prt);
        let prt_queue = if check_prt_queue {
            sparse::dense::check_map_copy_queue(aspect, io.rec.graphics_for(aspect))
        } else {
            Ok(())
        };
        let require_prt_queue = |diagnostics: &D| {
            if D::WHAT_IF && check_prt_queue {
                w::with_image_evaluation(diagnostics, FILL_QUEUE_ROW, FILL_QUEUE_ROW.prerequisite,
                    |evaluation| take_copy_queue(evaluation, prt_queue),
                    || prt_queue)
            } else {
                prt_queue
            }
        };
        let mut names: BTreeSet<String> = BTreeSet::new();
        let (mut staging, mut regions): (Vec<u8>, Vec<Region>) = (Vec::new(), Vec::new());
        let mut done: BTreeSet<u32> = BTreeSet::new();
        let mut uploaded: Option<(u32, u32)> = None;
        // The layers read as the device's value for a non-resident region (`device_value_layers`), as runs.
        let mut device_value: Vec<(u32, u32)> = Vec::new();
        let mut device_copies: Vec<(BufRef, vk::BufferImageCopy)> = Vec::new();
        let mut device_stage: Option<(vk::Buffer, Vec<Region>)> = None;
        let mut detile_source = None;
        let start_hole = w::with_image_evaluation(&self.contents.ledger.diagnostics, FILL_START_ROW, FILL_START_ROW.prerequisite,
            |evaluation| take_start_bytes(evaluation, start_hole),
            || take_start_bytes(&mut Evaluation::<SealOff>::off(), start_hole));
        let layout = if D::WHAT_IF && start_hole.is_none() {
            w::with_image_evaluation(&self.contents.ledger.diagnostics, FILL_LAYOUT_ROW, FILL_LAYOUT_ROW.prerequisite,
            |evaluation| take_source_layout(evaluation, &p.layout),
            || take_source_layout(&mut Evaluation::<SealOff>::off(), &p.layout))
        } else {
            p.layout.as_ref()
        };
        match (&start_hole, layout) {
            (Some(n), _) => {
                self.contents.ledger.diagnostics.what_if(|v| {
                    v.check(w::FILL_ROUTE, 0, Outcome::Exact(false), Some(p.base), Some(*n));
                    let layout = p.layout.as_ref().map_err(|r| r.name());
                    v.result(w::FILL_ROUTE, 1, &layout, Some(p.base));
                    v.check(w::FILL_BYTES, 0, Outcome::Unresolved("saved_or_current_image_bytes"), Some(p.base), None);
                });
                names.insert(n.to_string());
            }
            (None, Err(r)) => {
                self.contents.ledger.diagnostics.what_if(|v| {
                    v.check(w::FILL_ROUTE, 1, Outcome::Exact(false), Some(p.base), Some(r.name()));
                    v.check(w::FILL_BYTES, 0, Outcome::Unresolved("guest_image_layout"), Some(p.base), None);
                });
                names.insert(r.name().to_string());
            }
            (None, Ok(layout)) if source_voided(self, io, p, layout, FILL_VOIDED_ROW) => {
                self.contents.ledger.diagnostics.what_if(|v| {
                    v.check(w::FILL_BYTES, 0, Outcome::Unresolved("current_image_writer_bytes"), Some(p.base), None);
                });
                // Every byte a recorded command wrote here a skipped command wrote after it: nothing the arena holds is the contents.
                names.insert(hole::READ_BEFORE_WRITE.to_string());
                // In this form the selected stencil record covers the same plane that was invalidated.
                if stencil_only {
                    stencil = None;
                }
            }
            (None, Ok(layout)) => {
                self.contents.ledger.diagnostics.what_if(|v| {
                    for part in 0..2 { v.check(w::FILL_ROUTE, part, Outcome::Exact(true), Some(p.base), None); }
                });
                // Unit N2c, G487 carry (the colour-to-depth handoff and its kin): a layer of the new image whose memory another image holds newer bytes of
                // (a colour target the game then reads as depth, or the reverse) has that home written back to the arena before any byte of the layer is
                // read, so the upload below and the device detile take the newest bytes, in queue order (`carry_creation_homes`).
                if self.carrying() {
                    self.carry_creation_homes(io, p, layout);
                }
                // A sparse image (`mask` Some) skips the units that hold no memory (the device gives their value); a dense image (route C, the named
                // fallback) uploads the arena's zero bytes under every non-resident span, which is the value a strict device gives (owner G391).
                if depth && !stencil_only {
                    (done, uploaded) = first_depth_for_fill(&self.contents.ledger.diagnostics, p, layout, io.arena, mask,
                        &mut saved_depth, depth_priority, caps, &mut names, &mut staging, &mut regions)?;
                } else if !stencil_only || stencil.is_none() {
                    (done, uploaded) = first_upload_for_fill(&self.contents.ledger.diagnostics, p, layout, io.arena, mask,
                        &mut names, &mut staging, &mut regions);
                }
                // The zero bytes the upload read under a span the save names non-resident are the device's value for a non-resident region
                // (Vulkan, `residencyNonResidentStrict`; owner G391): the layers that hold them are marked (`Layer::DeviceValue`), no hole is named for them,
                // and a later read that meets one is counted `prt_nonresident_device_value`. Texels taken from the old core's saved image are the save's,
                // not the device's value, so no mark is made for them. Cost: one range test an image with no such byte, else a binary search a layer, once.
                if uploaded.is_none() {
                    device_value = device_value_layers(p.skip_layers, p.base, p.layers, layout, p.view.as_ref(), &done, io.arena);
                }
                // Bytes the GPU wrote of a LINEAR surface are the image's rows as they stand: they go from the device's copy of
                // the memory into the image (`vkCmdCopyBufferToImage`), not through the CPU. Every other layer of memory the GPU wrote is
                // put in the image's order on the device first (`gpudetile.rs`), then copied.
                let device_written = take_pending_write_name(&mut names);
                if device_written {
                    let range_ok = !depth || stencil_only || depth_aspect_texel(p.format) != Some(4) ||
                        w::with_image_evaluation(&self.contents.ledger.diagnostics, D32_RANGE_ROW, D32_RANGE_ROW.prerequisite,
            |evaluation| take_device_depth_range(evaluation, caps.depth_range_unrestricted),
            || take_device_depth_range(&mut Evaluation::<SealOff>::off(), caps.depth_range_unrestricted));
                    self.contents.ledger.diagnostics.what_if(|v| {
                        if depth && !stencil_only && depth_aspect_texel(p.format) == Some(4) {
                            d32_stand_in(v, caps.depth_range_unrestricted, p.base, None);
                        }
                    });
                    if !range_ok {
                        return Err(IMAGE_REFILL_DEPTH_RANGE);
                    }
                    require_prt_queue(&self.contents.ledger.diagnostics)?;
                    let linear = select_linear_device_copies(&self.contents.ledger.diagnostics, &*io.rec, io.arena, p, layout, &done);
                    match linear {
                        Some(copies) => {
                            self.contents.ledger.diagnostics.what_if(|v| wi::na(v, &[wi::DEVICE_STAGING_COPY], "direct_device_copy"));
                            for (layer, b, copy) in copies {
                                done.insert(layer);
                                device_copies.push((b, copy));
                            }
                        }
                        None => {
                            device_stage = self.device_layers(io, p, layout, &mut done, &mut names)?;
                            if D::WHAT_IF {
                                detile_source = Some(GuestRange { base: p.base,
                                    len: layout.slice_size.saturating_mul(u64::from(p.layers)) });
                            }
                        }
                    }
                }
            }
        }
        // Levels outside the view interval were not read: they stay the hole pattern (no view reaches them). The saved
        // image's upload of every level leaves none outside.
        let outside: Vec<u32> = match (&p.view, &p.layout) {
            (Some(v), Ok(_)) if start_hole.is_none() => (0..p.levels).filter(|&m| outside_mip(&self.contents.ledger.diagnostics, m, (v.base_level, v.last_level), uploaded)).collect(),
            _ => Vec::new(),
        };
        self.contents.ledger.diagnostics.what_if(|v| {
            match (&p.view, &p.layout) {
                (Some(_), Ok(_)) if start_hole.is_none() => {},
                (Some(_), Ok(_)) => wi::blocked(v, &[wi::OUTSIDE_MIPS], "unavailable_start_contents"),
                (None, _) => wi::na(v, &[wi::OUTSIDE_MIPS], "no_view_interval"),
                (_, Err(_)) => wi::blocked(v, &[wi::OUTSIDE_MIPS], "image_mip_layout"),
            }
        });
        // A sparse image's non-resident layers count as done: nothing is written under them (the device drops it).
        let whole = done.len() as u32 == p.layers;
        // The stencil plane the old core's image held (`saved_stencil`): its bytes are the plane's contents, uploaded into the
        // stencil aspect after the depth plane (a stencil hole only when the save has no such texels).
        let mut stencil_regions: Vec<Region> = Vec::new();
        let stencil = if D::WHAT_IF && (p.stencil_hole || stencil.is_some()) {
            w::with_image_evaluation(&self.contents.ledger.diagnostics, STENCIL_SOURCE_ROW, STENCIL_SOURCE_ROW.prerequisite,
            |evaluation| take_stencil_source(evaluation, stencil),
            || take_stencil_source(&mut Evaluation::<SealOff>::off(), stencil))
        } else {
            stencil
        };
        let stencil_open = p.stencil_hole && stencil.is_none() && !(stencil_only && whole);
        self.contents.ledger.diagnostics.what_if(|v| {
            let outcome = if stencil_open { Outcome::Unresolved("saved_stencil_plane_bytes") }
                else if stencil.is_some() { Outcome::Exact(true) }
                else { Outcome::NotApplicable("no_saved_stencil_requested") };
            v.check(w::FILL_STENCIL, 0, outcome, Some(p.base), None);
            if stencil_open {
                v.check(w::FILL_VALUE, 1, Outcome::ImageDomain(w::Domain::Stencil8), Some(p.base), None);
            }
            v.result(w::FILL_QUEUE, 0, &prt_queue, Some(p.base));
        });
        if let Some(t) = stencil {
            let (first, last) = p.view.as_ref().map_or((0, p.levels - 1), |v| (v.base_level, v.last_level));
            let texels = stencil_payload(&self.contents.ledger.diagnostics, t);
            upload_saved_layers_in(texels, first..=last, p.skip_layers..p.layers, mask.map(sparse::units::LevelMask::stencil_mask), &mut staging, &mut stencil_regions);
        }
        if stencil_open {
            names.insert(name::TARGET_STENCIL.to_string());
        }
        if !regions.is_empty() || !stencil_regions.is_empty() {
            require_prt_queue(&self.contents.ledger.diagnostics)?;
        }
        // Decline the depth hole-pattern clear on a compute-only family. Proven uploads
        // still run if present, but the cells the pattern would cover stay unproven.
        let outside_if_proven = || p.view.as_ref().zip(p.layout.as_ref().ok()).is_some_and(|(view, _)| {
            (0..p.levels).any(|mip| mip_outside(mip, (view.base_level, view.last_level), uploaded))
        });
        let (pattern, queue_ok) = select_start_pattern(&self.contents.ledger.diagnostics, p.format, whole,
            !outside.is_empty(), outside_if_proven, stencil_open, || io.rec.graphics_work_offered(), p.base);
        let pattern = if !queue_ok {
            names.insert(name::IMAGE_DEPTH_CLEAR_QUEUE.to_string());
            if regions.is_empty() && stencil_regions.is_empty() && device_copies.is_empty() && device_stage.is_none() {
                return Ok((names.into_iter().collect(), uploaded, device_value));
            }
            None
        } else {
            pattern
        };
        if let Some(u) = upload {
            u.during = Some(crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire));
            u.source = if uploaded.is_some() { InitialCopy::Saved }
                else if !device_copies.is_empty() || device_stage.is_some() { InitialCopy::Device }
                else if regions.len() == 1 && pattern.is_none() && names.is_empty() { InitialCopy::Host }
                else { InitialCopy::None };
        }
        // Every layer read from the arena by the host and copied as it is: nothing saved, device-made, zero for non-resident, patterned or named.
        if let Some(g) = guest {
            g.host_whole = host_whole_fill(HostFillFacts {
                depth, whole, sparse: mask.is_some() || dense_prt, start_hole: start_hole.is_some(), saved: uploaded.is_some(),
                device: !device_copies.is_empty() || device_stage.is_some(), device_value: !device_value.is_empty(),
                pattern: pattern.is_some(), named: !names.is_empty(), outside: !outside.is_empty(), stencil: !stencil_regions.is_empty(),
                regions: regions.len(),
            });
        }
        // Only the real copy regions certify bytes. The diagnostic pattern can add
        // regions below (for compressed formats), so collect evidence before it.
        if !depth {
            let full = |r: &Region| complete_color_region(&self.contents.ledger.diagnostics, p, mask, r);
            uploaded_cells.extend(regions.iter().filter(|r| full(r)).map(|r| (r.mip, r.layer)));
            if let Some((_, rr)) = &device_stage {
                uploaded_cells.extend(rr.iter().filter(|r| full(r)).map(|r| (r.mip, r.layer)));
            }
            for (_, copy) in &device_copies {
                let cell = copy.image_subresource;
                if copy.image_offset == vk::Offset3D::default()
                    && copy.image_extent.width == (p.width >> cell.mip_level).max(1)
                    && copy.image_extent.height == (p.height >> cell.mip_level).max(1)
                    && copy.image_extent.depth == (p.depth >> cell.mip_level).max(1)
                {
                    uploaded_cells.extend((cell.base_array_layer..cell.base_array_layer + cell.layer_count).map(|layer| (cell.mip_level, layer)));
                }
            }
        }
        let c = self.device();
        let range = full_range(copy_plane, p.levels, p.layers);
        // The depth hole pattern is a clear: graphics-only work. A live compute queue that offers graphics side batches records it in one, opened
        // here before the image is used (`select_start_pattern` asked `graphics_work_offered`); the fill's scope closes it.
        let graphics = !matches!(pattern, Some(HolePattern::Depth { .. })) || io.rec.graphics_work();
        io.rec.image_use(image, aspect, Use::TransferDst);
        let cmd = io.rec.cmd();
        let failed = w::with_image_evaluation(&self.contents.ledger.diagnostics, FILL_RECORD_ROW, FILL_RECORD_ROW.prerequisite,
            |evaluation| take_recording(evaluation, &*io.rec, cmd),
            || take_recording(&mut Evaluation::<SealOff>::off(), &*io.rec, cmd));
        let failed = failed.or_else(|| (!graphics).then_some(name::IMAGE_DEPTH_CLEAR_QUEUE));
        self.contents.ledger.diagnostics.what_if(|v| v.check(w::FILL_RECORD, 0, Outcome::Exact(failed.is_none()), Some(p.base), failed));
        if let Some(why) = failed {
            return Err(why);
        }
        let mut cleared = false;
        // The pattern under what is not proven (`start_pattern`): never a zero stand-in.
        match pattern {
            Some(HolePattern::Depth { depth, stencil }) => {
                io.rec.clear_depth_stencil_image(cmd, image, range, vk::ClearDepthStencilValue { depth, stencil });
                cleared = true;
            }
            Some(pattern @ (HolePattern::ColorFloat | HolePattern::ColorInt)) => {
                let value = color_pattern(&self.contents.ledger.diagnostics, pattern, p.base);
                if let Some(value) = value {
                    unsafe { c.device.cmd_clear_color_image(cmd, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &value, &[range]) };
                }
                cleared = true;
            }
            Some(HolePattern::CompressedBytes) => {
                // A compressed format has no clear: its pattern is bytes, copied for the layers that did not upload and,
                // for the layers that did, for the levels outside the view.
                let bb = compressed_pattern(&self.contents.ledger.diagnostics, p.format)?;
                for layer in 0..p.layers {
                    if mask.is_some_and(|m| !m.layer_any(layer, 0, p.levels.saturating_sub(1))) {
                        // A sparse image's layer that holds no memory: no pattern is written under it.
                        continue;
                    }
                    if done.contains(&layer) {
                        compressed_hole_mips(p.width, p.height, outside.iter().copied(), layer, bb, &mut staging, &mut regions);
                    } else {
                        compressed_hole_mips(p.width, p.height, 0..p.levels, layer, bb, &mut staging, &mut regions);
                    }
                }
            }
            None => {}
        }
        if let Some(m) = mask {
            // The hole pattern of a compressed format is bytes copied by region: none for a level that holds no memory.
            regions.retain(|r| m.resident(r.layer, r.mip));
        }
        if cleared && (!regions.is_empty() || !device_copies.is_empty() || device_stage.is_some()) {
            // The clear and the copies both write the image.
            io.rec.image_use(image, aspect, Use::TransferDst);
        }
        for (b, copy) in &device_copies {
            io.rec.buffer_use(*b, Use::TransferSrc);
            unsafe { c.device.cmd_copy_buffer_to_image(io.rec.cmd(), b.buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, std::slice::from_ref(copy)) };
        }
        if !regions.is_empty() || !stencil_regions.is_empty() {
            let staged = host_stage(&self.contents.ledger.diagnostics, c, staging.len(), vk::BufferUsageFlags::TRANSFER_SRC, false);
            self.contents.ledger.diagnostics.what_if(|v| record_stage(v, wi::STAGE_ALLOCATION, staging.len(), Some(staged.is_ok())));
            let (buffer, memory, ptr) = staged?;
            unsafe { std::ptr::copy_nonoverlapping(staging.as_ptr(), ptr, staging.len()) };
            self.hold(super::memstat::Kind::Upload, buffer, memory, staging.len() as u64);
            let copy_aspect = initial_copy_aspect(&self.contents.ledger.diagnostics, depth && !stencil_only, copy_plane);
            let copies: Vec<vk::BufferImageCopy> = regions
                .iter()
                .map(|r| (r, copy_aspect))
                .chain(stencil_regions.iter().map(|r| (r, vk::ImageAspectFlags::STENCIL)))
                .map(|(r, aspect_mask)| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(r.buffer_offset)
                        .image_subresource(vk::ImageSubresourceLayers { aspect_mask, mip_level: r.mip, base_array_layer: r.layer, layer_count: 1 })
                        .image_extent(vk::Extent3D { width: r.width, height: r.height, depth: r.depth })
                })
                .collect();
            unsafe { c.device.cmd_copy_buffer_to_image(io.rec.cmd(), buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &copies) };
            if self.census_on() {
                self.frame_census.saved_layout_from_consumer += u64::from(uploaded.is_some() && !regions.is_empty() && saved_depth.is_some_and(|p| p.from_consumer))
                    + u64::from(!stencil_regions.is_empty() && stencil.is_some_and(|p| p.from_consumer));
            }
        }
        let stage = select_device_stage_copy(&self.contents.ledger.diagnostics, &*io.rec, detile_source, device_stage.as_ref());
        if let Some((buffer, regions)) = stage {
            // The layers the device put in the image's order (`device_layers`): the same regions, from the device's staging buffer.
            let copy_aspect = if depth && !stencil_only { vk::ImageAspectFlags::DEPTH } else { copy_plane };
            let copies: Vec<vk::BufferImageCopy> = regions
                .iter()
                .map(|r| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(r.buffer_offset)
                        .image_subresource(vk::ImageSubresourceLayers { aspect_mask: copy_aspect, mip_level: r.mip, base_array_layer: r.layer, layer_count: 1 })
                        .image_extent(vk::Extent3D { width: r.width, height: r.height, depth: r.depth })
                })
                .collect();
            unsafe { c.device.cmd_copy_buffer_to_image(io.rec.cmd(), *buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &copies) };
        }
        Ok((names.into_iter().collect(), uploaded, device_value))
    }

    /// [`NativeImages::fill`] for a multisampled image (`msaaimg`): the frame-start holes named as for any image, the proven bytes of each layer detiled
    /// into fragment planes (`MsaaLayout`), and the planes of the layers the arena cannot read (memory the GPU wrote) detiled on the device. The
    /// colour diagnostic pattern uses `vkCmdClearColorImage`. The planes
    /// are not copied here: they are returned, to be written by the store kernel once the image has its entry (`record_msaa_store`). Without
    /// the kernel's offer (`Shape::offer.contents`) the layers are not read and the reason is the hole. Depth uses `restore_saved_depth`.
    ///
    /// A sparse image (`mask` Some, route B) skips the layers that hold no memory, as [`NativeImages::fill`] does (`upload_layers_masked`: no read, no name, no
    /// plane, no kernel dispatch; the device gives their value, `residencyNonResidentStrict`); a dense image (route C) takes the arena's zero bytes under
    /// every non-resident span and marks the layers that hold them (`device_value_layers`). Cost: as `fill`'s, and one kernel dispatch a layer that has planes.
    fn fill_msaa(&mut self, io: &mut Io<'_>, image: vk::Image, p: &Plan, aspect: vk::ImageAspectFlags, m: &msaaimg::Shape, mask: Option<&super::sparse::units::LevelMask>) -> Result<(Vec<String>, Option<(u32, u32)>, Vec<(u32, u32)>, Vec<msaaimg::Fill>), &'static str> {
        let mut names: BTreeSet<String> = BTreeSet::new();
        let (mut staging, mut regions): (Vec<u8>, Vec<Region>) = (Vec::new(), Vec::new());
        let mut done: BTreeSet<u32> = BTreeSet::new();
        let mut fills: Vec<msaaimg::Fill> = Vec::new();
        let mut device_value: Vec<(u32, u32)> = Vec::new();
        let c = self.device();
        self.contents.ledger.diagnostics.what_if(|v| {
            v.result(w::FILL_MSAA, 0, &m.offer.contents, Some(p.base));
            let layout = p.layout.as_ref().map_err(|r| r.name());
            v.result(w::FILL_MSAA, 1, &layout, Some(p.base));
        });
        let start_hole = w::with_image_evaluation(&self.contents.ledger.diagnostics, MSAA_START_ROW, MSAA_START_ROW.prerequisite,
            |evaluation| take_start_bytes(evaluation, p.start_hole),
            || take_start_bytes(&mut Evaluation::<SealOff>::off(), p.start_hole));
        let layout = if D::WHAT_IF && start_hole.is_none() {
            w::with_image_evaluation(&self.contents.ledger.diagnostics, MSAA_LAYOUT_ROW, MSAA_LAYOUT_ROW.prerequisite,
            |evaluation| take_source_layout(evaluation, &p.layout),
            || take_source_layout(&mut Evaluation::<SealOff>::off(), &p.layout))
        } else {
            p.layout.as_ref()
        };
        match (&start_hole, layout) {
            (Some(n), _) => {
                self.contents.ledger.diagnostics.what_if(|v| wi::blocked(v, &[wi::MSAA_START_HOLE],
                    "unattempted_msaa_source_utility_pipelines"));
                names.insert(n.to_string());
            }
            (None, Err(r)) => {
                names.insert(r.name().to_string());
            }
            (None, Ok(layout)) if source_voided(self, io, p, layout, MSAA_VOIDED_ROW) => {
                names.insert(hole::READ_BEFORE_WRITE.to_string());
            }
            (None, Ok(layout)) => {
                match msaa_source_layout(&self.contents.ledger.diagnostics, p, layout, m.offer.contents) {
                    Ok(ms) => {
                        self.contents.ledger.diagnostics.what_if(|v| v.check(w::FILL_MSAA, 2, Outcome::Exact(true), Some(p.base), None));
                        done = upload_layers_for_fill(&self.contents.ledger.diagnostics, INITIAL_MSAA_LAYER,
                            p.skip_layers, p.base, p.layers, layout, None, io.arena, mask, &mut names, &mut staging, &mut regions);
                        // The zero bytes read under a span the save names non-resident are the device's value for a non-resident region (as `fill`'s).
                        device_value = device_value_layers(p.skip_layers, p.base, p.layers, layout, None, &done, io.arena);
                        // Memory the GPU wrote as a buffer: put in the fragment planes on the device (`gpudetile`, one dispatch per sample plane).
                        let device = if take_pending_write_name(&mut names) {
                            self.device_layers_msaa(io, p, layout, ms, &mut done, &mut names)?
                        } else { None };
                        if !regions.is_empty() {
                            let staged = host_stage(&self.contents.ledger.diagnostics, c, staging.len(), vk::BufferUsageFlags::STORAGE_BUFFER, true);
                            self.contents.ledger.diagnostics.what_if(|v| record_stage(v, wi::MSAA_HOST_STAGING, staging.len(), Some(staged.is_ok())));
                            let (buffer, memory, ptr) = staged?;
                            unsafe { std::ptr::copy_nonoverlapping(staging.as_ptr(), ptr, staging.len()) };
                            self.hold(super::memstat::Kind::Upload, buffer, memory, staging.len() as u64);
                            let addr = c.buffer_address(buffer);
                            fills.extend(msaaimg::fills_of(&regions, addr));
                        }
                        fills.extend(device.into_iter().flatten());
                    }
                    // No layout of fragment planes, or no kernel: the contents are not moved, and the image says so.
                    Err(why) => {
                        if m.offer.contents.is_ok() {
                            self.contents.ledger.diagnostics.what_if(|v| v.check(w::FILL_MSAA, 2, Outcome::Exact(false), Some(p.base), Some(why)));
                        }
                        names.insert(why.to_string());
                    }
                }
            }
        }
        let whole = done.len() as u32 == p.layers;
        io.rec.image_use(image, aspect, Use::TransferDst);
        let range = full_range(aspect, 1, p.layers);
        let pattern = msaa_pattern(&self.contents.ledger.diagnostics, whole, p.format, p.base);
        if pattern {
            let cmd = io.rec.cmd();
            let value = if is_int(p.format) { vk::ClearColorValue { uint32: [1, 0, 1, 1] } } else { vk::ClearColorValue { float32: [1.0, 0.0, 1.0, 1.0] } };
            unsafe { c.device.cmd_clear_color_image(cmd, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &value, &[range]) };
        }
        Ok((names.into_iter().collect(), None, device_value, fills))
    }

    /// [`NativeImages::device_layers`] for a multisampled image: the layers `done` lacks, over memory the GPU wrote, are put in fragment planes on the
    /// device: one `gpudetile` dispatch per (sample, layer) (`MsaaLayout::plane_words`: the sample and the slice are the kernel's one constant) into one
    /// device staging buffer, the planes `plane_stride` apart. Returns where each layer's first plane lies. A layer the rule cannot serve is named by
    /// its reason and stays out of `done`.
    #[inline(always)]
    fn decide_voided_source<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>,
        arena: &dyn Arena, range: GuestRange,
    ) -> bool {
        if self.voided_over(arena, range.base, range.len) {
            rdna::decide!(P, evaluation, "image.fill.voided_source.voided", true)
        } else {
            rdna::decide!(P, evaluation, "image.fill.voided_source.current", false)
        }
    }

    #[inline(always)]
    fn take_voided_source<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>,
        arena: &dyn Arena, range: GuestRange,
    ) -> bool {
        let voided = self.decide_voided_source(evaluation, arena, range);
        rdna::consume_decision!(P, evaluation, "image.fill.voided_source.consume", voided)
    }

    #[inline(always)]
    pub(super) fn msaa_device_input(&self, io: &Io<'_>, p: &Plan, ms: &detile::MsaaLayout, range: GuestRange,
        layer: u32,
    ) -> Result<(BufRef, Vec<[u32; 28]>), &'static str> {
        w::with_image_writer(&self.contents.ledger.diagnostics, Some(&*io.rec), MSAA_DEVICE_INPUT_ROW,
            range, ReadVersion::Ordered(Resource::Buffer), |evaluation| match evaluation {
                Some(evaluation) => self.take_msaa_device_input(evaluation, io.arena, p.base, ms, range, layer),
                None => self.take_msaa_device_input(&mut Evaluation::<SealOff>::off(), io.arena, p.base, ms, range, layer),
            })
    }

    #[inline(always)]
    fn decide_msaa_device_input<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>,
        arena: &dyn Arena, base: u64, ms: &detile::MsaaLayout, range: GuestRange, layer: u32,
    ) -> Result<(BufRef, Vec<[u32; 28]>), &'static str> {
        // G487 carry (live): a layer over bytes another image holds is made from memory after the holder's bytes were written back
        // (`device_layers_msaa`, `carry_two_homes`); strict, replays and every other store keep the refusal.
        if !self.carrying() && self.two_homes_at("msaa_input", base, range.base, range.base + range.len) {
            return rdna::decide!(P, evaluation, "image.msaa.device_input.two_homes", Err(name::IMAGE_TWO_HOMES));
        }
        if arena.non_resident(range) {
            return rdna::decide!(P, evaluation, "image.msaa.device_input.nonresident", Err(name::IMAGE_GPU_WRITTEN_NONRESIDENT));
        }
        let src = match arena.locate(range) {
            Ok(src) => src,
            Err(_) => return rdna::decide!(P, evaluation, "image.msaa.device_input.unmapped", Err(name::IMAGE_GPU_WRITTEN_RANGE)),
        };
        let words: Option<Vec<_>> = (0..ms.frags).map(|s| ms.plane_words(s, layer, 0, range.len)).collect();
        match words {
            Some(words) if src.offset % 4 == 0 => rdna::decide!(P, evaluation, "image.msaa.device_input.placed", Ok((src, words))),
            _ => rdna::decide!(P, evaluation, "image.msaa.device_input.geometry", Err(name::IMAGE_GPU_WRITTEN_RANGE)),
        }
    }

    #[inline(always)]
    fn take_msaa_device_input<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>,
        arena: &dyn Arena, base: u64, ms: &detile::MsaaLayout, range: GuestRange, layer: u32,
    ) -> Result<(BufRef, Vec<[u32; 28]>), &'static str> {
        let source = self.decide_msaa_device_input(evaluation, arena, base, ms, range, layer);
        rdna::consume_decision!(P, evaluation, "image.msaa.device_input.consume", source)
    }

    fn device_layers_msaa(&mut self, io: &mut Io<'_>, p: &Plan, layout: &NativeLayout, ms: &detile::MsaaLayout, done: &mut BTreeSet<u32>, names: &mut BTreeSet<String>) -> Result<Option<Vec<msaaimg::Fill>>, &'static str> {
        let mut layers: Vec<(u32, BufRef, GuestRange)> = Vec::new();
        for layer in (p.skip_layers..p.layers).filter(|l| !done.contains(l)) {
            let start = p.base + layer as u64 * layout.slice_size;
            let range = GuestRange { base: start, len: layout.slice_size };
            if !io.arena.gpu_written(range) {
                continue;
            }
            if self.carrying() && self.two_homes_at("msaa_input", p.base, range.base, range.base + range.len) {
                self.carry_two_homes(io, p.base, range);
            }
            let input = self.msaa_device_input(io, p, ms, range, layer);
            match input {
                Ok((src, _words)) => layers.push((layer, src, range)),
                Err(why) => { names.insert(why.to_string()); }
            }
        }
        if layers.is_empty() {
            return Ok(None);
        }
        // The fused kernel (`rdna::kernels::msaa_guest_store`, ALIAS-12K) reads the guest layer in place and writes each sample of the image: no staging
        // and no detile pass, one dispatch per (layer, sample) once the image has its entry (`record_msaa_store`).
        let c = self.device();
        let mut fills = Vec::new();
        for (layer, src, range) in &layers {
            io.rec.buffer_use(*src, Use::Read);
            fills.push(msaaimg::Fill::guest(*layer, c.buffer_address(src.buffer).wrapping_add(src.offset), 0, range.len));
            done.insert(*layer);
        }
        Ok(Some(fills))
    }

    /// Whether memory two images hold has two homes: another image holds bytes of `[lo, hi)` that no later writer replaced. The one
    /// resource history decides (`History::image_holds_current`): a later write in queue order, through an image or a buffer, has
    /// already superseded the older one over the bytes it covers (`publish`), so what the history still holds for another image over
    /// the range is the true contents there and the game's memory is not. A writer the history cannot order is refused when it is
    /// published (`resource_unordered_writers`), never decided here. The history is filled by the live path only: a saved replay's
    /// history holds no image versions and this answers no.
    /// Cost: one pass over the surfaces, and for each that meets the range one walk of that image's current pieces.
    pub(super) fn two_homes(&self, _arena: &dyn Arena, base: u64, lo: u64, hi: u64) -> bool {
        self.two_homes_at("other_probe", base, lo, hi)
    }

    /// G487 carry: whether this store runs live with the proofs of a command's inputs counted, not required (`set_carry`, never with the
    /// run-all stand-ins on). Every carry arm of the image creation and the alias files asks this one fact. Cost: two field reads.
    pub(in crate::gpu::native_frame::images) fn carrying(&self) -> bool {
        self.stand.carry && !self.stand.on
    }

    /// G487 carry, `image_two_homes` over memory another image holds newer bytes of (`two_homes_at` said yes for `range`): memory has no owner, so
    /// each home keeps its own image and the one made now takes its bytes from the game's memory as it stands. The other home's newer bytes are
    /// written back to the arena first (`sync_to_arena_of`, the guest-layout write-back every buffer reader gets, recorded before the detile that
    /// reads them); a write-back the store cannot give (a layer with newer arena parts and no order, a compressed or repacked holder, no tile
    /// kernel) leaves the memory as it is. Either way the layer is counted as an owed read (`stand_in:two_homes_owed` beside `image_two_homes`,
    /// with the writers of the surface as roots). Err only through the recorder, which the next record sees. Cost: nothing without a second
    /// home; else one write-back (about 3 times the layer's bytes of GPU work).
    ///
    /// Unit N2b: the range is remembered as written back for this command (`CarryMemo::note_synced`), so `carry_home_resolved` is true for it and
    /// the cell planners (`carry_plan`, `carry_stencil_plan`) take the cell from the memory instead of blocking it `image_two_homes`. A write-back the
    /// store refused is remembered too (the memory stays as it is, the game's own bytes) and counted by itself (`stand_in:two_homes_unsynced_owed`).
    pub(in crate::gpu::native_frame::images) fn carry_two_homes(&mut self, io: &mut Io<'_>, base: u64, range: GuestRange) {
        let synced = self.sync_to_arena_of(io, range);
        let stamp = self.carry_stamp();
        self.stand.carry_specs.note_synced(range.base, range.base.saturating_add(range.len), stamp, synced.is_ok());
        if synced.is_err() {
            self.stand_note(TWO_HOMES_UNSYNCED_OWED, base, name::IMAGE_TWO_HOMES);
        }
        self.stand_note(TWO_HOMES_OWED, base, name::IMAGE_TWO_HOMES);
    }

    /// Resolve `image_two_homes` with a complete byte transfer into private
    /// staging. C issues the operations. A publishes the returned receipts
    /// together, after checking that every source is still current.
    pub(in crate::gpu::native_frame) fn record_reshape(
        transfers: &mut dyn super::super::resource::TransferPlanner,
        io: &mut Io<'_>,
        op: super::super::resource::Operation,
        requested: &super::super::resource::ImageLayout,
        region: super::super::resource::Region,
        out: &mut Vec<super::super::resource::RecordedWrite>,
    ) -> Result<(), &'static str> {
        use super::super::resource::{Content, Coverage, checked_end};

        let plan = Self::plan_reshape(transfers, io.arena, op, requested, region)?;
        let mut recorded = Vec::new();
        transfers.record(io, op, &plan, &mut recorded)?;
        if recorded.is_empty() {
            return Err("resource_reshape_not_recorded");
        }
        recorded.sort_unstable_by_key(|record| record.store().region.bytes.base);
        let mut records = recorded.iter();
        for piece in plan {
            let end = checked_end(piece.to.bytes)?;
            let mut cursor = piece.to.bytes.base;
            while cursor < end {
                let record = records.next().ok_or("resource_reshape_incomplete_record")?;
                let store = record.store();
                let bytes = store.region.bytes;
                let stop = checked_end(bytes)?;
                if record.declaration().op != op || store.origin != Some(piece.source)
                    || store.region != (super::super::resource::Region { bytes, ..piece.to })
                    || bytes.base != cursor || stop > end || store.content != Content::Plain
                    || (store.overwrite != Coverage::Whole && store.overwrite != Coverage::Bytes(bytes))
                {
                    return Err("resource_reshape_incomplete_record");
                }
                cursor = stop;
            }
        }
        if records.next().is_some() {
            return Err("resource_reshape_incomplete_record");
        }
        out.extend(recorded);
        Ok(())
    }

    pub(super) fn two_homes_at(&self, site: &'static str, base: u64, lo: u64, hi: u64) -> bool {
        let history = &self.contents.ledger.history;
        let conflict = self.active.surfaces.iter().find_map(|(b, e)| {
            let (rb, rl) = e.range?;
            let end = rb.saturating_add(rl);
            (*b != base && rb < hi && lo < end && history.image_holds_current(e.image, lo.max(rb), hi.min(end))).then_some((*b, rb, rl))
        });
        if let Some((owner, at, len)) = conflict {
            if self.contents.ledger.home_trace_active() {
                self.trace_home_conflict(site, Some(base), (lo, hi), owner,
                    (at, at.saturating_add(len)), None, self.contents.ledger.latest.get(&owner).copied());
            }
            self.note_two_homes(site, base, (lo, hi), owner);
        }
        conflict.is_some()
    }

    /// One plain line where `two_homes_at` answers yes (R6): the asking image, the image that holds the bytes (base, format, size, home)
    /// and what the history says about it. Own cap, once per site, asking base and holder: 32 lines in all. Reads the surface table, the
    /// home table and the history's own yes/no only, so it changes no answer and asks the arena nothing.
    #[cold]
    fn note_two_homes(&self, site: &'static str, base: u64, request: (u64, u64), owner: u64) {
        static SEEN: parking_lot::Mutex<Vec<(&'static str, u64, u64)>> = parking_lot::Mutex::new(Vec::new());
        if !claim_two_homes_line(&mut SEEN.lock(), (site, base, owner)) { return; }
        crate::info!("{}", self.two_homes_text(site, base, request, owner));
    }

    /// The text of the line `note_two_homes` prints. `history_piece` is the history's own yes for the holder over the overlap; the piece's
    /// version id, backing and writer are private to `images/version.rs` (`image_holds_current` walks them), so only its answer is named here.
    fn two_homes_text(&self, site: &'static str, base: u64, request: (u64, u64), owner: u64) -> String {
        let l = &self.contents.ledger;
        let shape = |e: &Entry| format!("{:?} {}x{}x{}lv x{}layers s{} sw{} range={:x?} image={:#x} native_made={} saved_gpu={}",
            e.format, e.width, e.height, e.levels, e.layers, e.samples, e.sw_mode, e.range, ash::vk::Handle::as_raw(e.image),
            e.native_made, e.saved_gpu);
        let asking = self.active.surfaces.get(&base).map_or_else(|| "not_in_store".to_string(), shape);
        let Some(held) = self.active.surfaces.get(&owner) else {
            return format!("NFRAME LIVE two_homes {} site={site} ask={base:#x}[{asking}] request={request:x?} holder={owner:#x}[not_in_store]",
                super::compute::cmd_name(l.cmd));
        };
        let (rb, rl) = held.range.unwrap_or((owner, 0));
        let (a, b) = (request.0.max(rb), request.1.min(rb.saturating_add(rl)));
        let homes: Vec<_> = l.homes.pieces(a, b).into_iter().take(4).collect();
        let piece = l.history.image_holds_current(held.image, a, b);
        format!("NFRAME LIVE two_homes {} site={site} ask={base:#x}[{asking}] request={request:x?} holder={owner:#x}[{}] overlap={a:#x}..{b:#x} \
            holder_home={homes:x?} stamp={:x?} history_piece={piece} history_versions={} pieces={}",
            super::compute::cmd_name(l.cmd), shape(held), l.latest.get(&owner).copied(), l.history.has_image_versions(held.image),
            two_homes_pieces(&l.history.image_pieces_over(held.image, a, b)))
    }

    /// G487 carry (unit N2c): each layer of the image about to be made (`p`, `layout`) whose memory range another image holds newer bytes of is written
    /// back to the arena first (`carry_two_homes`), once per layer window and once per command (`carry_home_resolved`). The write-back makes the arena
    /// range GPU-written, so the layer then takes the existing device route (`device_layers`: the guest's tiled bytes detiled on the device, a depth image
    /// from a colour image's write-back included) and not a read of stale host bytes. Nothing for a plain image (no other home): two history lookups a
    /// layer. Cost: one write-back (about 3 times the layer's bytes of GPU work) per layer that has a second home.
    fn carry_creation_homes(&mut self, io: &mut Io<'_>, p: &Plan, layout: &NativeLayout) {
        for layer in p.skip_layers..p.layers {
            let (lo, hi) = p.view.as_ref().map_or((0, layout.slice_size), |v| (v.lo, v.hi));
            if hi <= lo {
                continue;
            }
            let start = p.base + u64::from(layer) * layout.slice_size;
            let (a, b) = (start + lo, start + hi);
            if self.two_homes_at("create_fill", p.base, a, b) && !self.carry_home_resolved(p.base, a, b) {
                self.carry_two_homes(io, p.base, GuestRange { base: a, len: b - a });
            }
        }
    }

    /// The layers of an image over memory the GPU wrote as a buffer that `done` lacks, put in the image's order on the device: one
    /// `gpudetile` dispatch per (mip, layer) from the arena's buffer into one device staging buffer (released at the frame's fence),
    /// recorded here; the regions to copy from it are returned. Each layer the rule cannot serve is named by its reason and stays out
    /// of `done` (`device_layer`, `two_homes`, `gpudetile::available`). A layer no buffer write touched keeps the name its own read gave.
    fn device_layers(&mut self, io: &mut Io<'_>, p: &Plan, layout: &NativeLayout, done: &mut BTreeSet<u32>, names: &mut BTreeSet<String>) -> Result<Option<(vk::Buffer, Vec<Region>)>, &'static str> {
        let mut layers: Vec<DeviceLayer> = Vec::new();
        // An image held in another format than the guest's depth (`depth_formats`): the staged words are converted on the device after the
        // detile (the word-map kernel); a conversion no kernel serves, or a device without the kernel, leaves the layers out by name.
        let conv = p.depth_layout.map_or(DepthConv::Exact, |d| d.conv);
        let conv_refusal = depth_formats::transfer_refusal(conv, true);
        for layer in (p.skip_layers..p.layers).filter(|l| !done.contains(l)) {
            let (lo, hi) = p.view.as_ref().map_or((0, layout.slice_size), |v| (v.lo, v.hi));
            let start = p.base + layer as u64 * layout.slice_size;
            if !io.arena.gpu_written(GuestRange { base: start + lo, len: hi - lo }) {
                continue;
            }
            if let Some(why) = conv_refusal {
                names.insert(why.to_string());
                continue;
            }
            if !super::gpudetile::available() {
                names.insert(name::IMAGE_GPU_DETILE_UNAVAILABLE.to_string());
                continue;
            }
            if self.two_homes_at("device_layer", p.base, start + lo, start + hi) {
                if !self.carrying() {
                    names.insert(name::IMAGE_TWO_HOMES.to_string());
                    continue;
                }
                // G487 carry (live): both homes keep their own image; this one is made from memory once the other home's newer bytes are in it.
                self.carry_two_homes(io, p.base, GuestRange { base: start + lo, len: hi - lo });
            }
            match device_layer(io.arena, p.base, layout, p.view.as_ref(), layer) {
                Ok(l) => layers.push(l),
                Err(n) => {
                    names.insert(n.to_string());
                }
            }
        }
        if layers.is_empty() {
            return Ok(None);
        }
        let c = self.device();
        let mut at = 0u64;
        for l in &mut layers {
            for (r, w) in &mut l.mips {
                // (A held 16-bit depth has its held texels first, then the detiled guest texels: `depth_formats::guest_offset`.)
                r.buffer_offset = at;
                at += depth_formats::extra_bytes(conv, r) + super::gpudetile::slot_bytes(w[7]);
            }
        }
        let (buffer, memory, addr) = c.device_buffer_addressed(at, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC).map_err(|e| {
            crate::warn!("native images: device staging {at} bytes: {e}");
            name::IMAGE_UPLOAD
        })?;
        self.hold(super::memstat::Kind::Upload, buffer, memory, at);
        let mut jobs = Vec::new();
        let mut regions = Vec::new();
        for l in &layers {
            io.rec.buffer_use(l.src, Use::Read);
            let src = c.buffer_address(l.src.buffer).wrapping_add(l.src.offset).wrapping_sub(l.lo);
            for (r, w) in &l.mips {
                jobs.push(super::gpudetile::Job { src, dst: addr + depth_formats::guest_offset(conv, r), words: *w });
                regions.push(*r);
            }
            done.insert(l.layer);
        }
        super::gpudetile::record(io.rec.cmd(), &jobs)?;
        // The detiled guest words of a held depth become the held texels (24-bit: in place; 16-bit: into the region's held part) (`gpudetile::record` ends with its barrier).
        super::super::gpuword::record(io.rec.cmd(), &depth_formats::word_jobs(conv, depth_formats::Way::ToHeld, addr, &regions))?;
        Ok(Some((buffer, regions)))
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Evaluate the create offer in run-all replay. The queries neither allocate
    /// images nor record GPU work. The strict observer only uses prior reports.
    pub(super) fn observe_create_request(&self, req: &Request, samples: u32, locations: bool, wants_twin: bool, work: super::super::issue::allwhy::ImageWork,
        evidence: &mut super::super::issue::allwhy::Evidence) {
        let twin = if D::WHAT_IF && samples == 1 && !req.volume && crate::gpu::vk::image_format_list() {
            srgbpair::byte_sample_format(req.format, req.volume, req.layers, req.levels)
                .or_else(|| if wants_twin { tsharp::srgb_twin(req.format).or_else(|| srgbpair::unorm_couple_of(req.format)) } else { None })
        } else { None };
        self.observe_create_request_with(req, samples, locations, twin, work, evidence, crate::gpu::offer::current(),
            || ctx().storage_image_multisample,
            || crate::gpu::vk::try_ctx().map(|c| unsafe {
                c.instance.get_physical_device_format_properties(c.pdev, req.format)
            }.optimal_tiling_features),
            |query| fetch_image_offer(query, crate::gpu::vk::try_ctx().ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?),
        );
    }

    fn observe_create_request_with(&self, req: &Request, samples: u32, locations: bool, twin: Option<vk::Format>,
        work: super::super::issue::allwhy::ImageWork, evidence: &mut super::super::issue::allwhy::Evidence,
        device: Option<&crate::gpu::offer::Offer>, storage_msaa: impl FnOnce() -> bool,
        query_features: impl FnOnce() -> Option<vk::FormatFeatureFlags>,
        query_offer: impl Fn(ImageOfferQuery) -> Result<vk::ImageFormatProperties, vk::Result>,
    ) {
        let diag = &self.contents.ledger.diagnostics;
        let visit = |rule, outcome, reason| diag.what_if(|v| v.check(rule, 0, outcome, None, reason));
        let extent_fits = |cube| device.map(|offer| req.extent_fits(offer, cube));
        let cube_shape = createinfo::cube_shape(req.cube, req.volume, req.depth, req.layers, req.width, req.height);
        let mut features = diag.state().and_then(|out| out.format_features.get(&req.format.as_raw())).copied();
        if features.is_none() {
            diag.what_if(|v| {
                // VkFormatProperties: optimalTilingFeatures describes VK_IMAGE_TILING_OPTIMAL.
                features = wi::cached_features(v, req.format, query_features);
            });
        }
        let Some(features) = features else {
            diag.what_if(|v| {
                wi::blocked(v, &[wi::FORMAT_OFFER], "actual_format_features");
                if samples > 1 {
                    wi::blocked(v, &[wi::MSAA_OFFER_CACHE], "sample_count_create_usage_and_flags");
                } else if cube_shape {
                    wi::blocked(v, &[wi::CUBE_OFFER_CACHE], "cube_create_usage");
                }
            });
            let plain = extent_fits(false);
            let cube = extent_fits(true);
            let effective = if req.cube { Some(true) } else if samples > 1 || !cube_shape { Some(false) } else { None };
            visit(wi::CUBE_EXTENT_SELECTOR, Outcome::Unresolved("actual_format_features"), None);
            let extent = match effective {
                Some(true) => cube,
                Some(false) => plain,
                None if plain == cube => plain,
                None => None,
            };
            createinfo::observe_extent(extent, evidence, visit);
            visit(w::CREATE_USAGE, Outcome::Unresolved("actual_format_features"), None);
            evidence.unevaluated("image_create:actual_format_features");
            return;
        };
        let basic_usage = createinfo::usage_by_features(features, req.format, req.volume && !req.target);
        let missing_sample_offer = std::cell::Cell::new(false);
        let ms = (samples > 1).then(|| {
            let depth = vkformat::is_depth_stencil(req.format);
            let attach = features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) && !is_compressed(req.format);
            let uint = format_table::color(req.format).filter(|f| !f.compressed()).and_then(|f| msaaimg::uint_format(f.block.bytes)).is_some();
            msaaimg::shape(samples, depth, locations, attach, storage_msaa(), uint, |usage, flags| {
                let mut counts = if D::WHAT_IF { None } else { msaaimg::observed_sample_counts(req.format, usage, flags) };
                diag.what_if(|v| {
                    let query = ImageOfferQuery { format: req.format, kind: vk::ImageType::TYPE_2D, usage, flags, twin: None };
                    // VkImageFormatProperties: "sampleCounts is a bitmask" of the supported counts.
                    counts = cached_image_offer(v, query, &query_offer).map(|properties| {
                        properties.map_or(vk::SampleCountFlags::empty(), |info| info.sample_counts)
                    });
                    msaa_offer(v, samples, usage, flags, counts);
                });
                counts.unwrap_or_else(|| {
                    missing_sample_offer.set(true);
                    vk::SampleCountFlags::empty()
                })
            })
        });
        let (usage, msaa_flags) = ms.as_ref().and_then(|shape| shape.as_ref().ok())
            .map_or((basic_usage, vk::ImageCreateFlags::empty()), |shape| (shape.usage, shape.flags));
        diag.what_if(|v| format_offer(v, usage, features));
        if missing_sample_offer.get() {
            visit(w::CREATE_MSAA, Outcome::Unresolved("observed_sample_count_offer"), None);
            evidence.image_pending(work, super::super::issue::allwhy::ImageCheck::SampleCountOffer);
            let plain = extent_fits(false);
            visit(wi::CUBE_EXTENT_SELECTOR, Outcome::Unresolved("observed_sample_count_offer"), None);
            createinfo::observe_usage_and_extent(None, features, plain, evidence, visit);
            return;
        }
        let mut cube_limits = None;
        if ms.is_none() && cube_shape {
            let mut limits = if D::WHAT_IF { None } else {
                self.active.cube_limits.get(&(req.format.as_raw(), usage.as_raw())).copied()
                    .map(|limits| limits.map(|(extent, layers, mips)| createinfo::CubeLimits { extent, layers, mips }))
            };
            diag.what_if(|v| {
                let query = ImageOfferQuery { format: req.format, kind: vk::ImageType::TYPE_2D, usage,
                    flags: vk::ImageCreateFlags::CUBE_COMPATIBLE, twin: None };
                limits = cached_image_offer(v, query, &query_offer).map(|report| report.map(reported_cube_limits));
                cube_offer(v, req, usage, limits);
            });
            let Some(limits) = limits else {
                visit(w::CREATE_CUBE, Outcome::Unresolved("observed_cube_limits"), None);
                evidence.image_pending(work, super::super::issue::allwhy::ImageCheck::CubeOffer);
                let (plain, cube) = (extent_fits(false), extent_fits(true));
                visit(wi::CUBE_EXTENT_SELECTOR, Outcome::Unresolved("observed_cube_limits"), None);
                let known = if req.cube || plain == cube { cube } else { None };
                createinfo::observe_usage_and_extent(Some(usage), features, known, evidence, visit);
                return;
            };
            cube_limits = limits;
        }
        createinfo::observe_request_with(req, features, |_| cube_limits, |cube| {
            let general = extent_fits(cube);
            let mut extent = general.into();
            diag.what_if(|v| {
                let mut flags = if cube { vk::ImageCreateFlags::CUBE_COMPATIBLE } else { msaa_flags };
                // A colour target's volume is made with `2D_ARRAY_COMPATIBLE` (`createinfo::decide_with_cube`): the device is asked for that image.
                if req.volume && req.target {
                    flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
                }
                // A volume is also made `2D_VIEW_COMPATIBLE` where the device offers a 2D view of a volume (`createinfo::view2d_flag`).
                flags |= createinfo::view2d_flag(req.volume, &super::view_offer());
                let plain = ImageOfferQuery { format: req.format, kind: req.kind(), usage, flags, twin: None };
                let get_plain = |v: &mut w::Visits| cached_image_offer(v, plain, &query_offer);
                let offer = if let Some(twin) = twin {
                    // As in srgb_pair_for, an unoffered pair falls back to
                    // the plain image. Sparse creation has its own checks.
                    let mutable = ImageOfferQuery { flags: flags | vk::ImageCreateFlags::MUTABLE_FORMAT, twin: Some(twin), ..plain };
                    match cached_image_offer(v, mutable, &query_offer) {
                        Some(Some(info)) if reported_cube_limits(info).fits(req.width, req.height, req.layers, req.levels) => Some(Some(info)),
                        Some(_) => get_plain(v),
                        None => None,
                    }
                } else {
                    get_plain(v)
                };
                extent = observe_extent_offer(v, req, cube, general, offer);
            });
            extent
        }, ms, evidence, visit);
    }
}

/// The census name of a layer made from memory over bytes another image holds newer (`carry_two_homes`, G487 carry): `stand_in:two_homes_owed`.
pub(in crate::gpu::native_frame::images) const TWO_HOMES_OWED: &str = "two_homes_owed";
/// The census name of a two-homes write-back the store refused (`carry_two_homes`, unit N2b): the layer is made from the memory as it stands.
pub(in crate::gpu::native_frame::images) const TWO_HOMES_UNSYNCED_OWED: &str = "two_homes_unsynced_owed";

/// Takes the names of a read refused because the bytes are a GPU write out of `names`; true when either was there.
///
/// Both names say the same thing: the CPU's bytes under the range are not the device's, the device wrote (or is writing) them. The saved
/// host names it `desc_gpu_written_load`; the live host names it `desc_block_gpu_written` (a descriptor word a pending GPU write covers
/// with no newer CP word, `live::Mem::apply`). In both the layer is put in the image's order on the device, after that write
/// (`linear_device_copies`, `NativeImages::device_layers`), instead of being refused. Cost: two set lookups a created image; nothing a draw.
fn take_pending_write_name(names: &mut BTreeSet<String>) -> bool {
    let saved = names.remove(super::compute::refusal::DESC_GPU_WRITTEN_LOAD);
    let live = names.remove(crate::gpu::native_frame::live::name::DESC_BLOCK_GPU_WRITTEN);
    saved || live
}

/// The history's own pieces of the holder over the overlap, as the two-homes line names them: `[v<version> <bytes> q<queue>#<seq> batch=<timeline>/<value>
/// <phase> <content> current=<bool>]`, the first four. This is `History::image_pieces_over`, read only.
fn two_homes_pieces(pieces: &[super::version::ImagePiece]) -> String {
    let each: Vec<String> = pieces.iter().take(4).map(|p| format!("[v{} {:#x}+{:#x} q{}#{} batch={:?}/{} {:?} {:?} current={}]",
        p.version.0, p.bytes.base, p.bytes.len, p.op.at.queue, p.op.at.seq, p.op.batch.timeline, p.op.batch.value, p.phase, p.content, p.current)).collect();
    format!("{}{}", each.join(""), if pieces.len() > 4 { format!("+{}more", pieces.len() - 4) } else { String::new() })
}

/// Whether the `two_homes` line for `key` may print: not before for the same site, asking base and holder, and fewer than 32 in all.
fn claim_two_homes_line(seen: &mut Vec<(&'static str, u64, u64)>, key: (&'static str, u64, u64)) -> bool {
    if seen.len() >= 32 || seen.contains(&key) { return false; }
    seen.push(key);
    true
}

#[cfg(test)]
mod route_tests {
    use super::*;

    use crate::gpu::native_frame::compute::refusal::DESC_GPU_WRITTEN_LOAD;
    use crate::gpu::native_frame::detile::{NativeLayout, Pipes, SurfaceDesc};
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    use crate::gpu::native_frame::issue::seam::{Arena, BufRef};
    use crate::gpu::native_frame::live::name::DESC_BLOCK_GPU_WRITTEN;

    #[test]
    fn two_homes_line_is_capped_and_says_who_holds_the_bytes() {
        use ash::vk::Handle;
        // The cap: once per (site, asking base, holder), 32 lines in all.
        let mut seen = Vec::new();
        assert!(claim_two_homes_line(&mut seen, ("a", 1, 2)));
        assert!(!claim_two_homes_line(&mut seen, ("a", 1, 2)));
        assert!(claim_two_homes_line(&mut seen, ("b", 1, 2)));
        for n in 0..40u64 { claim_two_homes_line(&mut seen, ("c", n, 0)); }
        assert_eq!(seen.len(), 32);
        assert!(!claim_two_homes_line(&mut seen, ("d", 99, 99)));

        // A made-up two-homes case: another image holds a completed GPU write over 16 KiB at `other`.
        const ASK: u64 = 0x1000_0000;
        let other = 0x2000_0000u64;
        let mut store = NativeImages::new();
        let native = NativeLayout::for_game(&SurfaceDesc {
            sw_mode: 27, format: 56, width: 64, height: 64, levels: 1, slices: 1, linear_pitch: None,
        }).unwrap();
        let size = native.slice_size;
        let mut held = crate::gpu::native_frame::images::tests::refill::entry(other, native, vk::Format::R8G8B8A8_UNORM, Made::Texture, 1, 1);
        held.image = vk::Image::from_raw(0x2a2);
        store.contents.ledger.history.fixture_image_write(held.image, other);
        store.surf_insert(other, held);

        // The answer is yes over the holder's bytes, and the line names the asker, the holder, its format, size, home and the history's yes.
        assert!(store.two_homes_at("test_site", ASK, other, other + 0x1000));
        let text = store.two_homes_text("test_site", ASK, (other, other + 0x1000), other);
        for part in ["NFRAME LIVE two_homes", "site=test_site", "ask=0x10000000[not_in_store]", "holder=0x20000000[R8G8B8A8_UNORM 64x64x1lv",
            "image=0x2a2", "overlap=0x20000000..0x20001000", "history_piece=true", "history_versions=true",
            "pieces=[v", "0x20000000+0x1000 q0#1 batch=Queue(0)/1 Recorded Native current=true]"] {
            assert!(text.contains(part), "{part} missing from {text}");
        }
        // Must change nothing: the answer is the same asked again, a request off the holder's bytes is no, and the holder asking for itself is no.
        assert!(store.two_homes_at("test_site", ASK, other, other + 0x1000));
        assert!(!store.two_homes_at("test_site", ASK, other + size + 0x1000, other + size + 0x2000));
        assert!(!store.two_homes_at("test_site", other, other, other + 0x1000));
    }

    /// G487 carry: the one fact every carry arm of the image creation asks. Live carry only: off by default, and off again under the run-all
    /// stand-ins, whatever `carry` says. A two-homes overlap is the same question with carry on or off (`two_homes_at` does not read it).
    #[test]
    fn n20n2_carrying_is_live_carry_and_never_the_standins() {
        let mut s = NativeImages::new();
        assert!(!s.carrying(), "off by default");
        s.stand.carry = true;
        assert!(s.carrying());
        s.stand.on = true;
        assert!(!s.carrying(), "the run-all stand-ins are not carry");
        s.stand.on = false;
        s.stand.carry = false;
        assert!(!s.carrying());
    }

    /// G487 carry (unit N2b): `carry_two_homes` remembers the range it wrote the other home back over, for the command that wrote it back only, so
    /// `carry_home_resolved` (the hook of `carry_plan` and `carry_stencil_plan`) answers yes for that range and any part of it, no for a range it did not cover
    /// whole, no for the next command or frame, and no with carry off or the run-all stand-ins on. It counts the layer owed once per call.
    #[test]
    fn n20n2b_carry_two_homes_remembers_the_range_it_wrote_back_for_this_command_only() {
        use crate::gpu::native_frame::issue::seam::fakes::{HoleList, NoteRecorder};
        const BASE: u64 = 0x1000_0000;
        let arena = OneRun { base: BASE, bytes: vec![0; 0x4000], save_holes: Vec::new() };
        let range = GuestRange { base: BASE + 0x1000, len: 0x2000 };
        let (lo, hi) = (range.base, range.base + range.len);
        let mut s = NativeImages::new();
        s.stand.carry = true;
        assert!(!s.carry_home_resolved(BASE, lo, hi), "nothing was written back yet");
        let (mut rec, mut holes) = (NoteRecorder::default(), HoleList::default());
        s.carry_two_homes(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, BASE, range);
        assert!(s.carry_home_resolved(BASE, lo, hi), "the range itself");
        assert!(s.carry_home_resolved(BASE, lo + 0x100, hi - 0x100), "a part of it");
        assert!(!s.carry_home_resolved(BASE, lo - 0x100, hi), "a range that starts before it");
        assert!(!s.carry_home_resolved(BASE, lo, hi + 0x100), "a range that ends after it");
        assert_eq!(s.stand.notes.iter().filter(|(k, _)| k == &format!("stand_in:{TWO_HOMES_OWED}")).count(), 1);
        // Must change nothing: another command or frame meets the history again, and neither carry off nor the stand-ins resolve anything.
        s.contents.ledger.cmd += 1;
        assert!(!s.carry_home_resolved(BASE, lo, hi), "the next command");
        s.contents.ledger.cmd -= 1;
        s.contents.frame_no += 1;
        assert!(!s.carry_home_resolved(BASE, lo, hi), "the next frame");
        s.contents.frame_no -= 1;
        assert!(s.carry_home_resolved(BASE, lo, hi));
        s.stand.on = true;
        assert!(!s.carry_home_resolved(BASE, lo, hi), "run-all stand-ins are not carry");
        s.stand.on = false;
        s.stand.carry = false;
        assert!(!s.carry_home_resolved(BASE, lo, hi), "carry off");
    }

    /// G487 carry (unit N2c, the colour-to-depth handoff): a new image over memory another image holds newer bytes of has the other home written back
    /// before its creation fill reads any byte (`carry_creation_homes`), once per layer window per command, counted `stand_in:two_homes_owed`. A plan whose
    /// memory no other image holds, and a second ask in the same command, write and count nothing more.
    #[test]
    fn n20n2c_a_creation_over_another_images_newer_bytes_writes_the_other_home_back_once() {
        use crate::gpu::native_frame::issue::seam::fakes::{HoleList, NoteRecorder};
        use ash::vk::Handle as _;
        const OTHER: u64 = 0x2000_0000;
        let desc = SurfaceDesc { sw_mode: 27, format: 56, width: 64, height: 64, levels: 1, slices: 1, linear_pitch: None };
        let layout = NativeLayout::for_game(&desc).unwrap();
        let size = layout.slice_size;
        let plan = |base: u64| Plan {
            base, format: vk::Format::D32_SFLOAT, width: 64, height: 64, levels: 1, layers: 1, sw_mode: 27, cube: false, volume: false, depth: 1,
            made: Made::Depth, layout: NativeLayout::for_game(&desc), slice_extent: None, start_hole: None, stencil_hole: false, depth_layout: None,
            stencil_plane: None, view: None, dcc_saved: false, dcc_clear: None, skip_layers: 0, samples: 1, locations: false,
        };
        let mut s = NativeImages::new();
        let mut held = crate::gpu::native_frame::images::tests::refill::entry(OTHER, layout.clone(), vk::Format::R8G8B8A8_UNORM, Made::Texture, 1, 1);
        held.image = vk::Image::from_raw(0x2a2);
        s.contents.ledger.history.fixture_image_write(held.image, OTHER);
        s.surf_insert(OTHER, held);
        let arena = OneRun { base: OTHER, bytes: vec![0; (3 * size) as usize], save_holes: Vec::new() };
        let owed = |s: &NativeImages| s.stand.notes.iter().filter(|(k, _)| k == &format!("stand_in:{TWO_HOMES_OWED}")).count();
        let run = |s: &mut NativeImages, base: u64| {
            let (mut rec, mut holes) = (NoteRecorder::default(), HoleList::default());
            let p = plan(base);
            let layout = p.layout.as_ref().unwrap();
            s.carry_creation_homes(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &p, layout);
        };
        // A depth image made over the colour image's bytes: the colour home is written back, once.
        s.stand.carry = true;
        run(&mut s, OTHER + 0x1000);
        assert_eq!(owed(&s), 1, "{:?}", s.stand.notes);
        assert!(s.carry_home_resolved(OTHER + 0x1000, OTHER + 0x1000, OTHER + 0x1000 + size));
        run(&mut s, OTHER + 0x1000);
        assert_eq!(owed(&s), 1, "the same command asks again: nothing more is written back or counted");
        // Must change nothing: memory no other image holds, and the holder asking for itself.
        run(&mut s, OTHER + 8 * size);
        run(&mut s, OTHER);
        assert_eq!(owed(&s), 1);
    }

    /// A run whose bytes a GPU write covers: the read is refused by the given name (the saved host's or the live host's), the device holds the bytes.
    pub(super) struct Pending(pub(super) OneRun, pub(super) &'static str);

    #[test]
    fn compare_snapshot_upload_requires_a_clean_host_copy_in_one_generation() {
        let mut u = SnapshotUpload { before: 45, during: Some(45), source: InitialCopy::Host };
        assert_eq!(u.generation(45, true), Some(45));
        assert_eq!(u.generation(46, true), None);
        assert_eq!(u.generation(45, false), None);
        u.during = Some(46);
        assert_eq!(u.generation(45, true), None);
        assert_eq!(u.generation(46, true), None);
        u.during = Some(45);
        for source in [InitialCopy::None, InitialCopy::Device, InitialCopy::Saved] {
            u.source = source;
            assert_eq!(u.generation(45, true), None);
        }
    }

    #[test]
    fn compare_snapshot_upload_does_not_claim_a_write_or_refresh_a_partial_write() {
        let mut store = NativeImages::new();
        let ledger = &mut store.contents.ledger;
        ledger.track = true;
        let base = 0x40000;
        let k = (base, 0, 0);
        ledger.initialize_created_cell(k, Some(45));
        assert!(ledger.cover_full(&k) && !ledger.is_recorded(base) && !ledger.latest.contains_key(&base));
        ledger.record_command_write(base, 0, 0, (0, 1), Must::Nothing);
        ledger.record_command_write(base, 0, 0, (0, 1), Must::Rect { rect: (0, 0, 12, 12), extent: (24, 24) });
        assert!(ledger.is_recorded(base) && ledger.cover_full(&k));
        assert_eq!(ledger.snapshot_maps.get(&base), Some(&45));
        ledger.refuse_levels(base, 0, 0, (0, 1));
        assert!(!ledger.snapshot_maps.contains_key(&base));
        ledger.initialize_cell(k);
        ledger.record_command_write(base, 0, 0, (0, 1), Must::Nothing);
        assert!(!ledger.snapshot_maps.contains_key(&base));
    }

    impl Arena for Pending {
        fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
            self.0.locate(r)
        }
        fn read(&self, _r: GuestRange, _out: &mut [u8]) -> Result<(), &'static str> {
            Err(self.1)
        }
        fn save_hole(&self, r: GuestRange) -> Option<&str> {
            self.0.save_hole(r)
        }
        fn gpu_written(&self, _r: GuestRange) -> bool {
            true
        }
    }

    fn set(n: &[&str]) -> BTreeSet<String> {
        n.iter().map(|s| s.to_string()).collect()
    }

    /// Every value of the refusal a layer's read gives, through the real read of a layer: both names of a pending GPU write take the device route and
    /// leave no name; any other name stays and does not.
    #[test]
    fn a_layer_read_refused_by_either_pending_write_name_takes_the_device_route() {
        let layout = NativeLayout::new_evidence(&SurfaceDesc { sw_mode: 27, format: 56, width: 256, height: 128, levels: 1, slices: 1, linear_pitch: None }, Pipes::NonRbPlus { pipes_log2: 4 }).unwrap();
        let base = 0x10_0000u64;
        for (refused, takes) in [(DESC_GPU_WRITTEN_LOAD, true), (DESC_BLOCK_GPU_WRITTEN, true), ("arena_gap", false), ("desc_block_unreadable", false)] {
            let arena = Pending(OneRun { base, bytes: vec![0; 2 * layout.slice_size as usize], save_holes: Vec::new() }, refused);
            let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
            let done = upload_layers_from(0, base, 2, &layout, None, &arena, &mut names, &mut staging, &mut regions);
            assert!(done.is_empty(), "{refused}: nothing read");
            assert_eq!(names, set(&[refused]), "{refused}");
            assert_eq!(take_pending_write_name(&mut names), takes, "{refused}");
            assert_eq!(names, if takes { BTreeSet::new() } else { set(&[refused]) }, "{refused}: a taken name is gone, another stays");
            // The device route then serves the layer (as for the saved name): the layer's source is located and put in the image's order.
            if takes {
                let l = device_layer(&arena, base, &layout, None, 1).unwrap();
                assert_eq!((l.layer, l.src.offset), (1, layout.slice_size));
            }
        }
    }

    /// Must change nothing: names that are not a pending write stay as they were; both names at once are both taken; the saved name still is.
    #[test]
    fn other_names_stay_and_both_pending_write_names_go_together() {
        let mut none = BTreeSet::new();
        assert!(!take_pending_write_name(&mut none) && none.is_empty());
        let mut other = set(&["read_before_write", "image_two_homes", "desc_block_gpu_written_x"]);
        assert!(!take_pending_write_name(&mut other));
        assert_eq!(other, set(&["read_before_write", "image_two_homes", "desc_block_gpu_written_x"]));
        let mut mixed = set(&[DESC_BLOCK_GPU_WRITTEN, "read_before_write"]);
        assert!(take_pending_write_name(&mut mixed));
        assert_eq!(mixed, set(&["read_before_write"]));
        let mut both = set(&[DESC_GPU_WRITTEN_LOAD, DESC_BLOCK_GPU_WRITTEN, "image_two_homes"]);
        assert!(take_pending_write_name(&mut both));
        assert_eq!(both, set(&["image_two_homes"]));
        let mut saved = set(&[DESC_GPU_WRITTEN_LOAD]);
        assert!(take_pending_write_name(&mut saved) && saved.is_empty());
    }
}

#[cfg(test)]
#[path = "wifimg_create_witnesses.rs"]
mod witnesses;
#[cfg(test)]
pub(in crate::gpu::native_frame) use witnesses::wifimg_create_witnesses;

#[cfg(test)]
#[path = "fiximga_witnesses.rs"]
mod fiximga;
#[cfg(test)]
pub(crate) use fiximga::{cube_extent_domains, fiximga_domains, fiximga_witnesses, fixm2a2_writer_batches};

#[cfg(test)]
mod guest_home_tests {
    use super::{HostFillFacts, host_whole_fill};

    const HOST: HostFillFacts = HostFillFacts { depth: false, whole: true, sparse: false, start_hole: false, saved: false, device: false,
        device_value: false, pattern: false, named: false, outside: false, stencil: false, regions: 3 };

    #[test]
    fn only_host_copies_of_guest_bytes_over_every_layer_are_a_guest_fill() {
        assert!(host_whole_fill(HOST));
        let not: [(&str, HostFillFacts); 12] = [
            ("depth", HostFillFacts { depth: true, ..HOST }),
            ("a layer not read", HostFillFacts { whole: false, ..HOST }),
            ("sparse or dense zero route", HostFillFacts { sparse: true, ..HOST }),
            ("start hole", HostFillFacts { start_hole: true, ..HOST }),
            ("saved texels", HostFillFacts { saved: true, ..HOST }),
            ("device-made layers", HostFillFacts { device: true, ..HOST }),
            ("non-resident device value", HostFillFacts { device_value: true, ..HOST }),
            ("hole pattern", HostFillFacts { pattern: true, ..HOST }),
            ("a named hole", HostFillFacts { named: true, ..HOST }),
            ("levels outside the view", HostFillFacts { outside: true, ..HOST }),
            ("a stencil plane", HostFillFacts { stencil: true, ..HOST }),
            ("no copy at all", HostFillFacts { regions: 0, ..HOST }),
        ];
        for (why, f) in not {
            assert!(!host_whole_fill(f), "{why}");
        }
    }
}
