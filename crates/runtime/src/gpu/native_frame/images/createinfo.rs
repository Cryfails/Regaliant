//! What a new image is made with: the `VkImageCreateInfo` of a surface, the contents it starts with, and what a failed create is
//! named, as pure functions of the plan and the device's offer (no device call here; `NativeImages::create_spec` is the one place
//! that asks the device, and it passes the answers in). The tests (`tests/createinfo.rs`) pass made-up offers.
//!
//! No new behaviour: these are the decisions `create.rs` made inline, in the same order, with the same driver calls (one
//! `vkGetPhysicalDeviceFormatProperties` per image, one `vkGetPhysicalDeviceImageFormatProperties` per (format, usage) pair that is cube
//! compatible, the first time). Cost per frame: none (a handful of integer tests per image made, no allocation).
//!
//! Vulkan spec, VkImageCreateInfo valid usage (the rules the create info follows; `valid_usage_violation` is the checker the tests
//! hold every create info to):
//! - "If imageType is VK_IMAGE_TYPE_2D, extent.depth must be 1" and "If imageType is VK_IMAGE_TYPE_3D, arrayLayers must be 1".
//! - "mipLevels must be less than or equal to floor(log2(max(extent.width, extent.height, extent.depth))) + 1".
//! - "initialLayout must be VK_IMAGE_LAYOUT_UNDEFINED or VK_IMAGE_LAYOUT_PREINITIALIZED"; the images are made UNDEFINED.
//! - "If samples is not VK_SAMPLE_COUNT_1_BIT": a one-sample image is made by `decide`; a multisampled one by `decide_msaa`, with the count the device lists (`msaaimg::shape`).
//! - VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT: "imageType must be VK_IMAGE_TYPE_2D, extent.width and extent.height must be equal,
//!   arrayLayers must be greater than or equal to 6".
//! - Usage and format features: an image of tiling OPTIMAL may be used as STORAGE only if the format's `optimalTilingFeatures`
//!   contain `VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT`, and as COLOR_ATTACHMENT only if they contain
//!   `VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT` (`vkGetPhysicalDeviceFormatProperties`, `VkFormatProperties`).
//! The engine's own rules on top (the game's code in `create.rs` as it was written): no COLOR_ATTACHMENT for a volume a texture made or for a
//! block-compressed format. A volume made as a colour target's image (`Request::target`) has COLOR_ATTACHMENT and `2D_ARRAY_COMPATIBLE`:
//! a 2D array view of its slices is a framebuffer attachment (`VkImageViewCreateInfo`, "Such an image view can be used as a framebuffer attachment"),
//! and the device is asked once per (format, usage) whether it makes such an image (`volume_target_offer`).

use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::native_frame::images::*;
use rdna::seal::{Evaluation, EvaluationPolicy, Off as SealOff};
use crate::gpu::native_frame::issue::allwhy::Evidence;
use crate::gpu::native_frame::issue::allwhy::what_if::{Outcome, wifimg as w};

/// What a create asks, from the plan alone.
#[derive(Clone, Copy, Debug)]
pub(in crate::gpu::native_frame::images) struct Request {
    pub format: vk::Format,
    /// A `TYPE_3D` image of `depth` slices.
    pub volume: bool,
    /// A cube T# made it.
    pub cube: bool,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub levels: u32,
    pub layers: u32,
    /// The volume is a colour target's image (`ColorForm::Volume`): it is made with the colour attachment usage and `2D_ARRAY_COMPATIBLE`, so a 2D array view of
    /// its slices is a framebuffer attachment (Vulkan, `VkImageViewCreateInfo`: "Such an image view can be used as a framebuffer attachment"). False for every
    /// other image, a volume a texture made included.
    pub target: bool,
}

impl Request {
    pub(in crate::gpu::native_frame::images) fn of(p: &Plan) -> Request {
        Request { format: p.format, volume: p.volume, cube: p.cube, width: p.width, height: p.height, depth: p.depth, levels: p.levels, layers: p.layers, target: p.volume && p.made == Made::Color }
    }

    pub(in crate::gpu::native_frame::images) fn kind(&self) -> vk::ImageType {
        if self.volume { vk::ImageType::TYPE_3D } else { vk::ImageType::TYPE_2D }
    }

    pub(in crate::gpu::native_frame::images) fn extent_fits(&self, offer: &crate::gpu::offer::Offer, cube: bool) -> bool {
        offer.image_extent_fits(self.kind(), cube, [self.width, self.height, self.depth], self.layers)
    }
}

/// What the device says of cube compatible 2D optimal images of one (format, usage): `maxExtent` (the smaller side),
/// `maxArrayLayers`, `maxMipLevels` of `vkGetPhysicalDeviceImageFormatProperties` with `CUBE_COMPATIBLE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct CubeLimits {
    pub extent: u32,
    pub layers: u32,
    pub mips: u32,
}

impl CubeLimits {
    /// Vulkan, `vkGetPhysicalDeviceImageFormatProperties`: the image is within `maxExtent`, `maxArrayLayers`, `maxMipLevels`
    /// (VkImageCreateInfo valid usage: extent, arrayLayers and mipLevels must not exceed them for the flags used).
    pub(in crate::gpu::native_frame::images) fn fits(&self, width: u32, height: u32, layers: u32, levels: u32) -> bool {
        width <= self.extent && height <= self.extent && layers <= self.layers && levels <= self.mips
    }
}

/// The create info, as plain values (the `VkImageCreateInfo` is built from it by [`CreateSpec::info`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::gpu::native_frame::images) struct CreateSpec {
    pub flags: vk::ImageCreateFlags,
    pub image_type: vk::ImageType,
    pub format: vk::Format,
    pub extent: vk::Extent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: vk::SampleCountFlags,
    pub tiling: vk::ImageTiling,
    pub usage: vk::ImageUsageFlags,
    pub initial_layout: vk::ImageLayout,
    /// The image carries `CUBE_COMPATIBLE` (a CUBE view of it can be made).
    pub cube_ok: bool,
}

impl CreateSpec {
    /// The image carries `2D_VIEW_COMPATIBLE` (a 2D view of a 3D image can be made: VUID-VkImageViewCreateInfo-image-06728,
    /// VUID-VkDescriptorImageInfo-imageView-07796). The flag is the create info's own, so no second field can disagree with it.
    pub(in crate::gpu::native_frame::images) fn view2d_ok(&self) -> bool {
        self.flags.contains(vk::ImageCreateFlags::TYPE_2D_VIEW_COMPATIBLE_EXT)
    }

    pub(in crate::gpu::native_frame::images) fn info(&self) -> vk::ImageCreateInfo<'static> {
        vk::ImageCreateInfo::default()
            .flags(self.flags)
            .image_type(self.image_type)
            .format(self.format)
            .extent(self.extent)
            .mip_levels(self.mip_levels)
            .array_layers(self.array_layers)
            .samples(self.samples)
            .tiling(self.tiling)
            .usage(self.usage)
            .initial_layout(self.initial_layout)
    }
}

/// Whether an image is made cube compatible by its shape: a cube T# made it, or it is a 2D image of at least six layers whose width
/// and height are equal (see `cube_compatible`, `tsharp.rs`, for why every such array is made so).
pub(in crate::gpu::native_frame::images) fn cube_shape(cube: bool, volume: bool, depth: u32, layers: u32, width: u32, height: u32) -> bool {
    cube || (!volume && depth == 1 && layers >= 6 && width == height)
}

/// The usage of an image of a format whose `optimalTilingFeatures` are `features`: always SAMPLED, TRANSFER_SRC, TRANSFER_DST (the
/// engine reads, uploads, clears and copies every image); a depth or stencil format adds DEPTH_STENCIL_ATTACHMENT; a colour format
/// adds STORAGE where the device offers `STORAGE_IMAGE` and COLOR_ATTACHMENT where it offers `COLOR_ATTACHMENT`, never for a
/// block-compressed format; a volume a texture made never has COLOR_ATTACHMENT (`volume`: the image is such a volume; a volume made as a colour target's image,
/// `Request::target`, is asked with `false` and has the usage where the format's features offer it).
pub(in crate::gpu::native_frame::images) fn usage_by_features(features: vk::FormatFeatureFlags, format: vk::Format, volume: bool) -> vk::ImageUsageFlags {
    let mut u = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
    if vkformat::is_depth_stencil(format) {
        u |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    } else {
        if features.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) {
            u |= vk::ImageUsageFlags::STORAGE;
        }
        if features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) && !is_compressed(format) {
            u |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
    }
    if volume { u & !vk::ImageUsageFlags::COLOR_ATTACHMENT } else { u }
}

/// The usage of an image made for the attachment feedback loop: `usage` with ATTACHMENT_FEEDBACK_LOOP when `wanted` (a feedback remake of an image that is
/// no volume: a colour image of any sample count, or a depth/stencil image of one sample), the device offers the loop (`Capabilities::attachment_feedback_loop`), the
/// usage has COLOR_ATTACHMENT or DEPTH_STENCIL_ATTACHMENT and SAMPLED (Vulkan, VUID-VkRenderingAttachmentInfo-imageView-10780: the loop's usage bit
/// with either attachment usage, and SAMPLED or INPUT_ATTACHMENT; "VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT specifies that the image can be used as a
/// color or depth/stencil attachment with feedback loop enabled"), and the device lists the usage for the shape (`listed`, one
/// `vkGetPhysicalDeviceImageFormatProperties` call, asked only then: it says whether the shape is offered and with which sample counts, which must hold
/// `samples`). Else `usage` itself: every other image is made as before.
pub(in crate::gpu::native_frame::images) fn feedback_usage(usage: vk::ImageUsageFlags, wanted: bool, loop_offered: bool, samples: vk::SampleCountFlags,
    listed: impl FnOnce(vk::ImageUsageFlags) -> Option<vk::SampleCountFlags>) -> vk::ImageUsageFlags {
    let attachment = usage.intersects(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT);
    if !wanted || !loop_offered || !attachment || !usage.contains(vk::ImageUsageFlags::SAMPLED) {
        return usage;
    }
    let with = usage | vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
    if listed(with).is_some_and(|counts| counts.contains(samples)) { with } else { usage }
}

/// The create flag of a 2D view of a 3D image (Vulkan, VK_EXT_image_2d_view_of_3d): `VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT` "specifies that the image
/// can be used to create a VkImageView of type VK_IMAGE_VIEW_TYPE_2D", and a 2D view of a 3D image in a descriptor needs the flag on the image
/// (VUID-VkDescriptorImageInfo-imageView-07796) and, for a sampled or combined descriptor, the `sampler2DViewOf3D` feature, for a storage descriptor
/// the `image2DViewOf3D` feature (`features.adoc`: "if the image is created using VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT"). So the flag is set
/// on a volume where the device offers either feature (`offer`: the device's own report, `images::view_offer`) and on nothing else. The image type must
/// be 3D (VUID-VkImageCreateInfo-flags-07755: `volume`) and no sparse flag may go with it (VUID-VkImageCreateInfo-imageType-10197: the sparse route
/// makes its image from the create info without this flag, `create.rs`). With neither feature offered no image carries it and every 2D view of a
/// volume stays refused by name (`translate::declared_view_offered`). A pure function of the plan and the report: no device call, no per-frame cost.
pub(in crate::gpu::native_frame::images) fn view2d_flag(volume: bool, offer: &rdna::translate::ViewOffer) -> vk::ImageCreateFlags {
    if volume && (offer.sampled_2d_of_3d || offer.storage_2d_of_3d) {
        vk::ImageCreateFlags::TYPE_2D_VIEW_COMPATIBLE_EXT
    } else {
        vk::ImageCreateFlags::empty()
    }
}

/// The create flags the sparse route is asked with: `flags` without `2D_VIEW_COMPATIBLE`, which Vulkan forbids with a sparse flag
/// (VUID-VkImageCreateInfo-imageType-10197). Every other flag stays (a cube or `2D_ARRAY_COMPATIBLE` image keeps its own sparse rules in `sparse/attempt.rs`).
pub(in crate::gpu::native_frame::images) fn sparse_create_flags(flags: vk::ImageCreateFlags) -> vk::ImageCreateFlags {
    flags & !vk::ImageCreateFlags::TYPE_2D_VIEW_COMPATIBLE_EXT
}

/// What the entry of a made image records as `view2d_ok`: the image was made from `spec` (so it carries the spec's flag) and was not made by the sparse
/// route (`sparse`: which makes its image from [`sparse_create_flags`]).
pub(in crate::gpu::native_frame::images) fn entry_view2d_ok(spec: &CreateSpec, sparse: bool) -> bool {
    spec.view2d_ok() && !sparse
}

/// The name of a 2D view of a volume asked of an image that was not made `2D_VIEW_COMPATIBLE` (a sparse volume, a volume made while the device offered
/// neither feature, or a remade image): Vulkan has no such view of it (VUID-VkImageViewCreateInfo-image-06728 for the view,
/// VUID-VkDescriptorImageInfo-imageView-07796 for its descriptor). Where the view is made (`view_in_with`) it is asked with [`view2d_refusal`].
pub(in crate::gpu::native_frame::images) const VIEW_2D_OF_3D_NOT_COMPATIBLE: &str = "image_view_2d_of_3d_image_not_compatible";

/// The refusal of a sampled or storage view of type `view_type` over an image that is a volume (`volume`) whose creation did (`view2d_ok`) or did not carry
/// `2D_VIEW_COMPATIBLE`; None for every other view (any view of a 2D image, a 3D or 2D-array view of a volume, a view of a target volume's attachment
/// purposes). Pure, one match.
pub(in crate::gpu::native_frame::images) fn view2d_refusal(volume: bool, view_type: vk::ImageViewType, sampled_or_storage: bool, view2d_ok: bool) -> Option<&'static str> {
    (volume && sampled_or_storage && view_type == vk::ImageViewType::TYPE_2D && !view2d_ok).then_some(VIEW_2D_OF_3D_NOT_COMPATIBLE)
}

/// The create info of a request on a device that offers `features` for the format and, for a cube compatible shape, whatever
/// `cube_limits(usage)` answers (asked only for such a shape, and only after the usage is known). A cube T# whose image the device
/// cannot make cube compatible is refused by name (`image_cube_compatible_unsupported`); a square array that only could be read as a
/// cube is made without the flag (a cube view of it is refused by the same name, `view_in`). One sample, OPTIMAL tiling and UNDEFINED
/// initial layout for every format and shape.
pub(in crate::gpu::native_frame::images) fn decide(req: &Request, features: vk::FormatFeatureFlags, cube_limits: impl FnOnce(vk::ImageUsageFlags) -> Option<CubeLimits>) -> Result<CreateSpec, &'static str> {
    decide_with_cube(req, features, &super::view_offer(), |usage| {
        cube_limits(usage).is_some_and(|limits| limits.fits(req.width, req.height, req.layers, req.levels))
    }, |required, cube_ok| cube_flags(&mut Evaluation::<SealOff>::off(), required, cube_ok))
}

#[inline(always)]
fn decide_with_cube(
    req: &Request, features: vk::FormatFeatureFlags, view: &rdna::translate::ViewOffer,
    cube_offered: impl FnOnce(vk::ImageUsageFlags) -> bool,
    flags_for: impl FnOnce(bool, bool) -> Result<vk::ImageCreateFlags, &'static str>,
) -> Result<CreateSpec, &'static str> {
    format_table::aspects(req.format).ok_or(name::IMAGE_FORMAT_USAGE)?;
    let usage = usage_by_features(features, req.format, req.volume && !req.target);
    let cube_ok = cube_shape(req.cube, req.volume, req.depth, req.layers, req.width, req.height)
        && cube_offered(usage);
    let mut flags = flags_for(req.cube, cube_ok)?;
    // Vulkan, VkImageCreateInfo: "VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT specifies that the image can be used to create a VkImageView of type
    // VK_IMAGE_VIEW_TYPE_2D or VK_IMAGE_VIEW_TYPE_2D_ARRAY" (VUID-VkImageCreateInfo-flags-00950: the image type must be 3D; VUID-09403: no sparse flag).
    if req.volume && req.target {
        flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
    }
    // A volume is also made 2D-view compatible where the device offers a 2D view of a volume in a descriptor (`view2d_flag`).
    flags |= view2d_flag(req.volume, view);
    Ok(CreateSpec {
        flags,
        image_type: req.kind(),
        format: req.format,
        extent: vk::Extent3D { width: req.width, height: req.height, depth: req.depth },
        mip_levels: req.levels,
        array_layers: req.layers,
        samples: vk::SampleCountFlags::TYPE_1,
        tiling: vk::ImageTiling::OPTIMAL,
        usage,
        initial_layout: vk::ImageLayout::UNDEFINED,
        cube_ok,
    })
}

pub(super) const CREATE_CUBE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/createinfo.rs::observe_request_with",
    check: "image.create.cube",
    part: "0",
    prerequisite: "plain request and known cube offer",
    ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_cube_flags<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, required: bool, cube_ok: bool,
) -> Result<vk::ImageCreateFlags, &'static str> {
    if cube_ok {
        rdna::decide!(P, evaluation, "image.create.cube.compatible", Ok(vk::ImageCreateFlags::CUBE_COMPATIBLE))
    } else if required {
        rdna::decide!(P, evaluation, "image.create.cube.required_unavailable", Err(name::IMAGE_CUBE_UNSUPPORTED))
    } else {
        rdna::decide!(P, evaluation, "image.create.cube.plain", Ok(vk::ImageCreateFlags::empty()))
    }
}

#[inline(always)]
fn cube_flags<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, required: bool, cube_ok: bool,
) -> Result<vk::ImageCreateFlags, &'static str> {
    let flags = decide_cube_flags(evaluation, required, cube_ok);
    rdna::consume_decision!(P, evaluation, "image.create.cube.consume", flags)
}

#[cfg(test)]
pub(in crate::gpu::native_frame::images) fn observe_request(req: &Request, features: vk::FormatFeatureFlags, cube_limits: impl FnOnce(vk::ImageUsageFlags) -> Option<CubeLimits>,
    extent_fits: impl FnOnce(bool) -> Option<bool>, msaa: Option<Result<msaaimg::Shape, &'static str>>, evidence: &mut Evidence) {
    observe_request_with(req, features, cube_limits, extent_fits, msaa, evidence, |_, _, _| {});
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame::images) enum ExtentCheck {
    Fits,
    OverLimit,
    FormatUnsupported,
    Missing,
}

impl From<Option<bool>> for ExtentCheck {
    fn from(fits: Option<bool>) -> Self {
        match fits {
            Some(true) => Self::Fits,
            Some(false) => Self::OverLimit,
            None => Self::Missing,
        }
    }
}

pub(super) const FORMAT_NOT_OFFERED: &str = "image_format_not_supported_by_device_report";

/// The create request as the native creation (`create.rs`, `create_with`) decides it: the multisample shape, then the format and cube
/// flags (`create_spec`), then the device's extent limits, then the format's features against the usage, stopping at the first
/// refusal. Only that stop is a failing rule; a later rule is the research pass's: its survey row is `earlier_create_predicate_refused`
/// and a refusal it finds is a research line (`Evidence::research`), never a failing rule, a root or a sealed outcome.
pub(in crate::gpu::native_frame::images) fn observe_request_with<E: Into<ExtentCheck>>(
    req: &Request, features: vk::FormatFeatureFlags, cube_limits: impl FnOnce(vk::ImageUsageFlags) -> Option<CubeLimits>,
    extent_fits: impl FnOnce(bool) -> E, msaa: Option<Result<msaaimg::Shape, &'static str>>, evidence: &mut Evidence,
    mut visit: impl FnMut(w::Rule, Outcome, Option<&'static str>),
) {
    let mut stop = None;
    let usage = match msaa {
        Some(Ok(shape)) => {
            visit(w::CREATE_MSAA, Outcome::Exact(true), None);
            Some((shape.usage, false))
        }
        Some(Err(why)) => {
            visit(w::CREATE_MSAA, Outcome::Exact(false), Some(why));
            evidence.failure(why);
            None
        }
        None => match decide(req, features, cube_limits) {
            Ok(spec) => {
                visit(w::CREATE_FORMAT, Outcome::Exact(true), None);
                visit(w::CREATE_CUBE, Outcome::Selector { taken: spec.cube_ok, route: "cube_compatible" }, None);
                Some((spec.usage, spec.cube_ok))
            }
            Err(why) => {
                let cube_failure = why == name::IMAGE_CUBE_UNSUPPORTED;
                visit(w::CREATE_FORMAT, Outcome::Exact(cube_failure), None);
                if cube_failure { visit(w::CREATE_CUBE, Outcome::Exact(false), Some(why)); }
                evidence.failure(why);
                stop = Some(why);
                // Cube compatibility does not change the usage requirement: the research pass asks the later rules on it.
                (why == name::IMAGE_CUBE_UNSUPPORTED).then(|| (usage_by_features(features, req.format, req.volume), true))
            }
        }
    };
    if let Some((usage, cube)) = usage {
        observe_usage_and_extent_after(stop, Some(usage), features, extent_fits(cube), evidence, visit);
    } else {
        visit(w::CREATE_USAGE, Outcome::Unresolved("image_create_usage_flags"), None);
        visit(w::CREATE_EXTENT, Outcome::Unresolved("image_create_extent_route"), None);
        evidence.unevaluated("image_create:usage_or_extent_flags");
    }
}

/// The extent and usage rules in the native order (`create_with`: the device's limits, then the format's features against the usage).
pub(in crate::gpu::native_frame::images) fn observe_usage_and_extent(usage: Option<vk::ImageUsageFlags>, features: vk::FormatFeatureFlags, extent_fits: impl Into<ExtentCheck>, evidence: &mut Evidence,
    visit: impl FnMut(w::Rule, Outcome, Option<&'static str>),
) {
    observe_usage_and_extent_after(None, usage, features, extent_fits, evidence, visit);
}

/// `stop`: the native refusal already made (the rules here are then the research pass's).
fn observe_usage_and_extent_after(stop: Option<&'static str>, usage: Option<vk::ImageUsageFlags>, features: vk::FormatFeatureFlags,
    extent_fits: impl Into<ExtentCheck>, evidence: &mut Evidence, mut visit: impl FnMut(w::Rule, Outcome, Option<&'static str>),
) {
    let stop = observe_extent_after(stop, extent_fits, evidence, &mut visit).or(stop);
    let refusal = usage.and_then(|usage| crate::gpu::offer::Offer::image_usage_refusal(usage, features));
    match (usage, stop) {
        (None, _) => visit(w::CREATE_USAGE, Outcome::Unresolved("image_create_usage_flags"), refusal),
        (Some(_), None) => {
            visit(w::CREATE_USAGE, Outcome::Exact(refusal.is_none()), refusal);
            if let Some(why) = refusal {
                evidence.failure(why);
            }
        }
        (Some(_), Some(native)) => {
            visit(w::CREATE_USAGE, Outcome::Unresolved(EARLIER_CREATE_REFUSED), refusal);
            if let Some(why) = refusal {
                evidence.research(format!("{why}: image create usage: after native stop at {native}"));
            }
        }
    }
}

/// The survey row of a create rule after the creation's native stop.
const EARLIER_CREATE_REFUSED: &str = "earlier_create_predicate_refused";

pub(in crate::gpu::native_frame::images) fn observe_extent(extent_fits: impl Into<ExtentCheck>, evidence: &mut Evidence,
    mut visit: impl FnMut(w::Rule, Outcome, Option<&'static str>),
) {
    let _ = observe_extent_after(None, extent_fits, evidence, &mut visit);
}

/// The extent rule; returns its refusal when it is the native stop (`stop` is `None`). After a stop the row is
/// `earlier_create_predicate_refused` and a refusal is a research line.
fn observe_extent_after(stop: Option<&'static str>, extent_fits: impl Into<ExtentCheck>, evidence: &mut Evidence,
    visit: &mut impl FnMut(w::Rule, Outcome, Option<&'static str>),
) -> Option<&'static str> {
    let (refusal, reason) = match extent_fits.into() {
        ExtentCheck::Fits => (None, None),
        ExtentCheck::OverLimit => (Some(name::IMAGE_OVER_LIMIT), None),
        ExtentCheck::FormatUnsupported => (Some(FORMAT_NOT_OFFERED), Some(FORMAT_NOT_OFFERED)),
        ExtentCheck::Missing => {
            visit(w::CREATE_EXTENT, Outcome::Unresolved("device_extent_or_cube_limits"), None);
            evidence.unevaluated("image_create:device_extent_limits");
            return None;
        }
    };
    match stop {
        None => {
            visit(w::CREATE_EXTENT, Outcome::Exact(refusal.is_none()), reason);
            if let Some(why) = refusal {
                evidence.failure(why);
            }
            refusal
        }
        Some(native) => {
            visit(w::CREATE_EXTENT, Outcome::Unresolved(EARLIER_CREATE_REFUSED), reason);
            if let Some(why) = refusal {
                evidence.research(format!("{why}: image create extent: after native stop at {native}"));
            }
            None
        }
    }
}

/// The create info of a multisampled image: the plan's shape with the `usage`, `flags` and sample count the device listed for it
/// (`msaaimg::shape`), never cube compatible (Vulkan VUID-VkImageCreateInfo-samples-02257: samples above one need `TYPE_2D`, one level and no
/// `CUBE_COMPATIBLE`). Pure; the device's list was asked by the caller.
pub(in crate::gpu::native_frame::images) fn decide_msaa(req: &Request, usage: vk::ImageUsageFlags, flags: vk::ImageCreateFlags, samples: vk::SampleCountFlags) -> CreateSpec {
    take_msaa_spec(&mut Evaluation::<SealOff>::off(), req, usage, flags, samples)
}

pub(super) const FORWARD_MSAA_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/createinfo.rs::decide_msaa", check: "forward:decide_msaa",
    part: "-", prerequisite: "shape from msaaimg::shape; pure CreateSpec constructor",
    ..w::HOST_STAGING_ROW
};

#[inline(always)]
pub(in crate::gpu::native_frame::images) fn create_msaa_spec(diag: &impl ImageDiagnostics, req: &Request, shape: &msaaimg::Shape) -> CreateSpec {
    w::with_image_evaluation(diag, FORWARD_MSAA_ROW, FORWARD_MSAA_ROW.prerequisite,
        |evaluation| take_msaa_spec(evaluation, req, shape.usage, shape.flags, shape.offer.flag),
        || decide_msaa(req, shape.usage, shape.flags, shape.offer.flag))
}

#[inline(always)]
fn take_msaa_spec<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, req: &Request, usage: vk::ImageUsageFlags,
    flags: vk::ImageCreateFlags, samples: vk::SampleCountFlags,
) -> CreateSpec {
    let spec = build_msaa_spec(evaluation, req, usage, flags, samples);
    rdna::consume_decision!(P, evaluation, "image.create.msaa_spec.consume", spec)
}

#[inline(always)]
fn build_msaa_spec<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, req: &Request, usage: vk::ImageUsageFlags,
    flags: vk::ImageCreateFlags, samples: vk::SampleCountFlags,
) -> CreateSpec {
    rdna::decide!(P, evaluation, "image.create.msaa_spec.constructed", CreateSpec {
        flags,
        image_type: vk::ImageType::TYPE_2D,
        format: req.format,
        extent: vk::Extent3D { width: req.width, height: req.height, depth: req.depth },
        mip_levels: req.levels,
        array_layers: req.layers,
        samples,
        tiling: vk::ImageTiling::OPTIMAL,
        usage,
        initial_layout: vk::ImageLayout::UNDEFINED,
        cube_ok: false,
    })
}

/// Whether the device makes a colour target's volume (`Request::target`), from its own answer to `vkGetPhysicalDeviceImageFormatProperties` for the image's
/// format, `TYPE_3D`, OPTIMAL tiling, its usage and `2D_ARRAY_COMPATIBLE` (`offered`: None is `VK_ERROR_FORMAT_NOT_SUPPORTED`, a made-up report in the
/// tests). Vulkan: that command returns the error "if the combination of parameters is not supported by the implementation for use in vkCreateImage", and
/// the properties' `maxExtent` bound the image. A named stop, `target_volume_unoffered` (G372: a device fact enters only as what the device offers); the
/// extent against the device's limits is `image_over_limit` as for every image. Pure.
pub(in crate::gpu::native_frame::images) fn decide_volume_target(req: &Request, offered: Option<vk::ImageFormatProperties>) -> Result<(), &'static str> {
    let Some(info) = offered else { return Err(name::TARGET_VOLUME_UNOFFERED) };
    if req.width <= info.max_extent.width && req.height <= info.max_extent.height && req.depth <= info.max_extent.depth && req.levels <= info.max_mip_levels {
        Ok(())
    } else {
        Err(name::IMAGE_OVER_LIMIT)
    }
}

/// The first Vulkan valid-usage rule (above) a create info breaks, as text; None when it breaks none. Not on the create path (the
/// engine's plans are checked where they are decoded); the tests hold every spec `decide` makes to it.
pub(in crate::gpu::native_frame::images) fn valid_usage_violation(s: &CreateSpec) -> Option<&'static str> {
    image_create_shape_violation(&s.info())
}

pub(in crate::gpu::native_frame) const CUBE_EXTENT_NOT_SQUARE: &str = "CUBE_COMPATIBLE needs equal width and height";

pub(in crate::gpu::native_frame) fn image_create_shape_violation(s: &vk::ImageCreateInfo<'_>) -> Option<&'static str> {
    if s.extent.width == 0 || s.extent.height == 0 || s.extent.depth == 0 || s.mip_levels == 0 || s.array_layers == 0 {
        return Some("an extent, mipLevels or arrayLayers is 0");
    }
    if s.image_type == vk::ImageType::TYPE_2D && s.extent.depth != 1 {
        return Some("a 2D image's extent.depth is not 1");
    }
    if s.image_type == vk::ImageType::TYPE_3D && s.array_layers != 1 {
        return Some("a 3D image's arrayLayers is not 1");
    }
    let longest = s.extent.width.max(s.extent.height).max(s.extent.depth);
    if s.mip_levels > longest.ilog2() + 1 {
        return Some("mipLevels is past floor(log2(max extent)) + 1");
    }
    if s.initial_layout != vk::ImageLayout::UNDEFINED && s.initial_layout != vk::ImageLayout::PREINITIALIZED {
        return Some("initialLayout is neither UNDEFINED nor PREINITIALIZED");
    }
    if s.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE) {
        // VUID-VkImageCreateInfo-flags-08865: "extent.width and extent.height must be equal".
        if s.extent.width != s.extent.height {
            return Some(CUBE_EXTENT_NOT_SQUARE);
        }
        if s.image_type != vk::ImageType::TYPE_2D || s.array_layers < 6 {
            return Some("CUBE_COMPATIBLE needs a 2D image of at least 6 layers");
        }
    }
    // VUID-VkImageCreateInfo-flags-00950 and -09403 (vulkan-spec-r18 resources.txt): 2D_ARRAY_COMPATIBLE needs a 3D image and no sparse flag.
    if s.flags.contains(vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE) {
        if s.image_type != vk::ImageType::TYPE_3D {
            return Some("2D_ARRAY_COMPATIBLE needs a 3D image");
        }
        if s.flags.intersects(vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY | vk::ImageCreateFlags::SPARSE_ALIASED) {
            return Some("2D_ARRAY_COMPATIBLE has no sparse flag");
        }
    }
    if s.samples != vk::SampleCountFlags::TYPE_1 && (s.image_type != vk::ImageType::TYPE_2D || s.mip_levels != 1 || s.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE)) {
        return Some("a multisampled image must be 2D, one level, not cube compatible");
    }
    None
}

/// Where a create can fail after the request was accepted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum CreateStage {
    /// `vkCreateImage` returned an error.
    Image,
    /// The memory for the image was not allocated: the driver refused, or the refusal window (`vk::gate_refuses`: video memory ran
    /// out in the last 250 ms and the request is no smaller than the one that failed) refused with no driver call.
    Memory,
    /// `vkBindImageMemory` returned an error. The create path binds through `SharedPlacer::bind_on` (place, then bind, the placement released on a
    /// bind error), which reports a bind error with a placement one: both are `Memory` there; this stage names the bind step where a caller binds apart.
    Bind,
}

/// The name a failed create is given: the same `image_create_failed` at every stage (the consumer that skips the command names the
/// hole). The cube refusal is another name (`decide`), and happens before any stage.
pub(in crate::gpu::native_frame::images) fn failure_name(_stage: CreateStage) -> &'static str {
    name::IMAGE_CREATE
}

/// The hole pattern a new image starts with under what is not proven.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::gpu::native_frame::images) enum HolePattern {
    /// A depth or stencil image: depth cleared to 0.5 and stencil to 0 (`images.rs`, "The hole pattern").
    Depth { depth: f32, stencil: u32 },
    /// A colour image: (1, 0, 1, 1) as floats.
    ColorFloat,
    /// A colour image of an integer format: (1, 0, 1, 1) as unsigned integers (a float clear value does not clear an integer format).
    ColorInt,
    /// A block-compressed colour image has no clear: its pattern is bytes, copied for the layers and levels that did not upload.
    CompressedBytes,
}

impl HolePattern {
    /// The clear value of a colour pattern (None for the others).
    pub(in crate::gpu::native_frame::images) fn color_value(&self) -> Option<vk::ClearColorValue> {
        match self {
            HolePattern::ColorFloat => Some(vk::ClearColorValue { float32: [1.0, 0.0, 1.0, 1.0] }),
            HolePattern::ColorInt => Some(vk::ClearColorValue { uint32: [1, 0, 1, 1] }),
            _ => None,
        }
    }

    /// Whether a clear command writes it (every pattern but the compressed one).
    pub(in crate::gpu::native_frame::images) fn is_clear(&self) -> bool {
        !matches!(self, HolePattern::CompressedBytes)
    }
}

/// What an image of `format` starts with: nothing under it (None: the upload covers every layer of every level that is read, and a
/// stencil plane that is open is not) or the hole pattern under what the upload does not cover. `whole`: the upload covers every
/// layer; `partial`: levels outside the view interval were not uploaded (no view reaches them); `stencil_open`: the stencil plane is a
/// named hole (`target_stencil`). Never a zero stand-in: the only starts are the upload and the pattern. The pattern's holes are named
/// where they come from (`start_hole`, the layout's refusal, `read_before_write`, the unproven layers `first_upload_range` names, the
/// open stencil); the levels outside the view are the pattern with no name because no view reads them.
pub(in crate::gpu::native_frame::images) fn start_pattern(format: vk::Format, whole: bool, partial: bool, stencil_open: bool) -> Option<HolePattern> {
    let depth = vkformat::is_depth_stencil(format);
    if depth && (!whole || partial || stencil_open) {
        Some(HolePattern::Depth { depth: 0.5, stencil: 0 })
    } else if !depth && (!whole || partial) {
        Some(if is_compressed(format) {
            HolePattern::CompressedBytes
        } else if is_int(format) {
            HolePattern::ColorInt
        } else {
            HolePattern::ColorFloat
        })
    } else {
        None
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The usage a 2D image of `format` is made with on this device (`usage_by_features` over the device's `optimalTilingFeatures`: one
    /// driver call). `depth` is whether the format is a depth or stencil format (`vkformat::is_depth_stencil`), as the callers hold it. For the tests of
    /// what a view may ask of an image, and for the sRGB twin copy of a held image (`srgb_remake`, which has no plan to ask `create_spec` with); the
    /// create path asks through `create_spec`.
    pub(in crate::gpu::native_frame::images) fn usage_of(format: vk::Format, depth: bool) -> vk::ImageUsageFlags {
        debug_assert_eq!(depth, vkformat::is_depth_stencil(format));
        let c = ctx();
        let features = unsafe { c.instance.get_physical_device_format_properties(c.pdev, format) }.optimal_tiling_features;
        usage_by_features(features, format, false)
    }

    /// The device's answer for a colour target's volume (`decide_volume_target`), asked once per (format, usage) with `query` and kept.
    pub(in crate::gpu::native_frame::images) fn volume_target_offer(&mut self, req: &Request, usage: vk::ImageUsageFlags,
        query: impl FnOnce(vk::ImageUsageFlags) -> Option<vk::ImageFormatProperties>) -> Result<(), &'static str> {
        let offered = *self.active.volume_offers.entry((req.format.as_raw(), usage.as_raw())).or_insert_with(|| query(usage));
        decide_volume_target(req, offered)
    }

    /// The create info of a plan on this device: the format's `optimalTilingFeatures` (one driver call) and, for a cube compatible shape
    /// of a (format, usage) pair not asked before, the device's cube limits (one driver call, kept). Vulkan spec,
    /// `vkGetPhysicalDeviceImageFormatProperties`: it returns `VK_ERROR_FORMAT_NOT_SUPPORTED` "if the combination of parameters is not
    /// supported by the implementation for use in vkCreateImage", and its `maxExtent` and `maxArrayLayers` bound the image.
    pub(in crate::gpu::native_frame::images) fn create_spec(&mut self, req: &Request) -> Result<CreateSpec, &'static str> {
        let c = ctx();
        let features = unsafe { c.instance.get_physical_device_format_properties(c.pdev, req.format) }.optimal_tiling_features;
        self.create_spec_with_offer(req, features, |usage| {
            unsafe {
                c.instance.get_physical_device_image_format_properties(
                    c.pdev, req.format, vk::ImageType::TYPE_2D, vk::ImageTiling::OPTIMAL, usage,
                    vk::ImageCreateFlags::CUBE_COMPATIBLE,
                ).map_err(vk_lost("vkGetPhysicalDeviceImageFormatProperties"))
            }.ok().map(|f| CubeLimits {
                extent: f.max_extent.width.min(f.max_extent.height),
                layers: f.max_array_layers,
                mips: f.max_mip_levels,
            })
        })
    }

    #[inline(always)]
    pub(super) fn create_spec_with_offer(
        &mut self, req: &Request, features: vk::FormatFeatureFlags,
        query_cube: impl FnOnce(vk::ImageUsageFlags) -> Option<CubeLimits>,
    ) -> Result<CreateSpec, &'static str> {
        let cache = &mut self.active.cube_limits;
        let diag = &self.contents.ledger.diagnostics;
        let spec = decide_with_cube(req, features, &super::view_offer(), |usage| {
            let limits = *cache.entry((req.format.as_raw(), usage.as_raw())).or_insert_with(|| {
                query_cube(usage).map(|l| (l.extent, l.layers, l.mips))
            });
            let limits = limits.map(|(extent, layers, mips)| CubeLimits { extent, layers, mips });
            let row = super::CUBE_EXTENT_ROW;
            let limits = w::with_image_evaluation(diag, row, row.prerequisite,
                |evaluation| super::take_cube_extent(evaluation, req, limits),
                || super::take_cube_extent(&mut Evaluation::<SealOff>::off(), req, limits));
            let row = super::CUBE_CACHE_ROW;
            w::with_image_evaluation(diag, row, row.prerequisite,
                |evaluation| super::take_cube_offer(evaluation, limits),
                || super::take_cube_offer(&mut Evaluation::<SealOff>::off(), limits)).is_some()
        }, |required, cube_ok| {
            w::with_image_evaluation(diag, CREATE_CUBE_ROW, CREATE_CUBE_ROW.prerequisite,
                |evaluation| cube_flags(evaluation, required, cube_ok),
                || cube_flags(&mut Evaluation::<SealOff>::off(), required, cube_ok))
        });
        self.contents.ledger.diagnostics.what_if(|v| match &spec {
            Ok(spec) => {
                v.check(w::CREATE_FORMAT, 0, Outcome::Exact(true), None, None);
                v.check(w::CREATE_CUBE, 0, Outcome::Selector { taken: spec.cube_ok, route: "cube_compatible" }, None, None);
            }
            Err(why) => {
                let rule = if *why == name::IMAGE_CUBE_UNSUPPORTED { w::CREATE_CUBE } else { w::CREATE_FORMAT };
                v.check(rule, 0, Outcome::Exact(false), None, Some(*why));
            }
        });
        spec
    }
}

#[cfg(test)]
mod n20vx_tests {
    use super::*;
    use rdna::translate::ViewOffer;

    fn offer(sampled: bool, storage: bool) -> ViewOffer {
        ViewOffer { cube_array: true, sampled_2d_of_3d: sampled, storage_2d_of_3d: storage }
    }

    fn volume(target: bool) -> Request {
        Request { format: vk::Format::R8G8B8A8_UNORM, volume: true, cube: false, width: 16, height: 16, depth: 8, levels: 1, layers: 1, target }
    }

    fn plain_2d(layers: u32) -> Request {
        Request { format: vk::Format::R8G8B8A8_UNORM, volume: false, cube: false, width: 16, height: 16, depth: 1, levels: 1, layers, target: false }
    }

    const FEATURES: vk::FormatFeatureFlags = vk::FormatFeatureFlags::from_raw(
        vk::FormatFeatureFlags::SAMPLED_IMAGE.as_raw() | vk::FormatFeatureFlags::STORAGE_IMAGE.as_raw() | vk::FormatFeatureFlags::COLOR_ATTACHMENT.as_raw());

    fn spec(req: &Request, view: &ViewOffer, cube: bool) -> CreateSpec {
        decide_with_cube(req, FEATURES, view, |_| cube, |required, cube_ok| cube_flags(&mut Evaluation::<SealOff>::off(), required, cube_ok)).unwrap()
    }

    const VIEW: vk::ImageCreateFlags = vk::ImageCreateFlags::TYPE_2D_VIEW_COMPATIBLE_EXT;
    const SPARSE: vk::ImageCreateFlags = vk::ImageCreateFlags::from_raw(
        vk::ImageCreateFlags::SPARSE_BINDING.as_raw() | vk::ImageCreateFlags::SPARSE_RESIDENCY.as_raw() | vk::ImageCreateFlags::SPARSE_ALIASED.as_raw());

    /// The flag follows the device's two features and the image type, nothing else: all eight (volume, sampled, storage) combinations.
    #[test]
    fn the_2d_view_flag_follows_the_volume_and_the_devices_two_features() {
        for volume in [false, true] {
            for sampled in [false, true] {
                for storage in [false, true] {
                    let flag = view2d_flag(volume, &offer(sampled, storage));
                    let expected = if volume && (sampled || storage) { VIEW } else { vk::ImageCreateFlags::empty() };
                    assert_eq!(flag, expected, "volume {volume} sampled {sampled} storage {storage}");
                }
            }
        }
        // Nothing else of the report matters: the cube array feature neither adds nor removes the flag.
        assert_eq!(view2d_flag(true, &ViewOffer { cube_array: false, sampled_2d_of_3d: true, storage_2d_of_3d: false }), VIEW);
        assert_eq!(view2d_flag(true, &ViewOffer::default()), vk::ImageCreateFlags::empty());
    }

    /// A volume made where the device offers a 2D view of a volume carries the flag and says so (`CreateSpec::view2d_ok`); every other image is made as before.
    #[test]
    fn a_volume_is_made_2d_view_compatible_where_offered_and_every_other_image_is_made_as_before() {
        for (sampled, storage) in [(true, true), (true, false), (false, true)] {
            let view = offer(sampled, storage);
            let texture = spec(&volume(false), &view, false);
            assert!(texture.view2d_ok(), "{sampled} {storage}");
            assert_eq!((texture.image_type, texture.flags), (vk::ImageType::TYPE_3D, VIEW), "{sampled} {storage}");
            // A colour target's volume keeps its own `2D_ARRAY_COMPATIBLE` and gains the flag (VUID-VkImageViewCreateInfo-image-06728 takes either).
            let target = spec(&volume(true), &view, false);
            assert_eq!(target.flags, vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE | VIEW);
            assert!(target.view2d_ok());
        }
        // Must change nothing: a device with neither feature, and a 2D image on a device with both, give the flags of before the flag existed.
        let none = offer(false, false);
        assert_eq!(spec(&volume(false), &none, false).flags, vk::ImageCreateFlags::empty());
        assert!(!spec(&volume(false), &none, false).view2d_ok());
        assert_eq!(spec(&volume(true), &none, false).flags, vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE);
        let both = offer(true, true);
        for layers in [1, 2, 6, 12] {
            for cube in [false, true] {
                let made = spec(&plain_2d(layers), &both, cube);
                assert!(!made.view2d_ok() && !made.flags.contains(VIEW), "a 2D image of {layers} layers (cube {cube})");
            }
        }
        // A cube compatible 2D image is the same with or without the volume's flag in the device's report.
        assert_eq!(spec(&plain_2d(6), &both, true).flags, spec(&plain_2d(6), &none, true).flags);
        assert_eq!(spec(&plain_2d(6), &both, true).flags, vk::ImageCreateFlags::CUBE_COMPATIBLE);
    }

    /// The Vulkan rules of the flag, over every image the decision can make: only a 3D image has it (VUID-VkImageCreateInfo-flags-07755), and no sparse flag goes
    /// with it (VUID-VkImageCreateInfo-imageType-10197), whatever the request and the report.
    #[test]
    fn the_flag_is_only_on_a_3d_image_and_never_with_a_sparse_flag() {
        for sampled in [false, true] {
            for storage in [false, true] {
                let view = offer(sampled, storage);
                for req in [volume(false), volume(true), plain_2d(1), plain_2d(6), Request { cube: true, ..plain_2d(6) }] {
                    for cube in [false, true] {
                        let Ok(made) = decide_with_cube(&req, FEATURES, &view, |_| cube, |required, cube_ok| cube_flags(&mut Evaluation::<SealOff>::off(), required, cube_ok)) else { continue };
                        if made.flags.contains(VIEW) {
                            assert_eq!(made.image_type, vk::ImageType::TYPE_3D);
                            assert!(!made.flags.intersects(SPARSE));
                        }
                        assert_eq!(made.view2d_ok(), made.flags.contains(VIEW));
                    }
                }
            }
        }
    }

    /// `decide` asks the device's own report (`images::view_offer`): a made-up report of `VK_EXT_image_2d_view_of_3d` decides the flag with no device.
    #[test]
    fn decide_reads_the_devices_report_of_the_two_features() {
        let make = || decide(&volume(false), FEATURES, |_| None).unwrap();
        crate::gpu::vk::made_up_image_2d_view_of_3d(Some((false, false)));
        assert!(!make().view2d_ok());
        crate::gpu::vk::made_up_image_2d_view_of_3d(Some((true, false)));
        assert!(make().view2d_ok());
        crate::gpu::vk::made_up_image_2d_view_of_3d(Some((false, true)));
        assert!(make().view2d_ok());
        crate::gpu::vk::made_up_image_2d_view_of_3d(None);
    }

    /// The sparse route is asked without the flag and an image it makes records no flag; a dense image keeps the spec's.
    #[test]
    fn the_sparse_route_drops_the_flag_and_its_image_records_none() {
        let both = offer(true, true);
        let made = spec(&volume(true), &both, false);
        let sparse = sparse_create_flags(made.flags);
        assert_eq!(sparse, vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE, "only the 2D view flag is dropped");
        assert_eq!(sparse_create_flags(vk::ImageCreateFlags::CUBE_COMPATIBLE | VIEW), vk::ImageCreateFlags::CUBE_COMPATIBLE);
        assert_eq!(sparse_create_flags(vk::ImageCreateFlags::empty()), vk::ImageCreateFlags::empty());
        assert!(entry_view2d_ok(&made, false), "a dense image keeps the flag");
        assert!(!entry_view2d_ok(&made, true), "a sparse image has none");
        assert!(!entry_view2d_ok(&spec(&volume(false), &offer(false, false), false), false), "a volume made where nothing is offered has none");
        assert!(!entry_view2d_ok(&spec(&plain_2d(1), &both, false), false));
    }

    /// Where the view is made: a sampled or storage 2D view of a volume needs the flag; no other view is asked for it.
    #[test]
    fn a_2d_view_of_a_volume_without_the_flag_is_refused_by_name_and_no_other_view_is_asked() {
        use vk::ImageViewType as T;
        for volume in [false, true] {
            for ty in [T::TYPE_1D, T::TYPE_2D, T::TYPE_2D_ARRAY, T::TYPE_3D, T::CUBE, T::CUBE_ARRAY, T::TYPE_1D_ARRAY] {
                for use_ in [false, true] {
                    for ok in [false, true] {
                        let refused = view2d_refusal(volume, ty, use_, ok);
                        let expected = volume && use_ && ty == T::TYPE_2D && !ok;
                        assert_eq!(refused.is_some(), expected, "volume {volume} {ty:?} sampled_or_storage {use_} ok {ok}");
                        if expected {
                            assert_eq!(refused, Some(VIEW_2D_OF_3D_NOT_COMPATIBLE));
                        }
                    }
                }
            }
        }
    }
}

/// Unit N20-DC3 (fixlist L13d): the formats an image of a 32-bit one-channel format is made viewable in, so a 32-bit atomic in another number class (`compute::class_route`,
/// `ClassRoute::AtomicView`) is a view of the same image. Vulkan: an image created with `MUTABLE_FORMAT` and a `VkImageFormatListCreateInfo` can be viewed in any listed
/// format that is compatible with its own (VkImageViewCreateInfo valid usage; the format list keeps the driver's compression); R32_SFLOAT, R32_UINT and R32_SINT are one
/// size-compatible class, and R32_UINT and R32_SINT carry STORAGE_IMAGE_ATOMIC in Vulkan's required format tables. None for every other format (no flag, no list: the image is
/// made as it was). Pure.
pub(in crate::gpu::native_frame::images) fn class_format_list(format: vk::Format) -> Option<[vk::Format; 3]> {
    matches!(format, vk::Format::R32_SFLOAT | vk::Format::R32_UINT | vk::Format::R32_SINT)
        .then_some([vk::Format::R32_SFLOAT, vk::Format::R32_UINT, vk::Format::R32_SINT])
}

/// The class-compatible formats of a storage image. The caller must create
/// with MUTABLE_FORMAT in either case. Where image format lists are offered,
/// it also attaches this list to retain the device's format-specific choices.
pub(in crate::gpu::native_frame::images) fn storage_class_formats(
    format: vk::Format, samples: vk::SampleCountFlags, usage: vk::ImageUsageFlags, srgb_pair: Option<vk::Format>,
) -> Option<[vk::Format; 3]> {
    if samples != vk::SampleCountFlags::TYPE_1 || !usage.contains(vk::ImageUsageFlags::STORAGE) || srgb_pair.is_some() {
        return None;
    }
    class_format_list(format)
}

/// The create flags an image of `format` made viewable in its class takes: `MUTABLE_FORMAT` where `class_format_list` names one, else none. Pure.
pub(in crate::gpu::native_frame::images) fn class_create_flags(format: vk::Format) -> vk::ImageCreateFlags {
    if class_format_list(format).is_some() { vk::ImageCreateFlags::MUTABLE_FORMAT } else { vk::ImageCreateFlags::empty() }
}

/// Whether an image made as `image` with the format list `listed` (None: no list, no `MUTABLE_FORMAT`) can be viewed as `view`: the same format, or a listed format of the
/// image's compatibility class (the rule `view_in_with` asks, `images/shadow.rs` relies on). Pure.
pub(in crate::gpu::native_frame::images) fn class_view_declared(image: vk::Format, listed: Option<&[vk::Format]>, view: vk::Format) -> bool {
    view == image || listed.is_some_and(|l| l.contains(&view) && l.contains(&image) && format_table::view_compatible(image, view))
}

#[cfg(test)]
mod class_list_tests {
    use super::*;
    use vk::Format as F;

    #[test]
    fn only_single_sample_r32_storage_images_take_the_class_list() {
        use vk::{ImageUsageFlags as U, SampleCountFlags as S};
        let r32 = Some([F::R32_SFLOAT, F::R32_UINT, F::R32_SINT]);
        for f in r32.unwrap() {
            assert_eq!(storage_class_formats(f, S::TYPE_1, U::SAMPLED | U::STORAGE, None), r32);
            assert_eq!(storage_class_formats(f, S::TYPE_1, U::SAMPLED, None), None);
            assert_eq!(storage_class_formats(f, S::TYPE_4, U::STORAGE, None), None);
        }
        assert_eq!(storage_class_formats(F::R8G8B8A8_UNORM, S::TYPE_1, U::STORAGE, Some(F::R8G8B8A8_SRGB)), None);
    }

    /// The three 32-bit one-channel formats list each other and are the only formats with a list; every listed pair is a legal view of the other. Must change nothing: every other
    /// colour format (a 16-bit one, a two-channel 32-bit one, an sRGB pair, depth) has no list and no flag.
    #[test]
    fn the_32_bit_one_channel_formats_are_viewable_in_each_other_and_no_other_format_is() {
        let r32 = [F::R32_SFLOAT, F::R32_UINT, F::R32_SINT];
        for f in r32 {
            let list = class_format_list(f).expect("listed");
            assert_eq!(list, r32);
            assert_eq!(class_create_flags(f), vk::ImageCreateFlags::MUTABLE_FORMAT);
            for v in r32 {
                assert!(class_view_declared(f, Some(&list), v), "{f:?} as {v:?}");
                assert!(!class_view_declared(f, None, v) || v == f, "an image with no list is viewed as its own format only");
            }
        }
        for f in [F::R16_UINT, F::R16_SFLOAT, F::R32G32_SFLOAT, F::R8G8B8A8_UNORM, F::R8G8B8A8_SRGB, F::R32G32B32A32_UINT, F::D32_SFLOAT, F::UNDEFINED] {
            assert_eq!(class_format_list(f), None, "{f:?}");
            assert_eq!(class_create_flags(f), vk::ImageCreateFlags::empty(), "{f:?}");
            assert!(class_view_declared(f, None, f));
            assert!(!class_view_declared(f, Some(&r32), F::R32_UINT) || f == F::R32_UINT, "{f:?}: a format outside the list is no view of it");
        }
        // A listed format of another size class is no view (a made-up list).
        assert!(!class_view_declared(F::R32_UINT, Some(&[F::R32_UINT, F::R16_UINT]), F::R16_UINT));
    }
}
