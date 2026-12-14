//! Sampler preparation for an exact, versioned image view.

#![allow(dead_code)] // I and T provide the resolver and the versioned slot cache.

use ash::vk;

use super::super::{
    bindless::{Key, Purpose, Value},
    bordertable::{self, BorderSwizzle},
    issue::seam::Surface,
    resource::{
        Comparison, DeviceProfile, ImageId, NativeSamplers, PreparedShader, SamplerPair, SamplerState,
    },
};
use super::rres_sampler::{self, Mip, Reduction, SampleUses, SamplerCaps};
use std::collections::BTreeSet;

/// The named refusal of a depth comparison over a colour (or stencil) view that no depth copy serves.
pub(crate) const COMPARE_ON_COLOR_FORMAT: &str = "compare_on_color_format";
/// The named refusal of a depth comparison whose view type is no image of one (1D and 3D, array or not).
pub(crate) const COMPARE_SAMPLER_NOT_DEPTH: &str = "compare_sampler_not_depth";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum TextureFiltering {
    Game = 0,
    Anisotropic8x = 8,
    Anisotropic16x = 16,
}

pub(crate) fn texture_filtering(visual_only: bool) -> TextureFiltering {
    use super::super::output_settings::TextureFiltering as Setting;
    if !visual_only {
        return TextureFiltering::Game;
    }
    match Setting::current() {
        Setting::AsOriginal => TextureFiltering::Game,
        Setting::Anisotropic8 => TextureFiltering::Anisotropic8x,
        Setting::Anisotropic16 => TextureFiltering::Anisotropic16x,
    }
}

/// The existing PC option applies to mipmapped, linearly filtered surface
/// textures. Preserve depth comparison, reduction and texel-coordinate rules.
pub(crate) fn create_info(
    state: SamplerState,
    caps: SamplerCaps,
    filtering: TextureFiltering,
) -> vk::SamplerCreateInfo<'static> {
    let info = rres_sampler::create_info(&state);
    if state.unnormalized || !caps.anisotropy || caps.max_anisotropy < 1.0 || !caps.max_anisotropy.is_finite()
    {
        return info.anisotropy_enable(false).max_anisotropy(1.0);
    }
    let mut requested = f32::from(state.aniso);
    if filtering != TextureFiltering::Game
        && !state.compare
        && state.reduction == Reduction::Average
        && state.mip == Mip::Linear
        && state.min_linear
        && state.mag_linear
    {
        requested = f32::from(filtering as u8);
    }
    requested = requested.min(caps.max_anisotropy);
    info.anisotropy_enable(requested > 1.0).max_anisotropy(requested.max(1.0))
}

/// Build the actual Vulkan state, including the rules that need a live
/// pNext chain. Cache callers include the filtering choice in their key.
pub(crate) fn with_create_info<T>(
    state: SamplerState,
    caps: SamplerCaps,
    filtering: TextureFiltering,
    border: Option<(u16, bool)>,
    border_swizzle: bool,
    create: impl FnOnce(&vk::SamplerCreateInfo<'_>) -> Result<T, &'static str>,
) -> Result<T, &'static str> {
    use rres_sampler::Border;
    let mut info = create_info(state, caps, filtering);
    let mut mapping = vk::SamplerBorderColorComponentMappingCreateInfoEXT::default();
    if let Some((dst, srgb)) = border {
        if dst & super::BORDER_INT != 0 {
            info = info.border_color(match state.border {
                Border::TransparentBlack => vk::BorderColor::INT_TRANSPARENT_BLACK,
                Border::OpaqueBlack => vk::BorderColor::INT_OPAQUE_BLACK,
                Border::OpaqueWhite => vk::BorderColor::INT_OPAQUE_WHITE,
                Border::Table => vk::BorderColor::INT_CUSTOM_EXT,
            });
        }
        let dst = dst & 0xfff;
        if dst != 0xfac && matches!(state.border, Border::OpaqueBlack | Border::Table) {
            if !border_swizzle {
                return Err(super::name::BORDER_SWIZZLE_UNSUPPORTED);
            }
            let components = super::swizzle_of(dst).ok_or(super::name::TEXTURE_DST_SEL)?;
            mapping = mapping.components(components).srgb(srgb);
            info = info.push_next(&mut mapping);
        }
    }
    let mut custom = rres_sampler::custom_border_info(&state);
    if let Some(next) = custom.as_mut() {
        info = info.push_next(next);
    }
    let mut reduction = rres_sampler::reduction_info(&state);
    if let Some(next) = reduction.as_mut() {
        info = info.push_next(next);
    }
    create(&info)
}

/// A prepared shader implements the comparison for precisely these inputs.
/// T may reuse the ordinary slot for that shader's non-comparing sample.
#[derive(Clone, Copy)]
pub(crate) struct PreparedComparison<'a> {
    pub shader: &'a PreparedShader,
    pub sampler: Key,
    pub image: ImageId,
    pub view: Surface,
    pub mapping: [vk::ComponentSwizzle; 4],
}

/// Facts about the selected view. Source descriptors alone cannot establish
/// usage, sample count or available Vulkan format features.
#[derive(Clone, Copy)]
pub(crate) struct SamplingView {
    pub image: ImageId,
    pub surface: Surface,
    pub mapping: [vk::ComponentSwizzle; 4],
    pub ty: vk::ImageViewType,
    pub samples: vk::SampleCountFlags,
    pub features: vk::FormatFeatureFlags2,
    pub border_swizzle: bool,
}

/// The cache supplies unpublished, retained slots. T publishes both keys as
/// one TableChange and retires both with the pinned image version.
pub(crate) struct SamplerSlots<'a, F> {
    pub caps: SamplerCaps,
    pub uses: SampleUses,
    pub selected: SamplingView,
    pub prepared: Option<PreparedComparison<'a>>,
    pub slot: F,
}

pub(crate) fn state_for(
    words: [u32; 4],
    compare: bool,
    caps: SamplerCaps,
    uses: SampleUses,
) -> Result<SamplerState, &'static str> {
    let state = rres_sampler::decode_for(words, compare, caps, uses).map_err(rres_sampler::refusal_name)?;
    super::tsharp::lod_floor_spec(state, uses.lod_floor)
}

/// The sampler key and feedback words for one selected image and sampler use.
/// A shader mapping requires a matching prepared variant and an identity view.
/// The original view and a different pair's key cannot be used as a fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SelectedSampler {
    pub key: Key,
    pub state: SamplerState,
    pub border: Option<(u16, bool)>,
    pub shader_mapping: Option<[vk::ComponentSwizzle; 4]>,
    pub feedback: [u32; 4],
}

/// I supplies the exact T# and S# from the pinned selection. Prepare and cache
/// these values per use when T publishes the pair. Never decode the sampler in
/// isolation for feedback: secondary bias and the LOD floor are image-dependent.
pub(crate) fn prepare_selected_sampler(
    image_words: &[u32; 8],
    sampler_words: [u32; 4],
    selected: SamplingView,
    compare: bool,
    caps: SamplerCaps,
    mut uses: SampleUses,
    border_swizzle: BorderSwizzle,
) -> Result<SelectedSampler, &'static str> {
    let view = selected.surface;
    if view.image == vk::Image::null() || view.view == vk::ImageView::null() || view.format == vk::Format::UNDEFINED {
        return Err("sampler_border_map_gpu_resolved");
    }
    if super::has_n_bc_1(image_words) && super::uses_border(&sampler_words) {
        return Err(super::name::TEXTURE_DST_SEL_N_BC_1_BORDER);
    }
    uses.perf_mod = rres_sampler::perf_mod_of_use(sampler_words, Some(image_words));
    uses.lod_floor = super::sampler_lod_floor(image_words);
    let state = state_for(sampler_words, compare, caps, uses)?;
    if state.border == rres_sampler::Border::Table
        && state.table.format != vk::Format::UNDEFINED.as_raw()
        && state.table.format != view.format.as_raw()
    {
        return Err("sampler_border_custom_mapped");
    }
    let (border, shader_mapping) =
        bordertable::selected_border(state, view.format, selected.mapping, border_swizzle)?;
    let key = Key::ssharp_full(&sampler_words, compare, border, uses.perf_mod, uses.border_table, uses.lod_floor);
    let info = rres_sampler::create_info(&state);
    let feedback = rdna::translate::lodfeed::sampler_info(
        info.mip_lod_bias,
        info.min_lod,
        info.max_lod,
        caps.max_lod_bias,
        info.mipmap_mode == vk::SamplerMipmapMode::NEAREST,
    );
    Ok(SelectedSampler { key, state, border, shader_mapping, feedback })
}

impl<F> NativeSamplers for SamplerSlots<'_, F>
where
    F: Fn(Key, SamplerState) -> Result<Value, &'static str>,
{
    fn pair(
        &self,
        profile: &DeviceProfile,
        image: ImageId,
        view: Surface,
        mapping: [vk::ComponentSwizzle; 4],
        key: Key,
        state: SamplerState,
    ) -> Result<SamplerPair, &'static str> {
        let selected = self.selected;
        if (image, view, mapping) != (selected.image, selected.surface, selected.mapping)
            || view.view == vk::ImageView::null()
            || view.image == vk::Image::null()
        {
            return Err("compare_sampler_view_unresolved");
        }
        let words = [key.words[0], key.words[1], key.words[2], key.words[3]];
        let uses = self.uses;
        let caps = SamplerCaps {
            anisotropy: self.caps.anisotropy && profile.offer.report.features.sampler_anisotropy,
            ..self.caps
        };
        if key
            != Key::ssharp_full(
                &words,
                false,
                uses.border_dst_sel,
                uses.perf_mod,
                uses.border_table,
                uses.lod_floor,
            )
            || state != state_for(words, false, caps, uses)?
        {
            return Err("sampler_pair_invalid");
        }
        if super::super::bordertable::shader_border_mapping(state, mapping, selected.border_swizzle).is_some()
        {
            return Err(super::name::BORDER_SWIZZLE_UNSUPPORTED);
        }

        let sampled = selected.features.contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE);
        let filterable = !(state.mag_linear || state.min_linear || state.mip == Mip::Linear)
            || selected.features.contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_LINEAR);
        let reducible = state.reduction == Reduction::Average
            || selected.features.contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_MINMAX);
        if !sampled || !filterable || !reducible || selected.samples != vk::SampleCountFlags::TYPE_1 {
            return Err("compare_sampler_depth_format_unsupported");
        }
        let native_depth = view.aspect == vk::ImageAspectFlags::DEPTH
            && selected.features.contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE_DEPTH_COMPARISON)
            && matches!(
                selected.ty,
                vk::ImageViewType::TYPE_2D
                    | vk::ImageViewType::TYPE_2D_ARRAY
                    | vk::ImageViewType::CUBE
                    | vk::ImageViewType::CUBE_ARRAY
            )
            && matches!(mapping[0], vk::ComponentSwizzle::IDENTITY | vk::ComponentSwizzle::R);
        let prepared =
            self.prepared.filter(|p| (p.sampler, p.image, p.view, p.mapping) == (key, image, view, mapping));
        let comparing = if native_depth {
            match (state_for(words, true, caps, uses), prepared) {
                (Ok(spec), _) => Ok(spec),
                (Err(_), Some(p)) => Err(p),
                (Err(why), None) => return Err(why),
            }
        } else if let Some(prepared) = prepared {
            Err(prepared)
        } else if view.aspect != vk::ImageAspectFlags::DEPTH {
            // A colour or stencil view with no prepared shader: `CopySamplerSlots` takes this refusal and serves it through a depth copy.
            return Err(COMPARE_ON_COLOR_FORMAT);
        } else if !matches!(mapping[0], vk::ComponentSwizzle::IDENTITY | vk::ComponentSwizzle::R) {
            return Err("compare_sampler_swizzle_unsupported");
        } else {
            return Err("compare_sampler_depth_format_unsupported");
        };

        if let Err(prepared) = &comparing {
            profile.require_store(&prepared.shader.device)?;
        }
        let ordinary = (self.slot)(key, state)?;
        let comparison = match comparing {
            Ok(spec) => {
                Comparison::Native((self.slot)(Key { purpose: Purpose::CompareSampler, ..key }, spec)?)
            }
            Err(prepared) => Comparison::Prepared { shader_key: prepared.shader.key, sampler: ordinary },
        };
        let pair = SamplerPair { key, state, ordinary, comparison, image, view, mapping };
        pair.keys()?;
        Ok(pair)
    }
}

// ---------------------------------------------------------------------------------------------
// N21-NS (fixlist L13b): a depth comparison over a colour plane is sampled from a depth copy of the plane
// ---------------------------------------------------------------------------------------------
//
// The game can send a depth-compare S# with a T# of a colour format (the title's R32 float or R16 unorm plane, and any other colour
// format whose first channel is a number). AMD's sample_c instructions compare the first channel after the texel's format conversion
// (RDNA2 ISA, image_sample_c: the compare follows the conversion to float). Vulkan allows a depth comparison on a depth aspect only
// (VUID-vkCmdDraw-None-06479 asks the view's format for SAMPLED_IMAGE_DEPTH_COMPARISON, and the spec gives it to depth formats). The PC way
// is what a PC engine does with a colour plane it must compare: make a depth image of the plane and sample that with the card's own
// compare sampler (PCF, the card's fixed-function unit). No compare maths in a shader, no PS5 filter maths.
//
// Two routes, both by Vulkan's own rules:
// * Bytes: `vkCmdCopyImageToBuffer` of the colour plane, then `vkCmdCopyBufferToImage` into the depth aspect of the twin format (planes::depth_twin:
//   R16_UNORM to D16_UNORM, R32_SFLOAT to D32_SFLOAT; Vulkan "Depth/Stencil Aspect Copies": the texels go through the buffer in the plane's
//   own format). Nothing is converted. A D16 aspect holds every 16-bit pattern as a unorm value. A D32_SFLOAT aspect holds [0,1] only:
//   "values copied from srcBuffer outside of the range [0,1] will be written as poison" unless VK_EXT_depth_range_unrestricted is enabled
//   (Vulkan, Copying Data Between Buffers and Images), and a float T# holds any bits, so the R32 bytes copy needs that extension.
// * Convert: a full-screen draw into the D32_SFLOAT copy whose pixel shader samples the colour plane (the format conversion to float is
//   Vulkan's own: Conversion From Normalized Fixed-Point to Floating-Point, sRGB to linear, block decode) and writes the first channel as
//   the fragment depth (`standin::compare_convert`). A depth attachment of D32_SFLOAT holds [0,1] without the extension, so the draw clamps the value to
//   [0,1] itself (GLSL.std.450 FClamp, the clamp Vulkan's depth write defines for a restricted-range depth attachment); with the extension the
//   R32 plane takes the Bytes route and is exact.
//   Every texel in [0,1] is exact in both routes. Only a float or signed-normalized texel outside [0,1] on a device without the
//   extension is clamped, and then only a compare against a reference that orders differently after the clamp differs.
//
// This file decides and checks. It records no copy: the copy is the caller's (the images store) and is keyed by the colour image's
// version, so it is redone only when the source plane changed. Cost per compared colour plane when it changed: one image-to-buffer and one
// buffer-to-image copy of the plane (4 bytes a texel for R32), or one full-screen draw. The sample itself costs what a depth compare costs.
// pair(): a few comparisons, once per pair publication.

/// What the copy depends on from the device: its report only, never a card, a vendor or a driver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CompareCopyOffer {
    /// VK_EXT_depth_range_unrestricted is enabled: a copy into a D32_SFLOAT aspect may carry any float.
    pub depth_range_unrestricted: bool,
    /// The engine built the converting depth draw on this device.
    pub convert_pass: bool,
}

impl CompareCopyOffer {
    pub(crate) fn of_extensions(extensions: &BTreeSet<String>, convert_pass: bool) -> Self {
        Self { depth_range_unrestricted: extensions.contains("VK_EXT_depth_range_unrestricted"), convert_pass }
    }
}

/// How a colour plane becomes the depth image a compare sampler reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CompareCopyRoute {
    /// Image to buffer to image, texels unchanged, into the depth aspect of `depth`.
    Bytes { depth: vk::Format },
    /// A full-screen draw into `depth` that writes the plane's first channel, converted to float, as the fragment depth.
    Convert { depth: vk::Format },
}

impl CompareCopyRoute {
    pub(crate) fn depth(self) -> vk::Format {
        match self {
            Self::Bytes { depth } | Self::Convert { depth } => depth,
        }
    }
}

/// The route for a depth comparison over a view of `source` with `aspect`.
///
/// Field coverage (the format, every value it can hold):
/// * stencil aspect, or a format with no colour row (a depth format): refused `compare_on_color_format`. A stencil byte is an unsigned
///   integer, and a depth format needs no copy.
/// * UINT and SINT colour formats: refused `compare_on_color_format`. AMD's sample instructions are defined for float and normalized
///   texel types (integer textures are read with image_load), and Vulkan has no comparison on an integer format.
/// * USCALED and SSCALED: refused, the same name. Vulkan gives them no sampled-image feature, so no view can sample them.
/// * R16_UNORM: Bytes into D16_UNORM (any bits are a valid unorm depth).
/// * R32_SFLOAT: Bytes into D32_SFLOAT with VK_EXT_depth_range_unrestricted; else Convert; else `image_refill_depth_range` (a copy
///   would write poison, and nothing reads GPU memory to prove the range).
/// * UNORM, SNORM, SFLOAT and SRGB colour formats of any other kind, block compressed ones included: Convert into D32_SFLOAT; without the
///   converting draw, `compare_on_color_format` (the shader's own comparison stays the fallback where a prepared one exists).
pub(crate) fn compare_copy_route(
    source: vk::Format,
    aspect: vk::ImageAspectFlags,
    offer: CompareCopyOffer,
) -> Result<CompareCopyRoute, &'static str> {
    use rdna::format::Num;
    if aspect != vk::ImageAspectFlags::COLOR {
        return Err(COMPARE_ON_COLOR_FORMAT);
    }
    let Some(color) = super::format_table::color(source) else { return Err(COMPARE_ON_COLOR_FORMAT) };
    if !matches!(color.kind, Num::Unorm | Num::Snorm | Num::Float | Num::Srgb) {
        return Err(COMPARE_ON_COLOR_FORMAT);
    }
    let d32 = vk::Format::D32_SFLOAT;
    match super::planes::depth_twin(source) {
        Some(depth) if depth != d32 => Ok(CompareCopyRoute::Bytes { depth }),
        Some(depth) if offer.depth_range_unrestricted => Ok(CompareCopyRoute::Bytes { depth }),
        _ if offer.convert_pass => Ok(CompareCopyRoute::Convert { depth: d32 }),
        Some(_) => Err(super::upload::IMAGE_REFILL_DEPTH_RANGE),
        None => Err(COMPARE_ON_COLOR_FORMAT),
    }
}

/// The depth image the caller made of a colour view's plane, and the view of it the compare sampler reads.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DepthCopy {
    /// The colour view the plane was copied from: its image id, surface and component mapping, as the sampler selection names them.
    pub source: (ImageId, Surface, [vk::ComponentSwizzle; 4]),
    pub image: ImageId,
    /// The depth-aspect view of the copy (D16_UNORM or D32_SFLOAT), of the source's size.
    pub surface: Surface,
    pub mapping: [vk::ComponentSwizzle; 4],
    pub ty: vk::ImageViewType,
    pub samples: vk::SampleCountFlags,
    /// The device's optimal-tiling features of `surface.format`.
    pub features: vk::FormatFeatureFlags2,
    /// The engine built the converting draw (`CompareCopyOffer::convert_pass`).
    pub convert_pass: bool,
    /// The levels and layers the colour view reads (its T#: BASE_LEVEL, the level count, BASE_ARRAY, the layer count) and the levels and layers the copy's view reads. A
    /// copy is made level for level and layer for layer, so a copy serves the view only when both windows are the same.
    pub source_range: ViewRange,
    pub range: ViewRange,
}

/// The window of mip levels and array layers a view reads (Vulkan `VkImageSubresourceRange`: `baseMipLevel`, `levelCount`, `baseArrayLayer`, `layerCount`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ViewRange {
    pub base_level: u32,
    pub levels: u32,
    pub base_layer: u32,
    pub layers: u32,
}

/// The `VkImageViewType`s a depth comparison can read (SPIR-V `OpImage*Dref*`: not a 3D image, Vulkan VUID-StandaloneSpirv-OpImage-04777; and the T# TYPEs 2D,
/// cube and 2D array, RDNA2 ISA Table 45, `draw::compare_view_type`). 1D and 3D views, array or not, are `compare_sampler_not_depth`.
pub(crate) fn compare_view_type_ok(ty: vk::ImageViewType) -> bool {
    matches!(
        ty,
        vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_2D_ARRAY | vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY
    )
}

/// Whether a view of type `ty` can have `layers` layers (Vulkan VkImageViewCreateInfo: a 2D view has one layer, a cube view six, a cube array view a multiple of
/// six, a 2D array view at least one).
pub(crate) fn view_layers_fit(ty: vk::ImageViewType, layers: u32) -> bool {
    match ty {
        vk::ImageViewType::TYPE_2D => layers == 1,
        vk::ImageViewType::TYPE_2D_ARRAY => layers >= 1,
        vk::ImageViewType::CUBE => layers == 6,
        vk::ImageViewType::CUBE_ARRAY => layers >= 6 && layers % 6 == 0,
        _ => false,
    }
}

/// How many levels a mip chain whose base level is `width` by `height` has at most (Vulkan, Image Views: `floor(log2(max(width, height))) + 1`); 0 for an empty extent.
pub(crate) fn max_levels(width: u32, height: u32) -> u32 {
    32 - width.max(height).leading_zeros()
}

/// What the sampler state asks of the copy's format features (`FILTER_LINEAR` for a linear filter, `FILTER_MINMAX` for a min or max reduction).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CopyFilter {
    pub linear: bool,
    pub minmax: bool,
}

impl CopyFilter {
    pub(crate) fn of(state: &SamplerState) -> Self {
        Self {
            linear: state.mag_linear || state.min_linear || state.mip == Mip::Linear,
            minmax: state.reduction != Reduction::Average,
        }
    }
}

/// Whether `copy` is the depth image of the selected colour view for a comparing sampler `state`, and the route it was made by. The filter checks of `state` are
/// those of [`check_copy`] with `CopyFilter::of(state)`.
pub(crate) fn check_depth_copy(
    selected: &SamplingView,
    copy: &DepthCopy,
    state: &SamplerState,
    offer: CompareCopyOffer,
) -> Result<CompareCopyRoute, &'static str> {
    check_copy(selected, copy, CopyFilter::of(state), offer)
}

/// Whether `copy` is the depth image of the selected colour view, and the route it was made by. `filter`: what the comparing sampler asks of the copy's features.
///
/// Field coverage:
/// * View type (`selected.ty`; the T# TYPE): 2D, 2D array, cube and cube array are handled. A 1D or 3D view, array or not, is `compare_sampler_not_depth`: SPIR-V
///   `OpImage*Dref*` must not consume a 3D image (Vulkan VUID-StandaloneSpirv-OpImage-04777) and RDNA2 ISA Table 45 gives a depth comparison no other T# TYPE (the
///   same name `draw::compare_view_type` gives). The copy's type equals the source's, else `compare_sampler_view_unresolved`.
/// * Mip range and layer count (`range`, `source_range`): the copy's window must be the view's window (a copy is made level for level and layer for layer), at
///   least one level and one layer, the layer count one the view type can have (2D one, cube six, cube array a multiple of six), the level count within the mip
///   chain of the view's base size and the windows not overflowing; any other is `compare_sampler_view_unresolved`.
/// * `copy.source` must be the selection exactly (image id, surface, mapping): another view's copy is `compare_sampler_view_unresolved`.
/// * Component mapping (DST_SEL X): IDENTITY or R only, on the source and on the copy (the compare reads the first channel); any other
///   is `compare_sampler_swizzle_unsupported`, as the depth path names it. The first channel is what the AMD compare reads.
/// * Samples: one, on both. A multisampled image cannot be sampled with a sampler or buffer-copied (Vulkan).
/// * Extent: the copy's width and height equal the source's: a copy of another size is `compare_sampler_view_unresolved`.
/// * Format: the copy's is the route's depth format and its aspect DEPTH.
/// * Format features: the copy needs SAMPLED_IMAGE and SAMPLED_IMAGE_DEPTH_COMPARISON, TRANSFER_DST (Bytes) or DEPTH_STENCIL_ATTACHMENT
///   (Convert), FILTER_LINEAR where the state filters linearly, and FILTER_MINMAX where it reduces. The source needs TRANSFER_SRC
///   (Bytes) or SAMPLED_IMAGE (Convert). Missing: `compare_sampler_depth_format_unsupported`.
pub(crate) fn check_copy(
    selected: &SamplingView,
    copy: &DepthCopy,
    filter: CopyFilter,
    offer: CompareCopyOffer,
) -> Result<CompareCopyRoute, &'static str> {
    use vk::ComponentSwizzle as C;
    if !compare_view_type_ok(selected.ty) {
        return Err(COMPARE_SAMPLER_NOT_DEPTH);
    }
    let route = compare_copy_route(selected.surface.format, selected.surface.aspect, offer)?;
    let (r, w, h) = (copy.range, copy.surface.extent.width, copy.surface.extent.height);
    if copy.source != (selected.image, selected.surface, selected.mapping)
        || copy.image == selected.image
        || copy.surface.image == vk::Image::null()
        || copy.surface.view == vk::ImageView::null()
        || copy.surface.image == selected.surface.image
        || copy.surface.aspect != vk::ImageAspectFlags::DEPTH
        || copy.surface.format != route.depth()
        || (w, h) != (selected.surface.extent.width, selected.surface.extent.height)
        || copy.ty != selected.ty
        || r != copy.source_range
        || r.levels == 0
        || r.levels > max_levels(w, h)
        || r.base_level.checked_add(r.levels).is_none()
        || r.base_layer.checked_add(r.layers).is_none()
        || !view_layers_fit(selected.ty, r.layers)
    {
        return Err("compare_sampler_view_unresolved");
    }
    if !matches!(selected.mapping[0], C::IDENTITY | C::R) || !matches!(copy.mapping[0], C::IDENTITY | C::R) {
        return Err("compare_sampler_swizzle_unsupported");
    }
    if selected.samples != vk::SampleCountFlags::TYPE_1 || copy.samples != vk::SampleCountFlags::TYPE_1 {
        return Err("compare_sampler_depth_format_unsupported");
    }
    let (made_by, source_needs) = match route {
        CompareCopyRoute::Bytes { .. } => (vk::FormatFeatureFlags2::TRANSFER_DST, vk::FormatFeatureFlags2::TRANSFER_SRC),
        CompareCopyRoute::Convert { .. } => {
            (vk::FormatFeatureFlags2::DEPTH_STENCIL_ATTACHMENT, vk::FormatFeatureFlags2::SAMPLED_IMAGE)
        }
    };
    let ok = selected.features.contains(source_needs)
        && copy.features.contains(
            vk::FormatFeatureFlags2::SAMPLED_IMAGE | vk::FormatFeatureFlags2::SAMPLED_IMAGE_DEPTH_COMPARISON | made_by,
        )
        && (!filter.linear || copy.features.contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_LINEAR))
        && (!filter.minmax || copy.features.contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_MINMAX));
    if !ok {
        return Err("compare_sampler_depth_format_unsupported");
    }
    Ok(route)
}

/// What the device offers the copy: its enabled extensions (`offer::shader_current`: the extensions the logical device was made with, so an extension the
/// physical device lists but the engine did not enable is not offered) and whether the converting draw was built (`compare_convert::available`). No card, vendor
/// or driver is read. With no device (a unit test that builds none) nothing is offered.
pub(crate) fn process_copy_offer() -> CompareCopyOffer {
    let enabled = crate::gpu::offer::shader_current().map(|o| &o.report.extensions);
    CompareCopyOffer {
        depth_range_unrestricted: enabled.is_some_and(|e| e.contains("VK_EXT_depth_range_unrestricted")),
        convert_pass: super::standin::compare_convert::available(),
    }
}

/// The optimal-tiling format features of `format` (`vkGetPhysicalDeviceFormatProperties2`, the 64-bit features), asked once per format. Empty with no device.
pub(crate) fn format_features2(format: vk::Format) -> vk::FormatFeatureFlags2 {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static FEATURES: OnceLock<Mutex<HashMap<vk::Format, vk::FormatFeatureFlags2>>> = OnceLock::new();
    let Some(c) = crate::gpu::vk::try_ctx() else { return vk::FormatFeatureFlags2::empty() };
    *FEATURES.get_or_init(Default::default).lock().unwrap().entry(format).or_insert_with(|| {
        let mut p3 = vk::FormatProperties3::default();
        let mut p2 = vk::FormatProperties2::default().push_next(&mut p3);
        unsafe { c.instance.get_physical_device_format_properties2(c.pdev, format, &mut p2) };
        p3.optimal_tiling_features
    })
}

/// The image ids of a private copy and its source for `check_copy`, made from the Vulkan handles: a copy lives in the images store only (it has no ledger
/// identity), and the check needs the two ids to differ and to be the ids the caller then states in `DepthCopy::source`. Incarnation 0.
pub(crate) fn handle_id(image: vk::Image) -> ImageId {
    use ash::vk::Handle;
    ImageId { logical: image.as_raw(), incarnation: 0 }
}

/// `SamplerSlots` with the depth copy of the selected colour view, when the caller made one. Everything `SamplerSlots` serves is served
/// as before (a prepared shader comparison for a colour view stays the first choice; a depth view stays native). Only the refusal
/// `compare_on_color_format` is taken over: with a matching copy the pair is built over the copy, so the compare key resolves to the
/// depth image and the card's compare sampler; with none, or a mismatch, the refusal stands.
///
/// The returned pair names the copy's image and view, so `selected_sampler` resolves its compare key against the copy. A plain (not
/// comparing) sample of the same T# keeps the colour view: the caller publishes the colour view's own pair for it, and the copy's pair for
/// the comparing key only.
pub(crate) struct CopySamplerSlots<'a, F> {
    pub slots: SamplerSlots<'a, F>,
    pub depth_copy: Option<DepthCopy>,
}

impl<F> NativeSamplers for CopySamplerSlots<'_, F>
where
    F: Fn(Key, SamplerState) -> Result<Value, &'static str>,
{
    fn pair(
        &self,
        profile: &DeviceProfile,
        image: ImageId,
        view: Surface,
        mapping: [vk::ComponentSwizzle; 4],
        key: Key,
        state: SamplerState,
    ) -> Result<SamplerPair, &'static str> {
        match self.slots.pair(profile, image, view, mapping, key, state) {
            Err(COMPARE_ON_COLOR_FORMAT) => {}
            other => return other,
        }
        let Some(copy) = &self.depth_copy else { return Err(COMPARE_ON_COLOR_FORMAT) };
        let slots = &self.slots;
        let words = [key.words[0], key.words[1], key.words[2], key.words[3]];
        let caps = SamplerCaps {
            anisotropy: slots.caps.anisotropy && profile.offer.report.features.sampler_anisotropy,
            ..slots.caps
        };
        let spec = state_for(words, true, caps, slots.uses)?;
        let offer = CompareCopyOffer::of_extensions(&profile.offer.report.extensions, copy.convert_pass);
        check_depth_copy(&slots.selected, copy, &spec, offer)?;
        let ordinary = (slots.slot)(key, state)?;
        let compare = (slots.slot)(Key { purpose: Purpose::CompareSampler, ..key }, spec)?;
        let pair = SamplerPair {
            key,
            state,
            ordinary,
            comparison: Comparison::Native(compare),
            image: copy.image,
            view: copy.surface,
            mapping: copy.mapping,
        };
        pair.keys()?;
        Ok(pair)
    }
}

#[cfg(test)]
mod n21ns_tests {
    use super::super::super::resource::{BindingBackend, ShaderBackend};
    use super::*;
    use ash::vk::Handle;
    use std::cell::{Cell, RefCell};
    use vk::Format as F;
    use vk::FormatFeatureFlags2 as Feat;

    const MAP: [vk::ComponentSwizzle; 4] = [vk::ComponentSwizzle::IDENTITY; 4];
    const LESS: u32 = 1 << 12;
    const RANGE: CompareCopyOffer = CompareCopyOffer { depth_range_unrestricted: true, convert_pass: false };
    const CONVERT: CompareCopyOffer = CompareCopyOffer { depth_range_unrestricted: false, convert_pass: true };
    const NOTHING: CompareCopyOffer = CompareCopyOffer { depth_range_unrestricted: false, convert_pass: false };
    const BOTH: CompareCopyOffer = CompareCopyOffer { depth_range_unrestricted: true, convert_pass: true };
    /// One level, one layer: the window of a plain 2D view.
    const ONE: ViewRange = ViewRange { base_level: 0, levels: 1, base_layer: 0, layers: 1 };

    fn caps() -> SamplerCaps {
        SamplerCaps { mirror_once: false, max_lod_bias: 4.0, max_anisotropy: 16.0, anisotropy: false, non_seamless: false }
    }

    fn words() -> [u32; 4] {
        [LESS | 0x92, 0, 1 << 26, 0]
    }

    fn comparing() -> SamplerState {
        state_for(words(), true, caps(), SampleUses::default()).unwrap()
    }

    fn id(n: u64) -> ImageId {
        ImageId { logical: n, incarnation: 1 }
    }

    fn surface(image: u64, view: u64, format: vk::Format, aspect: vk::ImageAspectFlags, w: u32, h: u32) -> Surface {
        Surface {
            base: 0x1000,
            image: vk::Image::from_raw(image),
            view: vk::ImageView::from_raw(view),
            format,
            extent: vk::Extent3D { width: w, height: h, depth: 1 },
            aspect,
            image_aspect: aspect,
        }
    }

    /// A colour view of `format` and the depth copy of it in `depth`, with every feature the Bytes route needs.
    fn rig(format: vk::Format, depth: vk::Format) -> (SamplingView, DepthCopy) {
        let colour = surface(1, 11, format, vk::ImageAspectFlags::COLOR, 64, 32);
        let selected = SamplingView {
            image: id(1),
            surface: colour,
            mapping: MAP,
            ty: vk::ImageViewType::TYPE_2D,
            samples: vk::SampleCountFlags::TYPE_1,
            features: Feat::SAMPLED_IMAGE | Feat::TRANSFER_SRC,
            border_swizzle: false,
        };
        let copy = DepthCopy {
            source: (selected.image, colour, MAP),
            image: id(2),
            surface: surface(2, 22, depth, vk::ImageAspectFlags::DEPTH, 64, 32),
            mapping: MAP,
            ty: vk::ImageViewType::TYPE_2D,
            samples: vk::SampleCountFlags::TYPE_1,
            features: Feat::SAMPLED_IMAGE | Feat::SAMPLED_IMAGE_DEPTH_COMPARISON | Feat::TRANSFER_DST,
            convert_pass: false,
            source_range: ONE,
            range: ONE,
        };
        (selected, copy)
    }

    #[test]
    fn n21ns_route_twin_formats_copy_bytes() {
        let colour = vk::ImageAspectFlags::COLOR;
        for offer in [NOTHING, RANGE, CONVERT, BOTH] {
            assert_eq!(
                compare_copy_route(F::R16_UNORM, colour, offer),
                Ok(CompareCopyRoute::Bytes { depth: F::D16_UNORM }),
                "every 16-bit pattern is a valid unorm depth, so no device fact is needed"
            );
        }
        assert_eq!(compare_copy_route(F::R32_SFLOAT, colour, RANGE), Ok(CompareCopyRoute::Bytes { depth: F::D32_SFLOAT }));
        assert_eq!(compare_copy_route(F::R32_SFLOAT, colour, BOTH), Ok(CompareCopyRoute::Bytes { depth: F::D32_SFLOAT }));
        assert_eq!(compare_copy_route(F::R32_SFLOAT, colour, CONVERT), Ok(CompareCopyRoute::Convert { depth: F::D32_SFLOAT }));
        assert_eq!(
            compare_copy_route(F::R32_SFLOAT, colour, NOTHING),
            Err(super::super::upload::IMAGE_REFILL_DEPTH_RANGE),
            "no extension and no converting draw: the copy would write poison for a value outside [0,1]"
        );
    }

    #[test]
    fn n21ns_route_converts_float_convertible_colour_formats() {
        let colour = vk::ImageAspectFlags::COLOR;
        for format in [
            F::R8_UNORM,
            F::R8_SNORM,
            F::R16_SNORM,
            F::R16_SFLOAT,
            F::R8G8_UNORM,
            F::R16G16_SFLOAT,
            F::R32G32_SFLOAT,
            F::R8G8B8A8_UNORM,
            F::R8G8B8A8_SRGB,
            F::B8G8R8A8_UNORM,
            F::R16G16B16A16_SFLOAT,
            F::R32G32B32A32_SFLOAT,
            F::B10G11R11_UFLOAT_PACK32,
            F::BC1_RGBA_UNORM_BLOCK,
            F::BC7_SRGB_BLOCK,
        ] {
            for offer in [CONVERT, BOTH] {
                assert_eq!(
                    compare_copy_route(format, colour, offer),
                    Ok(CompareCopyRoute::Convert { depth: F::D32_SFLOAT }),
                    "{format:?}"
                );
            }
            for offer in [NOTHING, RANGE] {
                assert_eq!(compare_copy_route(format, colour, offer), Err(COMPARE_ON_COLOR_FORMAT), "{format:?}");
            }
        }
    }

    #[test]
    fn n21ns_route_refuses_integer_scaled_stencil_depth_and_unknown_sources() {
        for format in [
            F::R8_UINT,
            F::R8_SINT,
            F::R16_UINT,
            F::R32_UINT,
            F::R32_SINT,
            F::R16G16_UINT,
            F::R32G32B32A32_UINT,
            F::R8_USCALED,
            F::R16_SSCALED,
            F::R8G8B8A8_USCALED,
        ] {
            assert_eq!(compare_copy_route(format, vk::ImageAspectFlags::COLOR, BOTH), Err(COMPARE_ON_COLOR_FORMAT), "{format:?}");
        }
        // A stencil view, whatever its format, and the formats that are not colour rows.
        for format in [F::R8_UINT, F::R32_SFLOAT, F::D32_SFLOAT_S8_UINT] {
            assert_eq!(compare_copy_route(format, vk::ImageAspectFlags::STENCIL, BOTH), Err(COMPARE_ON_COLOR_FORMAT));
        }
        for format in [F::D32_SFLOAT, F::D16_UNORM, F::D32_SFLOAT_S8_UINT, F::UNDEFINED] {
            assert_eq!(compare_copy_route(format, vk::ImageAspectFlags::COLOR, BOTH), Err(COMPARE_ON_COLOR_FORMAT), "{format:?}");
        }
    }

    #[test]
    fn n21ns_offer_reads_only_the_reported_extension() {
        let with: BTreeSet<String> =
            ["VK_KHR_swapchain".to_string(), "VK_EXT_depth_range_unrestricted".to_string()].into_iter().collect();
        let without: BTreeSet<String> = ["VK_KHR_swapchain".to_string(), "VK_EXT_depth_clip_enable".to_string()].into_iter().collect();
        assert_eq!(CompareCopyOffer::of_extensions(&with, false), RANGE);
        assert_eq!(CompareCopyOffer::of_extensions(&with, true), BOTH);
        assert_eq!(CompareCopyOffer::of_extensions(&without, true), CONVERT);
        assert_eq!(CompareCopyOffer::of_extensions(&BTreeSet::new(), false), NOTHING);
    }

    #[test]
    fn n21ns_check_accepts_the_matching_copy_and_names_each_mismatch() {
        let state = comparing();
        let (selected, copy) = rig(F::R32_SFLOAT, F::D32_SFLOAT);
        assert_eq!(check_depth_copy(&selected, &copy, &state, RANGE), Ok(CompareCopyRoute::Bytes { depth: F::D32_SFLOAT }));
        let (sel16, copy16) = rig(F::R16_UNORM, F::D16_UNORM);
        assert_eq!(check_depth_copy(&sel16, &copy16, &state, NOTHING), Ok(CompareCopyRoute::Bytes { depth: F::D16_UNORM }));

        let unresolved = Err("compare_sampler_view_unresolved");
        // Another view's copy, the source's own image, a copy of another format, aspect, size or view type, a null copy.
        let other_view = surface(1, 99, F::R32_SFLOAT, vk::ImageAspectFlags::COLOR, 64, 32);
        let cases: Vec<DepthCopy> = vec![
            DepthCopy { source: (selected.image, other_view, MAP), ..copy },
            DepthCopy { source: (id(7), selected.surface, MAP), ..copy },
            DepthCopy { image: selected.image, ..copy },
            DepthCopy { surface: Surface { image: selected.surface.image, ..copy.surface }, ..copy },
            DepthCopy { surface: Surface { format: F::D16_UNORM, ..copy.surface }, ..copy },
            DepthCopy { surface: Surface { aspect: vk::ImageAspectFlags::COLOR, ..copy.surface }, ..copy },
            DepthCopy {
                surface: Surface { extent: vk::Extent3D { width: 32, height: 32, depth: 1 }, ..copy.surface },
                ..copy
            },
            DepthCopy { surface: Surface { image: vk::Image::null(), ..copy.surface }, ..copy },
            DepthCopy { surface: Surface { view: vk::ImageView::null(), ..copy.surface }, ..copy },
            DepthCopy { ty: vk::ImageViewType::TYPE_2D_ARRAY, ..copy },
        ];
        for (n, bad) in cases.iter().enumerate() {
            assert_eq!(check_depth_copy(&selected, bad, &state, RANGE), unresolved, "case {n}");
        }
        // View types: the four a depth comparison takes, and one it does not.
        for (ty, layers) in [
            (vk::ImageViewType::TYPE_2D, 1),
            (vk::ImageViewType::TYPE_2D_ARRAY, 3),
            (vk::ImageViewType::CUBE, 6),
            (vk::ImageViewType::CUBE_ARRAY, 12),
        ] {
            let sel = SamplingView { ty, ..selected };
            let range = ViewRange { layers, ..ONE };
            let c = DepthCopy { ty, source_range: range, range, ..copy };
            assert!(check_depth_copy(&sel, &c, &state, RANGE).is_ok(), "{ty:?}");
        }
        // 1D and 3D views (array or not) are no image of a depth comparison: their own reason, whatever the format, copy or window.
        for ty in [vk::ImageViewType::TYPE_1D, vk::ImageViewType::TYPE_1D_ARRAY, vk::ImageViewType::TYPE_3D] {
            let sel = SamplingView { ty, ..selected };
            assert_eq!(check_depth_copy(&sel, &DepthCopy { ty, ..copy }, &state, RANGE), Err(COMPARE_SAMPLER_NOT_DEPTH), "{ty:?}");
            assert_eq!(check_depth_copy(&sel, &DepthCopy { ty, ..copy }, &state, NOTHING), Err(COMPARE_SAMPLER_NOT_DEPTH), "{ty:?}: the view type is asked before the format");
        }
        // Component mapping: X is the compare channel. IDENTITY and R are taken, any other select is the swizzle name.
        for first in [vk::ComponentSwizzle::IDENTITY, vk::ComponentSwizzle::R] {
            let mapping = [first, vk::ComponentSwizzle::G, vk::ComponentSwizzle::B, vk::ComponentSwizzle::A];
            let sel = SamplingView { mapping, ..selected };
            let c = DepthCopy { source: (sel.image, sel.surface, mapping), mapping, ..copy };
            assert!(check_depth_copy(&sel, &c, &state, RANGE).is_ok(), "{first:?}");
        }
        for first in [
            vk::ComponentSwizzle::G,
            vk::ComponentSwizzle::B,
            vk::ComponentSwizzle::A,
            vk::ComponentSwizzle::ZERO,
            vk::ComponentSwizzle::ONE,
        ] {
            let mapping = [first; 4];
            let sel = SamplingView { mapping, ..selected };
            let c = DepthCopy { source: (sel.image, sel.surface, mapping), mapping, ..copy };
            assert_eq!(check_depth_copy(&sel, &c, &state, RANGE), Err("compare_sampler_swizzle_unsupported"), "{first:?}");
            let c = DepthCopy { mapping, ..copy };
            assert_eq!(check_depth_copy(&selected, &c, &state, RANGE), Err("compare_sampler_swizzle_unsupported"), "{first:?}");
        }
        // Samples: a multisampled image takes no sampler and no buffer copy.
        let ms = DepthCopy { samples: vk::SampleCountFlags::TYPE_4, ..copy };
        assert_eq!(check_depth_copy(&selected, &ms, &state, RANGE), Err("compare_sampler_depth_format_unsupported"));
        let ms = SamplingView { samples: vk::SampleCountFlags::TYPE_4, ..selected };
        assert_eq!(check_depth_copy(&ms, &copy, &state, RANGE), Err("compare_sampler_depth_format_unsupported"));
        // The route's own refusals come through unchanged.
        assert_eq!(check_depth_copy(&selected, &copy, &state, NOTHING), Err(super::super::upload::IMAGE_REFILL_DEPTH_RANGE));
        let stencil = SamplingView {
            surface: Surface { aspect: vk::ImageAspectFlags::STENCIL, ..selected.surface },
            ..selected
        };
        assert_eq!(check_depth_copy(&stencil, &copy, &state, BOTH), Err(COMPARE_ON_COLOR_FORMAT));
    }

    #[test]
    fn n21ns_check_needs_the_features_the_route_uses() {
        let unsupported = Err("compare_sampler_depth_format_unsupported");
        let state = comparing();
        let (selected, copy) = rig(F::R32_SFLOAT, F::D32_SFLOAT);
        // Bytes: the source is a transfer source, the copy a transfer destination, sampled with a depth comparison.
        for lacking in [Feat::SAMPLED_IMAGE, Feat::SAMPLED_IMAGE_DEPTH_COMPARISON, Feat::TRANSFER_DST] {
            let c = DepthCopy { features: copy.features & !lacking, ..copy };
            assert_eq!(check_depth_copy(&selected, &c, &state, RANGE), unsupported, "{lacking:?}");
        }
        let s = SamplingView { features: selected.features & !Feat::TRANSFER_SRC, ..selected };
        assert_eq!(check_depth_copy(&s, &copy, &state, RANGE), unsupported);
        // Linear filtering and the min/max reduction need their features on the copy.
        let mut linear = state;
        linear.mag_linear = true;
        assert_eq!(check_depth_copy(&selected, &copy, &linear, RANGE), unsupported);
        let c = DepthCopy { features: copy.features | Feat::SAMPLED_IMAGE_FILTER_LINEAR, ..copy };
        assert!(check_depth_copy(&selected, &c, &linear, RANGE).is_ok());
        let mut minimum = state;
        minimum.reduction = Reduction::Min;
        assert_eq!(check_depth_copy(&selected, &c, &minimum, RANGE), unsupported);
        let c = DepthCopy { features: c.features | Feat::SAMPLED_IMAGE_FILTER_MINMAX, ..c };
        assert!(check_depth_copy(&selected, &c, &minimum, RANGE).is_ok());
        // Convert: the copy is a depth attachment, the source is sampled; a transfer feature is not asked.
        let (colour, mut made) = rig(F::R8G8B8A8_UNORM, F::D32_SFLOAT);
        made.features = Feat::SAMPLED_IMAGE | Feat::SAMPLED_IMAGE_DEPTH_COMPARISON | Feat::TRANSFER_DST;
        assert_eq!(check_depth_copy(&colour, &made, &state, CONVERT), unsupported, "no depth attachment");
        made.features = Feat::SAMPLED_IMAGE | Feat::SAMPLED_IMAGE_DEPTH_COMPARISON | Feat::DEPTH_STENCIL_ATTACHMENT;
        let colour = SamplingView { features: Feat::SAMPLED_IMAGE, ..colour };
        assert_eq!(check_depth_copy(&colour, &made, &state, CONVERT), Ok(CompareCopyRoute::Convert { depth: F::D32_SFLOAT }));
        let colour = SamplingView { features: Feat::empty(), ..colour };
        assert_eq!(check_depth_copy(&colour, &made, &state, CONVERT), unsupported, "a source that cannot be sampled");
        // Without the converting draw the same format keeps its refusal.
        assert_eq!(check_depth_copy(&colour, &made, &state, RANGE), Err(COMPARE_ON_COLOR_FORMAT));
    }

    /// The copy is made level for level and layer for layer, so it serves a view only over the same window; the window must be one the view type and the
    /// image's mip chain can have. Must change nothing: the matching window of every view type is accepted (`n21ns_check_accepts_...`).
    #[test]
    fn n21ns2_check_names_the_mip_range_and_layer_count() {
        let unresolved = Err("compare_sampler_view_unresolved");
        let state = comparing();
        let (selected, copy) = rig(F::R32_SFLOAT, F::D32_SFLOAT);
        let with = |range: ViewRange| DepthCopy { range, ..copy };
        let window = |base_level, levels, base_layer, layers| ViewRange { base_level, levels, base_layer, layers };
        // A copy of another window than the view's: another base level, level count, base layer or layer count.
        for other in [window(1, 1, 0, 1), window(0, 2, 0, 1), window(0, 1, 1, 1)] {
            assert_eq!(check_depth_copy(&selected, &with(other), &state, RANGE), unresolved, "{other:?}");
        }
        // The same window on both sides: a mip chain inside the 64 by 32 base size (seven levels: 64, 32, 16, 8, 4, 2, 1) is accepted, the eighth level is not.
        for levels in 1..=6 {
            let r = window(0, levels, 0, 1);
            let c = DepthCopy { source_range: r, range: r, ..copy };
            assert!(check_depth_copy(&selected, &c, &state, RANGE).is_ok(), "{levels} levels");
        }
        let r = window(0, 8, 0, 1);
        assert_eq!(check_depth_copy(&selected, &DepthCopy { source_range: r, range: r, ..copy }, &state, RANGE), unresolved, "more levels than the chain has");
        let r = window(2, 3, 0, 1);
        assert!(check_depth_copy(&selected, &DepthCopy { source_range: r, range: r, ..copy }, &state, RANGE).is_ok(), "a window past level 0: the extent is the view's base");
        // No level, no layer, and a window that overflows.
        for r in [window(0, 0, 0, 1), window(0, 1, 0, 0), window(u32::MAX, 2, 0, 1), window(0, 1, u32::MAX, 2)] {
            assert_eq!(check_depth_copy(&selected, &DepthCopy { source_range: r, range: r, ..copy }, &state, RANGE), unresolved, "{r:?}");
        }
        // The layer count a view type can have: 2D one, 2D array any, cube six, cube array a multiple of six.
        for (ty, layers, fits) in [
            (vk::ImageViewType::TYPE_2D, 1, true),
            (vk::ImageViewType::TYPE_2D, 2, false),
            (vk::ImageViewType::TYPE_2D_ARRAY, 1, true),
            (vk::ImageViewType::TYPE_2D_ARRAY, 9, true),
            (vk::ImageViewType::CUBE, 6, true),
            (vk::ImageViewType::CUBE, 5, false),
            (vk::ImageViewType::CUBE, 12, false),
            (vk::ImageViewType::CUBE_ARRAY, 6, true),
            (vk::ImageViewType::CUBE_ARRAY, 18, true),
            (vk::ImageViewType::CUBE_ARRAY, 7, false),
            (vk::ImageViewType::CUBE_ARRAY, 0, false),
            (vk::ImageViewType::TYPE_3D, 1, false),
            (vk::ImageViewType::TYPE_1D, 1, false),
        ] {
            assert_eq!(view_layers_fit(ty, layers), fits, "{ty:?} x {layers}");
            if compare_view_type_ok(ty) {
                let sel = SamplingView { ty, ..selected };
                let r = ViewRange { layers, ..ONE };
                let c = DepthCopy { ty, source_range: r, range: r, ..copy };
                assert_eq!(check_depth_copy(&sel, &c, &state, RANGE).is_ok(), fits, "{ty:?} x {layers}");
            }
        }
        // The mip chain length: floor(log2(max side)) + 1, none for an empty extent.
        assert_eq!([max_levels(1, 1), max_levels(64, 32), max_levels(100, 50), max_levels(32, 64), max_levels(0, 0)], [1, 7, 7, 7, 0]);
        // The filter the state asks: linear for any linear filter or mip filter, minmax for a min or max reduction, nothing for a nearest average sampler.
        let mut s = comparing();
        s.mag_linear = false;
        s.min_linear = false;
        s.mip = Mip::Point;
        s.reduction = Reduction::Average;
        assert_eq!(CopyFilter::of(&s), CopyFilter { linear: false, minmax: false });
        s.mip = Mip::Linear;
        assert_eq!(CopyFilter::of(&s), CopyFilter { linear: true, minmax: false });
        s.mip = Mip::Point;
        s.min_linear = true;
        s.reduction = Reduction::Max;
        assert_eq!(CopyFilter::of(&s), CopyFilter { linear: true, minmax: true });
        // A device with no filter features still takes a nearest, averaging sampler (the filter of the pair publication, `CopyFilter::default()`).
        let bare = DepthCopy { features: Feat::SAMPLED_IMAGE | Feat::SAMPLED_IMAGE_DEPTH_COMPARISON | Feat::TRANSFER_DST, ..copy };
        assert!(check_copy(&selected, &bare, CopyFilter::default(), RANGE).is_ok());
        assert_eq!(check_copy(&selected, &bare, CopyFilter { linear: true, minmax: false }, RANGE), Err("compare_sampler_depth_format_unsupported"));
        assert_eq!(check_copy(&selected, &bare, CopyFilter { linear: false, minmax: true }, RANGE), Err("compare_sampler_depth_format_unsupported"));
    }

    /// The converting route end to end through the pair: a made-up device that offers the draw serves a UNORM colour view with a D32 copy checked against the
    /// Convert features; one that does not keeps the named refusal; an integer view is refused whatever the device offers.
    #[test]
    fn n21ns2_pair_over_a_converted_copy() {
        let key = Key::ssharp(&words(), false, None);
        let state = state_for(words(), false, caps(), SampleUses::default()).unwrap();
        let (mut selected, mut copy) = rig(F::R8G8B8A8_UNORM, F::D32_SFLOAT);
        selected.features = Feat::SAMPLED_IMAGE;
        copy.features = Feat::SAMPLED_IMAGE | Feat::SAMPLED_IMAGE_DEPTH_COMPARISON | Feat::DEPTH_STENCIL_ATTACHMENT;
        copy.convert_pass = true;
        let (made, next) = (RefCell::new(Vec::new()), Cell::new(0));
        let with = CopySamplerSlots { slots: slots(selected, &made, &next), depth_copy: Some(copy) };
        let pair = with.pair(&profile(&[]), selected.image, selected.surface, MAP, key, state).unwrap();
        assert_eq!((pair.image, pair.view), (copy.image, copy.surface));
        assert_eq!(pair.view.format, F::D32_SFLOAT);
        assert!(matches!(pair.comparison, Comparison::Native(_)));
        // A copy made without the draw (`convert_pass` false) is the named refusal of the format, with no slot made.
        let (made, next) = (RefCell::new(Vec::new()), Cell::new(0));
        let without = CopySamplerSlots { slots: slots(selected, &made, &next), depth_copy: Some(DepthCopy { convert_pass: false, ..copy }) };
        assert_eq!(without.pair(&profile(&[]), selected.image, selected.surface, MAP, key, state).err(), Some(COMPARE_ON_COLOR_FORMAT));
        assert!(made.borrow().is_empty());
        // An integer colour view has no route on any device.
        let (int_sel, int_copy) = rig(F::R8G8B8A8_UINT, F::D32_SFLOAT);
        let int_copy = DepthCopy { convert_pass: true, ..int_copy };
        let (made, next) = (RefCell::new(Vec::new()), Cell::new(0));
        let ints = CopySamplerSlots { slots: slots(int_sel, &made, &next), depth_copy: Some(int_copy) };
        assert_eq!(ints.pair(&profile(&["VK_EXT_depth_range_unrestricted"]), int_sel.image, int_sel.surface, MAP, key, state).err(), Some(COMPARE_ON_COLOR_FORMAT));
        // A 3D colour view: the pair refuses it by the view type's own name.
        let sel3d = SamplingView { ty: vk::ImageViewType::TYPE_3D, ..selected };
        let (made, next) = (RefCell::new(Vec::new()), Cell::new(0));
        let volume = CopySamplerSlots { slots: slots(sel3d, &made, &next), depth_copy: Some(DepthCopy { ty: vk::ImageViewType::TYPE_3D, ..copy }) };
        assert_eq!(volume.pair(&profile(&[]), sel3d.image, sel3d.surface, MAP, key, state).err(), Some(COMPARE_SAMPLER_NOT_DEPTH));
    }

    fn profile(extensions: &[&str]) -> DeviceProfile {
        DeviceProfile {
            offer: crate::gpu::offer::Offer {
                report: crate::gpu::offer::Report {
                    extensions: extensions.iter().map(|e| e.to_string()).collect(),
                    ..Default::default()
                },
            },
            modes: crate::gpu::offer_modes::Modes::NONE,
            enabled: [1u8].as_slice().into(),
            upscaler: Default::default(),
            shaders: ShaderBackend::Pipelines,
            bindings: BindingBackend::Sets,
        }
    }

    /// The slots of a made-up device. `made` records each slot request: (purpose is the compare one, state.compare).
    fn slots<'a>(selected: SamplingView, made: &'a RefCell<Vec<(bool, bool)>>, next: &'a Cell<u32>) -> SamplerSlots<'a, impl Fn(Key, SamplerState) -> Result<Value, &'static str> + 'a> {
        SamplerSlots {
            caps: caps(),
            uses: SampleUses::default(),
            prepared: None,
            selected,
            slot: move |key: Key, state: SamplerState| {
                made.borrow_mut().push((key.purpose == Purpose::CompareSampler, state.compare));
                next.set(next.get() + 1);
                Ok(Value { index: next.get(), binding: 0, class: 0, dim: 0, layout_ok: 1 })
            },
        }
    }

    #[test]
    fn n21ns_pair_over_a_copy_publishes_the_copy_and_changes_nothing_else() {
        let key = Key::ssharp(&words(), false, None);
        let state = state_for(words(), false, caps(), SampleUses::default()).unwrap();

        // No copy: the colour view keeps its named refusal. With a copy of a device that lacks what the route needs, the route's name.
        let (selected, copy) = rig(F::R32_SFLOAT, F::D32_SFLOAT);
        let (made, next) = (RefCell::new(Vec::new()), Cell::new(0));
        let none = CopySamplerSlots { slots: slots(selected, &made, &next), depth_copy: None };
        let device = profile(&["VK_EXT_depth_range_unrestricted"]);
        assert_eq!(none.pair(&device, selected.image, selected.surface, MAP, key, state).err(), Some(COMPARE_ON_COLOR_FORMAT));
        assert!(made.borrow().is_empty(), "a refusal makes no slot");
        let bare = profile(&[]);
        let with = CopySamplerSlots { slots: slots(selected, &made, &next), depth_copy: Some(copy) };
        assert_eq!(
            with.pair(&bare, selected.image, selected.surface, MAP, key, state).err(),
            Some(super::super::upload::IMAGE_REFILL_DEPTH_RANGE)
        );
        assert!(made.borrow().is_empty());

        // The device offers the extension: the pair is over the copy; the ordinary form keeps the game's state, the comparing form compares.
        let pair = with.pair(&device, selected.image, selected.surface, MAP, key, state).unwrap();
        assert_eq!((pair.image, pair.view, pair.mapping), (copy.image, copy.surface, copy.mapping));
        assert_eq!((pair.key, pair.state), (key, state));
        assert_eq!(pair.view.aspect, vk::ImageAspectFlags::DEPTH);
        let Comparison::Native(compare) = pair.comparison else { panic!("a depth copy compares natively") };
        assert_ne!(pair.ordinary.index, compare.index);
        assert_eq!(*made.borrow(), vec![(false, false), (true, true)]);
        let keys = pair.keys().unwrap();
        assert_eq!(keys[1].purpose, Purpose::CompareSampler);

        // A pair asked for another view is not served the copy.
        let mut other = selected.surface;
        other.view = vk::ImageView::from_raw(77);
        assert_eq!(
            with.pair(&device, selected.image, other, MAP, key, state).err(),
            Some("compare_sampler_view_unresolved")
        );

        // Must change nothing: a depth view is answered by the inner slots exactly as before, and no copy is read.
        let depth = surface(5, 55, F::D32_SFLOAT, vk::ImageAspectFlags::DEPTH, 64, 32);
        let native = SamplingView {
            image: id(5),
            surface: depth,
            mapping: MAP,
            ty: vk::ImageViewType::TYPE_2D,
            samples: vk::SampleCountFlags::TYPE_1,
            features: Feat::SAMPLED_IMAGE | Feat::SAMPLED_IMAGE_DEPTH_COMPARISON,
            border_swizzle: false,
        };
        let (made_a, next_a) = (RefCell::new(Vec::new()), Cell::new(0));
        let (made_b, next_b) = (RefCell::new(Vec::new()), Cell::new(0));
        let inner = slots(native, &made_a, &next_a);
        let wrapped = CopySamplerSlots { slots: slots(native, &made_b, &next_b), depth_copy: Some(copy) };
        let plain = inner.pair(&device, native.image, depth, MAP, key, state).unwrap();
        let through = wrapped.pair(&device, native.image, depth, MAP, key, state).unwrap();
        assert_eq!(plain, through);
        assert_eq!((through.image, through.view), (native.image, depth));
        assert_eq!(*made_a.borrow(), *made_b.borrow());
    }
}
