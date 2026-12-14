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
//   the fragment depth. A depth attachment of D32_SFLOAT keeps [0,1] without the extension, so the value is clamped there (Vulkan, Depth
//   test / fragment depth clamp to the viewport range [0,1]); with the extension the R32 plane takes the Bytes route and is exact.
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
}

/// Whether `copy` is the depth image of the selected colour view for a comparing sampler `state`, and the route it was made by.
///
/// Field coverage:
/// * `copy.source` must be the selection exactly (image id, surface, mapping): another view's copy is `compare_sampler_view_unresolved`.
/// * Component mapping (DST_SEL X): IDENTITY or R only, on the source and on the copy (the compare reads the first channel); any other
///   is `compare_sampler_swizzle_unsupported`, as the depth path names it. The first channel is what the AMD compare reads.
/// * View type: 2D, 2D array, cube, cube array, and the copy's equals the source's. Another type is `compare_sampler_view_unresolved`.
/// * Samples: one, on both. A multisampled image cannot be sampled with a sampler or buffer-copied (Vulkan).
/// * Extent: the copy's width and height equal the source's: a copy of another size is `compare_sampler_view_unresolved`.
/// * Format: the copy's is the route's depth format and its aspect DEPTH.
/// * Format features: the copy needs SAMPLED_IMAGE and SAMPLED_IMAGE_DEPTH_COMPARISON, TRANSFER_DST (Bytes) or DEPTH_STENCIL_ATTACHMENT
///   (Convert), FILTER_LINEAR where the state filters linearly, and FILTER_MINMAX where it reduces. The source needs TRANSFER_SRC
///   (Bytes) or SAMPLED_IMAGE (Convert). Missing: `compare_sampler_depth_format_unsupported`.
pub(crate) fn check_depth_copy(
    selected: &SamplingView,
    copy: &DepthCopy,
    state: &SamplerState,
    offer: CompareCopyOffer,
) -> Result<CompareCopyRoute, &'static str> {
    use vk::ComponentSwizzle as C;
    let route = compare_copy_route(selected.surface.format, selected.surface.aspect, offer)?;
    if copy.source != (selected.image, selected.surface, selected.mapping)
        || copy.image == selected.image
        || copy.surface.image == vk::Image::null()
        || copy.surface.view == vk::ImageView::null()
        || copy.surface.image == selected.surface.image
        || copy.surface.aspect != vk::ImageAspectFlags::DEPTH
        || copy.surface.format != route.depth()
        || (copy.surface.extent.width, copy.surface.extent.height) != (selected.surface.extent.width, selected.surface.extent.height)
        || copy.ty != selected.ty
        || !matches!(
            selected.ty,
            vk::ImageViewType::TYPE_2D
                | vk::ImageViewType::TYPE_2D_ARRAY
                | vk::ImageViewType::CUBE
                | vk::ImageViewType::CUBE_ARRAY
        )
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
    let linear = state.mag_linear || state.min_linear || state.mip == Mip::Linear;
    let ok = selected.features.contains(source_needs)
        && copy.features.contains(
            vk::FormatFeatureFlags2::SAMPLED_IMAGE | vk::FormatFeatureFlags2::SAMPLED_IMAGE_DEPTH_COMPARISON | made_by,
        )
        && (!linear || copy.features.contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_LINEAR))
        && (state.reduction == Reduction::Average
            || copy.features.contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_MINMAX));
    if !ok {
        return Err("compare_sampler_depth_format_unsupported");
    }
    Ok(route)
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
        for ty in [
            vk::ImageViewType::TYPE_2D,
            vk::ImageViewType::TYPE_2D_ARRAY,
            vk::ImageViewType::CUBE,
            vk::ImageViewType::CUBE_ARRAY,
        ] {
            let sel = SamplingView { ty, ..selected };
            assert!(check_depth_copy(&sel, &DepthCopy { ty, ..copy }, &state, RANGE).is_ok(), "{ty:?}");
        }
        for ty in [vk::ImageViewType::TYPE_1D, vk::ImageViewType::TYPE_3D] {
            let sel = SamplingView { ty, ..selected };
            assert_eq!(check_depth_copy(&sel, &DepthCopy { ty, ..copy }, &state, RANGE), unresolved, "{ty:?}");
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
