//! Sampler preparation for an exact, versioned image view.

#![allow(dead_code)] // I and T provide the resolver and the versioned slot cache.

use ash::vk;
use std::sync::atomic::{AtomicU8, Ordering};

use super::super::{
    bindless::{Key, Purpose, Value},
    bordertable::{self, BorderSwizzle},
    issue::seam::Surface,
    resource::{
        Comparison, DeviceProfile, ImageId, NativeSamplers, PreparedShader, SamplerPair, SamplerState,
    },
};
use crate::gpu::native_pass::rres_sampler::{self, Mip, Reduction, SampleUses, SamplerCaps};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum TextureFiltering {
    Game = 0,
    Anisotropic8x = 8,
    Anisotropic16x = 16,
}

static TEXTURE_FILTERING: AtomicU8 = AtomicU8::new(TextureFiltering::Game as u8);

pub(crate) fn set_texture_filtering(filtering: TextureFiltering) {
    TEXTURE_FILTERING.store(filtering as u8, Ordering::Relaxed);
}

pub(crate) fn texture_filtering() -> TextureFiltering {
    match TEXTURE_FILTERING.load(Ordering::Relaxed) {
        8 => TextureFiltering::Anisotropic8x,
        16 => TextureFiltering::Anisotropic16x,
        _ => TextureFiltering::Game,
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
            return Err("compare_on_color_format");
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
