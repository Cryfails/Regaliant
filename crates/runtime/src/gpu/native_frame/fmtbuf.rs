//! Formatted buffers by the card's own units: which Vulkan format, swizzle and limits a V# maps to.
//!
//! A V# names a unified buffer format (`FORMAT`, word 3 bits 18:12; RDNA 2 ISA, Table 37, "Buffer Resource Descriptor", values
//! of Mesa's `gfx10-rsrc.json` `GFX10_FORMAT`, `rdna::format`) and a destination swizzle (`DST_SEL_X..W`, word 3 bits 11:0: 0 is
//! the constant 0, 1 the constant 1, 4 to 7 the components R, G, B, A of the data; the ISA table gives no other value). A native
//! engine gives the card's own vertex input or texel buffer unit a Vulkan format, so the card converts. This file is the one
//! rule that turns a V# into that format or into a named refusal:
//!
//! * a format with no Vulkan format of the same bit layout (the blocks, the sRGB ones, the packed ones whose component order
//!   Vulkan has no format for, 3-component 8 and 16 bit data) is `buffer_format_unsupported`;
//! * a swizzle Vulkan cannot express (a buffer view and a vertex attribute have none) is `buffer_swizzle_unsupported`: the
//!   identity, a component the format lacks selected as its default (0, 0, 0, 1: Vulkan's defaults for the missing components
//!   of a texel or an attribute, the same ones a buffer format load gives), and for a four 8-bit component format the swizzle
//!   B, G, R, A, which is the `B8G8R8A8` format;
//! * a V# with `ADD_TID_ENABLE` or `SWIZZLE_ENABLE` (AMD's swizzled buffer layout) is `buffer_swizzled_addressing`.
//!
//! The device's own limits (`maxTexelBufferElements`, the texel buffer offset alignment, `maxVertexInputAttributeOffset`,
//! `maxVertexInputBindingStride`) and the format's feature flags are checked against the same function's output by the callers.

use ash::vk;
use rdna::format::{self, Num};
use rdna::translate::NumClass;

/// The refusal names of this file.
pub mod refusal {
    pub const FORMAT_UNSUPPORTED: &str = "buffer_format_unsupported";
    pub const SWIZZLE_UNSUPPORTED: &str = "buffer_swizzle_unsupported";
    pub const SWIZZLED_ADDRESSING: &str = "buffer_swizzled_addressing";
    pub const TEXEL_STRIDE_NOT_ELEMENT: &str = "texel_stride_not_element";
    pub const TEXEL_OFFSET_NOT_ELEMENT: &str = "texel_offset_not_element";
    pub const TEXEL_OFFSET_ALIGNMENT: &str = "texel_offset_alignment";
    pub const TEXEL_RANGE_OVER_LIMIT: &str = "texel_range_over_limit";
    pub const TEXEL_CLASS_MISMATCH: &str = "texel_class_mismatch";
    pub const TEXEL_STORE_PARTIAL: &str = "texel_store_partial";
    pub const VERTEX_ATTR_CLASS_MISMATCH: &str = "vertex_attr_class_mismatch";
    pub const VERTEX_OFFSET_OVER_LIMIT: &str = "vertex_offset_over_limit";
    pub const VERTEX_STRIDE_OVER_LIMIT: &str = "vertex_stride_over_limit";
    pub const VERTEX_FETCH_MISALIGNED: &str = "vertex_fetch_misaligned";
    pub const VERTEX_INPUT_OVER_LIMIT: &str = "vertex_input_over_limit";
    pub const VERTEX_FIRST_INSTANCE: &str = "vertex_first_instance";
    pub const VERTEX_INPUT_UNAVAILABLE: &str = "vertex_input_unavailable";
    pub const TEXEL_UNAVAILABLE: &str = "texel_buffer_unavailable";
    /// A V# range shorter than one element of its format: a view of it has no texel.
    pub const TEXEL_RANGE_EMPTY: &str = "texel_range_empty";
}

/// A V#'s format as the card's unit takes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mapped {
    pub format: vk::Format,
    /// The class of the value the unit gives (float: UNORM, SNORM, SCALED, FLOAT; signed or unsigned: SINT, UINT).
    pub class: NumClass,
    /// Bytes of one element.
    pub bytes: u32,
    /// Components the format has.
    pub comps: u8,
    /// The alignment Vulkan wants of an attribute's address: the component size, the whole element for a packed format.
    pub align: u32,
}

/// `DST_SEL` value of the data component `i` (0 R, 1 G, 2 B, 3 A): RDNA 2 ISA, Table 37.
const fn sel(i: u32) -> u16 {
    4 + i as u16
}

/// The identity swizzle (R, G, B, A).
pub const IDENTITY: u16 = sel(0) | sel(1) << 3 | sel(2) << 6 | sel(3) << 9;
/// B, G, R, A.
const BGRA: u16 = sel(2) | sel(1) << 3 | sel(0) << 6 | sel(3) << 9;

/// The Vulkan formats of the unified formats with one, as `(unified id, vulkan format)`: the same component layout and number
/// format. The first component (X) of a unified format is the least significant bits; the layouts are `rdna::format`'s
/// (`bits`, X first).
fn vulkan(id: u16) -> Option<vk::Format> {
    use vk::Format as V;
    Some(match id {
        1 => V::R8_UNORM,
        2 => V::R8_SNORM,
        3 => V::R8_USCALED,
        4 => V::R8_SSCALED,
        5 => V::R8_UINT,
        6 => V::R8_SINT,
        7 => V::R16_UNORM,
        8 => V::R16_SNORM,
        9 => V::R16_USCALED,
        10 => V::R16_SSCALED,
        11 => V::R16_UINT,
        12 => V::R16_SINT,
        13 => V::R16_SFLOAT,
        14 => V::R8G8_UNORM,
        15 => V::R8G8_SNORM,
        16 => V::R8G8_USCALED,
        17 => V::R8G8_SSCALED,
        18 => V::R8G8_UINT,
        19 => V::R8G8_SINT,
        20 => V::R32_UINT,
        21 => V::R32_SINT,
        22 => V::R32_SFLOAT,
        23 => V::R16G16_UNORM,
        24 => V::R16G16_SNORM,
        25 => V::R16G16_USCALED,
        26 => V::R16G16_SSCALED,
        27 => V::R16G16_UINT,
        28 => V::R16G16_SINT,
        29 => V::R16G16_SFLOAT,
        // 10_11_11_FLOAT: X 11 bits, Y 11 bits, Z 10 bits from the least significant bit: B10G11R11 (R 11 bits at bit 0).
        36 => V::B10G11R11_UFLOAT_PACK32,
        // 2_10_10_10: X, Y, Z 10 bits from the least significant bit, W the top 2: A2B10G10R10 (R at bit 0).
        50 => V::A2B10G10R10_UNORM_PACK32,
        51 => V::A2B10G10R10_SNORM_PACK32,
        52 => V::A2B10G10R10_USCALED_PACK32,
        53 => V::A2B10G10R10_SSCALED_PACK32,
        54 => V::A2B10G10R10_UINT_PACK32,
        55 => V::A2B10G10R10_SINT_PACK32,
        56 => V::R8G8B8A8_UNORM,
        57 => V::R8G8B8A8_SNORM,
        58 => V::R8G8B8A8_USCALED,
        59 => V::R8G8B8A8_SSCALED,
        60 => V::R8G8B8A8_UINT,
        61 => V::R8G8B8A8_SINT,
        62 => V::R32G32_UINT,
        63 => V::R32G32_SINT,
        64 => V::R32G32_SFLOAT,
        65 => V::R16G16B16A16_UNORM,
        66 => V::R16G16B16A16_SNORM,
        67 => V::R16G16B16A16_USCALED,
        68 => V::R16G16B16A16_SSCALED,
        69 => V::R16G16B16A16_UINT,
        70 => V::R16G16B16A16_SINT,
        71 => V::R16G16B16A16_SFLOAT,
        72 => V::R32G32B32_UINT,
        73 => V::R32G32B32_SINT,
        74 => V::R32G32B32_SFLOAT,
        75 => V::R32G32B32A32_UINT,
        76 => V::R32G32B32A32_SINT,
        77 => V::R32G32B32A32_SFLOAT,
        _ => return None,
    })
}

/// The BGRA twin of an `R8G8B8A8` format (the swizzle B, G, R, A of a four 8-bit component format).
fn bgra(f: vk::Format) -> Option<vk::Format> {
    use vk::Format as V;
    Some(match f {
        V::R8G8B8A8_UNORM => V::B8G8R8A8_UNORM,
        V::R8G8B8A8_SNORM => V::B8G8R8A8_SNORM,
        V::R8G8B8A8_USCALED => V::B8G8R8A8_USCALED,
        V::R8G8B8A8_SSCALED => V::B8G8R8A8_SSCALED,
        V::R8G8B8A8_UINT => V::B8G8R8A8_UINT,
        V::R8G8B8A8_SINT => V::B8G8R8A8_SINT,
        _ => return None,
    })
}

/// Whether the swizzle `dst_sel` of a format with `comps` components is expressible without one for the first `used` components the
/// program takes (a component it does not take is never seen): each selects itself, or (a component the format lacks) itself or its
/// default constant (0 for X, Y and Z, 1 for W).
fn identity_like(dst_sel: u16, comps: u8, used: u8) -> bool {
    (0..u32::from(used.min(4))).all(|i| {
        let s = (dst_sel >> (3 * i)) & 7;
        s == sel(i) || (i >= u32::from(comps) && s == if i == 3 { 1 } else { 0 })
    })
}

/// The Vulkan format a V# with this unified `format` and `dst_sel` maps to, or the refusal that names why not. The V#'s other
/// words are checked by the callers (`swizzled`, stride, range).
pub fn map(format: u16, dst_sel: u16) -> Result<Mapped, &'static str> {
    map_used(format, dst_sel, 4)
}

/// `map` for a program that takes the first `used` components of the V#'s value (1 to 4): the swizzle of the others is not seen.
pub fn map_used(format: u16, dst_sel: u16, used: u8) -> Result<Mapped, &'static str> {
    let f = format::gfx10(format).filter(|f| !f.block && f.components() > 0).ok_or(refusal::FORMAT_UNSUPPORTED)?;
    if f.num == Num::Srgb {
        return Err(refusal::FORMAT_UNSUPPORTED);
    }
    let mut vkf = vulkan(format).ok_or(refusal::FORMAT_UNSUPPORTED)?;
    let comps = f.components() as u8;
    // (A value of 2 or 3 selects nothing the ISA table defines.)
    if (0..4u32).any(|i| matches!((dst_sel >> (3 * i)) & 7, 2 | 3)) {
        return Err(refusal::SWIZZLE_UNSUPPORTED);
    }
    if !identity_like(dst_sel, comps, used) {
        match (dst_sel & 0xFFF == BGRA, bgra(vkf)) {
            (true, Some(b)) => vkf = b,
            _ => {
                // (Named once for each format and swizzle: what the unit has no form for.)
                static SEEN: std::sync::Mutex<Vec<(u16, u16)>> = std::sync::Mutex::new(Vec::new());
                if let Ok(mut seen) = SEEN.lock() {
                    if !seen.contains(&(format, dst_sel)) {
                        seen.push((format, dst_sel));
                        crate::info!("buffer_swizzle_unsupported: format {format:#x} ({} components) DST_SEL {dst_sel:#05x}", comps);
                    }
                }
                return Err(refusal::SWIZZLE_UNSUPPORTED);
            }
        }
    }
    let class = match f.num {
        Num::Uint => NumClass::Uint,
        Num::Sint => NumClass::Sint,
        _ => NumClass::Float,
    };
    let bytes = f.bytes();
    let packed = f.bits.iter().filter(|&&b| b != 0).any(|&b| b != 8 && b != 16 && b != 32);
    let align = if packed { bytes } else { u32::from(f.bits[0]) / 8 };
    Ok(Mapped { format: vkf, class, bytes, comps, align })
}

/// A V# in AMD's swizzled layout (`ADD_TID_ENABLE`, word 3 bit 23; `SWIZZLE_ENABLE`, word 1 bit 31; RDNA 2 ISA, Table 37, "Swizzle
/// enable: swizzle AOS according to stride, index_stride, and element_size, else linear"): refused by name, not emulated.
pub fn swizzled(v: &crate::gpu::desc::Vsharp) -> bool {
    v.add_tid || v.swizzle_en()
}

/// The device limits the vertex and texel unit checks read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// `maxTexelBufferElements`.
    pub max_texel_elements: u32,
    /// `VkPhysicalDeviceTexelBufferAlignmentProperties`: the offset alignment (bytes) of a uniform / storage texel buffer view and
    /// whether a single element's alignment is enough. `minTexelBufferOffsetAlignment` when the device reports no such property.
    pub uniform_align: u64,
    pub uniform_single: bool,
    pub storage_align: u64,
    pub storage_single: bool,
    /// `maxVertexInputAttributeOffset`, `maxVertexInputBindingStride`, `maxVertexInputAttributes`, `maxVertexInputBindings`.
    pub max_attr_offset: u32,
    pub max_binding_stride: u32,
    pub max_attributes: u32,
    pub max_bindings: u32,
}

impl Limits {
    /// The limits Vulkan guarantees every device (specification, "Limits": the minimum of each).
    pub const GUARANTEED: Limits = Limits {
        max_texel_elements: 1 << 27,
        uniform_align: 16,
        uniform_single: false,
        storage_align: 16,
        storage_single: false,
        max_attr_offset: 2047,
        max_binding_stride: 2048,
        max_attributes: 16,
        max_bindings: 16,
    };
}

/// The limits of the device in use. Without the texel buffer alignment feature the offset of a buffer view is a multiple of
/// `minTexelBufferOffsetAlignment` (Vulkan, `VkBufferViewCreateInfo` valid usage).
pub fn device_limits() -> Limits {
    let l = &crate::gpu::vk::ctx().limits;
    Limits {
        max_texel_elements: l.max_texel_buffer_elements,
        uniform_align: l.min_texel_buffer_offset_alignment,
        uniform_single: false,
        storage_align: l.min_texel_buffer_offset_alignment,
        storage_single: false,
        max_attr_offset: l.max_vertex_input_attribute_offset,
        max_binding_stride: l.max_vertex_input_binding_stride,
        max_attributes: l.max_vertex_input_attributes,
        max_bindings: l.max_vertex_input_bindings,
    }
}

/// The offset a buffer view of `bytes`-byte elements must be a multiple of (Vulkan, `VkBufferViewCreateInfo` offset: the
/// alignment bytes, or with the single-texel property the lesser of them and the element size).
pub fn view_alignment(l: &Limits, storage: bool, element: u32) -> u64 {
    let (a, single) = if storage { (l.storage_align, l.storage_single) } else { (l.uniform_align, l.uniform_single) };
    let a = a.max(1);
    if single { a.min(u64::from(element).max(1)) } else { a }
}

/// The checks of one texel buffer binding: a V# range (`range` bytes at `offset` in its buffer) used by accesses at `offsets`
/// (their constant byte offsets) with the V#'s `stride`, in a format of `m`. Checked in this order, each its own name.
pub fn texel_binding(l: &Limits, storage: bool, m: &Mapped, stride: u32, offset: u64, range: u64, offsets: &[u32], stored_comps: Option<u8>) -> Result<(), &'static str> {
    // A stride of 0 adds no index term to the address (RDNA 2 ISA, Table 37, swizzle enable: "else linear (stride * index +
    // offset)") and counts NUM_RECORDS in bytes ("In units of stride if (stride >= 1), else in bytes"): the access is of the element at
    // the constant offset, whatever the index. Any other stride that is not the element's is not a texel buffer.
    if stride != m.bytes && stride != 0 {
        return Err(refusal::TEXEL_STRIDE_NOT_ELEMENT);
    }
    if offsets.iter().any(|o| o % m.bytes != 0) {
        return Err(refusal::TEXEL_OFFSET_NOT_ELEMENT);
    }
    if offset % view_alignment(l, storage, m.bytes) != 0 {
        return Err(refusal::TEXEL_OFFSET_ALIGNMENT);
    }
    if range / u64::from(m.bytes) > u64::from(l.max_texel_elements) {
        return Err(refusal::TEXEL_RANGE_OVER_LIMIT);
    }
    // The ISA gives a store with fewer data components than the format has no meaning for the rest: not guessed.
    if stored_comps.is_some_and(|c| c < m.comps) {
        return Err(refusal::TEXEL_STORE_PARTIAL);
    }
    Ok(())
}

/// The checks of a V# whose MTBUF loads take raw dwords and a standard unpack (`fmtplan::Form::Unpacked`): its layout is the linear one,
/// and its DST_SEL swizzle is the identity for the components each load takes (the shader applies none; a buffer format load's
/// components the format lacks keep their defaults). Cost: a few comparisons per draw and resource.
pub fn unpacked_ok(v: &crate::gpu::desc::Vsharp, mine: &[&rdna::translate::fmtplan::UnpackFetch]) -> Result<(), &'static str> {
    if swizzled(v) {
        return Err(refusal::SWIZZLED_ADDRESSING);
    }
    for u in mine {
        let comps = u.unpack.comps().min(4) as u8;
        if (0..4u32).any(|i| matches!((v.dst_sel >> (3 * i)) & 7, 2 | 3)) || !identity_like(v.dst_sel, comps, u.comps) {
            return Err(refusal::SWIZZLE_UNSUPPORTED);
        }
    }
    Ok(())
}

/// The texel buffer view a V# gives the accesses of a resource: its Vulkan format and the view's range in bytes (the whole elements
/// of the V#'s range). Refused by name before any view is made (`texel_binding`, the format mapping, the class the code uses the value
/// as against the V#'s format's (`Any`: the V#'s own, returned), the device's format features for a sampled or a storage texel buffer). `mine`: the resource's
/// accesses; `stride`, `len`, `offset`: the V#'s stride and range and the range's offset in its device buffer. The draw and the
/// dispatch both make their views here.
#[allow(clippy::too_many_arguments)]
pub fn texel_view(
    l: &Limits, supports: &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool, v: &crate::gpu::desc::Vsharp, mine: &[&rdna::translate::fmtplan::TexelAccess],
    class: NumClass, storage: bool, stride: u32, len: u64, offset: u64,
) -> Result<(vk::Format, u64, NumClass, TexelInfo), &'static str> {
    if swizzled(v) {
        return Err(refusal::SWIZZLED_ADDRESSING);
    }
    let own = mine.iter().find_map(|t| t.own_format);
    let used = mine.iter().map(|t| t.comps).max().unwrap_or(4);
    let m = map_used(own.unwrap_or(u16::from(v.format)), v.dst_sel, used)?;
    // (`NumClass::Any`: the code says no one class, the V#'s own format's is the view's.)
    if class != NumClass::Any && m.class != class {
        return Err(refusal::TEXEL_CLASS_MISMATCH);
    }
    let want = if storage { vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER } else { vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER };
    if !supports(m.format, want) {
        return Err(refusal::FORMAT_UNSUPPORTED);
    }
    let offsets: Vec<u32> = mine.iter().map(|t| t.offset).collect();
    let stored = mine.iter().filter(|t| t.store).map(|t| t.comps).min();
    texel_binding(l, storage, &m, stride, offset, len, &offsets, stored)?;
    let range = len / u64::from(m.bytes) * u64::from(m.bytes);
    if range == 0 {
        return Err(refusal::TEXEL_RANGE_EMPTY);
    }
    // What the shader's bind block says of the resource: the element's size as its stride and an index scale of 0 for a V# of stride 0.
    let info = if stride == 0 { TexelInfo { stride: m.bytes, index_scale: 0 } } else { TexelInfo { stride, index_scale: 1 } };
    Ok((m.format, range, m.class, info))
}

/// The stride and index scale words of a texel buffer resource's info block (`texel_access` reads them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TexelInfo {
    pub stride: u32,
    pub index_scale: u32,
}

/// The checks of one vertex attribute: its class against the V#'s format, its constant offset against the device's limit, the
/// binding's stride, and the address alignment Vulkan wants of the attribute (`address`: the guest range's device offset in its
/// buffer plus the attribute offset).
pub fn attribute(l: &Limits, m: &Mapped, class: NumClass, stride: u32, attr_offset: u32, address: u64) -> Result<(), &'static str> {
    if m.class != class {
        return Err(refusal::VERTEX_ATTR_CLASS_MISMATCH);
    }
    if attr_offset > l.max_attr_offset {
        return Err(refusal::VERTEX_OFFSET_OVER_LIMIT);
    }
    if stride > l.max_binding_stride {
        return Err(refusal::VERTEX_STRIDE_OVER_LIMIT);
    }
    if address % u64::from(m.align.max(1)) != 0 {
        return Err(refusal::VERTEX_FETCH_MISALIGNED);
    }
    Ok(())
}

/// The class a unified format's value has as a number class (the same rule as `map`), for formats `map` refuses too.
pub fn class_of(format: u16) -> Option<NumClass> {
    let f = format::gfx10(format)?;
    Some(match f.num {
        Num::Uint => NumClass::Uint,
        Num::Sint => NumClass::Sint,
        _ => NumClass::Float,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SELS: [u16; 6] = [0, 1, 4, 5, 6, 7];

    /// Every unified format value under every swizzle value maps to one Vulkan format or to a named refusal; nothing is guessed.
    #[test]
    fn every_format_and_every_swizzle_value_maps_or_is_refused_by_name() {
        let mut mapped = 0;
        for id in 0..128u16 {
            for x in 0..8u16 {
                for y in 0..8u16 {
                    for z in 0..8u16 {
                        for w in 0..8u16 {
                            let dst = x | y << 3 | z << 6 | w << 9;
                            match map(id, dst) {
                                Ok(m) => {
                                    mapped += 1;
                                    let f = format::gfx10(id).unwrap();
                                    assert_eq!(m.bytes, f.bytes(), "format {id}");
                                    assert_eq!(m.comps as usize, f.components(), "format {id}");
                                    assert!(!f.block && f.num != Num::Srgb, "format {id}");
                                    assert!([x, y, z, w].iter().all(|s| SELS.contains(s)), "format {id} swizzle {dst:#x}");
                                    assert_eq!(m.class, class_of(id).unwrap(), "format {id}");
                                    assert!(m.align.is_power_of_two() && m.bytes % m.align == 0, "format {id}");
                                }
                                Err(e) => assert!(matches!(e, refusal::FORMAT_UNSUPPORTED | refusal::SWIZZLE_UNSUPPORTED), "format {id}: {e}"),
                            }
                        }
                    }
                }
            }
        }
        assert!(mapped > 0);
    }

    /// Each unified format with a Vulkan format has the same bit layout (widths, component order from bit 0, byte size) and the
    /// number format of the same name; each one without is refused by name under the identity swizzle.
    #[test]
    fn the_vulkan_format_has_the_layout_and_number_format_of_the_unified_one() {
        for id in 0..128u16 {
            let r = map(id, IDENTITY);
            let Some(f) = format::gfx10(id) else {
                assert_eq!(r, Err(refusal::FORMAT_UNSUPPORTED), "format {id}");
                continue;
            };
            match r {
                Ok(m) => {
                    let name = format!("{:?}", m.format);
                    let num = match f.num {
                        Num::Unorm => "UNORM",
                        Num::Snorm => "SNORM",
                        Num::Uscaled => "USCALED",
                        Num::Sscaled => "SSCALED",
                        Num::Uint => "UINT",
                        Num::Sint => "SINT",
                        Num::Float if name.contains("UFLOAT") => "UFLOAT",
                        Num::Float => "SFLOAT",
                        Num::Srgb => unreachable!("sRGB maps nowhere"),
                    };
                    assert!(name.contains(num), "{id} {} -> {name}", f.name);
                    // The component widths, X first: the Vulkan name lists R, G, B, A with their widths.
                    let widths: Vec<u32> = f.bits.iter().filter(|&&b| b != 0).map(|&b| b as u32).collect();
                    let comps = name.split('_').next().unwrap();
                    let mut vk_widths = Vec::new();
                    let mut chars = comps.chars().peekable();
                    while let Some(c) = chars.next() {
                        if "RGBA".contains(c) {
                            let mut n = String::new();
                            while let Some(d) = chars.peek().copied().filter(char::is_ascii_digit) {
                                n.push(d);
                                chars.next();
                            }
                            vk_widths.push((c, n.parse::<u32>().unwrap()));
                        }
                    }
                    // R, G, B, A in name order: reorder by channel (A2B10G10R10 lists the top component first).
                    let mut by_channel = vk_widths.clone();
                    by_channel.sort_by_key(|(c, _)| "RGBA".find(*c).unwrap());
                    assert_eq!(by_channel.iter().map(|(_, w)| *w).collect::<Vec<_>>(), widths, "{id} {} -> {name}", f.name);
                    assert_eq!(m.bytes, widths.iter().sum::<u32>().div_ceil(8));
                }
                Err(e) => assert_eq!(e, refusal::FORMAT_UNSUPPORTED, "format {id} {}", f.name),
            }
        }
    }

    #[test]
    fn swizzles_vulkan_can_express_map_and_the_others_are_refused() {
        // 8_8_8_8_UNORM (56): the identity and B, G, R, A.
        assert_eq!(map(56, IDENTITY).unwrap().format, vk::Format::R8G8B8A8_UNORM);
        assert_eq!(map(56, BGRA).unwrap().format, vk::Format::B8G8R8A8_UNORM);
        assert_eq!(map(60, BGRA).unwrap().format, vk::Format::B8G8R8A8_UINT);
        // Other swizzles of it, and the BGRA swizzle of another format.
        assert_eq!(map(56, 5 | 4 << 3 | 6 << 6 | 7 << 9), Err(refusal::SWIZZLE_UNSUPPORTED));
        assert_eq!(map(56, 4 | 5 << 3 | 6 << 6 | 1 << 9), Err(refusal::SWIZZLE_UNSUPPORTED));
        assert_eq!(map(64, BGRA), Err(refusal::SWIZZLE_UNSUPPORTED));
        // A component the format lacks: itself or its default, not another.
        let rg = |z: u16, w: u16| 4 | 5 << 3 | z << 6 | w << 9;
        assert!(map(62, rg(6, 7)).is_ok());
        assert!(map(62, rg(0, 1)).is_ok());
        assert!(map(62, rg(0, 7)).is_ok());
        assert_eq!(map(62, rg(1, 1)), Err(refusal::SWIZZLE_UNSUPPORTED));
        assert_eq!(map(62, rg(0, 0)), Err(refusal::SWIZZLE_UNSUPPORTED));
        assert_eq!(map(62, rg(4, 7)), Err(refusal::SWIZZLE_UNSUPPORTED));
        // The reserved selects 2 and 3.
        assert_eq!(map(62, rg(2, 7)), Err(refusal::SWIZZLE_UNSUPPORTED));
        assert_eq!(map(62, rg(6, 3)), Err(refusal::SWIZZLE_UNSUPPORTED));
        // A one-component format with the identity (the rest default) and with X in every channel.
        assert!(map(22, IDENTITY).is_ok());
        assert_eq!(map(22, 4 | 4 << 3 | 4 << 6 | 4 << 9), Err(refusal::SWIZZLE_UNSUPPORTED));
    }

    #[test]
    fn the_number_class_of_the_unit_is_the_formats() {
        assert_eq!(map(22, IDENTITY).unwrap().class, NumClass::Float);
        assert_eq!(map(1, IDENTITY).unwrap().class, NumClass::Float);
        assert_eq!(map(3, IDENTITY).unwrap().class, NumClass::Float);
        assert_eq!(map(20, IDENTITY).unwrap().class, NumClass::Uint);
        assert_eq!(map(63, IDENTITY).unwrap().class, NumClass::Sint);
        assert_eq!(map(55, IDENTITY).unwrap().class, NumClass::Sint);
        assert_eq!(map(36, IDENTITY).unwrap().class, NumClass::Float);
        // Not mapped: sRGB, block, the 10_10_10_2 and 11_11_10 orders Vulkan has no format for, 3-component 8-bit data.
        for id in [128, 129, 130, 131, 132, 133, 169, 181, 44, 37, 30, 78, 0, 127] {
            assert_eq!(map(id, IDENTITY), Err(refusal::FORMAT_UNSUPPORTED), "format {id}");
        }
    }

    #[test]
    fn a_texel_binding_is_checked_against_each_limit_by_name() {
        let l = Limits { max_texel_elements: 1000, uniform_align: 16, uniform_single: false, storage_align: 16, storage_single: true, ..Limits::GUARANTEED };
        let m = map(64, IDENTITY).unwrap();
        assert_eq!(m.bytes, 8);
        assert_eq!(texel_binding(&l, false, &m, 8, 64, 800, &[0, 8, 16], None), Ok(()));
        assert_eq!(texel_binding(&l, false, &m, 16, 64, 800, &[0], None), Err(refusal::TEXEL_STRIDE_NOT_ELEMENT));
        // Stride 0: the constant-offset element, whatever the index; a stride that is neither 0 nor the element's is refused.
        assert_eq!(texel_binding(&l, false, &m, 0, 64, 800, &[0], None), Ok(()));
        assert_eq!(texel_binding(&l, false, &m, 12, 64, 800, &[0], None), Err(refusal::TEXEL_STRIDE_NOT_ELEMENT));
        assert_eq!(texel_binding(&l, false, &m, 8, 64, 800, &[4], None), Err(refusal::TEXEL_OFFSET_NOT_ELEMENT));
        // 8-byte aligned is not enough for a uniform view with 16-byte alignment; a storage view with the single-texel property needs 8.
        assert_eq!(texel_binding(&l, false, &m, 8, 72, 800, &[0], None), Err(refusal::TEXEL_OFFSET_ALIGNMENT));
        assert_eq!(texel_binding(&l, true, &m, 8, 72, 800, &[0], None), Ok(()));
        assert_eq!(texel_binding(&l, true, &m, 8, 68, 800, &[0], None), Err(refusal::TEXEL_OFFSET_ALIGNMENT));
        // The element count: 1000 fits, 1001 does not.
        assert_eq!(texel_binding(&l, false, &m, 8, 0, 8000, &[0], None), Ok(()));
        assert_eq!(texel_binding(&l, false, &m, 8, 0, 8008, &[0], None), Err(refusal::TEXEL_RANGE_OVER_LIMIT));
        // A store of fewer components than the format has.
        let m4 = map(77, IDENTITY).unwrap();
        assert_eq!(texel_binding(&l, true, &m4, 16, 0, 160, &[0], Some(2)), Err(refusal::TEXEL_STORE_PARTIAL));
        assert_eq!(texel_binding(&l, true, &m4, 16, 0, 160, &[0], Some(4)), Ok(()));
        assert_eq!(texel_binding(&l, true, &m, 8, 0, 160, &[0], Some(4)), Ok(()));
    }

    #[test]
    fn an_unpacked_load_needs_the_identity_swizzle_for_the_components_it_takes() {
        use rdna::translate::fmtplan::{Unpack, UnpackFetch};
        let mut v = crate::gpu::desc::Vsharp::decode(&[0, 0, 0, 0]);
        let rgba = UnpackFetch { pc: 0, res: 0, unpack: Unpack::Unorm8x4, comps: 4 };
        let rg = UnpackFetch { pc: 4, res: 0, unpack: Unpack::Unorm16 { dwords: 1 }, comps: 2 };
        v.dst_sel = IDENTITY;
        assert_eq!(unpacked_ok(&v, &[&rgba, &rg]), Ok(()));
        // B, G, R, A: not expressible without a swizzle in the shader.
        v.dst_sel = BGRA;
        assert_eq!(unpacked_ok(&v, &[&rgba]), Err(refusal::SWIZZLE_UNSUPPORTED));
        // A swap of the components the two-component load does not take does not matter; of ones it takes, it does.
        v.dst_sel = sel(0) | sel(1) << 3 | sel(3) << 6 | sel(2) << 9;
        assert_eq!(unpacked_ok(&v, &[&rg]), Ok(()));
        v.dst_sel = sel(1) | sel(0) << 3 | sel(2) << 6 | sel(3) << 9;
        assert_eq!(unpacked_ok(&v, &[&rg]), Err(refusal::SWIZZLE_UNSUPPORTED));
        // The values 2 and 3 name nothing.
        v.dst_sel = 2 | sel(1) << 3 | sel(2) << 6 | sel(3) << 9;
        assert_eq!(unpacked_ok(&v, &[&rg]), Err(refusal::SWIZZLE_UNSUPPORTED));
        // AMD's swizzled layout.
        v.dst_sel = IDENTITY;
        v.add_tid = true;
        assert_eq!(unpacked_ok(&v, &[&rg]), Err(refusal::SWIZZLED_ADDRESSING));
    }

    #[test]
    fn a_vertex_attribute_is_checked_against_each_limit_by_name() {
        let l = Limits { max_attr_offset: 100, max_binding_stride: 64, ..Limits::GUARANTEED };
        let m = map(74, IDENTITY).unwrap();
        assert_eq!((m.bytes, m.align), (12, 4));
        assert_eq!(attribute(&l, &m, NumClass::Float, 12, 0, 16), Ok(()));
        assert_eq!(attribute(&l, &m, NumClass::Uint, 12, 0, 16), Err(refusal::VERTEX_ATTR_CLASS_MISMATCH));
        assert_eq!(attribute(&l, &m, NumClass::Sint, 12, 0, 16), Err(refusal::VERTEX_ATTR_CLASS_MISMATCH));
        assert_eq!(attribute(&l, &m, NumClass::Float, 12, 101, 16), Err(refusal::VERTEX_OFFSET_OVER_LIMIT));
        assert_eq!(attribute(&l, &m, NumClass::Float, 65, 0, 16), Err(refusal::VERTEX_STRIDE_OVER_LIMIT));
        assert_eq!(attribute(&l, &m, NumClass::Float, 12, 0, 18), Err(refusal::VERTEX_FETCH_MISALIGNED));
        // A packed format is aligned as a whole; a 16-bit one as its component.
        let p = map(54, IDENTITY).unwrap();
        assert_eq!(p.align, 4);
        assert_eq!(attribute(&l, &p, NumClass::Uint, 4, 0, 2), Err(refusal::VERTEX_FETCH_MISALIGNED));
        let h = map(71, IDENTITY).unwrap();
        assert_eq!(h.align, 2);
        assert_eq!(attribute(&l, &h, NumClass::Float, 8, 0, 6), Ok(()));
    }

    #[test]
    fn a_view_is_aligned_to_the_larger_of_what_the_device_says() {
        let l = Limits { uniform_align: 64, uniform_single: true, storage_align: 32, storage_single: false, ..Limits::GUARANTEED };
        assert_eq!(view_alignment(&l, false, 8), 8);
        assert_eq!(view_alignment(&l, false, 128), 64);
        assert_eq!(view_alignment(&l, true, 8), 32);
        assert_eq!(view_alignment(&Limits::GUARANTEED, false, 4), 16);
    }

    /// A swizzle of components the program does not take is not seen: R32_UINT read as `x` under (R, 0, 0, 0) is the plain format; read
    /// as `xyzw` it needs the W the swizzle zeroes.
    #[test]
    fn a_swizzle_of_components_the_program_does_not_take_is_not_seen() {
        let dst = sel(0);
        assert!(map_used(20, dst, 1).is_ok());
        assert_eq!(map_used(20, dst, 4), Err(refusal::SWIZZLE_UNSUPPORTED));
        assert_eq!(map_used(20, dst, 1).unwrap().format, map(20, IDENTITY).unwrap().format);
        // The component that is taken still has to select itself.
        assert_eq!(map_used(20, sel(1), 1), Err(refusal::SWIZZLE_UNSUPPORTED));
    }
}
