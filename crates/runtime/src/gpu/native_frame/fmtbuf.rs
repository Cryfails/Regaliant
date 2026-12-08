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
//! * a swizzle (a buffer view and a vertex attribute have none in Vulkan) is applied by the translated load from a word the draw or
//!   dispatch writes in the resource's bind block, read at run time (`Mapped::swizzle`; `rdna::translate::FMT_SWIZZLE_SHIFT`): the
//!   card's unit converts the format, the load only selects among the components the unit gave (RDNA 2 ISA, Table 37, DST_SEL: 0
//!   the constant 0, 1 the constant 1, 4 to 7 the components R, G, B, A). Three swizzles need no word: the identity, a component
//!   the format lacks selected as its default (0, 0, 0, 1: Vulkan's defaults for the missing components of a texel or an
//!   attribute, the same ones a buffer format load gives), and for a four 8-bit component format the swizzle B, G, R, A, which is
//!   the `B8G8R8A8` format. A value of 2 or 3 selects nothing the ISA table defines and a store applies no swizzle the ISA
//!   defines: those stay `buffer_swizzle_unsupported`. An instruction that names its own format (MTBUF) has the identity DST_SEL
//!   (RDNA 2 ISA, Table 31: "TBUFFER_LOAD_FORMAT_*  instruction  identity"), whatever the V# says;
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
    /// A vertex fetch whose id plus the user word starts before the V#'s range or the buffer holding it.
    pub const VERTEX_BASE_NEGATIVE: &str = "vertex_base_negative";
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
    /// The DST_SEL the unit's value still needs, as a word the load applies at run time: the V#'s DST_SEL xor the identity
    /// (`IDENTITY`), 0 when the unit's own components already are what the V# selects (a plain format, or the BGRA twin).
    pub swizzle: u16,
    /// The unit's format is the BGRA twin of the V#'s (the swizzle B, G, R, A is the format, not a word).
    pub twin: bool,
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
        // The sRGB formats of 8-bit components (the unified ids 128 to 130): the unit converts as it does for an image, Vulkan "Format
        // features": a buffer of these formats is a uniform texel buffer where `UNIFORM_TEXEL_BUFFER` is a feature of the format (the
        // caller asks the device; a vertex buffer or a storage texel buffer of them is the named refusal where the device gives no feature).
        128 => V::R8_SRGB,
        129 => V::R8G8_SRGB,
        130 => V::R8G8B8A8_SRGB,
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
        V::R8G8B8A8_SRGB => V::B8G8R8A8_SRGB,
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
/// `Mapped::swizzle` is the word the load applies when the unit's components are not the ones the V# selects.
pub fn map_used(format: u16, dst_sel: u16, used: u8) -> Result<Mapped, &'static str> {
    let f = format::gfx10(format).filter(|f| !f.block && f.components() > 0).ok_or(refusal::FORMAT_UNSUPPORTED)?;
    let mut vkf = vulkan(format).ok_or(refusal::FORMAT_UNSUPPORTED)?;
    let comps = f.components() as u8;
    // (A value of 2 or 3 selects nothing the ISA table defines: refused for a component the program takes; the select of a component it
    // does not take is never seen, as `identity_like` has it.)
    if (0..u32::from(used.min(4))).any(|i| matches!((dst_sel >> (3 * i)) & 7, 2 | 3)) {
        return Err(refusal::SWIZZLE_UNSUPPORTED);
    }
    let mut swizzle = 0;
    let mut twin = false;
    if !identity_like(dst_sel, comps, used) {
        match (dst_sel & 0xFFF == BGRA, bgra(vkf)) {
            (true, Some(b)) => {
                vkf = b;
                twin = true;
            }
            // The unit has no form for it: the load selects the components itself.
            _ => swizzle = (dst_sel ^ IDENTITY) & 0xFFF,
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
    Ok(Mapped { format: vkf, class, bytes, comps, align, swizzle, twin })
}

impl Mapped {
    /// For a load: a component that selects the constant 1 is 1 even where the access is out of range ("Reads that go out-of-range
    /// return zero (except for components with V#.dst_sel = SEL_1 that return 1)": RDNA 2 ISA, Table 35, note 1), which only the load's
    /// swizzle word applies; so a DST_SEL with a SEL_1 among the `used` components is a word when the unit's own components would
    /// make it none (a format's default component). A store applies no swizzle: it keeps `swizzle` as `map_used` gave it.
    pub fn for_load(mut self, dst_sel: u16, used: u8) -> Mapped {
        let selects_one = (0..u32::from(used)).any(|i| (dst_sel >> (3 * i)) & 7 == 1);
        if self.swizzle == 0 && selects_one && dst_sel & 0xFFF != IDENTITY && !self.twin {
            self.swizzle = (dst_sel ^ IDENTITY) & 0xFFF;
        }
        self
    }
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
    /// `legacyVertexAttributes` is enabled (VK_EXT_legacy_vertex_attributes): an attribute's address need not be a multiple of the
    /// format's component size (or a packed format's size), VUIDs `vkCmdDraw-format-10389` and `-10390`.
    pub legacy_vertex: bool,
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
        legacy_vertex: false,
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
        legacy_vertex: crate::gpu::vk::ctx().direct.as_ref().is_some_and(|d| d.capabilities.legacy_vertex_attributes),
    }
}

/// The offset a buffer view of `bytes`-byte elements must be a multiple of (Vulkan, `VkBufferViewCreateInfo` offset: the
/// alignment bytes, or with the single-texel property the lesser of them and the element size).
pub fn view_alignment(l: &Limits, storage: bool, element: u32) -> u64 {
    let (a, single) = if storage { (l.storage_align, l.storage_single) } else { (l.uniform_align, l.uniform_single) };
    let a = a.max(1);
    if single { a.min(u64::from(element).max(1)) } else { a }
}

/// How far back from a V#'s range a texel buffer view must start so that its offset is a multiple of the device's alignment (Vulkan,
/// `VkBufferViewCreateInfo` offset, `minTexelBufferOffsetAlignment`): the smallest whole number of elements `k * bytes` with
/// `offset - k * bytes` a multiple of the alignment, within the device buffer (`k * bytes <= offset`); the shader adds `k` to its
/// texel index (`FMT_LEAD_SHIFT` of the bind word), so the element it reads is the one at the V#'s own address. 0 for an offset already
/// aligned. `None`: no whole number of elements reaches an aligned offset inside the buffer.
pub fn view_lead(l: &Limits, storage: bool, element: u32, offset: u64) -> Option<u64> {
    let a = view_alignment(l, storage, element);
    if offset % a == 0 {
        return Some(0);
    }
    let bytes = u64::from(element).max(1);
    // (`a` is a power of two, so the residues of `k * bytes` repeat within `a` steps.)
    (1..=a).find(|k| k * bytes <= offset && (offset - k * bytes) % a == 0)
}

/// The checks of one texel buffer binding: a V# range (`range` bytes at `offset` in its buffer) used by accesses at `offsets`
/// (their constant byte offsets) with the V#'s `stride`, in a format of `m`. Checked in this order, each its own name. Returns the
/// elements the view starts before the V#'s range (`view_lead`).
pub fn texel_binding(l: &Limits, storage: bool, m: &Mapped, stride: u32, offset: u64, range: u64, offsets: &[u32], stored_comps: Option<u8>) -> Result<u64, &'static str> {
    // A stride of 0 adds no index term to the address (RDNA 2 ISA, Table 37, swizzle enable: "else linear (stride * index +
    // offset)") and counts NUM_RECORDS in bytes ("In units of stride if (stride >= 1), else in bytes"): the access is of the element at
    // the constant offset, whatever the index. A stride that is a whole number of elements is an index scale (the record `stride`
    // bytes apart is the element `stride / bytes` elements on: the records' own bytes, so each starts on an element boundary of
    // the view); any other stride puts records between the view's elements and is not a texel buffer.
    if stride != 0 && stride % m.bytes != 0 {
        return Err(refusal::TEXEL_STRIDE_NOT_ELEMENT);
    }
    // (A constant offset reaches an element: a whole number of elements from the record's start.)
    if offsets.iter().any(|o| o % m.bytes != 0) {
        return Err(refusal::TEXEL_OFFSET_NOT_ELEMENT);
    }
    let lead = view_lead(l, storage, m.bytes, offset).ok_or(refusal::TEXEL_OFFSET_ALIGNMENT)?;
    if (range + lead * u64::from(m.bytes)) / u64::from(m.bytes) > u64::from(l.max_texel_elements) {
        return Err(refusal::TEXEL_RANGE_OVER_LIMIT);
    }
    // The ISA gives a store with fewer data components than the format has no meaning for the rest: not guessed.
    if stored_comps.is_some_and(|c| c < m.comps) {
        return Err(refusal::TEXEL_STORE_PARTIAL);
    }
    Ok(lead)
}

/// The checks of a V# whose MTBUF loads take raw dwords and a standard unpack (`fmtplan::Form::Unpacked`): its layout is the linear one.
/// Its DST_SEL is not read: an MTBUF load's DST_SEL is the identity (RDNA 2 ISA, Table 31, "TBUFFER_LOAD_FORMAT_*  instruction
/// identity"), and a component its format lacks keeps the default a buffer format load gives. Cost: a few comparisons per draw and resource.
pub fn unpacked_ok(v: &crate::gpu::desc::Vsharp, _mine: &[&rdna::translate::fmtplan::UnpackFetch]) -> Result<(), &'static str> {
    if swizzled(v) {
        return Err(refusal::SWIZZLED_ADDRESSING);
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
    // An MTBUF access has the identity DST_SEL (Table 31) and an access that takes the V#'s has the V#'s. One view serves both only when
    // they read the one Vulkan format: the view is then the plain format and the V#'s swizzle is a word the loads without a format of
    // their own apply (`mem::texel_access`: an access with its own format applies none), never the BGRA twin, which would swap the
    // channels of the MTBUF access too. Any other mix of formats and a non-identity DST_SEL has no one view.
    let all_own = mine.iter().all(|t| t.own_format.is_some());
    let mixed = own.is_some() && !all_own;
    let m = if mixed && (v.dst_sel & 0xFFF) != IDENTITY {
        if mine.iter().filter_map(|t| t.own_format).any(|f| vulkan(f) != vulkan(u16::from(v.format))) {
            return Err(refusal::SWIZZLE_UNSUPPORTED);
        }
        let by_v = map_used(u16::from(v.format), v.dst_sel, used)?;
        let plain = map_used(u16::from(v.format), IDENTITY, used)?;
        let word = if by_v.twin { (v.dst_sel ^ IDENTITY) & 0xFFF } else { by_v.swizzle };
        Mapped { swizzle: word, ..plain }
    } else {
        map_used(own.unwrap_or(u16::from(v.format)), if all_own { IDENTITY } else { v.dst_sel }, used)?
    };
    let m = if all_own || mine.iter().any(|t| t.store) { m } else { m.for_load(v.dst_sel, used) };
    // A store applies the swizzle of no instruction the ISA defines (DST_SEL is the resource's for the store-format instructions, with
    // no text on what it does to the data written).
    if m.swizzle != 0 && mine.iter().any(|t| t.store) {
        return Err(refusal::SWIZZLE_UNSUPPORTED);
    }
    // (`NumClass::Any`: the code says no one class, the V#'s own format's is the view's.)
    if class != NumClass::Any && m.class != class {
        return Err(refusal::TEXEL_CLASS_MISMATCH);
    }
    let want = if storage { vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER } else { vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER };
    if !supports(m.format, want) {
        return Err(refusal::FORMAT_UNSUPPORTED);
    }
    let bytes = u64::from(m.bytes);
    // A V# that does not check the byte offset (`Vsharp::unchecked`; RDNA2 ISA 8.1, Table 35) is bound as far as the arena run behind its
    // base (`len`), which may be more than the device's most texel elements: the view holds the most it may (less the elements a view's
    // offset alignment may start early, `view_lead`) and a lane past it names itself (`rdna::translate::FMT_UNCHECKED`). Any other V# whose
    // range is over the limit is the named refusal `texel_binding` gives.
    let len = if v.unchecked() { len.min(u64::from(l.max_texel_elements).saturating_sub(view_alignment(l, storage, m.bytes)) * bytes) } else { len };
    let range = len / bytes * bytes;
    // A range that holds no whole element has no view to make: every access of it is out of range (RDNA 2 ISA, Tables 33 and 35: a load
    // reads 0, 1 where DST_SEL is SEL_1; a store is dropped), which is what the table's null slot gives (Vulkan robustness2
    // `nullDescriptor`: reads return zero, writes are discarded; the shader's count word is 0). The caller binds that slot (`range` 0).
    if range == 0 {
        let info = TexelInfo { stride: m.bytes, index_scale: if stride == 0 { 0 } else { stride / m.bytes }, count: 0, bound: 0, swizzle: m.swizzle, lead: 0, back: 0 };
        return Ok((m.format, 0, m.class, info));
    }
    let offsets: Vec<u32> = mine.iter().map(|t| t.offset).collect();
    let stored = mine.iter().filter(|t| t.store).map(|t| t.comps).min();
    let lead = texel_binding(l, storage, &m, stride, offset, len, &offsets, stored)?;
    // The view starts `lead` elements before the V#'s range when the V#'s offset is not one a view may have (`view_lead`).
    let back = lead * bytes;
    // What the shader's bind block says of the resource: the element's size, the count of valid elements (the V#'s records, each
    // `index_scale` elements long; NUM_RECORDS in bytes for stride 0, RDNA 2 ISA Table 33), the index scale (0 for a V# of stride 0:
    // no index term in the address) and the elements before the range.
    // (An unchecked V# whose select checks the index (1) counts the records its NumRecords says: an index past them is out of range on the
    // console, reads 0 and is no hole, `Vsharp::index_limit`; the elements the view holds are `bound`, which the V#'s offset may reach past
    // those records, as the console does.)
    let records_in = |n: u64| if v.unchecked() { n.min(u64::from(v.index_limit())) } else { n };
    let (index_scale, count) = if stride == 0 { (0, len / bytes) } else { (stride / m.bytes, records_in(len / u64::from(stride)) * u64::from(stride / m.bytes)) };
    let bound = if v.unchecked() { (range / bytes).min(u64::from(u32::MAX)) as u32 } else { 0 };
    let info = TexelInfo { stride: m.bytes, index_scale, count: count.min(u64::from(u32::MAX)) as u32, bound, swizzle: m.swizzle, lead: lead as u32, back };
    Ok((m.format, range + back, m.class, info))
}

/// The stride and index scale words of a texel buffer resource's info block (`texel_access` reads them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TexelInfo {
    /// The element's size in bytes.
    pub stride: u32,
    /// Elements from one index to the next (the V#'s stride over the element, 0 for a V# of stride 0).
    pub index_scale: u32,
    /// The elements the V#'s range holds that an access can reach (`texel_view`).
    pub count: u32,
    /// The swizzle word the loads of the resource apply (`Mapped::swizzle`), written in the bind block (`bind_word`).
    pub swizzle: u16,
    /// The elements the view holds from the V#'s base when the V# does not check the byte offset (`Vsharp::unchecked`: the arena run, cut to
    /// the device's most), else 0: the shader's range test for such a V# (the info block's dword 0). `count` is then only the V#'s own index check.
    pub bound: u32,
    /// The elements the view starts before the V#'s range (`view_lead`), added to the texel index by the shader (bind word,
    /// `rdna::translate::FMT_LEAD_SHIFT`), and the same in bytes: the view's offset is the range's minus these.
    pub lead: u32,
    pub back: u64,
}

/// Dword 1 of a formatted buffer resource's bind block: the number class of a view the code gave no class (bits 0 to 3, the class
/// code `texel_access` switches on), the swizzle word the load applies (`rdna::translate::FMT_SWIZZLE_SHIFT`, 12 bits) and the
/// elements the view starts before the range (`FMT_LEAD_SHIFT` and up). 0 is class float, no swizzle, no lead.
pub fn bind_word(class_word: Option<u32>, swizzle: u16, lead: u32, unchecked: bool) -> u32 {
    class_word.unwrap_or(0) | u32::from(swizzle) << rdna::translate::FMT_SWIZZLE_SHIFT | (lead & rdna::translate::FMT_LEAD_MASK) << rdna::translate::FMT_LEAD_SHIFT
        | if unchecked { rdna::translate::FMT_UNCHECKED } else { 0 }
}

/// The bytes of the element a vertex attribute of V# `v` reads (the info block's dword 3 for a V# that does not check the byte offset):
/// the most of the V#'s own format's mapping over the loads that take it (`attribute_swizzle`'s `used` components); an MTBUF load's element
/// is its own format's and is known to the translation.
pub fn attribute_bytes(v: &crate::gpu::desc::Vsharp, mine: &[&rdna::translate::fmtplan::AttrFetch], used: u8) -> Result<u32, &'static str> {
    if mine.iter().all(|a| a.own_format.is_some()) {
        return Ok(0);
    }
    Ok(map_used(u16::from(v.format), v.dst_sel, used)?.bytes)
}

/// The UNORM format of the same layout as an sRGB one (the vertex unit's format for an sRGB V#): Vulkan gives a vertex buffer no sRGB
/// format feature on this device, so the unit converts the stored value as UNORM and the load decodes it (`FMT_SRGB_BIT`).
pub fn srgb_unorm(f: vk::Format) -> Option<vk::Format> {
    use vk::Format as V;
    Some(match f {
        V::R8_SRGB => V::R8_UNORM,
        V::R8G8_SRGB => V::R8G8_UNORM,
        V::R8G8B8A8_SRGB => V::R8G8B8A8_UNORM,
        V::B8G8R8A8_SRGB => V::B8G8R8A8_UNORM,
        _ => return None,
    })
}

/// The bit of a bind word (`FMT_SRGB_BIT`) that says the resource's vertex attribute loads decode sRGB: its V# format is an sRGB one
/// and an access takes the V#'s own format (an access with a format of its own is refused by name when it is sRGB, `vtxin`).
pub fn srgb_word(v: &crate::gpu::desc::Vsharp, mine: &[&rdna::translate::fmtplan::AttrFetch]) -> u32 {
    let srgb = format::gfx10(u16::from(v.format)).is_some_and(|f| f.num == Num::Srgb);
    u32::from(srgb && mine.iter().any(|a| a.own_format.is_none())) << rdna::translate::FMT_SRGB_BIT
}

/// The swizzle word of a vertex stage's V# whose accesses are the attributes `mine` (`fmtplan::AttrFetch`), the number of
/// components the accesses that take the V#'s DST_SEL take at most (an MTBUF access has the identity), and the class word the
/// resource's bind block needs when an access is of `NumClass::Any` (the V#'s own format's class, which input the load reads).
/// `v` is the V#.
pub fn attribute_swizzle(v: &crate::gpu::desc::Vsharp, mine: &[&rdna::translate::fmtplan::AttrFetch]) -> Result<(u16, u8, Option<u32>), &'static str> {
    let used = mine.iter().filter(|a| a.own_format.is_none()).map(|a| a.comps).max();
    let Some(used) = used else { return Ok((0, 4, None)) };
    let m = map_used(u16::from(v.format), v.dst_sel, used)?;
    let any = mine.iter().any(|a| a.class == NumClass::Any);
    Ok((m.swizzle, used, any.then(|| m.class.code())))
}

/// The checks of one vertex attribute: its class against the V#'s format, its constant offset against the device's limit, the
/// binding's stride, and the address alignment Vulkan wants of the attribute (`address`: the guest range's device offset in its
/// buffer plus the attribute offset).
pub fn attribute(l: &Limits, m: &Mapped, class: NumClass, stride: u32, attr_offset: u32, address: u64) -> Result<(), &'static str> {
    // (`NumClass::Any`: the code says none; the shader has an input of each class and reads the V#'s own.)
    if class != NumClass::Any && m.class != class {
        return Err(refusal::VERTEX_ATTR_CLASS_MISMATCH);
    }
    if attr_offset > l.max_attr_offset {
        return Err(refusal::VERTEX_OFFSET_OVER_LIMIT);
    }
    if stride > l.max_binding_stride {
        return Err(refusal::VERTEX_STRIDE_OVER_LIMIT);
    }
    // (With `legacyVertexAttributes` the address of a format of components of 32 bits or less need not be a multiple of the component
    // size: every format here has components of at most 32 bits. Vulkan, VUIDs `vkCmdDraw-format-10389` and `-10390`.)
    if !l.legacy_vertex && address % u64::from(m.align.max(1)) != 0 {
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
                        Num::Srgb => "SRGB",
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
    fn swizzles_vulkan_can_express_map_and_the_rest_are_a_word_the_load_applies() {
        // 8_8_8_8_UNORM (56): the identity and B, G, R, A are formats; no word.
        assert_eq!(map(56, IDENTITY).unwrap().format, vk::Format::R8G8B8A8_UNORM);
        let b = map(56, BGRA).unwrap();
        assert_eq!((b.format, b.swizzle), (vk::Format::B8G8R8A8_UNORM, 0));
        assert_eq!(map(60, BGRA).unwrap().format, vk::Format::B8G8R8A8_UINT);
        // Other swizzles of it, and the BGRA swizzle of another format: the unit's own format, the load selects (the word is DST_SEL xor
        // the identity, so that the identity is 0).
        let m = map(56, 5 | 4 << 3 | 6 << 6 | 7 << 9).unwrap();
        assert_eq!((m.format, m.swizzle), (vk::Format::R8G8B8A8_UNORM, (5 | 4 << 3 | 6 << 6 | 7 << 9) ^ IDENTITY));
        assert_eq!(map(56, 4 | 5 << 3 | 6 << 6 | 1 << 9).unwrap().swizzle, (4 | 5 << 3 | 6 << 6 | 1 << 9) ^ IDENTITY);
        let m = map(64, BGRA).unwrap();
        assert_eq!((m.format, m.swizzle), (vk::Format::R32G32_SFLOAT, BGRA ^ IDENTITY));
        // A component the format lacks: itself or its default is no word; another is one.
        let rg = |z: u16, w: u16| 4 | 5 << 3 | z << 6 | w << 9;
        for (z, w, word) in [(6, 7, false), (0, 1, false), (0, 7, false), (1, 1, true), (0, 0, true), (4, 7, true)] {
            assert_eq!(map(62, rg(z, w)).unwrap().swizzle != 0, word, "{z} {w}");
        }
        // The reserved selects 2 and 3 select nothing the ISA defines.
        assert_eq!(map(62, rg(2, 7)), Err(refusal::SWIZZLE_UNSUPPORTED));
        assert_eq!(map(62, rg(6, 3)), Err(refusal::SWIZZLE_UNSUPPORTED));
        // A one-component format with the identity (the rest default) and with X in every channel.
        assert_eq!(map(22, IDENTITY).unwrap().swizzle, 0);
        assert_ne!(map(22, 4 | 4 << 3 | 4 << 6 | 4 << 9).unwrap().swizzle, 0);
        // A load that selects the constant 1 where the format's default is 1 still says it (an access out of range reads 1 there: Table 35).
        let plain = map(74, 4 | 5 << 3 | 6 << 6 | 1 << 9).unwrap();
        assert_eq!(plain.swizzle, 0);
        assert_ne!(plain.for_load(4 | 5 << 3 | 6 << 6 | 1 << 9, 4).swizzle, 0);
        assert_eq!(plain.for_load(4 | 5 << 3 | 6 << 6 | 1 << 9, 3).swizzle, 0);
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
        // The 8-bit sRGB formats map to Vulkan's, with the class of a float.
        assert_eq!(map(130, IDENTITY).unwrap().format, vk::Format::R8G8B8A8_SRGB);
        assert_eq!(map(128, IDENTITY).unwrap().format, vk::Format::R8_SRGB);
        assert_eq!(map(129, IDENTITY).unwrap().class, NumClass::Float);
        // The vertex unit's format for an sRGB V# is its UNORM sibling (the load decodes); no other format has one.
        assert_eq!(srgb_unorm(map(130, IDENTITY).unwrap().format), Some(vk::Format::R8G8B8A8_UNORM));
        assert_eq!(srgb_unorm(map(56, IDENTITY).unwrap().format), None);
        // Not mapped: block, the 10_10_10_2 and 11_11_10 orders Vulkan has no format for, 3-component 8-bit data.
        for id in [131, 132, 133, 169, 181, 44, 37, 30, 78, 0, 127] {
            assert_eq!(map(id, IDENTITY), Err(refusal::FORMAT_UNSUPPORTED), "format {id}");
        }
    }

    #[test]
    fn a_texel_binding_is_checked_against_each_limit_by_name() {
        let l = Limits { max_texel_elements: 1000, uniform_align: 16, uniform_single: false, storage_align: 16, storage_single: true, ..Limits::GUARANTEED };
        let m = map(64, IDENTITY).unwrap();
        assert_eq!(m.bytes, 8);
        assert_eq!(texel_binding(&l, false, &m, 8, 64, 800, &[0, 8, 16], None), Ok(0));
        assert_eq!(texel_binding(&l, false, &m, 12, 64, 800, &[0], None), Err(refusal::TEXEL_STRIDE_NOT_ELEMENT));
        // A stride of whole elements is an index scale (interleaved records).
        assert_eq!(texel_binding(&l, false, &m, 16, 64, 800, &[0, 8], None), Ok(0));
        assert_eq!(texel_binding(&l, false, &m, 16, 64, 800, &[12], None), Err(refusal::TEXEL_OFFSET_NOT_ELEMENT));
        // Stride 0: the constant-offset element, whatever the index; a stride that is neither 0 nor the element's is refused.
        assert_eq!(texel_binding(&l, false, &m, 0, 64, 800, &[0], None), Ok(0));
        assert_eq!(texel_binding(&l, false, &m, 12, 64, 800, &[0], None), Err(refusal::TEXEL_STRIDE_NOT_ELEMENT));
        assert_eq!(texel_binding(&l, false, &m, 8, 64, 800, &[4], None), Err(refusal::TEXEL_OFFSET_NOT_ELEMENT));
        // 8-byte aligned is not enough for a uniform view with 16-byte alignment; a storage view with the single-texel property needs 8.
        // An offset that is not aligned starts the view that many elements before the range (the shader adds them).
        assert_eq!(texel_binding(&l, false, &m, 8, 72, 800, &[0], None), Ok(1));
        assert_eq!(texel_binding(&l, false, &m, 8, 8, 800, &[0], None), Ok(1));
        // (Not before the buffer's start: an offset of 4, with 8-byte elements, has no element start that is aligned.)
        assert_eq!(texel_binding(&l, false, &m, 8, 4, 800, &[0], None), Err(refusal::TEXEL_OFFSET_ALIGNMENT));
        assert_eq!(texel_binding(&l, true, &m, 8, 72, 800, &[0], None), Ok(0));
        assert_eq!(texel_binding(&l, true, &m, 8, 68, 800, &[0], None), Err(refusal::TEXEL_OFFSET_ALIGNMENT));
        assert_eq!(view_lead(&l, false, 12, 20), None);
        assert_eq!(view_lead(&l, false, 12, 100), Some(3));
        // The element count: 1000 fits, 1001 does not.
        assert_eq!(texel_binding(&l, false, &m, 8, 0, 8000, &[0], None), Ok(0));
        assert_eq!(texel_binding(&l, false, &m, 8, 0, 8008, &[0], None), Err(refusal::TEXEL_RANGE_OVER_LIMIT));
        // A store of fewer components than the format has.
        let m4 = map(77, IDENTITY).unwrap();
        assert_eq!(texel_binding(&l, true, &m4, 16, 0, 160, &[0], Some(2)), Err(refusal::TEXEL_STORE_PARTIAL));
        assert_eq!(texel_binding(&l, true, &m4, 16, 0, 160, &[0], Some(4)), Ok(0));
        assert_eq!(texel_binding(&l, true, &m, 8, 0, 160, &[0], Some(4)), Ok(0));
    }

    #[test]
    fn a_select_of_a_component_the_program_does_not_take_is_never_seen() {
        let rg = |z: u16, w: u16| 4 | 5 << 3 | z << 6 | w << 9;
        // The reserved selects 2 and 3 are refused where a component the program takes has one, not where only an unused one does.
        assert_eq!(map_used(62, rg(2, 7), 2).map(|m| m.swizzle), Ok(0));
        assert_eq!(map_used(62, rg(6, 3), 3).map(|m| m.swizzle), Ok(0));
        assert_eq!(map_used(62, rg(2, 7), 3), Err(refusal::SWIZZLE_UNSUPPORTED));
        assert_eq!(map_used(62, rg(6, 3), 4), Err(refusal::SWIZZLE_UNSUPPORTED));
        assert_eq!(map_used(22, 4 | 2 << 3, 1).map(|m| m.swizzle), Ok(0));
        assert_eq!(map_used(22, 2 | 4 << 3, 1), Err(refusal::SWIZZLE_UNSUPPORTED));
    }

    #[test]
    fn a_v_sharp_read_with_and_without_its_own_format_is_one_view_when_the_formats_agree() {
        use rdna::translate::fmtplan::TexelAccess;
        let access = |store: bool, own_format: Option<u16>| TexelAccess { pc: 0, res: 0, store, class: NumClass::Any, comps: 4, idxen: true, offset: 0, own_format };
        let mut v = crate::gpu::desc::Vsharp::decode(&[0, 0, 0, 0]);
        v.format = 56;
        let supports = |_: vk::Format, _: vk::FormatFeatureFlags| true;
        let l = Limits::GUARANTEED;
        let view = |v: &crate::gpu::desc::Vsharp, mine: &[&TexelAccess]| texel_view(&l, &supports, v, mine, NumClass::Any, false, 4, 64, 0).map(|(f, _, _, i)| (f, i.swizzle));
        let (own, plain, store) = (access(false, Some(56)), access(false, None), access(true, None));
        // The V#'s B, G, R, A is a word of the loads without a format of their own; the view is the plain format (the MTBUF load reads R, G, B, A).
        v.dst_sel = BGRA;
        assert_eq!(view(&v, &[&own, &plain]), Ok((vk::Format::R8G8B8A8_UNORM, BGRA ^ IDENTITY)));
        // Without the MTBUF access it is the BGRA twin and no word, as before.
        assert_eq!(view(&v, &[&plain]), Ok((vk::Format::B8G8R8A8_UNORM, 0)));
        // A store applies no swizzle the ISA defines (Table 31 gives the store-format DST_SEL as the resource's, with no text on what it does).
        assert_eq!(view(&v, &[&own, &store]), Err(refusal::SWIZZLE_UNSUPPORTED));
        // The identity changes nothing; a format of its own that is not the V#'s has no one view with a swizzle.
        v.dst_sel = IDENTITY;
        assert_eq!(view(&v, &[&own, &plain]), Ok((vk::Format::R8G8B8A8_UNORM, 0)));
        v.dst_sel = BGRA;
        assert_eq!(view(&v, &[&access(false, Some(57)), &plain]), Err(refusal::SWIZZLE_UNSUPPORTED));
    }

    #[test]
    fn an_unpacked_load_ignores_the_v_sharps_dst_sel_and_needs_the_linear_layout() {
        use rdna::translate::fmtplan::{Unpack, UnpackFetch};
        let mut v = crate::gpu::desc::Vsharp::decode(&[0, 0, 0, 0]);
        let rgba = UnpackFetch { pc: 0, res: 0, unpack: Unpack::Unorm8x4, comps: 4 };
        let rg = UnpackFetch { pc: 4, res: 0, unpack: Unpack::Unorm16 { dwords: 1 }, comps: 2 };
        // MTBUF's DST_SEL is the identity whatever the V# says (RDNA 2 ISA, Table 31).
        for dst in [IDENTITY, BGRA, 2 | sel(1) << 3 | sel(2) << 6 | sel(3) << 9] {
            v.dst_sel = dst;
            assert_eq!(unpacked_ok(&v, &[&rgba, &rg]), Ok(()));
        }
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
        assert_eq!(attribute(&l, &m, NumClass::Any, 12, 0, 16), Ok(()));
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

    /// With `legacyVertexAttributes` an attribute's address need not be a multiple of the component size (or a packed format's size);
    /// the other checks (class, offset and stride limits) stay.
    #[test]
    fn a_misaligned_attribute_is_taken_with_legacy_vertex_attributes() {
        let l = Limits { max_attr_offset: 100, max_binding_stride: 64, legacy_vertex: true, ..Limits::GUARANTEED };
        let m = map(74, IDENTITY).unwrap();
        assert_eq!(attribute(&l, &m, NumClass::Float, 12, 0, 18), Ok(()));
        let p = map(54, IDENTITY).unwrap();
        assert_eq!(attribute(&l, &p, NumClass::Uint, 4, 0, 2), Ok(()));
        assert_eq!(attribute(&l, &m, NumClass::Uint, 12, 0, 18), Err(refusal::VERTEX_ATTR_CLASS_MISMATCH));
        assert_eq!(attribute(&l, &m, NumClass::Float, 65, 0, 18), Err(refusal::VERTEX_STRIDE_OVER_LIMIT));
        assert_eq!(attribute(&l, &m, NumClass::Float, 12, 101, 18), Err(refusal::VERTEX_OFFSET_OVER_LIMIT));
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
    /// as `xyzw` it needs the W the swizzle zeroes (a word the load applies).
    #[test]
    fn a_swizzle_of_components_the_program_does_not_take_is_not_seen() {
        let dst = sel(0);
        assert_eq!(map_used(20, dst, 1).unwrap().swizzle, 0);
        assert_ne!(map_used(20, dst, 4).unwrap().swizzle, 0);
        assert_eq!(map_used(20, dst, 1).unwrap().format, map(20, IDENTITY).unwrap().format);
        // The component that is taken still has to select itself, or the load applies the word.
        assert_ne!(map_used(20, sel(1), 1).unwrap().swizzle, 0);
    }
}

#[cfg(test)]
mod unchecked_tests {
    use super::*;

    /// The bind word's fields never share a bit (RDNA-independent engine layout, `rdna::translate::FMT_*`): class bits 0 to 3, swizzle bits 4 to
    /// 15, lead bits 16 to 29, bit 30 flags a V# that does not check the byte offset (`FMT_UNCHECKED`), bit 31 an sRGB vertex attribute
    /// (`FMT_SRGB_BIT`). A lead past its field is cut, never let into a flag, and each flag moves nothing else.
    #[test]
    fn the_bind_words_fields_are_disjoint_and_the_unchecked_flag_is_bit_30() {
        use rdna::translate::{FMT_LEAD_MASK, FMT_LEAD_SHIFT, FMT_SRGB_BIT, FMT_SWIZZLE_MASK, FMT_SWIZZLE_SHIFT, FMT_UNCHECKED};
        let (class, swizzle, lead) = (0xFu32, FMT_SWIZZLE_MASK << FMT_SWIZZLE_SHIFT, FMT_LEAD_MASK << FMT_LEAD_SHIFT);
        let srgb = 1u32 << FMT_SRGB_BIT;
        assert_eq!(FMT_UNCHECKED, 1 << 30);
        assert_eq!(FMT_SRGB_BIT, 31);
        for (a, b) in [(class, swizzle), (class, lead), (class, FMT_UNCHECKED), (class, srgb), (swizzle, lead), (swizzle, FMT_UNCHECKED), (swizzle, srgb), (lead, FMT_UNCHECKED), (lead, srgb), (FMT_UNCHECKED, srgb)] {
            assert_eq!(a & b, 0, "{a:#x} {b:#x}");
        }
        assert_eq!(class | swizzle | lead | FMT_UNCHECKED | srgb, u32::MAX);
        let plain = bind_word(Some(2), 0x123, 5, false);
        let flagged = bind_word(Some(2), 0x123, 5, true);
        assert_eq!(plain & FMT_UNCHECKED, 0);
        assert_eq!(flagged, plain | FMT_UNCHECKED);
        for w in [plain, flagged] {
            assert_eq!(w & 0xF, 2);
            assert_eq!((w >> FMT_SWIZZLE_SHIFT) & FMT_SWIZZLE_MASK, 0x123);
            assert_eq!((w >> FMT_LEAD_SHIFT) & FMT_LEAD_MASK, 5);
            assert_eq!(w & srgb, 0);
        }
        // A lead past the field is cut, not let into either flag.
        assert_eq!(bind_word(None, 0, u32::MAX, false) & (FMT_UNCHECKED | srgb), 0);
        // The sRGB word of an attribute is ORed in beside the unchecked flag without touching it.
        assert_eq!(bind_word(Some(0), 0x123, 0, true) | srgb, bind_word(Some(0), 0x123, 0, true) + srgb);
    }

    /// A texel view of a V# that does not check the byte offset (RDNA2 ISA 8.1, Table 35, OOB_SELECT 1 and 2) holds the arena run behind its
    /// base (`len`: more than the bytes the V# states), cut to the device's most elements; `bound` says so to the shader and `count` stays
    /// the V#'s own index check (select 1: its records; select 2 checks no index: the run). A checked V# is as it was (`bound` 0).
    #[test]
    fn an_unchecked_v_sharps_texel_view_holds_the_run_and_counts_its_own_records() {
        use rdna::translate::fmtplan::TexelAccess;
        let access = TexelAccess { pc: 0, res: 0, store: false, class: NumClass::Any, comps: 4, idxen: true, offset: 0, own_format: None };
        let supports = |_: vk::Format, _: vk::FormatFeatureFlags| true;
        let l = Limits::GUARANTEED;
        let vsharp = |oob: u8| {
            // 4 records of 4 bytes (format 56: 4 bytes an element), 16 bytes stated.
            let mut v = crate::gpu::desc::Vsharp::decode(&[0, 4 << 16, 4, u32::from(oob) << 28]);
            v.format = 56;
            v
        };
        let view = |l: &Limits, oob: u8, len: u64| texel_view(l, &supports, &vsharp(oob), &[&access], NumClass::Any, false, 4, len, 0).map(|(_, range, _, i)| (range, i.count, i.bound));
        // Select 1: the index check counts the 4 records; the view holds the 4096-byte run (1024 elements).
        assert_eq!(view(&l, 1, 4096), Ok((4096, 4, 1024)));
        // Select 2: no index check: the run is what is counted and held.
        assert_eq!(view(&l, 2, 4096), Ok((4096, 1024, 1024)));
        // A checked V# (select 0, 3): its stated bytes are the range and nothing is bound beyond them.
        assert_eq!(view(&l, 0, 16), Ok((16, 4, 0)));
        // A run over the device's most texel elements is cut, not refused (a lane past the cut names itself); a checked V# over it is refused.
        let small = Limits { max_texel_elements: 100, ..Limits::GUARANTEED };
        let align = view_alignment(&small, false, 4);
        assert_eq!(view(&small, 2, 4096).map(|(r, _, b)| (r, b)), Ok(((100 - align) * 4, (100 - align) as u32)));
        assert_eq!(view(&small, 0, 4096), Err(refusal::TEXEL_RANGE_OVER_LIMIT));
    }

    /// The bytes of an attribute's element: the V#'s format's, 0 when every load names its own format (the translation knows those).
    #[test]
    fn an_attribute_elements_bytes_are_the_v_sharps_formats_unless_every_load_names_its_own() {
        use rdna::translate::fmtplan::AttrFetch;
        use rdna::translate::NumClass;
        let mut v = crate::gpu::desc::Vsharp::decode(&[0, 0, 0, 0]);
        v.format = 77;
        v.dst_sel = IDENTITY;
        let a = |own: Option<u16>| AttrFetch { pc: 0, res: 0, location: 0, class: NumClass::Float, comps: 4, instance: false, base: None, offset: 0, own_format: own };
        assert_eq!(attribute_bytes(&v, &[&a(None)], 4), Ok(16));
        assert_eq!(attribute_bytes(&v, &[&a(Some(22))], 4), Ok(0));
        assert_eq!(attribute_bytes(&v, &[&a(Some(22)), &a(None)], 4), Ok(16));
    }
}
