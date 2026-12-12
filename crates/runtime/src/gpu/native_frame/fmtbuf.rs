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
//!   the `B8G8R8A8` format. A value of 2 or 3 reads as the constant 1 (`dst_sel_2_3_read_one`). A store takes the same
//!   word: the translated BUFFER_STORE_FORMAT_* gathers the channels of the element from its data by DST_SEL as a load gathers its components
//!   (Table 31 gives the store-format DST_SEL as the resource's; `rdna::translate` `store_sources`), so no DST_SEL value refuses a store.
//!   An instruction that names its own format (MTBUF) has the identity DST_SEL
//!   (RDNA 2 ISA, Table 31: "TBUFFER_LOAD_FORMAT_*  instruction  identity"), whatever the V# says;
//! * a V# with `ADD_TID_ENABLE` or `SWIZZLE_ENABLE` (AMD's swizzled buffer layout) is served (round 9) by the translated accesses' swizzled side
//!   where the stage reads its buffers by address (`swizzled_bytes` for its bound); `buffer_swizzled_addressing` stays for a stage with no
//!   address block.
//!
//! The device's own limits (`maxTexelBufferElements`, the texel buffer offset alignment, `maxVertexInputAttributeOffset`,
//! `maxVertexInputBindingStride`) and the format's feature flags are checked against the same function's output by the callers.

#[cfg(test)]
use crate::gpu::native_frame::issue::allwhy::what_if::wifrange::descriptor_branch;
use ash::vk;
use crate::gpu::native_frame::issue::allwhy::what_if::wifrange::Watch;
use rdna::format::{self, Num};
use rdna::translate::NumClass;

/// The once-per-key log of refused texel buffers: a refusal is logged with its detail the first time its key (refusal name, V# format,
/// DST_SEL, stride, accesses; not NUM_RECORDS, which is the range's size) is seen, and every later refusal of the key is counted. `repeats`
/// hands the counts over at the end of a frame (each key's count since the last call, then zero). The refusal and the census counts are not
/// touched. Cost: one key string and one map lookup per refused dispatch (the refusal path only); nothing on a dispatch that is not refused.
#[derive(Default)]
pub struct RefusalLog {
    keys: std::collections::BTreeMap<String, (String, u64)>,
}

impl RefusalLog {
    /// Notes one refusal; true when its key is new (the caller logs `detail` then).
    pub fn note(&mut self, key: String, detail: &str) -> bool {
        match self.keys.get_mut(&key) {
            Some(e) => {
                e.1 += 1;
                false
            }
            None => {
                self.keys.insert(key, (detail.to_string(), 0));
                true
            }
        }
    }

    /// The keys refused again since the last call, with the repeat count of each (in key order); the counts start again.
    pub fn repeats(&mut self) -> Vec<(String, u64)> {
        self.keys.values_mut().filter(|e| e.1 > 0).map(|e| (e.0.clone(), std::mem::take(&mut e.1))).collect()
    }
}

/// The refusal names of this file, and for each what serves the access now and what stays refused with its primary source (round 7 of
/// lane vtx: no saved frame has a row under any of these names, `pint12f3` and `pvtx8` census; the rules below hold for any game).
///
/// SERVED BY RULE (the card's own view cannot serve the access, so the one resource takes the raw route by device address, chosen in the bind
/// word: `texel_view`; `TexelBind::Raw`): `texel_class_mismatch` (a view's format has one numeric type, Vulkan "Buffer Views", and the raw
/// route moves the format's converted register bits untyped, as the ISA's format conversion defines them), `texel_range_over_limit`
/// (`maxTexelBufferElements`, Vulkan "Limits"), `texel_offset_alignment` for an offset that is a multiple of 4 (`minTexelBufferOffsetAlignment`
/// and `VkBufferViewCreateInfo` offset; the raw route reads dwords by device address, SPIR-V `Aligned 4`), `buffer_format_unsupported` for a
/// format the card has no buffer feature for (earlier rounds). Each applies to every format the raw route has a layout for
/// (`fmtplan::raw_word_of`: 8, 16 and 32-bit components of one size, 10_11_11 float, 2_10_10_10), loads and stores. A store of a scaled
/// format (USCALED, SSCALED) always takes the raw route (`texel_view`): Vulkan defines no float to integer conversion for a scaled format's
/// store, so the raw route converts as the ISA's own `V_CVT_U32_F32` / `V_CVT_I32_F32` do (`mem::raw_encode`), then saturates to the
/// component (census `texel_scaled_store_cvt_rule`, `raw_is_scaled`).
///
/// KEPT, WITH THE SOURCE:
/// * `buffer_format_unsupported`, a format with neither a Vulkan format nor a raw layout: the block-compressed (BC1 to BC7), the 5_9_9_9,
///   5_6_5, 1_5_5_5, 4_4_4_4, 8_24 and 11_11_10 / 10_10_10_2 / 10_11_11 non-float layouts. The ISA's format table (RDNA 2 ISA, 8.1.8, "Buffer
///   Resource Descriptor", Format) lists their ids but its buffer text gives no conversion for them; Vulkan has no buffer format for them
///   (VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER is not a feature the specification requires of a block format).
/// * `buffer_type_not_buffer` and `buffer_words_unmapped` (round R10, `v_sharp_fields`): a V# whose TYPE is not 0, or with a bit set that no source lists
///   (the sources are on `refusal::TYPE_NOT_BUFFER` and `refusal::WORDS_UNMAPPED`). Read where the V# is read for a typed access (`texel_view`,
///   `unpacked_ok`, `attribute_swizzle`) or for a swizzled layout (`swizzled_bytes`). A V# used only through untyped buffer accesses is decoded by
///   the stage decode and the dispatch (`stagedecode.rs`, `compute.rs`, `draw.rs`), which another round owns: the call is listed as a gap.
///   RESOURCE_LEVEL, CACHE_SWIZZLE and LLC_NOALLOC are read by `desc::Vsharp` and change nothing (their sources are on the accessors).
/// * `buffer_swizzle_unsupported`, a DST_SEL of 2 or 3, which "0=0, 1=1, 4=R, 5=G, 6=B, 7=A" (Table 37, Dst_sel) does not define, and a swizzle
///   on a store (the ISA gives the store-format instructions no text on what DST_SEL does to the data written).
/// * `buffer_swizzled_addressing` (round 9: SERVED where the stage reads its buffers by address; the name stays for a stage with no address
///   block): `ADD_TID_ENABLE` or `SWIZZLE_ENABLE` (Table 33, Table 37; "Swizzled Buffer Addressing": `buffer_offset = (index_msb * stride +
///   offset_msb * element_size) * index_stride + index_lsb * element_size + offset_lsb`, `index = vgpr_index + thread_id[5:0]` with ADD_TID,
///   "element_size ... fixed at 4 bytes", index stride 8, 16, 32 or 64, "requires Dword-aligned accesses", "STRIDE must be a multiple of
///   element_size"). The address entry's kind word carries the V#'s layout (`swizzle_kind`), every buffer access of the translation takes the
///   swizzled address on the lanes whose word says so (`rdna::translate::mem::swz_branch`: one uniform branch, no variant of the program), and
///   the bound is `swizzled_bytes`. Named only for a stage with no address block, which no native stage is (every native stage with a buffer or a
///   global has one: `stagedecode::addressable`, `compute::specialization_spec`).
/// * `texel_stride_not_element` and `texel_offset_not_element` (round 8: SERVED by rule for every format with a raw layout, the raw route by
///   byte position): a stride or constant offset that is not a whole number of elements puts an element at a byte the view's elements do
///   not reach. The ISA's address is `stride * index + offset` in bytes (RDNA 2 ISA 8.1, Table 37 "Stride", and "else linear (stride *
///   index + offset)"), the element is in range when it is entirely inside the bound range ("Load/store-format-* instruction and atomics
///   are range-checked "all or nothing" - either entirely in or out", Table 35, note 3) and its index passes the V#'s check (`index >=
///   NumRecords` is out, OOB_SELECT 0 and 1). `mem::raw_texel_position` computes both from the bind block (`raw_texel_info`); the load
///   reads the five dwords an element at any byte can lie in and the store places its bits and mask at the byte. They stay the names
///   for a format without a raw layout (sRGB) and for an access whose offset is in a register (`fmtplan`: a VGPR or SGPR offset), and a
///   range that is not whole dwords with elements off a dword boundary is `texel_raw_range_not_dword`.
/// * `texel_store_partial`: a store with fewer data components than the format has; the ISA gives the components it does not write no value
///   (Table 35, note 3 treats a format store as all or nothing) and a masked store of part of an element is a read-modify-write the ISA
///   does not define either.
/// * `vertex_attr_class_mismatch`, `vertex_offset_over_limit` (`maxVertexInputAttributeOffset`), `vertex_stride_over_limit`
///   (`maxVertexInputBindingStride`), `vertex_fetch_misaligned` (VUIDs `vkCmdDraw-format-10389` and `-10390`, avoided where the device has
///   `legacyVertexAttributes`), `vertex_first_instance`, `vertex_base_negative` and `vertex_input_over_limit` for the number of bindings
///   (`maxVertexInputBindings`): SERVED BY RULE (round 8, `vtxin`: vertex pulling), for every format with a raw layout (`fmtplan::raw_word_of`).
///   They are limits and rules of Vulkan's vertex input unit ("Fetching Vertex Input Attribute": the numeric type of the attribute's format
///   must match the shader input's; the offset, stride and binding counts are limits; `attribAddress = bufferBindingAddress +
///   effectiveVertexOffset + attribDesc.offset` with the instance index counting from the first instance, and no binding starts before its
///   buffer), and the native answer is to leave the unit: the resource is read as a raw buffer by device address (`raw_attribute`,
///   `TexelBind::Raw`) at the byte position of the console's own address math (`stride * index + offset`, RDNA 2 ISA 8.1, Table 37 "Stride"),
///   where `index` is the instruction's own index register (the console's id plus the user word the game adds, in 32 bits: a negative base
///   wraps as the console's 32-bit add does, and an index at or past NumRecords reads 0 through the V#'s own check, Table 35), so no
///   Vulkan limit, alignment, first-instance or numeric-type rule applies to it. The shader's attribute load takes the raw side by the bind
///   word's `FMT_RAW` bit (`mem::native_formatted`); the Locations of its inputs are described by one-byte attributes of their class on
///   one binding of no bytes (Vulkan: an input with no attribute description is undefined). KEPT, WITH THE SOURCE: where the raw route
///   cannot serve the resource, the name above stays: a format with no raw layout (sRGB, the block formats, `buffer_format_unsupported`
///   above), the loads of one V# naming formats of different layouts (one layout word per resource), a V# range whose base is not a
///   multiple of 4 (the raw route loads dwords, SPIR-V `Aligned 4`), an empty range, a stage that does not read buffers by address
///   (`Spec::addresses` and the bind block, which the raw side needs).
/// * `vertex_input_over_limit` for `maxVertexInputAttributes` (round 10: SERVED BY RULE, plan A3): Vulkan gives a vertex shader input a Location
///   below the limit only ("Shader Input and Output Locations": "Each effective Location must have a value less than the number of Location
///   slots available for the given interface", and for the vertex input "The number of available vertex input Location slots is given by the
///   maxVertexInputAttributes member of the VkPhysicalDeviceLimits structure"; also VUID-VkVertexInputAttributeDescription2EXT-location-06228
///   "location must be less than VkPhysicalDeviceLimits::maxVertexInputAttributes"). A vertex stage with attributes at or past the device's limit
///   is translated for it (`Spec::vertex_input_limit`, set by `stagedecode::limit_vertex_inputs` from the format plan and the device: one
///   translation per device limit, only for such a stage, never per draw): it declares input variables below the limit only and reads each
///   attribute at or past it as a raw buffer by device address (`mem::native_formatted`). `vtxin::of_stage` reads every resource that has
///   such an attribute raw (a resource's attributes are not split between the routes) and describes only the Locations below the limit (a
///   raw resource's others have no input and so no description). KEPT, WITH THE SOURCE: a stage translated for no limit (or a larger one)
///   that has an attribute past the device's, and one whose resource the raw route cannot serve (`buffer_format_unsupported` and the other
///   names above; `raw_ok` false: a stage with no address block or bind block, `fmtplan::refusal::VERTEX_INPUT_OVER_LIMIT`) keep the name.
/// * `vertex_input_unavailable`: the device lacks `VK_EXT_vertex_input_dynamic_state` (shader objects need it).
pub mod refusal {
    /// A V# whose TYPE (bits 127:126) is not 0: RDNA2 ISA 8.1.8, Table 37, "Type: Value == 0 for buffer. Overlaps upper two bits of
    /// four-bit TYPE field in 128-bit V# resource"; Mesa `gfx10-rsrc.json` `SQ_BUF_RSRC_WORD3` "must be 0". The words are an image's (a T#
    /// of type 8 and up has bit 31 set), and no source gives a buffer with that value a meaning (`Vsharp::unmapped_field`).
    pub const TYPE_NOT_BUFFER: &str = crate::gpu::desc::V_TYPE_NOT_BUFFER;
    /// A V# with a bit set at 116:115 or 121 (word 3 bits 20:19 and 25): RDNA2 ISA Table 37 has no row there and Mesa `gfx10-rsrc.json`
    /// (`SQ_BUF_RSRC_WORD3` and `_gfx103`) names none, so no source says what the bit asks for (`Vsharp::unmapped_field`).
    pub const WORDS_UNMAPPED: &str = crate::gpu::desc::V_WORDS_UNMAPPED;
    pub const FORMAT_UNSUPPORTED: &str = "buffer_format_unsupported";
    pub const SWIZZLE_UNSUPPORTED: &str = "buffer_swizzle_unsupported";
    pub const SWIZZLED_ADDRESSING: &str = "buffer_swizzled_addressing";
    /// (No longer produced: OOB_SELECT 3's check is the translated access's, `ADDR_OFFSET_END_CHECKED`, see `swizzled_bytes`.)
    pub const SWIZZLED_BOUNDS_UNDECIDED: &str = "buffer_swizzled_bounds_undecided";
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
    /// A raw texel buffer (`texel_view`) of elements smaller than a dword over a range that is not a whole number of dwords: the last
    /// element's dword would reach past the V#'s range, which the shader's range check does not allow (a load would read 0 there).
    pub const TEXEL_RAW_RANGE_NOT_DWORD: &str = "texel_raw_range_not_dword";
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

use super::images::format_table::{bgra, buffer_format as vulkan};

/// Whether the swizzle `dst_sel` of a format with `comps` components is expressible without one for the first `used` components the
/// program takes (a component it does not take is never seen): each selects itself, or (a component the format lacks) itself or its
/// default constant (0 for X, Y and Z, 1 for W).
fn identity_like(dst_sel: u16, comps: u8, used: u8) -> bool {
    (0..u32::from(used.min(4))).all(|i| {
        let s = (dst_sel >> (3 * i)) & 7;
        s == sel(i) || (i >= u32::from(comps) && s == if i == 3 { 1 } else { 0 })
    })
}

/// Whether the DST_SEL of a V# gives every channel the format has the data component of its own position: the one case where a store's
/// gather (`store_sources`, the translated store's) writes what the unit would write with no word, whatever the positions past the format
/// select (the unit writes only the format's own channels, RDNA 2 ISA 8.1.4: what is written "is controlled by the resource format field").
fn store_dst_sel_is_identity(dst_sel: u16, comps: u8) -> bool {
    (0..u32::from(comps.min(4))).all(|i| (dst_sel >> (3 * i)) & 7 == sel(i))
}

/// The format id (32 bits per component, four components) that types the null slot of an unbound V# for a code of this number class
/// (`texel_view`): float for a class the code does not say (`NumClass::Any`).
fn unbound_format(class: NumClass) -> u16 {
    match class {
        NumClass::Uint => 75,
        NumClass::Sint => 76,
        _ => 77,
    }
}

/// The Vulkan format a V# with this unified `format` and `dst_sel` maps to, or the refusal that names why not. The V#'s other
/// words are checked by the callers (`swizzled`, stride, range).
pub fn map(format: u16, dst_sel: u16) -> Result<Mapped, &'static str> {
    map_used(format, dst_sel, 4)
}


/// The format as the engine serves it: its Vulkan texel/vertex format and the guest layout, or (`vk::Format::UNDEFINED`) a format Vulkan has no
/// buffer format of that the raw route unpacks in the translated program (`fmtplan::raw_word_of`: the packed 10_11_11, 11_11_10 and
/// 10_10_10_2 layouts of every number format, ISA Table 47; covdesc2v2, COVDESC-0039 and 0040). A `Mapped` of it has no view to make: the
/// texel route (`texel_view`) takes the raw side for it whatever the device offers, the vertex route (`vtxin`) the raw attribute.
fn native_format(format: u16) -> Option<(vk::Format, rdna::format::Format)> {
    let mapped = match vulkan(format) {
        Some(vk) => super::images::format_table::guest(format).map(|guest| (vk, guest)),
        None => rdna::translate::fmtplan::raw_word_of(format).and_then(|_| super::images::format_table::guest(format)).map(|guest| (vk::Format::UNDEFINED, guest)),
    };
    #[cfg(test)]
    descriptor_branch!(BufferFormat, mapped.is_some());
    mapped
}

/// `map` for a program that takes the first `used` components of the V#'s value (1 to 4): the swizzle of the others is not seen.
/// `Mapped::swizzle` is the word the load applies when the unit's components are not the ones the V# selects.
pub fn map_used(format: u16, dst_sel: u16, used: u8) -> Result<Mapped, &'static str> {
    map_used_evaluated(format, dst_sel, used, &mut rdna::seal::Evaluation::off())
}

#[inline(always)]
fn map_used_watched(format: u16, dst_sel: u16, used: u8, watch: impl super::issue::allwhy::what_if::wifrange::Watch) -> Result<Mapped, &'static str> {
    super::issue::allwhy::what_if::wifrange::evaluate_range!(watch,
        "fmtbuf.rs::map_used", "descriptor.vsharp.format", "the format and swizzle used by the texel binding",
        map_used_evaluated, format, dst_sel, used)
}

#[inline(always)]
pub(super) fn map_used_evaluated<P: rdna::seal::EvaluationPolicy>(
    format: u16, dst_sel: u16, used: u8, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<Mapped, &'static str> {
    let native = decide_buffer_format(format, evaluation);
    let (mut vkf, f) = adopt_buffer_format(native, evaluation)?;
    let comps = f.components() as u8;
    // (A value of 2 or 3 is read as the constant 1, `crate::gpu::desc::effective_dst_sel`: best evidence, named `dst_sel_2_3_read_one`.)
    let dst_sel = crate::gpu::desc::effective_dst_sel(dst_sel);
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

#[inline(always)]
fn decide_buffer_format<P: rdna::seal::EvaluationPolicy>(
    format: u16, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<(vk::Format, rdna::format::Format), &'static str> {
    match native_format(format) {
        Some(native) => rdna::decide!(P, evaluation, "range.buffer_format.mapped", Ok(native)),
        None => rdna::decide!(P, evaluation, "range.buffer_format.unmapped", Err(refusal::FORMAT_UNSUPPORTED)),
    }
}

#[inline(always)]
fn adopt_buffer_format<P: rdna::seal::EvaluationPolicy>(
    result: Result<(vk::Format, rdna::format::Format), &'static str>, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<(vk::Format, rdna::format::Format), &'static str> {
    rdna::consume_decision!(P, evaluation, "range.buffer_format.use", result)
}

impl Mapped {
    /// For a load: a component that selects the constant 1 is 1 even where the access is out of range ("Reads that go out-of-range
    /// return zero (except for components with V#.dst_sel = SEL_1 that return 1)": RDNA 2 ISA, Table 35, note 1), which only the load's
    /// swizzle word applies; so a DST_SEL with a SEL_1 among the `used` components is a word when the unit's own components would
    /// make it none (a format's default component). A store applies no swizzle: it keeps `swizzle` as `map_used` gave it.
    pub fn for_load(mut self, dst_sel: u16, used: u8) -> Mapped {
        let dst_sel = crate::gpu::desc::effective_dst_sel(dst_sel);
        let selects_one = (0..u32::from(used)).any(|i| (dst_sel >> (3 * i)) & 7 == 1);
        if self.swizzle == 0 && selects_one && dst_sel & 0xFFF != IDENTITY && !self.twin {
            self.swizzle = (dst_sel ^ IDENTITY) & 0xFFF;
        }
        self
    }
}

/// A V# in AMD's swizzled layout (`ADD_TID_ENABLE`, word 3 bit 23; `SWIZZLE_ENABLE`, word 1 bit 31; RDNA 2 ISA, Table 37, "Swizzle
/// enable: swizzle AOS according to stride, index_stride, and element_size, else linear"). Served (round 9) where the stage reads its buffers by
/// address, by the translated accesses' own swizzled side (`rdna::translate::mem::swz_branch`, the V#'s `swizzle_kind` in the address entry);
/// `buffer_swizzled_addressing` is what a stage with no address block still says (and a scalar read `buffer_swizzled_scalar`).
pub fn swizzled(v: &crate::gpu::desc::Vsharp) -> bool {
    v.add_tid || v.swizzle_en()
}

/// What the stage's code proves of the accesses to one buffer V#, apart from the V#: the highest VGPR index, the highest VGPR offset plus the
/// instruction's offset plus the bytes an access moves, and the highest SGPR offset (`rdna::analysis::Resource::proven_index`,
/// `proven_voffset`, `proven_soffset`), over every access of the stage; and whether a scalar memory read reaches the V#.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SwzUse {
    pub reach: Option<SwzReach>,
    pub scalar: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwzReach {
    pub index: u32,
    pub voffset: u32,
    pub soffset: u32,
}

impl SwzUse {
    /// From an analysed resource (the reach only where every access of it is proven: `proven_extent` is Some).
    pub fn of(r: &rdna::analysis::Resource) -> SwzUse {
        if r.kind != rdna::analysis::ResKind::Buffer {
            return SwzUse::default();
        }
        SwzUse { reach: r.proven_extent.map(|_| SwzReach { index: r.proven_index, voffset: r.proven_voffset, soffset: r.proven_soffset }), scalar: r.scalar }
    }
}

/// The address entry's kind word bits of a V# (`rdna::translate::ADDR_SWIZZLED` and the rest): 0 for a V# in the linear layout, so the word is
/// what it was for every V# the engine served before.
pub fn swizzle_kind(v: &crate::gpu::desc::Vsharp) -> u32 {
    use rdna::translate as tr;
    if !swizzled(v) {
        return 0;
    }
    let mut k = ((v.raw[3] >> 21) & 3) << tr::ADDR_INDEX_STRIDE_SHIFT;
    if v.swizzle_en() {
        k |= tr::ADDR_SWIZZLED;
    }
    if v.add_tid {
        k |= tr::ADDR_ADD_TID;
    }
    if v.oob_select == 0 {
        k |= tr::ADDR_OFFSET_CHECKED;
    }
    // OOB_SELECT 3: the range check is made at the end of the access (`ADDR_OFFSET_END_CHECKED`, `Vsharp::oob3_end_checked`), and the bytes
    // bound may be the arena run behind the base where the program's reach proves no end (`swizzled_bytes`): a lane past what was bound
    // names itself (`ADDR_RANGE_UNCHECKED`, as for select 1 and 2).
    if v.oob3_end_checked() {
        k |= tr::ADDR_OFFSET_END_CHECKED | tr::ADDR_RANGE_UNCHECKED;
    }
    k
}

/// "Decide only what executes" (covdesc2v2, COVDESC-0041 and 0045; owner G398): a V# field no source gives a result (TYPE not 0, a word 3 bit no
/// source lists, a FORMAT id no source names) is a refusal only for an access that RUNS. The plan names a resource for every instruction of the
/// program, executed or not (a branch the draw never takes, a T# or a table word read as a descriptor by a resource slot no executed instruction
/// reads), so the stage no longer refuses at decode: the V# is bound undecided (`Vsharp::undecided`: no records, every access out of range and
/// reading 0) and a lane that runs an access through it names the refusal to the ring (`not_decided_kind`, `rdna::translate::ring::
/// CODE_BUFFER_*_EXECUTED`: nothing a lane that does not run it pays). Only where the translated stage can name a lane: `undecided_nameable`
/// (a program with a V# whose word 3 the code does not show to check the offset is translated with the refusal ring, which every buffer access
/// shares) and the stage reads buffers by address (the caller's `addressing`); anywhere else the refusal stays at decode, as it was.
pub fn undecided_nameable(plan: &rdna::analysis::Plan) -> bool {
    plan.resources.iter().any(rdna::translate::maybe_unchecked_buffer)
}

/// The kind word bits of an undecided V# (`Vsharp::deferred`), 0 for any other.
pub fn not_decided_kind(v: &crate::gpu::desc::Vsharp) -> u32 {
    use crate::gpu::desc as d;
    use rdna::translate as tr;
    match v.deferred {
        d::DEFERRED_TYPE => tr::ADDR_NOT_DECIDED_TYPE,
        d::DEFERRED_WORDS => tr::ADDR_NOT_DECIDED_WORDS,
        d::DEFERRED_FORMAT => tr::ADDR_NOT_DECIDED_FORMAT,
        _ => 0,
    }
}

/// The refusal an undecided V# names when a lane runs an access through it, or when the stage cannot name a lane (`buffer_*` of `refusal`).
pub fn deferred_name(v: &crate::gpu::desc::Vsharp) -> Option<&'static str> {
    use crate::gpu::desc as d;
    match v.deferred {
        d::DEFERRED_TYPE => Some(d::V_TYPE_NOT_BUFFER),
        d::DEFERRED_WORDS => Some(d::V_WORDS_UNMAPPED),
        d::DEFERRED_FORMAT => Some(refusal::FORMAT_UNSUPPORTED),
        _ => None,
    }
}

/// `v_sharp_fields`' answer for a V# that a stage's decode may leave undecided (`eligible`: a vector access, no vertex attribute, a stage that can
/// name a lane, `undecided_nameable`). A refusal of the fields (`fields`) becomes an undecided V#; a formatted access that reads the V#'s own FORMAT
/// (`mubuf_format`) makes one of an id no source names. Any other V# is returned as it is, and a refusal of an ineligible one is kept.
pub fn executed_only(v: &crate::gpu::desc::Vsharp, fields: Result<(), &'static str>, eligible: bool, mubuf_format: bool) -> Result<crate::gpu::desc::Vsharp, &'static str> {
    use crate::gpu::desc as d;
    match fields {
        Err(name) if eligible => Ok(v.undecided(if name == d::V_TYPE_NOT_BUFFER { d::DEFERRED_TYPE } else { d::DEFERRED_WORDS })),
        Err(name) => Err(name),
        Ok(()) if eligible && mubuf_format && v.undecided_reason(true) == Some(d::DEFERRED_FORMAT) => Ok(v.undecided(d::DEFERRED_FORMAT)),
        Ok(()) => Ok(*v),
    }
}

/// `executed_only` for a decode that has its range already (`range`: the sealed `compute::buffer_range` answer, whose `fields_refused` branch is the
/// field check): the refusal of the fields gives the undecided V# and the range of an unbound resource, no bytes.
pub fn executed_only_range(
    v: &crate::gpu::desc::Vsharp, range: Result<Option<u64>, &'static str>, eligible: bool, mubuf_format: bool,
) -> Result<(crate::gpu::desc::Vsharp, Option<u64>), &'static str> {
    use crate::gpu::desc as d;
    match range {
        Err(name @ (d::V_TYPE_NOT_BUFFER | d::V_WORDS_UNMAPPED)) if eligible => Ok((v.undecided(if name == d::V_TYPE_NOT_BUFFER { d::DEFERRED_TYPE } else { d::DEFERRED_WORDS }), Some(0))),
        Err(name) => Err(name),
        Ok(r) => executed_only(v, Ok(()), eligible, mubuf_format).map(|u| (u, r)),
    }
}

/// The byte offset of an access from the V#'s base apart from the SGPR offset (RDNA 2 ISA 8.1.5 "Swizzled Buffer Addressing" and Table 37 "Swizzle
/// enable: swizzle AOS according to stride, index_stride, and element_size, else linear (stride * index + offset)"): `index` already has the thread id
/// added, `offset` is the VGPR offset plus the instruction's, `stride` the V#'s, `index_stride` 8, 16, 32 or 64 and `element_size` 4 ("fixed at 4
/// bytes"): `buffer_offset = (index_msb * stride + offset_msb * element_size) * index_stride + index_lsb * element_size + offset_lsb`. The one CPU
/// copy of the formula (the bound `swizzled_bytes`, the cover proof's fetch, the resolver's twin); the translated accesses (`mem::buffer_addr_swz`) and
/// the resolver kernel are its SPIR-V copies, checked against it. Cost: two divisions and two multiplies.
pub fn swz_byte_offset(index: u64, offset: u64, stride: u64, index_stride: u64, swizzled: bool) -> u64 {
    if !swizzled {
        return stride * index + offset;
    }
    let (msb, lsb) = (index / index_stride, index % index_stride);
    (msb * stride + (offset / 4) * 4) * index_stride + lsb * 4 + offset % 4
}

/// The bytes of the bound range of a swizzled V# (`swizzled(v)`): the highest byte any access that passes the V#'s own checks can reach, from
/// the V#'s base (RDNA 2 ISA 8.1.5, "Swizzled Buffer Addressing", `rdna::translate::mem::buffer_addr_swz`: `sgpr_offset + (index_msb * stride +
/// offset_msb * 4) * IS + 4 * index_lsb + offset_lsb`, IS the index stride 8, 16, 32 or 64; with ADD_TID and no SWIZZLE_ENABLE the linear
/// `stride * index + offset`). `wave` is the stage's lane count (the thread id adds up to `wave - 1` to the index).
///
/// * OOB_SELECT 0, "(index >= NumRecords) | (offset >= stride)" (RDNA 2 ISA Table 35; Mesa `ac_set_buf_desc_word3`, GFX10: "0: (index >=
///   NUM_RECORDS) || (offset >= STRIDE)", the same rule): the V#'s own extent, the highest index `NumRecords - 1`, the highest offset
///   `stride - 1` and 16 bytes of data past it, as the program's reach shortens them. `Some(0)` for a V# with no records or no offset in range.
/// * OOB_SELECT 1 ("index >= NumRecords" in both sources) and 2 ("NumRecords == 0" in both): the byte offset is not checked, so the bytes are what
///   the program's own address math reaches (`reach`; the index limited by NumRecords under select 1); with no proof `Ok(None)` and the caller
///   binds the arena run behind the base, as for a linear unchecked V# (`ADDR_RANGE_UNCHECKED` names a lane past it).
/// * OOB_SELECT 3, `oob3_swizzled_isa_rule` (RDNA1 and RDNA2 ISA Table 35 give it in the same words; Mesa's GFX11+ comment states it too, only its
///   GFX10 comment, "3: if SWIZZLE_ENABLE: swizzle_address >= NUM_RECORDS else: offset >= NUM_RECORDS", differs, so the ISA wins): "if (swizzle_en
///   & const_stride != 0x0) OOB = (index >= NumRecords() || (offset+payload > stride)) else OOB = (offset+payload > NumRecords)", NumRecords
///   "reduced by sgpr_offset". The range check is the translated access's own, made at the end of the access on the lanes whose kind word says so
///   (`ADDR_OFFSET_END_CHECKED`, `swizzle_kind`: per dword for a dword access, Table 35 note 4, all or nothing for a format access, note 3, payload
///   in bytes), so the bytes bound are the program's reach clipped by what the V# can reach (rule A: index below NumRecords and offset within the
///   stride; rule B: offset within NumRecords less the SGPR offset), and with no proof of the reach `Ok(None)`: the arena run behind the base, where a
///   lane past it names itself (`ADDR_RANGE_UNCHECKED`) as for select 1 and 2.
/// No stride or ADD_TID combination is refused here (`buffer_swizzled_stride`, `buffer_add_tid_raw_units`, `buffer_swizzled_bounds_undecided` are
/// gone); `v_sharp_fields` names a V# that is not a buffer's.
pub fn swizzled_bytes(v: &crate::gpu::desc::Vsharp, reach: Option<SwzReach>, wave: u32) -> Result<Option<u64>, &'static str> {
    swizzled_bytes_evaluated(v, reach, wave, &mut rdna::seal::Evaluation::off())
}

#[inline(always)]
pub(super) fn swizzled_bytes_evaluated<P: rdna::seal::EvaluationPolicy>(
    v: &crate::gpu::desc::Vsharp, reach: Option<SwzReach>, wave: u32,
    evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<Option<u64>, &'static str> {
    v_sharp_fields(v)?;
    let sw = v.swizzle_en();
    // (No refusal for a stride that is not a multiple of 4, or for ADD_TID with no SWIZZLE_ENABLE under select 3: 8.1.5's "STRIDE must be a
    // multiple of element_size" is a rule on the program, and the formula below is defined for every stride, `swizzled_stride_formula_as_written`;
    // NumRecords of a linear ADD_TID V# under select 3 is in bytes, Table 33, `add_tid_raw_records_are_bytes`.)
    let is = 8u64 << ((v.raw[3] >> 21) & 3);
    let (stride, nr) = (u64::from(v.stride), u64::from(v.num_records));
    let tid = if v.add_tid { u64::from(wave.max(1)) - 1 } else { 0 };
    // The end of the highest byte: the SGPR offset, the swizzled position of index `imax` and offset `vmax` bytes (its last dword).
    let end = |imax: u64, vmax: u64, soff: u64| -> u64 {
        if sw {
            soff + swz_byte_offset(imax, (vmax.max(1) - 1) / 4 * 4, stride, is, true) + 4
        } else {
            soff + imax * stride + vmax
        }
    };
    if nr == 0 {
        return rdna::decide!(P, evaluation, "descriptor.byte_extent.no_records", Ok(Some(0)));
    }
    match v.oob_select {
        0 => {
            if stride == 0 {
                return rdna::decide!(P, evaluation, "descriptor.byte_extent.zero_structured_stride", Ok(Some(0)));
            }
            let imax = reach.map_or(nr - 1, |r| (u64::from(r.index) + tid).min(nr - 1));
            let vmax = reach.map_or(stride + 15, |r| u64::from(r.voffset).min(stride + 15));
            rdna::decide!(P, evaluation, "descriptor.byte_extent.structured_bounds",
                Ok(Some(end(imax, vmax, reach.map_or(0, |r| u64::from(r.soffset))))))
        }
        1 | 2 => match reach {
            Some(r) => {
                let imax = u64::from(r.index) + tid;
                let imax = if v.oob_select == 1 { imax.min(nr - 1) } else { imax };
                rdna::decide!(P, evaluation, "descriptor.byte_extent.index_bounds_with_reach",
                    Ok(Some(end(imax, u64::from(r.voffset), u64::from(r.soffset)))))
            }
            None => rdna::decide!(P, evaluation, "descriptor.byte_extent.index_bounds_without_reach", Ok(None)),
        },
        _ => {
            // OOB_SELECT 3, `oob3_swizzled_isa_rule` (two AMD documents, RDNA1 and RDNA2 ISA Table 35, give it in the same words and Mesa's GFX11+
            // comment states it too; only Mesa's GFX10 comment differs, so the ISA wins): rule A (swizzled, strided) is `index >= NumRecords ||
            // offset + payload > stride`, rule B (any other) `offset + payload > NumRecords` with NumRecords reduced by the SGPR offset. Both are
            // checked by the translated access at the end of the access (`ADDR_OFFSET_END_CHECKED`, `swizzle_kind`), so the bytes bound are the
            // proven reach clipped by the V#'s own limit where the V# has one, and with no proof the arena run behind the base (`Ok(None)`, the
            // ring names a lane past it as for select 1 and 2).
            let Some(r) = reach else {
                return rdna::decide!(P, evaluation, "descriptor.byte_extent.no_raw_reach", Ok(None));
            };
            let soff = u64::from(r.soffset);
            if sw && stride != 0 {
                let imax = (u64::from(r.index) + tid).min(nr - 1);
                let vmax = u64::from(r.voffset).min(stride);
                rdna::decide!(P, evaluation, "descriptor.byte_extent.raw_bounds_agree", Ok(Some(end(imax, vmax, soff))))
            } else {
                // (Rule B: no index check; an Offset beyond NumRecords less the SGPR offset is out, so it is not reached either.)
                let vmax = u64::from(r.voffset).min(nr.saturating_sub(soff));
                rdna::decide!(P, evaluation, "descriptor.byte_extent.raw_bounds_rule_b", Ok(Some(end(u64::from(r.index) + tid, vmax, soff))))
            }
        }
    }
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
    view_lead_with(l, storage, element, offset, &mut rdna::seal::Evaluation::off())
}

#[inline(always)]
fn view_lead_with<P: rdna::seal::EvaluationPolicy>(
    l: &Limits, storage: bool, element: u32, offset: u64, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Option<u64> {
    let lead = decide_view_lead(l, storage, element, offset, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.texel.align.use", lead)
}

#[inline(always)]
fn decide_view_lead<P: rdna::seal::EvaluationPolicy>(
    l: &Limits, storage: bool, element: u32, offset: u64, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Option<u64> {
    let a = view_alignment(l, storage, element);
    if offset % a == 0 {
        return rdna::decide!(P, evaluation, "wifcomp.texel.align.at_offset", Some(0));
    }
    let bytes = u64::from(element).max(1);
    // Residues of k * bytes modulo a repeat within a steps.
    if let Some(lead) = (1..=a).find(|k| k * bytes <= offset && (offset - k * bytes) % a == 0) {
        return rdna::decide!(P, evaluation, "wifcomp.texel.align.prefix", Some(lead));
    }
    rdna::decide!(P, evaluation, "wifcomp.texel.align.unreachable", None)
}

/// Logs once per run which buffer formats of the translator's mapping (`vulkan`, every unified format with a Vulkan format) the card lacks
/// for each texel buffer use: a line per format that lacks the uniform texel buffer feature, the storage texel buffer feature or both, and
/// a summary line (Vulkan, `VkFormatProperties::bufferFeatures`, `VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT` and
/// `VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT`). Cost: one format query per mapped format, once.
pub fn log_card_buffer_formats() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let c = crate::gpu::vk::ctx();
        let (mut no_uniform, mut no_storage) = (Vec::new(), Vec::new());
        for id in 0..=255u16 {
            let Some(vkf) = vulkan(id) else { continue };
            let features = unsafe { c.instance.get_physical_device_format_properties(c.pdev, vkf) }.buffer_features;
            let uniform = features.contains(vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER);
            let storage = features.contains(vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER);
            let raw = rdna::translate::fmtplan::raw_word_of(id).is_some();
            if !uniform || !storage {
                let name = format::gfx10(id).map_or("?", |f| f.name);
                crate::info!("card buffer formats: unified {id} {name} ({vkf:?}): uniform texel buffer {}, storage texel buffer {}, raw route {}", if uniform { "yes" } else { "NO" }, if storage { "yes" } else { "NO" }, if raw { "yes" } else { "no" });
            }
            if !uniform {
                no_uniform.push(id);
            }
            if !storage {
                no_storage.push(id);
            }
        }
        crate::info!("card buffer formats: lacking the uniform texel buffer {no_uniform:?}; lacking the storage texel buffer {no_storage:?}; maintenance5 {}", c.maintenance5);
    });
}

/// The checks of one texel buffer binding: a V# range (`range` bytes at `offset` in its buffer) used by accesses at `offsets`
/// (their constant byte offsets) with the V#'s `stride`, in a format of `m`. Checked in this order, each its own name. Returns the
/// elements the view starts before the V#'s range (`view_lead`).
pub fn texel_binding(l: &Limits, storage: bool, m: &Mapped, stride: u32, offset: u64, range: u64, offsets: &[u32], stored_comps: Option<u8>) -> Result<u64, &'static str> {
    texel_binding_as(l, storage, m, stride, offset, range, offsets, stored_comps, false)
}

/// `texel_binding` for a raw texel buffer (`raw`: read and written by device address, no view): no view offset alignment or element
/// count limit applies, and the range's offset in its buffer is a multiple of 4 (the shader accesses dwords of it).
#[allow(clippy::too_many_arguments)]
pub fn texel_binding_as(l: &Limits, storage: bool, m: &Mapped, stride: u32, offset: u64, range: u64, offsets: &[u32], stored_comps: Option<u8>, raw: bool) -> Result<u64, &'static str> {
    // A stride of 0 adds no index term to the address (RDNA 2 ISA, Table 37, swizzle enable: "else linear (stride * index +
    // offset)") and counts NUM_RECORDS in bytes ("In units of stride if (stride >= 1), else in bytes"): the access is of the element at
    // the constant offset, whatever the index. A stride that is a whole number of elements is an index scale (the record `stride`
    // bytes apart is the element `stride / bytes` elements on: the records' own bytes, so each starts on an element boundary of
    // the view); any other stride puts records between the view's elements and is not a texel buffer.
    // (The raw route addresses by byte position, `stride * index + offset` in bytes, so any stride and offset is served by it: only a view
    // needs whole elements.)
    if !raw && stride != 0 && stride % m.bytes != 0 {
        return Err(refusal::TEXEL_STRIDE_NOT_ELEMENT);
    }
    // (A constant offset reaches an element: a whole number of elements from the record's start.)
    if !raw && offsets.iter().any(|o| o % m.bytes != 0) {
        return Err(refusal::TEXEL_OFFSET_NOT_ELEMENT);
    }
    let lead = if raw {
        // The shader reads and writes the dwords of the range (an access of a dword is 4-byte aligned, Vulkan, `OpLoad` and `OpStore` with
        // `Aligned 4` on a `PhysicalStorageBuffer` pointer), so the range starts at a multiple of 4 whatever the component size.
        if offset % 4 != 0 {
            return Err(refusal::TEXEL_OFFSET_ALIGNMENT);
        }
        0
    } else {
        view_lead(l, storage, m.bytes, offset).ok_or(refusal::TEXEL_OFFSET_ALIGNMENT)?
    };
    if !raw && (range / u64::from(m.bytes)).checked_add(lead).is_none_or(|n| n > u64::from(l.max_texel_elements)) {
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
    // (A swizzled V# is served by the swizzled side of the load: `mem::swz_branch`; its bound is the caller's, `swizzled_bytes`.)
    v_sharp_fields(v)
}

/// The V# fields that make a descriptor not a buffer's or that no source lists: TYPE other than 0 (`refusal::TYPE_NOT_BUFFER`) and a bit at 116:115
/// or 121 (`refusal::WORDS_UNMAPPED`). Cost: one shift and one mask test per V# the caller reads, where it prepares a stage's buffers
/// (CPU, per binding of a draw or dispatch; nothing per element, lane or submission, and nothing on the GPU).
pub fn v_sharp_fields(v: &crate::gpu::desc::Vsharp) -> Result<(), &'static str> {
    v_sharp_fields_evaluated(v, &mut rdna::seal::Evaluation::off())
}

pub(super) fn v_sharp_fields_watched(v: &crate::gpu::desc::Vsharp, watch: impl Watch) -> Result<(), &'static str> {
    super::issue::allwhy::what_if::wifrange::evaluate_range!(
        watch, "fmtbuf.rs::v_sharp_fields", "descriptor.vsharp.type",
        "resolved buffer descriptor type and reserved field bits", v_sharp_fields_evaluated, v)
}

#[inline(always)]
pub(super) fn v_sharp_fields_evaluated<P: rdna::seal::EvaluationPolicy>(
    v: &crate::gpu::desc::Vsharp, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<(), &'static str> {
    let result = match v.unmapped_field_with(evaluation, decide_buffer_type, decide_buffer_bits) {
        Some(name) => Err(name),
        None => Ok(()),
    };
    rdna::consume_decision!(P, evaluation, "range.vsharp.field.use", result)
}

#[inline(always)]
fn decide_buffer_type<P: rdna::seal::EvaluationPolicy>(word: u32, evaluation: &mut rdna::seal::Evaluation<'_, P>) -> bool {
    if crate::gpu::desc::Vsharp::buffer_type_valid(word) {
        rdna::decide!(P, evaluation, "range.vsharp.type.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.vsharp.type.refuse", false)
    }
}

#[inline(always)]
fn decide_buffer_bits<P: rdna::seal::EvaluationPolicy>(word: u32, evaluation: &mut rdna::seal::Evaluation<'_, P>) -> bool {
    if crate::gpu::desc::Vsharp::buffer_bits_valid(word) {
        rdna::decide!(P, evaluation, "range.vsharp.bits.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.vsharp.bits.refuse", false)
    }
}

pub(super) fn observe_vsharp_fields(word: Option<u32>, watch: impl super::issue::allwhy::what_if::wifrange::Watch) {
    use super::issue::allwhy::what_if::{Outcome, wifrange::RangeRule as R};
    use crate::gpu::desc::{V_TYPE_NOT_BUFFER, V_UNMAPPED_WORD3, V_WORDS_UNMAPPED, Vsharp};
    // RDNA2 ISA Table 37: TYPE is bits 127:126 and must be zero for a buffer.
    // The reserved bit mask is shared with Vsharp::unmapped_field.
    let watch = watch.predicate("Vsharp::unmapped_field");
    let ty = word.map_or_else(|| {
        let pass_bits = (0..4).filter(|ty| Vsharp::buffer_type_valid(ty << 30))
            .fold(0, |bits, ty| bits | (1 << ty));
        Outcome::Finite { encodings: 4, pass_bits }
    }, |word| Outcome::Exact(Vsharp::buffer_type_valid(word)));
    watch.record(R::BufferType, 0, ty, word.map(|w| u64::from(w >> 30)), Some(V_TYPE_NOT_BUFFER));
    let bits = word.map_or(Outcome::MaskEqual { mask: V_UNMAPPED_WORD3, expected: 0 }, |word| Outcome::Exact(Vsharp::buffer_bits_valid(word)));
    watch.record(R::BufferBits, 0, bits, word.map(|w| u64::from(w & V_UNMAPPED_WORD3)), Some(V_WORDS_UNMAPPED));
}

pub(super) fn observe_vsharp_format(word: Option<u32>, watch: impl super::issue::allwhy::what_if::wifrange::Watch) {
    use super::issue::allwhy::what_if::{Outcome, wifrange::RangeRule as R};
    // RDNA2 ISA Tables 37 and 47. Format is seven bits in V#, independent
    // of the shader's component mask and the Vulkan format feature offer.
    let watch = watch.predicate("fmtbuf::native_format");
    // (FORMAT 0 is an unbound resource: the texel route binds the null slot for it, `texel_view`; it is not a format to map.)
    let mapped = |format| format == 0 || native_format(format).is_some();
    if let Some(word) = word {
        let format = ((word >> 12) & 0x7f) as u16;
        watch.record(R::BufferFormat, 0, Outcome::Exact(mapped(format)), Some(format.into()), Some(refusal::FORMAT_UNSUPPORTED));
    } else {
        for base in [0u16, 64] {
            let pass_bits = (0..64).filter(|&i| mapped(base + i)).fold(0, |bits, i| bits | (1 << i));
            // Operand is the base of the encoded-domain block.
            watch.record(R::BufferFormat, (base / 64) as u8, Outcome::Finite { encodings: 64, pass_bits }, Some(base.into()), Some(refusal::FORMAT_UNSUPPORTED));
        }
    }
}

pub(super) fn observe_vsharp_oob(records: Option<u32>, word: Option<u32>, watch: impl super::issue::allwhy::what_if::wifrange::Watch) {
    use super::issue::allwhy::what_if::{Outcome, wifrange::RangeRule as R};
    use crate::gpu::desc::Vsharp;
    // RDNA2 ISA Table 35: OOB_SELECT 1/2 permit unbounded offsets once
    // NUM_RECORDS is nonzero. This describes the V# itself. A particular
    // shader may still supply an independent finite range.
    let watch = watch.predicate("Vsharp::isa_byte_extent_bounded");
    let select = word.map(|w| ((w >> 28) & 3) as u8);
    let outcome = match (records, select) {
        (Some(count), Some(sel)) => Outcome::Exact(Vsharp::isa_byte_extent_bounded(count, sel)),
        (Some(count), None) => Outcome::Finite { encodings: 4,
            pass_bits: (0..4).filter(|&sel| Vsharp::isa_byte_extent_bounded(count, sel)).fold(0, |bits, sel| bits | (1 << sel)),
        },
        (_, Some(0 | 3)) => Outcome::Exact(true),
        (None, Some(_)) => Outcome::Interval { pass_through: 0 },
        (None, None) => Outcome::DescriptorDomain(super::issue::allwhy::what_if::DescriptorDomain::BufferExtent),
    };
    watch.record(R::BufferOob, 0, outcome, select.map(u64::from), None);
}

/// How a V#'s texel accesses reach memory (`texel_view`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TexelBind {
    /// A texel buffer view of the V#'s range (`bytes` from the view's start) in this Vulkan format.
    View { format: vk::Format, range: u64 },
    /// No view: the card offers no texel buffer of the V#'s format for the use, so the shader reads and writes the V#'s range as a raw
    /// buffer by device address with the format's own unpack and pack (`rdna::translate::fmtplan::raw_word`); the layout field.
    Raw {
        layout: u32,
        /// The named refusal the stage gets where it cannot read by device address (no address block): why the card's own view could not
        /// serve the access (`texel_view`).
        view_refusal: &'static str,
    },
}

/// The texel buffer view a V# gives the accesses of a resource: its Vulkan format and the view's range in bytes (the whole elements
/// of the V#'s range). Refused by name before any view is made (`texel_binding`, the format mapping, the class the code uses the value
/// as against the V#'s format's (`Any`: the V#'s own, returned), the device's format features for a sampled or a storage texel buffer). `mine`: the resource's
/// accesses; `stride`, `len`, `offset`: the V#'s stride and range and the range's offset in its device buffer. The draw and the
/// dispatch both make their views here.
///
/// A format the device does not offer for the use (`supports`: the format's buffer features hold the sampled or storage texel buffer
/// bit, and with no maintenance5 both) is not refused when the translator can meet it as a raw buffer (`TexelBind::Raw`): the
/// native route for a typed element a card's texel units lack, read as the format's dwords and converted by the format's own
/// rule. A load or a store of any format whose components are 8, 16 or 32 bits of one size or whose layout is a packed one
/// (`fmtplan::raw_word_of`; a store of a scaled one is always raw, whatever the device offers: its float to integer conversion is the
/// ISA's own, `mem::raw_encode`). The formats the device offers keep their view.
/// Any other format is `buffer_format_unsupported`.
#[allow(clippy::too_many_arguments)]
pub fn texel_view(
    l: &Limits, supports: &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool, v: &crate::gpu::desc::Vsharp, mine: &[&rdna::translate::fmtplan::TexelAccess],
    class: NumClass, storage: bool, stride: u32, len: u64, offset: u64,
) -> Result<(TexelBind, NumClass, TexelInfo), &'static str> {
    texel_view_with(l, supports, v, mine, class, storage, stride, len, offset, |_| {})
}

#[derive(Clone, Copy)]
pub(super) struct TexelViewChecks {
    pub(super) has_format_feature: bool,
    pub(super) aligned: bool,
    pub(super) fits: Option<bool>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn texel_view_with(
    l: &Limits, supports: &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool, v: &crate::gpu::desc::Vsharp, mine: &[&rdna::translate::fmtplan::TexelAccess],
    class: NumClass, storage: bool, stride: u32, len: u64, offset: u64, observe: impl FnOnce(TexelViewChecks),
) -> Result<(TexelBind, NumClass, TexelInfo), &'static str> {
    texel_view_observed::<false>(l, supports, v, mine, class, storage, stride, len, offset, observe, (), None)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn texel_view_with_watch(
    l: &Limits, supports: &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool, v: &crate::gpu::desc::Vsharp,
    mine: &[&rdna::translate::fmtplan::TexelAccess], class: NumClass, storage: bool, stride: u32, len: u64, offset: u64,
    watch: impl super::issue::allwhy::what_if::wifrange::Watch,
) -> Result<(TexelBind, NumClass, TexelInfo), &'static str> {
    texel_view_with_watch_and_observe(l, supports, v, mine, class, storage, stride, len, offset, watch, |_| {})
}

#[allow(clippy::too_many_arguments)]
pub(super) fn texel_view_with_watch_and_observe(
    l: &Limits, supports: &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool, v: &crate::gpu::desc::Vsharp,
    mine: &[&rdna::translate::fmtplan::TexelAccess], class: NumClass, storage: bool, stride: u32, len: u64, offset: u64,
    watch: impl super::issue::allwhy::what_if::wifrange::Watch, observe: impl FnOnce(TexelViewChecks),
) -> Result<(TexelBind, NumClass, TexelInfo), &'static str> {
    super::issue::allwhy::what_if::wifrange::evaluate_range!(
        watch, "fmtbuf.rs::texel_view_with_watch", "binding.texel.format_offer",
        "the mapped buffer format, effective Vulkan usage and the command's placed view",
        texel_view_evaluated, l, supports, v, mine, class, storage, stride, len, offset, observe, watch)
}

type NativeTexelTrace<'a> = super::issue::allwhy::what_if::wifcomp::Trace<'a, false, true>;

/// Same binding as texel_view, with exact device and binding observations
/// admitted only by the caller holding the untainted dispatch context.
#[allow(clippy::too_many_arguments)]
pub(super) fn texel_view_sealed(
    l: &Limits, supports: &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool, v: &crate::gpu::desc::Vsharp,
    mine: &[&rdna::translate::fmtplan::TexelAccess], class: NumClass, storage: bool, stride: u32, len: u64, offset: u64,
    trace: &mut NativeTexelTrace<'_>, observe: impl FnOnce(TexelViewChecks),
) -> Result<(TexelBind, NumClass, TexelInfo), &'static str> {
    texel_view_sealed_watched(l, supports, v, mine, class, storage, stride, len, offset, (), trace, observe)
}

pub(super) fn texel_view_sealed_watched(
    l: &Limits, supports: &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool, v: &crate::gpu::desc::Vsharp,
    mine: &[&rdna::translate::fmtplan::TexelAccess], class: NumClass, storage: bool, stride: u32, len: u64, offset: u64,
    watch: impl super::issue::allwhy::what_if::wifrange::Watch,
    trace: &mut NativeTexelTrace<'_>, observe: impl FnOnce(TexelViewChecks),
) -> Result<(TexelBind, NumClass, TexelInfo), &'static str> {
    watch.seal_range_call("fmtbuf.rs::texel_view_with_watch", "binding.texel.format_offer",
        "the mapped buffer format, effective Vulkan usage and the command's placed view", |context| {
            if let Some((batch, input)) = context {
                let mut evaluation = super::issue::allwhy::what_if::wifrange::command_evaluation(batch, input);
                texel_view_evaluated_with::<true, _>(l, supports, v, mine, class, storage, stride, len, offset,
                    observe, watch, Some(trace), &mut evaluation)
            } else {
                texel_view_observed::<true>(l, supports, v, mine, class, storage, stride, len, offset, observe, watch, Some(trace))
            }
        })
}

#[allow(clippy::too_many_arguments)]
fn texel_view_observed<const SEALED: bool>(
    l: &Limits, supports: &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool, v: &crate::gpu::desc::Vsharp,
    mine: &[&rdna::translate::fmtplan::TexelAccess], class: NumClass, storage: bool, stride: u32, len: u64, offset: u64,
    observe: impl FnOnce(TexelViewChecks), watch: impl super::issue::allwhy::what_if::wifrange::Watch,
    mut trace: Option<&mut NativeTexelTrace<'_>>,
) -> Result<(TexelBind, NumClass, TexelInfo), &'static str> {
    texel_view_evaluated_with::<SEALED, _>(l, supports, v, mine, class, storage, stride, len, offset, observe, watch,
        trace, &mut rdna::seal::Evaluation::off())
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn texel_view_evaluated<P: rdna::seal::EvaluationPolicy>(
    l: &Limits, supports: &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool, v: &crate::gpu::desc::Vsharp,
    mine: &[&rdna::translate::fmtplan::TexelAccess], class: NumClass, storage: bool, stride: u32, len: u64, offset: u64,
    observe: impl FnOnce(TexelViewChecks), watch: impl super::issue::allwhy::what_if::wifrange::Watch,
    evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<(TexelBind, NumClass, TexelInfo), &'static str> {
    texel_view_evaluated_with::<false, P>(l, supports, v, mine, class, storage, stride, len, offset, observe, watch, None, evaluation)
}

#[inline(always)]
fn texel_view_evaluated_with<const SEALED: bool, P: rdna::seal::EvaluationPolicy>(
    l: &Limits, supports: &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool, v: &crate::gpu::desc::Vsharp,
    mine: &[&rdna::translate::fmtplan::TexelAccess], class: NumClass, storage: bool, stride: u32, len: u64, offset: u64,
    observe: impl FnOnce(TexelViewChecks), watch: impl super::issue::allwhy::what_if::wifrange::Watch,
    trace: Option<&mut NativeTexelTrace<'_>>, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<(TexelBind, NumClass, TexelInfo), &'static str> {
    let result = decide_texel_view::<SEALED, P>(l, supports, v, mine, class, storage, stride, len, offset, observe, watch, trace, evaluation);
    rdna::consume_decision!(P, evaluation, "range.texel_view.use", result)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn decide_texel_view<const SEALED: bool, P: rdna::seal::EvaluationPolicy>(
    l: &Limits, supports: &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool, v: &crate::gpu::desc::Vsharp,
    mine: &[&rdna::translate::fmtplan::TexelAccess], class: NumClass, storage: bool, stride: u32, len: u64, offset: u64,
    observe: impl FnOnce(TexelViewChecks), watch: impl super::issue::allwhy::what_if::wifrange::Watch,
    mut trace: Option<&mut NativeTexelTrace<'_>>,
    evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<(TexelBind, NumClass, TexelInfo), &'static str> {
    use super::issue::allwhy::what_if::{Outcome, wifrange::RangeRule as R};
    // A swizzled V# has no view: a texel buffer view is a run of elements of the V#'s linear range. Its accesses take the raw route by device address,
    // which computes the swizzled address of each dword of the element (`mem::raw_texel_position`).
    v_sharp_fields(v)?;
    // DST_SEL 2 and 3 read as the constant 1 (`dst_sel_2_3_read_one`); a V# built field by field gets the same rule as a decoded one.
    let mut effective = *v;
    effective.dst_sel = crate::gpu::desc::effective_dst_sel(v.dst_sel);
    let v = &effective;
    let sw = swizzled(v);
    // FORMAT 0 (INVALID) is an unbound resource (RDNA2 ISA 8.1.4, under Table 31: "that format has specific meaning (unbound resource), and for
    // that case the data format is not replaced by the instruction's implied data format"; 8.1.8: "A resource set to all zeros acts as an unbound
    // texture or buffer (return 0,0,0,0)"): the V# holds no records (`Vsharp::decode_bound`), every access is out of range, a load reads 0 (1 for a
    // SEL_1 component, Table 35 note 1) and a store is dropped. Vulkan robustness2 `nullDescriptor` is that result (a null texel buffer view
    // reads zero and discards writes): the table's null slot, bound with the empty range, as a V# of no whole element is. The view is made of
    // the 32-bit four-component format of the class the code asks (the shader's variable), which only types the null slot.
    let unbound = v.unbound();
    let own = mine.iter().find_map(|t| t.own_format);
    let used = mine.iter().map(|t| t.comps).max().unwrap_or(4);
    // An MTBUF access has the identity DST_SEL (Table 31) and an access that takes the V#'s has the V#'s. One view serves both only when
    // they read the one Vulkan format: the view is then the plain format and the V#'s swizzle is a word the loads without a format of
    // their own apply (`mem::texel_access`: an access with its own format applies none), never the BGRA twin, which would swap the
    // channels of the MTBUF access too. Any other mix of formats and a non-identity DST_SEL has no one view.
    let all_own = mine.iter().all(|t| t.own_format.is_some());
    let mixed = own.is_some() && !all_own;
    let unified = if unbound { unbound_format(class) } else { own.unwrap_or(u16::from(v.format)) };
    // A store gathers all four channels of the element by the V#'s DST_SEL (`store_sources`), whatever number of components its instruction
    // supplies (a channel it does not supply is 0 unless DST_SEL names a constant for it): the word is made for the four positions.
    let store_by_v = mine.iter().any(|t| t.store && t.own_format.is_none());
    let used_by_v = if store_by_v { 4 } else { used };
    let m = if unbound {
        map_used(unified, if all_own { IDENTITY } else { v.dst_sel }, used)?
    } else if mixed && (v.dst_sel & 0xFFF) != IDENTITY {
        if mine.iter().filter_map(|t| t.own_format).any(|f| vulkan(f) != vulkan(u16::from(v.format)) || (vulkan(f).is_none() && f != u16::from(v.format))) {
            return Err(refusal::SWIZZLE_UNSUPPORTED);
        }
        let by_v = map_used_watched(u16::from(v.format), v.dst_sel, used_by_v, watch)?;
        let plain = map_used_watched(u16::from(v.format), IDENTITY, used_by_v, watch)?;
        let word = if by_v.twin { (v.dst_sel ^ IDENTITY) & 0xFFF } else { by_v.swizzle };
        Mapped { swizzle: word, ..plain }
    } else {
        map_used_watched(unified, if all_own { IDENTITY } else { v.dst_sel }, used_by_v, watch)?
    };
    let m = if all_own || mine.iter().any(|t| t.store) { m } else { m.for_load(v.dst_sel, used) };
    if unbound {
        // A null resource has no format, so a load of no class of its own cannot say whether its constant 1 is 1.0 or 1 (a class the code
        // names decides it): the one case left named.
        if class == NumClass::Any && !all_own && (0..u32::from(used.min(4))).any(|i| (v.dst_sel >> (3 * i)) & 7 == 1) {
            return Err(refusal::TEXEL_CLASS_MISMATCH);
        }
        // (A store is dropped whatever the swizzle: it keeps none.)
        let swizzle = if mine.iter().any(|t| t.store) { 0 } else { m.swizzle };
        let info = TexelInfo { stride: m.bytes, index_scale: 0, count: 0, bound: 0, swizzle, lead: 0, back: 0 };
        return Ok((TexelBind::View { format: m.format, range: 0 }, m.class, info));
    }
    // A store takes the V#'s DST_SEL as the loads do (the translated store's gather, `rdna::translate` `store_sources`; best evidence, G391,
    // named there): every DST_SEL value is served, each shape (a component the format has selecting a constant, a permutation of the format's own
    // channels other than the BGRA twin, a selector for a component past the format) as the one gather says. The word is the loads' word of the
    // bind block; a resource whose word-taking accesses are all stores and whose in-format positions select themselves has no word to give (the
    // unit writes what the store gives), which keeps the store of such a resource (the ISA's identity X000, XY00, XYZ0, or constants past the
    // format) as it was.
    let loads_by_v = mine.iter().any(|t| !t.store && t.own_format.is_none());
    let m = if store_by_v && !loads_by_v && !m.twin && store_dst_sel_is_identity(crate::gpu::desc::effective_dst_sel(v.dst_sel), m.comps) {
        Mapped { swizzle: 0, ..m }
    } else {
        m
    };
    // What a texel buffer view of the card cannot serve, each by the rule that says so (Vulkan, "Buffer Views" and "Format features"):
    // * the value's class: a view's format has one numeric type and the shader's image variable one sampled type that must match it
    //   (`NumClass::Any`: the code says no one class, the V#'s own format's is the view's). A load or store whose code uses the value as
    //   another class than the format's is exact by the bits the ISA's format conversion makes, which the raw route moves untyped;
    // * the format's buffer features for the use (`supports`);
    // * the view's element count, `maxTexelBufferElements`, and its offset, a multiple of the device's alignment (`view_lead`: a whole number of
    //   elements before the V#'s range reach one inside the buffer).
    // Each is `buffer_format_unsupported`, `texel_class_mismatch`, `texel_range_over_limit` or `texel_offset_alignment` for a format the
    // raw route does not cover; where it covers the format the access is the raw one (`TexelBind::Raw`), which has no view and so none of
    // these four limits (the view's route is chosen per resource, in the bind word, as the unchecked bit is: no variant of the program).
    let want = if storage { vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER } else { vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER };
    let class_mismatch = class != NumClass::Any && m.class != class;
    // (A format with no Vulkan texel format, `native_format`: no device offers it, the raw side is the only one.)
    let offered = if m.format == vk::Format::UNDEFINED {
        false
    } else if SEALED && !sw && !class_mismatch
        && let Some(mut evaluation) = trace.as_deref_mut().and_then(|trace| trace.native_evaluation(TEXEL_FEATURE, "texel buffer format offer"))
    {
        texel_offer_with(supports, m.format, want, &mut evaluation)
    } else {
        texel_offer_with(supports, m.format, want, &mut rdna::seal::Evaluation::off())
    };
    let unsupported = !texel_usage_offered(|| offered, evaluation);
    let view_len_elements = len / u64::from(m.bytes).max(1);
    // VUID-VkBufferViewCreateInfo-buffer-02750 and 02751: "offset must be a
    // multiple of the effective alignment requirement" for storage or uniform
    // texel use. view_lead applies the corresponding reported alignment.
    let lead = texel_view_lead(|| {
        if SEALED && !sw && !class_mismatch && !unsupported
        && let Some(mut evaluation) = trace.as_deref_mut().and_then(|trace| trace.native_evaluation(TEXEL_ALIGNMENT, "texel buffer offset"))
    {
        view_lead_with(l, storage, m.bytes, offset, &mut evaluation)
    } else {
        view_lead(l, storage, m.bytes, offset)
        }
    }, evaluation);
    // VUID-VkBufferViewCreateInfo-range-00930: the number of texel buffer
    // elements "must be less than or equal to ... maxTexelBufferElements".
    let fits = lead.map(|lead| {
        texel_elements_fit(|| {
        if SEALED && !sw && !class_mismatch && !unsupported
            && let Some(mut evaluation) = trace.as_deref_mut().and_then(|trace| trace.native_evaluation(TEXEL_EXTENT, "texel buffer element count"))
        {
            texel_extent_with(view_len_elements, lead, l.max_texel_elements, &mut evaluation)
        } else {
            texel_extent_with(view_len_elements, lead, l.max_texel_elements, &mut rdna::seal::Evaluation::off())
        }
        }, evaluation)
    });
    observe(TexelViewChecks {
        has_format_feature: !unsupported,
        aligned: lead.is_some(),
        fits,
    });
    let over_limit = fits == Some(false);
    let unaligned = lead.is_none();
    #[cfg(test)]
    {
        descriptor_branch!(TexelOffer, !unsupported);
        descriptor_branch!(TexelAlign, !unaligned);
        if !unaligned { descriptor_branch!(TexelLimit, !over_limit); }
    }
    if watch.enabled() {
        let watch = watch.predicate("fmtbuf::texel_view_with_watch");
        watch.record(R::TexelOffer, 0, Outcome::Selector { taken: !unsupported, route: "device_offers_texel_view_format" }, Some(u64::from(unified)), None);
        watch.record(R::TexelAlign, 0, Outcome::Selector { taken: !unaligned, route: "offset_has_aligned_texel_view" }, Some(offset), None);
        if let Some(lead) = lead {
            watch.record(R::TexelLimit, 0, Outcome::Selector { taken: !over_limit, route: "device_accepts_texel_view_length" }, Some(view_len_elements), None);
            let offered = u64::from(l.max_texel_elements);
            watch.record(R::TexelLimit, 1, Outcome::UnsignedWindow {
                lo: u64::from(lead > offered), hi: offered.saturating_sub(lead),
                max: u64::MAX / u64::from(m.bytes).max(1),
            }, Some(lead), Some("texel_length_in_elements_under_fixed_prefix"));
        } else {
            watch.record(R::TexelLimit, 0, Outcome::NotApplicable("no_aligned_texel_view_offset"), None, None);
        }
        // A whole-element prefix k is usable iff it reaches an aligned
        // offset without crossing zero. Residues repeat every alignment.
        watch.record(R::TexelAlign, 1, Outcome::DescriptorDomain(
            super::issue::allwhy::what_if::DescriptorDomain::TexelAlignment {
                element: m.bytes.max(1), alignment: view_alignment(l, storage, m.bytes),
            }), Some(offset), None);
    }
    // A view's elements are `m.bytes` apart from the view's start: a stride or a constant offset that is not a whole number of elements puts
    // the element the ISA's address math names (`stride * index + offset`, bytes: RDNA 2 ISA 8.1, Table 37 "Stride", Table 34, the linear
    // layout "else linear (stride * index + offset)") between two of the view's.
    let stride_split = stride != 0 && stride % m.bytes != 0;
    let dynamic = mine.iter().any(|t| t.dynamic);
    let offset_split = dynamic || mine.iter().any(|t| t.offset % m.bytes != 0);
    // A store of a scaled format has no card conversion Vulkan defines (a scaled format is an integer converted to a float, nothing is said of
    // the way back): where the format has a raw layout the store is the raw route's, whatever the device offers (`mem::raw_encode`); a stage
    // that cannot read by device address names the card's view as not serving it (`buffer_format_unsupported`).
    let scaled_store = mine.iter().any(|t| t.store) && rdna::translate::fmtplan::raw_word_of(unified).is_some_and(|(_, kind)| raw_kind_is_scaled(kind));
    let view_refusal = if sw {
        Some(refusal::SWIZZLED_ADDRESSING)
    } else if class_mismatch {
        Some(refusal::TEXEL_CLASS_MISMATCH)
    } else if unsupported {
        Some(refusal::FORMAT_UNSUPPORTED)
    } else if over_limit {
        Some(refusal::TEXEL_RANGE_OVER_LIMIT)
    } else if unaligned {
        Some(refusal::TEXEL_OFFSET_ALIGNMENT)
    } else if stride_split {
        Some(refusal::TEXEL_STRIDE_NOT_ELEMENT)
    } else if offset_split {
        Some(refusal::TEXEL_OFFSET_NOT_ELEMENT)
    } else if scaled_store {
        Some(refusal::FORMAT_UNSUPPORTED)
    } else {
        None
    };
    let raw = match view_refusal {
        None => None,
        Some(why) => match rdna::translate::fmtplan::raw_word_of(unified) {
            Some((layout, kind)) => {
                let _ = kind;
                Some((layout, why))
            }
            // (No layout the translator unpacks: the view's own refusal stands, the class first as it always was.)
            None if sw => return Err(refusal::SWIZZLED_ADDRESSING),
            None if class_mismatch => return Err(refusal::TEXEL_CLASS_MISMATCH),
            None if unsupported => return Err(refusal::FORMAT_UNSUPPORTED),
            // A view over a limit of a format the raw route lacks keeps `texel_binding_as`'s own refusal below.
            None => None,
        },
    };
    if watch.enabled() {
        let route = if raw.is_some() { "raw_texel_buffer" } else { "texel_buffer_view" };
        watch.route(R::TexelRoute, true, route);
    }
    // (A byte offset with a register part has no view to be shown in: a format with no raw layout keeps the name.)
    if raw.is_none() && dynamic {
        return Err(refusal::TEXEL_OFFSET_NOT_ELEMENT);
    }
    let bytes = u64::from(m.bytes);
    // (An element smaller than a dword is read as part of its dword by the raw route: the range holds whole dwords, or the last one is cut. So
    // is an element that a stride or a constant offset puts at a byte that is not a dword boundary: its last dword is the range's last, cut.)
    let dword_aligned = m.bytes % 4 == 0 && (stride == 0 || stride % 4 == 0) && mine.iter().all(|t| t.offset % 4 == 0 && !t.dynamic);
    if raw.is_some() && !dword_aligned && len % 4 != 0 {
        return Err(refusal::TEXEL_RAW_RANGE_NOT_DWORD);
    }
    let range = len / bytes * bytes;
    // A range that holds no whole element has no view to make: every access of it is out of range (RDNA 2 ISA, Tables 33 and 35: a load
    // reads 0, 1 where DST_SEL is SEL_1; a store is dropped), which is what the table's null slot gives (Vulkan robustness2
    // `nullDescriptor`: reads return zero, writes are discarded; the shader's count word is 0). The caller binds that slot (`range` 0).
    // The raw route has no null slot: its empty range is named.
    if range == 0 {
        if raw.is_some() {
            return Err(refusal::TEXEL_RANGE_EMPTY);
        }
        let info = TexelInfo { stride: m.bytes, index_scale: if stride == 0 { 0 } else { stride / m.bytes }, count: 0, bound: 0, swizzle: m.swizzle, lead: 0, back: 0 };
        return Ok((TexelBind::View { format: m.format, range: 0 }, m.class, info));
    }
    let offsets: Vec<u32> = mine.iter().map(|t| t.offset).collect();
    let stored = mine.iter().filter(|t| t.store).map(|t| t.comps).min();
    let lead = texel_binding_as(l, storage, &m, stride, offset, len, &offsets, stored, raw.is_some())?;
    // The view starts `lead` elements before the V#'s range when the V#'s offset is not one a view may have (`view_lead`).
    let back = lead * bytes;
    // What the shader's bind block says of the resource: the element's size, the count of valid elements (the V#'s records, each
    // `index_scale` elements long; NUM_RECORDS in bytes for stride 0, RDNA 2 ISA Table 33), the index scale (0 for a V# of stride 0:
    // no index term in the address) and the elements before the range.
    // (An unchecked V# whose select checks the index (1) counts the records its NumRecords says: an index past them is out of range on the
    // console, reads 0 and is no hole, `Vsharp::index_limit`; the elements the view holds are `bound`, which the V#'s offset may reach past
    // those records, as the console does.)
    // (An unchecked V#'s run ends where the last access reaches, which may be inside a record: that record's index passes the V#'s own check,
    // so the records are counted up, `bound` below is what ends the access.)
    let records_in = |n: u64| if v.unchecked() { n.min(u64::from(v.index_limit())) } else { n };
    let records = if v.unchecked() { len.div_ceil(u64::from(stride).max(1)) } else { len / u64::from(stride).max(1) };
    let (index_scale, count) = if stride == 0 { (0, len / bytes) } else { (stride / m.bytes, records_in(records) * u64::from(stride / m.bytes)) };
    let bound = if v.unchecked() { (range / bytes).min(u64::from(u32::MAX)) as u32 } else { 0 };
    // (A raw route applies the swizzle the unit's own BGRA twin format would have: the data is in the V#'s own component order.)
    let swizzle = if raw.is_some() && m.twin { (crate::gpu::desc::effective_dst_sel(v.dst_sel) ^ IDENTITY) & 0xFFF } else { m.swizzle };
    if raw.is_some() {
        // The raw route's info block is the byte-position one (`TexelInfo`, `raw_texel_info`): what the shader's `stride * index + offset`
        // and its all-or-nothing end check need, whatever the stride and offset are to the element.
        let held = if v.unchecked() || stride == 0 { len } else { (records * u64::from(stride)).min(len) };
        // (A swizzled V#'s range is the swizzled bytes, not records of the stride: its index check is the V#'s own.)
        let count = if sw { u64::from(v.index_limit()) } else if stride == 0 { u64::from(u32::MAX) } else { records_in(records) };
        let info = raw_texel_info(stride, count, held, m.bytes, swizzle);
        let Some((layout, view_refusal)) = raw else { unreachable!() };
        return Ok((TexelBind::Raw { layout, view_refusal }, m.class, info));
    }
    let info = TexelInfo { stride: m.bytes, index_scale, count: count.min(u64::from(u32::MAX)) as u32, bound, swizzle, lead: lead as u32, back };
    let bytes = range.checked_add(back).ok_or(refusal::TEXEL_RANGE_OVER_LIMIT)?;
    let bind = TexelBind::View { format: m.format, range: bytes };
    Ok((bind, m.class, info))
}

#[inline(always)]
fn texel_usage_offered<P: rdna::seal::EvaluationPolicy>(
    offered: impl FnOnce() -> bool,
    evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> bool {
    if offered() {
        rdna::decide!(P, evaluation, "range.texel_view.offer.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.texel_view.offer.refuse", false)
    }
}

#[inline(always)]
fn texel_view_lead<P: rdna::seal::EvaluationPolicy>(
    lead: impl FnOnce() -> Option<u64>, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Option<u64> {
    match lead() {
        Some(lead) => rdna::decide!(P, evaluation, "range.texel_view.align.accept", Some(lead)),
        None => rdna::decide!(P, evaluation, "range.texel_view.align.refuse", None),
    }
}

#[inline(always)]
fn texel_elements_fit<P: rdna::seal::EvaluationPolicy>(
    fit: impl FnOnce() -> bool, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> bool {
    if fit() {
        rdna::decide!(P, evaluation, "range.texel_view.limit.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.texel_view.limit.refuse", false)
    }
}

const fn texel_row(check: &'static str, prerequisite: &'static str) -> rdna::seal::RowKey<'static> {
    rdna::seal::RowKey { family: "wifcomp", owner: "fmtbuf.rs::texel_view_with", check, part: "0", prerequisite }
}

const TEXEL_FEATURE: rdna::seal::RowKey<'static> =
    texel_row("dispatch.device.texel_feature", "texel view format is mapped");
const TEXEL_ALIGNMENT: rdna::seal::RowKey<'static> =
    texel_row("dispatch.device.texel_alignment", "texel view format and buffer offset known");
const TEXEL_EXTENT: rdna::seal::RowKey<'static> =
    texel_row("dispatch.device.texel_extent", "aligned texel view interval and format known");

#[inline(always)]
fn texel_offer_with<P: rdna::seal::EvaluationPolicy>(
    supports: &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool, format: vk::Format,
    use_feature: vk::FormatFeatureFlags, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> bool {
    let result = decide_texel_offer(supports, format, use_feature, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.texel.offer.use", result)
}

#[inline(always)]
fn decide_texel_offer<P: rdna::seal::EvaluationPolicy>(
    supports: &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool, format: vk::Format,
    use_feature: vk::FormatFeatureFlags, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> bool {
    if supports(format, use_feature) {
        return rdna::decide!(P, evaluation, "wifcomp.texel.offer.available", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.texel.offer.missing", false)
}

#[inline(always)]
fn texel_extent_with<P: rdna::seal::EvaluationPolicy>(
    length: u64, lead: u64, max_elements: u32, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> bool {
    let result = decide_texel_extent(length, lead, max_elements, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.texel.extent.use", result)
}

#[inline(always)]
fn decide_texel_extent<P: rdna::seal::EvaluationPolicy>(
    length: u64, lead: u64, max_elements: u32, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> bool {
    let Some(total) = length.checked_add(lead) else {
        return rdna::decide!(P, evaluation, "wifcomp.texel.extent.overflow", false);
    };
    if total <= u64::from(max_elements) {
        return rdna::decide!(P, evaluation, "wifcomp.texel.extent.fits", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.texel.extent.above_limit", false)
}

#[cfg(test)]
#[path = "fixcompa_fmtbuf_witnesses.rs"]
pub(crate) mod fixcompa_fmtbuf_witnesses;

/// A vertex attribute resource the card's vertex input unit cannot serve, read as a raw buffer by device address (vertex pulling): the
/// layout field of the format (`fmtplan::raw_word_of`, which every load of the resource must share: one bind word per resource) and the
/// byte-position info block (`raw_texel_info`) of the V#'s range `len` bytes at `offset` in its buffer. It is `texel_view` with the card's
/// view refused, so the one rule (the range, the stride, the swizzle word, the checks of a raw range) serves a load whose index register
/// is the id and whose offset is the instruction's own. Refused by the name of the rule that stops it: a format with no raw layout, loads
/// of one V# whose layouts differ (`buffer_format_unsupported`), a range that is empty or not whole dwords, a base that is not a multiple of 4.
pub fn raw_attribute(l: &Limits, v: &crate::gpu::desc::Vsharp, attrs: &[&rdna::translate::fmtplan::AttrFetch], stride: u32, len: u64, offset: u64) -> Result<(u32, TexelInfo), &'static str> {
    use rdna::translate::fmtplan::{raw_word_of, TexelAccess};
    let mut layout = None;
    for a in attrs {
        let (this, _) = raw_word_of(a.own_format.unwrap_or(u16::from(v.format))).ok_or(refusal::FORMAT_UNSUPPORTED)?;
        if *layout.get_or_insert(this) != this {
            return Err(refusal::FORMAT_UNSUPPORTED);
        }
    }
    let rows: Vec<TexelAccess> = attrs
        .iter()
        .map(|a| TexelAccess { pc: a.pc, res: a.res, store: false, class: NumClass::Any, comps: a.comps, idxen: true, offset: a.offset, dynamic: false, own_format: a.own_format })
        .collect();
    let mine: Vec<&TexelAccess> = rows.iter().collect();
    // (No view: the card's buffer features are not asked, so the raw side is the one the rule returns.)
    match texel_view(l, &|_, _| false, v, &mine, NumClass::Any, false, stride, len, offset)? {
        (TexelBind::Raw { layout, .. }, _, info) => Ok((layout, info)),
        (TexelBind::View { .. }, ..) => Err(refusal::FORMAT_UNSUPPORTED),
    }
}

/// The info block of a raw texel buffer (`TexelBind::Raw`): the four words the stage writes are `[bound, stride, count, index_scale]` of
/// `TexelInfo`, and for a raw buffer they are the byte-position words `mem::raw_texel_position` reads (the view's element words have no
/// meaning to the raw side): `bound` the bytes the range holds (an element is in when its last byte is below it: the ISA's "all or
/// nothing", Table 35 note 3), `stride` the V#'s own stride in bytes (0: no index term in the address), `count` the records the V#'s own
/// index check lets an index reach (`u32::MAX` for stride 0), `index_scale` the element's bytes.
pub fn raw_texel_info(stride: u32, records: u64, held: u64, element: u32, swizzle: u16) -> TexelInfo {
    let cap = |n: u64| n.min(u64::from(u32::MAX)) as u32;
    TexelInfo { stride, index_scale: element, count: cap(records), bound: cap(held), swizzle, lead: 0, back: 0 }
}

/// The stride and index scale words of a texel buffer resource's info block (`texel_access` reads them). For a raw buffer the words mean
/// something else: see `raw_texel_info`.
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

/// Dword 1 of the bind block of a raw texel buffer resource (`TexelBind::Raw`): the `FMT_RAW` bit, the swizzle word and the layout field
/// (`rdna::translate::fmtplan::raw_word`) from `FMT_RAW_SHIFT` up, and `FMT_UNCHECKED` (bit 30, above the layout field) for a V# that does
/// not check the byte offset: the raw access names a lane outside the range as the view's does.
pub fn bind_word_raw(class_word: Option<u32>, swizzle: u16, layout: u32, unchecked: bool) -> u32 {
    debug_assert!(layout >> (30 - rdna::translate::FMT_RAW_SHIFT) == 0, "the raw layout field reaches bit 30");
    class_word.unwrap_or(0) | rdna::translate::FMT_RAW | u32::from(swizzle) << rdna::translate::FMT_SWIZZLE_SHIFT | layout << rdna::translate::FMT_RAW_SHIFT
        | if unchecked { rdna::translate::FMT_UNCHECKED } else { 0 }
}

/// Whether a number format is a scaled one (USCALED, SSCALED): the integer a component holds converted to a float on a load, the float
/// converted by the ISA's float to integer instruction and saturated to the component on a store (`mem::raw_encode`).
fn raw_kind_is_scaled(kind: rdna::translate::fmtplan::RawKind) -> bool {
    use rdna::translate::fmtplan::RawKind;
    matches!(kind, RawKind::Uscaled | RawKind::Sscaled)
}

/// Whether the raw layout word `layout` (`bind_word_raw`'s field, `fmtplan::raw_word`) is of a scaled number format: the census row
/// `texel_scaled_store_cvt_rule` counts each module that stores through such a resource (`images::name::TEXEL_SCALED_STORE_CVT_RULE`).
/// Cost: a shift and a compare, once per raw texel resource a draw or dispatch binds.
pub fn raw_is_scaled(layout: u32) -> bool {
    rdna::translate::fmtplan::RawKind::from_code(layout >> 4 & 7).is_some_and(raw_kind_is_scaled)
}

/// The swizzle word of a vertex stage's V# whose accesses are the attributes `mine` (`fmtplan::AttrFetch`), the number of
/// components the accesses that take the V#'s DST_SEL take at most (an MTBUF access has the identity), and the class word the
/// resource's bind block needs when an access is of `NumClass::Any` (the V#'s own format's class, which input the load reads).
/// `v` is the V#.
pub fn attribute_swizzle(v: &crate::gpu::desc::Vsharp, mine: &[&rdna::translate::fmtplan::AttrFetch]) -> Result<(u16, u8, Option<u32>), &'static str> {
    v_sharp_fields(v)?;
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
    /// A key logs once; a new key logs again; the repeats are counted and handed over once per frame; nothing is dropped.
    #[test]
    fn refusal_log_logs_a_key_once_and_counts_the_repeats() {
        let mut log = RefusalLog::default();
        assert!(log.note("a|1|0x688|4|load4".into(), "A"));
        assert!(!log.note("a|1|0x688|4|load4".into(), "A"));
        assert!(!log.note("a|1|0x688|4|load4".into(), "A"));
        assert!(log.note("a|1|0x688|8|load4".into(), "B"), "a new stride is a new key");
        assert!(log.note("b|1|0x688|4|load4".into(), "C"), "a new refusal name is a new key");
        assert_eq!(log.repeats(), vec![("A".to_string(), 2)]);
        assert!(log.repeats().is_empty(), "the counts start again");
        assert!(!log.note("a|1|0x688|4|load4".into(), "A"), "a key seen in an earlier frame is not logged again");
        assert_eq!(log.repeats(), vec![("A".to_string(), 1)]);
    }

    use super::*;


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
                                    // (The selects 2 and 3 read as 1, `dst_sel_2_3_read_one`: every select value maps.)
                                    assert!([x, y, z, w].iter().all(|s| *s < 8), "format {id} swizzle {dst:#x}");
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
                Ok(m) if m.format == vk::Format::UNDEFINED => {
                    // (The raw-only packed formats: their layout is `fmtplan::RawPacked`'s, checked with it.)
                    assert!(rdna::translate::fmtplan::raw_packed_of(id).is_some(), "format {id}");
                }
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
        // The selects 2 and 3 no text defines read as 1 (`dst_sel_2_3_read_one`).
        assert_eq!(map(62, rg(2, 7)), map(62, rg(1, 7)));
        assert_eq!(map(62, rg(6, 3)), map(62, rg(6, 1)));
        assert_ne!(map(62, rg(2, 7)).unwrap().swizzle, 0);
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
        // Not mapped: block, 3-component 8-bit data, the ids no source names.
        for id in [131, 132, 133, 169, 181, 78, 0, 127] {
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
        // The selects 2 and 3 read as 1 where a component the program takes has one, and are not seen where only an unused one does.
        assert_eq!(map_used(62, rg(2, 7), 2).map(|m| m.swizzle), Ok(0));
        assert_eq!(map_used(62, rg(6, 3), 3).map(|m| m.swizzle), Ok(0));
        assert_eq!(map_used(62, rg(2, 7), 3), map_used(62, rg(1, 7), 3));
        assert_eq!(map_used(62, rg(6, 3), 4), map_used(62, rg(6, 1), 4));
        assert_eq!(map_used(22, 4 | 2 << 3, 1).map(|m| m.swizzle), Ok(0));
        assert_eq!(map_used(22, 2 | 4 << 3, 1), map_used(22, 1 | 4 << 3, 1));
    }

    #[test]
    fn a_v_sharp_read_with_and_without_its_own_format_is_one_view_when_the_formats_agree() {
        use rdna::translate::fmtplan::TexelAccess;
        let access = |store: bool, own_format: Option<u16>| TexelAccess { pc: 0, res: 0, store, class: NumClass::Any, comps: 4, idxen: true, offset: 0, dynamic: false, own_format };
        let mut v = crate::gpu::desc::Vsharp::decode(&[0, 0, 0, 0]);
        v.format = 56;
        let supports = |_: vk::Format, _: vk::FormatFeatureFlags| true;
        let l = Limits::GUARANTEED;
        let view = |v: &crate::gpu::desc::Vsharp, mine: &[&TexelAccess]| texel_view(&l, &supports, v, mine, NumClass::Any, false, 4, 64, 0).map(|(b, _, i)| (if let TexelBind::View { format, .. } = b { format } else { vk::Format::UNDEFINED }, i.swizzle));
        let (own, plain, store) = (access(false, Some(56)), access(false, None), access(true, None));
        // The V#'s B, G, R, A is a word of the loads without a format of their own; the view is the plain format (the MTBUF load reads R, G, B, A).
        v.dst_sel = BGRA;
        assert_eq!(view(&v, &[&own, &plain]), Ok((vk::Format::R8G8B8A8_UNORM, BGRA ^ IDENTITY)));
        // Without the MTBUF access it is the BGRA twin and no word, as before.
        assert_eq!(view(&v, &[&plain]), Ok((vk::Format::B8G8R8A8_UNORM, 0)));
        // A store takes the V#'s word as the loads do (Table 31 gives the store-format DST_SEL as the resource's; the translated store gathers by it):
        // the MTBUF access of the resource has the identity whatever the word is, so the view is the plain format and the word is the store's.
        assert_eq!(view(&v, &[&own, &store]), Ok((vk::Format::R8G8B8A8_UNORM, BGRA ^ IDENTITY)));
        // The identity changes nothing; a format of its own that is not the V#'s has no one view with a swizzle.
        v.dst_sel = IDENTITY;
        assert_eq!(view(&v, &[&own, &plain]), Ok((vk::Format::R8G8B8A8_UNORM, 0)));
        v.dst_sel = BGRA;
        assert_eq!(view(&v, &[&access(false, Some(57)), &plain]), Err(refusal::SWIZZLE_UNSUPPORTED));
    }

    /// The live title's store (`fixlive7`): a V# of format 62 (32_32_UINT), DST_SEL 0x02c, stride 256, 256 records, a `buffer_store_format_xyzw`.
    fn live_store_view(
        words: [u32; 4], store: bool, supports: &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool, comps: u8,
    ) -> Result<(TexelBind, NumClass, TexelInfo), &'static str> {
        use rdna::translate::fmtplan::TexelAccess;
        let v = crate::gpu::desc::Vsharp::decode(&words);
        let a = TexelAccess { pc: 0, res: 0, store, class: NumClass::Any, comps, idxen: true, offset: 0, dynamic: false, own_format: None };
        texel_view(&Limits::GUARANTEED, supports, &v, &[&a], NumClass::Any, true, v.stride, 65536, 0)
    }

    fn live_v_sharp(dst_sel: u16, format: u16, swizzle_enable: bool, oob: u32) -> [u32; 4] {
        [0, 256 << 16 | u32::from(swizzle_enable) << 31, 256, u32::from(dst_sel) | u32::from(format) << 12 | oob << 28]
    }

    /// Every DST_SEL value of a store4 against a table written from RDNA 2 ISA 8.1.4 (Table 31: the store-format instructions take the DST_SEL
    /// from the resource): no value is refused for its swizzle; a V# whose every channel the format has selects its own position (the ISA's
    /// identity X000, XY00, XYZ0, XYZW, whatever is selected past the format) has no word, any other has the V#'s DST_SEL xor the identity
    /// for the store's gather (or the BGRA twin's format, which is the swizzle).
    #[test]
    fn store_dst_sel_every_value() {
        let all = |_: vk::Format, _: vk::FormatFeatureFlags| true;
        let (mut identity, mut word, mut twins) = (0, 0, 0);
        for format in [20u16, 62, 72, 75, 56] {
            let comps = map(format, IDENTITY).unwrap().comps;
            for dst in 0..4096u16 {
                let eff = crate::gpu::desc::effective_dst_sel(dst);
                let base_served = map_used(format, dst, 4);
                let got = live_store_view(live_v_sharp(dst, format, false, 0), true, &all, 4);
                assert_ne!(got, Err(refusal::SWIZZLE_UNSUPPORTED), "format {format} dst_sel {dst:#05x}");
                // (A refusal of the format or other names is as the base's.)
                assert_eq!(got.is_ok(), base_served.is_ok(), "format {format} dst_sel {dst:#05x}: {got:?}");
                let Ok((_, _, info)) = got else { continue };
                let twin = base_served.unwrap().twin;
                let in_format_identity = (0..u32::from(comps)).all(|i| (eff >> (3 * i)) & 7 == sel(i));
                if twin {
                    twins += 1;
                    assert_eq!(info.swizzle, 0, "format {format} dst_sel {dst:#05x}: the twin's format is the swizzle");
                } else if in_format_identity {
                    identity += 1;
                    assert_eq!(info.swizzle, 0, "format {format} dst_sel {dst:#05x}");
                } else {
                    word += 1;
                    assert_eq!(info.swizzle, (eff ^ IDENTITY) & 0xFFF, "format {format} dst_sel {dst:#05x}");
                }
            }
        }
        assert!(identity > 0 && word > 0 && twins > 0);
        // The ISA's own identities, by name, are served with no word.
        for (format, dst) in [(20u16, 4u16), (62, 4 | 5 << 3), (72, 4 | 5 << 3 | 6 << 6), (62, 4 | 5 << 3 | 1 << 6 | 1 << 9)] {
            let (_, _, info) = live_store_view(live_v_sharp(dst, format, false, 0), true, &all, 4).unwrap();
            assert_eq!(info.swizzle, 0, "format {format} dst_sel {dst:#05x}");
        }
    }

    /// The live V# (format 62, DST_SEL 0x02c): a card that offers the storage texel buffer gets the view of R32G32_UINT over the whole range;
    /// a card that offers none gets the raw route (with the view's reason); a swizzled V# has no view whatever the card offers.
    #[test]
    fn the_live_v_sharp_store_is_a_view_or_raw() {
        let all = |_: vk::Format, _: vk::FormatFeatureFlags| true;
        let none = |_: vk::Format, _: vk::FormatFeatureFlags| false;
        let xy00 = 4 | 5 << 3;
        for oob in [0, 3] {
            let (bind, class, info) = live_store_view(live_v_sharp(xy00, 62, false, oob), true, &all, 4).unwrap();
            assert_eq!(bind, TexelBind::View { format: vk::Format::R32G32_UINT, range: 65536 }, "oob {oob}");
            assert_eq!(class, NumClass::Uint);
            assert_eq!(info.stride, 8, "the element's bytes");
            let (bind, _, _) = live_store_view(live_v_sharp(xy00, 62, false, oob), true, &none, 4).unwrap();
            assert!(matches!(bind, TexelBind::Raw { view_refusal: refusal::FORMAT_UNSUPPORTED, .. }), "oob {oob}: {bind:?}");
            for card in [&all as &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool, &none] {
                let (bind, _, _) = live_store_view(live_v_sharp(xy00, 62, true, oob), true, card, 4).unwrap();
                assert!(matches!(bind, TexelBind::Raw { view_refusal: refusal::SWIZZLED_ADDRESSING, .. }), "oob {oob}: {bind:?}");
            }
        }
    }

    /// Must change nothing: a load of any DST_SEL is as the base served it (a load never refuses for its swizzle, and keeps the word: a load4
    /// of X, Y, 0, 0 reads W = 0, Table 37); a store the base served is served with the same word; a store2 over Z = R stays served.
    #[test]
    fn store_dst_sel_changes_nothing_the_base_served() {
        let all = |_: vk::Format, _: vk::FormatFeatureFlags| true;
        for dst in 0..4096u16 {
            let load = live_store_view(live_v_sharp(dst, 62, false, 0), false, &all, 4);
            assert_ne!(load, Err(refusal::SWIZZLE_UNSUPPORTED), "dst_sel {dst:#05x}");
            let m = map_used(62, dst, 4).unwrap().for_load(dst, 4);
            assert_eq!(load.unwrap().2.swizzle, m.swizzle, "dst_sel {dst:#05x}");
        }
        let (_, _, info) = live_store_view(live_v_sharp(4 | 5 << 3, 62, false, 0), false, &all, 4).unwrap();
        assert_eq!(info.swizzle, (4 | 5 << 3) ^ IDENTITY);
        // A store the base served: the identity, X, Y, 0, 1 and Z = R with only two components taken.
        for (dst, comps) in [(IDENTITY, 4u8), (4 | 5 << 3 | 1 << 9, 4), (4 | 5 << 3 | 4 << 6, 2)] {
            let (_, _, info) = live_store_view(live_v_sharp(dst, 62, false, 0), true, &all, comps).unwrap();
            assert_eq!(info.swizzle, 0, "dst_sel {dst:#05x}");
        }
        // A load and a store of XY00 in one resource: served, the load keeps the word.
        use rdna::translate::fmtplan::TexelAccess;
        let a = |store| TexelAccess { pc: 0, res: 0, store, class: NumClass::Any, comps: 4, idxen: true, offset: 0, dynamic: false, own_format: None };
        let v = crate::gpu::desc::Vsharp::decode(&live_v_sharp(4 | 5 << 3, 62, false, 0));
        let (_, _, info) = texel_view(&Limits::GUARANTEED, &all, &v, &[&a(false), &a(true)], NumClass::Any, true, 256, 65536, 0).unwrap();
        assert_eq!(info.swizzle, (4 | 5 << 3) ^ IDENTITY);
    }

    /// `fixlive7b`: the three shapes `fixlive7` refused are served (the translated store gathers the channels by the V#'s DST_SEL): a component
    /// the format has selecting a constant (FL7-R1), a permutation of the format's own channels (FL7-R2), a selector for a component past the
    /// format (FL7-R3), on the linear layout (a view or the raw route) and on AMD's swizzled one (the raw route); each with the V#'s DST_SEL xor the
    /// identity as the word. The shapes past the format that select only constants or the own position are the identity: no word (must change nothing).
    #[test]
    fn store_dst_sel_every_shape_is_served_with_the_word() {
        let all = |_: vk::Format, _: vk::FormatFeatureFlags| true;
        let none = |_: vk::Format, _: vk::FormatFeatureFlags| false;
        // (format 62 has two components.)
        for (name, dst, word) in [
            ("R1 Y = 0", 4u16 | 0 << 3, true), ("R1 Y = 1", 4 | 1 << 3, true), ("R2 swap", 5 | 4 << 3, true), ("R2 swap, W = 1", 5 | 4 << 3 | 1 << 9, true),
            ("R3 X = B", 6 | 5 << 3, true), ("R3 X = A, Y = 1", 7 | 1 << 3, true),
            ("past the format: Z = R", 4 | 5 << 3 | 4 << 6, false), ("past the format: Z = 0, W = A", 4 | 5 << 3 | 0 << 6 | 6 << 9, false),
        ] {
            let want = if word { (dst ^ IDENTITY) & 0xFFF } else { 0 };
            for (swizzled, card) in [(false, &all as &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool), (false, &none), (true, &all), (true, &none)] {
                let (_, _, info) = live_store_view(live_v_sharp(dst, 62, swizzled, 0), true, card, 4).unwrap_or_else(|e| panic!("{name} swizzled {swizzled}: {e}"));
                assert_eq!(info.swizzle, want, "{name} swizzled {swizzled}");
            }
        }
        // A four-component format (75): Z = 0, a permutation, and the BGRA twin on an 8-bit one (the format is the swizzle, no word).
        let (_, _, info) = live_store_view(live_v_sharp(4 | 5 << 3 | 0 << 6 | 7 << 9, 75, false, 0), true, &all, 4).unwrap();
        assert_eq!(info.swizzle, (4 | 5 << 3 | 0 << 6 | 7 << 9) ^ IDENTITY);
        let (_, _, info) = live_store_view(live_v_sharp(5 | 6 << 3 | 4 << 6 | 7 << 9, 75, false, 0), true, &all, 4).unwrap();
        assert_eq!(info.swizzle, (5 | 6 << 3 | 4 << 6 | 7 << 9) ^ IDENTITY);
        let (bind, _, info) = live_store_view(live_v_sharp(BGRA, 56, false, 0), true, &all, 4).unwrap();
        assert_eq!((bind, info.swizzle), (TexelBind::View { format: vk::Format::B8G8R8A8_UNORM, range: 65536 }, 0));
        // The raw route of the twin keeps the BGRA word (the store gathers by it).
        let (_, _, info) = live_store_view(live_v_sharp(BGRA, 56, false, 0), true, &none, 4).unwrap();
        assert_eq!(info.swizzle, BGRA ^ IDENTITY);
        // A resource that is also loaded keeps the loads' word whatever the stores' positions select (one word for the resource).
        use rdna::translate::fmtplan::TexelAccess;
        let a = |store| TexelAccess { pc: 0, res: 0, store, class: NumClass::Any, comps: 4, idxen: true, offset: 0, dynamic: false, own_format: None };
        let v = crate::gpu::desc::Vsharp::decode(&live_v_sharp(4 | 5 << 3, 62, false, 0));
        let (_, _, info) = texel_view(&Limits::GUARANTEED, &all, &v, &[&a(true), &a(false)], NumClass::Any, true, 256, 65536, 0).unwrap();
        assert_eq!(info.swizzle, (4 | 5 << 3) ^ IDENTITY);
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
        // AMD's swizzled layout is served by the swizzled side of the load (its bound is `swizzled_bytes`).
        v.dst_sel = IDENTITY;
        v.add_tid = true;
        assert_eq!(unpacked_ok(&v, &[&rg]), Ok(()));
    }

    /// The kind word of a V# in the linear layout is 0 (as it was); a swizzled one carries SWIZZLED, the index stride code, ADD_TID and, for
    /// OOB_SELECT 0, OFFSET_CHECKED (RDNA 2 ISA, Table 37: swizzle enable is word 1 bit 31, index stride word 3 bits 22:21, add tid word 3 bit 23).
    #[test]
    fn the_swizzle_kind_word_of_a_v_sharp() {
        use rdna::translate as tr;
        let v = |w1: u32, w3: u32| crate::gpu::desc::Vsharp::decode(&[0, w1, 64, w3]);
        assert_eq!(swizzle_kind(&v(16 << 16, 3 << 28)), 0);
        assert_eq!(swizzle_kind(&v(16 << 16 | 1 << 31, 3 << 28 | 2 << 21)), tr::ADDR_SWIZZLED | 2 << tr::ADDR_INDEX_STRIDE_SHIFT | tr::ADDR_OFFSET_END_CHECKED | tr::ADDR_RANGE_UNCHECKED);
        // (Select 3 is the end check; the other selects have none.)
        assert_eq!(swizzle_kind(&v(16 << 16 | 1 << 31, 2 << 28 | 2 << 21)), tr::ADDR_SWIZZLED | 2 << tr::ADDR_INDEX_STRIDE_SHIFT);
        assert_eq!(swizzle_kind(&v(16 << 16, 3 << 28 | 1 << 23)), tr::ADDR_ADD_TID | tr::ADDR_OFFSET_END_CHECKED | tr::ADDR_RANGE_UNCHECKED);
        assert_eq!(swizzle_kind(&v(16 << 16 | 1 << 31, 1 << 23 | 3 << 21)), tr::ADDR_SWIZZLED | tr::ADDR_ADD_TID | 3 << tr::ADDR_INDEX_STRIDE_SHIFT | tr::ADDR_OFFSET_CHECKED);
    }

    /// covdesc2v2 (COVDESC-0041 and 0045): the decode's answer for a V# no source gives a result. An eligible access (a vector access that is no vertex
    /// attribute, in a stage that can name a lane) leaves it undecided with the kind bits of its field; anything else keeps the refusal as it was; a
    /// V# whose fields all are listed is returned as it is, for every eligibility (must change nothing).
    #[test]
    fn a_v_sharp_no_source_decides_is_left_undecided_only_where_a_lane_can_name_it() {
        use crate::gpu::desc::{DEFERRED_FORMAT, DEFERRED_TYPE, DEFERRED_WORDS, Vsharp};
        use rdna::translate as tr;
        let v = |w3: u32| Vsharp::decode(&[0x1000, 16 << 16, 8, w3 | 3 << 28]);
        let good = v(5 << 12);
        for (eligible, mubuf) in [(true, true), (true, false), (false, true), (false, false)] {
            assert_eq!(executed_only(&good, v_sharp_fields(&good), eligible, mubuf), Ok(good), "{eligible} {mubuf}");
            assert_eq!(executed_only_range(&good, Ok(Some(128)), eligible, mubuf), Ok((good, Some(128))));
            assert_eq!(not_decided_kind(&good), 0);
            assert_eq!(deferred_name(&good), None);
        }
        for (w3, name, field, bit) in [
            (1u32 << 30 | 5 << 12, refusal::TYPE_NOT_BUFFER, DEFERRED_TYPE, tr::ADDR_NOT_DECIDED_TYPE),
            (1 << 19 | 5 << 12, refusal::WORDS_UNMAPPED, DEFERRED_WORDS, tr::ADDR_NOT_DECIDED_WORDS),
        ] {
            let bad = v(w3);
            assert_eq!(v_sharp_fields(&bad), Err(name));
            assert_eq!(executed_only(&bad, v_sharp_fields(&bad), false, false), Err(name), "a stage that cannot name a lane keeps the refusal");
            let u = executed_only(&bad, v_sharp_fields(&bad), true, false).unwrap();
            assert_eq!((u.deferred, not_decided_kind(&u), deferred_name(&u), u.num_records), (field, bit, Some(name), 0));
            assert!(v_sharp_fields(&u).is_ok(), "the undecided V# holds no field to refuse");
            assert_eq!(executed_only_range(&bad, Err(name), true, false), Ok((u, Some(0))));
            assert_eq!(executed_only_range(&bad, Err(name), false, false), Err(name));
        }
        // A FORMAT no source names is read by a formatted access that has no format of its own; any other access of the V# is the V# it was.
        for id in 78..128u32 {
            let b = v(id << 12);
            assert_eq!(v_sharp_fields(&b), Ok(()));
            assert_eq!(executed_only(&b, Ok(()), true, false), Ok(b), "format {id}: an access that reads no FORMAT");
            assert_eq!(executed_only(&b, Ok(()), false, true), Ok(b), "format {id}: a stage that cannot name a lane");
            let u = executed_only(&b, Ok(()), true, true).unwrap();
            assert_eq!((u.deferred, u.format, u.num_records, not_decided_kind(&u), deferred_name(&u)), (DEFERRED_FORMAT, 0, 8, tr::ADDR_NOT_DECIDED_FORMAT, Some(refusal::FORMAT_UNSUPPORTED)), "format {id}");
        }
        // The ids the sources name, and the unbound resource, are decided.
        for id in 0..78u32 {
            let b = v(id << 12);
            assert_eq!(executed_only(&b, Ok(()), true, true), Ok(b), "format {id}");
        }
    }

    /// `swizzled_bytes`: the bound of each OOB_SELECT; under OOB_SELECT 3 the bound is the reach clipped by the V#'s limit, the range check being the
    /// translated access's own at the end of the access (Table 35, `ADDR_OFFSET_END_CHECKED`), and the arena run where the reach is not proven.
    #[test]
    fn the_bound_of_a_swizzled_v_sharp() {
        let v = |stride: u32, records: u32, w1_sw: bool, add_tid: bool, code: u32, oob: u32| {
            crate::gpu::desc::Vsharp::decode(&[0, stride << 16 | u32::from(w1_sw) << 31, records, oob << 28 | u32::from(add_tid) << 23 | code << 21])
        };
        // OOB 0, IS 8, stride 16, 20 records: the last index 19, offset below 16 and 16 bytes of data: (19/8*16 + (30/4)*4) * 8 + (19%8)*4 + 4.
        let a = v(16, 20, true, false, 0, 0);
        assert_eq!(swizzled_bytes(&a, None, 32), Ok(Some((2 * 16 + 28) * 8 + 3 * 4 + 4)));
        // The reach shortens it: index 3, 8 bytes at offset 0 and an SGPR offset of 64: (0 + 4) * 8 + 3 * 4 + 4 + 64.
        let r = SwzReach { index: 3, voffset: 8, soffset: 64 };
        assert_eq!(swizzled_bytes(&a, Some(r), 32), Ok(Some(4 * 8 + 3 * 4 + 4 + 64)));
        // No records: nothing is in range. A stride that is not a multiple of 4 follows the 8.1.5 formula as written
        // (`swizzled_stride_formula_as_written`): (3 / 8 * 6 * 8) + (3 % 8) * 4 + (21 - 1) / 4 * 4 * 8 + 4.
        assert_eq!(swizzled_bytes(&v(16, 0, true, false, 0, 0), None, 32), Ok(Some(0)));
        assert_eq!(swizzled_bytes(&v(6, 4, true, false, 0, 0), None, 32), Ok(Some(12 + 160 + 4)));
        // OOB 1 and 2 check no offset: no bound without the reach.
        assert_eq!(swizzled_bytes(&v(16, 20, true, false, 1, 1), None, 32), Ok(None));
        assert_eq!(swizzled_bytes(&v(16, 20, true, true, 1, 2), None, 32), Ok(None));
        // ADD_TID adds up to the wave's lanes less one to the index: index 3 + 31 = 34 under select 2.
        let some = swizzled_bytes(&v(16, 20, true, true, 1, 2), Some(r), 32).unwrap().unwrap();
        assert_eq!(some, (34 / 16 * 16 * 16 + 34 % 16 * 4) + (8 - 1) / 4 * 4 * 16 + 4 + 64);
        // OOB 3 (the ISA's rule alone, `oob3_swizzled_isa_rule`; the check is the translated access's, `ADDR_OFFSET_END_CHECKED`): with no proof of the
        // reach the bytes are the arena run behind the base (`Ok(None)`, a lane past it names itself); with the reach, the reach clipped by the V#'s limit.
        let raw = |stride: u32, records: u32| v(stride, records, true, false, 0, 3);
        assert_eq!(swizzled_bytes(&raw(0, 1 << 20), None, 32), Ok(None));
        assert_eq!(swizzled_bytes(&raw(16, 1 << 20), None, 32), Ok(None));
        let r0 = SwzReach { index: 0, voffset: 4, soffset: 0 };
        // stride 0 (rule B, `offset + payload > NumRecords`): the swizzled address of dword 0 at lane 0 is 4.
        assert_eq!(swizzled_bytes(&raw(0, 4096), Some(r0), 32), Ok(Some(4)));
        // Past NumRecords by that rule: an offset beyond it is out, so it is not reached either (8 bytes of reach, 4 of NumRecords: the last dword
        // is the one at offset 0): (0 + 0) * 8 + 4.
        assert_eq!(swizzled_bytes(&raw(0, 4), Some(SwzReach { index: 0, voffset: 8, soffset: 0 }), 32), Ok(Some(4)));
        // The SGPR offset reduces NumRecords (Table 35): 4 bytes of NumRecords and an SGPR offset of 4 leave no offset in range.
        assert_eq!(swizzled_bytes(&raw(0, 4), Some(SwzReach { index: 0, voffset: 8, soffset: 4 }), 32), Ok(Some(4 + 4)));
        // ADD_TID with no swizzle under select 3: NumRecords is in bytes (`add_tid_raw_records_are_bytes`, Table 33), the linear end of the
        // highest lane: 31 * 16 + 4; an offset of 12 against 8 bytes is clipped to 8: 31 * 16 + 8.
        assert_eq!(swizzled_bytes(&v(16, 8, false, true, 0, 3), Some(r0), 32), Ok(Some(31 * 16 + 4)));
        assert_eq!(swizzled_bytes(&v(16, 8, false, true, 0, 3), Some(SwzReach { index: 0, voffset: 12, soffset: 0 }), 32), Ok(Some(31 * 16 + 8)));
        // A swizzled strided select 3 V# by the ISA's rule alone (rule A): index < NumRecords and offset + payload <= stride. Stride 16, 8 records,
        // lane 0, 16 bytes: (0 + 3 * 4 * 8) + 4. An index past the records or an offset past the stride is the shader's check, the bytes are clipped
        // to the records (index 7) and the stride (16).
        let sw3 = v(16, 8, true, false, 0, 3);
        let ok3 = SwzReach { index: 0, voffset: 16, soffset: 0 };
        assert_eq!(swizzled_bytes(&sw3, Some(ok3), 32), Ok(Some(3 * 4 * 8 + 4)));
        assert_eq!(swizzled_bytes(&sw3, Some(SwzReach { index: 8, ..ok3 }), 32), Ok(Some(7 * 4 + 3 * 4 * 8 + 4)));
        assert_eq!(swizzled_bytes(&sw3, Some(SwzReach { voffset: 20, ..ok3 }), 32), Ok(Some(3 * 4 * 8 + 4)));
        // ADD_TID with no swizzle under select 0: the linear address with the thread id in the index.
        assert_eq!(swizzled_bytes(&v(16, 8, false, true, 0, 0), None, 32), Ok(Some(7 * 16 + 31)));
    }

    /// covdesc2v R1 (COVDESC-0032): a swizzled V# of ANY stride (not only a multiple of 4) follows RDNA2 ISA 8.1.5 as written
    /// (`swizzled_stride_formula_as_written`): the last dword of the access lies at `sgpr_offset + (index_msb * stride + offset_msb * 4) *
    /// IS + index_lsb * 4`, four bytes long. Checked against a second copy of the formula for strides 0 to 67, the four index strides and
    /// reaches on and off the group edges.
    #[test]
    fn swizzled_stride_every_value_follows_the_8_1_5_formula() {
        for stride in 0..=67u32 {
            for code in 0..4u32 {
                let is = 8u32 << code;
                for (index, voff, soff) in [(0u32, 4u32, 0u32), (1, 4, 8), (is - 1, 8, 0), (is, 12, 4), (3 * is + 5, 16, 64), (7, 3, 0)] {
                    // OOB_SELECT 2 checks no offset and no index limit: the bytes are the program's reach.
                    let v = crate::gpu::desc::Vsharp::decode(&[0x1000, 1 << 31 | stride << 16, 1000, 2 << 28 | code << 21]);
                    let got = swizzled_bytes(&v, Some(SwzReach { index, voffset: voff, soffset: soff }), 32);
                    let off = 4 * ((voff - 1) / 4);
                    let addr = u64::from(soff) + (u64::from(index / is) * u64::from(stride) + u64::from(off / 4) * 4) * u64::from(is) + u64::from(index % is) * 4;
                    assert_eq!(got, Ok(Some(addr + 4)), "stride {stride} index stride {is} index {index} offset {voff} sgpr {soff}");
                }
            }
        }
    }

    /// covdesc2v R2 and R3 (COVDESC-0042): ADD_TID adds `thread_id[5:0]` to the index (8.1.5), so a 64-lane wave reaches lane 63 and a
    /// 32-lane one lane 31, with no refusal for the wave size; without SWIZZLE_ENABLE under select 3 NumRecords counts bytes (Table 33,
    /// `add_tid_raw_records_are_bytes`).
    #[test]
    fn add_tid_wave64_lane_is_the_guest_lane_in_every_frame() {
        let sw = crate::gpu::desc::Vsharp::decode(&[0x1000, 1 << 31 | 16 << 16, 1000, 2 << 28 | 1 << 23]);
        let lin = crate::gpu::desc::Vsharp::decode(&[0x1000, 16 << 16, 1000, 2 << 28 | 1 << 23]);
        let r = SwzReach { index: 2, voffset: 4, soffset: 0 };
        for wave in [32u32, 64] {
            let last = u64::from(2 + wave - 1);
            // Swizzled, IS 8: (last / 8 * 16 + 0) * 8 + (last % 8) * 4 + 4.
            assert_eq!(swizzled_bytes(&sw, Some(r), wave), Ok(Some((last / 8 * 16) * 8 + (last % 8) * 4 + 4)), "wave {wave}");
            // Linear: stride * index + the offset bytes.
            assert_eq!(swizzled_bytes(&lin, Some(r), wave), Ok(Some(last * 16 + 4)), "wave {wave}");
        }
        // Raw units: select 3, ADD_TID, no swizzle, 8 records of 16 bytes: NumRecords is 8 BYTES, so an offset of 4 passes and 12 does not.
        let raw = crate::gpu::desc::Vsharp::decode(&[0x1000, 16 << 16, 8, 3 << 28 | 1 << 23]);
        assert_eq!(swizzled_bytes(&raw, Some(SwzReach { index: 0, voffset: 8, soffset: 0 }), 32), Ok(Some(31 * 16 + 8)));
        assert_eq!(swizzled_bytes(&raw, Some(SwzReach { index: 0, voffset: 12, soffset: 0 }), 32), Ok(Some(31 * 16 + 8)));
        // Must change nothing: a V# in the linear layout has no swizzled bytes asked for, and its kind word is 0.
        let plain = crate::gpu::desc::Vsharp::decode(&[0x1000, 16 << 16, 8, 3 << 28]);
        assert!(!swizzled(&plain) && swizzle_kind(&plain) == 0);
    }

    /// covdesc2v R5 (COVDESC-0035): a scalar memory read of a V# whose SWIZZLE_ENABLE, CACHE_SWIZZLE or ADD_TID is set is a linear read
    /// (RDNA2 ISA 7.2.1: "Other fields are ignored"), bound by the scalar span whatever the layout bits say, in a stage with or without an
    /// address block; a vector read of the same V# still needs the address block.
    #[test]
    fn scalar_reads_of_a_swizzled_v_sharp_are_linear() {
        use crate::gpu::native_frame::compute;
        let res = |scalar: bool| rdna::analysis::Resource {
            kind: rdna::analysis::ResKind::Buffer, dwords: vec![], written: false, read: true, formatted: false, atomic: false, table: None,
            extent: None, proven_extent: None, proven_index: 0, proven_voffset: 4, proven_soffset: 0, scalar,
        };
        let linear = crate::gpu::desc::Vsharp::decode(&[0x1000, 16 << 16, 20, 3 << 28]);
        let want = compute::buffer_range(&linear, &res(true), false, false);
        assert_eq!(want, Ok(Some(20 * 16)));
        for (sw, cache, tid) in [(1u32, 0u32, 0u32), (0, 1, 0), (0, 0, 1), (1, 1, 1)] {
            let v = crate::gpu::desc::Vsharp::decode(&[0x1000, 16 << 16 | sw << 31 | cache << 30, 20, 3 << 28 | tid << 23]);
            for wave64 in [false, true] {
                assert_eq!(compute::buffer_range(&v, &res(true), false, wave64), want, "sw {sw} cache {cache} tid {tid}");
            }
            if sw == 1 || tid == 1 {
                assert_eq!(compute::buffer_range(&v, &res(false), false, false), Err(refusal::SWIZZLED_ADDRESSING));
            }
        }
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

    // --- the raw route of a texel buffer the card has no view format for (`texel_view`) ---

    fn raw_layout(b: &TexelBind) -> Option<u32> {
        if let TexelBind::Raw { layout, .. } = b { Some(*layout) } else { None }
    }

    fn vsharp(format: u16) -> crate::gpu::desc::Vsharp {
        crate::gpu::desc::Vsharp { base: 0x1000, stride: 12, num_records: 1200, dst_sel: IDENTITY, format: format as u8, add_tid: false, deferred: 0, oob_select: 3, raw: [0; 4] }
    }

    fn access(store: bool, comps: u8) -> rdna::translate::fmtplan::TexelAccess {
        rdna::translate::fmtplan::TexelAccess { pc: 0, res: 0, store, class: NumClass::Any, comps, idxen: true, offset: 0, dynamic: false, own_format: None }
    }

    #[test]
    fn a_format_the_card_lacks_for_the_use_is_a_raw_buffer_when_the_translator_has_its_layout() {
        use rdna::translate::fmtplan::{raw_word, raw_word_packed, RawKind, RawPacked};
        let l = Limits::GUARANTEED;
        // The card of the round 6 log: R32G32B32_SFLOAT as a uniform texel buffer only (no storage texel buffer).
        let card = |_: vk::Format, f: vk::FormatFeatureFlags| f == vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER;
        let v = vsharp(74);
        // Stored through (storage): a raw buffer, three components of 4 bytes, float; the element is 12 bytes; no view, no lead.
        let a = [access(true, 3), access(false, 3)];
        let mine: Vec<_> = a.iter().collect();
        let (bind, class, info) = texel_view(&l, &card, &v, &mine, NumClass::Any, true, 12, 1200, 4096).unwrap();
        assert_eq!(raw_layout(&bind), Some(raw_word(3, 4, RawKind::Float).unwrap()));
        // (A raw buffer's info is the byte-position one: the V#'s stride, the element's bytes, the records, `raw_texel_info`.)
        assert_eq!((class, info.stride, info.index_scale, info.count, info.bound, info.lead, info.back), (NumClass::Float, 12, 12, 100, 1200, 0, 0));
        // Read only (sampled): the card has the uniform texel buffer: the view, as before.
        let a = [access(false, 3)];
        let mine: Vec<_> = a.iter().collect();
        let (bind, _, _) = texel_view(&l, &card, &v, &mine, NumClass::Any, false, 12, 1200, 4096).unwrap();
        assert!(matches!(bind, TexelBind::View { format: vk::Format::R32G32B32_SFLOAT, range: 1200 }));
        // A format the card offers for the use keeps its view (R32G32B32A32_SFLOAT stored: the card says yes).
        let all = |_: vk::Format, _: vk::FormatFeatureFlags| true;
        let (bind, _, _) = texel_view(&l, &all, &vsharp(77), &[&access(true, 4)], NumClass::Any, true, 16, 1600, 0).unwrap();
        assert!(matches!(bind, TexelBind::View { .. }));
        // Raw route rules: a range that does not start on a dword is the alignment refusal; no view limit applies (a range of more
        // elements than a view may have is fine); a store of narrower components and a load of one are raw.
        let none = |_: vk::Format, _: vk::FormatFeatureFlags| false;
        assert_eq!(texel_view(&l, &none, &v, &[&access(false, 3)], NumClass::Any, false, 12, 1200, 4098).unwrap_err(), refusal::TEXEL_OFFSET_ALIGNMENT);
        assert_eq!(texel_view(&l, &none, &vsharp(56), &[&access(false, 4)], NumClass::Any, false, 4, 400, 2).unwrap_err(), refusal::TEXEL_OFFSET_ALIGNMENT);
        let (bind, _, _) = texel_view(&l, &none, &vsharp(56), &[&access(true, 4)], NumClass::Any, true, 4, 400, 0).unwrap();
        assert_eq!(raw_layout(&bind), Some(raw_word(4, 1, RawKind::Unorm).unwrap()));
        // 8 and 16-bit stores of every number format but the scaled ones (the scaled ones next).
        for id in [2u16, 5, 6, 11, 12, 13, 14, 18, 23, 27, 29, 56, 57, 60, 61, 65, 66, 69, 70, 71] {
            let c = format::gfx10(id).unwrap();
            let (stride, len) = (c.bytes(), c.bytes() * 100);
            assert!(matches!(texel_view(&l, &none, &vsharp(id), &[&access(true, c.components() as u8)], NumClass::Any, true, stride, u64::from(len), 0), Ok((TexelBind::Raw { .. }, ..))), "format {id}");
        }
        for id in [3u16, 4, 9, 10, 16, 17, 25, 26, 58, 59, 67, 68] {
            let c = format::gfx10(id).unwrap();
            let (stride, len) = (c.bytes(), c.bytes() * 100);
            // A store of a scaled format is the raw route (the float to integer rule of the ISA, `mem::raw_encode`), of the scaled layout.
            let (bind, _, _) = texel_view(&l, &none, &vsharp(id), &[&access(true, c.components() as u8)], NumClass::Any, true, stride, u64::from(len), 0).unwrap();
            let layout = raw_layout(&bind).unwrap_or_else(|| panic!("format {id}: not raw"));
            assert!(raw_is_scaled(layout), "format {id}");
            assert_eq!(layout, rdna::translate::fmtplan::raw_word_of(id).unwrap().0, "format {id}");
            // ... and a load of one is raw.
            assert!(matches!(texel_view(&l, &none, &vsharp(id), &[&access(false, c.components() as u8)], NumClass::Any, false, stride, u64::from(len), 0), Ok((TexelBind::Raw { .. }, ..))), "format {id}");
        }
        // An element smaller than a dword over a range that is not whole dwords: refused by name; a dword-sized one is not.
        assert_eq!(texel_view(&l, &none, &vsharp(1), &[&access(false, 1)], NumClass::Any, false, 1, 101, 0).unwrap_err(), refusal::TEXEL_RAW_RANGE_NOT_DWORD);
        assert_eq!(texel_view(&l, &none, &vsharp(18), &[&access(true, 2)], NumClass::Any, true, 2, 102, 0).unwrap_err(), refusal::TEXEL_RAW_RANGE_NOT_DWORD);
        assert!(texel_view(&l, &none, &vsharp(1), &[&access(true, 1)], NumClass::Any, true, 1, 100, 0).is_ok());
        assert!(texel_view(&l, &none, &vsharp(56), &[&access(true, 4)], NumClass::Any, true, 4, 402, 0).is_ok());
        let (bind, class, _) = texel_view(&l, &none, &vsharp(56), &[&access(false, 4)], NumClass::Any, false, 4, 400, 0).unwrap();
        assert_eq!((raw_layout(&bind), class), (Some(raw_word(4, 1, RawKind::Unorm).unwrap()), NumClass::Float));
        // A scaled 16-bit format (vertex formats only on many cards) is a raw load; a packed 2_10_10_10 one has no layout.
        let (bind, _, _) = texel_view(&l, &none, &vsharp(67), &[&access(false, 4)], NumClass::Any, false, 8, 800, 0).unwrap();
        assert_eq!(raw_layout(&bind), Some(raw_word(4, 2, RawKind::Uscaled).unwrap()));
        let (bind, _, _) = texel_view(&l, &none, &vsharp(50), &[&access(false, 4)], NumClass::Any, false, 4, 400, 0).unwrap();
        assert_eq!(raw_layout(&bind), Some(raw_word_packed(RawPacked::A2_10_10_10, RawKind::Unorm)));
        // The packed layouts, loaded and stored: 10_11_11 unsigned float (36) and 2_10_10_10 of each integer number format (50 to 55).
        for (id, store) in [(36u16, false), (36, true), (50, false), (50, true), (51, true), (54, true), (55, true)] {
            let (bind, _, info) = texel_view(&l, &none, &vsharp(id), &[&access(store, if id == 36 { 3 } else { 4 })], NumClass::Any, store, 4, 400, 0).unwrap();
            assert!(matches!(bind, TexelBind::Raw { .. }), "format {id}");
            assert_eq!((info.stride, info.count), (4, 100), "format {id}");
        }
        // The scaled packed formats (2_10_10_10 USCALED and SSCALED) stored: raw, of the scaled layout.
        for (id, kind) in [(52u16, RawKind::Uscaled), (53, RawKind::Sscaled)] {
            let (bind, _, _) = texel_view(&l, &none, &vsharp(id), &[&access(true, 4)], NumClass::Any, true, 4, 400, 0).unwrap();
            assert_eq!(raw_layout(&bind), Some(raw_word_packed(RawPacked::A2_10_10_10, kind)), "format {id}");
            assert!(raw_is_scaled(raw_layout(&bind).unwrap()));
        }
        // A packed format with no Vulkan texel format is the raw route of its own layout (covdesc2v2, COVDESC-0039 and 0040); an id no source names
        // has no layout and keeps the name.
        let (bind, _, _) = texel_view(&l, &none, &vsharp(44), &[&access(false, 4)], NumClass::Any, false, 4, 400, 0).unwrap();
        assert_eq!(raw_layout(&bind), Some(raw_word_packed(RawPacked::P10_10_10_2, RawKind::Unorm)));
        assert_eq!(texel_view(&l, &none, &vsharp(78), &[&access(false, 4)], NumClass::Any, false, 4, 400, 0).unwrap_err(), refusal::FORMAT_UNSUPPORTED);
        // A code that uses the value as an integer against a float format is the class mismatch of a view: the raw route moves the converted
        // bits untyped, so a format with a raw layout takes it (`what_a_view_cannot_serve_is_the_raw_route_by_rule`); the sRGB formats, which
        // have none, keep the name.
        let (bind, _, _) = texel_view(&l, &none, &v, &[&access(false, 3)], NumClass::Uint, false, 12, 1200, 0).unwrap();
        assert!(matches!(bind, TexelBind::Raw { view_refusal: refusal::TEXEL_CLASS_MISMATCH, .. }));
        assert_eq!(texel_view(&l, &none, &vsharp(130), &[&access(false, 4)], NumClass::Uint, false, 4, 400, 0).unwrap_err(), refusal::TEXEL_CLASS_MISMATCH);
    }

    /// A store of a scaled format is the raw route whatever the device offers (Vulkan defines no float to integer conversion for a scaled
    /// format's store; the raw route's is the ISA's own, `mem::raw_encode`); a load of one and a store of its UINT / SINT twin keep the
    /// card's view where it offers one (the case where the rule must change nothing); a stage that cannot read by address names the
    /// card's view as not serving the store.
    #[test]
    fn a_scaled_store_is_raw_even_where_the_card_offers_the_view_and_nothing_else_changes() {
        use rdna::translate::fmtplan::{raw_word_of, RawKind, RawPacked};
        let l = Limits::GUARANTEED;
        let all = |_: vk::Format, _: vk::FormatFeatureFlags| true;
        let mut n = 0;
        for id in [3u16, 4, 9, 10, 16, 17, 25, 26, 52, 53, 58, 59, 67, 68] {
            let c = format::gfx10(id).unwrap();
            let (stride, len) = (c.bytes(), c.bytes() * 100);
            let comps = c.components() as u8;
            let (bind, _, _) = texel_view(&l, &all, &vsharp(id), &[&access(true, comps)], NumClass::Any, true, stride, u64::from(len), 0).unwrap();
            match bind {
                TexelBind::Raw { layout, view_refusal } => {
                    assert!(raw_is_scaled(layout), "format {id}");
                    assert_eq!(raw_word_of(id).unwrap().0, layout, "format {id}");
                    assert_eq!(view_refusal, refusal::FORMAT_UNSUPPORTED, "format {id}");
                }
                other => panic!("format {id}: a scaled store took {other:?}"),
            }
            // A load of it, with the card offering the view: the view, as before.
            let (bind, _, _) = texel_view(&l, &all, &vsharp(id), &[&access(false, comps)], NumClass::Any, false, stride, u64::from(len), 0).unwrap();
            assert!(matches!(bind, TexelBind::View { .. }), "format {id}: a load kept its view");
            // A load and a store in one resource: one route for the resource, the raw one.
            let both = [access(false, comps), access(true, comps)];
            let mine: Vec<_> = both.iter().collect();
            let (bind, _, _) = texel_view(&l, &all, &vsharp(id), &mine, NumClass::Any, true, stride, u64::from(len), 0).unwrap();
            assert!(matches!(bind, TexelBind::Raw { .. }), "format {id}");
            n += 1;
        }
        assert_eq!(n, 14);
        // Must change nothing: the UINT and SINT twins stored with the card offering them keep their views, and so does a float one.
        for id in [5u16, 6, 11, 12, 18, 19, 27, 28, 54, 55, 60, 61, 69, 70, 22, 77] {
            let c = format::gfx10(id).unwrap();
            let (stride, len) = (c.bytes(), c.bytes() * 100);
            let (bind, _, _) = texel_view(&l, &all, &vsharp(id), &[&access(true, c.components() as u8)], NumClass::Any, true, stride, u64::from(len), 0).unwrap();
            assert!(matches!(bind, TexelBind::View { .. }), "format {id}: a store of a non-scaled format kept its view");
            assert!(!raw_is_scaled(raw_word_of(id).unwrap().0), "format {id}");
        }
        // The census test of a raw word: scaled kinds only, plain and packed.
        for k in 0..7u32 {
            let kind = RawKind::from_code(k).unwrap();
            let plain = rdna::translate::fmtplan::raw_word(2, 2, kind).unwrap();
            let packed = rdna::translate::fmtplan::raw_word_packed(RawPacked::A2_10_10_10, kind);
            assert_eq!((raw_is_scaled(plain), raw_is_scaled(packed)), (k == 2 || k == 3, k == 2 || k == 3), "kind {k}");
        }
    }

    #[test]
    fn the_raw_layout_of_every_format_the_translator_maps() {
        use rdna::translate::fmtplan::{raw_layout_of, raw_word, RawKind};
        for id in 0..=255u16 {
            let layout = raw_layout_of(id);
            let mapped = map(id, IDENTITY);
            let Some((comps, cb, kind)) = layout else {
                continue;
            };
            // Only a format the V# mapping has (a raw layout of the card's own formats; every one is 8, 16 or 32 bit of one size).
            // (A layout whose format has no Vulkan format, as 3-component 8 and 16 bit data, is refused before the route is chosen.)
            let Ok(m) = mapped else { continue };
            assert_eq!((comps, cb * comps), (u32::from(m.comps), m.bytes), "format {id}");
            assert!(raw_word(comps, cb, kind).is_some());
            let float = matches!(kind, RawKind::Float);
            assert_eq!(float, rdna::format::gfx10(id).unwrap().num == Num::Float, "format {id}");
        }
        // The formats of the V# mapping the plain layout does not cover: the packed ones, which have their own (`raw_word_of`).
        for id in [36u16, 50, 51, 52, 53, 54, 55] {
            assert!(map(id, IDENTITY).is_ok() && raw_layout_of(id).is_none() && rdna::translate::fmtplan::raw_word_of(id).is_some(), "format {id}");
        }
        // Every format the V# mapping maps has a raw word, but the sRGB ones (the vertex unit reads their UNORM sibling and the load decodes, `srgb_unorm`):
        // the raw route has no sRGB transfer function, so a texel buffer of one the card lacks is the named `buffer_format_unsupported`.
        for id in 0..=255u16 {
            if map(id, IDENTITY).is_ok() {
                let srgb = rdna::format::gfx10(id).is_some_and(|f| f.num == Num::Srgb);
                assert_eq!(rdna::translate::fmtplan::raw_word_of(id).is_some(), !srgb, "format {id}");
            }
        }
        // The formats the round 6 log names: R32G32B32 float, uint and sint, stored through.
        for (id, kind) in [(74u16, RawKind::Float), (72, RawKind::Uint), (73, RawKind::Sint)] {
            assert_eq!(raw_layout_of(id), Some((3, 4, kind)));
        }
    }
    /// A stride or a constant offset that is not a whole number of elements is the raw route by byte position (`texel_view`): the ISA's
    /// address `stride * index + offset` names the byte, so the view's elements cannot show it. The raw route's info is the byte-position one
    /// (`raw_texel_info`). A format with no raw layout keeps the names; a view-able access is a view, unchanged.
    #[test]
    fn a_stride_or_offset_that_is_not_an_element_is_the_raw_route_by_byte_position() {
        use rdna::translate::fmtplan::{raw_word, RawKind, TexelAccess};
        let l = Limits { max_texel_elements: 1000, uniform_align: 16, uniform_single: false, storage_align: 16, storage_single: false, ..Limits::GUARANTEED };
        let all = |_: vk::Format, _: vk::FormatFeatureFlags| true;
        let rgba = raw_word(4, 1, RawKind::Unorm).unwrap();
        let why = |b: &TexelBind| if let TexelBind::Raw { view_refusal, .. } = b { Some(*view_refusal) } else { None };
        let at = |offset: u32| TexelAccess { offset, ..access(false, 4) };
        // The fitting access (4-byte elements, a stride of 8, offsets 0 and 4): the view.
        let mut v = vsharp(56);
        v.stride = 8;
        v.num_records = 50;
        let (bind, _, _) = texel_view(&l, &all, &v, &[&at(0), &at(4)], NumClass::Float, false, 8, 400, 64).unwrap();
        assert!(matches!(bind, TexelBind::View { .. }));
        // A stride of 6 (a record of 6 bytes holds one 4-byte element and 2 more): raw, every record at its own byte.
        v.stride = 6;
        v.num_records = 50;
        let (bind, _, info) = texel_view(&l, &all, &v, &[&at(0)], NumClass::Float, false, 6, 300, 64).unwrap();
        assert_eq!((raw_layout(&bind), why(&bind)), (Some(rgba), Some(refusal::TEXEL_STRIDE_NOT_ELEMENT)));
        // (stride, element bytes, records, bytes held)
        assert_eq!((info.stride, info.index_scale, info.count, info.bound), (6, 4, 50, 300));
        // An offset of 2 (4-byte elements): raw.
        v.stride = 8;
        let (bind, _, info) = texel_view(&l, &all, &v, &[&at(2)], NumClass::Float, false, 8, 400, 64).unwrap();
        assert_eq!((raw_layout(&bind), why(&bind)), (Some(rgba), Some(refusal::TEXEL_OFFSET_NOT_ELEMENT)));
        assert_eq!((info.stride, info.index_scale, info.count, info.bound), (8, 4, 50, 400));
        // A stride of 0 (no index term): the element at the constant offset; the records word is open and the range is the bytes.
        v.stride = 0;
        let (bind, _, info) = texel_view(&l, &all, &v, &[&at(1)], NumClass::Float, false, 0, 400, 64).unwrap();
        assert_eq!((raw_layout(&bind), why(&bind)), (Some(rgba), Some(refusal::TEXEL_OFFSET_NOT_ELEMENT)));
        assert_eq!((info.stride, info.count, info.bound), (0, u32::MAX, 400));
        // A V# that does not check the byte offset holds the whole run.
        v.stride = 6;
        v.oob_select = 1;
        let (_, _, info) = texel_view(&l, &all, &v, &[&at(0)], NumClass::Float, false, 6, 304, 64).unwrap();
        assert_eq!((info.stride, info.count, info.bound), (6, 50, 304));
        // Stored through, the same (a store at any byte is the masked write of the translated access).
        v.oob_select = 3;
        v.stride = 6;
        let st = TexelAccess { offset: 0, ..access(true, 4) };
        let (bind, _, _) = texel_view(&l, &all, &v, &[&st], NumClass::Float, true, 6, 300, 64).unwrap();
        assert_eq!(raw_layout(&bind), Some(rgba));
        // A range of whole bytes that is not whole dwords, with elements that can be off a dword boundary: the last dword is cut, named.
        assert_eq!(texel_view(&l, &all, &v, &[&at(0)], NumClass::Float, false, 6, 301, 64).unwrap_err(), refusal::TEXEL_RAW_RANGE_NOT_DWORD);
        // ... and not for elements that are always on one (a stride of 8 and offset 4 of 4-byte elements fit the view, so the route is not raw).
        // A format with no raw layout (sRGB) keeps the names.
        let mut s = vsharp(130);
        s.stride = 6;
        assert_eq!(texel_view(&l, &all, &s, &[&at(0)], NumClass::Any, false, 6, 300, 64).unwrap_err(), refusal::TEXEL_STRIDE_NOT_ELEMENT);
        s.stride = 8;
        assert_eq!(texel_view(&l, &all, &s, &[&at(2)], NumClass::Any, false, 8, 400, 64).unwrap_err(), refusal::TEXEL_OFFSET_NOT_ELEMENT);
        // 16-byte elements at a stride of 20 and offset 4: raw, five dwords per element.
        let mut x = vsharp(77);
        x.stride = 20;
        x.num_records = 10;
        let (bind, _, info) = texel_view(&l, &all, &x, &[&TexelAccess { offset: 4, ..access(false, 4) }], NumClass::Any, false, 20, 200, 64).unwrap();
        assert_eq!((raw_layout(&bind), info.stride, info.index_scale, info.bound), (Some(raw_word(4, 4, RawKind::Float).unwrap()), 20, 16, 200));
    }

    /// What a view of the card cannot serve is the raw route by rule, per resource (`texel_view`): a class the code uses the value as
    /// that is not the format's, a range over `maxTexelBufferElements`, an offset no whole number of elements before the range aligns.
    /// Each is the same access the card's own view gives where the view can serve it (a fitting access is a view, unchanged).
    #[test]
    fn what_a_view_cannot_serve_is_the_raw_route_by_rule() {
        use rdna::translate::fmtplan::{raw_word, RawKind};
        let l = Limits { max_texel_elements: 1000, uniform_align: 16, uniform_single: false, storage_align: 16, storage_single: false, ..Limits::GUARANTEED };
        let all = |_: vk::Format, _: vk::FormatFeatureFlags| true;
        let rgba = raw_word(4, 1, RawKind::Unorm).unwrap();
        let why = |b: &TexelBind| if let TexelBind::Raw { view_refusal, .. } = b { Some(*view_refusal) } else { None };
        // Fits: the view, nothing raw.
        let (bind, _, _) = texel_view(&l, &all, &vsharp(56), &[&access(false, 4)], NumClass::Float, false, 4, 400, 64).unwrap();
        assert!(matches!(bind, TexelBind::View { .. }));
        // A class that is not the format's (a float format the code uses as an unsigned integer, load and store): the raw route moves the
        // converted bits untyped; the name stands for a format with no raw layout (the sRGB ones).
        for store in [false, true] {
            let (bind, class, _) = texel_view(&l, &all, &vsharp(56), &[&access(store, 4)], NumClass::Uint, store, 4, 400, 64).unwrap();
            assert_eq!((raw_layout(&bind), why(&bind), class), (Some(rgba), Some(refusal::TEXEL_CLASS_MISMATCH), NumClass::Float));
        }
        assert_eq!(texel_view(&l, &all, &vsharp(130), &[&access(false, 4)], NumClass::Uint, false, 4, 400, 64).unwrap_err(), refusal::TEXEL_CLASS_MISMATCH);
        // A range of more elements than a view may have: raw (a V# that checks the offset, and one that does not: the whole run, uncut).
        let (bind, _, info) = texel_view(&l, &all, &vsharp(56), &[&access(false, 4)], NumClass::Any, false, 4, 8000, 64).unwrap();
        assert_eq!((raw_layout(&bind), why(&bind), info.count), (Some(rgba), Some(refusal::TEXEL_RANGE_OVER_LIMIT), 2000));
        let mut v = vsharp(56);
        v.oob_select = 2;
        let (bind, _, info) = texel_view(&l, &all, &v, &[&access(false, 4)], NumClass::Any, false, 4, 8000, 64).unwrap();
        assert_eq!((raw_layout(&bind), info.bound, info.count), (Some(rgba), 8000, 2000));
        assert_eq!(texel_view(&l, &all, &vsharp(130), &[&access(false, 4)], NumClass::Any, false, 4, 8000, 64).unwrap_err(), refusal::TEXEL_RANGE_OVER_LIMIT);
        // An offset no whole number of elements before the range aligns inside the buffer (12-byte elements, offset 4 of a 16-byte
        // alignment: 12 * k = 4 mod 16 has k = 3 but 36 bytes do not fit before offset 4): raw, which needs only a dword-aligned start.
        let (bind, _, info) = texel_view(&l, &all, &vsharp(74), &[&access(false, 3)], NumClass::Any, false, 12, 1200, 4).unwrap();
        assert_eq!((raw_layout(&bind), why(&bind), info.lead), (Some(raw_word(3, 4, RawKind::Float).unwrap()), Some(refusal::TEXEL_OFFSET_ALIGNMENT), 0));
        // ... and an offset that is not a dword multiple is the named refusal either way.
        assert_eq!(texel_view(&l, &all, &vsharp(74), &[&access(false, 3)], NumClass::Any, false, 12, 1200, 6).unwrap_err(), refusal::TEXEL_OFFSET_ALIGNMENT);
    }


    /// desc-0155, desc-0157: a V# whose TYPE is not 0 or that has a bit set no source lists is a named refusal in every path that reads a V# for
    /// a typed access or a swizzled layout; the three fields read and ignored (CACHE_SWIZZLE, RESOURCE_LEVEL, LLC_NOALLOC; desc-0128, desc-0149,
    /// desc-0150) leave every answer of every one of those paths as it was.
    #[test]
    fn a_v_sharp_with_a_type_or_an_unlisted_bit_is_refused_by_name_and_the_ignored_fields_change_nothing() {
        use rdna::translate::fmtplan::{AttrFetch, UnpackFetch};
        let l = Limits::GUARANTEED;
        let all = |_: vk::Format, _: vk::FormatFeatureFlags| true;
        let none = |_: vk::Format, _: vk::FormatFeatureFlags| false;
        let with = |w1: u32, w3: u32| {
            let mut v = vsharp(56);
            v.raw = [0x1000, w1, 1200, w3];
            v
        };
        let attr = AttrFetch { pc: 0, res: 0, location: 0, class: NumClass::Any, comps: 4, instance: false, base: None, offset: 0, own_format: None };
        let unpack = UnpackFetch { pc: 0, res: 0, unpack: rdna::translate::fmtplan::Unpack::Unorm8x4, comps: 4 };
        // One answer per path, for a V# of these words.
        let answer = |v: &crate::gpu::desc::Vsharp| {
            let (a, b, c) = (v_sharp_fields(v), unpacked_ok(v, &[&unpack]), attribute_swizzle(v, &[&attr]).map(|_| ()));
            let view = texel_view(&l, &all, v, &[&access(false, 4)], NumClass::Any, false, 4, 400, 0).map(|r| (r.1, r.2.count));
            let raw = texel_view(&l, &none, v, &[&access(false, 4)], NumClass::Any, false, 4, 400, 0).map(|r| (r.1, r.2.count));
            let bytes = swizzled_bytes(v, None, 32);
            (a, b, c, view, raw, bytes)
        };
        let plain = answer(&with(0, 0));
        assert_eq!((plain.0, plain.1, plain.2), (Ok(()), Ok(()), Ok(())));
        assert!(plain.3.is_ok() && plain.4.is_ok());
        // Must change nothing: every value of the three ignored fields, and every one at once.
        for cs in [0u32, 1] {
            for level in [0u32, 1] {
                for llc in 0..4u32 {
                    assert_eq!(answer(&with(cs << 30, level << 24 | llc << 26)), plain, "cache_swizzle {cs} level {level} llc {llc}");
                }
            }
        }
        // TYPE 1, 2, 3 and each unlisted bit refuse in every path that reads the V#.
        for (w3, name) in [(1u32 << 30, refusal::TYPE_NOT_BUFFER), (2 << 30, refusal::TYPE_NOT_BUFFER), (3 << 30, refusal::TYPE_NOT_BUFFER), (1 << 19, refusal::WORDS_UNMAPPED), (1 << 20, refusal::WORDS_UNMAPPED), (1 << 25, refusal::WORDS_UNMAPPED)] {
            let a = answer(&with(0, w3));
            assert_eq!((a.0, a.1, a.2), (Err(name), Err(name), Err(name)), "word 3 {w3:#x}");
            assert_eq!((a.3, a.4, a.5), (Err(name), Err(name), Err(name)), "word 3 {w3:#x}");
            assert_eq!(raw_attribute(&l, &with(0, w3), &[&attr], 4, 400, 0).unwrap_err(), name);
        }
    }

    /// fmt-0332, fmt-0362 to 0381, fmt-0410, desc-0139 to desc-0142: the V# and MTBUF formats with no Vulkan format and no raw layout of the
    /// translator are refused by name. Names and values: RDNA2 ISA Table 47 (ids 0, 43 to 45 and 48 to 49 of this list; the table has no
    /// rows for 30 to 35, 37 to 42, 46 and 47) and Mesa `gfx10-rsrc.json` `GFX10_FORMAT` (all of them). Names list the components from the most
    /// significant bits down (`rdna::format`), so `10_11_11` has its 11-bit X at bit 0, `11_11_10` its 10-bit X at bit 0 and `10_10_10_2` its
    /// 2-bit X at bit 0. The Vulkan packed formats ("Formats", `VK_FORMAT_B10G11R11_UFLOAT_PACK32`: 11-bit R at bits 0..10, 11-bit G, 10-bit B;
    /// `VK_FORMAT_A2B10G10R10_*_PACK32`: 2-bit A at bits 30..31) cover 10_11_11 FLOAT (36) and 2_10_10_10 (50 to 55) only: none has an unsigned
    /// normalized, signed normalized, scaled or integer 10_11_11 or 11_11_10 element, a float 11_11_10 element (10-bit X) or a 10_10_10_2 element
    /// (2-bit X). The ids 78 to 127 have no name in either source. The formats that map (36, 50 to 55, and every other served id) are
    /// checked unchanged.
    #[test]
    fn a_packed_buffer_format_with_no_vulkan_texel_format_takes_the_raw_route_and_an_unnamed_id_is_refused() {
        use rdna::translate::fmtplan::{raw_word_of, raw_word_packed, RawKind, RawPacked};
        let named: [(u16, &str, RawPacked, RawKind); 19] = [
            (30, "10_11_11_UNORM", RawPacked::F10_11_11, RawKind::Unorm), (31, "10_11_11_SNORM", RawPacked::F10_11_11, RawKind::Snorm),
            (32, "10_11_11_USCALED", RawPacked::F10_11_11, RawKind::Uscaled), (33, "10_11_11_SSCALED", RawPacked::F10_11_11, RawKind::Sscaled),
            (34, "10_11_11_UINT", RawPacked::F10_11_11, RawKind::Uint), (35, "10_11_11_SINT", RawPacked::F10_11_11, RawKind::Sint),
            (37, "11_11_10_UNORM", RawPacked::P11_11_10, RawKind::Unorm), (38, "11_11_10_SNORM", RawPacked::P11_11_10, RawKind::Snorm),
            (39, "11_11_10_USCALED", RawPacked::P11_11_10, RawKind::Uscaled), (40, "11_11_10_SSCALED", RawPacked::P11_11_10, RawKind::Sscaled),
            (41, "11_11_10_UINT", RawPacked::P11_11_10, RawKind::Uint), (42, "11_11_10_SINT", RawPacked::P11_11_10, RawKind::Sint),
            (43, "11_11_10_FLOAT", RawPacked::P11_11_10, RawKind::Float), (44, "10_10_10_2_UNORM", RawPacked::P10_10_10_2, RawKind::Unorm),
            (45, "10_10_10_2_SNORM", RawPacked::P10_10_10_2, RawKind::Snorm), (46, "10_10_10_2_USCALED", RawPacked::P10_10_10_2, RawKind::Uscaled),
            (47, "10_10_10_2_SSCALED", RawPacked::P10_10_10_2, RawKind::Sscaled), (48, "10_10_10_2_UINT", RawPacked::P10_10_10_2, RawKind::Uint),
            (49, "10_10_10_2_SINT", RawPacked::P10_10_10_2, RawKind::Sint),
        ];
        // Device facts as offered (a made-up report each): a card that offers every texel format, one that offers none; the result is the same.
        let cards: [&dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool; 2] = [&|_, _| true, &|_, _| false];
        for (id, name, packed, kind) in named {
            let f = format::gfx10(id).unwrap();
            assert_eq!(f.name, name, "format {id}");
            // (Vulkan has no buffer format of these bit orders; the raw route unpacks them: `native_format` gives them `vk::Format::UNDEFINED`.)
            assert!(vulkan(id).is_none(), "format {id} {name}");
            assert_eq!(raw_word_of(id), Some((raw_word_packed(packed, kind), kind)), "format {id} {name}");
            for dst in [IDENTITY, 0] {
                for used in 1..=4u8 {
                    let m = map_used(id, dst, used).unwrap_or_else(|e| panic!("format {id} {name}: {e}"));
                    assert_eq!((m.format, m.bytes, m.comps as usize), (vk::Format::UNDEFINED, 4, f.components()), "format {id} {name}");
                    assert_eq!(m.class, class_of(id).unwrap(), "format {id} {name}");
                }
            }
            // The texel route takes the raw side of its layout, for a load and a store, whatever the card offers; the view's refusal is the name.
            let v = vsharp(id);
            for card in cards {
                for store in [false, true] {
                    let (bind, class, info) = texel_view(&Limits::GUARANTEED, card, &v, &[&access(store, f.components() as u8)], NumClass::Any, store, 4, 400, 0)
                        .unwrap_or_else(|e| panic!("format {id} {name}: {e}"));
                    assert_eq!(bind, TexelBind::Raw { layout: raw_word_packed(packed, kind), view_refusal: refusal::FORMAT_UNSUPPORTED }, "format {id} {name}");
                    assert_eq!(class, class_of(id).unwrap());
                    assert_eq!((info.stride, info.index_scale, info.count), (4, 4, 100), "format {id} {name}");
                }
            }
        }
        // Id 0 is no format: an unbound resource that binds the null slot (`an_unbound_v_sharp_binds_the_null_slot_for_loads_and_stores`).
        assert!(format::gfx10(0).is_none());
        // The 7-bit values neither source names stay refused by name, for a view the card offers or not.
        for id in 78..128u16 {
            assert!(format::gfx10(id).is_none() && vulkan(id).is_none() && raw_word_of(id).is_none(), "format {id}");
            assert_eq!(map(id, IDENTITY).unwrap_err(), refusal::FORMAT_UNSUPPORTED, "format {id}");
            for card in cards {
                assert_eq!(texel_view(&Limits::GUARANTEED, card, &vsharp(id), &[&access(false, 4)], NumClass::Any, false, 4, 400, 0).unwrap_err(), refusal::FORMAT_UNSUPPORTED, "format {id}");
            }
        }
        // Must change nothing: the packed formats the engine served before keep their Vulkan format and raw layout, and the view of a card that offers it.
        for id in [36u16, 50, 51, 52, 53, 54, 55] {
            assert!(vulkan(id).is_some() && map(id, IDENTITY).is_ok_and(|m| m.format != vk::Format::UNDEFINED) && raw_word_of(id).is_some(), "format {id}");
            let (bind, _, _) = texel_view(&Limits::GUARANTEED, &|_, _| true, &vsharp(id), &[&access(false, 4)], NumClass::Any, false, 4, 400, 0).unwrap();
            assert!(matches!(bind, TexelBind::View { .. }), "format {id}");
        }
    }

    /// covdesc2v R9 (COVDESC-0037): a DST_SEL component of 2 or 3 (not defined by Table 37: "0=0, 1=1, 4=R, 5=G, 6=B, 7=A") reads as the constant 1
    /// (`dst_sel_2_3_read_one`, PAL `SQ_SEL_N_BC_1 = 2`, `SQ_SEL_RESERVED_1 = 3`): the format maps as it does with SEL_1 in that component, for every
    /// component and every `used`, and a load applies the 1 as the load's swizzle word where the unit's own component would not give it.
    #[test]
    fn dst_sel_2_and_3_read_one() {
        for comp in 0..4u32 {
            for bad in [2u16, 3] {
                let dst = (IDENTITY & !(7 << (3 * comp))) | bad << (3 * comp);
                let one = (IDENTITY & !(7 << (3 * comp))) | 1 << (3 * comp);
                assert_eq!(crate::gpu::desc::effective_dst_sel(dst), one, "component {comp} value {bad}");
                for used in 1..=4u8 {
                    assert_eq!(map_used(56, dst, used), map_used(56, one, used), "component {comp} value {bad} used {used}");
                    assert_eq!(map_used(56, dst, used).map(|m| m.for_load(dst, used)), map_used(56, one, used).map(|m| m.for_load(one, used)));
                }
            }
            for good in [0u16, 1, 4, 5, 6, 7] {
                let dst = (IDENTITY & !(7 << (3 * comp))) | good << (3 * comp);
                assert_eq!(crate::gpu::desc::effective_dst_sel(dst), dst);
                assert!(map_used(56, dst, 4).is_ok(), "component {comp} value {good}");
            }
        }
        // A V# decoded from words carries the rule, its raw words stay as written.
        let v = crate::gpu::desc::Vsharp::decode(&[0, 0, 0, 0x9 << 0 | 0x7 << 12 | (2 << 6)]);
        assert_eq!(v.dst_sel & 0o7000, 0);
        assert_eq!((v.dst_sel >> 6) & 7, 1);
        assert_eq!((v.raw[3] >> 6) & 7, 2);
    }

    /// covdesc R1 (COVDESC-0038 and 0047): a V# of FORMAT 0 is an unbound resource (RDNA2 ISA 8.1.4 under Table 31: "that format has specific meaning
    /// (unbound resource), and for that case the data format is not replaced by the instruction's implied data format"; 8.1.8: "A resource set to
    /// all zeros acts as an unbound texture or buffer (return 0,0,0,0)"). The texel route binds the table's null slot with the empty range for
    /// every class the code asks, load and store, with or without a texel buffer offered for any format (Vulkan robustness2 `nullDescriptor`: a null
    /// texel buffer view reads zero and discards writes), and a SEL_1 select is the load's swizzle word (Table 35 note 1: an out-of-range read gives 1
    /// there). A class the code does not say with a SEL_1 select, and a DST_SEL of 2 or 3, stay named. A bound format keeps its result.
    #[test]
    fn an_unbound_v_sharp_binds_the_null_slot_for_loads_and_stores() {
        let l = Limits::GUARANTEED;
        let none = |_: vk::Format, _: vk::FormatFeatureFlags| false;
        let all = |_: vk::Format, _: vk::FormatFeatureFlags| true;
        let sel1_w = (IDENTITY & !(7 << 9)) | 1 << 9;
        for (class, format) in [(NumClass::Float, vk::Format::R32G32B32A32_SFLOAT), (NumClass::Uint, vk::Format::R32G32B32A32_UINT), (NumClass::Sint, vk::Format::R32G32B32A32_SINT)] {
            for supports in [&none as &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool, &all] {
                for store in [false, true] {
                    // Whatever the stride, range and offset the words state: nothing is bound.
                    let (bind, got, info) = texel_view(&l, supports, &vsharp(0), &[&access(store, 4)], class, store, 12, 1200, 4).unwrap();
                    assert_eq!((bind, got), (TexelBind::View { format, range: 0 }, class), "class {class:?} store {store}");
                    assert_eq!((info.count, info.bound, info.lead, info.back, info.swizzle), (0, 0, 0, 0, 0));
                    // A SEL_1 component: the load's swizzle word gives the 1, a store keeps none.
                    let mut v = vsharp(0);
                    v.dst_sel = sel1_w;
                    let (bind, _, info) = texel_view(&l, supports, &v, &[&access(store, 4)], class, store, 12, 1200, 0).unwrap();
                    assert_eq!(bind, TexelBind::View { format, range: 0 });
                    assert_eq!(info.swizzle, if store { 0 } else { (sel1_w ^ IDENTITY) & 0xFFF }, "class {class:?} store {store}");
                }
            }
        }
        // A class the code does not say is float; with a SEL_1 component among the taken ones it is named (no class to make the 1 in), and a
        // component the access does not take is not seen.
        let (bind, got, _) = texel_view(&l, &all, &vsharp(0), &[&access(false, 4)], NumClass::Any, false, 12, 1200, 0).unwrap();
        assert_eq!((bind, got), (TexelBind::View { format: vk::Format::R32G32B32A32_SFLOAT, range: 0 }, NumClass::Float));
        let mut v = vsharp(0);
        v.dst_sel = sel1_w;
        assert_eq!(texel_view(&l, &all, &v, &[&access(false, 4)], NumClass::Any, false, 12, 1200, 0).unwrap_err(), refusal::TEXEL_CLASS_MISMATCH);
        assert!(texel_view(&l, &all, &v, &[&access(false, 3)], NumClass::Any, false, 12, 1200, 0).is_ok());
        // DST_SEL 2 and 3 read as 1 (`dst_sel_2_3_read_one`), through an unbound V# too: the same bind and word as the SEL_1 select.
        let mut v2 = vsharp(0);
        v2.dst_sel = (IDENTITY & !7) | 2;
        let mut v1 = vsharp(0);
        v1.dst_sel = (IDENTITY & !7) | 1;
        assert_eq!(texel_view(&l, &all, &v2, &[&access(false, 4)], NumClass::Float, false, 12, 1200, 0), texel_view(&l, &all, &v1, &[&access(false, 4)], NumClass::Float, false, 12, 1200, 0));
        // Must change nothing: a bound format keeps its range and its view, and a format with no mapping stays refused.
        let (bind, _, info) = texel_view(&l, &all, &vsharp(56), &[&access(false, 4)], NumClass::Any, false, 4, 1200, 0).unwrap();
        assert!(matches!(bind, TexelBind::View { range, .. } if range != 0) && info.count != 0);
        assert_eq!(texel_view(&l, &all, &vsharp(78), &[&access(false, 4)], NumClass::Any, false, 4, 1200, 0).unwrap_err(), refusal::FORMAT_UNSUPPORTED);
        // (A packed 10_11_11 format has no Vulkan texel format: the raw route reads it, `a_packed_buffer_format_with_no_vulkan_texel_format_takes_the_raw_route...`.)
        assert!(matches!(texel_view(&l, &all, &vsharp(30), &[&access(false, 4)], NumClass::Any, false, 4, 1200, 0), Ok((TexelBind::Raw { .. }, ..))));
    }

    /// proof-0120: a raw texel buffer range that holds no whole element is `texel_range_empty` (the raw route has no null slot); the view route
    /// binds its null slot instead, unchanged.
    #[test]
    fn an_empty_raw_texel_range_is_named_and_a_view_binds_the_null_slot() {
        let l = Limits::GUARANTEED;
        let none = |_: vk::Format, _: vk::FormatFeatureFlags| false;
        let all = |_: vk::Format, _: vk::FormatFeatureFlags| true;
        assert_eq!(texel_view(&l, &none, &vsharp(56), &[&access(false, 4)], NumClass::Any, false, 4, 0, 0).unwrap_err(), refusal::TEXEL_RANGE_EMPTY);
        let (bind, _, info) = texel_view(&l, &all, &vsharp(56), &[&access(false, 4)], NumClass::Any, false, 4, 0, 0).unwrap();
        assert!(matches!(bind, TexelBind::View { range: 0, .. }) && info.count == 0);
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
    fn an_unchecked_v_sharps_texel_view_holds_the_proven_bytes_and_counts_its_own_records() {
        use rdna::translate::fmtplan::TexelAccess;
        let access = TexelAccess { pc: 0, res: 0, store: false, class: NumClass::Any, comps: 4, idxen: true, offset: 0, dynamic: false, own_format: None };
        let supports = |_: vk::Format, _: vk::FormatFeatureFlags| true;
        let l = Limits::GUARANTEED;
        let vsharp = |oob: u8| {
            // 4 records of 4 bytes (format 56: 4 bytes an element), 16 bytes stated.
            let mut v = crate::gpu::desc::Vsharp::decode(&[0, 4 << 16, 4, u32::from(oob) << 28]);
            v.format = 56;
            v
        };
        let view = |l: &Limits, oob: u8, len: u64| texel_view(l, &supports, &vsharp(oob), &[&access], NumClass::Any, false, 4, len, 0).map(|(b, _, i)| (if let TexelBind::View { range, .. } = b { range } else { u64::MAX }, i.count, i.bound));
        // Select 1: the index check counts the 4 records; the view holds the 4096-byte run (1024 elements).
        assert_eq!(view(&l, 1, 4096), Ok((4096, 4, 1024)));
        // Select 2: no index check: the run is what is counted and held.
        assert_eq!(view(&l, 2, 4096), Ok((4096, 1024, 1024)));
        // A run that ends inside a record (the last access reaches 4 of its 16 bytes, here records of 4 bytes cut at 4096 + 2 is not a whole
        // element: the view holds the whole elements): the record still passes the V#'s own index check, so it is counted.
        let strided = |len: u64| {
            let mut v = crate::gpu::desc::Vsharp::decode(&[0, 16 << 16, 100, 2 << 28]);
            v.format = 56;
            texel_view(&l, &supports, &v, &[&access], NumClass::Any, false, 16, len, 0).map(|(_, _, i)| (i.count, i.bound))
        };
        // 52 bytes of 16-byte records and 4-byte elements: 4 records (the fourth is cut), 4 elements each, 13 elements held.
        assert_eq!(strided(52), Ok((16, 13)));
        assert_eq!(strided(64), Ok((16, 16)));
        // A checked V# (select 0, 3): its stated bytes are the range and nothing is bound beyond them.
        assert_eq!(view(&l, 0, 16), Ok((16, 4, 0)));
        // A run over the device's most texel elements is cut, not refused (a lane past the cut names itself); a checked V# over it is refused.
        let small = Limits { max_texel_elements: 100, ..Limits::GUARANTEED };
        // (A format with a raw layout reads the whole run by device address instead: `what_a_view_cannot_serve_is_the_raw_route_by_rule`. The
        // sRGB formats have none: their run is cut, and a checked V# over the limit is the named refusal.)
        let srgb = |oob: u8, len: u64| {
            let mut v = vsharp(oob);
            v.format = 130;
            texel_view(&small, &supports, &v, &[&access], NumClass::Any, false, 4, len, 0).map(|(b, _, i)| (if let TexelBind::View { range, .. } = b { range } else { u64::MAX }, i.bound))
        };
        assert_eq!(srgb(2, 400), Ok((400, 100)));
        assert_eq!(srgb(2, 404), Err(refusal::TEXEL_RANGE_OVER_LIMIT));
        assert_eq!(srgb(0, 4096), Err(refusal::TEXEL_RANGE_OVER_LIMIT));
    }

    /// A raw texel buffer's bind word carries the flag too: the layout field of every raw format ends below bit 30.
    #[test]
    fn a_raw_bind_word_carries_the_unchecked_flag_above_its_layout_field() {
        use rdna::translate::{FMT_RAW, FMT_RAW_SHIFT, FMT_UNCHECKED};
        for id in 0..=u16::from(u8::MAX) {
            let Some((layout, _)) = rdna::translate::fmtplan::raw_word_of(id) else { continue };
            let plain = bind_word_raw(Some(1), 0x123, layout, false);
            let flagged = bind_word_raw(Some(1), 0x123, layout, true);
            assert_eq!((plain & FMT_UNCHECKED, flagged), (0, plain | FMT_UNCHECKED), "format {id}");
            assert_eq!((plain & FMT_RAW != 0, plain >> FMT_RAW_SHIFT), (true, layout), "format {id}");
        }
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
