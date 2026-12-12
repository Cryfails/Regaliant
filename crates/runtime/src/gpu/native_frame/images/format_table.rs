//! Native format facts for RDNA2 T#/V# and CB/DB register consumers.
//!
//! Guest IDs follow AMD RDNA2 ISA Table 47 and Mesa's GFX10_FORMAT names
//! in gfx10-rsrc.json (the AddrLib enumeration uses different ordinals).
//! Vulkan Formats defines each component order and says that a texel block
//! of an uncompressed format is a single texel.

use ash::vk;
use rdna::format::Num;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Block {
    pub width: u32,
    pub height: u32,
    pub bytes: u32,
}

impl Block {
    pub fn area_bytes(self, width: u32, height: u32) -> Option<u64> {
        u64::from(width.div_ceil(self.width))
            .checked_mul(u64::from(height.div_ceil(self.height)))?
            .checked_mul(u64::from(self.bytes))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    Uncompressed(u32),
    Bc1Rgb,
    Bc1Rgba,
    Bc2,
    Bc3,
    Bc4,
    Bc5,
    Bc6,
    Bc7,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Color {
    pub kind: Num,
    pub channels: u8,
    pub block: Block,
    pub class: Class,
}

impl Color {
    pub fn compressed(self) -> bool {
        !matches!(self.class, Class::Uncompressed(_))
    }
}

// Each Vulkan color fact is declared once. Image and buffer admission are
// independent projections. Each row lists number kind, bytes per block and
// component count (Vulkan Formats). Optional image candidates carry their
// stored channel order and required device capability in vkformat.
macro_rules! colors {
    (
        shared { $( $shared_id:literal => $shared:ident, $shared_num:ident, $shared_bytes:literal, $shared_channels:literal; )* }
        sampled { $( $image_id:literal => $image:ident, $image_num:ident, $image_block:ident, $image_bytes:literal, $image_channels:literal; )* }
        buffer { $( $buffer_id:literal => $buffer:ident, $buffer_num:ident, $buffer_bytes:literal, $buffer_channels:literal; )* }
        other { $( $reverse:ident, $reverse_num:ident, $reverse_block:ident, $reverse_bytes:literal, $reverse_channels:literal; )* }
    ) => {
        pub(crate) fn base_format(id: u16) -> Option<vk::Format> {
            match id {
                $( $shared_id => Some(vk::Format::$shared), )*
                $( $image_id => Some(vk::Format::$image), )*
                _ => None,
            }
        }

        pub(crate) fn buffer_format(id: u16) -> Option<vk::Format> {
            match id {
                $( $shared_id => Some(vk::Format::$shared), )*
                $( $buffer_id => Some(vk::Format::$buffer), )*
                _ => None,
            }
        }

        pub(crate) fn color(format: vk::Format) -> Option<Color> {
            match format {
                $( vk::Format::$shared => Some(row(Num::$shared_num, Class::Uncompressed($shared_bytes), $shared_bytes, $shared_channels)), )*
                $( vk::Format::$image => Some(row(Num::$image_num, class!($image_block, $image_bytes), $image_bytes, $image_channels)), )*
                $( vk::Format::$buffer => Some(row(Num::$buffer_num, Class::Uncompressed($buffer_bytes), $buffer_bytes, $buffer_channels)), )*
                $( vk::Format::$reverse => Some(row(Num::$reverse_num, class!($reverse_block, $reverse_bytes), $reverse_bytes, $reverse_channels)), )*
                _ => None,
            }
        }
    };
}

macro_rules! class {
    (Plain, $bytes:literal) => { Class::Uncompressed($bytes) };
    ($block:ident, $bytes:literal) => { Class::$block };
}

fn row(kind: Num, class: Class, bytes: u32, channels: u8) -> Color {
    let side = if matches!(class, Class::Uncompressed(_)) { 1 } else { 4 };
    Color { kind, channels, block: Block { width: side, height: side, bytes }, class }
}

colors! {
    shared {
        1 => R8_UNORM, Unorm, 1, 1;
        2 => R8_SNORM, Snorm, 1, 1;
        5 => R8_UINT, Uint, 1, 1;
        6 => R8_SINT, Sint, 1, 1;
        7 => R16_UNORM, Unorm, 2, 1;
        8 => R16_SNORM, Snorm, 2, 1;
        11 => R16_UINT, Uint, 2, 1;
        12 => R16_SINT, Sint, 2, 1;
        13 => R16_SFLOAT, Float, 2, 1;
        14 => R8G8_UNORM, Unorm, 2, 2;
        15 => R8G8_SNORM, Snorm, 2, 2;
        18 => R8G8_UINT, Uint, 2, 2;
        19 => R8G8_SINT, Sint, 2, 2;
        20 => R32_UINT, Uint, 4, 1;
        21 => R32_SINT, Sint, 4, 1;
        22 => R32_SFLOAT, Float, 4, 1;
        23 => R16G16_UNORM, Unorm, 4, 2;
        24 => R16G16_SNORM, Snorm, 4, 2;
        27 => R16G16_UINT, Uint, 4, 2;
        28 => R16G16_SINT, Sint, 4, 2;
        29 => R16G16_SFLOAT, Float, 4, 2;
        36 => B10G11R11_UFLOAT_PACK32, Float, 4, 3;
        50 => A2B10G10R10_UNORM_PACK32, Unorm, 4, 4;
        54 => A2B10G10R10_UINT_PACK32, Uint, 4, 4;
        56 => R8G8B8A8_UNORM, Unorm, 4, 4;
        57 => R8G8B8A8_SNORM, Snorm, 4, 4;
        60 => R8G8B8A8_UINT, Uint, 4, 4;
        61 => R8G8B8A8_SINT, Sint, 4, 4;
        62 => R32G32_UINT, Uint, 8, 2;
        63 => R32G32_SINT, Sint, 8, 2;
        64 => R32G32_SFLOAT, Float, 8, 2;
        65 => R16G16B16A16_UNORM, Unorm, 8, 4;
        66 => R16G16B16A16_SNORM, Snorm, 8, 4;
        69 => R16G16B16A16_UINT, Uint, 8, 4;
        70 => R16G16B16A16_SINT, Sint, 8, 4;
        71 => R16G16B16A16_SFLOAT, Float, 8, 4;
        75 => R32G32B32A32_UINT, Uint, 16, 4;
        76 => R32G32B32A32_SINT, Sint, 16, 4;
        77 => R32G32B32A32_SFLOAT, Float, 16, 4;
        128 => R8_SRGB, Srgb, 1, 1;
        129 => R8G8_SRGB, Srgb, 2, 2;
        130 => R8G8B8A8_SRGB, Srgb, 4, 4;
    }
    sampled {
        132 => E5B9G9R9_UFLOAT_PACK32, Float, Plain, 4, 3;
        133 => B5G6R5_UNORM_PACK16, Unorm, Plain, 2, 3;
        169 => BC1_RGBA_UNORM_BLOCK, Unorm, Bc1Rgba, 8, 4;
        170 => BC1_RGBA_SRGB_BLOCK, Srgb, Bc1Rgba, 8, 4;
        171 => BC2_UNORM_BLOCK, Unorm, Bc2, 16, 4;
        172 => BC2_SRGB_BLOCK, Srgb, Bc2, 16, 4;
        173 => BC3_UNORM_BLOCK, Unorm, Bc3, 16, 4;
        174 => BC3_SRGB_BLOCK, Srgb, Bc3, 16, 4;
        175 => BC4_UNORM_BLOCK, Unorm, Bc4, 8, 1;
        176 => BC4_SNORM_BLOCK, Snorm, Bc4, 8, 1;
        177 => BC5_UNORM_BLOCK, Unorm, Bc5, 16, 2;
        178 => BC5_SNORM_BLOCK, Snorm, Bc5, 16, 2;
        179 => BC6H_UFLOAT_BLOCK, Float, Bc6, 16, 3;
        180 => BC6H_SFLOAT_BLOCK, Float, Bc6, 16, 3;
        181 => BC7_UNORM_BLOCK, Unorm, Bc7, 16, 4;
        182 => BC7_SRGB_BLOCK, Srgb, Bc7, 16, 4;
    }
    buffer {
        3 => R8_USCALED, Uscaled, 1, 1;
        4 => R8_SSCALED, Sscaled, 1, 1;
        9 => R16_USCALED, Uscaled, 2, 1;
        10 => R16_SSCALED, Sscaled, 2, 1;
        16 => R8G8_USCALED, Uscaled, 2, 2;
        17 => R8G8_SSCALED, Sscaled, 2, 2;
        25 => R16G16_USCALED, Uscaled, 4, 2;
        26 => R16G16_SSCALED, Sscaled, 4, 2;
        51 => A2B10G10R10_SNORM_PACK32, Snorm, 4, 4;
        52 => A2B10G10R10_USCALED_PACK32, Uscaled, 4, 4;
        53 => A2B10G10R10_SSCALED_PACK32, Sscaled, 4, 4;
        55 => A2B10G10R10_SINT_PACK32, Sint, 4, 4;
        58 => R8G8B8A8_USCALED, Uscaled, 4, 4;
        59 => R8G8B8A8_SSCALED, Sscaled, 4, 4;
        67 => R16G16B16A16_USCALED, Uscaled, 8, 4;
        68 => R16G16B16A16_SSCALED, Sscaled, 8, 4;
        72 => R32G32B32_UINT, Uint, 12, 3;
        73 => R32G32B32_SINT, Sint, 12, 3;
        74 => R32G32B32_SFLOAT, Float, 12, 3;
    }
    other {
        B8G8R8A8_UNORM, Unorm, Plain, 4, 4;
        B8G8R8A8_SNORM, Snorm, Plain, 4, 4;
        B8G8R8A8_USCALED, Uscaled, Plain, 4, 4;
        B8G8R8A8_SSCALED, Sscaled, Plain, 4, 4;
        B8G8R8A8_UINT, Uint, Plain, 4, 4;
        B8G8R8A8_SINT, Sint, Plain, 4, 4;
        B8G8R8A8_SRGB, Srgb, Plain, 4, 4;
        A8B8G8R8_UNORM_PACK32, Unorm, Plain, 4, 4;
        A8B8G8R8_SRGB_PACK32, Srgb, Plain, 4, 4;
        A2R10G10B10_UNORM_PACK32, Unorm, Plain, 4, 4;
        A2R10G10B10_UINT_PACK32, Uint, Plain, 4, 4;
        A4B4G4R4_UNORM_PACK16, Unorm, Plain, 2, 4;
        R4G4B4A4_UNORM_PACK16, Unorm, Plain, 2, 4;
        A1B5G5R5_UNORM_PACK16_KHR, Unorm, Plain, 2, 4;
        A1R5G5B5_UNORM_PACK16, Unorm, Plain, 2, 4;
        R5G5B5A1_UNORM_PACK16, Unorm, Plain, 2, 4;
        BC1_RGB_UNORM_BLOCK, Unorm, Bc1Rgb, 8, 3;
        BC1_RGB_SRGB_BLOCK, Srgb, Bc1Rgb, 8, 3;
    }
}

pub(crate) fn guest(id: u16) -> Option<rdna::format::Format> {
    (id < 512).then(|| rdna::format::gfx10(id)).flatten()
}

pub(crate) fn is_integer_color(format: vk::Format) -> bool {
    color(format).is_some_and(|c| matches!(c.kind, Num::Uint | Num::Sint))
}

pub(crate) fn bgra(format: vk::Format) -> Option<vk::Format> {
    use vk::Format as F;
    Some(match format {
        F::R8G8B8A8_UNORM => F::B8G8R8A8_UNORM,
        F::R8G8B8A8_SNORM => F::B8G8R8A8_SNORM,
        F::R8G8B8A8_USCALED => F::B8G8R8A8_USCALED,
        F::R8G8B8A8_SSCALED => F::B8G8R8A8_SSCALED,
        F::R8G8B8A8_UINT => F::B8G8R8A8_UINT,
        F::R8G8B8A8_SINT => F::B8G8R8A8_SINT,
        F::R8G8B8A8_SRGB => F::B8G8R8A8_SRGB,
        _ => return None,
    })
}

pub(crate) fn srgb_twin(format: vk::Format) -> Option<vk::Format> {
    use vk::Format as F;
    Some(match format {
        F::R8_UNORM => F::R8_SRGB,
        F::R8G8_UNORM => F::R8G8_SRGB,
        F::R8G8B8A8_UNORM => F::R8G8B8A8_SRGB,
        F::B8G8R8A8_UNORM => F::B8G8R8A8_SRGB,
        F::A8B8G8R8_UNORM_PACK32 => F::A8B8G8R8_SRGB_PACK32,
        F::BC1_RGB_UNORM_BLOCK => F::BC1_RGB_SRGB_BLOCK,
        F::BC1_RGBA_UNORM_BLOCK => F::BC1_RGBA_SRGB_BLOCK,
        F::BC2_UNORM_BLOCK => F::BC2_SRGB_BLOCK,
        F::BC3_UNORM_BLOCK => F::BC3_SRGB_BLOCK,
        F::BC7_UNORM_BLOCK => F::BC7_SRGB_BLOCK,
        _ => return None,
    })
}

/// Mesa gfx10 ColorFormat and SurfaceNumber enums plus Linux's gfx10.3
/// CB_COLOR0_INFO register masks. Mesa si_translate_colorswap maps XYZW
/// to STD and ZYXW to ALT. Vulkan packed formats specify the bit order.
pub(crate) fn color_target(layout: u32, kind: u32, swap: u32) -> Result<vk::Format, &'static str> {
    use vk::Format as F;
    if layout > 31 || kind > 7 || swap > 3 {
        return Err("color format, number type or swap is wider than its field");
    }
    let id = match (layout, kind) {
        (1, 0) => 1, (1, 1) => 2, (1, 4) => 5, (1, 5) => 6, (1, 6) => 128,
        (2, 0) => 7, (2, 1) => 8, (2, 4) => 11, (2, 5) => 12, (2, 7) => 13,
        (3, 0) => 14, (3, 1) => 15, (3, 4) => 18, (3, 5) => 19, (3, 6) => 129,
        (4, 4) => 20, (4, 5) => 21, (4, 7) => 22,
        (5, 0) => 23, (5, 1) => 24, (5, 4) => 27, (5, 5) => 28, (5, 7) => 29,
        (6, 7) => 36,
        (9, 0) => 50, (9, 4) => 54,
        (10, 0) => 56, (10, 1) => 57, (10, 4) => 60, (10, 5) => 61, (10, 6) => 130,
        (11, 4) => 62, (11, 5) => 63, (11, 7) => 64,
        (12, 0) => 65, (12, 1) => 66, (12, 4) => 69, (12, 5) => 70, (12, 7) => 71,
        (14, 4) => 75, (14, 5) => 76, (14, 7) => 77,
        (16, 0) => 133,
        _ => return Err("color format and number type pair is not admitted"),
    };
    match (swap, id) {
        (0, id) => base_format(id).ok_or("color format and number type pair is not admitted"),
        (1, 56) => Ok(F::B8G8R8A8_UNORM),
        (1, 130) => Ok(F::B8G8R8A8_SRGB),
        (1, 50) => Ok(F::A2R10G10B10_UNORM_PACK32),
        _ => Err("component swap is not admitted for this color format"),
    }
}

/// Mesa gfx10 DB_Z_INFO.ZFormat and DB_STENCIL_INFO.StencilFormat.
/// Known Vulkan aspects do not admit a guest bind or prove its layout.
pub(crate) fn depth_target(zfmt: u32, stencil: bool) -> Result<vk::Format, &'static str> {
    use vk::Format as F;
    match (zfmt, stencil) {
        (0, false) => Err("no depth or stencil surface"),
        (0, true) => Ok(F::S8_UINT),
        (1, false) => Ok(F::D16_UNORM),
        (1, true) => Ok(F::D16_UNORM_S8_UINT),
        (2, _) => Err("Z_24 depth format is not admitted"),
        (3, false) => Ok(F::D32_SFLOAT),
        (3, true) => Ok(F::D32_SFLOAT_S8_UINT),
        _ => Err("depth Z format is wider than its 2 bit field"),
    }
}

/// `depth_target` as the native engine reads it: DB_Z_INFO.FORMAT 2 (Z_24) is mapped too, with stencil as D24_UNORM_S8_UINT and (covdbz3) alone as
/// `X8_D24_UNORM_PACK32`, so every depth-bearing pair of the 2 bit field maps (the element, size and device check are `target_depth_bytes` and
/// `depth_formats::held`). The sealed branch `draw.depth.bind_format.unmapped_depth` is therefore unreachable by a bound surface (the only pair it
/// served, Z_24 alone, maps, and (0, no stencil) is unbound and never asked); it is closed by the branch proof
/// `covdbz3_depth_only_unmapped_unreachable` (images/depth_format_proof.rs), named in `catalogue/retired.tsv` as a comment. `depth_target` keeps the
/// old table's meaning (the old direct path reads it and must not change); the native frame asks this one.
///
/// Z_24 (covdbz2, owner G391: no text under the coverage sources states the element, so the best evidence is named here). AMD's RDNA2 ISA
/// lists no depth-buffer element; Mesa `ac_descriptors.c` (`ac_init_gfx9_ds_surface`) writes Z_24 through the same fields as the others and
/// addrlib sizes a depth element by bytes (4 for Z_24). The element is taken as one 32-bit word with the unorm depth in bits 23:0 and bits
/// 31:24 unused, which is Vulkan `X8_D24_UNORM_PACK32` ("24 unsigned normalized bits in the depth component and, optionally, 8 bits that are
/// unused", Formats) and the depth aspect copy format of `D24_UNORM_S8_UINT` (Copies, Table 1: the depth aspect copies as
/// `X8_D24_UNORM_PACK32`). Mesa `u_format` Z24X8_UNORM is the same word (24-bit unorm, then 8 unused bits).
pub(crate) fn depth_target_pc(zfmt: u32, stencil: bool) -> Result<vk::Format, &'static str> {
    use vk::Format as F;
    match (zfmt, stencil) {
        // Z_24 with stencil maps to the combined format; Z_24 alone (covdbz3) maps to the 32-bit word with 24 unorm depth bits.
        (2, true) => Ok(F::D24_UNORM_S8_UINT),
        (2, false) => Ok(F::X8_D24_UNORM_PACK32),
        _ => depth_target(zfmt, stencil),
    }
}

/// The bytes of a depth texel of a target's guest layout: `guest_depth_bytes`, and 4 for the two Z_24 formats (see `depth_target_pc`).
/// A target's layout only: the guest transfer sites (`guest_depth_bytes`) keep a 24-bit packing unserved.
pub(crate) fn target_depth_bytes(format: vk::Format) -> Option<u32> {
    match format {
        vk::Format::X8_D24_UNORM_PACK32 | vk::Format::D24_UNORM_S8_UINT => Some(4),
        _ => guest_depth_bytes(format),
    }
}

#[derive(Clone, Copy)]
struct DepthStencil {
    depth: Option<Depth>,
    stencil: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Depth {
    D16,
    D24,
    D32,
}

fn depth_stencil(format: vk::Format) -> Option<DepthStencil> {
    use vk::Format as F;
    let (depth, stencil) = match format {
        F::D16_UNORM => (Some(Depth::D16), false),
        F::X8_D24_UNORM_PACK32 => (Some(Depth::D24), false),
        F::D32_SFLOAT => (Some(Depth::D32), false),
        F::S8_UINT => (None, true),
        F::D16_UNORM_S8_UINT => (Some(Depth::D16), true),
        F::D24_UNORM_S8_UINT => (Some(Depth::D24), true),
        F::D32_SFLOAT_S8_UINT => (Some(Depth::D32), true),
        _ => return None,
    };
    Some(DepthStencil { depth, stencil })
}

pub(crate) fn aspects(format: vk::Format) -> Option<vk::ImageAspectFlags> {
    use vk::ImageAspectFlags as A;
    if let Some(ds) = depth_stencil(format) {
        let depth = if ds.depth.is_some() { A::DEPTH } else { A::empty() };
        return Some(if ds.stencil { depth | A::STENCIL } else { depth });
    }
    color(format).map(|_| A::COLOR)
}

/// Vulkan Copies, Table 1: buffer data is "laid out as separate planes
/// rather than interleaved." This is the width of one copy plane.
pub(crate) fn aspect_bytes(format: vk::Format, aspect: vk::ImageAspectFlags) -> Option<u32> {
    use vk::ImageAspectFlags as A;
    match aspect {
        A::COLOR => Some(color(format)?.block.bytes),
        A::DEPTH => Some(match depth_stencil(format)?.depth? {
            Depth::D16 => 2,
            Depth::D24 | Depth::D32 => 4,
        }),
        A::STENCIL => depth_stencil(format)?.stencil.then_some(1),
        _ => None,
    }
}

/// Only these depth planes have an admitted guest transfer layout.
pub(crate) fn guest_depth_bytes(format: vk::Format) -> Option<u32> {
    if matches!(depth_stencil(format)?.depth?, Depth::D24) {
        return None;
    }
    aspect_bytes(format, vk::ImageAspectFlags::DEPTH)
}

/// Historical retirement estimate. Vulkan Formats allows "24 bits that
/// are unused" in D32S8. This value is only a budget estimate.
pub(crate) fn retirement_block(format: vk::Format) -> Option<Block> {
    if let Some(c) = color(format) {
        return Some(c.block);
    }
    let ds = depth_stencil(format)?;
    let bytes = match (ds.depth, ds.stencil) {
        (Some(Depth::D16), true) => 3,
        (Some(Depth::D32), true) => 8,
        (Some(Depth::D16), false) => 2,
        (Some(Depth::D24 | Depth::D32), _) => 4,
        (None, _) => 1,
    };
    Some(Block { width: 1, height: 1, bytes })
}

/// The engine's proved DB/T# view families (Mesa ZFormat and RDNA2 ISA
/// Table 47: 16_UNORM and 32_FLOAT). D24 is outside both families.
pub(crate) fn depth_family(format: vk::Format) -> &'static [vk::Format] {
    use vk::Format as F;
    match format {
        F::R16_UNORM | F::D16_UNORM | F::D16_UNORM_S8_UINT => &[F::D16_UNORM, F::D16_UNORM_S8_UINT],
        F::R32_SFLOAT | F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => &[F::D32_SFLOAT, F::D32_SFLOAT_S8_UINT],
        _ => &[],
    }
}

/// For an all-ones integer clear. Packed formats have distinct channel widths.
pub(crate) fn all_ones_uint(format: vk::Format) -> Option<[u32; 4]> {
    use vk::Format as F;
    Some(match format {
        F::A2B10G10R10_UINT_PACK32 | F::A2R10G10B10_UINT_PACK32 => [1023, 1023, 1023, 3],
        F::R8_UINT | F::R8G8_UINT | F::R8G8B8A8_UINT => [255; 4],
        F::R16_UINT | F::R16G16_UINT | F::R16G16B16A16_UINT => [65535; 4],
        F::R32_UINT | F::R32G32_UINT | F::R32G32B32_UINT | F::R32G32B32A32_UINT => [u32::MAX; 4],
        _ => return None,
    })
}

/// Vulkan "Format Compatibility Classes" groups the sizes of uncompressed
/// color formats and gives a distinct class to each BC encoding.
pub(crate) fn view_compatible(a: vk::Format, b: vk::Format) -> bool {
    color(a).zip(color(b)).is_some_and(|(a, b)| a.class == b.class)
}

/// Numeric frame-start snapshots use the comparator's supported color
/// formats and selected depth plane only. No BC decode is used there.
pub(crate) fn snapshot_plane(format: vk::Format) -> Option<(vk::ImageAspectFlags, u32)> {
    use vk::{Format as F, ImageAspectFlags as A};
    match format {
        F::D16_UNORM | F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => {
            aspect_bytes(format, A::DEPTH).map(|bytes| (A::DEPTH, bytes))
        }
        F::A2B10G10R10_UNORM_PACK32 | F::A2R10G10B10_UNORM_PACK32
        | F::A2B10G10R10_UINT_PACK32 | F::A2R10G10B10_UINT_PACK32
        | F::B10G11R11_UFLOAT_PACK32 => aspect_bytes(format, A::COLOR).map(|bytes| (A::COLOR, bytes)),
        F::E5B9G9R9_UFLOAT_PACK32 | F::A2B10G10R10_SNORM_PACK32 | F::A2B10G10R10_SINT_PACK32
        | F::A2B10G10R10_USCALED_PACK32 | F::A2B10G10R10_SSCALED_PACK32 | F::B5G6R5_UNORM_PACK16
        | F::A4B4G4R4_UNORM_PACK16 | F::R4G4B4A4_UNORM_PACK16 | F::A1B5G5R5_UNORM_PACK16_KHR
        | F::A1R5G5B5_UNORM_PACK16 | F::R5G5B5A1_UNORM_PACK16 | F::A8B8G8R8_UNORM_PACK32
        | F::A8B8G8R8_SRGB_PACK32 => None,
        _ => color(format).filter(|c| !c.compressed()).map(|c| (A::COLOR, c.block.bytes)),
    }
}
