//! The display format word, decoded by field.
//!
//! Two forms exist. The 32-bit SDK form has [`decode_sdk32`]; the 64-bit registration form (`sceVideoOutSetBufferAttribute2`) has
//! [`decode`] (the twelve public words, by field) and [`decide`] (what shows them on this device).
//!
//! ## The SDK form (32 bits): sourced
//! The PS4 SDK's `SceVideoOutPixelFormat` values, as published in the public SDK headers that OpenOrbis and shadPS4 carry
//! (shadPS4 `src/core/libraries/videoout/video_out.h`; OpenOrbis `include/orbis/_types/video.h` names
//! `ORBIS_VIDEO_OUT_PIXEL_FORMAT_A8B8G8R8_SRGB 0x80002200`):
//! ```text
//! SCE_VIDEO_OUT_PIXEL_FORMAT_A8R8G8B8_SRGB        = 0x80000000
//! SCE_VIDEO_OUT_PIXEL_FORMAT_A8B8G8R8_SRGB        = 0x80002200
//! SCE_VIDEO_OUT_PIXEL_FORMAT_A2R10G10B10          = 0x88060000
//! SCE_VIDEO_OUT_PIXEL_FORMAT_A2R10G10B10_SRGB     = 0x88000000
//! SCE_VIDEO_OUT_PIXEL_FORMAT_A2R10G10B10_BT2020_PQ= 0x88740000
//! SCE_VIDEO_OUT_PIXEL_FORMAT_A16R16G16B16_FLOAT   = 0xC1060000
//! SCE_VIDEO_OUT_PIXEL_FORMAT_YCBCR420_BT709       = 0x08322200
//! ```
//! A name lists the components from the high bits of the packed word to the low ones (as the Vulkan packed formats do), so
//! `A8R8G8B8` is the bytes B, G, R, A in memory (`B8G8R8A8_UNORM`), `A8B8G8R8` is `R8G8B8A8_UNORM`, and `A2R10G10B10` is
//! `A2R10G10B10_UNORM_PACK32`. `_SRGB` means the buffer holds sRGB-encoded values, which the swapchain shows as they are: the
//! UNORM format (the values are not converted) in `VK_COLOR_SPACE_SRGB_NONLINEAR_KHR`. `_BT2020_PQ` is Vulkan's
//! `VK_COLOR_SPACE_HDR10_ST2084_EXT` ("HDR10 (BT2020 color space) to be displayed using the SMPTE ST2084 Perceptual Quantizer
//! (PQ) EOTF"). The header names no transfer for `A2R10G10B10` and `A16R16G16B16_FLOAT`, and `YCBCR420` is not an RGB
//! buffer: those are refused by field. The 32-bit form is the table of a 32-bit attribute call; the 64-bit call takes [`decode`].
//!
//! ## The registration form (64 bits): the twelve public words
//! Source: etaHEN `Source Code/include/global.h` (the public SDK constants `SCE_VIDEO_OUT_PIXEL_FORMAT2_*`), twelve words:
//! ```text
//! R8_G8_B8_A8_SRGB 0x8000000022000000    B8_G8_R8_A8_SRGB 0x8000000000000000
//! R10_G10_B10_A2   0x8100000622000000    B10_G10_R10_A2   0x8100000600000000
//! R10_G10_B10_A2_SRGB 0x8100000022000000 B10_G10_R10_A2_SRGB 0x8100000000000000
//! R10_G10_B10_A2_BT2100_PQ 0x8100070422000000   B10_G10_R10_A2_BT2100_PQ 0x8100070400000000
//! R16_G16_B16_A16_FLOAT 0xC001000622000000      B16_G16_R16_A16_FLOAT 0xC001000600000000
//! R16_G16_B16_A16_FLOAT_FOR_BT2100_PQ 0xC001070722000000   B16_G16_R16_A16_FLOAT_FOR_BT2100_PQ 0xC001070700000000
//! ```
//! Read by field (the same cut at the byte and half-word borders for all twelve):
//!
//! | bits    | field          | values the twelve words take                                                       |
//! |---------|----------------|------------------------------------------------------------------------------------|
//! | 63..56  | `tag`          | size class: `0x80` 8-bit, `0x81` 10:10:10:2, `0xC0` 16-bit float (with `flags` `0x01`) |
//! | 55..48  | `flags`        | `0x00`, or `0x01` with the float class                                              |
//! | 47..32  | `colour_space` | transfer: `0x0000` sRGB-encoded, `0x0006` linear, `0x0704` PQ (BT.2100), `0x0707` float for PQ |
//! | 31..24  | `pixel_format` | channel order: `0x22` R first, `0x00` B first                                       |
//! | 23..0   | `low`          | `0x000000`                                                                          |
//!
//! The names (`R10_G10_B10_A2`) list the channels from the lowest bits of the packed word, so R first is
//! `A2B10G10R10_UNORM_PACK32` (R in bits 0 to 9) and B first is `A2R10G10B10_UNORM_PACK32`; 8-bit R first is `R8G8B8A8_UNORM`, B first
//! `B8G8R8A8_UNORM`; float R first is `R16G16B16A16_SFLOAT`. Vulkan has no `B16G16R16A16` format: the B-first float word is the same
//! `R16G16B16A16_SFLOAT` image shown through a red-blue swizzle ([`Decision::swap_rb`]).
//!
//! What shows each transfer (Vulkan, VK_EXT_swapchain_colorspace; the device fact enters only as the colour spaces the surface offers):
//! * `0x0000` sRGB-encoded: `SRGB_NONLINEAR` ("The display supports the sRGB color space ... non-linear transfer function"): the values
//!   as they are.
//! * `0x0006` linear: a float image goes to `EXTENDED_SRGB_LINEAR_EXT` ("scRGB ... linear") when the surface offers it; otherwise, and for
//!   every unorm image, the output pass encodes the values with the sRGB transfer function and the swapchain shows them in
//!   `SRGB_NONLINEAR` ([`Decision::encode_srgb`]).
//! * `0x0704` PQ: `HDR10_ST2084_EXT` (named fallback where it is not offered: [`Field::HdrNotOffered`]); the present path that carries it
//!   to the swapchain is [`Field::HdrNotCarried`].
//! * `0x0707` float for PQ: `EXTENDED_SRGB_LINEAR_EXT` when offered, else [`Field::HdrNotCarried`].
//!
//! A word outside these twelve is not refused: the buffer is the engine's own image and shows by that image's own Vulkan format
//! ([`DisplayLayout::of`]) as SDR (the SDK's `_SRGB` default), counted `display_word_unlisted`; each field whose value no public word
//! has is counted `display_word_field_unseen:<field>`. Only `colour_space` `0x0704` (HDR10 PQ, the game's HDR word) changes the
//! transfer; any other value is shown as SDR and counted `display_colour_space_assumed_sdr`. A listed word whose layout differs from
//! the image's is shown by the image's own format and counted `display_word_image_mismatch`. An image format that is not in
//! [`DisplayLayout`] is an unbuilt layout, not an unknown word: [`Field::ImageFormat`].
//!
//! Cost: a few shifts and compares per decision, no allocation; it runs once per flip. Counting a note is one relaxed add, and only a
//! word with a note pays it (the game's words have none).

use super::DisplayLayout;
use ash::vk;
use std::sync::atomic::{AtomicU64, Ordering};

/// The transfer of the values a display buffer holds, as the word names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transfer {
    /// Display-encoded (sRGB-nonlinear) values, shown as they are.
    Sdr,
    /// Linear values (`colour_space` `0x0006`).
    Linear,
    /// PQ-encoded BT.2020 values (HDR10).
    Hdr10Pq,
    /// Float values for PQ output (`colour_space` `0x0707`).
    Fp16Pq,
}

/// What a word says about the buffer: the channel layout and the transfer (the SDK form's answer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decoded {
    pub layout: DisplayLayout,
    pub transfer: Transfer,
}

/// Things worth a count that are not refusals: a bit set of the reasons [`decide_noted`] drew a word by its image's own format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Notes(pub u8);

impl Notes {
    pub const UNLISTED: Notes = Notes(1);
    pub const UNSEEN_TAG: Notes = Notes(1 << 1);
    pub const UNSEEN_FLAGS: Notes = Notes(1 << 2);
    pub const UNSEEN_COLOUR_SPACE: Notes = Notes(1 << 3);
    pub const UNSEEN_PIXEL_FORMAT: Notes = Notes(1 << 4);
    pub const UNSEEN_LOW: Notes = Notes(1 << 5);
    pub const ASSUMED_SDR: Notes = Notes(1 << 6);
    pub const IMAGE_MISMATCH: Notes = Notes(1 << 7);
    pub const NONE: Notes = Notes(0);

    pub fn has(self, other: Notes) -> bool {
        self.0 & other.0 == other.0 && other.0 != 0
    }
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl std::ops::BitOr for Notes {
    type Output = Notes;
    fn bitor(self, o: Notes) -> Notes {
        Notes(self.0 | o.0)
    }
}

/// The census names of the notes, in bit order.
pub const NOTE_NAMES: [&str; 8] = [
    "display_word_unlisted",
    "display_word_field_unseen:tag",
    "display_word_field_unseen:flags",
    "display_word_field_unseen:colour_space",
    "display_word_field_unseen:pixel_format",
    "display_word_field_unseen:low",
    "display_colour_space_assumed_sdr",
    "display_word_image_mismatch",
];

static NOTE_COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Counts each note of `notes` once (the first use of a name is logged). Called once per flip by the paths that show a word.
pub fn count(notes: Notes) {
    if notes.is_empty() {
        return;
    }
    for (i, name) in NOTE_NAMES.iter().enumerate() {
        if notes.0 & (1 << i) != 0 && NOTE_COUNTS[i].fetch_add(1, Ordering::Relaxed) == 0 {
            crate::info!("display word: {name} (counted; the buffer is shown by its image's own format)");
        }
    }
}

/// How many flips carried each note, in [`NOTE_NAMES`] order.
pub fn note_counts() -> [u64; 8] {
    std::array::from_fn(|i| NOTE_COUNTS[i].load(Ordering::Relaxed))
}

/// The notes as `name=count` tokens for a census row.
pub fn note_tokens() -> String {
    let c = note_counts();
    NOTE_NAMES.iter().zip(c).map(|(n, c)| format!("{n}={c}")).collect::<Vec<_>>().join(" ")
}

/// The field of a word, or of its use, that cannot be shown (the word's own fields are never refused: see [`Notes`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    /// The SDK form's `A2R10G10B10` and the like: the header names the format but no transfer.
    Transfer,
    /// An SDK form value that names no RGB display layout this engine shows.
    PixelFormat,
    /// The image's format is not a layout the display conversion builds (`DisplayLayout`).
    ImageFormat,
    /// An HDR word on a device that offers no HDR swapchain colour space (the named fallback: no picture, not SDR values).
    HdrNotOffered,
    /// An HDR word the present path cannot carry to the swapchain yet.
    HdrNotCarried,
    /// A linear word that needs the output pass's sRGB encode; the live present has no such pass yet (the final copy does it on the CPU).
    OutputPassNotBuilt,
    /// A word shown in a swapchain colour space other than `SRGB_NONLINEAR` (`EXTENDED_SRGB_LINEAR_EXT`): the live present's swapchain
    /// is made in `SRGB_NONLINEAR` or `HDR10_ST2084_EXT` only.
    SpaceNotCarried,
    /// A B-first float word needs a red-blue swizzle view; the live present blits the image itself.
    SwizzleViewNotBuilt,
}

impl Field {
    /// The refusal's name.
    pub fn name(self) -> &'static str {
        match self {
            Field::Transfer => "display_transfer:transfer",
            Field::PixelFormat => "display_transfer:pixel_format",
            Field::ImageFormat => "display_transfer:image_format",
            Field::HdrNotOffered => "display_transfer:hdr_colour_space_not_offered",
            Field::HdrNotCarried => "display_transfer:hdr_not_carried",
            Field::OutputPassNotBuilt => "display_transfer:output_pass_not_built",
            Field::SpaceNotCarried => "display_transfer:colour_space_not_carried",
            Field::SwizzleViewNotBuilt => "display_transfer:swizzle_view_not_built",
        }
    }
}

/// The SDK form: one `SceVideoOutPixelFormat` value of the public PS4 SDK headers (see the module doc).
pub fn decode_sdk32(word: u32) -> Result<Decoded, Field> {
    let d = |layout, transfer| Ok(Decoded { layout, transfer });
    match word {
        0x8000_0000 => d(DisplayLayout::Bgra8, Transfer::Sdr),
        0x8000_2200 => d(DisplayLayout::Rgba8, Transfer::Sdr),
        0x8800_0000 => d(DisplayLayout::A2R10G10B10, Transfer::Sdr),
        0x8874_0000 => d(DisplayLayout::A2R10G10B10, Transfer::Hdr10Pq),
        // Named by the header with no transfer.
        0x8806_0000 => Err(Field::Transfer),
        // A 16-bit float buffer has no display layout here; YCBCR420 is not RGB; any other value is not in the header.
        _ => Err(Field::PixelFormat),
    }
}

/// A 64-bit word cut into its fields (see the module doc for each field's values).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cut {
    pub tag: u8,
    pub flags: u8,
    pub colour_space: u16,
    pub pixel_format: u8,
    pub low: u32,
}

impl Cut {
    pub fn of(word: u64) -> Cut {
        Cut { tag: (word >> 56) as u8, flags: (word >> 48) as u8, colour_space: (word >> 32) as u16, pixel_format: (word >> 24) as u8, low: (word & 0x00FF_FFFF) as u32 }
    }
}

/// What [`decode`] says about a 64-bit word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Word {
    /// One of the twelve public words (the combination of its fields is in the public table).
    pub listed: bool,
    /// The layout a listed word names; `None` for an unlisted one (its image's own format decides).
    pub layout: Option<DisplayLayout>,
    /// A listed float word whose channel order is B first (a red-blue swizzle of the `R16G16B16A16_SFLOAT` image).
    pub bgr_float: bool,
    pub transfer: Transfer,
    pub notes: Notes,
}

/// The registration form: the 64-bit word, by field. Never refuses: a word outside the twelve is drawn by its image's own format and
/// counted (see the module doc). Cost: a few shifts and compares.
pub fn decode(word: u64) -> Word {
    let f = Cut::of(word);
    let r_first = f.pixel_format == 0x22;
    let order_known = r_first || f.pixel_format == 0x00;
    // The public table by field: size class, flags and transfer together (each class has its own transfers), then the order.
    let listed_class = f.low == 0
        && order_known
        && match (f.tag, f.flags, f.colour_space) {
            (0x80, 0x00, 0x0000) => true,
            (0x81, 0x00, 0x0000 | 0x0006 | 0x0704) => true,
            (0xC0, 0x01, 0x0006 | 0x0707) => true,
            _ => false,
        };
    let transfer_of = |c: u16| match c {
        0x0006 => Some(Transfer::Linear),
        0x0704 => Some(Transfer::Hdr10Pq),
        0x0707 => Some(Transfer::Fp16Pq),
        0x0000 => Some(Transfer::Sdr),
        _ => None,
    };
    if listed_class {
        let layout = match (f.tag, r_first) {
            (0x80, true) => DisplayLayout::Rgba8,
            (0x80, false) => DisplayLayout::Bgra8,
            (0x81, true) => DisplayLayout::A2B10G10R10,
            (0x81, false) => DisplayLayout::A2R10G10B10,
            _ => DisplayLayout::Rgba16F,
        };
        return Word { listed: true, layout: Some(layout), bgr_float: f.tag == 0xC0 && !r_first, transfer: transfer_of(f.colour_space).unwrap_or(Transfer::Sdr), notes: Notes::NONE };
    }
    // Unlisted: the notes name every field value no public word has; only colour space 0x0704 changes the transfer.
    let mut notes = Notes::UNLISTED;
    if !matches!(f.tag, 0x80 | 0x81 | 0xC0) {
        notes = notes | Notes::UNSEEN_TAG;
    }
    if !matches!(f.flags, 0x00 | 0x01) {
        notes = notes | Notes::UNSEEN_FLAGS;
    }
    if transfer_of(f.colour_space).is_none() {
        notes = notes | Notes::UNSEEN_COLOUR_SPACE;
    }
    if !order_known {
        notes = notes | Notes::UNSEEN_PIXEL_FORMAT;
    }
    if f.low != 0 {
        notes = notes | Notes::UNSEEN_LOW;
    }
    let transfer = match f.colour_space {
        0x0704 => Transfer::Hdr10Pq,
        0x0000 => Transfer::Sdr,
        _ => {
            notes = notes | Notes::ASSUMED_SDR;
            Transfer::Sdr
        }
    };
    Word { listed: false, layout: None, bgr_float: false, transfer, notes }
}

/// How a display buffer is shown on a device: the image's layout, the swapchain colour space that shows it, and what the output pass
/// must do first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decision {
    /// The image's own layout (the buffer layout is always the engine's own image).
    pub layout: DisplayLayout,
    /// The swapchain colour space that shows the values after the output pass.
    pub space: vk::ColorSpaceKHR,
    /// The output pass encodes linear values with the sRGB transfer function first (the named fallback of a linear word).
    pub encode_srgb: bool,
    /// The image is shown through a red-blue swizzle (a B-first float word).
    pub swap_rb: bool,
    pub notes: Notes,
}

impl Decision {
    /// What the live present cannot carry yet, by name (the final copy carries the encode and the swizzle on the CPU).
    pub fn live_gap(&self) -> Option<Field> {
        if self.encode_srgb {
            Some(Field::OutputPassNotBuilt)
        } else if self.space != vk::ColorSpaceKHR::SRGB_NONLINEAR {
            Some(Field::SpaceNotCarried)
        } else if self.swap_rb {
            Some(Field::SwizzleViewNotBuilt)
        } else {
            None
        }
    }
}

/// The decision both display paths take (the live present and the final copy), with the notes to count once per flip. The word is
/// decoded ([`decode`]); the layout is the image's own (a format outside `DisplayLayout` is [`Field::ImageFormat`]); the transfer picks
/// the colour space from what `offered` lists, with the named fallbacks of the module doc.
pub fn decide_noted(word: u64, image: vk::Format, offered: &[vk::ColorSpaceKHR]) -> (Result<Decision, Field>, Notes) {
    let w = decode(word);
    let Some(layout) = DisplayLayout::of(image) else { return (Err(Field::ImageFormat), w.notes) };
    let mut notes = w.notes;
    if w.layout.is_some_and(|l| l != layout) {
        notes = notes | Notes::IMAGE_MISMATCH;
    }
    let float = layout == DisplayLayout::Rgba16F;
    let swap_rb = w.bgr_float && float;
    let has = |s: vk::ColorSpaceKHR| offered.contains(&s);
    let shown = |space, encode_srgb| Ok(Decision { layout, space, encode_srgb, swap_rb, notes });
    let r = match w.transfer {
        Transfer::Sdr => shown(vk::ColorSpaceKHR::SRGB_NONLINEAR, false),
        Transfer::Linear if float && has(vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT) => shown(vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT, false),
        Transfer::Linear => shown(vk::ColorSpaceKHR::SRGB_NONLINEAR, true),
        Transfer::Hdr10Pq if !has(vk::ColorSpaceKHR::HDR10_ST2084_EXT) => Err(Field::HdrNotOffered),
        Transfer::Hdr10Pq => Err(Field::HdrNotCarried),
        Transfer::Fp16Pq if float && has(vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT) => shown(vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT, false),
        Transfer::Fp16Pq => Err(Field::HdrNotCarried),
    };
    (r, notes)
}

/// [`decide_noted`] without the notes.
pub fn decide(word: u64, image: vk::Format, offered: &[vk::ColorSpaceKHR]) -> Result<Decision, Field> {
    decide_noted(word, image, offered).0
}


#[cfg(test)]
mod tests {
    use super::*;

    const SDR: u64 = 0x8100_0000_2200_0000;
    const HDR: u64 = 0x8100_0704_2200_0000;
    const A2B10: vk::Format = vk::Format::A2B10G10R10_UNORM_PACK32;
    const F16: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
    const SRGB: vk::ColorSpaceKHR = vk::ColorSpaceKHR::SRGB_NONLINEAR;
    const HDR10: vk::ColorSpaceKHR = vk::ColorSpaceKHR::HDR10_ST2084_EXT;
    const SCRGB: vk::ColorSpaceKHR = vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT;

    /// The twelve public words: (word, image format, transfer, B-first float).
    const TWELVE: [(u64, vk::Format, Transfer, bool); 12] = [
        (0x8000_0000_2200_0000, vk::Format::R8G8B8A8_UNORM, Transfer::Sdr, false),
        (0x8000_0000_0000_0000, vk::Format::B8G8R8A8_UNORM, Transfer::Sdr, false),
        (0x8100_0006_2200_0000, vk::Format::A2B10G10R10_UNORM_PACK32, Transfer::Linear, false),
        (0x8100_0006_0000_0000, vk::Format::A2R10G10B10_UNORM_PACK32, Transfer::Linear, false),
        (0x8100_0000_2200_0000, vk::Format::A2B10G10R10_UNORM_PACK32, Transfer::Sdr, false),
        (0x8100_0000_0000_0000, vk::Format::A2R10G10B10_UNORM_PACK32, Transfer::Sdr, false),
        (0x8100_0704_2200_0000, vk::Format::A2B10G10R10_UNORM_PACK32, Transfer::Hdr10Pq, false),
        (0x8100_0704_0000_0000, vk::Format::A2R10G10B10_UNORM_PACK32, Transfer::Hdr10Pq, false),
        (0xC001_0006_2200_0000, vk::Format::R16G16B16A16_SFLOAT, Transfer::Linear, false),
        (0xC001_0006_0000_0000, vk::Format::R16G16B16A16_SFLOAT, Transfer::Linear, true),
        (0xC001_0707_2200_0000, vk::Format::R16G16B16A16_SFLOAT, Transfer::Fp16Pq, false),
        (0xC001_0707_0000_0000, vk::Format::R16G16B16A16_SFLOAT, Transfer::Fp16Pq, true),
    ];

    #[test]
    fn every_sdk_value_the_header_names_maps_to_its_vulkan_format_and_colour_space() {
        let rows: [(u32, Result<(vk::Format, vk::ColorSpaceKHR), Field>); 7] = [
            (0x8000_0000, Ok((vk::Format::B8G8R8A8_UNORM, SRGB))),
            (0x8000_2200, Ok((vk::Format::R8G8B8A8_UNORM, SRGB))),
            (0x8800_0000, Ok((vk::Format::A2R10G10B10_UNORM_PACK32, SRGB))),
            (0x8874_0000, Ok((vk::Format::A2R10G10B10_UNORM_PACK32, HDR10))),
            (0x8806_0000, Err(Field::Transfer)),
            (0xC106_0000, Err(Field::PixelFormat)),
            (0x0832_2200, Err(Field::PixelFormat)),
        ];
        for (word, want) in rows {
            let got = decode_sdk32(word).map(|d| (d.layout.format(), if d.transfer == Transfer::Hdr10Pq { HDR10 } else { SRGB }));
            assert_eq!(got, want, "{word:#010x}");
        }
        for word in [0u32, 0x8000_0001, 0x8000_2201, 0x8800_0001, 0x8874_0001, u32::MAX] {
            assert_eq!(decode_sdk32(word), Err(Field::PixelFormat), "{word:#010x}");
        }
    }

    #[test]
    fn all_twelve_public_words_decode_to_their_vulkan_format_and_transfer_with_no_note() {
        let mut seen = std::collections::HashSet::new();
        for (word, format, transfer, bgr) in TWELVE {
            assert!(seen.insert(word), "{word:#018x} twice");
            let w = decode(word);
            assert!(w.listed, "{word:#018x}");
            assert_eq!(w.layout.map(|l| l.format()), Some(format), "{word:#018x}");
            assert_eq!((w.transfer, w.bgr_float, w.notes), (transfer, bgr, Notes::NONE), "{word:#018x}");
            // The image-format cross-check: the word's own format passes, with the notes of the word (none).
            let (r, notes) = decide_noted(word, format, &[SRGB, HDR10, SCRGB]);
            assert_eq!(notes, Notes::NONE, "{word:#018x}");
            if let Ok(d) = r {
                assert_eq!((d.layout.format(), d.swap_rb), (format, bgr), "{word:#018x}");
            }
        }
        assert_eq!(seen.len(), 12);
    }

    #[test]
    fn made_up_device_reports_choose_the_colour_space_or_the_named_fallback_for_each_transfer() {
        let sdr_only: &[vk::ColorSpaceKHR] = &[SRGB];
        let with_hdr: &[vk::ColorSpaceKHR] = &[SRGB, HDR10];
        let with_scrgb: &[vk::ColorSpaceKHR] = &[SRGB, SCRGB];
        let all: &[vk::ColorSpaceKHR] = &[SRGB, HDR10, SCRGB];
        let none: &[vk::ColorSpaceKHR] = &[];
        // sRGB-encoded: as they are, whatever the device offers.
        for offered in [none, sdr_only, with_hdr, with_scrgb, all] {
            let d = decide(SDR, A2B10, offered).unwrap();
            assert_eq!((d.space, d.encode_srgb, d.swap_rb, d.live_gap()), (SRGB, false, false, None));
        }
        // Linear float: EXTENDED_SRGB_LINEAR where offered, else the output pass encodes sRGB.
        let lin_f = 0xC001_0006_2200_0000;
        for (offered, space, encode) in [(sdr_only, SRGB, true), (with_hdr, SRGB, true), (none, SRGB, true), (with_scrgb, SCRGB, false), (all, SCRGB, false)] {
            let d = decide(lin_f, F16, offered).unwrap();
            assert_eq!((d.space, d.encode_srgb), (space, encode), "{offered:?}");
            assert_eq!(d.live_gap(), Some(if encode { Field::OutputPassNotBuilt } else { Field::SpaceNotCarried }));
        }
        // Linear unorm: always the output pass, even where scRGB is offered.
        for offered in [sdr_only, all] {
            let d = decide(0x8100_0006_2200_0000, A2B10, offered).unwrap();
            assert_eq!((d.space, d.encode_srgb), (SRGB, true));
        }
        // PQ 10-bit: HDR10 colour space or the named fallback (the carry is the existing hdr_not_carried).
        assert_eq!(decide(HDR, A2B10, sdr_only), Err(Field::HdrNotOffered));
        assert_eq!(decide(HDR, A2B10, none), Err(Field::HdrNotOffered));
        assert_eq!(decide(HDR, A2B10, with_scrgb), Err(Field::HdrNotOffered), "scRGB is not an HDR10 offer");
        assert_eq!(decide(HDR, A2B10, with_hdr), Err(Field::HdrNotCarried));
        // Float for PQ: EXTENDED_SRGB_LINEAR where offered, else hdr_not_carried.
        let pq_f = 0xC001_0707_2200_0000;
        assert_eq!(decide(pq_f, F16, sdr_only), Err(Field::HdrNotCarried));
        assert_eq!(decide(pq_f, F16, with_hdr), Err(Field::HdrNotCarried));
        assert_eq!(decide(pq_f, F16, with_scrgb).map(|d| (d.space, d.encode_srgb)), Ok((SCRGB, false)));
        // The B-first float word is the same image through a swizzle, in every offer.
        assert!(decide(0xC001_0006_0000_0000, F16, sdr_only).unwrap().swap_rb);
        assert!(!decide(lin_f, F16, sdr_only).unwrap().swap_rb);
    }

    #[test]
    fn an_unlisted_word_is_shown_by_its_images_own_format_as_sdr_and_counted() {
        // The game's own table also has a 0x48 tag word that is not among the twelve.
        let w = decode(0x4800_0006_2200_0000);
        assert!(!w.listed && w.layout.is_none());
        assert!(w.notes.has(Notes::UNLISTED) && w.notes.has(Notes::UNSEEN_TAG) && w.notes.has(Notes::ASSUMED_SDR));
        assert!(!w.notes.has(Notes::UNSEEN_COLOUR_SPACE), "0x0006 is a colour space value of the table");
        for format in [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM, A2B10, vk::Format::A2R10G10B10_UNORM_PACK32, F16] {
            let (r, notes) = decide_noted(0x4800_0006_2200_0000, format, &[SRGB]);
            let d = r.unwrap();
            assert_eq!((d.layout.format(), d.space, d.encode_srgb, d.swap_rb), (format, SRGB, false, false));
            assert!(notes.has(Notes::UNLISTED), "{format:?}");
        }
        // Each field's unseen value is named by its field and by no other.
        let cases: [(u64, Notes); 5] = [
            (0x8200_0000_2200_0000, Notes::UNSEEN_TAG),
            (0x8102_0000_2200_0000, Notes::UNSEEN_FLAGS),
            (0x8100_0001_2200_0000, Notes::UNSEEN_COLOUR_SPACE),
            (0x8100_0000_2300_0000, Notes::UNSEEN_PIXEL_FORMAT),
            (0x8100_0000_2200_0001, Notes::UNSEEN_LOW),
        ];
        for (word, field) in cases {
            let n = decode(word).notes;
            assert!(n.has(Notes::UNLISTED) && n.has(field), "{word:#018x}");
            for (_, other) in cases.iter().filter(|(w, _)| *w != word) {
                assert!(!n.has(*other), "{word:#018x} also names another field");
            }
        }
        // A value of every field of the table in a combination the table does not have is unlisted but has no unseen field.
        for word in [0x8000_0006_2200_0000u64, 0x8000_0704_2200_0000, 0x8100_0707_2200_0000, 0xC000_0000_2200_0000, 0xC001_0000_2200_0000, 0xC001_0704_2200_0000, 0x8001_0000_2200_0000] {
            let n = decode(word).notes;
            assert!(n.has(Notes::UNLISTED), "{word:#018x}");
            assert_eq!(n.0 & 0b0011_1110, 0, "{word:#018x} names an unseen field");
        }
        // Zero and all ones: every field unseen except those whose value the table has (zero: tag, colour_space 0 ... are named by value).
        let zero = decode(0).notes;
        assert!(zero.has(Notes::UNLISTED) && zero.has(Notes::UNSEEN_TAG) && !zero.has(Notes::ASSUMED_SDR));
        let ones = decode(u64::MAX).notes;
        for n in [Notes::UNLISTED, Notes::UNSEEN_TAG, Notes::UNSEEN_FLAGS, Notes::UNSEEN_COLOUR_SPACE, Notes::UNSEEN_PIXEL_FORMAT, Notes::UNSEEN_LOW, Notes::ASSUMED_SDR] {
            assert!(ones.has(n));
        }
    }

    #[test]
    fn colour_space_0x0704_is_the_game_hdr_word_and_every_other_unlisted_value_is_assumed_sdr() {
        assert_eq!(decode(0x8200_0704_2200_0000).transfer, Transfer::Hdr10Pq);
        assert!(!decode(0x8200_0704_2200_0000).notes.has(Notes::ASSUMED_SDR));
        assert_eq!(decide(0x8200_0704_2200_0000, A2B10, &[SRGB]), Err(Field::HdrNotOffered));
        assert_eq!(decide(0x8200_0704_2200_0000, A2B10, &[SRGB, HDR10]), Err(Field::HdrNotCarried));
        for cs in [0x0001u64, 0x0005, 0x0006, 0x0007, 0x0705, 0x0707, 0x8000, 0xFFFF] {
            let w = decode(0x8200_0000_2200_0000 | cs << 32);
            assert_eq!(w.transfer, Transfer::Sdr, "{cs:#06x}");
            assert!(w.notes.has(Notes::ASSUMED_SDR), "{cs:#06x}");
            assert_eq!(decide(0x8200_0000_2200_0000 | cs << 32, A2B10, &[SRGB]).map(|d| d.space), Ok(SRGB), "{cs:#06x}");
        }
        // colour space 0 in an unlisted word is plain SDR, not assumed.
        assert!(!decode(0x8200_0000_2200_0000).notes.has(Notes::ASSUMED_SDR));
    }

    #[test]
    fn the_games_saved_word_decodes_and_presents_exactly_as_before() {
        let d = decide(SDR, A2B10, &[SRGB]).unwrap();
        assert_eq!(d, Decision { layout: DisplayLayout::A2B10G10R10, space: SRGB, encode_srgb: false, swap_rb: false, notes: Notes::NONE });
        assert_eq!(decide(SDR, A2B10, &[SRGB, HDR10, SCRGB]), Ok(d), "an SDR word does not depend on the device's offers");
        assert_eq!(d.live_gap(), None);
        assert_eq!(decode(SDR).layout, Some(DisplayLayout::A2B10G10R10));
        assert_eq!(decide_noted(SDR, A2B10, &[SRGB]).1, Notes::NONE);
        // The game's HDR word still names the HDR10 colour space and the existing fallbacks.
        assert_eq!(decode(HDR).transfer, Transfer::Hdr10Pq);
        assert_eq!(decide(HDR, A2B10, &[SRGB]), Err(Field::HdrNotOffered));
        assert_eq!(decide(HDR, A2B10, &[SRGB, HDR10]), Err(Field::HdrNotCarried));
    }

    #[test]
    fn the_image_format_is_the_layout_a_listed_word_of_another_layout_is_counted_and_a_format_outside_the_layouts_is_refused() {
        // A listed word whose layout is not the image's: shown by the image's own format, counted.
        for other in [vk::Format::A2R10G10B10_UNORM_PACK32, vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM, F16] {
            let (r, notes) = decide_noted(SDR, other, &[SRGB]);
            assert_eq!(r.map(|d| d.layout.format()), Ok(other), "{other:?}");
            assert!(notes.has(Notes::IMAGE_MISMATCH), "{other:?}");
        }
        // A float word on an unorm image takes no swizzle.
        assert!(!decide(0xC001_0006_0000_0000, A2B10, &[SRGB]).unwrap().swap_rb);
        // A format that is not a display layout is an unbuilt layout, for a listed and an unlisted word alike.
        for image in [vk::Format::UNDEFINED, vk::Format::R32_SFLOAT, vk::Format::R8G8B8A8_SRGB, vk::Format::D32_SFLOAT] {
            for word in [SDR, HDR, 0, u64::MAX] {
                assert_eq!(decide(word, image, &[SRGB, HDR10]), Err(Field::ImageFormat), "{image:?} {word:#018x}");
            }
        }
    }

    #[test]
    fn every_single_bit_flip_of_the_games_word_is_drawn_never_refused_by_field() {
        for bit in 0..64u32 {
            let w = SDR ^ (1u64 << bit);
            let (r, notes) = decide_noted(w, A2B10, &[SRGB]);
            // Never a refusal named for the word's own field; a listed neighbour (the B-first order, linear and so on) is drawn too.
            if let Err(f) = r {
                assert!(matches!(f, Field::HdrNotOffered), "bit {bit}: {f:?}");
            } else {
                assert!(r.unwrap().layout == DisplayLayout::A2B10G10R10 || notes.has(Notes::IMAGE_MISMATCH), "bit {bit}");
            }
        }
    }

    #[test]
    fn notes_have_distinct_census_names_and_count_once_per_note() {
        assert!(NOTE_NAMES.iter().enumerate().all(|(i, n)| NOTE_NAMES.iter().skip(i + 1).all(|m| m != n)));
        // (The counters are process-wide and parallel tests count too: only a rise is asserted.)
        let before = note_counts();
        count(Notes::NONE);
        count(Notes::UNLISTED | Notes::UNSEEN_TAG);
        let after = note_counts();
        assert!(after[0] > before[0] && after[1] > before[1]);
        assert!(note_tokens().contains("display_word_unlisted="));
        for f in [Field::Transfer, Field::PixelFormat, Field::ImageFormat, Field::HdrNotOffered, Field::HdrNotCarried, Field::OutputPassNotBuilt, Field::SpaceNotCarried, Field::SwizzleViewNotBuilt] {
            assert!(f.name().starts_with("display_transfer:"), "{f:?}");
        }
    }
}
