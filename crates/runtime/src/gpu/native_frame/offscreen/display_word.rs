//! The display format word, decoded by field.
//!
//! Two forms exist, and each field value of each form has a named source or is refused by the field's name
//! (`display_transfer:<field>`); no list of whole words is kept.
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
//! buffer: those are refused by field. Whether a title can send this 32-bit form to the 64-bit registration call is not
//! defined by any source found, so the 64-bit decode below does not route to it ([`decode_sdk32`] is the table, tested).
//!
//! ## The registration form (64 bits, `sceVideoOutSetBufferAttribute2`): no source found
//! No public header or document found (OpenOrbis, shadPS4, the public PS5 homebrew projects) defines the bit fields of the 64-bit
//! word. The fields are cut at the byte and half-word borders the words the game registers show, and the value of a field is
//! accepted only where the game's own data gives it: the registrations in the saved boots (`meta.txt frame.<i>.display`: every one is
//! `0x81`, `0x00`, `0x0000`, `0x22`, `0x000000` in the fields below, with an `A2B10G10R10_UNORM_PACK32` display image under it), and the
//! game's own HDR registration (colour space field `0x0704`, the title's `is_hdr_format` word). Any other value of any field is refused
//! by that field's name. This is a claim from the game's data, not from a specification.
//!
//! | bits    | field         | accepted values (evidence)                                                       |
//! |---------|---------------|----------------------------------------------------------------------------------|
//! | 63..56  | `tag`         | `0x81` (game registrations)                                                       |
//! | 55..48  | `flags`       | `0x00`                                                                            |
//! | 47..32  | `colour_space`| `0x0000` SDR values shown as they are; `0x0704` PQ-encoded BT.2020 (the game's HDR word) |
//! | 31..24  | `pixel_format`| `0x22`: the image under it is `A2B10G10R10_UNORM_PACK32` (cross-checked per image)  |
//! | 23..0   | `low`         | `0x000000`                                                                        |
//!
//! Cost: a few shifts and compares per decode, no allocation; it runs once per flip.

use super::DisplayLayout;
use ash::vk;

/// The transfer of the values a display buffer holds, as the word names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transfer {
    /// Display-encoded (sRGB-nonlinear) values, shown as they are.
    Sdr,
    /// PQ-encoded BT.2020 values (HDR10).
    Hdr10Pq,
}

impl Transfer {
    /// The swapchain colour space that shows values of this transfer as they are.
    pub fn colour_space(self) -> vk::ColorSpaceKHR {
        match self {
            Transfer::Sdr => vk::ColorSpaceKHR::SRGB_NONLINEAR,
            Transfer::Hdr10Pq => vk::ColorSpaceKHR::HDR10_ST2084_EXT,
        }
    }
}

/// What a word says about the buffer: the channel layout and the transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decoded {
    pub layout: DisplayLayout,
    pub transfer: Transfer,
}

/// The field of a word, or of its use, that no source defines (or that the device or the image does not match).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    Tag,
    Flags,
    ColourSpace,
    PixelFormat,
    Low,
    /// The SDK form names the format but no transfer for it.
    Transfer,
    /// The image's format is not the layout the word names, or not a display format.
    ImageFormat,
    /// An HDR word on a device that offers no HDR swapchain colour space (the named fallback: no picture, not SDR values).
    HdrNotOffered,
    /// An HDR word the present path cannot carry to the swapchain yet.
    HdrNotCarried,
}

impl Field {
    /// The refusal's name.
    pub fn name(self) -> &'static str {
        match self {
            Field::Tag => "display_transfer:tag",
            Field::Flags => "display_transfer:flags",
            Field::ColourSpace => "display_transfer:colour_space",
            Field::PixelFormat => "display_transfer:pixel_format",
            Field::Low => "display_transfer:low",
            Field::Transfer => "display_transfer:transfer",
            Field::ImageFormat => "display_transfer:image_format",
            Field::HdrNotOffered => "display_transfer:hdr_colour_space_not_offered",
            Field::HdrNotCarried => "display_transfer:hdr_not_carried",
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

/// The registration form: the 64-bit word, by field (see the module doc for what each accepted value rests on).
pub fn decode(word: u64) -> Result<Decoded, Field> {
    if (word >> 56) as u8 != 0x81 {
        return Err(Field::Tag);
    }
    if (word >> 48) as u8 != 0x00 {
        return Err(Field::Flags);
    }
    let transfer = match (word >> 32) as u16 {
        0x0000 => Transfer::Sdr,
        0x0704 => Transfer::Hdr10Pq,
        _ => return Err(Field::ColourSpace),
    };
    let layout = match (word >> 24) as u8 {
        0x22 => DisplayLayout::A2B10G10R10,
        _ => return Err(Field::PixelFormat),
    };
    if word & 0x00FF_FFFF != 0 {
        return Err(Field::Low);
    }
    Ok(Decoded { layout, transfer })
}

/// The decision both display paths take (the live present and the final copy): the word decodes, the image's format is the layout the
/// word names, and the transfer can be shown: an SDR word is shown as it is; an HDR word needs `HDR10_ST2084_EXT` among `offered` (else
/// [`Field::HdrNotOffered`]) and a path that carries it to the swapchain (none does yet: [`Field::HdrNotCarried`]).
pub fn decide(word: u64, image: vk::Format, offered: &[vk::ColorSpaceKHR]) -> Result<Decoded, Field> {
    let d = decode(word)?;
    if DisplayLayout::of(image) != Some(d.layout) {
        return Err(Field::ImageFormat);
    }
    match d.transfer {
        Transfer::Sdr => Ok(d),
        Transfer::Hdr10Pq if !offered.contains(&d.transfer.colour_space()) => Err(Field::HdrNotOffered),
        Transfer::Hdr10Pq => Err(Field::HdrNotCarried),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SDR: u64 = 0x8100_0000_2200_0000;
    const HDR: u64 = 0x8100_0704_2200_0000;
    const A2B10: vk::Format = vk::Format::A2B10G10R10_UNORM_PACK32;
    const SDR_ONLY: [vk::ColorSpaceKHR; 1] = [vk::ColorSpaceKHR::SRGB_NONLINEAR];
    const WITH_HDR: [vk::ColorSpaceKHR; 2] = [vk::ColorSpaceKHR::SRGB_NONLINEAR, vk::ColorSpaceKHR::HDR10_ST2084_EXT];

    #[test]
    fn every_sdk_value_the_header_names_maps_to_its_vulkan_format_and_colour_space() {
        let rows: [(u32, Result<(vk::Format, vk::ColorSpaceKHR), Field>); 7] = [
            (0x8000_0000, Ok((vk::Format::B8G8R8A8_UNORM, vk::ColorSpaceKHR::SRGB_NONLINEAR))),
            (0x8000_2200, Ok((vk::Format::R8G8B8A8_UNORM, vk::ColorSpaceKHR::SRGB_NONLINEAR))),
            (0x8800_0000, Ok((vk::Format::A2R10G10B10_UNORM_PACK32, vk::ColorSpaceKHR::SRGB_NONLINEAR))),
            (0x8874_0000, Ok((vk::Format::A2R10G10B10_UNORM_PACK32, vk::ColorSpaceKHR::HDR10_ST2084_EXT))),
            (0x8806_0000, Err(Field::Transfer)),
            (0xC106_0000, Err(Field::PixelFormat)),
            (0x0832_2200, Err(Field::PixelFormat)),
        ];
        for (word, want) in rows {
            let got = decode_sdk32(word).map(|d| (d.layout.format(), d.transfer.colour_space()));
            assert_eq!(got, want, "{word:#010x}");
        }
        // A value the header does not name is refused by field, every bit of a named value matters.
        for word in [0u32, 0x8000_0001, 0x8000_2201, 0x8800_0001, 0x8874_0001, u32::MAX] {
            assert_eq!(decode_sdk32(word), Err(Field::PixelFormat), "{word:#010x}");
        }
    }

    #[test]
    fn the_saved_registration_word_decodes_as_before_and_presents_under_its_own_layout() {
        assert_eq!(decode(SDR), Ok(Decoded { layout: DisplayLayout::A2B10G10R10, transfer: Transfer::Sdr }));
        assert_eq!(decide(SDR, A2B10, &SDR_ONLY), Ok(decode(SDR).unwrap()));
        assert_eq!(decide(SDR, A2B10, &WITH_HDR), Ok(decode(SDR).unwrap()), "an SDR word does not depend on the device's HDR offer");
        assert_eq!(decode(HDR), Ok(Decoded { layout: DisplayLayout::A2B10G10R10, transfer: Transfer::Hdr10Pq }));
    }

    #[test]
    fn each_field_of_the_registration_word_refuses_its_own_value_by_name() {
        let flip = |shift: u32, v: u64| SDR | (v << shift);
        assert_eq!(decode(0), Err(Field::Tag));
        assert_eq!(decode(u64::MAX), Err(Field::Tag));
        assert_eq!(decode(0x8000_0000_2200_0000), Err(Field::Tag));
        assert_eq!(decode(flip(48, 1)), Err(Field::Flags));
        assert_eq!(decode(flip(32, 1)), Err(Field::ColourSpace));
        assert_eq!(decode(0x8100_0704_2200_0000 | (1 << 44)), Err(Field::ColourSpace));
        assert_eq!(decode(0x8100_0000_2300_0000), Err(Field::PixelFormat));
        assert_eq!(decode(0x8100_0000_0000_0000), Err(Field::PixelFormat));
        assert_eq!(decode(0x8100_0000_2200_0001), Err(Field::Low));
        assert_eq!(decode(0x8100_0000_2280_0000), Err(Field::Low));
        // Every bit set in any one field outside the accepted values is a refusal of that field, not of another.
        for bit in 0..64u32 {
            let w = SDR ^ (1u64 << bit);
            let want = match bit {
                56..=63 => Field::Tag,
                48..=55 => Field::Flags,
                32..=47 => Field::ColourSpace,
                24..=31 => Field::PixelFormat,
                _ => Field::Low,
            };
            // Every single flipped bit lands in exactly one field and is refused under that field's name.
            assert_eq!(decode(w), Err(want), "bit {bit}");
        }
        for f in [Field::Tag, Field::Flags, Field::ColourSpace, Field::PixelFormat, Field::Low, Field::Transfer, Field::ImageFormat, Field::HdrNotOffered, Field::HdrNotCarried] {
            assert!(f.name().starts_with("display_transfer:"), "{f:?}");
        }
    }

    #[test]
    fn the_image_layout_is_cross_checked_for_every_display_layout() {
        for other in [vk::Format::A2R10G10B10_UNORM_PACK32, vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM, vk::Format::R16G16B16A16_SFLOAT, vk::Format::UNDEFINED] {
            assert_eq!(decide(SDR, other, &SDR_ONLY), Err(Field::ImageFormat), "{other:?}");
        }
    }

    #[test]
    fn an_hdr_word_on_a_device_without_an_hdr_colour_space_names_the_fallback_and_never_shows_sdr_values() {
        // A made-up device report: no HDR colour space offered (and an empty one).
        assert_eq!(decide(HDR, A2B10, &SDR_ONLY), Err(Field::HdrNotOffered));
        assert_eq!(decide(HDR, A2B10, &[]), Err(Field::HdrNotOffered));
        // A made-up device that offers it: the colour space is the HDR10 one, and the path that would carry it is named.
        assert_eq!(Transfer::Hdr10Pq.colour_space(), vk::ColorSpaceKHR::HDR10_ST2084_EXT);
        assert_eq!(decide(HDR, A2B10, &WITH_HDR), Err(Field::HdrNotCarried));
        assert_eq!(Field::HdrNotOffered.name(), "display_transfer:hdr_colour_space_not_offered");
    }
}
