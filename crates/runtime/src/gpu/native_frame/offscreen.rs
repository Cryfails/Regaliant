//! The native frame's picture: the display buffer read back from the device and converted by the display format
//! word to RGBA8, the visible hole pattern, and the picture of the hole areas.
//!
//! Used by `dsport --native-replay` (no window, no swapchain). Everything here is pure CPU code except
//! [`pattern_picture`], which makes a display-format image on the device, fills it with the hole pattern and reads
//! it back through the recorder (the same read back the final copy of a drawn display buffer takes).
//!
//! The display format word (`meta.txt frame.<i>.display`, the video-out pixel format as the title set it) is decoded by field in
//! [`display_word`] (the twelve public words and what shows each, named there): the buffer's layout is the image's own format, the word's
//! transfer decides whether the values are shown as they are, encoded by the output pass (a linear word: [`display_rgba8_with`]) or
//! carried to an HDR colour space. A word outside the twelve is drawn by its image's own format and counted, not refused.

use crate::gpu::native_frame::hostlife::vk_lost;
use super::images::SharedPlacer;
use super::issue::barrier::VkRecorder;
use super::issue::seam::Area;
use crate::gpu::vk::ctx;
use ash::vk;

mod display_word;
pub(super) mod rgb10_probe;
pub use display_word::{count as count_notes, note_counts, decide, decide_noted, decode, decode_sdk32, note_tokens, Decision, Decoded, Field, Notes, Transfer, Word};

/// The channel order of a display buffer's pixels as the device holds them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisplayLayout {
    /// `A2B10G10R10_UNORM_PACK32`: red in bits 0 to 9, green 10 to 19, blue 20 to 29, alpha 30 to 31.
    A2B10G10R10,
    /// `A2R10G10B10_UNORM_PACK32`: blue in the low bits.
    A2R10G10B10,
    Rgba8,
    Bgra8,
    /// `R16G16B16A16_SFLOAT`: four half floats, red first.
    Rgba16F,
}

impl DisplayLayout {
    /// Bytes of one pixel in the device's image.
    pub fn bytes_per_pixel(self) -> u64 {
        match self {
            DisplayLayout::Rgba16F => 8,
            _ => 4,
        }
    }

    pub fn of(format: vk::Format) -> Option<DisplayLayout> {
        Some(match format {
            vk::Format::A2B10G10R10_UNORM_PACK32 => DisplayLayout::A2B10G10R10,
            vk::Format::A2R10G10B10_UNORM_PACK32 => DisplayLayout::A2R10G10B10,
            vk::Format::R8G8B8A8_UNORM => DisplayLayout::Rgba8,
            vk::Format::B8G8R8A8_UNORM => DisplayLayout::Bgra8,
            vk::Format::R16G16B16A16_SFLOAT => DisplayLayout::Rgba16F,
            _ => return None,
        })
    }

    pub fn format(self) -> vk::Format {
        match self {
            DisplayLayout::A2B10G10R10 => vk::Format::A2B10G10R10_UNORM_PACK32,
            DisplayLayout::A2R10G10B10 => vk::Format::A2R10G10B10_UNORM_PACK32,
            DisplayLayout::Rgba8 => vk::Format::R8G8B8A8_UNORM,
            DisplayLayout::Bgra8 => vk::Format::B8G8R8A8_UNORM,
            DisplayLayout::Rgba16F => vk::Format::R16G16B16A16_SFLOAT,
        }
    }
}

/// Whether a display buffer of image format `image` shows under the format word `word` on a device that offers the swapchain colour
/// spaces `offered`, and its layout: the one decision of the live present and the final copy ([`display_word::decide`]: the image's own
/// layout, an SDR word shown as it is, a linear word encoded by the output pass, an HDR word only where the device offers its colour
/// space).
pub fn display_for(word: u64, image: vk::Format, offered: &[vk::ColorSpaceKHR]) -> Result<DisplayLayout, Field> {
    display_word::decide(word, image, offered).map(|d| d.layout)
}

/// The colour spaces the final copy's picture can show: the PNG has no swapchain, so only the SDR one.
pub const PICTURE_SPACES: [vk::ColorSpaceKHR; 1] = [vk::ColorSpaceKHR::SRGB_NONLINEAR];

#[inline]
fn to8(v: u32) -> u8 {
    ((v * 255 + 511) / 1023) as u8
}

/// A half float (IEEE 754 binary16) as an f32.
fn f16_to_f32(h: u16) -> f32 {
    let (sign, exp, frac) = ((h >> 15) as u32, ((h >> 10) & 0x1F) as i32, (h & 0x3FF) as u32);
    let v = match exp {
        0 => frac as f32 * (1.0 / 16384.0 / 1024.0), // subnormal: frac * 2^-24
        31 if frac == 0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + frac as f32 / 1024.0) * 2f32.powi(e - 15),
    };
    if sign == 1 { -v } else { v }
}

/// The sRGB transfer function (IEC 61966-2-1, the encode): linear [0,1] to sRGB-encoded [0,1].
fn srgb_encode(l: f32) -> f32 {
    if l <= 0.003_130_8 { 12.92 * l } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 }
}

/// One float channel as a byte: clamped to [0,1] (NaN is 0), encoded by the sRGB function when `encode_srgb`, scaled and rounded.
fn float_to8(v: f32, encode_srgb: bool) -> u8 {
    let c = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
    let c = if encode_srgb { srgb_encode(c) } else { c };
    (c * 255.0 + 0.5) as u8
}

/// The picture of a display buffer: RGBA8 from the device's bytes (`bytes_per_pixel` a pixel, row after row, no padding),
/// alpha opaque (a display has none). The values are shown as they are.
pub fn display_rgba8(layout: DisplayLayout, raw: &[u8], width: u32, height: u32) -> Vec<u8> {
    display_rgba8_with(layout, raw, width, height, false, false)
}

/// [`display_rgba8`] with what the decision asks of the output pass: `encode_srgb` encodes each channel with the sRGB transfer function
/// (a linear word), `swap_rb` shows red and blue exchanged (a B-first float word). Cost: per pixel on the CPU, only in the final copy
/// of a saved frame (no window); the live present has no such work.
pub fn display_rgba8_with(layout: DisplayLayout, raw: &[u8], width: u32, height: u32, encode_srgb: bool, swap_rb: bool) -> Vec<u8> {
    let n = width as usize * height as usize;
    let mut out = Vec::with_capacity(4 * n);
    let enc = |v: u8| if encode_srgb { (srgb_encode(v as f32 / 255.0) * 255.0 + 0.5) as u8 } else { v };
    let enc10 = |v: u32| if encode_srgb { (srgb_encode(v as f32 / 1023.0) * 255.0 + 0.5) as u8 } else { to8(v) };
    let swap = |[r, g, b, a]: [u8; 4]| if swap_rb { [b, g, r, a] } else { [r, g, b, a] };
    let bpp = layout.bytes_per_pixel() as usize;
    for px in raw.chunks_exact(bpp).take(n) {
        let rgba = match layout {
            DisplayLayout::Rgba16F => {
                let ch = |i: usize| float_to8(f16_to_f32(u16::from_le_bytes([px[2 * i], px[2 * i + 1]])), encode_srgb);
                [ch(0), ch(1), ch(2), 255]
            }
            _ => {
                let w = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                match layout {
                    DisplayLayout::A2B10G10R10 => [enc10(w & 0x3FF), enc10((w >> 10) & 0x3FF), enc10((w >> 20) & 0x3FF), 255],
                    DisplayLayout::A2R10G10B10 => [enc10((w >> 20) & 0x3FF), enc10((w >> 10) & 0x3FF), enc10(w & 0x3FF), 255],
                    DisplayLayout::Rgba8 => [enc(px[0]), enc(px[1]), enc(px[2]), 255],
                    _ => [enc(px[2]), enc(px[1]), enc(px[0]), 255],
                }
            }
        };
        out.extend_from_slice(&swap(rgba));
    }
    out
}

// ---------------------------------------------------------------------------------------------
// The hole pattern
// ---------------------------------------------------------------------------------------------

/// Side of one pattern cell in pixels.
pub const CELL: u32 = 16;

/// The hole pattern: a checkerboard of magenta and dark grey cells (no real picture looks like it).
pub fn pattern_rgba8(x: u32, y: u32) -> [u8; 4] {
    if (x / CELL + y / CELL) % 2 == 0 { [255, 0, 255, 255] } else { [40, 40, 40, 255] }
}

/// The pattern's pixel as the device holds it in `layout`.
pub fn pattern_bytes(layout: DisplayLayout, x: u32, y: u32) -> [u8; 4] {
    let [r, g, b, _] = pattern_rgba8(x, y);
    let ten = |v: u8| (v as u32 * 1023 + 127) / 255;
    match layout {
        DisplayLayout::A2B10G10R10 => (3u32 << 30 | ten(b) << 20 | ten(g) << 10 | ten(r)).to_le_bytes(),
        DisplayLayout::A2R10G10B10 => (3u32 << 30 | ten(r) << 20 | ten(g) << 10 | ten(b)).to_le_bytes(),
        DisplayLayout::Rgba8 => [r, g, b, 255],
        DisplayLayout::Bgra8 => [b, g, r, 255],
        // (Never the hole pattern's layout; a half float pixel is 8 bytes, which this 4 byte form cannot hold.)
        DisplayLayout::Rgba16F => unreachable!("the hole pattern is drawn in a 4 byte layout"),
    }
}

/// A display-sized image in `layout` filled with the hole pattern, read back through the recorder. The device bytes,
/// 4 a pixel, row after row. The reason it exists: a display buffer nothing in the frame wrote is the pattern, and the
/// picture takes the same path a drawn buffer takes.
pub fn pattern_picture<P: super::prtpics::policy::Policy, F: crate::gpu::native_frame::issue::allwhy::writer_log::WriterFence>(rec: &mut VkRecorder<P, F>, width: u32, height: u32, layout: DisplayLayout) -> Result<Vec<u8>, String> {
    use super::issue::seam::{Recorder, Use};
    let c = ctx();
    if layout.bytes_per_pixel() != 4 {
        return Err(format!("the hole pattern has no {layout:?} form"));
    }
    let bytes = 4 * width as u64 * height as u64;
    unsafe {
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(layout.format())
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC);
        let image = c.device.create_image(&ici, None).map_err(vk_lost("vkCreateImage")).map_err(|e| format!("create display image {width}x{height}: {e}"))?;
        // Device-local memory from the shared placer (a range of a block, or an allocation of its own where the device requires
        // one). The range goes back with the image; the block stays for the next picture and goes with the store's blocks
        // (`NativeImages::drop` frees every block no image is in).
        let placer = SharedPlacer::default();
        let placed = match placer.place_on(c, image) {
            Ok(p) => p,
            Err(e) => {
                super::bindless::destroy_owned_image(&c.device, image);
                return Err(e);
            }
        };
        let free = |image: vk::Image| {
            super::bindless::destroy_owned_image(&c.device, image);
            placer.release_on(c, image);
        };
        if let Err(e) = c.device.bind_image_memory(image, placed.memory, placed.offset).map_err(vk_lost("vkBindImageMemory")) {
            free(image);
            return Err(format!("bind display image: {e}"));
        }
        let (buf, bmem, ptr) = match c.host_buffer(bytes, vk::BufferUsageFlags::TRANSFER_SRC) {
            Ok(x) => x,
            Err(e) => {
                free(image);
                return Err(e);
            }
        };
        let px = std::slice::from_raw_parts_mut(ptr, bytes as usize);
        for y in 0..height {
            for x in 0..width {
                let o = 4 * (y as usize * width as usize + x as usize);
                px[o..o + 4].copy_from_slice(&pattern_bytes(layout, x, y));
            }
        }
        rec.image_use(image, vk::ImageAspectFlags::COLOR, Use::TransferDst);
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
            .image_extent(vk::Extent3D { width, height, depth: 1 });
        c.device.cmd_copy_buffer_to_image(rec.cmd(), buf, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
        let out = rec.read_image(image, vk::ImageAspectFlags::COLOR, vk::Extent3D { width, height, depth: 1 }, bytes);
        c.device.destroy_buffer(buf, None);
        c.device.free_memory(bmem, None);
        free(image);
        out.map_err(|e| format!("display read back: {e}"))
    }
}

// ---------------------------------------------------------------------------------------------
// The picture of the hole areas
// ---------------------------------------------------------------------------------------------

/// `holes-<i>.png`: the display's size, dark where nothing is named, each hole area on the display buffer drawn in
/// a red wash with a bright outline. Areas of other surfaces are not on the display and are not drawn.
pub fn holes_picture(width: u32, height: u32, display: u64, areas: &[Area]) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    let mut px = vec![0u8; 4 * w * h];
    for p in px.chunks_exact_mut(4) {
        p.copy_from_slice(&[20, 20, 24, 255]);
    }
    for a in areas.iter().filter(|a| a.surface == display) {
        let (x0, y0) = (a.x as usize, a.y as usize);
        let (x1, y1) = ((a.x as usize + a.w as usize).min(w), (a.y as usize + a.h as usize).min(h));
        for y in y0..y1 {
            for x in x0..x1 {
                let edge = x == x0 || x + 1 == x1 || y == y0 || y + 1 == y1;
                let o = 4 * (y * w + x);
                px[o..o + 4].copy_from_slice(if edge { &[255, 80, 80, 255] } else { &[150, 30, 30, 255] });
            }
        }
    }
    px
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_saved_word_passes_under_its_layout_and_the_hdr_word_does_not() {
        let sdr = [vk::ColorSpaceKHR::SRGB_NONLINEAR];
        assert_eq!(display_for(0x8100_0000_2200_0000, vk::Format::A2B10G10R10_UNORM_PACK32, &sdr), Ok(DisplayLayout::A2B10G10R10));
        assert_eq!(display_for(0x8100_0704_2200_0000, vk::Format::A2B10G10R10_UNORM_PACK32, &PICTURE_SPACES), Err(Field::HdrNotOffered));
    }

    #[test]
    fn the_layout_is_the_images_own_and_only_a_format_outside_the_layouts_is_refused() {
        let sdr = 0x8100_0000_2200_0000;
        for other in [vk::Format::A2R10G10B10_UNORM_PACK32, vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM, vk::Format::R16G16B16A16_SFLOAT] {
            assert_eq!(display_for(sdr, other, &PICTURE_SPACES).map(|l| l.format()), Ok(other), "{other:?}");
        }
        assert_eq!(display_for(sdr, vk::Format::UNDEFINED, &PICTURE_SPACES), Err(Field::ImageFormat));
        // Any other word is drawn by the image's format too.
        for word in [0x8100_0000_2200_0001u64, 0x8100_0000_2300_0000, 0x8100_0000_0000_0000, 0x8000_0000_2200_0000, 0, u64::MAX] {
            assert!(display_for(word, vk::Format::A2B10G10R10_UNORM_PACK32, &PICTURE_SPACES).is_ok(), "{word:#018x}");
        }
    }

    fn halves(v: [f32; 4]) -> Vec<u8> {
        // The test's own encoder for the values it uses (exact halves: 0, 0.25, 0.5, 1, 2, -1).
        let h = |x: f32| -> u16 {
            match x {
                0.0 => 0x0000,
                0.25 => 0x3400,
                0.5 => 0x3800,
                1.0 => 0x3C00,
                2.0 => 0x4000,
                -1.0 => 0xBC00,
                _ => panic!("no half for {x}"),
            }
        };
        v.iter().flat_map(|&x| h(x).to_le_bytes()).collect()
    }

    #[test]
    fn half_float_pixels_are_scaled_clamped_and_the_swizzle_exchanges_red_and_blue() {
        assert_eq!(DisplayLayout::Rgba16F.bytes_per_pixel(), 8);
        assert_eq!(DisplayLayout::of(vk::Format::R16G16B16A16_SFLOAT), Some(DisplayLayout::Rgba16F));
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24), "the smallest subnormal");
        assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7E00).is_nan());
        let raw = halves([1.0, 0.5, 0.0, 1.0]);
        assert_eq!(display_rgba8(DisplayLayout::Rgba16F, &raw, 1, 1), vec![255, 128, 0, 255]);
        // Out of range values are clamped (2 is white, -1 black).
        assert_eq!(display_rgba8(DisplayLayout::Rgba16F, &halves([2.0, -1.0, 0.0, 0.0]), 1, 1), vec![255, 0, 0, 255]);
        // The B-first word's swizzle.
        assert_eq!(display_rgba8_with(DisplayLayout::Rgba16F, &raw, 1, 1, false, true), vec![0, 128, 255, 255]);
    }

    #[test]
    fn a_linear_word_is_encoded_by_the_srgb_function_in_every_layout_and_the_plain_path_changes_nothing() {
        // sRGB encode (IEC 61966-2-1): 0 -> 0, 1 -> 1, 0.25 linear -> 0.5370 (137), 0.5 linear -> 0.7354 (188), 0.002 linear -> 12.92 * 0.002 (7 / 255 = 0.0275... rounds to 7).
        let f = halves([0.25, 0.5, 1.0, 1.0]);
        assert_eq!(display_rgba8_with(DisplayLayout::Rgba16F, &f, 1, 1, true, false), vec![137, 188, 255, 255]);
        assert_eq!(display_rgba8_with(DisplayLayout::Rgba16F, &f, 1, 1, false, false), display_rgba8(DisplayLayout::Rgba16F, &f, 1, 1));
        // 8-bit: 64/255 = 0.251 linear -> 137; 0 and 255 stay.
        assert_eq!(display_rgba8_with(DisplayLayout::Rgba8, &[64, 0, 255, 9], 1, 1, true, false), vec![137, 0, 255, 255]);
        assert_eq!(display_rgba8_with(DisplayLayout::Bgra8, &[64, 0, 255, 9], 1, 1, true, false), vec![255, 0, 137, 255]);
        // 10-bit: red 1023 stays, 0 stays, 256/1023 = 0.2503 linear -> 137.
        let w: u32 = 3 << 30 | 0 << 20 | 256 << 10 | 1023;
        assert_eq!(display_rgba8_with(DisplayLayout::A2B10G10R10, &w.to_le_bytes(), 1, 1, true, false), vec![255, 137, 0, 255]);
        assert_eq!(display_rgba8_with(DisplayLayout::A2B10G10R10, &w.to_le_bytes(), 1, 1, false, false), display_rgba8(DisplayLayout::A2B10G10R10, &w.to_le_bytes(), 1, 1));
        // The encode is monotone over the whole range of a byte.
        let mut last = 0;
        for v in 0..=255u8 {
            let e = display_rgba8_with(DisplayLayout::Rgba8, &[v, v, v, 0], 1, 1, true, false)[0];
            assert!(e >= last && e >= v, "{v}");
            last = e;
        }
    }

    #[test]
    fn a2b10g10r10_scales_each_channel_and_keeps_the_order() {
        // red 1023, green 512, blue 0, alpha 1
        let w: u32 = 1 << 30 | 0 << 20 | 512 << 10 | 1023;
        let rgba = display_rgba8(DisplayLayout::A2B10G10R10, &w.to_le_bytes(), 1, 1);
        assert_eq!(rgba, vec![255, to8(512), 0, 255]);
        assert_eq!(to8(0), 0);
        assert_eq!(to8(1023), 255);
        // The same bits in the other layout swap red and blue.
        assert_eq!(display_rgba8(DisplayLayout::A2R10G10B10, &w.to_le_bytes(), 1, 1), vec![0, to8(512), 255, 255]);
        assert_eq!(display_rgba8(DisplayLayout::Bgra8, &[1, 2, 3, 4], 1, 1), vec![3, 2, 1, 255]);
        assert_eq!(display_rgba8(DisplayLayout::Rgba8, &[1, 2, 3, 4], 1, 1), vec![1, 2, 3, 255]);
    }

    #[test]
    fn the_pattern_survives_the_device_format_and_the_conversion() {
        for layout in [DisplayLayout::A2B10G10R10, DisplayLayout::A2R10G10B10, DisplayLayout::Rgba8, DisplayLayout::Bgra8] {
            let (w, h) = (2 * CELL, CELL + 1);
            let mut raw = Vec::new();
            for y in 0..h {
                for x in 0..w {
                    raw.extend_from_slice(&pattern_bytes(layout, x, y));
                }
            }
            let rgba = display_rgba8(layout, &raw, w, h);
            for y in 0..h {
                for x in 0..w {
                    let o = 4 * (y * w + x) as usize;
                    assert_eq!(&rgba[o..o + 4], &pattern_rgba8(x, y), "{layout:?} at {x},{y}");
                }
            }
        }
        assert_ne!(pattern_rgba8(0, 0), pattern_rgba8(CELL, 0), "neighbouring cells differ");
        assert_eq!(pattern_rgba8(0, 0), pattern_rgba8(CELL, CELL));
    }

    #[test]
    fn the_hole_picture_draws_only_areas_of_the_display() {
        let a = |surface, x, y, w, h| Area { surface, x, y, w, h };
        let p = holes_picture(8, 6, 0x100, &[a(0x100, 2, 1, 4, 3), a(0x200, 0, 0, 8, 6)]);
        let at = |x: usize, y: usize| p[4 * (y * 8 + x)..4 * (y * 8 + x) + 4].to_vec();
        assert_eq!(at(0, 0), vec![20, 20, 24, 255], "an area of another surface is not drawn");
        assert_eq!(at(2, 1), vec![255, 80, 80, 255], "outline");
        assert_eq!(at(3, 2), vec![150, 30, 30, 255], "inside");
        assert_eq!(at(6, 2), vec![20, 20, 24, 255], "outside, to the right");
        // An area past the edge is cut at the picture.
        let q = holes_picture(4, 4, 1, &[a(1, 2, 2, 10, 10)]);
        assert_eq!(q.len(), 4 * 16);
    }
}
