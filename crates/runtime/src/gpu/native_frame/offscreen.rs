//! The native frame's picture: the display buffer read back from the device and converted by the display format
//! word to RGBA8, the visible hole pattern, and the picture of the hole areas.
//!
//! Used by `dsport --native-replay` (no window, no swapchain). Everything here is pure CPU code except
//! [`pattern_picture`], which makes a display-format image on the device, fills it with the hole pattern and reads
//! it back through the recorder (the same read back the final copy of a drawn display buffer takes).
//!
//! The display format word (`meta.txt frame.<i>.display`, the video-out pixel format as the title set it): its
//! colour space bits (bits 32 to 47) are zero for the title's SDR format (`0x8100000022000000`) and set for an HDR
//! one (`0x8100070422000000`, PQ-encoded BT.2020; `videoout::is_hdr_format`). The SDR word proves that the buffer holds the
//! values the display shows, so the conversion to the PNG is the format's own channel scaling and nothing else. Only the
//! words in `PROVEN_WORDS` are proven (whole, not by their colour space bits alone); any other word, the HDR one
//! included, is not proven here: the transfer is the hole `display_transfer`, not a guess.

use super::images::SharedPlacer;
use super::issue::barrier::VkRecorder;
use super::issue::seam::Area;
use crate::gpu::vk::ctx;
use ash::vk;

/// The channel order of a display buffer's pixels as the device holds them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisplayLayout {
    /// `A2B10G10R10_UNORM_PACK32`: red in bits 0 to 9, green 10 to 19, blue 20 to 29, alpha 30 to 31.
    A2B10G10R10,
    /// `A2R10G10B10_UNORM_PACK32`: blue in the low bits.
    A2R10G10B10,
    Rgba8,
    Bgra8,
}

impl DisplayLayout {
    pub fn of(format: vk::Format) -> Option<DisplayLayout> {
        Some(match format {
            vk::Format::A2B10G10R10_UNORM_PACK32 => DisplayLayout::A2B10G10R10,
            vk::Format::A2R10G10B10_UNORM_PACK32 => DisplayLayout::A2R10G10B10,
            vk::Format::R8G8B8A8_UNORM => DisplayLayout::Rgba8,
            vk::Format::B8G8R8A8_UNORM => DisplayLayout::Bgra8,
            _ => return None,
        })
    }

    pub fn format(self) -> vk::Format {
        match self {
            DisplayLayout::A2B10G10R10 => vk::Format::A2B10G10R10_UNORM_PACK32,
            DisplayLayout::A2R10G10B10 => vk::Format::A2R10G10B10_UNORM_PACK32,
            DisplayLayout::Rgba8 => vk::Format::R8G8B8A8_UNORM,
            DisplayLayout::Bgra8 => vk::Format::B8G8R8A8_UNORM,
        }
    }
}

/// The display format words the title is proven to register, each with the channel layout the device image under it holds. This is the
/// one list; every other word is refused `display_transfer` (the transfer, and what the low part of the word means, are not proven).
///  - `0x8100000022000000`: the SDR word. Proof: it is the word of all 1802 registration lines of the saved boots and of every saved
///    display dump (`dump-display-f3.txt`: 2248 lines naming it), and in each dump that names the image format (1663) the display
///    image under it is `A2B10G10R10_UNORM_PACK32`. Its colour space bits 32..47 are zero (`videoout::is_hdr_format`).
/// A word is added here only with that evidence: its full 64 bits and the layout the title's image under it has. The HDR word
/// (`0x8100070422000000`, PQ-encoded BT.2020) and any word with another low part are not in the list.
pub const PROVEN_WORDS: [(u64, DisplayLayout); 1] = [(0x8100_0000_2200_0000, DisplayLayout::A2B10G10R10)];

/// The channel layout the proven word `format_word` names; None: the word is not proven.
pub fn proven_layout(format_word: u64) -> Option<DisplayLayout> {
    PROVEN_WORDS.iter().find(|(w, _)| *w == format_word).map(|(_, l)| *l)
}

/// Whether the display format word proves that the buffer holds display values: it is one of `PROVEN_WORDS`, whole (an SDR word
/// with another low part, and the HDR word, are not).
pub fn transfer_proven(format_word: u64) -> bool {
    proven_layout(format_word).is_some()
}

/// Whether the word proves the transfer of an image of `format`: the word is proven and the layout its low part names is the layout of
/// the image's format (a proven word over an image of another layout is not proven: `display_transfer`).
pub fn transfer_proven_for(format_word: u64, format: vk::Format) -> bool {
    match (proven_layout(format_word), DisplayLayout::of(format)) {
        (Some(w), Some(f)) => w == f,
        _ => false,
    }
}

#[inline]
fn to8(v: u32) -> u8 {
    ((v * 255 + 511) / 1023) as u8
}

/// The picture of a display buffer: RGBA8 from the device's bytes (4 bytes a pixel, row after row, no padding),
/// alpha opaque (a display has none).
pub fn display_rgba8(layout: DisplayLayout, raw: &[u8], width: u32, height: u32) -> Vec<u8> {
    let n = width as usize * height as usize;
    let mut out = Vec::with_capacity(4 * n);
    for px in raw.chunks_exact(4).take(n) {
        let w = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
        match layout {
            DisplayLayout::A2B10G10R10 => out.extend_from_slice(&[to8(w & 0x3FF), to8((w >> 10) & 0x3FF), to8((w >> 20) & 0x3FF), 255]),
            DisplayLayout::A2R10G10B10 => out.extend_from_slice(&[to8((w >> 20) & 0x3FF), to8((w >> 10) & 0x3FF), to8(w & 0x3FF), 255]),
            DisplayLayout::Rgba8 => out.extend_from_slice(&[px[0], px[1], px[2], 255]),
            DisplayLayout::Bgra8 => out.extend_from_slice(&[px[2], px[1], px[0], 255]),
        }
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
    }
}

/// A display-sized image in `layout` filled with the hole pattern, read back through the recorder. The device bytes,
/// 4 a pixel, row after row. The reason it exists: a display buffer nothing in the frame wrote is the pattern, and the
/// picture takes the same path a drawn buffer takes.
pub fn pattern_picture(rec: &mut VkRecorder, width: u32, height: u32, layout: DisplayLayout) -> Result<Vec<u8>, String> {
    use super::issue::seam::{Recorder, Use};
    let c = ctx();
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
        let image = c.device.create_image(&ici, None).map_err(|e| format!("create display image {width}x{height}: {e}"))?;
        // Device-local memory from the shared placer (a range of a block, or an allocation of its own where the device requires
        // one). The range goes back with the image; the block stays for the next picture and goes with the store's blocks
        // (`NativeImages::drop` frees every block no image is in).
        let placer = SharedPlacer::default();
        let placed = match placer.place_on(c, image) {
            Ok(p) => p,
            Err(e) => {
                c.device.destroy_image(image, None);
                return Err(e);
            }
        };
        let free = |image: vk::Image| {
            c.device.destroy_image(image, None);
            placer.release_on(c, image);
        };
        if let Err(e) = c.device.bind_image_memory(image, placed.memory, placed.offset) {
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
    fn the_title_sdr_word_proves_the_transfer_and_the_hdr_word_does_not() {
        assert!(transfer_proven(0x8100_0000_2200_0000));
        assert!(!transfer_proven(0x8100_0704_2200_0000));
    }

    #[test]
    fn the_proven_words_are_one_list_and_a_word_is_proven_whole() {
        assert_eq!(PROVEN_WORDS, [(0x8100_0000_2200_0000, DisplayLayout::A2B10G10R10)]);
        assert_eq!(proven_layout(0x8100_0000_2200_0000), Some(DisplayLayout::A2B10G10R10));
        // Zero colour space bits are not enough: another low part, another high part, zero and all ones are not proven.
        for word in [0x8100_0000_2200_0001u64, 0x8100_0000_2300_0000, 0x8100_0000_0000_0000, 0x8000_0000_2200_0000, 0, u64::MAX, 0x8100_0704_2200_0000] {
            assert_eq!(proven_layout(word), None, "{word:#018x}");
            assert!(!transfer_proven(word), "{word:#018x}");
            assert!(!transfer_proven_for(word, vk::Format::A2B10G10R10_UNORM_PACK32), "{word:#018x}");
        }
    }

    #[test]
    fn the_words_layout_is_cross_checked_against_the_images_layout() {
        let sdr = 0x8100_0000_2200_0000;
        assert!(transfer_proven_for(sdr, vk::Format::A2B10G10R10_UNORM_PACK32));
        for other in [vk::Format::A2R10G10B10_UNORM_PACK32, vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM, vk::Format::R16G16B16A16_SFLOAT, vk::Format::UNDEFINED] {
            assert!(!transfer_proven_for(sdr, other), "{other:?}");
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
