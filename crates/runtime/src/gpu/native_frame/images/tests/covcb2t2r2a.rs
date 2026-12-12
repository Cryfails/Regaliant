//! covcb2t2r2a (third pass of the CB colour targets, part A): volume targets (COVCB-0069) and linear-general targets (COVCB-0024), the PC way.
//!
//! Sources: AMD PAL `gfx9ColorTargetView.cpp` (`Gfx10ColorTargetView::InitRegisters`: `RESOURCE_TYPE = static_cast<uint32>(imageType)`, `MIP0_DEPTH`
//! of a 3D image is its depth less one, `InitCommonImageView` programs the slices of a 3D view as SLICE_START and SLICE_MAX, and `InitCommonBufferView`
//! with the buffer branch of `InitRegisters` programs a typed buffer as `LINEAR_GENERAL` with the byte offset in SLICE_START); the Vulkan spec
//! (`VkImageCreateInfo` `2D_ARRAY_COMPATIBLE`, VUID-VkImageCreateInfo-flags-00950 and -09403; `VkImageViewCreateInfo` for a 2D array view of a 3D image).
//!
//! Cost per frame: a few bit tests per written colour slot (`color_form`); nothing new for a 2D slot. A volume is one `TYPE_3D` image per surface (made
//! once) and one view per distinct slice range (kept); the device is asked once per (format, usage). A linear row has no work beyond its layout.

use super::*;
use crate::gpu::native_frame::detile::{NativeLayout, SurfaceDesc};
use crate::gpu::native_frame::targets::refusal;

const BASE_LO: u32 = 0x28C60;
const HI: u32 = 0x28E40;
const VIEW: u32 = 0x28C6C;
const ATTRIB: u32 = 0x28C74;
const A2: u32 = 0x28EC0;
const A3: u32 = 0x28EE0;
const ADDR: u64 = 0x10d0980000;

/// A written slot 0: 8_8_8_8 UNORM, `info_extra` ORed into INFO, with the words given.
fn slot(info_extra: u32, view: u32, attrib: u32, a2: u32, a3: u32) -> Regs {
    let mut r = Regs::new();
    set(&mut r, 0x28808, 1 << 4);
    set(&mut r, BASE_LO, (ADDR >> 8) as u32);
    set(&mut r, HI, (ADDR >> 40) as u32);
    set(&mut r, color_info_addr(0), (10 << 2) | info_extra);
    set(&mut r, VIEW, view);
    set(&mut r, ATTRIB, attrib);
    set(&mut r, A2, a2);
    set(&mut r, A3, a3);
    r
}

const LINEAR: u32 = 1 << 7;

/// PAL's buffer view words for `texels` texels at byte offset `offset` from the 256 byte aligned base.
fn buffer_view(offset: u32, texels: u32) -> Regs {
    slot(LINEAR, offset, 0, (texels - 1) << 14, 0)
}

fn volume_regs(depth: u32, first: u32, last: u32, mode: u32) -> Regs {
    slot(0, first | (last << 13), 0, (63 << 14) | 31, (mode << 14) | (2 << 24) | (depth - 1))
}

#[test]
fn linear_general_buffer_view_every_offset_and_texel() {
    for (format_word, kind, bytes) in [(1u32, 0u32, 1u64), (3, 0, 2), (10, 0, 4), (12, 7, 8), (14, 7, 16)] {
        for offset in [0u32, 1, 3, 4, 0x41, 255] {
            for texels in [1u32, 2, 7, 64, 4096] {
                let mut r = buffer_view(offset, texels);
                set(&mut r, color_info_addr(0), (format_word << 2) | (kind << 8) | LINEAR);
                let t = color_target_spec(&r, 0).unwrap();
                assert_eq!(t.form, ColorForm::LinearRow, "{format_word} {offset} {texels}");
                assert_eq!((t.base, t.width, t.height), (ADDR + u64::from(offset), texels, 1));
                assert_eq!((t.slice, t.slice_count, t.layers, t.sw_mode), (0, 1, 1, 0));
                assert_eq!(t.store_layers(), (0, 1));
                let range = target_bytes(&t, false).unwrap();
                assert_eq!((range.base, range.len), (ADDR + u64::from(offset), u64::from(texels) * bytes), "{format_word} {offset} {texels}");
            }
        }
    }
}

#[test]
fn linear_general_residuals_refuse_by_name() {
    let unmodeled = refusal::TARGET_LINEAR_GENERAL_UNMODELED;
    // The pure form rule, on the words of PAL's buffer view (view, attrib, a2, a3) with one word changed. (`color_target_spec` reads the view first, so a SLICE
    // word that is no view reaches it as `target_view_unmodeled`; the draw decode asks the form first, `targets::slot_fields_into`.)
    let form = |info: u32, view: u32, attrib: u32, a2: u32, a3: u32| color_form(info, view, attrib, a2, a3, ADDR);
    let ok = (LINEAR, 5u32, 0u32, 63u32 << 14, 0u32);
    assert_eq!(form(ok.0, ok.1, ok.2, ok.3, ok.4).map(|s| (s.form, s.base, s.view)), Ok((ColorForm::LinearRow, ADDR + 5, 0)));
    // SLICE_START past a byte offset, a slice range, a second row, a swizzle mode, a volume, a bad type, samples, fragments, DCC, a depth.
    assert_eq!(form(ok.0, 256, ok.2, ok.3, ok.4), Err(unmodeled));
    assert_eq!(form(ok.0, 5 | (1 << 13), ok.2, ok.3, ok.4), Err(unmodeled));
    assert_eq!(form(ok.0, ok.1, ok.2, (63 << 14) | 1, ok.4), Err(unmodeled));
    for mode in [1u32, 9, 24, 27] {
        assert_eq!(form(ok.0, ok.1, ok.2, ok.3, mode << 14), Err(unmodeled), "{mode}");
    }
    assert_eq!(form(ok.0, ok.1, ok.2, ok.3, 2 << 24), Err(unmodeled));
    assert_eq!(form(ok.0, ok.1, ok.2, ok.3, 3 << 24), Err(unmodeled));
    assert_eq!(form(ok.0, ok.1, ok.2, ok.3, 3), Err(unmodeled));
    assert_eq!(form(ok.0, ok.1, 1 << 12, ok.3, ok.4), Err(unmodeled));
    assert_eq!(form(ok.0, ok.1, 1 << 15, ok.3, ok.4), Err(unmodeled));
    assert_eq!(form(ok.0 | (1 << 28), ok.1, ok.2, ok.3, ok.4), Err(unmodeled));
    // The 1D and 2D resource types are one row either way (best evidence, G391).
    assert!(form(ok.0, ok.1, ok.2, ok.3, 1 << 24).is_ok());
    // Through the colour spec, a valid buffer view is accepted, and a residual word whose view is valid is refused by the form rule.
    assert!(color_target_spec(&buffer_view(5, 64), 0).is_ok());
    let mut r = buffer_view(0, 64);
    set(&mut r, A3, 27 << 14);
    assert_eq!(color_target_spec(&r, 0), Err(unmodeled));
}

#[test]
fn linear_general_layout_writes_only_its_row() {
    for (format, bytes) in [(vk::Format::R8_UNORM, 1usize), (vk::Format::R32G32B32A32_SFLOAT, 16)] {
        for offset in [1u32, 255] {
            let _ = offset;
            let mut r = buffer_view(offset, 13);
            let word = if bytes == 1 { 1 } else { 14 };
            set(&mut r, color_info_addr(0), (word << 2) | if bytes == 1 { 0 } else { 7 << 8 } | LINEAR);
            let t = color_target_spec(&r, 0).unwrap();
            assert_eq!(t.format, format);
            let desc = target_desc(&t, false).unwrap();
            assert_eq!(desc.linear_pitch, Some(13));
            let layout = NativeLayout::for_game(&desc).unwrap();
            // The extent is the row and nothing more: no padded pitch, no second row, no padding after it.
            assert_eq!(layout.slice_size, (13 * bytes) as u64);
            let packed: Vec<u8> = (0..13 * bytes).map(|i| (i % 251) as u8 + 1).collect();
            let mut tiled = vec![0u8; layout.slice_size as usize + 64];
            layout.tile_mip(&packed, 0, 0, &mut tiled).unwrap();
            assert_eq!(&tiled[..packed.len()], &packed[..], "offset {offset} bytes {bytes}");
            assert!(tiled[packed.len()..].iter().all(|&b| b == 0), "a neighbour of the row was written");
        }
    }
}

#[test]
fn volume_decode_every_mode_and_slice_range() {
    for depth in [1u32, 2, 8, 64] {
        for mode in [5u32, 9, 17, 21, 24, 25, 26, 27] {
            for (first, last) in [(0, 0), (0, depth - 1), (depth / 2, depth - 1)] {
                let t = color_target_spec(&volume_regs(depth, first, last, mode), 0).unwrap();
                assert_eq!(t.form, ColorForm::Volume, "{depth} {mode}");
                assert_eq!((t.layers, t.slice, t.slice_count, t.sw_mode), (depth, first, last - first + 1, mode));
                assert_eq!(t.store_layers(), (0, 1));
                assert_eq!(t.image_layers(), 1);
                assert_eq!(t.base, ADDR);
            }
        }
    }
    // A slice past the depth names no slice (VUID-VkImageViewCreateInfo-subresourceRange-02725).
    assert_eq!(color_target_spec(&volume_regs(8, 0, 8, 9), 0), Err(name::TARGET_VIEW));
    assert_eq!(color_target_spec(&volume_regs(1, 0, 1, 9), 0), Err(name::TARGET_VIEW));
    // A multisampled volume has no image in Vulkan.
    let mut r = volume_regs(8, 0, 0, 9);
    set(&mut r, ATTRIB, (1 << 12) | (1 << 15));
    assert_eq!(color_target_spec(&r, 0), Err(refusal::TARGET_VOLUME_MSAA_UNMODELED));
    // RESOURCE_TYPE 3 names no image type: refused by the slot decode by its own name (`targets::slot_fields`), and by the view check here.
    assert_eq!(color_target_view(0, 0, 0, 3 << 24), Err(name::TARGET_VIEW));
    assert_eq!(color_target_view(0, 0, 0, 2 << 24), Ok(crate::gpu::native_frame::images::target_spec::TargetView { first: 0, last: 0, mip: 0, levels: 1 }));
}

#[test]
fn volume_bytes_are_the_whole_volume() {
    let t = color_target_spec(&volume_regs(16, 3, 7, 9), 0).unwrap();
    let desc = target_desc(&t, false).unwrap();
    assert_eq!(desc.slices, 16);
    let layout = NativeLayout::for_game_3d(&desc).unwrap();
    let range = target_bytes(&t, false).unwrap();
    assert_eq!((range.base, range.len), (ADDR, layout.slice_size));
    // A 2D array of the same depth is its slices times a slice: another size, and a volume is not taken for it.
    let plain = color_target_spec(&slot(0, 0 | (15 << 13), 0, (63 << 14) | 31, (9 << 14) | (1 << 24) | 15), 0).unwrap();
    assert_eq!(plain.form, ColorForm::Plain);
    assert_ne!(target_bytes(&plain, false).unwrap().len, range.len);
}

#[test]
fn volume_target_create_info() {
    let features = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::STORAGE_IMAGE;
    let target = Request { format: vk::Format::R8G8B8A8_UNORM, volume: true, cube: false, width: 64, height: 32, depth: 16, levels: 1, layers: 1, target: true };
    let spec = decide(&target, features, |_| None).unwrap();
    assert_eq!(spec.image_type, vk::ImageType::TYPE_3D);
    assert_eq!((spec.array_layers, spec.extent.depth, spec.samples), (1, 16, vk::SampleCountFlags::TYPE_1));
    assert!(spec.flags.contains(vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE));
    assert!(spec.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT));
    assert_eq!(valid_usage_violation(&spec), None);
    // The same volume a texture makes: no colour attachment, no 2D array compatibility (must change nothing).
    let texture = Request { target: false, ..target };
    let spec = decide(&texture, features, |_| None).unwrap();
    assert!(!spec.flags.contains(vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE));
    assert!(!spec.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT));
    // The valid usage rules the flag brings.
    let mut broken = decide(&target, features, |_| None).unwrap();
    broken.image_type = vk::ImageType::TYPE_2D;
    broken.extent.depth = 1;
    assert_eq!(valid_usage_violation(&broken), Some("2D_ARRAY_COMPATIBLE needs a 3D image"));
    let mut sparse = decide(&target, features, |_| None).unwrap();
    sparse.flags |= vk::ImageCreateFlags::SPARSE_BINDING;
    assert_eq!(valid_usage_violation(&sparse), Some("2D_ARRAY_COMPATIBLE has no sparse flag"));
}

#[test]
fn volume_target_made_up_device_reports() {
    let target = Request { format: vk::Format::R8G8B8A8_UNORM, volume: true, cube: false, width: 64, height: 32, depth: 16, levels: 1, layers: 1, target: true };
    let info = |w, h, d| vk::ImageFormatProperties { max_extent: vk::Extent3D { width: w, height: h, depth: d }, max_mip_levels: 7, max_array_layers: 1, ..Default::default() };
    // The device refused the combination: named, not a near image.
    assert_eq!(decide_volume_target(&target, None), Err(name::TARGET_VOLUME_UNOFFERED));
    // A device whose 3D limit is below the depth: the limit's name.
    assert_eq!(decide_volume_target(&target, Some(info(2048, 2048, 15))), Err(name::IMAGE_OVER_LIMIT));
    assert_eq!(decide_volume_target(&target, Some(info(63, 2048, 16))), Err(name::IMAGE_OVER_LIMIT));
    // Offered with room: made.
    assert_eq!(decide_volume_target(&target, Some(info(64, 32, 16))), Ok(()));
    assert_eq!(decide_volume_target(&target, Some(info(2048, 2048, 2048))), Ok(()));
}

#[test]
fn volume_views_and_layers() {
    // A volume's views are 2D or 2D array views of its slices with one level; its store and barrier layers are the one layer of a 3D image.
    let t = color_target_spec(&volume_regs(16, 3, 7, 9), 0).unwrap();
    assert_eq!((t.slice, t.slice_count), (3, 5));
    assert_eq!(t.store_layers(), (0, 1));
    let one = color_target_spec(&volume_regs(16, 4, 4, 9), 0).unwrap();
    assert_eq!((one.slice, one.slice_count, one.store_layers()), (4, 1, (0, 1)));
    // The family of a volume carries its depth: a volume of another depth is another surface.
    let a = color_target_spec(&volume_regs(16, 0, 0, 9), 0).unwrap();
    let b = color_target_spec(&volume_regs(8, 0, 0, 9), 0).unwrap();
    assert_ne!(a.layers, b.layers);
}

/// The case that must change nothing: a 2D target (RESOURCE_TYPE 1, LINEAR_GENERAL 0) and the 1D type with no bit are `Plain`, with the layers,
/// the bytes and the base the rule had.
#[test]
fn plain_targets_are_unchanged() {
    for resource in [0u32, 1] {
        let r = slot(0, 1 | (2 << 13), 0, (63 << 14) | 31, (9 << 14) | (resource << 24) | 3);
        let t = color_target_spec(&r, 0).unwrap();
        assert_eq!(t.form, ColorForm::Plain);
        assert_eq!((t.base, t.width, t.height, t.layers, t.slice, t.slice_count), (ADDR, 64, 32, 4, 1, 2));
        assert_eq!(t.store_layers(), (1, 2));
        assert_eq!(t.image_layers(), 4);
        let desc = target_desc(&t, false).unwrap();
        assert_eq!(desc.linear_pitch, None);
        assert_eq!(target_bytes(&t, false).unwrap().len, NativeLayout::for_game(&desc).unwrap().slice_size * 4);
    }
    // A written LINEAR_GENERAL bit on a plain word set keeps its refusal by name when any residual word is there.
    let r = slot(LINEAR, 0, 0, (63 << 14) | 31, 9 << 14);
    assert_eq!(color_target_spec(&r, 0), Err(refusal::TARGET_LINEAR_GENERAL_UNMODELED));
}
