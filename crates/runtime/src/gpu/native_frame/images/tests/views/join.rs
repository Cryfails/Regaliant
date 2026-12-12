//! Follow-up device tests of the image store's tables (lane fuim1imgdevjoi, rows of the im3 list): the storage and cube-store forms of
//! a view, the reuse of a texture entry by a target, the recorded order of a made texture's staging copy, `retire`, and the sampler memo.
//! Same rig as the tests above (a device and the real recorder; no Vulkan device skips each test with a printed reason).
//!
//! Rules, from the primary text:
//! - Vulkan spec, "Image View Creation" (VkImageViewCreateInfo valid usage): "If usage contains VK_IMAGE_USAGE_STORAGE_BIT ... then
//!   the image view's format features must contain VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT" and a storage view of a descriptor needs
//!   the identity swizzle: "If ... the view is used as a storage image ... components.r/g/b/a must be VK_COMPONENT_SWIZZLE_IDENTITY"
//!   (spec, Image Views, "Image View Creation": image views used as storage images need the identity mapping), so a storage view is
//!   the identity mapping on one mip level and a sampled view keeps the T#'s swizzle.
//! - Vulkan spec, VkImageViewCreateInfo, "Image View Type" table: a CUBE or CUBE_ARRAY image view is a sampled form; the layers of a
//!   cube image are written through a 2D_ARRAY view of the image (a cube-compatible image allows 2D_ARRAY views of its layers).
//! - Vulkan spec, `vkCmdCopyBufferToImage` and "Synchronization and Cache Control": a copy is a command in the stream, and commands
//!   recorded after it in submission order see its writes after the barrier the recorder puts between them.
//! - RDNA 2 ISA Table 45: T# TYPE (word 3 bits 31:28, 9 2D, 10 3D, 11 cube, 13 2D array), DST_SEL (word 3 bits 11:0), BASE_LEVEL.
//!
//! Cost per frame of the rules under test: none from the tests; a T# used again is one hash lookup, a retired image costs one pass over its views.

use super::*;
use crate::gpu::native_frame::bindless;

/// A T# of 64x64 RGBA8 (format 56) at `base` of type `ty`, DEPTH field `depth_field`, 64 KiB S swizzle mode (9), one level, `dst` selects.
fn form_words(base: u64, ty: u32, depth_field: u32, dst: u32) -> [u32; 8] {
    let (w, h) = (64u32, 64u32);
    [(base >> 8) as u32, ((base >> 40) as u32 & 0xff) | (56 << 20) | (((w - 1) & 3) << 30), ((w - 1) >> 2) | ((h - 1) << 14) | (1 << 31), dst | (9 << 20) | (ty << 28), depth_field, 0, 0, 0]
}

const SWAPPED_DST: u32 = 5 | (4 << 3) | (6 << 6) | (7 << 9);
const IDENTITY_RAW: [i32; 4] = [0; 4];

fn rgba8_usable(what: &str) -> bool {
    let usage = NativeImages::<NoDiag>::usage_of(vk::Format::R8G8B8A8_UNORM, false);
    let need = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE;
    if !usage.contains(need) {
        eprintln!("{what} skipped: the device lacks sampled or storage use of RGBA8 ({usage:?})");
        return false;
    }
    true
}

fn key_with(store: &NativeImages, base: u64, purpose: Purpose) -> Vec<ViewKey> {
    store.active.surfaces[&base].views.keys().filter(|k| k.purpose == purpose).copied().collect()
}

#[test]
fn a_storage_view_is_the_identity_mapping_on_one_level() {
    let what = "a_storage_view_is_the_identity_mapping_on_one_level";
    let Some(mut rig) = rig(what) else { return };
    if !rgba8_usable(what) {
        return;
    }
    let mut store = NativeImages::new();
    let mut sink = Sink;
    // A 3-level 256x256 image whose T# swaps DST_SEL X and Y (ISA Table 45): its sampled view keeps the swap and its levels, its storage view
    // is the identity mapping of one level (the T#'s BASE_LEVEL), whatever the T#'s selects and last level.
    let sampled_t = t_sharp(A, 3, 0, 2, SWAPPED_DST);
    let sampled = store.texture(&mut rig.io(&mut sink), &sampled_t, false).unwrap_or_else(|e| panic!("sampled: {e}"));
    let sk = key_with(&store, A, Purpose::Sampled);
    assert_eq!(sk.len(), 1);
    assert_ne!(sk[0].comps, IDENTITY_RAW, "the sampled view carries the T#'s swizzle");
    assert_eq!(sk[0].levels, (0, 3));
    for base_level in 0..3u32 {
        next_command(&mut store);
        let stored_t = t_sharp(A, 3, base_level, 2, SWAPPED_DST);
        let stored = store.texture(&mut rig.io(&mut sink), &stored_t, true).unwrap_or_else(|e| panic!("storage level {base_level}: {e}"));
        assert_eq!(stored.image, sampled.image, "one image");
        assert_ne!(stored.view, sampled.view, "a storage view is not the sampled view");
        let key = *store.active.surfaces[&A].views.iter().find(|(_, v)| **v == stored.view).map(|(k, _)| k).expect("the storage key");
        assert_eq!(key.purpose, Purpose::Storage);
        assert_eq!(key.comps, IDENTITY_RAW, "level {base_level}: identity mapping");
        assert_eq!(key.levels, (base_level, 1), "level {base_level}: one level");
        assert_eq!(key.ty, vk::ImageViewType::TYPE_2D.as_raw());
    }
    // Four views: the sampled one and one storage view for each of the three levels.
    assert_eq!(store.active.surfaces[&A].views.len(), 4, "{:?}", views_of(&store, A));
    // Must change nothing: the same T# bound again, sampled or stored, makes no view and gives the same handles.
    let before = store.active.surfaces[&A].views.len();
    for _ in 0..3 {
        next_command(&mut store);
        assert_eq!(store.texture(&mut rig.io(&mut sink), &sampled_t, false).unwrap().view, sampled.view);
        assert_eq!(store.texture(&mut rig.io(&mut sink), &t_sharp(A, 3, 1, 2, SWAPPED_DST), true).unwrap().view, store.active.surfaces[&A].views.iter().find(|(k, _)| k.purpose == Purpose::Storage && k.levels == (1, 1)).map(|(_, v)| *v).unwrap());
    }
    assert_eq!(store.active.surfaces[&A].views.len(), before);
    // DST_SEL 3 (SQ_SEL_RESERVED_1) is ONE (covdesc2t2): a store reads the identity mapping whatever the selects say, so it makes no new view.
    let reserved = t_sharp(A, 3, 0, 2, 3 | (4 << 3) | (6 << 6) | (7 << 9));
    assert!(store.texture(&mut rig.io(&mut sink), &reserved, true).is_ok());
    assert_eq!(store.active.surfaces[&A].views.len(), before, "the level-0 storage view of the same image is reused");
    rig.flush(&mut store);
}

#[test]
fn every_t_sharp_form_has_its_sampled_and_its_storage_view_type() {
    let what = "every_t_sharp_form_has_its_sampled_and_its_storage_view_type";
    let Some(mut rig) = rig(what) else { return };
    if !rgba8_usable(what) {
        return;
    }
    // (name, T# type, DEPTH field, layers, sampled view type, storage view type): a 2D T# is a 2D view either way, a 2D array an array
    // view; a cube (DEPTH 5, six faces) and a cube array (DEPTH 11, twelve) are sampled as CUBE_ARRAY (one form of a sampled cube) and stored
    // as the 2D array of their faces; a volume is a 3D view either way (Vulkan "Image View Type" table).
    let forms: [(&str, u32, u32, u32, vk::ImageViewType, vk::ImageViewType); 5] = [
        ("2d", 9, 0, 1, vk::ImageViewType::TYPE_2D, vk::ImageViewType::TYPE_2D),
        ("2d array", 13, 3, 4, vk::ImageViewType::TYPE_2D_ARRAY, vk::ImageViewType::TYPE_2D_ARRAY),
        ("cube", 11, 5, 6, vk::ImageViewType::CUBE_ARRAY, vk::ImageViewType::TYPE_2D_ARRAY),
        ("cube array", 11, 11, 12, vk::ImageViewType::CUBE_ARRAY, vk::ImageViewType::TYPE_2D_ARRAY),
        ("3d", 10, 3, 1, vk::ImageViewType::TYPE_3D, vk::ImageViewType::TYPE_3D),
    ];
    for (form, ty, depth, layers, sampled_ty, storage_ty) in forms {
        let mut store = NativeImages::new();
        let mut sink = Sink;
        let words = form_words(A, ty, depth, SWAPPED_DST);
        let sampled = match store.texture(&mut rig.io(&mut sink), &words, false) {
            Ok(s) => s,
            Err(e) if e == crate::gpu::native_frame::images::name::IMAGE_CUBE_UNSUPPORTED => {
                eprintln!("{what}: {form} skipped: the device makes no cube compatible image of this size ({e})");
                rig.flush(&mut store);
                continue;
            }
            Err(e) => panic!("{form}: sampled: {e}"),
        };
        next_command(&mut store);
        let stored = store.texture(&mut rig.io(&mut sink), &words, true).unwrap_or_else(|e| panic!("{form}: storage: {e}"));
        assert_eq!(stored.image, sampled.image, "{form}: one image");
        assert_ne!(stored.view, sampled.view, "{form}: two purposes, two views");
        let (sk, tk) = (key_with(&store, A, Purpose::Sampled), key_with(&store, A, Purpose::Storage));
        assert_eq!((sk.len(), tk.len()), (1, 1), "{form}: {:?}", views_of(&store, A));
        assert_eq!(vk::ImageViewType::from_raw(sk[0].ty), sampled_ty, "{form}: sampled type");
        assert_eq!(vk::ImageViewType::from_raw(tk[0].ty), storage_ty, "{form}: storage type");
        assert_eq!(tk[0].comps, IDENTITY_RAW, "{form}: the storage view is the identity mapping");
        assert_eq!(tk[0].levels, (0, 1), "{form}: the storage view is one level");
        assert_ne!(sk[0].comps, IDENTITY_RAW, "{form}: the sampled view keeps the T#'s swizzle");
        if layers > 1 {
            assert_eq!(tk[0].layers, (0, layers), "{form}: the storage view reaches every face or layer");
            assert_eq!(sk[0].layers, (0, layers), "{form}: the sampled view reaches every face or layer");
        }
        // Must change nothing: the forms bound again make no view.
        for _ in 0..3 {
            next_command(&mut store);
            assert_eq!(store.texture(&mut rig.io(&mut sink), &words, false).unwrap().view, sampled.view, "{form}");
            assert_eq!(store.texture(&mut rig.io(&mut sink), &words, true).unwrap().view, stored.view, "{form}");
        }
        assert_eq!(store.active.surfaces[&A].views.len(), 2, "{form}: a second bind of the same T# makes no new view");
        rig.flush(&mut store);
    }
}

#[test]
fn a_stored_cube_is_a_2d_array_view_of_its_faces() {
    let what = "a_stored_cube_is_a_2d_array_view_of_its_faces";
    let Some(mut rig) = rig(what) else { return };
    if !rgba8_usable(what) {
        return;
    }
    let mut store = NativeImages::new();
    let mut sink = Sink;
    // A cube T# (type 11, DEPTH field 5: six faces) written first: the image is made cube compatible, its storage view is the 2D array of
    // the six faces; a read of the same memory through the cube T# is then the CUBE_ARRAY view of the same image.
    let cube = form_words(A, 11, 5, IDENTITY_DST);
    let stored = match store.texture(&mut rig.io(&mut sink), &cube, true) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{what} skipped: the device made no storage view of a cube ({e})");
            return;
        }
    };
    let e = &store.active.surfaces[&A];
    assert_eq!((e.layers, e.cube_ok), (6, true), "six faces, cube compatible");
    let key = *e.views.iter().find(|(_, v)| **v == stored.view).map(|(k, _)| k).expect("the storage key");
    assert_eq!((key.purpose, key.ty, key.layers, key.levels), (Purpose::Storage, vk::ImageViewType::TYPE_2D_ARRAY.as_raw(), (0, 6), (0, 1)));
    next_command(&mut store);
    let read = store.texture(&mut rig.io(&mut sink), &cube, false).unwrap_or_else(|e| panic!("cube read: {e}"));
    assert_eq!(read.image, stored.image);
    assert_ne!(read.view, stored.view);
    let rk = *store.active.surfaces[&A].views.iter().find(|(_, v)| **v == read.view).map(|(k, _)| k).expect("the sampled key");
    assert_eq!((rk.purpose, rk.ty, rk.layers), (Purpose::Sampled, vk::ImageViewType::CUBE_ARRAY.as_raw(), (0, 6)));
    assert_eq!(store.active.surfaces[&A].views.len(), 2);
    // The store form is made once.
    assert_eq!(store.texture(&mut rig.io(&mut sink), &cube, true).unwrap().view, stored.view);
    assert_eq!(store.active.surfaces[&A].views.len(), 2);
    rig.flush(&mut store);
}

// ---------------------------------------------------------------------------------------------
// The target table: a texture entry of the same family
// ---------------------------------------------------------------------------------------------

#[test]
fn a_target_reuses_a_texture_entry_of_the_same_family() {
    let what = "a_target_reuses_a_texture_entry_of_the_same_family";
    let Some(mut rig) = rig(what) else { return };
    let usage = NativeImages::<NoDiag>::usage_of(vk::Format::R8G8B8A8_UNORM, false);
    if !usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED) {
        eprintln!("{what} skipped: the device lacks colour attachment use of RGBA8 ({usage:?})");
        return;
    }
    let mut store = NativeImages::new();
    let mut sink = Sink;
    // A 64x64 RGBA8 texture of the target's swizzle mode (27) is read as a texture first: a Made::Texture entry of that family.
    let mut words = form_words(A, 9, 0, IDENTITY_DST);
    words[3] = (words[3] & !(0x1f << 20)) | (27 << 20);
    let texture = store.texture(&mut rig.io(&mut sink), &words, false).unwrap_or_else(|e| panic!("texture: {e}"));
    assert_eq!(store.active.surfaces[&A].made, Made::Texture);
    let (graves, staged) = (store.retirement.graveyard.len(), store.transfers.staging.len());
    next_command(&mut store);
    // The same memory bound as a colour target of that family: the same image (found, not made again), no upload, nothing buried; its
    // attachment view is a new view of the image, the texture's view stays.
    let spec = colour_target(A, 1, 0, 1);
    let target = store.target(&mut rig.io(&mut sink), spec, Made::Color, None, None).unwrap_or_else(|e| panic!("target over the texture: {e}"));
    assert_eq!(target.image, texture.image, "the texture's image is the target's");
    assert_eq!((store.active.surfaces.len(), store.retirement.graveyard.len(), store.transfers.staging.len()), (1, graves, staged));
    assert_ne!(target.view, texture.view);
    assert_eq!(key_with(&store, A, Purpose::Color).len(), 1);
    assert_eq!(store.active.surfaces[&A].views.len(), 2);
    // Once: the target bound again, and the texture read again, find the same image and views.
    next_command(&mut store);
    assert_eq!(store.target(&mut rig.io(&mut sink), spec, Made::Color, None, None).unwrap(), target);
    assert_eq!(store.texture(&mut rig.io(&mut sink), &words, false).unwrap().view, texture.view);
    assert_eq!((store.active.surfaces.len(), store.active.surfaces[&A].views.len(), store.retirement.graveyard.len()), (1, 2, graves));
    // A target of another family over the texture (another size) is not the same image: it is not found by the reuse rule (the entry is
    // parked or refused, never silently the texture's image).
    next_command(&mut store);
    let other = store.target(&mut rig.io(&mut sink), TargetSpec { width: 32, height: 32, ..spec }, Made::Color, None, None);
    if let Ok(s) = other {
        assert_ne!(s.image, texture.image, "another family is another image");
    }
    rig.flush(&mut store);
}

// ---------------------------------------------------------------------------------------------
// A made texture's staging copy is recorded before the draw that reads it
// ---------------------------------------------------------------------------------------------

#[test]
fn a_made_textures_staging_copy_is_recorded_before_a_read_of_it() {
    let what = "a_made_textures_staging_copy_is_recorded_before_a_read_of_it";
    let Some(mut rig) = rig(what) else { return };
    let mut store = NativeImages::new();
    let mut sink = Sink;
    // A 64x64 RGBA8 texture (sw 9, one level) whose memory the arena holds, tiled as the game tiled it.
    let words = form_words(A, 9, 0, IDENTITY_DST);
    let spec = texture_spec(&words).unwrap_or_else(|e| panic!("T# decode: {e}"));
    let layout = spec.layout.as_ref().expect("the layout");
    let (tiled, mips) = tiled_slice(layout, 0);
    let at = (A - ARENA) as usize;
    rig.arena.bytes[at..at + tiled.len()].copy_from_slice(&tiled);
    assert!(store.transfers.staging.is_empty());
    let made = store.texture(&mut rig.io(&mut sink), &words, false).unwrap_or_else(|e| panic!("texture: {e}"));
    // The upload's staging buffer is held until the frame's fence (the copy is in the recorded stream, not done by the CPU).
    assert!(!store.transfers.staging.is_empty(), "the made texture recorded a copy from a staging buffer");
    let staged = store.transfers.staging.len();
    // The first command recorded after the texture's creation is the read: a copy of the image to a buffer, submitted with the stream.
    // It sees the texture's bytes only if the staging copy was recorded before it (no other write to the image exists).
    let got = rig.rec.read_image_regions(made.image, made.image_aspect, vk::ImageAspectFlags::COLOR, &[(0, 0, 64, 64, 0)], 64 * 64 * 4).expect("read back");
    assert_eq!(first_difference(&got, &mips[0]), None, "the image holds the arena's texels when the first later command reads it");
    // Must change nothing: the T# bound again records no second copy and makes no second staging buffer.
    next_command(&mut store);
    assert_eq!(store.texture(&mut rig.io(&mut sink), &words, false).unwrap(), made);
    assert_eq!(store.transfers.staging.len(), staged);
    rig.flush(&mut store);
    assert!(store.transfers.staging.is_empty(), "the staging buffers are freed after the submit");
}

// ---------------------------------------------------------------------------------------------
// retire
// ---------------------------------------------------------------------------------------------

#[test]
fn retire_leaves_no_view_bindless_slot_or_stencil_link() {
    let what = "retire_leaves_no_view_bindless_slot_or_stencil_link";
    let Some(mut rig) = rig(what) else { return };
    if !rgba8_usable(what) {
        return;
    }
    let mut store = NativeImages::new();
    let mut sink = Sink;
    // Two textures (A with two views, B with one) and a depth and stencil target (C, its stencil plane at P).
    let plane = ARENA + 0x38_0000;
    let words_a = t_sharp(A, 1, 0, 0, IDENTITY_DST);
    let a_sampled = store.texture(&mut rig.io(&mut sink), &words_a, false).unwrap();
    let a_storage = store.texture(&mut rig.io(&mut sink), &words_a, true).unwrap();
    let b_sampled = store.texture(&mut rig.io(&mut sink), &t_sharp(B, 1, 0, 0, IDENTITY_DST), false).unwrap();
    assert_eq!((store.active.surfaces[&A].views.len(), store.active.surfaces[&B].views.len()), (2, 1));
    let depth_format = vk::Format::D32_SFLOAT_S8_UINT;
    let c = gvk::ctx();
    let need = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT | vk::FormatFeatureFlags::SAMPLED_IMAGE;
    let has_stencil = unsafe { c.instance.get_physical_device_format_properties(c.pdev, depth_format) }.optimal_tiling_features.contains(need);
    let mut stencil_made = false;
    if has_stencil {
        let spec = TargetSpec { stencil: true, stencil_base: plane, stencil_sw_mode: 5, ..depth_target(C, depth_format) };
        let stencil = stencil_bytes(&spec, spec.stencil_sw_mode << 4, plane).expect("stencil extent");
        match store.target(&mut rig.io(&mut sink), spec, Made::Depth, None, Some(stencil)) {
            Ok(_) => stencil_made = store.depth_bindings.stencil_of.get(&plane) == Some(&C),
            // The device offers the format, so the bind is the engine's to make: a refusal here is a failure, not a skip.
            Err(e) => panic!("{what}: the stencil target was not made: {e}"),
        }
        assert!(stencil_made, "{what}: the bind of a stencil plane links it to the depth image");
    } else {
        eprintln!("{what}: the device has no {depth_format:?}; the stencil link is not tested");
    }
    // The bindless table (when the device makes one) holds a slot of each of A's views and of B's.
    let mut slots = false;
    {
        match bindless::table() {
            Ok(mut table) => {
                for (s, store_view) in [(&a_sampled, false), (&a_storage, true), (&b_sampled, false)] {
                    let binding = bindless::binding_of_view(vk::ImageViewType::TYPE_2D, vk::Format::R8G8B8A8_UNORM, store_view).expect("a binding");
                    let r = if store_view { table.storage(s.view, binding, None) } else { table.sampled(s.view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, binding, None) };
                    r.unwrap_or_else(|e| panic!("slot: {e}"));
                }
                let held = |t: &bindless::Table, image: vk::Image| t.slot_views().iter().filter(|(_, i)| i.image == image).count();
                assert_eq!((held(&table, a_sampled.image), held(&table, b_sampled.image)), (2, 1));
                slots = true;
            }
            Err(e) => eprintln!("{what}: no bindless table ({e}); its slots are not tested"),
        }
    }
    let old_a = store.active.surfaces[&A].image;
    let graves = store.retirement.graveyard.len();
    let link_before = store.depth_bindings.stencil_of.clone();
    // Retire of a base nothing holds: nothing changes.
    store.retire(ARENA + 0x30_0000);
    assert_eq!((store.active.surfaces.len(), store.retirement.graveyard.len(), store.depth_bindings.stencil_of.clone()), (store.active.surfaces.len(), graves, link_before.clone()));
    // Retire of B (no stencil link of its own): the other links stay.
    store.retire(B);
    assert!(!store.active.surfaces.contains_key(&B));
    assert_eq!(store.depth_bindings.stencil_of, link_before, "a retired image without a link leaves the others");
    // Retire of A: no surface, its views are in the graveyard's entry, its slots are gone from the table, B's retired earlier too.
    store.retire(A);
    assert!(!store.active.surfaces.contains_key(&A));
    assert_eq!(store.retirement.graveyard.len(), graves + 2, "both images are kept for the recorder");
    let buried = store.retirement.graveyard.iter().find(|e| e.image == old_a).expect("A's entry is buried");
    assert_eq!(buried.views.len(), 2);
    if slots {
        let table = bindless::table().expect("the table");
        assert!(table.slot_views().iter().all(|(_, i)| i.image != old_a && i.image != b_sampled.image), "no bindless slot of a retired image's view");
    }
    // The image is made again (a new image and a new view), not the retired handles.
    let again = store.texture(&mut rig.io(&mut sink), &words_a, false).unwrap();
    assert_ne!(again.image, old_a);
    assert_ne!(again.view, a_sampled.view);
    assert_eq!(store.active.surfaces[&A].views.len(), 1);
    // Retire of the depth image: its stencil link goes, and no link names it.
    if stencil_made {
        assert_eq!(store.depth_bindings.stencil_of.get(&plane), Some(&C));
        store.retire(C);
        assert!(!store.active.surfaces.contains_key(&C));
        assert!(store.depth_bindings.stencil_of.values().all(|d| *d != C) && !store.depth_bindings.stencil_of.contains_key(&plane), "{:?}", store.depth_bindings.stencil_of);
    }
    rig.flush(&mut store);
}

#[test]
fn dropping_an_image_store_releases_its_bindless_registrations() {
    use bindless::{Key, Purpose};
    use vk::ImageLayout as L;
    let what = "dropping_an_image_store_releases_its_bindless_registrations";
    let Some(mut rig) = rig(what) else { return };
    if !rgba8_usable(what) {
        return;
    }
    let _stream = bindless::one_stream();
    if let Err(e) = bindless::table() {
        eprintln!("{what} skipped: no bindless table ({e})");
        return;
    }
    let mut store = NativeImages::new();
    let mut other = NativeImages::new();
    let mut sink = Sink;
    let words = t_sharp(A, 1, 0, 0, IDENTITY_DST);
    let sampled = store.texture(&mut rig.io(&mut sink), &words, false).unwrap();
    let storage = store.texture(&mut rig.io(&mut sink), &words, true).unwrap();
    let other_words = t_sharp(B, 1, 0, 0, IDENTITY_DST);
    let survivor = other.texture(&mut rig.io(&mut sink), &other_words, false).unwrap();
    rig.flush(&mut store);
    rig.flush(&mut other);
    let binding = |storage| bindless::binding_of_view(vk::ImageViewType::TYPE_2D, vk::Format::R8G8B8A8_UNORM, storage).unwrap();
    let sampled_key = Key::tsharp(&words, Purpose::SampledReadOnly);
    let general_key = Key::tsharp(&words, Purpose::Sampled);
    let storage_key = Key::tsharp(&words, Purpose::Storage);
    let survivor_key = Key::tsharp(&other_words, Purpose::SampledReadOnly);
    let (slots, survivor_slot, survivor_value) = {
        let mut t = bindless::table().unwrap();
        let read = t.sampled(sampled.view, L::SHADER_READ_ONLY_OPTIMAL, binding(false), Some(sampled_key)).unwrap();
        let general = t.slot_of_view(sampled.view, L::GENERAL).expect("sampled twin");
        let write = t.storage(storage.view, binding(true), Some(storage_key)).unwrap();
        let keep = t.sampled(survivor.view, L::SHADER_READ_ONLY_OPTIMAL, binding(false), Some(survivor_key)).unwrap();
        for (key, slot) in [(sampled_key, read), (general_key, general), (storage_key, write)] {
            let value = t.key_value(&key).unwrap();
            assert_eq!((value.binding, value.index), (slot.binding, slot.index));
            assert_eq!(t.slot_view(slot.binding, slot.index).unwrap().image, sampled.image);
        }
        ([read, general, write], keep, t.key_value(&survivor_key))
    };
    assert!(bindless::any_reachable(std::iter::once(sampled.image)));

    drop(store);

    let mut t = bindless::table().unwrap();
    t.assert_unregistered(sampled.image, sampled.view);
    t.assert_unregistered(storage.image, storage.view);
    for slot in slots {
        assert_eq!(t.slot_view(slot.binding, slot.index), None);
    }
    for key in [sampled_key, general_key, storage_key] {
        assert_eq!(t.key_value(&key), None);
    }
    assert_eq!(t.slot_view(survivor_slot.binding, survivor_slot.index).unwrap().image, survivor.image);
    assert_eq!(t.key_value(&survivor_key), survivor_value);
}

#[test]
fn a_stale_descriptor_key_cannot_change_its_new_owners_layout_or_retire_it() {
    use bindless::{Key, Purpose};
    use vk::ImageLayout as L;
    let what = "a_stale_descriptor_key_cannot_change_its_new_owners_layout_or_retire_it";
    let Some(mut rig) = rig(what) else { return };
    if !rgba8_usable(what) {
        return;
    }
    let _stream = bindless::one_stream();
    if let Err(e) = bindless::table() {
        eprintln!("{what} skipped: no bindless table ({e})");
        return;
    }
    let mut first = NativeImages::new();
    let mut second = NativeImages::new();
    let mut sink = Sink;
    let words = t_sharp(A, 1, 0, 0, IDENTITY_DST);
    let a = first.texture(&mut rig.io(&mut sink), &words, false).unwrap();
    let b = second.texture(&mut rig.io(&mut sink), &words, false).unwrap();
    rig.flush(&mut first);
    rig.flush(&mut second);
    let key = Key::tsharp(&words, Purpose::SampledReadOnly);
    let binding = bindless::binding_of_view(vk::ImageViewType::TYPE_2D, vk::Format::R8G8B8A8_UNORM, false).unwrap();
    bindless::note_layout(a.image, L::SHADER_READ_ONLY_OPTIMAL);
    bindless::note_layout(b.image, L::SHADER_READ_ONLY_OPTIMAL);
    let (new, version) = {
        let mut t = bindless::table().unwrap();
        let old = t.sampled(a.view, L::SHADER_READ_ONLY_OPTIMAL, binding, Some(key)).unwrap();
        let new = t.sampled(b.view, L::SHADER_READ_ONLY_OPTIMAL, binding, Some(key)).unwrap();
        assert_ne!(old, new);
        (new, t.key_version())
    };
    let check = |ok, version| {
        let mut t = bindless::table().unwrap();
        let value = t.key_value(&key).expect("the new view still owns the key");
        assert_eq!((value.binding, value.index, value.layout_ok), (new.binding, new.index, ok));
        assert_eq!(t.key_version(), version);
    };
    check(1, version);
    bindless::note_layout(a.image, L::TRANSFER_SRC_OPTIMAL);
    check(1, version);
    drop(first);
    check(1, version);

    // The real owner still invalidates and restores its key when its layout changes.
    bindless::note_layout(b.image, L::TRANSFER_SRC_OPTIMAL);
    check(0, version + 1);
    bindless::note_layout(b.image, L::SHADER_READ_ONLY_OPTIMAL);
    check(1, version + 2);
}

// ---------------------------------------------------------------------------------------------
// The sampler memo
// ---------------------------------------------------------------------------------------------

fn device_caps() -> SamplerCaps {
    let c = gvk::ctx();
    SamplerCaps { mirror_once: gvk::mirror_clamp(), max_lod_bias: c.limits.max_sampler_lod_bias, max_anisotropy: c.limits.max_sampler_anisotropy, anisotropy: gvk::sampler_anisotropy(), non_seamless: gvk::non_seamless_cube() }
}

#[test]
fn the_sampler_memo_makes_one_vksampler_per_distinct_state() {
    let what = "the_sampler_memo_makes_one_vksampler_per_distinct_state";
    let Some(_rig) = rig(what) else { return };
    let mut store = NativeImages::new();
    // A plain trilinear sampler: clamp edge nowhere, wrap, max lod 2, mip filter linear (min and mag filter bits as `plain` of the S# tests).
    let plain: [u32; 4] = [0, 2048 << 12, (2 << 26) | (1 << 22) | (1 << 20), 0];
    let one = store.sampler_cmp(&plain, false).unwrap_or_else(|e| panic!("sampler: {e}"));
    assert_ne!(one, vk::Sampler::null());
    assert_eq!((store.sampler_cache.samplers.len(), store.sampler_cache.sampler_states.len()), (1, 1));
    // The same words used again, many times: the same object, no new entry (must change nothing).
    for _ in 0..5 {
        assert_eq!(store.sampler_cmp(&plain, false).unwrap(), one);
    }
    assert_eq!((store.sampler_cache.samplers.len(), store.sampler_cache.sampler_states.len()), (1, 1));
    // Another state each: the compare flag, the address mode, the border colour, the max LOD.
    let variants: [([u32; 4], bool); 4] = [(plain, true), ([1, plain[1], plain[2], 0], false), ([0, plain[1], plain[2], 1 << 30], false), ([0, 1024 << 12, plain[2], 0], false)];
    let mut handles = vec![one];
    for (words, compare) in variants {
        let s = store.sampler_cmp(&words, compare).unwrap_or_else(|e| panic!("sampler {words:x?} {compare}: {e}"));
        assert!(!handles.contains(&s), "{words:x?} {compare}: another state is another object");
        assert_eq!(store.sampler_cmp(&words, compare).unwrap(), s);
        handles.push(s);
    }
    assert_eq!((store.sampler_cache.samplers.len(), store.sampler_cache.sampler_states.len()), (5, 5));
    // Another word set that decodes to one of the states (a bit the decode does not read, and the device accepts) is a memo entry of its own
    // that shares the object: one VkSampler per decoded state, not per word set.
    let caps = device_caps();
    let base = rres_sampler::decode_for(plain, false, caps, rres_sampler::SampleUses::default()).expect("plain decodes");
    let mut twin = None;
    for w in 0..4usize {
        for bit in 0..32u32 {
            let mut words = plain;
            words[w] ^= 1 << bit;
            if words != plain && rres_sampler::decode_for(words, false, caps, rres_sampler::SampleUses::default()) == Ok(base) {
                twin = Some(words);
            }
        }
    }
    match twin {
        Some(words) => {
            let before = store.sampler_cache.sampler_states.len();
            assert_eq!(store.sampler_cmp(&words, false).unwrap(), one, "a word set of the same decoded state");
            assert_eq!(store.sampler_cache.sampler_states.len(), before, "no new object");
            assert_eq!(store.sampler_cache.samplers.len(), 6, "its own memo entry");
        }
        None => eprintln!("{what}: no unread S# bit gives a word set of the same state on this device; the shared object is not tested"),
    }
    // An S# the decode refuses (the unnormalized-coordinates bit, S# word 0 bit 15) makes no object and no entry.
    let (memo, states) = (store.sampler_cache.samplers.len(), store.sampler_cache.sampler_states.len());
    let bad = [plain[0] | (1 << 15), plain[1], plain[2], plain[3]];
    assert_eq!(store.sampler_cmp(&bad, false), Err(crate::gpu::native_pass::rres_sampler::refusal_name(rres_sampler::decode_for(bad, false, caps, rres_sampler::SampleUses::default()).unwrap_err())));
    assert_eq!((store.sampler_cache.samplers.len(), store.sampler_cache.sampler_states.len()), (memo, states));
    // The cap: the count of objects made is what the cap reads, and the device's own limit is far above it.
    assert!(u64::from(gvk::ctx().limits.max_sampler_allocation_count) > states as u64);
}

/// The memo holds what the decode reads of the uses (the non-volume proof and the perf_mod): a sampler made under the proof that every use is
/// a non-volume view is not handed to a use without it (the count by name differs), and no use makes a second Vulkan sampler (the state
/// is the xy filters either way, `sampler_states`); an S# with a secondary LOD bias refuses without a perf_mod, and one made under
/// another perf_mod is another sampler.
#[test]
fn the_sampler_memo_keeps_the_non_volume_proof_apart() {
    let Some(_rig) = rig("the_sampler_memo_keeps_the_non_volume_proof_apart") else { return };
    let mut store = NativeImages::new();
    // Aniso-linear min and mag filters with z filter 1 (point): not the xy request; ratio 4:1 asks for the device's feature.
    let words: [u32; 4] = [4 << 9, 2048 << 12, (1 << 24) | (2 << 26) | (3 << 22) | (3 << 20), 0];
    let proof = rres_sampler::SampleUses { non_volume: true, ..Default::default() };
    let none = rres_sampler::SampleUses::default();
    // No refusal without the proof: the xy filters on every axis; one memo entry for each use, one Vulkan sampler for both.
    let made = store.sampler_inner(&words, false, none).unwrap_or_else(|e| panic!("sampler: {e}"));
    assert_eq!(store.sampler_cache.samplers.len(), 1);
    assert_eq!(store.sampler_inner(&words, false, proof).unwrap(), made);
    assert_eq!((store.sampler_cache.samplers.len(), store.sampler_cache.sampler_states.len()), (2, 1));
    assert_eq!(store.sampler_inner(&words, false, proof).unwrap(), made);
    assert_eq!(store.sampler_cache.samplers.len(), 2);
    // The secondary LOD bias: no perf_mod known takes the perf_mod every driver writes (`DEFAULT_PERF_MOD` 4, rule `sampler_lod_bias_sec_default_perf_mod`,
    // aeff23bfc "lod_bias_sec default perf_mod") and is that perf_mod's sampler, not a refusal; a perf_mod makes the sampler, another perf_mod another one
    // (its LOD bias differs).
    let sec: [u32; 4] = [0, 2048 << 12, (2 << 26) | (1 << 22) | (1 << 20) | (16 << 14), 0];
    let k = |k: u8| rres_sampler::SampleUses { perf_mod: Some(k), ..Default::default() };
    let unknown = store.sampler_inner(&sec, false, none).unwrap_or_else(|e| panic!("no perf_mod known: {e}"));
    assert_eq!(store.sampler_inner(&sec, false, k(4)).unwrap(), unknown);
    let full = store.sampler_inner(&sec, false, k(7)).unwrap();
    let half = store.sampler_inner(&sec, false, k(3)).unwrap();
    assert_ne!(full, half);
    assert_eq!(store.sampler_inner(&sec, false, k(7)).unwrap(), full);
    // perf_mod 0 adds nothing: the very sampler of the S# with no secondary bias.
    let zero = [sec[0], sec[1], sec[2] & !(0x3f << 14), sec[3]];
    assert_eq!(store.sampler_inner(&sec, false, k(0)).unwrap(), store.sampler_inner(&zero, false, none).unwrap());
    // A sampler that needs no proof is the same object with or without it (the decoded state is one state).
    let plain: [u32; 4] = [0, 2048 << 12, (2 << 26) | (1 << 22) | (1 << 20), 0];
    let a = store.sampler_inner(&plain, false, none).unwrap();
    assert_eq!(store.sampler_inner(&plain, false, proof).unwrap(), a);
    // force_degamma (S# word 0 bit 20): refused without the proof of the sRGB views, and under it the very Vulkan sampler of the same words
    // with the bit clear (the view does the conversion): no second object, two memo entries. An S# without the bit is unchanged by the proof.
    let set = [plain[0] | (1 << 20), plain[1], plain[2], plain[3]];
    let degamma = rres_sampler::SampleUses { degamma_view: true, ..Default::default() };
    assert_eq!(store.sampler_inner(&set, false, none), Err("rres_sampler_bits_unmapped:force_degamma"));
    let (memo, states) = (store.sampler_cache.samplers.len(), store.sampler_cache.sampler_states.len());
    assert_eq!(store.sampler_inner(&set, false, degamma).unwrap(), a);
    assert_eq!((store.sampler_cache.samplers.len(), store.sampler_cache.sampler_states.len()), (memo + 1, states));
    assert_eq!(store.sampler_inner(&plain, false, degamma).unwrap(), a);
    assert_eq!(store.sampler_cache.sampler_states.len(), states);
}

/// `force_degamma` on a real image (S# word 0 bit 20, RDNA2 ISA Table 46: "force format to srgb if data_format allows"). Vulkan spec,
/// VkImageCreateInfo (`VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT`, `VkImageFormatListCreateInfo`) and VkImageViewCreateInfo (the view's format is
/// compatible with the image's and in its format list). Piece cgshdsampler3: an image is made plain (no flag, no list), and only the first
/// force-degamma use of a guest image makes it again, once, viewable as the sRGB twin with its contents copied on the GPU; the guest image
/// then keeps the flag for every later image of it. A plain use of the same T# keeps working on the new image, a use that is also read another
/// way is refused by name, and a device without image format lists leaves the image as it is and names the refusal.
#[test]
fn a_force_degamma_use_reads_the_image_through_its_srgb_twin() {
    let what = "a_force_degamma_use_reads_the_image_through_its_srgb_twin";
    let Some(mut rig) = rig(what) else { return };
    if !gvk::image_format_list() {
        eprintln!("{what} skipped: the device offers no image format lists");
        return;
    }
    let mut store = NativeImages::new();
    let mut sink = Sink;
    let t = t_sharp(A, 1, 0, 0, IDENTITY_DST);
    let sample = ImageUses { sample: true, ..Default::default() };
    let degamma = ImageUses { degamma: true, ..sample };
    let usage = NativeImages::<NoDiag>::usage_of(vk::Format::R8G8B8A8_UNORM, false);
    if store.srgb_pair_for(vk::Format::R8G8B8A8_UNORM, usage, false, false, (256, 256, 1, 1), false).is_none() {
        eprintln!("{what} skipped: the device makes no RGBA8 image viewable as its sRGB twin ({:?})", store.srgb_views.srgb_limits);
        return;
    }
    // A plain use makes a plain image: no flag, no list, nothing remembered (the must-change-nothing case: no force-degamma sampler reads it).
    let plain = store.texture_used(&mut rig.io(&mut sink), &t, false, sample).unwrap_or_else(|e| panic!("plain: {e}"));
    assert_eq!(store.active.surfaces[&A].srgb_pair, None);
    assert!(store.srgb_views.srgb_family.is_empty());
    assert_eq!(store.active.surfaces[&A].format, vk::Format::R8G8B8A8_UNORM);
    let formats = |store: &NativeImages| {
        let mut f: Vec<(i32, Purpose)> = views_of(store, A).iter().map(|k| (k.format, k.purpose)).collect();
        f.sort_by_key(|k| k.0);
        f
    };
    assert_eq!(formats(&store), vec![(vk::Format::R8G8B8A8_UNORM.as_raw(), Purpose::Sampled)]);
    for _ in 0..3 {
        next_command(&mut store);
        assert_eq!(store.texture_used(&mut rig.io(&mut sink), &t, false, sample).unwrap().view, plain.view);
    }
    assert_eq!((store.srgb_views.srgb_remade, store.active.surfaces[&A].image), (0, plain.image), "plain uses change nothing");
    // The first force-degamma use: the image is made again viewable as the twin (one new image, copied over), the old one retired; the use
    // gets the sRGB view of the new image, a view of its own, the image's own format kept in the surface.
    next_command(&mut store);
    let srgb = store.texture_used(&mut rig.io(&mut sink), &t, false, degamma).unwrap_or_else(|e| panic!("degamma: {e}"));
    assert_eq!(store.srgb_views.srgb_remade, 1);
    assert_ne!(srgb.image, plain.image, "a new image");
    assert_eq!(srgb.image, store.active.surfaces[&A].image);
    assert_eq!(store.active.surfaces[&A].srgb_pair, Some(vk::Format::R8G8B8A8_SRGB));
    assert!(store.srgb_views.srgb_family.contains(&A));
    assert_eq!(srgb.format, vk::Format::R8G8B8A8_UNORM);
    assert_eq!(formats(&store), vec![(vk::Format::R8G8B8A8_UNORM.as_raw(), Purpose::Sampled), (vk::Format::R8G8B8A8_SRGB.as_raw(), Purpose::Sampled)]);
    // The representative surface of the base points at the new image (the display read back uses it, never the retired one).
    assert_eq!(store.held(A).map(|s| s.image), Some(srgb.image));
    // A second use does not make it again; the view is made once.
    next_command(&mut store);
    assert_eq!(store.texture_used(&mut rig.io(&mut sink), &t, false, degamma).unwrap().view, srgb.view);
    assert_eq!(store.srgb_views.srgb_remade, 1);
    // The plain use after it reads the new image through its UNORM view (made again on it).
    let again = store.texture_used(&mut rig.io(&mut sink), &t, false, sample).unwrap();
    assert_eq!((again.image, again.format), (srgb.image, vk::Format::R8G8B8A8_UNORM));
    assert_ne!(again.view, srgb.view);
    assert_eq!(store.active.surfaces[&A].views.len(), 2);
    // A use that is also read another way, or a store through the view: one view cannot be both.
    assert_eq!(store.texture_used(&mut rig.io(&mut sink), &t, false, ImageUses { no_degamma: true, ..degamma }), Err(name::TEXTURE_DEGAMMA_MIXED));
    assert_eq!(store.texture_used(&mut rig.io(&mut sink), &t, true, degamma), Err(name::TEXTURE_DEGAMMA_MIXED));
    // The guest image remembers the flag: made again by any path (here: retired, then read plain), it is made viewable as the twin at once,
    // and a force-degamma use of it needs no second copy.
    store.retire(A);
    next_command(&mut store);
    let third = store.texture_used(&mut rig.io(&mut sink), &t, false, sample).unwrap_or_else(|e| panic!("after retire: {e}"));
    assert_eq!(store.active.surfaces[&A].srgb_pair, Some(vk::Format::R8G8B8A8_SRGB));
    assert_ne!(third.image, srgb.image);
    assert_eq!(store.texture_used(&mut rig.io(&mut sink), &t, false, degamma).map(|s| s.image), Ok(third.image));
    assert_eq!(store.srgb_views.srgb_remade, 1);
    // A guest that gave the memory back takes the flag with it.
    if let Some(range) = store.active.surfaces[&A].range {
        store.retire_gone(&[(range.0, range.0 + range.1)]);
        assert!(!store.srgb_views.srgb_family.contains(&A));
    }
    // A format with no sRGB twin (RGBA16F, T# format 71): refused by name before any image is made.
    let mut float = t_sharp(B, 1, 0, 0, IDENTITY_DST);
    float[1] = (float[1] & !(0x1ff << 20)) | (71 << 20);
    assert_eq!(store.texture_used(&mut rig.io(&mut sink), &float, false, degamma), Err(name::TEXTURE_DEGAMMA_NO_PAIR));
    assert!(!store.active.surfaces.contains_key(&B));
    assert!(!store.srgb_views.srgb_family.contains(&B));
    // A device without image format lists makes the image as before (no flag, no pair): the force-degamma use is refused by its name and
    // makes nothing again; the plain use of the same image is exactly what it was.
    let _none = crate::mem::test_state::device_report::set_image_format_list(false);
    let t2 = t_sharp(C, 1, 0, 0, IDENTITY_DST);
    let p2 = store.texture_used(&mut rig.io(&mut sink), &t2, false, sample).unwrap_or_else(|e| panic!("plain, no lists: {e}"));
    assert_eq!(store.active.surfaces[&C].srgb_pair, None);
    assert_eq!(store.texture_used(&mut rig.io(&mut sink), &t2, false, degamma), Err(name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT));
    assert_eq!((store.srgb_views.srgb_remade, store.active.surfaces[&C].image), (1, p2.image));
    assert_eq!(store.texture_used(&mut rig.io(&mut sink), &t2, false, sample).unwrap().view, p2.view);
    assert_eq!(store.active.surfaces[&C].views.len(), 1);
    rig.flush(&mut store);
}

/// covdesc2t2 R3 (COVDESC-0003, 0004, 0046): an unbound resource is bound as its 1x1 zero stand-in image (made by a zero clear, never from the save): its view carries
/// the selects of the constant 0, so every read is 0,0,0,0; a store to it lands in a scratch image of its own (the console drops it), which no read may see; a normal
/// T# of the same shape is untouched.
#[test]
fn an_unbound_resource_reads_zero_from_its_stand_in_and_a_store_to_it_lands_in_the_scratch() {
    let what = "an_unbound_resource_reads_zero_from_its_stand_in_and_a_store_to_it_lands_in_the_scratch";
    let Some(mut rig) = rig(what) else { return };
    if !rgba8_usable(what) {
        return;
    }
    let mut store = NativeImages::new();
    let mut sink = Sink;
    let read_t = unbound_words(9, 1, false);
    let scratch_t = unbound_words(9, 1, true);
    let sample = ImageUses { sample: true, ..Default::default() };
    let stored = ImageUses { store: true, ..Default::default() };
    let first = store.texture_used(&mut rig.io(&mut sink), &read_t, false, sample).unwrap_or_else(|e| panic!("sampled stand-in: {e}"));
    assert!(is_unbound_base(first.base) && !is_unbound_scratch(first.base));
    assert_eq!(first.format, vk::Format::R8G8B8A8_UNORM);
    let key = *store.active.surfaces[&first.base].views.iter().find(|(_, v)| **v == first.view).map(|(k, _)| k).expect("the stand-in's key");
    assert_eq!(key.comps, [vk::ComponentSwizzle::ZERO.as_raw(); 4], "every select is the constant 0");
    // The same stand-in again: one image, one view.
    next_command(&mut store);
    let again = store.texture_used(&mut rig.io(&mut sink), &read_t, false, sample).unwrap();
    assert_eq!((again.image, again.view), (first.image, first.view));
    assert_eq!(store.active.surfaces[&first.base].views.len(), 1);
    // A store lands in the scratch image, another image; a load beside the store is refused by name, and a read of the scratch alone too.
    next_command(&mut store);
    let wrote = store.texture_used(&mut rig.io(&mut sink), &scratch_t, true, stored).unwrap_or_else(|e| panic!("scratch: {e}"));
    assert!(is_unbound_scratch(wrote.base));
    assert_ne!(wrote.image, first.image, "a store never reaches the image a read sees");
    next_command(&mut store);
    let loads = ImageUses { store: true, fetch: true, ..Default::default() };
    assert_eq!(store.texture_used(&mut rig.io(&mut sink), &scratch_t, true, loads), Err(crate::gpu::native_frame::images::name::TEXTURE_UNBOUND_STORAGE_READ));
    // Must change nothing: a bound T# of the same shape is a normal image of its own, with the T#'s own selects.
    next_command(&mut store);
    let normal = t_sharp(A, 3, 0, 2, SWAPPED_DST);
    let held = store.texture_used(&mut rig.io(&mut sink), &normal, false, sample).unwrap_or_else(|e| panic!("bound: {e}"));
    assert!(!is_unbound_base(held.base));
    assert_ne!(store.active.surfaces[&A].views.keys().next().unwrap().comps, [vk::ComponentSwizzle::ZERO.as_raw(); 4]);
    rig.flush(&mut store);
}

/// covdesc2t3 R3b (COVDESC-0003, 0046): the stand-in kinds on the device. A depth-comparison sample of an unbound resource reads the depth stand-in (its D32 depth twin, selects of the
/// constant 0: the compare result is 0,0,0,0); an atomic that returns no value stores to the integer scratch stand-in and a texel read of it is the named refusal; a multisampled
/// DIM reads the 8-sample stand-in (a device that does not report it names the refusal of its report). Each skips with a printed reason where the device lacks the format.
#[test]
fn covdesc2t3_the_stand_in_kinds_are_ordinary_zero_images_on_the_device() {
    let what = "covdesc2t3_the_stand_in_kinds_are_ordinary_zero_images_on_the_device";
    let Some(mut rig) = rig(what) else { return };
    let mut store = NativeImages::new();
    let mut sink = Sink;
    // The depth stand-in: a compare use.
    let compare = ImageUses { other: true, compared: true, ..Default::default() };
    let depth_t = unbound_words_of(StandIn::Depth, 9, 1, false);
    if NativeImages::<NoDiag>::depth_compare_offer(vk::Format::D32_SFLOAT) {
        let got = store.texture_used(&mut rig.io(&mut sink), &depth_t, false, compare).unwrap_or_else(|e| panic!("depth stand-in: {e}"));
        assert!(is_unbound_base(got.base) && !is_unbound_scratch(got.base));
        assert_eq!(got.format, vk::Format::D32_SFLOAT);
        assert!(got.aspect.contains(vk::ImageAspectFlags::DEPTH));
        let key = *store.active.surfaces[&got.base].views.iter().find(|(_, v)| **v == got.view).map(|(k, _)| k).expect("the depth stand-in's key");
        assert_eq!(key.comps, [vk::ComponentSwizzle::ZERO.as_raw(); 4], "every select is the constant 0");
        // The same stand-in again: one image.
        next_command(&mut store);
        assert_eq!(store.texture_used(&mut rig.io(&mut sink), &depth_t, false, compare).map(|s| s.image), Ok(got.image));
    } else {
        eprintln!("{what}: no D32 depth compare on the device; the depth stand-in is not asked");
    }
    // The integer scratch stand-in of a non-returning atomic: a use that is the atomic alone is bound, a texel read of it is refused by name.
    let atomic = ImageUses { other: true, ..Default::default() };
    for (kind, format) in [(StandIn::Uint, vk::Format::R32_UINT), (StandIn::Sint, vk::Format::R32_SINT)] {
        if !NativeImages::<NoDiag>::usage_of(format, false).contains(vk::ImageUsageFlags::STORAGE) {
            eprintln!("{what}: no storage use of {format:?} on the device");
            continue;
        }
        let t = unbound_words_of(kind, 9, 1, true);
        next_command(&mut store);
        let got = store.texture_used(&mut rig.io(&mut sink), &t, true, atomic).unwrap_or_else(|e| panic!("{kind:?} stand-in: {e}"));
        assert!(is_unbound_scratch(got.base));
        assert_eq!(got.format, format);
        next_command(&mut store);
        let loads = ImageUses { other: true, fetch: true, ..Default::default() };
        assert_eq!(store.texture_used(&mut rig.io(&mut sink), &t, true, loads), Err(crate::gpu::native_frame::images::name::TEXTURE_UNBOUND_STORAGE_READ), "{kind:?}");
    }
    // The multisampled stand-in: a sample of the 8-sample image, or the refusal the device's report names.
    let msaa_t = unbound_words_of(StandIn::Colour, 14, 1, false);
    let sample = ImageUses { sample: true, ..Default::default() };
    next_command(&mut store);
    match store.texture_used(&mut rig.io(&mut sink), &msaa_t, false, sample) {
        Ok(got) => {
            assert!(is_unbound_base(got.base));
            assert!(store.active.surfaces.contains_key(&got.base));
        }
        Err(e) if matches!(e, "image_msaa_samples_unsupported" | "image_msaa_storage_unsupported") => eprintln!("{what}: the device's report refuses the 8-sample stand-in ({e})"),
        Err(e) => panic!("multisampled stand-in: {e}"),
    }
    // Must change nothing: a bound T# of the same shape is an ordinary image.
    next_command(&mut store);
    let normal = t_sharp(A, 3, 0, 2, SWAPPED_DST);
    let held = store.texture_used(&mut rig.io(&mut sink), &normal, false, sample).unwrap_or_else(|e| panic!("bound: {e}"));
    assert!(!is_unbound_base(held.base));
    rig.flush(&mut store);
}

/// covdesc2t4 R3c (COVDESC-0003e, 0003f, 0003g): a NULL stand-in names no image. The image store answers its T# with no image and no view (a Vulkan null descriptor: reads return zero,
/// stores and atomics are discarded), makes no image, enters nothing in the ledger, and refuses it by name where the device does not report `nullDescriptor` (a made-up device report).
/// A scratch stand-in and a bound T# still make their images (must change nothing).
#[test]
fn covdesc2t4_a_null_stand_in_is_no_image_and_needs_the_device_feature() {
    use crate::gpu::native_frame::images::name;
    let what = "covdesc2t4_a_null_stand_in_is_no_image_and_needs_the_device_feature";
    let Some(mut rig) = rig(what) else { return };
    if !rgba8_usable(what) {
        return;
    }
    let mut store = NativeImages::new();
    let mut sink = Sink;
    let sample = ImageUses { sample: true, ..Default::default() };
    let stored = ImageUses { store: true, fetch: true, ..Default::default() };
    let atomic = ImageUses { other: true, ..Default::default() };
    for (kind, format) in [(StandIn::Colour, vk::Format::R8G8B8A8_UNORM), (StandIn::Depth, vk::Format::R32_SFLOAT), (StandIn::Uint, vk::Format::R32_UINT), (StandIn::Sint, vk::Format::R32_SINT)] {
        for ty in [9u32, 10, 13, 14] {
            let t = unbound_null_words_of(kind, ty, 1);
            for (write, uses) in [(false, sample), (true, stored), (true, atomic)] {
                // A device without the feature: the named refusal, nothing made.
                crate::gpu::vk::made_up_null_descriptor(Some(false));
                assert_eq!(store.texture_used(&mut rig.io(&mut sink), &t, write, uses), Err(name::TEXTURE_NULL_DESCRIPTOR), "{kind:?} {ty}");
                // A device with it: no image, no view, the T#'s base and format, no ledger or surface entry.
                crate::gpu::vk::made_up_null_descriptor(Some(true));
                next_command(&mut store);
                let got = store.texture_used(&mut rig.io(&mut sink), &t, write, uses).unwrap_or_else(|e| panic!("{kind:?} {ty}: {e}"));
                assert!(got.is_null() && is_null_stand_in(got.base), "{kind:?} {ty}");
                assert_eq!((got.image, got.view, got.format), (vk::Image::null(), vk::ImageView::null(), format), "{kind:?} {ty}");
                assert!(!store.active.surfaces.contains_key(&got.base), "{kind:?} {ty}: the store holds no image of it");
            }
        }
    }
    crate::gpu::vk::made_up_null_descriptor(None);
    assert!(store.active.surfaces.is_empty(), "nothing was made for any null stand-in");
    // A T# that is no stand-in is its own spec's error as before (the words are checked once the base says it is a null stand-in: a bad TYPE is no stand-in at all).
    // Must change nothing: the scratch stand-in and a bound T# make ordinary images; neither is null.
    next_command(&mut store);
    let scratch = store.texture_used(&mut rig.io(&mut sink), &unbound_words(9, 1, true), true, ImageUses { store: true, ..Default::default() }).unwrap_or_else(|e| panic!("scratch: {e}"));
    assert!(!scratch.is_null() && scratch.image != vk::Image::null());
    next_command(&mut store);
    let normal = t_sharp(A, 3, 0, 2, SWAPPED_DST);
    let held = store.texture_used(&mut rig.io(&mut sink), &normal, false, sample).unwrap_or_else(|e| panic!("bound: {e}"));
    assert!(!held.is_null() && held.view != vk::ImageView::null());
    rig.flush(&mut store);
}

/// covdesc2t4 R7c (COVDESC-0017): a 3D UAV T# of a level above 0 is the plain storage view of that level of the volume the store already made (its creation record fixes depth0),
/// over the window of slices BASE_ARRAY..=DEPTH of that level (RDNA2 ISA Table 45, Mesa `ac_descriptors.c`: DEPTH is the last slice of the bound level). With no such record, a record
/// of another size or of one level, or a window deeper than the level, it stays named; level 0 and every SRV are unchanged.
#[test]
fn covdesc2t4_a_3d_uav_of_a_level_above_0_is_that_level_of_the_volume_the_store_made() {
    use crate::gpu::native_frame::images::name;
    let what = "covdesc2t4_a_3d_uav_of_a_level_above_0_is_that_level_of_the_volume_the_store_made";
    let Some(mut rig) = rig(what) else { return };
    if !rgba8_usable(what) {
        return;
    }
    let mut store = NativeImages::new();
    let mut sink = Sink;
    let sample = ImageUses { sample: true, ..Default::default() };
    let stored = ImageUses { store: true, ..Default::default() };
    // The volume as an SRV: 16x16x16 RGBA8, five levels (MAX_MIP 4), every level in the view.
    let mut srv = volume_of(A, (16, 16, 16), 56);
    srv[5] = 4 << 4;
    srv[3] |= 4 << 16;
    // The UAV T# of level `level`: the T#'s DEPTH is the last slice of the bound level, BASE_ARRAY its first; WIDTH and HEIGHT stay the volume's.
    let uav = |level: u32, base_array: u32, last_slice: u32| {
        let mut w = srv;
        w[3] = (w[3] & !((0xf << 12) | (0xf << 16))) | (level << 12) | (level << 16);
        w[4] = last_slice | (base_array << 16);
        w[5] |= 1;
        w
    };
    // No volume made yet: the depth stays unknown, by the name it had.
    assert_eq!(store.texture_used(&mut rig.io(&mut sink), &uav(1, 0, 7), true, stored), Err(name::TEXTURE_3D_UAV_DEPTH));
    assert_eq!(store.resolve_volume_uav_level(&uav(1, 0, 7), true), Err(name::TEXTURE_3D_UAV_DEPTH));
    // Must change nothing, level 0 and a sampled use: no resolution at all.
    for (w, write) in [(uav(0, 0, 15), true), (uav(1, 0, 7), false), (srv, true), (srv, false)] {
        assert_eq!(store.resolve_volume_uav_level(&w, write), Ok(None));
    }
    let made = match store.texture_used(&mut rig.io(&mut sink), &srv, false, sample) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{what} skipped: the device does not make the 3D RGBA8 chain ({e})");
            return;
        }
    };
    assert_eq!((store.active.surfaces[&A].depth, store.active.surfaces[&A].levels, store.active.surfaces[&A].volume), (16, 5, true));
    next_command(&mut store);
    // Level 1 of the volume is 8 slices deep: the whole level is the plain storage view of that one level of the same image.
    let whole = store.texture_used(&mut rig.io(&mut sink), &uav(1, 0, 7), true, stored).unwrap_or_else(|e| panic!("level 1: {e}"));
    assert_eq!(whole.image, made.image, "the volume's own image");
    let key = *store.active.surfaces[&A].views.iter().find(|(_, v)| **v == whole.view).map(|(k, _)| k).expect("the level's view");
    assert_eq!((key.ty, key.levels, key.slices, key.purpose), (vk::ImageViewType::TYPE_3D.as_raw(), (1, 1), (0, 0), Purpose::Storage));
    assert_eq!(store.active.surfaces[&A].levels, 5, "the volume keeps its chain");
    // The words the store reads memory by: the whole volume, not the window.
    let words = crate::gpu::native_frame::issue::seam::ImageStore::uav_span_words(&store, &uav(1, 0, 7), true).expect("resolved").expect("a volume");
    assert_eq!(crate::gpu::native_frame::images::texture_bytes(&words), crate::gpu::native_frame::images::texture_bytes(&srv));
    // Level 4 (1 slice), level 2 (4 slices, a whole window and its last slice alone): the window is relative to that level.
    for (level, depth) in [(2u32, 4u32), (3, 2), (4, 1)] {
        assert_eq!(store.resolve_volume_uav_level(&uav(level, 0, depth - 1), true).map(|r| r.map(|r| r.1)), Ok(Some((0, 0))), "level {level}");
    }
    // A shorter window and one from a later slice are sliced views of the level, a device feature; without it the use is named.
    for offered in [false, true] {
        crate::gpu::vk::made_up_sliced_view_of_3d(Some(offered));
        for (first, last, want) in [(0u32, 5u32, (0u32, 6u32)), (2, 7, (2, 6)), (7, 7, (7, 1))] {
            let r = store.resolve_volume_uav_level(&uav(1, first, last), true).map(|r| r.map(|r| r.1));
            if offered { assert_eq!(r, Ok(Some(want)), "window {first}..={last}"); } else { assert_eq!(r, Err(name::TEXTURE_3D_SLICE_VIEW), "window {first}..={last}"); }
        }
        // An empty window (BASE_ARRAY past DEPTH) has no slice; a window deeper than the level (DEPTH 8 of a level of 8 slices) is the T# and the image disagreeing.
        assert_eq!(store.resolve_volume_uav_level(&uav(1, 4, 3), true), Err(name::TEXTURE_3D_SLICE_VIEW));
        assert_eq!(store.resolve_volume_uav_level(&uav(1, 0, 8), true), Err(name::TEXTURE_3D_UAV_WINDOW));
    }
    crate::gpu::vk::made_up_sliced_view_of_3d(None);
    // A T# of another size than the volume made, and a level the volume does not have: the depth stays unknown.
    let mut other = uav(1, 0, 7);
    other[2] = (other[2] & !0x3fff) | 7;
    assert_eq!(store.resolve_volume_uav_level(&other, true), Err(name::TEXTURE_3D_UAV_DEPTH));
    assert_eq!(store.resolve_volume_uav_level(&uav(5, 0, 0), true), Err(name::TEXTURE_3D_UAV_DEPTH));
    // The one-level image a UAV of level 0 makes is no chain: a level above 0 of its base stays unknown.
    let mut single = volume_of(B, (16, 16, 4), 56);
    single[5] = 1;
    store.texture_used(&mut rig.io(&mut sink), &single, true, stored).unwrap_or_else(|e| panic!("level 0 UAV: {e}"));
    assert_eq!(store.active.surfaces[&B].levels, 1);
    let mut above = single;
    above[3] |= (1 << 12) | (1 << 16);
    assert_eq!(store.resolve_volume_uav_level(&above, true), Err(name::TEXTURE_3D_UAV_DEPTH));
    rig.flush(&mut store);
}

/// covdesc2t5 (COVDESC-0017): ONE rule names the memory of a 3D UAV T# of a level above 0 for a draw and for a dispatch (`images::texture_span`, `texture_write_span`): the volume the store
/// made, whole, and not the window of one level the T# names (`texture_bytes` of the T#'s own words). With no such volume it is the named `texture_3d_uav_depth_unknown`, never the
/// T#'s own geometry. Every other T# (an SRV, a level 0 UAV, a sampled use) spans what `texture_bytes` says (must change nothing).
#[test]
fn covdesc2t5_one_rule_spans_the_volume_of_a_3d_uav_of_a_level_above_0_for_a_draw_and_a_dispatch() {
    use crate::gpu::native_frame::images::{name, texture_bytes, texture_span, texture_write_bytes, texture_write_span};
    let what = "covdesc2t5_one_rule_spans_the_volume_of_a_3d_uav_of_a_level_above_0_for_a_draw_and_a_dispatch";
    let Some(mut rig) = rig(what) else { return };
    if !rgba8_usable(what) {
        return;
    }
    let mut store = NativeImages::new();
    let mut sink = Sink;
    let sample = ImageUses { sample: true, ..Default::default() };
    let mut srv = volume_of(A, (128, 128, 128), 56);
    srv[5] = 4 << 4;
    srv[3] |= 4 << 16;
    let uav = |level: u32, base_array: u32, last_slice: u32| {
        let mut w = srv;
        w[3] = (w[3] & !((0xf << 12) | (0xf << 16))) | (level << 12) | (level << 16);
        w[4] = last_slice | (base_array << 16);
        w[5] |= 1;
        w
    };
    // No volume yet: the span is the named unknown depth, for a read span and a write span alike (not the T#'s own window geometry).
    assert_eq!(texture_span(&store, &uav(1, 0, 7), true), Err(name::TEXTURE_3D_UAV_DEPTH));
    assert_eq!(texture_write_span(&store, &uav(1, 0, 7)), Err(name::TEXTURE_3D_UAV_DEPTH));
    // Must change nothing before any volume exists: every other T# and use spans what the T# says.
    for (w, write) in [(uav(0, 0, 15), true), (uav(1, 0, 7), false), (srv, true), (srv, false)] {
        assert_eq!(texture_span(&store, &w, write), texture_bytes(&w));
    }
    assert_eq!(texture_write_span(&store, &srv), texture_write_bytes(&srv));
    if let Err(e) = store.texture_used(&mut rig.io(&mut sink), &srv, false, sample) {
        eprintln!("{what} skipped: the device does not make the 3D RGBA8 chain ({e})");
        return;
    }
    // The volume exists: a UAV of any level above 0 spans all of it (the memory of level `n` lies in the volume's chain), whatever its window.
    let volume = texture_bytes(&srv).expect("the volume's bytes");
    let volume_write = texture_write_bytes(&srv).expect("the volume's write bytes");
    // (The T#'s own geometry rounds to the block of its swizzle mode, so a level's own window may coincide with the volume's span: the span below is the volume's for every window,
    // and the windows whose own geometry names other bytes are counted, so the test cannot pass with the two rules equal everywhere.)
    let mut differs = 0;
    for (level, first, last) in [(1u32, 0u32, 63u32), (1, 8, 40), (2, 0, 31), (3, 0, 15), (4, 0, 7)] {
        let w = uav(level, first, last);
        differs += usize::from(texture_bytes(&w) != Ok(volume));
        assert_eq!(texture_span(&store, &w, true), Ok(volume), "level {level} window {first}..={last}");
        assert_eq!(texture_write_span(&store, &w), Ok(volume_write), "level {level} write span");
        // A sampled use of the same words is no UAV store: unchanged.
        assert_eq!(texture_span(&store, &w, false), texture_bytes(&w));
    }
    assert!(differs > 0, "no window has a geometry of its own that names other bytes than the volume's: the test proves nothing");
    // A device without the sliced view still has the span (the bytes of the volume do not depend on the view); the view itself is refused by its own name.
    crate::gpu::vk::made_up_sliced_view_of_3d(Some(false));
    assert_eq!(texture_span(&store, &uav(1, 2, 5), true), Ok(volume));
    assert_eq!(store.resolve_volume_uav_level(&uav(1, 2, 5), true), Err(name::TEXTURE_3D_SLICE_VIEW));
    crate::gpu::vk::made_up_sliced_view_of_3d(None);
    // Another size than the volume made: no span of it.
    let mut other = uav(1, 0, 7);
    other[2] = (other[2] & !0x3fff) | 7;
    assert_eq!(texture_span(&store, &other, true), Err(name::TEXTURE_3D_UAV_DEPTH));
    rig.flush(&mut store);
}
