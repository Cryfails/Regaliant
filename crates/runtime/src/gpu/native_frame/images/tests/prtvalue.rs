//! A read of a non-resident layer of a partially resident texture (piece prtb5value, owner G391): the layer holds the device's value (zero bytes, Vulkan
//! `residencyNonResidentStrict`: "as if the resource was populated with 0"), the read is accepted and counted under `prt_nonresident_device_value` with the
//! suffixes that keep a difference from the source visible, and nothing is refused for residency.
use super::*;
use crate::gpu::native_frame::issue::seam::fakes::OneRun;

/// A pool of four layers (RGBA8 spec, six levels): the spec, its base and its slice size.
fn pool() -> (TextureSpec, u64, u64) {
    let s = texture_spec(&view_tsharp(6, 0, 5, 4)).unwrap();
    let (base, slice) = (s.t.base, s.layout.as_ref().unwrap().slice_size);
    (s, base, slice)
}

/// Bytes of a four-layer pool: every byte a function of its place, so a texel of one layer is not one of another.
fn texels(slice: u64) -> Vec<u8> {
    (0..4 * slice as usize).map(|i| (i.wrapping_mul(31) ^ (i >> 7)) as u8 | 1).collect()
}

fn upload(arena: &dyn Arena, s: &TextureSpec, view: Option<&ViewFill>, first: u32) -> (BTreeSet<String>, BTreeSet<u32>, Vec<u8>, Vec<Region>) {
    let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
    let done = upload_layers_from(first, s.t.base, 4, s.layout.as_ref().unwrap(), view, arena, &mut names, &mut staging, &mut regions);
    (names, done, staging, regions)
}

/// The staged bytes of one layer, region by region: (mip, bytes).
fn layer_bytes(staging: &[u8], regions: &[Region], layer: u32) -> Vec<(u32, Vec<u8>)> {
    regions.iter().filter(|r| r.layer == layer).map(|r| (r.mip, staging[r.buffer_offset as usize..r.buffer_offset as usize + (r.width * r.height * 4) as usize].to_vec())).collect()
}

/// A view of a resident slot of a pool reads its texels: the resident layers are read from the arena exactly as an arena with no non-resident span reads them, the
/// non-resident ones are zero bytes, nothing is named, and only the non-resident layers are marked.
#[test]
fn a_resident_slot_of_a_pool_reads_its_texels_and_the_non_resident_slots_are_zero_and_marked() {
    let (s, base, slice) = pool();
    let bytes = texels(slice);
    let plain = OneRun { base, bytes: bytes.clone(), save_holes: Vec::new() };
    let pooled = NonRes { run: OneRun { base, bytes, save_holes: Vec::new() }, nonres: vec![(base + slice, base + 3 * slice)] };
    let (n0, d0, st0, rg0) = upload(&plain, &s, None, 0);
    let (names, done, staging, regions) = upload(&pooled, &s, None, 0);
    assert!(n0.is_empty() && names.is_empty(), "no name for a layer over a non-resident span: {names:?}");
    assert_eq!((done.len(), d0.len()), (4, 4), "every layer is read");
    for resident in [0, 3] {
        assert_eq!(layer_bytes(&staging, &regions, resident), layer_bytes(&st0, &rg0, resident), "layer {resident} reads its texels");
        assert!(layer_bytes(&staging, &regions, resident).iter().any(|(_, b)| b.iter().any(|x| *x != 0)));
    }
    for hole in [1, 2] {
        let got = layer_bytes(&staging, &regions, hole);
        assert_eq!(got.len(), s.layout.as_ref().unwrap().mips.len(), "layer {hole}: every level");
        assert!(got.iter().all(|(_, b)| b.iter().all(|x| *x == 0)), "layer {hole} is zero bytes, the device's value");
    }
    assert_eq!(device_value_layers(0, base, 4, s.layout.as_ref().unwrap(), None, &done, &pooled), vec![(1, 3)]);
    assert!(device_value_layers(0, base, 4, s.layout.as_ref().unwrap(), None, &d0, &plain).is_empty(), "an arena with no non-resident byte marks no layer");
}

/// No read of a pool is refused for residency: the first upload of an image over a non-resident span names nothing, whatever the span covers, and the
/// layers it holds as the device's value are the ones the arena names.
#[test]
fn no_read_of_a_pool_is_refused_for_residency() {
    let (s, base, slice) = pool();
    for nonres in [vec![(base + slice, base + 2 * slice)], vec![(base, base + 4 * slice)], vec![(base + 3 * slice + 16, base + 3 * slice + 64)], vec![(base + 5, base + 6), (base + 2 * slice, base + 4 * slice)]] {
        let arena = NonRes { run: OneRun { base, bytes: texels(slice), save_holes: Vec::new() }, nonres: nonres.clone() };
        let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
        let (done, range) = first_upload_range(&plan_of(&s), s.layout.as_ref().unwrap(), &arena, &mut names, &mut staging, &mut regions);
        assert!(names.is_empty(), "{nonres:?}: {names:?}");
        assert_eq!((done.len(), range), (4, None), "{nonres:?}: every layer is read from the arena");
        let marks = device_value_layers(0, base, 4, s.layout.as_ref().unwrap(), None, &done, &arena);
        let want: Vec<u32> = (0..4).filter(|l| nonres.iter().any(|&(lo, hi)| lo < base + (*l as u64 + 1) * slice && base + *l as u64 * slice < hi)).collect();
        assert_eq!(marks.iter().flat_map(|&(a, b)| a..b).collect::<Vec<_>>(), want, "{nonres:?}");
    }
}

/// A layer part of whose bytes are non-resident is marked and read with zero bytes under the span only; a span outside the view's levels, or a layer that was
/// not read, or a layer before `first` (a copy of the older image holds it), marks nothing.
#[test]
fn the_marks_follow_the_bytes_the_upload_read() {
    let (s, base, slice) = pool();
    let layout = s.layout.as_ref().unwrap();
    // Part of layer 2 (1 KiB where level 0 starts): marked, the rest of the layer reads its texels.
    let at = base + 2 * slice + layout.mips[0].offset;
    let part = NonRes { run: OneRun { base, bytes: texels(slice), save_holes: Vec::new() }, nonres: vec![(at, at + 1024)] };
    let plain = OneRun { base, bytes: texels(slice), save_holes: Vec::new() };
    let (_, done, st, rg) = upload(&part, &s, None, 0);
    let (_, _, st0, rg0) = upload(&plain, &s, None, 0);
    assert_eq!(device_value_layers(0, base, 4, layout, None, &done, &part), vec![(2, 3)]);
    assert_ne!(layer_bytes(&st, &rg, 2), layer_bytes(&st0, &rg0, 2), "the span's bytes are zero");
    assert_eq!(layer_bytes(&st, &rg, 1), layer_bytes(&st0, &rg0, 1), "the other layers are the texels");
    // A view whose levels do not reach the span: nothing marked there (the image was not read there).
    let k = layout.mips.iter().position(|m| m.offset > 0).expect("a level that does not start the slice");
    let off = layout.mips[k].offset;
    let v = ViewFill { lo: off, hi: (off + 256).min(slice), base_level: k as u32, last_level: k as u32 };
    let outside = NonRes { run: OneRun { base, bytes: texels(slice), save_holes: Vec::new() }, nonres: vec![(base + slice, base + slice + off)] };
    let (_, vdone, _, _) = upload(&outside, &s, Some(&v), 0);
    assert!(device_value_layers(0, base, 4, layout, Some(&v), &vdone, &outside).is_empty());
    let inside = NonRes { run: OneRun { base, bytes: texels(slice), save_holes: Vec::new() }, nonres: vec![(base + slice + v.lo, base + slice + v.lo + 8)] };
    assert_eq!(device_value_layers(0, base, 4, layout, Some(&v), &vdone, &inside), vec![(1, 2)]);
    // A layer that was not read carries its own name, not a mark.
    let whole = NonRes { run: OneRun { base, bytes: texels(slice), save_holes: Vec::new() }, nonres: vec![(base, base + 4 * slice)] };
    let some: BTreeSet<u32> = [0, 2].into_iter().collect();
    assert_eq!(device_value_layers(0, base, 4, layout, None, &some, &whole), vec![(0, 1), (2, 3)]);
    // The layers before `first` are the old image's (counted done): not examined.
    let (_, grown, _, regions) = upload(&whole, &s, None, 2);
    assert_eq!(grown.len(), 4);
    assert!(regions.iter().all(|r| r.layer >= 2));
    assert_eq!(device_value_layers(2, base, 4, layout, None, &grown, &whole), vec![(2, 4)]);
    // No layers, no span: nothing.
    assert!(device_value_layers(4, base, 4, layout, None, &grown, &whole).is_empty());
}

/// The census of a read through a view: a view of a resident slot adds nothing; a whole-pool view counts every non-resident layer it meets; BC1 with the S# bit
/// set is `:blend_zero_prt` (zero bytes decode to opaque black, not the zero texel), an exact format with the bit is not; TFE and a store have their suffixes.
#[test]
fn a_view_counts_the_non_resident_layers_it_meets_by_format_with_the_source_differences_named() {
    use vk::ComponentSwizzle as C;
    let runs = [(1u32, 3u32), (5, 6)];
    let id = vk::ComponentMapping { r: C::R, g: C::G, b: C::B, a: C::A };
    let one = vk::ComponentMapping { r: C::R, g: C::G, b: C::B, a: C::ONE };
    let bc1 = vk::Format::BC1_RGBA_UNORM_BLOCK;
    let rgba = vk::Format::R8G8B8A8_UNORM;
    let proven = ImageUses { prt_proven: true, ..S };
    let census = |f: vk::Format, layers: (u32, u32), m: &vk::ComponentMapping, write: bool, u: ImageUses| device_value_census(&runs, f, layers, m, write, u);
    // A view of a resident slot (layer 0, 3, 4, 6, 7) reads texels and counts nothing.
    for resident in [(0, 1), (3, 1), (3, 2), (6, 2)] {
        assert_eq!(census(bc1, resident, &id, false, proven), None, "{resident:?}");
    }
    // The whole pool (ten layers): every non-resident layer, by one read.
    assert_eq!(census(bc1, (0, 10), &id, false, S), Some((0, 3)));
    assert_eq!(census(bc1, (1, 1), &id, false, S), Some((0, 1)));
    assert_eq!(census(bc1, (2, 4), &id, false, S), Some((0, 2)), "layers 2 to 5: layers 2 and 5");
    assert_eq!(census(bc1, (4, 2), &id, false, S), Some((0, 1)), "layers 4 and 5: layer 5 only");
    assert_eq!(census(bc1, (0, 0), &id, false, S), None, "a count of 0 is one layer");
    assert_eq!(census(bc1, (1, 0), &id, false, S), Some((0, 1)));
    // The source difference: BLEND_ZERO_PRT set on every fetch (prt_proven) where zero bytes are not the zero texel.
    assert_eq!(census(bc1, (0, 10), &id, false, proven), Some((DV_BLEND_ZERO_PRT, 3)));
    assert_eq!(census(vk::Format::BC3_UNORM_BLOCK, (0, 10), &id, false, proven), Some((DV_BLEND_ZERO_PRT, 3)));
    assert_eq!(census(vk::Format::D32_SFLOAT, (0, 10), &id, false, proven), Some((DV_BLEND_ZERO_PRT, 3)));
    assert_eq!(census(rgba, (0, 10), &id, false, proven), Some((0, 3)), "the zero texel and zero bytes agree on RGBA8");
    assert_eq!(census(rgba, (0, 10), &one, false, proven), Some((DV_BLEND_ZERO_PRT, 3)), "a constant one in the view is not the zero texel");
    assert_eq!(census(bc1, (0, 10), &id, false, G), Some((0, 3)), "no S# bit, nothing to differ from");
    // TFE and LWE, and a store, are counted, never refused.
    assert_eq!(census(rgba, (0, 10), &id, false, ImageUses { prt_tfe: true, ..S }), Some((DV_TFE, 3)));
    assert_eq!(census(bc1, (0, 10), &id, true, ImageUses { prt_tfe: true, prt_proven: true, ..S }), Some((DV_BLEND_ZERO_PRT | DV_TFE | DV_WRITE, 3)));
    assert_eq!(census(rgba, (0, 10), &id, true, F), Some((DV_WRITE, 3)));
    // Must change nothing: an image with no non-resident layer has no count for any view, use or format.
    for f in [bc1, rgba, vk::Format::D32_SFLOAT] {
        for u in [S, G, F, proven, ImageUses { prt_tfe: true, ..S }] {
            assert_eq!(device_value_census(&[], f, (0, 10), &id, true, u), None);
            assert_eq!(device_value_census(&[], f, (0, 1), &one, false, u), None);
        }
    }
}

/// The census line: one entry by image format (block-compressed ones marked) and suffixes, reads and layers; BC1 and BC3 are counted apart; a second read adds.
#[test]
fn the_census_line_counts_reads_and_layers_by_format_and_suffix() {
    let mut l = WriteLedger::default();
    assert!(l.prt_device_value_lines().is_empty(), "a frame with no such read has no entry");
    l.note_device_value(vk::Format::BC1_RGBA_UNORM_BLOCK, 0, 232);
    l.note_device_value(vk::Format::BC1_RGBA_UNORM_BLOCK, 0, 232);
    l.note_device_value(vk::Format::BC1_RGBA_UNORM_BLOCK, DV_BLEND_ZERO_PRT, 232);
    l.note_device_value(vk::Format::BC3_SRGB_BLOCK, DV_TFE | DV_WRITE, 1);
    l.note_device_value(vk::Format::D32_SFLOAT, DV_BLEND_ZERO_PRT | DV_TFE, 16);
    let lines = l.prt_device_value_lines();
    let find = |k: &str| lines.iter().find(|(n, _, _)| n == k).map(|(_, r, y)| (*r, *y));
    assert_eq!(find("BC1_RGBA_UNORM_BLOCK (block-compressed)"), Some((2, 464)));
    assert_eq!(find("BC1_RGBA_UNORM_BLOCK (block-compressed):blend_zero_prt"), Some((1, 232)));
    assert_eq!(find("BC3_SRGB_BLOCK (block-compressed):tfe:write"), Some((1, 1)));
    assert_eq!(find("D32_SFLOAT:blend_zero_prt:tfe"), Some((1, 16)));
    assert_eq!(lines.len(), 4);
    assert_eq!(name::PRT_NONRESIDENT_DEVICE_VALUE, "prt_nonresident_device_value");
    assert_eq!([name::PRT_DEVICE_VALUE_BLEND_ZERO_PRT, name::PRT_DEVICE_VALUE_TFE, name::PRT_DEVICE_VALUE_WRITE], [":blend_zero_prt", ":tfe", ":write"]);
}

/// The runs of layers: adjacent layers merge, the count of a view of 0 layers is one layer, runs outside the view count nothing.
#[test]
fn layer_runs_merge_and_count() {
    assert_eq!(runs_of([]), Vec::<(u32, u32)>::new());
    assert_eq!(runs_of([3]), vec![(3, 4)]);
    assert_eq!(runs_of([0, 1, 2, 5, 6, 9]), vec![(0, 3), (5, 7), (9, 10)]);
    let runs = [(1, 3), (5, 7)];
    assert_eq!([(0, 10), (0, 1), (1, 1), (2, 2), (2, 4), (3, 2), (6, 1), (6, 5), (7, 3), (0, 0), (5, 0)].map(|(f, n)| device_layers_in(&runs, f, n)), [4, 0, 1, 1, 2, 0, 1, 1, 0, 0, 1]);
    assert_eq!(device_layers_in(&[], 0, 1000), 0);
    assert_eq!(device_layers_in(&runs, u32::MAX, u32::MAX), 0, "no overflow");
    for (l, want) in [(0, false), (1, true), (2, true), (3, false), (4, false), (5, true), (6, true), (7, false)] {
        assert_eq!(in_device_runs(&runs, l), want, "layer {l}");
    }
}

/// A layer the image holds as the device's value is no created hole: a read of it is proven, whatever the hole pattern of the rest of the image or an alias
/// write left; every other (level, layer) is as before.
#[test]
fn a_device_value_layer_is_no_created_hole_and_the_others_are_as_before() {
    let alias = AliasHoles::of([(0, 1), (2, 4)]);
    let runs = [(1u32, 3u32)];
    let whole = CreatedHoles::with_device(true, None, &runs);
    for (level, layer, want) in [(0, 0, true), (0, 1, false), (3, 2, false), (0, 3, true), (5, 9, true)] {
        assert_eq!(whole.at(level, layer), want, "whole ({level}, {layer})");
    }
    let cells = CreatedHoles::with_device(false, Some(&alias), &runs);
    for (level, layer, want) in [(0, 1, false), (2, 4, true), (0, 4, false), (2, 2, false)] {
        assert_eq!(cells.at(level, layer), want, "cells ({level}, {layer})");
    }
    // The ledger: an image made with other holes (`whole`) still proves a read of its device-value layers, and names a read of its other layers.
    let l = WriteLedger::default();
    assert_eq!(l.unproven(0x1000, 0, 5, (1, 2), CreatedHoles::with_device(true, None, &runs), false), None);
    assert!(l.unproven(0x1000, 0, 5, (0, 4), CreatedHoles::with_device(true, None, &runs), false).is_some());
    // Must change nothing: with no device layer the created holes are the old ones.
    let none = CreatedHoles::of(true, Some(&alias));
    assert!(none.at(0, 1) && none.at(7, 7));
    assert!(CreatedHoles::of(false, Some(&alias)).at(0, 1) && !CreatedHoles::of(false, Some(&alias)).at(0, 2));
    assert!(!CreatedHoles::default().at(0, 0) && !CreatedHoles::from(false).at(3, 3) && CreatedHoles::from(true).at(3, 3));
}

/// A later frame's class of a layer: a layer the image holds as the device's value is `DeviceValue` while the arena still names it non-resident, `Other` (the
/// surface is made again) once it is mapped; an unmarked layer is the save's own class whether or not it is non-resident.
#[test]
fn a_marked_layer_is_a_device_value_only_while_it_is_non_resident() {
    assert_eq!(classify_marked_layer(true, true, None, false), Layer::DeviceValue);
    assert_eq!(classify_marked_layer(true, true, Some("gpu_image_contents"), true), Layer::DeviceValue);
    assert_eq!(classify_marked_layer(true, false, None, true), Layer::Other);
    for (k, held) in [(None, true), (None, false), (Some("gpu_image_contents"), true), (Some("cpu_write_during_frame"), true)] {
        for nonres in [false, true] {
            assert_eq!(classify_marked_layer(false, nonres, k, held), classify_layer(k, held), "{k:?} {held} {nonres}");
        }
    }
}

/// TFE and LWE (MIMG dword 0 bits 16 and 17) on a texel fetch are `:tfe`; the instructions that fetch no texel and every fetch with both bits clear are not;
/// the flag merges with the other uses.
#[test]
fn tfe_and_lwe_on_a_texel_fetch_are_counted_and_nothing_else_is() {
    for name in [Some("image_sample"), Some("image_load"), Some("image_gather4"), Some("image_store"), None] {
        assert!(!envelope::texel_fetch_tfe(name, 0), "{name:?}");
        assert!(!envelope::texel_fetch_tfe(name, !(3 << 16)), "{name:?}: every other bit set");
        for w0 in [1 << 16, 1 << 17, 3 << 16, (1 << 16) | 0xffff] {
            assert!(envelope::texel_fetch_tfe(name, w0), "{name:?} {w0:#x}");
        }
    }
    for name in ["image_get_resinfo", "image_get_lod"] {
        assert!(!envelope::texel_fetch_tfe(Some(name), 3 << 16), "{name} fetches no texel");
    }
    assert!(!ImageUses::default().prt_tfe && !S.prt_tfe);
    assert!(S.merge(ImageUses { prt_tfe: true, ..G }).prt_tfe && ImageUses { prt_tfe: true, ..G }.merge(S).prt_tfe && !S.merge(G).prt_tfe);
}
