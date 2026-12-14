use super::*;
use crate::gpu::native_frame::images::sparse::dense::{self, Action, Dense, Route, ZeroPlan};
use crate::gpu::native_frame::images::sparse::{MapEvent, SparseOffer};
use crate::gpu::native_frame::issue::seam::fakes::OneRun;

/// Route C, the dense image of the sparse route's named fallbacks (piece prtb6dense). The pure parts are tested here: which names route to
/// it, which images enter, which layers a map change zeroes or reads again, the copies it records and the first upload's zero bytes.

const ALL: SparseOffer = SparseOffer {
    binding: true,
    image2d: true,
    image3d: true,
    samples2: false,
    samples4: false,
    samples8: false,
    samples16: false,
    strict: true,
    std2d_shape: true,
    std2d_ms_shape: false,
    std3d_shape: false,
    queue_family: Some(0),
};

fn spec3() -> TextureSpec {
    texture_spec(&view_tsharp(6, 1, 5, 3)).unwrap()
}

/// The record of the plan's image over `spans`.
fn record(s: &TextureSpec, spans: Vec<(u64, u64)>) -> Dense {
    Dense::new(&plan_of(s), s.layout.as_ref().unwrap(), name::PRT_SPARSE_UNSUPPORTED, spans)
}

fn layer_span(d: &Dense, layer: u32) -> (u64, u64) {
    let a = d.base + u64::from(layer) * d.slice;
    (a, a + d.slice)
}

#[test]
fn each_fallback_name_routes_here_and_no_other_name_does() {
    let fallbacks = [
        "prt_device_not_strict",
        "prt_sparse_unsupported",
        "prt_sparse_no_queue",
        "prt_sparse_format_unsupported",
        "prt_sparse_single_miptail",
        "prt_bind_granularity",
        "prt_bind_outside_subresource",
        "prt_bind_tail_range",
        "prt_bind_memory_range",
        "prt_bind_memory_type",
        "prt_bind_alias",
        "prt_page_pool_full",
        "prt_replay_map_order_unproven",
    ];
    assert_eq!(dense::FALLBACKS, fallbacks);
    for n in fallbacks {
        assert_eq!(dense::route_of(Some(n)), Route::Dense(n), "{n}");
        assert!(dense::route_of(Some(n)).is_dense());
    }
    // Must change nothing: no name, the notes, the value name, the old refusal and anything else keep today's path.
    for n in [None, Some(""), Some(name::PRT_REPLAY_MAP_CHANGE), Some(name::PRT_CHANGE_LOG_OVERFLOW), Some(name::PRT_NONRESIDENT_DEVICE_VALUE), Some("prt_nonresident_value_unproven"), Some("prt_sparse_unsupported "), Some("image_create_failed")] {
        assert_eq!(dense::route_of(n), Route::Normal, "{n:?}");
        assert!(!dense::route_of(n).is_dense());
    }
}

#[test]
fn the_devices_own_report_gives_the_fallback_name() {
    use name::*;
    let none = SparseOffer::default();
    assert_eq!(dense::offer_fallback(&none, false), Some(PRT_SPARSE_UNSUPPORTED), "a device that offers nothing");
    assert_eq!(dense::offer_fallback(&ALL, false), None, "everything offered: the sparse route, not this one");
    assert_eq!(dense::offer_fallback(&ALL, true), None);
    // Each field alone, made-up reports (no card, vendor or driver is read).
    assert_eq!(dense::offer_fallback(&SparseOffer { binding: false, ..ALL }, false), Some(PRT_SPARSE_UNSUPPORTED));
    assert_eq!(dense::offer_fallback(&SparseOffer { image2d: false, ..ALL }, false), Some(PRT_SPARSE_UNSUPPORTED));
    assert_eq!(dense::offer_fallback(&SparseOffer { image2d: false, ..ALL }, true), None, "a volume asks for image3d, not image2d");
    assert_eq!(dense::offer_fallback(&SparseOffer { image3d: false, ..ALL }, true), Some(PRT_SPARSE_UNSUPPORTED));
    assert_eq!(dense::offer_fallback(&SparseOffer { image3d: false, ..ALL }, false), None, "a 2D image does not ask for image3d");
    assert_eq!(dense::offer_fallback(&SparseOffer { queue_family: None, ..ALL }, false), Some(PRT_SPARSE_NO_QUEUE));
    assert_eq!(dense::offer_fallback(&SparseOffer { strict: false, ..ALL }, false), Some(PRT_DEVICE_NOT_STRICT));
    assert_eq!(dense::offer_fallback(&SparseOffer { std2d_shape: false, ..ALL }, false), None, "the block shape is read from the format's own entry, not a reason for this route");
    // Several missing: the first of unsupported, no queue, not strict.
    assert_eq!(dense::offer_fallback(&SparseOffer { strict: false, queue_family: None, ..ALL }, false), Some(PRT_SPARSE_NO_QUEUE));
    assert_eq!(dense::offer_fallback(&SparseOffer { strict: false, queue_family: None, binding: false, ..ALL }, false), Some(PRT_SPARSE_UNSUPPORTED));
    // Every name it gives is one that routes here.
    for b in [false, true] {
        for i2 in [false, true] {
            for i3 in [false, true] {
                for st in [false, true] {
                    for q in [None, Some(3)] {
                        let o = SparseOffer { binding: b, image2d: i2, image3d: i3, strict: st, std2d_shape: false, queue_family: q, ..SparseOffer::default() };
                        for vol in [false, true] {
                            if let Some(n) = dense::offer_fallback(&o, vol) {
                                assert_eq!(dense::route_of(Some(n)), Route::Dense(n), "{o:?}");
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Only an image over non-resident bytes enters; a non-PRT image never does, whatever the device offers.
#[test]
fn only_an_image_over_a_non_resident_byte_enters() {
    let s = spec3();
    let layout = s.layout.as_ref().unwrap();
    let (base, slice) = (s.t.base, layout.slice_size);
    let bytes = vec![0xEEu8; 3 * slice as usize];
    let plain = NonRes { run: OneRun { base, bytes: bytes.clone(), save_holes: Vec::new() }, nonres: Vec::new() };
    let prt = NonRes { run: OneRun { base, bytes: bytes.clone(), save_holes: Vec::new() }, nonres: vec![(base + slice, base + 2 * slice)] };
    for offer in [SparseOffer::default(), ALL, SparseOffer { strict: false, ..ALL }] {
        assert_eq!(dense::route_for(&plain, base, slice, 3, false, &offer), Route::Normal, "no non-resident byte: {offer:?}");
    }
    assert_eq!(dense::route_for(&prt, base, slice, 3, false, &SparseOffer::default()), Route::Dense(name::PRT_SPARSE_UNSUPPORTED));
    assert_eq!(dense::route_for(&prt, base, slice, 3, false, &SparseOffer { strict: false, ..ALL }), Route::Dense(name::PRT_DEVICE_NOT_STRICT));
    assert_eq!(dense::route_for(&prt, base, slice, 3, false, &SparseOffer { queue_family: None, ..ALL }), Route::Dense(name::PRT_SPARSE_NO_QUEUE));
    assert_eq!(dense::route_for(&prt, base, slice, 3, false, &ALL), Route::Normal, "the device offers sparse images: route B's, not this one");
    // A span outside the image's own bytes is not the image's.
    let elsewhere = NonRes { run: OneRun { base, bytes, save_holes: Vec::new() }, nonres: vec![(base + 3 * slice, base + 4 * slice)] };
    assert_eq!(dense::route_for(&elsewhere, base, slice, 3, false, &SparseOffer::default()), Route::Normal);
    // No bytes, no image.
    assert_eq!(dense::route_for(&prt, base, 0, 3, false, &SparseOffer::default()), Route::Normal);
    assert_eq!(dense::route_for(&prt, base, slice, 0, false, &SparseOffer::default()), Route::Normal);
}

/// The first upload of a dense image: the non-resident layer is read as zero bytes (the value a strict device gives, owner G391) and no refusal is
/// named; the layers are marked as holding the device's value; an image with no non-resident byte reads as it always did.
#[test]
fn the_first_upload_keeps_the_zero_under_a_non_resident_layer_and_names_nothing() {
    let s = spec3();
    let layout = s.layout.as_ref().unwrap();
    let (base, slice) = (s.t.base, layout.slice_size);
    let p = plan_of(&s);
    let bytes = vec![0xEEu8; 3 * slice as usize];
    let prt = NonRes { run: OneRun { base, bytes: bytes.clone(), save_holes: Vec::new() }, nonres: vec![(base + slice, base + 2 * slice)] };
    let take = |arena: &NonRes| {
        let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
        let (done, _) = first_upload_range(&p, layout, arena, &mut names, &mut staging, &mut regions);
        (names.into_iter().collect::<Vec<_>>(), done.into_iter().collect::<Vec<_>>(), staging, regions)
    };
    let (names, done, staging, regions) = take(&prt);
    assert!(names.is_empty(), "{names:?}");
    assert_eq!(done, [0, 1, 2]);
    for r in regions.iter().filter(|r| r.layer == 1) {
        let end = (r.buffer_offset as usize + (r.width * r.height * 4) as usize).min(staging.len());
        assert!(staging[r.buffer_offset as usize..end].iter().all(|b| *b == 0), "layer 1 mip {}: zero bytes", r.mip);
    }
    assert!(regions.iter().any(|r| r.layer == 0 && staging[r.buffer_offset as usize..].iter().take(4).any(|b| *b == 0xEE)));
    // The layer is the one marked as holding the device's value.
    let mut all = BTreeSet::new();
    all.extend(0..3);
    assert_eq!(device_value_layers(0, base, 3, layout, None, &all, &prt), vec![(1, 2)]);
    // Must change nothing: no non-resident byte reads the same bytes and marks nothing.
    let plain = NonRes { run: OneRun { base, bytes, save_holes: Vec::new() }, nonres: Vec::new() };
    let a = take(&plain);
    assert!(a.0.is_empty() && a.1 == [0, 1, 2]);
    assert!(device_value_layers(0, base, 3, layout, None, &all, &plain).is_empty());
}

#[test]
fn cut_takes_the_parts_inside_and_joins_touching_ones() {
    let spans = [(10, 20), (20, 30), (40, 50), (60, 70)];
    assert_eq!(dense::cut(&spans, 0, 100), vec![(10, 30), (40, 50), (60, 70)]);
    assert_eq!(dense::cut(&spans, 15, 45), vec![(15, 30), (40, 45)]);
    assert_eq!(dense::cut(&spans, 30, 40), Vec::<(u64, u64)>::new());
    assert_eq!(dense::cut(&spans, 25, 26), vec![(25, 26)]);
    assert_eq!(dense::cut(&spans, 50, 60), Vec::<(u64, u64)>::new());
    assert_eq!(dense::cut(&spans, 5, 5), Vec::<(u64, u64)>::new());
    assert_eq!(dense::cut(&spans, 9, 3), Vec::<(u64, u64)>::new());
    assert_eq!(dense::cut(&[], 0, u64::MAX), Vec::<(u64, u64)>::new());
}

/// An unmap that makes a layer wholly unmapped zeroes exactly that layer; a map reads it again; a cut that leaves some bytes mapped reads it again;
/// nothing changed, or a change outside the covered bytes, does nothing.
#[test]
fn an_unmap_zeroes_exactly_that_layer_and_a_map_reads_it_again() {
    let s = spec3();
    let mut d = record(&s, Vec::new());
    assert_eq!(d.layers, 3);
    let (l0, l1, l2) = (layer_span(&d, 0), layer_span(&d, 1), layer_span(&d, 2));
    assert!(dense::changes(&d, &[]).is_empty(), "nothing changed");
    // The covered bytes of a layer are the view's (`lo..hi` of the slice): the layer is wholly unmapped when those are.
    let (a, b) = d.interval(1);
    assert!(l1.0 <= a && b <= l1.1);
    assert_eq!(dense::changes(&d, &[(a, b)]), vec![(1, Action::Zero)]);
    assert_eq!(dense::changes(&d, &[l1]), vec![(1, Action::Zero)]);
    // Neighbours stay: layers 0 and 2 are untouched by layer 1's unmap, and the unmap of 0, 1 and 2 as touching spans zeroes all three.
    assert_eq!(dense::changes(&d, &[l0, l1, l2]).iter().map(|c| c.0).collect::<Vec<_>>(), [0, 1, 2]);
    assert!(dense::changes(&d, &[l0, l1, l2]).iter().all(|c| c.1 == Action::Zero));
    assert_eq!(dense::changes(&d, &[(l0.0, l2.1)]).len(), 3, "one span over all three");
    // Part of a layer unmapped: read again, the arena gives zero bytes there and the rest as it is.
    assert_eq!(dense::changes(&d, &[(a, a + 1)]), vec![(1, Action::Refill)]);
    assert_eq!(dense::changes(&d, &[(a + 16, b - 16)]), vec![(1, Action::Refill)]);
    assert!(dense::changes(&d, &[(l1.0, a)]).is_empty(), "bytes below the covered interval are not the layer's");
    // The map of it again.
    d.spans = vec![(a, b)];
    assert_eq!(dense::changes(&d, &[]), vec![(1, Action::Refill)], "mapped again: the upload path reads it");
    assert!(dense::changes(&d, &[(a, b)]).is_empty(), "same state");
    // The unmapped part moved inside the layer.
    d.spans = vec![(a, a + 64)];
    assert_eq!(dense::changes(&d, &[(a + 64, a + 128)]), vec![(1, Action::Refill)]);
    // A layer that was wholly unmapped and got a byte mapped.
    d.spans = vec![(a, b)];
    assert_eq!(dense::changes(&d, &[(a + 1, b)]), vec![(1, Action::Refill)]);
    assert_eq!(dense::changes(&d, &[(a, b - 1)]), vec![(1, Action::Refill)]);
    // A span of another layer next to it changes the other layer only.
    assert_eq!(dense::changes(&d, &[(a, b), l2]), vec![(2, Action::Zero)]);
}

/// A view interval narrower than the slice (`ViewFill`): a change outside it does not change the layer.
#[test]
fn a_change_outside_the_covered_bytes_changes_nothing() {
    let s = spec3();
    let layout = s.layout.as_ref().unwrap();
    let mut p = plan_of(&s);
    let mid = layout.slice_size / 2;
    p.view = Some(ViewFill { lo: mid, hi: layout.slice_size, base_level: 1, last_level: 5 });
    let d = Dense::new(&p, layout, name::PRT_SPARSE_UNSUPPORTED, Vec::new());
    assert_eq!((d.lo, d.hi, d.mips.clone()), (mid, layout.slice_size, 1..6));
    let l1 = layer_span(&d, 1);
    assert!(dense::changes(&d, &[(l1.0, l1.0 + mid)]).is_empty(), "the lower half is not read by the view");
    assert_eq!(dense::changes(&d, &[(l1.0 + mid, l1.1)]), vec![(1, Action::Zero)]);
    assert_eq!(dense::changes(&d, &[(l1.0, l1.1)]), vec![(1, Action::Zero)]);
    assert_eq!(dense::changes(&d, &[(l1.0 + mid - 8, l1.0 + mid + 8)]), vec![(1, Action::Refill)]);
}

pub(super) fn wifimg_fence_dense_depth_intersection_and_msaa_storage_require_real_proofs(witnesses: &mut crate::gpu::native_frame::issue::allwhy::what_if::wifimg::fence::Witnesses) {
    use crate::gpu::native_frame::issue::allwhy::what_if::wifimg::fence as wf;
    use super::refill::{entry, layout_of};
    let base = 0x60_0000;
    let layout = layout_of(24, 56, 256, 256, 1, 2);
    let end = base + layout.slice_size * 2;
    let e = entry(base, layout, vk::Format::D32_SFLOAT, Made::Depth, 1, 2);
    let touches = |start, end| sparse::depth_remap::depth_meets(&e, &[MapEvent { map_gen: 7, start, end }]);
    assert!(!touches(base - 16, base));
    assert!(touches(base - 16, base + 1));
    assert!(touches(end - 1, end));
    assert!(!touches(end, end + 16));
    let mut visits = crate::gpu::native_frame::issue::allwhy::what_if::wifimg::Visits::default();
    for (start, end) in [(base - 16, base), (end - 1, end), (end, end + 1)] {
        dense::observe_dense_depth(&mut visits, base, &e, &[MapEvent { map_gen: 7, start, end }]);
    }
    witnesses.record(wf::DENSE_DEPTH, &visits);
    for samples in [1, 2, 4, 8, 16] {
        for offered in [false, true] {
            assert_eq!(msaaimg::store_refusal_of(samples, vk::Format::D32_SFLOAT, offered),
                (samples > 1).then_some(name::IMAGE_MSAA_DEPTH));
            let color = msaaimg::store_refusal_of(samples, vk::Format::R8G8B8A8_UNORM, offered);
            assert_eq!(color, (samples > 1 && !offered).then_some(name::IMAGE_MSAA_STORAGE));
            if samples > 1 {
                dense::observe_dense_msaa(&mut visits, base, samples, vk::Format::R8G8B8A8_UNORM, offered);
                dense::observe_dense_msaa(&mut visits, base, samples, vk::Format::D32_SFLOAT, offered);
            }
        }
    }
    witnesses.record(wf::DENSE_MSAA, &visits);
}

#[test]
fn a_change_meets_an_image_only_inside_its_span() {
    let s = spec3();
    let d = record(&s, Vec::new());
    let end = d.base + 3 * d.slice;
    let ev = |start, end| MapEvent { map_gen: 1, start, end };
    assert!(d.meets(&[ev(d.base, d.base + 1)]));
    assert!(d.meets(&[ev(end - 1, end + 100)]));
    assert!(d.meets(&[ev(0, u64::MAX)]));
    assert!(!d.meets(&[ev(0, d.base)]), "ends where the image starts");
    assert!(!d.meets(&[ev(end, end + 8)]), "starts where the image ends");
    assert!(!d.meets(&[]));
    assert!(d.meets(&[ev(0, 1), ev(d.base + 5, d.base + 6)]));
}

/// The zero copies: one region per level of each zeroed layer over the levels the upload covered, all reading the zero buffer from offset 0;
/// the buffer is the largest region.
#[test]
fn a_zero_copy_covers_every_level_of_exactly_the_layers_asked() {
    let s = spec3();
    let layout = s.layout.as_ref().unwrap();
    let mips = 0..layout.mips.len();
    let z = dense::zero_plan(layout, &mips, &[1]);
    assert_eq!(z.regions.len(), layout.mips.len());
    assert!(z.regions.iter().all(|r| r.layer == 1 && r.buffer_offset == 0 && r.depth == 1));
    assert_eq!(z.regions.iter().map(|r| r.mip).collect::<Vec<_>>(), (0..layout.mips.len() as u32).collect::<Vec<_>>());
    for r in &z.regions {
        let m = &layout.mips[r.mip as usize];
        assert_eq!((r.width, r.height), (m.texel_w, m.texel_h));
    }
    let m0 = &layout.mips[0];
    assert_eq!(z.bytes, u64::from(m0.width) * u64::from(m0.height) * (1 << layout.elem_log2), "the largest level");
    // Layers 0 and 2: both, in order, same buffer size; none: nothing.
    let z2 = dense::zero_plan(layout, &mips, &[0, 2]);
    assert_eq!(z2.regions.iter().map(|r| r.layer).collect::<BTreeSet<_>>(), BTreeSet::from([0, 2]));
    assert_eq!((z2.regions.len(), z2.bytes), (2 * layout.mips.len(), z.bytes));
    assert_eq!(dense::zero_plan(layout, &mips, &[]), ZeroPlan::default());
    // Only the levels the view covered.
    let z3 = dense::zero_plan(layout, &(1..4), &[1]);
    assert_eq!(z3.regions.iter().map(|r| r.mip).collect::<Vec<_>>(), [1, 2, 3]);
    let m1 = &layout.mips[1];
    assert_eq!(z3.bytes, u64::from(m1.width) * u64::from(m1.height) * (1 << layout.elem_log2));
    // A range past the chain is cut to it.
    assert_eq!(dense::zero_plan(layout, &(0..99), &[0]).regions.len(), layout.mips.len());
}

/// Block-compressed formats (no clear exists for them) and a depth-sized element: the zero buffer is the blocks' bytes, the extent is in texels.
#[test]
fn a_zero_copy_of_a_compressed_format_is_blocks_of_zero_bytes_with_the_texel_extent() {
    let desc = SurfaceDesc { sw_mode: 9, format: 170, width: 130, height: 77, levels: 5, slices: 2, linear_pitch: None };
    let layout = NativeLayout::for_game(&desc).unwrap();
    assert_eq!(layout.elem_log2, 3, "BC1: 8-byte blocks");
    let z = dense::zero_plan(&layout, &(0..layout.mips.len()), &[1]);
    let r0 = z.regions.iter().find(|r| r.mip == 0).unwrap();
    assert_eq!((r0.width, r0.height), (130, 77), "the extent is in texels");
    assert_eq!(z.bytes, 33 * 20 * 8, "ceil(130/4) x ceil(77/4) blocks of 8 bytes");
    let r2 = z.regions.iter().find(|r| r.mip == 2).unwrap();
    assert_eq!((r2.width, r2.height), (32, 19));
}

#[test]
fn a_volume_is_one_region_of_all_its_slices() {
    let desc = SurfaceDesc { sw_mode: 9, format: 56, width: 16, height: 16, levels: 1, slices: 6, linear_pitch: None };
    let layout = NativeLayout::for_game_3d(&desc).unwrap();
    let depth = layout.thick.as_ref().unwrap().depth;
    let z = dense::zero_plan(&layout, &(0..1), &[0]);
    assert_eq!(z.regions, vec![Region { mip: 0, layer: 0, buffer_offset: 0, width: 16, height: 16, depth }]);
    assert_eq!(z.bytes, 16 * 16 * u64::from(depth) * 4);
}

#[test]
fn dense_volume_full_unmap_zeroes_each_odd_mip() {
    let mut words = volume_of(0x1000_0000, (71, 45, 21), 56);
    words[3] |= 3 << 16;
    words[5] = 3 << 4;
    let spec = texture_spec(&words).unwrap();
    let layout = spec.layout.as_ref().unwrap();
    let d = record(&spec, Vec::new());
    let (start, end) = d.interval(0);
    assert_eq!(d.mips, 0..4);
    assert_eq!(dense::changes(&d, &[(start, end)]), [(0, Action::Zero)]);
    assert_eq!(dense::changes(&d, &[(start, end - 1)]), [(0, Action::Refill)]);

    let z = dense::zero_plan(layout, &d.mips, &[0]);
    let expected = [
        Region { mip: 0, layer: 0, buffer_offset: 0, width: 71, height: 45, depth: 21 },
        Region { mip: 1, layer: 0, buffer_offset: 0, width: 35, height: 22, depth: 10 },
        Region { mip: 2, layer: 0, buffer_offset: 0, width: 17, height: 11, depth: 5 },
        Region { mip: 3, layer: 0, buffer_offset: 0, width: 8, height: 5, depth: 2 },
    ];
    assert_eq!(z.regions, expected);
    assert_eq!(z.bytes, 71 * 45 * 21 * 4);
    assert!(z.bytes < layout.slice_size, "packing must exclude guest padding");

    let subset = dense::zero_plan(layout, &(1..99), &[0]);
    assert_eq!(subset.regions, expected[1..]);
    assert_eq!(subset.bytes, 35 * 22 * 10 * 4);
    assert_eq!(dense::zero_plan(layout, &(0..0), &[0]), ZeroPlan::default());
}

/// A map reads the layer again through the upload path: only that layer, every covered level, the bytes the memory holds (zero under what is
/// still unmapped); a layer the arena cannot give is left out and named.
#[test]
fn a_map_refills_exactly_that_layer_from_the_arena() {
    let s = spec3();
    let layout = s.layout.as_ref().unwrap();
    let (base, slice) = (s.t.base, layout.slice_size);
    let mut d = record(&s, vec![(base + slice, base + 2 * slice)]);
    // Layer 1 was unmapped; the game mapped it and wrote texels: the arena now holds them.
    let arena = NonRes { run: OneRun { base, bytes: vec![0xEEu8; 3 * slice as usize], save_holes: Vec::new() }, nonres: Vec::new() };
    assert_eq!(dense::changes(&d, &[]), vec![(1, Action::Refill)]);
    let (mut staging, mut regions) = (Vec::new(), Vec::new());
    let (read, names) = dense::refill(&arena, layout, &d, &[1], &mut staging, &mut regions);
    assert_eq!((read, names.is_empty()), (vec![1], true));
    assert!(regions.iter().all(|r| r.layer == 1), "only that layer: {regions:?}");
    let covered: Vec<u32> = d.mips.clone().map(|m| m as u32).collect();
    assert_eq!(regions.iter().map(|r| r.mip).collect::<Vec<_>>(), covered);
    assert!(regions.iter().any(|r| staging[r.buffer_offset as usize..].iter().take(4).all(|b| *b == 0xEE)), "the memory's bytes, not zeros");
    // Still partly unmapped: zero bytes under the unmapped part only.
    let (ca, cb) = d.interval(1);
    let half = (ca, ca + (cb - ca) / 2);
    let part = NonRes { run: OneRun { base, bytes: vec![0xEEu8; 3 * slice as usize], save_holes: Vec::new() }, nonres: vec![half] };
    let (mut st2, mut rg2) = (Vec::new(), Vec::new());
    let (read, _) = dense::refill(&part, layout, &d, &[1], &mut st2, &mut rg2);
    assert_eq!(read, vec![1]);
    let memory_bytes = |v: &Vec<u8>| v.iter().filter(|b| **b == 0xEE).count();
    assert!(memory_bytes(&st2) > 0 && memory_bytes(&st2) < memory_bytes(&staging), "zero under the unmapped half, the memory's bytes elsewhere");
    d.spans = vec![half];
    // A layer the arena cannot give (a saved hole over it): not read, named, nothing staged for it.
    let holed = NonRes { run: OneRun { base, bytes: vec![0xEEu8; 3 * slice as usize], save_holes: vec![(GuestRange { base: base + slice, len: slice }, "gpu_image_contents".to_string())] }, nonres: Vec::new() };
    let (mut st3, mut rg3) = (Vec::new(), Vec::new());
    let (read, names) = dense::refill(&holed, layout, &d, &[0, 1, 2], &mut st3, &mut rg3);
    assert_eq!(read, vec![0, 2]);
    assert!(!names.is_empty(), "the unread layer is named");
    assert!(rg3.iter().all(|r| r.layer != 1));
    // No layers asked: nothing staged.
    let (mut st4, mut rg4) = (Vec::new(), Vec::new());
    assert_eq!(dense::refill(&arena, layout, &d, &[], &mut st4, &mut rg4), (Vec::new(), BTreeSet::new()));
    assert!(st4.is_empty() && rg4.is_empty());
}

/// The record of an image made at a base keeps the geometry the changes are cut by.
#[test]
fn the_record_takes_the_plans_geometry() {
    let s = spec3();
    let layout = s.layout.as_ref().unwrap();
    let p = plan_of(&s);
    let d = Dense::new(&p, layout, name::PRT_BIND_GRANULARITY, vec![(1, 2)]);
    assert_eq!((d.fallback, d.base, d.slice, d.layers, d.spans.clone()), (name::PRT_BIND_GRANULARITY, p.base, layout.slice_size, 3, vec![(1, 2)]));
    assert_eq!(d.range(), GuestRange { base: p.base, len: 3 * layout.slice_size });
    match &p.view {
        Some(v) => assert_eq!((d.lo, d.hi, d.mips.clone()), (v.lo, v.hi, v.base_level as usize..v.last_level as usize + 1)),
        None => assert_eq!((d.lo, d.hi, d.mips.clone()), (0, layout.slice_size, 0..layout.mips.len())),
    }
}

/// The plane a zero copy writes: the depth plane of a depth image (zero bytes are 0.0 in a 32-bit float), stencil only for a stencil-only image,
/// colour otherwise.
#[test]
fn a_zero_copy_writes_the_depth_plane_of_a_depth_image_and_colour_otherwise() {
    use vk::ImageAspectFlags as A;
    for (f, a, want) in [
        (vk::Format::D32_SFLOAT, A::DEPTH, A::DEPTH),
        (vk::Format::D16_UNORM, A::DEPTH, A::DEPTH),
        (vk::Format::D32_SFLOAT_S8_UINT, A::DEPTH | A::STENCIL, A::DEPTH),
        (vk::Format::S8_UINT, A::STENCIL, A::STENCIL),
        (vk::Format::BC1_RGBA_SRGB_BLOCK, A::COLOR, A::COLOR),
        (vk::Format::R8G8B8A8_UNORM, A::COLOR, A::COLOR),
    ] {
        assert_eq!(dense::copy_aspect(f, a), want, "{f:?}");
    }
}
