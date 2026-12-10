//! Multisampled images on the partially-resident route (piece prtb8msaa): the route an image of 2, 4, 8 or 16 samples takes on a made-up device report, the
//! units of a multisampled layout, the masked first contents and the dense route's zero and refill writes, which for a multisampled image are the engine's
//! kernels (`msaaimg`), never a buffer-image copy (Vulkan, `vkCmdCopyBufferToImage`: "dstImage must have a sample count equal to VK_SAMPLE_COUNT_1_BIT").
//! The device part is `devsparse` (`#[ignore]`, the machine's own GPU).

use super::join::BASE;
use super::*;
use crate::gpu::native_frame::images::msaaimg;
use crate::gpu::native_frame::images::sparse::dense::{self, Action, Dense, Route};
use crate::gpu::native_frame::images::sparse::make::{self, Ask, Probe, Verdict, fakes::FakeProbe};
use crate::gpu::native_frame::images::sparse::offer::ImageKind;
use crate::gpu::native_frame::images::sparse::units::{self, LevelMask};
use crate::gpu::native_frame::images::sparse::{FormatSparse, Part, Residency, SparseOffer, Unit};
use crate::gpu::native_frame::issue::seam::fakes::OneRun;
use vk::SampleCountFlags as S;

const COUNTS: [(S, u32); 4] = [(S::TYPE_2, 2), (S::TYPE_4, 4), (S::TYPE_8, 8), (S::TYPE_16, 16)];

/// A made-up device: the features it offers, nothing else (no card, vendor or driver).
fn device(image2d: bool, samples: [bool; 4]) -> SparseOffer {
    SparseOffer { binding: true, image2d, image3d: false, samples2: samples[0], samples4: samples[1], samples8: samples[2], samples16: samples[3], strict: true, std2d_shape: true, std2d_ms_shape: true, queue_family: Some(0), ..SparseOffer::default() }
}

fn ask(samples: S, volume: bool) -> Ask {
    Ask { format: vk::Format::R8G8B8A8_UNORM, usage: vk::ImageUsageFlags::SAMPLED, flags: make::sparse_flags(vk::ImageCreateFlags::empty()), volume, samples, width: 256, height: 128, depth: 1, layers: 3, levels: 1 }
}

fn route(offer: &SparseOffer, samples: S) -> (Verdict, Route) {
    let v = make::verdict(true, true, false, offer, &ask(samples, false), &mut FakeProbe::yes());
    let r = match v {
        Verdict::Dense(n) => dense::route_of(Some(n)),
        Verdict::Sparse | Verdict::Plain => Route::Normal,
    };
    (v, r)
}

/// The sparse feature an image asks for is the one of its own sample count (`sparseResidencyImage2D` for one sample, `sparseResidency2Samples` ...
/// `16Samples`); a count with no feature, or a 3D image of several samples, has none.
#[test]
fn an_asks_kind_follows_its_sample_count() {
    assert_eq!(make::ask_kind(&ask(S::TYPE_1, false)), Ok(ImageKind::Image2D));
    for (flag, n) in COUNTS {
        assert_eq!(make::ask_kind(&ask(flag, false)), Ok(ImageKind::Msaa(n)), "{n} samples");
        assert_eq!(make::ask_kind(&ask(flag, true)), Err("prt_sparse_unsupported"), "a volume of {n} samples has no feature");
    }
    for flag in [S::TYPE_32, S::TYPE_64] {
        assert_eq!(make::ask_kind(&ask(flag, false)), Err("prt_sparse_unsupported"), "{flag:?}");
    }
    assert_eq!(make::ask_kind(&ask(S::TYPE_1, true)), Ok(ImageKind::Image3D));
}

/// Made-up device reports with and without each `sparseResidencyNSamples`: an image of N samples is sparse (route B) exactly when the report offers N, else the
/// named dense route (route C, the kernels' copies); the other counts and `sparseResidencyImage2D` do not decide it. Every one of the sixteen combinations.
#[test]
fn the_route_of_a_multisampled_image_follows_the_report_of_its_own_count() {
    for bits in 0..16u32 {
        let have = [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0, bits & 8 != 0];
        for image2d in [false, true] {
            let offer = device(image2d, have);
            for (i, (flag, n)) in COUNTS.into_iter().enumerate() {
                let want = if have[i] { (Verdict::Sparse, Route::Normal) } else { (Verdict::Dense("prt_sparse_unsupported"), Route::Dense("prt_sparse_unsupported")) };
                assert_eq!(route(&offer, flag), want, "{n} samples, report {have:?}, image2d {image2d}");
            }
            // Must change nothing: a single-sample image asks `sparseResidencyImage2D` only, whatever the sample features are.
            let one = if image2d { (Verdict::Sparse, Route::Normal) } else { (Verdict::Dense("prt_sparse_unsupported"), Route::Dense("prt_sparse_unsupported")) };
            assert_eq!(route(&offer, S::TYPE_1), one, "one sample, report {have:?}, image2d {image2d}");
        }
    }
    // The other fallbacks name themselves for a multisampled image as for any other (no queue, not strict), and an image with no non-resident byte is plain.
    for (flag, _) in COUNTS {
        assert_eq!(route(&SparseOffer { queue_family: None, ..device(true, [true; 4]) }, flag).0, Verdict::Dense("prt_sparse_no_queue"));
        assert_eq!(route(&SparseOffer { strict: false, ..device(true, [true; 4]) }, flag).0, Verdict::Dense("prt_device_not_strict"));
        assert_eq!(make::verdict(false, true, false, &device(false, [false; 4]), &ask(flag, false), &mut FakeProbe::yes()), Verdict::Plain);
    }
    // The route is a function of the report alone.
    for bits in 0..16u32 {
        let have = [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0, bits & 8 != 0];
        assert_eq!(route(&device(true, have), S::TYPE_4), route(&device(true, have).clone(), S::TYPE_4));
    }
}

/// The device is asked at the image's own sample count, and a count its format query does not list makes the image dense by name.
#[test]
fn the_probe_is_asked_at_the_images_sample_count() {
    let offer = device(true, [true; 4]);
    for (flag, n) in COUNTS {
        let mut probe = FakeProbe::yes();
        assert_eq!(make::verdict(true, true, false, &offer, &ask(flag, false), &mut probe), Verdict::Sparse, "{n}");
        assert_eq!(probe.asked.len(), 1);
        assert_eq!(probe.asked[0].samples, flag);
        // A feature the device lacks never reaches the probe.
        let mut probe = FakeProbe::yes();
        assert_eq!(make::verdict(true, true, false, &device(true, [false; 4]), &ask(flag, false), &mut probe), Verdict::Dense("prt_sparse_unsupported"));
        assert!(probe.asked.is_empty(), "{n}: the offer answered first");
        // The creation limits' sample counts (`VkImageFormatProperties::sampleCounts`) must list the count.
        assert_eq!(make::samples_listed(flag | S::TYPE_1, &ask(flag, false)), Ok(()));
        for other in COUNTS.into_iter().filter(|o| o.0 != flag) {
            assert_eq!(make::samples_listed(other.0 | S::TYPE_1, &ask(flag, false)), Err("prt_sparse_format_unsupported"), "{n} asked, only {} listed", other.1);
        }
        assert_eq!(make::samples_listed(S::TYPE_1, &ask(flag, false)), Err("prt_sparse_format_unsupported"));
        assert_eq!(make::samples_listed(S::TYPE_1, &ask(S::TYPE_1, false)), Ok(()), "one sample: as before");
    }
    // A probe that answers by the listed counts, as the real one does (`CtxProbe::support`).
    struct Counts(S);
    impl Probe for Counts {
        fn support(&mut self, ask: &Ask) -> Result<(), &'static str> {
            make::samples_listed(self.0, ask)
        }
    }
    assert_eq!(make::verdict(true, true, false, &offer, &ask(S::TYPE_4, false), &mut Counts(S::TYPE_1 | S::TYPE_4)), Verdict::Sparse);
    assert_eq!(make::verdict(true, true, false, &offer, &ask(S::TYPE_8, false), &mut Counts(S::TYPE_1 | S::TYPE_4)), Verdict::Dense("prt_sparse_format_unsupported"));
}

/// The route of an image by the arena's own rule (`route_for_kind`): a PRT image of N samples is dense where the report lacks N and takes route B where it has it;
/// an image with no non-resident byte, in no aperture, is `Normal` on every report.
#[test]
fn the_route_rule_asks_the_feature_of_the_images_count() {
    let layout = ms_layout(4, 3);
    let (slice, bytes) = (layout.slice_size, vec![0u8; 3 * layout.slice_size as usize]);
    let prt = NonRes { run: OneRun { base: BASE, bytes: bytes.clone(), save_holes: Vec::new() }, nonres: vec![(BASE + slice, BASE + 2 * slice)] };
    let plain = NonRes { run: OneRun { base: BASE, bytes, save_holes: Vec::new() }, nonres: Vec::new() };
    for bits in 0..16u32 {
        let have = [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0, bits & 8 != 0];
        let offer = device(true, have);
        for (i, (_, n)) in COUNTS.into_iter().enumerate() {
            let want = if have[i] { Route::Normal } else { Route::Dense("prt_sparse_unsupported") };
            assert_eq!(dense::route_for_kind(&prt, BASE, slice, 3, ImageKind::Msaa(n), &offer), want, "{n} samples, report {have:?}");
            assert_eq!(dense::route_for_kind(&plain, BASE, slice, 3, ImageKind::Msaa(n), &offer), Route::Normal, "a plain image stays plain");
        }
        // Must change nothing: the single-sample entry points answer as they did.
        assert_eq!(dense::route_for(&prt, BASE, slice, 3, false, &offer), Route::Normal);
        assert_eq!(dense::route_for_kind(&prt, BASE, slice, 3, ImageKind::Image2D, &offer), dense::route_for(&prt, BASE, slice, 3, false, &offer));
    }
    assert_eq!(dense::route_for_kind(&prt, BASE, slice, 3, ImageKind::Msaa(4), &SparseOffer::default()), Route::Dense("prt_sparse_unsupported"));
}

// ---------------------------------------------------------------------------------------------
// The units of a multisampled layout
// ---------------------------------------------------------------------------------------------

pub(super) fn ms_layout(frags: u32, layers: u32) -> NativeLayout {
    NativeLayout::for_game_msaa(&SurfaceDesc { sw_mode: 27, format: 56, width: 256, height: 128, levels: 1, slices: layers, linear_pitch: None }, frags).unwrap()
}

/// The device's block of a multisampled image where it is the tile's pixel rectangle: a block mode image.
fn block_fs(l: &NativeLayout) -> FormatSparse {
    FormatSparse { granularity: [l.block_w, l.block_h, 1], flags: vk::SparseImageFormatFlags::empty(), first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0 }
}

fn unit(layer: u32, bx: u32, by: u32) -> Part {
    Part::Unit(Unit { layer, level: 0, block: Some((bx, by)), slab: 0 })
}

/// A multisampled layout forms units like a 2D one: its one level is the whole slice, its 64 KiB tiles are the guest bytes of a block, row-major from the
/// slice's first byte (`MsaaLayout::offset`), for every sample count the layout models.
#[test]
fn a_multisampled_layout_forms_a_unit_per_tile_where_the_device_block_is_the_tile() {
    for frags in [2u32, 4, 8] {
        let layout = ms_layout(frags, 3);
        let fs = block_fs(&layout);
        let ss = layout.slice_size;
        assert!(layout.msaa.is_some() && units::forms_units(&layout) && units::block_mode(&layout, &fs), "{frags} samples");
        assert_eq!(units::level_range(&layout, 0), Some((0, ss)));
        assert_eq!(units::level_range(&layout, 1), None, "one level");
        let (tx, ty) = (layout.mips[0].pitch / layout.block_w, layout.mips[0].padded_height / layout.block_h);
        assert_eq!(ss, u64::from(tx) * u64::from(ty) << 16, "the slice is whole 64 KiB tiles");
        // Layer 1 wholly unmapped, and the tile (1, 0) of layer 2.
        let tile = |layer: u32, bx: u32, by: u32| BASE + u64::from(layer) * ss + ((u64::from(by) * u64::from(tx) + u64::from(bx)) << 16);
        let spans = vec![(BASE + ss, BASE + 2 * ss), (tile(2, 1, 0), tile(2, 1, 0) + 0x1_0000)];
        let got = units::units_of(&layout, BASE, 3, 1, &spans, &fs).unwrap();
        assert_eq!(got.len(), 3 * (tx * ty) as usize, "{frags} samples: a unit a tile");
        for (part, r) in &got {
            let Part::Unit(u) = part else { panic!("no tail: {part:?}") };
            let (bx, by) = u.block.unwrap();
            let want = if u.layer == 1 || (u.layer == 2 && (bx, by) == (1, 0)) { Residency::NonResident } else { Residency::Resident };
            assert_eq!(*r, want, "{frags} samples: layer {} tile ({bx}, {by})", u.layer);
            // The unit's guest bytes are its own 64 KiB tile.
            let lo = tile(u.layer, bx, by);
            assert_eq!(units::guest_extent(&layout, BASE, 1, &fs, true, *part), Some((lo, lo + 0x1_0000)));
        }
        // Layers that hold memory are the mask's: layer 0 and 2 (one tile non-resident leaves the layer partly resident), not layer 1.
        let mask = LevelMask::of(&got, 3, 1, &fs);
        assert_eq!((mask.layer_any(0, 0, 0), mask.layer_any(1, 0, 0), mask.layer_any(2, 0, 0)), (true, false, true));
        // A span that cuts a tile is no unit boundary: the named dense route.
        let cut = vec![(tile(0, 0, 0) + 0x8000, tile(0, 0, 0) + 0x1_8000)];
        assert_eq!(units::units_of(&layout, BASE, 3, 1, &cut, &fs), Err("prt_bind_granularity"), "{frags} samples");
    }
}

/// A device block that is not the tile's rectangle keeps the level, the whole layer, as the unit: wholly mapped or wholly unmapped, else the named dense route.
#[test]
fn another_device_block_keeps_the_whole_layer_as_the_unit() {
    let layout = ms_layout(4, 3);
    let ss = layout.slice_size;
    let fs = FormatSparse { granularity: [layout.block_w * 2, layout.block_h, 1], ..block_fs(&layout) };
    assert!(!units::block_mode(&layout, &fs));
    let got = units::units_of(&layout, BASE, 3, 1, &[(BASE + ss, BASE + 2 * ss)], &fs).unwrap();
    assert_eq!(got.iter().map(|u| (u.0, u.1)).collect::<Vec<_>>(), (0..3).map(|l| (Part::Unit(Unit { layer: l, level: 0, block: None, slab: 0 }), if l == 1 { Residency::NonResident } else { Residency::Resident })).collect::<Vec<_>>());
    assert_eq!(units::units_of(&layout, BASE, 3, 1, &[(BASE + ss, BASE + ss + 0x1_0000)], &fs), Err("prt_bind_granularity"));
    // The device's non-standard block keeps the level the same way.
    let ns = FormatSparse { flags: vk::SparseImageFormatFlags::NONSTANDARD_BLOCK_SIZE, ..block_fs(&layout) };
    assert!(!units::block_mode(&layout, &ns));
}

/// Must change nothing: a single-sample layout's level range, tiles and units are what they were.
#[test]
fn a_single_sample_layout_is_unchanged() {
    let l = NativeLayout::for_game(&SurfaceDesc { sw_mode: 27, format: 56, width: 256, height: 128, levels: 1, slices: 2, linear_pitch: None }).unwrap();
    assert!(l.msaa.is_none());
    assert_eq!(units::level_range(&l, 0), l.level_bytes(0));
    assert_eq!(units::level_range(&l, 1), l.level_bytes(1));
    let fs = FormatSparse { granularity: [l.block_w, l.block_h, 1], flags: vk::SparseImageFormatFlags::empty(), first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0 };
    let got = units::units_of(&l, BASE, 2, 1, &[(BASE + l.slice_size, BASE + 2 * l.slice_size)], &fs).unwrap();
    assert!(got.iter().all(|(p, r)| matches!(p, Part::Unit(u) if u.block.is_some()) && (*r == Residency::NonResident) == matches!(p, Part::Unit(u) if u.layer == 1)));
}

// ---------------------------------------------------------------------------------------------
// The first contents and the dense route's writes
// ---------------------------------------------------------------------------------------------

/// The guest bytes of `layers` layers of the layout: every plane a pattern of (layer, sample, salt), tiled.
pub(super) fn ms_bytes(layout: &NativeLayout, layers: u32, salt: u8) -> Vec<u8> {
    let ms = layout.msaa.as_deref().unwrap();
    let mut out = vec![0u8; layers as usize * layout.slice_size as usize];
    let plane = (ms.width * ms.height) as usize * (1usize << ms.elem_log2);
    for layer in 0..layers {
        let planes: Vec<u8> = (0..plane * ms.frags as usize).map(|i| ((i / plane) as u8 + 1).wrapping_mul(17) ^ (layer as u8 + 1).wrapping_mul(31) ^ salt ^ (i as u8)).collect();
        ms.tile_slice(&planes, layer, &mut out).unwrap();
    }
    out
}

/// The planes of layer `layer` the planes' region of a staging buffer holds (`sample` major, `plane_stride` apart).
fn region_planes(ms: &detile::MsaaLayout, staging: &[u8], r: &Region) -> Vec<u8> {
    let plane = (ms.width * ms.height) as usize * (1usize << ms.elem_log2);
    let stride = msaaimg::plane_stride(ms.width, ms.height, ms.elem_log2) as usize;
    (0..ms.frags as usize).flat_map(|s| staging[r.buffer_offset as usize + s * stride..][..plane].to_vec()).collect()
}

pub(super) fn tight_planes(ms: &detile::MsaaLayout, bytes: &[u8], layer: u32, slice: u64) -> Vec<u8> {
    let mut t = vec![0u8; ms.frags as usize * (ms.width * ms.height) as usize * (1usize << ms.elem_log2)];
    ms.detile_slice_into(&bytes[layer as usize * slice as usize..], layer, &mut t);
    t
}

fn ms_plan(layout: &NativeLayout, frags: u32, layers: u32) -> Plan {
    Plan {
        base: BASE,
        format: vk::Format::R8G8B8A8_UNORM,
        width: 256,
        height: 128,
        levels: 1,
        layers,
        sw_mode: 27,
        cube: false,
        volume: false,
        depth: 1,
        made: Made::Texture,
        layout: Ok(layout.clone()),
        slice_extent: None,
        start_hole: None,
        stencil_hole: false,
        stencil_saved: None,
        stencil_plane: None,
        view: None,
        dcc_saved: false,
        dcc_clear: None,
        skip_layers: 0,
        samples: frags,
        locations: false,
    }
}

/// The masked first contents (route B): a layer that holds no memory is read, detiled and staged for no plane and names nothing; the layers that hold memory
/// take every fragment plane of the arena's bytes. Unmasked (route C): every layer is read, the non-resident layer as zero bytes, named by nothing.
/// Must change nothing: with no mask a single-sample layout stages what it staged.
#[test]
fn the_masked_first_contents_of_a_multisampled_image_stage_only_the_layers_that_hold_memory() {
    for frags in [2u32, 4, 8] {
        let layout = ms_layout(frags, 3);
        let ms = layout.msaa.as_deref().unwrap();
        let ss = layout.slice_size;
        let bytes = ms_bytes(&layout, 3, 0);
        let arena = NonRes { run: OneRun { base: BASE, bytes: bytes.clone(), save_holes: Vec::new() }, nonres: vec![(BASE + ss, BASE + 2 * ss)] };
        let fs = block_fs(&layout);
        let units = units::units_of(&layout, BASE, 3, 1, &arena.nonres, &fs).unwrap();
        let mask = LevelMask::of(&units, 3, 1, &fs);
        // Route B: layer 1 has no memory.
        let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
        let done = upload_layers_masked(0, BASE, 3, &layout, None, &arena, Some(&mask), &mut names, &mut staging, &mut regions);
        assert!(names.is_empty(), "{names:?}");
        assert_eq!(done.into_iter().collect::<Vec<_>>(), [0, 1, 2], "the layer without memory counts as done: no pattern is written under it");
        assert_eq!(regions.iter().map(|r| r.layer).collect::<Vec<_>>(), [0, 2], "{frags} samples: no plane of layer 1");
        for r in &regions {
            assert_eq!((r.mip, r.width, r.height, r.depth), (0, 256, 128, frags));
            assert_eq!(region_planes(ms, &staging, r), tight_planes(ms, &bytes, r.layer, ss), "{frags} samples layer {}", r.layer);
        }
        // Route C: no mask. Layer 1's bytes read as zero (the device's value for a non-resident region), every layer is staged.
        let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
        let done = upload_layers_masked(0, BASE, 3, &layout, None, &arena, None, &mut names, &mut staging, &mut regions);
        assert!(names.is_empty(), "{names:?}");
        assert_eq!(done.len(), 3);
        assert_eq!(regions.iter().map(|r| r.layer).collect::<Vec<_>>(), [0, 1, 2]);
        assert!(region_planes(ms, &staging, &regions[1]).iter().all(|b| *b == 0), "{frags} samples: layer 1 is zero planes");
        assert_eq!(region_planes(ms, &staging, &regions[2]), tight_planes(ms, &bytes, 2, ss));
        // The layers that hold the device's value are marked as for any image.
        assert_eq!(device_value_layers(0, BASE, 3, &layout, None, &done, &arena), vec![(1, 2)]);
        // A layer cut by the unmap (one tile non-resident) holds memory: it is staged whole, the arena's zero under the tile.
        let cut = NonRes { run: OneRun { base: BASE, bytes: bytes.clone(), save_holes: Vec::new() }, nonres: vec![(BASE + ss, BASE + ss + 0x1_0000)] };
        let u2 = units::units_of(&layout, BASE, 3, 1, &cut.nonres, &fs).unwrap();
        let m2 = LevelMask::of(&u2, 3, 1, &fs);
        let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
        upload_layers_masked(0, BASE, 3, &layout, None, &cut, Some(&m2), &mut names, &mut staging, &mut regions);
        assert_eq!(regions.iter().map(|r| r.layer).collect::<Vec<_>>(), [0, 1, 2]);
    }
    // Must change nothing: a single-sample layout, no mask: `upload_layers_masked` is `upload_layers_from`.
    let l = NativeLayout::for_game(&SurfaceDesc { sw_mode: 27, format: 56, width: 64, height: 64, levels: 2, slices: 2, linear_pitch: None }).unwrap();
    let run = OneRun { base: BASE, bytes: (0..2 * l.slice_size).map(|i| (i * 7) as u8).collect(), save_holes: Vec::new() };
    let (mut n1, mut s1, mut r1) = (BTreeSet::new(), Vec::new(), Vec::new());
    let (mut n2, mut s2, mut r2) = (BTreeSet::new(), Vec::new(), Vec::new());
    assert_eq!(upload_layers_from(0, BASE, 2, &l, None, &run, &mut n1, &mut s1, &mut r1), upload_layers_masked(0, BASE, 2, &l, None, &run, None, &mut n2, &mut s2, &mut r2));
    assert_eq!((n1, s1, r1), (n2, s2, r2));
}

/// The dense route's writes into a multisampled image (`dense_apply`): the layers the change met and no other. A wholly unmapped layer is zero planes, a layer
/// mapped again or cut is read again from the arena; each layer is one fill of the store kernel (the layer's planes at an address), the zero fills all reading the
/// one zero buffer. Nothing is written for a layer the change did not meet.
#[test]
fn the_dense_route_writes_only_the_layers_a_change_met_and_through_the_kernel() {
    for frags in [2u32, 4, 8] {
        let layout = ms_layout(frags, 4);
        let ms = layout.msaa.as_deref().unwrap();
        let ss = layout.slice_size;
        let bytes = ms_bytes(&layout, 4, 3);
        let mut d = Dense::new(&ms_plan(&layout, frags, 4), &layout, "prt_sparse_unsupported", Vec::new());
        assert_eq!((d.layers, d.slice, d.lo, d.hi, d.mips.clone()), (4, ss, 0, ss, 0..1));
        let span = |l: u32| (BASE + u64::from(l) * ss, BASE + u64::from(l + 1) * ss);
        // Layer 1 unmapped, layer 2 cut in a tile, layers 0 and 3 not met.
        let now = vec![span(1), (span(2).0 + 0x1_0000, span(2).0 + 0x2_0000)];
        assert_eq!(dense::changes(&d, &now), vec![(1, Action::Zero), (2, Action::Refill)], "{frags} samples");
        assert!(dense::changes(&d, &[]).is_empty(), "nothing changed");
        let arena = NonRes { run: OneRun { base: BASE, bytes: bytes.clone(), save_holes: Vec::new() }, nonres: now.clone() };
        let (mut staging, mut regions) = (Vec::new(), Vec::new());
        let (read, unread) = dense::refill(&arena, &layout, &d, &[2], &mut staging, &mut regions);
        assert_eq!((read, unread.is_empty()), (vec![2], true));
        assert_eq!(regions.iter().map(|r| (r.layer, r.depth)).collect::<Vec<_>>(), [(2, frags)], "only layer 2's planes are staged");
        // The cut tile reads zero, the rest the arena's bytes (the planes are the layout's own detile of the arena's bytes with that tile zeroed).
        let mut zeroed = bytes.clone();
        zeroed[(2 * ss + 0x1_0000) as usize..(2 * ss + 0x2_0000) as usize].fill(0);
        assert_eq!(region_planes(ms, &staging, &regions[0]), tight_planes(ms, &zeroed, 2, ss));
        // The kernel's fills: the staged layer at its offset, the zero layers all at the one zero buffer.
        let fills = msaaimg::fills_of(&regions, 0x7000_0000);
        assert_eq!(fills, vec![msaaimg::Fill { layer: 2, addr: 0x7000_0000 + regions[0].buffer_offset }]);
        assert_eq!(msaaimg::zero_fills_of(&[1], 0x9000_0000), vec![msaaimg::Fill { layer: 1, addr: 0x9000_0000 }]);
        assert!(msaaimg::zero_fills_of(&[], 0x9000_0000).is_empty());
        // The zero buffer holds every plane of a layer, `plane_stride` apart.
        assert_eq!(msaaimg::layer_bytes(ms), msaaimg::plane_stride(ms.width, ms.height, ms.elem_log2) * u64::from(frags));
        // Mapped again (the record now holds the cut): the layer is read again; nothing else.
        d.spans = now.clone();
        assert_eq!(dense::changes(&d, &[]).iter().map(|c| c.0).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(dense::changes(&d, &[span(1)]), vec![(2, Action::Refill)], "layer 1 stays unmapped: only layer 2 moved");
        // The copies the single-sample route makes (`zero_plan`) are not made for it: the kernel's fills are.
    }
}

/// Every write into a multisampled image after its creation is the kernels' or a named refusal: a depth image has none, a device with no multisampled storage
/// images has none, an image of one sample is never refused.
#[test]
fn a_write_into_a_multisampled_image_is_the_kernels_or_a_named_refusal() {
    use vk::Format as F;
    for storage in [false, true] {
        assert_eq!(msaaimg::store_refusal_of(1, F::R8G8B8A8_UNORM, storage), None, "one sample is never refused");
        assert_eq!(msaaimg::store_refusal_of(1, F::D32_SFLOAT, storage), None);
        for samples in [2u32, 4, 8] {
            assert_eq!(msaaimg::store_refusal_of(samples, F::D32_SFLOAT, storage), Some("image_msaa_depth_contents_unserved"), "depth, storage {storage}");
            assert_eq!(msaaimg::store_refusal_of(samples, F::R8G8B8A8_UNORM, storage), if storage { None } else { Some("image_msaa_storage_unsupported") }, "{samples} samples storage {storage}");
        }
    }
}
