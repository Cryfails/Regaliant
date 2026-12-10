//! The upload side of a sparse image (piece prtb2make): what is read, detiled and staged for the levels that hold memory, and that an image with no
//! mask is uploaded exactly as before.

use super::*;
use crate::gpu::native_frame::images::sparse::units::{LevelMask, units_of};
use crate::gpu::native_frame::images::sparse::{FormatSparse, Part};
use crate::gpu::native_frame::issue::arena::{non_resident_of, non_resident_spans_of};
use crate::gpu::native_frame::issue::seam::fakes::OneRun;

const BASE: u64 = 0x10_0000;

/// An arena of `run` whose `nonres` spans are the game's unmapped memory.
struct Mapped {
    run: OneRun,
    nonres: Vec<(u64, u64)>,
}

impl Arena for Mapped {
    fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        self.run.locate(r)
    }
    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.run.read(r, out)
    }
    fn save_hole(&self, r: GuestRange) -> Option<&str> {
        self.run.save_hole(r)
    }
    fn non_resident(&self, r: GuestRange) -> bool {
        non_resident_of(&self.nonres, r)
    }
    fn non_resident_spans(&self, r: GuestRange) -> Vec<(u64, u64)> {
        non_resident_spans_of(&self.nonres, r)
    }
}

/// 40x24 RGBA8 in 64 KiB S, three mips (all in the layout's one tail block), `layers` layers of distinct bytes.
fn pool(layers: u32, nonres_from: u32) -> (NativeLayout, Mapped) {
    let desc = SurfaceDesc { sw_mode: 9, format: 56, width: 40, height: 24, levels: 3, slices: layers, linear_pitch: None };
    let layout = NativeLayout::for_game(&desc).unwrap();
    let ss = layout.slice_size;
    let bytes: Vec<u8> = (0..ss * layers as u64).map(|i| (i * 13 + (i >> 16) * 7) as u8).collect();
    let nonres = if nonres_from < layers { vec![(BASE + nonres_from as u64 * ss, BASE + layers as u64 * ss)] } else { Vec::new() };
    (layout, Mapped { run: OneRun { base: BASE, bytes, save_holes: Vec::new() }, nonres })
}

fn tail_fs() -> FormatSparse {
    FormatSparse { granularity: [128, 128, 1], flags: vk::SparseImageFormatFlags::empty(), first_tail_lod: 0, tail_size: 0x1_0000, tail_offset: 0, tail_stride: 0x1_0000 }
}

type Out = (BTreeSet<String>, Vec<u8>, Vec<Region>, BTreeSet<u32>);

fn upload(layout: &NativeLayout, arena: &Mapped, layers: u32, mask: Option<&LevelMask>) -> Out {
    let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
    let done = upload_layers_masked(0, BASE, layers, layout, None, arena, mask, &mut names, &mut staging, &mut regions);
    (names, staging, regions, done)
}

#[test]
fn a_sparse_upload_reads_and_stages_only_the_resident_layers_and_names_nothing() {
    // 6 layers, 3 mapped: dense, the other three are read as zero bytes; sparse they are done, unread and unnamed.
    let (layout, arena) = pool(6, 3);
    let units = units_of(&layout, BASE, 6, 3, &arena.nonres, &tail_fs()).unwrap();
    let mask = LevelMask::of(&units, 6, 3, &tail_fs());
    let (names, staging, regions, done) = upload(&layout, &arena, 6, Some(&mask));
    assert!(names.is_empty(), "{names:?}");
    assert_eq!(done, (0..6).collect::<BTreeSet<u32>>(), "a layer with no memory is done: no hole pattern is written under it");
    assert_eq!(regions.len(), 9);
    assert!(regions.iter().all(|r| r.layer < 3));
    // The bytes are exactly those of an upload of the three layers alone.
    let (l3, a3) = pool(3, 3);
    let (n3, s3, r3, _) = upload(&l3, &a3, 3, None);
    assert!(n3.is_empty());
    assert_eq!((staging, regions), (s3, r3));
    // The dense route (no mask) reads every layer: the non-resident ones as the arena's zero bytes (the value a strict device gives), named nothing.
    let (names, staging, regions, done) = upload(&layout, &arena, 6, None);
    assert!(names.is_empty(), "{names:?}");
    assert_eq!((regions.len(), done.len()), (18, 6));
    for r in regions.iter().filter(|r| r.layer >= 3) {
        let end = (r.buffer_offset as usize + (r.width * r.height * 4) as usize).min(staging.len());
        assert!(staging[r.buffer_offset as usize..end].iter().all(|b| *b == 0), "layer {} mip {}: zero bytes", r.layer, r.mip);
    }
}

#[test]
fn an_image_with_no_mask_or_a_mask_of_all_resident_uploads_as_before() {
    // Must change nothing: every layer mapped; no mask, the all-resident mask and the plain function agree to the byte.
    let (layout, arena) = pool(4, 4);
    let units = units_of(&layout, BASE, 4, 3, &arena.nonres, &tail_fs()).unwrap();
    assert!(units.iter().all(|u| u.1 == crate::gpu::native_frame::images::sparse::Residency::Resident));
    let mask = LevelMask::of(&units, 4, 3, &tail_fs());
    let plain = upload(&layout, &arena, 4, None);
    assert_eq!(upload(&layout, &arena, 4, Some(&mask)), plain);
    let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
    let done = upload_layers_from(0, BASE, 4, &layout, None, &arena, &mut names, &mut staging, &mut regions);
    assert_eq!((names, staging, regions, done), plain);
    // The first-upload entry point with no mask is the old one.
    let s = texture_spec(&view_tsharp(6, 1, 5, 3)).unwrap();
    let p = plan_of(&s);
    let lay = s.layout.as_ref().unwrap();
    let a = Mapped { run: OneRun { base: p.base, bytes: vec![5u8; lay.slice_size as usize * 3], save_holes: Vec::new() }, nonres: Vec::new() };
    let (mut n1, mut s1, mut r1) = (BTreeSet::new(), Vec::new(), Vec::new());
    let (mut n2, mut s2, mut r2) = (BTreeSet::new(), Vec::new(), Vec::new());
    let one = first_upload_range(&p, lay, &a, &mut n1, &mut s1, &mut r1);
    let two = first_upload_range_masked(&p, lay, &a, None, &mut n2, &mut s2, &mut r2);
    assert_eq!((one, n1, s1, r1), (two, n2, s2, r2));
}

#[test]
fn a_layer_with_some_levels_resident_copies_only_those_levels() {
    // BC3 1024 pool shape, two layers; layer 1's level 1 (four device blocks) is unmapped, the rest mapped.
    let desc = SurfaceDesc { sw_mode: 9, format: 174, width: 1024, height: 1024, levels: 11, slices: 2, linear_pitch: None };
    let layout = NativeLayout::for_game(&desc).unwrap();
    let ss = layout.slice_size;
    let bytes: Vec<u8> = (0..ss * 2).map(|i| (i % 251) as u8).collect();
    let (off1, len1) = layout.level_bytes(1).unwrap();
    let nonres = vec![(BASE + ss + off1, BASE + ss + off1 + len1)];
    let arena = Mapped { run: OneRun { base: BASE, bytes, save_holes: Vec::new() }, nonres };
    let fs = FormatSparse { granularity: [64, 64, 1], flags: vk::SparseImageFormatFlags::empty(), first_tail_lod: 3, tail_size: 0x1_0000, tail_offset: 0, tail_stride: 0x1_0000 };
    let units = units_of(&layout, BASE, 2, 11, &arena.nonres, &fs).unwrap();
    let mask = LevelMask::of(&units, 2, 11, &fs);
    assert!(mask.resident(0, 1) && !mask.resident(1, 1) && mask.resident(1, 0) && mask.resident(1, 2) && mask.resident(1, 10));
    let (names, _, regions, done) = upload(&layout, &arena, 2, Some(&mask));
    assert!(names.is_empty(), "{names:?}");
    assert_eq!(done.len(), 2);
    let of = |layer: u32| regions.iter().filter(|r| r.layer == layer).map(|r| r.mip).collect::<Vec<_>>();
    assert_eq!(of(0), (0..11).collect::<Vec<_>>());
    assert_eq!(of(1), (0..11).filter(|m| *m != 1).collect::<Vec<_>>());
    // The part types the mask was made from: level 1's four blocks are the non-resident units.
    assert!(units.iter().filter(|u| u.1 == crate::gpu::native_frame::images::sparse::Residency::NonResident).all(|u| matches!(u.0, Part::Unit(x) if x.layer == 1 && x.level == 1)));
}

#[test]
fn a_saved_record_is_staged_only_for_the_levels_that_hold_memory() {
    let fmt = vk::Format::R8G8B8A8_UNORM;
    let rec = SavedTexels { base: BASE, vkformat: fmt.as_raw(), width: 8, height: 4, layers: 3, depth: 1, levels: 1, data: (0..8 * 4 * 3 * 4).map(|i| (i % 251) as u8).collect() };
    let fs = FormatSparse { granularity: [128, 128, 1], flags: vk::SparseImageFormatFlags::empty(), first_tail_lod: 0, tail_size: 0x1_0000, tail_offset: 0, tail_stride: 0x1_0000 };
    let layout = NativeLayout::for_game(&SurfaceDesc { sw_mode: 9, format: 56, width: 8, height: 4, levels: 1, slices: 3, linear_pitch: None }).unwrap();
    let units = units_of(&layout, BASE, 3, 1, &[(BASE + layout.slice_size, BASE + 2 * layout.slice_size)], &fs).unwrap();
    let mask = LevelMask::of(&units, 3, 1, &fs);
    let (mut staging, mut regions) = (Vec::new(), Vec::new());
    upload_saved_layers_in(&rec, 0..=0, 0..3, Some(&mask), &mut staging, &mut regions);
    assert_eq!(regions.iter().map(|r| r.layer).collect::<Vec<_>>(), vec![0, 2]);
    assert_eq!(staging.len(), 2 * 8 * 4 * 4, "the unmapped layer's bytes are not staged");
    // No mask: all three, as before.
    let (mut s2, mut r2) = (Vec::new(), Vec::new());
    upload_saved_layers(&rec, 0..=0, 0..3, &mut s2, &mut r2);
    assert_eq!((r2.len(), s2.len()), (3, rec.data.len()));
}
