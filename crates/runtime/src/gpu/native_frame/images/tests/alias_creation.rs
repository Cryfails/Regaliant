//! `images/alias/creation.rs` (ALIAS-14): an image made after a held writer ran is owed the writer's bytes, not made unproven, where every
//! check of the write-time handoff passes and the homes table says a cell of the writer's image holds them. Plan and records only (no device);
//! the write-back and the refill are the existing `sync_to_arena_of` and `refill_run`.

use super::*;
use super::refill::{entry, layout_of};
use crate::gpu::native_frame::images::alias::Marks;
use crate::gpu::native_frame::images::ledger::{family_of, AskedShape, Family};

const A: u64 = 0x40_0000;

fn range(a: u64, b: u64) -> GuestRange {
    GuestRange { base: a, len: b - a }
}

fn done(mut s: NativeImages) {
    s.active.surfaces.clear();
}

fn rgba(w: u32) -> NativeLayout {
    layout_of(27, 56, w, w, 1, 1)
}

/// The writer W (three layers of RGBA8 at `A`) wrote all its layers, then nothing else: no image shares its bytes yet. Returns the store, W,
/// where the partner P lies (one slice after W, so W's layers 1 and 2 are P's layers 0 and 1) and the slice size.
fn writer_first(caps: TransferCaps) -> (NativeImages, u64, u64, u64) {
    let ss = rgba(128).slice_size;
    let (w, p) = (A, A + ss);
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(caps);
    s.surf_insert(w, entry(w, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 3));
    s.link_overlaps(w);
    s.mark_written_levels(w, 0, 0, (0, 3));
    (s, w, p, ss)
}

/// The image P (eight layers of RGBA8) is made over the writer's bytes. Returns what `marks_at_creation` found and what is marked after the
/// creation handoff.
fn make(s: &mut NativeImages, p: u64) -> (Option<Marks>, Marks) {
    s.surf_insert(p, entry(p, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 8));
    s.link_overlaps(p);
    let found = s.marks_at_creation(p);
    let marks = match s.marks_at_creation(p) {
        Some(m) => s.creation_handoff(p, m),
        None => return (found, Marks::Cells(BTreeSet::new())),
    };
    let after = match &marks {
        Marks::Whole => Marks::Whole,
        Marks::Cells(c) => Marks::Cells(c.clone()),
    };
    s.apply_marks(p, marks);
    (found, after)
}

fn cells(c: &[(u32, u32)]) -> Marks {
    Marks::Cells(c.iter().copied().collect())
}

fn marked(s: &NativeImages, base: u64) -> Vec<(u32, u32)> {
    s.refills.refill.record(base).map(|r| r.cells().iter().copied().collect()).unwrap_or_default()
}

/// What a read of the layer names (the ledger's own test of a cell: a created image has no recorded row, the save proves it unless a hole
/// or an alias mark says otherwise).
fn unproven(s: &NativeImages, base: u64, layer: u32) -> Option<(&'static str, u32)> {
    let e = &s.active.surfaces[&base];
    s.contents.ledger.unproven(base, 0, 0, (layer, 1), e.holes(), e.incomplete)
}

/// Today's mark: nothing owed, the cells the writer's rows reached are unproven.
fn kept_as_today(s: &NativeImages, p: u64, found: &Option<Marks>, after: &Marks, what: &str) {
    assert_eq!(found.as_ref(), Some(&cells(&[(0, 0), (0, 1)])), "{what}");
    assert_eq!(after, &cells(&[(0, 0), (0, 1)]), "{what}: the marks are untouched");
    assert!(marked(s, p).is_empty(), "{what}");
    assert_eq!(unproven(s, p, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)), "{what}");
    assert_eq!(unproven(s, p, 1), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)), "{what}");
}

#[test]
fn a_cell_home_of_a_proven_writer_is_owed_not_marked() {
    let (mut s, w, p, ss) = writer_first(TransferCaps::default());
    let (found, after) = make(&mut s, p);
    // Today the image is unproven over the writer's layers 1 and 2; now those cells are owed the writer's bytes.
    assert_eq!(found, Some(cells(&[(0, 0), (0, 1)])));
    assert_eq!(after, cells(&[]));
    assert_eq!(marked(&s, p), vec![(0, 0), (0, 1)]);
    assert_eq!(s.refills.refill.record(p).unwrap().alias(), &[(p, p + 2 * ss, w)]);
    assert_eq!(s.refills.refill.alias_counts, [2, 0, 0]);
    let e = &s.active.surfaces[&p];
    assert!(e.alias_holes.is_empty() && !e.created_holes && e.pending.is_empty());
    for y in 0..8 {
        assert_eq!(unproven(&s, p, y), None, "layer {y}");
    }
    assert_eq!(s.refills.refill.alias_compressed_plain, 0);
    done(s);
}

#[test]
fn a_surface_home_of_proven_writer_cells_is_owed() {
    // A write that named no level put one piece over the writer's whole range (`Home::Surface`); the writer's cells under it were recorded.
    let (mut s, w, p, ss) = writer_first(TransferCaps::default());
    s.contents.ledger.homes.put(w, w + 3 * ss, Home::Surface { base: w }, 99);
    let (found, after) = make(&mut s, p);
    assert_eq!(found, Some(cells(&[(0, 0), (0, 1)])));
    assert_eq!(after, cells(&[]));
    assert_eq!(marked(&s, p), vec![(0, 0), (0, 1)]);
    assert_eq!(s.refills.refill.record(p).unwrap().alias(), &[(p, p + 2 * ss, w)]);
    done(s);
    // The piece lies outside the writer's plane bytes (its range is one layer, the rest is not a texel of it): today's mark.
    let (mut s, w, p, ss) = writer_first(TransferCaps::default());
    s.contents.ledger.homes.put(w, w + 3 * ss, Home::Surface { base: w }, 99);
    s.surf_insert(p, entry(p, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 8));
    s.link_overlaps(p);
    s.active.surfaces.get_mut(&w).unwrap().range = Some((w, ss));
    let found = s.marks_at_creation(p);
    let marks = s.creation_handoff(p, Marks::Cells([(0, 0), (0, 1)].into_iter().collect()));
    assert_eq!(found, Some(cells(&[(0, 0), (0, 1)])));
    assert_eq!(marks, cells(&[(0, 0), (0, 1)]), "a surface piece past the writer's plane bytes keeps both marks");
    assert!(marked(&s, p).is_empty());
    done(s);
}

#[test]
fn a_refused_writer_an_unknown_or_arena_home_and_a_hole_keep_todays_mark() {
    // A write that did not run (refused): the cells are unproven by the writer's own refusal, nothing is owed.
    let ss = rgba(128).slice_size;
    let (mut s, w, p, _) = writer_first(TransferCaps::default());
    s.refused_write_levels(w, 0, 0, (0, 3));
    let (found, after) = make(&mut s, p);
    kept_as_today(&s, p, &found, &after, "a refused writer");
    done(s);
    // Bytes a skipped command would have written over the writer's: the table holds them as unknown.
    let (mut s, _, p, _) = writer_first(TransferCaps::default());
    s.homes_skipped_wrote(range(p, p + ss));
    let (found, after) = make(&mut s, p);
    assert_eq!(found, Some(cells(&[(0, 0), (0, 1)])));
    assert_eq!(after, cells(&[(0, 0)]), "the unknown bytes lie over the partner's layer 0; layer 1 is still the writer's");
    assert_eq!(marked(&s, p), vec![(0, 1)]);
    assert_eq!(unproven(&s, p, 0).map(|u| u.0), Some(hole::IMAGE_CONTENTS_UNPROVEN));
    done(s);
    // A buffer write after the writer: the arena is the newest home of that layer, which is owed from the arena (ALIAS-14 a, `a_home_of_the_arena_...`);
    // the other layer is owed the writer's bytes.
    let (mut s, w, p, ss) = writer_first(TransferCaps::default());
    s.homes_memory_written(range(p, p + ss));
    let (found, after) = make(&mut s, p);
    assert_eq!(found, Some(cells(&[(0, 0), (0, 1)])));
    assert_eq!(after, cells(&[]));
    assert_eq!(marked(&s, p), vec![(0, 0), (0, 1)]);
    assert_eq!(s.refills.refill.record(p).unwrap().alias(), &[(p + ss, p + 2 * ss, w)]);
    assert_eq!(s.refills.refill.record(p).unwrap().alias_only().iter().copied().collect::<Vec<_>>(), vec![(0, 1)], "layer 0 is owed by the arena too");
    assert_eq!(unproven(&s, p, 0), None);
    assert_eq!(unproven(&s, p, 1), None);
    done(s);
    // The writer wrote only part of its cells (no cover of a whole cell) and a hole is named over them: nothing proves the cell holds the memory's
    // newest bytes, so today's mark stays (a whole write would prove it: a recorded cell is proven by the command that wrote it).
    let ss = rgba(128).slice_size;
    let (w, p) = (A, A + ss);
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::default());
    s.surf_insert(w, entry(w, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 3));
    s.link_overlaps(w);
    s.active.surfaces.get_mut(&w).unwrap().created_holes = true;
    s.mark_written_cover(w, 0, 0, (0, 3), Must::Nothing);
    let (found, after) = make(&mut s, p);
    kept_as_today(&s, p, &found, &after, "a writer cell with a hole");
    done(s);
    // The writer's cell is itself owed another surface's bytes: the writer's image does not hold the memory's newest bytes.
    let (mut s, w, p, ss) = writer_first(TransferCaps::default());
    ImageStore::memory_written(&mut s, range(w + ss, w + 2 * ss));
    assert!(s.refill_view_owed(w, (0, 0), (1, 1)));
    let (found, after) = make(&mut s, p);
    assert_eq!(found, Some(cells(&[(0, 0), (0, 1)])));
    assert_eq!(after, cells(&[]), "layer 0 of the partner is the buffer write's bytes, owed from the arena; layer 1 is the writer's layer 2: owed");
    assert_eq!(marked(&s, p), vec![(0, 0), (0, 1)]);
    assert_eq!(s.refills.refill.record(p).unwrap().alias(), &[(p + ss, p + 2 * ss, w)]);
    done(s);
}

#[test]
fn an_earlier_shape_writer_or_an_attempt_with_no_row_keeps_the_whole_mark() {
    let (mut s, w, p, _) = writer_first(TransferCaps::default());
    s.active.surfaces.get_mut(&w).unwrap().prior_shape_wrote = true;
    let (_, after) = make(&mut s, p);
    assert_eq!(after, Marks::Whole);
    assert!(marked(&s, p).is_empty());
    done(s);
    // A writer of an earlier frame that was also fetched for writing at a level no row names (ALIAS-14 d): its extent is not known.
    let (mut s, w, p, _) = writer_first(TransferCaps::default());
    s.active.surfaces.get_mut(&w).unwrap().native_made = true;
    s.contents.ledger.attempted.insert((w, 3));
    let (found, after) = make(&mut s, p);
    assert_eq!((found, after), (Some(Marks::Whole), Marks::Whole));
    assert!(marked(&s, p).is_empty());
    assert!(s.active.surfaces[&p].created_holes);
    done(s);
}

/// A writer of an earlier frame (`native_made`): no row names its cells, so the mark is whole; its image holds what it held, and the bytes of its
/// range the table has no piece over are owed from it (ALIAS-14 c).
#[test]
fn an_earlier_frame_writer_is_owed_the_bytes_nothing_wrote_since() {
    // No write of the frame reached it: the writer's range over the image is one gap of the table.
    let ss = rgba(128).slice_size;
    let (w, p) = (A, A + ss);
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::default());
    let mut e = entry(w, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 3);
    e.native_made = true;
    s.surf_insert(w, e);
    s.link_overlaps(w);
    let (found, after) = make(&mut s, p);
    assert_eq!(found, Some(Marks::Whole));
    assert_eq!(after, cells(&[]));
    assert_eq!(marked(&s, p), vec![(0, 0), (0, 1)]);
    assert_eq!(s.refills.refill.record(p).unwrap().alias(), &[(p, p + 2 * ss, w)]);
    assert_eq!(s.refills.refill.alias_counts, [2, 0, 0]);
    // The cells beyond the writer's range are not marked any more: no other image shares their bytes.
    for y in 0..8 {
        assert_eq!(unproven(&s, p, y), None, "layer {y}");
    }
    assert!(!s.active.surfaces[&p].created_holes);
    done(s);
    // The writer also wrote this frame: its rows are owed through the table's pieces, the gap is the rest.
    let (mut s, w, p, ss) = writer_first(TransferCaps::default());
    s.active.surfaces.get_mut(&w).unwrap().native_made = true;
    let (found, after) = make(&mut s, p);
    assert_eq!(found, Some(Marks::Whole));
    assert_eq!(after, cells(&[]));
    assert_eq!(marked(&s, p), vec![(0, 0), (0, 1)]);
    assert_eq!(s.refills.refill.record(p).unwrap().alias(), &[(p, p + 2 * ss, w)]);
    done(s);
    // A buffer write after it: the cell is owed from the arena, the other is the writer's.
    let (mut s, w, p, ss) = writer_first(TransferCaps::default());
    s.active.surfaces.get_mut(&w).unwrap().native_made = true;
    s.homes_memory_written(range(p, p + ss));
    let (_, after) = make(&mut s, p);
    assert_eq!(after, cells(&[]));
    assert_eq!(marked(&s, p), vec![(0, 0), (0, 1)]);
    assert_eq!(s.refills.refill.record(p).unwrap().alias(), &[(p + ss, p + 2 * ss, w)]);
    done(s);
    // Must change nothing: a hole of the writer's own cell, a skipped writer's bytes and a second writer of an earlier frame over the same bytes
    // keep the whole mark.
    let ss = rgba(128).slice_size;
    let (w, p) = (A, A + ss);
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::default());
    s.surf_insert(w, entry(w, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 3));
    s.link_overlaps(w);
    s.active.surfaces.get_mut(&w).unwrap().native_made = true;
    s.active.surfaces.get_mut(&w).unwrap().created_holes = true;
    s.mark_written_cover(w, 0, 0, (0, 3), Must::Nothing);
    let (found, after) = make(&mut s, p);
    assert_eq!((found, after), (Some(Marks::Whole), Marks::Whole));
    assert!(marked(&s, p).is_empty());
    done(s);
    let ss = rgba(128).slice_size;
    let (w, w2, p) = (A, A + ss / 2, A + ss);
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::default());
    for b in [w, w2] {
        let mut e = entry(b, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 3);
        e.native_made = true;
        s.surf_insert(b, e);
        s.link_overlaps(b);
    }
    let (found, after) = make(&mut s, p);
    assert_eq!((found, after), (Some(Marks::Whole), Marks::Whole), "two writers of an earlier frame over the same bytes");
    assert!(marked(&s, p).is_empty());
    done(s);
}

/// A writer cell that is also owed bytes elsewhere still holds the bytes of the piece (ALIAS-14 g and h): a buffer write of an earlier frame over another
/// part of it, or another surface's write over another part; not one the table says is newer than the writer's.
#[test]
fn a_writer_cell_owed_elsewhere_holds_its_piece_unless_the_table_has_a_newer_home_inside_it() {
    // The cell (0, 1) of the writer is owed a buffer write of an earlier frame (no home of this frame): P's layer 0 lies on it, owed from the writer.
    let (mut s, w, p, ss) = writer_first(TransferCaps::default());
    s.refill_mark(range(w + ss + 8, w + ss + 16));
    assert!(s.refill_view_owed(w, (0, 0), (1, 1)));
    let (found, after) = make(&mut s, p);
    assert_eq!(found, Some(cells(&[(0, 0), (0, 1)])));
    assert_eq!(after, cells(&[]));
    assert_eq!(marked(&s, p), vec![(0, 0), (0, 1)]);
    assert_eq!(s.refills.refill.record(p).unwrap().alias(), &[(p, p + 2 * ss, w)]);
    done(s);
    // A buffer write of this frame inside the cell: the table says the arena is newer there, the layer's write-back would give way to it
    // (`layer_verdict_with`): the piece's cell keeps today's mark (the write's own bytes are owed from the arena, the cell is blocked by the rest).
    let (mut s, w, p, ss) = writer_first(TransferCaps::default());
    ImageStore::memory_written(&mut s, range(w + ss + 8, w + ss + 16));
    let (found, after) = make(&mut s, p);
    assert_eq!(found, Some(cells(&[(0, 0), (0, 1)])));
    assert_eq!(after, cells(&[(0, 0)]), "layer 0 holds an arena piece inside the writer's owed cell: kept; layer 1 is owed");
    assert_eq!(marked(&s, p), vec![(0, 1)]);
    done(s);
    // Another surface's write over another part of the cell (W is owed W2's bytes there, `Record::alias`): the piece of the cell that is the writer's
    // still holds; a piece the debt meets does not (the chain is served by the table: each piece is owed from its own newest home).
    let (mut s, w, _, ss) = writer_first(TransferCaps::default());
    let w2 = w + 0x1_0000_0000;
    let (a, z) = (w + ss + 0x8000, w + ss + 0x9000);
    s.alias_owe(w2, w, &[(a, z)], BTreeSet::from([(0, 1)]));
    let e = &s.active.surfaces[&w];
    assert!(s.writer_cell_holds_piece(w, e, 0, 1, (w + ss, a)));
    assert!(s.writer_cell_holds_piece(w, e, 0, 1, (z, w + 2 * ss)));
    assert!(!s.writer_cell_holds_piece(w, e, 0, 1, (a - 8, a + 8)), "the piece meets the debt");
    assert!(s.writer_cell_holds_piece(w, e, 0, 0, (w, w + ss)), "another cell of the writer");
    // A record that owes every cell proves nothing; a hole of the cell proves nothing.
    s.refills.refill.stale.get_mut(&w).unwrap().all_for_test();
    let e = &s.active.surfaces[&w];
    assert!(!s.writer_cell_holds_piece(w, e, 0, 0, (w, w + ss)));
    done(s);
}

#[test]
fn a_compressed_image_is_owed_the_plain_cells_and_counted() {
    for (what, edit) in [
        ("dcc", (|e: &mut Entry| e.dcc = true) as fn(&mut Entry)),
        ("metadata", |e: &mut Entry| e.metadata = true),
        ("both", |e: &mut Entry| { e.dcc = true; e.metadata = true; }),
    ] {
        let (mut s, w, p, ss) = writer_first(TransferCaps::default());
        s.surf_insert(p, entry(p, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 8));
        edit(s.active.surfaces.get_mut(&p).unwrap());
        s.link_overlaps(p);
        let marks = s.marks_at_creation(p).unwrap();
        let marks = s.creation_handoff(p, marks);
        assert_eq!(marks, cells(&[]), "{what}");
        assert_eq!(marked(&s, p), vec![(0, 0), (0, 1)], "{what}");
        assert_eq!(s.refills.refill.record(p).unwrap().alias_only().len(), 2, "{what}: owed by the alias debt alone");
        assert_eq!(s.refills.refill.record(p).unwrap().alias(), &[(p, p + 2 * ss, w)], "{what}");
        assert_eq!(s.refills.refill.alias_compressed_plain, 2, "{what}");
        assert!(s.refills.refill.line().contains("alias_compressed_partner_as_plain: 2"), "{what}");
        done(s);
    }
}

#[test]
fn a_depth_image_follows_the_device_report() {
    // A colour writer of 32-bit float texels under a 32-bit float depth image made after it: without VK_EXT_depth_range_unrestricted the
    // texels outside [0, 1] are poison in a depth image, so today's mark stays; with it the cells are owed.
    let layout = layout_of(27, 56, 128, 128, 1, 1);
    let ss = layout.slice_size;
    for (reported, owed) in [(true, true), (false, false)] {
        let (w, p) = (A, A + ss);
        let mut s = NativeImages::new();
        s.refills.transfer_caps = Some(TransferCaps::of_device(reported));
        s.surf_insert(w, entry(w, layout.clone(), vk::Format::R32_SFLOAT, Made::Color, 1, 2));
        s.link_overlaps(w);
        s.mark_written_levels(w, 0, 0, (0, 2));
        s.surf_insert(p, entry(p, layout.clone(), vk::Format::D32_SFLOAT, Made::Depth, 1, 2));
        s.link_overlaps(p);
        let marks = s.marks_at_creation(p).unwrap();
        let marks = s.creation_handoff(p, marks);
        assert_eq!(marks, if owed { cells(&[]) } else { cells(&[(0, 0)]) }, "reported {reported}");
        assert_eq!(marked(&s, p), if owed { vec![(0, 0)] } else { vec![] }, "reported {reported}");
        done(s);
    }
}

#[test]
fn partner_layout_refused_is_counted_and_a_created_image_without_a_writer_changes_nothing() {
    // No writer wrote: nothing is taken, nothing owed, no count.
    let ss = rgba(128).slice_size;
    let (w, p) = (A, A + ss);
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::default());
    s.surf_insert(w, entry(w, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 3));
    s.link_overlaps(w);
    s.surf_insert(p, entry(p, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 8));
    s.link_overlaps(p);
    assert_eq!(s.marks_at_creation(p), None);
    assert!(s.refills.refill.is_idle());
    assert_eq!(s.refills.refill.alias_counts, [0; 3]);
    assert_eq!((s.refills.refill.alias_compressed_plain, s.refills.refill.alias_layout_refused), (0, 0));
    done(s);
}

/// ALIAS-10: a linear colour target (COLOR_SW_MODE 0) has its natural pitch, so its surface has a layout, its writes are placed in the homes table and
/// an image over its bytes is owed them (before, the layout refused `detile_linear_pitch_missing` and every write over it was unplaced).
#[test]
fn a_linear_colour_target_places_its_writes_and_owes_its_partner() {
    let t = TargetSpec { base: A, format: vk::Format::R8G8B8A8_UNORM, width: 100, height: 50, layers: 3, slice: 0, slice_count: 1, sw_mode: 0, compressed: false,
        stencil: false, stencil_base: 0, stencil_tiled: false, stencil_sw_mode: 0, samples: 1, mip: 0, levels: 1, form: ColorForm::Plain, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact };
    let layout = NativeLayout::for_game(&target_desc(&t, false).unwrap()).unwrap();
    assert!(layout.linear);
    // PowTwoAlign(100, 256 / 4) = 128 texels of 4 bytes a row.
    assert_eq!((layout.mips[0].pitch, layout.slice_size), (128, 128 * 50 * 4));
    let ss = layout.slice_size;
    let (w, p) = (A, A + ss);
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::default());
    s.surf_insert(w, entry(w, layout.clone(), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 3));
    s.surf_insert(p, entry(p, layout.clone(), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 2));
    s.link_overlaps(w);
    s.link_overlaps(p);
    s.contents.ledger.record_levels(p, 0, 0, (0, 2));
    s.mark_written_levels(w, 0, 0, (0, 3));
    assert_eq!(s.contents.ledger.homes.unplaced, 0, "the linear writer's bytes have a place");
    assert_eq!(s.refills.refill.alias_counts[0], 2, "its layers 1 and 2 are the partner's layers 0 and 1");
    assert_eq!(s.refills.refill.record(p).unwrap().alias(), &[(p, p + 2 * ss, w)]);
    done(s);
    // Must change nothing: the same target with a depth format (no source defines a linear depth surface) has no layout, and its writes stay unplaced.
    let d = TargetSpec { format: vk::Format::D32_SFLOAT, ..t };
    assert_eq!(NativeLayout::for_game(&target_desc(&d, true).unwrap()).unwrap_err().name(), "detile_linear_pitch_missing");
}

fn reshape_ask(s: &NativeImages, base: u64, write: bool) -> AskedShape {
    let held = family_of(&s.active.surfaces[&base]);
    AskedShape { family: Family { width: held.width / 2, height: held.height / 2, ..held }, stencil: false, plane_of_held: false, write }
}

/// ALIAS-14 e: a written image that a write of another shape replaces is written back to the arena first (`reshape_sync`), so the image made next reads its
/// bytes. Without a device the write-back plan is empty where the arena is the newer home (a buffer write after the image's); the cases that write nothing
/// back, and the ones that must change nothing, are told by the counters.
#[test]
fn a_written_image_of_another_shape_is_written_back_before_it_is_parked() {
    use crate::gpu::native_frame::issue::seam::fakes::{HoleList, NoteRecorder};
    use super::refill::Arn;
    let ss = rgba(128).slice_size;
    let run = |prep: &dyn Fn(&mut NativeImages, &Arn), ask_write: bool, same_family: bool| {
        let (mut s, w, _, _) = writer_first(TransferCaps::default());
        let arena = Arn::new(A, 3 * ss as usize);
        prep(&mut s, &arena);
        let mut ask = reshape_ask(&s, w, ask_write);
        if same_family {
            ask.family = family_of(&s.active.surfaces[&w]);
        }
        let (mut rec, mut holes) = (NoteRecorder::default(), HoleList::default());
        s.reshape_sync(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, w, &ask);
        let out = (s.refills.refill.reshape_synced, s.refills.refill.alias_reshape);
        done(s);
        out
    };
    // The arena holds newer bytes of the whole image (a buffer write after the image's): nothing is owed to the arena, the new image reads the arena.
    let newer = |s: &mut NativeImages, a: &Arn| {
        a.record_device_write(range(A, A + 3 * ss));
        ImageStore::memory_written(s, range(A, A + 3 * ss));
    };
    assert_eq!(run(&newer, true, false), (Some(A), [1, 0]));
    // Must change nothing: a read through the other shape, a request of the held shape, an image no writer reached, an image holding a created hole, and
    // an image made over an earlier shape's bytes.
    assert_eq!(run(&newer, false, false), (None, [0, 0]), "a read asks no replacement");
    assert_eq!(run(&newer, true, true), (None, [0, 0]), "the held shape is kept");
    let unwritten = |s: &mut NativeImages, a: &Arn| {
        newer(s, a);
        s.contents.ledger.recorded.clear();
        s.contents.ledger.attempted.clear();
    };
    assert_eq!(run(&unwritten, true, false), (None, [0, 0]), "no writer reached the held image: nothing to write back");
    let holes = |s: &mut NativeImages, a: &Arn| {
        newer(s, a);
        s.active.surfaces.get_mut(&A).unwrap().created_holes = true;
    };
    assert_eq!(run(&holes, true, false), (None, [0, 0]), "a hole of the held image is not written back as if it were proven");
    let earlier_shape = |s: &mut NativeImages, a: &Arn| {
        newer(s, a);
        s.active.surfaces.get_mut(&A).unwrap().prior_shape_wrote = true;
    };
    assert_eq!(run(&earlier_shape, true, false), (None, [0, 0]), "an image made over an earlier shape's bytes");
}

/// ALIAS-14 h: a chain W2 to W to P. W2 wrote over one layer of W after W's write (W is owed W2's bytes there), then P is made over both: each piece of P
/// is owed from its own newest home (the table says W2 for the layer W2 wrote, W for the layer after it), never from W's older copy of the first.
#[test]
fn a_chain_of_writers_is_served_piece_by_piece_by_the_table() {
    let (mut s, w, p, ss) = writer_first(TransferCaps::default());
    // W2 lies on W's layer 1 and wrote it after W did.
    let w2 = p;
    s.surf_insert(w2, entry(w2, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 1));
    s.link_overlaps(w2);
    s.mark_written_levels(w2, 0, 0, (0, 1));
    assert!(s.refill_view_owed(w, (0, 0), (1, 1)), "W's layer 1 is owed W2's bytes");
    // P starts half a slice into W2: its first layer holds W2's second half and W's layer 2 first half, its second layer the rest of W's layer 2.
    let q = p + ss / 2;
    s.surf_insert(q, entry(q, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 3));
    s.link_overlaps(q);
    let found = s.marks_at_creation(q);
    assert_eq!(found, Some(cells(&[(0, 0), (0, 1)])));
    let marks = s.creation_handoff(q, found.unwrap());
    assert_eq!(marks, cells(&[]));
    s.apply_marks(q, marks);
    assert_eq!(marked(&s, q), vec![(0, 0), (0, 1)]);
    // The bytes W2 wrote come from W2, the bytes after them from W: W's older copy of W2's span is never the source.
    assert_eq!(s.refills.refill.record(q).unwrap().alias(), &[(q, w + 2 * ss, w2), (w + 2 * ss, w + 3 * ss, w)]);
    done(s);
}

/// ALIAS-14 (i), (j): a piece of the homes table that lies outside the writer's plane bytes (its stencil plane or its HTILE) is never given: the plane's
/// own refusals (`image_guest_depth_unserved`, `image_guest_bytes_compressed`) name those bytes.
#[test]
fn a_piece_outside_the_writers_plane_bytes_is_not_given() {
    let (mut s, w, p, ss) = writer_first(TransferCaps::default());
    let caps = TransferCaps::default();
    s.surf_insert(p, entry(p, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 8));
    s.link_overlaps(p);
    let cells = BTreeSet::from([(0u32, 0u32)]);
    let inside = (w + ss, w + 2 * ss);
    assert!(s.creation_piece_holds(p, &s.active.surfaces[&p], caps, w, Home::Surface { base: w }, inside, &cells, false));
    // Past the writer's last layer: the bytes its stencil or HTILE would hold, if it had them.
    assert!(!s.creation_piece_holds(p, &s.active.surfaces[&p], caps, w, Home::Surface { base: w }, (w + 3 * ss, w + 4 * ss), &cells, false));
    assert!(!s.creation_piece_holds(p, &s.active.surfaces[&p], caps, w, Home::Surface { base: w }, (w + 2 * ss, w + 4 * ss), &cells, false));
    done(s);
}

/// Needs a device: `lane_test.sh fixm6alias4l alias_handoff_gpu_cost_on_the_device --include-ignored`. The cost of one handoff served: the writer W (two layers) wrote
/// its layers, so the partner P (two layers, one slice after W's start) is owed W's layer 1 as its cell (0, 0). `refill_view` of that cell writes W's layer back to
/// the arena (`sync_to_arena_of`: `vkCmdCopyImageToBuffer` and the tile kernel), then refills P's cell from the arena (detile kernel and `vkCmdCopyBufferToImage`).
/// The GPU time is between two `vkCmdWriteTimestamp`s around the recorded work, `timestampPeriod` of the device printed with its name; the CPU time is that of the
/// `refill_view` call (the recording and its two device buffers). `Dev::read` fails, so a CPU detile would fail the test: every round is the GPU route. The arenas: the
/// host-visible one the third pass measured (`host_buffer`, `before`) and the device-local one the live arena is made of (`GpuArena::new` makes its runs with
/// `device_buffer`, `after`). The cells: guest format 64 (R32G32_SFLOAT, 8 bytes) as the third pass measured, and guest format 71 (R16G16B16A16_SFLOAT, the game's
/// RGBA16F target) at 1920 x 1080 and 3840 x 2160, swizzle mode 27.
#[test]
#[ignore]
fn alias_handoff_gpu_cost_on_the_device() {
    let _device = crate::mem::test_state::DEVICE.lock();
    crate::gpu::vk::init().unwrap();
    let c = ctx();
    eprintln!("alias_handoff_cost: device {:?}, timestampPeriod {} ns", c.device_name, c.limits.timestamp_period);
    // The staging buffers of a handoff come from the staging list (`images/stagingpool.rs`); a list with a cap of 0 keeps nothing, so every
    // handoff makes and destroys its two buffers as it did before the list ("unpooled").
    for (name, device_local, pooled, guest, fmt, w, h) in [
        ("before: host-visible arena, R32G32_SFLOAT 1920x1080", false, true, 64u16, vk::Format::R32G32_SFLOAT, 1920u32, 1080u32),
        ("after: device-local arena, R32G32_SFLOAT 1920x1080", true, true, 64, vk::Format::R32G32_SFLOAT, 1920, 1080),
        ("before: host-visible arena, RGBA16F 1920x1080", false, true, 71, vk::Format::R16G16B16A16_SFLOAT, 1920, 1080),
        ("unpooled staging: device-local arena, RGBA16F 1920x1080", true, false, 71, vk::Format::R16G16B16A16_SFLOAT, 1920, 1080),
        ("pooled staging: device-local arena, RGBA16F 1920x1080", true, true, 71, vk::Format::R16G16B16A16_SFLOAT, 1920, 1080),
        ("before: host-visible arena, RGBA16F 3840x2160", false, true, 71, vk::Format::R16G16B16A16_SFLOAT, 3840, 2160),
        ("unpooled staging: device-local arena, RGBA16F 3840x2160", true, false, 71, vk::Format::R16G16B16A16_SFLOAT, 3840, 2160),
        ("pooled staging: device-local arena, RGBA16F 3840x2160", true, true, 71, vk::Format::R16G16B16A16_SFLOAT, 3840, 2160),
    ] {
        crate::gpu::native_frame::images::stagingpool::set_cap(if pooled { None } else { Some(0) });
        crate::gpu::native_frame::images::stagingpool::trim(&c);
        let (mb, gpu, cpu) = handoff_cost_rounds(&c, device_local, guest, fmt, w, h);
        let warm = |v: &[f64]| v[1..].iter().sum::<f64>() / (v.len() - 1) as f64;
        eprintln!("alias_handoff_cost: {name}: one {mb} MB cell: gpu {gpu:.0?} us, cpu (refill_view call) {cpu:.0?} us per round (first is cold); warm mean gpu {:.0} us cpu {:.0} us", warm(&gpu), warm(&cpu));
        if warm(&gpu) > 1000.0 * mb as f64 / 16.6 {
            eprintln!("alias_handoff_gpu_slow: {name}: {:.0} us warm for {mb} MB (over 1 ms per 16.6 MB)", warm(&gpu));
        }
        if warm(&cpu) > 200.0 {
            eprintln!("alias_handoff_staging_alloc: {name}: {:.0} us warm on the CPU: the two device buffers the writer's write-back and the refill allocate per handoff (stagingpool.rs take, guestsync.rs, refill.rs)", warm(&cpu));
        }
    }
    crate::gpu::native_frame::images::stagingpool::set_cap(None);
    eprintln!("alias_handoff_cost: staging list: {}", crate::gpu::native_frame::images::stagingpool::row());
}

/// Six handoffs of a cell of `w` x `h` texels of guest format `guest` (Vulkan format `fmt`): returns the cell's size in MB and the GPU and CPU microseconds of each.
fn handoff_cost_rounds(c: &crate::gpu::vk::Ctx, device_local: bool, guest: u16, fmt: vk::Format, w: u32, h: u32) -> (u64, Vec<f64>, Vec<f64>) {
    use crate::gpu::native_frame::issue::arena::Written;
    use crate::gpu::native_frame::issue::barrier::VkRecorder;
    use crate::gpu::native_frame::issue::seam::{Hole, HoleSink};
    use std::sync::Arc;
    struct Sink;
    impl HoleSink for Sink {
        fn hole(&mut self, _h: Hole) {}
    }
    struct Dev {
        buf: vk::Buffer,
        w: Arc<Written>,
        total: u64,
    }
    impl Arena for Dev {
        fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
            (r.base >= A && r.base + r.len <= A + self.total).then(|| BufRef { buffer: self.buf, offset: r.base - A, len: r.len }).ok_or("arena_gap")
        }
        fn read(&self, _r: GuestRange, _out: &mut [u8]) -> Result<(), &'static str> {
            Err("desc_gpu_written_load")
        }
        fn save_hole(&self, _r: GuestRange) -> Option<&str> {
            None
        }
        fn gpu_written(&self, r: GuestRange) -> bool {
            self.w.overlaps(r.base, r.base + r.len)
        }
        fn gpu_written_newer(&self, r: GuestRange, stamp: u64) -> bool {
            self.w.newer_than(r.base, r.base + r.len, stamp)
        }
        fn gpu_written_none_newer(&self, r: GuestRange, stamp: u64) -> bool {
            self.w.none_newer_than(r.base, r.base + r.len, stamp)
        }
        fn gpu_written_newer_pieces(&self, r: GuestRange, stamp: u64) -> Option<Vec<(u64, u64)>> {
            self.w.newer_pieces(r.base, r.base + r.len, stamp)
        }
    }
    assert!(crate::gpu::native_frame::gpudetile::available() && crate::gpu::native_frame::gpudetile::tile_available());
    let layout = layout_of(27, guest, w, h, 1, 2);
    let ss = layout.slice_size;
    let (wb, pb) = (A, A + ss);
    let total = 3 * ss;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
    let abuf = if device_local { c.device_buffer(total + 64, usage).unwrap().0 } else { c.host_buffer(total + 64, usage).unwrap().0 };
    let make_image = || {
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(fmt)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(2)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { c.device.create_image(&ci, None) }.unwrap();
        let memory = c.alloc(unsafe { c.device.get_image_memory_requirements(image) }, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap();
        unsafe { c.device.bind_image_memory(image, memory, 0) }.unwrap();
        (image, memory)
    };
    let (wi, wm) = make_image();
    let (pi, pm) = make_image();
    let written = Arc::new(Written::default());
    let mut rec = VkRecorder::new(vec![(abuf, A, total + 64)], written.clone()).unwrap();
    let dev = Dev { buf: abuf, w: written, total };
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::default());
    for (base, image, memory) in [(wb, wi, wm), (pb, pi, pm)] {
        let mut e = entry(base, layout.clone(), fmt, Made::Texture, 1, 2);
        e.image = image;
        e.memory = memory;
        e.width = w;
        e.height = h;
        s.surf_insert(base, e);
        s.link_overlaps(base);
    }
    s.contents.ledger.record_levels(pb, 0, 0, (0, 2));
    let pool = unsafe { c.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None) }.unwrap();
    let mut sink = Sink;
    let (mut gpu, mut cpu) = (Vec::new(), Vec::new());
    for round in 0..6 {
        s.mark_written_levels(wb, 0, 0, (0, 2));
        assert_eq!(s.refills.refill.alias_counts[0] as usize, round + 1, "the handoff owes P's cell (0, 0) in round {round}");
        let cmd = rec.cmd();
        unsafe {
            c.device.cmd_reset_query_pool(cmd, pool, 0, 2);
            c.device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::ALL_COMMANDS, pool, 0);
        }
        let t0 = std::time::Instant::now();
        s.refill_view(&mut Io { arena: &dev, rec: &mut rec, holes: &mut sink }, pb, (0, 0), (0, 1)).unwrap_or_else(|e| panic!("round {round}: {e}"));
        cpu.push(t0.elapsed().as_secs_f64() * 1e6);
        let cmd = rec.cmd();
        unsafe { c.device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::ALL_COMMANDS, pool, 1) };
        rec.submit_wait().unwrap();
        // The batch is done: the staging buffers go back to the list (what the frame's fence does in the engine).
        s.release_staging();
        let mut t = [0u64; 2];
        unsafe { c.device.get_query_pool_results(pool, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.unwrap();
        gpu.push((t[1] - t[0]) as f64 * f64::from(c.limits.timestamp_period) / 1000.0);
        assert!(!s.refill_view_owed(pb, (0, 0), (0, 1)), "round {round}: the cell is served");
    }
    s.active.surfaces.clear();
    unsafe {
        c.wait_idle();
        c.device.destroy_query_pool(pool, None);
        bindless::destroy_owned_image(&c.device, wi);
        bindless::destroy_owned_image(&c.device, pi);
        c.device.free_memory(wm, None);
        c.device.free_memory(pm, None);
    }
    (ss / (1 << 20), gpu, cpu)
}
