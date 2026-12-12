//! `images/alias/handoff.rs`: a write of one surface over bytes another held image covers is owed to the other image from the writer's
//! bytes (the PC way, R18 steps 2 to 4), not left unproven. The plan is pure (no device); the write-back and the detile are the existing
//! `sync_to_arena_of` and `refill_run`, checked on the device elsewhere.

use super::*;
use super::refill::{Arn, entry, layout_of};
use crate::gpu::native_frame::images::refill as owed;
use ash::vk::Handle;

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

/// The writer: three layers of RGBA8 at `A`. The partner: eight layers of the same shape at `A` plus one slice, so the writer's layers 1 and 2
/// lie on the partner's layers 0 and 1. The partner's every layer has a recorded write; the device offers `caps`.
fn pair(caps: TransferCaps) -> (NativeImages, u64, u64, u64) {
    let ss = rgba(128).slice_size;
    let (w, p) = (A, A + ss);
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(caps);
    s.surf_insert(w, entry(w, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 3));
    s.surf_insert(p, entry(p, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 8));
    s.link_overlaps(w);
    s.link_overlaps(p);
    s.contents.ledger.record_levels(p, 0, 0, (0, 8));
    (s, w, p, ss)
}

fn marked(s: &NativeImages, base: u64) -> Vec<(u32, u32)> {
    s.refills.refill.record(base).map(|r| r.cells().iter().copied().collect()).unwrap_or_default()
}

fn unproven(s: &NativeImages, base: u64, layer: u32) -> Option<(&'static str, u32)> {
    s.unproven_contents(base, 0, 0, (layer, 1))
}

fn plan(s: &NativeImages, arena: &Arn, base: u64, layers: (u32, u32), caps: TransferCaps) -> Result<Option<owed::Plan>, &'static str> {
    s.refill_plan(arena, base, (0, 0), layers, caps, &|| true)
}

#[test]
fn colour_colour_partial_overlap_is_owed_not_unproven() {
    let (mut s, w, p, ss) = pair(TransferCaps::default());
    let epoch = s.refills.refill.epoch;
    s.mark_written_levels(w, 0, 0, (0, 3));
    // The writer's layers 1 and 2 are the partner's layers 0 and 1: exactly those cells are owed, with the spans exact, and nothing else.
    assert_eq!(marked(&s, p), vec![(0, 0), (0, 1)]);
    assert_eq!(s.refills.refill.record(p).unwrap().alias(), &[(p, p + 2 * ss, w)]);
    assert_eq!(s.refills.refill.epoch, epoch + 1, "an open draw group ends at its next joining draw");
    assert_eq!(s.refills.refill.alias_counts, [2, 0, 0]);
    // The partner keeps its proof: no alias hole, no pending name, no dropped row.
    let e = &s.active.surfaces[&p];
    assert!(e.alias_holes.is_empty() && e.pending.is_empty() && !e.created_holes);
    for y in 0..8 {
        assert_eq!(unproven(&s, p, y), None, "layer {y}");
    }
    assert!(s.contents.ledger.recorded.contains(&(p, 0, 0)));
    // The write is the newest home of the bytes in the homes table, as before.
    assert!(s.contents.ledger.homes.pieces(p, p + 2 * ss).iter().all(|h| matches!(h.2, Home::Cell { base, .. } if base == w)));
    // The counts line names the handoff only when there was one.
    assert!(s.refills.refill.line().contains("alias handoffs: 2 cells owed, 0 served from the writer's bytes, 0 kept as unproven"));
    done(s);
}

#[test]
fn refill_plan_syncs_the_writer_then_refills() {
    let caps = TransferCaps::default();
    let (mut s, w, p, ss) = pair(caps);
    let a = Arn::new(A, 12 * ss as usize);
    // The arena holds newer bytes of the partner's layers than the partner's own write (a device write over them), so without a writer
    // there is nothing to sync.
    a.record_device_write(range(p, p + 2 * ss));
    s.contents.ledger.record_levels(w, 0, 0, (0, 3));
    ImageStore::memory_written(&mut s, range(p, p + 2 * ss));
    let control = plan(&s, &a, p, (0, 8), caps).unwrap().unwrap();
    assert!(control.sync.is_empty(), "the arena's bytes are the newest: {:?}", control.sync);
    done(s);
    // The same cells owed the writer's bytes: the layers are synced first (the writer's layers are written back by that sync), then refilled.
    let (mut s, w, p, ss) = pair(caps);
    a.record_device_write(range(p, p + 2 * ss));
    s.mark_written_levels(w, 0, 0, (0, 3));
    let planned = plan(&s, &a, p, (0, 8), caps).unwrap().unwrap();
    assert_eq!(planned.cells.iter().map(|c| (c.level, c.layer)).collect::<Vec<_>>(), vec![(0, 0), (0, 1)]);
    assert_eq!(planned.sync, vec![range(p, p + ss), range(p + ss, p + 2 * ss)]);
    assert!(planned.cells.iter().all(|c| c.route == owed::Route::Device));
    // The sync of the refill writes back only what the partner is owed of the writer, and the partner's own layer less those bytes:
    // no byte has two images writing it back.
    s.refills.refill.sync_for = Some(p);
    // The writer's layer 0 is on no cell of the partner's: none of it. Its layers 1 and 2 are the partner's layers 0 and 1: all of them.
    assert_eq!(s.alias_spans_into(w, range(w, w + ss), Vec::new()), vec![(w, w + ss)]);
    assert_eq!(s.alias_spans_into(w, range(w + ss, w + 2 * ss), Vec::new()), Vec::<(u64, u64)>::new());
    // The partner's own layers 0 and 1 are all the writer's; its layer 2 is its own.
    assert_eq!(s.alias_spans_into(p, range(p, p + ss), Vec::new()), vec![(p, p + ss)]);
    assert_eq!(s.alias_spans_into(p, range(p + 2 * ss, p + 3 * ss), Vec::new()), Vec::<(u64, u64)>::new());
    s.refills.refill.sync_for = None;
    // Any other sync (a buffer reader): the partner never writes back the bytes it is owed, and the writer is whole.
    assert_eq!(s.alias_spans_into(p, range(p, p + ss), Vec::new()), vec![(p, p + ss)]);
    assert_eq!(s.alias_spans_into(w, range(w + ss, w + 2 * ss), Vec::new()), Vec::<(u64, u64)>::new());
    // The buffer writes newer than an image's own are kept and merged with the owed spans.
    assert_eq!(s.alias_spans_into(p, range(p, p + ss), vec![(p + 8, p + 16)]), vec![(p, p + ss)]);
    assert_eq!(s.alias_spans_into(p, range(p + 2 * ss, p + 3 * ss), vec![(p + 2 * ss + 8, p + 2 * ss + 16)]), vec![(p + 2 * ss + 8, p + 2 * ss + 16)]);
    done(s);
}

#[test]
fn colour_to_depth_follows_the_device_report() {
    // A colour writer of 32-bit float texels over a 32-bit float depth partner: Vulkan makes values outside [0, 1] poison without
    // VK_EXT_depth_range_unrestricted, so a device that does not report it keeps today's mark; one that does is owed the bytes.
    let layout = layout_of(27, 56, 128, 128, 1, 1);
    let ss = layout.slice_size;
    for (reported, owed_bytes) in [(true, true), (false, false)] {
        let (w, p) = (A, A + ss);
        let mut s = NativeImages::new();
        s.refills.transfer_caps = Some(TransferCaps::of_device(reported));
        s.surf_insert(w, entry(w, layout.clone(), vk::Format::R32_SFLOAT, Made::Color, 1, 2));
        s.surf_insert(p, entry(p, layout.clone(), vk::Format::D32_SFLOAT, Made::Depth, 1, 2));
        s.link_overlaps(w);
        s.link_overlaps(p);
        s.contents.ledger.record_levels(p, 0, 0, (0, 2));
        s.mark_written_levels(w, 0, 0, (0, 2));
        assert_eq!(marked(&s, p), if owed_bytes { vec![(0, 0)] } else { vec![] }, "reported {reported}");
        assert_eq!(s.active.surfaces[&p].alias_holes.is_empty(), owed_bytes, "reported {reported}");
        assert_eq!(unproven(&s, p, 0).is_none(), owed_bytes, "reported {reported}");
        done(s);
    }
    // 16-bit unorm depth lies in [0, 1] whatever the bits: owed with either report.
    let layout = layout_of(27, 14, 128, 128, 1, 1);
    let ss = layout.slice_size;
    for reported in [true, false] {
        let (w, p) = (A, A + ss);
        let mut s = NativeImages::new();
        s.refills.transfer_caps = Some(TransferCaps::of_device(reported));
        s.surf_insert(w, entry(w, layout.clone(), vk::Format::R16_UNORM, Made::Color, 1, 2));
        s.surf_insert(p, entry(p, layout.clone(), vk::Format::D16_UNORM, Made::Depth, 1, 2));
        s.link_overlaps(w);
        s.link_overlaps(p);
        s.contents.ledger.record_levels(p, 0, 0, (0, 2));
        s.mark_written_levels(w, 0, 0, (0, 2));
        assert_eq!(marked(&s, p), vec![(0, 0)], "reported {reported}");
        assert!(s.active.surfaces[&p].alias_holes.is_empty());
        done(s);
    }
}

#[test]
fn depth_writer_gives_its_depth_plane() {
    // A 32-bit float depth image's whole write over a 32-bit float colour partner.
    let layout = layout_of(27, 56, 128, 128, 1, 1);
    let ss = layout.slice_size;
    let (w, p) = (A, A + ss);
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::of_device(false));
    s.surf_insert(w, entry(w, layout.clone(), vk::Format::D32_SFLOAT, Made::Depth, 1, 2));
    s.surf_insert(p, entry(p, layout.clone(), vk::Format::R32_SFLOAT, Made::Color, 1, 2));
    s.link_overlaps(w);
    s.link_overlaps(p);
    s.contents.ledger.record_levels(p, 0, 0, (0, 2));
    s.mark_written_levels(w, 0, 0, (0, 2));
    assert_eq!(marked(&s, p), vec![(0, 0)], "a colour partner needs no depth range report");
    assert_eq!(s.refills.refill.record(p).unwrap().alias(), &[(p, p + ss, w)]);
    assert!(s.active.surfaces[&p].alias_holes.is_empty());
    done(s);
}

#[test]
fn partial_64k_block() {
    // The partner starts 0x8000 into the writer's block: the writer's layer reaches only the second half of the partner's first layer.
    let ss = rgba(128).slice_size;
    let (w, p) = (A, A + ss / 2);
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::default());
    s.surf_insert(w, entry(w, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 1));
    s.surf_insert(p, entry(p, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 4));
    s.link_overlaps(w);
    s.link_overlaps(p);
    s.contents.ledger.record_levels(p, 0, 0, (0, 4));
    s.mark_written_levels(w, 0, 0, (0, 1));
    assert_eq!(marked(&s, p), vec![(0, 0)]);
    assert_eq!(s.refills.refill.record(p).unwrap().alias(), &[(p, w + ss, w)], "byte exact: the writer's bytes that lie in the partner");
    // The first half of the partner's layer 0 is the partner's own: the sync of the refill leaves the writer's bytes out of it.
    s.refills.refill.sync_for = Some(p);
    assert_eq!(s.alias_spans_into(p, range(p, p + ss), Vec::new()), vec![(p, w + ss)]);
    s.refills.refill.sync_for = None;
    done(s);
}

#[test]
fn stencil_plane_write_is_unchanged() {
    // A write of a depth image's stencil plane (its T# base is not the depth image's own) is the unknown extent: the surfaces over the
    // plane's bytes keep today's mark. (The HTILE and stencil bytes a depth write reaches stay `alias_depth_dependencies`', unchanged.)
    let layout = layout_of(27, 56, 128, 128, 1, 1);
    let ss = layout.slice_size;
    // (The partner lies half a slice into the plane, not at its base: a write through the plane's base is recorded under that base.)
    let (w, plane, p) = (A, A + 0x100_0000, A + 0x100_0000 + ss / 2);
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::of_device(true));
    let mut depth = entry(w, layout.clone(), vk::Format::D32_SFLOAT, Made::Depth, 1, 1);
    depth.stencil = Some((plane, ss));
    s.surf_insert(w, depth);
    s.surf_insert(p, entry(p, layout.clone(), vk::Format::R32_SFLOAT, Made::Color, 1, 1));
    s.depth_bindings.stencil_of.insert(plane, w);
    s.link_overlaps(w);
    s.link_overlaps(p);
    s.contents.ledger.record_levels(p, 0, 0, (0, 1));
    s.mark_written_levels(plane, 0, 0, (0, 1));
    assert!(s.refills.refill.record(p).is_none());
    assert_eq!(unproven(&s, p, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
    done(s);
}

#[test]
fn unknown_layout_partner_refused_writer_and_part_cell_writes_are_unchanged() {
    // A partner whose cells the layout does not give (no layer stride): the whole mark, as today.
    let (mut s, w, p, _) = pair(TransferCaps::default());
    s.active.surfaces.get_mut(&p).unwrap().slice = None;
    s.mark_written_levels(w, 0, 0, (0, 3));
    assert!(s.refills.refill.record(p).is_none());
    assert!(s.active.surfaces[&p].created_holes);
    assert_eq!(s.refills.refill.alias_layout_refused, 1, "ALIAS-10: counted by name");
    assert!(s.refills.refill.line().contains("alias_partner_layout_refused: 1"));
    done(s);
    // A partner whose layout is refused by detile (no map from the guest's bytes to its texels): the same mark, the same count.
    let (mut s, w, p, _) = pair(TransferCaps::default());
    s.active.surfaces.get_mut(&p).unwrap().layout = Err(crate::gpu::native_frame::detile::Refusal::SwizzleModeNotOnChip);
    s.mark_written_levels(w, 0, 0, (0, 3));
    assert!(s.refills.refill.record(p).is_none());
    assert_eq!(s.refills.refill.alias_layout_refused, 1);
    done(s);
    // A writer that did not run (refused): the cells are unproven by the cascade, nothing is owed.
    let (mut s, w, p, ss) = pair(TransferCaps::default());
    s.refused_write_levels(w, 0, 0, (0, 3));
    assert!(s.refills.refill.record(p).is_none());
    assert_eq!(unproven(&s, p, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
    assert_eq!(unproven(&s, p, 1), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
    assert_eq!(unproven(&s, p, 2), None, "{ss:#x}: a layer the write did not reach");
    done(s);
    // A write of part of a cell over a writer cell no proof holds (a created hole) keeps today's mark: ALIAS-11 owes the cell whole only
    // when the cell held the memory's newest bytes before the write (`partial.rs`).
    let (mut s, w, p, _) = pair(TransferCaps::default());
    s.active.surfaces.get_mut(&w).unwrap().created_holes = true;
    s.mark_written_cover(w, 0, 0, (0, 3), Must::Nothing);
    assert!(s.refills.refill.record(p).is_none());
    assert_eq!(unproven(&s, p, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
    assert_eq!(s.refills.refill.alias_part_unproven, 1);
    assert!(s.refills.refill.line().contains("alias_part_write_over_unproven: 1"));
    done(s);
}

#[test]
fn part_cell_and_unknown_extent_writes_are_owed_when_the_writer_cell_holds_the_memory() {
    // ALIAS-11, every Must that is not Whole: the partner is owed the writer's whole cells (the writer's layers 1 and 2 are the partner's
    // layers 0 and 1), exactly as a whole write owes them, and keeps its proof.
    for must in [Must::Nothing, Must::Rect { rect: (0, 0, 8, 8), extent: (128, 128) }] {
        let (mut s, w, p, ss) = pair(TransferCaps::default());
        s.mark_written_cover(w, 0, 0, (0, 3), must);
        assert_eq!(marked(&s, p), vec![(0, 0), (0, 1)], "{must:?}");
        assert_eq!(s.refills.refill.record(p).unwrap().alias(), &[(p, p + 2 * ss, w)], "{must:?}");
        assert_eq!(s.refills.refill.alias_counts, [2, 0, 0]);
        assert_eq!(s.refills.refill.alias_part_unproven, 0);
        assert!(s.active.surfaces[&p].alias_holes.is_empty() && !s.active.surfaces[&p].created_holes);
        assert_eq!(unproven(&s, p, 0), None);
        assert_eq!(unproven(&s, p, 1), None);
        done(s);
    }
    // A write that names no level (`mark_written`): the whole surface is its extent, handled as a write of part of its cells.
    let (mut s, w, p, ss) = pair(TransferCaps::default());
    ImageStore::mark_written(&mut s, w);
    assert_eq!(marked(&s, p), vec![(0, 0), (0, 1)]);
    assert_eq!(s.refills.refill.record(p).unwrap().alias(), &[(p, p + 2 * ss, w)]);
    assert!(!s.active.surfaces[&p].created_holes);
    done(s);
    // One cell of the extent that held nothing proven keeps today's mark for the whole write: layer 0 of the writer was refused, and it is
    // not on the partner, but the write names it.
    let (mut s, w, p, _) = pair(TransferCaps::default());
    s.refused_write_levels(w, 0, 0, (0, 1));
    s.mark_written_cover(w, 0, 0, (0, 3), Must::Nothing);
    assert!(s.refills.refill.record(p).is_none());
    assert_eq!(unproven(&s, p, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
    assert_eq!(s.refills.refill.alias_part_unproven, 1);
    done(s);
    // A write that reaches a cell the writer is itself owed (the refill before it did not run) is given up as today.
    let (mut s, w, p, _) = pair(TransferCaps::default());
    s.mark_written_levels(p, 0, 0, (0, 2));
    assert_eq!(marked(&s, w).len(), 2);
    s.mark_written_cover(w, 0, 0, (0, 3), Must::Nothing);
    assert_eq!(unproven(&s, w, 1), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
    done(s);
}

#[test]
fn a_write_of_more_cells_than_the_homes_limit_is_owed_too() {
    // ALIAS-11: 300 layers is past `CELL_LIMIT`; the handoff still gets every cell's span (the homes table gets the merged ones).
    let ss = rgba(128).slice_size;
    let (w, p) = (A, A + ss);
    for must in [Must::Whole, Must::Nothing] {
        let mut s = NativeImages::new();
        s.refills.transfer_caps = Some(TransferCaps::default());
        s.surf_insert(w, entry(w, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 300));
        s.surf_insert(p, entry(p, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 300));
        s.link_overlaps(w);
        s.link_overlaps(p);
        s.contents.ledger.record_levels(p, 0, 0, (0, 300));
        s.mark_written_cover(w, 0, 0, (0, 300), must);
        assert_eq!(marked(&s, p).len(), 299, "{must:?}");
        assert_eq!(s.refills.refill.record(p).unwrap().alias(), &[(p, p + 299 * ss, w)], "{must:?}");
        assert!(s.active.surfaces[&p].alias_holes.is_empty());
        assert!(s.contents.ledger.homes.pieces(p, p + 299 * ss).iter().all(|h| matches!(h.2, Home::Surface { base } if base == w)));
        done(s);
    }
}

#[test]
fn msaa_without_kernels_partner_unchanged() {
    for edit in [
        // A multisampled partner of a device without the kernels (`TransferCaps::default()`): today's mark (ALIAS-12M: with them it is owed).
        (|e: &mut Entry| e.samples = 4) as fn(&mut Entry),
        // (A repacked 10_10_10_2 partner is owed, ALIAS-12R: `repacked_partner_and_writer_are_owed_both_ways`.)
    ] {
        let (mut s, w, p, _) = pair(TransferCaps::default());
        edit(s.active.surfaces.get_mut(&p).unwrap());
        s.mark_written_levels(w, 0, 0, (0, 3));
        assert!(s.refills.refill.record(p).is_none(), "the partner keeps today's mark");
        done(s);
    }
}

/// The compressed forms of a partner: DCC (`dcc`), the frame-start metadata hole (`metadata`) and both.
const COMPRESSED: [(&str, fn(&mut Entry)); 3] = [
    ("dcc", |e: &mut Entry| e.dcc = true),
    ("metadata", |e: &mut Entry| e.metadata = true),
    ("both", |e: &mut Entry| { e.dcc = true; e.metadata = true; }),
];

#[test]
fn compressed_partner_is_owed_the_writers_plain_cells() {
    // ALIAS-12: the engine keeps no compression, so a compressed partner is owed the writer's plain bytes, exactly as a plain one is, when
    // every cell it is owed is owed by the alias debt alone. The plan is then served (sync and detile), not refused by compression.
    let caps = TransferCaps::default();
    for (what, edit) in COMPRESSED {
        let (mut s, w, p, ss) = pair(caps);
        edit(s.active.surfaces.get_mut(&p).unwrap());
        s.mark_written_levels(w, 0, 0, (0, 3));
        assert_eq!(marked(&s, p), vec![(0, 0), (0, 1)], "{what}");
        let rec = s.refills.refill.record(p).unwrap();
        assert_eq!(rec.alias_only().iter().copied().collect::<Vec<_>>(), vec![(0, 0), (0, 1)], "{what}: owed by the debt alone");
        assert_eq!(rec.alias(), &[(p, p + 2 * ss, w)], "{what}");
        assert_eq!(s.refills.refill.alias_compressed_plain, 2, "{what}");
        assert!(s.refills.refill.line().contains("alias_compressed_partner_as_plain: 2"), "{what}");
        let a = Arn::new(A, 12 * ss as usize);
        let planned = plan(&s, &a, p, (0, 8), caps).unwrap_or_else(|e| panic!("{what}: {e}")).unwrap();
        assert_eq!(planned.cells.iter().map(|c| (c.level, c.layer)).collect::<Vec<_>>(), vec![(0, 0), (0, 1)], "{what}");
        done(s);
    }
    // A plain partner is counted nowhere.
    let (mut s, w, _, _) = pair(caps);
    s.mark_written_levels(w, 0, 0, (0, 3));
    assert_eq!(s.refills.refill.alias_compressed_plain, 0);
    done(s);
    // A 16-bit depth image: a compressed (HTILE) depth partner is owed the same, or keeps today's mark by the depth plane's own refusal.
    let layout = layout_of(27, 14, 128, 128, 1, 1);
    let ss = layout.slice_size;
    for reported in [true, false] {
        let (w, p) = (A, A + ss);
        let mut s = NativeImages::new();
        s.refills.transfer_caps = Some(TransferCaps::of_device(reported));
        s.surf_insert(w, entry(w, layout.clone(), vk::Format::R16_UNORM, Made::Color, 1, 2));
        s.surf_insert(p, entry(p, layout.clone(), vk::Format::D16_UNORM, Made::Depth, 1, 2));
        s.active.surfaces.get_mut(&p).unwrap().dcc = true;
        s.link_overlaps(w);
        s.link_overlaps(p);
        s.contents.ledger.record_levels(p, 0, 0, (0, 2));
        s.mark_written_levels(w, 0, 0, (0, 2));
        assert_eq!(marked(&s, p), vec![(0, 0)], "reported {reported}");
        assert_eq!(s.refills.refill.alias_compressed_plain, 1, "reported {reported}");
        done(s);
    }
}

#[test]
fn compressed_partner_with_a_buffer_owed_cell_keeps_todays_mark() {
    // A cell the arena also owes from a buffer write may hold compressed words: it is not owed the writer's bytes, today's mark stays and the
    // refill refuses by compression, by name.
    let caps = TransferCaps::default();
    for (what, edit) in COMPRESSED {
        let (mut s, w, p, ss) = pair(caps);
        edit(s.active.surfaces.get_mut(&p).unwrap());
        let a = Arn::new(A, 12 * ss as usize);
        ImageStore::memory_written(&mut s, range(p, p + ss));
        assert!(s.refills.refill.record(p).unwrap().alias_only().is_empty(), "{what}");
        s.mark_written_levels(w, 0, 0, (0, 3));
        assert_eq!(s.refills.refill.alias_counts, [0; 3], "{what}: no debt");
        assert_eq!(s.refills.refill.alias_compressed_plain, 0, "{what}");
        assert_eq!(unproven(&s, p, 0).map(|u| u.0), Some(hole::IMAGE_CONTENTS_UNPROVEN), "{what}");
        assert_eq!(plan(&s, &a, p, (0, 8), caps).err(), Some(name::IMAGE_GUEST_BYTES_COMPRESSED), "{what}");
        done(s);
    }
}

#[test]
fn a_buffer_write_after_the_debt_refuses_by_compression() {
    // The debt was owed by the alias alone; a buffer write then marks one cell: its bytes may be compressed words, so the plan is refused.
    let caps = TransferCaps::default();
    let (mut s, w, p, ss) = pair(caps);
    s.active.surfaces.get_mut(&p).unwrap().dcc = true;
    let a = Arn::new(A, 12 * ss as usize);
    s.mark_written_levels(w, 0, 0, (0, 3));
    assert!(plan(&s, &a, p, (0, 8), caps).unwrap().is_some());
    ImageStore::memory_written(&mut s, range(p, p + ss));
    assert_eq!(s.refills.refill.record(p).unwrap().alias_only().iter().copied().collect::<Vec<_>>(), vec![(0, 1)]);
    assert_eq!(plan(&s, &a, p, (0, 8), caps).err(), Some(name::IMAGE_GUEST_BYTES_COMPRESSED));
    // The view of the cell that is still owed by the alias alone is served.
    assert!(plan(&s, &a, p, (1, 1), caps).unwrap().is_some());
    done(s);
}

#[test]
fn device_value_partner_is_owed_its_resident_cells_only() {
    // ALIAS-12, a sparse partner: the writer's layers 1 and 2 lie on the partner's layers 0 and 1. A non-resident layer keeps the device's
    // value (nothing owed, nothing marked); a resident one is owed, over its own bytes only.
    for (runs, cells, layers) in [
        (vec![(0u32, 1u32)], vec![(0u32, 1u32)], Some((1u64, 2u64))),
        (vec![(1, 2)], vec![(0, 0)], Some((0, 1))),
        (vec![(5, 7)], vec![(0, 0), (0, 1)], Some((0, 2))),
        (vec![(0, 2)], vec![], None),
    ] {
        let (mut s, w, p, ss) = pair(TransferCaps::default());
        s.active.surfaces.get_mut(&p).unwrap().device_value = runs.clone();
        s.mark_written_levels(w, 0, 0, (0, 3));
        assert_eq!(marked(&s, p), cells, "{runs:?}");
        match layers {
            Some((a, z)) => assert_eq!(s.refills.refill.record(p).unwrap().alias(), &[(p + a * ss, p + z * ss, w)], "{runs:?}"),
            None => assert!(s.refills.refill.record(p).is_none(), "{runs:?}"),
        }
        assert!(s.active.surfaces[&p].alias_holes.is_empty(), "{runs:?}");
        for y in 0..2 {
            assert_eq!(unproven(&s, p, y), None, "{runs:?} layer {y}");
        }
        done(s);
    }
}

#[test]
fn source_left_falls_back_to_marks() {
    let (mut s, w, p, _) = pair(TransferCaps::default());
    s.mark_written_levels(w, 0, 0, (0, 3));
    assert_eq!(marked(&s, p), vec![(0, 0), (0, 1)]);
    // The writer's image leaves the store: the arena never got its bytes, so the cells are unproven as before and owed nothing.
    let old = s.surf_remove(&w);
    assert!(old.is_some());
    assert!(s.refills.refill.record(p).is_none());
    assert_eq!(unproven(&s, p, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
    assert_eq!(unproven(&s, p, 1), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
    assert_eq!(unproven(&s, p, 2), None);
    assert_eq!(s.refills.refill.alias_counts, [2, 0, 2]);
    done(s);
    // Replaced by another image: the same.
    let (mut s, w, p, _) = pair(TransferCaps::default());
    s.mark_written_levels(w, 0, 0, (0, 3));
    let mut other = entry(w, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 3);
    other.image = ash::vk::Handle::from_raw(9);
    s.surf_insert(w, other);
    assert!(s.refills.refill.record(p).is_none());
    assert_eq!(unproven(&s, p, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
    s.active.surfaces.clear();
}

#[test]
fn partial_own_write_before_refill_falls_back_and_a_whole_clear_drops_the_debt() {
    // The partner is written without the refill first: its cells over the owed bytes keep today's mark.
    let (mut s, w, p, _) = pair(TransferCaps::default());
    s.mark_written_levels(w, 0, 0, (0, 3));
    s.mark_written_cover(p, 0, 0, (0, 1), Must::Rect { rect: (0, 0, 8, 8), extent: (128, 128) });
    assert_eq!(marked(&s, p), vec![(0, 1)], "layer 0 was written: its debt is given up");
    assert_eq!(unproven(&s, p, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
    assert_eq!(unproven(&s, p, 1), None);
    done(s);
    // A whole clear of the cells overwrote every byte: nothing is owed them, and they are proven by their own write.
    let (mut s, w, p, ss) = pair(TransferCaps::default());
    s.mark_written_levels(w, 0, 0, (0, 3));
    s.mark_written_levels(p, 0, 0, (0, 2));
    assert!(s.refills.refill.record(p).is_none(), "the partner owes nothing and is proven by its own write");
    assert_eq!(unproven(&s, p, 0), None);
    assert_eq!(unproven(&s, p, 1), None);
    // (The partner's write is itself a write over the first writer's layers 1 and 2: those are owed its bytes now.)
    assert_eq!(marked(&s, w), vec![(0, 1), (0, 2)]);
    assert_eq!(s.refills.refill.record(w).unwrap().alias(), &[(p, p + 2 * ss, p)]);
    done(s);
}

#[test]
fn repeat_write_after_refill_owes_again() {
    // A refill that served the cells forgets the last image write, so the same write again is a write again (`refill_run`).
    let (mut s, w, p, ss) = pair(TransferCaps::default());
    let key = (s.canon(w), Some((0, 0, (0, 3))));
    s.mark_written_levels(w, 0, 0, (0, 3));
    assert!(s.contents.ledger.homes.is_repeat(key));
    s.contents.ledger.homes.forget_last();
    assert!(!s.contents.ledger.homes.is_repeat(key));
    // The record's spans: the served cells' bytes go, the others stay; a later write of other bytes takes them from the first.
    let rec = s.refills.refill.stale.get_mut(&p).unwrap();
    rec.alias_subtract(p, p + ss);
    assert_eq!(rec.alias, vec![(p + ss, p + 2 * ss, w)]);
    rec.alias_put(p + ss / 2, p + 3 * ss, w + 1);
    assert_eq!(rec.alias, vec![(p + ss / 2, p + 3 * ss, w + 1)]);
    s.mark_written_levels(w, 0, 0, (0, 3));
    assert_eq!(marked(&s, p), vec![(0, 0), (0, 1)]);
    done(s);
}

#[test]
fn no_shared_memory_changes_nothing() {
    // Two surfaces that share no bytes: the write is a write of one surface, nothing is owed, nothing is marked.
    let ss = rgba(128).slice_size;
    let (w, p) = (A, A + 8 * ss);
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::default());
    s.surf_insert(w, entry(w, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 3));
    s.surf_insert(p, entry(p, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 8));
    s.link_overlaps(w);
    s.link_overlaps(p);
    s.contents.ledger.record_levels(p, 0, 0, (0, 8));
    s.mark_written_levels(w, 0, 0, (0, 3));
    assert!(s.refills.refill.is_idle());
    assert_eq!(s.refills.refill.counts, [0; 5]);
    assert_eq!(s.refills.refill.alias_counts, [0; 3]);
    assert_eq!(s.refills.refill.epoch, 0);
    assert!(!s.refills.refill.line().contains("alias"));
    assert!(s.active.surfaces[&p].alias_holes.is_empty() && !s.active.surfaces[&p].created_holes);
    assert_eq!(unproven(&s, p, 0), None);
    done(s);
}

/// Cost of one handoff of a 72-layer writer over an 80-layer partner (CPU only; run with `--ignored --nocapture`).
#[test]
#[ignore]
fn the_handoff_path_costs() {
    let ss = rgba(128).slice_size;
    let (w, p) = (A, A + 4 * ss);
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::default());
    s.surf_insert(w, entry(w, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 72));
    s.surf_insert(p, entry(p, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 80));
    s.link_overlaps(w);
    s.link_overlaps(p);
    let spans: Vec<(u64, u64)> = (0..72).map(|y| (w + y * ss, w + (y + 1) * ss)).collect();
    let n = 2000;
    let t = std::time::Instant::now();
    for _ in 0..n {
        assert!(s.alias_handoff(w, p, &spans).is_some_and(|rest| rest.is_empty()));
    }
    let per = t.elapsed() / n;
    eprintln!("alias_handoff, 72 cells over 80 layers: {per:?} a call");
    done(s);
}
