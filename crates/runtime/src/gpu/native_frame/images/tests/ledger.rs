use super::*;

const PYRAMID: u64 = 0x11_027a_0000;
const DEPTH: u64 = 0x11_0259_0000;

/// The surface was made from the hole pattern (nothing saved proves a level), as the Hi-Z pyramid is.
fn unproven(l: &WriteLedger, base: u64, lo: u32, hi: u32) -> Option<(&'static str, u32)> {
    l.unproven(base, lo, hi, (0, 1), true, false)
}

/// The chain written level by level, as the producer dispatches record it (each wrote its own level).
fn produced(l: &mut WriteLedger, upto: u32) {
    for k in 0..=upto {
        l.record_levels(PYRAMID, k, k, (0, 1));
    }
}

#[test]
fn a_nine_level_chain_written_level_by_level_is_proven_whatever_wrote_it() {
    let mut l = WriteLedger::default();
    l.record_levels(DEPTH, 0, 0, (0, 1));
    produced(&mut l, 8);
    assert_eq!(unproven(&l, PYRAMID, 0, 8), None);
    assert_eq!(unproven(&l, PYRAMID, 3, 5), None);
    assert_eq!(unproven(&l, DEPTH, 0, 0), None);
}

#[test]
fn a_level_nothing_wrote_refuses_at_that_level_by_the_name_of_the_hole() {
    let mut l = WriteLedger::default();
    produced(&mut l, 0);
    assert_eq!(unproven(&l, PYRAMID, 0, 0), None);
    assert_eq!(unproven(&l, PYRAMID, 0, 8), Some((hole::IMAGE_CONTENTS_UNPROVEN, 1)));
    // Nothing recorded at all: level 0.
    assert_eq!(unproven(&WriteLedger::default(), PYRAMID, 0, 8), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
    // One level past the chain was never written.
    let mut m = WriteLedger::default();
    produced(&mut m, 8);
    assert_eq!(unproven(&m, PYRAMID, 0, 9), Some((hole::IMAGE_CONTENTS_UNPROVEN, 9)));
}

#[test]
fn a_refused_writer_of_one_level_refuses_with_that_level() {
    let mut l = WriteLedger::default();
    produced(&mut l, 8);
    // A skipped dispatch that would have written level 4 after the recorded one: that level is not what ran left.
    l.refuse_levels(PYRAMID, 4, 4, (0, 1));
    assert_eq!(unproven(&l, PYRAMID, 0, 8), Some((hole::READ_BEFORE_WRITE, 4)));
    assert_eq!(unproven(&l, PYRAMID, 0, 3), None);
    assert_eq!(unproven(&l, PYRAMID, 5, 8), None);
    // A refused writer and no writer that ran: the same name, at the level.
    let mut m = WriteLedger::default();
    produced(&mut m, 3);
    m.refuse_levels(PYRAMID, 4, 4, (0, 1));
    assert_eq!(unproven(&m, PYRAMID, 0, 8), Some((hole::READ_BEFORE_WRITE, 4)));
    // A command that ran writes the level after it: what ran left is what is there.
    m.record_levels(PYRAMID, 4, 4, (0, 1));
    assert_eq!(unproven(&m, PYRAMID, 0, 4), None);
}

/// Where it must change nothing: a surface the save proves (no holes at its creation, not carried incomplete) is read
/// with nothing recorded, and its own refused writer still names it; the surface-wide answers are "any level".
#[test]
fn a_surface_the_save_proves_is_read_and_the_surface_wide_answers_are_any_level() {
    let l = WriteLedger::default();
    assert_eq!(l.unproven(PYRAMID, 0, 8, (0, 1), false, false), None);
    assert_eq!(l.unproven(PYRAMID, 0, 8, (0, 1), false, true), Some((name::CARRY_INCOMPLETE, 0)));
    let mut r = WriteLedger::default();
    r.refuse_levels(PYRAMID, 2, 2, (0, 1));
    assert_eq!(r.unproven(PYRAMID, 0, 8, (0, 1), false, false), Some((hole::READ_BEFORE_WRITE, 2)));
    let mut l = WriteLedger::default();
    assert!(!l.is_recorded(PYRAMID));
    assert!(!l.read_needs_name(PYRAMID));
    // A refused writer and nothing recorded: the read is named once.
    l.refuse_levels(PYRAMID, 3, 3, (0, 1));
    assert!(!l.is_recorded(PYRAMID));
    assert!(l.read_needs_name(PYRAMID));
    assert!(!l.read_needs_name(PYRAMID));
    // One level recorded makes the surface recorded; a later read is not named.
    let mut m = WriteLedger::default();
    m.attempt(PYRAMID);
    m.record_levels(PYRAMID, 5, 5, (0, 1));
    assert!(m.is_recorded(PYRAMID));
    assert!(!m.read_needs_name(PYRAMID));
    // A draw's whole-surface write is level 0; a neighbour surface is not recorded by it.
    let mut d = WriteLedger::default();
    d.record_levels(DEPTH, 0, 0, (0, 1));
    assert!(d.is_recorded(DEPTH) && !d.is_recorded(PYRAMID) && !d.is_recorded(DEPTH - 1));
    assert_eq!(unproven(&d, DEPTH, 0, 0), None);
}

/// A level a command that ran wrote counts as filled for a view; a level neither saved nor written does not.
#[test]
fn a_written_level_counts_as_filled_and_an_unwritten_unsaved_level_does_not() {
    let mut l = WriteLedger::default();
    l.record_levels(PYRAMID, 1, 3, (0, 1));
    let written = |lv: u32| l.recorded.contains(&(PYRAMID, lv, 0));
    // Saved: level 0 only. Written: 1 to 3.
    assert!(levels_filled_or_written((0, 0), 0, 3, written));
    assert!(levels_filled_or_written((0, 0), 2, 3, written));
    assert!(!levels_filled_or_written((0, 0), 0, 4, written));
    assert!(!levels_filled_or_written((0, 0), 4, 5, written));
    // Where it must change nothing: with nothing written it is `levels_filled`.
    let none = |_: u32| false;
    for (f, b, e) in [((1, 3), 1, 3), ((1, 3), 2, 3), ((1, 3), 0, 3), ((1, 3), 1, 4)] {
        assert_eq!(levels_filled_or_written(f, b, e, none), levels_filled(f, b, e));
    }
}
/// A write of some layers proves those layers only: a layer nothing wrote is not proven by another's write, and a
/// refused writer of one layer refuses that layer alone.
#[test]
fn a_write_proves_its_own_layers_and_a_layer_nothing_wrote_stays_unproven() {
    let mut l = WriteLedger::default();
    l.record_levels(DEPTH, 0, 0, (0, 4));
    let hole_of = |l: &WriteLedger, layers: (u32, u32)| l.unproven(DEPTH, 0, 0, layers, true, false);
    assert_eq!(hole_of(&l, (0, 4)), None);
    assert_eq!(hole_of(&l, (2, 1)), None);
    assert_eq!(hole_of(&l, (5, 1)), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)), "layer 5 was never written");
    assert_eq!(hole_of(&l, (3, 3)), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)), "layers 3 to 5: the last is not proven");
    // A refused writer of layer 1 names that layer alone.
    l.refuse_levels(DEPTH, 0, 0, (1, 1));
    assert_eq!(hole_of(&l, (0, 1)), None);
    assert_eq!(hole_of(&l, (1, 1)), Some((hole::READ_BEFORE_WRITE, 0)));
    assert_eq!(hole_of(&l, (2, 2)), None);
    // A write of layer 1 after it: what ran left is what is there.
    l.record_levels(DEPTH, 0, 0, (1, 1));
    assert_eq!(hole_of(&l, (0, 4)), None);
    // The surface-wide answers are any layer; a view needs every layer it names.
    assert!(l.is_recorded(DEPTH) && !l.is_recorded(DEPTH + 1));
    assert!(l.level_recorded(DEPTH, 0, (0, 4)) && !l.level_recorded(DEPTH, 0, (0, 5)) && !l.level_recorded(DEPTH, 1, (0, 1)));
    // Where it must change nothing: a surface the save proves is read at any layer with nothing recorded.
    assert_eq!(WriteLedger::default().unproven(DEPTH, 0, 0, (7, 3), false, false), None);
}

#[test]
fn first_touch_follows_the_cases() {
    use Layer::*;
    // 1. Another spec: replaced, whatever else is true.
    assert_eq!(first_touch(&TouchFacts { same_spec: false, native_made: true, ..facts(&[Gpu]) }), Touch::Replace);
    // 2. Native wrote it and the save names GPU contents (or holds no bytes) on every layer: kept; named when the drawing
    //    is not known whole (the frame had holes, or it was made with holes), else not.
    let native = |layers: &'static [Layer], created_holes, incomplete| first_touch(&TouchFacts { native_made: true, created_holes, incomplete, ..facts(layers) });
    assert_eq!(native(&[Gpu], false, false), Touch::Keep);
    assert_eq!(native(&[Gpu], true, false), Touch::KeepNamed);
    assert_eq!(native(&[Gpu], false, true), Touch::KeepNamed);
    assert_eq!(native(&[Gpu, Gpu], true, true), Touch::KeepNamed);
    // 3. Native wrote it and the save proves a layer, or names another hole there: the save wins.
    assert_eq!(native(&[Proven], false, false), Touch::Replace);
    assert_eq!(native(&[Gpu, Proven], true, true), Touch::Replace);
    assert_eq!(native(&[Other], true, true), Touch::Replace);
    // 4. Not native-written, made with no hole, no block of its range changed, every layer still proven: kept, no hole.
    assert_eq!(first_touch(&facts(&[Proven, Proven])), Touch::Keep);
    // 5. Otherwise replaced: stale, made with holes, or a layer the save no longer proves.
    assert_eq!(first_touch(&TouchFacts { stale: true, ..facts(&[Proven]) }), Touch::Replace);
    assert_eq!(first_touch(&TouchFacts { created_holes: true, ..facts(&[Proven]) }), Touch::Replace);
    assert_eq!(first_touch(&facts(&[Proven, Gpu])), Touch::Replace);
    assert_eq!(first_touch(&facts(&[])), Touch::Replace);
    // 6. Not native-written, made whole from the save's GPU texels, this frame's save names GPU contents on every layer and no block
    //    of its range changed: the device still holds those texels (kept), named when a command that did not run may have written
    //    it since. Made with holes, stale, a layer the save proves, another spec, or not made from the save's texels: replaced.
    let saved = |layers: &'static [Layer], created_holes, stale, incomplete| first_touch(&TouchFacts { saved_gpu: true, created_holes, stale, incomplete, ..facts(layers) });
    assert_eq!(saved(&[Gpu], false, false, false), Touch::Keep);
    assert_eq!(saved(&[Gpu, Gpu], false, false, true), Touch::KeepNamed);
    assert_eq!(saved(&[Gpu], true, false, false), Touch::Replace);
    assert_eq!(saved(&[Gpu], false, true, false), Touch::Replace);
    assert_eq!(saved(&[Gpu, Proven], false, false, false), Touch::Replace);
    assert_eq!(saved(&[Other], false, false, false), Touch::Replace);
    assert_eq!(first_touch(&TouchFacts { same_spec: false, saved_gpu: true, ..facts(&[Gpu]) }), Touch::Replace);
    assert_eq!(first_touch(&facts(&[Gpu])), Touch::Replace);
}

#[test]
fn a_surface_meets_the_changed_blocks_it_overlaps() {
    let changed = Arc::new(BTreeSet::from([0x20_0000u64, 0x40_0000]));
    assert!(meets_block(&changed, 0x20_0000, 16));
    assert!(meets_block(&changed, 0x1f_ff00, 0x200), "a range that starts in the block before and reaches in");
    assert!(meets_block(&changed, 0x1f_0000, 0x20_0000), "a long range");
    assert!(!meets_block(&changed, 0x1f_0000, 0x1_0000), "ends where the block starts");
    assert!(!meets_block(&changed, 0x21_0000, 0x1000));
    assert!(meets_block(&changed, 0x40_ff00, 0x100), "the last bytes of a changed block");
}

#[test]
fn unproven_contents_are_named_by_what_is_known_of_the_surface() {
    // (recorded, skipped, named, created_holes, incomplete)
    let n = super::unproven_name;
    // A surface the save proves, or one a command that ran wrote, is read.
    assert_eq!(n(false, false, false, false, false), None);
    assert_eq!(n(true, false, true, true, true), None);
    assert_eq!(n(true, true, false, false, false), None);
    // A skipped writer, or the hole pattern, or an incomplete carry, and nothing that ran wrote it.
    assert_eq!(n(false, true, false, false, false), Some(hole::READ_BEFORE_WRITE));
    assert_eq!(n(false, false, true, true, false), Some(hole::READ_BEFORE_WRITE));
    assert_eq!(n(false, false, false, true, false), Some(hole::IMAGE_CONTENTS_UNPROVEN));
    assert_eq!(n(false, false, false, false, true), Some(name::CARRY_INCOMPLETE));
}

#[test]
fn an_overlap_unproves_only_its_cells_and_a_recorded_write_proves_them_again() {
    use super::alias::{AliasHoles, CreatedHoles};
    const IMG: u64 = 0x4000;
    let mut l = WriteLedger::default();
    // Level 0 of the first layer meets the other surface's bytes; levels 1 to 5 and the second layer's level 0 do not.
    let alias = AliasHoles::of([(0, 0)]);
    let shared = CreatedHoles::of(false, Some(&alias));
    assert_eq!(l.unproven(IMG, 0, 5, (0, 1), shared, false), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
    assert_eq!(l.unproven(IMG, 1, 5, (0, 1), shared, false), None);
    assert_eq!(l.unproven(IMG, 0, 5, (1, 1), shared, false), None);
    // Both layers asked: the first cell is still named.
    assert_eq!(l.unproven(IMG, 0, 5, (0, 2), shared, false), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
    // The whole-image mark (a layout that cannot size every level) still names every level.
    assert_eq!(l.unproven(IMG, 3, 3, (0, 1), true, false), Some((hole::IMAGE_CONTENTS_UNPROVEN, 3)));
    // A command that ran wrote the cell: it is proven.
    l.record_levels(IMG, 0, 0, (0, 1));
    assert_eq!(l.unproven(IMG, 0, 5, (0, 1), shared, false), None);
    // A writer of it refused or skipped since: named by that writer.
    l.refuse_levels(IMG, 0, 0, (0, 1));
    assert_eq!(l.unproven(IMG, 0, 0, (0, 1), shared, false), Some((hole::READ_BEFORE_WRITE, 0)));
}

#[test]
fn a_fill_covers_a_surface_only_over_its_whole_footprint_and_a_later_write_cuts_it() {
    // A 64x32 RGBA8 surface in 64 KiB S (one block): its footprint is the extent the layout gives.
    let desc = SurfaceDesc { sw_mode: 9, format: 56, width: 64, height: 32, levels: 1, slices: 1, linear_pitch: None };
    let size = extent_bytes(&desc).unwrap();
    assert_eq!(size, 64 * 1024);
    let base = 0x10_d098_0000u64;
    let mut s = NativeImages::new();
    s.fills_add(base, base + size, 0);
    assert_eq!(s.fill_over(base, base + size), Some(0));
    // One 64 KiB block short of the footprint covers nothing of it.
    let mut short = NativeImages::new();
    short.fills_add(base, base + size - 64 * 1024, 0);
    assert_eq!(short.fill_over(base, base + size), None);
    // Different bytes side by side do not make one fill; equal bytes do.
    let mut two = NativeImages::new();
    two.fills_add(base, base + size / 2, 0);
    two.fills_add(base + size / 2, base + size, 0xFF);
    assert_eq!(two.fill_over(base, base + size), None);
    two.fills_add(base + size / 2, base + size, 0);
    assert_eq!(two.fill_over(base, base + size), Some(0));
    // A recorded write inside the range cuts it; a write elsewhere changes nothing.
    ImageStore::memory_written(&mut two, GuestRange { base: base + 4096, len: 4 });
    assert_eq!(two.fill_over(base, base + size), None);
    assert_eq!(two.fill_over(base, base + 4096), Some(0));
    assert_eq!(two.fill_over(base + 8192, base + size), Some(0));
    let mut far = NativeImages::new();
    far.fills_add(base, base + size, 0);
    ImageStore::memory_written(&mut far, GuestRange { base: base + 2 * size, len: 64 });
    assert_eq!(far.fill_over(base, base + size), Some(0));
    // A later fill over part of an earlier one with another byte wins there.
    far.fills_add(base, base + 4096, 0xFF);
    assert_eq!((far.fill_over(base, base + 4096), far.fill_over(base + 4096, base + size)), (Some(0xFF), Some(0)));
}

#[test]
fn each_plane_of_a_depth_image_is_named_once_of_its_own() {
    let mut l = WriteLedger::default();
    let (depth, stencil) = (0x10c7880000u64, 0x10c9860000u64);
    // The bind fetched the surface for writing; nothing recorded wrote it.
    l.attempt(depth);
    assert!(l.read_needs_name_of(depth, depth), "the first depth read names the holes");
    assert!(!l.read_needs_name_of(depth, depth), "once");
    assert!(l.read_needs_name_of(depth, stencil), "the stencil plane has its own, by its own base");
    assert!(!l.read_needs_name_of(depth, stencil));
    // A recorded write proves the contents: nothing to name.
    let mut l = WriteLedger::default();
    l.record_levels(depth, 0, 0, (0, 1));
    assert!(!l.read_needs_name_of(depth, stencil));
}

#[test]
fn a_carried_surface_is_incomplete_only_where_a_refused_or_skipped_command_may_have_written_it() {
    use super::super::issue::arena::RangeSet;
    let none = PrevWrites::default();
    let range = Some((0x10_0000u64, 0x1_0000u64));
    // Nothing refused, skipped or tainted touched it: complete, whatever else the frame had.
    assert!(!carried_incomplete(&none, 0x10_0000, range, None, false));
    // The image store's own record: a writer of it was refused.
    assert!(carried_incomplete(&none, 0x10_0000, range, None, true));
    // A skipped command that may have written anywhere: no surface is known whole.
    assert!(carried_incomplete(&PrevWrites { unknown_writer: true, ..PrevWrites::default() }, 0x10_0000, range, None, false));
    // A skipped command wrote guest memory that meets the surface (or its stencil plane), and not one next to it.
    let mut r = RangeSet::default();
    r.add(0x10_8000, 0x10_9000);
    let near = PrevWrites { ranges: Arc::new(r), ..PrevWrites::default() };
    assert!(carried_incomplete(&near, 0x10_0000, range, None, false));
    assert!(!carried_incomplete(&near, 0x20_0000, Some((0x20_0000, 0x1000)), None, false));
    assert!(carried_incomplete(&near, 0x20_0000, Some((0x20_0000, 0x1000)), Some((0x10_8800, 0x100)), false));
    // A surface with no known extent cannot be told apart from the ranges: they count when there are any.
    assert!(carried_incomplete(&near, 0x20_0000, None, None, false));
    assert!(!carried_incomplete(&none, 0x20_0000, None, None, false));
    // The replay's taint book names the surface.
    assert!(carried_incomplete(&PrevWrites { surfaces: Arc::new([0x20_0000u64].into_iter().collect()), ..PrevWrites::default() }, 0x20_0000, Some((0x20_0000, 0x1000)), None, false));
}

#[test]
fn a_whole_plane_one_byte_fill_is_a_stencil_clear_and_anything_less_stays_a_named_refusal() {
    let plane = (0x10c9860000u64, 0x7e9000u64);
    let whole = [(0x10c9860000u64, 0x10c9860000 + 0x870000, 0u8)];
    // Whole plane, one byte, no HTILE stencil: the stencil of every sample is that byte; the clear is of the STENCIL aspect alone.
    assert_eq!(stencil_plane_fill(&whole, plane, false), Some(0));
    let (value, aspect) = stencil_plane_clear(0x5A);
    assert_eq!((value.stencil, aspect), (0x5A, vk::ImageAspectFlags::STENCIL));
    // The image was cleared to the byte the fill still holds: the buffer write is in the image, no refusal.
    assert!(stencil_plane_in_image(&whole, plane, false, Some(0)));
    assert_eq!(stencil_plane_refusal(true, true), None);
    // No write recorded: nothing to refuse.
    assert_eq!(stencil_plane_refusal(false, false), None);
    // Must change nothing: a fill that stops short of the plane, a later write that cut the fill, a different byte, no clear
    // made, or HTILE tiles that carry stencil keep image_plane_buffer_write.
    let short = [(0x10c9860000u64, 0x10c9860000 + 0x1000, 0u8)];
    assert_eq!(stencil_plane_fill(&short, plane, false), None);
    assert!(!stencil_plane_in_image(&short, plane, false, Some(0)));
    assert!(!stencil_plane_in_image(&[], plane, false, Some(0)));
    assert!(!stencil_plane_in_image(&whole, plane, false, Some(1)));
    assert!(!stencil_plane_in_image(&whole, plane, false, None));
    assert!(!stencil_plane_in_image(&whole, plane, true, Some(0)));
    assert_eq!(stencil_plane_refusal(true, false), Some(name::IMAGE_PLANE_BUFFER_WRITE));
    // A whole-plane fill, then a partial write on the plane: the write drops the fill's proof.
    let mut s = NativeImages::new();
    s.fills_add(plane.0, plane.0 + 0x870000, 0);
    assert_eq!(stencil_plane_fill(&s.refills.fills, plane, false), Some(0));
    ImageStore::memory_written(&mut s, GuestRange { base: plane.0 + 4096, len: 4 });
    assert_eq!(stencil_plane_fill(&s.refills.fills, plane, false), None);
    assert!(!stencil_plane_in_image(&s.refills.fills, plane, false, Some(0)));
}

#[test]
fn a_refused_writer_since_the_last_recorded_write_makes_a_read_of_another_shape_unproven_not_an_alias() {
    // Recorded writers and nothing refused since: the held shape's bytes are proven, a read through another shape is the alias.
    assert!(held_recorded(true, false, false));
    assert!(held_recorded(false, true, false));
    // A refused or skipped writer wrote after them: nobody proves the bytes, so the read is a new image of unproven contents
    // (`reshape_of` with `recorded` false), named by that writer's refusal.
    assert!(!held_recorded(true, false, true));
    assert!(!held_recorded(false, true, true));
    assert!(!held_recorded(false, false, false));
}

#[test]
fn another_shape_of_one_memory_block_is_its_own_image_and_a_read_of_overwritten_memory_stays_refused() {
    let r32 = fam(vk::Format::R32_SFLOAT, 1024, 1024);
    let rgba = fam(vk::Format::R16G16B16A16_SFLOAT, 1920, 1080);
    let held = |family, wrote| HeldShape { family, stencil: false, wrote, recorded: wrote };
    let ask = |family, write| AskedShape { family, stencil: false, plane_of_held: false, write };
    // Identical addressing: no reshape. Different swizzle modes or mip chains may interpret different bytes.
    assert_eq!(reshape_of(&held(r32, true), &ask(r32, false), &[]), Reshape::Keep);
    for different in [Family { sw_mode: 27, ..r32 }, Family { levels: 3, ..r32 }] {
        assert_eq!(reshape_of(&held(r32, true), &ask(different, false), &[]), Reshape::Refuse);
        assert_eq!(reshape_of(&held(r32, false), &ask(different, false), &[]), Reshape::New { unproven: false });
    }
    // The title: an R32 array only read, then a colour write or a read of the RGBA16F shape: a new image from the save.
    assert_eq!(reshape_of(&held(r32, false), &ask(rgba, true), &[]), Reshape::New { unproven: false });
    assert_eq!(reshape_of(&held(r32, false), &ask(rgba, false), &[]), Reshape::New { unproven: false });
    // The held image was written: a write makes a new image with unproven contents, a read of the memory is refused.
    assert_eq!(reshape_of(&held(r32, true), &ask(rgba, true), &[]), Reshape::New { unproven: true });
    assert_eq!(reshape_of(&held(r32, true), &ask(rgba, false), &[]), Reshape::Refuse);
    // Every writer of the held shape was refused or skipped: a read of the memory through another shape is unproven, not refused.
    assert_eq!(reshape_of(&HeldShape { recorded: false, ..held(r32, true) }, &ask(rgba, false), &[]), Reshape::New { unproven: true });
    // The R32 image comes back when nothing wrote the memory since; it is refused for a read, and made new for a write, when something did.
    assert_eq!(reshape_of(&held(rgba, false), &ask(r32, false), &[(r32, false)]), Reshape::Restore(0));
    assert_eq!(reshape_of(&held(rgba, true), &ask(r32, false), &[(r32, false)]), Reshape::Refuse);
    assert_eq!(reshape_of(&held(rgba, false), &ask(r32, false), &[(r32, true)]), Reshape::Refuse);
    assert_eq!(reshape_of(&held(rgba, true), &ask(r32, true), &[(r32, false)]), Reshape::Replace(0));
    assert_eq!(reshape_of(&held(rgba, false), &ask(r32, true), &[(rgba, false), (r32, true)]), Reshape::Replace(1));
    // A depth image, a colour image and a volume are shapes like any other: a depth bind over a written colour image is a new
    // depth image with unproven contents; a colour write over a written depth image the same. Access through the depth
    // plane's own format is left to the aspect checks, as is a change involving a separate stencil plane.
    let d32 = fam(vk::Format::D32_SFLOAT, 1024, 1024);
    assert_eq!(reshape_of(&held(r32, true), &ask(d32, true), &[]), Reshape::New { unproven: true });
    assert_eq!(reshape_of(&held(r32, false), &ask(d32, true), &[]), Reshape::New { unproven: false });
    assert_eq!(reshape_of(&held(d32, true), &ask(rgba, true), &[]), Reshape::New { unproven: true });
    assert_eq!(reshape_of(&held(d32, true), &ask(rgba, false), &[]), Reshape::Refuse);
    let plane = |write| AskedShape { family: r32, stencil: false, plane_of_held: true, write };
    assert_eq!(reshape_of(&held(d32, true), &plane(false), &[]), Reshape::Keep);
    assert_eq!(reshape_of(&held(d32, true), &plane(true), &[]), Reshape::Keep);
    let ds = fam(vk::Format::D32_SFLOAT_S8_UINT, 1024, 1024);
    assert_eq!(reshape_of(&HeldShape { stencil: true, ..held(ds, true) }, &ask(rgba, true), &[]), Reshape::Keep);
    assert_eq!(reshape_of(&held(rgba, true), &AskedShape { stencil: true, ..ask(ds, true) }, &[]), Reshape::Keep);
    let vol = Family { volume_depth: Some(16), sw_mode: 9, ..r32 };
    assert_eq!(reshape_of(&held(r32, false), &ask(vol, false), &[]), Reshape::New { unproven: false });
    assert_eq!(reshape_of(&held(vol, true), &ask(r32, false), &[]), Reshape::Refuse);
    assert_eq!(reshape_of(&held(vol, true), &ask(Family { volume_depth: Some(32), ..vol }, true), &[]), Reshape::New { unproven: true });
    assert_eq!(reshape_of(&held(vol, true), &ask(vol, true), &[]), Reshape::Keep);
}

#[test]
fn the_ledger_rows_of_a_base_leave_and_come_back_whole() {
    let mut l = WriteLedger::default();
    l.attempt(0x1000);
    l.record_levels(0x1000, 0, 1, (0, 2));
    l.refuse_levels(0x1000, 1, 1, (1, 1));
    l.named.insert(0x1000);
    l.attempt(0x2000);
    l.record_levels(0x2000, 0, 0, (0, 1));
    let rows = l.take_rows(0x1000);
    // Nothing of the base is left, and the next base is untouched.
    assert!(!any_level(&l.attempted, 0x1000) && !any_layer(&l.recorded, 0x1000) && !any_layer(&l.refused, 0x1000) && !l.named.contains(&0x1000));
    assert!(any_level(&l.attempted, 0x2000) && l.is_recorded(0x2000));
    l.put_rows(0x1000, rows);
    // The cover of the refused cell was taken when the refused writer was noted: layer 0 of level 1 is proven, layer 1 is not.
    assert!(l.cover_full(&(0x1000, 1, 0)) && !l.cover_full(&(0x1000, 1, 1)) && l.recorded.contains(&(0x1000, 1, 1)) && l.refused.contains(&(0x1000, 1, 1)) && l.named.contains(&0x1000) && l.is_recorded(0x2000));
}

#[test]
fn the_depth_aspect_a_colour_image_can_take_is_a_packed_float_or_unorm_of_the_t_size() {
    // Vulkan spec, "Depth/Stencil Aspect Copies": D32_SFLOAT and D32_SFLOAT_S8_UINT hold the depth aspect as 32-bit float,
    // D16_UNORM and D16_UNORM_S8_UINT as 16-bit unorm. The 24-bit packings are not taken.
    assert_eq!(depth_aspect_texel(vk::Format::D32_SFLOAT), Some(4));
    assert_eq!(depth_aspect_texel(vk::Format::D32_SFLOAT_S8_UINT), Some(4));
    assert_eq!(depth_aspect_texel(vk::Format::D16_UNORM), Some(2));
    assert_eq!(depth_aspect_texel(vk::Format::D16_UNORM_S8_UINT), Some(2));
    assert_eq!(depth_aspect_texel(vk::Format::D24_UNORM_S8_UINT), None);
    assert_eq!(depth_aspect_texel(vk::Format::X8_D24_UNORM_PACK32), None);
    assert_eq!(depth_aspect_texel(vk::Format::R32_SFLOAT), None);
}

/// Memory with two homes (a recorded write through another image over it that is not older than the buffer writes over it): the
/// arena's copy is not the one true contents.
#[test]
fn an_image_over_memory_another_image_stored_to_is_two_homes() {
    use crate::gpu::native_frame::issue::arena::{Written, write_stamp};
    let recorded: BTreeSet<(u64, u32, u32)> = [(0x2000, 0, 0)].into();
    let others = || vec![(0x2000u64, (0x2000u64, 0x1000u64)), (0x8000, (0x8000, 0x1000))].into_iter();
    let homes = |latest: &BTreeMap<u64, u64>, w: &Written, base, lo, hi| two_homes_among(others(), &recorded, latest, &|a, b, s| w.newer_than(a, b, s), base, lo, hi);
    // No buffer write at all: another image stored to memory that meets the range: two homes. Memory it does not meet, or the image's own
    // base, or an image with no rows: not.
    let none = Written::default();
    let at = |s| BTreeMap::from([(0x2000u64, s)]);
    let s = write_stamp();
    assert!(homes(&at(s), &none, 0x1000, 0x1800, 0x2800));
    assert!(!homes(&at(s), &none, 0x1000, 0x1000, 0x2000));
    assert!(!homes(&at(s), &none, 0x2000, 0x2000, 0x3000));
    assert!(!homes(&at(s), &none, 0x1000, 0x8000, 0x9000), "that image stored nothing");
    assert!(!two_homes_among(others(), &BTreeSet::new(), &at(s), &|_, _, _| false, 0x1000, 0x1800, 0x2800));
    // The image stored first, a buffer write covering what it meets came after: the buffer write is the newer, the arena's copy is true.
    let image_first = write_stamp();
    let w = Written::default();
    w.add(0x1800, 0x2800);
    assert!(!homes(&at(image_first), &w, 0x1000, 0x1800, 0x2800), "equal to the meeting");
    let w = Written::default();
    w.add(0x1000, 0x3000);
    assert!(!homes(&at(image_first), &w, 0x1000, 0x1800, 0x2800), "the buffer write is larger than the meeting");
    // The buffer write came first, the image stored after: the image is the newer.
    let w = Written::default();
    w.add(0x1000, 0x3000);
    let image_last = write_stamp();
    assert!(homes(&at(image_last), &w, 0x1000, 0x1800, 0x2800));
    // Partial: the newer buffer write covers only part of what the image meets, or only the part outside it.
    let w = Written::default();
    w.add(0x2000, 0x2400);
    assert!(homes(&at(image_first), &w, 0x1000, 0x1800, 0x2800), "bytes 0x2400 to 0x2800 no buffer wrote");
    let w = Written::default();
    w.add(0x1800, 0x2000);
    assert!(homes(&at(image_first), &w, 0x1000, 0x1800, 0x2800), "the buffer write is outside the meeting");
    // Two buffer writes, one before the image's store and one after: the older half is the image's.
    let w = Written::default();
    w.add(0x2000, 0x2400);
    let mid = write_stamp();
    w.add(0x2400, 0x2800);
    assert!(homes(&at(mid), &w, 0x1000, 0x1800, 0x2800));
    assert!(!homes(&at(mid), &w, 0x1000, 0x2400, 0x2800), "the range holds only the newer half");
    // A write of unknown extent is newer than nothing.
    let w = Written::default();
    w.add_unbounded(0x1000, 0x3000);
    assert!(homes(&at(image_first), &w, 0x1000, 0x1800, 0x2800));
    // A surface with rows and no stamp counts as the newest.
    let w = Written::default();
    w.add(0x1000, 0x3000);
    assert!(homes(&BTreeMap::new(), &w, 0x1000, 0x1800, 0x2800));
}

/// Each recorded image write takes the next place in the one clock the buffer writes use, a surface keeps its latest, and the order of a
/// buffer write and an image write decides `image_two_homes` both ways (the case that must change nothing: an image write never recorded).
#[test]
fn recorded_image_writes_and_buffer_writes_share_one_order() {
    use crate::gpu::native_frame::issue::arena::Written;
    let mut l = WriteLedger::default();
    let w = Written::default();
    let others = || vec![(0x2000u64, (0x2000u64, 0x1000u64))].into_iter();
    let homes = |l: &WriteLedger, w: &Written| two_homes_among(others(), &l.recorded, &l.latest, &|a, b, s| w.newer_than(a, b, s), 0x1000, 0x2000, 0x3000);
    assert!(!homes(&l, &w), "nothing was recorded through the other image");
    l.record_levels(0x2000, 0, 0, (0, 1));
    w.add(0x2000, 0x3000);
    assert!(!homes(&l, &w), "the image stored first, the buffer write overwrote it");
    l.record_levels(0x2000, 0, 0, (0, 1));
    assert!(homes(&l, &w), "the image stored again after the buffer write");
    w.add(0x2000, 0x3000);
    assert!(!homes(&l, &w), "and the buffer write after that");
    let first = l.latest[&0x2000];
    l.record_levels(0x5000, 0, 2, (0, 1));
    assert!(l.latest[&0x5000] > first && l.latest.len() == 2);
}

/// The live host's list of the surfaces a command fetched for writing or would have written (`ImageStore::track_writers`): nothing is
/// listed unless asked for (a replay's ledger is as it was), a base repeats only after another, and one call's list is bounded.
#[test]
fn the_write_ledger_lists_the_bases_a_live_host_asked_for_only_when_tracking() {
    let mut l = WriteLedger::default();
    l.attempt(0x1000);
    l.refuse_levels(0x2000, 0, 1, (0, 1));
    assert!(l.fresh.iter().all(Vec::is_empty) && l.wrote.iter().all(Vec::is_empty), "off: nothing is listed");
    l.track = true;
    l.attempt(0x1000);
    l.attempt(0x1000);
    l.refuse_levels(0x2000, 0, 3, (0, 2));
    l.refuse_levels(0x2000, 0, 0, (0, 1));
    assert_eq!(l.fresh[0], vec![Span::whole(0x1000), Span { base: 0x2000, lo: 0, hi: 3, first: 0, count: 2 }, Span { base: 0x2000, lo: 0, hi: 0, first: 0, count: 1 }], "a fetch names the whole surface; a refused writer its levels and layers");
    assert!(l.refused.contains(&(0x2000, 3, 1)), "the ledger's own rows are as before");
    for b in 0..(ATTEMPTS_MAX as u64 + 10) {
        l.attempt(0x10_0000 + b * 0x1000);
    }
    assert_eq!(l.fresh[0].len(), ATTEMPTS_MAX, "bounded");
    // Another queue's call lists its own bases.
    l.slot = 1;
    l.attempt(0x9000);
    assert_eq!(l.fresh[1], vec![Span::whole(0x9000)]);
    // A recorded write is listed apart, with its levels and layers.
    l.record_levels(0x2000, 1, 2, (0, 2));
    assert_eq!(l.wrote[1], vec![Span { base: 0x2000, lo: 1, hi: 2, first: 0, count: 2 }]);
    assert_eq!(l.fresh[0].len(), ATTEMPTS_MAX);
}

/// ISA Table 45 (Image Resource Definition), field `type` [127:124]: "0 = buf, 8 = 1d, 9 = 2d, 10 = 3d, 11 = cube, 12 = 1d-array,
/// 13 = 2d-array, 14 = 2d-msaa, 15 = 2d-msaa-array. 1-7 are reserved." Type 0 is the buffer resource, read through the V# path, and 1 to 7
/// have no meaning the guide gives: the image decode refuses each by name and makes no image for it (COVERAGE mem-0061 to mem-0068).
#[test]
fn texture_types_the_isa_guide_gives_no_image_form_are_refused_by_name_each() {
    for ty in 0u32..=7 {
        let w = with(3, (good()[3] & 0x0fff_ffff) | (ty << 28));
        assert_eq!(texture_spec(&w).unwrap_err(), name::TEXTURE_TYPE, "type {ty}");
        assert_eq!(texture_bytes(&w), Err(name::TEXTURE_TYPE), "type {ty} as bytes");
    }
    // The case that must change nothing: type 9 (2D) is the one the T# of `good()` is.
    assert!(texture_spec(&good()).is_ok());
}
