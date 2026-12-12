//! `images/alias/stencil_meta.rs`, `stencil.rs`, `htile.rs` and `psword.rs`: the fifth pass of shared-memory handoffs (ALIAS-07b-expanded, ALIAS-07c-live,
//! ALIAS-07c-image, ALIAS-09-tiled, ALIAS-09-part). Pure (no device).

use super::*;
use super::alias_handoff3::*;
use super::refill::entry;

// ---- ALIAS-07b-expanded: the counters of the words the HTILE rules read ---------------------------------------------------------------------

#[test]
fn alias07b_a_compressed_word_is_counted_apart_and_an_uncompressed_one_is_not() {
    let mut s = NativeImages::new();
    // zmask 5 in a Z-only word, smem 1 in a ZS word: compressed (no held source defines their planes).
    s.count_htile_word_other(0xFFFC_0005, false);
    s.count_htile_word_other(0xFFFF_F1FF, true);
    assert_eq!(s.refills.refill.alias3.htile_word_compressed, 2);
    // zmask 0xF with a narrow range is not compressed (the plane's bytes are the data).
    s.count_htile_word_other(0x0000_000F, false);
    s.count_htile_word_other(0xFFFF_F3FF, true);
    assert_eq!(s.refills.refill.alias3.htile_word_compressed, 2);
    let line = s.refills.refill.line();
    assert!(line.contains("alias_htile_word_compressed: 2"), "{line}");
    done(s);
}

// ---- ALIAS-07c-live: the named counts of a cover the draw's own state could not prove ---------------------------------------------------------

#[test]
fn alias07c_live_the_cover_names_are_counted_by_name_and_never_dropped() {
    let mut s = NativeImages::new();
    let names = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"];
    for n in names {
        s.refills.refill.alias3.ps_cover_why.note(n);
    }
    s.refills.refill.alias3.ps_cover_why.note("a");
    let why = s.refills.refill.alias3.ps_cover_why;
    assert_eq!((why.get("a"), why.get("h"), why.get("i")), (2, 1, 0), "eight names are kept, the rest are one line");
    assert_eq!(why.total(), 11, "nothing is dropped");
    let line = s.refills.refill.line();
    assert!(line.contains("alias_htile_word_cover_unproven a: 2") && line.contains("alias_htile_word_cover_unproven +2 more"), "{line}");
    done(s);
}

#[test]
fn alias07c_live_a_colour_image_with_no_depth_partner_asks_for_nothing() {
    // No overlap at all: the map is empty, the answer is one `is_empty` check.
    let s = NativeImages::new();
    assert!(!s.has_htile_partner(W));
    assert!(!s.image_word_partner(W));
    done(s);
    // A colour image over a depth image's HTILE words has the partner; a colour image elsewhere has none.
    let (s, _, _, _) = htile_store_for_tests(2);
    assert!(s.has_htile_partner(META));
    assert!(s.image_word_partner(META));
    assert!(!s.has_htile_partner(W));
    done(s);
}

/// A depth-only target with HTILE (`layers` layers) and a colour image over its HTILE words (the store of `alias_handoff4::htile_store`).
fn htile_store_for_tests(layers: u32) -> (NativeImages, DepthLayout, (), ()) {
    let mut r = db(false, true);
    set(&mut r, 0x28044, (24 << 4) | (1 << 29));
    set(&mut r, 0x28008, (layers - 1) << 13);
    let t = depth_target_spec(&r).unwrap();
    let meta = htile_bind(&r, &t);
    let proof = DepthLayout::for_target(&t, t.compressed.then_some(&meta), None).unwrap().resized(layers).unwrap();
    let layout = NativeLayout::for_game(&target_desc(&t, true).unwrap()).unwrap();
    let mut e = entry(t.base, layout, t.format, Made::Depth, 1, layers);
    (e.width, e.height, e.samples, e.aspect) = (t.width, t.height, t.samples, vkformat::image_aspects(t.format));
    e.depth_layout = Some(proof);
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::of_device(true));
    s.surf_insert(DEPTH, e);
    s.surf_insert(META, entry(META, rgba(128), vk::Format::R8G8B8A8_UINT, Made::Color, 1, 1));
    s.link_overlaps(DEPTH);
    s.link_overlaps(META);
    (s, proof, (), ())
}

// ---- ALIAS-09-tiled: a stencil plane with HTILE takes part only where the tile words say it holds the stencil ---------------------------------

#[test]
fn alias09_tiled_a_plane_is_known_expanded_only_from_the_words_a_bind_read_and_any_write_forgets_it() {
    let (mut s, proof) = store(2, true, true);
    assert!(!proof.stencil.unwrap().is_plain(), "the plane has HTILE");
    assert!(!s.stencil_expanded(DEPTH, 0..2), "nothing read yet: unknown");
    s.stencil_meta_read(DEPTH, (0, 2), true);
    assert!(s.stencil_expanded(DEPTH, 0..2) && s.stencil_expanded(DEPTH, 1..2));
    assert!(!s.stencil_expanded(DEPTH, 0..3), "a layer past the image is not known");
    // A clear word (smem 0) read for layer 1: the DB reads DB_STENCIL_CLEAR there.
    s.stencil_meta_read(DEPTH, (1, 1), false);
    assert!(s.stencil_expanded(DEPTH, 0..1) && !s.stencil_expanded(DEPTH, 1..2));
    // A DB stencil write of layer 0 forgets it.
    s.stencil_meta_db_write(DEPTH, (0, 1));
    assert!(!s.stencil_expanded(DEPTH, 0..1));
    // A mark of the partner's cells forgets the layers of the cells only.
    s.stencil_meta_read(DEPTH, (0, 2), true);
    s.apply_marks(DEPTH, crate::gpu::native_frame::images::alias::Marks::Cells([(0, 1)].into_iter().collect()));
    assert!(s.stencil_expanded(DEPTH, 0..1) && !s.stencil_expanded(DEPTH, 1..2));
    // A write of memory over layer 0's HTILE words forgets that layer; a write of unknown extent forgets everything.
    s.stencil_meta_read(DEPTH, (0, 2), true);
    let h0 = htile(proof, 0);
    s.memory_written(GuestRange { base: h0.0, len: h0.1 - h0.0 });
    assert!(!s.stencil_expanded(DEPTH, 0..1) && s.stencil_expanded(DEPTH, 1..2));
    s.memory_write_unknown();
    assert!(!s.stencil_expanded(DEPTH, 1..2));
    done(s);
}

#[test]
fn alias09_tiled_a_plain_plane_has_no_entry_and_changes_nothing() {
    let (mut s, _) = store(2, true, false);
    s.stencil_meta_read(DEPTH, (0, 2), true);
    assert!(!s.stencil_expanded(DEPTH, 0..2), "a plain plane is not tracked: it always takes part");
    assert!(s.aliases.stencil_expanded.is_empty());
    done(s);
    // A depth image with no stencil plane.
    let (mut s, _) = store(2, false, true);
    s.stencil_meta_read(DEPTH, (0, 2), true);
    assert!(s.aliases.stencil_expanded.is_empty());
    done(s);
}

#[test]
fn alias09_tiled_a_stencil_write_over_a_colour_partner_waits_for_the_expanded_state() {
    let (mut s, proof) = store(2, true, true);
    let l1 = proof.stencil.unwrap().layers_range(1, 1).unwrap();
    s.surf_insert(l1.base, rgba32(1, l1.base));
    s.link_overlaps(l1.base);
    s.contents.ledger.record_levels(l1.base, 0, 0, (0, 1));
    // Not known expanded: today's mark, counted.
    s.alias_depth_dependencies(DEPTH, (1, 1), vk::ImageAspectFlags::STENCIL);
    assert!(s.refills.refill.record(l1.base).is_none_or(|r| r.alias().is_empty()));
    assert_eq!(s.refills.refill.alias3.stencil_owed, 0);
    assert_eq!(s.refills.refill.alias3.stencil_htile_state, 1);
    assert!(s.refills.refill.line().contains("alias_stencil_htile_state: 1"));
    done(s);
}

// ---- ALIAS-09-part: a write that covers part of a stencil layer ----------------------------------------------------------------------------

#[test]
fn alias09_part_a_write_over_part_of_a_plain_layer_is_owed_the_bytes_it_put_there() {
    let (mut s, proof) = store(1, true, false);
    let l0 = proof.stencil.unwrap().layers_range(0, 1).unwrap();
    let at = l0.base + l0.len / 2;
    s.surf_insert(at, rgba32(1, at));
    s.link_overlaps(at);
    s.mark_written_levels(at, 0, 0, (0, 1));
    assert!(!layer_unproven(&s, DEPTH, 0), "owed, not marked");
    let alias = s.refills.refill.record(DEPTH).unwrap().alias().to_vec();
    assert_eq!(alias, vec![(at, l0.base + l0.len, at)], "the debt is the bytes the write put on the layer");
    assert_eq!(s.refills.refill.alias3.stencil_part_served, 1);
    assert_eq!(s.refills.refill.alias3.stencil_owed, 0, "the whole-layer count is not touched");
    assert!(s.stencil_debt(DEPTH));
    let line = s.refills.refill.line();
    assert!(line.contains("alias_stencil_part_served: 1"), "{line}");
    // A writer that leaves forfeits the debt: today's mark.
    s.alias_source_left(at);
    assert!(layer_unproven(&s, DEPTH, 0));
    assert!(!s.stencil_debt(DEPTH));
    done(s);
}

#[test]
fn alias09_part_a_layer_another_writer_owes_or_one_with_unproven_contents_keeps_todays_mark() {
    // A whole-layer debt of another writer is on the layer: the depth's own bytes beside the part are not the memory's newest.
    let (mut s, proof) = store(1, true, false);
    let l0 = proof.stencil.unwrap().layers_range(0, 1).unwrap();
    s.surf_insert(l0.base, rgba32(1, l0.base));
    s.link_overlaps(l0.base);
    s.mark_written_levels(l0.base, 0, 0, (0, 1));
    assert!(s.stencil_debt(DEPTH), "the first writer covers the layer whole");
    let at = l0.base + l0.len / 2;
    s.surf_insert(at, rgba32(1, at));
    s.link_overlaps(at);
    s.mark_written_levels(at, 0, 0, (0, 1));
    assert_eq!(s.refills.refill.alias3.stencil_part_served, 0, "a layer another writer owes is not served in part");
    done(s);
    // A depth image whose contents are not proven: its own bytes are not the memory's.
    let (mut s, proof) = store_unrecorded(1, true, false);
    let l0 = proof.stencil.unwrap().layers_range(0, 1).unwrap();
    s.unprove_shared(DEPTH);
    let at = l0.base + l0.len / 2;
    s.surf_insert(at, rgba32(1, at));
    s.link_overlaps(at);
    s.mark_written_levels(at, 0, 0, (0, 1));
    assert_eq!(s.refills.refill.alias3.stencil_part_served, 0);
    done(s);
}

// ---- ALIAS-07c-image: a dispatch proved to store one word in every texel of an image over HTILE words ------------------------------------------

#[test]
fn alias07c_image_a_proved_fill_arms_the_word_only_over_a_depth_partner_and_goes_with_the_dispatch() {
    use crate::gpu::native_frame::issue::seam::ImageStore;
    let (mut s, _, _, _) = htile_store_for_tests(2);
    s.arm_image_word(META, 0xFFFC_000F);
    assert_eq!(s.aliases.write_words, vec![(META, 0xFFFC_000F)], "armed for the writes reported next");
    // A second fill of the same image replaces the word.
    s.arm_image_word(META, 0xFFFF_F3FF);
    assert_eq!(s.aliases.write_words, vec![(META, 0xFFFF_F3FF)]);
    s.disarm_color_words();
    assert!(s.aliases.write_words.is_empty(), "the words go with the dispatch");
    // An image with no depth partner arms nothing.
    s.surf_insert(W, rgba32(1, W));
    s.arm_image_word(W, 0xFFFC_000F);
    assert!(s.aliases.write_words.is_empty());
    // A refusal is counted by name, eight names kept.
    s.image_fill_refused("image_fill_no_store");
    s.image_fill_refused("image_fill_no_store");
    assert_eq!(s.refills.refill.alias3.image_fill_why.get("image_fill_no_store"), 2);
    assert!(s.refills.refill.line().contains("alias_image_fill_refused image_fill_no_store: 2"));
    done(s);
}

// ---- ALIAS-09-tiled: a stencil write with STENCIL_COMPRESS_DISABLE, and the in-place decompress draw ------------------------------------------

#[test]
fn alias09_tiled_a_compress_disabled_stencil_write_keeps_expanded_and_another_forgets() {
    use crate::gpu::native_frame::issue::seam::ImageStore;
    let (mut s, _) = store(2, true, true);
    s.stencil_meta_read(DEPTH, (0, 2), true);
    // DB_RENDER_CONTROL.STENCIL_COMPRESS_DISABLE set: the tiles are written uncompressed, the layers stay expanded.
    ImageStore::stencil_db_write(&mut s, DEPTH, (0, 1), true);
    assert!(s.stencil_expanded(DEPTH, 0..2));
    // The bit clear (compression on) forgets the layers it wrote, and only those.
    ImageStore::stencil_db_write(&mut s, DEPTH, (0, 1), false);
    assert!(!s.stencil_expanded(DEPTH, 0..1) && s.stencil_expanded(DEPTH, 1..2));
    // Must change nothing: no entry, no change (a plain plane is not tracked).
    let (mut p, _) = store(2, true, false);
    ImageStore::stencil_db_write(&mut p, DEPTH, (0, 2), false);
    ImageStore::stencil_db_write(&mut p, DEPTH, (0, 2), true);
    assert!(p.aliases.stencil_expanded.is_empty());
    done(p);
    done(s);
}

#[test]
fn alias09_tiled_a_covering_decompress_draw_expands_and_a_partial_one_is_counted() {
    use crate::gpu::native_frame::issue::seam::ImageStore;
    let (mut s, proof) = store(2, true, true);
    let regs = db(true, true);
    // A colour surface over the stencil plane's bytes: the partner the tracking is for.
    let sten = proof.stencil.unwrap().range();
    s.surf_insert(sten.base, rgba32(1, sten.base));
    s.link_overlaps(sten.base);
    assert!(ImageStore::stencil_decompress_wanted(&s, &regs), "a stencil plane with HTILE beside an overlapping surface");
    assert!(!s.stencil_expanded(DEPTH, 0..1));
    // The draw proved to cover the first layer whole: that layer (only) is expanded.
    ImageStore::stencil_decompressed(&mut s, &regs);
    assert!(s.stencil_expanded(DEPTH, 0..1) && !s.stencil_expanded(DEPTH, 1..2));
    // Not proven: counted by the coverproof name, nothing else changes.
    ImageStore::stencil_expand_refused(&mut s, "cover_partial");
    ImageStore::stencil_expand_refused(&mut s, "cover_partial");
    assert!(s.stencil_expanded(DEPTH, 0..1) && !s.stencil_expanded(DEPTH, 1..2));
    let line = s.refills.refill.line();
    assert!(line.contains("alias_stencil_expand_cover cover_partial: 2"), "{line}");
    done(s);
    // Must change nothing: a plain plane, a depth image without a stencil plane, and a store with no overlap ask for nothing.
    let (mut p, _) = store(2, true, false);
    assert!(!ImageStore::stencil_decompress_wanted(&p, &db(true, false)));
    ImageStore::stencil_decompressed(&mut p, &db(true, false));
    assert!(p.aliases.stencil_expanded.is_empty());
    done(p);
    let (n, _) = store(2, false, true);
    assert!(!ImageStore::stencil_decompress_wanted(&n, &db(false, true)));
    done(n);
    let lone = NativeImages::new();
    assert!(!ImageStore::stencil_decompress_wanted(&lone, &regs));
    done(lone);
}

// ---- ALIAS-09-msaa: owned by fixm6alias5mc; this lane keeps the refusal ---------------------------------------------------------------------

#[test]
fn alias09_msaa_a_multisampled_stencil_plane_is_not_served_here_and_a_one_sample_one_still_is() {
    // Plain plane, one sample: served (must change nothing about today's route).
    let (mut s, _) = store(1, true, false);
    assert!(s.stencil_plane(DEPTH, s.active.surfaces.get(&DEPTH).unwrap(), 0..1).is_some());
    // The same depth image with more than one sample: no plane (today's mark; the msaa stencil route is fixm6alias5mc's, `alias_stencil_msaa_owned_by_fixm6alias5mc`).
    s.active.surfaces.get_mut(&DEPTH).unwrap().samples = 4;
    assert!(s.stencil_plane(DEPTH, s.active.surfaces.get(&DEPTH).unwrap(), 0..1).is_none());
    done(s);
}
