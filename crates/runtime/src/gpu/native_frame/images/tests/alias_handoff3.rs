//! `images/alias/handoff.rs` and `images/alias/meta.rs`: the third pass of shared-memory handoffs (ALIAS-07, ALIAS-08, ALIAS-09, ALIAS-13): a
//! write that meets a depth image's HTILE words or stencil plane, a colour target's DCC words, and the stencil plane's layers. Pure (no device).

use super::*;
use super::refill::{entry, layout_of};

pub(super) const DEPTH: u64 = 0x1040_0000_00;
pub(super) const STENCIL: u64 = 0x1040_8000_00;
pub(super) const META: u64 = 0x1041_0000_00;
pub(super) const W: u64 = 0x3000_0000;

/// A 64x64 depth target (3 = Z_32_FLOAT) of one slice, with a stencil plane and HTILE when asked (`fixm5depth`'s registers).
pub(super) fn db(stencil: bool, htile: bool) -> Regs {
    let mut r = Regs::new();
    set(&mut r, 0x2801C, (63 << 16) | 63);
    set(&mut r, 0x28040, 3 | (24 << 4) | (u32::from(htile) << 29));
    set(&mut r, 0x28044, u32::from(stencil) | (24 << 4));
    set(&mut r, 0x28ABC, 1 << 18);
    for (low, high, base) in [
        (0x28048, 0x28068, DEPTH), (0x28050, 0x28070, DEPTH),
        (0x2804C, 0x2806C, STENCIL), (0x28054, 0x28074, STENCIL),
        (0x28014, 0x28078, META),
    ] {
        set(&mut r, low, (base >> 8) as u32);
        set(&mut r, high, (base >> 40) as u32);
    }
    r
}

/// The depth surface at `DEPTH` of `layers` layers (HTILE and a stencil plane when asked), its target spec and its layout.
pub(super) fn depth(layers: u32, stencil: bool, htile: bool) -> (Entry, DepthLayout) {
    let r = db(stencil, htile);
    let t = depth_target_spec(&r).unwrap();
    let meta = t.compressed.then(|| htile_bind(&r, &t));
    let sten = t.stencil.then(|| stencil_bytes(&t, ctx_reg(&r, 0x28044), t.stencil_base)).transpose().unwrap();
    let proof = DepthLayout::for_target(&t, meta.as_ref(), sten).unwrap().resized(layers).unwrap();
    let layout = NativeLayout::for_game(&target_desc(&t, true).unwrap()).unwrap();
    let mut e = entry(t.base, layout, t.format, Made::Depth, 1, layers);
    (e.width, e.height, e.samples, e.aspect) = (t.width, t.height, t.samples, vkformat::image_aspects(t.format));
    e.depth_layout = Some(proof);
    e.stencil = proof.stencil.map(|p| {
        let r = p.range();
        (r.base, r.len)
    });
    (e, proof)
}

pub(super) fn rgba32(layers: u32, base: u64) -> Entry {
    let e = depth(1, false, false).0;
    entry(base, e.layout.as_ref().unwrap().clone(), vk::Format::R32_SFLOAT, Made::Color, 1, layers)
}

/// A store: the depth surface `layers` layers deep, a colour writer of the same slice shape at `W`, every depth layer recorded.
pub(super) fn store(layers: u32, stencil: bool, htile: bool) -> (NativeImages, DepthLayout) {
    let (d, proof) = depth(layers, stencil, htile);
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::of_device(true));
    s.surf_insert(DEPTH, d);
    s.surf_insert(W, rgba32(4, W));
    s.link_overlaps(DEPTH);
    s.contents.ledger.record_levels(DEPTH, 0, 0, (0, layers));
    (s, proof)
}

/// [`store`] with no recorded contents: the depth image holds nothing the engine proved (its layers are unproven beside a part of a write).
pub(super) fn store_unrecorded(layers: u32, stencil: bool, htile: bool) -> (NativeImages, DepthLayout) {
    let (d, proof) = depth(layers, stencil, htile);
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::of_device(true));
    s.surf_insert(DEPTH, d);
    s.surf_insert(W, rgba32(4, W));
    s.link_overlaps(DEPTH);
    (s, proof)
}

pub(super) fn marked(s: &NativeImages, base: u64) -> Vec<(u32, u32)> {
    s.refills.refill.record(base).map(|r| r.cells().iter().copied().collect()).unwrap_or_default()
}

pub(super) fn layer_unproven(s: &NativeImages, base: u64, layer: u32) -> bool {
    s.unproven_contents(base, 0, 0, (layer, 1)).is_some()
}

pub(super) fn done(mut s: NativeImages) {
    s.active.surfaces.clear();
}

pub(super) fn plane(proof: DepthLayout, layer: u32) -> (u64, u64) {
    let r = proof.depth.layers_range(layer, 1).unwrap();
    (r.base, r.base + r.len)
}

pub(super) fn htile(proof: DepthLayout, layer: u32) -> (u64, u64) {
    let r = proof.depth.htile_layers((layer, 1)).unwrap();
    (r.base, r.base + r.len)
}

// ---- ALIAS-13: the DB's own HTILE words over a partner ------------------------------------------------------------------------------------

#[test]
fn alias13_a_depth_write_over_a_colour_partners_bytes_counts_the_htile_words_and_keeps_the_mark() {
    let (mut s, proof) = store(2, false, true);
    // A colour partner over the HTILE words of layer 0 (and so more of the metadata).
    let (h0, _) = htile(proof, 0);
    s.surf_insert(h0, rgba32(1, h0));
    s.link_overlaps(h0);
    s.contents.ledger.record_levels(h0, 0, 0, (0, 1));
    s.alias_depth_dependencies(DEPTH, (0, 2), vk::ImageAspectFlags::DEPTH);
    assert_eq!(s.refills.refill.alias3.htile_by_db, 1);
    assert!(layer_unproven(&s, h0, 0), "the mark is today's: the bytes are the DB's compression words");
    assert!(s.refills.refill.line().contains("alias_htile_words_by_db: 1"));
    done(s);
    // No partner over the words: counted 0 and no line.
    let (mut s, _) = store(2, false, true);
    s.alias_depth_dependencies(DEPTH, (0, 2), vk::ImageAspectFlags::DEPTH);
    assert_eq!(s.refills.refill.alias3, Default::default());
    assert!(!s.refills.refill.line().contains("alias_htile_words_by_db"));
    done(s);
}

#[test]
fn alias13_a_stencil_only_write_of_a_plain_stencil_plane_reaches_no_htile_words() {
    let (mut s, proof) = store(1, true, false);
    let sten = proof.stencil.unwrap().range();
    s.surf_insert(sten.base, rgba32(1, sten.base));
    s.link_overlaps(sten.base);
    s.contents.ledger.record_levels(sten.base, 0, 0, (0, 1));
    s.alias_depth_dependencies(DEPTH, (0, 1), vk::ImageAspectFlags::STENCIL);
    assert_eq!(s.refills.refill.alias3.htile_by_db, 0, "the stencil plane is not an HTILE word");
    // Fourth pass (ALIAS-09a): a plain stencil plane's colour partner is owed the plane's bytes, not marked (`alias_handoff4`).
    assert!(!layer_unproven(&s, sten.base, 0), "the partner is owed the plane, not marked");
    assert_eq!(s.refills.refill.alias3.stencil_owed, 1);
    done(s);
}

// ---- ALIAS-07: a write that meets HTILE words ---------------------------------------------------------------------------------------------

#[test]
fn alias07_plane_only_is_owed_as_before() {
    let (mut s, proof) = store(2, false, true);
    let spans = [plane(proof, 0), plane(proof, 1)];
    let rest = s.alias_handoff(W, DEPTH, &spans).expect("owed");
    assert!(rest.is_empty());
    assert_eq!(marked(&s, DEPTH), vec![(0, 0), (0, 1)]);
    assert_eq!(s.refills.refill.alias_counts[0], 2);
    s.count_htile_varying(DEPTH, &spans);
    assert_eq!(s.refills.refill.alias3.htile_varying, 0);
    done(s);
}

#[test]
fn alias07_htile_only_of_one_layer_is_marked_nothing_owed_and_counted() {
    let (mut s, proof) = store(2, false, true);
    let spans = [htile(proof, 1)];
    assert_eq!(s.alias_handoff(W, DEPTH, &spans), None, "nothing on the plane: today's mark of every cell");
    assert!(s.refills.refill.record(DEPTH).is_none());
    s.count_htile_varying(DEPTH, &spans);
    assert_eq!(s.refills.refill.alias3.htile_varying, 1);
    assert!(s.refills.refill.line().contains("alias_htile_words_varying: 1"));
    // Through the write (a colour surface over the words): the layer is unproven, the other layer keeps its proof.
    let (h1, _) = htile(proof, 1);
    s.surf_insert(h1, rgba32(1, h1));
    s.link_overlaps(h1);
    s.mark_written_levels(h1, 0, 0, (0, 1));
    assert!(layer_unproven(&s, DEPTH, 1));
    assert!(!layer_unproven(&s, DEPTH, 0));
    assert!(s.refills.refill.record(DEPTH).is_none());
    done(s);
}

#[test]
fn alias07_plane_of_one_layer_and_htile_of_another_owes_the_plane_and_marks_the_htile_layer() {
    let (mut s, proof) = store(2, false, true);
    let spans = [plane(proof, 0), htile(proof, 1)];
    let rest = s.alias_handoff(W, DEPTH, &spans).expect("layer 0 owed");
    assert_eq!(rest.into_iter().collect::<Vec<_>>(), vec![(0, 1)], "layer 1's words are marked");
    assert_eq!(marked(&s, DEPTH), vec![(0, 0)]);
    assert_eq!(s.refills.refill.alias_counts[0], 1);
    assert_eq!(s.refills.refill.record(DEPTH).unwrap().alias(), &[(plane(proof, 0).0, plane(proof, 0).1, W)], "the owed bytes are the plane's of layer 0 only");
    done(s);
}

#[test]
fn alias07_plane_and_htile_of_the_same_layer_is_marked_not_owed() {
    let (mut s, proof) = store(2, false, true);
    let spans = [plane(proof, 0), htile(proof, 0)];
    assert_eq!(s.alias_handoff(W, DEPTH, &spans), None, "the layer's plane bytes are decoded by words the write changed");
    assert!(s.refills.refill.record(DEPTH).is_none());
    done(s);
}

#[test]
fn alias07_a_compressed_partner_is_owed_the_writers_plain_cells_as_in_alias_12() {
    // ALIAS-12 (cycle 1): the engine keeps no compression, so a compressed partner's plane cells are owed the writer's plain bytes (best evidence, G391),
    // counted `alias_compressed_partner_as_plain`; the layers' HTILE words are not touched by a write of the planes alone.
    let (mut s, proof) = store(2, false, true);
    s.active.surfaces.get_mut(&DEPTH).unwrap().metadata = true;
    assert_eq!(s.alias_handoff(W, DEPTH, &[plane(proof, 0), plane(proof, 1)]), Some(Default::default()));
    assert!(s.refills.refill.record(DEPTH).is_some());
    assert!(s.refills.refill.alias_compressed_plain > 0);
    done(s);
}

#[test]
fn alias07_a_plain_depth_partner_without_htile_or_stencil_changes_nothing() {
    let (mut s, proof) = store(2, false, false);
    let spans = [plane(proof, 0), plane(proof, 1)];
    assert!(s.alias_handoff(W, DEPTH, &spans).is_some_and(|rest| rest.is_empty()));
    s.count_htile_varying(DEPTH, &spans);
    assert_eq!(s.refills.refill.alias3, Default::default());
    done(s);
}

// ---- ALIAS-09: stencil plane layers ------------------------------------------------------------------------------------------------------

#[test]
fn alias09_a_write_through_the_stencil_plane_marks_the_layers_it_names_not_the_whole_partner() {
    // Two layers of depth with a stencil plane; a colour partner starting at the plane's layer 1 (and running on past it).
    for (named, marked_layer) in [(0u32, false), (1u32, true)] {
        let (mut s, proof) = store(2, true, false);
        let sten = proof.stencil.unwrap();
        let l1 = sten.layers_range(1, 1).unwrap();
        s.surf_insert(l1.base, rgba32(1, l1.base));
        s.link_overlaps(l1.base);
        s.contents.ledger.record_levels(l1.base, 0, 0, (0, 1));
        s.depth_bindings.stencil_of.insert(sten.range().base, DEPTH);
        // The plane's write names one layer.
        s.mark_written_levels(sten.range().base, 0, 0, (named, 1));
        assert_eq!(layer_unproven(&s, l1.base, 0), marked_layer, "named layer {named}");
        assert!(s.refills.refill.record(l1.base).is_none(), "the stencil aspect handoff is not built: the mark is today's");
        done(s);
    }
    // A write that names no layer of a plane that has none (no depth layout stencil) is the whole plane, as before: the existing
    // `stencil_plane_write_is_unchanged` test.
}

#[test]
fn alias09_a_colour_write_over_part_of_a_stencil_layer_keeps_the_depth_layer_marked_and_counts_it() {
    // The fourth pass owes a plain stencil layer a write covers whole (`alias_handoff4`); a write over part of it keeps today's mark.
    let (mut s, proof) = store(1, true, false);
    let sten = proof.stencil.unwrap().range();
    s.surf_insert(sten.base, rgba32(1, sten.base));
    s.link_overlaps(sten.base);
    let spans = [(sten.base, sten.base + sten.len / 2)];
    // ALIAS-09-part (fifth pass): the layer holds proven contents beside the part, so the part is owed the write's bytes, served in three steps.
    assert_eq!(s.alias_handoff(sten.base, DEPTH, &spans), Some(Default::default()), "nothing on the depth plane; part of the layer: owed in part");
    s.count_stencil_kept(DEPTH, &spans);
    assert_eq!(s.refills.refill.alias3.stencil_plane_kept, 1);
    assert!(s.refills.refill.line().contains("alias_stencil_plane_kept: 1"));
    done(s);
}

// ---- ALIAS-08: a colour target's DCC words -------------------------------------------------------------------------------------------------

pub(super) const TARGET: u64 = 0x10bf_9000_00;
pub(super) const DCC_LO: u64 = 0x10ea_7f80_00;
pub(super) const DCC_HI: u64 = DCC_LO + 0x48000;
pub(super) const SLOT: u32 = 1;

/// The colour slot of `tests/target_spec.rs`: 3840x2160 at `TARGET`, DCC over `DCC_LO..DCC_HI`.
pub(super) fn dcc_regs() -> Regs {
    let mut r = Regs::new();
    set(&mut r, 0x28C60 + 0x3C * SLOT, (TARGET >> 8) as u32);
    set(&mut r, 0x28C70 + 0x3C * SLOT, (12 << 2) | (7 << 8) | (1 << 28));
    set(&mut r, 0x28EC0 + 4 * SLOT, (3839 << 14) | 2159);
    set(&mut r, 0x28EE0 + 4 * SLOT, (27 << 14) | (1 << 24) | (1 << 30));
    set(&mut r, 0x28C94 + 0x3C * SLOT, (DCC_LO >> 8) as u32);
    r
}

pub(super) fn rgba(w: u32) -> NativeLayout {
    layout_of(27, 56, w, w, 1, 1)
}

/// The target (one surface of the slot's base) and a colour partner over a part of its DCC range, the partner's one layer recorded.
pub(super) fn dcc_store() -> NativeImages {
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::of_device(true));
    s.surf_insert(TARGET, entry(TARGET, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 1));
    s.surf_insert(DCC_LO, entry(DCC_LO, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 1));
    s.link_overlaps(TARGET);
    s.link_overlaps(DCC_LO);
    s.contents.ledger.record_levels(TARGET, 0, 0, (0, 1));
    s.contents.ledger.record_levels(DCC_LO, 0, 0, (0, 1));
    s
}

#[test]
fn alias08_a_recorded_draw_with_dcc_unproves_the_partner_under_its_dcc_words_counts_it_and_repeats_once() {
    let mut s = dcc_store();
    let r = dcc_regs();
    ImageStore::target_meta_written(&mut s, &r, SLOT);
    assert!(layer_unproven(&s, DCC_LO, 0), "the partner's bytes are the colour compressor's words");
    assert!(!layer_unproven(&s, TARGET, 0), "the target itself is not marked by its own words");
    assert_eq!(s.refills.refill.alias3.dcc_over_partner, 1);
    assert_eq!(s.contents.ledger.homes.unknown_over(DCC_LO, DCC_HI), Some(name::IMAGE_GUEST_DCC_UNSERVED));
    assert_eq!(s.aliases.color_meta.get(&TARGET), Some(&(DCC_LO, DCC_HI)));
    assert!(s.refills.refill.line().contains("alias_dcc_bytes_over_partner: 1"));
    // The same draw again, nothing written over the bytes since: no new count.
    ImageStore::target_meta_written(&mut s, &r, SLOT);
    assert_eq!(s.refills.refill.alias3.dcc_over_partner, 1);
    done(s);
}

#[test]
fn alias08_a_draw_without_dcc_or_with_no_target_changes_nothing() {
    let mut s = dcc_store();
    let mut plain = dcc_regs();
    set(&mut plain, 0x28C70 + 0x3C * SLOT, (12 << 2) | (7 << 8));
    ImageStore::target_meta_written(&mut s, &plain, SLOT);
    ImageStore::target_meta_written(&mut s, &dcc_regs(), 0);
    assert!(!layer_unproven(&s, DCC_LO, 0));
    assert_eq!(s.refills.refill.alias3, Default::default());
    assert!(s.aliases.color_meta.is_empty());
    done(s);
    // A target that had DCC and has none now forgets its range.
    let mut s = dcc_store();
    ImageStore::target_meta_written(&mut s, &dcc_regs(), SLOT);
    assert!(!s.aliases.color_meta.is_empty());
    ImageStore::target_meta_written(&mut s, &plain, SLOT);
    assert!(s.aliases.color_meta.is_empty());
    done(s);
}

#[test]
fn alias08_an_unproven_dcc_extent_is_counted_and_marks_nothing() {
    let mut s = dcc_store();
    let mut bad = dcc_regs();
    // A swizzle mode that is not render-target optimized (64KB_S, 9): no DCC words exist for it (a chain target is sized since covcb2t2m).
    set(&mut bad, 0x28EE0 + 4 * SLOT, (9 << 14) | (1 << 24) | (1 << 30));
    assert_eq!(color_meta_write_void(&bad, SLOT), Some((DCC_LO, u64::MAX)));
    ImageStore::target_meta_written(&mut s, &bad, SLOT);
    assert_eq!(s.refills.refill.alias3.dcc_extent_unproven, 1);
    assert!(!layer_unproven(&s, DCC_LO, 0));
    assert!(s.aliases.color_meta.is_empty());
    assert!(s.refills.refill.line().contains("alias_dcc_extent_unproven: 1"));
    done(s);
}

#[test]
fn alias08_another_surfaces_write_over_a_targets_dcc_words_unproves_the_target() {
    let mut s = dcc_store();
    ImageStore::target_meta_written(&mut s, &dcc_regs(), SLOT);
    // The partner over the words is written again (a recorded write of its own: proven, then it reaches the target's words).
    s.contents.ledger.record_levels(TARGET, 0, 0, (0, 1));
    assert!(!layer_unproven(&s, TARGET, 0));
    s.mark_written_levels(DCC_LO, 0, 0, (0, 1));
    assert!(layer_unproven(&s, TARGET, 0), "the target's next read decodes the new words");
    assert_eq!(s.refills.refill.alias3.metadata_written, 1);
    assert!(s.refills.refill.line().contains("alias_metadata_written: 1"));
    done(s);
    // A write of the target itself over its own words is no other surface's: nothing.
    let mut s = dcc_store();
    ImageStore::target_meta_written(&mut s, &dcc_regs(), SLOT);
    s.mark_written_levels(TARGET, 0, 0, (0, 1));
    assert_eq!(s.refills.refill.alias3.metadata_written, 0);
    done(s);
}

#[test]
fn alias08_a_buffer_write_over_dcc_words_is_counted_and_marks_the_target() {
    // Fourth pass (ALIAS-08b): the words are the colour compressor's, so the target's next read would decode the new ones.
    let mut s = dcc_store();
    ImageStore::target_meta_written(&mut s, &dcc_regs(), SLOT);
    s.contents.ledger.record_levels(TARGET, 0, 0, (0, 1));
    ImageStore::memory_written(&mut s, GuestRange { base: DCC_LO + 0x100, len: 0x100 });
    assert_eq!(s.refills.refill.alias3.dcc_buffer_write, 1);
    assert!(layer_unproven(&s, TARGET, 0), "the target's words changed under it");
    // A buffer write elsewhere counts nothing.
    ImageStore::memory_written(&mut s, GuestRange { base: DCC_HI + 0x1000, len: 0x100 });
    assert_eq!(s.refills.refill.alias3.dcc_buffer_write, 1);
    done(s);
}

#[test]
fn no_shared_metadata_changes_nothing() {
    // A store with no DCC target and no depth metadata: the hook and the writes leave every count at zero.
    let mut s = NativeImages::new();
    ImageStore::target_meta_written(&mut s, &dcc_regs(), SLOT);
    ImageStore::memory_written(&mut s, GuestRange { base: DCC_LO, len: 0x100 });
    assert_eq!(s.refills.refill.alias3, Default::default());
    assert!(!s.refills.refill.line().contains("alias_"));
    done(s);
}

#[test]
fn alias08_and_07_per_call_cost_is_printed() {
    // The CPU cost of the new rules (debug build, opt-level 0: an upper bound). GPU: none, marks only.
    let mut s = dcc_store();
    let r = dcc_regs();
    ImageStore::target_meta_written(&mut s, &r, SLOT);
    let n = 20_000u32;
    let t = std::time::Instant::now();
    for _ in 0..n {
        ImageStore::target_meta_written(&mut s, &r, SLOT);
    }
    let repeat = t.elapsed() / n;
    eprintln!("target_meta_written, a repeat of the slot's last DCC write: {repeat:?} a call");
    done(s);
    let (mut s, proof) = store(8, false, true);
    let spans: Vec<(u64, u64)> = (0..4).map(|y| plane(proof, y)).chain((4..8).map(|y| htile(proof, y))).collect();
    let t = std::time::Instant::now();
    for _ in 0..2000 {
        s.alias_handoff(W, DEPTH, &spans);
        s.refills.refill.stale.clear();
    }
    eprintln!("alias_handoff, 4 plane layers and 4 HTILE layers of a depth partner: {:?} a call", t.elapsed() / 2000);
    done(s);
}
