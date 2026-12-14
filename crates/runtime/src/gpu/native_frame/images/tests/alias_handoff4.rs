//! `images/alias/meta.rs`, `htile.rs`, `psword.rs` and `stencil.rs`: the fourth pass of shared-memory handoffs (ALIAS-07b, ALIAS-07c, ALIAS-08b,
//! ALIAS-08c, ALIAS-09a, ALIAS-09b). Pure (no device) except the ignored test at the end.

use super::*;
use super::alias_handoff3::*;
use super::refill::entry;
use crate::gpu::native_frame::images::alias::Marks;
use crate::gpu::native_frame::issue::seam::fakes::{NoteRecorder, OneRun};
use crate::gpu::native_frame::issue::seam::{Hole, HoleSink};

struct Sink;
impl HoleSink for Sink {
    fn hole(&mut self, _h: Hole) {}
}

/// `alias_handoff3::depth`, with the registers given (a depth-only target takes TILE_STENCIL_DISABLE, DB_STENCIL_INFO bit 29).
fn depth_of(r: &Regs, layers: u32) -> (Entry, DepthLayout, TargetSpec, MetaBind) {
    let t = depth_target_spec(r).unwrap();
    let meta = htile_bind(r, &t);
    let sten = t.stencil.then(|| stencil_bytes(&t, ctx_reg(r, 0x28044), t.stencil_base)).transpose().unwrap();
    let proof = DepthLayout::for_target(&t, t.compressed.then_some(&meta), sten).unwrap().resized(layers).unwrap();
    let layout = NativeLayout::for_game(&target_desc(&t, true).unwrap()).unwrap();
    let mut e = entry(t.base, layout, t.format, Made::Depth, 1, layers);
    (e.width, e.height, e.samples, e.aspect) = (t.width, t.height, t.samples, vkformat::image_aspects(t.format));
    e.depth_layout = Some(proof);
    e.stencil = proof.stencil.map(|p| {
        let r = p.range();
        (r.base, r.len)
    });
    (e, proof, t, meta)
}

fn depth_only_regs(layers: u32) -> Regs {
    let mut r = db(false, true);
    set(&mut r, 0x28044, (24 << 4) | (1 << 29));
    // DB_DEPTH_VIEW.SLICE_MAX (bits 13 to 23): the bind names every layer of the image.
    set(&mut r, 0x28008, (layers - 1) << 13);
    r
}

/// A depth-only target with HTILE over `layers` layers, a colour writer of 128x128 RGBA8 UINT (64 KiB, no padding) over its HTILE words, every
/// layer of both recorded.
fn htile_store(layers: u32) -> (NativeImages, DepthLayout, TargetSpec, MetaBind) {
    let r = depth_only_regs(layers);
    let (d, proof, t, meta) = depth_of(&r, layers);
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::of_device(true));
    s.surf_insert(DEPTH, d);
    // The depth image is not recorded: no command wrote it, its plane bytes are its contents (`htile_only_layers`).
    s.surf_insert(META, entry(META, rgba(128), vk::Format::R8G8B8A8_UINT, Made::Color, 1, 1));
    s.link_overlaps(DEPTH);
    s.link_overlaps(META);
    s.contents.ledger.record_levels(META, 0, 0, (0, 1));
    (s, proof, t, meta)
}

/// The colour registers of slot 0 at `base`: RGBA8 UINT (CB format 10, number type 4), a plain write (no blend, ROP3 COPY, CB_NORMAL, every
/// channel enabled, no down-convert, no DCC), exported as 32_ABGR.
fn ps_regs(base: u64) -> Regs {
    let mut r = Regs::new();
    set(&mut r, 0x28C60, (base >> 8) as u32);
    set(&mut r, 0x28C70, (10 << 2) | (4 << 8));
    set(&mut r, 0x28238, 0xF);
    set(&mut r, 0x2823C, 0xF);
    set(&mut r, 0x28808, (1 << 4) | (0xCC << 16));
    set(&mut r, 0x28714, 9);
    r
}

/// The export of HTILE_Z_UNCOMPRESSED's bytes (0xFFFC000F, little endian: 0F 00 FC FF) as four 32-bit components.
const UNCOMPRESSED_EXPORT: (bool, u8, [u32; 4]) = (false, 0xF, [0x0F, 0x00, 0xFC, 0xFF]);

fn regs_with(mut r: Regs, offset: u32, value: u32) -> Regs {
    set(&mut r, offset, value);
    r
}

// ---- ALIAS-08b: a buffer, CP, DMA or skipped write over DCC words, by any writer -----------------------------------------------------------

#[test]
fn alias08b_a_skipped_write_over_dcc_words_marks_the_target_and_counts_it_but_an_image_write_does_not() {
    let mut s = dcc_store();
    ImageStore::target_meta_written(&mut s, &dcc_regs(), SLOT);
    s.contents.ledger.record_levels(TARGET, 0, 0, (0, 1));
    // A skipped draw's own target write is the image's, not a buffer write over its memory.
    ImageStore::skipped_wrote(&mut s, GuestRange { base: DCC_LO + 0x100, len: 0x100 }, true, &[]);
    assert!(!layer_unproven(&s, TARGET, 0));
    assert_eq!(s.refills.refill.alias3.dcc_skipped_write, 0);
    // Any other skipped command (a CP or buffer store that did not run) may have changed the words.
    ImageStore::skipped_wrote(&mut s, GuestRange { base: DCC_LO + 0x100, len: 0x100 }, false, &[]);
    assert!(layer_unproven(&s, TARGET, 0));
    assert_eq!(s.refills.refill.alias3.dcc_skipped_write, 1);
    assert!(s.refills.refill.line().contains("alias_dcc_skipped_write: 1"));
    done(s);
    // Elsewhere: nothing.
    let mut s = dcc_store();
    ImageStore::target_meta_written(&mut s, &dcc_regs(), SLOT);
    s.contents.ledger.record_levels(TARGET, 0, 0, (0, 1));
    ImageStore::skipped_wrote(&mut s, GuestRange { base: DCC_HI + 0x1000, len: 0x100 }, false, &[]);
    assert!(!layer_unproven(&s, TARGET, 0));
    assert_eq!((s.refills.refill.alias3.dcc_skipped_write, s.refills.refill.alias3.dcc_buffer_write), (0, 0));
    done(s);
}

#[test]
fn alias08b_a_write_of_unknown_extent_marks_every_target_that_holds_dcc_words_and_nothing_else() {
    let mut s = dcc_store();
    ImageStore::target_meta_written(&mut s, &dcc_regs(), SLOT);
    s.contents.ledger.record_levels(TARGET, 0, 0, (0, 1));
    ImageStore::memory_write_unknown(&mut s);
    assert!(layer_unproven(&s, TARGET, 0));
    assert_eq!(s.refills.refill.alias3.dcc_unknown_write, 1);
    assert!(s.refills.refill.line().contains("alias_dcc_unknown_write: 1"));
    done(s);
    // No target with DCC words: nothing is counted.
    let mut s = dcc_store();
    ImageStore::memory_write_unknown(&mut s);
    assert_eq!(s.refills.refill.alias3.dcc_unknown_write, 0);
    done(s);
}

#[test]
fn alias08b_another_targets_dcc_words_and_the_dbs_words_over_a_targets_dcc_words_mark_it() {
    // Another colour target (slot 2) whose DCC range meets the first's: the first's next read decodes the new words.
    let mut s = dcc_store();
    ImageStore::target_meta_written(&mut s, &dcc_regs(), SLOT);
    s.contents.ledger.record_levels(TARGET, 0, 0, (0, 1));
    let other = TARGET + 0x40_0000;
    s.surf_insert(other, entry(other, rgba(128), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 1));
    s.link_overlaps(other);
    s.contents.ledger.record_levels(other, 0, 0, (0, 1));
    let mut r2 = dcc_regs();
    for (from, to) in [(0x28C60 + 0x3C * SLOT, 0x28C60 + 0x3C * 2), (0x28C70 + 0x3C * SLOT, 0x28C70 + 0x3C * 2), (0x28EC0 + 4 * SLOT, 0x28EC0 + 4 * 2),
        (0x28EE0 + 4 * SLOT, 0x28EE0 + 4 * 2), (0x28C94 + 0x3C * SLOT, 0x28C94 + 0x3C * 2)] {
        let v = ctx_reg(&r2, from);
        set(&mut r2, to, v);
    }
    set(&mut r2, 0x28C60 + 0x3C * 2, (other >> 8) as u32);
    set(&mut r2, 0x28C94 + 0x3C * 2, ((DCC_LO + 0x1000) >> 8) as u32);
    ImageStore::target_meta_written(&mut s, &r2, 2);
    assert!(layer_unproven(&s, TARGET, 0), "the other target's words are over this target's");
    assert_eq!(s.refills.refill.alias3.metadata_written, 1);
    assert!(!layer_unproven(&s, other, 0), "a target is not marked by its own words");
    done(s);
    // The DB's HTILE words over a target's DCC words (the DCC range is put by hand: the two metadata ranges share bytes).
    let (mut s, proof) = store(2, false, true);
    let (lo, hi) = htile(proof, 0);
    let target = 0x10c0_0000_00;
    s.surf_insert(target, rgba32(1, target));
    s.link_overlaps(target);
    s.contents.ledger.record_levels(target, 0, 0, (0, 1));
    s.aliases.color_meta.insert(target, (lo, hi));
    s.alias_depth_dependencies(DEPTH, (0, 2), vk::ImageAspectFlags::DEPTH);
    assert!(layer_unproven(&s, target, 0));
    assert_eq!(s.refills.refill.alias3.metadata_written, 1);
    done(s);
    // Words elsewhere: nothing.
    let (mut s, _) = store(2, false, true);
    s.surf_insert(0x10c0_0000_00, rgba32(1, 0x10c0_0000_00));
    s.contents.ledger.record_levels(0x10c0_0000_00, 0, 0, (0, 1));
    s.aliases.color_meta.insert(0x10c0_0000_00, (0x10d0_0000_00, 0x10d0_0001_00));
    s.alias_depth_dependencies(DEPTH, (0, 2), vk::ImageAspectFlags::DEPTH);
    assert!(!layer_unproven(&s, 0x10c0_0000_00, 0));
    assert_eq!(s.refills.refill.alias3.metadata_written, 0);
    done(s);
}

#[test]
fn alias08b_a_proven_fill_of_the_dcc_range_ends_proven_at_the_targets_bind() {
    // A compute DCC fast clear is a buffer write (marks the target whole) and a pending fill; the bind's `meta_clear` ends in
    // `after_meta_clear`, which takes the mark away (the target holds the clear's value then).
    let mut s = dcc_store();
    ImageStore::target_meta_written(&mut s, &dcc_regs(), SLOT);
    s.contents.ledger.record_levels(TARGET, 0, 0, (0, 1));
    let r = GuestRange { base: DCC_LO, len: DCC_HI - DCC_LO };
    ImageStore::memory_written(&mut s, r);
    ImageStore::meta_filled(&mut s, r, 0);
    assert!(layer_unproven(&s, TARGET, 0));
    assert!(!s.refills.meta.is_empty(), "the word waits for the bind");
    s.after_meta_clear(TARGET, Some((0, 0)));
    assert!(!layer_unproven(&s, TARGET, 0), "a proven fill of the whole range ends proven");
    done(s);
}

// ---- ALIAS-08c: the DCC extent from the registers' fields ---------------------------------------------------------------------------------

#[test]
fn alias08c_both_render_target_x_modes_have_an_extent_and_the_fields_the_registers_leave_open_are_counted_by_name() {
    // 64KB_R_X (27) and 4KB_R_X (23): the library's extent. (`dcc_regs`: ATTRIB3 = mode << 14 | resource type << 24 | PIPE_ALIGNED.)
    for mode in [27u32, 23] {
        let r = regs_with(dcc_regs(), 0x28EE0 + 4 * SLOT, (mode << 14) | (1 << 24) | (1 << 30));
        let (lo, hi) = color_meta_write_void(&r, SLOT).unwrap();
        assert!(hi != u64::MAX && hi > lo && lo == DCC_LO, "mode {mode}: {lo:#x}..{hi:#x}");
    }
    assert_eq!(color_meta_write_void(&dcc_regs(), SLOT), Some((DCC_LO, DCC_HI)), "the game's own range stays what it was");
    // ALIAS-08c-volume: a 3D target of 64KB_R_X is thin (`HwlIsThick` false), so its extent is the 2D rule over the depth: a proven range.
    let r3 = regs_with(dcc_regs(), 0x28EE0 + 4 * SLOT, (27 << 14) | (2 << 24) | (1 << 30));
    let (lo3, hi3) = color_meta_write_void(&r3, SLOT).unwrap();
    assert!(hi3 != u64::MAX && hi3 > lo3, "{lo3:#x}..{hi3:#x}");
    // The fields that stay open: a named count each, no mark, no range.
    let open = [
        ("sw_var_r_x", (31u32 << 14) | (1 << 24) | (1 << 30)),
        ("sw_mode_not_rt_opt", (9 << 14) | (1 << 24) | (1 << 30)),
        // (A 3D target of the thin 64KB_R_X mode is sized, below; 4KB_R_X is not in the library's 3D mode mask.)
        ("resource_3d", (23 << 14) | (2 << 24) | (1 << 30)),
        ("resource_type", (27 << 14) | (3 << 24) | (1 << 30)),
        ("dcc_meta_linear_with_dcc", (27 << 14) | (1 << 24) | (1 << 30) | (1 << 13)),
    ];
    for (field, a3) in open {
        let mut s = dcc_store();
        let r = regs_with(dcc_regs(), 0x28EE0 + 4 * SLOT, a3);
        ImageStore::target_meta_written(&mut s, &r, SLOT);
        assert_eq!(s.refills.refill.alias3.dcc_extent_unproven, 1, "{field}");
        // A spec the registers do not prove at all (a volume, another resource type, linear metadata) is the shape; the fields beside it name themselves.
        let named = s.refills.refill.line().contains(&format!("alias_dcc_extent_unproven_{field}: 1")) || s.refills.refill.line().contains("alias_dcc_extent_unproven_shape: 1");
        assert!(named, "{field}: {}", s.refills.refill.line());
        assert!(s.aliases.color_meta.is_empty() && !layer_unproven(&s, DCC_LO, 0), "{field}");
        done(s);
    }
    // A proven extent counts no field.
    let mut s = dcc_store();
    ImageStore::target_meta_written(&mut s, &dcc_regs(), SLOT);
    assert!(!s.refills.refill.line().contains("alias_dcc_extent_unproven"));
    done(s);
}

// ---- ALIAS-07b: HTILE words by CP fill, colour draw or dispatch, read aspect by aspect ----------------------------------------------------

#[test]
fn alias07b_a_cp_fill_is_a_pending_word_the_next_bind_reads() {
    let (mut s, _, t, m) = htile_store(2);
    let r = GuestRange { base: m.base, len: m.size.unwrap() };
    ImageStore::meta_filled(&mut s, r, 0xFFFC_000F);
    match s.refills.meta.find(r.base, r.base + r.len) {
        metaclear::Found::Whole(f) => assert_eq!((f.lo, f.hi, f.word), (r.base, r.base + r.len, 0xFFFC_000F)),
        other => panic!("{other:?}"),
    }
    // A fill of part of the words is partial, and a repeat replaces the word.
    ImageStore::meta_filled(&mut s, GuestRange { base: r.base, len: 0x40 }, 0x1234);
    assert!(matches!(s.refills.meta.find(r.base, r.base + r.len), metaclear::Found::Partial(f) if f.word == 0x1234));
    let _ = t;
    done(s);
}

#[test]
fn alias07b_a_colour_draw_that_writes_the_uncompressed_word_leaves_the_plane_standing_at_the_bind() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let (mut s, proof, t, m) = htile_store(2);
    ImageStore::arm_color_word(&mut s, &ps_regs(META), 0, UNCOMPRESSED_EXPORT, Some(true));
    assert_eq!(s.aliases.write_words, vec![(META, 0xFFFC_000F)], "the word the constant exports leave in every dword");
    s.mark_written_levels(META, 0, 0, (0, 1));
    ImageStore::disarm_color_words(&mut s);
    assert!(s.aliases.write_words.is_empty());
    assert!(layer_unproven(&s, DEPTH, 0) && layer_unproven(&s, DEPTH, 1), "until the bind the words are only owed: a read is unproven, by name");
    assert_eq!(s.aliases.htile_owed.get(&DEPTH), Some(&[0u32, 1].into_iter().collect()), "the layers the words alone marked");
    assert!(s.refills.refill.alias3.htile_word_owed >= 1);
    let (lo, hi) = (htile(proof, 0).0, htile(proof, 1).1);
    assert!(matches!(s.refills.meta.find(lo, hi), metaclear::Found::Whole(f) if f.word == 0xFFFC_000F), "{:?}", s.refills.meta.find(lo, hi));
    // The bind reads it: Mesa HTILE_Z_UNCOMPRESSED, the plane's bytes are the data: both layers lifted, the fill taken.
    let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
    let (mut rec, mut sink) = (NoteRecorder::default(), Sink);
    s.meta_clear(&mut Io { arena: &arena, rec: &mut rec, holes: &mut sink }, &t, m).unwrap();
    assert!(!layer_unproven(&s, DEPTH, 0) && !layer_unproven(&s, DEPTH, 1), "the plane bytes stand");
    assert_eq!(s.refills.refill.alias3.htile_plain_lifted, 1);
    assert!(s.refills.meta.is_empty());
    assert!(s.aliases.htile_owed.get(&DEPTH).is_none_or(|o| o.is_empty()));
    done(s);
}

#[test]
fn alias07b_an_image_a_command_wrote_or_a_marked_plane_keeps_the_mark_and_a_word_no_rule_reads_is_counted_by_value() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // The image was written by a command: its plane bytes are not its contents (the DB wrote them compressed): the mark stays.
    let (mut s, _, t, m) = htile_store(2);
    s.active.surfaces.get_mut(&DEPTH).unwrap().native_made = true;
    ImageStore::arm_color_word(&mut s, &ps_regs(META), 0, UNCOMPRESSED_EXPORT, Some(true));
    s.mark_written_levels(META, 0, 0, (0, 1));
    ImageStore::disarm_color_words(&mut s);
    let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
    let (mut rec, mut sink) = (NoteRecorder::default(), Sink);
    s.meta_clear(&mut Io { arena: &arena, rec: &mut rec, holes: &mut sink }, &t, m).unwrap();
    assert!(layer_unproven(&s, DEPTH, 0) && layer_unproven(&s, DEPTH, 1));
    assert_eq!(s.refills.refill.alias3.htile_plain_lifted, 0);
    assert_eq!(s.refills.refill.alias3.htile_other.iter().filter(|o| o.1 != 0).count(), 1, "the uncompressed word of an image no rule can read is counted");
    done(s);
    // Another mark of the partner (a write of the depth plane) forgets that the words were the only reason.
    let (mut s, _, t, m) = htile_store(2);
    ImageStore::arm_color_word(&mut s, &ps_regs(META), 0, UNCOMPRESSED_EXPORT, Some(true));
    s.mark_written_levels(META, 0, 0, (0, 1));
    ImageStore::disarm_color_words(&mut s);
    s.take_from_partner(DEPTH, Marks::Whole);
    assert!(s.aliases.htile_owed.get(&DEPTH).is_none());
    let (mut rec, mut sink) = (NoteRecorder::default(), Sink);
    s.meta_clear(&mut Io { arena: &arena, rec: &mut rec, holes: &mut sink }, &t, m).unwrap();
    assert!(layer_unproven(&s, DEPTH, 0));
    done(s);
    // A word that is neither the clear word nor the uncompressed word: counted by its value (at most 8 values, the rest one line).
    let (mut s, _, t, m) = htile_store(2);
    s.refills.meta.add(m.base, m.base + m.size.unwrap(), 0x1234_5678);
    let (mut rec, mut sink) = (NoteRecorder::default(), Sink);
    s.meta_clear(&mut Io { arena: &arena, rec: &mut rec, holes: &mut sink }, &t, m).unwrap();
    assert!(s.refills.refill.line().contains("alias_htile_word_other 0x12345678: 1"), "{}", s.refills.refill.line());
    for w in 0..10u32 {
        s.refills.refill.alias3.note_other_word(0x100 + w);
    }
    let line = s.refills.refill.line();
    assert_eq!(line.matches("alias_htile_word_other 0x").count(), 8);
    assert!(line.contains("alias_htile_word_other +3 more"), "{line}");
    done(s);
}

// ---- ALIAS-07c: a colour draw's constant export, every register that decides the bytes --------------------------------------------------------

#[test]
fn alias07c_each_register_that_changes_the_bytes_is_a_named_refusal_and_nothing_is_armed() {
    let refused = |regs: Regs, cover: Option<bool>, export: (bool, u8, [u32; 4])| -> [u64; 8] {
        let (mut s, ..) = htile_store(2);
        ImageStore::arm_color_word(&mut s, &regs, 0, export, cover);
        assert!(s.aliases.write_words.is_empty());
        let n = s.refills.refill.alias3.ps_word_refused;
        done(s);
        n
    };
    let names = alias::ps_word_refusals();
    let at = |why: &str| names.iter().position(|n| *n == why).unwrap();
    let one = |slot: usize| { let mut a = [0u64; 8]; a[slot] = 1; a };
    assert_eq!(refused(regs_with(ps_regs(META), 0x28C70, (10 << 2) | (4 << 8) | (1 << 28)), Some(true), UNCOMPRESSED_EXPORT), one(at("dcc_on")), "DCC on: the bytes are compression blocks");
    assert_eq!(refused(regs_with(ps_regs(META), 0x28780, 1 << 30), Some(true), UNCOMPRESSED_EXPORT), one(at("blend_or_rop")), "blending");
    assert_eq!(refused(regs_with(ps_regs(META), 0x28808, (1 << 4) | (0x33 << 16)), Some(true), UNCOMPRESSED_EXPORT), one(at("blend_or_rop")), "ROP3 other than COPY");
    assert_eq!(refused(regs_with(ps_regs(META), 0x28808, (2 << 4) | (0xCC << 16)), Some(true), UNCOMPRESSED_EXPORT), one(at("blend_or_rop")), "CB mode other than NORMAL");
    assert_eq!(refused(regs_with(ps_regs(META), 0x28238, 0x7), Some(true), UNCOMPRESSED_EXPORT), one(at("mask_or_downconvert")), "target mask leaves a channel out");
    assert_eq!(refused(regs_with(ps_regs(META), 0x2823C, 0x7), Some(true), UNCOMPRESSED_EXPORT), one(at("mask_or_downconvert")), "shader mask leaves a channel out");
    assert_eq!(refused(regs_with(ps_regs(META), 0x28754, 1), Some(true), UNCOMPRESSED_EXPORT), one(at("mask_or_downconvert")), "SX down-convert");
    assert_eq!(refused(ps_regs(META), None, UNCOMPRESSED_EXPORT), one(at("cover_unproven")), "the draw's cover is not proven");
    assert_eq!(refused(ps_regs(META), Some(false), UNCOMPRESSED_EXPORT), one(at("cover_unproven")), "the draw does not cover its target");
    // 8-bit UNORM 0.5: not a bit copy (only the endpoints of the conversion are exact).
    assert_eq!(refused(regs_with(ps_regs(META), 0x28C70, (10 << 2)), Some(true), (false, 0xF, [0.5f32.to_bits(), 0, 0, 0])), one(at("format_inexact")));
    // An export format that is not the form of its exports (32_AR with 32-bit exports of four components).
    assert_eq!(refused(regs_with(ps_regs(META), 0x28714, 3), Some(true), UNCOMPRESSED_EXPORT), one(at("format_inexact")));
    // A texel of 8 bytes whose dwords differ is not one word.
    let rg32 = regs_with(ps_regs(META), 0x28C70, (11 << 2) | (4 << 8));
    assert_eq!(refused(regs_with(rg32, 0x28714, 2), Some(true), (false, 0x3, [1, 2, 0, 0])), one(at("not_uniform")));
}

#[test]
fn alias07c_a_draw_whose_target_has_no_depth_partner_arms_nothing_and_counts_nothing() {
    let mut s = NativeImages::new();
    s.surf_insert(META, entry(META, rgba(128), vk::Format::R8G8B8A8_UINT, Made::Color, 1, 1));
    s.link_overlaps(META);
    ImageStore::arm_color_word(&mut s, &ps_regs(META), 0, UNCOMPRESSED_EXPORT, Some(true));
    ImageStore::arm_color_word(&mut s, &ps_regs(0x7000_0000), 0, UNCOMPRESSED_EXPORT, Some(true));
    assert!(s.aliases.write_words.is_empty());
    assert_eq!(s.refills.refill.alias3, Default::default());
    done(s);
}

#[test]
fn alias07c_a_surface_whose_layout_has_padding_is_not_one_word_everywhere() {
    // A 64x64 RGBA8 target in a 64 KiB mode pads its slice: the draw wrote 16 KiB of it, so the other bytes hold nothing it said.
    let r = depth_only_regs(2);
    let (d, ..) = depth_of(&r, 2);
    let mut s = NativeImages::new();
    s.surf_insert(DEPTH, d);
    s.surf_insert(META, entry(META, rgba(64), vk::Format::R8G8B8A8_UINT, Made::Color, 1, 1));
    s.link_overlaps(DEPTH);
    s.link_overlaps(META);
    ImageStore::arm_color_word(&mut s, &ps_regs(META), 0, UNCOMPRESSED_EXPORT, Some(true));
    s.mark_written_levels(META, 0, 0, (0, 1));
    ImageStore::disarm_color_words(&mut s);
    assert!(s.refills.meta.is_empty(), "no word is owed");
    assert_eq!(s.refills.refill.alias3.ps_word_refused.iter().sum::<u64>(), 1);
    assert!(layer_unproven(&s, DEPTH, 0), "the layer keeps today's mark");
    done(s);
}

// ---- ALIAS-09a: a depth target's stencil write over a colour partner ------------------------------------------------------------------------

/// The store of `layers` depth layers with a plain stencil plane, and a colour partner over the stencil plane's layer `layer`.
fn stencil_store(layers: u32, layer: u32) -> (NativeImages, DepthLayout, u64) {
    let (mut s, proof) = store(layers, true, false);
    let l = proof.stencil.unwrap().layers_range(layer, 1).unwrap();
    s.surf_insert(l.base, rgba32(1, l.base));
    s.link_overlaps(l.base);
    s.contents.ledger.record_levels(l.base, 0, 0, (0, 1));
    (s, proof, l.base)
}

#[test]
fn alias09a_a_stencil_write_over_a_colour_partner_owes_its_cells_the_planes_bytes() {
    let (mut s, proof, q) = stencil_store(2, 1);
    let l1 = proof.stencil.unwrap().layers_range(1, 1).unwrap();
    s.alias_depth_dependencies(DEPTH, (1, 1), vk::ImageAspectFlags::STENCIL);
    assert!(!layer_unproven(&s, q, 0), "owed, not marked");
    assert_eq!(marked(&s, q), vec![(0, 0)]);
    assert_eq!(s.refills.refill.record(q).unwrap().alias(), &[(l1.base, l1.base + l1.len, DEPTH)], "the writer is the depth image, the span the plane's layer");
    assert!(s.is_stencil_span(DEPTH, l1.base, l1.base + l1.len));
    assert_eq!(s.refills.refill.alias3.stencil_owed, 1);
    assert!(s.refills.refill.line().contains("alias_stencil_owed: 1"));
    // The refill plan syncs no layer for it (the plane is written back by the stencil aspect copy at the start of the refill).
    let rec = s.refills.refill.record(q).unwrap();
    assert!(!s.alias_meets_syncable(rec, s.active.surfaces.get(&q).unwrap(), 0, 0));
    done(s);
}

#[test]
fn alias09a_a_plane_that_is_tiled_has_a_hole_or_a_partner_that_is_not_colour_keeps_todays_mark() {
    // HTILE over the stencil plane (tiled): not a plain plane.
    let (mut s, _, q) = stencil_store(2, 1);
    let (tiled, _) = depth(2, true, true);
    s.active.surfaces.insert(DEPTH, tiled);
    s.alias_depth_dependencies(DEPTH, (1, 1), vk::ImageAspectFlags::STENCIL);
    assert!(s.refills.refill.record(q).is_none());
    assert_eq!(s.refills.refill.alias3.stencil_owed, 0);
    done(s);
    // A stencil that holds a hole (not proven).
    let (mut s, _, q) = stencil_store(2, 1);
    s.active.surfaces.get_mut(&DEPTH).unwrap().stencil_hole = true;
    s.alias_depth_dependencies(DEPTH, (1, 1), vk::ImageAspectFlags::STENCIL);
    assert!(layer_unproven(&s, q, 0));
    assert!(s.refills.refill.record(q).is_none());
    done(s);
    // The stencil write that names the depth aspect only reaches no stencil plane.
    let (mut s, _, q) = stencil_store(2, 1);
    s.alias_depth_dependencies(DEPTH, (1, 1), vk::ImageAspectFlags::DEPTH);
    assert!(!layer_unproven(&s, q, 0));
    assert_eq!(s.refills.refill.alias3.stencil_owed, 0);
    done(s);
}

// ---- ALIAS-09b: a colour or compute write over a depth image's plain stencil layers ------------------------------------------------------------

#[test]
fn alias09b_a_write_that_covers_a_stencil_layer_whole_owes_the_layer_and_does_not_mark_the_depth() {
    let (mut s, proof, w) = stencil_store(2, 0);
    // The writer's cell is one layer's stride of the plane: exactly the plane's layer 0.
    let run = proof.stencil.unwrap().layers_range(0, 1).unwrap();
    s.mark_written_levels(w, 0, 0, (0, 1));
    assert!(!layer_unproven(&s, DEPTH, 0) && !layer_unproven(&s, DEPTH, 1), "the depth plane is not touched by a stencil debt");
    assert!(s.refills.refill.record(DEPTH).unwrap().cells().is_empty(), "no depth cell is owed");
    assert_eq!(s.refills.refill.record(DEPTH).unwrap().alias(), &[(run.base, run.base + run.len, w)]);
    assert!(s.stencil_debt(DEPTH));
    assert_eq!(s.refills.refill.alias3.stencil_owed, 1);
    assert_eq!(s.refills.refill.alias3.stencil_plane_kept, 0);
    // The depth's own refill plan serves nothing for it: a stencil debt never refills the depth plane.
    let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
    assert_eq!(s.refill_plan(&arena, DEPTH, (0, 0), (0, 2), TransferCaps::of_device(true), &|| true).map(|p| p.is_none()), Ok(true));
    // A writer that leaves forfeits the debt: today's mark, of the layer the debt named only.
    s.alias_source_left(w);
    assert!(layer_unproven(&s, DEPTH, 0) && !layer_unproven(&s, DEPTH, 1), "the writer left: the layer keeps today's mark");
    assert!(!s.stencil_debt(DEPTH));
    assert!(s.refills.refill.record(DEPTH).is_none_or(|r| r.alias().is_empty()));
    done(s);
    // A writer of two layers covers two layers of the plane: one run, counted per layer.
    let (mut s, proof) = store(2, true, false);
    let both = proof.stencil.unwrap().layers_range(0, 2).unwrap();
    s.surf_insert(both.base, rgba32(2, both.base));
    s.link_overlaps(both.base);
    s.contents.ledger.record_levels(both.base, 0, 0, (0, 2));
    s.mark_written_levels(both.base, 0, 0, (0, 2));
    assert!(!layer_unproven(&s, DEPTH, 0) && !layer_unproven(&s, DEPTH, 1));
    assert_eq!(s.refills.refill.record(DEPTH).unwrap().alias(), &[(both.base, both.base + both.len, both.base)]);
    assert_eq!(s.refills.refill.alias3.stencil_owed, 2);
    done(s);
}

#[test]
fn alias09b_a_write_of_part_of_a_layer_a_tiled_plane_or_a_hole_keeps_todays_mark() {
    // Part of the layer (the writer's 16 KiB cell starts in the middle of the only 4 KiB layer): from ALIAS-09-part it is served in three steps, owed the
    // bytes the write put on the layer (`alias09_part_*` in `alias_handoff5`); a layer with no proven contents keeps today's mark, and so does a layer with
    // another writer's debt on it.
    let (mut s, proof) = store_unrecorded(1, true, false);
    let l0 = proof.stencil.unwrap().layers_range(0, 1).unwrap();
    let at = l0.base + l0.len / 2;
    // Unproven contents: a hole at creation and nothing recorded over it (a recorded layer is proven whatever the hole: `ledger::unproven_name`).
    s.unprove_shared(DEPTH);
    s.surf_insert(at, rgba32(1, at));
    s.link_overlaps(at);
    s.mark_written_levels(at, 0, 0, (0, 1));
    assert!(layer_unproven(&s, DEPTH, 0));
    assert!(s.refills.refill.record(DEPTH).is_none());
    assert_eq!(s.refills.refill.alias3.stencil_owed, 0);
    assert_eq!(s.refills.refill.alias3.stencil_part_served, 0);
    assert_eq!(s.refills.refill.alias3.stencil_plane_kept, 1);
    assert_eq!(s.refills.refill.alias3.stencil_part_layer, 1);
    assert!(s.refills.refill.line().contains("alias_stencil_part_layer: 1"));
    done(s);
    // A stencil hole.
    let (mut s, proof, w) = stencil_store(2, 0);
    let _ = proof;
    s.active.surfaces.get_mut(&DEPTH).unwrap().stencil_hole = true;
    s.mark_written_levels(w, 0, 0, (0, 1));
    assert!(layer_unproven(&s, DEPTH, 0));
    assert!(s.refills.refill.record(DEPTH).is_none());
    done(s);
    // Tiled stencil (HTILE on the plane).
    let (mut s, proof, w) = stencil_store(2, 0);
    let _ = proof;
    s.active.surfaces.insert(DEPTH, depth(2, true, true).0);
    s.mark_written_levels(w, 0, 0, (0, 1));
    assert!(layer_unproven(&s, DEPTH, 0));
    assert!(s.refills.refill.record(DEPTH).is_none());
    assert_eq!(s.refills.refill.alias3.stencil_owed, 0);
    done(s);
}

#[test]
fn alias09b_a_stencil_debt_alone_keeps_its_record_through_a_clear_and_a_plane_refill_without_cells() {
    let (mut s, _, w) = stencil_store(2, 0);
    s.mark_written_levels(w, 0, 0, (0, 1));
    assert!(s.stencil_debt(DEPTH));
    // Cells cleared, a record of no cell: the debt stays (the alias span names it).
    s.refill_cleared(DEPTH, 0, 0, (0, 2));
    assert!(s.stencil_debt(DEPTH), "a clear of the depth cells leaves the stencil debt");
    s.prune_record(DEPTH);
    assert!(s.stencil_debt(DEPTH));
    // The debt dropped by its span: the record goes.
    let plane = s.own_stencil_plane(DEPTH).unwrap();
    s.refills.refill.stale.get_mut(&DEPTH).unwrap().alias_subtract(plane.base, plane.base + plane.len);
    s.prune_record(DEPTH);
    assert!(s.refills.refill.record(DEPTH).is_none());
    done(s);
}

#[test]
fn alias09_no_stencil_plane_changes_nothing() {
    // A depth image without a stencil plane, a write over its depth plane: the counts of this pass stay zero.
    let (mut s, proof) = store(2, false, false);
    s.alias_handoff(W, DEPTH, &[plane(proof, 0), plane(proof, 1)]);
    assert_eq!(s.refills.refill.alias3.stencil_owed, 0);
    assert_eq!(s.refills.refill.alias3.stencil_plane_kept, 0);
    assert!(!s.stencil_debt(DEPTH));
    done(s);
}

#[test]
fn fixdwb1_stencil_alias_and_buffer_keep_a_newer_four_byte_store() {
    use super::refill::Arn;
    use crate::gpu::native_frame::images::alias::stencil_home::StencilSync;

    let (mut s, proof) = store(1, true, false);
    let layer = proof.stencil.unwrap().layer_range(0).unwrap();
    let (lo, hi) = (layer.base, layer.base + layer.len);
    let a = Arn::new(lo, layer.len as usize);
    s.alias_depth_dependencies_with(DEPTH, (0, 1), vk::ImageAspectFlags::STENCIL, true);
    let store = GuestRange { base: lo + 8, len: 4 };
    struct Pending(Option<GuestRange>);
    impl Arena for Pending {
        fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err(hole::ARENA_GAP) }
        fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { Err(hole::ARENA_GAP) }
        fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
        fn gpu_written(&self, _: GuestRange) -> bool { true }
        fn gpu_pending_write_pieces(&self, _: GuestRange) -> Option<Vec<(u64, u64)>> {
            self.0.map(|r| vec![(r.base, r.base + r.len)])
        }
    }
    let pending = Pending(Some(store));
    assert_eq!(s.stencil_aux_refusal(&pending, DEPTH, layer), Some((lo, name::IMAGE_TWO_HOMES)));
    a.record_device_write(store);
    ImageStore::memory_written(&mut s, store);

    // Create the colour alias after the stencil and buffer writes, from their two recorded homes.
    s.surf_insert(lo, rgba32(1, lo));
    s.link_overlaps(lo);
    let marks = s.marks_at_creation(lo).expect("the stencil owner reaches the colour alias");
    assert!(matches!(s.creation_handoff(lo, marks), Marks::Cells(cells) if cells.is_empty()));
    let windows = vec![(lo, lo + 8), (lo + 12, hi)];
    let expected = vec![StencilSync { base: DEPTH, layers: vec![(0, Some(windows.clone()))] }];
    let alias = s.stencil_alias_sync_plan(&a, lo, &[(lo, hi)]).unwrap();
    assert_eq!(alias, expected);
    assert_eq!(s.stencil_sync_plan(&a, layer), expected);
    assert_eq!(s.stencil_sync_plan(&pending, layer), expected);
    assert_eq!(s.stencil_aux_refusal(&Pending(None), DEPTH, layer), Some((lo, name::IMAGE_TWO_HOMES)));
    let mut bytes = vec![0; layer.len as usize];
    let new = [0x11, 0x22, 0x33, 0x44];
    bytes[8..12].copy_from_slice(&new);
    // Apply the exact windows the writer sends to the tile kernel and to the recorder.
    for (start, end) in windows {
        bytes[(start - lo) as usize..(end - lo) as usize].fill(0xA5);
        let r = GuestRange { base: start, len: end - start };
        a.record_device_write(r);
        s.homes_memory_written(r);
    }
    assert_eq!(&bytes[8..12], &new);
    assert!(bytes[..8].iter().chain(&bytes[12..]).all(|&v| v == 0xA5));
    assert!(s.stencil_alias_sync_plan(&a, lo, &[(lo, hi)]).unwrap().is_empty());
    assert_eq!(s.stencil_aux_refusal(&a, DEPTH, layer), None);
    assert!(s.stencil_sync_plan(&a, layer).is_empty(), "the buffer reader needs no second copy");

    let f = FrameStart { frame: 1, changed: Default::default(), prev: Default::default(), memory: Default::default() };
    s.begin_write_frame(&f);
    let next = Arn::new(lo, layer.len as usize);
    assert_eq!(s.stencil_aux_refusal(&next, DEPTH, layer), None);
    assert!(s.stencil_sync_plan(&next, layer).is_empty(), "the next arena has no stale copy to export");
    done(s);
}

/// Needs a device: `cargo test ... stencil_aspect_round_trip_on_the_device -- --ignored --nocapture`. A 1920x1080 `D32_SFLOAT_S8_UINT` image has a
/// pattern written to its stencil aspect; `stencil_write_back` writes the aspect to the arena in the plane's guest layout (the arena's bytes are the
/// pattern run through `tile_mip`, the layout's own tiling); a second image of the same shape is then filled by `stencil_refill` (ALIAS-09b), once from the
/// arena's device bytes and once from its CPU bytes, and each reads back the pattern. The device name and the milliseconds of each fence are printed.
#[test]
#[ignore]
fn stencil_aspect_round_trip_on_the_device() {
    use crate::gpu::native_frame::issue::arena::Written;
    use crate::gpu::native_frame::issue::barrier::VkRecorder;
    use std::sync::Arc;
    crate::gpu::vk::init().unwrap();
    let c = ctx();
    assert!(crate::gpu::native_frame::gpudetile::available() && crate::gpu::native_frame::gpudetile::tile_available());
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
    struct Dev {
        buf: vk::Buffer,
        base: u64,
        total: u64,
        w: Arc<Written>,
    }
    impl Arena for Dev {
        fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
            (r.base >= self.base && r.base + r.len <= self.base + self.total).then(|| BufRef { buffer: self.buf, offset: r.base - self.base, len: r.len }).ok_or("arena_gap")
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
    let mut r = db(true, false);
    set(&mut r, 0x2801C, (1079 << 16) | 1919);
    set(&mut r, 0x28044, 1 | (24 << 4));
    // The fixture's stencil plane lies 8 MB past the depth plane (made for 64x64 images); a 1080p depth plane is 8.3 MB, so the stencil plane
    // goes 32 MB past it.
    let far = DEPTH + 0x200_0000;
    for (low, high) in [(0x2804C, 0x2806C), (0x28054, 0x28074)] {
        set(&mut r, low, (far >> 8) as u32);
        set(&mut r, high, (far >> 40) as u32);
    }
    let (proto, _, t, _) = depth_of(&r, 1);
    let aspect = proto.aspect;
    let (plane, layout) = alias::stencil::plain_stencil(&proto).expect("a plain 1080p stencil plane");
    let sr = plane.range();
    let (w, h) = (t.width, t.height);
    let texels = (layout.mips[0].texel_w as usize) * (layout.mips[0].texel_h as usize);
    assert_eq!((layout.mips[0].texel_w, layout.mips[0].texel_h), (w, h));
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let pattern: Vec<u8> = (0..texels).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x >> 24) as u8 }).collect();
    let mut tiled = vec![0u8; layout.slice_size as usize];
    layout.tile_mip(&pattern, 0, 0, &mut tiled).expect("tile_mip");
    let make_image = || {
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::D32_SFLOAT_S8_UINT)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { c.device.create_image(&ci, None) }.unwrap();
        let memory = c.alloc(unsafe { c.device.get_image_memory_requirements(image) }, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap();
        unsafe { c.device.bind_image_memory(image, memory, 0) }.unwrap();
        (image, memory)
    };
    let store_of = |image: vk::Image, memory: vk::DeviceMemory| {
        let mut e = depth_of(&r, 1).0;
        e.image = image;
        e.memory = memory;
        let mut s = NativeImages::new();
        s.refills.transfer_caps = Some(TransferCaps::of_device(true));
        s.surf_insert(DEPTH, e);
        s
    };
    let stencil_copy = |buffer_offset: u64| {
        [vk::BufferImageCopy::default()
            .buffer_offset(buffer_offset)
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::STENCIL, mip_level: 0, base_array_layer: 0, layer_count: 1 })
            .image_extent(vk::Extent3D { width: w, height: h, depth: 1 })]
    };
    println!("device: {}", c.device_name);
    // The arena over the plane's bytes, zero before the write back (the layout's padding stays zero).
    let (abuf, _, ap) = c.host_buffer(sr.len + 64, usage).unwrap();
    unsafe { std::ptr::write_bytes(ap, 0, sr.len as usize) };
    let written = Arc::new(Written::default());
    let dev = Dev { buf: abuf, base: sr.base, total: sr.len, w: written.clone() };
    // A: the pattern into image A's stencil aspect, then the write back.
    let (img_a, mem_a) = make_image();
    let (pbuf, _, pp) = c.host_buffer(texels as u64 + 16, usage).unwrap();
    unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), pp, texels) };
    let mut rec = VkRecorder::new(vec![(abuf, sr.base, sr.len + 64)], written.clone()).unwrap();
    rec.image_use(img_a, aspect, Use::TransferDst);
    unsafe { c.device.cmd_copy_buffer_to_image(rec.cmd(), pbuf, img_a, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &stencil_copy(0)) };
    let mut a = store_of(img_a, mem_a);
    let mut sink = Sink;
    a.stencil_write_back(&mut Io { arena: &dev, rec: &mut rec, holes: &mut sink }, DEPTH, 0, 1).expect("stencil_write_back");
    let t0 = std::time::Instant::now();
    rec.submit_wait().unwrap();
    println!("stencil write back, {w}x{h} one layer: fence {:.2} ms", t0.elapsed().as_secs_f64() * 1e3);
    let arena_bytes = unsafe { std::slice::from_raw_parts(ap, tiled.len()) };
    let first = arena_bytes.iter().zip(tiled.iter()).position(|(g, w)| g != w);
    assert!(first.is_none(), "the arena holds the pattern tiled in the plane's layout: first difference at byte {first:?}");
    assert_eq!(a.refills.refill.alias3.stencil_written_back, 1);
    // B: a second image refilled from the arena's device bytes (the write back made them the device's).
    let read_back = |image: vk::Image, rec: &mut VkRecorder| -> Vec<u8> {
        rec.image_use(image, aspect, Use::TransferSrc);
        let (rbuf, _, rp) = c.host_buffer(texels as u64 + 16, usage).unwrap();
        unsafe { c.device.cmd_copy_image_to_buffer(rec.cmd(), image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rbuf, &stencil_copy(0)) };
        let t0 = std::time::Instant::now();
        rec.submit_wait().unwrap();
        println!("read back: fence {:.2} ms", t0.elapsed().as_secs_f64() * 1e3);
        unsafe { std::slice::from_raw_parts(rp, texels) }.to_vec()
    };
    let (img_b, mem_b) = make_image();
    let mut b = store_of(img_b, mem_b);
    b.alias_owe(W, DEPTH, &[(sr.base, sr.base + sr.len)], BTreeSet::new());
    assert!(b.stencil_debt(DEPTH));
    let mut rec = VkRecorder::new(vec![(abuf, sr.base, sr.len + 64)], written.clone()).unwrap();
    b.stencil_refill(&mut Io { arena: &dev, rec: &mut rec, holes: &mut sink }, DEPTH).expect("stencil_refill (device route)");
    assert!(!b.stencil_debt(DEPTH) && b.refills.refill.alias3.stencil_filled == 1);
    let back = read_back(img_b, &mut rec);
    assert!(back == pattern, "device route: image B's stencil aspect differs at byte {:?}", back.iter().zip(pattern.iter()).position(|(g, w)| g != w));
    // C: the arena's CPU bytes (nothing the device wrote).
    let (img_c, mem_c) = make_image();
    let mut cs = store_of(img_c, mem_c);
    cs.alias_owe(W, DEPTH, &[(sr.base, sr.base + sr.len)], BTreeSet::new());
    let mut bytes = vec![0u8; sr.len as usize];
    bytes[..tiled.len()].copy_from_slice(&tiled);
    let cpu = OneRun { base: sr.base, bytes, save_holes: Vec::new() };
    let mut rec = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
    cs.stencil_refill(&mut Io { arena: &cpu, rec: &mut rec, holes: &mut sink }, DEPTH).expect("stencil_refill (cpu route)");
    let back = read_back(img_c, &mut rec);
    assert!(back == pattern, "cpu route: image C's stencil aspect differs at byte {:?}", back.iter().zip(pattern.iter()).position(|(g, w)| g != w));
    for (mut st, image, memory) in [(a, img_a, mem_a), (b, img_b, mem_b), (cs, img_c, mem_c)] {
        st.active.surfaces.clear();
        unsafe {
            c.wait_idle();
            bindless::destroy_owned_image(&c.device, image);
            c.device.free_memory(memory, None);
        }
    }
}

// ---- ALIAS-07b, part of each layer: the fill reached only some of the tiles' words -------------------------------------------------------

#[test]
fn alias07b_a_partial_fill_of_uncompressed_words_lifts_the_layers_the_words_alone_owe() {
    // A colour draw's uncompressed word over both layers' words; then only the first 16 words stay filled (a part of layer 0).
    let (mut s, _, t, m) = htile_store(2);
    ImageStore::arm_color_word(&mut s, &ps_regs(META), 0, UNCOMPRESSED_EXPORT, Some(true));
    s.mark_written_levels(META, 0, 0, (0, 1));
    ImageStore::disarm_color_words(&mut s);
    let size = m.size.unwrap();
    s.refills.meta.subtract(m.base + 0x40, m.base + size);
    assert!(matches!(s.refills.meta.find(m.base, m.base + size), metaclear::Found::Partial(_)));
    assert!(layer_unproven(&s, DEPTH, 0) && layer_unproven(&s, DEPTH, 1));
    let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
    let (mut rec, mut sink) = (NoteRecorder::default(), Sink);
    s.meta_clear(&mut Io { arena: &arena, rec: &mut rec, holes: &mut sink }, &t, m).unwrap();
    // No tile names a clear (no Vulkan call), the plane bytes of the tiles it names stand, the rest were never changed: the marks are lifted.
    assert!(!layer_unproven(&s, DEPTH, 0) && !layer_unproven(&s, DEPTH, 1), "{}", s.refills.refill.line());
    assert!(s.refills.meta.is_empty());
    assert!(s.refills.refill.alias3.htile_partial_refused.iter().all(|n| *n == 0));
    assert_eq!(s.refills.refill.alias3.htile_partial_rects, 0);
    done(s);
}

#[test]
fn alias07b_a_partial_fill_keeps_fill_partial_by_name_when_the_words_alone_do_not_owe_every_layer_or_the_layout_is_not_read() {
    let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
    // Nothing owed (no write put the words): the refusal as before, counted by its reason, the fill left pending.
    let (mut s, _, t, m) = htile_store(2);
    s.refills.meta.add(m.base, m.base + 0x40, 0xFFFC_000F);
    let (mut rec, mut sink) = (NoteRecorder::default(), Sink);
    s.meta_clear(&mut Io { arena: &arena, rec: &mut rec, holes: &mut sink }, &t, m).unwrap();
    assert!(layer_unproven(&s, DEPTH, 0), "fill_partial marks the image");
    assert!(!s.refills.meta.is_empty());
    assert!(s.refills.refill.line().contains("alias_htile_partial_not_owed_by_words: 1"), "{}", s.refills.refill.line());
    done(s);
    // A stencil-layout word, a bind of a slice subset: named, nothing taken.
    let (mut s, _, t, m) = htile_store(2);
    let size = m.size.unwrap();
    let MetaKind::Htile { depth_bits, stencil_clear, .. } = m.kind else { panic!("an HTILE bind") };
    let mut tiled = m;
    tiled.kind = MetaKind::Htile { depth_bits, stencil_clear, tile_stencil_disabled: false };
    let (mut rec, mut sink) = (NoteRecorder::default(), Sink);
    let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut sink };
    assert_eq!(s.htile_partial(&mut io, &t, tiled, None, m.base, size), Err("stencil_layout"));
    assert_eq!(s.htile_partial(&mut io, &t, m, Some((0, 1)), m.base, size), Err("slices"));
    assert!(s.refills.refill.line().contains("alias_htile_partial_stencil_layout: 1"));
    assert!(s.refills.refill.line().contains("alias_htile_partial_slices: 1"));
    done(s);
}

/// Needs a device: `cargo test ... htile_partial_clear_on_the_device -- --ignored --nocapture`. A 64x64 `D32_SFLOAT` image holds 0.25 everywhere;
/// a colour draw's word (the fast-clear word of depth 0.5) is written over the layer's HTILE words, then only the first 16 words stay filled; the bind
/// reads the tiles (`htile_partial`) and clears the rectangles the Vulkan way. Every texel of a tile whose word is in the filled part reads 0.5, every
/// other texel still 0.25.
#[test]
#[ignore]
fn htile_partial_clear_on_the_device() {
    use crate::gpu::native_frame::images::sparse::depth_remap::htile_offset;
    use crate::gpu::native_frame::issue::arena::Written;
    use crate::gpu::native_frame::issue::barrier::VkRecorder;
    use std::sync::Arc;
    crate::gpu::vk::init().unwrap();
    let c = ctx();
    let buffers = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    let mut r = depth_only_regs(1);
    set(&mut r, 0x2802C, 0.5f32.to_bits());
    let (mut e, _, t, m) = depth_of(&r, 1);
    assert_eq!(e.format, vk::Format::D32_SFLOAT);
    let (w, h) = (t.width, t.height);
    let texels = (w * h) as usize;
    let ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(e.format)
        .extent(vk::Extent3D { width: w, height: h, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    let image = unsafe { c.device.create_image(&ci, None) }.unwrap();
    let memory = c.alloc(unsafe { c.device.get_image_memory_requirements(image) }, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap();
    unsafe { c.device.bind_image_memory(image, memory, 0) }.unwrap();
    e.image = image;
    e.memory = memory;
    let aspect = e.aspect;
    let copy = [vk::BufferImageCopy::default()
        .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::DEPTH, mip_level: 0, base_array_layer: 0, layer_count: 1 })
        .image_extent(vk::Extent3D { width: w, height: h, depth: 1 })];
    let (pbuf, _, pp) = c.host_buffer(texels as u64 * 4, buffers).unwrap();
    for i in 0..texels {
        unsafe { *(pp as *mut f32).add(i) = 0.25 };
    }
    let mut rec = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
    rec.image_use(image, aspect, Use::TransferDst);
    unsafe { c.device.cmd_copy_buffer_to_image(rec.cmd(), pbuf, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &copy) };
    // The store: the depth image over the HTILE words a colour draw wrote (the clear word of depth 0.5), part of them left filled.
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::of_device(true));
    s.surf_insert(DEPTH, e);
    s.surf_insert(META, entry(META, rgba(128), vk::Format::R8G8B8A8_UINT, Made::Color, 1, 1));
    s.link_overlaps(DEPTH);
    s.link_overlaps(META);
    s.contents.ledger.record_levels(META, 0, 0, (0, 1));
    let word = metaclear::htile_word(0.5, false);
    let bytes = word.to_le_bytes().map(u32::from);
    ImageStore::arm_color_word(&mut s, &ps_regs(META), 0, (false, 0xF, bytes), Some(true));
    s.mark_written_levels(META, 0, 0, (0, 1));
    ImageStore::disarm_color_words(&mut s);
    let size = m.size.unwrap();
    s.refills.meta.subtract(m.base + 0x40, m.base + size);
    assert!(layer_unproven(&s, DEPTH, 0));
    let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
    let mut sink = Sink;
    s.meta_clear(&mut Io { arena: &arena, rec: &mut rec, holes: &mut sink }, &t, m).unwrap();
    assert!(s.refills.refill.alias3.htile_partial_refused.iter().all(|n| *n == 0), "{}", s.refills.refill.line());
    assert!(s.refills.refill.alias3.htile_partial_rects >= 1, "{}", s.refills.refill.line());
    assert!(!layer_unproven(&s, DEPTH, 0) && s.refills.meta.is_empty());
    rec.image_use(image, aspect, Use::TransferSrc);
    let (rbuf, _, rp) = c.host_buffer(texels as u64 * 4, buffers).unwrap();
    unsafe { c.device.cmd_copy_image_to_buffer(rec.cmd(), image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rbuf, &copy) };
    rec.submit_wait().unwrap();
    let back = unsafe { std::slice::from_raw_parts(rp as *const f32, texels) };
    let mut cleared = 0u32;
    for by in (0..h).step_by(8) {
        for bx in (0..w).step_by(8) {
            let word_in_part = (htile_offset(w, 1, 0, bx, by).unwrap() as u64) < 0x40;
            let want = if word_in_part { 0.5f32 } else { 0.25f32 };
            cleared += u32::from(word_in_part);
            for y in by..by + 8 {
                for x in bx..bx + 8 {
                    assert_eq!(back[(y * w + x) as usize].to_bits(), want.to_bits(), "texel ({x},{y}) of tile ({bx},{by})");
                }
            }
        }
    }
    println!("device: {}: {cleared} of 64 tiles cleared in {} rectangles", c.device_name, s.refills.refill.alias3.htile_partial_rects);
    assert!(cleared > 0 && cleared < 64);
    s.active.surfaces.clear();
}

/// ALIAS-09b: the sync of one stencil layer of the depth image being served (`Refill::sync_for`) is not refused for meeting that image's own plane;
/// a lost layer still refuses any other sync and a range that reaches past the plane.
#[test]
fn alias09b_the_sync_of_the_served_images_own_stencil_layer_is_not_refused_as_an_unserved_range() {
    let (mut s, proof, _) = stencil_store(2, 1);
    let plane = proof.stencil.unwrap();
    let l0 = plane.layers_range(0, 1).unwrap();
    let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
    assert_eq!(s.guest_sync_refusal_of(&arena, l0), None, "the untouched layer is already in the arena");
    s.stencil_lose_layers(DEPTH, 0..1);
    assert_eq!(s.guest_sync_refusal_of(&arena, l0), Some(name::IMAGE_GUEST_DEPTH_UNSERVED), "any other sync");
    s.refills.refill.sync_for = Some(DEPTH);
    assert_eq!(s.guest_sync_refusal_of(&arena, l0), None, "the served image's own plane");
    let past = GuestRange { base: l0.base, len: plane.range().len + 0x1000 };
    assert!(s.guest_sync_refusal_of(&arena, past).is_some(), "a range past the plane");
    s.refills.refill.sync_for = None;
    done(s);
}
