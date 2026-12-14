//! `images/metastate.rs` (ALIAS-12): what a buffer, CP, DMA or fill write owes a compressed surface depends on the metadata state the engine itself
//! recorded: plain (uncompressed words: the data bytes are texels), cleared (the fast clear the engine applied) or unknown (nothing proven: as before).
//! Plan and records only (no device).

use super::*;
use super::refill::{entry, layout_of, Arn};
use ash::vk::Handle;
use crate::gpu::native_frame::images::refill as owed;
use crate::gpu::native_frame::images::refill::metastate::{dcc_uncompressed, htile_uncompressed};

/// depth73 (dsport L4184): a native depth cell its own recorded write homes, with a skipped writer and the mark over its HTILE
/// alone, is served to a raw read and stays owed to every other use; an unrecorded cell or a data-plane write is refused as before.
#[test]
fn depth73_raw_read_of_native_depth_owes_nothing_for_a_metadata_only_write() {
    use crate::gpu::native_frame::images::ledger::homes::Home;
    for (case, recorded, data_write) in [("unrecorded", false, false), ("native", true, false), ("data_written", true, true)] {
        let (t, d) = super::depthslice4::attachment(&super::depthslice4::db(3, false, true, true)).unwrap();
        let mut images = super::depthslice4::store_for(t, d);
        let base = t.base;
        let frame = images.contents.frame_no;
        let held = images.active.surfaces.get_mut(&base).unwrap();
        held.touched = frame;
        held.metadata = true;
        images.retirement.live_retire = true;
        ImageStore::track_writers(&mut images);
        let range = d.dz().range();
        let meta = d.dz().htile_layers((0, 1)).expect("an HTILE depth plane");
        if recorded {
            let (lo, hi) = images.active.surfaces[&base].cell_span(0, 0).expect("a depth cell span");
            images.contents.ledger.record_plane_cover(base, (0, 0), (0, 1), &Must::Whole, true);
            images.contents.ledger.homes.put(lo, hi, Home::Cell { base, level: 0, layer: 0 }, 1);
        }
        images.homes_skipped_wrote(meta);
        images.refill_mark(meta);
        if data_write {
            images.homes_memory_written(range);
        }
        assert!(images.refill_view_owed(base, (0, 0), (0, 1)), "{case}: the mark stays for DB loads");
        let receipt = recorded && !data_write;
        assert_eq!(images.raw_depth_meta_only(base, (0, 0), (0, 1)), receipt, "{case}");
        let e = &images.active.surfaces[&base];
        let got = images.held_depth_texels(e, base, range, (0, 1), (0, 1), false);
        assert_eq!(got, if receipt { Ok(false) } else { Err(name::IMAGE_GUEST_BYTES_COMPRESSED) }, "{case}");
        images.active.surfaces.clear();
    }
}

const BASE: u64 = 0x10_0000;
/// The DCC bytes of the surface (a made-up place and size; the engine takes both from the target's registers).
const META: u64 = 0x80_0000;
const META_LEN: u64 = 0x1000;

fn range(a: u64, b: u64) -> GuestRange {
    GuestRange { base: a, len: b - a }
}

fn done(mut s: NativeImages) {
    s.active.surfaces.clear();
}

/// A compressed colour surface (its use said DCC is on) whose target bind told the store where its DCC lies.
fn compressed() -> (NativeImages, Arn) {
    let layout = layout_of(27, 56, 64, 64, 1, 2);
    let ss = layout.slice_size;
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(TransferCaps::default());
    s.surf_insert(BASE, entry(BASE, layout, vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 2));
    s.note_compression(BASE, true);
    s.meta_note_dcc(BASE, META, META_LEN);
    (s, Arn::new(BASE, 2 * ss as usize))
}

fn write(s: &mut NativeImages, arena: &Arn, a: u64, b: u64) {
    arena.record_device_write(range(a, b));
    ImageStore::memory_written(s, range(a, b));
}

fn plan(s: &NativeImages, arena: &Arn) -> Result<Option<owed::Plan>, &'static str> {
    s.refill_plan(arena, BASE, (0, 0), (0, 2), TransferCaps::default(), &|| true)
}

/// The fill of the metadata a dispatch the dataflow proved made.
fn fill(s: &mut NativeImages, a: u64, b: u64, word: u32) {
    ImageStore::meta_filled(s, range(a, b), word);
}

#[test]
fn the_words_that_mean_uncompressed_are_the_sources_words() {
    // Mesa DCC_UNCOMPRESSED: 0xFF in every byte; any other byte or a mixed word is a clear code or nothing.
    assert!(dcc_uncompressed(0xFFFF_FFFF));
    for word in [0, 0x4040_4040, 0x8080_8080, 0xC0C0_C0C0, 0x2020_2020, 0xFFFF_FF00, 0xFF00_FFFF] {
        assert!(!dcc_uncompressed(word), "{word:#x}");
    }
    // HTILE_Z_UNCOMPRESSED (no stencil in the HTILE): zmask 0xF, minz 0, maxz 0x3FFF.
    assert!(htile_uncompressed(0xFFFC_000F, false));
    // HTILE_ZS_UNCOMPRESSED (stencil in the HTILE): zmask 0xF, smem 0x3 (and sr0, sr1, the Z range).
    assert!(htile_uncompressed(0xFFFF_F3FF, true));
    assert!(htile_uncompressed(0xFFFF_F3FF, false));
    // A zmask 0xF word with smem 0 and stencil in the HTILE is still compressed stencil.
    assert!(!htile_uncompressed(0xFFFF_F0FF, true));
    assert!(!htile_uncompressed(0xFFFC_000F, true));
    // The fast-clear words (zmask 0) and a word whose zmask is not 0xF.
    for word in [0, 0x3FFF << 4, metaclear::htile_word(1.0, false), metaclear::htile_word(1.0, true), metaclear::htile_word(0.0, true), 0xFFFF_FFFE] {
        assert!(!htile_uncompressed(word, false), "{word:#x}");
        assert!(!htile_uncompressed(word, true), "{word:#x}");
    }
}

#[test]
fn a_whole_uncompressed_fill_makes_the_data_bytes_plain_and_the_cell_is_served() {
    for (what, meta_first) in [("metadata filled before the data write", true), ("data written before the metadata fill", false)] {
        let (mut s, a) = compressed();
        // Nothing proven: refused by name, as before.
        write(&mut s, &a, BASE + 8, BASE + 16);
        assert_eq!(plan(&s, &a).err(), Some(name::IMAGE_GUEST_BYTES_COMPRESSED), "{what}: no fill");
        done(s);
        let (mut s, a) = compressed();
        if meta_first {
            fill(&mut s, META, META + META_LEN, 0xFFFF_FFFF);
            write(&mut s, &a, BASE + 8, BASE + 16);
        } else {
            write(&mut s, &a, BASE + 8, BASE + 16);
            fill(&mut s, META, META + META_LEN, 0xFFFF_FFFF);
        }
        assert!(s.meta_plain(BASE), "{what}");
        let p = plan(&s, &a).unwrap_or_else(|e| panic!("{what}: {e}")).expect("a plan");
        assert_eq!(p.cells.len(), 1, "{what}");
        done(s);
    }
}

#[test]
fn a_partial_or_other_fill_leaves_the_surface_compressed() {
    // A fill that covers part of the metadata, one of another word (a clear code), one over other memory.
    for (what, lo, hi, word) in [
        ("partial", META, META + META_LEN / 2, 0xFFFF_FFFF),
        ("a clear code", META, META + META_LEN, 0x4040_4040),
        ("another word", META, META + META_LEN, 0xFFFF_FF00),
        ("other memory", META + META_LEN, META + 2 * META_LEN, 0xFFFF_FFFF),
    ] {
        let (mut s, a) = compressed();
        fill(&mut s, lo, hi, word);
        write(&mut s, &a, BASE + 8, BASE + 16);
        assert!(!s.meta_plain(BASE), "{what}");
        assert_eq!(plan(&s, &a).err(), Some(name::IMAGE_GUEST_BYTES_COMPRESSED), "{what}");
        done(s);
    }
    // A surface nobody told where its metadata lies is not given a state by any fill.
    let layout = layout_of(27, 56, 64, 64, 1, 1);
    let mut s = NativeImages::new();
    s.surf_insert(BASE, entry(BASE, layout, vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 1));
    s.note_compression(BASE, true);
    fill(&mut s, META, META + META_LEN, 0xFFFF_FFFF);
    assert!(!s.meta_plain(BASE));
    done(s);
}

#[test]
fn a_write_of_the_metadata_or_of_the_image_or_of_unknown_extent_ends_the_state() {
    let ends: [(&str, fn(&mut NativeImages, &Arn)); 5] = [
        ("a buffer write over the metadata", |s, a| write(s, a, META + 4, META + 8)),
        ("a fill over part of the metadata", |s, _| fill(s, META, META + 8, 0)),
        ("a write of the image", |s, _| s.alias_wrote(BASE, Some((0, 0, (0, 2))))),
        ("a refused write of the image", |s, _| s.alias_write_extent(BASE, None)),
        ("a write of unknown extent", |s, _| ImageStore::memory_write_unknown(s)),
    ];
    for (what, end) in ends {
        let (mut s, a) = compressed();
        fill(&mut s, META, META + META_LEN, 0xFFFF_FFFF);
        assert!(s.meta_plain(BASE), "{what}");
        end(&mut s, &a);
        assert!(!s.meta_plain(BASE), "{what}");
        write(&mut s, &a, BASE + 8, BASE + 16);
        assert_eq!(plan(&s, &a).err(), Some(name::IMAGE_GUEST_BYTES_COMPRESSED), "{what}");
        done(s);
    }
    // Must change nothing: a buffer write over the data bytes keeps the state, and so does a write over other memory.
    let (mut s, a) = compressed();
    fill(&mut s, META, META + META_LEN, 0xFFFF_FFFF);
    write(&mut s, &a, BASE + 8, BASE + 16);
    write(&mut s, &a, META + META_LEN, META + META_LEN + 8);
    assert!(s.meta_plain(BASE));
    // The image replaced by another (a new handle) has no state.
    s.active.surfaces.get_mut(&BASE).unwrap().image = vk::Image::from_raw(7);
    assert!(!s.meta_plain(BASE));
    done(s);
}

#[test]
fn a_fast_clear_pays_the_debts_and_a_later_write_is_not_owed_until_the_image_is_written() {
    let (mut s, a) = compressed();
    write(&mut s, &a, BASE + 8, BASE + 16);
    assert!(s.refill_view_owed(BASE, (0, 0), (0, 1)));
    // The clear the engine applied to the whole image: the cells owed are no debt, and the writes after it are not owed.
    s.after_meta_clear(BASE, Some((0, 0)));
    assert!(!s.refill_view_owed(BASE, (0, 0), (0, 2)), "the debts are paid by the clear");
    assert!(s.meta_cleared(BASE));
    write(&mut s, &a, BASE + 8, BASE + 16);
    assert!(!s.refill_view_owed(BASE, (0, 0), (0, 2)), "a buffer write over the data of a cleared surface is not owed to it");
    // The image is written (the console may compress again): a buffer write after is owed and refused by name, as before.
    s.alias_wrote(BASE, Some((0, 0, (0, 2))));
    assert!(!s.meta_cleared(BASE));
    write(&mut s, &a, BASE + 8, BASE + 16);
    assert!(s.refill_view_owed(BASE, (0, 0), (0, 1)));
    assert_eq!(plan(&s, &a).err(), Some(name::IMAGE_GUEST_BYTES_COMPRESSED));
    done(s);
    // A clear of some layers pays the debts of those layers only and leaves no state.
    let (mut s, a) = compressed();
    let ss = s.active.surfaces[&BASE].slice.unwrap();
    write(&mut s, &a, BASE + 8, BASE + 16);
    write(&mut s, &a, BASE + ss + 8, BASE + ss + 16);
    s.after_meta_clear(BASE, Some((0, 1)));
    assert!(!s.refill_view_owed(BASE, (0, 0), (0, 1)));
    assert!(s.refill_view_owed(BASE, (0, 0), (1, 1)));
    assert!(!s.meta_cleared(BASE));
    done(s);
    // Must change nothing: an uncompressed surface is given no state, and its writes are owed as before.
    let layout = layout_of(27, 56, 64, 64, 1, 1);
    let mut s = NativeImages::new();
    s.surf_insert(BASE, entry(BASE, layout, vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 1));
    let a = Arn::new(BASE, 0x10000);
    s.meta_set_cleared(BASE);
    fill(&mut s, META, META + META_LEN, 0xFFFF_FFFF);
    assert!(!s.meta_cleared(BASE) && !s.meta_plain(BASE));
    write(&mut s, &a, BASE + 8, BASE + 16);
    assert!(s.refill_view_owed(BASE, (0, 0), (0, 1)));
    done(s);
}

/// A creation over the arena's bytes: the image made after a buffer write is owed it, a compressed image only where its metadata says plain.
#[test]
fn a_compressed_image_made_over_a_buffer_write_is_owed_it_only_where_the_metadata_is_plain() {
    use crate::gpu::native_frame::images::alias::Marks;
    let ss = layout_of(27, 56, 128, 128, 1, 1).slice_size;
    for plain in [false, true] {
        let (w, p) = (BASE, BASE + ss);
        let mut s = NativeImages::new();
        s.refills.transfer_caps = Some(TransferCaps::default());
        s.surf_insert(w, entry(w, layout_of(27, 56, 128, 128, 1, 3), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 3));
        s.link_overlaps(w);
        s.mark_written_levels(w, 0, 0, (0, 3));
        s.homes_memory_written(range(p, p + ss));
        s.surf_insert(p, entry(p, layout_of(27, 56, 128, 128, 1, 8), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 8));
        s.note_compression(p, true);
        s.meta_note_dcc(p, META, META_LEN);
        s.link_overlaps(p);
        if plain {
            fill(&mut s, META, META + META_LEN, 0xFFFF_FFFF);
        }
        let marks = s.marks_at_creation(p).unwrap();
        assert_eq!(marks, Marks::Cells([(0, 0), (0, 1)].into_iter().collect()));
        let marks = s.creation_handoff(p, marks);
        // The writer's layer is owed to either (a compressed image is owed the plain cells of an alias debt alone); the arena's layer only where plain.
        let kept: Vec<(u32, u32)> = match &marks {
            Marks::Cells(c) => c.iter().copied().collect(),
            Marks::Whole => panic!("whole"),
        };
        assert_eq!(kept, if plain { vec![] } else { vec![(0, 0)] }, "plain {plain}");
        done(s);
    }
}
