//! fixlive5 (`images/dcckeys.rs`, `planes.rs::dcc_code_value`, `RefillState::meta` kept across live frames): the DCC keys of a texture the game's own
//! memory holds. Addresses and sizes are the ones the live title window log names (`texture_dcc` rows 1754 to 1865); the T# words are made up (the log
//! prints none): RGBA8 (format 56), swizzle mode 27, one level, the metadata a made-up place after the data. Plan and records only (no device).

use super::*;
use crate::gpu::native_frame::images::refill::dcckeys::{why, DccStart, KeysMade, MetaWrites, Proof, WriterProof};
use std::cell::Cell;

/// The texture addresses and sizes of the log (`dsport.log` lines 1754, 1783, 1796, 1804, 1817).
const LOG_TEXTURES: [(u64, u32, u32); 5] = [(0x11_45c0_0000, 256, 256), (0x10_0b49_0000, 256, 256), (0x10_bf90_0000, 64, 64), (0x10_0b4f_0000, 64, 8), (0x10_f3d0_0000, 1280, 720)];

/// An arena whose every byte is the key its test says, counting its reads; or one that refuses (a pending GPU write).
struct KeyArena {
    key: Vec<u8>,
    reads: Cell<u32>,
    refuse: Option<&'static str>,
}

impl KeyArena {
    fn of(key: u8) -> KeyArena {
        KeyArena { key: vec![key], reads: Cell::new(0), refuse: None }
    }
}

impl Arena for KeyArena {
    fn locate(&self, _r: GuestRange) -> Result<BufRef, &'static str> {
        Err(hole::ARENA_GAP)
    }
    fn save_hole(&self, _r: GuestRange) -> Option<&str> {
        None
    }
    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.reads.set(self.reads.get() + 1);
        if let Some(why) = self.refuse {
            return Err(why);
        }
        for (i, b) in out.iter_mut().enumerate() {
            *b = self.key[(r.base as usize + i) % self.key.len()];
        }
        Ok(())
    }
}

/// A made-up T# of a DCC texture at `base` (word 6 bit 21 `Compression Enable`, bit 22 `Alpha is on MSB` as `alpha`), its metadata `0x10_0000` after the data.
fn words_at(base: u64, width: u32, height: u32, dcc: bool, alpha: bool) -> [u32; 8] {
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let (w, h) = (width - 1, height - 1);
    let meta = (base + 0x10_0000) >> 8;
    let on = if dcc { DCC_ENABLE | DCC_PIPE_ALIGNED } else { 0 } | if alpha { DCC_ALPHA_ON_MSB } else { 0 };
    [(base >> 8) as u32, (56 << 20) | ((w & 3) << 30), (w >> 2) | (h << 14), dst | (27 << 20) | (9 << 28), 0, 0, on | (((meta & 0xFF) as u32) << 24), (meta >> 8) as u32]
}

fn spec_at(base: u64, width: u32, height: u32) -> TextureSpec {
    texture_spec(&words_at(base, width, height, true, true)).expect("a DCC T#")
}

fn live() -> NativeImages<ImageCensusOnly> {
    let mut s = NativeImages::<ImageCensusOnly>::with_diagnostics();
    s.retirement.live_retire = true;
    s
}

fn replay() -> NativeImages<ImageCensusOnly> {
    NativeImages::<ImageCensusOnly>::with_diagnostics()
}

fn floats(v: vk::ClearColorValue) -> [f32; 4] {
    // SAFETY: the values of these tests are float clears (RGBA8 unorm).
    unsafe { v.float32 }
}

/// The value the proven-fill rule (`texture_dcc_clear`) gives the same metadata word.
fn from_fill(s: &TextureSpec, word: u32) -> Option<vk::ClearColorValue> {
    let (lo, size) = texture_dcc_meta(s).expect("extent");
    let mut im = replay();
    im.refills.meta.add(lo, lo + size, word);
    im.texture_dcc_clear(s)
}

fn range(a: u64, b: u64) -> GuestRange {
    GuestRange { base: a, len: b - a }
}

/// Rows 1754 to 1865: every clear code gives the PS5's value, the one a proven fill of the same word gives, for every address and size of the log.
#[test]
fn dcc_keys_uniform_clear_codes_make_the_ps5_value() {
    for (base, w, h) in LOG_TEXTURES {
        let s = spec_at(base, w, h);
        for key in [0x00u8, 0x40, 0x80, 0xC0] {
            let arena = KeyArena::of(key);
            let mut im = live();
            let KeysMade::Clear(v) = im.texture_dcc_from_keys(&arena, &s) else { panic!("{base:#x} key {key:#x}: not a clear") };
            let fill = from_fill(&s, u32::from_ne_bytes([key; 4])).expect("the fill rule's value");
            assert_eq!(floats(v), floats(fill), "{base:#x} {w}x{h} key {key:#x}");
            assert_eq!(arena.reads.get(), 1, "one read of the metadata extent");
            // The T#'s alpha bit decides the mixed codes, as for a fill: 0x40 is alpha 1 with colour 0 (alpha on MSB), 0x80 is the reverse.
            let want = match key { 0x00 => [0.0; 4], 0x40 => [0.0, 0.0, 0.0, 1.0], 0x80 => [1.0, 1.0, 1.0, 0.0], _ => [1.0; 4] };
            assert_eq!(floats(v), want, "{base:#x} key {key:#x}");
        }
    }
}

/// The state the image is made with: a fast clear owes nothing to a later write over its data, uncompressed keys leave plain texels (`metastate.rs`).
#[test]
fn dcc_keys_all_uncompressed_make_a_plain_texture_and_record_the_state() {
    let layout = super::refill::layout_of(27, 56, 64, 64, 1, 1);
    for (base, w, h) in [(0x10_bf90_0000u64, 64u32, 64u32)] {
        let s = spec_at(base, w, h);
        let arena = KeyArena::of(0xFF);
        let mut im = live();
        assert!(matches!(im.texture_dcc_from_keys(&arena, &s), KeysMade::Plain));
        assert_eq!(arena.reads.get(), 1);
        // The image the caller makes: its state is plain, the data bytes are the texels.
        im.surf_insert(base, super::refill::entry(base, layout.clone(), vk::Format::R8G8B8A8_UNORM, Made::Texture, 1, 1));
        im.texture_dcc_keys_made(&s, &KeysMade::Plain);
        assert!(im.meta_plain(base) && !im.meta_cleared(base));
        // A clear is the other state; a hole records none.
        let mut im = live();
        im.surf_insert(base, super::refill::entry(base, layout.clone(), vk::Format::R8G8B8A8_UNORM, Made::Texture, 1, 1));
        im.texture_dcc_keys_made(&s, &KeysMade::Clear(vk::ClearColorValue { float32: [0.0; 4] }));
        assert!(im.meta_cleared(base) && !im.meta_plain(base));
        let mut im = live();
        im.surf_insert(base, super::refill::entry(base, layout.clone(), vk::Format::R8G8B8A8_UNORM, Made::Texture, 1, 1));
        im.texture_dcc_keys_made(&s, &KeysMade::Hole);
        assert!(!im.meta_plain(base) && !im.meta_cleared(base));
    }
}

/// Every key the rule does not turn into a value is a named reason, printed once per (texture, reason), and keeps the hole.
#[test]
fn dcc_keys_refusals_are_named() {
    let (base, w, h) = (0x10_0b52_0000u64, 64u32, 64u32);
    let s = spec_at(base, w, h);
    let one = |key: u8| {
        let arena = KeyArena::of(key);
        let mut im = live();
        let made = im.texture_dcc_from_keys(&arena, &s);
        (made, im.refills.meta_writes.said.iter().map(|(_, r)| *r).collect::<Vec<_>>())
    };
    // The writer's clear registers hold the colour (0x20); comp to single (0x10).
    let (made, said) = one(0x20);
    assert!(matches!(made, KeysMade::Hole) && said == [metaclear::name::TEXTURE_DCC_REGISTER_CLEAR_UNREAD], "{said:?}");
    // (fixlive5b: comp to single is read where the key's footprint is one tile, as for these 4 byte texels: every tile is a single; `tests/dcckeysb.rs`.)
    let (made, said) = one(0x10);
    assert!(matches!(&made, KeysMade::Compose(c) if c.clears.is_empty() && c.singles.len() == 64) && said.is_empty(), "{said:?}");
    // A key that is no code and not 0xFF (every byte, and one byte among 0xFF).
    let (made, said) = one(0x37);
    assert!(matches!(made, KeysMade::Hole) && said == [metaclear::name::DCC_CODE_UNKNOWN], "{said:?}");
    let mut arena = KeyArena::of(0xFF);
    arena.key = vec![0xFF, 0xFF, 0xFF, 0x37];
    let mut im = live();
    assert!(matches!(im.texture_dcc_from_keys(&arena, &s), KeysMade::Hole));
    assert_eq!(im.refills.meta_writes.said.iter().map(|(_, r)| *r).collect::<Vec<_>>(), [why::BLOCK_ENCODED]);
    // Blocks in different states: codes and uncompressed keys together are composed by tile (fixlive5b), no longer the refusal `KEYS_MIXED`.
    let mut arena = KeyArena::of(0xFF);
    arena.key = vec![0xFF, 0x00];
    let mut im = live();
    assert!(matches!(im.texture_dcc_from_keys(&arena, &s), KeysMade::Compose(_)));
    assert!(im.refills.meta_writes.said.is_empty());
    // The extent the T# names is not proven (a T# with no `Compression Enable` has none): nothing is read, the refusal's name is the reason.
    let plain_t = texture_spec(&words_at(base, w, h, false, true)).expect("a T# with no DCC");
    assert!(texture_dcc_meta(&plain_t).is_err());
    let arena = KeyArena::of(0xFF);
    let mut im = live();
    assert!(matches!(im.texture_dcc_from_keys(&arena, &plain_t), KeysMade::Hole));
    assert_eq!(arena.reads.get(), 0, "no extent, no read");
    assert_eq!(im.refills.meta_writes.said.iter().map(|(_, r)| *r).collect::<Vec<_>>(), [metaclear::name::EXTENT_UNPROVEN]);
    // The arena refuses a word a pending GPU write covers: its name is the reason.
    let mut arena = KeyArena::of(0xFF);
    arena.refuse = Some("gpu_write_pending_fixture");
    let mut im = live();
    assert!(matches!(im.texture_dcc_from_keys(&arena, &s), KeysMade::Hole));
    assert_eq!(arena.reads.get(), 1);
    assert_eq!(im.refills.meta_writes.said.iter().map(|(_, r)| *r).collect::<Vec<_>>(), ["gpu_write_pending_fixture"]);
    // A reason is said once per texture.
    assert!(matches!(im.texture_dcc_from_keys(&arena, &s), KeysMade::Hole));
    assert_eq!(im.refills.meta_writes.said.len(), 1);
}

/// No CPU read of GPU-written memory: after any write the engine knows of, over the metadata or of unknown extent, the arena is not asked.
#[test]
fn dcc_keys_never_read_over_device_written_metadata() {
    let (base, w, h) = (0x10_bf90_0000u64, 64u32, 64u32);
    let s = spec_at(base, w, h);
    let (lo, size) = texture_dcc_meta(&s).expect("extent");
    let hi = lo + size;
    let cases: Vec<(&str, Box<dyn Fn(&mut NativeImages<ImageCensusOnly>)>, &str)> = vec![
        ("a recorded buffer write over the metadata", Box::new(move |im| ImageStore::memory_written(im, range(lo, hi))), why::DEVICE_WRITTEN),
        ("a recorded write over its last byte only", Box::new(move |im| ImageStore::memory_written(im, range(hi - 1, hi + 0x100))), why::DEVICE_WRITTEN),
        ("a skipped command's write", Box::new(move |im| ImageStore::skipped_wrote(im, range(lo + 0x10, lo + 0x20), false, &[])), why::DEVICE_WRITTEN),
        ("a proven fill of the metadata", Box::new(move |im| ImageStore::meta_filled(im, range(lo, hi), 0)), why::DEVICE_WRITTEN),
        ("a texture write through a T# whose metadata is this one", Box::new(move |im| ImageStore::unrun_texture_write(im, &words_at(base, w, h, true, true))), why::DEVICE_WRITTEN),
        ("a write of unknown extent", Box::new(|im| ImageStore::memory_write_unknown(im)), why::WRITER_UNKNOWN),
    ];
    for (what, hook, reason) in cases {
        let arena = KeyArena::of(0xFF);
        let mut im = live();
        hook(&mut im);
        assert!(matches!(im.texture_dcc_from_keys(&arena, &s), KeysMade::Hole), "{what}");
        assert_eq!(arena.reads.get(), 0, "{what}: the arena is not asked");
        assert_eq!(im.refills.meta_writes.said.iter().map(|(_, r)| *r).collect::<Vec<_>>(), [reason], "{what}");
    }
    // Must change nothing: a write beside the metadata (below it, and from its end on) leaves the keys readable.
    for beside in [range(lo - 0x1000, lo), range(hi, hi + 0x1000)] {
        let arena = KeyArena::of(0xFF);
        let mut im = live();
        ImageStore::memory_written(&mut im, beside);
        assert!(matches!(im.texture_dcc_from_keys(&arena, &s), KeysMade::Plain), "{beside:?}");
        assert_eq!(arena.reads.get(), 1);
    }
}

#[test]
fn dcc_probe_separates_skip_invalidation_from_take_and_disjoint_ranges() {
    let words = words_at(0x10_bf90_0000, 64, 64, true, true);
    let other_words = words_at(0x10_0b49_0000, 64, 64, true, true);
    let s = texture_spec(&words).unwrap();
    let other = texture_spec(&other_words).unwrap();
    let (lo, size) = texture_dcc_meta(&s).unwrap();
    let (other_lo, other_size) = texture_dcc_meta(&other).unwrap();
    let hi = lo + size;
    let mut im = live();
    im.refills.meta_writes.probe_for_test();
    ImageStore::unrun_texture_write(&mut im, &words);
    // Mirror a read-capable bind that found no pending fill.
    im.refills.meta_writes.probe_note(lo, hi, "take-none", None);
    let arena = KeyArena::of(0xff);
    let history = im.refills.meta_writes.probe_history_for_test(lo, hi);
    assert!(history.contains("last=Some((1,"), "{history}");
    assert!(history.contains("last_invalidator={index=0 "), "{history}");
    assert!(history.contains("source=skip-storage"), "{history}");
    assert!(matches!(im.texture_dcc_from_keys(&arena, &s), KeysMade::Hole));
    assert_eq!(arena.reads.get(), 0);
    let disjoint = im.refills.meta_writes.probe_history_for_test(other_lo, other_lo + other_size);
    assert!(disjoint.contains("last_invalidator=none"), "{disjoint}");
    assert!(matches!(im.texture_dcc_from_keys(&arena, &other), KeysMade::Plain));
    assert_eq!(arena.reads.get(), 1);
}

/// The sites of the hooks that need a device or a draw's registers (a target bind, a store through a DCC T#) are in the source: one call each
/// (the record is the one `meta_writes_note`, tested above).
#[test]
fn dcc_keys_hooks_of_the_bind_and_store_sites_are_in_place() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu/native_frame/images");
    let text = |f: &str| std::fs::read_to_string(root.join(f)).expect("source");
    let target = text("target_spec.rs");
    assert_eq!(target.matches("self.meta_writes_note(first, end);").count(), 2, "the colour DCC bind and the depth HTILE bind");
    let tsharp = text("tsharp.rs");
    assert!(tsharp.contains("self.meta_writes_note(first, end);"), "the store through a DCC T#");
    let alias = text("alias.rs");
    assert!(alias.contains("self.meta_writes_note(r.base, end);"), "the depth dependencies' write");
    assert!(tsharp.contains("self.require_native_dcc_color(s)?;"));
    assert!(!tsharp.contains("self.texture_dcc_from_keys(") && !tsharp.contains("self.texture_dcc_keys_made("));
}

/// The arena's own refusal and the replay: with the live engine off nothing new runs (same answer, no read, nothing recorded).
#[test]
fn dcc_keys_change_nothing_outside_live() {
    let (base, w, h) = (0x10_bf90_0000u64, 64u32, 64u32);
    let s = spec_at(base, w, h);
    let (lo, size) = texture_dcc_meta(&s).expect("extent");
    let arena = KeyArena::of(0xFF);
    let mut im = replay();
    assert!(matches!(im.texture_dcc_from_keys(&arena, &s), KeysMade::Hole));
    assert_eq!(arena.reads.get(), 0);
    ImageStore::memory_written(&mut im, range(lo, lo + size));
    ImageStore::memory_write_unknown(&mut im);
    ImageStore::meta_filled(&mut im, range(lo, lo + size), 0);
    ImageStore::unrun_texture_write(&mut im, &words_at(base, w, h, true, true));
    im.meta_writes_note(lo, lo + size);
    im.meta_writes_unknown();
    assert!(im.refills.meta_writes.is_empty(), "a replay run keeps no record of the writes");
    // Nor does a replay carry a fill across a frame start; a live engine does (the next test).
    im.refills.meta.add(lo, lo + size, 0);
    im.frame_start_meta();
    assert!(im.refills.meta.is_empty());
}

/// R1: a proven fill of an earlier frame is the metadata the live game has when a later frame first reads the texture; a replay frame starts from its save.
#[test]
fn live_carries_meta_fills_across_frames_and_replay_does_not() {
    for (base, w, h) in LOG_TEXTURES {
        let s = spec_at(base, w, h);
        let (lo, size) = texture_dcc_meta(&s).expect("extent");
        for (word, plain) in [(0x4040_4040u32, false), (0xFFFF_FFFF, true), (0, false)] {
            let mut im = live();
            im.refills.meta.add(lo, lo + size, word);
            im.frame_start_meta();
            if plain {
                assert!(im.texture_dcc_plain(&s), "{base:#x}: the fill of the earlier frame says uncompressed");
            } else {
                let value = im.texture_dcc_clear(&s).expect("the fill of the earlier frame is the clear");
                assert_eq!(floats(value), floats(from_fill(&s, word).unwrap()));
            }
            // The same fill in a replay frame start is gone (the save's frame start is the memory).
            let mut im = replay();
            im.refills.meta.add(lo, lo + size, word);
            im.frame_start_meta();
            assert!(!im.texture_dcc_plain(&s) && im.texture_dcc_clear(&s).is_none(), "{base:#x}: a replay frame holds no fill of an earlier frame");
        }
    }
}

/// The voids stay across the frame: a write over the metadata between the frames, a write of unknown extent, a shader store through a DCC T#.
#[test]
fn a_carried_fill_is_voided_by_a_write_between_frames() {
    let (base, w, h) = (0x10_bf90_0000u64, 64u32, 64u32);
    let s = spec_at(base, w, h);
    let (lo, size) = texture_dcc_meta(&s).expect("extent");
    let voids: Vec<(&str, Box<dyn Fn(&mut NativeImages<ImageCensusOnly>)>)> = vec![
        ("a buffer write over the metadata", Box::new(move |im| ImageStore::memory_written(im, range(lo, lo + size)))),
        ("a write over part of it", Box::new(move |im| ImageStore::memory_written(im, range(lo + 0x10, lo + 0x20)))),
        ("a write of unknown extent", Box::new(|im| ImageStore::memory_write_unknown(im))),
        ("a texture write through a DCC T# naming it", Box::new(move |im| ImageStore::unrun_texture_write(im, &words_at(base, w, h, true, true)))),
    ];
    for (what, void) in voids {
        let mut im = live();
        ImageStore::meta_filled(&mut im, range(lo, lo + size), 0x4040_4040);
        im.frame_start_meta();
        assert!(im.texture_dcc_clear(&s).is_some(), "{what}: the fill is carried before the void");
        let mut im = live();
        ImageStore::meta_filled(&mut im, range(lo, lo + size), 0x4040_4040);
        im.frame_start_meta();
        void(&mut im);
        assert!(im.texture_dcc_clear(&s).is_none(), "{what}: the carried fill is voided");
    }
}

/// A live engine whose held-copy table is its own (the events of the test are the only ones it sees).
fn live_over(table: &'static crate::gpu::native_frame::copyfresh::Freshness) -> NativeImages<ImageCensusOnly> {
    let mut im = live();
    im.freshness.fresh = crate::gpu::native_frame::streamnote::Cursor::over(table);
    im
}

fn own_table() -> &'static crate::gpu::native_frame::copyfresh::Freshness {
    Box::leak(Box::new(crate::gpu::native_frame::copyfresh::Freshness::new()))
}

/// fixlive5c R7: a CPU store over carried metadata between frames. The game's CPU writes are seen as the events of the held-copy table (the CP executor's own
/// writes, the port's reads into the guest, map changes, the title's stream chunks): a carried fill an event named after it was taken is dropped at the
/// flip; an event before it, or elsewhere, leaves it. Nothing is read from the GPU.
#[test]
fn a_carried_fill_is_dropped_by_an_event_over_it_after_it_was_taken() {
    use crate::gpu::native_frame::copyfresh::Event;
    let (base, w, h) = (0x10_bf90_0000u64, 64u32, 64u32);
    let s = spec_at(base, w, h);
    let (lo, size) = texture_dcc_meta(&s).expect("extent");
    let word = 0x4040_4040u32;
    // (Whether the whole fill is still held: `texture_dcc_clear` would take it, and a second look would find none.)
    let carried = |im: &mut NativeImages<ImageCensusOnly>| {
        im.fresh_flip();
        im.frame_start_meta();
        matches!(im.refills.meta.find(lo, lo + size), metaclear::Found::Whole(f) if f.lo == lo && f.hi == lo + size)
    };
    // No event: the fill is carried (and the engine holds a record of it).
    let t = own_table();
    let mut im = judged(t, &Report::up());
    ImageStore::meta_filled(&mut im, range(lo, lo + size), word);
    assert_eq!(im.refills.meta_writes.carried.len(), 1);
    assert!(carried(&mut im), "no event: carried");
    assert_eq!(im.refills.meta_writes.carried_dropped, (0, 0));
    // Several flips with no event keep it, and the stamp follows the flips (the table's prune is not held back by it).
    t.invalidate(base + 0x4000_0000, 0x1000, Event::PortWrite);
    assert!(carried(&mut im), "an event elsewhere: carried");
    assert_eq!(im.refills.meta_writes.carried[0].stamp, t.latest());
    // An event of every kind over any part of the range, after the fill: dropped.
    let hits: Vec<(&str, Box<dyn Fn(&'static crate::gpu::native_frame::copyfresh::Freshness)>)> = vec![
        ("a port write over part of the keys", Box::new(move |t| t.invalidate(lo + 0x10, 0x20, Event::PortWrite))),
        ("a port write over all of it", Box::new(move |t| t.invalidate(lo, size, Event::PortWrite))),
        ("a write that starts before it and reaches in", Box::new(move |t| t.invalidate(lo - 0x100, 0x110, Event::PortWrite))),
        ("a stream chunk over it", Box::new(move |t| t.invalidate(lo, 0x1000, Event::StreamChunk))),
        ("a map change over it", Box::new(move |t| t.map_changed(lo, lo + size))),
        ("events dropped (the whole map changed)", Box::new(|t| t.invalidate_all())),
    ];
    for (what, event) in hits {
        let t = own_table();
        let mut im = judged(t, &Report::up());
        ImageStore::meta_filled(&mut im, range(lo, lo + size), word);
        event(t);
        assert!(!carried(&mut im), "{what}: the carried fill is dropped");
        assert_eq!(im.refills.meta_writes.carried_dropped, (1, 0), "{what}");
        assert!(im.stale_carried_meta(lo, lo + size).is_err(), "{what}");
        // The same event after a quiet flip: the fill was carried once, then dropped.
        let t = own_table();
        let mut im = judged(t, &Report::up());
        ImageStore::meta_filled(&mut im, range(lo, lo + size), word);
        assert!(carried(&mut im));
        event(t);
        assert!(!carried(&mut im), "{what}: dropped at the later flip");
    }
    // An event BEFORE the fill was taken is no write over it (the fill is the newer write).
    let t = own_table();
    t.invalidate(lo, size, Event::PortWrite);
    let mut im = judged(t, &Report::up());
    ImageStore::meta_filled(&mut im, range(lo, lo + size), word);
    assert!(carried(&mut im), "an event before the fill: carried");
    // A fill taken again after the event is carried, the first one is gone with the write: only the range the event named goes.
    let t = own_table();
    let mut im = judged(t, &Report::up());
    ImageStore::meta_filled(&mut im, range(lo, lo + size / 2), word);
    ImageStore::meta_filled(&mut im, range(lo + size / 2, lo + size), word);
    t.invalidate(lo, 0x10, Event::PortWrite);
    im.fresh_flip();
    assert!(matches!(im.refills.meta.find(lo, lo + 0x10), metaclear::Found::None), "only the bytes the event named are dropped");
    assert!(matches!(im.refills.meta.find(lo + 0x10, lo + size / 2), metaclear::Found::Whole(_)), "the unaffected part stays");
    assert!(matches!(im.refills.meta.find(lo + size / 2, lo + size), metaclear::Found::Whole(_)), "the other half stays");
    // An entry whose fill a target took has no fill left: the entry goes with no count.
    let t = own_table();
    let mut im = live_over(t);
    ImageStore::meta_filled(&mut im, range(lo, lo + size), word);
    im.refills.meta.take(lo, lo + size);
    t.invalidate(lo, size, Event::PortWrite);
    im.fresh_flip();
    assert!(im.refills.meta_writes.carried.is_empty() && im.refills.meta_writes.carried_dropped == (0, 0));
}

/// The state a dropped fill gave the surface goes with it, and the cap is a named drop, not a silent one.
#[test]
fn carried_fills_over_the_cap_are_all_dropped_and_counted() {
    use crate::gpu::native_frame::images::refill::dcckeys::CARRIED_CAP;
    let t = own_table();
    let mut im = live_over(t);
    let n = CARRIED_CAP + 1;
    for i in 0..n as u64 {
        let a = 0x20_0000_0000 + i * 0x1000;
        ImageStore::meta_filled(&mut im, range(a, a + 0x100), 0);
    }
    assert_eq!(im.refills.meta_writes.carried.len(), n);
    im.fresh_flip();
    assert!(im.refills.meta.is_empty() && im.refills.meta_writes.carried.is_empty());
    assert_eq!(im.refills.meta_writes.carried_dropped, (0, n as u64));
    // At the cap exactly nothing is dropped.
    let mut im = judged(own_table(), &Report::up());
    for i in 0..CARRIED_CAP as u64 {
        let a = 0x20_0000_0000 + i * 0x1000;
        ImageStore::meta_filled(&mut im, range(a, a + 0x100), 0);
    }
    im.fresh_flip();
    assert_eq!(im.refills.meta_writes.carried.len(), CARRIED_CAP);
    assert_eq!(im.refills.meta_writes.carried_dropped, (0, 0));
}

/// Must change nothing: a replay run (no live engine) takes no stamp, keeps no entry, and its frame start drops the fills as before.
#[test]
fn a_replay_run_keeps_no_record_of_its_fills() {
    let (base, w, h) = (0x10_bf90_0000u64, 64u32, 64u32);
    let s = spec_at(base, w, h);
    let (lo, size) = texture_dcc_meta(&s).expect("extent");
    let mut im = replay();
    ImageStore::meta_filled(&mut im, range(lo, lo + size), 0x4040_4040);
    assert!(im.refills.meta_writes.carried.is_empty());
    assert_eq!(im.meta_carried_flip(7), 0);
    assert_eq!(im.fresh_flip(), (0, 0));
    assert!(im.refills.meta_writes.is_empty());
}

/// A made-up kernel report for the carried fills' proof (`WriterProof`): the map generation, the one direct allocation run under every range (None: no run),
/// the physical bases a CPU writer was exposed to, and how many times each question was asked.
#[derive(Default)]
struct Report {
    generation: std::sync::atomic::AtomicU64,
    run: std::sync::atomic::AtomicBool,
    exposed: std::sync::Mutex<Vec<u64>>,
    backing_runs: std::sync::Mutex<Vec<crate::mem::BackingRun>>,
    import_alias: std::sync::atomic::AtomicBool,
    backing_calls: std::sync::atomic::AtomicU32,
    current_calls: std::sync::atomic::AtomicU32,
}

struct MockWriters(std::sync::Arc<Report>);

impl Report {
    fn up() -> std::sync::Arc<Report> {
        let r = Report::default();
        r.run.store(true, std::sync::atomic::Ordering::SeqCst);
        std::sync::Arc::new(r)
    }
    fn calls(&self) -> (u32, u32) {
        (self.backing_calls.load(std::sync::atomic::Ordering::SeqCst), self.current_calls.load(std::sync::atomic::Ordering::SeqCst))
    }
    fn bump(&self) {
        self.generation.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

impl WriterProof for MockWriters {
    fn generation(&self) -> u64 {
        self.0.generation.load(std::sync::atomic::Ordering::SeqCst)
    }
    fn backing(&self, lo: u64, hi: u64) -> Option<crate::mem::DirectBacking> {
        self.0.backing_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        // The physical base is the range's own start (a made-up identity map).
        self.0.run.load(std::sync::atomic::Ordering::SeqCst).then(|| crate::mem::DirectBacking { physical: lo, len: hi - lo, lifetime: 1, exposure: 0 })
    }
    fn backing_runs(&self, _lo: u64, _hi: u64, generation: u64) -> Option<Vec<crate::mem::BackingRun>> {
        (generation == self.generation()).then(|| self.0.backing_runs.lock().unwrap().clone())
    }

    fn writable_import_alias(&self, _lo: u64, _hi: u64) -> bool {
        self.0.import_alias.load(std::sync::atomic::Ordering::SeqCst)
    }

    fn current(&self, backings: &[crate::mem::DirectBacking]) -> Vec<bool> {
        self.0.current_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let exposed = self.0.exposed.lock().unwrap();
        backings.iter().map(|b| !exposed.contains(&b.physical)).collect()
    }
}

fn judged(t: &'static crate::gpu::native_frame::copyfresh::Freshness, r: &std::sync::Arc<Report>) -> NativeImages<ImageCensusOnly> {
    let mut im = live_over(t);
    im.refills.meta_writes.writers = Some(Box::new(MockWriters(r.clone())));
    im
}

fn proofs(im: &NativeImages<ImageCensusOnly>) -> Vec<&'static str> {
    im.refills.meta_writes.carried.iter().map(|c| match c.proof {
        Proof::Protected(_) => "protected",
        Proof::Unproven(r) => r,
    }).collect()
}

/// fixlive5d R1/R2: a fill over memory the title's CPU code cannot write (the memory manager has no CPU-writable map or alias of the allocation) is proven
/// protected when taken (one backing query, one currency question), stays so over quiet flips with no question asked (one atomic load: the map generation
/// did not move), and is kept.
#[test]
fn a_carried_fill_over_cpu_unwritable_memory_is_protected_and_kept() {
    let (base, w, h) = (0x10_bf90_0000u64, 64u32, 64u32);
    let (lo, size) = texture_dcc_meta(&spec_at(base, w, h)).expect("extent");
    let r = Report::up();
    r.generation.store(5, std::sync::atomic::Ordering::SeqCst);
    let mut im = judged(own_table(), &r);
    ImageStore::meta_filled(&mut im, range(lo, lo + size), 0x4040_4040);
    assert_eq!(proofs(&im), vec!["protected"]);
    assert_eq!(r.calls(), (1, 1), "one backing query and one currency question when taken");
    for _ in 0..3 {
        im.fresh_flip();
    }
    assert_eq!(r.calls(), (1, 1), "quiet flips ask nothing: the generation did not move");
    assert_eq!(im.refills.meta_writes.proven_checks, 0);
    assert_eq!(proofs(&im), vec!["protected"]);
    assert!(matches!(im.refills.meta.find(lo, lo + size), metaclear::Found::Whole(_)), "kept");
    assert_eq!(MetaWrites::proof_counts_of(&im.refills.meta_writes.carried), [1, 0, 0]);
    assert_eq!(im.refills.meta_writes.carried_dropped, (0, 0));
    // A map change that exposes nothing: judged once together, still protected, kept; then quiet again.
    r.bump();
    im.fresh_flip();
    im.fresh_flip();
    assert_eq!(r.calls(), (1, 2), "one judgement for the moved generation, none for the next flip");
    assert_eq!(im.refills.meta_writes.proven_checks, 1);
    assert_eq!(proofs(&im), vec!["protected"]);
}

/// An alias opened after the fill invalidates that fill, with its own reason.
/// The other backing stays protected and closing the alias cannot revive it.
#[test]
fn a_cpu_writable_alias_after_the_fill_invalidates_only_its_backing() {
    let (base, w, h) = (0x10_bf90_0000u64, 64u32, 64u32);
    let (lo, size) = texture_dcc_meta(&spec_at(base, w, h)).expect("extent");
    let other = lo + 0x10_0000;
    let r = Report::up();
    let mut im = judged(own_table(), &r);
    ImageStore::meta_filled(&mut im, range(lo, lo + size), 0x4040_4040);
    ImageStore::meta_filled(&mut im, range(other, other + size), 0x4040_4040);
    assert_eq!(proofs(&im), vec!["protected", "protected"]);
    im.fresh_flip();
    r.exposed.lock().unwrap().push(lo);
    r.bump();
    im.fresh_flip();
    assert_eq!(proofs(&im), vec!["protected"]);
    assert_eq!(im.refills.meta_writes.unproven_dropped, [1, 0]);
    assert_eq!(im.refills.meta_writes.said_fill_count(), 1, "one line for the reason");
    assert_eq!(im.stale_carried_meta(lo, lo + size), Err(why::FILL_STALE));
    assert!(matches!(im.refills.meta.find(lo, lo + size), metaclear::Found::None));
    assert!(im.stale_carried_meta(other, other + size).is_ok());
    assert!(matches!(im.refills.meta.find(other, other + size), metaclear::Found::Whole(_)));
    assert_eq!(im.refills.meta_writes.carried_dropped, (1, 0));
    r.exposed.lock().unwrap().clear();
    r.bump();
    im.fresh_flip();
    assert_eq!(proofs(&im), vec!["protected"]);
    assert_eq!(im.stale_carried_meta(lo, lo + size), Err(why::FILL_STALE));
}

/// Silence cannot prove that an already exposed backing survived a plain CPU
/// store. The scratch probe exercises that physical store without an event.
#[test]
fn a_plain_cpu_store_can_make_a_writable_fill_stale_without_an_event() {
    let (base, w, h) = (0x10_bf90_0000u64, 64u32, 64u32);
    let (lo, size) = texture_dcc_meta(&spec_at(base, w, h)).expect("extent");
    let r = Report::up();
    r.exposed.lock().unwrap().push(lo);
    let mut im = judged(own_table(), &r);
    ImageStore::meta_filled(&mut im, range(lo, lo + size), 0x4040_4040);
    assert_eq!(proofs(&im), vec![why::FILL_CPU_WRITABLE]);
    r.bump();
    im.fresh_flip();
    assert_eq!(r.calls(), (1, 1));
    assert!(proofs(&im).is_empty());
    assert_eq!(im.refills.meta_writes.unproven_dropped, [1, 0]);
    assert_eq!(im.stale_carried_meta(lo, lo + size), Err(why::FILL_STALE));
    assert!(matches!(im.refills.meta.find(lo, lo + size), metaclear::Found::None));
}

/// DS_LIVE_DCC_PROBE only: a stale span keeps the decision that made it; a refusal over it is
/// sampled once per origin and site; an unrelated span has no origin and no sample.
#[test]
fn dcc_probe_names_the_drop_that_made_a_refused_span_stale() {
    let (base, w, h) = (0x10_bf90_0000u64, 64u32, 64u32);
    let (lo, size) = texture_dcc_meta(&spec_at(base, w, h)).expect("extent");
    let r = Report::up();
    r.exposed.lock().unwrap().push(lo);
    let mut im = judged(own_table(), &r);
    im.refills.meta_writes.probe_for_test();
    ImageStore::meta_filled(&mut im, range(lo, lo + size), 0x4040_4040);
    r.bump();
    im.fresh_flip();
    let origin = im.refills.meta_writes.probe_stale_origin_for_test(lo, lo + size).expect("origin");
    assert!(origin.contains("flip_unproven"), "{origin}");
    assert!(origin.contains(why::FILL_CPU_WRITABLE), "{origin}");
    for _ in 0..2 {
        assert_eq!(im.stale_carried_meta(lo, lo + size), Err(why::FILL_STALE));
    }
    assert_eq!(im.refills.meta_writes.probe_stale_reports_for_test(), 1, "one sample per origin and site");
    let other = lo + 0x10_0000;
    assert!(im.stale_carried_meta(other, other + size).is_ok());
    assert!(im.refills.meta_writes.probe_stale_origin_for_test(other, other + size).is_none());
    assert_eq!(im.refills.meta_writes.probe_stale_reports_for_test(), 1);
}

/// A range without one proven direct backing is refused by name at the flip.
#[test]
fn a_fill_with_no_direct_backing_is_counted_backing_unknown() {
    let (base, w, h) = (0x10_bf90_0000u64, 64u32, 64u32);
    let (lo, size) = texture_dcc_meta(&spec_at(base, w, h)).expect("extent");
    let r = Report::up();
    r.run.store(false, std::sync::atomic::Ordering::SeqCst);
    let mut im = judged(own_table(), &r);
    ImageStore::meta_filled(&mut im, range(lo, lo + size), 0x4040_4040);
    assert_eq!(proofs(&im), vec![why::FILL_BACKING_UNKNOWN]);
    assert_eq!(r.calls(), (1, 0), "no backing: no currency question");
    im.fresh_flip();
    assert_eq!(im.refills.meta_writes.unproven_dropped, [0, 1]);
    assert!(matches!(im.refills.meta.find(lo, lo + size), metaclear::Found::None));
}

#[test]
fn one_fill_over_mixed_exposure_keeps_its_protected_pieces() {
    let s = spec_at(0x10_bf90_0000, 64, 64);
    let (lo, size) = texture_dcc_meta(&s).unwrap();
    let hi = lo + size;
    let physical = 0x2_0000;
    let run = |guest, len, offset, exposure, writer_protected| crate::mem::BackingRun {
        guest,
        backing: crate::mem::DirectBacking { physical: physical + offset, len, lifetime: 7, exposure },
        writer_protected,
    };
    let parts = [
        run(lo, size, 0, 1, true),
        run(hi, size, size, 2, false),
        run(hi + size, size, 2 * size, 1, true),
    ];

    let report = Report::up();
    report.run.store(false, std::sync::atomic::Ordering::SeqCst);
    *report.backing_runs.lock().unwrap() = parts.to_vec();
    let mut images = judged(own_table(), &report);
    ImageStore::meta_filled(&mut images, range(lo, hi + 2 * size), 0x4040_4040);
    images.fresh_flip();

    assert_eq!(proofs(&images), vec!["protected", "protected"]);
    assert!(images.stale_carried_meta(lo, hi).is_ok());
    assert_eq!(images.stale_carried_meta(hi, hi + size), Err(why::FILL_STALE));
    assert!(images.stale_carried_meta(hi + size, hi + 2 * size).is_ok());
    let clear = images.texture_dcc_clear(&s).expect("an exact protected plane survives the flip");
    assert_eq!(floats(clear), [0.0, 0.0, 0.0, 1.0]);

    // A later exposure of the last physical run still invalidates that proof.
    report.exposed.lock().unwrap().push(physical + 2 * size);
    report.bump();
    images.refresh_carried_meta();
    assert_eq!(images.stale_carried_meta(hi + size, hi + 2 * size), Err(why::FILL_STALE));
}

#[test]
fn split_backing_requires_one_complete_direct_allocation_without_import_aliases() {
    let lo = 0x11_1000_1000;
    let hi = lo + 0x3000;
    let run = |guest, physical, lifetime, writer_protected| crate::mem::BackingRun {
        guest,
        backing: crate::mem::DirectBacking { physical, len: 0x1000, lifetime, exposure: 1 },
        writer_protected,
    };
    let left = run(lo, 0x1000, 7, true);
    let middle = run(lo + 0x1000, 0x2000, 7, false);
    let right = run(lo + 0x2000, 0x3000, 7, true);
    for (runs, alias) in [
        (vec![left, right], false),
        (vec![left, middle, run(right.guest, 0x4000, 7, true)], false),
        (vec![left, middle, run(right.guest, 0x3000, 8, true)], false),
        (vec![left, middle, right], true),
    ] {
        let report = Report::up();
        report.run.store(false, std::sync::atomic::Ordering::SeqCst);
        report.import_alias.store(alias, std::sync::atomic::Ordering::SeqCst);
        *report.backing_runs.lock().unwrap() = runs;
        let mut images = judged(own_table(), &report);
        ImageStore::meta_filled(&mut images, range(lo, hi), 0x4040_4040);
        images.fresh_flip();
        assert_eq!(images.stale_carried_meta(lo, lo + 0x1000), Err(why::FILL_STALE));
        assert!(images.refills.meta.is_empty());
    }
}

/// An event lets a protected fill retain both sides of a known byte write.
#[test]
fn an_event_over_a_protected_fill_still_drops_it_first() {
    use crate::gpu::native_frame::copyfresh::Event;
    let (base, w, h) = (0x10_bf90_0000u64, 64u32, 64u32);
    let (lo, size) = texture_dcc_meta(&spec_at(base, w, h)).expect("extent");
    let r = Report::up();
    let t = own_table();
    let mut im = judged(t, &r);
    ImageStore::meta_filled(&mut im, range(lo, lo + size), 0x4040_4040);
    t.invalidate(lo + 0x10, 0x20, Event::PortWrite);
    r.bump();
    im.fresh_flip();
    assert_eq!(im.refills.meta_writes.carried_dropped, (1, 0));
    assert!(matches!(im.refills.meta.find(lo + 0x10, lo + 0x30), metaclear::Found::None));
    assert!(im.stale_carried_meta(lo, lo + 0x10).is_ok());
    assert!(im.stale_carried_meta(lo + 0x30, lo + size).is_ok());
    assert_eq!(MetaWrites::proof_counts_of(&im.refills.meta_writes.carried), [2, 0, 0]);
}

#[test]
fn a_newer_partial_fill_survives_when_the_older_proof_expires() {
    let lo = 0x11_1000_1000;
    let r = Report::up();
    r.exposed.lock().unwrap().push(lo);
    let mut im = judged(own_table(), &r);
    ImageStore::meta_filled(&mut im, range(lo, lo + 0x100), 0x4040_4040);
    ImageStore::meta_filled(&mut im, range(lo + 0x20, lo + 0x40), 0x8080_8080);
    im.fresh_flip();
    assert_eq!(im.stale_carried_meta(lo, lo + 0x20), Err(why::FILL_STALE));
    assert_eq!(im.stale_carried_meta(lo + 0x40, lo + 0x100), Err(why::FILL_STALE));
    assert!(im.stale_carried_meta(lo + 0x20, lo + 0x40).is_ok());
    assert!(matches!(im.refills.meta.find(lo + 0x20, lo + 0x40), metaclear::Found::Whole(f) if f.word == 0x8080_8080));

    ImageStore::meta_filled(&mut im, range(lo + 0x10, lo + 0x18), u32::MAX);
    assert!(im.stale_carried_meta(lo + 0x10, lo + 0x18).is_ok());
    assert_eq!(im.stale_carried_meta(lo + 0x18, lo + 0x20), Err(why::FILL_STALE));
}

#[test]
fn live_bind_refresh_checks_only_the_carried_spans_named_by_new_events() {
    use crate::gpu::native_frame::copyfresh::Event;

    let lo = 0x11_1000_1000;
    let hi = lo + 0x100;
    let alias = lo + 0x20_0000;
    let table = own_table();
    let r = Report::up();
    let mut im = judged(table, &r);
    ImageStore::meta_filled(&mut im, range(lo, hi), 0x4040_4040);
    im.fresh_flip();
    r.exposed.lock().unwrap().push(hi);
    ImageStore::meta_filled(&mut im, range(hi, hi + 0x100), 0x8080_8080);

    // An event expressed at an unrelated VA cannot establish an intersection.
    table.invalidate(alias + 0x20, 1, Event::PortWrite);
    im.refresh_carried_meta();
    assert!(im.stale_carried_meta(lo, hi).is_ok());
    // The same byte range expressed at the held view excludes just that byte.
    table.invalidate(lo + 0x20, 1, Event::PortWrite);
    im.refresh_carried_meta();
    assert!(im.stale_carried_meta(lo, lo + 0x20).is_ok());
    assert_eq!(im.stale_carried_meta(lo + 0x20, lo + 0x21), Err(why::FILL_STALE));
    assert!(im.stale_carried_meta(lo + 0x21, hi).is_ok());
    assert!(im.stale_carried_meta(hi, hi + 0x100).is_ok());
    im.fresh_flip();
    assert_eq!(im.stale_carried_meta(hi, hi + 0x100), Err(why::FILL_STALE));
}

#[test]
fn an_event_after_a_current_fill_expires_only_the_written_span() {
    use crate::gpu::native_frame::copyfresh::Event;

    let spec = spec_at(0x10_bf90_0000, 64, 64);
    let (lo, size) = texture_dcc_meta(&spec).unwrap();
    let hi = lo + size;
    for cpu_writable in [false, true] {
        let table = own_table();
        let report = Report::up();
        if cpu_writable {
            report.exposed.lock().unwrap().push(lo);
        }
        let mut images = judged(table, &report);
        ImageStore::meta_filled(&mut images, range(lo, hi), 0x4040_4040);
        images.refresh_carried_meta();
        assert_eq!(report.calls(), (1, 1), "a quiet bind does not recheck the kernel");
        assert!(images.texture_dcc_clear_candidate(&spec).is_some());

        table.invalidate(hi, 4, Event::PortWrite);
        images.refresh_carried_meta();
        assert!(images.texture_dcc_clear_candidate(&spec).is_some(), "an adjacent write is disjoint");

        table.invalidate(lo + 4, 4, Event::PortWrite);
        images.refresh_carried_meta();
        assert_eq!(images.stale_carried_meta(lo + 4, lo + 8), Err(why::FILL_STALE));
        assert!(images.stale_carried_meta(lo, lo + 4).is_ok());
        assert!(images.stale_carried_meta(lo + 8, hi).is_ok());
        assert!(images.texture_dcc_clear_candidate(&spec).is_none());

        ImageStore::meta_filled(&mut images, range(lo, hi), 0x8080_8080);
        images.refresh_carried_meta();
        assert!(images.stale_carried_meta(lo, hi).is_ok());
        let clear = images.texture_dcc_clear(&spec).expect("the later fill replaces the expired value");
        assert_eq!(floats(clear), [1.0, 1.0, 1.0, 0.0]);
    }
}

#[test]
fn a_current_protected_fill_is_rechecked_when_another_view_exposes_its_backing() {
    let spec = spec_at(0x10_bf90_0000, 64, 64);
    let (lo, size) = texture_dcc_meta(&spec).unwrap();
    let hi = lo + size;
    let other = hi + 0x1000;
    let report = Report::up();
    let mut images = judged(own_table(), &report);
    ImageStore::meta_filled(&mut images, range(lo, hi), 0x4040_4040);
    ImageStore::meta_filled(&mut images, range(other, other + size), 0x8080_8080);
    report.exposed.lock().unwrap().push(lo);
    report.bump();
    images.refresh_carried_meta();
    assert_eq!(report.calls(), (2, 3), "two capture queries and one batched recheck");
    assert_eq!(images.stale_carried_meta(lo, hi), Err(why::FILL_STALE));
    assert!(images.texture_dcc_clear_candidate(&spec).is_none());
    assert!(matches!(images.refills.meta.find(other, other + size), metaclear::Found::Whole(_)));
    images.refresh_carried_meta();
    assert_eq!(report.calls(), (2, 3), "quiet bind reuses the recheck");
}

#[test]
fn a_consumed_fill_can_still_leave_a_held_image_stale() {
    let (base, w, h) = (0x10_bf90_0000u64, 64u32, 64u32);
    let spec = spec_at(base, w, h);
    let (lo, size) = texture_dcc_meta(&spec).expect("extent");
    for exposed in [true, false] {
        let r = Report::up();
        if exposed {
            r.exposed.lock().unwrap().push(lo);
        }
        let mut im = judged(own_table(), &r);
        let layout = super::refill::layout_of(27, 56, 64, 64, 1, 1);
        im.surf_insert(base, super::refill::entry(base, layout, vk::Format::R8G8B8A8_UNORM, Made::Texture, 1, 1));
        im.note_compression(base, true);
        im.meta_note_dcc(base, lo, size);
        ImageStore::meta_filled(&mut im, range(lo, lo + size), 0x4040_4040);
        let clear = im.texture_dcc_clear(&spec).expect("the texture consumes the pending clear");
        assert_eq!(floats(clear), [0.0, 0.0, 0.0, 1.0]);
        assert!(matches!(im.refills.meta.find(lo, lo + size), metaclear::Found::None));
        // Model the recorded clear's image write. An unwritten guest copy
        // would be retired independently by fresh_flip without a stream hook.
        im.after_meta_clear(base, Some((0, 0)));
        assert!(im.meta_cleared(base));
        assert!(!im.is_pure_copy(base, &im.active.surfaces[&base]));

        im.fresh_flip();
        assert!(im.active.surfaces.contains_key(&base), "the cleared image remains held");
        if exposed {
            assert!(!im.meta_cleared(base));
            assert_eq!(im.stale_held_meta(base), Err(why::FILL_STALE));
            let arena = KeyArena::of(0x80);
            assert!(matches!(im.texture_dcc_from_keys(&arena, &spec), KeysMade::Hole));
            assert!(im.refills.meta_writes.said.contains(&(base, why::FILL_STALE)));
            assert_eq!(arena.reads.get(), 0);
        } else {
            assert!(im.meta_cleared(base));
            assert_eq!(im.stale_held_meta(base), Ok(()));
        }

        // A newer fill proves this frame's clear even after the old proof
        // expires. Its opposite alpha value distinguishes the two writes.
        ImageStore::meta_filled(&mut im, range(lo, lo + size), 0x8080_8080);
        assert_eq!(im.stale_held_meta(base), Ok(()));
        let clear = im.texture_dcc_clear(&spec).expect("consume the newer clear");
        assert_eq!(floats(clear), [1.0, 1.0, 1.0, 0.0]);
        im.after_meta_clear(base, Some((0, 0)));
        assert!(im.meta_cleared(base));
    }
}

/// Must change nothing: a replay run (no live engine) records no proof and asks the memory manager nothing.
#[test]
fn a_replay_run_records_no_proof_and_calls_no_kernel() {
    let (base, w, h) = (0x10_bf90_0000u64, 64u32, 64u32);
    let (lo, size) = texture_dcc_meta(&spec_at(base, w, h)).expect("extent");
    let r = Report::up();
    let mut im = replay();
    im.refills.meta_writes.writers = Some(Box::new(MockWriters(r.clone())));
    ImageStore::meta_filled(&mut im, range(lo, lo + size), 0x4040_4040);
    r.bump();
    im.fresh_flip();
    im.meta_carried_flip(7);
    assert_eq!(r.calls(), (0, 0));
    assert!(im.refills.meta_writes.carried.is_empty());
    assert_eq!(im.refills.meta_writes.proven_checks, 0);
}

/// This metadata fill needs actual color contents. Both the first bind and a
/// held image refresh keep the named refusal until a native producer exists.
#[test]
fn pending_single_refuses_creation_and_refresh_without_native_color() {
    let base = 0x10_bf90_0000;
    let mut words = words_at(base, 64, 64, true, true);
    words[1] = (words[1] & !(0x1ff << 20)) | (71 << 20);
    let spec = texture_spec(&words).unwrap();
    assert_eq!(spec.format, vk::Format::R16G16B16A16_SFLOAT);
    let (lo, size) = texture_dcc_meta(&spec).unwrap();
    let layout = spec.layout.as_ref().unwrap();
    let data = GuestRange { base, len: layout.slice_size };
    assert_eq!((size, data.len), (0x1000, 0x10000));
    let mut im = live();
    im.meta_writes_note(lo, lo + size);
    im.meta_writes_note(base, base + data.len);
    im.refills.meta.add(lo, lo + size, 0x1010_1010);
    assert!(im.texture_dcc_clear(&spec).is_none() && !im.texture_dcc_plain(&spec));
    let reason = metaclear::name::DCC_COMP_TO_SINGLE;
    assert_eq!(im.texture_dcc_bind_clear(&spec, true, None).err(), Some(reason));
    im.surf_insert(base, super::refill::entry(base, layout.clone(), spec.format, Made::Texture, 1, 1));
    im.note_compression(base, true);
    im.meta_note_dcc(base, lo, size);
    ImageStore::memory_written(&mut im, data);
    assert_eq!(im.texture_dcc_bind_clear(&spec, true, None).err(), Some(reason));
    assert!(!im.meta_plain(base) && !im.meta_cleared(base));
    ImageStore::meta_filled(&mut im, range(lo, lo + size), 0);
    let clear = im.texture_dcc_bind_clear(&spec, true, None).unwrap().expect("a whole native clear");
    assert_eq!(floats(clear.value), [0.0; 4]);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// live17 unit D: a DCC texture whose metadata nothing of the engine wrote or filled (`NoFill`) takes its first contents from the game's own bytes
// of that metadata when one code fills them (`cpu_meta_start`), the decision a game fill of the same word gets. Plan and records only (no device).
// ---------------------------------------------------------------------------------------------------------------------------------------------

use crate::gpu::native_frame::images::planes::DccWordStart;

/// The words a register clear of RGBA8 unorm was applied with (R 0x20, G 0x40, B 0x80, A 0xFF).
const CPU_REGISTER_WORDS: [u32; 2] = [0xFF80_4020, 0];

fn said_kinds(im: &NativeImages<ImageCensusOnly>) -> Vec<(u64, &'static str)> {
    im.refills.meta_writes.starts.said.iter().copied().collect()
}

fn clear_of(start: Option<DccWordStart>) -> [f32; 4] {
    match start {
        Some(DccWordStart::Clear(v)) => floats(v),
        _ => panic!("not a clear"),
    }
}

/// gfx #8's shape (a 256x256 texture whose 4 KiB of metadata the game's CPU left at 0x00) is cleared to zero; every clear code gives the value a fill of
/// the same word gives, for every address and size of the log; 0xFF is the plain upload. One read of the extent each.
#[test]
fn n20d_one_code_in_the_games_own_metadata_gives_what_a_fill_of_the_code_gives() {
    for (base, w, h) in LOG_TEXTURES {
        let s = spec_at(base, w, h);
        for key in [0x00u8, 0x40, 0x80, 0xC0] {
            let arena = KeyArena::of(key);
            let mut im = live();
            let start = im.cpu_meta_start(&arena, &s);
            let fill = from_fill(&s, u32::from_ne_bytes([key; 4])).expect("the fill rule's value");
            assert_eq!(clear_of(start), floats(fill), "{base:#x} {w}x{h} key {key:#x}");
            assert_eq!(arena.reads.get(), 1, "one read of the metadata extent");
            assert!(said_kinds(&im).is_empty(), "no refusal line for a taken code");
        }
        let arena = KeyArena::of(0xFF);
        let mut im = live();
        assert!(matches!(im.cpu_meta_start(&arena, &s), Some(DccWordStart::Plain)), "{base:#x}");
        assert_eq!(arena.reads.get(), 1);
    }
    let s = spec_at(0x11_4370_0000, 256, 256);
    assert_eq!(texture_dcc_meta(&s).map(|m| m.1), Ok(0x1000), "gfx #8's metadata is 4 KiB");
    let mut im = live();
    assert_eq!(clear_of(im.cpu_meta_start(&KeyArena::of(0x00), &s)), [0.0; 4]);
}

/// A metadata extent over one read chunk is read in chunks, every byte checked: one different byte in the last chunk makes the keys mixed.
#[test]
fn n20d_a_large_metadata_extent_is_read_whole_in_chunks() {
    let s = spec_at(0x10_0000_0000, 16384, 16384);
    let (_, size) = texture_dcc_meta(&s).expect("extent");
    assert!(size > 1 << 20, "{size:#x}");
    let arena = KeyArena::of(0x00);
    let mut im = live();
    assert_eq!(clear_of(im.cpu_meta_start(&arena, &s)), [0.0; 4]);
    assert_eq!(u64::from(arena.reads.get()), size.div_ceil(1 << 20));
    // The arena indexes its key by address: a key as long as the extent plus one has one byte per address, so one 0xFF at the last address is one byte.
    let (lo, _) = texture_dcc_meta(&s).expect("extent");
    let mut odd = KeyArena::of(0x00);
    odd.key = vec![0u8; size as usize + 1];
    let at = (lo as usize + size as usize - 1) % odd.key.len();
    odd.key[at] = 0xFF;
    let mut im = live();
    assert!(im.cpu_meta_start(&odd, &s).is_none());
    assert_eq!(said_kinds(&im), [(s.t.base, "mixed")]);
}

/// Code 0x20: the colour is the clear words the game set on the writing target (the same value a register clear of that target gives); with none recorded
/// the texture stays on `texture_dcc_register_clear_unread`, one line.
#[test]
fn n20d_code_0x20_takes_the_game_set_clear_words_or_stays_unread() {
    let s = spec_at(0x10_0b52_0000, 64, 64);
    let base = s.t.base;
    let mut im = live();
    assert!(im.cpu_meta_start(&KeyArena::of(0x20), &s).is_none());
    assert_eq!(said_kinds(&im), [(base, "refused")]);
    assert!(im.cpu_meta_start(&KeyArena::of(0x20), &s).is_none());
    assert_eq!(said_kinds(&im).len(), 1, "one line a texture");
    let mut im = live();
    im.active.register_clear_words.insert(base, crate::gpu::native_frame::images::create::RegisterClear { words: CPU_REGISTER_WORDS, format: s.format, comp_swap: 0 });
    let oracle = metaclear::dcc_clear(metaclear::DccCode::Register, vk::Format::R8G8B8A8_UNORM, 0, Some(CPU_REGISTER_WORDS)).expect("the target's own value");
    assert_eq!(clear_of(im.cpu_meta_start(&KeyArena::of(0x20), &s)), floats(oracle));
    assert!(said_kinds(&im).is_empty());
    // A writer of another format: the words are packed for it, the image is read in another.
    let mut im = live();
    im.active.register_clear_words.insert(base, crate::gpu::native_frame::images::create::RegisterClear { words: CPU_REGISTER_WORDS, format: vk::Format::R16G16B16A16_SFLOAT, comp_swap: 0 });
    assert!(im.cpu_meta_start(&KeyArena::of(0x20), &s).is_none());
    assert_eq!(said_kinds(&im), [(base, "refused")]);
}

/// Mixed keys and comp-to-single (0x10) keep the hole (`texture_dcc`) until the owner rules (live17 OD1), and one line per texture counts them; a key
/// that is no code (a compressed block) and an arena that refuses name their reason. No clear, no upload is taken for any of them.
#[test]
fn n20d_mixed_keys_and_comp_to_single_keep_the_hole_and_are_counted() {
    let s = spec_at(0x10_bf90_0000, 64, 64);
    let base = s.t.base;
    let one = |arena: &KeyArena| {
        let mut im = live();
        let start = im.cpu_meta_start(arena, &s);
        (start.is_none(), said_kinds(&im))
    };
    assert_eq!(one(&KeyArena::of(0x10)), (true, vec![(base, "mixed")]), "comp to single");
    let mut mixed = KeyArena::of(0xFF);
    mixed.key = vec![0xFF, 0x00];
    assert_eq!(one(&mixed), (true, vec![(base, "mixed")]));
    mixed.key = vec![0xFF, 0xFF, 0xFF, 0x40];
    assert_eq!(one(&mixed), (true, vec![(base, "mixed")]), "one key among 0xFF");
    assert_eq!(one(&KeyArena::of(0x37)), (true, vec![(base, "refused")]), "no code");
    let mut arena = KeyArena::of(0xFF);
    arena.refuse = Some("gpu_write_pending_fixture");
    assert_eq!(one(&arena), (true, vec![(base, "refused")]));
    assert_eq!(arena.reads.get(), 1, "the one read that was refused");
    // The extent the T# names is not proven: nothing is read.
    let plain_t = texture_spec(&words_at(base, 64, 64, false, true)).expect("a T# with no DCC");
    let arena = KeyArena::of(0xFF);
    let mut im = live();
    assert!(im.cpu_meta_start(&arena, &plain_t).is_none());
    assert_eq!(arena.reads.get(), 0, "no DCC, no read");
}

/// Must change nothing: any GPU writer, booked or unknown, any fill the game issued, a replay run, and a stale span keep the hole with no read of the
/// game's bytes. (The same cases `dcc_unfilled_start` names `ProducerBooked` and `FillNotTaken` for.)
#[test]
fn n20d_a_gpu_writer_a_fill_or_a_replay_run_keeps_the_hole_and_reads_nothing() {
    let (base, w, h) = (0x10_bf90_0000u64, 64u32, 64u32);
    let s = spec_at(base, w, h);
    let (lo, size) = texture_dcc_meta(&s).expect("extent");
    let hi = lo + size;
    let cases: Vec<(&str, Box<dyn Fn(&mut NativeImages<ImageCensusOnly>)>)> = vec![
        ("a recorded buffer write over the metadata", Box::new(move |im| ImageStore::memory_written(im, range(lo, hi)))),
        ("a skipped command's write", Box::new(move |im| ImageStore::skipped_wrote(im, range(lo + 0x10, lo + 0x20), false, &[]))),
        ("a proven fill of the metadata", Box::new(move |im| ImageStore::meta_filled(im, range(lo, hi), 0))),
        ("a partial fill of the metadata", Box::new(move |im| ImageStore::meta_filled(im, range(lo, lo + 0x100), 0))),
        ("a texture write through a T# whose metadata is this one", Box::new(move |im| ImageStore::unrun_texture_write(im, &words_at(base, w, h, true, true)))),
        ("a write of unknown extent", Box::new(|im| ImageStore::memory_write_unknown(im))),
    ];
    for (what, hook) in cases {
        let arena = KeyArena::of(0x00);
        let mut im = live();
        hook(&mut im);
        assert!(im.cpu_meta_start(&arena, &s).is_none(), "{what}");
        assert_eq!(arena.reads.get(), 0, "{what}: the arena is not asked");
        assert!(said_kinds(&im).is_empty(), "{what}: the booked cases keep their own line, `no_fill_producer_booked`");
    }
    // A write beside the metadata is no producer of it: the route is taken.
    let arena = KeyArena::of(0x00);
    let mut im = live();
    ImageStore::memory_written(&mut im, range(hi, hi + 0x1000));
    assert_eq!(clear_of(im.cpu_meta_start(&arena, &s)), [0.0; 4]);
    // A replay run records nothing to prove "no GPU command wrote it", so it takes nothing and reads nothing.
    let arena = KeyArena::of(0x00);
    let mut im = replay();
    assert!(im.cpu_meta_start(&arena, &s).is_none());
    assert_eq!(arena.reads.get(), 0);
    assert!(im.refills.meta_writes.is_empty());
    // A stale span over the metadata (a dropped fill) is no fresh bytes of the game.
    let arena = KeyArena::of(0x00);
    let r = Report::up();
    let mut im = judged(own_table(), &r);
    ImageStore::meta_filled(&mut im, range(lo, hi), 0x4040_4040);
    r.exposed.lock().unwrap().push(lo);
    r.bump();
    im.fresh_flip();
    assert_eq!(im.stale_carried_meta(lo, hi), Err(why::FILL_STALE));
    assert!(im.cpu_meta_start(&arena, &s).is_none());
    assert_eq!(arena.reads.get(), 0);
}

/// The image made from the game's own bytes is held like a carried fill: a CPU-writable backing is carried with a write-watch claim only, a protected
/// one is dropped when a CPU writer is exposed to it, and the dropped span is stale, so a later read of the held image is refused
/// (`dcc_carried_fill_stale`). A quiet flip keeps it.
#[test]
fn n20d_the_held_image_is_dropped_when_the_cpu_can_write_its_metadata() {
    use crate::gpu::native_frame::copyfresh::Event;
    let (base, w, h) = (0x10_bf90_0000u64, 64u32, 64u32);
    let s = spec_at(base, w, h);
    let (lo, size) = texture_dcc_meta(&s).expect("extent");
    let layout = super::refill::layout_of(27, 56, 64, 64, 1, 1);
    let held = |r: &std::sync::Arc<Report>| {
        let mut im = judged(own_table(), r);
        assert_eq!(clear_of(im.cpu_meta_start(&KeyArena::of(0x00), &s)), [0.0; 4]);
        // What the caller does after the image is made (`texture_surface_of`). (A colour entry: a pure copy of the data is retired at a flip when no
        // stream source is installed, as this test engine has none; that is the copy's own freshness, not the metadata's.)
        im.surf_insert(base, super::refill::entry(base, layout.clone(), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 1));
        im.meta_note_dcc(base, lo, size);
        im.meta_carry_note(lo, lo + size);
        im
    };
    let r = Report::up();
    let mut im = held(&r);
    assert_eq!(proofs(&im), vec!["protected"]);
    im.fresh_flip();
    im.fresh_flip();
    assert_eq!(proofs(&im), vec!["protected"], "kept over quiet flips");
    assert!(im.stale_held_meta(base).is_ok());
    r.exposed.lock().unwrap().push(lo);
    r.bump();
    im.fresh_flip();
    assert!(proofs(&im).is_empty(), "a CPU writer was exposed to the bytes: the proof ended");
    assert_eq!(im.stale_held_meta(base), Err(why::FILL_STALE));
    // The CPU-writable backing from the start: unproven, and with no write watch (no claim) dropped at the first flip.
    let r = Report::up();
    r.exposed.lock().unwrap().push(lo);
    let mut im = held(&r);
    assert_eq!(proofs(&im), vec![why::FILL_CPU_WRITABLE]);
    im.fresh_flip();
    assert!(proofs(&im).is_empty());
    assert_eq!(im.stale_held_meta(base), Err(why::FILL_STALE));
    // An event that names the bytes (the port's own write, a stream chunk) drops it too.
    let t = own_table();
    let r = Report::up();
    let mut im = judged(t, &r);
    assert_eq!(clear_of(im.cpu_meta_start(&KeyArena::of(0x00), &s)), [0.0; 4]);
    im.surf_insert(base, super::refill::entry(base, layout.clone(), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 1));
    im.meta_note_dcc(base, lo, size);
    im.meta_carry_note(lo, lo + size);
    t.invalidate(lo, 0x10, Event::PortWrite);
    im.fresh_flip();
    assert_eq!(im.stale_held_meta(base), Err(why::FILL_STALE));
    // A later GPU writer of the metadata stops the route for the next texture (the booked case).
    let mut im = live();
    im.meta_writes_note(lo, lo + size);
    assert!(im.cpu_meta_start(&KeyArena::of(0x00), &s).is_none());
}

/// The command that booked a texture's metadata is kept with the range, named in the `no_fill_producer_booked` line and kept for the census link.
#[test]
fn n20d_the_booking_command_is_kept_with_each_touched_range() {
    use crate::gpu::native_frame::compute::{cmd_name, CMD_SEQ_BITS};
    let s = spec_at(0x10_ea90_0000, 64, 64);
    let (lo, size) = texture_dcc_meta(&s).expect("extent");
    let gfx = |seq: u64| (0xFFFFu64 << CMD_SEQ_BITS) | seq;
    let mut im = live();
    assert_eq!(im.dcc_booker(&s), None, "nothing booked");
    im.contents.ledger.cmd = gfx(2043);
    im.meta_writes_note(lo + 0x10, lo + 0x20);
    im.contents.ledger.cmd = gfx(2100);
    im.meta_writes_note(lo + size + 0x1000, lo + size + 0x2000);
    assert_eq!(im.dcc_booker(&s).map(cmd_name), Some("gfx#2043".to_string()), "the range beside the metadata is not its booker");
    // The newest booker of the range wins.
    im.contents.ledger.cmd = gfx(2200);
    im.meta_writes_note(lo + size - 4, lo + size + 4);
    assert_eq!(im.dcc_booker(&s).map(cmd_name), Some("gfx#2200".to_string()));
    // One command's neighbouring notes are one record.
    im.contents.ledger.cmd = gfx(2300);
    for i in 0..64u64 {
        im.meta_writes_note(0x20_0000_0000 + i * 0x100, 0x20_0000_0000 + (i + 1) * 0x100);
    }
    assert_eq!(im.refills.meta_writes.booked.iter().filter(|b| b.2 == gfx(2300)).count(), 1);
    // The start note keeps it by base for the census, and `touched` still decides the start.
    assert_eq!(im.dcc_unfilled_start(&s), DccStart::ProducerBooked(why::DEVICE_WRITTEN));
    assert_eq!(im.dcc_booked_by(s.t.base), None);
    im.dcc_start_note(&s, DccStart::ProducerBooked(why::DEVICE_WRITTEN));
    assert_eq!(im.dcc_booked_by(s.t.base).map(cmd_name), Some("gfx#2200".to_string()));
    // A command of unknown extent: the first such command.
    let mut im = live();
    im.contents.ledger.cmd = gfx(7);
    im.meta_writes_unknown();
    im.contents.ledger.cmd = gfx(9);
    im.meta_writes_unknown();
    assert_eq!(im.dcc_booker(&s).map(cmd_name), Some("gfx#7".to_string()));
    // A texture of another case names no booker, and a replay run keeps no record.
    let mut im = live();
    im.dcc_start_note(&s, DccStart::NoFill);
    assert_eq!(im.dcc_booked_by(s.t.base), None);
    let mut im = replay();
    im.contents.ledger.cmd = gfx(5);
    im.meta_writes_note(lo, lo + size);
    im.dcc_start_note(&s, DccStart::ProducerBooked(why::DEVICE_WRITTEN));
    assert!(im.refills.meta_writes.booked.is_empty());
    assert_eq!(im.dcc_booked_by(s.t.base), None);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// live17 unit D (n20dq): a whole comp to single (0x10) fill of a colour target or a texture is composed with Vulkan copies (`dcccompose.rs`) when it fits
// the device's budget, instead of refused. Made-up device reports only; the copies themselves are recorded on a device (the device tests of `planes.rs`).
// ---------------------------------------------------------------------------------------------------------------------------------------------

mod dq {
    use super::*;
    use crate::gpu::native_frame::images::refill::dcccompose::{self, Heap, MemoryReport};
    use crate::gpu::native_frame::dccextent;
    use crate::gpu::native_frame::images::refill::dcckeymap;
    use crate::gpu::native_frame::images::refill::dcckeys::{self, Compose};
    use crate::gpu::native_frame::issue::seam::fakes::{NoteRecorder, OneRun};
    use crate::gpu::native_frame::issue::seam::{Hole, HoleSink};

    struct Sink;
    impl HoleSink for Sink {
        fn hole(&mut self, _h: Hole) {}
    }

    const GIB: u64 = 1 << 30;

    fn heap(device_local: bool, size: u64, budget: Option<(u64, u64)>) -> Heap {
        Heap { device_local, size, budget }
    }

    fn report(heaps: Vec<Heap>) -> MemoryReport {
        MemoryReport { heaps, max_image_dimension_2d: 16384, ..MemoryReport::default() }
    }

    /// The compose of a 64x64 RGBA8 texture whose every key is comp to single, and its metadata bytes.
    fn single_compose() -> (TextureSpec, Box<Compose>) {
        let s = spec_at(0x10_bf90_0000, 64, 64);
        let (_, size) = texture_dcc_meta(&s).expect("extent");
        let shape = dcckeys::dcc_shape(&s).expect("shape");
        (s, dcckeys::uniform_single_compose(&shape, size).expect("a comp to single compose"))
    }

    /// Item 4: the allowance is the device report's: a share of the room of the device local heap with the most room, a named fraction of its size when the
    /// device reports no budget, and nothing without a device local heap.
    #[test]
    fn the_budget_is_the_devices_report_and_not_a_number() {
        // With VK_EXT_memory_budget: (budget - usage) / SHARE_DIV of the best device local heap; a host heap never counts.
        let r = report(vec![heap(true, 8 * GIB, Some((2 * GIB, 6 * GIB))), heap(false, 64 * GIB, Some((0, 64 * GIB))), heap(true, GIB, Some((0, GIB)))]);
        assert_eq!(dcccompose::frame_allowance(&r), 4 * GIB / dcccompose::SHARE_DIV);
        // Without it: the heap's size over the named fallback.
        let r = report(vec![heap(true, 8 * GIB, None)]);
        assert_eq!(dcccompose::frame_allowance(&r), 8 * GIB / dcccompose::NO_BUDGET_DIV);
        // A heap already past its budget, a host only report, and no report give nothing.
        assert_eq!(dcccompose::frame_allowance(&report(vec![heap(true, 8 * GIB, Some((7 * GIB, 6 * GIB)))])), 0);
        assert_eq!(dcccompose::frame_allowance(&report(vec![heap(false, 8 * GIB, None)])), 0);
        assert_eq!(dcccompose::frame_allowance(&MemoryReport::default()), 0);
        // A bigger device gives a bigger allowance (not one number).
        let small = dcccompose::frame_allowance(&report(vec![heap(true, 2 * GIB, None)]));
        let big = dcccompose::frame_allowance(&report(vec![heap(true, 16 * GIB, None)]));
        assert!(big > small && small > 0);
    }

    /// Item 4: the scratch cells are laid in as many columns as the device's image limit lets them; a limit too small for even one tile is no grid.
    #[test]
    fn the_scratch_grid_fits_the_devices_image_limit() {
        assert_eq!(dcccompose::scratch_grid_within(1000, (4, 4), 16384), Some((256, (1024, 16))));
        assert_eq!(dcccompose::scratch_grid_within(1000, (4, 4), 512), Some((128, (512, 32))));
        // 259200 tiles of 8x4 (a 4K RGBA16F image): 256 cells a row is 2048 wide and 1013 rows of 4: inside 16384.
        assert_eq!(dcccompose::scratch_grid_within(259_200, (8, 4), 16384), Some((256, (2048, 4052))));
        // A limit under the tile: none. No tile: none.
        assert_eq!(dcccompose::scratch_grid_within(2, (16, 16), 16), None);
        assert_eq!(dcccompose::scratch_grid_within(0, (4, 4), 16384), None);
        assert_eq!(dcccompose::scratch_grid_within(5, (4, 4), 0), None);
    }

    /// Item 4: every tile of a whole 0x10 fill is a single, and each takes the first texel of its 256 byte block; the cost is counted without a device.
    #[test]
    fn a_whole_comp_to_single_fill_makes_every_tile_a_single() {
        let (s, c) = single_compose();
        assert!(c.clears.is_empty());
        let texels: u64 = c.singles.iter().map(|r| u64::from(r.w) * u64::from(r.h)).sum();
        assert_eq!(texels, u64::from(s.t.width) * u64::from(s.t.height), "every texel of the level is in a single tile");
        for (r, o) in c.singles.iter().zip(&c.origins) {
            assert_eq!(Some(*o), dcckeymap::block_origin(2, r.x, r.y), "RGBA8 is four bytes a texel");
        }
        let cost = dcccompose::cost(&c, 4, None);
        assert_eq!(cost.tiles, c.singles.len() as u64);
        assert!(cost.calls > 0 && cost.calls <= 2 * (6 + 6) && cost.regions >= cost.tiles && cost.scratch_bytes > 0);
        assert_eq!(cost.region_bytes, cost.regions * dcccompose::REGION_BYTES);
        assert_eq!(cost.need(), cost.scratch_bytes + cost.region_bytes);
        // A bigger image costs more of both (the count follows the image, not a constant).
        let big = spec_at(0x10_bf90_0000, 256, 256);
        let (_, size) = texture_dcc_meta(&big).unwrap();
        let bigger = dcckeys::uniform_single_compose(&dcckeys::dcc_shape(&big).unwrap(), size).unwrap();
        assert!(dcccompose::cost(&bigger, 4, None).need() > cost.need());
    }

    /// D2 item 3: a whole comp to single fill needs no key place, so the compose covers every swizzle mode that has DCC (4KB_R_X, 64KB_R_X, 64KB_Z_X) and every sample
    /// count, and keeps its named refusals for what has no source: a mode with no DCC (`MODE_UNADDRESSED`), a shape no layout fills, and metadata too small.
    #[test]
    fn a_single_compose_covers_every_mode_with_dcc_and_sample_count() {
        let s = spec_at(0x10_bf90_0000, 64, 64);
        let (_, size) = texture_dcc_meta(&s).unwrap();
        let shape = dcckeys::dcc_shape(&s).unwrap();
        let whole = dcckeys::uniform_single_compose(&shape, size).expect("the mode of the T#");
        for mode in [dccextent::SW_4KB_R_X, dccextent::SW_64KB_R_X, dccextent::SW_64KB_Z_X] {
            let c = dcckeys::uniform_single_compose(&dcckeymap::Shape { sw_mode: mode, ..shape.clone() }, size).unwrap_or_else(|e| panic!("mode {mode}: {e:?}"));
            assert_eq!((c.singles.len(), c.tile, c.samples), (whole.singles.len(), whole.tile, 1), "mode {mode}: the same blocks");
        }
        // A mode with no DCC (S_X 25, D_X 26... any not in the three, VAR_R_X 31, linear 0): named, never composed.
        for mode in [0, 1, 5, 9, 17, 21, 22, 25, 26, 28, 31] {
            let bad = dcckeymap::Shape { sw_mode: mode, ..shape.clone() };
            assert_eq!(dcckeys::uniform_single_compose(&bad, size).err().map(|e| e.0), Some(dcckeymap::MODE_UNADDRESSED), "mode {mode}");
        }
        // 2, 4 and 8 samples (one level): every sample plane takes the same blocks, and the compose says its count; the extent is not asked of one sample's rule.
        for samples in [2u32, 4, 8] {
            let c = dcckeys::uniform_single_compose(&dcckeymap::Shape { samples, ..shape.clone() }, size).unwrap_or_else(|e| panic!("{samples} samples: {e:?}"));
            assert_eq!((c.singles.len(), c.samples), (whole.singles.len(), samples));
        }
        // Counts that are no sample count, and a multisampled chain (addrlib rejects msaa with mipmaps), have no shape.
        for samples in [0u32, 3, 16] {
            assert_eq!(dcckeys::uniform_single_compose(&dcckeymap::Shape { samples, ..shape.clone() }, size).err().map(|e| e.0), Some(metaclear::name::EXTENT_UNPROVEN), "{samples}");
        }
        let chain = dcckeymap::Shape { samples: 4, levels: 2, mips: vec![(64, 64), (32, 32)], first_tail: 2, ..shape.clone() };
        assert_eq!(dcckeys::uniform_single_compose(&chain, size).err().map(|e| e.0), Some(metaclear::name::EXTENT_UNPROVEN));
        // An element over 16 bytes has no `Block256_2d` row (and no format a T# or a colour target can hold); no bytes of metadata is no extent.
        assert_eq!(dcckeys::uniform_single_compose(&dcckeymap::Shape { bytes: 32, ..shape.clone() }, size).err().map(|e| e.0), Some(metaclear::name::EXTENT_UNPROVEN));
        assert_eq!(dcckeys::uniform_single_compose(&shape, 0).err().map(|e| e.0), Some(metaclear::name::EXTENT_UNPROVEN));
        // One sample: metadata smaller than the shape's own extent is refused (the walk's old "keys end before a place").
        assert_eq!(dcckeys::uniform_single_compose(&shape, size - 1).err().map(|e| e.0), Some(metaclear::name::EXTENT_UNPROVEN));
    }

    /// Item 4: a compose over the frame's allowance is not made and the refusal keeps its name, with the measured need; the allowance is the device's less
    /// what this frame's composes took, and a later frame starts again.
    #[test]
    fn over_the_budget_keeps_the_refusal_name_and_the_measured_need() {
        let (s, c) = single_compose();
        let mut im = NativeImages::new();
        let need = dcccompose::cost(&c, 4, None).need();
        // A made-up device that offers the copies of the colour format and its unsigned twin.
        let both = vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST;
        let uint = msaaimg::uint_format(4).expect("a 4 byte texel has an unsigned twin");
        vkformat::made_up_device(Some((true, [(s.format, both), (uint, both)].into_iter().collect())));
        // Room for exactly the need (8 times it in a heap that reports its budget).
        im.refills.meta_writes.compose_report = Some(report(vec![heap(true, 64 * GIB, Some((0, need * dcccompose::SHARE_DIV)))]));
        let fit = im.compose_measure(s.format, &c);
        assert!(fit.fits() && fit.cost.need() == need && fit.taken == 0, "{fit:?}");
        // What the frame's earlier composes took is not there again.
        im.refills.meta_writes.compose_frame = (im.contents.frame_no, 1);
        assert!(!im.compose_measure(s.format, &c).fits());
        // Another frame starts from nothing.
        im.contents.frame_no += 1;
        assert!(im.compose_measure(s.format, &c).fits());
        // A device with less room: refused by the kept name, with the cost measured, nothing made.
        im.refills.meta_writes.compose_report = Some(report(vec![heap(true, 64 * GIB, Some((0, need * dcccompose::SHARE_DIV - dcccompose::SHARE_DIV)))]));
        let refused = im.compose_prepare_for(s.format, &c).err().expect("over the budget");
        assert_eq!(refused.0, dcccompose::SCRATCH_BUDGET);
        assert_eq!(refused.1.need(), need);
        // No device at all: nothing fits.
        im.refills.meta_writes.compose_report = Some(MemoryReport::default());
        assert_eq!(im.compose_prepare_for(s.format, &c).err().map(|e| e.0), Some(dcccompose::SCRATCH_BUDGET));
        // A device that does not offer the copies keeps the older name (the budget is not asked).
        vkformat::made_up_device(Some((true, [(s.format, vk::FormatFeatureFlags::SAMPLED_IMAGE)].into_iter().collect())));
        assert_eq!(im.compose_prepare_for(s.format, &c).err().map(|e| e.0), Some(why::COMPOSE_UNOFFERED));
        vkformat::made_up_device(None);
    }

    /// A made-up 64x64 RGBA8 colour target at `base` held with no device image, its DCC metadata at `meta`.
    fn color_target() -> (NativeImages, TargetSpec, crate::gpu::native_frame::images::target_spec::MetaBind) {
        use crate::gpu::native_frame::images::target_spec::{target_desc, ColorForm, MetaBind, MetaKind};
        let t = TargetSpec { base: 0x1103_1000_00, format: vk::Format::R8G8B8A8_UNORM, width: 64, height: 64, layers: 1, slice: 0, slice_count: 1, sw_mode: 27,
            compressed: true, stencil: false, stencil_base: 0, stencil_tiled: false, stencil_sw_mode: 0, samples: 1, mip: 0, levels: 1, form: ColorForm::Plain,
            conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact };
        let layout = NativeLayout::for_game(&target_desc(&t, false).unwrap()).unwrap();
        let mut im = NativeImages::new();
        let mut e = super::super::refill::entry(t.base, layout, t.format, Made::Color, 1, 1);
        e.pending = vec![name::TARGET_DCC.to_string()];
        im.surf_insert(t.base, e);
        let m = MetaBind { base: 0x1103_2000_00, size: Ok(0x1000), pipe_aligned: true, kind: MetaKind::Dcc { comp_swap: 0, words: [0, 0], shared: false } };
        (im, t, m)
    }

    fn bind(im: &mut NativeImages, t: &TargetSpec, m: crate::gpu::native_frame::images::target_spec::MetaBind) {
        let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
        let (mut rec, mut sink) = (NoteRecorder::default(), Sink);
        im.meta_clear(&mut Io { arena: &arena, rec: &mut rec, holes: &mut sink }, t, m).expect("a bind that names its refusals");
    }

    fn lines(im: &NativeImages) -> String {
        im.frame_census.fill_lines.join("\n")
    }

    /// Item 2 and 4: a target no command wrote has no first texels to compose from: the refusal keeps its name with the reason, the fill stays pending, and one
    /// trace line is counted. Must change nothing: a fill that is no comp to single prints no such line.
    #[test]
    fn a_comp_to_single_fill_of_a_never_written_target_keeps_its_name_and_says_why() {
        let (mut im, t, m) = color_target();
        ImageStore::meta_filled(&mut im, range(m.base, m.base + 0x1000), 0x1010_1010);
        bind(&mut im, &t, m);
        let text = lines(&im);
        assert!(text.contains(metaclear::name::DCC_COMP_TO_SINGLE) && text.contains("first_texels_never_written") && text.contains("not cleared"), "{text}");
        assert!(matches!(im.refills.meta.find(m.base, m.base + 0x1000), metaclear::Found::Whole(_)), "the fill stays pending");
        assert_eq!(im.refills.meta_writes.comp_lines, 1);
        // A partial fill of 0x10 keeps its own name and prints no comp to single line.
        let (mut im, t, m) = color_target();
        ImageStore::meta_filled(&mut im, range(m.base, m.base + 0x800), 0x1010_1010);
        bind(&mut im, &t, m);
        assert!(lines(&im).contains(metaclear::name::FILL_PARTIAL), "{}", lines(&im));
        assert_eq!(im.refills.meta_writes.comp_lines, 0);
        // A code that is a colour is not touched by the new route.
        let (mut im, t, m) = color_target();
        ImageStore::meta_filled(&mut im, range(m.base, m.base + 0x1000), 0x3333_3333);
        bind(&mut im, &t, m);
        assert!(lines(&im).contains(metaclear::name::DCC_CODE_UNKNOWN) && im.refills.meta_writes.comp_lines == 0, "{}", lines(&im));
    }

    /// Item 4: a target whose first texels are the engine's own, on a device with no room: the kept name, the budget's reason, the fill pending.
    #[test]
    fn a_written_target_over_the_budget_is_refused_with_the_budget_name() {
        let (mut im, t, m) = color_target();
        im.active.surfaces.get_mut(&t.base).unwrap().native_made = true;
        let both = vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST;
        let uint = msaaimg::uint_format(4).expect("a 4 byte texel has an unsigned twin");
        vkformat::made_up_device(Some((true, [(t.format, both), (uint, both)].into_iter().collect())));
        im.refills.meta_writes.compose_report = Some(MemoryReport::default());
        ImageStore::meta_filled(&mut im, range(m.base, m.base + 0x1000), 0x1010_1010);
        bind(&mut im, &t, m);
        vkformat::made_up_device(None);
        let text = lines(&im);
        assert!(text.contains(metaclear::name::DCC_COMP_TO_SINGLE) && text.contains(dcccompose::SCRATCH_BUDGET), "{text}");
        assert!(matches!(im.refills.meta.find(m.base, m.base + 0x1000), metaclear::Found::Whole(_)));
        assert_eq!(im.refills.meta_writes.comp_lines, 1);
        // A refused writer of the first texels is the same refusal, named.
        let (mut im, t, m) = color_target();
        im.active.surfaces.get_mut(&t.base).unwrap().native_made = true;
        im.contents.ledger.refused.insert((t.base, 0, 0));
        ImageStore::meta_filled(&mut im, range(m.base, m.base + 0x1000), 0x1010_1010);
        bind(&mut im, &t, m);
        assert!(lines(&im).contains("first_texels_writer_refused"), "{}", lines(&im));
    }

    /// Item 2: the trace line names the fill, the target, the binding command and the cost; it is capped.
    #[test]
    fn the_comp_to_single_trace_line_names_the_cost_and_is_capped() {
        let (mut im, t, _) = color_target();
        let (s, c) = single_compose();
        let _ = s;
        im.refills.meta_writes.compose_report = Some(report(vec![heap(true, 8 * GIB, None)]));
        let measure = im.compose_measure(t.format, &c);
        let line = NativeImages::<NoDiag>::comp_to_single_line(&Err("scratch_over"), 3, 0x1010_1010, (0x1103_2000_00, 0x1000), &t, "gfx #5", Some(&measure));
        for part in ["comp_to_single refused reason=scratch_over", "fill=#3 word=0x10101010", "meta=0x1103200000+0x1000", "target=0x1103100000", "64x64", "by gfx #5", "copy_calls=",
            "regions=", "scratch_bytes=", "allowance=", "fits=true"] {
            assert!(line.contains(part), "{part}: {line}");
        }
        let line = NativeImages::<NoDiag>::comp_to_single_line(&Ok(7), 3, 0x1010_1010, (0x1103_2000_00, 0x1000), &t, "gfx #5", None);
        assert!(line.contains("composed tiles=7") && line.contains("cost=unmeasured"), "{line}");
        for _ in 0..dcckeys::COMP_LINE_CAP + 10 {
            im.comp_to_single_trace(line.clone());
        }
        assert_eq!(im.refills.meta_writes.comp_lines, dcckeys::COMP_LINE_CAP + 1, "the cap and the one line that says so");
    }

    /// Item 5: the texture twin. A texture whose pending fill is 0x10 takes the compose only where every guard of the held image holds; a replay run and a
    /// texture with no whole fill keep their holes, named.
    #[test]
    fn the_texture_twin_names_why_it_kept_the_hole() {
        let s = spec_at(0x10_bf90_0000, 64, 64);
        let (lo, size) = texture_dcc_meta(&s).unwrap();
        let arena = KeyArena::of(0xFF);
        // A replay run: no live engine, no compose.
        assert_eq!(replay().pending_single_why(&arena, &s, None).err(), Some("shape"));
        // Live, no fill: nothing to compose.
        assert_eq!(live().pending_single_why(&arena, &s, None).err(), Some("no_whole_fill"));
        // Live, a clear code: no compose (it is a clear).
        let mut im = live();
        im.refills.meta.add(lo, lo + size, 0x4040_4040);
        assert_eq!(im.pending_single_why(&arena, &s, None).err(), Some("fill_not_exact_single"));
        // Live, the whole 0x10 fill, but the bytes of the data are not the device's own.
        let mut im = live();
        im.refills.meta.add(lo, lo + size, 0x1010_1010);
        assert_eq!(im.pending_single_why(&arena, &s, None).err(), Some("data_bytes_not_the_devices_own"));
        assert!(im.pending_single(&arena, &s, None).is_none());
        // No cell named (the view owes nothing): nothing to compose, named. A volume and a multisampled T# have no metadata extent source: `shape`.
        assert_eq!(im.pending_single_why(&arena, &s, Some(&[])).err(), Some("no_cell"));
        let volume = TextureSpec { dim: Dim::D3, ..spec_at(0x10_bf90_0000, 64, 64) };
        assert_eq!(im.pending_single_why(&arena, &volume, None).err(), Some("shape"));
        let msaa = TextureSpec { dim: Dim::D2Msaa, samples: 4, ..spec_at(0x10_bf90_0000, 64, 64) };
        assert_eq!(im.pending_single_why(&arena, &msaa, None).err(), Some("shape"));
    }

    /// The memory the one-byte fill of the data covers: every byte of the texture's layers from its base.
    fn data_end(s: &TextureSpec) -> u64 {
        s.t.base + s.layout.as_ref().unwrap().slice_size * u64::from(s.layers)
    }

    /// Items 4 and 5, the CPU-known colour: the data bytes of the texture are one held byte fill the game's dispatch made, so every block's first texel is that byte and the
    /// texture is its clear value. Zero in any colour format, all ones in an integer or normalised one; any other byte (or one that is no exact clear) is no clear and the
    /// refusal keeps its name. Must change nothing: with no byte fill the candidate answers as before (no clear, the name kept).
    #[test]
    fn the_texture_twin_clears_to_a_held_byte_fill() {
        let s = spec_at(0x10_bf90_0000, 64, 64);
        let (lo, size) = texture_dcc_meta(&s).unwrap();
        let end = data_end(&s);
        let mut im = live();
        im.refills.meta.add(lo, lo + size, 0x1010_1010);
        assert_eq!(im.texture_single_fill_value(&s).err(), Some("data_not_a_byte_fill"));
        assert!(im.texture_dcc_clear(&s).is_none(), "no byte fill: the comp to single fill still has no colour here");
        assert!(matches!(im.refills.meta.find(lo, lo + size), metaclear::Found::Whole(_)), "and stays pending");
        // Zero.
        im.fills_add(s.t.base, end, 0);
        let (byte, value) = im.texture_single_fill_value(&s).unwrap();
        assert_eq!((byte, floats(value)), (0, [0.0; 4]));
        assert_eq!(floats(im.texture_dcc_clear(&s).expect("a clear")), [0.0; 4]);
        assert!(matches!(im.refills.meta.find(lo, lo + size), metaclear::Found::None), "the bind took the fill");
        // All ones (RGBA8 unorm).
        let mut im = live();
        im.refills.meta.add(lo, lo + size, 0x1010_1010);
        im.fills_add(s.t.base, end, 0xFF);
        assert_eq!(floats(im.texture_dcc_clear(&s).unwrap()), [1.0; 4]);
        // A byte no clear of the format makes exactly, and a fill that covers only part of the data: no clear, the name kept.
        let mut im = live();
        im.refills.meta.add(lo, lo + size, 0x1010_1010);
        im.fills_add(s.t.base, end, 0xAA);
        assert_eq!(im.texture_single_fill_value(&s).err(), Some(name::FILL_VALUE_UNPROVEN));
        assert!(im.texture_dcc_clear(&s).is_none());
        let mut im = live();
        im.refills.meta.add(lo, lo + size, 0x1010_1010);
        im.fills_add(s.t.base, end - 0x1000, 0);
        assert_eq!(im.texture_single_fill_value(&s).err(), Some("data_not_a_byte_fill"));
        // A replay run keeps its holes.
        let mut im = replay();
        im.refills.meta.add(lo, lo + size, 0x1010_1010);
        im.fills_add(s.t.base, end, 0);
        assert_eq!(im.texture_single_fill_value(&s).err(), Some("shape"));
    }

    /// Item 4, the CPU-known colour for a colour target: a whole 0x10 fill over data bytes that are a held zero fill is one `vkCmdClearColorImage` of the image (the
    /// recorder is asked for the image's transfer write; this fake has no command buffer, so the clear ends there, named), no compose and no trace line of one.
    #[test]
    fn a_comp_to_single_fill_over_a_held_byte_fill_is_one_clear() {
        let (mut im, t, m) = color_target();
        let (base, len) = im.active.surfaces.get(&t.base).unwrap().range.expect("a held range");
        im.fills_add(base, base + len, 0);
        ImageStore::meta_filled(&mut im, range(m.base, m.base + 0x1000), 0x1010_1010);
        let (e_byte, value) = im.single_fill_value(im.active.surfaces.get(&t.base).unwrap()).expect("a clear of the held fill");
        assert_eq!((e_byte, floats(value)), (0, [0.0; 4]));
        let arena = OneRun { base: m.base, bytes: vec![0; 0x1000], save_holes: Vec::new() };
        let (mut rec, mut sink) = (NoteRecorder::default(), Sink);
        let got = im.meta_clear(&mut Io { arena: &arena, rec: &mut rec, holes: &mut sink }, &t, m);
        assert_eq!(got, Err(crate::gpu::native_frame::images::target_spec::COLOR_CLEAR_CHANGED), "the clear was asked of the recorder");
        assert!(rec.0.iter().any(|n| n == "image TransferDst"), "{:?}", rec.0);
        assert_eq!(im.refills.meta_writes.comp_lines, 0, "no compose was planned");
        assert!(!lines(&im).contains("first_texels"), "{}", lines(&im));
        // The clear line.
        let line = NativeImages::<NoDiag>::comp_to_single_clear_line(4, 0x1010_1010, (m.base, 0x1000), &t, "gfx #5", 0, [0; 4]);
        for part in ["comp_to_single cleared", "fill=#4", "target=0x1103100000", "data_fill_byte=0x00", "cost=one_clear"] {
            assert!(line.contains(part), "{part}: {line}");
        }
    }

    /// Item 4, must change nothing: a byte that is no exact clear (0x5A), or no fill of the data, is the compose's case as before.
    #[test]
    fn a_comp_to_single_fill_over_other_data_is_the_compose_case() {
        let (mut im, t, m) = color_target();
        let (base, len) = im.active.surfaces.get(&t.base).unwrap().range.unwrap();
        im.fills_add(base, base + len, 0x5A);
        assert!(im.single_fill_value(im.active.surfaces.get(&t.base).unwrap()).is_none());
        ImageStore::meta_filled(&mut im, range(m.base, m.base + 0x1000), 0x1010_1010);
        bind(&mut im, &t, m);
        assert!(lines(&im).contains("first_texels_never_written"), "{}", lines(&im));
        // A byte fill over part of the memory only.
        let (mut im, t, _) = color_target();
        im.fills_add(base, base + len / 2, 0);
        assert!(im.single_fill_value(im.active.surfaces.get(&t.base).unwrap()).is_none());
    }

    // -----------------------------------------------------------------------------------------------------------------------------------------
    // live18 unit D2 (n20d2): the comp to single compose and clear for every target and texture form (levels, layers, the mip tail, swizzle modes, samples).
    // -----------------------------------------------------------------------------------------------------------------------------------------

    use std::collections::BTreeSet;

    /// An arena whose every byte of the data is the device's own complete write (no pending write, no save hole): what `pending_single_why` asks of the data bytes.
    struct DeviceArena;

    impl Arena for DeviceArena {
        fn locate(&self, _r: GuestRange) -> Result<BufRef, &'static str> {
            Err(hole::ARENA_GAP)
        }
        fn save_hole(&self, _r: GuestRange) -> Option<&str> {
            None
        }
        fn read(&self, _r: GuestRange, _out: &mut [u8]) -> Result<(), &'static str> {
            Err(hole::ARENA_GAP)
        }
        fn device_wrote(&self, _r: GuestRange) -> bool {
            true
        }
        fn gpu_pending_write_pieces(&self, _r: GuestRange) -> Option<Vec<(u64, u64)>> {
            Some(Vec::new())
        }
    }

    /// A made-up DCC T# of 256x256 RGBA8 (`view_tsharp`) of `levels` mip levels and `layers` array layers, swizzle mode 27, pipe aligned, its metadata `0x100_0000`
    /// after the data (base 0x1000_0000).
    fn chain_spec(levels: u32, layers: u32) -> TextureSpec {
        let mut w = view_tsharp(levels, 0, levels - 1, layers);
        w[3] = (w[3] & !(0x1f << 20)) | (27 << 20);
        let meta = (0x1000_0000u64 + 0x100_0000) >> 8;
        w[6] = DCC_ENABLE | DCC_PIPE_ALIGNED | DCC_ALPHA_ON_MSB | (((meta & 0xFF) as u32) << 24);
        w[7] = (meta >> 8) as u32;
        texture_spec(&w).expect("a DCC chain T#")
    }

    /// The area of the tiles of `c` in the cell `(level, layer)`.
    fn cell_area(c: &Compose, level: u32, layer: u32) -> u64 {
        c.singles.iter().filter(|r| (r.level, r.layer) == (level, layer)).map(|r| u64::from(r.w) * u64::from(r.h)).sum()
    }

    /// D2 items 2 and 3: a texture of any number of levels and layers composes: every texel of every level (the mip tail's too) and layer is in exactly one block tile,
    /// and a refresh that uploads some cells composes those cells only (the first texels it reads are the ones it uploaded).
    #[test]
    fn a_chain_of_layers_composes_every_level_and_layer_it_uploads_and_no_other() {
        let s = chain_spec(6, 3);
        let (lo, size) = texture_dcc_meta(&s).expect("extent");
        let layout = s.layout.as_ref().unwrap();
        let first_tail = layout.mips.iter().position(|m| m.tail.is_some()).expect("a tail") as u32;
        let (base, end) = (s.t.base, s.t.base + layout.slice_size * 3);
        let mut im = live();
        im.refills.meta.add(lo, lo + size, 0x1010_1010);
        im.meta_writes_note(base, end);
        let all = im.pending_single_why(&DeviceArena, &s, None).expect("every cell composes");
        for level in 0..6u32 {
            for layer in 0..3u32 {
                let want = u64::from((256u32 >> level).max(1)).pow(2);
                assert_eq!(cell_area(&all, level, layer), want, "level {level} layer {layer}: every texel is in one tile");
            }
        }
        assert!(all.singles.iter().any(|r| r.level >= first_tail), "the mip tail's levels are composed");
        assert_eq!((all.samples, all.singles.len(), all.origins.len()), (1, all.singles.len(), all.singles.len()));
        // Only the cells a refresh uploads.
        let cells = [(1u32, 2u32), (first_tail, 0)];
        let cut = im.pending_single_why(&DeviceArena, &s, Some(&cells)).expect("the owed cells compose");
        assert!(cut.singles.iter().all(|r| cells.contains(&(r.level, r.layer))));
        assert_eq!(cut.singles.len(), cut.origins.len());
        for (level, layer) in cells {
            assert_eq!(cell_area(&cut, level, layer), cell_area(&all, level, layer));
        }
        // A cell the texture does not have leaves no tile: named. Must change nothing: a refusal of the data bytes stays the data's.
        assert_eq!(im.pending_single_why(&DeviceArena, &s, Some(&[(9, 9)])).err(), Some("no_cell"));
        let mut im = live();
        im.refills.meta.add(lo, lo + size, 0x1010_1010);
        assert_eq!(im.pending_single_why(&DeviceArena, &s, None).err(), Some("data_bytes_not_the_devices_own"));
    }

    /// D2 item 2: the held-image refresh names the view it uploads; a texture of several levels and layers composes the owed cells inside the view, and a refused
    /// writer of one of them, a view that owes nothing, or an image of other layers keeps the refusal.
    #[test]
    fn the_held_refresh_composes_the_owed_cells_of_its_view() {
        let s = chain_spec(6, 3);
        let (lo, size) = texture_dcc_meta(&s).expect("extent");
        let layout = s.layout.as_ref().unwrap().clone();
        let (base, end) = (s.t.base, s.t.base + layout.slice_size * 3);
        let mut im = live();
        im.surf_insert(base, super::super::refill::entry(base, layout.clone(), s.format, Made::Texture, 6, 3));
        im.note_compression(base, true);
        im.meta_note_dcc(base, lo, size);
        im.refills.meta.add(lo, lo + size, 0x1010_1010);
        im.meta_writes_note(base, end);
        let owed: BTreeSet<(u32, u32)> = [(0, 0), (1, 2), (4, 1)].into_iter().collect();
        im.refill_mark_cells(base, &owed);
        let of = |c: &Compose| c.singles.iter().map(|r| (r.level, r.layer)).collect::<BTreeSet<_>>();
        // The view reads every level of every layer: every owed cell, no other.
        let c = im.held_single(&DeviceArena, &s, (0, 5), (0, 3)).expect("a held chain of three layers composes");
        assert_eq!(of(&*c), owed);
        // A narrower view: the owed cells inside it only (level 1 of layer 2).
        let c = im.held_single(&DeviceArena, &s, (1, 1), (2, 1)).expect("the one owed cell of the view");
        assert_eq!(of(&*c), [(1, 2)].into_iter().collect::<BTreeSet<_>>());
        // A view that owes nothing: no compose (the refresh has nothing to upload).
        assert!(im.held_single(&DeviceArena, &s, (2, 3), (0, 3)).is_none());
        // A refused writer of an owed cell inside the view keeps the refusal; outside the view it does not.
        im.contents.ledger.refused.insert((base, 4, 1));
        assert!(im.held_single(&DeviceArena, &s, (0, 5), (0, 3)).is_none());
        assert!(im.held_single(&DeviceArena, &s, (1, 1), (2, 1)).is_some());
    }

    /// D2 item 1: the texture bind asks the game's clear also when a whole comp to single fill covers the metadata and the data bytes are one held byte fill a clear of the
    /// format makes exactly; it asks as before when no fill covers the data; never for an unbound stand-in, a replay, a byte no clear makes, or without the metadata fill.
    #[test]
    fn the_texture_bind_asks_the_clear_for_a_comp_to_single_fill_over_a_byte_fill() {
        let s = spec_at(0x10_bf90_0000, 64, 64);
        let (lo, size) = texture_dcc_meta(&s).unwrap();
        let end = data_end(&s);
        let mut im = live();
        // Must change nothing: no fill over the data asks as before; a data fill with no fill of the metadata asks nothing.
        assert!(im.texture_bind_may_clear(&s, true, false));
        assert!(!im.texture_bind_may_clear(&s, false, false));
        im.fills_add(s.t.base, end, 0);
        assert!(!im.texture_bind_may_clear(&s, false, false), "a data fill with no metadata fill has nothing to take");
        // The case: a whole 0x10 fill over the byte fill.
        im.refills.meta.add(lo, lo + size, 0x1010_1010);
        assert!(im.texture_bind_may_clear(&s, false, false));
        assert!(!im.texture_bind_may_clear(&s, false, true), "an unbound stand-in is made by its own zero clear");
        assert!(!im.texture_bind_may_clear(&s, true, true));
        // A byte no clear of the format makes exactly: the compose's case, no clear asked.
        let mut other = live();
        other.refills.meta.add(lo, lo + size, 0x1010_1010);
        other.fills_add(s.t.base, end, 0xAA);
        assert!(!other.texture_bind_may_clear(&s, false, false));
        // A replay has no live fills.
        let mut replayed = replay();
        replayed.refills.meta.add(lo, lo + size, 0x1010_1010);
        replayed.fills_add(s.t.base, end, 0);
        assert!(!replayed.texture_bind_may_clear(&s, false, false));
    }

    /// D2 items 1 and 2: the clear of a held byte fill covers an array and a chain too (every level and layer of the data is the fill's byte, so the whole image is the
    /// value); a fill of part of the layers is no clear. A volume and a multisampled T# have no extent source and keep `shape`.
    #[test]
    fn the_texture_twin_clears_a_chain_of_layers_to_a_held_byte_fill() {
        let s = chain_spec(6, 3);
        let (lo, size) = texture_dcc_meta(&s).unwrap();
        let (base, end) = (s.t.base, s.t.base + s.layout.as_ref().unwrap().slice_size * 3);
        let mut im = live();
        im.refills.meta.add(lo, lo + size, 0x1010_1010);
        im.fills_add(base, end, 0xFF);
        let (byte, value) = im.texture_single_fill_value(&s).expect("an array of a chain is one fill");
        assert_eq!((byte, floats(value)), (0xFF, [1.0; 4]));
        assert!(im.texture_bind_may_clear(&s, false, false));
        assert_eq!(floats(im.texture_dcc_clear(&s).expect("a clear of every level and layer")), [1.0; 4]);
        assert!(matches!(im.refills.meta.find(lo, lo + size), metaclear::Found::None), "the bind took the fill");
        // A fill of the first two layers only is no clear of the texture.
        let mut part = live();
        part.refills.meta.add(lo, lo + size, 0x1010_1010);
        part.fills_add(base, base + s.layout.as_ref().unwrap().slice_size * 2, 0xFF);
        assert_eq!(part.texture_single_fill_value(&s).err(), Some("data_not_a_byte_fill"));
        // A volume and a multisampled T#.
        let volume = TextureSpec { dim: Dim::D3, ..chain_spec(6, 3) };
        assert_eq!(im.texture_single_fill_value(&volume).err(), Some("shape"));
        let msaa = TextureSpec { dim: Dim::D2MsaaArray, samples: 4, ..chain_spec(6, 3) };
        assert_eq!(im.texture_single_fill_value(&msaa).err(), Some("shape"));
    }

    /// D2 item 3, a multisampled colour target: the compose has the image's sample count, its scratch scales by it (the copy calls and regions do not: one copy moves
    /// every sample of a region), and the device must offer the count for the scratch's unsigned format with the transfer usages (the report's `msaa_transfer`); without
    /// it the refusal is the engine's multisample name with the cost measured, and one sample never asks.
    #[test]
    fn a_multisampled_compose_needs_the_devices_sample_count_for_its_scratch() {
        let s = spec_at(0x10_bf90_0000, 64, 64);
        let (_, size) = texture_dcc_meta(&s).unwrap();
        let shape = dcckeys::dcc_shape(&s).unwrap();
        let of = |samples: u32| dcckeys::uniform_single_compose(&dcckeymap::Shape { samples, ..shape.clone() }, size).expect("a compose");
        let (one, two, four, eight) = (of(1), of(2), of(4), of(8));
        assert_eq!((one.samples, two.samples, four.samples, eight.samples), (1, 2, 4, 8));
        let (c1, c4) = (dcccompose::cost(&one, 4, None), dcccompose::cost(&four, 4, None));
        assert_eq!((c4.calls, c4.regions), (c1.calls, c1.regions));
        assert_eq!(c4.scratch_bytes, 4 * c1.scratch_bytes);
        let both = vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST;
        let uint = msaaimg::uint_format(4).expect("a 4 byte texel has an unsigned twin");
        vkformat::made_up_device(Some((true, [(s.format, both), (uint, both)].into_iter().collect())));
        let device = |counts: vk::SampleCountFlags| MemoryReport { heaps: vec![heap(true, 64 * GIB, Some((0, 64 * GIB)))], max_image_dimension_2d: 16384, msaa_transfer: counts };
        let mut im = NativeImages::new();
        im.refills.meta_writes.compose_report = Some(device(vk::SampleCountFlags::TYPE_4 | vk::SampleCountFlags::TYPE_8));
        assert!(im.compose_measure(s.format, &four).msaa_offered && im.compose_measure(s.format, &eight).msaa_offered);
        assert!(!im.compose_measure(s.format, &two).msaa_offered, "the device does not list two samples");
        assert!(im.compose_measure(s.format, &one).msaa_offered, "one sample never asks");
        // A count the device does not offer: the engine's multisample refusal, the cost measured, nothing made.
        im.refills.meta_writes.compose_report = Some(device(vk::SampleCountFlags::TYPE_4));
        let refused = im.compose_prepare_for(s.format, &eight).err().expect("eight samples are not offered");
        assert_eq!(refused.0, name::IMAGE_MSAA_SAMPLES);
        assert!(refused.1.need() > 0);
        // A device that lists none.
        im.refills.meta_writes.compose_report = Some(device(vk::SampleCountFlags::empty()));
        assert_eq!(im.compose_prepare_for(s.format, &four).err().map(|e| e.0), Some(name::IMAGE_MSAA_SAMPLES));
        // An offered count over the budget is the budget's refusal (the count is not what stopped it).
        im.refills.meta_writes.compose_report = Some(MemoryReport { msaa_transfer: vk::SampleCountFlags::TYPE_4, ..MemoryReport::default() });
        assert_eq!(im.compose_prepare_for(s.format, &four).err().map(|e| e.0), Some(dcccompose::SCRATCH_BUDGET));
        vkformat::made_up_device(None);
    }

    /// D2 item 3, a multisampled colour target at its bind: the compose is planned for its sample count (no `texture_dcc_keys_mode_unaddressed`), and a device that does
    /// not list the count names `image_msaa_samples_unsupported` in the trace; one that does is stopped by its budget only. The fill stays pending in both.
    #[test]
    fn a_multisampled_target_is_planned_and_stopped_by_the_devices_own_report() {
        let both = vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST;
        let uint = msaaimg::uint_format(4).expect("a 4 byte texel has an unsigned twin");
        for (counts, want) in [(vk::SampleCountFlags::empty(), name::IMAGE_MSAA_SAMPLES), (vk::SampleCountFlags::TYPE_4, dcccompose::SCRATCH_BUDGET)] {
            let (mut im, mut t, m) = color_target();
            t.samples = 4;
            {
                let e = im.active.surfaces.get_mut(&t.base).unwrap();
                e.native_made = true;
                e.samples = 4;
            }
            vkformat::made_up_device(Some((true, [(t.format, both), (uint, both)].into_iter().collect())));
            im.refills.meta_writes.compose_report = Some(MemoryReport { msaa_transfer: counts, ..MemoryReport::default() });
            ImageStore::meta_filled(&mut im, range(m.base, m.base + 0x1000), 0x1010_1010);
            bind(&mut im, &t, m);
            vkformat::made_up_device(None);
            let text = lines(&im);
            assert!(text.contains(metaclear::name::DCC_COMP_TO_SINGLE) && text.contains(want), "{text}");
            assert!(!text.contains(dcckeymap::MODE_UNADDRESSED), "{text}");
            assert!(matches!(im.refills.meta.find(m.base, m.base + 0x1000), metaclear::Found::Whole(_)));
            assert_eq!(im.refills.meta_writes.comp_lines, 1);
        }
    }

    /// Item 1, must change nothing (the real memory manager answers for an unmapped reach): a reach whose aliases the manager cannot prove ends every held fill, as an
    /// unbounded write does (the `unknown` count it does not raise is `dq_tests`' in `dcckeys.rs`).
    #[test]
    fn a_bounded_reach_over_unmapped_memory_ends_every_fill() {
        let s = spec_at(0x10_bf90_0000, 64, 64);
        let (lo, size) = texture_dcc_meta(&s).unwrap();
        let mut reach = RangeSet::default();
        reach.add(lo + size + 0x10_0000, lo + size + 0x11_0000);
        let mut im = live();
        im.refills.meta.add(lo, lo + size, 0x4040_4040);
        ImageStore::memory_write_unknown_reach(&mut im, &reach);
        assert!(im.refills.meta.is_empty());
        assert_eq!(im.refills.meta_writes.bounded.whole, 1, "the manager could not prove the aliases of an unmapped reach");
    }
}
