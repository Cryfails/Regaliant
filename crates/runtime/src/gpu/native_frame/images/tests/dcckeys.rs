//! fixlive5 (`images/dcckeys.rs`, `planes.rs::dcc_code_value`, `RefillState::meta` kept across live frames): the DCC keys of a texture the game's own
//! memory holds. Addresses and sizes are the ones the live title window log names (`texture_dcc` rows 1754 to 1865); the T# words are made up (the log
//! prints none): RGBA8 (format 56), swizzle mode 27, one level, the metadata a made-up place after the data. Plan and records only (no device).

use super::*;
use crate::gpu::native_frame::images::refill::dcckeys::{why, KeysMade, MetaWrites, Proof, WriterProof};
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
    assert!(tsharp.contains("self.texture_dcc_keys_made(&s, &keys);") && tsharp.contains("self.texture_dcc_from_keys(io.arena, &s)"));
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

/// The live key is a block encoding, never an RGBA16F clear value. A GPU write to
/// the metadata alone cannot supply the block origins. No reads of host keys allowed.
#[test]
fn pending_single_uses_the_data_blocks_on_creation_and_refresh() {
    struct Device(GuestRange);
    impl Arena for Device {
        fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err(hole::ARENA_GAP) }
        fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
        fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { panic!("read GPU keys") }
        fn gpu_written(&self, r: GuestRange) -> bool { r.base == self.0.base && self.0.len > 0 }
        fn gpu_pending_write_pieces(&self, r: GuestRange) -> Option<Vec<(u64, u64)>> {
            Some(vec![(r.base, r.base + self.0.len.min(r.len))])
        }
    }
    let base = 0x10_bf90_0000;
    let mut words = words_at(base, 64, 64, true, true);
    words[1] = (words[1] & !(0x1ff << 20)) | (71 << 20);
    let spec = texture_spec(&words).unwrap();
    assert_eq!(spec.format, vk::Format::R16G16B16A16_SFLOAT);
    let (lo, size) = texture_dcc_meta(&spec).unwrap();
    let layout = spec.layout.as_ref().unwrap();
    let data = GuestRange { base, len: layout.slice_size };
    assert_eq!((size, data.len), (0x1000, 0x10000));
    let gpu = Device(data);
    let mut im = live();
    im.meta_writes_note(lo, lo + size);
    im.meta_writes_note(base, base + data.len);
    im.refills.meta.add(lo, lo + size, 0x1010_1010);
    assert!(im.texture_dcc_clear(&spec).is_none() && !im.texture_dcc_plain(&spec));
    for len in [0, data.len - 1] {
        assert!(matches!(im.texture_dcc_from_keys(&Device(GuestRange { base, len }), &spec), KeysMade::Hole));
    }
    let KeysMade::Compose(c) = im.texture_dcc_from_keys(&gpu, &spec) else { panic!("missing block compose") };
    assert_eq!((c.tile, c.singles.len()), ((8, 4), 128));
    assert_eq!((c.origins[0], c.origins[1], c.origins[127]), ((0, 0), (8, 0), (56, 60)));
    assert!(c.clears.is_empty());
    im.surf_insert(base, super::refill::entry(base, layout.clone(), spec.format, Made::Texture, 1, 1));
    im.note_compression(base, true);
    im.meta_note_dcc(base, lo, size);
    ImageStore::memory_written(&mut im, data);
    let next = im.held_single(&gpu, &spec).expect("same block origins on refresh");
    assert_eq!(next.origins, c.origins);
    assert!(!im.meta_plain(base) && !im.meta_cleared(base));
    im.refills.refill.stale.get_mut(&base).unwrap().alias.push((base, base + 4, base - 4));
    assert!(im.held_single(&gpu, &spec).is_none());
    im.refills.refill.stale.get_mut(&base).unwrap().alias.clear();
    im.contents.ledger.refused.insert((base, 0, 0));
    assert!(im.held_single(&gpu, &spec).is_none());
    im.contents.ledger.refused.clear();
    im.refills.meta.add(lo, lo + size, 0x3737_3737);
    assert!(im.held_single(&gpu, &spec).is_none());
    im.refills.meta.add(lo, lo + size, 0x1010_1010);
    ImageStore::memory_written(&mut im, range(lo, lo + 4));
    assert!(im.held_single(&gpu, &spec).is_none());
}
