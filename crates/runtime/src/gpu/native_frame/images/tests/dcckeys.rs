//! fixlive5 (`images/dcckeys.rs`, `planes.rs::dcc_code_value`, `RefillState::meta` kept across live frames): the DCC keys of a texture the game's own
//! memory holds. Addresses and sizes are the ones the live title window log names (`texture_dcc` rows 1754 to 1865); the T# words are made up (the log
//! prints none): RGBA8 (format 56), swizzle mode 27, one level, the metadata a made-up place after the data. Plan and records only (no device).

use super::*;
use crate::gpu::native_frame::images::refill::dcckeys::{why, KeysMade};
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
