//! n20dc: a bind that reads no texel (a store, a size query, a LOD query, a packed store) makes a DCC texture store-only, so the game's own generator
//! runs and writes it (`ImageUses::reads_texels`, `DccStart::StoreOnly`, `view_levels_check`, `volume_overwrite_armed`). One rule, every value of the form
//! field, every opcode of the MIMG table. Pure tests, plus one device test (skipped on a machine with no Vulkan device).

use super::*;
use crate::gpu::native_frame::images::tsharp::StandIn;
use crate::gpu::native_frame::images::refill::dcckeys::{why, DccStart, StartBind};
use crate::gpu::native_frame::images::tsharp::envelope::{self, *};
use std::cell::Cell;

/// Every bit of `ImageUses::forms`, one at a time.
fn bits() -> Vec<u16> {
    (0..16).map(|i| 1u16 << i).collect()
}

/// The forms of an `other` use that read no texel: a size query, a LOD query and a packed store (RDNA2 ISA 8.2, MIMG: GET_RESINFO "Return resource
/// information" with the mip id as its only address; GET_LOD "Return calculated LOD"; STORE_PCK "Store element ... packed", which returns nothing).
const FREE: [u16; 3] = [F_RESINFO, F_GET_LOD, F_STORE_PCK];
/// The forms of an `other` use that read texels: the compare forms, and an instruction with no form bit of its own (atomic, packed load, unnamed opcode).
const TEXEL: [u16; 3] = [F_SAMPLE_C_LZ, F_GATHER4_C_LZ_O, F_OTHER];

fn other(forms: u16) -> ImageUses {
    ImageUses { other: true, forms, ..Default::default() }
}

/// The form bits are 16 distinct single bits, none reused, the three new ones among them.
#[test]
fn n20dc_the_form_bits_are_distinct() {
    let all = [F_SAMPLE, F_SAMPLE_L, F_SAMPLE_LZ_O, F_SAMPLE_D, F_GATHER4_LZ, F_LOAD, F_LOAD_MIP, F_SAMPLE_LZ, F_STORE, F_RESINFO, F_SAMPLE_C_LZ, F_GATHER4_C_LZ_O, F_OTHER, F_GET_LOD, F_STORE_PCK, F_UNLISTED];
    let mut seen = 0u16;
    for f in all {
        assert_eq!(f.count_ones(), 1, "{f:#x}");
        assert_eq!(seen & f, 0, "{f:#x} is used twice");
        seen |= f;
    }
    assert_eq!(seen, 0xFFFF, "every bit of the field has one form");
    assert_eq!((F_GET_LOD, F_STORE_PCK), (0x2000, 0x4000));
}

/// `reads_texels` over every value of the form field: no use at all is a read; a sample, gather or fetch reads whatever the forms say; an `other` use reads
/// unless every form it carries is a size query, a LOD query or a packed store; a store alone reads nothing; an `other` built with no form bit stays a read.
#[test]
fn n20dc_reads_texels_for_every_form_bit_alone_and_paired() {
    assert!(ImageUses::default().reads_texels(), "no declared use is a read, as it was");
    assert!(!ImageUses::default().names_texel_read(), "but it names no texel read");
    assert!(other(0).reads_texels() && other(0).names_texel_read(), "an other with no form bit fails safe: a read");
    // One bit alone.
    for b in bits() {
        let reads = !FREE.contains(&b);
        assert_eq!(other(b).reads_texels(), reads, "other, form {b:#x}");
        assert_eq!(other(b).names_texel_read(), reads, "other, form {b:#x}");
    }
    // Every pair of bits (a bit with itself included).
    for a in bits() {
        for b in bits() {
            let (free, texel) = (FREE.contains(&a) || FREE.contains(&b), TEXEL.contains(&a) || TEXEL.contains(&b));
            assert_eq!(other(a | b).reads_texels(), texel || !free, "other, forms {a:#x} | {b:#x}");
        }
    }
    // A sample, a gather and a fetch read with every value of the forms, a size or LOD query or packed store beside them included.
    for forms in (0..=u16::MAX).step_by(7).chain([F_RESINFO, F_GET_LOD, F_STORE_PCK, F_RESINFO | F_GET_LOD | F_STORE_PCK, u16::MAX]) {
        for u in [ImageUses { sample: true, ..other(forms) }, ImageUses { gather: true, ..other(forms) }, ImageUses { fetch: true, ..other(forms) }] {
            assert!(u.reads_texels() && u.names_texel_read(), "{u:?}");
        }
        // A store with no other use reads nothing (every value of the forms: the store forms are bits too).
        let s = ImageUses { store: true, forms, ..Default::default() };
        assert!(!s.reads_texels() && !s.names_texel_read(), "{s:?}");
        // The flags that are not uses (the view form, the compare flag, the PRT facts) are no read.
        assert!(!ImageUses { store: true, compared: false, prt_tfe: true, forms, ..Default::default() }.reads_texels());
    }
    // The named cases.
    let store = ImageUses { store: true, forms: F_STORE, ..Default::default() };
    assert!(!store.reads_texels(), "a store");
    for free in FREE {
        let both = ImageUses { other: true, forms: F_STORE | free, ..store };
        assert!(!both.reads_texels(), "a store and {free:#x}");
        assert!(!ImageUses { other: true, forms: free, ..Default::default() }.reads_texels(), "{free:#x} alone");
        for texel in TEXEL {
            assert!(ImageUses { other: true, forms: F_STORE | free | texel, ..store }.reads_texels(), "a store, {free:#x} and {texel:#x}");
        }
        assert!(ImageUses { fetch: true, ..both }.reads_texels(), "a store, a load and {free:#x}");
    }
}

/// Every opcode of the MIMG table, by name: only the stores and the two queries read no texel; every other one (sample, gather, compare, load, atomic,
/// packed load) reads. Merging any two keeps "reads if either reads".
#[test]
fn n20dc_every_image_opcode_is_classified() {
    let free_names = ["image_store", "image_store_mip", "image_store_pck", "image_store_mip_pck", "image_get_resinfo", "image_get_lod"];
    let mut names: Vec<&str> = rdna::tables::MIMG.iter().map(|&(_, n)| n).collect();
    assert!(free_names.iter().all(|f| names.contains(f)), "the table names them");
    names.push("image_not_in_the_table");
    let mut reading = 0;
    for &n in &names {
        let u = envelope::kind_of(Some(n));
        let free = free_names.contains(&n);
        let storing = n.starts_with("image_store");
        assert_eq!(u.reads_texels(), !free, "{n}");
        // A store has no read, a store of any kind is `store` or the `other` packed form; nothing but the six is free.
        if storing {
            assert!(u.store || u.forms == F_STORE_PCK, "{n}");
        }
        reading += usize::from(!free);
    }
    assert!(reading > 80, "the table has many reading opcodes: {reading}");
    assert!(envelope::kind_of(None).reads_texels(), "an unnamed opcode reads");
    // The forms of the two new bits.
    for n in ["image_store_pck", "image_store_mip_pck"] {
        assert_eq!(envelope::kind_of(Some(n)), other(F_STORE_PCK), "{n}");
    }
    assert_eq!(envelope::kind_of(Some("image_get_lod")), other(F_GET_LOD));
    assert_eq!(envelope::kind_of(Some("image_get_resinfo")), other(F_RESINFO));
    assert!(!envelope::kind_of(Some("image_get_lod")).compared, "a LOD query is no compare");
    // Pairs: a merge reads when either does.
    for &a in &names {
        for &b in &names {
            let m = envelope::kind_of(Some(a)).merge(envelope::kind_of(Some(b)));
            assert_eq!(m.reads_texels(), !(free_names.contains(&a) && free_names.contains(&b)), "{a} + {b}");
        }
    }
    // The generator of a table: a size query and a store of the same resource reads nothing; with a load, an atomic or a compare it reads.
    let generator = envelope::kind_of(Some("image_get_resinfo")).merge(envelope::kind_of(Some("image_store")));
    assert_eq!((generator.store, generator.other, generator.forms), (true, true, F_STORE | F_RESINFO));
    assert!(!generator.reads_texels());
    for n in ["image_load", "image_load_mip", "image_atomic_add", "image_sample_c_lz", "image_gather4_c_lz_o", "image_load_pck", "image_sample"] {
        assert!(generator.merge(envelope::kind_of(Some(n))).reads_texels(), "{n}");
    }
}

/// The scratch stand-in of an unbound resource (`StandIn::scratch_read`): unchanged for every use but a packed store. A size or LOD query of it is still a
/// use (it answers the stand-in's shape), a store reads nothing.
#[test]
fn n20dc_the_scratch_stand_in_rule_changes_only_for_a_packed_store() {
    for kind in [StandIn::Colour, StandIn::Depth, StandIn::Uint, StandIn::Sint] {
        let integer = matches!(kind, StandIn::Uint | StandIn::Sint);
        let read = |u: ImageUses| kind.scratch_read(u);
        assert_eq!(read(ImageUses { sample: true, ..Default::default() }), true);
        assert_eq!(read(ImageUses { fetch: true, ..Default::default() }), true);
        assert!(!read(ImageUses { store: true, forms: F_STORE, ..Default::default() }));
        // An atomic that returns no value (`other`) is the integer stand-in's own case.
        assert_eq!(read(other(F_OTHER)), !integer, "{kind:?}");
        assert_eq!(read(other(F_RESINFO)), !integer, "{kind:?}");
        assert_eq!(read(other(F_GET_LOD)), !integer, "{kind:?}");
        assert!(!read(other(F_STORE_PCK)), "{kind:?}: a packed store reads nothing");
        assert_eq!(read(ImageUses::default()), !integer, "{kind:?}");
    }
}

/// `view_levels_check`: a bind that reads no texel checks no level, storage view or sampled; one that reads still refuses an unfilled level.
#[test]
fn n20dc_a_view_that_reads_no_texel_checks_no_level() {
    let none = |_: u32| false;
    for write in [false, true] {
        assert_eq!(view_levels_check((0, 0), 3, 8, write, false, none, none), None, "write {write}: no texel read, no level check");
        assert_eq!(view_levels_check((0, 0), 0, 0, write, false, none, |_| true), None, "write {write}: not even a refused writer");
    }
    // Must change nothing: a read of an unfilled level.
    assert_eq!(view_levels_check((0, 0), 3, 8, false, true, none, none), Some(name::TEXTURE_VIEW_UNFILLED));
    assert_eq!(view_levels_check((0, 0), 3, 3, true, true, none, none), Some(name::TEXTURE_VIEW_UNFILLED));
    assert_eq!(view_levels_check((0, 0), 3, 8, false, true, none, |l| l == 5), Some(hole::READ_BEFORE_WRITE));
    assert_eq!(view_levels_check((0, 4), 1, 3, false, true, none, none), None, "filled levels pass");
}

/// `volume_overwrite_armed`: a 3D generator that queries its size and stores is a whole overwrite as a store alone is; a load, an atomic or a compare is not.
#[test]
fn n20dc_a_3d_generator_that_queries_its_size_overwrites_the_volume() {
    let words = [0x1000, 0x2000, 3, 4, 5, 6, 7, 8];
    let mut im = NativeImages::<ImageCensusOnly>::with_diagnostics();
    let store = ImageUses { store: true, forms: F_STORE, ..Default::default() };
    assert!(!im.volume_overwrite_armed(&words, true, store), "not armed");
    im.refills.refill.armed_volume = Some(words);
    assert!(im.volume_overwrite_armed(&words, true, store));
    assert!(im.volume_overwrite_armed(&words, true, ImageUses { other: true, forms: F_STORE | F_RESINFO, ..store }), "size query and store");
    assert!(im.volume_overwrite_armed(&words, true, ImageUses { other: true, forms: F_STORE | F_GET_LOD, ..store }));
    assert!(im.volume_overwrite_armed(&words, true, ImageUses { other: true, forms: F_STORE | F_STORE_PCK, ..store }), "a packed store");
    // Must change nothing.
    assert!(!im.volume_overwrite_armed(&words, true, ImageUses { fetch: true, forms: F_STORE | F_LOAD, ..store }), "load and store");
    assert!(!im.volume_overwrite_armed(&words, true, ImageUses { other: true, forms: F_STORE | F_OTHER, ..store }), "an atomic");
    assert!(!im.volume_overwrite_armed(&words, true, ImageUses { other: true, forms: F_STORE | F_RESINFO | F_SAMPLE_C_LZ, ..store }), "a compare");
    assert!(!im.volume_overwrite_armed(&words, true, ImageUses { sample: true, ..store }));
    assert!(!im.volume_overwrite_armed(&words, false, store), "not a storage view");
    assert!(!im.volume_overwrite_armed(&[0; 8], true, store), "another T#");
    assert!(!im.volume_overwrite_armed(&words, true, ImageUses::default()), "no store");
}

/// `DccStart::when_store_only`: every case that keeps the start hole becomes `StoreOnly` of its own case for a bind that reads no texel; a start that gave the
/// image contents is as it was; a bind that reads changes nothing.
#[test]
fn n20dc_the_start_of_a_store_only_bind_names_its_deferred_case() {
    let holds = [DccStart::DataFilled, DccStart::FillNotTaken("x"), DccStart::ProducerBooked(why::DEVICE_WRITTEN), DccStart::NoFill, DccStart::ExtentUnproven("y")];
    let gives = [DccStart::GameFill, DccStart::GameFillScoped, DccStart::GameFillPlain, DccStart::CpuMetaClear, DccStart::CpuMetaPlain, DccStart::StandIn,
        DccStart::Saved, DccStart::GpuProduced, DccStart::VolumeOverwrite, DccStart::StoreOnly("no_game_fill")];
    for s in holds {
        assert_eq!(s.when_store_only(true), s, "{s:?}: a bind that reads");
        let d = s.when_store_only(false);
        assert_eq!(d, DccStart::StoreOnly(s.case()), "{s:?}");
        assert_eq!((d.case(), d.detail()), ("store_only_deferred", s.case()));
        assert_eq!(d.when_store_only(false), d, "twice is once");
    }
    for s in gives {
        assert_eq!(s.when_store_only(false), s, "{s:?}");
        assert_eq!(s.when_store_only(true), s, "{s:?}");
    }
    assert!(DccStart::ProducerBooked(why::WRITER_UNKNOWN).booked());
    assert!(DccStart::ProducerBooked(why::DEVICE_WRITTEN).when_store_only(false).booked());
    for s in [DccStart::NoFill, DccStart::NoFill.when_store_only(false), DccStart::DataFilled.when_store_only(false), DccStart::GameFill] {
        assert!(!s.booked(), "{s:?}");
    }
}

/// A bind that reads no texel has no use for a fill's colour: a fill that supplies none (comp to single, a register clear, an unknown code) is no reason to
/// refuse it, and the fill stays pending. Must change nothing: the same bind that reads is refused as before.
#[test]
fn n20dc_a_bind_that_reads_no_texel_is_not_refused_for_a_fill_with_no_colour() {
    use crate::gpu::native_frame::issue::seam::ImageStore;
    use crate::gpu::native_frame::metaclear;
    let words = [0x10bf9000, 0xc4700000, 0x0167c27f, 0x91b00fac, 0, 0x00700000, 0x207b0000, 0x0010ea82];
    let spec = texture_spec(&words).unwrap();
    let meta = GuestRange { base: 0x10ea822000, len: 0x1e000 };
    assert_eq!(texture_dcc_meta(&spec), Ok((meta.base, meta.len)));
    for (word, why) in [
        (0x1010_1010, metaclear::name::DCC_COMP_TO_SINGLE),
        (0x2020_2020, metaclear::name::TEXTURE_DCC_REGISTER_CLEAR_UNREAD),
        (0x2222_2222, metaclear::name::DCC_CODE_UNKNOWN),
    ] {
        let mut images = NativeImages::new();
        ImageStore::meta_filled(&mut images, meta, word);
        assert_eq!(images.texture_dcc_bind_clear_for(&spec, true, None, true).err(), Some(why), "{word:#x}: a bind that reads");
        assert_eq!(images.texture_dcc_bind_clear(&spec, true, None).err(), Some(why), "{word:#x}: the old entry is the reading one");
        assert!(images.texture_dcc_bind_clear_for(&spec, true, None, false).unwrap().is_none(), "{word:#x}: a bind that reads none");
        assert!(matches!(images.refills.meta.find(meta.base, meta.base + meta.len), metaclear::Found::Whole(_)), "{word:#x}: the fill stays");
    }
    // A fill that is a clear is taken by either, as before.
    let mut images = NativeImages::new();
    ImageStore::meta_filled(&mut images, meta, 0);
    assert!(images.texture_dcc_bind_clear_for(&spec, true, None, false).unwrap().is_some());
    assert!(images.texture_dcc_bind_clear_for(&spec, true, None, true).unwrap().is_some());
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// The first-bind line, the booker entry and the mixed-keys count (`dcckeys.rs`).
// ---------------------------------------------------------------------------------------------------------------------------------------------

/// A made-up T# of a 64x64 RGBA8 DCC texture at `base` (the metadata `0x10_0000` after the data).
fn words_at(base: u64) -> [u32; 8] {
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let meta = (base + 0x10_0000) >> 8;
    let on = DCC_ENABLE | DCC_PIPE_ALIGNED | DCC_ALPHA_ON_MSB;
    [(base >> 8) as u32, (56 << 20) | (3 << 30), 15 | (63 << 14), dst | (27 << 20) | (9 << 28), 0, 0, on | (((meta & 0xFF) as u32) << 24), (meta >> 8) as u32]
}

fn spec_of(base: u64) -> TextureSpec {
    texture_spec(&words_at(base)).expect("a DCC T#")
}

fn live() -> NativeImages<ImageCensusOnly> {
    let mut s = NativeImages::<ImageCensusOnly>::with_diagnostics();
    s.retirement.live_retire = true;
    s
}

/// An arena whose metadata bytes are `pattern` repeated by address.
struct Pattern {
    pattern: Vec<u8>,
    reads: Cell<u32>,
}

impl Arena for Pattern {
    fn locate(&self, _r: GuestRange) -> Result<BufRef, &'static str> {
        Err(hole::ARENA_GAP)
    }
    fn save_hole(&self, _r: GuestRange) -> Option<&str> {
        None
    }
    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.reads.set(self.reads.get() + 1);
        for (i, b) in out.iter_mut().enumerate() {
            *b = self.pattern[(r.base as usize + i) % self.pattern.len()];
        }
        Ok(())
    }
}

fn pattern(p: &[u8]) -> Pattern {
    Pattern { pattern: p.to_vec(), reads: Cell::new(0) }
}

fn kinds(im: &NativeImages<ImageCensusOnly>) -> Vec<(u64, &'static str)> {
    im.refills.meta_writes.starts.said.iter().copied().collect()
}

/// A booker entry is dropped when the texture is remade with a start that waits on no booked command, kept (and replaced) by one that does, and the
/// store-only form of a booked start keeps the link to its writer.
#[test]
fn n20dc_a_remade_texture_loses_its_stale_booker() {
    use crate::gpu::native_frame::compute::{cmd_name, CMD_SEQ_BITS};
    let gfx = |seq: u64| (0xFFFFu64 << CMD_SEQ_BITS) | seq;
    let s = spec_of(0x10_ea90_0000);
    let (lo, size) = texture_dcc_meta(&s).expect("extent");
    let mut im = live();
    im.contents.ledger.cmd = gfx(2043);
    im.meta_writes_note(lo, lo + size);
    let booked = DccStart::ProducerBooked(why::DEVICE_WRITTEN);
    im.dcc_start_note(&s, booked);
    assert_eq!(im.dcc_booked_by(s.t.base).map(cmd_name), Some("gfx#2043".to_string()));
    // The store-only form of the same start still links to the booked writer (a later read of the texture's deferred hole follows it).
    im.contents.ledger.cmd = gfx(2100);
    im.meta_writes_note(lo, lo + size);
    im.dcc_start_note(&s, booked.when_store_only(false));
    assert_eq!(im.dcc_booked_by(s.t.base).map(cmd_name), Some("gfx#2100".to_string()));
    // Remade with a start that waits on no booked command: the entry is gone, whichever start it is.
    for other_start in [DccStart::NoFill, DccStart::NoFill.when_store_only(false), DccStart::GameFill, DccStart::CpuMetaClear, DccStart::DataFilled] {
        let mut im = live();
        im.contents.ledger.cmd = gfx(7);
        im.meta_writes_note(lo, lo + size);
        im.dcc_start_note(&s, booked);
        assert!(im.dcc_booked_by(s.t.base).is_some());
        im.dcc_start_note(&s, other_start);
        assert_eq!(im.dcc_booked_by(s.t.base), None, "{other_start:?}");
    }
    // Another texture's entry stays.
    let t = spec_of(0x10_ea80_0000);
    let (tlo, tsize) = texture_dcc_meta(&t).expect("extent");
    let mut im = live();
    im.contents.ledger.cmd = gfx(8);
    im.meta_writes_note(lo, lo + size);
    im.meta_writes_note(tlo, tlo + tsize);
    im.dcc_start_note(&s, booked);
    im.dcc_start_note(&t, booked);
    im.dcc_start_note(&t, DccStart::GameFill);
    assert!(im.dcc_booked_by(s.t.base).is_some());
    assert_eq!(im.dcc_booked_by(t.t.base), None);
    // A replay run keeps no record (no booker is looked up, and an absent entry stays absent).
    let mut im = NativeImages::<ImageCensusOnly>::with_diagnostics();
    im.dcc_start_note(&s, booked);
    im.dcc_start_note(&s, DccStart::NoFill);
    assert_eq!(im.dcc_booked_by(s.t.base), None);
}

/// Branch B: a creating bind that reads texels of never-written DCC memory whose keys are not one code is counted, once a texture. A bind that reads no
/// texel makes the same bytes `deferred` and counts nothing. One code, a refused word and a replay run count nothing.
#[test]
fn n20dc_mixed_keys_under_a_texel_read_are_counted_and_under_a_store_are_deferred() {
    let s = spec_of(0x10_bf90_0000);
    let base = s.t.base;
    let mixed = [pattern(&[0xFF, 0x00]), pattern(&[0x10]), pattern(&[0xFF, 0xFF, 0xFF, 0x40]), pattern(&[0x00, 0x40, 0x80, 0xC0])];
    for arena in &mixed {
        // A bind that reads texels.
        let mut im = live();
        assert!(im.cpu_meta_start(arena, &s).is_none());
        assert_eq!((im.first_read_mixed_count(), kinds(&im)), (1, vec![(base, "mixed")]));
        assert!(im.cpu_meta_start(arena, &s).is_none());
        assert_eq!(im.first_read_mixed_count(), 1, "once a texture");
        // A bind that reads none.
        let mut im = live();
        im.refills.meta_writes.starts.deferring = true;
        assert!(im.cpu_meta_start(arena, &s).is_none());
        im.refills.meta_writes.starts.deferring = false;
        assert_eq!((im.first_read_mixed_count(), kinds(&im)), (0, vec![(base, "deferred")]));
    }
    // A texel read of another texture counts again; the cap names itself once.
    let mut im = live();
    for i in 0..70u64 {
        let t = spec_of(0x20_0000_0000 + i * 0x100_0000);
        assert!(im.cpu_meta_start(&mixed[0], &t).is_none());
    }
    assert_eq!(im.first_read_mixed_count(), 70, "every texture is counted, the lines are capped");
    // Must change nothing: one code, a word that is no code, a replay run.
    for key in [0x00u8, 0x40, 0xFF] {
        let mut im = live();
        assert!(im.cpu_meta_start(&pattern(&[key]), &s).is_some());
        assert_eq!((im.first_read_mixed_count(), kinds(&im)), (0, vec![]), "key {key:#x}");
    }
    let mut im = live();
    assert!(im.cpu_meta_start(&pattern(&[0x37]), &s).is_none());
    assert_eq!((im.first_read_mixed_count(), kinds(&im)), (0, vec![(base, "refused")]));
    let mut im = NativeImages::<ImageCensusOnly>::with_diagnostics();
    assert!(im.cpu_meta_start(&mixed[0], &s).is_none());
    assert!(im.refills.meta_writes.is_empty(), "a replay run keeps no record");
    // A store-only one-code texture still takes the code (defined contents under what the store does not write).
    let mut im = live();
    im.refills.meta_writes.starts.deferring = true;
    assert!(im.cpu_meta_start(&pattern(&[0x00]), &s).is_some());
    assert!(kinds(&im).is_empty());
}

/// The first-bind line and its note: a start of the store-only form is its own case, said once, whatever the bind did; the bind's facts print with it.
#[test]
fn n20dc_the_store_only_case_is_said_once_with_the_binds_facts() {
    let s = spec_of(0x10_0b49_0000);
    let mut im = live();
    let bind = |write: bool, uses: ImageUses| StartBind { write, uses, levels: (0, 0), cmd: 0 };
    let generator = ImageUses { other: true, store: true, forms: F_STORE | F_RESINFO, ..Default::default() };
    im.dcc_start_note_bind(&s, DccStart::NoFill.when_store_only(false), Some(bind(true, generator)));
    im.dcc_start_note_bind(&s, DccStart::NoFill.when_store_only(false), Some(bind(true, generator)));
    im.dcc_start_note_bind(&s, DccStart::NoFill, Some(bind(true, ImageUses { fetch: true, forms: F_LOAD, ..Default::default() })));
    assert_eq!(kinds(&im), vec![(s.t.base, "no_game_fill"), (s.t.base, "store_only_deferred")]);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// One rule: the expression of the old read test appears nowhere else.
// ---------------------------------------------------------------------------------------------------------------------------------------------

/// The old read test was copied into nine places. Now `reads_texels` and `names_texel_read` are the only ones: no non-test source of `native_frame` spells
/// the four flags together (the scratch stand-in's integer arm names three and no `other`).
#[test]
fn n20dc_no_copy_of_the_old_read_rule_is_left() {
    fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("dir").flatten() {
            let p = entry.path();
            if p.is_dir() {
                if p.file_name().is_some_and(|n| n == "tests") {
                    continue;
                }
                walk(&p, out);
            } else if p.extension().is_some_and(|e| e == "rs") {
                out.push(p);
            }
        }
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu/native_frame");
    let mut files = Vec::new();
    walk(&root, &mut files);
    assert!(files.len() > 100);
    // The needles are made here from parts, so this file does not hold them.
    let flags = ["sample", "gather", "fetch", "other"];
    let needles: Vec<String> = [("uses.", " || "), ("u.", " || "), ("self.", " || ")].iter().map(|(who, join)| {
        flags.iter().map(|f| format!("{who}{f}")).collect::<Vec<_>>().join(join)
    }).collect();
    let mut found = Vec::new();
    for f in &files {
        let text = std::fs::read_to_string(f).expect("source").replace('\r', "");
        // Whitespace made one space, so a line break inside the expression does not hide it.
        let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let name = f.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/");
        for n in &needles {
            if flat.contains(n.as_str()) {
                found.push(format!("{name}: {n}"));
            }
        }
        // The two orders the sites wrote it in.
        if flat.contains("uses.fetch || uses.sample || uses.gather || uses.other") {
            found.push(format!("{name}: fetch first"));
        }
    }
    assert!(found.is_empty(), "a copy of the old rule: {found:#?}");
    // And the rule is where the plan says: the two functions, once.
    let envelope = std::fs::read_to_string(root.join("images/envelope.rs")).expect("envelope").replace('\r', "");
    assert_eq!(envelope.matches("pub fn reads_texels(&self)").count(), 1);
    assert_eq!(envelope.matches("pub fn names_texel_read(&self)").count(), 1);
    // Every site of the plan calls it.
    let text = |f: &str| std::fs::read_to_string(root.join(f)).expect("source").replace('\r', "");
    let sites = [("images/tsharp.rs", "let reads = uses.reads_texels();", 1), ("images/tsharp.rs", "_ => uses.reads_texels() || uses.queries_shape(),", 1),
        ("images.rs", "let reads = uses.reads_texels();", 1), ("images.rs", "uses.names_texel_read() || (!write", 3), ("images.rs", "if !write || uses.names_texel_read() {", 1),
        ("images/refill_overwrite.rs", "write && uses.store && !uses.names_texel_read()", 1), ("live.rs", "let read = uses.reads_texels();", 1)];
    for (file, needle, count) in sites {
        assert_eq!(text(file).matches(needle).count(), count, "{file}: {needle}");
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// The device: the bind that makes the image.
// ---------------------------------------------------------------------------------------------------------------------------------------------

mod device {
    use super::*;
    use crate::gpu::native_frame::images::tests::planes::fast_clear::Rec;
    use crate::gpu::native_frame::issue::seam::fakes::{HoleList, OneRun};
    use crate::gpu::native_frame::issue::seam::Io;

    const BASE: u64 = 0x1103_1000_00;
    const META: u64 = 0x1103_2000_00;

    fn device() -> Option<crate::mem::test_state::GroupGuard> {
        let guard = crate::mem::test_state::DEVICE.lock();
        if let Err(e) = crate::gpu::vk::init() {
            eprintln!("n20dc device test skipped: no Vulkan device ({e})");
            return None;
        }
        Some(guard)
    }

    /// The T# of a 64x64 RGBA8 DCC texture at `BASE` whose metadata is the one 4 KiB block at `META`.
    fn words() -> [u32; 8] {
        let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
        [(BASE >> 8) as u32, (56 << 20) | (3 << 30), 15 | (63 << 14), dst | (27 << 20) | (9 << 28), 0, 0,
            DCC_ENABLE | DCC_PIPE_ALIGNED | ((((META >> 8) & 0xff) as u32) << 24), (META >> 16) as u32]
    }

    /// The made image's decision for one bind: (the holes named at creation, the cases said, the deferred holes the image keeps, the mixed-read count).
    fn run(pattern: &[u8], write: bool, uses: ImageUses) -> (Vec<String>, Vec<&'static str>, Vec<String>, u32, Result<(), &'static str>) {
        let bytes: Vec<u8> = (0..0x1000).map(|i| pattern[i % pattern.len()]).collect();
        let arena = OneRun { base: META, bytes, save_holes: Vec::new() };
        let (mut holes, mut rec, mut im) = (HoleList::default(), Rec::new(), NativeImages::<ImageCensusOnly>::with_diagnostics());
        im.retirement.live_retire = true;
        let result = im.texture_surface(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &words(), write, uses, None, None).map(|_| ());
        let named = holes.0.iter().map(|h| h.name.clone()).collect();
        let cases = im.refills.meta_writes.starts.said.iter().map(|&(_, c)| c).collect();
        let deferred = im.active.surfaces.get(&BASE).map(|e| e.deferred.clone()).unwrap_or_default();
        (named, cases, deferred, im.first_read_mixed_count(), result)
    }

    /// A storage bind of a texture whose metadata the game's CPU left mixed, that stores and asks the size, makes the image store-only: no hole at creation,
    /// the case `store_only_deferred`, the hole deferred to the first read of a level no write covers, the metadata line of kind `deferred`, nothing counted as a
    /// texel read. Must change nothing: the same bind with a load, an atomic or no declared use names `texture_dcc` at creation, as before.
    #[test]
    fn n20dc_a_store_and_size_query_bind_makes_a_dcc_texture_store_only() {
        let Some(_g) = device() else { return };
        let mixed = [0x00u8, 0x40, 0x80, 0xFF, 0xC0, 0x40, 0x00, 0x00];
        let store = ImageUses { store: true, other: true, forms: F_STORE | F_RESINFO, ..Default::default() };
        let (named, cases, deferred, count, result) = run(&mixed, true, store);
        assert_eq!(result, Ok(()), "the bind is not refused");
        assert!(!named.iter().any(|n| n == name::TEXTURE_DCC), "no hole at creation: {named:?}");
        assert_eq!(cases, ["deferred", "store_only_deferred"], "the first-bind case, and the metadata line of kind deferred");
        assert!(deferred.iter().any(|n| n == name::TEXTURE_DCC), "the hole is kept for the first read: {deferred:?}");
        assert_eq!(count, 0);
        // A sampled bind that only asks the size.
        let (named, cases, deferred, count, result) = run(&mixed, false, ImageUses { other: true, forms: F_RESINFO, ..Default::default() });
        assert_eq!(result, Ok(()));
        assert!(!named.iter().any(|n| n == name::TEXTURE_DCC), "{named:?}");
        assert_eq!(cases, ["deferred", "store_only_deferred"]);
        assert!(deferred.iter().any(|n| n == name::TEXTURE_DCC));
        assert_eq!(count, 0);
        // The texture the store made: a sampled read of its level before any write ran is not served silently; once the ledger records the write it is.
        let arena = OneRun { base: META, bytes: (0..0x1000).map(|i| mixed[i % mixed.len()]).collect(), save_holes: Vec::new() };
        let (mut holes, mut rec, mut im) = (HoleList::default(), Rec::new(), NativeImages::<ImageCensusOnly>::with_diagnostics());
        im.retirement.live_retire = true;
        im.texture_surface(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &words(), true, store, None, None).expect("the store bind");
        let sample = ImageUses { sample: true, forms: F_SAMPLE, ..Default::default() };
        let before = holes.0.len();
        let early = im.bind_texture(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &words(), false, sample);
        assert!(early.is_err() || holes.0[before..].iter().any(|h| h.name == name::TEXTURE_DCC), "a read of a level nothing wrote names the deferred hole or is refused: {early:?} {:?}", &holes.0[before..]);
        let before = holes.0.len();
        im.contents.ledger.record_levels(BASE, 0, 0, (0, 1));
        let later = im.bind_texture(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &words(), false, sample);
        assert!(later.is_ok() && holes.0.len() == before, "after the ledger records the write the read names nothing: {later:?} {:?}", &holes.0[before..]);
        // Must change nothing: a bind that reads.
        let reads = [
            ("a load and a store", true, ImageUses { store: true, fetch: true, forms: F_STORE | F_LOAD, ..Default::default() }),
            ("an atomic", true, ImageUses { store: true, other: true, forms: F_STORE | F_OTHER, ..Default::default() }),
            ("a compare", true, ImageUses { store: true, other: true, forms: F_STORE | F_RESINFO | F_SAMPLE_C_LZ, ..Default::default() }),
            ("no declared use", true, ImageUses::default()),
            ("a sample", false, ImageUses { sample: true, forms: F_SAMPLE, ..Default::default() }),
            ("a size query and a sample", false, ImageUses { sample: true, other: true, forms: F_SAMPLE | F_RESINFO, ..Default::default() }),
        ];
        for (what, write, uses) in reads {
            let (named, cases, _, count, _) = run(&mixed, write, uses);
            assert!(named.iter().any(|n| n == name::TEXTURE_DCC), "{what}: the hole is named at creation: {named:?}");
            assert_eq!(cases, ["mixed", "no_game_fill"], "{what}");
            assert_eq!(count, 1, "{what}: counted as a texel read of mixed keys");
        }
    }
}
