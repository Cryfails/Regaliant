// zreal80: an HTILE-backed depth plane that a shader stored through a colour T# and the game binds as depth again, with no lend
// (`depth_lend.rs`), stops at `PlaneLayout::colour_source` (`target_depth_storage_changed`: the colour image holds no HTILE). It may give
// way only to a clear the bind itself proves it will record: a whole pending HTILE fill whose word is the fast-clear word of the depth
// clear the registers hold now (`MetaBind::depth_clear`, `htile_clear`), over the layout the bind proved, for a depth-only one-sample
// target, with graphics work to record it (`NativeImages::whole_depth_clear`); the import then asks the colour image for everything
// else `colour_source` asks (`PlaneLayout::colour_source_cleared`), and the clear must name every layer of the plane. Pure tests: no
// device, so the recorded `vkCmdClearDepthStencilImage` itself is `meta_clear`'s, not run here. The store of these tests holds fake
// image handles, so it is never dropped.
use super::*;
use ash::vk::Handle as _;
use crate::gpu::native_frame::metaclear::htile_word;
use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};

const DEPTH: u64 = 0x1040_0000_00;
const STENCIL: u64 = 0x1040_8000_00;
const META: u64 = 0x1041_0000_00;
const COLOUR_IMAGE: u64 = 0x22;
/// DB_DEPTH_CLEAR.
const CLEAR_REG: u32 = 0x2802C;

/// A 64x64 depth target (`z`: 1 = Z_16, 3 = Z_32_FLOAT), HTILE at META, a clear register of `clear` and a stencil plane when asked.
fn db(z: u32, stencil: bool, clear: f32) -> Regs {
    let mut r = Regs::new();
    set(&mut r, 0x2801C, (63 << 16) | 63);
    set(&mut r, 0x28040, z | (24 << 4) | (1 << 29));
    // TILE_STENCIL_DISABLE (bit 29) set: the HTILE is the depth-only layout (`Htile::stencil` false), as in the live bind of gfx#904143.
    set(&mut r, 0x28044, u32::from(stencil) | (24 << 4) | (1 << 29));
    set(&mut r, 0x28ABC, 1 << 18);
    set(&mut r, CLEAR_REG, clear.to_bits());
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

fn attachment(r: &Regs) -> (TargetSpec, DepthLayout, MetaBind) {
    let t = depth_target_spec(r).unwrap();
    let meta = htile_bind(r, &t);
    let stencil = t.stencil.then(|| stencil_bytes(&t, ctx_reg(r, 0x28044), t.stencil_base)).transpose().unwrap();
    (t, DepthLayout::for_target(&t, Some(&meta), stencil).unwrap(), meta)
}

/// The colour image of the depth plane's T# (format 22 R32_FLOAT), written by a store.
fn colour_entry(t: &TargetSpec) -> Entry {
    let tex = texture_spec(&[
        (DEPTH >> 8) as u32, ((DEPTH >> 40) as u32 & 0xff) | (22 << 20) | (3 << 30),
        15 | (63 << 14) | (1 << 31), 4 | (5 << 3) | (6 << 6) | (7 << 9) | (24 << 20) | (9 << 28), 0, 0, 0, 0,
    ]).unwrap();
    let mut e = refill::entry(DEPTH, tex.layout.unwrap(), tex.format, Made::Texture, 1, t.layers);
    (e.width, e.height, e.native_made) = (64, 64, true);
    e.image = vk::Image::from_raw(COLOUR_IMAGE);
    e
}

struct Store(ManuallyDrop<NativeImages>);
impl Deref for Store {
    type Target = NativeImages;
    fn deref(&self) -> &NativeImages { &self.0 }
}
impl DerefMut for Store {
    fn deref_mut(&mut self) -> &mut NativeImages { &mut self.0 }
}

/// A store holding only the written colour image at the depth base (no lend: the depth image is gone).
fn store(colour: Entry) -> Store {
    let mut im = Store(ManuallyDrop::new(NativeImages::new()));
    im.refills.transfer_caps = Some(TransferCaps::of_device(true));
    im.surf_insert(DEPTH, colour);
    im
}

/// A recorder that records nothing: it only says whether graphics work can be recorded.
struct Rec(bool);
impl Recorder for Rec {
    fn cmd(&mut self) -> vk::CommandBuffer { vk::CommandBuffer::null() }
    fn buffer_use(&mut self, _b: BufRef, _u: Use) {}
    fn image_use(&mut self, _image: vk::Image, _aspect: vk::ImageAspectFlags, _u: Use) {}
    fn cp_write(&mut self, _dst: BufRef, _words: &[u32]) -> Result<(), &'static str> { Err("no_device") }
    fn cp_copy(&mut self, _src: BufRef, _dst: BufRef) -> Result<(), &'static str> { Err("no_device") }
    fn cp_fill(&mut self, _dst: BufRef, _value: u32) -> Result<(), &'static str> { Err("no_device") }
    fn read_back(&mut self, _src: BufRef, _out: &mut [u8]) -> Result<(), &'static str> { Err("no_device") }
    fn graphics_work_offered(&self) -> bool { self.0 }
}

/// Positive: with the clear proved over every layer, the written colour image of the HTILE plane passes the import preflight where it
/// refused by name. Negatives: no clear, a clear of other layers, a colour image of another extent, and a stencil target keep their
/// refusals.
#[test]
fn zreal80_a_proved_whole_clear_lets_the_written_htile_plane_through_and_nothing_else_does() {
    let (t, proof, _) = attachment(&db(3, false, 0.0));
    let im = store(colour_entry(&t));
    let ask = |im: &Store, clear| im.preflight_imports_for_bind::<false>(&t, proof, None, clear);
    assert_eq!(ask(&im, None), Err(name::TARGET_DEPTH_STORAGE_CHANGED), "the reproduction: no proof of a clear");
    assert_eq!(im.preflight_imports(&t, proof), Err(name::TARGET_DEPTH_STORAGE_CHANGED), "the plain entry point keeps its proof");
    assert_eq!(ask(&im, Some((0, 1))), Ok(()), "the clear names the whole plane");
    for wrong in [(0, 2), (1, 1), (0, 0), (1, 0)] {
        assert_eq!(ask(&im, Some(wrong)), Err(name::TARGET_DEPTH_STORAGE_CHANGED), "clear layers {wrong:?} are not the plane's");
    }
    // The rest of `colour_source` is still asked: a colour image over other bytes than the plane's keeps the layout refusal.
    let mut moved = colour_entry(&t);
    moved.range = Some((DEPTH + 0x1000, 0x1000));
    assert_eq!(ask(&store(moved), Some((0, 1))), Err(name::TARGET_DEPTH_LAYOUT_CHANGED));
    let mut strided = colour_entry(&t);
    strided.slice = strided.slice.map(|s| s + 0x100);
    assert_eq!(ask(&store(strided), Some((0, 1))), Err(name::TARGET_DEPTH_LAYOUT_CHANGED));
    // An HTILE with stencil results (TILE_STENCIL_DISABLE clear) is the other layout: its clear also writes stencil, and the depth plane
    // keeps the storage refusal even when the caller names the layers.
    let mut with_results = db(3, false, 0.0);
    set(&mut with_results, 0x28044, (24 << 4) | 0);
    let (tr, proof_r, meta_r) = attachment(&with_results);
    assert_eq!(ask_for(&store(colour_entry(&tr)), &tr, proof_r, Some((0, 1))), Err(name::TARGET_DEPTH_STORAGE_CHANGED), "HTILE with stencil results");
    assert_eq!(whole(&store(colour_entry(&tr)), &Rec(true), &tr, Some(&meta_r), proof_r), None);
    // A stencil plane never takes this route (the depth-only clear does not write it).
    let stencil = attachment(&db(3, true, 0.0));
    assert!(stencil.1.stencil.is_some());
    assert_eq!(whole(&store(colour_entry(&stencil.0)), &Rec(true), &stencil.0, Some(&stencil.2), stencil.1), None);
}

fn ask_for(im: &Store, t: &TargetSpec, proof: DepthLayout, clear: Option<(u32, u32)>) -> Result<(), &'static str> {
    im.preflight_imports_for_bind::<false>(t, proof, None, clear)
}

fn whole(im: &Store, rec: &Rec, t: &TargetSpec, meta: Option<&MetaBind>, proof: DepthLayout) -> Option<(u32, u32)> {
    im.whole_depth_clear(rec, t, meta, proof)
}

/// The proof of the clear: positive for a whole fill of the fast-clear word of the register's depth; negatives for everything that
/// leaves the clear value, the extent or the recording unproven.
#[test]
fn zreal80_the_clear_is_proved_only_by_a_whole_fill_of_the_current_clear_word() {
    let (t, proof, meta) = attachment(&db(3, false, 0.0));
    let size = meta.size.unwrap();
    let (lo, hi) = (meta.base, meta.base + size);
    let with_fill = |lo, hi, word| {
        let mut im = store(colour_entry(&t));
        im.refills.meta.add(lo, hi, word);
        im
    };
    let good = htile_word(0.0, false);
    let rec = Rec(true);
    assert_eq!(whole(&with_fill(lo, hi, good), &rec, &t, Some(&meta), proof), Some((0, 1)), "positive");
    // The fill that follows in pieces with one word is one fill (`Pending::find`).
    let mut pieces = store(colour_entry(&t));
    pieces.refills.meta.add(lo, lo + size / 2, good);
    pieces.refills.meta.add(lo + size / 2, hi, good);
    assert_eq!(whole(&pieces, &rec, &t, Some(&meta), proof), Some((0, 1)));
    // No fill, a partial fill, a gap, a piece of another word.
    assert_eq!(whole(&store(colour_entry(&t)), &rec, &t, Some(&meta), proof), None, "no fill");
    assert_eq!(whole(&with_fill(lo, lo + size / 2, good), &rec, &t, Some(&meta), proof), None, "partial fill");
    let mut other_piece = store(colour_entry(&t));
    other_piece.refills.meta.add(lo, lo + size / 2, good);
    other_piece.refills.meta.add(lo + size / 2, hi, htile_word(1.0, false));
    assert_eq!(whole(&other_piece, &rec, &t, Some(&meta), proof), None, "a piece of another word");
    // A word that is not the fast-clear word of the register's depth: another depth, the uncompressed word, a compression word.
    for word in [htile_word(0.5, false), 0xf, good | 0x1000, good | 0xf] {
        assert_eq!(whole(&with_fill(lo, hi, word), &rec, &t, Some(&meta), proof), None, "word {word:#x}");
    }
    // The register changed after the fill: the word is the old clear's, not the current one's.
    let (t1, proof1, meta1) = attachment(&db(3, false, 1.0));
    assert_eq!(whole(&with_fill(meta1.base, meta1.base + meta1.size.unwrap(), good), &rec, &t1, Some(&meta1), proof1), None, "stale clear value");
    assert_eq!(whole(&with_fill(meta1.base, meta1.base + meta1.size.unwrap(), htile_word(1.0, false)), &rec, &t1, Some(&meta1), proof1),
        Some((0, 1)), "the same fill under the register that names it");
    // D16 keeps only the endpoints exact: an interior value is no proof.
    let (t16, proof16, meta16) = attachment(&db(1, false, 0.5));
    assert_eq!(whole(&with_fill(meta16.base, meta16.base + meta16.size.unwrap(), htile_word(0.5, false)), &rec, &t16, Some(&meta16), proof16), None, "D16 interior value");
    // The clear cannot be recorded, or there is no metadata binding at all.
    assert_eq!(whole(&with_fill(lo, hi, good), &Rec(false), &t, Some(&meta), proof), None, "no graphics work to record it");
    assert_eq!(whole(&with_fill(lo, hi, good), &rec, &t, None, proof), None, "no metadata binding");
    // A bind whose layout is not the one the fill was proved for (another HTILE base) proves nothing.
    let (_, other_proof, _) = attachment(&{ let mut r = db(3, false, 0.0); for (low, high) in [(0x28014, 0x28078)] { set(&mut r, low, ((META + 0x10_0000) >> 8) as u32); set(&mut r, high, ((META + 0x10_0000) >> 40) as u32); } r });
    assert_eq!(whole(&with_fill(lo, hi, good), &rec, &t, Some(&meta), other_proof), None, "another HTILE layout");
}
