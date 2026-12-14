//! fixlive6d: the per-aspect stencil ledger (`images/heldstencil.rs`, `ledger.rs`), the stencil planes HTILE and sample counts carry, and the
//! image-owned frame-start holes (`images/heldlevels.rs`), each with its must-change-nothing case. Pure (no device): the device parts of the serves
//! are the refill's own and fixm6alias5mc's (`devalias4m`).

use super::*;
use super::refill::{Arn, entry, layout_of};
use super::fixlive6c::{depth_image, held, s_done, BASE, STENCIL_BASE};
use super::stencil5m::{caps, partner, stride, DEPTH as MS_DEPTH, LAYERS as MS_LAYERS, STENCIL as MS_STENCIL};
use super::alias_handoff3::{htile, store_unrecorded, DEPTH as TILED_DEPTH};
use crate::gpu::native_frame::images::refill::heldlevels::{carried_names, hole_owner, HoleOwner, Reader};
use crate::gpu::native_frame::images::refill::heldstencil::StencilServe;
use crate::gpu::native_frame::images::target_spec::writes_no_stencil;
use crate::gpu::native_frame::issue::seam::fakes::NoteRecorder;
use crate::gpu::native_frame::issue::seam::{Hole, HoleSink};
use ash::vk::{Handle, ImageAspectFlags as Aspect};
use crate::gpu::native_frame::images::ledger::homes::Home;
use crate::gpu::native_frame::issue::seam::Surface;

struct Sink;
impl HoleSink for Sink {
    fn hole(&mut self, _h: Hole) {}
}

const TEXTURE_PLAIN: Reader = Reader::Texture { meta: false };

// ---- (a) the per-aspect ledger ---------------------------------------------------------------------------------------------------------------------

#[test]
fn fixlive6d_a_depth_only_write_leaves_the_stencil_plane_never_held() {
    // The recorded cover of a draw (`mark_depth_cover`): a row of the depth image, a stencil row only when the aspects name STENCIL.
    for (aspects, never_held) in [(Aspect::DEPTH, true), (Aspect::STENCIL, false), (Aspect::DEPTH | Aspect::STENCIL, false)] {
        let (mut s, _a) = depth_image(2, |_| {});
        assert!(held(&s), "{aspects:?}: nothing wrote it yet");
        s.mark_depth_cover(BASE, 0, (0, 1), aspects, Must::Nothing);
        assert_eq!(held(&s), never_held, "{aspects:?}");
        assert_eq!(s.written_level_mask(BASE), 1, "{aspects:?}: the depth image has its row either way");
        assert_eq!(s.stencil_level_mask(BASE), if never_held { 0 } else { 1 }, "{aspects:?}");
        assert_eq!(s.contents.ledger.depth_only_of, None, "{aspects:?}: the scope ends with the call");
        s_done(s);
    }
    // A refused or skipped writer of a depth target (`refused_depth_levels`): the same per-aspect answer; no aspect named is not a stencil write.
    for (aspects, never_held) in [(Aspect::DEPTH, true), (Aspect::empty(), true), (Aspect::STENCIL, false), (Aspect::DEPTH | Aspect::STENCIL, false)] {
        let (mut s, _a) = depth_image(2, |_| {});
        s.refused_depth_levels(BASE, 0, 0, (0, 1), aspects);
        assert!(s.contents.ledger.refused.contains(&(BASE, 0, 0)), "{aspects:?}: the writer is a refused row either way");
        assert_eq!(held(&s), never_held, "{aspects:?}");
        assert_eq!(s.contents.ledger.depth_only_of, None);
        s_done(s);
    }
    // Must change nothing: every call that does not know the aspects is a stencil row (the conservative side).
    type Row = Box<dyn Fn(&mut NativeImages)>;
    let rows: Vec<(&str, Row)> = vec![
        ("refused_write_levels", Box::new(|s| s.refused_write_levels(BASE, 0, 0, (0, 1)))),
        ("mark_written_cover", Box::new(|s| s.mark_written_cover(BASE, 0, 0, (0, 1), Must::Nothing))),
        ("mark_written_levels", Box::new(|s| s.mark_written_levels(BASE, 0, 0, (0, 2)))),
        ("an attempt", Box::new(|s| s.contents.ledger.attempt(BASE))),
        ("a recorded write", Box::new(|s| s.contents.ledger.record_levels(BASE, 0, 0, (0, 1)))),
        ("a refused area", Box::new(|s| s.contents.ledger.refuse_levels(BASE, 0, 0, (0, 1)))),
    ];
    for (what, make) in rows {
        let (mut s, _a) = depth_image(2, |_| {});
        make(&mut s);
        assert!(!held(&s), "{what}");
        s_done(s);
    }
    // The scope names one base: another surface's rows made in the same span are stencil rows.
    let mut s = NativeImages::new();
    s.contents.ledger.depth_only_of = Some(BASE);
    s.contents.ledger.attempt(BASE);
    s.contents.ledger.attempt(BASE + 0x1000);
    assert!(!s.contents.ledger.stencil.contains(&(BASE, 0)) && s.contents.ledger.stencil.contains(&(BASE + 0x1000, 0)));
    assert!(s.contents.ledger.attempted.contains(&(BASE, 0)) && s.contents.ledger.attempted.contains(&(BASE + 0x1000, 0)));
    s.contents.ledger.depth_only_of = None;
}

#[test]
fn fixlive6d_the_per_aspect_answer_lasts_through_the_frame_fold_and_the_parked_rows() {
    // Next frame: the book keeps what each aspect was written by. A depth write leaves the stencil book empty and the depth book not.
    let (mut s, _a) = depth_image(2, |_| {});
    s.mark_depth_cover(BASE, 0, (0, 1), Aspect::DEPTH, Must::Nothing);
    s.fold_written_levels();
    let _ = s.contents.ledger.take_rows(BASE);
    assert!(held(&s));
    assert_eq!((s.written_level_mask(BASE), s.stencil_level_mask(BASE)), (1, 0));
    s.mark_depth_cover(BASE, 0, (0, 1), Aspect::STENCIL, Must::Nothing);
    s.fold_written_levels();
    let _ = s.contents.ledger.take_rows(BASE);
    assert!(!held(&s));
    assert_eq!(s.stencil_level_mask(BASE), 1);
    s_done(s);
    // A surface no store holds any more drops its book (a surface made fresh over the memory starts a new one).
    let (mut s, _a) = depth_image(2, |_| {});
    s.mark_depth_cover(BASE, 0, (0, 1), Aspect::STENCIL, Must::Nothing);
    s.fold_written_levels();
    assert!(s.contents.stencil_levels.contains_key(&BASE));
    s.active.surfaces.clear();
    s.fold_written_levels();
    assert!(s.contents.stencil_levels.is_empty() && s.contents.written_levels.is_empty());
    // Parked rows (an image another shape of the base took the place of): the stencil rows go with the rows and come back with them.
    for (aspects, rows_stencil) in [(Aspect::STENCIL, vec![(BASE, 0)]), (Aspect::DEPTH, Vec::new())] {
        let (mut s, _a) = depth_image(2, |_| {});
        s.mark_depth_cover(BASE, 0, (0, 1), aspects, Must::Nothing);
        let rows = s.contents.ledger.take_rows(BASE);
        assert_eq!(rows.stencil, rows_stencil, "{aspects:?}");
        assert_eq!(rows.attempted, vec![(BASE, 0)], "{aspects:?}");
        assert!(s.contents.ledger.stencil.is_empty() && s.contents.ledger.attempted.is_empty(), "{aspects:?}: the rows left");
        assert!(held(&s), "{aspects:?}: while the rows are parked the live image has none");
        s.contents.ledger.put_rows(BASE, rows);
        assert_eq!(held(&s), aspects == Aspect::DEPTH, "{aspects:?}");
        s_done(s);
    }
}

#[test]
fn fixlive6d_every_stencil_write_state_names_the_bind_row() {
    // (name, DB_Z_INFO, DB_STENCIL_INFO, DB_DEPTH_CONTROL, DB_STENCIL_CONTROL, DB_STENCILREFMASK, DB_STENCILREFMASK_BF, DB_RENDER_CONTROL, DB_DEPTH_VIEW,
    // the draw writes no stencil and clears none). Z_32_FLOAT is format 3, the stencil format's bit 0 is "bound"; DB_DEPTH_CONTROL bit 0 is
    // STENCIL_ENABLE, 1 Z_ENABLE, 2 Z_WRITE_ENABLE; the write mask is bits 16..23 of the ref/mask words; DB_RENDER_CONTROL bit 0 clears depth, bit 1 stencil;
    // DB_DEPTH_VIEW bit 24 and 25 make the depth and the stencil plane read-only.
    const MASK: u32 = 0x00FF_0000;
    let cases: [(&str, u32, u32, u32, u32, u32, u32, u32, u32, bool); 14] = [
        ("idle", 3, 1, 0, 0, 0, 0, 0, 0, true),
        ("depth write only", 3, 1, 0b110, 0, MASK, 0, 0, 0, true),
        ("stencil test, every operation KEEP", 3, 1, 1, 0, MASK, 0, 0, 0, true),
        ("stencil write, front face", 3, 1, 1, 0x1, MASK, 0, 0, 0, false),
        ("stencil write, back face mask only", 3, 1, 1, 0x1, 0, MASK, 0, 0, false),
        ("stencil write, an operation of the back face", 3, 1, 1, 1 << 20, MASK, 0, 0, 0, false),
        ("stencil operation but a zero write mask", 3, 1, 1, 0x1, 0xFF, 0, 0, 0, true),
        ("depth and stencil write", 3, 1, 0b111, 0x1, MASK, 0, 0, 0, false),
        ("stencil clear", 3, 1, 0, 0, 0, 0, 2, 0, false),
        ("depth clear only", 3, 1, 0, 0, 0, 0, 1, 0, true),
        ("stencil plane read-only in the view", 3, 1, 1, 0x1, MASK, 0, 0, 1 << 25, true),
        ("depth plane read-only in the view, stencil write", 3, 1, 0b111, 0x1, MASK, 0, 0, 1 << 24, false),
        ("no stencil bound, a stencil state", 3, 0, 1, 0x1, MASK, 0, 0, 0, true),
        ("no stencil bound, a stencil clear", 3, 0, 0, 0, 0, 0, 2, 0, true),
    ];
    for (what, zinfo, sinfo, dctl, sctl, refm, refm_bf, render, view, no_stencil) in cases {
        let mut r = Regs::new();
        for (addr, value) in [(0x28040, zinfo), (0x28044, sinfo), (0x28800, dctl), (0x2842C, sctl), (0x28430, refm), (0x28434, refm_bf), (0x28000, render), (0x28008, view)] {
            set(&mut r, addr, value);
        }
        assert_eq!(writes_no_stencil(&r), no_stencil, "{what}");
    }
    // The bind's attempt (`remember`) takes the answer: a depth-only row for the bound base, a stencil row otherwise; a use that is not a write is no row.
    let surface = |base: u64| Surface {
        base, image: vk::Image::null(), view: vk::ImageView::null(), format: vk::Format::D32_SFLOAT_S8_UINT,
        extent: vk::Extent3D { width: 128, height: 128, depth: 1 }, aspect: Aspect::DEPTH | Aspect::STENCIL, image_aspect: Aspect::DEPTH | Aspect::STENCIL,
    };
    let (mut s, _a) = depth_image(2, |_| {});
    s.contents.ledger.depth_bind_no_stencil = true;
    s.remember(surface(BASE), false);
    assert!(s.contents.ledger.attempted.is_empty(), "a use that is not a write is no row");
    s.remember(surface(BASE), true);
    assert!(s.contents.ledger.attempted.contains(&(BASE, 0)));
    assert!(held(&s), "a bind of a draw that writes no stencil is a depth-only row");
    assert_eq!(s.contents.ledger.depth_only_of, None);
    s.contents.ledger.depth_bind_no_stencil = false;
    s.remember(surface(BASE), true);
    assert!(!held(&s), "a bind of a draw that writes stencil is a stencil row");
    s_done(s);
    // A later draw of the group that writes stencil is a row of its own (the recorded cover), whatever the bind said.
    let (mut s, _a) = depth_image(2, |_| {});
    s.contents.ledger.depth_bind_no_stencil = true;
    s.remember(surface(BASE), true);
    s.contents.ledger.depth_bind_no_stencil = false;
    assert!(held(&s));
    s.mark_depth_cover(BASE, 0, (0, 1), Aspect::STENCIL, Must::Nothing);
    assert!(!held(&s));
    s_done(s);
}

// ---- (b) HTILE and multisampled stencil planes -----------------------------------------------------------------------------------------------------

#[test]
fn fixlive6d_a_multisampled_stencil_plane_nothing_wrote_is_the_arenas_and_a_row_of_the_aspect_holds_it() {
    // A buffer read has no metadata and no sample (RDNA2 ISA, Buffer Resource Descriptor): the plane of any sample count is memory as stored, so the
    // ledger alone decides. (The route for a texture read is the Msaa serve; the tiled plane's buffer reader is `fixlive6c`'s.)
    for samples in [1u32, 2, 4, 8] {
        let (mut s, _a) = depth_image(2, |e| e.samples = samples);
        assert!(held(&s), "{samples} samples: nothing wrote it");
        // The ledger's own rows (a depth-only attempt of the base, then one that may reach the stencil aspect); `mark_depth_cover` is the first test's.
        s.contents.ledger.depth_only_of = Some(BASE);
        s.contents.ledger.attempt(BASE);
        s.contents.ledger.depth_only_of = None;
        assert!(held(&s), "{samples} samples: a depth write is not a stencil write");
        s.contents.ledger.attempt(BASE);
        assert!(!held(&s), "{samples} samples: a stencil row holds the plane");
        s_done(s);
    }
    // Must change nothing: every other reason the plane is held stands at 4 samples.
    type Case = (&'static str, Box<dyn Fn(&mut NativeImages)>);
    let (lo, hi) = (STENCIL_BASE, STENCIL_BASE + 64);
    let cases: Vec<Case> = vec![
        ("a clear of the aspect", Box::new(|s| s.active.surfaces.get_mut(&BASE).unwrap().stencil_fill = Some(0))),
        ("a writer of unknown extent", Box::new(|s| s.active.surfaces.get_mut(&BASE).unwrap().incomplete = true)),
        ("a skipped writer", Box::new(move |s| s.contents.ledger.homes.put(lo, hi, Home::Unknown(hole::READ_BEFORE_WRITE), 1))),
        ("a voided write", Box::new(move |s| { s.refills.voided.add(lo, hi); })),
        ("a stencil row of an earlier frame", Box::new(|s| { s.contents.stencil_levels.insert(BASE, 1); })),
    ];
    for (what, change) in cases {
        let (mut s, _a) = depth_image(2, |e| e.samples = 4);
        change(&mut s);
        assert!(!held(&s), "{what}");
        s_done(s);
    }
}

#[test]
fn fixlive6d_an_htile_stencil_plane_is_served_for_layers_known_expanded() {
    let (mut s, proof) = store_unrecorded(1, true, true);
    let plane = proof.stencil.unwrap();
    assert!(!plane.is_plain(), "HTILE carries the plane");
    let range = plane.range();
    let a = Arn::new(range.base, range.len as usize);
    // The tile words said nothing yet: unknown, not served (smem 0 reads the clear value and smem 1 and 2 are a compression no source defines).
    assert!(!s.serves_never_held_stencil(&a, TILED_DEPTH));
    s.stencil_meta_read(TILED_DEPTH, (0, 1), false);
    assert!(!s.serves_never_held_stencil(&a, TILED_DEPTH), "smem 0");
    s.stencil_meta_read(TILED_DEPTH, (0, 1), true);
    let (serve, lo, len) = s.stencil_serve_plan(&a, TILED_DEPTH).expect("served: smem 3, uncompressed");
    assert!(matches!(serve, StencilServe::Tiled(_)));
    assert_eq!((lo, len), (range.base, range.len));
    // The read: a buffer write over the plane is the refusal that is served; absorbed alone does not make a tiled plane the image's.
    a.record_device_write(range);
    let e = &s.active.surfaces[&TILED_DEPTH];
    assert_eq!(e.check_stencil_read(&a, e.image, (0, 1), (0, 1)), Err(name::IMAGE_PLANE_BUFFER_WRITE));
    s.active.surfaces.get_mut(&TILED_DEPTH).unwrap().stencil_absorbed = true;
    let e = &s.active.surfaces[&TILED_DEPTH];
    assert_eq!(e.check_stencil_read(&a, e.image, (0, 1), (0, 1)), Err(name::IMAGE_PLANE_BUFFER_WRITE), "a plane HTILE carries is in the image only through the serve");
    s.active.surfaces.get_mut(&TILED_DEPTH).unwrap().stencil_absorbed = false;
    // The serve stamps the copy; the check passes; a newer buffer write is a new refusal.
    let stamp = || crate::gpu::native_frame::issue::arena::write_stamp();
    s.active.surfaces.get_mut(&TILED_DEPTH).unwrap().stencil_served = Some(stamp());
    let e = &s.active.surfaces[&TILED_DEPTH];
    assert!(e.check_stencil_read(&a, e.image, (0, 1), (0, 1)).is_ok());
    a.record_device_write(range);
    let e = &s.active.surfaces[&TILED_DEPTH];
    assert_eq!(e.check_stencil_read(&a, e.image, (0, 1), (0, 1)), Err(name::IMAGE_PLANE_BUFFER_WRITE));
    // A write of memory over the tile words, a DB stencil write and a clear word read all void the copy (the layers are no longer known expanded).
    for what in ["words written", "a DB stencil write", "a clear word", "the tracking forgotten"] {
        s.stencil_meta_read(TILED_DEPTH, (0, 1), true);
        s.active.surfaces.get_mut(&TILED_DEPTH).unwrap().stencil_served = Some(stamp());
        let h = htile(proof, 0);
        match what {
            "words written" => s.stencil_meta_memory_written(h.0, h.1),
            "a DB stencil write" => s.stencil_meta_db_write(TILED_DEPTH, (0, 1)),
            "a clear word" => s.stencil_meta_read(TILED_DEPTH, (0, 1), false),
            _ => s.stencil_meta_forget(Some(TILED_DEPTH)),
        }
        assert_eq!(s.active.surfaces[&TILED_DEPTH].stencil_served, None, "{what}");
        assert!(!s.stencil_expanded(TILED_DEPTH, 0..1), "{what}");
        assert!(!s.serves_never_held_stencil(&a, TILED_DEPTH), "{what}");
    }
    // More than one level, a stencil row, a hole of the save: not served.
    s.stencil_meta_read(TILED_DEPTH, (0, 1), true);
    assert!(s.serves_never_held_stencil(&a, TILED_DEPTH));
    s.active.surfaces.get_mut(&TILED_DEPTH).unwrap().levels = 2;
    assert!(!s.serves_never_held_stencil(&a, TILED_DEPTH), "expansion is kept per layer of a one-level image");
    s.active.surfaces.get_mut(&TILED_DEPTH).unwrap().levels = 1;
    let hole_arena = Arn::new(range.base, range.len as usize).with_save_hole(GuestRange { base: range.base, len: 16 }, "gpu_image_contents");
    assert!(!s.serves_never_held_stencil(&hole_arena, TILED_DEPTH));
    s.contents.ledger.record_levels(TILED_DEPTH, 0, 0, (0, 1));
    assert!(!s.serves_never_held_stencil(&a, TILED_DEPTH), "a stencil row: the plane is the image's");
    s_done(s);
    // Must change nothing: a plain plane keeps its stamp when the tile words change (no layer of it is tracked), and its absorbed rule is as before.
    let (mut s, a) = depth_image(2, |_| {});
    // Another image keeps HTILE tracking active, so the plain DB write reaches the per-image check.
    s.surf_insert(TILED_DEPTH, super::alias_handoff3::depth(1, true, true).0);
    s.stencil_meta_read(TILED_DEPTH, (0, 1), true);
    assert!(s.stencil_expanded(TILED_DEPTH, 0..1));
    s.active.surfaces.get_mut(&BASE).unwrap().stencil_served = Some(stamp());
    s.stencil_meta_db_write(BASE, (0, 1));
    s.stencil_meta_memory_written(STENCIL_BASE, STENCIL_BASE + 8);
    assert!(s.active.surfaces[&BASE].stencil_served.is_some());
    a.record_device_write(GuestRange { base: STENCIL_BASE, len: 8 });
    s.active.surfaces.get_mut(&BASE).unwrap().stencil_served = None;
    s.active.surfaces.get_mut(&BASE).unwrap().stencil_absorbed = true;
    let e = &s.active.surfaces[&BASE];
    assert!(e.check_stencil_read(&a, e.image, (0, 1), (0, 1)).is_ok(), "a plain plane the image holds (absorbed) passes as before");
    s_done(s);
}

#[test]
fn fixlive6d_a_multisampled_stencil_plane_is_served_through_the_r8_scratch_where_the_device_offers_it() {
    let make = |route: bool, edit: &dyn Fn(&mut TransferCaps)| {
        let mut s = NativeImages::new();
        let mut c = caps(route);
        edit(&mut c);
        s.refills.transfer_caps = Some(c);
        s.surf_insert(MS_DEPTH, partner(vk::Format::D32_SFLOAT_S8_UINT, 4));
        s.depth_bindings.stencil_of.insert(MS_STENCIL, MS_DEPTH);
        (s, Arn::new(MS_STENCIL, (stride() * u64::from(MS_LAYERS)) as usize))
    };
    let slice = stride();
    // A made-up device report that offers the route: planned, the plane's range and its layout (one slice a layer, one byte an element).
    let (s, a) = make(true, &|_| {});
    let (serve, lo, len) = s.stencil_serve_plan(&a, MS_DEPTH).expect("a plan");
    assert_eq!((lo, len), (MS_STENCIL, slice * u64::from(MS_LAYERS)));
    match serve {
        StencilServe::Msaa(None, ms) => assert_eq!((ms.frags, ms.elem_log2, ms.slice_size), (4, 0, slice)),
        _ => panic!("a device that offers the route plans the Msaa serve with no refusal"),
    }
    assert!(s.serves_never_held_stencil(&a, MS_DEPTH));
    s_done(s);
    // A device without the copy, and one that lists no scratch count for 4 samples: planned too, refused at the act by stencil_route_of's own name.
    for (what, route, few) in [("no depth-colour copy", false, false), ("no count for 4 samples", true, true)] {
        let (mut s, a) = make(route, &|c| {
            if few {
                c.msaa_route.scratch_storage = Default::default();
                c.msaa_route.scratch_storage[0] = vk::SampleCountFlags::TYPE_2;
            }
        });
        let (serve, ..) = s.stencil_serve_plan(&a, MS_DEPTH).expect("a plan");
        assert!(matches!(serve, StencilServe::Msaa(Some(why), _) if why == name::IMAGE_MSAA_DEPTH), "{what}");
        let (mut sink, mut rec) = (Sink, NoteRecorder::default());
        assert_eq!(s.serve_never_held_stencil(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, MS_DEPTH), Err(name::IMAGE_MSAA_DEPTH), "{what}");
        assert!(rec.0.is_empty(), "{what}: nothing was recorded: {:?}", rec.0);
        assert_eq!(s.active.surfaces[&MS_DEPTH].stencil_served, None, "{what}: nothing is marked");
        s_done(s);
    }
    // Must change nothing: a plane a stencil row names, a hole of the save, an image with no stencil plane, are not planned.
    let (mut s, a) = make(true, &|_| {});
    s.contents.ledger.record_levels(MS_DEPTH, 0, 0, (0, 1));
    assert!(s.stencil_serve_plan(&a, MS_DEPTH).is_none());
    s_done(s);
    let (s, _) = make(true, &|_| {});
    let hole_arena = Arn::new(MS_STENCIL, (slice * u64::from(MS_LAYERS)) as usize).with_save_hole(GuestRange { base: MS_STENCIL, len: 8 }, "gpu_image_contents");
    assert!(s.stencil_serve_plan(&hole_arena, MS_DEPTH).is_none());
    s_done(s);
    let (mut s, a) = make(true, &|_| {});
    s.active.surfaces.get_mut(&MS_DEPTH).unwrap().stencil = None;
    assert!(s.stencil_serve_plan(&a, MS_DEPTH).is_none());
    s_done(s);
    // A depth-only write leaves the plane planned (the per-aspect ledger).
    let (mut s, a) = make(true, &|_| {});
    s.contents.ledger.depth_only_of = Some(MS_DEPTH);
    s.contents.ledger.attempt(MS_DEPTH);
    s.contents.ledger.depth_only_of = None;
    assert!(s.stencil_serve_plan(&a, MS_DEPTH).is_some());
    s_done(s);
}

// ---- (c) image-owned frame-start holes -------------------------------------------------------------------------------------------------------------

fn colour_entry(samples: u32) -> Entry {
    let mut e = entry(BASE, layout_of(27, 56, 512, 512, 3, 2), vk::Format::R8G8B8A8_UNORM, Made::Color, 3, 2);
    e.samples = samples;
    e
}

#[test]
fn fixlive6d_every_frame_start_hole_has_one_owner_per_reader() {
    use HoleOwner::{Cell, Image};
    let cell_all = [Cell, Cell, Cell];
    let image_all = [Image, Image, Image];
    // (name, owner for [Buffer, Texture with the T#'s compression off, Texture with it on]) of a surface of one sample that carried nothing.
    let table: Vec<(&str, [HoleOwner; 3])> = vec![
        (hole::READ_BEFORE_WRITE, cell_all),
        (crate::gpu::native_frame::compute::refusal::DESC_GPU_WRITTEN_LOAD, cell_all),
        (crate::gpu::native_frame::live::name::DESC_BLOCK_GPU_WRITTEN, cell_all),
        (name::IMAGE_TWO_HOMES, cell_all),
        (name::IMAGE_GPU_DETILE_UNAVAILABLE, cell_all),
        (name::TARGET_DCC, [Cell, Cell, Image]),
        (name::TARGET_HTILE, [Cell, Image, Image]),
        ("target_depth", [Cell, Image, Image]),
        (name::TARGET_STENCIL, [Cell, Image, Image]),
        (name::IMAGE_MSAA_DEPTH, [Cell, Image, Image]),
        (name::CARRY_INCOMPLETE, cell_all),
        (name::IMAGE_DEPTH_CLEAR_QUEUE, image_all),
        (name::TARGET_DEPTH_LAYOUT_CHANGED, image_all),
        (name::GPU_IMAGE_SAVED_SPEC_DIFFERS, image_all),
        (hole::IMAGE_CONTENTS_UNPROVEN, image_all),
        (hole::ARENA_GAP, image_all),
        (name::IMAGE_GUEST_LAYOUT_UNKNOWN, image_all),
        ("a_name_nobody_made", image_all),
    ];
    let e = colour_entry(1);
    for (n, owners) in &table {
        for (reader, want) in [Reader::Buffer, TEXTURE_PLAIN, META_TEXTURE].into_iter().zip(owners) {
            assert_eq!(hole_owner(n, reader, &e), *want, "{n} {reader:?}");
        }
    }
    // A multisampled surface's DCC is FMASK's: no held text gives its compressed encoding, so only a buffer reader (no metadata at all) is given the bytes.
    let ms = colour_entry(4);
    assert_eq!(hole_owner(name::TARGET_DCC, Reader::Buffer, &ms), Cell);
    assert_eq!(hole_owner(name::TARGET_DCC, TEXTURE_PLAIN, &ms), Image);
    assert_eq!(hole_owner(name::TARGET_DCC, META_TEXTURE, &ms), Image);
    // The reader of a T#: word 6 bit 21, "Compression Enable" (RDNA2 ISA Table 45, bit 213).
    let mut t = [0u32; 8];
    assert_eq!(Reader::of_tsharp(&t), TEXTURE_PLAIN);
    t[6] = 1 << 21;
    assert_eq!(Reader::of_tsharp(&t), META_TEXTURE);
    t[6] = !(1 << 21);
    assert_eq!(Reader::of_tsharp(&t), TEXTURE_PLAIN, "no other bit is the compression bit");
}

#[test]
fn fixlive6d_a_carried_target_takes_the_owner_of_what_it_carried() {
    use HoleOwner::{Cell, Image};
    let carried = |names: &[&str]| {
        let mut e = colour_entry(1);
        e.carried = names.iter().map(|n| n.to_string()).collect();
        e
    };
    let owners = |names: &[&str]| -> [HoleOwner; 3] {
        let e = carried(names);
        [Reader::Buffer, TEXTURE_PLAIN, META_TEXTURE].map(|r| hole_owner(name::CARRY_INCOMPLETE, r, &e))
    };
    assert_eq!(owners(&[]), [Cell; 3], "carried with no named hole");
    assert_eq!(owners(&[hole::READ_BEFORE_WRITE]), [Cell; 3]);
    assert_eq!(owners(&[hole::READ_BEFORE_WRITE, name::IMAGE_TWO_HOMES]), [Cell; 3]);
    assert_eq!(owners(&[name::TARGET_DCC]), [Cell, Cell, Image]);
    assert_eq!(owners(&[name::TARGET_HTILE]), [Cell, Image, Image]);
    assert_eq!(owners(&[hole::IMAGE_CONTENTS_UNPROVEN]), [Image; 3]);
    assert_eq!(owners(&[hole::READ_BEFORE_WRITE, hole::IMAGE_CONTENTS_UNPROVEN]), [Image; 3], "one hole of the image's decides");
    // The carry of a surface a skipped command of an earlier frame may have written (`create.rs` `carry_dirty`) carries itself: the image's.
    assert_eq!(owners(&[name::CARRY_INCOMPLETE]), [Image; 3]);
    // The surface the touch carried: the names `pending` held, and the names an earlier carry held when `pending` was already the carry.
    let names = |v: &[&str]| v.iter().map(|n| n.to_string()).collect::<Vec<_>>();
    assert_eq!(carried_names(&names(&[hole::READ_BEFORE_WRITE, name::TARGET_DCC]), &[]), names(&[hole::READ_BEFORE_WRITE, name::TARGET_DCC]));
    assert_eq!(carried_names(&names(&[name::CARRY_INCOMPLETE]), &names(&[name::TARGET_DCC])), names(&[name::TARGET_DCC]));
    assert_eq!(carried_names(&names(&[name::TARGET_HTILE, name::CARRY_INCOMPLETE]), &names(&[name::TARGET_HTILE, name::TARGET_DCC])), names(&[name::TARGET_HTILE, name::TARGET_DCC]));
    assert_eq!(carried_names(&[], &names(&[name::TARGET_DCC])), Vec::<String>::new(), "a carry nothing pends is no carry: the old names are not kept");
    assert_eq!(carried_names(&[], &[]), Vec::<String>::new());
    // The asked surface: a target carried with no hole is asked like a target with none; one carried over an image's hole is not.
    let target = |names: &[&str]| {
        let layout = layout_of(27, 56, 512, 512, 3, 2);
        let ss = layout.slice_size;
        let mut s = NativeImages::new();
        let mut e = entry(BASE, layout, vk::Format::R8G8B8A8_UNORM, Made::Color, 3, 2);
        e.filled = (0, 0);
        e.pending = vec![name::CARRY_INCOMPLETE.to_string()];
        e.carried = names.iter().map(|n| n.to_string()).collect();
        s.surf_insert(BASE, e);
        (s, Arn::new(BASE, 4 * ss as usize))
    };
    for (names, asked) in [(&[][..], true), (&[hole::READ_BEFORE_WRITE][..], true), (&[hole::IMAGE_CONTENTS_UNPROVEN][..], false), (&[name::CARRY_INCOMPLETE][..], false)] {
        let (s, a) = target(names);
        assert_eq!(s.never_held_mask(BASE, &s.active.surfaces[&BASE], META_TEXTURE), if asked { 0b110 } else { 0 }, "{names:?}");
        assert_eq!(s.never_held_cells(&a, BASE, (1, 2), (0, 2), META_TEXTURE).is_some(), asked, "{names:?}");
        s_done(s);
    }
}

#[test]
fn fixlive6d_a_compressed_surface_is_asked_by_a_reader_that_takes_no_metadata() {
    let store = |made: Made, format: vk::Format, shape: &dyn Fn(&mut Entry)| {
        let layout = layout_of(27, 56, 512, 512, 3, 2);
        let ss = layout.slice_size;
        let mut s = NativeImages::new();
        let mut e = entry(BASE, layout, format, made, 3, 2);
        e.filled = (0, 0);
        shape(&mut e);
        s.surf_insert(BASE, e);
        (s, Arn::new(BASE, 4 * ss as usize))
    };
    let mask = |s: &NativeImages, r: Reader| s.never_held_mask(BASE, &s.active.surfaces[&BASE], r);
    // A DCC colour target whose frame-start hole is target_dcc: a buffer reader and a T# that does not enable compression read the data bytes as stored.
    let (s, a) = store(Made::Color, vk::Format::R8G8B8A8_UNORM, &|e| {
        e.dcc = true;
        e.pending = vec![name::TARGET_DCC.to_string()];
    });
    assert_eq!(mask(&s, Reader::Buffer), 0b110);
    assert_eq!(mask(&s, TEXTURE_PLAIN), 0b110);
    assert_eq!(mask(&s, META_TEXTURE), 0, "the T# enables compression: the TA decompresses by the keys, which the plain refill does not model");
    assert!(s.serves_never_held(BASE, (1, 2), (0, 1), TEXTURE_PLAIN) && !s.serves_never_held(BASE, (1, 2), (0, 1), META_TEXTURE));
    assert!(s.never_held_cells(&a, BASE, (1, 2), (0, 2), TEXTURE_PLAIN).is_some() && s.never_held_cells(&a, BASE, (1, 2), (0, 2), META_TEXTURE).is_none());
    s_done(s);
    // A written level is not never held for any reader (the row says an image wrote it).
    let (mut s, _a) = store(Made::Color, vk::Format::R8G8B8A8_UNORM, &|e| {
        e.dcc = true;
        e.pending = vec![name::TARGET_DCC.to_string()];
    });
    s.contents.ledger.record_levels(BASE, 1, 1, (0, 2));
    assert_eq!((mask(&s, Reader::Buffer), mask(&s, TEXTURE_PLAIN)), (0b100, 0b100));
    s_done(s);
    // Must change nothing: a multisampled DCC target (FMASK) is not asked by a texture reader; a hole of the image's keeps its answer for every reader.
    let (s, _a) = store(Made::Color, vk::Format::R8G8B8A8_UNORM, &|e| {
        e.dcc = true;
        e.samples = 4;
        e.pending = vec![name::TARGET_DCC.to_string()];
    });
    assert_eq!((mask(&s, Reader::Buffer), mask(&s, TEXTURE_PLAIN), mask(&s, META_TEXTURE)), (0b110, 0, 0));
    s_done(s);
    let (s, _a) = store(Made::Color, vk::Format::R8G8B8A8_UNORM, &|e| {
        e.dcc = true;
        e.pending = vec![name::TARGET_DCC.to_string(), hole::IMAGE_CONTENTS_UNPROVEN.to_string()];
    });
    assert_eq!((mask(&s, Reader::Buffer), mask(&s, TEXTURE_PLAIN)), (0, 0));
    s_done(s);
    // An incomplete surface (a writer of unknown extent may have reached it) is asked by no reader.
    let (s, _a) = store(Made::Color, vk::Format::R8G8B8A8_UNORM, &|e| {
        e.dcc = true;
        e.incomplete = true;
        e.pending = vec![name::TARGET_DCC.to_string()];
    });
    assert_eq!((mask(&s, Reader::Buffer), mask(&s, TEXTURE_PLAIN)), (0, 0));
    s_done(s);
    // A depth image with HTILE (frame-start holes target_depth and target_htile): a buffer reader's levels are the arena's, a texture reader keeps the
    // refusal (a depth plane has no per-level view check, and the T# reads HTILE).
    let (s, _a) = store(Made::Depth, vk::Format::D32_SFLOAT, &|e| {
        e.metadata = true;
        e.pending = vec!["target_depth".to_string(), name::TARGET_HTILE.to_string()];
    });
    assert_eq!((mask(&s, Reader::Buffer), mask(&s, TEXTURE_PLAIN), mask(&s, META_TEXTURE)), (0b110, 0, 0));
    s_done(s);
    // A compressed texture (Made::Texture, no frame-start holes): a buffer reader is given the memory's bytes too; a T# reader asks as before.
    let (s, _a) = store(Made::Texture, vk::Format::R8G8B8A8_UNORM, &|e| e.dcc = true);
    assert_eq!((mask(&s, Reader::Buffer), mask(&s, TEXTURE_PLAIN), mask(&s, META_TEXTURE)), (0b110, 0b110, 0));
    s_done(s);
}

/// Fixlist L13c (unit N20-DC2): the slot stencil serve's route for a plane HTILE carries. Strict (`carry` false) keeps the never-held rule exactly: only layers known
/// expanded are served. Under carry a one-level plane whose tile words are not known expanded is served too (the memory's bytes as they are; the engine decodes no
/// HTILE, so the serve counts `carry_contents_compressed`); more than one level, a save hole and a plane with no stencil keep no route.
#[test]
fn n20dc2_a_tiled_stencil_plane_not_known_expanded_has_a_route_under_carry_only() {
    let (mut s, proof) = store_unrecorded(1, true, true);
    let range = proof.stencil.unwrap().range();
    let a = Arn::new(range.base, range.len as usize);
    assert!(s.stencil_route_plan(&a, TILED_DEPTH, false).is_none(), "strict: not known expanded");
    s.stencil_meta_read(TILED_DEPTH, (0, 1), false);
    assert!(s.stencil_route_plan(&a, TILED_DEPTH, false).is_none(), "strict: smem 0");
    assert!(matches!(s.stencil_route_plan(&a, TILED_DEPTH, true), Some((StencilServe::Tiled(_), _, _))), "carry: the memory as it is");
    s.stencil_meta_read(TILED_DEPTH, (0, 1), true);
    assert!(matches!(s.stencil_route_plan(&a, TILED_DEPTH, false), Some((StencilServe::Tiled(_), _, _))), "known expanded: both");
    assert!(matches!(s.stencil_route_plan(&a, TILED_DEPTH, true), Some((StencilServe::Tiled(_), _, _))));
    // Must change nothing: more levels than one and a save hole keep no route, carry or not.
    s.active.surfaces.get_mut(&TILED_DEPTH).unwrap().levels = 2;
    assert!(s.stencil_route_plan(&a, TILED_DEPTH, true).is_none());
    s.active.surfaces.get_mut(&TILED_DEPTH).unwrap().levels = 1;
    let hole_arena = Arn::new(range.base, range.len as usize).with_save_hole(GuestRange { base: range.base, len: 16 }, "gpu_image_contents");
    assert!(s.stencil_route_plan(&hole_arena, TILED_DEPTH, true).is_none());
    s_done(s);
}
