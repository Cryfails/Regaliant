//! fixlive6: a level of a held image that nothing ever wrote into it is the arena's (`images/heldlevels.rs`), and a view check names only the
//! levels a fetch reaches. The words are the live title window's: a 1280x720 chain of 11 levels is built here as a 256x256 chain of 9 (the
//! rules are about the level fields, not the size); the cells' bytes come from the refill's own reach rule over an RGBA8 layout whose levels
//! lie in blocks of their own.

use super::*;
use super::refill::{Arn, entry, layout_of};
use crate::gpu::native_frame::images::refill as owed;

const BASE: u64 = 0x10_0000;

/// A store holding one colour texture at `base` (RGBA8, mode 27, 512x512, 3 levels, 2 layers) whose creating T# filled `filled`, and an arena over it.
fn store(filled: (u32, u32)) -> (NativeImages, Arn) {
    let layout = layout_of(27, 56, 512, 512, 3, 2);
    let ss = layout.slice_size;
    let mut s = NativeImages::new();
    let mut e = entry(BASE, layout, vk::Format::R8G8B8A8_UNORM, Made::Texture, 3, 2);
    e.filled = filled;
    s.surf_insert(BASE, e);
    (s, Arn::new(BASE, 4 * ss as usize))
}

fn done(mut s: NativeImages) {
    s.active.surfaces.clear();
}

fn range(a: u64, b: u64) -> GuestRange {
    GuestRange { base: a, len: b - a }
}

/// The guest bytes of one cell.
fn span(s: &NativeImages, level: u32, layer: u32) -> (u64, u64) {
    match s.active.surfaces[&BASE].reach(Some((level, level, (layer, 1)))) {
        Reach::Spans(v) if v.len() == 1 => v[0],
        other => panic!("a cell gives one span, not {other:?}"),
    }
}

fn entry_of(s: &NativeImages) -> &Entry {
    &s.active.surfaces[&BASE]
}

const WIDE: [u32; 4] = [0x0800_7492, 0x00ff_f000, 0x0af0_0000, 0x4000_0000];

#[test]
fn fixlive6_reach_sample_lz_checks_level_0_only() {
    // A T# of 9 levels viewed whole (BASE_LEVEL 0, LAST_LEVEL 8); the image holds level 0 only (what the creating view filled).
    let t = Tsharp::decode(&view_tsharp(9, 0, 8, 1));
    let words = |_: usize| Some(WIDE);
    let none = |_: u32| false;
    let lz = ImageUses { sample: true, reach: reach_of_fetches(&[Fetch::SampleLz(0)], words), ..Default::default() };
    let wide = ImageUses { sample: true, reach: reach_of_fetches(&[Fetch::Sample(0)], words), ..Default::default() };
    // `image_sample_lz` through a sampler with no bias: LOD 0, the base level. The pass that binds the whole chain and reads one level is no
    // longer refused for the levels it never reads.
    let (lo, hi) = read_levels(&t, lz, false);
    assert_eq!((lo, hi), (0, 0));
    assert_eq!(view_levels_check((0, 0), lo, hi, false, true, none, none), None);
    // Must change nothing: a sample whose LOD the sampler leaves free (MAX_LOD 15.99) reaches the whole view and is refused as it was.
    let (lo, hi) = read_levels(&t, wide, false);
    assert_eq!((lo, hi), (0, 8));
    assert_eq!(view_levels_check((0, 0), lo, hi, false, true, none, none), Some(name::TEXTURE_VIEW_UNFILLED));
    // A reach that is not known keeps the whole view, and a storage view that reads is its base level only.
    assert_eq!(read_levels(&t, ImageUses { sample: true, ..Default::default() }, false), (0, 8));
    assert_eq!(read_levels(&t, wide, true), (0, 0));
    // A view from level 2: the reach counts from the view's base level.
    let t2 = Tsharp::decode(&view_tsharp(9, 2, 8, 1));
    assert_eq!(read_levels(&t2, lz, false), (2, 2));
    assert_eq!(read_levels(&t2, wide, false), (2, 8));
}

#[test]
fn fixlive6_plain_load_reaches_base_level() {
    use envelope::fetch_of;
    // RDNA2 ISA, MIMG opcode table: IMAGE_LOAD, _PCK and _PCK_SGN read the largest miplevel of the view; only the `_mip` forms take a level.
    for n in ["image_load", "image_load_pck", "image_load_pck_sgn"] {
        assert_eq!(fetch_of(n, None), Some(Fetch::Base), "{n}");
    }
    for n in ["image_load_mip", "image_load_mip_pck", "image_load_mip_pck_sgn", "image_atomic_add", "image_store", "image_store_mip", "image_unknown"] {
        assert_eq!(fetch_of(n, None), Some(Fetch::Whole), "{n}");
    }
    // Nothing changes for the others.
    assert_eq!((fetch_of("image_get_resinfo", None), fetch_of("image_get_lod", Some(0))), (None, None));
    assert_eq!(fetch_of("image_sample", Some(3)), Some(Fetch::Sample(3)));
    assert_eq!(fetch_of("image_sample_lz", Some(3)), Some(Fetch::SampleLz(3)));
    assert_eq!(fetch_of("image_sample_c_lz", Some(3)), Some(Fetch::SampleLz(3)));
    assert_eq!(fetch_of("image_sample", None), Some(Fetch::Whole));
    assert_eq!(fetch_of("image_gather4_lz", Some(1)), Some(Fetch::Gather));
    // The base level of the view; a view minimum LOD adds the level it names (Vulkan does not say whether it raises a fetch, so both are kept);
    // mixed with a whole-view use it is the whole view.
    let none = |_: usize| None;
    let base = reach_of_fetches(&[Fetch::Base], none);
    assert_eq!(base.levels(0, 8, 0), (0, 0));
    assert_eq!(base.levels(2, 8, 0), (2, 2));
    assert_eq!(base.levels(2, 8, 5 * 256), (2, 5));
    assert_eq!(reach_of_fetches(&[Fetch::Base, Fetch::Whole], none).levels(0, 8, 0), (0, 8));
    assert_eq!(reach_of_fetches(&[Fetch::Base, Fetch::Gather], none).levels(1, 8, 0), (1, 1));
}

#[test]
fn fixlive6_never_held_level_is_not_filled_not_written_never() {
    let (mut s, _a) = store((0, 0));
    assert!(!s.level_never_held(BASE, entry_of(&s), 0, META_TEXTURE), "the creating view filled it");
    assert!(s.level_never_held(BASE, entry_of(&s), 1, META_TEXTURE));
    assert!(s.level_never_held(BASE, entry_of(&s), 2, META_TEXTURE));
    assert!(!s.level_never_held(BASE, entry_of(&s), 3, META_TEXTURE), "past the chain");
    assert_eq!(s.never_held_mask(BASE, entry_of(&s), META_TEXTURE), 0b110);
    // A writer of this frame, recorded or refused, takes the level out.
    s.contents.ledger.refuse_levels(BASE, 1, 1, (0, 2));
    assert_eq!(s.never_held_mask(BASE, entry_of(&s), META_TEXTURE), 0b100);
    s.contents.ledger.record_levels(BASE, 2, 2, (0, 2));
    assert_eq!(s.never_held_mask(BASE, entry_of(&s), META_TEXTURE), 0);
    // The frame's rows expire at the frame's end, the levels they named stay written (the book).
    s.fold_written_levels();
    s.contents.ledger = Default::default();
    assert_eq!(s.never_held_mask(BASE, entry_of(&s), META_TEXTURE), 0);
    assert_eq!(s.contents.written_levels.get(&BASE), Some(&0b110));
    // The book is added to only while a surface holds the base: a surface made fresh over the memory starts a new book.
    s.active.surfaces.remove(&BASE);
    s.fold_written_levels();
    assert!(s.contents.written_levels.is_empty());
    done(s);
}

#[test]
fn fixlive6_a_surface_the_engine_cannot_vouch_for_is_never_asked() {
    // (The other kinds, a volume, a multisampled image, a target, a depth image, a stencil plane and a sparse image, are asked since fixlive6b:
    // `tests/fixlive6b.rs`.)
    let names = ["dcc", "metadata", "incomplete"];
    for (i, what) in names.into_iter().enumerate() {
        let (mut s, a) = store((0, 0));
        let e = s.active.surfaces.get_mut(&BASE).unwrap();
        match i {
            0 => e.dcc = true,
            1 => e.metadata = true,
            _ => e.incomplete = true,
        }
        assert_eq!(s.never_held_mask(BASE, entry_of(&s), META_TEXTURE), 0, "{what}");
        assert!(s.never_held_cells(&a, BASE, (0, 2), (0, 2), META_TEXTURE).is_none(), "{what}");
        assert!(!s.serves_never_held(BASE, (1, 2), (0, 2), META_TEXTURE), "{what}");
        done(s);
    }
}

#[test]
fn fixlive6_the_view_is_served_only_when_every_unproven_level_is_never_held() {
    let (mut s, a) = store((0, 0));
    assert!(s.serves_never_held(BASE, (0, 2), (0, 2), META_TEXTURE));
    assert!(s.serves_never_held(BASE, (1, 1), (0, 2), META_TEXTURE));
    assert!(!s.serves_never_held(BASE, (0, 0), (0, 2), META_TEXTURE), "nothing of level 0 is never held");
    // A level a recorded write covered is proven: the view serves the one that is left.
    s.contents.ledger.record_levels(BASE, 1, 1, (0, 2));
    assert!(s.serves_never_held(BASE, (0, 2), (0, 2), META_TEXTURE));
    assert!(!s.serves_never_held(BASE, (1, 1), (0, 2), META_TEXTURE));
    assert_eq!(s.never_held_cells(&a, BASE, (0, 2), (0, 2), META_TEXTURE), Some(vec![(2, 0), (2, 1)]));
    // A level a refused writer would have written is written: read_before_write keeps its root, nothing is served.
    s.contents.ledger.refuse_levels(BASE, 2, 2, (0, 2));
    assert!(!s.serves_never_held(BASE, (0, 2), (0, 2), META_TEXTURE));
    assert!(!s.serves_never_held(BASE, (2, 2), (0, 2), META_TEXTURE));
    assert_eq!(view_levels_check((0, 0), 2, 2, false, true, |l| s.contents.ledger.level_recorded(BASE, l, (0, 2)), |l| s.contents.ledger.refused.contains(&(BASE, l, 0))), Some(hole::READ_BEFORE_WRITE));
    done(s);
}

#[test]
fn fixlive6_never_held_level_is_served_from_the_arena() {
    let (mut s, a) = store((0, 0));
    s.refills.transfer_caps = Some(TransferCaps::default());
    // The pass reaches levels 1 and 2 of both layers: four cells, nothing written them.
    let cells = s.never_held_cells(&a, BASE, (1, 2), (0, 2), META_TEXTURE).expect("the arena's cells");
    assert_eq!(cells, vec![(1, 0), (1, 1), (2, 0), (2, 1)]);
    assert!(s.refills.refill.record(BASE).is_none());
    let added = s.owe_never_held(BASE, cells.clone());
    assert_eq!(added, cells);
    // The plan is one CPU cell per layer and level (no GPU write touched the memory), the window the level's own bytes.
    let plan = s.refill_plan(&a, BASE, (1, 2), (0, 2), TransferCaps::default(), &|| true).unwrap().expect("a plan");
    assert!(plan.sync.is_empty());
    assert_eq!(plan.cells.len(), 4);
    for c in &plan.cells {
        let (lo, hi) = span(&s, c.level, c.layer);
        let layer_base = BASE + u64::from(c.layer) * entry_of(&s).slice.unwrap();
        assert_eq!((c.route, c.window), (owed::Route::Cpu, (lo - layer_base, hi - layer_base)), "{c:?}");
    }
    // Level 0, which the creating view filled, owes nothing; a second owing of the same cells adds none.
    assert!(s.refill_plan(&a, BASE, (0, 0), (0, 2), TransferCaps::default(), &|| true).unwrap().is_none());
    assert!(s.owe_never_held(BASE, cells).is_empty());
    done(s);
}

#[test]
fn fixlive6_gpu_written_level_routes_device_and_a_device_without_detile_refuses_by_name() {
    let (mut s, a) = store((0, 0));
    s.refills.transfer_caps = Some(TransferCaps::default());
    // A recorded command wrote the memory of level 1, layer 0 (a buffer write): the arena's device copy holds it.
    let (lo, hi) = span(&s, 1, 0);
    a.record_device_write(range(lo, hi));
    let cells = s.never_held_cells(&a, BASE, (1, 2), (0, 2), META_TEXTURE).expect("cells");
    s.owe_never_held(BASE, cells);
    let routes = |s: &NativeImages, detile: bool| s.refill_plan(&a, BASE, (1, 2), (0, 2), TransferCaps::default(), &move || detile);
    let plan = routes(&s, true).unwrap().expect("plan");
    let by: Vec<_> = plan.cells.iter().map(|c| ((c.level, c.layer), c.route)).collect();
    assert_eq!(by, vec![((1, 0), owed::Route::Device), ((2, 0), owed::Route::Cpu), ((1, 1), owed::Route::Cpu), ((2, 1), owed::Route::Cpu)]);
    // A device report without the detile kernel: the GPU-written cell is refused by the refill's own name; the CPU-written cells are served.
    assert_eq!(routes(&s, false).unwrap_err(), name::IMAGE_GPU_DETILE_UNAVAILABLE);
    assert_eq!(s.refill_plan(&a, BASE, (2, 2), (0, 2), TransferCaps::default(), &|| false).unwrap().expect("plan").cells.len(), 2);
    done(s);
}

#[test]
fn fixlive6_an_arena_that_cannot_vouch_for_the_bytes_serves_nothing() {
    // A hole of the save over the level, memory the arena does not hold, a write a skipped command made after the recorded one.
    let (s, a) = store((0, 0));
    let (lo, hi) = span(&s, 1, 0);
    let held = a.with_save_hole(range(lo, hi), "image_contents");
    assert!(s.never_held_cells(&held, BASE, (1, 1), (0, 2), META_TEXTURE).is_none());
    assert!(s.never_held_cells(&held, BASE, (2, 2), (0, 2), META_TEXTURE).is_some(), "the other level is the arena's");
    // The save's hole at the base itself.
    let (s2, a2) = store((0, 0));
    let held2 = a2.with_save_hole(range(BASE, BASE + 1), "target_dcc");
    assert!(s2.never_held_cells(&held2, BASE, (1, 2), (0, 2), META_TEXTURE).is_none());
    // A skipped command wrote the memory after a recorded write (`refills.voided`).
    let (mut s3, a3) = store((0, 0));
    let (lo3, hi3) = span(&s3, 1, 1);
    s3.refills.voided.add(lo3, hi3);
    assert!(s3.never_held_cells(&a3, BASE, (1, 1), (0, 2), META_TEXTURE).is_none());
    assert!(s3.never_held_cells(&a3, BASE, (1, 1), (0, 1), META_TEXTURE).is_some(), "layer 0 of the level is not over the voided bytes");
    done(s);
    done(s2);
    done(s3);
}

#[test]
fn fixlive6_written_level_keeps_its_refusal() {
    // Level 1 was written once (the book) and its cover was not carried: texture_view_unfilled stays, nothing is served.
    let (mut s, a) = store((0, 0));
    s.contents.ledger.record_levels(BASE, 1, 1, (0, 2));
    s.fold_written_levels();
    s.contents.ledger = Default::default();
    assert!(!s.serves_never_held(BASE, (0, 2), (0, 2), META_TEXTURE));
    assert!(s.never_held_cells(&a, BASE, (1, 2), (0, 2), META_TEXTURE).is_none());
    assert_eq!(view_levels_check((0, 0), 1, 1, false, true, |_| false, |_| false), Some(name::TEXTURE_VIEW_UNFILLED));
    done(s);
}

#[test]
fn fixlive6_sync_skips_never_held_levels() {
    // Level 0 filled and recorded, levels 1 and 2 never held: the layer is the image's, the sync has no refusal for the levels it does not hold.
    let (mut s, a) = store((0, 0));
    let ss = entry_of(&s).slice.unwrap();
    s.active.surfaces.get_mut(&BASE).unwrap().native_made = true;
    s.contents.ledger.record_levels(BASE, 0, 0, (0, 2));
    let layer0 = range(BASE, BASE + ss);
    assert_eq!(s.guest_sync_refusal_of(&a, layer0), None);
    // The same layer with level 1 held and unproven (a refused writer): today's refusal, in today's order.
    s.contents.ledger.refuse_levels(BASE, 1, 1, (0, 2));
    assert_eq!(s.guest_sync_refusal_of(&a, layer0), Some(hole::READ_BEFORE_WRITE));
    // A layer with no level the image holds is the arena's: nothing is refused and nothing is owed.
    let (mut s2, a2) = store((1, 0));
    s2.active.surfaces.get_mut(&BASE).unwrap().native_made = true;
    assert_eq!(s2.never_held_mask(BASE, entry_of(&s2), META_TEXTURE), 0b111);
    assert_eq!(s2.guest_sync_refusal_of(&a2, layer0), None);
    assert!(!s2.guest_sync_owed_of(&a2, layer0));
    // A whole chain nothing of which is never held: today's answer (level 1 and 2 unproven, filled by nothing).
    let (mut s3, a3) = store((0, 0));
    s3.active.surfaces.get_mut(&BASE).unwrap().native_made = true;
    s3.contents.ledger.record_levels(BASE, 0, 0, (0, 2));
    s3.contents.ledger.refuse_levels(BASE, 1, 2, (0, 2));
    assert!(s3.guest_sync_refusal_of(&a3, layer0).is_some());
    done(s);
    done(s2);
    done(s3);
}

#[test]
fn fixlive6_runs_without_the_levels_left_out() {
    use super::super::refill::heldlevels::runs_without;
    assert_eq!(runs_without(0, 4, |_| false), vec![(0, 4)]);
    assert_eq!(runs_without(0, 4, |l| l == 2), vec![(0, 1), (3, 4)]);
    assert_eq!(runs_without(0, 4, |l| l % 2 == 1), vec![(0, 0), (2, 2), (4, 4)]);
    assert_eq!(runs_without(1, 2, |_| true), Vec::<(u32, u32)>::new());
    assert_eq!(runs_without(3, 1, |_| false), Vec::<(u32, u32)>::new());
}

#[test]
fn fixlive6_nothing_changes_for_a_whole_chain() {
    // An image whose creating view filled every level: no level is never held, no cell is owed, the sync is asked as it was.
    let (mut s, a) = store((0, 2));
    s.active.surfaces.get_mut(&BASE).unwrap().native_made = true;
    assert_eq!(s.never_held_mask(BASE, entry_of(&s), META_TEXTURE), 0);
    assert!(!s.serves_never_held(BASE, (0, 2), (0, 2), META_TEXTURE));
    assert!(s.never_held_cells(&a, BASE, (0, 2), (0, 2), META_TEXTURE).is_none());
    assert!(s.refill_plan(&a, BASE, (0, 2), (0, 2), TransferCaps::default(), &|| true).unwrap().is_none());
    assert!(s.refills.refill.is_idle());
    done(s);
}

#[test]
fn fixlive6_pyramid_chain_follow_on() {
    // Two passes over a chain: the first reads level 0 and stores level 1, the second reads level 1.
    let check = |s: &NativeImages, l: u32| view_levels_check(entry_of(s).filled, l, l, false, true, |lv| s.contents.ledger.level_recorded(BASE, lv, (0, 2)), |lv| s.contents.ledger.refused.contains(&(BASE, lv, 0)));
    let (mut s, _a) = store((0, 0));
    // Before the first pass stored it, level 1 is unproven (texture_view_unfilled) and is the arena's.
    assert_eq!(check(&s, 1), Some(name::TEXTURE_VIEW_UNFILLED));
    assert!(s.serves_never_held(BASE, (1, 1), (0, 2), META_TEXTURE));
    // The first pass ran and recorded its store: the second pass's read of level 1 needs nothing.
    s.contents.ledger.record_levels(BASE, 1, 1, (0, 2));
    assert_eq!(check(&s, 1), None);
    assert!(!s.serves_never_held(BASE, (1, 1), (0, 2), META_TEXTURE));
    // The first pass was refused instead: the second pass names read_before_write, and nothing is served over the refused writer.
    let (mut r, ra) = store((0, 0));
    r.contents.ledger.refuse_levels(BASE, 1, 1, (0, 2));
    assert_eq!(check(&r, 1), Some(hole::READ_BEFORE_WRITE));
    assert!(!r.serves_never_held(BASE, (1, 1), (0, 2), META_TEXTURE));
    assert!(r.never_held_cells(&ra, BASE, (1, 1), (0, 2), META_TEXTURE).is_none());
    done(s);
    done(r);
}
