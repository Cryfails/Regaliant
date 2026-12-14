//! Held live images against the events that rewrite their memory (`streamnote`, `images/fresh.rs`; rows L1-ex3-0077, L1-ex3-0081,
//! L1-ex1-0141, L1-im2-0057). No device: the surfaces carry fake handles, and a test never lets the store free one (the free is the
//! device's, behind `RetireGate`; these tests prove what is retired, when, and that the gate holds it).
//!
//! Vulkan spec, `vkDestroyImage` valid usage: "All submitted commands that refer to image, either directly or via a VkImageView,
//! must have completed execution". The gate in these tests is the engine's own rule (`imagelife::ImageLife::all_passed`: each queue's
//! last use of the image against that queue's done value).
//! Vulkan spec, `VK_EXT_external_memory_host`: memory imported from a host pointer is valid for the lifetime of the import, so the
//! GPU reads the game's bytes in place; only an image the engine made from them holds a copy.
//! RDNA2 ISA ch. 8 (texture resources): the GPU reads texel memory when the instruction executes, so a later read sees a CPU rewrite
//! unless the engine made a copy of it.

use super::*;
use ash::vk::Handle;
use crate::gpu::native_frame::copyfresh::{Event, Freshness};
use crate::gpu::native_frame::detile::{GAME_PIPES, SurfaceDesc};
use crate::gpu::native_frame::imagelife::ImageLife;
use crate::gpu::native_frame::issue::seam::{RetireGate, Use};
use crate::gpu::native_frame::streamnote::{chunk_done_into, Cursor};
use crate::gpu::native_frame::submit::MAX_QUEUES;

mod map_events;
mod stream_publish;

const A: u64 = 0x10_0000;
const B: u64 = 0x20_0000;
const C: u64 = 0x30_0000;

fn table() -> &'static Freshness {
    Box::leak(Box::new(Freshness::new()))
}

fn layout() -> NativeLayout {
    NativeLayout::new_evidence(&SurfaceDesc { sw_mode: 27, format: 56, width: 64, height: 64, levels: 1, slices: 1, linear_pitch: None }, GAME_PIPES).expect("layout")
}

/// A texture surface at `base` over its layout's bytes (one layer), with a fake image handle `raw`.
fn entry(base: u64, raw: u64) -> Entry {
    let l = layout();
    let ss = l.slice_size;
    Entry {
        cube_ok: false,
        view2d_ok: false,
        device_value: Vec::new(),
        dense: None,
        srgb_pair: None,
        image: vk::Image::from_raw(raw),
        memory: vk::DeviceMemory::null(),
        format: vk::Format::R8G8B8A8_UNORM,
        width: 64,
        height: 64,
        levels: 1,
        layers: 1,
        sw_mode: l.sw,
        depth: 1,
        volume: false,
        aspect: vk::ImageAspectFlags::COLOR,
        made: Made::Texture,
        views: HashMap::new(),
        last: None,
        bound_writer: None,
        pending: Vec::new(),
        deferred: Vec::new(),
        filled: (0, 0),
        metadata: false,
        dcc: false,
        samples: 1,
        msaa_storage: false,
        msaa_attach: false,
        feedback: Feedback::No,
        locations: false,
        sparse: None,
        touched: 0,
        native_made: false,
        created_holes: false,
        alias_holes: Default::default(),
        prior_shape_wrote: false,
        stale: false,
        incomplete: false,
        saved_gpu: false,
        range: Some((base, ss)),
        slice: Some(ss),
        slice_extent: None,
        stencil: None,
        layout: Ok(l),
        stencil_hole: false,
        stencil_fill: None,
        stencil_absorbed: false,
        carried: Vec::new(),
        stencil_served: None,
        stencil_tiled: false,
        stencil_sw_mode: 0,
        depth_layout: None,
        depth_contents: None,
    }
}

fn size() -> u64 {
    layout().slice_size
}

/// A live store over `t`, with the surfaces `(base, raw)` made the way a use makes them (stamp first, then the surface).
fn store(t: &'static Freshness, made: &[(u64, u64)]) -> NativeImages {
    let mut s = NativeImages::new();
    // The title's stream-chunk source is installed (a store whose source is absent is `store_without_source`).
    s.freshness.fresh = Cursor::over(t).with_source(|| true);
    s.retirement.live_retire = true;
    s.retirement.life = Some(Arc::new(ImageLife::new()));
    for &(base, raw) in made {
        s.fresh_use(base);
        s.surf_insert(base, entry(base, raw));
    }
    s
}

/// The test never lets the store free a fake image.
fn finish(mut s: NativeImages) {
    s.active.surfaces.clear();
    s.contents.parked.clear();
    s.retirement.doomed.clear();
    s.retirement.graveyard.clear();
}

/// What the live engine's `RetireGate` is made of, without the engine: each queue's last use against its done value.
struct Gate<'a> {
    life: &'a ImageLife,
    done: &'a dyn Fn(usize) -> u64,
}

impl RetireGate for Gate<'_> {
    fn passed(&self, image: vk::Image) -> bool {
        ImageLife::all_passed(&self.life.last_of(image), self.done)
    }
    fn forget(&self, image: vk::Image) {
        self.life.retire(image);
    }
}

struct Never;

impl RetireGate for Never {
    fn passed(&self, _: vk::Image) -> bool {
        false
    }
    fn forget(&self, _: vk::Image) {}
}

fn held(s: &NativeImages, base: u64) -> bool {
    s.active.surfaces.contains_key(&base)
}

fn image_of(s: &NativeImages, base: u64) -> Option<u64> {
    s.active.surfaces.get(&base).map(|e| e.image.as_raw())
}

// ---- L1-ex1-0141: the reuse of a held copy tests the stamp ----

#[test]
fn a_held_copy_whose_range_took_an_event_is_made_again_at_its_next_use_and_one_without_an_event_is_reused() {
    let t = table();
    let mut s = store(t, &[(A, 0x11), (B, 0x22)]);
    // An event over A only (the title's streaming chunk code finished a chunk there).
    chunk_done_into(t, A + 0x40, 0x100);
    s.fresh_use(B);
    assert_eq!(image_of(&s, B), Some(0x22), "no event over B: the copy is reused as it is");
    s.fresh_use(A);
    assert!(!held(&s, A), "an event over A after its stamp: it is retired and the use makes it again from the current bytes");
    assert_eq!(s.retirement.doomed.len(), 1, "the old image waits for the queues (never freed here)");
    assert_eq!(s.retirement.doomed[0].0.image, vk::Image::from_raw(0x11));
    // The use then makes the image again: the new surface carries a stamp taken before its bytes were read.
    s.surf_insert(A, entry(A, 0x33));
    s.fresh_use(A);
    assert_eq!(image_of(&s, A), Some(0x33), "the made-again copy is not retired again by the event it was made after");
    assert_eq!(s.fresh_flip().0, 0, "nor at the flip");
    assert_eq!(image_of(&s, A), Some(0x33));
    finish(s);
}

#[test]
fn an_event_between_the_stamp_and_the_copy_makes_the_copy_stale_and_one_before_the_stamp_does_not() {
    let t = table();
    chunk_done_into(t, A, 0x100);
    let mut s = NativeImages::new();
    s.freshness.fresh = Cursor::over(t);
    s.retirement.live_retire = true;
    s.retirement.life = Some(Arc::new(ImageLife::new()));
    // The stamp is taken before the bytes are read (the use finds no surface); the chunk completes while the copy is made.
    s.fresh_use(A);
    chunk_done_into(t, A + 8, 8);
    s.surf_insert(A, entry(A, 0x11));
    s.fresh_use(A);
    assert!(!held(&s, A), "the event came after the stamp: stale, never fresh");
    // The first event (before the stamp) never named it.
    s.fresh_use(A);
    s.surf_insert(A, entry(A, 0x12));
    s.fresh_use(A);
    assert_eq!(image_of(&s, A), Some(0x12));
    finish(s);
}

#[test]
fn a_surface_a_command_wrote_is_not_taken_away_at_a_use_only_at_the_flip() {
    let t = table();
    let mut s = store(t, &[(A, 0x11), (B, 0x22)]);
    s.active.surfaces.get_mut(&A).unwrap().native_made = true;
    s.active.surfaces.get_mut(&B).unwrap().made = Made::Color;
    chunk_done_into(t, A, size());
    chunk_done_into(t, B, size());
    s.fresh_use(A);
    s.fresh_use(B);
    assert!(held(&s, A) && held(&s, B), "an event over a render target's memory is not applied under a recording command");
    let (retired, _) = s.fresh_flip();
    assert_eq!(retired, 2);
    assert!(!held(&s, A) && !held(&s, B));
    finish(s);
}

#[test]
fn a_store_that_is_not_a_live_engines_changes_nothing() {
    let t = table();
    let mut s = store(t, &[(A, 0x11)]);
    s.retirement.live_retire = false;
    chunk_done_into(t, A, size());
    s.fresh_use(A);
    assert_eq!(s.fresh_flip(), (0, 0));
    assert_eq!(s.freshness.fresh.pulls, 0, "it did not even read the log");
    assert!(held(&s, A) && s.retirement.doomed.is_empty() && s.retirement.graveyard.is_empty());
    finish(s);
}

// ---- L1-ex3-0081 and L1-ex3-0077: retire, the gate, joined ranges, one pass ----

#[test]
fn an_invalidated_image_still_read_by_another_queues_unfinished_batch_is_freed_only_after_that_queues_done_value() {
    let t = table();
    let mut s = store(t, &[(A, 0x51)]);
    let life = s.retirement.life.clone().unwrap();
    let image = vk::Image::from_raw(0x51);
    let covered = |_: usize, _: u64| true;
    // Queue 2's batch 8 samples the image; queue 0's batch 3 wrote nothing of it.
    life.enter(2, image, vk::ImageAspectFlags::COLOR, Use::Read, 8, &covered).unwrap();
    chunk_done_into(t, A + 0x10, 4);
    let done = std::cell::Cell::new([0u64; MAX_QUEUES]);
    let d = |q: usize| done.get()[q];
    let gate = Gate { life: &life, done: &d };
    let at = |q2: u64| {
        let mut v = [0u64; MAX_QUEUES];
        v[0] = 9;
        v[2] = q2;
        v
    };
    done.set(at(7));
    ImageStore::reap(&mut s, &gate);
    assert!(!held(&s, A), "retired at the flip: the next use makes it again");
    for _ in 0..6 {
        ImageStore::reap(&mut s, &gate);
    }
    assert_eq!(s.retirement.doomed.len(), 1, "queue 2 has finished batch 7 and not 8: the image is not freed however many flips pass");
    assert!(!gate.passed(image));
    done.set(at(8));
    assert!(gate.passed(image), "queue 2 reached its last use: now it may be freed (the device's call, not made in a test)");
    // A later use of the replaced image by another queue is refused by name (the order the engine keeps for a reshape).
    assert!(life.enter(1, image, vk::ImageAspectFlags::COLOR, Use::Read, 1, &covered).is_err());
    finish(s);
}

#[test]
fn a_range_outside_every_held_surface_changes_nothing() {
    let t = table();
    let mut s = store(t, &[(A, 0x11), (B, 0x22)]);
    let pend = (A + size(), B - (A + size()));
    chunk_done_into(t, pend.0, pend.1);
    chunk_done_into(t, 0x9000_0000, 0x1000);
    s.active.surfaces.get_mut(&B).unwrap().native_made = true;
    s.fresh_use(A);
    let (retired, kept) = s.fresh_flip();
    assert_eq!(retired, 0, "the events lie between and beyond the surfaces");
    assert_eq!(kept, 1, "the pure copy A is kept; no event covers it (the named hole counts it)");
    assert!(held(&s, A) && held(&s, B) && s.retirement.doomed.is_empty());
    finish(s);
}

#[test]
fn adjacent_events_over_a_surface_that_spans_them_retire_it_once_and_an_event_one_byte_short_does_not() {
    let t = table();
    let mut s = store(t, &[(A, 0x11), (B, 0x22)]);
    s.active.surfaces.get_mut(&A).unwrap().native_made = true;
    s.active.surfaces.get_mut(&B).unwrap().native_made = true;
    // Two events side by side: the first covers A's first half, the second its second half.
    chunk_done_into(t, A, size() / 2);
    chunk_done_into(t, A + size() / 2, size() / 2);
    // B: an event that ends where B starts, and one that starts where B ends (neither overlaps it).
    chunk_done_into(t, B - 16, 16);
    chunk_done_into(t, B + size(), 16);
    let (retired, _) = s.fresh_flip();
    assert_eq!(s.freshness.fresh.pulls, 1, "one read of the log, the four events joined");
    assert_eq!(retired, 1);
    assert!(!held(&s, A) && held(&s, B));
    finish(s);
}

#[test]
fn four_thousand_ninety_six_events_cost_one_read_and_one_pass_over_the_surfaces() {
    let t = table();
    let mut s = store(t, &[(A, 0x11), (B, 0x22), (C, 0x33)]);
    for k in [A, B, C] {
        s.active.surfaces.get_mut(&k).unwrap().native_made = true;
    }
    for i in 0..4096u64 {
        // Pages far from every surface, and one inside B.
        let at = if i == 2048 { B + 0x40 } else { 0x4000_0000 + i * 0x2000 };
        chunk_done_into(t, at, 0x10);
    }
    let (retired, _) = s.fresh_flip();
    assert_eq!(s.freshness.fresh.pulls, 1);
    assert_eq!(retired, 1);
    assert!(held(&s, A) && !held(&s, B) && held(&s, C));
    // Nothing since: the next flip reads nothing.
    assert_eq!(s.fresh_flip().0, 0);
    assert_eq!(s.freshness.fresh.pulls, 1);
    finish(s);
}

#[test]
fn the_flip_retires_through_reap_and_a_parked_image_over_the_range_goes_with_it() {
    let t = table();
    let mut s = store(t, &[(A, 0x11)]);
    let rows = s.contents.ledger.take_rows(B);
    s.contents.parked.entry(B).or_default().push(Parked { e: entry(B, 0x44), rows, shadowed: false });
    chunk_done_into(t, B, 0x10);
    ImageStore::reap(&mut s, &Never);
    assert!(held(&s, A), "A is untouched");
    assert!(s.contents.parked.is_empty(), "the parked image over the range is buried");
    assert_eq!(s.retirement.doomed.len(), 1);
    assert_eq!(s.retirement.doomed[0].0.image, vk::Image::from_raw(0x44));
    finish(s);
}

#[test]
fn events_the_table_dropped_retire_the_copies_older_than_the_drop_and_leave_gpu_made_surfaces() {
    let t: &'static Freshness = Box::leak(Box::new(Freshness::with_limit(2)));
    let mut s = store(t, &[(A, 0x11), (B, 0x22)]);
    s.active.surfaces.get_mut(&B).unwrap().native_made = true;
    // Three disjoint events overflow the table: it drops its intervals and raises its floor.
    for i in 0..3u64 {
        t.invalidate(0x5000_0000 + i * 0x1000, 8, Event::PortWrite);
    }
    let (retired, _) = s.fresh_flip();
    assert_eq!(retired, 1, "the copy A is older than the drop: stale wherever it lies");
    assert!(!held(&s, A) && held(&s, B), "a surface that holds GPU-made contents is not guessed at");
    finish(s);
}

// ---- L1-im2-0057: the title's chunk interval ----

#[test]
fn a_chunk_interval_inside_one_surface_marks_only_that_surface() {
    let t = table();
    let mut s = store(t, &[(A, 0x11), (B, 0x22)]);
    chunk_done_into(t, A + 0x100, 0x200);
    s.fresh_use(A);
    s.fresh_use(B);
    assert!(!held(&s, A) && held(&s, B));
    finish(s);
}

#[test]
fn a_chunk_interval_outside_every_surface_marks_nothing() {
    let t = table();
    let mut s = store(t, &[(A, 0x11), (B, 0x22)]);
    chunk_done_into(t, A + size(), B - A - size());
    chunk_done_into(t, B + size(), 0x1000);
    chunk_done_into(t, A - 0x1000, 0x1000);
    s.fresh_use(A);
    s.fresh_use(B);
    assert_eq!(s.fresh_flip(), (0, 2));
    assert!(held(&s, A) && held(&s, B) && s.retirement.doomed.is_empty());
    finish(s);
}

#[test]
fn a_chunk_interval_over_two_surfaces_marks_both() {
    let t = table();
    // Two surfaces side by side; the chunk starts in the first and ends in the second.
    let b = A + size();
    let mut s = store(t, &[(A, 0x11), (b, 0x22), (C, 0x33)]);
    chunk_done_into(t, A + size() - 0x80, 0x100);
    s.fresh_use(A);
    s.fresh_use(b);
    s.fresh_use(C);
    assert!(!held(&s, A) && !held(&s, b) && held(&s, C));
    finish(s);
}

#[test]
fn a_surface_that_is_a_tail_view_is_marked_by_any_write_to_its_first_block() {
    let t = table();
    // A tail view's surface starts at the tail block: its range is that one block. A write of one byte at its first byte, in the
    // middle of the block and at its last byte marks it; the byte before the block and the byte after do not.
    let block = 0x1_0000u64;
    for (at, marks) in [(C, true), (C + 0x2345, true), (C + block - 1, true), (C - 1, false), (C + block, false)] {
        let mut s = store(t, &[(C, 0x77)]);
        s.active.surfaces.get_mut(&C).unwrap().range = Some((C, block));
        // The stamp is the event counter now; the event follows it.
        s.freshness.fresh.born_now(C);
        chunk_done_into(t, at, 1);
        s.fresh_use(C);
        assert_eq!(!held(&s, C), marks, "a write at {at:#x}");
        finish(s);
    }
}

#[test]
fn a_copy_of_unknown_extent_is_named_by_any_later_event() {
    let t = table();
    let mut s = store(t, &[(A, 0x11)]);
    s.active.surfaces.get_mut(&A).unwrap().range = None;
    s.freshness.fresh.born_now(A);
    s.fresh_use(A);
    assert!(held(&s, A), "no event since its stamp");
    chunk_done_into(t, 0x7000_0000, 1);
    s.fresh_use(A);
    assert!(!held(&s, A), "nothing proves the event is not over it");
    finish(s);
}

// ---- L1-im3-0028 and L1-im3-0057: the port's own writes (kernel read path, archive read) over a held CPU-sourced image ----

/// A port write or a protection change over a held pure copy retires it at its next use (and an event no surface meets keeps it);
/// the use then makes the image again from the current bytes. Every `Event` a table can carry, one at a time.
fn port_event_case(event: Event) {
    let t = table();
    let mut s = store(t, &[(A, 0x11), (B, 0x22)]);
    // The port's read code filled bytes inside A's memory.
    t.invalidate(A + 0x40, 0x80, event);
    s.fresh_use(B);
    assert_eq!(image_of(&s, B), Some(0x22), "{event:?}: B's memory took no event: the copy stays");
    s.fresh_use(A);
    assert!(!held(&s, A), "{event:?}: the copy's memory was rewritten after its stamp: retired at the use");
    assert_eq!(s.retirement.doomed.len(), 1, "{event:?}: the old image waits for every queue's last use (never freed here)");
    assert_eq!(s.retirement.doomed[0].0.image, vk::Image::from_raw(0x11));
    // The next use creates the image again from the new bytes: its stamp is newer than the event.
    s.fresh_use(A);
    s.surf_insert(A, entry(A, 0x33));
    s.fresh_use(A);
    assert_eq!(image_of(&s, A), Some(0x33), "{event:?}: the image made again after the event is kept");
    assert_eq!(s.fresh_flip().0, 0, "{event:?}: and the flip finds nothing new");
    finish(s);
}

#[test]
fn a_held_cpu_sourced_image_whose_range_a_port_write_covered_is_retired_and_made_again_at_the_next_touch() {
    port_event_case(Event::PortWrite);
    port_event_case(Event::ProtectionChange);
    port_event_case(Event::StreamChunk);
}

#[test]
fn a_port_write_through_the_probe_site_reaches_the_engines_table_and_retires_the_held_image_over_it() {
    // The real call the kernel read path and the archive read make; the table is the engine's own (global), a range no other test uses.
    const G: u64 = 0x7e00_0000;
    let mut s = store(crate::gpu::native_frame::copyfresh::global(), &[(G, 0x11), (G + 0x10_0000, 0x22)]);
    crate::gpu::native_frame::wwprobe::note_port_write(G + 0x100, 0x40);
    s.fresh_use(G + 0x10_0000);
    assert_eq!(image_of(&s, G + 0x10_0000), Some(0x22), "the other copy's range took no write: kept");
    s.fresh_use(G);
    assert!(!held(&s, G), "the probe site's write over the first copy retired it before its next use");
    finish(s);
}

#[test]
fn a_held_image_no_event_touched_is_kept_at_the_use_and_at_the_flip() {
    let t = table();
    let mut s = store(t, &[(A, 0x11), (B, 0x22)]);
    // Events that miss both surfaces: far away, and one byte below A and at the first byte past B's end.
    t.invalidate(0x4000_0000, 0x1000, Event::PortWrite);
    t.invalidate(A - 8, 8, Event::PortWrite);
    t.invalidate(B + size(), 8, Event::ProtectionChange);
    s.fresh_use(A);
    s.fresh_use(B);
    assert_eq!((image_of(&s, A), image_of(&s, B)), (Some(0x11), Some(0x22)), "no event met either range: nothing changes at the use");
    assert_eq!(s.fresh_flip().0, 0, "nor at the flip");
    assert!(s.retirement.doomed.is_empty());
    assert_eq!((image_of(&s, A), image_of(&s, B)), (Some(0x11), Some(0x22)));
    finish(s);
}

/// A live store whose title stream-chunk source is not installed (`titlefix::applied` false: tune `tex_chunk_mark` 0 or another eboot).
fn store_without_source(t: &'static Freshness, made: &[(u64, u64)]) -> NativeImages {
    let mut s = store(t, &[]);
    s.freshness.fresh = Cursor::over(t).with_source(|| false);
    for &(base, raw) in made {
        s.fresh_use(base);
        s.surf_insert(base, entry(base, raw));
    }
    s
}

#[test]
fn with_the_stream_source_absent_a_pure_copy_is_not_held_across_a_flip_and_is_made_again_at_its_next_use() {
    let t = table();
    let mut s = store_without_source(t, &[(A, 0x11), (B, 0x22)]);
    // No event at all came: with the source present these are kept (see the next test).
    let (retired, kept) = s.fresh_flip();
    assert_eq!((retired, kept), (2, 0), "both pure copies are retired at the flip, none kept");
    assert!(!held(&s, A) && !held(&s, B));
    assert_eq!(s.freshness.fresh.absent_retired, 2, "counted under the absent source");
    // The next use makes the copy again (the normal creation path), and again it does not survive the next flip.
    s.fresh_use(A);
    s.surf_insert(A, entry(A, 0x33));
    assert!(held(&s, A), "held within the frame it was made");
    assert_eq!(s.fresh_flip(), (1, 0));
    assert_eq!(s.freshness.fresh.absent_retired, 3);
    finish(s);
}

#[test]
fn with_the_stream_source_absent_a_surface_that_holds_gpu_made_contents_is_not_judged_by_the_source() {
    let t = table();
    let mut s = store_without_source(t, &[(A, 0x11), (B, 0x22)]);
    s.active.surfaces.get_mut(&A).unwrap().native_made = true;
    let (retired, _) = s.fresh_flip();
    assert_eq!(retired, 1);
    assert!(held(&s, A) && !held(&s, B), "only the pure copy is held under the refusal");
    finish(s);
}

#[test]
fn the_absent_source_row_is_one_and_the_copies_are_counted_under_the_named_refusal() {
    let t = table();
    let mut s = store_without_source(t, &[(A, 0x11), (B, 0x22), (C, 0x33)]);
    s.fresh_flip();
    // The statics are the process's (other tests flip too); the store's own count and the row's names are exact.
    assert_eq!(s.freshness.fresh.absent_retired, 3);
    let row = crate::gpu::native_frame::streamnote::row();
    assert!(row.contains("stream_hook_absent=") && row.contains("stream_hook_absent_retired=") && row.contains(crate::gpu::native_frame::streamnote::UNPROVEN), "{row}");
    finish(s);
}

#[test]
fn with_the_stream_source_present_a_pure_copy_with_no_event_over_it_is_kept_and_nothing_is_counted_absent() {
    let t = table();
    let mut s = store(t, &[(A, 0x11), (B, 0x22)]);
    assert!(!s.freshness.fresh.source_absent());
    let (retired, kept) = s.fresh_flip();
    assert_eq!((retired, kept), (0, 2), "the same as before this rule");
    assert!(held(&s, A) && held(&s, B));
    assert_eq!(s.freshness.fresh.absent_retired, 0);
    // A second flip changes nothing either.
    assert_eq!(s.fresh_flip(), (0, 2));
    finish(s);
}

#[test]
fn a_store_that_is_not_a_live_engines_ignores_an_absent_source() {
    let t = table();
    let mut s = store_without_source(t, &[(A, 0x11)]);
    s.retirement.live_retire = false;
    assert_eq!(s.fresh_flip(), (0, 0));
    assert!(held(&s, A));
    assert_eq!(s.freshness.fresh.absent_retired, 0);
    finish(s);
}
