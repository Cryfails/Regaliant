use super::*;
use ash::vk::Handle;
use crate::gpu::native_pass::direct::count_allocations;

const A: u64 = 0x10_0000_1000;
const B: u64 = 0x10_0000_f000;
const MAP: u64 = 6;

#[derive(Debug, PartialEq, Eq)]
struct FakeExecutor {
    late: Vec<Range>,
    seen: [Range; 64],
    late_map_gen: u64,
    min_want: u32,
}

impl FakeExecutor {
    fn new() -> Self {
        Self { late: Vec::with_capacity(4), seen: [(0, 0); 64], late_map_gen: 0, min_want: u32::MAX }
    }

    fn place_try(&self, base: u64, available: bool) -> Result<Placement, Refusal> {
        if !available {
            return Err(Refusal::BufferPlace("memo_miss"));
        }
        Ok(Placement {
            binding: (vk::Buffer::from_raw(9), base - MIRROR_BASE, PAGE),
            want: if base == B { 8 } else { 9 },
            update: Update::Late((base, base + PAGE)),
            walk: 1,
        })
    }

    fn old_draw(&mut self, base: u64) -> vk::DescriptorBufferInfo {
        late_append(&mut self.late, &mut self.seen, &mut self.late_map_gen, (base, base + PAGE), || MAP);
        self.min_want = self.min_want.min(if base == B { 8 } else { 9 });
        vk::DescriptorBufferInfo { buffer: vk::Buffer::from_raw(9), offset: base - MIRROR_BASE, range: PAGE }
    }

    fn commit(&mut self, answers: &[Placement]) -> Result<(), Refusal> {
        check_late_room(&self.late, answers)?;
        for answer in answers {
            apply(answer, &mut self.late, &mut self.seen, &mut self.late_map_gen, &mut self.min_want, MAP);
        }
        Ok(())
    }

    fn flushed(&mut self) -> Vec<Range> {
        self.late.sort_unstable();
        late_intervals(&self.late).into_iter().map(|(lo, hi, _)| (lo, hi)).collect()
    }
}

fn info(info: vk::DescriptorBufferInfo) -> Binding {
    (info.buffer, info.offset, info.range)
}

#[test]
fn rres_refused_slot_37_walk_leaves_the_old_draw_in_control() {
    assert_eq!(late_slot((A, A + PAGE)), 37);
    assert_eq!(late_slot((B, B + PAGE)), 37);
    let mut refused = FakeExecutor::new();
    let mut control = FakeExecutor::new();
    let (_, allocations) = count_allocations(|| {
        assert!(refused.place_try(A, true).is_ok());
        assert!(refused.place_try(B, true).is_ok());
        assert!(matches!(refused.place_try(A, false), Err(Refusal::BufferPlace("memo_miss"))));
    });
    assert_eq!(allocations, 0);
    assert_eq!(refused, control);
    for base in [A, B, A] {
        assert_eq!(info(refused.old_draw(base)), info(control.old_draw(base)));
    }
    assert_eq!(refused, control);
    assert_eq!(refused.flushed(), [(A, A + PAGE), (B, B + PAGE)]);
    assert_eq!(refused.flushed(), control.flushed());
}

#[test]
fn rres_won_slot_37_walk_commits_once_per_distinct_range() {
    let mut won = FakeExecutor::new();
    let mut control = FakeExecutor::new();
    let (answers, allocations) = count_allocations(|| {
        let answers = [won.place_try(A, true).unwrap(), won.place_try(B, true).unwrap()];
        won.commit(&answers).unwrap();
        answers
    });
    assert_eq!(allocations, 0);
    for i in [0, 1, 0] {
        let base = [A, B][i];
        assert_eq!(answers[i].binding, info(control.old_draw(base)));
    }
    // The old A,B,A order appends A twice after B evicts it from slot 37.
    // The won walk commits only the two distinct ranges.
    assert_eq!((won.late.len(), control.late.len()), (2, 3));
    assert_eq!((won.late_map_gen, won.min_want), (control.late_map_gen, control.min_want));
    assert_eq!(won.flushed(), [(A, A + PAGE), (B, B + PAGE)]);
    assert_eq!(won.flushed(), control.flushed());
}

#[test]
fn rres_late_room_rejects_only_the_oversize_walk() {
    let mut exec = FakeExecutor::new();
    let answer = exec.place_try(A, true).unwrap();
    let too_many = vec![answer; exec.late.capacity() + 1];
    let (result, allocations) = count_allocations(|| exec.commit(&too_many));
    assert_eq!((result, allocations), (Err(Refusal::LateRoom), 0));
    assert!(exec.late.is_empty());
    assert_eq!(exec.commit(&[answer]), Ok(()));
}

#[test]
fn rres_commit_map_refuses_before_the_claim_on_generation_change() {
    assert_eq!(check_commit_map(MAP, MAP + 1, None), Err(Refusal::MapMoved));
    assert_eq!(check_commit_map(MAP, MAP, Some(MAP - 1)), Err(Refusal::MapMoved));
    assert_eq!(check_commit_map(MAP, MAP, Some(MAP)), Ok(()));
}

/// RRES.31: a walk is good only on the executor that made it.
#[test]
fn rres31_walk_from_another_executor_refuses_batch() {
    assert_eq!(check_walk_executor(7, 7), Ok(()));
    assert_eq!(check_walk_executor(7, 8), Err(Refusal::Batch));
}

/// RRES.31: every answer must come from the walk it is committed with.
#[test]
fn rres31_answer_from_another_walk_refuses_batch() {
    let exec = FakeExecutor::new();
    let own = exec.place_try(A, true).unwrap();
    assert_eq!(check_answers(1, &[own, own]), Ok(()));
    let other = Placement { walk: 2, ..own };
    assert_eq!(check_answers(1, &[own, other]), Err(Refusal::Batch));
    assert_eq!(check_answers(1, &[]), Ok(()));
}

/// RRES.31: walk serials are never 0 and never repeat.
#[test]
fn rres31_walk_serials_are_unique() {
    let a = PLACE_SERIAL.fetch_add(1, Relaxed).max(1);
    let b = PLACE_SERIAL.fetch_add(1, Relaxed).max(1);
    assert!(a != 0 && b > a);
}

/// RRES.31: commit checks the executor and the answers before anything else that could write.
#[test]
fn rres31_commit_checks_come_before_the_claim() {
    let src = include_str!("../rres.rs");
    let commit = &src[src.find("pub(in crate::gpu) fn commit(").unwrap()..];
    let checks = commit.find("check_answers(walk.serial, answers)?").unwrap();
    assert!(checks < commit.find("claim()").unwrap());
    assert!(checks < commit.find("apply(answer").unwrap());
}

fn backing_stamp() -> BackingStamp {
    BackingStamp {
        incarnation: 7, binding: 8, mapping_epoch: MAP,
        key: crate::gpu::images::ImageKey {
            base: 0x4000, format: vk::Format::D32_SFLOAT, width: 64, height: 64,
            layers: 1, levels: 1, ty3d: false, cube: false,
        },
        view_key: (vk::Format::D32_SFLOAT, vk::ImageViewType::TYPE_2D, 0, 1, 0, 1, [4, 5, 6, 7], 2),
        image: vk::Image::from_raw(11), view: vk::ImageView::from_raw(12),
    }
}

fn recording(batch: u64, open_gen: u64) -> Recording {
    Recording { executor: 3, batch, open: true, open_gen, map_gen: MAP, pin_token: PIN, room_batch_ends: 0 }
}

#[test]
fn rres_backing_refusals_print_their_names() {
    use BackingRefusal::*;
    let names = [
        (Unarmed, "backing_unarmed"), (ViewUnknown, "backing_view_unknown"),
        (PlanesUnchecked, "backing_planes_unchecked"), (Replaced, "backing_replaced"),
        (IdExhausted, "backing_id_exhausted"), (Remapped, "backing_remapped"),
        (Busy, "backing_busy"), (PassSpansBatches, "backing_pass_spans_batches"),
        (PassBatchDropped, "backing_pass_batch_dropped"), (PassBatchesOverCap, "backing_pass_batches_over_cap"),
        (CommitUnproved, "handback_commit_unproved"),
    ];
    for (refusal, name) in names {
        assert_eq!((refusal.name(), refusal.to_string()), (name, name.to_string()));
    }
    assert_eq!(BackingRefusal::from(Refusal::MapMoved), Remapped);
    assert_eq!(BackingRefusal::from(Refusal::Batch), PassSpansBatches);
    assert_eq!(BackingRefusal::from(Refusal::Busy("mapping")), Busy);
}

#[test]
fn rres_backing_remap_refuses_the_old_stamp_by_name() {
    assert_eq!(check_backing_epoch(MAP, MAP), Ok(()));
    assert_eq!(check_backing_epoch(MAP, MAP + 1), Err(BackingRefusal::Remapped));
    let hold = BackingHold::new(backing_stamp(), recording(5, 40));
    assert_eq!(hold.recheck_with(recording(5, 40)), Ok(()));
    let moved = Recording { map_gen: MAP + 1, ..recording(5, 40) };
    assert_eq!(hold.recheck_with(moved), Err(BackingRefusal::Remapped));
}

#[test]
fn rres_backing_drop_during_a_held_pass_defers_destruction() {
    use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
    let _test = BACKING_TESTS.lock();
    let stamp = backing_stamp();
    // The pass's batch is open: it began at the current SPAN_GEN.
    let open = std::sync::Arc::new(AtomicU64::new(super::super::SPAN_GEN.load(SeqCst)));
    let hold = BackingHold::new(stamp, recording(5, open.load(SeqCst)));
    super::super::EXEC_GENS.lock().push(open.clone());
    // Earlier tests' fake images (never reaped without a device) must not reach the reaper.
    super::super::IMAGE_GRAVE.lock().clear();
    let next = super::super::NEXT_SEQ.load(SeqCst);
    let sequence = super::super::done_seq() + 10;
    super::super::NEXT_SEQ.store(sequence + 1, SeqCst);

    // The cache drops the held image during the pass.
    // SAFETY: a plain handle and offsets; nothing reads them.
    let mem = unsafe { std::mem::zeroed() };
    super::super::bury_images(vec![crate::gpu::images::Evicted { image: hold.stamp().image, mem, views: vec![hold.stamp().view] }]);
    super::super::reap_dead_images();
    {
        let grave = super::super::IMAGE_GRAVE.lock();
        assert_eq!(grave.len(), 1);
        assert!(grave[0].generation > hold.open_gen);
        assert_eq!(grave[0].seq, None, "destroyed or scheduled while its batch is open");
    }

    // The batch is submitted: destruction now waits for its GPU work (sequence), not before.
    open.store(u64::MAX, SeqCst);
    super::super::reap_dead_images();
    {
        let grave = super::super::IMAGE_GRAVE.lock();
        assert_eq!((grave.len(), grave[0].seq), (1, Some(sequence)));
    }

    super::super::IMAGE_GRAVE.lock().clear();
    super::super::IMAGE_GRAVE_LEN.store(0, SeqCst);
    super::super::NEXT_SEQ.store(next, SeqCst);
    super::super::EXEC_GENS.lock().retain(|g| !std::sync::Arc::ptr_eq(g, &open));
}

/// The pin token `recording` carries, and the claim batch of the holds the tests make from it.
const PIN: u64 = 9;

fn pinned(hold: &BackingHold) -> BackingPinSlot {
    let mut slot = BackingPinSlot::none();
    slot.set(hold.pin.clone());
    slot
}

/// The grave under a fake executor: `run` gets that executor's open generation (in EXEC_GENS, at the
/// current SPAN_GEN, as a batch just begun) and the sequence its last batch will get (NEXT_SEQ is one
/// past it). Nothing is destroyed: `done_seq` is below it and there is no device.
fn with_grave(run: impl FnOnce(&std::sync::Arc<std::sync::atomic::AtomicU64>, u64)) {
    use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
    let _test = BACKING_TESTS.lock();
    let open = std::sync::Arc::new(AtomicU64::new(super::super::SPAN_GEN.load(SeqCst)));
    super::super::EXEC_GENS.lock().push(open.clone());
    super::super::IMAGE_GRAVE.lock().clear();
    let next = super::super::NEXT_SEQ.load(SeqCst);
    let sequence = super::super::done_seq() + 10;
    super::super::NEXT_SEQ.store(sequence + 1, SeqCst);
    run(&open, sequence);
    super::super::IMAGE_GRAVE.lock().clear();
    super::super::IMAGE_GRAVE_LEN.store(0, SeqCst);
    super::super::NEXT_SEQ.store(next, SeqCst);
    super::super::EXEC_GENS.lock().retain(|g| !std::sync::Arc::ptr_eq(g, &open));
}

/// The cache drops the pass's image; then the reaper runs: the grave's one entry and its fence.
fn bury_fake(stamp: &BackingStamp) {
    // SAFETY: a plain handle and offsets; nothing reads them.
    let mem = unsafe { std::mem::zeroed() };
    super::super::bury_images(vec![crate::gpu::images::Evicted { image: stamp.image, mem, views: vec![stamp.view] }]);
}

fn reaped_fence() -> Option<u64> {
    super::super::reap_dead_images();
    let grave = super::super::IMAGE_GRAVE.lock();
    assert_eq!(grave.len(), 1);
    grave[0].seq
}

#[test]
fn rres_backing_pin_lets_a_pass_span_batches_up_to_the_cap() {
    use BackingRefusal::*;
    let hold = BackingHold::new(backing_stamp(), recording(5, 40));
    for batch in 5..5 + BACKING_PIN_BATCHES {
        assert_eq!(hold.recheck_with(recording(batch, 40)), Ok(()), "batch {batch}");
    }
    assert_eq!(hold.recheck_with(recording(5 + BACKING_PIN_BATCHES, 40)), Err(PassBatchesOverCap));
    // (Another token, or none: the executor's pin is not this hold's.)
    assert_eq!(hold.recheck_with(Recording { pin_token: PIN + 1, ..recording(6, 40) }), Err(PassBatchDropped));
    assert_eq!(hold.recheck_with(Recording { pin_token: 0, ..recording(6, 40) }), Err(PassBatchDropped));
    assert_eq!(hold.recheck_with(recording(4, 40)), Err(PassSpansBatches));
    // (The close's own room batch end counts like a batch reached: F6.)
    let room = |batch, ends| Recording { room_batch_ends: ends, ..recording(batch, 40) };
    assert_eq!(hold.recheck_with(room(5 + BACKING_PIN_BATCHES - 1, 0)), Ok(()));
    assert_eq!(hold.recheck_with(room(5 + BACKING_PIN_BATCHES - 1, 1)), Err(PassBatchesOverCap));
    assert_eq!(hold.recheck_with(room(5 + BACKING_PIN_BATCHES - 2, 1)), Ok(()));
    assert_eq!(hold.recheck_with(room(5, u64::MAX)), Err(PassBatchesOverCap));
    // (A remap between batches: the end compare names it.)
    assert_eq!(hold.recheck_with(Recording { map_gen: MAP + 1, ..recording(7, 40) }), Err(Remapped));
}

#[test]
fn rres_backing_hold_refuses_another_executor_or_a_closed_batch_but_not_a_moved_generation() {
    use BackingRefusal::*;
    let hold = BackingHold::new(backing_stamp(), recording(5, 40));
    assert_eq!(hold.stamp().incarnation, 7);
    // (The close may be in a later batch of a later generation: open_gen is not compared.)
    assert_eq!(hold.recheck_with(recording(5, 41)), Ok(()));
    assert_eq!(hold.recheck_with(recording(8, 99)), Ok(()));
    assert_eq!(hold.recheck_with(Recording { open: false, ..recording(5, 40) }), Err(PassSpansBatches));
    assert_eq!(hold.recheck_with(Recording { executor: 4, ..recording(5, 40) }), Err(PassSpansBatches));
    // (Another executor refuses whatever batch it is in.)
    assert_eq!(hold.recheck_with(Recording { executor: 4, ..recording(7, 40) }), Err(PassSpansBatches));
}

#[test]
fn rres_backing_a_batch_submitted_or_closed_mid_pass_no_longer_refuses_by_itself() {
    let hold = BackingHold::new(backing_stamp(), recording(5, 40));
    let mut slot = pinned(&hold);
    assert_eq!(slot.token(), PIN);
    // (Asked for, not submitted: nothing is recorded; a pass ending in its claim batch is as before.)
    assert!(slot.keeps(false));
    assert_eq!(hold.recheck_with(recording(5, 40)), Ok(()));
    // (A submit, or a close, or a closed list's submit: the pin keeps the generation and notes it. The
    // batches before the close hold no native command of the pass, so the compare passes; what can
    // make acceptance expose partial work is the window's proved facts, `handback::Window`.)
    assert!(slot.keeps(true));
    for batch in [5, 6] {
        assert_eq!(hold.recheck_with(recording(batch, 40)), Ok(()), "batch {batch}");
    }
    // (Under the hand-back's existing name.)
    assert_eq!(HandbackRefusal::from(BackingRefusal::CommitUnproved).name(), "handback_commit_unproved");
    // (Another refusal still applies: the cap.)
    assert_eq!(hold.recheck_with(recording(5 + BACKING_PIN_BATCHES, 40)), Err(BackingRefusal::PassBatchesOverCap));
}

#[test]
fn rres_backing_a_dropped_hold_releases_the_pin() {
    let hold = BackingHold::new(backing_stamp(), recording(5, 40));
    let mut slot = pinned(&hold);
    assert!(slot.is_set() && slot.token() == PIN);
    drop(hold);
    assert_eq!(slot.token(), 0);
    assert!(!slot.keeps(true), "a pin the hold let go of no longer keeps the generation");
    assert!(!slot.is_set());
    // (At the next batch begin the slot reports it let go, so the executor resets the generation.)
    let hold = BackingHold::new(backing_stamp(), recording(5, 40));
    let mut slot = pinned(&hold);
    assert!(!slot.begin(6));
    hold.end();
    assert!(slot.begin(6) && !slot.is_set());
    // (A second claim breaks the first pass: it refuses by name.)
    let (first, second) = (BackingHold::new(backing_stamp(), recording(5, 40)), BackingHold::new(backing_stamp(), Recording { pin_token: PIN + 1, ..recording(5, 40) }));
    let mut slot = pinned(&first);
    slot.set(second.pin.clone());
    assert_eq!(first.recheck_with(Recording { pin_token: PIN + 1, ..recording(5, 40) }), Err(BackingRefusal::PassBatchDropped));
    assert_eq!(second.recheck_with(Recording { pin_token: PIN + 1, ..recording(5, 40) }), Ok(()));
}

#[test]
fn rres_backing_pin_defers_a_burial_to_the_passs_last_batch() {
    use std::sync::atomic::Ordering::SeqCst;
    with_grave(|open, sequence| {
        let stamp = backing_stamp();
        let claim_gen = open.load(SeqCst);
        let hold = BackingHold::new(stamp, recording(5, claim_gen));
        let mut slot = pinned(&hold);
        // B1 buries the image, then submits (its seq is `sequence`): the pin keeps the generation.
        bury_fake(&stamp);
        if !slot.keeps(true) {
            open.store(u64::MAX, SeqCst);
        }
        assert_eq!(open.load(SeqCst), claim_gen);
        assert!(super::super::IMAGE_GRAVE.lock()[0].generation > claim_gen);
        // B2 begins and records: still open, seq still None, whatever B1's own sequence was.
        assert!(!slot.begin(6));
        assert_eq!(reaped_fence(), None);
        // B2 (the pass's last batch) takes the next sequence; the pass ended in it; it submits.
        super::super::NEXT_SEQ.store(sequence + 2, SeqCst);
        drop(hold);
        if !slot.keeps(true) {
            open.store(u64::MAX, SeqCst);
        }
        assert_eq!(reaped_fence(), Some(sequence + 1), "the fence is B2's, not B1's");
    });
}

#[test]
fn rres_backing_a_discard_mid_span_refuses_batch_dropped_and_still_fences_the_image() {
    use std::sync::atomic::Ordering::SeqCst;
    with_grave(|open, sequence| {
        let stamp = backing_stamp();
        let hold = BackingHold::new(stamp, recording(5, open.load(SeqCst)));
        let mut slot = pinned(&hold);
        bury_fake(&stamp);
        // B1 submits (kept), B2 begins, then B2 is discarded: the pin goes, then the generation (as `discard` does).
        assert!(slot.keeps(true) && !slot.begin(6));
        assert_eq!(reaped_fence(), None);
        slot.release();
        open.store(u64::MAX, SeqCst);
        assert_eq!(hold.recheck_with(Recording { open: false, pin_token: slot.token(), ..recording(6, 40) }), Err(BackingRefusal::PassBatchDropped));
        assert_eq!(reaped_fence(), Some(sequence), "B1's work still fences the image");
    });
}

#[test]
fn rres_backing_over_the_cap_refuses_and_releases_the_pin() {
    use std::sync::atomic::Ordering::SeqCst;
    with_grave(|open, sequence| {
        let stamp = backing_stamp();
        let hold = BackingHold::new(stamp, recording(5, open.load(SeqCst)));
        let mut slot = pinned(&hold);
        bury_fake(&stamp);
        // Batches 6 through 10 are the pass's 2nd through 6th: within the cap.
        for batch in 6..5 + BACKING_PIN_BATCHES {
            assert!(slot.keeps(true) && !slot.begin(batch));
        }
        assert_eq!(reaped_fence(), None);
        // Batch 11 would be the 7th: the pin lets go (the site then resets the generation).
        assert!(slot.begin(5 + BACKING_PIN_BATCHES) && !slot.is_set());
        open.store(u64::MAX, SeqCst);
        assert_eq!(hold.recheck_with(recording(5 + BACKING_PIN_BATCHES, 40)), Err(BackingRefusal::PassBatchesOverCap));
        // (Broken for good, whichever batch it is asked in.)
        assert_eq!(hold.recheck_with(recording(6, 40)), Err(BackingRefusal::PassBatchesOverCap));
        assert_eq!(reaped_fence(), Some(sequence));
    });
}

#[test]
fn rres_backing_off_resets_the_generation_and_never_sets_a_pin() {
    use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
    // (The tests' process never arms backing: `claim_backing` refuses `backing_unarmed` before it
    // would set a pin, so the slot is None for the executor's whole life.)
    assert!(!crate::gpu::images::backing_armed());
    let open = AtomicU64::new(40);
    let mut slot = BackingPinSlot::none();
    // submit: the site's own test
    if !slot.keeps(true) {
        open.store(u64::MAX, SeqCst);
    }
    assert_eq!(open.load(SeqCst), u64::MAX);
    // discard: the pin release is nothing, the reset is as before
    open.store(41, SeqCst);
    slot.release();
    open.store(u64::MAX, SeqCst);
    assert_eq!(open.load(SeqCst), u64::MAX);
    // begin: nothing to let go of
    assert!(!slot.begin(100));
    assert!(!slot.is_set() && slot.token() == 0);
}
