//! The game receipt of a graphics submit: the words of the call in array order, the chain of calls of one producer,
//! the queue's tail and the order proof UE and SW share.

use super::*;
use super::super::submit;
use std::collections::HashSet;

pub(super) const E: u64 = 7;
pub(super) const GFX: u32 = crate::gpu::GFX;

pub(super) fn put64(at: u64, value: u64) { unsafe { (at as *mut u64).write_unaligned(value) } }
pub(super) fn put32(at: u64, value: u32) { unsafe { (at as *mut u32).write_unaligned(value) } }
fn put8(at: u64, value: u8) { unsafe { (at as *mut u8).write(value) } }

/// One guest granule for the words of the calls, with the producer the receipts are keyed by (a seam: the test thread
/// is no fiber).
pub(super) fn guest(test: impl FnOnce(u64)) {
    crate::mem::np12_unarmed_fixture(|base, _| {
        unsafe { std::ptr::write_bytes(base as *mut u8, 0, 0x1000) };
        struct Done;
        impl Drop for Done {
            fn drop(&mut self) {
                seam_producer(None);
                stop();
                reset();
            }
        }
        let _done = Done;
        reset();
        seam_producer(Some(Some(100)));
        test(base);
    });
}

/// sceAgcDriverSubmitDcb's packet: {u64 addr, u32 dwords, u8 flags}.
pub(super) fn packet(g: u64, addr: u64, dwords: u32, flags: u8) -> GameCall {
    let at = g + 0x40;
    put64(at, addr);
    put32(at + 8, dwords);
    put8(at + 12, flags);
    GameCall::Packet { packet: at }
}

/// sceAgcDriverSubmitMultiDcbs's arrays.
fn array(g: u64, items: &[(u64, u32)]) -> GameCall {
    let (addrs, sizes) = (g + 0x100, g + 0x200);
    for (i, &(base, words)) in items.iter().enumerate() {
        put64(addrs + 8 * i as u64, base);
        put32(sizes + 4 * i as u64, words);
    }
    GameCall::Array { addrs, sizes, count: items.len() as u32 }
}

/// What the HLE handler hands the submit: the entries with a base and a size.
fn accepted(items: &[(u64, u32)]) -> Vec<(u64, u32)> {
    items.iter().copied().filter(|&(base, words)| base != 0 && words != 0).collect()
}

fn one(g: u64, addr: u64) -> Receipt {
    build(E, packet(g, addr, 4, 0), &[(addr, 4)]).unwrap()
}

pub(super) fn tail_after(receipt: &Receipt, sequence: u64) -> Tail {
    let (ordinal, game) = receipt.last().unwrap();
    Tail { written: true, sequence, ordinal, game: Some(game) }
}

pub(super) fn at(submission: u64, ordinal: u32) -> Position {
    Position { queue: GFX, submission, ordinal }
}

#[test]
fn in_call_chain_follows_the_array_order() {
    guest(|g| {
        let items = [(0x1000, 4), (0, 8), (0x2000, 4), (0x3000, 0), (0x4000, 4)];
        let receipt = build(E, array(g, &items), &accepted(&items)).unwrap();
        assert_eq!(receipt.count(), 3);
        let steps: Vec<Step> = (0..3).map(|k| receipt.step(k).unwrap()).collect();
        // The game's own array positions, not the accepted ordinals.
        assert_eq!(steps.iter().map(|step| step.id.index).collect::<Vec<_>>(), [0, 2, 4]);
        assert_eq!(steps[0].pred, None);
        assert_eq!(steps[1].pred, Some(steps[0].id));
        assert_eq!(steps[2].pred, Some(steps[1].id));
        // The call's own predecessor is the first entry's, whichever entry asks.
        assert!(steps.iter().all(|step| step.call_pred.is_none()));
        assert_eq!(receipt.last(), Some((2, steps[2].id)));
        assert_eq!(receipt.step(3), Err(Unproved::WordsDiffer));
    });
}

#[test]
fn calls_of_one_producer_chain_across_calls() {
    guest(|g| {
        let first = one(g, 0x1000);
        let items = [(0x2000, 4), (0x3000, 4)];
        let second = build(E, array(g, &items), &accepted(&items)).unwrap();
        let third = one(g, 0x5000);
        let (a, b, c) = (first.step(0).unwrap(), second.step(0).unwrap(), third.step(0).unwrap());
        assert_eq!(a.pred, None);
        assert_eq!(b.pred, Some(a.id));
        assert_eq!(b.call_pred, Some(a.id));
        // The next call follows the last entry of the call before, not its first.
        assert_eq!(c.pred, Some(second.step(1).unwrap().id));
        let ids: HashSet<GameId> = [a.id, b.id, second.step(1).unwrap().id, c.id].into_iter().collect();
        assert_eq!(ids.len(), 4);
    });
}

#[test]
fn another_producer_does_not_chain() {
    guest(|g| {
        let first = one(g, 0x1000);
        seam_producer(Some(Some(200)));
        let other = one(g, 0x2000);
        assert_eq!(other.step(0).unwrap().pred, None);
        // The thread's chain follows one producer at a time: back on the first, it starts again.
        seam_producer(Some(Some(100)));
        let again = one(g, 0x3000);
        assert_eq!(again.step(0).unwrap().pred, None);
        assert_ne!(first.step(0).unwrap().id, again.step(0).unwrap().id);
    });
}

#[test]
fn a_fiber_hop_clears_the_chain_and_no_two_calls_share_an_id() {
    guest(|g| {
        let ids = std::cell::RefCell::new(HashSet::new());
        let take = |receipt: &Receipt| {
            for k in 0..receipt.count() {
                assert!(ids.borrow_mut().insert(receipt.step(k).unwrap().id), "two calls share an id");
            }
        };
        // The fiber submits on thread 2, hops to thread 1 and comes back to thread 2: the title's fiber keeps its
        // producer across threads, so only the switch ends the chain.
        let first = one(g, 0x1000);
        take(&first);
        let chained = one(g, 0x1100);
        assert_eq!(chained.step(0).unwrap().pred, Some(first.step(0).unwrap().id));
        take(&chained);
        switch();
        let hop = std::thread::spawn(move || {
            seam_producer(Some(Some(100)));
            let on_one = one(g, 0x2000);
            // Its own thread starts a chain of its own.
            assert_eq!(on_one.step(0).unwrap().pred, None);
            let ids: Vec<GameId> = vec![on_one.step(0).unwrap().id];
            switch();
            ids
        }).join().unwrap();
        for id in hop { assert!(ids.borrow_mut().insert(id), "two calls share an id"); }
        // Back on thread 2: the chain held for the fiber's earlier call there is gone.
        let back = one(g, 0x3000);
        assert_eq!(back.step(0).unwrap().pred, None);
        take(&back);
        // The call counter is not what keeps ids apart: one more switch, one more call, still a new id.
        switch();
        take(&one(g, 0x4000));
    });
}

#[test]
fn producer_none_refuses_unread_and_ends_the_chain() {
    guest(|g| {
        let first = one(g, 0x1000);
        seam_producer(Some(None));
        let none = build(E, packet(g, 0x2000, 4, 0), &[(0x2000, 4)]);
        assert_eq!(none.err(), Some(Unproved::Unread));
        seam_producer(Some(Some(100)));
        let after = one(g, 0x3000);
        assert_eq!(after.step(0).unwrap().pred, None);
        assert_ne!(after.step(0).unwrap().id, first.step(0).unwrap().id);
    });
}

#[test]
fn nonzero_flags_refuse_by_name() {
    guest(|g| {
        let zero = build(E, packet(g, 0x1000, 4, 0), &[(0x1000, 4)]);
        assert!(zero.is_ok());
        for flags in [1u8, 0x80, 0xff] {
            let built = build(E, packet(g, 0x1000, 4, flags), &[(0x1000, 4)]);
            assert_eq!(built.err(), Some(Unproved::Flags), "flags {flags:#x}");
        }
        assert_eq!(Unproved::Flags.cause(), Cause::SerialFlags);
        // The refused call ends the chain: the next call has no predecessor.
        let next = one(g, 0x2000);
        assert_eq!(next.step(0).unwrap().pred, None);
    });
}

#[test]
fn words_that_differ_or_cannot_be_read_refuse() {
    guest(|g| {
        // The title's words are not what the submit took.
        let call = packet(g, 0x1000, 4, 0);
        assert_eq!(build(E, call, &[(0x1000, 8)]).err(), Some(Unproved::WordsDiffer));
        assert_eq!(build(E, call, &[(0x1004, 4)]).err(), Some(Unproved::WordsDiffer));
        let items = [(0x1000, 4), (0x2000, 4)];
        let call = array(g, &items);
        assert_eq!(build(E, call, &[(0x1000, 4)]).err(), Some(Unproved::WordsDiffer));
        assert_eq!(build(E, call, &[(0x2000, 4), (0x1000, 4)]).err(), Some(Unproved::WordsDiffer));
        assert_eq!(build(E, call, &[(0x1000, 4), (0x2000, 4), (0x3000, 4)]).err(), Some(Unproved::WordsDiffer));
        assert!(build(E, call, &items).is_ok());
        // No words, too many, or unreadable ones.
        assert_eq!(build(E, GameCall::None, &[(0x1000, 4)]).err(), Some(Unproved::Unread));
        let many = vec![(0x1000u64, 4u32); 33];
        assert_eq!(build(E, array(g, &many), &many).err(), Some(Unproved::Unread));
        assert_eq!(build(E, GameCall::Array { addrs: g + 0x100, sizes: g + 0x200, count: 0 }, &[(0x1000, 4)]).err(),
            Some(Unproved::Unread));
        assert_eq!(build(E, GameCall::Packet { packet: 0x10 }, &[(0x1000, 4)]).err(), Some(Unproved::Unread));
        assert_eq!(build(E, GameCall::Array { addrs: 0x10, sizes: 0x20, count: 1 }, &[(0x1000, 4)]).err(),
            Some(Unproved::Unread));
        assert_eq!(build(E, packet(g, 0x1000, 4, 0), &[]).err(), Some(Unproved::Unread));
        assert_eq!(Unproved::WordsDiffer.cause(), Cause::SerialWordsDiffer);
        assert_eq!(Unproved::Unread.cause(), Cause::SerialUnread);
    });
}

#[test]
fn a_new_epoch_ends_the_chain() {
    guest(|g| {
        let first = build(E, packet(g, 0x1000, 4, 0), &[(0x1000, 4)]).unwrap();
        let next = build(E + 1, packet(g, 0x2000, 4, 0), &[(0x2000, 4)]).unwrap();
        assert_eq!(next.step(0).unwrap().pred, None);
        assert_ne!(first.step(0).unwrap().id, next.step(0).unwrap().id);
    });
}

#[test]
fn the_step_is_read_from_the_receipt_of_this_prepare() {
    guest(|g| {
        // SW asks while its prepare runs inside `with_receipt`, and at no other time.
        assert_eq!(step(0), Err(Unproved::Unread));
        let built = build(E, packet(g, 0x1000, 4, 0), &[(0x1000, 4)]);
        let seen = with_receipt(&built, || (step(0), step(1)));
        assert_eq!(seen.0.unwrap(), built.unwrap().step(0).unwrap());
        assert_eq!(seen.1, Err(Unproved::WordsDiffer));
        assert_eq!(step(0), Err(Unproved::Unread));
        let refused: Built = Err(Unproved::Flags);
        assert_eq!(with_receipt(&refused, || step(0)), Err(Unproved::Flags));
    });
}

#[test]
fn start_only_on_a_never_written_tail() {
    guest(|g| {
        let first = one(g, 0x1000);
        // The first entry of the epoch: nothing was written to the tail, so the title's first call starts the chain.
        assert_eq!(submit::game_edge(&Ok(first), Tail::UNWRITTEN, at(1, 0)), Ok(Predecessor::Start));
        // Producer Q's first call after the tail exists has no edge to the queue's last entry: never a Start.
        seam_producer(Some(Some(200)));
        let q = one(g, 0x2000);
        assert_eq!(q.step(0).unwrap().pred, None);
        assert_eq!(submit::game_edge(&Ok(q), tail_after(&first, 1), at(2, 0)), Err(Cause::SerialNoEdge.into()));
        // The tail was written by an entry with no game id (a refused call): still not a Start.
        let unnamed = Tail { game: None, ..tail_after(&first, 1) };
        assert_eq!(submit::game_edge(&Ok(q), unnamed, at(2, 0)), Err(Cause::SerialNoEdge.into()));
        assert_eq!(submit::game_edge(&Ok(q), Tail::UNKNOWN, at(2, 0)), Err(Cause::SerialNoEdge.into()));
    });
}

#[test]
fn the_game_edge_must_name_the_queues_last_entry() {
    guest(|g| {
        let first = one(g, 0x1000);
        let second = one(g, 0x2000);
        // The queue ran the entry the game names, in the next sequence.
        assert_eq!(
            submit::game_edge(&Ok(second), tail_after(&first, 4), at(5, 0)),
            Ok(Predecessor::GameSerial(at(4, 0))),
        );
        // It ran another one in between (another producer's call): the edge is crossed.
        seam_producer(Some(Some(200)));
        let other = one(g, 0x3000);
        assert_eq!(
            submit::game_edge(&Ok(second), tail_after(&other, 4), at(5, 0)),
            Err(Cause::SerialCrossed.into()),
        );
        // The queue's last entry has no game id (its call was refused): crossed, never matched.
        let unnamed = Tail { game: None, ..tail_after(&first, 4) };
        assert_eq!(submit::game_edge(&Ok(second), unnamed, at(5, 0)), Err(Cause::SerialCrossed.into()));
        // The tail was never written, but the game names a predecessor.
        assert_eq!(submit::game_edge(&Ok(second), Tail::UNWRITTEN, at(5, 0)), Err(Cause::SerialCrossed.into()));
        // The entries of one call: the one before it in the call, whatever the tail says.
        let items = [(0x4000, 4), (0x5000, 4), (0x6000, 4)];
        let call = build(E, array(g, &items), &accepted(&items)).unwrap();
        for ordinal in 1..3 {
            assert_eq!(
                submit::game_edge(&Ok(call), Tail::UNKNOWN, at(9, ordinal)),
                Ok(Predecessor::GameSerial(at(9, ordinal - 1))),
            );
        }
        assert_eq!(submit::game_edge(&Ok(call), Tail::UNKNOWN, at(9, 3)), Err(Cause::SerialWordsDiffer.into()));
        // A call whose words were refused refuses every entry by that name.
        for (unproved, cause) in [
            (Unproved::Unread, Cause::SerialUnread), (Unproved::WordsDiffer, Cause::SerialWordsDiffer),
            (Unproved::Flags, Cause::SerialFlags),
        ] {
            assert_eq!(submit::game_edge(&Err(unproved), tail_after(&first, 4), at(5, 0)), Err(cause.into()));
            assert_eq!(submit::game_edge(&Err(unproved), Tail::UNWRITTEN, at(5, 1)), Err(cause.into()));
        }
    });
}

#[test]
fn a_replay_enqueue_between_two_game_submits_is_a_gap_in_ue() {
    guest(|g| {
        let first = one(g, 0x1000);
        let second = one(g, 0x2000);
        // Sequence 4 was the first call's; replay enqueued 5 and 6 without any apply; the second call is 7.
        assert_eq!(
            submit::game_edge(&Ok(second), tail_after(&first, 4), at(7, 0)),
            Err(StampRefusal::SequenceGap.into()),
        );
        // The same, an entry behind: no gap.
        assert_eq!(
            submit::game_edge(&Ok(second), tail_after(&first, 4), at(5, 0)),
            Ok(Predecessor::GameSerial(at(4, 0))),
        );
        // A sequence that went back is no successor either.
        assert_eq!(
            submit::game_edge(&Ok(second), tail_after(&first, 4), at(4, 0)),
            Err(StampRefusal::SequenceGap.into()),
        );
    });
}

#[test]
fn host_apply_order_alone_never_proves_an_edge() {
    guest(|g| {
        // Two calls applied one after the other, nothing the game said ties them: a call without game words, a call of
        // another producer. The host's order is only the host's.
        let first = one(g, 0x1000);
        let tail = tail_after(&first, 1);
        assert_eq!(submit::game_edge(&Err(Unproved::Unread), tail, at(2, 0)), Err(Cause::SerialUnread.into()));
        let none = build(E, GameCall::None, &[(0x2000, 4)]);
        assert_eq!(submit::game_edge(&none, tail, at(2, 0)), Err(Cause::SerialUnread.into()));
        seam_producer(Some(Some(300)));
        let other = one(g, 0x3000);
        assert_eq!(submit::game_edge(&Ok(other), tail, at(2, 0)), Err(Cause::SerialNoEdge.into()));
    });
}

#[test]
fn the_tail_is_written_by_every_armed_submission_and_start_is_for_the_first() {
    guest(|g| {
        // Nothing written since the arm.
        assert_eq!(advance_with(E, 4, None), Tail::UNWRITTEN);
        // The entry that was last before this one, whatever it was: a refused call has no game id but is the tail.
        let first = one(g, 0x1000);
        let old = advance_with(E, 5, first.last());
        assert_eq!(old, Tail { written: true, sequence: 4, ordinal: 0, game: None });
        let old = advance_with(E, 6, None);
        assert_eq!(old, tail_after(&first, 5));
        assert_eq!(peek_tail(), Tail { written: true, sequence: 6, ordinal: 0, game: None });
        // A new epoch starts over, whatever a stale epoch wrote.
        assert_eq!(advance_with(E + 1, 7, None), Tail::UNWRITTEN);
        reset();
        assert_eq!(peek_tail(), Tail::UNWRITTEN);
    });
}

#[test]
fn refused_entries_and_stale_prepares_still_advance_the_tail() {
    use crate::gpu::native_pass::clip::stamp::{apply_walks, arm, prepare_call};
    guest(|g| {
        arm(E, true);
        assert_eq!(peek_tail(), Tail::UNWRITTEN);
        // Every entry of this call is refused (there is no command buffer behind it), and the tail still names it.
        let call = packet(g, 0x1000, 4, 0);
        let prepared = prepare_call(GFX, &[(0x1000, 4)], call);
        let named = match &*prepared.ue.borrow() {
            submit::Ue::Run(_) => prepared.ue.borrow().last_game().map(|(_, id)| id),
            _ => panic!("UE runs for an armed graphics submit"),
        };
        assert!(named.is_some());
        apply_walks(5, &prepared, &|_| {});
        assert_eq!(peek_tail(), Tail { written: true, sequence: 5, ordinal: 0, game: named });
        // A call with no game words: the tail is its sequence, with no game id.
        let unread = prepare_call(GFX, &[(0x2000, 4)], GameCall::None);
        apply_walks(6, &unread, &|_| {});
        assert_eq!(peek_tail(), Tail { written: true, sequence: 6, ordinal: 0, game: None });
        // A compute submission is not on the graphics tail.
        let compute = prepare_call(0x20, &[(0x3000, 4)], GameCall::None);
        apply_walks(7, &compute, &|_| {});
        assert_eq!(peek_tail().sequence, 6);
        // A submission prepared with the stamp off, applied armed: written with the apply-time epoch, no game id.
        stop();
        let stale = prepare_call(GFX, &[(0x4000, 4)], packet(g, 0x4000, 4, 0));
        arm(E, true);
        assert_eq!(peek_tail(), Tail::UNWRITTEN);
        apply_walks(9, &stale, &|_| {});
        assert_eq!(peek_tail(), Tail { written: true, sequence: 9, ordinal: 0, game: None });
        stop();
    });
}

#[test]
fn off_is_zero_work() {
    use crate::gpu::native_pass::clip::stamp::{apply_walks, prepare_call};
    guest(|g| {
        stop();
        let before = (peek_tail(), chain_state());
        reset_touched();
        let call = packet(g, 0x1000, 4, 0);
        let prepared = prepare_call(GFX, &[(0x1000, 4)], call);
        apply_walks(3, &prepared, &|_| {});
        assert_eq!(touched(), 0, "the serial feed did work with the stamp off");
        assert_eq!((peek_tail(), chain_state()), before);
        assert!(matches!(*prepared.ue.borrow(), submit::Ue::Off));
        // Armed, the control: the same call does the work.
        crate::gpu::native_pass::clip::stamp::arm(E, true);
        let armed = prepare_call(GFX, &[(0x1000, 4)], call);
        assert!(touched() > 0);
        apply_walks(4, &armed, &|_| {});
        assert!(peek_tail().written);
    });
}

/// Runs `test` with the native pass lifetimes off, whatever other tests installed (the bit is process-wide and nothing
/// clears it): under a lock, the bit cleared for the run and put back after it. A test that finds the bit on again
/// (another test installed the pass meanwhile) runs again; one that never gets a run with it off fails.
fn with_lifetimes_off(test: impl Fn()) {
    use crate::gpu::native_pass::span::{GATE, LIFETIMES};
    static HOLD: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    let _hold = HOLD.lock();
    let was_on = GATE.load(Relaxed) & LIFETIMES;
    struct Back(u32);
    impl Drop for Back {
        fn drop(&mut self) { GATE.fetch_or(self.0, Release); }
    }
    let _back = Back(was_on);
    for _ in 0..50 {
        GATE.fetch_and(!LIFETIMES, AcqRel);
        test();
        if !crate::gpu::native_pass::lifetimes_active() { return; }
    }
    panic!("the lifetimes were turned on during every run: nothing was tested");
}

#[test]
fn a_fiber_switch_with_the_lifetimes_inactive_does_no_work() {
    guest(|g| {
        // The title's fiber hooks (`fiber.rs`) reach `switch` only inside their lifetimes-active branches. A fiber
        // leaving its thread with the native pass off runs `clear_np_fiber`; it must not touch the chain.
        with_lifetimes_off(|| {
            reset();
            seam_producer(Some(Some(100)));
            let first = one(g, 0x1000);
            // A real fiber leaving, with the gate off: the assertion is made inside the run, with the gate checked.
            reset_touched();
            crate::hle::libs::fiber::test_hook_stacks(|nested| {
                if nested { crate::hle::libs::fiber::leave_fibers(); }
            });
            if crate::gpu::native_pass::lifetimes_active() { return; }
            assert_eq!(touched(), 0, "a fiber switch with the lifetimes off touched the chain");
            let next = one(g, 0x2000);
            assert_eq!(next.step(0).unwrap().pred, Some(first.step(0).unwrap().id), "the chain was cleared");
        });
        // The control: `switch` itself ends the chain.
        switch();
        assert_eq!(one(g, 0x3000).step(0).unwrap().pred, None);
    });
}

#[test]
fn each_refusal_counts_under_its_own_name() {
    let name = |cause: Cause| COUNTER_NAMES[cause as usize];
    assert_eq!(name(Cause::SerialUnread), "ue_serial_unread");
    assert_eq!(name(Cause::SerialWordsDiffer), "ue_serial_words_differ");
    assert_eq!(name(Cause::SerialNoEdge), "ue_serial_no_edge");
    assert_eq!(name(Cause::SerialCrossed), "ue_serial_crossed");
    assert_eq!(name(Cause::SerialFlags), "ue_serial_flags");
    assert_eq!(name(Cause::Identity), "ue_identity_ambiguous");
    // They are UE's own causes: SW refuses the entry as the unmapped one, UE counts the name.
    for cause in [Cause::SerialUnread, Cause::SerialWordsDiffer, Cause::SerialNoEdge, Cause::SerialCrossed, Cause::SerialFlags] {
        assert_eq!(Refusal::from(cause).stamp(), StampRefusal::UnmappedEntry);
        assert_eq!(Refusal::from_code(Refusal::from(cause).code()), Refusal::from(cause));
    }
}
