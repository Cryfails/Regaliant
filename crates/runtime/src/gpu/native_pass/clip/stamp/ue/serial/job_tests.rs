//! The cross-job edge: the kick ring, the group, the link checks, the counters and the refusals by name.

use super::*;
use super::tests::{E, at, guest, packet, tail_after};
use std::sync::atomic::AtomicBool;
use std::time::Duration;

const P: u64 = 0x7000;
const FRAME: u32 = 42;

fn handle(idx: i32) -> u64 { 0x5000 + 0x10 * idx as u64 }
fn group_of(idx: i32) -> u64 { 0x9000 + 0x100 * idx as u64 }

/// What H1 reads for the kick of job `idx` of P, when everything is as the title builds it.
fn kick_words(idx: i32) -> KickWords {
    let prev = if idx > 0 { handle(idx - 1) } else { 0 };
    KickWords {
        g: group_of(idx), p: P, idx, own: handle(idx), prev,
        d_g: group_of(idx), d_h: handle(idx), d_prev: prev, d_value: 0, d_kind: 0,
        mode: 1, frame: FRAME, aux: 9,
    }
}

fn start_words(idx: i32) -> StartWords {
    StartWords { g: group_of(idx), job: true, mode: 1, frame: FRAME, aux: 9 }
}

/// The queue and the title's submits: each submit call is built, judged by the order proof against the queue's tail,
/// and then the queue has run it (as `stamp::apply` writes the tail, refused or not).
struct World {
    g: u64,
    sequence: u64,
    tail: Tail,
}

type Judged = (Built, Verdict<Predecessor>);

impl World {
    fn new(g: u64) -> World { World { g, sequence: 0, tail: Tail::UNWRITTEN } }

    fn submit(&mut self, producer: u64, addr: u64) -> Judged {
        seam_producer(Some(Some(producer)));
        let built = build(E, packet(self.g, addr, 4, 0), &[(addr, 4)]);
        self.sequence += 1;
        let verdict = edge(&built, self.tail, at(self.sequence, 0));
        self.tail = match &built {
            Ok(receipt) => tail_after(receipt, self.sequence),
            Err(_) => Tail { written: true, sequence: self.sequence, ordinal: 0, game: None },
        };
        (built, verdict)
    }

    /// Kick, start, one submit and end of job `idx` on `producer`.
    fn job(&mut self, idx: i32, producer: u64) -> Judged {
        kick_queued(E, &kick_words(idx));
        self.run(idx, producer)
    }

    /// The job's closure, kicked before.
    fn run(&mut self, idx: i32, producer: u64) -> Judged {
        seam_producer(Some(Some(producer)));
        group_start(E, &start_words(idx));
        let judged = self.submit(producer, 0x1000 + 0x100 * idx as u64);
        group_end(E, group_of(idx), true);
        judged
    }
}

fn handoff(built: &Built) -> Option<Handoff> {
    match built {
        Err(Unproved::Handoff(why)) => Some(*why),
        _ => None,
    }
}

fn count(name: &str) -> u64 { count_named(name) }

#[test]
fn a_job_takes_the_last_submit_of_the_job_before_it_across_producers() {
    guest(|g| {
        let mut world = World::new(g);
        for idx in 0..3 { kick_queued(E, &kick_words(idx)); }
        // Job 0 on one producer; jobs 1 and 2 on others (the pool's fibers).
        let (first, verdict) = world.run(0, 100);
        assert_eq!(verdict, Ok(Predecessor::Start));
        let (second, verdict) = world.run(1, 200);
        assert_eq!(verdict, Ok(Predecessor::GameSerial(at(1, 0))));
        assert_eq!(second.as_ref().unwrap().step(0).unwrap().pred, first.unwrap().last().map(|(_, id)| id));
        let (_, verdict) = world.run(2, 300);
        assert_eq!(verdict, Ok(Predecessor::GameSerial(at(2, 0))));
        assert_eq!(count("ue_serial_handoff_prev_open"), 0);
    });
}

#[test]
fn only_the_first_submit_of_a_group_takes_the_link() {
    guest(|g| {
        let mut world = World::new(g);
        kick_queued(E, &kick_words(0));
        kick_queued(E, &kick_words(1));
        world.run(0, 100);
        seam_producer(Some(Some(200)));
        group_start(E, &start_words(1));
        let (first, verdict) = world.submit(200, 0x2000);
        assert_eq!(verdict, Ok(Predecessor::GameSerial(at(1, 0))));
        let (second, verdict) = world.submit(200, 0x2100);
        // The second submit follows the first on the producer's chain, not the job before.
        assert_eq!(second.as_ref().unwrap().step(0).unwrap().pred, first.unwrap().last().map(|(_, id)| id));
        assert_eq!(verdict, Ok(Predecessor::GameSerial(at(2, 0))));
        assert_eq!(count("ue_serial_submits_idx1"), 2);
    });
}

#[test]
fn the_frames_first_job_refuses_no_edge_once_the_tail_is_written() {
    guest(|g| {
        let mut world = World::new(g);
        // The epoch's first kick has nothing before it on the queue: a Start.
        let (_, verdict) = world.job(0, 100);
        assert_eq!(verdict, Ok(Predecessor::Start));
        // The next frame's kick 0: the queue ran something already, and no game word links the frame to it.
        kick_queued(E, &KickWords { frame: FRAME + 1, ..kick_words(0) });
        seam_producer(Some(Some(300)));
        group_start(E, &StartWords { frame: FRAME + 1, ..start_words(0) });
        let (built, verdict) = world.submit(300, 0x3000);
        assert!(built.is_ok());
        assert_eq!(verdict, Err(Cause::SerialNoEdge.into()));
        assert_eq!(count("ue_serial_no_edge_frame_first"), 1);
        // Its second job links to it as usual.
        group_end(E, group_of(0), true);
        kick_queued(E, &KickWords { frame: FRAME + 1, ..kick_words(1) });
        seam_producer(Some(Some(400)));
        group_start(E, &StartWords { frame: FRAME + 1, ..start_words(1) });
        let (_, verdict) = world.submit(400, 0x4000);
        assert_eq!(verdict, Ok(Predecessor::GameSerial(at(2, 0))));
    });
}

/// A closed record of job 0, a kick of job 1 as `words` say, and job 1's first submit.
fn broken_link(kick_1: KickWords, close_0: bool) -> Option<Handoff> {
    let mut result = None;
    guest(|g| {
        let mut world = World::new(g);
        kick_queued(E, &kick_words(0));
        kick_queued(E, &kick_1);
        seam_producer(Some(Some(100)));
        group_start(E, &start_words(0));
        world.submit(100, 0x1000);
        if close_0 { group_end(E, group_of(0), true); }
        seam_producer(Some(Some(200)));
        group_start(E, &StartWords { g: kick_1.g, ..start_words(1) });
        let (built, _) = world.submit(200, 0x2000);
        result = handoff(&built);
        if result.is_some() { assert_eq!(built.err().unwrap().cause(), Cause::SerialHandoff); }
    });
    result
}

#[test]
fn each_broken_link_refuses_ue_serial_handoff_by_its_own_name() {
    let good = kick_words(1);
    let cases: [(&str, KickWords, Handoff); 11] = [
        ("wrong prev handle in the descriptor", KickWords { d_prev: handle(7), ..good }, Handoff::Link),
        ("the vector's prev is not the descriptor's", KickWords { prev: handle(7), ..good }, Handoff::Link),
        ("the descriptor's handle is not the vector's", KickWords { d_h: handle(9), ..good }, Handoff::Link),
        ("a wait value", KickWords { d_value: 1, ..good }, Handoff::Link),
        ("a wait kind", KickWords { d_kind: 2, ..good }, Handoff::Link),
        ("the descriptor's group is not G", KickWords { d_g: 0x1234, ..good }, Handoff::Link),
        ("an idx gap", KickWords { idx: 3, own: handle(3), d_h: handle(3), prev: handle(2), d_prev: handle(2), ..good }, Handoff::PrevMissing),
        ("a different P", KickWords { p: P + 0x1000, ..good }, Handoff::PrevMissing),
        ("a different frame", KickWords { frame: FRAME + 1, ..good }, Handoff::Frame),
        ("idx 16", KickWords { idx: 16, ..good }, Handoff::Idx),
        ("a negative idx", KickWords { idx: -1, ..good }, Handoff::Idx),
    ];
    for (case, kick, want) in cases {
        let got = broken_link(kick, true);
        // The frame word of the kick and of the group start are the same words (G+4): a kick with another frame word
        // never matches the start's.
        assert_eq!(got, Some(want), "{case}");
    }
    assert_eq!(broken_link(good, false), Some(Handoff::PrevOpen), "group N-1 not closed");
    assert_eq!(broken_link(good, true), None, "the control: all words as the title builds them");
    for why in Handoff::ALL {
        assert!(count(&format!("ue_serial_handoff_{}", why.name())) != u64::MAX, "{why:?} has a counter");
    }
}

#[test]
fn a_kick_the_ring_does_not_hold_or_holds_twice_refuses_by_name() {
    guest(|g| {
        let mut world = World::new(g);
        // No record for G at all.
        group_start(E, &start_words(0));
        let (built, _) = world.submit(100, 0x1000);
        assert_eq!(handoff(&built), Some(Handoff::NoKick));
        group_end(E, group_of(0), true);
        // Two records for G.
        kick_queued(E, &kick_words(1));
        kick_queued(E, &kick_words(1));
        group_start(E, &start_words(1));
        let (built, _) = world.submit(100, 0x1100);
        assert_eq!(handoff(&built), Some(Handoff::TwoKicks));
        group_end(E, group_of(1), true);
        // The record is not open any more once its group started.
        kick_queued(E, &kick_words(2));
        group_start(E, &start_words(2));
        group_end(E, group_of(2), true);
        group_start(E, &start_words(2));
        let (built, _) = world.submit(100, 0x1200);
        assert_eq!(handoff(&built), Some(Handoff::NotOpen));
        group_end(E, group_of(2), true);
        // The mode word differs between the kick and the start.
        kick_queued(E, &kick_words(3));
        group_start(E, &StartWords { mode: 0, ..start_words(3) });
        let (built, _) = world.submit(100, 0x1300);
        assert_eq!(handoff(&built), Some(Handoff::Mode));
    });
}

#[test]
fn a_full_ring_refuses_the_next_kick_and_its_group() {
    guest(|g| {
        let mut world = World::new(g);
        // Sixteen kicks that do not retire each other (idx 1.., no kick 0 to retire them).
        for n in 0..RING as u64 {
            kick_queued(E, &KickWords { g: 0xa000 + 0x100 * n, d_g: 0xa000 + 0x100 * n, ..kick_words(1) });
        }
        assert_eq!(count("ue_serial_kick_ring_full"), 0);
        kick_queued(E, &kick_words(2));
        assert_eq!(count("ue_serial_kick_ring_full"), 1);
        group_start(E, &start_words(2));
        let (built, _) = world.submit(100, 0x1000);
        assert_eq!(handoff(&built), Some(Handoff::NoKick));
    });
}

#[test]
fn a_previous_group_that_submitted_nothing_or_was_poisoned_refuses_by_name() {
    guest(|g| {
        let mut world = World::new(g);
        // Job 0 submits nothing: its group closes empty.
        kick_queued(E, &kick_words(0));
        kick_queued(E, &kick_words(1));
        kick_queued(E, &kick_words(2));
        seam_producer(Some(Some(100)));
        group_start(E, &start_words(0));
        group_end(E, group_of(0), true);
        seam_producer(Some(Some(200)));
        group_start(E, &start_words(1));
        let (built, _) = world.submit(200, 0x2000);
        assert_eq!(handoff(&built), Some(Handoff::PrevEmpty));
        assert_eq!(count("ue_serial_groups_empty"), 1);
        // Job 1 ends after a fiber switch cleared its group: poisoned, and job 2 refuses.
        switch();
        group_end(E, group_of(1), true);
        seam_producer(Some(Some(300)));
        group_start(E, &start_words(2));
        let (built, _) = world.submit(300, 0x3000);
        assert_eq!(handoff(&built), Some(Handoff::PrevPoisoned));
        assert_eq!(count("ue_serial_c3_clears_in_group"), 1);
        assert_eq!(count("ue_serial_groups_poisoned"), 1);
    });
}

#[test]
fn an_unproven_last_call_poisons_the_group() {
    guest(|g| {
        let mut world = World::new(g);
        kick_queued(E, &kick_words(0));
        kick_queued(E, &kick_words(1));
        world.run(0, 100);
        seam_producer(Some(Some(200)));
        group_start(E, &start_words(1));
        let (_, verdict) = world.submit(200, 0x2000);
        assert_eq!(verdict, Ok(Predecessor::GameSerial(at(1, 0))));
        // The group's last call is one whose flags the title set: unproven, and the queue ran it all the same.
        let flagged = build(E, packet(g, 0x2100, 4, 1), &[(0x2100, 4)]);
        assert_eq!(flagged.err(), Some(Unproved::Flags));
        world.sequence = 2;
        world.tail = Tail { written: true, sequence: 2, ordinal: 0, game: None };
        group_end(E, group_of(1), true);
        kick_queued(E, &kick_words(2));
        seam_producer(Some(Some(300)));
        group_start(E, &start_words(2));
        let (built, _) = world.submit(300, 0x3000);
        assert_eq!(handoff(&built), Some(Handoff::PrevPoisoned));
        assert_eq!(count("ue_serial_c3_clears_in_group"), 1);
    });
}

#[test]
fn an_unproven_first_call_spends_the_groups_one_shot_link() {
    guest(|g| {
        let mut world = World::new(g);
        kick_queued(E, &kick_words(0));
        kick_queued(E, &kick_words(1));
        world.run(0, 100);
        seam_producer(Some(Some(200)));
        group_start(E, &start_words(1));
        let flagged = build(E, packet(g, 0x2000, 4, 1), &[(0x2000, 4)]);
        assert_eq!(flagged.err(), Some(Unproved::Flags));
        world.sequence = 1;
        world.tail = Tail { written: true, sequence: 2, ordinal: 0, game: None };
        world.sequence = 2;
        // The next call is not the group's first any more: it takes no link (the tail is not what the link names).
        let (built, verdict) = world.submit(200, 0x2100);
        assert_eq!(built.unwrap().step(0).unwrap().pred, None);
        assert_eq!(verdict, Err(Cause::SerialNoEdge.into()));
        assert_eq!(count("ue_serial_no_edge_in_group"), 1);
    });
}

#[test]
fn direct_mode_keeps_the_producers_chain() {
    guest(|g| {
        let mut world = World::new(g);
        let before = chain_state();
        let direct = StartWords { job: false, ..start_words(0) };
        seam_producer(Some(Some(100)));
        group_start(E, &direct);
        let (first, verdict) = world.submit(100, 0x1000);
        assert_eq!(verdict, Ok(Predecessor::Start));
        group_end(E, group_of(0), false);
        // The chain was not reset: no generation bump, and the next kick on the same producer chains.
        group_start(E, &StartWords { g: group_of(1), ..direct });
        let (_, verdict) = world.submit(100, 0x1100);
        assert_eq!(verdict, Ok(Predecessor::GameSerial(at(1, 0))));
        assert_eq!(chain_state().0, before.0);
        assert_eq!(first.unwrap().step(0).unwrap().id.generation, before.0);
        // Another producer has no edge to it.
        group_start(E, &StartWords { g: group_of(2), ..direct });
        let (_, verdict) = world.submit(200, 0x1200);
        assert_eq!(verdict, Err(Cause::SerialNoEdge.into()));
        assert_eq!(count("ue_serial_groups_direct"), 3);
        assert_eq!(count("ue_serial_groups_job"), 0);
        assert_eq!(count("ue_serial_no_edge_chain"), 1);
        // An open record for a direct group's G contradicts the path: counted.
        kick_queued(E, &kick_words(5));
        group_start(E, &StartWords { g: group_of(5), ..direct });
        assert_eq!(count("ue_serial_mode_disagree"), 1);
    });
}

#[test]
fn a_fiber_switch_clears_the_group_with_the_chain() {
    guest(|g| {
        let mut world = World::new(g);
        kick_queued(E, &kick_words(0));
        kick_queued(E, &kick_words(1));
        world.run(0, 100);
        seam_producer(Some(Some(200)));
        group_start(E, &start_words(1));
        switch();
        let (built, verdict) = world.submit(200, 0x2000);
        // The group is gone: no handoff, the producer's chain starts again, and the order proof refuses it.
        assert!(built.is_ok());
        assert_eq!(built.unwrap().step(0).unwrap().pred, None);
        assert_eq!(verdict, Err(Cause::SerialNoEdge.into()));
    });
}

#[test]
fn a_group_applies_only_while_its_producer_and_generation_match() {
    guest(|g| {
        let mut world = World::new(g);
        kick_queued(E, &kick_words(0));
        kick_queued(E, &kick_words(1));
        world.run(0, 100);
        // H2 on producer 200, the call on another producer: the link is not taken.
        seam_producer(Some(Some(200)));
        group_start(E, &start_words(1));
        let (built, verdict) = world.submit(300, 0x2000);
        assert_eq!(built.unwrap().step(0).unwrap().pred, None);
        assert_eq!(verdict, Err(Cause::SerialNoEdge.into()));
        // H3 on the producer the group started on, with the chain on another: poisoned.
        seam_producer(Some(Some(200)));
        group_end(E, group_of(1), true);
        kick_queued(E, &kick_words(2));
        seam_producer(Some(Some(200)));
        group_start(E, &start_words(2));
        let (built, _) = world.submit(200, 0x3000);
        assert_eq!(handoff(&built), Some(Handoff::PrevPoisoned));
    });
}

#[test]
fn group_start_resets_the_chain_and_bumps_its_generation() {
    guest(|g| {
        let mut world = World::new(g);
        kick_queued(E, &kick_words(0));
        let (first, _) = world.submit(100, 0x1000);
        let (generation, calls, last) = chain_state();
        assert_eq!(last, first.unwrap().last().map(|(_, id)| id));
        seam_producer(Some(Some(100)));
        group_start(E, &start_words(0));
        let after = chain_state();
        assert_eq!(after.0, generation + 1);
        assert_eq!(after.1, calls);
        assert_eq!(after.2, None);
        // The id of the next call carries the new generation.
        let (next, _) = world.submit(100, 0x1100);
        assert_eq!(next.unwrap().step(0).unwrap().id.generation, generation + 1);
    });
}

#[test]
fn a_record_of_another_epoch_is_not_read_and_a_new_arm_clears_the_ring() {
    guest(|g| {
        let mut world = World::new(g);
        kick_queued(E, &kick_words(0));
        // The stamp re-armed with another epoch: the record carries the old one.
        seam_producer(Some(Some(100)));
        group_start(E + 1, &start_words(0));
        let built = build(E + 1, packet(world.g, 0x1000, 4, 0), &[(0x1000, 4)]);
        assert_eq!(handoff(&built), Some(Handoff::NoKick));
        reset();
        assert!(KICKS.iter().all(|slot| slot.seq.load(Relaxed) == 0));
        assert_eq!(count("ue_serial_kicks"), 0);
    });
}

#[test]
fn kick_zero_retires_its_ps_records_and_other_frames_closed_ones() {
    guest(|g| {
        let mut world = World::new(g);
        // Frame 42: P's jobs 0 and 1 run and close; another P has an open kick.
        kick_queued(E, &kick_words(0));
        kick_queued(E, &kick_words(1));
        world.run(0, 100);
        world.run(1, 100);
        let other = KickWords { p: P + 0x2000, g: 0xb000, d_g: 0xb000, frame: FRAME, ..kick_words(1) };
        kick_queued(E, &other);
        let live = || scan(E).unwrap().iter().filter(|(_, kick)| kick.is_some()).count();
        assert_eq!(live(), 3);
        // Frame 43's kick 0 on another P: retires the closed records of frame 42 (other frame), keeps the open one,
        // and counts the other P's open kick.
        kick_queued(E, &KickWords { p: P + 0x4000, frame: FRAME + 1, g: 0xc000, d_g: 0xc000, ..kick_words(0) });
        assert_eq!(count("ue_serial_idx0_other_open"), 1);
        let ring = scan(E).unwrap();
        let kept: Vec<u64> = ring.iter().filter_map(|(_, kick)| kick.map(|k| k.g)).collect();
        assert!(kept.contains(&0xb000) && kept.contains(&0xc000) && kept.len() == 2, "{kept:x?}");
        // Its own P coming round again retires the P's records whatever their state.
        kick_queued(E, &kick_words(1));
        kick_queued(E, &KickWords { frame: FRAME + 2, ..kick_words(0) });
        let ring = scan(E).unwrap();
        assert!(ring.iter().all(|(_, kick)| kick.is_none_or(|k| k.p != P || k.frame == FRAME + 2)));
    });
}

#[test]
fn two_records_for_the_previous_job_refuse() {
    guest(|g| {
        let mut world = World::new(g);
        kick_queued(E, &kick_words(0));
        // A second kick 0 of the same P, same handle, another group (a record that should not exist).
        kick_queued(E, &KickWords { g: 0xd000, d_g: 0xd000, ..kick_words(0) });
        // The second kick 0 retired the first (same P): one record remains, and a clean pair links.
        assert_eq!(scan(E).unwrap().iter().filter(|(_, kick)| kick.is_some()).count(), 1);
        // Force the duplicate in another slot of the ring directly.
        let ring = scan(E).unwrap();
        let free = ring.iter().position(|(_, kick)| kick.is_none()).unwrap();
        let record = Kick { g: 0xe000, ..ring.iter().find_map(|(_, kick)| *kick).unwrap() };
        store(E, free, ring[free].0, &record).unwrap();
        kick_queued(E, &kick_words(1));
        seam_producer(Some(Some(100)));
        group_start(E, &start_words(1));
        let (built, _) = world.submit(100, 0x1000);
        assert_eq!(handoff(&built), Some(Handoff::PrevTwo));
    });
}

#[test]
fn a_busy_slot_refuses_and_nothing_waits() {
    guest(|g| {
        let mut world = World::new(g);
        kick_queued(E, &kick_words(0));
        kick_queued(E, &kick_words(1));
        world.run(0, 100);
        // A writer holds slot 5 (its low sequence bit set) and does not come back.
        let held = KICKS[5].seq.load(Relaxed);
        KICKS[5].seq.store(held | 1, Relaxed);
        let done = std::sync::Arc::new(AtomicBool::new(false));
        let flag = done.clone();
        let worker = std::thread::spawn(move || {
            seam_producer(Some(Some(200)));
            kick_queued(E, &kick_words(2));
            group_start(E, &start_words(1));
            let built = build(E, packet(g, 0x2000, 4, 0), &[(0x2000, 4)]);
            group_end(E, group_of(1), true);
            flag.store(true, Relaxed);
            handoff(&built)
        });
        let started = std::time::Instant::now();
        while !done.load(Relaxed) {
            assert!(started.elapsed() < Duration::from_secs(10), "a hook or the first submit waited on a busy slot");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(worker.join().unwrap(), Some(Handoff::Busy));
        assert_eq!(count("ue_serial_kick_busy"), 1);
        assert_eq!(count("ue_serial_handoff_busy"), 1);
        KICKS[5].seq.store(held, Relaxed);
    });
}

#[test]
fn a_slot_read_while_it_is_written_is_never_torn() {
    guest(|_| {
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        // Records stored so far. A writer thread can start late on a loaded machine; the reader's pass count must not
        // run out before there is anything to read.
        let stored = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let writers: Vec<_> = (0..2u64).map(|which| {
            let stop = stop.clone();
            let stored = stored.clone();
            std::thread::spawn(move || {
                let mut n = 1u64;
                while !stop.load(Relaxed) {
                    // Every word of a record carries the same number.
                    let record = Kick {
                        g: n, p: n, idx: (n & 7) as i32, own: n, prev: n, frame: n as u32, mode: n as u32, aux: n as u32,
                        state: OPEN, bad: None, last: None,
                    };
                    let Ok(ring) = scan(E) else { continue };
                    let at = which as usize * 3;
                    if store(E, at, ring[at].0, &record).is_ok() { stored.fetch_add(1, Relaxed); }
                    n += 1;
                }
            })
        }).collect();
        let mut seen = 0;
        let started = std::time::Instant::now();
        let mut passes = 0u64;
        // At least 200_000 passes, and on until a record has been read (or ten seconds).
        while passes < 200_000 || (seen == 0 && started.elapsed() < Duration::from_secs(10)) {
            passes += 1;
            let Ok(ring) = scan(E) else { continue };
            for (_, kick) in ring.iter() {
                let Some(kick) = kick else { continue };
                assert!(kick.g == kick.p && kick.g == kick.own && kick.g == kick.prev && kick.frame == kick.g as u32,
                    "a torn record: {kick:?}");
                seen += 1;
            }
        }
        stop.store(true, Relaxed);
        for writer in writers { writer.join().unwrap(); }
        assert!(seen > 0, "the reader never saw a record: {passes} passes, {} records stored", stored.load(Relaxed));
    });
}

#[test]
fn the_counters_count_what_the_kicks_and_groups_did() {
    guest(|g| {
        let mut world = World::new(g);
        // Frame 42 has three kicks, frame 43 two.
        for idx in 0..3 { kick_queued(E, &kick_words(idx)); }
        for idx in 0..2 { kick_queued(E, &KickWords { frame: FRAME + 1, g: 0xf000 + idx as u64 * 0x100, d_g: 0xf000 + idx as u64 * 0x100, ..kick_words(idx) }); }
        assert_eq!(count("ue_serial_kicks"), 5);
        assert_eq!(count("ue_serial_frames"), 2);
        assert_eq!(count("ue_serial_idx_max"), 2);
        let mut row = String::new();
        append_counters(&mut row);
        assert!(row.contains(" ue_serial_kicks_frame_max=3"), "{row}");
        assert!(row.contains(" ue_serial_kicks=5"), "{row}");
        assert!(row.contains(" ue_serial_submits_idx0=0"), "{row}");
        assert!(row.contains(" ue_serial_handoff_prev_poisoned=0"), "{row}");
        // A refused submit call inside a group, and one outside.
        submit_failed();
        assert_eq!(count("ue_serial_gfx_negative_in_group"), 0);
        seam_producer(Some(Some(100)));
        group_start(E, &start_words(0));
        submit_failed();
        assert_eq!(count("ue_serial_gfx_negative_in_group"), 1);
        // A submit whose producer is none ends the chain: a C3 clear inside the open group.
        seam_producer(Some(None));
        let _ = build(E, packet(g, 0x1000, 4, 0), &[(0x1000, 4)]);
        assert_eq!(count("ue_serial_producer_none"), 1);
        assert_eq!(count("ue_serial_c3_clears_in_group"), 1);
        // A fiber switch while the group is open is another, counted when the group ends.
        switch();
        group_end(E, group_of(0), true);
        assert_eq!(count("ue_serial_c3_clears_in_group"), 2);
        // Idx 5 and 40 (past the vector) land in their buckets.
        kick_queued(E, &KickWords { idx: 5, g: 0xf800, d_g: 0xf800, own: handle(5), d_h: handle(5), prev: handle(4), d_prev: handle(4), ..kick_words(5) });
        assert_eq!(count("ue_serial_idx_max"), 5);
        kick_queued(E, &KickWords { idx: 40, g: 0xf900, d_g: 0xf900, ..kick_words(5) });
        assert_eq!(count("ue_serial_idx_max"), 40);
    });
}

#[test]
fn off_is_zero_the_failed_submit_hook_does_nothing_with_the_stamp_off() {
    guest(|_| {
        crate::gpu::native_pass::clip::stamp::stop();
        reset_touched();
        crate::gpu::native_pass::clip::stamp::submit_failed();
        assert_eq!(touched(), 0);
        assert_eq!(count("ue_serial_gfx_negative_in_group"), 0);
    });
}
