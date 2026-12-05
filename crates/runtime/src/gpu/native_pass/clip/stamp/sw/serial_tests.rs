//! SW's order of one submission's entries: the game receipt against the graphics queue's tail (`chain_order`).

use super::*;
use ue::serial::{GameId, Step, Tail};

const E: u64 = 41;

fn id(call: u64, index: u32) -> GameId { GameId::test(call, index) }

/// The first entry of call `call`, after the last entry of call `pred` (none: the producer's first call).
fn first(call: u64, pred: Option<u64>) -> Step {
    Step { id: id(call, 0), pred: pred.map(|p| id(p, 0)), call_pred: pred.map(|p| id(p, 0)) }
}

fn game(submission: u64, entry: u32, step: Step) -> Option<Option<Occurrence>> {
    Some(Some(Occurrence {
        id: OccurrenceId { submission, entry },
        predecessor: entry.checked_sub(1).map(|entry| OccurrenceId { submission, entry }),
        game: Some(step),
    }))
}

fn test_occurrence(submission: u64, entry: u32) -> Option<Option<Occurrence>> {
    Some(Some(Occurrence {
        id: OccurrenceId { submission, entry },
        predecessor: entry.checked_sub(1).map(|entry| OccurrenceId { submission, entry }),
        game: None,
    }))
}

fn tail(call: u64, sequence: u64) -> Tail {
    Tail { written: true, sequence, ordinal: 0, game: Some(id(call, 0)) }
}

#[test]
fn start_is_for_a_tail_that_was_never_written() {
    let order = |tail| chain_order(E, None, [game(5, 0, first(1, None))].into_iter(), 5, tail);
    assert_eq!(order(Tail::UNWRITTEN), Ok(()));
    // The queue ran entries already (a refused call has no game id, a call of another producer has another one):
    // this producer's first call is no Start.
    assert_eq!(order(tail(9, 4)), Err(StampRefusal::UnmappedEntry));
    assert_eq!(order(Tail { game: None, ..tail(9, 4) }), Err(StampRefusal::UnmappedEntry));
    assert_eq!(order(Tail::UNKNOWN), Err(StampRefusal::UnmappedEntry));
}

#[test]
fn a_game_entry_must_follow_the_entry_the_queue_ran() {
    let order = |tail, sequence| chain_order(
        E, None, [game(sequence, 0, first(2, Some(1)))].into_iter(), sequence, tail,
    );
    assert_eq!(order(tail(1, 4), 5), Ok(()));
    // Another entry ran in between, or the queue's last has no game id.
    assert_eq!(order(tail(9, 4), 5), Err(StampRefusal::UnmappedEntry));
    assert_eq!(order(Tail { game: None, ..tail(1, 4) }, 5), Err(StampRefusal::UnmappedEntry));
    assert_eq!(order(Tail::UNWRITTEN, 5), Err(StampRefusal::UnmappedEntry));
}

#[test]
fn a_replay_enqueue_between_two_game_submits_is_a_gap_in_sw() {
    let order = |tail, sequence| chain_order(
        E, None, [game(sequence, 0, first(2, Some(1)))].into_iter(), sequence, tail,
    );
    // Sequences 5 and 6 were enqueued by replay without any apply.
    assert_eq!(order(tail(1, 4), 7), Err(StampRefusal::SequenceGap));
    assert_eq!(order(tail(1, 4), 4), Err(StampRefusal::SequenceGap));
}

#[test]
fn the_pass_must_be_the_one_accepted_under_this_submission() {
    let entries = || [game(6, 0, first(1, None))].into_iter();
    assert_eq!(chain_order(E, None, entries(), 5, Tail::UNWRITTEN), Err(StampRefusal::UnmappedEntry));
    assert_eq!(chain_order(E, None, entries(), 6, Tail::UNWRITTEN), Ok(()));
}

#[test]
fn the_entries_of_one_call_are_ordered_by_the_call() {
    let second = Step { id: id(1, 1), pred: Some(id(1, 0)), call_pred: None };
    let both = || [game(5, 0, first(1, None)), game(5, 1, second)].into_iter();
    assert_eq!(chain_order(E, None, both(), 5, Tail::UNWRITTEN), Ok(()));
    // The call's own predecessor is proven once for the call: a written tail refuses it whole.
    assert_eq!(chain_order(E, None, both(), 5, tail(9, 4)), Err(StampRefusal::UnmappedEntry));
    // A refused first entry lends no value; the entry after it is still ordered by the call.
    let rest = [None, game(5, 1, Step { call_pred: None, ..second })].into_iter();
    assert_eq!(chain_order(E, None, rest, 5, Tail::UNWRITTEN), Ok(()));
    // An accepted entry without an occurrence is never ordered.
    assert_eq!(chain_order(E, None, [Some(None)].into_iter(), 5, Tail::UNWRITTEN), Err(StampRefusal::UnmappedEntry));
}

#[test]
fn the_test_occurrences_keep_the_chain_of_ids() {
    let tail = Tail::UNKNOWN;
    let run = |previous, entries: Vec<Option<Option<Occurrence>>>| chain_order(E, previous, entries.into_iter(), 1, tail);
    assert_eq!(run(None, vec![test_occurrence(1, 0), test_occurrence(1, 1)]), Ok(()));
    // The entry before this one is not the one the occurrence names.
    assert_eq!(run(Some(OccurrenceId { submission: 1, entry: 7 }), vec![test_occurrence(1, 0)]), Err(StampRefusal::UnmappedEntry));
    assert_eq!(run(None, vec![test_occurrence(1, 0), None, test_occurrence(1, 2)]), Err(StampRefusal::UnmappedEntry));
}
