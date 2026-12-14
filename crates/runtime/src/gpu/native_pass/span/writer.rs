//! Producer order behind the encoder state book.
//!
//! The book keeps one state per encoder generation and trusts the order of its observations only while one producer
//! (a fiber lifetime, or a thread lifetime outside a fiber) makes them. A later observation by another producer is
//! accepted here only on one of two proofs, each a fact the port itself recorded:
//!
//! * `SameThread`: the last accepted observation and this one ran on one OS thread. A thread runs one fiber at a time
//!   and each hook returns before the next starts, so program order is the order of the title's own calls.
//! * `Retired`: the earlier producer was finalized before this observation, so it can make no later one.
//!
//! Anything else stays refused as `ambiguous_writer_order`, and so does an observation with no producer. A producer
//! that comes back after the generation moved on is refused by the same rule, because the generation then names the
//! newer producer. A refusal and a handoff are counted per window, and the first refusal keeps both producers and
//! threads, so a live row names the pair instead of a bare loss. Handling evidence only: nothing here records,
//! completes, transfers or presents GPU work.

use std::sync::atomic::{AtomicU64, Ordering::*};

/// Retired producers kept for the proof. A retirement older than this many later ones is forgotten, which refuses
/// (never admits) the handoff.
const RETIRED_RING: usize = 256;
static RETIRED: [AtomicU64; RETIRED_RING] = [const { AtomicU64::new(0) }; RETIRED_RING];
static RETIRED_NEXT: AtomicU64 = AtomicU64::new(0);

/// A producer's lifetime ended: a fiber was finalized or restarted, or a thread exited. Producer ids are never reused.
pub(in crate::gpu::native_pass) fn note_retired(producer: u64) {
    if producer != 0 {
        let at = RETIRED_NEXT.fetch_add(1, Relaxed) as usize % RETIRED_RING;
        RETIRED[at].store(producer, Release);
    }
}

/// Whether `producer` is still remembered as retired. One bounded pass, taken only when an observation changes producer.
pub(in crate::gpu::native_pass) fn retired(producer: u64) -> bool {
    producer != 0 && RETIRED.iter().any(|cell| cell.load(Acquire) == producer)
}

/// The calling OS thread's lifetime serial, or 0 once its thread-local is gone (no thread proof then).
pub(in crate::gpu::native_pass) fn thread() -> u64 {
    super::THREAD_LIFETIME.try_with(|thread| thread.0).unwrap_or(0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct Seen {
    pub producer: u64,
    pub thread: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum Order {
    Same,
    SameThread,
    Retired,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum Refusal {
    NoProducer,
    Unordered,
}

impl Refusal {
    fn name(self) -> &'static str {
        match self {
            Self::NoProducer => "no_producer",
            Self::Unordered => "unordered",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum Site {
    Setter,
    Reader,
}

/// What the caller can show about an observation beyond its producer: its thread, which book call it is, and whether a
/// producer is known to be finished.
pub(in crate::gpu::native_pass) struct Witness<'a> {
    pub thread: u64,
    pub site: Site,
    pub retired: &'a dyn Fn(u64) -> bool,
}

/// `prior` is the last accepted observation of an encoder generation (producer 0: none yet), `now` the one being judged.
pub(in crate::gpu::native_pass) fn judge(
    prior: Seen, now: Seen, retired: impl Fn(u64) -> bool,
) -> Result<Order, Refusal> {
    if now.producer == 0 {
        Err(Refusal::NoProducer)
    } else if prior.producer == 0 || prior.producer == now.producer {
        Ok(Order::Same)
    } else if now.thread != 0 && prior.thread == now.thread {
        Ok(Order::SameThread)
    } else if retired(prior.producer) {
        Ok(Order::Retired)
    } else {
        Err(Refusal::Unordered)
    }
}

// Per-window tallies as `(epoch << 32) | count`. An older epoch's late write is dropped, a newer one restarts the cell.
const REFUSED_NO_PRODUCER: usize = 0;
const REFUSED_UNORDERED: usize = 1;
const HANDED_SAME_THREAD: usize = 2;
const HANDED_RETIRED: usize = 3;
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

// The first refusal of a window: producer pair, thread pair and the encoder. `CLAIM` picks the one writer for an
// epoch, `READY` publishes its words.
const FIRST_WORDS: usize = 6;
static CLAIM: AtomicU64 = AtomicU64::new(0);
static READY: AtomicU64 = AtomicU64::new(0);
static FIRST: [AtomicU64; FIRST_WORDS] = [const { AtomicU64::new(0) }; FIRST_WORDS];

fn bump(cell: &AtomicU64, epoch: u64) {
    let _ = cell.fetch_update(Relaxed, Relaxed, |word| {
        if word >> 32 > epoch {
            None
        } else if word >> 32 == epoch {
            (word as u32 != u32::MAX).then_some(word + 1)
        } else {
            Some((epoch << 32) | 1)
        }
    });
}

fn count(cell: &AtomicU64, epoch: u64) -> u64 {
    let word = cell.load(Relaxed);
    if word >> 32 == epoch { u64::from(word as u32) } else { 0 }
}

/// A proved handoff. `Same` is the ordinary single-producer path and counts nothing.
pub(in crate::gpu::native_pass) fn note_order(epoch: u64, order: Order) {
    match order {
        Order::Same => {}
        Order::SameThread => bump(&COUNTS[HANDED_SAME_THREAD], epoch),
        Order::Retired => bump(&COUNTS[HANDED_RETIRED], epoch),
    }
}

/// A refused observation, named once per generation by the book's sticky invalid mark.
pub(in crate::gpu::native_pass) fn note_refused(
    epoch: u64, site: Site, encoder: u64, prior: Seen, now: Seen, why: Refusal, prior_retired: bool,
) {
    bump(&COUNTS[match why {
        Refusal::NoProducer => REFUSED_NO_PRODUCER,
        Refusal::Unordered => REFUSED_UNORDERED,
    }], epoch);
    if epoch != 0 && CLAIM.fetch_max(epoch, AcqRel) < epoch {
        let kind = (site as u64) << 8 | why as u64 | u64::from(prior_retired) << 16;
        for (cell, word) in FIRST.iter().zip([kind, encoder, prior.producer, now.producer, prior.thread, now.thread]) {
            cell.store(word, Relaxed);
        }
        READY.store(epoch, Release);
    }
}

/// Whether window `epoch` has a refusal or a handoff to name.
pub(in crate::gpu::native_pass) fn seen(epoch: u64) -> bool {
    COUNTS.iter().any(|cell| count(cell, epoch) != 0)
}

/// The window's tally and its first refusal, or none when the window had neither.
pub(in crate::gpu::native_pass) fn render(epoch: u64) -> Option<String> {
    if !seen(epoch) {
        return None;
    }
    let tally = |at: usize| count(&COUNTS[at], epoch);
    let mut row = format!(
        "writer_order refused_no_producer={} refused_unordered={} handed_same_thread={} handed_retired={}",
        tally(REFUSED_NO_PRODUCER), tally(REFUSED_UNORDERED), tally(HANDED_SAME_THREAD), tally(HANDED_RETIRED),
    );
    if READY.load(Acquire) == epoch {
        let [kind, encoder, prior, now, prior_thread, now_thread] = std::array::from_fn(|at| FIRST[at].load(Relaxed));
        // A newer window's winner may have started on the words: name nothing rather than a mixed row.
        if CLAIM.load(Acquire) == epoch {
            let cause = if kind & 0xff == Refusal::NoProducer as u64 { Refusal::NoProducer } else { Refusal::Unordered };
            let site = if kind >> 8 & 0xff == Site::Setter as u64 { "setter" } else { "reader" };
            row.push_str(&format!(
                " first_site={site} first_cause={} encoder={encoder:#x} prior={prior:#x}@{prior_thread:#x} \
                 now={now:#x}@{now_thread:#x} prior_retired={}",
                cause.name(), u8::from(kind >> 16 & 1 != 0),
            ));
        }
    }
    Some(row)
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: Seen = Seen { producer: 4, thread: 10 };
    const NEVER: fn(u64) -> bool = |_| false;

    #[test]
    fn the_same_producer_and_the_first_observation_need_no_proof() {
        assert_eq!(judge(A, A, NEVER), Ok(Order::Same));
        assert_eq!(judge(Seen { producer: 0, thread: 0 }, Seen { producer: 8, thread: 11 }, NEVER), Ok(Order::Same));
    }

    #[test]
    fn another_thread_with_no_retirement_stays_refused() {
        assert_eq!(judge(A, Seen { producer: 8, thread: 11 }, NEVER), Err(Refusal::Unordered));
        // An unknown thread on either side proves nothing.
        assert_eq!(judge(A, Seen { producer: 8, thread: 0 }, NEVER), Err(Refusal::Unordered));
        assert_eq!(
            judge(Seen { producer: 4, thread: 0 }, Seen { producer: 8, thread: 0 }, NEVER), Err(Refusal::Unordered),
        );
    }

    #[test]
    fn no_producer_is_refused_even_on_the_proved_thread_or_after_a_retirement() {
        let none = Seen { producer: 0, thread: 10 };
        assert_eq!(judge(A, none, |_| true), Err(Refusal::NoProducer));
        assert_eq!(judge(Seen { producer: 0, thread: 0 }, none, |_| true), Err(Refusal::NoProducer));
    }

    #[test]
    fn one_thread_or_a_retired_predecessor_proves_the_handoff() {
        assert_eq!(judge(A, Seen { producer: 8, thread: 10 }, NEVER), Ok(Order::SameThread));
        assert_eq!(judge(A, Seen { producer: 8, thread: 11 }, |who| who == 4), Ok(Order::Retired));
        // Only the earlier producer's retirement counts, not the observer's own or an unrelated one.
        assert_eq!(judge(A, Seen { producer: 8, thread: 11 }, |who| who == 8), Err(Refusal::Unordered));
        assert_eq!(judge(A, Seen { producer: 8, thread: 11 }, |who| who == 5), Err(Refusal::Unordered));
    }

    #[test]
    fn the_retirement_ring_remembers_recent_producers_and_forgets_the_oldest() {
        let base = 0x7000_0000_0000;
        assert!(!retired(base + 1));
        note_retired(base + 1);
        assert!(retired(base + 1));
        note_retired(0);
        assert!(!retired(0));
        // A full lap of later retirements overwrites it: the proof is lost, so the handoff is refused.
        for n in 0..RETIRED_RING as u64 {
            note_retired(base + 0x1000 + n);
        }
        assert!(!retired(base + 1));
        assert!(retired(base + 0x1000 + RETIRED_RING as u64 - 1));
    }

    // One test owns the window cells: they are process-wide, and an epoch only ever moves them forward.
    #[test]
    fn the_window_names_its_tally_and_first_refusal_and_nothing_for_another_window() {
        // A late write of an older window cannot change a newer window.
        let early = 0x6000_0101;
        note_refused(early + 1, Site::Reader, 0x20, A, Seen { producer: 8, thread: 11 }, Refusal::Unordered, true);
        note_refused(early, Site::Setter, 0x10, A, Seen { producer: 8, thread: 11 }, Refusal::Unordered, false);
        assert_eq!(render(early), None);
        let row = render(early + 1).unwrap();
        assert!(row.contains("first_site=reader") && row.contains("encoder=0x20") && row.contains("prior_retired=1"), "{row}");

        let epoch = 0x6000_0201;
        assert!(!seen(epoch));
        assert_eq!(render(epoch), None);
        note_order(epoch, Order::Same);
        assert_eq!(render(epoch), None);
        note_order(epoch, Order::SameThread);
        note_order(epoch, Order::Retired);
        note_refused(epoch, Site::Setter, 0x1020a058b8, A, Seen { producer: 8, thread: 11 }, Refusal::Unordered, false);
        // A later refusal in the window counts but does not replace the first.
        note_refused(epoch, Site::Reader, 0x99, A, Seen { producer: 0, thread: 12 }, Refusal::NoProducer, false);
        let row = render(epoch).unwrap();
        assert!(row.starts_with(
            "writer_order refused_no_producer=1 refused_unordered=1 handed_same_thread=1 handed_retired=1 "
        ), "{row}");
        assert!(row.contains(
            "first_site=setter first_cause=unordered encoder=0x1020a058b8 prior=0x4@0xa now=0x8@0xb prior_retired=0"
        ), "{row}");
        assert_eq!(render(epoch + 1), None);
        assert_eq!(render(epoch - 1), None);
    }

    #[test]
    fn the_walk_exit_names_the_window_row_where_its_inputs_were_read() {
        let source = include_str!("../span.rs").replace('\r', "");
        assert!(source.contains("\"exit_writer_order\""));
        assert!(source.contains("writer::note_retired(producer);"));
        assert!(source.contains("edge(epoch, EDGE_WRITER_ORDER, || writer::render(epoch).unwrap_or_default())"));
    }
}
