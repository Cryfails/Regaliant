//! Wait rules of lane S, device free: what a WAIT_REG_MEM that has not met does, decided by who can still write the
//! word and never by the clock, and the wait-for graph that finds a cycle between waiting readers. Pure functions; the
//! spine feeds them facts it read.

use super::{MAX_QUEUES, name};
use super::super::resource::{Batch, Timeline};

pub(super) const MISSING_BATCH: &str = "queue_dependency_missing_batch";
pub(super) const UNORDERED: &str = "queue_dependency_unordered";

/// One greatest predecessor per exact timeline. This can summarize an ordered
/// prefix but cannot be used to prove anything about an earlier batch in it.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Predecessors {
    game: [u64; MAX_QUEUES],
    side: [u64; MAX_QUEUES],
    bind: u64,
}

impl Predecessors {
    pub(super) fn note(&mut self, batch: Batch) {
        let value = match batch.timeline {
            Timeline::Queue(slot) => &mut self.game[slot],
            Timeline::GraphicsSide(slot) => &mut self.side[slot],
            Timeline::SparseBind => &mut self.bind,
        };
        *value = (*value).max(batch.value);
    }

    pub(super) fn covers(&self, batch: Batch) -> bool {
        batch.value != 0 && match batch.timeline {
            Timeline::Queue(slot) => self.game.get(slot).is_some_and(|&v| v >= batch.value),
            Timeline::GraphicsSide(slot) => self.side.get(slot).is_some_and(|&v| v >= batch.value),
            Timeline::SparseBind => self.bind >= batch.value,
        }
    }

    pub(super) fn batches(self) -> impl Iterator<Item = Batch> {
        self.game.into_iter().enumerate().map(|(slot, value)| Batch { timeline: Timeline::Queue(slot), value })
            .chain(self.side.into_iter().enumerate().map(|(slot, value)| Batch { timeline: Timeline::GraphicsSide(slot), value }))
            .chain(std::iter::once(Batch { timeline: Timeline::SparseBind, value: self.bind }))
            .filter(|batch| batch.value != 0)
    }

    pub(super) fn game_waits(&mut self, waits: &super::WaitValues) {
        for (old, &new) in self.game.iter_mut().zip(waits) {
            *old = (*old).max(new);
        }
    }

    pub(super) fn game_batch(&mut self, slot: usize, batch: &super::Batch) {
        self.game_waits(&batch.waits);
        if let Some(value) = batch.side_wait {
            self.note(Batch { timeline: Timeline::GraphicsSide(slot), value });
        }
        if let Some(value) = batch.bind_wait {
            self.note(Batch { timeline: Timeline::SparseBind, value });
        }
    }

    pub(super) fn side_batch(&mut self, slot: usize, side: &super::Side) {
        self.game_waits(&side.waits);
        self.note(Batch { timeline: Timeline::Queue(slot), value: side.after });
        if let Some(value) = side.bind_wait {
            self.note(Batch { timeline: Timeline::SparseBind, value });
        }
    }

    pub(super) fn bind_batch(&mut self, bind: &super::binds::BindBatch) {
        self.game_waits(&bind.waits);
        for (old, &new) in self.side.iter_mut().zip(&bind.side_waits) {
            *old = (*old).max(new);
        }
    }
}

/// The name of a compare that no value of the word can ever meet, or None when some value can (func 0 always meets).
///
/// The compare is `(value & m) func (reference & m)` with m the mask narrowed to the width of the word. Over every value:
/// `<` (1) cannot meet when r == 0, `>` (6) cannot when r == m (no masked value exceeds m), `!=` (4) cannot when m == 0
/// (both sides are 0), and the reserved function 7 never meets (`compare` answers false). `<=` (2), `==` (3) and `>=` (5)
/// meet at value 0, r and m, always. Function 0 is `always` and needs no writer.
pub fn never_meets(func: u32, wide: bool, mask: u64, reference: u64) -> Option<&'static str> {
    let m = if wide { mask } else { mask & 0xFFFF_FFFF };
    let r = reference & m;
    let never = match func & 7 {
        1 => r == 0,
        4 => m == 0,
        6 => r == m,
        7 => true,
        _ => false,
    };
    never.then_some(name::WAIT_COMPARE_UNSATISFIABLE)
}

/// What a live engine's book says of one word: the newest note of a command that was refused or skipped over it (its record
/// sequence and the queue that noted it), and per queue the record sequence of the newest command since the last flip that
/// may have written anywhere (0: none).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Book {
    pub refused: Option<(u64, usize)>,
    pub unknown: [u64; MAX_QUEUES],
}

/// The part of a [`Book`] that is newer than the word's newest native write (`written`: its record sequence, 0 for none).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Newer {
    /// The queue that noted a refused write over the word after the newest native write.
    pub refused: Option<usize>,
    /// The queues that raised an unknown writer after the newest native write.
    pub unknown: u8,
}

impl Newer {
    pub fn any(&self) -> bool {
        self.refused.is_some() || self.unknown != 0
    }
}

pub fn newer(book: &Book, written: u64) -> Newer {
    let mut n = Newer { refused: book.refused.filter(|&(seq, _)| seq > written).map(|(_, q)| q), unknown: 0 };
    for (q, &seq) in book.unknown.iter().enumerate() {
        if seq > written {
            n.unknown |= 1 << q;
        }
    }
    n
}

/// What the spine knows about a wait that has not met, at one moment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Facts {
    /// The wait-for graph has this reader in a cycle with at least one other reader.
    pub cycle: bool,
    /// Some native write to the word is pending (a CP effect that does not meet the compare, or a recorded shader write):
    /// its batch will publish, then the word is read again.
    pub pending: bool,
    pub newer: Newer,
}

/// What a waiting reader does next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resolve {
    /// A writer is on its way: wait for it (the batches that write the word), then read the word again.
    WaitPending,
    /// The wait ends now by this name; the reader goes on, ordered after the writer the book names.
    Fail(&'static str),
    /// Nothing the engine knows writes the word: the writer is the CPU or a first write still to come. Poll, with no
    /// timeout, as the CP does.
    Poll,
}

/// How many flips a wait whose only open question is a queue-wide unknown writer polls through before it ends by name
/// (`wait_writer_unknown`). A progress count of the title's own frames, never a clock.
pub const UNKNOWN_WAIT_FLIPS: u64 = 2;

/// Wait for a pending native write before deciding from the refusal book or the wait graph. This is the decision once an
/// unknown writer's flips are spent; a wait in progress goes through [`resolve_waiting`].
pub fn resolve(f: Facts) -> Resolve {
    if f.pending {
        return Resolve::WaitPending;
    }
    if f.cycle {
        return Resolve::Fail(name::WAIT_CYCLE);
    }
    if f.newer.refused.is_some() {
        return Resolve::Fail(name::WAIT_WRITER_REFUSED);
    }
    if f.newer.unknown != 0 {
        return Resolve::Fail(name::WAIT_WRITER_UNKNOWN);
    }
    Resolve::Poll
}

/// [`resolve`] for a wait that has run through `flips_waited` flips since it began (the spine's flip count now minus its
/// count at the wait's start). A writer the book names for the word (a refused writer that covers it) and a cycle end the wait
/// as in [`resolve`]. An unknown writer alone is per queue, not per word: it may have written anywhere, so it does not end the
/// wait on its own. The wait polls, as the command processor does, until `UNKNOWN_WAIT_FLIPS` flips have passed, then ends by
/// `wait_writer_unknown`. A pending native write is waited for first, always.
pub fn resolve_waiting(f: Facts, flips_waited: u64) -> Resolve {
    match resolve(f) {
        Resolve::Fail(name::WAIT_WRITER_UNKNOWN) if flips_waited < UNKNOWN_WAIT_FLIPS => Resolve::Poll,
        other => other,
    }
}

/// How the order after queue `w`'s recorded work `value` is made (`Spine::order_after`, after a refused or unknown writer ended a wait).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderHow {
    /// The queue's work up to `value` is done: nothing to order after.
    Nothing,
    /// A device wait (a timeline wait recorded in the submit): the batch is submitted, or a running reader will submit it, so the waiting
    /// batch stays closed on the CPU side until the signal is submitted, and then it ends.
    Device,
    /// Not made a device wait now: the batch is not submitted and sits behind a reader's label wait. The order is parked on the CPU side
    /// and made a device wait once the batch is submitted.
    Park,
}

/// The rule: done work needs nothing; a submitted value is a device wait; an unsubmitted one is a device wait unless it is `stuck` (its batch
/// cannot be submitted until some reader's label wait ends), when it is parked. Pure: the spine reads the numbers.
pub fn order_how(value: u64, done: u64, submitted: u64, stuck: bool) -> OrderHow {
    if value <= done {
        OrderHow::Nothing
    } else if submitted >= value || !stuck {
        OrderHow::Device
    } else {
        OrderHow::Park
    }
}

/// The writers a label wait has in the wait-for graph, or None when it stays out of it. `history` is the queues that wrote its word before
/// (the wait's own queue `own` is never one of its writers). A refused writer on the book ends a wait at once (not a cycle), and an unknown writer
/// alone polls through flips: with no reader held for a command pool (`ring_held` false) it keeps the wait out of the graph, as it always has;
/// with one, no flip can come from that reader, so the unknown writers are writers of the word like the history's and the wait is in a cycle
/// when every one of them is a waiter in it.
pub fn edge_writers(history: u8, newer: Newer, ring_held: bool, own: usize) -> Option<u8> {
    let mut writers = history & !(1 << own);
    if newer.any() {
        if !ring_held || newer.refused.is_some() {
            return None;
        }
        writers |= newer.unknown & !(1 << own);
    }
    (writers != 0).then_some(writers)
}

/// The queues whose unsubmitted batches hold a reader in `open_cmd_batch`: `closed` are the reader's closed (not submitted) batches as (value,
/// waits) in value order, `oldest` the value of the oldest held frame's newest batch (it waits to be done), `submitted` each queue's newest
/// submitted value. A batch up to `oldest` cannot be submitted before every closed batch before it has been, so all of them count. 0: none.
pub fn ring_blockers(closed: impl Iterator<Item = (u64, super::WaitValues)>, oldest: u64, own: usize, submitted: &[u64; MAX_QUEUES]) -> u8 {
    let mut mask = 0u8;
    for (value, waits) in closed {
        if value > oldest {
            break;
        }
        for (w, &v) in waits.iter().enumerate() {
            if w != own && v != 0 && submitted[w] < v {
                mask |= 1 << w;
            }
        }
    }
    mask
}

/// The wait-for graph. `edges[i]` is `Some(mask)` for a reader that waits and whose awaited word has no pending
/// native write: the mask holds the queues (other than i) that have written the word before. A reader with no
/// edges, or that is not waiting, is `None`. Remove every waiter with an available producer, then identify only
/// waiters that can reach themselves through another queue. A dependent of a cycle can resume when the cycle breaks.
pub fn cycle_members(edges: &[Option<u8>; MAX_QUEUES]) -> u8 {
    let mut set = 0u8;
    for (i, e) in edges.iter().enumerate() {
        if e.is_some_and(|m| m & !(1 << i) != 0) {
            set |= 1 << i;
        }
    }
    loop {
        let mut next = set;
        for i in 0..MAX_QUEUES {
            if set & (1 << i) == 0 {
                continue;
            }
            let writers = edges[i].unwrap_or(0) & !(1 << i);
            if writers & !set != 0 {
                next &= !(1 << i);
            }
        }
        if next == set {
            break;
        }
        set = next;
    }
    if set.count_ones() < 2 {
        return 0;
    }
    let mut reach: [u8; MAX_QUEUES] = std::array::from_fn(|i| {
        if set & (1 << i) != 0 { edges[i].unwrap_or(0) & set & !(1 << i) } else { 0 }
    });
    for via in 0..MAX_QUEUES {
        let next = reach[via];
        for path in &mut reach {
            if *path & (1 << via) != 0 {
                *path |= next;
            }
        }
    }
    reach.iter().enumerate().fold(0, |mask, (i, path)| mask | (path & (1 << i)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unknown_only() -> Facts {
        Facts { newer: Newer { refused: None, unknown: 1 << 3 }, ..Facts::default() }
    }

    #[test]
    fn n20n5_resolve_waiting_polls_an_unknown_writer_alone_until_the_flips_are_spent() {
        let f = unknown_only();
        assert_eq!(resolve_waiting(f, 0), Resolve::Poll);
        assert_eq!(resolve_waiting(f, UNKNOWN_WAIT_FLIPS - 1), Resolve::Poll);
        assert_eq!(resolve_waiting(f, UNKNOWN_WAIT_FLIPS), Resolve::Fail(name::WAIT_WRITER_UNKNOWN));
        assert_eq!(resolve_waiting(f, UNKNOWN_WAIT_FLIPS + 40), Resolve::Fail(name::WAIT_WRITER_UNKNOWN));
        assert_eq!(UNKNOWN_WAIT_FLIPS, 2);
    }

    #[test]
    fn n20n5_resolve_waiting_table_pending_cycle_refused_unknown_and_flips() {
        let refused = Newer { refused: Some(2), unknown: 0 };
        let both = Newer { refused: Some(2), unknown: 1 << 3 };
        let unknown = unknown_only().newer;
        for flips in [0, 1, 2, 3] {
            // A pending native write is waited for, whatever the book says.
            for newer in [Newer::default(), refused, both, unknown] {
                for cycle in [false, true] {
                    assert_eq!(resolve_waiting(Facts { pending: true, newer, cycle }, flips), Resolve::WaitPending, "{flips} {newer:?} {cycle}");
                }
            }
            // A cycle ends the wait as before, with or without an unknown writer.
            assert_eq!(resolve_waiting(Facts { pending: false, newer: Newer::default(), cycle: true }, flips), Resolve::Fail(name::WAIT_CYCLE));
            assert_eq!(resolve_waiting(Facts { pending: false, newer: unknown, cycle: true }, flips), Resolve::Fail(name::WAIT_CYCLE));
            // A refused writer that covers the word ends it at once, with no flip, with or without an unknown writer.
            assert_eq!(resolve_waiting(Facts { newer: refused, ..Facts::default() }, flips), Resolve::Fail(name::WAIT_WRITER_REFUSED));
            assert_eq!(resolve_waiting(Facts { newer: both, ..Facts::default() }, flips), Resolve::Fail(name::WAIT_WRITER_REFUSED));
            // Nothing known: poll.
            assert_eq!(resolve_waiting(Facts::default(), flips), Resolve::Poll);
        }
    }

    #[test]
    fn n20n5_resolve_waiting_must_change_nothing_for_every_case_but_an_unknown_writer_alone() {
        // `resolve` itself is the answer once the flips are spent: the two functions agree wherever no unknown-only wait is in progress.
        let newers = [Newer::default(), Newer { refused: Some(1), unknown: 0 }, Newer { refused: Some(1), unknown: 0b1000 }, Newer { refused: None, unknown: 0b1000 }];
        for newer in newers {
            for pending in [false, true] {
                for cycle in [false, true] {
                    let f = Facts { cycle, pending, newer };
                    assert_eq!(resolve_waiting(f, UNKNOWN_WAIT_FLIPS), resolve(f));
                    if newer.unknown == 0 || newer.refused.is_some() || pending || cycle {
                        assert_eq!(resolve_waiting(f, 0), resolve(f), "{f:?}");
                    }
                }
            }
        }
    }
    #[test]
    fn k10_order_how_done_submitted_running_and_stuck() {
        // Done work needs nothing, whatever else is true.
        for (submitted, stuck) in [(0, false), (0, true), (9, false), (9, true)] {
            assert_eq!(order_how(5, 5, submitted, stuck), OrderHow::Nothing);
            assert_eq!(order_how(4, 5, submitted, stuck), OrderHow::Nothing);
        }
        // A submitted value is a device wait, stuck or not.
        assert_eq!(order_how(7, 3, 7, false), OrderHow::Device);
        assert_eq!(order_how(7, 3, 8, true), OrderHow::Device);
        // Not submitted: a running reader will submit it (a device wait, the batch waits on the CPU side until then); a stuck one is parked.
        assert_eq!(order_how(7, 3, 6, false), OrderHow::Device);
        assert_eq!(order_how(7, 3, 0, true), OrderHow::Park);
        assert_eq!(order_how(7, 3, 6, true), OrderHow::Park);
    }

    #[test]
    fn k10_edge_writers_table_with_and_without_a_reader_held_for_a_pool() {
        let none = Newer::default();
        let unknown = Newer { refused: None, unknown: 1 << 3 };
        let refused = Newer { refused: Some(2), unknown: 0 };
        let both = Newer { refused: Some(2), unknown: 1 << 3 };
        // Plain order unchanged: with no reader held, the history writers (own queue removed) or nothing, and any newer writer keeps the wait out.
        assert_eq!(edge_writers(0b0000_0110, none, false, 1), Some(0b0000_0100));
        assert_eq!(edge_writers(0b0000_0010, none, false, 1), None);
        assert_eq!(edge_writers(0, none, false, 1), None);
        for newer in [unknown, refused, both] {
            assert_eq!(edge_writers(0b0000_0110, newer, false, 1), None, "{newer:?}");
        }
        // With a reader held: a refused writer still ends the wait at once (out of the graph), the history writers still count, and an unknown
        // writer alone is added to them.
        assert_eq!(edge_writers(0b0000_0110, none, true, 1), Some(0b0000_0100));
        assert_eq!(edge_writers(0b0000_0110, refused, true, 1), None);
        assert_eq!(edge_writers(0b0000_0110, both, true, 1), None);
        assert_eq!(edge_writers(0b0000_0110, unknown, true, 1), Some(0b0000_1100));
        assert_eq!(edge_writers(0, unknown, true, 1), Some(0b0000_1000), "no history: the unknown writers are all it has");
        assert_eq!(edge_writers(0, unknown, true, 3), None, "the wait's own queue is not its own writer");
    }

    #[test]
    fn k10_ring_blockers_count_only_unsubmitted_waits_of_batches_up_to_the_oldest_held() {
        let mut submitted = [0u64; MAX_QUEUES];
        let w = |a: usize, v: u64| {
            let mut x = [0u64; MAX_QUEUES];
            x[a] = v;
            x
        };
        let closed = vec![(1u64, w(2, 4)), (2, w(3, 5)), (3, w(4, 9)), (4, [0; MAX_QUEUES])];
        // Batch 2 is the oldest held: batches 1 and 2 count (queue 2 and 3 are not submitted that far), batch 3 is after it.
        assert_eq!(ring_blockers(closed.iter().copied(), 2, 0, &submitted), 0b0000_1100);
        // Queue 2 has submitted what batch 1 waits for: only queue 3.
        submitted[2] = 4;
        assert_eq!(ring_blockers(closed.iter().copied(), 2, 0, &submitted), 0b0000_1000);
        // Everything submitted: nothing holds the reader but the device's own run (must change nothing: no edge).
        submitted[3] = 5;
        assert_eq!(ring_blockers(closed.iter().copied(), 2, 0, &submitted), 0);
        // A wait on the reader's own queue is not another queue's hold, and an empty list is 0.
        assert_eq!(ring_blockers([(1u64, w(0, 7))].into_iter(), 1, 0, &submitted), 0);
        assert_eq!(ring_blockers(std::iter::empty(), 5, 0, &submitted), 0);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Writer {
    seq: u64,
    slot: usize,
    batch: u64,
    value: Option<u32>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Progress {
    packet: u64,
    accepted: u64,
    reached: u64,
    published: u64,
}

impl Writer {
    fn from_effect(effect: &super::Effect, word: u64, slot: usize, batch: u64, seq: u64) -> Option<Self> {
        if !effect.writes(word, word.saturating_add(4)) {
            return None;
        }
        Some(Self {
            seq,
            slot,
            batch,
            value: super::Spine::effect_value(effect, word).map(|(value, _)| value as u32),
        })
    }

    fn note_newest(self, writer: &mut Option<Self>) -> bool {
        if writer.is_some_and(|current| self.seq < current.seq) {
            return false;
        }
        *writer = Some(self);
        true
    }

    fn line(self, progress: Progress, waits: Option<Predecessors>) -> String {
        let Self { seq, slot, batch, value } = self;
        let Progress { packet, accepted, reached, published } = progress;
        let hex = |value| format!("{value:#x}");
        let value = value.map_or_else(|| "unknown".into(), |value| hex(u64::from(value)));
        let packet = if packet == 0 { "unknown".into() } else { hex(packet) };
        let edges = waits.map_or_else(|| "unknown".into(), |edges| {
            let values = edges.batches().map(|batch| {
                let value = batch.value;
                match batch.timeline {
                    Timeline::Queue(slot) => format!("q{slot}:{value}"),
                    Timeline::GraphicsSide(slot) => format!("side{slot}:{value}"),
                    Timeline::SparseBind => format!("bind:{value}"),
                }
            }).collect::<Vec<_>>();
            format!("[{}]", values.join(","))
        });
        format!("writer_slot={slot} rseq={seq} value={value} batch={batch} packet_cursor={packet} accepted={accepted} reached={reached} published={published} waits={edges}")
    }
}

impl super::Spine {
    /// One producer per slot. Zero means the reader has yet to report a packet.
    #[inline]
    pub(in crate::gpu::native_frame) fn note_wait_packet_cursor(&self, slot: usize, packet: u64) {
        self.wait_packet_cursor[slot].store(packet, std::sync::atomic::Ordering::Relaxed);
    }

    /// Copy a wait still active when a fatal exit bypasses reader teardown.
    pub(super) fn report_active_waits_at_exit(&self) {
        for (slot, q) in self.qs.iter().enumerate() {
            let req = q.lock().waiting;
            if let Some(req) = req {
                self.report_wait_snapshot("exit", slot, &req, None);
            }
        }
    }

    /// Copy the last published writer and newest still-booked effect of each dword.
    /// Query neither guest memory nor Vulkan. Queue locks are taken one at a time and released before logging.
    pub(super) fn report_wait_snapshot(&self, phase: &str, slot: usize, req: &super::WaitReq, observed: Option<u64>) {
        use std::sync::atomic::Ordering;

        let count = if req.wide { 2 } else { 1 };
        let words = [req.addr, req.addr.saturating_add(4)];
        let mut booked = [None; 2];
        let mut booked_edges = [None; 2];
        let mut progress = [Progress::default(); MAX_QUEUES];
        for (writer_slot, progress) in progress.iter_mut().enumerate() {
            let q = self.q(writer_slot);
            *progress = Progress {
                packet: self.wait_packet_cursor[writer_slot].load(Ordering::Relaxed),
                accepted: q.submitted,
                reached: q.seen_reached,
                published: q.done,
            };
            let outstanding = q.publishing.iter().flat_map(|run| run.iter())
                .chain(&q.inflight).chain(&q.closed).map(|batch| (batch, batch.value))
                .chain(std::iter::once((&q.open, q.last_value + 1)));
            for (batch, value) in outstanding {
                for (index, effect) in batch.effects.iter().enumerate() {
                    let seq = batch.rseqs.get(index).copied().unwrap_or_default();
                    for (i, &word) in words[..count].iter().enumerate() {
                        if let Some(writer) = Writer::from_effect(effect, word, writer_slot, value, seq)
                            && writer.note_newest(&mut booked[i])
                        {
                            let mut edges = Predecessors::default();
                            edges.game_batch(writer_slot, batch);
                            booked_edges[i] = Some(edges);
                        }
                    }
                }
            }
        }
        let published = {
            let history = self.hist.lock();
            words.map(|word| history.get(&word).and_then(|h| {
                let i = h.n.checked_sub(1)? % super::HIST_DEPTH;
                let w = h.recent[i];
                Some(Writer { seq: w.rseq, slot: w.slot, value: Some(w.value as u32), batch: h.last_batch.map_or(0, |batch| batch.value) })
            }))
        };
        let observed = observed.map_or_else(|| "unknown".into(), |value| format!("{value:#x}"));
        let line = |writer: Option<Writer>, edges| {
            writer.map_or_else(|| "none".into(), |w| w.line(progress[w.slot], edges))
        };
        for i in 0..count {
            let last = line(published[i], None);
            let pending = line(booked[i], booked_edges[i]);
            super::warn_rows(&format!(
                "NFRAME WAIT_SNAPSHOT phase={phase} slot={slot} addr={:#x} wide={} observed={observed} dword={} word={:#x} last_published=[{last}] newest_booked=[{pending}]",
                req.addr, req.wide, i, words[i]
            ));
        }
    }
}

#[cfg(test)]
mod snapshot_tests {
    use super::*;
    use super::super::Effect;

    #[test]
    fn n23st_wait_snapshot_keeps_each_dword_actual_value_and_writer() {
        let base = 0x1000;
        let label = Effect::Label { addr: base, value: 0x9abc_def0_1234_5678, wide: true };
        assert_eq!(Writer::from_effect(&label, base, 0, 8, 12).unwrap().value, Some(0x1234_5678));
        assert_eq!(Writer::from_effect(&label, base + 4, 0, 8, 12).unwrap().value, Some(0x9abc_def0));
        assert!(Writer::from_effect(&label, base + 8, 0, 8, 12).is_none());
        let repeat = Effect::Words { words: vec![(base, 1), (base, 2)], label: None, gpu: true, note: false };
        let mut latest = Writer::from_effect(&repeat, base, 1, 9, 15);
        assert_eq!(latest.unwrap().value, Some(2));
        Writer::from_effect(&label, base, 0, 11, 14).unwrap().note_newest(&mut latest);
        assert_eq!(latest.unwrap().slot, 1);
        let stamp = Effect::Stamp { addr: base, at: 33, wide: false };
        Writer::from_effect(&stamp, base, 4, 21, 16).unwrap().note_newest(&mut latest);
        assert_eq!(latest, Some(Writer { seq: 16, slot: 4, batch: 21, value: None }));
    }

    #[test]
    fn n23st_wait_snapshot_reports_cursor_and_separate_timeline_values() {
        let writer = Writer { seq: 42, slot: 2, batch: 31, value: Some(0) };
        let progress = Progress { packet: 0x1230, accepted: 30, reached: 29, published: 26 };
        let mut edges = Predecessors::default();
        edges.note(Batch { timeline: Timeline::Queue(1), value: 40 });
        edges.note(Batch { timeline: Timeline::GraphicsSide(2), value: 8 });
        edges.note(Batch { timeline: Timeline::SparseBind, value: 9 });
        assert_eq!(writer.line(progress, Some(edges)),
            "writer_slot=2 rseq=42 value=0x0 batch=31 packet_cursor=0x1230 accepted=30 reached=29 published=26 waits=[q1:40,side2:8,bind:9]");
        assert!(writer.line(Progress::default(), None).ends_with(
            "packet_cursor=unknown accepted=0 reached=0 published=0 waits=unknown"));
    }
}
