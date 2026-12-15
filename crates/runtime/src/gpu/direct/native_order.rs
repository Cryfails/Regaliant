//! The native ordering of a part's logged reads: the production `SettleSource`. Each range the part read
//! is asked of the native engine of the reader's queue, never of the old core:
//!  a) the newest pending native writer of each queue (`LiveArena::writers`) must be done on that queue's
//!     completed timeline (`Spine::done_value`). The reader never waits: its own queue's pending writer
//!     would be a wait on itself, another queue's is left to the stream's own waits;
//!  b) no CPU effect of any queue (a RELEASE_MEM label, deferred words) and no unpublished CP word may still
//!     be due over it with a value the read did not see;
//!  c) the word book holds no unrun (refused or skipped) writer over it and no unknown writer;
//!  d) the durable range history (`Arena::range_unchanged`) shows no event of any route since the epoch's
//!     mark, retired or not, no map change over it and no image-ledger row on it. A lost history proves nothing.
//! Only then is it `Proven`, and the caller still rereads every range. The epoch is the mark taken before the
//! first read; its stamp only pairs the answer with that mark and is never a proof by itself.

use crate::gpu::native_frame::compute::GuestRange;
use crate::gpu::native_frame::issue::seam::{Arena, RangeMark};
use crate::gpu::native_frame::live::{LiveArena, QueueArena};
use crate::gpu::native_frame::reader::ownership::OrderAt;
use crate::gpu::native_frame::submit::{MAX_QUEUES, Spine};

use super::bindings::ReadLog;
use super::live_resources::Freshness;
use super::store_client::{SettleEpoch, SettleSource, Settled, SpanKind};

/// The `settle_source=` label of this source.
pub(in crate::gpu::native_pass) const NATIVE_ORDER: &str = "native_order";

/// The causes an unproven range names (stable short names).
pub(in crate::gpu::native_pass) mod cause {
    pub const EPOCH_STALE: &str = "order_epoch_stale";
    pub const HISTORY_UNAVAILABLE: &str = "order_history_unavailable";
    pub const RANGE_INVALID: &str = "order_range_invalid";
    pub const OWN_QUEUE_PENDING: &str = "order_own_queue_pending";
    pub const WRITER_PENDING: &str = "order_writer_pending";
    pub const EFFECT_PENDING: &str = "order_effect_pending";
    pub const UNRUN_WRITER: &str = "order_unrun_writer";
    pub const UNKNOWN_WRITER: &str = "order_unknown_writer";
    pub const HISTORY_LOST: &str = "order_history_lost";
    pub const RANGE_MOVED: &str = "order_range_moved";
    /// The ordering offered is not that of the queue whose reader owns the walk's packets (`bridge::Live::at_owner`): its
    /// own-queue and other-queue writers would be told apart on the wrong timeline.
    pub const OTHER_QUEUE: &str = "order_other_queue";
    /// The ordering's timeline has not reached the tick its reader judged the walk at: it is not the timeline the judgement
    /// was read from.
    pub const TIMELINE_BEHIND: &str = "order_timeline_behind";
}

/// The widest logged read: a group of sixteen dwords.
const WIDEST: usize = 64;

/// What the native engine knows of guest ranges now, for one queue's reader. Nothing here waits.
pub(in crate::gpu::native_pass) trait OrderView {
    /// The reader's queue.
    fn slot(&self) -> usize;
    /// The durable history's cursors now. None: this engine keeps none.
    fn mark(&self) -> Option<RangeMark>;
    /// Some(true): nothing touched `r` since `since`. None: the history lost the mark.
    fn unchanged(&self, r: GuestRange, since: RangeMark) -> Option<bool>;
    /// The newest pending native writer of each queue that meets `r`: (queue, batch value).
    fn writers(&self, r: GuestRange) -> Vec<(usize, u64)>;
    /// The queue's newest batch that is done and whose effects are published.
    fn done(&self, slot: usize) -> u64;
    /// Whether a CPU effect or CP word not yet published is due over `r` with bytes other than `first`.
    fn effect_pending(&self, r: GuestRange, first: &[u8]) -> bool;
    /// The word book's stop over `r`, if any.
    fn book(&self, r: GuestRange) -> Option<&'static str>;
}

/// The live engine's view for the reader of queue `slot`, built by that reader from its arena and spine.
pub(in crate::gpu) struct LiveOrder<'a> {
    arena: &'a LiveArena,
    queue: QueueArena<'a>,
    spine: &'a Spine,
    slot: usize,
}

impl<'a> LiveOrder<'a> {
    pub(in crate::gpu) fn new(arena: &'a LiveArena, spine: &'a Spine, slot: usize) -> Option<Self> {
        (slot < MAX_QUEUES).then(|| Self { arena, queue: QueueArena::new(arena, spine, slot), spine, slot })
    }

    /// The ordering a reader kept with its judgement of a claim (`ownership::OrderAt`): its own arena, spine and slot.
    pub(in crate::gpu) fn judged(order: &'a OrderAt) -> Option<Self> {
        Self::new(&order.arena, &order.spine, order.slot)
    }

    /// The newest batch value recorded on this ordering's slot (`Spine::recorded_through`).
    pub(in crate::gpu) fn recorded_through(&self) -> u64 {
        self.spine.recorded_through(self.slot)
    }
}

/// The live freshness of a home's content, answered by the very `QueueArena` this ordering reads through: the arena whose
/// `content_stamp` is the stamp an uploaded home carries (`images/create.rs`, `Arena::content_stamp`) and whose `unchanged_since`
/// judges it (`issue::arena::clock`: the stamp must be this arena's own, its CPU writers excluded, its range history quiet). A
/// stamp of another arena, a dropped or never issued stamp, a lost history and memory the game's CPU may store to unseen are all
/// "changed": nothing unproven is fresh. `device_written` is `Arena::device_wrote`: recorded device work wrote the range at any
/// time, finished or not (a write of no named range counts for every range). Both are answers about the bytes only: no GPU
/// completion, transfer or presentation. Written ranges are not enumerable here (`written_pieces` stays None), so the windows
/// answer `resident_written_unknown` rather than guessing which ranges the device left alone.
impl Freshness for LiveOrder<'_> {
    // (`OrderView::unchanged` shares the name: callers name the trait.)
    fn unchanged(&self, base: u64, len: u64, stamp: u64) -> bool {
        self.queue.unchanged_since(&[(base, len)], stamp)
    }

    fn device_written(&self, base: u64, len: u64) -> bool {
        // A range that wraps the address space cannot be told apart from another: it is written.
        base.checked_add(len).is_none() || self.queue.device_wrote(GuestRange { base, len })
    }
}

impl OrderView for LiveOrder<'_> {
    fn slot(&self) -> usize {
        self.slot
    }

    fn mark(&self) -> Option<RangeMark> {
        self.queue.range_mark()
    }

    fn unchanged(&self, r: GuestRange, since: RangeMark) -> Option<bool> {
        self.queue.range_unchanged(r, since)
    }

    fn writers(&self, r: GuestRange) -> Vec<(usize, u64)> {
        self.arena.writers(r)
    }

    fn done(&self, slot: usize) -> u64 {
        self.spine.done_value(slot)
    }

    fn effect_pending(&self, r: GuestRange, first: &[u8]) -> bool {
        let end = r.base.saturating_add(r.len);
        let mut words = [(0u64, 0u32); WIDEST / 4 + 1];
        let mut n = 0;
        let mut at = r.base & !3;
        while at < end && n < words.len() {
            words[n].0 = at;
            n += 1;
            at += 4;
        }
        if at < end || first.len() as u64 != r.len || first.len() > WIDEST { return true; }
        if (0..MAX_QUEUES).any(|q| self.spine.cpu_effect_over(q, &words[..n])) { return true; }
        // Drop what the queues finished, then lay the unpublished CP words over what the read saw.
        let _ = self.arena.pending();
        let mut laid = [0u8; WIDEST];
        let laid = &mut laid[..first.len()];
        laid.copy_from_slice(first);
        let mut mem = self.arena.mem.lock();
        mem.apply(r, laid).is_err() || laid != first
    }

    fn book(&self, r: GuestRange) -> Option<&'static str> {
        let book = self.arena.words.look(r.base, r.len);
        if book.refused.is_some() { return Some(cause::UNRUN_WRITER); }
        book.unknown.iter().any(|&u| u != 0).then_some(cause::UNKNOWN_WRITER)
    }
}

/// The production settled source: one open epoch at a time, each answered once.
pub(in crate::gpu::native_pass) struct NativeOrder<'v> {
    view: &'v dyn OrderView,
    stamps: u64,
    open: Option<(u64, Option<RangeMark>)>,
}

impl<'v> NativeOrder<'v> {
    pub(in crate::gpu::native_pass) fn new(view: &'v dyn OrderView) -> Self {
        Self { view, stamps: 0, open: None }
    }

    fn range(&self, address: u64, first: &[u8], mark: RangeMark) -> Result<(), &'static str> {
        let len = first.len() as u64;
        if len == 0 || address.checked_add(len).is_none() { return Err(cause::RANGE_INVALID); }
        let r = GuestRange { base: address, len };
        // a) Completed timelines only: a pending writer is refused, never waited for.
        for (slot, value) in self.view.writers(r) {
            if self.view.done(slot) < value {
                return Err(if slot == self.view.slot() { cause::OWN_QUEUE_PENDING } else { cause::WRITER_PENDING });
            }
        }
        // b), c)
        if self.view.effect_pending(r, first) { return Err(cause::EFFECT_PENDING); }
        if let Some(stop) = self.view.book(r) { return Err(stop); }
        // d) A writer recorded after the mark, done or not, and any reuse of the range.
        match self.view.unchanged(r, mark) {
            Some(true) => Ok(()),
            Some(false) => Err(cause::RANGE_MOVED),
            None => Err(cause::HISTORY_LOST),
        }
    }
}

impl SettleSource for NativeOrder<'_> {
    fn settle_epoch(&mut self) -> SettleEpoch {
        self.stamps += 1;
        self.open = Some((self.stamps, self.view.mark()));
        SettleEpoch::new(self.stamps)
    }

    fn settled(&mut self, log: &ReadLog, _span: SpanKind, epoch: &SettleEpoch) -> Settled {
        // The epoch handed out last, used once: an older or reused one has no mark to answer from.
        let Some((stamp, mark)) = self.open.take() else { return Settled::Unknown(cause::EPOCH_STALE) };
        if *epoch != SettleEpoch::new(stamp) { return Settled::Unknown(cause::EPOCH_STALE); }
        let Some(mark) = mark else { return Settled::Unknown(cause::HISTORY_UNAVAILABLE) };
        for (address, first) in log.ranges() {
            if let Err(cause) = self.range(address, first, mark) {
                return Settled::Unknown(cause);
            }
        }
        Settled::Proven
    }
}

#[cfg(test)]
pub(in crate::gpu::native_pass) mod tests {
    use super::*;
    use super::super::bindings::tests::Memory;
    use super::super::bindings::{Cx, Tally};
    use std::cell::RefCell;

    const MARK: RangeMark = RangeMark { touched: 5, image: 0, cp: 0, map: 1, copies: 0 };

    /// A native engine's state by range, changed through a shared view as a concurrent queue would.
    #[derive(Default)]
    pub(in crate::gpu::native_pass) struct State {
        pub slot: usize,
        pub no_mark: bool,
        pub lost: bool,
        /// (lo, hi, queue, batch) pending native writes.
        pub writers: Vec<(u64, u64, usize, u64)>,
        pub done: [u64; MAX_QUEUES],
        pub effects: Vec<(u64, u64)>,
        pub unrun: Vec<(u64, u64)>,
        pub unknown: bool,
        /// Ranges touched since the mark (a write recorded after it, a remap, a CPU write event).
        pub touched: Vec<(u64, u64)>,
        pub marks: usize,
        pub asked: usize,
    }

    #[derive(Default)]
    pub(in crate::gpu::native_pass) struct View(pub RefCell<State>);

    fn meets(r: GuestRange, (lo, hi): (u64, u64)) -> bool {
        lo < r.base + r.len && r.base < hi
    }

    impl OrderView for View {
        fn slot(&self) -> usize { self.0.borrow().slot }

        fn mark(&self) -> Option<RangeMark> {
            let mut s = self.0.borrow_mut();
            s.marks += 1;
            (!s.no_mark).then_some(MARK)
        }

        fn unchanged(&self, r: GuestRange, since: RangeMark) -> Option<bool> {
            let s = self.0.borrow();
            assert_eq!(since, MARK);
            (!s.lost).then(|| !s.touched.iter().any(|&t| meets(r, t)))
        }

        fn writers(&self, r: GuestRange) -> Vec<(usize, u64)> {
            let mut s = self.0.borrow_mut();
            s.asked += 1;
            s.writers.iter().filter(|w| meets(r, (w.0, w.1))).map(|w| (w.2, w.3)).collect()
        }

        fn done(&self, slot: usize) -> u64 { self.0.borrow().done[slot] }

        fn effect_pending(&self, r: GuestRange, _first: &[u8]) -> bool {
            self.0.borrow().effects.iter().any(|&e| meets(r, e))
        }

        fn book(&self, r: GuestRange) -> Option<&'static str> {
            let s = self.0.borrow();
            if s.unrun.iter().any(|&u| meets(r, u)) { return Some(cause::UNRUN_WRITER); }
            s.unknown.then_some(cause::UNKNOWN_WRITER)
        }
    }

    const A: u64 = 0x7000;
    const B: u64 = 0x7100;

    /// A part's log of two real reads: 16 bytes at A and 8 at B.
    fn log() -> ReadLog {
        let mut memory = Memory::default();
        memory.put64(A, 0x1111_2222_3333_4444);
        memory.put64(A + 8, 0x5555_6666_7777_8888);
        memory.put64(B, 0x9999);
        let (mut log, mut tally) = (ReadLog::default(), Tally::default());
        let mut cx = Cx { mem: &mut memory, log: &mut log, tally: &mut tally };
        cx.copy(A, &mut [0u8; 16], false).unwrap();
        cx.copy(B, &mut [0u8; 8], false).unwrap();
        log
    }

    fn ask(view: &View) -> Settled {
        let mut order = NativeOrder::new(view);
        let epoch = order.settle_epoch();
        order.settled(&log(), SpanKind::Packets, &epoch)
    }

    #[test]
    fn quiet_ranges_and_completed_writers_are_proven() {
        let view = View::default();
        assert_eq!(ask(&view), Settled::Proven);
        assert_eq!((view.0.borrow().marks, view.0.borrow().asked), (1, 2));
        // Writers of both ranges on two queues, each done on its own completed timeline.
        let view = View::default();
        {
            let mut s = view.0.borrow_mut();
            s.slot = 0;
            s.writers = vec![(A, A + 4, 0, 3), (B, B + 8, 2, 9)];
            s.done[0] = 3;
            s.done[2] = 10;
            // Unrelated traffic elsewhere does not count.
            s.touched = vec![(0x9000, 0x9100)];
            s.effects = vec![(0x9000, 0x9004)];
        }
        assert_eq!(ask(&view), Settled::Proven);
    }

    #[test]
    fn a_pending_writer_is_refused_without_waiting() {
        let view = View::default();
        {
            let mut s = view.0.borrow_mut();
            s.slot = 1;
            s.writers = vec![(B + 4, B + 8, 2, 9)];
            s.done[2] = 8;
        }
        assert_eq!(ask(&view), Settled::Unknown(cause::WRITER_PENDING));
        // The reader's own queue: never a wait on itself.
        view.0.borrow_mut().writers = vec![(A + 12, A + 16, 1, 4)];
        view.0.borrow_mut().done[1] = 3;
        assert_eq!(ask(&view), Settled::Unknown(cause::OWN_QUEUE_PENDING));
        // Done one batch short is still pending.
        view.0.borrow_mut().done[1] = 4;
        assert_eq!(ask(&view), Settled::Proven);
    }

    #[test]
    fn effects_unrun_and_unknown_writers_are_refused() {
        let cases: [(fn(&mut State), &str); 3] = [
            (|s| s.effects = vec![(B, B + 4)], cause::EFFECT_PENDING),
            (|s| s.unrun = vec![(A + 8, A + 12)], cause::UNRUN_WRITER),
            (|s| s.unknown = true, cause::UNKNOWN_WRITER),
        ];
        for (set, want) in cases {
            let view = View::default();
            set(&mut view.0.borrow_mut());
            assert_eq!(ask(&view), Settled::Unknown(want), "{want}");
        }
    }

    #[test]
    fn a_writer_or_reuse_after_the_mark_is_refused_even_when_retired() {
        // A concurrent queue records and finishes a write of B after the epoch: no writer is pending at
        // the settle, the timelines say done, and the history still sees it.
        let view = View::default();
        let mut order = NativeOrder::new(&view);
        let epoch = order.settle_epoch();
        view.0.borrow_mut().touched = vec![(B, B + 1)];
        assert_eq!(order.settled(&log(), SpanKind::Packets, &epoch), Settled::Unknown(cause::RANGE_MOVED));
        // A history that no longer reaches the mark, or none at all.
        let view = View::default();
        view.0.borrow_mut().lost = true;
        assert_eq!(ask(&view), Settled::Unknown(cause::HISTORY_LOST));
        let view = View::default();
        view.0.borrow_mut().no_mark = true;
        assert_eq!(ask(&view), Settled::Unknown(cause::HISTORY_UNAVAILABLE));
    }

    #[test]
    fn an_equal_epoch_is_not_a_proof() {
        // The epoch handed out matches, and a pending writer still refuses.
        let view = View::default();
        view.0.borrow_mut().writers = vec![(A, A + 16, 3, 2)];
        let mut order = NativeOrder::new(&view);
        let epoch = order.settle_epoch();
        assert_eq!(epoch, SettleEpoch::new(1));
        assert_eq!(order.settled(&log(), SpanKind::Packets, &epoch), Settled::Unknown(cause::WRITER_PENDING));
        // Used once: the same epoch again, and an older one after a newer was taken.
        let view = View::default();
        let mut order = NativeOrder::new(&view);
        let epoch = order.settle_epoch();
        assert_eq!(order.settled(&log(), SpanKind::Packets, &epoch), Settled::Proven);
        assert_eq!(order.settled(&log(), SpanKind::Packets, &epoch), Settled::Unknown(cause::EPOCH_STALE));
        let old = order.settle_epoch();
        let _new = order.settle_epoch();
        assert_eq!(order.settled(&log(), SpanKind::Packets, &old), Settled::Unknown(cause::EPOCH_STALE));
    }

    #[test]
    fn an_empty_or_wrapping_range_is_refused() {
        let view = View::default();
        let order = NativeOrder::new(&view);
        assert_eq!(order.range(A, &[], MARK), Err(cause::RANGE_INVALID));
        assert_eq!(order.range(u64::MAX - 1, &[0; 4], MARK), Err(cause::RANGE_INVALID));
    }

    /// Guest memory nothing in a test maps: the game's CPU writes there are not excluded by any kernel proof.
    const UNMAPPED: u64 = 0x7e00_0000_0000;

    #[test]
    fn freshness_is_the_stamps_own_arena_and_never_fresh_without_proof() {
        use crate::gpu::native_frame::reader::ownership::test_engine;
        let (spine, arena) = test_engine::engine();
        let (_, other) = test_engine::engine();
        let ours = LiveOrder::new(&arena, &spine, 0).unwrap();
        let stamp = ours.queue.content_stamp().expect("an arena with a range history stamps");
        // No stamp, a stamp never issued, and a stamp this arena did not take.
        // (`OrderView` has an `unchanged` of its own: name the trait.)
        assert!(!Freshness::unchanged(&ours, UNMAPPED, 16, 0));
        assert!(!Freshness::unchanged(&ours, UNMAPPED, 16, u64::MAX));
        let theirs = LiveOrder::new(&other, &spine, 0).unwrap();
        assert!(!Freshness::unchanged(&theirs, UNMAPPED, 16, stamp));
        // Its own stamp over bytes the game's CPU may store to unseen proves nothing either.
        assert!(!Freshness::unchanged(&ours, UNMAPPED, 16, stamp));
    }

    #[test]
    fn a_range_recorded_device_work_wrote_is_not_the_games() {
        use crate::gpu::native_frame::reader::ownership::test_engine;
        let (spine, arena) = test_engine::engine();
        let order = LiveOrder::new(&arena, &spine, 0).unwrap();
        assert!(!order.device_written(UNMAPPED, 16));
        // A range that wraps the address space is never told apart: written.
        assert!(order.device_written(u64::MAX - 3, 16));
        // Recorded work that names no range wrote every range (finished or not).
        arena.mem.lock().note_gpu_arena(0, 1);
        assert!(order.device_written(UNMAPPED, 16));
        assert!(order.device_written(0x1000, 4));
        // Written ranges are not enumerable: the windows stay refused, not guessed.
        assert_eq!(order.written_pieces(), None);
    }
}
