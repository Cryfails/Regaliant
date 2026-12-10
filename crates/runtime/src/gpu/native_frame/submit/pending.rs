//! Two named refusals of the spine (ex3refuse):
//!
//! * `gpu_read_of_pending_cp_effect`: a GPU read of guest memory (a buffer or window binding, an index range, an indirect
//!   argument: every range the live engine hands the device as a window) whose range overlaps a word that a CPU effect of any
//!   queue has booked and not yet written (a RELEASE_MEM label or clock stamp, or a deferred WRITE_DATA word) is refused by that
//!   name. The CPU writes such a word when the batch that holds it is done, and a RELEASE_MEM gives no order to later shaders: a
//!   shader or draw that reads the word without a CP wait is a race in the game itself. A read the engine has ordered after
//!   the effect is not affected: the queue's recorded work waits for the batch (a WAIT_REG_MEM on the word ordered it,
//!   `order_wait`, `waited_a`), or the batch is done, or the word was also written by the reader's own queue stream at its place
//!   (`mark_streamed`: the live engine writes a deferred word in the stream too when a CPU effect is also its writer).
//! * `write_history_full`: the write history holds `HISTORY_CAP` addresses; a new address past it is not recorded. The overflow
//!   is named in the queue's skip list (`take_hist_full`), apart from the `history_full` count, so a wait on an address the
//!   history could not record is not read as proven. Nothing is pruned.
//!
//! Cost. Per effect booked: one leaf lock and one push (per word of a deferred write). Per batch published: one leaf lock of the
//! queue and a retain over its few pending effects. Per GPU read range: one relaxed load of a queue mask when nothing is pending
//! (the usual case); else two compares per queue with pending effects and, only inside that queue's span (min and max address),
//! an exact scan of its pending effects. No queue lock is taken: the list locks are leaves (taken under a queue lock by the
//! booking side, never held while taking any other lock), so the check is safe under a recorder's or the image store's lock.

use super::{Effect, MAX_QUEUES, Spine};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

/// A GPU read of a range that a pending CPU effect of some queue will write, not ordered after it.
pub const GPU_READ_OF_PENDING_CP_EFFECT: &str = "gpu_read_of_pending_cp_effect";
/// A new address could not be recorded in the full write history.
pub const WRITE_HISTORY_FULL: &str = "write_history_full";

/// One word (or label, or stamp) a CPU effect will write when its batch is done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendEff {
    start: u64,
    end: u64,
    /// The batch (of the queue whose list holds this) whose completion writes it.
    batch: u64,
    /// The 1-based position of the effect in its batch (`pending_for`'s numbering).
    effect: usize,
    /// The queue's own command stream also wrote the word at its place: a read of the same queue is ordered after it.
    streamed: bool,
}

/// The pending CPU effects of every queue, kept for the GPU readers' check.
pub(super) struct Pend {
    /// Queues with at least one pending CPU effect (bit per slot).
    mask: AtomicU8,
    /// The span of each queue's pending effects: lowest start and highest end (`lo` is `u64::MAX`, `hi` 0 when none).
    lo: [AtomicU64; MAX_QUEUES],
    hi: [AtomicU64; MAX_QUEUES],
    list: [Mutex<Vec<PendEff>>; MAX_QUEUES],
    /// `Q::waited_effect` of each queue: the effect of the queue's own batch its last same-queue wait covered.
    waited_effect: [AtomicU64; MAX_QUEUES],
    /// Addresses the write history could not record, not yet named in a skip list.
    hist_full: [AtomicU64; MAX_QUEUES],
}

impl Default for Pend {
    fn default() -> Pend {
        Pend {
            mask: AtomicU8::new(0),
            lo: std::array::from_fn(|_| AtomicU64::new(u64::MAX)),
            hi: std::array::from_fn(|_| AtomicU64::new(0)),
            list: std::array::from_fn(|_| Mutex::new(Vec::new())),
            waited_effect: std::array::from_fn(|_| AtomicU64::new(0)),
            hist_full: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }
}

/// The ranges the CPU writes when `e`'s batch is done: the words of a deferred WRITE_DATA (not words the queue's stream wrote
/// alone, `gpu: true`), a label (32 or 64 bits) or a clock stamp (64 bits when `wide`, else the low 32). Nothing for an interrupt or a flip ticket.
pub(super) fn cpu_ranges(e: &Effect) -> Vec<(u64, u64)> {
    match e {
        Effect::Words { words, gpu: false, .. } => words.iter().map(|&(a, _)| (a, a + 4)).collect(),
        Effect::Words { gpu: true, .. } => Vec::new(),
        Effect::Label { addr, wide, .. } => vec![(*addr, *addr + if *wide { 8 } else { 4 })],
        Effect::Stamp { addr, wide, .. } => vec![(*addr, *addr + if *wide { 8 } else { 4 })],
        Effect::Eop { .. } | Effect::FlipReady { .. } => Vec::new(),
    }
}

impl Pend {
    /// An effect of `slot`'s batch `batch`, at position `effect` in it, that writes `ranges` when the batch is done.
    pub(super) fn note(&self, slot: usize, batch: u64, effect: usize, ranges: &[(u64, u64)]) {
        if ranges.is_empty() {
            return;
        }
        let mut l = self.list[slot].lock();
        for &(start, end) in ranges {
            l.push(PendEff { start, end, batch, effect, streamed: false });
            self.lo[slot].fetch_min(start, Ordering::Release);
            self.hi[slot].fetch_max(end, Ordering::Release);
        }
        self.mask.fetch_or(1 << slot, Ordering::Release);
    }

    /// Every batch of `slot` up to `done` has run its effects: they are written, no longer pending.
    pub(super) fn retire(&self, slot: usize, done: u64) {
        let mut l = self.list[slot].lock();
        l.retain(|e| e.batch > done);
        if l.is_empty() {
            self.mask.fetch_and(!(1 << slot), Ordering::Release);
            self.lo[slot].store(u64::MAX, Ordering::Release);
            self.hi[slot].store(0, Ordering::Release);
        } else {
            self.lo[slot].store(l.iter().map(|e| e.start).min().unwrap_or(u64::MAX), Ordering::Release);
            self.hi[slot].store(l.iter().map(|e| e.end).max().unwrap_or(0), Ordering::Release);
        }
    }

    /// The queue's stream wrote `words` of its batch `batch` at their place (a deferred word that a CPU effect also writes). The
    /// CPU effects are written in order, the word's own last: the value the stream holds is the one the memory ends with, for
    /// the word and for the effects of this queue's earlier batches (or earlier in this one) to the same dword.
    pub(super) fn mark_streamed(&self, slot: usize, batch: u64, words: &[(u64, u32)]) {
        let mut l = self.list[slot].lock();
        for e in l.iter_mut().filter(|e| e.batch <= batch) {
            if words.iter().any(|&(a, _)| e.start < a + 4 && a < e.end) {
                e.streamed = true;
            }
        }
    }
}

impl Spine {
    /// Whether a GPU read of `[start, end)` recorded now on queue `reader` is ordered after no CPU effect that will write a word of
    /// it: true is `gpu_read_of_pending_cp_effect`. Lock-free of every queue (see the module text).
    #[inline]
    pub fn gpu_read_hits_cp_effect(&self, reader: usize, start: u64, end: u64) -> bool {
        let mask = self.pend.mask.load(Ordering::Acquire);
        if mask == 0 || end <= start {
            return false;
        }
        (0..MAX_QUEUES).any(|w| mask & (1 << w) != 0 && self.pend_unordered(reader, w, start, end))
    }

    fn pend_unordered(&self, reader: usize, w: usize, start: u64, end: u64) -> bool {
        let p = &self.pend;
        if end <= p.lo[w].load(Ordering::Acquire) || start >= p.hi[w].load(Ordering::Acquire) {
            return false;
        }
        let l = p.list[w].lock();
        l.iter().any(|e| e.start < end && start < e.end && !self.pend_ordered(reader, w, e))
    }

    /// Whether reader's work recorded now is ordered after the effect: its batch is done, or the reader's recorded work waits for it.
    fn pend_ordered(&self, reader: usize, w: usize, e: &PendEff) -> bool {
        if self.done_a[w].load(Ordering::Acquire) >= e.batch {
            return true;
        }
        let waited = self.waited_a[reader][w].load(Ordering::Acquire);
        if w != reader {
            return waited >= e.batch;
        }
        // The queue's own effects: a stream write of the word, or a same-queue wait that covered this effect.
        e.streamed || waited > e.batch || (waited == e.batch && e.effect as u64 <= self.pend.waited_effect[w].load(Ordering::Acquire))
    }

    /// The queue's stream also wrote `words` of its batch `batch` at their place (`LiveCp::cpu_words`, `stream`).
    pub fn mark_streamed(&self, slot: usize, batch: u64, words: &[(u64, u32)]) {
        self.pend.mark_streamed(slot, batch, words);
    }

    /// Addresses the history could not record on queue `slot` since the last call: named `write_history_full` in the skip list.
    pub fn take_hist_full(&self, slot: usize) -> u64 {
        self.pend.hist_full[slot].swap(0, Ordering::AcqRel)
    }

    pub(super) fn pend_hist_full(&self, slot: usize) {
        self.pend.hist_full[slot].fetch_add(1, Ordering::AcqRel);
    }

    pub(super) fn pend_waited_effect(&self, slot: usize, effect: usize) {
        self.pend.waited_effect[slot].store(effect as u64, Ordering::Release);
    }

    /// Pending CPU effects across queues (a diagnosis).
    pub fn pending_cp_effects(&self) -> usize {
        self.pend.list.iter().map(|l| l.lock().len()).sum()
    }
}
