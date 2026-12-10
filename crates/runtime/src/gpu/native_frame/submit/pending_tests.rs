//! Tests of `pending.rs`: `gpu_read_of_pending_cp_effect` and `write_history_full`. No device, no game: a fake backend
//! whose timelines the test moves, a sparse guest memory.

use super::pending::{self, GPU_READ_OF_PENDING_CP_EFFECT, WRITE_HISTORY_FULL};
use super::*;
use crate::gpu::GFX;
use crate::gpu::native_frame::effects::SparseHost;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

const BASE: u64 = 0x4_0000_0000;
const A: u64 = BASE + 0x1000;
const FAR: u64 = BASE + 0x9000;

#[derive(Default)]
struct Fake {
    vals: [AtomicU64; MAX_QUEUES],
    top: [AtomicU64; MAX_QUEUES],
    next_cmd: AtomicU64,
    barriers: Mutex<Vec<CmdId>>,
}

impl Backend for Fake {
    fn reset_pool(&self, _slot: usize, _pool: usize) -> Result<(), BackendError> {
        Ok(())
    }
    fn begin_cmd(&self, _slot: usize, _pool: usize) -> Result<CmdId, BackendError> {
        Ok(self.next_cmd.fetch_add(1, Ordering::SeqCst) + 100)
    }
    fn wait_barrier(&self, cmd: CmdId) {
        self.barriers.lock().push(cmd);
    }
    fn submit(&self, slot: usize, items: &[SubmitItem]) -> Result<(), BackendError> {
        for i in items {
            self.top[slot].fetch_max(i.value, Ordering::SeqCst);
        }
        Ok(())
    }
    fn value(&self, slot: usize) -> Result<u64, BackendError> {
        Ok(self.vals[slot].load(Ordering::SeqCst))
    }
    fn wait_any(&self, _targets: &[(usize, u64)], _timeout: Duration) -> Result<(), BackendError> {
        std::thread::sleep(Duration::from_millis(1));
        Ok(())
    }
}

struct Rig {
    fake: Arc<Fake>,
    spine: Arc<Spine>,
    host: Arc<SparseHost>,
}

impl Rig {
    fn new() -> Rig {
        let fake = Arc::new(Fake::default());
        let host = Arc::new(SparseHost::new());
        let cfg = Cfg { gpu_stall: Duration::from_millis(60), scan: Duration::from_millis(1), ..Cfg::default() };
        let spine = Spine::new(fake.clone(), host.clone(), cfg);
        Rig { fake, spine, host }
    }
    fn gfx(&self) -> usize {
        self.spine.attach(GFX, "gfx").unwrap()
    }
    fn cs(&self) -> usize {
        self.spine.attach(0x77, "acb").unwrap()
    }
    /// Every submitted batch completes and its effects run.
    fn finish_all(&self) {
        for s in 0..MAX_QUEUES {
            self.fake.vals[s].fetch_max(self.fake.top[s].load(Ordering::SeqCst), Ordering::SeqCst);
        }
        self.spine.step(Instant::now());
    }
    fn hits(&self, reader: usize, start: u64, end: u64) -> bool {
        self.spine.gpu_read_hits_cp_effect(reader, start, end)
    }
}

fn label(addr: u64, value: u64) -> Effect {
    Effect::Label { addr, value, wide: false }
}

/// Every form of an effect that writes: a 32-bit label, a 64-bit label, a clock stamp, deferred words. Each refuses a read of its
/// bytes, and no read of a byte beside them.
#[test]
fn pending_effect_forms_each_refuse_exactly_their_bytes() {
    // (the effect, its first byte, its length)
    let forms: Vec<(Effect, u64, u64)> = vec![
        (label(A, 7), A, 4),
        (Effect::Label { addr: A, value: 7, wide: true }, A, 8),
        (Effect::Stamp { addr: A, at: 0, wide: true }, A, 8),
        (Effect::Stamp { addr: A, at: 0, wide: false }, A, 4),
        (Effect::Words { words: vec![(A, 1), (A + 4, 2)], label: None, gpu: false, note: false }, A, 8),
    ];
    for (e, first, len) in forms {
        let r = Rig::new();
        let (g, c) = (r.gfx(), r.cs());
        r.spine.release(g, vec![e.clone()]).unwrap();
        for reader in [g, c] {
            assert!(r.hits(reader, first, first + len), "{e:?}: its own bytes, read by slot {reader}");
            assert!(r.hits(reader, first + len - 1, first + len + 64), "{e:?}: a range that ends inside it or starts at its last byte");
            assert!(r.hits(reader, first - 64, first + 1), "{e:?}: a range that meets its first byte");
            assert!(!r.hits(reader, first + len, first + len + 64), "{e:?}: the bytes after it");
            assert!(!r.hits(reader, first - 64, first), "{e:?}: the bytes before it");
        }
    }
}

/// Must change nothing: an interrupt, a flip ticket, and words the stream wrote alone are not CPU writes.
#[test]
fn effects_that_write_nothing_refuse_nothing() {
    assert!(pending::cpu_ranges(&Effect::Eop { ctx: 1 }).is_empty());
    assert!(pending::cpu_ranges(&Effect::FlipReady { ticket: 1 }).is_empty());
    assert!(pending::cpu_ranges(&Effect::Words { words: vec![(A, 1)], label: None, gpu: true, note: false }).is_empty());
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs());
    r.spine.release(g, vec![Effect::Eop { ctx: 1 }]).unwrap();
    assert!(!r.hits(g, A, A + 64) && !r.hits(c, A, A + 64));
    // Nothing pending at all: no range is refused, an empty or reversed range included.
    let r = Rig::new();
    let g = r.gfx();
    assert!(!r.hits(g, A, A + 4) && !r.hits(g, A + 4, A) && !r.hits(g, A, A));
    assert_eq!(r.spine.pending_cp_effects(), 0);
}

/// A deferred WRITE_DATA word (behind a pending effect) is a pending CPU effect too, from the open batch or from a closed one.
#[test]
fn deferred_words_are_pending_cp_effects() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs());
    r.spine.release(g, vec![label(FAR, 1)]).unwrap();
    // The queue has a pending effect: this word is deferred (it joins the newest closed batch).
    let batch = r.spine.write_words(g, vec![(A, 9)], None).unwrap();
    assert!(batch.is_some(), "deferred behind the label");
    assert!(r.hits(c, A, A + 4));
    assert!(!r.hits(c, A + 4, A + 8));
    r.spine.end_submission(g, 1, true).unwrap();
    r.finish_all();
    assert!(!r.hits(c, A, A + 4), "written: no longer pending");
    assert_eq!(r.host.get(A), 9);
}

/// The span is a prefilter only: a range inside the span but off every effect is not refused (the exact scan decides).
#[test]
fn a_range_inside_the_span_but_between_effects_is_not_refused() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs());
    r.spine.release(g, vec![label(A, 1), label(FAR, 2)]).unwrap();
    assert!(!r.hits(c, A + 0x100, A + 0x200), "between the two labels");
    assert!(r.hits(c, FAR, FAR + 4));
    assert!(r.hits(c, A, A + 4));
    // Another queue's effect widens nothing for this one: the span is per queue.
    let c2 = r.spine.attach(0x78, "acb2").unwrap();
    r.spine.release(c2, vec![label(BASE + 0x100000, 3)]).unwrap();
    assert!(!r.hits(c, A + 0x100, A + 0x200));
    assert!(r.hits(c, BASE + 0x100000, BASE + 0x100004));
}

/// A read after a WAIT_REG_MEM on that word is not affected: the other queue's work waits for the batch that writes it.
#[test]
fn a_read_after_a_wait_on_the_word_is_not_refused() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs());
    r.spine.release(g, vec![label(A, 7), label(FAR, 8)]).unwrap();
    assert!(r.hits(c, A, A + 4), "before the wait");
    let req = WaitReq { addr: A, wide: false, func: 3, mask: 0xFFFF_FFFF, reference: 7 };
    assert!(matches!(r.spine.wait_mem_for(c, req, None, false), WaitEnd::Ordered));
    assert!(!r.hits(c, A, A + 4), "after the wait on the word");
    // The wait orders against the batch: the batch's other label is covered the same way (one batch, one timeline value).
    assert!(!r.hits(c, FAR, FAR + 4));
    // Another queue that did not wait is still refused.
    let c2 = r.spine.attach(0x78, "acb2").unwrap();
    assert!(r.hits(c2, A, A + 4));
    // The writer's own queue did not wait either.
    assert!(r.hits(g, A, A + 4));
}

/// The writer's own queue: refused until a same-queue wait covered the effect; a stream write of the word orders its own queue only.
#[test]
fn own_queue_reads_follow_its_wait_or_its_stream_write() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs());
    r.spine.release(g, vec![label(A, 7)]).unwrap();
    assert!(r.hits(g, A, A + 4));
    let req = WaitReq { addr: A, wide: false, func: 3, mask: 0xFFFF_FFFF, reference: 7 };
    assert!(matches!(r.spine.wait_mem_for(g, req, None, false), WaitEnd::Ordered));
    assert!(!r.hits(g, A, A + 4), "a same-queue wait covered effect 1 of batch 1");
    // A word deferred later (a new effect past the wait) is refused again, until its stream write is marked.
    let b = r.spine.write_words(g, vec![(FAR, 5)], None).unwrap().unwrap();
    assert!(r.hits(g, FAR, FAR + 4));
    r.spine.mark_streamed(g, b, &[(FAR, 5)]);
    assert!(!r.hits(g, FAR, FAR + 4), "the queue's own stream wrote it at its place");
    assert!(r.hits(c, FAR, FAR + 4), "another queue's work is not ordered by it");
}

/// A published batch's effects are no longer pending, and the queue's bookkeeping returns to empty.
#[test]
fn published_effects_leave_the_pending_set() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs());
    r.spine.release(g, vec![label(A, 7), Effect::Eop { ctx: 1 }]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    assert!(r.hits(c, A, A + 4));
    r.spine.release(g, vec![label(FAR, 8)]).unwrap();
    r.spine.end_submission(g, 2, true).unwrap();
    // Only the first batch completes: the second's label stays pending, and the span shrinks to it.
    r.fake.vals[g].store(1, Ordering::SeqCst);
    r.spine.step(Instant::now());
    assert!(!r.hits(c, A, A + 4));
    assert!(r.hits(c, FAR, FAR + 4));
    assert_eq!(r.spine.pending_cp_effects(), 1);
    r.finish_all();
    assert!(!r.hits(c, FAR, FAR + 4));
    assert_eq!(r.spine.pending_cp_effects(), 0);
}

/// `write_history_full`: an address past the cap is not recorded and is named once per overflow, per queue; nothing is pruned.
#[test]
fn a_full_write_history_is_named_once_per_overflow() {
    let r = Rig::new();
    let g = r.gfx();
    // A few addresses: nothing overflows.
    r.spine.release(g, vec![label(A, 1)]).unwrap();
    r.spine.write_words(g, (0..16).map(|i| (A + 0x100 + 4 * i, 1)).collect(), None).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    r.finish_all();
    assert_eq!(r.spine.take_hist_full(g), 0, "must change nothing under the cap");
    assert_eq!(r.spine.q(g).stats.history_full, 0);
    // The cap is reached by one deferred write of more addresses than the history holds.
    let n = HISTORY_CAP + 3;
    r.spine.release(g, vec![label(A, 2)]).unwrap();
    let words: Vec<(u64, u32)> = (0..n as u64).map(|i| (BASE + 0x100_0000 + 4 * i, 1)).collect();
    r.spine.write_words(g, words, None).unwrap();
    r.spine.end_submission(g, 2, true).unwrap();
    r.finish_all();
    let held = r.spine.hist.lock().len();
    assert_eq!(held, HISTORY_CAP, "nothing pruned, nothing added past the cap");
    let named = r.spine.take_hist_full(g);
    assert_eq!(named, r.spine.q(g).stats.history_full, "the skip-list count is the history_full count");
    assert_eq!(named, (16 + 1 + n - HISTORY_CAP) as u64, "each address that could not be recorded");
    assert_eq!(r.spine.take_hist_full(g), 0, "named once");
    // An address already in the history is still updated at the cap, and not named.
    r.spine.release(g, vec![label(A, 3)]).unwrap();
    r.spine.end_submission(g, 3, true).unwrap();
    r.finish_all();
    assert_eq!(r.spine.take_hist_full(g), 0);
    assert_eq!(WRITE_HISTORY_FULL, "write_history_full");
    assert_eq!(GPU_READ_OF_PENDING_CP_EFFECT, "gpu_read_of_pending_cp_effect");
}

/// A stream write of a dword also covers the same queue's earlier CPU effects to it (the CPU writes them in order, the word last),
/// in an earlier batch too; it covers no other dword and no other queue.
#[test]
fn a_stream_write_covers_earlier_effects_of_the_same_dword_only() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs());
    r.spine.release(g, vec![label(A, 7)]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    r.spine.release(g, vec![label(FAR, 8)]).unwrap();
    let b = r.spine.write_words(g, vec![(A, 9)], None).unwrap().unwrap();
    assert_eq!(b, 2, "the word joined the second batch");
    assert!(r.hits(g, A, A + 4) && r.hits(g, FAR, FAR + 4));
    r.spine.mark_streamed(g, b, &[(A, 9)]);
    assert!(!r.hits(g, A, A + 4), "the label of batch 1 and the word: the stream holds the final value");
    assert!(r.hits(g, FAR, FAR + 4), "another dword stays refused");
    assert!(r.hits(c, A, A + 4), "another queue is not ordered by this queue's stream");
}
