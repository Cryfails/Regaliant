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
    side_top: [AtomicU64; MAX_QUEUES],
    bind_reached: AtomicU64,
    barriers: Mutex<Vec<CmdId>>,
}

impl Backend for Fake {
    fn reset_pool(&self, _slot: usize, _pool: usize) -> Result<(), BackendError> {
        Ok(())
    }
    fn begin_cmd(&self, _slot: usize, _pool: usize) -> Result<CmdId, BackendError> {
        Ok(self.next_cmd.fetch_add(1, Ordering::SeqCst) + 100)
    }
    fn side_value(&self, slot: usize) -> Result<u64, BackendError> {
        Ok(self.side_top[slot].load(Ordering::SeqCst))
    }
    fn side_begin_cmd(&self, slot: usize, pool: usize) -> Result<CmdId, BackendError> {
        self.begin_cmd(slot, pool)
    }
    fn side_submit(&self, slot: usize, side: &Side) -> Result<(), BackendError> {
        self.side_top[slot].store(side.value, Ordering::SeqCst);
        Ok(())
    }
    fn bind_sparse(&self, _batch: &binds::BindBatch) -> Result<(), BackendError> {
        Ok(())
    }
    fn bind_value(&self) -> Result<u64, BackendError> {
        Ok(self.bind_reached.load(Ordering::SeqCst))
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

pub(crate) struct Rig {
    fake: Arc<Fake>,
    pub(crate) spine: Arc<Spine>,
    host: Arc<SparseHost>,
}

impl Rig {
    pub(crate) fn new() -> Rig {
        let fake = Arc::new(Fake::default());
        let host = Arc::new(SparseHost::new());
        let cfg = Cfg { gpu_stall: Duration::from_millis(60), scan: Duration::from_millis(1), ..Cfg::default() };
        let spine = Spine::new(fake.clone(), host.clone(), cfg);
        Rig { fake, spine, host }
    }
    fn gfx(&self) -> usize {
        self.spine.attach(GFX, "gfx").unwrap()
    }
    pub(crate) fn cs(&self) -> usize {
        self.spine.attach(0x77, "acb").unwrap()
    }
    /// Every submitted batch completes and its effects run.
    pub(crate) fn finish_all(&self) {
        for s in 0..MAX_QUEUES {
            self.fake.vals[s].fetch_max(self.fake.top[s].load(Ordering::SeqCst), Ordering::SeqCst);
        }
        self.spine.step(Instant::now());
    }

    pub(crate) fn signal_game(&self, slot: usize, value: u64) {
        self.fake.vals[slot].fetch_max(value, Ordering::Release);
    }
    fn hits(&self, reader: usize, start: u64, end: u64) -> bool {
        self.spine.gpu_read_hits_cp_effect(reader, start, end)
    }
}

pub(crate) fn readback_fixture_source(
    version: &crate::gpu::native_frame::resource::ResourceVersion,
    declaration: &crate::gpu::native_frame::resource::WriteDeclaration,
    store: &crate::gpu::native_frame::resource::Store,
    backing: crate::gpu::native_frame::resource::Backing,
    bytes: crate::gpu::native_frame::compute::GuestRange,
) -> Result<pending::CpuReadbackSource, Stop> {
    pending::CpuReadbackSource::capture_store(version, declaration, store, backing, bytes)
}

fn label(addr: u64, value: u64) -> Effect {
    Effect::Label { addr, value, wide: false }
}

pub(crate) fn check_distinct_timelines() {
    use crate::gpu::native_frame::{
        compute::GuestRange,
        issue::seam::RangeMark,
        resource::{Backing, Retirement, Storage},
    };

    let r = Rig::new();
    let slot = r.cs();
    let s = &r.spine;
    s.open_cmd(slot).unwrap();
    let after = s.side_split(slot).unwrap();
    let (cmd, pool) = s.side_cmd(slot).unwrap();
    let side = s.side_recording_batch(slot, pool, after).unwrap();
    let main = OrderBatch { timeline: Timeline::Queue(slot), value: after };
    assert_eq!(side.timeline, Timeline::GraphicsSide(slot));
    assert_eq!(s.phase(side), Ok(Phase::Recorded));
    assert!(s.orders_batch(side, main).unwrap());
    assert!(!s.orders_batch(main, side).unwrap());
    assert_eq!(s.side_recording_batch(slot, pool, after + 1), Err(Stop(waits::MISSING_BATCH)));
    let value = s.queue_side(slot, cmd, pool, after).unwrap();
    assert_eq!(value, side.value);
    assert_eq!(s.side_recording_batch(slot, pool, after), Err(Stop(waits::MISSING_BATCH)));
    assert_eq!(s.phase(side), Ok(Phase::Completed));
    assert_eq!(s.phase(main), Ok(Phase::Submitted));
    assert!(s.orders_batch(side, main).unwrap());
    assert!(!s.orders_batch(main, side).unwrap());

    let bind = s.queue_bind(vec![binds::ImageBindOp {
        image: 1,
        blocks: vec![],
        opaque: vec![binds::OpaqueBind { resource_offset: 0, size: 4096, memory: None, metadata: false }],
        ordered: false,
        about: None,
    }]).unwrap();
    let bind = OrderBatch { timeline: Timeline::SparseBind, value: bind };
    assert_eq!(s.phase(bind), Ok(Phase::Recorded));
    assert_eq!(s.advance(bind, Access::CpuWrite { slot: None }), Ok(Dependency::Wait(bind)));
    assert_eq!(s.phase(bind), Ok(Phase::Submitted));
    r.fake.bind_reached.store(bind.value, Ordering::Release);
    assert_eq!(s.phase(bind), Ok(Phase::Completed));
    assert_eq!(s.phase(main), Ok(Phase::Submitted));

    let sealed = Retirement {
        run: Backing {
            allocation: 1,
            storage: Storage::Owned { bytes: GuestRange { base: A, len: 4096 }, offset: 0, lifetime: 1 },
            mark: RangeMark { touched: 0, image: 0, cp: 0, map: 0, copies: 0 },
            watch: 0,
        },
        last_uses: Box::new([main, side, bind]),
    };
    assert_eq!(s.advance_retirement(&sealed), Ok(false));
    r.finish_all();
    assert_eq!(s.advance_retirement(&sealed), Ok(true));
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

/// A device wait can be satisfied before the writer's pending CPU effect writes memory.
#[test]
fn a_foreign_pending_cp_effect_requires_host_publication() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs());
    let batch = r.spine.release(g, vec![label(A, 7), label(FAR, 8)]).unwrap();
    assert!(r.hits(c, A, A + 4), "before the wait");
    let req = WaitReq { addr: A, wide: false, func: 3, mask: 0xFFFF_FFFF, reference: 7 };
    assert!(matches!(r.spine.wait_mem_for(c, req, None, false), WaitEnd::Ordered));
    r.spine.open_cmd(c).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    r.spine.end_submission(c, 1, true).unwrap();
    assert_ne!(r.fake.top[c].load(Ordering::SeqCst), 0, "the reader batch can already submit");
    r.fake.vals[g].store(batch, Ordering::SeqCst);
    assert_eq!(r.host.get(A), 0, "a device signal leaves host bytes unchanged");
    assert!(r.hits(c, A, A + 4), "the matching wait has no CPU publication proof yet");
    assert!(r.hits(c, FAR, FAR + 4), "the other pending label is unproven too");
    assert!(!r.hits(c, A + 4, A + 8), "the adjacent word has no pending effect");
    let c2 = r.spine.attach(0x78, "acb2").unwrap();
    assert!(r.hits(c2, A, A + 4));
    assert!(r.hits(g, A, A + 4));
    r.spine.step(Instant::now());
    assert_eq!(r.host.get(A), 7);
    assert_eq!(r.host.get(FAR), 8);
    for reader in [g, c, c2] {
        assert!(!r.hits(reader, A, A + 4) && !r.hits(reader, FAR, FAR + 4));
    }
}

#[test]
fn ordered_release_import_defers_both_device_families_until_published() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs());
    let s = &r.spine;
    s.open_cmd(c).unwrap();
    let batch = s.release(g, vec![label(A, 7)]).unwrap();
    let request = WaitReq { addr: A, wide: false, func: 3, mask: 0xFFFF_FFFF, reference: 7 };
    assert!(matches!(s.wait_mem_for(c, request, None, false), WaitEnd::Ordered));
    let locate = || s.gpu_read_cp_window(c, A, A + 4, || Some(42));
    assert!(locate().is_err(), "unsubmitted writer");
    s.flush(g).unwrap();
    assert!(s.gpu_read_cp_window(c, A, A + 4, || None::<u32>).is_err(), "snapshot");
    assert_eq!(s.gpu_read_cp_window(c, A + 4, A + 8, || Some(42)), Ok(None));
    {
        let q = s.q(c);
        assert!(locate().is_err(), "no lock inversion");
        assert!(q.publication.is_none());
    }
    assert_eq!(locate(), Ok(Some(42)));
    assert!(r.hits(c, A, A + 4), "strict predicate remains conservative");
    let after = s.side_split(c).unwrap();
    let (cmd, pool) = s.side_cmd(c).unwrap();
    s.queue_side(c, cmd, pool, after).unwrap();
    s.open_cmd(c).unwrap();
    let last = s.flush(c).unwrap();
    assert_eq!(r.fake.top[c].load(Ordering::SeqCst), 1, "earlier work submits");
    assert_eq!(r.fake.side_top[c].load(Ordering::SeqCst), 0);
    r.fake.vals[g].store(batch, Ordering::SeqCst);
    s.retry_closed();
    assert_eq!(r.host.get(A), 0);
    assert_eq!(r.fake.side_top[c].load(Ordering::SeqCst), 0, "device signal is insufficient");
    s.step(Instant::now());
    assert_eq!(r.host.get(A), 7);
    assert_eq!(r.fake.side_top[c].load(Ordering::SeqCst), 1);
    assert_eq!(r.fake.top[c].load(Ordering::SeqCst), last);
    assert_eq!(locate(), Ok(None), "published word takes the usual path");
}

#[test]
fn ordered_release_import_rechecks_every_overlap_and_the_game_batch() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs());
    let s = &r.spine;
    let b = s.release(g, vec![label(A, 7), Effect::Stamp { addr: A + 4, at: 0, wide: false }]).unwrap();
    s.flush(g).unwrap();
    let locate = |len: u64| s.gpu_read_cp_window(c, A, A + len, || Some(42));
    assert!(locate(4).is_err(), "submission alone supplies no wait");
    s.gpu_wait(c, g, b).unwrap();
    assert!(locate(8).is_err(), "timestamp may be unavailable");
    let later = s.release(g, vec![label(A - 4, 8)]).unwrap();
    s.write_words(g, vec![(FAR, 9)], None).unwrap();
    s.flush(g).unwrap();
    assert!(s.gpu_read_cp_window(c, A - 4, A + 4, || Some(42)).is_err(), "later label beyond wait");
    s.gpu_wait(c, g, later).unwrap();
    assert!(s.gpu_read_cp_window(c, FAR, FAR + 4, || Some(42)).is_err(), "deferred word");
    assert!(s.q(c).publication.is_none());
    assert_eq!(locate(4), Ok(Some(42)));
    s.open_cmd(c).unwrap();
    let last = s.flush(c).unwrap();
    assert_eq!(r.fake.top[c].load(Ordering::SeqCst), 0);
    r.fake.vals[g].store(later, Ordering::SeqCst);
    s.step(Instant::now());
    assert_eq!(r.host.get(A), 7);
    assert_eq!(r.fake.top[c].load(Ordering::SeqCst), last);
}

const SPAN: u64 = 0x1_0000;

fn refused(r: &Rig, reader: usize) -> pending::ReadRefusal {
    r.spine.gpu_read_cp_window(reader, BASE, BASE + SPAN, || None::<()>).unwrap_err()
}

/// A refused read is cut before the lowest blocked word of any queue, not before the first one booked, and the receipt says where
/// the blocked run ends. The kept prefix is then clear for the retry.
#[test]
fn a_refused_read_is_cut_before_the_lowest_blocked_word_of_every_queue() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs());
    // Booked high first, then two adjacent low labels: the first found is FAR, the lowest is A.
    r.spine.release(g, vec![label(FAR, 1), label(A, 2), label(A + 4, 3)]).unwrap();
    let hit = refused(&r, c);
    assert_eq!(hit.before_label(BASE, SPAN), Some(A - BASE));
    assert_eq!(hit.extent(), (A - BASE, 8, SPAN - (A - BASE) - 8), "the run is the two adjacent words; FAR lies beyond it");
    assert!(!r.hits(c, BASE, A), "the kept prefix is clear");
    // A foreign queue's label lower still wins, though its slot and booking are later.
    let c2 = r.spine.attach(0x78, "acb2").unwrap();
    r.spine.release(c2, vec![label(BASE + 0x400, 4)]).unwrap();
    let hit = refused(&r, c);
    assert_eq!(hit.before_label(BASE, SPAN), Some(0x400));
    assert_eq!(hit.extent(), (0x400, 4, SPAN - 0x404));
    assert!(!r.hits(c, BASE, BASE + 0x400));
    // A different range than the refused one never borrows the cut.
    assert_eq!(hit.before_label(BASE, SPAN / 2), None);
    assert_eq!(hit.before_label(BASE + 4, SPAN), None);
}

/// Control: only a label is a boundary. A lowest word that is a deferred write, a published word and a word the reader's own queue
/// already ordered are not.
#[test]
fn the_cut_skips_covered_words_and_refuses_other_kinds() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs());
    r.spine.release(g, vec![label(A, 7)]).unwrap();
    // Deferred behind the pending label: a CPU word, not a label.
    r.spine.write_words(g, vec![(BASE + 0x100, 9)], None).unwrap().unwrap();
    let hit = refused(&r, c);
    assert_eq!(hit.extent().0, 0x100, "the deferred word is the lowest blocked word");
    assert_eq!(hit.before_label(BASE, SPAN), None, "a deferred word gives no label boundary");

    // A published label leaves the set: the cut is the pending one beyond it.
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs());
    r.spine.release(g, vec![label(A, 7)]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    r.spine.release(g, vec![label(FAR, 8)]).unwrap();
    r.spine.end_submission(g, 2, true).unwrap();
    r.fake.vals[g].store(1, Ordering::SeqCst);
    r.spine.step(Instant::now());
    let hit = refused(&r, c);
    assert_eq!(hit.before_label(BASE, SPAN), Some(FAR - BASE));
    assert_eq!(hit.extent(), (FAR - BASE, 4, SPAN - (FAR - BASE) - 4));

    // The writer's own queue after its same-queue wait covered the low label: only the later one blocks it.
    let r = Rig::new();
    let g = r.gfx();
    r.spine.release(g, vec![label(A, 7)]).unwrap();
    let req = WaitReq { addr: A, wide: false, func: 3, mask: 0xFFFF_FFFF, reference: 7 };
    assert!(matches!(r.spine.wait_mem_for(g, req, None, false), WaitEnd::Ordered));
    r.spine.write_words(g, vec![(FAR, 5)], None).unwrap().unwrap();
    let hit = refused(&r, g);
    assert_eq!(hit.extent(), (FAR - BASE, 4, SPAN - (FAR - BASE) - 4), "the covered label is not blocked");
    assert!(!r.hits(g, A, A + 4));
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

/// A stream write of one dword does not prove the other half of a wide CPU label or stamp.
#[test]
fn streamed_dwords_cover_only_their_half_of_a_wide_pending_effect() {
    for effect in [Effect::Label { addr: A, value: 7, wide: true }, Effect::Stamp { addr: A, at: 0, wide: true }] {
        for first in [A, A + 4] {
            let other = if first == A { A + 4 } else { A };
            let r = Rig::new();
            let (g, c) = (r.gfx(), r.cs());
            let batch = r.spine.release(g, vec![effect.clone()]).unwrap();
            r.spine.mark_streamed(g, batch, &[(first, 9)]);
            assert!(!r.hits(g, first, first + 4));
            assert!(r.hits(g, other, other + 4));
            assert!(r.hits(g, A + 3, A + 5));
            assert!(r.hits(c, first, first + 4));
            r.spine.mark_streamed(g, batch, &[(other, 10)]);
            assert!(!r.hits(g, A, A + 8));
            assert!(r.hits(c, A, A + 8));
        }
    }
}
