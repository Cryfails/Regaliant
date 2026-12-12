//! Tests of the sparse bind order in the spine (piece prtb3bind): no device. A fake backend that records every submit and every bind in the order
//! the device would see them, and refuses an order Vulkan does not guarantee (a batch that waits a bind not yet bound, a bind that waits work not yet submitted).

use super::binds::{BindBatch, BlockBind, ChunkRef, ImageBindOp};
use super::*;
use crate::gpu::GFX;
use crate::gpu::native_frame::effects::SparseHost;
use std::sync::atomic::AtomicU64;

#[derive(Debug, Clone, PartialEq, Eq)]
enum Ev {
    Submit { slot: usize, value: u64, bind_wait: Option<u64>, waits: WaitValues },
    Bind { value: u64, waits: WaitValues, images: Vec<u64> },
}

#[derive(Default)]
struct BFake {
    log: Mutex<Vec<Ev>>,
    top: [AtomicU64; MAX_QUEUES],
    bind_top: AtomicU64,
    bind_done: AtomicU64,
    next_cmd: AtomicU64,
    fail_bind: AtomicBool,
    batches: Mutex<Vec<BindBatch>>,
}

impl BFake {
    fn events(&self) -> Vec<Ev> {
        self.log.lock().clone()
    }
    fn binds(&self) -> Vec<BindBatch> {
        self.batches.lock().clone()
    }
}

impl Backend for BFake {
    fn reset_pool(&self, _slot: usize, _pool: usize) -> Result<(), BackendError> {
        Ok(())
    }
    fn begin_cmd(&self, _slot: usize, _pool: usize) -> Result<CmdId, BackendError> {
        Ok(self.next_cmd.fetch_add(1, Ordering::SeqCst) + 100)
    }
    fn wait_barrier(&self, _cmd: CmdId) {}
    fn submit(&self, slot: usize, items: &[SubmitItem]) -> Result<(), BackendError> {
        for i in items {
            for (w, &v) in i.waits.iter().enumerate() {
                assert!(self.top[w].load(Ordering::SeqCst) >= v, "slot {slot} submitted before its writer {w}:{v}");
            }
            if let Some(b) = i.bind_wait {
                assert!(self.bind_top.load(Ordering::SeqCst) >= b, "slot {slot} batch {} waits bind {b} that was never submitted", i.value);
            }
            self.log.lock().push(Ev::Submit { slot, value: i.value, bind_wait: i.bind_wait, waits: i.waits });
            self.top[slot].fetch_max(i.value, Ordering::SeqCst);
        }
        Ok(())
    }
    fn value(&self, _slot: usize) -> Result<u64, BackendError> {
        Ok(0)
    }
    fn wait_any(&self, _targets: &[(usize, u64)], _timeout: Duration) -> Result<(), BackendError> {
        std::thread::sleep(Duration::from_millis(1));
        Ok(())
    }
    fn bind_sparse(&self, batch: &BindBatch) -> Result<(), BackendError> {
        if self.fail_bind.load(Ordering::SeqCst) {
            return Err(BackendError::Failed("vkQueueBindSparse"));
        }
        for (w, &v) in batch.waits.iter().enumerate() {
            assert!(self.top[w].load(Ordering::SeqCst) >= v, "the bind waits {w}:{v} before it was submitted");
        }
        assert!(batch.value > self.bind_top.load(Ordering::SeqCst), "bind values only grow");
        self.bind_top.store(batch.value, Ordering::SeqCst);
        self.log.lock().push(Ev::Bind { value: batch.value, waits: batch.waits, images: batch.images.iter().map(|i| i.image).collect() });
        self.batches.lock().push(batch.clone());
        Ok(())
    }
    fn bind_value(&self) -> Result<u64, BackendError> {
        Ok(self.bind_done.load(Ordering::SeqCst))
    }
}

struct Rig {
    fake: Arc<BFake>,
    spine: Arc<Spine>,
}

impl Rig {
    fn new() -> Rig {
        let fake = Arc::new(BFake::default());
        let spine = Spine::new(fake.clone(), Arc::new(SparseHost::new()), Cfg::default());
        Rig { fake, spine }
    }
    fn gfx(&self) -> usize {
        self.spine.attach(GFX, "gfx").unwrap()
    }
    fn cs(&self, id: u32) -> usize {
        self.spine.attach(id, &format!("acb{id:#x}")).unwrap()
    }
    /// A batch of work on `slot` (a label effect closes one), not submitted.
    fn work(&self, slot: usize) -> u64 {
        self.spine.release(slot, vec![Effect::Label { addr: 0x4_0000_1000, value: 1, wide: false }]).unwrap()
    }
    fn end(&self, slot: usize, index: u64) {
        self.spine.end_submission(slot, index, true).unwrap();
    }
}

fn block(level: u32, mem: Option<u64>) -> BlockBind {
    BlockBind { aspect: 1, level, layer: 0, offset: [0, 0, 0], extent: [256, 256, 1], memory: mem.map(|o| ChunkRef { chunk: 0, offset: o }) }
}

fn op(image: u64, level: u32, mem: Option<u64>) -> ImageBindOp {
    ImageBindOp { image, blocks: vec![block(level, mem)], opaque: vec![], ordered: false, about: None }
}

fn waits_of(pairs: &[(usize, u64)]) -> WaitValues {
    let mut w = [0; MAX_QUEUES];
    for &(s, v) in pairs {
        w[s] = v;
    }
    w
}

#[test]
fn the_bind_value_precedes_the_next_submits_wait_on_every_queue() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs(0x50));
    // Gfx has submitted batch 1; the compute queue has a closed batch not yet submitted.
    assert_eq!(r.work(g), 1);
    r.end(g, 1);
    assert_eq!(r.work(c), 1);
    let v = r.spine.queue_bind(vec![op(7, 0, Some(0))]).unwrap();
    assert_eq!(v, 1);
    assert!(r.fake.binds().is_empty(), "queued, not yet submitted: nothing waits on the CPU and nothing is called early");
    r.spine.submit_binds().unwrap();
    // The bind waits only what was submitted (gfx 1; the compute batch is not submitted and waits the bind instead).
    assert_eq!(r.fake.binds()[0].waits, waits_of(&[(g, 1)]));
    // The compute queue's closed batch and gfx's next batch both wait bind 1.
    r.end(c, 1);
    r.work(g);
    r.end(g, 2);
    let ev = r.fake.events();
    assert!(matches!(ev[1], Ev::Bind { value: 1, .. }), "{ev:?}");
    assert!(ev.iter().any(|e| matches!(e, Ev::Submit { slot, value: 1, bind_wait: Some(1), .. } if *slot == c)), "{ev:?}");
    assert!(ev.iter().any(|e| matches!(e, Ev::Submit { slot, value: 2, bind_wait: Some(1), .. } if *slot == g)), "{ev:?}");
    // The bind comes before every batch that waits it in the order the device sees.
    let bind_at = ev.iter().position(|e| matches!(e, Ev::Bind { .. })).unwrap();
    for (i, e) in ev.iter().enumerate() {
        if matches!(e, Ev::Submit { bind_wait: Some(_), .. }) {
            assert!(i > bind_at);
        }
    }
}

#[test]
fn a_batch_waits_the_bind_once_and_a_batch_after_that_does_not() {
    let r = Rig::new();
    let g = r.gfx();
    r.spine.queue_bind(vec![op(7, 0, Some(0))]).unwrap();
    r.spine.submit_binds().unwrap();
    r.work(g);
    r.end(g, 1);
    r.work(g);
    r.end(g, 2);
    let waits: Vec<Option<u64>> = r.fake.events().iter().filter_map(|e| if let Ev::Submit { bind_wait, .. } = e { Some(*bind_wait) } else { None }).collect();
    assert_eq!(waits, vec![Some(1), None]);
}

#[test]
fn a_batch_that_waits_a_bind_submits_the_open_bind_first() {
    let r = Rig::new();
    let g = r.gfx();
    r.work(g);
    r.spine.queue_bind(vec![op(7, 0, None)]).unwrap();
    // No submit_binds: the batch's own submit finds the open bind and sends it first.
    r.end(g, 1);
    let ev = r.fake.events();
    assert!(matches!(ev[0], Ev::Bind { value: 1, .. }) && matches!(ev[1], Ev::Submit { bind_wait: Some(1), .. }), "{ev:?}");
    assert_eq!(r.fake.binds()[0].waits, [0; MAX_QUEUES], "the batch recorded before the bind was not submitted: the bind does not wait it");
}

#[test]
fn flush_sends_an_open_bind_even_when_the_queue_has_no_work() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs(0x51));
    r.spine.queue_bind(vec![op(7, 0, Some(0))]).unwrap();
    r.spine.flush(c).unwrap();
    assert_eq!(r.fake.binds().len(), 1);
    // A queue that records after it still waits it.
    r.work(g);
    r.end(g, 1);
    assert!(matches!(r.fake.events().last(), Some(Ev::Submit { bind_wait: Some(1), .. })));
}

#[test]
fn two_binds_in_one_gap_merge_into_one_batch() {
    let r = Rig::new();
    let g = r.gfx();
    r.work(g);
    r.end(g, 1);
    let a = r.spine.queue_bind(vec![op(7, 0, Some(0))]).unwrap();
    let b = r.spine.queue_bind(vec![op(8, 0, Some(0x10000)), op(7, 1, Some(0x20000))]).unwrap();
    assert_eq!((a, b), (1, 1), "the second change set joins the first batch: one value");
    r.spine.submit_binds().unwrap();
    let batches = r.fake.binds();
    assert_eq!(batches.len(), 1, "one vkQueueBindSparse");
    assert_eq!(batches[0].images.iter().map(|i| (i.image, i.blocks.len())).collect::<Vec<_>>(), vec![(7, 2), (8, 1)]);
    // The same range bound twice in one gap is bound once, the later one wins.
    let r2 = Rig::new();
    r2.spine.queue_bind(vec![op(7, 0, Some(0))]).unwrap();
    r2.spine.queue_bind(vec![op(7, 0, None)]).unwrap();
    r2.spine.submit_binds().unwrap();
    let b = &r2.fake.binds()[0];
    assert_eq!(b.images.len(), 1);
    assert_eq!(b.images[0].blocks, vec![block(0, None)]);
}

#[test]
fn a_bind_after_the_gap_is_a_new_batch_that_waits_the_newer_work() {
    let r = Rig::new();
    let g = r.gfx();
    r.spine.queue_bind(vec![op(7, 0, Some(0))]).unwrap();
    r.spine.submit_binds().unwrap();
    r.work(g);
    r.end(g, 1);
    let v = r.spine.queue_bind(vec![op(7, 0, None)]).unwrap();
    assert_eq!(v, 2);
    r.spine.submit_binds().unwrap();
    let batches = r.fake.binds();
    assert_eq!((batches[0].value, batches[1].value), (1, 2));
    assert_eq!(batches[1].waits, waits_of(&[(g, 1)]), "the unbind waits the batch that may read the pages");
    // The next batch waits 2 (and so 1, which signalled before it).
    r.work(g);
    r.end(g, 2);
    assert!(matches!(r.fake.events().last(), Some(Ev::Submit { value: 2, bind_wait: Some(2), .. })));
}

#[test]
fn the_unbind_of_work_in_flight_waits_it_and_the_pool_reads_the_bind_timeline() {
    let r = Rig::new();
    let g = r.gfx();
    r.work(g);
    r.end(g, 1);
    r.fake.bind_done.store(0, Ordering::SeqCst);
    assert_eq!(r.spine.bind_done(), 0);
    r.spine.queue_bind(vec![op(7, 0, None)]).unwrap();
    r.spine.submit_binds().unwrap();
    r.fake.bind_done.store(1, Ordering::SeqCst);
    assert_eq!(r.spine.bind_done(), 1, "the page pool sees the value the device has passed");
}

#[test]
fn with_no_sparse_image_no_bind_is_made_and_the_submit_waits_are_unchanged() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs(0x50));
    assert_eq!(r.work(g), 1);
    assert_eq!(r.work(c), 1);
    // A cross-queue wait recorded the way the spine does it today.
    r.spine.gpu_wait(c, g, 1).unwrap();
    r.work(c);
    r.end(g, 1);
    r.end(c, 1);
    r.spine.flush(g).unwrap();
    assert_eq!(r.spine.queue_bind(vec![]).unwrap(), 0);
    assert_eq!(r.spine.queue_bind(vec![ImageBindOp { image: 9, ..Default::default() }]).unwrap(), 0, "an op with no bind is nothing");
    r.spine.submit_binds().unwrap();
    let ev = r.fake.events();
    assert!(ev.iter().all(|e| matches!(e, Ev::Submit { bind_wait: None, .. })), "{ev:?}");
    assert!(r.fake.binds().is_empty());
    let waited: Vec<WaitValues> = ev.iter().filter_map(|e| if let Ev::Submit { waits, .. } = e { Some(*waits) } else { None }).collect();
    assert!(waited.contains(&waits_of(&[(g, 1)])), "the queue wait is as before: {waited:?}");
    assert_eq!(r.spine.bind_done(), 0);
}

#[test]
fn a_refused_bind_stops_the_session_by_name() {
    let r = Rig::new();
    let g = r.gfx();
    r.fake.fail_bind.store(true, Ordering::SeqCst);
    r.work(g);
    r.spine.queue_bind(vec![op(7, 0, Some(0))]).unwrap();
    assert_eq!(r.spine.submit_binds().unwrap_err(), Stop(name::STOP_SUBMIT_FAILED));
    assert_eq!(r.spine.fatal(), Some(name::STOP_SUBMIT_FAILED));
    assert!(r.spine.queue_bind(vec![op(7, 1, Some(0))]).is_err());
}

fn ordered(image: u64, level: u32, mem: Option<u64>) -> ImageBindOp {
    ImageBindOp { ordered: true, ..op(image, level, mem) }
}

/// The game's own unmap (an ordered change set): a batch recorded before it that is still unsubmitted goes to the device first, the bind waits it, and a
/// batch recorded after the bind waits the bind: the game's order holds.
#[test]
fn an_ordered_unmap_submits_the_work_recorded_before_it_and_waits_it() {
    let r = Rig::new();
    let g = r.gfx();
    assert_eq!(r.work(g), 1, "a draw the game recorded before the unmap, closed and not submitted");
    let v = r.spine.queue_bind(vec![ordered(7, 0, None)]).unwrap();
    assert_eq!(v, 1);
    r.spine.submit_binds().unwrap();
    let ev = r.fake.events();
    assert!(matches!(ev[0], Ev::Submit { value: 1, bind_wait: None, .. }), "the earlier batch runs first and waits no bind: {ev:?}");
    assert!(matches!(ev[1], Ev::Bind { value: 1, waits, .. } if waits == waits_of(&[(g, 1)])), "the bind waits the earlier batch: {ev:?}");
    r.work(g);
    r.end(g, 2);
    assert!(matches!(r.fake.events().last(), Some(Ev::Submit { value: 2, bind_wait: Some(1), .. })), "a batch recorded after the unmap waits it");
}

/// An open bind batch (queued earlier in the gap) is sent before the work it ordered, so the later ordered change gets its own batch after that work.
#[test]
fn an_ordered_change_after_an_open_bind_sends_that_bind_then_the_work_then_its_own_bind() {
    let r = Rig::new();
    let g = r.gfx();
    assert_eq!(r.spine.queue_bind(vec![op(7, 0, Some(0))]).unwrap(), 1);
    assert_eq!(r.work(g), 1, "a draw recorded after the first bind: it waits bind 1");
    let v = r.spine.queue_bind(vec![ordered(7, 0, None)]).unwrap();
    assert_eq!(v, 2, "a new batch: the draw must run between the two");
    r.spine.submit_binds().unwrap();
    let ev = r.fake.events();
    assert!(matches!(ev[0], Ev::Bind { value: 1, .. }), "{ev:?}");
    assert!(matches!(ev[1], Ev::Submit { value: 1, bind_wait: Some(1), .. }), "{ev:?}");
    assert!(matches!(ev[2], Ev::Bind { value: 2, waits, .. } if waits == waits_of(&[(g, 1)])), "{ev:?}");
}

/// Must change nothing: a creation's or a release's change set (not ordered) leaves the recorded batch where it was (the existing rule).
#[test]
fn an_unordered_change_does_not_submit_the_work_recorded_before_it() {
    let r = Rig::new();
    let g = r.gfx();
    r.work(g);
    r.spine.queue_bind(vec![op(7, 0, Some(0))]).unwrap();
    assert!(r.fake.events().is_empty(), "nothing went to the device");
    r.spine.submit_binds().unwrap();
    assert_eq!(r.fake.binds()[0].waits, [0; MAX_QUEUES]);
}
