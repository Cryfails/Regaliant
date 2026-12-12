//! Tests of the graphics side batches (`side`): a fake backend that logs every call in the order the spine makes it and checks each call against
//! the order rules (a batch submits after the writers it waits, a side batch after the batch it follows, a batch after the side batch it waits).

use super::*;
use crate::gpu::GFX;
use crate::gpu::native_frame::effects::SparseHost;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Default)]
struct Log {
    /// "submit <slot> <values> sw=<side waits>", "side <slot> u=<value> after=<n> waits=<nonzero waits> bind=<n>", "bind <value>", "reset_side <slot>:<pool>".
    calls: Mutex<Vec<String>>,
    top: [AtomicU64; MAX_QUEUES],
    side_top: [AtomicU64; MAX_QUEUES],
    /// What the device has completed, moved by the test.
    done: [AtomicU64; MAX_QUEUES],
    side_done: [AtomicU64; MAX_QUEUES],
    next: AtomicU64,
    offered: bool,
}

impl Log {
    fn new(offered: bool) -> Arc<Log> {
        Arc::new(Log { offered, ..Default::default() })
    }

    fn calls(&self) -> Vec<String> {
        self.calls.lock().clone()
    }
}

impl Backend for Log {
    fn reset_pool(&self, _slot: usize, _pool: usize) -> Result<(), BackendError> {
        Ok(())
    }
    fn begin_cmd(&self, _slot: usize, _pool: usize) -> Result<CmdId, BackendError> {
        Ok(self.next.fetch_add(1, Ordering::SeqCst) + 100)
    }
    fn wait_barrier(&self, _cmd: CmdId) {}
    fn submit(&self, slot: usize, items: &[SubmitItem]) -> Result<(), BackendError> {
        for it in items {
            for (w, &v) in it.waits.iter().enumerate() {
                assert!(self.top[w].load(Ordering::SeqCst) >= v, "slot {slot} batch {} submitted before its writer {w}:{v}", it.value);
            }
            if let Some(u) = it.side_wait {
                assert!(self.side_top[slot].load(Ordering::SeqCst) >= u, "slot {slot} batch {} submitted before its side batch {u}", it.value);
            }
            self.top[slot].fetch_max(it.value, Ordering::SeqCst);
        }
        let values: Vec<String> = items.iter().map(|i| i.value.to_string()).collect();
        let sw: Vec<String> = items.iter().map(|i| i.side_wait.map_or("-".to_string(), |u| u.to_string())).collect();
        self.calls.lock().push(format!("submit {slot} [{}] sw=[{}]", values.join(","), sw.join(",")));
        Ok(())
    }
    fn value(&self, slot: usize) -> Result<u64, BackendError> {
        Ok(self.done[slot].load(Ordering::SeqCst))
    }
    fn wait_any(&self, _targets: &[(usize, u64)], _timeout: Duration) -> Result<(), BackendError> {
        std::thread::sleep(Duration::from_millis(1));
        Ok(())
    }
    fn bind_sparse(&self, batch: &binds::BindBatch) -> Result<(), BackendError> {
        self.calls.lock().push(format!("bind {}", batch.value));
        Ok(())
    }
    fn side_offered(&self, _slot: usize) -> bool {
        self.offered
    }
    fn side_reset_pool(&self, slot: usize, pool: usize) -> Result<(), BackendError> {
        self.calls.lock().push(format!("reset_side {slot}:{pool}"));
        Ok(())
    }
    fn side_begin_cmd(&self, _slot: usize, _pool: usize) -> Result<CmdId, BackendError> {
        Ok(self.next.fetch_add(1, Ordering::SeqCst) + 100)
    }
    fn side_submit(&self, slot: usize, side: &Side) -> Result<(), BackendError> {
        assert!(self.top[slot].load(Ordering::SeqCst) >= side.after, "the side batch {} of slot {slot} submitted before the batch {} it follows", side.value, side.after);
        for (w, &v) in side.waits.iter().enumerate() {
            assert!(self.top[w].load(Ordering::SeqCst) >= v, "side batch of slot {slot} submitted before its writer {w}:{v}");
        }
        self.side_top[slot].fetch_max(side.value, Ordering::SeqCst);
        let waits: Vec<String> = side.waits.iter().enumerate().filter(|&(_, &v)| v != 0).map(|(w, v)| format!("{w}:{v}")).collect();
        self.calls.lock().push(format!("side {slot} u={} after={} waits=[{}] bind={}", side.value, side.after, waits.join(","), side.bind_wait.map_or("-".to_string(), |v| v.to_string())));
        Ok(())
    }
    fn side_value(&self, slot: usize) -> Result<u64, BackendError> {
        Ok(self.side_done[slot].load(Ordering::SeqCst))
    }
}

fn quick() -> Cfg {
    Cfg {
        gpu_stall: Duration::from_millis(60),
        report: Duration::from_millis(90),
        ring_full: Duration::from_millis(60),
        progress_stall: Duration::from_millis(50),
        scan: Duration::from_millis(1),
        cycle_poll: Duration::from_millis(5),
    }
}

struct Rig {
    log: Arc<Log>,
    spine: Arc<Spine>,
}

impl Rig {
    fn new(offered: bool) -> Rig {
        let log = Log::new(offered);
        let spine = Spine::new(log.clone(), Arc::new(SparseHost::new()), quick());
        Rig { log, spine }
    }

    fn gfx(&self) -> usize {
        self.spine.attach(GFX, "gfx").unwrap()
    }

    fn cs(&self, id: u32) -> usize {
        self.spine.attach(id, &format!("acb{id:#x}")).unwrap()
    }

    /// One recorded side batch of `slot`: the split, the command buffer, the queueing. Returns (after, side value).
    fn side(&self, slot: usize) -> (u64, u64) {
        let after = self.spine.side_split(slot).unwrap();
        let (cmd, pool) = self.spine.side_cmd(slot).unwrap();
        let u = self.spine.queue_side(slot, cmd, pool, after).unwrap();
        (after, u)
    }
}

const CS: u32 = 0x50;

#[test]
fn side_runs_between_the_two_compute_batches() {
    let r = Rig::new(true);
    let s = r.cs(CS);
    r.spine.open_cmd(s).unwrap();
    let (after, u) = r.side(s);
    assert_eq!((after, u), (1, 1));
    // The batch after the side batch holds nothing but its wait, and still counts as work: it is closed and signalled.
    assert_eq!(r.spine.recorded_through(s), 2, "the batch after a side batch counts as work");
    r.spine.open_cmd(s).unwrap();
    assert_eq!(r.spine.flush(s).unwrap(), 2);
    assert_eq!(r.log.calls(), ["submit 1 [1] sw=[-]", "side 1 u=1 after=1 waits=[] bind=-", "submit 1 [2] sw=[1]"]);
    assert_eq!(r.spine.q(s).stats.side_batches, 1);
    assert_eq!(r.spine.q(s).stats.side_splits, 1);
}

#[test]
fn side_waits_an_unsubmitted_writer_then_retries() {
    let r = Rig::new(true);
    let g = r.gfx();
    let s = r.cs(CS);
    // The compute batch waits the graphics queue's batch 1, which is recorded and not submitted.
    r.spine.open_cmd(g).unwrap();
    assert_eq!(r.spine.open_value(g), 1);
    assert!(!r.spine.gpu_wait(s, g, 1).unwrap(), "nothing to close yet");
    r.spine.open_cmd(s).unwrap();
    let (after, u) = r.side(s);
    assert_eq!((after, u), (1, 1));
    r.spine.open_cmd(s).unwrap();
    // Nothing submits: the batch before the side batch waits a value its writer has not submitted.
    let _ = r.spine.flush(s).unwrap();
    assert!(r.log.calls().is_empty(), "{:?}", r.log.calls());
    // The writer submits and the three go in their order (the spine retries the blocked queue).
    r.spine.flush(g).unwrap();
    // (The wait belongs to the batch before the side batch, and the side batch waits that batch: it needs no wait of its own.)
    assert_eq!(r.log.calls(), ["submit 0 [1] sw=[-]", "submit 1 [1] sw=[-]", "side 1 u=1 after=1 waits=[] bind=-", "submit 1 [2] sw=[1]"]);
}

#[test]
fn side_carries_open_waits_and_bind_wait() {
    let r = Rig::new(true);
    let g = r.gfx();
    let s = r.cs(CS);
    // The graphics queue's batch 1 is submitted before the side batch is recorded.
    r.spine.open_cmd(g).unwrap();
    r.spine.flush(g).unwrap();
    r.spine.open_cmd(s).unwrap();
    let after = r.spine.side_split(s).unwrap();
    assert_eq!(after, 1);
    let (cmd, pool) = r.spine.side_cmd(s).unwrap();
    // While the side batch is recorded a use needs the graphics queue's batch 1 and a sparse bind is queued: the (empty) open batch takes both, and the
    // side batch takes them from it (a batch before the bind waits it too, as every batch not yet submitted does).
    assert!(!r.spine.gpu_wait(s, g, 1).unwrap());
    let op = binds::ImageBindOp {
        image: 7, ordered: false,
        blocks: vec![binds::BlockBind { aspect: 1, level: 0, layer: 0, offset: [0; 3], extent: [1, 1, 1], memory: Some(binds::ChunkRef { chunk: 0, offset: 0 }) }],
        opaque: vec![], about: None,
    };
    assert_eq!(r.spine.queue_bind(vec![op]).unwrap(), 1);
    r.spine.queue_side(s, cmd, pool, after).unwrap();
    r.spine.open_cmd(s).unwrap();
    r.spine.flush(s).unwrap();
    assert_eq!(r.log.calls(), [
        "submit 0 [1] sw=[-]",
        "bind 1",
        "submit 1 [1] sw=[-]",
        "side 1 u=1 after=1 waits=[0:1] bind=1",
        "submit 1 [2] sw=[1]",
    ]);
}

#[test]
fn side_after_an_empty_open_batch() {
    let r = Rig::new(true);
    let s = r.cs(CS);
    // Nothing recorded: no wait on the queue, no early close.
    let (after, u) = r.side(s);
    assert_eq!((after, u), (0, 1));
    assert_eq!(r.spine.q(s).stats.side_splits, 0);
    r.spine.open_cmd(s).unwrap();
    r.spine.flush(s).unwrap();
    assert_eq!(r.log.calls(), ["side 1 u=1 after=0 waits=[] bind=-", "submit 1 [1] sw=[1]"]);
    // After a batch that was submitted: the side batch follows it.
    r.log.done[s].store(1, Ordering::SeqCst);
    r.log.side_done[s].store(1, Ordering::SeqCst);
    let (after, u) = r.side(s);
    assert_eq!((after, u), (1, 2));
}

#[test]
fn no_side_submissions_are_unchanged() {
    let r = Rig::new(true);
    let g = r.gfx();
    let s = r.cs(CS);
    r.spine.open_cmd(g).unwrap();
    r.spine.flush(g).unwrap();
    assert!(!r.spine.gpu_wait(s, g, 1).unwrap());
    r.spine.open_cmd(s).unwrap();
    r.spine.flush(s).unwrap();
    // No batch waits a side batch, no side call: the submissions are those of a build without side batches.
    assert_eq!(r.log.calls(), ["submit 0 [1] sw=[-]", "submit 1 [1] sw=[-]"]);
    assert_eq!(r.spine.q(s).stats.side_batches, 0);
    assert_eq!(r.spine.q(s).stats.side_splits, 0);
}

#[test]
fn side_ring_reuse_waits_side_timeline() {
    let r = Rig::new(true);
    let s = r.cs(CS);
    for k in 1..=RING as u64 {
        let (_, u) = r.side(s);
        assert_eq!(u, k);
    }
    // Every pool of the ring holds a side batch the device has not completed.
    let after = r.spine.side_split(s).unwrap();
    let _ = after;
    assert_eq!(r.spine.side_cmd(s).unwrap_err(), Stop(name::RING_FULL_TIMEOUT));
    assert_eq!(r.spine.q(s).stats.t_ring_full, 1);
    // The device completes the first: its pool is reset and handed out again.
    r.log.side_done[s].store(1, Ordering::SeqCst);
    let (_, pool) = r.spine.side_cmd(s).unwrap();
    assert_eq!(pool, 0);
    assert!(r.log.calls().contains(&"reset_side 1:0".to_string()), "{:?}", r.log.calls());
}

#[test]
fn holds_work_and_recorded_through_count_a_side() {
    let r = Rig::new(true);
    let s = r.cs(CS);
    r.spine.open_cmd(s).unwrap();
    r.log.done[s].store(0, Ordering::SeqCst);
    let (_, _) = r.side(s);
    assert!(r.spine.holds_work(s));
    // The staging a side batch reads is released when `recorded_through` is done: that is the batch after it.
    assert_eq!(r.spine.recorded_through(s), 2);
    r.spine.flush(s).unwrap();
    assert_eq!(r.spine.recorded_through(s), 2);
    r.log.done[s].store(2, Ordering::SeqCst);
    r.spine.step(Instant::now());
    assert_eq!(r.spine.done_value(s), 2);
    assert!(!r.spine.holds_work(s));
}

#[test]
fn shutdown_drops_pending_side() {
    let r = Rig::new(true);
    let g = r.gfx();
    let s = r.cs(CS);
    r.spine.open_cmd(g).unwrap();
    assert!(!r.spine.gpu_wait(s, g, 1).unwrap());
    r.spine.open_cmd(s).unwrap();
    r.side(s);
    // The session stops by name: nothing is submitted, the pending side batch is dropped with the queue.
    r.spine.stop_session("test_stop");
    assert_eq!(r.spine.flush(s), Err(Stop("test_stop")));
    assert_eq!(r.spine.side_split(s), Err(Stop("test_stop")));
    assert_eq!(r.spine.queue_side(s, 1, 0, 0), Err(Stop("test_stop")));
    assert!(r.log.calls().is_empty(), "{:?}", r.log.calls());
}

#[test]
fn a_backend_with_no_side_batches_offers_none_and_refuses_by_name() {
    struct Plain;
    impl Backend for Plain {
        fn reset_pool(&self, _: usize, _: usize) -> Result<(), BackendError> { Ok(()) }
        fn begin_cmd(&self, _: usize, _: usize) -> Result<CmdId, BackendError> { Ok(1) }
        fn wait_barrier(&self, _: CmdId) {}
        fn submit(&self, _: usize, _: &[SubmitItem]) -> Result<(), BackendError> { Ok(()) }
        fn value(&self, _: usize) -> Result<u64, BackendError> { Ok(0) }
        fn wait_any(&self, _: &[(usize, u64)], _: Duration) -> Result<(), BackendError> { Ok(()) }
    }
    let spine = Spine::new(Arc::new(Plain), Arc::new(SparseHost::new()), quick());
    let s = spine.attach(CS, "acb").unwrap();
    assert!(!spine.side_offered(s));
    assert_eq!(Plain.side_value(s), Ok(0));
    assert_eq!(Plain.side_begin_cmd(s, 0), Err(BackendError::Failed(SIDE_UNAVAILABLE)));
}
