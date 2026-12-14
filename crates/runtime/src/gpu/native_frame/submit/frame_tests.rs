//! Tests of the command pool frame ring (a pool per frame in flight, many batches per pool) and of the ring-full time book: a fake backend that
//! logs every call in the order the spine makes it and checks each call against the rules (a command buffer is ended when its batch closes and
//! before it is submitted, a pool is reset only when it is begun again for a new frame, a batch submits after the writers it waits).

use super::*;
use crate::gpu::GFX;
use crate::gpu::native_frame::effects::SparseHost;
use parking_lot::Mutex;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[derive(Default)]
struct Log {
    /// "begin <slot>:<pool>", "reset <slot>:<pool>", "end <slot> <value>", "submit <slot> [<values>]".
    calls: Mutex<Vec<String>>,
    /// The command buffers `end_cmd` ended.
    ended: Mutex<HashSet<CmdId>>,
    top: [AtomicU64; MAX_QUEUES],
    /// What the device has completed, moved by the test.
    done: [AtomicU64; MAX_QUEUES],
    next: AtomicU64,
    fail_end: AtomicBool,
}

impl Log {
    fn new() -> Arc<Log> {
        Arc::new(Log::default())
    }

    fn calls(&self) -> Vec<String> {
        self.calls.lock().clone()
    }

    fn count(&self, what: &str) -> usize {
        self.calls.lock().iter().filter(|c| c.as_str() == what).count()
    }

    fn position(&self, what: &str) -> Option<usize> {
        self.calls.lock().iter().position(|c| c == what)
    }
}

impl Backend for Log {
    fn reset_pool(&self, slot: usize, pool: usize) -> Result<(), BackendError> {
        self.calls.lock().push(format!("reset {slot}:{pool}"));
        Ok(())
    }
    fn begin_cmd(&self, slot: usize, pool: usize) -> Result<CmdId, BackendError> {
        let id = self.next.fetch_add(1, Ordering::SeqCst) + 100;
        self.calls.lock().push(format!("begin {slot}:{pool}"));
        Ok(id)
    }
    fn end_cmd(&self, slot: usize, cmd: CmdId, value: u64) -> Result<(), BackendError> {
        if self.fail_end.load(Ordering::SeqCst) {
            return Err(BackendError::Failed("vkEndCommandBuffer"));
        }
        assert!(self.ended.lock().insert(cmd), "command buffer {cmd} ended twice");
        self.calls.lock().push(format!("end {slot} {value}"));
        Ok(())
    }
    fn wait_barrier(&self, _cmd: CmdId) {}
    fn submit(&self, slot: usize, items: &[SubmitItem]) -> Result<(), BackendError> {
        for it in items {
            if let Some(cmd) = it.cmd {
                assert!(self.ended.lock().contains(&cmd), "batch {} of slot {slot} submitted before its command buffer was ended", it.value);
            }
            for (w, &v) in it.waits.iter().enumerate() {
                assert!(self.top[w].load(Ordering::SeqCst) >= v, "slot {slot} batch {} submitted before its writer {w}:{v}", it.value);
            }
            self.top[slot].fetch_max(it.value, Ordering::SeqCst);
        }
        let values: Vec<String> = items.iter().map(|i| i.value.to_string()).collect();
        self.calls.lock().push(format!("submit {slot} [{}]", values.join(",")));
        Ok(())
    }
    fn value(&self, slot: usize) -> Result<u64, BackendError> {
        Ok(self.done[slot].load(Ordering::SeqCst))
    }
    fn wait_any(&self, _targets: &[(usize, u64)], _timeout: Duration) -> Result<(), BackendError> {
        std::thread::sleep(Duration::from_millis(1));
        Ok(())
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
    fn new() -> Rig {
        let log = Log::new();
        let spine = Spine::new(log.clone(), Arc::new(SparseHost::new()), quick());
        Rig { log, spine }
    }

    fn gfx(&self) -> usize {
        self.spine.attach(GFX, "gfx").unwrap()
    }

    fn cs(&self, id: u32) -> usize {
        self.spine.attach(id, &format!("acb{id:#x}")).unwrap()
    }

    /// One batch with a command buffer, closed by a label: its value.
    fn batch(&self, slot: usize) -> u64 {
        self.spine.open_cmd(slot).unwrap();
        self.spine.release(slot, vec![Effect::Label { addr: 0x4_0000_1000 + 8 * slot as u64, value: 1, wide: false }]).unwrap()
    }

    /// The device completes everything up to `value` on `slot`; one completion pass.
    fn complete(&self, slot: usize, value: u64) {
        self.log.done[slot].fetch_max(value, Ordering::SeqCst);
        self.spine.step(Instant::now());
    }

    fn pool_of_ring(&self, slot: usize) -> (Option<usize>, Vec<(u64, u32)>) {
        let q = self.spine.q(slot);
        (q.cur, q.ring.iter().map(|p| (p.last_value, p.batches)).collect())
    }
}

const CS: u32 = 0x50;

/// Many batches of one frame come from one pool, with no reset, whether the device has finished them or not and whether the queue is the
/// graphics queue or a compute queue (a compute queue's frame is the flips the spine saw).
#[test]
fn frame_batches_of_one_frame_share_one_pool_and_it_is_never_reset_inside_the_frame() {
    for compute in [false, true] {
        let r = Rig::new();
        let slot = if compute { r.cs(CS) } else { r.gfx() };
        for _ in 0..10 {
            r.batch(slot);
        }
        assert_eq!(r.log.count(&format!("begin {slot}:0")), 10, "every batch of the frame begins in pool 0");
        assert_eq!(r.log.count(&format!("begin {slot}:1")) + r.log.count(&format!("begin {slot}:2")), 0);
        // The device finishes all ten; the frame goes on in the same pool, and nothing is reset.
        r.spine.flush(slot).unwrap();
        r.complete(slot, 10);
        r.batch(slot);
        assert_eq!(r.log.count(&format!("begin {slot}:0")), 11);
        assert_eq!(r.log.count(&format!("reset {slot}:0")), 0, "a pool is not reset inside its frame");
        let (cur, ring) = r.pool_of_ring(slot);
        assert_eq!((cur, ring[0].1), (Some(0), 11));
        assert_eq!(r.spine.frames_begun.load(Ordering::Relaxed), 1);
    }
}

/// A flip ends the frame: the next batch takes the next pool. The pool of an old frame is reset only when it is taken for a new frame and
/// its newest batch is done: a frame with some of its batches done is not reset, and the reader blocks for it (the frames in flight limit).
#[test]
fn frame_pool_is_reset_when_its_last_batch_is_done_and_the_reader_blocks_only_at_the_limit() {
    let r = Rig::new();
    let g = r.gfx();
    // Frame 0: batches 1, 2, 3. Frame 1: 4, 5. Frame 2: 6.
    for _ in 0..3 {
        r.batch(g);
    }
    r.spine.at_flip(g).unwrap();
    for _ in 0..2 {
        r.batch(g);
    }
    r.spine.at_flip(g).unwrap();
    r.batch(g);
    r.spine.at_flip(g).unwrap();
    assert_eq!(r.pool_of_ring(g), (Some(2), vec![(3, 3), (5, 2), (6, 1)]));
    assert_eq!(r.log.count("begin 0:0"), 3);
    assert_eq!(r.log.count("begin 0:1"), 2);
    assert_eq!(r.log.count("begin 0:2"), 1);
    // The fourth frame: frame 0 has batches 1 and 2 done but not 3. No pool is free: the reader waits, then refuses by name.
    r.complete(g, 2);
    assert_eq!(r.spine.open_cmd(g), Err(Stop(name::RING_FULL_TIMEOUT)));
    assert_eq!(r.log.count("reset 0:0"), 0, "a frame whose last batch is not done is not reset");
    // Batch 3 is done: pool 0 is reset and begun again, and only that pool.
    r.complete(g, 3);
    r.spine.open_cmd(g).unwrap();
    assert_eq!(r.log.count("reset 0:0"), 1);
    assert_eq!(r.log.count("reset 0:1") + r.log.count("reset 0:2"), 0);
    let calls = r.log.calls();
    let reset = calls.iter().position(|c| c == "reset 0:0").unwrap();
    assert_eq!(calls[reset + 1], "begin 0:0", "the reset is followed by the begin of the new frame's first batch");
    assert_eq!(r.spine.frames_begun.load(Ordering::Relaxed), 4);
}

/// A long run with no flip does not grow one pool without end: after `FRAME_BATCH_CAP` batches the queue takes the next pool, counted apart.
#[test]
fn frame_cap_moves_on_to_the_next_pool_without_a_flip() {
    let r = Rig::new();
    let g = r.gfx();
    for _ in 0..FRAME_BATCH_CAP {
        r.batch(g);
    }
    assert_eq!(r.log.count("begin 0:0"), FRAME_BATCH_CAP as usize);
    assert_eq!(r.spine.frames_capped.load(Ordering::Relaxed), 0);
    r.batch(g);
    assert_eq!(r.log.count("begin 0:1"), 1, "the batch after the cap begins in the next pool");
    assert_eq!(r.spine.frames_capped.load(Ordering::Relaxed), 1);
    assert_eq!(r.spine.frames_begun.load(Ordering::Relaxed), 2);
    assert_eq!(r.log.count("reset 0:1"), 0, "a pool never begun needs no reset");
}

/// A batch's command buffer is ended when the batch closes, before the next batch of its pool begins and before it is submitted (a pool holds
/// many batches, and another queue's reader can submit this queue's closed batches meanwhile).
#[test]
fn frame_command_buffers_are_ended_at_close_not_at_submit() {
    let r = Rig::new();
    let g = r.gfx();
    r.batch(g);
    r.batch(g);
    let calls = r.log.calls();
    assert_eq!(calls, vec!["begin 0:0", "end 0 1", "begin 0:0", "end 0 2"], "{calls:?}");
    assert_eq!(r.log.count("submit 0 [1,2]"), 0, "nothing is submitted yet");
    r.spine.flush(g).unwrap();
    assert_eq!(r.log.position("submit 0 [1,2]"), Some(4), "both batches go in one submit, after both ends");
}

/// An end that fails stops the session by name, as a failed submit does, and the closing call does not hide it.
#[test]
fn frame_a_failed_end_is_a_stop_by_name() {
    let r = Rig::new();
    let g = r.gfx();
    r.spine.open_cmd(g).unwrap();
    r.log.fail_end.store(true, Ordering::SeqCst);
    r.spine.release(g, vec![Effect::Label { addr: 0x4_0000_1000, value: 1, wide: false }]).unwrap();
    assert_eq!(r.spine.fatal(), Some(name::STOP_SUBMIT_FAILED));
    assert_eq!(r.spine.flush(g), Err(Stop(name::STOP_SUBMIT_FAILED)));
    assert!(r.log.calls().iter().all(|c| !c.starts_with("submit")), "{:?}", r.log.calls());
}

/// The blocked time is booked to the queue the oldest held batch waits on: here the gfx batch of the oldest frame waits for compute batch 1,
/// which the device has not finished; once it has, the wait is behind the queue's own GPU work.
#[test]
fn frame_ring_full_time_is_booked_to_the_queue_the_oldest_held_batch_waits_on() {
    let r = Rig::new();
    let g = r.gfx();
    let c = r.cs(CS);
    r.batch(c);
    r.spine.flush(c).unwrap();
    // Gfx batch 1 waits for compute batch 1 on the device; gfx batches 2 and 3 do not.
    r.spine.gpu_wait(g, c, 1).unwrap();
    assert_eq!(r.batch(g), 1);
    r.spine.at_flip(g).unwrap();
    assert_eq!(r.batch(g), 2);
    r.spine.at_flip(g).unwrap();
    assert_eq!(r.batch(g), 3);
    r.spine.at_flip(g).unwrap();
    // The fourth frame waits for gfx batch 1, held by the compute queue: the time goes to (gfx waits, compute holds).
    assert_eq!(r.spine.open_cmd(g), Err(Stop(name::RING_FULL_TIMEOUT)));
    assert!(r.spine.ring_full_ns_on(g, c) >= 50_000_000, "{}", r.spine.ring_full_ns_on(g, c));
    assert_eq!(r.spine.ring_full_ns_on(g, g), 0, "nothing is booked to the queue's own work while another queue holds it");
    let held_by_c = r.spine.ring_full_ns_on(g, c);
    // The compute batch is done: gfx batch 1 now waits for nothing but the device's own run of the gfx queue.
    r.complete(c, 1);
    assert_eq!(r.spine.open_cmd(g), Err(Stop(name::RING_FULL_TIMEOUT)));
    assert!(r.spine.ring_full_ns_on(g, g) >= 50_000_000, "{}", r.spine.ring_full_ns_on(g, g));
    assert_eq!(r.spine.ring_full_ns_on(g, c), held_by_c, "no further time is booked to the compute queue");
    let row = r.spine.ring_full_row();
    assert!(row.contains(" ring_full_q0_on_q1_ms="), "{row}");
    assert!(row.contains(" ring_full_q0_on_q0_ms="), "{row}");
    assert!(row.contains(" frames_begun=4 frames_capped=0"), "{row}");
}

/// A queue that never waits for a pool books nothing, and its row says only the frame counts (must change nothing).
#[test]
fn frame_no_ring_full_time_when_a_pool_is_free() {
    let r = Rig::new();
    let g = r.gfx();
    for _ in 0..RING {
        r.batch(g);
        r.spine.at_flip(g).unwrap();
    }
    for waiter in 0..MAX_QUEUES {
        for on in 0..MAX_QUEUES {
            assert_eq!(r.spine.ring_full_ns_on(waiter, on), 0);
        }
    }
    assert_eq!(r.spine.ring_full_row(), format!(" frames_begun={RING} frames_capped=0"));
}

/// The queue that holds a batch: the one it waits on that is furthest behind, the lowest slot on a tie, its own queue when none is behind.
#[test]
fn frame_blocker_slot_is_the_queue_furthest_behind_else_the_own_queue() {
    let mut done = [0u64; MAX_QUEUES];
    let mut waits = [0u64; MAX_QUEUES];
    assert_eq!(blocker_slot(0, &waits, &done), 0, "waits on nothing: its own queue");
    waits[2] = 5;
    waits[3] = 9;
    done[2] = 1;
    done[3] = 5;
    // Gaps 4 (queue 2) and 4 (queue 3): the lowest slot wins the tie.
    assert_eq!(blocker_slot(0, &waits, &done), 2);
    done[3] = 4;
    assert_eq!(blocker_slot(0, &waits, &done), 3, "the larger gap wins");
    done[2] = 5;
    done[3] = 9;
    assert_eq!(blocker_slot(0, &waits, &done), 0, "every wait met: its own queue");
    waits[0] = 7;
    assert_eq!(blocker_slot(0, &waits, &done), 0, "a wait on the queue's own timeline is not another queue's hold");
}

/// The pool a new frame takes: never begun first, then the one whose newest batch is oldest, and none that the device has not finished (the
/// current pool is one of them once its frame is over).
#[test]
fn frame_free_pool_choice() {
    let mut q = Q::new();
    q.done = 5;
    assert_eq!(q.free_pool(), Some(0), "pools never begun first, the lowest");
    q.ring[0] = FramePool { used: true, held: false, last_value: 4, batches: 3, flip: 0 };
    assert_eq!(q.free_pool(), Some(1));
    q.ring[1] = FramePool { used: true, held: false, last_value: 2, batches: 3, flip: 1 };
    q.ring[2] = FramePool { used: true, held: false, last_value: 3, batches: 3, flip: 2 };
    assert_eq!(q.free_pool(), Some(1), "all begun: the oldest newest-batch");
    q.done = 1;
    assert_eq!(q.free_pool(), None, "none finished");
    assert_eq!(q.oldest_pool_value(), Some(2));
    q.done = 2;
    assert_eq!(q.free_pool(), Some(1));
    assert_eq!(q.oldest_pool_value(), Some(3));
    q.ring[1].held = true;
    assert_eq!(q.free_pool(), None, "the pool the open batch holds is not free");
    assert_eq!(q.oldest_pool_value(), Some(3), "nor is it waited for");
    // The current pool continues its frame while the flip count is its own and it is under the cap.
    q.cur = Some(2);
    assert_eq!(q.frame_pool(2), Some(2));
    assert_eq!(q.frame_pool(3), None, "a flip ends the frame");
    q.ring[2].batches = FRAME_BATCH_CAP;
    assert_eq!(q.frame_pool(2), None, "the cap ends the frame");
}
