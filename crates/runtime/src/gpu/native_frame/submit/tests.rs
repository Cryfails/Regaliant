//! Tests of lane S: no device, no game. A fake backend whose timelines the test moves by hand, a sparse guest memory,
//! hand-built PM4 streams for the reader path.

use super::rows::{self, Gauges, QStats, QueueSnapshot, lat_bucket};
use super::waits::{self, Facts};
use super::*;
use crate::gpu::GFX;
use crate::gpu::native_frame::effects::{FlipInfo, LabelBook, SparseHost};
use crate::gpu::native_frame::reader::{CommandCtx, CommandHook, Reader};
use crate::hle::libs::agc_cmd::{DS_MAGIC, op, pop};
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::JoinHandle;

const BASE: u64 = 0x4_0000_0000;
const A: u64 = BASE + 0x1000;
const B: u64 = BASE + 0x2000;
const X: u64 = BASE + 0x3000;
const Y: u64 = BASE + 0x4000;
const CS0: u32 = 0x50;

// ---------------------------------------------------------------------------------------------
// The fake device
// ---------------------------------------------------------------------------------------------

struct ValueGate {
    paused: Sender<()>,
    resume: Receiver<()>,
}

#[derive(Default)]
struct Fake {
    vals: [AtomicU64; MAX_QUEUES],
    top: [AtomicU64; MAX_QUEUES],
    submits: Mutex<Vec<(usize, Vec<u64>)>>,
    wait_items: Mutex<Vec<(usize, u64, WaitValues)>>,
    barriers: Mutex<Vec<CmdId>>,
    resets: Mutex<Vec<(usize, usize)>>,
    next_cmd: AtomicU64,
    lost: AtomicBool,
    fail_submit: AtomicBool,
    script: Mutex<VecDeque<u64>>,
    value_gate: Mutex<Option<ValueGate>>,
}

impl Fake {
    fn new() -> Arc<Fake> {
        Arc::new(Fake::default())
    }

    fn complete(&self, slot: usize, v: u64) {
        self.vals[slot].fetch_max(v, Ordering::SeqCst);
    }

    /// Every submitted batch completes.
    fn complete_all(&self) {
        for s in 0..MAX_QUEUES {
            self.vals[s].fetch_max(self.top[s].load(Ordering::SeqCst), Ordering::SeqCst);
        }
    }

    fn submitted(&self) -> Vec<(usize, Vec<u64>)> {
        self.submits.lock().clone()
    }
}

impl Backend for Fake {
    fn reset_pool(&self, slot: usize, pool: usize) -> Result<(), BackendError> {
        self.resets.lock().push((slot, pool));
        Ok(())
    }

    fn begin_cmd(&self, _slot: usize, _pool: usize) -> Result<CmdId, BackendError> {
        Ok(self.next_cmd.fetch_add(1, Ordering::SeqCst) + 100)
    }

    fn wait_barrier(&self, cmd: CmdId) {
        self.barriers.lock().push(cmd);
    }

    fn submit(&self, slot: usize, items: &[SubmitItem]) -> Result<(), BackendError> {
        if self.fail_submit.load(Ordering::SeqCst) {
            return Err(BackendError::Failed("vkQueueSubmit2"));
        }
        self.submits.lock().push((slot, items.iter().map(|i| i.value).collect()));
        for i in items {
            for (w, &v) in i.waits.iter().enumerate() {
                assert!(self.top[w].load(Ordering::SeqCst) >= v, "slot {slot} submitted before its writer {w}:{v}");
            }
            if i.waits != [0; MAX_QUEUES] {
                self.wait_items.lock().push((slot, i.value, i.waits));
            }
            self.top[slot].fetch_max(i.value, Ordering::SeqCst);
        }
        Ok(())
    }

    fn value(&self, slot: usize) -> Result<u64, BackendError> {
        if self.lost.load(Ordering::SeqCst) {
            return Err(BackendError::DeviceLost);
        }
        if let Some(v) = self.script.lock().pop_front() {
            return Ok(v);
        }
        let gate = self.value_gate.lock().take();
        if let Some(gate) = gate {
            gate.paused.send(()).unwrap();
            gate.resume.recv_timeout(Duration::from_secs(5)).expect("the test did not release completion");
        }
        Ok(self.vals[slot].load(Ordering::SeqCst))
    }

    fn wait_any(&self, _targets: &[(usize, u64)], _timeout: Duration) -> Result<(), BackendError> {
        std::thread::sleep(Duration::from_millis(1));
        Ok(())
    }
}

fn quick() -> Cfg {
    Cfg {
        gpu_stall: Duration::from_millis(60),
        never: Duration::from_millis(150),
        report: Duration::from_millis(90),
        ring_full: Duration::from_millis(60),
        progress_stall: Duration::from_millis(50),
        scan: Duration::from_millis(1),
    }
}

struct Rig {
    fake: Arc<Fake>,
    host: Arc<SparseHost>,
    spine: Arc<Spine>,
}

impl Rig {
    fn new() -> Rig {
        Self::with_cfg(quick())
    }

    fn with_cfg(cfg: Cfg) -> Rig {
        let fake = Fake::new();
        let host = Arc::new(SparseHost::new());
        let spine = Spine::new(fake.clone(), host.clone(), cfg);
        Rig { fake, host, spine }
    }

    fn gfx(&self) -> usize {
        self.spine.attach(GFX, "gfx").unwrap()
    }

    fn cs(&self, id: u32) -> usize {
        self.spine.attach(id, &format!("acb{id:#x}")).unwrap()
    }

    fn stats(&self, slot: usize) -> QStats {
        self.spine.q(slot).stats
    }

    /// One completion pass with the fake's timelines as they are.
    fn step(&self) {
        self.spine.step(Instant::now());
    }

    fn finish_all(&self) {
        self.fake.complete_all();
        self.step();
    }
}

struct Pump {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Pump {
    /// A thread that completes every submitted batch and runs the completion pass, as the device and the completion thread would.
    fn start(rig: &Rig) -> Pump {
        let stop = Arc::new(AtomicBool::new(false));
        let (fake, spine, s) = (rig.fake.clone(), rig.spine.clone(), stop.clone());
        let handle = std::thread::spawn(move || {
            while !s.load(Ordering::SeqCst) {
                fake.complete_all();
                spine.step(Instant::now());
                std::thread::sleep(Duration::from_micros(200));
            }
        });
        Pump { stop, handle: Some(handle) }
    }
}

impl Drop for Pump {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn label(addr: u64, value: u64) -> Effect {
    Effect::Label { addr, value, wide: false }
}

fn eq_req(addr: u64, value: u32) -> WaitReq {
    WaitReq { addr, wide: false, func: 3, mask: 0xFFFF_FFFF, reference: value as u64 }
}

// ---------------------------------------------------------------------------------------------
// Labels and completion
// ---------------------------------------------------------------------------------------------

#[test]
fn submit_label_is_written_only_after_the_queue_timeline_passes() {
    let r = Rig::new();
    let g = r.gfx();
    let v = r.spine.release(g, vec![label(A, 7), Effect::Eop { ctx: 3 }]).unwrap();
    assert_eq!(v, 1);
    // Closed, not submitted: the game submission is still being read.
    assert!(r.fake.submitted().is_empty());
    r.spine.end_submission(g, 1, true).unwrap();
    assert_eq!(r.fake.submitted(), vec![(0, vec![1])]);
    r.step();
    assert_eq!(r.host.get(A as u64), 0, "the timeline has not passed the batch");
    assert_eq!(r.host.eops.load(Ordering::Relaxed), 0);
    assert_eq!(r.spine.complete_through(g), Ok(0));
    r.fake.complete(0, 1);
    r.step();
    assert_eq!(r.host.get(A), 7);
    assert_eq!(r.host.eops.load(Ordering::Relaxed), 1);
    assert_eq!(r.host.last_eop_ctx.load(Ordering::Relaxed), 3);
    let s = r.stats(g);
    assert_eq!((s.label_writes, s.eop, s.label_before_complete, s.batches, s.empty_batches, s.vk_submits), (1, 1, 0, 1, 1, 1));
    assert_eq!(r.spine.complete_through(g), Ok(1));
}

#[test]
fn submit_timestamp_is_written_at_completion() {
    let r = Rig::new();
    let g = r.gfx();
    r.spine.release(g, vec![Effect::Stamp { addr: A }]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    assert_eq!(r.host.rd64(A), 0);
    r.finish_all();
    assert_ne!(r.host.rd64(A), 0);
    assert_eq!(r.stats(g).timestamps, 1);
}

#[test]
fn submit_wide_label_writes_both_halves() {
    let r = Rig::new();
    let g = r.gfx();
    r.spine.release(g, vec![Effect::Label { addr: A, value: 0x1122_3344_5566_7788, wide: true }]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    r.finish_all();
    assert_eq!(r.host.rd64(A), 0x1122_3344_5566_7788);
}

#[test]
fn submit_label_before_complete_counts_a_write_ahead_of_the_counter() {
    let r = Rig::new();
    let g = r.gfx();
    r.spine.release(g, vec![label(A, 1), Effect::Eop { ctx: 1 }]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    // The pass sees value 5, the re-read at the write sees 0: the write is ahead of the counter.
    r.fake.script.lock().extend([5, 0]);
    r.step();
    assert_eq!(r.stats(g).label_before_complete, 2, "the label and the interrupt are both end-of-pipe writes");
}

#[test]
fn submit_effects_run_in_batch_order_and_in_program_order_within_a_batch() {
    let r = Rig::new();
    let g = r.gfx();
    r.spine.release(g, vec![label(A, 1)]).unwrap();
    r.spine.release(g, vec![label(A, 2)]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    assert_eq!(r.fake.submitted(), vec![(0, vec![1, 2])], "both closed batches go in one call, in value order");
    r.fake.complete(0, 1);
    r.step();
    assert_eq!(r.host.get(A), 1);
    r.fake.complete(0, 2);
    r.step();
    assert_eq!(r.host.get(A), 2);
    assert_eq!(r.stats(g).label_value_backstep, 0);
}

#[test]
fn submit_label_value_backstep_is_counted() {
    let r = Rig::new();
    let g = r.gfx();
    r.spine.release(g, vec![label(A, 5)]).unwrap();
    r.spine.release(g, vec![label(A, 3)]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    r.finish_all();
    assert_eq!(r.stats(g).label_value_backstep, 1);
}

// ---------------------------------------------------------------------------------------------
// WRITE_DATA ordering
// ---------------------------------------------------------------------------------------------

#[test]
fn submit_write_data_is_written_at_once_with_nothing_pending() {
    let r = Rig::new();
    let g = r.gfx();
    r.spine.write_words(g, vec![(B, 9)], Some((B, 9, false))).unwrap();
    assert_eq!(r.host.get(B), 9);
    let s = r.stats(g);
    assert_eq!((s.data_at_once, s.data_deferred, s.label_writes), (1, 0, 1));
}

#[test]
fn submit_write_data_waits_behind_a_pending_effect_and_runs_after_it() {
    let r = Rig::new();
    let g = r.gfx();
    r.spine.release(g, vec![label(A, 1)]).unwrap();
    r.spine.write_words(g, vec![(B, 2)], None).unwrap();
    assert_eq!(r.host.get(B), 0, "an earlier effect is pending");
    r.spine.end_submission(g, 1, true).unwrap();
    // The words joined the newest batch's list: no extra batch.
    assert_eq!(r.fake.submitted(), vec![(0, vec![1])]);
    assert_eq!(r.stats(g).data_deferred, 1);
    r.finish_all();
    assert_eq!((r.host.get(A), r.host.get(B)), (1, 2));
}

#[test]
fn submit_write_data_after_gpu_work_joins_the_open_batch() {
    let r = Rig::new();
    let g = r.gfx();
    r.spine.release(g, vec![label(A, 1)]).unwrap();
    // GPU work is recorded since the last batch: the words follow it in the open batch's list.
    r.spine.open_cmd(g).unwrap();
    r.spine.write_words(g, vec![(B, 2)], None).unwrap();
    assert_eq!(r.stats(g).data_deferred, 1);
    r.spine.flush(g).unwrap();
    assert_eq!(r.fake.submitted(), vec![(0, vec![1, 2])]);
    r.fake.complete(0, 1);
    r.step();
    assert_eq!((r.host.get(A), r.host.get(B)), (1, 0), "batch 1 passed; the words wait for batch 2, with the commands");
    r.finish_all();
    assert_eq!(r.host.get(B), 2);
}

/// A host that keeps the order of its writes and interrupts.
struct LogHost {
    inner: SparseHost,
    log: Mutex<Vec<String>>,
    resume_on_pause: Mutex<Option<Sender<()>>>,
}

impl crate::gpu::native_frame::Host for LogHost {
    fn valid(&self, a: u64, l: u64) -> bool {
        self.inner.valid(a, l)
    }
    fn mapped(&self, a: u64, l: u64) -> bool {
        self.inner.mapped(a, l)
    }
    fn rd32(&self, a: u64) -> u32 {
        self.inner.rd32(a)
    }
    fn rd64(&self, a: u64) -> u64 {
        self.inner.rd64(a)
    }
    fn wr32(&self, a: u64, v: u32) {
        self.log.lock().push(format!("w{a:x}={v}"));
        self.inner.wr32(a, v)
    }
    fn wr64(&self, a: u64, v: u64) {
        self.log.lock().push(format!("w{a:x}={v}"));
        self.inner.wr64(a, v)
    }
    fn copy(&self, d: u64, s: u64, b: u64) {
        self.inner.copy(d, s, b)
    }
    fn clock(&self) -> u64 {
        self.inner.clock()
    }
    fn shutting_down(&self) -> bool {
        false
    }
    fn eop(&self, c: u32) {
        self.log.lock().push(format!("eop{c}"));
        self.inner.eop(c)
    }
    fn flip(&self, h: i32, i: i32, a: i64) -> Result<FlipInfo, i32> {
        self.inner.flip(h, i, a)
    }
    fn display_busy(&self, h: i32, i: i32) -> bool {
        self.inner.display_busy(h, i)
    }
    fn note_flip(&self) -> u64 {
        self.inner.note_flip()
    }
    fn pause(&self, s: u32) {
        if let Some(resume) = self.resume_on_pause.lock().take() {
            resume.send(()).unwrap();
        }
        self.inner.pause(s)
    }
    fn wait_budget(&self) -> Duration {
        self.inner.wait_budget()
    }
}

#[test]
fn submit_end_of_pipe_writes_the_label_then_interrupts_then_later_words() {
    let fake = Fake::new();
    let host = Arc::new(LogHost { inner: SparseHost::new(), log: Mutex::new(Vec::new()), resume_on_pause: Mutex::new(None) });
    let spine = Spine::new(fake.clone(), host.clone(), quick());
    let g = spine.attach(GFX, "gfx").unwrap();
    spine.release(g, vec![label(A, 1), Effect::Eop { ctx: 4 }]).unwrap();
    spine.write_words(g, vec![(B, 2)], None).unwrap();
    spine.release(g, vec![label(A, 3)]).unwrap();
    spine.end_submission(g, 1, true).unwrap();
    fake.complete_all();
    spine.step(Instant::now());
    let log = host.log.lock().clone();
    assert_eq!(log, vec![format!("w{A:x}=1"), "eop4".to_string(), format!("w{B:x}=2"), format!("w{A:x}=3")]);
}

// ---------------------------------------------------------------------------------------------
// complete_through
// ---------------------------------------------------------------------------------------------

#[test]
fn submit_complete_through_is_per_queue_and_monotonic() {
    let r = Rig::new();
    let g = r.gfx();
    let c = r.cs(CS0);
    // Graphics: submission 1 holds a label, submission 2 holds nothing.
    r.spine.release(g, vec![label(A, 1)]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    r.spine.end_submission(g, 2, true).unwrap();
    // Compute: a submission with no batch of its own takes the newest submitted value, 0: complete at once.
    r.spine.end_submission(c, 1, true).unwrap();
    assert_eq!(r.spine.complete_through(c), Ok(1));
    assert_eq!(r.spine.complete_through(g), Ok(0));
    r.step();
    assert_eq!(r.spine.complete_through(g), Ok(0), "nothing passed yet");
    r.finish_all();
    assert_eq!(r.spine.complete_through(g), Ok(2), "submission 2 follows submission 1's value");
    assert_eq!(r.spine.complete_through(c), Ok(1));
    r.finish_all();
    assert_eq!(r.spine.complete_through(g), Ok(2));
    let snap = r.spine.snapshot();
    assert_eq!(snap.len(), 2);
    assert_eq!(snap[0].queue, "gfx");
    assert_eq!(snap[0].gauges.complete_through, 2);
}

#[test]
fn submit_complete_writes_stops_before_the_first_unrun_writer() {
    let r = Rig::new();
    let g = r.gfx();
    for i in 1..=3 {
        r.spine.end_submission(g, i, true).unwrap();
    }
    assert_eq!(r.spine.complete_through(g), Ok(3));
    assert_eq!(r.spine.complete_writes(g), 3);
    r.spine.note_unrun_writer(g, 2);
    r.spine.note_unrun_writer(g, 3);
    assert_eq!(r.spine.complete_writes(g), 1, "a decoded writer native did not run is never complete");
    assert_eq!(r.spine.complete_through(g), Ok(3));
}

#[test]
fn submit_complete_through_is_refused_after_the_reader_stopped() {
    let r = Rig::new();
    let g = r.gfx();
    r.spine.end_submission(g, 1, true).unwrap();
    r.spine.end_submission(g, 2, false).unwrap();
    r.spine.end_submission(g, 3, true).unwrap();
    assert_eq!(r.spine.complete_through(g), Err(name::REFUSED_READER_STOPPED));
    assert_eq!(r.spine.complete_writes(g), 0);
    assert_eq!(r.spine.snapshot()[0].gauges.refused, name::REFUSED_READER_STOPPED);
    assert_eq!(r.spine.ct[g].load(Ordering::SeqCst), 1, "the stopped submission and everything after it never count");
}

#[test]
fn submit_write_facts_adapter_answers_complete_writes_by_game_queue_id() {
    use crate::gpu::native_pass::clip::stamp::reach::WriteFacts;
    let r = Rig::new();
    let g = r.gfx();
    r.cs(CS0);
    r.spine.end_submission(g, 1, true).unwrap();
    r.spine.end_submission(g, 2, true).unwrap();
    r.spine.note_unrun_writer(g, 2);
    let facts = NativeFacts(r.spine.clone());
    assert_eq!(facts.complete_through(GFX), 1);
    assert_eq!(facts.complete_through(CS0), 0);
    assert_eq!(facts.complete_through(0x99), 0, "an unknown queue proves nothing");
    assert_eq!(facts.epoch(), 0);
}

// ---------------------------------------------------------------------------------------------
// Queues, pools, failures
// ---------------------------------------------------------------------------------------------

#[test]
fn submit_graphics_is_slot_zero_and_the_table_holds_eight() {
    let r = Rig::new();
    assert_eq!(r.cs(CS0), 1, "a compute queue seen first still leaves slot 0 for graphics");
    assert_eq!(r.gfx(), 0);
    assert_eq!(r.cs(CS0), 1, "the same queue gives the same slot");
    for i in 1..7 {
        assert_eq!(r.cs(CS0 + i), 1 + i as usize);
    }
    assert_eq!(r.spine.attach(CS0 + 99, "x"), Err(Stop(name::STOP_QUEUE_TABLE_FULL)));
}

#[test]
fn submit_ring_of_three_pools_then_ring_full_then_reuse_after_the_timeline_passes() {
    let r = Rig::new();
    let g = r.gfx();
    for i in 0..RING {
        let c = r.spine.open_cmd(g).unwrap();
        assert_eq!(r.spine.open_cmd(g), Ok(c), "one command buffer per batch");
        r.spine.release(g, vec![label(A + 4 * i as u64, 1)]).unwrap();
    }
    // The fourth batch has no pool: what is closed is submitted, then it waits and refuses by name.
    let t = Instant::now();
    assert_eq!(r.spine.open_cmd(g), Err(Stop(name::RING_FULL_TIMEOUT)));
    assert!(t.elapsed() >= Duration::from_millis(55));
    assert_eq!(r.fake.submitted(), vec![(0, vec![1, 2, 3])]);
    assert_eq!(r.stats(g).t_ring_full, 1);
    assert!(r.fake.resets.lock().is_empty());
    // The timeline passes batch 1 only: its pool is reset and reused, the other two are not.
    r.fake.complete(0, 1);
    r.step();
    r.spine.open_cmd(g).unwrap();
    assert_eq!(*r.fake.resets.lock(), vec![(0, 0)]);
}

#[test]
fn submit_device_lost_stops_every_call_by_name() {
    let r = Rig::new();
    let g = r.gfx();
    r.spine.release(g, vec![label(A, 1)]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    r.fake.lost.store(true, Ordering::SeqCst);
    r.step();
    assert_eq!(r.spine.fatal(), Some(name::STOP_DEVICE_LOST));
    assert_eq!(r.spine.write_words(g, vec![(A, 1)], None), Err(Stop(name::STOP_DEVICE_LOST)));
    assert_eq!(r.spine.poll_request(g), Err(Stop(name::STOP_DEVICE_LOST)));
    assert_eq!(r.spine.complete_through(g), Err(name::STOP_DEVICE_LOST));
    assert_eq!(r.host.get(A), 0, "no label is written for a lost device");
}

#[test]
fn submit_a_failed_device_submit_is_a_stop_by_name() {
    let r = Rig::new();
    let g = r.gfx();
    r.spine.release(g, vec![label(A, 1)]).unwrap();
    r.fake.fail_submit.store(true, Ordering::SeqCst);
    assert_eq!(r.spine.end_submission(g, 1, true), Err(Stop(name::STOP_SUBMIT_FAILED)));
    assert_eq!(r.spine.flush(g), Err(Stop(name::STOP_SUBMIT_FAILED)));
    assert_eq!(r.host.get(A), 0);
}

#[test]
fn submit_work_in_flight_without_progress_counts_one_gpu_stall() {
    let r = Rig::new();
    let g = r.gfx();
    r.spine.release(g, vec![label(A, 1)]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    let t = Instant::now();
    r.spine.step(t);
    assert_eq!(r.stats(g).gpu_stall, 0);
    r.spine.step(t + Duration::from_millis(200));
    r.spine.step(t + Duration::from_millis(300));
    assert_eq!(r.stats(g).gpu_stall, 1, "one stall episode is one count");
    r.fake.complete(0, 1);
    r.spine.step(t + Duration::from_millis(400));
    assert_eq!(r.host.get(A), 1);
}

// ---------------------------------------------------------------------------------------------
// Waits
// ---------------------------------------------------------------------------------------------

#[test]
fn submit_wait_met_now_does_not_submit_anything() {
    let r = Rig::new();
    let g = r.gfx();
    r.host.put(A, &[5]);
    assert_eq!(r.spine.wait_mem(g, eq_req(A, 5), None), WaitEnd::Met { polled: false });
    r.spine.flush(g).unwrap();
    assert!(r.fake.submitted().is_empty());
    assert!(r.fake.wait_items.lock().is_empty());
    assert!(r.fake.barriers.lock().is_empty());
    assert_eq!(r.stats(g).met_now, 1);
}

#[test]
fn submit_wait_on_same_queue_records_one_barrier_without_a_split() {
    let r = Rig::new();
    let g = r.gfx();
    let cs = r.cs(CS0);
    r.spine.release(g, vec![label(X, 1)]).unwrap();
    let cmd = r.spine.open_cmd(g).unwrap();
    r.spine.write_words(g, vec![(A, 1)], None).unwrap();
    assert_eq!(r.spine.wait_mem(g, eq_req(A, 1), None), WaitEnd::Ordered);
    assert_eq!(r.spine.wait_mem(g, eq_req(A, 1), None), WaitEnd::Ordered);
    assert_eq!(r.spine.open_cmd(g), Ok(cmd));
    assert_eq!(r.fake.barriers.lock().as_slice(), &[cmd]);
    r.spine.write_words(g, vec![(B, 2)], None).unwrap();
    assert_eq!(r.spine.wait_mem(g, eq_req(B, 2), None), WaitEnd::Ordered);
    assert_eq!(r.fake.barriers.lock().as_slice(), &[cmd, cmd], "a later write within the same batch needs its own barrier");
    assert!(r.fake.submitted().is_empty());
    r.spine.flush(g).unwrap();
    assert_eq!(r.fake.submitted(), vec![(0, vec![1, 2])]);
    assert!(r.fake.wait_items.lock().is_empty());
    assert_eq!(r.stats(g).met_poll, 0);

    r.finish_all();
    assert_eq!(r.spine.wait_mem(cs, eq_req(A, 1), None), WaitEnd::Ordered, "the last native writer survives completion");
    r.spine.flush(cs).unwrap();
    assert_eq!(r.fake.wait_items.lock()[0].2[g], 2);
}

#[test]
fn submit_wait_on_a_label_being_published_orders_gpu_and_holds_cpu_reads() {
    let fake = Fake::new();
    let (paused, publishing) = mpsc::channel();
    let (resume, release) = mpsc::channel();
    let host = Arc::new(LogHost {
        inner: SparseHost::new(),
        log: Mutex::new(Vec::new()),
        resume_on_pause: Mutex::new(Some(resume.clone())),
    });
    let spine = Spine::new(fake.clone(), host, Cfg { never: Duration::ZERO, gpu_stall: Duration::from_secs(5), ..quick() });
    let g = spine.attach(GFX, "gfx").unwrap();
    let c = spine.attach(CS0, "acb0x50").unwrap();
    spine.release(g, vec![label(A, 1)]).unwrap();
    spine.end_submission(g, 1, true).unwrap();
    fake.complete_all();
    // The scripted read lets completion take the batch. Its second read parks before the label write.
    fake.script.lock().push_back(1);
    *fake.value_gate.lock() = Some(ValueGate { paused, resume: release });
    let completion = {
        let spine = spine.clone();
        std::thread::spawn(move || spine.step(Instant::now()))
    };
    publishing.recv_timeout(Duration::from_secs(5)).expect("completion did not reach the label");

    // The first scan runs with the timeout already due and completion still paused.
    assert_eq!(spine.wait_mem(c, eq_req(A, 1), None), WaitEnd::Ordered);
    assert_eq!(spine.host.rd32(A), 0);
    assert_eq!(spine.before_cpu_read(c, B, 4), Ok(()));
    let read = {
        let spine = spine.clone();
        std::thread::spawn(move || spine.before_cpu_read(c, A, 4))
    };
    let start = Instant::now();
    while spine.q(c).stats.cpu_read_waits == 0 {
        assert!(start.elapsed() < Duration::from_secs(5), "the overlapping read did not wait");
        std::thread::yield_now();
    }
    assert!(!read.is_finished());
    resume.send(()).unwrap();
    completion.join().unwrap();
    assert_eq!(read.join().unwrap(), Ok(()));
    assert_eq!(spine.host.rd32(A), 1);
    assert_eq!(spine.q(c).stats.cpu_read_waits, 1);
    assert_eq!(spine.q(c).stats.t_unknown_writer, 0);
}

#[test]
fn submit_a_cross_queue_wait_carries_the_writer_value_and_never_polls() {
    let r = Rig::new();
    let g = r.gfx();
    let c = r.cs(CS0);
    let v = r.spine.release(g, vec![label(A, 1)]).unwrap();
    assert_eq!(r.spine.wait_mem(c, eq_req(A, 1), None), WaitEnd::Ordered);
    assert_eq!(r.spine.wait_mem(c, eq_req(A, 1), None), WaitEnd::Ordered);
    r.spine.end_submission(c, 1, true).unwrap();
    assert!(r.fake.submitted().is_empty(), "the reader can finish before its submit is ready");
    r.spine.poll_request(g).unwrap();
    assert_eq!(r.fake.submitted(), vec![(g, vec![v]), (c, vec![1])]);
    let mut waits = [0; MAX_QUEUES];
    waits[g] = v;
    assert_eq!(r.fake.wait_items.lock().as_slice(), &[(c, 1, waits)]);
    assert_eq!(r.host.get(A), 0, "no GPU completion was needed to reach the submit");
    assert_eq!(r.stats(g).request_flushes, 1);
    assert_eq!(r.stats(c).met_poll, 0);
}

#[test]
fn submit_shared_queue_signals_precede_waits_in_every_flush_order() {
    for order in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
        let r = Rig::new();
        let [a, b, c] = [r.cs(CS0), r.cs(CS0 + 1), r.cs(CS0 + 2)];

        // A's first signal is still in an open batch. B waits on that batch, C waits on B, and
        // A waits on C. A's wait must split off A's earlier signal to keep this a batch DAG.
        r.spine.release(a, vec![label(X, 1)]).unwrap();
        r.spine.open_cmd(a).unwrap();
        r.spine.write_words(a, vec![(A, 1)], None).unwrap();
        assert_eq!(r.spine.wait_mem(b, eq_req(A, 1), None), WaitEnd::Ordered);
        r.spine.release(b, vec![label(B, 1)]).unwrap();
        assert_eq!(r.spine.wait_mem(c, eq_req(B, 1), None), WaitEnd::Ordered);
        r.spine.release(c, vec![label(Y, 1)]).unwrap();
        assert_eq!(r.spine.wait_mem(a, eq_req(Y, 1), None), WaitEnd::Ordered);
        for i in order {
            r.spine.end_submission([a, b, c][i], 1, true).unwrap();
        }
        let submits = r.fake.submitted();
        assert_eq!(submits, vec![(a, vec![1, 2]), (b, vec![1]), (c, vec![1]), (a, vec![3])], "{order:?}");
        assert_eq!(r.stats(a).subs_submitted, 1);
        assert_eq!(r.stats(b).subs_submitted, 1);
        assert_eq!(r.stats(c).subs_submitted, 1);
    }
}

#[test]
fn submit_wait_with_no_native_writer_times_out_as_unknown_writer() {
    let r = Rig::new();
    let g = r.gfx();
    let t = Instant::now();
    assert_eq!(r.spine.wait_mem(g, eq_req(A, 1), None), WaitEnd::Timeout(name::WAIT_UNKNOWN_WRITER));
    assert!(t.elapsed() >= Duration::from_millis(145));
    assert_eq!(r.stats(g).t_unknown_writer, 1);
}

#[test]
fn submit_wait_on_a_word_a_recorded_shader_writes_has_a_known_writer() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs(CS0));
    // The compute queue has recorded a dispatch that writes A: an open batch (value 1) nobody has submitted.
    r.spine.open_cmd(c).unwrap();
    r.spine.set_shader_writes(Box::new(move |addr, len| if addr <= A && A < addr + len { vec![(c, 1)] } else { vec![] }));
    let t = Instant::now();
    assert_eq!(r.spine.wait_mem(g, eq_req(A, 1), None), WaitEnd::Timeout(name::WAIT_NEVER_SIGNALLED), "not wait_unknown_writer: the writer is known");
    assert!(t.elapsed() >= Duration::from_millis(145));
    assert!(r.spine.request[c].load(Ordering::Acquire), "the writer's queue was asked to submit its open batch");
    assert_eq!(r.stats(g).t_never_signalled, 1);
    assert_eq!(r.stats(g).t_unknown_writer, 0);
    // A word the table does not cover is still an unknown writer (the table changes nothing else).
    assert_eq!(r.spine.wait_mem(g, eq_req(B, 1), None), WaitEnd::Timeout(name::WAIT_UNKNOWN_WRITER));
}

#[test]
fn submit_wait_on_a_shader_written_word_ends_when_the_batch_has_published_it() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs(CS0));
    r.spine.open_cmd(c).unwrap();
    r.spine.set_shader_writes(Box::new(move |addr, _| if addr == A { vec![(c, 1)] } else { vec![] }));
    let host = r.host.clone();
    let writer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        host.wr32(A, 1);
    });
    assert_eq!(r.spine.wait_mem(g, eq_req(A, 1), None), WaitEnd::Met { polled: true });
    writer.join().unwrap();
    assert_eq!(r.stats(g).met_poll, 1);
}

#[test]
fn submit_a_shader_write_whose_batch_completed_is_no_longer_pending() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs(CS0));
    r.spine.release(c, vec![label(X, 1)]).unwrap();
    r.spine.end_submission(c, 1, true).unwrap();
    r.finish_all();
    r.spine.set_shader_writes(Box::new(move |_, _| vec![(c, 1)]));
    assert_eq!(r.spine.wait_mem(g, eq_req(A, 1), None), WaitEnd::Timeout(name::WAIT_UNKNOWN_WRITER), "the batch is done: nothing is on its way");
}

#[test]
fn submit_two_readers_waiting_on_shader_written_words_are_not_a_cycle() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs(CS0));
    // Each queue wrote one word before (so the history names it) and has a shader write pending to the word the other waits on.
    r.spine.write_words(g, vec![(X, 1)], Some((X, 1, false))).unwrap();
    r.spine.write_words(c, vec![(Y, 1)], Some((Y, 1, false))).unwrap();
    r.spine.set_shader_writes(Box::new(move |addr, _| if addr == X || addr == Y { vec![(c, 9)] } else { vec![] }));
    let (s1, s2) = (r.spine.clone(), r.spine.clone());
    let t1 = std::thread::spawn(move || s1.wait_mem(g, eq_req(Y, 5), None));
    let t2 = std::thread::spawn(move || s2.wait_mem(c, eq_req(X, 5), None));
    let ends = [t1.join().unwrap(), t2.join().unwrap()];
    assert!(ends.iter().all(|e| *e == WaitEnd::Timeout(name::WAIT_NEVER_SIGNALLED)), "a word with a pending write is on its way: {ends:?}");
}

#[test]
fn submit_wait_on_a_word_natively_written_with_another_value_times_out_as_never_signalled() {
    let r = Rig::new();
    let g = r.gfx();
    r.spine.write_words(g, vec![(A, 1)], Some((A, 1, false))).unwrap();
    assert_eq!(r.spine.wait_mem(g, eq_req(A, 2), None), WaitEnd::Timeout(name::WAIT_NEVER_SIGNALLED));
    assert_eq!(r.stats(g).t_never_signalled, 1);
}

#[test]
fn submit_wait_names_a_matching_value_written_after_it_began_and_overwritten_as_value_passed() {
    // The writer goes when the wait has begun (its waiting flag), not after a fixed sleep, and the wait gets a full
    // second before it is named, so a late writer thread on a loaded machine cannot make it `wait_unknown_writer`.
    let r = Rig::with_cfg(Cfg { never: Duration::from_secs(1), ..quick() });
    let g = r.gfx();
    let spine = r.spine.clone();
    let host = r.host.clone();
    let began: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false)));
    let writer = std::thread::spawn(move || {
        let waited = Instant::now();
        while !began.load(Ordering::SeqCst) && waited.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        // The history says 2 was written natively; the word now holds 3.
        let mut acc = QStats::default();
        spine.hist_note_batch(1, 0, A, 2, false, &mut acc);
        host.wr32(A, 3);
    });
    assert_eq!(r.spine.wait_mem(g, eq_req(A, 2), Some(began)), WaitEnd::Timeout(name::WAIT_VALUE_PASSED));
    writer.join().unwrap();
    assert_eq!(r.stats(g).t_value_passed, 1);
}

#[test]
fn submit_cpu_read_on_a_pending_write_that_never_completes_times_out_as_native_label() {
    let r = Rig::with_cfg(Cfg { gpu_stall: Duration::ZERO, ..quick() });
    let g = r.gfx();
    let c = r.cs(CS0);
    r.spine.release(g, vec![label(A, 1)]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    // The write is submitted and would meet the compare, but the fake device never passes the batch.
    assert_eq!(r.spine.wait_mem(c, eq_req(A, 1), None), WaitEnd::Ordered);
    assert_eq!(r.spine.before_cpu_read(c, A, 4), Err(Stop(name::WAIT_NATIVE_LABEL)));
    assert_eq!(r.stats(c).cpu_read_waits, 1);
}

#[test]
fn submit_cpu_read_after_the_waiter_submits_still_waits_for_the_writer_effect() {
    let r = Rig::with_cfg(Cfg { gpu_stall: Duration::ZERO, ..quick() });
    let g = r.gfx();
    let c = r.cs(CS0);
    r.spine.release(g, vec![label(A, 1)]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    assert_eq!(r.spine.wait_mem(c, eq_req(A, 1), None), WaitEnd::Ordered);
    // The waiter submits its wait (a request flush or a ring submit); the writer's label is still unpublished.
    r.spine.flush(c).unwrap();
    assert_eq!(r.spine.before_cpu_read(c, A, 4), Err(Stop(name::WAIT_NATIVE_LABEL)));
    r.finish_all();
    assert_eq!(r.spine.before_cpu_read(c, A, 4), Ok(()));
    assert_eq!(r.host.rd32(A), 1);
}

#[test]
fn submit_two_readers_waiting_on_words_only_each_other_wrote_end_as_wait_cycle() {
    // A cycle is only looked for at a report tick (every 90 ms), and only before the wait is named at `never`. With the
    // default 150 ms there is one tick, so a second reader thread that starts 90 ms late on a loaded machine is never
    // seen waiting; a full second gives ten ticks.
    let r = Rig::with_cfg(Cfg { never: Duration::from_secs(1), ..quick() });
    let g = r.gfx();
    let c = r.cs(CS0);
    // Each queue wrote one word before; each now waits for the other's.
    r.spine.write_words(g, vec![(X, 1)], Some((X, 1, false))).unwrap();
    r.spine.write_words(c, vec![(Y, 1)], Some((Y, 1, false))).unwrap();
    let (s1, s2) = (r.spine.clone(), r.spine.clone());
    let t1 = std::thread::spawn(move || s1.wait_mem(g, eq_req(Y, 5), None));
    let t2 = std::thread::spawn(move || s2.wait_mem(c, eq_req(X, 5), None));
    let ends = [t1.join().unwrap(), t2.join().unwrap()];
    // The first to reach its report tick finds the cycle and ends its wait, which breaks the cycle: the other one may
    // already see a reader that is not waiting, and then ends by the history instead.
    let cycles = ends.iter().filter(|e| **e == WaitEnd::Timeout(name::WAIT_CYCLE)).count();
    assert!(cycles >= 1, "{ends:?}");
    assert!(ends.iter().all(|e| matches!(e, WaitEnd::Timeout(n) if *n == name::WAIT_CYCLE || *n == name::WAIT_NEVER_SIGNALLED)), "{ends:?}");
    assert_eq!(r.stats(g).t_cycle + r.stats(c).t_cycle, cycles as u64);
}

#[test]
fn submit_wait_sets_and_clears_the_waiting_flag() {
    let r = Rig::new();
    let g = r.gfx();
    let flag: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false)));
    assert_eq!(r.spine.wait_mem(g, eq_req(A, 1), Some(flag)), WaitEnd::Timeout(name::WAIT_UNKNOWN_WRITER));
    assert!(!flag.load(Ordering::SeqCst));
}

// ---------------------------------------------------------------------------------------------
// The pure rules
// ---------------------------------------------------------------------------------------------

#[test]
fn submit_classify_names_a_timed_out_wait_by_what_is_known() {
    let c = quick();
    let ms = Duration::from_millis;
    let none = Facts::default();
    assert_eq!(waits::classify(ms(10), &c, none), None);
    assert_eq!(waits::classify(ms(149), &c, none), None);
    assert_eq!(waits::classify(ms(150), &c, none), Some(name::WAIT_UNKNOWN_WRITER));
    let hist = Facts { history_any: true, ..none };
    assert_eq!(waits::classify(ms(150), &c, hist), Some(name::WAIT_NEVER_SIGNALLED));
    assert_eq!(waits::classify(ms(150), &c, Facts { history_match_after: true, ..hist }), Some(name::WAIT_VALUE_PASSED));
    let pend = Facts { pending_any: true, ..none };
    assert_eq!(waits::classify(ms(150), &c, pend), Some(name::WAIT_NEVER_SIGNALLED), "a pending write that does not meet the compare");
    let meets = Facts { pending_any: true, pending_meets: true, ..none };
    assert_eq!(waits::classify(ms(59), &c, meets), None);
    assert_eq!(waits::classify(ms(60), &c, meets), Some(name::WAIT_NATIVE_LABEL));
    assert_eq!(waits::classify(ms(1), &c, Facts { cycle: true, ..meets }), Some(name::WAIT_CYCLE));
}

#[test]
fn submit_stuck_waiters_are_a_cycle_only_when_every_writer_is_stuck_too() {
    let mut e: [Option<u8>; MAX_QUEUES] = [None; MAX_QUEUES];
    // 0 waits for 1's word, 1 waits for 0's.
    e[0] = Some(0b10);
    e[1] = Some(0b01);
    assert_eq!(waits::stuck(&e), 0b11);
    // A third reader that is not waiting could still write for 0: no cycle.
    e[0] = Some(0b110);
    assert_eq!(waits::stuck(&e), 0);
    // ... unless that reader is stuck as well, on the first two.
    e[2] = Some(0b011);
    assert_eq!(waits::stuck(&e), 0b111);
    // A reader waiting only on its own past writes is not a cycle.
    let mut s: [Option<u8>; MAX_QUEUES] = [None; MAX_QUEUES];
    s[0] = Some(0b01);
    assert_eq!(waits::stuck(&s), 0);
    // A chain that ends at a reader with no waiting writer is not stuck.
    let mut ch: [Option<u8>; MAX_QUEUES] = [None; MAX_QUEUES];
    ch[0] = Some(0b10);
    ch[1] = Some(0b100);
    assert_eq!(waits::stuck(&ch), 0);
}

#[test]
fn submit_rows_are_window_differences_with_gauges_at_the_end() {
    let mut a = QStats::default();
    a.batches = 10;
    a.label_writes = 4;
    a.lat[lat_bucket(3)] = 5;
    let base = vec![QueueSnapshot { queue: "gfx".into(), stats: a, gauges: Gauges::default() }];
    let mut b = a;
    b.batches = 30;
    b.empty_batches = 20;
    b.vk_submits = 8;
    b.label_writes = 14;
    b.label_before_complete = 0;
    b.subs_submitted = 9;
    b.lat[lat_bucket(3)] += 7;
    b.lat[lat_bucket(300)] += 3;
    b.t_cycle = 1;
    let now = vec![
        QueueSnapshot { queue: "acb0x50".into(), stats: QStats::default(), gauges: Gauges { refused: "none", ..Default::default() } },
        QueueSnapshot { queue: "gfx".into(), stats: b, gauges: Gauges { complete_through: 7, complete_writes: 0, refused: "none" } },
    ];
    let rows = rows::render(&base, &now, 10);
    assert_eq!(rows.len(), 11);
    assert!(rows[0].starts_with("NFRAME SUBMIT queue=gfx batches=20 empty_batches=20 vk_submits=8 request_flushes=0 batches_per_flip=2.00 vk_submits_per_flip=0.80"), "{}", rows[0]);
    assert!(rows[1].contains("label_writes=10") && rows[1].contains("label_before_complete=0") && rows[1].contains("latency_us_p50=4") && rows[1].contains("latency_us_p95=512"), "{}", rows[1]);
    assert_eq!(rows[2], "NFRAME COMPLETE queue=gfx read=0 submitted=9 complete_through=7 complete_writes=0 lag=2 refused=none");
    assert!(rows[3].contains("wait_cycle=1") && rows[3].ends_with("timeouts=1"), "{}", rows[3]);
    assert!(rows[5].starts_with("NFRAME SUBMIT queue=acb0x50"));
    assert_eq!(rows[10], "NFRAME SUBMITS_PER_FRAME frames=10 vk_submits=8 submits_per_frame=0.80");
}

#[test]
fn submit_latency_buckets_are_powers_of_two_microseconds() {
    assert_eq!(lat_bucket(0), 0);
    assert_eq!(lat_bucket(1), 1);
    assert_eq!(lat_bucket(3), 2);
    assert_eq!(lat_bucket(1 << 40), rows::LAT_BUCKETS - 1);
    assert_eq!(QStats::default().latency_us(50), 0);
}

#[test]
fn submit_has_no_second_switch_and_is_reached_only_from_the_native_worker() {
    // One switch: `native_frame::selected` (DS_NATIVE_FRAME). This module reads no environment variable of its own.
    let code = |t: &str| t.lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join(" ");
    let own = code(include_str!("mod.rs"));
    assert!(!own.contains("DS_NATIVE_SUBMIT") && !own.contains("env::var"), "submit holds its own switch");
    // The spine is built only by `global`, and `global` is called from one place: the native worker, which runs only when
    // the one selector is on. With the selector off the old command processor runs and no spine is ever built.
    let frame = include_str!("../mod.rs");
    let calls: Vec<&str> = frame.lines().filter(|l| l.contains("submit::global()")).map(str::trim).collect();
    assert_eq!(calls, ["match submit::global() {"]);
    assert!(frame.find("submit::global()").unwrap() > frame.find("pub(super) fn worker(").unwrap());
    let gpu_mod = include_str!("../../mod.rs");
    assert!(gpu_mod.contains("if native_frame::selected() { native_frame::worker(q, &name) } else { worker(q, &name) }"));
    // This test process never selected the native reader, so nothing built a spine.
    assert!(snapshot().is_none());
}

// ---------------------------------------------------------------------------------------------
// The reader on the spine
// ---------------------------------------------------------------------------------------------

fn pkt(opcode: u32, payload: &[u32]) -> Vec<u32> {
    let mut v = vec![(3 << 30) | (((payload.len() as u32) - 1) << 16) | (opcode << 8)];
    v.extend_from_slice(payload);
    v
}

fn private(operation: u32, args: &[u32]) -> Vec<u32> {
    let mut payload = vec![DS_MAGIC, operation];
    payload.extend_from_slice(args);
    pkt(op::NOP, &payload)
}

fn lo(a: u64) -> u32 {
    a as u32
}

fn hi(a: u64) -> u32 {
    (a >> 32) as u32
}

fn wait_eq(addr: u64, value: u32) -> Vec<u32> {
    pkt(op::WAIT_REG_MEM, &[(1 << 4) | 3, lo(addr), hi(addr), value, 0xFFFF_FFFF, 10])
}

fn write_label(addr: u64, value: u32) -> Vec<u32> {
    pkt(op::WRITE_DATA, &[5 << 8, lo(addr), hi(addr), value])
}

fn release(addr: u64, data: u64, data_sel: u32, int_sel: u32, ctx: u32) -> Vec<u32> {
    pkt(op::RELEASE_MEM, &[0, (data_sel << 29) | (int_sel << 24), lo(addr), hi(addr), lo(data), hi(data), ctx])
}

fn cat(parts: &[Vec<u32>]) -> Vec<u32> {
    parts.iter().flatten().copied().collect()
}

struct RRig {
    host: Arc<SparseHost>,
    reader: Reader,
    next: u64,
}

impl RRig {
    fn plain() -> RRig {
        let host = Arc::new(SparseHost::new());
        let reader = Reader::new("gpu-gfx", GFX, false, host.clone(), Arc::new(LabelBook::default()));
        RRig { host, reader, next: BASE + 0x10_0000 }
    }

    fn on(rig: &Rig, name: &str, queue: u32) -> RRig {
        let mut reader = Reader::new(name, queue, queue != GFX, rig.host.clone(), Arc::new(LabelBook::default()));
        reader.attach_spine(rig.spine.clone());
        RRig { host: rig.host.clone(), reader, next: BASE + 0x10_0000 }
    }

    fn submit(&mut self, words: &[u32]) {
        let at = self.next;
        self.host.put(at, words);
        self.next += (4 * words.len() as u64 + 0x1FFF) & !0xFFF;
        self.reader.run_submission(&[(at, words.len() as u32)]);
    }
}

fn comparable(c: &crate::gpu::native_frame::Counts) -> crate::gpu::native_frame::Counts {
    let mut c = *c;
    c.busy_ns = 0;
    c.wait_ns = 0;
    c
}

fn step_one_stream() -> Vec<u32> {
    cat(&[
        pkt(op::DRAW_INDEX_AUTO, &[3, 0]),
        write_label(B, 4),
        release(A, 9, 1, 0, 0),
        release(A + 8, 0, 3, 0, 0),
        release(A + 16, 0x1_0000_0002, 2, 5, 7),
        release(A + 32, 0, 0, 5, 8),
        wait_eq(A, 9),
        write_label(B + 8, 6),
    ])
}

#[test]
fn submit_reader_without_the_spine_writes_labels_at_once() {
    // The step 1 path, untouched: S is not built, the reader has no spine, the label is in memory when the packet has run.
    let mut r = RRig::plain();
    assert!(r.reader.spine.is_none());
    r.submit(&release(A, 9, 1, 1, 2));
    assert_eq!(r.host.get(A), 9);
    assert_eq!(r.host.eops.load(Ordering::Relaxed), 1);
}

#[test]
fn submit_reader_on_the_spine_counts_exactly_what_the_step_one_reader_counts() {
    let mut plain = RRig::plain();
    plain.submit(&step_one_stream());

    let rig = Rig::new();
    let _pump = Pump::start(&rig);
    let mut on = RRig::on(&rig, "gpu-gfx", GFX);
    on.submit(&step_one_stream());

    assert_eq!(comparable(&on.reader.counts), comparable(&plain.reader.counts));
    assert_eq!(on.reader.skips.count(name::WAIT_UNKNOWN_WRITER), 0);
    assert_eq!(on.reader.skips.is_empty(), plain.reader.skips.is_empty());
    assert!(on.reader.stops.is_empty());
    // The same memory in the end, once the timeline has passed.
    drop(_pump);
    rig.finish_all();
    for a in [A, A + 8, A + 16, A + 20, B, B + 8] {
        assert_eq!(on.host.get(a) != 0, plain.host.get(a) != 0, "{a:#x}");
    }
    assert_eq!(on.host.get(A), 9);
    assert_eq!(on.host.rd64(A + 16), 0x1_0000_0002);
    assert_eq!(on.host.eops.load(Ordering::Relaxed), plain.host.eops.load(Ordering::Relaxed));
    assert_eq!(rig.stats(0).label_before_complete, 0);
}

#[test]
fn submit_reader_label_is_not_in_memory_until_the_timeline_passes() {
    let rig = Rig::new();
    let mut r = RRig::on(&rig, "gpu-gfx", GFX);
    r.submit(&cat(&[release(A, 9, 1, 1, 2), write_label(B, 3)]));
    assert_eq!((r.host.get(A), r.host.get(B)), (0, 0));
    assert_eq!(rig.host.eops.load(Ordering::Relaxed), 0);
    assert_eq!(rig.fake.submitted(), vec![(0, vec![1])], "the end of the game submission submits the batch");
    assert_eq!(rig.spine.complete_through(0), Ok(0));
    rig.finish_all();
    assert_eq!((r.host.get(A), r.host.get(B)), (9, 3));
    assert_eq!(rig.host.eops.load(Ordering::Relaxed), 1);
    assert_eq!(rig.spine.complete_through(0), Ok(1));
    assert_eq!(r.reader.counts.labels, 2, "counted when read, as step 1 counts them");
    assert_eq!(r.reader.counts.eop_interrupts, 1);
}

#[test]
fn submit_reader_wait_on_its_own_label_does_not_wait_for_itself() {
    let rig = Rig::new();
    let _pump = Pump::start(&rig);
    let mut r = RRig::on(&rig, "gpu-gfx", GFX);
    r.submit(&cat(&[release(A, 1, 1, 0, 0), wait_eq(A, 1), write_label(B, 2)]));
    assert_eq!(r.reader.counts.waits, 1);
    assert!(r.reader.skips.is_empty(), "{:?}", r.reader.skips);
    drop(_pump);
    rig.finish_all();
    assert_eq!(r.host.get(B), 2, "the walk went on after the wait");
    assert_eq!(rig.stats(0).met_poll, 0);
}

#[test]
fn submit_reader_flip_submits_the_batch_before_the_flip() {
    let rig = Rig::new();
    let mut r = RRig::on(&rig, "gpu-gfx", GFX);
    let sink: Arc<dyn crate::gpu::native_frame::FlipSink> = Arc::new(NoteSink(Mutex::new(Vec::new())));
    r.reader.sink = Some(sink);
    r.submit(&cat(&[release(A, 1, 1, 0, 0), private(pop::FLIP, &[0, 0, 0, 0, 0])]));
    assert_eq!(r.reader.counts.flips, 1);
    assert_eq!(rig.host.flips.load(Ordering::Relaxed), 1);
    assert_eq!(rig.fake.submitted(), vec![(0, vec![1])]);
}

struct NoteSink(Mutex<Vec<u64>>);
impl crate::gpu::native_frame::FlipSink for NoteSink {
    fn flip(&self, ordinal: u64, _address: u64, _w: u32, _h: u32, _f: u32) {
        self.0.lock().push(ordinal);
    }
}

#[test]
fn submit_reader_wait_that_cannot_be_met_is_skipped_by_name_and_the_walk_goes_on() {
    let rig = Rig::new();
    let mut r = RRig::on(&rig, "gpu-gfx", GFX);
    r.submit(&cat(&[wait_eq(A, 5), write_label(B, 7)]));
    assert_eq!(r.reader.skips.count(name::WAIT_UNKNOWN_WRITER), 1);
    assert_eq!(r.reader.counts.waits, 1);
    assert!(r.reader.stops.is_empty());
    assert_eq!(r.host.get(B), 7, "no GPU work is ahead of the second label: written at once");
}

#[test]
fn submit_reader_complete_through_and_complete_writes_follow_the_submissions() {
    let rig = Rig::new();
    let mut r = RRig::on(&rig, "gpu-gfx", GFX);
    r.submit(&release(A, 1, 1, 0, 0));
    r.submit(&pkt(op::DRAW_INDEX_AUTO, &[3, 0]));
    r.submit(&release(A + 8, 2, 1, 0, 0));
    rig.finish_all();
    assert_eq!(rig.spine.complete_through(0), Ok(3));
    assert_eq!(rig.spine.complete_writes(0), 1, "the draw in submission 2 was decoded and not run");
    let row = &rig.spine.snapshot()[0];
    assert_eq!((row.stats.subs_read, row.stats.subs_submitted), (3, 3));
}

#[test]
fn submit_reader_stop_in_a_submission_refuses_complete_through() {
    let rig = Rig::new();
    let mut r = RRig::on(&rig, "gpu-gfx", GFX);
    r.submit(&release(A, 1, 1, 0, 0));
    // A type-1 header: the stream cannot be followed.
    r.submit(&[1 << 30, 0]);
    assert_eq!(r.reader.stops, vec![crate::gpu::native_frame::name::STOP_BAD_HEADER]);
    rig.finish_all();
    assert_eq!(rig.spine.complete_through(0), Err(name::REFUSED_READER_STOPPED));
}

#[test]
fn submit_reader_with_a_failed_device_stops_by_name() {
    let rig = Rig::new();
    let mut r = RRig::on(&rig, "gpu-gfx", GFX);
    rig.fake.fail_submit.store(true, Ordering::SeqCst);
    r.submit(&release(A, 1, 1, 0, 0));
    assert_eq!(r.reader.stops, vec![name::STOP_SUBMIT_FAILED]);
}

#[test]
fn submit_reader_for_a_ninth_queue_stops_by_name() {
    let rig = Rig::new();
    rig.gfx();
    for i in 0..7 {
        rig.cs(CS0 + i);
    }
    let mut r = RRig::on(&rig, "gpu-acb0x99", 0x99);
    r.submit(&release(A, 1, 1, 0, 0));
    assert_eq!(r.reader.stops, vec![name::STOP_QUEUE_TABLE_FULL]);
    assert_eq!(r.host.get(A), 0);
}

#[test]
fn submit_reader_serves_a_request_at_its_next_packet() {
    let rig = Rig::new();
    let mut r = RRig::on(&rig, "gpu-gfx", GFX);
    // Hold a closed batch (a label released, the submission not ended), then ask for a flush as a waiter would.
    rig.spine.release(0, vec![label(A, 1)]).unwrap();
    rig.spine.request[0].store(true, Ordering::SeqCst);
    r.submit(&pkt(op::NOP, &[0]));
    assert_eq!(rig.stats(0).request_flushes, 1);
    assert_eq!(rig.fake.submitted(), vec![(0, vec![1])]);
}

// ---------------------------------------------------------------------------------------------
// Record-time consumers read guest memory outside `before_cpu_read`
// ---------------------------------------------------------------------------------------------

/// A draw or dispatch consumer: at each command it reads the word X from guest memory the way the arena and the old
/// core's prepare do (straight from memory, not through the spine's guard).
struct ReadsX {
    host: Arc<SparseHost>,
    seen: Arc<Mutex<Vec<u32>>>,
}

impl CommandHook for ReadsX {
    fn command(&mut self, _c: &CommandCtx) {
        self.seen.lock().push(self.host.rd32(X));
    }
}

fn dispatch_cmd() -> Vec<u32> {
    pkt(op::DISPATCH_DIRECT, &[1, 1, 1, 0])
}

/// Queue A (gfx) writes label A, then X behind it, in one submitted batch the device has not completed.
fn writer_with_unpublished_x(rig: &Rig) -> RRig {
    let mut w = RRig::on(rig, "gpu-gfx", GFX);
    w.submit(&cat(&[release(A, 1, 1, 0, 0), write_label(X, 7)]));
    assert_eq!((rig.host.get(A), rig.host.get(X)), (0, 0), "both words wait for the timeline");
    w
}

fn consumer_queue(rig: &Rig, with_consumer: bool) -> (RRig, Arc<Mutex<Vec<u32>>>) {
    let mut c = RRig::on(rig, "gpu-acb0x50", CS0);
    let seen = Arc::new(Mutex::new(Vec::new()));
    if with_consumer {
        c.reader.hook = Some(Box::new(ReadsX { host: rig.host.clone(), seen: seen.clone() }));
    }
    (c, seen)
}

#[test]
fn submit_consumer_after_an_ordered_wait_never_reads_a_word_its_writer_has_not_published() {
    let rig = Rig::with_cfg(Cfg { gpu_stall: Duration::ZERO, ..quick() });
    let _w = writer_with_unpublished_x(&rig);
    let (mut c, seen) = consumer_queue(&rig, true);
    c.submit(&cat(&[wait_eq(A, 1), dispatch_cmd()]));
    assert_eq!(*seen.lock(), Vec::<u32>::new(), "the consumer read X before its writer published it");
    assert_eq!(c.reader.stops, vec![name::WAIT_NATIVE_LABEL]);
}

#[test]
fn submit_consumer_after_an_ordered_wait_reads_the_word_once_the_writer_has_published() {
    let rig = Rig::with_cfg(Cfg { gpu_stall: Duration::from_secs(5), ..quick() });
    let _w = writer_with_unpublished_x(&rig);
    let (mut c, seen) = consumer_queue(&rig, true);
    let slot = c.reader.spine.as_ref().unwrap().1;
    let run = std::thread::spawn(move || {
        c.submit(&cat(&[wait_eq(A, 1), dispatch_cmd()]));
        c
    });
    let start = Instant::now();
    while rig.stats(slot).cpu_read_waits == 0 {
        assert!(start.elapsed() < Duration::from_secs(5), "the ordered wait did not hold for the writer");
        std::thread::yield_now();
    }
    assert!(!run.is_finished());
    assert!(seen.lock().is_empty());
    rig.finish_all();
    let c = run.join().unwrap();
    assert!(c.reader.stops.is_empty(), "{:?}", c.reader.stops);
    assert_eq!(*seen.lock(), vec![7]);
    assert_eq!(c.reader.counts.dispatches, 1);
}

#[test]
fn submit_reader_without_a_consumer_passes_an_ordered_wait_without_holding_for_the_writer() {
    // The cheap case: nothing here reads guest memory outside the guard, so the timeline wait alone orders the GPU work.
    let rig = Rig::with_cfg(Cfg { gpu_stall: Duration::ZERO, ..quick() });
    let _w = writer_with_unpublished_x(&rig);
    let (mut c, _) = consumer_queue(&rig, false);
    c.submit(&cat(&[wait_eq(A, 1), dispatch_cmd()]));
    assert!(c.reader.stops.is_empty(), "{:?}", c.reader.stops);
    assert_eq!(c.reader.counts.dispatches, 1);
    assert_eq!(rig.stats(c.reader.spine.as_ref().unwrap().1).cpu_read_waits, 0);
    // A guarded read of the word still waits (the effects.rs paths).
    let slot = c.reader.spine.as_ref().unwrap().1;
    assert_eq!(rig.spine.before_cpu_read(slot, X, 4), Err(Stop(name::WAIT_NATIVE_LABEL)));
}

#[test]
fn submit_consumer_wait_on_a_published_writer_does_not_hold() {
    let rig = Rig::with_cfg(Cfg { gpu_stall: Duration::ZERO, ..quick() });
    let _w = writer_with_unpublished_x(&rig);
    rig.finish_all();
    let (mut c, seen) = consumer_queue(&rig, true);
    c.submit(&cat(&[wait_eq(A, 1), dispatch_cmd()]));
    assert!(c.reader.stops.is_empty(), "{:?}", c.reader.stops);
    assert_eq!(*seen.lock(), vec![7]);
    assert_eq!(rig.stats(c.reader.spine.as_ref().unwrap().1).cpu_read_waits, 0);
}

#[test]
fn submit_consumer_sees_its_own_write_after_a_wait_on_a_published_writer() {
    // The wait is met (its writer has published): the queue's own WRITE_DATA after it is not held behind it.
    let rig = Rig::with_cfg(Cfg { gpu_stall: Duration::ZERO, ..quick() });
    let mut w = RRig::on(&rig, "gpu-gfx", GFX);
    w.submit(&release(A, 1, 1, 0, 0));
    rig.finish_all();
    let (mut c, seen) = consumer_queue(&rig, true);
    c.submit(&cat(&[wait_eq(A, 1), write_label(X, 9), dispatch_cmd()]));
    assert!(c.reader.stops.is_empty(), "{:?}", c.reader.stops);
    assert_eq!(*seen.lock(), vec![9], "the consumer read X before the queue's own write after the wait");
}

#[test]
fn submit_guarded_read_of_an_own_write_deferred_behind_an_open_wait_holds_until_it_publishes() {
    let rig = Rig::with_cfg(Cfg { gpu_stall: Duration::ZERO, ..quick() });
    let _w = writer_with_unpublished_x(&rig);
    let (mut c, _) = consumer_queue(&rig, false);
    c.submit(&cat(&[wait_eq(A, 1), write_label(B, 9)]));
    assert!(c.reader.stops.is_empty(), "{:?}", c.reader.stops);
    let slot = c.reader.spine.as_ref().unwrap().1;
    assert_eq!(rig.host.get(B), 0, "the write is behind the open wait");
    assert_eq!(rig.spine.before_cpu_read(slot, B, 4), Err(Stop(name::WAIT_NATIVE_LABEL)));
    assert_eq!(rig.spine.before_cpu_read(slot, Y, 4), Ok(()), "a word nothing pending writes is read at once");
    rig.finish_all();
    rig.finish_all();
    assert_eq!(rig.spine.before_cpu_read(slot, B, 4), Ok(()));
    assert_eq!(rig.host.get(B), 9);
}

#[test]
fn submit_consumer_waits_for_its_own_write_deferred_behind_a_pending_label() {
    let rig = Rig::with_cfg(Cfg { gpu_stall: Duration::ZERO, ..quick() });
    let (mut c, seen) = consumer_queue(&rig, true);
    c.submit(&cat(&[release(A, 1, 1, 0, 0), write_label(X, 9), dispatch_cmd()]));
    assert_eq!(*seen.lock(), Vec::<u32>::new(), "the consumer read X before the queue's own deferred write");
    assert_eq!(c.reader.stops, vec![name::WAIT_NATIVE_LABEL]);
    // Without a consumer nothing holds: the write stays behind the label.
    let rig = Rig::with_cfg(Cfg { gpu_stall: Duration::ZERO, ..quick() });
    let (mut c, _) = consumer_queue(&rig, false);
    c.submit(&cat(&[release(A, 1, 1, 0, 0), write_label(X, 9), dispatch_cmd()]));
    assert!(c.reader.stops.is_empty(), "{:?}", c.reader.stops);
    assert_eq!(c.reader.counts.dispatches, 1);
}
