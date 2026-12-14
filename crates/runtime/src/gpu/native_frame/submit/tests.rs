//! Tests of lane S: no device, no game. A fake backend whose timelines the test moves by hand, a sparse guest memory,
//! hand-built PM4 streams for the reader path.

use super::rows::{self, Gauges, QStats, QueueSnapshot, lat_bucket};
use super::waits::{self, Book, Facts, Newer, Resolve};
use crate::gpu::native_frame::wordbook::WordBook;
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
    /// The fake call that returns a device error. Empty means all calls succeed.
    lose_at: Mutex<&'static str>,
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
        if *self.lose_at.lock() == "reset_pool" {
            return Err(BackendError::DeviceLost);
        }
        self.resets.lock().push((slot, pool));
        Ok(())
    }

    fn begin_cmd(&self, _slot: usize, _pool: usize) -> Result<CmdId, BackendError> {
        let api = match *self.lose_at.lock() {
            "begin_cmd" => Some("vkBeginCommandBuffer"),
            "alloc_cmd" => Some("vkAllocateCommandBuffers"),
            _ => None,
        };
        if let Some(api) = api {
            return Err(BackendError::Vulkan { api, result: ash::vk::Result::ERROR_DEVICE_LOST, item: None });
        }
        Ok(self.next_cmd.fetch_add(1, Ordering::SeqCst) + 100)
    }

    fn wait_barrier(&self, cmd: CmdId) {
        self.barriers.lock().push(cmd);
    }

    fn submit(&self, slot: usize, items: &[SubmitItem]) -> Result<(), BackendError> {
        match *self.lose_at.lock() {
            "end_cmd" => {
                let item = items.iter().rev().find(|it| it.cmd.is_some()).expect("fake command buffer").value;
                return Err(BackendError::Vulkan { api: "vkEndCommandBuffer", result: ash::vk::Result::ERROR_DEVICE_LOST, item: Some(item) });
            }
            "submit" => {
                return Err(BackendError::Vulkan { api: "vkQueueSubmit2", result: ash::vk::Result::ERROR_DEVICE_LOST, item: None });
            }
            "submit_refused" => {
                return Err(BackendError::Vulkan { api: "vkQueueSubmit2", result: ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY, item: None });
            }
            _ => {}
        }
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
        if *self.lose_at.lock() == "wait_any" {
            return Err(BackendError::DeviceLost);
        }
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

pub(in crate::gpu::native_frame) fn resource_fixture_order() -> (Arc<Spine>, usize, u64) {
    let rig = Rig::new();
    let slot = rig.gfx();
    let (_, batch, _) = rig.spine.open_cmd_batch(slot).unwrap();
    rig.spine.note_copy(slot);
    (rig.spine, slot, batch)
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

/// Stream words are already in memory and only booked: the issuing reader may retire them once the timeline passes,
/// never before. A CPU-written label or an interrupt in the prefix still waits for the completion pass.
#[test]
fn submit_pair_source_retires_book_only_words_and_leaves_cpu_effects() {
    let r = Rig::new();
    let g = r.gfx();
    let words = || Effect::Words { words: vec![(A, 5)], label: None, gpu: true, note: false };
    let v = r.spine.release(g, vec![words()]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    assert_eq!(r.spine.finish_pair_source(g, v), Ok((false, "pending_after_wait")), "the timeline has not passed the batch");
    assert_eq!(r.spine.done_value(g), 0);
    r.fake.complete(g, v);
    assert_eq!(r.spine.finish_pair_source(g, v), Ok((true, "retired")));
    assert_eq!(r.spine.done_value(g), v);
    assert!(r.spine.hist.lock().contains_key(&A), "the words are booked");
    assert_eq!(r.host.get(A), 0, "book-only words write nothing");

    let w = r.spine.release(g, vec![label(B, 9)]).unwrap();
    r.spine.end_submission(g, 2, true).unwrap();
    r.fake.complete(g, w);
    assert_eq!(r.spine.finish_pair_source(g, w), Ok((false, "effects")));
    assert_eq!(r.spine.poll_pair_source(g, w), Ok(false));
    assert_eq!(r.host.get(B), 0, "the reader never writes a label");
    r.step();
    assert_eq!(r.host.get(B), 9);
    assert_eq!(r.spine.finish_pair_source(g, w), Ok((true, "retired")));

    let e = r.spine.release(g, vec![words(), Effect::Eop { ctx: 2 }]).unwrap();
    r.spine.end_submission(g, 3, true).unwrap();
    r.fake.complete(g, e);
    assert_eq!(r.spine.finish_pair_source(g, e), Ok((false, "effects")), "an interrupt beside the words is a callback");
    assert_eq!(r.host.eops.load(Ordering::Relaxed), 0);
    r.step();
    assert_eq!(r.host.eops.load(Ordering::Relaxed), 1);
    assert_eq!(r.spine.done_value(g), e);
}

/// The waiting reader holds no queue lock, writes no word and only returns success after the
/// ordinary completion pass has made both the label and the timeline visible.
#[test]
fn submitted_pair_observes_normal_publication_before_binding() {
    let r = Rig::new();
    let g = r.gfx();
    let target = r.spine.release(g, vec![label(A, 71), Effect::Eop { ctx: 2 }]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    r.fake.complete(g, target);
    // Inject a longer scheduling budget to avoid depending on the scheduler's 2 ms timing.
    let baseline = r.spine.wait_n[SITE_DONE].load(Ordering::Relaxed);
    let spine = r.spine.clone();
    let reader = std::thread::spawn(move || spine.finish_pair_with_budget(g, target, Duration::from_secs(2)));
    while r.spine.wait_n[SITE_DONE].load(Ordering::Relaxed) == baseline && !reader.is_finished() {
        std::thread::yield_now();
    }
    assert_eq!(r.host.get(A), 0);
    assert_eq!(r.host.eops.load(Ordering::Relaxed), 0);
    assert!(r.spine.done_value(g) < target);
    r.step();
    assert_eq!(reader.join().unwrap(), Ok((true, "retired_by_worker")));
    assert_eq!(r.host.get(A), 71);
    assert_eq!(r.host.eops.load(Ordering::Relaxed), 1);
    assert_eq!(r.spine.finish_pair_source(g, target), Ok((true, "retired")));
    assert_eq!(r.host.eops.load(Ordering::Relaxed), 1);
}

/// A stamp booked with no device book (`gamestamp`): its batch completes and the word is not written with a made-up value.
#[test]
fn submit_timestamp_without_a_device_value_is_not_written() {
    let r = Rig::new();
    let g = r.gfx();
    r.spine.release(g, vec![Effect::Stamp { addr: A, at: crate::gpu::native_frame::gamestamp::pack(7, 31, 255), wide: true }]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    assert_eq!(r.host.rd64(A), 0);
    r.finish_all();
    assert_eq!(r.host.rd64(A), 0);
    assert_eq!(r.stats(g).timestamps, 0);
    assert_eq!(r.spine.complete_through(g), Ok(1));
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
    assert_eq!(r.host.rd32(A), 0);
    assert_eq!(r.host.eops.load(Ordering::Acquire), 0);
    assert_eq!(r.spine.done_value(g), 0);
    r.finish_all();
    assert_eq!(r.host.rd32(A), 1);
    assert_eq!(r.host.eops.load(Ordering::Acquire), 1);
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

/// L3: a timeline wait recorded for later work says whether it closed the open batch, and `covered` (no lock) says what the queue
/// already waits for or what is done.
#[test]
fn submit_gpu_wait_says_whether_it_closed_the_batch_and_covered_follows_it() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs(7));
    assert!(!r.spine.covered(c, g, 5), "nothing waited, nothing done");
    assert!(r.spine.covered(c, g, 0), "no batch");
    assert!(r.spine.covered(c, c, 9), "never for itself");
    // The queue's open batch is empty: the wait is for the batch that opens next, nothing closes.
    assert_eq!(r.spine.gpu_wait(c, g, 5).unwrap(), false);
    assert!(r.spine.covered(c, g, 5) && r.spine.covered(c, g, 4));
    assert!(!r.spine.covered(c, g, 6));
    assert!(!r.spine.covered(g, c, 1), "the other direction is not covered");
    // The same wait again records nothing; a work-holding batch is closed by a newer wait.
    r.spine.open_cmd(c).unwrap();
    assert_eq!(r.spine.gpu_wait(c, g, 5).unwrap(), false);
    assert_eq!(r.spine.gpu_wait(c, g, 6).unwrap(), true);
    assert!(r.spine.covered(c, g, 6));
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
fn submit_ring_of_three_frame_pools_then_ring_full_then_reuse_after_the_timeline_passes() {
    let r = Rig::new();
    let g = r.gfx();
    // One batch in each of three frames (a flip ends a frame): every pool of the ring holds a frame the device has not finished.
    for i in 0..RING {
        let c = r.spine.open_cmd(g).unwrap();
        assert_eq!(r.spine.open_cmd(g), Ok(c), "one command buffer per batch");
        r.spine.release(g, vec![label(A + 4 * i as u64, 1)]).unwrap();
        r.spine.at_flip(g).unwrap();
    }
    // The fourth frame has no pool: what is closed is submitted, then it waits and refuses by name.
    let t = Instant::now();
    assert_eq!(r.spine.open_cmd(g), Err(Stop(name::RING_FULL_TIMEOUT)));
    assert!(t.elapsed() >= Duration::from_millis(55));
    assert_eq!(r.fake.submitted(), vec![(0, vec![1]), (0, vec![2]), (0, vec![3])]);
    assert_eq!(r.stats(g).t_ring_full, 1);
    assert!(r.fake.resets.lock().is_empty());
    // The timeline passes batch 1 only: its frame's pool is reset and reused, the other two are not.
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
    let spine = Spine::new(fake.clone(), host, Cfg { gpu_stall: Duration::from_secs(5), ..quick() });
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

/// A host thread that writes `value` to `addr` once the reader waits (its waiting flag is up) and `after` has passed.
fn cpu_writes_later(r: &Rig, addr: u64, value: u32, after: Duration, began: &'static AtomicBool) -> JoinHandle<()> {
    let host = r.host.clone();
    std::thread::spawn(move || {
        let waited = Instant::now();
        while !began.load(Ordering::SeqCst) && waited.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        std::thread::sleep(after);
        host.wr32(addr, value);
    })
}

fn flag() -> &'static AtomicBool {
    Box::leak(Box::new(AtomicBool::new(false)))
}

/// Installs a word book (the engine's index) on the spine.
fn with_book(r: &Rig) -> Arc<WordBook> {
    let book = Arc::new(WordBook::default());
    let b = book.clone();
    r.spine.set_word_book(Box::new(move |addr, len| b.look(addr, len)));
    book
}

#[test]
fn submit_wait_with_no_writer_anywhere_polls_with_no_timeout_until_the_cpu_writes_it() {
    // Well past the old 5 s default (never) scaled down: quick() names at 150 ms, and the wait must outlive that.
    let r = Rig::new();
    let g = r.gfx();
    let began = flag();
    let writer = cpu_writes_later(&r, A, 1, Duration::from_millis(400), began);
    let t = Instant::now();
    assert_eq!(r.spine.wait_mem(g, eq_req(A, 1), Some(began)), WaitEnd::Met { polled: true });
    assert!(t.elapsed() >= Duration::from_millis(390), "the wait ended before its writer came: {:?}", t.elapsed());
    writer.join().unwrap();
    assert_eq!(r.stats(g).timeouts(), 0);
    assert_eq!(r.stats(g).t_unknown_writer, 0, "the old name is never counted now");
    assert!(!began.load(Ordering::SeqCst), "the waiting flag is down again");
}

#[test]
fn submit_wait_on_a_word_a_recorded_shader_writes_waits_for_the_batch_then_reads_the_word_again() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs(CS0));
    // The compute queue has recorded a dispatch that writes A: an open batch (value 1) nobody has submitted yet.
    r.spine.open_cmd(c).unwrap();
    let sp = r.spine.clone();
    r.spine.set_shader_writes(Box::new(move |addr, len| if addr <= A && A < addr + len && sp.done_value(c) < 1 { vec![(c, 1)] } else { vec![] }));
    let (host, spine, fake) = (r.host.clone(), r.spine.clone(), r.fake.clone());
    let began = flag();
    let writer = std::thread::spawn(move || {
        while !began.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        // Well past the quick() timeouts the old rule named a wait at: the batch is still not done.
        std::thread::sleep(Duration::from_millis(300));
        // The batch is in flight first: a write that may have run holds the poll, so the wait ends at the batch, not at the word. (A write
        // never submitted does not hold it: see `submit_two_readers_waiting_on_shader_written_words_are_not_a_cycle`.)
        spine.end_submission(c, 1, true).unwrap();
        host.wr32(A, 1);
        fake.complete_all();
        spine.step(Instant::now());
    });
    let t = Instant::now();
    assert_eq!(r.spine.wait_mem(g, eq_req(A, 1), Some(began)), WaitEnd::Met { polled: true });
    assert!(t.elapsed() >= Duration::from_millis(290));
    writer.join().unwrap();
    assert_eq!(r.stats(g).timeouts(), 0, "no timeout names a wait whose writer is known");
    assert!(r.spine.q(c).done >= 1);
}

#[test]
fn submit_wait_on_a_shader_written_word_ends_when_the_batch_has_published_it() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs(CS0));
    r.spine.open_cmd(c).unwrap();
    r.spine.set_shader_writes(Box::new(move |addr, _| if addr == A { vec![(c, 1)] } else { vec![] }));
    let host = r.host.clone();
    let spine = r.spine.clone();
    let fake = r.fake.clone();
    let writer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        spine.end_submission(c, 1, true).unwrap();
        host.wr32(A, 1);
        fake.complete(c, 1);
        spine.step(Instant::now());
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
    let sp = r.spine.clone();
    r.spine.set_shader_writes(Box::new(move |_, _| if sp.done_value(c) < 1 { vec![(c, 1)] } else { vec![] }));
    assert_eq!(r.spine.pending_for(&eq_req(A, 1)).mask, 0, "the batch is done: nothing is on its way");
    // So the wait is the poll: it ends when the CPU writes the word, not by a name.
    let began = flag();
    let writer = cpu_writes_later(&r, A, 1, Duration::from_millis(20), began);
    assert_eq!(r.spine.wait_mem(g, eq_req(A, 1), Some(began)), WaitEnd::Met { polled: true });
    writer.join().unwrap();
}

/// `Pending::submitted` names only the writes that may have run: a booked shader write or a label in a batch nobody submitted is pending
/// (`mask`, `unsubmitted`) but not `submitted`; the same write after its batch was submitted is both pending and `submitted`; once the batch
/// completed nothing is pending. Must change nothing: `mask` and `unsubmitted` read as before in every state.
#[test]
fn submit_pending_marks_a_write_as_submitted_only_when_its_batch_was_submitted() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs(CS0));
    // A recorded shader write in an open batch of c, and a label in an open batch of g: neither has been submitted.
    r.spine.open_cmd(c).unwrap();
    let sp = r.spine.clone();
    r.spine.set_shader_writes(Box::new(move |addr, _| if addr == A && sp.done_value(c) < 1 { vec![(c, 1)] } else { vec![] }));
    r.spine.release(g, vec![label(B, 1)]).unwrap();
    let shader = r.spine.pending_for(&eq_req(A, 1));
    assert_eq!((shader.mask, shader.unsubmitted, shader.submitted), (1 << c, 1 << c, 0), "{shader:?}");
    let native = r.spine.pending_for(&eq_req(B, 2));
    assert_eq!((native.mask, native.unsubmitted, native.submitted), (1 << g, 1 << g, 0), "{native:?}");
    // Submitted and not complete: the write may have run.
    r.spine.end_submission(c, 1, true).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    let shader = r.spine.pending_for(&eq_req(A, 1));
    assert_eq!((shader.mask, shader.unsubmitted, shader.submitted), (1 << c, 0, 1 << c), "{shader:?}");
    let native = r.spine.pending_for(&eq_req(B, 2));
    assert_eq!((native.mask, native.unsubmitted, native.submitted), (1 << g, 0, 1 << g), "{native:?}");
    // Complete: nothing is on its way.
    r.finish_all();
    assert_eq!(r.spine.pending_for(&eq_req(A, 1)).submitted, 0);
    assert_eq!(r.spine.pending_for(&eq_req(B, 2)).mask, 0);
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
    // Many cycle polls (5 ms) pass: a word with a pending write is on its way, so neither wait ends by a name.
    std::thread::sleep(Duration::from_millis(300));
    assert!(!t1.is_finished() && !t2.is_finished());
    r.host.wr32(X, 5);
    r.host.wr32(Y, 5);
    let ends = [t1.join().unwrap(), t2.join().unwrap()];
    assert!(ends.iter().all(|e| *e == WaitEnd::Met { polled: true }), "{ends:?}");
    assert_eq!(r.stats(g).t_cycle + r.stats(c).t_cycle, 0);
}

#[test]
fn submit_wait_on_a_word_natively_written_with_another_value_keeps_waiting_for_the_next_write() {
    let r = Rig::new();
    let g = r.gfx();
    r.spine.write_words(g, vec![(A, 1)], Some((A, 1, false))).unwrap();
    let began = flag();
    let writer = cpu_writes_later(&r, A, 2, Duration::from_millis(300), began);
    let t = Instant::now();
    assert_eq!(r.spine.wait_mem(g, eq_req(A, 2), Some(began)), WaitEnd::Met { polled: true });
    assert!(t.elapsed() >= Duration::from_millis(290), "history that does not meet is not a verdict");
    writer.join().unwrap();
    assert_eq!(r.stats(g).t_never_signalled, 0);
}

#[test]
fn submit_wait_whose_value_passed_before_it_was_read_keeps_waiting() {
    // The history says 2 was written natively, then the word was overwritten with 3: the wait does not meet and is not named
    // (`wait_value_passed` is no longer decided); a later write of 2 meets it.
    let r = Rig::new();
    let g = r.gfx();
    let (spine, host) = (r.spine.clone(), r.host.clone());
    let began = flag();
    let writer = std::thread::spawn(move || {
        while !began.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        let mut acc = QStats::default();
        spine.hist_note_batch(1, 0, A, 2, false, 0, &mut acc);
        host.wr32(A, 3);
        std::thread::sleep(Duration::from_millis(300));
        host.wr32(A, 2);
    });
    assert_eq!(r.spine.wait_mem(g, eq_req(A, 2), Some(began)), WaitEnd::Met { polled: true });
    writer.join().unwrap();
    assert_eq!(r.stats(g).t_value_passed, 0);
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
    // A cycle is looked for every `cycle_poll` (5 ms here) while two or more readers wait, not at a report tick.
    let r = Rig::new();
    let g = r.gfx();
    let c = r.cs(CS0);
    // Each queue wrote one word before; each now waits for the other's.
    r.spine.write_words(g, vec![(X, 1)], Some((X, 1, false))).unwrap();
    r.spine.write_words(c, vec![(Y, 1)], Some((Y, 1, false))).unwrap();
    let (tx, rx) = mpsc::channel();
    for (slot, word) in [(g, Y), (c, X)] {
        let (s, tx) = (r.spine.clone(), tx.clone());
        std::thread::spawn(move || tx.send((slot, s.wait_mem(slot, eq_req(word, 5), None))).unwrap());
    }
    let t = Instant::now();
    let first = rx.recv_timeout(Duration::from_secs(10)).expect("no cycle was found");
    assert_eq!(first.1, WaitEnd::Timeout(name::WAIT_CYCLE));
    assert!(t.elapsed() < Duration::from_secs(2), "found in poll periods, not by the wait's age: {:?}", t.elapsed());
    // That wait ended; the other one is not in a cycle any more and waits until its word is written.
    std::thread::sleep(Duration::from_millis(60));
    r.host.wr32(X, 5);
    r.host.wr32(Y, 5);
    let second = rx.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(matches!(second.1, WaitEnd::Timeout(n) if n == name::WAIT_CYCLE) || second.1 == (WaitEnd::Met { polled: true }), "{second:?}");
    assert_eq!(r.stats(first.0).t_cycle, 1);
}

#[test]
fn submit_cycle_checks_wide_pending_words_and_live_memory() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs(CS0));
    r.spine.write_words(g, vec![(X, 1)], Some((X, 1, false))).unwrap();
    r.spine.write_words(c, vec![(Y, 1)], Some((Y, 1, false))).unwrap();
    let wide = WaitReq { wide: true, mask: u64::MAX, ..eq_req(Y, 5) };
    r.spine.q(g).waiting = Some(wide);
    r.spine.q(c).waiting = Some(eq_req(X, 5));
    assert!(r.spine.wait_cycle(g).is_some());

    // Overlap with just the upper half releases this edge while the batch is pending.
    r.spine.release(c, vec![label(Y + 4, 7)]).unwrap();
    let pending = r.spine.pending_for(&wide);
    assert_eq!(pending.mask, 1 << c);
    assert!(pending.matching.is_none());
    assert!(r.spine.wait_cycle(g).is_none());
    r.spine.end_submission(c, 1, true).unwrap();
    r.finish_all();
    assert!(r.spine.wait_cycle(g).is_some());

    // A comparison that has met can release its reader even before its thread wakes.
    r.host.wr32(X, 5);
    assert!(r.spine.wait_cycle(g).is_none());
}

#[test]
fn submit_wait_sets_and_clears_the_waiting_flag() {
    let r = Rig::new();
    let g = r.gfx();
    let began = flag();
    let writer = cpu_writes_later(&r, A, 1, Duration::from_millis(10), began);
    assert_eq!(r.spine.wait_mem(g, eq_req(A, 1), Some(began)), WaitEnd::Met { polled: true });
    writer.join().unwrap();
    assert!(!began.load(Ordering::SeqCst));
    assert_eq!(r.spine.waiting_mask.load(Ordering::SeqCst), 0);
}

#[test]
fn submit_wait_whose_compare_no_value_can_meet_is_named_at_once() {
    let r = Rig::new();
    let g = r.gfx();
    let req = |func, mask, reference| WaitReq { addr: A, wide: false, func, mask, reference };
    let t = Instant::now();
    for (func, mask, reference) in [(7, 0xFFFF_FFFF, 0), (1, 0xFFFF_FFFF, 0), (6, 0xFF, 0xFF), (6, 0xFF, 0x1FF), (4, 0, 7), (4, 0xFFFF_FFFF_0000_0000, 1 << 32)] {
        assert_eq!(r.spine.wait_mem(g, req(func, mask, reference), None), WaitEnd::Timeout(name::WAIT_COMPARE_UNSATISFIABLE), "{func} {mask:#x} {reference:#x}");
    }
    assert!(t.elapsed() < Duration::from_millis(100), "named at once, no scan");
    assert_eq!(r.stats(g).t_compare, 6);
    // A compare that can be met is not named: function 0 meets at the first read, whatever the word holds.
    assert_eq!(r.spine.wait_mem(g, req(0, 0, 0), None), WaitEnd::Met { polled: false });
}

#[test]
fn submit_a_refused_note_newer_than_the_last_native_write_ends_the_wait_at_once_and_orders_after_its_queue() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs(CS0));
    let book = with_book(&r);
    // A has a native write (value 1, stamped before the note). The compute queue has recorded work and later a refused command
    // noted a write over A.
    r.spine.release(g, vec![label(A, 1)]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    r.finish_all();
    r.spine.open_cmd(c).unwrap();
    book.note(A, A + 4, r.spine.next_rseq(), c);
    let t = Instant::now();
    assert_eq!(r.spine.wait_mem(g, eq_req(A, 2), None), WaitEnd::Timeout(name::WAIT_WRITER_REFUSED));
    assert!(t.elapsed() < Duration::from_millis(100));
    assert_eq!(r.stats(g).t_writer_refused, 1);
    // Later work of the waiting queue waits for the writer queue's recorded work on the device, and that queue was asked to submit.
    assert_eq!(r.spine.q(g).open.waits[c], 1);
    assert!(r.spine.request[c].load(Ordering::Acquire));
}

#[test]
fn submit_a_native_write_newer_than_the_refused_note_is_met() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs(CS0));
    let book = with_book(&r);
    book.note(A, A + 4, r.spine.next_rseq(), c);
    // The label is booked after the note: its record sequence is newer, so the note is no news about the word.
    r.spine.release(g, vec![label(A, 2)]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    r.finish_all();
    assert_eq!(r.host.rd32(A), 2);
    // The history names the label's batch as the writer of the value: ordered on it, as before, with nothing unproven.
    assert_eq!(r.spine.wait_mem(c, eq_req(A, 2), None), WaitEnd::Ordered);
    assert_eq!(r.stats(c).t_word_unproven, 0);
}

#[test]
fn submit_immediate_label_proves_its_value_after_an_older_refusal() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs(CS0));
    let book = with_book(&r);
    book.note(A, A + 8, r.spine.next_rseq(), c);
    r.spine.write_words(g, vec![(A, 2), (A + 4, 3)], Some((A, 0x3_0000_0002, true))).unwrap();
    let wide = WaitReq { wide: true, reference: 0x3_0000_0002, mask: u64::MAX, ..eq_req(A, 2) };
    assert_eq!(r.spine.wait_mem(c, wide, None), WaitEnd::Met { polled: false });
    assert_eq!(r.spine.wait_mem(c, eq_req(A + 4, 3), None), WaitEnd::Met { polled: false });
}

#[test]
fn submit_history_cannot_prove_a_word_if_a_newer_writer_was_refused() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs(CS0));
    let book = with_book(&r);
    r.spine.release(g, vec![label(A, 2)]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    r.finish_all();
    let req = eq_req(A, 2);
    assert_eq!(r.spine.wait_mem(c, req, None), WaitEnd::Ordered);
    book.note(A, A + 4, r.spine.next_rseq(), g);
    assert_eq!(r.spine.wait_mem(c, req, None), WaitEnd::Timeout(name::WAIT_WORD_UNPROVEN));
    assert_eq!(r.spine.met_after_read(c, &req, true, false), Some(WaitEnd::Timeout(name::WAIT_WORD_UNPROVEN)));
    assert_eq!(r.stats(c).t_word_unproven, 2);
}

#[test]
fn submit_a_word_that_meets_but_has_a_newer_refused_note_is_unproven_and_the_queue_goes_on_ordered() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs(CS0));
    let book = with_book(&r);
    // A native write at once (no batch): the history holds it, recorded before the note.
    r.spine.write_words(g, vec![(A, 2)], Some((A, 2, false))).unwrap();
    r.host.wr32(A, 2);
    r.spine.open_cmd(c).unwrap();
    book.note(A, A + 4, r.spine.next_rseq(), c);
    assert_eq!(r.spine.wait_mem(g, eq_req(A, 2), None), WaitEnd::Timeout(name::WAIT_WORD_UNPROVEN));
    assert_eq!(r.stats(g).t_word_unproven, 1);
    assert_eq!(r.stats(g).met_now, 0);
    assert_eq!(r.spine.q(g).open.waits[c], 1);
}

/// Waits for `began` (the wait has parked its reader), then a little more so the wait's first scans have run.
fn wait_began(began: &AtomicBool) {
    let t = Instant::now();
    while !began.load(Ordering::SeqCst) && t.elapsed() < Duration::from_secs(10) {
        std::thread::yield_now();
    }
    assert!(began.load(Ordering::SeqCst), "the wait never began");
    std::thread::sleep(Duration::from_millis(30));
}

fn end_within(h: JoinHandle<WaitEnd>, limit: Duration) -> WaitEnd {
    let t = Instant::now();
    while !h.is_finished() && t.elapsed() < limit {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(h.is_finished(), "the wait did not end within {limit:?}");
    h.join().unwrap()
}

#[test]
fn submit_an_unknown_writer_alone_polls_through_two_flips_then_ends_by_name_and_orders_after_its_queue() {
    // n20n5 (R10): an unknown writer is per queue, not per word. It does not end a wait on its own; two flips do.
    let r = Rig::new();
    let (g, c, f) = (r.gfx(), r.cs(CS0), r.cs(CS0 + 1));
    let book = with_book(&r);
    r.spine.write_words(g, vec![(A, 1)], Some((A, 1, false))).unwrap();
    r.spine.open_cmd(c).unwrap();
    book.raise(c, r.spine.next_rseq());
    let (s, began) = (r.spine.clone(), flag());
    let waiter = std::thread::spawn(move || s.wait_mem(g, eq_req(A, 2), Some(began)));
    wait_began(began);
    // No flip: it polls. The writer's queue was asked to submit what it holds.
    assert!(!waiter.is_finished(), "an unknown writer alone ended the wait with no flip");
    assert!(r.spine.request[c].load(Ordering::Acquire));
    // One flip: still polling.
    r.spine.at_flip(f).unwrap();
    std::thread::sleep(Duration::from_millis(40));
    assert!(!waiter.is_finished(), "ended after one flip");
    // The second flip ends it, by name, and later work waits for the unknown writer's queue as before.
    r.spine.at_flip(f).unwrap();
    assert_eq!(end_within(waiter, Duration::from_secs(10)), WaitEnd::Timeout(name::WAIT_WRITER_UNKNOWN));
    assert_eq!(r.stats(g).t_writer_unknown, 1);
    assert_eq!(r.spine.q(g).open.waits[c], 1);
    // The note stays across the flip: a later wait on another word starts its own count and ends the same way.
    book.flip();
    let (s, began) = (r.spine.clone(), flag());
    let waiter = std::thread::spawn(move || s.wait_mem(g, eq_req(B, 4), Some(began)));
    wait_began(began);
    assert!(!waiter.is_finished(), "a new wait inherited the old wait's flips");
    r.spine.at_flip(f).unwrap();
    r.spine.at_flip(f).unwrap();
    assert_eq!(end_within(waiter, Duration::from_secs(10)), WaitEnd::Timeout(name::WAIT_WRITER_UNKNOWN));
    // A native write of the word after the note proves it: nothing is unknown any more.
    r.spine.write_words(g, vec![(A, 2)], Some((A, 2, false))).unwrap();
    assert!(matches!(r.spine.wait_mem(g, eq_req(A, 2), None), WaitEnd::Ordered | WaitEnd::Met { .. }));
}

#[test]
fn submit_an_unknown_writer_wait_ends_at_once_when_the_word_is_written_before_the_flips_pass() {
    // The poll still sees the word: a CPU write that meets the compare ends the wait with no flip, named unproven.
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs(CS0));
    let book = with_book(&r);
    r.spine.write_words(g, vec![(A, 1)], Some((A, 1, false))).unwrap();
    r.spine.open_cmd(c).unwrap();
    book.raise(c, r.spine.next_rseq());
    let (s, began) = (r.spine.clone(), flag());
    let waiter = std::thread::spawn(move || s.wait_mem(g, eq_req(A, 2), Some(began)));
    wait_began(began);
    assert!(!waiter.is_finished());
    r.host.wr32(A, 2);
    assert_eq!(end_within(waiter, Duration::from_secs(10)), WaitEnd::Timeout(name::WAIT_WORD_UNPROVEN));
    assert_eq!(r.stats(g).t_writer_unknown, 0);
    assert_eq!(r.stats(g).t_word_unproven, 1);
}

#[test]
fn submit_a_refused_writer_still_ends_the_wait_with_no_flips_even_with_an_unknown_writer_raised() {
    // Must change nothing: a refused writer that covers the word ends the wait at once, whatever else is raised.
    let r = Rig::new();
    let (g, c, d) = (r.gfx(), r.cs(CS0), r.cs(CS0 + 1));
    let book = with_book(&r);
    r.spine.release(g, vec![label(A, 1)]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    r.finish_all();
    r.spine.open_cmd(c).unwrap();
    r.spine.open_cmd(d).unwrap();
    book.note(A, A + 4, r.spine.next_rseq(), c);
    book.raise(d, r.spine.next_rseq());
    let t = Instant::now();
    assert_eq!(r.spine.wait_mem(g, eq_req(A, 2), None), WaitEnd::Timeout(name::WAIT_WRITER_REFUSED));
    assert!(t.elapsed() < Duration::from_millis(100));
    assert_eq!(r.stats(g).t_writer_refused, 1);
    assert_eq!(r.stats(g).t_writer_unknown, 0);
}

#[test]
fn submit_the_flip_count_moves_only_at_a_flip_and_the_wait_row_is_due_at_500_ms() {
    let r = Rig::new();
    let (g, c) = (r.gfx(), r.cs(CS0));
    assert_eq!(r.spine.flips.load(Ordering::Acquire), 0);
    // Submitting work and finishing it is not a flip.
    r.spine.release(g, vec![label(A, 1)]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    r.finish_all();
    r.spine.flush(c).unwrap();
    assert_eq!(r.spine.flips.load(Ordering::Acquire), 0);
    r.spine.at_flip(g).unwrap();
    r.spine.at_flip(c).unwrap();
    assert_eq!(r.spine.flips.load(Ordering::Acquire), 2);
    assert_eq!(Cfg::default().report, Duration::from_millis(500));
}

// ---------------------------------------------------------------------------------------------
// The pure rules
// ---------------------------------------------------------------------------------------------

#[test]
fn submit_resolve_decides_by_who_can_still_write_the_word_never_by_age() {
    let none = Facts::default();
    assert_eq!(waits::resolve(none), Resolve::Poll);
    let book = Book { refused: Some((10, 2)), unknown: [0, 0, 0, 12, 0, 0, 0, 0] };
    // Written at 5: both are newer. Written at 10: the note is not newer (the write came after it or with it). At 12: nothing is.
    assert_eq!(waits::newer(&book, 5), Newer { refused: Some(2), unknown: 1 << 3 });
    assert_eq!(waits::newer(&book, 10), Newer { refused: None, unknown: 1 << 3 });
    assert_eq!(waits::newer(&book, 12), Newer::default());
    assert!(!waits::newer(&Book::default(), 0).any());
    let newer = waits::newer(&book, 5);
    assert_eq!(waits::resolve(Facts { newer, ..none }), Resolve::Fail(name::WAIT_WRITER_REFUSED));
    assert_eq!(waits::resolve(Facts { newer: Newer { refused: None, ..newer }, ..none }), Resolve::Fail(name::WAIT_WRITER_UNKNOWN));
    // A pending native write is waited for even when the wait graph was built from an earlier snapshot.
    assert_eq!(waits::resolve(Facts { pending: true, newer, cycle: false }), Resolve::WaitPending);
    assert_eq!(waits::resolve(Facts { pending: true, newer, cycle: true }), Resolve::WaitPending);
    assert_eq!(waits::resolve(Facts { pending: false, newer: Newer::default(), cycle: true }), Resolve::Fail(name::WAIT_CYCLE));
}

#[test]
fn submit_never_meets_names_exactly_the_compares_no_masked_value_can_meet() {
    // Brute force over every 4-bit value, mask and reference: the rule and the compare agree.
    for func in 0..8u32 {
        for mask in 0..16u64 {
            for reference in 0..32u64 {
                let can = (0..16u64).any(|v| crate::gpu::native_frame::effects::compare(func, v & mask, reference & mask));
                let named = waits::never_meets(func, true, mask, reference).is_some();
                assert_eq!(named, !can, "func {func} mask {mask:#x} ref {reference:#x}");
            }
        }
    }
    // A 32-bit wait narrows the mask: bits above 31 do not count.
    assert!(waits::never_meets(4, false, 0xFFFF_FFFF_0000_0000, 0).is_some());
    assert!(waits::never_meets(4, true, 0xFFFF_FFFF_0000_0000, 0).is_none());
}

#[test]
fn submit_stuck_waiters_are_a_cycle_only_when_every_writer_is_stuck_too() {
    let mut e: [Option<u8>; MAX_QUEUES] = [None; MAX_QUEUES];
    // 0 waits for 1's word, 1 waits for 0's.
    e[0] = Some(0b10);
    e[1] = Some(0b01);
    assert_eq!(waits::cycle_members(&e), 0b11);
    // A third reader that is not waiting could still write for 0: no cycle.
    e[0] = Some(0b110);
    assert_eq!(waits::cycle_members(&e), 0);
    // ... unless that reader is stuck as well, on the first two.
    e[2] = Some(0b011);
    assert_eq!(waits::cycle_members(&e), 0b111);
    // 2 still depends on 0, but nothing depends on 2. Only 0 and 1 belong to the cycle.
    e[0] = Some(0b010);
    e[2] = Some(0b001);
    assert_eq!(waits::cycle_members(&e), 0b011);
    // A reader waiting only on its own past writes is not a cycle.
    let mut s: [Option<u8>; MAX_QUEUES] = [None; MAX_QUEUES];
    s[0] = Some(0b01);
    assert_eq!(waits::cycle_members(&s), 0);
    // A chain that ends at a reader with no waiting writer is not stuck.
    let mut ch: [Option<u8>; MAX_QUEUES] = [None; MAX_QUEUES];
    ch[0] = Some(0b10);
    ch[1] = Some(0b100);
    assert_eq!(waits::cycle_members(&ch), 0);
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
    assert!(rows[3].contains("wait_cycle=1") && rows[3].ends_with(" timeouts=1 wait_writer_refused=0 wait_writer_unknown=0 wait_word_unproven=0 wait_compare_unsatisfiable=0"), "{}", rows[3]);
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
    // Other device tests can initialize the process-wide spine.
    if !crate::mem::test_state::isolated(concat!(module_path!(), "::submit_has_no_second_switch_and_is_reached_only_from_the_native_worker")) {
        return;
    }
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
    // The queue start picks its worker from the one selector: the native worker in the `if native {` arm, the old one only on the other arm.
    let gpu_mod = include_str!("../../mod.rs").replace("\r\n", "\n");
    let start = &gpu_mod[gpu_mod.find("let native = native_frame::selected();").unwrap()..];
    let start = &start[..start.find("\n}\n").unwrap()];
    assert!(start.contains("if native {") && start.contains(".spawn(move || native_frame::worker(q, &name)).expect(\"native GPU queue thread\");"));
    assert!(start.contains("} else {") && start.contains("Box::new(move || worker(q, &name))"), "the old worker only on the selector-off arm");
    // (The first `} else {` of the start is the thread name's own `if id == GFX`, before the spawn: the arm is the first one after the native worker.)
    let worker = start.find("native_frame::worker(q, &name)").unwrap();
    let arm = worker + start[worker..].find("} else {").unwrap();
    assert!(arm < start.find("Box::new(move || worker(q, &name))").unwrap(), "the old worker only on the arm after the native spawn");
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
    pkt(op::RELEASE_MEM, &[0x28 | (5 << 8), (data_sel << 29) | (int_sel << 24), lo(addr), hi(addr), lo(data), hi(data), ctx])
}

fn cat(parts: &[Vec<u32>]) -> Vec<u32> {
    parts.iter().flatten().copied().collect()
}

#[test]
fn submit_narrow_label_and_wait_at_the_end_of_the_mapping() {
    use crate::gpu::native_frame::name as packet_name;

    let rig = Rig::new();
    let mut r = RRig::on(&rig, "gpu-gfx", GFX);
    let last_word = r.next + 4092;
    r.host.set_limits(r.next + 4096, r.next + 4096);
    r.submit(&cat(&[
        release(last_word, 9, 1, 0, 0),
        wait_eq(last_word, 9),
    ]));
    assert_eq!(r.reader.skips.count(packet_name::RELEASE_MEM_OUTSIDE_MEMORY), 0);
    assert_eq!(r.reader.skips.count(packet_name::WAIT_LABEL_UNREADABLE), 0);
    assert!(r.reader.stops.is_empty(), "{:?}", r.reader.stops);
    assert_eq!(r.host.rd32(last_word), 0);
    rig.finish_all();
    assert_eq!(r.host.rd32(last_word), 9);
}

pub(crate) fn run_queue_ordering_fixture() {
    use crate::gpu::native_frame::{compute::{At, GuestRange}, issue::seam::Use};

    let r = Rig::new();
    let (graphics, compute) = (r.gfx(), r.cs(56));
    let s = &r.spine;
    let op = |slot, value, queue, seq| Operation {
        at: At { queue, seq, submit: 1, packet: 0 },
        batch: OrderBatch { timeline: Timeline::Queue(slot), value },
        recording: value,
        ordinal: 0,
    };
    let gpu = |op| Access::Gpu { op, usage: Use::Read };
    let cpu = Access::CpuRead { slot: Some(compute) };

    // The descriptor reader records before its producer is submitted.
    s.open_cmd(graphics).unwrap();
    let copy = op(graphics, 1, GFX, 14);
    let consumer = op(compute, 1, 56, 512);
    let next_on_graphics = op(graphics, 1, GFX, 15);
    assert_eq!(s.dependency(copy, gpu(next_on_graphics)), Ok(Dependency::Ready));
    assert_eq!(s.dependency(next_on_graphics, gpu(copy)), Err(Stop(waits::UNORDERED)));
    s.open_cmd(compute).unwrap();
    let copied_bytes = GuestRange { base: A, len: 720 };
    let disjoint = B;
    assert!(s.after_recorded(graphics, label(disjoint, 3)).unwrap());
    assert!(s.after_recorded(graphics, label(A + 256, 4)).unwrap());
    let always = WaitReq { func: 0, ..eq_req(A + 256, 5) };
    assert_eq!(s.wait_mem(compute, always, None), WaitEnd::Met { polled: false });
    assert_eq!(s.phase(copy.batch), Ok(Phase::Recorded));
    assert_eq!(s.dependency(copy, gpu(consumer)), Err(Stop(waits::UNORDERED)));
    assert_eq!(s.advance(copy.batch, gpu(consumer)), Ok(Dependency::Retry), "the consumer's earlier commands keep their original batch");
    let consumer = op(compute, 2, 56, 512);
    assert_eq!(s.dependency(copy, gpu(consumer)), Ok(Dependency::Submit(copy.batch)));
    assert_eq!(s.dependency(copy, cpu), Ok(Dependency::Submit(copy.batch)));
    assert_eq!(s.before_cpu_write(graphics, A, 256), Ok(()));
    assert!(s.gpu_read_cp_window(compute, A, A + 256, || None::<()>).is_ok());
    let blocked = s.gpu_read_cp_window(compute, A, A + 720, || None::<()>).unwrap_err();
    assert_eq!(blocked.extent(), (256, 4, 460));
    let wrong = GuestRange { len: 256, ..copied_bytes };
    assert_eq!(s.pending_word(cpu, wrong, blocked), Err(Stop(pending::GPU_READ_OF_PENDING_CP_EFFECT)));
    assert_eq!(s.pending_word(cpu, copied_bytes, blocked), Ok(Dependency::Submit(copy.batch)));
    s.open_cmd(compute).unwrap();
    s.release(compute, vec![label(A + 256, 9)]).unwrap();
    s.flush(compute).unwrap();
    assert_eq!(r.fake.submitted(), vec![(compute, vec![1])]);
    s.poll_request(graphics).unwrap();
    assert_eq!(s.phase(copy.batch), Ok(Phase::Submitted));
    assert_eq!(s.dependency(copy, gpu(consumer)), Ok(Dependency::Ready));
    assert!(r.fake.wait_items.lock().iter().any(|&(slot, value, waits)| slot == compute && value == 2 && waits[graphics] == 1));
    r.fake.complete(compute, 2);
    r.step();
    assert_eq!(r.host.rd32(A + 256), 0, "the consumer's CPU write cannot publish ahead of the producer");
    r.fake.complete(graphics, 1);
    r.step();
    assert_eq!(r.host.rd32(A + 256), 9);
    assert_eq!(r.host.rd32(disjoint), 3);
    assert_eq!(s.pending_word(cpu, copied_bytes, blocked), Ok(Dependency::Retry));
    assert!(s.gpu_read_cp_window(compute, A, A + 720, || None::<()>).is_ok());

    // Completed GPU work supplies no retroactive wait to an unrelated queue.
    let unrelated = r.cs(64);
    s.open_cmd(unrelated).unwrap();
    assert_eq!(s.dependency(copy, gpu(op(unrelated, 1, 64, 363))), Err(Stop(waits::UNORDERED)));
    assert_eq!(s.phase(OrderBatch { value: 12, ..copy.batch }), Err(Stop(waits::MISSING_BATCH)));

    // The order96 handoff was already covered by its recorded wait.
    s.open_cmd(graphics).unwrap();
    let handoff = op(graphics, 2, GFX, 2064);
    assert_eq!(s.gpu_wait(unrelated, graphics, 2), Ok(true));
    assert_eq!(s.dependency(handoff, gpu(op(unrelated, 2, 64, 363))), Ok(Dependency::Submit(handoff.batch)));
    s.poll_request(graphics).unwrap();
    assert_eq!(s.dependency(handoff, gpu(op(unrelated, 2, 64, 363))), Ok(Dependency::Ready));

    let next_graphics = s.open_value(graphics);
    let next_compute = s.open_value(compute);
    s.gpu_wait(graphics, compute, next_compute).unwrap();
    assert_eq!(s.gpu_wait(compute, graphics, next_graphics), Err(Stop(name::WAIT_CYCLE)));
    assert_eq!(s.q(compute).open.waits[graphics], 0);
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
fn submit_reader_wait_a_refused_writer_stands_for_is_skipped_by_name_and_the_walk_goes_on() {
    let rig = Rig::new();
    let book = with_book(&rig);
    book.note(A, A + 4, rig.spine.next_rseq(), 3);
    let mut r = RRig::on(&rig, "gpu-gfx", GFX);
    r.submit(&cat(&[wait_eq(A, 5), write_label(B, 7)]));
    assert_eq!(r.reader.skips.count(name::WAIT_WRITER_REFUSED), 1);
    assert_eq!(r.reader.counts.waits, 1);
    assert!(r.reader.stops.is_empty());
    assert_eq!(r.host.get(B), 7, "no GPU work is ahead of the second label: written at once");
}

#[test]
fn submit_reader_wait_with_a_memory_space_or_operation_it_does_not_know_is_named() {
    use crate::gpu::native_frame::name;
    let rig = Rig::new();
    let mut r = RRig::on(&rig, "gpu-gfx", GFX);
    // Space 2 and 3 are refused at once (not read as a register).
    rig.host.wr32(A, 5);
    let ctl = |c: u32| pkt(op::WAIT_REG_MEM, &[c, lo(A), hi(A), 5, 0xFFFF_FFFF, 10]);
    r.submit(&cat(&[ctl((2 << 4) | 3), ctl((3 << 4) | 3)]));
    assert_eq!(r.reader.skips.count(name::WAIT_SPACE_UNKNOWN), 2);
    assert!(r.reader.stops.is_empty());
}

/// WAIT_REG_MEM control word, one value of each field (PM4: operation bits 7:6, engine bits 9:8). Operation 0 and 3 and engine
/// 0 (and 1 in the graphics ring) are plain memory waits and carry no note; operation 1 and 2 and the engine values no
/// engine defines are refused by name and the wait is not run (the word below never meets, so a wait that ran would
/// stop on the budget and note a timeout).
#[test]
fn submit_reader_wait_operation_and_engine_fields_are_decoded_per_pm4() {
    use crate::gpu::native_frame::name;
    let rig = Rig::new();
    let mut r = RRig::on(&rig, "gpu-gfx", GFX);
    rig.host.wr32(A, 5);
    let mem = |c: u32, reference: u32| pkt(op::WAIT_REG_MEM, &[(1 << 4) | 3 | c, lo(A), hi(A), reference, 0xFFFF_FFFF, 10]);
    let wide = |c: u32| pkt(op::WAIT_REG_MEM64, &[(1 << 4) | 3 | c, lo(A), hi(A), 5, 0, 0xFFFF_FFFF, 0, 10]);
    // Plain: operation 0, operation 3 (wait_mem_preemptable), the prefetch parser engine in the graphics ring, both widths.
    r.submit(&cat(&[mem(0, 5), mem(3 << 6, 5), mem(1 << 8, 5), mem(3 << 6 | 1 << 8, 5), wide(0), wide(3 << 6), wide(1 << 8)]));
    let none = [name::WAIT_SPACE_UNKNOWN, name::WAIT_OP_WRITE_REG_MEMORY_SPACE, name::WAIT_OP_WRITE_REG_NOT_PFP_MEC, name::WAIT_OP_COND_NOT_ME, name::WAIT_OP_COND_AS_WAIT, name::WAIT_OP_WRITE_REG_AS_WRITE_WAIT, name::WAIT_ENGINE_UNKNOWN, name::WAIT_REG_UNMATCHED];
    for n in none {
        assert_eq!(r.reader.skips.count(n), 0, "{n}");
    }
    assert_eq!(r.reader.counts.waits, 7);
    // Refused by name: operation 1 (the memory-space form, both widths; the register form on the micro engine, which PAL does not give operation 1),
    // engine 2 and 3. The reference 6 does not meet the word, so a refused wait that ran would be a timeout or a no-writer note instead.
    r.submit(&cat(&[mem(1 << 6, 6), pkt(op::WAIT_REG_MEM, &[3 | (1 << 6), 0x204, 0, 6, 0xFFFF_FFFF, 10]), wide(1 << 6)]));
    assert_eq!(r.reader.skips.count(name::WAIT_OP_WRITE_REG_MEMORY_SPACE), 2);
    assert_eq!(r.reader.skips.count(name::WAIT_OP_WRITE_REG_NOT_PFP_MEC), 1);
    // Operation 2 on the micro engine is the operation 0 wait (reference 5 meets the word).
    r.submit(&cat(&[mem(2 << 6, 5), wide(2 << 6)]));
    assert_eq!(r.reader.skips.count(name::WAIT_OP_COND_AS_WAIT), 2);
    assert_eq!(r.reader.skips.count(name::WAIT_OP_COND_NOT_ME), 0);
    r.submit(&cat(&[mem(2 << 8, 6), mem(3 << 8, 6), wide(2 << 8)]));
    assert_eq!(r.reader.skips.count(name::WAIT_ENGINE_UNKNOWN), 3);
    assert_eq!(r.reader.skips.count(name::WAIT_TIMEOUT), 0);
    assert_eq!(r.reader.skips.count(name::WAIT_WORD_NO_WRITER), 0);
    assert!(r.reader.stops.is_empty());
}

/// The compute engine's WAIT_REG_MEM has bits 9:8 reserved: the prefetch parser engine value is defined for the graphics ring
/// only, so it is named on a compute queue; operation 0 and 3 are plain there.
#[test]
fn submit_reader_wait_engine_prefetch_parser_is_named_on_a_compute_queue() {
    use crate::gpu::native_frame::name;
    let rig = Rig::new();
    let mut r = RRig::on(&rig, "gpu-acb0x99", 0x99);
    assert!(r.reader.compute);
    rig.host.wr32(A, 5);
    let mem = |c: u32| pkt(op::WAIT_REG_MEM, &[(1 << 4) | 3 | c, lo(A), hi(A), 5, 0xFFFF_FFFF, 10]);
    r.submit(&cat(&[mem(0), mem(3 << 6), mem(1 << 8)]));
    assert_eq!(r.reader.skips.count(name::WAIT_ENGINE_UNKNOWN), 1);
    assert_eq!(r.reader.skips.count(name::WAIT_OP_WRITE_REG_MEMORY_SPACE) + r.reader.skips.count(name::WAIT_OP_COND_NOT_ME), 0);
    assert!(r.reader.stops.is_empty());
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

// ---------------------------------------------------------------------------------------------
// Coverage round R12: flip readiness, COPY_DATA and DMA_DATA timing, GPU clock stamps (made-up packet and submission orders; a live boot proves them)
// ---------------------------------------------------------------------------------------------

fn flip_packet() -> Vec<u32> {
    private(pop::FLIP, &[1, 0, 0, 0, 0])
}

/// Row fix-42 (flip readiness): a FLIP behind work of its queue that is not done is queued at the port and committed (shown, reported to the title)
/// only when that work is done; the tickets commit in flip order.
#[test]
fn r12_a_flip_behind_pending_work_is_committed_only_when_that_work_is_done() {
    let rig = Rig::new();
    rig.host.set_reserve_flips(true);
    let mut w = RRig::on(&rig, "gpu-gfx", GFX);
    w.submit(&cat(&[release(A, 5, 1, 1, 2), flip_packet(), release(B, 6, 1, 1, 3), flip_packet()]));
    assert!(w.reader.stops.is_empty(), "{:?}", w.reader.stops);
    assert_eq!(*rig.host.reserved.lock(), vec![1, 2], "both flips are queued at the port at once");
    assert!(rig.host.committed.lock().is_empty(), "no batch is done: neither flip is shown");
    assert_eq!(rig.host.flip_log.lock().len(), 2);
    // The first batch done: the first flip is shown, the second is not.
    rig.fake.complete(0, 1);
    rig.step();
    assert_eq!(*rig.host.committed.lock(), vec![1]);
    rig.finish_all();
    rig.finish_all();
    assert_eq!(*rig.host.committed.lock(), vec![1, 2]);
    assert_eq!(rig.host.get(A), 5);
}

/// Row fix-42, the case that must change nothing: a FLIP with no work of its queue pending is queued ready at once, as before (no ticket, no effect).
#[test]
fn r12_a_flip_with_nothing_pending_is_ready_at_once() {
    let rig = Rig::new();
    rig.host.set_reserve_flips(true);
    let mut w = RRig::on(&rig, "gpu-gfx", GFX);
    w.submit(&flip_packet());
    assert!(rig.host.reserved.lock().is_empty());
    assert!(rig.host.committed.lock().is_empty());
    assert_eq!(rig.host.flip_log.lock().len(), 1);
}

/// Row fix-58 (the two clocks), in the one place the engine ties them: the game-visible flip (status, buffer busy) commits at the completion of the
/// batch the flip's own picture copy rides in (`before_flip`'s ticket is recorded in that batch), so the present and the title see the flip together.
/// A full flip queue still drains: the reader flushes before it blocks, and the commit of earlier flips frees the slots.
#[test]
fn r12_a_full_flip_queue_blocks_the_reader_until_the_batches_commit() {
    let rig = Rig::new();
    rig.host.set_reserve_flips(true);
    let mut w = RRig::on(&rig, "gpu-gfx", GFX);
    rig.host.set_wait_budget(Duration::from_secs(20));
    rig.host.fail_flips(&[crate::gpu::native_frame::effects::ERR_FLIP_QUEUE_FULL]);
    let _pump = Pump::start(&rig);
    w.submit(&cat(&[release(A, 5, 1, 0, 0), flip_packet()]));
    assert!(w.reader.stops.is_empty(), "{:?}", w.reader.stops);
    assert_eq!(w.reader.counts.flips, 1);
    assert_eq!(w.reader.skips.count(crate::gpu::native_frame::name::FLIP_QUEUE_FULL_TIMEOUT), 0);
    drop(_pump);
    rig.finish_all();
    assert_eq!(*rig.host.committed.lock(), vec![1]);
}

/// Row fix-26 (COPY_DATA timing): a COPY_DATA word to an address an earlier RELEASE_MEM label of the queue has not written yet lands behind that
/// label, not ahead of it: the later write is the final one.
#[test]
fn r12_a_copy_data_word_lands_behind_the_pending_label_of_its_address() {
    let rig = Rig::with_cfg(Cfg { gpu_stall: Duration::ZERO, ..quick() });
    let mut w = RRig::on(&rig, "gpu-gfx", GFX);
    w.submit(&cat(&[release(A, 5, 1, 0, 0), pkt(op::COPY_DATA, &[5 | (5 << 8), 7, 0, lo(A), hi(A)])]));
    assert!(w.reader.stops.is_empty(), "{:?}", w.reader.stops);
    assert_eq!(rig.host.get(A), 0, "neither the label nor the copied word has published");
    rig.finish_all();
    rig.finish_all();
    assert_eq!(rig.host.get(A), 7, "the copy comes after the label in the stream, so it is the last write");
    // With nothing pending the word is written at once (as before).
    let rig = Rig::new();
    let mut w = RRig::on(&rig, "gpu-gfx", GFX);
    w.submit(&pkt(op::COPY_DATA, &[5 | (5 << 8), 9, 0, lo(B), hi(B)]));
    assert_eq!(rig.host.get(B), 9);
}

/// Row fix-26 (DMA_DATA timing): a DMA fill over an address a pending label will write waits for that label to publish and then writes: final value
/// is the fill's, and a fill nothing pending overlaps does not wait.
#[test]
fn r12_a_dma_fill_over_a_pending_label_is_written_after_it() {
    let rig = Rig::new();
    let _pump = Pump::start(&rig);
    let mut w = RRig::on(&rig, "gpu-gfx", GFX);
    w.submit(&cat(&[release(A, 5, 1, 0, 0), pkt(op::DMA_DATA, &[2 << 29, 7, 0, lo(A), hi(A), 4]), pkt(op::DMA_DATA, &[2 << 29, 8, 0, lo(B), hi(B), 4])]));
    assert!(w.reader.stops.is_empty(), "{:?}", w.reader.stops);
    drop(_pump);
    rig.finish_all();
    assert_eq!(rig.host.get(A), 7);
    assert_eq!(rig.host.get(B), 8);
}

/// Row fix-23 (GPU clock stamps): RELEASE_MEM data_sel 3 is a device timestamp (`gamestamp`); a reader with no live device stream names it
/// and writes no made-up value, before or after the batch is done. (The order and the unit: `gamestamp` tests.)
#[test]
fn r12_a_clock_stamp_is_written_at_completion_and_never_goes_backwards() {
    let rig = Rig::new();
    let mut w = RRig::on(&rig, "gpu-gfx", GFX);
    w.submit(&cat(&[release(A, 0, 3, 0, 0), release(B, 0, 3, 0, 0)]));
    assert_eq!((rig.host.rd64(A), rig.host.rd64(B)), (0, 0), "no stamp before its batch is done");
    rig.finish_all();
    rig.finish_all();
    assert_eq!((rig.host.rd64(A), rig.host.rd64(B)), (0, 0), "no made-up stamp after it either");
    assert_eq!(w.reader.skips.count(crate::gpu::native_frame::gamestamp::name::NOT_MEASURED), 2, "each stamp is named");
    // The system clock counter (data_sel 4) is the same stamp: named the same way when unmeasured, never its own refusal, counted under its labels.
    let rig = Rig::new();
    let mut w = RRig::on(&rig, "gpu-gfx", GFX);
    w.submit(&release(A, 0, 4, 0, 0));
    rig.finish_all();
    assert_eq!(rig.host.rd64(A), 0);
    assert_eq!(w.reader.skips.count(crate::gpu::native_frame::gamestamp::name::NOT_MEASURED), 1);
    assert_eq!(w.reader.skips.count("release_mem_system_clock_unproven"), 0);
    let c = &w.reader.counts;
    assert_eq!((c.timestamps, c.gpu_clock_refclk_100mhz, c.release_mem_system_clock_as_device_stamp), (1, 1, 1));
}

// ---------------------------------------------------------------------------------------------
// Game GPU stamps (`gamestamp`): the reader's routing to the device stream
// ---------------------------------------------------------------------------------------------

/// A live engine that books every stamp the reader asks for (the device side is `gamestamp`'s own tests) and records nothing else.
#[derive(Default)]
struct StampLive {
    calls: Mutex<Vec<bool>>,
}

impl crate::gpu::native_frame::effects::LiveCp for StampLive {
    fn recording(&self) -> bool {
        false
    }
    fn stream_words(&self, _at: crate::gpu::native_frame::compute::At, _w: &[(u64, u32)], _l: Option<(u64, u64, bool)>) -> Result<crate::gpu::native_frame::effects::StreamWords, Stop> {
        Ok(crate::gpu::native_frame::effects::StreamWords { recorded: 0, batch: None, refused: Some("stamp_live_records_no_words") })
    }
    fn cpu_words(&self, _at: crate::gpu::native_frame::compute::At, _w: &[(u64, u32)], _batch: u64, _stream: bool) -> Result<(), &'static str> {
        Ok(())
    }
    fn copy(&self, _at: crate::gpu::native_frame::compute::At, _d: u64, _s: u64, _n: u64) -> Result<(), &'static str> {
        Err("stamp_live_records_no_copy")
    }
    fn fill(&self, _at: crate::gpu::native_frame::compute::At, _d: u64, _v: u32, _n: u64) -> Result<(), &'static str> {
        Err("stamp_live_records_no_fill")
    }
    fn stamp(&self, top: bool) -> Result<u64, &'static str> {
        let mut c = self.calls.lock();
        c.push(top);
        // (A booking no device book holds: block BLOCKS - 1 of slot 7, never used by the device test that may share the process.)
        Ok(crate::gpu::native_frame::gamestamp::pack(7, crate::gpu::native_frame::gamestamp::BLOCKS - 1, c.len() as u32 - 1))
    }
}

/// RELEASE_MEM data_sel 3 asks the queue's device stream for one stamp after all earlier work and books it; nothing is written when the
/// packet is read. Must change nothing: data_sel 1 and 2 labels are written with the same values and counts and never ask for a stamp, and
/// data_sel 4 is the same stamp as 3 (after all earlier work, booked in packet order from the one device book), counted under the system clock label.
#[test]
fn gamestamp_release_mem_routes_to_the_device_stream() {
    let rig = Rig::new();
    let live = Arc::new(StampLive::default());
    let mut w = RRig::on(&rig, "gpu-gfx", GFX);
    w.reader.live = Some(live.clone());
    w.submit(&cat(&[release(A, 0x11, 1, 0, 0), release(A + 8, 0x1_0000_0022, 2, 0, 0), release(B, 0, 3, 2, 6), release(B + 8, 0, 4, 0, 0)]));
    assert_eq!(*live.calls.lock(), vec![false, false], "data_sel 3 and 4 each ask for a stamp, after all earlier work");
    assert_eq!((rig.host.rd64(B), rig.host.rd64(B + 8)), (0, 0), "nothing is written when the packet is read");
    assert_eq!(w.reader.skips.count(crate::gpu::native_frame::gamestamp::name::NOT_MEASURED), 0);
    assert!(w.reader.skips.is_empty(), "no refusal for the system clock form");
    assert!(w.reader.stops.is_empty(), "{:?}", w.reader.stops);
    rig.finish_all();
    rig.finish_all();
    assert_eq!(rig.host.get(A), 0x11);
    assert_eq!(rig.host.rd64(A + 8), 0x1_0000_0022);
    assert_eq!((w.reader.counts.labels, w.reader.counts.timestamps, w.reader.counts.eop_interrupts), (2, 2, 1));
    let c = &w.reader.counts;
    assert_eq!((c.gpu_clock_refclk_100mhz, c.release_mem_system_clock_as_device_stamp, c.copy_data_system_clock_as_device_stamp), (2, 1, 0));
    assert_eq!(rig.host.eops.load(Ordering::Relaxed), 1, "the stamp's interrupt is sent");
    assert_eq!(rig.host.last_eop_ctx.load(Ordering::Relaxed), 6);
}

/// COPY_DATA source 9 and 10 (the system clock count) to memory ask for a top-of-pipe stamp and books it behind the queue's work without closing a batch; to a register it
/// is named and asks for nothing.
#[test]
fn gamestamp_copy_data_source_9_is_a_top_of_pipe_stamp() {
    let rig = Rig::new();
    let live = Arc::new(StampLive::default());
    let mut w = RRig::on(&rig, "gpu-gfx", GFX);
    w.reader.live = Some(live.clone());
    let copy = |c: u32, dst: u64| pkt(op::COPY_DATA, &[c, 0, 0, lo(dst), hi(dst)]);
    // Must change nothing: sources 4, 6, 7 and 8 (no value proven) are still named and ask for nothing.
    w.submit(&cat(&[
        release(A, 5, 1, 0, 0),
        copy(9 | (5 << 8) | (1 << 16), X),
        copy(9 | (2 << 8), Y),
        copy(9, 0x3000),
        copy(10 | (5 << 8) | (1 << 16), X + 16),
        copy(10 | (2 << 8), Y + 16),
        copy(10, 0x3000),
        copy(4 | (5 << 8), Y + 0x100),
        copy(6 | (5 << 8), Y + 0x100),
        copy(7 | (5 << 8), Y + 0x100),
        copy(8 | (5 << 8), Y + 0x100),
    ]));
    assert_eq!(*live.calls.lock(), vec![true; 4], "four memory destinations (sources 9 and 10), each a top-of-pipe stamp");
    assert_eq!(w.reader.skips.count(crate::gpu::native_frame::gamestamp::name::TO_REGISTER), 2);
    assert_eq!(w.reader.skips.count(crate::gpu::native_frame::name::COPY_DATA_SRC_UNSUPPORTED), 4);
    let c = &w.reader.counts;
    assert_eq!((c.gpu_clock_refclk_100mhz, c.copy_data_system_clock_as_device_stamp, c.release_mem_system_clock_as_device_stamp), (4, 2, 0));
    assert_eq!(w.reader.skips.count(crate::gpu::native_frame::gamestamp::name::NOT_MEASURED), 0);
    assert!(w.reader.stops.is_empty(), "{:?}", w.reader.stops);
    rig.finish_all();
    rig.finish_all();
    assert_eq!(rig.host.get(A), 5);
    assert_eq!((rig.host.rd64(X), rig.host.get(Y)), (0, 0), "no device value in this rig: not written");
}

#[test]
fn submit_device_lost_reports_to_hostlife() {
    // A lost device is reported (the host ends the run once: `hostlife`); the other counts of reports in a test build only grow.
    let before = crate::gpu::native_frame::hostlife::test_reports();
    let r = Rig::new();
    let g = r.gfx();
    r.spine.release(g, vec![label(A, 1)]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    r.fake.lost.store(true, Ordering::SeqCst);
    r.step();
    assert_eq!(r.spine.fatal(), Some(name::STOP_DEVICE_LOST));
    assert!(crate::gpu::native_frame::hostlife::test_reports() > before, "the device loss reached hostlife");
}

#[test]
fn submit_rejected_prefix_reports_api_slot_and_prior_progress() {
    let cases = [
        ("end_cmd", "vkEndCommandBuffer", Some(4), "ERROR_DEVICE_LOST", name::STOP_DEVICE_LOST),
        ("submit", "vkQueueSubmit2", None, "ERROR_DEVICE_LOST", name::STOP_DEVICE_LOST),
        ("submit_refused", "vkQueueSubmit2", None, "ERROR_OUT_OF_DEVICE_MEMORY", name::STOP_SUBMIT_FAILED),
    ];
    for (injected, api, item, result, stop) in cases {
        let r = Rig::new();
        let slot = r.cs(CS0);
        r.spine.release(slot, vec![label(A, 1)]).unwrap();
        r.spine.flush(slot).unwrap();
        r.fake.complete(slot, 1);
        r.step();
        r.spine.release(slot, vec![label(A, 2)]).unwrap();
        r.spine.flush(slot).unwrap();
        r.step();
        assert_eq!((r.spine.submitted_through(slot), r.spine.done_value(slot)), (2, 1));
        assert!(r.spine.failure_line.get().is_none());
        assert_eq!(r.host.get(A), 1);
        for value in 3..=4 {
            r.spine.open_cmd(slot).unwrap();
            assert_eq!(r.spine.release(slot, vec![label(B, value)]), Ok(value));
        }

        *r.fake.lose_at.lock() = injected;
        assert_eq!(r.spine.flush(slot), Err(Stop(stop)));
        assert_eq!(r.spine.fatal(), Some(stop));
        assert_eq!((r.spine.submitted_through(slot), r.spine.done_value(slot)), (2, 1));
        assert_eq!(r.fake.submitted(), vec![(slot, vec![1]), (slot, vec![2])]);
        assert_eq!(r.host.get(B), 0);
        assert_eq!(r.spine.q(slot).closed.iter().map(|b| b.value).collect::<Vec<_>>(), [3, 4]);

        let line = r.spine.failure_line.get().unwrap();
        assert!(line.starts_with(&format!("native_frame submit: {api}:")), "{line}");
        let prefix = format!("slot={slot} timeline=game first_attempted=3 last_attempted=4 prior_accepted=2 prior_done=1");
        assert!(line.contains(&prefix), "{line}");
        assert!(line.contains(&format!("result={result}")), "{line}");
        if let Some(item) = item {
            assert!(line.contains(&format!(" item={item}")), "{line}");
        } else {
            assert!(!line.contains(" item="), "{line}");
        }
        assert!(line.ends_with(&format!("NFRAME STOP name={stop}")), "{line}");
        assert_eq!(r.spine.flush(slot), Err(Stop(stop)));
    }
}

#[test]
fn submit_allocate_and_begin_refusals_name_the_current_batch() {
    for (injected, api) in [("alloc_cmd", "vkAllocateCommandBuffers"), ("begin_cmd", "vkBeginCommandBuffer")] {
        let r = Rig::new();
        let slot = r.gfx();
        *r.fake.lose_at.lock() = injected;
        assert_eq!(r.spine.open_cmd(slot), Err(Stop(name::STOP_DEVICE_LOST)));
        let line = r.spine.failure_line.get().unwrap();
        assert!(line.starts_with(&format!("native_frame submit: {api}:")), "{line}");
        assert!(line.contains("slot=0 timeline=game first_attempted=1 last_attempted=1 prior_accepted=0 prior_done=0 item=1"), "{line}");
        assert!(r.fake.submitted().is_empty());
    }
}

#[test]
fn submit_device_lost_at_the_submit_call_reaches_hostlife() {
    // vkQueueSubmit2 returns DEVICE_LOST (submit/device.rs `map`): the spine's fail path reports it to hostlife and the session stops by name.
    let before = crate::gpu::native_frame::hostlife::test_reports();
    let r = Rig::new();
    let g = r.gfx();
    r.spine.release(g, vec![label(A, 1)]).unwrap();
    *r.fake.lose_at.lock() = "submit";
    let _ = r.spine.end_submission(g, 1, true);
    r.step();
    assert_eq!(r.spine.fatal(), Some(name::STOP_DEVICE_LOST));
    assert!(crate::gpu::native_frame::hostlife::test_reports() > before, "the submit's device loss reached hostlife");
}

#[test]
fn submit_device_lost_at_begin_cmd_reaches_hostlife() {
    let before = crate::gpu::native_frame::hostlife::test_reports();
    let r = Rig::new();
    let g = r.gfx();
    *r.fake.lose_at.lock() = "begin_cmd";
    assert_eq!(r.spine.open_cmd(g), Err(Stop(name::STOP_DEVICE_LOST)));
    assert_eq!(r.spine.fatal(), Some(name::STOP_DEVICE_LOST));
    assert!(crate::gpu::native_frame::hostlife::test_reports() > before, "begin_cmd's device loss reached hostlife");
}

#[test]
fn submit_device_lost_at_wait_any_reaches_hostlife() {
    // The completion thread's wait (vkWaitSemaphores) returns DEVICE_LOST: the same fail path.
    let before = crate::gpu::native_frame::hostlife::test_reports();
    let r = Rig::new();
    let g = r.gfx();
    r.spine.release(g, vec![label(A, 1)]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    *r.fake.lose_at.lock() = "wait_any";
    // The completion thread's own loop (`run`) calls wait_any; it ends at the fatal error.
    let h = std::thread::spawn({
        let spine = r.spine.clone();
        move || spine.run()
    });
    h.join().unwrap();
    assert_eq!(r.spine.fatal(), Some(name::STOP_DEVICE_LOST));
    assert!(crate::gpu::native_frame::hostlife::test_reports() > before, "wait_any's device loss reached hostlife");
}

#[test]
fn submit_working_device_never_reports_to_hostlife() {
    // Must change nothing: no device loss, no fatal stop (the report counter only counts calls in this test's own window of a quiet spine: it is read around work that cannot call it).
    let r = Rig::new();
    let g = r.gfx();
    r.spine.release(g, vec![label(A, 1)]).unwrap();
    r.spine.end_submission(g, 1, true).unwrap();
    r.finish_all();
    assert_eq!(r.spine.fatal(), None);
    assert!(r.spine.failure_line.get().is_none());
    assert_eq!((r.spine.submitted_through(g), r.spine.done_value(g)), (1, 1));
    assert_eq!(r.host.get(A), 1);
}

/// The live engine's batch-begin hook runs once for every command buffer a batch gets, whoever opens it (the recorder's first command, or a
/// same-queue wait's barrier: `order_wait` calls `open_cmd`), with the new buffer and before anything is recorded in it; a second call into the
/// open batch does not run it. The game's GPU stamp blocks are per batch because of it (a block joined by a later batch was read already).
#[test]
fn submit_batch_begin_hook_runs_once_per_batch_whoever_opens_it() {
    let r = Rig::new();
    let g = r.gfx();
    let seen: Arc<Mutex<Vec<(usize, CmdId, u64)>>> = Arc::new(Mutex::new(Vec::new()));
    let s = seen.clone();
    r.spine.set_batch_begin(Box::new(move |slot, cmd, value| s.lock().push((slot, cmd, value))));
    let v1 = r.spine.open_value(g);
    let c1 = r.spine.open_cmd(g).unwrap();
    assert_eq!(r.spine.open_cmd(g), Ok(c1), "the open batch's second call does not begin a batch");
    assert_eq!(*seen.lock(), vec![(g, c1, v1)], "with the batch's timeline value");
    r.spine.release(g, vec![label(A, 1)]).unwrap();
    let v2 = r.spine.open_value(g);
    assert_ne!(v1, v2);
    let (c2, fresh) = r.spine.open_cmd_new(g).unwrap();
    assert!(fresh);
    assert_eq!(*seen.lock(), vec![(g, c1, v1), (g, c2, v2)], "the next batch's buffer begins a batch again");
}

/// A same-queue wait that opens a batch's command buffer (`order_wait`) runs the begin hook, once, with the batch's value; the begin barrier the
/// hook records has the wait barrier's scopes (`Backend::wait_barrier`), so that wait records none of its own in the batch it began. A later
/// wait inside the same batch (no begin) does record its barrier. Must change nothing without a hook: the wait's barrier is recorded (the
/// test `submit_wait_on_same_queue_records_one_barrier_without_a_split`).
#[test]
fn submit_a_wait_that_opens_the_batch_runs_the_begin_hook_and_needs_no_second_barrier() {
    let r = Rig::new();
    let g = r.gfx();
    let seen: Arc<Mutex<Vec<(usize, CmdId, u64)>>> = Arc::new(Mutex::new(Vec::new()));
    let s = seen.clone();
    r.spine.set_batch_begin(Box::new(move |slot, cmd, value| s.lock().push((slot, cmd, value))));
    r.spine.release(g, vec![label(X, 1)]).unwrap();
    r.spine.write_words(g, vec![(A, 1)], None).unwrap();
    let v1 = r.spine.open_value(g);
    assert_eq!(r.spine.wait_mem(g, eq_req(A, 1), None), WaitEnd::Ordered);
    let cmd = r.spine.open_cmd(g).unwrap();
    assert_eq!(*seen.lock(), vec![(g, cmd, v1)], "the wait began the batch: the hook ran once, with its value");
    assert!(r.fake.barriers.lock().is_empty(), "the begin barrier is the wait's barrier");
    r.spine.write_words(g, vec![(B, 2)], None).unwrap();
    assert_eq!(r.spine.wait_mem(g, eq_req(B, 2), None), WaitEnd::Ordered);
    assert_eq!(r.fake.barriers.lock().as_slice(), &[cmd], "a later wait in the same batch has no begin and records its barrier");
    assert_eq!(seen.lock().len(), 1);
}
