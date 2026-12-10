//! Tests of the shutdown rule: once the process is shutting down no vkQueueSubmit2 is made (`Spine::check`). A recording backend
//! and a host whose shutdown flag the test sets; with the flag off every call submits as before (the existing submit tests cover
//! the rest of that case).

use super::*;
use crate::gpu::GFX;
use crate::gpu::native_frame::effects::{FlipInfo, SparseHost};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Default)]
struct Rec {
    submits: Mutex<Vec<(usize, Vec<u64>)>>,
    top: [AtomicU64; MAX_QUEUES],
    next: AtomicU64,
}

impl Backend for Rec {
    fn reset_pool(&self, _slot: usize, _pool: usize) -> Result<(), BackendError> {
        Ok(())
    }
    fn begin_cmd(&self, _slot: usize, _pool: usize) -> Result<CmdId, BackendError> {
        Ok(self.next.fetch_add(1, Ordering::SeqCst) + 100)
    }
    fn wait_barrier(&self, _cmd: CmdId) {}
    fn submit(&self, slot: usize, items: &[SubmitItem]) -> Result<(), BackendError> {
        self.submits.lock().push((slot, items.iter().map(|i| i.value).collect()));
        for i in items {
            self.top[slot].fetch_max(i.value, Ordering::SeqCst);
        }
        Ok(())
    }
    fn value(&self, slot: usize) -> Result<u64, BackendError> {
        Ok(self.top[slot].load(Ordering::SeqCst))
    }
    fn wait_any(&self, _targets: &[(usize, u64)], _timeout: Duration) -> Result<(), BackendError> {
        std::thread::sleep(Duration::from_millis(1));
        Ok(())
    }
}

/// A sparse host with a shutdown flag.
struct ShutHost {
    inner: SparseHost,
    down: AtomicBool,
}

impl crate::gpu::native_frame::Host for ShutHost {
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
        self.inner.wr32(a, v)
    }
    fn wr64(&self, a: u64, v: u64) {
        self.inner.wr64(a, v)
    }
    fn copy(&self, d: u64, s: u64, b: u64) {
        self.inner.copy(d, s, b)
    }
    fn clock(&self) -> u64 {
        self.inner.clock()
    }
    fn shutting_down(&self) -> bool {
        self.down.load(Ordering::SeqCst)
    }
    fn eop(&self, c: u32) {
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
        self.inner.pause(s)
    }
    fn wait_budget(&self) -> Duration {
        self.inner.wait_budget()
    }
}

struct Rig {
    rec: Arc<Rec>,
    host: Arc<ShutHost>,
    spine: Arc<Spine>,
}

impl Rig {
    fn new(gpu_stall: Duration) -> Rig {
        let rec = Arc::new(Rec::default());
        let host = Arc::new(ShutHost { inner: SparseHost::new(), down: AtomicBool::new(false) });
        let cfg = Cfg {
            gpu_stall,
            report: Duration::from_millis(90),
            ring_full: Duration::from_millis(60),
            progress_stall: Duration::from_millis(50),
            scan: Duration::from_millis(1),
            cycle_poll: Duration::from_millis(5),
        };
        let spine = Spine::new(rec.clone(), host.clone(), cfg);
        Rig { rec, host, spine }
    }

    fn shut_down(&self) {
        self.host.down.store(true, Ordering::SeqCst);
    }

    fn submitted(&self) -> Vec<(usize, Vec<u64>)> {
        self.rec.submits.lock().clone()
    }
}

const SHUTDOWN: Stop = Stop(name::STOP_SHUTDOWN);

/// Must change nothing: with the flag off, flush, mark and flip submit as before.
#[test]
fn shutdown_off_flush_mark_and_flip_submit_as_before() {
    let r = Rig::new(Duration::from_millis(60));
    let g = r.spine.attach(GFX, "gfx").unwrap();
    r.spine.open_cmd(g).unwrap();
    assert_eq!(r.spine.mark(g).unwrap(), 1);
    assert!(r.submitted().is_empty(), "mark closes, never submits");
    assert_eq!(r.spine.flush(g).unwrap(), 1);
    assert_eq!(r.submitted(), vec![(0, vec![1])]);
    r.spine.open_cmd(g).unwrap();
    assert_eq!(r.spine.at_flip(g).unwrap(), 2);
    assert_eq!(r.submitted(), vec![(0, vec![1]), (0, vec![2])]);
}

/// An open batch holding work is not closed into a submission once the process is shutting down.
#[test]
fn shutdown_flush_returns_stop_and_submits_nothing_for_an_open_batch() {
    let r = Rig::new(Duration::from_millis(60));
    let g = r.spine.attach(GFX, "gfx").unwrap();
    r.spine.open_cmd(g).unwrap();
    r.shut_down();
    assert_eq!(r.spine.flush(g), Err(SHUTDOWN));
    assert!(r.submitted().is_empty());
}

/// A batch already closed (marked) before the shutdown is never submitted after it.
#[test]
fn shutdown_flush_returns_stop_and_submits_nothing_for_a_closed_batch() {
    let r = Rig::new(Duration::from_millis(60));
    let g = r.spine.attach(GFX, "gfx").unwrap();
    r.spine.open_cmd(g).unwrap();
    assert_eq!(r.spine.mark(g).unwrap(), 1);
    r.shut_down();
    assert_eq!(r.spine.flush(g), Err(SHUTDOWN));
    assert!(r.submitted().is_empty());
}

#[test]
fn shutdown_mark_and_recording_stop_by_name() {
    let r = Rig::new(Duration::from_millis(60));
    let g = r.spine.attach(GFX, "gfx").unwrap();
    r.spine.open_cmd(g).unwrap();
    r.shut_down();
    assert_eq!(r.spine.mark(g), Err(SHUTDOWN));
    assert_eq!(r.spine.open_cmd(g), Err(SHUTDOWN));
    assert!(r.submitted().is_empty());
}

/// Every slot, not only graphics, and the request path and the before-block path (both go through flush).
#[test]
fn shutdown_stops_every_queue_and_every_flush_path() {
    let r = Rig::new(Duration::from_millis(60));
    let slots: Vec<usize> = std::iter::once(r.spine.attach(GFX, "gfx").unwrap()).chain((0..MAX_QUEUES as u32 - 1).map(|i| r.spine.attach(0x50 + i, "acb").unwrap())).collect();
    for &s in &slots {
        r.spine.open_cmd(s).unwrap();
    }
    r.shut_down();
    for &s in &slots {
        assert_eq!(r.spine.flush(s), Err(SHUTDOWN), "slot {s}");
        assert_eq!(r.spine.before_block(s), Err(SHUTDOWN), "slot {s}");
        assert_eq!(r.spine.mark(s), Err(SHUTDOWN), "slot {s}");
    }
    assert!(r.submitted().is_empty());
}

/// at_flip: with the flag already set, its flush stops it by the shutdown name. Its own wait exit stays: a flip whose batch cannot
/// be submitted yet (its writer has not submitted) leaves the wait by the existing stop when the shutdown comes during the wait,
/// long before the GPU stall timeout.
#[test]
fn shutdown_at_flip_stops_before_and_keeps_its_wait_exit() {
    let r = Rig::new(Duration::from_secs(30));
    let (g, c) = (r.spine.attach(GFX, "gfx").unwrap(), r.spine.attach(0x50, "acb").unwrap());
    // g holds a closed batch 1 that is not submitted; c's batch 2 waits for it.
    r.spine.open_cmd(g).unwrap();
    assert_eq!(r.spine.mark(g).unwrap(), 1);
    r.spine.open_cmd(c).unwrap();
    r.spine.gpu_wait(c, g, 1).unwrap();
    r.spine.open_cmd(c).unwrap();
    let host = r.host.clone();
    let t = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(30));
        host.down.store(true, Ordering::SeqCst);
    });
    let start = Instant::now();
    // Entered with the flag off: the flush submits batch 1 of c, then the wait for batch 2 (blocked on g) ends at the shutdown.
    let res = r.spine.at_flip(c);
    t.join().unwrap();
    assert!(start.elapsed() < Duration::from_secs(10), "left the wait at the shutdown, not at the stall timeout");
    assert_eq!(res, Err(Stop(name::WAIT_NATIVE_LABEL)));
    assert_eq!(r.submitted(), vec![(1, vec![1])]);
    // Now with the flag set from the start: the flush stops it.
    assert_eq!(r.spine.at_flip(g), Err(SHUTDOWN));
    assert_eq!(r.submitted(), vec![(1, vec![1])], "nothing more was submitted");
}
