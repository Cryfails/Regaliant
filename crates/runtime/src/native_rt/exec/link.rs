//! The executor's second stage (NATIVE-DESIGN.md 10): the order side (`Run`) hands each
//! command's resolution and listing to the lister (`Lister`) as items, in its order. The lister
//! runs them on a thread of its own (the default), or on the order side's thread: as they are
//! sent (`DS_NATIVE_LISTER=0`), or held to a batch's end
//! (`DS_NATIVE_LISTER=defer`, the lag the thread brings without a thread). What the order side
//! needs of the lister's state it reads through `Link::sync`, once the lister has run every item
//! sent before: the lister's thread is idle then, and nothing is sent while the order side holds
//! the lister (the borrow of the link).
//!
//! What the order side only reads of the lister at a flip (its counters, the semaphore and value
//! of the work it submitted) it does not wait for: the lister leaves them on the `Board` at its
//! own flip item (`Run`'s flip op sends it with `Link::go`), and the order side reads the last
//! copy. A wait that orders real work stays a `sync`.

use super::{Disp, DrawOp, LStats, Lister};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// How the lister runs: 1 on a thread of its own (the default, with the lanes too since
/// 2026-12-09: their bookkeeping is the lister's), 0 on the order side's thread as each item is
/// sent (`DS_NATIVE_LISTER=0`), 2 on the order side's thread at each batch's end
/// (`DS_NATIVE_LISTER=defer`).
pub(super) fn mode() -> u8 {
    static M: OnceLock<u8> = OnceLock::new();
    *M.get_or_init(|| match std::env::var("DS_NATIVE_LISTER").ok().as_deref() {
        Some("0") => 0,
        Some("defer") => 2,
        _ => 1,
    })
}

/// Items in a batch before it is handed over (and at every sync, wait and idle moment).
const BATCH: usize = 256;
/// At most one initial cut and one refill per flip. Each needs a fresh batch.
const CUTS_PER_FLIP: u8 = 2;
/// Batches in flight before the order side waits for the lister.
const IN_FLIGHT: usize = 48;

/// Where the items after it stand in the order side's work: its queue, flip, op count and
/// sequence, its count of ops that end a streak of small dispatches (`Lister::streak`), and
/// whether the op before was a draw (`Lister::prev_draw`).
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct Ctx {
    pub q: u32,
    pub flips: u64,
    pub op_n: u64,
    pub seq: u64,
    pub breaks: u64,
    pub prev_draw: bool,
}

pub(super) enum Item {
    Ctx(Ctx),
    /// The title's explicit ordering point, distinct from waits and CP writes.
    Barrier(::native::exec::GuestSync),
    /// A draw, with the T#s whose pages were not landed for each stage (`Run::unlanded_tsharps`).
    Draw(Box<DrawOp>, [Vec<u32>; 2]),
    Dispatch(Box<Disp>, Vec<u32>),
    /// Work recorded in its place whose result the order side does not wait for.
    Do(Box<dyn FnOnce(&mut Lister) + Send>),
}

// SAFETY: an item is handed whole from the order side to the lister, which alone uses it after:
// its references are to the walk's programs and records, which nothing changes while they live.
unsafe impl Send for Item {}

/// The lister's time in its items and their count, and its thread's idle time (its census).
pub(super) static LIST_BUSY_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static LIST_ITEMS: AtomicU64 = AtomicU64::new(0);
pub(super) static LIST_WAIT_NS: AtomicU64 = AtomicU64::new(0);
/// The order side's waits for the lister: its syncs that waited, their time, and its waits for
/// room in the batches in flight.
pub(super) static SYNCS: AtomicU64 = AtomicU64::new(0);
pub(super) static SYNC_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static FULL_NS: AtomicU64 = AtomicU64::new(0);
/// The lister's thread (the profiler's, `DS_PROFILE_EXEC=1`).
pub static LIST_TID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The flips whose semaphore marks the board keeps (the order side asks for the one
/// `FRAMES_IN_FLIGHT` back).
const FRAMES_KEPT: usize = 8;

/// What the lister has published at its flip items.
#[derive(Default)]
struct Published {
    /// The executor's flip of the last copy (0: none yet).
    flip: u64,
    /// The lister's counters as they stood at that flip's item.
    stats: Arc<LStats>,
    /// The executor's own counters (`Exec::stats`) at the same point.
    ex: ::native::exec::Stats,
    /// Per flip, the timeline semaphore and the value its work was submitted up to (after the
    /// flush at its item), oldest first.
    frames: VecDeque<(u64, ash::vk::Semaphore, u64)>,
    /// The device the semaphore is waited on, kept once (it does not change).
    device: Option<ash::Device>,
}

/// The lister's publications for the order side (see the module's head): written by the lister's
/// items, read by the order side without waiting for the lister.
#[derive(Default)]
pub(super) struct Board {
    m: parking_lot::Mutex<Published>,
}

impl Board {
    /// At the lister's flip item: its counters as they stand (copied before the lock is taken).
    pub(super) fn publish(&self, flip: u64, stats: &LStats, ex: &::native::exec::Stats) {
        let snap = Arc::new(stats.clone());
        let mut g = self.m.lock();
        g.flip = flip;
        g.stats = snap;
        g.ex = *ex;
    }

    /// The last copy: its flip, the lister's counters and the executor's.
    pub(super) fn latest(&self) -> (u64, Arc<LStats>, ::native::exec::Stats) {
        let g = self.m.lock();
        (g.flip, g.stats.clone(), g.ex)
    }

    /// At the lister's flip item, after its flush: the work submitted so far is done once
    /// `sem` reaches `value`.
    pub(super) fn note_frame(&self, flip: u64, sem: ash::vk::Semaphore, value: u64) {
        let mut g = self.m.lock();
        g.frames.push_back((flip, sem, value));
        while g.frames.len() > FRAMES_KEPT {
            g.frames.pop_front();
        }
    }

    /// The semaphore and value of the work up to `flip`'s item, when the lister has run it and it
    /// is still kept.
    pub(super) fn frame_at(&self, flip: u64) -> Option<(ash::vk::Semaphore, u64)> {
        self.m.lock().frames.iter().find(|f| f.0 == flip).map(|f| (f.1, f.2))
    }

    pub(super) fn has_device(&self) -> bool {
        self.m.lock().device.is_some()
    }

    pub(super) fn set_device(&self, d: ash::Device) {
        self.m.lock().device = Some(d);
    }

    fn device(&self) -> Option<ash::Device> {
        self.m.lock().device.clone()
    }
}

/// Waits (at most 20 s, as `Exec::wait_value`) until the timeline semaphore `sem` has reached `v`.
fn wait_semaphore(dev: &ash::Device, sem: ash::vk::Semaphore, v: u64) {
    // SAFETY: the device and its timeline semaphore live as long as the executor; a timeline
    // semaphore is waited on from any thread (the guest thread does the same).
    unsafe {
        if dev.get_semaphore_counter_value(sem).is_ok_and(|d| d >= v) {
            return;
        }
        let sems = [sem];
        let vals = [v];
        let _ = dev.wait_semaphores(&ash::vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), 20_000_000_000);
    }
}

struct Shared {
    /// Batches the lister has run.
    done: AtomicU64,
    /// The order side waits for `done` (unparked by the lister).
    waiting: AtomicBool,
    order: std::thread::Thread,
}

pub(super) struct Link {
    mode: u8,
    l: *mut Lister,
    tx: Option<SyncSender<Vec<Item>>>,
    back: Option<Receiver<Vec<Item>>>,
    shared: Option<Arc<Shared>>,
    /// Batches handed to the lister's thread.
    sent: u64,
    /// Items sent and calls made so far (a call may record work too): the order side's idle
    /// flushes only after new ones (`Run::flush_idle`).
    pub pushed: u64,
    batch: Vec<Item>,
    /// The context the next item stands in, and the last the lister was given.
    pub want: Ctx,
    last: Ctx,
    /// With the lister's thread: the order side's waits for it by the line that asked (`sync`),
    /// their count and time, for the executor's report.
    pub sites: HashMap<u32, (u64, u64)>,
    /// What the lister publishes at its flip items, read without waiting for it.
    pub board: Arc<Board>,
}

struct SendPtr(*mut Lister);
// SAFETY: the lister is used by one thread at a time: its own while it runs a batch, the order
// side's only once the lister has run every batch handed to it (`Link::sync`).
unsafe impl Send for SendPtr {}

impl Link {
    pub(super) fn new(l: Lister) -> Link {
        let mode = mode();
        let p = Box::into_raw(Box::new(l));
        let mut k = Link { mode, l: p, tx: None, back: None, shared: None, sent: 0, pushed: 0, batch: Vec::with_capacity(BATCH), want: Ctx::default(), last: Ctx::default(), sites: HashMap::new(), board: Arc::new(Board::default()) };
        if mode == 1 {
            let (tx, rx) = sync_channel::<Vec<Item>>(IN_FLIGHT);
            let (btx, brx) = sync_channel::<Vec<Item>>(IN_FLIGHT + 2);
            let sh = Arc::new(Shared { done: AtomicU64::new(0), waiting: AtomicBool::new(false), order: std::thread::current() });
            let (sp, sh2) = (SendPtr(p), sh.clone());
            std::thread::Builder::new()
                .name("native-list".into())
                .spawn(move || {
                    let sp = sp;
                    lister_thread(sp.0, rx, btx, sh2)
                })
                .expect("native exec: the lister's thread");
            k.tx = Some(tx);
            k.back = Some(brx);
            k.shared = Some(sh);
            crate::info!("native exec: the lister on a thread of its own (NATIVE-DESIGN.md 10; DS_NATIVE_LISTER=0 on the executor's)");
        } else if mode == 2 {
            crate::info!("native exec: the lister's items held to each batch's end (DS_NATIVE_LISTER=defer)");
        }
        k
    }

    pub(super) fn mode(&self) -> u8 {
        self.mode
    }

    pub(super) fn send(&mut self, it: Item) {
        if self.want != self.last {
            self.last = self.want;
            let c = Item::Ctx(self.want);
            self.push(c);
        }
        self.push(it);
    }

    fn push(&mut self, it: Item) {
        self.pushed += 1;
        if self.mode == 0 {
            // SAFETY: on this thread alone (mode 0).
            run_item(unsafe { &mut *self.l }, it, None);
            return;
        }
        self.batch.push(it);
        if self.batch.len() >= BATCH {
            self.hand();
        }
    }

    /// Work in its place whose result the order side does not wait for.
    pub(super) fn go(&mut self, f: impl FnOnce(&mut Lister) + Send + 'static) {
        self.send(Item::Do(Box::new(f)));
    }

    /// The batch handed to the lister.
    pub(super) fn hand(&mut self) {
        if self.batch.is_empty() {
            return;
        }
        match self.mode {
            1 => {
                let spare = self.back.as_ref().and_then(|r| r.try_recv().ok()).unwrap_or_else(|| Vec::with_capacity(BATCH));
                let b = std::mem::replace(&mut self.batch, spare);
                let tx = self.tx.as_ref().unwrap();
                self.sent += 1;
                if let Err(std::sync::mpsc::TrySendError::Full(b)) = tx.try_send(b) {
                    let t = Instant::now();
                    let _ = tx.send(b);
                    FULL_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            }
            _ => {
                // SAFETY: on this thread alone (mode 2).
                let l = unsafe { &mut *self.l };
                for it in std::mem::take(&mut self.batch) {
                    run_item(l, it, None);
                }
            }
        }
    }

    /// Waits until the GPU has passed the work submitted up to the lister's flip item of `flip`,
    /// by its semaphore and value on the board, without the lister: the lister is waited for
    /// (`sync`) only when it has not run that item yet (it is more than the frames in flight
    /// behind), as every flip did before.
    #[track_caller]
    pub(super) fn wait_frame(&mut self, flip: u64) {
        let mut mark = self.board.frame_at(flip);
        if mark.is_none() {
            let _ = self.sync();
            mark = self.board.frame_at(flip);
        }
        if let (Some((sem, v)), Some(dev)) = (mark, self.board.device()) {
            wait_semaphore(&dev, sem, v);
        }
    }

    /// The lister itself, once it has run every item sent before (the order side waiting for its
    /// thread, which is idle after), in the context of what comes next.
    #[track_caller]
    pub(super) fn sync(&mut self) -> &mut Lister {
        self.pushed += 1;
        self.hand();
        if let Some(sh) = self.shared.as_ref() {
            if sh.done.load(Ordering::Acquire) != self.sent {
                let t = Instant::now();
                loop {
                    if sh.done.load(Ordering::Acquire) == self.sent {
                        break;
                    }
                    if t.elapsed() < Duration::from_micros(20) {
                        std::hint::spin_loop();
                        continue;
                    }
                    sh.waiting.store(true, Ordering::SeqCst);
                    if sh.done.load(Ordering::SeqCst) == self.sent {
                        sh.waiting.store(false, Ordering::Relaxed);
                        break;
                    }
                    std::thread::park_timeout(Duration::from_millis(2));
                    sh.waiting.store(false, Ordering::Relaxed);
                }
                let ns = t.elapsed().as_nanos() as u64;
                SYNCS.fetch_add(1, Ordering::Relaxed);
                SYNC_NS.fetch_add(ns, Ordering::Relaxed);
                let e = self.sites.entry(std::panic::Location::caller().line()).or_insert((0, 0));
                e.0 += 1;
                e.1 += ns;
            }
        }
        // SAFETY: the lister's thread has run every batch and waits for the next, which nothing
        // sends while the returned borrow lives.
        let l = unsafe { &mut *self.l };
        if self.want != self.last {
            self.last = self.want;
            l.begin(self.want);
        }
        l
    }
}

/// Owned only by native-list. Count completed link items, including context
/// changes, across partial batches. A ring wrap or a flush during Link::sync
/// changes the submission count just like a guest point does.
#[derive(Default)]
struct PrefixBudget {
    submitted: u64,
    listed: usize,
    flip: u64,
    cuts: u8,
}

impl PrefixBudget {
    fn begin_item(&mut self, submitted: u64) {
        if self.submitted != submitted {
            self.submitted = submitted;
            self.listed = 0;
        }
    }

    fn at_barrier(&mut self, flip: u64, submit: impl FnOnce() -> Result<bool, String>) -> Result<(), String> {
        if self.listed < BATCH {
            return Ok(());
        }
        if self.flip != flip {
            self.flip = flip;
            self.cuts = 0;
        }
        if self.cuts == CUTS_PER_FLIP {
            return Ok(());
        }
        // Recheck the whole point, including submitter demand, for either cut.
        // A busy worker leaves the prefix open. Never wait here for demand.
        match submit() {
            Ok(false) => {}
            Ok(true) => {
                self.cuts += 1;
                // begin_item observes the new submission before the next item.
                self.listed = 0;
            }
            Err(e) => {
                // The worker may already own the prefix. Never retry it with
                // the second slot. Lister::ok records the failure for later flips.
                self.cuts = CUTS_PER_FLIP;
                return Err(e);
            }
        }
        Ok(())
    }
}

fn run_item(l: &mut Lister, it: Item, budget: Option<&mut PrefixBudget>) {
    match it {
        Item::Ctx(c) => l.begin(c),
        Item::Barrier(packet) => {
            l.ex.guest_order(packet, 4, l.cur_queue == u32::MAX);
            if let Some(budget) = budget {
                let r = budget.at_barrier(l.flips, || l.submit_at_barrier());
                l.ok(r);
            }
        }
        Item::Draw(d, unl) => {
            // (Its box given back for the walk's next draws, `op_done_draw`.)
            let raw = Box::into_raw(d);
            // SAFETY: the box's value, used here and dropped once by `op_done_draw`.
            let r = l.draw(unsafe { &mut *raw }, &unl);
            super::op_done_draw(raw);
            l.ok(r);
        }
        Item::Dispatch(d, unl) => {
            let r = l.dispatch(super::op_take_disp(d), &unl);
            l.ok(r);
        }
        Item::Do(f) => f(l),
    }
}

fn lister_thread(l: *mut Lister, rx: Receiver<Vec<Item>>, back: SyncSender<Vec<Item>>, sh: Arc<Shared>) {
    LIST_TID.store(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }, Ordering::Relaxed);
    crate::thread::pin_native();
    let mut budget = PrefixBudget::default();
    loop {
        let tw = Instant::now();
        let Ok(mut b) = rx.recv() else { break };
        LIST_WAIT_NS.fetch_add(tw.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let t = Instant::now();
        let n = b.len() as u64;
        {
            // SAFETY: the order side does not use the lister while a batch is handed and not run.
            let l = unsafe { &mut *l };
            for it in b.drain(..) {
                budget.begin_item(l.ex.stats.submits);
                run_item(l, it, Some(&mut budget));
                budget.listed += 1;
            }
            l.after_batch();
        }
        super::slow_spin_n(&super::AB_SLOW_LIST, 3, n);
        LIST_BUSY_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        LIST_ITEMS.fetch_add(n, Ordering::Relaxed);
        sh.done.fetch_add(1, Ordering::SeqCst);
        if sh.waiting.load(Ordering::SeqCst) {
            sh.order.unpark();
        }
        let _ = back.try_send(b);
    }
    crate::info!("native exec: the lister's thread ends");
}

#[cfg(test)]
mod tests {
    use super::{Board, LStats, BATCH, FRAMES_KEPT, PrefixBudget};

    #[test]
    fn board_gives_the_last_publication_and_not_the_listers_later_changes() {
        let b = Board::default();
        let (f, s, x) = b.latest();
        assert_eq!((f, s.draws, x.gpu_busy_ns), (0, 0, 0));
        let mut st = LStats::default();
        st.draws = 7;
        st.errors_by.insert("a".into(), 2);
        let mut ex = ::native::exec::Stats::default();
        ex.gpu_busy_ns = 9;
        b.publish(3, &st, &ex);
        st.draws = 11;
        ex.gpu_busy_ns = 12;
        let (f, s, x) = b.latest();
        assert_eq!((f, s.draws, s.errors_by.len(), x.gpu_busy_ns), (3, 7, 1, 9));
        b.publish(4, &st, &ex);
        let (f, s, x) = b.latest();
        assert_eq!((f, s.draws, x.gpu_busy_ns), (4, 11, 12));
    }

    #[test]
    fn board_finds_a_flips_frame_and_drops_the_oldest() {
        let b = Board::default();
        assert!(b.frame_at(1).is_none());
        for f in 1..=20u64 {
            b.note_frame(f, ash::vk::Semaphore::default(), f * 10);
        }
        assert_eq!(b.frame_at(20).map(|m| m.1), Some(200));
        assert_eq!(b.frame_at(20 - FRAMES_KEPT as u64 + 1).map(|m| m.1), Some((20 - FRAMES_KEPT as u64 + 1) * 10));
        assert!(b.frame_at(20 - FRAMES_KEPT as u64).is_none());
        assert!(b.frame_at(21).is_none());
        assert!(!b.has_device());
    }

    #[test]
    fn ready_refill_goes_before_a_delayed_tail_only_after_another_full_batch() {
        let mut budget = PrefixBudget::default();
        let mut cuts = Vec::new();
        for _ in 0..BATCH - 1 {
            budget.begin_item(12);
            budget.listed += 1;
        }
        budget.at_barrier(0, || panic!("short prefix")).unwrap();
        budget.listed += 1;
        budget.at_barrier(0, || {
            cuts.push(13);
            Ok(true)
        }).unwrap();
        // The barrier itself cannot count toward the next prefix.
        budget.listed += 1;
        budget.begin_item(13);
        budget.listed += BATCH - 1;
        budget.at_barrier(0, || panic!("reused the first batch")).unwrap();
        budget.listed += 1;
        // No tail has arrived. Issue immediately at this whole boundary.
        budget.at_barrier(0, || {
            cuts.push(14);
            Ok(true)
        }).unwrap();
        assert_eq!(cuts, [13, 14]);
        budget.begin_item(14);
        budget.listed += BATCH;
        budget.at_barrier(0, || panic!("third cut on the same flip")).unwrap();
        budget.at_barrier(1, || {
            cuts.push(15);
            Ok(true)
        }).unwrap();
        assert_eq!(cuts, [13, 14, 15]);
    }

    #[test]
    fn busy_submitter_never_cuts_or_spends_the_refill() {
        let mut budget = PrefixBudget { listed: BATCH, ..Default::default() };
        budget.at_barrier(7, || Ok(true)).unwrap();
        budget.begin_item(1);
        budget.listed += BATCH;
        let mut checks = 0;
        for _ in 0..4 {
            budget.at_barrier(7, || {
                checks += 1;
                Ok(false)
            }).unwrap();
            budget.listed += 1;
        }
        assert_eq!(checks, 4);
        assert_eq!(budget.cuts, 1);
        assert_eq!(budget.listed, BATCH + 4);
        // An intervening ring wrap or synchronous flush restarts the count.
        budget.begin_item(2);
        budget.at_barrier(7, || panic!("stale work")).unwrap();
        budget.listed += BATCH;
        budget.at_barrier(7, || Ok(true)).unwrap();
        assert_eq!(budget.cuts, 2);
    }

    #[test]
    fn failure_after_either_handoff_is_reported_once_without_retry() {
        for prior in [0, 1] {
            let mut budget = PrefixBudget::default();
            for submitted in 0..prior {
                budget.begin_item(submitted);
                budget.listed += BATCH;
                budget.at_barrier(5, || Ok(true)).unwrap();
            }
            budget.begin_item(prior);
            budget.listed += BATCH;
            let mut prefix = Some(17);
            let mut handed = None;
            let result = budget.at_barrier(5, || {
                handed = prefix.take();
                Err("ERROR_DEVICE_LOST".into())
            });
            assert_eq!(result.unwrap_err(), "ERROR_DEVICE_LOST");
            assert_eq!(handed, Some(17));
            budget.begin_item(prior + 1);
            budget.listed += BATCH;
            budget.at_barrier(5, || panic!("retried a failed prefix")).unwrap();
        }
    }
}
