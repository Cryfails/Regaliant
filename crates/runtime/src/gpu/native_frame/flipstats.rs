//! The live engine's own statistics per flip (RPERF-G315: the speed fields of a live boot row). An engine feature, always on, never a test
//! instrument: shipped PC engines keep a frame-time and a thread-time display in the release build, and this is the same kind of thing.
//!
//! What it keeps, per gfx flip:
//!  * the flip interval (the time since the flip before);
//!  * the GPU time of the flip's batches, per queue (`gputime`: timestamp queries read only after the batch's timeline value is done);
//!  * the time every thread was blocked, per place (`SITE_*`) and per thread role (`ROLE_*`): the clock is read only where a thread already
//!    blocks (a condition wait, a fence wait, a lock found held), never around work;
//!  * for the threads that are the engine's own (a reader per queue, the present worker) the busy time: the flip interval minus the time the
//!    thread was blocked or idle at the named sites (exact per flip, no clock read of its own);
//!  * per window of `WINDOW` flips, the CPU time of the whole process and of each registered engine thread (Win32 GetProcessTimes and
//!    GetThreadTimes: their counts advance in clock ticks, so only a window's mean is meaningful, a single flip's is not given).
//!
//! The percentiles come from fixed log-linear histograms (`Hist`: 8 steps an octave, so a bucket is at most 12.5 percent wide; a percentile is
//! the top of its bucket). One histogram for the whole run and one for the window being filled; at the window's end the window's mean and
//! p99 are kept as the last window's, and the window starts over.
//!
//! Cost. A blocked wait adds three relaxed atomic adds (the third is the role's cumulative total that `snapshot` reads; one thread-local read for the role). `snapshot` is the live replay's per-interval read (`lr::time`): ROLES relaxed loads and one leaf lock, twice per played frame. A flip (once per frame, on the gfx reader's thread)
//! takes one leaf lock and does about 25 histogram records and 200 relaxed loads, and once a window (60 flips) about 8 `GetThreadTimes`
//! calls and one `GetProcessTimes`: about 1 us per flip plus 10 us a window. Nothing else runs per draw, dispatch or command.

use super::submit::MAX_QUEUES;
use parking_lot::Mutex;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

/// The roles of a thread (what its blocked time is booked to): the game's threads and anything unregistered (one group), the present
/// worker, the form worker, other engine threads, one reader per queue slot, and the completion thread (`nframe-complete`, which runs every
/// batch's effects once the device has finished it; it is last so no earlier role's number moves).
pub const ROLES: usize = 5 + MAX_QUEUES;
pub const ROLE_GAME: usize = 0;
pub const ROLE_PRESENT: usize = 1;
pub const ROLE_FORMS: usize = 2;
pub const ROLE_OTHER: usize = 3;
pub const ROLE_READER0: usize = 4;
pub const ROLE_COMPLETE: usize = 4 + MAX_QUEUES;
pub const ROLE_NAMES: [&str; ROLES] = ["game", "present", "forms", "other", "reader_q0", "reader_q1", "reader_q2", "reader_q3", "reader_q4", "reader_q5", "reader_q6", "reader_q7", "complete"];

/// The places a thread blocks (a site is where the clock is read).
pub const SITES: usize = 17;
pub const SITE_NAMES: [&str; SITES] = [
    "at_flip",
    "batch_done_draw_ring",
    "batch_done_readback",
    "batch_done_other",
    "ring_full",
    "cpu_read",
    "label",
    "img_lock",
    "book_lock",
    "hook_wait",
    "hook_catch_up",
    "present_fence",
    "present_acquire",
    "present_queue",
    "present_mailbox_idle",
    "feed_idle",
    "complete_idle",
];
pub const SITE_AT_FLIP: usize = 0;
pub const SITE_DONE_DRAW_RING: usize = 1;
pub const SITE_DONE_READBACK: usize = 2;
pub const SITE_DONE_OTHER: usize = 3;
pub const SITE_RING_FULL: usize = 4;
pub const SITE_CPU_READ: usize = 5;
pub const SITE_LABEL: usize = 6;
pub const SITE_IMG_LOCK: usize = 7;
pub const SITE_BOOK_LOCK: usize = 8;
pub const SITE_HOOK_WAIT: usize = 9;
pub const SITE_HOOK_CATCH_UP: usize = 10;
pub const SITE_PRESENT_FENCE: usize = 11;
pub const SITE_PRESENT_ACQUIRE: usize = 12;
pub const SITE_PRESENT_QUEUE: usize = 13;
pub const SITE_PRESENT_MAILBOX_IDLE: usize = 14;
pub const SITE_FEED_IDLE: usize = 15;
/// The completion thread waiting on the queues' timelines for the next batch to finish (its idle time, so its busy time is the flip interval
/// minus this).
pub const SITE_COMPLETE_IDLE: usize = 16;

/// Flips in a window.
pub const WINDOW: u64 = 60;

thread_local! {
    static ROLE: Cell<usize> = const { Cell::new(ROLE_GAME) };
}

/// The calling thread's role from now on (a thread that never says is the game's).
pub fn set_role(role: usize) {
    ROLE.with(|r| r.set(role.min(ROLES - 1)));
}

pub fn reader_role(slot: usize) -> usize {
    ROLE_READER0 + slot.min(MAX_QUEUES - 1)
}

static BLK_N: [AtomicU64; SITES * ROLES] = [const { AtomicU64::new(0) }; SITES * ROLES];
static BLK_NS: [AtomicU64; SITES * ROLES] = [const { AtomicU64::new(0) }; SITES * ROLES];
/// The blocked ns of each role over all sites, cumulative (what `snapshot` reads: the same ns as `BLK_NS`, summed over the sites).
static ROLE_BLK_NS: [AtomicU64; ROLES] = [const { AtomicU64::new(0) }; ROLES];

/// A thread was blocked at `site` for `ns` (called where the thread already read the clock).
#[inline]
pub fn blocked(site: usize, ns: u64) {
    let r = ROLE.with(Cell::get);
    let i = site * ROLES + r;
    BLK_N[i].fetch_add(1, Ordering::Relaxed);
    BLK_NS[i].fetch_add(ns, Ordering::Relaxed);
    ROLE_BLK_NS[r].fetch_add(ns, Ordering::Relaxed);
}

/// The cumulative blocked ns of every role at one moment, and which roles have a registered engine thread. Two of them bound an interval:
/// a role's blocked time over it is the later minus the earlier, and its busy time is the interval's wall time minus that. A wait is
/// booked when it ends, so one that spans an end point of the interval lands in the interval where it ended.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Snap {
    pub blocked_ns: [u64; ROLES],
    pub registered: [bool; ROLES],
}

impl Snap {
    /// The blocked ns of each role since `earlier` (the counters only grow; a smaller one is read as 0).
    pub fn blocked_since(&self, earlier: &Snap) -> [u64; ROLES] {
        std::array::from_fn(|r| self.blocked_ns[r].saturating_sub(earlier.blocked_ns[r]))
    }
}

/// The roles that have a registered engine thread.
fn registered_roles(s: &State) -> [bool; ROLES] {
    let mut reg = [false; ROLES];
    for t in &s.threads {
        reg[t.role] = true;
    }
    reg
}

/// The counters now: ROLES relaxed loads and one leaf lock (taken by the player twice per frame, never by the engine's threads).
pub fn snapshot() -> Snap {
    let registered = STATE.lock().as_ref().map_or([false; ROLES], registered_roles);
    Snap { blocked_ns: std::array::from_fn(|r| ROLE_BLK_NS[r].load(Ordering::Relaxed)), registered }
}

/// The time since `t`, booked at `site`.
#[inline]
pub fn blocked_since(site: usize, t: Instant) {
    blocked(site, t.elapsed().as_nanos() as u64);
}

/// Flips finished (the number the flip now beginning has).
static FLIP_NO: AtomicU64 = AtomicU64::new(0);

/// The number of the flip being built (the gfx flips finished so far).
#[inline]
pub fn flip_no() -> u64 {
    FLIP_NO.load(Ordering::Relaxed)
}

// ---------------------------------------------------------------------------------------------
// Histograms
// ---------------------------------------------------------------------------------------------

const SUB: usize = 8;
const NB: usize = 512;

/// A log-linear histogram of u64 values: exact below 8, then 8 buckets an octave.
pub struct Hist {
    b: Box<[u32; NB]>,
    n: u64,
    sum: u128,
}

impl Default for Hist {
    fn default() -> Hist {
        Hist { b: Box::new([0; NB]), n: 0, sum: 0 }
    }
}

fn bucket_of(v: u64) -> usize {
    if v < SUB as u64 {
        return v as usize;
    }
    let o = 63 - v.leading_zeros() as usize;
    let sub = ((v >> (o - 3)) & 7) as usize;
    (o - 2) * SUB + sub
}

/// The largest value that falls in bucket `i`.
fn bucket_top(i: usize) -> u64 {
    if i < SUB {
        return i as u64;
    }
    let o = i / SUB + 2;
    let sub = (i % SUB) as u64;
    let low = (8 + sub) << (o - 3);
    low + (1u64 << (o - 3)) - 1
}

impl Hist {
    pub fn record(&mut self, v: u64) {
        let i = bucket_of(v);
        self.b[i] = self.b[i].saturating_add(1);
        self.n += 1;
        self.sum += u128::from(v);
    }

    pub fn count(&self) -> u64 {
        self.n
    }

    pub fn mean(&self) -> f64 {
        if self.n == 0 { 0.0 } else { self.sum as f64 / self.n as f64 }
    }

    /// The value no more than `100 - p` percent of the records exceed (the top of its bucket); 0 for none.
    pub fn percentile(&self, p: f64) -> u64 {
        if self.n == 0 {
            return 0;
        }
        let want = ((self.n as f64 * p / 100.0).ceil() as u64).clamp(1, self.n);
        let mut seen = 0u64;
        for (i, &c) in self.b.iter().enumerate() {
            seen += u64::from(c);
            if seen >= want {
                return bucket_top(i);
            }
        }
        0
    }

    fn clear(&mut self) {
        self.b.fill(0);
        self.n = 0;
        self.sum = 0;
    }
}

/// One field: the whole run, the window being filled, and the last window's (mean, p99, records).
#[derive(Default)]
struct Field {
    run: Hist,
    win: Hist,
    last: (f64, u64, u64),
}

impl Field {
    fn rec(&mut self, v: u64) {
        self.run.record(v);
        self.win.record(v);
    }

    fn close_window(&mut self) {
        if self.win.n > 0 {
            self.last = (self.win.mean(), self.win.percentile(99.0), self.win.n);
            self.win.clear();
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The thread registry and the per-flip state
// ---------------------------------------------------------------------------------------------

/// A registered engine thread: its role, a handle of its own, and the CPU time read at the last window's end. `name` is the thread's own name
/// when it was registered with one (`register_named_thread`: several threads of the role "other" are told apart by it; "" for none), and
/// `total_us` and `win_us` are its CPU time over the counted windows and over the last one.
struct Thread {
    role: usize,
    handle: usize,
    last_us: u64,
    name: std::borrow::Cow<'static, str>,
    total_us: u64,
    win_us: u64,
}

impl Thread {
    fn new(role: usize, handle: usize, last_us: u64, name: impl Into<std::borrow::Cow<'static, str>>) -> Thread {
        Thread { role, handle, last_us, name: name.into(), total_us: 0, win_us: 0 }
    }
}

const F_INTERVAL: usize = 0;
const F_GPU: usize = 1;
const F_SITE: usize = F_GPU + MAX_QUEUES;
const F_BUSY: usize = F_SITE + SITES;
const FIELDS: usize = F_BUSY + ROLES;

struct State {
    fields: Vec<Field>,
    flips: u64,
    last_at: Option<Instant>,
    /// Blocked ns at the last flip, per site (summed over roles) and per role (summed over sites).
    last_site_ns: [u64; SITES],
    last_role_ns: [u64; ROLES],
    /// A queue whose batches were timed once is given a record (a zero when none this flip).
    gpu_seen: [bool; MAX_QUEUES],
    threads: Vec<Thread>,
    /// The process's CPU time at the last window's end (None before the first: the first window has no earlier reading).
    last_proc_us: Option<u64>,
    /// CPU time per role (the engine threads) and the whole process: totals and the last window's, in us.
    role_cpu_total: [u64; ROLES],
    role_cpu_last: [u64; ROLES],
    proc_cpu_total: u64,
    proc_cpu_last: u64,
    /// Flips whose CPU time is in the totals, and in the last window.
    cpu_flips_total: u64,
    cpu_flips_last: u64,
    win_start_flip: u64,
}

impl State {
    fn new() -> State {
        State {
            fields: (0..FIELDS).map(|_| Field::default()).collect(),
            flips: 0,
            last_at: None,
            last_site_ns: [0; SITES],
            last_role_ns: [0; ROLES],
            gpu_seen: [false; MAX_QUEUES],
            threads: Vec::new(),
            last_proc_us: None,
            role_cpu_total: [0; ROLES],
            role_cpu_last: [0; ROLES],
            proc_cpu_total: 0,
            proc_cpu_last: 0,
            cpu_flips_total: 0,
            cpu_flips_last: 0,
            win_start_flip: 0,
        }
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn start_costs() -> State {
    let mut s = State::new();
    s.last_proc_us = process_cpu_us_checked();
    s
}

fn file_time_us(k: windows_sys::Win32::Foundation::FILETIME, u: windows_sys::Win32::Foundation::FILETIME) -> u64 {
    let n = |t: windows_sys::Win32::Foundation::FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
    (n(k) + n(u)) / 10
}

/// The CPU time (kernel plus user) of the process, in microseconds (Win32 GetProcessTimes: 100 ns counts that advance in clock ticks);
/// None when the call failed.
pub fn process_cpu_us_checked() -> Option<u64> {
    use windows_sys::Win32::{
        Foundation::FILETIME,
        System::Threading::{GetCurrentProcess, GetProcessTimes},
    };
    let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut c, mut e, mut k, mut u) = (z, z, z, z);
    // SAFETY: the out-pointers name live locals; the pseudo-handle of the current process needs no close.
    let ok = unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) } != 0;
    ok.then(|| file_time_us(k, u))
}

fn process_cpu_us() -> u64 {
    process_cpu_us_checked().unwrap_or(0)
}

fn thread_cpu_us(handle: usize) -> u64 {
    use windows_sys::Win32::{Foundation::FILETIME, System::Threading::GetThreadTimes};
    let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut c, mut e, mut k, mut u) = (z, z, z, z);
    // SAFETY: the handle is a duplicate of a thread handle this module made and never closes; the out-pointers name live locals.
    let ok = unsafe { GetThreadTimes(handle as *mut std::ffi::c_void, &mut c, &mut e, &mut k, &mut u) } != 0;
    if ok { file_time_us(k, u) } else { 0 }
}

/// The calling thread is an engine thread of `role`: its role is set and its CPU time is read once a window. A handle of its own is
/// kept for the rest of the process (a few engine threads; none is ever closed).
pub fn register_thread(role: usize) {
    register_named_thread(role, "");
}

/// The calling thread is an engine thread that has no role of its own (a worker, a reaper): it is booked in the role "other", under its name.
pub fn register_other_thread(name: impl Into<std::borrow::Cow<'static, str>>) {
    register_named_thread(ROLE_OTHER, name);
}

/// [`register_thread`] for a thread that has a name of its own (a worker of the role `ROLE_OTHER`, the completion thread): its CPU time per
/// flip is also given under that name, so one busy thread of a group is told from the rest.
pub fn register_named_thread(role: usize, name: impl Into<std::borrow::Cow<'static, str>>) {
    use windows_sys::Win32::{
        Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE},
        System::Threading::{GetCurrentProcess, GetCurrentThread},
    };
    set_role(role);
    let mut dup: HANDLE = std::ptr::null_mut();
    // SAFETY: both handles are pseudo-handles of this process and thread; `dup` receives a real handle.
    let ok = unsafe { DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &mut dup, 0, 0, DUPLICATE_SAME_ACCESS) } != 0;
    if !ok {
        return;
    }
    let handle = dup as usize;
    let last_us = thread_cpu_us(handle);
    STATE.lock().get_or_insert_with(start_costs).threads.push(Thread::new(role.min(ROLES - 1), handle, last_us, name));
}

/// The gfx flip: the flip's numbers go into the histograms. `gpu` are the flips whose batches the device finished and were all read
/// (`gputime::take_flips`), each with the GPU ns per queue. Called once a frame on the gfx reader's thread.
pub fn flip(now: Instant, gpu: &[super::gputime::FlipGpu]) {
    let mut g = STATE.lock();
    let s = g.get_or_insert_with(start_costs);
    s.flips += 1;
    let interval = s.last_at.map(|t| now.duration_since(t).as_nanos() as u64);
    s.last_at = Some(now);
    if let Some(d) = interval {
        s.fields[F_INTERVAL].rec(d);
    }
    record_gpu(s, gpu);
    // The blocked time since the last flip: per site, and per role (a thread's busy time is the interval minus its blocked time).
    let mut role_ns = [0u64; ROLES];
    for site in 0..SITES {
        let mut tot = 0u64;
        let mut calls = 0u64;
        for r in 0..ROLES {
            let i = site * ROLES + r;
            let ns = BLK_NS[i].load(Ordering::Relaxed);
            tot += ns;
            calls += BLK_N[i].load(Ordering::Relaxed);
            role_ns[r] += ns;
        }
        if calls != 0 {
            let d = tot.saturating_sub(s.last_site_ns[site]);
            s.fields[F_SITE + site].rec(d);
        }
        s.last_site_ns[site] = tot;
    }
    if let Some(iv) = interval {
        for r in ROLE_PRESENT..ROLES {
            if r == ROLE_FORMS || r == ROLE_OTHER {
                continue;
            }
            if s.threads.iter().any(|t| t.role == r) {
                let blocked = role_ns[r].saturating_sub(s.last_role_ns[r]);
                s.fields[F_BUSY + r].rec(iv.saturating_sub(blocked));
            }
        }
    }
    s.last_role_ns = role_ns;
    FLIP_NO.fetch_add(1, Ordering::Relaxed);
    let due = sample_window(s, Sample::Periodic);
    drop(g);
    if due {
        report_costs("timer");
    }
}

fn record_gpu(s: &mut State, gpu: &[super::gputime::FlipGpu]) {
    for f in gpu {
        for q in 0..MAX_QUEUES {
            s.gpu_seen[q] |= f.batches[q] != 0;
            if s.gpu_seen[q] {
                s.fields[F_GPU + q].rec(f.ns[q]);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Sample {
    Periodic,
    Exit,
}

impl Sample {
    fn due(self, flips: u64) -> bool {
        match self {
            Self::Periodic => flips >= WINDOW,
            Self::Exit => flips != 0,
        }
    }
}

fn sample_window(s: &mut State, sample: Sample) -> bool {
    if !sample.due(s.flips - s.win_start_flip) {
        return false;
    }
    let proc_us = process_cpu_us();
    let thread_us = s.threads.iter().map(|t| thread_cpu_us(t.handle)).collect::<Vec<_>>();
    close_window(s, proc_us, &thread_us);
    true
}

fn report_costs(reason: &str) {
    crate::info!("NFRAME COSTS sample={reason} costs=always {} {}", super::gputime::row(), row());
}

/// Print the last CPU window once, even when it never reached 60 flips. The orderly
/// shutdown caller may supply a live spine for a last nonblocking device query.
pub(crate) fn report_exit(spine: Option<&super::submit::Spine>) {
    static REPORTED: AtomicBool = AtomicBool::new(false);
    if REPORTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let mut gpu = Vec::new();
    if let Some(spine) = spine.filter(|_| !super::hostlife::is_lost()) {
        super::gputime::drain_at_exit(spine, &mut gpu);
    }
    if let Some(s) = STATE.lock().as_mut() {
        record_gpu(s, &gpu);
        sample_window(s, Sample::Exit);
    }
    report_costs("exit");
}

/// The window ends: the fields keep the window's mean and p99, and the CPU time of the process and of each registered thread since the
/// last window is taken (`proc_us` and `thread_us` are the readings now, in the order of `threads`).
fn close_window(s: &mut State, proc_us: u64, thread_us: &[u64]) {
    let flips = s.flips - s.win_start_flip;
    s.win_start_flip = s.flips;
    for f in &mut s.fields {
        f.close_window();
    }
    let mut role_us = [0u64; ROLES];
    for (t, &now) in s.threads.iter_mut().zip(thread_us) {
        let d = now.saturating_sub(t.last_us);
        role_us[t.role] += d;
        t.win_us = d;
        t.last_us = now;
    }
    // (The first window has no earlier reading of the process: it only sets the start.)
    if let Some(before) = s.last_proc_us.replace(proc_us) {
        for t in &mut s.threads {
            t.total_us += t.win_us;
        }
        let d = proc_us.saturating_sub(before);
        for r in 0..ROLES {
            s.role_cpu_total[r] += role_us[r];
        }
        s.proc_cpu_total += d;
        s.cpu_flips_total += flips;
        s.role_cpu_last = role_us;
        s.proc_cpu_last = d;
        s.cpu_flips_last = flips;
    }
}

// ---------------------------------------------------------------------------------------------
// The row
// ---------------------------------------------------------------------------------------------

fn ms(ns: f64) -> f64 {
    ns / 1e6
}

fn field_text(out: &mut String, name: &str, f: &Field) {
    if f.run.count() == 0 {
        return;
    }
    out.push_str(&format!(
        " {name}_mean={:.3} {name}_p99={:.3} {name}_win_mean={:.3} {name}_win_p99={:.3}",
        ms(f.run.mean()),
        ms(f.run.percentile(99.0) as f64),
        ms(f.last.0),
        ms(f.last.1 as f64)
    ));
}

/// The row part: flips, the flip interval, the GPU time per flip per queue, the busy time of each engine thread, the blocked time per site
/// (calls per flip and ms per flip, mean and p99 of the run and of the last window, then the time by thread role), and the CPU time per
/// flip of the process and of each engine thread (window means).
pub fn row() -> String {
    let g = STATE.lock();
    let Some(s) = g.as_ref() else { return "flips_costed=0".into() };
    let flips = s.flips.max(1) as f64;
    let mut o = format!("flips_costed={} window_flips={WINDOW} window_cpu_flips={}", s.flips, s.cpu_flips_last);
    field_text(&mut o, "flip_interval_ms", &s.fields[F_INTERVAL]);
    for q in 0..MAX_QUEUES {
        field_text(&mut o, &format!("gpu_ms_per_flip_q{q}"), &s.fields[F_GPU + q]);
    }
    for r in 0..ROLES {
        field_text(&mut o, &format!("busy_ms_per_flip_{}", ROLE_NAMES[r]), &s.fields[F_BUSY + r]);
    }
    for site in 0..SITES {
        let mut n = 0u64;
        let mut by_role = String::new();
        for r in 0..ROLES {
            let i = site * ROLES + r;
            let (rn, rns) = (BLK_N[i].load(Ordering::Relaxed), BLK_NS[i].load(Ordering::Relaxed));
            n += rn;
            if rn != 0 {
                by_role.push_str(&format!(" wait_{}_{}_calls={rn} wait_{}_{}_ms={:.1}", SITE_NAMES[site], ROLE_NAMES[r], SITE_NAMES[site], ROLE_NAMES[r], ms(rns as f64)));
            }
        }
        if n == 0 {
            continue;
        }
        o.push_str(&format!(" wait_{}_calls_per_flip={:.3}", SITE_NAMES[site], n as f64 / flips));
        field_text(&mut o, &format!("wait_{}_ms_per_flip", SITE_NAMES[site]), &s.fields[F_SITE + site]);
        o.push_str(&by_role);
    }
    if s.cpu_flips_total > 0 {
        let per = |us: u64, n: u64| us as f64 / 1000.0 / n.max(1) as f64;
        o.push_str(&format!(" process_cpu_ms_per_flip_mean={:.3}", per(s.proc_cpu_total, s.cpu_flips_total)));
        let mut engine = 0u64;
        for r in 0..ROLES {
            if s.threads.iter().any(|t| t.role == r) {
                engine += s.role_cpu_total[r];
                o.push_str(&format!(" thread_cpu_ms_per_flip_{}_mean={:.3}", ROLE_NAMES[r], per(s.role_cpu_total[r], s.cpu_flips_total)));
            }
        }
        o.push_str(&format!(" game_and_other_threads_cpu_ms_per_flip_mean={:.3}", per(s.proc_cpu_total.saturating_sub(engine), s.cpu_flips_total)));
        // Each thread that was registered with a name (the completion thread, workers of the role "other"): its own CPU per flip.
        for t in s.threads.iter().filter(|t| !t.name.is_empty()) {
            // (A row token has no hyphen: `nframe-complete` is `nframe_complete`.)
            let name = t.name.replace('-', "_");
            o.push_str(&format!(" thread_cpu_ms_per_flip_t_{name}_mean={:.3} thread_cpu_ms_per_flip_t_{name}_win={:.3}", per(t.total_us, s.cpu_flips_total), per(t.win_us, s.cpu_flips_last)));
        }
        o.push_str(&format!(" process_cpu_ms_per_flip_win={:.3}", per(s.proc_cpu_last, s.cpu_flips_last)));
        for r in 0..ROLES {
            if s.role_cpu_last[r] != 0 {
                o.push_str(&format!(" thread_cpu_ms_per_flip_{}_win={:.3}", ROLE_NAMES[r], per(s.role_cpu_last[r], s.cpu_flips_last)));
            }
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn n23st_cost_timer_and_exit_respect_full_partial_and_empty_windows() {
        for (flips, periodic, exit) in [(0, false, false), (1, false, true), (WINDOW - 1, false, true), (WINDOW, true, true)] {
            assert_eq!(Sample::Periodic.due(flips), periodic);
            assert_eq!(Sample::Exit.due(flips), exit);
        }
        let mut s = State::new();
        s.last_proc_us = Some(1000);
        s.threads.push(Thread::new(ROLE_PRESENT, 0, 200, ""));
        s.flips = WINDOW;
        s.fields[F_INTERVAL].rec(12_000_000);
        close_window(&mut s, 4000, &[500]);
        assert_eq!(s.cpu_flips_last, WINDOW);
        assert_eq!(s.proc_cpu_last, 3000);
        assert!(!Sample::Exit.due(s.flips - s.win_start_flip));
        s.flips += 4;
        s.fields[F_INTERVAL].rec(16_000_000);
        assert!(Sample::Exit.due(s.flips - s.win_start_flip));
        close_window(&mut s, 6000, &[900]);
        assert_eq!((s.cpu_flips_last, s.proc_cpu_last, s.role_cpu_last[ROLE_PRESENT]), (4, 2000, 400));
        assert_eq!(s.cpu_flips_total, WINDOW + 4);
        assert_eq!(s.fields[F_INTERVAL].last.0, 16_000_000.0);
        assert!(!Sample::Exit.due(s.flips - s.win_start_flip));
    }

    /// Every value falls in a bucket whose top is at least the value and within 12.5 percent of it; the buckets are in order.
    #[test]
    fn buckets_cover_the_values_within_one_eighth() {
        for v in [0u64, 1, 7, 8, 9, 15, 16, 17, 100, 1000, 123_456, 16_666_667, 1 << 40, u64::MAX / 2] {
            let b = bucket_of(v);
            assert!(b < NB);
            let top = bucket_top(b);
            assert!(top >= v, "{v} {top}");
            if v >= 8 {
                assert!((top - v) as f64 <= v as f64 * 0.125 + 1.0, "{v} {top}");
            }
        }
        let mut last = 0;
        for v in (0..100_000u64).step_by(37) {
            let b = bucket_of(v);
            assert!(b >= last);
            last = b;
        }
    }

    #[test]
    fn mean_and_p99_of_a_known_set() {
        let mut h = Hist::default();
        for _ in 0..99 {
            h.record(1_000_000);
        }
        h.record(40_000_000);
        assert_eq!(h.count(), 100);
        assert!((h.mean() - 1_390_000.0).abs() < 1.0);
        // The 99th of 100 is the last of the 99 small ones; the top of its bucket is within 12.5 percent.
        let p = h.percentile(99.0);
        assert!((1_000_000..=1_125_000).contains(&p), "{p}");
        let p100 = h.percentile(100.0);
        assert!((40_000_000..=45_000_000).contains(&p100), "{p100}");
        assert_eq!(Hist::default().percentile(99.0), 0);
    }

    /// `snapshot` deltas by role equal the sums of the waits booked to each role (two roles, several sites); a role that was not blocked
    /// shows 0 (the must-change-nothing case); a role's total over its sites is the same number as the per-site table holds.
    #[test]
    fn snapshot_deltas_by_role_equal_the_sums() {
        let (ra, rb, rc) = (reader_role(5), reader_role(6), reader_role(7));
        let before = snapshot();
        let a = std::thread::spawn(move || {
            set_role(ra);
            blocked(SITE_FEED_IDLE, 1_000);
            blocked(SITE_RING_FULL, 250);
            blocked(SITE_FEED_IDLE, 4_000);
        });
        let b = std::thread::spawn(move || {
            set_role(rb);
            blocked(SITE_LABEL, 70);
        });
        a.join().unwrap();
        b.join().unwrap();
        let d = snapshot().blocked_since(&before);
        assert_eq!(d[ra], 5_250);
        assert_eq!(d[rb], 70);
        assert_eq!(d[rc], 0, "a role that was not blocked changes nothing");
        let by_site: u64 = (0..SITES).map(|s| BLK_NS[s * ROLES + ra].load(Ordering::Relaxed)).sum();
        assert_eq!(by_site, ROLE_BLK_NS[ra].load(Ordering::Relaxed), "the role total is the sum of its sites");
        // The same two snapshots again: nothing moved, so nothing is blocked over the interval.
        let (p, q) = (snapshot(), snapshot());
        assert_eq!(q.blocked_since(&p)[rc], 0);
    }

    /// `blocked_since` never goes below 0 (a later snapshot with a smaller count reads as 0), and each role's delta is its own.
    #[test]
    fn blocked_since_is_per_role_and_never_negative() {
        let mut early = Snap::default();
        let mut late = Snap::default();
        early.blocked_ns[ROLE_PRESENT] = 10;
        late.blocked_ns[ROLE_PRESENT] = 25;
        early.blocked_ns[ROLE_FORMS] = 9;
        late.blocked_ns[ROLE_FORMS] = 3;
        let d = late.blocked_since(&early);
        assert_eq!((d[ROLE_PRESENT], d[ROLE_FORMS], d[ROLE_GAME]), (15, 0, 0));
    }

    /// A role is registered when an engine thread of that role is in the registry; none of the others are.
    #[test]
    fn registered_roles_follow_the_registry() {
        let mut s = State::new();
        assert_eq!(registered_roles(&s), [false; ROLES]);
        s.threads.push(Thread::new(ROLE_PRESENT, 0, 0, ""));
        s.threads.push(Thread::new(reader_role(1), 0, 0, ""));
        s.threads.push(Thread::new(reader_role(1), 0, 0, ""));
        let reg = registered_roles(&s);
        for r in 0..ROLES {
            assert_eq!(reg[r], r == ROLE_PRESENT || r == reader_role(1), "{r}");
        }
    }

    /// The process CPU reading works on the test process (Win32 GetProcessTimes) and only grows.
    #[test]
    fn process_cpu_reading_is_available_and_grows() {
        let a = process_cpu_us_checked().expect("GetProcessTimes");
        let mut x = 0u64;
        for i in 0..2_000_000u64 {
            x = x.wrapping_add(i * i);
        }
        std::hint::black_box(x);
        assert!(process_cpu_us_checked().unwrap() >= a);
    }

    /// A blocked wait is booked to the thread's role and its site.
    #[test]
    fn a_wait_is_booked_to_its_role() {
        std::thread::spawn(|| {
            set_role(reader_role(2));
            let i = SITE_FEED_IDLE * ROLES + ROLE_READER0 + 2;
            let (n0, ns0) = (BLK_N[i].load(Ordering::Relaxed), BLK_NS[i].load(Ordering::Relaxed));
            blocked(SITE_FEED_IDLE, 1500);
            assert_eq!(BLK_N[i].load(Ordering::Relaxed), n0 + 1);
            assert_eq!(BLK_NS[i].load(Ordering::Relaxed), ns0 + 1500);
        })
        .join()
        .unwrap();
    }

    /// A window closes after `WINDOW` flips: its own mean and p99 are kept and it starts again; the CPU of the first window only sets the start.
    #[test]
    fn a_window_closes_after_its_flips() {
        let mut s = State::new();
        s.threads.push(Thread::new(ROLE_PRESENT, 0, 100, ""));
        for i in 0..WINDOW {
            s.fields[F_INTERVAL].rec(16_000_000 + i);
            s.flips += 1;
        }
        close_window(&mut s, 1_000, &[400]);
        assert_eq!(s.fields[F_INTERVAL].last.2, WINDOW);
        assert_eq!(s.fields[F_INTERVAL].win.count(), 0);
        assert_eq!(s.fields[F_INTERVAL].run.count(), WINDOW);
        assert!((s.fields[F_INTERVAL].last.0 - 16_000_029.5).abs() < 1.0);
        assert_eq!(s.cpu_flips_total, 0, "the first window only sets the start");
        for _ in 0..WINDOW {
            s.flips += 1;
        }
        close_window(&mut s, 7_000, &[1_400]);
        assert_eq!((s.proc_cpu_total, s.cpu_flips_total), (6_000, WINDOW));
        assert_eq!(s.role_cpu_total[ROLE_PRESENT], 1_000);
    }
    /// K11: the completion thread has a role of its own, after every earlier role (nothing that was numbered moves: the roles before it keep
    /// their index and name, a reader is still `ROLE_READER0 + slot`), and the new idle site is named.
    #[test]
    fn k11_the_completion_role_is_last_and_changes_no_earlier_index() {
        assert_eq!(ROLE_COMPLETE, ROLES - 1);
        assert_eq!(ROLE_COMPLETE, ROLE_READER0 + MAX_QUEUES);
        assert_eq!(ROLE_NAMES[ROLE_COMPLETE], "complete");
        assert_eq!((ROLE_GAME, ROLE_PRESENT, ROLE_FORMS, ROLE_OTHER, ROLE_READER0), (0, 1, 2, 3, 4));
        assert_eq!((ROLE_NAMES[0], ROLE_NAMES[1], ROLE_NAMES[2], ROLE_NAMES[3], ROLE_NAMES[4]), ("game", "present", "forms", "other", "reader_q0"));
        for slot in 0..MAX_QUEUES {
            assert_eq!(reader_role(slot), 4 + slot);
            assert_eq!(ROLE_NAMES[reader_role(slot)], format!("reader_q{slot}"));
        }
        assert_eq!(SITE_NAMES[SITE_COMPLETE_IDLE], "complete_idle");
        assert_eq!(SITE_COMPLETE_IDLE, SITES - 1);
        assert_eq!(SITE_NAMES[SITE_FEED_IDLE], "feed_idle", "the sites before it keep their place");
    }

    /// K11: the completion thread's idle wait is booked to its role at its own site.
    #[test]
    fn k11_the_completion_threads_idle_time_is_booked_to_its_role() {
        let before = snapshot();
        std::thread::spawn(|| {
            set_role(ROLE_COMPLETE);
            blocked(SITE_COMPLETE_IDLE, 2_500);
            blocked(SITE_COMPLETE_IDLE, 500);
        })
        .join()
        .unwrap();
        let d = snapshot().blocked_since(&before);
        // (At least: another test may run the completion loop in the same process at the same time.)
        assert!(d[ROLE_COMPLETE] >= 3_000, "{}", d[ROLE_COMPLETE]);
        let i = SITE_COMPLETE_IDLE * ROLES + ROLE_COMPLETE;
        assert!(BLK_N[i].load(Ordering::Relaxed) >= 2);
        assert!(BLK_NS[i].load(Ordering::Relaxed) >= 3_000);
        // The same ns is in no other role's row of that site (a reader's row of the site is its own).
        let other = SITE_COMPLETE_IDLE * ROLES + reader_role(3);
        assert_eq!(BLK_N[other].load(Ordering::Relaxed), 0, "no reader waits at the completion site");
    }

    /// K11: a thread registered with a name has its own CPU time per window and in total; the first window only sets the start (as for the
    /// roles); an unnamed thread has no row of its own. Two named threads of the role "other" are told apart.
    #[test]
    fn k11_named_threads_keep_their_own_cpu_time() {
        let mut s = State::new();
        s.threads.push(Thread::new(ROLE_COMPLETE, 0, 100, "nframe-complete"));
        s.threads.push(Thread::new(ROLE_OTHER, 0, 50, "img-reaper"));
        s.threads.push(Thread::new(ROLE_OTHER, 0, 10, ""));
        s.flips = WINDOW;
        close_window(&mut s, 1_000, &[400, 150, 40]);
        assert_eq!(s.cpu_flips_total, 0, "the first window only sets the start");
        assert_eq!(s.threads.iter().map(|t| t.total_us).collect::<Vec<_>>(), vec![0, 0, 0]);
        s.flips += WINDOW;
        close_window(&mut s, 5_000, &[1_400, 350, 100]);
        assert_eq!(s.threads.iter().map(|t| t.total_us).collect::<Vec<_>>(), vec![1_000, 200, 60]);
        assert_eq!(s.threads.iter().map(|t| t.win_us).collect::<Vec<_>>(), vec![1_000, 200, 60]);
        assert_eq!(s.role_cpu_total[ROLE_COMPLETE], 1_000);
        assert_eq!(s.role_cpu_total[ROLE_OTHER], 260, "the role is the sum of its threads, named or not");
        s.flips += WINDOW;
        close_window(&mut s, 6_000, &[1_500, 400, 100]);
        assert_eq!(s.threads.iter().map(|t| t.total_us).collect::<Vec<_>>(), vec![1_100, 250, 60]);
        assert_eq!(s.threads.iter().map(|t| t.win_us).collect::<Vec<_>>(), vec![100, 50, 0]);
    }
}
