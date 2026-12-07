//! The title's job workers when they find nothing to run (PPSA01341
//! 01.007.000). BPE's job system keeps jobs whose conditions do not hold yet
//! in its queues: a worker's take (eboot+0x83b880) claims such a job, tests
//! it and puts it back, which raises every eligible worker's job counters
//! again, so the workers' wait for work (eboot+0x83b640) returns at once and
//! they take again. On a console the title has its cores to itself; here its
//! 13 workers keep ~12.9 logical CPUs busy at the courtyard gate, 85% of it
//! in those takes and 1% in the wait (guest profile, FINDINGS.md
//! 2026-10-21), beside the GPU front end's threads and the title's own audio
//! jobs.
//!
//! With `tune job_idle <us>` (0: off, the title's own polling), a worker that
//! found nothing to run for that long (failed takes, or polling in the wait)
//! sleeps `tune job_sleep` us before each further look (~0.5 ms here: the
//! timer's granularity), except one such worker, the watcher, which keeps
//! looking without sleeps for up to `tune job_watch` us (0: no watcher; jobs
//! carry masks of the workers that may run them, so the watch rotates): work
//! that arrives is taken at once, and the sleepers add hands within a sleep.
//! Three hooks
//! (`titlefix`): `take_hook` at the end of a take's pass over one queue (the
//! last queue's end is a failed take), `wait_hook` where the wait's scan
//! found nothing, `run_hook` where the worker runs a job (it is busy again).
//!
//! The native line's wakes (`DS_JOB_WAKE`, NATIVE-FINDINGS.md 2026-12-07): a
//! sleeping worker is woken when work may have come instead of one worker
//! watching. A worker that starts a job wakes one sleeper (the jobs a job's
//! end made runnable, or a burst, are taken by more hands at once, each taking
//! one waking the next), and so does the GPU's label landing in guest memory
//! (`cp::native_guest_write`, the jobs waiting on it). The watcher kept one
//! worker looking without sleeps at all times: with the wakes instead the
//! workers use 82 ms of CPU a flip against 100 (six pairs of walks on a 6-core
//! PC's 12 logical CPUs), the rates the same (40.2 flips a second either way);
//! without the watcher and without wakes, the arrivals' window ran 4-6% slower.
//! Wakes at the title's job pushes and a short watch after a job were tried
//! and not kept (NATIVE-TRIED.md 2026-12-07).

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::OnceLock;

/// The three hooks are in place (`titlefix::apply`).
static READY: AtomicBool = AtomicBool::new(false);
/// A worker is the watcher.
static WATCHED: AtomicBool = AtomicBool::new(false);
/// [sleeps, ns asleep, watcher changes, failed takes, jobs run after a
/// sleep, jobs run, the workers' own cycles in streaks that ended in a job
/// (`DS_IDLE_CENSUS=1`: polling, watching and the sleeps' overhead), wakes
/// sent at a job's run, at a label, sleeps ended by a wake, and wakes left
/// out while a worker was looking (`wake_idle`)].
static STATS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

/// The workers looking for work, awake: in a streak without work that has not
/// slept yet (its first `job_idle` us).
static LOOKING: AtomicU32 = AtomicU32::new(0);

/// No sleeper woken while a worker is looking (it takes what came itself):
/// ~15% fewer wakes, the title's job workers ~2-3 of ~82 ms a flip less, the
/// rates the same (NATIVE-FINDINGS.md 2026-12-07). `DS_JOB_WAKE_IDLE=0`:
/// every wake sent.
fn wake_idle() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_JOB_WAKE_IDLE").ok().as_deref() != Some("0"))
}

/// A wake asked for: left out while a worker is looking (`wake_idle`).
fn wake_wanted() -> bool {
    if wake_idle() && LOOKING.load(Ordering::Relaxed) != 0 {
        STATS[10].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    true
}

/// `DS_JOB_WAKE`: 2 (the default) sleepers woken at a job's run and at the
/// GPU's labels, 1 at a job's run only, 0 none (the watcher's alone).
fn wake_mode() -> u32 {
    static M: OnceLock<u32> = OnceLock::new();
    *M.get_or_init(|| std::env::var("DS_JOB_WAKE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// The workers asleep in `nothing_found`, a bit each by slot, each slot's
/// event, and the slots given out.
static ASLEEP: AtomicU64 = AtomicU64::new(0);
static WAKERS: [OnceLock<crate::thread::Waker>; 64] = [const { OnceLock::new() }; 64];
static SLOTS: AtomicU32 = AtomicU32::new(0);

thread_local! {
    /// This worker's slot (u32::MAX: none yet; 64: none left).
    static SLOT: Cell<u32> = const { Cell::new(u32::MAX) };
}

/// This worker's slot and its event, given out at its first sleep.
fn my_slot() -> Option<u32> {
    let mut s = SLOT.with(Cell::get);
    if s == u32::MAX {
        let n = SLOTS.fetch_add(1, Ordering::Relaxed);
        s = if n < 64 {
            let _ = WAKERS[n as usize].set(crate::thread::Waker::new());
            n
        } else {
            64
        };
        SLOT.with(|c| c.set(s));
    }
    (s < 64).then_some(s)
}

/// One sleeping worker woken (the lowest slot asleep), if any sleeps; `why`
/// the stat it counts in.
fn wake_one(why: usize) {
    let mut a = ASLEEP.load(Ordering::Acquire);
    while a != 0 {
        let b = a.trailing_zeros();
        match ASLEEP.compare_exchange_weak(a, a & !(1u64 << b), Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => {
                if let Some(w) = WAKERS[b as usize].get() {
                    w.wake();
                }
                STATS[why].fetch_add(1, Ordering::Relaxed);
                return;
            }
            Err(x) => a = x,
        }
    }
}

/// The GPU's results landed in guest memory (a label, `cp::native_guest_write`):
/// a job waiting on them may run now.
pub fn wake_label() {
    if wake_mode() >= 2 && ASLEEP.load(Ordering::Relaxed) != 0 && wake_wanted() {
        wake_one(8);
    }
}

/// A worker's streak without work.
#[derive(Clone, Copy, Default)]
struct Streak {
    /// Its start (TSC; 0: no streak).
    since: u64,
    /// When this worker became the watcher (TSC; 0: it is not).
    watching: u64,
    /// It slept in this streak.
    slept: bool,
    /// Its own cycles at the streak's start (`DS_IDLE_CENSUS=1`).
    cycles: u64,
}

thread_local! {
    static STREAK: Cell<Streak> = const { Cell::new(Streak { since: 0, watching: 0, slept: false, cycles: 0 }) };
}

/// Called once the hooks are installed.
pub fn enable() {
    READY.store(true, Ordering::Release);
}

fn ticks_per_us() -> u64 {
    static T: AtomicU64 = AtomicU64::new(0);
    let t = T.load(Ordering::Relaxed);
    if t != 0 {
        return t;
    }
    let t = (crate::hle::kernel::time::tsc_hz() / 1_000_000).max(1);
    T.store(t, Ordering::Relaxed);
    t
}

/// This worker found nothing to run: starts its streak, or once the streak
/// is `job_idle` us old sleeps (or watches).
fn nothing_found() {
    let budget = crate::gpu::tune::job_idle();
    if budget == 0 || !READY.load(Ordering::Relaxed) {
        return;
    }
    let now = unsafe { core::arch::x86_64::_rdtsc() };
    let mut st = STREAK.with(Cell::get);
    if st.since == 0 {
        st.since = now;
        LOOKING.fetch_add(1, Ordering::Relaxed);
        if crate::gpu::threadcpu::idle_census() {
            st.cycles = crate::gpu::threadcpu::own_cycles();
        }
        STREAK.with(|c| c.set(st));
        return;
    }
    let tpu = ticks_per_us();
    let watch = crate::gpu::tune::job_watch();
    if st.watching != 0 {
        if now.wrapping_sub(st.watching) < watch * tpu {
            return;
        }
        // Its watch is over: it sleeps, and the next idle worker to look
        // takes the watch (this one too after its sleep).
        WATCHED.store(false, Ordering::Release);
        st.watching = 0;
        STREAK.with(|c| c.set(st));
    } else if now.wrapping_sub(st.since) < budget * tpu {
        return;
    } else if watch != 0 && WATCHED.compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
        st.watching = now;
        STREAK.with(|c| c.set(st));
        STATS[2].fetch_add(1, Ordering::Relaxed);
        return;
    }
    if !st.slept {
        LOOKING.fetch_sub(1, Ordering::Relaxed);
    }
    let t = std::time::Instant::now();
    let d = std::time::Duration::from_micros(crate::gpu::tune::job_sleep().max(1));
    match my_slot().filter(|_| wake_mode() > 0) {
        Some(s) => {
            ASLEEP.fetch_or(1u64 << s, Ordering::AcqRel);
            let woken = WAKERS[s as usize].get().is_some_and(|w| crate::thread::sleep_or_wake(d, w));
            ASLEEP.fetch_and(!(1u64 << s), Ordering::AcqRel);
            if woken {
                STATS[9].fetch_add(1, Ordering::Relaxed);
            }
        }
        None => crate::thread::short_sleep(d),
    }
    STATS[0].fetch_add(1, Ordering::Relaxed);
    STATS[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    if !st.slept {
        st.slept = true;
        STREAK.with(|c| c.set(st));
    }
}

/// The end of a take's pass over one queue (r15: the queue, [rbp-0A0h]: the
/// end of the queues): after the last one the take failed.
pub extern "sysv64" fn take_hook(regs: *const u64, _: u32) {
    if crate::gpu::tune::job_idle() == 0 {
        return;
    }
    let r = unsafe { std::slice::from_raw_parts(regs, 16) };
    let end = unsafe { ((r[5] - 0xA0) as *const u64).read() };
    if r[15].wrapping_add(0x9220) == end {
        STATS[3].fetch_add(1, Ordering::Relaxed);
        nothing_found();
    }
}

/// The wait's scan found no work for this worker.
pub extern "sysv64" fn wait_hook(_: *const u64, _: u32) {
    nothing_found();
}

/// The worker runs a job: its streak ends (a watcher stops watching).
pub extern "sysv64" fn run_hook(_: *const u64, _: u32) {
    crate::placement::note(&|| crate::log::thread_name());
    if crate::gpu::tune::job_idle() != 0 {
        STATS[5].fetch_add(1, Ordering::Relaxed);
        if wake_mode() > 0 && ASLEEP.load(Ordering::Relaxed) != 0 && wake_wanted() {
            wake_one(7);
        }
    }
    let st = STREAK.with(Cell::get);
    if st.since == 0 && st.watching == 0 {
        return;
    }
    if st.since != 0 && !st.slept {
        LOOKING.fetch_sub(1, Ordering::Relaxed);
    }
    if st.watching != 0 {
        WATCHED.store(false, Ordering::Release);
    }
    if st.slept {
        STATS[4].fetch_add(1, Ordering::Relaxed);
    }
    if st.since != 0 && crate::gpu::threadcpu::idle_census() {
        STATS[6].fetch_add(crate::gpu::threadcpu::own_cycles().wrapping_sub(st.cycles), Ordering::Relaxed);
    }
    STREAK.with(|c| c.set(Streak::default()));
}

/// For the status report.
pub fn status() -> String {
    if !READY.load(Ordering::Relaxed) {
        return String::new();
    }
    let v: Vec<u64> = STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let census = if crate::gpu::threadcpu::idle_census() { format!(", {:.1} s of their CPU in streaks without work", crate::gpu::threadcpu::ms(v[6]) / 1000.0) } else { String::new() };
    format!(
        "    idle job workers (`tune job_idle` {} us, `job_sleep` {} us, `job_watch` {} us, `DS_JOB_WAKE` {}): {} failed takes, {} sleeps ({:.1} s asleep, {} ended by a wake), {} jobs run ({} after a sleep), {} watches, wakes sent {} at a job's run and {} at a label, {} left out while a worker looked{census}\n",
        crate::gpu::tune::job_idle(),
        crate::gpu::tune::job_sleep(),
        crate::gpu::tune::job_watch(),
        wake_mode(),
        v[3],
        v[0],
        v[1] as f64 / 1e9,
        v[9],
        v[5],
        v[4],
        v[2],
        v[7],
        v[8],
        v[10]
    )
}
