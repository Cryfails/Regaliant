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
//! With the classifier on (`DS_PROFILE_GUEST=3`) two more hooks stamp jobs
//! (`putback_hook`: a take found a job's condition false and puts it back;
//! `true_hook`: a take found all of a job's conditions true), so that a
//! starve-ending submit can say when the job that made it was first seen and
//! when its condition was first seen true (`note_job`, the window line of
//! `status`). Both are installed only with `DS_PROFILE_GUEST=3`.

use parking_lot::Mutex;
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The three hooks are in place (`titlefix::apply`).
static READY: AtomicBool = AtomicBool::new(false);
/// A worker is the watcher.
static WATCHED: AtomicBool = AtomicBool::new(false);
/// [sleeps, ns asleep, watcher changes, failed takes, jobs run after a
/// sleep, jobs run, the workers' own cycles in streaks that ended in a job
/// (`DS_IDLE_CENSUS=1`: polling, watching and the sleeps' overhead)].
static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Starve-ending submit classifier (`DS_PROFILE_GUEST=3`), see
/// `note_starved_submit`. [0] submits ending a wait, [1] of them under
/// 300 us, [2] same thread as the previous submitter (starved ones), then per
/// class (S1, S2, B in an HLE wait, B work or spin, L, X) a count at 3+2c and
/// a sum of ages (us) at 4+2c, [15] S sleep overlap sum, [16] S sum of
/// (submit - last wake), [17..20) its bins under 100 / 100-300 / over 300 us,
/// [20] L sum of (run_at - wait start).
static CLASS: [AtomicU64; 24] = [const { AtomicU64::new(0) }; 24];
const RING: usize = 12;

thread_local! {
    /// (from, to, tag) in process_time_us; tag 0: a jobidle sleep, 1: an HLE
    /// wait. `to == 0`: empty.
    static MARKS: [Cell<(u64, u64, u8)>; RING] = const { [const { Cell::new((0, 0, 0)) }; RING] };
    static NEXT: Cell<usize> = const { Cell::new(0) };
    /// When this thread last began a job (0: never one).
    static RUN_AT: Cell<u64> = const { Cell::new(0) };
    /// The job this thread began last and its stamps from the job table (job,
    /// first seen, first seen true, condition address).
    static RUN_JOB: Cell<[u64; 4]> = const { Cell::new([0; 4]) };
}

/// `DS_PROFILE_GUEST=3` only (set by `guestprof::start`): mode 2 keeps no
/// marks and does not classify.
pub static CLASSIFY: AtomicBool = AtomicBool::new(false);

#[inline]
pub fn classify() -> bool {
    CLASSIFY.load(Ordering::Relaxed)
}

#[inline]
fn mode() -> bool {
    classify()
}

/// Keeps a (from, to) span of this thread (`tag` 0: sleep, 1: HLE wait).
pub fn mark(from: u64, to: u64, tag: u8) {
    let n = NEXT.with(|c| {
        let n = c.get();
        c.set(if n + 1 == RING { 0 } else { n + 1 });
        n
    });
    MARKS.with(|m| m[n].set((from, to.max(1), tag)));
}

/// The graphics queue's submit that ends a starved wait that began at
/// `at_us`: classifies the submitting thread from its own marks. Runs under
/// the queue's pending lock: thread-local reads and relaxed adds only.
pub fn note_starved_submit(at_us: u64, same_thread: bool) {
    let now = crate::hle::kernel::time::process_time_us();
    let age = now.saturating_sub(at_us);
    CLASS[0].fetch_add(1, Ordering::Relaxed);
    if age < 300 {
        CLASS[1].fetch_add(1, Ordering::Relaxed);
        return;
    }
    if same_thread {
        CLASS[2].fetch_add(1, Ordering::Relaxed);
    }
    let run_at = RUN_AT.with(Cell::get);
    let (mut sleep_ov, mut hle_ov, mut last_end, mut any) = (0u64, 0u64, 0u64, false);
    MARKS.with(|m| {
        for e in m.iter() {
            let (f, t, tag) = e.get();
            if t == 0 {
                continue;
            }
            let ov = t.min(now).saturating_sub(f.max(at_us));
            if tag == 0 {
                any = true;
                sleep_ov += ov;
                if t <= now && t > last_end {
                    last_end = t;
                }
            } else {
                hle_ov += ov;
            }
        }
    });
    let class = if run_at == 0 && !any {
        5
    } else if sleep_ov > 0 {
        let since = now.saturating_sub(last_end);
        CLASS[15].fetch_add(sleep_ov, Ordering::Relaxed);
        CLASS[16].fetch_add(since, Ordering::Relaxed);
        CLASS[if since < 100 { 17 } else if since < 300 { 18 } else { 19 }].fetch_add(1, Ordering::Relaxed);
        if last_end <= run_at { 0 } else { 1 }
    } else if run_at < at_us {
        if hle_ov > 0 { 2 } else { 3 }
    } else {
        CLASS[20].fetch_add(run_at - at_us, Ordering::Relaxed);
        4
    };
    CLASS[3 + 2 * class].fetch_add(1, Ordering::Relaxed);
    CLASS[4 + 2 * class].fetch_add(age, Ordering::Relaxed);
    note_job(at_us, now, run_at != 0);
}

/// Marks a condition address that is code (a callback), not data.
const CODE_BIT: u64 = 1 << 63;
const JT: usize = 2048;
/// Jobs seen by the take's put-back and true hooks while the classifier is
/// on: [job, first seen (process_time_us), first seen true (0: not yet),
/// condition address (`cond_addr`) at the first put-back]. A job's entry ends
/// when a worker runs it (`run_hook` copies the stamps to its thread). Racy
/// by design (diagnosis only: a torn entry is a lost sample).
static JOBS: [[AtomicU64; 4]; JT] = [const { [const { AtomicU64::new(0) }; 4] }; JT];
/// The title's image (base, size), for eboot offsets in the report.
static IMAGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Starves since the last `status`.
#[derive(Default)]
struct Window {
    starves: u64,
    /// The submitter was not in a job, or its job was never stamped.
    unstamped: u64,
    /// Stamped, but never seen true.
    no_true: u64,
    /// us: (first seen to submit), (true to submit), (wait start to true).
    seen_to_submit: Vec<i64>,
    true_to_submit: Vec<i64>,
    start_to_true: Vec<i64>,
    late: u64,
    addrs: HashMap<u64, u64>,
}

static WINDOW: Mutex<Option<Window>> = Mutex::new(None);

/// The title's image, for the report.
pub fn set_image(base: u64, len: usize) {
    IMAGE[0].store(base, Ordering::Relaxed);
    IMAGE[1].store(len as u64, Ordering::Relaxed);
}

/// The table entry of `job`, else a free one (its key is not written).
fn find(job: u64) -> &'static [AtomicU64; 4] {
    let h = ((job >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 53) as usize;
    let mut free = None;
    for k in 0..8 {
        let e = &JOBS[(h + k) % JT];
        let key = e[0].load(Ordering::Relaxed);
        if key == job {
            return e;
        }
        if key == 0 && free.is_none() {
            free = Some(e);
        }
    }
    free.unwrap_or(&JOBS[h])
}

fn rd(a: u64) -> u64 {
    unsafe { (a as *const u64).read_unaligned() }
}

/// What a job's first unmet condition tests: a data address (`+0xa8`, then
/// `+0xc0`: pointers to the value, cleared once met), else the callback's
/// code (`+0xd8`, `+0xe0`, `+0xe8`: this, function or vtable offset | 1,
/// adjustment).
fn cond_addr(job: u64) -> u64 {
    let (a, b) = (rd(job + 0xa8), rd(job + 0xc0));
    if a != 0 {
        return a;
    }
    if b != 0 {
        return b;
    }
    let (this, mut f, adj) = (rd(job + 0xd8), rd(job + 0xe0), rd(job + 0xe8));
    if this == 0 && f == 0 {
        return 0;
    }
    if f & 1 != 0 {
        // Virtual: follow the vtable only if the object is not near null and
        // its vtable is in the title's image (else keep the raw offset).
        let obj = this.wrapping_add(adj);
        if obj < 0x10000 {
            return f | CODE_BIT;
        }
        let vt = rd(obj);
        if vt.wrapping_sub(IMAGE[0].load(Ordering::Relaxed)) >= IMAGE[1].load(Ordering::Relaxed) {
            return f | CODE_BIT;
        }
        f = rd(vt.wrapping_add(f - 1));
    }
    f | CODE_BIT
}

/// How often each stamp hook ran: put-back, all-true, test entry, scan true,
/// release true (the report's "hook fires").
static FIRES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// A guest pointer worth reading (not near null, inside the user range).
fn plausible(a: u64) -> bool {
    (0x10000..0x7fff_ffff_0000).contains(&a)
}

/// First sight of `job` (not put back): stamps it with its condition.
fn stamp_seen(job: u64) {
    let e = find(job);
    if e[0].load(Ordering::Relaxed) == job && e[2].load(Ordering::Relaxed) == 0 {
        return;
    }
    e[2].store(0, Ordering::Relaxed);
    e[1].store(crate::hle::kernel::time::process_time_us().max(1), Ordering::Relaxed);
    e[3].store(cond_addr(job), Ordering::Relaxed);
    e[0].store(job, Ordering::Release);
}

/// The first time `job` is seen with every condition true: stamps when.
fn stamp_true(job: u64) {
    let now = crate::hle::kernel::time::process_time_us().max(1);
    let e = find(job);
    if e[0].load(Ordering::Acquire) == job {
        let _ = e[2].compare_exchange(0, now, Ordering::Relaxed, Ordering::Relaxed);
    } else {
        // Never put back: it was ready when first seen.
        e[1].store(now, Ordering::Relaxed);
        e[2].store(now, Ordering::Relaxed);
        e[3].store(0, Ordering::Relaxed);
        e[0].store(job, Ordering::Release);
    }
}

/// A take found the condition of the job in r13 false and puts it back
/// (eboot+0x83bda0): the first time stamps it.
pub extern "sysv64" fn putback_hook(regs: *const u64, _: u32) {
    if !classify() {
        return;
    }
    FIRES[0].fetch_add(1, Ordering::Relaxed);
    stamp_seen(unsafe { *regs.add(13) });
}

/// A take found every condition of the job in r13 true (eboot+0x83bd40,
/// before the worker mask test): the first time stamps when.
pub extern "sysv64" fn true_hook(regs: *const u64, _: u32) {
    if !classify() {
        return;
    }
    FIRES[1].fetch_add(1, Ordering::Relaxed);
    stamp_true(unsafe { *regs.add(13) });
}

/// The entry of the second condition test (eboot+0x83a600, rsi the job):
/// a job without an entry is first seen now.
pub extern "sysv64" fn test_hook(regs: *const u64, _: u32) {
    if !classify() {
        return;
    }
    FIRES[2].fetch_add(1, Ordering::Relaxed);
    let job = unsafe { *regs.add(6) };
    if !plausible(job) {
        return;
    }
    let e = find(job);
    if e[0].load(Ordering::Acquire) != job {
        stamp_seen(job);
    }
}

/// The scan callback after the second test returned true (eboot+0x83d6f8,
/// the job at [rbx]): the first time stamps when.
pub extern "sysv64" fn scan_true_hook(regs: *const u64, _: u32) {
    if !classify() {
        return;
    }
    FIRES[3].fetch_add(1, Ordering::Relaxed);
    let slot = unsafe { *regs.add(3) };
    if !plausible(slot) {
        return;
    }
    let job = rd(slot);
    if plausible(job) {
        stamp_true(job);
    }
}

/// The release path after the second test (eboot+0x83b1c0, the job at
/// [rbp-38h]); true only if r13b is not 0.
pub extern "sysv64" fn release_true_hook(regs: *const u64, _: u32) {
    if !classify() {
        return;
    }
    FIRES[4].fetch_add(1, Ordering::Relaxed);
    if unsafe { *regs.add(13) } & 0xff == 0 {
        return;
    }
    let bp = unsafe { *regs.add(5) };
    if !plausible(bp) {
        return;
    }
    let job = rd(bp - 0x38);
    if plausible(job) {
        stamp_true(job);
    }
}

/// The submit (now) that ends a starved wait that began at `at_us`: what the
/// stamps of the job this thread runs say. Under the queue's pending lock.
fn note_job(at_us: u64, now: u64, in_job: bool) {
    let mut g = WINDOW.lock();
    let w = g.get_or_insert_with(Window::default);
    w.starves += 1;
    let [job, seen, truth, cond] = RUN_JOB.with(Cell::get);
    if !in_job || job == 0 || (seen == 0 && truth == 0) {
        w.unstamped += 1;
        return;
    }
    let first = if seen != 0 { seen } else { truth };
    w.seen_to_submit.push(now.saturating_sub(first) as i64);
    if cond != 0 {
        *w.addrs.entry(cond).or_insert(0) += 1;
    }
    if truth == 0 {
        w.no_true += 1;
        return;
    }
    w.true_to_submit.push(now.saturating_sub(truth) as i64);
    w.start_to_true.push(truth as i64 - at_us as i64);
    if truth > at_us {
        w.late += 1;
    }
}

fn pct(v: &[i64], p: usize) -> i64 {
    v.get((v.len().saturating_sub(1) * p) / 100).copied().unwrap_or(0)
}

fn addr_name(a: u64) -> String {
    let (base, len) = (IMAGE[0].load(Ordering::Relaxed), IMAGE[1].load(Ordering::Relaxed));
    let (raw, code) = (a & !CODE_BIT, a & CODE_BIT != 0);
    let off = (raw.wrapping_sub(base) < len).then(|| raw - base);
    match (code, off) {
        (true, Some(o)) => format!("eboot+{o:#x}"),
        (true, None) => format!("code {raw:#x}"),
        (false, Some(o)) => format!("guest {raw:#x} (eboot+{o:#x})"),
        (false, None) => format!("guest {raw:#x}"),
    }
}

/// The window line (starves since the previous report); it ends the window.
fn window_line() -> String {
    let Some(mut w) = WINDOW.lock().take() else {
        return "    starve job stamps: no starves in this window\n".to_string();
    };
    for v in [&mut w.seen_to_submit, &mut w.true_to_submit, &mut w.start_to_true] {
        v.sort_unstable();
    }
    let ms = |v: &[i64]| format!("p50 {} p90 {} us (n {})", pct(v, 50), pct(v, 90), v.len());
    let mut top: Vec<(u64, u64)> = w.addrs.into_iter().collect();
    top.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let tops: Vec<String> = top.iter().take(5).map(|(a, n)| format!("{} x{n}", addr_name(*a))).collect();
    format!(
        "    starve job stamps (window since the last status): {} starves, {} without a stamp, {} never seen true\n      first seen to submit {}\n      condition true to submit {}\n      wait start to condition true {} (negative: true before the wait began)\n      condition true after the GPU end of submission 5 (the wait start): {:.1}% ({} of {})\n      top condition addresses: {}\n",
        w.starves,
        w.unstamped,
        w.no_true,
        ms(&w.seen_to_submit),
        ms(&w.true_to_submit),
        ms(&w.start_to_true),
        100.0 * w.late as f64 / w.true_to_submit.len().max(1) as f64,
        w.late,
        w.true_to_submit.len(),
        if tops.is_empty() { "none".to_string() } else { tops.join(", ") }
    )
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
    let t = std::time::Instant::now();
    let m = mode();
    let from = if m { crate::hle::kernel::time::process_time_us() } else { 0 };
    crate::thread::short_sleep(std::time::Duration::from_micros(crate::gpu::tune::job_sleep().max(1)));
    if m {
        mark(from, crate::hle::kernel::time::process_time_us(), 0);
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
pub extern "sysv64" fn run_hook(regs: *const u64, _: u32) {
    if mode() {
        RUN_AT.with(|c| c.set(crate::hle::kernel::time::process_time_us().max(1)));
        // (r15: the job. Its table entry ends here; the thread keeps the stamps.)
        let job = unsafe { *regs.add(15) };
        let e = find(job);
        // (Only a matching entry is freed: a miss can return another job's.)
        let stamps = if e[0].load(Ordering::Acquire) == job {
            let s = [job, e[1].load(Ordering::Relaxed), e[2].load(Ordering::Relaxed), e[3].load(Ordering::Relaxed)];
            e[0].store(0, Ordering::Release);
            s
        } else {
            [job, 0, 0, 0]
        };
        RUN_JOB.with(|c| c.set(stamps));
    }
    crate::placement::note(&|| crate::log::thread_name());
    if crate::gpu::tune::job_idle() != 0 {
        STATS[5].fetch_add(1, Ordering::Relaxed);
    }
    let st = STREAK.with(Cell::get);
    if st.since == 0 && st.watching == 0 {
        return;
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
    let c: Vec<u64> = CLASS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let classes = if mode() { class_line(&c) + &window_line() + &fires_line() } else { String::new() };
    format!(
        "    idle job workers (`tune job_idle` {} us, `job_sleep` {} us, `job_watch` {} us): {} failed takes, {} sleeps ({:.1} s asleep), {} jobs run ({} after a sleep), {} watches{census}\n{classes}",
        crate::gpu::tune::job_idle(),
        crate::gpu::tune::job_sleep(),
        crate::gpu::tune::job_watch(),
        v[3],
        v[0],
        v[1] as f64 / 1e9,
        v[5],
        v[4],
        v[2]
    )
}

/// How often each of the five stamp hooks fired (cumulative).
fn fires_line() -> String {
    let f: Vec<u64> = FIRES.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    format!("    stamp hook fires: put-back {}, all-true {}, test entry {}, scan true {}, release true {}
", f[0], f[1], f[2], f[3], f[4])
}

/// The classifier's cumulative line (the test diffs it around each dump).
fn class_line(c: &[u64]) -> String {
    let starved: u64 = (0..6).map(|i| c[3 + 2 * i]).sum();
    let names = ["S1 slept in wait, took job", "S2 slept inside job", "B1 HLE wait inside job", "B2 work or spin", "L late take", "X not a worker"];
    let mut s = format!("    starve-ending submits: {} (under 300 us {}, over {}; same thread as previous {})\n", c[0], c[1], starved, c[2]);
    for (i, n) in names.iter().enumerate() {
        let (k, a) = (c[3 + 2 * i], c[4 + 2 * i]);
        s.push_str(&format!("      {n}: {k} ({:.1}%), mean age {:.0} us\n", 100.0 * k as f64 / starved.max(1) as f64, a as f64 / k.max(1) as f64));
    }
    let sn = (c[3] + c[5]).max(1) as f64;
    s.push_str(&format!(
        "      S sleep overlap mean {:.0} us, since last wake mean {:.0} us (under 100 us {}, 100-300 us {}, over 300 us {}); L late-take mean {:.0} us\n",
        c[15] as f64 / sn,
        c[16] as f64 / sn,
        c[17],
        c[18],
        c[19],
        c[20] as f64 / c[11].max(1) as f64
    ));
    s
}
