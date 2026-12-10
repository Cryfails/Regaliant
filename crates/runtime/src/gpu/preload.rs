//! The shader preload (2026-11-28, remade 2026-12-10): the pipelines the store holds binaries
//! for (the jobs recent sessions learned, by learned rank) are made live on many threads, while
//! the window shows "Preparing shaders" with a count, before the title starts; and again at every
//! level load, off the frame. A player's sessions made 3,200-5,200 stored pipelines at their first
//! use in play (each a first-use miss on a command processor) and compiled up to 462 mid-play; the
//! precompile at the session's start only stores (`precompile::early`), so a stored pipeline became
//! live at its first draw or dispatch.
//!
//! One pass per job (`process_job`): its translations are loaded from the translation cache and
//! each pipeline whose binaries are stored is made live the moment its translation is loaded, not
//! after every translation (two steps: the first ran 92-102 s over 11,039 jobs and hit the fixed
//! 90 s cap, the second made none of the 4,100-4,700 stored pipelines, lw-t8 of 2026-12-10). The
//! threads are sized from the CPUs the process may run on (`GetProcessAffinityMask`: 6 of the
//! machine's 20 in the live waves, which sized 20 threads from `available_parallelism`), the time
//! cap from the number of jobs the pass has (`time_cap_secs`), and the memory guard from this
//! process's own commit against what the machine can give (`headroom`), not a quarter of the
//! machine's memory kept free (a game and its guest memory hold that on their own: the background
//! made 0, 64 and 85 pipelines). What the cap, the time cap or the guard leaves is made live after
//! the first flip on low-priority `gpu-prep-preload-bg` threads (`background`), and again at each
//! level load the title announces (`level_load`: the jobs not done yet, the pipelines the cap
//! left), while the pipeline budget and the memory allow. A made pipeline is kept unused until
//! its first draw or dispatch, and no eviction takes it before it (`exec::PRELOADED`).
//!
//! A level load makes that level's own pipelines first (2026-12-10). The pipelines a draw or
//! dispatch uses while a level is loaded are recorded under it as jobs (`levelset`: programs by
//! code hash, graphics pipelines by their stages'), a PC engine's per-level pipeline set; at the
//! level's next load (`level_load`) the jobs of that set are listed first and made at normal
//! priority (`background`'s front queue: the gate's priority, the title's own CPUs left to it
//! by the thread count), then everything else at the lowest priority as before. A level with no
//! recorded set (a first visit, a store the launcher built) falls back to the whole-store pass.
//! A level loaded while the background still runs puts its set at the front of the running
//! queue.
//!
//! `DS_STARTUP_PRELOAD=0` skips all of it (`DS_LEVEL_PRELOAD=0` only the level loads). The window
//! closing, a time cap (`DS_STARTUP_PRELOAD_SECS`), a lost device or 64 failures in a row end it
//! early; a refused binary is compiled and counted. Nothing of it runs in a frame: a level load's
//! cost is the background threads' CPU, at the lowest priority, raised while a command processor
//! waits for a pipeline they make (`precompile::boost`).

use std::collections::{HashSet, VecDeque};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::exec::Preloaded;
use super::levelset::LevelJob;
use super::precompile::{Cand, PreJob};

/// The gate runs (`perfhud::note_shader` stays silent: the gate has its own frame).
pub static ACTIVE: AtomicBool = AtomicBool::new(false);
static STOP: AtomicBool = AtomicBool::new(false);
/// Why it stopped early: 1 the window closed, 2 the time cap, 3 the device was lost, 4 the driver
/// kept failing.
static WHY: AtomicU8 = AtomicU8::new(0);

fn stop(why: u8) {
    let _ = WHY.compare_exchange(0, why, Relaxed, Relaxed);
    STOP.store(true, Relaxed);
}

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

/// Why the gate is not run, None when it is: `headless` (no window), `DS_STARTUP_PRELOAD=0`, no
/// presentation window, no precompile (`tune precompile` under 2), or no GPU work.
pub fn skip_reason(headless: bool) -> Option<&'static str> {
    if super::native_frame::boot::down(super::native_frame::boot::Old::StartupPreload) {
        Some("native boot (DS_NATIVE_FRAME=1): the native store stands in")
    } else if headless {
        Some("headless")
    } else if std::env::var("DS_STARTUP_PRELOAD").ok().as_deref().map(str::trim) == Some("0") {
        Some("DS_STARTUP_PRELOAD=0")
    } else if crate::testmenu::preload_off() {
        Some("test menu: Startup shader preload Off")
    } else if !super::vk::present::active() {
        Some("no window")
    } else if super::tune::precompile() < 2 {
        Some("precompile below 2")
    } else if !super::exec::wanted() {
        Some("GPU work off")
    } else {
        None
    }
}

/// Host memory a live pipeline takes: 2.78 MiB made from binaries, about 0.5 MB through cache files.
fn each() -> u64 {
    if super::vk::ctx().pbin.is_some() { 2_914_877 } else { 500_000 }
}

/// How the machine's memory stands, and what this process holds of it.
#[derive(Clone, Copy)]
pub(crate) struct Mem {
    /// Physical memory of the machine.
    pub total: u64,
    /// Physical memory free or in the standby lists (`ullAvailPhys`).
    pub avail: u64,
    /// What this process can still commit (`ullAvailPageFile`: "the maximum amount of memory the
    /// current process can commit", MEMORYSTATUSEX; at most the machine's available commit).
    pub avail_commit: u64,
    /// What this process has committed (`PrivateUsage`, `GetProcessMemoryInfo`).
    pub process: u64,
}

/// The process's committed private bytes (0 when the call fails).
fn process_commit() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
    c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut c as *mut PROCESS_MEMORY_COUNTERS_EX as *mut PROCESS_MEMORY_COUNTERS, c.cb) };
    if ok == 0 { 0 } else { c.PrivateUsage as u64 }
}

fn mem_now() -> Mem {
    let mut st: windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    st.dwLength = std::mem::size_of::<windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX>() as u32;
    let process = process_commit();
    if unsafe { windows_sys::Win32::System::SystemInformation::GlobalMemoryStatusEx(&mut st) } != 0 {
        Mem { total: st.ullTotalPhys, avail: st.ullAvailPhys, avail_commit: st.ullAvailPageFile, process }
    } else {
        Mem { total: 16 << 30, avail: 4 << 30, avail_commit: 4 << 30, process }
    }
}

/// The bytes this process may still add: what the machine can give it (physical memory free and
/// commit available, less a reserve of a sixteenth of the machine's memory, 1 to 4 GiB, left to the
/// rest of the system), and what its own commit leaves of the machine's physical memory less that
/// reserve (a process committing past the machine's memory pages against itself). The earlier
/// rule kept a quarter of the machine's memory free whatever held it: the title's own memory
/// alone left 21 GiB free of 64 GiB, under the 16 GiB quarter plus one pipeline after the first
/// few, and the background made 0, 64 and 85 of 4,100-4,700.
pub(crate) fn headroom(m: &Mem) -> u64 {
    let reserve = (m.total / 16).clamp(1 << 30, 4 << 30);
    let machine = m.avail.min(m.avail_commit).saturating_sub(reserve);
    let own = m.total.saturating_sub(reserve).saturating_sub(m.process);
    machine.min(own)
}

/// One more pipeline may be made while the machine can give this process its memory.
fn memory_allows() -> bool {
    headroom(&mem_now()) >= each()
}

/// The most pipelines the gate makes live, and why: `DS_STARTUP_PRELOAD_MAX` if set; else the
/// smaller of `DS_STARTUP_PRELOAD_CAP_SHARE` percent (default 100) of the pipeline budget
/// (`exec::pipe_budget`) and what fits in the memory the machine can give this process (`headroom`).
fn cap() -> (usize, String) {
    if let Some(n) = env_u64("DS_STARTUP_PRELOAD_MAX") {
        return (n as usize, "DS_STARTUP_PRELOAD_MAX".into());
    }
    let share = env_u64("DS_STARTUP_PRELOAD_CAP_SHARE").unwrap_or(100);
    let budget = super::exec::pipe_budget();
    let by_budget = (budget as u64 * share / 100) as usize;
    let m = mem_now();
    let by_mem = (headroom(&m) / each()) as usize;
    let why = if by_mem < by_budget {
        format!("memory: {} MiB free of {} MiB, this process holds {} MiB", m.avail >> 20, m.total >> 20, m.process >> 20)
    } else {
        format!("{share}% of the pipeline budget {budget}")
    };
    (by_budget.min(by_mem), why)
}

/// The logical CPUs of a process affinity mask (0 when the mask is unknown: `parallelism`, what the
/// system reports, stands in).
pub(crate) fn cpus_of(process_mask: usize, parallelism: usize) -> usize {
    match process_mask.count_ones() as usize {
        0 => parallelism.max(1),
        n => n,
    }
}

/// What the system says of the processor groups and what this process may use of them
/// (`cpu_topology`; made-up ones in the tests).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CpuTopology {
    /// The active logical CPUs of each group, by group number (`GetActiveProcessorCount(group)`;
    /// empty: the query failed).
    pub active: Vec<u32>,
    /// The groups a thread of the process is assigned to (`GetProcessGroupAffinity`: "a group
    /// number is included in the array if a thread in the process is assigned to a processor in the
    /// group"; empty: the call failed).
    pub process_groups: Vec<u16>,
    /// The calling thread's group, the primary group `GetProcessAffinityMask` reports on from
    /// Windows 11 ("if hHandle specifies a handle to the current process, the function always uses
    /// the calling thread's primary group").
    pub primary: u16,
    /// The process affinity mask in the primary group; 0: unknown (the call failed, or it
    /// "returns zero for both affinity masks" for a process with threads explicitly placed in
    /// several groups).
    pub primary_mask: usize,
}

/// The logical CPUs the process may run on, over every group it is in: in the primary group the
/// process affinity mask's CPUs (at most the group's active ones), in each other group of
/// `process_groups` all its active CPUs (a multi-group process has no process-wide mask, "a
/// multi-group process's affinity cannot be modified using SetProcessAffinityMask": each thread
/// has its own, which a count taken before the threads exist cannot know). A group no thread
/// of the process is assigned to is not counted. With no group information (`active` empty) the
/// mask alone, as before; with none of that, `parallelism`.
pub(crate) fn cpus_of_groups(t: &CpuTopology, parallelism: usize) -> usize {
    let mut groups = t.process_groups.clone();
    groups.push(t.primary);
    groups.sort_unstable();
    groups.dedup();
    let mut n = 0usize;
    for g in groups {
        let Some(&active) = t.active.get(g as usize) else { continue };
        let here = if g == t.primary && t.primary_mask != 0 { t.primary_mask.count_ones().min(active) } else { active };
        n += here as usize;
    }
    if n == 0 {
        cpus_of(t.primary_mask, parallelism)
    } else {
        n
    }
}

/// The system's processor groups and this process's place in them (a handful of calls, once per
/// pass).
fn cpu_topology() -> CpuTopology {
    use windows_sys::Win32::Foundation::{GetLastError, ERROR_INSUFFICIENT_BUFFER};
    use windows_sys::Win32::System::SystemInformation::GROUP_AFFINITY;
    use windows_sys::Win32::System::Threading::{
        GetActiveProcessorCount, GetActiveProcessorGroupCount, GetCurrentProcess, GetCurrentThread, GetProcessAffinityMask, GetProcessGroupAffinity, GetThreadGroupAffinity,
    };
    let proc = unsafe { GetCurrentProcess() };
    let active: Vec<u32> = (0..unsafe { GetActiveProcessorGroupCount() }).map(|g| unsafe { GetActiveProcessorCount(g) }).collect();
    // (The array is as long as it says when it was too short: "sets the GroupCount parameter to
    // the number of elements required".)
    let mut count: u16 = 4;
    let mut arr = vec![0u16; count as usize];
    let mut ok = unsafe { GetProcessGroupAffinity(proc, &mut count, arr.as_mut_ptr()) } != 0;
    if !ok && unsafe { GetLastError() } == ERROR_INSUFFICIENT_BUFFER {
        arr = vec![0u16; count as usize];
        ok = unsafe { GetProcessGroupAffinity(proc, &mut count, arr.as_mut_ptr()) } != 0;
    }
    let process_groups = if ok {
        arr.truncate(count as usize);
        arr
    } else {
        Vec::new()
    };
    let mut ga: GROUP_AFFINITY = unsafe { std::mem::zeroed() };
    let primary = if unsafe { GetThreadGroupAffinity(GetCurrentThread(), &mut ga) } != 0 { ga.Group } else { 0 };
    let (mut mask, mut system) = (0usize, 0usize);
    let have = unsafe { GetProcessAffinityMask(proc, &mut mask, &mut system) } != 0;
    CpuTopology { active, process_groups, primary, primary_mask: if have { mask } else { 0 } }
}

/// The logical CPUs this process may run on, across its processor groups (`cpus_of_groups`). The
/// launcher pins the title to a few (6 of 20 in the live waves, 2026-12-10), where
/// `available_parallelism` reported the machine's (and, as `GetProcessAffinityMask`, only the
/// 64 or fewer of one group).
fn process_cpus() -> usize {
    cpus_of_groups(&cpu_topology(), std::thread::available_parallelism().map_or(4, |n| n.get()))
}

/// The gate's threads for `cpus` CPUs: two fewer (the present thread and the title's host), 2 to 20.
pub(crate) fn gate_threads(cpus: usize) -> usize {
    cpus.saturating_sub(2).clamp(2, 20)
}

/// The background workers' threads (after the first flip and at level loads, the title running on
/// the other CPUs) for `cpus` CPUs: a third of them, 1 to 6.
pub(crate) fn level_threads(cpus: usize) -> usize {
    (cpus / 3).clamp(1, 6)
}

/// CPU milliseconds one learned job takes to translate from the cache and make its pipelines:
/// the first step of lw-t8 (2026-12-10) loaded 11,039 jobs' translations in about 92 s on the 6
/// CPUs the process had (50 ms of CPU a job), the pipelines of a warm store 1.3 ms each; doubled.
const JOB_MS: u64 = 100;

/// The time cap, in seconds, of a pass over `jobs` jobs on `threads` threads: the pass's work
/// at `JOB_MS` a job, 30 s at least and 15 minutes at most (`DS_STARTUP_PRELOAD_SECS` sets it).
pub(crate) fn time_cap_secs(jobs: usize, threads: usize) -> u64 {
    (jobs as u64 * JOB_MS / threads.max(1) as u64 / 1000 + 1).clamp(30, 900)
}

/// What a thread of a pass did.
#[derive(Default)]
struct Stats {
    made: [u64; 2],
    had: u64,
    skipped: u64,
    failed: u64,
    streak: u32,
}

struct Alive<'a>(&'a AtomicUsize);
impl Drop for Alive<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Relaxed);
    }
}

/// Runs `work` over `items` on `threads` threads (named `gpu-prep-preload<n>`: the background
/// crash list applies, `pcache::background_thread`), while this thread draws the progress frame
/// every 100 ms and stops them when the window closes or `deadline` passes. `work` false: stop
/// everything. Each thread's own result is returned (no lock while working), with how many items were taken.
fn par_each<T: Sync, R: Default + Send>(threads: usize, items: &[T], phase: &str, t0: Instant, deadline: Instant, work: impl Fn(&T, &mut R) -> bool + Sync) -> (Vec<R>, usize) {
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let alive = AtomicUsize::new(0);
    let total = items.len();
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for n in 0..threads {
            alive.fetch_add(1, Relaxed);
            let (next, done, alive, work) = (&next, &done, &alive, &work);
            let h = std::thread::Builder::new().name(format!("gpu-prep-preload{n}")).stack_size(8 << 20).spawn_scoped(s, move || {
                crate::log::set_thread_name(&format!("gpu-prep-preload{n}"));
                let _alive = Alive(alive);
                let mut local = R::default();
                while !STOP.load(Relaxed) && !super::exec::DEVICE_LOST.load(Relaxed) {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= total {
                        break;
                    }
                    let ok = work(&items[i], &mut local);
                    done.fetch_add(1, Relaxed);
                    if !ok {
                        break;
                    }
                }
                local
            });
            match h {
                Ok(h) => handles.push(h),
                Err(e) => {
                    alive.fetch_sub(1, Relaxed);
                    crate::warn!("startup preload: no thread: {e}");
                }
            }
        }
        while alive.load(Relaxed) > 0 {
            if super::vk::window::CLOSED.load(Relaxed) {
                stop(1);
            } else if super::exec::DEVICE_LOST.load(Relaxed) {
                stop(3);
            } else if Instant::now() >= deadline {
                stop(2);
            }
            frame(phase, done.load(Relaxed) as u64, total as u64, t0);
            std::thread::sleep(Duration::from_millis(100));
        }
        let r = handles.into_iter().filter_map(|h| h.join().ok()).collect();
        (r, next.load(Relaxed).min(total))
    })
}

/// The progress frame: a 1280x720 black picture with the notice box in its middle (drawn here,
/// not by the present thread: nothing else runs yet).
fn frame(phase: &str, done: u64, total: u64, t0: Instant) {
    let lines = vec![vec![("Preparing shaders".into(), true)], vec![(format!("{phase}   {done} / {total}   {:.1} s", t0.elapsed().as_secs_f32()), false)]];
    let (px, w, h) = crate::perfhud::render(&lines, 1080);
    let (fw, fh) = (1280u32, 720u32);
    let mut data = vec![0u8; (fw * fh * 4) as usize];
    let (w, h) = (w.min(fw), h.min(fh));
    let (x0, y0) = ((fw - w) / 2, (fh - h) / 2);
    for y in 0..h {
        let (s, d) = ((y * w * 4) as usize, (((y0 + y) * fw + x0) * 4) as usize);
        data[d..d + (w * 4) as usize].copy_from_slice(&px[s..s + (w * 4) as usize]);
    }
    super::vk::present::present(super::vk::present::Source::Pixels { data, width: fw, height: fh });
}

/// Jobs of this process whose pass is over (resolved, their pipelines made or handed to `LEFT`),
/// by `PreJob::id`: a later pass (`level_load`) takes the jobs not in it.
static DONE: Mutex<Option<HashSet<(u8, u64)>>> = Mutex::new(None);
/// Pipelines found (kind, key): one of each is made.
static SEEN: Mutex<Option<HashSet<(char, u64)>>> = Mutex::new(None);
/// Pipelines found with stored binaries that the cap or the guard did not let be made; the
/// background and the level loads make them.
static LEFT: Mutex<Vec<Cand>> = Mutex::new(Vec::new());
/// [pipelines found with stored binaries, of them used by a recent session, jobs resolved].
static FOUND: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// A level load's pass is being set up or running its listing.
static LEVEL_PASS: AtomicBool = AtomicBool::new(false);
/// A level loaded while a pass listed: its pass follows.
static LEVEL_NEXT: Mutex<Option<Option<std::sync::Arc<str>>>> = Mutex::new(None);

/// Whether this is the first sight of the pipeline; false: another job found it already.
fn first_seen(kind: char, key: u64) -> bool {
    SEEN.lock().get_or_insert_with(HashSet::new).insert((kind, key))
}

/// Notes a job's pass as over.
fn mark_done(id: (u8, u64)) {
    DONE.lock().get_or_insert_with(HashSet::new).insert(id);
}

/// The items whose id is not in `done` (a level load's jobs: those no pass has made yet).
pub(crate) fn undone<T>(items: Vec<T>, id: impl Fn(&T) -> (u8, u64), done: &HashSet<(u8, u64)>) -> Vec<T> {
    items.into_iter().filter(|x| !done.contains(&id(x))).collect()
}

/// Runs a job's pass: `resolve` hands each pipeline to its callback as its translation is loaded
/// and `each` makes it there and then, before the next translation is loaded. `each` false: it
/// did not make this one or asks to stop (the cap, the guard, the driver failing); the rest of the
/// job's pipelines are still handed to it, which keeps them (`LEFT`). Returns whether every `each`
/// said true.
pub(crate) fn drive<J: ?Sized, C>(job: &J, resolve: impl FnOnce(&J, &mut dyn FnMut(C)), mut each: impl FnMut(C) -> bool) -> bool {
    let mut go = true;
    resolve(job, &mut |c| {
        if !each(c) {
            go = false;
        }
    });
    go
}

/// Makes one candidate live; false when the driver failed 64 in a row.
fn make_one(x: &Cand, st: &mut Stats, background: bool) -> bool {
    match super::exec::preload(&x.item, background) {
        Preloaded::Made => {
            st.made[(x.kind == 'g') as usize] += 1;
            st.streak = 0;
        }
        Preloaded::Had => {
            st.had += 1;
            st.streak = 0;
        }
        Preloaded::Skipped => st.skipped += 1,
        Preloaded::Failed(e) => {
            static LOGGED: AtomicUsize = AtomicUsize::new(0);
            st.failed += 1;
            st.streak += 1;
            if LOGGED.fetch_add(1, Relaxed) < 8 {
                crate::warn!("preload: {}{:016x} failed: {e}", x.kind, x.key);
            }
        }
    }
    st.streak < 64
}

/// One job's pass: each pipeline of its translations whose binaries are stored is made at once if
/// `permit` allows (it is asked before each), else kept in `LEFT`. Returns false when `permit`
/// refused or the driver kept failing: the thread stops.
fn process_job(j: &PreJob, st: &mut Stats, permit: &dyn Fn() -> bool, background: bool) -> bool {
    FOUND[2].fetch_add(1, Relaxed);
    drive(
        j,
        |j, out| super::precompile::preload_resolve(j, &mut |c: Cand| out(c)),
        |c: Cand| {
            if !first_seen(c.kind, c.key) {
                return true;
            }
            FOUND[0].fetch_add(1, Relaxed);
            FOUND[1].fetch_add(c.last_session.is_some() as u64, Relaxed);
            if !permit() {
                LEFT.lock().push(c);
                return false;
            }
            make_one(&c, st, background)
        },
    )
}

/// Pipelines left for the number of slots the gate may still use.
struct Slots(AtomicUsize);

impl Slots {
    /// Takes a slot; false when none is left.
    fn take(&self) -> bool {
        self.0.fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1)).is_ok()
    }
}

/// Makes the pipelines live (see the module's text); returns when done, stopped or timed out.
pub fn run() {
    struct Off;
    impl Drop for Off {
        fn drop(&mut self) {
            ACTIVE.store(false, Relaxed);
        }
    }
    let t0 = Instant::now();
    ACTIVE.store(true, Relaxed);
    let _off = Off;
    // (The usage file is read once, before the threads.)
    let recent = super::pipeuse::recent_count();
    let cpus = process_cpus();
    let threads = env_u64("DS_STARTUP_PRELOAD_THREADS").map_or_else(|| gate_threads(cpus), |n| (n as usize).clamp(1, 64));
    let jobs: Vec<PreJob> = super::precompile::preload_jobs();
    let (cap, cap_why) = cap();
    let (secs, secs_why) = match env_u64("DS_STARTUP_PRELOAD_SECS") {
        Some(n) => (n, "DS_STARTUP_PRELOAD_SECS".to_string()),
        None => (time_cap_secs(jobs.len(), threads), format!("{} jobs on {threads} threads", jobs.len())),
    };
    let deadline = t0 + Duration::from_secs(secs);
    let refused0 = super::pcache::pb_refused();
    // One pass: each job's translations loaded, each pipeline made as its translation is loaded.
    let slots = Slots(AtomicUsize::new(cap));
    let (results, taken): (Vec<Stats>, usize) = par_each(threads, &jobs, "pipelines", t0, deadline, |j: &PreJob, st: &mut Stats| {
        let go = process_job(j, st, &|| slots.take(), false);
        mark_done(j.id());
        if st.streak >= 64 {
            stop(4);
            return false;
        }
        go
    });
    let p1 = t0.elapsed();
    let mut t = Stats::default();
    for r in &results {
        t.made[0] += r.made[0];
        t.made[1] += r.made[1];
        t.had += r.had;
        t.skipped += r.skipped;
        t.failed += r.failed;
    }
    let why = match WHY.load(Relaxed) {
        1 => ", stopped: the window closed",
        2 => ", stopped: the time cap",
        3 => ", stopped: the device was lost",
        4 => ", stopped: the driver kept failing",
        _ => "",
    };
    let left = LEFT.lock().len();
    crate::info!(
        "startup preload: {} pipelines made live ({} compute, {} graphics) of {} found with stored binaries, {} of them used recently ({} learned jobs, {} resolved of {taken} taken, {} of them skipped: no code, {recent} keys used recently, {} of those pipelines found through their translation-independent id only, count cap {cap}: {cap_why}); {} live already, {} left out (crashed.txt), {} failed, {} binaries refused and compiled, {left} kept for the background; {} ms on {threads} threads of the {cpus} CPUs of the process, time cap {secs} s ({secs_why}){why}; gate ended at process time {:.0} ms",
        t.made[0] + t.made[1],
        t.made[0],
        t.made[1],
        FOUND[0].load(Relaxed),
        FOUND[1].load(Relaxed),
        jobs.len(),
        FOUND[2].load(Relaxed),
        super::precompile::preload_no_code(),
        super::pipeuse::found_by_id(),
        t.had,
        t.skipped,
        t.failed,
        super::pcache::pb_refused() - refused0,
        p1.as_millis(),
        crate::log::elapsed_ms()
    );
    // What the cap, the time cap or the guard left goes on in the background after the first flip.
    if matches!(WHY.load(Relaxed), 0 | 2) {
        let work = remaining(jobs, true);
        if !work.is_empty() {
            background(Vec::new(), work, "startup preload");
        }
    }
}

/// What a background or level pass has to make: the pipelines kept, then (`with_jobs`) the jobs no
/// pass has done.
fn remaining(jobs: Vec<PreJob>, with_jobs: bool) -> Vec<Work> {
    let mut w: Vec<Work> = LEFT.lock().drain(..).map(Work::Cand).collect();
    if with_jobs {
        let done = DONE.lock();
        let empty = HashSet::new();
        w.extend(undone(jobs, |j| j.id(), done.as_ref().unwrap_or(&empty)).into_iter().map(Work::Job));
    }
    w
}

/// An item of a background pass.
enum Work {
    Cand(Cand),
    Job(PreJob),
}

impl Work {
    /// The level-set job that makes this item (None: an object's job, no program known).
    fn level_job(&self) -> Option<LevelJob> {
        match self {
            Work::Cand(c) => Some(c.level_job()),
            Work::Job(j) => j.level_job(),
        }
    }
}

/// A level load's work split: the items the level's recorded set makes (in their order) and the rest.
pub(crate) struct LevelPlan<T> {
    pub front: Vec<T>,
    pub back: Vec<T>,
    /// The level has no recorded set: everything is in `back`, the whole-store pass of before.
    pub fallback: bool,
}

/// Splits `items` by a level's recorded `set`: the items whose job (`job`) is in it go first, each
/// side keeping its order (the learned rank). An empty set, or none of the items in it, is the
/// whole-store pass (`fallback` for the first).
pub(crate) fn plan_level<T>(items: Vec<T>, job: impl Fn(&T) -> Option<LevelJob>, set: &[LevelJob]) -> LevelPlan<T> {
    if set.is_empty() {
        return LevelPlan { front: Vec::new(), back: items, fallback: true };
    }
    let set: HashSet<LevelJob> = set.iter().copied().collect();
    let (front, back): (Vec<T>, Vec<T>) = items.into_iter().partition(|x| job(x).is_some_and(|j| set.contains(&j)));
    LevelPlan { front, back, fallback: false }
}

/// The background threads' queue: items to make at normal priority (the level being loaded's own,
/// newest level first), then the items for the lowest priority; the threads running.
struct Queue<T> {
    front: VecDeque<T>,
    back: VecDeque<T>,
    running: usize,
}

impl<T> Queue<T> {
    const fn new() -> Queue<T> {
        Queue { front: VecDeque::new(), back: VecDeque::new(), running: 0 }
    }

    /// Hands work over; true when no thread ran, which the caller then starts (`threads` of them,
    /// counted here). With threads running the new front goes before the old front (a level
    /// loaded later is the one being played) and the new back after the old back; with none, what
    /// a stopped pass left is dropped (the caller lists it again).
    fn submit(&mut self, front: Vec<T>, back: Vec<T>, threads: usize) -> bool {
        let start = self.running == 0;
        if start {
            self.front.clear();
            self.back.clear();
            self.running = threads;
        }
        for x in front.into_iter().rev() {
            self.front.push_front(x);
        }
        self.back.extend(back);
        start
    }

    /// The next item (the front's first) and whether it came from the front.
    fn pop(&mut self) -> Option<(T, bool)> {
        if let Some(x) = self.front.pop_front() {
            return Some((x, true));
        }
        self.back.pop_front().map(|x| (x, false))
    }

    /// A thread leaves: true when it was the last.
    fn leave(&mut self) -> bool {
        self.running = self.running.saturating_sub(1);
        self.running == 0
    }
}

static BG: Mutex<Queue<Work>> = Mutex::new(Queue::new());
/// [made live, failed, the longest thread's ms] since the threads last started.
static BG_TOTALS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The title announced a level load (`fs::console_write`, "Loading world <name> (...)"): the level
/// is made the current one (`levelset::enter`: the pipelines used from now are recorded under
/// it), and the pipelines no pass has made yet are made live on the background threads while the
/// pipeline budget and the memory allow, the level's own recorded set first at normal priority,
/// the rest at the lowest. A level with no recorded set makes the whole store as before. Never in
/// the frame: the caller's cost is a lock and a counter, a thread starts only when a pass may run,
/// and its listing is a sort of the learned jobs (11,039 at most today) and a hash lookup of each
/// once per level load.
pub fn level_load(line: &str) {
    let level = super::levelset::enter(line);
    if skip_reason(false).is_some() || std::env::var("DS_LEVEL_PRELOAD").ok().as_deref().map(str::trim) == Some("0") {
        return;
    }
    if LEVEL_PASS.swap(true, Relaxed) {
        // (A pass is listing: this level's follows it.)
        *LEVEL_NEXT.lock() = Some(level);
        return;
    }
    let r = std::thread::Builder::new().name("gpu-prep-preload-lv".into()).spawn(move || {
        crate::log::set_thread_name("gpu-prep-preload-lv");
        let mut level = level;
        loop {
            level_pass(level.as_deref());
            // (The flag is dropped under the next-level lock: a level loaded now either lands here
            // or finds the flag clear and starts its own pass.)
            let mut next = LEVEL_NEXT.lock();
            match next.take() {
                Some(l) => level = l,
                None => {
                    LEVEL_PASS.store(false, Relaxed);
                    break;
                }
            }
        }
    });
    if let Err(e) = r {
        LEVEL_PASS.store(false, Relaxed);
        crate::warn!("level load preload: no thread: {e}");
    }
}

/// One level load's listing and hand-over to the background threads.
fn level_pass(level: Option<&str>) {
    let set = level.map(super::levelset::jobs_of).unwrap_or_default();
    let all = remaining(super::precompile::preload_jobs(), true);
    let plan = plan_level(all, |w| w.level_job(), &set);
    let name = level.unwrap_or("(unnamed)");
    let (levels, recorded, read) = super::levelset::stats();
    crate::info!("level load preload: level {name}: {} recorded jobs; {levels} levels have a set ({read} lines read at the start, {recorded} new pairs recorded this session)", set.len());
    if plan.front.is_empty() && plan.back.is_empty() {
        crate::info!("level load preload: level {name}: nothing left to make");
        return;
    }
    if plan.fallback {
        crate::info!("level load preload: level {name} has no recorded pipeline set: the whole store goes on ({} items)", plan.back.len());
    } else {
        crate::info!("level load preload: level {name}: its set of {} programs holds {} of the items left, made first at normal priority; {} others follow at the lowest", set.len(), plan.front.len(), plan.back.len());
    }
    background(plan.front, plan.back, "level load preload");
}

/// Why a background thread should stop now: the window closed, shutdown, the device lost, the
/// pipeline budget reached, or the memory the machine can give this process used up.
fn bg_stop(budget: usize) -> Option<&'static str> {
    if super::vk::window::CLOSED.load(Relaxed) {
        Some("the window closed")
    } else if super::shutting_down() {
        Some("shutdown")
    } else if super::exec::DEVICE_LOST.load(Relaxed) {
        Some("the device was lost")
    } else if super::exec::live_pipes() >= budget {
        Some("the pipeline budget was reached")
    } else if !memory_allows() {
        Some("the machine could give no more memory")
    } else {
        None
    }
}

/// Makes `front` (a level's own items, at normal priority) and then `back` (the lowest priority)
/// live on `level_threads` of the process's CPUs, after the first flip, while the pipeline budget
/// and the memory allow and the window is open. With threads running already the items join their
/// queue (the front before theirs; jobs in `back` are left out, the queue has them: a job taken
/// twice is skipped once done). Returns once the threads run.
fn background(front: Vec<Work>, back: Vec<Work>, label: &str) {
    use std::cell::Cell;
    let (cpus, budget) = (process_cpus(), super::exec::pipe_budget());
    let n_threads = level_threads(cpus);
    let (n_front, n_back) = (front.len(), back.len());
    let start = {
        let mut q = BG.lock();
        let back = if q.running > 0 { back.into_iter().filter(|w| matches!(w, Work::Cand(_))).collect() } else { back };
        q.submit(front, back, n_threads)
    };
    if !start {
        crate::info!("{label}: {n_front} items of the level's set go to the front of the running background pass");
        return;
    }
    for t in &BG_TOTALS {
        t.store(0, Relaxed);
    }
    crate::info!("{label}: {} more items (pipelines and jobs; {n_front} of them the level's own, first) go on in the background ({n_threads} threads gpu-prep-preload-bg of the {cpus} CPUs of the process, budget {budget}, {} MiB the machine can give)", n_front + n_back, headroom(&mem_now()) >> 20);
    for n in 0..n_threads {
        let name = format!("gpu-prep-preload-bg{n}");
        let label_t = label.to_string();
        let r = std::thread::Builder::new().name(name.clone()).stack_size(8 << 20).spawn(move || {
            crate::log::set_thread_name(&name);
            // (Lowest priority, raised while a command processor waits for a pipeline it makes:
            // `exec::PipeFlight`, `precompile::boost`; normal for a level's own items.)
            super::precompile::boostable_lowest();
            // (Not before the title has drawn its first frame.)
            while super::FRAMES.load(Relaxed) == 0 && !super::vk::window::CLOSED.load(Relaxed) {
                std::thread::sleep(Duration::from_millis(50));
            }
            let t = Instant::now();
            let mut st = Stats::default();
            let mut left = false;
            let mut last = false;
            let why = loop {
                if let Some(w) = bg_stop(budget) {
                    break w;
                }
                // (Empty and leaving in one hold of the lock: a level's items handed over meanwhile
                // find the thread still counted, or none and start their own.)
                let next = {
                    let mut q = BG.lock();
                    let n = q.pop();
                    if n.is_none() {
                        last = q.leave();
                        left = true;
                    }
                    n
                };
                let Some((w, urgent)) = next else { break "all made" };
                if urgent {
                    super::precompile::normal_priority();
                }
                match &w {
                    Work::Cand(x) => {
                        if !make_one(x, &mut st, !urgent) {
                            break "the driver kept failing";
                        }
                    }
                    Work::Job(j) => {
                        if DONE.lock().as_ref().is_some_and(|d| d.contains(&j.id())) {
                            continue;
                        }
                        let stopped: Cell<Option<&'static str>> = Cell::new(None);
                        let go = process_job(
                            j,
                            &mut st,
                            &|| match bg_stop(budget) {
                                Some(w) => {
                                    stopped.set(Some(w));
                                    false
                                }
                                None => true,
                            },
                            !urgent,
                        );
                        mark_done(j.id());
                        if st.streak >= 64 {
                            break "the driver kept failing";
                        }
                        if !go {
                            break stopped.get().unwrap_or("the driver kept failing");
                        }
                    }
                }
                // (Back to the lowest after a boost or a level's own item; yields to the title
                // between pipelines.)
                super::precompile::boostable_lowest();
                std::thread::yield_now();
            };
            if !left {
                last = BG.lock().leave();
            }
            BG_TOTALS[0].fetch_add(st.made[0] + st.made[1], Relaxed);
            BG_TOTALS[1].fetch_add(st.failed, Relaxed);
            BG_TOTALS[2].fetch_max(t.elapsed().as_millis() as u64, Relaxed);
            crate::info!("{label_t} (background): {name} stopped: {why}; {} made live, {} live already, {} failed in {} ms", st.made[0] + st.made[1], st.had, st.failed, t.elapsed().as_millis());
            if last {
                crate::info!("{label_t} (background): done, {} made live, {} failed, {} ms", BG_TOTALS[0].load(Relaxed), BG_TOTALS[1].load(Relaxed), BG_TOTALS[2].load(Relaxed));
            }
        });
        if let Err(e) = r {
            BG.lock().leave();
            crate::warn!("{label}: no background thread: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    const GIB: u64 = 1 << 30;

    /// The threads follow the CPUs the process may run on, not the machine's: a made-up mask of 6
    /// CPUs on a machine reporting 20 sizes 4 gate threads and 2 background threads.
    #[test]
    fn threads_follow_the_process_affinity_mask() {
        assert_eq!(cpus_of(0b11_1111, 20), 6);
        assert_eq!(cpus_of(0b1010_1010, 20), 4);
        // (Not contiguous bits, the high half of 20: still the count.)
        assert_eq!(cpus_of(0xF_C000, 20), 6);
        assert_eq!(gate_threads(cpus_of(0b11_1111, 20)), 4);
        assert_eq!(level_threads(cpus_of(0b11_1111, 20)), 2);
        // The call failed or the mask is empty: what the system reports.
        assert_eq!(cpus_of(0, 20), 20);
        assert_eq!(cpus_of(0, 0), 1);
        // Every size of the clamps: 1 CPU, 2, 3, 8, 20, 64.
        assert_eq!([1, 2, 3, 8, 20, 64].map(gate_threads), [2, 2, 2, 6, 18, 20]);
        assert_eq!([1, 2, 3, 8, 20, 64].map(level_threads), [1, 1, 1, 2, 6, 6]);
    }

    /// The time cap comes from the pass's job count and threads: more jobs, a longer cap; more
    /// threads, a shorter one; a floor of 30 s and a ceiling of 15 minutes. The live waves' 11,039
    /// jobs on 4 threads: 276 s, where the fixed 90 s ended a step that needed 92-102 s over them.
    #[test]
    fn time_cap_follows_the_set_size() {
        assert_eq!(time_cap_secs(11_039, 4), 276);
        assert_eq!(time_cap_secs(0, 4), 30);
        assert_eq!(time_cap_secs(100, 4), 30);
        assert!(time_cap_secs(11_039, 2) > time_cap_secs(11_039, 4));
        assert!(time_cap_secs(22_000, 4) > time_cap_secs(11_039, 4));
        assert_eq!(time_cap_secs(10_000_000, 4), 900);
        // (No threads: not a division by zero.)
        assert_eq!(time_cap_secs(1_000, 0), 101);
    }

    /// The guard follows what the machine can give this process, by its own commit.
    #[test]
    fn memory_guard_follows_the_process_commit() {
        let m = |avail: u64, avail_commit: u64, process: u64| Mem { total: 64 * GIB, avail, avail_commit, process };
        // The live waves' machine: 21 GiB free of 64, the title holding 30 GiB. The reserve is 4 GiB
        // (a sixteenth of 64 GiB): 17 GiB may be added; the old quarter rule had 16 GiB to keep.
        assert_eq!(headroom(&m(21 * GIB, 40 * GIB, 30 * GIB)), 17 * GIB);
        // Free memory under the reserve: nothing.
        assert_eq!(headroom(&m(3 * GIB, 40 * GIB, 30 * GIB)), 0);
        // The commit this process may still make is the smaller limit.
        assert_eq!(headroom(&m(21 * GIB, 10 * GIB, 30 * GIB)), 6 * GIB);
        // The same free memory, a larger commit of its own: its own commit may not pass the
        // machine's memory less the reserve (60 GiB): 5 GiB left of 60 at 55.
        assert_eq!(headroom(&m(21 * GIB, 40 * GIB, 55 * GIB)), 5 * GIB);
        assert_eq!(headroom(&m(21 * GIB, 40 * GIB, 61 * GIB)), 0);
        // A small machine: the reserve is at least 1 GiB (a sixteenth of 8 GiB is 0.5 GiB).
        assert_eq!(headroom(&Mem { total: 8 * GIB, avail: 3 * GIB, avail_commit: 9 * GIB, process: 2 * GIB }), 2 * GIB);
        // A large one: at most 4 GiB (a sixteenth of 256 GiB would be 16).
        assert_eq!(headroom(&Mem { total: 256 * GIB, avail: 100 * GIB, avail_commit: 200 * GIB, process: 20 * GIB }), 96 * GIB);
    }

    /// The pass makes each pipeline as its translation is loaded: translate a, make a, translate b,
    /// make b, then the next job. A pipeline refused makes the pass report it and still hands the
    /// rest of the job on (they are kept).
    #[test]
    fn pipelines_are_made_as_their_translations_load() {
        let log = RefCell::new(Vec::<String>::new());
        let resolve = |j: &u32, out: &mut dyn FnMut(u32)| {
            for k in 0..2 {
                log.borrow_mut().push(format!("translate {j}.{k}"));
                out(j * 10 + k);
            }
        };
        for j in [1u32, 2] {
            let go = drive(&j, resolve, |c| {
                log.borrow_mut().push(format!("make {c}"));
                true
            });
            assert!(go);
        }
        assert_eq!(*log.borrow(), ["translate 1.0", "make 10", "translate 1.1", "make 11", "translate 2.0", "make 20", "translate 2.1", "make 21"]);
        // A refusal (the cap): reported, the rest still handed over.
        let handed = RefCell::new(Vec::new());
        let go = drive(&3u32, resolve, |c| {
            handed.borrow_mut().push(c);
            false
        });
        assert!(!go);
        assert_eq!(*handed.borrow(), [30, 31]);
    }

    /// Slots: the count cap lets exactly that many pipelines be made.
    #[test]
    fn slots_give_exactly_the_cap() {
        let s = Slots(AtomicUsize::new(2));
        assert_eq!([s.take(), s.take(), s.take(), s.take()], [true, true, false, false]);
        assert!(!Slots(AtomicUsize::new(0)).take());
    }

    /// A level load makes only the jobs no pass has done; a made-up done set.
    #[test]
    fn a_level_pass_takes_the_jobs_not_done() {
        let done: HashSet<(u8, u64)> = [(0, 7), (1, 3)].into_iter().collect();
        let items = vec![(0u8, 7u64), (0, 8), (1, 3), (1, 4), (2, 7)];
        assert_eq!(undone(items.clone(), |x| *x, &done), vec![(0, 8), (1, 4), (2, 7)]);
        // Nothing done: all of them; all done: none.
        assert_eq!(undone(items.clone(), |x| *x, &HashSet::new()).len(), 5);
        assert!(undone(items.clone(), |x| *x, &items.iter().copied().collect()).is_empty());
    }

    /// One of each pipeline is made: a second finding of a key is not.
    #[test]
    fn a_pipeline_is_found_once() {
        assert!(first_seen('c', 0xdead_0001_beef));
        assert!(!first_seen('c', 0xdead_0001_beef));
        // The same key as a graphics pipeline is another pipeline.
        assert!(first_seen('g', 0xdead_0001_beef));
    }

    /// A made-up machine of two or three groups: every group the process is in counts, the
    /// primary one by its mask, the others whole; the threads' clamps follow.
    #[test]
    fn cpus_are_counted_over_every_group() {
        let t = |active: &[u32], groups: &[u16], primary: u16, mask: usize| CpuTopology { active: active.to_vec(), process_groups: groups.to_vec(), primary, primary_mask: mask };
        // One group of 20, pinned to 6 (the live waves): as before.
        assert_eq!(cpus_of_groups(&t(&[20], &[0], 0, 0b11_1111), 20), 6);
        assert_eq!(cpus_of_groups(&t(&[20], &[0], 0, 0xF_FFFF), 4), 20);
        // Two groups of 64 and a process in both, primary 0 pinned to 6 of its group: 6 + 64.
        let two = t(&[64, 64], &[0, 1], 0, 0b11_1111);
        assert_eq!(cpus_of_groups(&two, 4), 70);
        assert_eq!(gate_threads(70), 18 + 2);
        assert_eq!(level_threads(70), 6);
        // The same, the primary mask unrestricted: 128 (the clamps hold the threads at 20 and 6).
        assert_eq!(cpus_of_groups(&t(&[64, 64], &[0, 1], 0, usize::MAX), 4), 128);
        assert_eq!(gate_threads(128), 20);
        // Three groups (64, 64, 20), all listed, primary the middle one with a full mask.
        assert_eq!(cpus_of_groups(&t(&[64, 64, 20], &[2, 0, 1], 1, usize::MAX), 4), 148);
        // A multi-group process's mask call returned zero: every listed group counts whole.
        assert_eq!(cpus_of_groups(&t(&[64, 64], &[0, 1], 0, 0), 4), 128);
        // A process in the second group only (the older rule: one group, round-robin assigned),
        // pinned to 8: the second group's 8, none of the first's 64.
        assert_eq!(cpus_of_groups(&t(&[64, 64], &[1], 1, 0xFF), 4), 8);
        // The primary group missing from the array (the call failed): still counted.
        assert_eq!(cpus_of_groups(&t(&[64, 64], &[], 1, 0xFF), 4), 8);
        // A mask with more bits than the group has CPUs: the group's active ones.
        assert_eq!(cpus_of_groups(&t(&[12], &[0], 0, usize::MAX), 4), 12);
        // A group number the system does not list is passed.
        assert_eq!(cpus_of_groups(&t(&[20], &[0, 5], 0, 0b111), 4), 3);
        // No group information at all: the mask as `cpus_of`, then the system's count.
        assert_eq!(cpus_of_groups(&t(&[], &[], 0, 0b11_1111), 20), 6);
        assert_eq!(cpus_of_groups(&t(&[], &[], 0, 0), 20), 20);
        assert_eq!(cpus_of_groups(&CpuTopology::default(), 0), 1);
        // (This machine: a real query gives at least one CPU.)
        assert!(cpu_topology().active.iter().sum::<u32>() >= 1);
        assert!(process_cpus() >= 1);
    }

    /// A level's recorded set goes first, each side in its order; no set, or none of it among the
    /// items, is the whole-store pass.
    #[test]
    fn a_levels_own_set_goes_first() {
        let c = |h: u64| LevelJob::Compute(h);
        let g = |v: u64, p: u64| LevelJob::Graphics(v, p);
        // Made-up items (code hashes by item) in learned rank order; 5 is an object's job (none).
        let items: Vec<(u32, Option<LevelJob>)> = vec![(0, Some(c(1))), (1, Some(g(2, 3))), (2, Some(c(4))), (3, None), (4, Some(c(5))), (5, Some(g(2, 0)))];
        let job = |x: &(u32, Option<LevelJob>)| x.1;
        // Level A recorded c(4), g(2,3) and c(9) (which is not among the items).
        let plan = plan_level(items.clone(), job, &[c(4), g(2, 3), c(9)]);
        assert!(!plan.fallback);
        assert_eq!(plan.front.iter().map(|x| x.0).collect::<Vec<_>>(), [1, 2], "the level's own, in rank order");
        assert_eq!(plan.back.iter().map(|x| x.0).collect::<Vec<_>>(), [0, 3, 4, 5], "the others, in rank order");
        // A graphics pair is not another pair with the same vertex program.
        let plan = plan_level(items.clone(), job, &[g(2, 0)]);
        assert_eq!(plan.front.iter().map(|x| x.0).collect::<Vec<_>>(), [5]);
        // Another level's set: another front.
        let plan = plan_level(items.clone(), job, &[c(1), c(5)]);
        assert_eq!(plan.front.iter().map(|x| x.0).collect::<Vec<_>>(), [0, 4]);
        // No recorded set: the whole store, in order, named.
        let plan = plan_level(items.clone(), job, &[]);
        assert!(plan.fallback && plan.front.is_empty());
        assert_eq!(plan.back.iter().map(|x| x.0).collect::<Vec<_>>(), [0, 1, 2, 3, 4, 5]);
        // A recorded set none of the items is in (all made already, or learned in another build):
        // nothing first, everything else, not named a fallback.
        let plan = plan_level(items.clone(), job, &[c(77)]);
        assert!(!plan.fallback && plan.front.is_empty() && plan.back.len() == 6);
        // No items: nothing.
        let plan = plan_level(Vec::<(u32, Option<LevelJob>)>::new(), job, &[c(1)]);
        assert!(plan.front.is_empty() && plan.back.is_empty());
    }

    /// The background queue: the level's own items first, a later level before an earlier one's
    /// left, the rest at the lowest priority; a thread leaves with the queue empty; a pass handed
    /// work with no thread running starts clean.
    #[test]
    fn the_queue_makes_the_front_first() {
        let mut q: Queue<u32> = Queue::new();
        // Nothing running: the caller starts 2 threads.
        assert!(q.submit(vec![1, 2], vec![10, 11], 2));
        assert_eq!(q.running, 2);
        assert_eq!(q.pop(), Some((1, true)));
        // A level loads meanwhile: its set goes before the earlier level's left (2), jobs of the
        // back follow the old back.
        assert!(!q.submit(vec![3, 4], vec![12], 2));
        assert_eq!(q.running, 2, "no thread is added");
        let order: Vec<(u32, bool)> = std::iter::from_fn(|| q.pop()).collect();
        assert_eq!(order, [(3, true), (4, true), (2, true), (10, false), (11, false), (12, false)]);
        // Empty: each thread leaves, the last says so.
        assert!(!q.leave());
        assert!(q.leave());
        // Threads gone with items left (the budget stopped them): the next hand-over starts clean.
        let mut q: Queue<u32> = Queue::new();
        assert!(q.submit(vec![1], vec![2, 3], 1));
        assert!(q.leave());
        assert!(q.submit(vec![9], vec![8], 1));
        assert_eq!(std::iter::from_fn(|| q.pop()).collect::<Vec<_>>(), [(9, true), (8, false)]);
        // A queue with nothing in it and no thread: a hand-over of nothing still starts nothing to do.
        let mut q: Queue<u32> = Queue::new();
        assert!(q.submit(vec![], vec![], 3));
        assert_eq!(q.pop(), None);
    }
}
