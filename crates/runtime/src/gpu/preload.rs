//! The startup shader preload (2026-11-28): before the title starts, the pipelines recent
//! sessions used (`pipeuse`) and the store holds binaries for are made live on many threads,
//! while the window shows "Preparing shaders" with a count. A player's sessions made 3,200-5,200
//! stored pipelines at their first use in play (each a first-use miss on a command processor)
//! and compiled up to 462 mid-play; the precompile at the session's start only stores
//! (`precompile::early`), so a stored pipeline became live at its first draw or dispatch.
//!
//! Two phases: 1 translates the learned jobs (the translation cache serves them) and keeps the
//! keys a recent session used whose binaries are stored; 2 makes the best of those live, the
//! latest session first, up to a cap (`cap`). They are kept unused until their first draw or
//! dispatch, and no eviction takes them before it (`exec::PRELOADED`). `DS_STARTUP_PRELOAD=0`
//! skips all of it. The window closing, a time cap (`DS_STARTUP_PRELOAD_SECS`, 90), a lost
//! device or 64 failures in a row end it early; a refused binary is compiled and counted.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::exec::Preloaded;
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
    if headless {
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

/// The most pipelines made live (`DS_STARTUP_PRELOAD_MAX` overrides): half the live-pipeline
/// budget, so play keeps room before eviction starts, and what a quarter of the free memory
/// holds at the driver's host memory a pipeline (2.65 MiB from binaries, 0.47 through cache
/// files).
fn cap() -> usize {
    if let Some(n) = env_u64("DS_STARTUP_PRELOAD_MAX") {
        return n as usize;
    }
    let each: u64 = if super::vk::ctx().pbin.is_some() { 2_780_000 } else { 500_000 };
    let mut st: windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    st.dwLength = std::mem::size_of::<windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX>() as u32;
    let avail = if unsafe { windows_sys::Win32::System::SystemInformation::GlobalMemoryStatusEx(&mut st) } != 0 { st.ullAvailPhys } else { 4 << 30 };
    (super::exec::pipe_budget() / 2).min((avail / 4 / each) as usize)
}

/// What a phase-2 thread did.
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
/// everything. Each thread's own result is returned (no lock while working).
fn par_each<T: Sync, R: Default + Send>(threads: usize, items: &[T], phase: &str, t0: Instant, deadline: Instant, work: impl Fn(&T, &mut R) -> bool + Sync) -> Vec<R> {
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
        handles.into_iter().filter_map(|h| h.join().ok()).collect()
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
    let threads = env_u64("DS_STARTUP_PRELOAD_THREADS").map_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(2).clamp(2, 20), |n| (n as usize).clamp(1, 64));
    let (cap, secs) = (cap(), env_u64("DS_STARTUP_PRELOAD_SECS").unwrap_or(90));
    let deadline = t0 + Duration::from_secs(secs);
    let jobs: Vec<PreJob> = super::precompile::preload_jobs();
    // Phase 1: translate, keep the keys a recent session used whose binaries are stored.
    let found: Vec<Vec<Cand>> = par_each(threads, &jobs, "step 1/2", t0, deadline, |j, out: &mut Vec<Cand>| {
        super::precompile::preload_resolve(j, out);
        true
    });
    let p1 = t0.elapsed();
    // The latest session's first, then by learned rank; one of each key; at most `cap`.
    let mut c: Vec<Cand> = found.into_iter().flatten().collect();
    c.sort_by_key(|x| (std::cmp::Reverse(x.last_session), x.rank));
    let mut seen = std::collections::HashSet::new();
    c.retain(|x| seen.insert((x.kind, x.key)));
    let recent_stored = c.len();
    c.truncate(cap);
    // Phase 2: make them live.
    let refused0 = super::pcache::pb_refused();
    let t1 = Instant::now();
    let results: Vec<Stats> = if STOP.load(Relaxed) {
        Vec::new()
    } else {
        par_each(threads, &c, "step 2/2", t0, deadline, |x: &Cand, st: &mut Stats| {
            match super::exec::preload(&x.item) {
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
                        crate::warn!("startup preload: {}{:016x} failed: {e}", x.kind, x.key);
                    }
                }
            }
            if st.streak >= 64 {
                stop(4);
                return false;
            }
            true
        })
    };
    let p2 = t1.elapsed();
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
    crate::info!(
        "startup preload: {} pipelines made live ({} compute, {} graphics) of {recent_stored} recent with stored binaries ({} learned jobs looked at, {} of them skipped: no code, {recent} keys used recently, cap {cap}); {} live already, {} left out (crashed.txt), {} failed, {} binaries refused and compiled; phase 1 {} ms, phase 2 {} ms, {threads} threads{why}; gate ended at process time {:.0} ms",
        t.made[0] + t.made[1],
        t.made[0],
        t.made[1],
        jobs.len(),
        super::precompile::preload_no_code(),
        t.had,
        t.skipped,
        t.failed,
        super::pcache::pb_refused() - refused0,
        p1.as_millis(),
        p2.as_millis(),
        crate::log::elapsed_ms()
    );
}
