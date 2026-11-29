//! Sampling profiler of our own GPU host threads with stack walks and symbols
//! (`DS_PROFILE_HOST=1`, period `DS_PROFILE_HOST_MS`, default 1 ms). It answers where
//! the `gpu-*` threads' CPU goes (user functions and the syscall stubs that stand for
//! kernel time) without ETW. Threads register themselves when they name themselves
//! (`log::set_thread_name`, one branch when the profiler is off). Each tick, every
//! registered thread that used CPU since the last look is suspended, its stack walked
//! into a fixed array (no allocation, logging or lock while it is suspended), resumed,
//! and the frames added to a per-group map weighted by the thread's cycle delta.
//! `profile reset` clears, `profile report` symbolizes (dbghelp) and prints per group:
//! leaf functions, inclusive functions, leaf modules, syscall stubs; the folded stacks
//! also go to `hostprof-<flip>.folded` in the run directory (20 MB cap).

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::OnceLock;

const MAX_FRAMES: usize = 48;
const MAX_STACKS: usize = 200_000;
const FOLDED_CAP: usize = 20 << 20;
const GROUPS: [&str; 7] = ["gfx main", "gfx helpers", "compute", "compute helpers", "submit", "complete", "other"];

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_PROFILE_HOST").ok().as_deref() == Some("1"))
}

fn group_of(name: &str) -> usize {
    if name == "gpu-gfx" {
        0
    } else if name.starts_with("gpu-gfx-par") {
        1
    } else if name.starts_with("gpu-acb") {
        if name.contains("-par") { 3 } else { 2 }
    } else if name.starts_with("gpu-submit") {
        4
    } else if name == "gpu-complete" {
        5
    } else {
        6
    }
}

#[derive(Clone)]
struct Entry {
    tid: u32,
    handle: usize,
    group: usize,
}

static REGISTRY: Mutex<Vec<Entry>> = Mutex::new(Vec::new());
static REGISTRY_LEN: AtomicUsize = AtomicUsize::new(0);
static STARTED: AtomicBool = AtomicBool::new(false);

/// Called by `log::set_thread_name` for every named thread: registers the calling thread
/// if the profiler is on and the name starts with `gpu-`.
#[inline]
pub fn register_current(name: &str) {
    if !enabled() || !name.starts_with("gpu-") {
        return;
    }
    register(name);
}

#[cold]
fn register(name: &str) {
    use windows_sys::Win32::System::Threading::{GetCurrentThreadId, OpenThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME};
    let tid = unsafe { GetCurrentThreadId() };
    let group = group_of(name);
    let mut r = REGISTRY.lock();
    if let Some(e) = r.iter_mut().find(|e| e.tid == tid) {
        // (A thread renaming itself: same handle, new group; the length is unchanged, so
        // the sampler's copy is refreshed by the next push.)
        e.group = group;
        return;
    }
    let h = unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, tid) };
    if h.is_null() {
        return;
    }
    r.push(Entry { tid, handle: h as usize, group });
    REGISTRY_LEN.store(r.len(), Ordering::Release);
}

struct Agg {
    /// Per group: stack (innermost first) -> cycles.
    stacks: Vec<HashMap<Vec<u64>, u64>>,
    total: [u64; GROUPS.len()],
    samples: [u64; GROUPS.len()],
    overflow: [u64; GROUPS.len()],
    nstacks: usize,
    since: std::time::Instant,
}

impl Agg {
    fn new() -> Agg {
        Agg { stacks: (0..GROUPS.len()).map(|_| HashMap::new()).collect(), total: [0; GROUPS.len()], samples: [0; GROUPS.len()], overflow: [0; GROUPS.len()], nstacks: 0, since: std::time::Instant::now() }
    }
}

static AGG: Mutex<Option<Agg>> = Mutex::new(None);

/// Starts the sampler if `DS_PROFILE_HOST=1`.
pub fn start() {
    if !enabled() || STARTED.swap(true, Ordering::SeqCst) {
        return;
    }
    let ms = std::env::var("DS_PROFILE_HOST_MS").ok().and_then(|v| v.parse::<u64>().ok()).filter(|&m| m > 0).unwrap_or(1);
    *AGG.lock() = Some(Agg::new());
    let _ = crate::thread::spawn_host("hostprof", 1 << 20, Box::new(move || sampler(ms)));
    crate::info!("host profiler: sampling the gpu-* threads every {ms} ms (stack walks; `profile report` symbolizes)");
}

#[repr(align(16))]
struct Ctx(windows_sys::Win32::System::Diagnostics::Debug::CONTEXT);

/// Walks the suspended thread's stack into `out`; returns the frame count. Allocation-free.
unsafe fn walk(c: &mut Ctx, out: &mut [u64; MAX_FRAMES]) -> usize {
    use windows_sys::Win32::System::Diagnostics::Debug::{RtlLookupFunctionEntry, RtlVirtualUnwind};
    let mut n = 0;
    let mut bare = 0;
    while n < MAX_FRAMES {
        let pc = c.0.Rip;
        if pc < 0x10000 {
            break;
        }
        out[n] = pc;
        n += 1;
        let mut base = 0u64;
        let fe = unsafe { RtlLookupFunctionEntry(pc, &mut base, std::ptr::null_mut()) };
        let sp = c.0.Rsp;
        if fe.is_null() {
            // No unwind info: a leaf, its return address is at RSP (once).
            bare += 1;
            if bare > 1 || !crate::exception::readable(sp) {
                break;
            }
            c.0.Rip = unsafe { *(sp as *const u64) };
            c.0.Rsp = sp + 8;
        } else {
            let mut handler = std::ptr::null_mut();
            let mut est = 0u64;
            unsafe { RtlVirtualUnwind(0, base, pc, fe, &mut c.0, &mut handler, &mut est, std::ptr::null_mut()) };
            if c.0.Rsp <= sp && c.0.Rip == pc {
                break;
            }
        }
    }
    n
}

fn sampler(ms: u64) {
    use windows_sys::Win32::System::Diagnostics::Debug::GetThreadContext;
    use windows_sys::Win32::System::Threading::{ResumeThread, SuspendThread};
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
    const CONTEXT_CONTROL_INTEGER: u32 = 0x0010_0001 | 0x0010_0002;
    crate::log::set_thread_name("hostprof");
    crate::thread::sampler_priority();
    let mut local: Vec<Entry> = Vec::new();
    let mut last: HashMap<u32, u64> = HashMap::new();
    let mut ctx: Ctx = unsafe { std::mem::zeroed() };
    let mut frames = [0u64; MAX_FRAMES];
    loop {
        std::thread::sleep(std::time::Duration::from_millis(ms));
        if let Some(r) = REGISTRY.try_lock() {
            if REGISTRY_LEN.load(Ordering::Acquire) != local.len() || r.iter().zip(&local).any(|(a, b)| a.group != b.group) {
                local = r.clone();
            }
        }
        for e in &local {
            let h = e.handle as windows_sys::Win32::Foundation::HANDLE;
            let mut cycles = 0u64;
            if unsafe { QueryThreadCycleTime(h, &mut cycles) } == 0 {
                continue;
            }
            let prev = last.insert(e.tid, cycles).unwrap_or(cycles);
            let used = cycles.saturating_sub(prev);
            if used == 0 {
                continue;
            }
            // From here to ResumeThread: no allocation, no logging, no locks.
            let n;
            unsafe {
                if SuspendThread(h) == u32::MAX {
                    continue;
                }
                ctx.0.ContextFlags = CONTEXT_CONTROL_INTEGER;
                n = if GetThreadContext(h, &mut ctx.0) != 0 { walk(&mut ctx, &mut frames) } else { 0 };
                ResumeThread(h);
            }
            let mut g = AGG.lock();
            let Some(a) = g.as_mut() else { continue };
            a.total[e.group] += used;
            a.samples[e.group] += 1;
            if n == 0 {
                continue;
            }
            let key = &frames[..n];
            if let Some(w) = a.stacks[e.group].get_mut(key) {
                *w += used;
            } else if a.nstacks < MAX_STACKS {
                a.nstacks += 1;
                a.stacks[e.group].insert(key.to_vec(), used);
            } else {
                a.overflow[e.group] += used;
            }
        }
    }
}

/// Clears the samples (`profile reset`).
pub fn reset() {
    if let Some(a) = AGG.lock().as_mut() {
        *a = Agg::new();
    }
}

struct Syms {
    ok: bool,
    cache: HashMap<u64, (String, String)>,
}

impl Syms {
    fn new() -> Syms {
        use windows_sys::Win32::System::Diagnostics::Debug::{SYMOPT_DEFERRED_LOADS, SYMOPT_UNDNAME, SymInitializeW, SymRefreshModuleList, SymSetOptions};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        unsafe {
            let p = GetCurrentProcess();
            SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | 0x200 | 0x80000);
            // (Already initialized by exception.rs is fine: only the refresh matters then.)
            SymInitializeW(p, std::ptr::null(), 1);
            let ok = SymRefreshModuleList(p) != 0;
            Syms { ok, cache: HashMap::new() }
        }
    }

    /// (module, function) of a code address; `ret` for a return address (looks up addr - 1).
    fn lookup(&mut self, addr: u64, ret: bool) -> (String, String) {
        let key = if ret { addr.wrapping_sub(1) } else { addr };
        if let Some(v) = self.cache.get(&key) {
            return v.clone();
        }
        let module = module_of(key);
        let mut func = String::new();
        unsafe {
            use windows_sys::Win32::System::Diagnostics::Debug::{SYMBOL_INFOW, SymFromAddrW};
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let mut buf = vec![0u64; (std::mem::size_of::<SYMBOL_INFOW>() + 2048) / 8 + 1];
            let si = buf.as_mut_ptr() as *mut SYMBOL_INFOW;
            (*si).SizeOfStruct = std::mem::size_of::<SYMBOL_INFOW>() as u32;
            (*si).MaxNameLen = 1000;
            let mut disp = 0u64;
            let _ = self.ok;
            if SymFromAddrW(GetCurrentProcess(), key, &mut disp, si) != 0 && disp < 0x10000 {
                let n = ((*si).NameLen as usize).min(1000);
                let name = std::slice::from_raw_parts((*si).Name.as_ptr(), n);
                func = String::from_utf16_lossy(name);
            }
        }
        if func.is_empty() {
            func = "(no symbol)".to_string();
        }
        let v = (module, func);
        self.cache.insert(key, v.clone());
        v
    }
}

fn module_of(addr: u64) -> String {
    use windows_sys::Win32::System::LibraryLoader::{GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW};
    unsafe {
        let mut m = std::ptr::null_mut();
        if GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, addr as *const u16, &mut m) == 0 {
            return "?".into();
        }
        let mut buf = [0u16; 260];
        let n = GetModuleFileNameW(m, buf.as_mut_ptr(), buf.len() as u32) as usize;
        let path = String::from_utf16_lossy(&buf[..n.min(buf.len())]);
        let file = path.rsplit('\\').next().unwrap_or(&path).to_ascii_lowercase();
        file.strip_suffix(".dll").or_else(|| file.strip_suffix(".exe")).unwrap_or(&file).to_string()
    }
}

fn top(m: HashMap<String, u64>, n: usize) -> Vec<(String, u64)> {
    let mut v: Vec<(String, u64)> = m.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    v.truncate(n);
    v
}

/// The window's profile (`profile report`); empty if the profiler is off.
pub fn report() -> String {
    use std::fmt::Write;
    let g = AGG.lock();
    let Some(a) = g.as_ref() else { return String::new() };
    let mut syms = Syms::new();
    let all: u64 = a.total.iter().sum::<u64>().max(1);
    let secs = a.since.elapsed().as_secs_f64();
    let mut s = format!("    host profile ({secs:.1} s, {} distinct stacks, sampled gpu-* threads weighted by cycles used):\n", a.nstacks);
    let mut folded = String::new();
    for (gi, gname) in GROUPS.iter().enumerate() {
        let total = a.total[gi];
        if total == 0 {
            continue;
        }
        let t = total as f64;
        let (mut leaf, mut incl, mut leafmod, mut sysc): (HashMap<String, u64>, HashMap<String, u64>, HashMap<String, u64>, HashMap<String, u64>) = Default::default();
        let mut sys_total = 0u64;
        let (mut wait_total, mut run_total) = (0u64, 0u64);
        let mut waitby: HashMap<String, u64> = HashMap::new();
        for (st, &w) in &a.stacks[gi] {
            let names: Vec<(String, String)> = st.iter().enumerate().map(|(i, &ad)| syms.lookup(ad, i > 0)).collect();
            let (m0, f0) = &names[0];
            *leafmod.entry(m0.clone()).or_insert(0) += w;
            if m0 == "ntdll" && (f0.starts_with("Nt") || f0.starts_with("Zw")) {
                *sysc.entry(f0.clone()).or_insert(0) += w;
                sys_total += w;
            }
            // A thread asleep at the sample: its cycles were used before it went to sleep, so
            // they go to the waiting caller (our first named frame), not to the tables below.
            let waiting = m0 == "ntdll" && (f0.contains("WaitFor") || f0.contains("DelayExecution"));
            if waiting {
                wait_total += w;
                let caller = names.iter().find(|(m, f)| m == "regaliant" && f != "(no symbol)" && !f.contains("parking_lot") && !f.contains("::wait") && !f.contains("WaitOnAddress")).map(|(m, f)| format!("{m}!{f}")).unwrap_or_else(|| "(no named caller)".into());
                *waitby.entry(caller).or_insert(0) += w;
            } else {
                run_total += w;
                *leaf.entry(format!("{m0}!{f0}")).or_insert(0) += w;
            }
            let mut seen: Vec<String> = Vec::with_capacity(names.len());
            for (m, f) in names.iter().filter(|_| !waiting) {
                let l = format!("{m}!{f}");
                if !seen.contains(&l) {
                    *incl.entry(l.clone()).or_insert(0) += w;
                    seen.push(l);
                }
            }
            if folded.len() < FOLDED_CAP {
                let _ = write!(folded, "{gname}");
                for (m, f) in names.iter().rev() {
                    let _ = write!(folded, ";{m}!{f}");
                }
                let _ = writeln!(folded, " {w}");
            }
        }
        let over = if a.overflow[gi] > 0 { format!(" ({:.1}% in stacks past the cap)", a.overflow[gi] as f64 * 100.0 / t) } else { String::new() };
        let _ = writeln!(s, "      [{gname}] {:.1}% of the sampled cycles, {} samples, {:.1}% in ntdll syscall stubs, {:.1}% asleep at the sample (cycles used before sleeping){over}", t * 100.0 / all as f64, a.samples[gi], sys_total as f64 * 100.0 / t, wait_total as f64 * 100.0 / t);
        let r = (run_total as f64).max(1.0);
        for (title, map, n, d) in [("running: leaf functions (exclusive, % of running cycles)", leaf, 30, r), ("running: inclusive functions (once per stack, % of running cycles)", incl, 60, r), ("asleep at the sample, by our waiting caller (% of all)", waitby, 15, t), ("leaf modules (% of all)", leafmod, 12, t), ("syscall stubs at the leaf (% of all)", sysc, 20, t)] {
            let _ = writeln!(s, "        {title}:");
            for (l, c) in top(map, n) {
                let _ = writeln!(s, "          {:5.1}%  {l}", c as f64 * 100.0 / d);
            }
        }
    }
    drop(g);
    folded.truncate(FOLDED_CAP);
    match crate::run_dir() {
        Some(dir) => {
            let path = dir.join(format!("hostprof-{}.folded", crate::gpu::FRAMES.load(Ordering::Relaxed)));
            match std::fs::write(&path, folded.as_bytes()) {
                Ok(()) => {
                    let _ = writeln!(s, "    host profile folded stacks: {}", path.display());
                }
                Err(e) => {
                    let _ = writeln!(s, "    host profile folded stacks not written: {e}");
                }
            }
        }
        None => s.push_str("    host profile folded stacks not written: no run directory\n"),
    }
    s
}
