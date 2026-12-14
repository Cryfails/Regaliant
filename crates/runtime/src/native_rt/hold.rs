//! Held pages, released at the CPU's first access (NATIVE-DESIGN.md 7l). Pages the GPU writes and
//! the CPU seldom touches are held: their GPU stores set no marks (the written-bit map's held
//! region), so the gathers leave them out, and their guest memory is no-access through the host.
//! A CPU access to one stops its thread at the fault (the host suspends it and posts it), and the
//! service thread here releases the page: in the executor's queue's order
//! (`::native::exec::Releaser`), its held bit cleared and its words copied from the mirror into
//! guest memory through its import, after all the work submitted before; then the page read-write
//! and the thread resumed. A page released for an access is not held again. The memory manager's
//! and the host's changes release the held pages they touch first (`release_sync`, from
//! `memhooks`). The executor's uploads from guest memory pass over held pages (their truth is the
//! mirror's), and an import leaves only with its held pages released first (`release_import`: a
//! release copies through the page's import, and a mapping change drops every import it touches
//! whole, its pages outside the change still held: the device was lost on 2026-12-09 at a release
//! writing into an import freed 0.35 s before, run -101230).

use parking_lot::Mutex;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const PAGE: u64 = 4096;

/// Why pages were released (the census's columns).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Why {
    /// A thread's access faulted on one (the service).
    Fault = 0,
    /// The memory manager or the host is about to change them (`release_sync`).
    Hook = 1,
    /// The holds turned off (`native set hold 0`); these may be held again.
    Off = 2,
    /// Their import is about to be dropped or given back (`release_import`); these may be held
    /// again under the next one.
    Drop = 3,
}

impl Why {
    /// The census's slot for its pages.
    fn slot(self) -> usize {
        match self {
            Why::Fault => 5,
            Why::Hook => 6,
            Why::Off => 7,
            Why::Drop => 17,
        }
    }
}

struct State {
    rel: Option<::native::exec::Releaser>,
    /// The bitmap's base (the written-bit map's span).
    base: u64,
    /// The held pages (page addresses): their import's buffer and the page's offset in it.
    held: BTreeMap<u64, (ash::vk::Buffer, u64)>,
    /// Pages released for an access, never held again.
    gone: BTreeSet<u64>,
}

static STATE: Mutex<State> = Mutex::new(State { rel: None, base: 0, held: BTreeMap::new(), gone: BTreeSet::new() });
static ON: AtomicBool = AtomicBool::new(false);
/// Pages held now.
static HELD_N: AtomicU64 = AtomicU64::new(0);

/// The census (`stats_line`): 0 pages offered to hold, 1 held, 2 refused by the host (a fault
/// disarmed them meanwhile), 3 offered but not armed or already held or released, 4 release
/// submissions, 5-7 pages released by `Why`, 8 fault requests, 9 their waits from the fault to
/// the resume (ns), 10 the longest, 11 requests from outside the title's code (the runtime's
/// threads, the driver's), 12 resumes that failed, 13 release or hold errors, 14 the release
/// submissions' waits for their fence (ns), 15 requests for pages no longer held, 16 pages held
/// by the host without this module's record (made read-write as found), 17 pages released as
/// their import left, 18 imports freed with a page still held through them (none, or a path that
/// drops imports without `release_import`).
static N: [AtomicU64; 19] = [const { AtomicU64::new(0) }; 19];
/// The faulting instructions (host addresses) by count, the first 64 met.
static RIPS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// The first error met (for the census's line).
static FIRST_ERR: Mutex<Option<String>> = Mutex::new(None);

fn add(i: usize, v: u64) {
    N[i].fetch_add(v, Ordering::Relaxed);
}

fn note_err(e: String) {
    add(13, 1);
    let mut f = FIRST_ERR.lock();
    if f.is_none() {
        *f = Some(e);
    }
}

/// Whether the service runs (holds may be made).
pub fn on() -> bool {
    ON.load(Ordering::Acquire)
}

/// Pages held now.
pub fn held_now() -> u64 {
    HELD_N.load(Ordering::Relaxed)
}

/// Starts the service with `rel` (the executor's queue), the bitmap based at `base` (the
/// written-bit map's span): holds may be made from now on. False when not hosted or started.
pub fn start(rel: ::native::exec::Releaser, base: u64) -> bool {
    if !crate::hosted::on() || ON.load(Ordering::Acquire) {
        return false;
    }
    {
        let mut st = STATE.lock();
        st.rel = Some(rel);
        st.base = base;
    }
    crate::hosted::set_held_served(true);
    if std::thread::Builder::new().name("native-release".into()).spawn(serve).is_err() {
        crate::hosted::set_held_served(false);
        return false;
    }
    ON.store(true, Ordering::Release);
    true
}

/// The service: the host's requests taken, their pages released, their threads resumed. It
/// writes no log line (a thread it waits for could hold the log's lock), reads no guest memory,
/// and takes no lock but `STATE` and, inside a release, `QUEUE_LOCK` and the arming's.
fn serve() {
    let mut reqs: Vec<crate::hosted::HeldRequest> = Vec::new();
    let mut pages: Vec<u64> = Vec::new();
    loop {
        crate::hosted::wait_held(20);
        reqs.clear();
        crate::hosted::take_held(&mut reqs);
        if reqs.is_empty() {
            continue;
        }
        pages.clear();
        for r in &reqs {
            add(8, 1);
            if ::native::exec::held_page(r.page) {
                pages.push(r.page);
            } else if crate::hosted::held(r.page) {
                // (A page the host holds that this module has no record of: made read-write as it
                // is, so its thread cannot fault on it for ever.)
                add(16, 1);
                let _ = crate::hosted::release(r.page, PAGE);
            } else {
                add(15, 1);
            }
        }
        release(&pages, Why::Fault);
        for r in &reqs {
            if !(crate::mem::GUEST_BASE..crate::mem::GUEST_END).contains(&r.rip) {
                add(11, 1);
            }
            {
                let mut v = RIPS.lock();
                match v.iter().position(|e| e.0 == r.rip) {
                    Some(i) => v[i].1 += 1,
                    None if v.len() < 64 => v.push((r.rip, 1)),
                    None => {}
                }
            }
            match crate::hosted::resume_waiter(r) {
                Ok(ns) => {
                    add(9, ns);
                    N[10].fetch_max(ns, Ordering::Relaxed);
                }
                Err(_) => add(12, 1),
            }
        }
    }
}

/// The word `w` of the held region (32 pages) as the bitmap has it.
fn word_value(w: u32) -> u32 {
    let k = (w / 2) as usize;
    (::native::exec::HELD_BITS[k].load(Ordering::Relaxed) >> (32 * (w % 2))) as u32
}

/// Holds `cands` ((page address, its import's buffer, the page's offset in it)), each armed,
/// known to the mirror and not written by the CPU since its last copy there, under an import old
/// enough to protect (the caller's checks): through the host (no-access; a page a fault disarmed
/// meanwhile is refused), then their held bits set on the GPU in the queue's order, before any
/// release of them can be submitted; `max` of them at most (the host's calls wait). Returns
/// (held, refused by the host).
pub fn hold_pages(cands: &[(u64, ash::vk::Buffer, u64)], max: usize) -> (u64, u64) {
    if !on() || cands.is_empty() {
        return (0, 0);
    }
    // (Not while a release waits for its fence: the next round.)
    let Some(mut st) = STATE.try_lock() else { return (0, 0) };
    let base = st.base;
    let mut c: Vec<(u64, ash::vk::Buffer, u64)> = cands.iter().filter(|e| e.0 >= base && e.0 & (PAGE - 1) == 0 && !st.held.contains_key(&e.0) && !st.gone.contains(&e.0) && crate::hosted::armed(e.0) && !crate::hosted::held(e.0)).copied().collect();
    c.sort_unstable_by_key(|e| e.0);
    c.dedup_by_key(|e| e.0);
    add(0, cands.len() as u64);
    add(3, (cands.len() - c.len()) as u64);
    c.truncate(max);
    // (Runs of neighbouring pages, `HOLD_RUNS` a request.)
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for e in &c {
        match runs.last_mut() {
            Some(r) if r.1 == e.0 => r.1 = e.0 + PAGE,
            _ => runs.push((e.0, e.0 + PAGE)),
        }
    }
    let mut took: Vec<(u64, u64)> = Vec::new();
    let mut refused = 0u64;
    for chunk in runs.chunks(crate::hosted::HOLD_RUNS) {
        let ok = crate::hosted::hold_by_host(chunk);
        for (r, o) in chunk.iter().zip(ok) {
            if o {
                took.push(*r);
            } else {
                refused += (r.1 - r.0) / PAGE;
            }
        }
    }
    let mut words: BTreeSet<u32> = BTreeSet::new();
    let mut n = 0u64;
    let mut k = 0usize;
    for e in &c {
        while k < took.len() && took[k].1 <= e.0 {
            k += 1;
        }
        if k >= took.len() || took[k].0 > e.0 {
            continue;
        }
        st.held.insert(e.0, (e.1, e.2));
        let i = (e.0 - base) >> 12;
        ::native::exec::HELD_BITS[(i / 64) as usize].fetch_or(1 << (i % 64), Ordering::AcqRel);
        words.insert((i / 32) as u32);
        n += 1;
    }
    if n > 0 {
        ::native::exec::HELD_BASE.store(base, Ordering::Release);
        HELD_N.fetch_add(n, Ordering::Relaxed);
        let words: Vec<(u32, u32)> = words.iter().map(|&w| (w, word_value(w))).collect();
        if let Some(r) = st.rel.as_mut()
            && let Err(e) = r.run(&words, &[], false)
        {
            // (The pages stay held through the host: their GPU stores keep their marks, the
            // release copies the mirror's words all the same.)
            note_err(format!("a hold's held words not written: {e}"));
        }
    }
    add(1, n);
    add(2, refused);
    (n, refused)
}

/// Releases the held ones of `pages` (page addresses) and their held neighbours in the same
/// import (16 pages each way at most: a thread touching one tends to touch the next): their held
/// bits cleared and their words copied from the mirror into guest memory in the executor's
/// queue's order, waited for, then the pages read-write. Returns the pages released.
pub fn release(pages: &[u64], why: Why) -> u64 {
    let mut st = STATE.lock();
    if st.held.is_empty() {
        return 0;
    }
    let mut set: BTreeSet<u64> = BTreeSet::new();
    for &p in pages {
        let p = p & !(PAGE - 1);
        let Some(&(buf, _)) = st.held.get(&p) else { continue };
        set.insert(p);
        for dir in [-1i64, 1] {
            let mut q = p;
            for _ in 0..16 {
                q = q.wrapping_add_signed(dir * PAGE as i64);
                match st.held.get(&q) {
                    Some(&(b, _)) if b == buf => {
                        set.insert(q);
                    }
                    _ => break,
                }
            }
        }
    }
    if set.is_empty() {
        return 0;
    }
    // (`DS_NATIVE_EXEC_TRACE_WATCH`: releases in the traced program's watched buffers logged, the
    // first 200.)
    {
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        let mut by: BTreeMap<u64, u64> = BTreeMap::new();
        for &p in &set {
            if let Some(b) = super::exec::trace_watched(p) {
                *by.entry(b).or_default() += 1;
            }
        }
        for (b, n) in by {
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 200 {
                crate::info!("native hold: watched buffer {b:#x}: {n} of its held pages released ({why:?})");
            }
        }
    }
    let base = st.base;
    // (The words as they will be: these pages' bits cleared there first, in the bitmap only once
    // their words are back, so the uploads pass over them meanwhile.)
    let mut clear: HashMap<u32, u32> = HashMap::new();
    let mut copies: Vec<(u64, u64, ash::vk::Buffer, u64)> = Vec::with_capacity(set.len());
    for &p in &set {
        if let Some((buf, off)) = st.held.remove(&p) {
            copies.push((p, PAGE, buf, off));
        }
        let i = (p - base) >> 12;
        *clear.entry((i / 32) as u32).or_default() |= 1 << (i % 32);
        if why == Why::Fault || why == Why::Hook {
            st.gone.insert(p);
        }
    }
    copies.sort_unstable_by_key(|c| (c.2, c.0));
    let mut words: Vec<(u32, u32)> = clear.iter().map(|(&w, &m)| (w, word_value(w) & !m)).collect();
    words.sort_unstable();
    match st.rel.as_mut().map(|r| r.run(&words, &copies, true)) {
        Some(Ok(ns)) => add(14, ns),
        Some(Err(e)) => note_err(format!("a release of {} pages: {e}", set.len())),
        None => {}
    }
    add(4, 1);
    for &p in &set {
        let i = (p - base) >> 12;
        ::native::exec::HELD_BITS[(i / 64) as usize].fetch_and(!(1 << (i % 64)), Ordering::AcqRel);
    }
    // (Then read-write, run by run.)
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for &p in &set {
        match runs.last_mut() {
            Some(r) if r.1 == p => r.1 = p + PAGE,
            _ => runs.push((p, p + PAGE)),
        }
    }
    for (lo, hi) in runs {
        if let Err(e) = crate::hosted::release(lo, hi - lo) {
            note_err(format!("pages not made read-write: {e}"));
        }
    }
    let n = set.len() as u64;
    HELD_N.fetch_sub(n.min(HELD_N.load(Ordering::Relaxed)), Ordering::Relaxed);
    if st.held.is_empty() {
        ::native::exec::HELD_BASE.store(0, Ordering::Release);
    }
    add(why.slot(), n);
    n
}

/// The held pages of guest [base, base + len) released before the memory manager or the host
/// changes them (a commit or protection change resets their protection, a decommit drops them, a
/// host write fails on a no-access page).
pub fn release_sync(base: u64, len: u64) {
    if HELD_N.load(Ordering::Relaxed) == 0 || !::native::exec::held_any(base, len) {
        return;
    }
    let mut pages = Vec::new();
    let mut p = base & !(PAGE - 1);
    let end = base.saturating_add(len);
    while p < end {
        if ::native::exec::held_page(p) {
            pages.push(p);
        }
        p += PAGE;
    }
    release(&pages, Why::Hook);
}

/// The held pages of an import about to leave (guest [lo, hi), dropped for a mapping change or
/// given back) released while it still lives: a release copies through it. Returns the pages.
pub fn release_import(lo: u64, hi: u64) -> u64 {
    if HELD_N.load(Ordering::Relaxed) == 0 || !any_in(lo, hi) {
        return 0;
    }
    let pages: Vec<u64> = STATE.lock().held.range(lo..hi).map(|(&p, _)| p).collect();
    let mut n = 0;
    for chunk in pages.chunks(4096) {
        n += release(chunk, Why::Drop);
    }
    n
}

/// An import's buffer about to be freed: counted (and its first noted as an error) if a held page
/// still copies through it. Not checked while a release waits for its fence.
pub fn import_freed(buf: ash::vk::Buffer) {
    if !on() || HELD_N.load(Ordering::Relaxed) == 0 {
        return;
    }
    if let Some(st) = STATE.try_lock()
        && let Some((&p, _)) = st.held.iter().find(|(_, v)| v.0 == buf)
    {
        drop(st);
        add(18, 1);
        note_err(format!("an import freed with page {p:#x} still held through it"));
    }
}

/// Every held page released (the holds turned off): they may be held again later.
pub fn release_all() -> u64 {
    let pages: Vec<u64> = STATE.lock().held.keys().copied().collect();
    let mut n = 0;
    for chunk in pages.chunks(4096) {
        n += release(chunk, Why::Off);
    }
    n
}

/// Whether guest [lo, hi) holds a held page.
pub fn any_in(lo: u64, hi: u64) -> bool {
    hi > lo && ::native::exec::held_any(lo, hi - lo)
}

/// The census as a line (for the executor's logs).
pub fn stats_line() -> String {
    let g = |i: usize| N[i].load(Ordering::Relaxed);
    let reqs = g(8);
    let mut rips: Vec<(u64, u64)> = RIPS.lock().clone();
    rips.sort_by_key(|e| std::cmp::Reverse(e.1));
    let rips: Vec<String> = rips.iter().take(8).map(|&(r, c)| format!("{} {c}", if (crate::mem::GUEST_BASE..crate::mem::GUEST_END).contains(&r) { crate::exception::describe_guest(r) } else { crate::exception::host_symbol(r) })).collect();
    let (runs, wmax) = STATE.try_lock().and_then(|s| s.rel.as_ref().map(|r| (r.runs, r.wait_max_ns))).unwrap_or((0, 0));
    format!(
        "{} pages held now; {} offered, {} held, {} refused by the host, {} not armed or held before; {} releases ({} submissions, their fences {:.2} ms on average, at most {:.2}): {} pages for faults, {} for the memory manager or the host, {} turned off, {} as their import left ({} imports freed with a page held through them); {} faults ({} outside the title's code, {} for pages no longer held, {} held without a record), waiting {:.2} ms on average from the fault to the resume, at most {:.2}, {} resumes failed; {} KiB of uploads passed over held pages; errors {}{}; by instruction: {}",
        held_now(),
        g(0),
        g(1),
        g(2),
        g(3),
        g(4),
        runs,
        g(14) as f64 / 1e6 / g(4).max(1) as f64,
        wmax as f64 / 1e6,
        g(5),
        g(6),
        g(7),
        g(17),
        g(18),
        reqs,
        g(11),
        g(15),
        g(16),
        g(9) as f64 / 1e6 / reqs.max(1) as f64,
        g(10) as f64 / 1e6,
        g(12),
        ::native::exec::HELD_SKIPPED.load(Ordering::Relaxed) >> 10,
        g(13),
        FIRST_ERR.lock().as_ref().map(|e| format!(" (the first: {e})")).unwrap_or_default(),
        if rips.is_empty() { "none".to_string() } else { rips.join(", ") }
    )
}

/// (Releases, pages released for faults, faults, their waits in ns): the A/B phases' counts.
pub fn counts() -> [u64; 4] {
    [N[4].load(Ordering::Relaxed), N[5].load(Ordering::Relaxed), N[8].load(Ordering::Relaxed), N[9].load(Ordering::Relaxed)]
}
