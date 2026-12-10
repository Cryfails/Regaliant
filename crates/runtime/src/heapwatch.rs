//! `DS_HEAP_WATCH=<addr>[:<len>],...` (research only; off unless the variable is set): a CPU write watch on up to four fixed guest
//! addresses, to name the writer of a heap word that is overwritten (boots 7 and 11 of the live host: the same block, 0x1008bfec00,
//! was found overwritten in two boots; the ring of `heapprobe` shows no alloc or free over it, so the writer is not an allocator
//! event).
//!
//! The switch. A comma list of up to four entries, each `<hex address>` or `<hex address>:<len>` with len 1, 2, 4 or 8 (default 8) and
//! the address aligned to len (the debug registers' own rule). Anything else is a named refusal logged once and that entry skipped:
//! `more than four entries`, `address below 0x10000`, `length not 1, 2, 4 or 8`, `address not aligned to its length`, `not hex`.
//!
//! How. The entries take the CPU's debug registers DR0 to DR3 (entry i in DRi) as data-WRITE breakpoints (DR7: local enable, R/W = 01,
//! LEN as asked) through the watch slots `exception.rs` already has (`SLOT_ADDR`, `SLOT_MODE`; `DS_WATCH` and the gate-word watch
//! `ginst` share those slots, so with this switch on they are ignored, logged once, and `set_watch` of a slot this switch owns is
//! refused). Debug registers belong to a thread, so every thread of the process gets them set:
//!  - threads that register themselves at their start (a guest thread entering `thread::enter`, the GPU, decode and precompile workers:
//!    `arm_watch_current_thread`) are armed at creation, by themselves, before they run the work;
//!  - every other thread (driver and library threads, the process's main thread, a thread created without registering) is found by a
//!    low-rate scan: `scan_once`, every 250 ms on a thread of its own, enumerates the process's threads (a Toolhelp snapshot, about a
//!    millisecond) and arms each one not armed yet (suspend, `SetThreadContext` with DR0 to DR3 and DR7, resume; no lock, no allocation
//!    and no log between suspend and resume). A thread created without registering can therefore write its first 250 ms unwatched; a
//!    registered one never can.
//!
//! The hit. A data breakpoint traps after the writing instruction as STATUS_SINGLE_STEP, which the port's vectored handler
//! (`exception::veh_body`, code 0x80000004, `handle_single_step`) already takes for its own single steps. It tells the two apart by DR6:
//! the low four bits are set only when a debug register fired (B0 to B3, and only a slot this switch owns counts here), while the
//! port's own step after a patched breakpoint (`REARM`, trap flag) leaves them clear and sets BS (bit 14); a step and a hit on the same
//! instruction are both handled (the hit first, then the re-arm). On a hit the handler stores ONE fixed 64-byte record and continues:
//! `[rdtsc, entry | thread id << 4 | flip << 32, pc after the write, the 8 bytes now at the address, three return addresses, word at
//! [rsp]]`; the return addresses follow the frame-pointer chain from `rbp` (`[rbp+8]`, then `[[rbp]+8]`, then one more link; each
//! link read only inside a committed readable region, the chain only while it climbs), `[rsp]` is kept raw for a leaf function whose
//! caller `rbp` does not name. No log line, no allocation, no lock. Then DR6 is cleared and execution continues.
//!
//! Storage, per entry: the FIRST 16 hits (never overwritten) and the LAST 64 (a ring), 80 records of 64 bytes, 20 KiB for all four.
//! The record's first word is its rdtsc, stored last (release) and zeroed first, so the report skips a record a writer is in the middle
//! of. Thread names are looked up from the thread id when the report prints (`GetThreadDescription`, set by the port at thread start).
//!
//! The report (at any fatal fault, beside the heap report): for each entry the hit count, then its hits oldest first (all when under
//! 64, else the first 16 and the last 48) merged in time order, by rdtsc, with the ring records of `heapprobe`'s ring mode that cover
//! the watched bytes (alloc, free, deleter free: thread, flip, callers, flush): a write that comes after the covering block's free
//! stands out.
//!
//! Cost. Off: nothing runs (no thread, no register set; `arm_watch_current_thread` reads the switch once per thread start; a debug
//! exception cannot occur). On: a hit costs the exception dispatch (the kernel's, the debug trap and the handler's entry: a few
//! microseconds; the unit test measures it) plus the record (one rdtsc, one frame number, one or two region queries for the stack, up
//! to six loads, eight stores). The cost is per write to a watched address, not per frame: the three addresses of boot 12 are
//! heap words, written only when the heap's own code or a stray writer touches them. The scan: one snapshot per 250 ms on its own
//! thread, about 0.4% of one core. Memory: 20 KiB.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Debug registers the CPU has.
pub const MAX_ENTRIES: usize = 4;
/// Hits kept for good per entry (the oldest), and the ring of the newest.
const FIRST: usize = 16;
const LAST: usize = 64;
/// How many hits the report prints at most per entry: all under this many, else `FIRST` oldest and `SHOW_LAST` newest.
const SHOW_ALL: u64 = 64;
const SHOW_LAST: u64 = 48;
/// The scan's period.
const SCAN_MS: u64 = 250;

/// One hit record (see the module doc).
struct Rec([AtomicU64; 8]);

impl Rec {
    const NEW: Rec = Rec([const { AtomicU64::new(0) }; 8]);

    /// Stores a record: the first word zero while the others change, then the rdtsc (never 0) released.
    #[inline]
    fn put(&self, w: &[u64; 8]) {
        self.0[0].store(0, Ordering::Relaxed);
        for k in 1..8 {
            self.0[k].store(w[k], Ordering::Relaxed);
        }
        self.0[0].store(w[0].max(1), Ordering::Release);
    }

    /// The record when it was whole while read.
    fn get(&self) -> Option<[u64; 8]> {
        let t = self.0[0].load(Ordering::Acquire);
        if t == 0 {
            return None;
        }
        let mut r = [0u64; 8];
        r[0] = t;
        for k in 1..8 {
            r[k] = self.0[k].load(Ordering::Relaxed);
        }
        (self.0[0].load(Ordering::Acquire) == t).then_some(r)
    }
}

struct Entry {
    addr: AtomicU64,
    len: AtomicU64,
    hits: AtomicU64,
    first: [Rec; FIRST],
    last: [Rec; LAST],
}

impl Entry {
    const NEW: Entry = Entry { addr: AtomicU64::new(0), len: AtomicU64::new(0), hits: AtomicU64::new(0), first: [Rec::NEW; FIRST], last: [Rec::NEW; LAST] };
}

static ENTRIES: [Entry; MAX_ENTRIES] = [Entry::NEW; MAX_ENTRIES];
/// Entries in use: entry i is debug register i.
static N: AtomicUsize = AtomicUsize::new(0);
/// The rdtsc and the instant at the switch's start, to turn tick differences into milliseconds.
static CLOCK: OnceLock<(u64, std::time::Instant)> = OnceLock::new();

#[inline]
fn tsc() -> u64 {
    // SAFETY: `rdtsc` has no preconditions.
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// Whether any entry is armed.
#[inline]
pub fn on() -> bool {
    N.load(Ordering::Relaxed) != 0
}

/// Whether debug register `slot` belongs to this switch.
#[inline]
pub fn owns(slot: usize) -> bool {
    slot < N.load(Ordering::Relaxed)
}

/// The switch's value as entries (address, length), and the refusals by name (entry text, reason).
fn parse(v: &str) -> (Vec<(u64, u64)>, Vec<(String, &'static str)>) {
    let mut ok = Vec::new();
    let mut refused = Vec::new();
    for item in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (a, l) = match item.split_once(':') {
            Some((a, l)) => (a, Some(l)),
            None => (item, None),
        };
        let Ok(addr) = u64::from_str_radix(a.trim().trim_start_matches("0x"), 16) else {
            refused.push((item.to_string(), "address is not hex"));
            continue;
        };
        let len = match l {
            None => 8,
            Some(l) => match l.trim().parse::<u64>() {
                Ok(n @ (1 | 2 | 4 | 8)) => n,
                _ => {
                    refused.push((item.to_string(), "length is not 1, 2, 4 or 8"));
                    continue;
                }
            },
        };
        if addr < 0x1_0000 {
            refused.push((item.to_string(), "address is below 0x10000"));
            continue;
        }
        if addr % len != 0 {
            refused.push((item.to_string(), "address is not aligned to its length"));
            continue;
        }
        if ok.len() >= MAX_ENTRIES {
            refused.push((item.to_string(), "more than four entries (the CPU has four debug registers)"));
            continue;
        }
        ok.push((addr, len));
    }
    (ok, refused)
}

/// Stores the entries (resets their hits). Entry i is debug register i.
fn set_entries(list: &[(u64, u64)]) {
    CLOCK.get_or_init(|| (tsc(), std::time::Instant::now()));
    N.store(0, Ordering::SeqCst);
    for (i, &(a, l)) in list.iter().enumerate().take(MAX_ENTRIES) {
        let e = &ENTRIES[i];
        e.hits.store(0, Ordering::SeqCst);
        for r in e.first.iter().chain(e.last.iter()) {
            r.0[0].store(0, Ordering::SeqCst);
        }
        e.addr.store(a, Ordering::SeqCst);
        e.len.store(l, Ordering::SeqCst);
    }
    N.store(list.len().min(MAX_ENTRIES), Ordering::SeqCst);
}

/// Reads `DS_HEAP_WATCH`, puts the entries into the watch slots and starts the scan (once, from `exception::watch_env_init`, before any
/// thread arms itself). Returns whether the switch is on.
pub fn init_from_env() -> bool {
    let Ok(v) = std::env::var("DS_HEAP_WATCH") else { return false };
    let (list, refused) = parse(&v);
    for (item, why) in &refused {
        crate::warn!("heap watch: entry '{item}' refused: {why}");
    }
    if list.is_empty() {
        crate::warn!("heap watch: DS_HEAP_WATCH '{v}' holds no valid entry; the watch stays off");
        return false;
    }
    set_entries(&list);
    crate::exception::heap_watch_set_slots(&list);
    for (i, (a, l)) in list.iter().enumerate() {
        crate::info!("heap watch: DR{i} = {a:#x}:{l} (write)");
    }
    let ok = std::thread::Builder::new().name("heapwatch-scan".to_string()).spawn(scan_loop).is_ok();
    crate::info!(
        "heap watch: on; {} entries; threads that register at their start are armed there, the rest by a scan every {SCAN_MS} ms ({}); no log line per hit",
        list.len(),
        if ok { "started" } else { "NOT started: the thread could not be created" }
    );
    true
}

fn scan_loop() {
    let mut armed = std::collections::HashSet::new();
    loop {
        scan_once(&mut armed);
        std::thread::sleep(std::time::Duration::from_millis(SCAN_MS));
    }
}

/// One scan: arms every thread of this process that is not armed yet (and not registered: those armed themselves at their start), and
/// forgets the ids of threads that no longer exist (a thread id can be reused). Returns how many threads it armed.
pub(crate) fn scan_once(armed: &mut std::collections::HashSet<u32>) -> usize {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next};
    use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetCurrentThreadId};
    // SAFETY: no preconditions.
    let (pid, me) = unsafe { (GetCurrentProcessId(), GetCurrentThreadId()) };
    // SAFETY: a snapshot handle, closed below.
    let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    if snap == INVALID_HANDLE_VALUE {
        return 0;
    }
    let mut tids: Vec<u32> = Vec::new();
    // SAFETY: THREADENTRY32 is plain data; dwSize is set as the API requires.
    unsafe {
        let mut te: THREADENTRY32 = std::mem::zeroed();
        te.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
        let mut ok = Thread32First(snap, &mut te) != 0;
        while ok {
            if te.th32OwnerProcessID == pid {
                tids.push(te.th32ThreadID);
            }
            ok = Thread32Next(snap, &mut te) != 0;
        }
        CloseHandle(snap);
    }
    armed.retain(|t| tids.contains(t));
    let mut n = 0;
    for tid in tids {
        if tid == me || armed.contains(&tid) {
            continue;
        }
        if crate::exception::thread_registered(tid) || crate::exception::arm_thread_by_id(tid, false) {
            armed.insert(tid);
            n += 1;
        }
    }
    n
}

/// One word of the stack, read only inside a region the caller has found committed and readable (one region query serves every word of
/// a stack that lies in it).
struct StackReader {
    lo: u64,
    hi: u64,
}

impl StackReader {
    fn rd(&mut self, a: u64) -> Option<u64> {
        if a & 7 != 0 || a < 0x1_0000 {
            return None;
        }
        if !(self.lo <= a && a + 8 <= self.hi) {
            let (lo, hi) = crate::exception::committed_region(a)?;
            (self.lo, self.hi) = (lo, hi);
            if !(lo <= a && a + 8 <= hi) {
                return None;
            }
        }
        // SAFETY: the word lies in a committed readable region just queried.
        Some(unsafe { std::ptr::read_volatile(a as *const u64) })
    }
}

/// The handler's work for a write to debug register `slot` (called by `exception::handle_watch_hit` with the context's `rip` (the
/// instruction after the write), `rsp` and `rbp`): one record, no log, no allocation, no lock.
pub fn hit(slot: usize, rip: u64, rsp: u64, rbp: u64) {
    let e = &ENTRIES[slot];
    let addr = e.addr.load(Ordering::Relaxed);
    let n = e.hits.fetch_add(1, Ordering::Relaxed);
    // The 8 bytes now at the address (aligned down): a plain read is not a write, so it does not trap again.
    // SAFETY: the address was just written by the trapped instruction, so it is mapped.
    let value = unsafe { std::ptr::read_volatile((addr & !7) as *const u64) };
    let mut s = StackReader { lo: 0, hi: 0 };
    let tos = s.rd(rsp & !7).unwrap_or(0);
    let mut calls = [0u64; 3];
    let mut f = rbp;
    for slot_c in calls.iter_mut() {
        let Some(r) = s.rd(f.wrapping_add(8)) else { break };
        *slot_c = r;
        match s.rd(f) {
            Some(next) if next > f => f = next,
            _ => break,
        }
    }
    // SAFETY: no preconditions.
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } as u64;
    let rec = [tsc(), slot as u64 & 0xf | (tid & 0x0fff_ffff) << 4 | (crate::gpu::frame_now() & 0xffff_ffff) << 32, rip, value, calls[0], calls[1], calls[2], tos];
    if (n as usize) < FIRST {
        e.first[n as usize].put(&rec);
    }
    e.last[n as usize % LAST].put(&rec);
}

/// The hits of entry `i` by their number (0 = the oldest), from the first-16 and the last-64 stores; None when the record was
/// overwritten or is in the middle of being written.
fn hit_rec(e: &Entry, k: u64, total: u64) -> Option<[u64; 8]> {
    if total - k <= LAST as u64 {
        e.last[k as usize % LAST].get().or_else(|| if (k as usize) < FIRST { e.first[k as usize].get() } else { None })
    } else if (k as usize) < FIRST {
        e.first[k as usize].get()
    } else {
        None
    }
}

fn ticks_per_ms(now: u64) -> f64 {
    let Some(&(t0, at0)) = CLOCK.get() else { return 1.0e6 };
    let ns = at0.elapsed().as_nanos() as f64;
    if ns < 5.0e7 { 1.0e6 } else { now.wrapping_sub(t0) as f64 / (ns / 1.0e6) }
}

fn name_of(tid: u32) -> String {
    let n = crate::guestprof::thread_description(tid);
    if n.is_empty() { "?".to_string() } else { n }
}

fn hit_text(r: &[u64; 8], k: u64) -> String {
    let (tid, flip) = (((r[1] >> 4) & 0x0fff_ffff) as u32, r[1] >> 32);
    format!(
        "WRITE hit #{k}: pc after the write {}, callers {} <- {} <- {}, word at [rsp] {}, thread {tid} '{}', flip {flip}, the 8 bytes now at the address {:#018x}",
        crate::heapprobe::code_at(r[2]),
        crate::heapprobe::code_at(r[4]),
        crate::heapprobe::code_at(r[5]),
        crate::heapprobe::code_at(r[6]),
        crate::heapprobe::code_at(r[7]),
        name_of(tid),
        r[3]
    )
}

/// The report: what each watched address saw, appended to the fatal-fault text. Nothing when the switch is off.
pub fn report(out: &mut String) {
    report_with(out, crate::heapprobe::ring_records_over);
}

/// `report` with the heap ring's records over [lo, hi) given by `ring` (None = the ring is off). The fault path passes
/// `heapprobe::ring_records_over`; a test passes its own, so what it checks does not depend on the process-wide ring switch other tests set.
fn report_with(out: &mut String, ring: impl Fn(u64, u64) -> Option<Vec<(u64, String)>>) {
    use std::fmt::Write as _;
    let n = N.load(Ordering::Relaxed);
    if n == 0 {
        return;
    }
    let now = tsc();
    let per_ms = ticks_per_ms(now);
    let ago = |t: u64| format!("{:.1} ms before the fault", now.wrapping_sub(t) as f64 / per_ms);
    let _ = writeln!(out, "  HEAP WRITE WATCH (DS_HEAP_WATCH): {n} entries; each hit is a CPU write to the watched bytes, listed oldest first with the heap ring's records over them in time order");
    for (i, e) in ENTRIES.iter().enumerate().take(n) {
        let (addr, len, total) = (e.addr.load(Ordering::Relaxed), e.len.load(Ordering::Relaxed), e.hits.load(Ordering::Relaxed));
        let _ = writeln!(out, "    watch DR{i} {addr:#x}:{len}: {total} hits");
        // (time, is a hit, text) of what is printed, in time order.
        let mut items: Vec<(u64, String)> = Vec::new();
        let mut lost = 0u64;
        let picks: Vec<u64> = if total < SHOW_ALL { (0..total).collect() } else { (0..FIRST as u64).chain(total - SHOW_LAST..total).collect() };
        for k in picks {
            match hit_rec(e, k, total) {
                Some(r) => items.push((r[0], format!("{} {}", hit_text(&r, k), ago(r[0])))),
                None => lost += 1,
            }
        }
        if total >= SHOW_ALL {
            let _ = writeln!(out, "      {} hits not listed (between #{} and #{})", total - FIRST as u64 - SHOW_LAST, FIRST - 1, total - SHOW_LAST);
        }
        if lost != 0 {
            let _ = writeln!(out, "      {lost} of the listed hits were overwritten or being written when read");
        }
        match ring(addr, addr + len) {
            Some(v) => {
                let _ = writeln!(out, "      heap ring records over {addr:#x}..{:#x}: {}", addr + len, if v.is_empty() { "none held" } else { "listed in order below" });
                for (t, text) in v {
                    items.push((t, format!("HEAP RING {text} {}", ago(t))));
                }
            }
            None => {
                let _ = writeln!(out, "      heap ring records: DS_HEAP_PROBE=<heap>,ring is off, so none");
            }
        }
        items.sort_by_key(|x| x.0);
        for (_, text) in items {
            let _ = writeln!(out, "      {text}");
        }
    }
}

/// Tests: arms the entries without the environment or the threads; held by every test that touches the statics.
#[cfg(test)]
pub(crate) static TEST_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

#[cfg(test)]
pub(crate) fn test_set(list: &[(u64, u64)]) {
    set_entries(list);
    crate::exception::heap_watch_set_slots(list);
}

#[cfg(test)]
pub(crate) fn test_clear() {
    N.store(0, Ordering::SeqCst);
    crate::exception::heap_watch_clear();
}

#[cfg(test)]
pub(crate) fn test_hits(slot: usize) -> Vec<[u64; 8]> {
    let e = &ENTRIES[slot];
    let total = e.hits.load(Ordering::Relaxed);
    (0..total).filter_map(|k| hit_rec(e, k, total)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_names_each_refusal_and_keeps_the_valid_entries() {
        let (ok, bad) = parse("1008bfec08:8, 1008bfec10:8,100ed7fcb0:8");
        assert_eq!(ok, vec![(0x1008bfec08, 8), (0x1008bfec10, 8), (0x100ed7fcb0, 8)]);
        assert!(bad.is_empty());
        let (ok, bad) = parse("0x20000:4,20001:2,20002:3,xyz,10:8,30000,40000:1,50000:8,60000:8");
        assert_eq!(ok, vec![(0x20000, 4), (0x30000, 8), (0x40000, 1), (0x50000, 8)]);
        let why: Vec<&str> = bad.iter().map(|b| b.1).collect();
        assert_eq!(
            why,
            vec![
                "address is not aligned to its length",
                "length is not 1, 2, 4 or 8",
                "address is not hex",
                "address is below 0x10000",
                "more than four entries (the CPU has four debug registers)"
            ]
        );
    }

    /// A hit stores the pc, the value now at the address, three callers up the frame chain, the thread and the flip; the report prints
    /// the hits oldest first (all under 64, else the first 16 and the last 48) and nothing is lost between.
    #[test]
    fn a_hit_record_keeps_the_writer_and_the_report_lists_the_hits_in_order() {
        let _t = TEST_LOCK.lock();
        let mut mem = vec![0u64; 64];
        let base = mem.as_mut_ptr() as u64;
        // A made-up stack: rbp -> [next rbp, return 1]; next -> [next2, return 2]; next2 -> [0, return 3].
        let (f0, f1, f2) = (base + 0x100, base + 0x140, base + 0x180);
        for (f, next, ret) in [(f0, f1, 0x1111u64), (f1, f2, 0x2222), (f2, 0, 0x3333)] {
            let i = ((f - base) / 8) as usize;
            mem[i] = next;
            mem[i + 1] = ret;
        }
        mem[0] = 0xdead_beef_1234_5678;
        set_entries(&[(base, 8), (base + 8, 4)]);
        mem[1] = 0x77;
        hit(0, 0x7000_1000, base + 0xf0, f0);
        mem[0] = 0xaa;
        hit(0, 0x7000_2000, base + 0xf0, 0);
        let h = test_hits_of(0);
        assert_eq!(h.len(), 2);
        assert_eq!((h[0][2], h[0][3], h[0][4], h[0][5], h[0][6]), (0x7000_1000, 0xdead_beef_1234_5678, 0x1111, 0x2222, 0x3333));
        assert_eq!(h[0][7], mem[(0xf0 / 8) as usize]);
        assert_eq!(h[1][2], 0x7000_2000);
        assert_eq!(h[1][3], 0xaa, "the value now at the address is read at the hit");
        assert_eq!((h[1][4], h[1][5], h[1][6]), (0, 0, 0), "no frame chain");
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } as u64;
        assert_eq!((h[0][1] >> 4) & 0x0fff_ffff, tid);
        assert_eq!(h[0][1] & 0xf, 0);
        // 70 more hits: the first 16 are kept, the last 48 listed, 6 in between are not.
        for k in 0..70u64 {
            mem[0] = k;
            hit(1, 0x7100_0000 + k, base + 0xf0, 0);
        }
        let mut out = String::new();
        // The heap ring is injected as off: the process-wide ring switch belongs to the heapprobe tests and may be on in this run.
        report_with(&mut out, |_, _| None);
        assert!(out.contains("watch DR0") && out.contains("2 hits"), "{out}");
        assert!(out.find("#0:").unwrap() < out.find("#1:").unwrap(), "{out}");
        assert!(out.contains("watch DR1") && out.contains("70 hits"), "{out}");
        assert!(out.contains("6 hits not listed (between #15 and #22)"), "{out}");
        assert!(out.contains("WRITE hit #15:") && !out.contains("WRITE hit #16:") && out.contains("WRITE hit #22:") && out.contains("WRITE hit #69:"), "{out}");
        assert!(out.contains("heap ring records: DS_HEAP_PROBE=<heap>,ring is off"), "{out}");
        test_clear();
    }

    /// The ring source decides the ring line and the merge: off says so; on and empty says none held; on with records prints them in
    /// time order among the hits and over the watched range only (the report asks for [addr, addr + len)).
    #[test]
    fn the_report_names_the_heap_ring_state_and_merges_its_records_by_time() {
        let _t = TEST_LOCK.lock();
        let mut mem = vec![0u64; 8];
        let base = mem.as_mut_ptr() as u64;
        set_entries(&[(base, 8)]);
        mem[0] = 5;
        hit(0, 0x7000_1000, base, 0);
        let hit_time = test_hits(0)[0][0];
        let asked = std::cell::Cell::new((0, 0));
        let mut off = String::new();
        report_with(&mut off, |lo, hi| { asked.set((lo, hi)); None });
        assert_eq!(asked.get(), (base, base + 8));
        assert!(off.contains("heap ring records: DS_HEAP_PROBE=<heap>,ring is off, so none") && !off.contains("HEAP RING"), "{off}");
        let mut empty = String::new();
        report_with(&mut empty, |_, _| Some(Vec::new()));
        assert!(empty.contains(&format!("heap ring records over {base:#x}..{:#x}: none held", base + 8)) && !empty.contains("HEAP RING"), "{empty}");
        let mut some = String::new();
        report_with(&mut some, |_, _| Some(vec![(hit_time.wrapping_sub(10), "alloc early".to_string()), (hit_time + 10, "free late".to_string())]));
        assert!(some.contains(": listed in order below"), "{some}");
        let (a, h, f) = (some.find("HEAP RING alloc early").unwrap(), some.find("WRITE hit #0:").unwrap(), some.find("HEAP RING free late").unwrap());
        assert!(a < h && h < f, "{some}");
        test_clear();
    }

    fn test_hits_of(slot: usize) -> Vec<[u64; 8]> {
        test_hits(slot)
    }
}
