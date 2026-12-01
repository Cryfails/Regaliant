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
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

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
    /// first seen, first seen true, condition address, flags, compare value:
    /// the words of a `JOBS` entry).
    static RUN_JOB: Cell<[u64; 6]> = const { Cell::new([0; 6]) };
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
/// condition address (`cond_info`) at the first sight, flags, compare value].
/// Flags: bits 0-7 the seen hook (1 put-back, 2 test entry, 3 true without a
/// sight), 8-15 the truth hook (1 take all-true, 2 scan, 3 release; set by
/// the stamp that won), 16-23 the condition slot at first sight (0 none, 1
/// +0xa8, 2 +0xc0, 3 callback), 24-31 its op (+0xb8 or +0xd0). A job's entry
/// ends when a worker runs it (`run_hook` copies the stamps to its thread).
/// Racy by design (diagnosis only: a torn entry is a lost sample).
static JOBS: [[AtomicU64; 6]; JT] = [const { [const { AtomicU64::new(0) }; 6] }; JT];
/// The title's image (base, size), for eboot offsets in the report.
static IMAGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The title's image base (0 before it is known).
pub fn image_base() -> u64 {
    IMAGE[0].load(Ordering::Relaxed)
}

/// The batch seq of the GPU write that made the label at `addr` (0: not a GPU label or unknown).
pub fn lbl_seq(addr: u64) -> u64 {
    let l = lbl_find(addr);
    if l[0] != 0 && l[3] & 0xff == 1 { l[2] } else { 0 }
}

/// The table entry of `job`, else a free one (its key is not written).
fn find(job: u64) -> &'static [AtomicU64; 6] {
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
/// adjustment). Returns (address, slot 0 none / 1 +0xa8 / 2 +0xc0 / 3
/// callback, op, compare value).
fn cond_info(job: u64) -> (u64, u64, u64, u64) {
    let rd32 = |a: u64| unsafe { (a as *const u32).read_unaligned() } as u64;
    let (a, b) = (rd(job + 0xa8), rd(job + 0xc0));
    if a != 0 {
        return (a, 1, rd32(job + 0xb8), rd(job + 0xb0));
    }
    if b != 0 {
        return (b, 2, rd32(job + 0xd0), rd(job + 0xc8));
    }
    let (this, mut f, adj) = (rd(job + 0xd8), rd(job + 0xe0), rd(job + 0xe8));
    if this == 0 && f == 0 {
        return (0, 0, 0, 0);
    }
    if f & 1 != 0 {
        // Virtual: follow the vtable only if the object is not near null and
        // its vtable is in the title's image (else keep the raw offset).
        let obj = this.wrapping_add(adj);
        if obj < 0x10000 {
            return (f | CODE_BIT, 3, 0, 0);
        }
        let vt = rd(obj);
        if vt.wrapping_sub(IMAGE[0].load(Ordering::Relaxed)) >= IMAGE[1].load(Ordering::Relaxed) {
            return (f | CODE_BIT, 3, 0, 0);
        }
        f = rd(vt.wrapping_add(f - 1));
    }
    (f | CODE_BIT, 3, 0, 0)
}

/// How often each stamp hook ran: put-back, all-true, test entry, scan true,
/// release true, counter released, test from the release (skipped), test from
/// other callers (the report's "hook fires").
static FIRES: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Return addresses (eboot offsets) of the second test's callers: the submit,
/// the release, the scan callback.
const RET_SUBMIT: u64 = 0x83a2e0;
const RET_RELEASE: u64 = 0x83b194;
const RET_SCAN: u64 = 0x83d6f4;
/// Call sites of the counter release (0x83ab40): job taken (+0x90 raised),
/// job end (+0x98 lowered), job end (+0xa0). A return address is within 8
/// bytes after one.
const CTR_TAKEN: u64 = 0x83b5cf;
const CTR_END: [u64; 2] = [0x83c4c7, 0x83c4e6];

/// A guest pointer worth reading (not near null, inside the user range).
fn plausible(a: u64) -> bool {
    (0x10000..0x7fff_ffff_0000).contains(&a)
}

fn now_us() -> u64 {
    crate::hle::kernel::time::process_time_us().max(1)
}

/// The return address at the entry of a hooked function, as an eboot offset
/// (`rsp` the hook's saved rsp: `patch.rs` lowers rsp by 0x80 and
/// pushes 11 registers (r15..rbp) before PUSH RSP, so [guest rsp] is at
/// saved + 0xD8). 0 if unreadable.
fn entry_ret(rsp: u64) -> u64 {
    // 0x80 red-zone lea + 11 pushes (r15..rbp) before PUSH RSP in patch.rs hook.
    let a = rsp.wrapping_add(0x80 + 0x58);
    if plausible(a) { rd(a).wrapping_sub(IMAGE[0].load(Ordering::Relaxed)) } else { 0 }
}

/// First sight of `job` (not put back): stamps it with its condition. `hook`:
/// 1 put-back, 2 test entry.
fn stamp_seen(job: u64, hook: u64) {
    let e = find(job);
    if e[0].load(Ordering::Relaxed) == job && e[2].load(Ordering::Relaxed) == 0 {
        return;
    }
    let (addr, slot, op, cmp) = cond_info(job);
    e[2].store(0, Ordering::Relaxed);
    e[1].store(now_us(), Ordering::Relaxed);
    e[3].store(addr, Ordering::Relaxed);
    e[4].store(hook | slot << 16 | (op & 0xff) << 24, Ordering::Relaxed);
    e[5].store(cmp, Ordering::Relaxed);
    e[0].store(job, Ordering::Release);
}

/// The first time `job` is seen with every condition true: stamps when.
/// `hook`: 1 take all-true, 2 scan, 3 release.
fn stamp_true(job: u64, hook: u64) {
    let now = now_us();
    let e = find(job);
    if e[0].load(Ordering::Acquire) == job {
        if e[2].compare_exchange(0, now, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
            e[4].fetch_or(hook << 8, Ordering::Relaxed);
        }
    } else {
        // Never put back: it was ready when first seen.
        e[1].store(now, Ordering::Relaxed);
        e[2].store(now, Ordering::Relaxed);
        e[3].store(0, Ordering::Relaxed);
        e[4].store(3 | hook << 8, Ordering::Relaxed);
        e[5].store(0, Ordering::Relaxed);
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
    stamp_seen(unsafe { *regs.add(13) }, 1);
}

/// A take found every condition of the job in r13 true (eboot+0x83bd40,
/// before the worker mask test): the first time stamps when.
pub extern "sysv64" fn true_hook(regs: *const u64, _: u32) {
    if !classify() {
        return;
    }
    FIRES[1].fetch_add(1, Ordering::Relaxed);
    stamp_true(unsafe { *regs.add(13) }, 1);
}

/// The entry of the second condition test (eboot+0x83a600, rsi the job):
/// a job without an entry is first seen now. The release's call (return
/// 0x83b194) tests a descriptor, not a job that runs: skipped.
pub extern "sysv64" fn test_hook(regs: *const u64, _: u32) {
    // (`tune job_wake`: the submit of a job wakes one napping worker, also without the classifier.)
    if crate::gpu::tune::job_wake() != 0 && entry_ret(unsafe { *regs.add(4) }) == RET_SUBMIT {
        post_wake();
    }
    if !classify() {
        return;
    }
    FIRES[2].fetch_add(1, Ordering::Relaxed);
    let ret = entry_ret(unsafe { *regs.add(4) });
    match ret {
        RET_RELEASE => {
            FIRES[6].fetch_add(1, Ordering::Relaxed);
            return;
        }
        RET_SUBMIT | RET_SCAN => {}
        _ => {
            FIRES[7].fetch_add(1, Ordering::Relaxed);
        }
    }
    let job = unsafe { *regs.add(6) };
    if !plausible(job) {
        return;
    }
    let e = find(job);
    if e[0].load(Ordering::Acquire) != job {
        stamp_seen(job, 2);
    }
    // (`tune gate_inst` bit 1: this job was seen at its submit; `ginst::jobwake`.)
    if ret == RET_SUBMIT && crate::ginst::on1() {
        let e = find(job);
        if e[0].load(Ordering::Acquire) == job {
            e[4].fetch_or(1 << 32, Ordering::Relaxed);
        }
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
        stamp_true(job, 2);
    }
}

/// The release path after the second test (eboot+0x83b1c0); true only if
/// r13b is not 0. The release copied its descriptor (r13) into the new job
/// in r15 (0x8398e0; callee-saved across the test), the job that runs.
pub extern "sysv64" fn release_true_hook(regs: *const u64, _: u32) {
    if !classify() {
        return;
    }
    FIRES[4].fetch_add(1, Ordering::Relaxed);
    if unsafe { *regs.add(13) } & 0xff == 0 {
        return;
    }
    let job = unsafe { *regs.add(15) };
    if plausible(job) {
        stamp_true(job, 3);
    }
}

// ---- Counter releases -----------------------------------------------------

const RT: usize = 1024;
/// The latest release of each counter (`counter_hook`): [counter, t, new
/// value, return (eboot offset), predecessor job, its run start, its truth,
/// its condition, HLE overlap us << 32 | sleep overlap us]. Racy by design.
static REL: [[AtomicU64; 9]; RT] = [const { [const { AtomicU64::new(0) }; 9] }; RT];

/// The counter change (eboot+0x83ab40: rdi the system, rsi the counter, rdx
/// the new value) that releases waiting jobs: stamps who released what. Runs
/// ~30k times a second on job workers: no lock, no allocation.
pub extern "sysv64" fn counter_hook(regs: *const u64, _: u32) {
    if !classify() {
        return;
    }
    FIRES[5].fetch_add(1, Ordering::Relaxed);
    let r = unsafe { std::slice::from_raw_parts(regs, 8) };
    let (counter, value) = (r[6], r[2]);
    if counter == 0 {
        return;
    }
    let ret = entry_ret(r[4]);
    let now = now_us();
    let run_at = RUN_AT.with(Cell::get);
    let [pjob, _, ptruth, pcond, _, _] = RUN_JOB.with(Cell::get);
    let (mut hle, mut slp) = (0u64, 0u64);
    if run_at != 0 {
        MARKS.with(|m| {
            for e in m.iter() {
                let (f, t, tag) = e.get();
                if t == 0 {
                    continue;
                }
                let ov = t.min(now).saturating_sub(f.max(run_at));
                if tag == 0 {
                    slp += ov;
                } else {
                    hle += ov;
                }
            }
        });
    }
    let h = ((counter >> 3).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as usize;
    let (mut hit, mut free, mut oldest) = (None, None, &REL[h]);
    for k in 0..8 {
        let e = &REL[(h + k) % RT];
        let key = e[0].load(Ordering::Relaxed);
        if key == counter {
            hit = Some(e);
            break;
        }
        if key == 0 {
            free.get_or_insert(e);
        } else if e[1].load(Ordering::Relaxed) < oldest[1].load(Ordering::Relaxed) || oldest[0].load(Ordering::Relaxed) == 0 {
            oldest = e;
        }
    }
    let e = hit.or(free).unwrap_or(oldest);
    if e[0].load(Ordering::Relaxed) != counter {
        e[0].store(0, Ordering::Relaxed);
    }
    e[1].store(now, Ordering::Relaxed);
    e[2].store(value, Ordering::Relaxed);
    e[3].store(ret, Ordering::Relaxed);
    e[4].store(pjob, Ordering::Relaxed);
    e[5].store(run_at, Ordering::Relaxed);
    e[6].store(ptruth, Ordering::Relaxed);
    e[7].store(pcond, Ordering::Relaxed);
    e[8].store(hle.min(0xffff_ffff) << 32 | slp.min(0xffff_ffff), Ordering::Relaxed);
    e[0].store(counter, Ordering::Release);
}

/// The latest release of `counter` stamped no later than `max_t`.
fn rel_find(counter: u64, max_t: u64) -> [u64; 9] {
    let h = ((counter >> 3).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as usize;
    for k in 0..8 {
        let e = &REL[(h + k) % RT];
        if e[0].load(Ordering::Acquire) == counter {
            let mut v = [0u64; 9];
            for (i, x) in v.iter_mut().enumerate() {
                *x = e[i].load(Ordering::Relaxed);
            }
            return if v[0] == counter && v[1] <= max_t { v } else { [0; 9] };
        }
    }
    [0; 9]
}

// ---- Labels and batches (port side) ----------------------------------------

const LT: usize = 4096;
/// Labels by address (`& !7`): [address, value, batch seq, kind (1 the GPU
/// writes it in the batch, 2 a CP write the CPU performed) | t << 8]. The
/// latest write of each address (4 probes, the oldest replaced). Racy.
static LBL: [[AtomicU64; 4]; LT] = [const { [const { AtomicU64::new(0) }; 4] }; LT];

fn lbl_hash(a: u64) -> usize {
    ((a >> 3).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 52) as usize
}

fn lbl_put(addr: u64, value: u64, seq: u64, kind: u64, t: u64) {
    let a = addr & !7;
    if a == 0 {
        return;
    }
    let h = lbl_hash(a);
    let mut pick = &LBL[h];
    let mut oldest = u64::MAX;
    for k in 0..4 {
        let e = &LBL[(h + k) % LT];
        let key = e[0].load(Ordering::Relaxed);
        if key == a || key == 0 {
            pick = e;
            break;
        }
        let at = e[3].load(Ordering::Relaxed) >> 8;
        if at < oldest {
            oldest = at;
            pick = e;
        }
    }
    if pick[0].load(Ordering::Relaxed) != a {
        pick[0].store(0, Ordering::Relaxed);
    }
    pick[1].store(value, Ordering::Relaxed);
    pick[2].store(seq, Ordering::Relaxed);
    pick[3].store(kind | t << 8, Ordering::Relaxed);
    pick[0].store(a, Ordering::Release);
}

/// The labels batch `seq` promises the GPU writes (`push_batch`).
pub fn lbl_gpu(seq: u64, labels: &[(u64, u64, u8)]) {
    if labels.is_empty() {
        return;
    }
    let t = now_us();
    for &(a, v, _) in labels {
        lbl_put(a, v, seq, 1, t);
    }
}

/// A CP write the CPU performed (`cp::note_write`).
pub fn lbl_cpu(addr: u64, value: u64) {
    lbl_put(addr, value, 0, 2, now_us());
}

fn lbl_find(addr: u64) -> [u64; 4] {
    let a = addr & !7;
    if a == 0 {
        return [0; 4];
    }
    let h = lbl_hash(a);
    for k in 0..4 {
        let e = &LBL[(h + k) % LT];
        if e[0].load(Ordering::Acquire) == a {
            return [a, e[1].load(Ordering::Relaxed), e[2].load(Ordering::Relaxed), e[3].load(Ordering::Relaxed)];
        }
    }
    [0; 4]
}

/// Per batch: [seq tag, closed, Vulkan submit, GPU end, fence seen, in-order
/// DONE, GPU start], all `process_time_us`; seq & 4095. Racy by design.
static SEQ: [[AtomicU64; 7]; 4096] = [const { [const { AtomicU64::new(0) }; 7] }; 4096];
pub const SQ_CLOSE: usize = 1;
pub const SQ_SUBMIT: usize = 2;
pub const SQ_GPU_END: usize = 3;
pub const SQ_FENCE: usize = 4;
pub const SQ_DONE: usize = 5;
pub const SQ_GPU_BEG: usize = 6;

/// Stamps `field` of batch `seq` now.
pub fn seq_stamp(seq: u64, field: usize) {
    seq_stamp_at(seq, field, now_us());
}

/// Stamps `field` of batch `seq` at `t` (0: unknown). Close starts the entry
/// (the tag last); the others write only to a matching tag.
pub fn seq_stamp_at(seq: u64, field: usize, t: u64) {
    let e = &SEQ[(seq & 4095) as usize];
    if field == SQ_CLOSE {
        for x in &e[2..] {
            x.store(0, Ordering::Relaxed);
        }
        e[1].store(t, Ordering::Relaxed);
        e[0].store(seq, Ordering::Release);
    } else if e[0].load(Ordering::Acquire) == seq {
        e[field].store(t, Ordering::Relaxed);
    }
}

fn seq_row(seq: u64) -> Option<[u64; 7]> {
    if seq == 0 {
        return None;
    }
    let e = &SEQ[(seq & 4095) as usize];
    if e[0].load(Ordering::Acquire) != seq {
        return None;
    }
    let mut v = [0u64; 7];
    for (i, x) in v.iter_mut().enumerate() {
        *x = e[i].load(Ordering::Relaxed);
    }
    // (A tag changed under the read: the row is another batch's.)
    (e[0].load(Ordering::Acquire) == seq).then_some(v)
}

/// The sub index and the last batch seq of the CP's recorded submission at
/// the start of the starve (`gpu::mod`, with `STARVED_AT`).
static STARVE_SUB: AtomicU64 = AtomicU64::new(0);
static STARVE_SEQ: AtomicU64 = AtomicU64::new(0);

pub fn note_starve_start(sub: u64, seq: u64) {
    STARVE_SUB.store(sub, Ordering::Relaxed);
    STARVE_SEQ.store(seq, Ordering::Relaxed);
}

// ---- Per-starve records ------------------------------------------------------

/// (`sub` and `e5` are kept for a debugger, not reported.)
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct Rec {
    at: u64,
    truth: u64,
    submit: u64,
    sub: u64,
    seq: u64,
    cond: u64,
    e4: u64,
    e5: u64,
    lbl: [u64; 4],
    rel: [u64; 9],
    /// The releasing job's own condition: 0 none, 1 GPU label, 2 CPU write.
    plbl: u64,
}

const NO_REC: Rec = Rec { at: 0, truth: 0, submit: 0, sub: 0, seq: 0, cond: 0, e4: 0, e5: 0, lbl: [0; 4], rel: [0; 9], plbl: 0 };
const PEND: usize = 64;

struct Pending {
    recs: [Rec; PEND],
    head: usize,
    len: usize,
}

/// Starves waiting to be joined with their batches (after `JOIN_AGE` us).
static PENDING: Mutex<Pending> = Mutex::new(Pending { recs: [NO_REC; PEND], head: 0, len: 0 });
const JOIN_AGE: u64 = 30_000;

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
    // Joined records.
    recs: u64,
    seq_joined: u64,
    seq_missing: u64,
    seg: [Vec<i64>; 8],
    unjoined: [u64; 8],
    slots: [u64; 4],
    ops: [u64; 6],
    seen_by: [u64; 4],
    true_by: [u64; 4],
    lbl_none: u64,
    lbl_gpu: u64,
    lbl_cpu: u64,
    /// The label's batch is the starve's last batch, earlier, later.
    lbl_batch: [u64; 3],
    lbl_gpu_to_true: Vec<i64>,
    lbl_gpu_unjoined: u64,
    cpu_to_true: Vec<i64>,
    rel_n: u64,
    /// Job taken, job end, other.
    rel_kind: [u64; 3],
    rel_to_true: Vec<i64>,
    pred_run_vs_wait: Vec<i64>,
    pred_run_to_rel: Vec<i64>,
    pred_hle: Vec<i64>,
    pred_sleep: Vec<i64>,
    pred_lbl: u64,
    pred_truth_to_wait: Vec<i64>,
}

static WINDOW: Mutex<Option<Window>> = Mutex::new(None);

/// The title's image, for the report.
pub fn set_image(base: u64, len: usize) {
    IMAGE[0].store(base, Ordering::Relaxed);
    IMAGE[1].store(len as u64, Ordering::Relaxed);
    // The job-submit hook (`test_hook`) is installed with the classifier or with `DS_JOB_WAKE=1`.
    let on = |k: &str, v: &str| std::env::var(k).ok().as_deref() == Some(v);
    POST_HOOK.store(on("DS_PROFILE_GUEST", "3") || on("DS_JOB_WAKE", "1"), Ordering::Relaxed);
}

fn push_seg(w: &mut Window, i: usize, a: u64, b: u64) {
    if a != 0 && b != 0 {
        w.seg[i].push(b as i64 - a as i64);
    } else {
        w.unjoined[i] += 1;
    }
}

/// Joins one starve with the per-batch ring: only static rings are read.
fn join_one(w: &mut Window, r: &Rec) {
    w.recs += 1;
    crate::ginst::gate_join(r.at, r.truth, r.cond);
    let slot = ((r.e4 >> 16) & 0xff).min(3) as usize;
    w.slots[slot] += 1;
    if slot == 1 || slot == 2 {
        w.ops[((r.e4 >> 24) & 0xff).min(5) as usize] += 1;
    }
    w.seen_by[(r.e4 & 0xff).min(3) as usize] += 1;
    w.true_by[((r.e4 >> 8) & 0xff).min(3) as usize] += 1;
    match seq_row(r.seq) {
        None => {
            w.seq_missing += 1;
            for u in w.unjoined.iter_mut() {
                *u += 1;
            }
        }
        Some(q) => {
            w.seq_joined += 1;
            push_seg(w, 0, r.at, q[1]);
            push_seg(w, 1, q[1], q[2]);
            push_seg(w, 2, q[2], q[6]);
            push_seg(w, 3, q[6], q[3]);
            push_seg(w, 4, q[3], q[4]);
            push_seg(w, 5, q[4], q[5]);
            push_seg(w, 6, q[3], r.truth);
            push_seg(w, 7, q[5], r.truth);
        }
    }
    if r.lbl[0] == 0 {
        w.lbl_none += 1;
    } else if r.lbl[3] & 0xff == 1 {
        w.lbl_gpu += 1;
        let ls = r.lbl[2];
        w.lbl_batch[if ls == r.seq { 0 } else if ls < r.seq { 1 } else { 2 }] += 1;
        match seq_row(ls) {
            Some(q) if q[3] != 0 => w.lbl_gpu_to_true.push(r.truth as i64 - q[3] as i64),
            _ => w.lbl_gpu_unjoined += 1,
        }
    } else {
        w.lbl_cpu += 1;
        w.cpu_to_true.push(r.truth as i64 - (r.lbl[3] >> 8) as i64);
    }
    if r.rel[0] != 0 {
        let rel = &r.rel;
        w.rel_n += 1;
        let site = |s: u64| rel[3] >= s && rel[3] <= s + 8;
        w.rel_kind[if site(CTR_TAKEN) { 0 } else if CTR_END.iter().any(|&s| site(s)) { 1 } else { 2 }] += 1;
        w.rel_to_true.push(r.truth as i64 - rel[1] as i64);
        if rel[5] != 0 {
            w.pred_run_vs_wait.push(rel[5] as i64 - r.at as i64);
            w.pred_run_to_rel.push(rel[1] as i64 - rel[5] as i64);
            w.pred_hle.push((rel[8] >> 32) as i64);
            w.pred_sleep.push((rel[8] & 0xffff_ffff) as i64);
        }
        if r.plbl != 0 {
            w.pred_lbl += 1;
        }
        if rel[6] != 0 {
            w.pred_truth_to_wait.push(r.at as i64 - rel[6] as i64);
        }
    }
}

/// Joins the pending starves submitted over `JOIN_AGE` ago (all of them when
/// `all`) into the window.
fn join_pending(w: &mut Window, now: u64, all: bool) {
    let mut p = PENDING.lock();
    while p.len > 0 {
        let r = p.recs[p.head];
        if !all && now.saturating_sub(r.submit) <= JOIN_AGE {
            break;
        }
        p.head = (p.head + 1) % PEND;
        p.len -= 1;
        join_one(w, &r);
    }
}

/// Keeps a starve for the join (the oldest is joined first when the ring is
/// full).
fn push_pending(w: &mut Window, r: Rec) {
    let mut p = PENDING.lock();
    if p.len == PEND {
        let old = p.recs[p.head];
        p.head = (p.head + 1) % PEND;
        p.len -= 1;
        join_one(w, &old);
    }
    let i = (p.head + p.len) % PEND;
    p.recs[i] = r;
    p.len += 1;
}

/// The submit (now) that ends a starved wait that began at `at_us`: what the
/// stamps of the job this thread runs say. Under the queue's pending lock.
fn note_job(at_us: u64, now: u64, in_job: bool) {
    let mut g = WINDOW.lock();
    let w = g.get_or_insert_with(Window::default);
    join_pending(w, now, false);
    w.starves += 1;
    let [job, seen, truth, cond, e4, e5] = RUN_JOB.with(Cell::get);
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
    // (Data conditions only: a callback's code is no label or counter.)
    let data = plausible(cond);
    let rel = if data { rel_find(cond, truth + 50) } else { [0; 9] };
    let plbl = if rel[7] != 0 && plausible(rel[7]) {
        match lbl_find(rel[7]) {
            [0, ..] => 0,
            l => l[3] & 0xff,
        }
    } else {
        0
    };
    let rec = Rec {
        at: at_us,
        truth,
        submit: now,
        sub: STARVE_SUB.load(Ordering::Relaxed),
        seq: STARVE_SEQ.load(Ordering::Relaxed),
        cond,
        e4,
        e5,
        lbl: if data { lbl_find(cond) } else { [0; 4] },
        rel,
        plbl,
    };
    push_pending(w, rec);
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
        return "    starve job stamps: no starves in this window
".to_string();
    };
    join_pending(&mut w, 0, true);
    for v in [
        &mut w.seen_to_submit,
        &mut w.true_to_submit,
        &mut w.start_to_true,
        &mut w.lbl_gpu_to_true,
        &mut w.cpu_to_true,
        &mut w.rel_to_true,
        &mut w.pred_run_vs_wait,
        &mut w.pred_run_to_rel,
        &mut w.pred_hle,
        &mut w.pred_sleep,
        &mut w.pred_truth_to_wait,
    ] {
        v.sort_unstable();
    }
    for v in w.seg.iter_mut() {
        v.sort_unstable();
    }
    let ms = |v: &[i64]| format!("p50 {} p90 {} us (n {})", pct(v, 50), pct(v, 90), v.len());
    let mut top: Vec<(u64, u64)> = w.addrs.iter().map(|(a, n)| (*a, *n)).collect();
    top.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let tops: Vec<String> = top.iter().take(5).map(|(a, n)| format!("{} x{n}", addr_name(*a))).collect();
    let share = |n: u64| format!("{n} ({:.1}%)", 100.0 * n as f64 / w.recs.max(1) as f64);
    let segs = ["CP end -> batch closed", "closed -> Vulkan submit", "submit -> GPU start", "GPU start -> GPU end", "GPU end -> fence seen", "fence seen -> in-order DONE", "GPU end -> condition true", "DONE -> condition true"];
    let seg_txt: Vec<String> = segs.iter().enumerate().map(|(i, n)| format!("{n} {} unjoined {}", ms(&w.seg[i]), w.unjoined[i])).collect();
    let mut s = format!(
        "    starve job stamps (window since the last status): {} starves, {} without a stamp, {} never seen true
      first seen to submit {}
      condition true to submit {}
      wait start to condition true {} (negative: true before the wait began)
      condition true after the GPU end of submission 5 (the wait start): {:.1}% ({} of {})
      top condition addresses: {}
",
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
    );
    s += &format!("      gate split, sub 5's last batch (joined {}, not {}): {}
", w.seq_joined, w.seq_missing, seg_txt.join("; "));
    s += &format!(
        "      condition at first sight: none {}, +0xa8 {}, +0xc0 {}, callback {}; ops == {}, <= {}, < {}, >= {}, > {} (other {}); first seen by put-back {}, test {}, true {}; true by take {}, scan {}, release {}
",
        w.slots[0], w.slots[1], w.slots[2], w.slots[3], w.ops[0], w.ops[1], w.ops[2], w.ops[3], w.ops[4], w.ops[5], w.seen_by[1], w.seen_by[2], w.seen_by[3], w.true_by[1], w.true_by[2], w.true_by[3]
    );
    s += &format!(
        "      port-written conditions: GPU label {} (its batch is sub 5's last {}, earlier {}, later {}; its GPU end -> true {} unjoined {}), CPU CP write {} (write -> true {}), not port-written {}
",
        share(w.lbl_gpu),
        w.lbl_batch[0],
        w.lbl_batch[1],
        w.lbl_batch[2],
        ms(&w.lbl_gpu_to_true),
        w.lbl_gpu_unjoined,
        share(w.lbl_cpu),
        ms(&w.cpu_to_true),
        share(w.lbl_none)
    );
    s += &format!(
        "      released by a counter change: {} (job taken {}, job end {}, other {}); release -> true {}; pred run start minus wait start (negative: before) {}; pred run start -> release {}; pred HLE wait {}; pred sleep {}; pred's own condition port-written {}; pred's own truth -> wait start {}
",
        share(w.rel_n),
        w.rel_kind[0],
        w.rel_kind[1],
        w.rel_kind[2],
        ms(&w.rel_to_true),
        ms(&w.pred_run_vs_wait),
        ms(&w.pred_run_to_rel),
        ms(&w.pred_hle),
        ms(&w.pred_sleep),
        w.pred_lbl,
        ms(&w.pred_truth_to_wait)
    );
    s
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

// ---- Job wake (`tune job_wake`, test switch) ----------------------------------------------

/// The job-submit hook (`test_hook`) is in place (set at boot by `set_image`).
static POST_HOOK: AtomicBool = AtomicBool::new(false);
/// Sleeper slots: the address of the sleeping worker's leaked `Waker`, 0 when the slot is free.
/// A sleeper takes a free slot before its nap and frees it after. A post empties one slot (CAS to
/// 0) and wakes that worker. Fixed array, atomics only: no lock, no allocation on the post path.
const SLOTS: usize = 32;
static SLEEPERS: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];
/// Where the next post starts looking (spreads the wakes over the workers).
static POST_AT: AtomicUsize = AtomicUsize::new(0);
/// [naps, woken by a post, ended by their timeout, posts that found no sleeper, ns asleep].
static JW: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// The cumulative counts and the flip count at the last status line.
static JW_LAST: Mutex<[u64; 6]> = Mutex::new([0; 6]);

thread_local! {
    /// This worker's waker (made on its first nap and kept for the process's life: a slot may
    /// still point at it while a post is waking it).
    static WAKER: Cell<Option<&'static crate::thread::Waker>> = const { Cell::new(None) };
}

/// A job was submitted (the submit's call of the second condition test): wakes one sleeping
/// worker, if any. Runs on the title's threads: atomics and one SetEvent, nothing else.
fn post_wake() {
    let start = POST_AT.fetch_add(1, Ordering::Relaxed);
    for k in 0..SLOTS {
        let slot = &SLEEPERS[(start + k) % SLOTS];
        let w = slot.load(Ordering::Relaxed);
        if w != 0 && slot.compare_exchange(w, 0, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
            // (Leaked, never freed: the address stays valid.)
            unsafe { (*(w as *const crate::thread::Waker)).wake() };
            return;
        }
    }
    JW[3].fetch_add(1, Ordering::Relaxed);
}

/// The nap of an idle worker with `job_wake` on: ends at a job post or after `d`.
fn nap_wake(d: std::time::Duration) {
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        if POST_HOOK.load(Ordering::Relaxed) {
            crate::info!("job_wake 1: idle job workers sleep until a job post or their nap ends");
        } else {
            crate::info!("job_wake needs DS_JOB_WAKE=1 at boot or DS_PROFILE_GUEST=3 (the job-submit hook); naps are not woken");
        }
    }
    if !POST_HOOK.load(Ordering::Relaxed) {
        crate::thread::short_sleep(d);
        return;
    }
    let waker = match WAKER.with(Cell::get) {
        Some(w) => w,
        None => {
            let w: &'static crate::thread::Waker = Box::leak(Box::new(crate::thread::Waker::new()));
            WAKER.with(|c| c.set(Some(w)));
            w
        }
    };
    let me = waker as *const crate::thread::Waker as usize;
    let Some(slot) = SLEEPERS.iter().find(|s| s.compare_exchange(0, me, Ordering::AcqRel, Ordering::Relaxed).is_ok()) else {
        // No free slot (more sleepers than slots): an ordinary nap.
        let t = std::time::Instant::now();
        crate::thread::short_sleep(d);
        JW[0].fetch_add(1, Ordering::Relaxed);
        JW[2].fetch_add(1, Ordering::Relaxed);
        JW[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        return;
    };
    let t = std::time::Instant::now();
    crate::thread::sleep_or_wake(d, waker);
    // Still ours: nobody took it, the nap ran out. Gone: a post took it (and wakes, or woke, us).
    let by_timeout = slot.compare_exchange(me, 0, Ordering::AcqRel, Ordering::Relaxed).is_ok();
    JW[0].fetch_add(1, Ordering::Relaxed);
    JW[if by_timeout { 2 } else { 1 }].fetch_add(1, Ordering::Relaxed);
    JW[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// The window line of the job wake counts (`job_wake` not 0 only), per flip since the last status.
fn jobwake_status() -> String {
    if crate::gpu::tune::job_wake() == 0 {
        return String::new();
    }
    let now: Vec<u64> = JW.iter().map(|c| c.load(Ordering::Relaxed)).chain([crate::gpu::FRAMES.load(Ordering::Relaxed)]).collect();
    let mut last = JW_LAST.lock();
    let d: Vec<u64> = (0..6).map(|i| now[i].saturating_sub(last[i])).collect();
    last.copy_from_slice(&now);
    let (flips, naps) = (d[5], d[0]);
    let f = flips.max(1) as f64;
    format!(
        "    jobwakeup flips {flips} | naps {:.2} by_post {:.2} by_timeout {:.2} no_sleeper {:.2} mean_nap_us {:.0}\n",
        naps as f64 / f,
        d[1] as f64 / f,
        d[2] as f64 / f,
        d[3] as f64 / f,
        d[4] as f64 / 1000.0 / naps.max(1) as f64
    )
}

/// This worker found nothing to run: starts its streak, or once the streak
/// is `job_idle` us old sleeps (or watches).
fn nothing_found() {
    crate::ginst::mark_job_worker();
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
    let nap = std::time::Duration::from_micros(crate::gpu::tune::job_sleep().max(1));
    if crate::gpu::tune::job_wake() != 0 {
        nap_wake(nap);
    } else {
        crate::thread::short_sleep(nap);
    }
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
    crate::ginst::mark_job_worker();
    if mode() {
        let run_us = crate::hle::kernel::time::process_time_us().max(1);
        RUN_AT.with(|c| c.set(run_us));
        // (r15: the job. Its table entry ends here; the thread keeps the stamps.)
        let job = unsafe { *regs.add(15) };
        let e = find(job);
        // (Only a matching entry is freed: a miss can return another job's.)
        let stamps = if e[0].load(Ordering::Acquire) == job {
            let s = [job, e[1].load(Ordering::Relaxed), e[2].load(Ordering::Relaxed), e[3].load(Ordering::Relaxed), e[4].load(Ordering::Relaxed), e[5].load(Ordering::Relaxed)];
            e[0].store(0, Ordering::Release);
            s
        } else {
            [job, 0, 0, 0, 0, 0]
        };
        if crate::ginst::on1() {
            crate::ginst::jobwake(run_us, stamps);
        }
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
    // (`tune gate_inst`: the instrument's lines, empty when off.)
    let inst = crate::ginst::status_lines();
    if !READY.load(Ordering::Relaxed) {
        return inst;
    }
    let v: Vec<u64> = STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let census = if crate::gpu::threadcpu::idle_census() { format!(", {:.1} s of their CPU in streaks without work", crate::gpu::threadcpu::ms(v[6]) / 1000.0) } else { String::new() };
    let c: Vec<u64> = CLASS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let classes = if mode() { class_line(&c) + &window_line() + &fires_line() } else { String::new() };
    let jw = jobwake_status();
    format!(
        "    idle job workers (`tune job_idle` {} us, `job_sleep` {} us, `job_watch` {} us): {} failed takes, {} sleeps ({:.1} s asleep), {} jobs run ({} after a sleep), {} watches{census}\n{classes}{jw}{inst}",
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

/// How often each stamp hook fired (cumulative).
fn fires_line() -> String {
    let f: Vec<u64> = FIRES.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    format!(
        "    stamp hook fires: put-back {}, all-true {}, test entry {}, scan true {}, release true {}, counter released {}, test from the release (skipped) {}, test from other callers {}
",
        f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]
    )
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
