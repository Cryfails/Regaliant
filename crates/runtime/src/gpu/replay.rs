//! Frame replay (`replay <iterations> [<switch> <a> <b>]` in the control
//! file): a repeatable benchmark of the GPU front end on one frame of the
//! running title, without the title's CPU work and with the same commands in
//! every measurement.
//!
//! 1. After a submission with a flip (a frame's end), the title's next
//!    submission is held (its submit call waits) until every queue has
//!    completed its work, GPU work and deferred effects included
//!    (`Ctl::Finish`).
//! 2. The title then runs one frame as usual: its submissions are recorded
//!    in each queue's order up to the next one with a flip, and the
//!    submission after that is held until the queues are idle again. For
//!    every location a CP write of the frame targets (labels, CP data writes
//!    up to `MAX_WRITE` bytes) its contents before the frame's first write
//!    to it are kept. If the queues do not go idle within `QUIET` (a wait
//!    the title releases only after the held submission), the hold is
//!    lifted and the next frame is tried.
//! 3. Each iteration restores those locations and each queue's register
//!    state of the frame's start, queues the frame's submissions again and
//!    waits until all queues have completed them. Flips, display-buffer
//!    waits and EOP interrupts are skipped. Waits the title's CPU released
//!    while the frame ran are not released now: a wait on a label no CP
//!    write of the frame targets passes at once (only the CPU writes it: as
//!    if the CPU were done), and one on a label the frame writes that still
//!    blocks after `WAIT_LIMIT` passes ("forced", listed) and passes at once
//!    in later iterations.
//! 4. The locations get their contents of step 2's end back, the queues
//!    their register states, and the held submission proceeds.
//!
//! Each iteration reports its wall time from queueing to completion, the
//! CPU time of the front end's threads by kind (`threadcpu`), its commands,
//! and the GPU time inside batches when batch stamps are on
//! (`DS_PROFILE_GPU=1`). `timeline=<k>` records the `timeline` of the last k
//! iterations, each iteration's end standing in for a flip (GPU spans with
//! `DS_PROFILE_GPU=1`, best `DS_PROFILE_GPU_STAMPS=0`; `tools/timeline.py`).
//! With `<switch> <a> <b>` the switch alternates per
//! iteration (a first); the summary compares medians without each value's
//! first iteration (pipelines of a new setting compile there). The frame's
//! command buffers (top levels) get their contents at submission back
//! before each iteration (some change after it: the differences are listed
//! once) and their contents at the hold afterwards; other memory the frame
//! reads is replayed as it is then (the title does not run while it is
//! held).

use parking_lot::{Condvar, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::{threadcpu, Ctl};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Off,
    /// Waiting for a submission with a flip.
    Armed,
    /// The title's next submission waits: the frame to record starts there.
    Start,
    /// The title's submissions are recorded up to one with a flip.
    Recording,
    /// The title's next submission waits until the replay ends.
    End,
}

struct State {
    phase: Phase,
    /// Title submissions waiting in `hold`.
    held: u32,
    /// The recorded frame: (queue, command buffers, their contents at
    /// submission).
    frame: Vec<(u32, Vec<(u64, u32)>, Vec<Vec<u8>>)>,
    /// (Saved-frame tool.) A title submission was noted at a hold when none could be: in `Start`, or in `End` after
    /// the frame list was taken. Its effects may be inside the register and memory copies of the next frame's start.
    late: bool,
    /// (Saved-frame tool.) The frame list of the frame that ended was taken (`drive_save`).
    taken: bool,
    /// (Saved-frame tool.) Each submission noted makes a take of the CPU's writes (`cpu_take`): from the hold's release to the end.
    taking: bool,
}

static ST: Mutex<State> = Mutex::new(State { phase: Phase::Off, held: 0, frame: Vec::new(), late: false, taken: false, taking: false });
static CV: Condvar = Condvar::new();
/// A replay is armed or running (checked without the lock per submission).
static ACTIVE: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
pub(super) fn set_active_for_test(active: bool) {
    ACTIVE.store(active, Ordering::SeqCst);
}
/// CP writes are noted (step 2).
static RECORDING: AtomicBool = AtomicBool::new(false);
/// Iterations are running (step 3).
static REPLAYING: AtomicBool = AtomicBool::new(false);
/// Locations CP writes of the recorded frame target and their contents
/// before its first write to each, in the order first written.
static BEFORE: Mutex<(Vec<(u64, Vec<u8>)>, Option<std::collections::HashSet<(u64, u64)>>)> = Mutex::new((Vec::new(), None));
/// CP writes of the recorded frame too large to restore (DMA copies).
static UNRESTORED: AtomicU64 = AtomicU64::new(0);
/// The 8-byte words the restored locations cover (iterations).
static RESTORED: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
/// Waits forced in an iteration: (packet address, what it waited for).
static FORCED: Mutex<Vec<(u64, String)>> = Mutex::new(Vec::new());
/// Labels only the CPU writes that waits passed on: (packet, label).
static CPU_PASSED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// Waits forced, waits passed as forced before, and waits passed on labels
/// only the CPU writes, so far.
static FORCED_N: AtomicU64 = AtomicU64::new(0);
static PASSED_N: AtomicU64 = AtomicU64::new(0);
static CPU_N: AtomicU64 = AtomicU64::new(0);

/// Largest CP write restored per iteration.
const MAX_WRITE: u64 = 256;
/// Largest CP write whose contents before the frame the saved-frame tool keeps (larger ones are named holes).
const SAVE_MAX_WRITE: u64 = 64 << 20;
/// A frame whose touched blocks add up to more raw bytes than this is not written (`save-count` shows the size first).
const SAVE_MAX_FRAME_BYTES: u64 = 12 << 30;
/// How long the queues may take to go idle while the title is held.
const QUIET: Duration = Duration::from_secs(5);
/// How long a wait on a label the frame writes may block in an iteration
/// before it passes.
const WAIT_LIMIT: Duration = Duration::from_secs(2);

/// A saved-frame run records the frame (CP writes with the larger cap, the command words the CP fetched).
static SAVING: AtomicBool = AtomicBool::new(false);
/// The CP fetches of the frame are noted (`note_fetch`).
static FETCHING: AtomicBool = AtomicBool::new(false);
/// Command buffers the CP copied when it began them, as copied: the first copy of each (address, dwords).
static FETCHED: Mutex<Vec<(u64, Vec<u32>)>> = Mutex::new(Vec::new());
/// CP writes of the saved frame too large to keep the contents before: (address, bytes).
static BIG_WRITES: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// Command buffers the CP fetched again in the frame with other words than the kept copy (their bases).
static REFETCHED_CHANGED: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// Earlier flips were still queued when the frame's picture was requested: the picture may be an earlier frame's.
static PICTURE_UNCERTAIN: AtomicBool = AtomicBool::new(false);
/// The saved-frame tool asked the queues for their register state (`Ctl::Seed`): `note_seed` keeps what they report.
static SEEDING: AtomicBool = AtomicBool::new(false);
static SEEDS: Mutex<Vec<(u32, super::native_frame::savefmt::RegSeed)>> = Mutex::new(Vec::new());
/// The GPU's declared writes into guest memory are noted (`note_gpu_write`): while a saved frame is recorded.
static GPU_NOTING: AtomicBool = AtomicBool::new(false);
/// The CP writes `note_cp_write` kept the contents before of in this frame: (address, length).
static KEPT: Mutex<Option<std::collections::HashSet<(u64, u64)>>> = Mutex::new(None);
/// What GPU work declared it wrote into guest memory during the saved frame (the old core's batches, home
/// write-backs and fe2's stores).
static GPU_W: Mutex<super::ranges::Ranges> = Mutex::new(super::ranges::Ranges::new());
/// What a saved frame keeps of the guest memory GPU work is about to write (`note_gpu_before`).
static GPU_BEFORE: Mutex<GpuBefore> = Mutex::new(GpuBefore { copy: None, seen: super::ranges::Ranges::new(), cp: super::ranges::Ranges::new(), kept: Vec::new(), bytes: 0 });
/// The most bytes a saved frame keeps this way (a range past it is not kept, and its block stays named).
const GPU_BEFORE_MAX_BYTES: u64 = 1 << 30;
/// What the CPU wrote while the saved frame was recorded (`cpu_take`), and the bytes and ns of the takes (the save's log line).
struct CpuAcc {
    takes: super::native_frame::save::CpuTakes,
    bytes: u64,
    ns: u64,
}

impl CpuAcc {
    const fn new() -> CpuAcc {
        CpuAcc { takes: super::native_frame::save::CpuTakes { dirty: Vec::new(), lost: Vec::new(), tail: Vec::new(), failed: Vec::new() }, bytes: 0, ns: 0 }
    }
}

static CPU_V: Mutex<CpuAcc> = Mutex::new(CpuAcc::new());
/// The most raw bytes of page versions kept per frame (pages past it are named `cpu_version_not_kept`).
const CPU_VERSION_MAX_BYTES: u64 = 6 << 30;
/// The most pages one kept run holds.
const CPU_RUN_PAGES: usize = 1024;

/// The most raw bytes of candidate blocks copied at a hold (blocks past it are named `block_not_snapshotted`).
const SNAPSHOT_MAX_BYTES: u64 = 4 << 30;

/// The most raw bytes of the hold's copy in all, the earlier frames' blocks and the rest of the watched memory
/// (`save::fill_blocks`): the guest has 12.8 GiB of direct memory, so the whole of it fits.
const SNAPSHOT_FILL_MAX_BYTES: u64 = 20 << 30;

/// A queue's register state, reported when it reaches a `Ctl::Seed` entry (one flag test when no save asks).
pub fn note_seed(queue: u32, state: super::native_frame::savefmt::RegSeed) {
    if !SEEDING.load(Ordering::Relaxed) {
        return;
    }
    SEEDS.lock().push((queue, state));
}

/// GPU work wrote `writes` of guest memory (a batch's declared writes): kept while a saved frame is recorded.
#[inline]
pub fn note_gpu_write(writes: &super::ranges::Ranges) {
    if !GPU_NOTING.load(Ordering::Relaxed) {
        return;
    }
    GPU_W.lock().extend(writes);
}

/// Whether a saved frame is recorded (the batches' writes are noted).
#[inline]
pub fn gpu_noting() -> bool {
    GPU_NOTING.load(Ordering::Relaxed)
}

/// Whether the CP write of `len` bytes at `a` has its contents before kept for this frame (`note_cp_write`): the save
/// undoes it, so it is not a GPU write for the save. Only while a frame is saved.
pub fn cp_kept(a: u64, len: u64) -> bool {
    GPU_NOTING.load(Ordering::Relaxed) && KEPT.lock().as_ref().is_some_and(|k| k.contains(&(a, len)))
}

/// The same for one range (home write-backs, fe2's stores): results of GPU work reach guest memory there, so guest memory is
/// not the frame's start over it from here on (the range is marked: a later write over it keeps nothing).
#[inline]
pub fn note_gpu_write_range(a: u64, n: u64) {
    if !GPU_NOTING.load(Ordering::Relaxed) {
        return;
    }
    GPU_W.lock().insert(a, n);
    note_gpu_before(a, n, Before::Mark);
}

/// The memory GPU work wrote in a saved frame and what the tool keeps of it.
struct GpuBefore {
    /// The hold's copy of the frame's start: its blocks need nothing kept.
    copy: Option<Arc<super::native_frame::save::StartCopy>>,
    /// Every range a write was noted over, kept or not: a byte is looked at once, at the first note.
    seen: super::ranges::Ranges,
    /// The parts of those ranges whose first note was a CP write the save keeps the contents before of (`Before::Cp`): the
    /// frame's start is known there from the CP's own list, whatever GPU work wrote over them later.
    cp: super::ranges::Ranges,
    /// The guest bytes at that first note, for the parts of those ranges outside the copy.
    kept: Vec<(u64, Vec<u8>)>,
    bytes: u64,
}

/// What a write noted over guest memory is, for `note_gpu_before`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Before {
    /// GPU work will write the range through a binding: guest memory is the frame's start there until a write-back, so its
    /// bytes are kept (outside the copy).
    Capture,
    /// A write after which guest memory is not the frame's start (a write-back of results into guest memory, a CP write the
    /// save cannot undo): the range is only marked, nothing is kept.
    Mark,
    /// A CP write whose contents before the save keeps (`note_cp_write`): the save undoes it with that list.
    Cp,
}

/// A saved frame begins: nothing kept yet, `copy` is the hold's copy.
pub(super) fn gpu_before_begin(copy: Option<Arc<super::native_frame::save::StartCopy>>) {
    *GPU_BEFORE.lock() = GpuBefore { copy, seen: super::ranges::Ranges::new(), cp: super::ranges::Ranges::new(), kept: Vec::new(), bytes: 0 };
}

/// What was kept for the frame that ended (the next frame starts empty): the guest bytes at the first GPU write over them,
/// and the merged ranges the CP's own list gives the start of.
pub(super) fn gpu_before_take() -> (Vec<(u64, Vec<u8>)>, Vec<(u64, u64)>) {
    let mut g = GPU_BEFORE.lock();
    g.seen.clear();
    g.copy = None;
    g.bytes = 0;
    let cp = std::mem::replace(&mut g.cp, super::ranges::Ranges::new());
    (std::mem::take(&mut g.kept), cp.iter().map(|(a, n)| (a, a + n)).collect())
}

/// A write is about to be noted over `n` bytes at `a` (declared by the batch that records it: the guest bytes are still the
/// frame's start there, since the GPU's results reach guest memory only in a later write-back, and every note is made
/// before the batch runs). While a saved frame is recorded, the parts of the range no earlier note looked at are looked at
/// once: with `Before::Capture` those outside the hold's copy are copied from guest memory (`FrameInput::gpu_before`: the
/// save undoes the write with them); with `Before::Cp` they are the CP list's (`FrameInput::cp_known`); with
/// `Before::Mark` they are only marked. A part that is not kept (a home holds GPU results guest memory lacks, the memory is
/// unreadable, the cap) stays unnamed here: the save then names its block. One lock, held across the copy so that no later
/// note's batch can write a byte before it is read; one memcpy of the bytes outside the copy per first write; a flag test
/// with no save.
#[inline]
pub fn note_gpu_before(a: u64, n: u64, how: Before) {
    if !GPU_NOTING.load(Ordering::Relaxed) || n == 0 {
        return;
    }
    let mut g = GPU_BEFORE.lock();
    let end = a.saturating_add(n);
    let mut gaps: Vec<(u64, u64)> = Vec::new();
    let mut at = a;
    for (s, len) in g.seen.intersect(a, n) {
        if s > at {
            gaps.push((at, s));
        }
        at = s + len;
    }
    if at < end {
        gaps.push((at, end));
    }
    g.seen.insert(a, n);
    match how {
        Before::Mark => {}
        Before::Cp => {
            for (lo, hi) in gaps {
                g.cp.insert(lo, hi - lo);
            }
        }
        Before::Capture => {
            for (lo, hi) in gaps {
                for (s, e) in outside_copy(g.copy.as_deref(), lo, hi) {
                    let len = e - s;
                    // (Results of earlier GPU work a home holds and guest memory does not: guest memory is not the frame's
                    // start there.)
                    if g.bytes + len > GPU_BEFORE_MAX_BYTES || !super::cp::valid(s, len) || !super::homes::stale_parts(s, len, false).is_empty() {
                        continue;
                    }
                    // (Never a plain read: a held page is no-access, and the host suspends a reader of it until front end 4's
                    // release thread serves it, which waits for this lock to note the pages it released. `read_unheld`.)
                    let mut runs = Vec::new();
                    g.bytes += read_unheld(s, len, &mut runs);
                    g.kept.extend(runs);
                }
            }
        }
    }
}

/// Whether the host holds guest page `page` now: no-access while the GPU's newer words are elsewhere, so its guest bytes
/// are not the frame's start and a thread that reads it is suspended until front end 4's release thread serves it
/// (`hosted::page_held`, one lock-free bit test).
fn page_held_now(page: u64) -> bool {
    #[cfg(test)]
    if HELD_FOR_TEST.lock().contains(&page) {
        return true;
    }
    crate::hosted::page_held(page)
}

/// Copies the guest bytes of [a, a + len) the save may keep, as runs appended to `out`, and returns how many: the bytes of
/// every page the host does not hold, read so that the thread can never fault. A held page is passed over (its guest
/// bytes are not the frame's start: the block stays named), and a page that is not readable (a hold that began since
/// the check, a decommit) keeps nothing, the pages around it are kept. `ReadProcessMemory` on the process itself copies in
/// the kernel and answers a no-access page with a failure where a plain read would stop the thread (the read
/// `engine::read_tex_chunk_field` makes); nothing here waits for another thread or takes a lock of the mapping table, so
/// the capture lock is never held across a wait.
fn read_unheld(a: u64, len: u64, out: &mut Vec<(u64, Vec<u8>)>) -> u64 {
    use windows_sys::Win32::System::{Diagnostics::Debug::ReadProcessMemory, Threading::GetCurrentProcess};
    const PAGE: u64 = 4096;
    let end = a.saturating_add(len);
    let (mut at, mut kept) = (a, 0u64);
    while at < end {
        let page = at & !(PAGE - 1);
        if page_held_now(page) {
            at = (page + PAGE).min(end);
            continue;
        }
        // The run of pages from here that are not held.
        let mut stop = (page + PAGE).min(end);
        while stop < end && !page_held_now(stop) {
            stop = (stop + PAGE).min(end);
        }
        // (The whole run first; a page of it that cannot be read fails the copy as a whole, so then page by page.)
        let mut piece = |from: u64, to: u64, out: &mut Vec<(u64, Vec<u8>)>| -> bool {
            let n = (to - from) as usize;
            let mut bytes = vec![0u8; n];
            let mut got = 0usize;
            let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), from as _, bytes.as_mut_ptr().cast(), n, &mut got) } != 0 && got == n;
            if ok {
                kept += n as u64;
                out.push((from, bytes));
            }
            ok
        };
        if !piece(at, stop, out) {
            let mut x = at;
            while x < stop {
                let next = ((x & !(PAGE - 1)) + PAGE).min(stop);
                piece(x, next, out);
                x = next;
            }
        }
        at = stop;
    }
    kept
}

/// Reads all of `out.len()` bytes of guest memory at `a`, or none: false when a page of the range is held by the host or
/// cannot be read, so the thread never faults or waits on the release thread (see `read_unheld`: one `ReadProcessMemory` of
/// the whole range, which a no-access page fails). One bit test per page, one kernel copy.
pub(crate) fn read_whole_unheld(a: u64, out: &mut [u8]) -> bool {
    use windows_sys::Win32::System::{Diagnostics::Debug::ReadProcessMemory, Threading::GetCurrentProcess};
    const PAGE: u64 = 4096;
    let end = a.saturating_add(out.len() as u64);
    let mut page = a & !(PAGE - 1);
    while page < end {
        if page_held_now(page) {
            return false;
        }
        page += PAGE;
    }
    let mut got = 0usize;
    let n = out.len();
    unsafe { ReadProcessMemory(GetCurrentProcess(), a as _, out.as_mut_ptr().cast(), n, &mut got) != 0 && got == n }
}

/// (Tests.) What `read_unheld` keeps of guest [a, a + len): runs of (address, bytes).
#[cfg(test)]
pub(super) fn read_unheld_for_test(a: u64, len: u64) -> Vec<(u64, Vec<u8>)> {
    let mut v = Vec::new();
    read_unheld(a, len, &mut v);
    v
}

/// The parts of [lo, hi) outside the hold's copy, as merged ranges: a block the copy holds covers [block, block + its length).
fn outside_copy(copy: Option<&super::native_frame::save::StartCopy>, lo: u64, hi: u64) -> Vec<(u64, u64)> {
    use super::native_frame::savefmt::BLOCK;
    let mut outside: Vec<(u64, u64)> = Vec::new();
    let mut x = lo;
    while x < hi {
        let key = x & !(BLOCK - 1);
        let next = (key + BLOCK).min(hi);
        let held = copy.and_then(|c| c.blocks.get(&key)).map_or(key, |b| key + b.len() as u64);
        let from = x.max(held.min(next));
        if from < next {
            match outside.last_mut() {
                Some(l) if l.1 == from => l.1 = next,
                _ => outside.push((from, next)),
            }
        }
        x = next;
    }
    outside
}

/// (Tests.) Guest pages the test says are held (`page_held_now`).
#[cfg(test)]
static HELD_FOR_TEST: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// (Tests.) The pages `page_held_now` answers true for, besides the host's.
#[cfg(test)]
pub(super) fn set_held_for_test(pages: &[u64]) {
    *HELD_FOR_TEST.lock() = pages.to_vec();
}

/// (Tests.) Whether the frame's GPU writes are noted; turning it off drops the writes noted.
#[cfg(test)]
pub(super) fn set_gpu_noting(on: bool) {
    GPU_NOTING.store(on, Ordering::SeqCst);
    if !on {
        GPU_W.lock().clear();
    }
}

#[cfg(test)]
pub(super) fn tool_state_len() -> (usize, usize) {
    (SEEDS.lock().len(), GPU_W.lock().len())
}

/// Whether the CP's command-buffer fetches are being noted (one flag test per buffer).
#[inline]
pub fn fetch_recording() -> bool {
    FETCHING.load(Ordering::Relaxed)
}

/// A command buffer the CP copied when it began it (`Cp::run_body`): kept as copied, the first copy per buffer.
pub fn note_fetch(base: u64, words: &[u32]) {
    if !FETCHING.load(Ordering::Relaxed) {
        return;
    }
    let mut g = FETCHED.lock();
    let mut same = false;
    for (_, w) in g.iter().filter(|(b, _)| *b == base) {
        let n = w.len().min(words.len());
        if w[..n] != words[..n] {
            // (Fetched again with other words: the first copy is kept and the replay names the base a hole.)
            let mut c = REFETCHED_CHANGED.lock();
            if !c.contains(&base) {
                c.push(base);
            }
            return;
        }
        same |= w.len() == words.len();
    }
    if !same {
        g.push((base, words.to_vec()));
    }
}

/// A command buffer over the fetch size, which the CP reads live: its words as of now, noted as a fetch is
/// (`Cp::run_body`; the caller checked the range is valid guest memory).
pub fn note_fetch_live(base: u64, dwords: u32) {
    if !FETCHING.load(Ordering::Relaxed) {
        return;
    }
    let words = unsafe { std::slice::from_raw_parts(base as *const u32, dwords as usize) }.to_vec();
    note_fetch(base, &words);
}

#[cfg(test)]
pub(super) fn fetched_len() -> usize {
    FETCHED.lock().len()
}

/// (Tests.) The fetches are noted, or not; what was kept is dropped either way. Callers hold `mem::SAVE_STATE_TEST`.
#[cfg(test)]
pub(super) fn set_fetching_for_test(on: bool) {
    FETCHING.store(on, Ordering::SeqCst);
    FETCHED.lock().clear();
}

/// (Tests.) The words kept for the buffer at `base`.
#[cfg(test)]
pub(super) fn fetched_words_for_test(base: u64) -> Option<Vec<u32>> {
    FETCHED.lock().iter().find(|(b, _)| *b == base).map(|(_, w)| w.clone())
}

/// Covers the whole replay, including recording and restoring the title's state.
pub(super) fn active() -> bool { ACTIVE.load(Ordering::SeqCst) }

/// Whether replay iterations are running: the command processors skip
/// flips, display-buffer waits and EOP interrupts.
pub fn replaying() -> bool {
    REPLAYING.load(Ordering::Relaxed)
}

/// The title's submission path: waits while the replay holds the title.
pub fn hold() {
    if !ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    let mut g = ST.lock();
    let phase = g.phase;
    if !matches!(phase, Phase::Start | Phase::End) {
        return;
    }
    g.held += 1;
    CV.notify_all();
    while g.phase == phase && !super::shutting_down() {
        CV.wait_for(&mut g, Duration::from_millis(100));
    }
    g.held -= 1;
}

/// (Saved-frame tool.) One take of the CPU's writes: the pages written since the last take (`mem::save_take`) are interval
/// `interval` of the frame, and unless it is the tail their bytes now are kept (version `interval`). Pages that cannot be
/// read, or past the cap, are listed as lost. A take that fails is listed too.
fn cpu_take(interval: u32, tail: bool) {
    let t0 = Instant::now();
    let mut pages = Vec::new();
    let mut acc = CPU_V.lock();
    if crate::mem::save_take(&mut pages).is_none() {
        acc.takes.failed.push(interval);
        return;
    }
    if tail {
        acc.takes.tail = pages;
        acc.ns += t0.elapsed().as_nanos() as u64;
        return;
    }
    let mut i = 0;
    while i < pages.len() {
        let mut j = i + 1;
        while j < pages.len() && pages[j] == pages[j - 1] + 4096 && j - i < CPU_RUN_PAGES {
            j += 1;
        }
        let (a, n) = (pages[i], (j - i) as u64 * 4096);
        if acc.bytes + n <= CPU_VERSION_MAX_BYTES && super::cp::guest_readable(a, n) {
            acc.bytes += n;
            acc.takes.dirty.push((interval, a, read(a, n as usize).into_boxed_slice()));
        } else {
            // (A run that is not all readable: its readable pages one by one.)
            for &p in &pages[i..j] {
                if acc.bytes + 4096 <= CPU_VERSION_MAX_BYTES && super::cp::guest_readable(p, 4096) {
                    acc.bytes += 4096;
                    acc.takes.dirty.push((interval, p, read(p, 4096).into_boxed_slice()));
                } else {
                    acc.takes.lost.push((interval, p));
                }
            }
        }
        i = j;
    }
    acc.ns += t0.elapsed().as_nanos() as u64;
}

#[cfg(test)]
pub(super) fn cpu_state_len() -> (usize, usize, usize) {
    let g = CPU_V.lock();
    (g.takes.dirty.len(), g.takes.tail.len(), g.takes.lost.len())
}

/// A title submission being queued (under its queue's lock: in queue order).
pub fn note_submitted(queue: u32, bufs: &[(u64, u32)]) {
    if !ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    let mut g = ST.lock();
    match g.phase {
        Phase::Armed => {
            if super::has_flip(bufs) {
                g.phase = Phase::Start;
                g.late = false;
                g.taken = false;
                CV.notify_all();
            }
        }
        // (A submission that passed the hold before it began: the saved-frame tool drops the next attempt.)
        Phase::Start => g.late = true,
        Phase::End if g.taken => g.late = true,
        // Submissions that passed the hold before it began belong to the frame.
        Phase::Recording | Phase::End => {
            // (Saved-frame tool: the CPU's writes up to this submission, as of now: what this submission's reads will see.)
            if g.taking {
                let interval = g.frame.len() as u32;
                cpu_take(interval, false);
            }
            let copies = bufs.iter().map(|&(a, n)| if super::cp::guest_readable(a, 4 * n as u64) { read(a, 4 * n as usize) } else { Vec::new() }).collect();
            g.frame.push((queue, bufs.to_vec(), copies));
            if g.phase == Phase::Recording && super::has_flip(bufs) {
                g.phase = Phase::End;
                CV.notify_all();
            }
        }
        _ => {}
    }
}

/// A CP write of `len` bytes at `a` (recorded or performed): while a frame
/// is recorded, the location's contents before the frame's first write.
pub fn note_cp_write(a: u64, len: u64) {
    if !RECORDING.load(Ordering::Relaxed) {
        return;
    }
    let saving = SAVING.load(Ordering::Relaxed);
    if len > if saving { SAVE_MAX_WRITE } else { MAX_WRITE } {
        UNRESTORED.fetch_add(1, Ordering::Relaxed);
        if saving {
            BIG_WRITES.lock().push((a, len));
        }
        return;
    }
    if saving {
        // (The save notes this write before the exec records it, which comes before the release of held pages `gpu_cp_write`
        // makes for its target: a CP target is never held and released first when it is, as that call does next. The
        // read below is then made on pages the host does not hold, as it was when the note came after the exec's.)
        super::fe2::c4_cp_target(a, len);
    }
    let mut g = BEFORE.lock();
    let (list, seen) = &mut *g;
    if !seen.get_or_insert_with(Default::default).insert((a, len)) || !super::cp::guest_readable(a, len) {
        return;
    }
    list.push((a, read(a, len as usize)));
    drop(g);
    if GPU_NOTING.load(Ordering::Relaxed) {
        KEPT.lock().get_or_insert_with(Default::default).insert((a, len));
    }
}

/// A wait at packet `at` on `label` about to block in an iteration: passes
/// if it was forced before or no CP write of the frame targets the label.
pub fn pass_wait(at: u64, label: u64) -> bool {
    if !replaying() {
        return false;
    }
    if FORCED.lock().iter().any(|f| f.0 == at) {
        PASSED_N.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    if RESTORED.lock().as_ref().is_some_and(|r| r.contains(&(label & !7))) {
        return false;
    }
    CPU_N.fetch_add(1, Ordering::Relaxed);
    let mut g = CPU_PASSED.lock();
    if g.len() < 64 && !g.iter().any(|x| x.0 == at) {
        g.push((at, label));
    }
    true
}

/// A wait blocking in an iteration since `since`: passes after `WAIT_LIMIT`.
pub fn force_wait(at: u64, since: Instant, what: &str) -> bool {
    if !replaying() || since.elapsed() < WAIT_LIMIT {
        return false;
    }
    FORCED_N.fetch_add(1, Ordering::Relaxed);
    let mut g = FORCED.lock();
    if !g.iter().any(|f| f.0 == at) {
        g.push((at, what.to_string()));
    }
    true
}

fn read(a: u64, len: usize) -> Vec<u8> {
    unsafe { std::slice::from_raw_parts(a as *const u8, len) }.to_vec()
}

/// Writes locations back, the earlier first-written last (their contents
/// stand where locations overlap).
fn write_back(list: &[(u64, Vec<u8>)]) {
    for (a, b) in list.iter().rev() {
        let n = b.len() as u64;
        super::precache::invalidate(*a, n);
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), *a as *mut u8, b.len()) };
        super::homes::cpu_written(*a, n);
    }
}

/// The command buffers' contents as (address, bytes): from the copies, or
/// as they are now.
fn buffers(frame: &[(u32, Vec<(u64, u32)>, Vec<Vec<u8>>)], now: bool) -> Vec<(u64, Vec<u8>)> {
    let mut v = Vec::new();
    for (_, bufs, copies) in frame {
        for (&(a, n), c) in bufs.iter().zip(copies) {
            if !c.is_empty() {
                v.push((a, if now { read(a, 4 * n as usize) } else { c.clone() }));
            }
        }
    }
    v
}

/// The dwords of the command buffers that differ from their copies (a few).
fn buffer_changes(rec: &[(u64, Vec<u8>)], now: &[(u64, Vec<u8>)]) -> (usize, Vec<String>) {
    let (mut n, mut first) = (0, Vec::new());
    for ((a, r), (_, c)) in rec.iter().zip(now) {
        for (k, (x, y)) in r.chunks_exact(4).zip(c.chunks_exact(4)).enumerate() {
            if x != y {
                n += 1;
                if first.len() < 8 {
                    let (x, y) = (u32::from_le_bytes(x.try_into().unwrap()), u32::from_le_bytes(y.try_into().unwrap()));
                    first.push(format!("{:#x} {x:#x}->{y:#x}", a + 4 * k as u64));
                }
            }
        }
    }
    (n, first)
}

fn set_phase(p: Phase) {
    ST.lock().phase = p;
    CV.notify_all();
}

/// Waits until `phase` holds a title submission.
fn wait_held(phase: Phase, limit: Duration) -> bool {
    let t0 = Instant::now();
    let mut g = ST.lock();
    while !(g.phase == phase && g.held > 0) {
        if t0.elapsed() > limit || super::shutting_down() {
            return false;
        }
        CV.wait_for(&mut g, Duration::from_millis(50));
    }
    true
}

fn wait_idle(limit: Duration) -> bool {
    let t0 = Instant::now();
    while !super::queues_idle() {
        if t0.elapsed() > limit || super::shutting_down() {
            return false;
        }
        std::thread::sleep(Duration::from_micros(200));
    }
    true
}

/// Every queue completes its work, GPU work and deferred effects included.
fn quiesce(limit: Duration) -> bool {
    for q in super::queue_ids() {
        super::enqueue(q, Vec::new(), Some(Ctl::Finish));
    }
    wait_idle(limit)
}

fn to_queues(c: Ctl) {
    for q in super::queue_ids() {
        super::enqueue(q, Vec::new(), Some(c));
    }
}

#[derive(Clone, Copy)]
struct Sample {
    at: Instant,
    cycles: [u64; threadcpu::KINDS.len()],
    draws: u64,
    dispatches: u64,
    packets: u64,
    batch_ns: u64,
    forced: u64,
    passed: u64,
    cpu_passed: u64,
}

fn sample() -> Sample {
    Sample {
        at: Instant::now(),
        cycles: threadcpu::snapshot(),
        draws: super::cp::DRAWS.load(Ordering::Relaxed),
        dispatches: super::cp::DISPATCHES.load(Ordering::Relaxed),
        packets: super::cp::PACKETS.load(Ordering::Relaxed),
        batch_ns: super::exec::batch_ns(),
        forced: FORCED_N.load(Ordering::Relaxed),
        passed: PASSED_N.load(Ordering::Relaxed),
        cpu_passed: CPU_N.load(Ordering::Relaxed),
    }
}

/// One iteration's measurements.
struct Run {
    value: Option<u64>,
    wall_ms: f64,
    /// Thread CPU ms by kind (`threadcpu::KINDS`).
    cpu: [f64; threadcpu::KINDS.len()],
    commands: u64,
    /// GPU time in batches (profiled runs; 0 otherwise).
    gpu_ms: f64,
}

impl Run {
    fn cpu_all(&self) -> f64 {
        self.cpu.iter().sum()
    }
    fn us_per_command(&self) -> f64 {
        self.cpu_all() * 1000.0 / self.commands.max(1) as f64
    }
}

/// Arms a replay of `iterations` iterations (see the module documentation).
pub fn start(iterations: u32, ab: Option<(String, u64, u64)>, timeline: u32) -> Result<(), String> {
    if !super::exec::enabled() {
        return Err("GPU execution is off".into());
    }
    if let Some((name, _, _)) = &ab {
        if super::tune::value(name).is_none() {
            return Err(format!("unknown switch '{name}'"));
        }
    }
    {
        let mut g = ST.lock();
        if g.phase != Phase::Off || ACTIVE.load(Ordering::SeqCst) {
            return Err("a replay is in progress".into());
        }
        g.phase = Phase::Armed;
        g.frame.clear();
    }
    // Replay's `enqueue` counts submissions that never reach `apply`: the stamp's lists would miss them.
    ACTIVE.store(true, Ordering::SeqCst);
    super::native_pass::report::stop_stamp_for_replay();
    let r = crate::thread::spawn_host(
        "gpu-replay",
        1 << 20,
        Box::new(move || {
            crate::log::set_thread_name("gpu-replay");
            drive(iterations, ab, timeline.min(iterations));
            RECORDING.store(false, Ordering::SeqCst);
            REPLAYING.store(false, Ordering::SeqCst);
            set_phase(Phase::Off);
            ACTIVE.store(false, Ordering::SeqCst);
        }),
    );
    if let Err(e) = r {
        set_phase(Phase::Off);
        ACTIVE.store(false, Ordering::SeqCst);
        return Err(format!("no replay thread: {e}"));
    }
    Ok(())
}

/// Steps 1 and 2: a frame recorded between two idle points; false if none.
fn record() -> bool {
    for attempt in 1..=3 {
        if !wait_held(Phase::Start, Duration::from_secs(30)) {
            crate::warn!("replay: no flip followed by a submission within 30 s: stopped");
            return false;
        }
        if !quiesce(QUIET) {
            crate::warn!("replay: attempt {attempt}: the queues did not go idle within {} s while the title was held; trying the next frame", QUIET.as_secs());
            set_phase(Phase::Armed);
            continue;
        }
        to_queues(Ctl::Save(0));
        {
            let mut g = BEFORE.lock();
            g.0.clear();
            g.1 = None;
            *KEPT.lock() = None;
        }
        UNRESTORED.store(0, Ordering::Relaxed);
        ST.lock().frame.clear();
        RECORDING.store(true, Ordering::SeqCst);
        set_phase(Phase::Recording);
        if !wait_held(Phase::End, Duration::from_secs(30)) {
            RECORDING.store(false, Ordering::SeqCst);
            crate::warn!("replay: the recorded frame did not end with a flip within 30 s: stopped");
            return false;
        }
        let quiet = quiesce(QUIET);
        RECORDING.store(false, Ordering::SeqCst);
        if quiet {
            return true;
        }
        crate::warn!("replay: attempt {attempt}: the recorded frame did not complete within {} s while the title was held; trying the next frame", QUIET.as_secs());
        set_phase(Phase::Armed);
    }
    crate::warn!("replay: no frame recorded in 3 attempts: stopped");
    false
}

fn drive(iterations: u32, ab: Option<(String, u64, u64)>, timeline: u32) {
    crate::info!("replay: armed for {iterations} iteration(s){}", ab.as_ref().map(|(n, a, b)| format!(", {n} alternating {a} / {b}")).unwrap_or_default());
    if !record() {
        return;
    }
    let frame = ST.lock().frame.clone();
    let before = std::mem::take(&mut BEFORE.lock().0);
    let end: Vec<(u64, Vec<u8>)> = before.iter().map(|(a, b)| (*a, read(*a, b.len()))).collect();
    let bufs_rec = buffers(&frame, false);
    let bufs_end = buffers(&frame, true);
    let (changed, first) = buffer_changes(&bufs_rec, &bufs_end);
    if changed > 0 {
        crate::info!("replay: {changed} dwords of the frame's command buffers changed after their submission (restored for each iteration): {}", first.join(", "));
    }
    to_queues(Ctl::Save(1));
    let mut per_queue: Vec<(u32, usize, u64)> = Vec::new();
    for (q, bufs, _) in &frame {
        let dw: u64 = bufs.iter().map(|b| b.1 as u64).sum();
        match per_queue.iter_mut().find(|x| x.0 == *q) {
            Some(x) => {
                x.1 += 1;
                x.2 += dw;
            }
            None => per_queue.push((*q, 1, dw)),
        }
    }
    let queues: Vec<String> = per_queue.iter().map(|(q, n, dw)| format!("{} {n} ({} KiB)", if *q == super::GFX { "gfx".to_string() } else { format!("acb{q:#x}") }, dw * 4 >> 10)).collect();
    crate::info!(
        "replay: frame recorded at flip {}: {} submissions ({}); {} locations restored per iteration, {} larger CP writes not",
        super::FRAMES.load(Ordering::Relaxed),
        frame.len(),
        queues.join(", "),
        before.len(),
        UNRESTORED.load(Ordering::Relaxed)
    );
    let orig = ab.as_ref().and_then(|(n, _, _)| super::tune::value(n));
    FORCED.lock().clear();
    CPU_PASSED.lock().clear();
    *RESTORED.lock() = Some(before.iter().flat_map(|(a, b)| (*a & !7..*a + b.len() as u64).step_by(8)).collect());
    let mut runs: Vec<Run> = Vec::new();
    super::shaders::prep_memo_clear();
    REPLAYING.store(true, Ordering::SeqCst);
    for i in 0..iterations {
        let value = ab.as_ref().map(|(name, a, b)| {
            let v = if i % 2 == 0 { *a } else { *b };
            super::tune::set(name, v);
            v
        });
        write_back(&bufs_rec);
        write_back(&before);
        to_queues(Ctl::Restore(0));
        if timeline > 0 && i == iterations - timeline {
            if let Err(e) = super::timeline::start(timeline) {
                crate::warn!("replay: no timeline ({e})");
            }
        }
        let s0 = sample();
        for (q, bufs, _) in &frame {
            super::enqueue(*q, bufs.clone(), None);
        }
        let done = quiesce(Duration::from_secs(60));
        let s1 = sample();
        // An iteration's end is a flip to the timeline (it ends after the last).
        super::timeline::flipped(i as u64 + 1);
        if !done {
            crate::warn!("replay: iteration {} did not complete within 60 s: stopped", i + 1);
            // Waits still pass after WAIT_LIMIT while the queues drain.
            wait_idle(Duration::from_secs(60));
            break;
        }
        let mut cpu = [0.0; threadcpu::KINDS.len()];
        for (k, c) in cpu.iter_mut().enumerate() {
            *c = threadcpu::ms(s1.cycles[k].saturating_sub(s0.cycles[k]));
        }
        let draws = s1.draws - s0.draws;
        let dispatches = s1.dispatches - s0.dispatches;
        let gpu = s1.batch_ns - s0.batch_ns;
        let r = Run { value, wall_ms: (s1.at - s0.at).as_secs_f64() * 1000.0, cpu, commands: draws + dispatches, gpu_ms: gpu as f64 / 1e6 };
        let kinds: Vec<String> = threadcpu::KINDS.iter().zip(&r.cpu).map(|(k, c)| format!("{k} {c:.1}")).collect();
        crate::info!(
            "replay {}/{iterations}{}: {:.1} ms; thread CPU ms {} (all {:.1}; {:.2} us per command); {draws} draws, {dispatches} dispatches, {} packets{}{}",
            i + 1,
            value.map(|v| format!(" ({}={v})", ab.as_ref().unwrap().0)).unwrap_or_default(),
            r.wall_ms,
            kinds.join(", "),
            r.cpu_all(),
            r.us_per_command(),
            s1.packets - s0.packets,
            if gpu > 0 { format!("; GPU in batches {:.1} ms", gpu as f64 / 1e6) } else { String::new() },
            format!("; waits passed on CPU-written labels {}, forced {}, passed as forced before {}", s1.cpu_passed - s0.cpu_passed, s1.forced - s0.forced, s1.passed - s0.passed)
        );
        runs.push(r);
    }
    REPLAYING.store(false, Ordering::SeqCst);
    // The title's view as at the hold.
    write_back(&bufs_end);
    write_back(&end);
    to_queues(Ctl::Restore(1));
    wait_idle(QUIET);
    if let (Some((name, _, _)), Some(v)) = (&ab, orig) {
        super::tune::set(name, v);
    }
    for (at, what) in FORCED.lock().iter() {
        crate::info!("replay: forced wait at packet {at:#x}: {what}");
    }
    let cpu: Vec<String> = CPU_PASSED.lock().iter().map(|(at, l)| format!("{l:#x} (packet {at:#x})")).collect();
    if !cpu.is_empty() {
        crate::info!("replay: waits passed on labels no CP write of the frame targets: {}", cpu.join(", "));
    }
    *RESTORED.lock() = None;
    summary(&runs, ab.as_ref().map(|x| x.0.as_str()));
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

/// Medians per value, without each value's first iteration when it has more.
fn summary(runs: &[Run], name: Option<&str>) {
    let mut values: Vec<Option<u64>> = Vec::new();
    for r in runs {
        if !values.contains(&r.value) {
            values.push(r.value);
        }
    }
    let mut medians: Vec<(Option<u64>, f64, f64, f64)> = Vec::new();
    for v in &values {
        let all: Vec<&Run> = runs.iter().filter(|r| r.value == *v).collect();
        let used: Vec<&Run> = if all.len() > 1 { all[1..].to_vec() } else { all.clone() };
        let wall = median(used.iter().map(|r| r.wall_ms).collect());
        let cpu: Vec<String> = threadcpu::KINDS.iter().enumerate().map(|(k, kind)| format!("{kind} {:.1}", median(used.iter().map(|r| r.cpu[k]).collect()))).collect();
        let us = median(used.iter().map(|r| r.us_per_command()).collect());
        let gpu = median(used.iter().map(|r| r.gpu_ms).collect());
        let label = match (name, v) {
            (Some(n), Some(x)) => format!("{n}={x}"),
            _ => "frame".to_string(),
        };
        crate::info!(
            "replay summary {label}: median of {} iteration(s): {wall:.1} ms (min {:.1}, max {:.1}); thread CPU ms {} (all {:.1}); {us:.2} us per command{}",
            used.len(),
            used.iter().map(|r| r.wall_ms).fold(f64::MAX, f64::min),
            used.iter().map(|r| r.wall_ms).fold(0.0, f64::max),
            cpu.join(", "),
            median(used.iter().map(|r| r.cpu_all()).collect()),
            if gpu > 0.0 { format!("; GPU in batches {gpu:.1} ms") } else { String::new() }
        );
        medians.push((*v, wall, us, gpu));
    }
    if let (Some(n), [a, b]) = (name, medians.as_slice()) {
        crate::info!(
            "replay summary {n}: {}/{}: wall {:.3}, CPU per command {:.3}{}",
            b.0.unwrap_or(0),
            a.0.unwrap_or(0),
            b.1 / a.1.max(1e-9),
            b.2 / a.2.max(1e-9),
            if a.3 > 0.0 { format!(", GPU in batches {:.3}", b.3 / a.3) } else { String::new() }
        );
    }
}

// ---------------------------------------------------------------------------------------------
// The saved-frame tool: `save <dir> <n> [screen]` and `save-count <n>` (`native_frame::save`)
// ---------------------------------------------------------------------------------------------

/// Arms the tool for `frames` consecutive frames from the next flip boundary. With a directory it writes an
/// NFSAVE1 save (never over an existing one); with none it only prints, per frame, what a save would hold.
/// The old core runs every frame as it does without the tool (the title is held at frame boundaries only).
pub fn start_save(dir: Option<std::path::PathBuf>, frames: u32, screen: String) -> Result<(), String> {
    use super::native_frame::savefmt::BlockStore;
    if !super::exec::enabled() {
        return Err("GPU execution is off".into());
    }
    if super::native_frame::selected() {
        return Err("the save tool runs in an old-core boot (DS_NATIVE_FRAME unset)".into());
    }
    if !crate::mem::save_ww_possible() {
        return Err("the save tool needs write watching of guest memory, not section-backed memory or view windows (the CPU's writes are taken per submission)".into());
    }
    if super::tune::fe3_scan() != 0 {
        return Err("the save tool does not run with `fe3_scan` on (its dry run queries the write marks the tool resets)".into());
    }
    // (Checked before the folder is made: a refused start leaves no empty save behind.)
    if ACTIVE.load(Ordering::SeqCst) {
        return Err("a replay or save is in progress".into());
    }
    let target = match dir {
        Some(d) => {
            if d.join("meta.txt").exists() || d.join("blocks.bin").exists() {
                return Err(format!("{} already holds a save: never overwritten", d.display()));
            }
            let store = BlockStore::create(&d).map_err(|e| format!("{}: {e}", d.display()))?;
            Some((d, store))
        }
        None => None,
    };
    {
        let mut g = ST.lock();
        if g.phase != Phase::Off || ACTIVE.load(Ordering::SeqCst) {
            return Err("a replay or save is in progress".into());
        }
        g.phase = Phase::Armed;
        g.frame.clear();
    }
    ACTIVE.store(true, Ordering::SeqCst);
    super::native_pass::report::stop_stamp_for_replay();
    let r = crate::thread::spawn_host(
        "gpu-save",
        4 << 20,
        Box::new(move || {
            crate::log::set_thread_name("gpu-save");
            // (A panic must not leave the title held at a frame boundary for good.)
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drive_save(target, frames, screen))).is_err() {
                crate::error!("save: the save thread panicked: stopped, the title is released");
            }
            RECORDING.store(false, Ordering::SeqCst);
            FETCHING.store(false, Ordering::SeqCst);
            SAVING.store(false, Ordering::SeqCst);
            SEEDING.store(false, Ordering::SeqCst);
            GPU_NOTING.store(false, Ordering::SeqCst);
            GPU_W.lock().clear();
            gpu_before_begin(None);
            // (The pages the tool's takes reset stay owed to the other callers: `mem` keeps that debt.)
            crate::mem::save_ww_arm(false);
            ST.lock().taking = false;
            *CPU_V.lock() = CpuAcc::new();
            *crate::hle::libs::videoout::SHOT_PATH.lock() = None;
            set_phase(Phase::Off);
            ACTIVE.store(false, Ordering::SeqCst);
        }),
    );
    if let Err(e) = r {
        set_phase(Phase::Off);
        ACTIVE.store(false, Ordering::SeqCst);
        return Err(format!("no save thread: {e}"));
    }
    Ok(())
}

/// Every queue's register state, as the old core has it now (the title is held and the queues idle): a `Ctl::Seed`
/// entry runs after every earlier packet of its queue, so the states are exact for this point. None when a queue
/// did not report within `QUIET`.
fn take_seed() -> Option<Vec<(u32, super::native_frame::savefmt::RegSeed)>> {
    SEEDS.lock().clear();
    SEEDING.store(true, Ordering::SeqCst);
    to_queues(Ctl::Seed);
    let idle = wait_idle(QUIET);
    SEEDING.store(false, Ordering::SeqCst);
    let regs = std::mem::take(&mut *SEEDS.lock());
    (idle && regs.len() >= super::queue_ids().len()).then_some(regs)
}

/// What a saved frame starts from, taken at the hold just before it: every queue's registers and the candidate
/// blocks' bytes.
struct FrameStart {
    regs: Vec<(u32, super::native_frame::savefmt::RegSeed)>,
    copy: Arc<super::native_frame::save::StartCopy>,
    /// The GPU images read back at this hold (the first saved frame of a save only).
    gimg: GimgRead,
    /// The registered resources at this hold (the first saved frame of a save only).
    resources: Vec<Registered>,
}

/// The registered resources at a hold: (handle, owner, owner name, address, size, kind, name).
type Registered = (u32, u32, String, u64, u64, u32, String);

/// A save's cap on the texels it reads back from GPU images.
const GIMG_CAP: u64 = 2 << 30;

/// The GPU images read back at a hold, and the images refused with the hole name each carries: (name, base, why).
#[derive(Default)]
struct GimgRead {
    images: Vec<super::native_frame::savefmt::SavedTexels>,
    /// Per image read: whether GPU work wrote it.
    written: Vec<bool>,
    refused: Vec<(&'static str, u64, String)>,
}

/// Reads back the old core's exact image of each T# (the title is held and the queues are idle). One image per base: a
/// second image at a base already read, or the same image met through another T#, is read once.
fn read_gpu_images(texs: &[crate::gpu::desc::Tsharp]) -> GimgRead {
    let t0 = Instant::now();
    let mut out = GimgRead::default();
    let mut room = GIMG_CAP;
    let mut seen_keys = std::collections::HashSet::new();
    for t in texs {
        if let Some(k) = crate::gpu::images::Images::key_of(t) {
            if !seen_keys.insert(k) {
                continue;
            }
        }
        if out.images.iter().any(|i| i.base == t.base) {
            out.refused.push(("gpu_image_second_at_base_not_saved", t.base, "another image at this base was read".to_string()));
            continue;
        }
        match crate::gpu::images::with(|im| im.read_back_tsharp(t, room)) {
            Ok((img, written)) => {
                room -= img.data.len() as u64;
                out.images.push(img);
                out.written.push(written);
            }
            Err((name, why)) => out.refused.push((name, t.base, why)),
        }
    }
    let bytes: u64 = out.images.iter().map(|i| i.data.len() as u64).sum();
    crate::info!("save: gpu images: {} read ({:.1} MiB), {} refused; {:.1} s", out.images.len(), bytes as f64 / (1 << 20) as f64, out.refused.len(), t0.elapsed().as_secs_f64());
    for (img, written) in out.images.iter().zip(&out.written) {
        crate::info!(
            "save:   gpu image {:#x} {:?} {}x{} levels {} layers {} {} bytes: exact{}",
            img.base,
            ash::vk::Format::from_raw(img.vkformat),
            img.width,
            img.height,
            img.levels,
            img.layers,
            img.data.len(),
            if *written { "" } else { " (not written by the GPU)" }
        );
    }
    for (name, base, why) in &out.refused {
        crate::info!("save:   gpu image {base:#x} refused {name}: {why}");
    }
    out
}

/// One frame recorded for the save: from a held submission after a flip (the first frame waits for it; later frames
/// start at the previous frame's end hold, where the queues are idle) up to the next one, with the queues idle again.
/// The title runs the frame as usual meanwhile. `shot`: where the old core's picture of the frame goes. `cand`: the
/// blocks earlier frames touched, copied at the hold with the registers (`FrameStart`), just before the title is
/// released: a submission noted late at the hold (`State::late`) drops the attempt, as a queue that does not go idle
/// does.
///
/// `gpu_tex`: the T#s whose GPU images are read back at this hold (None: none are; Some for the first saved frame of a
/// save).
fn record_save_frame(first: bool, shot: Option<&std::path::Path>, cand: &std::collections::BTreeMap<u64, u32>, gpu_tex: Option<&[crate::gpu::desc::Tsharp]>) -> Option<FrameStart> {
    use super::native_frame::save;
    let mut at_end = !first;
    for attempt in 1..=3 {
        if !at_end {
            if !wait_held(Phase::Start, Duration::from_secs(30)) {
                crate::warn!("save: no flip followed by a submission within 30 s: stopped");
                return None;
            }
            if !quiesce(QUIET) {
                crate::warn!("save: attempt {attempt}: the queues did not go idle within {} s while the title was held; trying the next frame", QUIET.as_secs());
                set_phase(Phase::Armed);
                continue;
            }
        }
        at_end = false;
        {
            let mut g = BEFORE.lock();
            g.0.clear();
            g.1 = None;
            *KEPT.lock() = None;
        }
        UNRESTORED.store(0, Ordering::Relaxed);
        BIG_WRITES.lock().clear();
        FETCHED.lock().clear();
        REFETCHED_CHANGED.lock().clear();
        GPU_W.lock().clear();
        gpu_before_begin(None);
        *CPU_V.lock() = CpuAcc::new();
        {
            let mut g = ST.lock();
            g.frame.clear();
            g.taking = false;
        }
        SAVING.store(true, Ordering::SeqCst);
        FETCHING.store(true, Ordering::SeqCst);
        RECORDING.store(true, Ordering::SeqCst);
        // The flips of earlier frames are shown first: the next one shown is this frame's.
        let t0 = Instant::now();
        while crate::hle::libs::videoout::flips_pending() > 0 && t0.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(2));
        }
        PICTURE_UNCERTAIN.store(crate::hle::libs::videoout::flips_pending() > 0, Ordering::SeqCst);
        // The CPU's write marks restart here (the pages found are written before the frame: the copy below has them; they
        // stay owed to the other callers): interval 0 of the frame begins. Armed first so no other caller's reset is lost.
        crate::mem::save_ww_arm(true);
        if crate::mem::save_take(&mut Vec::new()).is_none() {
            RECORDING.store(false, Ordering::SeqCst);
            FETCHING.store(false, Ordering::SeqCst);
            crate::warn!("save: the CPU's write marks could not be reset at the hold: stopped");
            return None;
        }
        // The frame's start, exact here: the queues are idle and the title is held.
        let start = take_seed().map(|regs| {
            let live = save::LiveMem;
            let stale = |a: u64, n: u64| !super::homes::stale_parts(a, n, false).is_empty();
            let t_copy = Instant::now();
            let mut copy = save::copy_blocks(cand, &live, SNAPSHOT_MAX_BYTES, &stale);
            let earlier = copy.blocks.len();
            // A saved frame reads blocks no earlier frame touched, and the CPU may write one of their pages after the read: the
            // hold's bytes are then the only source of what the read saw (`cpu_start_not_saved`). So every block of the memory
            // the CPU's writes are watched in is copied (the lead frame's analysis is not written: it needs no more).
            if !first {
                let fill = save::fill_blocks(&mut copy, &crate::mem::save_copy_runs(), &live, SNAPSHOT_FILL_MAX_BYTES, &stale);
                crate::info!(
                    "save: hold copy: {} blocks of earlier frames, {} more ({:.1} MiB) of the watched memory, {} left out (held or unreadable){}; {:.1} s",
                    earlier,
                    fill.added,
                    fill.bytes as f64 / (1 << 20) as f64,
                    fill.skipped,
                    if fill.capped { ", CAP REACHED: the blocks after it are not copied" } else { "" },
                    t_copy.elapsed().as_secs_f64()
                );
            }
            let copy = Arc::new(copy);
            // (Beside the blocks: the queues are idle and the title is held, so the images hold the frame's start.)
            let gimg = gpu_tex.map(read_gpu_images).unwrap_or_default();
            let resources = if gpu_tex.is_some() { crate::hle::libs::agcdriver::resources_snapshot() } else { Vec::new() };
            FrameStart { regs, copy, gimg, resources }
        });
        let Some(start) = start else {
            RECORDING.store(false, Ordering::SeqCst);
            FETCHING.store(false, Ordering::SeqCst);
            crate::warn!("save: attempt {attempt}: a queue did not report its registers within {} s while the title was held; trying the next frame", QUIET.as_secs());
            set_phase(Phase::Armed);
            continue;
        };
        if let Some(p) = shot {
            *crate::hle::libs::videoout::SHOT_PATH.lock() = Some(p.to_path_buf());
        }
        gpu_before_begin(Some(start.copy.clone()));
        GPU_NOTING.store(true, Ordering::SeqCst);
        let late = {
            let mut g = ST.lock();
            if g.late {
                true
            } else {
                g.taken = false;
                g.taking = true;
                g.phase = Phase::Recording;
                CV.notify_all();
                false
            }
        };
        if late {
            GPU_NOTING.store(false, Ordering::SeqCst);
            RECORDING.store(false, Ordering::SeqCst);
            FETCHING.store(false, Ordering::SeqCst);
            *crate::hle::libs::videoout::SHOT_PATH.lock() = None;
            crate::warn!("save: attempt {attempt}: a title submission was noted at the hold, its effects may be in the frame's start; trying the next frame");
            set_phase(Phase::Armed);
            continue;
        }
        if !wait_held(Phase::End, Duration::from_secs(30)) {
            GPU_NOTING.store(false, Ordering::SeqCst);
            RECORDING.store(false, Ordering::SeqCst);
            FETCHING.store(false, Ordering::SeqCst);
            ST.lock().taking = false;
            crate::warn!("save: the frame did not end with a flip within 30 s: stopped");
            return None;
        }
        let quiet = quiesce(QUIET);
        // The tail: what the CPU wrote after the last submission was queued, up to now.
        {
            let mut g = ST.lock();
            g.taking = false;
            let interval = g.frame.len() as u32;
            cpu_take(interval, true);
        }
        GPU_NOTING.store(false, Ordering::SeqCst);
        RECORDING.store(false, Ordering::SeqCst);
        FETCHING.store(false, Ordering::SeqCst);
        if quiet {
            return Some(start);
        }
        crate::warn!("save: attempt {attempt}: the frame did not complete within {} s while the title was held; trying the next frame", QUIET.as_secs());
        set_phase(Phase::Armed);
    }
    crate::warn!("save: no frame recorded in 3 attempts: stopped");
    None
}

/// Waits for the picture request to be taken at a flip and the file written.
fn wait_picture(path: &std::path::Path) -> bool {
    let t0 = Instant::now();
    while crate::hle::libs::videoout::SHOT_PATH.lock().is_some() {
        if t0.elapsed() > Duration::from_secs(5) {
            *crate::hle::libs::videoout::SHOT_PATH.lock() = None;
            return false;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    crate::hle::libs::videoout::wait_shots();
    path.exists()
}

/// Writes the registered resources (`resources.txt`, saved frame 0 only): one line each, the kind raw (its meaning is not
/// proven here) and the game's own name last.
fn write_resources(dir: &std::path::Path, rs: &[Registered]) -> std::io::Result<()> {
    let mut s = String::new();
    for (h, owner, owner_name, addr, size, kind, name) in rs {
        let clean = |t: &str| t.replace(['\n', '\r'], " ");
        s.push_str(&format!("handle={h} owner={owner} owner_name={} addr={addr:#x} size={size:#x} kind={kind} name={}\n", clean(owner_name), clean(name)));
    }
    std::fs::write(dir.join("resources.txt"), s)
}

/// Logs, for each colour or depth target base the frame binds, the registration that covers it (or that none does).
fn log_target_registrations(holes: &[(String, u64)], rs: &[Registered]) {
    let mut seen = std::collections::BTreeSet::new();
    for (n, base) in holes {
        if (n == "target_contents" || n == "target_depth") && seen.insert(*base) {
            match rs.iter().find(|r| *base >= r.3 && *base < r.3 + r.4.max(1)) {
                Some((h, _, _, addr, size, kind, name)) => crate::info!("save: target {base:#x} registered {h} '{name}' kind {kind} size {size:#x} (starts {addr:#x})"),
                None => crate::info!("save: target {base:#x} not registered"),
            }
        }
    }
}

fn drive_save(mut target: Option<(std::path::PathBuf, super::native_frame::savefmt::BlockStore)>, frames: u32, screen: String) {
    use super::native_frame::{save, savefmt};
    let mut meta = savefmt::Meta { screen, exe: save::exe_name(), frames: Vec::new() };
    match &target {
        Some((d, _)) => crate::info!("save: armed for {frames} frame(s) into {} (and one lead frame before them, analysed and not written: its blocks are the first candidates for the exact frame-start copy)", d.display()),
        None => crate::info!("save-count: armed for {frames} frame(s) (nothing is written; one lead frame first)"),
    }
    // The blocks the earlier frames of this run touched (address, length): copied at each hold.
    let mut cand: std::collections::BTreeMap<u64, u32> = std::collections::BTreeMap::new();
    let mut done = 0;
    // The T#s of the GPU-written images the lead frame read: read back at the hold that starts saved frame 0.
    let mut lead_tex: Vec<crate::gpu::desc::Tsharp> = Vec::new();
    // Step 0 is the lead frame; step k + 1 is saved frame k.
    for step in 0..=frames as usize {
        let lead = step == 0;
        let i = step.saturating_sub(1);
        let shot = if lead { None } else { target.as_ref().map(|(d, _)| d.join(format!("picture-{i}.png"))) };
        let read_images = (step == 1 && target.is_some()).then_some(lead_tex.as_slice());
        let Some(start) = record_save_frame(lead, shot.as_deref(), &cand, read_images) else { break };
        let flip = super::FRAMES.load(Ordering::Relaxed);
        let subs: Vec<(u32, Vec<(u64, u32)>)> = {
            let mut g = ST.lock();
            g.taken = true;
            g.frame.iter().map(|(q, b, _)| (*q, b.clone())).collect()
        };
        let fetched = std::mem::take(&mut *FETCHED.lock());
        let before = std::mem::take(&mut BEFORE.lock().0);
        let unrestored = std::mem::take(&mut *BIG_WRITES.lock());
        let refetched_changed = std::mem::take(&mut *REFETCHED_CHANGED.lock());
        let gpu_writes: Vec<(u64, u64)> = std::mem::take(&mut *GPU_W.lock()).iter().collect();
        let (gpu_before, cp_known) = gpu_before_take();
        let (cpu, cpu_mib, cpu_take_ms) = {
            let mut g = CPU_V.lock();
            (std::mem::take(&mut g.takes), g.bytes as f64 / (1 << 20) as f64, g.ns as f64 / 1e6)
        };
        let cpu_note = format!("{} page runs ({:.1} MiB) kept over {} takes, {} pages tail, {:.1} ms in takes", cpu.dirty.len(), cpu_mib, subs.len() + 1, cpu.tail.len(), cpu_take_ms);
        let (gimg, resources) = (start.gimg, start.resources);
        let input = save::FrameInput { subs, fetched, before, unrestored, refetched_changed, regs: start.regs, start_copy: Some(start.copy), gpu_writes, gpu_before, cp_known, cpu: Some(Arc::new(cpu)) };
        let t0 = Instant::now();
        let mut a = save::analyse(&input, Arc::new(save::LiveMem), save::live_gpu_image(), save::live_display());
        let took = t0.elapsed();
        for b in &a.blocks {
            cand.insert(b.0, b.1);
        }
        if lead {
            lead_tex = std::mem::take(&mut a.gpu_textures);
            crate::info!("save: lead frame (flip {flip}): {} blocks, {:.1} MiB raw; analysed in {:.1} s, not written", a.blocks.len(), a.bytes() as f64 / (1 << 20) as f64, took.as_secs_f64());
            continue;
        }
        // The walk's registers against the old core's now (the next frame's start): the first register of each queue
        // that differs is a named hole. Skipped when a title submission was noted since the frame ended.
        let end = take_seed();
        if !ST.lock().late {
            if let Some(end) = &end {
                a.holes.extend(save::walk_differs(&a.end_regs, end));
            }
        }
        done += 1;
        match &mut target {
            Some((dir, store)) => {
                if a.bytes() > SAVE_MAX_FRAME_BYTES {
                    crate::warn!("save: frame {i} touches {:.1} GiB raw, over the {} GiB limit: not written, stopped (`save-count` shows the size)", a.bytes() as f64 / (1u64 << 30) as f64, SAVE_MAX_FRAME_BYTES >> 30);
                    break;
                }
                let mut extra: Vec<(String, u64)> = Vec::new();
                // Saved frame 0 only: the GPU images read at its hold. Each base the frame names `gpu_image_contents` that no
                // image was read for is `gpu_image_not_captured`; each refusal keeps its own name.
                let gimg_meta = if step == 1 {
                    extra.extend(gimg.refused.iter().map(|(n, b, _)| (n.to_string(), *b)));
                    let captured: std::collections::HashSet<u64> = gimg.images.iter().map(|i| i.base).collect();
                    let mut seen = std::collections::HashSet::new();
                    for (n, b) in &a.holes {
                        if n == "gpu_image_contents" && !captured.contains(b) && seen.insert(*b) {
                            extra.push(("gpu_image_not_captured".to_string(), *b));
                        }
                    }
                    log_target_registrations(&a.holes, &resources);
                    match write_resources(dir, &resources) {
                        Ok(()) => {}
                        Err(e) => crate::warn!("save: resources.txt not written: {e}"),
                    }
                    if gimg.images.is_empty() {
                        None
                    } else {
                        match savefmt::write_gimg(dir, i, &gimg.images) {
                            Ok(m) => Some(m),
                            Err(e) => {
                                crate::warn!("save: frame {i}: gimg-{i}.bin not written: {e}");
                                break;
                            }
                        }
                    }
                } else {
                    None
                };
                if let Some(p) = &shot {
                    if !wait_picture(p) {
                        extra.push(("picture_not_taken".to_string(), flip));
                    } else if PICTURE_UNCERTAIN.load(Ordering::SeqCst) {
                        extra.push(("picture_flip_uncertain".to_string(), flip));
                    }
                }
                let t1 = Instant::now();
                if let Err(e) = save::write_frame(dir, i, store, &a, &save::LiveMem) {
                    crate::warn!("save: frame {i} not written: {e}");
                    break;
                }
                // What the CPU wrote since the tail take, while the frame was analysed and written: pages the frame reads
                // that were saved from live memory are named. Before that take, the cross-check of the takes at the frame's end
                // (a write in between shows in the take).
                let unseen = save::unseen_candidates(&a, &save::LiveMem);
                let mut post = Vec::new();
                let mut failed_takes = input.cpu.as_ref().map_or(0, |c| c.failed.len() as u32);
                if crate::mem::save_take(&mut post).is_some() {
                    extra.extend(save::post_holes(&a, &post));
                    extra.extend(save::unseen_holes(&unseen, &post));
                } else {
                    extra.push(("cpu_take_failed".to_string(), u32::MAX as u64));
                    failed_takes += 1;
                }
                // The pages the CPU wrote during the frame, beside frame-<i>.blocks (every interval, the tail and this take).
                let cpuw = save::cpu_written_pages(input.cpu.as_deref().unwrap_or(&save::CpuTakes::default()), &post);
                if let Err(e) = super::native_frame::savefmt::write_cpuw_pages(dir, i, &cpuw) {
                    crate::warn!("save: frame {i}: cpuw-{i}.pages not written: {e}");
                    break;
                }
                let mut fm = save::frame_meta(&a, flip, &extra);
                fm.cpuw = Some((cpuw.len() as u64, failed_takes));
                fm.gimg = gimg_meta;
                meta.frames.push(fm);
                if let Err(e) = meta.write(dir) {
                    crate::warn!("save: meta.txt not written: {e}");
                    break;
                }
                crate::info!(
                    "save: frame {i} (flip {flip}): {} blocks, {:.1} MiB raw, {:.1} MiB in blocks.bin so far ({} blocks stored once of {} offered); {} named holes; analysed in {:.1} s, written in {:.1} s; the CPU's writes: {cpu_note}",
                    a.blocks.len(),
                    a.bytes() as f64 / (1 << 20) as f64,
                    store.bytes() as f64 / (1 << 20) as f64,
                    store.stored,
                    store.offered,
                    a.holes.len() + extra.len(),
                    took.as_secs_f64(),
                    t1.elapsed().as_secs_f64()
                );
            }
            None => {
                let unseen = save::unseen_candidates(&a, &save::LiveMem);
                let mut post = Vec::new();
                if crate::mem::save_take(&mut post).is_some() {
                    let mut named = save::post_holes(&a, &post);
                    named.extend(save::unseen_holes(&unseen, &post));
                    a.holes.extend(named);
                } else {
                    a.holes.push(("cpu_take_failed".to_string(), u32::MAX as u64));
                }
                crate::info!("{} (analysed in {:.1} s; the CPU's writes: {cpu_note})", save::count_line(i, &a, crate::mem::gpu_visible_totals()), took.as_secs_f64())
            }
        }
    }
    crate::info!("save: done ({done} frame(s) recorded, {} written)", meta.frames.len());
}
