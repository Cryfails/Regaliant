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
    /// (Saved-frame tool.) Each frame submission's number on its queue (`Submission::index`, the command processor's `sub_index`).
    frame_idx: Vec<u64>,
    /// (Saved-frame tool.) A title submission was noted at a hold when none could be: in `Start`, or in `End` after
    /// the frame list was taken. Its effects may be inside the register and memory copies of the next frame's start.
    late: bool,
    /// (Saved-frame tool.) The frame list of the frame that ended was taken (`drive_save`).
    taken: bool,
    /// (Saved-frame tool.) Each submission noted makes a take of the CPU's writes (`cpu_take`): from the hold's release to the end.
    taking: bool,
}

static ST: Mutex<State> = Mutex::new(State { phase: Phase::Off, held: 0, frame: Vec::new(), frame_idx: Vec::new(), late: false, taken: false, taking: false });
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
    /// The takes made so far (`CpuTakes::seqs`).
    seq: u32,
    /// How many times each (queue, packet) of the frame's submissions was reached by its command processor (`wait_reached`).
    reached: Option<std::collections::HashMap<(u32, u64), u32>>,
    /// The time spent in takes made at wait releases (`wait_released`).
    rel_ns: u64,
}

impl CpuAcc {
    const fn new() -> CpuAcc {
        CpuAcc {
            takes: super::native_frame::save::CpuTakes { dirty: Vec::new(), lost: Vec::new(), tail: Vec::new(), failed: Vec::new(), seqs: Vec::new(), lost_seqs: Vec::new(), rel: Vec::new() },
            bytes: 0,
            ns: 0,
            seq: 0,
            reached: None,
            rel_ns: 0,
        }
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

/// Keeps the bytes of the CPU-written `pages` (sorted page addresses) as version `interval`, in runs of adjacent pages. Never
/// a plain read: a page the CPU wrote may have been written by GPU work since (a buffer the title fills and a shader then
/// updates), and the host holds such a page (no-access while the GPU's newer words are elsewhere): a plain read of it stops
/// the thread until front end 4's release thread serves it, and that release writes the GPU's words into the page, so the
/// bytes kept would be a mixture and not the CPU's version. `read_whole_unheld` reads all of a run or none (one bit test a
/// page, one kernel copy a run): a run that fails is tried page by page, and a page that is held, cannot be read or is past
/// the cap is listed as lost (the version is not kept: `cpu_version_not_kept` names it where a read needs it).
fn keep_pages(pages: &[u64], interval: u32, acc: &mut CpuAcc) {
    let mut i = 0;
    while i < pages.len() {
        let mut j = i + 1;
        while j < pages.len() && pages[j] == pages[j - 1] + 4096 && j - i < CPU_RUN_PAGES {
            j += 1;
        }
        let (a, n) = (pages[i], (j - i) as u64 * 4096);
        let mut run = vec![0u8; n as usize];
        if acc.bytes + n <= CPU_VERSION_MAX_BYTES && read_whole_unheld(a, &mut run) {
            acc.bytes += n;
            acc.takes.dirty.push((interval, a, run.into_boxed_slice()));
            acc.takes.seqs.push(acc.seq);
        } else {
            // (A run that is not all readable: its readable pages one by one.)
            for &p in &pages[i..j] {
                let mut page = vec![0u8; 4096];
                if acc.bytes + 4096 <= CPU_VERSION_MAX_BYTES && read_whole_unheld(p, &mut page) {
                    acc.bytes += 4096;
                    acc.takes.dirty.push((interval, p, page.into_boxed_slice()));
                    acc.takes.seqs.push(acc.seq);
                } else {
                    acc.takes.lost.push((interval, p));
                    acc.takes.lost_seqs.push(acc.seq);
                }
            }
        }
        i = j;
    }
}

/// (Saved-frame tool.) One take of the CPU's writes: the pages written since the last take (`mem::save_take`) are interval
/// `interval` of the frame, and unless it is the tail their bytes now are kept (version `interval`). Pages that cannot be
/// read, or past the cap, are listed as lost. A take that fails is listed too.
fn cpu_take(interval: u32, tail: bool) -> u32 {
    let t0 = Instant::now();
    let mut pages = Vec::new();
    let mut acc = CPU_V.lock();
    acc.seq += 1;
    let seq = acc.seq;
    if crate::mem::save_take(&mut pages).is_none() {
        acc.takes.failed.push(interval);
        return seq;
    }
    if tail {
        acc.takes.tail = pages;
        acc.ns += t0.elapsed().as_nanos() as u64;
        return seq;
    }
    keep_pages(&pages, interval, &mut acc);
    acc.ns += t0.elapsed().as_nanos() as u64;
    seq
}

/// The most releases of waits one frame keeps a take for.
const WAIT_REL_MAX: usize = 1024;
/// The most time the takes at wait releases may take in one frame: the frame must end within the recorder's limit, and a wait
/// past the budget keeps no release (the read after it stays named `read_after_cpu_wait`).
const WAIT_REL_MAX_NS: u64 = 4_000_000_000;

/// (Saved-frame tool.) A command processor reached a WAIT_REG_MEM on a label at the packet `at` while the frame is recorded:
/// the number of times its queue reached that packet before, in this frame's submissions, or `None` (no save is taking, or the
/// submission is not one of the frame's). The walk counts the packet's executions the same way (`RecHost::wait_packet`).
pub fn wait_reached(queue: &str, sub_index: u64, at: u64) -> Option<u32> {
    if !RECORDING.load(Ordering::Relaxed) {
        return None;
    }
    let q = queue_of(queue)?;
    let g = ST.lock();
    if !g.taking || !g.frame.iter().zip(&g.frame_idx).any(|(f, &i)| f.0 == q && i == sub_index) {
        return None;
    }
    drop(g);
    let mut acc = CPU_V.lock();
    let n = acc.reached.get_or_insert_with(Default::default).entry((q, at)).or_insert(0);
    *n += 1;
    Some(*n - 1)
}

/// (Saved-frame tool.) The wait at `at` that was reached as the `nth` of its queue (`wait_reached`) released: a take of the CPU's
/// writes is made now and kept with the packet's identity, so that what a read after the wait saw is what the CPU had written by
/// now. Never past the tail take (the frame's end): the writes after it are the frame's `cpu_write_after_frame`.
pub fn wait_released(queue: &str, at: u64, nth: u32, label: u64, reference: u64) {
    let Some(q) = queue_of(queue) else { return };
    let g = ST.lock();
    if !g.taking {
        return;
    }
    let interval = g.frame.len() as u32;
    {
        let acc = CPU_V.lock();
        if acc.takes.rel.len() >= WAIT_REL_MAX || acc.rel_ns >= WAIT_REL_MAX_NS {
            return;
        }
    }
    let t0 = Instant::now();
    let seq = cpu_take(interval, false);
    let mut acc = CPU_V.lock();
    acc.rel_ns += t0.elapsed().as_nanos() as u64;
    acc.takes.rel.push(super::native_frame::save::WaitRel { queue: q, at, nth, label, reference, interval, seq });
    drop(acc);
    drop(g);
}

/// The queue number of a command processor's name (`gpu-gfx`, `gpu-acb0x28`).
pub(super) fn queue_of(name: &str) -> Option<u32> {
    if name == "gpu-gfx" {
        return Some(super::GFX);
    }
    u32::from_str_radix(name.strip_prefix("gpu-acb0x")?, 16).ok()
}

#[cfg(test)]
pub(super) fn cpu_state_len() -> (usize, usize, usize) {
    let g = CPU_V.lock();
    (g.takes.dirty.len(), g.takes.tail.len(), g.takes.lost.len())
}

/// A title submission being queued (under its queue's lock: in queue order).
pub fn note_submitted(queue: u32, index: u64, bufs: &[(u64, u32)]) {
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
            // (Never a plain read: `guest_readable` looks at the mapping table, not at the host's hold, and a buffer the GPU wrote
            // (one a shader filled for the CP) can lie on a held page: a plain read of it would stop this thread, which holds the
            // queue's lock and `ST`, until the release thread serves it. `read_whole_unheld` reads all of it or none: a buffer on a
            // held page has no copy, as an unreadable one has none.)
            let copies = bufs
                .iter()
                .map(|&(a, n)| {
                    let mut c = vec![0u8; 4 * n as usize];
                    if super::cp::guest_readable(a, 4 * n as u64) && read_whole_unheld(a, &mut c) { c } else { Vec::new() }
                })
                .collect();
            g.frame.push((queue, bufs.to_vec(), copies));
            g.frame_idx.push(index);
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

/// The refusal of an old-core tool in a native boot (pure): `native` is `native_frame::selected()`. The old core's replay and save
/// tools hold and record the old command processor's submissions; in a native boot that core is not running, and asking whether it
/// may execute (`exec::enabled`) is itself old-core work, so this is answered before that query.
fn old_core_tool_refusal(native: bool, tool: &str) -> Option<String> {
    native.then(|| format!("the {tool} tool runs in an old-core boot (DS_NATIVE_FRAME unset)"))
}

/// Arms a replay of `iterations` iterations (see the module documentation).
pub fn start(iterations: u32, ab: Option<(String, u64, u64)>, timeline: u32) -> Result<(), String> {
    if let Some(why) = old_core_tool_refusal(super::native_frame::selected(), "replay") {
        return Err(why);
    }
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
        g.frame_idx.clear();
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
        {
            let mut g = ST.lock();
            g.frame.clear();
            g.frame_idx.clear();
        }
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

use super::native_frame::savefmt::{MapPlane, PlaneChange};

static MAP_PLANES_ARMED: AtomicBool = AtomicBool::new(false);
static MAP_PLANES: Mutex<Vec<MapPlane>> = Mutex::new(Vec::new());

pub(super) fn map_plane_capture_armed() -> bool {
    MAP_PLANES_ARMED.load(Ordering::Relaxed)
}

/// Called only where the capture's image store publishes a new plane or
/// changes its owner. No draw-time scan and no additional map-log event.
pub(super) fn note_map_plane(image: u64, aspect: ash::vk::ImageAspectFlags, start: u64, end: Option<u64>, change: PlaneChange) {
    if map_plane_capture_armed() {
        let mut planes = MAP_PLANES.lock();
        if MAP_PLANES_ARMED.load(Ordering::Relaxed) {
            let generation = crate::mem::MAP_GEN.load(Ordering::Acquire);
            planes.push(MapPlane { generation, image, aspect: aspect.as_raw(), start, end, change });
        }
    }
}

fn take_map_planes() -> Vec<MapPlane> {
    let mut planes = MAP_PLANES.lock();
    MAP_PLANES_ARMED.store(false, Ordering::Relaxed);
    std::mem::take(&mut *planes)
}

/// Arms the tool for `frames` consecutive frames from the next flip boundary. With a directory it writes an
/// NFSAVE1 save (never over an existing one); with none it only prints, per frame, what a save would hold.
/// The old core runs every frame as it does without the tool (the title is held at frame boundaries only).
pub fn start_save(dir: Option<std::path::PathBuf>, frames: u32, screen: String) -> Result<(), String> {
    use super::native_frame::savefmt::BlockStore;
    // (The native refusal comes before the old core's availability query, `exec::enabled`.)
    if let Some(why) = old_core_tool_refusal(super::native_frame::selected(), "save") {
        return Err(why);
    }
    if !super::exec::enabled() {
        return Err("GPU execution is off".into());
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
        g.frame_idx.clear();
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
            take_map_planes();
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
    /// The kernel's map table and the PRT apertures at this hold (a saved frame, not the lead frame).
    maps: Option<super::native_frame::save::FrameMaps>,
    map_planes: Vec<MapPlane>,
    /// The pages the hold's reset take of the CPU's write marks found (`cpuh-<i>.pages`: sorted 4 KiB page addresses), when the list
    /// is complete: None for the lead frame, after an earlier attempt at the hold, or when another caller's failed query lost pages.
    cpuh: Option<Vec<u64>>,
    /// The mapping table's generation when the frame ended (the title still held) and the changes since the hold
    /// (`mem::changes_since`; None: the change log no longer reached back): set with `maps`, when the frame is recorded.
    maps_end: Option<(u64, Option<(u64, Vec<crate::mem::MapChange>)>)>,
}

/// The registered resources at a hold: (handle, owner, owner name, address, size, kind, name).
type Registered = (u32, u32, String, u64, u64, u32, String);

/// A save's cap on the texels it reads back from GPU images at one hold: none. A save records the whole image (an engine that
/// holds a surface holds all of it); the cost is disk, and the device read of each image's bytes at the hold.
const GIMG_CAP: u64 = u64::MAX;

/// The GPU images read back at a hold, and the images refused with the hole name each carries: (name, base, why).
#[derive(Default)]
struct GimgRead {
    images: Vec<super::native_frame::savefmt::SavedTexels>,
    refused: Vec<(&'static str, u64, String)>,
    /// One entry a record of `images`: the `src` bits of a block-compressed record's levels (`Images::read_back_cached`).
    srcs: Vec<Option<u64>>,
    /// One entry a record of `images`: when the old core last changed its image (`Images::read_back_cached`, `plan_gimg`'s rule).
    gens: Vec<crate::gpu::images::RecGen>,
    /// The surfaces the device held as plain guest memory at the hold (`Images::guest_backed`).
    backed: Vec<(u64, u64)>,
    /// The bases where the device held GPU-written contents (`Images::device_wrote_bases`); None: not read (no images at this hold).
    wrote: Option<Vec<u64>>,
}

/// Reads guest [a, a + len) with a plain read on another thread, which waits as long as the host holds a page of it (it is served
/// when the GPU's newer words are written into it): None when it was not served within `wait`.
fn read_served(a: u64, len: usize, wait: Duration) -> Option<Vec<u8>> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("save-served-read".into())
        .spawn(move || {
            let mut v = vec![0u8; len];
            unsafe { std::ptr::copy_nonoverlapping(a as *const u8, v.as_mut_ptr(), len) };
            let _ = tx.send(v);
        })
        .ok()?;
    rx.recv_timeout(wait).ok()
}

/// Adds to the hold's copy the blocks a held page kept out of it (`FillStats::held`), read as the host serves them. A block not
/// served within the wait, and every block after it, stays out (the analysis names the ones the frame touches). Returns (blocks
/// added, blocks left out). Cost: one wait per held block at the hold, a few blocks a frame.
fn serve_held_blocks(copy: &mut super::native_frame::save::StartCopy, held: &[u64], stale: &dyn Fn(u64, u64) -> bool) -> (usize, usize) {
    use super::native_frame::{save::GuestMem, savefmt::BLOCK};
    let live = super::native_frame::save::LiveMem;
    let mut served = 0;
    for (i, &at) in held.iter().enumerate() {
        if copy.blocks.contains_key(&at) {
            continue;
        }
        let len = (live.span_end(at).unwrap_or(at + 1) - at).min(BLOCK);
        match read_served(at, len as usize, Duration::from_secs(3)) {
            Some(v) => {
                if stale(at, len) {
                    copy.home_stale.insert(at);
                }
                copy.blocks.insert(at, v);
                served += 1;
            }
            None => return (served, held.len() - i),
        }
    }
    (served, 0)
}

/// Lays the bytes of the video-memory homes' GPU-written parts over the guest bytes of the copy's blocks that are marked stale
/// (`StartCopy::home_stale`): the title is held and the queues are idle, so a home holds the memory's contents at the hold where
/// guest memory still has the bytes from before the GPU wrote them. A block whose home bytes cannot be read stays marked.
/// Returns (blocks made current, blocks left stale). Cost: one device read of each stale part, at the hold only.
fn make_homes_current(copy: &mut super::native_frame::save::StartCopy) -> (usize, usize) {
    let marked: Vec<u64> = copy.home_stale.iter().copied().collect();
    let (mut fixed, mut left) = (0, 0);
    for addr in marked {
        let Some(len) = copy.blocks.get(&addr).map(|b| b.len() as u64) else { continue };
        let parts = super::homes::stale_parts(addr, len, false);
        let mut ok = true;
        for (a, n, hb, off) in parts {
            // (`stale_parts` clips to the block's range.)
            let (a, n) = (a.max(addr), n.min(addr + len - a.max(addr)));
            match crate::gpu::images::with(|im| im.read_buffer(hb.buf, off, n)) {
                Some(bytes) if bytes.len() as u64 == n => {
                    if let Some(b) = copy.blocks.get_mut(&addr) {
                        b[(a - addr) as usize..][..n as usize].copy_from_slice(&bytes);
                    }
                }
                _ => ok = false,
            }
        }
        if ok {
            copy.home_stale.remove(&addr);
            fixed += 1;
        } else {
            left += 1;
        }
    }
    (fixed, left)
}

/// Reads back every GPU-written image of the old core's cache (the title is held and the queues are idle): the device memory a
/// native engine would hold at this hold, colour images, depth planes and stencil planes (`Images::read_back_cached`). Once a
/// frame, at its hold; the frame's names (`plan_gimg`) say which of them its save keeps. Cost: one read of each image's
/// bytes, while the title is held; nothing in the frame path.
fn read_gpu_images() -> GimgRead {
    let t0 = Instant::now();
    let (images, refused, srcs, gens) = crate::gpu::images::with(|im| im.read_back_cached(GIMG_CAP));
    let backed = crate::gpu::images::with(|im| im.guest_backed());
    let wrote = Some(crate::gpu::images::with(|im| im.device_wrote_bases()));
    let out = GimgRead { images, refused, srcs, gens, backed, wrote };
    let bytes: u64 = out.images.iter().map(|i| i.data.len() as u64).sum();
    crate::info!("save: gpu images: {} read ({:.1} MiB), {} refused; {:.1} s", out.images.len(), bytes as f64 / (1 << 20) as f64, out.refused.len(), t0.elapsed().as_secs_f64());
    for (name, base, why) in &out.refused {
        crate::info!("save:   gpu image {base:#x} refused {name}: {why}");
    }
    out
}

/// The meta kinds that name a GPU image's contents at a base the frame reads or draws to.
fn image_kind(name: &str) -> bool {
    matches!(name, "gpu_image_contents" | "target_contents" | "target_depth" | "target_stencil")
}

/// What a frame's images come to: `keep`, the indices of the images read at its hold that the frame names (written to
/// `gimg-<i>.bin`); `holes`, the frame's holes that stay holes; `gpu`, the names the images now cover (not holes: the device
/// holds them and the file has the texels); `extra`, the holes of the images the frame names that the read could not give;
/// `notes`, why each of those is named (the levels a record lacks, the records the base does hold).
///
/// A name of GPU contents at a base is covered when an image read at the hold lies at that base (a depth target's `target_depth`
/// and a stencil `target_stencil`: the depth plane `R32_SFLOAT`/`R16_UNORM`, the stencil plane `R8_UINT`). A texture's
/// `gpu_image_contents` is covered only by a record of the reading T#'s own spec: the T#'s `VkFormat`, width and height, at least
/// its layers (an array reader of fewer layers takes the first of a longer record) and at least `last_level + 1` levels (the image
/// record rule). A base the T#s name that holds records of other shapes is `gpu_image_spec_not_held`, one whose record lacks levels
/// is `gpu_image_levels_not_saved`, nothing at the base `gpu_image_not_captured` (or the read's own refusal there). A target's DCC
/// or HTILE name is covered when its image is: the old core's image is plain, the metadata plane is no state of it, and a reader
/// that makes the image from its texels needs no metadata (`images::NativeImages::target`, `dcc_saved`).
///
/// An exact colour upload with a single known device plane owner is redundant even for a named shape.
/// For several shapes (`replaced_records`), a record of a shape no reader (a T# of the
/// frame) or target of the frame asks for is not saved when GPU work wrote the same memory through another shape after the old core
/// last changed that record; `dropped` holds those records (indices into the read's images) and `notes` names each (`RECORD_REPLACED`).
#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct GimgPlan {
    /// Subset of dropped records that must never be registered as sources of frame-zero references.
    duplicate_uploads: std::collections::BTreeSet<usize>,
    pub dropped: Vec<usize>,
    pub keep: Vec<usize>,
    pub holes: Vec<(String, u64)>,
    pub gpu: Vec<(String, u64)>,
    pub extra: Vec<(String, u64)>,
    pub notes: Vec<(String, u64, String)>,
}

/// A record's shape: (base, `VkFormat`, width, height, layers, depth, levels).
pub(super) type RecSpec = (u64, i32, u32, u32, u32, u32, u32);

pub(super) fn rec_spec(t: &super::native_frame::savefmt::SavedTexels) -> RecSpec {
    (t.base, t.vkformat, t.width, t.height, t.layers, t.depth, t.levels)
}

/// The note name of a record the save writer does not save (`replaced_records`).
pub(super) const RECORD_REPLACED: &str = "gpu_image_record_replaced";
/// The note name of a record the writer keeps because GPU work wrote the same memory through another shape and the old core's
/// record does not say whether that write came after the record: no stamp for the write, or the two in one frame with no order
/// that separates them (`replaced_records`).
pub(super) const RECORD_ORDER_UNKNOWN: &str = "gpu_image_record_order_unknown";
/// The note name of a record the writer keeps because a later write through another shape is known but its bytes are not known to
/// contain the record's (`RecGen::span` of either is not known).
pub(super) const RECORD_COVER_UNKNOWN: &str = "gpu_image_record_cover_unknown";

/// Whether a write came after a record's last change, as the old core's stamps say (`replaced_records`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WriteAfter {
    /// A later frame, or the same frame and a later command of the same lane.
    Yes,
    /// An earlier frame, or the same frame and an earlier command of the same lane: the record is the newer.
    No,
    /// No stamp for the write, or one frame and no order that separates the two.
    Unknown,
}

fn write_after(rec: &super::images::RecGen, w: &super::images::RecGen) -> WriteAfter {
    use super::images::order_lane;
    if w.wrote == 0 {
        WriteAfter::Unknown
    } else if w.wrote > rec.last {
        WriteAfter::Yes
    } else if w.wrote < rec.last {
        WriteAfter::No
    } else if rec.made == w.wrote && rec.made_ord != 0 && w.wrote_ord != 0 && order_lane(rec.made_ord) == order_lane(w.wrote_ord) {
        // (One frame: both changed in it, and the old core noted each command's place in the stream of one lane.)
        if w.wrote_ord > rec.made_ord { WriteAfter::Yes } else { WriteAfter::No }
    } else {
        WriteAfter::Unknown
    }
}

/// Whether a write through one shape wrote the bytes of a record at the same base: both guest spans are known (`RecGen::span`, from
/// the T# that described the image exactly) and the writer's holds the record's (base to base plus size). `None`: not known.
fn write_covers(rec: &super::images::RecGen, w: &super::images::RecGen) -> Option<bool> {
    (rec.span != 0 && w.span != 0).then_some(w.span >= rec.span)
}

/// Whether a record of a T#'s own spec (`VkFormat`, width and height, at least its layers; a volume of its slices) is the image the
/// T# reads: the image record rule, without the levels.
fn rec_fits_key(r: &RecSpec, key: &super::images::ImageKey) -> bool {
    r.1 == key.format.as_raw() && (r.2, r.3) == (key.width, key.height) && if key.ty3d { r.5 == key.layers && r.4 == 1 } else { r.4 >= key.layers && r.5 <= 1 }
}

/// The shape of the memory a record holds, as the engine tells shapes apart (`native_frame::images::Family`: format, size, volume
/// depth, levels; the layers of an array are one shape). A record does not carry the swizzle mode.
fn rec_shape(r: &RecSpec) -> (i32, u32, u32, u32, u32) {
    (r.1, r.2, r.3, r.5.max(1), r.6)
}

fn rec_text(t: &super::native_frame::savefmt::SavedTexels) -> String {
    format!("{}:{}x{}x{} l{} {} bytes", t.vkformat, t.width, t.height, t.layers.max(t.depth), t.levels, t.data.len())
}

/// The writer rule for a base that holds records of several shapes: the records of the read (`images`, with the old core's own
/// generations `gens`, one a record) that the save does not keep, and the note for each: (index, base, text).
///
/// A record is asked for when a T# of the frame reads its shape (`rec_fits_key`) or a target of the frame at the base is of its plane
/// (`holes`: `target_contents` any, `target_depth` a depth plane, `target_stencil` the stencil plane; a target's hole carries no
/// shape). With no T# at the base only duplicate uploads can be removed. A record that is not asked for is not saved
/// when another record at the base of another shape (`rec_shape`: the engine's `Family` test, `reshape_of`) was written by GPU
/// work (a draw or a storage binding: `RecGen::wrote`) in a later frame than anything the old core noted of the record (`RecGen::last`:
/// made, uploaded, written, used), the writer's texels cover the record's, and the record holds no block-view parts: the memory
/// holds the writer's bytes, the record is the old core's stale image. Frames order the two; the same frame, or no known write,
/// proves nothing and the record stays. No byte of a record is looked at. Cost: once a saved frame, at its analysis, a pass over the
/// records at the named bases.
///
/// Order within a frame (`write_after`): the old core stamps each change of an image with its frame and the command's order
/// (`images::order_next`: one lane is one recording thread on one queue); a write of the record's own last frame comes after it when
/// both orders are of one lane and the write's is the later. "Covers" is by guest bytes (`write_covers`: the writer's span holds
/// the record's), not by the length of the saved data. What the stamps cannot settle is kept and named, never silently: a write with
/// no stamp, or one the order does not separate from the record (`RECORD_ORDER_UNKNOWN`), and a later write whose bytes are not
/// known to hold the record's (`RECORD_COVER_UNKNOWN`).
#[derive(Default)]
struct Replaced {
    dropped: std::collections::BTreeMap<usize, (u64, String)>,
    kept: Vec<(&'static str, u64, String)>,
    duplicate_uploads: std::collections::BTreeSet<usize>,
}

/// One device plane may share its entire saved spec with an upload that was never GPU-owned.
/// The colour format alone cannot identify a plane. Keep all contenders if any ownership is
/// unknown, partial or contested. A use stamp on the upload is not a write.
fn plane_for_upload(r: usize, at: &[usize], images: &[super::native_frame::savefmt::SavedTexels], gens: &[super::images::RecGen]) -> Option<usize> {
    use ash::vk::{Format, ImageAspectFlags as Aspect};
    let upload = |g: &super::images::RecGen| g.aspect == Aspect::COLOR && !g.gpu_written && !g.parts && g.wrote == 0;
    if !upload(gens.get(r)?) {
        return None;
    }
    let spec = rec_spec(&images[r]);
    let aspect = match Format::from_raw(spec.1) {
        Format::R32_SFLOAT | Format::R16_UNORM => Aspect::DEPTH,
        Format::R8_UINT => Aspect::STENCIL,
        _ => return None,
    };
    let mut owner = None;
    for &w in at {
        if rec_spec(&images[w]) != spec {
            continue;
        }
        let g = gens.get(w)?;
        if upload(g) {
            continue;
        }
        if owner.is_some() || g.aspect != aspect || !g.gpu_written || g.parts || g.wrote == 0
            || images[w].data.is_empty() || images[w].data.len() != images[r].data.len()
        {
            return None;
        }
        owner = Some(w);
    }
    owner
}

fn replaced_records(holes: &[(String, u64)], meta_bases: &[(u64, u64)], textures: &[super::desc::Tsharp], images: &[super::native_frame::savefmt::SavedTexels], gens: &[super::images::RecGen], by_base: &std::collections::HashMap<u64, Vec<usize>>) -> Replaced {
    use std::collections::HashMap;
    let (r32, r16, r8) = (ash::vk::Format::R32_SFLOAT.as_raw(), ash::vk::Format::R16_UNORM.as_raw(), ash::vk::Format::R8_UINT.as_raw());
    let mut kinds: HashMap<u64, Vec<&str>> = HashMap::new();
    for (name, a) in holes {
        if image_kind(name) && *a != 0 {
            kinds.entry(*a).or_default().push(name.as_str());
        } else if matches!(name.as_str(), "target_htile" | "target_dcc") {
            if let Some(base) = meta_bases.iter().find(|m| m.0 == *a).map(|m| m.1) {
                kinds.entry(base).or_default().push(if name == "target_htile" { "target_depth" } else { "target_contents" });
            }
        }
    }
    let mut out = Replaced::default();
    // Include unnamed bases. A later frame can be the first to name an image held at frame zero.
    for (&base, at) in by_base.iter().filter(|(_, at)| at.len() > 1) {
        for &r in at {
            if let Some(w) = plane_for_upload(r, at, images, gens) {
                out.duplicate_uploads.insert(r);
                out.dropped.insert(r, (base, format!("{} colour upload replaced by GPU {:?} readback {}", rec_text(&images[r]), gens[w].aspect, rec_text(&images[w]))));
            }
        }
    }
    for (base, ks) in &kinds {
        let Some(at) = by_base.get(base).filter(|v| v.len() > 1) else { continue };
        let keys: Vec<super::images::ImageKey> = textures.iter().filter(|t| t.base == *base).filter_map(super::images::Images::key_of).collect();
        if keys.is_empty() {
            continue;
        }
        for &r in at {
            if out.duplicate_uploads.contains(&r) {
                continue;
            }
            let (rec, rs) = (&images[r], rec_spec(&images[r]));
            let asked = keys.iter().any(|key| rec_fits_key(&rs, key))
                || ks.iter().any(|k| match *k {
                    "target_contents" => true,
                    "target_depth" => rec.vkformat == r32 || rec.vkformat == r16,
                    "target_stencil" => rec.vkformat == r8,
                    _ => false,
                });
            let Some(gr) = gens.get(r).filter(|_| !asked) else { continue };
            if gr.parts {
                continue;
            }
            // (The writers: GPU-written records of another shape at the base. Newest first by frame and command order.)
            let mut ws: Vec<(usize, WriteAfter)> = at.iter().copied().filter(|&w| w != r && rec_shape(&rec_spec(&images[w])) != rec_shape(&rs)).filter_map(|w| gens.get(w).filter(|g| g.gpu_written).map(|g| (w, write_after(gr, g)))).collect();
            ws.sort_by_key(|(w, _)| std::cmp::Reverse((gens[*w].wrote, gens[*w].wrote_ord)));
            let mut cover_unknown = None;
            let mut dropped_by = None;
            for (w, _) in ws.iter().filter(|(_, a)| *a == WriteAfter::Yes) {
                match write_covers(gr, &gens[*w]) {
                    Some(true) => {
                        dropped_by = Some(*w);
                        break;
                    }
                    Some(false) => {}
                    None => cover_unknown = cover_unknown.or(Some(*w)),
                }
            }
            if let Some(w) = dropped_by {
                out.dropped.insert(r, (*base, format!("{} not saved: replaced by the later write of {}", rec_text(rec), rec_text(&images[w]))));
            } else if let Some((w, _)) = ws.iter().find(|(_, a)| *a == WriteAfter::Unknown) {
                let g = &gens[*w];
                let why = if g.wrote == 0 { "the write has no stamp" } else { "no command order separates the write from the record in their frame" };
                out.kept.push((RECORD_ORDER_UNKNOWN, *base, format!("{} kept: {why} ({})", rec_text(rec), rec_text(&images[*w]))));
            } else if let Some(w) = cover_unknown {
                out.kept.push((RECORD_COVER_UNKNOWN, *base, format!("{} kept: the later write of {} is not known to hold its bytes", rec_text(rec), rec_text(&images[w]))));
            }
        }
    }
    out
}

/// Whether the records at a T#'s base give it its image: Ok, or the hole name and note.
fn tsharp_covered(tex: &super::desc::Tsharp, recs: &[RecSpec]) -> Result<(), (&'static str, String)> {
    let Some(key) = super::images::Images::key_of(tex) else {
        return Err(("gpu_image_spec_not_held", format!("the T# format {} has no VkFormat", tex.format)));
    };
    let want = key.format.as_raw();
    let held = || recs.iter().map(|r| format!("{}:{}x{}x{}x{}l{}", r.1, r.2, r.3, r.4.max(r.5), r.4, r.6)).collect::<Vec<_>>().join(" ");
    let same: Vec<&RecSpec> = recs.iter().filter(|r| r.1 == want && rec_fits_key(r, &key)).collect();
    if recs.is_empty() {
        return Err(("gpu_image_not_captured", "no record at the base".to_string()));
    }
    if same.is_empty() {
        return Err(("gpu_image_spec_not_held", format!("the T# reads {want}:{}x{}x{} and the base holds {}", key.width, key.height, key.layers, held())));
    }
    let need = tex.last_level + 1;
    if same.iter().any(|r| r.6 >= need) {
        return Ok(());
    }
    let have = same.iter().map(|r| r.6).max().unwrap_or(0);
    Err(("gpu_image_levels_not_saved", format!("levels {have}..={} of the T# ({}:{}x{}x{}) are not in the record ({have} levels)", need - 1, want, key.width, key.height, key.layers)))
}

pub(super) fn plan_gimg(holes: &[(String, u64)], meta_bases: &[(u64, u64)], textures: &[super::desc::Tsharp], images: &[super::native_frame::savefmt::SavedTexels], gens: &[super::images::RecGen], also: &[RecSpec], refused: &[(&'static str, u64, String)]) -> GimgPlan {
    use std::collections::{BTreeSet, HashMap};
    let r32 = ash::vk::Format::R32_SFLOAT.as_raw();
    let r16 = ash::vk::Format::R16_UNORM.as_raw();
    let r8 = ash::vk::Format::R8_UINT.as_raw();
    let mut by_base: HashMap<u64, Vec<usize>> = HashMap::new();
    for (k, t) in images.iter().enumerate() {
        by_base.entry(t.base).or_default().push(k);
    }
    // (`also`: the images of the save's first frame, which its `gimg-0.bin` holds: a base the device held then is covered too.)
    let recs_at = |base: u64| -> Vec<RecSpec> { by_base.get(&base).into_iter().flatten().map(|&k| rec_spec(&images[k])).chain(also.iter().copied().filter(|r| r.0 == base)).collect() };
    let at = |base: u64, want: &dyn Fn(i32) -> bool| recs_at(base).iter().any(|r| want(r.1));
    let replaced = replaced_records(holes, meta_bases, textures, images, gens, &by_base);
    let mut notes_for: HashMap<u64, (&'static str, String)> = HashMap::new();
    let mut covered = |name: &str, base: u64| -> bool {
        base != 0
            && match name {
                "target_depth" => at(base, &|f| f == r32 || f == r16),
                "target_stencil" => at(base, &|f| f == r8),
                "gpu_image_contents" => {
                    let recs = recs_at(base);
                    let texs: Vec<&super::desc::Tsharp> = textures.iter().filter(|t| t.base == base).collect();
                    if texs.is_empty() {
                        !recs.is_empty()
                    } else {
                        match texs.iter().map(|t| tsharp_covered(t, &recs)).find_map(|r| r.err()) {
                            None => true,
                            Some(why) => {
                                notes_for.entry(base).or_insert(why);
                                false
                            }
                        }
                    }
                }
                _ => at(base, &|_| true),
            }
    };
    let mut plan = GimgPlan::default();
    let mut keep: BTreeSet<usize> = BTreeSet::new();
    let mut uncovered: BTreeSet<u64> = BTreeSet::new();
    for (name, a) in holes {
        if image_kind(name) {
            if covered(name, *a) {
                plan.gpu.push((name.clone(), *a));
                keep.extend(by_base.get(a).into_iter().flatten().copied().filter(|k| !replaced.dropped.contains_key(k)));
            } else {
                plan.holes.push((name.clone(), *a));
                if *a != 0 {
                    uncovered.insert(*a);
                }
            }
        } else if matches!(name.as_str(), "target_htile" | "target_dcc") {
            match meta_bases.iter().find(|m| m.0 == *a).map(|m| m.1) {
                Some(base) if covered(if name == "target_htile" { "target_depth" } else { "target_contents" }, base) => plan.gpu.push((name.clone(), *a)),
                _ => plan.holes.push((name.clone(), *a)),
            }
        } else {
            plan.holes.push((name.clone(), *a));
        }
    }
    let mut seen = BTreeSet::new();
    for base in uncovered {
        // (The read's own refusal at the base first: a format or size it could not read; else the reader's own shape.)
        let (n, why) = match refused.iter().find(|r| r.1 == base) {
            Some(r) => (r.0, r.2.clone()),
            None => notes_for.get(&base).cloned().unwrap_or(("gpu_image_not_captured", "no record at the base".to_string())),
        };
        if seen.insert((n, base)) {
            plan.extra.push((n.to_string(), base));
            plan.notes.push((n.to_string(), base, why));
        }
    }
    plan.keep = keep.into_iter().collect();
    plan.duplicate_uploads = replaced.duplicate_uploads;
    for (k, (base, why)) in replaced.dropped {
        plan.dropped.push(k);
        plan.notes.push((RECORD_REPLACED.to_string(), base, why));
    }
    plan.notes.extend(replaced.kept.into_iter().map(|(n, base, why)| (n.to_string(), base, why)));
    plan
}

/// Keep indices aligned with the read and its source bits. Registering an obsolete upload
/// would let a later byte match put it back alongside the plane in frame zero via needed0.
fn first_image_ids(images: &[super::native_frame::savefmt::SavedTexels], plan: &GimgPlan) -> Vec<Option<super::native_frame::savefmt::GimgIdentity>> {
    images.iter().enumerate().map(|(k, t)| (!plan.duplicate_uploads.contains(&k)).then(|| super::native_frame::savefmt::gimg_identity(t))).collect()
}

/// One frame recorded for the save: from a held submission after a flip (the first frame waits for it; later frames
/// start at the previous frame's end hold, where the queues are idle) up to the next one, with the queues idle again.
/// The title runs the frame as usual meanwhile. `shot`: where the old core's picture of the frame goes. `cand`: the
/// blocks earlier frames touched, copied at the hold with the registers (`FrameStart`), just before the title is
/// released: a submission noted late at the hold (`State::late`) drops the attempt, as a queue that does not go idle
/// does.
///
/// `images`: the GPU images are read back at this hold (every saved frame of a save, not the lead frame). `resources`: the
/// registered resources are taken at it (the first saved frame).
fn record_save_frame(first: bool, shot: Option<&std::path::Path>, cand: &std::collections::BTreeMap<u64, u32>, gpu_cand: &std::collections::BTreeMap<u64, u32>, images: bool, resources: bool) -> Option<FrameStart> {
    use super::native_frame::save;
    let mut at_end = !first;
    // The pages the CPU's marks held at the hold, as the reset takes found them: the notes of other callers' takes `save_ww_arm_noted`
    // would drop, and the take's pages. Complete only if this is the first attempt that took (an attempt that fails after its take
    // leaves the pages of its own interval in a discarded accumulator) and no query was lost.
    let mut hold_pages: Vec<u64> = Vec::new();
    let mut hold_complete = true;
    let mut took = false;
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
        g.frame_idx.clear();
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
        hold_complete &= !took;
        took = true;
        hold_complete &= crate::mem::save_ww_arm_noted(true, Some(&mut hold_pages));
        if crate::mem::save_take(&mut hold_pages).is_none() {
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
            // (Then the blocks earlier frames' GPU work wrote into guest memory that no frame read: the copy's cap never drops a block
            // a frame read for one of these.)
            {
                let held: u64 = copy.blocks.values().map(|b| b.len() as u64).sum();
                let extra: std::collections::BTreeMap<u64, u32> = gpu_cand.iter().filter(|(a, _)| !copy.blocks.contains_key(*a)).map(|(a, l)| (*a, *l)).collect();
                let more = save::copy_blocks(&extra, &live, SNAPSHOT_MAX_BYTES.saturating_sub(held), &stale);
                copy.blocks.extend(more.blocks);
                copy.home_stale.extend(more.home_stale);
            }
            let earlier = copy.blocks.len();
            // A saved frame reads blocks no earlier frame touched, and the CPU may write one of their pages after the read: the
            // hold's bytes are then the only source of what the read saw (`cpu_start_not_saved`). So every block of the memory
            // the CPU's writes are watched in is copied (the lead frame's analysis is not written: it needs no more).
            if !first {
                let fill = save::fill_blocks(&mut copy, &crate::mem::save_copy_runs(), &live, SNAPSHOT_FILL_MAX_BYTES, &stale);
                // The blocks a held page keeps out are read as the host serves them (the title is held and the queues are idle: the
                // page's contents are the GPU's newer words, which the host writes into it): the frame's start there.
                let (served, unserved) = serve_held_blocks(&mut copy, &fill.held, &stale);
                if served + unserved > 0 {
                    crate::info!("save: hold copy: {served} blocks with held pages read as the host served them, {unserved} left out");
                }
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
            // The blocks where a video-memory home holds GPU results guest memory lacks: the home's bytes are the memory's contents
            // at this hold (the queues are idle, the home is the newest), read from the device over the guest bytes.
            let (fixed, left) = make_homes_current(&mut copy);
            if fixed + left > 0 {
                crate::info!("save: hold copy: {fixed} blocks with GPU results held in video-memory homes made current from the homes, {left} left stale");
            }
            let copy = Arc::new(copy);
            // (Beside the blocks: the queues are idle and the title is held, so the images hold the frame's start.)
            let gimg = if images { read_gpu_images() } else { GimgRead::default() };
            let resources = if resources { crate::hle::libs::agcdriver::resources_snapshot() } else { Vec::new() };
            // (The kernel's own map table, once per saved frame: one walk under the MEM lock; the hold copy above is of the same instant.)
            let maps = images.then(|| {
                let t = Instant::now();
                let (generation, recs) = crate::mem::map_snapshot();
                let prt = crate::hle::kernel::ps5::prt_apertures();
                crate::info!("save: maps: {} records at generation {generation}, {} apertures set; {:.1} ms", recs.len(), prt.iter().filter(|p| p.1 != 0).count(), t.elapsed().as_secs_f64() * 1e3);
                save::FrameMaps { generation, recs, prt }
            });
            // (Kept for a saved frame only; sorted and distinct: a few thousand pages, microseconds.)
            let cpuh = (images && hold_complete).then(|| super::native_frame::savefmt::normalise_pages(&hold_pages));
            let map_planes = maps.as_ref().map_or_else(Vec::new, |maps| {
                take_map_planes();
                let planes = crate::gpu::images::with(|im| im.save_map_planes(maps.generation));
                MAP_PLANES_ARMED.store(true, Ordering::Release);
                planes
            });
            FrameStart { regs, copy, gimg, resources, maps, map_planes, cpuh, maps_end: None }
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
        let plane_changes = take_map_planes();
        if quiet {
            let mut start = start;
            start.map_planes.extend(plane_changes);
            // (The frame's end, the title still held: what the mapping table did since the hold.)
            if let Some(m) = &start.maps {
                start.maps_end = Some((crate::mem::MAP_GEN.load(Ordering::SeqCst), crate::mem::map_changes_since(m.generation)));
            }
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
    // The blocks the frames' GPU work wrote into guest memory (copied after `cand`'s).
    let mut gpu_cand: std::collections::BTreeMap<u64, u32> = std::collections::BTreeMap::new();
    let mut done = 0;
    // The images read at the hold that starts saved frame 0 (the session's start state), and every base any frame names as GPU
    // contents: `gimg-0.bin` is written once all frames are known, with the first for the second (a reader starts a session from
    // frame 0's file alone, and a surface a later frame first reads was held by the device then).
    let mut first_read: Option<Vec<super::native_frame::savefmt::SavedTexels>> = None;
    let mut first_bases: Vec<RecSpec> = Vec::new();
    // Dropped records do not cover later names. A later byte reference can retain a replaced shape in
    // `gimg-0.bin` via `needed0`. Duplicate uploads are excluded from the reference index entirely.
    let mut first_dropped: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    let mut first_srcs: Vec<Option<u64>> = Vec::new();
    let mut named_bases: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
    // Where each image stored so far lies (`savefmt::gimg_identity`: base, format, size, levels and the bytes' fnv): the frame whose
    // file holds it and the offset (`u64::MAX` for the first frame's file, written last). A frame stores an image only when no
    // frame stored these bytes before it, so a save stays small: the frame's record then says where they are (`GimgRec::from`).
    let mut stored: std::collections::HashMap<savefmt::GimgIdentity, (u32, u64)> = std::collections::HashMap::new();
    // The identities of the first frame's images that a later frame refers to (its file must hold them), and the first frame's
    // images' identities in read order.
    let mut needed0: std::collections::HashSet<savefmt::GimgIdentity> = std::collections::HashSet::new();
    let mut first_ids: Vec<Option<savefmt::GimgIdentity>> = Vec::new();
    // Step 0 is the lead frame; step k + 1 is saved frame k.
    for step in 0..=frames as usize {
        let lead = step == 0;
        let i = step.saturating_sub(1);
        let shot = if lead { None } else { target.as_ref().map(|(d, _)| d.join(format!("picture-{i}.png"))) };
        let Some(start) = record_save_frame(lead, shot.as_deref(), &cand, &gpu_cand, !lead && target.is_some(), step == 1 && target.is_some()) else { break };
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
        let cpu_note = format!("{} page runs ({:.1} MiB) kept over {} takes and {} wait releases, {} pages tail, {:.1} ms in takes", cpu.dirty.len(), cpu_mib, subs.len() + 1, cpu.rel.len(), cpu.tail.len(), cpu_take_ms);
        let (mut gimg, resources, frame_maps, maps_end, map_planes, cpuh) =
            (start.gimg, start.resources, start.maps, start.maps_end, start.map_planes, start.cpuh);
        let input = save::FrameInput { subs, fetched, before, unrestored, refetched_changed, regs: start.regs, start_copy: Some(start.copy), gpu_writes, gpu_before, cp_known, cpu: Some(Arc::new(cpu)), backed: std::mem::take(&mut gimg.backed), wrote: gimg.wrote.take() };
        let t0 = Instant::now();
        let mut a = save::analyse(&input, Arc::new(save::LiveMem), save::live_gpu_image(), save::live_display());
        let took = t0.elapsed();
        for b in &a.blocks {
            cand.insert(b.0, b.1);
        }
        // The blocks the frame's GPU work wrote into guest memory are candidates too: the next frame's GPU work writes the same
        // buffers again, and a block outside the hold's copy that GPU work writes has no bytes before it (`gpu_write_not_undone`).
        {
            use super::native_frame::{save::GuestMem, savefmt::BLOCK};
            let live = save::LiveMem;
            for &(addr, n) in &input.gpu_writes {
                let (first, last) = (addr / BLOCK, addr.saturating_add(n.max(1) - 1) / BLOCK);
                for b in first..=last.min(first + 4096) {
                    let at = b * BLOCK;
                    if cand.contains_key(&at) || gpu_cand.contains_key(&at) || !live.mapped(at, 1) {
                        continue;
                    }
                    let end = live.span_end(at).unwrap_or(at + 1);
                    gpu_cand.insert(at, (end - at).min(BLOCK) as u32);
                }
            }
        }
        if lead {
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
                // The GPU images read at this frame's hold (`read_gpu_images`): the frame keeps those it names (`plan_gimg`); what it
                // names that no image covers stays a hole with the read's own refusal name.
                let plan = plan_gimg(&a.holes, &a.meta_bases, &a.gpu_textures, &gimg.images, &gimg.gens, &first_bases, &gimg.refused);
                for (n, ad) in &a.holes {
                    if *ad != 0 && (image_kind(n) || matches!(n.as_str(), "target_htile" | "target_dcc")) {
                        match a.meta_bases.iter().find(|m| m.0 == *ad) {
                            Some(m) => named_bases.insert(m.1),
                            None => named_bases.insert(*ad),
                        };
                    }
                }
                if step == 1 {
                    log_target_registrations(&a.holes, &resources);
                    match write_resources(dir, &resources) {
                        Ok(()) => {}
                        Err(e) => crate::warn!("save: resources.txt not written: {e}"),
                    }
                }
                // (Frame 0's file is written at the end of the run, with the images every frame names: `first_read`. Its images are
                // identified now, for the frames that find the same bytes at their own hold.)
                if step == 1 {
                    first_ids = first_image_ids(&gimg.images, &plan);
                    for id in first_ids.iter().flatten() {
                        stored.entry(*id).or_insert((0, u64::MAX));
                    }
                }
                let kept: Vec<_> = plan.keep.iter().map(|&k| gimg.images[k].clone()).collect();
                let gimg_meta = if kept.is_empty() || step == 1 {
                    None
                } else {
                    let ids: Vec<savefmt::GimgIdentity> = plan.keep.iter().map(|&k| savefmt::gimg_identity(&gimg.images[k])).collect();
                    let refs: Vec<Option<(u32, u64)>> = ids.iter().map(|id| stored.get(id).copied()).collect();
                    for (id, r) in ids.iter().zip(&refs) {
                        if matches!(r, Some((0, _))) {
                            needed0.insert(*id);
                        }
                    }
                    let kept_srcs: Vec<Option<u64>> = plan.keep.iter().map(|&k| gimg.srcs.get(k).copied().flatten()).collect();
                    match savefmt::write_gimg_full(dir, i, &kept, &refs, &kept_srcs) {
                        Ok(m) => {
                            for r in m.recs.iter().filter(|r| r.from.is_none()) {
                                stored.insert(r.identity(), (i as u32, r.offset));
                            }
                            let shared = m.recs.iter().filter(|r| r.from.is_some()).count();
                            crate::info!(
                                "save: frame {i}: {} of {} gpu images kept ({} stored here, {:.1} MiB; {shared} the same bytes as an earlier frame's), {} names covered, {} holes remain, {} refused",
                                kept.len(),
                                gimg.images.len(),
                                kept.len() - shared,
                                m.bytes as f64 / (1 << 20) as f64,
                                plan.gpu.len(),
                                plan.holes.len(),
                                plan.extra.len()
                            );
                            Some(m)
                        }
                        Err(e) => {
                            crate::warn!("save: frame {i}: gimg-{i}.bin not written: {e}");
                            break;
                        }
                    }
                };
                if step == 1 {
                    first_dropped = plan.dropped.iter().copied().collect();
                    first_bases = gimg.images.iter().enumerate().filter(|(k, _)| !first_dropped.contains(k)).map(|(_, t)| rec_spec(t)).collect();
                    first_srcs = std::mem::take(&mut gimg.srcs);
                    first_read = Some(std::mem::take(&mut gimg.images));
                }
                extra.extend(plan.extra.iter().cloned());
                a.holes = plan.holes.clone();
                let gpu_named = plan.gpu.clone();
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
                // The kernel's map table beside the frame: the class of each block, the apertures, and the mapping changes between the
                // hold and the frame's end (`record_save_frame`).
                let maps_written = match &frame_maps {
                    Some(m) => {
                        let t = Instant::now();
                        let blocks: Vec<(u64, u32)> = a.blocks.iter().map(|b| (b.0, b.1)).collect();
                        let (now, changes) = maps_end.unwrap_or((m.generation, None));
                        match save::write_maps(dir, i, &blocks, m, changes, now) {
                            Ok(w) => {
                                crate::info!(
                                    "save: frame {i}: maps: {} records, {} blocks classed ({} with no mapping, {} mixed), {} mapping changes since the hold{}; {:.1} ms",
                                    w.maps.records,
                                    blocks.len(),
                                    w.unmapped,
                                    w.mixed,
                                    w.mapchg.len(),
                                    if w.maps.changes_known { "" } else { " (change log too short: not known)" },
                                    t.elapsed().as_secs_f64() * 1e3
                                );
                                Some(w)
                            }
                            Err(e) => {
                                crate::warn!("save: frame {i}: maps-{i}.bin or cls-{i}.bin not written: {e}");
                                break;
                            }
                        }
                    }
                    None => None,
                };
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
                // The pages the hold's reset take found (before the frame) and the ranges the frame's GPU work declared it writes: two
                // small files, one write each (a few thousand pages, a few ranges).
                let t_hold = Instant::now();
                let cpuh_meta = match &cpuh {
                    Some(p) => match super::native_frame::savefmt::write_cpuh_pages(dir, i, p) {
                        Ok(()) => Some(p.len() as u64),
                        Err(e) => {
                            crate::warn!("save: frame {i}: cpuh-{i}.pages not written: {e}");
                            break;
                        }
                    },
                    None => {
                        crate::warn!("save: frame {i}: no cpuh-{i}.pages: the hold's list is not complete (an earlier attempt at the hold, or a lost query)");
                        None
                    }
                };
                let gpuw = savefmt::merge_ranges(&input.gpu_writes);
                if let Err(e) = savefmt::write_gpuw_ranges(dir, i, &gpuw) {
                    crate::warn!("save: frame {i}: gpuw-{i}.ranges not written: {e}");
                    break;
                }
                crate::info!("save: frame {i}: {} hold pages, {} gpu write ranges; {:.1} ms", cpuh_meta.map_or_else(|| "no".to_string(), |n| n.to_string()), gpuw.len(), t_hold.elapsed().as_secs_f64() * 1e3);
                let mut fm = save::frame_meta(&a, flip, &extra);
                fm.cpuw = Some((cpuw.len() as u64, failed_takes));
                fm.cpuh = cpuh_meta;
                fm.gpuw = Some((gpuw.len() as u64, gpuw.iter().map(|r| r.1 - r.0).fold(0u64, |a, b| a.saturating_add(b))));
                fm.gimg = gimg_meta;
                fm.gpu = gpu_named;
                fm.notes = plan.notes.clone();
                if let Some(w) = maps_written {
                    fm.maps = Some(w.maps);
                    fm.prt = w.prt;
                    fm.mapchg = w.mapchg;
                    fm.map_planes = map_planes;
                }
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
    // Frame 0's texels, now that every frame's names are known: the images the device held at the session's start that any frame
    // names (a base a later frame names that frame 0 did not is read by the replay from this file at the session's start).
    if let (Some(imgs), Some((dir, _))) = (first_read, &target) {
        // (Also the images a later frame refers to: they are the same bytes, and the frame's name for them is the frame's own.)
        let (keep, keep_srcs): (Vec<_>, Vec<_>) = imgs
            .into_iter()
            .zip(first_ids.iter())
            .enumerate()
            .filter(|(k, (t, id))| (named_bases.contains(&t.base) && !first_dropped.contains(k)) || id.as_ref().is_some_and(|id| needed0.contains(id)))
            .map(|(k, (t, _))| (t, first_srcs.get(k).copied().flatten()))
            .unzip();
        if !keep.is_empty() && !meta.frames.is_empty() {
            match savefmt::write_gimg_full(dir, 0, &keep, &vec![None; keep.len()], &keep_srcs) {
                Ok(m) => {
                    crate::info!("save: gimg-0.bin: {} gpu images ({:.1} MiB) named by any frame", keep.len(), m.bytes as f64 / (1 << 20) as f64);
                    // The later frames' references to this file get their offsets now.
                    for (j, fm) in meta.frames.iter_mut().enumerate().skip(1) {
                        if let Some(g) = fm.gimg.as_mut() {
                            if let Err(e) = savefmt::resolve_refs(g, &m, 0) {
                                crate::warn!("save: frame {j}: {e}");
                            }
                        }
                    }
                    meta.frames[0].gimg = Some(m);
                    if let Err(e) = meta.write(dir) {
                        crate::warn!("save: meta.txt not written: {e}");
                    }
                }
                Err(e) => crate::warn!("save: gimg-0.bin (all frames' names) not written: {e}"),
            }
        }
    }
    crate::info!("save: done ({done} frame(s) recorded, {} written)", meta.frames.len());
}

#[cfg(test)]
mod native_refusal_tests {
    use super::*;

    /// A native boot refuses both old-core tools by name; the old core's boot (negative control) is not refused here.
    #[test]
    fn old_core_tools_are_refused_in_a_native_boot_only() {
        for tool in ["replay", "save"] {
            let why = old_core_tool_refusal(true, tool).expect("a native boot refuses");
            assert!(why.contains(tool) && why.contains("old-core boot"), "{why}");
            assert_eq!(old_core_tool_refusal(false, tool), None, "{tool}");
        }
    }

    /// Source check: each tool answers the native refusal before it asks the old core whether GPU execution is on
    /// (`exec::enabled`), and nothing else in the file asks it before the refusal.
    #[test]
    fn old_core_availability_is_asked_after_the_native_refusal() {
        let src = include_str!("replay.rs");
        let code: Vec<&str> = src.lines().filter(|l| !l.trim_start().starts_with("//")).collect();
        for sig in ["pub fn start(", "pub fn start_save("] {
            let at = code.iter().position(|l| l.contains(sig)).unwrap_or_else(|| panic!("replay.rs lost {sig}"));
            let body = &code[at..];
            let refusal = body.iter().position(|l| l.contains("old_core_tool_refusal(super::native_frame::selected()")).expect("the native refusal");
            let asked = body.iter().position(|l| l.contains("super::exec::enabled()")).expect("the availability query");
            assert!(refusal < asked, "{sig}: the old core is asked before the native refusal");
        }
    }
}

#[cfg(test)]
mod plan_gimg_tests {
    use super::*;
    use super::super::native_frame::savefmt::SavedTexels;
    use ash::vk::Format;

    fn tex(base: u64, f: Format) -> SavedTexels {
        SavedTexels { base, vkformat: f.as_raw(), width: 4, height: 4, layers: 1, depth: 1, levels: 1, data: vec![0; 64] }
    }

    #[test]
    fn named_images_the_cache_holds_move_from_holes_to_gpu_lines_and_the_rest_stay() {
        let images = vec![tex(0x1000, Format::R8G8B8A8_UNORM), tex(0x1000, Format::R16G16B16A16_SFLOAT), tex(0x2000, Format::R32_SFLOAT), tex(0x2000, Format::R8_UINT)];
        let holes: Vec<(String, u64)> = [("target_contents", 0x1000), ("target_depth", 0x2000), ("target_stencil", 0x2000), ("target_depth", 0x3000), ("target_stencil", 0x1000), ("target_htile", 0x9000), ("target_dcc", 0x8000), ("texture_unmapped", 0x5000)]
            .iter().map(|(n, a)| (n.to_string(), *a)).collect();
        let plan = plan_gimg(&holes, &[(0x9000, 0x2000), (0x8000, 0x1000)], &[], &images, &[], &[], &[]);
        let names = |v: &[(String, u64)]| v.iter().map(|(n, a)| format!("{n} {a:x}")).collect::<Vec<_>>();
        // Both records at a base are kept; a depth name needs a depth format, a stencil name an R8_UINT record.
        assert_eq!(names(&plan.gpu), ["target_contents 1000", "target_depth 2000", "target_stencil 2000", "target_htile 9000", "target_dcc 8000"]);
        assert_eq!(plan.keep, vec![0, 1, 2, 3]);
        assert_eq!(names(&plan.holes), ["target_depth 3000", "target_stencil 1000", "texture_unmapped 5000"]);
        // An uncovered name is explained once per base: the read's refusal when there is one, else not captured.
        let plan = plan_gimg(&holes, &[], &[], &images, &[], &[], &[("gpu_image_format_not_read_back", 0x3000, "BC1".into())]);
        assert!(plan.extra.contains(&("gpu_image_format_not_read_back".to_string(), 0x3000)));
        assert!(plan.extra.contains(&("gpu_image_not_captured".to_string(), 0x1000)));
        // A base the first frame's read held covers the name in a later frame (the file of frame 0 has it).
        let plan = plan_gimg(&holes, &[], &[], &images, &[], &[(0x3000, Format::R32_SFLOAT.as_raw(), 4, 4, 1, 1, 1)], &[]);
        assert!(plan.gpu.contains(&("target_depth".to_string(), 0x3000)) && plan.keep == vec![0, 1, 2, 3], "{:?}", plan);
        // A meta name whose surface is not covered stays a hole.
        assert!(plan.holes.iter().any(|(n, a)| n == "target_htile" && *a == 0x9000));
    }

    fn reader(base: u64, f: Format, t_format: u16, w: u32, h: u32, last_level: u32) -> super::super::desc::Tsharp {
        let mut t = super::super::desc::Tsharp::decode(&[0; 8]);
        let _ = f;
        t.base = base;
        t.format = t_format;
        t.width = w;
        t.height = h;
        t.last_level = last_level;
        t.max_mip = last_level;
        t.ty = 9;
        t.depth = 1;
        t
    }

    fn rec(base: u64, f: Format, w: u32, h: u32, levels: u32) -> SavedTexels {
        SavedTexels { base, vkformat: f.as_raw(), width: w, height: h, layers: 1, depth: 1, levels, data: Vec::new() }
    }

    /// A base counts as covered only by a record of the reading T#'s own spec (the image record rule).
    #[test]
    fn a_texture_base_is_covered_only_by_a_record_of_the_readers_spec() {
        let holes = vec![("gpu_image_contents".to_string(), 0x1000u64)];
        // A 9-level uint4 record under a 12-level T#: the levels 9..11 are not saved, the note names them.
        let images = vec![rec(0x1000, Format::R32G32B32A32_UINT, 512, 512, 9)];
        let t = [reader(0x1000, Format::R32G32B32A32_UINT, 75, 512, 512, 11)];
        let plan = plan_gimg(&holes, &[], &t, &images, &[], &[], &[]);
        assert_eq!(plan.extra, vec![("gpu_image_levels_not_saved".to_string(), 0x1000)], "{plan:?}");
        assert!(plan.notes[0].2.contains("9..=11"), "{:?}", plan.notes);
        assert!(plan.gpu.is_empty() && plan.keep.is_empty() && plan.holes.len() == 1);
        // The same record under a T# that reads only its levels is covered and kept.
        let t = [reader(0x1000, Format::R32G32B32A32_UINT, 75, 512, 512, 8)];
        let plan = plan_gimg(&holes, &[], &t, &images, &[], &[], &[]);
        assert_eq!((plan.gpu.len(), plan.keep.clone(), plan.extra.len()), (1, vec![0], 0), "{plan:?}");
        // A 256x256 record under a 1024x1024 T#: the shape differs, `gpu_image_spec_not_held` (the 4-2 case).
        let images = vec![rec(0x1000, Format::R32G32B32A32_UINT, 256, 256, 9)];
        let t = [reader(0x1000, Format::R32G32B32A32_UINT, 75, 1024, 1024, 0)];
        let plan = plan_gimg(&holes, &[], &t, &images, &[], &[], &[]);
        assert_eq!(plan.extra, vec![("gpu_image_spec_not_held".to_string(), 0x1000)], "{plan:?}");
        // Another format at the base is the same: held, but not in the reader's format.
        let t = [reader(0x1000, Format::R32G32B32A32_UINT, 20, 256, 256, 0)];
        assert_eq!(plan_gimg(&holes, &[], &t, &images, &[], &[], &[]).extra, vec![("gpu_image_spec_not_held".to_string(), 0x1000)]);
        // Nothing at the base is not captured; the read's own refusal wins.
        let plan = plan_gimg(&holes, &[], &t, &[], &[], &[], &[]);
        assert_eq!(plan.extra, vec![("gpu_image_not_captured".to_string(), 0x1000)]);
        let plan = plan_gimg(&holes, &[], &t, &[], &[], &[], &[("gpu_image_format_not_read_back", 0x1000, "D24".into())]);
        assert_eq!(plan.extra, vec![("gpu_image_format_not_read_back".to_string(), 0x1000)]);
        // Two readers at a base need a record each: one unmet reader leaves the base a hole.
        let images = vec![rec(0x1000, Format::R32G32B32A32_UINT, 256, 256, 9)];
        let t = [reader(0x1000, Format::R32G32B32A32_UINT, 75, 256, 256, 0), reader(0x1000, Format::R32G32B32A32_UINT, 75, 128, 128, 0)];
        assert_eq!(plan_gimg(&holes, &[], &t, &images, &[], &[], &[]).extra, vec![("gpu_image_spec_not_held".to_string(), 0x1000)]);
        // A record of an earlier frame's file (`also`) counts with its own shape.
        let t = [reader(0x1000, Format::R32G32B32A32_UINT, 75, 256, 256, 3)];
        let plan = plan_gimg(&holes, &[], &t, &[], &[], &[(0x1000, Format::R32G32B32A32_UINT.as_raw(), 256, 256, 1, 1, 9)], &[]);
        assert_eq!(plan.gpu.len(), 1, "{plan:?}");
    }

    fn sized(base: u64, w: u32, h: u32) -> SavedTexels {
        SavedTexels { base, vkformat: Format::R16G16B16A16_SFLOAT.as_raw(), width: w, height: h, layers: 1, depth: 1, levels: 1, data: vec![0; (w * h * 8) as usize] }
    }

    /// The small record's guest bytes (64x64 at 8 bytes a texel) and the large one's.
    const SMALL: u64 = 0x8000;
    const LARGE: u64 = 0x20000;

    fn rgen(gpu_written: bool, wrote: u64, last: u64) -> super::super::images::RecGen {
        super::super::images::RecGen { aspect: ash::vk::ImageAspectFlags::COLOR, gpu_written, parts: false, wrote, last, made: last, made_ord: 0, wrote_ord: 0, span: 0 }
    }

    fn rgen_s(gpu_written: bool, wrote: u64, last: u64, span: u64) -> super::super::images::RecGen {
        super::super::images::RecGen { span, ..rgen(gpu_written, wrote, last) }
    }

    #[test]
    fn device_plane_replaces_only_the_exact_colour_upload_and_keeps_names() {
        use ash::vk::ImageAspectFlags as Aspect;
        for (fmt, t_format, bytes, aspect, name) in [
            (Format::R32_SFLOAT, 22, 4, Aspect::DEPTH, "target_depth"),
            (Format::R16_UNORM, 7, 2, Aspect::DEPTH, "target_depth"),
            (Format::R8_UINT, 5, 1, Aspect::STENCIL, "target_stencil"),
        ] {
            let mut colour = tex(0x1000, fmt);
            colour.layers = 80;
            colour.data = vec![1; 4 * 4 * 80 * bytes];
            let mut plane = colour.clone();
            plane.data.fill(2);
            let upload = rgen(false, 0, 12);
            let writer = super::super::images::RecGen { aspect, ..rgen(true, 9, 9) };
            let holes = vec![(name.to_string(), 0x1000), ("gpu_image_contents".to_string(), 0x1000)];
            let mut texs = [reader(0x1000, fmt, t_format, 4, 4, 0)];
            texs[0].ty = 13;
            texs[0].depth = 80;
            let images = [colour.clone(), plane.clone()];
            let plan = plan_gimg(&holes, &[], &texs, &images, &[upload, writer], &[], &[]);
            assert_eq!(plan.keep, [1]);
            assert_eq!(plan.dropped, [0]);
            assert_eq!(plan.gpu, holes);
            assert!(plan.holes.is_empty() && plan.extra.is_empty());
            assert_eq!(plan.notes[0].0, RECORD_REPLACED);
            assert_eq!(images[plan.keep[0]].data, plane.data);

            // No texture reader, opposite cache order. Frame zero can be named for the first time later.
            let images = [plane, colour];
            for names in [&holes[..1], &holes[..0]] {
                let plan = plan_gimg(names, &[], &[], &images, &[writer, upload], &[], &[]);
                assert_eq!(plan.dropped, [1]);
                assert_eq!(plan.gpu, names);
                let ids = first_image_ids(&images, &plan);
                assert_eq!(ids, [Some(super::super::native_frame::savefmt::gimg_identity(&images[0])), None]);
            }
        }
    }

    #[test]
    fn ambiguous_owners_and_mismatched_uploads_stay_in_the_capture() {
        use super::super::images::RecGen;
        use ash::vk::ImageAspectFlags as Aspect;
        let holes = [("target_depth".to_string(), 0x1000)];
        let colour = tex(0x1000, Format::R32_SFLOAT);
        let mut plane = colour.clone();
        plane.data.fill(2);
        let upload = rgen(false, 0, 4);
        let writer = RecGen { aspect: Aspect::DEPTH, ..rgen(true, 9, 9) };
        let images = [colour.clone(), plane.clone(), plane.clone()];
        let unchanged = |images: &[SavedTexels], gens: &[RecGen]| {
            let plan = plan_gimg(&holes, &[], &[], images, gens, &[], &[]);
            assert_eq!(plan.keep, (0..images.len()).collect::<Vec<_>>());
            assert!(plan.dropped.is_empty() && plan.notes.is_empty());
            assert!(first_image_ids(images, &plan).iter().all(Option::is_some));
        };
        unchanged(&images, &[upload, writer, writer]);
        unchanged(&images, &[upload, writer]);
        for gens in [
            [rgen(true, 1, 1), writer],
            [RecGen { parts: true, ..upload }, writer],
            [RecGen { wrote: 1, ..upload }, writer],
            [RecGen::default(), writer],
            [upload, RecGen { wrote: 0, ..writer }],
            [upload, RecGen { parts: true, ..writer }],
            [upload, RecGen { aspect: Aspect::COLOR, ..writer }],
            [upload, RecGen { aspect: Aspect::STENCIL, ..writer }],
        ] {
            unchanged(&images[..2], &gens);
        }
        for other in [SavedTexels { layers: 2, ..colour.clone() }, SavedTexels { levels: 2, ..colour.clone() }, SavedTexels { data: vec![], ..colour }] {
            unchanged(&[other, plane.clone()], &[upload, writer]);
        }
    }

    /// A command order of lane `lane` (the compute queue bit clear) at position `pos` (`images::order_next`).
    fn ord(lane: u64, pos: u64) -> u64 {
        (lane << 33) | pos
    }

    /// The writer rule: a base that holds a stale small record under a later large write keeps only the large one and names the
    /// small one; two shapes that readers ask for are both kept; a single-shape base is unchanged.
    #[test]
    fn a_stale_record_under_a_later_write_of_another_shape_is_not_saved() {
        let holes = vec![("gpu_image_contents".to_string(), 0x1000u64)];
        let images = vec![sized(0x1000, 64, 64), sized(0x1000, 128, 128)];
        let big = [reader(0x1000, Format::R16G16B16A16_SFLOAT, 71, 128, 128, 0)];
        // The small record was last changed in frame 5; the large one was written in frame 9 and holds its bytes: the small one is replaced.
        let gens = [rgen_s(false, 0, 5, SMALL), rgen_s(true, 9, 9, LARGE)];
        let plan = plan_gimg(&holes, &[], &big, &images, &gens, &[], &[]);
        assert_eq!((plan.keep.clone(), plan.dropped.clone(), plan.gpu.len(), plan.extra.len()), (vec![1], vec![0], 1, 0), "{plan:?}");
        assert_eq!(plan.notes.len(), 1, "{plan:?}");
        let (name, base, text) = &plan.notes[0];
        assert_eq!((name.as_str(), *base), (RECORD_REPLACED, 0x1000));
        assert!(text.contains("64x64") && text.contains("32768 bytes") && text.contains("128x128") && text.contains(&Format::R16G16B16A16_SFLOAT.as_raw().to_string()), "{text}");
        // A write nothing noted, and a write in the record's own last frame with no order between them: both stay, and each is named.
        for gens in [[rgen_s(false, 0, 5, SMALL), rgen_s(true, 0, 9, LARGE)], [rgen_s(false, 0, 9, SMALL), rgen_s(true, 9, 9, LARGE)]] {
            let plan = plan_gimg(&holes, &[], &big, &images, &gens, &[], &[]);
            assert_eq!((plan.keep.clone(), plan.dropped.len(), plan.notes.len()), (vec![0, 1], 0, 1), "{plan:?}");
            assert_eq!((plan.notes[0].0.as_str(), plan.notes[0].1), (RECORD_ORDER_UNKNOWN, 0x1000), "{plan:?}");
        }
        // A record holding block-view parts, a writer GPU work did not write and a writer of an earlier frame prove nothing against
        // the record and need no name: both stay.
        for gens in [[super::super::images::RecGen { parts: true, ..rgen_s(false, 0, 5, SMALL) }, rgen_s(true, 9, 9, LARGE)], [rgen_s(false, 0, 5, SMALL), rgen_s(false, 9, 9, LARGE)], [rgen_s(false, 0, 9, SMALL), rgen_s(true, 5, 5, LARGE)]] {
            let plan = plan_gimg(&holes, &[], &big, &images, &gens, &[], &[]);
            assert_eq!((plan.keep.clone(), plan.dropped.len(), plan.notes.len()), (vec![0, 1], 0, 0), "{plan:?}");
        }
        // A later write whose bytes are not known to hold the record's (no span known) stays and is named; one known not to stays.
        for (spans, notes) in [((SMALL, 0), 1), ((0, LARGE), 1), ((LARGE, SMALL), 0)] {
            let gens = [rgen_s(false, 0, 5, spans.0), rgen_s(true, 9, 9, spans.1)];
            let plan = plan_gimg(&holes, &[], &big, &images, &gens, &[], &[]);
            assert_eq!((plan.keep.clone(), plan.dropped.len(), plan.notes.len()), (vec![0, 1], 0, notes), "{plan:?}");
            if notes == 1 {
                assert_eq!(plan.notes[0].0, RECORD_COVER_UNKNOWN, "{plan:?}");
            }
        }
        // The same frame, with the order noted: a later command of one lane replaces the record, an earlier one leaves it the newer,
        // two lanes are not comparable and are named.
        let same_frame = |rec_ord: u64, w_ord: u64| {
            let gens = [super::super::images::RecGen { made_ord: rec_ord, ..rgen_s(false, 0, 9, SMALL) }, super::super::images::RecGen { wrote_ord: w_ord, ..rgen_s(true, 9, 9, LARGE) }];
            plan_gimg(&holes, &[], &big, &images, &gens, &[], &[])
        };
        let plan = same_frame(ord(1, 3), ord(1, 5));
        assert_eq!((plan.keep.clone(), plan.dropped.clone(), plan.notes[0].0.as_str()), (vec![1], vec![0], RECORD_REPLACED), "{plan:?}");
        let plan = same_frame(ord(1, 5), ord(1, 3));
        assert_eq!((plan.keep.clone(), plan.dropped.len(), plan.notes.len()), (vec![0, 1], 0, 0), "{plan:?}");
        for plan in [same_frame(ord(1, 3), ord(2, 5)), same_frame(0, ord(1, 5)), same_frame(ord(1, 3), 0)] {
            assert_eq!((plan.keep.clone(), plan.dropped.len(), plan.notes[0].0.as_str()), (vec![0, 1], 0, RECORD_ORDER_UNKNOWN), "{plan:?}");
        }
        let small_writer = [rgen_s(true, 9, 9, SMALL), rgen_s(false, 0, 5, LARGE)];
        let plan = plan_gimg(&holes, &[], &[reader(0x1000, Format::R16G16B16A16_SFLOAT, 71, 128, 128, 0)], &images, &small_writer, &[], &[]);
        assert_eq!((plan.keep.clone(), plan.dropped.len()), (vec![0, 1], 0), "the small record's write is not over the large record: {plan:?}");
        // No generations (an old read) or no T# at the base: nothing is dropped.
        assert_eq!(plan_gimg(&holes, &[], &big, &images, &[], &[], &[]).keep, vec![0, 1]);
        assert_eq!(plan_gimg(&holes, &[], &[], &images, &gens, &[], &[]).keep, vec![0, 1]);
        // A target of the frame at the base asks for a colour record: both stay.
        let holes_t = vec![("gpu_image_contents".to_string(), 0x1000u64), ("target_contents".to_string(), 0x1000u64)];
        assert_eq!(plan_gimg(&holes_t, &[], &big, &images, &gens, &[], &[]).keep, vec![0, 1]);
    }

    #[test]
    fn two_shapes_both_asked_for_are_both_kept_and_a_single_shape_base_is_unchanged() {
        let holes = vec![("gpu_image_contents".to_string(), 0x1000u64)];
        let images = vec![sized(0x1000, 64, 64), sized(0x1000, 128, 128)];
        let gens = [rgen_s(false, 0, 5, SMALL), rgen_s(true, 9, 9, LARGE)];
        let both = [reader(0x1000, Format::R16G16B16A16_SFLOAT, 71, 64, 64, 0), reader(0x1000, Format::R16G16B16A16_SFLOAT, 71, 128, 128, 0)];
        let plan = plan_gimg(&holes, &[], &both, &images, &gens, &[], &[]);
        assert_eq!((plan.keep.clone(), plan.dropped.len(), plan.notes.len(), plan.gpu.len()), (vec![0, 1], 0, 0, 1), "{plan:?}");
        // One shape at the base: the record is kept whatever its generations say.
        let one = vec![sized(0x1000, 128, 128)];
        let plan = plan_gimg(&holes, &[], &[reader(0x1000, Format::R16G16B16A16_SFLOAT, 71, 128, 128, 0)], &one, &[rgen(false, 0, 99)], &[], &[]);
        assert_eq!((plan.keep.clone(), plan.dropped.len(), plan.notes.len()), (vec![0], 0, 0), "{plan:?}");
    }
}
