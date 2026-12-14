//! Piece rplay: the live replay player (`dsport --live-replay`).
//!
//! A no-game run of the dsport exe in which a player takes the game's place and the live engine itself does the work (the native queue
//! workers, their readers, the spine, `live::install`, live present, gputime and flipstats). The player feeds the engine what the game
//! feeds it and nothing else (LIVE-REPLAY-PLAN section 1, WARM-PLAN):
//!
//! 1. Guest memory at its own addresses: the frame's listed blocks are merged into runs (`runs`), each run is mapped with the kernel's own
//!    call (`MemState::map`, CPU and GPU read-write: the save holds no page class, plan question Q1) and the blocks are inflated in place
//!    (`Save::inflate_each`). A block the save cannot give is never mapped (no byte is zero filled); a span the save names non-resident
//!    stays unmapped as it was found (only listed blocks are mapped).
//! 2. The command buffer words (trace kinds 0 and 1, file order) are written at their bases; words no mapped run holds stop the session
//!    `replay_cb_unsaved`.
//! 3. The game's side of the `Host` seam (`ReplayHost`, installed before the engine is built), each queue's frame-start registers
//!    (`regs-<i>.bin`, once), the program registrations (`regfeed`: the saved registry's finds, registered with the HLE's own call), the
//!    picture sink (`ShotSink`), the store (`live::ensure_built`) and the second forms made to wait (`FormService::set_waits(true)`, an
//!    existing mode: the census does not depend on compile timing).
//! 4. Per START record of the trace, one `intake(queue, buffers)`, in file order, all at once (as a game that runs ahead). The order between
//!    queues is then the engine's own: labels, waits and the spine. Before a submission that a CPU page version (`cpuv-<i>.bin`) is due at,
//!    the player waits until every queue took the earlier submissions and no spine slot holds work, then writes the page: the game's own
//!    CPU write at that point.
//! 5. The frame ends by condition (`wait_frame_end`): the gfx flip was taken, every queue took every submission and no spine slot holds
//!    work; or, when every unfinished queue is blocked at a wait, no slot holds work and the player has nothing left to feed, no write can
//!    ever come: the wait is named `wait_word_unfound` per blocked queue (the saved host's name for it) and the frame ends. Waits are
//!    loops on the engine's own counters (the queues' submitted and done counts and blocked flags, the spine's slot state) with a progress
//!    check (the same counters unchanged over `SETTLE_OBSERVATIONS` observations); there is no time limit.
//! 6. A session plays frames `first..=last` (`--frame` is `last`; `--cold` plays `last` alone): the engine is never reset; between two
//!    frames the carry (`lr::carry`) does the game CPU's part. Per frame the report has the save's hole lines, the two census lines from the
//!    rcount delta (`lr::count`), and the `live_time` line (`lr::time`), the judged frame's last.
//!
//! Native: nothing here runs in a boot; the code that runs in the engine is the live path. The player is a test harness that does only what
//! the game's CPU does (map memory, store bytes, submit, sleep) and reads the engine's own counters.
//!
//! Cost: replay only. In the engine: nothing added to a draw, a dispatch or a command. Per frame (the clock is on from `Interval::start`):
//! one observation of the queues' counters and the spine's slot state per 250 us while the frame runs (a few relaxed loads and eight short
//! locks; the thread sleeps between observations, so the frame's wall time is read to within one such step), one `intake` per submission.
//! Off the clock: the load of frame 0 (one map per run, one inflate per distinct block, on worker threads), and the carry between frames.

use super::carry::{Carry, Env, GuestMem, STOP_CB_UNSAVED, STOP_GUEST_MEMORY, Stop, Written};
use super::cli::Args;
use super::count::{self, Snapshot};
use super::hdrless::{self, FramePrograms};
use super::host::ReplayHost;
use super::regfeed;
use super::shot::ShotSink;
use super::time::{self, Interval, Mark, Times};
use crate::gpu::native_frame::file_host::{BLOCK_BYTES, HOLE_REGS_NOT_SAVED, Save};
use crate::gpu::native_frame::issue::seam::hole::WAIT_WORD_UNFOUND;
use crate::gpu::native_frame::live;
use crate::gpu::native_frame::savefmt::CpuVer;
use crate::gpu::native_frame::submit::{self, MAX_QUEUES, Spine};
use crate::gpu::native_frame::trace::{self, Record};
use parking_lot::Mutex;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// A submission's buffer words sit in a page the player cannot place: no START record opened a submission of the buffer's queue.
pub(crate) const STOP_BUFFER_WITHOUT_START: &str = "replay_buffer_without_start";
/// A CPU page version the player could not write (its page is in no mapped run).
pub(crate) const STOP_CPUV_UNWRITABLE: &str = "replay_cpuv_unwritable";
/// Every queue is idle with nothing left to feed and the gfx queue never took a flip: the frame has no end by condition.
pub(crate) const STOP_NO_FLIP: &str = "replay_frame_no_flip";

/// Consecutive identical observations of a quiet engine that make the quiet real (the readers poll their words about every 500 us, so many
/// polls fit in this many observations): a counter condition, not a limit on the wait.
pub(crate) const SETTLE_OBSERVATIONS: u32 = 64;
/// The pause between two observations of the engine.
const OBSERVE_PAUSE: Duration = Duration::from_micros(250);

// ---------------------------------------------------------------------------------------------
// Failures
// ---------------------------------------------------------------------------------------------

/// Why a session ended before its last frame: a player stop (a name, exit 3) or an error of the run itself (a save, Vulkan, the store; exit 2).
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Failure {
    Stop(Stop),
    Error(String),
}

impl From<Stop> for Failure {
    fn from(s: Stop) -> Failure {
        Failure::Stop(s)
    }
}

impl From<String> for Failure {
    fn from(s: String) -> Failure {
        Failure::Error(s)
    }
}

fn stop(name: &'static str, detail: String) -> Stop {
    Stop { name, detail }
}

// ---------------------------------------------------------------------------------------------
// Guest memory: runs, load
// ---------------------------------------------------------------------------------------------

/// The guest memory of the player: the carry's `GuestMem` with the call that takes a mapping back (a block that did not inflate is not left
/// mapped as zeros).
pub(crate) trait PlayerMem: GuestMem {
    /// Removes the mappings in `[start, end)`.
    fn unmap(&self, start: u64, end: u64);
}

/// The protection every saved block is mapped with: CPU and GPU read-write (the save holds no page class, plan question Q1). The import
/// rule reads it as `Class::Writable`, so every run is in the device run table (`VkWindows::device_runs`) and no saved page is a read-only
/// copy or a code page.
pub(crate) const SAVED_PROT: u32 = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;

/// The process's guest memory: the kernel's own mapping call (`SAVED_PROT`), then plain copies.
pub(crate) struct SavedMem;

impl GuestMem for SavedMem {
    fn map(&self, start: u64, size: u64) -> Result<(), String> {
        // An older save proves the bytes in this run. Each map gets its own
        // owned lifetime, with no Direct address or relationship to another run.
        crate::mem::MEM.lock().map(start, size, super::maps::LEGACY_KIND, SAVED_PROT, 0, 0, super::maps::LEGACY_NAME)
            .map(|_| ()).map_err(|e| format!("{e:?}"))
    }

    fn write(&self, addr: u64, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return true;
        }
        if !crate::mem::readable(addr, bytes.len() as u64) {
            return false;
        }
        // SAFETY: the range is mapped (checked above) and the player is the only writer while no submission is queued or the engine is idle.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), addr as *mut u8, bytes.len()) };
        true
    }
}

impl PlayerMem for SavedMem {
    fn unmap(&self, start: u64, end: u64) {
        crate::mem::MEM.lock().unmap_range(start, end);
    }
}

/// One run of adjacent blocks the player maps with one call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Run {
    pub start: u64,
    pub len: u64,
    /// The blocks, (address, hash, length), in address order.
    pub blocks: Vec<(u64, u64, u64)>,
}

/// The runs of a frame's listed blocks `(address, hash, length)`: adjacent blocks merged (a block that is shorter than a full block ends its
/// run, as the carry's maps do). Only listed blocks are in a run: an address no block lists, and a non-resident span the save names, are
/// left unmapped.
pub(crate) fn runs(blocks: &[(u64, u64, u64)]) -> Vec<Run> {
    let mut sorted = blocks.to_vec();
    sorted.sort_unstable();
    let mut out: Vec<Run> = Vec::new();
    for b in sorted {
        match out.last_mut() {
            Some(r) if r.start + r.len == b.0 && r.blocks.last().is_some_and(|l| l.2 == BLOCK_BYTES) => {
                r.len += b.2;
                r.blocks.push(b);
            }
            _ => out.push(Run { start: b.0, len: b.2, blocks: vec![b] }),
        }
    }
    out
}

/// What the load of a frame's blocks did.
#[derive(Debug, Default)]
pub(crate) struct Loaded {
    /// Runs mapped (after the blocks that did not inflate were taken back out).
    pub runs: usize,
    /// Blocks in memory and their bytes.
    pub blocks: u64,
    pub bytes: u64,
    /// Blocks the save lists and cannot give (`block_missing`, `block_unreadable`), never mapped: by name.
    pub unreadable: BTreeMap<&'static str, u64>,
    /// Runs that hold a byte of a span the save names non-resident (the engine refuses those by its own name, whatever is mapped).
    pub nonres_overlap_runs: u64,
    pub ms: f64,
}

impl Loaded {
    pub fn line(&self, frame: usize) -> String {
        let un = if self.unreadable.is_empty() { "none".to_string() } else { self.unreadable.iter().map(|(n, c)| format!("{n} {c}")).collect::<Vec<_>>().join(" ") };
        format!(
            "frame {frame}: load {} runs {} blocks {} bytes mapped in {:.1} ms, blocks the save cannot give (never mapped): {un}, runs over a non-resident span: {}",
            self.runs, self.blocks, self.bytes, self.ms, self.nonres_overlap_runs
        )
    }
}

fn overlaps_any(spans: &[(u64, u64)], start: u64, end: u64) -> bool {
    spans.iter().any(|s| s.0 < end && start < s.1)
}

/// Maps frame `frame`'s listed blocks into the guest range and inflates them in place. A block the save does not give, or that does not
/// inflate, is not left mapped. Err: a map or a write the guest memory refused (`carry_guest_memory`).
pub(crate) fn load_blocks(save: &Save, mem: &dyn PlayerMem, frame: usize) -> Result<Loaded, Failure> {
    let t0 = Instant::now();
    let list = save.frame_blocks(frame)?;
    let mut loaded = Loaded::default();
    let mut sized: Vec<(u64, u64, u64)> = Vec::with_capacity(list.len());
    for (&addr, &hash) in list.iter() {
        match save.block_len(hash) {
            Ok(len) => sized.push((addr, hash, len as u64)),
            Err((kind, _)) => *loaded.unreadable.entry(kind).or_default() += 1,
        }
    }
    let rs = runs(&sized);
    let nonres = save.meta.nonres.get(frame).cloned().unwrap_or_default();
    for r in &rs {
        if overlaps_any(&nonres, r.start, r.start + r.len) {
            loaded.nonres_overlap_runs += 1;
        }
        mem.map(r.start, r.len).map_err(|e| stop(STOP_GUEST_MEMORY, format!("frame {frame}: map {:#x}+{:#x}: {e}", r.start, r.len)))?;
    }
    // Each distinct block is inflated once, and copied to every address that lists it.
    let mut by_hash: BTreeMap<u64, Vec<(u64, u64)>> = BTreeMap::new();
    for &(addr, hash, len) in &sized {
        by_hash.entry(hash).or_default().push((addr, len));
    }
    let hashes: Vec<u64> = by_hash.keys().copied().collect();
    let places: Vec<&Vec<(u64, u64)>> = by_hash.values().collect();
    let bad_write: Mutex<Option<u64>> = Mutex::new(None);
    let failed = save.inflate_each(&hashes, |k, bytes| {
        for &(addr, _) in places[k] {
            if !mem.write(addr, bytes) {
                *bad_write.lock() = Some(addr);
            }
        }
    });
    if let Some(addr) = bad_write.into_inner() {
        return Err(stop(STOP_GUEST_MEMORY, format!("frame {frame}: write of block {addr:#x}")).into());
    }
    let mut gone: BTreeSet<u64> = BTreeSet::new();
    for (k, kind, _why) in &failed {
        for &(addr, len) in places[*k] {
            mem.unmap(addr, addr + len);
            gone.insert(addr);
        }
        *loaded.unreadable.entry(*kind).or_default() += places[*k].len() as u64;
    }
    for &(addr, _, len) in &sized {
        if !gone.contains(&addr) {
            loaded.blocks += 1;
            loaded.bytes += len;
        }
    }
    loaded.runs = rs.len();
    loaded.ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok(loaded)
}

/// Writes the command buffer words at their bases. A word range no mapped run holds ends the session: `replay_cb_unsaved`.
pub(crate) fn write_words(mem: &dyn GuestMem, words: &[(u64, Vec<u8>)]) -> Result<(), Stop> {
    for (addr, bytes) in words {
        if !mem.write(*addr, bytes) {
            return Err(stop(STOP_CB_UNSAVED, format!("words {addr:#x}..{:#x} lie in no saved block", addr.saturating_add(bytes.len() as u64))));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// The feed plan
// ---------------------------------------------------------------------------------------------

/// One submission: a START record with its buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Sub {
    pub queue: u32,
    /// (address, dwords) of each buffer, in file order.
    pub bufs: Vec<(u64, u32)>,
}

/// What the player feeds for one frame.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct FeedPlan {
    pub subs: Vec<Sub>,
    /// Every buffer's words (kinds 0 and 1), at their bases, in file order.
    pub words: Vec<(u64, Vec<u8>)>,
    /// `due[k]`: the indices (into the frame's versions) of the CPU page versions written just before submission `k` is fed.
    pub due: Vec<Vec<usize>>,
    /// Versions whose first submission is past the last one: never written.
    pub unused_versions: usize,
}

fn le_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The feed of a frame: its START records (numbered in file order, as the save tool numbers the submissions of `cpuv-<i>.bin`) with the
/// buffers that follow them on their queue, the words of every buffer, and where each CPU page version is due. Err: a submission buffer
/// of a queue no START opened.
pub(crate) fn feed_plan(records: &[Record], versions: &[CpuVer]) -> Result<FeedPlan, Stop> {
    let mut plan = FeedPlan::default();
    // The open submission of each queue: (queue, index into `subs`).
    let mut open: Vec<(u32, usize)> = Vec::new();
    for r in records {
        match r.kind {
            trace::KIND_SUBMISSION_START => {
                plan.subs.push(Sub { queue: r.queue, bufs: Vec::new() });
                let k = plan.subs.len() - 1;
                match open.iter_mut().find(|o| o.0 == r.queue) {
                    Some(o) => o.1 = k,
                    None => open.push((r.queue, k)),
                }
            }
            trace::KIND_SUBMISSION_BUFFER => {
                let Some(&(_, k)) = open.iter().find(|o| o.0 == r.queue) else {
                    return Err(stop(STOP_BUFFER_WITHOUT_START, format!("queue {:#x} buffer {:#x} follows no submission start of its queue", r.queue, r.base)));
                };
                plan.subs[k].bufs.push((r.base, r.words.len() as u32));
                plan.words.push((r.base, le_bytes(&r.words)));
            }
            trace::KIND_INDIRECT_BUFFER => plan.words.push((r.base, le_bytes(&r.words))),
            _ => {}
        }
    }
    plan.due = vec![Vec::new(); plan.subs.len()];
    for (i, v) in versions.iter().enumerate() {
        match plan.due.get_mut(v.first_sub as usize) {
            Some(d) => d.push(i),
            None => plan.unused_versions += 1,
        }
    }
    Ok(plan)
}

/// The (header, code) pairs a frame's pre-pass found that no earlier frame registered, each kept in `known` from now on.
pub(crate) fn new_pairs(known: &mut BTreeSet<(u64, u64)>, found: &[(u64, u64)]) -> Vec<(u64, u64)> {
    found.iter().copied().filter(|p| known.insert(*p)).collect()
}

// ---------------------------------------------------------------------------------------------
// Observing the engine, and the waits
// ---------------------------------------------------------------------------------------------

/// One queue's counters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct QueueObs {
    pub id: u32,
    /// Submissions queued so far, and taken (walked to their end).
    pub submitted: u64,
    pub done: u64,
    /// The queue's reader is polling a word (`Queue::cp_waiting`).
    pub blocked: bool,
}

/// What one look at the engine saw.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Obs {
    pub queues: Vec<QueueObs>,
    /// Some spine slot holds recorded work that is not done (`Spine::holds_work`).
    pub slots_busy: bool,
    /// Flips the game's side accepted (`ReplayHost::flips`).
    pub flips: u64,
}

/// What the engine is doing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum State {
    /// Every queue took every submission and no slot holds work.
    Idle,
    /// No slot holds work and every queue that has not finished is blocked at a wait: the ids of those queues.
    Quiet(Vec<u32>),
    Busy,
}

pub(crate) fn state_of(o: &Obs) -> State {
    if o.slots_busy {
        return State::Busy;
    }
    let mut blocked = Vec::new();
    for q in &o.queues {
        if q.done >= q.submitted {
            continue;
        }
        if q.blocked {
            blocked.push(q.id);
        } else {
            return State::Busy;
        }
    }
    if blocked.is_empty() { State::Idle } else { State::Quiet(blocked) }
}

/// The progress check: the same observation `SETTLE_OBSERVATIONS` times in a row.
#[derive(Default)]
pub(crate) struct Settle {
    last: Option<Obs>,
    same: u32,
}

impl Settle {
    /// Whether `o` is the observation the last `SETTLE_OBSERVATIONS - 1` calls saw too.
    pub fn settled(&mut self, o: &Obs) -> bool {
        if self.last.as_ref() == Some(o) {
            self.same += 1;
        } else {
            self.last = Some(o.clone());
            self.same = 1;
        }
        self.same >= SETTLE_OBSERVATIONS
    }
}

/// What the player does to the engine, and sees of it (a fake in the tests).
pub(crate) trait Engine {
    fn version_host(&self) -> Option<&ReplayHost> {
        None
    }
    fn observe(&self) -> Obs;
    /// The game's `submit`: numbers the submission, queues it for the queue's reader and wakes it.
    fn intake(&self, queue: u32, bufs: Vec<(u64, u32)>);
    /// The game CPU's plain store. False: the range is not mapped.
    fn write(&self, addr: u64, bytes: &[u8]) -> bool;
    /// Gives the engine's threads the processor between two observations.
    fn pause(&self);
}

/// How a frame ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FrameEnd {
    /// The flip was taken, every queue took every submission and no slot holds work.
    Flip,
    /// Every unfinished queue was blocked at a wait, nothing was left to feed and nothing could write: the blocked queues' ids.
    Quiescent(Vec<u32>),
}

/// Waits until the engine took everything fed so far and no slot holds work (`Err`-free: the ids of the queues that are blocked, empty when
/// the engine is idle). A quiet engine with blocked readers returns them: only the game's CPU could release them, and the caller is that CPU.
pub(crate) fn wait_idle(e: &dyn Engine) -> Vec<u32> {
    let mut settle = Settle::default();
    loop {
        let o = e.observe();
        match state_of(&o) {
            State::Idle => return Vec::new(),
            State::Quiet(blocked) if settle.settled(&o) => return blocked,
            _ => {}
        }
        e.pause();
    }
}

/// Waits for the end of the frame after the last submission was fed. `flips_base`: the flips the host had accepted when the frame began.
pub(crate) fn wait_frame_end(e: &dyn Engine, flips_base: u64) -> Result<FrameEnd, Stop> {
    let mut settle = Settle::default();
    loop {
        let o = e.observe();
        match state_of(&o) {
            State::Idle if o.flips > flips_base => return Ok(FrameEnd::Flip),
            State::Idle => {
                if settle.settled(&o) {
                    return Err(stop(STOP_NO_FLIP, format!("every queue is idle, nothing is left to feed and no flip was taken ({} accepted before the frame)", flips_base)));
                }
            }
            State::Quiet(blocked) => {
                if settle.settled(&o) {
                    return Ok(FrameEnd::Quiescent(blocked));
                }
            }
            State::Busy => {}
        }
        e.pause();
    }
}

/// Feeds the frame: per submission one intake, in file order; before a submission a CPU page version is due at, the engine is waited idle and the
/// page written. Then the end of the frame.
pub(crate) fn play_frame(e: &dyn Engine, plan: &FeedPlan, versions: &[CpuVer], flips_base: u64) -> Result<FrameEnd, Stop> {
    let host = if versions.is_empty() { None } else { e.version_host() };
    for (k, sub) in plan.subs.iter().enumerate() {
        let due = !plan.due[k].is_empty();
        let blocked_queues = if due { wait_idle(e) } else { Vec::new() };
        let blocked = !blocked_queues.is_empty();
        if let Some(h) = host.filter(|h| h.watching_versions()) {
            if blocked {
                h.probe_blocked_versions(k, &blocked_queues);
            }
            let held = if due { live::held_ranges() } else { Vec::new() };
            h.before_submission(k, blocked, &held);
        }
        if due {
            for &v in &plan.due[k] {
                let ver = &versions[v];
                // A watched host stores each version itself: a page both the CPU and the GPU wrote takes only the bytes
                // the recording proves (never the whole page over a native write), every other page the whole page.
                let stored = match host.filter(|h| h.watching_versions()) {
                    Some(h) => h.install_version(ver, versions[..v].last(), |a, b| e.write(a, b)),
                    None => e.write(ver.page, &ver.bytes),
                };
                if !stored {
                    return Err(stop(STOP_CPUV_UNWRITABLE, format!("page {:#x} version of submissions {}..={} lies in no mapped block", ver.page, ver.first_sub, ver.last_sub)));
                }
            }
        }
        if !sub.bufs.is_empty() {
            e.intake(sub.queue, sub.bufs.clone());
        }
    }
    wait_frame_end(e, flips_base)
}

/// Arm the recorded CPU-version checks after the frame's carry holes are in place.
pub(in crate::gpu::native_frame) fn watch_versions(
    host: &ReplayHost,
    save: &Save,
    frame: usize,
    versions: &[CpuVer],
    written: &[Written],
) -> Result<(), Failure> {
    if !versions.is_empty() && !written.iter().any(|w| w.unknown) {
        let gpu = save.gpu_writes(frame)?;
        host.watch_versions(versions, gpu.as_deref(), written);
    } else if !versions.is_empty() {
        host.probe_previous_unknown();
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// The session
// ---------------------------------------------------------------------------------------------

/// How a session ended.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Ended {
    Done,
    /// A player stop in frame `frame`: its name ends the session (exit 3).
    Stopped { frame: usize, stop: Stop },
    /// An error of the run (exit 2).
    Failed(String),
}

/// The steps of a session, in the order `run_session` calls them (a fake in the tests).
pub(crate) trait Steps {
    fn snapshot(&mut self) -> Snapshot;
    /// Everything before frame `first`'s clock: memory, host, registers, registrations, picture sink, store. Lines for the report.
    fn setup(&mut self, first: usize, last: usize, cold: bool) -> Result<Vec<String>, Failure>;
    /// The carry into frame `m` (m > first): the game CPU's part between two frames, and the registrations of the programs it brings. Lines.
    fn carry(&mut self, m: usize) -> Result<Vec<String>, Failure>;
    /// Before frame `m`: whether the host keeps what the engine tells it was written, and which frame's picture the sink writes.
    fn arm(&mut self, m: usize, recording: bool, picture: Option<u64>);
    fn start_clock(&mut self);
    /// Feeds frame `m` and waits for its end.
    fn play(&mut self, m: usize) -> Result<FrameEnd, Failure>;
    fn stop_clock(&mut self) -> Times;
    fn blocked_wait(&self, _queue: u32) -> Option<submit::WaitReq> {
        None
    }
    /// After frame `m`'s end: what the host kept is taken for the carry (a frame a later frame follows), the judged frame's picture is waited for.
    fn finish(&mut self, m: usize, judged: bool) -> Vec<String>;
    /// The save's hole lines of frame `m`.
    fn holes(&self, m: usize) -> Vec<(String, u64)>;
    /// The lines at the end of a finished session.
    fn footer(&mut self) -> Vec<String>;
}

/// The mark of frame `m` of a session `first..=last`: a frame played alone and the session's first are cold, the last is the warm one.
pub(crate) fn mark_of(m: usize, first: usize, last: usize, cold: bool) -> Mark {
    if cold || m == first {
        Mark::Cold
    } else if m == last {
        Mark::Warm
    } else {
        Mark::Warmup
    }
}

/// One frame's report lines: the save's hole lines, the two census lines of the rcount delta, and the `live_time` line.
pub(crate) fn frame_lines(m: usize, holes: &[(String, u64)], delta: &Snapshot, times: &Times) -> Vec<String> {
    let mut v: Vec<String> = holes.iter().map(|(name, a)| format!("save_hole {name} {a:#x} (named by the save tool)")).collect();
    v.extend(count::fmt_census(m as u64, delta).split('\n').map(str::to_string));
    v.push(time::fmt_line(m as u64, times));
    v
}

/// Plays frames `first..=last` in order. Frame `last`'s lines come last. A stop in a frame before `last` ends the session with its name and frame
/// (a frame that ends by quiescence before `last` too: its blocked readers can take no later submission).
pub(crate) fn run_session(steps: &mut dyn Steps, first: usize, last: usize, cold: bool, emit: &mut dyn FnMut(&str)) -> Ended {
    let mut base = steps.snapshot();
    match steps.setup(first, last, cold) {
        Ok(lines) => lines.iter().for_each(|l| emit(l)),
        Err(f) => return ended(f, first),
    }
    for m in first..=last {
        if m > first {
            match steps.carry(m) {
                Ok(lines) => lines.iter().for_each(|l| emit(l)),
                Err(f) => return ended(f, m),
            }
        }
        steps.arm(m, m < last, (m == last).then_some(last as u64));
        steps.start_clock();
        let end = match steps.play(m) {
            Ok(e) => e,
            Err(f) => return ended(f, m),
        };
        let times = steps.stop_clock().marked(mark_of(m, first, last, cold));
        let quiet = if let FrameEnd::Quiescent(blocked) = &end {
            count::note_holes(WAIT_WORD_UNFOUND, blocked.len() as u64);
            for &queue in blocked {
                if let Some(req) = steps.blocked_wait(queue) {
                    emit(&format!(
                        "frame {m}: blocked wait queue={queue:#x} label={:#x} wide={} func={} reference={:#x} mask={:#x}",
                        req.addr, req.wide, req.func, req.reference, req.mask
                    ));
                }
            }
            true
        } else {
            false
        };
        let extra = steps.finish(m, m == last);
        let cur = steps.snapshot();
        let delta = cur.since(&base);
        base = cur;
        frame_lines(m, &steps.holes(m), &delta, &times).iter().chain(extra.iter()).for_each(|l| emit(l));
        if quiet && m < last {
            return Ended::Stopped { frame: m, stop: stop(WAIT_WORD_UNFOUND, "the frame ended by quiescence: its blocked readers can take no later submission".to_string()) };
        }
    }
    steps.footer().iter().for_each(|l| emit(l));
    Ended::Done
}

fn ended(f: Failure, frame: usize) -> Ended {
    match f {
        Failure::Stop(stop) => Ended::Stopped { frame, stop },
        Failure::Error(e) => Ended::Failed(e),
    }
}

/// The hole a frame's register seeds name: an NFSAVE1 frame saved no registers (every queue starts empty, as the saved host's walk does).
pub(crate) fn regs_hole(seeds: &Option<Vec<(u32, crate::gpu::native_frame::savefmt::RegSeed)>>) -> Option<&'static str> {
    seeds.is_none().then_some(HOLE_REGS_NOT_SAVED)
}

/// Makes the live store's draws wait for their second forms (`FormService::set_waits(true)`, an existing mode: the census does not depend on
/// compile timing). Err: no store is loaded yet (`live::ensure_built` comes first).
pub(crate) fn make_forms_wait() -> Result<(), String> {
    if live::set_form_waits(true) { Ok(()) } else { Err("the live store is not loaded: its second forms cannot be made to wait".to_string()) }
}

/// The frames a session plays for `--frame <n>`: `0..=n`, or `n` alone with `--cold`.
pub(crate) fn session_frames(n: usize, cold: bool) -> (usize, usize) {
    (if cold { n } else { 0 }, n)
}

/// The store's refusal counts from the `NFRAME LIVE` row (`live::row`): graphics and compute programs the live store did not have.
pub(crate) fn store_refusals_line(row: Option<&str>) -> String {
    let token = |key: &str| row.and_then(|r| r.split_whitespace().find_map(|t| t.strip_prefix(key)));
    match (token("store_refused_graphics="), token("store_refused_compute=")) {
        (Some(g), Some(c)) => format!("store refusals (live row): graphics {g}, compute {c}"),
        _ => "store refusals (live row): not reported".to_string(),
    }
}

// ---------------------------------------------------------------------------------------------
// The live engine
// ---------------------------------------------------------------------------------------------

/// The engine of this process, seen and fed the way the game does.
struct LiveEngine {
    spine: Arc<Spine>,
    host: Arc<ReplayHost>,
    mem: SavedMem,
}

impl Engine for LiveEngine {
    fn version_host(&self) -> Option<&ReplayHost> {
        Some(&self.host)
    }

    fn observe(&self) -> Obs {
        let queues = crate::gpu::QUEUES
            .lock()
            .iter()
            .map(|q| {
                use std::sync::atomic::Ordering::SeqCst;
                // (Submitted first and done last: a queue that finishes in between reads as finished.)
                let submitted = q.submitted.load(SeqCst);
                let blocked = q.cp_waiting.load(SeqCst);
                let done = q.done.load(SeqCst);
                QueueObs { id: q.id, submitted, done, blocked }
            })
            .collect();
        Obs { queues, slots_busy: (0..MAX_QUEUES).any(|s| self.spine.holds_work(s)), flips: self.host.flips() }
    }

    fn intake(&self, queue: u32, bufs: Vec<(u64, u32)>) {
        super::super::intake(queue, bufs);
    }

    fn write(&self, addr: u64, bytes: &[u8]) -> bool {
        self.mem.write(addr, bytes)
    }

    fn pause(&self) {
        std::thread::sleep(OBSERVE_PAUSE);
    }
}

/// The session of this process.
struct LiveSteps<'a> {
    args: &'a Args,
    save: Arc<Save>,
    mem: SavedMem,
    host: Option<Arc<ReplayHost>>,
    sink: Option<Arc<ShotSink>>,
    engine: Option<LiveEngine>,
    carry: Option<Carry>,
    /// What the engine's work wrote in each frame played so far that a later frame follows.
    written: Vec<Written>,
    registered: BTreeSet<(u64, u64)>,
    /// The eboot's own compute programs of the session (`hdrless`): the feed once the live store is open, and the frames' programs found
    /// before it was (the first frame's, registered when the store has been built).
    headerless: Option<hdrless::Feed>,
    headerless_waiting: Vec<(usize, FramePrograms)>,
    /// The frame's feed and its CPU page versions, made before its clock starts.
    plan: FeedPlan,
    versions: Vec<CpuVer>,
    interval: Option<Interval>,
    flips_base: u64,
    wrote_calls_seen: u64,
}

impl<'a> LiveSteps<'a> {
    fn new(args: &'a Args, save: Arc<Save>) -> LiveSteps<'a> {
        LiveSteps {
            args,
            save,
            mem: SavedMem,
            host: None,
            sink: None,
            engine: None,
            carry: None,
            written: Vec::new(),
            registered: BTreeSet::new(),
            headerless: None,
            headerless_waiting: Vec::new(),
            plan: FeedPlan::default(),
            versions: Vec::new(),
            interval: None,
            flips_base: 0,
            wrote_calls_seen: 0,
        }
    }

    fn host(&self) -> &Arc<ReplayHost> {
        self.host.as_ref().expect("setup made the host")
    }

    /// The frame's feed and page versions (reads the trace and `cpuv-<m>.bin`: off the clock).
    fn prepare(&mut self, m: usize) -> Result<(), Failure> {
        let records = self.save.records(m)?;
        self.versions = self.save.cpu_versions(m)?.unwrap_or_default();
        self.plan = feed_plan(&records, &self.versions)?;
        Ok(())
    }

    /// Read the saved write footprint outside the frame clock, with the frame's carry holes in place.
    fn watch_versions(&self, m: usize) -> Result<(), Failure> {
        watch_versions(self.host(), &self.save, m, &self.versions, &self.written)
    }

    /// The programs frame `m` runs that no earlier frame registered, registered with the HLE's own call (the frame's memory is mapped now).
    fn register(&mut self, m: usize) -> Result<String, Failure> {
        let found = hdrless::pre_pass_with_executable(&self.save, m, hdrless::mounted_executable())?;
        let fresh = new_pairs(&mut self.registered, &found.pairs);
        let mut line = format!("frame {m}: {}", regfeed::register_all(&fresh).line());
        self.headerless_waiting.push((m, found));
        line.push_str(&self.register_headerless()?);
        Ok(line)
    }

    /// The first pre-pass can precede store installation. Feed it once the saved
    /// registration keys are available, then use the same list for the session.
    fn register_headerless(&mut self) -> Result<String, Failure> {
        if self.headerless.is_none() {
            let Some(forms) = live::replay_forms() else { return Ok(String::new()) };
            self.headerless = Some(hdrless::Feed::with_prepared(forms));
        }
        let feed = self.headerless.as_mut().expect("made above");
        let mut out = String::new();
        for (m, found) in std::mem::take(&mut self.headerless_waiting) {
            let report = feed.feed(&found).map_err(|c| {
                let now = c.now.map_or_else(|| "unreadable".to_string(), |hash| format!("{hash:016x}"));
                stop(hdrless::refusal::CODE_CHANGED, format!("frame {m}: program at {:#x} was registered as {:016x}, now {now}, registration no longer proven", c.code, c.was))
            })?;
            out.push_str(&format!("; frame {m}: {}", report.line()));
        }
        Ok(out)
    }
}

impl Steps for LiveSteps<'_> {
    fn snapshot(&mut self) -> Snapshot {
        count::snapshot()
    }

    fn setup(&mut self, first: usize, last: usize, cold: bool) -> Result<Vec<String>, Failure> {
        let meta = &self.save.meta;
        let mut lines = vec![format!(
            "# live-replay {} screen={} exe={} frames={first}..={last} mode={}",
            meta.format,
            meta.screen,
            meta.exe,
            if cold { "cold" } else { "warm" }
        )];
        crate::mem::reserve_guest_range().map_err(|e| format!("guest memory: {e}"))?;
        crate::gpu::vk::init().map_err(|e| format!("Vulkan: {e}"))?;
        // 1. Memory, then the frame's buffer words over it.
        let loaded = load_blocks(&self.save, &self.mem, first)?;
        lines.push(loaded.line(first));
        for (name, n) in &loaded.unreadable {
            count::note_holes(*name, *n);
        }
        self.prepare(first)?;
        write_words(&self.mem, &self.plan.words)?;
        // 2. The game's side of the seam, the registers, once.
        let host = Arc::new(ReplayHost::new(self.save.clone(), first)?);
        if !live::set_host(host.clone()) {
            return Err(Failure::Error("a host is installed already".to_string()));
        }
        let seeds = self.save.regs(first)?;
        let hole = regs_hole(&seeds);
        if !live::set_start_seeds(seeds.unwrap_or_default()) {
            return Err(Failure::Error("the start registers are set already".to_string()));
        }
        if let Some(name) = hole {
            count::note_hole(name);
            lines.push(format!("frame {first}: hole {name} (an NFSAVE1 frame: no registers were saved, every queue starts empty)"));
        }
        // 3. The programs the game registered before the save.
        let reg = self.register(first)?;
        lines.push(reg);
        // 4. The picture sink, the store, the second forms made to wait.
        let sink = ShotSink::new(self.args.out.clone())?;
        super::super::set_flip_sink(sink.clone());
        self.sink = Some(sink);
        live::ensure_built()?;
        // The store is open: the first frame's headerless programs, found before it was, are registered now.
        let waited = self.register_headerless()?;
        if let Some(text) = waited.strip_prefix("; ") {
            lines.push(text.to_string());
        }
        make_forms_wait()?;
        let spine = submit::global().map_err(|n| format!("the spine could not be made ({n})"))?;
        self.engine = Some(LiveEngine { spine, host: host.clone(), mem: SavedMem });
        self.host = Some(host);
        self.watch_versions(first)?;
        if !cold && last > first {
            self.carry = Some(Carry::new(self.save.clone())?);
        }
        Ok(lines)
    }

    fn carry(&mut self, m: usize) -> Result<Vec<String>, Failure> {
        let host = self.host().clone();
        self.written.push(Written::take(&host));
        let carry = self.carry.as_mut().ok_or_else(|| "the session has no carry".to_string())?;
        let plan = carry.plan(m, &self.written)?;
        let held = live::held_ranges();
        let calls = host.wrote_calls();
        let note = |name: &'static str, n: u64| count::note_holes(name, n);
        let env = Env { mem: &self.mem, host: &host, held: &held, note: &note, device_wrote_calls: calls - self.wrote_calls_seen };
        let applied = carry.apply(&plan, &env)?;
        self.wrote_calls_seen = calls;
        let mut lines = vec![applied.line];
        lines.push(self.register(m)?);
        self.prepare(m)?;
        self.watch_versions(m)?;
        Ok(lines)
    }

    fn arm(&mut self, m: usize, recording: bool, picture: Option<u64>) {
        super::host::command_probe::begin(m);
        self.host().set_recording(recording);
        if let Some(s) = &self.sink {
            s.set_frame(picture);
        }
    }

    fn start_clock(&mut self) {
        self.flips_base = self.host().flips();
        self.interval = Some(Interval::start());
    }

    fn play(&mut self, m: usize) -> Result<FrameEnd, Failure> {
        let _ = m;
        let engine = self.engine.as_ref().expect("setup made the engine");
        Ok(play_frame(engine, &self.plan, &self.versions, self.flips_base)?)
    }

    fn stop_clock(&mut self) -> Times {
        let engine = self.engine.as_ref().expect("setup made the engine");
        self.interval.take().expect("the clock was started").end(&engine.spine)
    }

    fn blocked_wait(&self, queue: u32) -> Option<submit::WaitReq> {
        self.engine.as_ref()?.spine.blocked_wait(queue)
    }

    fn finish(&mut self, m: usize, judged: bool) -> Vec<String> {
        super::host::command_probe::finish(m);
        let mut lines = Vec::new();
        if self.plan.unused_versions > 0 {
            lines.push(format!("frame {m}: cpu page versions never due (first submission past the last): {}", self.plan.unused_versions));
        }
        if judged {
            if let Some(s) = &self.sink {
                let c = s.wait_written();
                lines.push(format!(
                    "frame {m}: picture {}: ticketed {}, no ticket {}, unwanted {}, written {}, failed {}",
                    s.path_of(m as u64).file_name().and_then(|n| n.to_str()).unwrap_or("native.png"),
                    c.ticketed,
                    c.no_ticket,
                    c.unwanted,
                    c.written,
                    if c.failed.is_empty() { "none".to_string() } else { c.failed.join("; ") }
                ));
            }
        }
        lines
    }

    fn holes(&self, m: usize) -> Vec<(String, u64)> {
        self.save.meta.holes.get(m).cloned().unwrap_or_default()
    }

    fn footer(&mut self) -> Vec<String> {
        vec![store_refusals_line(live::row().as_deref())]
    }
}

/// The command line's run: plays the session and reports on stdout. Exit: 0 done, 2 an error of the run, 3 a player stop (its name printed).
pub(crate) fn run(args: &Args) -> i32 {
    let save = match Save::open(&args.save) {
        Ok(s) => Arc::new(s),
        Err(e) => {
            eprintln!("live-replay: {e}");
            return 2;
        }
    };
    if args.frame >= save.meta.frames {
        eprintln!("live-replay: frame {} is not in this save ({} frames)", args.frame, save.meta.frames);
        return 2;
    }
    let (first, _) = session_frames(args.frame, args.cold);
    let mut steps = LiveSteps::new(args, save);
    let ended = run_session(&mut steps, first, args.frame, args.cold, &mut |l| println!("{l}"));
    match ended {
        Ended::Done => 0,
        Ended::Stopped { frame, stop } => {
            println!("player stop {} frame {frame}: {}", stop.name, stop.detail);
            3
        }
        Ended::Failed(e) => {
            eprintln!("live-replay: {e}");
            2
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::file_host::testsave::{Deflate, TestFrame, display, temp_dir, write};
    use crate::gpu::native_frame::flipstats::ROLES;
    use std::cell::RefCell;
    use crate::gpu::native_frame::lr::time::Busy;

    const A: u64 = 0x10_0000_0000;
    const BLK: u64 = BLOCK_BYTES;

    // ---- runs and the load

    fn blk(addr: u64, len: u64) -> (u64, u64, u64) {
        (addr, addr / BLK, len)
    }

    #[test]
    fn n16h_legacy_copy_buffers_are_independent_saved_allocations() {
        let Some(saves) = std::env::var_os("RPERF_JOINED_SAVES") else { return };
        let save = Save::open(&std::path::Path::new(&saves).join("title-5357289c")).unwrap();
        assert!(save.maps(3).unwrap().is_none());
        let blocks = save.frame_blocks(3).unwrap();
        crate::hle::kernel::time::init();
        let base = 0x7a4_0000_0000;
        for (i, (recorded, len)) in [(0x1016ffe830u64, 16), (0x11de300500, 720), (0x100ed7fcb0, 720)].into_iter().enumerate() {
            let block = recorded & !(BLK - 1);
            let original = save.inflate_block(blocks[&block]).unwrap();
            let start = base + 2 * BLK * i as u64;
            let offset = (recorded - block) as usize;
            SavedMem.map(start, original.len() as u64).unwrap();
            assert!(SavedMem.write(start, &original));
            let addr = start + offset as u64;
            assert!(crate::mem::readable(addr, len));
            // This test owns these views and does not queue any writers.
            let actual = unsafe { std::slice::from_raw_parts(addr as *const u8, len as usize) };
            assert_eq!(actual, &original[offset..offset + len as usize]);
            if i == 0 {
                assert_eq!(actual, [0xb4, 0, 0, 0, 0xb4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            }
            let st = crate::mem::MEM.lock();
            let vma = st.find(addr).unwrap();
            assert_eq!((vma.start, vma.kind, vma.name.as_str()), (start, super::super::maps::LEGACY_KIND, super::super::maps::LEGACY_NAME));
            drop(st);
            assert!(crate::mem::direct_backing(addr, addr + len).is_none());
            assert!(!crate::mem::readable(start + BLK, 1));
        }
        SavedMem.unmap(base, base + 5 * BLK);
    }

    #[test]
    fn runs_merge_adjacent_full_blocks_and_leave_gaps_and_short_blocks_alone() {
        assert_eq!(runs(&[]), vec![], "no block, no run (must change nothing)");
        // Three adjacent full blocks, a gap (an unlisted block, and a span the save names non-resident is not a block either), two more.
        let list = [blk(A, BLK), blk(A + BLK, BLK), blk(A + 2 * BLK, BLK), blk(A + 4 * BLK, BLK), blk(A + 5 * BLK, BLK)];
        let r = runs(&list);
        assert_eq!(r.iter().map(|r| (r.start, r.len, r.blocks.len())).collect::<Vec<_>>(), vec![(A, 3 * BLK, 3), (A + 4 * BLK, 2 * BLK, 2)]);
        // An unsorted list gives the same runs.
        let mut shuffled = list.to_vec();
        shuffled.reverse();
        assert_eq!(runs(&shuffled), r);
        // A short block ends its run: the block after it starts a new one.
        let short = [blk(A, BLK), blk(A + BLK, 0x2000), blk(A + 2 * BLK, BLK)];
        let r = runs(&short);
        assert_eq!(r.iter().map(|r| (r.start, r.len)).collect::<Vec<_>>(), vec![(A, BLK + 0x2000), (A + 2 * BLK, BLK)]);
        // Every listed block is in exactly one run.
        assert_eq!(r.iter().map(|r| r.blocks.len()).sum::<usize>(), 3);
    }

    /// A stand-in guest memory: mapped ranges and the bytes written into them.
    #[derive(Default)]
    struct FakeMem {
        maps: Mutex<Vec<(u64, u64)>>,
        bytes: Mutex<BTreeMap<u64, u8>>,
        refuse_map: bool,
    }

    impl FakeMem {
        fn mapped(&self, a: u64, n: u64) -> bool {
            self.maps.lock().iter().any(|&(s, l)| s <= a && a + n <= s + l)
        }
        fn read(&self, a: u64, n: u64) -> Vec<u8> {
            let b = self.bytes.lock();
            (a..a + n).map(|x| b.get(&x).copied().unwrap_or(0xEE)).collect()
        }
    }

    impl GuestMem for FakeMem {
        fn map(&self, start: u64, size: u64) -> Result<(), String> {
            if self.refuse_map {
                return Err("refused".into());
            }
            self.maps.lock().push((start, size));
            Ok(())
        }
        fn write(&self, addr: u64, bytes: &[u8]) -> bool {
            if !self.mapped(addr, bytes.len() as u64) {
                return false;
            }
            let mut b = self.bytes.lock();
            for (i, v) in bytes.iter().enumerate() {
                b.insert(addr + i as u64, *v);
            }
            true
        }
    }

    impl PlayerMem for FakeMem {
        fn unmap(&self, start: u64, end: u64) {
            let mut m = self.maps.lock();
            let mut out = Vec::new();
            for &(s, l) in m.iter() {
                let e = s + l;
                if end <= s || e <= start {
                    out.push((s, l));
                    continue;
                }
                if s < start {
                    out.push((s, start - s));
                }
                if end < e {
                    out.push((end, e - end));
                }
            }
            *m = out;
            self.bytes.lock().retain(|a, _| *a < start || *a >= end);
        }
    }

    /// A save of frames whose blocks are given (address, bytes); `trace` bytes empty.
    fn save_of(tag: &str, frames: &[Vec<(u64, Vec<u8>)>]) -> (Arc<Save>, std::path::PathBuf) {
        let dir = temp_dir(tag);
        let tf: Vec<TestFrame> = frames.iter().enumerate().map(|(i, b)| TestFrame { flip: i as u64 + 1, display: display(), trace: Vec::new(), blocks: b.clone() }).collect();
        write(&dir, "live", &tf, Deflate::Zlib);
        (Arc::new(Save::open(&dir).expect("the test save opens")), dir)
    }

    #[test]
    fn the_load_maps_each_run_once_inflates_each_block_in_place_and_maps_nothing_else() {
        let b0: Vec<u8> = (0..16u8).collect();
        let b1: Vec<u8> = vec![7; 16];
        // Two blocks that hold the same bytes (listed at two addresses): inflated once, copied to both.
        let (save, dir) = save_of("load", &[vec![(A, b0.clone()), (A + BLK, b1.clone()), (A + 3 * BLK, b1.clone())]]);
        let mem = FakeMem::default();
        let l = load_blocks(&save, &mem, 0).unwrap();
        assert_eq!((l.blocks, l.bytes, l.runs, l.unreadable.len()), (3, 48, 3, 0), "short blocks end their runs: one map each");
        assert_eq!(mem.maps.lock().len(), 3);
        assert_eq!(mem.read(A, 16), b0);
        assert_eq!(mem.read(A + BLK, 16), b1);
        assert_eq!(mem.read(A + 3 * BLK, 16), b1);
        // Nothing else is mapped: the gap block and the bytes past a short block read as unmapped.
        assert!(!mem.mapped(A + 2 * BLK, 1));
        assert!(!mem.mapped(A + 16, 1));
        assert!(l.line(0).starts_with("frame 0: load 3 runs 3 blocks 48 bytes"));
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn a_block_that_does_not_inflate_or_is_not_in_the_save_is_never_left_mapped_as_zeros() {
        let (good, bad) = (vec![1u8; 16], vec![2u8; 16]);
        let (save, dir) = save_of("load-bad", &[vec![(A, good.clone()), (A + BLK, bad.clone())]]);
        // The second block's bytes are taken from the first block's (its hash then does not check): a block that does not inflate.
        let idx_path = dir.join("blocks.idx");
        let mut idx = std::fs::read(&idx_path).unwrap();
        drop(save);
        let first_offset: Vec<u8> = idx[16..24].to_vec();
        let second = 32 + 16;
        idx[second..second + 8].copy_from_slice(&first_offset);
        std::fs::write(&idx_path, idx).unwrap();
        let save = Arc::new(Save::open(&dir).unwrap());
        let mem = FakeMem::default();
        let l = load_blocks(&save, &mem, 0).unwrap();
        assert_eq!((l.blocks, l.bytes), (1, 16));
        assert_eq!(l.unreadable.get(crate::gpu::native_frame::file_host::HOLE_BLOCK_UNREADABLE), Some(&1));
        assert_eq!(mem.read(A, 16), good);
        assert!(!mem.mapped(A + BLK, 1), "the block that did not inflate was taken back out of the map");
        // A block whose hash the index does not hold is not mapped either (counted by its own name).
        let mut list = std::fs::read(dir.join("frame-0.blocks")).unwrap();
        list.extend_from_slice(&(A + 9 * BLK).to_le_bytes());
        list.extend_from_slice(&0xDEAD_BEEFu64.to_le_bytes());
        std::fs::write(dir.join("frame-0.blocks"), list).unwrap();
        let save = Arc::new(Save::open(&dir).unwrap());
        let mem = FakeMem::default();
        let l = load_blocks(&save, &mem, 0).unwrap();
        assert_eq!(l.unreadable.get(crate::gpu::native_frame::file_host::HOLE_BLOCK_MISSING), Some(&1));
        assert!(!mem.mapped(A + 9 * BLK, 1));
        // A map the guest memory refuses ends the load by name.
        let refusing = FakeMem { refuse_map: true, ..Default::default() };
        match load_blocks(&save, &refusing, 0) {
            Err(Failure::Stop(s)) => assert_eq!(s.name, STOP_GUEST_MEMORY),
            other => panic!("{other:?}"),
        }
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn a_run_over_a_non_resident_span_is_counted_and_a_span_in_no_run_changes_nothing() {
        let (save, dir) = save_of("nonres", &[vec![(A, vec![1u8; 16])]]);
        let meta = dir.join("meta.txt");
        let mut text = std::fs::read_to_string(&meta).unwrap();
        // One span inside the block, one elsewhere (in no run).
        text.push_str(&format!("nonres.0.0={:x} {:x}\nnonres.0.1={:x} {:x}\n", A + 4, A + 8, A + 5 * BLK, A + 5 * BLK + 0x1000));
        std::fs::write(&meta, text).unwrap();
        drop(save);
        let save = Save::open(&dir).unwrap();
        let mem = FakeMem::default();
        let l = load_blocks(&save, &mem, 0).unwrap();
        assert_eq!((l.nonres_overlap_runs, l.blocks), (1, 1));
        assert!(!mem.mapped(A + 5 * BLK, 1), "the span in no run is not mapped");
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn a_buffer_outside_the_mapped_runs_stops_the_session_replay_cb_unsaved() {
        let mem = FakeMem::default();
        mem.map(A, 0x100).unwrap();
        // Inside: written. Outside, and half inside: stop by name.
        assert_eq!(write_words(&mem, &[(A, vec![1, 2, 3, 4]), (A + 8, vec![5, 6, 7, 8])]), Ok(()));
        assert_eq!(mem.read(A + 8, 4), vec![5, 6, 7, 8]);
        for at in [A + 0x1000, A + 0xFE] {
            let e = write_words(&mem, &[(at, vec![0; 4])]).unwrap_err();
            assert_eq!(e.name, STOP_CB_UNSAVED);
            assert!(e.detail.contains(&format!("{at:#x}")));
        }
        assert_eq!(write_words(&mem, &[]), Ok(()), "no words, no write (must change nothing)");
    }

    // ---- the feed plan

    fn rec(queue: u32, kind: u32, base: u64, words: Vec<u32>) -> Record {
        Record { queue, kind, base, words }
    }

    fn ver(page: u64, first: u32, last: u32, fill: u8) -> CpuVer {
        CpuVer { page, first_sub: first, last_sub: last, bytes: vec![fill; 4096] }
    }

    #[test]
    fn start_groups_become_one_intake_each_in_file_order_with_their_buffers_and_words() {
        let g = crate::gpu::GFX;
        let records = vec![
            rec(g, trace::KIND_SUBMISSION_START, 0, vec![]),
            rec(g, trace::KIND_INDIRECT_BUFFER, 0x9000, vec![0xAA]),
            rec(g, trace::KIND_SUBMISSION_BUFFER, 0x1000, vec![1, 2]),
            rec(7, trace::KIND_SUBMISSION_START, 0, vec![]),
            rec(7, trace::KIND_SUBMISSION_BUFFER, 0x2000, vec![3]),
            // A second buffer of the gfx submission, after another queue's start: it belongs to the gfx queue's open submission.
            rec(g, trace::KIND_SUBMISSION_BUFFER, 0x3000, vec![4, 5, 6]),
            rec(g, trace::KIND_SUBMISSION_START, 1, vec![]),
            rec(g, trace::KIND_SUBMISSION_BUFFER, 0x4000, vec![7]),
        ];
        let plan = feed_plan(&records, &[]).unwrap();
        assert_eq!(
            plan.subs,
            vec![
                Sub { queue: g, bufs: vec![(0x1000, 2), (0x3000, 3)] },
                Sub { queue: 7, bufs: vec![(0x2000, 1)] },
                Sub { queue: g, bufs: vec![(0x4000, 1)] },
            ]
        );
        // The words: kinds 0 and 1, in file order, little endian.
        assert_eq!(plan.words.iter().map(|w| w.0).collect::<Vec<_>>(), vec![0x9000, 0x1000, 0x2000, 0x3000, 0x4000]);
        assert_eq!(plan.words[1].1, vec![1, 0, 0, 0, 2, 0, 0, 0]);
        // A buffer of a queue no START opened: stop by name.
        let orphan = vec![rec(9, trace::KIND_SUBMISSION_BUFFER, 0x5000, vec![1])];
        assert_eq!(feed_plan(&orphan, &[]).unwrap_err().name, STOP_BUFFER_WITHOUT_START);
        // No record: no submission (must change nothing).
        assert_eq!(feed_plan(&[], &[]).unwrap(), FeedPlan::default());
    }

    #[test]
    fn a_cpu_page_version_is_due_before_the_submission_it_first_applies_to() {
        let g = crate::gpu::GFX;
        let starts: Vec<Record> = (0..3).flat_map(|k| [rec(g, trace::KIND_SUBMISSION_START, k, vec![]), rec(g, trace::KIND_SUBMISSION_BUFFER, 0x1000 * (k + 1), vec![1])]).collect();
        let vers = vec![ver(0x5000, 0, 1, 1), ver(0x5000, 2, u32::MAX, 2), ver(0x6000, 2, 2, 3), ver(0x7000, 3, 3, 4), ver(0x8000, 9, 9, 5)];
        let plan = feed_plan(&starts, &vers).unwrap();
        assert_eq!(plan.due, vec![vec![0], vec![], vec![1, 2]]);
        assert_eq!(plan.unused_versions, 2, "versions past the last submission are never due");
    }

    // ---- observing, settling, and the waits

    fn q(id: u32, submitted: u64, done: u64, blocked: bool) -> QueueObs {
        QueueObs { id, submitted, done, blocked }
    }

    fn obs(queues: Vec<QueueObs>, busy: bool, flips: u64) -> Obs {
        Obs { queues, slots_busy: busy, flips }
    }

    #[test]
    fn the_state_of_the_engine_is_idle_quiet_or_busy() {
        assert_eq!(state_of(&obs(vec![], false, 0)), State::Idle, "no queue: idle");
        assert_eq!(state_of(&obs(vec![q(1, 2, 2, false), q(2, 0, 0, false)], false, 0)), State::Idle);
        assert_eq!(state_of(&obs(vec![q(1, 2, 2, false)], true, 0)), State::Busy, "a slot that holds work: busy");
        assert_eq!(state_of(&obs(vec![q(1, 2, 1, false)], false, 0)), State::Busy, "a queue that has not finished and is not blocked: busy");
        assert_eq!(state_of(&obs(vec![q(1, 2, 1, true), q(2, 3, 3, false)], false, 0)), State::Quiet(vec![1]));
        assert_eq!(state_of(&obs(vec![q(1, 2, 1, true), q(2, 3, 1, true)], false, 0)), State::Quiet(vec![1, 2]));
        assert_eq!(state_of(&obs(vec![q(1, 2, 1, true), q(2, 3, 1, false)], false, 0)), State::Busy, "one blocked and one moving: busy");
        assert_eq!(state_of(&obs(vec![q(1, 2, 1, true)], true, 0)), State::Busy, "a blocked reader while a slot works: busy");
        // A finished queue that is flagged blocked (a stale flag) is not blocked: done == submitted.
        assert_eq!(state_of(&obs(vec![q(1, 2, 2, true)], false, 0)), State::Idle);
    }

    #[test]
    fn settling_needs_the_same_observation_every_time_and_a_changed_one_starts_over() {
        let mut s = Settle::default();
        let a = obs(vec![q(1, 2, 1, true)], false, 0);
        for i in 1..SETTLE_OBSERVATIONS {
            assert!(!s.settled(&a), "observation {i}");
        }
        assert!(s.settled(&a));
        assert!(s.settled(&a), "and it stays settled while nothing changes");
        // Anything that moves starts the count again: a done count, a blocked flag, a flip, a slot.
        for b in [obs(vec![q(1, 2, 2, true)], false, 0), obs(vec![q(1, 2, 1, false)], false, 0), obs(vec![q(1, 2, 1, true)], false, 1), obs(vec![q(1, 2, 1, true)], true, 0)] {
            let mut s = Settle::default();
            for _ in 0..SETTLE_OBSERVATIONS - 1 {
                s.settled(&a);
            }
            assert!(!s.settled(&b), "{b:?}");
            assert_eq!(s.same, 1);
        }
    }

    /// A scripted engine: submissions are taken one per `pause` (the queue named in `blocks_at` is taken by its reader but stays at its wait),
    /// the flip is taken when the gfx queue takes a submission, and `progress` gives another queue that keeps moving for that many pauses.
    struct Fake {
        log: RefCell<Vec<String>>,
        st: RefCell<FakeState>,
        pauses: RefCell<u64>,
    }

    struct FakeState {
        /// (queue, submitted, done, blocked) by id.
        queues: Vec<QueueObs>,
        pending: Vec<u32>,
        /// This queue's next submission blocks its reader at a wait forever.
        blocks_queue: Option<u32>,
        /// The queue that takes a flip when it takes a submission.
        flips_on: Option<u32>,
        flips: u64,
        /// A queue that moves (done grows) for this many more pauses.
        moving: Option<(u32, u64)>,
        slots_busy: bool,
        unwritable: Vec<u64>,
    }

    impl Fake {
        fn new(queues: &[u32]) -> Fake {
            Fake {
                log: RefCell::new(Vec::new()),
                st: RefCell::new(FakeState { queues: queues.iter().map(|&id| q(id, 0, 0, false)).collect(), pending: Vec::new(), blocks_queue: None, flips_on: Some(crate::gpu::GFX), flips: 0, moving: None, slots_busy: false, unwritable: Vec::new() }),
                pauses: RefCell::new(0),
            }
        }
        fn log(&self) -> Vec<String> {
            self.log.borrow().clone()
        }
    }

    impl Engine for Fake {
        fn observe(&self) -> Obs {
            let s = self.st.borrow();
            Obs { queues: s.queues.clone(), slots_busy: s.slots_busy, flips: s.flips }
        }
        fn intake(&self, queue: u32, bufs: Vec<(u64, u32)>) {
            let mut s = self.st.borrow_mut();
            let done: u64 = s.queues.iter().map(|q| q.done).sum();
            let submitted: u64 = s.queues.iter().map(|q| q.submitted).sum();
            self.log.borrow_mut().push(format!("intake q{queue:x} {:#x} (done {done} of {submitted})", bufs[0].0));
            s.queues.iter_mut().find(|x| x.id == queue).unwrap().submitted += 1;
            s.pending.push(queue);
        }
        fn write(&self, addr: u64, bytes: &[u8]) -> bool {
            let s = self.st.borrow();
            let done: u64 = s.queues.iter().map(|q| q.done).sum();
            let submitted: u64 = s.queues.iter().map(|q| q.submitted).sum();
            let blocked: Vec<u32> = s.queues.iter().filter(|q| q.blocked).map(|q| q.id).collect();
            if s.unwritable.contains(&addr) {
                return false;
            }
            self.log.borrow_mut().push(format!("write {addr:#x} fill {} (done {done} of {submitted}, blocked {blocked:?})", bytes[0]));
            true
        }
        fn pause(&self) {
            *self.pauses.borrow_mut() += 1;
            let mut s = self.st.borrow_mut();
            if let Some((id, left)) = s.moving {
                if left == 0 {
                    s.moving = None;
                    s.queues.iter_mut().find(|x| x.id == id).unwrap().done += 1;
                } else {
                    s.moving = Some((id, left - 1));
                    return;
                }
            }
            if let Some(queue) = s.pending.first().copied() {
                s.pending.remove(0);
                if s.blocks_queue == Some(queue) {
                    s.queues.iter_mut().find(|x| x.id == queue).unwrap().blocked = true;
                } else {
                    s.queues.iter_mut().find(|x| x.id == queue).unwrap().done += 1;
                    if s.flips_on == Some(queue) {
                        s.flips += 1;
                    }
                }
            }
        }
    }

    fn sub(queue: u32, base: u64) -> Sub {
        Sub { queue, bufs: vec![(base, 4)] }
    }

    fn plan_of(subs: Vec<Sub>, due: Vec<Vec<usize>>) -> FeedPlan {
        FeedPlan { subs, words: Vec::new(), due, unused_versions: 0 }
    }

    #[test]
    fn installed_versions_follow_the_player_store_and_expire_across_a_gap() {
        use crate::gpu::native_frame::{compute::GuestRange, effects::{Host, SparseHost}, lr::host::testing::save_with};
        struct Feed(Fake, ReplayHost, Arc<SparseHost>, RefCell<Vec<Option<u32>>>);
        impl Engine for Feed {
            fn version_host(&self) -> Option<&ReplayHost> { Some(&self.1) }
            fn observe(&self) -> Obs { self.0.observe() }
            fn pause(&self) { self.0.pause() }
            fn intake(&self, queue: u32, bufs: Vec<(u64, u32)>) {
                let read = GuestRange { base: 0x5020, len: 20 };
                self.3.borrow_mut().push(self.1.save_hole(read).is_none().then(|| self.1.rd32(read.base)));
                self.0.intake(queue, bufs);
            }
            fn write(&self, addr: u64, bytes: &[u8]) -> bool {
                if !self.0.write(addr, bytes) { return false }
                for (i, b) in bytes.chunks_exact(4).enumerate() {
                    self.2.wr32(addr + i as u64 * 4, u32::from_le_bytes(b.try_into().unwrap()));
                }
                true
            }
        }
        let g = crate::gpu::GFX;
        let (save, dir) = save_with("lr-version-feed", "hole.0.0=cpu_rewrote_between_reads 5000\n", true);
        let inner = Arc::new(SparseHost::new());
        let h = ReplayHost::over(inner.clone(), save, 0).unwrap();
        let versions = [ver(0x5000, 0, 0, 1), ver(0x5000, 2, 2, 2)];
        h.watch_versions(&versions, Some(&[]), &[]);
        let e = Feed(Fake::new(&[g]), h, inner, RefCell::new(Vec::new()));
        let plan = plan_of(vec![sub(g, 0x1000), sub(g, 0x2000), sub(g, 0x3000)], vec![vec![0], vec![], vec![1]]);
        assert_eq!(play_frame(&e, &plan, &versions, 0).unwrap(), FrameEnd::Flip);
        assert_eq!(*e.3.borrow(), [Some(0x01010101), None, Some(0x02020202)]);
        drop(e);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_player_feeds_one_intake_per_submission_in_order_and_writes_a_version_only_when_every_earlier_submission_is_done() {
        let g = crate::gpu::GFX;
        let e = Fake::new(&[g, 7]);
        let versions = vec![ver(0x5000, 0, 1, 1), ver(0x5000, 2, u32::MAX, 2)];
        let plan = plan_of(vec![sub(g, 0x1000), sub(7, 0x2000), sub(g, 0x3000)], vec![vec![0], vec![], vec![1]]);
        let end = play_frame(&e, &plan, &versions, 0).unwrap();
        assert_eq!(end, FrameEnd::Flip);
        assert_eq!(
            e.log(),
            vec![
                // Version 0 is due before the first submission: nothing is outstanding.
                "write 0x5000 fill 1 (done 0 of 0, blocked [])",
                "intake qffffffff 0x1000 (done 0 of 0)",
                "intake q7 0x2000 (done 0 of 1)",
                // Version 1 is due before the third submission: both earlier ones are done first.
                "write 0x5000 fill 2 (done 2 of 2, blocked [])",
                "intake qffffffff 0x3000 (done 2 of 2)",
            ]
        );
    }

    #[test]
    fn a_page_write_is_not_held_for_ever_by_a_reader_blocked_on_the_cpu_and_an_unwritable_page_stops_by_name() {
        let g = crate::gpu::GFX;
        let e = Fake::new(&[g, 7]);
        e.st.borrow_mut().blocks_queue = Some(7);
        let versions = vec![ver(0x5000, 1, 1, 9)];
        let plan = plan_of(vec![sub(7, 0x2000), sub(g, 0x3000)], vec![vec![], vec![0]]);
        // Queue 7 is blocked at a wait the CPU's page write could release: the engine is quiet, so the player writes (it is that CPU).
        let end = play_frame(&e, &plan, &versions, 0).unwrap();
        assert_eq!(end, FrameEnd::Quiescent(vec![7]), "the gfx queue took its flip, the blocked queue never finishes");
        assert!(e.log().contains(&"write 0x5000 fill 9 (done 0 of 1, blocked [7])".to_string()), "{:?}", e.log());
        // A page no mapped run holds.
        let e = Fake::new(&[g]);
        e.st.borrow_mut().unwritable.push(0x5000);
        let err = play_frame(&e, &plan_of(vec![sub(g, 0x1000)], vec![vec![0]]), &[ver(0x5000, 0, 0, 1)], 0).unwrap_err();
        assert_eq!(err.name, STOP_CPUV_UNWRITABLE);
        assert!(e.log().is_empty(), "nothing was fed after the stop");
    }

    #[test]
    fn quiescence_needs_everything_blocked_and_done_and_nothing_to_feed_and_any_moving_queue_keeps_the_wait() {
        let g = crate::gpu::GFX;
        // All blocked + all done + nothing to feed: the frame ends, naming the blocked queue.
        let e = Fake::new(&[g, 7, 8]);
        e.st.borrow_mut().blocks_queue = Some(8);
        let plan = plan_of(vec![sub(g, 0x1000), sub(8, 0x2000)], vec![vec![], vec![]]);
        assert_eq!(play_frame(&e, &plan, &[], 0).unwrap(), FrameEnd::Quiescent(vec![8]));
        // The same, with another queue that keeps moving for a long while: the wait goes on until it stops (never before it).
        let e = Fake::new(&[g, 7, 8]);
        {
            let mut s = e.st.borrow_mut();
            s.blocks_queue = Some(8);
            s.queues.iter_mut().find(|x| x.id == 7).unwrap().submitted = 1;
            s.moving = Some((7, 300));
        }
        let plan = plan_of(vec![sub(g, 0x1000), sub(8, 0x2000)], vec![vec![], vec![]]);
        assert_eq!(play_frame(&e, &plan, &[], 0).unwrap(), FrameEnd::Quiescent(vec![8]));
        assert!(*e.pauses.borrow() >= 300 + u64::from(SETTLE_OBSERVATIONS) - 1, "only after the moving queue was done and the quiet settled: {} pauses", e.pauses.borrow());
        assert_eq!(e.st.borrow().queues.iter().find(|x| x.id == 7).unwrap().done, 1);
        // A slot that still holds work keeps a blocked engine from being quiet.
        let e = Fake::new(&[g, 8]);
        {
            let mut s = e.st.borrow_mut();
            s.blocks_queue = Some(8);
            s.slots_busy = true;
        }
        e.st.borrow_mut().slots_busy = false;
        e.intake(8, vec![(0x2000, 4)]);
        e.pause();
        assert_eq!(state_of(&e.observe()), State::Quiet(vec![8]));
        e.st.borrow_mut().slots_busy = true;
        assert_eq!(state_of(&e.observe()), State::Busy);
    }

    #[test]
    fn the_frame_ends_when_the_flip_was_taken_and_everything_is_done_and_never_before() {
        let g = crate::gpu::GFX;
        // The gfx queue takes its submission (and the flip) while a compute queue still works: the frame goes on.
        let e = Fake::new(&[g, 7]);
        e.st.borrow_mut().moving = Some((7, 40));
        e.st.borrow_mut().queues.iter_mut().find(|x| x.id == 7).unwrap().submitted = 1;
        let end = play_frame(&e, &plan_of(vec![sub(g, 0x1000)], vec![vec![]]), &[], 0).unwrap();
        assert_eq!(end, FrameEnd::Flip);
        assert!(*e.pauses.borrow() >= 40, "the flip was seen early; the frame waited for the compute queue");
        // Flips counted before the frame do not count: a frame that takes no new flip ends by name once the engine is idle and settled.
        let e = Fake::new(&[g]);
        e.st.borrow_mut().flips = 5;
        e.st.borrow_mut().flips_on = None;
        let err = play_frame(&e, &plan_of(vec![sub(g, 0x1000)], vec![vec![]]), &[], 5).unwrap_err();
        assert_eq!(err.name, STOP_NO_FLIP);
        // With the flip counted from the frame's own base it ends.
        let e = Fake::new(&[g]);
        e.st.borrow_mut().flips = 5;
        assert_eq!(play_frame(&e, &plan_of(vec![sub(g, 0x1000)], vec![vec![]]), &[], 5).unwrap(), FrameEnd::Flip);
        // A START with no buffers feeds nothing.
        let e = Fake::new(&[g]);
        let empty = FeedPlan { subs: vec![Sub { queue: g, bufs: vec![] }, sub(g, 0x1000)], words: vec![], due: vec![vec![], vec![]], unused_versions: 0 };
        assert_eq!(play_frame(&e, &empty, &[], 0).unwrap(), FrameEnd::Flip);
        assert_eq!(e.log().len(), 1);
    }

    // ---- the session

    fn times() -> Times {
        Times { wall_ns: 16_500_000, gpu_ns: [0; MAX_QUEUES], gpu_batches: [0; MAX_QUEUES], flips_begun: 1, flips_read: 0, busy: [Busy::Absent; ROLES], process_cpu_us: None, mark: Mark::Cold }
    }

    /// A session whose every step is logged; each frame counts what its number says.
    struct FakeSteps {
        log: Vec<String>,
        /// A frame that fails to play: (frame, failure).
        fail_at: Option<(usize, Failure)>,
        quiet_at: Option<usize>,
        carry_stop: Option<usize>,
        frame: usize,
    }

    impl FakeSteps {
        fn new() -> FakeSteps {
            FakeSteps { log: Vec::new(), fail_at: None, quiet_at: None, carry_stop: None, frame: 0 }
        }
    }

    impl Steps for FakeSteps {
        fn snapshot(&mut self) -> Snapshot {
            self.log.push("snapshot".into());
            count::snapshot()
        }
        fn setup(&mut self, first: usize, last: usize, cold: bool) -> Result<Vec<String>, Failure> {
            self.log.push(format!("setup {first} {last} {cold}"));
            Ok(vec!["# header".to_string()])
        }
        fn carry(&mut self, m: usize) -> Result<Vec<String>, Failure> {
            self.log.push(format!("carry {m}"));
            if self.carry_stop == Some(m) {
                return Err(Stop { name: "carry_cpu_pages_unknown", detail: "x".into() }.into());
            }
            // The carry counts a name in the frame it feeds.
            count::note_holes("carry_page_gpu_written", m as u64);
            Ok(vec![format!("carry frame {m}")])
        }
        fn arm(&mut self, m: usize, recording: bool, picture: Option<u64>) {
            self.log.push(format!("arm {m} recording {recording} picture {picture:?}"));
        }
        fn start_clock(&mut self) {
            self.log.push("start_clock".into());
        }
        fn play(&mut self, m: usize) -> Result<FrameEnd, Failure> {
            self.log.push(format!("play {m}"));
            self.frame = m;
            if let Some((f, e)) = self.fail_at.take() {
                if f == m {
                    return Err(e);
                }
                self.fail_at = Some((f, e));
            }
            // Each frame runs (m + 1) clean draws and one refused one.
            for _ in 0..=m {
                count::note_draw(true);
            }
            count::note_draw(false);
            count::note_hole("a_refusal");
            Ok(if self.quiet_at == Some(m) { FrameEnd::Quiescent(vec![3, 4]) } else { FrameEnd::Flip })
        }
        fn blocked_wait(&self, queue: u32) -> Option<submit::WaitReq> {
            (queue == 3).then_some(submit::WaitReq { addr: 0x1000, wide: false, func: 3, reference: 7, mask: 0xff })
        }
        fn stop_clock(&mut self) -> Times {
            self.log.push("stop_clock".into());
            times()
        }
        fn finish(&mut self, m: usize, judged: bool) -> Vec<String> {
            self.log.push(format!("finish {m} judged {judged}"));
            vec![]
        }
        fn holes(&self, m: usize) -> Vec<(String, u64)> {
            vec![(format!("hole_of_frame_{m}"), 0x1000 * (m as u64 + 1))]
        }
        fn footer(&mut self) -> Vec<String> {
            self.log.push("footer".into());
            vec!["store refusals".to_string()]
        }
    }

    fn session(steps: &mut FakeSteps, first: usize, last: usize, cold: bool) -> (Ended, Vec<String>) {
        let mut out = Vec::new();
        let e = run_session(steps, first, last, cold, &mut |l| out.push(l.to_string()));
        (e, out)
    }

    #[test]
    fn a_session_plays_frames_zero_to_n_in_order_with_one_carry_one_clock_and_one_census_delta_per_frame_and_frame_n_last() {
        let mut s = FakeSteps::new();
        let (end, out) = session(&mut s, 0, 3, false);
        assert_eq!(end, Ended::Done);
        let steps: Vec<&str> = s.log.iter().map(String::as_str).collect();
        assert_eq!(
            steps,
            vec![
                "snapshot",
                "setup 0 3 false",
                "arm 0 recording true picture None",
                "start_clock",
                "play 0",
                "stop_clock",
                "finish 0 judged false",
                "snapshot",
                "carry 1",
                "arm 1 recording true picture None",
                "start_clock",
                "play 1",
                "stop_clock",
                "finish 1 judged false",
                "snapshot",
                "carry 2",
                "arm 2 recording true picture None",
                "start_clock",
                "play 2",
                "stop_clock",
                "finish 2 judged false",
                "snapshot",
                "carry 3",
                // The judged frame: no recording, its picture wanted.
                "arm 3 recording false picture Some(3)",
                "start_clock",
                "play 3",
                "stop_clock",
                "finish 3 judged true",
                "snapshot",
                "footer",
            ]
        );
        // The report: header, then per frame the carry line, the save's hole line, the two census lines and the live_time line; frame 3 last.
        let census: Vec<&String> = out.iter().filter(|l| l.contains("native issue:")).collect();
        assert_eq!(census.len(), 4);
        // The rcount delta of each frame: its own draws and holes, and the carry's name in the frame it fed.
        assert_eq!(census[0].as_str(), "frame 0: native issue: 1 holes (a_refusal 1), 2 draws and 0 dispatches");
        assert_eq!(census[3].as_str(), "frame 3: native issue: 4 holes (a_refusal 1, carry_page_gpu_written 3), 5 draws and 0 dispatches");
        assert_eq!(out.first().map(String::as_str), Some("# header"));
        assert_eq!(out.last().map(String::as_str), Some("store refusals"));
        let marks: Vec<&str> = out.iter().filter(|l| l.starts_with("live_time")).map(|l| l.rsplit(' ').next().unwrap()).collect();
        assert_eq!(marks, vec!["cold", "warmup", "warmup", "warm"]);
        let pos = |needle: &str| out.iter().position(|l| l.contains(needle)).unwrap();
        assert!(pos("carry frame 1") < pos("frame 1: native issue"), "the carry line comes before its frame's lines");
        assert!(pos("save_hole hole_of_frame_3 0x4000 (named by the save tool)") < pos("frame 3: draws ran clean"), "the save's hole lines come first");
        assert!(pos("frame 3: native issue") < pos("live_time frame 3"), "then the census, then the time line");
        assert!(out.iter().position(|l| l.starts_with("live_time frame 2")).unwrap() < out.iter().position(|l| l.starts_with("frame 3: draws")).unwrap(), "frame n's lines are printed last");
    }

    #[test]
    fn a_cold_session_plays_frame_n_alone_with_no_carry_and_marks_it_cold() {
        let mut s = FakeSteps::new();
        let (end, out) = session(&mut s, 3, 3, true);
        assert_eq!(end, Ended::Done);
        assert!(!s.log.iter().any(|l| l.starts_with("carry")), "{:?}", s.log);
        assert_eq!(s.log.iter().filter(|l| l.starts_with("play")).count(), 1);
        assert!(s.log.contains(&"arm 3 recording false picture Some(3)".to_string()));
        let line = out.iter().find(|l| l.starts_with("live_time frame 3")).unwrap();
        assert!(line.ends_with(" cold"), "{line}");
        // The marks: a frame played alone is cold whatever its place; the first of a session is cold, the last warm, the others warmup.
        assert_eq!((mark_of(3, 3, 3, true), mark_of(0, 0, 0, false), mark_of(0, 0, 3, false)), (Mark::Cold, Mark::Cold, Mark::Cold));
        assert_eq!((mark_of(1, 0, 3, false), mark_of(2, 0, 3, false), mark_of(3, 0, 3, false)), (Mark::Warmup, Mark::Warmup, Mark::Warm));
    }

    #[test]
    fn a_stop_in_a_frame_before_the_last_ends_the_session_with_its_name_and_frame() {
        // A stop while a frame plays.
        let mut s = FakeSteps::new();
        s.fail_at = Some((1, Failure::Stop(Stop { name: STOP_NO_FLIP, detail: "d".into() })));
        let (end, out) = session(&mut s, 0, 3, false);
        assert_eq!(end, Ended::Stopped { frame: 1, stop: Stop { name: STOP_NO_FLIP, detail: "d".into() } });
        assert_eq!(s.log.iter().filter(|l| l.starts_with("play")).count(), 2, "frame 1 was played, frames 2 and 3 were not");
        assert!(!s.log.contains(&"footer".to_string()));
        assert!(out.iter().any(|l| l.starts_with("frame 0: native issue")) && !out.iter().any(|l| l.starts_with("frame 1: native issue")));
        // A stop in the carry into a frame.
        let mut s = FakeSteps::new();
        s.carry_stop = Some(2);
        let (end, _) = session(&mut s, 0, 3, false);
        assert!(matches!(end, Ended::Stopped { frame: 2, ref stop } if stop.name == "carry_cpu_pages_unknown"), "{end:?}");
        assert!(!s.log.contains(&"play 2".to_string()));
        // An error of the run is not a stop.
        let mut s = FakeSteps::new();
        s.fail_at = Some((0, Failure::Error("Vulkan: x".into())));
        let (end, _) = session(&mut s, 0, 1, false);
        assert_eq!(end, Ended::Failed("Vulkan: x".into()));
    }

    #[test]
    fn a_frame_that_ends_by_quiescence_names_the_wait_per_blocked_queue_and_ends_the_session_unless_it_is_the_last() {
        // Before the last frame: its lines are printed (with the names counted), then the session ends: the blocked readers take nothing later.
        let mut s = FakeSteps::new();
        s.quiet_at = Some(1);
        let (end, out) = session(&mut s, 0, 3, false);
        assert!(matches!(end, Ended::Stopped { frame: 1, ref stop } if stop.name == WAIT_WORD_UNFOUND), "{end:?}");
        let line = out.iter().find(|l| l.starts_with("frame 1: native issue")).unwrap();
        assert!(line.contains("wait_word_unfound 2"), "one name per blocked queue: {line}");
        assert_eq!(out.iter().filter(|l| l.contains("blocked wait queue=")).count(), 1);
        assert!(out.iter().any(|l| l == "frame 1: blocked wait queue=0x3 label=0x1000 wide=false func=3 reference=0x7 mask=0xff"));
        // At the last frame: the session is done, the names are in its census.
        let mut s = FakeSteps::new();
        s.quiet_at = Some(3);
        let (end, out) = session(&mut s, 0, 3, false);
        assert_eq!(end, Ended::Done);
        assert!(out.iter().find(|l| l.starts_with("frame 3: native issue")).unwrap().contains("wait_word_unfound 2"));
        // A frame that ends by its flip names nothing.
        let mut s = FakeSteps::new();
        let (_, out) = session(&mut s, 0, 0, false);
        assert!(!out.iter().any(|l| l.contains("wait_word_unfound")));
    }

    #[test]
    fn the_frame_report_has_the_save_hole_lines_the_two_census_lines_and_the_live_time_line() {
        let mut delta = Snapshot::default();
        delta.draws_clean = 3;
        delta.draws_refused = 1;
        delta.dispatches_clean = 2;
        delta.holes.insert("some_hole", 4);
        let holes = vec![("cpu_write_during_frame".to_string(), 0x2000_0123u64), ("target_dcc".to_string(), 0x6000_0000)];
        let lines = frame_lines(3, &holes, &delta, &times().marked(Mark::Warm));
        assert_eq!(
            lines,
            vec![
                "save_hole cpu_write_during_frame 0x20000123 (named by the save tool)".to_string(),
                "save_hole target_dcc 0x60000000 (named by the save tool)".to_string(),
                "frame 3: draws ran clean 3, ran tainted 0, refused 1; dispatches ran clean 2, ran tainted 0, refused 0".to_string(),
                "frame 3: native issue: 4 holes (some_hole 4), 4 draws and 2 dispatches".to_string(),
                time::fmt_line(3, &times().marked(Mark::Warm)),
            ]
        );
        assert!(lines[4].starts_with("live_time frame 3 wall_ms 16.500") && lines[4].ends_with(" warm"));
        // A frame with no holes in the save and nothing counted: only the census and time lines.
        let lines = frame_lines(0, &[], &Snapshot::default(), &times());
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[1], "frame 0: native issue: 0 holes (), 0 draws and 0 dispatches");
    }

    #[test]
    fn the_store_refusals_come_from_the_live_row() {
        let row = "NFRAME LIVE imports=1 store_refused_graphics=7 store_refused_compute=2 other=3";
        assert_eq!(store_refusals_line(Some(row)), "store refusals (live row): graphics 7, compute 2");
        assert_eq!(store_refusals_line(Some("NFRAME LIVE imports=1")), "store refusals (live row): not reported");
        assert_eq!(store_refusals_line(None), "store refusals (live row): not reported");
    }

    #[test]
    fn every_saved_block_is_mapped_writable_so_every_run_is_in_the_device_run_table() {
        use crate::gpu::native_frame::importrule::Class;
        // Q1: the save holds no class; the player's one protection reads as writable (no read-only copy, no code page), whatever the block.
        assert_eq!(Class::of_prot(SAVED_PROT), Some(Class::Writable));
        assert_eq!(SAVED_PROT & 7, 3, "CPU read and write, no execute");
        assert_ne!(SAVED_PROT & (crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE), 0);
    }

    #[test]
    fn a_frame_without_saved_registers_names_the_hole_and_one_with_registers_names_nothing() {
        use crate::gpu::native_frame::savefmt::RegSeed;
        assert_eq!(regs_hole(&None), Some(HOLE_REGS_NOT_SAVED));
        assert_eq!(regs_hole(&Some(Vec::<(u32, RegSeed)>::new())), None, "a frame whose save lists no queue is still a saved frame: nothing named (must change nothing)");
    }

    #[test]
    fn the_second_forms_wait_once_the_store_is_loaded_and_the_call_refuses_before() {
        // (In a process that has built no engine: the engine is built once per process, by the player.)
        if !live::installed() {
            assert!(make_forms_wait().unwrap_err().contains("not loaded"));
        }
    }

    #[test]
    fn a_session_plays_frames_zero_to_n_or_n_alone() {
        assert_eq!(session_frames(3, false), (0, 3));
        assert_eq!(session_frames(3, true), (3, 3));
        assert_eq!(session_frames(0, false), (0, 0));
        assert_eq!(session_frames(0, true), (0, 0));
    }

    #[test]
    fn registrations_are_made_once_per_pair_and_a_later_frame_registers_only_new_pairs() {
        let mut known = BTreeSet::new();
        assert_eq!(new_pairs(&mut known, &[(1, 2), (3, 4)]), vec![(1, 2), (3, 4)]);
        assert_eq!(new_pairs(&mut known, &[(1, 2), (5, 6), (3, 4)]), vec![(5, 6)]);
        assert_eq!(new_pairs(&mut known, &[(1, 2)]), vec![], "nothing new, nothing registered (must change nothing)");
        assert_eq!(known.len(), 3);
        // The same header with another code address is another pair.
        assert_eq!(new_pairs(&mut known, &[(1, 9)]), vec![(1, 9)]);
    }
}
