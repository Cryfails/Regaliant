//! M3 slice 1 (live): the replay's seam consumers record into the live queues' command streams.
//!
//! Today a live native reader runs nothing: its dispatches are only counted (`recorded=0`). Here the readback compute
//! (`SeamCompute`) runs live, through the same seam the saved-frame replay uses, with these replaced:
//!
//! * [`LiveArena`] is the seam's [`Arena`] over the game's own memory, in place. `locate` gives a coherent import window
//!   (`Ctx::import_host_coherent`, the alias rule of the old core's `import_once` ported, not called). `read` reads the game's
//!   bytes, with an overlay of the CP words not yet published, and refuses a word a pending GPU write has not published
//!   (`desc_block_gpu_written`): no CPU read of GPU memory decides what to bind. `save_hole` is None.
//! * [`SpineRecorder`] is the seam's [`Recorder`] of one game queue: its command buffer is the queue's open batch
//!   (`Spine::open_cmd_new`), its hazards are the replay's (`issue/barrier.rs`) keyed by guest address, and it never reads
//!   anything back (`live_no_read_back`).
//! * [`LiveDispatch`] and [`LiveDraws`] are the sched.rs adapters with no baton and no read back. A draw is not run in
//!   slice 1: its writes go on the shared unrun book through the draw lane's skip path, named `live_draw_not_run`.
//!
//! Everything is off unless `DS_NATIVE_STORE` names the shader store root (and the native frame is selected): with it unset
//! [`install`] changes nothing and the reader runs as before.
//!
//! Visibility (Vulkan 1.3, synchronization2): a batch ends with a memory dependency to the HOST stage
//! (`submit::device::set_host_barrier`), and a window is only of a host-coherent memory type, so a GPU write is visible
//! to the game's CPU once the completion thread has seen the batch's value. A label the game waits on is written by the
//! CPU after that (`submit/mod.rs`), never before the work it follows.

use super::compute::{At, ComputeSlotSource, CsGpu, DispatchPacket, DispatchSink, GuestRange, SeamCompute, Verdict, refusal};
use super::draw::DrawLane;
use super::effects::{FlipInfo, Host, LiveCp, LiveHost, StreamWords, Words};
use super::imagelife::{BindlessReach, ImageLife, Need, Refuse};
use super::live_draw::{self, RenderLeaf};
use super::live_ring::LiveRings;
use super::lr::count;
use crate::gpu::native_pass::draw_sites;
use super::issue::arena::{DevRun, DeviceRuns};
use super::issue::barrier::{ClearEvidence, Hazards, Held as DepthPattern, ImageIntent, ImgStep, Initialize, Steps as ImageSteps, Subresources, Unbounded, note_layout, record_step, record_steps};
use super::issue::seam::{FillPoint, FillStart, LiveTextureMemory, RangeMark, RecordedFill};
use super::issue::seam::{Arena, BufRef, CompareFacts, Ctx, DispatchConsumer, DumpFacts, FrameStart, Hole, HoleSink, ImageStore, ImageUse, ImageUses, Io, LiveBook, Recorder, ShaderStore, Span, Surface, Unrun, UnrunBook, Use, hole};
use super::lockstat::{self, Counts, Flight, InCall};
use super::reader::{CommandCtx, CommandHook, Reader};
use super::savefmt::RegSeed;
use super::regs::Regs;
use super::submit::{MAX_QUEUES, Spine, Stop};
use super::submit::pending::{GPU_READ_OF_PENDING_CP_EFFECT, ReadRefusal};
use ash::vk::{self, Handle};
use parking_lot::Mutex;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use write_claims::{OutputList, ReservationBook};

mod mask_word_stop;
mod refusal_census;
mod stream_row;
pub(super) mod visibility;
pub(super) mod write_claims;

/// Refusal and hole names of the live engine. Stable: the boot's scorer matches them.
pub mod name {
    /// A window of the game's memory can only be imported as a host memory type that is not coherent.
    pub const IMPORT_NOT_COHERENT: &str = "import_not_coherent";
    /// The driver refused to import the window (the error is logged).
    pub const IMPORT_FAILED: &str = "live_import_failed";
    /// More windows than the engine keeps.
    pub const IMPORT_LIMIT: &str = "live_import_limit";
    /// The range is code (executable pages): the GPU never reads it (`importrule`).
    pub const IMPORT_CODE_PAGES: &str = super::super::importrule::IMPORT_CODE_PAGES;
    /// The range crosses from one class of memory (writable, read-only, code) to another: no one buffer holds it (`importrule`).
    pub const IMPORT_MIXED_PROTECTION: &str = super::super::importrule::IMPORT_MIXED_PROTECTION;
    /// The live recorder never reads GPU memory back.
    pub const LIVE_NO_READ_BACK: &str = "live_no_read_back";
    /// A draw: slice 1 does not run draws.
    pub const LIVE_DRAW_NOT_RUN: &str = "live_draw_not_run";
    /// The queue's draw lane could not be made (the device refused its objects): the draw is not run and may have written anywhere.
    pub const LIVE_DRAW_LANE_UNAVAILABLE: &str = "live_draw_lane_unavailable";
    /// The unrun book's unknown writers of an earlier flip were forgotten at this flip (a named gap).
    pub const UNRUN_UNKNOWN_EARLIER_FLIP: &str = "unrun_unknown_earlier_flip";
    /// A descriptor word a pending GPU write covers: the CPU's bytes are not the device's yet, and no CPU read of GPU memory decides what to bind.
    pub const DESC_BLOCK_GPU_WRITTEN: &str = "desc_block_gpu_written";
    /// A draw the lane accepted that recorded no Vulkan call and left no claim of its own: nothing proves it drew. Owner G487: the draw is a
    /// command that ran, counted unproven by this name; it raises no unknown writer.
    pub const DRAW_NO_CALL_UNPROVEN: &str = "draw_no_call_unproven";
    /// A hook (the game's CPU read of a GPU result) timed out waiting for the native writer.
    pub const READBACK_WAIT_TIMEOUT: &str = "readback_wait_timeout";
    /// A CP operation behind recorded GPU work could not be put in the stream.
    pub const CP_NOT_RECORDED: &str = "live_cp_not_recorded";
    /// The game's CPU read GPU output whose newest writer was refused or skipped (a word book note no later native write cut), or may have
    /// been (an unknown writer raised since the last flip): the read is logged and counted (`cpu_read_unrun`) and the game reads the memory
    /// as it is (owner G485); `DS_LIVE_CPU_READ_STOP=1` makes it a STOP again.
    pub const CPU_READ_OF_UNRUN_OUTPUT: &str = "cpu_read_of_unrun_output";
    /// The detail `cpu_read_of_unrun_output` carries when the writer is an unknown one.
    pub const UNKNOWN_WRITER: &str = "unknown_writer";
    /// A hook's catch-up did not finish: a queue's reader had not taken every submission the game made before the read, within `gpu_stall`.
    pub const READBACK_READER_BEHIND: &str = "readback_reader_behind";
    /// A STOP's chain ended at a reader of a surface or range whose writer the live host never booked (no refused or skipped command
    /// is known to have fetched the surface for writing, or the book dropped it): a named gap, with the surface base.
    pub const WRITER_UNBOOKED: &str = "writer_unbooked";
    pub const WRITER_INPUT_UNKNOWN: &str = "writer_input_unknown";
    pub const WRITER_RANGE_UNBOOKED: &str = "writer_range_unbooked";
    pub const WRITER_CANDIDATE: &str = "writer_candidate";
    /// A STOP's chain ended at a writer that left the bounded refused-command ring.
    pub const WRITER_EVICTED: &str = "writer_evicted";
    /// A STOP's chain ended at a surface whose booked writer was replaced by a later command's (the book keeps the newest per surface).
    pub const WRITER_OVERWRITTEN: &str = "writer_overwritten";
    /// A STOP's chain ended at a refused reader that names no writer (nothing the books hold covers what it read).
    pub const WRITER_UNLINKED: &str = "writer_unlinked";
    /// A STOP's chain came back to a command it had already named.
    pub const WRITER_CYCLE: &str = "writer_cycle";
    /// A STOP's chain was cut at `MAX_CHAIN` steps.
    pub const WRITER_CHAIN_LIMIT: &str = "writer_chain_limit";
    /// A STOP's chain ended at a read the resource history refused under a blocking writer that no booking holds (the refusal was never booked,
    /// or the bounded command index lost it): named by that writer's command, so the next trace starts from it.
    pub const WRITER_BLOCKER_UNBOOKED: &str = "writer_blocker_unbooked";
}

/// The shader store root (`DS_NATIVE_STORE`): live consumers are installed only when it is set to a non-empty value.
pub fn store_path_from(value: Option<&str>) -> Option<PathBuf> {
    value.map(str::trim).filter(|v| !v.is_empty()).map(PathBuf::from)
}

// ---------------------------------------------------------------------------------------------
// Pending GPU writes and unpublished CP words
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct GpuWrite {
    start: u64,
    end: u64,
    slot: usize,
    /// The batch value the write completes at; it is pending until the queue's done count passes it.
    value: u64,
    seq: u64,
}

#[derive(Clone, Copy, Debug)]
struct CpWord {
    value: u32,
    slot: usize,
    /// The batch whose completion publishes the word to memory.
    batch: u64,
    seq: u64,
}

// A home stamp identifies a ledger entry. A separate handle identifies the declaration
// which survived until recording. Never infer one from the other or from queue progress.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClipSource {
    Cell { image: vk::Image, writer: u64, index: u32, view: vk::ImageView },
    Buffer(BufRef),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ClipBinding {
    range: GuestRange,
    source: ClipSource,
    slot: usize,
    batch: u64,
    cb: vk::CommandBuffer,
    map: u64,
    events: u64,
    cp: u64,
    backing: crate::mem::DirectBacking,
    // The CPU reset-ledger stamp: a writer-unproven backing holds only while
    // write watching shows no CPU write after it (`mem::cell_watch`).
    watch: u64,
}

impl ClipBinding {
    fn capture(spine: &Spine, range: GuestRange, source: ClipSource, slot: usize, batch: u64, cb: vk::CommandBuffer) -> Option<Self> {
        let end = range.base.checked_add(range.len)?;
        if range.len == 0 || (range.base | end) & 3 != 0 || slot >= MAX_QUEUES || batch == 0
            || cb == vk::CommandBuffer::null() || crate::mem::has_writable_import_alias(range.base, end)
        { return None; }
        let map = crate::mem::MAP_GEN.load(Ordering::Acquire);
        let events = super::copyfresh::global().latest();
        let watch = crate::mem::cell_watch::stamp();
        let backing = crate::mem::direct_backing(range.base, end)?;
        let cp = spine.clip_cp_stamp();
        let binding = Self { range, source, slot, batch, cb, map, events, cp, backing, watch };
        binding.current(spine, range).then_some(binding)
    }

    // An array view whose layers lie in separate direct allocations. Each
    // layer keeps its own physical backing; the view range only names them.
    fn capture_layers(spine: &Spine, range: GuestRange, count: u32, source: ClipSource, slot: usize, batch: u64,
        cb: vk::CommandBuffer) -> Option<(Self, Vec<crate::mem::DirectBacking>)> {
        let end = range.base.checked_add(range.len)?;
        if count < 2 || range.len == 0 || range.len % u64::from(count) != 0 || (range.base | end) & 3 != 0
            || slot >= MAX_QUEUES || batch == 0 || cb == vk::CommandBuffer::null()
            || crate::mem::has_writable_import_alias(range.base, end)
        { return None; }
        let stride = range.len / u64::from(count);
        if stride & 3 != 0 { return None; }
        let map = crate::mem::MAP_GEN.load(Ordering::Acquire);
        let events = super::copyfresh::global().latest();
        let watch = crate::mem::cell_watch::stamp();
        let runs = crate::mem::direct_backing_runs(map, &[(range.base, end)])?;
        let pieces = (0..u64::from(count)).map(|i| {
            let lo = range.base.checked_add(i.checked_mul(stride)?)?;
            let hi = lo.checked_add(stride)?;
            runs.iter().find(|run| run.guest <= lo && hi <= run.end())?.covering(lo, hi)
        }).collect::<Option<Vec<_>>>()?;
        let cp = spine.clip_cp_stamp();
        let binding = Self { range, source, slot, batch, cb, map, events, cp, backing: pieces[0], watch };
        pieces.iter().enumerate().all(|(i, &backing)| {
            let r = GuestRange { base: range.base + i as u64 * stride, len: stride };
            Self { range: r, backing, ..binding }.current(spine, r)
        }).then_some((binding, pieces))
    }

    // An array view no single capture took, judged layer by layer. A layer
    // without its own current direct backing is None: the command still
    // writes it, so it is cut and books nothing.
    fn capture_members(spine: &Spine, range: GuestRange, count: u32, source: ClipSource, slot: usize, batch: u64,
        cb: vk::CommandBuffer) -> Option<(Self, Vec<Option<crate::mem::DirectBacking>>)> {
        let end = range.base.checked_add(range.len)?;
        if count < 2 || range.len == 0 || range.len % u64::from(count) != 0 || (range.base | end) & 3 != 0
            || slot >= MAX_QUEUES || batch == 0 || cb == vk::CommandBuffer::null()
        { return None; }
        let stride = range.len / u64::from(count);
        if stride & 3 != 0 { return None; }
        let map = crate::mem::MAP_GEN.load(Ordering::Acquire);
        let events = super::copyfresh::global().latest();
        let watch = crate::mem::cell_watch::stamp();
        let runs = crate::mem::direct_backing_runs(map, &[(range.base, end)])?;
        let cp = spine.clip_cp_stamp();
        let pieces: Vec<_> = (0..u64::from(count)).map(|i| {
            let lo = range.base + i * stride;
            runs.iter().find(|run| run.guest <= lo && lo + stride <= run.end())?.covering(lo, lo + stride)
        }).collect();
        let binding = Self { range, source, slot, batch, cb, map, events, cp, backing: pieces.iter().flatten().next().copied()?, watch };
        let pieces = pieces.into_iter().enumerate().map(|(i, piece)| piece.filter(|&backing| {
            let r = GuestRange { base: range.base + i as u64 * stride, len: stride };
            Self { range: r, backing, ..binding }.current(spine, r)
        })).collect();
        Some((binding, pieces))
    }

    fn current(self, spine: &Spine, r: GuestRange) -> bool {
        let Some(end) = r.base.checked_add(r.len) else { return false };
        if r.len == 0 || r.base < self.range.base || end > self.range.base + self.range.len { return false; }
        let Some(physical) = self.backing.physical.checked_add(r.base - self.range.base) else { return false };
        let piece = crate::mem::DirectBacking { physical, len: r.len, ..self.backing };
        let fresh = super::copyfresh::global();
        // A CPU-writable or aliased exposure leaves the writer unproven. Only
        // write watching that saw no CPU write since the stamp replaces it.
        let unwritten = || crate::mem::cell_watch::unwritten_since((r.base, end), piece, self.watch, self.map).is_ok();
        crate::mem::MAP_GEN.load(Ordering::Acquire) == self.map
            && spine.clip_cp_current(r.base, end, self.cp)
            && (crate::mem::direct_backing_current(piece) || unwritten())
            && !crate::mem::has_writable_import_alias(r.base, end)
            && (fresh.latest() == self.events || !fresh.changed_since(&[(r.base, r.len)], self.events))
            && crate::mem::MAP_GEN.load(Ordering::Acquire) == self.map
    }
}

/// An array view's reservation exit is reported on its own budget. Early
/// single-layer misses must not hide it (their shared budget is eight).
pub(super) fn array_reserve_trace(count: u32) -> bool {
    static ARRAY_EXITS: AtomicU64 = AtomicU64::new(0);
    count > 1 && ARRAY_EXITS.fetch_add(1, Ordering::Relaxed) < 16
}

/// How the kernel's direct runs divide `lo..hi` into `count` layers. A report
/// of why no capture took the range; it gates nothing.
fn backing_shape(lo: u64, hi: u64, count: u32, runs: &[crate::mem::BackingRun]) -> &'static str {
    if lo >= hi { return "empty"; }
    let mut at = lo;
    for run in runs.iter().filter(|run| run.end() > lo && run.guest < hi) {
        if run.guest > at { return "gap"; }
        at = at.max(run.end());
    }
    if at < hi { return "gap"; }
    if runs.iter().any(|run| run.guest <= lo && hi <= run.end()) { return "one_allocation"; }
    let n = u64::from(count);
    let held = |i: u64| {
        let a = lo + i * ((hi - lo) / n);
        runs.iter().any(|run| run.guest <= a && a + (hi - lo) / n <= run.end())
    };
    if count > 1 && (hi - lo) % n == 0 && (0..n).all(held) { "per_layer" } else { "split" }
}

/// The direct runs under a range no capture took: (shape, runs without a writer proof, writable import alias,
/// what write watching says of the whole range now).
fn cell_backing_report(r: GuestRange, count: u32) -> (&'static str, usize, bool, &'static str) {
    let Some(end) = r.base.checked_add(r.len) else { return ("overflow", 0, false, "-") };
    let alias = crate::mem::has_writable_import_alias(r.base, end);
    let map = crate::mem::MAP_GEN.load(Ordering::Acquire);
    let watch = crate::mem::direct_backing(r.base, end).map_or("no_backing", |b| {
        crate::mem::cell_watch::unwritten_since((r.base, end), b, crate::mem::cell_watch::stamp(), map)
            .map_or_else(|refusal| refusal.name(), |()| "unwritten")
    });
    match crate::mem::direct_backing_runs(map, &[(r.base, end)]) {
        Some(runs) => (backing_shape(r.base, end, count, &runs), runs.iter().filter(|run| !run.writer_protected).count(), alias, watch),
        None => ("map_moved", 0, alias, watch),
    }
}

/// The caller index of `mem::WW_WHO_NAMES` a cell claim's take is counted under ("other").
const CELL_TAKE_WHO: usize = 7;

/// The reset-ledger stamp a claim may keep after its own take: the ledger moved by that take alone (one note when it
/// reset a page, none when it found none). Any other move is another take, which may have reset a page written after
/// this one, so the claim keeps nothing.
fn sole_take_stamp(before: u64, after: u64, found: bool) -> Option<u64> {
    (before.checked_add(u64::from(found)) == Some(after)).then_some(after)
}

/// A writer-unproven backing that write watching refused for want of a date. A native boot takes no CPU write marks
/// (`wwprobe`: only the old core's start-up machinery does), so a page the CPU wrote once stays marked and no later write
/// can be told from it (`cell_watch::Refusal::Marked`). One take of `r`'s marks through the shared take
/// (`precache::take_written_for`: front end 2, texture tracking, the zero-known bits and the reset ledger are each told
/// what it found) dates every such write before this claim's writer. The stamp just after it, if this take alone moved
/// the ledger (`sole_take_stamp`). None: no write watching here, the probe owns the marks, a writable alias, or the take
/// failed or raced. Nothing is proven here: the capture still asks `cell_watch` from this stamp on.
fn take_cell_marks(r: GuestRange) -> Option<u64> {
    let end = r.base.checked_add(r.len).filter(|&e| e > r.base)?;
    if !crate::mem::write_watched() || crate::sections::on() || super::wwprobe::on()
        || crate::mem::has_writable_import_alias(r.base, end)
    { return None; }
    let before = crate::mem::cell_watch::stamp();
    let mut pages = Vec::new();
    super::cpu_writes::take_written(r.base, r.len, &mut pages, CELL_TAKE_WHO)?;
    sole_take_stamp(before, crate::mem::cell_watch::stamp(), !pages.is_empty())
}

/// A cell view's captures: the whole view, its layers in separate allocations, each layer on its own.
type CellCaptures = (Option<ClipBinding>, Option<(ClipBinding, Vec<crate::mem::DirectBacking>)>,
    Option<(ClipBinding, Vec<Option<crate::mem::DirectBacking>>)>);

/// Captures taken after a claim's own take hold only if each was stamped at that take (`take_cell_marks`) and one held:
/// an older stamp sees the take's own reset, a newer one may miss another take's.
fn captures_dated(c: &CellCaptures, stamp: u64) -> bool {
    let (whole, split, members) = c;
    let watches = [whole.map(|b| b.watch), split.as_ref().map(|s| s.0.watch), members.as_ref().map(|m| m.0.watch)];
    let held = whole.is_some() || split.is_some() || members.as_ref().is_some_and(|m| m.1.iter().any(Option::is_some));
    held && watches.iter().flatten().all(|&w| w == stamp)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ClipTicket {
    id: u64,
    binding: ClipBinding,
}

impl ClipTicket {
    // Only split a reservation that captured one contiguous, current
    // physical allocation for the exact view. The stamp stays per layer.
    fn member(self, layer: u32, count: u32) -> Option<Self> {
        self.member_backed(layer, count, None)
    }

    // A layer's own booked backing replaces the slice of a contiguous view's.
    fn member_backed(self, layer: u32, count: u32, own: Option<crate::mem::DirectBacking>) -> Option<Self> {
        let mut b = self.binding;
        let ClipSource::Cell { image, writer, index, view } = b.source else { return None };
        let i = layer.checked_sub(index)?;
        if i >= count || (own.is_none() && b.range.len != b.backing.len) || b.range.len % u64::from(count) != 0 { return None; }
        let len = b.range.len / u64::from(count);
        if len == 0 || len & 3 != 0 || own.is_some_and(|p| p.len != len) { return None; }
        let offset = len.checked_mul(u64::from(i))?;
        b.range = GuestRange { base: b.range.base.checked_add(offset)?, len };
        b.backing = match own {
            Some(p) => p,
            None => crate::mem::DirectBacking { physical: b.backing.physical.checked_add(offset)?, len, ..b.backing },
        };
        b.source = ClipSource::Cell { image, writer, index: layer, view };
        Some(Self { binding: b, ..self })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClipProof {
    Cell { layer: u64 },
    Word(u32),
}

#[derive(Clone, Copy, Debug)]
struct ClipRow {
    end: u64,
    ticket: ClipTicket,
    // A reservation vetoes older claims but cannot supply a single byte.
    proof: Option<(u64, ClipProof)>,
}

#[derive(Default, Debug)]
struct ImageClips {
    // A claim blocks the entire image immediately. Only its own reservation
    // can keep disjoint siblings, and only publication makes them usable.
    pending: Option<u64>,
    // A single recorded command may prove a separate rectangle for each
    // selected layer. Only that command can finish the remaining receipts.
    array: Option<u64>,
    layers: BTreeMap<u32, ClipTicket>,
}

impl ClipBinding {
    fn disjoint_sibling(self, other: Self) -> bool {
        let ClipSource::Cell { image, writer, index, view } = self.source else { return false };
        let ClipSource::Cell { image: img, writer: base, index: layer, view: old } = other.source else { return false };
        // live_cell_range has already checked the exact storage view and
        // slice against the held layout. A different VA alone is insufficient.
        let separate = |a: u64, b: u64| match (a.checked_add(self.range.len), b.checked_add(other.range.len)) {
            (Some(a_end), Some(b_end)) => a_end <= b || b_end <= a,
            _ => false,
        };
        image == img && writer == base && index != layer && view != old
            && view != vk::ImageView::null() && old != vk::ImageView::null()
            && self.map == other.map && self.range.len == other.range.len
            && self.range.len == self.backing.len && other.range.len == other.backing.len
            && separate(self.range.base, other.range.base)
            && separate(self.backing.physical, other.backing.physical)
    }
}

/// The most events `Touched` holds. Past it the oldest leave and the floor rises: a mark older than the floor is unproven.
const TOUCHED_CAP: usize = 16384;

/// Every range a write event of the arena named, kept after its batch retires: a buffer write, a CP word, an arena-wide write
/// (the whole range), and each change of the image ledger (a cut by any route, a reservation, a proof, a loss). A pending write
/// is pruned once its batch is done (`Mem::prune`), so a proof across a wait cannot ask `gpu` whether a write came and went
/// meanwhile (ABA). Stamps rise; `floor` is the oldest stamp still held.
#[derive(Debug)]
struct Touched {
    next: u64,
    floor: u64,
    log: std::collections::VecDeque<(u64, u64, u64)>,
}

impl Default for Touched {
    fn default() -> Self {
        Self { next: 1, floor: 1, log: Default::default() }
    }
}

impl Touched {
    /// The stamp the next event takes: an event at or after it is newer than the mark.
    fn mark(&self) -> u64 {
        self.next
    }

    fn note(&mut self, start: u64, end: u64) {
        if start >= end { return; }
        let stamp = self.next;
        self.next += 1;
        // A repeat of the newest range, or one that holds it, only moves its stamp (a mark between them sees the newer).
        if let Some(last) = self.log.back_mut() && start <= last.1 && last.2 <= end {
            *last = (stamp, start, end);
            return;
        }
        if self.log.len() >= TOUCHED_CAP && let Some((old, _, _)) = self.log.pop_front() {
            self.floor = old + 1;
        }
        self.log.push_back((stamp, start, end));
    }

    /// Some(true): no event since `since` met `start..end`. None: the history no longer reaches back to `since`.
    fn untouched(&self, start: u64, end: u64, since: u64) -> Option<bool> {
        if start >= end || since < self.floor || since > self.next { return None; }
        Some(self.log.iter().rev().take_while(|e| e.0 >= since).all(|&(_, a, b)| b <= start || end <= a))
    }
}

/// What one image write did to guest memory, kept by its claim (`Clips::image_epoch` at the write).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ImageEffect {
    /// No guest extent is named yet: an attachment, a transfer, or a storage write before its reservation.
    Unresolved,
    /// The write's own exact storage view, with a captured backing, at this guest range (also an event of `touched`).
    Range(u64, u64),
    /// The view's pages have another writable mapping: other addresses change too.
    Alias,
    /// The view's range had no captured backing.
    Unmapped,
    /// The reservation left before the extent was settled (another image, a failed queue, a side or closed batch).
    Discarded,
}

/// The most image writes `ImageHistory` holds. Past it the oldest leave and a mark before them is unproven.
const IMAGE_HISTORY_CAP: usize = 4096;

/// Every image write since the oldest held, with the guest extent its own reservation settled. Only a settled, unaliased,
/// backed range spares a disjoint range; any other effect, or a lost entry, refuses every range.
#[derive(Debug, Default)]
struct ImageHistory {
    log: std::collections::VecDeque<(u64, ImageEffect)>,
    /// The newest claim that left the log.
    lost: u64,
}

impl ImageHistory {
    fn note(&mut self, claim: u64) {
        if self.log.len() >= IMAGE_HISTORY_CAP && let Some((old, _)) = self.log.pop_front() {
            self.lost = old;
        }
        self.log.push_back((claim, ImageEffect::Unresolved));
    }

    /// Settles a claim once. A superseded or unknown claim, or a second answer, changes nothing.
    fn resolve(&mut self, claim: u64, effect: ImageEffect) -> bool {
        let Ok(at) = self.log.binary_search_by_key(&claim, |e| e.0) else { return false };
        let held = &mut self.log[at].1;
        if *held != ImageEffect::Unresolved || effect == ImageEffect::Unresolved { return false; }
        *held = effect;
        true
    }

    /// No image write after claim `since` (up to `now`) can have met `start..end`.
    fn untouched(&self, start: u64, end: u64, since: u64, now: u64) -> bool {
        if start >= end || since > now || self.lost > since { return false; }
        self.log.iter().rev().take_while(|e| e.0 > since)
            .all(|&(_, effect)| matches!(effect, ImageEffect::Range(a, b) if b <= start || end <= a))
    }
}

#[derive(Default, Debug)]
struct Clips {
    epoch: u64,
    // An image write may have no address row yet. Its memory range is unknown.
    image_epoch: u64,
    /// Each image write by its `image_epoch`, with the guest extent it settled.
    image_history: ImageHistory,
    /// The durable range history (`Touched`). Here, not in `Mem`, because every route cuts the ledger through `Clips`.
    touched: Touched,
    rows: BTreeMap<u64, ClipRow>,
    // Writes to an existing VkImage need not declare a guest buffer.
    images: BTreeMap<vk::Image, ImageClips>,
    layer_count: usize,
    // An image use is declared before the ledger names its guest extent. Hold a
    // queue frontier for that gap, including ordinary draws and side transfers.
    image_batches: [u64; MAX_QUEUES],
}

impl Clips {
    fn lose_all(&mut self) {
        self.epoch += 1;
        self.touched.note(0, u64::MAX);
        self.rows.clear();
        self.images.clear();
        self.layer_count = 0;
    }

    // An attachment always retires the previous image claim, just as the old
    // non-storage write did. Only the declaration below may book this claim.
    fn color_write(&mut self, image: vk::Image, slot: usize, batch: u64) -> u64 {
        if let Some(old) = self.images.remove(&image) {
            self.layer_count -= old.layers.len();
        }
        self.image_write(image, slot, batch, true)
    }

    fn image_write(&mut self, image: vk::Image, slot: usize, batch: u64, storage: bool) -> u64 {
        self.image_batches[slot] = self.image_batches[slot].max(batch);
        self.epoch += 1;
        self.image_epoch = self.epoch;
        self.image_history.note(self.image_epoch);
        if let Some(group) = self.images.get_mut(&image) {
            if storage && group.pending.is_none() {
                group.pending = Some(self.epoch);
                group.array = None;
                return self.epoch;
            }
            // Whole-image writes and a second claim after an unproved
            // write destroy every predecessor, even on the same batch.
            self.layer_count -= group.layers.len();
            self.images.remove(&image);
        }
        if storage {
            // The claim belongs to its image. Other queues move the shared
            // epoch between a bind and its reservation.
            if self.images.len() >= DEVICE_WROTE_CAP {
                // A group without layers holds a claim but no receipt.
                self.images.retain(|_, group| !group.layers.is_empty());
                if self.images.len() >= DEVICE_WROTE_CAP { self.lose_all(); }
            }
            self.images.insert(image, ImageClips { pending: Some(self.epoch), ..Default::default() });
        }
        self.epoch
    }

    /// Settles what claim `claim` wrote. A range is also an event on those bytes, whether or not the claim is still held.
    fn resolve_image(&mut self, claim: u64, effect: ImageEffect) -> bool {
        if let ImageEffect::Range(lo, hi) = effect { self.touched.note(lo, hi); }
        self.image_history.resolve(claim, effect)
    }

    fn images_ordered(&self, covered: &impl Fn(usize, u64) -> bool) -> bool {
        self.image_batches.iter().enumerate().all(|(s, &v)| v == 0 || covered(s, v))
    }

    fn cut(&mut self, lo: u64, hi: u64) {
        // Every route that writes memory cuts here, with or without a row over it.
        self.touched.note(lo, hi);
        if self.rows.is_empty() || lo >= hi { return; }
        while let Some((&a, &row)) = self.rows.range(..hi).next_back() {
            if row.end <= lo { break; }
            self.epoch += 1;
            self.rows.remove(&a);
            if a < lo { self.rows.insert(a, ClipRow { end: lo, ..row }); }
            if row.end > hi { self.rows.insert(hi, row); }
        }
        if self.rows.len() >= DEVICE_WROTE_CAP { self.lose_all(); }
    }

    fn reserve(&mut self, binding: ClipBinding, claim: Option<u64>, count: u32, covered: &impl Fn(usize, u64) -> bool) -> Option<ClipTicket> {
        self.reserve_backed(binding, claim, count, &[], covered)
    }

    // `pieces` holds each selected layer's own physical backing when the view's
    // layers are not one allocation. Empty: the binding's backing is contiguous.
    fn reserve_backed(&mut self, binding: ClipBinding, claim: Option<u64>, count: u32, pieces: &[crate::mem::DirectBacking],
        covered: &impl Fn(usize, u64) -> bool) -> Option<ClipTicket> {
        let r = binding.range;
        let end = r.base.checked_add(r.len)?;
        if count == 0 || count as usize > DEVICE_WROTE_CAP || r.len == 0 || r.len % u64::from(count) != 0 { return None; }
        if let ClipSource::Cell { image, writer, index, view } = binding.source {
            if count > 1 && (view == vk::ImageView::null() || index.checked_add(count).is_none()) { return None; }
            // A failed split must not replace the image's pending claim.
            let stride = r.len / u64::from(count);
            if stride & 3 != 0 {
                self.cut(r.base, end);
                return None;
            }
            let offset = stride.checked_mul(u64::from(index))?;
            // Only the image's own pending claim can reserve it.
            let expected = self.images.get(&image).and_then(|group| group.pending);
            let backed = if pieces.is_empty() {
                binding.backing.len == r.len && binding.backing.physical.checked_add(r.len).is_some()
            } else {
                count > 1 && pieces.len() == count as usize && binding.backing == pieces[0]
                    && pieces.iter().all(|p| p.len == stride && p.physical.checked_add(stride).is_some())
            };
            if claim.is_none() || claim != expected || writer.checked_add(offset)? != r.base || !backed
            {
                self.cut(r.base, end);
                return None;
            }
        }
        let from = self.rows.range(..=r.base).next_back().map_or(r.base, |(&a, _)| a);
        let conflict = self.rows.range(from..end).any(|(_, row)| {
            let b = row.ticket.binding;
            row.end > r.base && !covered(b.slot, b.batch)
        });
        self.cut(r.base, end);
        if conflict { return None; }
        if self.layer_count + count as usize > DEVICE_WROTE_CAP
            || self.rows.len() + count as usize > DEVICE_WROTE_CAP { self.lose_all(); }
        self.epoch += 1;
        let ticket = ClipTicket { id: self.epoch, binding };
        if let ClipSource::Cell { image, index, .. } = binding.source {
            let group = self.images.entry(image).or_default();
            self.layer_count -= group.layers.len();
            group.layers.retain(|_, old| count == 1 && binding.disjoint_sibling(old.binding)
                && covered(old.binding.slot, old.binding.batch));
            group.pending = Some(ticket.id);
            group.array = (count > 1).then_some(ticket.id);
            for i in 0..count {
                let cell = ticket.member_backed(index + i, count, pieces.get(i as usize).copied())?;
                let piece = cell.binding.range;
                group.layers.insert(index + i, cell);
                self.rows.insert(piece.base, ClipRow { ticket: cell, end: piece.base + piece.len, proof: None });
            }
            self.layer_count += group.layers.len();
        } else {
            if count != 1 || !pieces.is_empty() { return None; }
            self.rows.insert(r.base, ClipRow { ticket, end, proof: None });
        }
        Some(ticket)
    }

    // The layers of one array view that each hold on their own range: the claim,
    // the writer offset and the piece length as for the whole view, and only the
    // rows over that layer. The command writes every layer, so every older row
    // under the view is cut; a None member books nothing and stays unproven.
    fn reserve_members(&mut self, binding: ClipBinding, claim: Option<u64>, count: u32,
        members: &[Option<crate::mem::DirectBacking>], covered: &impl Fn(usize, u64) -> bool) -> Option<(ClipTicket, u32)> {
        let r = binding.range;
        let end = r.base.checked_add(r.len)?;
        let ClipSource::Cell { image, writer, index, view } = binding.source else { return None };
        if count < 2 || count as usize > DEVICE_WROTE_CAP || members.len() != count as usize || r.len == 0
            || r.len % u64::from(count) != 0 || view == vk::ImageView::null() || index.checked_add(count).is_none()
        { return None; }
        let stride = r.len / u64::from(count);
        let expected = self.images.get(&image).and_then(|group| group.pending);
        if stride & 3 != 0 || claim.is_none() || claim != expected
            || writer.checked_add(stride.checked_mul(u64::from(index))?)? != r.base
            || members.iter().flatten().any(|p| p.len != stride || p.physical.checked_add(stride).is_none())
        {
            self.cut(r.base, end);
            return None;
        }
        let held: Vec<_> = members.iter().enumerate().map(|(i, p)| {
            let a = r.base + i as u64 * stride;
            let z = a + stride;
            let from = self.rows.range(..=a).next_back().map_or(a, |(&k, _)| k);
            p.filter(|_| !self.rows.range(from..z).any(|(_, row)| {
                let b = row.ticket.binding;
                row.end > a && !covered(b.slot, b.batch)
            }))
        }).collect();
        self.cut(r.base, end);
        let booked = held.iter().flatten().count();
        let first = held.iter().flatten().next().copied()?;
        if self.layer_count + booked > DEVICE_WROTE_CAP || self.rows.len() + booked > DEVICE_WROTE_CAP { self.lose_all(); }
        self.epoch += 1;
        // The view's backing is its first booked layer's: never sliced, each member carries its own.
        let ticket = ClipTicket { id: self.epoch, binding: ClipBinding { backing: first, ..binding } };
        let group = self.images.entry(image).or_default();
        self.layer_count -= group.layers.len();
        group.layers.clear();
        group.pending = Some(ticket.id);
        group.array = Some(ticket.id);
        for (i, piece) in held.iter().enumerate() {
            let Some(own) = *piece else { continue };
            let cell = ticket.member_backed(index + i as u32, count, Some(own))?;
            let piece = cell.binding.range;
            group.layers.insert(index + i as u32, cell);
            self.rows.insert(piece.base, ClipRow { ticket: cell, end: piece.base + piece.len, proof: None });
        }
        self.layer_count += group.layers.len();
        Some((ticket, booked as u32))
    }

    // The member the reservation booked, with its own layer's backing.
    fn reserved_member(&self, view: ClipTicket, layer: u32, count: u32) -> Option<ClipTicket> {
        let ClipSource::Cell { image, index, .. } = view.binding.source else { return None };
        if layer.checked_sub(index)? >= count { return None; }
        self.images.get(&image)?.layers.get(&layer).copied().filter(|t| t.id == view.id)
    }

    fn publish(&mut self, ticket: ClipTicket, r: GuestRange, home: u64, proof: ClipProof) -> bool {
        let Some(end) = r.base.checked_add(r.len) else { return false };
        let Some(row) = self.rows.get_mut(&r.base) else { return false };
        if home == 0 || r.len == 0 || row.end < end || row.ticket != ticket || row.proof.is_some()
            || ticket.binding.range.base != r.base
        { return false; }
        match (ticket.binding.source, proof) {
            (ClipSource::Cell { image, index, .. }, ClipProof::Cell { layer }) if layer != 0 && r == ticket.binding.range => {
                let Some(group) = self.images.get_mut(&image) else { return false };
                if group.layers.get(&index) != Some(&ticket)
                    || (group.pending != Some(ticket.id) && !(group.pending.is_none() && group.array == Some(ticket.id)))
                { return false; }
                group.pending = None;
            }
            (ClipSource::Buffer(_), ClipProof::Word(_)) if (r.base | end) & 3 == 0 => {}
            _ => return false,
        }
        self.epoch += 1;
        row.end = end;
        row.proof = Some((home, proof));
        self.touched.note(r.base, end);
        true
    }

    fn lookup(&self, clip: GuestRange, home: u64) -> Option<(ClipTicket, ClipProof)> {
        let end = clip.base.checked_add(clip.len)?;
        let row = self.rows.range(..=clip.base).next_back()?.1;
        let (stamp, proof) = row.proof?;
        if clip.len == 0 || end > row.end || stamp != home { return None; }
        if let ClipSource::Cell { image, index, .. } = row.ticket.binding.source {
            let group = self.images.get(&image)?;
            if group.pending.is_some() || group.layers.get(&index) != Some(&row.ticket) { return None; }
        }
        Some((row.ticket, proof))
    }
}

/// What the arena knows of guest memory that the game's bytes do not show yet: the ranges recorded GPU work will write
/// (the write table: range to queue slot and batch value, dropped when the queue's done count passes the value) and the CP
/// words (WRITE_DATA and the like) whose completion effect has not run (the overlay).
#[derive(Default, Debug)]
pub struct Mem {
    seq: u64,
    clips: Clips,
    // Disjoint [start, end) -> (version, CP write cursor). Keep invalidation after batch completion.
    filled: BTreeMap<u64, (u64, u64, u64)>,
    gpu: Vec<GpuWrite>,
    /// The writes that name no range (`note_gpu_arena`): each covers the whole arena, one entry for each (queue, batch). Kept apart so a
    /// repeat in a batch is found without a scan of `gpu`; every query below sees both tables.
    wide: Vec<GpuWrite>,
    cp: BTreeMap<u64, CpWord>,
    /// Every range recorded device work wrote, kept after the batch is done (never pruned, sorted, disjoint, merged): ALIAS-07c. A pending write
    /// (`gpu`) is dropped once its batch is done, and Vulkan "Host Access" (`VK_MEMORY_PROPERTY_HOST_COHERENT_BIT`) then shows the device's bytes to
    /// the CPU, so a later CPU read of the range would be a read of GPU-written memory: `Arena::device_wrote` asks this record, and a read that
    /// decides what a draw covers refuses a range in it (`cover_vs_load_device_wrote`).
    device: Vec<(u64, u64)>,
    /// A write that named no range happened (`note_gpu_arena`), or `device` overflowed [`DEVICE_WROTE_CAP`]: every range counts as device-written.
    device_wide: bool,
    /// How many times `device` overflowed (each one made `device_wide` true), for the named line.
    device_overflow: u64,
    // Last fully mapped four-word probe only. Diagnostic addresses, never an authority for a read.
    probe_copy: Option<(u64, [u64; 4])>,
}

#[derive(Debug, PartialEq, Eq)]
struct AliasArenaObservation {
    ranged: usize,
    /// start, end, slot, batch and reservation sequence. A reservation is not a recorded writer.
    ranged_sample: Vec<(u64, u64, usize, u64, u64)>,
    cp: usize,
    cp_sample: Vec<(u64, usize, u64, u64)>,
    device_wrote: bool,
}

/// The most ranges `Mem::device` holds. Past it the record collapses to "any word" (`device_wide`, counted in `device_overflow`): never a silent
/// drop, never a range forgotten.
pub const DEVICE_WROTE_CAP: usize = 4096;

impl Mem {
    // Capture predecessor coverage at declaration, never retrospectively after a prune.
    // Every later competing write cuts the reservation and both retained edges survive.
    fn reserve_clip(&mut self, b: ClipBinding, claim: Option<u64>, covered: &impl Fn(usize, u64) -> bool) -> Option<ClipTicket> {
        self.reserve_clip_span(b, claim, 1, covered)
    }
    fn reserve_clip_span(&mut self, b: ClipBinding, claim: Option<u64>, count: u32, covered: &impl Fn(usize, u64) -> bool) -> Option<ClipTicket> {
        self.reserve_clip_pieces(b, claim, count, &[], covered)
    }
    fn reserve_clip_pieces(&mut self, b: ClipBinding, claim: Option<u64>, count: u32, pieces: &[crate::mem::DirectBacking],
        covered: &impl Fn(usize, u64) -> bool) -> Option<ClipTicket> {
        let lo = b.range.base;
        let hi = lo.checked_add(b.range.len)?;
        if lo >= hi || !self.clips.images_ordered(covered) || !self.wide.is_empty() || self.cp.range(lo..hi).next().is_some()
            || self.gpu.iter().any(|w| w.start < hi && lo < w.end && !covered(w.slot, w.value))
        {
            self.clips.cut(lo, hi);
            return None;
        }
        self.clips.reserve_backed(b, claim, count, pieces, covered)
    }

    // A refused whole reservation invalidates all overlapping rows. If one
    // of those rows still has an unordered writer, let the per-layer path
    // inspect the original rows before doing any invalidation. The arena
    // lock covers both the lookup and the reservation. Single-layer writes
    // do not need a second lookup.
    fn reserve_clip_view(&mut self, whole: Option<ClipBinding>, claim: Option<u64>, count: u32,
        pieces: &[crate::mem::DirectBacking], members: Option<&(ClipBinding, Vec<Option<crate::mem::DirectBacking>>)>,
        covered: &impl Fn(usize, u64) -> bool) -> (Option<ClipTicket>, Option<u32>) {
        let conflict = whole.is_some_and(|b| {
            if members.is_none() { return false; }
            let lo = b.range.base;
            let Some(end) = lo.checked_add(b.range.len) else { return true };
            let first = self.clips.rows.range(..=lo).next_back().map_or(lo, |(&a, _)| a);
            self.clips.rows.range(first..end).any(|(_, row)| {
                let prev = row.ticket.binding;
                row.end > lo && !covered(prev.slot, prev.batch)
            })
        });
        if !conflict {
            if let Some(ticket) = whole.and_then(|b| self.reserve_clip_pieces(b, claim, count, pieces, covered)) {
                return (Some(ticket), None);
            }
        }
        let booked = members.and_then(|(view, held)| self.reserve_clip_members(*view, claim, count, held, covered));
        match booked {
            Some((ticket, n)) => (Some(ticket), Some(n)),
            None => (None, None),
        }
    }

    // An array view whose whole reservation did not hold books each layer that
    // holds on its own: the CP word and pending write tests of a single layer,
    // over that layer only. The image frontier and an arena-wide write still
    // refuse every layer.
    fn reserve_clip_members(&mut self, b: ClipBinding, claim: Option<u64>, count: u32,
        members: &[Option<crate::mem::DirectBacking>], covered: &impl Fn(usize, u64) -> bool) -> Option<(ClipTicket, u32)> {
        let lo = b.range.base;
        let hi = lo.checked_add(b.range.len)?;
        if lo >= hi || count < 2 || members.len() != count as usize || b.range.len % u64::from(count) != 0 { return None; }
        if !self.clips.images_ordered(covered) || !self.wide.is_empty() {
            self.clips.cut(lo, hi);
            return None;
        }
        let stride = b.range.len / u64::from(count);
        let held: Vec<_> = members.iter().enumerate().map(|(i, p)| {
            let a = lo + i as u64 * stride;
            let z = a + stride;
            p.filter(|_| self.cp.range(a..z).next().is_none()
                && !self.gpu.iter().any(|w| w.start < z && a < w.end && !covered(w.slot, w.value)))
        }).collect();
        self.clips.reserve_members(b, claim, count, &held, covered)
    }

    // Keep unaffected edges. The bound also caps fragmentation from small overwrites.
    fn cut_fill(&mut self, lo: u64, hi: u64) {
        if self.filled.is_empty() || lo >= hi { return; }
        while let Some((&a, &(b, version, cp))) = self.filled.range(..hi).next_back() {
            if b <= lo { break; }
            self.filled.remove(&a);
            if a < lo { self.filled.insert(a, (lo, version, cp)); }
            if b > hi { self.filled.insert(hi, (b, version, cp)); }
        }
        if self.filled.len() >= DEVICE_WROTE_CAP { self.filled.clear(); }
    }

    /// Recorded GPU work (queue `slot`, batch `value`) will write `r`.
    pub fn note_gpu(&mut self, r: GuestRange, slot: usize, value: u64) {
        self.note_buffer(r, slot, value, None, false);
    }

    fn note_buffer(&mut self, r: GuestRange, slot: usize, value: u64, fill_cp: Option<u64>, reserved: bool) {
        if r.len == 0 {
            return;
        }
        self.seq += 1;
        let (start, end) = (r.base, r.base.saturating_add(r.len));
        if reserved { self.clips.touched.note(start, end) } else { self.clips.cut(start, end) }
        self.cut_fill(start, end);
        if let Some(cp) = fill_cp && start < end {
            self.filled.insert(start, (end, self.seq, cp));
        }
        self.note_device_range(start, end);
        // (The same range of the same batch again keeps one entry, newest.)
        if let Some(w) = self.gpu.iter_mut().rev().take(8).find(|w| w.slot == slot && w.value == value && w.start == start && w.end == end) {
            w.seq = self.seq;
            return;
        }
        self.gpu.push(GpuWrite { start, end, slot, value, seq: self.seq });
    }

    /// Recorded GPU work (queue `slot`, batch `value`) may write any word of the arena (a store through an address no range names,
    /// `Recorder::write_unbounded` with `follow`). Vulkan, "Host Access" (`vkMapMemory`, `VK_MEMORY_PROPERTY_HOST_COHERENT_BIT`): the host
    /// sees a device write only after the work that made it has completed (the fence or timeline value), and the write names no range, so
    /// every word is pending until the batch's value passes: a read of any word is refused (`apply`), a hook waits for the batch (`writers`).
    /// One entry for each (queue, batch): a repeat in the batch only moves its stamp (a CP word noted after it still answers its own word).
    pub fn note_gpu_arena(&mut self, slot: usize, value: u64) {
        self.seq += 1;
        self.clips.lose_all();
        self.filled.clear();
        self.device_wide = true;
        if let Some(w) = self.wide.iter_mut().find(|w| w.slot == slot && w.value == value) {
            w.seq = self.seq;
            return;
        }
        self.wide.push(GpuWrite { start: 0, end: u64::MAX, slot, value, seq: self.seq });
    }

    /// Adds `start..end` to the device-written record (merging neighbours); past [`DEVICE_WROTE_CAP`] ranges the record becomes "any word".
    fn note_device_range(&mut self, start: u64, end: u64) {
        if self.device_wide || start >= end {
            return;
        }
        let at = self.device.partition_point(|&(_, e)| e < start);
        let (mut lo, mut hi) = (start, end);
        let mut last = at;
        while last < self.device.len() && self.device[last].0 <= hi {
            lo = lo.min(self.device[last].0);
            hi = hi.max(self.device[last].1);
            last += 1;
        }
        self.device.splice(at..last, [(lo, hi)]);
        if self.device.len() > DEVICE_WROTE_CAP {
            self.device.clear();
            self.device_wide = true;
            self.device_overflow += 1;
        }
    }

    /// Whether recorded device work ever wrote a word of `start..end` (a write that named no range counts for every range).
    pub fn device_wrote(&self, start: u64, end: u64) -> bool {
        if self.device_wide {
            return true;
        }
        let at = self.device.partition_point(|&(_, e)| e <= start);
        self.device.get(at).is_some_and(|&(s, _)| s < end)
    }

    // Look at the reservation tables without pruning any row. Keep device_wrote
    // separate: it survives pruning but owns neither a range version nor a batch.
    #[cold]
    fn observe_alias_arena(&self, r: GuestRange) -> AliasArenaObservation {
        let end = r.base.saturating_add(r.len);
        let mut ranged = 0;
        let ranged_sample = self.gpu.iter()
            .filter(|w| w.start < end && r.base < w.end)
            .map(|w| (w.start.max(r.base), w.end.min(end), w.slot, w.value, w.seq))
            .enumerate()
            .filter_map(|(index, w)| { ranged += 1; (index < 4).then_some(w) })
            .collect();
        let mut cp = 0;
        let cp_sample = self.cp.range(r.base & !3..end).enumerate()
            .filter_map(|(index, (&at, w))| {
                cp += 1;
                (index < 4).then_some((at, w.slot, w.batch, w.seq))
            })
            .collect();
        AliasArenaObservation { ranged, ranged_sample, cp, cp_sample, device_wrote: self.device_wrote(r.base, end) }
    }

    /// Every pending GPU write, ranged and arena-wide.
    fn writes(&self) -> impl Iterator<Item = &GpuWrite> {
        self.gpu.iter().chain(self.wide.iter())
    }

    /// CP words (address, value) that reach memory when batch `batch` of queue `slot` is done, in program order.
    pub fn note_cp(&mut self, words: &[(u64, u32)], slot: usize, batch: u64) {
        for &(addr, value) in words {
            self.seq += 1;
            self.clips.cut(addr & !3, (addr & !3).saturating_add(4));
            self.cut_fill(addr & !3, (addr & !3).saturating_add(4));
            self.cp.insert(addr & !3, CpWord { value, slot, batch, seq: self.seq });
        }
    }

    /// Drops what the queues have finished: `done(slot)` is the newest batch whose effects are published.
    pub fn prune(&mut self, done: &dyn Fn(usize) -> u64) {
        if !self.gpu.is_empty() {
            self.gpu.retain(|w| done(w.slot) < w.value);
        }
        if !self.wide.is_empty() {
            self.wide.retain(|w| done(w.slot) < w.value);
        }
        if !self.cp.is_empty() {
            self.cp.retain(|_, w| done(w.slot) < w.batch);
        }
    }

    pub fn gpu_overlaps(&self, start: u64, end: u64) -> bool {
        self.writes().any(|w| w.start < end && start < w.end)
    }

    /// The next write sequence, so the stamp is nonzero even before any write.
    fn stencil_copy_stamp(&self) -> u64 {
        self.seq + 1
    }

    fn stencil_copy_current(&self, start: u64, end: u64, stamp: u64) -> bool {
        self.wide.is_empty() && !self.gpu.iter().any(|w| w.seq >= stamp && w.start < end && start < w.end)
    }

    /// The durable history's verdict on `start..end` since `since` (`Touched::untouched`: retired writes still count), and no
    /// image-ledger row over the range now: a row says its value may live in an image, which a write naming no guest extent
    /// (`Clips::image_write`) can change. None: the history lost the mark.
    fn range_untouched(&self, start: u64, end: u64, since: u64) -> Option<bool> {
        let quiet = self.clips.touched.untouched(start, end, since)?;
        Some(quiet && !self.clips.rows.range(..end).next_back().is_some_and(|(_, row)| row.end > start))
    }

    /// `range_untouched`, after every image write since claim `image` settled a range beside `start..end`. An unsettled,
    /// aliased, unbacked or discarded write, or a lost entry, refuses.
    fn range_quiet(&self, start: u64, end: u64, since: u64, image: u64) -> Option<bool> {
        if !self.clips.image_history.untouched(start, end, image, self.clips.image_epoch) { return Some(false); }
        self.range_untouched(start, end, since)
    }

    /// The newest pending write of each queue that meets [start, end): (slot, batch value).
    pub fn writers(&self, start: u64, end: u64) -> Vec<(usize, u64)> {
        let mut out: Vec<(usize, u64)> = Vec::new();
        for w in self.writes().filter(|w| w.start < end && start < w.end) {
            match out.iter_mut().find(|(s, _)| *s == w.slot) {
                Some(e) => e.1 = e.1.max(w.value),
                None => out.push((w.slot, w.value)),
            }
        }
        out
    }

    pub fn pending(&self) -> (usize, usize) {
        (self.gpu.len() + self.wide.len(), self.cp.len())
    }

    /// `out` holds the game's bytes of `r`: puts the unpublished CP words over them, and refuses (`desc_block_gpu_written`)
    /// a dword a pending GPU write covers that no newer CP word answers.
    pub fn apply(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        let (s, e) = (r.base, r.base.saturating_add(r.len));
        let gw: Vec<&GpuWrite> = self.writes().filter(|w| w.start < e && s < w.end).collect();
        let gseq = |a: u64| gw.iter().filter(|w| w.start < a + 4 && a < w.end).map(|w| w.seq).max();
        let put = |a: u64, c: &CpWord, out: &mut [u8]| {
            for (k, b) in c.value.to_le_bytes().into_iter().enumerate() {
                let at = a + k as u64;
                if at >= s && at < e {
                    out[(at - s) as usize] = b;
                }
            }
        };
        let mut answered: BTreeSet<u64> = BTreeSet::new();
        for (&a, c) in self.cp.range(s & !3..e) {
            if gseq(a).is_none_or(|g| c.seq > g) {
                put(a, c, out);
                answered.insert(a);
            }
        }
        for w in &gw {
            let (lo, hi) = (w.start.max(s) & !3, w.end.min(e));
            let mut a = lo;
            while a < hi {
                if !answered.contains(&a) && gseq(a).is_some() {
                    return Err(name::DESC_BLOCK_GPU_WRITTEN);
                }
                a += 4;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// The arena
// ---------------------------------------------------------------------------------------------

/// How far each queue's published work has come: the write table drops an entry once its queue's count passes it.
pub trait Progress: Send + Sync {
    fn done(&self, slot: usize) -> u64;
}

impl Progress for Spine {
    fn done(&self, slot: usize) -> u64 {
        self.done_value(slot)
    }
}

/// Device windows over the game's memory.
pub trait Windows: Send + Sync {
    /// A window that holds the whole range: its buffer and the range's offset in it (named refusal otherwise).
    fn window(&self, r: GuestRange) -> Result<BufRef, &'static str>;
    /// Reuse a direct host-coherent import only. A snapshot would capture stale bytes.
    fn imported_window(&self, _r: GuestRange) -> Option<BufRef> { None }
    fn buffer_size(&self, _buffer: vk::Buffer) -> Option<u64> { None }
    /// The guest address of byte 0 of a buffer this has handed out.
    fn guest_of(&self, buffer: vk::Buffer) -> Option<u64>;
    /// Where guest memory lies on the device, as the run table the descriptor resolver kernel searches (`resolve.rs`): every window of
    /// the game's own pages imported in place, as sorted, disjoint pieces with the device address of each piece's start; a version that
    /// changes with the table. None: windows that have no device addresses (the table is then not offered and a command that needs the
    /// resolver is refused by name, `desc_gpu_resolver_no_ring`).
    fn device_runs(&self) -> Option<DeviceRuns> {
        None
    }
    /// The gfx flip ended epoch `cur - 1`: `cur` is the epoch recorded from now on and `complete` the newest epoch every queue has
    /// finished (`Epochs`); `lost`: the session stopped (nothing may be freed after it). Windows no incomplete epoch used may be dropped
    /// and freed here (`winhost`). Nothing for a host without a lifecycle.
    fn end_epoch(&self, _cur: u64, _complete: Option<u64>, _lost: bool) {}
}

/// The run table of windows given as (start, end, device address of start), in any order: sorted by start, a window that overlaps an
/// earlier one is cut to the part past it (the same bytes are the same memory, so the earlier window's piece answers them), a window
/// wholly inside an earlier one is dropped, and touching windows stay separate pieces (a range that straddles two is not in one buffer).
fn run_table(mut wins: Vec<(u64, u64, u64)>) -> Vec<DevRun> {
    wins.sort_unstable_by_key(|w| (w.0, std::cmp::Reverse(w.1)));
    let mut out: Vec<DevRun> = Vec::with_capacity(wins.len());
    let mut top = 0u64;
    for (start, end, dev) in wins {
        if end <= start || end <= top {
            continue;
        }
        let from = start.max(top);
        out.push(DevRun { start: from, end, dev: dev + (from - start) });
        top = end;
    }
    out
}

/// The seam's arena over the game's memory in place (see the module's text).
pub struct LiveArena {
    content_id: Option<usize>,
    resource_providers: OnceLock<visibility::Providers>,
    host: Arc<dyn Host>,
    win: Arc<dyn Windows>,
    progress: Arc<dyn Progress>,
    pub(crate) mem: Mutex<Mem>,
    /// The engine's images across queues (`imagelife`): which are made, their home layout, which queue used them last.
    life: Arc<ImageLife>,
    /// What the unrun book says of a word, for the waits and the CPU hooks (leaf lock; never read under the book lock). Shared with
    /// `LiveShared`, which feeds it.
    pub(crate) words: Arc<super::wordbook::WordBook>,
    /// Exact outputs recorded while the word book holds a note. Their
    /// coordinates and queue occurrence are captured before cutting debt.
    /// Leaf lock.
    fresh: Mutex<Vec<super::wordbook::FreshWrite>>,
    fresh_any: std::sync::atomic::AtomicBool,
    /// The one range a hook keeps a cached verdict for (`watch`).
    watched: Watch,
    /// GPU reads refused as `gpu_read_of_pending_cp_effect` (`QueueArena::locate`) since the last `take_cp_effect_reads`.
    cp_effect_reads: AtomicU64,
    /// The same, over the process's life (the NFRAME LIVE row).
    cp_effect_reads_total: AtomicU64,
}

/// A range whose native writes are counted for a cached hook verdict: `seq` is even while the range is stable and grows by 2 with every native
/// write that meets it; a change of the range makes it odd while it is made and even after. A verdict made at one value of `seq` holds only
/// while `seq` is that value.
#[derive(Default)]
struct Watch {
    reg: Mutex<()>,
    seq: AtomicU64,
    start: AtomicU64,
    len: AtomicU64,
}

impl LiveArena {
    pub fn new(host: Arc<dyn Host>, win: Arc<dyn Windows>, progress: Arc<dyn Progress>) -> LiveArena {
        // (`DS_HEAP_PROBE`: the probe reads each queue's finished value when it names a frame-done word's write; nothing when off.)
        if crate::heapprobe::on() {
            let p = progress.clone();
            crate::heapprobe::set_progress(Box::new(move |s| p.done(s)));
        }
        // A new arena may reuse an old allocation. Never transfer a texture or stage stamp by address.
        static NEXT_CONTENT_ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);
        let content_id = NEXT_CONTENT_ID.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |x| x.checked_add(1)).ok();
        LiveArena {
            content_id,
            resource_providers: OnceLock::new(),
            host,
            win,
            progress,
            mem: Mutex::new(Mem::default()),
            life: Arc::new(ImageLife::new()),
            words: Arc::new(Default::default()),
            fresh: Mutex::new(Vec::new()),
            fresh_any: std::sync::atomic::AtomicBool::new(false),
            watched: Watch::default(),
            cp_effect_reads: AtomicU64::new(0),
            cp_effect_reads_total: AtomicU64::new(0),
        }
    }

    /// A GPU read was refused as `gpu_read_of_pending_cp_effect`.
    fn note_cp_effect_read(&self) {
        self.cp_effect_reads.fetch_add(1, Ordering::Relaxed);
        self.cp_effect_reads_total.fetch_add(1, Ordering::Relaxed);
    }

    /// The refusals not yet named in a skip list (`LiveCp::end_submission`).
    pub fn take_cp_effect_reads(&self) -> u64 {
        self.cp_effect_reads.swap(0, Ordering::AcqRel)
    }

    /// Watches `[start, start + len)` for the cached verdict of a hook and returns the watch's sequence (even): while it stays the
    /// value returned, no native write was recorded over the range since. Asking again for the same range costs three loads; another
    /// range takes the watch over (a lock, and the sequence changes, so a verdict of the earlier range is no longer held).
    pub fn watch(&self, start: u64, len: u64) -> u64 {
        let w = &self.watched;
        let s = w.seq.load(Ordering::Acquire);
        if s & 1 == 0 && w.start.load(Ordering::Relaxed) == start && w.len.load(Ordering::Relaxed) == len && len != 0 {
            return s;
        }
        let _g = w.reg.lock();
        w.seq.fetch_add(1, Ordering::AcqRel);
        w.start.store(start, Ordering::Relaxed);
        w.len.store(len, Ordering::Relaxed);
        w.seq.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// The watch's sequence now (see `watch`).
    pub fn watch_seq(&self) -> u64 {
        self.watched.seq.load(Ordering::Acquire)
    }

    /// A possible device write invalidates the cache. It does not replace
    /// a missing producer that held the bytes before the command.
    fn note_native(&self, start: u64, end: u64) {
        let (ws, wl) = (self.watched.start.load(Ordering::Relaxed), self.watched.len.load(Ordering::Relaxed));
        if wl != 0 && start < ws.saturating_add(wl) && ws < end {
            self.watched.seq.fetch_add(2, Ordering::AcqRel);
        }
    }

    fn note_replacement(&self, spine: &Spine, slot: usize, range: GuestRange, map: u64) {
        if !self.words.has_notes() { return; }
        let Ok(hi) = super::resource::checked_end(range) else { return };
        let mut fresh = self.fresh.lock();
        fresh.push(super::wordbook::FreshWrite {
            lo: range.base, hi, slot, recorded: spine.next_rseq(), map,
        });
        self.fresh_any.store(true, Ordering::Release);
    }

    /// Exact writes from this mapping, in the queues that issued them.
    fn take_fresh(&self) -> Vec<super::wordbook::FreshWrite> {
        if !self.fresh_any.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut f = self.fresh.lock();
        self.fresh_any.store(false, Ordering::Release);
        let mut writes = std::mem::take(&mut *f);
        let map = crate::mem::MAP_GEN.load(Ordering::Acquire);
        writes.retain(|write| write.map == map);
        writes
    }

    /// The engine's images across queues.
    pub fn life(&self) -> &ImageLife {
        &self.life
    }

    /// The same, shared (the image store buries replaced images in it).
    pub fn life_arc(&self) -> Arc<ImageLife> {
        self.life.clone()
    }

    fn pruned(&self) -> parking_lot::MutexGuard<'_, Mem> {
        let mut m = self.mem.lock();
        m.prune(&|s| self.progress.done(s));
        m
    }

    /// The guest range a window buffer range is.
    pub fn guest_range(&self, b: &BufRef) -> Option<GuestRange> {
        self.win.guest_of(b.buffer).map(|g| GuestRange { base: g + b.offset, len: b.len })
    }

    fn is_cpu_destination(&self, bytes: GuestRange, recorded: BufRef) -> bool {
        self.win.imported_window(bytes) == Some(BufRef { len: bytes.len, ..recorded })
    }

    // The exact declaration is returned to the recorder. This remains a veto until
    // the matching successful direct dispatch reports its one proven output.
    fn watch_fill(&self, b: BufRef, scope: FillStart, cb: vk::CommandBuffer, slot: usize, batch: u64, spine: &Spine) -> Option<FillHandle> {
        let r = self.guest_range(&b)?;
        let end = r.base.checked_add(r.len)?;
        if r.len == 0 { return None; }
        let binding = ClipBinding::capture(spine, r, ClipSource::Buffer(b), slot, batch, cb)
            .filter(|c| c.map == scope.map);
        crate::heapprobe::gpu_write(r.base, end, slot, crate::heapprobe::KIND_SHADER, batch);
        // A delayed label can change a direct import even after a device wait.
        // Retain its write cursor independently of the optional image clip ticket.
        let cp = match binding {
            Some(c) => Some(c.cp),
            None => {
                let stamp = spine.clip_cp_stamp();
                spine.clip_cp_current(r.base, end, stamp).then_some(stamp)
            }
        };
        let (version, ticket) = {
            let mut m = self.mem.lock();
            let ticket = binding.and_then(|c| m.reserve_clip(c, None, &|s, v| spine.covered(slot, s, v)));
            m.note_buffer(r, slot, batch, cp, ticket.is_some());
            (m.seq, ticket)
        };
        self.note_native(r.base, end);
        self.host.device_wrote(r.base, end);
        Some(FillHandle { scope: scope.before, b, cb, batch, version, ticket })
    }

    /// Recorded work (queue `slot`, batch `value`) writes the guest range `b` names.
    pub fn note_gpu_write(&self, b: &BufRef, slot: usize, value: u64, kind: u8) {
        if let Some(r) = self.guest_range(b) {
            // (`DS_HEAP_PROBE`: a relaxed flag read when off.)
            crate::heapprobe::gpu_write(r.base, r.base.saturating_add(r.len), slot, kind, value);
            self.mem.lock().note_gpu(r, slot, value);
            self.note_native(r.base, r.base.saturating_add(r.len));
            // (The game side learns the range, to name pages: an empty call for the game's host.)
            self.host.device_wrote(r.base, r.base.saturating_add(r.len));
        }
    }

    /// Recorded work or a booked command may have written guest memory anywhere (the game side names every page it could hold).
    pub fn device_wrote_unknown(&self) {
        self.host.device_wrote_unknown();
    }

    /// Recorded work (queue `slot`, batch `value`) may write any word of the arena (`Mem::note_gpu_arena`). Cost: one lock of the write
    /// table and a scan of its arena-wide entries (one for each open batch of each queue). Counted for the watched range's verdict (a
    /// cached `NoWriter` no longer holds), but not kept for the word book: a write that names no range proves no unrun note's word
    /// replaced, so no note is cut by it.
    pub fn note_gpu_arena(&self, slot: usize, value: u64) {
        self.mem.lock().note_gpu_arena(slot, value);
        if self.watched.len.load(Ordering::Relaxed) != 0 {
            self.watched.seq.fetch_add(2, Ordering::AcqRel);
        }
    }

    /// (Pending GPU writes, unpublished CP words), after dropping what the queues have finished.
    pub fn pending(&self) -> (usize, usize) {
        self.pruned().pending()
    }

    pub fn note_cp_words(&self, words: &[(u64, u32)], slot: usize, batch: u64) {
        // (`DS_HEAP_PROBE`: a relaxed flag read when off.)
        crate::heapprobe::cp_words(words, slot, batch);
        self.mem.lock().note_cp(words, slot, batch);
        // (Words that touch are one range for the game side: one call, empty for the game's host.)
        let mut run: Option<(u64, u64)> = None;
        for &(addr, _) in words {
            self.note_native(addr & !3, (addr & !3) + 4);
            let (s, e) = (addr & !3, (addr & !3) + 4);
            match run {
                Some((rs, re)) if s <= re && s >= rs => run = Some((rs, re.max(e))),
                Some((rs, re)) => {
                    self.host.device_wrote(rs, re);
                    run = Some((s, e));
                }
                None => run = Some((s, e)),
            }
        }
        if let Some((rs, re)) = run {
            self.host.device_wrote(rs, re);
        }
    }

    /// The pending writers of a range: (queue slot, batch value).
    pub fn writers(&self, r: GuestRange) -> Vec<(usize, u64)> {
        self.pruned().writers(r.base, r.base.saturating_add(r.len))
    }

    fn host_bytes(&self, r: GuestRange, out: &mut [u8]) {
        let (first, last) = (r.base & !3, (r.base + r.len + 3) & !3);
        if r.base % 4 == 0 && r.len % 4 == 0 {
            if let Some(w) = self.host.view(r.base, r.len / 4) {
                for i in 0..w.len() {
                    out[4 * i..4 * i + 4].copy_from_slice(&w.get(i).to_le_bytes());
                }
                return;
            }
        }
        let mut a = first;
        while a < last {
            let word = self.host.rd32(a).to_le_bytes();
            for (k, b) in word.into_iter().enumerate() {
                let at = a + k as u64;
                if at >= r.base && at < r.base + r.len {
                    out[(at - r.base) as usize] = b;
                }
            }
            a += 4;
        }
    }
}

impl Arena for LiveArena {
    fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        if r.len == 0 || r.base.checked_add(r.len).is_none() || !self.host.mapped(r.base, r.len) {
            return Err(hole::ARENA_GAP);
        }
        self.win.window(r)
    }

    fn buffer_ends_at(&self, range: GuestRange, placed: BufRef) -> bool {
        self.win.buffer_size(placed.buffer).is_some_and(|size| placed.offset.checked_add(range.len) == Some(size))
    }

    // A dense PRT fallback can cross mapped and unmapped tiles. Keep the ordinary read
    // (including its pending-write check) for every resident byte. Only the host's
    // confirmed non-resident parts of this texture have the device's zero value.
    fn read_texture(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        match self.read(r, out) {
            Err(hole::ARENA_GAP) => {}
            result => return result,
        }
        let end = r.base.checked_add(r.len).ok_or(hole::ARENA_GAP)?;
        let spans = self.non_resident_spans(r);
        if spans.is_empty() {
            return Err(hole::ARENA_GAP);
        }
        let mut at = r.base;
        for (lo, hi) in spans {
            if lo < at || hi <= lo || hi > end {
                return Err(hole::ARENA_GAP);
            }
            let first = (lo - r.base) as usize;
            if at < lo {
                self.read(GuestRange { base: at, len: lo - at }, &mut out[(at - r.base) as usize..first])?;
            }
            out[first..(hi - r.base) as usize].fill(0);
            at = hi;
        }
        if at < end {
            self.read(GuestRange { base: at, len: end - at }, &mut out[(at - r.base) as usize..])?;
        }
        Ok(())
    }

    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        if out.len() as u64 != r.len {
            return Err("arena_read_length");
        }
        if r.len == 0 {
            return Ok(());
        }
        if !self.host.mapped(r.base, r.len) {
            return Err(hole::ARENA_GAP);
        }
        {
            // Refused before the game's bytes are touched when a pending GPU write covers a dword nothing newer answers.
            let m = self.pruned();
            self.host_bytes(r, out);
            m.apply(r, out)?;
        }
        Ok(())
    }

    // The save's frame-start facts (refusal-only): the game's host has none (`LiveHost`: None, false); a no-game run's host answers them
    // from the save (`lr::host::ReplayHost`). One host call each, where the arena already asked; no other answer of the arena changes.
    fn save_hole(&self, r: GuestRange) -> Option<&str> {
        self.host.save_hole(r)
    }

    fn save_hole_at(&self, base: u64) -> Option<&str> {
        self.host.save_hole_at(base)
    }

    fn save_hole_besides(&self, r: GuestRange, kind: &str) -> Option<&str> {
        self.host.save_hole_besides(r, kind)
    }

    fn gpu_image_from(&self, base: u64) -> Option<u64> {
        self.host.gpu_image_from(base)
    }

    /// The host's map table (`LiveHost`: the kernel's live table; `ReplayHost`: the save's).
    fn pointer_extent(&self, base: u64, write: bool) -> Result<u64, &'static str> {
        self.host.pointer_extent(base, write)
    }

    fn non_resident(&self, r: GuestRange) -> bool {
        self.host.non_resident(r)
    }

    fn non_resident_spans(&self, r: GuestRange) -> Vec<(u64, u64)> {
        self.host.non_resident_spans(r)
    }

    fn prt_region(&self, r: GuestRange) -> bool {
        self.host.prt_region(r)
    }

    fn gpu_written(&self, r: GuestRange) -> bool {
        self.pruned().gpu_overlaps(r.base, r.base.saturating_add(r.len))
    }

    fn stencil_copy_stamp(&self) -> u64 {
        self.mem.lock().stencil_copy_stamp()
    }

    fn stencil_copy_current(&self, r: GuestRange, stamp: u64) -> bool {
        self.pruned().stencil_copy_current(r.base, r.base.saturating_add(r.len), stamp)
    }

    fn gpu_pending_write_pieces(&self, r: GuestRange) -> Option<Vec<(u64, u64)>> {
        let m = self.pruned();
        if !m.wide.is_empty() {
            return None;
        }
        let end = r.base.saturating_add(r.len);
        Some(m.gpu.iter().filter_map(|w| {
            let (lo, hi) = (w.start.max(r.base), w.end.min(end));
            (lo < hi).then_some((lo, hi))
        }).collect())
    }

    /// ALIAS-07c: recorded device work wrote a word of `r` at any time since the arena was made, finished or not (`Mem::device`). Cost: one lock
    /// and one binary search.
    fn device_wrote(&self, r: GuestRange) -> bool {
        self.mem.lock().device_wrote(r.base, r.base.saturating_add(r.len))
    }

    /// The device run table of the game's windows: what a descriptor chain a shader wrote is followed through on the device
    /// (`resolve.rs`). Without it a draw or dispatch whose descriptors or arguments a shader wrote is refused (`desc_gpu_resolver_no_ring`).
    fn device_runs(&self) -> Option<DeviceRuns> {
        self.win.device_runs()
    }
}

/// The arena as one queue's GPU readers see it (what a draw or dispatch of the queue is given): [`LiveArena`], with one rule added to
/// `locate`: a range that a CPU effect pending in any queue (a RELEASE_MEM label or stamp, a deferred word) will write, and that
/// this queue's recorded work is not ordered after, is refused by name (`gpu_read_of_pending_cp_effect`, `submit/pending.rs`).
/// A binding is a window the GPU may read, so one the shader also writes is refused the same. The CP's own stream writes
/// (`LiveQueue::locate`) do not pass through here. Cost per range: one relaxed load when no CPU effect is pending (see
/// `Spine::gpu_read_cp_window`).
pub struct QueueArena<'a> {
    inner: &'a LiveArena,
    spine: &'a Spine,
    slot: usize,
    queue_order: std::cell::OnceCell<Arc<dyn super::resource::QueueOrder + Send + Sync>>,
    dispatch_cp_refusal: Option<&'a Cell<Option<ReadRefusal>>>,
    copy_probe: Option<(u64, At)>,
}

// Diagnostic only. Watch a dword of a guest descriptor at its actual address, not the chain's base.
// Also report words an ordinary CPU read already returned. Never fetch bytes for this probe.
fn copy_probe_address() -> Option<u64> {
    static ADDR: OnceLock<Option<u64>> = OnceLock::new();
    *ADDR.get_or_init(|| {
        let raw = std::env::var("DS_LIVE_COPY_PROBE").ok()?;
        let addr = u64::from_str_radix(raw.trim().trim_start_matches("0x"), 16).ok()?;
        (addr != 0 && addr & 3 == 0 && addr.checked_add(4).is_some()).then_some(addr)
    })
}

impl<'a> QueueArena<'a> {
    pub fn new(inner: &'a LiveArena, spine: &'a Spine, slot: usize) -> QueueArena<'a> {
        QueueArena { inner, spine, slot, queue_order: std::cell::OnceCell::new(), dispatch_cp_refusal: None, copy_probe: None }
    }

    fn copy_hit(&self, r: GuestRange) -> Option<(u64, At)> {
        let (word, at) = self.copy_probe?;
        (r.base <= word && word + 4 <= r.base.saturating_add(r.len)).then_some((word, at))
    }

    // Address, ever device-written, pending CP stamp, and the number and newest stamp of pending GPU writes.
    // A stamp is Mem.seq, not an epoch for CPU stores. A prune can remove earlier stamps.
    fn probe_row(mem: &Mem, row: [u64; 4]) -> Option<[(u64, bool, Option<u64>, usize, u64); 4]> {
        if mem.pending().0 > 256 { return None; }
        Some(row.map(|a| {
            let end = a.saturating_add(4);
            let (count, newest) = mem.writes().filter(|w| w.start < end && a < w.end)
                .fold((0, 0u64), |(n, last), w| (n + 1, last.max(w.seq)));
            (a, mem.device_wrote(a, end), mem.cp.get(&a).map(|w| w.seq), count, newest)
        }))
    }

    fn probe_sources(c: &super::copyproof::Copied, word: u64) -> Option<[u64; 4]> {
        (c.dst.base <= word && word.checked_add(16)? <= c.dst.base.checked_add(c.dst.len)?)
            .then(|| std::array::from_fn(|k| c.source_of(word + 4 * k as u64)))
    }

    fn current_clip(&self, clip: GuestRange, home: u64) -> Option<(ClipSource, ClipProof)> {
        let (ticket, proof) = {
            let m = self.inner.mem.lock();
            if !m.clips.images_ordered(&|s, v| self.spine.covered(self.slot, s, v)) { return None; }
            m.clips.lookup(clip, home)?
        };
        let b = ticket.binding;
        if !self.spine.covered(self.slot, b.slot, b.batch)
            || !b.current(self.spine, clip)
        { return None; }
        if let ClipSource::Buffer(buffer) = b.source {
            let offset = buffer.offset.checked_add(clip.base - b.range.base)?;
            if self.locate(clip).ok()? != (BufRef { offset, len: clip.len, ..buffer }) { return None; }
        }
        let m = self.inner.mem.lock();
        (m.clips.images_ordered(&|s, v| self.spine.covered(self.slot, s, v))
            && m.clips.lookup(clip, home) == Some((ticket, proof))
            && crate::mem::MAP_GEN.load(Ordering::Acquire) == b.map).then_some((b.source, proof))
    }

    fn probe_writers(&self, mem: &Mem, word: u64) -> Vec<(GpuWrite, bool)> {
        mem.writes().filter(|w| w.start < word + 4 && word < w.end).take(8)
            .map(|w| (*w, self.spine.covered(self.slot, w.slot, w.value))).collect()
    }
}

impl QueueArena<'_> {
    fn locate_live(&self, r: GuestRange, receipt: Option<&Cell<Option<ReadRefusal>>>) -> Result<BufRef, &'static str> {
        if let Some(end) = r.base.checked_add(r.len) {
            match self.spine.gpu_read_cp_window(self.slot, r.base, end, || {
                if !self.inner.host.mapped(r.base, r.len) { return None; }
                self.inner.win.imported_window(r)
            }) {
                Ok(None) => {}
                Ok(Some(window)) => return Ok(window),
                Err(refusal) => {
                    self.inner.note_cp_effect_read();
                    if let Some(receipt) = receipt {
                        receipt.set(Some(refusal));
                    }
                    return Err(GPU_READ_OF_PENDING_CP_EFFECT);
                }
            }
        }
        self.inner.locate(r)
    }
}

impl Arena for QueueArena<'_> {
    fn queue_order(&self) -> Result<&dyn super::resource::QueueOrder, &'static str> {
        if self.queue_order.get().is_none() {
            let order = self.inner.resource_providers()
                .map_err(|_| "resource_queue_order_unavailable")?.order()?;
            let _ = self.queue_order.set(order);
        }
        self.queue_order.get().map(|order| &**order as &dyn super::resource::QueueOrder)
            .ok_or("resource_queue_order_unavailable")
    }

    fn visibility(&self) -> Result<&dyn super::resource::Visibility, &'static str> {
        self.inner.resource_providers()?;
        Ok(self)
    }

    fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        self.locate_live(r, None)
    }

    fn locate_dispatch_buffer(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        self.locate_live(r, self.dispatch_cp_refusal)
    }

    fn before_dispatch_label(&self, r: GuestRange) -> Option<u64> {
        self.dispatch_cp_refusal?.get()?.before_label(r.base, r.len)
    }

    fn buffer_ends_at(&self, range: GuestRange, placed: BufRef) -> bool {
        self.inner.buffer_ends_at(range, placed)
    }

    fn read_texture(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.inner.read_texture(r, out)
    }

    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.inner.read(r, out)?;
        static WORDS: AtomicU64 = AtomicU64::new(0);
        if let Some((word, at)) = self.copy_probe && r.len == 4 && r.base & 3 == 0
            && r.base >= word && r.base - word < 16 && WORDS.fetch_add(1, Ordering::Relaxed) < 16
            && let Ok(bytes) = <[u8; 4]>::try_from(&*out)
        {
            crate::info!("LIVE COPY returned q{} #{} sub={} addr={:#x} value={:08x}",
                at.queue, at.seq, at.submit, r.base, u32::from_le_bytes(bytes));
        }
        Ok(())
    }

    fn save_hole(&self, r: GuestRange) -> Option<&str> {
        self.inner.save_hole(r)
    }

    fn non_resident(&self, r: GuestRange) -> bool {
        self.inner.non_resident(r)
    }

    fn non_resident_spans(&self, r: GuestRange) -> Vec<(u64, u64)> {
        self.inner.non_resident_spans(r)
    }

    fn prt_region(&self, r: GuestRange) -> bool {
        self.inner.prt_region(r)
    }

    fn gpu_written(&self, r: GuestRange) -> bool {
        if let Some((word, at)) = self.copy_hit(r) {
            static READS: AtomicU64 = AtomicU64::new(0);
            if READS.fetch_add(1, Ordering::Relaxed) < 16 {
                // Same lock and predicate as LiveArena::gpu_written. Report the covering writes from this exact query.
                let dependency_cut = self.spine.copy_dependency_cut(self.slot, at, r);
                let m = self.inner.pruned();
                let hit = m.gpu_overlaps(r.base, r.base.saturating_add(r.len));
                let writers = self.probe_writers(&m, word);
                let seq = m.seq;
                let map = crate::mem::MAP_GEN.load(Ordering::Acquire);
                let dst = Self::probe_row(&m, std::array::from_fn(|k| word.saturating_add(4 * k as u64)));
                let src = m.probe_copy.filter(|&(base, _)| base == word).and_then(|(_, row)| Self::probe_row(&m, row));
                drop(m);
                self.spine.log_copy_dependency_cut(dependency_cut, seq, map);
                crate::info!("LIVE COPY read q{} #{} slot={} word={word:#x} range={:#x}+{:#x} pending={hit} writers_covered={writers:x?} sub={} mem={seq:x} map={map:x} dst_row={dst:x?} last_src_row={src:x?}",
                    at.queue, at.seq, self.slot, r.base, r.len, at.submit);
                return hit;
            }
        }
        self.inner.gpu_written(r)
    }

    fn set_forward(&self, c: &super::copyproof::Copied) {
        static COPIES: AtomicU64 = AtomicU64::new(0);
        if let Some((word, at)) = self.copy_hit(c.dst) && COPIES.fetch_add(1, Ordering::Relaxed) < 8 {
            let sources = Self::probe_sources(c, word);
            let first = sources.map_or_else(|| c.source_of(word), |row| row[0]);
            let Some(mut m) = self.inner.mem.try_lock() else {
                crate::info!("LIVE COPY proof busy q{} #{} word={word:#x}", at.queue, at.seq);
                return;
            };
            m.probe_copy = sources.map(|row| (word, row));
            let seq = m.seq;
            let map = crate::mem::MAP_GEN.load(Ordering::Acquire);
            let writers = self.probe_writers(&m, word);
            let dst = Self::probe_row(&m, std::array::from_fn(|k| word.saturating_add(4 * k as u64)));
            let src = sources.and_then(|row| Self::probe_row(&m, row));
            drop(m);
            crate::info!("LIVE COPY proof q{} #{} slot={} word={word:#x} from={:#x} dst={:#x}+{:#x} writers_covered={writers:x?} sub={} mem={seq:x} map={map:x} dst_row={dst:x?} src_row={src:x?}",
                at.queue, at.seq, self.slot, first, c.dst.base, c.dst.len, at.submit);
        }
    }

    fn clip_epoch(&self) -> Option<(u64, u64, u64)> {
        let epoch = self.inner.mem.lock().clips.epoch;
        Some((epoch.checked_add(self.spine.clip_cp_stamp())?, crate::mem::MAP_GEN.load(Ordering::Acquire), super::copyfresh::global().latest()))
    }

    fn content_stamp(&self) -> Option<u64> {
        super::issue::arena::clock::live().stamp(self.inner.content_id?, self.range_mark())
    }

    fn unchanged_since(&self, ranges: &[(u64, u64)], stamp: u64) -> bool {
        let Some(id) = self.inner.content_id else { return false };
        super::issue::arena::clock::live().verdict(
            id, ranges, stamp, &|r, m| self.range_unchanged(r, m), &super::issue::arena::clock::DirectMemory,
        ).is_unchanged()
    }

    fn range_mark(&self) -> Option<RangeMark> {
        let (touched, image) = {
            let mem = self.inner.mem.lock();
            (mem.clips.touched.mark(), mem.clips.image_epoch)
        };
        Some(RangeMark { touched, image, cp: self.spine.clip_cp_stamp(),
            map: crate::mem::MAP_GEN.load(Ordering::Acquire), copies: super::copyfresh::global().latest() })
    }

    fn range_unchanged(&self, r: GuestRange, since: RangeMark) -> Option<bool> {
        let end = r.base.checked_add(r.len).filter(|&e| e > r.base)?;
        // Another writable view of the same pages writes them under other addresses: this range's history is not theirs.
        if crate::mem::has_writable_import_alias(r.base, end) { return None; }
        // Each history is durable and bounded. A lost one proves nothing; a remap elsewhere leaves these bytes alone.
        let mapped = crate::mem::MAP_GEN.load(Ordering::Acquire) == since.map
            || crate::mem::changes_since(since.map)?.1.iter().all(|&(_, lo, hi)| hi <= r.base || end <= lo);
        let copies = super::copyfresh::global();
        let cpu = copies.latest() == since.copies || !copies.changed_since(&[(r.base, r.len)], since.copies);
        let quiet = self.inner.mem.lock().range_quiet(r.base, end, since.touched, since.image)?;
        Some(quiet && mapped && cpu && self.spine.clip_cp_current(r.base, end, since.cp))
    }

    fn ordered_cell_clip(&self, clip: GuestRange, image: vk::Image, layer: u64, home: u64) -> bool {
        let found = self.current_clip(clip, home);
        let ok = matches!(found,
            Some((ClipSource::Cell { image: held, .. }, ClipProof::Cell { layer: stamp })) if held == image && stamp == layer);
        static MISSES: AtomicU64 = AtomicU64::new(0);
        if !ok && MISSES.fetch_add(1, Ordering::Relaxed) < 8 {
            let m = self.inner.mem.lock();
            let ordered = m.clips.images_ordered(&|s, v| self.spine.covered(self.slot, s, v));
            let row = m.clips.rows.range(..=clip.base).next_back().map(|(&a, r)| (a, *r));
            let owner = row.and_then(|(_, r)| match r.ticket.binding.source {
                ClipSource::Cell { image: held, index, .. } => m.clips.images.get(&held)
                    .map(|g| (g.pending, g.array, g.layers.get(&index).map(|t| t.id))),
                _ => None,
            });
            let group = m.clips.images.get(&image).map(|g| (g.pending, g.array, g.layers.len()));
            let epoch = m.clips.epoch;
            drop(m);
            let row_order = row.map(|(_, r)| (self.spine.covered(self.slot, r.ticket.binding.slot, r.ticket.binding.batch),
                r.ticket.binding.current(self.spine, clip)));
            crate::info!("NFRAME LIVE cell_clip miss slot={} clip={:#x}+{:#x} image={image:?} layer={layer:#x} home={home:#x} found={found:x?} ordered={ordered} row={row:x?} row_order={row_order:?} owner={owner:x?} group={group:x?} epoch={epoch:#x} map={:x}",
                self.slot, clip.base, clip.len, crate::mem::MAP_GEN.load(Ordering::Acquire));
        }
        ok
    }

    fn ordered_arena_word(&self, clip: GuestRange, home: u64) -> Option<u32> {
        if (clip.base | clip.len) & 3 != 0 { return None; }
        let (ClipSource::Buffer(_), ClipProof::Word(word)) = self.current_clip(clip, home)? else { return None };
        Some(word)
    }

    fn ordered_fill(&self, fill: RecordedFill, part: GuestRange) -> bool {
        let p = fill.point;
        let Some(end) = part.base.checked_add(part.len) else { return false };
        let Some(delta) = part.base.checked_sub(fill.range.base) else { return false };
        let Some(offset) = p.buffer.offset.checked_add(delta) else { return false };
        if part.len == 0 || p.version == 0 || p.batch == 0 || p.slot >= MAX_QUEUES
            || !delta.checked_add(part.len).is_some_and(|n| n <= fill.range.len && n <= p.buffer.len)
            || !self.spine.covered(self.slot, p.slot, p.batch)
            || self.locate(part).ok() != Some(BufRef { offset, len: part.len, ..p.buffer })
            || crate::mem::MAP_GEN.load(Ordering::Acquire) != p.start.map
            || (super::copyfresh::global().latest() != p.start.events
                && super::copyfresh::global().changed_since(&[(part.base, part.len)], p.start.events))
        {
            return false;
        }
        // Submission ordering can make a future GPU read safe. It cannot
        // certify that a previously recorded fill still has the same value.
        let row = self.inner.mem.lock().filled.range(..=part.base).next_back().map(|(_, &row)| row);
        row.is_some_and(|(to, version, cp)| to >= end && version == p.version
            && self.spine.clip_cp_current(part.base, end, cp))
    }

    fn stencil_copy_stamp(&self) -> u64 {
        self.inner.stencil_copy_stamp()
    }

    fn stencil_copy_current(&self, r: GuestRange, stamp: u64) -> bool {
        self.inner.stencil_copy_current(r, stamp)
    }

    #[cold]
    fn trace_owned_alias_arena(&self, cmd: &str, layer: GuestRange, clip: GuestRange) {
        let (sequence, wide, device_wide, overflow, layer_writes, clip_writes) = {
            let mem = self.inner.mem.lock();
            (mem.seq, mem.wide.len(), mem.device_wide, mem.device_overflow,
                mem.observe_alias_arena(layer), mem.observe_alias_arena(clip))
        };
        let map = crate::mem::MAP_GEN.load(Ordering::Acquire);
        let layer_end = layer.base + layer.len;
        let clip_end = clip.base + clip.len;
        let protected = crate::mem::direct_backing(clip.base, clip_end)
            .is_some_and(crate::mem::direct_backing_current)
            && !crate::mem::has_writable_import_alias(clip.base, clip_end);
        let map_stable = crate::mem::MAP_GEN.load(Ordering::Acquire) == map;
        let mapped = self.inner.host.mapped(clip.base, clip.len);
        let still_current = self.inner.mem.lock().seq == sequence
            && crate::mem::MAP_GEN.load(Ordering::Acquire) == map;
        let verdict = |&(_, _, slot, batch, _): &(u64, u64, usize, u64, u64)| {
            (self.spine.done_value(slot) >= batch, self.spine.covered(self.slot, slot, batch))
        };
        let clip_points: Vec<_> = clip_writes.ranged_sample.iter().map(verdict).collect();
        crate::info!("NFRAME LIVE home_arena {cmd} slot={} owner={:#x}..{layer_end:#x} clip={:#x}..{clip_end:#x} sequence={sequence:x} wide={wide} device_wide={device_wide} overflow={overflow} layer_writes={layer_writes:x?} clip_writes={clip_writes:x?} clip_done_covered={clip_points:?} mapped={mapped} protected={protected} map={map:x} map_stable={map_stable} still_current={still_current}",
            self.slot, layer.base, clip.base);
    }

    fn gpu_pending_write_pieces(&self, r: GuestRange) -> Option<Vec<(u64, u64)>> {
        self.inner.gpu_pending_write_pieces(r)
    }

    fn device_wrote(&self, r: GuestRange) -> bool {
        Arena::device_wrote(self.inner, r)
    }

    fn device_runs(&self) -> Option<DeviceRuns> {
        self.inner.device_runs()
    }

    fn pointer_extent(&self, base: u64, write: bool) -> Result<u64, &'static str> {
        self.inner.pointer_extent(base, write)
    }
}

// ---------------------------------------------------------------------------------------------
// The recorder
// ---------------------------------------------------------------------------------------------

/// The device calls a recorder makes into a command buffer (a fake in the tests).
pub trait CmdOps: Send + Sync {
    /// Whether the command pool for this slot was made from a graphics-capable family.
    fn graphics_queue(&self, _slot: usize) -> bool { true }

    /// Every earlier write to every later read and write (a new command buffer's first command, and a hazard).
    fn barrier_all(&self, cb: vk::CommandBuffer);
    /// Before a CP operation executes: every earlier command has completed and its writes are available to the transfer
    /// and to the host, so a CP write that is a label cannot be seen by the game ahead of the work it follows.
    fn barrier_cp(&self, cb: vk::CommandBuffer);
    /// A batch of queue `slot` begins (`end` false: its first command; it completes at timeline value `value`) or ends (`end` true: its last,
    /// after the images went home; `value` is not used) in `cb`: the engine's GPU timer writes a timestamp (`gputime`). Nothing by default.
    fn gpu_stamp(&self, _slot: usize, _cb: vk::CommandBuffer, _end: bool, _value: u64) {}
    /// A batch of queue `slot` got its command buffer `cb` (whoever opened it, before any command is recorded): the game's GPU stamp
    /// blocks start a new batch here (`gamestamp::begin`). Nothing by default.
    fn batch_begin(&self, _slot: usize, _cb: vk::CommandBuffer) {}
    /// A game GPU stamp of queue `slot` at this place of `cb` (`gamestamp::record`): its booking, or the refusal. None by default.
    fn game_stamp(&self, _slot: usize, _cb: vk::CommandBuffer, _top: bool) -> Result<u64, &'static str> {
        Err(super::gamestamp::name::NOT_MEASURED)
    }
    fn image_barrier(&self, cb: vk::CommandBuffer, image: vk::Image, aspect: vk::ImageAspectFlags, step: ImgStep);
    /// The images a closing batch returns to their home layout (`imagelife`), in one call. Each image is then in its home layout, which
    /// the bindless key table is told (`note_steps`).
    fn images_home(&self, cb: vk::CommandBuffer, images: &[(vk::Image, vk::ImageAspectFlags, ImgStep)]) {
        for &(image, aspect, step) in images {
            self.image_barrier(cb, image, aspect, step);
        }
        note_steps(images);
    }
    /// Images moved to the layouts a command needs, in one call (the carry after a split batch, the move before a command through a
    /// descriptor a shader wrote): the same call as [`CmdOps::images_home`].
    fn images_move(&self, cb: vk::CommandBuffer, images: &[(vk::Image, vk::ImageAspectFlags, ImgStep)]) {
        self.images_home(cb, images);
    }
    fn update_buffer(&self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, data: &[u8]);
    fn copy_buffer(&self, cb: vk::CommandBuffer, src: vk::Buffer, dst: vk::Buffer, src_offset: u64, dst_offset: u64, size: u64);
    fn fill_buffer(&self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, size: u64, value: u32);
    /// Whether the LOD_STATS packet's kernel can run on this device (`lodfeed::ready`: the feedback buffer and the pipeline exist). Asked
    /// before anything is recorded. By default there is no device behind the recorder: [`lodfeed::name::UNAVAILABLE`].
    fn lod_ready(&self) -> Result<(), &'static str> {
        Err(super::lodfeed::name::UNAVAILABLE)
    }
    /// Records the LOD_STATS packet's kernel into `cb` (`lodfeed::record`). The device work goes through the recorder's ops, like every
    /// other command of the batch, so a recorder over a fake device (the tests) never hands its made-up command buffer to the process's
    /// real device. Cost: the same as `lodfeed::record` (two barriers, a bind, push constants and a 1x1x1 dispatch per packet).
    fn lod_record(&self, _cb: vk::CommandBuffer, _dst: &BufRef, _plan: &super::lodfeed::PacketPlan, _ring: u64, _detail: u32) -> Result<(), &'static str> {
        Err(super::lodfeed::name::UNAVAILABLE)
    }
}

/// The images in `steps` are now in the layout each step ends in: told to the bindless key table (`layout_ok` of their entries), as
/// the replay recorder tells it at every layout change (`issue/barrier.rs`). Cost: one lock of the layout book per image.
fn note_steps(steps: &[(vk::Image, vk::ImageAspectFlags, ImgStep)]) {
    for &(image, _, s) in steps {
        note_layout(image, s.new);
    }
}

/// [`CmdOps`] on the process's Vulkan device.
pub struct VkOps;

impl CmdOps for VkOps {
    fn lod_ready(&self) -> Result<(), &'static str> {
        super::lodfeed::ready()
    }

    fn lod_record(&self, cb: vk::CommandBuffer, dst: &BufRef, plan: &super::lodfeed::PacketPlan, ring: u64, detail: u32) -> Result<(), &'static str> {
        super::lodfeed::record(cb, dst, plan, ring, detail)
    }

    fn graphics_queue(&self, slot: usize) -> bool {
        let ctx = crate::gpu::vk::ctx();
        super::submit::family::graphics_for_slot(&ctx.queue_family_properties, slot, ctx.queue_family, ctx.compute.as_ref().map(|queue| queue.family))
    }

    fn gpu_stamp(&self, slot: usize, cb: vk::CommandBuffer, end: bool, value: u64) {
        super::gputime::stamp(slot, cb, end, value);
    }

    fn batch_begin(&self, slot: usize, cb: vk::CommandBuffer) {
        super::gamestamp::begin(slot, cb);
    }

    fn game_stamp(&self, slot: usize, cb: vk::CommandBuffer, top: bool) -> Result<u64, &'static str> {
        super::gamestamp::record(slot, cb, top)
    }

    fn barrier_all(&self, cb: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        unsafe { crate::gpu::vk::ctx().device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb)) };
    }

    fn barrier_cp(&self, cb: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER | vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::HOST_READ | vk::AccessFlags2::HOST_WRITE)];
        unsafe { crate::gpu::vk::ctx().device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb)) };
    }

    fn image_barrier(&self, cb: vk::CommandBuffer, image: vk::Image, aspect: vk::ImageAspectFlags, s: ImgStep) {
        record_step(cb, image, aspect, s);
    }

    fn images_home(&self, cb: vk::CommandBuffer, images: &[(vk::Image, vk::ImageAspectFlags, ImgStep)]) {
        self.images_move(cb, images);
        note_steps(images);
    }

    /// (The recorder that asks for a move tells the key table itself.)
    fn images_move(&self, cb: vk::CommandBuffer, images: &[(vk::Image, vk::ImageAspectFlags, ImgStep)]) {
        record_steps(cb, images);
    }

    fn update_buffer(&self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, data: &[u8]) {
        update_pieces(offset, data, |at, chunk| unsafe { crate::gpu::vk::ctx().device.cmd_update_buffer(cb, buffer, at, chunk) });
    }

    fn copy_buffer(&self, cb: vk::CommandBuffer, src: vk::Buffer, dst: vk::Buffer, src_offset: u64, dst_offset: u64, size: u64) {
        unsafe { crate::gpu::vk::ctx().device.cmd_copy_buffer(cb, src, dst, &[vk::BufferCopy { src_offset, dst_offset, size }]) };
    }

    fn fill_buffer(&self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, size: u64, value: u32) {
        unsafe { crate::gpu::vk::ctx().device.cmd_fill_buffer(cb, buffer, offset, size, value) };
    }
}

/// The most bytes one vkCmdUpdateBuffer may carry.
///
/// Vulkan spec, vkCmdUpdateBuffer valid usage: "dataSize must be less than or equal to 65536", "dstOffset must be a multiple of 4",
/// "dataSize must be a multiple of 4" (VUID-vkCmdUpdateBuffer-dataSize-00037, -dstOffset-00036, -dataSize-00038). The recorder refuses an
/// unaligned write before it gets here (`CP_UNALIGNED`), so every piece of a longer write starts and ends on a dword.
const UPDATE_BUFFER_MAX: usize = 65536;

/// A CP write of `data` at `offset` as the pieces vkCmdUpdateBuffer takes: each at most `UPDATE_BUFFER_MAX` bytes, in order, at its own offset.
/// Per write: one call per 64 KiB, no allocation.
fn update_pieces(offset: u64, data: &[u8], mut each: impl FnMut(u64, &[u8])) {
    for (k, chunk) in data.chunks(UPDATE_BUFFER_MAX).enumerate() {
        each(offset + (UPDATE_BUFFER_MAX * k) as u64, chunk);
    }
}

/// The offset and size of a CP op must be dword aligned. Vulkan spec: vkCmdUpdateBuffer "dstOffset must be a multiple of 4" and "dataSize must be
/// a multiple of 4"; vkCmdFillBuffer "dstOffset must be a multiple of 4" and "size must be a multiple of 4" (VUID-vkCmdFillBuffer-dstOffset-00025,
/// -size-00027). vkCmdCopyBuffer has no such valid usage: its dword rule is the engine's own (a CP copy moves dwords), kept as a named refusal.
const CP_UNALIGNED: &str = "cp_unaligned";

/// One game queue's recorder: its command buffer is the queue's open batch.
pub struct SpineRecorder {
    spine: Arc<Spine>,
    slot: usize,
    graphics_queue: bool,
    arena: Arc<LiveArena>,
    ops: Arc<dyn CmdOps>,
    cb: vk::CommandBuffer,
    hazards: Hazards,
    /// The last failure to open a command buffer, taken by `failed`.
    failed: Cell<Option<&'static str>>,
    /// Another number each time a batch's command buffer is begun (`Recorder::recording`: what a bound table is valid for; a pooled
    /// command buffer keeps its handle across batches).
    recording: u64,
    /// The timeline value of the batch this recorder's state is for (0: none yet); another value is a new batch (`begin`).
    batch: u64,
    /// The write epoch (`Recorder::write_epoch`) and what the recorder owes after a read or a write through an address no range names:
    /// the same state and rules as the replay recorder (`issue/barrier.rs`).
    unb: Unbounded,
    /// The gfx queue's rendering-instance leaf (L4). Nothing is recorded inside an instance but its draws: a barrier, a CP operation and a batch's
    /// end end it first (`RenderLeaf::close_if` of this recorder's own command buffer; another queue's recorder never ends it).
    leaf: Arc<RenderLeaf>,
    /// The uses the command being recorded has declared since its last `cmd()` (a command declares its uses, then takes its command
    /// buffer): if a wait for another queue closes the batch between two of them, they are declared again in the new batch (`carry`).
    pending_images: Vec<ImageUse>,
    fill_scope: Cell<Option<FillStart>>,
    declared_fill: Cell<Option<FillHandle>>,
    declared_cells: OutputList<(ClipTicket, u32, Use)>,
    pending_outputs: OutputList<(vk::Image, Use, u64)>,
    command_outputs: OutputList<(vk::Image, Use, u64)>,
    claims: ReservationBook,
    lifetime: Option<TextureLifetimeRecording>,
    pending_bufs: Vec<(BufRef, Use, bool, u8)>,
    /// The device offers this queue graphics side batches (`Spine::side_offered`: its family cannot record depth or stencil copies, the main family can).
    side_ok: bool,
    /// How many map-work scopes are open (`side_scope_begin`): a side batch opens only inside one.
    side_scope: u32,
    /// The graphics side batch being recorded (`submit::side`): while it is open every command goes into its command buffer.
    side: Option<OpenSide>,
    /// The packet the last command-processor operation came from, and how many operations it has made (`CpOrder`).
    cp_order: CpOrder,
}

/// Where a command-processor operation (WRITE_DATA, RELEASE_MEM data, DMA_DATA copy and fill, LOD stats) of a queue sits among the queue's
/// commands, so that its version in the resource history is ordered the way the queue runs it.
///
/// The reader hands the live queue the `At` of the packet that made the operation (the same `At` a draw or dispatch carries: the queue, the
/// submission, the packet's address and the queue's packet number), so a CP write is ordered by queue order against every command and every
/// other CP operation of the queue. `ordinal` orders the operations of one packet (they share the batch and recording, or have no order).
/// Costs a few integer stores per CP operation.
#[derive(Default)]
struct CpOrder {
    at: Option<At>,
    ordinal: u32,
}

#[derive(Clone, Copy)]
struct FillHandle {
    scope: u64,
    b: BufRef,
    cb: vk::CommandBuffer,
    batch: u64,
    version: u64,
    ticket: Option<ClipTicket>,
}

/// A graphics side batch being recorded (`SpineRecorder::open_side`): its command buffer and pool, the batch of the queue it follows, and the uses the
/// command being recorded had declared before it opened (declared again in the batch after it, `carry`).
struct OpenSide {
    cb: vk::CommandBuffer,
    pool: usize,
    after: u64,
    batch: super::resource::Batch,
    images: Vec<ImageUse>,
    bufs: Vec<(BufRef, Use, bool, u8)>,
}

// Command operations normally use small ordinals for the attachment load,
// draw, and other steps. Reserve an earlier range when a bind initializes a
// lifetime. An already-issued operation keeps its ordinal on revalidation.
const TEXTURE_LIFETIME_ORDINALS: u32 = 1 << 16;

struct TextureLifetimeRecording {
    at: At,
    next: u32,
    active: bool,
}

/// The steps every batch of a game queue starts with, run once by `Spine::open_cmd_batch` whoever opens the batch's command buffer (the live
/// recorder's first command, or a same-queue wait's barrier), under the queue's lock, before anything is recorded in `cb` (`value` is the
/// batch's timeline value):
/// 1. the game's GPU stamp blocks start a new batch (`CmdOps::batch_begin`: a stamp of a later batch never joins an earlier batch's block);
/// 2. the begin barrier (`CmdOps::barrier_all`): Vulkan synchronization2, "the first synchronization scope includes all commands that occur
///    earlier in submission order" than the barrier, so it orders every earlier batch's writes on the queue before this batch's reads and
///    writes (a command buffer boundary is no dependency by itself);
/// 3. the GPU timer's begin stamp (`CmdOps::gpu_stamp`, paired with the end stamp the spine's batch-end hook writes).
fn begin_steps(ops: &dyn CmdOps, slot: usize, cb: vk::CommandBuffer, value: u64) {
    ops.batch_begin(slot, cb);
    ops.barrier_all(cb);
    ops.gpu_stamp(slot, cb, false, value);
}

/// The stop name of a wait that closed a batch while a graphics side batch was being recorded (never expected: the batch after a side batch is empty).
pub const GRAPHICS_SIDE_SPLIT: &str = "graphics_side_split";

/// Most times a carry starts over because a later use of the same command needs another wait (never expected above one or two).
const CARRY_MAX: usize = 64;

impl SpineRecorder {
    pub fn new(spine: Arc<Spine>, slot: usize, arena: Arc<LiveArena>, ops: Box<dyn CmdOps>, leaf: Arc<RenderLeaf>) -> SpineRecorder {
        let ops: Arc<dyn CmdOps> = Arc::from(ops);
        // L3: the queue's images go back to their home layout as each of its batches closes (`imagelife`).
        arena.life().attach(slot, ops.clone());
        let a = arena.clone();
        let l = leaf.clone();
        let o = ops.clone();
        // (The begin steps of every batch, whoever opens its command buffer: the recorder's first command or a same-queue wait's barrier.)
        let ob = ops.clone();
        spine.set_batch_begin(Box::new(move |slot, cmd, value| begin_steps(&*ob, slot, vk::CommandBuffer::from_raw(cmd), value)));
        spine.set_batch_end(Box::new(move |slot, cmd| {
            let cb = vk::CommandBuffer::from_raw(cmd);
            // (L4: an open rendering instance ends first. The barriers that return the images come after it, and so does vkEndCommandBuffer:
            // VUID-vkEndCommandBuffer-commandBuffer-00060, "there must not be an active render pass instance".)
            l.close_if(cb);
            a.life().close_batch(slot, cb);
            // (The GPU timer's end stamp is the batch's last command.)
            o.gpu_stamp(slot, cb, true, 0);
        }));
        let side_ok = spine.side_offered(slot);
        SpineRecorder {
            spine,
            slot,
            graphics_queue: ops.graphics_queue(slot),
            arena,
            ops,
            cb: vk::CommandBuffer::null(),
            hazards: Hazards::default(),
            failed: Cell::new(None),
            recording: 1,
            batch: 0,
            unb: Unbounded::default(),
            leaf,
            pending_images: Vec::new(),
            fill_scope: Cell::new(None),
            declared_fill: Cell::new(None),
            declared_cells: OutputList::default(),
            pending_outputs: OutputList::default(),
            command_outputs: OutputList::default(),
            claims: ReservationBook::default(),
            lifetime: None,
            pending_bufs: Vec::new(),
            side_ok,
            side_scope: 0,
            side: None,
            cp_order: CpOrder::default(),
        }
    }

    /// The command buffer the recorder records into now: the graphics side batch's while one is open, else the open batch's.
    #[inline]
    fn current_cb(&self) -> vk::CommandBuffer {
        self.side.as_ref().map_or(self.cb, |s| s.cb)
    }

    fn publish_writes(
        &mut self, store: &LiveShared, writes: &mut Vec<super::resource::RecordedWrite>,
        validation: Option<&dyn super::resource::LookupValidation>, ids: &mut Vec<super::resource::VersionId>,
    ) -> Result<(), &'static str> {
        let mut claims = OutputList::default();
        let mut cells = OutputList::default();
        if let Some(write) = writes.first() {
            self.protect_missing_siblings(write.declaration().op.at, |_| {})?;
        }
        for pieces in writes.chunk_by(|left, right| left.claim() == right.claim()) {
            claims.push_piece(pieces[0].claim())?;
            if let Some(ticket) = pieces[0].cell_ticket {
                let (home, layer) = pieces[0].stamps();
                cells.push_piece((ticket, home, layer.ok_or("write_image_stamp_unproven")?))?;
            }
        }
        // H1: the store's old bytes that no GPU write and no pending CP effect of any queue speaks for are the CPU's (`adopt_old_contents`). The
        // spine answers the pending CP effects for this queue's slot; the deferred completion-thread caller has no slot and passes none.
        let spine = &self.spine;
        let slot = self.slot;
        let op = store.publish_claims_with(writes, validation, ids, Some(&|start, end| spine.gpu_read_hits_cp_effect(slot, start, end)))?;
        self.mark_published(op, &claims);
        for &(ticket, home, layer) in cells.iter() {
            let r = ticket.binding.range;
            if ticket.binding.current(&self.spine, r) {
                self.arena.mem.lock().clips.publish(ticket, r, home, ClipProof::Cell { layer });
            }
        }
        Ok(())
    }

    /// Ends the rendering instance open in this recorder's command buffer, if there is one (one atomic load when none).
    #[inline]
    pub fn end_rendering(&self) {
        self.leaf.close_if(self.current_cb());
    }

    /// Opens a graphics side batch (`submit::side`): the open batch closes (its end returns the images to their home layout), a command buffer of a
    /// graphics family's pool is taken, and every command from here to `close_side` is recorded into it. The uses the command being recorded had
    /// declared are kept for the batch after it. False (noted for `failed`): the queue could not give one.
    fn open_side(&mut self) -> bool {
        // (L4: an open rendering instance ends before the batch does.)
        self.leaf.close_if(self.cb);
        let after = match self.spine.side_split(self.slot) {
            Ok(v) => v,
            Err(Stop(n)) => {
                self.failed.set(Some(n));
                return false;
            }
        };
        let (raw, pool) = match self.spine.side_cmd(self.slot) {
            Ok(c) => c,
            Err(Stop(n)) => {
                self.failed.set(Some(n));
                return false;
            }
        };
        let batch = match self.spine.side_recording_batch(self.slot, pool, after) {
            Ok(batch) => batch,
            Err(Stop(why)) => {
                self.spine.stop_session(why);
                self.failed.set(Some(why));
                return false;
            }
        };
        self.side = Some(OpenSide {
            cb: vk::CommandBuffer::from_raw(raw),
            pool,
            after,
            batch,
            images: std::mem::take(&mut self.pending_images),
            bufs: std::mem::take(&mut self.pending_bufs),
        });
        self.hazards.reset();
        self.recording += 1;
        true
    }

    /// Ends the graphics side batch: its images go home inside it, it is queued behind the batch it follows and the next batch waits it, and the
    /// uses the command had declared before it are declared again in that next batch (`carry`, the rule of a wait's split).
    fn close_side(&mut self) -> Result<(), &'static str> {
        let Some(open) = self.side.take() else { return Ok(()) };
        self.leaf.close_if(open.cb);
        self.arena.life().close_batch(self.slot, open.cb);
        let queued = self.spine.queue_side(self.slot, vk::Handle::as_raw(open.cb), open.pool, open.after);
        self.hazards.reset();
        self.recording += 1;
        self.pending_images = open.images;
        self.pending_bufs = open.bufs;
        if let Some(n) = match queued {
            Ok(value) if value == open.batch.value => None,
            Ok(_) => Some("write_side_batch_changed"),
            Err(Stop(why)) => Some(why),
        } {
            self.spine.stop_session(n);
            self.pending_images.clear();
            self.pending_bufs.clear();
            self.failed.set(Some(n));
            return Err(n);
        }
        if !self.carry() {
            return Err(self.failed.take().unwrap_or("live_no_command_buffer"));
        }
        Ok(())
    }

    /// The open batch's command buffer. A batch's first use forgets the hazards (the batch began with a memory barrier: `begin_steps`, run by
    /// whoever opened its command buffer). None: the queue could not give one (noted for `failed`).
    fn begin(&mut self) -> Option<vk::CommandBuffer> {
        // A graphics side batch is being recorded: the command goes into it (it sits between two batches of the queue).
        if let Some(open) = &self.side {
            return Some(open.cb);
        }
        match self.spine.open_cmd_batch(self.slot) {
            Ok((raw, value, _)) => {
                self.cb = vk::CommandBuffer::from_raw(raw);
                // (A batch another call began, a same-queue wait's barrier, ran the begin steps already: only this recorder's own state starts over.)
                if value != self.batch {
                    self.batch = value;
                    self.hazards.reset();
                    // (The begin barrier covers both debts: every earlier command of the queue is ordered before the batch.)
                    self.unb.settle();
                    self.recording += 1;
                }
                Some(self.cb)
            }
            Err(Stop(n)) => {
                self.failed.set(Some(n));
                None
            }
        }
    }

    /// The hazard key of a buffer range: guest address for a window (windows of the same memory may overlap, and the
    /// recorder must still see the hazard), buffer and offset for any other buffer.
    fn key(&self, b: &BufRef) -> (u64, u64, u64) {
        match self.arena.guest_range(b) {
            Some(r) => (0, r.base, r.base + r.len),
            None => (b.buffer.as_raw(), b.offset, b.offset + b.len),
        }
    }

    fn use_buffer(&mut self, b: BufRef, u: Use, note_write: bool, kind: u8) -> Option<vk::CommandBuffer> {
        let cb = self.begin()?;
        // Vulkan, "Memory Dependencies": a write is visible to a later access, and a read is ordered before a later write, only through a
        // dependency between them. A command that touched memory by an address no range names (`write_unbounded`, `read_unbounded`)
        // left nothing in the hazard table: one global barrier covers it, before a use of anything after such a write, and before a
        // writing use after such a read (both debts are asked, so each is settled).
        let (after_write, after_read) = (self.unb.take_write(), self.unb.take_read_for(u));
        if after_write || after_read {
            // (L4: a barrier is recorded outside a rendering instance.)
            self.leaf.close_if(cb);
            self.ops.barrier_all(cb);
            self.hazards.reset();
        }
        let (k, s, e) = self.key(&b);
        if self.hazards.note(k, s, e, u) {
            self.leaf.close_if(cb);
            self.ops.barrier_all(cb);
        }
        self.unb.count_use(u);
        // The game's CPU does not see what this writes until the batch is done: the arena refuses the range till then.
        if note_write && matches!(u, Use::Write | Use::TransferDst) {
            let batch = self.spine.open_value(self.slot);
            if u == Use::Write && kind == crate::heapprobe::KIND_SHADER && let Some(scope) = self.fill_scope.get() {
                // Multiple declarations (including re-declaration after a batch split)
                // are ambiguous here. Keep all their hazards and publish none of them.
                if self.declared_fill.get().is_none() && self.side.is_none() && batch == self.batch
                    && let Some(handle) = self.arena.watch_fill(b, scope, cb, self.slot, batch, &self.spine)
                {
                    self.declared_fill.set(Some(handle));
                    return Some(cb);
                }
                self.fill_scope.set(None);
                self.declared_fill.set(None);
            }
            self.arena.note_gpu_write(&b, self.slot, batch, kind);
        }
        Some(cb)
    }

    fn current_ticket(&self, t: ClipTicket, cb: vk::CommandBuffer) -> bool {
        let b = t.binding;
        self.failed.get().is_none() && self.side.is_none() && self.cb == cb && b.cb == cb
            && self.arena.mem.lock().clips.images_ordered(&|s, v| self.spine.covered(self.slot, s, v))
            && self.slot == b.slot && self.batch == b.batch && self.spine.open_value(self.slot) == b.batch
            && b.current(&self.spine, b.range)
    }

    /// A game GPU stamp (`LiveCp::stamp`) in the open batch's command buffer. No barrier and no end of a rendering instance: a timestamp
    /// orders itself after the earlier work (vkCmdWriteTimestamp2) and may be written inside an instance (the engine sets no view mask).
    fn cp_stamp(&mut self, top: bool) -> Result<u64, &'static str> {
        let cb = self.begin().ok_or_else(|| self.failed.take().unwrap_or("live_no_command_buffer"))?;
        self.ops.game_stamp(self.slot, cb, top)
    }

    /// Before a CP op: everything earlier has completed (see [`CmdOps::barrier_cp`]); nothing before it is a hazard now.
    fn order_cp(&mut self) -> Result<vk::CommandBuffer, &'static str> {
        let cb = self.begin().ok_or_else(|| self.failed.take().unwrap_or("live_no_command_buffer"))?;
        // (A transfer command and the barrier before it are recorded outside a rendering instance: VUID-vkCmdCopyBuffer-renderpass and siblings.)
        self.leaf.close_if(cb);
        self.ops.barrier_cp(cb);
        self.hazards.reset();
        self.pending_images.clear();
        self.pending_bufs.clear();
        Ok(cb)
    }

    /// The LOD_STATS packet's kernel (`lodfeed::record`): the entries of the game's buffer `dst` from the feedback buffer, which is reset. A shader
    /// write of `dst` as far as the books go (the game's CPU does not see it until the batch is done).
    fn cp_lod_stats(&mut self, dst: BufRef, plan: &super::lodfeed::PacketPlan, ring: u64) -> Result<(), &'static str> {
        if dst.offset % 4 != 0 || dst.len != rdna::translate::lodfeed::GAME_BYTES {
            return Err(CP_UNALIGNED);
        }
        self.ops.lod_ready()?;
        let cb = self.order_cp()?;
        self.use_buffer(dst, Use::Write, true, crate::heapprobe::KIND_FILL);
        self.ops.lod_record(cb, &dst, plan, ring, self.slot as u32)
    }

    /// A consumer call (a command the reader hands the engine) begins: the uses the lists hold are a command's that never took its command
    /// buffer (it was skipped or refused after declaring some), so they are dropped. A command's list is then its own uses and nothing
    /// else, however many it declares, and a carry is exact (one Vec clear per call).
    pub fn begin_call(&mut self) {
        self.claims.clear_call();
        self.lifetime = None;
        self.fill_scope.set(None);
        self.declared_fill.set(None);
        self.declared_cells.clear();
        self.pending_outputs.clear();
        self.command_outputs.clear();
        self.pending_images.clear();
        self.pending_bufs.clear();
    }

    /// Records the waits `need` names on the device (no CPU wait), for a use `u` of an image (None: a command through a descriptor a
    /// shader wrote). Ok(true): one of them closed the open batch, so this command's earlier uses have to be declared again
    /// (`carry`). Err: the queue stopped (noted for `failed`).
    fn wait_for(&mut self, need: &[Need], u: Option<Use>) -> Result<bool, ()> {
        let stats = self.arena.life().stats();
        let mut closed = false;
        for n in need {
            match self.spine.gpu_wait(self.slot, n.slot, n.value) {
                Ok(c) => {
                    match u {
                        Some(u) => {
                            stats.cross_waits.fetch_add(1, Ordering::Relaxed);
                            if !n.wrote && !super::issue::barrier::writes(u) {
                                stats.cross_waits_read_after_read.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        None => {
                            stats.unbounded_waits.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    if c {
                        stats.batch_splits.fetch_add(1, Ordering::Relaxed);
                        closed = true;
                        if self.side.is_some() {
                            // The batch after a side batch holds nothing while the side is recorded, so a wait cannot close one with work in it.
                            self.failed.set(Some(GRAPHICS_SIDE_SPLIT));
                            return Err(());
                        }
                    }
                }
                Err(Stop(n)) => {
                    self.failed.set(Some(n));
                    return Err(());
                }
            }
        }
        Ok(closed)
    }

    /// The images queue `slot` is still waiting for before a use of `image` (a look: nothing is claimed).
    fn image_needs(&self, image: vk::Image) -> Vec<Need> {
        let (spine, slot) = (&*self.spine, self.slot);
        self.arena.life().needs(slot, image, &|s, v| spine.covered(slot, s, v))
    }

    /// Claims `image` for a use `u` in the open batch (which has its command buffer). Ok: the barrier the use needs before it.
    /// Err: another queue's use is not covered (nothing was claimed: `Refuse::Need`), or the image was replaced by a reshape (`Refuse::Buried`).
    fn claim_image(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, u: Use, intent: ImageIntent) -> Result<ImageSteps, Refuse> {
        let (spine, slot) = (&*self.spine, self.slot);
        let batch = spine.open_value(slot);
        let step = self.arena.life().enter_steps(slot, image, aspect, u, batch, &|s, v| spine.covered(slot, s, v), intent)?;
        if super::issue::barrier::writes(u) {
            let storage = u == Use::Write && aspect == vk::ImageAspectFlags::COLOR
                && matches!(intent, ImageIntent::Preserve) && self.side.is_none();
            let color = u == Use::Color && aspect == vk::ImageAspectFlags::COLOR && self.side.is_none()
                && self.graphics_queue && matches!(intent, ImageIntent::ColorAttachment { level: 0, first: 0, count: 1, general: false });
            let mut mem = self.arena.mem.lock();
            let claim = if color { mem.clips.color_write(image, slot, batch) } else { mem.clips.image_write(image, slot, batch, storage) };
            if storage || color {
                self.pending_outputs.remove_where(|(held, usage, _)| *held == image && *usage == u);
                if self.pending_outputs.push((image, u, claim)).is_err() {
                    mem.clips.resolve_image(claim, ImageEffect::Discarded);
                    self.failed.set(Some("write_output_limit"));
                }
            }
        }
        self.hazards.note_image(u);
        Ok(step)
    }

    /// A wait for another queue closed the batch this command's earlier uses were declared in (each image went home with it, each
    /// buffer's hazard was forgotten): declare them again in the new batch, the images' barriers in one call. If a use needs a wait of
    /// its own the batch closes again and the carry starts over. Cost: nothing without a split; with one, one claim per use the
    /// command had declared.
    fn carry(&mut self) -> bool {
        if self.pending_images.is_empty() && self.pending_bufs.is_empty() {
            return true;
        }
        for _ in 0..CARRY_MAX {
            let Some(cb) = self.begin() else { return false };
            self.pending_outputs.clear();
            for (b, u, note, kind) in self.pending_bufs.clone() {
                self.use_buffer(b, u, note, kind);
            }
            let mut steps: Vec<(vk::Image, vk::ImageAspectFlags, ImgStep)> = Vec::new();
            let mut again = false;
            for ImageUse { image, aspect, usage, intent } in self.pending_images.clone() {
                match self.claim_image(image, aspect, usage, intent) {
                    Ok(step) => {
                        // (Declared again in the new batch, from home: the key table is told the layout the use needs.)
                        note_layout(image, intent.layout(usage, aspect));
                        step.append(&mut steps, image, aspect);
                    }
                    Err(Refuse::Buried) => {
                        // Earlier claims already advanced their tracked layouts.
                        self.flush_image_steps(&mut steps);
                        return self.refuse_buried();
                    }
                    Err(Refuse::Need(need)) => {
                        // What is claimed so far is recorded before the wait closes the batch (its images then go home from the
                        // layouts recorded here).
                        if !steps.is_empty() {
                            self.leaf.close_if(cb);
                            self.ops.images_move(cb, &steps);
                            steps.clear();
                        }
                        if self.wait_for(&need, Some(usage)).is_err() {
                            return false;
                        }
                        again = true;
                        break;
                    }
                }
            }
            if !again {
                if !steps.is_empty() {
                    self.leaf.close_if(cb);
                    self.ops.images_move(cb, &steps);
                }
                self.arena.life().stats().carried.fetch_add(self.pending_images.len() as u64, Ordering::Relaxed);
                return true;
            }
        }
        self.arena.life().stats().carry_unsettled.fetch_add(1, Ordering::Relaxed);
        self.failed.set(Some(super::imagelife::CARRY_UNSETTLED));
        false
    }

    fn flush_image_steps(&mut self, steps: &mut Vec<(vk::Image, vk::ImageAspectFlags, ImgStep)>) {
        if !steps.is_empty() {
            let cb = self.current_cb();
            self.leaf.close_if(cb);
            self.ops.images_move(cb, steps);
            steps.clear();
        }
    }

    /// One use of an image declared in the open batch: waits for what another queue left uncovered (before the command buffer is
    /// opened, so a wait never closes a batch that holds only the barrier that begins it), claims the image, records the barrier.
    fn declare_image(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, u: Use, intent: ImageIntent, mut batch: Option<&mut Vec<(vk::Image, vk::ImageAspectFlags, ImgStep)>>) -> bool {
        for _ in 0..CARRY_MAX {
            let need = self.image_needs(image);
            if !need.is_empty() {
                if let Some(steps) = batch.as_deref_mut() {
                    self.flush_image_steps(steps);
                }
                match self.wait_for(&need, Some(u)) {
                    Ok(true) => {
                        if !self.carry() {
                            return false;
                        }
                    }
                    Ok(false) => {}
                    Err(()) => return false,
                }
                continue;
            }
            let Some(cb) = self.begin() else { return false };
            // A command wrote through a descriptor a shader wrote (it may have written this image), or read memory no range names (a
            // writing use waits for it): one global barrier. Both debts are asked, so each is settled.
            let (after_write, after_read) = (self.unb.take_write(), self.unb.take_read_for(u));
            if after_write || after_read {
                if let Some(steps) = batch.as_deref_mut() {
                    self.flush_image_steps(steps);
                }
                // (L4: a barrier is recorded outside a rendering instance.)
                self.leaf.close_if(cb);
                self.ops.barrier_all(cb);
                self.hazards.reset();
            }
            match self.claim_image(image, aspect, u, intent) {
                Ok(step) => {
                    // The image is in the layout the use needs (a use with no step is in it already): the key table is told, whether or
                    // not a barrier was needed (the first use of an image at its home layout needs none).
                    note_layout(image, intent.layout(u, aspect));
                    if let Some(steps) = batch.as_deref_mut() {
                        step.append(steps, image, aspect);
                        return true;
                    }
                    match step {
                        ImageSteps::None => {}
                        ImageSteps::One(s) => {
                            self.leaf.close_if(cb);
                            self.ops.image_barrier(cb, image, aspect, s);
                        }
                        steps @ ImageSteps::Split(_) => {
                            self.leaf.close_if(cb);
                            let mut list = Vec::new();
                            steps.append(&mut list, image, aspect);
                            self.ops.images_move(cb, &list);
                        }
                    }
                    return true;
                }
                Err(Refuse::Buried) => return self.refuse_buried(),
                // Another queue claimed the image between the look and the claim: wait for it, then ask again.
                Err(Refuse::Need(need)) => {
                    if let Some(steps) = batch.as_deref_mut() {
                        self.flush_image_steps(steps);
                    }
                    match self.wait_for(&need, Some(u)) {
                        Ok(true) => {
                            if !self.carry() {
                                return false;
                            }
                        }
                        Ok(false) => {}
                        Err(()) => return false,
                    }
                }
            }
        }
        self.arena.life().stats().carry_unsettled.fetch_add(1, Ordering::Relaxed);
        self.failed.set(Some(super::imagelife::CARRY_UNSETTLED));
        false
    }

    /// A use of an image a reshape replaced (`ImageLife::bury`): the command is refused by name (the use was counted by the image table).
    fn refuse_buried(&mut self) -> bool {
        self.failed.set(Some(super::imagelife::USED_AFTER_RESHAPE));
        false
    }

    /// The batches of other queues a command through a descriptor a shader wrote is not yet ordered after.
    fn unbounded_needs(&self) -> Vec<Need> {
        let (spine, slot) = (&*self.spine, self.slot);
        self.arena.life().unbounded_needs(slot, &|s, v| spine.covered(slot, s, v))
    }
}

impl SpineRecorder {
    fn cell_reservation(&self, surface: Surface, (first, count): (u32, u32), usage: Option<Use>) -> Option<ClipTicket> {
        let source = ClipSource::Cell { image: surface.image, writer: surface.base, index: first, view: surface.view };
        self.declared_cells.iter().find_map(|&(ticket, n, u)| {
            (n == count && ticket.binding.source == source && usage.is_none_or(|expected| u == expected)).then_some(ticket)
        })
    }

    fn reserve_image_cell(&mut self, cb: vk::CommandBuffer, surface: Surface, index: u32, r: GuestRange, count: u32, usage: Use) {
        let Some((image, _, claim)) = self.command_outputs.remove_where(|(held, u, _)| *held == surface.image && *u == usage) else {
            if array_reserve_trace(count) {
                crate::info!("NFRAME LIVE cell_reserve exit=write_claim_missing slot={} batch={:#x} image={:#x} range={:#x}+{:#x} count={count}",
                    self.slot, self.batch, surface.base, r.base, r.len);
            }
            return;
        };
        let exit = if image != surface.image || image == vk::Image::null() { Some("other_image") }
            else if self.failed.get().is_some() { Some("failed") }
            else if self.side.is_some() { Some("side") }
            else if self.cb != cb { Some("command_buffer") }
            else if self.spine.open_value(self.slot) != self.batch { Some("batch_closed") }
            else if self.arena.life().last_of(image)[self.slot] != self.batch { Some("image_batch") }
            else { None };
        if let Some(exit) = exit {
            // The claim's write still happened or may: its extent is not this view's.
            self.arena.mem.lock().clips.resolve_image(claim, ImageEffect::Discarded);
            if array_reserve_trace(count) {
                crate::info!("NFRAME LIVE cell_reserve exit={exit} slot={} batch={:#x} image={image:?} claim={claim:#x} range={:#x}+{:#x} count={count}",
                    self.slot, self.batch, r.base, r.len);
            }
            return;
        }
        let source = ClipSource::Cell { image, writer: surface.base, index, view: surface.view };
        // The selected layers need not share one physical allocation. Each
        // receipt is a single layer, so book each layer's own backing.
        let capture = || -> CellCaptures {
            let whole = ClipBinding::capture(&self.spine, r, source, self.slot, self.batch, cb);
            let split = if whole.is_none() && count > 1 {
                ClipBinding::capture_layers(&self.spine, r, count, source, self.slot, self.batch, cb)
            } else { None };
            // Each layer of the view on its own, should the view as a whole not hold.
            let stride = r.len / u64::from(count.max(1));
            let members = if count < 2 { None } else if let Some(w) = whole {
                Some((w, (0..u64::from(count)).map(|i| w.backing.physical.checked_add(i * stride)
                    .map(|physical| crate::mem::DirectBacking { physical, len: stride, ..w.backing })).collect::<Vec<_>>()))
            } else if let Some((s, pieces)) = &split {
                Some((*s, pieces.iter().copied().map(Some).collect()))
            } else {
                ClipBinding::capture_members(&self.spine, r, count, source, self.slot, self.batch, cb)
            };
            (whole, split, members)
        };
        let mut captures = capture();
        // A view some layer of which no capture took: its marks may be undated (`take_cell_marks`). Take them once, before
        // the arena lock, and capture again from that take. Without a dated capture the first stays: each binding asks its
        // own stamp again at publication and use (`current`), so one the take reset is refused there, never assumed.
        let undated = captures.0.is_none() && captures.1.is_none()
            && captures.2.as_ref().is_none_or(|m| m.1.iter().any(Option::is_none));
        let marks = if undated {
            match self.arena.resource_providers.get() {
                Some(providers) => providers.cpu.capture(r).ok().map(|cursor| cursor.run.watch),
                None => take_cell_marks(r),
            }
        } else {
            None
        };
        let dated = marks.map(|stamp| (stamp, capture())).filter(|(stamp, again)| captures_dated(again, *stamp));
        let mut retook = None;
        if let Some((stamp, again)) = dated {
            captures = again;
            retook = Some(stamp);
        }
        let (whole, split, members) = captures;
        let b = whole.or(split.as_ref().map(|s| s.0));
        static MISSES: AtomicU64 = AtomicU64::new(0);
        let budget = || if count > 1 { array_reserve_trace(count) } else { MISSES.fetch_add(1, Ordering::Relaxed) < 8 };
        // Read before the arena lock: the kernel map lock is never taken under it.
        let uncaptured = (b.is_none() && budget()).then(|| cell_backing_report(r, count));
        // The command declared exactly one written image view: its claim wrote these bytes and no others,
        // held or refused below. Another writable mapping of them, or no captured backing, leaves the extent unproven.
        let effect = match r.base.checked_add(r.len).filter(|&end| end > r.base) {
            Some(end) if crate::mem::has_writable_import_alias(r.base, end) => ImageEffect::Alias,
            Some(end) if b.is_some() => ImageEffect::Range(r.base, end),
            _ => ImageEffect::Unmapped,
        };
        let pieces = split.as_ref().map_or(&[][..], |s| s.1.as_slice());
        let mut mem = self.arena.pruned();
        let (ticket, booked) = mem.reserve_clip_view(b, Some(claim), count, pieces, members.as_ref(),
            &|s, v| self.spine.covered(self.slot, s, v));
        mem.clips.resolve_image(claim, effect);
        if let Some(n) = booked {
            if array_reserve_trace(count) {
                crate::info!("NFRAME LIVE cell_reserve members slot={} batch={:#x} image={image:?} claim={claim:#x} range={:#x}+{:#x} booked={n}/{count} captured={} dated={retook:x?}",
                    self.slot, self.batch, r.base, r.len, b.is_some());
            }
        }
        if ticket.is_none() && (uncaptured.is_some() || (b.is_some() && budget())) {
            let group = mem.clips.images.get(&image).map(|g| (g.pending, g.array, g.layers.len()));
            let ordered = mem.clips.images_ordered(&|s, v| self.spine.covered(self.slot, s, v));
            let (backing, unproven, alias, watch) = uncaptured.unwrap_or(("captured", 0, false, "-"));
            crate::info!("NFRAME LIVE cell_reserve miss slot={} batch={:#x} image={image:?} claim={claim:#x} range={:#x}+{:#x} count={count} captured={} split={} backing={backing} unproven_runs={unproven} alias={alias} watch={watch} take={undated}/{marks:x?}/{retook:x?} group={group:x?} epoch={:#x} ordered={ordered} wide={}",
                self.slot, self.batch, r.base, r.len, b.is_some(), split.is_some(), mem.clips.epoch, !mem.wide.is_empty());
        }
        if let Some(ticket) = ticket {
            if self.declared_cells.push((ticket, count, usage)).is_err() {
                self.failed.set(Some("write_output_limit"));
            }
        }
    }

}

/// A command-processor data write as the resource history sees it (`LiveQueue::cp_store`). Vulkan: a transfer write (vkCmdUpdateBuffer,
/// vkCmdFillBuffer, vkCmdCopyBuffer) is a GPU write of the buffer range, in the order the queue records it; a later read of those bytes
/// by a dispatch is ordered after it by the barrier `order_cp` records, and finds it in the history as it finds a dispatch's write.
impl SpineRecorder {
    /// The next CP operation of the open batch, made by the packet at `at`: ordered by the queue's packet order against every command and CP
    /// operation of the queue, and by `ordinal` against the other operations of the same packet.
    fn cp_operation(&mut self, at: At) -> Result<super::resource::Operation, &'static str> {
        use super::resource::WriteClaims;
        if self.cp_order.at != Some(at) {
            self.cp_order = CpOrder { at: Some(at), ordinal: 0 };
        }
        self.cp_order.ordinal += 1;
        self.operation(at, self.cp_order.ordinal)
    }

    /// Runs the CP write `record` over `region` and publishes its version: the bytes of `region` hold `content` in the history from this
    /// operation on, and a refused writer's blocker over exactly those bytes is retired (`History::publish`). `runs` are the bytes' backing.
    /// The first result is the write's own: an Err means `record` failed and nothing was published. The second is why the version could not be
    /// published after the write was recorded (the write stands; a blocker is installed over its bytes, so no later read takes the older
    /// version of them).
    fn cp_publish(
        &mut self, at: At, region: super::resource::Region, runs: &[super::resource::Backing],
        content: impl FnOnce(super::resource::Operation) -> super::resource::Content,
        record: impl FnOnce(&mut Self) -> Result<(), &'static str>,
    ) -> (Result<(), &'static str>, Option<&'static str>) {
        use super::resource::{BindingProof, Coverage, Store, WriteClaims, WriteDeclaration};
        self.begin_call();
        let placed = match self.begin() {
            Some(cb) => self.cp_operation(at).map(|op| (cb, op)),
            None => Err(self.failed.get().unwrap_or("write_operation_not_open")),
        };
        let (cb, op) = match placed {
            Ok(placed) => placed,
            Err(why) => return (record(self), Some(why)),
        };
        let declaration = WriteDeclaration { op, output: 0, usage: Use::TransferDst, reach: region, load: Coverage::None, overwrite: Coverage::Whole };
        let claim = match WriteClaims::declare(self, declaration, &BindingProof::Prepared(op)) {
            Ok(claim) => match WriteClaims::reserve(self, claim, cb, runs) {
                Ok(()) => Ok(claim),
                Err(why) => {
                    let _ = WriteClaims::cancel(self, claim);
                    Err(why)
                }
            },
            Err(why) => Err(why),
        };
        let claim = match claim {
            Ok(claim) => claim,
            Err(why) => {
                let done = record(self);
                if done.is_ok() {
                    self.cp_block(op, region, runs, why);
                }
                return (done, Some(why));
            }
        };
        let content = content(op);
        let done = record(self);
        if done.is_err() {
            let _ = WriteClaims::cancel(self, claim);
            return (done, None);
        }
        let mut writes = Vec::new();
        let store = Store { region, overwrite: Coverage::Whole, content, origin: None };
        if let Err(why) = WriteClaims::recorded(self, claim, cb, &[store], &mut writes) {
            return (done, Some(why));
        }
        let shared = match self.arena.resource_providers().and_then(|providers| providers.store()) {
            Ok(shared) => shared,
            Err(why) => return (done, Some(why)),
        };
        let mut ids = Vec::new();
        (done, self.publish_writes(&shared, &mut writes, None, &mut ids).err())
    }

    /// A CP write was recorded and its version could not be published: its bytes get a blocker (a refusal by `why`) so that no later read
    /// takes what the history held of them before. Only a bytes range with a backing can hold one.
    fn cp_block(&self, op: super::resource::Operation, region: super::resource::Region, runs: &[super::resource::Backing], why: &'static str) {
        use super::resource::{Blocker, Resource, checked_end};
        let Ok(shared) = self.arena.resource_providers().and_then(|providers| providers.store()) else { return };
        let reach = region.bytes;
        let Ok(end) = checked_end(reach) else { return };
        let result = shared.live_history(&mut |history| {
            for &run in runs {
                let held = write_claims::backing_bytes(run);
                let base = reach.base.max(held.base);
                let len = end.min(checked_end(held)?).saturating_sub(base);
                if len == 0 {
                    continue;
                }
                let bytes = GuestRange { base, len };
                let mut part = super::resource::Region { bytes, ..region };
                if let Resource::Buffer(buffer) | Resource::Metadata(buffer) = &mut part.resource {
                    buffer.offset = buffer.offset.checked_add(base - reach.base).ok_or("resource_physical_overflow")?;
                    buffer.len = len;
                }
                history.block(Blocker::Skipped { at: op.at, region: part, backing: Some(run.clip(bytes)?), why })?;
            }
            Ok(())
        });
        if let Err(protection) = result {
            self.spine.stop_session(protection);
        }
    }
}

impl Recorder for SpineRecorder {
    fn write_claims(&mut self) -> Result<&mut dyn super::resource::WriteClaims, &'static str> {
        Ok(self)
    }

    fn publish_resource_writes(
        &mut self,
        writes: &mut Vec<super::resource::RecordedWrite>,
        validation: Option<&dyn super::resource::LookupValidation>,
        ids: &mut Vec<super::resource::VersionId>,
    ) -> Result<(), &'static str> {
        let store = self.arena.resource_providers()?.store()?;
        self.publish_writes(&store, writes, validation, ids)
    }

    fn write_image_stamps(&mut self, claim: super::resource::Claim, home: u64, layer: u64) -> Result<(), &'static str> {
        self.claims.image_stamps(claim, home, layer)
    }

    fn begin_resource_operation(&mut self, at: At, ordinal: u32) -> Result<super::resource::Operation, &'static str> {
        use super::resource::WriteClaims;
        self.begin().ok_or_else(|| self.failed.get().unwrap_or("write_operation_not_open"))?;
        self.operation(at, ordinal)
    }

    fn defer_lookup(&mut self, lookup: super::resolve::validation::DeferredLookup) -> Result<(), &'static str> {
        let shared = self.arena.resource_providers()?.store()?;
        let mut pending = shared.deferred_lookups.lock();
        if let Some(existing) = pending.iter_mut().find(|entry| Arc::ptr_eq(&entry.storage, &lookup.storage) && entry.ticket == lookup.ticket) {
            if existing.writes.is_empty() {
                existing.writes = lookup.writes;
            } else {
                return Err("lookup_publication_already_queued");
            }
        } else {
            pending.push(lookup);
        }
        Ok(())
    }

    fn begin_texture_lifetime(&mut self, at: At) -> Result<u32, &'static str> {
        self.begin_lifetime_recording(at)
    }

    fn finish_texture_lifetime(&mut self, bound: bool) -> Result<(), &'static str> {
        self.finish_lifetime_recording(bound)
    }

    fn cmd(&mut self) -> vk::CommandBuffer {
        self.command_outputs.clear();
        std::mem::swap(&mut self.command_outputs, &mut self.pending_outputs);
        self.declared_cells.clear();
        // The command has declared its uses; what it declares from here is the next command's.
        self.pending_images.clear();
        self.pending_bufs.clear();
        self.begin().unwrap_or_else(vk::CommandBuffer::null)
    }

    fn submit_pair_source(&mut self, r: GuestRange) -> Result<Option<u64>, &'static str> {
        let Some(end) = r.base.checked_add(r.len) else { return Ok(None) };
        if !matches!(r.len, 8 | 32) || r.base & 3 != 0 || self.failed.get().is_some()
            || self.side.is_some() || self.side_scope != 0 || self.fill_scope.get().is_some()
            || !self.declared_cells.is_empty() || self.declared_fill.get().is_some()
            || !self.pending_images.is_empty() || !self.pending_bufs.is_empty()
        { return Ok(None); }
        let target = {
            let mem = self.arena.pruned();
            if mem.cp.range(r.base..end).next().is_some() { return Ok(None); }
            let mut target = 0;
            for w in mem.writes().filter(|w| w.start < end && r.base < w.end) {
                if w.slot != self.slot { return Ok(None); }
                target = target.max(w.value);
            }
            target
        };
        if target == 0 || !self.spine.clip_cp_current(r.base, end, self.spine.clip_cp_stamp()) {
            return Ok(None);
        }
        // Never close a later recording to accelerate an already submitted
        // batch. A new cmd() resets the hazard and binding state as usual.
        let cmd = (self.batch == target && self.cb != vk::CommandBuffer::null()).then_some(self.cb.as_raw());
        self.spine.submit_pair_source(self.slot, target, cmd).map_err(|Stop(n)| n)
    }

    fn poll_pair_source(&mut self, value: u64) -> Result<bool, &'static str> {
        self.spine.poll_pair_source(self.slot, value).map_err(|Stop(n)| n)
    }

    fn finish_pair_observed(&mut self, value: u64) -> Result<(bool, &'static str), &'static str> {
        self.spine.finish_pair_source(self.slot, value).map_err(|Stop(n)| n)
    }

    fn color_claim(&self) -> Option<vk::Image> {
        self.command_outputs.iter().find_map(|&(image, usage, _)| (usage == Use::Color).then_some(image))
    }

    fn has_color_claim(&self, image: vk::Image) -> bool {
        self.command_outputs.iter().any(|&(held, usage, _)| held == image && usage == Use::Color)
    }

    fn reserve_color(&mut self, cb: vk::CommandBuffer, surface: Surface, r: GuestRange) {
        if surface.view == vk::ImageView::null() || r.base != surface.base || r.len == 0 { return; }
        self.reserve_image_cell(cb, surface, 0, r, 1, Use::Color);
    }

    fn reserved_color(&self, surface: Surface) -> bool {
        self.cell_reservation(surface, (0, 1), Some(Use::Color)).is_some()
    }

    fn reserve_cell(&mut self, cb: vk::CommandBuffer, surface: Surface, index: u32, r: GuestRange, count: u32) {
        self.reserve_image_cell(cb, surface, index, r, count, Use::Write);
    }

    fn reserved_view(&self, surface: Surface, range: (u32, u32)) -> bool {
        self.cell_reservation(surface, range, None).is_some()
    }

    fn recorded_cell(&mut self, cb: vk::CommandBuffer, surface: Surface, index: u32, r: GuestRange, layer: u64, home: u64) {
        let source = ClipSource::Cell { image: surface.image, writer: surface.base, index, view: surface.view };
        let booked = self.declared_cells.iter().find(|(ticket, count, _)| {
            matches!(ticket.binding.source, ClipSource::Cell { image, writer, index: first, view }
                if image == surface.image && writer == surface.base && view == surface.view
                    && index >= first && index - first < *count)
        }).copied();
        let ticket = booked.and_then(|(view, count, _)| {
            self.arena.mem.lock().clips.reserved_member(view, index, count)
        }).filter(|ticket| ticket.binding.source == source && ticket.binding.range == r
            && self.current_ticket(*ticket, cb));
        match self.claims.recorded_cell(cb, self.recording, surface, index, r, home, layer, ticket) {
            Ok(true) => {}
            Ok(false) => {
                if let Some(ticket) = ticket {
                    self.arena.mem.lock().clips.publish(ticket, r, home, ClipProof::Cell { layer });
                }
            }
            Err(why) => self.failed.set(Some(why)),
        }
        if let Some((view_ticket, 1, _)) = booked {
            self.declared_cells.remove_where(|(t, _, _)| *t == view_ticket);
        }
    }


    fn publish_arena_word(&mut self, fill: RecordedFill, home: u64) {
        let Some(handle) = self.declared_fill.get() else { return };
        let Some(ticket) = handle.ticket else { return };
        let p = fill.point;
        if p.slot == self.slot && p.batch == handle.batch && p.version == handle.version && p.buffer == handle.b
            && p.start.before == handle.scope && ticket.binding.source == ClipSource::Buffer(p.buffer)
            && self.current_ticket(ticket, handle.cb)
        {
            self.arena.mem.lock().clips.publish(ticket, fill.range, home, ClipProof::Word(fill.word));
        }
    }

    fn fill_start(&self) -> Option<FillStart> {
        let start = FillStart {
            before: super::issue::arena::write_stamp(),
            map: crate::mem::MAP_GEN.load(Ordering::Acquire),
            events: super::copyfresh::global().latest(),
            memory: self.arena.mem.lock().seq,
        };
        self.fill_scope.set(Some(start));
        self.declared_fill.set(None);
        Some(start)
    }

    fn recorded_fill(&self, start: FillStart, cb: vk::CommandBuffer, buffer: BufRef, range: GuestRange) -> Option<FillPoint> {
        let end = range.base.checked_add(range.len)?;
        if cb == vk::CommandBuffer::null() || self.side.is_some() || self.cb != cb || self.failed.get().is_some()
            || self.batch == 0 || self.spine.open_value(self.slot) != self.batch
            || buffer.buffer == vk::Buffer::null() || range.len == 0 || range.len > buffer.len
            || (range.base | end) & 3 != 0 || self.arena.guest_range(&buffer)?.base != range.base
        {
            return None;
        }
        let m = self.arena.pruned();
        // A disjoint reservation on another queue is harmless. Even a retired
        // overlapping one cuts the watch and can never restore its version.
        let handle = self.declared_fill.get()?;
        if handle.scope != start.before || handle.b != buffer || handle.cb != cb || handle.batch != self.batch {
            return None;
        }
        let &(to, version, _) = m.filled.get(&range.base)?;
        if version != handle.version || to < end || version <= start.memory || !m.wide.is_empty() || m.cp.range(range.base..end).next().is_some()
            || !m.gpu.iter().any(|w| w.seq == version && w.start == range.base && w.end >= end
                && w.slot == self.slot && w.value == self.batch)
            || m.gpu.iter().any(|w| w.start < end && range.base < w.end && !self.spine.covered(self.slot, w.slot, w.value))
        {
            return None;
        }
        Some(FillPoint { start, slot: self.slot, batch: self.batch, version, buffer })
    }

    fn recording(&self) -> u64 {
        self.recording
    }

    fn graphics_utility_cmd(&mut self) -> vk::CommandBuffer {
        let cmd = self.cmd();
        if cmd != vk::CommandBuffer::null() {
            self.leaf.close_if(cmd);
            self.recording = self.recording.wrapping_add(1);
        }
        cmd
    }

    fn write_epoch(&self) -> u64 {
        self.unb.epoch()
    }

    fn buffer_use(&mut self, b: BufRef, u: Use) {
        let kind = if u == Use::Write { crate::heapprobe::KIND_SHADER } else { crate::heapprobe::KIND_TRANSFER };
        if self.use_buffer(b, u, true, kind).is_some() {
            self.pending_bufs.push((b, u, true, kind));
        }
    }

    fn would_barrier(&self, b: BufRef, u: Use) -> bool {
        // (As the replay recorder answers: a debt for an address no range names ends the instance whatever the range.)
        if self.unb.would(u) {
            return true;
        }
        let (k, s, e) = self.key(&b);
        self.hazards.would(k, s, e, u)
    }

    fn image_use(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, u: Use) {
        // Another queue's newest use of the image that this queue does not yet wait for: this queue's work from here on waits for its
        // batch (a timeline wait in the submit), so the image is in its home layout and its writes are visible when this use runs
        // (`imagelife`). The use is then claimed under the same lock that checked it.
        if !self.declare_image(image, aspect, u, ImageIntent::Preserve, None) {
            return;
        }
        self.pending_images.push(ImageUse::new(image, aspect, u));
    }

    fn image_uses(&mut self, uses: &[ImageUse]) {
        let mut steps = Vec::new();
        for &usage in uses {
            let ImageUse { image, aspect, usage: u, intent } = usage;
            if !self.declare_image(image, aspect, u, intent, Some(&mut steps)) {
                break;
            }
            self.pending_images.push(usage);
        }
        self.flush_image_steps(&mut steps);
    }

    fn graphics_queue(&self) -> bool {
        self.graphics_queue
    }

    /// Whether a copy of `aspect` into an image can be recorded now: on a graphics family's queue always; on any other family's, only when the
    /// aspect is not DEPTH or STENCIL (VUID-vkCmdCopyBufferToImage-commandBuffer-07739) or a graphics side batch is open (`open_side`). Inside a map-work
    /// scope (`side_scope_begin`) a depth or stencil aspect on such a queue opens one, when the device offers them (`Spine::side_offered`).
    fn graphics_for(&mut self, aspect: vk::ImageAspectFlags) -> bool {
        if self.graphics_queue || self.side.is_some() {
            return true;
        }
        if !aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
            return false;
        }
        self.graphics_work()
    }

    /// Graphics-only work (a depth or stencil clear, a multisample depth or stencil copy, a render pass) is offered on a graphics queue, while a
    /// side batch is open, and on a queue whose device offers graphics side batches (`side_ok`). Opens nothing.
    fn graphics_work_offered(&self) -> bool {
        self.graphics_queue || self.side.is_some() || self.side_ok
    }

    /// Graphics-only work can be recorded now: a graphics queue or an open side batch, or (inside a scope, on a device that offers them) a side
    /// batch opened by this call. The scope is the caller's: outside one the answer stays the queue's own.
    fn graphics_work(&mut self) -> bool {
        if self.graphics_queue || self.side.is_some() {
            return true;
        }
        if self.side_scope == 0 || !self.side_ok {
            return false;
        }
        self.open_side()
    }

    fn side_scope_begin(&mut self) {
        self.side_scope += 1;
    }

    fn side_scope_end(&mut self) -> Result<(), &'static str> {
        self.side_scope = self.side_scope.saturating_sub(1);
        if self.side_scope == 0 { self.close_side() } else { Ok(()) }
    }

    fn image_initialize(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, init: Initialize) {
        if self.declare_image(image, aspect, Use::TransferDst, ImageIntent::Initialize(init), None) {
            self.pending_images.push(ImageUse::new(image, aspect, Use::TransferDst));
        }
    }

    fn depth_attachment_clear(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, u: Use) {
        if self.declare_image(image, aspect, u, ImageIntent::AttachmentClear, None) {
            self.pending_images.push(ImageUse::new(image, aspect, u));
        }
    }

    fn depth_image_created(&mut self, image: vk::Image, range: Subresources, compatible: bool, initial: Option<DepthPattern>) {
        self.arena.life().depth_image_created(image, range, compatible, initial);
    }

    fn depth_image_initial(&self, image: vk::Image) -> Option<DepthPattern> {
        self.arena.life().depth_image_initial(image)
    }

    fn depth_copy_locations_offered(&self, image: vk::Image, caps: crate::gpu::native_pass::direct::device::Capabilities) -> bool {
        self.arena.life().depth_copy_locations_offered(image, caps)
    }

    fn depth_pattern_check(&self, image: vk::Image, range: Subresources, pattern: DepthPattern, evidence: ClearEvidence) -> Result<Option<f32>, &'static str> {
        self.arena.life().depth_pattern_check(image, range, pattern, evidence)
    }

    fn depth_image_cleared(&mut self, image: vk::Image, init: Initialize, depth: Option<f32>) {
        self.arena.life().depth_image_cleared(image, init, depth);
    }

    fn depth_image_rendered(&mut self, image: vk::Image, range: Subresources, pattern: DepthPattern, written: vk::ImageAspectFlags) {
        self.arena.life().depth_image_rendered(image, range, pattern, written);
    }

    fn depth_image_copied(&mut self, src: vk::Image, dst: vk::Image, range: Subresources) {
        self.arena.life().depth_image_copied(src, dst, range);
    }

    /// A command through a descriptor a shader wrote may read or write any image: it waits for every other queue's newest batch that
    /// wrote an image, one global barrier makes this queue's earlier image writes visible, and the images this queue holds in a
    /// layout such a descriptor does not name move to the one it names, in one call (`ImageLife::take_moves`). Vulkan: a write is
    /// visible to a later access only through a memory dependency (the timeline wait across queues, the barrier within one), and an
    /// image must be in the layout its descriptor names at the access.
    fn sync_unbounded_images(&mut self, storage: bool) {
        self.arena.life().stats().unbounded_syncs.fetch_add(1, Ordering::Relaxed);
        let need = self.unbounded_needs();
        if !need.is_empty() {
            match self.wait_for(&need, None) {
                Ok(true) => {
                    if !self.carry() {
                        return;
                    }
                }
                Ok(false) => {}
                Err(()) => return,
            }
        }
        let Some(cb) = self.begin() else { return };
        let moves = self.arena.life().take_moves(self.slot, storage, &BindlessReach);
        let owed = self.unb.take_write();
        if self.hazards.image_sync_owed() || owed || !moves.is_empty() {
            // (L4: a barrier is recorded outside a rendering instance.)
            self.leaf.close_if(cb);
            self.ops.barrier_all(cb);
            self.hazards.reset();
        }
        if !moves.is_empty() {
            self.leaf.close_if(cb);
            self.ops.images_move(cb, &moves);
            note_steps(&moves);
            self.arena.life().stats().unbounded_moves.fetch_add(moves.len() as u64, Ordering::Relaxed);
        }
    }

    fn would_sync_unbounded_images(&self, storage: bool) -> bool {
        self.hazards.image_sync_owed() || self.unb.write_owed() || !self.unbounded_needs().is_empty() || self.arena.life().would_move(self.slot, storage, &BindlessReach)
    }

    /// A write through a descriptor a shader wrote: the command may have written any image, so a later command of another queue
    /// through such a descriptor waits for this batch; and any buffer, so the epoch moves (resolves batched across commands stop at
    /// it) and this queue's next use of anything (a buffer's or an image's, or a command through such a descriptor) starts with a
    /// global barrier (`Unbounded::write_unbounded`: the replay recorder's rule). `follow` (the replay recorder's `all_written`): the CPU
    /// view of every arena word is stale until this batch completes, so the arena's write table gets one arena-wide entry
    /// (`LiveArena::note_gpu_arena`): a CPU read of any word is refused and a hook waits for the batch. Without `follow` (an unknown
    /// writer on the unrun book taints the later reads instead) nothing is booked: the replay's other set, the bytes the device holds that
    /// differ from the save's (`dirty`), has no live counterpart, the windows are the game's own memory in place.
    /// Cost: with `follow` one write-table lock and a scan of the arena-wide entries; without it nothing more than before.
    fn write_unbounded(&mut self, follow: bool) {
        if self.begin().is_none() {
            return;
        }
        let value = self.spine.open_value(self.slot);
        self.arena.life().note_unbounded_write(self.slot, value);
        self.hazards.note_image(Use::Write);
        self.unb.write_unbounded();
        // (A write through a descriptor a shader wrote may reach any image's memory: the game side names every page it could hold.)
        if self.arena.host.device_writes_wanted() {
            super::lr::carry::source(3, || format!("arena slot={} follow={follow}", self.slot));
        }
        if !follow { self.arena.mem.lock().clips.lose_all(); }
        self.arena.device_wrote_unknown();
        if follow {
            self.arena.note_gpu_arena(self.slot, value);
        }
    }

    /// A command just recorded read memory by an address a resolver kernel found, and no range names it: the next writing use of a
    /// buffer or an image starts with one global barrier, so the write cannot overtake the read (`Unbounded::read_unbounded`).
    fn read_unbounded(&mut self) {
        self.unb.read_unbounded();
    }

    fn cp_write(&mut self, dst: BufRef, words: &[u32]) -> Result<(), &'static str> {
        if words.is_empty() {
            return Ok(());
        }
        if dst.offset % 4 != 0 || dst.len != 4 * words.len() as u64 {
            return Err(CP_UNALIGNED);
        }
        let cb = self.order_cp()?;
        // (Not noted as a pending GPU write: the unpublished words are the arena's overlay, which a read answers.)
        let (k, s, e) = self.key(&dst);
        self.hazards.note(k, s, e, Use::TransferDst);
        // A CP write is a write to a buffer: a descriptor resolve batched across it is stale (the replay recorder counts it as a
        // `TransferDst` use does).
        self.unb.count_use(Use::TransferDst);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.ops.update_buffer(cb, dst.buffer, dst.offset, &bytes);
        Ok(())
    }

    fn cp_copy(&mut self, src: BufRef, dst: BufRef) -> Result<(), &'static str> {
        if src.len != dst.len || src.len == 0 {
            return Err("cp_copy_length");
        }
        if src.offset % 4 != 0 || dst.offset % 4 != 0 || src.len % 4 != 0 {
            return Err(CP_UNALIGNED);
        }
        // Two windows over the same memory are two buffers: the guest ranges decide overlap.
        let (a, b) = (self.arena.guest_range(&src), self.arena.guest_range(&dst));
        if let (Some(a), Some(b)) = (a, b) {
            if a.base < b.base + b.len && b.base < a.base + a.len {
                return Err("cp_copy_overlap");
            }
        } else if src.buffer == dst.buffer && src.offset < dst.offset + dst.len && dst.offset < src.offset + src.len {
            return Err("cp_copy_overlap");
        }
        let cb = self.order_cp()?;
        let (k, s, e) = self.key(&src);
        self.hazards.note(k, s, e, Use::TransferSrc);
        if self.use_buffer(dst, Use::TransferDst, true, crate::heapprobe::KIND_COPY) != Some(cb) {
            return Err("cp_recording_changed");
        }
        self.ops.copy_buffer(cb, src.buffer, dst.buffer, src.offset, dst.offset, src.len);
        Ok(())
    }

    fn cp_fill(&mut self, dst: BufRef, value: u32) -> Result<(), &'static str> {
        if dst.len == 0 {
            return Ok(());
        }
        if dst.offset % 4 != 0 || dst.len % 4 != 0 {
            return Err(CP_UNALIGNED);
        }
        let map = crate::mem::MAP_GEN.load(Ordering::Acquire);
        let cb = self.order_cp()?;
        if self.use_buffer(dst, Use::TransferDst, true, crate::heapprobe::KIND_FILL) != Some(cb) {
            return Err("cp_recording_changed");
        }
        self.ops.fill_buffer(cb, dst.buffer, dst.offset, dst.len, value);
        if let Some(range) = self.arena.guest_range(&dst) {
            self.arena.note_replacement(&self.spine, self.slot, range, map);
        }
        Ok(())
    }

    /// A live engine never submits and waits for a read: what the game's CPU needs of GPU memory is waited for by the hooks
    /// that read it (`wait_for_writers`), and what the consumers need they are refused by name.
    fn read_back(&mut self, _src: BufRef, _out: &mut [u8]) -> Result<(), &'static str> {
        Err(name::LIVE_NO_READ_BACK)
    }

    fn failed(&self) -> Option<&'static str> {
        self.failed.take()
    }
}

// ---------------------------------------------------------------------------------------------
// The SGPR ring
// ---------------------------------------------------------------------------------------------

/// A [`CsGpu`] whose ring can say whether a block fits.
pub trait RingGpu: CsGpu {
    fn fits(&self, bytes: u64) -> bool;
}

impl RingGpu for super::compute::VkGpu {
    fn fits(&self, bytes: u64) -> bool {
        super::compute::VkGpu::fits(self, bytes)
    }
}

/// The dispatch lane's device side in a live engine: the same ring of SGPR blocks, but reused only after the batches that
/// read it are done (the replay starts it over at each frame, which a live engine has none of).
pub struct LiveGpu {
    inner: Box<dyn RingGpu>,
    spine: Arc<Spine>,
    slot: usize,
    wait: Duration,
    /// Whether a CP effect of any queue is still to be written over a range this slot reads (`Spine::gpu_read_hits_cp_effect`): the gate of
    /// an upload of the CPU's bytes into an engine-owned copy (`CsGpu::upload_gate`).
    cp_pending: Arc<dyn Fn(u64, u64) -> bool + Send + Sync>,
}

impl LiveGpu {
    pub fn new(inner: Box<dyn RingGpu>, spine: Arc<Spine>, slot: usize) -> LiveGpu {
        let wait = spine.cfg().gpu_stall;
        let cp_pending = {
            let spine = spine.clone();
            Arc::new(move |start, end| spine.gpu_read_hits_cp_effect(slot, start, end)) as Arc<dyn Fn(u64, u64) -> bool + Send + Sync>
        };
        LiveGpu { inner, spine, slot, wait, cp_pending }
    }
}

impl CsGpu for LiveGpu {
    fn guard_dispatch_bindings(
        &mut self, io: &mut Io<'_>, cb: vk::CommandBuffer, resolver: super::resource::Operation,
        consumer: super::resource::Operation, groups: [u32; 3], inputs: &[super::resource::Input],
        jobs: &[super::resolve::Job], runs: &super::issue::arena::DeviceRuns, ring: u64,
    ) -> Result<super::resolve::validation::GuardedWork, &'static str> {
        self.inner.guard_dispatch_bindings(io, cb, resolver, consumer, groups, inputs, jobs, runs, ring)
    }

    fn dispatch_guarded(
        &mut self, cb: vk::CommandBuffer, object: &super::compute::ComputeObject, guard: super::resolve::validation::GuardedWork,
    ) -> Result<(), &'static str> {
        self.inner.dispatch_guarded(cb, object, guard)
    }

    fn storage_align(&self) -> u64 {
        self.inner.storage_align()
    }

    /// The queue and the batch this dispatch completes at: a LOD_STATS packet of that queue takes what the dispatch notes in its own stream
    /// order; a packet of another queue takes it only once the batch is done (`lodfeed::Interval::take_for`). Two loads.
    fn lod_point(&self) -> Option<(usize, u64)> {
        Some((self.slot, self.spine.open_value(self.slot)))
    }

    fn max_range(&self) -> u64 {
        self.inner.max_range()
    }

    /// The ring wraps only once every batch that may read it is done (Vulkan's own rule for reusing memory a pending
    /// command reads): what the queue holds is submitted and waited for, here, before the dispatch opens its command buffer.
    fn reserve(&mut self, bytes: u64) -> Result<(), &'static str> {
        if self.inner.fits(bytes) {
            return Ok(());
        }
        let last = self.spine.flush(self.slot).map_err(|s| s.0)?;
        if !self.spine.wait_done(self.slot, last, self.wait) {
            return Err(refusal::SGPR_RING_FULL);
        }
        self.inner.reset();
        Ok(())
    }

    fn staging_ring(&mut self) -> Option<&mut super::resolve::StagingRing> {
        self.inner.staging_ring()
    }

    fn upload_gate(&self) -> Option<super::compute::UploadGate> {
        Some(super::compute::UploadGate {
            cp_pending: self.cp_pending.clone(),
            // The device wrote the game's own window in place (as `live/visibility.rs` `in_place`).
            in_place: |write| write.host_destination().is_some(),
        })
    }

    fn upload(&mut self, cb: vk::CommandBuffer, words: &[u32]) -> Result<(vk::Buffer, u64), &'static str> {
        self.inner.upload(cb, words)
    }

    fn dispatch(&mut self, cb: vk::CommandBuffer, object: &super::compute::ComputeObject, descs: &[super::compute::Desc], launch: super::compute::Launch) -> Result<(), &'static str> {
        self.inner.dispatch(cb, object, descs, launch)
    }

    // What the device side does besides the ring, the lane's own (the resolver, the bindless table, device addresses): the
    // live engine forwards it unchanged, so a live dispatch is recorded exactly as the replay's is.
    fn max_group_count(&self) -> [u32; 3] {
        self.inner.max_group_count()
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve(&mut self, cb: vk::CommandBuffer, jobs: &[super::resolve::Job], stamp: super::resolve::Stamp, seq: u32, queue: u32, ring: u64, runs: &super::issue::arena::DeviceRuns, uses: bool) -> Result<bool, &'static str> {
        self.inner.resolve(cb, jobs, stamp, seq, queue, ring, runs, uses)
    }

    fn upload_resolved(&mut self, cb: vk::CommandBuffer, words: &[u32]) -> Result<(vk::Buffer, u64), &'static str> {
        self.inner.upload_resolved(cb, words)
    }

    fn address_of(&mut self, buffer: vk::Buffer) -> Result<u64, &'static str> {
        self.inner.address_of(buffer)
    }

    fn zero_page(&mut self, cb: vk::CommandBuffer) -> Result<u64, &'static str> {
        self.inner.zero_page(cb)
    }

    fn bind_table(&mut self, cb: vk::CommandBuffer, object: &super::compute::ComputeObject, recording: u64) {
        self.inner.bind_table(cb, object, recording)
    }

    fn push_fixed(&mut self, cb: vk::CommandBuffer, object: &super::compute::ComputeObject, seq: u32, queue: u32, ring: u64, gate: u64, sgpr: u64) {
        self.inner.push_fixed(cb, object, seq, queue, ring, gate, sgpr)
    }

    fn slot_sampled(&mut self, view: vk::ImageView, layout: vk::ImageLayout, binding: u32, key: super::bindless::Key) -> Result<super::bindless::Slot, &'static str> {
        self.inner.slot_sampled(view, layout, binding, key)
    }

    fn slot_snapshot(&mut self, view: vk::ImageView, layout: vk::ImageLayout, binding: u32) -> Result<super::bindless::Slot, &'static str> {
        self.inner.slot_snapshot(view, layout, binding)
    }

    fn slot_storage(&mut self, view: vk::ImageView, binding: u32, key: super::bindless::Key) -> Result<super::bindless::Slot, &'static str> {
        self.inner.slot_storage(view, binding, key)
    }

    fn slot_sampler(&mut self, sampler: vk::Sampler, key: super::bindless::Key) -> Result<super::bindless::Slot, &'static str> {
        self.inner.slot_sampler(sampler, key)
    }

    fn slot_texel(&mut self, buffer: vk::Buffer, offset: u64, range: u64, format: vk::Format, binding: u32) -> Result<super::bindless::Slot, &'static str> {
        self.inner.slot_texel(buffer, offset, range, format, binding)
    }

    fn fmt_limits(&self) -> super::fmtbuf::Limits {
        self.inner.fmt_limits()
    }

    fn buffer_format_supports(&self, format: vk::Format, features: vk::FormatFeatureFlags) -> bool {
        self.inner.buffer_format_supports(format, features)
    }

    fn args_alloc(&mut self, bytes: u64) -> Result<(vk::Buffer, u64, u64), &'static str> {
        self.inner.args_alloc(bytes)
    }

    #[cfg(feature = "loop-watchdog")]
    fn watchdog(&mut self) -> Result<vk::Buffer, &'static str> {
        self.inner.watchdog()
    }

    fn reset(&mut self) {
        // (A frame boundary is no point of the ring in a live engine: it wraps in `reserve`.)
    }
}

// ---------------------------------------------------------------------------------------------
// Holes, by name
// ---------------------------------------------------------------------------------------------

fn intern(n: &str) -> &'static str {
    static NAMES: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());
    let mut g = NAMES.lock();
    if let Some(&s) = g.get(n) {
        return s;
    }
    let leaked: &'static str = Box::leak(n.to_owned().into_boxed_str());
    g.insert(leaked);
    leaked
}

/// The holes of a queue's consumers since the last submission end, by name, and how many lines were logged.
#[derive(Default)]
pub struct HoleLog {
    counts: BTreeMap<&'static str, u64>,
}

static HOLE_LINES: AtomicU64 = AtomicU64::new(0);
/// The most hole lines written to the log in a process (the counts by name are kept without a limit).
const HOLE_LINES_MAX: u64 = 80;

/// The holes raised past the line cap, by name, since the last gfx flip (a leaf lock, touched only past the cap): each flip prints one
/// totals line for them (`HoleTotals::take_line`), so a boot's holes are not lost behind the first lines.
struct HoleTotals(Mutex<BTreeMap<&'static str, u64>>);

static TOTALS: HoleTotals = HoleTotals(Mutex::new(BTreeMap::new()));

impl HoleTotals {
    fn note(&self, name: &'static str) {
        self.note_by(name, 1);
    }

    /// `n` of a hole at once (nothing for 0).
    fn note_by(&self, name: &'static str, n: u64) {
        if n != 0 {
            super::rejection_keys::observe("postcap", name, super::NO_DETAIL);
            *self.0.lock().entry(name).or_insert(0) += n;
        }
    }

    /// The totals line of the holes noted since the last call (None: none were), and forgets them.
    fn take_line(&self, flip: u64) -> Option<String> {
        let m = std::mem::take(&mut *self.0.lock());
        if m.is_empty() {
            return None;
        }
        Some(format!("NFRAME LIVE holes flip {flip} {}", m.iter().map(|(n, c)| format!("{n}={c}")).collect::<Vec<_>>().join(" ")))
    }
}

/// The most distinct (name, address) keys of reader holes whose root was looked at; past it a new key is counted, not printed (`hole_root_key_capped`).
const ROOT_KEYS_MAX: usize = 4096;
/// The most root lines written to the log in a process (apart from `HOLE_LINES_MAX`); past it a new key is counted (`hole_root_line_capped`).
const ROOT_LINES_MAX: u64 = 160;

/// What `RootLines::want` says of a reader hole's key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RootWant {
    /// A new key: its root line is written.
    Print,
    /// The key's root line was written before: nothing.
    Seen,
    /// A new key past a cap: counted by name in the flip's totals line.
    Capped(&'static str),
}

/// The keys (hole name, address) whose root line was written (FL6-13): one line a key, so the next live boot names the cause of every reader hole
/// without a line per frame. Bounded by `ROOT_KEYS_MAX` keys and `ROOT_LINES_MAX` lines; what the caps leave out is counted.
#[derive(Default)]
struct RootLines {
    seen: BTreeSet<(&'static str, u64)>,
    lines: u64,
}

impl RootLines {
    fn want(&mut self, name: &'static str, addr: u64) -> RootWant {
        if self.seen.contains(&(name, addr)) {
            return RootWant::Seen;
        }
        if self.seen.len() >= ROOT_KEYS_MAX {
            return RootWant::Capped("hole_root_key_capped");
        }
        self.seen.insert((name, addr));
        if self.lines >= ROOT_LINES_MAX {
            return RootWant::Capped("hole_root_line_capped");
        }
        self.lines += 1;
        RootWant::Print
    }
}

static ROOT_LINES: Mutex<RootLines> = Mutex::new(RootLines { seen: BTreeSet::new(), lines: 0 });

/// Keep the existing root line intact. The walk starts at the reader and appends each followed writer.
/// A record sequence links a refused booking. A detail fallback or an unknown write proves no overlap.
fn trace_home_via(walk: &Walk) {
    static LINES: AtomicU64 = AtomicU64::new(0);
    let [read, via, root] = walk.steps.as_slice() else { return };
    if walk.end != End::Root || root.name != super::images::name::IMAGE_TWO_HOMES
        || read.name != refusal::INDIRECT_ARGS_UNRUN_WRITER || LINES.load(Ordering::Relaxed) >= 64
        || LINES.fetch_add(1, Ordering::Relaxed) >= 64 { return; }
    let linked = |r: &Refused| match r.writer {
        Some(Link::Read { seen, .. }) => seen.known && seen.detail_stamp.or(seen.first).is_some(),
        Some(Link::Rseq(_)) => true,
        _ => false,
    };
    if linked(read) && linked(via) {
        crate::info!("NFRAME LIVE home_via q{} #{} args={:#x} link={:x?} via=q{} #{} {} input={:#x} would={:x?} ranges={} link={:x?} root=q{} #{} addr={:#x} program={:#x}",
            read.queue, read.seq, read.addr, read.writer, via.queue, via.seq, via.name, via.addr, via.would, via.ranges,
            via.writer, root.queue, root.seq, root.addr, root.program);
    } else {
        crate::info!("NFRAME LIVE home_via_unproven q{} #{} args={:#x} first={:x?} second={:x?}",
            read.queue, read.seq, read.addr, read.writer, via.writer);
    }
}

/// The line that names the root of a refused reader (FL6-13), from the chain the refused-command ring walks (`RefusedRing::walk`): the command
/// that is refused for a reason of its own (its queue and command number, the refusal's rule name, the cause that made it a writer of unknown
/// extent), or the named end of a chain the ring could not establish. Pure.
fn root_line(r: &Refused, w: &Walk) -> String {
    let who = |c: &Refused| {
        let q = if c.queue == CP_QUEUE { format!("slot{}", c.slot) } else { format!("q{} #{}", c.queue, c.seq) };
        let d = c.detail.value().map_or(String::new(), |d| format!(" detail {d}"));
        let cause = c.cause.map_or(String::new(), |c| format!(" cause {c}"));
        format!("{q} {}{d}{cause}", c.name)
    };
    let root = match w.end {
        End::Root => w.steps.last().map_or("unknown".to_string(), who),
        End::Unbooked(a) => format!("unknown (no refused or skipped command is booked as the writer of {a:#x})"),
        other => format!("unknown ({})", other.text()),
    };
    let at = if r.queue == CP_QUEUE { format!("slot{}", r.slot) } else { format!("q{} #{}", r.queue, r.seq) };
    format!("hole_root {} {:#x} {at} root {root} steps {}", r.name, r.addr, w.steps.len().saturating_sub(1))
}

/// Whether a hole gets its own log line (one of the first `max`); a later one is counted in `totals` by name instead.
fn hole_line_wanted(lines: &AtomicU64, max: u64, totals: &HoleTotals, name: &'static str) -> bool {
    if lines.fetch_add(1, Ordering::Relaxed) < max {
        return true;
    }
    totals.note(name);
    false
}

impl HoleLog {
    pub fn note(&mut self, name: &'static str, n: u64) {
        *self.counts.entry(name).or_insert(0) += n;
        // The census count (`lr::count`): every hole a queue's consumers or its CP operations name passes here once, whatever the log's line cap says.
        count::note_holes(name, n);
    }

    pub fn take(&mut self) -> BTreeMap<&'static str, u64> {
        std::mem::take(&mut self.counts)
    }
}

/// The first hole a consumer call raised: what the refused-command ring keeps of the command (its name and detail), and the address
/// the hole is about (a surface base for an image reader, a range base or the packet for a memory reader) with the surface its area names.
#[derive(Clone, Copy, Debug)]
pub struct First {
    pub name: &'static str,
    pub detail: Option<u32>,
    /// The levels and layers a reader read (`Hole::span`).
    pub span: Option<Span>,
    pub addr: u64,
    pub surface: u64,
}

/// The seam's hole sink of a queue's consumers (one per consumer call): the queue's hole log, and the first hole the call raised.
pub struct LiveHoles(Arc<Mutex<HoleLog>>, Option<First>);

impl LiveHoles {
    pub(super) fn new(log: Arc<Mutex<HoleLog>>) -> LiveHoles {
        LiveHoles(log, None)
    }
}

impl HoleSink for LiveHoles {
    fn hole(&mut self, h: Hole) {
        let name = intern(&h.name);
        super::rejection_keys::observe("consumer", name, h.detail.unwrap_or(super::NO_DETAIL));
        if hole_line_wanted(&HOLE_LINES, HOLE_LINES_MAX, &TOTALS, name) {
            crate::info!("NFRAME LIVE {h}");
        }
        if self.1.is_none() {
            self.1 = Some(First { name, detail: h.detail, span: h.span, addr: h.addr, surface: h.area.as_ref().map_or(h.addr, |a| a.surface) });
        }
        self.0.lock().note(name, 1);
    }

    fn observation(&mut self, h: Hole) {
        count::note_observation(intern(&h.name));
    }

    /// The live engine keeps no report of a refused command's other reasons (`also` is dropped), so its commands are not surveyed.
    fn wants_reasons(&self) -> bool {
        false
    }
}

/// A hole a GPU refusal ring named (`live_ring`): logged as the first holes are, counted by name past the line cap (the flip's totals line).
fn note_ring_hole(h: &Hole) {
    let name = intern(&h.name);
    super::rejection_keys::observe("ring", name, h.detail.unwrap_or(super::NO_DETAIL));
    count::note_hole(name);
    if hole_line_wanted(&HOLE_LINES, HOLE_LINES_MAX, &TOTALS, name) {
        crate::info!("NFRAME LIVE {h}");
    }
}

// ---------------------------------------------------------------------------------------------
// What the queues share, and one queue's consumers
// ---------------------------------------------------------------------------------------------

/// The live draw lane: a draw it does not run (the draw lane's skip path) and, when it is a real lane, the draw it runs.
pub trait DrawSkip {
    fn skip(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, name: &'static str) -> Verdict;
    /// Whether this lane runs draws (a fake in a test does not: every draw is skipped as `live_draw_not_run`).
    fn runs(&self) -> bool {
        false
    }
    /// Runs the draw on the gfx queue's recorder (L4).
    fn run(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>) -> Verdict {
        self.skip(at, c, cx, name::LIVE_DRAW_NOT_RUN)
    }
    /// A dispatch on the gfx queue follows: the open rendering instance ends and the lane's state of the batch is dropped.
    fn close(&mut self) {}
    /// The gfx queue's flip.
    fn flip(&mut self) {}
    /// The rendering-instance leaf this lane's device shares with the gfx recorder.
    fn leaf(&self) -> Option<Arc<RenderLeaf>> {
        None
    }
}

impl DrawSkip for DrawLane {
    fn skip(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, name: &'static str) -> Verdict {
        self.not_run(at, c, cx, name)
    }

    fn runs(&self) -> bool {
        true
    }

    fn run(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>) -> Verdict {
        super::issue::seam::DrawConsumer::draw(self, at, c, cx)
    }

    fn close(&mut self) {
        self.live_close();
    }

    fn flip(&mut self) {
        self.live_flip();
    }

    fn leaf(&self) -> Option<Arc<RenderLeaf>> {
        self.device_leaf()
    }
}

/// The image store: a trait object of a lane that is not `Send`. Every touch of it is under the shared mutex (`LiveShared::lock_images`),
/// so it is never used by two threads at once.
enum StoredImages {
    Native(Box<super::images::NativeImages>),
    Custom(Box<dyn ImageStore>),
}

impl std::ops::Deref for StoredImages {
    type Target = dyn ImageStore;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Native(images) => &**images,
            Self::Custom(images) => &**images,
        }
    }
}

impl std::ops::DerefMut for StoredImages {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Self::Native(images) => &mut **images,
            Self::Custom(images) => &mut **images,
        }
    }
}

struct Guarded(StoredImages);
unsafe impl Send for Guarded {}

/// A draw lane of one queue (a trait object of a lane that is not `Send`): made and used by that queue's reader thread only, once it
/// is out of the spare slot.
struct SendDraw(Box<dyn DrawSkip>);
unsafe impl Send for SendDraw {}

/// A queue's draw lane, made on its first draw and shared by the queue's draw hook, its dispatch sink (a dispatch on the gfx queue ends the
/// lane's rendering instance) and its queue (the flip moves the lane to the next frame). All three run on the queue's reader thread, one
/// after the other: the lock is never contended, and no other lock is taken while it is held but the recorder's (hook: recorder, then lane).
type DrawCell = Arc<Mutex<Option<SendDraw>>>;

/// Makes a draw lane for a queue that draws (`LiveShared::draw_lane`).
pub type DrawMaker = Box<dyn Fn() -> Result<Box<dyn DrawSkip>, String> + Send + Sync>;

/// What every live queue's consumers share. There is no lock over the world: each queue records alone (its recorder, its hole log, its
/// consumers and its draw lane are its own), and what is shared is behind its own short lock:
///
/// * the image store: one mutex, held for one store method at a time (`LockedImages`), never across a consumer call;
/// * the unrun book: a read-write lock (`LiveBook`); a call notes on its own delta and publishes it in one write take (`publish`);
/// * the arena, the word book, the refused ring, the bindless table and the image life table: their own leaf locks.
///
/// GPU order between queues is the spine's timeline waits and `imagelife`'s first-use waits, never a lock (Vulkan: a queue submit is
/// externally synchronized per queue and per command buffer; semaphore waits order the batches).
pub struct LiveShared {
    arena: Arc<LiveArena>,
    shaders: Arc<dyn ShaderStore>,
    images: Mutex<Guarded>,
    texture_lifetime: Option<LiveTextureLifetime>,
    temporal: Arc<Mutex<super::compute::temporal::TemporalChain>>,
    resource_cpu_cursor: Mutex<u64>,
    deferred_lookups: Mutex<Vec<super::resolve::validation::DeferredLookup>>,
    /// The unrun book of every queue, with the lock counters.
    book: LiveBook,
    /// A draw lane for a queue that draws, and the one `install` made first (the first queue to draw takes it).
    draw_make: DrawMaker,
    spare_draw: Mutex<Option<SendDraw>>,
    /// The epochs the bindless table's slots are recycled by (`Epochs`).
    epochs: Mutex<Epochs>,
    /// What the unrun book says of a word, for the waits and the hooks (leaf lock). The arena's.
    words: Arc<super::wordbook::WordBook>,
    /// The GPU refusal rings (`live_ring`): the resolver and the programs' refusal sites append to the current one, the gfx flip turns it.
    /// Unset where the device gives no ring (a test): the contexts carry no ring and a command that needs one is refused by name.
    rings: OnceLock<Arc<LiveRings>>,
    /// The refused and skipped commands that made notes, by record sequence: what a STOP names (leaf lock, never held across a call).
    ring: Mutex<RefusedRing>,
    refusal_census: bool,
    display_trace: Option<Arc<Mutex<DisplayTrace>>>,
    full_display_trace: bool,
    dcc_probe: bool,
    dcc_reads: [AtomicU64; 2],
    dcc_writers: AtomicU64,
    /// The gfx queue's rendering-instance leaf (`live_draw`): shared with the draw lane's device and every queue's recorder.
    leaf: Arc<RenderLeaf>,
    /// Every draw is refused by this name before it reaches the lane (the queue families differ: `image_family_transfer_missing`).
    draws_refused: Mutex<Option<&'static str>>,
    /// Which queues are inside a consumer call (the freeing of images and bindless slots waits for them).
    flight: Arc<Flight>,
    /// Flips, consumer calls and their time, draw lanes made.
    counts: Counts,
    /// The upload queue (`images::stagingretire`): the image store pushes each upload's staging with its queue's timeline value, the flip frees what
    /// the queues have passed, and a command waits for the oldest value when more than the budget waits. Unset where the engine has no device (a test).
    staging: OnceLock<Arc<super::images::stagingretire::StagingBook>>,
    /// The change feed of the sparse images (`images/sparse/feed`): the game's map and unmap calls become their binds, at the start of a submission.
    sparse: Arc<super::images::sparse::feed::SparseLane>,
    sparse_gate: Arc<super::images::sparse::feed::FeedGate>,
    /// The native graphics recorder can preserve depth before an ordered sparse bind.
    sparse_graphics: OnceLock<std::sync::Weak<Mutex<SpineRecorder>>>,
    /// What the polls of the change feed left for the image store (taken at a texture fetch).
    pending_maps: Arc<super::images::sparse::host::PendingMaps>,
}

/// What a feed that added a note or an unknown writer returns: its record sequence and the cause of the unknown writer it raised, if it raised one.
#[derive(Clone, Copy)]
struct Fed2 {
    blocked_store: Option<(u64, Option<u64>)>,
    stamp: u64,
    cause: Option<&'static str>,
    /// The first range the call's commands would have written (start, end) and how many ranges the call added to the unrun book.
    would: Option<(u64, u64)>,
    ranges: u32,
}

/// The image booking selected at a refused read with incomplete input coverage information.
/// One snapshot per image candidate, retained only as long as its reader booking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageOverlapCandidate {
    base: u64,
    id: u64,
    slot: u32,
    queue: u32,
    seq: u64,
    packet: u64,
    program: u64,
    flip: u64,
}

/// The live host's evidence about a refused reader's input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Link {
    /// A note on the word book (a refused or skipped command's would-write range): the record sequence of the note, a ring entry.
    Rseq(u64),
    /// The first unknown writer observed with the refusal count. No range overlap implied.
    Unknown(Option<u64>),
    /// First live coverage at issue and newest WordBook stamp before publication.
    Read { seen: super::issue::seam::LiveRead, latest: Option<u64> },
    /// The newest command that fetched the surface at `base` for writing without it being recorded (the book of surfaces), by its booking `id`.
    Image { base: u64, id: u64 },
    /// A selected image booking when the read view is missing or only partly covered.
    ImageOverlapCandidate(ImageOverlapCandidate),
    /// An exact input interval with a late word-book observation only.
    RangeCandidate { range: GuestRange, rseq: u64 },
    /// The command named its packet or no address for this input.
    InputUnknown,
    /// An exact blocked interval with no retained range writer stamp.
    RangeUnbooked(GuestRange),
    /// An input no refused or skipped command is known to have written (`name::WRITER_UNBOOKED`): the address the reader named.
    Unbooked { addr: u64 },
    /// A GPU read the resource history refused because this command's refused or unrun write blocks the bytes: the blocker's command (queue,
    /// command number, packet), found in the ring's command index. The history named it exactly, so it is no candidate.
    Blocker { queue: u32, seq: u64, packet: u64 },
    /// A `texture_dcc` hole of a texture made `DccStart::ProducerBooked`: the command that booked (refused or skipped) the texture's metadata, which
    /// the texture waited on when it was made (`ImageStore::texture_booker`), found in the ring's command index. The texture's hole is derived from it.
    Booker { queue: u32, seq: u64, packet: u64 },
}

// Preserve the storage budget of the largest existing variant (the range read and its tag).
const _: () = assert!(std::mem::size_of::<Link>()
    <= std::mem::size_of::<(super::issue::seam::LiveRead, Option<u64>)>() + std::mem::align_of::<u64>());

impl Link {
    fn is_candidate(self) -> bool {
        match self {
            Self::Unknown(_) | Self::ImageOverlapCandidate(_) | Self::RangeCandidate { .. } => true,
            Self::Read { seen, .. } => !seen.known,
            _ => false,
        }
    }
}

/// One command the engine refused or skipped, with what a STOP line says of it.
#[derive(Clone, Copy, Debug)]
pub struct Refused {
    /// Blocked store descriptor word and the latest refused stamp covering it just before publication.
    pub blocked_store: Option<(u64, Option<u64>)>,
    /// The queue's spine slot, and the game queue id and packet counter of the command (`At`); a CP operation has no command
    /// (`Unrun::NO_CMD`), its queue id is `CP_QUEUE`.
    pub slot: usize,
    pub queue: u32,
    pub seq: u64,
    pub packet: u64,
    /// The registered content hash of the dispatch's program (0: none, a draw or a CP operation).
    pub program: u64,
    /// The refusal's name (the first hole the command raised), and its detail (the first command that noted a write of what it read).
    pub name: &'static str,
    detail: refusal_census::BookingDetail,
    /// A booking number, unique per booked command (0: not booked).
    pub id: u64,
    /// The address of the first hole (a surface base, a range base, or the packet), and the gfx flip count when the command was booked.
    pub addr: u64,
    pub flip: u64,
    /// The command that wrote what this one read, when the name is a reader's (`is_reader`): resolved when the command was refused.
    pub writer: Option<Link>,
    /// The first range the command would have written (start, end), and how many ranges it added to the unrun book.
    pub would: Option<(u64, u64)>,
    pub ranges: u32,
    /// What made the command a writer that may have written anywhere (the unrun book's `raise` cause: `target_msaa_extent`,
    /// `stage_store_pointer`, `desc_gpu_written_store`, ...), when it raised one: its own reason, apart from the hole that refused it.
    pub cause: Option<&'static str>,
}

/// Reader refusals whose writer was looked for (`LiveShared::book`) and the nanoseconds the look and the booking of those took.
static LINKS: AtomicU64 = AtomicU64::new(0);
static LINK_NS: AtomicU64 = AtomicU64::new(0);

/// Most steps a STOP's chain takes.
const MAX_CHAIN: usize = 32;
/// Most surfaces the book of writers keeps (the oldest address goes first past it).
const IMG_CAP: usize = 1 << 15;
/// Most parts (levels and layers) of one surface the book of writers keeps (the oldest booking goes first past it).
const IMG_SPANS: usize = 16;

/// Names of a refusal that read something a refused or skipped command was to write: its writer is looked for (memory ranges on the word
/// book, surfaces on the book of writers). Anything else is a root: the command is refused for its own reason.
fn is_reader(n: &str) -> bool {
    is_image_reader(n) || is_memory_reader(n)
}

/// Whether the chain goes on past this booking: a reader's name (`is_reader`), a `texture_dcc` hole that names its booked writer
/// (`Link::Booker`), or a refusal of any other name whose read the history refused under a blocking writer (`Link::Blocker`: the read
/// that no reader name carries, `visibility.rs`). A `texture_dcc` hole with no known writer is a root under its name.
fn follows_a_writer(r: &Refused) -> bool {
    is_reader(r.name) || matches!(r.writer, Some(Link::Booker { .. } | Link::Blocker { .. }))
}

/// Most commands the colour pass hands the census for one refused attachment load.
const LOAD_ROOTS_KEPT: usize = 8;

/// What the colour pass found for a refused attachment load (`draw/color_pass.rs::name_holes`): the image's base and the commands that may have
/// written it (`At::cmd` keys). The colour pass does not know the command it runs for, so the note waits here for `book_command`.
#[derive(Clone, Copy)]
struct LoadRoots {
    base: u64,
    keys: [u64; LOAD_ROOTS_KEPT],
    count: usize,
}

thread_local! {
    static LOAD_ROOTS: Cell<Option<LoadRoots>> = const { Cell::new(None) };
    // Whether `LOAD_ROOTS` holds a note: the one byte `book_command` reads on a call that refused nothing.
    static LOAD_ROOTS_NOTED: Cell<bool> = const { Cell::new(false) };
}

/// The draw path found, for the image read `reader` refused (`draw.rs::check_unrun_reads`), the commands that may have written the image at `base`
/// (`draw::image_roots`) and the image's memory range when the texture's footprint is known (`images::texture_bytes`). The census links the reader
/// to the newest observed of them, else to a refused writer over `bytes` (`refusal_census::note_image_roots`). One thread-local store, on the
/// refusal path of a live draw; the booking thread is the draw's.
pub(super) fn note_image_roots(reader: At, base: u64, roots: &[u64], bytes: Option<GuestRange>) {
    refusal_census::note_image_roots(reader, base, roots, bytes);
}

/// The colour pass refused the load of the attachment at `base` and found the commands that may have written it (`draw::image_roots`). The pass
/// does not hold the command, so the note is kept here and `book_command` hands it to the census for the command's first hole when that hole is
/// this image's. A note no booking claims is dropped at the next booking.
pub(super) fn note_load_roots(base: u64, roots: &[u64]) {
    let mut keys = [0; LOAD_ROOTS_KEPT];
    let count = roots.len().min(LOAD_ROOTS_KEPT);
    keys[..count].copy_from_slice(&roots[..count]);
    LOAD_ROOTS.set(Some(LoadRoots { base, keys, count }));
    LOAD_ROOTS_NOTED.set(true);
}

/// The colour pass's pending note (base and commands), emptied: what a test reads of `note_load_roots`.
#[cfg(test)]
pub(super) fn take_noted_load_roots() -> Option<(u64, Vec<u64>)> {
    LOAD_ROOTS_NOTED.set(false);
    LOAD_ROOTS.take().map(|held| (held.base, held.keys[..held.count].to_vec()))
}

/// Whether a refusal names the contents of an image, the ones the census may link by the roots the draw path found.
fn is_image_contents_name(name: &str) -> bool {
    name == hole::READ_BEFORE_WRITE || name == hole::IMAGE_CONTENTS_UNPROVEN
}

fn is_image_reader(n: &str) -> bool {
    n == hole::READ_BEFORE_WRITE || n == hole::IMAGE_CONTENTS_UNPROVEN || n == super::images::name::CARRY_INCOMPLETE || n == super::images::name::TEXTURE_VIEW_UNFILLED
}

fn is_memory_reader(n: &str) -> bool {
    // ("index_unrun_writer" is the draw lane's own name for an index range; the draw lane's constant is private to it.)
    n == refusal::UNRUN_WRITER_READ || n == refusal::INDIRECT_ARGS_UNRUN_WRITER || n == "index_unrun_writer"
}

/// How a STOP's chain ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// The last command is refused for a reason of its own (not a reader's name): the root.
    Root,
    Unbooked(u64),
    InputUnknown,
    RangeUnbooked(GuestRange),
    Candidate,
    Evicted,
    Overwritten,
    Unlinked,
    Cycle,
    Limit,
    /// The history's blocker of a refused read is a command the ring never booked (or no longer holds): its queue, command number and packet.
    BlockerUnbooked { queue: u32, seq: u64, packet: u64 },
}

impl End {
    fn text(&self) -> String {
        match self {
            End::Root => "root_refusal".to_string(),
            End::Unbooked(a) => format!("{} {a:#x}", name::WRITER_UNBOOKED),
            End::InputUnknown => name::WRITER_INPUT_UNKNOWN.to_string(),
            End::RangeUnbooked(r) => format!("{} {:#x}+{:#x}", name::WRITER_RANGE_UNBOOKED, r.base, r.len),
            End::Candidate => name::WRITER_CANDIDATE.to_string(),
            End::Evicted => name::WRITER_EVICTED.to_string(),
            End::Overwritten => name::WRITER_OVERWRITTEN.to_string(),
            End::Unlinked => name::WRITER_UNLINKED.to_string(),
            End::Cycle => name::WRITER_CYCLE.to_string(),
            End::Limit => name::WRITER_CHAIN_LIMIT.to_string(),
            End::BlockerUnbooked { queue, seq, packet } => format!("{} q{queue}#{seq}@{packet:#x}", name::WRITER_BLOCKER_UNBOOKED),
        }
    }
}

/// The commands a STOP's chain names, the one it started at first, and how it ended.
#[derive(Clone, Debug)]
pub struct Walk {
    pub steps: Vec<Refused>,
    pub end: End,
}

/// A command's key in the ledger and the images' books (`At::cmd`): the queue's low 16 bits and the command number.
fn command_key(queue: u32, seq: u64) -> u64 {
    (u64::from(queue & 0xFFFF) << super::compute::CMD_SEQ_BITS) | (seq & ((1 << super::compute::CMD_SEQ_BITS) - 1))
}

/// The queue id a CP operation's ring entry carries (not a game queue).
const CP_QUEUE: u32 = u32::MAX - 1;
/// Keep longer history only for the first-range probe. Neither cap reserves space.
const RING_CAP: usize = 1 << 16;
/// The commands the ring can name a history blocker by (`RefusedRing::by_command`).
const COMMAND_INDEX_CAP: usize = 1 << 14;
const PROBE_RING_CAP: usize = 1 << 19;
/// Independent cap for texture-memory observations. Normal live runs leave it empty.
const TEXTURE_MEMORY_CAP: usize = 1 << 12;

#[derive(Clone, Copy)]
struct TextureMemoryReceipt {
    seen: LiveTextureMemory,
    /// The latest refused WordBook stamp over any queried byte before publication.
    /// May refer to an image write. Absence may reflect a cut, a forget or overflow.
    prepublish_overlap: Option<u64>,
}

/// Most bytes of a memory read whose word-book owners a receipt scans (sixteen word looks).
const OWNER_SCAN: u64 = 0x40;
/// Independent cap for owner receipts, kept only where the newest stamp is another command than the followed one.
const READ_OWNERS_CAP: usize = 1 << 12;
/// Independent cap for the newest-writer receipts of reads (`RefusedRing::issue_latest`).
const ISSUE_LATEST_CAP: usize = 1 << 12;
/// Booking numbers named by a booked reader's image link, and the displaced bookings kept for them.
const LINKED_CAP: usize = 1 << 12;
const RETIRED_CAP: usize = 1 << 10;
/// Reader denials whose image edge (`ImageEdge`) is kept, the oldest reader first out.
const EDGES_CAP: usize = 1 << 12;

/// What a refused image reader's link selected at the denial, copied while the booking was still the book's: the writer booking with its
/// own refusal name, cause, first would-range and identity, the parts of the surface the booking and the read named, and whether the
/// booking covered all of the read (`Link::Image`) or only met it (`Link::ImageOverlapCandidate`). Immutable: a later booking of the same
/// part, a recorded write, a cap of the book of surfaces or of `retired` leave it. Evidence for the STOP line only; it selects no
/// writer and `walk` still ends `writer_overwritten` when the booking is gone.
#[derive(Clone, Copy, Debug)]
struct ImageEdge {
    writer: Refused,
    booked: Span,
    read: Option<Span>,
    covers: bool,
}

/// Reader denials whose covering producer (`CoverKeep`) is kept, the oldest reader first out.
const COVERS_CAP: usize = 1 << 12;

/// The newest booking whose part covers ALL of a refused image reader's read, copied at the denial when the booking the link selected
/// only met it (`ImageEdge::covers` false: a newer partial booking sits above it). Kept apart from the edge and the link, which stay the
/// candidate: `selected` is the booking number of that candidate, `at` the booking generation the book had reached at the denial (the
/// reader is booking `at + 1`), `writer.would` the byte range the producer would have written. Needs the read's own span: a read that
/// named none is never covered. Immutable; a later booking, a recorded write or a cap of the book of surfaces leave it. Evidence for
/// the STOP line only: it selects no writer and `walk` ends as before.
#[derive(Clone, Copy, Debug)]
struct CoverKeep {
    writer: Refused,
    booked: Span,
    read: Span,
    selected: u64,
    at: u64,
}

fn part_text(s: &Span) -> String {
    let any = |v: u32| if v == u32::MAX { "*".to_string() } else { v.to_string() };
    format!("levels:{}-{},layers:{}+{}", any(s.lo), any(s.hi), any(s.first), any(s.count))
}

/// The word book's owners of a memory read's bytes just before the reader's publication. The book's notes are disjoint and the newest
/// note over a byte owns it, so a followed stamp that owns no scanned byte was replaced or cut before publication; whether that happened
/// before the read itself was issued is not recorded here. Only the first `OWNER_SCAN` bytes are scanned, the rest stays named as
/// unscanned. Evidence only: the chain still follows the stamp it followed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ReadOwners {
    len: u64,
    scanned: u64,
    /// Bytes of the scanned part some note owns.
    owned: u64,
    /// The first owner segments in address order, clipped to the read: (start, end, stamp).
    segs: [Option<(u64, u64, u64)>; 4],
    /// Owner segments past `segs`.
    more: u32,
    followed: Option<u64>,
    followed_owns: bool,
    /// Notes the book dropped for want of room, and whether a note was made or cut while the words were looked at.
    overflow: bool,
    changed: bool,
}

impl ReadOwners {
    fn scan(words: &super::wordbook::WordBook, range: GuestRange, followed: Option<u64>) -> Self {
        let end = range.base.saturating_add(range.len.min(OWNER_SCAN));
        let mut o = ReadOwners { len: range.len, scanned: end - range.base, followed, ..Self::default() };
        let (mut n, mut last, mut generation) = (0usize, None::<(u64, u64)>, None);
        let mut addr = range.base;
        while addr < end {
            let (_, witness) = words.look_cpu_word(addr);
            o.overflow |= witness.overflow > 0;
            o.changed |= generation.is_some_and(|g| g != witness.generation);
            generation = Some(witness.generation);
            let mut notes = witness.notes;
            notes.sort_by_key(|note| note.map_or(u64::MAX, |note| note.start));
            for note in notes.into_iter().flatten() {
                let (s, e) = (note.start.max(addr), note.end.min(end));
                if s >= e {
                    continue;
                }
                o.owned += e - s;
                o.followed_owns |= followed == Some(note.rseq);
                if last == Some((s, note.rseq)) {
                    // (The same note continues across a word: the segment it began grows, when it is one of `segs`.)
                    if let Some(seg) = o.segs[..n].last_mut().and_then(|seg| seg.as_mut()).filter(|seg| seg.1 == s && seg.2 == note.rseq) {
                        seg.1 = e;
                    }
                } else if n < o.segs.len() {
                    o.segs[n] = Some((s, e, note.rseq));
                    n += 1;
                } else {
                    o.more += 1;
                }
                last = Some((e, note.rseq));
            }
            addr = addr.saturating_add(4);
        }
        o
    }

    /// What the scan says of the followed stamp: `owns` a byte, `overwritten` (every scanned byte another note's), `cut` (no note left
    /// over a byte), `overwritten_or_cut` (both), or `unproven` (part unscanned, notes dropped, the book changed during the scan, or no
    /// followed stamp).
    fn followed_state(&self) -> &'static str {
        if self.followed_owns {
            "owns"
        } else if self.followed.is_none() || self.scanned < self.len || self.overflow || self.changed {
            "unproven"
        } else if self.owned == self.scanned {
            "overwritten"
        } else if self.owned == 0 {
            "cut"
        } else {
            "overwritten_or_cut"
        }
    }
}

fn writer_probe_enabled() -> bool {
    static PROBE: OnceLock<bool> = OnceLock::new();
    *PROBE.get_or_init(|| std::env::var("DS_LIVE_WRITER_PROBE").as_deref() == Ok("1"))
}

/// The refused commands that made notes on the word book, by record sequence.
#[derive(Default)]
pub struct RefusedRing {
    by_rseq: BTreeMap<u64, Refused>,
    texture_memory: BTreeMap<u64, TextureMemoryReceipt>,
    /// The newest command that fetched each part of a surface (by base, then by levels and layers) for writing, or would have written it,
    /// with no write recorded over it since: what a reader of the surface names as its writer. A recorded write that covers a booked part
    /// ends its booking (`clear_written`). Bounded by `IMG_CAP` surfaces and `IMG_SPANS` parts of each.
    img: BTreeMap<u64, Vec<(Span, Refused)>>,
    /// Booking numbers a booked reader's image link names (bounded by `LINKED_CAP`, the oldest number goes first).
    linked: BTreeSet<u64>,
    /// Linked bookings that a newer booking of the same part or a cap of `img` displaced, by booking number: the writer the reader
    /// selected when it was refused stays followable (bounded by `RETIRED_CAP`). A recorded write over the part retires nothing.
    retired: BTreeMap<u64, Refused>,
    /// The image edge of each refused image reader, by the reader's booking number (`ImageEdge`, bounded by `EDGES_CAP`).
    edges: BTreeMap<u64, ImageEdge>,
    /// The covering producer behind a partial image link, by the reader's booking number (`CoverKeep`, bounded by `COVERS_CAP`).
    covers: BTreeMap<u64, CoverKeep>,
    /// Owner receipts of memory reads, by the reader's booking number (`ReadOwners`).
    read_owners: BTreeMap<u64, ReadOwners>,
    /// The newest refused publication over a memory read's bytes as the read was issued (`LiveLatest`, which survives the flips the
    /// issue-time log does not), by the reader's booking number. Kept only where it is another command than the one the chain follows, or
    /// where the index lost track (`complete` false), so a gap stays visible. Evidence for the STOP line only (bounded by `ISSUE_LATEST_CAP`).
    issue_latest: BTreeMap<u64, super::issue::seam::LiveLatest>,
    /// The newest booking of each command (queue, command number, packet), so a read the history refused under that command's blocker finds
    /// it (`Link::Blocker`). Bounded by `COMMAND_INDEX_CAP`: the oldest goes first (`command_order`).
    by_command: std::collections::HashMap<(u32, u64, u64), Refused>,
    command_order: std::collections::VecDeque<(u32, u64, u64)>,
    /// The same commands by the ledger's command key (`At::cmd`), for a texture that names its booker by that key (`Link::Booker`). Same bound.
    by_key: std::collections::HashMap<u64, (u32, u64, u64)>,
    next_id: u64,
    img_dropped: u64,
    census: Option<Box<refusal_census::Census>>,
}

impl RefusedRing {
    pub fn put(&mut self, rseq: u64, r: Refused) {
        self.put_for_probe(rseq, r, writer_probe_enabled());
    }

    fn put_for_probe(&mut self, rseq: u64, r: Refused, probe: bool) {
        let cap = if probe { PROBE_RING_CAP } else { RING_CAP };
        if self.by_rseq.len() >= cap {
            self.by_rseq.pop_first();
        }
        self.by_rseq.insert(rseq, r);
    }

    pub fn get(&self, rseq: u64) -> Option<&Refused> {
        self.by_rseq.get(&rseq)
    }

    /// (Ring entries, surfaces in the book of writers, surfaces dropped from it for want of room.)
    fn sizes(&self) -> (usize, usize, u64) {
        (self.by_rseq.len(), self.img.len(), self.img_dropped)
    }

    /// Books a refused or skipped command: a ring entry under `rseq` when it made notes on the word book, and the book of surfaces for
    /// each of `spans` (the levels and layers of the surfaces it fetched for writing or would have written; a booking of the same part
    /// is replaced). Gives the command its booking number.
    fn book(&mut self, rseq: Option<u64>, mut r: Refused, spans: &[Span]) {
        self.next_id += 1;
        r.id = self.next_id;
        // (Bookings this one displaces: kept when a reader's link names them, after the loop.)
        let mut displaced: Vec<Refused> = Vec::new();
        for &s in spans {
            if self.img.len() >= IMG_CAP && !self.img.contains_key(&s.base) {
                if let Some((_, list)) = self.img.pop_first() {
                    displaced.extend(list.into_iter().map(|(_, e)| e));
                }
                self.img_dropped += 1;
            }
            let list = self.img.entry(s.base).or_default();
            match list.iter_mut().find(|(o, _)| *o == s) {
                Some(e) => displaced.push(std::mem::replace(&mut e.1, r)),
                None => {
                    if list.len() >= IMG_SPANS {
                        // (The oldest booking of the surface goes.)
                        if let Some(i) = list.iter().enumerate().min_by_key(|(_, e)| e.1.id).map(|(i, _)| i) {
                            displaced.push(list.swap_remove(i).1);
                        }
                        self.img_dropped += 1;
                    }
                    list.push((s, r));
                }
            }
        }
        for e in displaced {
            self.retire(e);
        }
        if let Some(Link::Image { id, .. } | Link::ImageOverlapCandidate(ImageOverlapCandidate { id, .. })) = r.writer {
            if self.linked.len() >= LINKED_CAP && !self.linked.contains(&id) {
                self.linked.pop_first();
            }
            self.linked.insert(id);
        }
        self.index_command(r);
        if let Some(rs) = rseq {
            self.put(rs, r);
        }
    }

    /// Keeps the booking by its command, for `Link::Blocker` (a CP operation has no command number and is not kept). One hash insert.
    fn index_command(&mut self, r: Refused) {
        if r.seq == u64::MAX {
            return;
        }
        let key = (r.queue, r.seq, r.packet);
        self.by_key.insert(command_key(r.queue, r.seq), key);
        if self.by_command.insert(key, r).is_none() {
            if self.command_order.len() >= COMMAND_INDEX_CAP && let Some(oldest) = self.command_order.pop_front() {
                self.by_command.remove(&oldest);
                let oldest_key = command_key(oldest.0, oldest.1);
                if self.by_key.get(&oldest_key) == Some(&oldest) {
                    self.by_key.remove(&oldest_key);
                }
            }
            self.command_order.push_back(key);
        }
    }

    /// The link of a texture's hole to the command the ledger key `cmd` names, when the ring holds that command's booking. None: the CP (no
    /// command number), a command the ring never booked or no longer holds, or the command that raised the hole itself (`own`, no cycle).
    fn booker_link(&self, cmd: u64, own: Option<(u32, u64)>) -> Option<Link> {
        if cmd == u64::MAX {
            return None;
        }
        let &(queue, seq, packet) = self.by_key.get(&cmd)?;
        if own == Some((queue, seq)) || !self.by_command.contains_key(&(queue, seq, packet)) {
            return None;
        }
        Some(Link::Booker { queue, seq, packet })
    }

    /// A booking left the book of surfaces for a newer booking or a cap: kept, by booking number, when a booked reader's link names it.
    fn retire(&mut self, e: Refused) {
        if self.linked.remove(&e.id) {
            if self.retired.len() >= RETIRED_CAP {
                self.retired.pop_first();
            }
            self.retired.insert(e.id, e);
        }
    }

    /// The chain behind the booking an overwritten chain's last link named, from the copy kept when it was displaced (`retire`), with its
    /// booking number. Evidence for the STOP line only: `walk` still ends `writer_overwritten` there, and the copy is the booking the
    /// reader selected when it was refused, not a writer chosen afterwards.
    fn retired_walk(&self, main: &Walk) -> Option<(u64, Walk)> {
        if main.end != End::Overwritten {
            return None;
        }
        let last = main.steps.last()?;
        let Some(Link::Image { base, id } | Link::ImageOverlapCandidate(ImageOverlapCandidate { base, id, .. })) = last.writer else { return None };
        if self.img.get(&base).is_some_and(|l| l.iter().any(|(_, e)| e.id == id)) {
            return None;
        }
        // (The edge copied at the denial answers when `retired` lost the booking to its cap; only for the booking the link names.)
        let old = self.retired.get(&id).or_else(|| self.edges.get(&last.id).map(|e| &e.writer).filter(|w| w.id == id));
        old.map(|r| (id, self.walk(r)))
    }

    /// The edge copied at the denial of the reader `main` ends at, when that is an overwritten image link (`ImageEdge`).
    fn edge_of(&self, main: &Walk) -> Option<&ImageEdge> {
        if main.end != End::Overwritten {
            return None;
        }
        let last = main.steps.last()?;
        let Some(Link::Image { id, .. } | Link::ImageOverlapCandidate(ImageOverlapCandidate { id, .. })) = last.writer else { return None };
        self.edges.get(&last.id).filter(|e| e.writer.id == id)
    }

    /// Work was recorded into `w` (levels and layers of a surface): the part of each booking it covers ends, since what that part left
    /// unwritten is written; what it does not cover stays booked (a booking is split into the parts left, up to four, all of its writer).
    fn clear_written(&mut self, w: &Span) {
        if let Some(list) = self.img.get_mut(&w.base) {
            if list.iter().any(|(s, _)| s.intersects(w)) {
                let old = std::mem::take(list);
                for (s, e) in old {
                    list.extend(s.minus(w).into_iter().map(|p| (p, e)));
                }
                // (Past the cap the oldest bookings go, counted.)
                let mut dropped: Vec<Refused> = Vec::new();
                while list.len() > IMG_SPANS {
                    if let Some(i) = list.iter().enumerate().min_by_key(|(_, e)| e.1.id).map(|(i, _)| i) {
                        dropped.push(list.swap_remove(i).1);
                        self.img_dropped += 1;
                    }
                }
                if list.is_empty() {
                    self.img.remove(&w.base);
                }
                for e in dropped {
                    self.retire(e);
                }
                return;
            }
            if list.is_empty() {
                self.img.remove(&w.base);
            }
        }
    }

    /// The newest booking meeting the exact input address and requested cells.
    fn select_image(&self, base: u64, read: Option<Span>) -> Option<&(Span, Refused)> {
        self.img.get(&base)?.iter()
            .filter(|(span, _)| read.is_none_or(|r| span.intersects(&r)))
            .max_by_key(|(_, writer)| writer.id)
    }

    /// The edge `image_link` selects for the same arguments, copied (`ImageEdge`): one scan of the surface's bounded parts.
    fn image_edge(&self, base: u64, read: Option<Span>) -> Option<ImageEdge> {
        let (span, writer) = self.select_image(base, read)?;
        Some(ImageEdge { writer: *writer, booked: *span, read, covers: read.is_some_and(|r| span.covers(&r)) })
    }

    /// The newest booking covering all of `read`, when `select_image` chose a newer one that only meets it (`CoverKeep`). None: no read
    /// span, the selection covers the read itself, or no remembered booking covers it.
    fn image_cover(&self, base: u64, read: Option<Span>) -> Option<CoverKeep> {
        let read = read?;
        let (span, selected) = self.select_image(base, Some(read))?;
        if span.covers(&read) {
            return None;
        }
        let (booked, writer) = self.img.get(&base)?.iter().filter(|(s, _)| s.covers(&read)).max_by_key(|(_, w)| w.id)?;
        Some(CoverKeep { writer: *writer, booked: *booked, read, selected: selected.id, at: self.next_id })
    }

    /// Keeps the covering producer of the reader just booked (`reader` is its booking number).
    fn keep_cover(&mut self, reader: u64, cover: CoverKeep) {
        if self.covers.len() >= COVERS_CAP {
            self.covers.pop_first();
        }
        self.covers.insert(reader, cover);
    }

    /// The covering producer kept at the denial of the reader `main` ends at (a candidate link still in the book, or an overwritten one),
    /// with its own chain. Only for the candidate the denial selected, so a reader whose link names another booking says nothing.
    fn cover_of(&self, main: &Walk) -> Option<(u64, &CoverKeep, Walk)> {
        let reader = match main.end {
            End::Overwritten => main.steps.last()?,
            End::Candidate => main.steps.get(main.steps.len().checked_sub(2)?)?,
            _ => return None,
        };
        let Some(Link::ImageOverlapCandidate(candidate)) = reader.writer else { return None };
        let cover = self.covers.get(&reader.id).filter(|c| c.selected == candidate.id && c.writer.id != candidate.id)?;
        Some((reader.id, cover, self.walk(&cover.writer)))
    }

    /// Keeps the edge of the reader just booked (`reader` is its booking number).
    fn keep_edge(&mut self, reader: u64, edge: ImageEdge) {
        if self.edges.len() >= EDGES_CAP {
            self.edges.pop_first();
        }
        self.edges.insert(reader, edge);
    }

    /// Pick the newest booking meeting the exact input address and requested cells.
    /// A missing view or a partial intersection describes a candidate only.
    fn image_link(&self, base: u64, read: Option<Span>) -> Option<Link> {
        let (span, writer) = self.select_image(base, read)?;
        if read.is_some_and(|r| span.covers(&r)) {
            return Some(Link::Image { base, id: writer.id });
        }
        Some(Link::ImageOverlapCandidate(ImageOverlapCandidate {
            base,
            id: writer.id,
            slot: writer.slot as u32,
            queue: writer.queue,
            seq: writer.seq,
            packet: writer.packet,
            program: writer.program,
            flip: writer.flip,
        }))
    }

    /// A candidate for a missing display, never proof of a write. Only the exact
    /// address, mip zero and layer zero copied by the presenter count here.
    fn display_refusal(&self, base: u64) -> Option<Walk> {
        let cell = Span { base, lo: 0, hi: 0, first: 0, count: 1 };
        let (_, writer) = self.img.get(&base)?.iter()
            .filter(|(span, _)| span.intersects(&cell)).max_by_key(|(_, r)| r.id)?;
        Some(self.walk(writer))
    }

    /// The command a reader's link leads to (a copy), or how the chain ends.
    fn follow(&self, cur: &Refused) -> Result<Refused, End> {
        match cur.writer {
            Some(Link::Unbooked { addr }) => Err(End::Unbooked(addr)),
            Some(Link::InputUnknown) => Err(End::InputUnknown),
            Some(Link::RangeUnbooked(range)) => Err(End::RangeUnbooked(range)),
            Some(Link::Unknown(None)) => Err(End::Unlinked),
            Some(Link::Read { seen, .. }) => {
                let rs = self.selected_read_writer(cur, &seen).ok_or(End::Unlinked)?;
                self.by_rseq.get(&rs).copied().ok_or(End::Evicted)
            }
            Some(Link::Rseq(rs) | Link::Unknown(Some(rs)) | Link::RangeCandidate { rseq: rs, .. }) => self.by_rseq.get(&rs).copied().ok_or(End::Evicted),
            Some(Link::Blocker { queue, seq, packet } | Link::Booker { queue, seq, packet }) => {
                self.by_command.get(&(queue, seq, packet)).copied().ok_or(End::BlockerUnbooked { queue, seq, packet })
            }
            Some(Link::Image { base, id } | Link::ImageOverlapCandidate(ImageOverlapCandidate { base, id, .. })) => {
                // The retained candidate describes selection at refusal. Following a link still requires the original booking (a copy
                // kept after it was displaced, `retired`, is evidence for the STOP line only).
                self.img.get(&base).and_then(|l| l.iter().find(|(_, e)| e.id == id)).map(|(_, e)| *e).ok_or(End::Overwritten)
            }
            // The same packet number can occur on different queues. A detail without
            // a range or publication stamp cannot identify the writer.
            None => Err(End::Unlinked),
        }
    }

    /// The chain a refusal leads back through: every reader name is followed to the command that wrote its input, with a visited list
    /// and at most `MAX_CHAIN` steps, until a command refused for its own reason (the root) or a named end.
    pub fn walk(&self, r: &Refused) -> Walk {
        let mut steps = vec![*r];
        let same = |a: &Refused, b: &Refused| a.id == b.id && a.slot == b.slot && a.queue == b.queue && a.seq == b.seq && a.packet == b.packet && a.name == b.name;
        let end = loop {
            let cur = steps[steps.len() - 1];
            if !follows_a_writer(&cur) {
                break End::Root;
            }
            if steps.len() > MAX_CHAIN {
                break End::Limit;
            }
            match self.follow(&cur) {
                Ok(next) if steps.iter().any(|s| same(s, &next)) => break End::Cycle,
                Ok(next) => {
                    steps.push(next);
                    if matches!(cur.writer, Some(Link::ImageOverlapCandidate(_) | Link::RangeCandidate { .. })) {
                        break End::Candidate;
                    }
                }
                Err(e) => break e,
            }
        };
        Walk { steps, end }
    }

    /// The chain behind the newest refused stamp over the bytes a memory read saw just before publication (`Link::Read::latest`), for the
    /// nearest step of `main` whose stamp is another command than the one that step follows and than any step `main` already holds. Evidence
    /// for the STOP line only: it selects no writer and is bounded as `walk` is.
    fn latest_walk(&self, main: &Walk) -> Option<(u64, Walk)> {
        let same = |a: &Refused, b: &Refused| a.id == b.id && a.slot == b.slot && a.queue == b.queue && a.seq == b.seq && a.packet == b.packet && a.name == b.name;
        main.steps.iter().find_map(|cur| {
            let Some(Link::Read { seen, latest: Some(rs) }) = cur.writer else { return None };
            if self.selected_read_writer(cur, &seen) == Some(rs) {
                return None;
            }
            let r = self.by_rseq.get(&rs)?;
            if main.steps.iter().any(|s| same(s, r)) {
                return None;
            }
            Some((rs, self.walk(r)))
        })
    }

    fn selected_read_writer(&self, cur: &Refused, seen: &super::issue::seam::LiveRead) -> Option<u64> {
        whole_read_writer(seen, self.issue_latest.get(&cur.id))
            .filter(|stamp| self.by_rseq.contains_key(stamp))
            .or_else(|| earlier_read_writer(seen))
    }

    /// When the issue-time proof moves the main chain to a newer writer,
    /// keep the overwritten writer visible in the report.
    fn earlier_read_walk(&self, main: &Walk) -> Option<(u64, Walk)> {
        main.steps.iter().find_map(|cur| {
            let Some(Link::Read { seen, .. }) = cur.writer else { return None };
            let earlier = earlier_read_writer(&seen)?;
            if self.selected_read_writer(cur, &seen) == Some(earlier) { return None; }
            Some((earlier, self.walk(self.by_rseq.get(&earlier)?)))
        })
    }
}

fn earlier_read_writer(seen: &super::issue::seam::LiveRead) -> Option<u64> {
    if seen.known { seen.detail_stamp.or(seen.first) } else { seen.unknown }
}

fn whole_read_writer(
    seen: &super::issue::seam::LiveRead,
    latest: Option<&super::issue::seam::LiveLatest>,
) -> Option<u64> {
    latest.filter(|entry| seen.known && entry.complete && entry.whole && entry.range == seen.range)
        .and_then(|entry| entry.stamp)
}

/// Epochs of a live engine, the live form of the replay's frames for the bindless table (`bindless::Slots`): a slot a released surface
/// held is handed out again only when every queue has finished the work that could use it. A gfx flip ends an epoch; an epoch is
/// complete when every queue has finished all it had recorded at the end of the NEXT epoch (one whole epoch of grace: a command that
/// read the epoch number just before the flip may still be recording into a batch the snapshot did not count). Without it a live
/// table never recycled a slot: the first level load filled an array (`bindless_array_full`, 12,370 dispatches refused).
#[derive(Default)]
pub(crate) struct Epochs {
    cur: u64,
    waiting: std::collections::VecDeque<(u64, [u64; MAX_QUEUES], u64)>,
}

impl Epochs {
    /// A flip ends epoch `cur`; `snap` is what every queue has recorded so far, `done` what it has finished. Returns the epoch recorded
    /// from now on, and the newest epoch every queue has finished (None: no new one).
    pub(crate) fn end(&mut self, snap: [u64; MAX_QUEUES], done: &dyn Fn(usize) -> u64) -> (u64, Option<u64>) {
        self.end_quiet(snap, 0, done, &|_| true)
    }

    /// [`Epochs::end`] with the engine's record of in-flight consumer calls: `tick` is `Flight::now` at this flip and `quiet(t)` says no
    /// call that began at or before tick `t` is still running. An epoch is complete when, besides the queues' progress, no call that began
    /// before the end of the epoch after it is still running (such a call may hold a slot the epoch released and not have recorded it
    /// yet); the one epoch of grace stays on top.
    pub(crate) fn end_quiet(&mut self, snap: [u64; MAX_QUEUES], tick: u64, done: &dyn Fn(usize) -> u64, quiet: &dyn Fn(u64) -> bool) -> (u64, Option<u64>) {
        self.waiting.push_back((self.cur, snap, tick));
        self.cur += 1;
        let mut complete = None;
        while self.waiting.len() >= 2 && self.waiting[1].1.iter().enumerate().all(|(s, &v)| done(s) >= v) {
            if !quiet(self.waiting[1].2) {
                lockstat::EBR_DEFERRED.fetch_add(1, Ordering::Relaxed);
                break;
            }
            complete = self.waiting.pop_front().map(|(e, _, _)| e);
        }
        (self.cur, complete)
    }
}

/// Guest ranges the game gave back (decommitted) since the engine's last flip, and whether there were too many to keep. The memory
/// manager pushes under its own lock, so this is a leaf lock held for one push or one take, never across a call.
static GONE: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
static GONE_OVERFLOW: AtomicU64 = AtomicU64::new(0);
static GONE_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The most ranges kept between two flips; past it the list is coalesced (`push_gone`), never dropped: `decommit_ranges_dropped` stays 0
/// and `decommit_bytes_widened` counts the gap bytes the coalescing named gone too.
const GONE_MAX: usize = 1 << 16;

/// The game's memory manager gave back guest [base, base+len): a live engine retires the surfaces over it at its next flip
/// (`ImageStore::retire_ranges`). Nothing without a live engine.
pub fn note_decommit(base: u64, len: u64) {
    if !GONE_ON.load(Ordering::Acquire) || len == 0 {
        return;
    }
    let mut g = GONE.lock();
    let widened = push_gone(&mut g, GONE_MAX, (base, base.saturating_add(len)));
    if widened != 0 {
        GONE_WIDENED.fetch_add(widened, Ordering::Relaxed);
    }
}

/// Bytes that were not given back but are named gone because a full list was coalesced over the gap between two ranges.
static GONE_WIDENED: AtomicU64 = AtomicU64::new(0);

/// Adds `range` to `list`, which holds at most `max` ranges. A full list is first merged exactly (sorted, overlapping and touching
/// joined); if that is still more than half of `max`, the smallest gaps between neighbours are joined until it is half, so the sort is
/// paid once per `max / 2` pushes. A range is never lost: joining only makes a range cover more (the surfaces over a gap are retired
/// and rebuilt from memory, never kept as proof over bytes that may be gone). Returns the bytes of gap newly covered.
pub(crate) fn push_gone(list: &mut Vec<(u64, u64)>, max: usize, range: (u64, u64)) -> u64 {
    let mut widened = 0u64;
    if list.len() >= max.max(2) {
        let merged_list = merged(std::mem::take(list));
        *list = merged_list;
        let keep = (max / 2).max(1);
        if list.len() > keep {
            // The (len - keep) smallest gaps are joined (ties at the limit join too, so the result is never above `keep`).
            let mut gaps: Vec<u64> = list.windows(2).map(|w| w[1].0 - w[0].1).collect();
            let skip = list.len() - keep;
            gaps.select_nth_unstable(skip - 1);
            let limit = gaps[skip - 1];
            let mut out: Vec<(u64, u64)> = Vec::with_capacity(max);
            for &(s, e) in list.iter() {
                match out.last_mut() {
                    Some(last) if s - last.1 <= limit => {
                        widened = widened.saturating_add(s - last.1);
                        last.1 = e;
                    }
                    _ => out.push((s, e)),
                }
            }
            *list = out;
        }
    }
    list.push(range);
    widened
}

/// `ranges` sorted by start with overlapping and touching ranges joined: what `ImageStore::retire_ranges` is given.
pub(crate) fn merged(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (s, e) in ranges {
        match out.last_mut() {
            Some(last) if s <= last.1 => last.1 = last.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

/// What the image store asks of the device when it frees retired surfaces: every queue's last use of the image is finished
/// (`imagelife`: the batch values of each queue's last use against each queue's done value).
struct RetireGate<'a> {
    life: &'a ImageLife,
    /// Each queue's finished batch value.
    done: &'a dyn Fn(usize) -> u64,
}

impl super::issue::seam::RetireGate for RetireGate<'_> {
    fn passed(&self, image: vk::Image) -> bool {
        ImageLife::all_passed(&self.life.last_of(image), self.done)
    }

    fn forget(&self, image: vk::Image) {
        self.life.retire(image);
    }
}

/// The CP copies that took the book's write lock (a source a skipped command wrote; `LiveShared::note_copy`). Before round 7 every copy took the world lock.
static COPY_WORLD_TAKES: AtomicU64 = AtomicU64::new(0);

impl LiveShared {
    pub fn new(arena: Arc<LiveArena>, shaders: Arc<dyn ShaderStore>, images: Box<dyn ImageStore>, first_draw: Option<Box<dyn DrawSkip>>, draw_make: DrawMaker) -> Arc<LiveShared> {
        Self::with_images(arena, shaders, StoredImages::Custom(images), first_draw, draw_make, None)
    }

    fn with_images(
        arena: Arc<LiveArena>, shaders: Arc<dyn ShaderStore>, mut images: StoredImages,
        first_draw: Option<Box<dyn DrawSkip>>, draw_make: DrawMaker, texture_lifetime: Option<LiveTextureLifetime>,
    ) -> Arc<LiveShared> {
        let words = arena.words.clone();
        let leaf = first_draw.as_ref().and_then(|d| d.leaf()).unwrap_or_else(|| Arc::new(RenderLeaf::new(Box::new(|_| {}))));
        let flight = Arc::new(Flight::default());
        images.set_live_flight(flight.clone());
        images.set_live_life(arena.life_arc());
        let sparse = Arc::new(super::images::sparse::feed::SparseLane::new());
        let sparse_gate = sparse.with(|feed, _| feed.gate());
        let refusal_census = refusal_census::enabled();
        Arc::new(LiveShared {
            arena,
            shaders,
            images: Mutex::new(Guarded(images)),
            texture_lifetime,
            temporal: Arc::default(),
            resource_cpu_cursor: Mutex::new(super::cpu_writes::windows::stamp()),
            deferred_lookups: Mutex::default(),
            book: LiveBook::default(),
            draw_make,
            spare_draw: Mutex::new(first_draw.map(SendDraw)),
            epochs: Mutex::new(Epochs::default()),
            words,
            rings: OnceLock::new(),
            full_display_trace: std::env::var("DS_LIVE_FULL_CHAINS").as_deref() == Ok("1"),
            display_trace: (std::env::var("DS_LIVE_PRESENT_TRACE").as_deref() == Ok("1")).then(|| {
                let later_input = std::env::var("DS_LIVE_PRESENT_INPUT").ok()
                    .and_then(|v| u64::from_str_radix(v.strip_prefix("0x").unwrap_or(&v), 16).ok()).filter(|v| *v != 0);
                let long = std::env::var("DS_LIVE_FULL_CHAINS").as_deref() == Ok("1");
                Arc::new(Mutex::new(DisplayTrace { later_input, long, ..Default::default() }))
            }),
            dcc_probe: std::env::var("DS_LIVE_DCC_PROBE").as_deref() == Ok("1"),
            dcc_reads: Default::default(),
            dcc_writers: AtomicU64::new(0),
            ring: Mutex::new(RefusedRing {
                census: refusal_census.then(Box::default),
                ..RefusedRing::default()
            }),
            refusal_census,
            leaf,
            draws_refused: Mutex::new(None),
            flight,
            counts: Counts::default(),
            staging: OnceLock::new(),
            sparse,
            sparse_gate,
            sparse_graphics: OnceLock::new(),
            pending_maps: Arc::new(super::images::sparse::host::PendingMaps::default()),
        })
    }

    /// Gives the shared engine its upload queue (once, when the store was made).
    pub fn set_staging(&self, book: Arc<super::images::stagingretire::StagingBook>) {
        let _ = self.staging.set(book);
    }

    /// Before a command of queue `rec`: with more than the budget of staging waiting, the queue's recorded work goes to the device and the command
    /// waits for the oldest waiting value (`StagingBook::relieve`), at a command boundary, outside the image store's lock and with no use of this
    /// command declared. A refusal (the device is lost, the wait did not end) is the recorder's failure by name: the command is refused by it.
    /// Cost: one relaxed load when the budget is not passed.
    fn staging_pressure(&self, rec: &mut SpineRecorder) {
        if let Some(b) = self.staging.get() {
            if b.over() {
                if let Err(n) = b.relieve(rec.slot) {
                    rec.failed.set(Some(n));
                }
            }
        }
    }

    /// The sparse lane: where the images made sparse are followed and the binder (page pool and bind queue) is set.
    pub fn sparse(&self) -> &super::images::sparse::feed::SparseLane {
        &self.sparse
    }

    /// Gives the image store the sparse binder (the page pool and the bind queue over the spine), the change feed's lane and the pending changes: the
    /// store registers its sparse and dense images with the lane, and the lane binds through the same binder. Done once, when the engine is built, on a
    /// device whose offer is usable (`SparseOffer::usable`); without it (`usable` false) there is no binder, and every image with non-resident bytes takes
    /// its named dense route (route C), which the lane and the pending changes still serve (the dense image is zeroed or read again by the game's map events).
    fn attach_sparse(&self, spine: &Arc<Spine>, offer: Option<&super::images::sparse::SparseOffer>) {
        super::images::sparse::host::attach(
            offer, &self.sparse, &self.pending_maps, || spine.clone(),
            |binder, lane, pending| self.lock_images().0.attach_sparse(binder, lane, pending),
        );
    }

    /// The image store has the game's map changes to apply: one relaxed atomic load.
    fn maps_waiting(&self) -> bool {
        self.pending_maps.waiting()
    }

    /// The start of a game submission (`LiveCp::before_submission`): the map changes since the last one reach the sparse images; a replay host counts
    /// the save's `mapchg` ranges instead. Nothing moved: two atomic loads and a slice test, no lock.
    ///
    /// The map work the poll leaves owed is applied here, with the submitting queue's own recorder, inside the same image-store hold that pushed it
    /// (the order of a draw: recorder, then images, then feed). A native engine orders a residency change at the submission boundary and updates
    /// its own records before it records any later command, so no store query ever sees a store-wide "maps pending" flag set. `own` is the calling
    /// queue's recorder; the depth branch below already holds the gfx recorder, which is then the one used (never locked twice). Cost: one recorder
    /// lock per poll that moved (none when nothing moved), and the apply a texture bind would have made, once, earlier.
    fn sparse_submission(&self, spine: &Arc<Spine>, holes: &Arc<Mutex<HoleLog>>, own: &Mutex<SpineRecorder>) {
        use super::images::sparse::feed::KernelLog;
        // The fallback names the store noted (route C, once per image) reach the census: one relaxed atomic load.
        if self.pending_maps.notes_waiting() {
            for why in self.pending_maps.take_notes() {
                TOTALS.note_by(why, 1);
            }
        }
        let host = &self.arena.host;
        let follow = host.sparse_follows_map_log();
        let replay = host.replay_map_changes();
        if follow && replay.is_empty() && !self.sparse_gate.moved(&KernelLog) { return; }
        // The poll advances the gate before it returns its pending work. Keep
        // the image lock through publication so a copy cannot slip between.
        let nonres = |r| Arena::non_resident_spans(&*self.arena, r);
        let gfx = if follow && self.sparse.depth_changes_pending(&KernelLog) {
            self.sparse_graphics.get().and_then(std::sync::Weak::upgrade)
        } else { None };
        // The recorder first, then the images (a draw's order). The gfx branch's recorder is the one lock; the other branch takes the queue's own.
        let mut recorder = follow.then(|| submission_recorder(gfx.as_deref(), own));
        let mut map_store = None;
        let result = if let Some(recorder) = recorder.as_deref_mut() {
            let store = map_store.insert(self.lock_images());
            if gfx.is_some() {
                // The store remains locked until the destination writes are recorded.
                recorder.begin_call();
                let slot = recorder.slot;
                store.0.live_caller(slot);
                let arena = QueueArena::new(&self.arena, spine, slot);
                let mut sink = LiveHoles::new(holes.clone());
                let mut io = Io { arena: &arena, rec: &mut *recorder, holes: &mut sink };
                let mut before = |change: &super::images::sparse::feed::ImageChange| {
                    if store.0.preserve_sparse_depth(&mut io, change) {
                        // A batched bind waits submitted writers. A preserve
                        // batch stranded behind a dependency cannot certify data.
                        let submitted = spine.flush(slot).is_ok_and(|v| spine.submitted_through(slot) >= v);
                        if !submitted {
                            store.0.abandon_sparse_depth();
                        }
                    }
                };
                let result = self.sparse.submission_before_bind(&KernelLog, follow, replay, &nonres, &mut before);
                result.map(|(mut out, notes)| {
                    let (depth, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut out.changes).into_iter().partition(|ch| ch.depth_tracked);
                    out.changes = rest;
                    store.0.apply_sparse_depth(&mut io, &depth);
                    (out, notes)
                })
            } else {
                self.sparse.submission(&KernelLog, follow, replay, &nonres)
            }
        } else {
            self.sparse.submission(&KernelLog, follow, replay, &nonres)
        };
        let Some((out, notes)) = result else { return };
        for (_, why) in &out.refused {
            TOTALS.note_by(why, 1);
        }
        // The game's map and unmap calls reach the image store here, before any command of this submission records: dense images are zeroed or read
        // again from the events, the units that became resident of a sparse image are read from the arena (`images/sparse/remap`).
        // (The text of the capped line is made only while lines are left and this poll brought work: the events it names are moved by the push.)
        let named = (MAP_WORK_LINES.load(Ordering::Relaxed) < MAP_WORK_LINES_MAX && !(out.events.is_empty() && out.changes.is_empty()))
            .then(|| map_work_text(&out.events, out.changes.len()));
        self.pending_maps.push(out.events, out.changes);
        TOTALS.note_by(super::images::name::PRT_CHANGE_LOG_OVERFLOW, notes.overflow);
        TOTALS.note_by(super::images::name::PRT_REPLAY_MAP_CHANGE, notes.replay_units);
        if !self.maps_waiting() { return; }
        match (recorder.as_deref_mut(), map_store.as_mut()) {
            (Some(recorder), Some(store)) => {
                // (The depth branch began its call before it recorded the depth work: that call goes on.)
                if gfx.is_none() { recorder.begin_call(); }
                self.apply_submission_maps(spine, holes, recorder, &mut store.0, named);
            }
            // A replay host did not hold either: take the recorder, then the images, as a draw does.
            _ => {
                let mut recorder = own.lock();
                recorder.begin_call();
                let mut store = self.lock_images();
                self.apply_submission_maps(spine, holes, &mut recorder, &mut store.0, named);
            }
        }
    }

    /// Applies the map work owed with `recorder` (the queue's own, or the gfx one), the image store `images` held by the caller. The scope is a
    /// call of the queue like a consumer's (`Flight`: an image the work replaces is not freed before its copies are recorded). One capped line
    /// per apply (`named` is the poll's own text: its events and changes; none when this apply carried work an earlier poll left).
    fn apply_submission_maps(
        &self, spine: &Arc<Spine>, holes: &Arc<Mutex<HoleLog>>, recorder: &mut SpineRecorder, images: &mut StoredImages, named: Option<String>,
    ) {
        let slot = recorder.slot;
        let _call = InCall::new(&self.flight, slot);
        // (An instance open in this queue's command buffer ends first, for the copies of the work cannot sit inside it.)
        recorder.end_rendering();
        images.live_caller(slot);
        let arena = QueueArena::new(&self.arena, spine, slot);
        let mut sink = LiveHoles::new(holes.clone());
        let mut io = Io { arena: &arena, rec: recorder, holes: &mut sink };
        images.map_work(&mut io);
        // What the apply did (the store leaves it, `ImageStore::map_work` returns nothing): the dense images a change met, and the images a failed phase
        // left not current. Taken always, so no apply's summary is read as a later one's.
        let applied = super::images::sparse::remap::take_map_applied();
        if MAP_WORK_LINES.fetch_add(1, Ordering::Relaxed) < MAP_WORK_LINES_MAX {
            crate::info!("NFRAME LIVE map_work site=submission q{slot} {} {}", named.as_deref().unwrap_or("events=0 changes=0 carried=true"), applied.text());
        }
    }

    /// Gives the shared engine its refusal rings (once, when the device made them).
    pub fn set_rings(&self, rings: Arc<LiveRings>) {
        let _ = self.rings.set(rings);
    }

    /// The refusal ring a consumer call records with: the address the resolver and the programs' refusal sites append at, the command gates
    /// and the notes for image tables (`Ctx::ring`, `Ctx::gates`, `Ctx::notes`). Taken at the start of the call: the ring that was current
    /// then stays unread until every call that began in its epoch is done (`end_epoch`). Without rings the context is as it was (no ring).
    /// Cost: one read lock and two reference counts.
    fn arm(&self, cx: &mut Ctx<'_>) {
        if let Some(r) = self.rings.get() {
            let g = r.current();
            cx.ring = g.addr;
            cx.notes = Some(g.notes);
            cx.gates = g.gates;
        }
    }

    /// The image store for one method (a try first; the wait is timed when another queue holds it).
    fn lock_images(&self) -> lockstat::Timed<'_, parking_lot::MutexGuard<'_, Guarded>> {
        self.book.stats.img.mutex(&self.images)
    }

    /// A draw lane for a queue that draws for the first time: the gfx queue takes the one `install` made (the engine's, it records on the
    /// gfx spine, sharing the rendering-instance leaf of the recorders); any other queue's lane is a new one that only skips by name.
    fn draw_lane(&self, gfx: bool) -> Result<Box<dyn DrawSkip>, String> {
        self.counts.draw_lanes.fetch_add(1, Ordering::Relaxed);
        if gfx {
            if let Some(SendDraw(l)) = self.spare_draw.lock().take() {
                return Ok(l);
            }
        }
        (self.draw_make)()
    }

    /// Drop flip-local reporting detail. A display flip supplies no evidence
    /// about the outstanding writers in either book.
    fn flip(&self) -> bool {
        let had = {
            let mut b = self.book.write();
            let had = b.unknown > 0;
            b.first = None;
            b.clear_log();
            self.words.flip();
            had
        };
        note_flip_stats();
        had
    }

    /// After a consumer call of queue `slot`: the call's notes (ranges a refused or skipped command would have written, a command that
    /// may have written anywhere) go on the shared book and to the word book, stamped with the next record sequence, in ONE write take of the
    /// book: the stamp order is the book order, and the call's notes appear all at once (and before the call's batch can be submitted: the
    /// queue's own thread submits it, after the call). A call that added nothing costs the arena's fresh-write check and two compares.
    ///
    /// Exact native outputs replace older notes on the same queue over the
    /// bytes they actually write. Current-call refusals stay.
    ///
    /// Returns the stamp when the call added a note or an unknown writer (what the refused-command ring is keyed by).
    fn publish(&self, delta: &Unrun, slot: usize, spine: &Spine) -> Option<Fed2> {
        let noted = !delta.log.is_empty() || delta.unknown > 0 || delta.ranged > 0;
        if !noted {
            self.cut_fresh();
            return None;
        }
        // Read the history before the book is taken: the image store and the
        // book are never held together.
        let planned = self.plan_destinations(delta);
        let booked = planned.is_some().then(|| delta.destination_set.map(|(at, _)| at)).flatten();
        let fed = {
            let mut b = self.book.write();
            self.publish_into(&mut b, delta, slot, spine, planned)
        };
        // A narrowing may have finished between the read and the install.
        if let Some(booked) = booked {
            self.refresh_destinations(|at| at == booked);
        }
        fed
    }

    /// The remaining possible stores of a command booked with its complete
    /// output list, when the call raised exactly that one unknown writer.
    fn plan_destinations(&self, delta: &Unrun) -> Option<Option<Vec<super::resource::Backing>>> {
        let (at, outputs) = delta.destination_set?;
        if delta.unknown != 1 || delta.ranged != 0 { return None; }
        self.destination_runs(at, Some(outputs)).ok()
    }

    /// `publish` with the book's write lock held by the caller.
    fn publish_into(
        &self, book: &mut Unrun, delta: &Unrun, slot: usize, spine: &Spine,
        planned: Option<Option<Vec<super::resource::Backing>>>,
    ) -> Option<Fed2> {
        let fresh = self.arena.take_fresh();
        let unknown = delta.unknown > 0 || delta.ranged > 0;
        let noted = !delta.log.is_empty() || unknown;
        let stamp = noted.then(|| spine.next_rseq());
        // A destination with no known runs may have written anywhere (a blanket writer): it counts as the book's first unknown writer below.
        let blanket = matches!(planned, Some(None));
        let tracked = if let (Some((at, _)), Some(stamp), Some(runs)) = (delta.destination_set, stamp, planned)
            && !book.destinations.contains_key(&at)
        {
            self.book.mark_destinations(true);
            book.destinations.insert(at, super::issue::seam::LiveDestination { stamp, slot, runs });
            true
        } else {
            false
        };
        if !noted {
            self.words.replace_written(&fresh);
        }
        if !tracked && delta.unknown > 0 && book.unknown == 0 {
            book.live_first_rseq = stamp;
        } else if tracked && blanket && delta.unknown > 0 && book.unknown == 0 && book.live_first_rseq.is_none() {
            // (L1) The first blanket writer is where the count form and the address-0 form of a reader's refusal link to. It keeps the first
            // one: a later blanket writer does not take its place.
            book.live_first_rseq = stamp;
        }
        // Keep the first publication over a byte for exactly the lifetime of
        // the shared ranges. Only refused notes pay for indexing in probe mode.
        if let Some(stamp) = stamp && noted && (cfg!(test) || writer_probe_enabled()) {
            let sources = book.live_sources.get_or_insert_with(Default::default);
            for &(s, e, _, image) in &delta.log {
                sources.first.note_source(s, e, stamp);
                if !image {
                    sources.first_buffer.note_source(s, e, stamp);
                }
                sources.stamps.push(stamp);
            }
        }
        book.note_argument_refusals(slot, delta);
        book.absorb_live(delta, tracked);
        self.book.mark();
        let stamp = stamp.filter(|_| noted)?;
        // A second dependency, separate from the dispatch arguments. Resolve it before
        // note_all can cover the word with the current command's own refusal.
        let blocked_store = delta.live_blocked_store.map(|addr| {
            (addr, self.words.look(addr, 4).refused.map(|(rs, _)| rs))
        });
        self.words.publish(&fresh, delta.log.iter().map(|&(start, end, _, _)| (start, end)), stamp, slot, unknown && !tracked);
        // An old dynamic binding that ran without a resolved destination
        // cannot authorize host reads merely because its batch completed.
        let cause = delta.why.keys().next().copied().or(
            (delta.ranged > 0).then_some("desc_gpu_written_store"),
        );
        // (What the call would have written: its first range and how many it added to the unrun book, for the host's book of commands.)
        let would = delta.log.first().map(|&(s, e, _, _)| (s, e));
        let ranges = delta.log.len().min(u32::MAX as usize) as u32;
        Some(Fed2 { stamp, cause, would, ranges, blocked_store })
    }

    /// The record sequence of the first command that may have written anywhere (an unknown writer or a blanket destination), while one is on the
    /// book. One read take of the shared book; none while it is empty.
    fn first_unknown_writer(&self) -> Option<u64> {
        if self.book.is_clear() {
            return None;
        }
        let g = self.book.book.read();
        let blanket = g.destinations.values().any(|writer| writer.runs.is_none());
        (g.unknown > 0 || blanket).then_some(g.live_first_rseq).flatten()
    }

    fn look_refusals(&self, addr: u64, len: u64) -> super::submit::waits::Book {
        self.book.look_with_destinations(GuestRange { base: addr, len }, || (self.words.look(addr, len), ())).0
    }

    fn destination_runs(&self, at: At, expected: Option<usize>) -> Result<Option<Vec<super::resource::Backing>>, &'static str> {
        let mut runs = None;
        self.live_history(&mut |history| {
            runs = Some(history.destination_runs(at, expected)?);
            Ok(())
        })?;
        runs.ok_or("resource_destination_unproven")
    }

    /// Native writes made outside a consumer call (CP words, copies and fills the queue recorded) cut the notes they cover at once. A
    /// relaxed load when there are none (the word book's lock is a leaf).
    fn cut_fresh(&self) {
        self.words.replace_written(&self.arena.take_fresh());
    }

    /// Books the command a consumer call was, after the call: its notes go on the books (`publish`), then the ring entry for the notes it made
    /// on the word book (keyed by the stamp of `publish`), the book of surfaces for each surface it fetched for writing or would have written
    /// (`attempts`, what the store listed for this queue's call; `skipped`: the command did not run, or raised a hole), and the writer link of
    /// a reader refusal. `first`: the first hole it raised (name, detail, address), if any; `fallback` names it when it raised none. A call
    /// that ran and made no note books nothing: the cost is `publish`'s compares. A refused call costs one lookup of the word book and one of
    /// the book of surfaces for a reader, and one insert per surface.
    #[allow(clippy::too_many_arguments)]
    fn book_command(&self, attempts: &[Span], written: &[Span], delta: &Unrun, slot: usize, spine: &Spine, at: Option<&At>, command: refusal_census::Command, first: Option<First>, fallback: &'static str, skipped: bool, read: Option<DrawRead>) {
        let first = first.map(|mut f| {
            match read {
                Some(DrawRead::Image(span)) => { f.addr = span.base; f.span = Some(span); }
                Some(DrawRead::Memory(range)) => f.addr = range.base,
                None => {}
            }
            f
        });
        let refused = skipped || first.is_some();
        // The colour pass's note of the commands behind a refused attachment load goes to the census when the command's first hole is that image's.
        // Always taken, so it never outlives its command. Cost: one thread-local byte read.
        if LOAD_ROOTS_NOTED.get() {
            LOAD_ROOTS_NOTED.set(false);
            if let (Some(held), Some(at), Some(f)) = (LOAD_ROOTS.take(), at, first)
                && refused && is_image_contents_name(f.name) && f.addr == held.base
            {
                refusal_census::note_image_roots(*at, held.base, &held.keys[..held.count], None);
            }
        }
        if (delta.unknown > 0 || delta.ranged > 0) && self.arena.host.device_writes_wanted() {
            let bucket = if delta.ranged > 0 { 2 } else if delta.unbounded > 0 || delta.reach.len() == 0 { 1 } else { 0 };
            super::lr::carry::source(bucket, || {
                let (q, seq, pc) = at.map_or((CP_QUEUE, Unrun::NO_CMD, 0), |a| (a.queue, a.seq, a.packet));
                let mut reach = delta.reach.ranges();
                reach.truncate(8);
                format!("q={q} seq={seq} pc={pc:#x} program={:016x} first={:?} refusal={} unknown={} unbounded={} ranged={} spans={} reach={reach:x?}",
                    command.program(), delta.first, first.map_or(fallback, |f| f.name), delta.unknown, delta.unbounded, delta.ranged, delta.reach.len())
            });
        }
        if delta.unknown > 0 || delta.ranged > 0 {
            self.arena.mem.lock().clips.lose_all();
        } else if delta.ranges.len() != 0 || delta.images.len() != 0 {
            let mut m = self.arena.mem.lock();
            for (lo, hi) in delta.ranges.ranges().into_iter().chain(delta.images.ranges()) { m.clips.cut(lo, hi); }
        }
        self.tell_host(written, delta);
        // A reader's input is looked up on the word book before this call's own notes go on it (`publish`): the call may write what it
        // read, and its own note must not be named as the writer of its input. (Leaf lock, one read.)
        let reader = refused && first.is_some_and(|f| is_reader(f.name));
        // A refusal of any other name whose read the history refused under a blocking writer names it too: the chain follows that command, so the
        // readers the census books as derived (`visibility.rs` keeps the blocker for a read no reader names) are followed here as well. The note is
        // the reader's own (its command and the hole's address). A `texture_dcc` hole follows the command that booked its metadata instead.
        let blocked = first.filter(|f| refused && !reader && f.name != super::images::name::TEXTURE_DCC).and_then(|f| {
            let (queue, seq, packet) = refusal_census::take_blocker(at?, f.addr)?;
            Some(Link::Blocker { queue, seq, packet })
        });
        let t = reader.then(std::time::Instant::now);
        let input = first.filter(|_| reader).and_then(|f| {
            // The resource history refused this read under a blocking writer and named it (`live/visibility.rs`): the chain follows that command.
            if f.name == refusal::UNRUN_WRITER_READ
                && let Some(at) = at
                && let Some((queue, seq, packet)) = refusal_census::take_blocker(at, f.addr)
            {
                return Some(Link::Blocker { queue, seq, packet });
            }
            if delta.live_count_detail && f.name == refusal::UNRUN_WRITER_READ {
                // The hole address here is the packet, not a data read.
                return Some(Link::Unknown(delta.live_first_rseq));
            }
            if let Some(DrawRead::Memory(range)) = read {
                let latest = self.words.look(range.base, range.len).refused.map(|(rs, _)| rs);
                if let Some(&seen) = delta.live_read.get().filter(|seen| seen.range == range) {
                    let stamp = if seen.known { seen.detail_stamp.or(seen.first) } else { seen.unknown };
                    return Some(if stamp.is_some() { Link::Read { seen, latest } } else { Link::RangeUnbooked(range) });
                }
                return Some(latest.map_or(Link::RangeUnbooked(range), |rseq| Link::RangeCandidate { range, rseq }));
            }
            // A screen area identifies the draw's output. It cannot identify the input
            // of a packet-addressed hole, and a four-byte word lookup at the PC cannot either.
            if read.is_none() && f.span.is_none_or(|s| s.base != f.addr) && (f.addr == 0 || at.is_some_and(|a| a.packet == f.addr)) {
                // (M5) A reader named by no data address (address 0, or the packet) refused because a writer of unknown extent is booked
                // links to the first one: it is derived of it. With none booked it stays `InputUnknown`.
                if f.name == refusal::UNRUN_WRITER_READ
                    && let Some(first) = self.first_unknown_writer()
                {
                    return Some(Link::Unknown(Some(first)));
                }
                return Some(Link::InputUnknown);
            }
            if !is_memory_reader(f.name) {
                return None;
            }
            if is_memory_reader(f.name) && let Some(&seen) = delta.live_read.get()
                && seen.range.base == f.addr
            {
                let latest = self.words.look(f.addr, seen.range.len).refused.map(|(rs, _)| rs);
                return Some(Link::Read { seen, latest });
            }
            let args = delta.live_count_detail && f.name == refusal::INDIRECT_ARGS_UNRUN_WRITER;
            let (base, len) = (f.addr, if args { 12 } else { 4 });
            let words = self.words.look(base, len);
            // (L1) No refused note over the bytes: a blanket writer (a destination with no runs) may still be what the read waits for. The same
            // look the waits make stamps it into `unknown`; a stamp the word book does not hold is the destination's.
            let blanket = || {
                let with = self.book.look_with_destinations(GuestRange { base, len }, || (words, ())).0;
                with.unknown.iter().zip(words.unknown.iter()).filter(|(w, n)| w > n).map(|(w, _)| *w).max()
            };
            words.refused.map(|(rs, _)| Link::Rseq(rs))
                .or_else(|| blanket().map(Link::Rseq))
                .or_else(|| args.then_some(Link::Unknown(delta.live_first_rseq)))
        });
        // This is an independent observation. A matching base does not establish
        // that the image booking and the memory check name the same writer.
        let texture_memory = delta.live_texture_memory.get().copied()
            .filter(|seen| first.is_some_and(|f| refused && f.name == hole::READ_BEFORE_WRITE && f.addr == seen.range.base))
            .map(|seen| TextureMemoryReceipt {
                seen,
                prepublish_overlap: self.words.look(seen.range.base, seen.range.len).refused.map(|(stamp, _)| stamp),
            });
        // Who owns the read's bytes on the word book before this call's notes go on it, only when the newest stamp over them is another
        // command than the one the chain follows (an older writer may have been overwritten). At most sixteen word looks.
        let owners = match input {
            Some(Link::Read { seen, latest: Some(latest) }) => {
                let followed = if seen.known { seen.detail_stamp.or(seen.first) } else { seen.unknown };
                (followed != Some(latest)).then(|| ReadOwners::scan(&self.words, seen.range, followed))
            }
            _ => None,
        };
        // The newest refused publication over the same bytes as the read was issued (the issue-time `LiveLatest`, kept across flips): a
        // receipt only where it is another command than the followed one, or where the index lost track. The read's own range only.
        let issue_latest = match input {
            Some(Link::Read { seen, .. }) => delta.live_latest.get().copied()
                .filter(|l| l.range == seen.range && (!l.complete || l.stamp.is_some_and(|s| Some(s) != earlier_read_writer(&seen)))),
            _ => None,
        };
        debug_assert!(delta.destination_set.is_none_or(|(booked, _)| at == Some(&booked)));
        let input = input.or(blocked);
        let fed = self.publish(delta, slot, spine);
        if !written.is_empty() {
            // (Work this call recorded over a part a refused writer was booked for: that booking ends, before the call books its own.)
            let mut ring = self.ring.lock();
            for w in written {
                ring.clear_written(w);
            }
        }
        // A `texture_dcc` hole of a texture made `ProducerBooked` is derived from the command that booked its metadata: the image store keeps that
        // command's key by the texture's base (`dcc_booked_by`). One lock and one map lookup per such refusal, none otherwise.
        let booker = first.filter(|f| refused && f.name == super::images::name::TEXTURE_DCC).and_then(|f| self.lock_images().0.texture_booker(f.addr));
        self.book_ring(fed, input, (texture_memory, owners, issue_latest), t, attempts, slot, at, command, first, fallback, refused, booker);
    }

    /// Tells the game side what the call wrote or was booked to write: the ranges and images its skipped commands would have written, a write
    /// of unknown extent (an unknown writer, or a command that ran and wrote memory the CPU cannot bound), and the guest memory of each surface
    /// it recorded a write into (a surface no store holds any more is a write of unknown extent). Only when the host keeps them
    /// (`Host::device_writes_wanted`: one call otherwise, no lock and no allocation).
    fn tell_host(&self, written: &[Span], delta: &Unrun) {
        let host = &self.arena.host;
        if !host.device_writes_wanted() {
            return;
        }
        if delta.ranges.len() > 0 {
            for (s, e) in delta.ranges.ranges() {
                host.device_wrote(s, e);
            }
        }
        if delta.images.len() > 0 {
            for (s, e) in delta.images.ranges() {
                host.device_wrote(s, e);
            }
        }
        if delta.unknown > 0 || delta.ranged > 0 {
            host.device_wrote_unknown();
        }
        if !written.is_empty() {
            let held = self.lock_images().0.held_ranges();
            for w in written {
                match held.iter().find(|&&(s, len)| s <= w.base && w.base - s < len) {
                    Some(&(s, len)) => host.device_wrote(s, s.saturating_add(len)),
                    None => {
                        super::lr::carry::source(4, || format!("lost surface={:#x}", w.base));
                        host.device_wrote_unknown();
                    }
                }
            }
        }
    }

    /// The booking of `book_command` once the call's notes are published (`input`: a range lookup or a gap,
    /// `t`: the clock of a reader's look).
    #[allow(clippy::too_many_arguments)]
    fn book_ring(&self, fed: Option<Fed2>, input: Option<Link>, (texture_memory, owners, issue_latest): (Option<TextureMemoryReceipt>, Option<ReadOwners>, Option<super::issue::seam::LiveLatest>), t: Option<std::time::Instant>, attempts: &[Span], slot: usize, at: Option<&At>, command: refusal_census::Command, first: Option<First>, fallback: &'static str, refused: bool, booker: Option<u64>) {
        let booked = fed.is_some() || (refused && !attempts.is_empty());
        let observe = refused && self.refusal_census;
        if !booked && !observe {
            return;
        }
        let reader = t.is_some();
        // (The name: the first hole the command raised; else the cause of the unknown writer it raised; else what the caller calls it.)
        let (name, detail, addr) = first.map_or((fed.and_then(|f| f.cause).unwrap_or(fallback), None, 0), |f| (f.name, f.detail, f.addr));
        let (queue, seq, packet) = at.map_or((CP_QUEUE, Unrun::NO_CMD, 0), |a| (a.queue, a.seq, a.packet));
        let mut r = Refused {
            blocked_store: fed.and_then(|f| f.blocked_store),
            slot,
            queue,
            seq,
            packet,
            program: command.program(),
            name,
            detail: refusal_census::BookingDetail::new(detail),
            id: 0,
            addr,
            flip: crate::gpu::FRAMES.load(Ordering::Relaxed),
            writer: None,
            would: fed.and_then(|f| f.would),
            ranges: fed.map_or(0, |f| f.ranges),
            cause: fed.and_then(|f| f.cause),
        };
        let bases: &[Span] = if refused { attempts } else { &[] };
        let mut ring = self.ring.lock();
        let mut edge = None;
        let mut cover = None;
        if let (true, Some(f)) = (reader, first) {
            r.writer = if input.is_none() && is_image_reader(name) {
                // (A reader of an image names the levels and layers it read, `Hole::span`; one that names only the first level nothing
                // proved, `Hole::detail`, is matched on that level alone.)
                let read = f.span.filter(|s| s.base == f.addr).or_else(|| {
                    let l = if name == hole::READ_BEFORE_WRITE || name == hole::IMAGE_CONTENTS_UNPROVEN { f.detail } else { None };
                    l.map(|l| Span { base: f.addr, lo: l, hi: l, first: 0, count: u32::MAX })
                });
                // (The selection is copied here, under the lock that made it, so what the STOP line says of it does not rest on the book of
                // surfaces still holding the booking later.)
                edge = ring.image_edge(f.addr, read);
                cover = ring.image_cover(f.addr, read);
                ring.image_link(f.addr, read).or(Some(Link::Unbooked { addr: f.addr }))
            } else {
                input
            };
        } else if let Some(link @ Link::Blocker { .. }) = input {
            // (A refusal of another name that the history refused under a blocker: derived from it, `follows_a_writer`.)
            r.writer = Some(link);
        }
        // (The texture's hole names its booked writer when the ring holds that command: derived from it, no longer a root.)
        if r.writer.is_none() && r.name == super::images::name::TEXTURE_DCC && let Some(cmd) = booker {
            r.writer = ring.booker_link(cmd, at.map(|a| (a.queue, a.seq)));
        }
        if observe {
            refusal_census::observe(&mut ring, booked, command, &mut r);
        }
        if !booked {
            return;
        }
        // The root of a reader's hole, once per (name, address): the live line `hole ...` carries no root, so this names it (FL6-13).
        // Cost: for a refused reader only, one set lookup; the walk (at most `MAX_CHAIN` steps) runs for a new key alone.
        if reader && first.is_some() && is_reader(name) {
            match ROOT_LINES.lock().want(name, addr) {
                RootWant::Print => {
                    let walk = ring.walk(&r);
                    crate::info!("NFRAME LIVE {}", root_line(&r, &walk));
                    if self.display_trace.is_some() { trace_home_via(&walk); }
                }
                RootWant::Capped(n) => TOTALS.note(n),
                RootWant::Seen => {}
            }
        }
        ring.book(fed.map(|f| f.stamp), r, bases);
        if let Some(edge) = edge {
            let id = ring.next_id;
            ring.keep_edge(id, edge);
        }
        if let Some(cover) = cover {
            let id = ring.next_id;
            ring.keep_cover(id, cover);
        }
        if let Some(receipt) = texture_memory {
            if ring.texture_memory.len() >= TEXTURE_MEMORY_CAP {
                ring.texture_memory.pop_first();
            }
            let id = ring.next_id;
            ring.texture_memory.insert(id, receipt);
        }
        // (Under the same take of the lock as the booking: `next_id` is this reader's booking number.)
        if let Some(o) = owners {
            if ring.read_owners.len() >= READ_OWNERS_CAP {
                ring.read_owners.pop_first();
            }
            let id = ring.next_id;
            ring.read_owners.insert(id, o);
        }
        if let Some(l) = issue_latest {
            if ring.issue_latest.len() >= ISSUE_LATEST_CAP {
                ring.issue_latest.pop_first();
            }
            let id = ring.next_id;
            ring.issue_latest.insert(id, l);
        }
        if let Some(t) = t {
            LINKS.fetch_add(1, Ordering::Relaxed);
            LINK_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    /// The gfx queue's flip ends an epoch: the bindless table records into the next one, and the slots released in epochs every queue has
    /// finished (and no consumer call that began before the epoch's end is still running, `Flight`) are handed out again. Per flip: one lock
    /// of each queue's batch state, the epoch list and the table.
    fn end_epoch(&self, spine: &Spine) {
        let snap: [u64; MAX_QUEUES] = std::array::from_fn(|s| spine.recorded_through(s));
        let tick = self.flight.now();
        let (cur, complete) = self.epochs.lock().end_quiet(snap, tick, &|s| spine.done_value(s), &|t| self.flight.clear(t));
        // The windows' lifecycle pass (`winhost`): drops the cold windows under pressure, frees those whose epoch is complete.
        self.arena.win.end_epoch(cur, complete, spine.fatal().is_some());
        // The refusal ring of the epoch that ended is retired and the next one is current; the rings of the epochs that are complete are read
        // (the holes the resolver and the programs' refusal sites named are counted and logged as every hole is) and given back.
        if let Some(rings) = self.rings.get() {
            rings.rotate(cur.saturating_sub(1));
            if let Some(e) = complete {
                for h in rings.drain(e) {
                    note_ring_hole(&h);
                }
            }
        }
        if let Some(mut table) = super::bindless::existing() {
            table.set_frame(cur);
            if let Some(e) = complete {
                table.complete_through(e);
            }
        }
        // Retired surfaces whose last use every queue has finished (and no call that could hold them is running) are freed (VkImage, views,
        // memory): one take of the image store per flip and one pass over the retired list.
        let done = |s: usize| spine.done_value(s);
        let gate = RetireGate { life: self.arena.life(), done: &done };
        let gone = std::mem::take(&mut *GONE.lock());
        let mut g = self.lock_images();
        if !gone.is_empty() {
            // Surfaces over memory the game gave back are retired (their views leave the table, the image is freed once the queues are
            // done with it).
            let gone = merged(gone);
            self.words.forget(&gone);
            g.0.retire_ranges(&gone);
        }
        g.0.reap(&gate);
        drop(g);
        // The upload staging the queues have finished is freed (the store has just handed over what its last call held).
        if let Some(b) = self.staging.get() {
            b.reap();
        }
    }

    /// What the unrun book says of the word at `addr`: `refused_writer=` the command (seq) a skipped or refused command noted a
    /// write over it, `unknown_writers=` how many skipped commands since the last flip may have written anywhere. A report waits for
    /// the book a short while, not for ever. The waiting queue holds no lock and is stalled anyway; a report comes at most every few
    /// seconds per waiting queue.
    fn wait_note(&self, addr: u64) -> String {
        let Some(u) = self.book.book.try_read_for(std::time::Duration::from_millis(400)) else { return "unrun_book=busy".into() };
        let cover = u.log.iter().rev().find(|&&(s, e, _, _)| s <= addr && addr < e).map(|&(_, _, c, _)| c);
        format!(
            "refused_writer={} ranges_cover={} unknown_writers={} first_unknown={}",
            cover.map_or("none".to_string(), |c| if c == Unrun::NO_CMD { "cp_op".to_string() } else { c.to_string() }),
            u.ranges.overlaps(addr, addr + 4),
            u.unknown,
            u.first.unwrap_or("none")
        )
    }

    /// Notes a range the stream does not hold on the book (a CP operation that was not recorded).
    fn note_unrecorded(&self, r: GuestRange, slot: usize, spine: &Spine, why: &'static str) {
        let mut delta = Unrun { cmd: Unrun::NO_CMD, ..Unrun::default() };
        delta.note(r);
        self.book_command(&[], &[], &delta, slot, spine, None, refusal_census::Command::Cp, None, why, true, None);
    }

    /// A CP copy of `src` to `dst` was recorded. A source that a refused or skipped command is known to have written holds
    /// what that command would have made, not what the device will copy: the destination is noted as written by an unrun
    /// command (a CP operation, `Unrun::NO_CMD`), so every later reader of it, a wait included, sees it. (Unknown writers are
    /// not carried through copies: they would put every copy of the frame on the book.)
    ///
    /// The question "has a skipped command written the source" is asked of the word book first (its own leaf lock, shared with the
    /// readers): a copy of a source nothing skipped wrote, which is nearly every copy, takes no book lock at all. The word book holds
    /// every range the unrun book was given (`publish_into`, in the same write take as the note), so a "no" from it is the unrun book's
    /// "no"; past an overflow it says "yes" and the unrun book answers (`WordBook::covers`).
    fn note_copy(&self, src: GuestRange, dst: GuestRange, slot: usize, spine: &Spine) -> bool {
        let word = self.look_refusals(src.base, src.len);
        if word.refused.is_none() && word.unknown.iter().all(|&stamp| stamp == 0) {
            return true;
        }
        COPY_WORLD_TAKES.fetch_add(1, Ordering::Relaxed);
        let mut b = self.book.write();
        if !b.covers_known(src) && b.destination_stamp(src, true).is_none() {
            return true;
        }
        let mut delta = Unrun { cmd: Unrun::NO_CMD, ..Unrun::default() };
        delta.note(dst);
        let fed = self.publish_into(&mut b, &delta, slot, spine, None);
        self.book_ring(fed, None, (None, None, None), None, &[], slot, None, refusal_census::Command::Cp, None, refusal_census::COPY_OF_UNRUN_SOURCE, true, None);
        false
    }

    /// The `NFRAME LIVE LOCKS` row: the short locks that replaced the world lock, what each queue's calls count, and what the engine refused
    /// or deferred for being a shared engine. `world_takes` is 0 by construction (there is no world lock). All of it is counted always (a take
    /// is one relaxed add; the waits are timed where a thread blocks anyway, `flipstats`).
    fn locks_row(&self) -> String {
        let flips = self.counts.flips.load(Ordering::Relaxed);
        let flip_us = self.counts.flip_us.load(Ordering::Relaxed);
        let flip_ms_mean = if flips == 0 { 0.0 } else { flip_us as f64 / flips as f64 / 1000.0 };
        let st = &self.book.stats;
        let mut rec = String::new();
        for s in 0..MAX_QUEUES {
            let n = self.counts.calls[s].load(Ordering::Relaxed);
            if n != 0 {
                rec.push_str(&format!(" rec_calls_q{s}={n}"));
            }
        }
        format!(
            "NFRAME LIVE LOCKS world_takes=0 {} {} {} flips={flips} flip_ms_mean={flip_ms_mean:.3}{rec} ebr_deferred={} draw_lanes_made={}",
            st.img.text("img"),
            st.book_r.text("book_r"),
            st.book_w.text("book_w"),
            lockstat::EBR_DEFERRED.load(Ordering::Relaxed),
            self.counts.draw_lanes.load(Ordering::Relaxed)
        )
    }

    /// One consumer call of the queue (one relaxed add; no clock is read for it).
    fn call_time(&self, slot: usize) {
        self.counts.calls[slot].fetch_add(1, Ordering::Relaxed);
    }
}

/// The image store behind its own short lock, as one queue's [`ImageStore`]: every method takes the lock, forwards to the store and
/// lets go (the lock is held for one method, never across a consumer call). A surface another queue's reshape replaces while this queue's
/// call holds it is not refused here: the reshape is ordered on the GPU (the copy waits for every queue's recorded use of the old image),
/// the old image is buried, and a later use of it by this call is refused by name (`surface_used_after_reshape`, `imagelife`). The queue's
/// recorder is the caller's own (`Io`), so a method that records takes this lock inside the recorder's.
pub struct LockedImages {
    shared: Arc<LiveShared>,
    slot: usize,
    /// The call fetched a surface (the store lists the ones it fetched for writing, `take_attempted`).
    fetched: bool,
    /// The call named a surface a refused or skipped writer would have written (the store lists it for the host's book).
    touched: bool,
    /// The surface spans the last finished call fetched for writing or would have written, and the ones its recorded work went into
    /// (`ImageStore::take_attempted`; two buffers, reused).
    attempts: Vec<Span>,
    wrote: Vec<Span>,
    /// Rule P1's arming of this queue's dispatch (`ImageStore::refill_overwrite`) when the store asked for the rectangles (a cell of the view is
    /// owed a refill): the T# and the rectangles. The one store is shared by every queue and its lock is let go between calls, so the store's own
    /// `armed` list (taken by the next bind of any queue) is never left set across calls: this queue arms it again, under the same lock, right before
    /// the bind that is meant to take it (`texture`, `texture_used`). None while nothing is owed (the common case: nothing is kept).
    armed: Option<([u32; 8], Vec<(u32, super::images::CoverRect)>)>,
    /// The command (`At::cmd`) this queue's consumer call serves (`Unrun::NO_CMD` outside one): every method that books a write tells the
    /// store this and the queue's slot first, under the lock it takes for that method (another queue's call may have set both since).
    cmd: u64,
    occurrence: Option<At>,
}

impl LockedImages {
    fn publish_initializations(
        &self, io: &mut Io<'_>, writes: Vec<Vec<super::resource::RecordedWrite>>, sources: Vec<vk::Image>,
    ) -> Result<(), &'static str> {
        let result = writes.into_iter().try_for_each(|mut writes| {
            io.rec.publish_resource_writes(&mut writes, None, &mut Vec::new()).map(|_| ())
        });
        if !sources.is_empty() {
            let mut g = self.shared.lock_images();
            if let StoredImages::Native(images) = &mut g.0 {
                for source in sources {
                    images.retire_resource_image(source);
                }
            }
        }
        result
    }

    fn bind_live_texture(
        &mut self, io: &mut Io<'_>, tsharp: &[u32; 8], write: bool, uses: Option<ImageUses>,
    ) -> Result<Surface, &'static str> {
        let used = uses.unwrap_or_default();
        if let Some(at) = self.occurrence
            && used.compared && !write && self.shared.arena.resource_providers.get().is_some()
        {
            use super::resource::{Access, Dependency};
            let spec = super::images::texture_spec_view(tsharp, false, used, false)?;
            let op = io.rec.begin_resource_operation(at, 0)?;
            let access = Access::Gpu { op, usage: Use::Read };
            let staged = {
                let mut g = self.shared.lock_images();
                self.caller(&mut *g.0);
                if self.shared.maps_waiting() {
                    g.0.map_work(io);
                }
                match &mut g.0 {
                    StoredImages::Native(images) => images.stage_parked_depth_comparison(io, &spec, used, access, None)?,
                    StoredImages::Custom(_) => None,
                }
            };
            if let Some(staged) = staged {
                let order = io.arena.queue_order()?;
                for source in &staged.sources {
                    if let Some(writer) = source.writer
                        && order.dependency(writer, access).map_err(|stop| stop.0)? != Dependency::Ready
                    {
                        return Err("resource_transfer_dependency_pending");
                    }
                }
                let mut g = self.shared.lock_images();
                self.caller(&mut *g.0);
                if self.shared.maps_waiting() {
                    return Err("resource_maps_pending");
                }
                #[allow(irrefutable_let_patterns)]
                let StoredImages::Native(images) = &mut g.0 else {
                    return Err("resource_image_inactive");
                };
                let result = images.restore_parked_depth_comparison(staged);
                return Self::fetched(&mut self.fetched, result);
            }
        }
        if let (Some(provider), Some(at)) = (self.shared.texture_lifetime, self.occurrence)
            && tsharp[6] & super::images::DCC_ENABLE != 0 && !used.compared
        {
            if self.shared.maps_waiting() {
                let mut g = self.shared.lock_images();
                self.caller(&mut *g.0);
                g.0.map_work(io);
            }
            let cpu = &self.shared.arena.resource_providers()?.cpu;
            let ordinal = io.rec.begin_texture_lifetime(at)?;
            let mut visit = |step: &mut TextureLifetimeStep<'_>| {
                let mut g = self.shared.lock_images();
                self.caller(&mut *g.0);
                let StoredImages::Native(images) = &mut g.0 else { return Err("resource_lifetime_provider_unavailable") };
                step(images)
            };
            let result = provider(io, tsharp, write, used, at, ordinal, &**cpu, &mut visit);
            io.rec.finish_texture_lifetime(result.is_ok())?;
            result?;
        }
        let (result, writes, sources) = {
            let mut g = self.shared.lock_images();
            self.caller(&mut *g.0);
            Self::rearm(&mut self.armed, &mut g);
            if self.shared.maps_waiting() {
                g.0.map_work(io);
            }
            if let Some(at) = self.occurrence
                && self.shared.arena.resource_providers.get().is_some()
                && (tsharp[6] & super::images::DCC_ENABLE != 0 || used.compared)
                && let StoredImages::Native(images) = &mut g.0
            {
                images.capture_initializations(at, |images| match uses {
                    Some(uses) => images.texture_used(io, tsharp, write, uses),
                    None => images.texture(io, tsharp, write),
                })
            } else {
                let bound = match uses {
                    Some(uses) => g.0.texture_used(io, tsharp, write, uses),
                    None => g.0.texture(io, tsharp, write),
                };
                (bound, Vec::new(), Vec::new())
            }
        };
        self.publish_initializations(io, writes, sources)?;
        if self.shared.dcc_probe && let Err(why) = result {
            trace_dcc_draw_bind(why, tsharp, write, uses.unwrap_or_default());
        }
        Self::fetched(&mut self.fetched, result)
    }

    pub fn new(shared: Arc<LiveShared>, slot: usize) -> LockedImages {
        LockedImages { shared, slot, fetched: false, touched: false, attempts: Vec::new(), wrote: Vec::new(), cmd: Unrun::NO_CMD, occurrence: None, armed: None }
    }

    fn set_occurrence(&mut self, at: At) {
        self.set_command(at.cmd());
        self.occurrence = Some(at);
    }

    /// Arms the store again, under the lock the caller holds, for the bind that follows: the cells this queue's dispatch is proven to overwrite whole.
    fn rearm(armed: &mut Option<([u32; 8], Vec<(u32, super::images::CoverRect)>)>, g: &mut Guarded) {
        if let Some((t, rects)) = armed.take() {
            g.0.refill_overwrite(&t, &|| rects.clone());
        }
    }

    #[cold]
    fn trace_sampler_address_refusal(&self, reason: &str, words: &[u32; 4], compare: bool) {
        use crate::gpu::native_pass::rres_sampler;
        use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

        if self.cmd == Unrun::NO_CMD {
            return;
        }
        let mirror_clamp_enabled = crate::gpu::vk::mirror_clamp();
        let Some((field, mode)) = rres_sampler::refused_address_axis(reason, words[0], mirror_clamp_enabled) else {
            return;
        };
        static EXAMPLES: AtomicU8 = AtomicU8::new(0);
        if EXAMPLES.fetch_update(Relaxed, Relaxed, |count| (count < 16).then_some(count + 1)).is_err() {
            return;
        }
        crate::info!(
            "NFRAME LIVE sampler_address_refusal cmd={} field={field} mode={mode} mode_name={} mirror_clamp_enabled={mirror_clamp_enabled} compare={compare} words={words:08x?}",
            super::compute::cmd_name(self.cmd),
            rres_sampler::clamp_mode_name(mode),
        );
    }

    /// Tells the store, which every queue shares, whose call it serves: the queue's slot (the spans a write books are listed for this
    /// queue's `take_attempted`) and the call's command key (`set_command`: the store's `bound_writer` guard, `surface_alias`, names the
    /// command that bound a surface for writing). Cost: two field stores under the lock the method already holds.
    fn caller(&self, store: &mut dyn ImageStore) {
        store.live_caller(self.slot);
        store.set_command(self.cmd);
    }

    /// A call that was skipped or refused and may have written where no bounded range says (`Unrun::unknown`, a device-ranged write):
    /// no fill proof of the store holds any more (`memory_write_unknown`, as the replay's `with_ctx` does after such a command). One
    /// compare of two counters when it did not; one take of the store when it did.
    pub fn void_unknown(&mut self, delta: &Unrun) {
        if delta.unknown > 0 && delta.unbounded == 0 && delta.ranged == 0 {
            // fixlive5b: every unknown cause of the call had a bounded reach (`Unrun::raise_with`): the store keeps where, not "anywhere".
            // (The store is told whose call it serves first, so the command that voided the fills is the one `booked_by` names.)
            let mut g = self.shared.lock_images();
            self.caller(&mut *g.0);
            g.0.memory_write_unknown_reach(&delta.reach);
        } else if delta.unknown > 0 || delta.ranged > 0 {
            let mut g = self.shared.lock_images();
            self.caller(&mut *g.0);
            g.0.memory_write_unknown();
        }
    }

    /// The consumer call ended, in one take of the image store (none when the call touched no surface): the bases it fetched for writing or
    /// would have written are listed (`attempted`).
    pub fn finish(&mut self) {
        // (Outside a call the store is told no command: a CP operation is `Unrun::NO_CMD`.)
        let at = self.occurrence.take();
        self.cmd = Unrun::NO_CMD;
        self.attempts.clear();
        self.wrote.clear();
        if self.fetched || self.touched {
            let mut g = self.shared.lock_images();
            if let Some(at) = at && let StoredImages::Native(images) = &mut g.0 {
                let _ = images.finish_recorded_color_replacements(at, None);
            }
            g.0.take_attempted(self.slot, &mut self.attempts, &mut self.wrote);
            self.fetched = false;
            self.touched = false;
        }
    }

    /// The surface spans the call `finish` ended fetched for writing or would have written.
    pub fn attempted(&self) -> &[Span] {
        &self.attempts
    }

    /// The surface spans the call `finish` ended recorded work into.
    pub fn written(&self) -> &[Span] {
        &self.wrote
    }

    /// The consumer call ended.
    pub fn release(&mut self) {
        self.armed = None;
        self.finish();
    }

    /// A fetch's answer: a surface it returns marks the call as one that fetched.
    fn fetched(fetched: &mut bool, r: Result<Surface, &'static str>) -> Result<Surface, &'static str> {
        if r.is_ok() {
            *fetched = true;
        }
        r
    }
}

impl ImageStore for LockedImages {
    fn with_aliases(&self, visit: &mut dyn FnMut(&dyn super::resource::AliasInvalidation)
        -> Result<(), &'static str>) -> Result<(), &'static str> {
        let g = self.shared.lock_images();
        // The game's map changes reach the store only through map_work(io): a snapshot taken before would describe old residency.
        if self.shared.maps_waiting() { return Err("resource_maps_pending"); }
        g.0.with_aliases(visit)
    }

    fn with_history(&mut self, visit: &mut dyn FnMut(&mut dyn super::resource::ResourceHistory)
        -> Result<(), &'static str>) -> Result<(), &'static str> {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        if self.shared.maps_waiting() { return Err("resource_maps_pending"); }
        g.0.with_history(visit)
    }

    fn texture(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], write: bool) -> Result<Surface, &'static str> {
        self.bind_live_texture(io, tsharp, write, None)
    }

    fn texture_used(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], write: bool, uses: ImageUses) -> Result<Surface, &'static str> {
        self.bind_live_texture(io, tsharp, write, Some(uses))
    }

    fn set_run_all(&mut self, on: bool) {
        self.shared.lock_images().0.set_run_all(on)
    }

    fn set_carry(&mut self, on: bool) {
        self.shared.lock_images().0.set_carry(on)
    }

    fn carry_contents(&mut self, io: &mut Io<'_>, base: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Result<(), &'static str> {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.carry_contents(io, base, lo, hi, layers)
    }

    fn uav_span_words(&self, tsharp: &[u32; 8], write: bool) -> Result<Option<[u32; 8]>, &'static str> {
        self.shared.lock_images().0.uav_span_words(tsharp, write)
    }

    fn register_clear_words_changed(&self, regs: &Regs) -> bool {
        self.shared.lock_images().0.register_clear_words_changed(regs)
    }

    fn take_stand_ins(&mut self) -> Vec<(String, u64)> {
        self.shared.lock_images().0.take_stand_ins()
    }

    fn texture_copy(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], uses: ImageUses) -> Result<Surface, &'static str> {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        // The game's map changes since the last fetch (the change feed's poll at the start of a submission) reach the store with this fetch's recorder.
        if self.shared.maps_waiting() {
            g.0.map_work(io);
        }
        let r = g.0.texture_copy(io, tsharp, uses);
        Self::fetched(&mut self.fetched, r)
    }

    fn color_target(&mut self, io: &mut Io<'_>, regs: &Regs, slot: u32) -> Result<Surface, &'static str> {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        let r = g.0.color_target(io, regs, slot);
        Self::fetched(&mut self.fetched, r)
    }

    fn color_pass_target(&mut self, io: &mut Io<'_>, regs: &Regs, slot: u32, begin: Option<(super::images::CoverRect, u32)>)
        -> Result<(Surface, Option<super::images::ColorClearJob>), &'static str>
    {
        let proof = if self.shared.arena.resource_providers.get().is_some() {
            super::draw::color_pass::attachment_replacement(regs, slot)
        } else { None };
        let (result, writes, sources) = {
            let mut g = self.shared.lock_images();
            self.caller(&mut *g.0);
            if let Some(at) = self.occurrence && self.shared.arena.resource_providers.get().is_some()
                && let StoredImages::Native(images) = &mut g.0
            {
                images.capture_initializations(at, |images| {
                    if let Some(proof) = proof {
                        let op = io.rec.begin_resource_operation(at, 0)?;
                        images.bind_proved_color_output(io, regs, slot, begin, op, proof)
                    } else {
                        images.color_pass_target(io, regs, slot, begin)
                    }
                })
            } else {
                (g.0.color_pass_target(io, regs, slot, begin), Vec::new(), Vec::new())
            }
        };
        self.publish_initializations(io, writes, sources)?;
        let (surface, clear) = result?;
        Self::fetched(&mut self.fetched, Ok(surface)).map(|surface| (surface, clear))
    }

    fn claim_attachment_clears(&mut self, colors: &[super::images::ColorClearJob], depth: Option<&super::images::DepthClearJob>)
        -> Result<super::targets::DepthLoad, &'static str>
    {
        self.shared.lock_images().0.claim_attachment_clears(colors, depth)
    }

    fn take_attachment_clears(&mut self, colors: &[super::images::ColorClearJob], depth: Option<&super::images::DepthClearJob>) {
        self.shared.lock_images().0.take_attachment_clears(colors, depth);
    }

    fn begin_color_pass(
        &mut self, loads: &[Option<super::draw::color_pass::Read>], area: super::images::CoverRect,
        colors: &[super::images::ColorClearJob], depth: Option<&super::images::DepthClearJob>,
        begin: &mut dyn FnMut(super::targets::DepthLoad),
    ) -> Result<super::targets::DepthLoad, &'static str> {
        self.shared.lock_images().0.begin_color_pass(loads, area, colors, depth, begin)
    }

    fn finish_color_clears(&mut self, clears: &[super::images::ColorClearJob], end: Option<&Arc<super::draw::color_pass::End>>) {
        self.shared.lock_images().0.finish_color_clears(clears, end);
    }

    fn refuse_color_area(&mut self, base: u64, level: u32, layers: (u32, u32), area: super::images::CoverRect) {
        self.shared.lock_images().0.refuse_color_area(base, level, layers, area);
    }

    fn record_color_resolve(&mut self, surface: Surface, level: u32, layer: u32, at: At) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.record_color_resolve(surface, level, layer, at);
    }

    fn fresh_rgb_target(&self, surface: &Surface) -> bool {
        self.shared.lock_images().0.fresh_rgb_target(surface)
    }

    fn sampled_rgb_current(&self, surface: &Surface, uses: ImageUses) -> bool {
        self.shared.lock_images().0.sampled_rgb_current(surface, uses)
    }

    fn record_draw_stores(&mut self, rec: &mut dyn Recorder, cb: vk::CommandBuffer,
        writes: &[Option<super::draw::color_pass::Read>], end: &Arc<super::draw::color_pass::End>, at: At) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.record_color_stores(writes, end, at);
        // The image ledger and the matched stamps must be observed under
        // one lock. A partial draw may keep prior cover, never enlarge it here.
        if at != end.first || end.rgb_image.is_some() { return; }
        for w in writes.iter().flatten() {
            if w.level != 0 || w.layers != (0, 1) || w.samples != 1 {
                continue;
            }
            if let Some((r, layer, home)) = g.0.live_complete_stamps(w.surface, 0, w.layers) {
                rec.recorded_cell(cb, w.surface, 0, r, layer, home);
            }
        }
    }

    fn record_color_stores(&mut self, writes: &[Option<super::draw::color_pass::Read>], end: &Arc<super::draw::color_pass::End>, at: At) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.record_color_stores(writes, end, at);
    }

    fn depth_target(&mut self, io: &mut Io<'_>, regs: &Regs) -> Result<Surface, &'static str> {
        let (r, writes, sources) = {
            let mut g = self.shared.lock_images();
            self.caller(&mut *g.0);
            if let Some(at) = self.occurrence && self.shared.arena.resource_providers.get().is_some()
                && let StoredImages::Native(images) = &mut g.0
            {
                images.capture_initializations(at, |images| images.depth_target(io, regs))
            } else {
                (g.0.depth_target(io, regs), Vec::new(), Vec::new())
            }
        };
        self.publish_initializations(io, writes, sources)?;
        Self::fetched(&mut self.fetched, r)
    }

    fn depth_preflight(&self, rec: &dyn Recorder, regs: &Regs, range: Subresources, pattern: DepthPattern, custom: bool, caps: crate::gpu::native_pass::direct::device::Capabilities) -> Result<(), &'static str> {
        self.shared.lock_images().0.depth_preflight(rec, regs, range, pattern, custom, caps)
    }

    fn depth_target_draw(&mut self, io: &mut Io<'_>, regs: &Regs, pattern: Option<(DepthPattern, bool)>, defer: bool) -> Result<(Surface, Option<super::images::DepthClearJob>), &'static str> {
        let (result, writes, sources) = {
            let mut g = self.shared.lock_images();
            self.caller(&mut *g.0);
            if let Some(at) = self.occurrence && self.shared.arena.resource_providers.get().is_some()
                && let StoredImages::Native(images) = &mut g.0
            {
                images.capture_initializations(at, |images| images.depth_target_draw(io, regs, pattern, defer))
            } else {
                (g.0.depth_target_draw(io, regs, pattern, defer), Vec::new(), Vec::new())
            }
        };
        self.publish_initializations(io, writes, sources)?;
        let (surface, clear) = result?;
        Self::fetched(&mut self.fetched, Ok(surface)).map(|surface| (surface, clear))
    }

    fn claim_depth_clear(&mut self, clear: &super::images::DepthClearJob) -> Result<super::targets::DepthLoad, &'static str> {
        self.shared.lock_images().0.claim_depth_clear(clear)
    }

    fn finish_depth_clear(&mut self, clear: super::images::DepthClearJob) {
        self.shared.lock_images().0.finish_depth_clear(clear);
    }

    fn sampler(&mut self, ssharp: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
        let result = self.shared.lock_images().0.sampler(ssharp);
        result.inspect_err(|reason| self.trace_sampler_address_refusal(reason, ssharp, false))
    }

    fn sampler_used(&mut self, ssharp: &[u32; 4], uses: crate::gpu::native_pass::rres_sampler::SampleUses) -> Result<vk::Sampler, &'static str> {
        let result = self.shared.lock_images().0.sampler_used(ssharp, uses);
        result.inspect_err(|reason| self.trace_sampler_address_refusal(reason, ssharp, false))
    }

    fn sampler_compare(&mut self, ssharp: &[u32; 4], compare: bool, uses: crate::gpu::native_pass::rres_sampler::SampleUses) -> Result<vk::Sampler, &'static str> {
        let result = self.shared.lock_images().0.sampler_compare(ssharp, compare, uses);
        result.inspect_err(|reason| self.trace_sampler_address_refusal(reason, ssharp, compare))
    }

    fn compare_snapshot(&mut self, io: &mut Io<'_>, words: &[u32; 8], source: Surface) -> Result<Option<Surface>, &'static str> {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        if self.shared.maps_waiting() { return Ok(None); }
        let answer = g.0.compare_snapshot(io, words, source)?;
        self.fetched |= answer.is_some();
        Ok(answer)
    }

    fn depth_compare_format(&mut self, _format: vk::Format) -> bool {
        self.shared.lock_images().0.depth_compare_format(_format)
    }

    fn depth_plane_view(&mut self, base: u64, aspect: vk::ImageAspectFlags, layers: (u32, u32), arrayed: bool) -> Result<Surface, &'static str> {
        self.shared.lock_images().0.depth_plane_view(base, aspect, layers, arrayed)
    }

    fn written(&self, base: u64) -> Option<Surface> {
        self.shared.lock_images().0.written(base)
    }

    fn display_source(&self, base: u64) -> Result<Option<Surface>, &'static str> {
        self.shared.lock_images().0.display_source(base)
    }

    fn display_region(&self, surface: Surface) -> Result<super::resource::Region, &'static str> {
        self.shared.lock_images().0.display_region(surface)
    }

    fn held(&self, base: u64) -> Option<Surface> {
        self.shared.lock_images().0.held(base)
    }

    fn grown(&self) -> u64 {
        self.shared.lock_images().0.grown()
    }

    fn mark_written(&mut self, base: u64) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.mark_written(base)
    }

    fn memory_written(&mut self, r: GuestRange) {
        self.shared.arena.mem.lock().clips.cut(r.base, r.base.saturating_add(r.len));
        self.shared.lock_images().0.memory_written(r)
    }

    fn skipped_wrote(&mut self, r: GuestRange, image: bool, over: &[(u64, u64)]) {
        self.shared.arena.mem.lock().clips.cut(r.base, r.base.saturating_add(r.len));
        self.shared.lock_images().0.skipped_wrote(r, image, over)
    }

    fn memory_write_unknown(&mut self) {
        self.shared.arena.mem.lock().clips.lose_all();
        self.shared.lock_images().0.memory_write_unknown()
    }

    fn memory_write_unknown_reach(&mut self, reach: &crate::gpu::native_frame::issue::arena::RangeSet) {
        self.shared.arena.mem.lock().clips.lose_all();
        self.shared.lock_images().0.memory_write_unknown_reach(reach)
    }

    fn unrun_texture_write(&mut self, tsharp: &[u32; 8]) {
        if self.shared.display_trace.is_some() { super::images::alias_probe::storage(self.cmd, tsharp); }
        let mut images = self.shared.lock_images();
        // Pass this queue wrapper's command through the trait call under
        // the image lock. The shared ledger can still name a different queue.
        let _skip = self.shared.dcc_probe.then(|| DccSkipScope::new(self.cmd));
        images.0.unrun_texture_write(tsharp);
    }

    fn unrun_target_write(&mut self, regs: &Regs, color_slot: Option<u32>) {
        self.shared.lock_images().0.unrun_target_write(regs, color_slot)
    }

    fn target_meta_written(&mut self, regs: &Regs, slot: u32) {
        self.shared.lock_images().0.target_meta_written(regs, slot)
    }

    fn arm_color_word(&mut self, regs: &Regs, slot: u32, export: (bool, u8, [u32; 4]), cover: Option<bool>) {
        self.shared.lock_images().0.arm_color_word(regs, slot, export, cover)
    }

    fn disarm_color_words(&mut self) {
        self.shared.lock_images().0.disarm_color_words()
    }

    fn color_cover_why(&mut self, why: &'static str) {
        self.shared.lock_images().0.color_cover_why(why)
    }

    fn image_word_partner(&self, base: u64) -> bool {
        self.shared.lock_images().0.image_word_partner(base)
    }

    fn arm_image_word(&mut self, base: u64, word: u32) {
        self.shared.lock_images().0.arm_image_word(base, word)
    }

    fn image_fill_refused(&mut self, why: &'static str) {
        self.shared.lock_images().0.image_fill_refused(why)
    }

    fn color_word_partner(&self, regs: &Regs) -> bool {
        self.shared.lock_images().0.color_word_partner(regs)
    }

    fn dispatch_fill(
        &mut self, io: &mut Io<'_>, r: GuestRange, word: u32, byte: Option<u8>, receipt: Option<RecordedFill>,
        regs: Option<super::metaclear::ClearRegs>,
    ) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        let receipt = receipt.filter(|f| f.point.slot == self.slot && f.at.cmd() == self.cmd);
        g.0.dispatch_fill(io, r, word, byte, receipt, regs);
    }

    fn memory_filled(&mut self, io: &mut Io<'_>, r: GuestRange, byte: u8) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.memory_filled(io, r, byte)
    }

    fn meta_filled(&mut self, r: GuestRange, word: u32) {
        self.shared.lock_images().0.meta_filled(r, word)
    }

    fn meta_filled_with(&mut self, r: GuestRange, word: u32, regs: Option<super::metaclear::ClearRegs>) {
        self.shared.lock_images().0.meta_filled_with(r, word, regs)
    }

    fn texture_booker(&self, base: u64) -> Option<u64> {
        self.shared.lock_images().0.texture_booker(base)
    }

    fn note_fill(&mut self, line: String) {
        self.shared.lock_images().0.note_fill(line)
    }

    fn fill_notes(&self) -> Vec<String> {
        self.shared.lock_images().0.fill_notes()
    }

    fn refused_write(&mut self, base: u64) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.refused_write(base);
        self.touched = true;
    }

    fn mark_written_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.mark_written_levels(base, lo, hi, layers)
    }

    fn mark_written_layers(&mut self, base: u64, layers: (u32, u32)) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.mark_written_layers(base, layers)
    }

    fn refused_color_target(&mut self, spec: &super::images::TargetSpec, regs: &Regs, slot: u32) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.refused_color_target(spec, regs, slot);
        self.touched = true;
    }

    fn refused_storage_group(&mut self, t: &crate::gpu::desc::Tsharp, group: &super::issue::seam::SkippedStorageGroup) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.refused_storage_group(t, group);
        self.touched = true;
    }

    fn refused_storage_with_colors(&mut self, t: &crate::gpu::desc::Tsharp, regs: &Regs) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.refused_storage_with_colors(t, regs);
        self.touched = true;
    }

    fn refused_storage_write(&mut self, t: &crate::gpu::desc::Tsharp) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.refused_storage_write(t);
        self.touched = true;
    }

    fn refused_write_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.refused_write_levels(base, lo, hi, layers);
        self.touched = true;
    }

    fn refused_depth_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32), aspects: vk::ImageAspectFlags) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.refused_depth_levels(base, lo, hi, layers, aspects);
        self.touched = true;
    }

    fn refused_write_layers(&mut self, base: u64, layers: (u32, u32)) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.refused_write_layers(base, layers);
        self.touched = true;
    }

    fn unproven_contents(&self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Option<(&'static str, u32)> {
        self.shared.lock_images().0.unproven_contents(base, lo, hi, layers)
    }

    fn held_srgb_image(&self, base: u64, visit: &mut super::images::HeldSrgbVisitor<'_>) -> bool {
        self.shared.lock_images().0.held_srgb_image(base, visit)
    }

    fn survey_texture(&self, tsharp: &[u32; 8], write: bool, uses: ImageUses) -> Vec<&'static str> {
        self.shared.lock_images().0.survey_texture(tsharp, write, uses)
    }

    fn survey_sampler(&self, ssharp: &[u32; 4], uses: crate::gpu::native_pass::rres_sampler::SampleUses) -> Option<&'static str> {
        self.shared.lock_images().0.survey_sampler(ssharp, uses)
    }

    fn survey_sampler_compare(&self, ssharp: &[u32; 4], compare: bool, uses: crate::gpu::native_pass::rres_sampler::SampleUses) -> Option<&'static str> {
        self.shared.lock_images().0.survey_sampler_compare(ssharp, compare, uses)
    }

    fn unproven_contents_why(&self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Option<(&'static str, u32, bool)> {
        self.shared.lock_images().0.unproven_contents_why(base, lo, hi, layers)
    }

    /// The command this queue's call serves: kept here and handed to the store with the slot by each method that books a write
    /// (`caller`), so a fetch another queue made between two methods cannot give the write the wrong command or the wrong slot.
    fn set_command(&mut self, seq: u64) {
        self.cmd = seq;
    }

    fn dump_facts(&self, base: u64, level: u32, layer: u32) -> Option<DumpFacts> {
        self.shared.lock_images().0.dump_facts(base, level, layer)
    }

    fn compare_facts(&self, base: u64) -> Option<CompareFacts> {
        self.shared.lock_images().0.compare_facts(base)
    }

    fn command_reads(&self) -> std::collections::BTreeMap<u64, std::collections::BTreeSet<u64>> {
        self.shared.lock_images().0.command_reads()
    }

    fn start_holes(&self, base: u64) -> Vec<Hole> {
        self.shared.lock_images().0.start_holes(base)
    }

    fn depth_start_holes(&self, base: u64, layers: (u32, u32), stencil: bool) -> Vec<super::issue::seam::Hole> {
        self.shared.lock_images().0.depth_start_holes(base, layers, stencil)
    }

    fn prt_fault_pieces(&self, arena: &dyn Arena, base: u64, layers: (u32, u32), ask: &super::images::PrtFaultAsk)
        -> Result<Option<super::images::PrtFaultCut>, &'static str> {
        self.shared.lock_images().0.prt_fault_pieces(arena, base, layers, ask)
    }

    /// covdbz6: the live host forwards the HTILE rate attachment too (the default answers `vrs_no_images`, so a live draw never had the rate; the
    /// merged-tree test `colorload_live_image_store_forwards_attachment_proof` names every method the live host leaves to the default).
    fn htile_rate_attachment(&mut self, io: &mut Io<'_>, source: super::images::RateSource, caps: &crate::gpu::offer::FsrCaps) -> Result<super::images::RateAttachment, &'static str> {
        self.shared.lock_images().0.htile_rate_attachment(io, source, caps)
    }

    fn prt_fault_scratch_plan(&self, arena: &dyn Arena, base: u64, layers: (u32, u32), ask: &super::images::PrtScratchAsk)
        -> Result<Option<super::images::PrtScratchPlan>, &'static str> {
        self.shared.lock_images().0.prt_fault_scratch_plan(arena, base, layers, ask)
    }

    fn prt_fault_scratch(&mut self, base: u64, layers: (u32, u32), level: u32) -> Result<Surface, &'static str> {
        self.shared.lock_images().0.prt_fault_scratch(base, layers, level)
    }

    fn group_refill_owed(&self, uses: &[super::issue::seam::RefillUse], depth: Option<Surface>) -> bool {
        self.shared.lock_images().0.group_refill_owed(uses, depth)
    }

    fn depth_planned(&self, regs: &Regs) -> bool {
        self.shared.lock_images().0.depth_planned(regs)
    }

    fn carry_note(&self) -> Option<String> {
        self.shared.lock_images().0.carry_note()
    }

    fn held_bytes(&self) -> u64 {
        self.shared.lock_images().0.held_bytes()
    }

    fn settled(&mut self, _rec: &mut dyn Recorder) {
        self.shared.lock_images().0.settled(_rec)
    }

    fn begin_frame(&mut self, f: &FrameStart) {
        self.shared.lock_images().0.begin_frame(f)
    }

    fn held_ranges(&self) -> Vec<(u64, u64)> {
        self.shared.lock_images().0.held_ranges()
    }

    fn set_live_retire(&mut self) {
        self.shared.lock_images().0.set_live_retire()
    }

    fn retire_ranges(&mut self, gone: &[(u64, u64)]) {
        self.shared.lock_images().0.retire_ranges(gone)
    }

    fn reap(&mut self, gate: &dyn super::issue::seam::RetireGate) {
        self.shared.lock_images().0.reap(gate)
    }

    fn written_bases(&self) -> BTreeSet<u64> {
        self.shared.lock_images().0.written_bases()
    }

    fn written_ranges(&self) -> super::issue::arena::RangeSet {
        self.shared.lock_images().0.written_ranges()
    }

    fn guest_cut(&self, arena: &dyn Arena, base: u64) -> Option<u64> {
        self.shared.lock_images().0.guest_cut(arena, base)
    }

    fn guest_sync_owed(&self, arena: &dyn Arena, r: GuestRange) -> bool {
        self.shared.lock_images().0.guest_sync_owed(arena, r)
    }

    fn guest_sync_refusal(&self, arena: &dyn Arena, r: GuestRange) -> Option<&'static str> {
        if self.shared.display_trace.is_some() {
            return super::images::with_sync_reader(self.cmd, || self.shared.lock_images().0.guest_sync_refusal(arena, r));
        }
        self.shared.lock_images().0.guest_sync_refusal(arena, r)
    }

    fn sync_to_arena(&mut self, io: &mut Io<'_>, r: GuestRange) -> Result<u32, &'static str> {
        let mut g = self.shared.lock_images();
        // (The sync's staging is tied to this queue's timeline: `stagingretire`.)
        g.0.live_caller(self.slot);
        if self.shared.display_trace.is_some() {
            return super::images::with_sync_reader(self.cmd, || g.0.sync_to_arena(io, r));
        }
        g.0.sync_to_arena(io, r)
    }

    fn guest_syncs(&self) -> (u64, u64) {
        self.shared.lock_images().0.guest_syncs()
    }

    /// The pre-draw copy of a plane of the depth target the draw also writes (the strict path; the store's own refusal when it cannot hold it).
    fn texture_pre_draw_copy(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], uses: ImageUses) -> Result<Surface, &'static str> {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        let r = g.0.texture_pre_draw_copy(io, tsharp, uses);
        Self::fetched(&mut self.fetched, r)
    }

    /// The feedback loop's usage is the image's own: the store marks it (the draw lane's retry makes the image again).
    fn want_feedback(&mut self, base: u64) -> crate::gpu::native_frame::issue::seam::FeedbackAsk {
        self.shared.lock_images().0.want_feedback(base)
    }

    /// The write's proven cover reaches the store as it is (the trait default would book `Must::Whole` for every write).
    fn mark_depth_cover(&mut self, base: u64, level: u32, layers: (u32, u32), aspects: vk::ImageAspectFlags, must: crate::gpu::native_frame::images::Must) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.mark_depth_cover(base, level, layers, aspects, must);
    }

    fn live_cell_range(&self, surface: Surface, layer: u32) -> Option<GuestRange> {
        self.shared.lock_images().0.live_cell_range(surface, layer)
    }

    fn live_cell_stamps(&self, surface: Surface, layer: u32, rect: super::images::CoverRect) -> Option<(GuestRange, u64, u64)> {
        self.shared.lock_images().0.live_cell_stamps(surface, layer, rect)
    }

    // The store overrides these four with its own proofs (the exact storage view, the complete-cell stamps, the prior-cover check); the trait
    // defaults answer `None`/`false` or only the single-layer case. The dispatch marks below hold the lock across their whole decision and call
    // the store through that guard (the mutex is not re-entrant), so these forwards take the lock for a call made on the wrapper itself.
    fn live_view_layer(&self, surface: Surface, layer: u32, layers: (u32, u32)) -> Option<GuestRange> {
        self.shared.lock_images().0.live_view_layer(surface, layer, layers)
    }

    fn live_view_stamps(&self, surface: Surface, layer: u32, layers: (u32, u32), rect: super::images::CoverRect) -> Option<(GuestRange, u64, u64)> {
        self.shared.lock_images().0.live_view_stamps(surface, layer, layers, rect)
    }

    fn live_complete_stamps(&self, surface: Surface, layer: u32, layers: (u32, u32)) -> Option<(GuestRange, u64, u64)> {
        self.shared.lock_images().0.live_complete_stamps(surface, layer, layers)
    }

    fn live_dispatch_prior(&self, base: u64, image: vk::Image, layers: (u32, u32)) -> bool {
        self.shared.lock_images().0.live_dispatch_prior(base, image, layers)
    }

    fn reserve_dispatch_cell(&mut self, io: &mut Io<'_>, cb: vk::CommandBuffer, surface: Surface, layers: (u32, u32)) {
        if layers.1 == 0 || layers.1 as usize > DEVICE_WROTE_CAP { return; }
        let g = self.shared.lock_images();
        if let Some(first) = g.0.live_view_layer(surface, layers.0, layers)
            && let Some(len) = first.len.checked_mul(u64::from(layers.1))
        {
            io.rec.reserve_cell(cb, surface, layers.0, GuestRange { base: first.base, len }, layers.1);
        } else if array_reserve_trace(layers.1) {
            // No exact storage view, plain metadata or ordered cell for the first layer: no range to reserve.
            crate::info!("NFRAME LIVE cell_reserve exit=view_layer slot={} image={:#x} layers={layers:?}", self.slot, surface.base);
        }
    }

    // A recorded storage update can preserve a complete cell without proving
    // which subset it changed. Require every layer to be current on entry.
    // Never increase cover here. The matching reservation still guards the
    // physical mapping, command buffer, queue and any intervening writes.
    fn mark_dispatch_update(&mut self, io: &mut Io<'_>, cb: vk::CommandBuffer, surface: Surface, layers: (u32, u32)) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        let prior = io.rec.reserved_view(surface, layers)
            && g.0.live_dispatch_prior(surface.base, surface.image, layers);
        g.0.mark_written_cover(surface.base, 0, 0, layers, super::images::Must::Nothing);
        if !prior { return; }
        for layer in layers.0..layers.0 + layers.1 {
            if let Some((range, stamp, home)) = g.0.live_complete_stamps(surface, layer, layers) {
                io.rec.recorded_cell(cb, surface, layer, range, stamp, home);
            }
        }
    }

    fn mark_dispatch_volume(&mut self, io: &mut Io<'_>, cb: vk::CommandBuffer, surface: Surface) {
        // Only compute::volume's complete proof reaches this entry. The
        // rectangle records XY after Z has independently been established.
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.mark_written_cover(surface.base, 0, 0, (0, 1), super::images::Must::Whole);
        let rect = (0, 0, surface.extent.width, surface.extent.height);
        if let Some((r, stamp, home)) = g.0.live_cell_stamps(surface, 0, rect) {
            io.rec.recorded_cell(cb, surface, 0, r, stamp, home);
        }
    }

    fn mark_dispatch_rect(&mut self, io: &mut Io<'_>, cb: vk::CommandBuffer, surface: Surface, level: u32,
        layer: u32, layers: (u32, u32), rect: super::images::CoverRect) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.mark_written_cover(surface.base, level, level, (layer, 1), super::images::Must::Rect { rect, extent: (0, 0) });
        if level == 0 && surface.extent.depth == 1 && let Some((r, stamp, home)) = g.0.live_view_stamps(surface, layer, layers, rect) {
            io.rec.recorded_cell(cb, surface, layer, r, stamp, home);
        }
    }

    fn mark_written_cover(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32), must: crate::gpu::native_frame::images::Must) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.mark_written_cover(base, lo, hi, layers, must)
    }

    fn stencil_db_write(&mut self, base: u64, layers: (u32, u32), compress_disabled: bool) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.stencil_db_write(base, layers, compress_disabled)
    }

    fn stencil_decompress_wanted(&self, regs: &Regs) -> bool {
        self.shared.lock_images().0.stencil_decompress_wanted(regs)
    }

    fn stencil_decompressed(&mut self, regs: &Regs) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.stencil_decompressed(regs)
    }

    fn stencil_expand_refused(&mut self, why: &'static str) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.stencil_expand_refused(why)
    }

    fn survey_color_target(&self, regs: &Regs, slot: u32, layers: u32, area: super::images::CoverRect) -> Option<Vec<Hole>> {
        self.shared.lock_images().0.survey_color_target(regs, slot, layers, area)
    }

    fn color_pass_holes(&self, requests: &[Option<super::draw::color_pass::Read>], area: super::images::CoverRect) -> Vec<Vec<Hole>> {
        self.shared.lock_images().0.color_pass_holes(requests, area)
    }

    fn color_load_holes(&self, surface: &Surface, layers: (u32, u32), rect: super::images::CoverRect) -> Vec<Hole> {
        self.shared.lock_images().0.color_load_holes(surface, layers, rect)
    }

    fn log_read(&self, base: u64, line: &dyn Fn() -> String) {
        self.shared.lock_images().0.log_read(base, line)
    }

    fn live_caller(&mut self, slot: usize) {
        self.shared.lock_images().0.live_caller(slot)
    }

    fn set_live_life(&mut self, life: Arc<super::imagelife::ImageLife>) {
        self.shared.lock_images().0.set_live_life(life)
    }

    fn preserve_sparse_depth(&mut self, io: &mut Io<'_>, change: &super::images::sparse::feed::ImageChange) -> bool {
        self.shared.lock_images().0.preserve_sparse_depth(io, change)
    }

    fn abandon_sparse_depth(&mut self) {
        self.shared.lock_images().0.abandon_sparse_depth();
    }

    fn apply_sparse_depth(&mut self, io: &mut Io<'_>, changes: &[super::images::sparse::feed::ImageChange]) {
        self.shared.lock_images().0.apply_sparse_depth(io, changes);
    }

    fn attach_sparse(&mut self, host: Option<super::images::sparse::host::SharedBinder>, lane: Arc<super::images::sparse::feed::SparseLane>, pending: Arc<super::images::sparse::host::PendingMaps>) {
        self.shared.lock_images().0.attach_sparse(host, lane, pending)
    }

    fn map_work(&mut self, io: &mut Io<'_>) {
        self.shared.lock_images().0.map_work(io)
    }

    fn set_live_flight(&mut self, flight: Arc<super::lockstat::Flight>) {
        self.shared.lock_images().0.set_live_flight(flight)
    }

    fn track_writers(&mut self) {
        self.shared.lock_images().0.track_writers()
    }

    fn take_attempted(&mut self, slot: usize, attempted: &mut Vec<Span>, written: &mut Vec<Span>) {
        self.shared.lock_images().0.take_attempted(slot, attempted, written)
    }

    fn refill_watch_begin(&mut self) {
        self.shared.lock_images().0.refill_watch_begin()
    }

    fn refill_watch_end(&mut self) -> Vec<super::issue::seam::RefillUse> {
        self.shared.lock_images().0.refill_watch_end()
    }

    fn refill_for_slots(&mut self, io: &mut Io<'_>) -> Result<(), &'static str> {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.refill_for_slots(io)
    }

    fn refill_owed(&self, uses: &[super::issue::seam::RefillUse]) -> bool {
        self.shared.lock_images().0.refill_owed(uses)
    }

    /// Rule P1 on the live host: the same call the saved-frame host makes, kept per queue (see `LockedImages::armed`). Cost: one lock and, while nothing
    /// is marked, one emptiness test; the rectangles are asked (and kept) only when a cell of the view is owed.
    fn refill_overwrite(&mut self, tsharp: &[u32; 8], rects: &dyn Fn() -> Vec<(u32, super::images::CoverRect)>) {
        self.armed = None;
        let asked: std::cell::RefCell<Option<Vec<(u32, super::images::CoverRect)>>> = std::cell::RefCell::new(None);
        let mut g = self.shared.lock_images();
        g.0.refill_overwrite(tsharp, &|| {
            let v = rects();
            *asked.borrow_mut() = Some(v.clone());
            v
        });
        if let Some(v) = asked.into_inner() {
            // The store armed its list for the next bind of any queue: take it back, and keep the arming here.
            g.0.refill_overwrite(tsharp, &Vec::new);
            self.armed = Some((*tsharp, v));
        }
    }

    fn refill_overwritten(&mut self, base: u64, level: u32, rects: &dyn Fn() -> Vec<(u32, super::images::CoverRect)>) {
        self.armed = None;
        self.shared.lock_images().0.refill_overwritten(base, level, rects)
    }

    fn store_proved_dcc_overwrite(&mut self, words: &[u32; 8], base: u64, level: u32, rects: &dyn Fn() -> Vec<(u32, super::images::CoverRect)>) {
        self.shared.lock_images().0.store_proved_dcc_overwrite(words, base, level, rects)
    }
}

/// One game queue's live side: its recorder, its hole log and its CP operations (the reader's [`LiveCp`]).
pub struct LiveQueue {
    shared: Arc<LiveShared>,
    spine: Arc<Spine>,
    slot: usize,
    gfx: bool,
    rec: Arc<Mutex<SpineRecorder>>,
    holes: Arc<Mutex<HoleLog>>,
    /// The queue's draw lane (shared with its draw hook and dispatch sink): the flip moves it to the next frame.
    draw: DrawCell,
    /// The gfx queue's present ring (`livepresent`); no use on another queue.
    present: Mutex<super::livepresent::Presenter>,
    /// The reader's refusals as they stood at the last submission end (after the consumers' holes were merged into them): what is new at
    /// the next one is the reader's own stops (`lr::count`). Touched by the queue's reader at a submission end only.
    stops_seen: Mutex<super::Skips>,
}

// Separate from the refusal ring. A draw's final hole may carry the packet address.
// Capture an input only where the check fails and keep it only for that same verdict.
#[derive(Clone, Copy)]
enum DisplayCheck {
    Direct(&'static str),
    // Only take_image wraps this exact failure with IMAGE_UNRESOLVED. An unrelated
    // hole earlier in the dispatch or a failed slot refill is not a binding.
    DispatchBind { index: usize, read: bool, written: bool },
}

#[derive(Clone, Copy)]
struct DisplayRead {
    why: &'static str,
    site: DisplayCheck,
    span: Span,
    bytes: Option<GuestRange>,
}

impl DisplayRead {
    fn matches(self, result: &str) -> bool {
        match self.site {
            DisplayCheck::Direct(_) => result == self.why,
            DisplayCheck::DispatchBind { .. } => result == refusal::IMAGE_UNRESOLVED,
        }
    }

    fn follows_input(self) -> bool {
        match self.site {
            DisplayCheck::Direct(_) => true,
            // Failure to obtain texels still has a prior image writer. Capture
            // that candidate at bind time, before this dispatch's writes.
            // This trace grants neither access nor a queue-order guarantee.
            DisplayCheck::DispatchBind { read, .. } => read && (is_image_reader(self.why) || matches!(
                self.why, "image_guest_bytes_compressed" | "image_guest_depth_unserved"
                    | "image_two_homes" | "dcc_carried_fill_stale" | "surface_alias_mismatch"
            )),
        }
    }
}

const DCC_PROBE_FLIPS: u64 = 5;
const DCC_DISPATCH_READER_CAP: u64 = 512;
const DCC_DRAW_READER_CAP: u64 = 128;
const DCC_WRITER_CAP: u64 = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DccCommandId {
    pub(super) at: At,
    pub(super) gfx: u64,
    pub(super) kind: &'static str,
    pub(super) program: Option<u64>,
    pub(super) draw_shader_addrs: Option<(u64, u64)>,
}

struct DccCommandCapture {
    id: DccCommandId,
    shared: Arc<LiveShared>,
    // Indices are in image-lock observation order. Other queues' events
    // can lie between this command's first and last indices.
    skips: Option<(usize, usize, usize)>,
}

thread_local! {
    static DCC_COMMAND: RefCell<Option<DccCommandCapture>> = const { RefCell::new(None) };
    static DCC_SKIP: Cell<Option<u64>> = const { Cell::new(None) };
}

struct DccCommandScope;

impl DccCommandScope {
    fn begin(shared: &Arc<LiveShared>, at: At, kind: &'static str, program: Option<u64>, draw_regs: Option<&Regs>) -> Option<Self> {
        if !shared.dcc_probe {
            return None;
        }
        let gfx = shared.counts.flips.load(Ordering::Relaxed);
        if gfx >= DCC_PROBE_FLIPS {
            return None;
        }
        let draw_shader_addrs = draw_regs.map(|regs| (super::stagedecode::vertex_addr(regs), super::stagedecode::pixel_addr(regs)));
        let id = DccCommandId { at, gfx, kind, program, draw_shader_addrs };
        DCC_COMMAND.replace(Some(DccCommandCapture { id, shared: shared.clone(), skips: None }));
        Some(Self)
    }

    fn finish(self, result: &'static str, skipped: bool, first: Option<First>) {
        DCC_COMMAND.with_borrow(|capture| {
            let Some(capture) = capture else { return };
            let Some((lo, hi, count)) = capture.skips else { return };
            let row = capture.shared.dcc_writers.fetch_add(1, Ordering::Relaxed);
            if row < DCC_WRITER_CAP {
                let DccCommandId { at, gfx, kind, program, draw_shader_addrs } = capture.id;
                let cmd = super::compute::cmd_name(at.cmd());
                crate::info!("NFRAME LIVE dcc_probe skip_command {cmd} submit={} packet={:#x} gfx={} kind={kind} program={program:016x?} draw_addr={draw_shader_addrs:x?} first_event={lo:x} last_event={hi:x} count={count} skipped={skipped} result={result} first_hole={first:x?}",
                    at.submit, at.packet, gfx + 1);
            } else if row == DCC_WRITER_CAP {
                crate::info!("NFRAME LIVE dcc_probe skip_command capped at {DCC_WRITER_CAP} lines");
            }
        });
    }
}

impl Drop for DccCommandScope {
    fn drop(&mut self) {
        DCC_COMMAND.replace(None);
    }
}

struct DccSkipScope(Option<u64>);

impl DccSkipScope {
    fn new(cmd: u64) -> Self {
        Self(DCC_SKIP.replace(Some(cmd)))
    }
}

impl Drop for DccSkipScope {
    fn drop(&mut self) {
        DCC_SKIP.set(self.0);
    }
}

pub(super) fn dcc_probe_skip(index: usize) -> Option<DccCommandId> {
    let cmd = DCC_SKIP.get()?;
    DCC_COMMAND.with_borrow_mut(|capture| {
        let capture = capture.as_mut().filter(|c| c.id.at.cmd() == cmd)?;
        let skips = capture.skips.get_or_insert((index, index, 0));
        skips.1 = index;
        skips.2 += 1;
        Some(capture.id)
    })
}

pub(super) fn dcc_probe_reader() -> Option<DccCommandId> {
    DCC_COMMAND.with_borrow(|capture| capture.as_ref().map(|c| c.id))
}

fn dcc_read_refusal(why: &'static str) -> bool {
    is_image_reader(why) || why == "texture_dcc"
}

fn dcc_reader_reason(why: &'static str, words: &[u32; 8]) -> bool {
    words[6] & super::images::DCC_ENABLE != 0 && dcc_read_refusal(why)
}

fn trace_dcc_draw_bind(why: &'static str, words: &[u32; 8], write: bool, uses: ImageUses) {
    if !dcc_reader_reason(why, words) {
        return;
    }
    let read = uses.reads_texels();
    if read {
        let texture = crate::gpu::desc::Tsharp::decode(words);
        let levels = super::images::read_levels(&texture, uses, write);
        trace_dcc_reader("draw", "image_bind", why, None, words, levels, read, Some(write));
    }
}

#[allow(clippy::too_many_arguments)]
fn trace_dcc_reader(kind: &'static str, site: &'static str, why: &'static str, index: Option<usize>, words: &[u32; 8],
    (lo, hi): (u32, u32), read: bool, written: Option<bool>,
) {
    DCC_COMMAND.with_borrow(|capture| {
        let Some(capture) = capture.as_ref().filter(|c| c.id.kind == kind) else { return };
        let (lane, cap) = if kind == "draw" { (0, DCC_DRAW_READER_CAP) } else { (1, DCC_DISPATCH_READER_CAP) };
        let row = capture.shared.dcc_reads[lane].fetch_add(1, Ordering::Relaxed);
        if row >= cap {
            if row == cap {
                crate::info!("NFRAME LIVE dcc_probe reader kind={kind} capped at {cap} lines");
            }
            return;
        }
        let DccCommandId { at, gfx, program, draw_shader_addrs, .. } = capture.id;
        let cmd = super::compute::cmd_name(at.cmd());
        let base = crate::gpu::desc::Tsharp::decode(words).base;
        let (first, count) = super::images::texture_layers(words);
        let span = Span { base, lo, hi, first, count };
        // This is taken during bind failure, before the reader publishes its own attempts.
        // The display history describes published host observations, with its drops explicit.
        let writers = capture.shared.display_trace.as_ref().map(|trace| {
            let trace = trace.lock();
            let (_, attempted, recorded) = trace.prior_writers(span);
            (trace.drops, attempted, recorded)
        });
        let mut prior = String::from("bind_prior=unavailable");
        if let Some((drops, attempted, recorded)) = writers {
            prior = format!("bind_history_drops={drops}");
            for (label, writer) in [("bind_attempt", attempted), ("bind_recorded", recorded)] {
                if let Some(writer) = writer {
                    let cmd = super::compute::cmd_name(writer.at.cmd());
                    prior.push_str(&format!(" {label}={{{cmd} submit={} packet={:#x} gfx={} program={:016x} result={} first_hole={:x?} span={:x?} view_cells_covered={}}}",
                        writer.at.submit, writer.at.packet, writer.gfx + 1, writer.program, writer.result,
                        writer.first, writer.output, writer.output.covers(&span)));
                } else {
                    prior.push_str(&format!(" {label}=unknown"));
                }
            }
        }
        let dcc = words[6] & super::images::DCC_ENABLE != 0;
        crate::info!("NFRAME LIVE dcc_probe reader {cmd} submit={} packet={:#x} gfx={} kind={kind} program={program:016x?} draw_addr={draw_shader_addrs:x?} site={site} cause={why} index={index:?} read={read} written={written:?} dcc={dcc} view={span:x?} t={words:08x?} {prior}",
            at.submit, at.packet, gfx + 1);
    });
}

fn dispatch_image_read(first: First) -> Option<DisplayRead> {
    let span = first.span?;
    (is_image_reader(first.name) && span.base == first.addr).then_some(DisplayRead {
        why: first.name, site: DisplayCheck::Direct("dispatch_image"), span, bytes: None,
    })
}

thread_local! {
    static DISPLAY_READ: Cell<Option<Option<DisplayRead>>> = const { Cell::new(None) };
    static EARLY_DISPLAY_DISPATCH: Cell<Option<(Arc<Mutex<DisplayTrace>>, At)>> = const { Cell::new(None) };
    static DRAW_ARGUMENT_READ: Cell<Option<(&'static str, GuestRange)>> = const { Cell::new(None) };
}

#[derive(Clone, Copy)]
enum DrawRead {
    Image(Span),
    Memory(GuestRange),
}

fn draw_read(at: At, skipped: bool, why: &str, first: Option<First>, image: Option<DisplayRead>, argument: Option<(&str, GuestRange)>) -> Option<DrawRead> {
    let f = first.filter(|f| skipped && f.name == why && f.addr == at.packet && f.span.is_none())?;
    if let Some((_, range)) = argument.filter(|(reason, _)| *reason == f.name && is_memory_reader(f.name)) {
        return Some(DrawRead::Memory(range));
    }
    let image = image.filter(|image| is_image_reader(f.name) && image.why == f.name)?;
    match image.site {
        DisplayCheck::Direct("sample_bind" | "sample_contents" | "storage_contents") => Some(DrawRead::Image(image.span)),
        DisplayCheck::Direct("texture_bytes") => image.bytes.map(DrawRead::Memory),
        _ => None,
    }
}

pub(super) fn trace_draw_argument_read(why: &'static str, range: GuestRange) {
    if DISPLAY_READ.get().is_some() {
        DRAW_ARGUMENT_READ.set(Some((why, range)));
    }
}

pub(super) fn trace_draw_sample_bind(why: &'static str, words: &[u32; 8], uses: ImageUses) {
    if !matches!(DISPLAY_READ.get(), Some(None)) { return; }
    let t = crate::gpu::desc::Tsharp::decode(words);
    let (lo, hi) = super::images::read_levels(&t, uses, false);
    let (first, count) = super::images::texture_layers(words);
    let span = Span { base: t.base, lo, hi, first, count };
    DISPLAY_READ.set(Some(Some(DisplayRead { why, site: DisplayCheck::Direct("sample_bind"), span, bytes: None })));
}

// Same view calculation as take_image, including fetch reach and one-level storage.
// This is the requested descriptor. Its failure alone does not identify a producer.
pub(super) fn trace_dispatch_bind(why: &'static str, index: usize, w: &[u32; 8], uses: ImageUses, read: bool, written: bool) {
    let display = matches!(DISPLAY_READ.get(), Some(None));
    // An uncompressed alias can fail on the same earlier DCC writer.
    let dcc = read && dcc_read_refusal(why) && DCC_COMMAND.with_borrow(Option::is_some);
    if !display && !dcc { return; }
    let t = crate::gpu::desc::Tsharp::decode(w);
    let (base, last) = super::images::view_range(&t);
    let (lo, hi) = if written { (base, base) } else { uses.reach.levels(base, last, t.min_lod) };
    if dcc {
        trace_dcc_reader("dispatch", "dispatch_bind", why, Some(index), w, (lo, hi), read, Some(written));
    }
    if !display { return; }
    let (first, count) = super::images::texture_layers(w);
    let span = Span { base: t.base, lo, hi, first, count };
    let site = DisplayCheck::DispatchBind { index, read, written };
    let binding = DisplayRead { why, site, span, bytes: None };
    DISPLAY_READ.set(Some(Some(binding)));
    // Observe the host's prior trace here, before the dispatch books its own
    // attempted outputs. Another queue may publish a write before call end.
    if binding.follows_input() && let Some((trace, at)) = EARLY_DISPLAY_DISPATCH.take() {
        trace.lock().snapshot_bind(at, span);
    }
}

pub(super) fn trace_texture(why: &'static str, site: &'static str, t: &[u32; 8], level: Option<u32>, bytes: Option<GuestRange>) {
    if let Some(level) = level
        && matches!(site, "sample_contents" | "storage_contents")
        && dcc_reader_reason(why, t)
    {
        trace_dcc_reader("draw", site, why, None, t, (level, level), true,
            (site == "sample_contents").then_some(false));
    }
    if !matches!(DISPLAY_READ.get(), Some(None)) { return; }
    let d = crate::gpu::desc::Tsharp::decode(t);
    let (lo, hi) = level.map_or_else(|| super::images::view_range(&d), |l| (l, l));
    let (first, count) = super::images::texture_layers(t);
    let span = Span { base: d.base, lo, hi, first, count };
    DISPLAY_READ.set(Some(Some(DisplayRead { why, site: DisplayCheck::Direct(site), span, bytes })));
}

pub(super) fn trace_attachment(why: &'static str, site: &'static str, base: u64, level: u32, (first, count): (u32, u32)) {
    if matches!(DISPLAY_READ.get(), Some(None)) {
        let span = Span { base, lo: level, hi: level, first, count };
        DISPLAY_READ.set(Some(Some(DisplayRead { why, site: DisplayCheck::Direct(site), span, bytes: None })));
    }
}

#[derive(Clone, Copy)]
struct DisplayEvent {
    at: At,
    gfx: u64,
    program: u64,
    result: &'static str,
    output: Span,
    input: Option<DisplayRead>,
    first: Option<(&'static str, u64)>,
}

type DisplayMemory = (u64, Option<(u32, u64, &'static str, u64)>);

const EARLY_DISPLAY_FLIPS: u64 = 4;
const EXTRA_DISPLAY_HOPS: usize = 8;
// Frozen predecessor depth for retained flips that are neither early nor the selected input.
const LATE_DISPLAY_HOPS: usize = 3;
const DISPLAY_BIND_CAP: usize = 512;
// Diagnostic only. Enough to retain multiple linked dispatches and draw writes.
const LONG_DISPLAY_HOPS: usize = 16;

struct DisplayBindPrior {
    attempted: Option<DisplayEvent>,
    recorded: Option<DisplayEvent>,
    overlap: Option<DisplayEvent>,
    upstream: Option<Arc<[DisplayEvent]>>,
    history_drops: u64,
}

struct DisplayEntry {
    event: DisplayEvent,
    overlap: Option<DisplayEvent>,
    // Initial flips and a selected later direct input keep EXTRA_DISPLAY_HOPS; every other retained flip keeps LATE_DISPLAY_HOPS. Copy the bounded prefix at refusal time.
    // Looking up a prior input at flip time can substitute a later writer.
    upstream: Option<Arc<[DisplayEvent]>>,
    recorded: Option<DisplayEvent>,
    memory: Option<DisplayMemory>,
}

impl DisplayEntry {
    fn upstream_for(&self, input: Span, hops: usize) -> Option<Arc<[DisplayEvent]>> {
        if !self.event.output.covers(&input) { return None; }
        let parent = self.overlap?;
        Some(std::iter::once(parent).chain(self.upstream.as_deref().unwrap_or_default().iter().copied())
            .take(hops).collect())
    }
}

#[derive(Default)]
struct DisplayTrace {
    // For a selected direct input, keep its previous writer's input at the
    // time the reader was recorded. Does not confer any queue ordering.
    later_input: Option<u64>,
    // Keep the previous writer at the time of refusal, even if another command
    // overwrites that cell before the flip. This is host observation order only.
    by_base: BTreeMap<u64, Vec<DisplayEntry>>,
    // The writer spans may be replaced before presentation. Keep only the
    // bounded, first-four-flip observations for exact dispatch binding errors.
    bind_priors: BTreeMap<At, DisplayBindPrior>,
    long: bool,
    drops: u64,
}

impl DisplayTrace {
    fn later_direct(&self, gfx: u64, r: DisplayRead) -> bool {
        (EARLY_DISPLAY_FLIPS..1024).contains(&gfx) && self.later_input == Some(r.span.base)
            && matches!(r.site, DisplayCheck::Direct(_)) && r.follows_input()
    }

    fn latest(&self, span: Span, recorded_only: bool) -> Option<&DisplayEntry> {
        self.by_base.get(&span.base)?.iter().rev().find(|e| (!recorded_only || e.event.result == "recorded") && e.event.output.intersects(&span))
    }

    fn prior_writers(&self, span: Span) -> (Option<&DisplayEntry>, Option<DisplayEvent>, Option<DisplayEvent>) {
        let mut previous = None;
        let mut attempted = None;
        let mut recorded = None;
        if let Some(history) = self.by_base.get(&span.base) {
            for entry in history.iter().rev().filter(|entry| entry.event.output.intersects(&span)) {
                previous.get_or_insert(entry);
                if entry.event.result == "recorded" {
                    recorded.get_or_insert(entry.event);
                } else {
                    attempted.get_or_insert(entry.event);
                }
                if attempted.is_some() && recorded.is_some() { break; }
            }
        }
        (previous, attempted, recorded)
    }

    fn snapshot_bind(&mut self, at: At, span: Span) {
        if self.bind_priors.len() >= DISPLAY_BIND_CAP { return; }
        let (previous, attempted, recorded) = self.prior_writers(span);
        let overlap = previous.map(|e| e.event);
        let hops = if self.long { LONG_DISPLAY_HOPS } else { EXTRA_DISPLAY_HOPS };
        let upstream = previous.and_then(|e| e.upstream_for(span, hops));
        self.bind_priors.insert(at, DisplayBindPrior { attempted, recorded, overlap, upstream, history_drops: self.drops });
    }

    fn record(&mut self, event: DisplayEvent, spans: &[Span], memory: Option<DisplayMemory>) {
        let input = event.input.filter(|r| r.follows_input());
        let early = event.gfx < EARLY_DISPLAY_FLIPS;
        let dispatch = input.is_some_and(|r| matches!(r.site, DisplayCheck::DispatchBind { .. }));
        // For late events consume this command's at-bind evidence exactly once.
        // The rendering thread can already have seen a newer alias by now.
        let late = if self.long && !early { self.bind_priors.remove(&event.at) } else { None };
        let bind_prior = if !dispatch { None } else if early { self.bind_priors.get(&event.at) } else { late.as_ref() };
        let (overlap, recorded, upstream) = if let Some(prior) = bind_prior {
            (prior.overlap, prior.recorded, prior.upstream.clone())
        } else if self.long && dispatch {
            // Truncation or a missing bind record cannot identify a prior writer.
            (None, None, None)
        } else {
            let previous = |recorded| input.and_then(|r| self.latest(r.span, recorded));
            let prior = previous(false);
            let overlap = prior.map(|e| e.event);
            let recorded = previous(true).map(|e| e.event);
            let upstream = if self.long && event.gfx < 1024 {
                prior.and_then(|e| e.upstream_for(input?.span, LONG_DISPLAY_HOPS))
            } else if early {
                prior.and_then(|e| e.upstream_for(input?.span, EXTRA_DISPLAY_HOPS))
            } else if (EARLY_DISPLAY_FLIPS..1024).contains(&event.gfx) {
                // The selected input keeps the full bounded chain. Any other retained flip freezes a
                // short one now, so a refusal keeps its causes without a later lookup.
                let hops = if input.is_some_and(|r| self.later_direct(event.gfx, r)) { EXTRA_DISPLAY_HOPS } else { LATE_DISPLAY_HOPS };
                // A late dispatch has no at-bind snapshot. Do not invent a
                // predecessor from a write observed after the bind failed.
                prior.filter(|e| e.event.input.is_some_and(|r| matches!(r.site, DisplayCheck::Direct(_))))
                    .and_then(|e| e.upstream_for(input?.span, hops))
            } else { None };
            (overlap, recorded, upstream)
        };
        for &output in spans {
            if self.by_base.len() >= 4096 && !self.by_base.contains_key(&output.base) {
                self.by_base.clear();
                self.drops += 1;
            }
            let history = self.by_base.entry(output.base).or_default();
            history.retain(|e| e.event.output != output || (e.event.result == "recorded") != (event.result == "recorded"));
            if history.len() >= 8 {
                history.remove(0);
                self.drops += 1;
            }
            history.push(DisplayEntry { event: DisplayEvent { output, ..event }, overlap, recorded, memory, upstream: upstream.clone() });
        }
    }

    fn line(&self, base: u64, gfx: u64, why: &str) -> String {
        let cell = Span { base, lo: 0, hi: 0, first: 0, count: 1 };
        let mut line = format!("NFRAME LIVE display_trace frame={} gfx={} display={base:#x} source={why} history_drops={}",
            crate::gpu::FRAMES.load(Ordering::Relaxed), gfx + 1, self.drops);
        let Some(DisplayEntry { event, overlap, recorded, memory, upstream }) = self.latest(cell, false) else { return line + " event=unknown" };
        let describe = |e: &DisplayEvent| {
            let mut text = format!("q{}#{} submit={} packet={:#x} gfx={} result={} program={:016x} span={:x?}",
                e.at.queue, e.at.seq, e.at.submit, e.at.packet, e.gfx + 1, e.result, e.program, e.output);
            if let Some(r) = e.input {
                let site = match r.site {
                    DisplayCheck::Direct(site) => site,
                    DisplayCheck::DispatchBind { .. } => "dispatch_bind",
                };
                text.push_str(&format!(" check={site} resource={:#x} view={:x?}", r.span.base, r.span));
                if let DisplayCheck::DispatchBind { index, read, written } = r.site {
                    text.push_str(&format!(" cause={} index={index} read={read} written={written}", r.why));
                    if gfx < EARLY_DISPLAY_FLIPS && r.follows_input() {
                        if let Some(prior) = self.bind_priors.get(&e.at) {
                            text.push_str(&format!(" bind_history_drops={}", prior.history_drops));
                            for (label, writer) in [("bind_attempt", prior.attempted), ("bind_recorded", prior.recorded)] {
                                if let Some(writer) = writer {
                                    text.push_str(&format!(" {label}={{q{}#{} submit={} packet={:#x} gfx={} result={} program={:016x} span={:x?} view_cells_covered={}}}",
                                        writer.at.queue, writer.at.seq, writer.at.submit, writer.at.packet, writer.gfx + 1,
                                        writer.result, writer.program, writer.output, writer.output.covers(&r.span)));
                                } else {
                                    text.push_str(&format!(" {label}=unknown"));
                                }
                            }
                        } else {
                            text.push_str(" bind_prior=unavailable");
                        }
                    }
                }
            } else {
                text.push_str(" resource=unknown");
            }
            text
        };
        line.push_str(&format!(" event=[{}]", describe(event)));
        if let Some(r) = event.input {
            if let Some(bytes) = r.bytes {
                line.push_str(&format!(" bytes={:#x}+{:#x}", bytes.base, bytes.len));
                match memory {
                    Some((stamp, Some((q, seq, name, program)))) => line.push_str(&format!(" refused_bytes=stamp{stamp}:q{q}#{seq}:{name} program={program:016x}")),
                    Some((stamp, None)) => line.push_str(&format!(" refused_bytes=stamp{stamp}:missing")),
                    None => line.push_str(" refused_bytes=unknown"),
                }
            }
            for (label, entry) in [("previous_overlap", overlap), ("last_recorded", recorded)] {
                if let Some(p) = entry {
                    line.push_str(&format!(" {label}=[{}] full_view={}", describe(p), p.output.covers(&r.span)));
                } else {
                    line.push_str(&format!(" {label}=unknown"));
                }
            }
            let cap = if self.long { LONG_DISPLAY_HOPS } else if event.gfx < EARLY_DISPLAY_FLIPS || self.later_direct(event.gfx, r) { EXTRA_DISPLAY_HOPS } else { LATE_DISPLAY_HOPS };
            if gfx < 1024 && let Some(mut p) = *overlap {
                let mut full = p.output.covers(&r.span);
                let mut ancestors = upstream.as_deref().unwrap_or_default().iter().enumerate();
                let end = loop {
                    if !full { break "partial_view"; }
                    if p.result == "recorded" { break "recorded"; }
                    let Some(input) = p.input else { break "input_unknown" };
                    if !input.follows_input() { break "binding_only"; }
                    let Some((i, next)) = ancestors.next() else {
                        break if upstream.as_ref().is_some_and(|a| a.len() == cap) { "limit" } else { "overlap_unknown" };
                    };
                    full = next.output.covers(&input.span);
                    line.push_str(&format!(" upstream{}=[{}] full_view={full}", i + 2, describe(next)));
                    p = *next;
                };
                line.push_str(&format!(" overlap_end={end}"));
            }
        }
        line
    }
}

impl LiveShared {
    fn trace_display_event(&self, images: &LockedImages, at: At, program: u64, why: &'static str, skipped: bool, read: Option<DisplayRead>, first: Option<First>) {
        let Some(trace) = &self.display_trace else { return };
        let gfx = self.counts.flips.load(Ordering::Relaxed);
        let spans = if skipped { images.attempted() } else { images.written() };
        let load = super::images::alias_probe::take_first_load(at, skipped, why);
        let retain = gfx < 1024 && !spans.is_empty();
        if !retain && self.full_display_trace && read.is_some_and(|r| matches!(r.site, DisplayCheck::DispatchBind { .. })) {
            trace.lock().bind_priors.remove(&at);
        }
        if !retain && load.is_none() { return; }
        let input = read.filter(|r| retain && skipped && r.matches(why));
        // Before publishing the current command. A byte-range note and a
        // matching image span are independent evidence, never interchangeable.
        let memory = input.and_then(|r| r.bytes).and_then(|r| self.words.look(r.base, r.len).refused)
            .map(|(stamp, _)| (stamp, self.ring.lock().by_rseq.get(&stamp).map(|m| (m.queue, m.seq, m.name, m.program))));
        let mut trace = trace.lock();
        // Snapshot before publishing the rejected draw. A previous observed writer is evidence,
        // not a statement that it owned all texels or caused the coverage loss.
        let prior = load.as_ref().map(|load| {
            let detail = |recorded| trace.latest(load.span, recorded).map(|entry| {
                let p = entry.event;
                (p.at, p.result, p.output, p.first, p.input.map(|r| (r.why, r.span)))
            });
            (detail(false), detail(true), trace.drops)
        });
        if retain {
            let event = DisplayEvent { at, gfx, program, result: if skipped { why } else { "recorded" }, output: spans[0], input, first: first.map(|h| (h.name, h.addr)) };
            trace.record(event, spans, memory);
        }
        drop(trace);
        if let (Some(load), Some((previous, recorded, drops))) = (load, prior) {
            load.report(why, previous, recorded, drops);
        }
    }
}

/// Only the first four gfx flips emit the original refusal ring summary. The refusal
/// book survives flips, so include the booking time and leave gaps explicit.
fn present_probe_line(info: &FlipInfo, gfx: u64, why: &str, held: bool, booked: Option<Walk>) -> String {
    let mut line = format!("NFRAME LIVE present_probe frame={} gfx={} display={:#x} size={}x{} source={why} held={held}",
        crate::gpu::FRAMES.load(Ordering::Relaxed), gfx + 1, info.address, info.width, info.height);
    if let Some(w) = booked && let Some(writer) = w.steps.first() && let Some(last) = w.steps.last() {
        line.push_str(&format!(" booked=q{}#{} packet={:#x} booked_flip={} refusal={} input={:#x} steps={} last=q{}#{} last_name={} last_input={:#x} last_program={:016x} cause={} end={}",
            writer.queue, writer.seq, writer.packet, writer.flip, writer.name, writer.addr,
            w.steps.len() - 1, last.queue, last.seq, last.name, last.addr, last.program, last.cause.unwrap_or("none"), w.end.text()));
    } else {
        line.push_str(" booked=unknown");
    }
    line
}

/// What the display walk's overwritten end leaves of the booking its last reader selected (`RefusedRing::retired_walk`): the booking, the
/// steps of its own chain and where that ends. Empty when the walk did not end overwritten or no copy of the booking was kept.
fn present_probe_retired(retired: Option<(u64, Walk)>) -> String {
    let Some((id, old)) = retired else { return String::new() };
    let Some(last) = old.steps.last() else { return String::new() };
    format!(" retired_root=booking:{id} retired_steps={} retired_last=q{}#{} retired_last_name={} retired_last_input={:#x} retired_last_program={:016x} retired_cause={} retired_end={}",
        old.steps.len() - 1, last.queue, last.seq, last.name, last.addr, last.program, last.cause.unwrap_or("none"), old.end.text())
}

/// How a flip's ordered proof of its display image stopped (G487, L1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DisplayProofStop {
    /// The copy cannot be recorded (no command buffer for it, or a recording that is not the copy's own): the flip shows no new picture.
    Cannot(&'static str),
    /// A proof of the display image's bytes is missing (a byte with no version, a writer not ordered, map or alias bookkeeping behind, ...):
    /// the copy is still recorded from the engine's own image. Never skipped for the missing proof.
    Missing(&'static str),
}

impl DisplayProofStop {
    /// The class of a refusal by `DisplayRead::pin`, `display_region` or the map check: only the copy's own recording mismatch (the ticket's
    /// copy would not be the one the proof names) cannot be built; every other name is a proof that is missing.
    fn of(why: &'static str) -> Self {
        if matches!(why, "display_copy_recording_mismatch") { Self::Cannot(why) } else { Self::Missing(why) }
    }

    fn why(self) -> &'static str {
        match self {
            Self::Cannot(why) | Self::Missing(why) => why,
        }
    }
}

/// Why `ImageStore::display_source` accepted a display surface without a proof of its contents under carry (G487), from the facts it judges:
/// no command that ran wrote the surface (it is the held image), and the first hole of its colour load (its name, if any). A hole is named
/// `read_before_write` or `color_attachment_load_unproven`, and it wins over the unwritten case, as in `display_source`. None: proven.
fn accepted_display_unproven(unwritten: bool, first_color_hole: Option<&str>) -> Option<&'static str> {
    match first_color_hole {
        Some(hole::READ_BEFORE_WRITE) => Some(hole::READ_BEFORE_WRITE),
        Some(_) => Some(super::draw::refusal::COLOR_LOAD_UNPROVEN),
        None => unwritten.then_some(super::livepresent::name::PRESENT_NOT_WRITTEN),
    }
}

/// Runs of adjacent ascending addresses of `words`: (address, values).
fn runs(words: &[(u64, u32)]) -> Vec<(u64, Vec<u32>)> {
    let mut out: Vec<(u64, Vec<u32>)> = Vec::new();
    for &(a, v) in words {
        match out.last_mut() {
            Some((base, vals)) if *base + 4 * vals.len() as u64 == a => vals.push(v),
            _ => out.push((a, vec![v])),
        }
    }
    out
}

impl LiveQueue {
    /// The present probe (`DS_LIVE_PRESENT_PROBE=1`, the first four gfx flips) and the display trace (`DS_LIVE_PRESENT_TRACE=1`, the first 1024):
    /// the booked refusal and the last writer of the display address, named by command and site, with `why` the source's reason (a refused
    /// source, an accepted one the store could not prove, or the ordered proof's refusal). Both are off by default: nothing runs then.
    fn display_diagnosis(&self, info: &FlipInfo, gfx: u64, probe: bool, trace: Option<&Arc<Mutex<DisplayTrace>>>, why: &str, held: bool) {
        if probe {
            let (booked, retired) = {
                let ring = self.shared.ring.lock();
                let booked = ring.display_refusal(info.address);
                // (A walk that ends `writer_overwritten` also names the booking the displaced writer's reader selected: diagnosis only.)
                let retired = booked.as_ref().and_then(|w| ring.retired_walk(w));
                (booked, retired)
            };
            crate::info!("{}{}", present_probe_line(info, gfx, why, held, booked), present_probe_retired(retired));
        }
        if let Some(trace) = trace {
            let line = trace.lock().line(info.address, gfx, why);
            crate::info!("{}", line);
        }
    }

    fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        self.shared.arena.locate(r)
    }

    /// A CP write over `ranges`, recorded or not: a fill the image store proved over them no longer holds (`memory_written`, as the replay's
    /// `cp_op` calls it before every CP operation). One take of the image store for all of them; the store's answer is a range test of its
    /// proofs.
    fn void_fills(&self, ranges: &[GuestRange]) {
        if ranges.is_empty() {
            return;
        }
        let mut g = self.shared.lock_images();
        for &r in ranges {
            self.shared.arena.mem.lock().clips.cut(r.base, r.base.saturating_add(r.len));
            g.0.memory_written(r);
        }
    }

    fn unrecorded(&self, r: GuestRange, why: &'static str) -> &'static str {
        self.shared.note_unrecorded(r, self.slot, &self.spine, why);
        self.holes.lock().note(why, 1);
        why
    }
}

impl super::lodfeed::LodSink for LiveQueue {
    /// The packet is a point in this queue's stream: the kernel that writes the game's entries and resets the feedback buffer is recorded here,
    /// behind the draws and dispatches that counted before it. An interval with a taint writes nothing (reset only) and the packet is skipped
    /// by the taint's name, the range of the game's buffer on the book as not written (a read of it stops, as a read of a refused writer's).
    ///
    /// A packet that is refused (a queue that is not the graphics queue, words no source gives a meaning, no kernel) books the part of the
    /// game's buffer the packet named as not written (a read of it stops by the refusal's name) and notes `lod_stats_after_refused_packet`
    /// into the interval: the feedback buffer was not reset, so the next packet's counts span both. Per packet (about one a frame): one
    /// decode, at most 32 interval entries compared, one `done_value` load for each entry of another queue.
    fn lod_stats(&self, at: At, addr: u64, size: u32, flags: u32) -> Result<(), &'static str> {
        use super::lodfeed as lod;
        if addr == 0 {
            return Ok(());
        }
        // The part of the game's buffer the packet named (a refused packet writes none of it).
        let named = GuestRange { base: addr, len: u64::from(size).min(rdna::translate::lodfeed::GAME_BYTES) };
        let refused = |why: &'static str| {
            if named.len != 0 {
                self.unrecorded(named, why);
            }
            Err(why)
        };
        // PAL defines GET_LOD_STATS in the ME (graphics engine) packet header only; the MEC (compute) header has no such packet.
        if !self.gfx {
            lod::taint(lod::packet_name::AFTER_REFUSED);
            return refused(lod::packet_name::NOT_GRAPHICS_QUEUE);
        }
        let plan = match lod::plan_process_packet(addr, size, flags, self.slot, &|q| self.spine.done_value(q)) {
            Ok(Some(plan)) => plan,
            Ok(None) => return Ok(()),
            Err(why) => return refused(why),
        };
        let d = GuestRange { base: addr, len: rdna::translate::lodfeed::GAME_BYTES };
        // A report that keeps the counters, over an interval that is tainted: nothing to write and nothing to reset. The game's range stays as it
        // was and is on the books as not written, by the taint's name (the interval keeps the taint, `Interval::peek_for`).
        if !plan.runs() {
            return Err(self.unrecorded(d, plan.taints.first().copied().unwrap_or(lod::name::FLAGS)));
        }
        let ring = self.shared.rings.get().map_or(0, |r| r.current().addr);
        let done = (|| {
            let b = self.locate(d)?;
            let content = match plan.taints.first() {
                Some(why) => super::resource::Content::Unknown(*why),
                None => super::resource::Content::Plain,
            };
            let mut rec = self.rec.lock();
            self.cp_store(at, &mut rec, d, b, |_| content, |rec| rec.cp_lod_stats(b, &plan, ring))
        })();
        match done {
            Ok(()) => {
                self.shared.cut_fresh();
                match plan.taints.first() {
                    Some(why) => Err(self.unrecorded(d, *why)),
                    None => Ok(()),
                }
            }
            Err(n) => {
                lod::packet_refused();
                Err(self.unrecorded(d, n))
            }
        }
    }
}

/// CP writes in the resource history. The first lines of a CP write that was recorded and could not be published are logged (the count is kept).
static CP_UNPUBLISHED: AtomicU64 = AtomicU64::new(0);
/// The name of the last one (for tests).
#[cfg(test)]
static CP_LAST: Mutex<Option<&'static str>> = Mutex::new(None);

fn note_cp_unpublished(why: &'static str, r: GuestRange) {
    #[cfg(test)]
    { *CP_LAST.lock() = Some(why); }
    if CP_UNPUBLISHED.fetch_add(1, Ordering::Relaxed) < 24 {
        crate::info!("NFRAME LIVE cp_unpublished {why} {:#x}+{:#x}", r.base, r.len);
    }
}

/// The lines `map_work site=submission` prints (one per apply at a game submission start), and the most.
static MAP_WORK_LINES: AtomicU64 = AtomicU64::new(0);
const MAP_WORK_LINES_MAX: u64 = 48;

/// What one poll's map work was, for the capped line: how many events and changes, the first three events (map generation, start, end) and
/// whether one covers the whole address space (the feed's overflow event, which every dense image meets).
fn map_work_text(events: &[super::images::sparse::MapEvent], changes: usize) -> String {
    let first = events.iter().take(3).map(|e| format!("{}:{:#x}-{:#x}", e.map_gen, e.start, e.end)).collect::<Vec<_>>().join(",");
    let whole = events.iter().any(|e| e.start == 0 && e.end == u64::MAX);
    format!("events={} changes={changes} whole={whole} first=[{first}]", events.len())
}

/// The recorder a submission start's map work is recorded with: the gfx recorder when the depth branch holds it (the queue's own is then not
/// locked, so a gfx queue never takes its one recorder twice), else the calling queue's own.
fn submission_recorder<'a>(gfx: Option<&'a Mutex<SpineRecorder>>, own: &'a Mutex<SpineRecorder>) -> parking_lot::MutexGuard<'a, SpineRecorder> {
    gfx.unwrap_or(own).lock()
}

impl LiveQueue {
    /// The game's map changes the feed left (`PendingMaps`) reach the images with this call's recorder (`ImageStore::map_work`), as a texture
    /// fetch does. Returns whether work was owed. Nothing owed: one relaxed load.
    fn apply_owed_map_work(&self, rec: &mut dyn Recorder) -> bool {
        if !self.shared.maps_waiting() {
            return false;
        }
        let arena = QueueArena::new(&self.shared.arena, &self.spine, self.slot);
        let mut sink = LiveHoles::new(self.holes.clone());
        let mut io = Io { arena: &arena, rec, holes: &mut sink };
        let mut g = self.shared.lock_images();
        g.0.live_caller(self.slot);
        g.0.map_work(&mut io);
        true
    }

    /// The backing a CP write over `region` publishes against: the same runs a dispatch reading the bytes pins (`resolve::resident_runs`).
    /// None: an image (or the metadata of one) holds some of the bytes, and the image store owns what a CP write does to them (`void_fills`,
    /// `meta_filled`). A buffer or host version of the bytes is no reason: the publication cuts it (`History::publish`).
    fn cp_runs(&self, region: super::resource::Region) -> Result<Option<Vec<super::resource::Backing>>, &'static str> {
        let arena = QueueArena::new(&self.shared.arena, &self.spine, self.slot);
        let images = LockedImages::new(self.shared.clone(), self.slot);
        let runs = super::resolve::resident_runs(&arena, &images, region)?;
        let mut cuts = Vec::new();
        images.with_aliases(&mut |aliases| aliases.cuts(region, &runs, &mut cuts))?;
        let image_held = cuts.iter().any(|cut| matches!(cut.affected.resource,
            super::resource::Resource::Image { .. } | super::resource::Resource::Metadata(_)));
        Ok((!image_held).then_some(runs))
    }

    /// What a CP copy leaves in its destination: the source's bytes. The copy ran on the GPU, so the destination holds what the source's memory
    /// held in queue order, whether or not the history can prove every version of it. A source whose proof is missing (a name of the P list,
    /// `resolve::carries`, or the pending dependency) is a copy that ran unproven (owner G487): the destination is `Plain` and the copy is
    /// counted in the unproven census by that name, rooted at the history's blocker of the source when it named one. Any other answer (a
    /// refusal that is not a missing proof) keeps `Unknown` as before.
    fn cp_source_content(&self, op: super::resource::Operation, bytes: GuestRange, buffer: BufRef) -> super::resource::Content {
        use super::resource::{Access, Content, Dependency, Region, Resource};
        let region = Region { resource: Resource::Buffer(buffer), bytes, rect: None, z: None, samples: None };
        let arena = QueueArena::new(&self.shared.arena, &self.spine, self.slot);
        let images = LockedImages::new(self.shared.clone(), self.slot);
        let runs = match super::resolve::resident_runs(&arena, &images, region) {
            Ok(runs) => runs,
            Err(why) => return cp_source_unready(op.at, bytes, why),
        };
        let access = Access::Gpu { op, usage: Use::TransferSrc };
        match arena.visibility().and_then(|visibility| visibility.check(access, region, &runs)) {
            Ok(Dependency::Ready) => Content::Plain,
            Ok(_) => cp_source_unready(op.at, bytes, CP_COPY_SOURCE_DEPENDENCY_PENDING),
            Err(why) => cp_source_unready(op.at, bytes, why),
        }
    }

    /// Records a CP write of `r` (`record`) and publishes its version (`content`, given the operation that wrote it) in the resource history,
    /// in the queue's order, so a later dispatch reading the bytes pins it. Nothing is published, and the write is recorded as before, when the
    /// history is not on (no providers), when an image holds some of the bytes, or when the bytes' backing is not at hand: the last is counted.
    /// Cost: one backing lookup, one alias query and one history publication per CP write.
    fn cp_store(
        &self, at: At, rec: &mut SpineRecorder, r: GuestRange, b: BufRef,
        content: impl FnOnce(super::resource::Operation) -> super::resource::Content,
        record: impl FnOnce(&mut SpineRecorder) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        if r.len == 0 || self.shared.arena.resource_providers.get().is_none() {
            return record(rec);
        }
        let region = super::resource::Region { resource: super::resource::Resource::Buffer(b), bytes: r, rect: None, z: None, samples: None };
        // Map work still owed (the feed's change after a submission start that has not applied it) is applied first, as the flip pin does: the
        // backing query below refuses `resource_maps_pending` while it waits, and the word would be recorded with no version. Nothing owed:
        // one relaxed load. (An instance open in this queue's command buffer ends first: the copies of the work cannot sit inside it.)
        if self.shared.maps_waiting() {
            let _call = InCall::new(&self.shared.flight, self.slot);
            rec.begin_call();
            rec.end_rendering();
            self.apply_owed_map_work(&mut *rec);
        }
        match self.cp_runs(region) {
            Ok(Some(runs)) => {
                let (done, unpublished) = rec.cp_publish(at, region, &runs, content, record);
                if let Some(why) = unpublished {
                    note_cp_unpublished(why, r);
                }
                done
            }
            Ok(None) => {
                note_cp_unpublished("cp_write_over_image_memory", r);
                record(rec)
            }
            Err(why) => {
                note_cp_unpublished(why, r);
                record(rec)
            }
        }
    }

    fn note_word_replacements(&self, words: &[(u64, u32)], mapping: u64) {
        if !self.shared.words.has_notes() { return; }
        for run in words.chunk_by(|a, b| {
            let a = a.0 & !3;
            let b = b.0 & !3;
            b >= a && b - a <= 4
        }) {
            let base = run[0].0 & !3;
            let last = run[run.len() - 1].0 & !3;
            self.shared.arena.note_replacement(&self.spine, self.slot, GuestRange { base, len: last - base + 4 }, mapping);
        }
    }
}

impl LiveCp for LiveQueue {
    fn recording(&self) -> bool {
        self.spine.holds_work(self.slot)
    }

    fn before_submission(&self) {
        self.shared.sparse_submission(&self.spine, &self.holes, &self.rec);
    }

    fn stream_words(&self, at: At, words: &[(u64, u32)], label: Option<(u64, u64, bool)>) -> Result<StreamWords, Stop> {
        // Each run of adjacent words is one update of the game's memory in the stream (the stream is their one writer).
        let mut recorded = 0;
        let mut refused = None;
        let rs = runs(words);
        let spans: Vec<GuestRange> = rs.iter().map(|(a, v)| GuestRange { base: *a, len: 4 * v.len() as u64 }).collect();
        self.void_fills(&spans);
        let mapping = crate::mem::MAP_GEN.load(Ordering::Acquire);
        for (addr, vals) in rs {
            let r = GuestRange { base: addr, len: 4 * vals.len() as u64 };
            let done = (|| {
                let b = self.locate(r)?;
                let mut rec = self.rec.lock();
                self.cp_store(at, &mut rec, r, b, |_| super::resource::Content::Plain, |rec| rec.cp_write(b, &vals))
            })();
            if let Err(n) = done {
                refused = Some(self.unrecorded(r, if n == hole::ARENA_GAP { name::CP_NOT_RECORDED } else { n }));
                break;
            }
            recorded += vals.len();
        }
        if recorded == 0 {
            return Ok(StreamWords { recorded, batch: None, refused });
        }
        let taken = words[..recorded].to_vec();
        let batch = self.spine.book_stream_words(self.slot, taken, if recorded == words.len() { label } else { None })?;
        self.shared.arena.note_cp_words(&words[..recorded], self.slot, batch);
        self.note_word_replacements(&words[..recorded], mapping);
        if recorded == words.len() {
            self.shared.book.replace_arguments(self.slot, &spans, mapping);
        }
        self.shared.cut_fresh();
        Ok(StreamWords { recorded, batch: Some(batch), refused })
    }

    fn cpu_words(&self, at: At, words: &[(u64, u32)], batch: u64, stream: bool) -> Result<(), &'static str> {
        let mapping = crate::mem::MAP_GEN.load(Ordering::Acquire);
        self.shared.arena.note_cp_words(words, self.slot, batch);
        self.note_word_replacements(words, mapping);
        self.shared.cut_fresh();
        let rs = runs(words);
        let spans: Vec<GuestRange> = rs.iter().map(|(a, v)| GuestRange { base: *a, len: 4 * v.len() as u64 }).collect();
        self.void_fills(&spans);
        if !stream {
            return Ok(());
        }
        for (addr, vals) in rs {
            let r = GuestRange { base: addr, len: 4 * vals.len() as u64 };
            let done = (|| {
                let b = self.locate(r)?;
                let mut rec = self.rec.lock();
                self.cp_store(at, &mut rec, r, b, |_| super::resource::Content::Plain, |rec| rec.cp_write(b, &vals))
            })();
            if let Err(n) = done {
                return Err(self.unrecorded(r, if n == hole::ARENA_GAP { name::CP_NOT_RECORDED } else { n }));
            }
        }
        // (The stream wrote them at their place: this queue's later GPU reads of them are ordered after that write.)
        self.spine.mark_streamed(self.slot, batch, words);
        self.shared.book.replace_arguments(self.slot, &spans, mapping);
        Ok(())
    }

    fn copy(&self, at: At, dst: u64, src: u64, bytes: u64) -> Result<(), &'static str> {
        let (s, d) = (GuestRange { base: src, len: bytes }, GuestRange { base: dst, len: bytes });
        self.void_fills(&[d]);
        let mapping = crate::mem::MAP_GEN.load(Ordering::Acquire);
        let done = (|| {
            let (sb, db) = (self.locate(s)?, self.locate(d)?);
            let mut rec = self.rec.lock();
            self.cp_store(at, &mut rec, d, db, |op| self.cp_source_content(op, s, sb), |rec| rec.cp_copy(sb, db))
        })();
        if done.is_ok() {
            if self.shared.note_copy(s, d, self.slot, &self.spine) {
                self.shared.arena.note_replacement(&self.spine, self.slot, d, mapping);
            }
            self.shared.cut_fresh();
            // The recorded copy wrote every destination byte in queue order: a replacement of older refused arguments from a clean source.
            self.shared.book.replace_copied_arguments(self.slot, s, d, mapping);
        }
        done.map_err(|n| self.unrecorded(d, n))
    }

    fn fill(&self, at: At, dst: u64, value: u32, bytes: u64) -> Result<(), &'static str> {
        self.fill_with(at, dst, value, bytes, None)
    }

    fn fill_with(&self, at: At, dst: u64, value: u32, bytes: u64, regs: Option<super::metaclear::ClearRegs>) -> Result<(), &'static str> {
        let d = GuestRange { base: dst, len: bytes };
        self.void_fills(&[d]);
        let mapping = crate::mem::MAP_GEN.load(Ordering::Acquire);
        let done = (|| {
            let b = self.locate(d)?;
            let mut rec = self.rec.lock();
            self.cp_store(at, &mut rec, d, b, |_| super::resource::Content::Clear(super::resource::ClearValue::Fill(value)),
                |rec| rec.cp_fill(b, value))
        })();
        if done.is_ok() {
            self.shared.cut_fresh();
            // ALIAS-07b: the DMA fill's word over a depth target's HTILE (`void_fills` reported the write first).
            if bytes != 0 {
                // The registers are the DMA packet's own (`Executor::dma_fill_regs`), never a later draw's.
                self.shared.lock_images().0.meta_filled_with(d, value, regs);
                self.shared.book.replace_arguments(self.slot, &[d], mapping);
            }
        }
        done.map_err(|n| self.unrecorded(d, n))
    }

    fn stamp(&self, top: bool) -> Result<u64, &'static str> {
        self.rec.lock().cp_stamp(top)
    }

    fn before_flip_at(&self, info: &FlipInfo, at: At) -> Option<super::livepresent::Ticket> {
        // Only the gfx queue's flip, and only with a present worker to show the picture.
        if !self.gfx || !super::present::started() {
            return None;
        }
        if let Err(why) = self.shared.sync_cpu_resource_events() {
            self.holes.lock().note(why, 1);
            return None;
        }
        // A call of this queue like a consumer's: the surface it names is not freed before the copy is recorded (`Flight`).
        let _call = InCall::new(&self.shared.flight, self.slot);
        let mut rec = self.rec.lock();
        rec.begin_call();
        self.shared.leaf.close();
        // The game's map changes the feed left reach the images only through `map_work`: a display pin made before it would refuse
        // `resource_maps_pending` for work already owed (the compute and draw pins apply it first). Nothing owed: one relaxed load.
        self.apply_owed_map_work(&mut *rec);
        let gfx = self.shared.counts.flips.load(Ordering::Relaxed);
        static PROBE: OnceLock<bool> = OnceLock::new();
        let probe = gfx < 4 && *PROBE.get_or_init(|| std::env::var("DS_LIVE_PRESENT_PROBE").as_deref() == Ok("1"));
        let trace = self.shared.display_trace.as_ref().filter(|_| gfx < 1024);
        let diagnose = probe || trace.is_some();
        let (source, missing, accepted, held) = {
            let g = self.shared.lock_images();
            let source = g.0.display_source(info.address);
            let held = diagnose && g.0.held(info.address).is_some();
            let missing = match source {
                Ok(Some(_)) => None,
                _ if diagnose => Some((source.err().unwrap_or(super::livepresent::name::PRESENT_NOT_WRITTEN), held)),
                _ => None,
            };
            // A source the store accepted under carry without a proof of its contents (L3: `display_source` counts it and answers
            // `Ok(Some(_))`, so `missing` is None). Judged again from the same facts, and only while a diagnosis is on: the probe and the
            // trace name the display's last writer for it as they do for a refused source.
            let accepted = match source {
                Ok(Some(surface)) if diagnose => {
                    let hole = (surface.aspect == vk::ImageAspectFlags::COLOR)
                        .then(|| g.0.color_load_holes(&surface, (0, 1), (0, 0, surface.extent.width, surface.extent.height)))
                        .and_then(|holes| holes.into_iter().next());
                    accepted_display_unproven(g.0.written(info.address).is_none(), hole.as_ref().map(|hole| hole.name.as_str()))
                }
                _ => None,
            };
            (source, missing, accepted, held)
        };
        if let Some((why, held)) = missing {
            self.display_diagnosis(info, gfx, probe, trace, why, held);
        }
        let surface = match source {
            Ok(surface) => surface,
            Err(why) => {
                // A written surface whose contents are not proven (a color load hole): no copy, the last picture stays. Counted in the present
                // row apart from `present_not_written`, which only `prepare` counts.
                super::livepresent::note_display_unproven();
                self.holes.lock().note(why, 1);
                return None;
            }
        };
        let mut presenter = self.present.lock();
        let ticket = if let Some(surface) = surface && self.shared.arena.resource_providers.get().is_some() {
            let proof = (|| -> Result<super::livepresent::DisplayRead, DisplayProofStop> {
                use super::resource::WriteClaims;
                let arena = QueueArena::new(&self.shared.arena, &self.spine, self.slot);
                let region = {
                    let g = self.shared.lock_images();
                    if self.shared.maps_waiting() {
                        return Err(DisplayProofStop::of("resource_maps_pending"));
                    }
                    g.0.display_region(surface).map_err(DisplayProofStop::of)?
                };
                rec.cmd();
                // No command buffer to record the copy in: nothing can be copied.
                let op = rec.operation(at, 0).map_err(DisplayProofStop::Cannot)?;
                let mut images = LockedImages::new(self.shared.clone(), self.slot);
                super::livepresent::DisplayRead::pin(&arena, &mut images, region, op).map_err(DisplayProofStop::of)
            })();
            match proof {
                Ok(source) => {
                    if let Some(why) = accepted {
                        self.display_diagnosis(info, gfx, probe, trace, why, held);
                    }
                    presenter.prepare_ordered(source, info, &mut *rec, &self.shared.leaf).ok()?
                }
                Err(stop) => {
                    // G487: a missing proof of the display image's bytes does not drop the flip. The hole is noted (by its name, once); the
                    // flip was counted unproven once, where `display_source` accepted the surface. The copy is the plain one: `vkCmdCopyImage`
                    // from the engine's own image in this batch, the bytes as they stand in queue order. Only a copy that cannot be recorded
                    // shows no new picture.
                    self.holes.lock().note(stop.why(), 1);
                    if diagnose {
                        self.display_diagnosis(info, gfx, probe, trace, stop.why(), held);
                    }
                    match stop {
                        DisplayProofStop::Cannot(_) => return None,
                        DisplayProofStop::Missing(_) => presenter.prepare(Some(surface), info, &mut *rec, &self.shared.leaf).ok()?,
                    }
                }
            }
        } else if surface.is_some() {
            if let Some(why) = accepted {
                self.display_diagnosis(info, gfx, probe, trace, why, held);
            }
            presenter.prepare(surface, info, &mut *rec, &self.shared.leaf).ok()?
        } else {
            // No engine image holds the display address (N8): under carry the store makes the picture from the game's display memory by the
            // registered size, pitch and tiling (`display_pick`), or answers Unmapped (black) / NoImage (strict: today's `prepare(None)`).
            let picked = {
                let arena = QueueArena::new(&self.shared.arena, &self.spine, self.slot);
                let mut sink = LiveHoles::new(self.holes.clone());
                let mut io = Io { arena: &arena, rec: &mut *rec, holes: &mut sink };
                let mut g = self.shared.lock_images();
                g.0.live_caller(self.slot);
                match &mut g.0 {
                    StoredImages::Native(n) => n.display_pick(&mut io, &super::images::display_memory::DisplayBuffer::registered(info)),
                    _ => Ok(super::images::display_memory::Picked::NoImage),
                }
            };
            match picked {
                Ok(super::images::display_memory::Picked::Surface { surface, at, from }) => presenter.prepare_picked(surface, at, from, info, &mut *rec, &self.shared.leaf).ok()?,
                Ok(super::images::display_memory::Picked::Unmapped) => presenter.prepare_unmapped(info, &mut *rec, &self.shared.leaf).ok()?,
                Ok(super::images::display_memory::Picked::NoImage) => presenter.prepare(None, info, &mut *rec, &self.shared.leaf).ok()?,
                Ok(super::images::display_memory::Picked::Staged(s)) => presenter.prepare_staged(s, info, &mut *rec, &self.shared.leaf).ok()?,
                Err(why) => {
                    super::livepresent::note_display_unproven();
                    self.holes.lock().note(why, 1);
                    return None;
                }
            }
        };
        if let Some(id) = ticket.validation_copy() {
            let effect = super::submit::Effect::PresentCopy { id, recording: rec.recording() };
            if self.spine.after_recorded(self.slot, effect) != Ok(true) {
                self.holes.lock().note("present_copy_batch_unavailable", 1);
                return None;
            }
        }
        Some(ticket)
    }

    fn flip(&self) {
        let t = self.gfx.then(std::time::Instant::now);
        if self.gfx {
            self.shared.flip();
        }
        if self.gfx {
            self.shared.end_epoch(&self.spine);
            // The draw lane's frame (L4): its instance and state are dropped (the batch ended at the flip) and its device moves to the next
            // frame's resources, once the device has finished them.
            if let Some(SendDraw(draw)) = self.draw.lock().as_mut() {
                draw.flip();
            }
            // Holes past the line cap: one totals line per flip (a lock of the leaf map and nothing else when there were none).
            if let Some(line) = TOTALS.take_line(crate::gpu::FRAMES.load(Ordering::Relaxed)) {
                crate::info!("{line}");
            }
        }
        // The counted write-watch probe (off unless DS_LIVE_WW_PROBE=1): one cached bool read per flip when off.
        if self.gfx && super::wwprobe::on() {
            if let Some(w) = LIVE_WINDOWS.get() {
                super::wwprobe::flip(&w.ranges(), &|| self.shared.lock_images().0.held_ranges());
            }
        }
        if let Some(t) = t {
            self.shared.counts.flips.fetch_add(1, Ordering::Relaxed);
            self.shared.counts.flip_us.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
    }

    fn end_submission(&self, skips: &mut super::Skips) {
        // The reader's own stops since the last submission end (its `skips` only grow) are holes of the census count; the holes the
        // consumers named were counted when they were named (`HoleLog::note`) and are merged below, after the stops are told apart.
        let stops = if skips.is_empty() { None } else { Some(skips.since(&self.stops_seen.lock())) };
        for (n, c) in self.holes.lock().take() {
            skips.note_count(n, c);
        }
        // Named apart from the holes: GPU reads refused over a pending CPU effect, and addresses the write history could not record.
        skips.note_count(super::submit::pending::GPU_READ_OF_PENDING_CP_EFFECT, self.shared.arena.take_cp_effect_reads());
        skips.note_count(super::submit::pending::WRITE_HISTORY_FULL, self.spine.take_hist_full(self.slot));
        if let Some(stops) = stops {
            let mut named = BTreeMap::new();
            stops.add_into(&mut named);
            for (n, c) in named {
                count::note_holes(intern(&n), c);
            }
        }
        // Everything in `skips` now (the holes and the two named-apart counts above included) is seen: the next call counts only new stops.
        if !skips.is_empty() {
            *self.stops_seen.lock() = skips.clone();
        }
    }
}

/// The reader's dispatch sink: a dispatch of an identified program goes to the queue's `SeamCompute` through the live
/// context (the sched.rs adapter, with no baton and no read back). The queue's call holds its recorder and nothing else: the image
/// store is taken per method (`LockedImages`), the unrun book per query, and the call's notes are published once at its end.
pub struct LiveDispatch {
    shared: Arc<LiveShared>,
    spine: Arc<Spine>,
    slot: usize,
    /// The gfx queue's: a dispatch there ends the open rendering instance first (Vulkan, VUID-vkCmdDispatch-renderpass-10672).
    gfx: bool,
    rec: Arc<Mutex<SpineRecorder>>,
    holes: Arc<Mutex<HoleLog>>,
    consumer: SeamCompute,
    images: LockedImages,
    /// The queue's draw lane (see `DrawCell`).
    draw: DrawCell,
}

// SAFETY: the sink is used by its queue's reader thread only (the compute book owns it); the consumer's device objects are
// plain handles, and its image store is behind the shared mutex.
unsafe impl Send for LiveDispatch {}

impl LiveDispatch {
    // Called only when an attachment source sample has already been selected.
    // The WordBook lookup happens after the gate, before this call's own notes.
    fn attachment_argument_source(&self, dispatch: &DispatchPacket, why: &str, delta: &Unrun) -> String {
        if why != refusal::INDIRECT_ARGS_UNRUN_WRITER {
            return String::new();
        }
        let Some(range) = dispatch.indirect else {
            return String::new();
        };
        let seen = delta.live_read.get().filter(|seen| seen.range == range);
        let latest = self.shared.words.look(range.base, range.len).refused;
        let ring = self.shared.ring.lock();
        let identify = |stamp: Option<u64>| stamp.and_then(|stamp| ring.get(stamp).map(|writer| {
            (writer.queue, writer.seq, writer.packet, writer.program, writer.name, writer.addr, writer.would, writer.ranges)
        }));
        let first = seen.and_then(|seen| seen.first);
        let detail = seen.and_then(|seen| seen.detail_stamp);
        let unknown = seen.and_then(|seen| seen.unknown);
        let issue_writer = identify(seen.and_then(|read| {
            whole_read_writer(read, delta.live_latest.get()).filter(|stamp| ring.get(*stamp).is_some()).or(detail.or(first))
        }));
        let unknown_writer = identify(unknown);
        let latest_writer = identify(latest.map(|(stamp, _)| stamp));
        drop(ring);
        format!(
            " args_source={range:x?} issue={seen:x?} issue_range_writer={issue_writer:x?} issue_unknown_writer={unknown_writer:x?} prepublish_refused={latest:x?} prepublish_writer={latest_writer:x?}"
        )
    }

    #[inline]
    fn probe_verdict(&self, at: &At, program: Option<u64>, outcome: &'static str, reason: &'static str, first: Option<First>, delta: &Unrun) {
        use super::lr::host::command_probe::{self, Dispatch};
        if !command_probe::active() { return }
        let read = delta.live_read.get().copied();
        let stamp = match read {
            Some(r) if r.known => r.detail_stamp.or(r.first),
            Some(r) => r.unknown,
            None => delta.live_first_rseq,
        };
        let writer = stamp.and_then(|stamp| {
            self.shared.ring.lock().get(stamp).map(|r| (r.queue, r.seq, r.packet, r.name))
        });
        command_probe::dispatch(Dispatch {
            at: *at, program, outcome, reason, hole: first.map(|h| (h.name, h.addr)),
            read, unknown: delta.live_first_rseq, writer,
        });
    }
}

/// The history's answer for a CP copy whose source has a version this operation may not read yet (a writer the game did not order before the copy).
const CP_COPY_SOURCE_DEPENDENCY_PENDING: &str = "cp_copy_source_dependency_pending";

/// What a CP copy leaves in its destination when the history cannot prove its source (`why`): `Plain` and an unproven count for a missing
/// proof (`cp_copy_source_dependency_pending` or a name of the P list), `Unknown(why)` for any other refusal.
fn cp_source_unready(at: At, source: GuestRange, why: &'static str) -> super::resource::Content {
    if why != CP_COPY_SOURCE_DEPENDENCY_PENDING && !super::resolve::carries(why) {
        return super::resource::Content::Unknown(why);
    }
    let reason = super::issue::taint::TaintReason { kind: why.to_string(), addr: source.base, roots: Vec::new(), more: 0 };
    refusal_census::note_unproven(at, refusal_census::Command::Cp, &[reason], refusal_census::take_blocker(&at, source.base));
    super::resource::Content::Plain
}

/// The reasons a call that ran left in its taint book (`Unrun::taint`, owner G487: a command whose input had no proof runs on the game's memory
/// as it is and the reasons are counted). Empty for a clean call, which costs one length check of an empty map.
fn unproven_reasons(delta: &Unrun) -> Vec<super::issue::taint::TaintReason> {
    if delta.taint.cmds.is_empty() {
        return Vec::new();
    }
    delta.taint.cmds.values().flatten().cloned().collect()
}

/// Counts a call that ran with unproven inputs (`refusal_census::note_unproven`): by reason always, by root with the census on. A reason with
/// no root command gets the history blocker the visibility check noted for its read (`take_blocker`). The call books exactly as a clean one
/// (`book_command`): it raised no hole and noted no write as unrun. `extra`: a reason of the live wrapper's own (`draw_no_call_unproven`),
/// counted as a call of its own.
fn note_unproven_call(at: &At, command: refusal_census::Command, delta: &Unrun, extra: Option<&'static str>) {
    let reasons = unproven_reasons(delta);
    if !reasons.is_empty() {
        let blocker = reasons.iter().filter(|r| r.roots.is_empty()).find_map(|r| refusal_census::take_blocker(at, r.addr));
        refusal_census::note_unproven(*at, command, &reasons, blocker);
    }
    if let Some(kind) = extra {
        let reason = super::issue::taint::TaintReason { kind: kind.to_string(), addr: at.packet, roots: Vec::new(), more: 0 };
        refusal_census::note_unproven(*at, command, &[reason], None);
    }
}

impl DispatchSink for LiveDispatch {
    fn dispatch(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs) -> Verdict {
        let sh = self.shared.clone();
        super::gputime::note_program(self.slot, program);
        let _call = InCall::new(&sh.flight, self.slot);
        let dcc = DccCommandScope::begin(&sh, *at, "dispatch", Some(program), None);
        if self.gfx {
            // (L4: a dispatch on the gfx queue ends the open rendering instance and drops the draw lane's batch state first.)
            if let Some(SendDraw(draw)) = self.draw.lock().as_mut() {
                draw.close();
            }
        }
        let mut delta = Unrun {
            cmd: at.seq,
            live_indirect_slot: d.indirect.map(|_| self.slot),
            ..Unrun::default()
        };
        self.images.set_occurrence(*at);
        let mut rec = self.rec.lock();
        rec.begin_call();
        sh.staging_pressure(&mut rec);
        let mut holes = LiveHoles::new(self.holes.clone());
        if let Err(why) = sh.sync_cpu_resource_events() {
            holes.hole(Hole::new(why, at.packet));
        }
        let mut capture_bind = false;
        if let Some(trace) = &sh.display_trace {
            DISPLAY_READ.set(Some(None));
            let limit = if sh.full_display_trace { 1024 } else { EARLY_DISPLAY_FLIPS };
            capture_bind = sh.counts.flips.load(Ordering::Relaxed) < limit;
            if capture_bind {
                EARLY_DISPLAY_DISPATCH.set(Some((trace.clone(), *at)));
            }
        }
        // (A descriptor word a pending GPU write covers is refused by the arena, `desc_block_gpu_written`, and the dispatch is a
        // named hole; nothing is read back.)
        // Exact buffer placement stops at its first failure. Extent lookups,
        // including those made to account for unrecorded outputs, do not write this.
        let cp_refusal = Cell::new(None);
        let mut verdict = {
            let mut qa = QueueArena::new(&sh.arena, &self.spine, self.slot);
            qa.copy_probe = copy_probe_address().map(|word| (word, *at));
            qa.dispatch_cp_refusal = Some(&cp_refusal);
            let mut cx = Ctx::live_call(Io { arena: &qa, rec: &mut *rec, holes: &mut holes }, &mut self.images, &*sh.shaders, UnrunBook::live_call(&sh.book, &mut delta));
            sh.arm(&mut cx);
            self.consumer.set_picture(sh.counts.flips.load(Ordering::Acquire));
            self.consumer.dispatch(at, d, program, regs, &mut cx)
        };
        if let Err(why) = rec.protect_unrecorded(*at, |region| note_unrecorded_sibling(&mut delta, region)) {
            holes.hole(Hole::new(why, at.packet));
            verdict = Verdict::Skip(why);
        }
        #[cfg(test)]
        if let Verdict::Skip(reason) | Verdict::SkipDetail(reason, _) = verdict {
            use super::resource::fixtures::joined::proof::{Event, observe};
            observe(|| Event::Refused { at: *at, program, region: None, reason });
        }
        if capture_bind {
            EARLY_DISPLAY_DISPATCH.set(None);
        }
        self.images.finish();
        self.images.void_unknown(&delta);
        let (skipped, why) = match &verdict {
            Verdict::Done => (false, "dispatch_not_run"),
            Verdict::Skip(n) | Verdict::SkipDetail(n, _) => (true, *n),
        };
        if skipped && why == refusal::BUFFER_UNRESOLVED && let Some(receipt) = cp_refusal.into_inner()
            && holes.1.is_some_and(|h| h.name == GPU_READ_OF_PENDING_CP_EFFECT && h.addr == receipt.start)
        {
            receipt.report(*at, program);
        }
        count_dispatch(&verdict);
        // The title dispatch site that made the dispatch (`DS_LIVE_REFUSAL_CENSUS=1`, diagnostic: `draw_sites::dispatch_outcome`).
        if refusal_census::enabled() {
            draw_sites::dispatch_outcome(at.packet, if skipped { draw_sites::SiteOutcome::Refused(why) } else { draw_sites::SiteOutcome::Recorded });
        }
        if let Some(dcc) = dcc { dcc.finish(why, skipped, holes.1); }
        if sh.display_trace.is_some() {
            super::images::alias_probe::finish(*at, None, Some(*d), program, skipped, why, holes.1, None,
                || self.attachment_argument_source(d, why, &delta));
            let read = DISPLAY_READ.take().flatten().or_else(|| holes.1.and_then(dispatch_image_read));
            sh.trace_display_event(&self.images, *at, program, why, skipped, read, holes.1);
        }
        // A dispatch that ran with a reason in its taint book is counted unproven. It is a writer that ran: it books as a clean call.
        if !skipped {
            note_unproven_call(at, refusal_census::Command::Dispatch(program), &delta, None);
        }
        sh.book_command(self.images.attempted(), self.images.written(), &delta, self.slot, &self.spine, Some(at), refusal_census::Command::Dispatch(program), holes.1, why, skipped, None);
        self.probe_verdict(at, Some(program), if skipped { "refused" } else { "clean" }, if skipped { why } else { "-" }, holes.1, &delta);
        sh.call_time(self.slot);
        verdict
    }

    fn skipped(&mut self, at: &At, addr: Option<u64>, regs: &Regs, why: &'static str) {
        let sh = self.shared.clone();
        let _call = InCall::new(&sh.flight, self.slot);
        let mut delta = Unrun { cmd: at.seq, ..Unrun::default() };
        self.images.set_occurrence(*at);
        let dcc = DccCommandScope::begin(&sh, *at, "dispatch", None, None);
        let mut rec = self.rec.lock();
        rec.begin_call();
        sh.staging_pressure(&mut rec);
        let mut holes = LiveHoles::new(self.holes.clone());
        // (A dispatch the book skipped before the sink has no verdict of the sink's: it is a refused dispatch.)
        count::note_dispatch(false);
        if refusal_census::enabled() {
            draw_sites::dispatch_outcome(at.packet, draw_sites::SiteOutcome::Refused(why));
        }
        {
            let qa = QueueArena::new(&sh.arena, &self.spine, self.slot);
            let mut cx = Ctx::live_call(Io { arena: &qa, rec: &mut *rec, holes: &mut holes }, &mut self.images, &*sh.shaders, UnrunBook::live_call(&sh.book, &mut delta));
            sh.arm(&mut cx);
            if let Some(addr) = addr {
                self.consumer.skipped_before(at, addr, regs, why, &mut cx);
            } else {
                cx.unrun.raise(why);
            }
        }
        self.images.finish();
        self.images.void_unknown(&delta);
        if let Some(dcc) = dcc { dcc.finish(why, true, holes.1); }
        if sh.display_trace.is_some() {
            super::images::alias_probe::finish(*at, None, None, 0, true, why, holes.1, None, String::new);
            sh.trace_display_event(&self.images, *at, 0, why, true, None, holes.1);
        }
        sh.book_command(self.images.attempted(), self.images.written(), &delta, self.slot, &self.spine, Some(at), refusal_census::Command::Dispatch(0), holes.1, why, true, None);
        self.probe_verdict(at, None, "skipped", why, holes.1, &delta);
        sh.call_time(self.slot);
    }
}

fn note_unrecorded_sibling(delta: &mut Unrun, region: super::resource::Region) {
    if matches!(region.resource, super::resource::Resource::Image { .. }) {
        delta.note_image(region.bytes);
    } else {
        delta.note(region.bytes);
    }
}

/// A dispatch's verdict in the census count (`lr::count`): it ran, or it was refused or skipped (a name the hole counts hold).
fn count_dispatch(v: &Verdict) {
    count::note_dispatch(matches!(v, Verdict::Done));
}

/// The reader's command hook: a draw goes to the live draw lane (L4), which records it on the gfx queue's recorder; a draw the lane
/// does not run is skipped by name (its writes go on the unrun book: `live_draw_not_run` with a fake lane, `draw_not_on_graphics_queue`
/// on another queue, `image_family_transfer_missing` when the images are not shared across the queue families). A dispatch is the compute
/// book's. Each queue has its own draw lane, made the first time the queue draws; the gfx queue's is the engine's (it records), the others'
/// only skip.
pub struct LiveDraws {
    shared: Arc<LiveShared>,
    spine: Arc<Spine>,
    slot: usize,
    gfx: bool,
    rec: Arc<Mutex<SpineRecorder>>,
    holes: Arc<Mutex<HoleLog>>,
    images: LockedImages,
    /// The queue's draw lane, made on the queue's first draw (see `DrawCell`).
    draw: DrawCell,
}

/// Draws the live lane ran, and the ones it refused or skipped (by name: the holes of the status row), since the process began.
/// `DRAWS_DONE` is the lane's verdict: the draw was accepted, and that includes accepted work that records no draw call (a zero count, an empty
/// scissor, an inert state, a resolve). `DRAWS_RECORDED` is the part that recorded at least one Vulkan draw call (into the open batch: not
/// submitted, not finished); `DRAWS_NO_DRAW_CALL` is the rest. Done = recorded + no draw call, where the device is the live one.
static DRAWS_DONE: AtomicU64 = AtomicU64::new(0);
static DRAWS_REFUSED: AtomicU64 = AtomicU64::new(0);
static DRAWS_RECORDED: AtomicU64 = AtomicU64::new(0);
static DRAWS_NO_DRAW_CALL: AtomicU64 = AtomicU64::new(0);

// SAFETY: the hook is used by its queue's reader thread only (the reader owns it); its draw lane is made there, on the first draw, and
// never leaves it (a lane `install` made first is handed over before any draw, the only move).
unsafe impl Send for LiveDraws {}

impl CommandHook for LiveDraws {
    fn command(&mut self, c: &CommandCtx<'_>) {
        self.run_command(c, None, None);
    }

    fn tracks_graphics_registrations(&self) -> bool { true }

    fn draw_issue(&mut self, input: super::reader::DrawInput<'_>) {
        self.run_command(input.context, None, input.selections());
    }

    fn indirect_draw(&mut self, input: super::reader::IndirectDrawInput<'_>) {
        let draw = input.draw();
        self.run_command(draw.context, Some(input.decode()), draw.selections());
    }
}

impl LiveDraws {
    fn run_command(
        &mut self, c: &CommandCtx<'_>, indirect: Option<Result<super::reader::IndirectDraw, &'static str>>,
        graphics: Option<super::reader::GraphicsSelections>,
    ) {
        use crate::hle::libs::agc_cmd::op;
        if matches!(c.opcode, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT) {
            return;
        }
        let at = At { queue: c.queue, submit: c.submit, packet: c.at, seq: c.seq };
        let sh = self.shared.clone();
        let _call = InCall::new(&sh.flight, self.slot);
        let mut delta = Unrun { cmd: at.seq, live_indirect_slot: Some(self.slot), ..Unrun::default() };
        self.images.set_occurrence(at);
        let dcc = DccCommandScope::begin(&sh, at, "draw", None, Some(c.regs));
        let mut rec = self.rec.lock();
        rec.begin_call();
        sh.staging_pressure(&mut rec);
        let mut holes = LiveHoles::new(self.holes.clone());
        if let Err(why) = sh.sync_cpu_resource_events() {
            holes.hole(Hole::new(why, at.packet));
        }
        let mut lane = self.draw.lock();
        if lane.is_none() {
            match sh.draw_lane(self.gfx) {
                Ok(l) => *lane = Some(SendDraw(l)),
                Err(e) => {
                    // No lane: the draw is not run and cannot say what it writes (a named unknown writer, as a draw the lane cannot prepare).
                    crate::warn!("native_frame live: the draw lane of queue slot {} could not be made: {e}", self.slot);
                    delta.raise(name::LIVE_DRAW_LANE_UNAVAILABLE);
                    holes.hole(Hole::new(name::LIVE_DRAW_LANE_UNAVAILABLE, c.at));
                }
            }
        }
        DISPLAY_READ.set(Some(None));
        let mut fallback = name::LIVE_DRAW_NOT_RUN;
        let mut skipped = true;
        let mut recorded = false;
        let mut no_call_unproven = false;
        let mut retried_forms = Vec::new();
        while let Some(SendDraw(draw)) = lane.as_mut() {
            let qa = QueueArena::new(&sh.arena, &self.spine, self.slot);
            let mut cx = Ctx::live_call(Io { arena: &qa, rec: &mut *rec, holes: &mut holes }, &mut self.images, &*sh.shaders, UnrunBook::live_call(&sh.book, &mut delta));
            sh.arm(&mut cx);
            cx.indirect_draw = indirect.clone();
            cx.graphics = graphics;
            cx.retried_forms = Some(&retried_forms);
            // What the lane does with the draw: runs it (the gfx queue's), or skips it by a name.
            let refused = if !draw.runs() {
                Some(name::LIVE_DRAW_NOT_RUN)
            } else if let Some(n) = *sh.draws_refused.lock() {
                Some(n)
            } else if !self.gfx {
                Some(live_draw::name::DRAW_NOT_ON_GRAPHICS_QUEUE)
            } else {
                None
            };
            let calls_before = live_draw::thread_calls_recorded();
            let (mut verdict, named) = match refused {
                Some(n) => (draw.skip(&at, c, &mut cx, n), n),
                None => (draw.run(&at, c, &mut cx), "draw_refused"),
            };
            let pending = cx.pending_form.get();
            drop(cx);
            if verdict == Verdict::Skip(super::forms::refusal::PENDING) && let Some(key) = pending {
                // Keep this occurrence at the head of its reader while the
                // exact prepared form resolves. Release both locks for the worker.
                drop(lane);
                drop(rec);
                let _ = sh.shaders.wait_for_form(key);
                retried_forms.push(key);
                rec = self.rec.lock();
                rec.begin_call();
                lane = self.draw.lock();
                continue;
            }
            if let Err(why) = rec.protect_unrecorded(at, |region| note_unrecorded_sibling(&mut delta, region)) {
                holes.hole(Hole::new(why, at.packet));
                verdict = Verdict::Skip(why);
            }
            let recorded_call = live_draw::thread_calls_recorded() != calls_before;
            // (Owner G487) A draw the lane accepted that recorded no call and left no claim of its own ran with nothing to prove it drew: it is
            // counted unproven by name, raises no unknown writer (it is a writer that ran) and stays `Done`.
            no_call_unproven = verdict == Verdict::Done && !recorded_call && rec.claims.take_no_draw(at).is_none();
            recorded = recorded_call;
            fallback = match verdict {
                Verdict::Skip(n) | Verdict::SkipDetail(n, _) => n,
                Verdict::Done => named,
            };
            skipped = verdict != Verdict::Done;
            if skipped {
                DRAWS_REFUSED.fetch_add(1, Ordering::Relaxed);
            } else {
                DRAWS_DONE.fetch_add(1, Ordering::Relaxed);
                // Accepted is not recorded: only a draw that made a Vulkan draw call is counted as recorded.
                (if recorded_call { &DRAWS_RECORDED } else { &DRAWS_NO_DRAW_CALL }).fetch_add(1, Ordering::Relaxed);
            }
            break;
        }
        // The census count (`lr::count`): a draw with no lane to run it is a refused draw too (`skipped` starts true).
        count::note_draw(!skipped);
        // A draw that ran with a reason in its taint book (or with no call to show for it) is counted unproven; it books as a clean call.
        if !skipped {
            note_unproven_call(&at, refusal_census::Command::Draw, &delta, no_call_unproven.then_some(name::DRAW_NO_CALL_UNPROVEN));
        }
        // The title draw site that made the draw (`DS_LIVE_REFUSAL_CENSUS=1`, diagnostic: `draw_sites::token_outcome`).
        if refusal_census::enabled() {
            let outcome = if skipped {
                draw_sites::SiteOutcome::Refused(fallback)
            } else if recorded {
                draw_sites::SiteOutcome::Recorded
            } else {
                draw_sites::SiteOutcome::NoCall
            };
            draw_sites::token_outcome(c.at, outcome);
            // The state tuple of the draw (owner G488, row R23): census only, read from the registers the reader holds for this draw.
            refusal_census::note_state_tuple(c.regs, at, outcome);
        }
        drop(lane);
        // An open draw group still draws into its surfaces after this call: it keeps them pinned until the lane closes (a dispatch on
        // the gfx queue, the flip), so no other queue makes one larger or replaces it under the group.
        self.images.finish();
        self.images.void_unknown(&delta);
        if let Some(dcc) = dcc { dcc.finish(fallback, skipped, holes.1); }
        let read = DISPLAY_READ.take().flatten();
        let input = draw_read(at, skipped, fallback, holes.1, read, DRAW_ARGUMENT_READ.take());
        if sh.display_trace.is_some() {
            super::images::alias_probe::finish(at, Some(c.regs), None, 0, skipped, fallback, holes.1,
                read.filter(|r| skipped && r.matches(fallback)).and_then(|r| match r.site {
                    DisplayCheck::Direct(site) => Some((site, r.span, r.bytes)),
                    DisplayCheck::DispatchBind { .. } => None,
                }), String::new);
            sh.trace_display_event(&self.images, at, 0, fallback, skipped, read, holes.1);
        }
        sh.book_command(self.images.attempted(), self.images.written(), &delta, self.slot, &self.spine, Some(&at), refusal_census::Command::Draw, holes.1, fallback, skipped, input);
        sh.call_time(self.slot);
    }
}

/// The live side of one queue, built from its parts (`install` makes the real ones, the tests fakes).
pub fn queue_parts(
    shared: Arc<LiveShared>, spine: Arc<Spine>, slot: usize, gfx: bool, slots: Arc<dyn ComputeSlotSource>, ops: Box<dyn CmdOps>, gpu: Box<dyn CsGpu>,
) -> (Arc<LiveQueue>, LiveDispatch, LiveDraws) {
    let rec = Arc::new(Mutex::new(SpineRecorder::new(spine.clone(), slot, shared.arena.clone(), ops, shared.leaf.clone())));
    if gfx {
        let _ = shared.sparse_graphics.set(Arc::downgrade(&rec));
    }
    let holes = Arc::new(Mutex::new(HoleLog::default()));
    let draw: DrawCell = Arc::new(Mutex::new(None));
    let queue = Arc::new(LiveQueue { shared: shared.clone(), spine: spine.clone(), slot, gfx, rec: rec.clone(), holes: holes.clone(), draw: draw.clone(), present: Mutex::new(super::livepresent::Presenter::new(Box::new(super::livepresent::VkPresentOps))), stops_seen: Mutex::new(super::Skips::default()) });
    let mut consumer = SeamCompute::new_live(slots, gpu);
    if shared.arena.resource_providers.get().is_some() {
        consumer.set_dispatch_evidence(shared.clone());
        consumer.set_temporal_chain(shared.temporal.clone());
    }
    let dispatch = LiveDispatch { shared: shared.clone(), spine: spine.clone(), slot, gfx, rec: rec.clone(), holes: holes.clone(), consumer, images: LockedImages::new(shared.clone(), slot), draw: draw.clone() };
    let draws = LiveDraws { images: LockedImages::new(shared.clone(), slot), shared, spine, slot, gfx, rec, holes, draw };
    (queue, dispatch, draws)
}

impl super::compute::DispatchEvidence for LiveShared {
    fn metadata_fill(&self, _op: super::resource::Operation, _output: u32, range: GuestRange, _buffer: BufRef) -> bool {
        let g = self.lock_images();
        match &g.0 {
            StoredImages::Native(images) => images.registered_metadata_fill(range),
            StoredImages::Custom(_) => false,
        }
    }

    fn previous_image(&self, _op: super::resource::Operation, _input: u32, surface: Surface, span: Span)
        -> Result<Option<Vec<super::resource::VersionId>>, &'static str> {
        self.temporal.lock().expected_output(self.counts.flips.load(Ordering::Acquire), surface, span)
    }

    fn published(&self, op: super::resource::Operation, output: u32, region: super::resource::Region, version: super::resource::VersionId) {
        if self.dcc_probe && matches!(region.resource, super::resource::Resource::Metadata(_)) {
            crate::info!("native metadata fill publication: cmd={} output={output} base={:#x} version={}", op.at.seq, region.bytes.base, version.0);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The reader's host: a CPU read of a word a pending GPU write has not published is refused
// ---------------------------------------------------------------------------------------------

/// The reader's host in a live engine: the process's, with `check_read` answered from the arena's write table.
struct GuardHost {
    inner: Arc<dyn Host>,
    arena: Arc<LiveArena>,
    holes: Arc<Mutex<HoleLog>>,
}

impl Host for GuardHost {
    fn valid(&self, a: u64, len: u64) -> bool {
        self.inner.valid(a, len)
    }
    fn view(&self, a: u64, dwords: u64) -> Option<Words> {
        self.inner.view(a, dwords)
    }
    fn mapped(&self, a: u64, len: u64) -> bool {
        self.inner.mapped(a, len)
    }
    fn pointer_extent(&self, base: u64, write: bool) -> Result<u64, &'static str> {
        self.inner.pointer_extent(base, write)
    }
    fn display(&self, index: i32) -> Option<FlipInfo> {
        self.inner.display(index)
    }
    fn check_read(&self, a: u64, len: u64, hole: &'static str) -> bool {
        if self.arena.gpu_written(GuestRange { base: a, len }) {
            self.holes.lock().note(hole, 1);
            return false;
        }
        true
    }
    fn rd32(&self, a: u64) -> u32 {
        self.inner.rd32(a)
    }
    fn rd64(&self, a: u64) -> u64 {
        self.inner.rd64(a)
    }
    fn wr32(&self, a: u64, v: u32) {
        self.inner.wr32(a, v)
    }
    fn wr64(&self, a: u64, v: u64) {
        self.inner.wr64(a, v)
    }
    fn note_clear_regs(&self, regs: Option<super::metaclear::ClearRegs>) {
        self.inner.note_clear_regs(regs)
    }

    fn fill32(&self, a: u64, v: u32, dwords: u64) {
        self.inner.fill32(a, v, dwords)
    }
    fn copy(&self, dst: u64, src: u64, bytes: u64) {
        self.inner.copy(dst, src, bytes)
    }
    fn note_cpu_write(&self, a: u64, bytes: u64) {
        self.inner.note_cpu_write(a, bytes)
    }
    fn note_cpu_label(&self, a: u64, bytes: u64) {
        self.inner.note_cpu_label(a, bytes)
    }
    fn clock(&self) -> u64 {
        self.inner.clock()
    }
    fn shutting_down(&self) -> bool {
        self.inner.shutting_down()
    }
    fn eop(&self, ctx: u32) {
        self.inner.eop(ctx)
    }
    fn flip(&self, handle: i32, index: i32, arg: i64) -> Result<FlipInfo, i32> {
        self.inner.flip(handle, index, arg)
    }
    fn flip_reserved(&self, handle: i32, index: i32, arg: i64) -> Result<(FlipInfo, Option<u64>), i32> {
        self.inner.flip_reserved(handle, index, arg)
    }
    fn commit_flip(&self, ticket: u64) {
        self.inner.commit_flip(ticket)
    }
    fn display_busy(&self, handle: i32, index: i32) -> bool {
        self.inner.display_busy(handle, index)
    }
    fn note_flip(&self) -> u64 {
        self.inner.note_flip()
    }
    fn pause(&self, spins: u32) {
        self.inner.pause(spins)
    }
    fn wait_budget(&self) -> Duration {
        self.inner.wait_budget()
    }
}

// ---------------------------------------------------------------------------------------------
// Windows over the game's memory (the device side)
// ---------------------------------------------------------------------------------------------

// The windows' rules are in `winhost` (generic over the device and the memory map, so a fake host runs them in unit tests); the engine's
// are `VkWindows` there. Here: the engine's windows by the static the memory manager's decommit rule asks.
#[path = "winhost.rs"]
pub(in crate::gpu::native_frame) mod winhost;
pub use winhost::VkWindows;
use winhost::VK_COUNTS;

/// The live engine's windows, for the memory manager's decommit rule (`gpu::imports_may_cover`).
static LIVE_WINDOWS: OnceLock<Arc<VkWindows>> = OnceLock::new();

/// `DS_HEAP_PROBE`, research only: the first live window that overlaps guest [base, base+len), as (start, end, class name). `Err(())`:
/// the window list is busy or no live engine is installed (the answer is not known; never waits, for the fatal-fault report).
/// The fourth member is the flip the window was imported at.
pub fn probe_window_covering(base: u64, len: u64) -> Result<Option<(u64, u64, &'static str, u64)>, ()> {
    LIVE_WINDOWS.get().ok_or(())?.covering(base, len)
}

/// Whether a live window (never freed in slice 1) may cover guest [base, base+len): true also while the window list is busy
/// (`winhost::HostWindows::may_cover`). False when no live engine is installed. The game's decommit of such a range then waits.
pub fn windows_may_cover(base: u64, len: u64) -> bool {
    LIVE_WINDOWS.get().is_some_and(|w| w.may_cover(base, len))
}

// ---------------------------------------------------------------------------------------------
// The game's CPU hooks: wait for the native writer (the PC readback pattern: a fence before reading results)

fn wait_cpu_output(
    order: &dyn super::resource::QueueOrder,
    writer: super::resource::Operation,
    deadline: std::time::Instant,
) -> Result<(), &'static str> {
    use super::resource::{Access, Dependency, Phase};
    let access = Access::CpuRead { slot: None };
    let mut last_edge = None;
    loop {
        let dependency = order.dependency(writer, access).map_err(|stop| stop.0)?;
        let phase = order.phase(writer.batch).map_err(|stop| stop.0)?;
        let batch = match dependency {
            Dependency::Ready if phase == Phase::Completed => return Ok(()),
            Dependency::Ready => return Err("resource_cpu_dependency_pending"),
            Dependency::Submit(batch) | Dependency::Wait(batch) => batch,
            Dependency::Retry => return Err("resource_cpu_dependency_retry"),
        };
        let edge = (dependency, phase);
        if last_edge == Some(edge) || std::time::Instant::now() >= deadline {
            return Err("resource_cpu_dependency_pending");
        }
        last_edge = Some(edge);
        match order.advance(batch, access).map_err(|stop| stop.0)? {
            Dependency::Ready | Dependency::Retry => {}
            _ => return Err("resource_cpu_dependency_pending"),
        }
    }
}
// ---------------------------------------------------------------------------------------------

/// How a hook's check ended. `NoWriter` and `Done` hand the game the value it reads; every other outcome is logged and counted by
/// `refuse_cpu_read` and the hook returns to its caller, which reads the memory as it is (owner G485). Only `DS_LIVE_CPU_READ_STOP=1`
/// makes it a STOP, the end of the session, for diagnosis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wait {
    /// No pending native write meets the range, no note over it and no unknown writer: the readers had taken every earlier submission.
    NoWriter,
    /// Every pending native writer of the range is done and published, and nothing newer than it was refused.
    Done,
    /// A writer did not finish within the spine's `gpu_stall`: named `readback_wait_timeout`. A hang guard, never a pacing rule.
    TimedOut,
    /// The newest writer of a byte of the range is a command the engine refused or skipped (a word book note no later native write cut),
    /// noted at record sequence `rseq` by queue slot `slot`: named `cpu_read_of_unrun_output`.
    UnrunWriter { rseq: u64, slot: usize },
    /// An unresolved command may have written anywhere (queue slot `slot`, record sequence `rseq`): named
    /// `cpu_read_of_unrun_output`, detail `unknown_writer`.
    UnknownWriter { rseq: u64, slot: usize },
    /// A queue's reader had not taken every submission the game made before the read within `gpu_stall`: named `readback_reader_behind`.
    /// (L6: the hook no longer waits for the readers' backlog, so it never answers this; the name and its counter stay for the census.)
    #[cfg_attr(not(test), allow(dead_code))]
    ReaderBehind,
    /// The physical version or its required producer could not be established.
    ResourceRefused(&'static str),
}

impl Wait {
    /// The refusal's name when the outcome is not `NoWriter` or `Done` (what `refuse_cpu_read` logs and counts it as).
    pub fn stop_name(&self) -> Option<&'static str> {
        match self {
            Wait::NoWriter | Wait::Done => None,
            Wait::TimedOut => Some(name::READBACK_WAIT_TIMEOUT),
            Wait::UnrunWriter { .. } | Wait::UnknownWriter { .. } => Some(name::CPU_READ_OF_UNRUN_OUTPUT),
            Wait::ReaderBehind => Some(name::READBACK_READER_BEHIND),
            Wait::ResourceRefused(_) => Some(name::CPU_READ_OF_UNRUN_OUTPUT),
        }
    }
}

/// A verdict of "nothing in the way" for one range, valid while nothing it was decided on has changed (a seqlock: the writers are
/// rare, a read costs relaxed loads of six words and no lock or clock). Keyed by the range, the word book's generation, the arena's
/// watch sequence over the range (native writes that met it) and the game's submission count, all taken before the check was made.
#[derive(Default)]
struct CachedVerdict {
    seq: AtomicU64,
    start: AtomicU64,
    len: AtomicU64,
    book: AtomicU64,
    arena: AtomicU64,
    subs: AtomicU64,
}

impl CachedVerdict {
    fn hit(&self, start: u64, len: u64, book: u64, arena: u64, subs: u64) -> bool {
        let s1 = self.seq.load(Ordering::Acquire);
        if s1 == 0 || s1 & 1 == 1 {
            return false;
        }
        let same = self.start.load(Ordering::Relaxed) == start
            && self.len.load(Ordering::Relaxed) == len
            && self.book.load(Ordering::Relaxed) == book
            && self.arena.load(Ordering::Relaxed) == arena
            && self.subs.load(Ordering::Relaxed) == subs;
        std::sync::atomic::fence(Ordering::Acquire);
        same && self.seq.load(Ordering::Relaxed) == s1
    }

    fn put(&self, start: u64, len: u64, book: u64, arena: u64, subs: u64) {
        let s = self.seq.load(Ordering::Relaxed);
        if s & 1 == 1 || self.seq.compare_exchange(s, s + 1, Ordering::Acquire, Ordering::Relaxed).is_err() {
            return;
        }
        self.start.store(start, Ordering::Relaxed);
        self.len.store(len, Ordering::Relaxed);
        self.book.store(book, Ordering::Relaxed);
        self.arena.store(arena, Ordering::Relaxed);
        self.subs.store(subs, Ordering::Relaxed);
        self.seq.store(s + 2, Ordering::Release);
    }
}

/// What the hooks need of the live engine.
pub struct Hooks {
    spine: Arc<Spine>,
    arena: Arc<LiveArena>,
    /// Rule (a): waits, at most the given time, until every queue's reader has taken every submission the game made before the call
    /// (a reader parked at a wait counts as caught up); false: it had not. `gpu::caught_up_all` in the engine.
    catch_up: Box<dyn Fn(Duration) -> bool + Send + Sync>,
    /// The game's submissions so far (`native_frame::SUBMIT_TOTAL` in the engine): a cached verdict is keyed by it.
    submits: Box<dyn Fn() -> u64 + Send + Sync>,
    verdict: CachedVerdict,
    mask_word_stop: bool,
    /// Checks made, those that found a pending writer and waited, their time, the cached verdicts that answered at once.
    calls: AtomicU64,
    waits: AtomicU64,
    waited_us: AtomicU64,
    timeouts: AtomicU64,
    cached: AtomicU64,
    /// Checks that went past the fast path (a writer to wait for, a catch-up that had to wait, or a book with a note or an unknown
    /// writer to read), and the time they took: the cost of the rule when it has something to do.
    slow: AtomicU64,
    slow_us: AtomicU64,
    /// Catch-ups that waited, their time. (Since L6 the hook never waits for the readers' backlog: both stay 0, and the row keeps its tokens.)
    caught_waits: AtomicU64,
    caught_us: AtomicU64,
    /// Reads made while a reader still held a submission it had not taken (`catch_up(ZERO)` false): the hook does not wait for it, it
    /// decides on the work the readers have taken. Named `cpu_read_backlog_untaken` in the row, so a game that relied on timing shows.
    backlog_untaken: AtomicU64,
    /// STOP outcomes by kind.
    behind: AtomicU64,
    unrun: AtomicU64,
    unknown: AtomicU64,
}

impl Hooks {
    pub fn new(spine: Arc<Spine>, arena: Arc<LiveArena>) -> Hooks {
        Hooks {
            spine,
            arena,
            catch_up: Box::new(|_| true),
            submits: Box::new(|| 0),
            verdict: CachedVerdict::default(),
            mask_word_stop: std::env::var("DS_LIVE_CPU_WORD_STOP").as_deref() == Ok("1"),
            calls: AtomicU64::new(0),
            waits: AtomicU64::new(0),
            waited_us: AtomicU64::new(0),
            timeouts: AtomicU64::new(0),
            cached: AtomicU64::new(0),
            slow: AtomicU64::new(0),
            slow_us: AtomicU64::new(0),
            caught_waits: AtomicU64::new(0),
            caught_us: AtomicU64::new(0),
            backlog_untaken: AtomicU64::new(0),
            behind: AtomicU64::new(0),
            unrun: AtomicU64::new(0),
            unknown: AtomicU64::new(0),
        }
    }

    /// The readers' catch-up and the game's submission count (the engine's: `gpu::caught_up_all`, `native_frame::SUBMIT_TOTAL`).
    pub fn with_queues(mut self, catch_up: Box<dyn Fn(Duration) -> bool + Send + Sync>, submits: Box<dyn Fn() -> u64 + Send + Sync>) -> Hooks {
        self.catch_up = catch_up;
        self.submits = submits;
        self
    }

    /// The game's CPU is about to read [start, start+len) that recorded GPU work may write. In order (the rule for a CPU read of GPU
    /// output: it reads only what the work that writes it has run, never output whose work did not):
    ///  a) (L6) no wait for the readers' backlog. The game is ordered after exactly the GPU work whose completion it has seen (a label, an
    ///     event, the data), and every signal it can see is written only after a reader took that submission, so every writer it is
    ///     ordered after is already recorded or booked when the hook runs. A submission still untaken is work the game did not order
    ///     before the read: it is not forced ahead of it, and the read is counted `cpu_read_backlog_untaken`;
    ///  b) the pending native writers of the range are waited for (each queue is asked to submit what it holds), at most `gpu_stall` in
    ///     all, else `TimedOut`;
    ///  c) a note over the range that no later native write cut (the newest writer was refused or skipped) is `UnrunWriter`;
    ///  d) an unresolved unbounded writer is `UnknownWriter`;
    ///  f) otherwise `Done` (a writer was waited for) or `NoWriter`.
    /// Called on a game thread, never the queue's reader. The time of b) is bounded by `gpu_stall`: a hang guard, never a rule of pacing
    /// (a wait that ends in time costs only what the writer takes). `ReaderBehind` can no longer come from here.
    ///
    /// Cost with nothing to do (no writer pending, the word book empty): one non-waiting look at each queue (two relaxed loads), the
    /// arena's write table taken once (a leaf lock) and two relaxed loads of the book; no clock is read.
    pub fn wait_for_writers(&self, start: u64, len: u64) -> Wait {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let stall = self.spine.cfg().gpu_stall;
        // L6: a look that never waits. A reader that still holds a submission is counted, not waited for.
        if !(self.catch_up)(Duration::ZERO) {
            self.backlog_untaken.fetch_add(1, Ordering::Relaxed);
        }
        let mut pending_cp = (len == 4 && self.mask_word_stop).then(mask_word_stop::PendingCp::default);
        let writers = self.hook_writers(start, len, &mut pending_cp);
        let providers = self.arena.resource_providers.get();
        let destinations = providers.and_then(|p| p.store.upgrade())
            .is_some_and(|store| store.book.has_destination_writers());
        let quiet = self.arena.words.quiet() && !destinations;
        if writers.is_empty() && quiet {
            return Wait::NoWriter;
        }
        let t = std::time::Instant::now();
        let done = self.slow_check(start, len, writers, stall, t, &mut pending_cp);
        self.slow.fetch_add(1, Ordering::Relaxed);
        self.slow_us.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        done
    }

    fn hook_writers(&self, start: u64, len: u64, cp: &mut Option<mask_word_stop::PendingCp>) -> Vec<(usize, u64)> {
        let Some(cp) = cp else {
            return self.arena.writers(GuestRange { base: start, len });
        };
        let mem = self.arena.pruned();
        let end = start.saturating_add(len);
        *cp = mask_word_stop::pending_cp(&mem, start, end);
        mem.writers(start, end)
    }

    #[allow(clippy::too_many_arguments)]
    fn slow_check(&self, start: u64, len: u64, writers: Vec<(usize, u64)>, stall: Duration, t: std::time::Instant, pending_cp: &mut Option<mask_word_stop::PendingCp>) -> Wait {
        // a) (L6: no catch-up here. The writers are the ones the readers have taken; see `wait_for_writers`.)
        if let Some(providers) = self.arena.resource_providers.get() {
            if let Some(stop) = self.check_cpu_book(start, len, pending_cp, &writers) {
                return stop;
            }
            let bytes = GuestRange { base: start, len };
            if writers.is_empty() && !Arena::device_wrote(&*self.arena, bytes) {
                return self.check_cpu_book(start, len, pending_cp, &writers).unwrap_or(Wait::NoWriter);
            }
            if let Err(why) = providers.cpu_read(&self.arena, bytes, t + stall, &writers) {
                return Wait::ResourceRefused(why);
            }
            return self.check_cpu_book(start, len, pending_cp, &writers).unwrap_or(Wait::Done);
        }
        // b)
        let waited = !writers.is_empty();
        if waited {
            for &(slot, _) in &writers {
                self.spine.request_flush(slot);
            }
            let ok = writers.iter().all(|&(slot, value)| self.spine.wait_done_at(slot, value, stall.saturating_sub(t.elapsed()), super::flipstats::SITE_DONE_READBACK));
            self.waits.fetch_add(1, Ordering::Relaxed);
            self.waited_us.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
            // (The whole wait for the writers of the range; the time the spine blocked inside it is also booked, by site, as `batch_done_readback`.)
            super::flipstats::blocked_since(super::flipstats::SITE_HOOK_WAIT, t);
            if !ok {
                self.timeouts.fetch_add(1, Ordering::Relaxed);
                return Wait::TimedOut;
            }
        }
        // c), d)
        if let Some(stop) = self.check_cpu_book(start, len, pending_cp, &writers) {
            return stop;
        }
        if waited { Wait::Done } else { Wait::NoWriter }
    }

    fn check_cpu_book(&self, start: u64, len: u64, pending_cp: &Option<mask_word_stop::PendingCp>, writers: &[(usize, u64)]) -> Option<Wait> {
        let store = self.arena.resource_providers.get().and_then(|p| p.store.upgrade());
        if self.arena.words.quiet() && store.as_ref().is_none_or(|store| !store.book.has_destination_writers()) {
            return None;
        }
        if let Some(cp) = *pending_cp {
            self.traced_word_stop(start, cp, writers, store.as_deref())
        } else {
            let book = store.as_ref().map_or_else(
                || self.arena.words.look(start, len),
                |store| store.look_refusals(start, len),
            );
            self.book_stop(&book)
        }
    }

    fn book_stop(&self, book: &super::submit::waits::Book) -> Option<Wait> {
        if let Some((rseq, slot)) = book.refused {
            self.unrun.fetch_add(1, Ordering::Relaxed);
            return Some(Wait::UnrunWriter { rseq, slot });
        }
        if let Some(slot) = (0..MAX_QUEUES).max_by_key(|&q| book.unknown[q]).filter(|&q| book.unknown[q] != 0) {
            self.unknown.fetch_add(1, Ordering::Relaxed);
            return Some(Wait::UnknownWriter { rseq: book.unknown[slot], slot });
        }
        None
    }

    #[cold]
    fn traced_word_stop(&self, start: u64, cp: mask_word_stop::PendingCp, writers: &[(usize, u64)], store: Option<&LiveShared>) -> Option<Wait> {
        let before = crate::mem::MAP_GEN.load(Ordering::Acquire);
        let read_word = || self.arena.words.look_cpu_word(start);
        let (book, word) = store.map_or_else(read_word, |store| {
            store.book.look_with_destinations(GuestRange { base: start, len: 4 }, read_word)
        });
        let after = crate::mem::MAP_GEN.load(Ordering::Acquire);
        let stop = self.book_stop(&book)?;
        mask_word_stop::save(start, stop, book, word, [before, after], writers, cp);
        Some(stop)
    }

    /// `wait_for_writers` for a range a hook asks about at a high rate (the depth pre-pass's count array: about 3,400 reads a flip): a
    /// verdict of `NoWriter` is kept while the word book, the arena's native writes and the game's submissions are as they were when
    /// it was made, so a read costs the loads of one slot and no lock. Any other outcome is not kept.
    pub fn wait_for_writers_cached(&self, start: u64, len: u64) -> Wait {
        if self.arena.resource_providers.get().is_some() {
            return self.wait_for_writers(start, len);
        }
        let watch = self.arena.watch(start, len);
        let (book, subs) = (self.arena.words.generation(), (self.submits)());
        if self.verdict.hit(start, len, book, watch, subs) {
            self.cached.fetch_add(1, Ordering::Relaxed);
            return Wait::NoWriter;
        }
        let w = self.wait_for_writers(start, len);
        if w == Wait::NoWriter {
            self.verdict.put(start, len, book, watch, subs);
        }
        w
    }

    pub fn row(&self) -> String {
        let (gpu, cp) = self.arena.pending();
        format!(
            "NFRAME LIVE imports={} import_bytes={} import_fails={} hook_calls={} hook_cached={} hook_slow={} hook_slow_us={} hook_catch_up_waits={} hook_catch_up_us={} {}={} {}={} {}={} unknown_writer={} hook_waits={} hook_wait_ms={} {}={} pending_gpu_writes={gpu} pending_cp_words={cp} world_takes=0 world_contended=0 world_wait_ms=0 world_wait_max_us=0 copy_book_takes={} import_snapshots={} import_snapshot_bytes={} import_code_pages={} import_mixed_protection={} gpu_read_of_pending_cp_effect={} cpu_read_backlog_untaken={}",
            VK_COUNTS.imports.load(Ordering::Relaxed),
            VK_COUNTS.import_bytes.load(Ordering::Relaxed),
            VK_COUNTS.import_fails.load(Ordering::Relaxed),
            self.calls.load(Ordering::Relaxed),
            self.cached.load(Ordering::Relaxed),
            self.slow.load(Ordering::Relaxed),
            self.slow_us.load(Ordering::Relaxed),
            self.caught_waits.load(Ordering::Relaxed),
            self.caught_us.load(Ordering::Relaxed),
            name::READBACK_READER_BEHIND,
            self.behind.load(Ordering::Relaxed),
            name::CPU_READ_OF_UNRUN_OUTPUT,
            self.unrun.load(Ordering::Relaxed),
            "readback_range_unresolved",
            READ_RANGE_UNRESOLVED.load(Ordering::Relaxed),
            self.unknown.load(Ordering::Relaxed),
            self.waits.load(Ordering::Relaxed),
            self.waited_us.load(Ordering::Relaxed) / 1000,
            name::READBACK_WAIT_TIMEOUT,
            self.timeouts.load(Ordering::Relaxed),
            COPY_WORLD_TAKES.load(Ordering::Relaxed),
            VK_COUNTS.snapshots.load(Ordering::Relaxed),
            VK_COUNTS.snapshot_bytes.load(Ordering::Relaxed),
            VK_COUNTS.refused_code.load(Ordering::Relaxed),
            VK_COUNTS.refused_mixed.load(Ordering::Relaxed),
            self.arena.cp_effect_reads_total.load(Ordering::Relaxed),
            self.backlog_untaken.load(Ordering::Relaxed),
        )
    }
}

static HOOKS: OnceLock<Arc<Hooks>> = OnceLock::new();

/// The game's CPU hook at a read of [start, start+len): None when no live engine is installed (the hook then does what it
/// always did).
pub fn wait_for_writers(start: u64, len: u64) -> Option<Wait> {
    HOOKS.get().map(|h| h.wait_for_writers(start, len))
}

/// [`wait_for_writers`] for a range read at a high rate: a clean verdict is kept while nothing it rests on has changed.
pub fn wait_for_writers_cached(start: u64, len: u64) -> Option<Wait> {
    HOOKS.get().map(|h| h.wait_for_writers_cached(start, len))
}

/// Reads of GPU output by a hook that named no range (the readback helper's V# could not be read or its size does not fit 32 bits): a
/// named gap the boot row prints, not a pass.
pub static READ_RANGE_UNRESOLVED: AtomicU64 = AtomicU64::new(0);

/// The offset in the game's image of the code that called the readback helper (`engine::rb_live_check`), set just before it stops the session.
pub static READBACK_CALLER: AtomicU64 = AtomicU64::new(0);

/// The engine's STOP: one line naming what the game's CPU read, the writer and why its output does not exist, then the heap watch's
/// report, then the end of the session. Text only (the test sees it): `site` is the hook's address in the game's image, the range the
/// bytes read, `wait` the outcome, `ring` what is known of the refused commands.
pub fn stop_line(site: u64, start: u64, len: u64, wait: &Wait, ring: &RefusedRing, flip: u64) -> String {
    let nm = wait.stop_name().unwrap_or("none");
    let describe = |r: &Refused| {
        let program = if r.program == 0 { "none".to_string() } else { format!("{:016x}", r.program) };
        let q = if r.queue == CP_QUEUE { format!("slot{}", r.slot) } else { format!("q{} #{}", r.queue, r.seq) };
        let d = r.detail.value().map_or(String::new(), |d| format!(" detail {d}"));
        (q, program, format!("{}{d}", r.name))
    };
    // One step of the chain: the command, the address of its hole, the flip it was booked at, the first range it would have written.
    let step = |r: &Refused| {
        let (q, program, refusal) = describe(r);
        let would = r.would.map_or(String::new(), |(s, e)| format!(" would {s:#x}+{:#x} x{}", e.saturating_sub(s), r.ranges));
        let mut text = format!("{q} program {program} {refusal} addr {:#x} flip {}{would}", r.addr, r.flip);
        if let Some(Link::Unknown(rs)) = r.writer {
            text.push_str(&format!(" first_unknown_rseq={rs:?}"));
        }
        let label = |stamp: Option<u64>| stamp.map_or_else(|| "none".to_string(), |rs| {
            let who = ring.get(rs).map(|w| describe(w).0).unwrap_or_else(|| "evicted".to_string());
            format!("{rs}({who})")
        });
        if let Some(Link::Read { seen, latest }) = r.writer {
            text.push_str(&format!(" read={:#x}+{:#x} known={} first_range={} issue_min_cmd={} issue_unknown={} prepublish_latest={}",
                seen.range.base, seen.range.len, seen.known, label(seen.first), label(seen.detail_stamp), label(seen.unknown), label(latest)));
        }
        match r.writer {
            Some(Link::ImageOverlapCandidate(_)) => text.push_str(" writer_evidence=image_overlap_candidate"),
            Some(Link::Blocker { queue, seq, packet }) => text.push_str(&format!(" writer_evidence=history_blocker blocker=q{queue}#{seq}@{packet:#x}")),
            Some(Link::Booker { queue, seq, packet }) => text.push_str(&format!(" writer_evidence=dcc_booker booker=q{queue}#{seq}@{packet:#x}")),
            Some(Link::RangeCandidate { range, .. }) => text.push_str(&format!(" read={:#x}+{:#x} writer_evidence=range_candidate", range.base, range.len)),
            _ => {}
        }
        if let Some(o) = ring.read_owners.get(&r.id) {
            let segs = o.segs.iter().flatten().map(|&(s, e, rs)| format!("{s:#x}+{:#x}:{}", e - s, label(Some(rs)))).collect::<Vec<_>>();
            text.push_str(&format!(
                " prepublish_owners={} owners_more={} owned_scan={:#x}/{:#x}/{:#x} followed_prepublish={} book_overflow={} book_changed={}",
                if segs.is_empty() { "none".to_string() } else { segs.join(",") }, o.more, o.owned, o.scanned, o.len, o.followed_state(), o.overflow, o.changed,
            ));
        }
        if let Some(l) = ring.issue_latest.get(&r.id) {
            // (The newest refused publication over the read's bytes as it was issued, across flips: `whole` when it owns every byte and no
            // older writer's bytes remain in the range; `complete` false when the index lost track, and no stamp is then named.)
            text.push_str(&format!(
                " issue_latest={} issue_latest_range={:#x}+{:#x} issue_latest_whole={} issue_latest_complete={}",
                label(l.stamp), l.range.base, l.range.len, l.whole, l.complete,
            ));
        }
        if let Some(receipt) = ring.texture_memory.get(&r.id) {
            let seen = receipt.seen;
            text.push_str(&format!(
                " texture_memory_issue={:#x}+{:#x} issue_buffer_overlap={} issue_first_buffer={} issue_unknown_writer={} issue_ranged_writer={} prepublish_wordbook_overlap={}",
                seen.range.base, seen.range.len, seen.buffer_overlap, label(seen.first_buffer_stamp),
                seen.unknown, seen.ranged, label(receipt.prepublish_overlap),
            ));
        }
        if let Some((addr, stamp)) = r.blocked_store {
            let who = stamp.and_then(|rs| ring.get(rs)).map(|w| describe(w).0).unwrap_or_else(|| "unresolved".into());
            text.push_str(&format!(" store_word={addr:#x} prepublish_refused={who}"));
        }
        text
    };
    let chain = |w: &Walk| {
        let mut text = w.steps.iter().map(&step).collect::<Vec<_>>().join(" > ");
        if w.end == End::Overwritten
            && let Some(Link::ImageOverlapCandidate(candidate)) = w.steps.last().and_then(|r| r.writer)
        {
            text.push_str(&format!(
                " original_image_candidate=booking:{},base:{:#x},queue:{},slot:{},seq:{},packet:{:#x},program:{:016x},flip:{}",
                candidate.id, candidate.base, candidate.queue, candidate.slot, candidate.seq, candidate.packet, candidate.program, candidate.flip,
            ));
        }
        format!("{text} end {}", w.end.text())
    };
    // Where the chain of a displaced booking ends, named beside the unknown root of an overwritten chain and never in its place: `candidate`
    // when the reader's link only met the booking, `covering_at_denial` when the booking covered all the read when it was selected.
    let retired_root = |w: &Walk| {
        let Some((id, old)) = ring.retired_walk(w) else { return String::new() };
        let basis = if matches!(w.steps.last().and_then(|r| r.writer), Some(Link::ImageOverlapCandidate(_))) { "candidate" } else { "covering_at_denial" };
        let n = old.steps.len().saturating_sub(1);
        match old.steps.last() {
            Some(last) if old.end == End::Root => {
                let (rq, rprogram, rrefusal) = describe(last);
                let cause = last.cause.map_or(String::new(), |c| format!(" cause {c}"));
                format!(" retired_root={basis} booking:{id} {rq} program {rprogram} {rrefusal}{cause} (after {n} steps)")
            }
            _ => format!(" retired_root={basis} booking:{id} unknown ({}) (after {n} steps)", old.end.text()),
        }
    };
    let root = |w: &Walk, default: &Refused| {
        let n = w.steps.len().saturating_sub(1);
        if matches!(w.end, End::Candidate | End::Overwritten | End::BlockerUnbooked { .. }) {
            return format!("unknown ({}) (after {n} steps){}", w.end.text(), retired_root(w));
        }
        let (rq, rprogram, rrefusal) = describe(w.steps.last().unwrap_or(default));
        format!("{rq} program {rprogram} {rrefusal} (after {n} steps)")
    };
    // The newest refused stamp over a memory read's bytes before publication (`prepublish_latest`) may be another command than the one the main
    // chain follows. Its own chain follows the main one, only then, with the end detail moved ahead of `end <name>` so the line's tail still
    // parses as before. Evidence only: the main chain, the root and the writer are not changed.
    // An overwritten chain whose last link named a booking a newer booking or a cap displaced gets the chain of the copy kept for it
    // (`RefusedRing::retired_walk`) the same way, after its end: `retired_chain` for the main chain, `latest_retired_chain` for the latest.
    let tail = |tag: &str, key: String, alt: &Walk| {
        let alt = chain(alt);
        alt.rsplit_once(" end ").map_or(String::new(), |(body, end)| {
            let (name, detail) = end.split_once(' ').map_or((end, String::new()), |(n, d)| (n, format!(" {tag}_end_detail {d}")));
            format!(" {tag}_chain={key} {body}{detail} end {name}")
        })
    };
    let with_latest = |w: &Walk| {
        let mut text = chain(w);
        if let Some((id, old)) = ring.retired_walk(w) {
            text.push_str(&tail("retired", format!("booking:{id}"), &old));
        }
        if let Some(e) = ring.edge_of(w) {
            let (q, program, refusal) = describe(&e.writer);
            let part = |s: &Span| {
                let any = |v: u32| if v == u32::MAX { "*".to_string() } else { v.to_string() };
                format!("levels:{}-{},layers:{}+{}", any(s.lo), any(s.hi), any(s.first), any(s.count))
            };
            text.push_str(&format!(
                " image_edge=reader:{},booking:{},link:{},base:{:#x},booked:{},read:{},writer:{q} program {program} {refusal}{}{} addr {:#x} flip {}",
                w.steps.last().map_or(0, |r| r.id), e.writer.id, if e.covers { "covering" } else { "partial" }, e.booked.base, part(&e.booked),
                e.read.as_ref().map_or("none".to_string(), part),
                e.writer.cause.map_or(String::new(), |c| format!(" cause {c}")),
                e.writer.would.map_or(String::new(), |(s, e2)| format!(" would {s:#x}+{:#x} x{}", e2.saturating_sub(s), e.writer.ranges)),
                e.writer.addr, e.writer.flip,
            ));
        }
        if let Some((reader, c, alt)) = ring.cover_of(w) {
            // (The first producer that covered the whole read at the denial, beside the candidate and never in its place.)
            let (q, program, refusal) = describe(&c.writer);
            text.push_str(&format!(
                " image_cover=reader:{},booking:{},generation:{},selected:{},link:covering,base:{:#x},booked:{},read:{},writer:{q} program {program} {refusal}{}{} addr {:#x} flip {}",
                reader, c.writer.id, c.at, c.selected, c.booked.base, part_text(&c.booked), part_text(&c.read),
                c.writer.cause.map_or(String::new(), |x| format!(" cause {x}")),
                c.writer.would.map_or(String::new(), |(s, e)| format!(" would {s:#x}+{:#x} x{}", e.saturating_sub(s), c.writer.ranges)),
                c.writer.addr, c.writer.flip,
            ));
            text.push_str(&tail("cover", format!("booking:{}", c.writer.id), &alt));
        }
        if let Some((rs, alt)) = ring.latest_walk(w) {
            text.push_str(&tail("latest", rs.to_string(), &alt));
            if let Some((id, old)) = ring.retired_walk(&alt) {
                text.push_str(&tail("latest_retired", format!("booking:{id}"), &old));
            }
        }
        if let Some((rs, alt)) = ring.earlier_read_walk(w) {
            text.push_str(&tail("issue_earlier", rs.to_string(), &alt));
            if let Some((id, old)) = ring.retired_walk(&alt) {
                text.push_str(&tail("issue_earlier_retired", format!("booking:{id}"), &old));
            }
            if let Some((_, cover, covering)) = ring.cover_of(&alt) {
                text.push_str(&tail("issue_earlier_cover", format!("booking:{}", cover.writer.id), &covering));
            }
        }
        text
    };
    let (detail, writer, program, refusal, root, chain) = match *wait {
        Wait::UnrunWriter { rseq, slot } => match ring.get(rseq) {
            Some(r) => {
                let (q, program, refusal) = describe(r);
                let w = ring.walk(r);
                ("none".to_string(), q, program, refusal, root(&w, r), with_latest(&w))
            }
            None => ("none".to_string(), format!("slot{slot} rseq {rseq}"), "unknown".into(), "unknown (not in the ring)".into(), "unknown".into(), "none".into()),
        },
        Wait::UnknownWriter { rseq, slot } => match ring.get(rseq) {
            Some(r) => {
                let (q, program, refusal) = describe(r);
                // The root is where the chain ends, as for a refused writer; the command's own cause (why it may have written anywhere)
                // follows it. Only a command the ring does not hold has an unknown root.
                let w = ring.walk(r);
                let cause = r.cause.map_or(String::new(), |c| format!(" cause {c}"));
                (name::UNKNOWN_WRITER.to_string(), q, program, refusal, format!("{}{cause}", root(&w, r)), with_latest(&w))
            }
            None => (name::UNKNOWN_WRITER.to_string(), format!("slot{slot} rseq {rseq}"), "unknown".into(), "unknown (not in the ring)".into(), "unknown".into(), "none".into()),
        },
        Wait::ResourceRefused(why) => (why.into(), "none".into(), "none".into(), why.into(), "none".into(), "none".into()),
        _ => ("none".into(), "none".into(), "none".into(), "none".into(), "none".into(), "none".into()),
    };
    // (The game code that called the readback helper, when the hook knew it: an offset in the game's image, 0 when not.)
    let caller = READBACK_CALLER.load(Ordering::Relaxed);
    let caller = if caller != 0 { format!(" caller eboot+{caller:#x}") } else { String::new() };
    format!(
        "NFRAME LIVE STOP {nm} site eboot+{site:#x} range {start:#x}+{len:#x} detail {detail} writer {writer} program {program} refusal {refusal} root {root} chain {chain} flip {flip}{caller}"
    )
}

/// Last observed activity at a refused host read. Do not enter the ring, image or
/// publication locks here. The worker may still progress after these relaxed loads.
fn stop_activity(flip: u64) -> String {
    format!(
        "NFRAME LIVE ACTIVITY phase=cpu_stop flip={flip} draws_done={} draws_refused={} draws_recorded={} draws_done_no_draw_call={} {} {}",
        DRAWS_DONE.load(Ordering::Relaxed),
        DRAWS_REFUSED.load(Ordering::Relaxed),
        DRAWS_RECORDED.load(Ordering::Relaxed),
        DRAWS_NO_DRAW_CALL.load(Ordering::Relaxed),
        live_draw::row(),
        super::livepresent::row()
    )
}

/// What `refuse_cpu_read` gives back to the hook that asked: the game's read carries on (owner G485, 12-14: "I think we should let it carry
/// on"). Each hook asks for the type it needs: nothing (the title's readback helper) or the cull-read walk's result code.
pub trait CarriedOn {
    fn carried_on() -> Self;
}

impl CarriedOn for () {
    fn carried_on() {}
}

/// The walk's code for "nothing was pending": the game reads the memory as it is.
impl CarriedOn for Option<u64> {
    fn carried_on() -> Self {
        Some(crate::gpu::native_observe::visibility::NO_PENDING)
    }
}

/// CPU reads of GPU output that carried on, by the stop's name: the writer's output was never run (`cpu_read_of_unrun_output`), the writer did not
/// finish within `gpu_stall` (`readback_wait_timeout`), a queue's reader had not taken the game's submissions (`readback_reader_behind`).
struct CpuReadCounts([AtomicU64; 3]);

impl CpuReadCounts {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; 3])
    }

    /// Counts one read by the stop's name. The count of that name, this read included.
    fn note(&self, stop: &str) -> u64 {
        let slot = match stop {
            name::READBACK_WAIT_TIMEOUT => 1,
            name::READBACK_READER_BEHIND => 2,
            _ => 0,
        };
        self.0[slot].fetch_add(1, Ordering::Relaxed) + 1
    }

    fn counts(&self) -> [u64; 3] {
        std::array::from_fn(|i| self.0[i].load(Ordering::Relaxed))
    }

    fn row(&self) -> String {
        let [writer, timeout, behind] = self.counts();
        format!(
            "cpu_read_unrun={} cpu_read_unrun_writer={writer} cpu_read_unrun_timeout={timeout} cpu_read_unrun_reader_behind={behind}",
            writer.saturating_add(timeout).saturating_add(behind)
        )
    }
}

static CPU_READS: CpuReadCounts = CpuReadCounts::new();

/// Reads of each stop name that get their one-line report (the first ones, then every power of two), and the first that get the whole report.
const CPU_READ_LINES_FIRST: u64 = 8;
const CPU_READ_REPORT_FIRST: u64 = 2;

/// `DS_LIVE_CPU_READ_STOP=1` (diagnosis, off by default): a CPU read of unrun GPU output ends the session, as it did before owner G485.
fn cpu_read_stop_wanted() -> bool {
    static STOP: OnceLock<bool> = OnceLock::new();
    *STOP.get_or_init(|| std::env::var("DS_LIVE_CPU_READ_STOP").as_deref() == Ok("1"))
}

/// A CPU read of GPU output that the rule refuses (`Hooks::wait_for_writers`: its writer was never run, did not finish in time, or a queue's reader
/// is behind). Owner G485 (12-14, "I think we should let it carry on"): the read is counted (`cpu_read_unrun`, by name), its report is logged
/// and the game goes on, reading the memory as it is: a writer the engine skipped has written nothing the CPU could wait for, so the bytes are
/// the game's own. The STOP line is `NFRAME LIVE CPU_READ_UNRUN n=<count of this name> <name> site ...` (the same fields as the old STOP line):
/// the first `CPU_READ_LINES_FIRST` reads of a name and then every power of two get a line, the first `CPU_READ_REPORT_FIRST` the whole report
/// (witness, census rows, observation rows, heap watch). With `DS_LIVE_REFUSAL_CENSUS=1` every read is also counted in the unproven census,
/// rooted at the command whose output it reads. `DS_LIVE_CPU_READ_STOP=1` restores the old end of the session (STOP line, heap watch, the
/// process's fatal path) for diagnosis.
/// Called by a hook on a game thread, with the outcome that is not `NoWriter` or `Done`. Cost: one relaxed add and one thread-local take;
/// the line, the ring lock and the census only for the reads named above or with the census on.
pub fn refuse_cpu_read<T: CarriedOn>(site: u64, start: u64, len: u64, wait: Wait) -> T {
    cpu_read_unrun(&CPU_READS, site, start, len, wait, cpu_read_stop_wanted());
    T::carried_on()
}

/// A carried read, counted in the census beside the commands that ran on inputs nothing proved: its root is the command whose output it reads
/// (the ring's newest writer of the range), a CP operation as `Unrun::NO_CMD`, none when the ring knows no writer.
fn note_cpu_read_unproven(stop: &'static str, site: u64, start: u64, writer: Option<&Refused>) {
    let kind = if stop == name::CPU_READ_OF_UNRUN_OUTPUT { "cpu_read_unrun" } else { stop };
    let roots: Vec<u64> = writer
        .map(|w| if w.queue == CP_QUEUE { Unrun::NO_CMD } else { command_key(w.queue, w.seq) })
        .into_iter()
        .collect();
    let reason = super::issue::taint::TaintReason { kind: kind.to_string(), addr: start, roots, more: 0 };
    refusal_census::note_unproven(At { queue: CP_QUEUE, submit: 0, packet: site, seq: 0 }, refusal_census::Command::CpuRead, &[reason], None);
}

/// `refuse_cpu_read` over its own counts and with the choice of ending the session given (the tests give both).
fn cpu_read_unrun(counts: &CpuReadCounts, site: u64, start: u64, len: u64, wait: Wait, stop: bool) {
    let stop_name = wait.stop_name().unwrap_or(name::CPU_READ_OF_UNRUN_OUTPUT);
    let seen = counts.note(stop_name);
    // This read's witness (`mask_word_stop`) is the thread's and belongs to this read only: taken whatever follows.
    let witness = mask_word_stop::take(start, len, wait);
    let census = refusal_census::enabled();
    let loud = stop || seen <= CPU_READ_LINES_FIRST || seen.is_power_of_two();
    if !loud && !census {
        return;
    }
    let full = stop || seen <= CPU_READ_REPORT_FIRST;
    let phase = if stop { "cpu_stop" } else { "cpu_read_unrun" };
    let flip = crate::gpu::FRAMES.load(Ordering::Relaxed);
    let (line, writer, unknown_records, census_snapshot) = match GLOBAL.get().and_then(|g| g.as_ref().ok()) {
        Some(g) => {
            let ring = g.shared.ring.lock();
            let writer = match wait {
                Wait::UnrunWriter { rseq, .. } => ring.get(rseq).copied(),
                Wait::UnknownWriter { rseq, .. } if witness.is_some() || census => ring.get(rseq).copied(),
                _ => None,
            };
            let unknown = if full { witness.as_ref().map_or([None; MAX_QUEUES], |w| w.unknown_records(&ring)) } else { [None; MAX_QUEUES] };
            if census {
                note_cpu_read_unproven(stop_name, site, start, writer.as_ref());
            }
            let line = if loud { stop_line(site, start, len, &wait, &ring, flip) } else { String::new() };
            (line, writer, unknown, if full { refusal_census::Snapshot::take(&ring) } else { None })
        }
        None => {
            let line = if loud { stop_line(site, start, len, &wait, &RefusedRing::default(), flip) } else { String::new() };
            (line, None, [None; MAX_QUEUES], None)
        }
    };
    if !loud {
        return;
    }
    let mut report = if stop {
        format!("{line}\n{}\n", stop_activity(flip))
    } else {
        let rest = line.strip_prefix("NFRAME LIVE STOP ").unwrap_or(&line);
        format!("NFRAME LIVE CPU_READ_UNRUN n={seen} {rest}\n{}\n", stop_activity(flip).replace("phase=cpu_stop", "phase=cpu_read_unrun"))
    };
    if full {
        if let Some(witness) = witness {
            report.push_str(&witness.line(site, writer.as_ref()));
            report.push('\n');
            if let Some(row) = witness.unknown_line(site, &unknown_records, writer.as_ref()) {
                report.push_str(&row);
                report.push('\n');
            }
        }
        if matches!(wait, Wait::UnrunWriter { .. }) && let Some(extra) = writer.and_then(|r| super::draw::alias_draw::stop(&r, start, len)) {
            report.push_str(&extra);
            report.push('\n');
        }
        if let Some(snapshot) = census_snapshot {
            for row in snapshot.rows(phase) {
                report.push_str(&row);
                report.push('\n');
            }
        } else if census {
            report.push_str(&format!("NFRAME LIVE CENSUS phase={phase} state=unavailable reason=no_live_ring\n"));
        }
        for row in count::observation_rows(phase, false) {
            report.push_str(&row);
            report.push('\n');
        }
        crate::heapwatch::report(&mut report);
    }
    if stop {
        if let Some(h) = HOOKS.get() {
            h.spine.stop_session(stop_name);
        }
        end_session(&report);
    }
    crate::warn!("{report}");
}

/// The end of the session (a test sees the text as a panic). Reached only by `DS_LIVE_CPU_READ_STOP=1`, the diagnosis switch of
/// `refuse_cpu_read`; a lost device ends its session by its own path (`report_gpu_refusal_census`, the spine's stop).
#[cfg(not(test))]
fn end_session(report: &str) -> ! {
    crate::fatal_report(report);
    crate::fatal_exit(crate::EXIT_LIVE_STOP, "live engine: a CPU read of GPU output was refused")
}

#[cfg(test)]
fn end_session(report: &str) -> ! {
    panic!("{report}")
}

/// The live store, loaded once per process (`load_store`): by the device-ready prefetch (`prefetch_store`, `DS_LIVE_STORE_PREFETCH=1`) or by
/// the engine's build at the first worker's install, whichever asks first; the other waits for that one load and gets its result (the same
/// `Arc`, or the same error, which the install turns into the boot's stop, `boot::store_stop_reason_at`). Its miss log counts go on the status row.
static STORE: OnceLock<Result<Arc<super::savedstore::SavedStore>, String>> = OnceLock::new();

/// The live store, once it loaded (None while it loads, when it did not, or before it is asked for).
fn loaded_store() -> Option<&'static Arc<super::savedstore::SavedStore>> {
    STORE.get().and_then(|r| r.as_ref().ok())
}

/// At the gfx queue's flip: the batches the device finished are read (`gputime::drain`, never a wait) and the flip's numbers go into the
/// engine's statistics (`flipstats`). One leaf lock and about a microsecond (see `flipstats`).
fn note_flip_stats() {
    let mut gpu = Vec::new();
    if let Some(h) = HOOKS.get() {
        super::gputime::drain(&h.spine, &mut gpu);
    }
    super::flipstats::flip(std::time::Instant::now(), &gpu);
}

/// The speed row part (RPERF-G315): per gfx flip, the flip interval, the GPU time per queue, each engine thread's busy time, the time blocked
/// at every site (calls and ms per flip, mean and p99, by thread role), and the CPU time per flip of the process and of each engine thread.
/// Always kept (`flipstats`, `gputime`).
fn cost_row() -> String {
    format!("costs=always {} {}", super::gputime::row(), super::flipstats::row())
}

/// The `NFRAME LIVE LOCKS` status row, once the engine is installed.
pub fn locks_row() -> Option<String> {
    GLOBAL.get().and_then(|g| g.as_ref().ok()).map(|g| g.shared.locks_row())
}

/// `DS_LIVE_REFUSAL_CENSUS=1` (diagnosis, off by default): the census of refusals and of the commands that ran unproven by root, and the title
/// draw-site token (`draw_sites::token_*`, which `agc_cmd::register` reads at startup to serve the draw imports through its wrappers).
pub fn refusal_census_requested() -> bool {
    refusal_census::enabled()
}

/// Cumulative opt-in rows, outside the ordinary status and acceptance fields.
pub(super) fn refusal_census_rows() -> Vec<String> {
    // Always on: the commands that ran on inputs nothing proved, counted by reason (`NFRAME LIVE unproven`, owner G487). A line of its own: the
    // status prints one log line a row, and the pass lines grep it from the start of a line.
    let mut rows: Vec<String> = refusal_census::unproven_row().into_iter().collect();
    // Always on, a line of its own: why the draws the lane accepted recorded no call (owner G488, row R20: `draw::no_draw_reasons`).
    rows.extend(super::draw::no_draw_reasons::row());
    let Some(g) = GLOBAL.get().and_then(|g| g.as_ref().ok()).filter(|g| g.shared.refusal_census) else {
        return rows;
    };
    {
        let ring = g.shared.ring.lock();
        if let Some(snapshot) = refusal_census::Snapshot::take(&ring) {
            rows.extend(snapshot.rows("status"));
        }
        rows.extend(refusal_census::unproven_rows(&ring));
    }
    rows.extend(draw_sites::token_rows());
    // Which condition of the guarded lookup path closed a draw's guard (owner G488, units FW and FW2): one row, only once a draw met one.
    let lookup = crate::gpu::native_frame::draw::lookup_guard::row();
    if !lookup.ends_with(" none") {
        rows.push(lookup);
    }
    // The dispatch sites and the draw state tuples (owner G488, rows R21 and R23): census only.
    rows.extend(draw_sites::dispatch_rows());
    rows.extend(refusal_census::state_tuple_rows());
    rows
}

/// Device loss can be raised while engine locks are held. Snapshot the ring only if immediately available.
pub(super) fn report_gpu_refusal_census() {
    for row in count::observation_rows("gpu_stop", true) {
        crate::error!("{row}");
    }
    if !refusal_census::enabled() {
        return;
    }
    let Some(g) = GLOBAL.get().and_then(|g| g.as_ref().ok()) else {
        crate::error!("NFRAME LIVE CENSUS phase=gpu_stop state=unavailable reason=no_live_ring");
        return;
    };
    let Some(snapshot) = g.shared.ring.try_lock().and_then(|ring| refusal_census::Snapshot::take(&ring)) else {
        crate::error!("NFRAME LIVE CENSUS phase=gpu_stop state=unavailable reason=ring_busy");
        return;
    };
    for row in snapshot.rows("gpu_stop") {
        crate::error!("{row}");
    }
}

/// The `NFRAME LIVE` status row, once the engine is installed.
pub fn row() -> Option<String> {
    let misses = loaded_store().and_then(|s| s.miss_counts()).map(|(g, c)| format!(" store_refused_graphics={g} store_refused_compute={c}")).unwrap_or_default();
    // The image store's retirement (surfaces retired, images freed, retired images waiting for their queues) and the bindless table's
    // arrays by use (size, in use, peak, requests refused for want of a slot): the numbers that say what filled an array.
    let (buried, freed, waiting) = super::images::retire_counts();
    let (by_decommit, dropped) = (super::images::decommit_retired(), GONE_OVERFLOW.load(Ordering::Relaxed));
    let widened = GONE_WIDENED.load(Ordering::Relaxed);
    let staging = GLOBAL.get().and_then(|g| g.as_ref().ok()).and_then(|g| g.shared.staging.get().map(|b| format!(" {}", b.row()))).unwrap_or_default();
    let arrays = super::bindless::arrays_note().unwrap_or_else(|| "bindless arrays: none".into());
    let word_overflow = GLOBAL.get().and_then(|g| g.as_ref().ok()).map_or(0, |g| g.shared.words.overflow());
    // L3: images across queues (sharing mode, waits between queues, split batches, the images carried over a split, home returns, commands
    // through descriptors a shader wrote), with the per-flip numbers.
    let images = GLOBAL.get().and_then(|g| g.as_ref().ok()).map(|g| format!(" {}", g.shared.arena.life().row(super::FLIPS_SEEN.load(Ordering::Relaxed)))).unwrap_or_default();
    let (ring_n, img_n, img_dropped) = GLOBAL.get().and_then(|g| g.as_ref().ok()).map_or((0, 0, 0), |g| g.shared.ring.lock().sizes());
    let writers = format!(" writer_links={} writer_link_ms={} refused_ring={ring_n} writer_book={img_n} writer_book_dropped={img_dropped}", LINKS.load(Ordering::Relaxed), LINK_NS.load(Ordering::Relaxed) / 1_000_000);
    let rings = GLOBAL.get().and_then(|g| g.as_ref().ok()).and_then(|g| g.shared.rings.get().map(|r| format!(" {}", r.row()))).unwrap_or_else(|| " live_rings none".to_string());
    let probe = if crate::heapprobe::on() { format!(" {} {}", crate::heapprobe::world_sites_text(), crate::heapprobe::uaf_summary()) } else { String::new() };
    HOOKS.get().map(|h| h.row() + &misses + &images + &writers + &rings + &format!(" word_book_overflow={word_overflow} surfaces_retired={buried} surfaces_retired_by_decommit={by_decommit} decommit_ranges_dropped={dropped} decommit_bytes_widened={widened} images_freed={freed} images_waiting={waiting}{staging} {arrays}") + " " + &super::wwprobe::row() + &probe + &format!(" draws_done={} draws_refused={} draws_recorded={} draws_done_no_draw_call={} {} ", DRAWS_DONE.load(Ordering::Relaxed), DRAWS_REFUSED.load(Ordering::Relaxed), DRAWS_RECORDED.load(Ordering::Relaxed), DRAWS_NO_DRAW_CALL.load(Ordering::Relaxed), CPU_READS.row()) + &live_draw::row() + &super::targets::db_reserved_seen_row() + &crate::gpu::native_pass::direct::part::fsr_row() + &super::images::prt_fault_row() + &super::images::prt_scratch_row() + &super::images::dcc_carry_row() + " " + &super::images::version::previous_contents_carried_row() + " " + &super::livepresent::row() + " " + &cost_row()).map(stream_row::join)
}

// ---------------------------------------------------------------------------------------------
// Install
// ---------------------------------------------------------------------------------------------

/// What the process builds once: the arena, the shared consumers and the slots of the store.
struct Global {
    shared: Arc<LiveShared>,
    slots: Arc<dyn ComputeSlotSource>,
}

static GLOBAL: OnceLock<Result<Arc<Global>, String>> = OnceLock::new();

pub(super) fn resource_batch_completed(spine: &Spine, batch: super::resource::Batch) {
    let Some(Ok(global)) = GLOBAL.get() else { return };
    let Ok(providers) = global.shared.arena.resource_providers() else { return };
    if !providers.order().is_ok_and(|order| {
        let live: &dyn super::resource::QueueOrder = spine;
        std::ptr::addr_eq(Arc::as_ptr(&order), live)
    }) {
        return;
    }
    let completed = {
        let mut pending = global.shared.deferred_lookups.lock();
        pending.extract_if(.., |lookup| {
            let issued = lookup.ticket.consumer.batch;
            issued.timeline == batch.timeline && issued.value <= batch.value
        }).collect::<Vec<_>>()
    };
    for mut lookup in completed {
        let mut storage = lookup.storage.lock();
        if !lookup.writes.is_empty()
            && let Err(why) = storage.publish_completed(&lookup.ticket, spine, &mut lookup.writes, |writes, validation| {
                global.shared.publish_claims(writes, Some(validation), &mut Vec::new())
            })
        {
            crate::warn!("native guarded lookup publication: {why}");
        }
        if let Err(why) = storage.retire(&lookup.ticket, spine) {
            crate::warn!("native guarded lookup retirement: {why}");
        }
    }
    if let Some(mut tables) = super::bindless::existing()
        && let Err(why) = super::resource::DescriptorTables::completed(&mut *tables, batch)
    {
        crate::warn!("native descriptor table retirement: {why}");
    }
    if let Err(why) = global.shared.live_history(&mut |history| history.progress(batch, super::resource::Phase::Completed)) {
        crate::warn!("native resource retirement: {why}");
    }
}


/// Whether a live engine is asked for (`DS_NATIVE_STORE` set): the game's CPU hooks that read GPU output follow its rule.
pub fn requested() -> bool {
    env_store().is_some()
}

/// The guest memory `(start, bytes)` of every surface the installed image store holds (one take of the store's lock; a no-game player's
/// carry between frames counts the CPU writes under them). Empty when no engine is installed.
pub fn held_ranges() -> Vec<(u64, u64)> {
    match GLOBAL.get() {
        Some(Ok(g)) => g.shared.lock_images().0.held_ranges(),
        _ => Vec::new(),
    }
}

/// Whether the live engine is installed (the hooks have a rule to follow).
pub fn installed() -> bool {
    HOOKS.get().is_some()
}

pub(super) fn open_game_store(
    eboot: &crate::loader::LoadedModule,
    _: &super::resource::DeviceProfile,
    expected: super::resource::StoreIdentity,
) -> Result<(super::resource::StoreIdentity, Arc<super::savedstore::SavedStore>), &'static str> {
    if !eboot.is_main || eboot.image_size == 0 || eboot.base.checked_add(eboot.image_size).is_none() {
        return Err("eboot_unreadable");
    }
    let root = env_store().ok_or("native_host_store_path_missing")?;
    let actual = super::resource::StoreIdentity::query(crate::gpu::vk::ctx())?;
    if actual != expected {
        return Err("store_device_identity_mismatch");
    }
    // The opener checks the matching device and translator namespace and
    // verifies the recorded manifests before any reader can use the store.
    let store = super::savedstore::SavedStore::open_prepared_game(&root).map(Arc::new).map_err(|error| {
        crate::error!("{}", super::boot::store_stop_reason_at(&root, &error));
        "native_host_prepared_store_unavailable"
    })?;
    Ok((actual, store))
}

fn env_store() -> Option<PathBuf> {
    static P: OnceLock<Option<PathBuf>> = OnceLock::new();
    P.get_or_init(|| store_path_from(std::env::var("DS_NATIVE_STORE").ok().as_deref())).clone()
}

/// Called before the Vulkan device is made (`gpu/exec.rs`): with live consumers asked for, the device gets the shader-object
/// features, as the replay's does (`replay_cli.rs`). Nothing otherwise.
pub fn before_device() {
    if super::selected() && env_store().is_some() {
        crate::gpu::native_pass::direct::device::enable_tool();
    }
}

/// Whether the store loads at device-ready (`prefetch_store`): asked for (`DS_LIVE_STORE_PREFETCH=1`, no other value), the native reader
/// selected with a store asked for (`live_device`, the rule `before_device` gave the device its shader-object features by), and the device
/// made with them (`shader_object`, `Ctx::direct`). Off otherwise: the store loads at the first worker's install, as before. Pure.
fn prefetch_wanted_by(value: Option<&str>, live_device: bool, shader_object: bool) -> bool {
    value == Some("1") && live_device && shader_object
}

/// Called once the Vulkan device is published (`gpu/vk/mod.rs` `init_inner`, right after `CTX` is set, for a live-frame device: the native boot
/// never reaches `gpu/exec.rs` `enabled`, which asks again, a no-op): when `prefetch_wanted_by`, the live store
/// starts loading now on a thread of its own (`nframe-store`), not at the first worker's install seconds later (pm11ci: device 0.55 s, first
/// install 6.87 s, the load 21.8 s). The caller never waits; the first install waits only for what is left of the one load (`load_store`), and a
/// load that failed stops the boot there with its own words, as without the prefetch. Whether a load started.
pub fn prefetch_store() -> bool {
    static STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let Some(root) = env_store() else { return false };
    let shader_object = crate::gpu::vk::try_ctx().is_some_and(|c| c.direct.is_some());
    if !prefetch_wanted_by(std::env::var("DS_LIVE_STORE_PREFETCH").ok().as_deref(), super::selected(), shader_object) {
        return false;
    }
    let load = Box::new(move || {
        crate::log::set_thread_name("nframe-store");
        crate::info!("NFRAME LIVE store prefetch: started at device ready (DS_LIVE_STORE_PREFETCH=1)");
        let t = std::time::Instant::now();
        match load_store(&root) {
            Ok(_) => crate::info!("NFRAME LIVE store prefetch: loaded in {} ms", t.elapsed().as_millis()),
            Err(e) => crate::warn!("NFRAME LIVE store prefetch: failed in {} ms ({e}): the first install stops the boot with it", t.elapsed().as_millis()),
        }
    });
    match start_once(&STARTED, |f| crate::thread::spawn_host("nframe-store", 8 << 20, f), load) {
        Ok(started) => started,
        Err(e) => {
            crate::warn!("NFRAME LIVE store prefetch: no thread ({e}): the store loads at the first install");
            false
        }
    }
}

/// Hands `load` to `spawn` once per `started`, never running it on the caller. Ok(false): started before (a second or racing call). Err: no
/// thread was made, nothing loaded, and the first install loads the store itself, as with no prefetch.
fn start_once(started: &std::sync::atomic::AtomicBool, spawn: impl FnOnce(Box<dyn FnOnce() + Send>) -> std::io::Result<()>, load: Box<dyn FnOnce() + Send>) -> std::io::Result<bool> {
    if started.swap(true, Ordering::AcqRel) {
        return Ok(false);
    }
    spawn(load).map(|()| true)
}

/// The live store at `root` (`env_store`, one root per process): loaded on the caller's thread when no one asked before, else the result of
/// the one load the first asker ran (waited for while it runs). The prefetch and the build both read it here.
fn load_store(root: &std::path::Path) -> Result<Arc<super::savedstore::SavedStore>, String> {
    load_once(&STORE, || super::savedstore::SavedStore::open_live(root))
}

/// One `open` per `cell`: every caller, at the same time or later, gets its `Arc` or its error.
fn load_once<T>(cell: &OnceLock<Result<Arc<T>, String>>, open: impl FnOnce() -> Result<T, String>) -> Result<Arc<T>, String> {
    cell.get_or_init(|| open().map(Arc::new)).clone()
}

#[cfg(test)]
mod store_prefetch_tests;

/// The game's side of the `Host` seam, when a no-game run installs one (`lr::host::ReplayHost`). The game never does: `LiveHost` is the game.
static INSTALLED_HOST: OnceLock<Arc<dyn Host>> = OnceLock::new();

/// Installs the host the live arena and every worker's reader use, before the engine is built and before the first worker starts. False:
/// a host is installed already (the first one stays).
pub fn set_host(h: Arc<dyn Host>) -> bool {
    INSTALLED_HOST.set(h).is_ok()
}

/// Whether this process's host is the game's own (no no-game run installed one): a boot whose engine did not build ends at boot then.
pub(super) fn game_host() -> bool {
    INSTALLED_HOST.get().is_none()
}

/// The installed host, or the process's own (`LiveHost`) when none is.
pub(super) fn host() -> Arc<dyn Host> {
    host_or_live(INSTALLED_HOST.get())
}

fn host_or_live(installed: Option<&Arc<dyn Host>>) -> Arc<dyn Host> {
    installed.cloned().unwrap_or_else(|| Arc::new(LiveHost::new()))
}

/// Each queue's frame-start register state, when a no-game run starts the queues from a saved frame (`lr` player). The game sets none.
static START_SEEDS: OnceLock<Vec<(u32, RegSeed)>> = OnceLock::new();

/// Sets the register states the queues' readers start from, before the first worker starts. False: set already (the first set stays).
pub fn set_start_seeds(seeds: Vec<(u32, RegSeed)>) -> bool {
    START_SEEDS.set(seeds).is_ok()
}

/// Once per worker thread start, after its reader is made: seeds the reader of queue `queue` when a seed names that queue. Whether it did.
pub(super) fn seed_start(reader: &mut Reader, queue: u32) -> bool {
    seed_from(START_SEEDS.get().map(Vec::as_slice), reader, queue)
}

fn seed_from(seeds: Option<&[(u32, RegSeed)]>, reader: &mut Reader, queue: u32) -> bool {
    match seeds.and_then(|v| v.iter().find(|(q, _)| *q == queue)) {
        Some((_, s)) => {
            reader.seed(s);
            true
        }
        None => false,
    }
}

/// Builds the engine now (the store at `DS_NATIVE_STORE` loaded, the arena, the windows, the consumers), as the first worker would at its
/// install: for a player that loads the store before its frame clock starts. Done once; later calls and the workers' installs share the
/// result. Err: no store is asked for, the spine or the engine could not be made.
pub fn ensure_built() -> Result<(), String> {
    ensure_built_with_history(false)
}

pub(super) fn ensure_built_with_history(history: bool) -> Result<(), String> {
    let Some(root) = env_store() else { return Err("live engine: DS_NATIVE_STORE is not set".to_string()) };
    let spine = super::submit::global().map_err(|n| format!("live engine: the spine could not be made ({n})"))?;
    GLOBAL.get_or_init(|| build(&spine, load_store(&root)?, history)).clone().map(|_| ())
}

/// Only the saved player requests this list. Live game registrations come from the game.
pub(super) fn replay_keys() -> Option<Vec<super::compute::ReplayKey>> {
    loaded_store().map(|s| super::issue::seam::ShaderStore::headerless_compute(s.as_ref()))
}

/// The prepared compute forms of the loaded store, for the saved player's registrations (`hdrless::Feed::with_prepared`): a saved program
/// is registered only when one translation of the store holds its complete code and recorded dispatch configuration.
pub(super) fn replay_forms() -> Option<crate::gpu::native_pass::direct::store::compute::ReplayForms> {
    loaded_store().map(|s| super::issue::seam::ShaderStore::headerless_forms(s.as_ref()))
}

/// Makes the live store's draws wait for their second forms (`true`, a replay) or hold back while they build (`false`, live play), once the
/// store is loaded (`ensure_built`). False: no store is loaded yet. The no-game live replay sets it before its first draw.
pub fn set_form_waits(waits: bool) -> bool {
    loaded_store().map(|s| s.set_form_waits(waits)).is_some()
}

type TextureLifetimeStep<'a> =
    dyn FnMut(&mut super::images::NativeImages) -> Result<(), &'static str> + 'a;
type TextureLifetimeVisit<'a> =
    dyn FnMut(&mut TextureLifetimeStep<'_>) -> Result<(), &'static str> + 'a;
pub(in crate::gpu::native_frame) type LiveTextureLifetime = fn(
    &mut Io<'_>, &[u32; 8], bool, ImageUses, At, u32,
    &dyn super::resource::CpuWriteHistory, &mut TextureLifetimeVisit<'_>,
) -> Result<(), &'static str>;
static TEXTURE_LIFETIME_PROVIDER: OnceLock<LiveTextureLifetime> = OnceLock::new();

/// Register the native provider before constructing the live engine.
pub(in crate::gpu::native_frame) fn install_texture_lifetime(
    provider: LiveTextureLifetime,
) -> Result<(), &'static str> {
    let installed = TEXTURE_LIFETIME_PROVIDER.get_or_init(|| provider);
    if !std::ptr::fn_addr_eq(*installed, provider) {
        return Err("resource_lifetime_provider_already_installed");
    }
    Ok(())
}

fn build(
    spine: &Arc<Spine>, store: Arc<super::savedstore::SavedStore>, history: bool,
) -> Result<Arc<Global>, String> {
    if history {
        install_texture_lifetime(|io, words, write, uses, at, ordinal, cpu, visit| {
            super::images::bind_ordered_texture_lifetime(io, words, write, uses, at, ordinal, cpu, visit)
        })?;
    }
    let host: Arc<dyn Host> = host();
    let windows = Arc::new(VkWindows::new());
    let _ = LIVE_WINDOWS.set(windows.clone());
    let arena = Arc::new(LiveArena::new(host, windows, spine.clone()));
    // L4 and L3: compute on its own queue family needs an ownership transfer or concurrent sharing for the engine's images. L3 makes them
    // `CONCURRENT` over the families in use (`imagelife::sharing_families`, `images.rs`), so draws run beside a compute family of its own. Where
    // the families differ and the sharing function does not name them (never with the images built so), every draw is refused by name
    // (`image_family_transfer_missing`) and the lane stays the one that runs none.
    let families: Vec<u32> = crate::gpu::vk::try_ctx().map_or_else(Vec::new, |c| std::iter::once(c.queue_family).chain(c.compute.as_ref().map(|k| k.family)).collect());
    let split = families.iter().any(|f| *f != families[0]) && super::imagelife::sharing_families(true, &families).is_none();
    // The gfx queue's lane is the engine's (it records on the gfx spine; the gfx queue is slot 0 of the spine, `Spine::attach`); it is made now
    // so that a device that cannot make one stops the install, and the first draw of the gfx queue takes it. Another queue's lane only skips.
    let (gfx_leaf, gfx_spine) = (Arc::new(RenderLeaf::vk()), spine.clone());
    let make_gfx = move || DrawLane::live_engine(gfx_leaf.clone(), Box::new(live_draw::SpineTimeline { spine: gfx_spine.clone(), slot: 0 }));
    let draw = if split { DrawLane::live_shared_mapped() } else { make_gfx() }.map_err(|e| format!("draw lane: {e}"))?;
    // Retired surfaces are freed once the queues are finished with them (`ImageStore::set_live_retire`).
    super::images::depth_restore::prepare();
    let mut images = super::images::NativeImages::new();
    ImageStore::set_live_retire(&mut images);
    // Owner G487: a command whose input has no proof runs on the game's memory as it is. The store's owed-read arms read what memory holds
    // (never a stand-in) and a level it never wrote is uploaded once from memory.
    ImageStore::set_carry(&mut images, true);
    // Each upload's host staging is freed once its queue's timeline has passed it (`images::stagingretire`), not when the store goes.
    let staging = super::images::stagingretire::StagingBook::new(spine.clone());
    images.set_live_staging(staging.clone());
    // The live host books the command behind each refused or skipped write of a surface (`LiveShared::book`).
    ImageStore::track_writers(&mut images);
    GONE_ON.store(true, Ordering::Release);
    let make: DrawMaker = Box::new(|| DrawLane::live_shared_mapped().map(|l| Box::new(l) as Box<dyn DrawSkip>));
    let lifetime = if history { TEXTURE_LIFETIME_PROVIDER.get().copied() } else { None };
    let shared = LiveShared::with_images(arena.clone(), Arc::new(store.clone()),
        StoredImages::Native(Box::new(images)), Some(Box::new(draw)), make, lifetime);
    if history {
        let order: Arc<dyn super::resource::QueueOrder + Send + Sync> = spine.clone();
        shared.bind_resource_visibility(&order, Arc::new(super::cpu_writes::CpuWrites))?;
    }
    shared.set_staging(staging);
    // The sparse binder, where the device offers sparse images (`Ctx::sparse`, usable: sparse binding, a family that binds, strict reads, a residency
    // feature): the image store makes the images over non-resident memory sparse (route B). Else it makes them dense under the named fallback (route C).
    shared.attach_sparse(spine, crate::gpu::vk::try_ctx().map(|c| &c.sparse));
    // The GPU refusal rings: a command whose descriptors or arguments a shader wrote needs one (the resolver appends what it refuses). A device
    // that gives them no address or no memory leaves the engine as it was: such a command is refused by name.
    match super::live_ring::host_rings() {
        Ok(r) => shared.set_rings(Arc::new(r)),
        Err(e) => crate::warn!("native_frame live: no refusal rings ({e}): commands the device resolves are refused (desc_gpu_resolver_no_ring)"),
    }
    if split {
        *shared.draws_refused.lock() = Some(live_draw::name::IMAGE_FAMILY_TRANSFER_MISSING);
    }
    // The device side of a batch ends in a host barrier, and WRITE_DATA waits for the GPU work ahead of it.
    super::submit::device::set_host_barrier(true);
    spine.set_live();
    // A stuck wait's report says whether a command this boot refused or skipped is known to write the word (the unrun book's
    // ranges), or one that may have written anywhere is on the book: the evidence for a wait no native write can end.
    let noted = shared.clone();
    spine.set_wait_note(Box::new(move |addr| noted.wait_note(addr)));
    // A wait no native write can end reads what the book says of its word (a note after the word's last native write, an unknown
    // writer raised since the last flip) from the word book, never under the book lock.
    let book = shared.clone();
    spine.set_word_book(Box::new(move |addr, len| book.look_refusals(addr, len)));
    // L2: a wait on a word a recorded shader writes has a known writer (the arena's pending GPU writes).
    let writers = arena.clone();
    spine.set_shader_writes(Box::new(move |addr, len| writers.writers(GuestRange { base: addr, len })));
    let _ = HOOKS.set(Arc::new(Hooks::new(spine.clone(), arena).with_queues(
        Box::new(|max| crate::gpu::caught_up_all(max) == crate::gpu::CaughtUp::Yes),
        Box::new(|| super::SUBMIT_TOTAL.load(Ordering::Acquire)),
    )));
    Ok(Arc::new(Global { shared, slots: Arc::new(store) }))
}

/// Installs the live consumers on a native reader that has its spine slot: its dispatches run through `SeamCompute`, its
/// draws are named `live_draw_not_run`, its CP operations go in its stream. Ok(false): `DS_NATIVE_STORE` is not set, nothing
/// was changed. Err: the engine could not be built, with the named reason (the store root tried and what it holds, `boot::store_stop_reason`):
/// the game's boot ends there (`boot::stop_boot`, `boot::install_failure_stops`); a no-game run gets the error.
pub fn install(reader: &mut Reader) -> Result<bool, String> {
    let Some(root) = env_store() else { return Ok(false) };
    let Some((spine, slot)) = reader.spine.clone() else { return Ok(false) };
    if reader.cs.is_none() {
        return Ok(false);
    }
    // (An engine that did not build names the root it tried: the boot stops with this text, `boot::stop_boot`.)
    let g = GLOBAL.get_or_init(|| {
        let live_game = game_host();
        let store = if live_game {
            super::runtime_host::services::prepared_store().map_err(str::to_owned)?
        } else {
            load_store(&root)?
        };
        build(&spine, store, live_game)
    }).clone().map_err(|e| super::boot::store_stop_reason_at(&root, &e))?;
    let gpu = LiveGpu::new(Box::new(super::compute::VkGpu::new()), spine.clone(), slot);
    let (queue, dispatch, draws) = queue_parts(g.shared.clone(), spine, slot, reader.queue == crate::gpu::GFX, g.slots.clone(), Box::new(VkOps), Box::new(gpu));
    reader.host = Arc::new(GuardHost { inner: reader.host.clone(), arena: g.shared.arena.clone(), holes: queue.holes.clone() });
    if let Some(cs) = reader.cs.as_mut() {
        cs.sink = Some(Box::new(dispatch));
    }
    reader.hook = Some(Box::new(draws));
    reader.lod = Some(queue.clone());
    reader.live = Some(queue);
    reader.attach_order(g.shared.arena.clone());
    Ok(true)
}

// ---------------------------------------------------------------------------------------------
// Tests: no device, no game. A fake backend whose timelines a pump thread moves, fake windows over a sparse memory, a fake
// command recorder that logs what each batch's command buffer was given.
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
pub(super) use self::tests::{
    DepthTestLive, fixture_completed_cpu_output, fixture_cross_flip_protection,
    fixture_cpu_writer_attribution, fixture_dispatch_sibling, fixture_output_receipts,
};

#[cfg(test)]
mod tests {
    use super::super::compute::{ComputeId, ComputeObject, ComputeSlots, ComputeStore, CsProgram, Desc, Launch};
    use super::super::effects::SparseHost;
    use super::super::issue::seam::{GraphicsKey, GraphicsProgram, Surface};
    use super::super::submit::{Backend, BackendError, Cfg, CmdId, Effect, MAX_QUEUES, SubmitItem};
    use super::*;
    use std::sync::atomic::AtomicBool;

    const BASE: u64 = 0x4_0000_0000;
    const WIN: u64 = 0x10;
    const LABEL: u64 = BASE + 0x9000;

    /// Real live queue for the isolated depth relocation test. It has no
    /// shader store and records only the test's engine utility work.
    pub(in crate::gpu::native_frame) struct DepthTestLive {
        queue: Arc<LiveQueue>,
        spine: Arc<Spine>,
        slot: usize,
    }

    impl DepthTestLive {
        pub fn new(images: Box<dyn ImageStore>, sparse: bool) -> Self {
            let spine = super::super::submit::global().unwrap();
            spine.set_live();
            let slot = spine.attach(crate::gpu::GFX, "gfx").unwrap();
            let arena = Arc::new(LiveArena::new(host(), Arc::new(VkWindows::new()), spine.clone()));
            let mut draw = NoDraw::plain();
            draw.leaf = Arc::new(RenderLeaf::vk());
            let shared = LiveShared::new(arena, Arc::new(NoShaders), images, Some(Box::new(draw)),
                Box::new(|| Ok(Box::new(NoDraw::plain()))));
            shared.attach_sparse(&spine, crate::gpu::vk::try_ctx().filter(|_| sparse).map(|c| &c.sparse));
            let ring = FakeRing { used: 0, cap: u64::MAX, resets: Arc::new(AtomicU64::new(0)) };
            let (queue, _, _) = queue_parts(shared, spine.clone(), slot, true, Arc::new(NoSlots), Box::new(VkOps), Box::new(ring));
            Self { queue, spine, slot }
        }

        pub fn with_io<R>(&self, f: impl FnOnce(&mut Io<'_>) -> R) -> R {
            let mut recorder = self.queue.rec.lock();
            recorder.begin_call();
            let arena = QueueArena::new(&self.queue.shared.arena, &self.spine, self.slot);
            let mut sink = LiveHoles::new(self.queue.holes.clone());
            f(&mut Io { arena: &arena, rec: &mut *recorder, holes: &mut sink })
        }

        pub fn new_submission(&self) { LiveCp::before_submission(&*self.queue); }

        pub(in crate::gpu::native_frame) fn witness_timeline(&self) -> super::super::live_draw::SpineTimeline {
            super::super::live_draw::SpineTimeline { spine: self.spine.clone(), slot: self.slot }
        }

        pub(in crate::gpu::native_frame) fn retire_witness_image(&self, image: vk::Image) {
            self.queue.shared.arena.life().bury(image);
        }

        pub(in crate::gpu::native_frame) fn stop_witness_queue(&self) {
            self.spine.stop_session(super::super::submit::name::STOP_SHUTDOWN);
        }

        pub fn finish(&self) -> u64 {
            let pending = self.spine.flush(self.slot).unwrap();
            assert!(self.spine.wait_done(self.slot, pending, Duration::from_secs(10)));
            self.spine.submit_binds().unwrap();
            // A bare unbind may have no subsequent graphics batch yet.
            // Wait for it on the actual device before inspecting its value. Through `Ctx::wait_idle`, which holds every queue: Vulkan,
            // vkDeviceWaitIdle, "Host access to all VkQueue objects created from device must be externally synchronized" (the spine
            // threads submit on the main queue meanwhile).
            crate::gpu::vk::ctx().wait_idle();
            self.spine.bind_done()
        }

        pub fn reap(&self) {
            let done = |slot| self.spine.done(slot);
            let gate = RetireGate { life: self.queue.shared.arena.life(), done: &done };
            self.queue.shared.lock_images().0.reap(&gate);
        }
    }

    type Log = Arc<Mutex<Vec<(u64, String)>>>;

    #[derive(Default)]
    struct Fake {
        vals: [AtomicU64; MAX_QUEUES],
        top: [AtomicU64; MAX_QUEUES],
        next: AtomicU64,
        /// (queue slot, batch value, command buffer) of every submitted item.
        submits: Mutex<Vec<(usize, u64, Option<CmdId>)>>,
        /// (command buffer, offset in the one window, bytes) of every buffer update recorded: what the device writes into the
        /// game's memory when it runs the command buffer.
        updates: Mutex<Vec<(u64, u64, Vec<u8>)>>,
        /// The game's memory the device writes into (the window is imported in place), and how many submits it has run.
        mem: Mutex<Option<Arc<SparseHost>>>,
        ran: std::sync::atomic::AtomicUsize,
        /// Whether the made-up device has the LOD feedback buffer and kernel (`CmdOps::lod_ready`): no test touches the process's real
        /// device, whatever other tests of the process have started.
        lod_feed: AtomicBool,
        /// Whether the made-up device offers graphics side batches (`Backend::side_offered`), and what it was given: (queue slot, value it signals, batch it follows, command buffer).
        side: AtomicBool,
        sides: Mutex<Vec<(usize, u64, u64, CmdId)>>,
        pair_signal: AtomicBool,
        pair_waits: AtomicU64,
    }

    impl Backend for Fake {
        fn side_offered(&self, _slot: usize) -> bool {
            self.side.load(Ordering::SeqCst)
        }
        fn side_begin_cmd(&self, _slot: usize, _pool: usize) -> Result<CmdId, BackendError> {
            Ok(self.next.fetch_add(1, Ordering::SeqCst) + 100)
        }
        fn side_reset_pool(&self, _slot: usize, _pool: usize) -> Result<(), BackendError> {
            Ok(())
        }
        fn side_submit(&self, slot: usize, side: &super::super::submit::Side) -> Result<(), BackendError> {
            self.sides.lock().push((slot, side.value, side.after, side.cmd));
            Ok(())
        }
        fn reset_pool(&self, _slot: usize, _pool: usize) -> Result<(), BackendError> {
            Ok(())
        }
        fn begin_cmd(&self, _slot: usize, _pool: usize) -> Result<CmdId, BackendError> {
            Ok(self.next.fetch_add(1, Ordering::SeqCst) + 100)
        }
        fn wait_barrier(&self, _cmd: CmdId) {}
        fn submit(&self, slot: usize, items: &[SubmitItem]) -> Result<(), BackendError> {
            for i in items {
                self.submits.lock().push((slot, i.value, i.cmd));
                self.top[slot].fetch_max(i.value, Ordering::SeqCst);
            }
            Ok(())
        }
        fn value(&self, slot: usize) -> Result<u64, BackendError> {
            Ok(self.vals[slot].load(Ordering::SeqCst))
        }
        fn wait_any(&self, targets: &[(usize, u64)], _timeout: Duration) -> Result<(), BackendError> {
            if let &[(slot, value)] = targets {
                self.pair_waits.fetch_add(1, Ordering::SeqCst);
                if self.pair_signal.load(Ordering::SeqCst) {
                    assert!(value <= self.top[slot].load(Ordering::SeqCst));
                    self.run_device();
                    self.vals[slot].fetch_max(value, Ordering::SeqCst);
                }
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(1));
            Ok(())
        }
    }

    impl Fake {
        /// The device runs the submitted command buffers: their buffer updates reach the game's memory (not yet signalled done).
        fn run_device(&self) {
            let submits = self.submits.lock();
            let from = self.ran.swap(submits.len(), Ordering::SeqCst);
            let Some(host) = self.mem.lock().clone() else { return };
            let updates = self.updates.lock();
            for (_, _, cmd) in submits.iter().skip(from) {
                for (cb, off, data) in updates.iter().filter(|u| Some(u.0) == *cmd) {
                    let _ = cb;
                    for (i, w) in data.chunks(4).enumerate() {
                        host.put(BASE + off + 4 * i as u64, &[u32::from_le_bytes([w[0], w[1], w[2], w[3]])]);
                    }
                }
            }
        }

        fn complete_all(&self) {
            self.run_device();
            for s in 0..MAX_QUEUES {
                self.vals[s].fetch_max(self.top[s].load(Ordering::SeqCst), Ordering::SeqCst);
            }
        }
    }

    fn quick() -> Cfg {
        Cfg {
            gpu_stall: Duration::from_millis(80),
            report: Duration::from_millis(90),
            ring_full: Duration::from_millis(60),
            progress_stall: Duration::from_millis(50),
            scan: Duration::from_millis(1),
            cycle_poll: Duration::from_millis(5),
        }
    }

    /// One window over all of the game's memory.
    struct OneWindow;

    impl Windows for OneWindow {
        fn window(&self, r: GuestRange) -> Result<BufRef, &'static str> {
            Ok(BufRef { buffer: vk::Buffer::from_raw(WIN), offset: r.base - BASE, len: r.len })
        }
        fn guest_of(&self, buffer: vk::Buffer) -> Option<u64> {
            (buffer.as_raw() == WIN).then_some(BASE)
        }
    }

    /// One window over all of the game's memory, with the device run table such a window has: guest [BASE, BASE + 1 MiB) at device address 0x20_0000.
    struct RunWindow;

    impl Windows for RunWindow {
        fn window(&self, r: GuestRange) -> Result<BufRef, &'static str> {
            OneWindow.window(r)
        }
        fn guest_of(&self, buffer: vk::Buffer) -> Option<u64> {
            OneWindow.guest_of(buffer)
        }
        fn device_runs(&self) -> Option<DeviceRuns> {
            Some(DeviceRuns { version: 3, runs: Arc::new(vec![DevRun { start: BASE, end: BASE + (1 << 20), dev: 0x20_0000 }]) })
        }
    }

    thread_local! {
        /// What a draw lane that runs saw of its context on this thread: (ring address, a gate block, notes given, runs in the table).
        static SEEN: std::cell::RefCell<Vec<(u64, u64, bool, Option<usize>)>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// Logs the commands a batch's command buffer is given: (command buffer, what).
    struct LogOps(Log, Arc<Fake>);

    impl CmdOps for LogOps {
        fn barrier_all(&self, cb: vk::CommandBuffer) {
            self.0.lock().push((cb.as_raw(), "barrier_all".into()));
        }
        fn barrier_cp(&self, cb: vk::CommandBuffer) {
            self.0.lock().push((cb.as_raw(), "barrier_cp".into()));
        }
        fn image_barrier(&self, cb: vk::CommandBuffer, _i: vk::Image, _a: vk::ImageAspectFlags, _s: ImgStep) {
            self.0.lock().push((cb.as_raw(), "image_barrier".into()));
        }
        fn images_move(&self, cb: vk::CommandBuffer, images: &[(vk::Image, vk::ImageAspectFlags, ImgStep)]) {
            self.0.lock().push((cb.as_raw(), format!("images_move {}", images.len())));
        }
        fn update_buffer(&self, cb: vk::CommandBuffer, _b: vk::Buffer, offset: u64, data: &[u8]) {
            self.0.lock().push((cb.as_raw(), format!("update {offset:#x} {}", data.len())));
            self.1.updates.lock().push((cb.as_raw(), offset, data.to_vec()));
        }
        fn copy_buffer(&self, cb: vk::CommandBuffer, _s: vk::Buffer, _d: vk::Buffer, so: u64, d: u64, n: u64) {
            self.0.lock().push((cb.as_raw(), format!("copy {so:#x} {d:#x} {n}")));
        }
        fn fill_buffer(&self, cb: vk::CommandBuffer, _b: vk::Buffer, offset: u64, size: u64, v: u32) {
            self.0.lock().push((cb.as_raw(), format!("fill {offset:#x} {size} {v:#x}")));
        }
        fn game_stamp(&self, _slot: usize, cb: vk::CommandBuffer, top: bool) -> Result<u64, &'static str> {
            self.0.lock().push((cb.as_raw(), format!("write_timestamp top={top}")));
            Ok(0x77)
        }
        fn lod_ready(&self) -> Result<(), &'static str> {
            if self.1.lod_feed.load(Ordering::SeqCst) {
                Ok(())
            } else {
                Err(super::super::lodfeed::name::UNAVAILABLE)
            }
        }
        fn lod_record(&self, cb: vk::CommandBuffer, _dst: &BufRef, plan: &super::super::lodfeed::PacketPlan, _ring: u64, _detail: u32) -> Result<(), &'static str> {
            self.0.lock().push((cb.as_raw(), format!("lod_stats write={}", plan.write)));
            Ok(())
        }
    }

    struct NoImages;

    impl ImageStore for NoImages {
        fn texture(&mut self, _io: &mut Io<'_>, _t: &[u32; 8], _w: bool) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn color_target(&mut self, _io: &mut Io<'_>, _r: &Regs, _s: u32) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn depth_target(&mut self, _io: &mut Io<'_>, _r: &Regs) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn sampler(&mut self, _s: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
            Err("sampler_unresolved")
        }
        fn written(&self, _base: u64) -> Option<Surface> {
            None
        }
    }

    /// A store that serves every texture fetch with a surface of that base (no image).
    #[derive(Default)]
    struct PinStore;

    impl ImageStore for PinStore {
        fn texture(&mut self, _io: &mut Io<'_>, t: &[u32; 8], _write: bool) -> Result<Surface, &'static str> {
            Ok(Surface { base: u64::from(t[0]), image: vk::Image::null(), view: vk::ImageView::null(), format: vk::Format::UNDEFINED, extent: vk::Extent3D::default(), aspect: vk::ImageAspectFlags::COLOR, image_aspect: vk::ImageAspectFlags::COLOR })
        }
        fn color_target(&mut self, _io: &mut Io<'_>, _r: &Regs, _s: u32) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn depth_target(&mut self, _io: &mut Io<'_>, _r: &Regs) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn sampler(&mut self, _s: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
            Err("sampler_unresolved")
        }
        fn written(&self, _base: u64) -> Option<Surface> {
            None
        }
    }

    struct NoShaders;

    impl ComputeStore for NoShaders {
        fn compute(&self, _id: &ComputeId) -> Result<CsProgram, &'static str> {
            Err(hole::STORE_MISS)
        }
    }

    impl ShaderStore for NoShaders {
        fn graphics(&self, _key: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str> {
            Err(hole::STORE_MISS)
        }
    }

    struct NoSlots;

    impl ComputeSlotSource for NoSlots {
        fn slots(&self, _id: &ComputeId) -> Result<ComputeSlots, &'static str> {
            Err(hole::STORE_MISS)
        }
    }

    /// A draw lane that runs nothing: every draw is skipped by the name it is given. `runs`: it says it runs draws (then a draw that gets
    /// here is `run`, which is counted and refused as `fake_run`).
    struct NoDraw {
        leaf: Arc<RenderLeaf>,
        closed: Arc<AtomicU64>,
        skipped: Arc<Mutex<Vec<&'static str>>>,
        runs: bool,
    }

    impl NoDraw {
        /// A lane no test looks at (its own leaf, nothing shared).
        fn plain() -> NoDraw {
            NoDraw { leaf: Arc::new(RenderLeaf::new(Box::new(|_| {}))), closed: Arc::new(AtomicU64::new(0)), skipped: Arc::new(Mutex::new(Vec::new())), runs: false }
        }
    }

    impl DrawSkip for NoDraw {
        fn skip(&mut self, _at: &At, _c: &CommandCtx<'_>, _cx: &mut Ctx<'_>, name: &'static str) -> Verdict {
            self.skipped.lock().push(name);
            Verdict::Skip(name)
        }
        fn runs(&self) -> bool {
            self.runs
        }
        fn run(&mut self, _at: &At, _c: &CommandCtx<'_>, cx: &mut Ctx<'_>) -> Verdict {
            SEEN.with(|s| s.borrow_mut().push((cx.ring, cx.gates.take(2), cx.notes.is_some(), cx.io.arena.device_runs().map(|r| r.runs.len()))));
            self.skipped.lock().push("fake_run");
            Verdict::Skip("fake_run")
        }
        fn close(&mut self) {
            self.closed.fetch_add(1, Ordering::SeqCst);
        }
        fn leaf(&self) -> Option<Arc<RenderLeaf>> {
            Some(self.leaf.clone())
        }
    }

    /// A ring of `cap` blocks that has to be reset once full.
    struct FakeRing {
        used: u64,
        cap: u64,
        resets: Arc<AtomicU64>,
    }

    impl CsGpu for FakeRing {
        fn storage_align(&self) -> u64 {
            256
        }
        fn max_range(&self) -> u64 {
            1 << 28
        }
        fn upload(&mut self, _cb: vk::CommandBuffer, _w: &[u32]) -> Result<(vk::Buffer, u64), &'static str> {
            Ok((vk::Buffer::from_raw(50), 0))
        }
        fn dispatch(&mut self, _cb: vk::CommandBuffer, _o: &ComputeObject, _d: &[Desc], _l: Launch) -> Result<(), &'static str> {
            Ok(())
        }
        #[cfg(feature = "loop-watchdog")]
        fn watchdog(&mut self) -> Result<vk::Buffer, &'static str> {
            Ok(vk::Buffer::from_raw(60))
        }
        fn reset(&mut self) {
            self.used = 0;
            self.resets.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl RingGpu for FakeRing {
        fn fits(&self, bytes: u64) -> bool {
            self.used + bytes <= self.cap
        }
    }

    struct Pump {
        stop: Arc<AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl Pump {
        /// A thread that completes every submitted batch and runs the completion pass, as the device and the completion thread would.
        fn start(fake: &Arc<Fake>, spine: &Arc<Spine>) -> Pump {
            let stop = Arc::new(AtomicBool::new(false));
            let (f, sp, s) = (fake.clone(), spine.clone(), stop.clone());
            let handle = std::thread::spawn(move || {
                while !s.load(Ordering::SeqCst) {
                    f.complete_all();
                    sp.step(std::time::Instant::now());
                    std::thread::sleep(Duration::from_micros(200));
                }
            });
            Pump { stop, handle: Some(handle) }
        }
    }

    impl Drop for Pump {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    struct Rig {
        fake: Arc<Fake>,
        host: Arc<SparseHost>,
        spine: Arc<Spine>,
        arena: Arc<LiveArena>,
        queue: Arc<LiveQueue>,
        dispatch: Mutex<LiveDispatch>,
        log: Log,
        slot: usize,
        /// The gfx queue's rendering-instance leaf: its end is logged on the command buffer it ended in, as `end_rendering`.
        leaf: Arc<RenderLeaf>,
        /// Dispatches that closed the draw lane, the draws it was given by name, and the draws hook of the gfx queue.
        closed: Arc<AtomicU64>,
        skipped: Arc<Mutex<Vec<&'static str>>>,
        draws: Mutex<LiveDraws>,
    }

    impl Rig {
        fn new(live: bool) -> Rig {
            Rig::build(live, false, Box::new(NoImages))
        }

        fn with(live: bool, runs: bool) -> Rig {
            Rig::build(live, runs, Box::new(NoImages))
        }

        fn with_images(live: bool, images: Box<dyn ImageStore>) -> Rig {
            Rig::build(live, false, images)
        }

        fn build(live: bool, runs: bool, images: Box<dyn ImageStore>) -> Rig {
            Rig::build_over(live, runs, images, Arc::new(OneWindow))
        }

        fn build_over(live: bool, runs: bool, images: Box<dyn ImageStore>, windows: Arc<dyn Windows>) -> Rig {
            Rig::build_lane(live, runs, images, windows, None)
        }

        /// A rig whose gfx queue's draw lane is `lane` (a test's own, `runs` true: the lane gets the draw).
        fn with_lane(images: Box<dyn ImageStore>, lane: Box<dyn DrawSkip>) -> Rig {
            Rig::build_lane(true, true, images, Arc::new(OneWindow), Some(lane))
        }

        fn build_lane(live: bool, runs: bool, images: Box<dyn ImageStore>, windows: Arc<dyn Windows>, lane: Option<Box<dyn DrawSkip>>) -> Rig {
            let fake = Arc::new(Fake::default());
            let host = Arc::new(SparseHost::new());
            *fake.mem.lock() = Some(host.clone());
            let spine = Spine::new(fake.clone(), host.clone(), quick());
            if live {
                spine.set_live();
            }
            let slot = spine.attach(crate::gpu::GFX, "gfx").unwrap();
            let arena = Arc::new(LiveArena::new(host.clone(), windows, spine.clone()));
            let log: Log = Arc::new(Mutex::new(Vec::new()));
            let ended = log.clone();
            let leaf = Arc::new(RenderLeaf::new(Box::new(move |cb| ended.lock().push((cb.as_raw(), "end_rendering".into())))));
            let (closed, skipped) = (Arc::new(AtomicU64::new(0)), Arc::new(Mutex::new(Vec::new())));
            let draw = NoDraw { leaf: leaf.clone(), closed: closed.clone(), skipped: skipped.clone(), runs };
            // The gfx queue takes the lane the install made first; another queue's lane is made on its first draw (it skips by name).
            let other = NoDraw { leaf: leaf.clone(), closed: closed.clone(), skipped: skipped.clone(), runs };
            let other = Mutex::new(Some(other));
            let make: DrawMaker = Box::new(move || {
                let d = other.lock().take().unwrap_or_else(NoDraw::plain);
                Ok(Box::new(d) as Box<dyn DrawSkip>)
            });
            let lane: Box<dyn DrawSkip> = lane.unwrap_or_else(|| Box::new(draw));
            let shared = LiveShared::new(arena.clone(), Arc::new(NoShaders), images, Some(lane), make);
            let ring = FakeRing { used: 0, cap: u64::MAX, resets: Arc::new(AtomicU64::new(0)) };
            let (queue, dispatch, draws) = queue_parts(shared, spine.clone(), slot, true, Arc::new(NoSlots), Box::new(LogOps(log.clone(), fake.clone())), Box::new(ring));
            Rig { fake, host, spine, arena, queue, dispatch: Mutex::new(dispatch), log, slot, leaf, closed, skipped, draws: Mutex::new(draws) }
        }

        fn buf(&self, addr: u64, len: u64) -> BufRef {
            self.arena.locate(GuestRange { base: addr, len }).unwrap()
        }

        /// The commands of the command buffer a submitted batch carried.
        fn ops_of(&self, value: u64) -> Vec<String> {
            let cmd = self.fake.submits.lock().iter().find(|s| s.1 == value).and_then(|s| s.2).expect("batch submitted with a command buffer");
            self.log.lock().iter().filter(|(cb, _)| *cb == cmd).map(|(_, w)| w.clone()).collect()
        }
    }

    // ---- a CP copy asks the word book, not the book or the image store, whether its source was written by a skipped command ----

    #[test]
    fn stop_activity_keeps_calls_timeline_and_pictures_separate() {
        let line = stop_activity(614);
        assert!(line.starts_with("NFRAME LIVE ACTIVITY phase=cpu_stop flip=614 "));
        assert_eq!(line.lines().count(), 1);
        for name in ["draws_done", "draws_refused", "draws_recorded", "draws_done_no_draw_call",
                     "draw_calls_recorded", "draw_calls_complete_seen", "present_ticketed", "presented",
                     "presented_new_picture", "presented_hue_clear", "presented_repeat_picture"] {
            let values: Vec<_> = line.split_whitespace().filter_map(|s| s.split_once('='))
                .filter(|(key, _)| *key == name).collect();
            assert_eq!(values.len(), 1, "{name} in {line}");
            assert!(values[0].1.parse::<u64>().is_ok());
        }
    }

    /// Owner G488, row R20: the status carries one `no_draw` line (always on, no census needed) once a live draw was accepted with no call, and the
    /// census-only rows (dispatch sites, state tuples) are not there without an installed census.
    #[test]
    fn refusal_census_rows_carry_one_no_draw_line_once_a_live_draw_was_accepted_without_a_call() {
        crate::gpu::native_frame::draw::no_draw_reasons::note_live(crate::gpu::native_frame::resource::NoDraw::InertCode);
        let rows = refusal_census_rows();
        let lines: Vec<&String> = rows.iter().filter(|row| row.starts_with("NFRAME LIVE no_draw total=")).collect();
        assert_eq!(lines.len(), 1, "{rows:#?}");
        assert!(lines[0].contains(" inert_code=") && !lines[0].contains(" inert_code=0 "), "{}", lines[0]);
        if GLOBAL.get().is_none() {
            assert!(!rows.iter().any(|row| row.starts_with("NFRAME LIVE dispatch_sites") || row.starts_with("NFRAME LIVE STATE_TUPLE")), "{rows:#?}");
        }
    }

    #[test]
    fn live_cp_copy_of_a_source_no_skipped_command_wrote_takes_no_book_lock() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        // The book's write lock is held here for the whole copy: a copy that asked for it would block and never finish. (The image store is
        // taken, for one `memory_written` of the destination, `void_fills`: it is not held here.)
        let world = r.queue.shared.book.book.write();
        let (tx, rx) = std::sync::mpsc::channel();
        let q = r.queue.clone();
        let t = std::thread::spawn(move || {
            for k in 0..64u64 {
                q.copy(cp_at(), a + 0x4000 + 0x100 * k, a + 0x100 * k, 0x40).unwrap();
            }
            tx.send(()).unwrap();
        });
        rx.recv_timeout(Duration::from_secs(5)).expect("64 CP copies finished while another thread held the book");
        drop(world);
        t.join().unwrap();
        assert!(!r.queue.shared.words.covers(a + 0x4000, 0x4000), "nothing was noted: the destinations are clean");
    }

    #[test]
    fn live_cp_copy_of_a_source_a_skipped_command_wrote_notes_the_destination_on_both_books() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        // A skipped command wrote [a, a + 0x80): on the unrun book and, through the feed, on the word book.
        r.queue.shared.note_unrecorded(GuestRange { base: a, len: 0x80 }, r.slot, &r.spine, "test");
        assert!(r.queue.shared.words.covers(a + 0x40, 4));
        // A copy from the middle of it: the destination is noted by the CP (NO_CMD) on the unrun book and on the word book.
        r.queue.copy(cp_at(), a + 0x2000, a + 0x40, 0x20).unwrap();
        assert!(r.queue.shared.book.book.read().covers_known(GuestRange { base: a + 0x2000, len: 0x20 }));
        assert!(r.queue.shared.words.covers(a + 0x2000, 0x20));
        assert!(!r.queue.shared.words.covers(a + 0x2020, 0x20), "only the copied bytes");
        // A copy from the destination follows the chain.
        r.queue.copy(cp_at(), a + 0x3000, a + 0x2000, 0x20).unwrap();
        assert!(r.queue.shared.words.covers(a + 0x3000, 0x20));
        // A copy from clean memory notes nothing.
        r.queue.copy(cp_at(), a + 0x5000, a + 0x4000, 0x20).unwrap();
        assert!(!r.queue.shared.words.covers(a + 0x5000, 0x20));
    }

    #[test]
    fn live_ordered_args_require_exact_same_queue_replacement() {
        let r = Rig::new(true);
        let sh = &r.queue.shared;
        let a = BASE + 0x1000;
        let span = GuestRange { base: a, len: 12 };
        let blocked = |slot| {
            let mut delta = Unrun { live_indirect_slot: Some(slot), ..Unrun::default() };
            UnrunBook::live_call(&sh.book, &mut delta).covers_indirect(span)
        };
        sh.note_unrecorded(span, r.slot, &r.spine, "refused_producer");
        assert!(blocked(r.slot));

        // Declaring a possible shader write proves no byte was replaced.
        r.queue.rec.lock().buffer_use(r.buf(a, 12), Use::Write);
        sh.cut_fresh();
        assert!(sh.words.covers(a, 12));
        assert!(blocked(r.slot));

        assert_eq!(r.queue.fill(cp_at(), a + 1, 1, 4), Err(CP_UNALIGNED));
        assert!(blocked(r.slot));
        r.queue.fill(cp_at(), a, 1, 8).unwrap();
        assert!(blocked(r.slot));
        let words = r.queue.stream_words(cp_at(), &[(a + 8, 1)], None).unwrap();
        assert_eq!(words.recorded, 1);
        assert!(sh.book.book.read().covers(span), "the old all-writes predicate still refuses");
        assert!(!blocked(r.slot));
        assert!(blocked((r.slot + 1) % MAX_QUEUES));

        // A refusal later in the same stream puts that byte back on the dependency.
        sh.note_unrecorded(GuestRange { base: a + 8, len: 4 }, r.slot, &r.spine, "new_refusal");
        assert!(blocked(r.slot));
        r.queue.fill(cp_at(), a + 8, 1, 4).unwrap();
        assert!(!blocked(r.slot));
        sh.note_unrecorded(span, (r.slot + 1) % MAX_QUEUES, &r.spine, "foreign_refusal");
        r.queue.fill(cp_at(), a, 1, 12).unwrap();
        assert!(blocked(r.slot));
    }

    #[test]
    fn live_ordered_args_keep_image_and_unknown_writer_refusals() {
        let r = Rig::new(true);
        let sh = &r.queue.shared;
        let a = BASE + 0x1000;
        let span = GuestRange { base: a, len: 12 };
        let blocked = |rig: &Rig, span| {
            let mut delta = Unrun { live_indirect_slot: Some(rig.slot), ..Unrun::default() };
            UnrunBook::live_call(&rig.queue.shared.book, &mut delta).covers_indirect(span)
        };
        sh.note_unrecorded(span, r.slot, &r.spine, "refused_producer");
        r.queue.fill(cp_at(), a, 1, 12).unwrap();
        assert!(!blocked(&r, span));
        assert!(!blocked(&r, GuestRange { base: a + 12, len: 12 }));
        let mut unknown = Unrun::default();
        unknown.raise("unknown_producer");
        sh.publish(&unknown, r.slot, &r.spine);
        r.queue.fill(cp_at(), a, 1, 12).unwrap();
        assert!(blocked(&r, span));
        sh.flip();
        assert!(blocked(&r, span));
        r.queue.fill(cp_at(), a, 1, 12).unwrap();
        assert!(blocked(&r, span));

        let image_rig = Rig::new(true);
        let mut image = Unrun::default();
        image.note_image(GuestRange { base: a, len: 4 });
        image_rig.queue.shared.publish(&image, image_rig.slot, &image_rig.spine);
        image_rig.queue.fill(cp_at(), a, 1, 12).unwrap();
        assert!(blocked(&image_rig, span));
    }

    #[test]
    fn live_ordered_args_accept_recorded_copy_from_clean_source_only() {
        let r = Rig::new(true);
        let sh = &r.queue.shared;
        let a = BASE + 0x1000;
        let span = GuestRange { base: a, len: 12 };
        let blocked = |slot| {
            let mut delta = Unrun { live_indirect_slot: Some(slot), ..Unrun::default() };
            UnrunBook::live_call(&sh.book, &mut delta).covers_indirect(span)
        };
        sh.note_unrecorded(span, r.slot, &r.spine, "refused_producer");
        // A copy of bytes a refused command may have written carries its dependency.
        sh.note_unrecorded(GuestRange { base: a + 0x40, len: 12 }, r.slot, &r.spine, "refused_source");
        r.queue.copy(cp_at(), a, a + 0x40, 12).unwrap();
        assert!(blocked(r.slot));
        // A partial copy from clean memory leaves refused bytes unreplaced.
        r.queue.copy(cp_at(), a, a + 0x4000, 8).unwrap();
        assert!(blocked(r.slot));
        r.queue.copy(cp_at(), a + 8, a + 0x4008, 4).unwrap();
        assert!(!blocked(r.slot));
        assert!(sh.book.book.read().covers(span), "the old all-writes predicate still refuses");
        assert!(blocked((r.slot + 1) % MAX_QUEUES));
        // An unknown writer forgets the replacement and vetoes a later copy.
        let mut unknown = Unrun::default();
        unknown.raise("unknown_producer");
        sh.publish(&unknown, r.slot, &r.spine);
        r.queue.copy(cp_at(), a, a + 0x4000, 12).unwrap();
        assert!(blocked(r.slot));
    }

    // ---- the LOD_STATS packet (`lodfeed`): decided by its words, recorded only where the engine has its feedback buffer ----

    #[test]
    fn live_lod_stats_packet_is_named_when_it_cannot_be_done_and_the_range_it_named_stays_unwritten() {
        use super::super::lodfeed::{LodSink, name as lname, packet_name as pname};
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        // Words the source gives no meaning: named, nothing recorded, and the part of the game's buffer the packet named is on the books as
        // not written (a read of it stops by name), up to the 0x840 bytes of entries.
        assert_eq!(r.queue.lod_stats(cp_at(), a, 0x1000, 1), Err(lname::FLAGS), "a reserved bit has no meaning in any source");
        assert!(r.queue.shared.words.covers(a + 0x40, 8) && r.queue.shared.words.covers(a + 0x838, 8));
        assert_eq!(r.queue.lod_stats(cp_at(), a + 0x4004, 0x1000, 0x80000), Err(lname::BUFFER_UNALIGNED));
        assert!(r.queue.shared.words.covers(a + 0x4004 + 0x40, 8));
        // Too small: only the size it declared.
        assert_eq!(r.queue.lod_stats(cp_at(), a + 0x8000, 0x100, 0x80000), Err(lname::BUFFER_TOO_SMALL));
        assert!(r.queue.shared.words.covers(a + 0x8000 + 0xF8, 8));
        assert!(!r.queue.shared.words.covers(a + 0x8000 + 0x100, 8));
        // Size 0: nothing to book.
        assert_eq!(r.queue.lod_stats(cp_at(), a + 0xC000, 0, 0x80000), Err(lname::BUFFER_TOO_SMALL));
        assert!(!r.queue.shared.words.covers(a + 0xC000, 8));
        // Must change nothing: no buffer names nothing and books nothing.
        assert_eq!(r.queue.lod_stats(cp_at(), 0, 0x1000, 0), Ok(()));
        assert!(!r.queue.shared.words.covers(0, 8));
        assert!(!r.queue.recording(), "no kernel was recorded");
        // A queue that is not the graphics queue gets no answer (PAL has the packet in the ME header only), whatever the words say.
        let other = LiveQueue {
            shared: r.queue.shared.clone(),
            spine: r.queue.spine.clone(),
            slot: r.queue.slot,
            gfx: false,
            rec: r.queue.rec.clone(),
            holes: r.queue.holes.clone(),
            draw: r.queue.draw.clone(),
            stops_seen: Mutex::new(super::super::Skips::default()),
            present: Mutex::new(super::super::livepresent::Presenter::new(Box::new(super::super::livepresent::VkPresentOps))),
        };
        let b = BASE + 0x20000;
        assert_eq!(other.lod_stats(cp_at(), b, 0x1000, 0x80000), Err(pname::NOT_GRAPHICS_QUEUE));
        assert!(r.queue.shared.words.covers(b + 0x40, 8));
        assert_eq!(other.lod_stats(cp_at(), 0, 0, 0), Ok(()));
        assert!(!r.queue.recording());
        // A handled packet where the engine has no feedback buffer (no device here): named, and the game's range is on the books as not
        // written, so a read of it is refused by name (never a zero). With a device the kernel is recorded for it.
        let c = a + 0x6000;
        r.fake.lod_feed.store(false, Ordering::SeqCst);
        assert_eq!(r.queue.lod_stats(cp_at(), c, 0x1000, 0x80000), Err(lname::UNAVAILABLE));
        assert!(r.queue.shared.words.covers(c + 0x40, 8));
        assert!(!r.queue.recording(), "nothing was recorded for it either");
        // With the feedback buffer and kernel (the made-up device has them): the kernel is in the stream, on the command buffer of the batch,
        // and the packet's own range is the part the kernel writes (no refusal names it, so it is not on the books as unwritten).
        r.fake.lod_feed.store(true, Ordering::SeqCst);
        let d = a + 0x10000;
        match r.queue.lod_stats(cp_at(), d, 0x1000, 0x80000) {
            Ok(()) => {}
            // (The process's interval is shared by the tests of the process, so the answer is Ok or a name of the lod_stats family.)
            Err(why) => assert!(why.starts_with("lod_stats_"), "{why}"),
        }
        assert!(r.queue.recording(), "the kernel is in the stream");
        assert_eq!(r.log.lock().iter().filter(|(_, o)| o.starts_with("lod_stats")).count(), 1, "one kernel for the one packet");
    }

    // ---- P1..P7: seven recorded operations, in order, ahead of the label that follows them ----

    #[test]
    fn live_seven_recorded_ops_are_in_the_batch_before_the_label() {
        let r = Rig::new(true);
        let pump = Pump::start(&r.fake, &r.spine);
        let a = BASE + 0x1000;
        let value = r.spine.open_value(r.slot);
        {
            let mut rec = r.queue.rec.lock();
            // P1..P3: three shader writes of three ranges (a dispatch's uses), P4: a copy, P5: a fill, P6: CP words, P7: a shader write.
            for k in 0..3 {
                rec.buffer_use(r.buf(a + 0x100 * k, 0x80), Use::Write);
            }
            rec.cp_copy(r.buf(a + 0x1000, 0x40), r.buf(a + 0x2000, 0x40)).unwrap();
            rec.cp_fill(r.buf(a + 0x3000, 0x40), 0xAB).unwrap();
        }
        assert_eq!(r.queue.stream_words(cp_at(), &[(a + 0x4000, 7)], None).unwrap().recorded, 1);
        r.queue.rec.lock().buffer_use(r.buf(a + 0x5000, 0x80), Use::Write);
        assert!(r.queue.recording(), "the queue holds recorded GPU work");
        // The label follows the seven operations (RELEASE_MEM after them in the stream).
        assert_eq!(r.spine.release(r.slot, vec![Effect::Label { addr: LABEL, value: 5, wide: false }]).unwrap(), value);
        r.spine.end_submission(r.slot, 1, true).unwrap();
        // Everything recorded was in the one batch the label waits for.
        let ops = r.ops_of(value);
        assert_eq!(ops.first().map(String::as_str), Some("barrier_all"), "a batch starts with a memory dependency");
        let at = |p: &str| ops.iter().position(|o| o.starts_with(p)).unwrap_or_else(|| panic!("{p} missing from {ops:?}"));
        assert!(at("copy") < at("fill") && at("fill") < at("update"), "{ops:?}");
        assert!(ops.iter().filter(|o| *o == "barrier_cp").count() >= 3, "a barrier before each in-stream CP op: {ops:?}");
        // The label is written by the completion thread only after the batch's value passed.
        let t = std::time::Instant::now();
        while r.host.get(LABEL) != 5 {
            assert!(t.elapsed() < Duration::from_secs(2), "label never written");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(r.spine.done_value(r.slot) >= value, "the label is written only after its batch is done");
        // Published: the word is in memory, the pending tables are empty.
        assert_eq!(r.host.get(a + 0x4000), 7);
        assert_eq!(r.arena.pending(), (0, 0));
        drop(pump);
    }

    #[test]
    fn live_label_is_not_written_while_the_batch_is_not_done() {
        // No pump: the device never completes the batch, so nothing after it may be visible.
        let r = Rig::new(true);
        r.queue.rec.lock().buffer_use(r.buf(BASE + 0x1000, 0x80), Use::Write);
        r.spine.release(r.slot, vec![Effect::Label { addr: LABEL, value: 9, wide: false }]).unwrap();
        r.spine.end_submission(r.slot, 1, true).unwrap();
        r.spine.step(std::time::Instant::now());
        assert_eq!(r.host.get(LABEL), 0);
        r.fake.complete_all();
        r.spine.step(std::time::Instant::now());
        assert_eq!(r.host.get(LABEL), 9);
    }

    #[test]
    fn live_words_behind_gpu_work_are_deferred_and_read_from_the_overlay() {
        let r = Rig::new(true);
        let w = BASE + 0x2000;
        r.queue.rec.lock().buffer_use(r.buf(BASE + 0x1000, 0x80), Use::Write);
        assert!(r.spine.would_defer_words(r.slot), "behind recorded GPU work the words wait for it");
        let s = r.queue.stream_words(cp_at(), &[(w, 0x55)], None).unwrap();
        assert_eq!((s.recorded, s.batch), (1, Some(r.spine.open_value(r.slot))));
        assert_eq!(r.host.get(w), 0, "not in memory yet");
        let mut out = [0u8; 4];
        r.arena.read(GuestRange { base: w, len: 4 }, &mut out).unwrap();
        assert_eq!(u32::from_le_bytes(out), 0x55, "the overlay answers the unpublished word");
        r.spine.end_submission(r.slot, 1, true).unwrap();
        r.fake.complete_all();
        r.spine.step(std::time::Instant::now());
        assert_eq!(r.host.get(w), 0x55);
    }

    #[test]
    fn live_deferred_word_has_one_writer_the_stream_and_a_game_rewrite_is_not_undone() {
        let r = Rig::new(true);
        let w = BASE + 0x2000;
        r.queue.rec.lock().buffer_use(r.buf(BASE + 0x1000, 0x80), Use::Write);
        let s = r.queue.stream_words(cp_at(), &[(w, 0x55)], Some((w, 0x55, false))).unwrap();
        assert_eq!(s.recorded, 1);
        r.spine.end_submission(r.slot, 1, true).unwrap();
        // The device runs the batch: the stream's update puts the word in the game's memory, ahead of the batch's completion.
        r.fake.run_device();
        assert_eq!(r.host.get(w), 0x55, "the stream wrote the word at its place");
        // The game sees it and resets it (a label reset) before the batch is published.
        r.host.put(w, &[0x77]);
        r.fake.complete_all();
        r.spine.step(std::time::Instant::now());
        assert!(r.spine.done_value(r.slot) >= s.batch.unwrap(), "the batch is published");
        assert_eq!(r.host.get(w), 0x77, "no CPU effect writes the word again");
        assert_eq!(r.arena.pending(), (0, 0));
    }

    #[test]
    fn live_word_after_a_pending_cpu_label_to_its_address_keeps_the_cpu_effect() {
        let r = Rig::new(true);
        let w = BASE + 0x2000;
        r.queue.rec.lock().buffer_use(r.buf(BASE + 0x1000, 0x80), Use::Write);
        r.spine.release(r.slot, vec![Effect::Label { addr: w, value: 5, wide: false }]).unwrap();
        assert!(r.spine.cpu_effect_over(r.slot, &[(w, 0)]), "a pending label writes the address");
        assert!(!r.spine.cpu_effect_over(r.slot, &[(w + 4, 0)]));
        // Once published it no longer holds the stream back.
        r.spine.end_submission(r.slot, 1, true).unwrap();
        r.fake.complete_all();
        r.spine.step(std::time::Instant::now());
        assert!(!r.spine.cpu_effect_over(r.slot, &[(w, 0)]));
    }

    // ---- ex3refuse: gpu_read_of_pending_cp_effect and write_history_full, as the live queue names them ----

    #[test]
    fn live_gpu_read_over_a_pending_cp_effect_is_refused_by_name_and_counted_once() {
        use super::super::submit::pending::GPU_READ_OF_PENDING_CP_EFFECT as NAME;
        let r = Rig::new(true);
        let (w, other) = (BASE + 0x2000, BASE + 0x3000);
        let qa = QueueArena::new(&r.arena, &r.spine, r.slot);
        let range = |base, len| GuestRange { base, len };
        // Nothing pending: every range is located as before.
        assert!(qa.locate(range(w, 0x100)).is_ok());
        r.spine.release(r.slot, vec![Effect::Label { addr: w, value: 5, wide: false }]).unwrap();
        // A binding that meets the label's dword, an index range that ends in it, an argument that is it: refused by name.
        assert_eq!(qa.locate(range(w - 0x40, 0x41)).err(), Some(NAME));
        assert_eq!(qa.locate(range(w, 4)).err(), Some(NAME));
        assert_eq!(qa.locate(range(w + 3, 0x100)).err(), Some(NAME));
        // Must change nothing: ranges beside the dword, and another page, are located; the CP's own stream write is not a read.
        assert!(qa.locate(range(w + 4, 0x100)).is_ok());
        assert!(qa.locate(range(w - 0x40, 0x40)).is_ok());
        assert!(qa.locate(range(other, 0x100)).is_ok());
        assert!(r.queue.locate(range(w, 4)).is_ok());
        // The skip list names the three refusals once.
        let mut skips = crate::gpu::native_frame::Skips::default();
        r.queue.end_submission(&mut skips);
        assert_eq!(skips.count(NAME), 3);
        r.queue.end_submission(&mut skips);
        assert_eq!(skips.count(NAME), 3);
        assert_eq!(skips.count(super::super::submit::pending::WRITE_HISTORY_FULL), 0);
        // Written: located again.
        r.spine.end_submission(r.slot, 1, true).unwrap();
        r.fake.complete_all();
        r.spine.step(std::time::Instant::now());
        assert!(qa.locate(range(w, 4)).is_ok());
    }

    #[test]
    fn live_declared_global_extent_stops_before_a_pending_cp_effect() {
        let r = Rig::new(true);
        let word = BASE + 0x2000;
        let reader = r.spine.attach(0x77, "acb").unwrap();
        let receipt = Cell::new(None);
        let mut qa = QueueArena::new(&r.arena, &r.spine, reader);
        qa.dispatch_cp_refusal = Some(&receipt);
        let full = GuestRange { base: word - 0x40, len: 0x100 };
        assert!(qa.locate_dispatch_buffer(full).is_ok());
        assert_eq!(qa.before_dispatch_label(full), None);
        r.spine.release(r.slot, vec![Effect::Label { addr: word, value: 5, wide: false }]).unwrap();
        assert_eq!(qa.locate_dispatch_buffer(full).err(), Some(GPU_READ_OF_PENDING_CP_EFFECT));
        assert_eq!(qa.before_dispatch_label(full), Some(0x40));
        assert_eq!(qa.before_dispatch_label(GuestRange { len: full.len - 4, ..full }), None);
        assert_eq!(qa.before_dispatch_label(GuestRange { base: full.base + 4, ..full }), None);
        let prefix = GuestRange { len: qa.before_dispatch_label(full).unwrap(), ..full };
        assert!(qa.locate_dispatch_buffer(prefix).is_ok());
        // A second effect before the original label invalidates the proposed prefix.
        r.spine.release(r.slot, vec![Effect::Label { addr: word - 4, value: 7, wide: false }]).unwrap();
        assert_eq!(qa.locate_dispatch_buffer(prefix).err(), Some(GPU_READ_OF_PENDING_CP_EFFECT));
        let exact = GuestRange { base: word, len: 4 };
        assert_eq!(qa.locate_dispatch_buffer(exact).err(), Some(GPU_READ_OF_PENDING_CP_EFFECT));
        assert_eq!(qa.before_dispatch_label(exact), None);
        let subword = GuestRange { base: word - 2, len: 4 };
        assert_eq!(qa.locate_dispatch_buffer(subword).err(), Some(GPU_READ_OF_PENDING_CP_EFFECT));
        assert_eq!(qa.before_dispatch_label(subword), None);
    }

    #[test]
    fn live_pending_cp_dispatch_receipt_ignores_extent_locates() {
        let r = Rig::new(true);
        let word = BASE + 0x2000;
        let receipt = Cell::new(None);
        let mut qa = QueueArena::new(&r.arena, &r.spine, r.slot);
        qa.dispatch_cp_refusal = Some(&receipt);
        r.spine.release(r.slot, vec![Effect::Label { addr: word, value: 5, wide: false }]).unwrap();

        let base = word - 0x40;
        let overlap = GuestRange { base, len: 0x44 };
        assert_eq!(qa.locate(overlap).err(), Some(GPU_READ_OF_PENDING_CP_EFFECT));
        assert!(receipt.get().is_none());
        assert!(qa.locate_dispatch_buffer(GuestRange { base, len: 0x40 }).is_ok());
        assert!(receipt.get().is_none());

        assert_eq!(qa.locate_dispatch_buffer(overlap).err(), Some(GPU_READ_OF_PENDING_CP_EFFECT));
        let exact = receipt.get().expect("exact placement receipt");
        assert_eq!(exact.start, base);
        assert_eq!(qa.locate(GuestRange { base, len: 0x48 }).err(), Some(GPU_READ_OF_PENDING_CP_EFFECT));
        assert_eq!(receipt.get(), Some(exact), "later probes cannot change the dispatch receipt");
    }

    #[test]
    fn live_cpu_words_the_stream_also_wrote_do_not_refuse_their_own_queue() {
        use super::super::submit::pending::GPU_READ_OF_PENDING_CP_EFFECT as NAME;
        let r = Rig::new(true);
        let w = BASE + 0x2000;
        r.queue.rec.lock().buffer_use(r.buf(BASE + 0x1000, 0x80), Use::Write);
        r.spine.release(r.slot, vec![Effect::Label { addr: w, value: 5, wide: false }]).unwrap();
        // A word to the label's address: the CPU effect stays its writer and the stream also writes it.
        let batch = r.spine.write_words(r.slot, vec![(w, 7)], None).unwrap().unwrap();
        r.queue.cpu_words(cp_at(), &[(w, 7)], batch, true).unwrap();
        let own = QueueArena::new(&r.arena, &r.spine, r.slot);
        // (The label at the same address is written first and the word last: the stream's value is the final one.)
        assert!(own.locate(GuestRange { base: w, len: 4 }).is_ok());
        // The label of a word the stream did not write is still refused.
        r.spine.release(r.slot, vec![Effect::Label { addr: w + 0x80, value: 6, wide: false }]).unwrap();
        assert_eq!(own.locate(GuestRange { base: w + 0x80, len: 4 }).err(), Some(NAME));
        // A second word, past it, that the stream also wrote.
        let w2 = w + 0x40;
        let batch = r.spine.write_words(r.slot, vec![(w2, 1)], None).unwrap().unwrap();
        r.queue.cpu_words(cp_at(), &[(w2, 1)], batch, true).unwrap();
        assert!(own.locate(GuestRange { base: w2, len: 4 }).is_ok(), "the queue's own stream wrote it at its place");
        // Another queue is not ordered by this queue's stream.
        let c = r.spine.attach(0x77, "acb").unwrap();
        let foreign = QueueArena::new(&r.arena, &r.spine, c);
        assert_eq!(foreign.locate(GuestRange { base: w2, len: 4 }).err(), Some(NAME));
    }

    #[test]
    fn live_a_full_write_history_is_named_in_the_skip_list() {
        use super::super::submit::pending::WRITE_HISTORY_FULL as NAME;
        let r = Rig::new(true);
        r.spine.release(r.slot, vec![Effect::Label { addr: BASE + 0x2000, value: 1, wide: false }]).unwrap();
        let words: Vec<(u64, u32)> = (0..(1u64 << 18) + 2).map(|i| (BASE + 0x100_0000 + 4 * i, 1)).collect();
        r.spine.write_words(r.slot, words, None).unwrap();
        r.spine.end_submission(r.slot, 1, true).unwrap();
        r.fake.complete_all();
        r.spine.step(std::time::Instant::now());
        let mut skips = crate::gpu::native_frame::Skips::default();
        r.queue.end_submission(&mut skips);
        assert_eq!(skips.count(NAME), 3, "the label's address and two words did not fit");
        r.queue.end_submission(&mut skips);
        assert_eq!(skips.count(NAME), 3, "named once");
    }

    // ---- must change nothing: native options off ----

    #[test]
    fn live_options_off_change_nothing() {
        assert_eq!(store_path_from(None), None);
        assert_eq!(store_path_from(Some("")), None);
        assert_eq!(store_path_from(Some("   ")), None);
        assert_eq!(store_path_from(Some(" x ")), Some(PathBuf::from("x")));
        // Without `set_live` the spine writes a WRITE_DATA at once, with GPU work open or not, as it always did.
        let r = Rig::new(false);
        r.queue.rec.lock().buffer_use(r.buf(BASE + 0x1000, 0x80), Use::Write);
        let w = BASE + 0x3000;
        assert_eq!(r.spine.write_words(r.slot, vec![(w, 3)], None).unwrap(), None);
        assert_eq!(r.host.get(w), 3);
        // A reader with no live engine: no hook answers, nothing is waited for.
        let mut reader_has_live: Option<Arc<dyn LiveCp>> = None;
        assert!(reader_has_live.take().is_none());
    }

    // ---- the write table and the overlay ----

    #[test]
    fn live_copy_probe_maps_each_word_and_keeps_the_device_veto() {
        let r = Rig::new(true);
        let (other, _rec) = second_queue(&r);
        let mut qa = QueueArena::new(&r.arena, &r.spine, other);
        let word = BASE + 0x110;
        qa.copy_probe = Some((word, at(7, 0xaa00, 9)));
        let c = super::super::copyproof::Copied::plain(word, BASE, 16, Some(2));
        let row = [BASE, BASE + 4, BASE, BASE + 4];
        assert_eq!(QueueArena::probe_sources(&c, word), Some(row));
        assert_eq!(QueueArena::probe_sources(&c, word + 4), None);
        r.host.put(word, &[17, 18, 19, 20]);
        let mut out = [0; 4];
        qa.read(GuestRange { base: word + 12, len: 4 }, &mut out).unwrap();
        assert_eq!(u32::from_le_bytes(out), 20);
        {
            let mut m = r.arena.mem.lock();
            m.note_gpu(c.dst, r.slot, 1);
            m.note_cp(&[(BASE, 33)], r.slot, 1);
            m.note_gpu(GuestRange { base: BASE + 4, len: 4 }, other, 1);
            let stamps = QueueArena::probe_row(&m, row).unwrap();
            assert_eq!(stamps[0], (BASE, false, Some(2), 0, 0));
            assert_eq!(stamps[3], (BASE + 4, true, None, 1, 3));
        }
        qa.set_forward(&c);
        assert!(qa.gpu_written(c.dst));
        assert!(qa.forward_source(word).is_none());
        assert!(!qa.forwarded(c.dst));
    }

    #[test]
    fn live_copy_probe_observes_without_forwarding() {
        let r = Rig::new(true);
        let (other, _rec) = second_queue(&r);
        let mut qa = QueueArena::new(&r.arena, &r.spine, other);
        let word = BASE + 0x110;
        let dst = GuestRange { base: word, len: 4 };
        let near = GuestRange { base: word - 4, len: 4 };
        r.arena.mem.lock().note_gpu(dst, r.slot, 1);
        assert!(qa.gpu_written(dst));
        qa.copy_probe = Some((word, at(7, 0xaa00, 9)));
        assert!(qa.copy_hit(near).is_none());
        assert!(!qa.gpu_written(near));
        qa.set_forward(&super::super::copyproof::Copied::plain(word, BASE, 4, None));
        assert!(qa.gpu_written(dst));
        assert!(qa.forward_source(word).is_none());
        assert!(!qa.forwarded(dst));
        let mut m = r.arena.mem.lock();
        let pending = qa.probe_writers(&m, word);
        assert_eq!(pending.len(), 1);
        assert_eq!((pending[0].0.start, pending[0].1), (word, false));
        m.note_gpu_arena(other, 1);
        let both = qa.probe_writers(&m, word);
        assert_eq!(both.len(), 2);
        assert_eq!((both[1].0.end, both[1].1), (u64::MAX, true));
    }

    #[test]
    fn live_clock_separates_arena_lifetimes_and_rejects_unmapped_bytes() {
        let a = Rig::new(true);
        let b = Rig::new(true);
        let own = QueueArena::new(&a.arena, &a.spine, a.slot);
        let other = QueueArena::new(&b.arena, &b.spine, b.slot);
        let stamp = own.content_stamp().unwrap();
        assert!(own.unchanged_since(&[], stamp));
        assert!(!other.unchanged_since(&[], stamp));
        assert!(!own.unchanged_since(&[(u64::MAX, 1)], stamp));
        assert!(!own.unchanged_since(&[(0, 4)], stamp));
        assert_eq!(a.arena.content_stamp(), None, "a standalone arena cannot see the CP history");
    }

    #[test]
    fn live_range_history_keeps_retired_writes_and_ignores_unrelated_ones() {
        let src = GuestRange { base: 0x1000, len: 8 };
        let (lo, hi) = (src.base, src.base + src.len);
        let mut m = Mem::default();
        // The producer was recorded before the mark: its own write is not a change since.
        m.note_gpu(src, 0, 4);
        let mark = m.clips.touched.mark();
        assert_eq!(m.range_untouched(lo, hi, mark), Some(true));
        // Unrelated traffic during the wait: other ranges, a CP word elsewhere, a cut beside the source, the producer retiring.
        m.note_gpu(GuestRange { base: 0x2000, len: 64 }, 1, 9);
        m.note_cp(&[(0x3000, 7)], 1, 9);
        m.clips.cut(hi, hi + 8);
        m.prune(&|_| 9);
        assert_eq!(m.range_untouched(lo, hi, mark), Some(true));
        // ABA: a write to the source after the mark that retired before the check. The pruned table forgot it; the history did not.
        let mut aba = Mem::default();
        aba.note_gpu(src, 0, 4);
        let (mark, stamp) = (aba.clips.touched.mark(), aba.stencil_copy_stamp());
        aba.note_gpu(GuestRange { base: lo + 4, len: 4 }, 1, 5);
        aba.prune(&|_| 5);
        assert!(aba.stencil_copy_current(lo, hi, stamp), "the pending table cannot see a retired write");
        assert_eq!(aba.range_untouched(lo, hi, mark), Some(false));
        // A CP word, a reserved buffer write, an arena-wide write and a bare cut (a route with no pending entry) each count.
        let mut cp = Mem::default();
        let mark = cp.clips.touched.mark();
        cp.note_cp(&[(lo + 4, 1)], 0, 2);
        cp.prune(&|_| 2);
        assert_eq!(cp.range_untouched(lo, hi, mark), Some(false));
        let mut reserved = Mem::default();
        let mark = reserved.clips.touched.mark();
        reserved.note_buffer(src, 0, 2, None, true);
        reserved.prune(&|_| 2);
        assert_eq!(reserved.range_untouched(lo, hi, mark), Some(false));
        let mut wide = Mem::default();
        let mark = wide.clips.touched.mark();
        wide.note_gpu_arena(0, 3);
        wide.prune(&|_| 3);
        assert_eq!(wide.range_untouched(lo, hi, mark), Some(false));
        let mut cut = Mem::default();
        let mark = cut.clips.touched.mark();
        cut.clips.cut(lo, lo + 4);
        assert_eq!(cut.range_untouched(lo, hi, mark), Some(false));
        // A history that lost the mark proves nothing, though no event met the range. A newer mark is held again.
        let mut lost = Mem::default();
        let mark = lost.clips.touched.mark();
        for k in 0..=TOUCHED_CAP as u64 { lost.clips.touched.note(0x10_0000 + 16 * k, 0x10_0004 + 16 * k); }
        assert_eq!(lost.range_untouched(lo, hi, mark), None);
        assert_eq!(lost.range_untouched(lo, hi, lost.clips.touched.mark()), Some(true));
        // An empty range, and a mark the history never issued, prove nothing.
        assert_eq!(m.range_untouched(lo, lo, mark), None);
        assert_eq!(m.range_untouched(lo, hi, m.clips.touched.mark() + 1), None);
    }

    #[test]
    fn live_range_history_tracks_an_image_claim_even_without_a_row() {
        let mut m = Mem::default();
        let stamp = m.clips.image_epoch;
        m.clips.cut(0x1000, 0x2000);
        assert_eq!(stamp, m.clips.image_epoch);
        m.clips.image_write(vk::Image::from_raw(45), 0, 1, false);
        assert!(m.clips.rows.is_empty());
        assert_ne!(stamp, m.clips.image_epoch);
    }

    #[test]
    fn live_range_history_refuses_a_range_an_image_row_holds() {
        let image = vk::Image::from_raw(131);
        let mut m = Mem::default();
        let b = clip_layer(image, 0);
        let claim = m.clips.image_write(image, 0, 1, true);
        assert!(m.clips.reserve(b, Some(claim), 1, &|_, _| true).is_some());
        let (lo, hi) = (b.range.base, b.range.base + b.range.len);
        let mark = m.clips.touched.mark();
        // A write to the image names no guest extent. Its row over the range refuses; a range beside it is unaffected.
        m.clips.image_write(image, 0, 2, false);
        assert_eq!(m.range_untouched(lo, hi, mark), Some(false));
        assert_eq!(m.range_untouched(hi, hi + 8, mark), Some(true));
        // The row's reservation after an earlier mark is itself an event on the range.
        let mut later = Mem::default();
        let mark = later.clips.touched.mark();
        let claim = later.clips.image_write(image, 0, 1, true);
        assert!(later.clips.reserve(b, Some(claim), 1, &|_, _| true).is_some());
        later.clips.rows.clear();
        assert_eq!(later.range_untouched(lo, hi, mark), Some(false));
    }

    #[test]
    fn live_range_history_spares_only_a_settled_image_write_beside_the_range() {
        let src = GuestRange { base: 0x1000, len: 8 };
        let (lo, hi) = (src.base, src.base + src.len);
        let image = vk::Image::from_raw(141);
        let b = clip_layer(image, 0);
        let (a, z) = (b.range.base, b.range.base + b.range.len);
        assert!(z <= lo || hi <= a, "the view is beside the source");
        let marks = |m: &Mem| (m.clips.touched.mark(), m.clips.image_epoch);
        // An ordered storage write of another image, reserved and settled by its own view.
        let write = |m: &mut Mem, effect: Option<ImageEffect>| {
            let claim = m.clips.image_write(image, 0, 1, true);
            assert!(m.clips.reserve(b, Some(claim), 1, &|_, _| true).is_some());
            if let Some(effect) = effect { assert!(m.clips.resolve_image(claim, effect)); }
        };
        let mut m = Mem::default();
        let (mark, since) = marks(&m);
        write(&mut m, Some(ImageEffect::Range(a, z)));
        // The shared epoch moved: the check before this history refused the untouched source here.
        assert_ne!(since, m.clips.image_epoch);
        assert_eq!(m.range_quiet(lo, hi, mark, since), Some(true));
        assert_eq!(m.range_quiet(a, a + 8, mark, since), Some(false));
        // A mark the history never issued proves nothing.
        assert_eq!(m.range_quiet(lo, hi, mark, m.clips.image_epoch + 1), Some(false));
        // Unsettled, aliased, unbacked and discarded writes refuse a disjoint range.
        let mut open = Mem::default();
        let (mark, since) = marks(&open);
        write(&mut open, None);
        assert_eq!(open.range_quiet(lo, hi, mark, since), Some(false));
        for effect in [ImageEffect::Alias, ImageEffect::Unmapped, ImageEffect::Discarded] {
            let mut m = Mem::default();
            let (mark, since) = marks(&m);
            write(&mut m, Some(effect));
            assert_eq!(m.range_quiet(lo, hi, mark, since), Some(false), "{effect:?}");
        }
        // A write that names no extent (an attachment or a transfer) never settles.
        let mut target = Mem::default();
        let (mark, since) = marks(&target);
        target.clips.image_write(vk::Image::from_raw(142), 0, 1, false);
        assert_eq!(target.range_quiet(lo, hi, mark, since), Some(false));
        // A superseded claim keeps its own entry: the newer claim's range does not settle it.
        let mut sup = Mem::default();
        let (mark, since) = marks(&sup);
        let first = sup.clips.image_write(image, 0, 1, true);
        let second = sup.clips.image_write(image, 1, 2, true);
        assert!(sup.clips.resolve_image(second, ImageEffect::Range(a, z)));
        assert_eq!(sup.range_quiet(lo, hi, mark, since), Some(false));
        assert!(sup.clips.resolve_image(first, ImageEffect::Range(a, z)));
        assert_eq!(sup.range_quiet(lo, hi, mark, since), Some(true));
        // A claim settles once, and an unknown claim not at all. The refused answer's range is still an event on its bytes.
        assert!(!sup.clips.resolve_image(second + 1, ImageEffect::Range(a, z)));
        assert!(!sup.clips.resolve_image(first, ImageEffect::Range(lo, hi)));
        assert_eq!(sup.range_quiet(lo, hi, mark, since), Some(false));
        // A history that lost entries after the mark refuses; a newer mark is held again.
        let mut lost = Mem::default();
        let (mark, since) = marks(&lost);
        for k in 0..=IMAGE_HISTORY_CAP as u64 {
            let claim = lost.clips.image_write(vk::Image::from_raw(1000 + k), 0, 1, false);
            assert!(lost.clips.resolve_image(claim, ImageEffect::Range(0x10_0000 + 16 * k, 0x10_0004 + 16 * k)));
        }
        assert_eq!(lost.range_quiet(lo, hi, mark, since), Some(false));
        let (mark, since) = marks(&lost);
        assert_eq!(lost.range_quiet(lo, hi, mark, since), Some(true));
    }

    #[test]
    fn live_mem_refuses_a_pending_gpu_write_and_forgets_it_when_done() {
        let mut m = Mem::default();
        let r = GuestRange { base: 0x1000, len: 16 };
        m.note_gpu(r, 0, 4);
        let mut out = [0u8; 16];
        assert_eq!(m.apply(r, &mut out), Err(name::DESC_BLOCK_GPU_WRITTEN));
        assert_eq!(m.writers(0x1008, 0x1010), vec![(0, 4)]);
        // A newer CP word over a dword answers it; the rest of the range stays refused.
        m.note_cp(&[(0x1000, 1), (0x1004, 2), (0x1008, 3), (0x100c, 4)], 0, 4);
        let mut out = [0u8; 16];
        assert_eq!(m.apply(r, &mut out), Ok(()));
        assert_eq!(out[0], 1);
        assert_eq!(out[12], 4);
        // An older CP word does not answer a later GPU write.
        let mut m = Mem::default();
        m.note_cp(&[(0x1000, 1)], 0, 3);
        m.note_gpu(GuestRange { base: 0x1000, len: 4 }, 0, 4);
        assert_eq!(m.apply(GuestRange { base: 0x1000, len: 4 }, &mut [0u8; 4]), Err(name::DESC_BLOCK_GPU_WRITTEN));
        m.prune(&|_| 4);
        assert_eq!(m.pending(), (0, 0));
        assert_eq!(m.apply(GuestRange { base: 0x1000, len: 4 }, &mut [0u8; 4]), Ok(()));
    }

    #[test]
    fn live_pair_source_finishes_only_a_confirmed_timeline_value() {
        let r = Rig::new(true);
        let mut rec = r.queue.rec.lock();
        let range = GuestRange { base: BASE + 0x1000, len: 32 };
        let qa = QueueArena::new(&r.arena, &r.spine, r.slot);
        rec.buffer_use(r.buf(range.base, range.len), Use::Write);
        rec.cmd();
        rec.begin_call();
        let value = rec.submit_pair_source(range).unwrap().unwrap();
        assert_eq!(rec.poll_pair_source(value), Ok(false));
        assert_eq!(rec.finish_pair_source(value + 1), Ok(false));
        assert_eq!(r.fake.pair_waits.load(Ordering::SeqCst), 0);
        assert_eq!(rec.finish_pair_source(value), Ok(false), "timeout cannot publish");
        assert!(qa.gpu_written(range));
        r.fake.pair_signal.store(true, Ordering::SeqCst);
        assert_eq!(rec.finish_pair_source(value), Ok(true));
        assert!(!qa.gpu_written(range));
        assert_eq!(rec.finish_pair_source(value), Ok(true));
        assert_eq!(r.fake.pair_waits.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn live_pair_source_progress_distinguishes_guards_and_waits() {
        let r = Rig::new(true);
        let mut rec = r.queue.rec.lock();
        let range = GuestRange { base: BASE + 0x1000, len: 32 };
        rec.buffer_use(r.buf(range.base, range.len), Use::Write);
        rec.cmd();
        rec.begin_call();
        let value = rec.submit_pair_source(range).unwrap().unwrap();
        assert_eq!(rec.finish_pair_observed(0), Ok((false, "zero_target")));
        assert_eq!(rec.finish_pair_observed(value + 1), Ok((false, "unsubmitted")));
        assert_eq!(r.fake.pair_waits.load(Ordering::SeqCst), 0);
        assert_eq!(rec.finish_pair_observed(value), Ok((false, "pending_after_wait")));
        r.fake.pair_signal.store(true, Ordering::SeqCst);
        assert_eq!(rec.finish_pair_observed(value), Ok((true, "retired_after_wait")));
        assert_eq!(rec.finish_pair_observed(value), Ok((true, "retired")));
        assert_eq!(r.fake.pair_waits.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn live_pair_source_split_requires_publication_and_changes_recording() {
        let r = Rig::new(true);
        let mut rec = r.queue.rec.lock();
        let range = GuestRange { base: BASE + 0x1000, len: 32 };
        let qa = QueueArena::new(&r.arena, &r.spine, r.slot);
        let b = r.buf(range.base, range.len);
        rec.buffer_use(b, Use::Write);
        assert_eq!(rec.submit_pair_source(range), Ok(None), "unconsumed declaration");
        rec.cmd();
        rec.begin_call();
        let recording = rec.recording();
        let epoch = rec.write_epoch();
        assert_eq!(rec.submit_pair_source(GuestRange { base: range.base + 32, ..range }), Ok(None));
        assert_eq!(r.spine.submitted_through(r.slot), 0);
        let value = rec.submit_pair_source(range).unwrap().unwrap();
        assert_eq!(r.spine.submitted_through(r.slot), value);
        assert_eq!(rec.poll_pair_source(value), Ok(false));
        assert!(qa.gpu_written(range));
        r.fake.complete_all();
        assert!(qa.gpu_written(range), "timeline alone cannot authorize a read");
        assert_eq!(rec.poll_pair_source(value), Ok(true));
        assert!(!qa.gpu_written(range));
        assert_ne!(rec.cmd(), vk::CommandBuffer::null());
        assert_eq!(rec.recording(), recording + 1);
        assert_eq!(rec.write_epoch(), epoch);
    }

    #[test]
    fn live_pair_source_poll_leaves_labels_and_other_queues_alone() {
        let r = Rig::new(true);
        let mut rec = r.queue.rec.lock();
        let (other, mut foreign) = second_queue(&r);
        let range = GuestRange { base: BASE + 0x1000, len: 8 };
        let b = r.buf(range.base, range.len);
        foreign.buffer_use(b, Use::Write);
        foreign.cmd();
        assert_eq!(rec.submit_pair_source(range), Ok(None));
        assert_eq!(r.spine.submitted_through(other), 0);
        rec.buffer_use(r.buf(range.base + 32, 8), Use::Write);
        rec.cmd();
        let value = r.spine.release(r.slot, vec![Effect::Label { addr: LABEL, value: 9, wide: false }]).unwrap();
        rec.cmd();
        let next = r.spine.open_value(r.slot);
        assert_eq!(rec.submit_pair_source(GuestRange { base: range.base + 32, ..range }), Ok(Some(value)));
        assert_eq!(r.spine.open_value(r.slot), next, "a later recording must not be flushed");
        assert_eq!(r.spine.submitted_through(r.slot), value);
        r.fake.pair_signal.store(true, Ordering::SeqCst);
        assert_eq!(rec.finish_pair_source(value), Ok(false));
        assert_eq!(rec.finish_pair_observed(value), Ok((false, "effects")));
        assert_eq!(r.fake.pair_waits.load(Ordering::SeqCst), 0, "label blocks reader retirement");
        r.fake.complete_all();
        assert_eq!(rec.poll_pair_source(value), Ok(false));
        assert_eq!(r.host.get(LABEL), 0);
        r.spine.step(std::time::Instant::now());
        assert_eq!(r.host.get(LABEL), 9);
        assert_eq!(rec.poll_pair_source(value), Ok(true));
    }

    #[test]
    fn live_recorder_never_reads_back() {
        let r = Rig::new(true);
        let mut out = [0u8; 4];
        assert_eq!(r.queue.rec.lock().read_back(r.buf(BASE + 0x1000, 4), &mut out), Err(name::LIVE_NO_READ_BACK));
    }

    #[test]
    fn live_recorder_hazard_is_by_guest_address() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        let mut rec = r.queue.rec.lock();
        rec.buffer_use(r.buf(a, 0x100), Use::Write);
        // A second window over the same memory is another buffer handle: the guest range still meets the write.
        assert!(rec.would_barrier(r.buf(a + 0x80, 0x100), Use::Read));
        assert!(!rec.would_barrier(r.buf(a + 0x1000, 0x100), Use::Read));
    }

    pub(in crate::gpu::native_frame) fn fixture_output_receipts() {
        use super::super::resource::{
            Backing, BindingProof, Content, Coverage, ImageId, Region, Resource, Storage, Store, VerifiedWrites,
            WriteClaims, WriteDeclaration,
        };
        let r = Rig::new(true);
        let mut rec = r.queue.rec.lock();
        let cb = rec.cmd();
        let cmd = at(crate::gpu::GFX, 0x40, 2);
        let op = rec.operation(cmd, 0).unwrap();
        let base = BASE + 0x40_0000;
        let color = |base, image, format, aspect| Region {
            resource: Resource::Image {
                id: ImageId { logical: image, incarnation: 1 },
                surface: Surface {
                    base, image: vk::Image::from_raw(image), view: vk::ImageView::from_raw(image),
                    format, extent: vk::Extent3D { width: 1280, height: 720, depth: 1 }, aspect, image_aspect: aspect,
                },
                span: Span { base, lo: 0, hi: 0, first: 0, count: 1 },
            },
            bytes: GuestRange { base, len: 1280 * 720 * 8 },
            rect: None,
            z: None,
            samples: None,
        };
        let first = color(base, 1, vk::Format::R16G16B16A16_SFLOAT, vk::ImageAspectFlags::COLOR);
        let mut second = color(base + 0x100_0000, 2, vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR);
        second.bytes.len = 1280 * 720 * 4;
        let mut depth = color(base + 0x180_0000, 3, vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH);
        depth.bytes.len = 1280 * 720 * 4;
        let range = GuestRange { base: base + 0x200_0000, len: 0x10000 };
        let storage = Region { resource: Resource::Buffer(r.buf(BASE + 0x2000, range.len)), bytes: range, ..first };
        let mark = RangeMark { touched: 1, image: 1, cp: 1, map: crate::mem::MAP_GEN.load(Ordering::Acquire), copies: 1 };
        let backing = |bytes: GuestRange| Backing {
            allocation: 1, storage: Storage::Owned { bytes, offset: bytes.base, lifetime: 1 }, mark, watch: 1,
        };
        let declare = |output, usage, reach| WriteDeclaration { op, output, usage, reach, load: Coverage::None, overwrite: Coverage::Whole };
        let mut outputs = Vec::new();
        for (output, (usage, region)) in [(Use::Color, first), (Use::Color, second), (Use::Depth { write: true }, depth), (Use::Write, storage)]
            .into_iter().enumerate()
        {
            let declaration = declare(output as u32, usage, region);
            let claim = rec.declare(declaration, &BindingProof::Prepared(op)).unwrap();
            assert_eq!(rec.declare(declaration, &BindingProof::Prepared(op)), Ok(claim));
            rec.reserve(claim, cb, &[backing(region.bytes)]).unwrap();
            if matches!(region.resource, Resource::Image { .. }) {
                rec.write_image_stamps(claim, 11 + output as u64, 12 + output as u64).unwrap();
            }
            outputs.push((claim, region));
        }
        let Resource::Image { id, surface, span } = first.resource else { unreachable!() };
        let layer = Region {
            resource: Resource::Image { id, surface, span: Span { first: 1, ..span } },
            bytes: GuestRange { base: first.bytes.base + first.bytes.len, ..first.bytes },
            ..first
        };
        let layer_claim = rec.declare(declare(0, Use::Color, layer), &BindingProof::Prepared(op)).unwrap();
        rec.reserve(layer_claim, cb, &[backing(layer.bytes)]).unwrap();
        outputs.push((layer_claim, layer));
        let clash = rec.declare(declare(4, Use::Color, first), &BindingProof::Prepared(op)).unwrap();
        assert_eq!(rec.reserve(clash, cb, &[backing(first.bytes)]), Err("write_unordered_overlap"));
        rec.cancel(clash).unwrap();
        let mut receipts = Vec::new();
        for (claim, region) in outputs {
            let content = if matches!(region.resource, Resource::Image { .. }) { Content::Native } else { Content::Plain };
            rec.recorded(claim, cb, &[Store { region, overwrite: Coverage::Whole, content, origin: None }], &mut receipts).unwrap();
            assert_eq!(rec.cancel(claim), Err("write_claim_missing"));
        }
        assert_eq!(write_claims::publication_operation(&receipts), Ok(op));
        let checked = VerifiedWrites::check(&mut receipts, |_| panic!("prepared input has no GPU lookup")).unwrap();
        assert_eq!(checked.pieces().len(), 5);
        let handoff = GuestRange { base, len: 0x10000 };
        assert_eq!(checked.pieces()[0].backing().clip(handoff).unwrap(), backing(handoff));
        assert_eq!(checked.pieces()[0].stamps(), (11, Some(12)));
        assert_eq!(checked.pieces()[4].stamps(), (0, None));
        let mut history = Mem::default();
        for (index, (region, write)) in [first, second].into_iter().zip(checked.pieces()).enumerate() {
            let Resource::Image { surface, .. } = region.resource else { unreachable!() };
            let source = ClipSource::Cell { image: surface.image, writer: region.bytes.base, index: 0, view: surface.view };
            let mut binding = clip_binding(source, 0);
            binding.range = region.bytes;
            binding.backing.physical = region.bytes.base;
            binding.backing.len = region.bytes.len;
            let color = history.clips.color_write(surface.image, binding.slot, binding.batch);
            let reservation = history.reserve_clip(binding, Some(color), &|_, _| true).unwrap();
            let (home, layer) = write.stamps();
            assert_eq!(write.store().region, region);
            assert!(history.clips.publish(reservation, write.store().region.bytes, home, ClipProof::Cell { layer: layer.unwrap() }));
            if index == 0 {
                assert!(history.clips.lookup(first.bytes, 11).is_some());
                assert!(history.clips.lookup(second.bytes, 12).is_none(), "HDR cannot answer the RGBA8 reader");
            }
        }
        for (range, home) in [(first.bytes, 11), (second.bytes, 12)] {
            let (ticket, _) = history.clips.lookup(range, home).expect("each attachment must reach its own reader");
            assert_eq!(ticket.binding.range, range);
        }
        assert!(history.clips.lookup(second.bytes, 11).is_none());
        checked.drain().for_each(drop);

        assert_eq!(rec.declare(declare(0, Use::Color, first), &BindingProof::Prepared(op)), Err("write_claim_consumed"));
        let before_split = rec.declare(declare(5, Use::Color, first), &BindingProof::Prepared(op)).unwrap();
        r.spine.flush(r.slot).unwrap();
        let cb = rec.cmd();
        let op = rec.operation(cmd, 0).unwrap();
        let restored = WriteClaims::carry(&mut *rec, before_split, op, &BindingProof::Prepared(op)).unwrap();
        assert_eq!(rec.reserve(before_split, cb, &[backing(first.bytes)]), Err("write_claim_missing"));
        rec.reserve(restored, cb, &[backing(first.bytes)]).unwrap();
        rec.write_image_stamps(restored, 21, 22).unwrap();
        let region = Region { rect: Some((16, 16, 48, 48)), ..first };
        rec.recorded(restored, cb, &[Store { region, overwrite: Coverage::Whole, content: Content::Native, origin: None }], &mut receipts).unwrap();
        assert_eq!(receipts[0].store().region.rect, region.rect);
        assert_eq!(receipts[0].declaration().op, op);

        // A later operation in the same recording gets its own output.
        let next = rec.operation(at(crate::gpu::GFX, 0x44, 3), 0).unwrap();
        let claim = rec.declare(WriteDeclaration { op: next, ..declare(0, Use::Color, first) }, &BindingProof::Prepared(next)).unwrap();
        rec.reserve(claim, cb, &[backing(first.bytes)]).unwrap();
        rec.cancel(claim).unwrap();
    }

    pub(in crate::gpu::native_frame) fn fixture_dispatch_sibling() {
        use super::super::resource::{Backing, BindingProof, Content, Coverage, Region, Resource, Storage, Store, WriteClaims, WriteDeclaration};
        let r = Rig::new(true);
        let mut rec = r.queue.rec.lock();
        let cb = rec.cmd();
        let cmd = at(17, 16, 1);
        let op = rec.operation(cmd, 0).unwrap();
        let binding = BindingProof::Prepared(op);
        let region = |n: u64| {
            let bytes = GuestRange { base: BASE + 0x2000 + 4 * n, len: 4 };
            Region { resource: Resource::Buffer(r.buf(bytes.base, bytes.len)), bytes, rect: None, z: None, samples: None }
        };
        let mark = RangeMark { map: crate::mem::MAP_GEN.load(Ordering::Acquire), touched: 1, image: 1, cp: 1, copies: 1 };
        let reserve = |rec: &mut SpineRecorder, output, reach: Region| {
            let claim = rec.declare(WriteDeclaration { op, output, usage: Use::Write, reach, load: Coverage::None, overwrite: Coverage::Whole }, &binding).unwrap();
            let bytes = reach.bytes;
            let backing = Backing { allocation: 1, storage: Storage::Owned { bytes, offset: bytes.base, lifetime: 1 }, mark, watch: 1 };
            rec.reserve(claim, cb, &[backing]).unwrap();
            claim
        };
        let (first, second) = (region(0), region(1));
        let kept = reserve(&mut rec, 0, first);
        let missing = reserve(&mut rec, 1, second);
        let mut writes = Vec::new();
        rec.recorded(kept, cb, &[Store { region: first, content: Content::Plain, overwrite: Coverage::Whole, origin: None }], &mut writes).unwrap();
        rec.cancel(missing).unwrap();
        assert_eq!(write_claims::publication_operation(&writes), Ok(op));
        let mut delta = Unrun::default();
        rec.protect_unrecorded(cmd, |region| note_unrecorded_sibling(&mut delta, region)).unwrap();
        rec.protect_unrecorded(cmd, |_| panic!("already blocked")).unwrap();
        r.queue.shared.publish(&delta, r.slot, &r.spine).unwrap();
        assert!(!r.arena.words.covers(first.bytes.base, first.bytes.len));
        assert!(r.arena.words.covers(second.bytes.base, second.bytes.len));
        assert_eq!(writes[0].store().region, first);
    }

    #[test]
    fn w7_publication_keeps_independent_outputs_and_rechecks_a_remap() {
        use super::super::{detile::{NativeLayout, SurfaceDesc}, resource::*};
        // This test reads the map generation. A test that maps memory moves it.
        let _state = crate::mem::test_state::MEM_BODY.lock();

        struct DirectWindow;
        impl Windows for DirectWindow {
            fn window(&self, range: GuestRange) -> Result<BufRef, &'static str> { OneWindow.window(range) }
            fn imported_window(&self, range: GuestRange) -> Option<BufRef> { self.window(range).ok() }
            fn guest_of(&self, buffer: vk::Buffer) -> Option<u64> { OneWindow.guest_of(buffer) }
        }

        struct Cpu(AtomicU64);
        impl CpuWriteHistory for Cpu {
            fn generation(&self) -> MappingGeneration { MappingGeneration(self.0.load(Ordering::Acquire)) }
            fn capture(&self, _: GuestRange) -> Result<WriteCursor, &'static str> { Err("fixture_no_capture") }
            fn record(&mut self, _: CpuChange) -> Result<(), &'static str> { unreachable!() }
            fn since(&self, cursor: WriteCursor, _: &mut dyn FnMut(CpuChange) -> Result<(), &'static str>)
                -> Result<WriteCursor, &'static str>
            {
                assert_eq!(cursor.run.mapping(), self.generation());
                Ok(cursor)
            }
        }

        struct Order {
            spine: Arc<Spine>,
            shared: Arc<LiveShared>,
            cpu: Arc<Cpu>,
            remap: AtomicBool,
        }
        impl QueueOrder for Order {
            fn phase(&self, batch: Batch) -> Result<Phase, Stop> { self.spine.phase(batch) }
            fn dependency(&self, writer: Operation, reader: Access) -> Result<Dependency, Stop> {
                assert!(self.shared.images.try_lock().is_some(), "queue check held the image store");
                if self.remap.swap(false, Ordering::AcqRel) {
                    self.cpu.0.fetch_add(1, Ordering::Release);
                }
                self.spine.dependency(writer, reader)
            }
            fn advance(&self, writer: Batch, reader: Access) -> Result<Dependency, Stop> { self.spine.advance(writer, reader) }
            fn pending_word(&self, _: Access, _: GuestRange, _: ReadRefusal) -> Result<Dependency, Stop> { unreachable!() }
        }

        let mut images = super::super::images::NativeImages::new();
        let extent = vk::Extent3D { width: 128, height: 128, depth: 1 };
        let layout = Arc::new(NativeLayout::for_game(&SurfaceDesc {
            sw_mode: 27, format: 56, width: extent.width, height: extent.height, levels: 1, slices: 1, linear_pitch: None,
        }).unwrap());
        let fmt = vk::Format::R8G8B8A8_UNORM;
        let aspect = vk::ImageAspectFlags::COLOR;
        let mut target = |base, handle| {
            let surface = Surface {
                base, extent, aspect, image_aspect: aspect, format: fmt,
                image: vk::Image::from_raw(handle), view: vk::ImageView::from_raw(handle),
            };
            let plane = GuestRange { base, len: layout.slice_size };
            let id = images.resource_history().register(surface.image, None, Arc::new(ImageLayout {
                format: fmt, aspect, extent, layers: 1, samples: 1, stride: layout.slice_size,
                layout: layout.clone(), plane, metadata: Arc::from([]),
            })).unwrap();
            images.bind_resource_view(id, surface).unwrap();
            let span = Span { base, lo: 0, hi: 0, first: 0, count: 1 };
            Region { resource: Resource::Image { id, surface, span }, bytes: plane, rect: None, z: None, samples: None }
        };
        let first = target(BASE + 0x10000, 0x111);
        let second = target(BASE + 0x20000, 0x222);
        let r = Rig::build_over(true, true, Box::new(images), Arc::new(DirectWindow));
        let sh = &r.queue.shared;
        let map = crate::mem::MAP_GEN.load(Ordering::Acquire);
        let cpu = Arc::new(Cpu(AtomicU64::new(map)));
        let order = Arc::new(Order { spine: r.spine.clone(), shared: sh.clone(), cpu: cpu.clone(), remap: AtomicBool::new(false) });
        let queue_order: Arc<dyn QueueOrder + Send + Sync> = order.clone();
        sh.bind_resource_visibility(&queue_order, cpu).unwrap();
        let buffer = |base, len| Region {
            resource: Resource::Buffer(r.buf(base, len)),
            bytes: GuestRange { base, len }, rect: None, z: None, samples: None,
        };
        let counter = buffer(BASE + 0x30000, 4);
        let missing = buffer(counter.bytes.base + 4, 4);
        let backing = |bytes: GuestRange| Backing {
            allocation: 1, watch: 1,
            mark: RangeMark { map, touched: 1, image: 1, cp: 1, copies: 1 },
            storage: Storage::Direct(crate::mem::BackingRun {
                guest: bytes.base, writer_protected: true,
                backing: crate::mem::DirectBacking { physical: bytes.base, len: bytes.len, lifetime: 1, exposure: 0 },
            }),
        };
        let mut rec = r.queue.rec.lock();
        let cb = rec.cmd();
        let occurrence = at(crate::gpu::GFX, 0x400, 1);
        let op = rec.operation(occurrence, 0).unwrap();
        let reserve = |rec: &mut SpineRecorder, op, output, usage, region: Region| {
            let claim = rec.declare(WriteDeclaration {
                op, output, usage, reach: region, load: Coverage::None, overwrite: Coverage::Whole,
            }, &BindingProof::Prepared(op)).unwrap();
            rec.reserve(claim, cb, &[backing(region.bytes)]).unwrap();
            claim
        };
        let mut writes = Vec::new();
        let mut ids = Vec::new();
        sh.words.note(counter.bytes.base, missing.bytes.base + 4, r.spine.next_rseq(), r.slot);
        sh.words.flip();
        let failed = reserve(&mut rec, op, 3, Use::Write, missing);
        for (output, region) in [first, second, counter].into_iter().enumerate() {
            let (usage, content) = if let Resource::Image { surface, .. } = region.resource {
                let claim = reserve(&mut rec, op, output as u32, Use::Color, region);
                rec.recorded_cell(cb, surface, 0, region.bytes, 21 + output as u64, 11 + output as u64);
                rec.recorded(claim, cb, &[Store {
                    region, overwrite: Coverage::Whole, content: Content::Native, origin: None,
                }], &mut writes).unwrap();
                continue;
            } else {
                (Use::Write, Content::Clear(ClearValue::Fill(0)))
            };
            let claim = reserve(&mut rec, op, output as u32, usage, region);
            rec.recorded(claim, cb, &[Store { region, overwrite: Coverage::Whole, content, origin: None }], &mut writes).unwrap();
        }
        rec.cancel(failed).unwrap();
        rec.publish_resource_writes(&mut writes, None, &mut ids).unwrap();
        assert!(writes.is_empty());
        assert_eq!(ids.len(), 3);
        assert!(ids.windows(2).all(|pair| pair[0] != pair[1]));
        assert!(!sh.words.covers(counter.bytes.base, 4));
        assert!(sh.words.covers(missing.bytes.base, 4));
        let reader = Access::Gpu { op: Operation { ordinal: 1, ..op }, usage: Use::Read };
        sh.live_history(&mut |history| {
            for (output, region) in [first, second, counter].into_iter().enumerate() {
                let version = history.revalidate(ids[output], region, backing(region.bytes), reader)?;
                let Producer::Gpu { write, .. } = &version.producer else { panic!("missing receipt") };
                assert_eq!(write.declaration().op, op);
                assert_eq!(write.declaration().output, output as u32);
                if output < 2 {
                    assert_eq!(write.stamps(), (11 + output as u64, Some(21 + output as u64)));
                    let bytes = GuestRange { base: region.bytes.base, len: 64 << 10 };
                    assert_eq!(write.backing().clip(bytes), Ok(backing(bytes)));
                    assert!(write.backing().clip(GuestRange { base: bytes.base - 4, ..bytes }).is_err());
                }
            }
            history.inspect(missing, &[backing(missing.bytes)], reader, &mut |_, evidence| {
                assert!(matches!(evidence, Evidence::Blocked(Blocker::Skipped { why: "write_sibling_unrecorded", .. })));
                Ok(())
            })
        }).unwrap();

        rec.begin_call();
        let next = rec.operation(at(crate::gpu::GFX, 0x404, 2), 0).unwrap();
        let claim = reserve(&mut rec, next, 0, Use::Write, counter);
        rec.recorded(claim, cb, &[Store {
            region: counter, overwrite: Coverage::Whole, content: Content::Clear(ClearValue::Fill(1)), origin: None,
        }], &mut writes).unwrap();
        order.remap.store(true, Ordering::Release);
        assert_eq!(rec.publish_resource_writes(&mut writes, None, &mut ids), Err("cpu_write_mapping_changed"));
        assert_eq!(ids.len(), 3);
        assert_eq!(writes.len(), 1);
    }

    /// Integration B1a, item 1 (H1 report, publish adoption): the recorder's publication hands the spine's pending CP effect check to
    /// `publish_claims_with`, so a partial store over bytes only the CPU wrote publishes (its kept half is the CPU's bytes it was published over) where it used to
    /// refuse `publication_previous_contents_unproven`. Must change nothing: with a CP effect of the queue pending over the old bytes the
    /// publication still refuses, and they stay no Host version.
    #[test]
    fn ba_publication_adoption_runs_live_through_the_recorder() {
        use super::super::resource::*;
        use crate::mem;

        struct DirectWindow;
        impl Windows for DirectWindow {
            fn window(&self, range: GuestRange) -> Result<BufRef, &'static str> { OneWindow.window(range) }
            fn imported_window(&self, range: GuestRange) -> Option<BufRef> { self.window(range).ok() }
            fn guest_of(&self, buffer: vk::Buffer) -> Option<u64> { OneWindow.guest_of(buffer) }
        }

        struct Cpu(u64);
        impl CpuWriteHistory for Cpu {
            fn generation(&self) -> MappingGeneration { MappingGeneration(self.0) }
            fn capture(&self, _: GuestRange) -> Result<WriteCursor, &'static str> { Err("fixture_no_capture") }
            fn record(&mut self, _: CpuChange) -> Result<(), &'static str> { unreachable!() }
            fn since(&self, cursor: WriteCursor, _: &mut dyn FnMut(CpuChange) -> Result<(), &'static str>)
                -> Result<WriteCursor, &'static str>
            {
                assert_eq!(cursor.run.mapping(), self.generation());
                Ok(cursor)
            }
        }

        const UNPROVEN: &str = "publication_previous_contents_unproven";
        // This test reads the map generation. A test that maps memory moves it.
        let _state = mem::test_state::MEM_BODY.lock();
        // One partial store of a buffer whose bytes only the CPU wrote: (the publication's answer, whether the half it did not store reads as
        // the store's own version afterwards: the version covers its whole region, the kept half being the CPU's bytes it was published over). `label`: a CP effect (a RELEASE_MEM label) of the queue is pending over the unwritten half first.
        let publish = |label: bool| -> (Result<(), &'static str>, Vec<bool>) {
            let map = mem::MAP_GEN.load(Ordering::Acquire);
            let cpu = Arc::new(Cpu(map));
            let mut images = super::super::images::NativeImages::new();
            images.bind_resource_cpu_history(cpu.clone());
            let r = Rig::build_over(true, true, Box::new(images), Arc::new(DirectWindow));
            let sh = &r.queue.shared;
            let order: Arc<dyn QueueOrder + Send + Sync> = r.spine.clone();
            sh.bind_resource_visibility(&order, cpu).unwrap();
            let whole = GuestRange { base: BASE + 0x50000, len: 16 };
            let (stored, rest) = (GuestRange { base: whole.base, len: 8 }, GuestRange { base: whole.base + 8, len: 8 });
            let region = |bytes: GuestRange| Region {
                resource: Resource::Buffer(r.buf(bytes.base, bytes.len)), bytes, rect: None, z: None, samples: None,
            };
            let backing = |bytes: GuestRange| Backing {
                allocation: 1, watch: 1,
                mark: RangeMark { map, touched: 1, image: 1, cp: 1, copies: 1 },
                storage: Storage::Direct(mem::BackingRun {
                    guest: bytes.base, writer_protected: true,
                    backing: mem::DirectBacking { physical: bytes.base, len: bytes.len, lifetime: 1, exposure: 0 },
                }),
            };
            if label {
                r.spine.release(r.slot, vec![Effect::Label { addr: rest.base, value: 7, wide: false }]).unwrap();
            }
            let mut rec = r.queue.rec.lock();
            let cb = rec.cmd();
            let op = rec.operation(at(crate::gpu::GFX, 0x500, 1), 0).unwrap();
            let claim = rec.declare(WriteDeclaration {
                op, output: 0, usage: Use::Write, reach: region(whole), load: Coverage::None, overwrite: Coverage::Whole,
            }, &BindingProof::Prepared(op)).unwrap();
            rec.reserve(claim, cb, &[backing(whole)]).unwrap();
            let mut writes = Vec::new();
            rec.recorded(claim, cb, &[Store {
                region: region(whole), overwrite: Coverage::Bytes(stored), content: Content::Plain, origin: None,
            }], &mut writes).unwrap();
            let mut ids = Vec::new();
            let done = rec.publish_resource_writes(&mut writes, None, &mut ids);
            let reader = Access::Gpu { op: Operation { ordinal: 1, ..op }, usage: Use::Read };
            let mut host = Vec::new();
            sh.live_history(&mut |history| {
                history.inspect(region(rest), &[backing(rest)], reader, &mut |_, evidence| {
                    host.push(matches!(evidence, Evidence::Version(version) if matches!(version.producer, Producer::Gpu { .. })));
                    Ok(())
                })
            }).unwrap();
            if done.is_ok() {
                assert_eq!(ids.len(), 1);
            }
            (done, host)
        };
        let (done, host) = publish(false);
        assert_eq!(done, Ok(()), "the old half no GPU write and no pending CP effect speaks for is the CPU's");
        assert_eq!(host, [true], "and the half it kept reads as the store's own version");
        let (done, host) = publish(true);
        assert_eq!(done, Err(UNPROVEN), "a pending CP effect over the old bytes keeps the refusal");
        assert_eq!(host, [false], "and the half it kept has no version");
    }

    /// Integration B1a, item 2: the live store forwards the game's clear registers with a dispatch fill and with a metadata fill, and
    /// the capture is the command's own (None when the game wrote none).
    #[test]
    fn ba_the_live_store_forwards_the_clear_registers_of_a_fill() {
        use super::super::metaclear::ClearRegs;
        let (mut locked, log, r) = rec_locked_with(RecStore::default());
        let arena = super::super::issue::seam::fakes::OneRun { base: 0x1000, bytes: vec![0; 16], save_holes: Vec::new() };
        let (mut rec, mut holes) = (super::super::issue::seam::fakes::NoteRecorder::default(), super::super::issue::seam::fakes::HoleList::default());
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        let regs = ClearRegs { depth_bits: 0.5f32.to_bits(), stencil_clear: Some(7) };
        let range = GuestRange { base: BASE + 0x6000, len: 0x40 };
        locked.dispatch_fill(&mut io, range, 0x1234, None, None, Some(regs));
        locked.meta_filled_with(range, 0x5678, Some(regs));
        locked.meta_filled_with(range, 0x9abc, None);
        let line = |word: u32, regs: Option<ClearRegs>| format!("meta_filled_with {:#x}+{:#x} {word:#x} {regs:?}", range.base, range.len);
        assert_eq!(log.lock().clone(), [line(0x1234, Some(regs)), line(0x5678, Some(regs)), line(0x9abc, None)]);
        drop(r);
    }

    /// Integration B1a, item 3: `ImageStore::texture_booker` is forwarded by the live store (the census asks it of the shared store).
    #[test]
    fn ba_the_live_store_forwards_the_booker_of_a_texture() {
        let (locked, log, _r) = rec_locked_with(RecStore { bookers: vec![(0x7000, 0x42)], ..RecStore::default() });
        assert_eq!(locked.texture_booker(0x7000), Some(0x42));
        assert_eq!(locked.texture_booker(0x7100), None);
        assert_eq!(log.lock().clone(), ["texture_booker 0x7000", "texture_booker 0x7100"]);
    }

    /// Integration B1a, item 3 (live17 H2 part 2): a `texture_dcc` hole of a texture made `ProducerBooked` is linked to its booked writer,
    /// so the chain goes on to the writer's own root and the census counts the hole as derived. Must change nothing: a texture with no
    /// booker recorded, the CP as the booker, a command the ring never booked, and the hole's own command all stay roots under the name.
    #[test]
    fn ba_a_producer_booked_texture_hole_is_derived_from_its_booked_writer() {
        let (writer, other) = (at(1000, 0x10, 9), at(1000, 0x20, 11));
        let (tex, a, b, c, d) = (BASE + 0x9000, BASE + 0x9100, BASE + 0x9200, BASE + 0x9300, BASE + 0x9400);
        let own_d = at(1000, 0x30, 40);
        let bookers = vec![(tex, writer.cmd()), (b, u64::MAX), (c, at(1000, 0x99, 50).cmd()), (d, own_d.cmd())];
        let r = Rig::with_images(true, Box::new(RecStore { bookers, ..RecStore::default() }));
        // The booker is refused for its own reason: the root.
        call(&r, 0, Some(&writer), first(hole::STORE_MISS, 0x10), "dispatch_not_run", true, &[], &[GuestRange { base: BASE + 0x2000, len: 0x80 }]);
        // The texture's hole, raised by another command, names that writer through the store's booker key.
        call(&r, 0, Some(&other), first("texture_dcc", tex), "texture_dcc", true, &[tex], &[]);
        {
            let ring = r.queue.shared.ring.lock();
            let hole_booking = *ring.by_command.get(&(other.queue, other.seq, other.packet)).expect("the hole is booked");
            assert_eq!(hole_booking.writer, Some(Link::Booker { queue: 1000, seq: 9, packet: 0x10 }));
            let walk = ring.walk(&hole_booking);
            assert_eq!(walk.end, End::Root);
            assert_eq!(walk.steps.iter().map(|s| s.name).collect::<Vec<_>>(), ["texture_dcc", hole::STORE_MISS]);
        }
        // The other cases: no link, the walk ends at the hole itself. (`d` twice: the second time the ring holds its own command.)
        for (n, base) in [a, b, c, d, d].into_iter().enumerate() {
            let own = if base == d { own_d } else { at(1000, 0x30, 20 + n as u64) };
            call(&r, 0, Some(&own), first("texture_dcc", base), "texture_dcc", true, &[base], &[]);
            let ring = r.queue.shared.ring.lock();
            let booked = *ring.by_command.get(&(own.queue, own.seq, own.packet)).expect("booked");
            assert_eq!(booked.writer, None, "texture {base:#x} keeps no link");
            assert_eq!(ring.walk(&booked).end, End::Root);
        }
    }

    #[test]
    fn n16bcd_unknown_destination_needs_binding_and_completed_owned_store() {
        use super::super::resource::*;
        use crate::mem::{self, VmaKind};
        use rdna::analysis::{ResKind, Resource as ShaderResource};

        struct DirectWindow;
        impl Windows for DirectWindow {
            fn window(&self, bytes: GuestRange) -> Result<BufRef, &'static str> { OneWindow.window(bytes) }
            fn imported_window(&self, bytes: GuestRange) -> Option<BufRef> { self.window(bytes).ok() }
            fn guest_of(&self, buffer: vk::Buffer) -> Option<u64> { OneWindow.guest_of(buffer) }
        }

        let _state = mem::test_state::MEM_BODY.lock();
        mem::reserve_guest_range().unwrap();
        let base = {
            let mut mem = mem::MEM.lock();
            let base = mem.find_free(BASE + 0x100_0000, mem::PAGE, mem::PAGE, mem::GUEST_END).unwrap();
            mem.map(base, mem::PAGE, VmaKind::Flexible,
                mem::PROT_CPU_READ | mem::PROT_CPU_WRITE | mem::PROT_GPU_READ | mem::PROT_GPU_WRITE,
                0, 0, "n16bcd").unwrap();
            base
        };
        struct Mapping(u64);
        impl Drop for Mapping {
            fn drop(&mut self) { mem::MEM.lock().unmap_range(self.0, self.0 + mem::PAGE); }
        }
        let _mapping = Mapping(base);
        let r = Rig::build_over(true, false, Box::new(super::super::images::NativeImages::new()), Arc::new(DirectWindow));
        let sh = &r.queue.shared;
        let order: Arc<dyn QueueOrder + Send + Sync> = r.spine.clone();
        sh.bind_resource_visibility(&order, Arc::new(super::super::cpu_writes::CpuWrites)).unwrap();
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let arena = QueueArena::new(&r.arena, &r.spine, r.slot);
        let mark = arena.range_mark().unwrap();
        let region = |bytes: GuestRange| Region {
            resource: Resource::Buffer(r.buf(bytes.base, bytes.len)), bytes,
            rect: None, z: None, samples: None,
        };
        let both = region(GuestRange { base, len: 8 });
        let first = region(GuestRange { base, len: 4 });
        let second = region(GuestRange { base: base + 4, len: 4 });
        let neighbor = GuestRange { base: base + 8, len: 4 };
        let backing = super::super::cpu_writes::direct_cpu_clips(both.bytes, mark).unwrap()[0];
        assert!(matches!(backing.storage, Storage::Owned { lifetime, offset: 0, .. } if lifetime == backing.allocation));

        let skipped = at(crate::gpu::GFX, base + 0x100, 1);
        let previous = UnresolvedDestination {
            at: skipped, output: 0, why: "destination_unproven",
            descriptor: Some(Descriptor {
                program: 1, binding: 0, words: None, generation: 1, mark, captured: Arc::from([]),
                source: Arc::new(ShaderResource {
                    kind: ResKind::Global, dwords: Vec::new(), written: true, read: false, formatted: false,
                    atomic: false, table: None, extent: None, proven_extent: Some(8),
                    proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false,
                }),
            }),
            reach: Destination::Unbounded, inputs: Arc::from([]),
        };
        sh.block_destination(previous.clone()).unwrap();
        let mut delta = Unrun { cmd: skipped.seq, ..Unrun::default() };
        {
            let mut book = UnrunBook::live_call(&sh.book, &mut delta);
            book.raise(previous.why);
            book.track_destinations(skipped, 1);
        }
        sh.book_command(&[], &[], &delta, r.slot, &r.spine, Some(&skipped),
            refusal_census::Command::Dispatch(1), None, previous.why, true, None);
        let stamp = sh.look_refusals(base, 4).unknown[r.slot];
        assert_ne!(stamp, 0);
        sh.flip();
        assert_eq!(hooks.wait_for_writers(neighbor.base, 4), Wait::UnknownWriter { rseq: stamp, slot: r.slot });

        let selected = Destination::Exact { region: both, runs: Arc::from([backing]), aliases: Arc::from([]) };
        let mut wrong = previous.clone();
        wrong.descriptor.as_mut().unwrap().generation += 1;
        let visibility = arena.visibility().unwrap();
        assert!(visibility.narrow(&wrong, selected.clone()).is_err());
        assert_eq!(sh.look_refusals(neighbor.base, 4).unknown[r.slot], stamp);
        visibility.narrow(&previous, selected).unwrap();
        assert_eq!(hooks.wait_for_writers(neighbor.base, 4), Wait::NoWriter);
        assert_eq!(hooks.wait_for_writers(base, 4), Wait::UnrunWriter { rseq: stamp, slot: r.slot });
        assert!(UnrunBook::live_call(&sh.book, &mut Unrun::default()).covers(second.bytes));

        let mut rec = r.queue.rec.lock();
        let writer = at(crate::gpu::GFX, base + 0x200, 2);
        let op = crate::gpu::native_frame::issue::seam::Recorder::begin_resource_operation(&mut *rec, writer, 0).unwrap();
        let cb = rec.cmd();
        let claim = rec.declare(WriteDeclaration {
            op, output: 0, usage: Use::TransferDst, reach: first, load: Coverage::None, overwrite: Coverage::Whole,
        }, &BindingProof::Prepared(op)).unwrap();
        rec.reserve(claim, cb, &[backing.clip(first.bytes).unwrap()]).unwrap();
        let Resource::Buffer(dst) = first.resource else { unreachable!() };
        rec.cp_write(dst, &[0x135e]).unwrap();
        let mut writes = Vec::new();
        rec.recorded(claim, cb, &[Store {
            region: first, content: Content::Plain, overwrite: Coverage::Whole, origin: None,
        }], &mut writes).unwrap();
        let mut ids = Vec::new();
        rec.publish_resource_writes(&mut writes, None, &mut ids).unwrap();
        assert_eq!(ids.len(), 1);
        assert_eq!(sh.look_refusals(base, 4).refused, None);
        assert_eq!(sh.look_refusals(base + 4, 4).refused, Some((stamp, r.slot)));
        let providers = r.arena.resource_providers().unwrap();
        let pending = [(r.slot, op.batch.value)];
        assert!(providers.cpu_read(&r.arena, first.bytes, std::time::Instant::now(), &pending).is_err());
        assert_eq!(r.host.get(base), 0);
        drop(rec);
        submit_and_complete(&r);
        assert_eq!(providers.cpu_read(&r.arena, first.bytes, std::time::Instant::now(), &pending), Ok(()));
        assert_eq!(r.host.get(base), 0x135e);
        assert!(providers.cpu_read(&r.arena, second.bytes, std::time::Instant::now(), &[]).is_err());

        mem::MEM.lock().map(base, mem::PAGE, VmaKind::Flexible,
            mem::PROT_CPU_READ | mem::PROT_CPU_WRITE, 0, 0, "n16bcd replacement").unwrap();
        assert!(providers.cpu_read(&r.arena, first.bytes, std::time::Instant::now(), &pending).is_err());
    }

    // ---- U1: command-processor data writes publish versions in the resource history ----

    /// One window over the game's memory, handed out as an import of that memory (a direct backing, as the live engine has).
    struct CpWindow;

    impl Windows for CpWindow {
        fn window(&self, bytes: GuestRange) -> Result<BufRef, &'static str> { OneWindow.window(bytes) }
        fn imported_window(&self, bytes: GuestRange) -> Option<BufRef> { self.window(bytes).ok() }
        fn guest_of(&self, buffer: vk::Buffer) -> Option<u64> { OneWindow.guest_of(buffer) }
    }

    /// One mapped page of the game's memory for the length of a test.
    struct CpPage(u64);

    impl CpPage {
        fn map() -> CpPage {
            use crate::mem::{self, VmaKind};
            mem::reserve_guest_range().unwrap();
            let mut mem = mem::MEM.lock();
            let base = mem.find_free(BASE + 0x100_0000, mem::PAGE, mem::PAGE, mem::GUEST_END).unwrap();
            mem.map(base, mem::PAGE, VmaKind::Flexible,
                mem::PROT_CPU_READ | mem::PROT_CPU_WRITE | mem::PROT_GPU_READ | mem::PROT_GPU_WRITE, 0, 0, "u1 cp page").unwrap();
            CpPage(base)
        }
    }

    impl Drop for CpPage {
        fn drop(&mut self) {
            crate::mem::MEM.lock().unmap_range(self.0, self.0 + crate::mem::PAGE);
        }
    }

    /// A live queue with the resource history on, over a mapped page, that has run a command at `seq` 1.
    fn cp_rig() -> Rig {
        let r = Rig::build_over(true, false, Box::new(super::super::images::NativeImages::new()), Arc::new(CpWindow));
        let order: Arc<dyn super::super::resource::QueueOrder + Send + Sync> = r.spine.clone();
        r.queue.shared.bind_resource_visibility(&order, Arc::new(super::super::cpu_writes::CpuWrites)).unwrap();
        r
    }

    /// What a dispatch reading `bytes` at command `seq` finds: `Ok(the producers of each piece)` or the refusal (`resolve::pin_buffer_input`,
    /// the call the dispatch makes for each buffer clip it reads).
    fn cp_read(r: &Rig, seq: u64, bytes: GuestRange) -> Result<Vec<At>, &'static str> {
        use super::super::resource::*;
        let consumer = {
            let mut rec = r.queue.rec.lock();
            rec.begin_call();
            let _ = rec.cmd();
            rec.operation(at(crate::gpu::GFX, BASE + 0x7000, seq), 0).unwrap()
        };
        let arena = QueueArena::new(&r.arena, &r.spine, r.slot);
        let images = LockedImages::new(r.queue.shared.clone(), r.slot);
        super::super::resolve::pin_buffer_input(&arena, &images, consumer, bytes, r.buf(bytes.base, bytes.len))?;
        let region = Region { resource: Resource::Buffer(r.buf(bytes.base, bytes.len)), bytes, rect: None, z: None, samples: None };
        let runs = super::super::resolve::resident_runs(&arena, &images, region)?;
        let mut writers = Vec::new();
        r.queue.shared.live_history(&mut |history| {
            history.inspect(region, &runs, Access::Gpu { op: consumer, usage: Use::Read }, &mut |_, evidence| {
                if let Evidence::Version(version) = evidence
                    && let Producer::Gpu { write, .. } = &version.producer
                {
                    writers.push(write.declaration().op.at);
                }
                Ok(())
            })
        })?;
        writers.dedup();
        Ok(writers)
    }

    #[test]
    fn u1_a_cp_word_is_a_version_a_dispatch_pins() {
        let _state = crate::mem::test_state::MEM_BODY.lock();
        let page = CpPage::map();
        let r = cp_rig();
        let (word, neighbour) = (GuestRange { base: page.0 + 0x40, len: 4 }, GuestRange { base: page.0 + 0x44, len: 4 });
        // The packets of the queue: a CP write at seq 2, and a second at seq 3 (the dispatch that reads is at seq 9).
        let (first_at, second_at) = (at(crate::gpu::GFX, page.0 + 0x100, 2), at(crate::gpu::GFX, page.0 + 0x108, 3));
        // No command wrote the word: its bytes are the game's own CPU-side bytes, read as a Host version with no GPU writer (H1), and the word
        // beside it stays so after a CP write of the first.
        assert_eq!(cp_read(&r, 9, word), Err("read_before_write"));
        *CP_LAST.lock() = None;
        let Ok(words) = r.queue.stream_words(first_at, &[(word.base, 0x135e)], None) else { panic!("the queue stopped") };
        assert_eq!(words.recorded, 1);
        assert!(words.refused.is_none());
        // (a) A dispatch that reads the word pins the CP write's version, which sits after the command before it and before the one after.
        assert_eq!(cp_read(&r, 9, word), Ok(vec![first_at]));
        // (b) A word no command wrote reads as Host bytes, alone or with the written one (which still names its CP writer). A word under a refused
        // writer's blocker still refuses: `u1_a_cp_write_retires_a_refused_writers_blocker_only_over_its_bytes`.
        assert_eq!(cp_read(&r, 9, neighbour), Err("read_before_write"));
        assert_eq!(cp_read(&r, 9, GuestRange { base: word.base, len: 8 }), Err("read_before_write"));
        // A second CP write of the word in the same gap replaces the first (ordered after it); a RELEASE_MEM-like run of two words too.
        let Ok(_) = r.queue.stream_words(second_at, &[(word.base, 7), (neighbour.base, 8)], None) else { panic!("the queue stopped") };
        assert_eq!(*CP_LAST.lock(), None, "a CP write could not be published");
        assert_eq!(cp_read(&r, 9, GuestRange { base: word.base, len: 8 }), Ok(vec![second_at]));
    }

    #[test]
    fn u1_a_cp_write_retires_a_refused_writers_blocker_only_over_its_bytes() {
        use super::super::resource::*;
        let _state = crate::mem::test_state::MEM_BODY.lock();
        let page = CpPage::map();
        let r = cp_rig();
        let (both, first, second) = (GuestRange { base: page.0 + 0x80, len: 8 },
            GuestRange { base: page.0 + 0x80, len: 4 }, GuestRange { base: page.0 + 0x84, len: 4 });
        let refused = at(crate::gpu::GFX, page.0 + 0x200, 3);
        let (first_write, second_write) = (At { seq: 4, ..refused }, At { seq: 5, ..refused });
        let arena = QueueArena::new(&r.arena, &r.spine, r.slot);
        let backing = super::super::cpu_writes::direct_cpu_clips(both, arena.range_mark().unwrap()).unwrap()[0];
        let region = Region { resource: Resource::Buffer(r.buf(both.base, both.len)), bytes: both, rect: None, z: None, samples: None };
        r.queue.shared.live_history(&mut |history| {
            history.block(Blocker::Skipped { at: refused, region, backing: Some(backing), why: "dispatch_unproven" })
        }).unwrap();
        // (c) The refused writer's bytes are refused, by its name, until a CP write covers them.
        let refusal = cp_read(&r, 9, first).unwrap_err();
        assert_ne!(refusal, "read_before_write");
        assert_eq!(cp_read(&r, 9, second), Err(refusal));
        let Ok(_) = r.queue.stream_words(first_write, &[(first.base, 5)], None) else { panic!("the queue stopped") };
        assert_eq!(cp_read(&r, 9, first), Ok(vec![first_write]));
        assert_eq!(cp_read(&r, 9, second), Err(refusal));
        assert_eq!(cp_read(&r, 9, both), Err(refusal));
        // The rest of the bytes are released by their own write.
        let Ok(_) = r.queue.stream_words(second_write, &[(second.base, 6)], None) else { panic!("the queue stopped") };
        assert_eq!(cp_read(&r, 9, both), Ok(vec![first_write, second_write]));
    }

    #[test]
    fn u1_cp_fills_and_copies_publish_what_they_wrote() {
        let _state = crate::mem::test_state::MEM_BODY.lock();
        let page = CpPage::map();
        let r = cp_rig();
        let (filled, copied, unwritten) = (GuestRange { base: page.0 + 0x100, len: 16 },
            GuestRange { base: page.0 + 0x200, len: 16 }, GuestRange { base: page.0 + 0x300, len: 16 });
        let (fill_at, copy_at, last_at) = (at(crate::gpu::GFX, page.0 + 0x100, 2), at(crate::gpu::GFX, page.0 + 0x104, 3), at(crate::gpu::GFX, page.0 + 0x108, 4));
        *CP_LAST.lock() = None;
        assert_eq!(r.queue.fill(fill_at, filled.base, 0xabcd, filled.len).map_err(|_| ()), Ok(()));
        assert_eq!(cp_read(&r, 9, filled), Ok(vec![fill_at]));
        // A copy of what a CP fill wrote is a version of its own; a copy of what nothing wrote carries (G487): it publishes the game's bytes as they are, counted unproven.
        assert_eq!(r.queue.copy(copy_at, copied.base, filled.base, 16).map_err(|_| ()), Ok(()));
        assert_eq!(cp_read(&r, 9, copied), Ok(vec![copy_at]));
        assert_eq!(r.queue.copy(last_at, copied.base, unwritten.base, 16).map_err(|_| ()), Ok(()));
        assert_eq!(*CP_LAST.lock(), None, "a CP write could not be published");
        // G487: a copy of bytes nothing wrote runs on the game's memory as it is and is counted unproven; its destination is its version.
        assert_eq!(cp_read(&r, 9, copied), Ok(vec![last_at]));
    }

    #[test]
    fn w7_lifetime_receipt_orders_before_the_command() {
        use super::super::resource::*;
        let r = Rig::with_images(true, Box::new(super::super::images::NativeImages::new()));
        let order: Arc<dyn QueueOrder + Send + Sync> = r.spine.clone();
        let sh = &r.queue.shared;
        sh.bind_resource_visibility(&order, Arc::new(super::super::cpu_writes::CpuWrites)).unwrap();
        let mut rec = r.queue.rec.lock();
        let at = at(crate::gpu::GFX, 0x460, 1);
        let ordinal = rec.begin_texture_lifetime(at).unwrap();
        rec.finish_texture_lifetime(true).unwrap();
        assert_eq!(rec.begin_texture_lifetime(at), Ok(ordinal));
        let cb = rec.cmd();
        let op = rec.operation(at, ordinal).unwrap();
        let bytes = GuestRange { base: BASE + 0x5000, len: 4 };
        let region = Region {
            resource: Resource::Buffer(r.buf(bytes.base, bytes.len)), bytes, rect: None, z: None, samples: None,
        };
        let mark = RangeMark { map: crate::mem::MAP_GEN.load(Ordering::Acquire), touched: 1, image: 1, cp: 1, copies: 1 };
        let backing = Backing { allocation: 1, storage: Storage::Owned { bytes, offset: bytes.base, lifetime: 1 }, mark, watch: 1 };
        let claim = rec.declare(WriteDeclaration {
            op, output: 0, usage: Use::TransferDst, reach: region, load: Coverage::None, overwrite: Coverage::Whole,
        }, &BindingProof::Prepared(op)).unwrap();
        rec.reserve(claim, cb, &[backing]).unwrap();
        let mut writes = Vec::new();
        rec.recorded(claim, cb, &[Store {
            region, overwrite: Coverage::Whole, content: Content::Clear(ClearValue::Fill(0)), origin: None,
        }], &mut writes).unwrap();
        let mut verified = Some(VerifiedWrites::check(&mut writes, |_| unreachable!()).unwrap());
        let mut ids = Vec::new();
        sh.live_history(&mut |history| history.publish(verified.take().unwrap(), &[], &mut ids)).unwrap();
        rec.finish_texture_lifetime(true).unwrap();
        let consumer = rec.operation(at, 0).unwrap();
        assert_eq!(rec.operation(at, consumer.ordinal), Ok(consumer));
        let access = Access::Gpu { op: consumer, usage: Use::Read };
        assert_eq!(r.spine.dependency(op, access), Ok(Dependency::Ready));
        rec.protect_unrecorded(at, |_| unreachable!()).unwrap();
        sh.live_history(&mut |history| history.revalidate(ids[0], region, backing, access).map(|_| ())).unwrap();
    }

    fn submit_and_complete(r: &Rig) {
        let target = r.spine.flush(r.slot).unwrap();
        assert_ne!(target, 0);
        r.fake.complete_all();
        r.spine.step(std::time::Instant::now());
        assert!(r.spine.done_value(r.slot) >= target);
    }

    pub(in crate::gpu::native_frame) fn fixture_cross_flip_protection() {
        let r = Rig::new(true);
        let sh = &r.queue.shared;
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let a = BASE + 0x1000;
        // Rotate three actual destinations. A stale note on the next
        // allocation survives an unrelated replacement and its flip.
        let other = r.spine.attach(17, "other").unwrap();
        let history = [a + 0x100, a + 0x200, a + 0x300];
        for (picture, output) in history.into_iter().enumerate() {
            let bytes = GuestRange { base: output, len: 8 };
            sh.note_unrecorded(bytes, other, &r.spine, "history_incomplete_other_queue");
            let original = sh.words.look(output, 8).refused.unwrap();
            sh.note_unrecorded(bytes, r.slot, &r.spine, "history_incomplete");
            let value = picture as u32 + 1;
            assert_eq!(r.queue.stream_words(cp_at(), &[(output, value), (output + 4, value)], None).unwrap().recorded, 2);
            submit_and_complete(&r);
            sh.flip();
            assert_eq!(sh.words.look(output, 8).refused, Some(original));
            sh.words.forget(&[(output, output + 8)]);
            assert!(matches!(hooks.wait_for_writers(output, 8), Wait::Done | Wait::NoWriter));
            assert_eq!(r.host.get(output), picture as u32 + 1);
            if picture > 0 {
                assert_eq!(r.host.get(history[picture - 1]), picture as u32);
            }
        }
        let stamp = note_over(&r, a, "known_output_missing");
        let blocked = Wait::UnrunWriter { rseq: stamp, slot: r.slot };
        sh.flip();
        sh.flip();
        assert_eq!(hooks.wait_for_writers(a, 0x80), blocked);
        r.queue.rec.lock().cp_fill(r.buf(a, 0x40), 0).unwrap();
        sh.cut_fresh();
        submit_and_complete(&r);
        assert_eq!(hooks.wait_for_writers(a, 0x80), blocked, "partial replacement protects the tail");
        r.queue.rec.lock().cp_fill(r.buf(a + 0x40, 0x40), 0).unwrap();
        sh.cut_fresh();
        submit_and_complete(&r);
        assert!(matches!(hooks.wait_for_writers(a, 0x80), Wait::Done | Wait::NoWriter));

        let range = GuestRange { base: a, len: 0x80 };
        sh.note_unrecorded(range, other, &r.spine, "unordered_writer");
        let stamp = sh.words.look(a, range.len).refused.unwrap().0;
        r.queue.rec.lock().cp_fill(r.buf(a, range.len), 0).unwrap();
        sh.cut_fresh();
        submit_and_complete(&r);
        assert_eq!(sh.words.look(a, range.len).refused, Some((stamp, other)));
        assert_eq!(hooks.wait_for_writers(a, range.len), Wait::UnrunWriter { rseq: stamp, slot: other });
        sh.words.forget(&[(a, a + range.len)]);

        let mut delta = Unrun::default();
        delta.raise("unknown_extent");
        let unbounded = sh.publish(&delta, r.slot, &r.spine).unwrap().stamp;
        let unknown = Wait::UnknownWriter { rseq: unbounded, slot: r.slot };
        sh.flip();
        sh.flip();
        assert_eq!(hooks.wait_for_writers(a, 0x80), unknown);
        let unrelated = GuestRange { base: a + 0x1000, len: 0x80 };
        assert!(UnrunBook::live_call(&sh.book, &mut Unrun::default()).covers(unrelated));
        assert_eq!(hooks.wait_for_writers(unrelated.base, unrelated.len), unknown);
        let mut device = Unrun::default();
        device.device_ranged("desc_gpu_written_store");
        let unresolved = sh.publish(&device, r.slot, &r.spine).unwrap();
        assert_eq!(unresolved.cause, Some("desc_gpu_written_store"));
        sh.flip();
        assert_eq!(hooks.wait_for_writers(a, 0x80), Wait::UnknownWriter { rseq: unresolved.stamp, slot: r.slot });
    }

    pub(in crate::gpu::native_frame) fn fixture_completed_cpu_output() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let a = BASE + 0x1000;
        let missing = note_over(&r, a + 4, "output_never_produced");
        r.queue.rec.lock().buffer_use(r.buf(a, 4), Use::Write);
        r.spine.release(r.slot, vec![Effect::Label { addr: a, value: 0xcafef00d, wide: false }]).unwrap();
        assert_eq!(r.host.get(a), 0, "the effect has not completed");
        assert_eq!(hooks.wait_for_writers(a, 4), Wait::TimedOut);
        submit_and_complete(&r);
        assert!(matches!(hooks.wait_for_writers(a, 4), Wait::Done | Wait::NoWriter));
        assert_eq!(r.host.get(a), 0xcafef00d);
        assert_eq!(r.queue.stream_words(cp_at(), &[(a + 0x100, 0x11112222)], None).unwrap().recorded, 1);
        submit_and_complete(&r);
        assert_eq!(r.host.get(a), 0xcafef00d);
        assert_eq!(r.host.get(a + 0x100), 0x11112222);
        assert_eq!(hooks.wait_for_writers(a + 4, 4), Wait::UnrunWriter { rseq: missing, slot: r.slot });
    }

    pub(in crate::gpu::native_frame) fn fixture_cpu_writer_attribution() {
        use super::super::resource::*;
        struct DirectWindow;
        impl Windows for DirectWindow {
            fn window(&self, range: GuestRange) -> Result<BufRef, &'static str> { OneWindow.window(range) }
            fn imported_window(&self, range: GuestRange) -> Option<BufRef> { self.window(range).ok() }
            fn guest_of(&self, buffer: vk::Buffer) -> Option<u64> { OneWindow.guest_of(buffer) }
        }
        struct Order<'a> { spine: &'a Spine, writer: Operation }
        impl QueueOrder for Order<'_> {
            fn phase(&self, batch: Batch) -> Result<Phase, Stop> {
                assert_eq!(batch, self.writer.batch);
                let Timeline::Queue(slot) = batch.timeline else { unreachable!() };
                Ok(if self.spine.done_value(slot) >= batch.value { Phase::Completed } else { Phase::Submitted })
            }
            fn dependency(&self, writer: Operation, reader: Access) -> Result<Dependency, Stop> {
                assert_eq!(reader, Access::CpuRead { slot: None });
                assert_eq!(writer, self.writer);
                Ok(Dependency::Ready)
            }
            fn advance(&self, _: Batch, _: Access) -> Result<Dependency, Stop> { unreachable!() }
            fn pending_word(&self, _: Access, _: GuestRange, _: ReadRefusal) -> Result<Dependency, Stop> { unreachable!() }
        }
        let r = Rig::build_over(true, false, Box::new(NoImages), Arc::new(DirectWindow));
        let mut rec = r.queue.rec.lock();
        let bytes = GuestRange { base: BASE + 0x500, len: 4 };
        let destination = r.buf(bytes.base, bytes.len);
        let cb = rec.cmd();
        let op = rec.operation(at(crate::gpu::GFX, 32, 1), 0).unwrap();
        let region = Region { resource: Resource::Buffer(destination), bytes, rect: None, z: None, samples: None };
        let declaration = WriteDeclaration { op, output: 0, usage: Use::Write, reach: region, load: Coverage::None, overwrite: Coverage::Whole };
        let backing = Backing {
            allocation: 1, watch: 1,
            mark: RangeMark { map: crate::mem::MAP_GEN.load(Ordering::Acquire), touched: 1, image: 1, cp: 1, copies: 1 },
            storage: Storage::Direct(crate::mem::BackingRun {
                guest: bytes.base, writer_protected: false,
                backing: crate::mem::DirectBacking { physical: 0, len: bytes.len, lifetime: 1, exposure: 0 },
            }),
        };
        let claim = rec.declare(declaration, &BindingProof::Prepared(op)).unwrap();
        rec.reserve(claim, cb, &[backing]).unwrap();
        rec.cp_write(destination, &[0xabcddcba]).unwrap();
        let mut writes = Vec::new();
        rec.recorded(claim, cb, &[Store { region, overwrite: Coverage::Whole, content: Content::Plain, origin: None }], &mut writes).unwrap();
        let write = writes.pop().unwrap();
        assert_eq!(write.host_destination(), Some(bytes));
        rec.begin_call();
        drop(rec);
        let order = Order { spine: &r.spine, writer: op };
        assert_eq!(wait_cpu_output(&order, op, std::time::Instant::now()), Err("resource_cpu_dependency_pending"));
        assert_eq!(r.host.get(bytes.base), 0);
        submit_and_complete(&r);
        assert_eq!(r.queue.stream_words(cp_at(), &[(bytes.base + 4, 0x10101010)], None).unwrap().recorded, 1);
        submit_and_complete(&r);
        assert_eq!(wait_cpu_output(&order, write.declaration().op, std::time::Instant::now()), Ok(()));
        assert_eq!(write.store().region, region);
        assert_eq!(r.host.get(bytes.base), 0xabcddcba);
        assert_eq!(r.host.get(bytes.base + 4), 0x10101010);
    }

    // ---- the ring, and the hooks ----

    #[test]
    fn live_ring_wraps_only_after_the_queue_is_done() {
        let fake = Arc::new(Fake::default());
        let host = Arc::new(SparseHost::new());
        let spine = Spine::new(fake.clone(), host, quick());
        let slot = spine.attach(crate::gpu::GFX, "gfx").unwrap();
        let resets = Arc::new(AtomicU64::new(0));
        let mut g = LiveGpu::new(Box::new(FakeRing { used: 256, cap: 256, resets: resets.clone() }), spine.clone(), slot);
        assert_eq!(g.reserve(0), Ok(()), "a block that fits needs no wait");
        // The open batch holds a command buffer a dispatch recorded: the wrap submits it and waits for it.
        spine.open_cmd(slot).unwrap();
        // No completion: the wait gives up with the ring's own name and the ring is not reset.
        assert_eq!(g.reserve(256), Err(refusal::SGPR_RING_FULL));
        assert_eq!(resets.load(Ordering::SeqCst), 0);
        // With the device completing, the wrap goes ahead after the wait.
        spine.open_cmd(slot).unwrap();
        let _pump = Pump::start(&fake, &spine);
        assert_eq!(g.reserve(256), Ok(()));
        assert_eq!(resets.load(Ordering::SeqCst), 1);
        assert!(spine.done_value(slot) >= 1, "the reset came after the earlier batch was done");
    }

    /// n20cs item 2: the live lane gives an upload of the CPU's bytes the gate of its own slot (a CP effect pending over the bytes is the
    /// spine's answer for this slot) and the ring of the lane under it; a lane with no ring never runs an upload.
    #[test]
    fn n20cs_the_live_lane_gives_the_upload_the_spines_gate_and_forwards_the_ring() {
        let fake = Arc::new(Fake::default());
        let spine = Spine::new(fake.clone(), Arc::new(SparseHost::new()), quick());
        let slot = spine.attach(crate::gpu::GFX, "gfx").unwrap();
        let mut g = LiveGpu::new(Box::new(FakeRing { used: 0, cap: 256, resets: Arc::new(AtomicU64::new(0)) }), spine.clone(), slot);
        let gate = g.upload_gate().expect("a live lane can say what its queue holds");
        for (start, end) in [(BASE, BASE + 4), (BASE + 0x1000, BASE + 0x2000), (0, u64::MAX)] {
            assert_eq!((gate.cp_pending)(start, end), spine.gpu_read_hits_cp_effect(slot, start, end), "{start:#x}..{end:#x}");
            assert!(!(gate.cp_pending)(start, end), "nothing pending");
        }
        // The ring is the lane's own: this stand-in has none, so no upload runs and the read keeps its refusal.
        assert!(g.staging_ring().is_none());
        assert!(!g.upload_scope(vk::CommandBuffer::null(), &mut |_| panic!("no ring: the closure must not run")));
    }

    #[test]
    fn live_hook_waits_for_the_native_writer() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let a = BASE + 0x1000;
        assert_eq!(hooks.wait_for_writers(a, 0x40), Wait::NoWriter);
        // A recorded write nobody completes: the hook gives up after the stall, by name.
        r.queue.rec.lock().buffer_use(r.buf(a, 0x80), Use::Write);
        assert_eq!(hooks.wait_for_writers(a, 0x40), Wait::TimedOut);
        // An unrelated range has no writer.
        assert_eq!(hooks.wait_for_writers(a + 0x1000, 0x40), Wait::NoWriter);
        // The device completes it: the hook sees it done once the queue submitted what it held.
        let _pump = Pump::start(&r.fake, &r.spine);
        r.spine.end_submission(r.slot, 1, true).unwrap();
        assert_eq!(hooks.wait_for_writers(a, 0x40), Wait::Done);
        assert_eq!(hooks.wait_for_writers(a, 0x40), Wait::NoWriter, "a finished writer is dropped from the table");
        assert!(hooks.row().contains("readback_wait_timeout=1"));
    }


    // ---- the rule for a CPU read of GPU output (live round 12): catch up, wait, then refuse what no native write answers ----

    /// A queue's slot with a note over `[a, a + 0x80)` made by a refused CP operation named `why`; the note's record sequence.
    fn note_over(r: &Rig, a: u64, why: &'static str) -> u64 {
        r.queue.shared.note_unrecorded(GuestRange { base: a, len: 0x80 }, r.slot, &r.spine, why);
        r.arena.words.look(a, 4).refused.expect("noted").0
    }

    #[test]
    fn live_hook_a_note_no_later_native_write_cut_is_an_unrun_writer_and_the_stop_names_it() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let a = BASE + 0x1000;
        let rseq = note_over(&r, a, "live_cp_not_recorded");
        let w = hooks.wait_for_writers(a, 0x40);
        assert_eq!(w, Wait::UnrunWriter { rseq, slot: r.slot });
        assert_eq!(w.stop_name(), Some("cpu_read_of_unrun_output"));
        let line = stop_line(0xa1f560, a, 0x40, &w, &r.queue.shared.ring.lock(), 17);
        assert!(line.starts_with("NFRAME LIVE STOP cpu_read_of_unrun_output site eboot+0xa1f560 range 0x400001000+0x40 detail none writer slot0"), "{line}");
        assert!(line.contains("refusal live_cp_not_recorded") && line.ends_with("flip 17"), "{line}");
        // The read does not see it as a pass: a second look says the same (nothing consumed the note).
        assert_eq!(hooks.wait_for_writers(a + 0x20, 4), Wait::UnrunWriter { rseq, slot: r.slot });
        assert!(hooks.row().contains("cpu_read_of_unrun_output=2"), "{}", hooks.row());
    }

    #[test]
    fn live_hook_a_later_native_write_over_the_note_answers_it() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let a = BASE + 0x1000;
        let _rseq = note_over(&r, a, "live_cp_not_recorded");
        // A native write of the first half only: the second half is still unrun output.
        r.queue.rec.lock().cp_fill(r.buf(a, 0x40), 0).unwrap();
        r.queue.shared.cut_fresh();
        let _pump = Pump::start(&r.fake, &r.spine);
        r.spine.end_submission(r.slot, 1, true).unwrap();
        assert!(matches!(hooks.wait_for_writers(a + 0x40, 0x40), Wait::UnrunWriter { .. }), "the bytes past the write are still noted");
        // The writer is done, the read of its bytes is answered (Done: it waited, or NoWriter: it had finished).
        let w = hooks.wait_for_writers(a, 0x40);
        assert!(matches!(w, Wait::Done | Wait::NoWriter), "{w:?}");
        assert!(!r.arena.words.covers(a, 0x40), "the note over the written half is gone");
        assert!(r.arena.words.covers(a + 0x40, 0x40));
        // A write over the rest, recorded through a consumer's own feed (the stamp of the call): cut too.
        r.queue.rec.lock().cp_fill(r.buf(a + 0x40, 0x40), 0).unwrap();
        r.queue.shared.publish(&Unrun::default(), r.slot, &r.spine);
        assert!(!r.arena.words.covers(a, 0x80));
        r.spine.end_submission(r.slot, 1, true).unwrap();
        assert!(matches!(hooks.wait_for_writers(a, 0x80), Wait::Done | Wait::NoWriter));
    }

    #[test]
    fn live_hook_a_note_newer_than_the_native_write_stays() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let a = BASE + 0x1000;
        // The native write first, then a refused command over the same bytes: the newest writer is the refused one.
        r.queue.rec.lock().cp_fill(r.buf(a, 0x80), 0).unwrap();
        let rseq = note_over(&r, a, "live_cp_not_recorded");
        let _pump = Pump::start(&r.fake, &r.spine);
        r.spine.end_submission(r.slot, 1, true).unwrap();
        assert_eq!(hooks.wait_for_writers(a, 0x40), Wait::UnrunWriter { rseq, slot: r.slot });
    }

    #[test]
    fn live_hook_a_range_never_written_is_no_writer_whatever_the_book_holds() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let a = BASE + 0x1000;
        note_over(&r, a, "live_cp_not_recorded");
        // Beside the note, before it, past it, and far away: nothing noted, nothing written.
        for probe in [a + 0x80, a - 0x40, a + 0x4000] {
            assert_eq!(hooks.wait_for_writers(probe, 0x40), Wait::NoWriter, "{probe:#x}");
        }
        // The empty book: also NoWriter, by the two-load path.
        let r2 = Rig::new(true);
        let h2 = Hooks::new(r2.spine.clone(), r2.arena.clone());
        assert!(r2.arena.words.quiet());
        assert_eq!(h2.wait_for_writers(a, 0x40), Wait::NoWriter);
        assert_eq!(h2.slow.load(Ordering::Relaxed), 0, "an empty book and no writer take no slow path");
    }

    // ---- owner G487: a command whose input has no proof runs, and is counted by reason and root ----

    #[test]
    fn unproven_a_tainted_call_that_ran_books_no_ring_entry_and_counts_one_command() {
        let r = Rig::new(true);
        let sh = &r.queue.shared;
        let reader = at(64, 0x10, 5);
        let root = at(64, 0x08, 2).cmd();
        let mut d = Unrun { cmd: reader.seq, ..Unrun::default() };
        d.taint.note("unrun_writer_read", 0x4000, &[root]);
        d.taint.note("read_before_write", 0x5000, &[]);
        assert!(d.taint.finish(reader.cmd()));
        let reasons = unproven_reasons(&d);
        assert_eq!(reasons.len(), 2, "{reasons:?}");
        // The call ran (`skipped` false): it books as a clean one. No hole, no refused entry, no unknown writer.
        sh.book_command(&[], &[], &d, r.slot, &r.spine, Some(&reader), refusal_census::Command::Dispatch(7), None, "clean", false, None);
        assert_eq!(sh.ring.lock().sizes().0, 0, "a call that ran leaves no refused entry");
        assert!(r.arena.words.quiet(), "a call that ran notes no unrun write");
        // The count: one command, each reason once, by kind.
        let mut book = refusal_census::UnprovenBook::default();
        book.note(false, reader, refusal_census::Command::Dispatch(7), &reasons, None);
        let row = book.row().expect("a row");
        assert!(row.starts_with("NFRAME LIVE unproven total=1 draws=0 dispatches=1 cp=0 cpu_read=0 "), "{row}");
        assert!(row.contains("unrun_writer_read=1") && row.contains("read_before_write=1"), "{row}");
    }

    #[test]
    fn unproven_a_clean_call_has_no_reasons_and_counts_nothing() {
        let d = Unrun { cmd: 5, ..Unrun::default() };
        assert!(unproven_reasons(&d).is_empty());
        let mut book = refusal_census::UnprovenBook::default();
        book.note(true, at(64, 0x10, 5), refusal_census::Command::Draw, &unproven_reasons(&d), None);
        assert!(book.row().is_none(), "nothing ran unproven: no row");
    }

    #[test]
    fn unproven_a_copy_of_a_source_with_no_proof_is_plain_and_any_other_refusal_stays_unknown() {
        use super::super::resource::Content;
        let source = GuestRange { base: BASE + 0x4000, len: 0x100 };
        let copy = at(CP_QUEUE, 0x20, 7);
        // The pending dependency is a missing proof: the copy ran and its destination holds the source's bytes.
        assert_eq!(cp_source_unready(copy, source, CP_COPY_SOURCE_DEPENDENCY_PENDING), Content::Plain);
        // A refusal that is no missing proof keeps its name.
        assert_eq!(cp_source_unready(copy, source, "resource_range_unbacked_for_test"), Content::Unknown("resource_range_unbacked_for_test"));
    }

    #[test]
    fn unproven_a_draw_with_no_call_is_counted_by_its_own_name_and_never_a_hole() {
        // The wrapper's reason is its own; it names no root and raises nothing.
        let at = at(64, 0x44, 9);
        let d = Unrun { cmd: at.seq, ..Unrun::default() };
        assert!(unproven_reasons(&d).is_empty(), "the call's own taint book is empty");
        let reason = crate::gpu::native_frame::issue::taint::TaintReason { kind: name::DRAW_NO_CALL_UNPROVEN.to_string(), addr: at.packet, roots: Vec::new(), more: 0 };
        let mut book = refusal_census::UnprovenBook::default();
        book.note(false, at, refusal_census::Command::Draw, &[reason], None);
        let row = book.row().expect("a row");
        assert!(row.contains("draw_no_call_unproven=1") && row.contains("draws=1"), "{row}");
    }

    #[test]
    fn unproven_the_status_always_carries_the_cpu_read_counts_and_the_stop_switch_is_off_by_default() {
        let counts = CpuReadCounts::new();
        assert_eq!(counts.row(), "cpu_read_unrun=0 cpu_read_unrun_writer=0 cpu_read_unrun_timeout=0 cpu_read_unrun_reader_behind=0");
        assert!(!cpu_read_stop_wanted() || std::env::var("DS_LIVE_CPU_READ_STOP").as_deref() == Ok("1"));
    }

    // ---- the chain a STOP names: a reader of a surface or range is followed to the command that would have written its input ----

    fn first(name: &'static str, addr: u64) -> Option<First> {
        Some(First { name, detail: None, span: None, addr, surface: addr })
    }

    /// One consumer call booked: `bases` are what it fetched for writing, `would` the ranges it noted as written by an unrun command.
    #[allow(clippy::too_many_arguments)]
    fn call(r: &Rig, slot: usize, at: Option<&At>, first: Option<First>, fallback: &'static str, skipped: bool, bases: &[u64], would: &[GuestRange]) {
        let mut delta = Unrun { cmd: at.map_or(Unrun::NO_CMD, |a| a.seq), ..Unrun::default() };
        for w in would {
            delta.note(*w);
        }
        let spans: Vec<Span> = bases.iter().map(|&b| Span::whole(b)).collect();
        r.queue.shared.book_command(&spans, &[], &delta, slot, &r.spine, at, refusal_census::Command::Draw, first, fallback, skipped, None);
    }

    fn stop_of(r: &Rig, hooks: &Hooks, w: u64) -> String {
        let wait = hooks.wait_for_writers(w, 0x40);
        assert!(matches!(wait, Wait::UnrunWriter { .. }), "{wait:?}");
        stop_line(0xa1f560, w, 0x40, &wait, &r.queue.shared.ring.lock(), 5)
    }

    #[test]
    fn dcc_probe_skip_uses_the_locked_queue_command() {
        let rig = Rig::new(true);
        let shared = &rig.queue.shared;
        let mut a = LockedImages::new(shared.clone(), 0);
        let mut b = LockedImages::new(shared.clone(), 1);
        let first = at(56, 0x1234, 61);
        let other = at(40, 0x5678, 61);
        a.set_command(first.cmd());
        b.set_command(other.cmd());
        let install = |at| {
            let id = DccCommandId { at, gfx: 1, kind: "dispatch", program: Some(7), draw_shader_addrs: None };
            DCC_COMMAND.replace(Some(DccCommandCapture { id, shared: shared.clone(), skips: None }));
            DccCommandScope
        };
        let issue = |images: &LockedImages, index| {
            let _images = images.shared.lock_images();
            let _skip = DccSkipScope::new(images.cmd);
            dcc_probe_skip(index)
        };
        {
            let _call = install(first);
            assert_eq!(dcc_probe_skip(0), None);
            assert_eq!(issue(&a, 1).map(|id| id.at), Some(first));
            assert_eq!(issue(&b, 2), None, "equal seq in another queue is a different command");
        }
        {
            let _call = install(other);
            assert_eq!(issue(&b, 3).map(|id| id.at), Some(other));
        }
        let _call = install(first);
        assert_eq!(issue(&a, 4).map(|id| id.at), Some(first));
    }

    fn at(queue: u32, packet: u64, seq: u64) -> At {
        At { queue, submit: 1, packet, seq }
    }

    /// The `At` of the next packet of a test queue that makes command-processor operations: later in the queue than every one before it.
    fn cp_at() -> At {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1_000);
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        at(crate::gpu::GFX, 0x4_0000 + 4 * seq, seq)
    }

    #[test]
    fn display_trace_snapshots_input_before_later_writes_and_ignores_other_cells() {
        let mut trace = DisplayTrace::default();
        let src = Span { base: 0x1000, lo: 0, hi: 0, first: 0, count: 1 };
        let dst = Span { base: 0x2000, ..src };
        let event = |seq, result, input| DisplayEvent { at: at(7, 0xff00, seq), gfx: 500, program: 0, result, output: src, input, first: None };
        trace.record(event(1, "recorded", None), &[src], None);
        trace.record(event(2, "texture_dcc", None), &[src], None);
        trace.record(event(3, "recorded", None), &[Span { first: 1, ..src }], None);
        let read = DisplayRead { why: hole::READ_BEFORE_WRITE, site: DisplayCheck::Direct("sample_contents"), span: src, bytes: None };
        trace.record(event(4, read.why, Some(read)), &[dst], None);
        trace.record(event(5, "recorded", None), &[src, Span { lo: 1, hi: 1, ..dst }], None);
        let line = trace.line(dst.base, 500, "present_not_written");
        for expected in ["event=[q7#4 ", "resource=0x1000", "previous_overlap=[q7#2 ", "last_recorded=[q7#1 "] {
            assert!(line.contains(expected), "{line}");
        }
        assert!(trace.line(0x3000, 500, "present_not_written").ends_with("event=unknown"));
    }

    #[test]
    fn display_trace_late_input_does_not_substitute_a_newer_writer() {
        let src = Span { base: 0x1000, lo: 0, hi: 0, first: 0, count: 1 };
        let mid = Span { base: 0x2000, ..src };
        let dst = Span { base: 0x3000, ..src };
        let event = |seq, result, input| DisplayEvent { at: at(7, 0xff00, seq), gfx: 500, program: 0, result, output: src, input, first: None };
        let why = hole::READ_BEFORE_WRITE;
        let read = |span| DisplayRead { why, site: DisplayCheck::Direct("sample_bind"), span, bytes: None };
        for later_input in [None, Some(0x4000), Some(mid.base)] {
            let mut trace = DisplayTrace { later_input, ..Default::default() };
            trace.record(event(1, "texture_dcc", None), &[src], None);
            trace.record(event(2, why, Some(read(src))), &[mid], None);
            trace.record(event(3, "recorded", None), &[src], None);
            trace.record(event(4, why, Some(read(mid))), &[dst], None);
            trace.record(event(5, "recorded", None), &[mid], None);
            let line = trace.line(dst.base, 500, "present_not_written");
            assert!(line.contains("previous_overlap=[q7#2 "), "{line}");
            assert!(line.contains("upstream2=[q7#1 "), "{line}");
            assert!(!line.contains("upstream2=[q7#3 "), "{line}");
            assert!(!trace.line(dst.base, 1024, "present_not_written").contains("upstream2="));
        }
    }

    #[test]
    fn display_trace_keeps_the_dispatch_input_at_refusal_and_stops_at_partial_views() {
        let mut trace = DisplayTrace::default();
        let src = Span { base: 0x1000, lo: 0, hi: 0, first: 0, count: 1 };
        let mid = Span { base: 0x2000, ..src };
        let dst = Span { base: 0x3000, ..src };
        let event = |seq, result, input| DisplayEvent { at: at(7, 0xff00, seq), gfx: 1, program: 0, result, output: src, input, first: None };
        let why = hole::READ_BEFORE_WRITE;
        let mut hole = first(why, src.base).unwrap();
        assert!(dispatch_image_read(hole).is_none());
        hole.span = Some(src);
        assert!(dispatch_image_read(First { addr: 0xff00, ..hole }).is_none());
        trace.record(event(1, "texture_dcc", None), &[src], None);
        trace.record(event(2, why, dispatch_image_read(hole)), &[mid], None);
        trace.record(event(3, "recorded", None), &[src], None);
        let read = DisplayRead { why, site: DisplayCheck::Direct("sample_bind"), span: mid, bytes: None };
        trace.record(event(4, why, Some(read)), &[dst], None);
        trace.record(event(5, "recorded", None), &[mid], None);
        let line = trace.line(dst.base, 1, "present_not_written");
        for expected in ["previous_overlap=[q7#2 ", "check=dispatch_image", "upstream2=[q7#1 ", "overlap_end=input_unknown"] {
            assert!(line.contains(expected), "{line}");
        }
        trace.record(event(6, why, Some(DisplayRead { span: Span { count: 2, ..dst }, ..read })), &[src], None);
        let partial = trace.line(src.base, 1, "present_not_written");
        assert!(partial.ends_with("overlap_end=partial_view") && !partial.contains("upstream2="), "{partial}");
    }

    #[test]
    fn display_trace_preserves_wrapped_dispatch_bind_without_inventing_a_reader() {
        use super::super::issue::seam::LevelReach;
        // 2D array, levels 1..3, layers 2..4. The sampler only reaches level 2.
        let words = [0x10, 22 << 20, 4 | (15 << 14), (13 << 28) | (3 << 16) | (1 << 12) | 4, (2 << 16) | 4, 3 << 4, 0, 0];
        let uses = ImageUses { reach: LevelReach::of_sampler(256, 256, false), ..ImageUses::default() };
        let cause = hole::READ_BEFORE_WRITE;
        let result = refusal::IMAGE_UNRESOLVED;
        let src = Span { base: 0x1000, lo: 2, hi: 2, first: 2, count: 3 };
        let dst = Span { base: 0x2000, lo: 0, hi: 0, first: 0, count: 1 };
        let screen = Span { base: 0x3000, ..dst };
        let event = |seq, result, input| DisplayEvent { at: at(7, 0xff00, seq), gfx: 0, program: 0, result, output: dst, input, first: None };
        let mut trace = DisplayTrace::default();
        trace_dispatch_bind(cause, 3, &words, uses, true, false);
        assert!(DISPLAY_READ.take().is_none());
        DISPLAY_READ.set(Some(None));
        trace_dispatch_bind(cause, 3, &words, uses, true, false);
        trace_dispatch_bind("texture_dcc", 4, &words, uses, false, true);
        let bind = DISPLAY_READ.take().flatten().unwrap();
        assert_eq!(bind.span, src);
        assert!(bind.matches(result) && !bind.matches(cause));
        let direct = DisplayRead { why: cause, site: DisplayCheck::Direct("sample_bind"), span: dst, bytes: None };
        assert!(direct.matches(cause) && !direct.matches(result));
        trace.record(event(1, "texture_dcc", None), &[src], None);
        trace.record(event(2, result, Some(bind)), &[dst], None);
        trace.record(event(3, "recorded", None), &[src], None);
        trace.record(event(4, cause, Some(direct)), &[screen], None);
        let line = trace.line(screen.base, 0, "present_not_written");
        for expected in ["result=image_unresolved", "check=dispatch_bind resource=0x1000",
            "cause=read_before_write index=3 read=true written=false", "upstream2=[q7#1 "]
        {
            assert!(line.contains(expected), "{line}");
        }
        for (why, read, written) in [(cause, false, true), ("texture_dcc", true, false)] {
            DISPLAY_READ.set(Some(None));
            trace_dispatch_bind(why, 4, &words, uses, read, written);
            let other = DISPLAY_READ.take().flatten().unwrap();
            if written { assert_eq!((other.span.lo, other.span.hi), (1, 1)); }
            trace.record(event(5, "recorded", None), &[other.span], None);
            trace.record(event(6, result, Some(other)), &[dst], None);
            trace.record(event(7, cause, Some(direct)), &[screen], None);
            let line = trace.line(screen.base, 0, "present_not_written");
            assert!(line.ends_with("overlap_end=binding_only") && !line.contains("upstream2="), "{line}");
        }
    }

    #[test]
    fn display_trace_snapshots_prior_mip_writers_at_the_binding_failure() {
        // The binding reads mip zero across layers 2 and 3. A write to mip
        // one, or to layer 4, cannot explain this failure.
        let words = [0x10, 22 << 20, 4 | (15 << 14), (13 << 28) | (3 << 16) | 4, (2 << 16) | 3, 3 << 4, 0, 0];
        let uses = ImageUses {
            reach: super::super::issue::seam::LevelReach::of_sampler(0, 0, false),
            ..ImageUses::default()
        };
        let mip0 = Span { base: 0x1000, lo: 0, hi: 0, first: 2, count: 2 };
        let tail = Span { lo: 1, hi: 3, ..mip0 };
        let screen = Span { base: 0x2000, first: 0, count: 1, ..mip0 };
        let event = |seq, result, input| DisplayEvent {
            at: at(7, 0xff00, seq), gfx: 1, program: 0, result, output: mip0, input, first: None,
        };
        let trace = Arc::new(Mutex::new(DisplayTrace::default()));
        {
            let mut t = trace.lock();
            t.record(event(1, "recorded", None), &[mip0], None);
            t.record(event(2, "texture_dcc", None), &[Span { count: 1, ..mip0 }], None);
            t.record(event(3, "texture_dcc", None), &[tail, Span { first: 4, ..mip0 }], None);
        }
        DISPLAY_READ.set(Some(None));
        EARLY_DISPLAY_DISPATCH.set(Some((trace.clone(), at(7, 0xff00, 4))));
        trace_dispatch_bind(hole::READ_BEFORE_WRITE, 0, &words, uses, true, false);
        let binding = DISPLAY_READ.take().flatten().unwrap();
        assert_eq!(binding.span, mip0);
        assert!(EARLY_DISPLAY_DISPATCH.take().is_none());

        // A different queue can publish before the current dispatch is booked.
        let mut t = trace.lock();
        t.record(event(5, "recorded", None), &[mip0], None);
        t.record(event(6, "texture_dcc", None), &[mip0], None);
        t.record(event(4, refusal::IMAGE_UNRESOLVED, Some(binding)), &[tail], None);
        let dispatch = t.latest(tail, false).unwrap();
        assert_eq!(dispatch.overlap.unwrap().at.seq, 2);
        assert_eq!(dispatch.recorded.unwrap().at.seq, 1);
        let read = DisplayRead { why: hole::READ_BEFORE_WRITE, site: DisplayCheck::Direct("sample_bind"),
            span: Span { hi: 3, ..mip0 }, bytes: None };
        t.record(event(7, read.why, Some(read)), &[screen], None);

        let line = t.line(screen.base, 1, "present_not_written");
        for expected in [
            "previous_overlap=[q7#4 ", "index=0 read=true written=false",
            "bind_attempt={q7#2 ", "bind_recorded={q7#1 ",
            "view_cells_covered=false}", "view_cells_covered=true}",
            "full_view=false", "overlap_end=partial_view",
        ] {
            assert!(line.contains(expected), "{line}");
        }
        assert!(!line.contains("upstream2="), "{line}");
        assert!(!t.line(screen.base, EARLY_DISPLAY_FLIPS, "present_not_written").contains("bind_attempt="));
    }

    #[test]
    fn display_trace_limits_same_image_history_and_leaves_later_flips_alone() {
        let mut trace = DisplayTrace::default();
        let span = Span { base: 0x1000, lo: 0, hi: 0, first: 0, count: 1 };
        let read = DisplayRead { why: hole::READ_BEFORE_WRITE, site: DisplayCheck::Direct("sample_bind"), span, bytes: None };
        let event = |seq, gfx| DisplayEvent { at: at(7, 0xff00, seq), gfx, program: 0, result: read.why, output: span, input: Some(read), first: None };
        for seq in 1..=12 {
            trace.record(event(seq, 0), &[span], None);
        }
        let line = trace.line(span.base, 0, "present_not_written");
        assert_eq!(line.matches(" upstream").count(), EXTRA_DISPLAY_HOPS);
        assert!(line.ends_with("overlap_end=limit"), "{line}");
        trace.record(event(13, 4), &[span], None);
        assert_eq!(trace.latest(span, false).unwrap().upstream.as_deref().map(<[DisplayEvent]>::len), Some(LATE_DISPLAY_HOPS));
        let late = trace.line(span.base, 4, "present_not_written");
        assert_eq!(late.matches(" upstream").count(), LATE_DISPLAY_HOPS);
        assert!(late.ends_with("overlap_end=limit"), "{late}");
        assert!(!trace.line(span.base, 1024, "present_not_written").contains("overlap_end="));
    }

    #[test]
    fn display_trace_follows_data_failures_only_on_real_input_views() {
        let span = Span { base: 0x1200, lo: 0, hi: 0, first: 0, count: 1 };
        let view = |why, read| DisplayRead {
            why, site: DisplayCheck::DispatchBind { index: 1, read, written: !read }, span, bytes: None,
        };
        for why in ["image_guest_bytes_compressed", "image_guest_depth_unserved",
            "image_two_homes", "dcc_carried_fill_stale", "surface_alias_mismatch"] {
            assert!(view(why, true).follows_input());
            assert!(!view(why, false).follows_input());
            assert!(!is_image_reader(why), "tracing does not confer writer proof");
        }
        assert!(!view("texture_dcc", true).follows_input());
    }

    #[test]
    fn display_trace_long_keeps_the_late_dispatch_binding_instead_of_a_new_writer() {
        let mut trace = DisplayTrace { long: true, ..Default::default() };
        let cell = |base| Span { base, lo: 0, hi: 0, first: 0, count: 1 };
        let why = hole::READ_BEFORE_WRITE;
        let read = |base| DisplayRead { why, site: DisplayCheck::DispatchBind { index: 0, read: true, written: false }, span: cell(base), bytes: None };
        let event = |seq, result, input| DisplayEvent { at: at(7, 0xff00, seq), gfx: 9, program: 0, result, output: cell(0x1000), input, first: None };
        trace.record(event(1, "compression", None), &[cell(0x1000)], None);
        trace.snapshot_bind(at(7, 0xff00, 2), cell(0x1000));
        trace.record(event(3, "recorded", None), &[cell(0x1000)], None);
        trace.record(event(2, why, Some(read(0x1000))), &[cell(0x2000)], None);
        trace.snapshot_bind(at(7, 0xff00, 4), cell(0x2000));
        trace.record(event(4, why, Some(read(0x2000))), &[cell(0x3000)], None);
        let line = trace.line(0x3000, 9, "present_not_written");
        assert!(trace.bind_priors.is_empty());
        assert!(line.contains("previous_overlap=[q7#2 ") && line.contains("upstream2=[q7#1 "), "{line}");
        assert!(!line.contains("q7#3"), "{line}");
        trace.record(event(5, why, Some(read(0x2000))), &[cell(0x4000)], None);
        let missing = trace.line(0x4000, 9, "present_not_written");
        assert!(missing.contains("previous_overlap=unknown"), "{missing}");
    }

    #[test]
    fn display_trace_keeps_a_bounded_frozen_chain_for_late_unselected_flips() {
        let mut trace = DisplayTrace::default();
        let cell = |base| Span { base, lo: 0, hi: 0, first: 0, count: 1 };
        let why = hole::READ_BEFORE_WRITE;
        let read = |base| DisplayRead { why, site: DisplayCheck::Direct("sample_bind"), span: cell(base), bytes: None };
        let event = |seq, result, input| DisplayEvent { at: at(7, 0xff00, seq), gfx: 5, program: 0, result, output: cell(0x1000), input, first: None };
        // 0x4000 (display) <- 0x3000 <- 0x2000 <- 0x1000, each refused command reads the one before it.
        trace.record(event(1, "texture_dcc", None), &[cell(0x1000)], None);
        trace.record(event(2, why, Some(read(0x1000))), &[cell(0x2000)], None);
        trace.record(event(3, why, Some(read(0x2000))), &[cell(0x3000)], None);
        trace.record(event(4, why, Some(read(0x3000))), &[cell(0x4000)], None);
        // A newer writer of an earlier cell must not replace the links frozen at refusal time.
        trace.record(event(5, "recorded", None), &[cell(0x2000)], None);
        let line = trace.line(0x4000, 5, "present_not_written");
        for expected in ["previous_overlap=[q7#3 ", "upstream2=[q7#2 ", "upstream3=[q7#1 ", "overlap_end=input_unknown"] {
            assert!(line.contains(expected), "{line}");
        }
        assert!(!line.contains("q7#5"), "{line}");
        assert!(!trace.line(0x4000, 1024, "present_not_written").contains("upstream2="));
    }

    #[test]
    fn live_present_probe_names_the_skipped_display_writer_and_its_input() {
        let r = Rig::new(true);
        let (base, input) = (BASE + 0x8000, BASE + 0x1000);
        call(&r, r.slot, Some(&at(7, 0x100, 4)), first("texture_dcc", input), "skip", true, &[input], &[]);
        let read = first(hole::READ_BEFORE_WRITE, input).map(|f| First { span: Some(Span::whole(input)), ..f });
        call(&r, r.slot, Some(&at(9, 0x200, 8)), read, "skip", true, &[base], &[]);
        let info = FlipInfo { address: base, width: 64, height: 32, ..Default::default() };
        let booked = r.queue.shared.ring.lock().display_refusal(base);
        let line = present_probe_line(&info, 0, "present_not_written", false, booked);
        assert!(line.contains(&format!("gfx=1 display={base:#x} size=64x32 source=present_not_written held=false booked=q9#8")), "{line}");
        assert!(line.contains(&format!("refusal=read_before_write input={input:#x} steps=1 last=q7#4 last_name=texture_dcc")), "{line}");
        assert!(line.ends_with("end=root_refusal"), "{line}");
    }

    /// H2: the history's blocker of a refused read is the reader's link, so the STOP chain follows it to the command that blocks the bytes.
    #[test]
    fn live_chain_a_read_the_history_blocked_follows_its_blocker_and_the_stop_names_it() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let (a, w) = (BASE + 0x2000, BASE + 0x1000);
        let blocker = at(1000, 0x10, 9);
        call(&r, 0, Some(&blocker), first(hole::STORE_MISS, 0x10), "dispatch_not_run", true, &[], &[GuestRange { base: a, len: 0x80 }]);
        let reader = at(1000, 0x30, 12);
        refusal_census::note_blocked_read(reader, w, blocker);
        call(&r, 0, Some(&reader), first(refusal::UNRUN_WRITER_READ, w), "dispatch_not_run", true, &[], &[GuestRange { base: w, len: 0x80 }]);
        let Wait::UnrunWriter { rseq, .. } = hooks.wait_for_writers(w, 0x40) else { panic!("the reader is a refused writer") };
        assert!(matches!(r.queue.shared.ring.lock().get(rseq).and_then(|e| e.writer), Some(Link::Blocker { queue: 1000, seq: 9, packet: 0x10 })));
        let line = stop_of(&r, &hooks, w);
        assert!(line.contains(" writer_evidence=history_blocker blocker=q1000#9@0x10"), "{line}");
        assert!(line.contains(&format!("root q1000 #9 program none {} (after 1 steps)", hole::STORE_MISS)), "{line}");
        assert!(line.contains("end root_refusal"), "{line}");
        assert!(!line.contains("writer_unlinked"), "{line}");
    }

    /// A blocker the ring never booked still ends the chain at a named command, not at `writer_unlinked`.
    #[test]
    fn live_chain_a_blocker_the_ring_never_booked_ends_at_its_named_command() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let w = BASE + 0x4000;
        let (ghost, reader) = (at(1000, 0x99, 50), at(1000, 0x31, 13));
        refusal_census::note_blocked_read(reader, w, ghost);
        call(&r, 0, Some(&reader), first(refusal::UNRUN_WRITER_READ, w), "dispatch_not_run", true, &[], &[GuestRange { base: w, len: 0x80 }]);
        let line = stop_of(&r, &hooks, w);
        assert!(line.contains("end writer_blocker_unbooked q1000#50@0x99"), "{line}");
        assert!(line.contains("root unknown (writer_blocker_unbooked q1000#50@0x99) (after 0 steps)"), "{line}");
    }

    /// A reader with no note for exactly its read keeps the link it had: a note for another address changes nothing and stays for the read it
    /// names.
    #[test]
    fn live_chain_a_note_for_another_read_changes_no_link() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let w = BASE + 0x5000;
        let (blocker, reader) = (at(1000, 0x10, 9), at(1000, 0x32, 14));
        refusal_census::note_blocked_read(reader, w + 8, blocker);
        call(&r, 0, Some(&reader), first(refusal::UNRUN_WRITER_READ, w), "dispatch_not_run", true, &[], &[GuestRange { base: w, len: 0x80 }]);
        let Wait::UnrunWriter { rseq, .. } = hooks.wait_for_writers(w, 0x40) else { panic!("the reader is a refused writer") };
        assert!(!matches!(r.queue.shared.ring.lock().get(rseq).and_then(|e| e.writer), Some(Link::Blocker { .. })));
        assert_eq!(refusal_census::take_blocker(&reader, w), None, "the note names another address");
        assert_eq!(refusal_census::take_blocker(&reader, w + 8), Some((1000, 9, 0x10)), "and is still there for its own read");
        assert_eq!(refusal_census::take_blocker(&reader, w + 8), None, "a note is used once");
        // A command no one can name (a CP operation) is no blocker.
        refusal_census::note_blocked_read(reader, w, At { seq: u64::MAX, ..blocker });
        assert_eq!(refusal_census::take_blocker(&reader, w), None);
    }

    /// WQ1: a refusal of a name no reader carries, whose read the history refused under a blocking writer, is derived from that writer: its booking links
    /// to the blocker (`Link::Blocker`) and the chain follows it to the blocker's own refusal. The note is the read's own (the command and the hole's
    /// address): a refusal with no note, or with a note for another address, stays a root, and the note for another address stays for its read.
    #[test]
    fn wq1_a_refusal_of_any_name_whose_read_the_history_blocked_follows_the_blocker() {
        let r = Rig::new(true);
        let (w, v, lone) = (BASE + 0x1000, BASE + 0x2000, BASE + 0x3000);
        let blocker = at(1000, 0x10, 9);
        call(&r, 0, Some(&blocker), first(hole::STORE_MISS, 0x10), "dispatch_not_run", true, &[], &[GuestRange { base: w, len: 0x80 }]);
        let other_name = "resource_view_unproven";
        assert!(!is_reader(other_name) && other_name != super::super::images::name::TEXTURE_DCC);
        let reader = at(1000, 0x30, 12);
        refusal_census::note_blocked_read(reader, w, blocker);
        call(&r, 0, Some(&reader), first(other_name, w), "dispatch_not_run", true, &[], &[GuestRange { base: v, len: 0x80 }]);
        {
            let ring = r.queue.shared.ring.lock();
            let booked = ring.by_command.get(&(1000, 12, 0x30)).copied().expect("the refused command is booked");
            assert!(matches!(booked.writer, Some(Link::Blocker { queue: 1000, seq: 9, packet: 0x10 })), "{:?}", booked.writer);
            assert!(follows_a_writer(&booked));
            let walk = ring.walk(&booked);
            assert_eq!(walk.steps.len(), 2, "the refusal and the blocker");
            assert_eq!((walk.steps[1].name, walk.end), (hole::STORE_MISS, End::Root));
        }
        assert_eq!(refusal_census::take_blocker(&reader, w), None, "the booking used the note");
        // No note: a root. A note for another address: a root, and the note stays for its own read.
        let alone = at(1000, 0x31, 13);
        call(&r, 0, Some(&alone), first(other_name, lone), "dispatch_not_run", true, &[], &[GuestRange { base: lone, len: 0x80 }]);
        let moved = at(1000, 0x32, 14);
        refusal_census::note_blocked_read(moved, w + 8, blocker);
        call(&r, 0, Some(&moved), first(other_name, w), "dispatch_not_run", true, &[], &[GuestRange { base: lone + 0x100, len: 0x80 }]);
        let ring = r.queue.shared.ring.lock();
        for key in [(1000, 13, 0x31), (1000, 14, 0x32)] {
            let booked = ring.by_command.get(&key).copied().expect("booked");
            assert!(booked.writer.is_none() && !follows_a_writer(&booked), "{key:?}: {:?}", booked.writer);
            assert_eq!(ring.walk(&booked).end, End::Root);
        }
        drop(ring);
        assert_eq!(refusal_census::take_blocker(&moved, w + 8), Some((1000, 9, 0x10)), "the note for another address is still there");
    }

    /// WQ2: the colour pass's note of the commands behind a refused attachment load is kept for one booking only: a command that books it, with the first
    /// hole of that image or another, takes it off, and the notes the pass makes keep the first eight commands.
    #[test]
    fn wq2_the_roots_a_refused_attachment_load_found_never_outlive_the_command_that_follows() {
        let r = Rig::new(true);
        let image = BASE + 0x10000;
        let held = || LOAD_ROOTS_NOTED.get() || LOAD_ROOTS.take().is_some();
        note_load_roots(image, &[3, 4]);
        assert!(LOAD_ROOTS_NOTED.get());
        call(&r, 0, Some(&at(1000, 0x50, 20)), first(hole::READ_BEFORE_WRITE, image), "draw_refused", true, &[], &[]);
        assert!(!held(), "a note for the first hole's image is used by that command");
        note_load_roots(image + 0x1000, &[3]);
        call(&r, 0, Some(&at(1000, 0x51, 21)), first(hole::READ_BEFORE_WRITE, image), "draw_refused", true, &[], &[]);
        assert!(!held(), "a note for another image is dropped with the command");
        note_load_roots(image, &[3]);
        call(&r, 0, Some(&at(1000, 0x52, 22)), None, "draw_done", false, &[], &[]);
        assert!(!held(), "a command that refused nothing drops it too");
        note_load_roots(image, &(0..LOAD_ROOTS_KEPT as u64 + 4).collect::<Vec<_>>());
        let kept = LOAD_ROOTS.take().expect("noted");
        assert_eq!((kept.base, kept.count, kept.keys[LOAD_ROOTS_KEPT - 1]), (image, LOAD_ROOTS_KEPT, LOAD_ROOTS_KEPT as u64 - 1));
        LOAD_ROOTS_NOTED.set(false);
    }

    #[test]
    fn live_chain_blocker_links_chain_through_blocked_readers_and_the_command_index_is_bounded() {
        let rf = |queue: u32, seq: u64, name: &'static str, writer: Option<Link>| Refused { blocked_store: None, slot: 0, queue, seq, packet: seq.wrapping_add(0x100), program: 0, name,
            detail: refusal_census::BookingDetail::default(), id: 0, addr: 0x1000, flip: 1, writer, would: None, ranges: 0, cause: None };
        let to = |queue: u32, seq: u64| Some(Link::Blocker { queue, seq, packet: 0x100 + seq });
        let mut ring = RefusedRing::default();
        // C is blocked by B, B by A, A is refused for its own reason: the walk ends at A.
        ring.book(None, rf(7, 1, "texture_dcc", None), &[]);
        ring.book(None, rf(7, 2, refusal::UNRUN_WRITER_READ, to(7, 1)), &[]);
        let c = rf(8, 3, refusal::UNRUN_WRITER_READ, to(7, 2));
        let w = ring.walk(&c);
        assert_eq!((w.end, w.steps.len()), (End::Root, 3));
        assert_eq!(w.steps.last().map(|s| s.name), Some("texture_dcc"));
        // The same command number on another queue is another command.
        let d = rf(9, 4, refusal::UNRUN_WRITER_READ, to(9, 2));
        assert_eq!(ring.walk(&d).end, End::BlockerUnbooked { queue: 9, seq: 2, packet: 0x102 });
        // A CP operation has no command number: it is not indexed, and so cannot be named.
        ring.book(None, rf(CP_QUEUE, u64::MAX, "cp_op", None), &[]);
        assert!(ring.by_command.keys().all(|k| k.1 != u64::MAX));
        // Past the cap the oldest command goes, with its order entry.
        for k in 0..(COMMAND_INDEX_CAP as u64 + 2) {
            ring.book(None, rf(5, 100 + k, "later", None), &[]);
        }
        assert_eq!((ring.by_command.len(), ring.command_order.len()), (COMMAND_INDEX_CAP, COMMAND_INDEX_CAP));
        assert_eq!(ring.walk(&rf(8, 3, refusal::UNRUN_WRITER_READ, to(7, 2))).end, End::BlockerUnbooked { queue: 7, seq: 2, packet: 0x102 });
    }

    /// The display writer's walk that ends overwritten also names the booking its last reader selected, from the copy kept when it was
    /// displaced. A walk that did not end overwritten adds nothing.
    #[test]
    fn live_present_probe_names_the_retired_booking_when_the_display_walk_ends_overwritten() {
        let part = Span { base: BASE + 0x1000, lo: 0, hi: 0, first: 0, count: 1 };
        let disp = Span { base: BASE + 0x8000, ..part };
        let original = Refused { blocked_store: None, slot: 2, queue: 7, seq: 3, packet: 0x90, program: 0x1234, name: "original_refusal",
            detail: refusal_census::BookingDetail::default(), id: 0, addr: part.base, flip: 6, writer: None, would: None, ranges: 0, cause: Some("no_fill_producer_booked") };
        let mut ring = RefusedRing::default();
        ring.book(None, original, &[part]);
        let display = Refused { queue: 8, seq: 4, packet: 0x98, name: hole::READ_BEFORE_WRITE, addr: disp.base, writer: ring.image_link(part.base, Some(part)), cause: None, ..original };
        ring.book(None, display, &[disp]);
        // The booking the display reads is still booked: the walk reaches the root, and nothing is retired.
        let walk = ring.display_refusal(disp.base).unwrap();
        assert_eq!(walk.end, End::Root);
        assert_eq!(present_probe_retired(ring.retired_walk(&walk)), "");
        // A newer booking of the same part displaces it.
        ring.book(None, Refused { queue: 9, packet: 0x99, name: "replacement_refusal", ..original }, &[part]);
        let walk = ring.display_refusal(disp.base).unwrap();
        assert_eq!(walk.end, End::Overwritten);
        let line = present_probe_retired(ring.retired_walk(&walk));
        assert!(line.starts_with(" retired_root=booking:1 retired_steps=0 retired_last=q7#3 retired_last_name=original_refusal "), "{line}");
        assert!(line.contains(" retired_cause=no_fill_producer_booked retired_end=root_refusal"), "{line}");
        assert!(!line.contains("replacement_refusal"), "{line}");
        assert_eq!(present_probe_retired(None), "");
    }

    /// H2: a flip with map work owed applies it before the display pin; one with none touches nothing.
    #[test]
    fn live_flip_applies_the_owed_map_work_before_the_display_pin() {
        let (_locked, log, r) = rec_locked_with(RecStore::default());
        let mut rec = r.queue.rec.lock();
        assert!(!r.queue.apply_owed_map_work(&mut *rec));
        assert!(log.lock().is_empty(), "{:?}", log.lock());
        r.queue.shared.pending_maps.push(vec![super::super::images::sparse::MapEvent { map_gen: 1, start: BASE, end: BASE + 0x1000 }], Vec::new());
        assert!(r.queue.shared.maps_waiting());
        assert!(r.queue.apply_owed_map_work(&mut *rec));
        assert_eq!(log.lock().clone(), ["map_work"]);
    }

    /// Runs `f` on its own thread while the test thread holds `held` (a queue recorder): true when it finished within the time, which a path that
    /// takes the recorder would not (it waits for the held guard).
    fn finishes_while_held(held: &Arc<Mutex<SpineRecorder>>, f: impl FnOnce() + Send + 'static) -> bool {
        let guard = held.lock();
        let (tx, rx) = std::sync::mpsc::channel();
        let thread = std::thread::spawn(move || { f(); let _ = tx.send(()); });
        let done = rx.recv_timeout(std::time::Duration::from_secs(5)).is_ok();
        drop(guard);
        thread.join().unwrap();
        done
    }

    /// M1: a game submission start applies the map work its poll left, with the queue's own recorder, in the image-store hold that pushed it; a
    /// submission with no map change takes no recorder lock and no work.
    #[test]
    fn m1_a_submission_start_applies_the_owed_map_work_with_the_queues_own_recorder() {
        let _state = crate::mem::test_state::MEM_BODY.lock();
        let probe: Arc<Mutex<Option<Arc<Mutex<SpineRecorder>>>>> = Arc::default();
        let (_locked, log, r) = rec_locked_with(RecStore { rec_probe: Some(probe.clone()), ..RecStore::default() });
        let sh = r.queue.shared.clone();
        *probe.lock() = Some(r.queue.rec.clone());
        sh.lock_images().0.attach_sparse(None, sh.sparse.clone(), sh.pending_maps.clone());
        // A dense image is followed from here: the feed hands over every map event, met or not (the pm18 trigger).
        sh.sparse.with(|feed, _| feed.register_dense(BASE + 0x40_0000, crate::mem::MAP_GEN.load(Ordering::Acquire)));
        // Must change nothing: no map change, no recorder lock (the test holds it) and no work.
        let q = r.queue.clone();
        assert!(finishes_while_held(&r.queue.rec, move || q.before_submission()), "a submission with no map change took the recorder");
        assert!(log.lock().is_empty(), "{:?}", log.lock());
        // A map change: the work is applied at the next submission start, under the recorder, and no flag is left for a store query to meet.
        let page = CpPage::map();
        r.queue.before_submission();
        assert_eq!(log.lock().clone(), ["map_work rec_held=true"]);
        assert!(!sh.maps_waiting());
        // The same submission start again: nothing moved, nothing applied.
        r.queue.before_submission();
        assert_eq!(log.lock().len(), 1);
        drop(page);
    }

    /// M1: the depth branch holds the gfx recorder, which is the gfx queue's own: it is taken once, never twice (a second take would wait for itself).
    #[test]
    fn m1_the_gfx_branch_takes_its_one_recorder_once() {
        let r = Rig::new(true);
        let rec = r.queue.rec.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let held = rec.clone();
        std::thread::spawn(move || {
            let g = submission_recorder(Some(&*held), &held);
            let _ = tx.send(held.try_lock().is_none());
            drop(g);
        });
        assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(5)), Ok(true), "one lock, held, no deadlock");
        // No depth branch: the queue's own is the one.
        let g = submission_recorder(None, &rec);
        assert!(rec.try_lock().is_none());
        drop(g);
    }

    /// M1 and M3 over the real image store: after a submission start no store query meets the maps flag, and a CP word written right after a push
    /// is published as a version (the push's work is applied before the backing query).
    #[test]
    fn m1_m3_no_store_query_meets_the_maps_flag_and_a_cp_word_after_a_push_is_published() {
        let _state = crate::mem::test_state::MEM_BODY.lock();
        let page = CpPage::map();
        let r = cp_rig();
        let sh = r.queue.shared.clone();
        sh.lock_images().0.attach_sparse(None, sh.sparse.clone(), sh.pending_maps.clone());
        sh.sparse.with(|feed, _| feed.register_dense(page.0, crate::mem::MAP_GEN.load(Ordering::Acquire)));
        let second = CpPage::map();
        r.queue.before_submission();
        assert!(!sh.maps_waiting());
        let images = LockedImages::new(sh.clone(), r.slot);
        assert_eq!(images.with_aliases(&mut |_| Ok(())), Ok(()));
        // M3: work pushed after the submission start (a poll of another queue) is applied by the CP write that follows it.
        let (word, written) = (GuestRange { base: page.0 + 0x40, len: 4 }, at(crate::gpu::GFX, page.0 + 0x100, 2));
        sh.pending_maps.push(vec![super::super::images::sparse::MapEvent { map_gen: 1, start: page.0, end: page.0 + 0x1000 }], Vec::new());
        assert!(sh.maps_waiting());
        *CP_LAST.lock() = None;
        let Ok(words) = r.queue.stream_words(written, &[(word.base, 0x135e)], None) else { panic!("the queue stopped") };
        assert_eq!(words.recorded, 1);
        assert!(!sh.maps_waiting());
        assert_eq!(*CP_LAST.lock(), None, "the CP write could not be published");
        assert_eq!(cp_read(&r, 9, word), Ok(vec![written]));
        // Must change nothing: no work owed, a CP write publishes as before.
        let (next, again) = (GuestRange { base: page.0 + 0x80, len: 4 }, at(crate::gpu::GFX, page.0 + 0x108, 3));
        let Ok(_) = r.queue.stream_words(again, &[(next.base, 7)], None) else { panic!("the queue stopped") };
        assert_eq!(cp_read(&r, 9, next), Ok(vec![again]));
        drop(second);
    }

    /// L1 and the address-0 link: a reader of memory refused under a blanket writer (no runs) links to it; an address-0 reader links to the first
    /// unknown writer; with no unknown writer booked it keeps `InputUnknown`.
    #[test]
    fn l1_a_reader_under_a_blanket_writer_links_to_it() {
        use super::super::resource::*;
        use rdna::analysis::{ResKind, Resource as ShaderResource};
        let _state = crate::mem::test_state::MEM_BODY.lock();
        let page = CpPage::map();
        let r = cp_rig();
        let sh = &r.queue.shared;
        let base = page.0;
        let booked = |at: &At| *sh.ring.lock().by_command.get(&(at.queue, at.seq, at.packet)).expect("booked");
        // Must change nothing: no unknown writer is booked, the address-0 reader keeps its link.
        let early = at(crate::gpu::GFX, base + 0x300, 5);
        call(&r, r.slot, Some(&early), first(refusal::UNRUN_WRITER_READ, 0), refusal::UNRUN_WRITER_READ, true, &[base + 0x2000], &[]);
        assert_eq!(booked(&early).writer, Some(Link::InputUnknown));
        let early_packet = at(crate::gpu::GFX, base + 0x340, 4);
        call(&r, r.slot, Some(&early_packet), first(refusal::UNRUN_WRITER_READ, base + 0x340), refusal::UNRUN_WRITER_READ, true, &[base + 0x2000], &[]);
        assert_eq!(booked(&early_packet).writer, Some(Link::InputUnknown));
        // A blanket writer: a skipped dispatch with an unbounded destination.
        let arena = QueueArena::new(&r.arena, &r.spine, r.slot);
        let mark = arena.range_mark().unwrap();
        let skipped = at(crate::gpu::GFX, base + 0x100, 1);
        let previous = UnresolvedDestination {
            at: skipped, output: 0, why: "destination_unproven",
            descriptor: Some(Descriptor {
                program: 1, binding: 0, words: None, generation: 1, mark, captured: Arc::from([]),
                source: Arc::new(ShaderResource {
                    kind: ResKind::Global, dwords: Vec::new(), written: true, read: false, formatted: false,
                    atomic: false, table: None, extent: None, proven_extent: Some(8),
                    proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false,
                }),
            }),
            reach: Destination::Unbounded, inputs: Arc::from([]),
        };
        sh.block_destination(previous.clone()).unwrap();
        let mut delta = Unrun { cmd: skipped.seq, ..Unrun::default() };
        {
            let mut book = UnrunBook::live_call(&sh.book, &mut delta);
            book.raise(previous.why);
            book.track_destinations(skipped, 1);
        }
        sh.book_command(&[], &[], &delta, r.slot, &r.spine, Some(&skipped), refusal_census::Command::Dispatch(1), None, previous.why, true, None);
        let stamp = sh.look_refusals(base, 4).unknown[r.slot];
        assert_ne!(stamp, 0);
        assert_eq!(sh.book.book.read().live_first_rseq, Some(stamp), "the first blanket writer is the book's first unknown writer");
        // A reader of memory no refused note covers links to the blanket writer, and its chain follows it.
        let reader = at(crate::gpu::GFX, base + 0x400, 6);
        call(&r, r.slot, Some(&reader), first(refusal::UNRUN_WRITER_READ, base + 0x80), refusal::UNRUN_WRITER_READ, true, &[base + 0x2000], &[]);
        assert_eq!(booked(&reader).writer, Some(Link::Rseq(stamp)));
        let reader_link = booked(&reader);
        assert!(sh.ring.lock().walk(&reader_link).steps.len() > 1, "the reader is derived of the blanket writer");
        // An address-0 reader links to the first unknown writer, not to nothing.
        let zero = at(crate::gpu::GFX, base + 0x500, 7);
        call(&r, r.slot, Some(&zero), first(refusal::UNRUN_WRITER_READ, 0), refusal::UNRUN_WRITER_READ, true, &[base + 0x2000], &[]);
        assert_eq!(booked(&zero).writer, Some(Link::Unknown(Some(stamp))));
        // A reader named by its packet (the compute survey's form) links the same way.
        let packet = at(crate::gpu::GFX, base + 0x600, 8);
        call(&r, r.slot, Some(&packet), first(refusal::UNRUN_WRITER_READ, base + 0x600), refusal::UNRUN_WRITER_READ, true, &[base + 0x2000], &[]);
        assert_eq!(booked(&packet).writer, Some(Link::Unknown(Some(stamp))));
        // Must change nothing: a reader of another name (the indirect arguments') keeps its answer, blanket writer or not.
        let other = at(crate::gpu::GFX, base + 0x700, 9);
        call(&r, r.slot, Some(&other), first(refusal::INDIRECT_ARGS_UNRUN_WRITER, 0), refusal::INDIRECT_ARGS_UNRUN_WRITER, true, &[base + 0x2000], &[]);
        assert_eq!(booked(&other).writer, Some(Link::InputUnknown));
    }

    /// The capped line of a submission's map work names its events (the first three) and whether one covers the whole address space.
    #[test]
    fn m1_the_map_work_line_names_the_events_of_the_poll() {
        use super::super::images::sparse::MapEvent;
        let some = [MapEvent { map_gen: 7, start: 0x1000, end: 0x3000 }, MapEvent { map_gen: 8, start: 0x8000, end: 0x9000 }];
        assert_eq!(map_work_text(&some, 2), "events=2 changes=2 whole=false first=[7:0x1000-0x3000,8:0x8000-0x9000]");
        let many = [some[0], some[1], some[0], some[1]];
        assert!(map_work_text(&many, 0).starts_with("events=4 changes=0 whole=false first=[7:0x1000-0x3000,8:0x8000-0x9000,7:0x1000-0x3000]"));
        // The feed's overflow event covers everything (every dense image meets it).
        let overflow = [MapEvent { map_gen: 9, start: 0, end: u64::MAX }];
        assert!(map_work_text(&overflow, 0).contains("whole=true"));
        assert_eq!(map_work_text(&[], 3), "events=0 changes=3 whole=false first=[]");
    }

    #[test]
    fn live_present_probe_ignores_other_subresources_and_cleared_bookings() {
        let r = Rig::new(true);
        let base = BASE + 0x8000;
        call(&r, r.slot, Some(&at(7, 0x100, 4)), first("skip", base), "skip", true, &[base], &[]);
        let mut ring = r.queue.shared.ring.lock();
        assert!(ring.display_refusal(base + 1).is_none());
        ring.clear_written(&Span { base, lo: 0, hi: 0, first: 0, count: 1 });
        assert!(ring.img.contains_key(&base));
        assert!(ring.display_refusal(base).is_none());
        let info = FlipInfo { address: base, ..Default::default() };
        let line = present_probe_line(&info, 1, "read_before_write", true, ring.display_refusal(base));
        assert!(line.ends_with("source=read_before_write held=true booked=unknown"), "{line}");
    }

    #[test]
    fn live_chain_a_reader_of_a_surface_a_skipped_draw_would_have_written_is_followed_to_the_draw() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let (b, w) = (BASE + 0x8000, BASE + 0x1000);
        // A skipped draw whose target is the surface B; then a dispatch that reads B (read_before_write) and would write W.
        call(&r, r.slot, Some(&at(crate::gpu::GFX, 0x100, 4)), first(name::LIVE_DRAW_NOT_RUN, 0x100), name::LIVE_DRAW_NOT_RUN, true, &[b], &[]);
        call(&r, r.slot, Some(&at(crate::gpu::GFX, 0x200, 9)), first(hole::READ_BEFORE_WRITE, b).map(|f| First { span: Some(Span::whole(b)), ..f }), "dispatch_not_run", true, &[], &[GuestRange { base: w, len: 0x80 }]);
        // The game's CPU reads W: the STOP names the dispatch, then the draw that wrote B, a command refused for its own reason.
        let line = stop_of(&r, &hooks, w);
        assert!(line.contains(&format!("writer q{} #9 program none refusal read_before_write", crate::gpu::GFX)), "{line}");
        assert!(line.contains(&format!("root q{} #4 program none live_draw_not_run (after 1 steps)", crate::gpu::GFX)), "{line}");
        assert!(line.contains(&format!("addr {b:#x}")) && line.contains(" > ") && line.contains(" would 0x") && line.contains("end root_refusal"), "{line}");
        assert!(line.ends_with("flip 5"), "{line}");
    }

    #[test]
    fn live_chain_a_surface_a_store_miss_dispatch_fetched_for_writing_names_that_dispatch_as_the_root() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let (b, w) = (BASE + 0x8000, BASE + 0x1000);
        call(&r, r.slot, Some(&at(crate::gpu::GFX, 0x300, 5)), first(hole::STORE_MISS, 0x300), "dispatch_not_run", true, &[b], &[]);
        call(&r, r.slot, Some(&at(crate::gpu::GFX, 0x400, 11)), first(hole::IMAGE_CONTENTS_UNPROVEN, b).map(|f| First { span: Some(Span::whole(b)), ..f }), "dispatch_not_run", true, &[], &[GuestRange { base: w, len: 0x80 }]);
        let line = stop_of(&r, &hooks, w);
        assert!(line.contains(&format!("root q{} #5 program none store_miss (after 1 steps)", crate::gpu::GFX)), "{line}");
        assert!(line.contains("end root_refusal"), "{line}");
    }

    #[test]
    fn live_chain_a_reader_of_a_surface_no_command_is_booked_for_ends_at_the_named_gap() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let (b, w) = (BASE + 0x8000, BASE + 0x1000);
        // Nothing booked a writer of B (a later write cleared it, or the book never held it): not a guess, a named end with the base.
        call(&r, r.slot, Some(&at(crate::gpu::GFX, 0x400, 11)), first(hole::READ_BEFORE_WRITE, b).map(|f| First { span: Some(Span::whole(b)), ..f }), "dispatch_not_run", true, &[], &[GuestRange { base: w, len: 0x80 }]);
        let line = stop_of(&r, &hooks, w);
        assert!(line.contains("(after 0 steps) chain ") && line.contains(&format!("end writer_unbooked {b:#x}")), "{line}");
    }

    #[test]
    fn live_dependency_draw_uses_the_refused_input_and_keeps_partial_mips_as_candidates() {
        let r = Rig::new(true);
        let sh = &r.queue.shared;
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let src = Span { base: BASE + 0x1000, lo: 0, hi: 3, first: 0, count: 1 };
        let dst = BASE + 0x2000;
        let cpu = BASE + 0x3000;
        let why = hole::READ_BEFORE_WRITE;
        let command = refusal_census::Command::Draw;
        let source = at(7, 0x90, 3);
        let prior = Unrun { cmd: source.seq, ..Unrun::default() };
        sh.book_command(&[Span { lo: 1, ..src }], &[], &prior, r.slot, &r.spine, Some(&source), command,
            first("source_refusal", source.packet), "skip", true, None);
        call(&r, r.slot, Some(&at(7, 0x98, 4)), first("unrelated_output", dst), "skip", true, &[dst], &[]);
        let reader = at(7, 0x100, 5);
        let first = Some(First { name: why, detail: None, span: None, addr: reader.packet, surface: dst });
        let image = DisplayRead { why, site: DisplayCheck::Direct("sample_bind"), span: src, bytes: None };
        for (i, capture, expected) in [
            (0, Some(image), "end writer_candidate"),
            (1, Some(DisplayRead { span: Span { hi: 0, ..src }, ..image }), "end writer_unbooked"),
            (2, Some(DisplayRead { why: hole::IMAGE_CONTENTS_UNPROVEN, ..image }), "end writer_input_unknown"),
        ] {
            let output = GuestRange { base: cpu + i * 4, len: 4 };
            let mut delta = Unrun { cmd: reader.seq, ..Unrun::default() };
            delta.note(output);
            let input = draw_read(reader, true, why, first, capture, None);
            sh.book_command(&[], &[], &delta, r.slot, &r.spine, Some(&reader), command, first, why, true, input);
            let line = stop_of(&r, &hooks, output.base);
            assert!(line.contains(expected) && !line.contains("unrelated_output"), "{line}");
            assert_eq!(line.contains("source_refusal"), i == 0, "{line}");
        }
        assert!(draw_read(reader, false, why, first, Some(image), None).is_none());
    }

    #[test]
    fn live_dependency_texture_memory_attributes_retained_buffer_bytes_after_wordbook_cut() {
        let r = Rig::new(true);
        let sh = &r.queue.shared;
        let base = BASE + 0x1000;
        let range = GuestRange { base, len: 8 };
        let output = GuestRange { base: base + 0x100, len: 4 };
        let span = Span { base, lo: 0, hi: 0, first: 0, count: 1 };
        let why = hole::READ_BEFORE_WRITE;

        let image = at(7, 0x80, 1);
        let mut delta = Unrun { cmd: image.seq, ..Unrun::default() };
        delta.note_image(range);
        sh.book_command(&[span], &[], &delta, r.slot, &r.spine, Some(&image), refusal_census::Command::Draw,
            first("image_source", base), "skip", true, None);
        let mut clean = Unrun::default();
        assert!(!UnrunBook::live_call(&sh.book, &mut clean).covers_memory(range));
        assert!(clean.live_texture_memory.get().is_none());

        let buffer = at(7, 0x90, 2);
        let mut delta = Unrun { cmd: buffer.seq, ..Unrun::default() };
        delta.note(GuestRange { base: base + 4, len: 4 });
        sh.book_command(&[], &[], &delta, r.slot, &r.spine, Some(&buffer), refusal_census::Command::Dispatch(2),
            first("buffer_source", base + 4), "skip", true, None);
        let stamp = sh.words.look(base + 4, 4).refused.unwrap().0;
        sh.flip();
        sh.words.cut_written(std::iter::once((base, base + 8)), r.spine.next_rseq());

        let mut adjacent = Unrun::default();
        assert!(!UnrunBook::live_call(&sh.book, &mut adjacent).covers_memory(GuestRange { base: base + 8, len: 4 }));
        assert!(adjacent.live_texture_memory.get().is_none());
        let reader = at(7, 0xa0, 3);
        let mut delta = Unrun { cmd: reader.seq, ..Unrun::default() };
        assert!(UnrunBook::live_call(&sh.book, &mut delta).covers_memory(range));
        delta.note(output);
        let h = first(why, base).map(|f| First { span: Some(span), ..f });
        sh.book_command(&[], &[], &delta, r.slot, &r.spine, Some(&reader), refusal_census::Command::Dispatch(3), h, "skip", true, None);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let line = stop_of(&r, &hooks, output.base);
        assert!(line.contains(&format!("texture_memory_issue={base:#x}+0x8 issue_buffer_overlap=true issue_first_buffer={stamp}(q7 #2) issue_unknown_writer=false issue_ranged_writer=false prepublish_wordbook_overlap=none")), "{line}");
        assert!(line.contains("root q7 #1 program none image_source"), "{line}");
    }

    #[test]
    fn live_dependency_cpu_stop_keeps_the_original_overwritten_image_candidate() {
        let mut ring = RefusedRing::default();
        let booked = Span { base: BASE, lo: 1, hi: 2, first: 3, count: 4 };
        let requested = Span { lo: 0, ..booked };
        let original = Refused {
            blocked_store: None,
            slot: 2,
            queue: 7,
            seq: 3,
            packet: 0x90,
            program: 0x1234,
            name: "original_refusal",
            detail: refusal_census::BookingDetail::default(),
            id: 0,
            addr: BASE,
            flip: 6,
            writer: None,
            would: None,
            ranges: 0,
            cause: None,
        };
        ring.book(None, original, &[booked]);
        let reader = Refused {
            slot: 3, queue: 8, seq: 4, name: hole::READ_BEFORE_WRITE,
            writer: ring.image_link(booked.base, Some(requested)), ..original
        };
        ring.book(Some(12), reader, &[]);
        ring.book(Some(13), Refused {
            seq: 5, name: refusal::INDIRECT_ARGS_UNRUN_WRITER, writer: Some(Link::Rseq(12)), ..reader
        }, &[]);
        let wait = Wait::UnrunWriter { rseq: 13, slot: 3 };
        let alive = stop_line(0, BASE + 0x100, 4, &wait, &ring, 6);
        assert!(alive.contains("root unknown (writer_candidate) (after 2 steps)"), "{alive}");
        assert!(alive.contains("q7 #3 program 0000000000001234 original_refusal"), "{alive}");
        assert!(!alive.contains("original_image_candidate="), "{alive}");

        ring.book(None, Refused {
            queue: 9, packet: 0x98, name: "replacement_refusal", ..original
        }, &[booked]);
        let lost = stop_line(0, BASE + 0x100, 4, &wait, &ring, 8);
        assert!(lost.contains("root unknown (writer_overwritten) (after 1 steps)"), "{lost}");
        assert!(lost.contains(&format!(
            "writer_evidence=image_overlap_candidate original_image_candidate=booking:1,base:{BASE:#x},queue:7,slot:2,seq:3,packet:0x90,program:0000000000001234,flip:6 end writer_overwritten"
        )), "{lost}");
        assert!(!lost.contains("replacement_refusal"), "{lost}");
        ring.clear_written(&booked);
        assert_eq!(stop_line(0, BASE + 0x100, 4, &wait, &ring, 8), lost);
    }

    /// The booking a reader's link named, displaced by a newer booking of the same part, keeps its own chain after the overwritten end:
    /// the main chain, its end and the root are unchanged. A recorded write over the part keeps nothing, nor does a displaced booking that
    /// no reader named.
    #[test]
    fn live_chain_keeps_a_displaced_linked_booking_as_evidence_after_the_overwritten_end() {
        let part = Span { base: BASE, lo: 0, hi: 0, first: 0, count: 1 };
        let writer = Refused { blocked_store: None, slot: 2, queue: 7, seq: 3, packet: 0x90, program: 0x1234, name: "original_refusal",
            detail: refusal_census::BookingDetail::default(), id: 0, addr: BASE, flip: 6, writer: None, would: None, ranges: 0, cause: None };
        let replacement = Refused { queue: 9, packet: 0x98, name: "replacement_refusal", ..writer };
        let stop = |replace: bool| {
            let mut ring = RefusedRing::default();
            ring.book(None, writer, &[part]);
            let reader = Refused { slot: 3, queue: 8, seq: 4, name: hole::READ_BEFORE_WRITE, writer: ring.image_link(part.base, Some(part)), ..writer };
            ring.book(Some(12), reader, &[]);
            if replace {
                ring.book(None, replacement, &[part]);
            } else {
                ring.clear_written(&part);
            }
            (stop_line(0, BASE, 4, &Wait::UnrunWriter { rseq: 12, slot: 3 }, &ring, 8), ring.retired.len())
        };
        let (kept, n) = stop(true);
        assert_eq!(n, 1);
        assert!(kept.contains("root unknown (writer_overwritten) (after 0 steps)"), "{kept}");
        assert!(kept.contains(" end writer_overwritten retired_chain=booking:1 q7 #3 program 0000000000001234 original_refusal"), "{kept}");
        assert!(kept.ends_with("end root_refusal flip 8") && !kept.contains("replacement_refusal"), "{kept}");
        let (cleared, n) = stop(false);
        assert_eq!(n, 0);
        assert!(cleared.contains("end writer_overwritten flip 8") && !cleared.contains("retired_chain="), "{cleared}");
        // No reader named the first booking: its replacement keeps nothing.
        let mut ring = RefusedRing::default();
        ring.book(None, writer, &[part]);
        ring.book(None, replacement, &[part]);
        assert!(ring.retired.is_empty() && ring.linked.is_empty());
    }

    /// The edge a refused image reader selected is copied at its denial: after a newer booking replaced the writer and `retired` lost its
    /// copy, the STOP line still names the writer's own refusal, cause, range, both spans and whether the booking covered the read, and
    /// the root stays unknown (the retired root is named beside it, never in its place). An edge that names another booking, or none,
    /// adds nothing, and a live (not overwritten) link adds nothing.
    #[test]
    fn live_cpu_stop_names_the_denial_edge_of_a_replaced_image_writer_without_the_retired_copy() {
        let booked = Span { base: BASE, lo: 1, hi: 2, first: 3, count: 4 };
        let original = Refused { blocked_store: None, slot: 2, queue: 7, seq: 3, packet: 0x90, program: 0x1234, name: "original_refusal",
            detail: refusal_census::BookingDetail::default(), id: 0, addr: BASE, flip: 6, writer: None,
            would: Some((BASE + 0x40, BASE + 0x240)), ranges: 2, cause: Some("target_msaa_extent") };
        let replacement = Refused { queue: 9, packet: 0x98, name: "replacement_refusal", would: None, cause: None, ..original };
        // `keep`: the booking number stamped on the kept edge's writer (1 is the booking the link names).
        let stop = |read: Span, keep: Option<u64>, replace: bool, drop_retired: bool| {
            let mut ring = RefusedRing::default();
            ring.book(None, original, &[booked]);
            let mut edge = ring.image_edge(booked.base, Some(read)).unwrap();
            let reader = Refused { slot: 3, queue: 8, seq: 4, name: hole::READ_BEFORE_WRITE, writer: ring.image_link(booked.base, Some(read)), ..original };
            ring.book(Some(12), reader, &[]);
            if let Some(id) = keep {
                edge.writer.id = id;
                let reader_id = ring.next_id;
                ring.keep_edge(reader_id, edge);
            }
            if replace {
                ring.book(None, replacement, &[booked]);
            }
            if drop_retired {
                ring.retired.clear();
            }
            stop_line(0, BASE, 4, &Wait::UnrunWriter { rseq: 12, slot: 3 }, &ring, 8)
        };
        let partial = Span { lo: 0, ..booked };
        let line = stop(partial, Some(1), true, true);
        assert!(line.contains("root unknown (writer_overwritten) (after 0 steps) retired_root=candidate booking:1 q7 #3 program 0000000000001234 original_refusal cause target_msaa_extent (after 0 steps)"), "{line}");
        assert!(line.contains(" end writer_overwritten retired_chain=booking:1 q7 #3 program 0000000000001234 original_refusal"), "{line}");
        assert!(line.contains(&format!(
            " image_edge=reader:2,booking:1,link:partial,base:{BASE:#x},booked:levels:1-2,layers:3+4,read:levels:0-2,layers:3+4,writer:q7 #3 program 0000000000001234 original_refusal cause target_msaa_extent would {:#x}+0x200 x2 addr {BASE:#x} flip 6",
            BASE + 0x40,
        )), "{line}");
        assert!(!line.contains("replacement_refusal"), "{line}");
        // A booking that covered the whole read says so.
        let line = stop(booked, Some(1), true, true);
        assert!(line.contains(" retired_root=covering_at_denial booking:1 q7 #3"), "{line}");
        assert!(line.contains(",link:covering,") && line.contains(",read:levels:1-2,layers:3+4,"), "{line}");
        // No edge, or one that names another booking: nothing is said and nothing is guessed.
        for keep in [None, Some(99)] {
            let line = stop(partial, keep, true, true);
            assert!(line.contains("root unknown (writer_overwritten) (after 0 steps) chain "), "{line}");
            assert!(!line.contains("image_edge=") && !line.contains("retired_root=") && !line.contains("retired_chain="), "{line}");
        }
        // The booking still in the book of surfaces is a candidate chain: no edge text.
        let line = stop(partial, Some(1), false, false);
        assert!(line.contains("root unknown (writer_candidate) (after 1 steps) chain "), "{line}");
        assert!(!line.contains("image_edge=") && !line.contains("retired_root="), "{line}");
    }

    #[test]
    fn live_image_edges_are_bounded_and_keep_the_newest_readers() {
        let mut ring = RefusedRing::default();
        let writer = Refused { blocked_store: None, slot: 0, queue: 7, seq: 1, packet: 0, program: 0, name: "w", detail: refusal_census::BookingDetail::default(),
            id: 1, addr: BASE, flip: 0, writer: None, would: None, ranges: 0, cause: None };
        let edge = ImageEdge { writer, booked: Span::whole(BASE), read: None, covers: false };
        for id in 1..=(EDGES_CAP as u64 + 1) {
            ring.keep_edge(id, edge);
        }
        assert_eq!(ring.edges.len(), EDGES_CAP);
        assert!(!ring.edges.contains_key(&1) && ring.edges.contains_key(&(EDGES_CAP as u64 + 1)));
    }

    /// A newer booking that only meets the read becomes the candidate link, and the older booking that covers all of the read would be lost
    /// behind it. The denial keeps that first covering producer apart, with its byte range, booking number and the book's generation, and
    /// its own chain, beside the candidate and for either end (a candidate still booked, or one a newer booking overwrote). Nothing is kept
    /// for a read without a span, a selection that covers the read itself, a read nothing covers, a covering booking a recorded write
    /// already ended, a cover that names another candidate, or a cover never kept; the cap keeps the newest readers.
    #[test]
    fn live_cpu_stop_keeps_the_first_covering_producer_beside_a_newer_partial_candidate() {
        let full = Span { base: BASE, lo: 0, hi: 2, first: 0, count: 4 };
        let part = Span { base: BASE, lo: 0, hi: 0, first: 0, count: 1 };
        let covering = Refused { blocked_store: None, slot: 2, queue: 7, seq: 3, packet: 0x90, program: 0x1234, name: "covering_refusal",
            detail: refusal_census::BookingDetail::default(), id: 0, addr: BASE, flip: 6, writer: None,
            would: Some((BASE + 0x40, BASE + 0x240)), ranges: 2, cause: Some("target_msaa_extent") };
        let partial = Refused { queue: 9, seq: 5, packet: 0x98, name: "partial_refusal", would: None, cause: None, ..covering };
        let replacement = Refused { queue: 10, packet: 0x99, name: "replacement_refusal", ..partial };
        // `cover_first`: the covering booking is made (booking 1) before the partial one. `selected`: the booking number the kept cover
        // claims to be the candidate of (the partial booking is 2 when the covering one exists).
        let stop = |read: Option<Span>, cover_first: bool, replace: bool, keep: bool, selected: Option<u64>| {
            let mut ring = RefusedRing::default();
            if cover_first {
                ring.book(None, covering, &[full]);
            }
            ring.book(None, partial, &[part]);
            let cover = ring.image_cover(BASE, read);
            let reader = Refused { slot: 3, queue: 8, seq: 4, name: hole::READ_BEFORE_WRITE, writer: ring.image_link(BASE, read), ..covering };
            ring.book(Some(12), reader, &[]);
            if let (true, Some(mut c)) = (keep, cover) {
                c.selected = selected.unwrap_or(c.selected);
                let reader_id = ring.next_id;
                ring.keep_cover(reader_id, c);
            }
            if replace {
                ring.book(None, replacement, &[part]);
            }
            (stop_line(0, BASE, 4, &Wait::UnrunWriter { rseq: 12, slot: 3 }, &ring, 8), cover.is_some())
        };
        let cover_text = format!(
            " image_cover=reader:3,booking:1,generation:2,selected:2,link:covering,base:{BASE:#x},booked:levels:0-2,layers:0+4,read:levels:0-2,layers:0+4,writer:q7 #3 program 0000000000001234 covering_refusal cause target_msaa_extent would {:#x}+0x200 x2 addr {BASE:#x} flip 6",
            BASE + 0x40,
        );
        for replace in [false, true] {
            let (line, found) = stop(Some(full), true, replace, true, None);
            assert!(found, "{line}");
            assert!(line.contains(&cover_text), "{replace}: {line}");
            assert!(line.contains(" cover_chain=booking:1 q7 #3 program 0000000000001234 covering_refusal"), "{replace}: {line}");
            // The candidate stays what the link selected: the newer partial booking, still unknown at its root.
            assert!(line.contains(if replace { "root unknown (writer_overwritten)" } else { "root unknown (writer_candidate)" }), "{replace}: {line}");
            assert!(line.contains("partial_refusal") && !line.contains("root q7 #3"), "{replace}: {line}");
        }
        // The kept cover is a copy: a recorded write that ends the covering booking afterwards leaves it.
        let mut ring = RefusedRing::default();
        ring.book(None, covering, &[full]);
        ring.book(None, partial, &[part]);
        let kept = ring.image_cover(BASE, Some(full)).unwrap();
        assert_eq!((kept.writer.id, kept.selected, kept.at, kept.writer.would), (1, 2, 2, covering.would));
        ring.clear_written(&full);
        assert!(ring.img.is_empty() && kept.writer.id == 1);
        assert!(ring.image_cover(BASE, Some(full)).is_none(), "an ended booking is no longer a cover");
        // Negative controls: the read named no span, nothing covers it, the selection covers it itself, the cover was not kept, or it
        // names another candidate.
        for (read, cover_first, keep, selected) in [
            (None, true, true, None),
            (Some(full), false, true, None),
            (Some(part), true, true, None),
            (Some(full), true, false, None),
            (Some(full), true, true, Some(99)),
        ] {
            let (line, _) = stop(read, cover_first, true, keep, selected);
            assert!(!line.contains("image_cover=") && !line.contains("cover_chain="), "{read:?} {cover_first} {keep} {selected:?}: {line}");
        }
        assert!(stop(None, true, false, true, None).1 == false && stop(Some(full), false, false, true, None).1 == false && stop(Some(part), true, false, true, None).1 == false);
    }

    #[test]
    fn live_covering_producers_are_bounded_and_keep_the_newest_readers() {
        let mut ring = RefusedRing::default();
        let writer = Refused { blocked_store: None, slot: 0, queue: 7, seq: 1, packet: 0, program: 0, name: "w", detail: refusal_census::BookingDetail::default(),
            id: 1, addr: BASE, flip: 0, writer: None, would: None, ranges: 0, cause: None };
        let cover = CoverKeep { writer, booked: Span::whole(BASE), read: Span::whole(BASE), selected: 2, at: 2 };
        for id in 1..=(COVERS_CAP as u64 + 1) {
            ring.keep_cover(id, cover);
        }
        assert_eq!(ring.covers.len(), COVERS_CAP);
        assert!(!ring.covers.contains_key(&1) && ring.covers.contains_key(&(COVERS_CAP as u64 + 1)));
    }

    #[test]
    fn live_dependency_draw_indirect_uses_the_checked_range_and_stamp() {
        let r = Rig::new(true);
        let sh = &r.queue.shared;
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let args = GuestRange { base: BASE + 0x2000, len: 0x20 };
        let cpu = BASE + 0x3000;
        let reader = at(7, 0x100, 5);
        let why = refusal::INDIRECT_ARGS_UNRUN_WRITER;
        let reader_hole = first(why, reader.packet);
        call(&r, r.slot, Some(&at(8, 0x88, 3)), first("actual_argument_writer", 0x88), "skip", true, &[],
            &[GuestRange { base: args.base + args.len - 4, len: 4 }]);
        let mut delta = Unrun { cmd: reader.seq, ..Unrun::default() };
        assert!(UnrunBook::live_call(&sh.book, &mut delta).covers(args));
        delta.note(GuestRange { base: cpu, len: 4 });
        let input = draw_read(reader, true, why, reader_hole, None, Some((why, args)));
        sh.book_command(&[], &[], &delta, r.slot, &r.spine, Some(&reader), refusal_census::Command::Draw, reader_hole, why, true, input);
        let line = stop_of(&r, &hooks, cpu);
        assert!(line.contains("root q8 #3 program none actual_argument_writer") && line.contains("+0x20 known=true"), "{line}");
        assert!(draw_read(reader, true, why, reader_hole, None, Some(("different_check", args))).is_none());
    }

    /// The book of writers keeps the levels and layers a writer was booked for: a reader that names a level is linked to the writer of that
    /// level, not to a later refusal of another level of the same surface; a recorded write that covers a booking ends it.
    #[test]
    fn live_chain_the_book_of_writers_carries_levels_and_layers_and_a_recorded_write_clears_its_link() {
        let rf = |id: u64| Refused { blocked_store: None, slot: 0, queue: 7, seq: id, packet: id, program: 0, name: name::LIVE_DRAW_NOT_RUN, detail: refusal_census::BookingDetail::default(), id, addr: 0x1000, flip: 1, writer: None, would: None, ranges: 0, cause: None };
        let mut ring = RefusedRing::default();
        let part = |lo: u32, hi: u32, first: u32, count: u32| Span { base: 0x7000, lo, hi, first, count };
        let lvl = |l: u32| Span { base: 0x7000, lo: l, hi: l, first: 0, count: 1 };
        ring.book(None, rf(0), &[part(0, 0, 0, 1)]); // booking 1: level 0, layer 0
        ring.book(None, rf(0), &[part(2, 2, 0, 1)]); // booking 2: level 2, layer 0
        let link = |l: Option<u32>| ring.image_link(0x7000, l.map(|l| Span { base: 0x7000, lo: l, hi: l, first: 0, count: 1 }));
        assert_eq!(link(Some(0)), Some(Link::Image { base: 0x7000, id: 1 }), "level 0 names the first writer, not the later refusal of level 2");
        assert_eq!(link(Some(2)), Some(Link::Image { base: 0x7000, id: 2 }));
        assert_eq!(link(Some(1)), None, "no booking holds level 1");
        assert!(matches!(link(None), Some(Link::ImageOverlapCandidate(ImageOverlapCandidate { base: 0x7000, id: 2, .. }))), "a reader that names no level gets the newest booking");
        // A recorded write over level 0, layer 0 ends booking 1 and nothing else; one over level 2 of layer 1 covers neither.
        ring.clear_written(&part(2, 2, 1, 1));
        assert_eq!(ring.image_link(0x7000, Some(lvl(2))), Some(Link::Image { base: 0x7000, id: 2 }));
        ring.clear_written(&part(0, 1, 0, 2));
        assert_eq!(ring.image_link(0x7000, Some(lvl(0))), None, "booking 1 is cleared");
        assert_eq!(ring.image_link(0x7000, Some(lvl(2))), Some(Link::Image { base: 0x7000, id: 2 }), "booking 2 stays: its level was not written");
        ring.clear_written(&Span::whole(0x7000));
        assert_eq!(ring.image_link(0x7000, None), None);
        assert!(ring.img.is_empty());
    }

    /// A reader names the levels and layers it read: the link goes to the newest booking whose part intersects them (a layer is matched, not
    /// only a level), and a recorded write clears only the part it covers: the rest of the booking still links.
    #[test]
    fn live_chain_a_reader_span_matches_layers_and_a_partial_write_clears_only_its_part() {
        let rf = |id: u64| Refused { blocked_store: None, slot: 0, queue: 7, seq: id, packet: id, program: 0, name: name::LIVE_DRAW_NOT_RUN, detail: refusal_census::BookingDetail::default(), id, addr: 0x1000, flip: 1, writer: None, would: None, ranges: 0, cause: None };
        let part = |lo: u32, hi: u32, first: u32, count: u32| Span { base: 0x7000, lo, hi, first, count };
        let mut ring = RefusedRing::default();
        ring.book(None, rf(0), &[part(0, 1, 0, 2)]); // booking 1: levels 0..1, layers 0 and 1
        ring.book(None, rf(0), &[part(0, 1, 2, 1)]); // booking 2: levels 0..1, layer 2
        let read = |lo, hi, first, count| ring.image_link(0x7000, Some(part(lo, hi, first, count)));
        assert_eq!(read(0, 0, 1, 1), Some(Link::Image { base: 0x7000, id: 1 }), "layer 1 is booking 1's, not the newer one's");
        assert_eq!(read(1, 1, 2, 1), Some(Link::Image { base: 0x7000, id: 2 }));
        assert!(matches!(read(0, 1, 0, 3), Some(Link::ImageOverlapCandidate(ImageOverlapCandidate { base: 0x7000, id: 2, .. }))), "a read of every layer meets both: the newest");
        assert_eq!(read(2, 3, 0, 3), None, "no booking holds levels 2..3");
        // A recorded write over level 0 of layer 1 only: booking 1 keeps level 1 of layer 1 and every level of layer 0.
        ring.clear_written(&part(0, 0, 1, 1));
        let read = |lo, hi, first, count| ring.image_link(0x7000, Some(part(lo, hi, first, count)));
        assert_eq!(read(0, 0, 1, 1), None, "the written part no longer links");
        assert_eq!(read(1, 1, 1, 1), Some(Link::Image { base: 0x7000, id: 1 }));
        assert_eq!(read(0, 0, 0, 1), Some(Link::Image { base: 0x7000, id: 1 }));
        // A chain still follows the id to the booked command.
        assert!(ring.img.get(&0x7000).is_some_and(|l| l.iter().filter(|(_, e)| e.id == 1).count() >= 2), "booking 1 is in parts");
        // More parts than the cap drop the oldest, counted.
        for i in 0..40u32 {
            ring.book(None, rf(0), &[part(5 + i, 5 + i, 0, 1)]);
        }
        let n = ring.img.get(&0x7000).map_or(0, Vec::len);
        assert!(n <= IMG_SPANS, "{n}");
        assert!(ring.img_dropped > 0);
    }

    #[test]
    fn live_chain_unknown_count_is_not_a_command_and_args_cover_all_three_words() {
        let r = Rig::new(true);
        let sh = &r.queue.shared;
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let (word, args, cpu) = (BASE + 0x1000, BASE + 0x2000, BASE + 0x3000);
        // Same slot, command 38. This is the descriptor writer, not the cause of a count of 38.
        call(&r, r.slot, Some(&at(64, 0x10, 38)), first("descriptor_writer", 0x10), "skip", true,
            &[], &[GuestRange { base: word, len: 4 }]);
        for seq in 100..138 {
            let mut d = Unrun { cmd: seq, ..Unrun::default() };
            d.raise("unknown_extent");
            sh.book_command(&[], &[], &d, r.slot, &r.spine, Some(&at(64, 0x20, seq)), refusal_census::Command::Draw,
                first("unknown_extent", 0x20), "skip", true, None);
        }
        let mut d = Unrun { cmd: 200, ..Unrun::default() };
        let count = UnrunBook::live_call(&sh.book, &mut d).refusal_count(false);
        assert_eq!(count, 38);
        d.note(GuestRange { base: args + 8, len: 4 });
        let read = First { name: refusal::UNRUN_WRITER_READ, detail: Some(count), addr: 0x30, surface: 0x30, span: None };
        sh.book_command(&[], &[], &d, r.slot, &r.spine, Some(&at(64, 0x30, 200)), refusal_census::Command::Dispatch(1), Some(read), "skip", true, None);
        let mut d = Unrun { cmd: 201, ..Unrun::default() };
        let mut book = UnrunBook::live_call(&sh.book, &mut d);
        let count = book.refusal_count(true);
        book.blocked_store_word(word);
        d.raise(refusal::UNRUN_WRITER_READ);
        let indirect = First { name: refusal::INDIRECT_ARGS_UNRUN_WRITER, detail: Some(count), addr: args, surface: args, span: None };
        sh.book_command(&[], &[], &d, r.slot, &r.spine, Some(&at(64, 0x40, 201)), refusal_census::Command::Dispatch(2), Some(indirect), "skip", true, None);
        let wait = hooks.wait_for_writers(cpu, 4);
        assert!(matches!(wait, Wait::UnknownWriter { .. }));
        let line = stop_line(0, cpu, 4, &wait, &sh.ring.lock(), 1);
        assert!(line.contains("root q64 #100 program none unknown_extent (after 2 steps)"), "{line}");
        assert!(line.contains("prepublish_refused=q64 #38"), "{line}");
        assert!(line.contains("first_unknown_rseq=Some("), "{line}");
        assert!(sh.flip());
        assert_eq!(hooks.wait_for_writers(cpu, 4), wait);
        assert!(matches!(hooks.wait_for_writers(args + 8, 4), Wait::UnrunWriter { .. }));
    }

    #[test]
    fn live_chain_issue_range_survives_a_flip_a_cut_and_a_later_writer() {
        let r = Rig::new(true);
        let sh = &r.queue.shared;
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let (a, w) = (BASE + 0x2000, BASE + 0x1000);
        let input = GuestRange { base: a, len: 0x40 };
        // First overlap is away from the first word. Its stamp must remain
        // available even after the current-flip entries and WordBook are gone.
        call(&r, r.slot, Some(&at(7, 0x10, 9)), first("earlier", 0x10), "skip", true, &[],
            &[GuestRange { base: a + 0x30, len: 4 }]);
        sh.flip();
        sh.words.cut_written([(a, a + 0x40)].into_iter(), u64::MAX);
        assert_eq!(sh.words.look(a, 0x40).refused, None);
        let mut d = Unrun { cmd: 12, ..Unrun::default() };
        let b = UnrunBook::live_call(&sh.book, &mut d);
        assert!(!b.covers(GuestRange { base: a, len: 4 }));
        assert!(b.covers(input));
        assert_eq!(b.writer(input), None);
        call(&r, r.slot, Some(&at(8, 0x20, 11)), first("later", 0x20), "skip", true, &[], &[input]);
        d.note(GuestRange { base: w, len: 0x40 });
        sh.book_command(&[], &[], &d, r.slot, &r.spine, Some(&at(7, 0x30, 12)), refusal_census::Command::Dispatch(1),
            first(refusal::UNRUN_WRITER_READ, a), "skip", true, None);
        let line = stop_of(&r, &hooks, w);
        assert!(line.contains("root q7 #9 program none earlier (after 1 steps)"), "{line}");
        assert!(line.contains(&format!("read={a:#x}+0x40 known=true")), "{line}");
        assert!(line.contains("(q8 #11)"), "{line}");
    }

    /// Two refused writers of a read's bytes, both published before the flip the read is issued after: the chain follows the first range
    /// stamp, and the word book's owners before the reader's publication say whether that writer still owns a byte. All bytes re-noted
    /// by the later writer: `overwritten`; part kept: `owns`; no later writer: no receipt.
    #[test]
    fn live_chain_prepublication_owners_name_an_overwritten_first_writer_and_keep_a_surviving_one() {
        let line_for = |later: Option<GuestRange>| {
            let r = Rig::new(true);
            let sh = &r.queue.shared;
            let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
            let (a, w) = (BASE + 0x2000, BASE + 0x1000);
            let input = GuestRange { base: a, len: 0x10 };
            call(&r, r.slot, Some(&at(7, 0x10, 9)), first("earlier", 0x10), "skip", true, &[], &[input]);
            if let Some(later) = later {
                call(&r, r.slot, Some(&at(8, 0x20, 11)), first("later", 0x20), "skip", true, &[], &[later]);
            }
            sh.flip();
            let mut d = Unrun { cmd: 12, ..Unrun::default() };
            assert!(UnrunBook::live_call(&sh.book, &mut d).covers(input));
            d.note(GuestRange { base: w, len: 0x40 });
            sh.book_command(&[], &[], &d, r.slot, &r.spine, Some(&at(7, 0x30, 12)), refusal_census::Command::Dispatch(1),
                first(refusal::UNRUN_WRITER_READ, a), "skip", true, None);
            stop_of(&r, &hooks, w)
        };
        let a = BASE + 0x2000;
        let line = line_for(Some(GuestRange { base: a, len: 0x10 }));
        assert!(line.contains("root q8 #11 program none later (after 1 steps)"), "{line}");
        assert!(line.contains("issue_earlier_chain=") && line.contains("q7 #9 program none earlier"), "{line}");
        assert!(line.contains(&format!("prepublish_owners={a:#x}+0x10:")), "{line}");
        assert!(line.contains("(q8 #11) owners_more=0 owned_scan=0x10/0x10/0x10 followed_prepublish=overwritten book_overflow=false book_changed=false"), "{line}");
        let line = line_for(Some(GuestRange { base: a + 8, len: 8 }));
        assert!(line.contains("root q7 #9 program none earlier (after 1 steps)"), "{line}");
        assert!(line.contains(&format!("(q7 #9),{:#x}+0x8:", a + 8)), "{line}");
        assert!(line.contains("(q8 #11) owners_more=0 owned_scan=0x10/0x10/0x10 followed_prepublish=owns"), "{line}");
        let line = line_for(None);
        assert!(line.contains("root q7 #9 program none earlier (after 1 steps)"), "{line}");
        assert!(!line.contains("prepublish_owners="), "{line}");
    }

    /// The owner scan at the word book: one note across word looks of an unaligned read is one segment, cut bytes are no one's, a fifth
    /// segment is counted past the four kept, and a read longer than the scan is never called overwritten.
    #[test]
    fn read_owners_scan_merges_words_names_cut_bytes_and_keeps_an_unscanned_tail_unproven() {
        use super::super::wordbook::WordBook;
        let read = GuestRange { base: BASE + 2, len: 0x10 };
        let book = |later: &[(u64, u64, u64)], cut: Option<(u64, u64)>| {
            let words = WordBook::default();
            words.note(BASE, BASE + 0x20, 5, 0);
            for &(s, e, rs) in later {
                words.note(s, e, rs, 1);
            }
            if let Some(c) = cut {
                words.cut_written([c].into_iter(), u64::MAX);
            }
            words
        };
        let o = ReadOwners::scan(&book(&[(BASE + 2, BASE + 0x12, 9)], None), read, Some(5));
        assert_eq!((o.segs, o.owned, o.scanned, o.followed_state()), ([Some((BASE + 2, BASE + 0x12, 9)), None, None, None], 0x10, 0x10, "overwritten"));
        let o = ReadOwners::scan(&book(&[(BASE + 8, BASE + 0xc, 9)], None), read, Some(5));
        assert_eq!(o.segs, [Some((BASE + 2, BASE + 8, 5)), Some((BASE + 8, BASE + 0xc, 9)), Some((BASE + 0xc, BASE + 0x12, 5)), None]);
        assert_eq!(o.followed_state(), "owns");
        let o = ReadOwners::scan(&book(&[], Some((BASE, BASE + 0x20))), read, Some(5));
        assert_eq!((o.owned, o.followed_state()), (0, "cut"));
        let o = ReadOwners::scan(&book(&[(BASE + 2, BASE + 0x12, 9)], Some((BASE + 0xa, BASE + 0x12))), read, Some(5));
        assert_eq!((o.owned, o.followed_state()), (8, "overwritten_or_cut"));
        let five: Vec<(u64, u64, u64)> = (0..5).map(|k| (BASE + 2 + 4 * k, BASE + 6 + 4 * k, 10 + k)).collect();
        let o = ReadOwners::scan(&book(&five, None), GuestRange { base: BASE + 2, len: 0x14 }, Some(5));
        assert_eq!((o.segs.iter().flatten().count(), o.more, o.followed_state()), (4, 1, "overwritten"));
        let o = ReadOwners::scan(&book(&[(BASE, BASE + 0x100, 9)], None), GuestRange { base: BASE, len: 0x100 }, Some(5));
        assert_eq!((o.scanned, o.owned, o.followed_state()), (OWNER_SCAN, OWNER_SCAN, "unproven"));
        assert_eq!(ReadOwners::scan(&book(&[], None), read, None).followed_state(), "unproven");
    }

    #[test]
    fn live_chain_issue_indirect_distinguishes_three_writers() {
        let r = Rig::new(true);
        let sh = &r.queue.shared;
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let (a, w) = (BASE + 0x2000, BASE + 0x1000);
        let args = GuestRange { base: a, len: 12 };
        for (queue, seq, base) in [(7, 20, a), (8, 9, a + 8), (7, 21, a)] {
            call(&r, r.slot, Some(&at(queue, 0x10, seq)), first("arg_writer", 0x10), "skip", true,
                &[], &[GuestRange { base, len: 4 }]);
        }
        let mut d = Unrun { cmd: 22, ..Unrun::default() };
        let mut b = UnrunBook::live_call(&sh.book, &mut d);
        assert!(b.covers(args));
        let count = b.refusal_count(true);
        assert_eq!(count, 0);
        d.note(GuestRange { base: w, len: 0x40 });
        let f = First { name: refusal::INDIRECT_ARGS_UNRUN_WRITER, detail: Some(count), addr: a, surface: a, span: None };
        sh.book_command(&[], &[], &d, r.slot, &r.spine, Some(&at(7, 0x30, 22)), refusal_census::Command::Dispatch(1), Some(f), "skip", true, None);
        let line = stop_of(&r, &hooks, w);
        assert!(line.contains("root q8 #9 program none arg_writer (after 1 steps)"), "{line}");
        assert!(line.contains("(q7 #20) issue_min_cmd="), "{line}");
        assert!(line.contains("(q8 #9) issue_unknown=none prepublish_latest="), "{line}");
        assert!(line.contains("(q7 #21)"), "{line}");
    }

    #[test]
    fn live_chain_issue_descriptor_unknown_is_captured_before_flip() {
        let r = Rig::new(true);
        let sh = &r.queue.shared;
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let input = GuestRange { base: BASE + 0x2000, len: 4 };
        let w = BASE + 0x1000;
        let mut d = Unrun { cmd: 9, ..Unrun::default() };
        d.raise("unknown_extent");
        sh.book_command(&[], &[], &d, r.slot, &r.spine, Some(&at(7, 0x10, 9)), refusal_census::Command::Draw,
            first("unknown_extent", 0x10), "skip", true, None);
        let mut d = Unrun { cmd: 12, ..Unrun::default() };
        let b = UnrunBook::live_call(&sh.book, &mut d);
        assert!(!b.book().unwrap().covers_known(input));
        assert!(b.covers(input));
        assert!(sh.flip());
        d.note(GuestRange { base: w, len: 0x40 });
        sh.book_command(&[], &[], &d, r.slot, &r.spine, Some(&at(7, 0x30, 12)), refusal_census::Command::Dispatch(1),
            first(refusal::UNRUN_WRITER_READ, input.base), "skip", true, None);
        let line = stop_of(&r, &hooks, w);
        assert!(line.contains("root q7 #9 program none unknown_extent (after 1 steps)"), "{line}");
        assert!(line.contains("known=false first_range=none issue_min_cmd=none issue_unknown="), "{line}");
    }

    #[test]
    fn live_chain_a_memory_reader_follows_the_exact_queue_slot_when_two_queues_share_a_command_number() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let (a, c, w) = (BASE + 0x2000, BASE + 0x3000, BASE + 0x1000);
        // Two commands of two queues, both numbered 9, each noted a range; the reader's detail is the number alone.
        call(&r, 0, Some(&at(1000, 0x10, 9)), first(hole::STORE_MISS, 0x10), "dispatch_not_run", true, &[], &[GuestRange { base: a, len: 0x80 }]);
        call(&r, 1, Some(&at(1001, 0x20, 9)), first(name::LIVE_DRAW_NOT_RUN, 0x20), name::LIVE_DRAW_NOT_RUN, true, &[], &[GuestRange { base: c, len: 0x80 }]);
        // The reader (slot 0, number 12) read C: its detail is 9, which the old search by number would give slot 0's command.
        let f = Some(First { name: refusal::UNRUN_WRITER_READ, detail: Some(9), span: None, addr: c, surface: c });
        call(&r, 0, Some(&at(1000, 0x30, 12)), f, "dispatch_not_run", true, &[], &[GuestRange { base: w, len: 0x80 }]);
        let line = stop_of(&r, &hooks, w);
        assert!(line.contains("root q1001 #9 program none live_draw_not_run (after 1 steps)"), "{line}");
    }

    #[test]
    fn live_chain_ends_are_named_for_an_evicted_writer_an_overwritten_one_a_cycle_a_long_chain_and_an_empty_ring() {
        let rf = |n: &'static str, id: u64, writer: Option<Link>| Refused { blocked_store: None, slot: 0, queue: 7, seq: id, packet: id, program: 0, name: n, detail: refusal_census::BookingDetail::default(), id, addr: 0x1000, flip: 1, writer, would: None, ranges: 0, cause: None };
        let mut ring = RefusedRing::default();
        // A writer that left the ring.
        assert_eq!(ring.walk(&rf(hole::READ_BEFORE_WRITE, 1, Some(Link::Rseq(999)))).end, End::Evicted);
        // A surface whose booked writer was replaced since: the book holds another booking number.
        ring.book(None, rf(name::LIVE_DRAW_NOT_RUN, 0, None), &[Span::whole(0x5000)]);
        let w = ring.walk(&rf(hole::READ_BEFORE_WRITE, 2, Some(Link::Image { base: 0x5000, id: 1 })));
        assert_eq!((w.end, w.steps.len()), (End::Root, 2), "the booking number matches: the draw is the root");
        assert_eq!(ring.walk(&rf(hole::READ_BEFORE_WRITE, 2, Some(Link::Image { base: 0x5000, id: 77 }))).end, End::Overwritten);
        assert_eq!(ring.walk(&rf(hole::READ_BEFORE_WRITE, 2, Some(Link::Image { base: 0x6000, id: 1 }))).end, End::Overwritten);
        // A reader that names no writer, and one whose writer is itself.
        assert_eq!(ring.walk(&rf(hole::READ_BEFORE_WRITE, 3, None)).end, End::Unlinked);
        ring.put(40, rf(hole::READ_BEFORE_WRITE, 40, Some(Link::Rseq(40))));
        assert_eq!(ring.walk(ring.get(40).unwrap()).end, End::Cycle);
        // A chain of readers longer than the limit is cut, not followed for ever.
        for k in 100..140u64 {
            ring.put(k, rf(hole::READ_BEFORE_WRITE, k, Some(Link::Rseq(k + 1))));
        }
        let w = ring.walk(ring.get(100).unwrap());
        assert_eq!(w.end, End::Limit);
        assert!(w.steps.len() <= MAX_CHAIN + 1, "{}", w.steps.len());
        // An empty ring: the STOP names the missing entry, it does not panic.
        let line = stop_line(0xa1f560, BASE, 0x40, &Wait::UnrunWriter { rseq: 1, slot: 0 }, &RefusedRing::default(), 2);
        assert!(line.contains("refusal unknown (not in the ring)") && line.contains("chain none") && line.ends_with("flip 2"), "{line}");
        // The ring forgets the oldest entry past its cap, with its index entry.
        let mut small = RefusedRing::default();
        for k in 0..(RING_CAP as u64 + 3) {
            small.put_for_probe(k, rf(name::LIVE_DRAW_NOT_RUN, k + 1, None), false);
        }
        assert_eq!((small.get(0).is_none(), small.get(RING_CAP as u64 + 2).is_some(), small.sizes().0), (true, true, RING_CAP));
    }

    #[test]
    fn live_chain_probe_retains_the_first_range_past_normal_eviction() {
        use super::super::issue::seam::LiveRead;
        let seen = LiveRead { range: GuestRange { base: BASE, len: 4 }, first: Some(1), detail_stamp: None, unknown: None, known: true };
        let first = Refused { blocked_store: None, slot: 0, queue: 7, seq: 1, packet: 1, program: 0, name: "earlier", detail: refusal_census::BookingDetail::default(),
            id: 1, addr: BASE, flip: 1, writer: None, would: Some((BASE, BASE + 4)), ranges: 1, cause: None };
        let latest = RING_CAP as u64 + 1;
        let reader = Refused { id: latest + 1, seq: latest + 1, name: refusal::UNRUN_WRITER_READ, flip: 2,
            writer: Some(Link::Read { seen, latest: Some(latest) }), ..first };
        let mut ring = RefusedRing::default();
        ring.put_for_probe(1, first, true);
        for id in 2..=latest {
            ring.put_for_probe(id, Refused { id, seq: id, name: "later", ..first }, true);
        }
        ring.put_for_probe(latest + 1, reader, true);
        let line = stop_line(0, BASE, 4, &Wait::UnknownWriter { rseq: latest + 1, slot: 0 }, &ring, 2);
        assert!(line.contains("root q7 #1 program none earlier (after 1 steps)"), "{line}");
        assert!(line.contains(&format!("prepublish_latest={latest}(q7 #{latest})")), "{line}");
        assert!(line.contains("end root_refusal"), "{line}");
    }

    /// The newest refused stamp before publication (`prepublish_latest`) can be another command than the one the main chain follows: its own
    /// bounded chain is appended after the main one, only then, and the main chain and root stay as they were.
    #[test]
    fn live_chain_latest_stamp_gets_its_own_chain_only_when_it_is_another_command() {
        use super::super::issue::seam::LiveRead;
        let first = Refused { blocked_store: None, slot: 0, queue: 7, seq: 1, packet: 1, program: 0, name: "first_refusal", detail: refusal_census::BookingDetail::default(),
            id: 1, addr: BASE, flip: 1, writer: None, would: Some((BASE, BASE + 4)), ranges: 1, cause: None };
        let later = Refused { id: 2, seq: 2, packet: 2, queue: 8, name: "latest_refusal", flip: 3, ..first };
        let line_for = |latest: Option<u64>, other: Refused| {
            let seen = LiveRead { range: GuestRange { base: BASE, len: 4 }, first: Some(1), detail_stamp: None, unknown: None, known: true };
            let reader = Refused { id: 3, seq: 3, packet: 3, queue: 9, name: refusal::UNRUN_WRITER_READ, flip: 4, writer: Some(Link::Read { seen, latest }), ..first };
            let mut ring = RefusedRing::default();
            ring.put_for_probe(1, first, false);
            ring.put_for_probe(2, other, false);
            ring.put_for_probe(3, reader, false);
            stop_line(0, BASE, 4, &Wait::UnknownWriter { rseq: 3, slot: 0 }, &ring, 4)
        };
        // Two earlier refusals: the main chain still ends at the first range's refusal, the later stamp's chain follows it.
        let line = line_for(Some(2), later);
        assert!(line.contains("root q7 #1 program none first_refusal (after 1 steps)"), "{line}");
        let alt = format!(" end root_refusal latest_chain=2 q8 #2 program none latest_refusal addr {BASE:#x} flip 3 would {BASE:#x}+0x4 x1 end root_refusal flip 4");
        assert!(line.contains(&alt), "{line}");
        assert_eq!(line.matches(" latest_chain=").count(), 1, "{line}");
        // Controls: the same command as the followed writer, an evicted stamp and no stamp add nothing.
        for latest in [Some(1), Some(99), None] {
            let line = line_for(latest, later);
            assert!(!line.contains("latest_chain="), "{line}");
            assert!(line.contains("first_refusal") && line.contains("end root_refusal flip 4"), "{line}");
        }
        // A later stamp whose own chain ends unbooked keeps the tail readable: the address moves ahead of `end <name>`.
        let unbooked = Refused { name: hole::READ_BEFORE_WRITE, writer: Some(Link::Unbooked { addr: 0x1234 }), ..later };
        let line = line_for(Some(2), unbooked);
        assert!(line.contains(" latest_chain=2 q8 #2 program none "), "{line}");
        assert!(line.contains(" latest_end_detail 0x1234 end writer_unbooked flip 4"), "{line}");
    }

    /// Production-shaped: two refused writers of a read's bytes, a flip that clears the issue-time log, and a cut that empties the word
    /// book, so neither `source_stamp` nor `prepublish_latest` can name the later writer. The issue-time receipt still does: it prints
    /// beside the main chain, which keeps the earliest writer, and a chain of its own follows only when that one publication owns every byte.
    #[test]
    fn live_chain_issue_latest_names_the_newest_whole_writer_across_a_flip_and_keeps_the_earliest() {
        let (a, w) = (BASE + 0x2000, BASE + 0x1000);
        let input = GuestRange { base: a, len: 0x10 };
        let line_for = |later: Option<GuestRange>| {
            let r = Rig::new(true);
            let sh = &r.queue.shared;
            let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
            call(&r, r.slot, Some(&at(7, 0x10, 9)), first("earlier", 0x10), "skip", true, &[], &[input]);
            if let Some(later) = later {
                call(&r, r.slot, Some(&at(8, 0x20, 11)), first("later", 0x20), "skip", true, &[], &[later]);
            }
            sh.flip();
            sh.words.cut_written([(a, a + 0x40)].into_iter(), u64::MAX);
            assert_eq!(sh.words.look(a, 0x40).refused, None);
            let mut d = Unrun { cmd: 12, ..Unrun::default() };
            assert!(UnrunBook::live_call(&sh.book, &mut d).covers(input), "the read stays blocked");
            d.note(GuestRange { base: w, len: 0x40 });
            sh.book_command(&[], &[], &d, r.slot, &r.spine, Some(&at(7, 0x30, 12)), refusal_census::Command::Dispatch(1),
                first(refusal::UNRUN_WRITER_READ, a), "skip", true, None);
            stop_of(&r, &hooks, w)
        };
        // The later writer owns every byte. Keep the earlier writer as evidence.
        let line = line_for(Some(input));
        assert!(line.contains("root q8 #11 program none later (after 1 steps)"), "{line}");
        assert!(line.contains("prepublish_latest=none"), "{line}");
        assert!(line.contains(&format!("(q8 #11) issue_latest_range={a:#x}+0x10 issue_latest_whole=true issue_latest_complete=true")), "{line}");
        assert!(line.contains(" issue_earlier_chain=") && line.contains(" q7 #9 program none earlier addr 0x10 "), "{line}");
        assert!(!line.contains(" latest_chain="), "{line}");
        // A later writer of part of the bytes: named, not whole, no chain of its own, the earliest writer still owns the rest.
        let line = line_for(Some(GuestRange { base: a + 8, len: 8 }));
        assert!(line.contains("root q7 #9 program none earlier (after 1 steps)"), "{line}");
        assert!(line.contains(&format!("(q8 #11) issue_latest_range={a:#x}+0x10 issue_latest_whole=false issue_latest_complete=true")), "{line}");
        assert!(!line.contains("issue_latest_chain="), "{line}");
        // Negative control: no later writer. The followed writer is the newest, so there is no receipt and no chain.
        let line = line_for(None);
        assert!(line.contains("root q7 #9 program none earlier (after 1 steps)"), "{line}");
        assert!(!line.contains("issue_latest"), "{line}");
    }

    /// The receipt names a writer's chain only when the record proves it: complete and whole, another command than the followed one or the
    /// one `prepublish_latest` already chains, held by the ring, over the read's own range. Every other shape prints the receipt alone.
    #[test]
    fn live_chain_issue_latest_receipt_adds_a_chain_only_when_proven() {
        use super::super::issue::seam::{LiveLatest, LiveRead};
        let range = GuestRange { base: BASE, len: 4 };
        let first = Refused { blocked_store: None, slot: 0, queue: 7, seq: 1, packet: 1, program: 0, name: "first_refusal", detail: refusal_census::BookingDetail::default(),
            id: 1, addr: BASE, flip: 1, writer: None, would: Some((BASE, BASE + 4)), ranges: 1, cause: None };
        let later = Refused { id: 2, seq: 2, packet: 2, queue: 8, name: "latest_refusal", flip: 3, ..first };
        let line_for = |prepublish: Option<u64>, receipt: LiveLatest| {
            let seen = LiveRead { range, first: Some(1), detail_stamp: None, unknown: None, known: true };
            let reader = Refused { id: 3, seq: 3, packet: 3, queue: 9, name: refusal::UNRUN_WRITER_READ, flip: 4,
                writer: Some(Link::Read { seen, latest: prepublish }), ..first };
            let mut ring = RefusedRing::default();
            ring.put_for_probe(1, first, false);
            ring.put_for_probe(2, later, false);
            ring.put_for_probe(3, reader, false);
            ring.issue_latest.insert(3, receipt);
            stop_line(0, BASE, 4, &Wait::UnknownWriter { rseq: 3, slot: 0 }, &ring, 4)
        };
        let proven = LiveLatest { range, stamp: Some(2), whole: true, complete: true };
        let line = line_for(None, proven);
        assert!(line.contains("root q8 #2 program none latest_refusal (after 1 steps)"), "{line}");
        assert!(line.contains(&format!("issue_latest=2(q8 #2) issue_latest_range={BASE:#x}+0x4 issue_latest_whole=true issue_latest_complete=true")), "{line}");
        assert!(line.contains("issue_earlier_chain=1 q7 #1 program none first_refusal"), "{line}");
        let line = line_for(Some(2), proven);
        assert_eq!((line.matches(" latest_chain=").count(), line.matches("issue_earlier_chain=").count()), (0, 1), "{line}");
        // Receipts that prove nothing print themselves and add no chain: partial, index lost (with or without a stamp), the followed writer,
        // a command the ring no longer holds, another range.
        for (receipt, text) in [
            (LiveLatest { whole: false, ..proven }, "issue_latest=2(q8 #2) "),
            (LiveLatest { stamp: None, whole: false, complete: false, ..proven }, "issue_latest=none "),
            (LiveLatest { complete: false, ..proven }, "issue_latest=2(q8 #2) "),
            (LiveLatest { stamp: Some(1), ..proven }, "issue_latest=1(q7 #1) "),
            (LiveLatest { stamp: Some(99), ..proven }, "issue_latest=99(evicted) "),
            (LiveLatest { range: GuestRange { base: BASE + 0x40, len: 4 }, ..proven }, "issue_latest=2(q8 #2) "),
        ] {
            let line = line_for(None, receipt);
            assert!(line.contains(text), "{line}");
            assert!(!line.contains("issue_earlier_chain="), "{line}");
            assert!(line.contains("root q7 #1 program none first_refusal (after 1 steps)") && line.contains("end root_refusal flip 4"), "{line}");
        }
    }

    #[test]
    fn live_chain_totals_lines_appear_only_past_the_line_cap() {
        let totals = HoleTotals(Mutex::new(BTreeMap::new()));
        let lines = AtomicU64::new(0);
        assert!(totals.take_line(1).is_none(), "no hole, no line");
        let wanted: Vec<bool> = ["a", "b", "a", "a", "b", "c"].into_iter().map(|n| hole_line_wanted(&lines, 3, &totals, n)).collect();
        assert_eq!(wanted, [true, true, true, false, false, false], "the first three holes have their own lines");
        assert_eq!(totals.take_line(9).as_deref(), Some("NFRAME LIVE holes flip 9 a=1 b=1 c=1"));
        assert!(totals.take_line(10).is_none(), "taken: the next flip prints nothing until more holes come");
    }

    /// FL6-13: the live hole line of a reader names its root once a key: the refused command's queue, number and rule name, the cause of a
    /// writer of unknown extent, or an explicit gap where no command is booked as the writer; a chain the ring cannot follow is named by its end.
    #[test]
    fn fixlive6b_the_root_line_names_the_refused_writer_its_rule_and_an_unbooked_input() {
        let rf = |n: &'static str, id: u64, writer: Option<Link>, cause: Option<&'static str>| Refused { blocked_store: None, slot: 0, queue: 7, seq: 1300 + id, packet: id, program: 0, name: n, detail: refusal_census::BookingDetail::default(), id, addr: 0x10f3d00000, flip: 1, writer, would: None, ranges: 0, cause };
        let mut ring = RefusedRing::default();
        // A writer refused for a rule of its own, with the cause that made it a writer of unknown extent; a reader of its surface links to it.
        ring.book(None, rf("buffer_swizzle_unsupported", 0, None, Some("stage_store_pointer")), &[Span::whole(0x10f3d00000)]);
        let mut reader = rf(hole::READ_BEFORE_WRITE, 9, None, None);
        reader.writer = ring.image_link(0x10f3d00000, Some(Span::whole(0x10f3d00000)));
        let line = root_line(&reader, &ring.walk(&reader));
        assert_eq!(line, "hole_root read_before_write 0x10f3d00000 q7 #1309 root q7 #1300 buffer_swizzle_unsupported cause stage_store_pointer steps 1");
        // A reader no command is booked as the writer of: no earlier writer can be inferred from the missing booking.
        reader.writer = Some(Link::Unbooked { addr: 0x10f1a00000 });
        let line = root_line(&reader, &ring.walk(&reader));
        assert!(line.contains("root unknown (no refused or skipped command is booked as the writer of 0x10f1a00000) steps 0"), "{line}");
        // A chain the ring cannot follow names how it ended, never a guess.
        reader.writer = Some(Link::Rseq(999));
        assert!(root_line(&reader, &ring.walk(&reader)).contains("root unknown (writer_evicted) steps 0"));
        // A CP operation (no game queue) is named by its slot.
        let mut cp = rf(name::LIVE_DRAW_NOT_RUN, 2, None, None);
        cp.queue = CP_QUEUE;
        ring.book(None, cp, &[Span::whole(0x5000)]);
        reader.writer = ring.image_link(0x5000, Some(Span::whole(0x5000)));
        assert!(root_line(&reader, &ring.walk(&reader)).contains("root slot0 live_draw_not_run steps 1"));
    }

    /// One line a (name, address) key; a key past a cap is counted by name, not written; a repeat is nothing.
    #[test]
    fn fixlive6b_a_root_line_is_written_once_a_key_and_the_caps_are_named() {
        let mut r = RootLines::default();
        assert_eq!(r.want(hole::READ_BEFORE_WRITE, 0x1000), RootWant::Print);
        assert_eq!(r.want(hole::READ_BEFORE_WRITE, 0x1000), RootWant::Seen);
        assert_eq!(r.want(hole::READ_BEFORE_WRITE, 0x2000), RootWant::Print);
        assert_eq!(r.want(hole::IMAGE_CONTENTS_UNPROVEN, 0x1000), RootWant::Print, "another name over the same address is another key");
        let mut r = RootLines::default();
        for k in 0..ROOT_LINES_MAX {
            assert_eq!(r.want(hole::READ_BEFORE_WRITE, k), RootWant::Print);
        }
        assert_eq!(r.want(hole::READ_BEFORE_WRITE, 1 << 40), RootWant::Capped("hole_root_line_capped"));
        assert_eq!(r.want(hole::READ_BEFORE_WRITE, 1 << 40), RootWant::Seen, "a capped key is counted once, not at every frame");
        let mut r = RootLines::default();
        for k in 0..ROOT_KEYS_MAX as u64 {
            r.seen.insert((hole::READ_BEFORE_WRITE, k));
        }
        assert_eq!(r.want(hole::READ_BEFORE_WRITE, 1 << 40), RootWant::Capped("hole_root_key_capped"));
    }

    #[test]
    fn live_chain_a_call_that_refused_nothing_books_nothing() {
        let r = Rig::new(true);
        // A dispatch that ran and fetched a surface for writing, noting nothing: no ring entry, no book entry.
        call(&r, r.slot, Some(&at(crate::gpu::GFX, 0x100, 4)), None, "dispatch_not_run", false, &[BASE + 0x8000], &[]);
        // A call that did nothing at all.
        call(&r, r.slot, Some(&at(crate::gpu::GFX, 0x101, 5)), None, "dispatch_not_run", false, &[], &[]);
        assert_eq!(r.queue.shared.ring.lock().sizes(), (0, 0, 0));
        // A skipped one books its surface, and only that.
        call(&r, r.slot, Some(&at(crate::gpu::GFX, 0x102, 6)), first(name::LIVE_DRAW_NOT_RUN, 0x102), name::LIVE_DRAW_NOT_RUN, true, &[BASE + 0x8000], &[]);
        assert_eq!(r.queue.shared.ring.lock().sizes(), (0, 1, 0));
    }

    #[test]
    fn live_hook_a_refused_dispatch_with_no_program_in_the_store_stops_the_read_and_names_it() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let a = BASE + 0x1000;
        let at = At { queue: crate::gpu::GFX, submit: 3, packet: 0x500, seq: 7 };
        let d = DispatchPacket { groups: Some([1, 1, 1]), indirect: None, initiator: crate::gpu::native_frame::compute::INITIATOR_COMPUTE_SHADER_EN, predicated: false };
        // The store has no such program (NoSlots, NoShaders): the dispatch is refused by name and may have written anywhere.
        let v = r.dispatch.lock().dispatch(&at, &d, 0xd07cc984c3426d63, &Regs::new());
        assert!(matches!(v, Verdict::Skip(_)), "{v:?}");
        let w = hooks.wait_for_writers(a, 0x40);
        let Wait::UnknownWriter { rseq, slot } = w else { panic!("{w:?}") };
        assert_eq!(slot, r.slot);
        assert_eq!(w.stop_name(), Some("cpu_read_of_unrun_output"));
        let line = stop_line(0xad91de, a, 0x40, &w, &r.queue.shared.ring.lock(), 3);
        assert!(line.contains(&format!("detail unknown_writer writer q{} #7 program d07cc984c3426d63 refusal ", crate::gpu::GFX)), "{line}");
        let refusal = r.queue.shared.ring.lock().get(rseq).map(|x| x.name).unwrap();
        assert!(!refusal.is_empty() && !line.contains("refusal none"), "{line}");
        r.queue.shared.flip();
        assert_eq!(hooks.wait_for_writers(a, 0x40), w);
    }

    #[test]
    fn live_hook_never_waits_for_the_readers_backlog_and_counts_the_read() {
        // L6: the game is ordered after the work whose completion it has seen, all of which a reader has taken. A submission a reader still
        // holds is not waited for (a stuck reader used to end the read `readback_reader_behind` after `gpu_stall`): the read is decided on
        // the work taken, and counted `cpu_read_backlog_untaken`.
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        let asked_to_wait = Arc::new(AtomicBool::new(false));
        let flag = asked_to_wait.clone();
        let stuck = Hooks::new(r.spine.clone(), r.arena.clone()).with_queues(
            Box::new(move |max| {
                if !max.is_zero() {
                    flag.store(true, Ordering::SeqCst);
                }
                false
            }),
            Box::new(|| 0),
        );
        let t = std::time::Instant::now();
        assert_eq!(stuck.wait_for_writers(a, 0x40), Wait::NoWriter);
        assert_eq!(stuck.wait_for_writers(a, 0x40), Wait::NoWriter);
        assert!(t.elapsed() < r.spine.cfg().gpu_stall, "a stuck reader costs the read no stall");
        assert!(!asked_to_wait.load(Ordering::SeqCst), "no catch-up with a wait is ever asked for");
        assert_eq!(stuck.backlog_untaken.load(Ordering::Relaxed), 2);
        assert_eq!((stuck.caught_waits.load(Ordering::Relaxed), stuck.behind.load(Ordering::Relaxed)), (0, 0));
        let row = stuck.row();
        assert!(row.contains("cpu_read_backlog_untaken=2") && row.contains("readback_reader_behind=0") && row.contains("hook_catch_up_waits=0"), "{row}");
        // The book's verdict is given at once, with the backlog still there (the note was made by a command a reader took).
        let rseq = note_over(&r, a, "live_cp_not_recorded");
        assert_eq!(stuck.wait_for_writers(a, 0x40), Wait::UnrunWriter { rseq, slot: r.slot });
        assert_eq!(stuck.backlog_untaken.load(Ordering::Relaxed), 3);
        // Must change nothing: readers that have taken everything are not counted, and the answer is the same.
        let caught = Hooks::new(r.spine.clone(), r.arena.clone()).with_queues(Box::new(|_| true), Box::new(|| 0));
        assert_eq!(caught.wait_for_writers(a + 0x1000, 0x40), Wait::NoWriter);
        assert_eq!(caught.backlog_untaken.load(Ordering::Relaxed), 0);
        assert!(caught.row().contains("cpu_read_backlog_untaken=0"));
    }

    #[test]
    fn display_proof_stop_only_a_copy_that_cannot_be_recorded_drops_the_flip() {
        // L1: a missing proof of the display image never drops the flip: every carried name, and the other names the ordered read refuses
        // with, are `Missing` (the copy is recorded from the engine's own image). Only the copy's own recording mismatch is `Cannot`.
        let mismatch = "display_copy_recording_mismatch";
        assert_eq!(DisplayProofStop::of(mismatch), DisplayProofStop::Cannot(mismatch));
        assert_eq!(DisplayProofStop::of(mismatch).why(), mismatch);
        for why in [
            hole::READ_BEFORE_WRITE, hole::IMAGE_CONTENTS_UNPROVEN, "resource_maps_pending", "present_source_dependency_pending",
            "display_source_version_missing", "display_source_view_incomplete", "display_source_image_required", "resource_writer_after_reader",
        ] {
            assert_eq!(DisplayProofStop::of(why), DisplayProofStop::Missing(why), "{why}");
            assert_eq!(DisplayProofStop::of(why).why(), why);
        }
        // Every name in the carried list is a missing proof, whatever it is called.
        for why in [
            "unrun_writer_read", "read_before_write", "image_contents_unproven", "color_attachment_load_unproven", "resource_maps_pending",
            "resource_alias_unproven", "resource_missing_backing", "resource_image_unknown", "present_display_unproven", "present_not_written",
            "draw_lookup_outputs_unproven", "texture_dcc", "target_htile", "parked_tail_unproven",
        ] {
            assert!(super::super::resolve::carries(why), "{why}");
            assert_eq!(DisplayProofStop::of(why), DisplayProofStop::Missing(why), "{why}");
        }
    }

    #[test]
    fn accepted_display_unproven_names_what_display_source_accepted_unproven() {
        // L3: the facts `display_source` judges, in its order: a colour load hole wins over an image no command wrote.
        assert_eq!(accepted_display_unproven(false, None), None, "a written, proven surface is not named");
        assert_eq!(accepted_display_unproven(true, None), Some("present_not_written"));
        assert_eq!(accepted_display_unproven(false, Some("read_before_write")), Some("read_before_write"));
        assert_eq!(accepted_display_unproven(true, Some("read_before_write")), Some("read_before_write"));
        // Any other hole name is the colour-load refusal, as `display_source` words it.
        assert_eq!(accepted_display_unproven(false, Some("image_contents_unproven")), Some(super::super::draw::refusal::COLOR_LOAD_UNPROVEN));
        assert_eq!(accepted_display_unproven(true, Some("color_attachment_load_unproven")), Some(super::super::draw::refusal::COLOR_LOAD_UNPROVEN));
    }

    #[test]
    fn live_hook_with_a_backlog_still_waits_for_a_recorded_native_writer() {
        // L6 must-change-nothing: rule b) stays. A recorded native writer of the range is waited for until its batch is done, with or
        // without a backlog on the readers.
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone()).with_queues(Box::new(|_| false), Box::new(|| 0));
        let a = BASE + 0x1000;
        r.queue.rec.lock().buffer_use(r.buf(a, 0x80), Use::Write);
        // Nobody completes it: the hook gives up after the stall, by name (the writer is the reason, not the backlog).
        assert_eq!(hooks.wait_for_writers(a, 0x40), Wait::TimedOut);
        // The device completes it: the hook sees it done and answers Done.
        let _pump = Pump::start(&r.fake, &r.spine);
        r.spine.end_submission(r.slot, 1, true).unwrap();
        assert_eq!(hooks.wait_for_writers(a, 0x40), Wait::Done);
        assert_eq!(hooks.wait_for_writers(a, 0x40), Wait::NoWriter, "a finished writer is dropped from the table");
        assert_eq!(hooks.backlog_untaken.load(Ordering::Relaxed), 3);
        assert_eq!(hooks.waits.load(Ordering::Relaxed), 2, "the two reads with a writer waited for its batch");
        assert!(hooks.row().contains("readback_wait_timeout=1"));
    }

    #[test]
    fn mask_word_stop_separates_the_cpu_word_and_the_blocked_store() {
        let r = Rig::new(true);
        let mut hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        hooks.mask_word_stop = true;
        let cpu = BASE + 0x1000;
        let store = cpu + 0x100;
        let slot = r.slot;
        r.arena.words.note(store, store + 4, 8, slot);
        r.arena.words.raise(slot, 13);
        r.arena.note_cp_words(&[(cpu, 0)], slot, 2);
        let stop = hooks.wait_for_writers(cpu, 4);
        assert_eq!(stop, Wait::UnknownWriter { rseq: 13, slot });
        let witness = mask_word_stop::take(cpu, 4, stop).expect("exact STOP witness");
        let writer = Refused {
            blocked_store: Some((store, Some(8))), slot, queue: 7, seq: 13, packet: 4,
            program: 7, name: refusal::UNRUN_WRITER_READ, detail: refusal_census::BookingDetail::default(), id: 13,
            addr: store, flip: 1, writer: Some(Link::Read {
                seen: super::super::issue::seam::LiveRead {
                    range: GuestRange { base: store, len: 4 }, first: Some(6),
                    detail_stamp: None, unknown: Some(7), known: true,
                },
                latest: Some(8),
            }), would: None, ranges: 0, cause: None,
        };
        let line = witness.line(0, Some(&writer));
        assert!(line.contains("notes=[]"), "{line}");
        assert!(line.contains(&format!("completed_gpu_waits={:?}", [0; MAX_QUEUES])), "{line}");
        assert!(line.contains("batch=2"), "{line}");
        assert!(line.contains("input_first=Some(6) input_issue_detail=None input_issue_unknown=Some(7) input_prepublish_latest=Some(8)"), "{line}");
        assert!(line.contains(&format!("store_word={store:#x} store_word_va=disjoint store_blocker=Some(8)")), "{line}");
        assert!(mask_word_stop::take(cpu, 4, stop).is_none(), "witness leaves the thread once");
    }

    #[test]
    fn mask_word_stop_preserves_disabled_and_bounded_verdicts() {
        let r = Rig::new(true);
        let mut hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        hooks.mask_word_stop = false;
        let word = BASE + 0x1000;
        let slot = r.slot;
        r.arena.words.note(word + 3, word + 4, 8, slot);
        r.arena.words.raise(slot, 13);
        let bounded = Wait::UnrunWriter { rseq: 8, slot };
        assert_eq!(hooks.wait_for_writers(word, 4), bounded);
        assert!(mask_word_stop::take(word, 4, bounded).is_none());
        hooks.mask_word_stop = true;
        assert_eq!(hooks.wait_for_writers(word, 4), bounded, "the bounded refusal still wins");
        let witness = mask_word_stop::take(word, 4, bounded).expect("bounded STOP witness");
        assert!(witness.line(0, None).contains("refusal_stamp=bounded"));
        r.queue.shared.flip();
        assert_eq!(hooks.wait_for_writers(word + 4, 4), Wait::UnknownWriter { rseq: 13, slot });
    }

    #[test]
    fn live_hook_an_unknown_writer_raised_since_the_flip_is_a_stop_with_that_detail() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let a = BASE + 0x1000;
        let stamp = r.spine.next_rseq();
        r.arena.words.raise(r.slot, stamp);
        let w = hooks.wait_for_writers(a + 0x9000, 0x40);
        assert_eq!(w, Wait::UnknownWriter { rseq: stamp, slot: r.slot });
        let line = stop_line(0xa20cae, a, 0x40, &w, &r.queue.shared.ring.lock(), 1);
        assert!(line.contains("detail unknown_writer"), "{line}");
        r.queue.shared.flip();
        assert_eq!(hooks.wait_for_writers(a + 0x9000, 0x40), w);
    }

    #[test]
    fn live_hook_a_timeout_is_a_stop_and_the_session_ends_with_no_value_for_the_game() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let a = BASE + 0x1000;
        r.queue.rec.lock().buffer_use(r.buf(a, 0x80), Use::Write);
        let w = hooks.wait_for_writers(a, 0x40);
        assert_eq!(w, Wait::TimedOut);
        assert_eq!(w.stop_name(), Some("readback_wait_timeout"));
        // The refusal ends the session: in a test build the end is a panic that carries the report; the call never returns.
        let counts = CpuReadCounts::new();
        let caught = std::panic::catch_unwind(|| cpu_read_unrun(&counts, 0xa1f020, 0x4_0000_1000, 0x40, Wait::TimedOut, true));
        let msg = *caught.expect_err("the diagnosis switch returned").downcast::<String>().unwrap();
        assert!(msg.starts_with("NFRAME LIVE STOP readback_wait_timeout site eboot+0xa1f020 range 0x400001000+0x40"), "{msg}");
        assert_eq!(counts.counts(), [0, 1, 0]);
    }

    #[test]
    fn cpu_read_unrun_returns_to_the_caller_and_counts_one_by_name() {
        // G485: a CPU read of unrun GPU output logs and carries on. Every wait outcome that was a STOP comes back, and each is counted by its own name.
        let counts = CpuReadCounts::new();
        for wait in [Wait::UnrunWriter { rseq: 3, slot: 0 }, Wait::UnknownWriter { rseq: 4, slot: 0 }, Wait::ResourceRefused("resource_cpu_dependency_pending")] {
            cpu_read_unrun(&counts, 0xa1f020, 0x4_0000_1000, 0x40, wait, false);
        }
        cpu_read_unrun(&counts, 0xa1f020, 0x4_0000_1000, 0x40, Wait::TimedOut, false);
        cpu_read_unrun(&counts, 0xa1f020, 0x4_0000_1000, 0x40, Wait::ReaderBehind, false);
        cpu_read_unrun(&counts, 0xa1f020, 0x4_0000_1000, 0x40, Wait::ReaderBehind, false);
        assert_eq!(counts.counts(), [3, 1, 2]);
        assert_eq!(counts.row(), "cpu_read_unrun=6 cpu_read_unrun_writer=3 cpu_read_unrun_timeout=1 cpu_read_unrun_reader_behind=2");
        // The caller's type gives the value: nothing, or the cull-read walk's "nothing pending" code.
        let nothing: () = refuse_cpu_read(0xa1f020, 0x4_0000_1000, 0x40, Wait::ReaderBehind);
        let walk: Option<u64> = refuse_cpu_read(0xa1f020, 0x4_0000_1000, 0x40, Wait::ReaderBehind);
        assert_eq!(nothing, ());
        assert_eq!(walk, Some(crate::gpu::native_observe::visibility::NO_PENDING));
    }

    #[test]
    fn cpu_read_unrun_logs_the_first_reads_of_a_name_and_then_the_powers_of_two() {
        // Counted always; a line (and the ring lock) only for the first CPU_READ_LINES_FIRST of a name and then every power of two.
        let loud = |seen: u64| seen <= CPU_READ_LINES_FIRST || seen.is_power_of_two();
        let lines: Vec<u64> = (1..=70).filter(|&n| loud(n)).collect();
        assert_eq!(lines, [1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64]);
        // Nothing was seen for another name: its count starts at one.
        let counts = CpuReadCounts::new();
        assert_eq!(counts.note(name::READBACK_WAIT_TIMEOUT), 1);
        assert_eq!(counts.note(name::READBACK_WAIT_TIMEOUT), 2);
        assert_eq!(counts.note(name::CPU_READ_OF_UNRUN_OUTPUT), 1);
    }

    #[test]
    fn live_hook_the_cached_verdict_answers_while_nothing_changed_and_not_after() {
        let r = Rig::new(true);
        let subs = Arc::new(AtomicU64::new(5));
        let s = subs.clone();
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone()).with_queues(Box::new(|_| true), Box::new(move || s.load(Ordering::SeqCst)));
        let a = BASE + 0x1000;
        assert_eq!(hooks.wait_for_writers_cached(a, 0x100), Wait::NoWriter);
        assert_eq!(hooks.cached.load(Ordering::Relaxed), 0);
        for _ in 0..10 {
            assert_eq!(hooks.wait_for_writers_cached(a, 0x100), Wait::NoWriter);
        }
        assert_eq!(hooks.cached.load(Ordering::Relaxed), 10);
        assert_eq!(hooks.calls.load(Ordering::Relaxed), 1, "ten reads answered from the slot, one check made");
        // A submission the game made since: checked again (the readers may not have taken it).
        subs.store(6, Ordering::SeqCst);
        assert_eq!(hooks.wait_for_writers_cached(a, 0x100), Wait::NoWriter);
        assert_eq!(hooks.calls.load(Ordering::Relaxed), 2);
        // A native write the arena was told of: checked again, and it is a writer now.
        r.queue.rec.lock().buffer_use(r.buf(a, 0x80), Use::Write);
        assert_eq!(hooks.wait_for_writers_cached(a, 0x100), Wait::TimedOut);
        // A note: checked again, and it is a STOP.
        let r2 = Rig::new(true);
        let h2 = Hooks::new(r2.spine.clone(), r2.arena.clone());
        assert_eq!(h2.wait_for_writers_cached(a, 0x100), Wait::NoWriter);
        let rseq = note_over(&r2, a, "live_cp_not_recorded");
        assert_eq!(h2.wait_for_writers_cached(a, 0x100), Wait::UnrunWriter { rseq, slot: r2.slot });
        // (Only a clean verdict is kept.)
        assert_eq!(h2.wait_for_writers_cached(a, 0x100), Wait::UnrunWriter { rseq, slot: r2.slot });
        assert_eq!(h2.cached.load(Ordering::Relaxed), 0);
    }

    /// The cost of the rule when it has nothing to do, measured here (debug build: an upper bound; the lead's boot row reports the real
    /// numbers `hook_calls`, `hook_slow`, `hook_slow_us`): `cargo test live_hook_cost -- --nocapture --ignored`.
    #[test]
    #[ignore]
    fn live_hook_cost_when_nothing_is_pending() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let a = BASE + 0x1000;
        let n = 1_000_000u64;
        let t = std::time::Instant::now();
        for k in 0..n {
            assert_eq!(hooks.wait_for_writers(a + (k & 0xff) * 0x100, 0x100), Wait::NoWriter);
        }
        let plain = t.elapsed();
        let t = std::time::Instant::now();
        for _ in 0..n {
            assert_eq!(hooks.wait_for_writers_cached(a, 0x100), Wait::NoWriter);
        }
        let cached = t.elapsed();
        note_over(&r, a + 0x10_0000, "live_cp_not_recorded");
        let t = std::time::Instant::now();
        for k in 0..n {
            assert_eq!(hooks.wait_for_writers(a + (k & 0xff) * 0x100, 0x100), Wait::NoWriter);
        }
        let with_notes = t.elapsed();
        eprintln!(
            "LIVE HOOK COST ns per call: empty book {:.1}, cached verdict {:.1}, one note elsewhere in the book {:.1} ({n} calls each)",
            plain.as_nanos() as f64 / n as f64,
            cached.as_nanos() as f64 / n as f64,
            with_notes.as_nanos() as f64 / n as f64
        );
    }

    // ---- L2: a write through an address no range names books the whole arena (`Recorder::write_unbounded`'s `follow`) ----

    /// Vulkan, "Host Access": the host sees a device write only once the work has completed. Every word of the arena is pending after a
    /// write that names no range, and only until the batch's value passes. Covers the table itself (the arena-wide entry's every query).
    #[test]
    fn live_unbounded_arena_mem_entry_covers_every_word_until_its_batch_is_done() {
        let mut m = Mem::default();
        m.note_gpu_arena(0, 4);
        for r in [GuestRange { base: 0, len: 4 }, GuestRange { base: 0x1000, len: 16 }, GuestRange { base: 0x7fff_ffff_f000, len: 8 }] {
            assert!(m.gpu_overlaps(r.base, r.base + r.len), "{r:?}");
            assert_eq!(m.writers(r.base, r.base + r.len), vec![(0, 4)]);
            assert_eq!(m.apply(r, &mut [0u8; 16][..r.len as usize]), Err(name::DESC_BLOCK_GPU_WRITTEN), "{r:?}");
        }
        // One entry for each (queue, batch): a repeat moves the stamp only; another batch or queue is another entry.
        m.note_gpu_arena(0, 4);
        assert_eq!(m.pending(), (1, 0));
        m.note_gpu_arena(0, 5);
        m.note_gpu_arena(1, 4);
        assert_eq!(m.pending(), (3, 0));
        let mut w = m.writers(0x5000, 0x5004);
        w.sort();
        assert_eq!(w, vec![(0, 5), (1, 4)], "the newest batch of each queue");
        // A CP word noted after the write answers its own word; the rest of the arena stays refused. One noted before does not.
        let mut m = Mem::default();
        m.note_cp(&[(0x1000, 9)], 0, 4);
        m.note_gpu_arena(0, 4);
        m.note_cp(&[(0x1004, 7)], 0, 4);
        let r = GuestRange { base: 0x1000, len: 8 };
        assert_eq!(m.apply(r, &mut [0u8; 8]), Err(name::DESC_BLOCK_GPU_WRITTEN), "the older word does not answer");
        assert_eq!(m.apply(GuestRange { base: 0x1004, len: 4 }, &mut [0u8; 4]), Ok(()), "the newer word does");
        // Finished batches are dropped, each queue by its own count.
        let mut m = Mem::default();
        m.note_gpu_arena(0, 4);
        m.note_gpu_arena(1, 9);
        m.prune(&|s| if s == 0 { 4 } else { 8 });
        assert_eq!(m.writers(0x10, 0x20), vec![(1, 9)]);
        m.prune(&|_| 9);
        assert_eq!(m.pending(), (0, 0));
        assert_eq!(m.apply(GuestRange { base: 0x10, len: 4 }, &mut [0u8; 4]), Ok(()));
    }

    #[test]
    fn live_alias_arena_observation_separates_reservations_from_persistent_writes() {
        let mut mem = Mem::default();
        let clip = GuestRange { base: 0x1003, len: 5 };
        mem.note_gpu(GuestRange { base: 0x1000, len: 4 }, 0, 7);
        mem.note_gpu(GuestRange { base: 0x1008, len: 4 }, 0, 7);
        mem.note_cp(&[(0x1000, 0), (0x1008, 0)], 1, 9);

        let obs = mem.observe_alias_arena(clip);
        assert_eq!(obs.ranged, 1);
        assert_eq!(obs.ranged_sample, [(0x1003, 0x1004, 0, 7, 1)]);
        assert_eq!(obs.cp_sample, [(0x1000, 1, 9, 3)]);
        assert_eq!(obs.cp, 1);
        assert!(obs.device_wrote);

        mem.prune(&|_| u64::MAX);
        let retired = mem.observe_alias_arena(clip);
        assert_eq!((retired.ranged, retired.cp), (0, 0));
        assert!(retired.device_wrote);
        assert!(!mem.observe_alias_arena(GuestRange { base: 0x1004, len: 4 }).device_wrote);
    }

    #[test]
    fn live_arena_stencil_copy_rejects_newer_pending_writes() {
        let mut m = Mem::default();
        let (start, end) = (0x1000, 0x1100);
        m.note_gpu(GuestRange { base: start, len: end - start }, 0, 4);
        let copied = m.stencil_copy_stamp();
        assert!(m.stencil_copy_current(start, end, copied));

        m.note_gpu(GuestRange { base: end, len: 1 }, 0, 4);
        assert!(m.stencil_copy_current(start, end, copied));
        m.note_gpu(GuestRange { base: start + 8, len: 1 }, 0, 4);
        assert!(!m.stencil_copy_current(start, end, copied));
        let recopied = m.stencil_copy_stamp();
        assert!(m.stencil_copy_current(start, end, recopied));

        m.note_gpu_arena(1, 5);
        assert!(!m.stencil_copy_current(start, end, m.stencil_copy_stamp()));
    }

    /// ALIAS-07c: a range device work wrote stays in the device-written record after its batch is done (the pending table drops it, and the CPU then
    /// sees the device's bytes: Vulkan "Host Access"); a range it never wrote stays clear; a write that names no range makes every range count; the
    /// record is bounded (past `DEVICE_WROTE_CAP` ranges it becomes "any word", counted).
    #[test]
    fn live_arena_device_wrote_outlives_the_publish_and_refuses_the_cover_fetch() {
        let mut m = Mem::default();
        m.note_gpu(GuestRange { base: 0x1000, len: 0x100 }, 0, 4);
        m.note_gpu(GuestRange { base: 0x1100, len: 0x100 }, 1, 9);
        m.note_gpu(GuestRange { base: 0x4000, len: 4 }, 0, 4);
        assert!(m.gpu_overlaps(0x1000, 0x1004) && m.device_wrote(0x1000, 0x1004));
        // The batches are done: nothing is pending, the record stays.
        m.prune(&|_| 100);
        assert!(!m.gpu_overlaps(0x1000, 0x1004), "no pending write");
        assert!(m.device_wrote(0x1000, 0x1004) && m.device_wrote(0x11ff, 0x1200) && m.device_wrote(0x4000, 0x4004));
        assert!(m.device_wrote(0x0ff0, 0x1001), "a range that meets the first byte");
        assert!(!m.device_wrote(0x0ff0, 0x1000) && !m.device_wrote(0x1200, 0x4000) && !m.device_wrote(0x4004, 0x5000), "the bytes the device never wrote");
        // Adjacent and overlapping writes are one range (the record stays small).
        assert_eq!(m.device.len(), 2);
        // A write that names no range: every range counts, from then on.
        let mut w = Mem::default();
        assert!(!w.device_wrote(0, u64::MAX));
        w.note_gpu_arena(0, 4);
        w.prune(&|_| 100);
        assert!(w.device_wrote(0x5000, 0x5004) && w.device_wrote(0, 4));
        // The cap: one more range than the table holds makes the record "any word", counted, never a silent drop.
        let mut c = Mem::default();
        for i in 0..=DEVICE_WROTE_CAP as u64 {
            c.note_gpu(GuestRange { base: 0x10_0000 + i * 0x100, len: 4 }, 0, 4);
        }
        assert_eq!(c.device_overflow, 1);
        assert!(c.device_wrote(0x9000_0000, 0x9000_0004), "past the cap every range counts");
    }

    /// The live arena answers `Arena::device_wrote` from the record, and the strict arena's default is `gpu_written` (a replay's arena scopes
    /// its writes to the frame): a range the arena wrote and published is `device_wrote` but not `gpu_written`.
    #[test]
    fn live_arena_device_wrote_answers_after_the_batch_is_done_and_the_default_is_gpu_written() {
        let r = Rig::new(true);
        let range = GuestRange { base: BASE + 0x2000, len: 0x40 };
        let other = GuestRange { base: BASE + 0x6000, len: 0x40 };
        assert!(!Arena::device_wrote(&*r.arena, range));
        // A recorded write (the same path as `live_label_is_not_written_while_the_batch_is_not_done`), its batch closed and submitted.
        r.queue.rec.lock().buffer_use(r.buf(BASE + 0x2000, 0x40), Use::Write);
        assert!(Arena::device_wrote(&*r.arena, range) && Arena::gpu_written(&*r.arena, range));
        r.spine.release(r.slot, vec![Effect::Label { addr: LABEL, value: 9, wide: false }]).unwrap();
        r.spine.end_submission(r.slot, 1, true).unwrap();
        r.spine.step(std::time::Instant::now());
        assert!(Arena::gpu_written(&*r.arena, range), "the batch is not done yet");
        // The batch completes: the pending write is dropped; the record is not.
        r.fake.complete_all();
        r.spine.step(std::time::Instant::now());
        assert!(!Arena::gpu_written(&*r.arena, range), "published: nothing pending");
        assert!(Arena::device_wrote(&*r.arena, range), "but the CPU view of it is the device's");
        assert!(!Arena::device_wrote(&*r.arena, other));
    }

    /// With `follow`: after the recorder's write_unbounded a CPU read of any arena word waits for the batch (the arena refuses it, a hook
    /// waits, `gpu_written` says the word is the device's) and not after it.
    #[test]
    fn live_unbounded_arena_follow_makes_every_cpu_read_wait_for_the_batch() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let (near, far) = (BASE + 0x1000, BASE + 0x40_0000);
        let mut out = [0u8; 4];
        assert_eq!(r.arena.read(GuestRange { base: far, len: 4 }, &mut out), Ok(()));
        assert_eq!(hooks.wait_for_writers(far, 4), Wait::NoWriter);
        let value = r.spine.open_value(r.slot);
        r.queue.rec.lock().write_unbounded(true);
        assert_eq!(r.arena.pending().0, 1);
        for a in [near, far, BASE] {
            assert_eq!(r.arena.read(GuestRange { base: a, len: 4 }, &mut out), Err(name::DESC_BLOCK_GPU_WRITTEN), "{a:#x}");
            assert!(r.arena.gpu_written(GuestRange { base: a, len: 4 }));
            assert_eq!(r.arena.writers(GuestRange { base: a, len: 4 }), vec![(r.slot, value)]);
        }
        // The hook waits for the batch: nobody completes it here, so it gives up by name; a cached verdict made before does not answer.
        assert_eq!(hooks.wait_for_writers_cached(far, 4), Wait::TimedOut);
        // A second write in the batch is the same entry.
        r.queue.rec.lock().write_unbounded(true);
        assert_eq!(r.arena.pending().0, 1);
        // The device completes the batch: every word reads again.
        let _pump = Pump::start(&r.fake, &r.spine);
        r.spine.end_submission(r.slot, 1, true).unwrap();
        assert_eq!(hooks.wait_for_writers(far, 4), Wait::Done);
        assert_eq!(r.arena.read(GuestRange { base: near, len: 4 }, &mut out), Ok(()));
        assert!(!r.arena.gpu_written(GuestRange { base: far, len: 4 }));
        assert_eq!(r.arena.pending(), (0, 0));
    }

    /// Without `follow` (`--run-all`: the unrun book's unknown writer taints the later reads): the arena is not CPU-stale, as before; the
    /// epoch and the global barrier of the write are still owed.
    #[test]
    fn live_unbounded_arena_without_follow_books_nothing_and_still_owes_the_barrier() {
        let r = Rig::new(true);
        let mut rec = r.queue.rec.lock();
        let e = rec.write_epoch();
        rec.write_unbounded(false);
        assert_eq!(r.arena.pending(), (0, 0));
        let mut out = [0u8; 4];
        assert_eq!(r.arena.read(GuestRange { base: BASE + 0x1000, len: 4 }, &mut out), Ok(()));
        assert!(r.arena.writers(GuestRange { base: BASE + 0x1000, len: 4 }).is_empty());
        assert!(!r.arena.gpu_written(GuestRange { base: BASE + 0x1000, len: 4 }));
        assert_eq!(rec.write_epoch(), e + 1, "the epoch moved, as lrlvrec made it");
        assert!(rec.would_barrier(r.buf(BASE + 0x1000, 0x40), Use::Read), "the global barrier is still owed");
    }

    /// Must change nothing: a write that names its range books only that range, as before; and a recorder with nothing written
    /// leaves the table empty.
    #[test]
    fn live_unbounded_arena_a_bounded_write_books_only_its_range() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        assert_eq!(r.arena.pending(), (0, 0));
        r.queue.rec.lock().buffer_use(r.buf(a, 0x80), Use::Write);
        assert_eq!(r.arena.pending(), (1, 0));
        let mut out = [0u8; 4];
        assert_eq!(r.arena.read(GuestRange { base: a + 0x40, len: 4 }, &mut out), Err(name::DESC_BLOCK_GPU_WRITTEN));
        assert_eq!(r.arena.read(GuestRange { base: a + 0x1000, len: 4 }, &mut out), Ok(()));
        assert!(r.arena.writers(GuestRange { base: a + 0x1000, len: 4 }).is_empty());
        assert!(!r.arena.gpu_written(GuestRange { base: a + 0x80, len: 4 }));
        // A read, which writes nothing, books nothing.
        r.queue.rec.lock().buffer_use(r.buf(a + 0x2000, 0x80), Use::Read);
        assert_eq!(r.arena.pending(), (1, 0));
    }

    // ---- the begin steps of every batch (`begin_steps`), whoever opens the batch's command buffer ----

    /// A [`LogOps`] that also logs the begin steps the engine's device does not log by default: the game's stamp block start and the GPU timer's stamps.
    struct BeginOps(LogOps);

    impl CmdOps for BeginOps {
        fn barrier_all(&self, cb: vk::CommandBuffer) {
            self.0.barrier_all(cb)
        }
        fn barrier_cp(&self, cb: vk::CommandBuffer) {
            self.0.barrier_cp(cb)
        }
        fn image_barrier(&self, cb: vk::CommandBuffer, i: vk::Image, a: vk::ImageAspectFlags, s: ImgStep) {
            self.0.image_barrier(cb, i, a, s)
        }
        fn update_buffer(&self, cb: vk::CommandBuffer, b: vk::Buffer, offset: u64, data: &[u8]) {
            self.0.update_buffer(cb, b, offset, data)
        }
        fn copy_buffer(&self, cb: vk::CommandBuffer, s: vk::Buffer, d: vk::Buffer, so: u64, d_off: u64, n: u64) {
            self.0.copy_buffer(cb, s, d, so, d_off, n)
        }
        fn fill_buffer(&self, cb: vk::CommandBuffer, b: vk::Buffer, offset: u64, size: u64, v: u32) {
            self.0.fill_buffer(cb, b, offset, size, v)
        }
        fn gpu_stamp(&self, slot: usize, cb: vk::CommandBuffer, end: bool, value: u64) {
            if !end {
                (self.0).0.lock().push((cb.as_raw(), format!("gpu_stamp slot={slot} value={value}")));
            }
        }
        fn batch_begin(&self, slot: usize, cb: vk::CommandBuffer) {
            (self.0).0.lock().push((cb.as_raw(), format!("batch_begin slot={slot}")));
        }
    }

    /// A spine with one game queue whose recorder's ops log the begin steps; the log, the queue's slot and the recorder.
    fn begin_rig() -> (Arc<Spine>, usize, Log, SpineRecorder) {
        let fake = Arc::new(Fake::default());
        let host = Arc::new(SparseHost::new());
        let spine = Spine::new(fake.clone(), host.clone(), quick());
        spine.set_live();
        let slot = spine.attach(crate::gpu::GFX, "gfx").unwrap();
        let arena = Arc::new(LiveArena::new(host, Arc::new(OneWindow), spine.clone()));
        let log: Log = Arc::new(Mutex::new(Vec::new()));
        let leaf = Arc::new(RenderLeaf::new(Box::new(|_| {})));
        let rec = SpineRecorder::new(spine.clone(), slot, arena, Box::new(BeginOps(LogOps(log.clone(), fake))), leaf);
        (spine, slot, log, rec)
    }

    /// The lines logged on `cb`.
    fn lines_on(log: &Log, cb: u64) -> Vec<String> {
        log.lock().iter().filter(|(c, _)| *c == cb).map(|(_, w)| w.clone()).collect()
    }

    /// Must change nothing: the recorder's own open of a batch runs the same steps in the same order as before (the game's stamp block, the begin
    /// barrier, the GPU timer's begin stamp with the batch's timeline value), once per batch, and a second command of the batch adds none.
    #[test]
    fn live_begin_steps_the_recorders_own_open_runs_them_once_in_order() {
        let (spine, slot, log, mut rec) = begin_rig();
        let before = rec.recording();
        let value = spine.open_value(slot);
        let cb = rec.cmd();
        assert_ne!(cb, vk::CommandBuffer::null());
        let want = vec![format!("batch_begin slot={slot}"), "barrier_all".to_string(), format!("gpu_stamp slot={slot} value={value}")];
        assert_eq!(lines_on(&log, cb.as_raw()), want);
        assert_eq!(rec.recording(), before + 1, "a batch's first command is another recording");
        assert_eq!(rec.cmd(), cb);
        assert_eq!(lines_on(&log, cb.as_raw()), want, "the open batch's second command begins nothing");
        assert_eq!(rec.recording(), before + 1);
    }

    /// A same-queue wait opens the batch's command buffer before any recorder command (`Spine::order_wait` calls `open_cmd_batch`): the batch has
    /// the game's stamp block start, the begin barrier and the GPU timer's begin stamp already, and the recorder's first command adds none of them
    /// but is a new recording (a bound table is bound again in the new command buffer).
    #[test]
    fn live_begin_steps_a_batch_a_wait_opened_has_them_and_the_recorder_starts_over() {
        let (spine, slot, log, mut rec) = begin_rig();
        rec.cmd();
        spine.flush(slot).unwrap();
        let recording = rec.recording();
        let value = spine.open_value(slot);
        let (raw, v, fresh) = spine.open_cmd_batch(slot).unwrap();
        assert!(fresh);
        assert_eq!(v, value);
        assert_eq!(
            lines_on(&log, raw),
            vec![format!("batch_begin slot={slot}"), "barrier_all".to_string(), format!("gpu_stamp slot={slot} value={value}")],
            "the wait's batch carries the begin barrier and both stamps before the recorder records anything"
        );
        let cb = rec.cmd();
        assert_eq!(cb.as_raw(), raw, "the recorder joins the batch the wait opened");
        assert_eq!(lines_on(&log, raw).len(), 3, "and begins nothing again");
        assert_eq!(rec.recording(), recording + 1, "it is another batch: bound tables are bound again");
    }

    // ---- L3: images across two queues ----

    /// A recorder for a second game queue on the rig's spine and arena (its own command buffers, the same fake device).
    fn second_queue(r: &Rig) -> (usize, SpineRecorder) {
        let slot = r.spine.attach(7, "acb").unwrap();
        assert_ne!(slot, r.slot);
        (slot, SpineRecorder::new(r.spine.clone(), slot, r.arena.clone(), Box::new(LogOps(r.log.clone(), r.fake.clone())), r.leaf.clone()))
    }

    /// The commands of the batch queue `slot` submitted with `value`.
    fn ops_on(r: &Rig, slot: usize, value: u64) -> Vec<String> {
        let cmd = r.fake.submits.lock().iter().find(|s| s.0 == slot && s.1 == value).and_then(|s| s.2).expect("batch submitted with a command buffer");
        r.log.lock().iter().filter(|(cb, _)| *cb == cmd).map(|(_, w)| w.clone()).collect()
    }

    fn clip_binding(source: ClipSource, slot: usize) -> ClipBinding {
        let range = GuestRange { base: BASE + 128, len: 64 };
        ClipBinding {
            range, source, slot, batch: 1, cb: vk::CommandBuffer::from_raw(7), map: 8, events: 9, cp: 0,
            backing: crate::mem::DirectBacking { physical: 0, len: range.len, lifetime: 1, exposure: 0 }, watch: 0,
        }
    }

    fn clip_layer(image: vk::Image, index: u32) -> ClipBinding {
        let writer = BASE + 128;
        let view = vk::ImageView::from_raw(100 + u64::from(index));
        let mut b = clip_binding(ClipSource::Cell { image, writer, index, view }, 0);
        let offset = u64::from(index) * b.range.len;
        b.range.base += offset;
        b.backing.physical += offset;
        b
    }

    #[test]
    fn live_clip_array_splits_one_view_into_only_its_proven_layers() {
        let image = vk::Image::from_raw(121);
        let mut m = Mem::default();
        let mut b = clip_layer(image, 2);
        let first = b.range;
        b.range.len *= 4;
        b.backing.len = b.range.len;
        let claim = m.clips.image_write(image, 0, 1, true);
        let view = m.reserve_clip_span(b, Some(claim), 4, &|_, _| true).unwrap();
        assert!(view.member(1,4).is_none() && view.member(6,4).is_none());
        let a = view.member(2,4).unwrap();
        let last = view.member(5,4).unwrap();
        assert_eq!(a.binding.range, first);
        assert_eq!(last.binding.backing.physical, b.backing.physical + 3 * first.len);
        let p = ClipProof::Cell { layer: 9 };
        assert!(m.clips.publish(last, last.binding.range, 8, p));
        assert_eq!(m.clips.lookup(last.binding.range,8), Some((last,p)));
        assert_eq!(m.clips.lookup(first,8), None, "unproven sibling");
        assert!(!m.clips.publish(a, b.range, 11, p), "not a whole-view proof");
        assert!(m.clips.publish(a, first, 11, p));
        assert_eq!(m.clips.lookup(first, 11), Some((a,p)));
        assert!(!m.clips.publish(a, first, 12, p));
        assert_eq!(m.clips.lookup(last.binding.range, 11), None, "different command stamp");
        m.clips.image_write(image, 0, 2, true);
        let stale = view.member(3,4).unwrap();
        assert!(!m.clips.publish(stale, stale.binding.range, 13, p));
        assert_eq!(m.clips.lookup(first, 11), None, "new write invalidates the old view");
    }

    #[test]
    fn live_cell_backing_shape_names_the_runs_no_capture_took() {
        let run = |guest: u64, len: u64| crate::mem::BackingRun {
            guest, backing: crate::mem::DirectBacking { physical: guest + 0x1000_0000, len, lifetime: 1, exposure: 0 },
            writer_protected: true,
        };
        let (lo, s) = (BASE, 0x4_0000);
        let hi = lo + 3 * s;
        // One allocation under the view, or each layer inside its own.
        assert_eq!(backing_shape(lo, hi, 3, &[run(lo - s, 5 * s)]), "one_allocation");
        assert_eq!(backing_shape(lo, hi, 3, &[run(lo, s), run(lo + s, 2 * s)]), "per_layer");
        // An edge inside a layer, a hole, nothing direct, or a single layer over two allocations.
        assert_eq!(backing_shape(lo, hi, 3, &[run(lo, s / 2), run(lo + s / 2, 3 * s)]), "split");
        assert_eq!(backing_shape(lo, hi, 3, &[run(lo, s), run(lo + 2 * s, s)]), "gap");
        assert_eq!(backing_shape(lo, hi, 3, &[]), "gap");
        assert_eq!(backing_shape(lo, lo + s, 1, &[run(lo, s / 2), run(lo + s / 2, s)]), "split");
        assert_eq!(backing_shape(lo, lo, 3, &[run(lo, s)]), "empty");
        // A single layer never draws on the array budget.
        assert!(!array_reserve_trace(1) && !array_reserve_trace(0));
    }

    #[test]
    fn live_cell_take_dates_a_claim_only_from_its_own_take() {
        // Positive: the claim's take alone moved the ledger, by one note when it reset a page and by none otherwise.
        assert_eq!(sole_take_stamp(5, 6, true), Some(6));
        assert_eq!(sole_take_stamp(5, 5, false), Some(5));
        // Negative: another take noted pages meanwhile (it may have reset a write made after this take), or the ledger
        // did not record this take's pages.
        assert_eq!(sole_take_stamp(5, 7, true), None);
        assert_eq!(sole_take_stamp(5, 6, false), None);
        assert_eq!(sole_take_stamp(5, 5, true), None);
        assert_eq!(sole_take_stamp(u64::MAX, 0, true), None);

        let image = vk::Image::from_raw(131);
        let at = |watch: u64| ClipBinding { watch, ..clip_layer(image, 0) };
        let none: CellCaptures = (None, None, None);
        // Positive: a whole view, or one held layer of a view, stamped at the take.
        assert!(captures_dated(&(Some(at(6)), None, Some((at(6), vec![Some(at(6).backing), None]))), 6));
        assert!(captures_dated(&(None, None, Some((at(6), vec![None, Some(at(6).backing)]))), 6));
        // Negative: nothing held, a layer list with no layer, a stamp before the take (it sees the take's own reset)
        // or after it (another take may be hidden), and a mix of stamps.
        assert!(!captures_dated(&none, 6));
        assert!(!captures_dated(&(None, None, Some((at(6), vec![None, None]))), 6));
        assert!(!captures_dated(&(Some(at(5)), None, None), 6));
        assert!(!captures_dated(&(Some(at(7)), None, None), 6));
        assert!(!captures_dated(&(Some(at(6)), None, Some((at(5), vec![Some(at(5).backing)]))), 6));
        assert!(!captures_dated(&(None, Some((at(6), vec![at(6).backing])), Some((at(7), vec![Some(at(7).backing)]))), 6));
    }

    #[test]
    fn live_cell_take_dated_layer_publishes_the_receipt_an_undated_claim_never_had() {
        let image = vk::Image::from_raw(132);
        let mut b = clip_layer(image, 0);
        let layer = b.range;
        b.range.len *= 2;
        b.backing.len = b.range.len;
        // Negative control: the undated claim (L1835: every capture refused) books nothing. The group keeps only
        // its claim, the reader finds no row (L1894: `row=None`, `group=(Some(a4), None, 0)`).
        let mut m = Mem::default();
        let claim = m.clips.image_write(image, 3, 6, true);
        assert_eq!(m.reserve_clip_view(None, Some(claim), 2, &[], None, &|_, _| true), (None, None));
        assert_eq!(m.clips.images.get(&image).map(|g| (g.pending, g.array, g.layers.len())), Some((Some(claim), None, 0)));
        assert_eq!(m.clips.lookup(layer, 0x188), None);
        // Positive: the same claim with a capture dated by its take books both layers; the recorded layer publishes its
        // stamp under its home and the reader of the other queue finds exactly that receipt.
        let mut m = Mem::default();
        let claim = m.clips.image_write(image, 3, 6, true);
        let dated = ClipBinding { slot: 3, batch: 6, watch: 6, ..b };
        assert!(captures_dated(&(Some(dated), None, None), 6));
        let (view, booked) = m.reserve_clip_view(Some(dated), Some(claim), 2, &[], None, &|_, _| true);
        let view = view.expect("dated capture reserves");
        assert_eq!(booked, None);
        let first = m.clips.reserved_member(view, 0, 2).expect("layer booked");
        assert_eq!(first.binding.range, layer);
        let p = ClipProof::Cell { layer: 0x189 };
        assert!(m.clips.publish(first, layer, 0x188, p));
        assert_eq!(m.clips.lookup(layer, 0x188), Some((first, p)));
        // The receipt is the writer queue's: a reader of another queue that has not covered its batch is refused at
        // reservation, a later claim of the image retires it.
        assert_eq!(m.clips.lookup(layer, 0x187), None, "another home");
        let mut other = Mem::default();
        let c = other.clips.image_write(image, 3, 6, true);
        other.reserve_clip_view(Some(dated), Some(c), 2, &[], None, &|_, _| true).0.unwrap();
        let again = other.clips.image_write(image, 0, 1, true);
        let second = ClipBinding { slot: 0, batch: 1, ..dated };
        assert_eq!(other.reserve_clip_view(Some(second), Some(again), 2, &[], None, &|s, _| s != 3).0, None,
            "an uncovered writer on another queue vetoes the newer reservation");
        assert!(other.reserve_clip_view(Some(second), Some(again), 2, &[], None, &|_, _| true).0.is_some(),
            "once that queue's batch is covered the same claim reserves");
        m.clips.image_write(image, 3, 7, true);
        assert_eq!(m.clips.lookup(layer, 0x188), None, "a newer claim of the image retires the receipt");
    }

    #[test]
    fn live_clip_array_books_each_layer_backing_when_layers_are_separate_allocations() {
        let image = vk::Image::from_raw(124);
        let mut m = Mem::default();
        let mut b = clip_layer(image, 0);
        let stride = b.range.len;
        b.range.len *= 3;
        // Three layers in three allocations, out of physical order.
        let pieces: Vec<_> = [5u64, 1, 9].iter().enumerate().map(|(i, &k)| crate::mem::DirectBacking {
            physical: k * 0x10000, len: stride, lifetime: 2 + i as u64, exposure: 0,
        }).collect();
        b.backing = pieces[0];
        let claim = m.clips.image_write(image, 0, 1, true);
        assert!(m.clips.reserve(b, Some(claim), 3, &|_, _| true).is_none(), "one layer's backing is not the whole view's");
        let view = m.reserve_clip_pieces(b, Some(claim), 3, &pieces, &|_, _| true).unwrap();
        for (i, p) in pieces.iter().enumerate() {
            let cell = m.clips.reserved_member(view, i as u32, 3).unwrap();
            assert_eq!(cell.binding.backing, *p);
            assert_eq!(cell.binding.range, GuestRange { base: b.range.base + i as u64 * stride, len: stride });
        }
        assert!(view.member(1, 3).is_none(), "a view without one contiguous backing cannot be sliced");
        assert!(m.clips.reserved_member(view, 3, 3).is_none());
        let mid = m.clips.reserved_member(view, 1, 3).unwrap();
        let proof = ClipProof::Cell { layer: 77 };
        assert!(m.clips.publish(mid, mid.binding.range, 76, proof));
        assert_eq!(m.clips.lookup(mid.binding.range, 76), Some((mid, proof)));
        let mut short = pieces.clone();
        short[2].len -= 4;
        let next = m.clips.image_write(image, 0, 2, true);
        assert!(m.reserve_clip_pieces(b, Some(next), 3, &short, &|_, _| true).is_none(), "a short piece is not a layer");
        let again = m.clips.image_write(image, 0, 3, true);
        assert!(m.reserve_clip_pieces(b, Some(again), 3, &pieces[..2], &|_, _| true).is_none(), "pieces must match the layers");
    }

    #[test]
    fn live_clip_array_members_book_only_the_layers_that_hold_on_their_own() {
        let image = vk::Image::from_raw(127);
        let mut m = Mem::default();
        let mut b = clip_layer(image, 0);
        let stride = b.range.len;
        b.range.len *= 4;
        b.backing.len = b.range.len;
        let layer = |i: u64| GuestRange { base: b.range.base + i * stride, len: stride };
        let members: Vec<_> = (0..4u64).map(|i| Some(crate::mem::DirectBacking {
            physical: b.backing.physical + i * stride, len: stride, ..b.backing })).collect();
        let mine = |s: usize, _: u64| s == 0;
        // An earlier command proved layer 1.
        let first = m.clips.image_write(image, 0, 1, true);
        let old = m.reserve_clip_span(b, Some(first), 4, &mine).unwrap();
        let old1 = m.clips.reserved_member(old, 1, 4).unwrap();
        let p = ClipProof::Cell { layer: 5 };
        assert!(m.clips.publish(old1, layer(1), 4, p));
        assert!(m.clips.lookup(layer(1), 4).is_some());
        // The next write of the view meets a CP word in layer 1 and another queue's unordered write in layer 3.
        let claim = m.clips.image_write(image, 0, 2, true);
        m.cp.insert(layer(1).base + 8, CpWord { value: 1, slot: 1, batch: 3, seq: 1 });
        m.gpu.push(GpuWrite { start: layer(3).base, end: layer(3).base + 4, slot: 1, value: 3, seq: 2 });
        let (view, booked) = m.reserve_clip_members(b, Some(claim), 4, &members, &mine).unwrap();
        assert_eq!(booked, 2);
        assert!(m.clips.reserved_member(view, 1, 4).is_none() && m.clips.reserved_member(view, 3, 4).is_none());
        // The command writes layer 1 too: its older receipt is gone, never carried.
        assert_eq!(m.clips.lookup(layer(1), 4), None);
        assert!(!m.clips.rows.contains_key(&layer(1).base) && !m.clips.rows.contains_key(&layer(3).base));
        let two = m.clips.reserved_member(view, 2, 4).unwrap();
        assert_eq!((two.binding.range, two.binding.backing), (layer(2), members[2].unwrap()));
        assert_eq!(m.clips.lookup(layer(2), 9), None, "booked, not proven");
        assert!(m.clips.publish(two, layer(2), 9, p));
        assert_eq!(m.clips.lookup(layer(2), 9), Some((two, p)));
        assert_eq!(m.clips.lookup(layer(0), 9), None, "a sibling's proof is its own");
        let zero = m.clips.reserved_member(view, 0, 4).unwrap();
        assert!(m.clips.publish(zero, layer(0), 9, p));
        assert!(view.member(2, 4).is_none(), "a partial view is never sliced");
        assert_eq!(m.clips.layer_count, 2);
        // The whole view still refuses the same hazards.
        let again = m.clips.image_write(image, 0, 3, true);
        assert!(m.reserve_clip_pieces(b, Some(again), 4, &[], &mine).is_none());
    }

    #[test]
    fn live_clip_array_fallback_checks_the_writer_before_cutting_its_row() {
        let rig = Rig::new(true);
        let image = vk::Image::from_raw(128);
        for ordered in [false, true] {
            let mut m = Mem::default();
            let prior = clip_binding(ClipSource::Buffer(rig.buf(BASE + 128, 64)), 1);
            m.reserve_clip(prior, None, &|_, _| true).expect("the earlier buffer write has its own row");
            assert!(m.gpu.is_empty());
            let mut view = clip_layer(image, 0);
            let stride = view.range.len;
            view.range.len = 2 * stride;
            view.backing.len = 2 * stride;
            let members = (view, (0..2u64).map(|i| Some(crate::mem::DirectBacking {
                physical: view.backing.physical + i * stride, len: stride, ..view.backing
            })).collect::<Vec<_>>());
            let claim = m.clips.image_write(image, 0, 2, true);
            let (ticket, partial) = m.reserve_clip_view(Some(view), Some(claim), 2, &[], Some(&members),
                &|slot, _| slot == 0 || ordered);
            let ticket = ticket.expect("the disjoint second layer is available");
            assert_eq!(partial, if ordered { None } else { Some(1) });
            assert_eq!(m.clips.reserved_member(ticket, 0, 2).is_some(), ordered);
            assert!(m.clips.reserved_member(ticket, 1, 2).is_some());
            assert_eq!(m.clips.rows.contains_key(&prior.range.base), ordered);
        }
    }

    #[test]
    fn live_clip_array_members_refuse_what_a_single_layer_would() {
        let image = vk::Image::from_raw(128);
        let mut m = Mem::default();
        let mut b = clip_layer(image, 0);
        let stride = b.range.len;
        b.range.len *= 3;
        b.backing.len = b.range.len;
        let members: Vec<_> = (0..3u64).map(|i| Some(crate::mem::DirectBacking {
            physical: b.backing.physical + i * stride, len: stride, ..b.backing })).collect();
        let all = |_: usize, _: u64| true;
        let claim = m.clips.image_write(image, 0, 1, true);
        // Another queue's image write not ordered before this one has no known extent: no layer holds.
        m.clips.image_write(vk::Image::from_raw(129), 1, 4, false);
        assert!(m.reserve_clip_members(b, Some(claim), 3, &members, &|s, _| s == 0).is_none());
        assert!(m.clips.rows.is_empty());
        assert!(m.clips.images.get(&image).is_some_and(|g| g.pending == Some(claim) && g.layers.is_empty()),
            "the claim still blocks the image");
        assert!(m.reserve_clip_members(b, Some(claim + 1), 3, &members, &all).is_none(), "not the image's own claim");
        assert!(m.reserve_clip_members(b, None, 3, &members, &all).is_none());
        assert!(m.reserve_clip_members(b, Some(claim), 3, &[None, None, None], &all).is_none(), "no layer holds");
        assert!(m.reserve_clip_members(b, Some(claim), 3, &members[..2], &all).is_none(), "one member per layer");
        let mut short = members.clone();
        short[1] = short[1].map(|p| crate::mem::DirectBacking { len: stride - 4, ..p });
        assert!(m.reserve_clip_members(b, Some(claim), 3, &short, &all).is_none(), "a short piece is not a layer");
        let mut moved = b;
        moved.range.base += 4;
        assert!(m.reserve_clip_members(moved, Some(claim), 3, &members, &all).is_none(), "not at the writer's layer");
        assert!(m.clips.rows.is_empty() && m.clips.layer_count == 0);
        // An arena-wide write refuses every layer.
        m.wide.push(GpuWrite { start: 0, end: u64::MAX, slot: 1, value: 4, seq: 3 });
        assert!(m.reserve_clip_members(b, Some(claim), 3, &members, &all).is_none());
        m.wide.clear();
        assert_eq!(m.reserve_clip_members(b, Some(claim), 3, &members, &all).map(|t| t.1), Some(3));
    }

    #[test]
    fn live_clip_array_refuses_a_subword_stride_before_installing_an_image_claim() {
        let image = vk::Image::from_raw(101);
        let mut clips = Clips::default();
        let b = clip_layer(image, 0);
        let a = clips.image_write(image, 0, 1, true);
        // The whole view is naturally aligned, but 32 layers would divide it into two-byte pieces.
        assert!(clips.reserve(b, Some(a), 32, &|_, _| true).is_none());
        assert!(clips.images.get(&image).is_some_and(|g| g.pending == Some(a) && g.array.is_none() && g.layers.is_empty()),
            "failed split replaced the image's claim");
        assert!(clips.rows.is_empty() && clips.layer_count == 0);
        let next = clips.image_write(image, 0, 2, true);
        assert!(clips.reserve(b, Some(next), 16, &|_, _| true).is_some());
        assert_eq!(clips.layer_count, 16);
        clips.image_write(image, 0, 3, false);
        assert_eq!(clips.layer_count, 0);
    }

    #[test]
    fn live_clip_array_requires_the_whole_current_binding() {
        let image = vk::Image::from_raw(122);
        for case in 0..4 {
            let mut b = clip_layer(image, 1);
            let mut m = Mem::default();
            b.range.len *= 3;
            b.backing.len = b.range.len;
            let mut count = 3;
            match case {
                0 => b.backing.len -= 4,
                1 => b.range.base += 4,
                2 => count = 0,
                _ => count = 5,
            }
            let claim = m.clips.image_write(image, 0, 1, true);
            assert!(m.reserve_clip_span(b, Some(claim), count, &|_, _| true).is_none());
            assert!(m.clips.rows.is_empty());
        }
    }

    #[test]
    fn live_clip_layers_release_only_after_exact_publication() {
        let image = vk::Image::from_raw(123);
        let mut m = Mem::default();
        let a = clip_layer(image, 2);
        let b = clip_layer(image, 3);
        let p = ClipProof::Cell { layer: 77 };
        let claim = m.clips.image_write(image, 0, 1, true);
        let first = m.reserve_clip(a, Some(claim), &|_, _| true).unwrap();
        assert!(m.clips.publish(first, a.range, 75, p));
        let next = m.clips.image_write(image, 0, 1, true);
        assert!(m.clips.lookup(a.range, 75).is_none());
        let second = m.reserve_clip(b, Some(next), &|_, _| true).unwrap();
        assert!(!m.clips.publish(second, b.range, 76, ClipProof::Cell { layer: 0 }));
        assert!(m.clips.lookup(a.range, 75).is_none());
        assert!(m.clips.publish(second, b.range, 76, p));
        assert_eq!(m.clips.lookup(a.range, 75), Some((first, p)));
        assert_eq!(m.clips.lookup(b.range, 76), Some((second, p)));
        let newer = m.clips.image_write(image, 0, 1, true);
        let replacement = m.reserve_clip(a, Some(newer), &|_, _| true).unwrap();
        assert!(m.clips.publish(replacement, a.range, 80, p));
        assert!(m.clips.lookup(a.range, 75).is_none());
        assert_eq!(m.clips.lookup(a.range, 80), Some((replacement, p)));
        assert_eq!(m.clips.lookup(b.range, 76), Some((second, p)));
        m.clips.image_write(image, 0, 2, false);
        assert!(m.clips.lookup(a.range, 80).is_none());
        assert!(m.clips.lookup(b.range, 76).is_none());
    }

    #[test]
    fn live_clip_layers_reject_aliases_and_interrupted_claims() {
        let image = vk::Image::from_raw(123);
        let a = clip_layer(image, 0);
        let b = clip_layer(image, 1);
        let p = ClipProof::Cell { layer: 77 };
        for case in 0..7 {
            let mut m = Mem::default();
            let claim = m.clips.image_write(image, 0, 1, true);
            let first = m.reserve_clip(a, Some(claim), &|_, _| true).unwrap();
            assert!(m.clips.publish(first, a.range, 75, p));
            let mut next = m.clips.image_write(image, 0, 1, true);
            let mut c = b;
            match case {
                0 => c.backing.physical -= 4,
                1 => c.map += 1,
                2 => next = m.clips.image_write(image, 0, 1, true),
                3 => {
                    c.backing.physical = u64::MAX - 4;
                    assert!(m.reserve_clip(c, Some(next), &|_, _| true).is_none());
                    assert!(m.clips.lookup(a.range, 75).is_none());
                    continue;
                }
                4 => c.source = ClipSource::Cell { image, writer: BASE + 128, index: 1, view: vk::ImageView::from_raw(100) },
                5 => {
                    assert!(m.reserve_clip(c, Some(claim), &|_, _| true).is_none());
                    assert!(m.clips.lookup(a.range, 75).is_none());
                    continue;
                }
                _ => {
                    m.clips.image_write(image, 1, 2, true);
                    assert!(m.reserve_clip(c, Some(next), &|slot, _| slot == 0).is_none());
                    assert!(m.clips.lookup(a.range, 75).is_none());
                    continue;
                }
            }
            let second = m.reserve_clip(c, Some(next), &|_, _| true).unwrap();
            assert!(m.clips.publish(second, c.range, 76, p));
            assert!(m.clips.lookup(a.range, 75).is_none());
            assert_eq!(m.clips.lookup(b.range, 76), Some((second, p)));
        }
    }

    #[test]
    fn live_clip_color_keeps_independent_eligible_outputs() {
        let rig = Rig::new(true);
        let mut rec = rig.queue.rec.lock();
        let a = vk::Image::from_raw(123);
        let b = vk::Image::from_raw(124);
        let color = ImageUse::color(a, (0, 1));
        rec.image_uses(&[color, ImageUse::new(b, vk::ImageAspectFlags::COLOR, Use::Read)]);
        rec.cmd();
        assert_eq!(rec.color_claim(), Some(a));
        assert!(!rec.command_outputs.iter().any(|(_, usage, _)| *usage == Use::Write));
        rec.begin_call();
        assert!(rec.color_claim().is_none());
        for invalid in [
            vec![color.shared()], vec![ImageUse::color_level(a, 1, (0, 1))],
            vec![ImageUse::color(a, (1, 1))], vec![ImageUse::color(a, (0, 2))],
        ] {
            rec.begin_call();
            rec.image_uses(&invalid);
            rec.cmd();
            assert!(rec.color_claim().is_none());
        }
        rec.begin_call();
        rec.image_uses(&[color, ImageUse::color(b, (0, 1))]);
        rec.cmd();
        assert!(rec.has_color_claim(a) && rec.has_color_claim(b));
        rec.begin_call();
        rec.image_uses(&[ImageUse::new(b, vk::ImageAspectFlags::COLOR, Use::Write), color]);
        rec.cmd();
        assert!(rec.has_color_claim(a));
        assert!(rec.command_outputs.iter().any(|&(image, u, _)| image == b && u == Use::Write));
    }

    #[test]
    fn live_clip_color_retires_prior_layers_and_requires_a_fresh_complete_receipt() {
        let image = vk::Image::from_raw(127);
        let mut m = Mem::default();
        let old = clip_layer(image, 1);
        let previous = m.clips.image_write(image, 0, 1, true);
        let ticket = m.reserve_clip(old, Some(previous), &|_, _| true).unwrap();
        let p = ClipProof::Cell { layer: 12 };
        assert!(m.clips.publish(ticket, old.range, 11, p));
        let c = m.clips.color_write(image, 0, 1);
        assert!(m.clips.lookup(old.range, 11).is_none());
        let next = clip_layer(image, 0);
        let booked = m.reserve_clip(next, Some(c), &|_, _| true).unwrap();
        assert!(m.clips.lookup(next.range, 15).is_none());
        let written = ClipProof::Cell { layer: 16 };
        assert!(m.clips.publish(booked, next.range, 15, written));
        let part = GuestRange { base: next.range.base + 8, len: 16 };
        assert_eq!(m.clips.lookup(part, 15), Some((booked, written)));
        assert!(m.clips.lookup(old.range, 11).is_none());
        m.clips.image_write(image, 0, 2, false);
        assert!(m.clips.lookup(part, 15).is_none());
    }

    #[test]
    fn live_clip_layers_keep_storage_with_an_independent_transfer() {
        let rig = Rig::new(true);
        let mut rec = rig.queue.rec.lock();
        let image = vk::Image::from_raw(123);
        let color = vk::ImageAspectFlags::COLOR;
        rec.image_use(image, color, Use::Write);
        rec.cmd();
        assert!(rec.command_outputs.iter().any(|&(held, u, _)| held == image && u == Use::Write));
        rec.begin_call();
        assert!(rec.command_outputs.is_empty());
        rec.image_use(image, color, Use::Write);
        rec.image_use(vk::Image::from_raw(124), color, Use::TransferDst);
        rec.cmd();
        assert!(rec.command_outputs.iter().any(|&(held, u, _)| held == image && u == Use::Write));
    }

    #[test]
    fn live_clip_first_storage_claim_survives_another_queues_registration() {
        let image = vk::Image::from_raw(125);
        let other = vk::Image::from_raw(126);
        let p = ClipProof::Cell { layer: 77 };
        let mut m = Mem::default();
        let a = clip_layer(image, 0);
        let claim = m.clips.image_write(image, 0, 1, true);
        // Queue 1 declares its own image uses between this bind and its reservation.
        m.clips.image_write(other, 1, 1, true);
        m.clips.image_write(other, 1, 1, false);
        let t = m.reserve_clip(a, Some(claim), &|_, _| true).expect("a first claim belongs to its image");
        assert!(m.clips.publish(t, a.range, 75, p));
        assert_eq!(m.clips.lookup(a.range, 75), Some((t, p)));
        // Another queue's claim on the same image still cancels the bind.
        let next = m.clips.image_write(image, 0, 2, true);
        m.clips.image_write(image, 1, 2, true);
        assert!(m.reserve_clip(clip_layer(image, 1), Some(next), &|_, _| true).is_none());
        assert!(m.clips.lookup(a.range, 75).is_none());
        // A claim without a group of its own never reserves.
        let gone = m.clips.image_write(other, 1, 3, false);
        assert!(m.reserve_clip(clip_layer(other, 2), Some(gone), &|_, _| true).is_none());
    }

    #[test]
    fn live_clip_claim_cap_drops_idle_claims_before_receipts() {
        let image = vk::Image::from_raw(127);
        let p = ClipProof::Cell { layer: 77 };
        let mut m = Mem::default();
        let b = clip_layer(image, 0);
        let claim = m.clips.image_write(image, 0, 1, true);
        let t = m.reserve_clip(b, Some(claim), &|_, _| true).unwrap();
        assert!(m.clips.publish(t, b.range, 75, p));
        let idle = vk::Image::from_raw(1 << 20);
        let first_idle = m.clips.image_write(idle, 1, 1, true);
        for i in 1..DEVICE_WROTE_CAP as u64 {
            m.clips.image_write(vk::Image::from_raw((1 << 20) + i), 1, 1, true);
        }
        assert!(m.clips.images.len() <= DEVICE_WROTE_CAP);
        assert_eq!(m.clips.lookup(b.range, 75), Some((t, p)));
        assert!(m.reserve_clip(clip_layer(idle, 3), Some(first_idle), &|_, _| true).is_none(), "an evicted claim reserved");
        assert_eq!(m.clips.lookup(b.range, 75), Some((t, p)));
    }

    #[test]
    fn live_clip_receipts_survive_only_disjoint_writes_and_matching_launches() {
        let mut m = Mem::default();
        let image = vk::Image::from_raw(123);
        let b = clip_layer(image, 0);
        let r = b.range;
        let claim = m.clips.image_write(image, b.slot, b.batch, true);
        let t = m.reserve_clip(b, Some(claim), &|_, _| true).unwrap();
        let proof = ClipProof::Cell { layer: 77 };
        assert!(m.clips.lookup(r, 75).is_none());
        let mut wrong = t;
        wrong.binding.cb = vk::CommandBuffer::from_raw(8);
        assert!(!m.clips.publish(wrong, r, 75, proof));
        wrong = t;
        wrong.binding.backing.lifetime += 1;
        assert!(!m.clips.publish(wrong, r, 75, proof));
        assert!(!m.clips.publish(t, GuestRange { len: 63, ..r }, 75, proof));
        assert!(m.clips.publish(t, r, 75, proof));
        assert!(m.clips.lookup(r, 77).is_none());
        m.note_gpu(GuestRange { base: r.base + r.len, len: 4 }, 1, 3);
        m.prune(&|_| 3);
        assert_eq!(m.clips.lookup(r, 75), Some((t, proof)));
        m.note_gpu(GuestRange { base: r.base + 21, len: 1 }, 0, 4);
        m.note_cp(&[(r.base + 9, 0)], 1, 4);
        m.prune(&|_| 4);
        assert!(m.clips.lookup(r, 75).is_none());
        assert!(m.clips.lookup(GuestRange { len: 9, ..r }, 75).is_none());
        assert_eq!(m.clips.lookup(GuestRange { len: 8, ..r }, 75), Some((t, proof)));
        assert_eq!(m.clips.lookup(GuestRange { base: r.base + 22, len: 42 }, 75), Some((t, proof)));
        m.clips.image_write(image, 0, 5, false);
        assert!(m.clips.lookup(GuestRange { len: 8, ..r }, 75).is_none());
    }

    #[test]
    fn live_clip_word_requires_order_before_reservation_even_after_prune() {
        let rig = Rig::new(true);
        let (reader, _) = second_queue(&rig);
        let b = clip_binding(ClipSource::Buffer(rig.buf(BASE + 128, 64)), reader);
        let r = b.range;
        let mut m = Mem::default();
        let covered = |s, v| rig.spine.covered(reader, s, v);
        m.note_gpu(r, rig.slot, 1);
        assert!(m.reserve_clip(b, None, &covered).is_none());
        m.prune(&|_| 1);
        assert!(m.clips.lookup(r, 11).is_none());
        m.clips.image_write(vk::Image::from_raw(5), rig.slot, 1, false);
        assert!(m.reserve_clip(b, None, &covered).is_none());
        rig.queue.rec.lock().buffer_use(rig.buf(r.base, r.len), Use::Write);
        rig.spine.gpu_wait(reader, rig.slot, 1).unwrap();
        let t = m.reserve_clip(b, None, &covered).unwrap();
        let p = ClipProof::Word(0x12345678);
        let prefix = GuestRange { len: 32, ..r };
        assert!(m.clips.publish(t, prefix, 11, p));
        assert_eq!(m.clips.lookup(prefix, 11), Some((t, p)));
        assert!(m.clips.lookup(GuestRange { len: 33, ..r }, 11).is_none());
        m.note_gpu_arena(reader, 2);
        m.prune(&|_| 2);
        assert!(m.clips.lookup(prefix, 11).is_none());
        let late = m.reserve_clip(b, None, &covered).unwrap();
        m.note_cp(&[(r.base, 3)], reader, 3);
        m.prune(&|_| 3);
        assert!(!m.clips.publish(late, prefix, 12, p));
    }

    #[test]
    fn live_clip_rejects_ambiguous_or_stale_dispatch_declarations() {
        let rig = Rig::new(true);
        let mut rec = rig.queue.rec.lock();
        let span = GuestRange { base: BASE + 16, len: 32 };
        let buf = rig.buf(span.base, span.len);
        let start = rec.fill_start().unwrap();
        rec.buffer_use(buf, Use::Write);
        rec.buffer_use(buf, Use::Write);
        let cb = rec.cmd();
        assert!(rec.recorded_fill(start, cb, buf, span).is_none());
        rec.begin_call();
        rec.buffer_use(buf, Use::Write);
        let cb = rec.cmd();
        assert!(rec.recorded_fill(start, cb, buf, span).is_none());
        let qa = QueueArena::new(&rig.arena, &rig.spine, rig.slot);
        assert!(!qa.ordered_arena_clip(span, 9));
        assert!(!qa.ordered_cell_clip(span, vk::Image::from_raw(7), 10, 9));
        assert_eq!(qa.gpu_written_newer_pieces(span, 0), None);
    }

    #[test]
    fn live_dispatch_fill_does_not_survive_a_deferred_label_in_a_direct_window() {
        struct Direct;
        impl Windows for Direct {
            fn window(&self, r: GuestRange) -> Result<BufRef, &'static str> { OneWindow.window(r) }
            fn imported_window(&self, r: GuestRange) -> Option<BufRef> { self.window(r).ok() }
            fn guest_of(&self, b: vk::Buffer) -> Option<u64> { OneWindow.guest_of(b) }
        }
        let r = Rig::build_over(true, false, Box::new(NoImages), Arc::new(Direct));
        let (reader, _) = second_queue(&r);
        let own = QueueArena::new(&r.arena, &r.spine, r.slot);
        let other = QueueArena::new(&r.arena, &r.spine, reader);
        let span = GuestRange { base: BASE + 0x400, len: 64 };
        let adjacent = GuestRange { base: span.base + 4, len: 4 };
        let buf = own.locate(span).unwrap();
        let point = {
            let mut rec = r.queue.rec.lock();
            let start = rec.fill_start().unwrap();
            rec.buffer_use(buf, Use::Write);
            let cb = rec.cmd();
            rec.recorded_fill(start, cb, buf, span).unwrap()
        };
        let fill = RecordedFill { at: At { queue: 0, submit: 1, packet: 4, seq: 1 }, range: span, word: 0, point };
        assert!(own.ordered_fill(fill, span));
        let batch = r.spine.release(r.slot, vec![Effect::Label { addr: span.base, value: 7, wide: false }]).unwrap();
        r.spine.flush(r.slot).unwrap();
        r.spine.gpu_wait(reader, r.slot, batch).unwrap();
        assert!(other.locate(span).is_ok(), "the GPU can wait for publication");
        assert!(!other.ordered_fill(fill, span), "the old word is not proven");
        assert!(other.ordered_fill(fill, adjacent));
        r.fake.complete_all();
        r.spine.step(std::time::Instant::now());
        assert_eq!(r.host.get(span.base), 7);
        assert!(!other.ordered_fill(fill, span), "retirement cannot restore the old word");
        assert!(other.ordered_fill(fill, adjacent));
    }

    #[test]
    fn live_dispatch_fill_requires_recording_and_a_covered_unchanged_writer() {
        let r = Rig::new(true);
        let (reader, _) = second_queue(&r);
        let own = QueueArena::new(&r.arena, &r.spine, r.slot);
        let other = QueueArena::new(&r.arena, &r.spine, reader);
        let span = GuestRange { base: BASE + 0x400, len: 64 };
        let buf = own.locate(span).unwrap();
        let point = {
            let mut rec = r.queue.rec.lock();
            let start = rec.fill_start().unwrap();
            rec.buffer_use(buf, Use::Write);
            assert!(rec.recorded_fill(start, vk::CommandBuffer::null(), buf, span).is_none());
            r.arena.mem.lock().note_gpu(GuestRange { base: span.base + span.len, len: 4 }, reader, 1);
            let cb = rec.cmd();
            rec.recorded_fill(start, cb, buf, span).unwrap()
        };
        let fill = RecordedFill { at: At { queue: 0, submit: 1, packet: 4, seq: 1 }, range: span, word: 0, point };
        assert!(own.ordered_fill(fill, span));
        assert!(!other.ordered_fill(fill, span));
        r.spine.gpu_wait(reader, r.slot, point.batch).unwrap();
        assert!(other.ordered_fill(fill, span));
        let mut changed = fill;
        changed.point.buffer.offset += 4;
        assert!(!other.ordered_fill(changed, span));
        changed = fill;
        changed.point.start.map ^= 1;
        assert!(!other.ordered_fill(changed, span));
        {
            let mut m = r.arena.mem.lock();
            m.note_gpu(GuestRange { base: span.base + 12, len: 1 }, r.slot, point.batch + 1);
            m.prune(&|_| u64::MAX);
        }
        assert!(!other.ordered_fill(fill, span));
        let prefix = GuestRange { len: 12, ..span };
        assert!(other.ordered_fill(fill, prefix));
        r.arena.mem.lock().note_cp(&[(span.base, 0)], r.slot, point.batch + 2);
        assert!(!other.ordered_fill(fill, prefix));
        let tail = GuestRange { base: span.base + 16, len: 48 };
        assert!(other.ordered_fill(fill, tail));
        r.arena.mem.lock().note_gpu_arena(reader, 1);
        assert!(!own.ordered_fill(fill, tail));
    }

    #[test]
    fn live_a_second_queue_waits_for_the_first_queues_batch_and_the_batches_return_the_image_home() {
        let r = Rig::new(true);
        let (slot2, mut rec2) = second_queue(&r);
        let img = vk::Image::from_raw(0x1234);
        let color = vk::ImageAspectFlags::COLOR;
        // The gfx queue writes the image in its open batch (value 1): from UNDEFINED into its use layout.
        let v1 = r.spine.open_value(r.slot);
        r.queue.rec.lock().image_use(img, color, Use::Write);
        // The second queue's first use: it waits on the device for the gfx batch, then reads (home layout to read-only, not UNDEFINED).
        let v2 = r.spine.open_value(slot2);
        rec2.image_use(img, color, Use::Read);
        r.spine.flush(slot2).unwrap();
        assert!(r.fake.submits.lock().iter().all(|s| s.0 != slot2), "the second queue's batch is held until the gfx batch is submitted");
        r.spine.flush(r.slot).unwrap();
        r.spine.flush(slot2).unwrap();
        let order: Vec<(usize, u64)> = r.fake.submits.lock().iter().map(|s| (s.0, s.1)).collect();
        let at = |q: usize, v: u64| order.iter().position(|&o| o == (q, v)).unwrap_or_else(|| panic!("{q}/{v} missing from {order:?}"));
        assert!(at(r.slot, v1) < at(slot2, v2), "the waiting batch is submitted after the batch it waits for: {order:?}");
        // Gfx: the use barrier only (GENERAL is home). Second queue: the use barrier, then the return home at the batch's end.
        let n = |ops: &[String]| ops.iter().filter(|o| *o == "image_barrier").count();
        assert_eq!(n(&ops_on(&r, r.slot, v1)), 1);
        let ops2 = ops_on(&r, slot2, v2);
        assert_eq!(n(&ops2), 2, "{ops2:?}");
        assert_eq!(ops2.last().map(String::as_str), Some("image_barrier"), "the home return is the batch's last command: {ops2:?}");
    }

    #[test]
    fn live_one_queue_returns_its_images_home_at_each_batch_end_and_starts_each_batch_from_home() {
        let r = Rig::new(true);
        let img = vk::Image::from_raw(0x2222);
        let color = vk::ImageAspectFlags::COLOR;
        let v1 = r.spine.open_value(r.slot);
        {
            let mut rec = r.queue.rec.lock();
            rec.image_use(img, color, Use::Color);
            rec.image_use(img, color, Use::Color); // a separate pass on the same target
        }
        r.spine.flush(r.slot).unwrap();
        let v2 = r.spine.open_value(r.slot);
        r.queue.rec.lock().image_use(img, color, Use::Read);
        r.spine.flush(r.slot).unwrap();
        let n = |ops: &[String]| ops.iter().filter(|o| *o == "image_barrier").count();
        assert_eq!(n(&r.ops_of(v1)), 3, "initial transition, same-layout memory dependency, then home: {:?}", r.ops_of(v1));
        assert_eq!(n(&r.ops_of(v2)), 2, "home to read-only, then home: {:?}", r.ops_of(v2));
        // Nothing waited: one queue.
        assert!(r.spine.done_value(r.slot) <= v2);
    }

    #[test]
    fn live_a_queue_never_waits_for_itself_for_an_image() {
        let r = Rig::new(true);
        let img = vk::Image::from_raw(0x3333);
        let color = vk::ImageAspectFlags::COLOR;
        r.queue.rec.lock().image_use(img, color, Use::Write);
        r.spine.flush(r.slot).unwrap();
        r.queue.rec.lock().image_use(img, color, Use::Read);
        r.spine.flush(r.slot).unwrap();
        assert!(r.fake.submits.lock().iter().all(|s| s.0 == r.slot), "only the gfx queue submitted");
    }

    /// (a) A command declares two images; the second one's wait for another queue closes the batch the first was declared in. The first
    /// goes home with the closed batch, so it is declared again in the new batch, in the layout the command needs, before the second.
    #[test]
    fn live_a_wait_that_closes_the_batch_carries_the_images_the_command_declared_before_it() {
        let r = Rig::new(true);
        let (slot2, mut rec2) = second_queue(&r);
        let (a, b) = (vk::Image::from_raw(0x4001), vk::Image::from_raw(0x4002));
        let color = vk::ImageAspectFlags::COLOR;
        let vg = r.spine.open_value(r.slot);
        r.queue.rec.lock().image_use(b, color, Use::Write);
        let v1 = r.spine.open_value(slot2);
        rec2.image_use(a, color, Use::Color);
        rec2.image_use(b, color, Use::Read); // waits for the gfx batch: closes the batch that holds a
        assert_eq!(r.spine.open_value(slot2), v1 + 1, "the wait closed the batch");
        let cb = rec2.cmd();
        assert_ne!(cb, vk::CommandBuffer::null());
        assert!(rec2.failed().is_none());
        r.spine.flush(slot2).unwrap();
        r.spine.flush(r.slot).unwrap();
        r.spine.flush(slot2).unwrap();
        let first = ops_on(&r, slot2, v1);
        assert_eq!(first, vec!["barrier_all", "image_barrier", "image_barrier"], "a's use, then a home: {first:?}");
        let second = ops_on(&r, slot2, v1 + 1);
        assert_eq!(second[..2], ["barrier_all".to_string(), "images_move 1".to_string()], "a is declared again first, in one call: {second:?}");
        assert_eq!(second[2..].iter().filter(|o| *o == "image_barrier").count(), 3, "b's use, then a and b home: {second:?}");
        let order: Vec<(usize, u64)> = r.fake.submits.lock().iter().map(|s| (s.0, s.1)).collect();
        let at = |q: usize, v: u64| order.iter().position(|&o| o == (q, v)).unwrap_or_else(|| panic!("{q}/{v} missing from {order:?}"));
        assert!(at(r.slot, vg) < at(slot2, v1 + 1));
        let st = r.arena.life().stats();
        assert_eq!((st.cross_waits.load(Ordering::Relaxed), st.batch_splits.load(Ordering::Relaxed), st.carried.load(Ordering::Relaxed)), (1, 1, 1));
        assert_eq!(st.cross_waits_read_after_read.load(Ordering::Relaxed), 0, "the gfx batch wrote b");
    }

    /// A command that declares many uses carries all of them across a split (the lists have no cap), and the uses of a command that never took
    /// its command buffer are not carried by the next one (`begin_call`).
    #[test]
    fn live_a_split_after_many_uses_carries_exactly_and_a_new_call_drops_the_old_commands_uses() {
        let r = Rig::new(true);
        let (slot2, mut rec2) = second_queue(&r);
        let b = vk::Image::from_raw(0x4f00);
        let color = vk::ImageAspectFlags::COLOR;
        r.queue.rec.lock().image_use(b, color, Use::Write);
        let many = 4097u64;
        // A command that was skipped after declaring uses, then a new call.
        for i in 0..many {
            rec2.image_use(vk::Image::from_raw(0x9000 + i), color, Use::Color);
        }
        rec2.begin_call();
        for i in 0..many {
            rec2.image_use(vk::Image::from_raw(0x5000 + i), color, Use::Color);
        }
        let v1 = r.spine.open_value(slot2);
        rec2.image_use(b, color, Use::Read); // waits for the gfx batch: closes the batch
        assert_eq!(r.spine.open_value(slot2), v1 + 1, "the wait closed the batch");
        assert_eq!(rec2.failed(), None);
        let st = r.arena.life().stats();
        assert_eq!(st.carried.load(Ordering::Relaxed), many, "exactly this command's uses are declared again, none of the skipped one's");
    }

    /// The buffers a command declared before the wait that split its batch are declared again too: the next command's read of one still
    /// sees the hazard.
    #[test]
    fn live_a_split_batch_keeps_the_hazards_of_the_buffers_the_command_declared_before_the_wait() {
        let r = Rig::new(true);
        let (slot2, mut rec2) = second_queue(&r);
        let b = vk::Image::from_raw(0x4003);
        let color = vk::ImageAspectFlags::COLOR;
        r.queue.rec.lock().image_use(b, color, Use::Write);
        let buf = r.buf(BASE + 0x1000, 0x40);
        rec2.buffer_use(buf, Use::Write);
        rec2.image_use(b, color, Use::Read); // closes the batch that holds the buffer's write
        rec2.cmd();
        assert!(rec2.would_barrier(buf, Use::Read), "the write is noted in the new batch: a read of it needs a barrier");
        // A command that has fetched its command buffer is not carried: the next one's uses are its own.
        let other = r.buf(BASE + 0x2000, 0x40);
        assert!(!rec2.would_barrier(other, Use::Read));
    }

    /// (f) Waits in both directions across two queues: every batch is submitted, each after the batch it waits for (no cycle).
    #[test]
    fn live_waits_in_both_directions_across_two_queues_submit_every_batch() {
        let r = Rig::new(true);
        let (slot2, mut rec2) = second_queue(&r);
        let (a, b) = (vk::Image::from_raw(0x5001), vk::Image::from_raw(0x5002));
        let color = vk::ImageAspectFlags::COLOR;
        let g1 = r.spine.open_value(r.slot);
        r.queue.rec.lock().image_use(a, color, Use::Write);
        let c1 = r.spine.open_value(slot2);
        rec2.image_use(b, color, Use::Write);
        rec2.image_use(a, color, Use::Read); // queue 2 waits for gfx g1: its batch c1 closes, c2 waits
        r.queue.rec.lock().image_use(b, color, Use::Read); // gfx waits for queue 2's c1: g1 closes, g2 waits
        let (c2, g2) = (c1 + 1, g1 + 1);
        for _ in 0..2 {
            r.spine.flush(slot2).unwrap();
            r.spine.flush(r.slot).unwrap();
        }
        let order: Vec<(usize, u64)> = r.fake.submits.lock().iter().map(|s| (s.0, s.1)).collect();
        let at = |q: usize, v: u64| order.iter().position(|&o| o == (q, v)).unwrap_or_else(|| panic!("{q}/{v} missing from {order:?}"));
        assert_eq!(order.len(), 4, "{order:?}");
        assert!(at(r.slot, g1) < at(slot2, c2), "c2 waits for g1: {order:?}");
        assert!(at(slot2, c1) < at(r.slot, g2), "g2 waits for c1: {order:?}");
    }

    /// (d) A command through a descriptor a shader wrote waits for the other queue's newest batch that wrote an image, and records one
    /// global barrier only when an image of this queue was written since the last one.
    #[test]
    fn live_a_command_through_a_descriptor_a_shader_wrote_waits_for_the_other_queues_image_writer_and_barriers_once() {
        let r = Rig::new(true);
        let (slot2, mut rec2) = second_queue(&r);
        let img = vk::Image::from_raw(0x6001);
        let other = vk::Image::from_raw(0x6002);
        let color = vk::ImageAspectFlags::COLOR;
        let g1 = r.spine.open_value(r.slot);
        r.queue.rec.lock().image_use(img, color, Use::Write);
        let c1 = r.spine.open_value(slot2);
        assert!(rec2.would_sync_unbounded_images(false), "gfx wrote an image in a batch this queue is not ordered after");
        rec2.sync_unbounded_images(false);
        assert!(!rec2.would_sync_unbounded_images(false), "now it waits for it");
        let barriers = |ops: &[String]| ops.iter().filter(|o| *o == "barrier_all").count();
        // This queue wrote nothing: the batch's own opening barrier is the only one.
        rec2.cmd();
        r.spine.flush(slot2).unwrap();
        assert!(r.fake.submits.lock().iter().all(|s| s.0 != slot2), "held until the gfx batch is submitted");
        r.spine.flush(r.slot).unwrap();
        r.spine.flush(slot2).unwrap();
        assert_eq!(barriers(&ops_on(&r, slot2, c1)), 1, "{:?}", ops_on(&r, slot2, c1));
        let st = r.arena.life().stats();
        assert_eq!((st.unbounded_syncs.load(Ordering::Relaxed), st.unbounded_waits.load(Ordering::Relaxed)), (1, 1));
        // A declared image write on this queue is owed one barrier before a later command through such a descriptor, and once.
        let c2 = r.spine.open_value(slot2);
        rec2.image_use(other, color, Use::Write);
        assert!(rec2.would_sync_unbounded_images(false));
        rec2.sync_unbounded_images(false);
        assert!(!rec2.would_sync_unbounded_images(false));
        rec2.sync_unbounded_images(false);
        rec2.cmd();
        r.spine.flush(slot2).unwrap();
        assert_eq!(barriers(&ops_on(&r, slot2, c2)), 2, "the opening barrier and one for the write: {:?}", ops_on(&r, slot2, c2));
        let _ = g1;
    }

    /// A write through a descriptor no command named may have written any image: another queue's later command through such a
    /// descriptor waits for the batch, and the next image use of the same queue starts with a global barrier.
    #[test]
    fn live_a_write_through_a_descriptor_no_command_named_is_waited_for_by_the_other_queue() {
        let r = Rig::new(true);
        let (slot2, mut rec2) = second_queue(&r);
        let color = vk::ImageAspectFlags::COLOR;
        let v2 = r.spine.open_value(slot2);
        rec2.write_unbounded(true);
        assert!(r.queue.rec.lock().would_sync_unbounded_images(false));
        let gv = r.spine.open_value(r.slot);
        r.queue.rec.lock().sync_unbounded_images(false);
        r.queue.rec.lock().cmd();
        r.spine.flush(r.slot).unwrap();
        assert!(r.fake.submits.lock().iter().all(|s| s.0 != r.slot), "gfx waits for queue 2's batch, which is not submitted");
        r.spine.flush(slot2).unwrap();
        r.spine.flush(r.slot).unwrap();
        let order: Vec<(usize, u64)> = r.fake.submits.lock().iter().map(|s| (s.0, s.1)).collect();
        assert_eq!(order, vec![(slot2, v2), (r.slot, gv)], "{order:?}");
        // The same queue's next image use after its own unbounded write starts with a global barrier.
        let c = r.spine.open_value(slot2);
        rec2.write_unbounded(true);
        rec2.image_use(vk::Image::from_raw(0x7001), color, Use::Read);
        r.spine.flush(slot2).unwrap();
        let ops = ops_on(&r, slot2, c);
        assert_eq!(ops.iter().filter(|o| *o == "barrier_all").count(), 2, "{ops:?}");
    }

    // ---- L2: the live recorder keeps the replay recorder's hazard rules (epoch, reads and writes through an address no range names, layouts) ----

    /// The global barriers the rig's recorders have recorded so far.
    fn barriers_of(r: &Rig) -> impl Fn() -> usize {
        let log = r.log.clone();
        move || log.lock().iter().filter(|(_, w)| w == "barrier_all").count()
    }

    #[test]
    fn live_the_epoch_moves_as_the_replay_recorders_does() {
        use super::super::issue::barrier::hazard_rules;
        let r = Rig::new(true);
        let mut rec = r.queue.rec.lock();
        hazard_rules::epoch_rules(&mut *rec, r.buf(BASE + 0x1000, 0x40), r.buf(BASE + 0x4000, 8));
    }

    #[test]
    fn live_a_read_through_an_address_no_range_names_is_waited_for_by_the_next_write_only() {
        use super::super::issue::barrier::hazard_rules;
        let r = Rig::new(true);
        let count = barriers_of(&r);
        let mut rec = r.queue.rec.lock();
        let ranges = [r.buf(BASE + 0x1000, 0x40), r.buf(BASE + 0x2000, 0x40), r.buf(BASE + 0x3000, 0x40)];
        hazard_rules::read_debt_rules(&mut *rec, ranges, Some(vk::Image::from_raw(0x7a01)), Some(&count));
    }

    #[test]
    fn live_a_write_through_an_address_no_range_names_is_waited_for_by_the_next_use_of_anything() {
        use super::super::issue::barrier::hazard_rules;
        let r = Rig::new(true);
        let count = barriers_of(&r);
        let mut rec = r.queue.rec.lock();
        let ranges = [r.buf(BASE + 0x1000, 0x40), r.buf(BASE + 0x2000, 0x40), r.buf(BASE + 0x3000, 0x40)];
        hazard_rules::write_debt_rules(&mut *rec, ranges, Some(vk::Image::from_raw(0x7a02)), Some(&count));
    }

    /// A CP write, fill and copy move the epoch (a descriptor resolve batched across one is stale); the CP barrier does not pay the
    /// debts for a write through an address no range names (it makes the writes available to the transfer and the host only), so the
    /// next use after the CP operation still starts with a global barrier.
    #[test]
    fn live_a_cp_operation_moves_the_epoch_and_leaves_the_debts_owed() {
        let r = Rig::new(true);
        let count = barriers_of(&r);
        let mut rec = r.queue.rec.lock();
        let (a, b, c) = (r.buf(BASE + 0x1000, 0x40), r.buf(BASE + 0x2000, 0x40), r.buf(BASE + 0x3000, 0x40));
        rec.cmd();
        let n0 = count();
        let e = rec.write_epoch();
        rec.cp_write(a, &[0; 16]).unwrap();
        assert_eq!(rec.write_epoch(), e + 1, "a CP write");
        rec.cp_fill(b, 0xAB).unwrap();
        assert_eq!(rec.write_epoch(), e + 2, "a CP fill");
        rec.cp_copy(a, c).unwrap();
        assert_eq!(rec.write_epoch(), e + 3, "a CP copy");
        assert_eq!(count(), n0, "no debt: no global barrier");
        // The debt for a write through an address no range names survives a CP write.
        rec.write_unbounded(true);
        let e = rec.write_epoch();
        rec.cp_write(a, &[1; 16]).unwrap();
        assert_eq!(rec.write_epoch(), e + 1);
        assert_eq!(count(), n0, "the CP write records the CP barrier, not a global one");
        assert!(rec.would_barrier(b, Use::Read));
        rec.buffer_use(b, Use::Read);
        assert_eq!(count(), n0 + 1, "the next use pays the debt");
        // A CP fill is a use of its destination: it pays a debt owed to it.
        rec.write_unbounded(false);
        rec.cp_fill(c, 7).unwrap();
        assert_eq!(count(), n0 + 2);
        rec.buffer_use(b, Use::Read);
        assert_eq!(count(), n0 + 2, "paid once");
    }

    /// A new batch begins with one global barrier, which covers every debt the queue owed; the epoch never goes back.
    #[test]
    fn live_a_new_batch_settles_the_debts_and_the_epoch_keeps_counting() {
        let r = Rig::new(true);
        let a = r.buf(BASE + 0x1000, 0x40);
        let v1 = r.spine.open_value(r.slot);
        let e1 = {
            let mut rec = r.queue.rec.lock();
            rec.cmd();
            rec.read_unbounded();
            rec.write_unbounded(true);
            assert!(rec.would_barrier(a, Use::Write));
            rec.write_epoch()
        };
        r.spine.flush(r.slot).unwrap();
        let v2 = r.spine.open_value(r.slot);
        assert!(v2 > v1);
        {
            let mut rec = r.queue.rec.lock();
            rec.cmd();
            assert_eq!(rec.write_epoch(), e1, "nothing was written");
            assert!(!rec.would_barrier(a, Use::Write) && !rec.would_barrier(a, Use::Read), "the new batch's first barrier covers both debts");
            rec.buffer_use(a, Use::Write);
            assert_eq!(rec.write_epoch(), e1 + 1);
        }
        r.spine.flush(r.slot).unwrap();
        assert_eq!(ops_on(&r, r.slot, v2).iter().filter(|o| *o == "barrier_all").count(), 1, "only the batch's own first barrier: {:?}", ops_on(&r, r.slot, v2));
        assert_eq!(ops_on(&r, r.slot, v1).iter().filter(|o| *o == "barrier_all").count(), 1);
    }

    /// Every use of an image tells the bindless key table the layout the use needs (Vulkan, "Image Layouts": the layout an access
    /// needs), whether or not a barrier was recorded for it; a batch's end tells it the home layout of an image that goes home.
    #[test]
    fn live_an_image_use_tells_the_key_table_the_layout_it_needs() {
        use super::super::issue::barrier::tests_seen;
        use vk::ImageLayout as L;
        let r = Rig::new(true);
        let (color, ds) = (vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
        // (use, aspect, layout the use needs, layouts told in all once the batch has ended: a layout that is not home goes home)
        let cases = [
            (Use::Read, color, L::SHADER_READ_ONLY_OPTIMAL, vec![L::SHADER_READ_ONLY_OPTIMAL, L::GENERAL]),
            (Use::Write, color, L::GENERAL, vec![L::GENERAL]),
            (Use::Indirect, color, L::GENERAL, vec![L::GENERAL]),
            (Use::Color, color, L::COLOR_ATTACHMENT_OPTIMAL, vec![L::COLOR_ATTACHMENT_OPTIMAL, L::GENERAL]),
            (Use::TransferSrc, color, L::TRANSFER_SRC_OPTIMAL, vec![L::TRANSFER_SRC_OPTIMAL, L::GENERAL]),
            (Use::TransferDst, color, L::TRANSFER_DST_OPTIMAL, vec![L::TRANSFER_DST_OPTIMAL, L::GENERAL]),
            (Use::Read, ds, L::DEPTH_STENCIL_READ_ONLY_OPTIMAL, vec![L::DEPTH_STENCIL_READ_ONLY_OPTIMAL]),
            (Use::Depth { write: true }, ds, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, vec![L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, L::DEPTH_STENCIL_READ_ONLY_OPTIMAL]),
            (Use::Depth { write: false }, ds, L::DEPTH_STENCIL_READ_ONLY_OPTIMAL, vec![L::DEPTH_STENCIL_READ_ONLY_OPTIMAL]),
            (Use::DepthSplit { depth_writes: false }, ds, L::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL, vec![L::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL, L::DEPTH_STENCIL_READ_ONLY_OPTIMAL]),
            (Use::DepthSplit { depth_writes: true }, ds, L::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL, vec![L::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL, L::DEPTH_STENCIL_READ_ONLY_OPTIMAL]),
        ];
        let images: Vec<vk::Image> = (0..cases.len() as u64).map(|i| vk::Image::from_raw(0x7b00 + i)).collect();
        {
            let mut rec = r.queue.rec.lock();
            for (&(u, aspect, need, _), &img) in cases.iter().zip(&images) {
                rec.image_use(img, aspect, u);
                assert_eq!(tests_seen::of(img), vec![need], "{u:?} on {aspect:?}");
            }
        }
        r.spine.flush(r.slot).unwrap();
        for (&(u, aspect, _, ref all), &img) in cases.iter().zip(&images) {
            assert_eq!(&tests_seen::of(img), all, "{u:?} on {aspect:?} after the batch ended");
        }
    }

    /// A use that needs no barrier (the image rests in the layout the use needs) is told too: the first use of a born image at its home
    /// layout in a later batch.
    #[test]
    fn live_a_use_that_needs_no_barrier_tells_the_key_table_too() {
        use super::super::issue::barrier::tests_seen;
        let r = Rig::new(true);
        let img = vk::Image::from_raw(0x7c01);
        let color = vk::ImageAspectFlags::COLOR;
        let v1 = r.spine.open_value(r.slot);
        r.queue.rec.lock().image_use(img, color, Use::Write);
        r.spine.flush(r.slot).unwrap();
        let v2 = r.spine.open_value(r.slot);
        r.queue.rec.lock().image_use(img, color, Use::Write);
        r.spine.flush(r.slot).unwrap();
        assert_eq!(tests_seen::of(img), vec![vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL]);
        let n = |ops: &[String]| ops.iter().filter(|o| *o == "image_barrier").count();
        assert_eq!((n(&ops_on(&r, r.slot, v1)), n(&ops_on(&r, r.slot, v2))), (1, 0), "UNDEFINED to GENERAL once, then nothing: {:?}", ops_on(&r, r.slot, v2));
    }

    /// The carry that declares a command's earlier images again in the new batch tells the key table the layout they are put in, after the
    /// closed batch told it their home.
    #[test]
    fn live_a_carry_tells_the_key_table_each_layout_in_the_order_recorded() {
        use super::super::issue::barrier::tests_seen;
        use vk::ImageLayout as L;
        let r = Rig::new(true);
        let (slot2, mut rec2) = second_queue(&r);
        let (a, b) = (vk::Image::from_raw(0x7d01), vk::Image::from_raw(0x7d02));
        let color = vk::ImageAspectFlags::COLOR;
        r.queue.rec.lock().image_use(b, color, Use::Write);
        rec2.image_use(a, color, Use::Color);
        rec2.image_use(b, color, Use::Read); // waits for the gfx batch: closes the batch that holds a, which declares a again
        assert_eq!(tests_seen::of(a), vec![L::COLOR_ATTACHMENT_OPTIMAL, L::GENERAL, L::COLOR_ATTACHMENT_OPTIMAL]);
        assert_eq!(tests_seen::of(b), vec![L::GENERAL, L::SHADER_READ_ONLY_OPTIMAL]);
        rec2.cmd();
        r.spine.flush(slot2).unwrap();
        r.spine.flush(r.slot).unwrap();
        r.spine.flush(slot2).unwrap();
        assert_eq!(tests_seen::of(a).last(), Some(&L::GENERAL), "home at the end");
    }

    #[test]
    fn live_carry_records_earlier_claims_when_a_later_image_was_buried() {
        let r = Rig::new(true);
        let (slot2, mut rec2) = second_queue(&r);
        let ready = vk::Image::from_raw(0x7d11);
        let stale = vk::Image::from_raw(0x7d12);
        let dependency = vk::Image::from_raw(0x7d13);
        let color = vk::ImageAspectFlags::COLOR;

        r.queue.rec.lock().image_use(dependency, color, Use::Write);
        rec2.image_uses(&[ImageUse::color(ready, (0, 1)), ImageUse::new(stale, color, Use::Read)]);
        let before = r.spine.open_value(slot2);
        r.arena.life().bury(stale);

        // Waiting on dependency splits the batch and redeclares the earlier uses.
        rec2.image_use(dependency, color, Use::Read);
        assert_eq!(rec2.failed(), Some(super::super::imagelife::USED_AFTER_RESHAPE));
        let after = r.spine.open_value(slot2);
        assert!(after > before);
        assert_eq!(r.arena.life().last_of(stale)[slot2], before);
        assert_eq!(r.arena.life().last_of(dependency)[slot2], 0);

        // The new batch claimed ready. Its home barrier will start from COLOR_ATTACHMENT_OPTIMAL.
        // Record the transition to that layout even though the draw was refused.
        assert_eq!(r.arena.life().last_of(ready)[slot2], after);
        let moves: Vec<_> = lines_on(&r.log, rec2.current_cb().as_raw()).into_iter()
            .filter(|line| line.starts_with("images_move"))
            .collect();
        assert_eq!(moves, ["images_move 1"]);
    }

    /// The layouts a list of steps leaves its images in are told in the order of the list (the moves before a command through a descriptor
    /// a shader wrote, a batch's return home).
    #[test]
    fn live_the_steps_of_a_move_tell_the_key_table_where_each_image_went() {
        use super::super::issue::barrier::tests_seen;
        use vk::ImageLayout as L;
        let color = vk::ImageAspectFlags::COLOR;
        let (a, b) = (vk::Image::from_raw(0x7e01), vk::Image::from_raw(0x7e02));
        note_steps(&[]);
        note_steps(&[
            (a, color, ImgStep { old: L::COLOR_ATTACHMENT_OPTIMAL, new: L::GENERAL, after_write: true, locations: None, range: Subresources::WHOLE }),
            (b, color, ImgStep { old: L::SHADER_READ_ONLY_OPTIMAL, new: L::GENERAL, after_write: true, locations: None, range: Subresources::WHOLE }),
            (a, color, ImgStep { old: L::GENERAL, new: L::SHADER_READ_ONLY_OPTIMAL, after_write: false, locations: None, range: Subresources::WHOLE }),
        ]);
        assert_eq!(tests_seen::of(a), vec![L::GENERAL, L::SHADER_READ_ONLY_OPTIMAL]);
        assert_eq!(tests_seen::of(b), vec![L::GENERAL]);
    }

    #[test]
    fn live_epochs_complete_an_epoch_only_when_every_queue_finished_the_next_one_too() {
        let mut e = Epochs::default();
        let done = std::cell::Cell::new([0u64; MAX_QUEUES]);
        let d = |s: usize| done.get()[s];
        let mut snap = [0u64; MAX_QUEUES];
        snap[0] = 3;
        snap[2] = 1;
        assert_eq!(e.end(snap, &d), (1, None), "the first flip: nothing before epoch 0");
        snap[0] = 5;
        assert_eq!(e.end(snap, &d), (2, None), "epoch 0 needs all of epoch 1 finished too");
        done.set([4, 0, 1, 0, 0, 0, 0, 0]);
        snap[0] = 6;
        assert_eq!(e.end(snap, &d), (3, None), "queue 0 has not finished what epoch 1 recorded (5)");
        done.set([6, 0, 1, 0, 0, 0, 0, 0]);
        // Everything recorded through epoch 3 is finished: epochs 0, 1 and 2 are complete; epoch 3 waits for the next flip.
        assert_eq!(e.end(snap, &d), (4, Some(2)));
        assert_eq!(e.end(snap, &d), (5, Some(3)), "an idle queue does not hold an epoch back");
    }

    /// The gate the image store frees a retired surface by: every queue's last use of the image is finished, and an image no queue ever
    /// used is free at once; freeing forgets the image, so a new image of the same handle is new.
    #[test]
    fn a_retired_image_is_freed_only_when_every_queue_finished_its_last_use() {
        use super::super::issue::seam::{RetireGate as _, Use};
        let life = ImageLife::new();
        let image = vk::Image::from_raw(0x51);
        let done = std::cell::Cell::new([0u64; MAX_QUEUES]);
        let d = |s: usize| done.get()[s];
        let gate = RetireGate { life: &life, done: &d };
        assert!(gate.passed(image), "no queue used it");
        let covered = |_: usize, _: u64| true;
        life.enter(0, image, vk::ImageAspectFlags::COLOR, Use::Write, 3, &covered).unwrap();
        life.enter(2, image, vk::ImageAspectFlags::COLOR, Use::Read, 8, &covered).unwrap();
        assert!(!gate.passed(image));
        done.set([3, 0, 7, 0, 0, 0, 0, 0]);
        assert!(!gate.passed(image), "queue 2 has not reached 8");
        assert!(!gate.passed(image), "asking does not forget");
        done.set([3, 0, 8, 0, 0, 0, 0, 0]);
        assert!(gate.passed(image));
        gate.forget(image);
        assert!(life.others_last(1, image).is_empty(), "the image is forgotten: a later image of the handle waits for nothing");
        life.close_batch(0, vk::CommandBuffer::from_raw(1));
        life.close_batch(2, vk::CommandBuffer::from_raw(1));
        assert_eq!(life.enter(1, image, vk::ImageAspectFlags::COLOR, Use::Write, 1, &covered).unwrap().unwrap().old, vk::ImageLayout::UNDEFINED);
    }

    /// The ranges a decommit gave back are joined before the image store looks at them: sorted, overlapping and touching ones one.
    #[test]
    fn decommitted_ranges_are_joined_before_the_store_looks() {
        assert_eq!(merged(vec![]), vec![]);
        assert_eq!(merged(vec![(30, 40), (10, 20), (20, 25), (12, 14), (50, 60), (41, 42)]), vec![(10, 25), (30, 40), (41, 42), (50, 60)]);
        assert_eq!(merged(vec![(0, 100), (10, 20)]), vec![(0, 100)]);
    }

    /// More decommits than the list holds between two flips lose no range: every pushed range is still covered, the list stays bounded,
    /// and only the smallest gaps are named gone too. Below the limit nothing is changed or widened.
    #[test]
    fn a_full_decommit_list_is_coalesced_not_dropped() {
        // Regular case: under the limit, pushes are kept as given, in order, nothing widened.
        let mut small = Vec::new();
        for i in 0..8u64 {
            assert_eq!(push_gone(&mut small, 16, (i * 0x2000, i * 0x2000 + 0x1000)), 0);
        }
        assert_eq!(small, (0..8u64).map(|i| (i * 0x2000, i * 0x2000 + 0x1000)).collect::<Vec<_>>());
        // Overflow: 40 pages with 0x1000 holes, then one far page with a huge hole. Limit 16.
        let mut list = Vec::new();
        let mut pushed = Vec::new();
        let mut widened = 0;
        for i in 0..40u64 {
            let r = (i * 0x2000, i * 0x2000 + 0x1000);
            pushed.push(r);
            widened += push_gone(&mut list, 16, r);
            assert!(list.len() <= 16, "the list never grows past its limit");
        }
        let far = (0x4000_0000u64, 0x4000_1000u64);
        pushed.push(far);
        widened += push_gone(&mut list, 16, far);
        let all = merged(list.clone());
        for &(s, e) in &pushed {
            assert!(all.iter().any(|&(a, b)| a <= s && e <= b), "{s:#x}..{e:#x} is still named gone");
        }
        assert!(widened > 0, "joining over gaps is counted");
        // Negative control: the big hole between the packed pages and the far page is the largest gap, so it is not covered.
        assert!(!all.iter().any(|&(a, b)| a <= 0x1000_0000 && 0x1000_0000 < b), "a far, untouched address is not named gone");
        // Every byte covered beyond the pushed ranges is accounted by `widened`.
        let covered: u64 = all.iter().map(|&(a, b)| b - a).sum();
        let exact: u64 = merged(pushed).iter().map(|&(a, b)| b - a).sum();
        assert_eq!(covered - exact, widened);
    }

    /// Ties and a limit of two still terminate within bounds and keep every range.
    #[test]
    fn coalescing_a_tiny_list_keeps_every_range() {
        let mut list = Vec::new();
        for i in 0..10u64 {
            push_gone(&mut list, 2, (i * 0x100, i * 0x100 + 0x10));
            assert!(list.len() <= 2);
        }
        let all = merged(list);
        for i in 0..10u64 {
            assert!(all.iter().any(|&(a, b)| a <= i * 0x100 && i * 0x100 + 0x10 <= b));
        }
    }

    // ---- the world lock is gone: each queue records alone; the image store and the book are behind short locks ----

    /// A reshape under another queue's use (RPERF-G315 g3, the ordered reshape): the queue that makes the copy of the old image waits on the
    /// GPU for the other queue's recorded use of it (no CPU wait), the old image is then buried, and the other queue's later use of it is
    /// refused by name and counted: never recorded into an image no one reads. Destroying the old image (the epoch rule) clears it.
    #[test]
    fn live_a_reshape_under_another_queues_use_copies_after_a_gpu_wait_and_refuses_the_later_use() {
        let r = Rig::new(true);
        let (slot2, mut rec2) = second_queue(&r);
        let old = vk::Image::from_raw(0x7700);
        let color = vk::ImageAspectFlags::COLOR;
        // Queue 2 (the compute family) holds the old image: its batch used it.
        let v2 = r.spine.open_value(slot2);
        rec2.image_use(old, color, Use::Write);
        // Queue 0 makes the surface larger: the copy reads the old image, so queue 0's batch waits for queue 2's (a timeline wait, recorded on
        // the device, never a CPU wait).
        let v0 = r.spine.open_value(r.slot);
        {
            let mut rec0 = r.queue.rec.lock();
            rec0.image_use(old, color, Use::TransferSrc);
            assert_eq!(rec0.failed(), None, "the use that waits is not refused");
        }
        let st = r.arena.life().stats();
        assert_eq!(st.cross_waits.load(Ordering::Relaxed), 1, "the copy waited for queue 2's use of the old image");
        let _ = (v0, v2);
        // The store buries the old image once the copy is recorded.
        r.arena.life().bury(old);
        // Queue 2's call goes on and uses the old image again: refused by name, counted, nothing recorded for it.
        rec2.image_use(old, color, Use::Read);
        assert_eq!(rec2.failed(), Some(super::super::imagelife::USED_AFTER_RESHAPE));
        assert_eq!(st.used_after_reshape.load(Ordering::Relaxed), 1);
        // Queue 0 may not use it either.
        r.queue.rec.lock().image_use(old, color, Use::Read);
        assert_eq!(st.used_after_reshape.load(Ordering::Relaxed), 2);
        // Freed by the epoch rule: the handle is a new image.
        let last = r.arena.life().retire(old);
        assert!(last.iter().any(|v| *v != 0), "the old image names the queues' last uses: it is freed once they are done");
        rec2.image_use(old, color, Use::Write);
        assert_eq!(rec2.failed(), None, "a new image of the handle is used again");
    }

    /// A draw group that is open when another queue reshapes a surface it draws into: the group's next use of the buried image is refused by
    /// name (the draw is refused, nothing is recorded into the image no one reads) and the group does not hold the reshape back.
    #[test]
    fn live_an_open_group_that_draws_into_a_reshaped_surface_is_refused_at_its_next_use() {
        let r = Rig::new(true);
        let color = vk::ImageAspectFlags::COLOR;
        let target = vk::Image::from_raw(0x7800);
        r.queue.rec.lock().image_use(target, color, Use::Color);
        r.arena.life().bury(target);
        let mut rec = r.queue.rec.lock();
        rec.begin_call();
        rec.image_use(target, color, Use::Color);
        assert_eq!(rec.failed(), Some(super::super::imagelife::USED_AFTER_RESHAPE));
    }

    #[test]
    fn live_flight_frees_only_what_no_earlier_call_can_hold_and_a_fake_destroy_never_frees_a_held_image() {
        // The protocol: a call enters, takes the current image under the store's lock; the burier replaces it under the same lock and
        // stamps the old one with the tick; it is freed only when no call that began at or before the stamp is still running.
        let f = Flight::default();
        f.enter(0);
        let t = f.now();
        assert!(!f.clear(t), "queue 0 began its call before the stamp");
        f.enter(1);
        assert!(!f.clear(t));
        f.leave(0);
        assert!(f.clear(t), "queue 1 began after the stamp: it cannot hold the old image");
        f.leave(1);
        assert!(f.clear(f.now()));

        struct State {
            current: u32,
            doomed: Vec<(u32, u64)>,
            freed: u32,
        }
        let flight = Arc::new(Flight::default());
        let state = Arc::new(std::sync::Mutex::new(State { current: 0, doomed: Vec::new(), freed: 0 }));
        let held: Arc<std::sync::Mutex<HashMap<u32, u32>>> = Arc::new(std::sync::Mutex::new(HashMap::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let mut workers = Vec::new();
        for slot in 0..MAX_QUEUES.min(4) {
            let (flight, state, held, stop) = (flight.clone(), state.clone(), held.clone(), stop.clone());
            workers.push(std::thread::spawn(move || {
                let mut calls = 0u64;
                while !stop.load(Ordering::SeqCst) {
                    let _call = InCall::new(&flight, slot);
                    let id = state.lock().unwrap().current;
                    *held.lock().unwrap().entry(id).or_insert(0) += 1;
                    std::thread::yield_now();
                    *held.lock().unwrap().get_mut(&id).unwrap() -= 1;
                    calls += 1;
                }
                calls
            }));
        }
        let burier = {
            let (flight, state, held, stop) = (flight.clone(), state.clone(), held.clone(), stop.clone());
            std::thread::spawn(move || {
                for _ in 0..3000 {
                    let mut st = state.lock().unwrap();
                    let old = st.current;
                    st.current += 1;
                    let at = flight.now();
                    st.doomed.push((old, at));
                    let (free, keep): (Vec<_>, Vec<_>) = st.doomed.drain(..).partition(|&(_, t)| flight.clear(t));
                    st.doomed = keep;
                    for (id, _) in free {
                        // The fake destroy: nothing a call holds may be freed.
                        assert_eq!(held.lock().unwrap().get(&id).copied().unwrap_or(0), 0, "image {id} was freed while a call held it");
                        st.freed += 1;
                    }
                    drop(st);
                    std::thread::yield_now();
                }
                stop.store(true, Ordering::SeqCst);
            })
        };
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            burier.join().unwrap();
            let calls: u64 = workers.into_iter().map(|w| w.join().unwrap()).sum();
            tx.send(calls).unwrap();
        });
        let calls = rx.recv_timeout(Duration::from_secs(30)).expect("the watchdog: the threads finished");
        assert!(calls > 0 && state.lock().unwrap().freed > 0, "calls {calls}, freed {}", state.lock().unwrap().freed);
    }

    /// Four queues, each on its own thread, run refused dispatches (each a note and an unknown writer) while a fifth thread flips
    /// and a pump completes batches. No world lock: the queues record alone. A 30 s watchdog; the stamps the queues got increase.
    #[test]
    fn live_four_queues_dispatch_and_skip_while_flips_retires_and_grows_run_on_a_fifth_thread() {
        let fake = Arc::new(Fake::default());
        let host = Arc::new(SparseHost::new());
        *fake.mem.lock() = Some(host.clone());
        let spine = Spine::new(fake.clone(), host.clone(), quick());
        spine.set_live();
        let arena = Arc::new(LiveArena::new(host.clone(), Arc::new(OneWindow), spine.clone()));
        let shared = LiveShared::new(arena.clone(), Arc::new(NoShaders), Box::new(PinStore::default()), None, Box::new(|| Ok(Box::new(NoDraw::plain()) as Box<dyn DrawSkip>)));
        let log: Log = Arc::new(Mutex::new(Vec::new()));
        let mut queues = Vec::new();
        for (i, id) in [crate::gpu::GFX, 1, 2, 3].into_iter().enumerate() {
            let slot = spine.attach(id, &format!("q{i}")).unwrap();
            let ring = FakeRing { used: 0, cap: u64::MAX, resets: Arc::new(AtomicU64::new(0)) };
            let (queue, dispatch, _draws) = queue_parts(shared.clone(), spine.clone(), slot, id == crate::gpu::GFX, Arc::new(NoSlots), Box::new(LogOps(log.clone(), fake.clone())), Box::new(ring));
            queues.push((id, slot, queue, dispatch));
        }
        let pump = Pump::start(&fake, &spine);
        let per_queue = 1500u64;
        let flipper_queue = queues[0].2.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let flips = {
            let (stop, shared) = (stop.clone(), shared.clone());
            std::thread::spawn(move || {
                let mut n = 0u64;
                while !stop.load(Ordering::SeqCst) {
                    flipper_queue.flip();
                    // (A reader of the book while the queues publish: the wait report and a CP copy's check.)
                    let _ = shared.wait_note(BASE);
                    n += 1;
                    std::thread::yield_now();
                }
                n
            })
        };
        let mut threads = Vec::new();
        for (id, slot, _queue, mut dispatch) in queues {
            threads.push(std::thread::spawn(move || {
                let regs = Regs::new();
                let d = DispatchPacket { groups: Some([1, 1, 1]), indirect: None, initiator: crate::gpu::native_frame::compute::INITIATOR_COMPUTE_SHADER_EN, predicated: false };
                let mut skips = 0u64;
                for k in 0..per_queue {
                    let at = At { queue: id, submit: 1, packet: 0x500 + 4 * k, seq: 2 * k };
                    if matches!(dispatch.dispatch(&at, &d, 0xd07cc984c3426d63, &regs), Verdict::Skip(_)) {
                        skips += 1;
                    }
                    dispatch.skipped(&At { seq: 2 * k + 1, ..at }, Some(0x1234), &regs, "test_skipped");
                }
                (slot, skips)
            }));
        }
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let done: Vec<(usize, u64)> = threads.into_iter().map(|t| t.join().unwrap()).collect();
            tx.send(done).unwrap();
        });
        let done = rx.recv_timeout(Duration::from_secs(30)).expect("the watchdog: four queues of dispatches finished");
        stop.store(true, Ordering::SeqCst);
        let flipped = flips.join().unwrap();
        drop(pump);
        assert!(flipped > 0);
        assert!(done.iter().all(|&(_, skips)| skips == per_queue), "every dispatch was refused by name: {done:?}");
        // The ring (keyed by the stamp) holds each publishing call once; per queue the commands come in the order the queue made them.
        let ring = shared.ring.lock();
        let mut by_slot: HashMap<usize, Vec<u64>> = HashMap::new();
        for (_, r) in ring.by_rseq.iter() {
            by_slot.entry(r.slot).or_default().push(r.seq);
        }
        for (slot, seqs) in by_slot {
            assert!(seqs.windows(2).all(|w| w[0] < w[1]), "slot {slot}: stamps increase with the queue's own order");
        }
        assert!(shared.book.stats.book_w.takes() >= 4 * per_queue, "each noting call took the book's write lock once");
    }

    #[test]
    fn live_the_image_store_and_the_book_are_independent_locks() {
        let r = Rig::with_images(true, Box::new(PinStore::default()));
        let sh = r.queue.shared.clone();
        // The book's write lock is held: an image fetch needs no book and finishes.
        let book = sh.book.book.write();
        let (tx, rx) = std::sync::mpsc::channel();
        let s2 = sh.clone();
        std::thread::spawn(move || {
            let arena = super::super::issue::seam::fakes::OneRun { base: 0x1000, bytes: vec![0; 16], save_holes: Vec::new() };
            let (mut rec, mut holes) = (super::super::issue::seam::fakes::NoteRecorder::default(), super::super::issue::seam::fakes::HoleList::default());
            let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
            let mut a = LockedImages::new(s2, 0);
            a.texture(&mut io, &[0x40, 0, 0, 0, 0, 0, 0, 0], false).unwrap();
            a.release();
            tx.send(()).unwrap();
        });
        rx.recv_timeout(Duration::from_secs(5)).expect("an image fetch finished while the book was write-locked");
        drop(book);
        // The image store is held: a publish needs no image store and finishes.
        let images = sh.images.lock();
        let (tx, rx) = std::sync::mpsc::channel();
        let (s3, spine) = (sh.clone(), r.spine.clone());
        let slot = r.slot;
        std::thread::spawn(move || {
            let mut delta = Unrun { cmd: 5, ..Unrun::default() };
            delta.note(GuestRange { base: BASE + 0x2000, len: 0x40 });
            assert!(s3.publish(&delta, slot, &spine).is_some());
            tx.send(()).unwrap();
        });
        rx.recv_timeout(Duration::from_secs(5)).expect("a publish finished while the image store was locked");
        drop(images);
        assert!(r.arena.words.covers(BASE + 0x2000, 0x40), "the publish reached the word book");
    }

    /// A store that records every call it receives that `LockedImages` is to forward (the trait defaults would answer these without a record).
    #[derive(Default)]
    struct RecStore {
        log: Arc<Mutex<Vec<String>>>,
        /// What `texture_pre_draw_copy` answers: a refusal name, or a surface of the T#'s first dword.
        refuse: Option<&'static str>,
        /// A cell of every view is owed a refill: `refill_overwrite` asks for the rectangles and arms them.
        owed: bool,
        /// What `refill_for_slots` answers (None: Ok), and what `refill_owed` answers.
        slots_refuse: Option<&'static str>,
        owed_answer: bool,
        /// Note the live caller's slot in the log (off in the older tests, which count the log's lines).
        note_caller: bool,
        /// The store's own armed list (`Refill::armed`): set by `refill_overwrite`, taken by the next bind.
        armed: Vec<(u32, super::super::images::CoverRect)>,
        /// What `texture_booker` answers: (texture base, the booking command's key).
        bookers: Vec<(u64, u64)>,
        /// The feed's pending work, once `attach_sparse` gave it: `map_work` takes it, as the real store's does.
        pending: Option<Arc<super::super::images::sparse::host::PendingMaps>>,
        /// A queue recorder to look at from inside `map_work` (set after the rig is made): the log says whether it was held.
        rec_probe: Option<Arc<Mutex<Option<Arc<Mutex<SpineRecorder>>>>>>,
    }

    impl ImageStore for RecStore {
        fn texture(&mut self, _io: &mut Io<'_>, t: &[u32; 8], _w: bool) -> Result<Surface, &'static str> {
            let armed = std::mem::take(&mut self.armed);
            self.log.lock().push(format!("bind {:#x} armed={armed:?}", t[0]));
            Err("image_unresolved")
        }
        fn live_caller(&mut self, slot: usize) {
            if self.note_caller {
                self.log.lock().push(format!("live_caller {slot}"));
            }
        }
        fn attach_sparse(&mut self, _host: Option<super::super::images::sparse::host::SharedBinder>, _lane: Arc<super::super::images::sparse::feed::SparseLane>, pending: Arc<super::super::images::sparse::host::PendingMaps>) {
            self.pending = Some(pending);
        }
        fn map_work(&mut self, _io: &mut Io<'_>) {
            if let Some(pending) = &self.pending {
                pending.take();
            }
            let line = match &self.rec_probe {
                Some(probe) => {
                    let held = probe.lock().as_ref().is_some_and(|rec| rec.try_lock().is_none());
                    format!("map_work rec_held={held}")
                }
                None => "map_work".to_string(),
            };
            self.log.lock().push(line);
        }
        fn meta_filled_with(&mut self, r: GuestRange, word: u32, regs: Option<super::super::metaclear::ClearRegs>) {
            self.log.lock().push(format!("meta_filled_with {:#x}+{:#x} {word:#x} {regs:?}", r.base, r.len));
        }
        fn texture_booker(&self, base: u64) -> Option<u64> {
            self.log.lock().push(format!("texture_booker {base:#x}"));
            self.bookers.iter().find(|b| b.0 == base).map(|b| b.1)
        }
        fn track_writers(&mut self) {
            self.log.lock().push("track_writers".to_string());
        }
        // The four live-cell proofs the store alone can give: each answers only the one view it is told about (so a forward that dropped or
        // re-derived an argument, or fell to the trait default, shows in the answer).
        fn live_view_layer(&self, surface: Surface, layer: u32, layers: (u32, u32)) -> Option<GuestRange> {
            self.log.lock().push(format!("live_view_layer {:#x} {layer} {layers:?}", surface.base));
            (layers == (0, 4) && layer == 2).then_some(GuestRange { base: surface.base + 0x200, len: 0x100 })
        }
        fn live_view_stamps(&self, surface: Surface, layer: u32, layers: (u32, u32), rect: super::super::images::CoverRect) -> Option<(GuestRange, u64, u64)> {
            self.log.lock().push(format!("live_view_stamps {:#x} {layer} {layers:?} {rect:?}", surface.base));
            (layers == (0, 4) && rect == (0, 0, 8, 8)).then_some((GuestRange { base: surface.base, len: 0x40 }, 11, 12))
        }
        fn live_complete_stamps(&self, surface: Surface, layer: u32, layers: (u32, u32)) -> Option<(GuestRange, u64, u64)> {
            self.log.lock().push(format!("live_complete_stamps {:#x} {layer} {layers:?}", surface.base));
            (layers == (0, 4)).then_some((GuestRange { base: surface.base, len: 0x40 }, 21, 22))
        }
        fn live_dispatch_prior(&self, base: u64, image: vk::Image, layers: (u32, u32)) -> bool {
            self.log.lock().push(format!("live_dispatch_prior {base:#x} {} {layers:?}", image.as_raw()));
            image.as_raw() == 7 && layers == (1, 2)
        }
        fn set_live_flight(&mut self, _flight: Arc<super::super::lockstat::Flight>) {
            self.log.lock().push("set_live_flight".to_string());
        }
        fn set_live_life(&mut self, _life: Arc<super::super::imagelife::ImageLife>) {
            self.log.lock().push("set_live_life".to_string());
        }
        fn take_attempted(&mut self, slot: usize, attempted: &mut Vec<Span>, written: &mut Vec<Span>) {
            self.log.lock().push(format!("take_attempted {slot}"));
            attempted.clear();
            written.clear();
            attempted.push(Span { base: 0x50, lo: 0, hi: 1, first: 2, count: 3 });
        }
        fn refill_watch_begin(&mut self) {
            self.log.lock().push("watch_begin".to_string());
        }
        fn refill_watch_end(&mut self) -> Vec<super::super::issue::seam::RefillUse> {
            self.log.lock().push("watch_end".to_string());
            vec![super::super::issue::seam::RefillUse::Slots { epoch: 7 }, super::super::issue::seam::RefillUse::Target { base: 0x90, level: 0, layers: (1, 2) }]
        }
        fn refill_owed(&self, uses: &[super::super::issue::seam::RefillUse]) -> bool {
            self.log.lock().push(format!("refill_owed {}", uses.len()));
            self.owed_answer
        }
        fn refill_for_slots(&mut self, _io: &mut Io<'_>) -> Result<(), &'static str> {
            self.log.lock().push("refill_for_slots".to_string());
            self.slots_refuse.map_or(Ok(()), Err)
        }
        fn refill_overwrite(&mut self, tsharp: &[u32; 8], rects: &dyn Fn() -> Vec<(u32, super::super::images::CoverRect)>) {
            self.log.lock().push(format!("overwrite {:#x}", tsharp[0]));
            self.armed.clear();
            if self.owed {
                self.armed = rects();
            }
        }
        fn refill_overwritten(&mut self, base: u64, level: u32, rects: &dyn Fn() -> Vec<(u32, super::super::images::CoverRect)>) {
            self.log.lock().push(format!("overwritten {base:#x} {level} {:?}", rects()));
        }
        fn color_target(&mut self, _io: &mut Io<'_>, _r: &Regs, _s: u32) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn depth_target(&mut self, _io: &mut Io<'_>, _r: &Regs) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn sampler(&mut self, _s: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
            Err("sampler_unresolved")
        }
        fn written(&self, _base: u64) -> Option<Surface> {
            None
        }
        fn texture_pre_draw_copy(&mut self, _io: &mut Io<'_>, t: &[u32; 8], uses: ImageUses) -> Result<Surface, &'static str> {
            self.log.lock().push(format!("pre_draw_copy {:#x} {uses:?}", t[0]));
            match self.refuse {
                Some(n) => Err(n),
                None => Ok(Surface { base: u64::from(t[0]), image: vk::Image::null(), view: vk::ImageView::null(), format: vk::Format::UNDEFINED, extent: vk::Extent3D::default(), aspect: vk::ImageAspectFlags::COLOR, image_aspect: vk::ImageAspectFlags::COLOR }),
            }
        }
        fn mark_written_cover(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32), must: super::super::images::Must) {
            self.log.lock().push(format!("cover {base:#x} {lo} {hi} {layers:?} {must:?}"));
        }
        fn mark_written_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
            self.log.lock().push(format!("levels {base:#x} {lo} {hi} {layers:?}"));
        }
        fn census_names(&self) -> Vec<(&'static str, u64)> {
            self.log.lock().push("census_names".to_string());
            vec![("noted_t_uses", 3), ("noted_t_resource_level_0", 1)]
        }
        fn note_float_module(&mut self, handle: u64) {
            self.log.lock().push(format!("float_module {handle:#x}"));
        }
        fn note_scaled_store_module(&mut self, handle: u64) {
            self.log.lock().push(format!("scaled_store_module {handle:#x}"));
        }
        fn log_read(&self, base: u64, line: &dyn Fn() -> String) {
            self.log.lock().push(format!("log_read {base:#x} {}", line()));
        }
    }

    fn rec_locked(refuse: Option<&'static str>) -> (LockedImages, Arc<Mutex<Vec<String>>>, Rig) {
        let log = Arc::new(Mutex::new(Vec::new()));
        rec_locked_with(RecStore { log: log.clone(), refuse, ..RecStore::default() })
    }

    fn rec_locked_with(store: RecStore) -> (LockedImages, Arc<Mutex<Vec<String>>>, Rig) {
        let log = store.log.clone();
        let r = Rig::with_images(true, Box::new(store));
        // The rig's own set-up calls (the live flight and life, set through the lock) are not the test's.
        assert_eq!(log.lock().clone(), ["set_live_flight", "set_live_life"], "the rig sets the store's live flight and life through the forwarded calls");
        log.lock().clear();
        let locked = LockedImages::new(r.queue.shared.clone(), 0);
        (locked, log, r)
    }



    /// The method names of the `ImageStore` trait (every `fn` at the trait's own indent) and of `impl ImageStore for LockedImages`.
    fn trait_and_impl_methods() -> (Vec<String>, Vec<String>) {
        fn fns(src: &str, head: &str) -> Vec<String> {
            let from = src.find(head).unwrap_or_else(|| panic!("{head} is in the source"));
            let body = &src[from..];
            let end = body.find("\n}").expect("the block ends");
            body[..end].lines().filter_map(|l| l.strip_prefix("    fn ")).map(|l| l.split(|c: char| !(c.is_alphanumeric() || c == '_')).next().unwrap().to_string()).collect()
        }
        (fns(include_str!("issue/seam.rs"), "pub trait ImageStore {"), fns(include_str!("live.rs"), "impl ImageStore for LockedImages {"))
    }

    /// The live store forwards all image operations, including colour LOAD proof.
    #[test]
    fn colorload_live_image_store_forwards_attachment_proof() {
        let (tr, im) = trait_and_impl_methods();
        assert!(tr.len() > 60, "the trait was read: {}", tr.len());
        // Every method the live store leaves to the trait default carries a reason; a new trait method that is neither forwarded nor named here fails.
        // RUN_ALL_ONLY: reached only under run-all, WhatIf or the observation/census/picture diagnostics. The live store is `NativeImages<NoDiag>`
        // (`NoDiag`: WHAT_IF, SAVED_REPLAY, CENSUS and Pictures all off), whose own answer to each of these equals the default's (an empty list, `None`, `false`
        // or a no-op), so nothing the live game needs is dropped.
        // ROUTES: the default calls the wrapper's own forwarded method (`texture_used`, `refill_overwrite`, `refill_overwritten`), which keeps the queue's
        // caller, its arming of the overwrite marks and its map feed; a plain forward to the shared store would skip them.
        const RUN_ALL_ONLY: &str = "run-all or WhatIf only; the live store (NoDiag) answers what the default answers";
        const ROUTES: &str = "the default calls this wrapper's forwarded method, which keeps the queue's caller, arming and map feed";
        const LEFT_TO_DEFAULT: &[(&str, &str)] = &[
            ("publish_image_write", RUN_ALL_ONLY),
            ("publish_pass_clears", RUN_ALL_ONLY),
            ("texture_used_range", ROUTES),
            ("color_target_what_if", RUN_ALL_ONLY),
            ("color_pass_target_what_if", RUN_ALL_ONLY),
            ("depth_target_what_if", RUN_ALL_ONLY),
            ("depth_target_draw_what_if", RUN_ALL_ONLY),
            ("sampler_compare_what_if", RUN_ALL_ONLY),
            ("what_if_sampler_count", RUN_ALL_ONLY),
            ("what_if_color_source", RUN_ALL_ONLY),
            ("what_if_image_source", RUN_ALL_ONLY),
            ("what_if_buffer_readable", RUN_ALL_ONLY),
            ("census_names", RUN_ALL_ONLY),
            ("note_float_module", RUN_ALL_ONLY),
            ("note_arena_runs", RUN_ALL_ONLY),
            ("note_scaled_store_module", RUN_ALL_ONLY),
            ("note_compute_launch", RUN_ALL_ONLY),
            ("note_ps_order", RUN_ALL_ONLY),
            ("observe_texture", RUN_ALL_ONLY),
            ("observe_target", RUN_ALL_ONLY),
            ("observe_target_what_if", RUN_ALL_ONLY),
            ("observe_refill_slots", RUN_ALL_ONLY),
            ("observe_guest_sync_range", RUN_ALL_ONLY),
            ("observe_image_frame", RUN_ALL_ONLY),
            ("begin_range_replay", RUN_ALL_ONLY),
            ("observe_image_command", RUN_ALL_ONLY),
            ("finish_image_findings", RUN_ALL_ONLY),
            ("picture_what_if_visits", RUN_ALL_ONLY),
            ("finish_image_what_if", RUN_ALL_ONLY),
            ("observe_image_writes", RUN_ALL_ONLY),
            ("observed_attachment_refused", RUN_ALL_ONLY),
            ("observe_attachment_history", RUN_ALL_ONLY),
            ("replay_map_order_unproven", RUN_ALL_ONLY),
            ("what_if_color_attachment", RUN_ALL_ONLY),
            ("what_if_clear_claims", RUN_ALL_ONLY),
            ("observed_carried_writers", RUN_ALL_ONLY),
            ("observed_refused_writers", RUN_ALL_ONLY),
            ("observe_image_reads", RUN_ALL_ONLY),
            ("what_if_read_view", RUN_ALL_ONLY),
            ("attachment_cells", RUN_ALL_ONLY),
            ("what_if_carried_cover", RUN_ALL_ONLY),
            ("survey_sampler_branch", RUN_ALL_ONLY),
            ("unproven_draw_view", RUN_ALL_ONLY),
            ("take_prt_reads", RUN_ALL_ONLY),
            ("note_prt_resolver_reads", RUN_ALL_ONLY),
            ("prt_picture_key", RUN_ALL_ONLY),
            ("prt_picture_slot", RUN_ALL_ONLY),
            ("prt_picture_facts", RUN_ALL_ONLY),
            ("refill_overwrite_sealed", ROUTES),
            ("refill_overwritten_sealed", ROUTES),
            ("guest_sync_branch", RUN_ALL_ONLY),
            ("guest_sync_sealed", RUN_ALL_ONLY),
        ];
        let missing: Vec<&str> = tr.iter().filter(|m| !im.contains(m)).map(String::as_str).collect();
        let named: Vec<&str> = LEFT_TO_DEFAULT.iter().map(|(n, _)| *n).collect();
        assert_eq!(missing, named, "forward it or give it a reason in LEFT_TO_DEFAULT (a name in only one list is the difference)");
        // Each of the eleven the live host did not forward is named: the R18 refill marks, rule P1's two, the live-engine setters and the writer book.
        for m in ["refill_watch_begin", "refill_watch_end", "refill_for_slots", "refill_owed", "refill_overwrite", "refill_overwritten", "live_caller", "set_live_life", "set_live_flight", "track_writers", "take_attempted"] {
            assert!(im.iter().any(|x| x == m), "{m} is forwarded");
        }
    }

    #[test]
    fn live_locked_images_forward_the_refill_marks_and_the_live_engine_calls_with_every_answer() {
        use super::super::issue::seam::RefillUse;
        for (owed, slots_refuse) in [(false, None), (true, Some("image_guest_bytes_compressed")), (false, Some("image_memory_write_not_applied")), (true, None)] {
            let (mut a, log, _r) = rec_locked_with(RecStore { owed_answer: owed, slots_refuse, note_caller: true, ..RecStore::default() });
            a.refill_watch_begin();
            let uses = a.refill_watch_end();
            assert_eq!(uses, vec![RefillUse::Slots { epoch: 7 }, RefillUse::Target { base: 0x90, level: 0, layers: (1, 2) }], "the store's list comes back whole");
            assert_eq!(a.refill_owed(&uses), owed, "the store's answer is the engine's");
            assert_eq!(a.refill_owed(&[]), owed);
            let arena = super::super::issue::seam::fakes::OneRun { base: 0x1000, bytes: vec![0; 16], save_holes: Vec::new() };
            let (mut rec, mut holes) = (super::super::issue::seam::fakes::NoteRecorder::default(), super::super::issue::seam::fakes::HoleList::default());
            let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
            assert_eq!(a.refill_for_slots(&mut io), slots_refuse.map_or(Ok(()), Err), "a refusal comes back by its name");
            a.track_writers();
            let (mut at, mut wr) = (Vec::new(), vec![Span::whole(1)]);
            a.take_attempted(3, &mut at, &mut wr);
            assert!(wr.is_empty() && at == vec![Span { base: 0x50, lo: 0, hi: 1, first: 2, count: 3 }], "the store's lists replace the caller's");
            let got = log.lock().clone();
            assert_eq!(got, ["watch_begin", "watch_end", "refill_owed 2", "refill_owed 0", "live_caller 0", "refill_for_slots", "track_writers", "take_attempted 3"], "{got:?}");
        }
        // The two live-engine setters reach the store (the defaults would drop them): the store's own counts show it through the shared handle.
        let (mut a, log, _r) = rec_locked_with(RecStore { note_caller: true, ..RecStore::default() });
        a.set_live_flight(Arc::new(lockstat::Flight::default()));
        a.set_live_life(Arc::new(ImageLife::default()));
        a.live_caller(2);
        let got = log.lock().clone();
        assert_eq!(got, ["set_live_flight", "set_live_life", "live_caller 2"], "{got:?}");
    }

    /// The four live-cell proofs the store overrides reach it through the wrapper with their arguments whole: the answers are the store's (the trait
    /// defaults would give `None`/`false`, or only the single-layer view), a view the store does not prove stays refused, and each call takes the
    /// lock for its own length (a second call after the first would hang on the non-re-entrant mutex otherwise).
    #[test]
    fn live_locked_images_forward_the_live_cell_proofs_with_every_answer_and_refusal() {
        let (a, log, _r) = rec_locked_with(RecStore::default());
        let surface = Surface { base: 0x4000, image: vk::Image::from_raw(7), view: vk::ImageView::null(), format: vk::Format::R8G8B8A8_UNORM, extent: vk::Extent3D { width: 8, height: 8, depth: 1 }, aspect: vk::ImageAspectFlags::COLOR, image_aspect: vk::ImageAspectFlags::COLOR };
        // The store's answers.
        assert_eq!(a.live_view_layer(surface, 2, (0, 4)), Some(GuestRange { base: 0x4200, len: 0x100 }), "the array view is the store's, not the default's single-layer route");
        assert_eq!(a.live_view_stamps(surface, 2, (0, 4), (0, 0, 8, 8)), Some((GuestRange { base: 0x4000, len: 0x40 }, 11, 12)));
        assert_eq!(a.live_complete_stamps(surface, 1, (0, 4)), Some((GuestRange { base: 0x4000, len: 0x40 }, 21, 22)));
        assert!(a.live_dispatch_prior(0x4000, vk::Image::from_raw(7), (1, 2)));
        // The store's refusals: a different view, rectangle or image is not proved, and the wrapper does not answer for it.
        assert_eq!(a.live_view_layer(surface, 2, (1, 3)), None);
        assert_eq!(a.live_view_layer(surface, 3, (3, 1)), None, "even the single-layer shape the default would route is the store's to refuse");
        assert_eq!(a.live_view_stamps(surface, 2, (0, 4), (0, 0, 4, 8)), None);
        assert_eq!(a.live_complete_stamps(surface, 1, (1, 3)), None);
        assert!(!a.live_dispatch_prior(0x4000, vk::Image::from_raw(8), (1, 2)));
        assert!(!a.live_dispatch_prior(0x4000, vk::Image::from_raw(7), (0, 4)));
        let got = log.lock().clone();
        assert_eq!(got, [
            "live_view_layer 0x4000 2 (0, 4)", "live_view_stamps 0x4000 2 (0, 4) (0, 0, 8, 8)", "live_complete_stamps 0x4000 1 (0, 4)", "live_dispatch_prior 0x4000 7 (1, 2)",
            "live_view_layer 0x4000 2 (1, 3)", "live_view_layer 0x4000 3 (3, 1)", "live_view_stamps 0x4000 2 (0, 4) (0, 0, 4, 8)", "live_complete_stamps 0x4000 1 (1, 3)",
            "live_dispatch_prior 0x4000 8 (1, 2)", "live_dispatch_prior 0x4000 7 (0, 4)",
        ], "{got:?}");
    }

    /// The three trait methods the live store leaves to the default (`texture_used_range`, `refill_overwrite_sealed`, `refill_overwritten_sealed`) call the
    /// wrapper's own forwarded method, so the queue's arming and caller are kept: with a sealed evaluation the store sees exactly what the plain calls give it.
    #[test]
    fn live_locked_images_route_the_sealed_and_range_defaults_through_the_wrapper() {
        use rdna::seal::{Evaluation, Input, Occurrence, On, Provenance, RowKey, Run, WitnessBatch};
        let t = [0x40u32, 0, 0, 0, 0, 0, 0, 0];
        let rects = || vec![(0u32, (0u32, 0u32, 64u32, 64u32)), (1, (0, 0, 64, 64))];
        let input = || Input {
            row: RowKey { family: "fixm6t", owner: "live.rs::tests", check: "live.sealed.route", part: "0", prerequisite: "a recorded store" },
            scenario: "fixture",
            class: "route",
            occurrence: Occurrence { command: 0, version: 0, generation: 0 },
            run: Run::Fixture,
            provenance: Provenance::Exact { facts: "test store" },
            device_offer: 0,
            specialization: "live wrapper route",
        };
        let arena = super::super::issue::seam::fakes::OneRun { base: 0x1000, bytes: vec![0; 16], save_holes: Vec::new() };
        let run = |sealed: bool| -> Vec<String> {
            let (mut rec, mut holes) = (super::super::issue::seam::fakes::NoteRecorder::default(), super::super::issue::seam::fakes::HoleList::default());
            let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
            let (mut a, log, _r) = rec_locked_with(RecStore { owed: true, note_caller: true, ..RecStore::default() });
            if sealed {
                let mut batch = WitnessBatch::default();
                let mut ev = Evaluation::<On>::begin(&mut batch, input);
                a.refill_overwrite_sealed(&t, &rects, &mut ev);
                let _ = a.texture_used_range(&mut io, &t, true, ImageUses::default(), input());
                a.refill_overwrite_sealed(&t, &rects, &mut ev);
                a.refill_overwritten_sealed(0x40, 1, &rects, &mut ev);
            } else {
                a.refill_overwrite(&t, &rects);
                let _ = a.texture_used(&mut io, &t, true, ImageUses::default());
                a.refill_overwrite(&t, &rects);
                a.refill_overwritten(0x40, 1, &rects);
            }
            let got: Vec<String> = log.lock().iter().filter(|l| l.starts_with("bind") || l.starts_with("overwrit")).cloned().collect();
            got
        };
        let both = format!("{:?}", rects());
        // The bind re-arms the queue's own marks (one more store call, as in the plain pair below), then binds with them.
        let want = ["overwrite 0x40".to_string(), "overwrite 0x40".to_string(), "overwrite 0x40".to_string(), format!("bind 0x40 armed={both}"), "overwrite 0x40".to_string(), "overwrite 0x40".to_string(), format!("overwritten 0x40 1 {both}")];
        let sealed = run(true);
        assert_eq!(sealed, want, "{sealed:?}");
        // Must change nothing: the plain calls give the store the identical record.
        assert_eq!(run(false), sealed);
    }

    /// Rule P1 on the live host (`refill_overwrite`, `refill_overwritten`): the arming reaches the bind of this queue's own dispatch and nobody
    /// else's, for the rectangles the store asked for; while nothing is owed nothing is asked or kept.
    #[test]
    fn live_locked_images_arm_the_overwrite_for_the_next_bind_of_the_same_queue_only() {
        let t = [0x40u32, 0, 0, 0, 0, 0, 0, 0];
        let other = [0x80u32, 0, 0, 0, 0, 0, 0, 0];
        let rects = || vec![(0u32, (0u32, 0u32, 64u32, 64u32)), (1, (0, 0, 64, 64))];
        let arena = super::super::issue::seam::fakes::OneRun { base: 0x1000, bytes: vec![0; 16], save_holes: Vec::new() };
        let (mut rec, mut holes) = (super::super::issue::seam::fakes::NoteRecorder::default(), super::super::issue::seam::fakes::HoleList::default());
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        // A cell is owed: the store asks for the rectangles, and its own list is left empty between the calls (another queue's bind takes nothing).
        let (mut a, log, r) = rec_locked_with(RecStore { owed: true, note_caller: true, ..RecStore::default() });
        let mut b = LockedImages::new(r.queue.shared.clone(), 1);
        a.refill_overwrite(&t, &rects);
        let _ = b.texture(&mut io, &other, true);
        let _ = a.texture(&mut io, &t, true);
        let _ = a.texture(&mut io, &t, true);
        let got: Vec<String> = log.lock().iter().filter(|l| l.starts_with("bind") || l.starts_with("overwrite")).cloned().collect();
        let both = format!("{:?}", rects());
        assert_eq!(got, ["overwrite 0x40", "overwrite 0x40", "bind 0x80 armed=[]", "overwrite 0x40", &format!("bind 0x40 armed={both}"), "bind 0x40 armed=[]"], "{got:?}");
        // A dispatch that is refused between the arm and the bind leaves nothing for the next one: the call's end drops the arming.
        a.refill_overwrite(&t, &rects);
        a.release();
        let _ = a.texture(&mut io, &t, true);
        assert_eq!(log.lock().last().unwrap(), "bind 0x40 armed=[]");
        // A new arming replaces the old one (the saved-frame host clears `armed` first).
        a.refill_overwrite(&t, &rects);
        a.refill_overwrite(&other, &|| vec![(2, (0, 0, 8, 8))]);
        let _ = a.texture(&mut io, &other, true);
        assert_eq!(log.lock().last().unwrap(), "bind 0x80 armed=[(2, (0, 0, 8, 8))]");
        // Recorded: the store's own overwritten call, with the rectangles asked of the caller, and an arming not yet used is dropped.
        a.refill_overwrite(&t, &rects);
        a.refill_overwritten(0x40, 1, &rects);
        assert_eq!(log.lock().last().unwrap(), &format!("overwritten 0x40 1 {both}"));
        let _ = a.texture(&mut io, &t, true);
        assert_eq!(log.lock().last().unwrap(), "bind 0x40 armed=[]");
        // Nothing is owed: the store is never asked for the rectangles and keeps no arming (the common case costs the one call).
        let asked = std::cell::Cell::new(0);
        let (mut c, log, _r) = rec_locked_with(RecStore { note_caller: true, ..RecStore::default() });
        c.refill_overwrite(&t, &|| {
            asked.set(asked.get() + 1);
            rects()
        });
        let _ = c.texture(&mut io, &t, true);
        assert_eq!(asked.get(), 0);
        let got = log.lock().clone();
        assert_eq!(got, ["overwrite 0x40", "live_caller 0", "bind 0x40 armed=[]"], "{got:?}");
    }

    /// Must change nothing: a bind with no arming makes exactly the calls it made before (one `live_caller`, the store's own fetch), and the methods
    /// already forwarded reach the store as before.
    #[test]
    fn live_locked_images_binds_without_an_arming_change_nothing() {
        let (mut a, log, _r) = rec_locked_with(RecStore { note_caller: true, ..RecStore::default() });
        let arena = super::super::issue::seam::fakes::OneRun { base: 0x1000, bytes: vec![0; 16], save_holes: Vec::new() };
        let (mut rec, mut holes) = (super::super::issue::seam::fakes::NoteRecorder::default(), super::super::issue::seam::fakes::HoleList::default());
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        for write in [false, true] {
            let _ = a.texture(&mut io, &[0x40, 0, 0, 0, 0, 0, 0, 0], write);
            let _ = a.texture_used(&mut io, &[0x41, 0, 0, 0, 0, 0, 0, 0], write, ImageUses::default());
        }
        a.mark_written_levels(BASE, 0, 0, (0, 1));
        let got = log.lock().clone();
        let want = ["live_caller 0", "bind 0x40 armed=[]", "live_caller 0", "bind 0x41 armed=[]", "live_caller 0", "bind 0x40 armed=[]", "live_caller 0", "bind 0x41 armed=[]"];
        assert_eq!(&got[..8], &want, "{got:?}");
        // (A write the store books names its caller first, as int's `LockedImages::caller` does for every booking method.)
        assert_eq!(got.len(), 10);
        assert_eq!(got[8], "live_caller 0");
        assert_eq!(got[9], format!("levels {BASE:#x} 0 0 (0, 1)"));
    }

    #[test]
    fn live_locked_images_forward_the_write_cover_unchanged_for_every_form() {
        use super::super::images::Must;
        let (mut a, log, _r) = rec_locked(None);
        let forms = [Must::Nothing, Must::Whole, Must::Rect { rect: (1, 2, 30, 40), extent: (64, 64) }, Must::Rect { rect: (0, 0, 64, 64), extent: (64, 64) }];
        for (i, must) in forms.into_iter().enumerate() {
            a.mark_written_cover(BASE + 0x100 * i as u64, 2, 3, (1, 4), must);
        }
        let got = log.lock().clone();
        assert_eq!(got.len(), 4, "one record per call and no whole-surface call beside it: {got:?}");
        assert_eq!(got[0], format!("cover {:#x} 2 3 (1, 4) Nothing", BASE));
        assert_eq!(got[1], format!("cover {:#x} 2 3 (1, 4) Whole", BASE + 0x100));
        assert_eq!(got[2], format!("cover {:#x} 2 3 (1, 4) Rect {{ rect: (1, 2, 30, 40), extent: (64, 64) }}", BASE + 0x200));
        assert_eq!(got[3], format!("cover {:#x} 2 3 (1, 4) Rect {{ rect: (0, 0, 64, 64), extent: (64, 64) }}", BASE + 0x300));
        // Must change nothing: the levels-only form still reaches the store as the levels call it always was.
        a.mark_written_levels(BASE, 0, 0, (0, 1));
        assert_eq!(log.lock().last().unwrap(), &format!("levels {BASE:#x} 0 0 (0, 1)"));
    }

    #[test]
    fn live_locked_images_forward_pre_draw_copy_and_read_log_without_census() {
        let (mut a, log, _r) = rec_locked(None);
        let arena = super::super::issue::seam::fakes::OneRun { base: 0x1000, bytes: vec![0; 16], save_holes: Vec::new() };
        let (mut rec, mut holes) = (super::super::issue::seam::fakes::NoteRecorder::default(), super::super::issue::seam::fakes::HoleList::default());
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        let s = a.texture_pre_draw_copy(&mut io, &[0x40, 0, 0, 0, 0, 0, 0, 0], ImageUses::default()).expect("the store's surface comes back");
        assert_eq!(s.base, 0x40);
        assert!(a.census_names().is_empty());
        a.note_float_module(0xabc);
        a.log_read(0x77, &|| "fields".to_string());
        let got = log.lock().clone();
        assert_eq!(got.len(), 2, "{got:?}");
        assert!(got[0].starts_with("pre_draw_copy 0x40 "), "{got:?}");
        assert_eq!(got[1], "log_read 0x77 fields");
        a.release();
    }

    #[test]
    fn live_locked_images_pass_the_stores_pre_draw_copy_refusal_through_by_name() {
        let (mut a, log, _r) = rec_locked(Some("image_unresolved"));
        let arena = super::super::issue::seam::fakes::OneRun { base: 0x1000, bytes: vec![0; 16], save_holes: Vec::new() };
        let (mut rec, mut holes) = (super::super::issue::seam::fakes::NoteRecorder::default(), super::super::issue::seam::fakes::HoleList::default());
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        assert_eq!(a.texture_pre_draw_copy(&mut io, &[0x50, 0, 0, 0, 0, 0, 0, 0], ImageUses::default()), Err("image_unresolved"));
        assert_eq!(log.lock().len(), 1, "the store was asked once");
    }

    #[test]
    fn live_a_calls_notes_reach_the_book_and_the_word_book_together_and_its_ring_entry_names_the_command() {
        let r = Rig::new(true);
        let sh = r.queue.shared.clone();
        let mut delta = Unrun { cmd: 9, ..Unrun::default() };
        delta.note(GuestRange { base: BASE + 0x100, len: 0x20 });
        delta.raise("some_cause");
        assert!(!sh.book.book.read().covers(GuestRange { base: BASE + 0x100, len: 4 }), "nothing before the call publishes");
        let fed = sh.publish(&delta, r.slot, &r.spine).expect("a note and an unknown writer");
        assert_eq!(fed.cause, Some("some_cause"));
        assert!(sh.book.book.read().covers_known(GuestRange { base: BASE + 0x110, len: 4 }));
        assert!(r.arena.words.covers(BASE + 0x100, 0x20));
        assert_eq!(r.arena.words.look(BASE + 0x100, 4).refused.map(|x| x.1), Some(r.slot));
        assert!(!sh.book.is_clear());
        // A call that noted nothing publishes nothing (and takes no stamp).
        assert!(sh.publish(&Unrun::default(), r.slot, &r.spine).is_none());
        // A flip keeps the unknown writer and the ranges.
        assert!(sh.flip());
        let book = sh.book.book.read();
        assert!(book.covers_known(GuestRange { base: BASE + 0x110, len: 4 }));
        assert_eq!(book.unknown, 1);
    }

    #[test]
    fn live_draws_are_named_not_run() {
        assert_eq!(name::LIVE_DRAW_NOT_RUN, "live_draw_not_run");
        assert_eq!(name::LIVE_NO_READ_BACK, "live_no_read_back");
    }

    // ---- L4: live draws and the rendering-instance leaf ----

    fn index_of(ops: &[String], what: &str) -> usize {
        ops.iter().position(|o| o.starts_with(what)).unwrap_or_else(|| panic!("{what} missing from {ops:?}"))
    }

    #[test]
    fn live_color_resolve_and_sample_dependencies_use_one_barrier_call_at_the_boundary() {
        let r = Rig::new(true);
        let color = vk::ImageAspectFlags::COLOR;
        let source = vk::Image::from_raw(0x22_001);
        let destination = vk::Image::from_raw(0x22_002);
        let sampled = vk::Image::from_raw(0x22_003);
        let mut rec = r.queue.rec.lock();
        rec.image_uses(&[ImageUse::color(source, (2, 1)), ImageUse::color(sampled, (0, 1))]);
        let cb = rec.cmd();
        r.leaf.begin(cb);
        // The resolve loads the raster pass's source and writes a different
        // layer in its destination. The leaf must end before the dependency.
        rec.image_uses(&[ImageUse::color(source, (2, 1)), ImageUse::color(destination, (4, 1))]);
        assert_eq!(rec.cmd(), cb);
        assert!(!r.leaf.is_open(cb));
        // Sample both outputs at the next raster boundary.
        rec.image_uses(&[ImageUse::new(destination, color, Use::Read), ImageUse::new(sampled, color, Use::Read)]);
        assert_eq!(rec.cmd(), cb);
        // No image barrier on read-after-read or disjoint attachment layers.
        rec.image_uses(&[ImageUse::new(destination, color, Use::Read), ImageUse::color(source, (3, 1))]);
        let events: Vec<_> = r.log.lock().iter().map(|(_, op)| op.clone()).collect();
        let relevant: Vec<_> = events.iter().filter(|e| *e == "end_rendering" || e.starts_with("images_move")).map(String::as_str).collect();
        assert_eq!(relevant, ["images_move 2", "end_rendering", "images_move 2", "images_move 2"]);
    }

    #[test]
    fn live_draw_a_cp_write_ends_the_rendering_instance_before_its_barrier() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        let value = r.spine.open_value(r.slot);
        let cb = r.queue.rec.lock().cmd();
        r.leaf.begin(cb);
        assert!(r.leaf.is_open(cb));
        // A CP write (and a copy, and a fill) cannot be recorded inside a rendering instance (VUID-vkCmdCopyBuffer-renderpass and siblings).
        assert_eq!(r.queue.stream_words(cp_at(), &[(a + 0x4000, 7)], None).unwrap().recorded, 1);
        assert!(!r.leaf.is_open(cb), "the instance ended");
        r.spine.flush(r.slot).unwrap();
        let ops = r.ops_of(value);
        assert!(index_of(&ops, "end_rendering") < index_of(&ops, "barrier_cp"), "{ops:?}");
        assert!(index_of(&ops, "barrier_cp") < index_of(&ops, "update"), "{ops:?}");
        // The copy and the fill do the same.
        let cb = r.queue.rec.lock().cmd();
        r.leaf.begin(cb);
        r.queue.rec.lock().cp_copy(r.buf(a + 0x1000, 0x40), r.buf(a + 0x2000, 0x40)).unwrap();
        assert!(!r.leaf.is_open(cb));
        r.leaf.begin(cb);
        r.queue.rec.lock().cp_fill(r.buf(a + 0x3000, 0x40), 1).unwrap();
        assert!(!r.leaf.is_open(cb));
    }

    /// A game GPU stamp (RELEASE_MEM data_sel 3, COPY_DATA source 9) is a timestamp in the open batch's command buffer at its place: it adds
    /// no barrier and does not end a rendering instance; with nothing recorded it opens the batch's command buffer (the stamp is its work).
    #[test]
    fn live_stamp_goes_in_the_open_batch_without_ending_rendering() {
        let r = Rig::new(true);
        let value = r.spine.open_value(r.slot);
        assert!(!r.spine.holds_work(r.slot));
        assert_eq!(r.queue.stamp(false), Ok(0x77));
        assert!(r.spine.holds_work(r.slot), "the stamp opened the batch's command buffer");
        let cb = r.queue.rec.lock().cmd();
        r.leaf.begin(cb);
        assert_eq!(r.queue.stamp(true), Ok(0x77));
        assert!(r.leaf.is_open(cb), "a timestamp does not end the instance");
        r.leaf.close_if(cb);
        r.spine.flush(r.slot).unwrap();
        let ops = r.ops_of(value);
        let stamps: Vec<&String> = ops.iter().filter(|o| o.starts_with("write_timestamp")).collect();
        assert_eq!(stamps, vec!["write_timestamp top=false", "write_timestamp top=true"], "{ops:?}");
        assert!(!ops.iter().any(|o| o == "barrier_cp"), "{ops:?}");
        assert_eq!(ops.iter().filter(|o| *o == "barrier_all").count(), 1, "only the batch's first-command barrier: {ops:?}");
        assert!(index_of(&ops, "write_timestamp top=true") < index_of(&ops, "end_rendering"), "{ops:?}");
    }

    #[test]
    fn live_draw_a_batch_end_ends_the_instance_before_the_end_of_the_command_buffer() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        let value = r.spine.open_value(r.slot);
        r.queue.rec.lock().buffer_use(r.buf(a, 0x80), Use::Write);
        let cb = r.queue.rec.lock().cmd();
        r.leaf.begin(cb);
        // The batch closes (a flip, a label, another queue's wait): the instance ends first (VUID-vkEndCommandBuffer-commandBuffer-00060).
        r.spine.flush(r.slot).unwrap();
        assert!(!r.leaf.is_open(cb));
        let ops = r.ops_of(value);
        assert_eq!(ops.last().map(String::as_str), Some("end_rendering"), "the instance is the last thing the command buffer was given: {ops:?}");
        assert_eq!(r.leaf.ended(), 1);
    }

    #[test]
    fn live_draw_a_barrier_ends_the_instance_and_a_nothing_to_do_use_does_not() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        let value = r.spine.open_value(r.slot);
        let cb = r.queue.rec.lock().cmd();
        r.queue.rec.lock().buffer_use(r.buf(a, 0x80), Use::Write);
        r.leaf.begin(cb);
        // A read of a range nothing wrote needs no barrier: the instance goes on.
        r.queue.rec.lock().buffer_use(r.buf(a + 0x1000, 0x80), Use::Read);
        assert!(r.leaf.is_open(cb));
        // A read of the range written needs a barrier: the instance ends before it.
        r.queue.rec.lock().buffer_use(r.buf(a, 0x80), Use::Read);
        assert!(!r.leaf.is_open(cb));
        r.spine.flush(r.slot).unwrap();
        let ops = r.ops_of(value);
        let first = index_of(&ops, "end_rendering");
        assert_eq!(ops.iter().filter(|o| *o == "barrier_all").count(), 2, "{ops:?}");
        assert!(ops[..first].iter().filter(|o| *o == "barrier_all").count() == 1 && ops[first + 1] == "barrier_all", "the barrier for the second use follows the end: {ops:?}");
    }

    #[test]
    fn live_draw_another_queues_recorder_never_ends_the_gfx_instance() {
        let r = Rig::new(true);
        let gfx_cb = r.queue.rec.lock().cmd();
        r.leaf.begin(gfx_cb);
        let (slot2, mut rec2) = second_queue(&r);
        let a = BASE + 0x1000;
        // The second queue's own CP op and barrier are in its own command buffer: the gfx instance stays open.
        rec2.cp_fill(r.buf(a + 0x3000, 0x40), 1).unwrap();
        rec2.buffer_use(r.buf(a + 0x3000, 0x40), Use::Read);
        assert_ne!(rec2.cb, gfx_cb);
        assert!(r.leaf.is_open(gfx_cb));
        let _ = slot2;
    }

    #[test]
    fn live_draw_a_dispatch_on_the_gfx_queue_closes_the_draw_lane_and_another_queues_does_not() {
        let r = Rig::new(true);
        let at = At { queue: crate::gpu::GFX, submit: 3, packet: 0x500, seq: 7 };
        let d = DispatchPacket { groups: Some([1, 1, 1]), indirect: None, initiator: crate::gpu::native_frame::compute::INITIATOR_COMPUTE_SHADER_EN, predicated: false };
        // (The queue's lane is made at its first draw: a dispatch before any draw has nothing to close.)
        let regs = Regs::new();
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 6));
        assert_eq!(r.closed.load(Ordering::SeqCst), 0);
        let v = r.dispatch.lock().dispatch(&at, &d, 0xd07cc984c3426d63, &Regs::new());
        assert!(matches!(v, Verdict::Skip(_)), "{v:?}");
        assert_eq!(r.closed.load(Ordering::SeqCst), 1, "the open rendering instance and the lane's batch state are dropped before a dispatch");
        // A dispatch of a queue that is not gfx records in its own batch: the draw lane is not touched.
        let r2 = Rig::new(true);
        let slot2 = r2.spine.attach(7, "acb").unwrap();
        let ring = FakeRing { used: 0, cap: u64::MAX, resets: Arc::new(AtomicU64::new(0)) };
        let (_q, dispatch2, _d) = queue_parts(r2.queue.shared.clone(), r2.spine.clone(), slot2, false, Arc::new(NoSlots), Box::new(LogOps(r2.log.clone(), r2.fake.clone())), Box::new(ring));
        let mut dispatch2 = dispatch2;
        let at2 = At { queue: 7, submit: 3, packet: 0x500, seq: 8 };
        let _ = dispatch2.dispatch(&at2, &d, 0xd07cc984c3426d63, &Regs::new());
        assert_eq!(r2.closed.load(Ordering::SeqCst), 0);
    }

    fn command_ctx<'a>(regs: &'a Regs, queue: u32, seq: u64) -> CommandCtx<'a> {
        CommandCtx {
            queue,
            submit: 1,
            seq,
            opcode: crate::hle::libs::agc_cmd::op::DRAW_INDEX_AUTO,
            at: 0x2000,
            payload: &[3, 2],
            regs,
            index_base: 0,
            index_count: 0,
            draw_indirect_base: 0,
            dispatch_indirect_base: 0,
            bases_unknown: 0,
            num_instances: 1,
            num_instances_set: true,
            predicated: false,
            instance_ids: None,
        }
    }

    #[test]
    fn live_draw_a_draw_goes_to_the_lane_on_the_gfx_queue_and_is_refused_by_name_elsewhere() {
        let regs = Regs::new();
        // A lane that does not run draws (a fake): the slice-1 name, as before.
        let r = Rig::new(true);
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 1));
        assert_eq!(*r.skipped.lock(), vec![name::LIVE_DRAW_NOT_RUN]);
        // A lane that runs: the gfx queue's draw is its `run`.
        let r = Rig::with(true, true);
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 1));
        assert_eq!(*r.skipped.lock(), vec!["fake_run"]);
        // Another queue's draw is refused by name and never reaches the lane's run.
        let slot2 = r.spine.attach(7, "acb").unwrap();
        let ring = FakeRing { used: 0, cap: u64::MAX, resets: Arc::new(AtomicU64::new(0)) };
        let (_q, _d, draws2) = queue_parts(r.queue.shared.clone(), r.spine.clone(), slot2, false, Arc::new(NoSlots), Box::new(LogOps(r.log.clone(), r.fake.clone())), Box::new(ring));
        let mut draws2 = draws2;
        draws2.command(&command_ctx(&regs, 7, 2));
        assert_eq!(*r.skipped.lock(), vec!["fake_run", live_draw::name::DRAW_NOT_ON_GRAPHICS_QUEUE]);
        // Compute on its own queue family: every draw is refused by name (`image_family_transfer_missing`).
        *r.queue.shared.draws_refused.lock() = Some(live_draw::name::IMAGE_FAMILY_TRANSFER_MISSING);
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 3));
        assert_eq!(r.skipped.lock().last().copied(), Some(live_draw::name::IMAGE_FAMILY_TRANSFER_MISSING));
    }

    // ---- the device run table and the refusal ring of the live engine (a command whose descriptors a shader wrote needs both) ----

    #[test]
    fn live_run_table_is_sorted_disjoint_and_cut_where_windows_overlap() {
        // Out of order, one inside another, one overlapping the end of another, two touching.
        let t = run_table(vec![(0x9000, 0xa000, 0x900), (0x1000, 0x3000, 0x100), (0x1800, 0x2000, 0x180), (0x2800, 0x4000, 0x280), (0x4000, 0x5000, 0x400), (0x7000, 0x7000, 0x700)]);
        let v: Vec<(u64, u64, u64)> = t.iter().map(|r| (r.start, r.end, r.dev)).collect();
        // The window [0x1800, 0x2000) is wholly inside the first: dropped. [0x2800, 0x4000) starts inside it: only [0x3000, 0x4000) is new,
        // at the device address of its own byte 0x3000. [0x4000, 0x5000) touches it and stays a piece of its own. The empty window is gone.
        assert_eq!(v, [(0x1000, 0x3000, 0x100), (0x3000, 0x4000, 0x280 + 0x800), (0x4000, 0x5000, 0x400), (0x9000, 0xa000, 0x900)]);
        assert!(v.windows(2).all(|w| w[0].1 <= w[1].0), "sorted and disjoint");
        assert!(run_table(Vec::new()).is_empty());
    }

    #[test]
    fn live_a_window_over_the_game_gives_the_arena_a_device_run_table_and_one_without_addresses_gives_none() {
        let r = Rig::build_over(true, false, Box::new(NoImages), Arc::new(RunWindow));
        let t = Arena::device_runs(&*r.arena).expect("the windows have a table");
        assert_eq!((t.version, t.runs.len(), t.runs[0].start, t.runs[0].dev), (3, 1, BASE, 0x20_0000));
        // Must change nothing where the windows offer none (the default of `Windows`, as before): no table, the commands that need it are refused by name.
        let r = Rig::new(true);
        let bare = LiveArena::new(r.host.clone(), Arc::new(OneWindow), r.spine.clone());
        assert!(Arena::device_runs(&bare).is_none());
    }

    // ---- the game's side of the Host seam (piece rhost)

    /// The five save facts of a LiveArena are its host's answers: over a host built from a save's frame-start lists it answers them exactly as the
    /// saved arena's tables do (`issue::arena::save_hole_of`, `save_hole_besides_of`, `gpu_hole_bases_of` with `first_at_or_above`,
    /// `non_resident_of`), for every form of hole; the arena adds nothing of its own.
    #[test]
    fn live_texture_reads_split_only_confirmed_non_resident_spans() {
        use super::super::lr::host::{ReplayHost, testing};
        let (save, dir) = testing::save_with("lr-prt-live-read", "nonres.0.0=9000 a000\n", true);
        let inner = Arc::new(SparseHost::new());
        inner.wr32(0x8ffc, 0x1234_abcd);
        inner.set_limits(0x11000, 0x9000);
        let host: Arc<dyn Host> = Arc::new(ReplayHost::over(inner, save, 0).unwrap());
        let rig = Rig::new(true);
        let live = LiveArena::new(host, Arc::new(OneWindow), rig.spine.clone());
        let queue = QueueArena::new(&live, &rig.spine, 0);
        for arena in [&live as &dyn Arena, &queue] {
            let r = GuestRange { base: 0x8ffc, len: 8 };
            let mut out = [0xffu8; 8];
            assert_eq!(arena.read(r, &mut out), Err(hole::ARENA_GAP));
            arena.read_texture(r, &mut out).unwrap();
            assert_eq!(out, [0xcd, 0xab, 0x34, 0x12, 0, 0, 0, 0]);
            arena.read_texture(GuestRange { base: 0x9010, len: 8 }, &mut out).unwrap();
            assert_eq!(out, [0; 8]);
            for base in [0x9ffc, 0xa000, u64::MAX - 1] {
                assert_eq!(arena.read_texture(GuestRange { base, len: 8 }, &mut out), Err(hole::ARENA_GAP));
            }
            assert_eq!(arena.read_texture(r, &mut out[..4]), Err("arena_read_length"));
        }
        drop(live);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn live_a_live_arena_over_a_replay_host_answers_the_saves_facts_as_the_saved_arenas_tables_do() {
        use super::super::issue::arena::{block_kind, first_at_or_above, gpu_hole_bases_of, non_resident_of, save_hole_besides_of, save_hole_of};
        use super::super::lr::host::{ReplayHost, testing};
        let (save, dir) = testing::save_with("lrrhost-arena", &format!("{}nonres.0.0=9000 a000\nnonres.0.1=1000 2000\n", testing::HOLE_LINES), true);
        let holes = save.meta.holes[0].clone();
        let spans = vec![(0x1000u64, 0x2000u64), (0x9000, 0xa000)];
        let bases = gpu_hole_bases_of(&holes);
        let r0 = Rig::new(true);
        let host: Arc<dyn Host> = Arc::new(ReplayHost::over(Arc::new(SparseHost::new()), save.clone(), 0).unwrap());
        let arena = LiveArena::new(host, Arc::new(OneWindow), r0.spine.clone());
        let mut probes: Vec<u64> = vec![0, 1, 0x1000, 0x1fff, 0x2000, 0x8fff, 0x9000, 0x9fff, 0xa000, u64::MAX - 8];
        for (_, a) in &holes {
            for d in [0u64, 1, 0xfff, 0x1000, 0xffff, 0x1_0000] {
                probes.push(a.saturating_add(d));
                probes.push(a.saturating_sub(d));
            }
        }
        probes.sort_unstable();
        probes.dedup();
        for a in probes {
            for len in [1u64, 4, 0x1000, 0x1_0000, 0x10_0000] {
                let r = GuestRange { base: a, len };
                assert_eq!(Arena::save_hole(&arena, r), save_hole_of(&holes, r), "save_hole {a:#x}+{len:#x}");
                assert_eq!(Arena::non_resident(&arena, r), non_resident_of(&spans, r), "non_resident {a:#x}+{len:#x}");
                assert_eq!(Arena::non_resident_spans(&arena, r), super::super::issue::arena::non_resident_spans_of(&spans, r), "non_resident_spans {a:#x}+{len:#x}");
                for kind in ["cpu_rewrote_between_reads", "target_dcc", "no_such_kind"] {
                    assert_eq!(Arena::save_hole_besides(&arena, r, kind), save_hole_besides_of(&holes, r, kind), "besides {kind} {a:#x}+{len:#x}");
                }
            }
            let at = holes.iter().find(|(n, b)| !block_kind(n) && *b == a).map(|(n, _)| n.as_str());
            assert_eq!(Arena::save_hole_at(&arena, a), at, "save_hole_at {a:#x}");
            assert_eq!(Arena::gpu_image_from(&arena, a), first_at_or_above(&bases, a), "gpu_image_from {a:#x}");
        }
        // By hand: a GPU-image base, a block kind, a page kind, the PRT span; and the arena still has no `synced` set (the facts stay the frame's).
        assert_eq!(Arena::save_hole(&arena, GuestRange { base: 0x6100_0000, len: 4 }), Some("target_depth"));
        assert_eq!(Arena::save_hole(&arena, GuestRange { base: 0x2000_0100, len: 4 }), Some("cpu_write_during_frame"));
        assert_eq!(Arena::save_hole(&arena, GuestRange { base: 0x144a_906ff0, len: 4 }), Some("cpu_rewrote_between_reads"));
        assert_eq!(Arena::gpu_image_from(&arena, 0x6100_0001), Some(0x6200_0000));
        assert!(Arena::non_resident(&arena, GuestRange { base: 0x1800, len: 8 }) && !Arena::non_resident(&arena, GuestRange { base: 0x2000, len: 8 }));
        Arena::note_synced(&arena, 0x6100_0000);
        assert_eq!(Arena::save_hole_at(&arena, 0x6100_0000), Some("target_depth"));
        drop((arena, save));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Must change nothing: over the game's host (`LiveHost`) or a plain host a LiveArena answers none and false to all five, whatever the range, as
    /// it did when it returned None itself; its other answers are the same too.
    #[test]
    fn live_a_live_arena_over_the_games_host_answers_none_and_false_to_the_five_facts() {
        let r0 = Rig::new(true);
        let over_game: LiveArena = LiveArena::new(Arc::new(LiveHost::new()), Arc::new(OneWindow), r0.spine.clone());
        let over_plain: LiveArena = LiveArena::new(r0.host.clone(), Arc::new(OneWindow), r0.spine.clone());
        for arena in [&over_game, &over_plain, &*r0.arena] {
            for a in [0u64, 0x1000, BASE, BASE + 0x9000, 0x6100_0000, u64::MAX - 8] {
                for len in [0u64, 1, 0x1_0000, u64::MAX] {
                    let r = GuestRange { base: a, len };
                    assert_eq!(Arena::save_hole(arena, r), None);
                    assert_eq!(Arena::save_hole_besides(arena, r, "target_dcc"), None);
                    assert!(!Arena::non_resident(arena, r));
                    assert!(Arena::non_resident_spans(arena, r).is_empty());
                }
                assert_eq!((Arena::save_hole_at(arena, a), Arena::gpu_image_from(arena, a)), (None, None));
            }
        }
        // Another answer of the arena is not touched: the range check and the write table still answer from the host and the book.
        assert!(!Arena::gpu_written(&*r0.arena, GuestRange { base: BASE, len: 4 }));
        assert!(Arena::locate(&*r0.arena, GuestRange { base: BASE, len: 4 }).is_ok());
    }

    /// The host a worker's reader and the arena use: the installed one, or the process's own when none is installed.
    #[test]
    fn live_the_installed_host_is_the_one_asked_and_none_installed_is_the_games() {
        use super::super::lr::host::{ReplayHost, testing};
        // (The process-wide slot is not touched: `host()` reads it through this one function.)
        let game = host_or_live(None);
        assert!(!game.valid(0, 1) && game.valid(crate::mem::GUEST_BASE, 1), "LiveHost's own range");
        assert_eq!((game.save_hole(GuestRange { base: 0x6100_0000, len: 4 }), game.gpu_image_from(0)), (None, None));
        let (save, dir) = testing::save_with("lrrhost-installed", testing::HOLE_LINES, true);
        let installed: Arc<dyn Host> = Arc::new(ReplayHost::over(Arc::new(SparseHost::new()), save.clone(), 0).unwrap());
        let got = host_or_live(Some(&installed));
        assert!(Arc::ptr_eq(&got, &installed));
        assert_eq!(got.gpu_image_from(0), Some(0x6000_0000));
        assert!(got.valid(0, 1), "the installed host's own range");
        drop((got, installed, save));
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn seed_with(base: &RegSeed) -> RegSeed {
        let mut s = base.clone();
        s.ctx[3] = 0xC0DE;
        s.sh[2] = 0x5151;
        s.uc[1] = 0xABCD;
        s.index_base = 0x4_0001_0000;
        s.index_count = 36;
        s.num_instances = 5;
        s.draw_indirect_base = 0x4_0002_0000;
        s.dispatch_indirect_base = 0x4_0003_0000;
        s
    }

    /// A start seed reaches the reader of its own queue once and every field of it is the reader's state; no seed, or one for another queue,
    /// leaves the reader as `Reader::new` made it (the boot path).
    #[test]
    fn live_a_start_seed_reaches_the_reader_of_its_queue_and_none_set_changes_nothing() {
        let fresh = |queue: u32| Reader::new("seed-test", queue, queue != crate::gpu::GFX, Arc::new(SparseHost::new()), Default::default());
        let plain = fresh(crate::gpu::GFX).state();
        let want = seed_with(&plain);
        assert_ne!(want, plain);
        // None set (the game): nothing changes, whichever the queue.
        let mut a = fresh(crate::gpu::GFX);
        assert!(!seed_from(None, &mut a, crate::gpu::GFX));
        assert_eq!(a.state(), plain);
        // A set that has no entry for this queue: nothing changes.
        let seeds = vec![(1u32, want.clone())];
        let mut b = fresh(crate::gpu::GFX);
        assert!(!seed_from(Some(&seeds), &mut b, crate::gpu::GFX));
        assert_eq!(b.state(), plain);
        // The entry of the reader's queue, and only that queue's, is applied.
        let mut c = fresh(1);
        let other = fresh(1).state();
        assert!(seed_from(Some(&seeds), &mut c, 1));
        assert_eq!(c.state(), want);
        assert_ne!(c.state(), other);
        assert_eq!(c.reg(super::super::regs::Space::Ctx, 3), 0xC0DE);
        // An empty set is no seed.
        let mut d = fresh(1);
        assert!(!seed_from(Some(&[]), &mut d, 1));
        assert_eq!(d.state(), other);
        // Through the process-wide slot the workers read (set once, before a worker starts): the first set stays, a second is refused.
        assert!(START_SEEDS.get().is_none(), "no other test sets the slot");
        assert!(set_start_seeds(seeds.clone()));
        assert!(!set_start_seeds(vec![(crate::gpu::GFX, plain.clone())]));
        let mut e = fresh(1);
        assert!(seed_start(&mut e, 1));
        assert_eq!(e.state(), want);
        let mut f = fresh(2);
        assert!(!seed_start(&mut f, 2));
        assert_eq!(f.state(), fresh(2).state());
    }

    fn fake_rings(n: usize) -> (Arc<LiveRings>, Vec<Arc<Mutex<Vec<u8>>>>) {
        use super::super::live_ring::{RingMem, tests_support::FakeRing};
        let rings: Vec<FakeRing> = (0..n as u64).map(|i| FakeRing::new(0x100_0000 * (i + 1))).collect();
        let mems = rings.iter().map(|r| r.mem()).collect();
        (Arc::new(LiveRings::new(rings.into_iter().map(|r| Box::new(r) as Box<dyn RingMem>).collect()).unwrap()), mems)
    }

    #[test]
    fn live_a_draw_that_needs_the_resolver_gets_the_ring_the_gates_the_notes_and_the_run_table() {
        let regs = Regs::new();
        SEEN.with(|s| s.borrow_mut().clear());
        // Without rings (the engine as it was): no ring, no gate, no notes, and the table the windows have.
        let r = Rig::build_over(true, true, Box::new(NoImages), Arc::new(RunWindow));
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 1));
        assert_eq!(SEEN.with(|s| s.borrow().clone()), vec![(0, 0, false, Some(1))]);
        // With rings: the current ring's address, a block of its gates (a draw takes two), its notes.
        let (rings, _) = fake_rings(3);
        r.queue.shared.set_rings(rings.clone());
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 2));
        let seen = SEEN.with(|s| s.borrow().clone());
        assert_eq!(seen[1], (0x100_0000, 0x100_0000 + 0x1000, true, Some(1)), "{seen:?}");
        // The flip turns the ring: the next draw records with the next one.
        r.queue.shared.end_epoch(&r.spine);
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 3));
        let seen = SEEN.with(|s| s.borrow().clone());
        assert_eq!(seen[2].0, 0x200_0000, "{seen:?}");
        assert_eq!(rings.current().addr, 0x200_0000);
    }

    #[test]
    fn live_the_flips_read_the_ring_of_a_completed_epoch_and_give_it_back() {
        let (rings, mems) = fake_rings(3);
        let r = Rig::new(true);
        r.queue.shared.set_rings(rings.clone());
        // A refusal of the resolver in the first ring (the one current in epoch 0).
        {
            let mut m = mems[0].lock();
            m[0..4].copy_from_slice(&1u32.to_le_bytes());
            let mut e = vec![0u8; 32];
            e[0..4].copy_from_slice(&9u32.to_le_bytes());
            e[4..8].copy_from_slice(&super::super::ring::CODE_DESC_GPU_UNMAPPED.to_le_bytes());
            e[8..16].copy_from_slice(&0x4_0000_1000u64.to_le_bytes());
            e[16..20].copy_from_slice(&(crate::gpu::GFX).to_le_bytes());
            m.extend(e);
        }
        // The first flip ends epoch 0 (nothing is complete yet: epoch 1 has not ended), the second completes it.
        let base = count::snapshot();
        r.queue.shared.end_epoch(&r.spine);
        assert!(rings.row().contains("drained=0"), "{}", rings.row());
        assert_eq!(count::snapshot().since(&base), count::Snapshot::default(), "nothing drained: nothing counted");
        r.queue.shared.end_epoch(&r.spine);
        assert!(rings.row().contains("rotations=2 drained=1 entries=1 holes=1"), "{}", rings.row());
        // The ring's hole is in the census count by its name, once.
        let d = count::snapshot().since(&base);
        assert_eq!(d.holes.iter().map(|(n, c)| (*n, *c)).collect::<Vec<_>>(), vec![("desc_gpu_unmapped", 1)]);
        assert_eq!(mems[0].lock().len(), 16, "the ring was recycled");
    }

    #[test]
    fn live_a_stop_names_the_root_of_an_unknown_writers_chain_and_its_own_cause() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let stamp = r.spine.next_rseq();
        r.arena.words.raise(r.slot, stamp);
        let rf = Refused { blocked_store: None, slot: r.slot, queue: u32::MAX, seq: 16516, packet: 16516, program: 0, name: "desc_gpu_resolver_no_ring", detail: refusal_census::BookingDetail::default(), id: 1, addr: 0x1016b006b4, flip: 12, writer: None, would: Some((0x115d100000, 0x115d100000 + 0x1560000)), ranges: 2, cause: Some("target_msaa_extent") };
        r.queue.shared.ring.lock().put(stamp, rf);
        let w = hooks.wait_for_writers(BASE + 0x1000, 0x40);
        let line = stop_line(0x909970, BASE + 0x1000, 0x1008, &w, &r.queue.shared.ring.lock(), 12);
        assert!(line.contains("root q4294967295 #16516 program none desc_gpu_resolver_no_ring (after 0 steps) cause target_msaa_extent chain "), "{line}");
        assert!(!line.contains("root unknown"), "{line}");
    }
    // ---- lvimgcmd: the image store is told the command and the queue of the call, and CP and unknown writes void its fill proofs ----

    /// A store that records the calls the lvimgcmd rules make (its own log: `RecStore`'s counts are other tests').
    #[derive(Default)]
    struct CmdStore {
        log: Arc<Mutex<Vec<String>>>,
    }

    impl ImageStore for CmdStore {
        fn texture(&mut self, _io: &mut Io<'_>, t: &[u32; 8], write: bool) -> Result<Surface, &'static str> {
            self.log.lock().push(format!("texture {:#x} {write}", t[0]));
            Ok(Surface { base: u64::from(t[0]), image: vk::Image::null(), view: vk::ImageView::null(), format: vk::Format::UNDEFINED, extent: vk::Extent3D::default(), aspect: vk::ImageAspectFlags::COLOR, image_aspect: vk::ImageAspectFlags::COLOR })
        }
        fn color_target(&mut self, _io: &mut Io<'_>, _r: &Regs, _s: u32) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn depth_target(&mut self, _io: &mut Io<'_>, _r: &Regs) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn sampler(&mut self, _s: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
            Err("sampler_unresolved")
        }
        fn written(&self, _base: u64) -> Option<Surface> {
            None
        }
        fn live_caller(&mut self, slot: usize) {
            self.log.lock().push(format!("live_caller {slot}"));
        }
        fn set_command(&mut self, seq: u64) {
            self.log.lock().push(format!("set_command {}", if seq == Unrun::NO_CMD { "none".to_string() } else { seq.to_string() }));
        }
        fn mark_written(&mut self, base: u64) {
            self.log.lock().push(format!("mark_written {base:#x}"));
        }
        fn mark_written_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
            self.log.lock().push(format!("mark_written_levels {base:#x} {lo} {hi} {layers:?}"));
        }
        fn mark_written_layers(&mut self, base: u64, layers: (u32, u32)) {
            self.log.lock().push(format!("mark_written_layers {base:#x} {layers:?}"));
        }
        fn memory_filled(&mut self, _io: &mut Io<'_>, r: GuestRange, byte: u8) {
            self.log.lock().push(format!("memory_filled {:#x} {:#x} {byte:#x}", r.base, r.len));
        }
        fn memory_written(&mut self, r: GuestRange) {
            self.log.lock().push(format!("memory_written {:#x} {:#x}", r.base, r.len));
        }
        fn memory_write_unknown(&mut self) {
            self.log.lock().push("memory_write_unknown".to_string());
        }
        fn memory_write_unknown_reach(&mut self, reach: &super::super::issue::arena::RangeSet) {
            self.log.lock().push(format!("memory_write_unknown_reach {:?}", reach.spans().collect::<Vec<_>>()));
        }
    }

    fn cmd_rig() -> (Rig, Arc<Mutex<Vec<String>>>) {
        let log = Arc::new(Mutex::new(Vec::new()));
        (Rig::with_images(true, Box::new(CmdStore { log: log.clone() })), log)
    }

    fn io_over<'a>(arena: &'a super::super::issue::seam::fakes::OneRun, rec: &'a mut super::super::issue::seam::fakes::NoteRecorder, holes: &'a mut super::super::issue::seam::fakes::HoleList) -> Io<'a> {
        Io { arena, rec, holes }
    }

    fn one_run() -> super::super::issue::seam::fakes::OneRun {
        super::super::issue::seam::fakes::OneRun { base: 0x1000, bytes: vec![0; 16], save_holes: Vec::new() }
    }

    #[test]
    fn live_lvimgcmd_every_write_booking_names_the_callers_slot_and_command_even_after_another_queue_fetched() {
        let (r, log) = cmd_rig();
        let sh = r.queue.shared.clone();
        let (arena, mut rec, mut holes) = (one_run(), super::super::issue::seam::fakes::NoteRecorder::default(), super::super::issue::seam::fakes::HoleList::default());
        let (mut a, mut b) = (LockedImages::new(sh.clone(), 0), LockedImages::new(sh.clone(), 1));
        a.set_command(10);
        b.set_command(20);
        a.texture(&mut io_over(&arena, &mut rec, &mut holes), &[0x40, 0, 0, 0, 0, 0, 0, 0], true).unwrap();
        // Another queue fetches between the calls of the first queue's call: the store's slot and command are now the other queue's.
        b.texture(&mut io_over(&arena, &mut rec, &mut holes), &[0x80, 0, 0, 0, 0, 0, 0, 0], true).unwrap();
        log.lock().clear();
        a.mark_written(BASE);
        a.mark_written_levels(BASE + 0x100, 1, 2, (0, 3));
        a.mark_written_layers(BASE + 0x200, (1, 2));
        a.memory_filled(&mut io_over(&arena, &mut rec, &mut holes), GuestRange { base: BASE + 0x300, len: 0x40 }, 0xcc);
        a.mark_written_cover(BASE + 0x400, 0, 0, (0, 1), super::super::images::Must::Whole);
        let want = |what: String| vec!["live_caller 0".to_string(), "set_command 10".to_string(), what];
        let got = log.lock().clone();
        let expect: Vec<String> = [
            format!("mark_written {BASE:#x}"),
            format!("mark_written_levels {:#x} 1 2 (0, 3)", BASE + 0x100),
            format!("mark_written_layers {:#x} (1, 2)", BASE + 0x200),
            format!("memory_filled {:#x} 0x40 0xcc", BASE + 0x300),
        ]
        .into_iter()
        .flat_map(want)
        .collect();
        assert_eq!(got[..expect.len()], expect[..], "each booking is preceded by the caller's slot and command: {got:?}");
        // The other queue's booking carries its own.
        log.lock().clear();
        b.mark_written(BASE + 0x500);
        assert_eq!(*log.lock(), vec!["live_caller 1".to_string(), "set_command 20".to_string(), format!("mark_written {:#x}", BASE + 0x500)]);
        // The call ended: outside one the store is told no command.
        a.finish();
        log.lock().clear();
        a.mark_written(BASE);
        assert_eq!(log.lock()[1], "set_command none");
    }

    /// A draw lane that books a write through the call's image store (as a recorded draw does).
    struct WritingLane;

    impl DrawSkip for WritingLane {
        fn skip(&mut self, _at: &At, _c: &CommandCtx<'_>, _cx: &mut Ctx<'_>, name: &'static str) -> Verdict {
            Verdict::Skip(name)
        }
        fn runs(&self) -> bool {
            true
        }
        fn run(&mut self, _at: &At, _c: &CommandCtx<'_>, cx: &mut Ctx<'_>) -> Verdict {
            cx.images.mark_written(BASE + 0x40);
            live_draw::note_thread_call_for_test();
            Verdict::Done
        }
    }

    #[test]
    fn live_lvimgcmd_the_draw_hook_gives_the_store_the_commands_key_and_queue_and_two_commands_get_two_keys() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let r = Rig::with_lane(Box::new(CmdStore { log: log.clone() }), Box::new(WritingLane));
        let regs = Regs::new();
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 6));
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 7));
        let key = |seq: u64| At { queue: crate::gpu::GFX, submit: 1, packet: 0x2000, seq }.cmd();
        let slot = r.slot;
        let mut want = Vec::new();
        for seq in [6, 7] {
            want.extend([format!("live_caller {slot}"), format!("set_command {}", key(seq)), format!("mark_written {:#x}", BASE + 0x40)]);
        }
        assert_eq!(*log.lock(), want, "the key is the command's queue and packet number (At::cmd), as the replay's walk gives it");
        assert_ne!(key(6), key(7));
        // A command of another queue with the same packet number is another key (the packet number is the queue's own).
        assert_ne!(key(6), At { queue: 7, submit: 1, packet: 0x2000, seq: 6 }.cmd());
        // Must change nothing: a draw that wrote nothing unknown and no CP write voids no fill proof.
        assert!(!log.lock().iter().any(|l| l == "memory_write_unknown" || l.starts_with("memory_written")), "{:?}", log.lock());
    }

    #[test]
    fn live_lvimgcmd_a_refused_command_with_unknown_writes_voids_the_fill_proofs_and_one_that_wrote_nothing_unknown_does_not() {
        let (r, log) = cmd_rig();
        let at = At { queue: crate::gpu::GFX, submit: 3, packet: 0x500, seq: 7 };
        let d = DispatchPacket { groups: Some([1, 1, 1]), indirect: None, initiator: crate::gpu::native_frame::compute::INITIATOR_COMPUTE_SHADER_EN, predicated: false };
        // No program in the store (NoSlots, NoShaders): the dispatch is refused by name and may have written anywhere.
        let v = r.dispatch.lock().dispatch(&at, &d, 0xd07cc984c3426d63, &Regs::new());
        assert!(matches!(v, Verdict::Skip(_)), "{v:?}");
        assert_eq!(log.lock().iter().filter(|l| *l == "memory_write_unknown").count(), 1, "{:?}", log.lock());
        // The call's own delta, form by form: no unknown writer and no device-ranged write is nothing for the store.
        log.lock().clear();
        let mut images = LockedImages::new(r.queue.shared.clone(), r.slot);
        images.void_unknown(&Unrun { cmd: 1, ..Unrun::default() });
        assert!(log.lock().is_empty(), "a command with only bounded writes (the book's ranges) leaves the proofs to its own notes: {:?}", log.lock());
        let mut bounded = Unrun { cmd: 1, ..Unrun::default() };
        bounded.note(GuestRange { base: BASE, len: 0x40 });
        images.void_unknown(&bounded);
        assert!(log.lock().is_empty(), "{:?}", log.lock());
        let mut unknown = Unrun { cmd: 1, ..Unrun::default() };
        unknown.raise("some_cause");
        images.void_unknown(&unknown);
        // (F5) The store is told whose call it serves before the unknown write, so the command that voided the fills is the one it names.
        assert_eq!(*log.lock(), vec![format!("live_caller {}", r.slot), "set_command none".to_string(), "memory_write_unknown".to_string()]);
        log.lock().clear();
        // fixlive5b: every unknown cause of the call with a bounded reach tells the store where; one unbounded cause makes it the old unknown writer.
        let mut reach = Unrun { cmd: 1, ..Unrun::default() };
        reach.raise_with("bounded_cause", true);
        reach.note_reach(BASE, BASE + 0x40);
        images.void_unknown(&reach);
        let told = |log: &Arc<Mutex<Vec<String>>>| log.lock().iter().filter(|l| !l.starts_with("live_caller ") && !l.starts_with("set_command ")).cloned().collect::<Vec<_>>();
        assert_eq!(told(&log), vec![format!("memory_write_unknown_reach {:?}", vec![(BASE, BASE + 0x40)])]);
        assert_eq!(log.lock().first().cloned(), Some(format!("live_caller {}", r.slot)), "the caller is told first");
        log.lock().clear();
        reach.raise("unbounded_cause");
        images.void_unknown(&reach);
        assert_eq!(told(&log), vec!["memory_write_unknown".to_string()]);
        log.lock().clear();
        images.void_unknown(&Unrun { cmd: 1, ranged: 1, ..Unrun::default() });
        assert_eq!(told(&log), vec!["memory_write_unknown".to_string()], "a write only the device knows the extent of");
        // A skipped dispatch (the reader's `skipped`) is the same call.
        log.lock().clear();
        r.dispatch.lock().skipped(&at, Some(0x1234), &Regs::new(), "test_skipped");
        let n = log.lock().iter().filter(|l| *l == "memory_write_unknown").count();
        assert!(n <= 1, "{:?}", log.lock());
    }

    #[test]
    fn live_lvimgcmd_a_cp_write_voids_the_fill_proofs_over_its_range_for_every_cp_form() {
        let (r, log) = cmd_rig();
        let a = BASE + 0x6000;
        // stream_words: one void per run of adjacent words (two runs here), taken in one go, before the write is recorded.
        r.queue.stream_words(cp_at(), &[(a, 1), (a + 4, 2), (a + 0x100, 3)], None).unwrap();
        assert_eq!(*log.lock(), vec![format!("memory_written {a:#x} 0x8"), format!("memory_written {:#x} 0x4", a + 0x100)]);
        // cpu_words, with and without a stream write.
        log.lock().clear();
        r.queue.cpu_words(cp_at(), &[(a + 0x200, 9)], 1, false).unwrap();
        r.queue.cpu_words(cp_at(), &[(a + 0x300, 9), (a + 0x304, 9)], 1, true).unwrap();
        assert_eq!(*log.lock(), vec![format!("memory_written {:#x} 0x4", a + 0x200), format!("memory_written {:#x} 0x8", a + 0x300)]);
        // copy: the destination, not the source.
        log.lock().clear();
        r.queue.copy(cp_at(), a + 0x1000, a + 0x40, 0x20).unwrap();
        assert_eq!(*log.lock(), vec![format!("memory_written {:#x} 0x20", a + 0x1000)]);
        // fill.
        log.lock().clear();
        r.queue.fill(cp_at(), a + 0x2000, 0, 0x40).unwrap();
        assert_eq!(*log.lock(), vec![format!("memory_written {:#x} 0x40", a + 0x2000)]);
        // Must change nothing: no words, nothing voided (and the image store is not taken).
        log.lock().clear();
        r.queue.stream_words(cp_at(), &[], None).unwrap();
        r.queue.cpu_words(cp_at(), &[], 1, true).unwrap();
        assert!(log.lock().is_empty(), "{:?}", log.lock());
    }

    #[test]
    fn live_lvimgcmd_a_cp_write_that_is_refused_still_voids_the_proofs_over_its_range() {
        let (r, log) = cmd_rig();
        // A range that wraps the address space has no place in the arena (`arena_gap`): the stream cannot record the write (named); the
        // game's memory is written all the same.
        let far = u64::MAX - 3;
        let s = r.queue.stream_words(cp_at(), &[(far, 5)], None).unwrap();
        assert_eq!(s.recorded, 0);
        assert!(s.refused.is_some());
        assert_eq!(*log.lock(), vec![format!("memory_written {far:#x} 0x4")]);
    }

    // ---- the census counts (`lr::count`): every hole by name, every draw and dispatch by verdict ----

    #[test]
    fn live_empty_color_export_is_counted_without_a_refused_writer() {
        let rig = Rig::new(true);
        let log = Arc::new(Mutex::new(HoleLog::default()));
        let mut holes = LiveHoles::new(log.clone());
        let export = super::super::drawstate::refusal::EXPORT_NO_WRITE;
        let surface = BASE + 0x2000;
        let draw = at(u32::MAX, 0x1000, 1);
        let base = count::snapshot();

        holes.observation(Hole::new(export, draw.packet));
        assert!(holes.1.is_none());
        assert!(log.lock().take().is_empty());
        assert_eq!(count::snapshot().since(&base), count::Snapshot::default());
        assert_eq!(
            count::observation_rows("status", false),
            vec![format!("NFRAME LIVE OBSERVATION phase=status name={export} count=1")]
        );
        call(&rig, rig.slot, Some(&draw), holes.1, "draw_refused", false, &[surface], &[]);
        assert_eq!(rig.queue.shared.ring.lock().image_link(surface, None), None);

        // A real surface failure still wins as the first hole and keeps its writer booking.
        let failure = super::super::images::name::SURFACE_ALIAS;
        holes.hole(Hole::new(failure, surface));
        assert_eq!(holes.1.map(|first| first.name), Some(failure));
        assert_eq!(log.lock().take().get(failure), Some(&1));
        assert_eq!(count::snapshot().since(&base).holes.get(failure), Some(&1));
        let refused = at(u32::MAX, 0x2000, 2);
        call(&rig, rig.slot, Some(&refused), holes.1, failure, true, &[surface], &[]);
        assert!(rig.queue.shared.ring.lock().image_link(surface, None).is_some());
    }

    #[test]
    fn live_count_a_consumer_hole_a_ring_hole_and_a_cp_hole_are_counted_by_name_and_none_is_lost_past_the_line_cap() {
        let base = count::snapshot();
        // (A call that names nothing counts nothing: must change nothing.)
        let log = Arc::new(Mutex::new(HoleLog::default()));
        drop(LiveHoles::new(log.clone()));
        assert_eq!(count::snapshot().since(&base), count::Snapshot::default());
        // A consumer's holes: more than the line cap of the process, all counted; the queue's own log keeps its count as before.
        let mut h = LiveHoles::new(log.clone());
        for _ in 0..HOLE_LINES_MAX + 20 {
            h.hole(Hole::new("rcount_test_consumer_hole", 0x1000));
        }
        h.hole(Hole::new("rcount_test_other_hole", 0x2000));
        assert!(HOLE_LINES.load(Ordering::Relaxed) > HOLE_LINES_MAX, "the line cap was passed");
        // A ring hole (the refusal ring's drain).
        note_ring_hole(&Hole::new("rcount_test_ring_hole", 0x3000));
        note_ring_hole(&Hole::new("rcount_test_ring_hole", 0x3000));
        // A hole a CP operation names straight into the queue's log.
        log.lock().note("rcount_test_cp_hole", 3);
        let d = count::snapshot().since(&base);
        let got: Vec<(&str, u64)> = d.holes.iter().map(|(n, c)| (*n, *c)).collect();
        assert_eq!(got, vec![("rcount_test_consumer_hole", HOLE_LINES_MAX + 20), ("rcount_test_cp_hole", 3), ("rcount_test_other_hole", 1), ("rcount_test_ring_hole", 2)]);
        // The queue's log holds what it held before this piece: the consumer's and the CP's holes by name, not the ring's.
        let taken = log.lock().take();
        assert_eq!(taken.get("rcount_test_consumer_hole"), Some(&(HOLE_LINES_MAX + 20)));
        assert_eq!(taken.get("rcount_test_cp_hole"), Some(&3));
        assert!(!taken.contains_key("rcount_test_ring_hole"));
        // Taking the log counts nothing again.
        assert_eq!(count::snapshot().since(&base), d);
    }

    #[test]
    fn live_count_a_dispatch_run_and_a_dispatch_skip_count_in_their_verdict() {
        let base = count::snapshot();
        count_dispatch(&Verdict::Done);
        count_dispatch(&Verdict::Done);
        count_dispatch(&Verdict::Skip("rcount_test"));
        count_dispatch(&Verdict::SkipDetail("rcount_test", 7));
        let d = count::snapshot().since(&base);
        assert_eq!((d.dispatches_clean, d.dispatches_refused, d.draws_clean, d.draws_refused), (2, 2, 0, 0));
        // The sink's own refusals: no program in the store (a Skip verdict), and a dispatch the book skipped before the sink.
        let r = Rig::new(true);
        let at = At { queue: crate::gpu::GFX, submit: 3, packet: 0x500, seq: 7 };
        let dp = DispatchPacket { groups: Some([1, 1, 1]), indirect: None, initiator: crate::gpu::native_frame::compute::INITIATOR_COMPUTE_SHADER_EN, predicated: false };
        let base = count::snapshot();
        let v = r.dispatch.lock().dispatch(&at, &dp, 0xd07cc984c3426d63, &Regs::new());
        assert!(matches!(v, Verdict::Skip(_)), "{v:?}");
        let d = count::snapshot().since(&base);
        assert_eq!((d.dispatches_clean, d.dispatches_refused), (0, 1));
        r.dispatch.lock().skipped(&at, Some(0x4000), &Regs::new(), "rcount_test_pgm");
        let d = count::snapshot().since(&base);
        assert_eq!((d.dispatches_clean, d.dispatches_refused, d.draws_clean, d.draws_refused), (0, 2, 0, 0));
    }

    /// A draw lane that runs every draw to its end.
    struct DoneDraw;

    impl DrawSkip for DoneDraw {
        fn skip(&mut self, _at: &At, _c: &CommandCtx<'_>, _cx: &mut Ctx<'_>, name: &'static str) -> Verdict {
            Verdict::Skip(name)
        }
        fn runs(&self) -> bool {
            true
        }
        fn run(&mut self, at: &At, _c: &CommandCtx<'_>, cx: &mut Ctx<'_>) -> Verdict {
            cx.io.rec.write_claims().unwrap().no_draw(*at, super::super::resource::NoDraw::ZeroCount {
                elements: 0, instances: 1,
            }).unwrap();
            Verdict::Done
        }
    }

    /// A draw lane that accepts the draw and records one Vulkan draw call for it.
    struct RecordingDraw;

    impl DrawSkip for RecordingDraw {
        fn skip(&mut self, _at: &At, _c: &CommandCtx<'_>, _cx: &mut Ctx<'_>, name: &'static str) -> Verdict {
            Verdict::Skip(name)
        }
        fn runs(&self) -> bool {
            true
        }
        fn run(&mut self, _at: &At, _c: &CommandCtx<'_>, _cx: &mut Ctx<'_>) -> Verdict {
            live_draw::note_thread_call_for_test();
            Verdict::Done
        }
    }

    #[test]
    fn live_draw_totals_count_a_recorded_draw_apart_from_an_accepted_draw_with_no_draw_call_and_a_refused_one() {
        let regs = Regs::new();
        let r = Rig::with(true, true);
        let totals = || (DRAWS_DONE.load(Ordering::Relaxed), DRAWS_RECORDED.load(Ordering::Relaxed), DRAWS_NO_DRAW_CALL.load(Ordering::Relaxed), DRAWS_REFUSED.load(Ordering::Relaxed));
        let at_start = totals();
        // Accepted, no draw call recorded (a zero count, an empty scissor, an inert state or a resolve look like this to the hook).
        *r.draws.lock().draw.lock() = Some(SendDraw(Box::new(DoneDraw)));
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 1));
        let after_empty = totals();
        assert!(after_empty.0 > at_start.0 && after_empty.2 > at_start.2, "accepted: counted done");
        assert_eq!(after_empty.1, at_start.1, "an accepted draw that recorded no call is not counted recorded");
        // Accepted with a draw call recorded.
        *r.draws.lock().draw.lock() = Some(SendDraw(Box::new(RecordingDraw)));
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 2));
        let after_drawn = totals();
        assert!(after_drawn.0 > after_empty.0 && after_drawn.1 > after_empty.1, "recorded: counted done and recorded");
        // A lane that does not run the draw: refused, neither recorded nor done.
        let r2 = Rig::new(true);
        let before_refused = totals();
        r2.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 1));
        let after_refused = totals();
        assert!(after_refused.3 > before_refused.3, "refused");
    }

    #[test]
    fn live_count_a_draw_that_ran_and_a_draw_that_was_skipped_or_had_no_lane_count_in_their_verdict() {
        let regs = Regs::new();
        let base = count::snapshot();
        // A lane that does not run draws, and a lane whose run is refused: refused draws.
        let r = Rig::new(true);
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 1));
        let r2 = Rig::with(true, true);
        r2.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 1));
        let d = count::snapshot().since(&base);
        assert_eq!((d.draws_clean, d.draws_refused, d.dispatches_clean, d.dispatches_refused), (0, 2, 0, 0));
        // A lane that runs the draw: a clean draw, and the draw status counter agrees.
        *r2.draws.lock().draw.lock() = Some(SendDraw(Box::new(DoneDraw)));
        let done = DRAWS_DONE.load(Ordering::Relaxed);
        r2.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 2));
        r2.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 3));
        let d = count::snapshot().since(&base);
        assert_eq!((d.draws_clean, d.draws_refused), (2, 2));
        assert!(DRAWS_DONE.load(Ordering::Relaxed) >= done + 2);
        // Another queue's draw is refused by name (`draw_not_on_graphics_queue`): the lane never runs it.
        let slot2 = r2.spine.attach(7, "acb").unwrap();
        let ring = FakeRing { used: 0, cap: u64::MAX, resets: Arc::new(AtomicU64::new(0)) };
        let (_q, _d, mut other) = queue_parts(r2.queue.shared.clone(), r2.spine.clone(), slot2, false, Arc::new(NoSlots), Box::new(LogOps(r2.log.clone(), r2.fake.clone())), Box::new(ring));
        other.command(&command_ctx(&regs, 7, 4));
        let d = count::snapshot().since(&base);
        assert_eq!((d.draws_clean, d.draws_refused), (2, 3));
        // No draw lane could be made: the draw is not run, and it is a refused draw (its hole is counted by name).
        let make: DrawMaker = Box::new(|| Err("rcount test: no lane".to_string()));
        let shared = LiveShared::new(r2.arena.clone(), Arc::new(NoShaders), Box::new(NoImages), None, make);
        let slot3 = r2.spine.attach(9, "acb2").unwrap();
        let ring = FakeRing { used: 0, cap: u64::MAX, resets: Arc::new(AtomicU64::new(0)) };
        let (_q, _d, mut nolane) = queue_parts(shared, r2.spine.clone(), slot3, true, Arc::new(NoSlots), Box::new(LogOps(r2.log.clone(), r2.fake.clone())), Box::new(ring));
        nolane.command(&command_ctx(&regs, 9, 5));
        let d = count::snapshot().since(&base);
        assert_eq!((d.draws_clean, d.draws_refused), (2, 4));
        assert_eq!(d.holes.get(name::LIVE_DRAW_LANE_UNAVAILABLE), Some(&1));
    }

    #[test]
    fn live_count_the_readers_own_stops_are_counted_once_at_the_submission_end_and_the_consumers_holes_are_not_counted_twice() {
        use super::super::Skips;
        let r = Rig::new(true);
        let base = count::snapshot();
        let mut skips = Skips::default();
        // Nothing noted: nothing counted (must change nothing).
        r.queue.end_submission(&mut skips);
        assert_eq!(count::snapshot().since(&base), count::Snapshot::default());
        // The reader stopped twice by one name, once by another with a detail; a consumer named a hole in the same submission.
        skips.note("rcount_test_stop_a");
        skips.note_detail("rcount_test_stop_b", 5);
        skips.note_detail("rcount_test_stop_b", 5);
        LiveHoles::new(r.queue.holes.clone()).hole(Hole::new("rcount_test_cons_hole", 0x10));
        r.queue.end_submission(&mut skips);
        let d = count::snapshot().since(&base);
        let got: Vec<(&str, u64)> = d.holes.iter().map(|(n, c)| (*n, *c)).collect();
        assert_eq!(got, vec![("rcount_test_cons_hole", 1), ("rcount_test_stop_a", 1), ("rcount_test_stop_b5", 2)], "the hole once, the stops once each");
        assert_eq!(skips.count("rcount_test_cons_hole"), 1, "the reader's refusals still hold the consumer's hole as before");
        // A later submission with nothing new counts nothing; one new stop counts only itself.
        r.queue.end_submission(&mut skips);
        assert_eq!(count::snapshot().since(&base), d);
        skips.note("rcount_test_stop_a");
        r.queue.end_submission(&mut skips);
        let d2 = count::snapshot().since(&base);
        assert_eq!(d2.holes.get("rcount_test_stop_a"), Some(&2));
        assert_eq!((d2.holes.get("rcount_test_stop_b5"), d2.holes.get("rcount_test_cons_hole")), (Some(&2), Some(&1)));
    }

    // ---- what the engine tells the game side (piece rcarry)

    /// An image store that holds the given guest ranges `(start, bytes)`; its other answers are `NoImages`'.
    struct HeldImages(Vec<(u64, u64)>);

    impl ImageStore for HeldImages {
        fn texture(&mut self, _io: &mut Io<'_>, _t: &[u32; 8], _w: bool) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn color_target(&mut self, _io: &mut Io<'_>, _r: &Regs, _s: u32) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn depth_target(&mut self, _io: &mut Io<'_>, _r: &Regs) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn sampler(&mut self, _s: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
            Err("sampler_unresolved")
        }
        fn written(&self, _base: u64) -> Option<Surface> {
            None
        }
        fn held_ranges(&self) -> Vec<(u64, u64)> {
            self.0.clone()
        }
    }

    /// Recorded writes reach the host as ranges: a surface-less buffer write as its range, CP words as the runs they make (words that touch are one
    /// range, any order), a write through a descriptor no command named as a write of unknown extent. Must change nothing: with a host that wants
    /// nothing (the game's, a plain one) the same calls tell it nothing and the arena answers as before.
    #[test]
    fn live_recorded_writes_are_told_to_the_host_as_ranges_and_unknown_writes() {
        let r = Rig::new(true);
        // The host wants nothing (the default): nothing is kept.
        r.arena.note_gpu_write(&r.buf(BASE + 0x1000, 0x40), r.slot, 1, 0);
        r.arena.note_cp_words(&[(BASE + 0x1100, 1)], r.slot, 1);
        let (slot2, mut rec2) = second_queue(&r);
        rec2.write_unbounded(true);
        assert_eq!(r.host.take_told(), (Vec::new(), 0));
        assert!(Arena::gpu_written(&*r.arena, GuestRange { base: BASE + 0x1000, len: 4 }), "the arena's own answers are as before");
        // The host keeps what it is told.
        r.host.keep_told(true);
        r.arena.note_gpu_write(&r.buf(BASE + 0x2000, 0x40), r.slot, 2, 0);
        assert_eq!(r.host.take_told(), (vec![(BASE + 0x2000, BASE + 0x2040)], 0));
        r.arena.note_cp_words(&[(BASE + 0x3001, 1), (BASE + 0x3004, 2), (BASE + 0x3008, 3), (BASE + 0x3100, 4), (BASE + 0x30fc, 5)], r.slot, 3);
        assert_eq!(r.host.take_told(), (vec![(BASE + 0x3000, BASE + 0x300c), (BASE + 0x3100, BASE + 0x3104), (BASE + 0x30fc, BASE + 0x3100)], 0));
        r.arena.note_cp_words(&[], r.slot, 4);
        assert_eq!(r.host.take_told(), (Vec::new(), 0), "no word, no call");
        rec2.write_unbounded(true);
        assert_eq!(r.host.take_told(), (Vec::new(), 1));
        let _ = slot2;
    }

    /// What a booked command tells the host: the ranges and images a skipped command would have written, one unknown write for an unknown writer or a
    /// command that wrote memory the CPU cannot bound, and the guest memory of each surface it recorded work into (a surface no store holds is a
    /// write of unknown extent). A host that wants nothing is told nothing, and no store lock is taken for it.
    #[test]
    fn live_a_booked_command_tells_the_host_its_ranges_images_unknown_writes_and_surfaces() {
        let r = Rig::with_images(true, Box::new(HeldImages(vec![(BASE + 0x8000, 0x3000)])));
        let sh = r.queue.shared.clone();
        let mut delta = Unrun { cmd: 3, ..Unrun::default() };
        delta.note(GuestRange { base: BASE + 0x2000, len: 0x40 });
        delta.note(GuestRange { base: BASE + 0x2040, len: 0x40 });
        delta.note_image(GuestRange { base: BASE + 0x6000, len: 0x1000 });
        let (inside, edge, outside) = (Span::whole(BASE + 0x9000), Span::whole(BASE + 0xa000 + 0xfff), Span::whole(BASE + 0xb000));
        // A host that wants nothing: nothing, even with the store locked (no lock is taken).
        {
            let _held = sh.images.lock();
            sh.book_command(&[], &[inside, outside], &delta, r.slot, &r.spine, None, refusal_census::Command::Cp, None, "x", true, None);
        }
        assert_eq!(r.host.take_told(), (Vec::new(), 0));
        // A host that keeps: ranges, images, then the surfaces in order: held (its whole range), held at its last byte, not held (unknown).
        r.host.keep_told(true);
        sh.tell_host(&[inside, edge, outside], &delta);
        assert_eq!(
            r.host.take_told(),
            (vec![(BASE + 0x2000, BASE + 0x2080), (BASE + 0x6000, BASE + 0x7000), (BASE + 0x8000, BASE + 0xb000), (BASE + 0x8000, BASE + 0xb000)], 1),
            "the two buffer ranges are one; the surface past the held range is an unknown write"
        );
        // An unknown writer on the book, and a command that ran and wrote memory the CPU cannot bound.
        let mut u = Unrun { cmd: 4, ..Unrun::default() };
        u.raise("some_cause");
        sh.tell_host(&[], &u);
        assert_eq!(r.host.take_told(), (Vec::new(), 1));
        let mut b = Unrun { cmd: 5, ..Unrun::default() };
        b.device_ranged("a_store_through_a_written_descriptor");
        sh.tell_host(&[], &b);
        assert_eq!(r.host.take_told(), (Vec::new(), 1));
        // A call that wrote nothing tells nothing; booking goes on to tell through `book_command`.
        sh.tell_host(&[], &Unrun::default());
        assert_eq!(r.host.take_told(), (Vec::new(), 0));
        sh.book_command(&[], &[inside], &delta, r.slot, &r.spine, None, refusal_census::Command::Cp, None, "x", true, None);
        assert_eq!(r.host.take_told().1, 0);
        assert!(!sh.words.covers(BASE + 0x9000, 4), "the booking itself is as before: the surface is not a word-book note");
    }

    /// The installed engine's held ranges: empty when none is installed (a test process has none).
    #[test]
    fn live_held_ranges_are_empty_with_no_engine_installed() {
        if !installed() {
            assert!(held_ranges().is_empty());
        }
    }

    // ---- the CP write rules: dword alignment (cp_unaligned), the copy length and overlap refusals, and the 64 KiB update pieces ----

    /// A [`LogOps`] whose buffer update goes through [`update_pieces`], as the device's does: one logged call per piece the device is given.
    struct PieceOps(LogOps);

    impl CmdOps for PieceOps {
        fn barrier_all(&self, cb: vk::CommandBuffer) {
            self.0.barrier_all(cb)
        }
        fn barrier_cp(&self, cb: vk::CommandBuffer) {
            self.0.barrier_cp(cb)
        }
        fn image_barrier(&self, cb: vk::CommandBuffer, i: vk::Image, a: vk::ImageAspectFlags, s: ImgStep) {
            self.0.image_barrier(cb, i, a, s)
        }
        fn update_buffer(&self, cb: vk::CommandBuffer, b: vk::Buffer, offset: u64, data: &[u8]) {
            update_pieces(offset, data, |at, piece| self.0.update_buffer(cb, b, at, piece));
        }
        fn copy_buffer(&self, cb: vk::CommandBuffer, s: vk::Buffer, d: vk::Buffer, so: u64, d_off: u64, n: u64) {
            self.0.copy_buffer(cb, s, d, so, d_off, n)
        }
        fn fill_buffer(&self, cb: vk::CommandBuffer, b: vk::Buffer, offset: u64, size: u64, v: u32) {
            self.0.fill_buffer(cb, b, offset, size, v)
        }
    }

    /// A recorder of its own on the rig's spine whose buffer updates are cut into pieces, and the log lines it adds, read with `lines_since`.
    fn piece_recorder(r: &Rig) -> SpineRecorder {
        let slot = r.spine.attach(9, "pcb").unwrap();
        SpineRecorder::new(r.spine.clone(), slot, r.arena.clone(), Box::new(PieceOps(LogOps(r.log.clone(), r.fake.clone()))), r.leaf.clone())
    }

    /// The recorded device calls of one kind ("update", "copy", "fill") since the log had `from` lines.
    fn lines_since(r: &Rig, from: usize, kind: &str) -> Vec<String> {
        r.log.lock().iter().skip(from).map(|(_, w)| w.clone()).filter(|w| w.starts_with(kind)).collect()
    }

    #[test]
    fn live_cp_write_not_on_a_dword_names_cp_unaligned_and_records_nothing() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        let before = r.log.lock().len();
        let mut rec = r.queue.rec.lock();
        // vkCmdUpdateBuffer: "dstOffset must be a multiple of 4": the window offset is a + 2 - BASE.
        assert_eq!(rec.cp_write(r.buf(a + 2, 4), &[1]), Err("cp_unaligned"));
        // "dataSize must be a multiple of 4": the range is 6 bytes, the words are 4 bytes.
        assert_eq!(rec.cp_write(r.buf(a, 6), &[1]), Err("cp_unaligned"));
        // The range is not the words' size (8 bytes for two words, 4 for one) although both are dword multiples.
        assert_eq!(rec.cp_write(r.buf(a, 4), &[1, 2]), Err("cp_unaligned"));
        assert_eq!(rec.cp_write(r.buf(a, 8), &[1]), Err("cp_unaligned"));
        assert_eq!(rec.cp_write(r.buf(a + 1, 8), &[1, 2]), Err("cp_unaligned"));
        drop(rec);
        assert_eq!(r.log.lock().len(), before, "a refused write recorded no barrier and no update");
    }

    #[test]
    fn live_cp_write_on_a_dword_records_one_update_and_no_words_records_nothing() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        let before = r.log.lock().len();
        // Must change nothing: an aligned 16-byte write is one update of 16 bytes at its own offset.
        r.queue.rec.lock().cp_write(r.buf(a, 16), &[1, 2, 3, 4]).unwrap();
        assert_eq!(lines_since(&r, before, "update"), vec![format!("update {:#x} 16", a - BASE)]);
        // No words: Ok and not a call, whatever the range.
        let before = r.log.lock().len();
        r.queue.rec.lock().cp_write(r.buf(a + 2, 6), &[]).unwrap();
        assert!(lines_since(&r, before, "update").is_empty());
    }

    #[test]
    fn live_cp_write_over_64_kib_goes_in_64_kib_update_pieces() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        let mut rec = piece_recorder(&r);
        // vkCmdUpdateBuffer: "dataSize must be less than or equal to 65536": 70000 bytes are 65536 + 4464, the second at 65536 further on.
        let before = r.log.lock().len();
        rec.cp_write(r.buf(a, 70000), &vec![0xA5A5_A5A5u32; 17500]).unwrap();
        assert_eq!(lines_since(&r, before, "update"), vec![format!("update {:#x} 65536", a - BASE), format!("update {:#x} 4464", a - BASE + 65536)]);
        // Exactly 64 KiB is one piece, 64 KiB + 4 bytes is two, 16 bytes is one.
        let before = r.log.lock().len();
        rec.cp_write(r.buf(a, 65536), &vec![1u32; 16384]).unwrap();
        assert_eq!(lines_since(&r, before, "update"), vec![format!("update {:#x} 65536", a - BASE)]);
        let before = r.log.lock().len();
        rec.cp_write(r.buf(a, 65540), &vec![1u32; 16385]).unwrap();
        assert_eq!(lines_since(&r, before, "update"), vec![format!("update {:#x} 65536", a - BASE), format!("update {:#x} 4", a - BASE + 65536)]);
        let before = r.log.lock().len();
        rec.cp_write(r.buf(a, 16), &[1, 2, 3, 4]).unwrap();
        assert_eq!(lines_since(&r, before, "update"), vec![format!("update {:#x} 16", a - BASE)]);
    }

    #[test]
    fn update_pieces_cuts_at_64_kib_at_each_pieces_own_offset() {
        let data = vec![7u8; 65536 * 2 + 8];
        let mut got = Vec::new();
        update_pieces(0x40, &data, |at, piece| got.push((at, piece.len())));
        assert_eq!(got, vec![(0x40, 65536), (0x40 + 65536, 65536), (0x40 + 2 * 65536, 8)]);
        let mut none = 0;
        update_pieces(0x40, &[], |_, _| none += 1);
        assert_eq!(none, 0, "no data, no call");
    }

    #[test]
    fn live_cp_copy_not_on_a_dword_names_cp_unaligned_and_records_nothing() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        let before = r.log.lock().len();
        let mut rec = r.queue.rec.lock();
        assert_eq!(rec.cp_copy(r.buf(a + 2, 0x40), r.buf(a + 0x2000, 0x40)), Err("cp_unaligned"), "source offset 2");
        assert_eq!(rec.cp_copy(r.buf(a, 0x40), r.buf(a + 0x2002, 0x40)), Err("cp_unaligned"), "destination offset 2");
        assert_eq!(rec.cp_copy(r.buf(a, 6), r.buf(a + 0x2000, 6)), Err("cp_unaligned"), "length 6");
        drop(rec);
        assert_eq!(r.log.lock().len(), before);
    }

    #[test]
    fn live_cp_copy_length_and_overlap_are_refused_by_name_and_a_clean_copy_records_one_call() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        let before = r.log.lock().len();
        let mut rec = r.queue.rec.lock();
        assert_eq!(rec.cp_copy(r.buf(a, 0x40), r.buf(a + 0x2000, 0x20)), Err("cp_copy_length"), "lengths differ");
        assert_eq!(rec.cp_copy(BufRef { buffer: vk::Buffer::from_raw(WIN), offset: a - BASE, len: 0 }, BufRef { buffer: vk::Buffer::from_raw(WIN), offset: a + 0x2000 - BASE, len: 0 }), Err("cp_copy_length"), "length 0");
        // Two ranges of one memory that share a byte (a copy within one buffer is a region overlap).
        assert_eq!(rec.cp_copy(r.buf(a, 0x40), r.buf(a + 0x20, 0x40)), Err("cp_copy_overlap"), "overlapping");
        assert_eq!(rec.cp_copy(r.buf(a, 0x40), r.buf(a, 0x40)), Err("cp_copy_overlap"), "the same range");
        assert!(lines_since(&r, before, "copy").is_empty(), "every refusal recorded nothing");
        // Must change nothing: touching ranges (the source ends where the destination begins) are not an overlap, and copy as one call.
        rec.cp_copy(r.buf(a, 0x40), r.buf(a + 0x40, 0x40)).unwrap();
        drop(rec);
        assert_eq!(lines_since(&r, before, "copy"), vec![format!("copy {:#x} {:#x} 64", a - BASE, a + 0x40 - BASE)]);
    }

    #[test]
    fn live_cp_fill_not_on_a_dword_names_cp_unaligned_and_a_dword_fill_records_one_call() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        let before = r.log.lock().len();
        let mut rec = r.queue.rec.lock();
        // vkCmdFillBuffer: "dstOffset must be a multiple of 4", "size must be a multiple of 4".
        assert_eq!(rec.cp_fill(r.buf(a + 2, 8), 1), Err("cp_unaligned"), "offset 2");
        assert_eq!(rec.cp_fill(r.buf(a, 6), 1), Err("cp_unaligned"), "length 6");
        assert!(lines_since(&r, before, "fill").is_empty());
        // Length 0 is Ok and not a call; an aligned fill is one call with its value.
        rec.cp_fill(BufRef { buffer: vk::Buffer::from_raw(WIN), offset: a + 2 - BASE, len: 0 }, 1).unwrap();
        assert!(lines_since(&r, before, "fill").is_empty());
        rec.cp_fill(r.buf(a + 0x100, 0x40), 0xAB).unwrap();
        drop(rec);
        assert_eq!(lines_since(&r, before, "fill"), vec![format!("fill {:#x} 64 0xab", a + 0x100 - BASE)]);
    }

    /// A [`LogOps`] that also keeps every step an image was given (the live device calls make their barriers from these, `record_step`).
    struct StepOps(LogOps, Arc<Mutex<Vec<(vk::Image, ImgStep)>>>);

    impl CmdOps for StepOps {
        fn barrier_all(&self, cb: vk::CommandBuffer) {
            self.0.barrier_all(cb)
        }
        fn barrier_cp(&self, cb: vk::CommandBuffer) {
            self.0.barrier_cp(cb)
        }
        fn image_barrier(&self, cb: vk::CommandBuffer, i: vk::Image, a: vk::ImageAspectFlags, s: ImgStep) {
            self.1.lock().push((i, s));
            self.0.image_barrier(cb, i, a, s)
        }
        fn update_buffer(&self, cb: vk::CommandBuffer, b: vk::Buffer, offset: u64, data: &[u8]) {
            self.0.update_buffer(cb, b, offset, data)
        }
        fn copy_buffer(&self, cb: vk::CommandBuffer, s: vk::Buffer, d: vk::Buffer, so: u64, d_off: u64, n: u64) {
            self.0.copy_buffer(cb, s, d, so, d_off, n)
        }
        fn fill_buffer(&self, cb: vk::CommandBuffer, b: vk::Buffer, offset: u64, size: u64, v: u32) {
            self.0.fill_buffer(cb, b, offset, size, v)
        }
    }

    type Steps = Arc<Mutex<Vec<(vk::Image, ImgStep)>>>;

    /// A recorder of its own on the rig's spine (a queue of family `family`) whose image steps are kept.
    fn step_recorder(r: &Rig, family: u32) -> (usize, SpineRecorder, Steps) {
        let slot = r.spine.attach(family, "steps").unwrap();
        let steps: Steps = Arc::new(Mutex::new(Vec::new()));
        (slot, SpineRecorder::new(r.spine.clone(), slot, r.arena.clone(), Box::new(StepOps(LogOps(r.log.clone(), r.fake.clone()), steps.clone())), r.leaf.clone()), steps)
    }

    #[test]
    fn live_msaa_depth_preserves_old_locations_and_refuses_before_recording_in_both_orders() {
        let r = Rig::new(true);
        let (slot, mut rec, log) = step_recorder(&r, 0);
        let standard = super::super::msaa::depth_pattern(4, &super::super::msaa::Locations::Standard).unwrap();
        let custom = (4, false, [0x13; 32]);
        let range = Subresources { mip: 0, levels: 1, layer: 0, layers: 1 };
        let depth = vk::ImageAspectFlags::DEPTH;
        let both = depth | vk::ImageAspectFlags::STENCIL;
        for (n, (old, new)) in [(standard, custom), (custom, standard)].into_iter().enumerate() {
            let image = vk::Image::from_raw(510 + n as u64);
            rec.depth_image_created(image, range, true, Some(old));
            rec.image_use(image, both, Use::Depth { write: true });
            rec.cmd();
            rec.depth_image_rendered(image, range, old, both);
            let before = log.lock().len();
            assert_eq!(rec.depth_pattern_check(image, range, new, ClearEvidence::Recorded), Err(super::super::issue::barrier::PATTERN_CHANGE));
            assert_eq!(log.lock().len(), before);
            assert_eq!(rec.depth_pattern_check(image, range, old, ClearEvidence::Recorded), Ok(None));
            let clear = Initialize { range, aspects: depth };
            rec.image_initialize(image, both, clear);
            rec.cmd();
            let step = log.lock().last().unwrap().1;
            assert_eq!(step.old, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
            assert_eq!(step.locations, Some(old));
            rec.depth_image_cleared(image, clear, Some(0.25));
            assert_eq!(rec.depth_pattern_check(image, range, new, ClearEvidence::Recorded), Ok(Some(0.25)));
            rec.image_use(image, both, Use::Depth { write: true });
            rec.cmd();
            assert_eq!(log.lock().last().unwrap().1.locations, Some(old));
            rec.depth_image_rendered(image, range, new, depth);
            r.spine.flush(slot).unwrap();
            assert_eq!(log.lock().last().unwrap().1.locations, Some(new));
        }
    }

    // ---- graphics side batches (`submit::side`): depth and stencil map work of a compute queue ----

    /// Ops of a compute queue: the pool's family has no GRAPHICS.
    struct ComputeOps(LogOps);

    impl CmdOps for ComputeOps {
        fn graphics_queue(&self, _slot: usize) -> bool {
            false
        }
        fn barrier_all(&self, cb: vk::CommandBuffer) {
            self.0.barrier_all(cb)
        }
        fn barrier_cp(&self, cb: vk::CommandBuffer) {
            self.0.barrier_cp(cb)
        }
        fn image_barrier(&self, cb: vk::CommandBuffer, i: vk::Image, a: vk::ImageAspectFlags, s: ImgStep) {
            self.0.image_barrier(cb, i, a, s)
        }
        fn update_buffer(&self, cb: vk::CommandBuffer, b: vk::Buffer, offset: u64, data: &[u8]) {
            self.0.update_buffer(cb, b, offset, data)
        }
        fn copy_buffer(&self, cb: vk::CommandBuffer, s: vk::Buffer, d: vk::Buffer, so: u64, d_off: u64, n: u64) {
            self.0.copy_buffer(cb, s, d, so, d_off, n)
        }
        fn fill_buffer(&self, cb: vk::CommandBuffer, b: vk::Buffer, offset: u64, size: u64, v: u32) {
            self.0.fill_buffer(cb, b, offset, size, v)
        }
    }

    /// A spine with a graphics queue and a compute queue (slot 1) on a made-up device that offers side batches or not, and the compute queue's recorder.
    fn side_rig(offered: bool) -> (Arc<Fake>, Arc<Spine>, usize, Log, SpineRecorder) {
        let fake = Arc::new(Fake::default());
        fake.side.store(offered, Ordering::SeqCst);
        let host = Arc::new(SparseHost::new());
        let spine = Spine::new(fake.clone(), host.clone(), quick());
        spine.set_live();
        spine.attach(crate::gpu::GFX, "gfx").unwrap();
        let slot = spine.attach(0x50, "acb0x50").unwrap();
        let arena = Arc::new(LiveArena::new(host, Arc::new(OneWindow), spine.clone()));
        let log: Log = Arc::new(Mutex::new(Vec::new()));
        let leaf = Arc::new(RenderLeaf::new(Box::new(|_| {})));
        let rec = SpineRecorder::new(spine.clone(), slot, arena, Box::new(ComputeOps(LogOps(log.clone(), fake.clone()))), leaf);
        (fake, spine, slot, log, rec)
    }

    #[test]
    fn w7_side_claim_uses_the_submitted_side_timeline() {
        use super::super::resource::*;
        let (fake, spine, slot, _, mut rec) = side_rig(true);
        let occurrence = |seq| at(0x50, 0x300 + 4 * seq, seq);
        let game_cb = rec.cmd();
        let before = rec.operation(occurrence(1), 0).unwrap();
        rec.side_scope_begin();
        assert!(rec.graphics_work());
        let cb = rec.cmd();
        assert_ne!(cb, game_cb);
        let op = rec.operation(occurrence(2), 0).unwrap();
        assert_eq!(op.batch.timeline, Timeline::GraphicsSide(slot));
        assert_eq!(spine.phase(before.batch), Ok(Phase::Recorded));
        assert_eq!(spine.phase(op.batch), Ok(Phase::Recorded));
        assert_eq!(spine.dependency(before, Access::Gpu { op, usage: Use::Write }), Ok(Dependency::Ready));
        assert!(spine.dependency(op, Access::Gpu { op: before, usage: Use::Read }).is_err());
        let bytes = GuestRange { base: BASE + 0x200, len: 4 };
        let region = Region {
            resource: Resource::Buffer(OneWindow.window(bytes).unwrap()), bytes, rect: None, z: None, samples: None,
        };
        let claim = rec.declare(WriteDeclaration {
            op, output: 0, usage: Use::Write, reach: region, load: Coverage::None, overwrite: Coverage::Whole,
        }, &BindingProof::Prepared(op)).unwrap();
        let mark = RangeMark { map: crate::mem::MAP_GEN.load(Ordering::Acquire), touched: 1, image: 1, cp: 1, copies: 1 };
        let backing = Backing { allocation: 1, storage: Storage::Owned { bytes, offset: bytes.base, lifetime: 1 }, mark, watch: 1 };
        assert_eq!(rec.reserve(claim, game_cb, &[backing]), Err("write_stale_operation"));
        rec.reserve(claim, cb, &[backing]).unwrap();
        let mut writes = Vec::new();
        rec.recorded(claim, cb, &[Store { region, overwrite: Coverage::Whole, content: Content::Plain, origin: None }], &mut writes).unwrap();
        rec.side_scope_end().unwrap();
        assert_eq!(fake.sides.lock().as_slice(), &[(slot, op.batch.value, before.batch.value, cb.as_raw())]);
        let after_cb = rec.cmd();
        let after = rec.operation(occurrence(3), 0).unwrap();
        assert_ne!(after_cb, cb);
        assert_ne!(after.recording, op.recording);
        assert_eq!(spine.dependency(writes[0].declaration().op, Access::Gpu { op: after, usage: Use::Read }), Ok(Dependency::Ready));
    }

    const DEPTH: vk::ImageAspectFlags = vk::ImageAspectFlags::DEPTH;
    const STENCIL: vk::ImageAspectFlags = vk::ImageAspectFlags::STENCIL;

    #[test]
    fn side_a_compute_recorder_records_depth_and_stencil_in_a_side_batch_inside_a_scope() {
        for aspect in [DEPTH, STENCIL, DEPTH | STENCIL] {
            let (fake, spine, slot, log, mut rec) = side_rig(true);
            // Outside a scope nothing opens: the answer is the queue's own.
            assert!(!rec.graphics_for(aspect), "{aspect:?}");
            assert!(!rec.graphics_for(vk::ImageAspectFlags::COLOR));
            rec.side_scope_begin();
            // A colour aspect never opens a side batch; the queue has no graphics.
            assert!(!rec.graphics_for(vk::ImageAspectFlags::COLOR));
            assert!(fake.sides.lock().is_empty());
            let first = rec.cmd();
            assert!(rec.graphics_for(aspect), "{aspect:?}");
            // From here the commands go into the side batch's command buffer, in a new recording.
            let image = vk::Image::from_raw(0x7100 + aspect.as_raw() as u64);
            let recording = rec.recording();
            rec.image_use(image, aspect, Use::TransferDst);
            let side_cb = rec.cmd();
            assert_ne!(side_cb, first);
            assert_eq!(rec.cmd(), side_cb);
            assert!(rec.graphics_for(vk::ImageAspectFlags::COLOR), "inside the side batch every aspect can be copied");
            assert!(recording >= 1);
            rec.side_scope_end().unwrap();
            // The side batch is queued behind the batch that held `first`, and the next command opens the batch after it.
            let sides = fake.sides.lock().clone();
            assert_eq!(sides.len(), 1, "{aspect:?}");
            assert_eq!(sides[0], (slot, 1, 1, side_cb.as_raw()));
            let next = rec.cmd();
            assert_ne!(next, side_cb);
            assert_ne!(next, first);
            // The image went to the layout the copy needs and came home inside the side batch's command buffer.
            let on_side: Vec<String> = log.lock().iter().filter(|(c, _)| *c == side_cb.as_raw()).map(|(_, w)| w.clone()).collect();
            assert_eq!(on_side.iter().filter(|l| l.as_str() == "image_barrier").count(), 2, "{on_side:?}");
            spine.flush(slot).unwrap();
            let submits: Vec<(usize, u64)> = fake.submits.lock().iter().filter(|s| s.0 == slot).map(|s| (s.0, s.1)).collect();
            assert_eq!(submits, [(slot, 1), (slot, 2)], "the batch before and the batch after the side batch");
        }
    }

    #[test]
    fn side_scopes_nest_and_close_with_the_outer_one() {
        let (fake, _spine, _slot, _log, mut rec) = side_rig(true);
        rec.side_scope_begin();
        rec.side_scope_begin();
        assert!(rec.graphics_for(DEPTH));
        let side_cb = rec.cmd();
        rec.side_scope_end().unwrap();
        assert!(fake.sides.lock().is_empty(), "the inner scope's end closes nothing");
        assert_eq!(rec.cmd(), side_cb);
        rec.side_scope_end().unwrap();
        assert_eq!(fake.sides.lock().len(), 1);
        // A scope with no depth or stencil work opens and queues nothing.
        rec.side_scope_begin();
        assert!(!rec.graphics_for(vk::ImageAspectFlags::COLOR));
        rec.side_scope_end().unwrap();
        assert_eq!(fake.sides.lock().len(), 1);
    }

    #[test]
    fn side_not_offered_leaves_the_named_refusal() {
        let (fake, _spine, _slot, _log, mut rec) = side_rig(false);
        rec.side_scope_begin();
        for aspect in [DEPTH, STENCIL, DEPTH | STENCIL] {
            assert!(!rec.graphics_for(aspect), "a device with no graphics family to send it to: the refusal stays");
        }
        rec.side_scope_end().unwrap();
        assert!(fake.sides.lock().is_empty());
    }

    #[test]
    fn side_a_graphics_queue_records_it_itself_and_opens_nothing() {
        let (fake, spine, _slot, log, _rec) = side_rig(true);
        let slot = 0;
        let host = Arc::new(SparseHost::new());
        let arena = Arc::new(LiveArena::new(host, Arc::new(OneWindow), spine.clone()));
        let leaf = Arc::new(RenderLeaf::new(Box::new(|_| {})));
        let mut rec = SpineRecorder::new(spine.clone(), slot, arena, Box::new(LogOps(log.clone(), fake.clone())), leaf);
        rec.side_scope_begin();
        for aspect in [DEPTH, STENCIL, DEPTH | STENCIL, vk::ImageAspectFlags::COLOR] {
            assert!(rec.graphics_for(aspect));
        }
        rec.side_scope_end().unwrap();
        assert!(fake.sides.lock().is_empty());
    }

    #[test]
    fn side_a_replay_style_recorder_answers_graphics_for_every_aspect() {
        // The trait's default (replay and every recorder that is not a live compute queue): `graphics_queue`, no scope, no side batch.
        struct Plain;
        impl Recorder for Plain {
            fn cmd(&mut self) -> vk::CommandBuffer { vk::CommandBuffer::null() }
            fn buffer_use(&mut self, _b: BufRef, _u: Use) {}
            fn image_use(&mut self, _i: vk::Image, _a: vk::ImageAspectFlags, _u: Use) {}
            fn cp_write(&mut self, _: BufRef, _: &[u32]) -> Result<(), &'static str> { unreachable!() }
            fn cp_copy(&mut self, _: BufRef, _: BufRef) -> Result<(), &'static str> { unreachable!() }
            fn cp_fill(&mut self, _: BufRef, _: u32) -> Result<(), &'static str> { unreachable!() }
            fn read_back(&mut self, _: BufRef, _: &mut [u8]) -> Result<(), &'static str> { unreachable!() }
        }
        let mut p = Plain;
        p.side_scope_begin();
        assert!(p.graphics_for(DEPTH) && p.graphics_for(STENCIL));
        assert_eq!(p.side_scope_end(), Ok(()));
        // The graphics-only work of the second pass (piece fixlive8b): the same default, and nothing opens.
        assert!(p.graphics_work_offered());
        assert!(p.graphics_work());
    }

    // ---- graphics-only work (clears, multisample depth copies, render passes) of a compute queue: piece fixlive8b ----

    #[test]
    fn side2_graphics_work_opens_one_side_batch_inside_a_scope_for_every_kind_of_work() {
        let (fake, spine, slot, log, mut rec) = side_rig(true);
        assert!(rec.graphics_work_offered(), "a made-up device report that offers side batches");
        // Outside a scope the answer stays the queue's own: no batch opens.
        assert!(!rec.graphics_work());
        assert!(fake.sides.lock().is_empty());
        let first = rec.cmd();
        // Two producers (a clear, then a pass) in one scope share one side batch; the colour work between them goes into it too.
        let outcome = crate::gpu::native_frame::issue::seam::graphics_scoped(&mut rec, |rec| {
            assert!(rec.graphics_work());
            let image = vk::Image::from_raw(0x7300);
            rec.image_use(image, DEPTH, Use::TransferDst);
            let cb = rec.cmd();
            assert_ne!(cb, first, "the commands go into the side batch's command buffer");
            assert!(rec.graphics_work(), "a second producer of the scope joins it");
            rec.image_use(vk::Image::from_raw(0x7301), vk::ImageAspectFlags::COLOR, Use::Color);
            assert_eq!(rec.cmd(), cb);
            Ok(cb)
        });
        let cb = outcome.unwrap();
        let sides = fake.sides.lock().clone();
        assert_eq!(sides.len(), 1, "one batch split for the whole scope");
        assert_eq!(sides[0], (slot, 1, 1, cb.as_raw()));
        let on_side = log.lock().iter().filter(|(c, _)| *c == cb.as_raw()).count();
        assert!(on_side > 0);
        let next = rec.cmd();
        assert_ne!(next, cb);
        spine.flush(slot).unwrap();
        let submits: Vec<u64> = fake.submits.lock().iter().filter(|s| s.0 == slot).map(|s| s.1).collect();
        assert_eq!(submits, [1, 2], "the batch before and the batch after the side batch");
    }

    #[test]
    fn side2_a_scope_with_no_graphics_work_changes_nothing() {
        let (fake, spine, slot, _log, mut rec) = side_rig(true);
        let first = rec.cmd();
        // A scope whose work is a colour copy or nothing at all: no batch closes early, nothing is queued.
        let r = crate::gpu::native_frame::issue::seam::graphics_scoped(&mut rec, |rec| {
            rec.image_use(vk::Image::from_raw(0x7310), vk::ImageAspectFlags::COLOR, Use::TransferDst);
            Ok(rec.cmd())
        });
        assert_eq!(r.unwrap(), first, "still the batch the work began in");
        let r: Result<(), &'static str> = crate::gpu::native_frame::issue::seam::graphics_scoped(&mut rec, |_| Err("refused_before_recording"));
        assert_eq!(r, Err("refused_before_recording"), "the work's refusal comes back unchanged");
        assert!(fake.sides.lock().is_empty());
        spine.flush(slot).unwrap();
        let submits: Vec<u64> = fake.submits.lock().iter().filter(|s| s.0 == slot).map(|s| s.1).collect();
        assert_eq!(submits, [1]);
    }

    #[test]
    fn side2_graphics_work_where_the_device_offers_no_side_batch_keeps_the_refusal() {
        let (fake, _spine, _slot, _log, mut rec) = side_rig(false);
        assert!(!rec.graphics_work_offered(), "a made-up device report whose main family lacks GRAPHICS: the named refusal stays");
        rec.side_scope_begin();
        assert!(!rec.graphics_work());
        rec.side_scope_end().unwrap();
        assert!(fake.sides.lock().is_empty());
    }

    #[test]
    fn side2_a_graphics_queue_records_graphics_work_itself() {
        let (fake, spine, _slot, log, _rec) = side_rig(true);
        let host = Arc::new(SparseHost::new());
        let arena = Arc::new(LiveArena::new(host, Arc::new(OneWindow), spine.clone()));
        let leaf = Arc::new(RenderLeaf::new(Box::new(|_| {})));
        let mut rec = SpineRecorder::new(spine.clone(), 0, arena, Box::new(LogOps(log.clone(), fake.clone())), leaf);
        assert!(rec.graphics_work_offered() && rec.graphics_work());
        rec.side_scope_begin();
        assert!(rec.graphics_work());
        rec.side_scope_end().unwrap();
        assert!(fake.sides.lock().is_empty());
    }
}
