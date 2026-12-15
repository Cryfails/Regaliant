//! The CPU-side effects the game depends on, and the host they run against.
//!
//! Copied from `gpu/cp.rs` (`write_data`, `copy_data`, `dma_data`, `release_mem`, `wait`,
//! `private`'s flip) and stripped: no deferred effects (`effect`), promises, label history, fence
//! flags, held stretches, executor syncs or copy-cache invalidation. No GPU work runs in step 1, so
//! a label is written the moment its packet is reached.
//!
//! `Host` is the reader's whole contact with the process: guest memory, the clock, the end-of-pipe
//! interrupt, the video-out flip queue. `LiveHost` is the real one; `SparseHost` is a memory of
//! pages for the offline trace replay and the tests (no game).

#[path = "effects_dma.rs"]
mod dma_stream;
pub use dma_ranges::Insert as DmaInsert;
pub(super) use dma_stream::{DMA_DATA_SAS_IGNORED_WITH_SRC_SEL_L2, what_if_dma_form};
#[cfg(test)]
pub(super) use dma_stream::{dma_source_encoding_proof, dma_source_seal_fixtures};
#[cfg(test)]
#[path = "effects_dma_tests.rs"]
mod dma_stream_tests;
#[cfg(test)]
#[path = "effects_clear_regs_tests.rs"]
mod clear_regs_tests;

use super::reader::{Flow, Reader};
use super::regs::{CTX_BASE, Regs, SH_BASE, SH_DWORDS, UC_BASE, UC_DWORDS};
use super::submit::{Effect, Stop, WaitEnd, WaitReq};
use super::name;
use super::savefmt::DataBase;
#[path = "dma_ranges.rs"]
pub(super) mod dma_ranges;
use dma_ranges::DmaRanges;
use dma_stream::wait_compare_outcome;

/// The most disjoint copy ranges the label book keeps (the tests fill past it).
#[cfg(test)]
pub(super) fn dma_ranges_max() -> usize {
    dma_ranges::MAX_RANGES
}
use crate::hle::libs::agc_cmd::op;
use parking_lot::Mutex;
use rdna::seal::{Evaluation, EvaluationPolicy, Off, RowKey};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// What a flip packet named, as the video-out port resolved it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlipInfo {
    pub display_ordinal: u64,
    pub address: u64,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub pixel_format: u64,
}

/// The flip queue is full (video-out's own error).
pub const ERR_FLIP_QUEUE_FULL: i32 = crate::hle::libs::videoout::ERR_FLIP_QUEUE_FULL;

/// `dwords` dwords of guest memory read in place (a pointer, no host call per dword). Reads are unaligned and
/// volatile, as `LiveHost::rd32` is: the memory may change under the reader. The host that gave the view keeps the
/// memory in place for as long as the reader walks it.
#[derive(Clone, Copy)]
pub struct Words {
    ptr: *const u8,
    dwords: usize,
}

impl Words {
    /// A view of `dwords` dwords at `ptr`. The caller guarantees the whole range is readable.
    pub fn new(ptr: *const u8, dwords: usize) -> Words {
        Words { ptr, dwords }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.dwords
    }

    /// Dword `i` (panics past the end).
    #[inline]
    pub fn get(&self, i: usize) -> u32 {
        assert!(i < self.dwords, "Words::get({i}) past {}", self.dwords);
        u32::from_ne_bytes(unsafe { std::ptr::read_volatile(self.ptr.add(4 * i) as *const [u8; 4]) })
    }

    /// The dwords copied out.
    pub fn to_vec(&self) -> Vec<u32> {
        (0..self.dwords).map(|i| self.get(i)).collect()
    }
}

pub trait Host: Send + Sync {
    /// Recorded replay only. Set and restored around the packet body, including nested IBs.
    fn replay_cp_packet(&self, _packet: Option<(super::compute::At, u32, bool)>) {}
    /// Holds the CPU-mirror version consulted by a scalarized replay copy.
    fn replay_cp_source(&self, _base: u64, _len: u64) {}

    /// The address range is inside the guest's address space.
    fn valid(&self, a: u64, len: u64) -> bool;
    /// `dwords` dwords at `a` as one view, or None when this host cannot give the whole range in place (the caller
    /// then reads dword by dword, which names any hole). No readability check beyond the range being inside the
    /// guest space: a caller that needs one (a register pair table) calls `mapped` first, once for the table.
    fn view(&self, _a: u64, _dwords: u64) -> Option<Words> {
        None
    }
    /// The range is mapped and readable.
    fn mapped(&self, a: u64, len: u64) -> bool;
    /// See `Arena::pointer_extent`: the reach of an unproven pointer from the game's own map table. The default (a host with no
    /// map table): `global_extent_no_map_table`.
    fn pointer_extent(&self, _base: u64, _write: bool) -> Result<u64, &'static str> {
        Err(super::ptrext::name::GLOBAL_EXTENT_NO_MAP_TABLE)
    }
    /// Whether a reader can get this range from the CPU view. Replay records a named hole on refusal.
    fn check_read(&self, _a: u64, _len: u64, _hole: &'static str) -> bool {
        true
    }
    /// An actual CPU specimen for an unwalked packet, without adding a
    /// canonical read or hole. Only the replay host supplies saved bytes.
    fn what_if_command_word(&self, _addr: u64) -> Result<(u32, bool), &'static str> {
        Err("command_word_source_unavailable")
    }
    fn rd32(&self, a: u64) -> u32;
    fn rd64(&self, a: u64) -> u64;
    fn wr32(&self, a: u64, v: u32);
    fn wr64(&self, a: u64, v: u64);
    /// The game's DB_DEPTH_CLEAR and DB_STENCIL_CLEAR as the command processor holds them for the packet whose `fill32` follows at once
    /// (`ClearRegs::of` of the executor's register file; None when the game wrote no DB_DEPTH_CLEAR). Told just before each `fill32` of a
    /// DMA fill, so a host that records the fill's metadata (`QueueHost`) keeps them with it. A host that keeps no fills drops them.
    fn note_clear_regs(&self, _regs: Option<super::metaclear::ClearRegs>) {}
    fn fill32(&self, a: u64, v: u32, dwords: u64) {
        for i in 0..dwords {
            self.wr32(a + 4 * i, v);
        }
    }
    /// Copies bytes as memmove does.
    fn copy(&self, dst: u64, src: u64, bytes: u64);
    /// The CP executor's CPU effect has just written guest `[a, a + bytes)` as a bulk run (the data words of a WRITE_DATA of
    /// more than two dwords or with no increment, a DMA_DATA copy by dword). The host that holds the live memory tells
    /// the held-copy table (`copyfresh`), after the write, at its real writer. Default: nothing (a host with no live
    /// consumers). `copy` and `fill32` of a live host note their own range; this is for the writes that go dword by dword.
    fn note_cpu_write(&self, _a: u64, _bytes: u64) {}
    /// The CP executor's CPU effect has just written a label-class word at guest `[a, a + bytes)` (a one-dword or 64-bit
    /// WRITE_DATA, a COPY_DATA immediate, a constant-destination or one-dword DMA_DATA, the data or the timestamp of a RELEASE_MEM:
    /// fence words). Told after the write, at the real writer, like `note_cpu_write`, but asked cheaply: the table makes an event only
    /// when a held copy covers the word's granule (`Freshness::invalidate_label`). Default: nothing (a host with no live consumers).
    fn note_cpu_label(&self, _a: u64, _bytes: u64) {}
    /// Whether the value this host holds at `a..a+len` is not the word's value when the commands that read it run: the
    /// CPU wrote the word's page during the frame (the save's `cpuw` pages; a wait reads the frame-start block, never a
    /// version of the page) and no write of the walk covers the word since. The frame-start bytes are then the ones before the CPU's write (a label
    /// the CPU resets before the GPU signals it), so a wait does not pass on them. The default (the running process: its
    /// memory is the CPU's own) is false.
    fn frame_start_stale(&self, _a: u64, _len: u64) -> bool {
        false
    }
    /// The GPU clock (100 MHz, 10 ns ticks; the unit source is best evidence, not proof: Linux amdgpu puts the Navi+ system and GPU clocks on the RLC
    /// reference clock, `gamestamp`). The game's own stamps are measured by the device (`stamp`), not by this counter.
    fn clock(&self) -> u64;
    fn shutting_down(&self) -> bool;
    /// An end-of-pipe interrupt: wakes the title's event queues.
    fn eop(&self, ctx: u32);
    /// A flip packet reached: queued at the video-out port, shown at its next flip time.
    fn flip(&self, handle: i32, index: i32, arg: i64) -> Result<FlipInfo, i32>;
    /// A flip packet reached with GPU work of its queue not yet done: queued at the port at once (it holds its buffer and counts towards the
    /// queue limit) but not shown or reported to the title until `commit_flip(ticket)`. Ok(info, Some(ticket)); a host with no such state queues it
    /// ready at once (`flip`) and returns no ticket.
    fn flip_reserved(&self, handle: i32, index: i32, arg: i64) -> Result<(FlipInfo, Option<u64>), i32> {
        self.flip(handle, index, arg).map(|info| (info, None))
    }
    /// The GPU work before a reserved flip is done: the flip may be shown.
    fn commit_flip(&self, _ticket: u64) {}
    /// The display buffer `index` names, as the video-out port holds it now (before the flip is queued): what a live engine copies at the
    /// flip. None: the port knows no such buffer (or this host has none).
    fn display(&self, _index: i32) -> Option<FlipInfo> {
        None
    }
    /// Whether the display buffer is scanned out or queued.
    fn display_busy(&self, handle: i32, index: i32) -> bool;
    /// The process's flip count after this flip. (The reader no longer calls it: the sink is given the flip's own receipt ordinal,
    /// `FlipInfo::display_ordinal`, and `LiveHost` leaves `gpu::FRAMES` to the video-out port's vblank thread.)
    fn note_flip(&self) -> u64;
    /// Called between polls of a wait; `spins` counts the polls so far.
    fn pause(&self, spins: u32);
    /// How long a wait polls before it is refused by name.
    fn wait_budget(&self) -> Duration;
    /// A WAIT_REG_MEM packet at `at` on the label `label` for `reference` was reached (`met`: its comparison holds). The
    /// saved-frame tool counts the packets' executions and finds the release the CPU's takes know for the wait that does not pass.
    fn wait_packet(&self, _at: u64, _label: u64, _reference: u64, _met: bool) {}

    // The frame-start facts of a saved frame (refusal-only). The running game has no such facts, so every answer below defaults to None or
    // false and `LiveHost` keeps the defaults. A no-game run's host (`lr::host::ReplayHost`) answers them from the save's frame-start
    // lists. A fact can only make a reader name a refusal; no value enters through it.
    /// The first save hole (`meta.txt` kind) that overlaps the range: the bytes there are not the frame-start contents the game had.
    /// See `Arena::save_hole`.
    fn save_hole(&self, _r: super::compute::GuestRange) -> Option<&str> {
        None
    }
    /// The first save hole of a surface kind (not a 64 KiB block kind) named exactly at `base`. See `Arena::save_hole_at`.
    fn save_hole_at(&self, _base: u64) -> Option<&str> {
        None
    }
    /// The first save hole that overlaps the range and is not of kind `kind`. See `Arena::save_hole_besides`.
    fn save_hole_besides(&self, _r: super::compute::GuestRange, _kind: &str) -> Option<&str> {
        None
    }
    /// The lowest base at or above `base` of a save hole that names GPU-image memory. See `Arena::gpu_image_from`.
    fn gpu_image_from(&self, _base: u64) -> Option<u64> {
        None
    }
    /// Whether the save names any byte of the range non-resident (inside a partially-resident-texture aperture, not mapped). See
    /// `Arena::non_resident`.
    fn non_resident(&self, _r: super::compute::GuestRange) -> bool {
        false
    }
    /// The parts of the range the save names non-resident, cut to it, sorted. See `Arena::non_resident_spans`; the default is found from
    /// `non_resident` by halving.
    fn non_resident_spans(&self, r: super::compute::GuestRange) -> Vec<(u64, u64)> {
        super::issue::arena::non_resident_spans_by(r, &|x| self.non_resident(x))
    }

    // What the engine's own work wrote (a no-game run's carry between saved frames). The running game ignores all of it (the defaults
    // are empty, `LiveHost` keeps them): one empty call per noted range. A no-game run's host (`lr::host::ReplayHost`) keeps the ranges
    // only while a later frame follows, to name the pages the player must not write.
    /// The engine tells the game side a guest range `[start, end)` its recorded work writes or was booked to write (a refused or skipped
    /// command's would-write range, an image's memory). Used only to name pages: no value enters through it.
    fn device_wrote(&self, _start: u64, _end: u64) {}
    /// The engine raised a write of unknown extent (a command that may have written anywhere): every page may have been written.
    fn device_wrote_unknown(&self) {}
    /// Whether this host keeps what `device_wrote` tells it right now. The engine resolves a recorded surface write to its guest range
    /// only when this is true (one image-store take per command that wrote a surface), so the game's own host (false) pays one call.
    fn device_writes_wanted(&self) -> bool {
        false
    }
    /// Whether any byte of the range lies inside a partially-resident-texture aperture (memory the game may unmap later). See `Arena::prt_region`.
    fn prt_region(&self, _r: super::compute::GuestRange) -> bool {
        false
    }
    /// Whether the residency of a sparse image follows the kernel's map change log (`images/sparse/feed`): the game's own map and unmap calls, live.
    /// A no-game run's residency is the save's frame-start state and never moves with the log (its own mapping at load is no game call).
    fn sparse_follows_map_log(&self) -> bool {
        true
    }
    /// The save's `mapchg` ranges of the frame (generation, start, end): changes the title made between the hold and the frame's end, given as ranges
    /// only. A sparse image keeps its frame-start residency and the units they meet are counted (`prt_replay_map_change`). The game's host has none.
    fn replay_map_changes(&self) -> &[(u64, u64, u64)] {
        &[]
    }
}

/// What `LiveCp::stream_words` put in the stream.
#[derive(Debug, Default)]
pub struct StreamWords {
    /// Leading words recorded in the stream (they complete with `batch`).
    pub recorded: usize,
    pub batch: Option<u64>,
    /// Why the words after `recorded` were not recorded.
    pub refused: Option<&'static str>,
}

/// M3 (live consumers, `live.rs`): one queue's CP operations that go in its command stream, so that they keep their place
/// among the GPU work recorded around them (a dispatch's result reaches the words a later copy reads, a label behind the
/// work it follows). Held by a reader with live consumers only; every other reader runs its CP operations on the CPU.
///
/// Each operation carries the `At` of the packet that made it (the same place a draw or dispatch of the queue carries), so the version it
/// publishes is ordered against every command and CP operation of the queue by the queue's own packet order.
pub trait LiveCp: Send + Sync {
    /// Whether the queue holds recorded GPU work that is not done. A CP operation behind none is run on the CPU as before.
    fn recording(&self) -> bool;
    /// WRITE_DATA (or a COPY_DATA of a CPU value) words put in the stream: the stream, at the words' place among the GPU work,
    /// is their ONE writer, into the game's memory imported in place (the game's CPU sees them when the work is done, as on
    /// a PC engine). The queue's effect list holds only their book (history, waits, CPU reads) and writes nothing. Until the
    /// batch is done the arena answers them from its overlay. `recorded` leading words went in the stream; the rest were not
    /// (`refused`: named, the range is on the book): the caller gives those a CPU effect (words the GPU does not write).
    fn stream_words(&self, at: super::compute::At, words: &[(u64, u32)], label: Option<(u64, u64, bool)>) -> Result<StreamWords, Stop>;
    /// Words deferred as a CPU effect that made `batch`: the arena answers them from its overlay until the batch is done.
    /// `stream`: the words are also written in the stream at their place, for the GPU work recorded after them (a word a
    /// pending CPU effect of the queue also writes: the CPU effect, in order after that one, is the final writer). Err: the
    /// stream does not hold them (named; the range is on the book).
    fn cpu_words(&self, at: super::compute::At, words: &[(u64, u32)], batch: u64, stream: bool) -> Result<(), &'static str>;
    /// A copy of guest memory in the stream (COPY_DATA, DMA_DATA). Err: not recorded (named; the destination is on the book).
    fn copy(&self, at: super::compute::At, dst: u64, src: u64, bytes: u64) -> Result<(), &'static str>;
    /// A fill of guest memory with `value` in the stream (DMA_DATA). Err: not recorded (named).
    fn fill(&self, at: super::compute::At, dst: u64, value: u32, bytes: u64) -> Result<(), &'static str>;
    /// [`LiveCp::fill`] with the game's DB_DEPTH_CLEAR and DB_STENCIL_CLEAR as the command processor held them for this DMA packet
    /// (`ClearRegs::of` of the executor's register file), for the metadata fill the image store records with the fill. A live queue that
    /// records the fill passes them on; by default they are dropped.
    fn fill_with(&self, at: super::compute::At, dst: u64, value: u32, bytes: u64, regs: Option<super::metaclear::ClearRegs>) -> Result<(), &'static str> {
        let _ = regs;
        self.fill(at, dst, value, bytes)
    }
    /// A game GPU stamp in the stream at this place (`gamestamp`): a device timestamp after all earlier work (`top` false: RELEASE_MEM
    /// data_sel 3 and 4) or when the command processor reaches it (`top` true: COPY_DATA source 9 and 10). The booking for `Effect::Stamp`, or the
    /// refusal (named; the word is not written). None by default: no device stream measures it.
    fn stamp(&self, _top: bool) -> Result<u64, &'static str> {
        Err(super::gamestamp::name::NOT_MEASURED)
    }
    /// The queue's FLIP packet is about to close its batch (L4): the display buffer `info` names is copied into the present ring in this
    /// batch. The ticket names the image the sink's present shows; None: no picture of this flip (named and counted by the live present).
    fn before_flip(&self, _info: &FlipInfo) -> Option<super::livepresent::Ticket> {
        None
    }
    fn before_flip_at(&self, info: &FlipInfo, _at: super::compute::At) -> Option<super::livepresent::Ticket> {
        self.before_flip(info)
    }
    /// The queue's FLIP packet was reached (its batch is closed and submitted).
    fn flip(&self) {}
    /// A title submission is about to be walked: the game's own map and unmap calls since the last one reach the sparse images the engine made
    /// (`images/sparse/feed`), at the first submission the reader takes after them. Two atomic loads when nothing moved.
    fn before_submission(&self) {}
    /// A title submission was walked: the holes the live consumers named since the last one are the reader's refusals by name.
    fn end_submission(&self, _skips: &mut super::Skips) {}
}

/// Addresses some reader queue has written (labels): tells a timed-out wait on a word another
/// queue wrote (`wait_timeout`) from one nothing in the reader ever wrote (`wait_word_no_writer`).
#[derive(Default)]
pub struct LabelBook {
    written: Mutex<HashSet<u64>>,
    /// The ranges a DMA_DATA or COPY_DATA wrote: their destinations are not entered in `written` (no label history book of them is kept).
    block_written: Mutex<DmaRanges>,
}

impl LabelBook {
    pub fn note(&self, a: u64) {
        let key = a & !7;
        let mut g = self.written.lock();
        if !g.contains(&key) {
            g.insert(key);
        }
    }

    /// A DMA_DATA or COPY_DATA writes `[dst, dst + len)` at walk time (one interval insert).
    pub fn note_block_write(&self, dst: u64, len: u64) -> DmaInsert {
        self.block_written.lock().insert(dst, len)
    }

    pub(super) fn note_block_write_with(
        &self, dst: u64, len: u64, evaluation: &mut rdna::seal::Evaluation<'_, rdna::seal::On>,
    ) -> DmaInsert {
        self.block_written.lock().insert_with(dst, len, evaluation)
    }

    /// Whether a DMA_DATA or COPY_DATA may have written a byte of `[a, a + len)`: a word no entry names may be one of theirs.
    pub fn block_written(&self, a: u64, len: u64) -> bool {
        self.block_written.lock().covers(a, len)
    }

    pub fn known(&self, a: u64) -> bool {
        self.written.lock().contains(&(a & !7))
    }
}

// ---------------------------------------------------------------------------------------------
// The live host: the running process
// ---------------------------------------------------------------------------------------------

pub struct LiveHost {
    budget: Duration,
    /// The held-copy table the CP executor's bulk CPU writes are events of (`copyfresh::global()`).
    fresh: &'static super::copyfresh::Freshness,
}

impl LiveHost {
    pub fn new() -> LiveHost {
        // DS_NATIVE_FRAME_WAIT_MS: how long a wait polls before it is refused by name (default 2000).
        let ms = std::env::var("DS_NATIVE_FRAME_WAIT_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(2000);
        LiveHost { budget: Duration::from_millis(ms), fresh: super::copyfresh::global() }
    }

    /// A live host whose CP effect writes are events of `table` (the tests' own table, so that the process's is not shared).
    #[cfg(test)]
    pub(super) fn with_table(table: &'static super::copyfresh::Freshness) -> LiveHost {
        LiveHost { budget: Duration::from_millis(2000), fresh: table }
    }
}

impl Default for LiveHost {
    fn default() -> Self {
        Self::new()
    }
}

impl Host for LiveHost {
    fn valid(&self, a: u64, len: u64) -> bool {
        a >= crate::mem::GUEST_BASE && a.checked_add(len).is_some_and(|e| e <= crate::mem::GUEST_END)
    }

    fn view(&self, a: u64, dwords: u64) -> Option<Words> {
        let bytes = dwords.checked_mul(4)?;
        (dwords > 0 && self.valid(a, bytes)).then(|| Words::new(a as *const u8, dwords as usize))
    }

    fn mapped(&self, a: u64, len: u64) -> bool {
        self.valid(a, len) && crate::mem::readable(a, len)
    }

    /// The kernel's live table (`ptrext::live_map_extent`, a per-thread copy kept while `MAP_GEN` stays).
    fn pointer_extent(&self, base: u64, write: bool) -> Result<u64, &'static str> {
        super::ptrext::live_map_extent(base, write)
    }

    fn rd32(&self, a: u64) -> u32 {
        // (Unaligned too: register-pair tables may sit at any address.)
        u32::from_ne_bytes(unsafe { std::ptr::read_volatile(a as *const [u8; 4]) })
    }

    fn rd64(&self, a: u64) -> u64 {
        u64::from_ne_bytes(unsafe { std::ptr::read_volatile(a as *const [u8; 8]) })
    }

    fn wr32(&self, a: u64, v: u32) {
        unsafe { std::ptr::write_volatile(a as *mut [u8; 4], v.to_ne_bytes()) }
    }

    fn wr64(&self, a: u64, v: u64) {
        unsafe { std::ptr::write_volatile(a as *mut [u8; 8], v.to_ne_bytes()) }
    }

    fn fill32(&self, a: u64, v: u32, dwords: u64) {
        for i in 0..dwords {
            unsafe { std::ptr::write_volatile((a + 4 * i) as *mut [u8; 4], v.to_ne_bytes()) }
        }
        // One event for the whole fill, after it. A fill of one dword is the DMA_DATA dword class: a label by the packet's
        // purpose, asked of the table cheaply (`note_cpu_label`), never an event per word.
        if dwords > 1 {
            self.note_cpu_write(a, 4 * dwords);
        } else if dwords == 1 {
            self.note_cpu_label(a, 4);
        }
    }

    fn copy(&self, dst: u64, src: u64, bytes: u64) {
        unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, bytes as usize) }
        self.note_cpu_write(dst, bytes);
    }

    fn note_cpu_write(&self, a: u64, bytes: u64) {
        // (`invalidate` ignores an empty range.) The port's own CPU effect wrote these bytes: copies held over them are stale.
        self.fresh.invalidate(a, bytes, super::copyfresh::Event::PortWrite);
    }

    fn note_cpu_label(&self, a: u64, bytes: u64) {
        // A fence word: an event only over a granule some held copy covers (a lock and a lookup otherwise, no event).
        self.fresh.invalidate_label(a, bytes, super::copyfresh::Event::PortWrite);
    }

    fn clock(&self) -> u64 {
        static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        let s = START.get_or_init(Instant::now);
        (s.elapsed().as_nanos() / 10) as u64
    }

    fn shutting_down(&self) -> bool {
        crate::gpu::shutting_down()
    }

    fn eop(&self, ctx: u32) {
        crate::hle::libs::agcdriver::raise_eop(ctx);
    }

    fn flip(&self, handle: i32, index: i32, arg: i64) -> Result<FlipInfo, i32> {
        let receipt = crate::hle::libs::videoout::submit_flip_receipt(handle, index, arg)?;
        let mut info = FlipInfo { display_ordinal: receipt.display_ordinal, ..Default::default() };
        if let Some((b, a)) = crate::hle::libs::videoout::display_buffer(index) {
            info.address = b.addr;
            info.width = a.width;
            info.height = a.height;
            info.pitch = a.pitch;
            info.pixel_format = a.pixel_format;
        }
        Ok(info)
    }

    fn flip_reserved(&self, handle: i32, index: i32, arg: i64) -> Result<(FlipInfo, Option<u64>), i32> {
        let receipt = crate::hle::libs::videoout::reserve_flip_receipt(handle, index, arg)?;
        let mut info = FlipInfo { display_ordinal: receipt.display_ordinal, ..Default::default() };
        if let Some((b, a)) = crate::hle::libs::videoout::display_buffer(index) {
            info.address = b.addr;
            info.width = a.width;
            info.height = a.height;
            info.pitch = a.pitch;
            info.pixel_format = a.pixel_format;
        }
        Ok((info, receipt.ticket))
    }

    fn commit_flip(&self, ticket: u64) {
        crate::hle::libs::videoout::commit_flip(ticket);
    }

    fn display(&self, index: i32) -> Option<FlipInfo> {
        let (b, a) = crate::hle::libs::videoout::display_buffer(index)?;
        Some(FlipInfo { display_ordinal: 0, address: b.addr, width: a.width, height: a.height, pitch: a.pitch, pixel_format: a.pixel_format })
    }

    fn display_busy(&self, handle: i32, index: i32) -> bool {
        crate::hle::libs::videoout::buffer_busy(handle, index)
    }

    fn note_flip(&self) -> u64 {
        // (Reads the count the vblank thread stores when a flip is shown; it no longer adds to it: two writers raced on `FRAMES`.)
        crate::gpu::FRAMES.load(Ordering::Relaxed)
    }

    fn pause(&self, spins: u32) {
        if spins < 200 {
            std::hint::spin_loop();
        } else if spins < 400 {
            std::thread::yield_now();
        } else {
            crate::thread::short_sleep(Duration::from_micros(100));
        }
    }

    fn wait_budget(&self) -> Duration {
        self.budget
    }

    // The game's own map: a texture's pages that are unmapped inside a PRT aperture the title set are non-resident (the sparse residency of
    // `images/sparse`; the save tool records the same spans, `save.rs` `unresolved`). No aperture set: false and no lock.
    fn non_resident(&self, r: super::compute::GuestRange) -> bool {
        !self.non_resident_spans(r).is_empty()
    }

    fn non_resident_spans(&self, r: super::compute::GuestRange) -> Vec<(u64, u64)> {
        super::images::sparse::feed::live_non_resident_spans(r, &crate::hle::kernel::ps5::prt_apertures(), &crate::mem::unmapped_runs)
    }

    // The range meets an aperture the title set: the game can unmap it later (one lock of the three-entry table, no walk of the mappings).
    fn prt_region(&self, r: super::compute::GuestRange) -> bool {
        super::images::sparse::feed::in_prt_aperture(r, &crate::hle::kernel::ps5::prt_apertures())
    }
}

// ---------------------------------------------------------------------------------------------
// The sparse host: pages of memory, for the offline replay and the tests
// ---------------------------------------------------------------------------------------------

/// A sparse guest memory (4 KiB pages, zero until written) with the rest of `Host` stubbed: the
/// clock counts, flips are accepted and numbered, interrupts are counted. Every address is valid
/// and mapped.
pub struct SparseHost {
    pages: Mutex<HashMap<u64, Box<[u8; 4096]>>>,
    pub flips: AtomicU64,
    pub eops: AtomicU64,
    pub last_eop_ctx: AtomicU64,
    clock: AtomicU64,
    budget: Mutex<Duration>,
    /// Flip results to give before accepting (tests): the video-out error.
    flip_errors: Mutex<Vec<i32>>,
    /// Flips accepted, in order: (handle, index, arg).
    pub flip_log: Mutex<Vec<(i32, i32, i64)>>,
    /// Receipt ordinals to give the next accepted flips, in order (tests of the sink's flip identity: a foreign enqueue makes a gap); with none
    /// left the host counts its own flips from 1.
    pub ordinals: Mutex<std::collections::VecDeque<u64>>,
    /// Display buffers busy (tests of the safe-for-rendering wait): polls left before free.
    busy_polls: Mutex<HashMap<(i32, i32), u32>>,
    /// Ends of the valid and the mapped address ranges (tests of the stream refusals).
    valid_end: AtomicU64,
    mapped_end: AtomicU64,
    /// Words whose frame-start value is stale (tests of `Host::frame_start_stale`): a write of the walk clears one.
    stale: Mutex<Vec<u64>>,
    /// Tests of flip readiness: with `reserve_flips` set `flip_reserved` hands out tickets (counting from 1) and logs them in `reserved`; the
    /// tickets `commit_flip` was called with are logged in `committed`.
    reserve_flips: std::sync::atomic::AtomicBool,
    pub reserved: Mutex<Vec<u64>>,
    pub committed: Mutex<Vec<u64>>,
    /// Tests of what the engine tells the game side (`Host::device_wrote`): None (the default) wants and keeps nothing, as `LiveHost` does;
    /// Some keeps every told range, in order, and counts the writes of unknown extent.
    told: Mutex<Option<(Vec<(u64, u64)>, u32)>>,
    /// Tests of what the executor tells a host before a DMA fill (`Host::note_clear_regs`): None (the default) keeps nothing; Some keeps each
    /// told value, in order (one per `fill32`, `None` for a packet that held no DB_DEPTH_CLEAR).
    clear_told: Mutex<Option<Vec<Option<super::metaclear::ClearRegs>>>>,
}

impl Default for SparseHost {
    fn default() -> Self {
        SparseHost {
            pages: Mutex::new(HashMap::new()),
            flips: AtomicU64::new(0),
            eops: AtomicU64::new(0),
            last_eop_ctx: AtomicU64::new(0),
            clock: AtomicU64::new(0),
            budget: Mutex::new(Duration::ZERO),
            flip_errors: Mutex::new(Vec::new()),
            flip_log: Mutex::new(Vec::new()),
            ordinals: Mutex::new(std::collections::VecDeque::new()),
            busy_polls: Mutex::new(HashMap::new()),
            valid_end: AtomicU64::new(u64::MAX),
            mapped_end: AtomicU64::new(u64::MAX),
            stale: Mutex::new(Vec::new()),
            reserve_flips: std::sync::atomic::AtomicBool::new(false),
            reserved: Mutex::new(Vec::new()),
            committed: Mutex::new(Vec::new()),
            told: Mutex::new(None),
            clear_told: Mutex::new(None),
        }
    }
}

impl SparseHost {
    /// Keeps (true) or drops and stops wanting (false) what the engine tells the host its work wrote (tests).
    pub fn keep_told(&self, on: bool) {
        *self.told.lock() = on.then(|| (Vec::new(), 0));
    }

    /// Keeps (true) or drops (false) the clear registers the executor tells before each DMA fill (tests).
    pub fn keep_clear_regs(&self, on: bool) {
        *self.clear_told.lock() = on.then(Vec::new);
    }

    /// The clear registers told since the last take (tests), one per DMA fill; emptied.
    pub fn take_clear_regs(&self) -> Vec<Option<super::metaclear::ClearRegs>> {
        self.clear_told.lock().as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// The ranges and the count of unknown writes told since the last take (tests); emptied.
    pub fn take_told(&self) -> (Vec<(u64, u64)>, u32) {
        self.told.lock().as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// The word at `a` holds a value from before a CPU write of the frame (tests): waits do not pass on it until a write.
    pub fn mark_stale(&self, a: u64) {
        self.stale.lock().push(a & !3);
    }

    pub fn new() -> SparseHost {
        Self::default()
    }

    /// Puts dwords at `a` (as the guest's CPU would).
    pub fn put(&self, a: u64, words: &[u32]) {
        for (i, w) in words.iter().enumerate() {
            self.wr32(a + 4 * i as u64, *w);
        }
    }

    pub fn get(&self, a: u64) -> u32 {
        self.rd32(a)
    }

    /// Addresses at or past `valid_end` are outside the guest's space, those at or past `mapped_end` unmapped.
    pub fn set_limits(&self, valid_end: u64, mapped_end: u64) {
        self.valid_end.store(valid_end, Ordering::Relaxed);
        self.mapped_end.store(mapped_end, Ordering::Relaxed);
    }

    pub fn set_wait_budget(&self, d: Duration) {
        *self.budget.lock() = d;
    }

    /// `flip_reserved` gives tickets from now on (a host with a video-out port that can hold a flip back).
    pub fn set_reserve_flips(&self, on: bool) {
        self.reserve_flips.store(on, Ordering::Relaxed);
    }

    /// The next flips fail with these errors, in order, before one is accepted.
    pub fn fail_flips(&self, errors: &[i32]) {
        *self.flip_errors.lock() = errors.iter().rev().copied().collect();
    }

    /// The display buffer reports busy for `polls` checks.
    pub fn set_display_busy(&self, handle: i32, index: i32, polls: u32) {
        self.busy_polls.lock().insert((handle, index), polls);
    }

    fn byte(&self, a: u64) -> u8 {
        let g = self.pages.lock();
        g.get(&(a >> 12)).map_or(0, |p| p[(a & 0xFFF) as usize])
    }

    fn set_byte(&self, a: u64, v: u8) {
        let mut g = self.pages.lock();
        g.entry(a >> 12).or_insert_with(|| Box::new([0; 4096]))[(a & 0xFFF) as usize] = v;
    }
}

impl Host for SparseHost {
    fn note_clear_regs(&self, regs: Option<super::metaclear::ClearRegs>) {
        if let Some(told) = self.clear_told.lock().as_mut() {
            told.push(regs);
        }
    }

    fn device_wrote(&self, start: u64, end: u64) {
        if let Some((v, _)) = self.told.lock().as_mut() {
            v.push((start, end));
        }
    }

    fn device_wrote_unknown(&self) {
        if let Some((_, n)) = self.told.lock().as_mut() {
            *n += 1;
        }
    }

    fn device_writes_wanted(&self) -> bool {
        self.told.lock().is_some()
    }

    fn valid(&self, a: u64, len: u64) -> bool {
        a.checked_add(len).is_some_and(|e| e <= self.valid_end.load(Ordering::Relaxed))
    }

    fn mapped(&self, a: u64, len: u64) -> bool {
        self.valid(a, len) && a.checked_add(len).is_some_and(|e| e <= self.mapped_end.load(Ordering::Relaxed))
    }

    fn rd32(&self, a: u64) -> u32 {
        u32::from_le_bytes([self.byte(a), self.byte(a + 1), self.byte(a + 2), self.byte(a + 3)])
    }

    fn rd64(&self, a: u64) -> u64 {
        self.rd32(a) as u64 | (self.rd32(a + 4) as u64) << 32
    }

    fn wr32(&self, a: u64, v: u32) {
        self.stale.lock().retain(|&s| s != a & !3);
        for (i, b) in v.to_le_bytes().into_iter().enumerate() {
            self.set_byte(a + i as u64, b);
        }
    }

    fn frame_start_stale(&self, a: u64, len: u64) -> bool {
        self.stale.lock().iter().any(|&s| s < a.saturating_add(len) && a < s + 4)
    }

    fn wr64(&self, a: u64, v: u64) {
        self.wr32(a, v as u32);
        self.wr32(a + 4, (v >> 32) as u32);
    }

    fn copy(&self, dst: u64, src: u64, bytes: u64) {
        let data: Vec<u8> = (0..bytes).map(|i| self.byte(src + i)).collect();
        for (i, b) in data.into_iter().enumerate() {
            self.set_byte(dst + i as u64, b);
        }
    }

    fn clock(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn shutting_down(&self) -> bool {
        false
    }

    fn eop(&self, ctx: u32) {
        self.eops.fetch_add(1, Ordering::Relaxed);
        self.last_eop_ctx.store(ctx as u64, Ordering::Relaxed);
    }

    fn flip(&self, handle: i32, index: i32, arg: i64) -> Result<FlipInfo, i32> {
        if let Some(e) = self.flip_errors.lock().pop() {
            return Err(e);
        }
        self.flip_log.lock().push((handle, index, arg));
        let n = self.flips.fetch_add(1, Ordering::Relaxed) + 1;
        let n = self.ordinals.lock().pop_front().unwrap_or(n);
        // (As the port answers: index -1 is a blank flip, it names no display buffer.)
        if index < 0 {
            return Ok(FlipInfo { display_ordinal: n, ..Default::default() });
        }
        Ok(FlipInfo { display_ordinal: n, address: 0x4_1000_0000 + 0x10_0000 * index as u64, width: 1920, height: 1080, pitch: 1920, pixel_format: 0 })
    }

    fn display_busy(&self, handle: i32, index: i32) -> bool {
        let mut g = self.busy_polls.lock();
        match g.get_mut(&(handle, index)) {
            Some(n) if *n > 0 => {
                *n -= 1;
                true
            }
            _ => false,
        }
    }

    fn flip_reserved(&self, handle: i32, index: i32, arg: i64) -> Result<(FlipInfo, Option<u64>), i32> {
        let info = self.flip(handle, index, arg)?;
        if !self.reserve_flips.load(Ordering::Relaxed) {
            return Ok((info, None));
        }
        let mut r = self.reserved.lock();
        let ticket = r.len() as u64 + 1;
        r.push(ticket);
        Ok((info, Some(ticket)))
    }

    fn commit_flip(&self, ticket: u64) {
        self.committed.lock().push(ticket);
    }

    fn note_flip(&self) -> u64 {
        self.flips.load(Ordering::Relaxed)
    }

    fn pause(&self, _spins: u32) {
        std::thread::yield_now();
    }

    fn wait_budget(&self) -> Duration {
        *self.budget.lock()
    }
}

// ---------------------------------------------------------------------------------------------
// The effects of the packets
// ---------------------------------------------------------------------------------------------

/// The diagnostic keeps the last value from the wait's own poll. It never reads memory itself.
#[derive(Default)]
pub(super) struct WaitObservation(std::cell::Cell<Option<u64>>);

impl WaitObservation {
    #[inline]
    pub(super) fn read(&self, read: impl FnOnce() -> u64) -> u64 {
        let value = read();
        self.0.set(Some(value));
        value
    }

    pub(super) fn last(&self) -> Option<u64> {
        self.0.get()
    }
}

impl<D: super::issue::allwhy::ReplayDiagnostics> super::reader::Reader<D> {
    /// The live reader reports a cursor even for packets that issue neither a draw nor a dispatch.
    #[inline]
    pub(super) fn note_wait_packet_cursor(&self) {
        if let Some((spine, slot)) = &self.spine {
            spine.note_wait_packet_cursor(*slot, self.cur_packet);
        }
    }
}

#[cfg(test)]
#[test]
fn n23st_wait_observation_reads_once_and_preserves_the_unmasked_value() {
    let obs = WaitObservation::default();
    let reads = std::cell::Cell::new(0);
    assert_eq!(obs.last(), None);
    for value in [0, 0xdead_beef_abcd_1234, u64::MAX] {
        assert_eq!(obs.read(|| {
            reads.set(reads.get() + 1);
            value
        }), value);
        assert_eq!(obs.last(), Some(value));
    }
    assert_eq!(reads.get(), 3);
}

#[inline]
pub(super) fn addr64(lo: u32, hi: u32) -> u64 {
    lo as u64 | ((hi as u64 & 0xFFFF_FFFF) << 32)
}

/// Whether an absolute register byte address lies in one of the three register windows the file holds (context 0x28000.., SH 0xB000.., UCONFIG
/// 0x30000..; the windows are the file's own sizes, so an address inside one is inside the file).
pub(super) fn reg_in_windows(a: u32) -> bool {
    matches!(a, 0x28000..=0x2FFFF | 0xB000..=0xBFFF | 0x30000..=0x3FFFF)
}

/// The width of a WAIT_REG_MEM register address field (PAL `reg_poll_addr`, `reg_write_addr1`, `reg_write_addr2`: 18 bits).
const REG_FIELD_MASK: u32 = 0x3_FFFF;

/// A register address as the register file reads it: a byte address in a window stays, a dword (MMIO) index is scaled to its byte address
/// (the order `Regs::write_by_addr` uses, so a register written by one form is waited on by the same form).
fn reg_byte_addr(r: u32) -> u32 {
    if reg_in_windows(r) {
        r
    } else if (1..=0xFFFF).contains(&r) {
        r * 4
    } else {
        r
    }
}

/// The hardware occlusion counter registers (UCONFIG, byte addresses): DB_OCCLUSION_COUNT0..3 LOW/HIGH (0x30f00 to 0x30f1c) and DB_ZPASS_COUNT LOW/HIGH
/// (0x30ff8, 0x30ffc). The hardware writes them at ZPASS_DONE (Mesa `gfx103.json`, Linux `gc_10_3_0_offset.h`); no packet of the engine measures them
/// (`occlusion_event_unmodelled`), so a read of one has no value to give.
pub(super) fn occlusion_counter_reg(a: u32) -> bool {
    matches!(a, 0x30F00..=0x30F1F | 0x30FF8..=0x30FFF)
}

/// The WAIT_REG_MEM comparison functions.
pub(super) fn compare(func: u32, value: u64, reference: u64) -> bool {
    match func & 7 {
        0 => true,
        1 => value < reference,
        2 => value <= reference,
        3 => value == reference,
        4 => value != reference,
        5 => value >= reference,
        6 => value > reference,
        _ => false,
    }
}

impl<D: super::issue::allwhy::ReplayDiagnostics> Reader<D> {
    /// The memory readers here are COPY_DATA (rd32/rd64), DMA_DATA (rd32 or copy), WAIT_REG_MEM
    /// (rd32/rd64 via the wait path), and REWIND (rd32). This file has no Host::view caller.
    pub(super) fn before_cpu_read(&mut self, addr: u64, len: u64) -> bool {
        self.before_cpu_read_with::<Off>(&mut Evaluation::off(), addr, len)
    }

    #[inline(always)]
    pub(super) fn before_cpu_read_with<P: EvaluationPolicy>(
        &mut self,
        evaluation: &mut Evaluation<'_, P>,
        addr: u64,
        len: u64,
    ) -> bool {
        if self.before_live_cpu_read(addr, len)
            && self.host.check_read(addr, len, name::CPU_READ_SHADER_WRITTEN)
        {
            rdna::decide!(P, evaluation, "translation.reader.packet.cond_visible.readable", true)
        } else {
            rdna::decide!(P, evaluation, "translation.reader.packet.cond_visible.unproved", false)
        }
    }

    fn before_live_cpu_write(&mut self, addr: u64, len: u64) -> bool {
        if let Some((s, slot)) = &self.spine {
            if let Err(Stop(n)) = s.before_cpu_write(*slot, addr, len) {
                self.stop(n, self.cur_packet);
                return false;
            }
        }
        true
    }

    fn before_live_cpu_read(&mut self, addr: u64, len: u64) -> bool {
        if let Some((s, slot)) = &self.spine {
            if let Err(Stop(n)) = s.before_cpu_read(*slot, addr, len) {
                self.stop(n, self.cur_packet);
                return false;
            }
        }
        true
    }
    /// The live engine's CP interface when the queue holds recorded GPU work that is not done (a CP operation then goes in
    /// the stream, else the CPU runs it as it always did).
    fn live_recording(&self) -> Option<Arc<dyn LiveCp>> {
        self.live.as_ref().filter(|l| l.recording()).cloned()
    }

    /// Words a CP operation writes with a value the CPU holds (a COPY_DATA of an immediate, a register, the clock), behind
    /// recorded GPU work or other pending work of the queue: see `put_words`.
    fn live_words(&mut self, words: Vec<(u64, u32)>) {
        let Some((s, slot)) = self.spine.clone() else {
            let run = words.iter().map(|w| w.0).min().zip(words.iter().map(|w| w.0).max());
            for (a, v) in words {
                self.host.wr32(a, v);
            }
            if let Some((lo, hi)) = run {
                self.host.note_cpu_label(lo, hi + 4 - lo);
            }
            return;
        };
        if let Err(Stop(n)) = self.put_words(&s, slot, words, None, false) {
            self.stop(n, self.cur_packet);
        }
    }

    /// Words of a live engine's queue. Written at once when nothing of the queue is pending. Else they are deferred: the
    /// stream is their ONE writer, at their place in the command stream (the game's CPU sees them when the batch is done);
    /// no CPU effect writes them again, so a game rewrite after the batch is not undone. The words the stream does not
    /// write keep the CPU effect: those the stream refused (named), and those a CPU effect still pending in the queue writes
    /// to the same address (the later word must not land ahead of it: the CPU effect stays their final writer, and the
    /// stream also writes them at their place for the GPU work recorded after them).
    ///
    /// `bulk`: the words are the data of a bulk packet (not a label-class word): the words a CPU effect writes are an event of the
    /// held-copy table at the write itself (`Host::note_cpu_write`, from the spine's `run_plain`, when the batch is done or at
    /// once). The words the stream writes are device writes and are not noted.
    fn put_words(&mut self, s: &Arc<super::submit::Spine>, slot: usize, words: Vec<(u64, u32)>, label: Option<(u64, u64, bool)>, bulk: bool) -> Result<(), Stop> {
        let mut from = 0;
        let mut also_stream = false;
        if let Some(l) = self.live.clone().filter(|_| s.would_defer_words(slot)) {
            if s.cpu_effect_over(slot, &words) {
                // The GPU work recorded after these words still reads them from the stream (as before this slice).
                also_stream = true;
            } else {
                let r = l.stream_words(self.reader_at(self.cur_packet), &words, label)?;
                if let Some(n) = r.refused {
                    self.note_skip(n);
                }
                from = r.recorded;
                if from == words.len() {
                    return Ok(());
                }
            }
        }
        let rest = words[from..].to_vec();
        let batch = s.write_words_noted(slot, rest.clone(), if from == 0 { label } else { None }, bulk)?;
        if let (Some(l), Some(b)) = (&self.live, batch) {
            if let Err(n) = l.cpu_words(self.reader_at(self.cur_packet), &rest, b, also_stream) {
                self.note_skip(n);
            }
        }
        Ok(())
    }

    /// WRITE_DATA: to memory (destination 1, 2, 5) or to a register address (0).
    pub(super) fn write_data(&mut self, n: u64, p: &dyn Fn(u64) -> u32) {
        // PAL PM4_{PFP,ME,MEC}_WRITE_DATA_SIZEDW__CORE is four dwords including the header.
        // CmdUtil::BuildWriteDataInternal encodes the core plus the transfer count. The encoding alone
        // gives no execution or confirmation rule for zero transfers. The AGC emitter sends no packet.
        if n == 3 {
            self.note_skip(name::WRITE_DATA_ZERO_TRANSFER_UNPROVEN);
            return;
        }
        let c = p(0);
        let dst = (c >> 8) & 0xF;
        let no_incr = (c >> 16) & 1 != 0;
        let a = addr64(p(1), p(2));
        let count = n - 3;
        self.counts.write_data += 1;
        // PAL `PM4_PFP_WRITE_DATA` / `PM4_ME_WRITE_DATA` ordinal2: wr_confirm 20 (0 or 1, both defined: the walk's own writes are in order and
        // an effect behind the queue's batch is read only after it has published), cache_policy 26:25 (lru, stream, noa, bypass: all four
        // defined cache hints), engine_sel 31:30 (0 micro_engine, 1 prefetch_parser; 2 and 3 are not defined). None of them changes the words written.
        if c >> 30 > 1 {
            self.note_skip_detail(name::CP_ENGINE_SEL_UNDEFINED, crate::hle::libs::agc_cmd::op::WRITE_DATA);
            return;
        }
        // PAL `PM4_ME_WRITE_DATA` ordinal3 for a memory destination: reserved3 1:0 below dst_mem_addr_lo 31:2: a reserved bit set writes nothing.
        // Cost: one AND per WRITE_DATA.
        if matches!(dst, 1 | 2 | 5) && p(1) & 3 != 0 {
            self.note_skip(name::WRITE_DATA_ADDRESS_RESERVED_BITS);
            return;
        }
        match dst {
            1 | 2 | 5 => {
                let len = 4 * count;
                if !self.host.mapped(a, len) {
                    self.note_skip(name::WRITE_DATA_OUTSIDE_MEMORY);
                    return;
                }
                if let Some((s, slot)) = self.spine.clone() {
                    // Lane S: the words are written in order behind the queue's pending effects (or at once when none is).
                    let words: Vec<(u64, u32)> = (0..count).map(|i| (if no_incr { a } else { a + 4 * i }, p(3 + i))).collect();
                    let label = if count == 1 {
                        Some((a, p(3) as u64, false))
                    } else if count == 2 && !no_incr {
                        Some((a, p(3) as u64 | (p(4) as u64) << 32, true))
                    } else {
                        None
                    };
                    if label.is_some() {
                        self.counts.labels += 1;
                    }
                    // (`label` is None exactly for the bulk forms: more than two dwords, or no increment with two.)
                    let bulk = label.is_none();
                    if let Err(Stop(n)) = self.put_words(&s, slot, words, label, bulk) {
                        self.stop(n, self.cur_packet);
                        return;
                    }
                    // A live engine: a deferred word is written by the stream only; its consumers read it from the arena's
                    // overlay until it is published (so nothing waits for it here).
                    if self.live.is_some() {
                        return;
                    }
                    // Record-time consumers read guest memory outside the guard: a deferred write is visible to them
                    // only once its batch has published, so they wait for it here (nothing to wait for when written at once).
                    if self.consumers_read_unguarded() {
                        self.before_live_cpu_read(a, if no_incr { 4 } else { len });
                    }
                    return;
                }
                for i in 0..count {
                    let d = if no_incr { a } else { a + 4 * i };
                    self.host.wr32(d, p(3 + i));
                }
                // A label: one dword, or two dwords of a 64-bit value.
                if count == 1 || (count == 2 && !no_incr) {
                    self.counts.labels += 1;
                    self.book.note(a);
                    if count == 2 {
                        self.book.note(a + 4);
                    }
                    self.host.note_cpu_label(a, 4 * count);
                } else {
                    // The bulk forms: one event after the run, the range the words went to (one dword when there is no increment).
                    self.host.note_cpu_write(a, if no_incr { 4 } else { 4 * count });
                }
            }
            0 => self.write_data_register(a, count, no_incr, p),
            other => self.note_skip_detail(name::WRITE_DATA_DST_UNSUPPORTED, other),
        }
    }

    fn write_data_register(&mut self, a: u64, count: u64, no_incr: bool, p: &dyn Fn(u64) -> u32) {
        // PAL PM4_ME_WRITE_DATA (gfx9_plus_merged_f32_me_pm4_packets.h) defines
        // addr_incr 0 = increment address and 1 = hold. BuildWriteData supplies one
        // payload DWORD per write. For dst_mmreg_addr, AMD's gfx_v10_0_write_data_to_reg
        // emits a DWORD register index, so an increment advances one register.
        if a > u64::from(REG_FIELD_MASK) {
            self.note_skip_detail(name::REG_BEYOND_FILE, 2);
            return;
        }
        let first = a as u32;
        // The former context/UCONFIG byte aliases have no packet encoding.
        // An overlapping SH byte address is a valid context DWORD index here.
        if first >= CTX_BASE && reg_in_windows(first) {
            self.note_skip(name::WRITE_DATA_REGISTER_ADDRESS_FORM_UNPROVEN);
            return;
        }
        let address = 4 * first;
        if !reg_in_windows(address) {
            self.note_skip_detail(name::REG_BEYOND_FILE, 2);
            return;
        }
        let step = if no_incr { 0 } else { 4 };
        if !no_incr && count > 1 {
            // Context and UCONFIG are adjacent. SH ends before the next window.
            // A contiguous span must fit before the first unsupported word.
            let end = if address < CTX_BASE {
                SH_BASE + 4 * SH_DWORDS as u32
            } else {
                UC_BASE + 4 * UC_DWORDS as u32
            };
            if count > u64::from((end - address) / 4) {
                self.note_skip_detail(name::REG_BEYOND_FILE, 2);
                return;
            }
        }
        for i in 0..count {
            self.regs.write_by_addr(address + step * i as u32, p(3 + i));
        }
    }

    /// Report why a register had no value to give a CP read.
    #[cold]
    fn note_unproven_reg_read(&mut self, address: u32) {
        if let Some(reason) = self.regs.clear_conflict_at(address) {
            self.note_skip(reason);
        } else {
            self.note_skip_detail(super::regs::regvalid::REGISTER_UNWRITTEN, address);
        }
    }

    /// COPY_DATA: a register, memory, an immediate or the clock to memory or a register.
    pub(super) fn copy_data(&mut self, p: &dyn Fn(u64) -> u32) {
        let c = p(0);
        let src = c & 0xF;
        let dst = (c >> 8) & 0xF;
        let wide = (c >> 16) & 1 != 0;
        let src_v = addr64(p(1), p(2));
        let dst_a = addr64(p(3), p(4));
        self.counts.copies += 1;
        self.counts.copy_data += 1;
        self.spine_note_copy();
        // PAL `PM4_ME_COPY_DATA` ordinal2: src_cache_policy, dst_cache_policy (all four values defined cache hints), wr_confirm 20 (0 or 1) and
        // engine_sel 31:30 (0 micro_engine, 1 prefetch_parser; 2 and 3 undefined); pq_exe_status 29 is the compute engine's phase update.
        if c >> 30 > 1 {
            self.note_skip_detail(name::CP_ENGINE_SEL_UNDEFINED, crate::hle::libs::agc_cmd::op::COPY_DATA);
            return;
        }
        if (c >> 29) & 1 != 0 {
            self.note_skip(name::COPY_DATA_PQ_EXE_STATUS);
            return;
        }
        // PAL `ME_COPY_DATA_count_sel_enum` 1 (64 bits) with `ME_COPY_DATA_dst_sel_enum` 0 (a memory mapped register): no register-pair form is defined.
        if wide && dst == 0 {
            self.note_skip(name::COPY_DATA_WIDE_REGISTER);
            return;
        }
        // PAL `PM4_ME_COPY_DATA`: a memory source (src_sel 1, 2) is `src_32b_addr_lo` (reserved 1:0) for count_sel 32 bits of data and `src_64b_addr_lo`
        // (reserved 2:0) for 64 bits; a memory destination (dst_sel 1, 2, 5) is `dst_32b_addr_lo` / `dst_64b_addr_lo` likewise. A reserved bit set: not carried out.
        // Cost: two ANDs per COPY_DATA.
        let reserved = if wide { 7 } else { 3 };
        if (matches!(src, 1 | 2) && p(1) & reserved != 0) || (matches!(dst, 1 | 2 | 5) && p(3) & reserved != 0) {
            self.note_skip(name::COPY_DATA_ADDRESS_RESERVED_BITS);
            return;
        }
        if matches!(src, 1 | 2) && !self.host.mapped(src_v, if wide { 8 } else { 4 }) {
            self.note_skip(name::COPY_DATA_SRC_UNREADABLE);
            return;
        }
        if !matches!(src, 0 | 1 | 2 | 5 | 9 | 10) {
            // GDS, performance counters and atomic returns: no value is proven for them; nothing is written.
            self.note_skip_detail(name::COPY_DATA_SRC_UNSUPPORTED, src);
            return;
        }
        if src == 0 {
            if occlusion_counter_reg(src_v as u32) {
                self.note_skip(name::OCCLUSION_COUNTER_NOT_MEASURED);
                return;
            }
            if !reg_in_windows(src_v as u32) {
                self.note_skip_detail(name::REG_BEYOND_FILE, 3);
                return;
            }
        }
        // A register nothing wrote has no value to copy: nothing is written, and a register destination is no longer proven (its value is
        // not known either).
        if src == 0 && !self.regs.proven_addr(src_v as u32) {
            self.note_unproven_reg_read(src_v as u32);
            if dst == 0 {
                self.regs.unprove_addr(dst_a as u32);
            }
            return;
        }
        let live = self.live_recording();
        if let Some(l) = &live {
            // Memory to memory behind recorded GPU work: a copy in the stream, in its place among them (the CPU would run it
            // now, ahead of the work before it, and wait for the GPU's writes of its source to read them).
            if matches!(src, 1 | 2) && matches!(dst, 1 | 2 | 5) {
                let bytes = if wide { 8 } else { 4 };
                if !self.host.mapped(dst_a, bytes) {
                    self.note_skip(name::COPY_DATA_DST_OUTSIDE_MEMORY);
                    return;
                }
                self.note_dma_range(dst_a, bytes);
                if let Err(n) = l.copy(self.reader_at(self.cur_packet), dst_a, src_v, bytes) {
                    self.note_skip(n);
                }
                return;
            }
        }
        if matches!(src, 9 | 10) {
            self.copy_data_stamp(src, dst, dst_a, wide);
            return;
        }
        let value = match src {
            0 => self.regs.by_addr(src_v as u32) as u64,
            1 | 2 => {
                if !self.before_cpu_read(src_v, if wide { 8 } else { 4 }) {
                    return;
                }
                if <D::WhatIf as super::issue::allwhy::what_if::Policy>::ENABLED {
                    self.host.replay_cp_source(src_v, if wide { 8 } else { 4 });
                }
                if wide {
                    self.cpu_rd64(src_v)
                } else {
                    self.cpu_rd32(src_v) as u64
                }
            }
            5 => src_v,
            _ => 0,
        };
        match dst {
            1 | 2 | 5 => {
                let bytes = if wide { 8 } else { 4 };
                if !self.host.mapped(dst_a, bytes) {
                    self.note_skip(name::COPY_DATA_DST_OUTSIDE_MEMORY);
                    return;
                }
                self.note_dma_range(dst_a, bytes);
                // The words go behind the queue's pending effects (a label of an earlier RELEASE_MEM, an earlier WRITE_DATA word) whenever the
                // reader has a spine, not only behind recorded GPU work: written at once when none is pending (`Spine::write_words`).
                if live.is_some() || self.spine.is_some() {
                    let mut words = vec![(dst_a, value as u32)];
                    if wide {
                        words.push((dst_a + 4, (value >> 32) as u32));
                    }
                    self.live_words(words);
                } else if wide {
                    self.host.wr64(dst_a, value);
                    self.host.note_cpu_label(dst_a, 8);
                } else {
                    self.host.wr32(dst_a, value as u32);
                    self.host.note_cpu_label(dst_a, 4);
                }
            }
            0 => {
                if !self.regs.write_by_addr(dst_a as u32, value as u32) {
                    self.note_skip_detail(name::REG_BEYOND_FILE, 2);
                }
            }
            other => self.note_skip_detail(name::COPY_DATA_DST_UNSUPPORTED, other),
        }
    }

    /// DMA_DATA: a copy, or a fill with the immediate dword, of CPU-visible memory.
    pub(super) fn dma_data(&mut self, p: &dyn Fn(u64) -> u32, compute_type: bool) {
        use super::issue::allwhy::what_if::{Outcome, Policy, wifcomp::{Check, NativePredicate}};
        let c1 = p(0);
        let c6 = p(5);
        let src_sel = (c1 >> 29) & 3;
        let dst_sel = (c1 >> 20) & 3;
        let bytes = (c6 & 0x03FF_FFFF) as u64;
        let mut sas = (c6 >> 26) & 1 != 0;
        let das = (c6 >> 27) & 1 != 0;
        let saic = (c6 >> 28) & 1 != 0;
        let daic = (c6 >> 29) & 1 != 0;
        let mut src = addr64(p(1), p(2));
        let mut dst = addr64(p(3), p(4));
        self.counts.dma_data += 1;
        self.spine_note_copy();
        // `src_addr_using_l2` (3): the source is a memory address read through L2 and `sas` (the source address space of `src_addr_using_sas`)
        // is not read: the packet is the memory copy, counted. Two compares per packet.
        if src_sel == 3 && sas {
            self.note_skip(dma_stream::DMA_DATA_SAS_IGNORED_WITH_SRC_SEL_L2);
            sas = false;
        }
        // PAL `PM4_ME_DMA_DATA` ordinal2: engine_sel 0, src_indirect 1, dst_indirect 2, src_cache_policy 14:13, dst_cache_policy 26:25 (all four
        // values defined cache hints), cp_sync 31 and ordinal7 raw_wait 30, dis_wc 31 (waits and write-combining hints: the copy is carried out
        // here before the next packet, ordered behind the queue's pending effects).
        // src_indirect (bit 1) and dst_indirect (bit 2): PAL defines the bits and names SET_BASE base_index 5 `indirect_data_base` as the base of indirect
        // data; the address is that base (the walk's own, set by a SET_BASE of this packet's shader type) plus the packet's address field. A source
        // that is not an address (gds, immediate data, a register) has nothing to add it to (`dma_data_indirect_not_address`); no base 5 set is
        // `dma_data_indirect_no_base`. A destination that is not memory (nowhere, register) keeps the refusal or the no-op it always had.
        if c1 & 6 != 0 {
            let src_is_address = src_sel == 3 || (src_sel == 0 && !sas);
            let dst_is_memory = !das && (dst_sel == 0 || dst_sel == 3);
            let (src_ind, dst_ind) = (c1 & 2 != 0, c1 & 4 != 0 && dst_is_memory);
            if src_ind && !src_is_address {
                self.note_skip(name::DMA_DATA_INDIRECT_NOT_ADDRESS);
                return;
            }
            if src_ind || dst_ind {
                // The base is the walk's own, or the one the saved frame's seed held (`RegSeed::indirect`). Absent: the queue holds none, refused. Unrecorded: the
                // seed's source did not record the queue's SET_BASE state, so whether a base existed is unknown, refused under its own name.
                let base = match self.indirect_data_base[compute_type as usize] {
                    DataBase::Set(base) => base,
                    DataBase::Absent => {
                        self.note_skip(name::DMA_DATA_INDIRECT_NO_BASE);
                        return;
                    }
                    DataBase::Unrecorded => {
                        self.note_skip(name::DMA_DATA_INDIRECT_BASE_NOT_IN_SEED);
                        return;
                    }
                };
                if src_ind {
                    src = src.wrapping_add(base);
                }
                if dst_ind {
                    dst = dst.wrapping_add(base);
                }
                self.note_skip(name::DMA_DATA_INDIRECT_FROM_BASE5);
            }
        }
        let empty = match self.cp_evaluation(DMA_EMPTY_ROW, "DMA_DATA byte_count") {
            Some(mut evaluation) => dma_empty_with(bytes, &mut evaluation),
            None => dma_empty_with(bytes, &mut Evaluation::off()),
        };
        self.observe_dma_check(Check::DmaEmpty, 0, Outcome::Selector { taken: empty, route: "empty_dma" }, Some(bytes));
        if empty {
            return;
        }
        let register = match self.cp_evaluation(DMA_DESTINATION_SPACE_ROW, "DMA_DATA destination space") {
            Some(mut evaluation) => dma_destination_space_with(dst_sel, das, &mut evaluation),
            None => dma_destination_space_with(dst_sel, das, &mut Evaluation::off()),
        };
        self.observe_dma_check(Check::DmaDstSpace, 0, Outcome::Exact(!register), Some(u64::from(dst_sel)));
        if register {
            self.note_skip(name::DMA_DATA_DST_REGISTER_OR_GDS);
            if das && dst_sel != 1 {
                // PAL `PM4_ME_DMA_DATA` ordinal7 `das` 1 is a register destination (`daic` holds its address): the write is not carried out, so
                // the registers it names (a byte address or an MMIO dword offset, as `write_by_addr` takes them) are no longer proven.
                let dwords = if daic { 1 } else { (bytes / 4).max(1) };
                for i in 0..dwords as u32 {
                    self.regs.unprove_addr((dst as u32).wrapping_add(4 * i));
                    if dst <= 0xFFFF {
                        self.regs.unprove_addr((dst as u32).wrapping_add(i));
                    }
                }
            }
            return;
        }
        // PAL `ME_DMA_DATA_dst_sel_enum` 2 `dst_nowhere`: the data goes nowhere.
        let nowhere = match self.cp_evaluation(DMA_NOWHERE_ROW, "DMA_DATA destination selector") {
            Some(mut evaluation) => dma_nowhere_with(dst_sel, &mut evaluation),
            None => dma_nowhere_with(dst_sel, &mut Evaluation::off()),
        };
        self.observe_dma_check(Check::DmaNowhere, 0, Outcome::Selector { taken: nowhere, route: "dma_destination_nowhere" }, None);
        if nowhere {
            return;
        }
        // The source side checked against the PAL layout (`effects_dma.rs`): a form no source defines is named before anything is waited on or written.
        if let Some(why) = dma_stream::refuse_form_with(src_sel, sas, bytes, saic, daic, Some(self)) {
            self.note_skip(why);
            return;
        }
        let dst_len = if daic { 4 } else { bytes };
        let (dst_mapped, predicate) = NativePredicate::evaluate(|| {
            if <D::WhatIf as Policy>::ENABLED {
                let host = self.host.clone();
                if let Some(mut evaluation) = self.cp_evaluation(DMA_DESTINATION_MAPPED_ROW, "DMA_DATA destination mapping") {
                    return dma_destination_mapped_with(&*host, dst, dst_len, &mut evaluation);
                }
            }
            dma_destination_mapped_with(&*self.host, dst, dst_len, &mut Evaluation::off())
        });
        self.observe_native_dma_check(Check::DmaDstMap, 0, Outcome::Exact(dst_mapped), Some(dst), predicate);
        if <D::WhatIf as Policy>::ENABLED {
            self.observe_native_dma_check(Check::DmaDstMap, 1,
                Outcome::Assumed { pass: dst_mapped, proof: "dma_destination_memory_source_form_accepted" },
                Some(dst), predicate);
        }
        if !dst_mapped {
            if <D::WhatIf as Policy>::ENABLED && matches!(src_sel, 0 | 3) && !sas {
                let src_len = if saic { 4 } else { bytes };
                let pass = self.host.mapped(src, src_len);
                self.observe_dma_check(Check::DmaSrcMap, 0,
                    Outcome::Assumed { pass, proof: "dma_destination_mapped_with_same_range" }, Some(src));
            }
            self.note_skip(name::DMA_DATA_DST_OUTSIDE_MEMORY);
            return;
        }
        // The destination range is written only after a pending effect of the queue that writes it has published (a label an earlier RELEASE_MEM or
        // WRITE_DATA left for the batch): a wait only when one overlaps (`Spine::before_cpu_write`).
        if !self.before_live_cpu_write(dst, dst_len) {
            return;
        }
        // (A register source filling fewer than four bytes writes one dword: the range is at least that, never less than what is written.)
        self.note_dma_range(dst, dst_len.max(4));
        let live = self.live_recording();
        match src_sel {
            2 => {
                // Fill with the immediate dword.
                self.counts.fills += 1;
                let v = src as u32;
                if daic {
                    if live.is_some() {
                        self.live_words(vec![(dst, v)]);
                    } else {
                        self.host.wr32(dst, v);
                        self.host.note_cpu_label(dst, 4);
                    }
                } else if let Some(l) = &live {
                    // Behind recorded GPU work: in the stream, at its place.
                    if let Err(n) = l.fill_with(self.reader_at(self.cur_packet), dst, v, bytes / 4 * 4, self.dma_clear_regs()) {
                        self.note_skip(n);
                    }
                } else {
                    self.host.note_clear_regs(self.dma_clear_regs());
                    self.host.fill32(dst, v, bytes / 4);
                }
            }
            0 | 3 if !sas => {
                self.counts.copies += 1;
                let src_len = if saic { 4 } else { bytes };
                let src_mapped = if <D::WhatIf as Policy>::ENABLED {
                    let host = self.host.clone();
                    match self.cp_evaluation(DMA_SOURCE_MAPPED_ROW, "DMA_DATA source mapping") {
                        Some(mut evaluation) => dma_source_mapped_with(&*host, src, src_len, &mut evaluation),
                        None => dma_source_mapped_with(&*host, src, src_len, &mut Evaluation::off()),
                    }
                } else {
                    dma_source_mapped_with(&*self.host, src, src_len, &mut Evaluation::off())
                };
                self.observe_dma_check(Check::DmaSrcMap, 0, Outcome::Exact(src_mapped), Some(src));
                if !src_mapped {
                    self.note_skip(name::DMA_DATA_SRC_OUTSIDE_MEMORY);
                    return;
                }
                if let (Some(l), false, false) = (&live, saic, daic) {
                    // A plain copy behind recorded GPU work: in the stream, not read and written by the CPU ahead of it.
                    if let Err(n) = l.copy(self.reader_at(self.cur_packet), dst, src, bytes) {
                        self.note_skip(n);
                    }
                    return;
                }
                if let Some(l) = &live {
                    // An increment flag behind recorded GPU work: device copies in the stream (`effects_dma.rs`), never a CPU loop ahead of it.
                    self.dma_copy_in_stream(l, dst, src, bytes, saic, daic);
                    return;
                }
                if saic || daic {
                    if <D::WhatIf as Policy>::ENABLED {
                        let bypass = Outcome::NotApplicable("replay_has_no_live_cp");
                        self.observe_dma_check(Check::DmaStreamPlan, 0, bypass, None);
                        self.observe_dma_check(Check::DmaStreamCopy, 0, bypass, None);
                    }
                    let dwords = bytes / 4;
                    let read_len = if saic { 4 } else { dwords * 4 };
                    if dwords != 0 && !self.before_cpu_read(src, read_len) {
                        return;
                    }
                    for i in 0..dwords {
                        let s = if saic { src } else { src + 4 * i };
                        let d = if daic { dst } else { dst + 4 * i };
                        if <D::WhatIf as Policy>::ENABLED {
                            self.host.replay_cp_source(s, 4);
                        }
                        let v = self.cpu_rd32(s);
                        self.host.wr32(d, v);
                    }
                    // A copy by dword to a destination that moves is a bulk write: one event after the loop. (A destination
                    // that does not move is one dword written again and again: the label class, asked of the table cheaply.)
                    if dwords != 0 {
                        if daic {
                            self.host.note_cpu_label(dst, 4);
                        } else {
                            self.host.note_cpu_write(dst, 4 * dwords);
                        }
                    }
                } else {
                    if !self.before_live_cpu_read(src, bytes) {
                        return;
                    }
                    self.host.copy(dst, src, bytes);
                }
            }
            _ => {
                // A register source (`sas`; GDS and the other forms were refused above by `refuse_form`): named, and the register file's value is written.
                self.counts.copies += 1;
                self.note_skip(name::DMA_DATA_SRC_REGISTER_OR_GDS);
                if !sas {
                    return;
                }
                if occlusion_counter_reg(src as u32) {
                    self.note_skip(name::OCCLUSION_COUNTER_NOT_MEASURED);
                    return;
                }
                if !reg_in_windows(src as u32) {
                    self.note_skip_detail(name::REG_BEYOND_FILE, 3);
                    return;
                }
                if !self.regs.proven_addr(src as u32) {
                    self.note_unproven_reg_read(src as u32);
                    return;
                }
                let v = self.regs.by_addr(src as u32);
                if let Some(l) = &live {
                    // Behind recorded GPU work the register's value (the file's, in packet order) goes in the stream: one word with daic, else one fill.
                    if daic {
                        self.live_words(vec![(dst, v)]);
                    } else {
                        self.dma_fill_in_stream(l, dst, v, (bytes / 4).max(1));
                    }
                } else if daic {
                    self.host.wr32(dst, v);
                    self.host.note_cpu_label(dst, 4);
                } else {
                    if <D::WhatIf as Policy>::ENABLED {
                        self.observe_dma_check(Check::DmaStreamFill, 0, Outcome::NotApplicable("replay_has_no_live_cp"), None);
                    }
                    self.host.note_clear_regs(self.dma_clear_regs());
                    self.host.fill32(dst, v, (bytes / 4).max(1));
                }
            }
        }
    }

    /// Counts one game GPU clock stamp under the census labels (not refusals): every form under `gpu_clock_refclk_100mhz`, the system clock forms
    /// (RELEASE_MEM data_sel 4, COPY_DATA src_sel 10) also under their own. `copy`: COPY_DATA, else RELEASE_MEM. Three integer adds, no lock.
    pub(super) fn count_clock_stamp(&mut self, system: bool, copy: bool) {
        self.counts.gpu_clock_refclk_100mhz += 1;
        if system {
            if copy {
                self.counts.copy_data_system_clock_as_device_stamp += 1;
            } else {
                self.counts.release_mem_system_clock_as_device_stamp += 1;
            }
        }
    }

    /// RELEASE_MEM: the data write (a label or the clock) at once, then the end-of-pipe interrupt.
    pub(super) fn release_mem(&mut self, p: &dyn Fn(u64) -> u32) {
        // PAL `PM4_ME_RELEASE_MEM` ordinal2: event_type 5:0 (the cache flush and sync kind of the end-of-pipe event: a GPU-internal action a native
        // engine does with its own barriers), event_index 11:8 (5 end_of_pipe, 6 shader_done: both release at the completion of the work before the
        // packet), cache_policy 26:25. Another event_index has no layout: the packet is named and not carried out.
        let event_index = (p(0) >> 8) & 0xF;
        if event_index != 5 && event_index != 6 {
            self.note_skip_detail(name::RELEASE_MEM_EVENT_INDEX_UNMODELLED, event_index);
            return;
        }
        let data_cntl = p(1);
        let int_sel = (data_cntl >> 24) & 7;
        let data_sel = (data_cntl >> 29) & 7;
        let a = addr64(p(2) & !3, p(3));
        let data = addr64(p(4), p(5));
        let ctx = p(6);
        self.counts.release_mem += 1;
        self.release_kinds[(data_sel * 8 + int_sel) as usize] += 1;
        if data_sel > 4 {
            self.note_skip(name::RELEASE_MEM_GDS_DATA);
        }
        // PAL `ME_RELEASE_MEM_data_sel_enum`: 3 send_gpu_clock_counter and 4 send_system_clock_counter (Linux `nvd.h`: "4 - send 64bit sys counter value"): both a
        // device timestamp in the batch's command buffer (`gamestamp`). On a Navi+ part the system clock is the RLC reference clock, the GPU clock's own 100 MHz
        // counter (Linux `amdgpu_atomfirmware.c`: "if asic is Navi+, the rlc reference clock is used for system clock"), and the game's one consumer divides by
        // 100,000,000 (`gamestamp`): the same stamp, counted under its own label. `int_sel`: 4 unconditionally_send_int_ctxid is an interrupt like 1 and 2;
        // 5 and 6 send it on a compare of the word against cmp_data and 7 is undefined: the interrupt is not sent. `dst_sel` (bits 17:16): 0
        // memory_controller and 1 tc_l2 write the memory; 2 and 3 are GFX11 queue write pointer forms.
        let int_sel_ok = !matches!(int_sel, 5..=7);
        if !int_sel_ok {
            self.note_skip_detail(name::RELEASE_MEM_INT_SEL_UNMODELLED, int_sel);
        }
        let dst_sel = (p(1) >> 16) & 3;
        let dst_ok = dst_sel < 2;
        if !dst_ok {
            self.note_skip_detail(name::RELEASE_MEM_DST_SEL_UNMODELLED, dst_sel);
        }
        // PAL `PM4_ME_RELEASE_MEM` ordinal4: address_lo_32b (reserved 1:0) and address_lo_64b (reserved 2:0). The packet writes a 32-bit word for data_sel 1
        // and a 64-bit value for 2 and 3: the 32-bit layout's reserved bits (1:0) are reserved in both layouts and are refused for every write; bit 2 is
        // reserved only in the 64-bit layout, which is the one a 64-bit data_sel 2 uses (data_sel 3 and 4, the two clock counters, name no width: bit 2 is not refused there).
        // The word is not written; the interrupt the packet asks for is not tied to the address and is still sent. Cost: one AND per RELEASE_MEM.
        let reserved = if data_sel == 2 { 7 } else { 3 };
        let addr_ok = !matches!(data_sel, 1..=4) || p(2) & reserved == 0;
        if !addr_ok && dst_ok {
            self.note_skip(name::RELEASE_MEM_ADDRESS_RESERVED_BITS);
        }
        let write = matches!(data_sel, 1..=4) && dst_ok && addr_ok;
        let bytes = if data_sel == 1 { 4 } else { 8 };
        if let Some((s, slot)) = self.spine.clone() {
            // Lane S: the label, the clock stamp and the interrupt are effects of the queue's next batch, written by the
            // completion thread once the queue's timeline passes it. Counted here as the step 1 path counts them.
            let mut effects = Vec::new();
            let mut label = false;
            if write {
                if !self.host.mapped(a, bytes) {
                    self.note_skip(name::RELEASE_MEM_OUTSIDE_MEMORY);
                    return;
                }
                match data_sel {
                    1 => {
                        effects.push(Effect::Label { addr: a, value: data as u32 as u64, wide: false });
                        self.counts.labels += 1;
                        label = true;
                    }
                    2 => {
                        effects.push(Effect::Label { addr: a, value: data, wide: true });
                        self.counts.labels += 1;
                        label = true;
                    }
                    _ => {
                        // The device's timestamp at this place, written to the word when the batch is done (`gamestamp`).
                        self.counts.timestamps += 1;
                        self.count_clock_stamp(data_sel == 4, false);
                        match self.live.as_ref().map_or(Err(super::gamestamp::name::NOT_MEASURED), |l| l.stamp(false)) {
                            Ok(at) => effects.push(Effect::Stamp { addr: a, at, wide: true }),
                            Err(n) => self.note_skip(n),
                        }
                    }
                }
            }
            if int_sel != 0 && int_sel != 3 && int_sel_ok {
                self.counts.eop_interrupts += 1;
                effects.push(Effect::Eop { ctx });
            }
            if !effects.is_empty() {
                match s.release(slot, effects) {
                    // (`DS_HEAP_PROBE`: a frame-done word among the labels is named; a relaxed flag read when off.)
                    Ok(batch) => {
                        if write {
                            crate::heapprobe::word_write(crate::heapprobe::WordStage::Booked, a, data, slot, batch);
                        }
                    }
                    Err(Stop(n)) => {
                        self.stop(n, self.cur_packet);
                        return;
                    }
                }
                // A live engine submits a memory label's batch at the packet, as the CP hands the work before an end-of-pipe
                // label to the GPU when it reaches it: held to the end of the game submission, the label stays a pending CPU
                // effect that every GPU read of its range on another queue refuses (`gpu_read_of_pending_cp_effect`). The
                // label is still written only by the completion thread once the timeline passes the batch. The spine
                // submits in value order and holds a batch whose foreign waits are not submitted. Stamps and interrupts keep
                // their batch for the usual submit points. Cost: one device call per label release that has no other one.
                if label && self.live.is_some() {
                    if let Err(Stop(n)) = s.flush(slot) {
                        self.stop(n, self.cur_packet);
                    }
                }
            }
            return;
        }
        if write {
            if !self.host.mapped(a, bytes) {
                self.note_skip(name::RELEASE_MEM_OUTSIDE_MEMORY);
                return;
            }
            match data_sel {
                1 => {
                    self.host.wr32(a, data as u32);
                    self.host.note_cpu_label(a, 4);
                    self.counts.labels += 1;
                    self.book.note(a);
                }
                2 => {
                    self.host.wr64(a, data);
                    self.host.note_cpu_label(a, 8);
                    self.counts.labels += 1;
                    self.book.note(a);
                }
                // 3 and 4: the title's GPU timestamp: no device stream measures it here, named, not written.
                _ => {
                    self.note_skip(super::gamestamp::name::NOT_MEASURED);
                    self.counts.timestamps += 1;
                    self.count_clock_stamp(data_sel == 4, false);
                }
            }
        }
        if int_sel != 0 && int_sel != 3 && int_sel_ok {
            self.counts.eop_interrupts += 1;
            self.host.eop(ctx);
        }
    }

    /// WAIT_REG_MEM and WAIT_REG_MEM64 (`wide`): against guest memory, polled for the host's
    /// budget; a wait that does not pass is skipped by name and the walk goes on.
    pub(super) fn wait_reg_mem(&mut self, control: u32, a: u64, wide: bool, reference: u64, mask: u64) -> Flow {
        self.counts.waits += 1;
        let func = control & 7;
        // The control word, per AMD's PM4 packet headers (PAL `pm4` WAIT_REG_MEM for the three engines; the Linux amdgpu
        // `nvd.h` WAIT_REG_MEM_* macros): bits 2:0 function, 5:4 memory space (0 register, 1 memory), 7:6 operation, 9:8
        // engine select, 26:25 cache policy. A space or operation or engine the headers do not define for this queue is
        // refused by name, the packet is not carried out and the walk goes on; no field is read as another value.
        //  - operation 0 (`wait_reg_mem`): defined by the micro engine, the prefetch parser and the compute engine.
        //  - operation 3 (`wait_mem_preemptable`): defined by all three; by its name a memory wait the engine may be preempted in; the compare is the
        //    same one, so it runs as a plain memory wait with no note.
        //  - operation 1 (`wr_wait_wr_reg`): defined by PAL for the prefetch parser (`PFP_WAIT_REG_MEM_operation_enum`) and the compute engine
        //    (`MEC_WAIT_REG_MEM_operation_enum`), not for the micro engine. Its dwords 2 and 3 are register addresses (`reg_write_addr1`
        //    and `reg_write_addr2`, 18 bits each), dword 4 the reference, dword 5 the mask. Linux `gfx_v10_0_ring_emit_reg_write_reg_wait`
        //    (`gfx_v10_0_wait_reg_mem(ring, usepfp, 0, 1, reg0, reg1, ref, mask, 0x20)`, usepfp 1 on the graphics ring and 0 on a compute
        //    ring) writes the reference to reg0 and then waits on reg1: here the reference goes to the register file through the same
        //    write WRITE_DATA makes (`Regs::write_by_addr`, so the register classes and the proof bit apply as for any register
        //    write), then the register wait of operation 0 runs on the second address. No memory-space form exists
        //    (`wait_op_write_reg_memory_space`); on the graphics ring the micro engine (engine 0) does not define it
        //    (`wait_op_write_reg_not_pfp_mec`); a 64-bit packet whose reference does not fit the 32-bit register is
        //    `wait_op_write_reg_wide_reference`. Counted `wait_op_write_reg_as_write_wait`.
        //  - operation 2 (`wait_reg_mem_cond`): defined for the micro engine only (graphics ring, engine 0): PAL `ME_WAIT_REG_MEM_operation_enum` lists
        //    0, 2 and 3 (no 1) and `PFP_`/`MEC_WAIT_REG_MEM_operation_enum` list 0, 1 and 3 (no 2). PAL has no prose for it and gives it the packet layout of
        //    every other operation (`PM4_ME_WAIT_REG_MEM`: function, poll address, reference, mask, poll_interval; only operation 1 reads ordinals 3 and 4 as
        //    register addresses), and Linux `nvd.h` `WAIT_REG_MEM_OPERATION` lists 0 and 1 only. Best evidence (G391), not proof: the fields it has are the
        //    ones the wait reads, so it runs as the operation 0 wait with the same fields
        //    (`wait_op_cond_as_wait`); on any other engine or queue it is `wait_op_cond_not_me`.
        //  - engine 0 (micro engine) is defined everywhere; 1 (prefetch parser) only in the graphics ring's packet (the compute
        //    engine's word has bits 9:8 reserved); 2 and 3 are defined by no engine.
        // Function 7 is not defined (PAL: 0 always, 1 less than, 2 less or equal, 3 equal, 4 not equal, 5 greater or equal, 6 greater than): the
        // packet is refused at once, no wait budget is spent on a compare that cannot pass. cache_policy 26:25 is a cache hint (all four values
        // defined), poll_interval (dword 6) a hardware polling rate: the wait is polled on the host's own budget.
        if func == 7 {
            self.skip_wait(a, name::WAIT_FUNCTION_UNDEFINED);
            return Flow::Next;
        }
        let space = (control >> 4) & 3;
        if space > 1 {
            self.skip_wait(a, name::WAIT_SPACE_UNKNOWN);
            return Flow::Next;
        }
        let op = (control >> 6) & 3;
        let engine = (control >> 8) & 3;
        match op {
            0 | 3 => {}
            1 => {
                if space == 1 {
                    self.skip_wait(a, name::WAIT_OP_WRITE_REG_MEMORY_SPACE);
                    return Flow::Next;
                }
            }
            _ => {
                if engine != 0 || self.compute {
                    self.skip_wait(a, name::WAIT_OP_COND_NOT_ME);
                    return Flow::Next;
                }
                self.note_skip(name::WAIT_OP_COND_AS_WAIT);
            }
        }
        if engine > 1 || (engine == 1 && self.compute) {
            self.skip_wait(a, name::WAIT_ENGINE_UNKNOWN);
            return Flow::Next;
        }
        let mut a = a;
        if op == 1 {
            if engine == 0 && !self.compute {
                self.skip_wait(a, name::WAIT_OP_WRITE_REG_NOT_PFP_MEC);
                return Flow::Next;
            }
            if reference >> 32 != 0 {
                self.skip_wait(a, name::WAIT_OP_WRITE_REG_WIDE_REFERENCE);
                return Flow::Next;
            }
            let (r1, r2) = ((a as u32) & REG_FIELD_MASK, ((a >> 32) as u32) & REG_FIELD_MASK);
            if !self.regs.write_by_addr(r1, reference as u32) {
                self.note_skip_detail(name::REG_BEYOND_FILE, 2);
                return Flow::Next;
            }
            self.note_skip(name::WAIT_OP_WRITE_REG_AS_WRITE_WAIT);
            a = reg_byte_addr(r2) as u64;
        }
        let mem = space == 1;
        if !mem {
            if occlusion_counter_reg(a as u32) {
                self.note_skip(name::OCCLUSION_COUNTER_NOT_MEASURED);
                return Flow::Next;
            }
            if !reg_in_windows(a as u32) {
                self.note_skip_detail(name::REG_BEYOND_FILE, 3);
                return Flow::Next;
            }
            if !self.regs.proven_addr(a as u32) {
                // A register nothing wrote has no value to compare.
                self.note_unproven_reg_read(a as u32);
                return Flow::Next;
            }
            let v = self.regs.by_addr(a as u32) as u64;
            if !compare(func, v & mask, reference & mask) {
                self.note_skip(name::WAIT_REG_UNMATCHED);
            }
            return Flow::Next;
        }
        // PAL `mem_poll_addr_lo`: reserved1 1:0 in `PM4_ME_WAIT_REG_MEM`, reserved1 2:0 in `PM4_ME_WAIT_REG_MEM64`. Cost: one AND per memory wait.
        let reserved: u64 = if wide { 7 } else { 3 };
        if a & reserved != 0 {
            self.skip_wait(a, name::WAIT_REG_MEM_ADDRESS_RESERVED_BITS);
            return Flow::Next;
        }
        let bytes = if wide { 8 } else { 4 };
        if !self.host.mapped(a, bytes) {
            self.skip_wait(a, name::WAIT_LABEL_UNREADABLE);
            return Flow::Next;
        }
        if let Some((s, slot)) = self.spine.clone() {
            return self.wait_mem_spine(&s, slot, WaitReq { addr: a, wide, func, mask, reference });
        }
        let host = self.host.clone();
        use super::issue::allwhy::what_if::{Outcome, Policy, wifcomp::{Check, NativePredicate}};
        let (value, first_read) = NativePredicate::evaluate(|| self.poll_word(&*host, a, bytes, wide));
        self.observe_native_dma_check(Check::DmaWaitRead, 0, Outcome::Exact(value.is_some()), Some(a), first_read);
        let Some(mut value) = value else {
            self.observe_dma_check(Check::DmaWaitStop, 0, Outcome::NotApplicable("wait_initial_read_refused"), None);
            return Flow::Next;
        };
        // A word the CPU rewrote in the frame holds the value from before its write: the wait does not pass on it
        // (`wait_word_cpu_rewritten`); it passes on a write the walk makes of the word, which then holds the frame's own.
        let mut stale = self.wait_word_stale(&*host, a, bytes);
        let met = !stale && self.wait_word_met(func, value & mask, reference & mask);
        self.observe_dma_check(Check::DmaWaitStale, 0, Outcome::Exact(!stale), Some(a));
        self.observe_dma_check(Check::DmaWaitCompare, 0, wait_compare_outcome(stale, met), Some(value));
        host.wait_packet(self.cur_packet, a, reference, met);
        if met {
            self.observe_dma_check(Check::DmaWaitStop, 0, Outcome::Selector { taken: false, route: "wait_compare_met_immediately" }, Some(0));
            return Flow::Next;
        }
        let budget = host.wait_budget();
        let start = Instant::now();
        if let Some(f) = self.wait_flag {
            crate::gpu::park_reader(f);
        }
        let mut spins = 0u32;
        let mut passed = false;
        let mut stopped = false;
        let mut lost_read = false;
        let mut stop_check = None;
        let mut read_check = None;
        while !budget.is_zero() {
            let (shutdown, predicate) = NativePredicate::evaluate(|| self.poll_stop(&*host));
            if <D::WhatIf as Policy>::ENABLED {
                stop_check = Some(predicate);
            }
            if shutdown {
                stopped = true;
                break;
            }
            host.pause(spins);
            spins = spins.wrapping_add(1);
            let (next, predicate) = NativePredicate::evaluate(|| self.poll_word(&*host, a, bytes, wide));
            if <D::WhatIf as Policy>::ENABLED {
                read_check = Some(predicate);
            }
            let Some(v) = next else {
                lost_read = true;
                passed = true; // The replay host already recorded the hole.
                break;
            };
            value = v;
            stale = self.wait_word_stale(&*host, a, bytes);
            if !stale && self.wait_word_met(func, value & mask, reference & mask) {
                passed = true;
                break;
            }
            if spins >= 200 && start.elapsed() >= budget {
                break;
            }
        }
        if let Some(f) = self.wait_flag {
            f.store(false, Ordering::SeqCst);
        }
        let waited = start.elapsed().as_nanos() as u64;
        self.counts.wait_ns += waited;
        self.in_wait_ns += waited;
        if <D::WhatIf as Policy>::ENABLED {
            let reread = if spins == 0 { Outcome::NotApplicable("wait_ended_before_poll") } else { Outcome::Exact(!lost_read) };
            if let Some(predicate) = read_check {
                self.observe_native_dma_check(Check::DmaWaitRead, 1, reread, Some(a), predicate);
            } else {
                self.observe_dma_check(Check::DmaWaitRead, 1, reread, Some(a));
            }
            let end = if stopped { "wait_baton_stopped" } else if lost_read { "wait_read_refused" }
                else if passed { "wait_compare_met" } else { "wait_budget_exhausted" };
            let outcome = Outcome::Selector { taken: stopped, route: end };
            if let Some(predicate) = stop_check {
                self.observe_native_dma_check(Check::DmaWaitStop, 0, outcome, Some(u64::from(spins)), predicate);
            } else {
                self.observe_dma_check(Check::DmaWaitStop, 0, outcome, Some(u64::from(spins)));
            }
            if !lost_read && !stopped && spins != 0 {
                self.observe_dma_check(Check::DmaWaitStale, 1, Outcome::Exact(!stale), Some(a));
                self.observe_dma_check(Check::DmaWaitCompare, 1, wait_compare_outcome(stale, passed), Some(value));
            }
        }
        if stopped {
            return Flow::Stop;
        }
        if !passed {
            let n = self.classify_dma_timeout(a, bytes, stale);
            if self.skips.count(n) < 4 {
                crate::warn!("native_frame[{}]: WAIT_REG_MEM at {:#x}: [{a:#x}] & {mask:#x} func {func} ref {reference:#x} not met after {} ms ({n}), value {value:#x}", self.name, self.cur_packet, waited / 1_000_000);
            }
            self.note_skip(n);
        }
        Flow::Next
    }

    #[inline(always)]
    fn poll_word(&mut self, host: &dyn Host, at: u64, bytes: u64, wide: bool) -> Option<u64> {
        let available = || host.check_read(at, bytes, name::WAIT_WORD_SHADER_WRITTEN);
        let load = || if wide { host.rd64(at) } else { u64::from(host.rd32(at)) };
        match self.cp_evaluation(WAIT_WORD_READ_ROW, "WAIT_REG_MEM checked read") {
            Some(mut evaluation) => wait_word_read_with(available, load, &mut evaluation),
            None => wait_word_read_with(available, load, &mut Evaluation::off()),
        }
    }

    #[inline(always)]
    fn poll_stop(&mut self, host: &dyn Host) -> bool {
        let stopped = || host.shutting_down();
        match self.cp_evaluation(WAIT_WORD_STOP_ROW, "WAIT_REG_MEM shutdown state") {
            Some(mut evaluation) => wait_word_stop_with(stopped, &mut evaluation),
            None => wait_word_stop_with(stopped, &mut Evaluation::off()),
        }
    }

    #[inline(always)]
    fn wait_word_stale(&mut self, host: &dyn Host, at: u64, bytes: u64) -> bool {
        match self.cp_evaluation(WAIT_WORD_STALE_ROW, "WAIT_REG_MEM CPU word lifetime") {
            Some(mut evaluation) => wait_word_stale_with(host, at, bytes, &mut evaluation),
            None => wait_word_stale_with(host, at, bytes, &mut Evaluation::off()),
        }
    }

    #[inline(always)]
    fn wait_word_met(&mut self, func: u32, value: u64, reference: u64) -> bool {
        match self.cp_evaluation(WAIT_WORD_MET_ROW, "WAIT_REG_MEM masked comparison") {
            Some(mut evaluation) => wait_word_met_with(func, value, reference, &mut evaluation),
            None => wait_word_met_with(func, value, reference, &mut Evaluation::off()),
        }
    }

    /// The private FLIP packet: queued at the video-out port at once (no GPU work is ahead of it).
    pub(super) fn flip(&mut self, n: u64, a: &dyn Fn(u64) -> u32) {
        let handle = a(0) as i32;
        let index = a(1) as i32;
        let arg = addr64(a(3), a(4)) as i64;
        self.counts.flips += 1;
        // The mode word (a(2)) is read by no one and no source defines its values: on record once per distinct value (a census note, no refusal).
        self.skips.note_once(name::FLIP_MODE_UNREAD, a(2));
        let host = self.host.clone();
        // L4: the flip's picture is copied in the batch this flip closes (nothing without a live engine and a present worker).
        let mut ticket = match &self.live {
            Some(l) => host.display(index).and_then(|info| l.before_flip_at(&info, self.reader_at(self.cur_packet))),
            None => None,
        };
        let copy = ticket.as_ref().and_then(super::livepresent::Ticket::validation_copy);
        let reject_copy = |why| {
            if let Some(id) = copy {
                id.rejected(why);
            }
        };
        // The flip is shown and reported to the title (flip status, buffer busy, vblank pacing) once the GPU work of its queue before it is done,
        // as the hardware's command processor queues it behind that work: with a spine and work of the queue pending (recorded GPU work, an effect
        // not yet written, a wait ahead) the flip is reserved at the port now and committed by an end-of-pipe effect of the batch that closes at the
        // flip (`Effect::FlipReady`); with none pending it is ready at once, as before.
        let defer = self.spine.as_ref().is_some_and(|(s, slot)| s.would_defer_words(*slot));
        let reserve = |host: &Arc<dyn Host>| if defer { host.flip_reserved(handle, index, arg) } else { host.flip(handle, index, arg).map(|i| (i, None)) };
        let mut r = reserve(&host);
        if r.as_ref().err() == Some(&ERR_FLIP_QUEUE_FULL) {
            if !self.spine_before_block() {
                reject_copy("present_copy_flip_queue_stopped");
                return;
            }
            // A full flip queue stalls the queue, as on hardware; the vblank thread drains it.
            let start = Instant::now();
            let budget = host.wait_budget();
            let mut spins = 0u32;
            while r.as_ref().err() == Some(&ERR_FLIP_QUEUE_FULL) && !host.shutting_down() {
                if start.elapsed() >= budget {
                    break;
                }
                host.pause(spins);
                spins = spins.wrapping_add(1);
                r = reserve(&host);
            }
            let waited = start.elapsed().as_nanos() as u64;
            self.counts.wait_ns += waited;
            self.in_wait_ns += waited;
            if r.as_ref().err() == Some(&ERR_FLIP_QUEUE_FULL) {
                reject_copy("present_copy_flip_queue_full");
                self.note_skip(name::FLIP_QUEUE_FULL_TIMEOUT);
                return;
            }
        }
        if let Some((s, slot)) = self.spine.clone() {
            // Lane S: the flip's ticket rides the batch it closes (no batch of its own when the open one holds the work), and the flip then closes
            // the queue's batch and submits everything it holds (the present follows on the same queue).
            if let Ok((_, Some(ticket))) = &r {
                match s.after_recorded(slot, Effect::FlipReady { ticket: *ticket }) {
                    Ok(true) => {}
                    // The queue held nothing by now: the work before the flip is done.
                    Ok(false) => host.commit_flip(*ticket),
                    Err(Stop(n)) => {
                        reject_copy(n);
                        self.stop(n, self.cur_packet);
                        return;
                    }
                }
            }
            match s.at_flip(slot) {
                Ok(through) if copy.is_some_and(|id| !id.submitted_by(slot, through)) => {
                    reject_copy("present_copy_batch_unsubmitted");
                    ticket = None;
                }
                Ok(_) => {}
                Err(Stop(n)) => {
                    reject_copy(n);
                    self.stop(n, self.cur_packet);
                    return;
                }
            }
        }
        if let Some(l) = &self.live {
            l.flip();
        }
        match r.map(|(info, _)| info) {
            Ok(info) => {
                // D200: the flip's own number is the receipt's (`FlipInfo::display_ordinal`: flips shown plus flips queued, this one included, as the
                // video-out port gave it), whatever flips another thread (a CPU `sceVideoOutSubmitFlip`) queued before it and however many tries a
                // full queue took. It is not read from the process-wide `FRAMES` count, which the vblank thread alone writes.
                let ordinal = info.display_ordinal;
                let sink = match &self.sink {
                    Some(s) => s.clone(),
                    None => super::current_sink(),
                };
                super::note_flip_call();
                sink.flip_with(ordinal, info.address, info.width, info.height, info.pixel_format as u32, ticket);
            }
            Err(error) => {
                reject_copy("present_copy_flip_rejected");
                if self.skips.count(name::FLIP_FAILED) < 4 {
                    let words: Vec<String> = (0..n.min(9)).map(|k| format!("{:08x}", a(k))).collect();
                    crate::warn!("native_frame[{}]: flip of buffer {index} (handle {handle:#x}) failed ({error:#x}); packet at {:#x}: args {}", self.name, self.cur_packet, words.join(" "));
                }
                self.note_skip(name::FLIP_FAILED);
            }
        }
    }

    /// Lane S: a COPY_DATA or DMA_DATA ran at once (counted when an effect of the queue is pending).
    fn spine_note_copy(&self) {
        if let Some((s, slot)) = &self.spine {
            s.note_copy(*slot);
        }
    }

    /// Lane S: before the reader blocks in a wait, everything its queue holds is submitted. False: S failed (a stop is recorded).
    fn spine_before_block(&mut self) -> bool {
        if let Some((s, slot)) = self.spine.clone() {
            if let Err(Stop(n)) = s.before_block(slot) {
                self.stop(n, self.cur_packet);
                return false;
            }
        }
        true
    }

    /// A wait packet that is not carried out, by name; the walk goes on (`DS_HEAP_PROBE` records it with its queue).
    fn skip_wait(&mut self, a: u64, n: &'static str) {
        crate::heapprobe::wait_passed(self.spine.as_ref().map(|(_, slot)| *slot), a, n);
        self.note_skip(n);
    }

    /// Lane S: WAIT_REG_MEM against guest memory, on the queue's timeline. A wait that cannot be met ends by name.
    fn wait_mem_spine(&mut self, s: &super::submit::Spine, slot: usize, req: WaitReq) -> Flow {
        static LABEL: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let label = LABEL.get_or_init(|| {
            let text = std::env::var("DS_LR_WAIT_LABEL").ok()?;
            u64::from_str_radix(text.trim_start_matches("0x"), 16).ok()
        });
        if *label == Some(req.addr) && !self.compute && !super::live::game_host() {
            crate::info!("LR WAIT slot={slot} pc={:#x} label={:#x} reference={:#x}", self.cur_packet, req.addr, req.reference);
        }
        let start = Instant::now();
        let end = s.wait_mem_for(slot, req, self.wait_flag, self.consumers_read_unguarded());
        let waited = start.elapsed().as_nanos() as u64;
        if !matches!(end, WaitEnd::Ordered) {
            self.counts.wait_ns += waited;
            self.in_wait_ns += waited;
        }
        match end {
            WaitEnd::Met { .. } | WaitEnd::Ordered => Flow::Next,
            WaitEnd::Timeout(n) => {
                if self.skips.count(n) < 4 {
                    crate::warn!(
                        "native_frame[{}]: WAIT_REG_MEM at {:#x}: [{:#x}] & {:#x} func {} ref {:#x} not met after {} ms ({n})",
                        self.name,
                        self.cur_packet,
                        req.addr,
                        req.mask,
                        req.func,
                        req.reference,
                        waited / 1_000_000
                    );
                }
                // (`DS_HEAP_PROBE`: a relaxed flag read when off.)
                crate::heapprobe::wait_passed(Some(slot), req.addr, n);
                self.note_skip(n);
                Flow::Next
            }
            WaitEnd::Shutdown => Flow::Stop,
            WaitEnd::Failed(Stop(n)) => {
                self.stop(n, self.cur_packet);
                Flow::Stop
            }
        }
    }

    /// The private WAIT_SAFE_FOR_RENDERING: until the display buffer is neither shown nor queued.
    pub(super) fn wait_safe_for_rendering(&mut self, handle: i32, index: i32) -> Flow {
        self.counts.display_waits += 1;
        let host = self.host.clone();
        if !host.display_busy(handle, index) {
            return Flow::Next;
        }
        if !self.spine_before_block() {
            return Flow::Stop;
        }
        let start = Instant::now();
        let budget = host.wait_budget();
        let mut spins = 0u32;
        let mut freed = false;
        while !budget.is_zero() && start.elapsed() < budget {
            if host.shutting_down() {
                return Flow::Stop;
            }
            host.pause(spins);
            spins = spins.wrapping_add(1);
            if !host.display_busy(handle, index) {
                freed = true;
                break;
            }
        }
        let waited = start.elapsed().as_nanos() as u64;
        self.counts.wait_ns += waited;
        self.in_wait_ns += waited;
        if !freed {
            self.note_skip(name::DISPLAY_BUFFER_WAIT_TIMEOUT);
        }
        Flow::Next
    }

    /// The REWIND packet's valid bit: the parser stalls until the CPU marks the packet valid.
    pub(super) fn wait_rewind_valid<P: EvaluationPolicy>(
        &mut self,
        evaluation: &mut Evaluation<'_, P>,
        at: u64,
    ) -> Option<bool> {
        'wait: {
            if !self.before_cpu_read(at + 4, 4) {
                break 'wait;
            }
            let host = self.host.clone();
            if host.rd32(at + 4) & (1 << 31) != 0 {
                return rdna::decide!(P, evaluation, "translation.reader.packet.rewind_wait.ready", Some(true));
            }
            if !self.spine_before_block() {
                break 'wait;
            }
            let start = Instant::now();
            let budget = host.wait_budget();
            let mut spins = 0u32;
            let mut valid = false;
            while !budget.is_zero() && start.elapsed() < budget && !host.shutting_down() {
                host.pause(spins);
                spins = spins.wrapping_add(1);
                if !self.before_cpu_read(at + 4, 4) {
                    break 'wait;
                }
                if host.rd32(at + 4) & (1 << 31) != 0 {
                    valid = true;
                    break;
                }
            }
            let waited = start.elapsed().as_nanos() as u64;
            self.counts.wait_ns += waited;
            self.in_wait_ns += waited;
            if valid {
                return rdna::decide!(P, evaluation, "translation.reader.packet.rewind_wait.ready_after_poll", Some(true));
            }
            return rdna::decide!(P, evaluation, "translation.reader.packet.rewind_wait.budget", Some(false));
        }
        rdna::decide!(P, evaluation, "translation.reader.packet.rewind_wait.interrupted", None)
    }
}

/// The opcodes whose effects live here (documentation of what `Reader::packet` hands over).
pub const EFFECT_OPS: [u32; 6] = [op::WRITE_DATA, op::COPY_DATA, op::DMA_DATA, op::RELEASE_MEM, op::WAIT_REG_MEM, op::WAIT_REG_MEM64];

#[cfg(test)]
#[path = "cpunote_tests.rs"]
mod cpunote_tests;

#[path = "fixcompa_capture.rs"]
pub(crate) mod fixcompa_capture;

pub(super) const DMA_EMPTY_ROW: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "effects.rs::dma_data",
    check: "cp.dma.form.empty",
    part: "0",
    prerequisite: "DMA_DATA effective packet",
};

#[inline(always)]
pub(super) fn dma_empty_with<P: EvaluationPolicy>(bytes: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_dma_empty(bytes, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.cp.dma.form.empty.use", result)
}

#[inline(always)]
fn decide_dma_empty<P: EvaluationPolicy>(bytes: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if bytes == 0 {
        return rdna::decide!(P, evaluation, "wifcomp.cp.dma.form.empty.true", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.cp.dma.form.empty.false", false)
}

pub(super) const DMA_DESTINATION_SPACE_ROW: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "effects.rs::dma_data",
    check: "cp.dma.form.destination_space",
    part: "0",
    prerequisite: "nonempty DMA_DATA",
};

#[inline(always)]
pub(super) fn dma_destination_space_with<P: EvaluationPolicy>(dst_sel: u32, das: bool, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_dma_destination_space(dst_sel, das, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.cp.dma.form.destination_space.use", result)
}

#[inline(always)]
fn decide_dma_destination_space<P: EvaluationPolicy>(dst_sel: u32, das: bool, evaluation: &mut Evaluation<'_, P>) -> bool {
    if dst_sel == 1 || das {
        return rdna::decide!(P, evaluation, "wifcomp.cp.dma.form.destination_space.true", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.cp.dma.form.destination_space.false", false)
}

pub(super) const DMA_NOWHERE_ROW: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "effects.rs::dma_data",
    check: "cp.dma.form.nowhere",
    part: "0",
    prerequisite: "nonempty memory DMA_DATA",
};

#[inline(always)]
pub(super) fn dma_nowhere_with<P: EvaluationPolicy>(dst_sel: u32, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_dma_nowhere(dst_sel, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.cp.dma.form.nowhere.use", result)
}

#[inline(always)]
fn decide_dma_nowhere<P: EvaluationPolicy>(dst_sel: u32, evaluation: &mut Evaluation<'_, P>) -> bool {
    if dst_sel == 2 {
        return rdna::decide!(P, evaluation, "wifcomp.cp.dma.form.nowhere.true", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.cp.dma.form.nowhere.false", false)
}

pub(super) const DMA_DESTINATION_MAPPED_ROW: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "effects.rs::dma_data",
    check: "cp.dma.destination_mapped",
    part: "0",
    prerequisite: "memory destination DMA_DATA",
};

#[inline(always)]
pub(super) fn dma_destination_mapped_with<P: EvaluationPolicy>(host: &dyn Host, base: u64, len: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_dma_destination_mapped(host, base, len, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.cp.dma.destination_mapped.use", result)
}

#[inline(always)]
fn decide_dma_destination_mapped<P: EvaluationPolicy>(host: &dyn Host, base: u64, len: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if host.mapped(base, len) {
        return rdna::decide!(P, evaluation, "wifcomp.cp.dma.destination_mapped.true", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.cp.dma.destination_mapped.false", false)
}

pub(super) const DMA_SOURCE_MAPPED_ROW: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "effects.rs::dma_data",
    check: "cp.dma.source_mapped",
    part: "0",
    prerequisite: "memory source DMA_DATA",
};

#[inline(always)]
pub(super) fn dma_source_mapped_with<P: EvaluationPolicy>(host: &dyn Host, base: u64, len: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_dma_source_mapped(host, base, len, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.cp.dma.source_mapped.use", result)
}

#[inline(always)]
fn decide_dma_source_mapped<P: EvaluationPolicy>(host: &dyn Host, base: u64, len: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if host.mapped(base, len) {
        return rdna::decide!(P, evaluation, "wifcomp.cp.dma.source_mapped.true", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.cp.dma.source_mapped.false", false)
}

pub(super) const WAIT_WORD_STALE_ROW: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "effects.rs::wait_reg_mem",
    check: "cp.dma.wait.stale",
    part: "0",
    prerequisite: "memory wait read succeeded",
};

#[inline(always)]
pub(super) fn wait_word_stale_with<P: EvaluationPolicy>(host: &dyn Host, at: u64, bytes: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_wait_word_stale(host, at, bytes, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.cp.dma.wait.stale.use", result)
}

#[inline(always)]
fn decide_wait_word_stale<P: EvaluationPolicy>(host: &dyn Host, at: u64, bytes: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if host.frame_start_stale(at, bytes) {
        return rdna::decide!(P, evaluation, "wifcomp.cp.dma.wait.stale.true", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.cp.dma.wait.stale.false", false)
}

pub(super) const WAIT_WORD_MET_ROW: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "effects.rs::wait_reg_mem",
    check: "cp.dma.wait.compare",
    part: "0",
    prerequisite: "current CPU value supplied",
};

#[inline(always)]
pub(super) fn wait_word_met_with<P: EvaluationPolicy>(func: u32, value: u64, reference: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_wait_word_met(func, value, reference, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.cp.dma.wait.compare.use", result)
}

#[inline(always)]
fn decide_wait_word_met<P: EvaluationPolicy>(func: u32, value: u64, reference: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if compare(func, value, reference) {
        return rdna::decide!(P, evaluation, "wifcomp.cp.dma.wait.compare.true", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.cp.dma.wait.compare.false", false)
}

pub(super) const WAIT_LABEL_KNOWN_ROW: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "effects.rs::wait_reg_mem",
    check: "cp.dma.wait.label",
    part: "0",
    prerequisite: "memory wait exhausted",
};

#[inline(always)]
pub(super) fn wait_label_known_with<P: EvaluationPolicy>(book: &LabelBook, at: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_wait_label_known(book, at, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.cp.dma.wait.label.use", result)
}

#[inline(always)]
fn decide_wait_label_known<P: EvaluationPolicy>(book: &LabelBook, at: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if book.known(at) {
        return rdna::decide!(P, evaluation, "wifcomp.cp.dma.wait.label.true", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.cp.dma.wait.label.false", false)
}

#[cfg(test)]
#[path = "fixcompa_effects_witnesses.rs"]
pub(crate) mod fixcompa_effects_witnesses;

const WAIT_WORD_READ_ROW: RowKey<'static> = RowKey {
    family: "wifcomp", owner: "effects.rs::wait_reg_mem", check: "cp.dma.wait.read",
    part: "0", prerequisite: "memory wait polling",
};

#[inline(always)]
fn wait_word_read_with<P: EvaluationPolicy>(available: impl FnOnce() -> bool, load: impl FnOnce() -> u64, evaluation: &mut Evaluation<'_, P>) -> Option<u64> {
    let result = decide_wait_word_read(available, load, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.cp.dma.wait.read.use", result)
}

#[inline(always)]
fn decide_wait_word_read<P: EvaluationPolicy>(available: impl FnOnce() -> bool, load: impl FnOnce() -> u64, evaluation: &mut Evaluation<'_, P>) -> Option<u64> {
    if available() {
        return rdna::decide!(P, evaluation, "wifcomp.cp.dma.wait.read.true", Some(load()));
    }
    rdna::decide!(P, evaluation, "wifcomp.cp.dma.wait.read.false", None)
}

const WAIT_WORD_STOP_ROW: RowKey<'static> = RowKey {
    family: "wifcomp", owner: "effects.rs::wait_reg_mem", check: "cp.dma.wait.stop",
    part: "0", prerequisite: "poll loop finished",
};

#[inline(always)]
fn wait_word_stop_with<P: EvaluationPolicy>(stopped: impl FnOnce() -> bool, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_wait_word_stop(stopped, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.cp.dma.wait.stop.use", result)
}

#[inline(always)]
fn decide_wait_word_stop<P: EvaluationPolicy>(stopped: impl FnOnce() -> bool, evaluation: &mut Evaluation<'_, P>) -> bool {
    if stopped() {
        return rdna::decide!(P, evaluation, "wifcomp.cp.dma.wait.stop.true", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.cp.dma.wait.stop.false", false)
}
