//! The M1 seam: what the five M1 lanes code against so they can work in parallel (M1-PLAN.md sections 1 and 2).
//! Traits and small data types only; nothing here runs on a device.
//!
//! Owners:
//! * lane A (issue spine): the walk, [`Arena`], [`Recorder`], [`HoleSink`] (writes `holes-<i>.txt` and
//!   `holes-<i>.png`), the final copy and `native-<i>.png`;
//! * lane D (images): [`ImageStore`];
//! * lane F (store): [`ShaderStore`] (its compute half is [`ComputeStore`] of `compute.rs`, unchanged);
//! * lane B (draws): [`DrawConsumer`];
//! * lane G (compute): [`DispatchConsumer`].
//!
//! The walk (lane A), in this order, on one thread:
//! 1. The arena is built from the frame's saved blocks (runs of adjacent guest blocks, one buffer each).
//! 2. Each queue's reader is seeded from `regs-<i>.bin` (save v2); an NFSAVE1 frame is the hole `regs_not_saved`.
//! 3. Deterministic multi-queue walk: the queues in the trace's order; a queue runs until it reaches a wait whose
//!    word is not yet written, then the next queue runs. A wait on a word a shader writes: [`Recorder::read_back`]
//!    (submit what is recorded, wait the fence, read the word), then the wait is checked again. No queue can go
//!    on: the walk stops by name ([`hole::WAIT_WORD_UNFOUND`]). The same save gives the same order every run.
//! 4. At a CP write packet (WRITE_DATA, COPY_DATA, DMA_DATA, a label): [`DrawConsumer::close`], then the
//!    recorder's CP op at that point of the stream.
//! 5. At each draw: [`DrawConsumer::draw`]. At each dispatch: [`DrawConsumer::close`], then
//!    [`DispatchConsumer::dispatch`] (its program is known as in `compute.rs`); a consumer's asked ranges are read
//!    back into the CPU view, then it is called again.
//! 6. Frame end: [`DrawConsumer::close`]; the display buffer's surface from [`ImageStore::written`], read back,
//!    converted by the display format word of meta.txt (else the hole [`hole::DISPLAY_TRANSFER`]); the holes are
//!    written.
//!
//! Rules every lane keeps (owner, STRICT): nothing is guessed. What native cannot do yet is an `Err(name)` or a
//! named [`Hole`], never a made-up value. Who names the hole: an `Err` from a store or the arena means "this
//! command cannot run", and the consumer that skips the command names the hole (it knows the command's address
//! and screen area). A store that still hands out something usable but not proven (a surface filled with the hole
//! pattern because nothing in the frame wrote it yet) returns `Ok` and names the hole itself.
//!
//! Recording rules: every use of a buffer range or an image is declared to the recorder before the command that
//! uses it ([`Recorder::buffer_use`], [`Recorder::image_use`]); the recorder puts a barrier between a writer and a
//! later reader (or writer) of the same range or image. Barriers cannot sit inside a rendering instance: lane B
//! declares a draw's uses before it begins rendering, and ends rendering in [`DrawConsumer::close`].

// The lanes that use the contract land after it.
#![allow(dead_code)]

use super::super::compute::{At, ComputeId, ComputeStore, CsBinding, CsProgram, DispatchPacket, DispatchSpecs, GuestRange, LaxProgram, Verdict};
use super::super::reader::CommandCtx;
use super::super::regs::Regs;
use super::super::resource;
use super::super::savefmt::{SavedPlaneLayouts, SavedStencilLayout, SavedTexels};
use crate::gpu::native_pass::direct::store_id::MrtClasses;
use ash::vk;
use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;

/// The event cursors of one moment (`Arena::range_mark`), each of a history kept after the writes it names retire: the arena's range
/// log (buffer writes, CP words, arena-wide writes and image-ledger changes), the deferred CP effect cuts, the guest map generation and
/// the CPU write events. `Arena::range_unchanged` asks what of them touched one range since.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangeMark {
    pub touched: u64,
    pub image: u64,
    pub cp: u64,
    pub map: u64,
    pub copies: u64,
}

// ---------------------------------------------------------------------------------------------
// Hole names (stable: holes-<i>.txt is matched by them)
// ---------------------------------------------------------------------------------------------

pub mod hole {
    /// A guest range that crosses a gap between two arena runs, or lies outside every saved block.
    pub const ARENA_GAP: &str = "arena_gap";
    /// The shader store has no object for the program or pair (lane F); the command is skipped.
    pub const STORE_MISS: &str = crate::gpu::native_frame::compute::refusal::STORE_MISS;
    /// A texture or target read before anything in this frame wrote it, whose frame-start bytes the save does not
    /// prove: filled with the hole pattern.
    pub const READ_BEFORE_WRITE: &str = "read_before_write";
    /// A command that runs reads an image whose contents nothing proved at that point (made with the hole pattern or
    /// carried incomplete, and no command that ran has written it this frame). Its refusal name when the surface has
    /// no `read_before_write` of its own.
    pub const IMAGE_CONTENTS_UNPROVEN: &str = "image_contents_unproven";
    /// A wait whose word no queue and no read back can produce: the walk stops.
    pub const WAIT_WORD_UNFOUND: &str = "wait_word_unfound";
    /// The display buffer's transfer to the PNG is not proven by the format word.
    pub const DISPLAY_TRANSFER: &str = "display_transfer";
}

/// A screen area of a hole: a rectangle in the pixels of the surface at guest address `surface`.
/// `holes-<i>.png` draws the areas on the display buffer; the others are listed in `holes-<i>.txt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Area {
    pub surface: u64,
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// One named hole: what native could not do, where.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Hole {
    /// A name from [`hole`], a refusal name of a store, or a save hole kind (meta.txt).
    pub name: String,
    /// The guest address it is about (a packet, a surface, a range base).
    pub addr: u64,
    /// The command it belongs to, if any.
    pub at: Option<At>,
    pub area: Option<Area>,
    /// What the refusal adds to its name, when it has more than the name: the first level whose contents nothing proved
    /// (`image_contents_unproven`, `read_before_write` of a dispatch's image), or the first command that noted a write of
    /// the range read (`unrun_writer_read`). Printed as `detail <n>`.
    pub detail: Option<u32>,
    /// The levels and layers of the surface the reader read (a dispatch's view of its T#, from `take_image`): the writer of what it read is
    /// looked for among the bookings that intersect it (`Span::intersects`). Not printed.
    pub span: Option<Span>,
}

impl Hole {
    pub fn new(name: impl Into<String>, addr: u64) -> Hole {
        Hole { name: name.into(), addr, at: None, area: None, detail: None, span: None }
    }
}

/// The line `holes-<i>.txt` holds for a hole: `hole <name> <addr> [q<queue> #<seq>] [area <surface> x,y wxh] [detail <n>]`.
impl fmt::Display for Hole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "hole {} {:#x}", self.name, self.addr)?;
        if let Some(at) = &self.at {
            write!(f, " q{} #{}", at.queue, at.seq)?;
        }
        if let Some(a) = &self.area {
            write!(f, " area {:#x} {},{} {}x{}", a.surface, a.x, a.y, a.w, a.h)?;
        }
        if let Some(d) = self.detail {
            write!(f, " detail {d}")?;
        }
        Ok(())
    }
}

/// Lane A: collects the frame's holes; at frame end they go to `holes-<i>.txt` and `holes-<i>.png`.
pub trait HoleSink {
    /// The replay collector can claim the suffix emitted while a consumer is running.
    fn emitted(&self) -> usize { 0 }

    fn hole(&mut self, h: Hole);

    /// An exact behavior observed on a completed command. The default preserves the replay report.
    fn observation(&mut self, h: Hole) {
        self.hole(h);
    }

    /// The replay report for the refused command whose hole was just named: every other reason it fails for on its own.
    /// Report only; nothing recorded or decided depends on it. Nothing by default.
    fn also(&mut self, _reasons: Reasons) {}
    /// Whether [`HoleSink::also`] keeps what it is given. A sink that drops it (the live engine's) is not handed the survey of a
    /// refused command, which is a second pass over every check the command's refusal skipped: a native engine does not work out
    /// reasons nobody reads. True by default (the replay's report).
    fn wants_reasons(&self) -> bool {
        true
    }
}

/// One reason a refused command fails for on its own (the replay's report; never a verdict).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reason {
    /// A refusal or hole name, or `unknown:<input>`: an input a cascade left unknown, so the check was not run.
    pub name: String,
    /// The reason depends on a command that did not run (a skipped writer): it goes away when that command runs.
    pub cascade: bool,
    /// The commands (`At::seq`) a cascade reason comes from; none: the save, or the command's own form.
    pub roots: Vec<u64>,
}

impl Reason {
    pub fn own(name: impl Into<String>) -> Reason {
        Reason { name: name.into(), cascade: false, roots: Vec::new() }
    }

    pub fn cascade(name: impl Into<String>) -> Reason {
        Reason { name: name.into(), cascade: true, roots: Vec::new() }
    }

    pub fn unknown(input: &str) -> Reason {
        Reason { name: format!("unknown:{input}"), cascade: false, roots: Vec::new() }
    }

    pub fn with(name: impl Into<String>, cascade: bool, roots: Vec<u64>) -> Reason {
        Reason { name: name.into(), cascade, roots }
    }

    pub fn is_unknown(&self) -> bool {
        self.name.starts_with("unknown:")
    }

    /// The name with `*` for a cascade reason: what the tables group by.
    pub fn key(&self) -> String {
        format!("{}{}", self.name, if self.cascade { "*" } else { "" })
    }
}

impl fmt::Display for Reason {
    /// `name`, `*` for a cascade reason, and `#a,#b` for the commands it comes from (the first four).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.key())?;
        if !self.roots.is_empty() {
            let list: Vec<String> = self.roots.iter().take(4).map(|r| super::super::compute::cmd_name(*r)).collect();
            write!(f, "[{}{}]", list.join(","), if self.roots.len() > 4 { ",.." } else { "" })?;
        }
        Ok(())
    }
}

/// What the replay report holds for one refused command: whether its own (first) reason is a cascade one, and the
/// other reasons, each from a check that ran on its own.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reasons {
    pub first_cascade: bool,
    /// The commands the first reason comes from, when the survey found it again with them.
    pub first_roots: Vec<u64>,
    pub also: Vec<Reason>,
}

impl Reasons {
    /// The reasons of a command with the first reason `first`, from a survey's findings: a finding that names `first` only
    /// sets whether the first is a cascade one; the others are kept once each, in the order found. Without a finding of the
    /// first's own the cascade names (`unrun_*`) are cascade ones.
    pub fn of(first: &str, found: Vec<Reason>) -> Reasons {
        let mut r = Reasons { first_cascade: matches!(first, "unrun_writer_read" | "indirect_args_unrun_writer" | "index_unrun_writer"), first_roots: Vec::new(), also: Vec::new() };
        for f in found {
            if f.name == first {
                r.first_cascade = f.cascade;
                for root in f.roots {
                    if !r.first_roots.contains(&root) {
                        r.first_roots.push(root);
                    }
                }
            } else if let Some(have) = r.also.iter_mut().find(|a| a.name == f.name) {
                have.cascade |= f.cascade;
                for root in f.roots {
                    if !have.roots.contains(&root) {
                        have.roots.push(root);
                    }
                }
            } else {
                r.also.push(f);
            }
        }
        r
    }

    /// The text of the first reason's roots in a hole line (empty when it has none).
    pub fn first_text(&self) -> String {
        if self.first_roots.is_empty() {
            return String::new();
        }
        let list: Vec<String> = self.first_roots.iter().take(4).map(|r| super::super::compute::cmd_name(*r)).collect();
        format!(" roots {}{}", list.join(","), if self.first_roots.len() > 4 { ",.." } else { "" })
    }

    /// The text after `also:` in a hole line.
    pub fn text(&self) -> String {
        if self.also.is_empty() { "none".to_string() } else { self.also.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(", ") }
    }
}

// ---------------------------------------------------------------------------------------------
// Lane A: arena and recorder
// ---------------------------------------------------------------------------------------------

/// A guest range as the device sees it: one arena buffer plus an offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufRef {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub len: u64,
}

/// Snapshot before declaring a possible fill. A declaration alone grants no bytes.
#[derive(Clone, Copy, Debug)]
pub struct FillStart {
    pub before: u64,
    pub memory: u64,
    pub map: u64,
    pub events: u64,
}

/// Only issued after the direct launch was recorded. The batch may still be
/// open. A reader must establish a device dependency and check the version.
#[derive(Clone, Copy, Debug)]
pub struct FillPoint {
    pub start: FillStart,
    pub slot: usize,
    pub batch: u64,
    pub version: u64,
    pub buffer: BufRef,
}

#[derive(Clone, Copy, Debug)]
pub struct RecordedFill {
    pub at: At,
    pub range: GuestRange,
    pub word: u32,
    pub point: FillPoint,
}

/// Lane A: the frame's guest memory on the device. The saved blocks are placed in runs of adjacent guest blocks,
/// so any range inside one run is one buffer plus an offset.
pub trait Arena {
    /// B exposes J's live timeline here. A missing provider cannot prove order.
    fn queue_order(&self) -> Result<&dyn resource::QueueOrder, &'static str> {
        Err("resource_queue_order_unavailable")
    }
    /// B exposes the shared CPU/GPU destination gate to I and all readers.
    fn visibility(&self) -> Result<&dyn resource::Visibility, &'static str> {
        Err("resource_visibility_unavailable")
    }
    /// The range on the device, or [`hole::ARENA_GAP`].
    fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str>;
    /// Exact compute buffer placement after the consumer has determined its
    /// extent. The live arena can retain the refusal for the dispatch's verdict.
    fn locate_dispatch_buffer(&self, r: GuestRange) -> Result<BufRef, &'static str> { self.locate(r) }
    /// After a refused dispatch placement, the longest possible initial length
    /// before the reported pending label. The caller still has to place it.
    fn before_dispatch_label(&self, _range: GuestRange) -> Option<u64> { None }
    /// Whether this exact index range also ends at the VkBuffer's creation size.
    /// This only verifies an already proven range for legacy index binding.
    fn buffer_ends_at(&self, _range: GuestRange, _placed: BufRef) -> bool { false }
    /// The range's bytes as the CPU walk sees them: the frame-start contents with the CP writes walked so far.
    /// Not what shaders wrote (that is [`Recorder::read_back`]). For descriptors, program words and detile input.
    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str>;
    fn what_if_byte(&self, _addr: u64) -> Option<u8> {
        None
    }
    /// Replay-only view of an aligned argument word. Missing bytes never enter the hole ledger.
    fn what_if_word(&self, _addr: u64) -> Option<u32> {
        None
    }
    /// Next span of candidate bytes for WhatIf, clipped to the requested half-open interval.
    /// Spans may include bytes whose version or contents are unproven.
    fn what_if_next_span(&self, _start: u64, _end: u64) -> Option<(u64, u64)> {
        None
    }
    /// Read held CPU input without changing canonical paths or substituting
    /// zeros for an unsaved byte. Used by the replay-only program survey.
    fn read_for_what_if(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.read(r, out)
    }
    /// [`Arena::read`] for the bytes of a texture: the parts of `r` the save names non-resident (memory not mapped inside a
    /// partially-resident-texture aperture, `nonres.<i>.<k>`; a fetch of one gets the device's value for a non-resident region) read as zero bytes, the
    /// value Vulkan gives with `residencyNonResidentStrict` ("as if the resource was populated with 0"; `prt_nonresident_device_value`). The default is
    /// `read` (an arena that has none).
    fn read_texture(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.read(r, out)
    }
    /// `--run-all` only (a test-only stand-in, named in the taint record): [`Arena::read`] where a range device work wrote
    /// reads as the CPU view holds it (the frame-start bytes and the CP writes walked so far) instead of being refused
    /// (`desc_block_gpu_written`). The strict path and the live engine never call it.
    fn read_stand_in(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.read(r, out)
    }
    /// The device run table of the arena: where each piece of guest memory lies on the device, for the descriptor resolver
    /// kernel (`resolve.rs`). None: an arena that has none (a test arena).
    fn device_runs(&self) -> Option<super::arena::DeviceRuns> {
        None
    }
    /// The first save hole (meta.txt kind, e.g. `gpu_image_contents`, `cpu_write_during_frame`) that overlaps the
    /// range: its bytes are not the frame-start contents the game had. None: the save proves them.
    fn save_hole(&self, r: GuestRange) -> Option<&str>;
    /// The first save hole of a surface kind (not a 64 KiB block kind) named exactly at `base`: the kind a texture's
    /// own base carries (`gpu_image_contents`). A view that starts above the base does not contain it in its range.
    fn save_hole_at(&self, base: u64) -> Option<&str> {
        self.save_hole(GuestRange { base, len: 1 })
    }
    /// The lowest base at or above `base` of a save hole that names GPU-image memory (`gpu_image_contents`, a target's contents, DCC,
    /// HTILE, depth or stencil): the first guest address from `base` whose bytes the arena does not hold as the memory's contents. A
    /// pointer the program does not bound (a global read by address with the refusal ring) is bound where this ends: the device names
    /// a lane that goes past it (`global_out_of_extent`) and reads 0, instead of reading the arena's stale bytes of an image. None
    /// (the default: an arena that names none): no cut.
    fn gpu_image_from(&self, _base: u64) -> Option<u64> {
        None
    }
    /// The length from `base` to the end of the contiguous run of GPU-visible mappings in the game's own map table that holds it (a read
    /// needs `PROT_GPU_READ`, a write `PROT_GPU_WRITE`; `ptrext::map_run_extent`): the reach of a pointer no proof bounds (`ptrext`).
    /// `global_base_unmapped` for a base in no such mapping. The default (an arena with no map table): `global_extent_no_map_table`.
    fn pointer_extent(&self, _base: u64, _write: bool) -> Result<u64, &'static str> {
        Err(super::super::ptrext::name::GLOBAL_EXTENT_NO_MAP_TABLE)
    }
    /// The image store wrote the guest-layout bytes of the image at `base` into the arena's device copy (`ImageStore::sync_to_arena`):
    /// the save's GPU-image holes at `base` no longer describe the device copy, and the arena's bytes there are the memory's contents
    /// again (until a later write of the image). Nothing by default (an arena that names no hole).
    fn note_synced(&self, _base: u64) {}
    /// Whether no byte of `r` was written through a buffer by recorded device work after the write stamped `stamp` (a write of unknown
    /// extent counts as after): the bytes the arena holds are then the same as at `stamp` or older. False by default (an arena that keeps
    /// no stamps).
    fn gpu_written_none_newer(&self, _r: GuestRange, _stamp: u64) -> bool {
        false
    }
    /// The nonzero stamp to take before copying a stencil plane from this arena.
    fn stencil_copy_stamp(&self) -> u64 {
        super::arena::write_stamp()
    }
    /// Whether the arena still has no newer buffer write to a copied stencil plane. The live arena
    /// checks pending writes here. Image-store notifications preserve invalidation after retirement.
    fn stencil_copy_current(&self, r: GuestRange, stamp: u64) -> bool {
        self.gpu_written_none_newer(r, stamp)
    }
    /// The first save hole that overlaps the range and is not of kind `kind`. The default is the strict one: any hole.
    fn save_hole_besides(&self, r: GuestRange, _kind: &str) -> Option<&str> {
        self.save_hole(r)
    }
    /// A save hole on `r` accepted by the predicate. Arenas that cannot enumerate
    /// their save holes conservatively report the first one.
    fn save_hole_matching(&self, r: GuestRange, _accept: &dyn Fn(&str, u64) -> bool) -> Option<&str> {
        self.save_hole(r)
    }
    /// The texels the save tool read back from the old core's GPU image at `base` at the hold that starts the session's
    /// first frame (`gimg-<i>.bin`). Only the replay of saved frame 0 as the first frame of a session has them: the
    /// default, and every other frame, is None (the live arena never has one).
    fn gpu_image(&self, _base: u64) -> Option<&SavedTexels> {
        None
    }
    /// The saved texels at `base` that `fits` accepts: the old core held one image per shape and several shapes can lie at one
    /// base, so the image of the shape asked for is the one that fits it (None: the save holds no image of that shape there).
    /// `fits` is asked of each, in the order the save lists them. Same rules as [`Arena::gpu_image`].
    fn gpu_image_where(&self, base: u64, fits: &dyn Fn(&SavedTexels) -> bool) -> Option<&SavedTexels> {
        self.gpu_image(base).filter(|t| fits(t))
    }
    /// The same records, together with each record's own stencil layout proof, if the producer recorded it.
    fn gpu_image_stencil_where(&self, base: u64, fits: &dyn Fn(&SavedTexels, Option<SavedStencilLayout>) -> bool) -> Option<&SavedTexels> {
        self.gpu_image_where(base, &|t| fits(t, None))
    }
    /// Visit each eligible saved record and its own proof. Live memory supplies none.
    fn gpu_plane_records<'a>(&'a self, base: u64, visit: &mut dyn FnMut(&'a SavedTexels, SavedPlaneLayouts)) {
        if let Some(texels) = self.gpu_image(base) {
            visit(texels, SavedPlaneLayouts::default());
        }
    }
    /// Whether a block-compressed texture may be made from saved uint texels of the same block size (`saved_block_fits`: the old
    /// core's transcoder views). True for an NFSAVE2 save, which holds no block-compressed record; an NFSAVE3 save records the
    /// image itself in its own format (`savefmt::block_of`), so that route is off.
    fn uint_block_route(&self) -> bool {
        true
    }
    /// Whether the texels [`Arena::gpu_image`] gives for a surface over `r` may be older than the device's contents: an
    /// earlier frame of the session had a command that did not run and may have written it (an unknown writer, a range that
    /// meets `r`, or a surface named by base). The texels are the session's start; a frame later than the first
    /// holds them still, until a command that ran or may have run writes the surface. False by default and in the first frame.
    fn gpu_image_dirty(&self, _r: super::super::compute::GuestRange) -> bool {
        false
    }
    /// The frame's submission number (the save tool's own: the order of the trace's `START` records) of the submission
    /// `submit` of `queue` (`At::queue`, `At::submit`). None: the save gives no numbering.
    fn submission(&self, _queue: u32, _submit: u64) -> Option<u32> {
        None
    }
    /// The word at `addr` (4-aligned) as the page's version that submission `sub` sees (`cpuv-<i>.bin`). None: the save
    /// holds no version of that page for that submission.
    fn cpu_word(&self, _sub: u32, _addr: u64) -> Option<u32> {
        None
    }
    /// The version of the 4096-byte page at `page` that submission `sub` sees (`cpuv-<i>.bin`): its number among the frame's
    /// versions and its bytes. None: the save holds no version of that page for that submission (the default).
    fn cpu_page(&self, _sub: u32, _page: u64) -> Option<(u32, &[u8])> {
        None
    }
    /// The number of the version (`cpu_page`) the device holds at `page` after a replay swap. None: the device holds the
    /// frame's loaded bytes, whichever version they match (the default).
    fn cpu_on_device(&self, _page: u64) -> Option<u32> {
        None
    }
    /// A replay swap of `page` to version `ver` was recorded: the device holds it from here.
    fn set_cpu_on_device(&self, _page: u64, _ver: u32) {}
    /// Whether recorded device work of this frame wrote any byte of the range through a buffer (a shader store to a
    /// storage buffer, a draw's stream write). An image made from this memory does not see such a write: a `VkImage` in
    /// optimal tiling is a separate allocation, and Vulkan does not mirror a buffer write into it. The default says no
    /// (an arena that keeps no such record).
    fn gpu_written(&self, _r: GuestRange) -> bool {
        false
    }
    /// Whether recorded device work wrote any byte of the range at any time, finished or not (ALIAS-07c): the CPU view of such a range is the
    /// device's bytes once the work is done (Vulkan "Host Access"), so a CPU read of it must not decide what a draw covers. The default is
    /// `gpu_written` (the strict replay's arena scopes its writes to the frame, which is all the replay holds).
    fn device_wrote(&self, r: GuestRange) -> bool {
        self.gpu_written(r)
    }
    /// Whether every byte of `r` was written through a buffer by recorded device work with a stamp (`arena::write_stamp`) above
    /// `stamp`, a write of unknown extent never counting: the buffer write is then newer than a write recorded at `stamp`. The
    /// default says no (an arena that keeps no stamps).
    fn gpu_written_newer(&self, _r: GuestRange, _stamp: u64) -> bool {
        false
    }
    /// The parts of `r` written through a buffer by recorded device work with a stamp above `stamp`, sorted and merged: the bytes a
    /// write recorded after `stamp` left in the buffer's hands. None when a write of unknown extent may have touched `r` (no part can
    /// be told from another). The default says none (an arena that keeps no stamps).
    fn gpu_written_newer_pieces(&self, _r: GuestRange, _stamp: u64) -> Option<Vec<(u64, u64)>> {
        None
    }
    /// Live alias reads pin the image ledger and check one stable cut around every source.
    /// Never infer order from the ledger's write clock alone.
    fn clip_epoch(&self) -> Option<(u64, u64, u64)> { None }
    /// The cursors a ranged proof across a wait compares later (`range_unchanged`). None: this arena keeps no durable history.
    fn range_mark(&self) -> Option<RangeMark> { None }
    /// Some(true): no event of any route touched a byte of `r` since `since`, retired or not (a write of unknown extent touches every
    /// range), and no image-ledger row lies over it now. Some(false): one did. None: a history lost the mark or this arena keeps none,
    /// so nothing is proven. Unrelated traffic elsewhere in the guest does not count (`clip_epoch` counts all of it).
    fn range_unchanged(&self, _r: GuestRange, _since: RangeMark) -> Option<bool> { None }
    fn ordered_cell_clip(&self, _clip: GuestRange, _image: vk::Image, _layer: u64, _home: u64) -> bool { false }
    fn ordered_arena_word(&self, _clip: GuestRange, _home: u64) -> Option<u32> { None }
    fn ordered_arena_clip(&self, clip: GuestRange, home: u64) -> bool { self.ordered_arena_word(clip, home).is_some() }
    /// True only for a device reader ordered after this exact fill on the same backing.
    fn ordered_fill(&self, _fill: RecordedFill, _part: GuestRange) -> bool { false }
    /// Diagnostic only: observe arena facts for a competing image's exact layer and clipped alias.
    fn trace_owned_alias_arena(&self, _cmd: &str, _layer: GuestRange, _clip: GuestRange) {}
    /// Pending buffer writes cut to `r`, with no ordering proof. None means the range or the
    /// writer's reach is unknown. Stencil uses this only with ordered, matching image-store homes.
    fn gpu_pending_write_pieces(&self, _r: GuestRange) -> Option<Vec<(u64, u64)>> {
        None
    }
    /// Whether the save names any byte of `r` non-resident (memory not mapped inside a partially-resident-texture aperture): a read of
    /// a texture through [`Arena::read_texture`] gives zero there, the device's copy holds other bytes. The default says no.
    fn non_resident(&self, _r: GuestRange) -> bool {
        false
    }
    /// The parts of `r` the save names non-resident (each cut to `r`, sorted, disjoint): the byte spans behind [`Arena::non_resident`], which
    /// the sparse residency of a PRT texture (`images/sparse`) turns into units. The default finds them from `non_resident` alone by halving
    /// (`arena::non_resident_spans_by`), so it agrees with it for every range of one byte or more; an arena that holds the spans answers directly
    /// (`arena::non_resident_spans_of`).
    fn non_resident_spans(&self, r: GuestRange) -> Vec<(u64, u64)> {
        super::arena::non_resident_spans_by(r, &|x| self.non_resident(x))
    }
    /// Whether any byte of `r` lies inside a partially-resident-texture aperture (`sceKernelSetPrtAperture`): memory the game may unmap later, so an
    /// image over it can have non-resident bytes at any time, even when none is non-resident now (`images/sparse/attempt`, the late unmap). The
    /// default says no: a replay's residency is the save's frame-start state and never moves (`Host::sparse_follows_map_log`), so no later unmap
    /// reaches an image there.
    fn prt_region(&self, _r: GuestRange) -> bool {
        false
    }
    /// A sparse replay can use file evidence for a range only when no
    /// unordered map change could affect that range in the selected run.
    fn unordered_sparse_map(&self, _r: GuestRange, _depth: bool) -> bool {
        false
    }
    fn saved_sparse_log(&self) -> Option<&dyn super::super::images::sparse::feed::MapLog> {
        None
    }
    /// The parts of `r` recorded device work wrote (each cut to `r`): what a read back of `r` into the CPU view replaces.
    /// `--run-all` names the draws that read them. Empty by default.
    fn gpu_written_pieces(&self, _r: GuestRange) -> Vec<(u64, u64)> {
        Vec::new()
    }
    /// A dword recorded device work wrote that a proven copy (`copyproof.rs`) made from memory the walk holds: the address of the
    /// dword it was copied from, as long as nothing wrote the destination or the source since. None by default (an arena that
    /// keeps no such record), and for a dword no proof covers.
    fn forward_source(&self, _addr: u64) -> Option<u64> {
        None
    }
    /// Whether the range was written by recorded device work and every written part of it is a proven copy (`forward_source`).
    fn forwarded(&self, _r: GuestRange) -> bool {
        false
    }
    /// The dispatch just recorded stores what `c` names: its destination is, from here, the words of its source.
    fn set_forward(&self, _c: &crate::gpu::native_frame::copyproof::Copied) {}
    /// A stamp that grows with every change to what [`Arena::read`], [`Arena::save_hole`] and the other reads of this
    /// arena return, taken before a reader reads (see `arena::PageVersions`). None: this arena keeps none, and nothing is
    /// remembered over its reads.
    fn content_stamp(&self) -> Option<u64> {
        None
    }
    /// Whether none of the ranges (start, length) a reader tried to read changed after `stamp` (a [`Arena::content_stamp`]
    /// of this arena), the frame's own change included. Without a stamp: never.
    fn unchanged_since(&self, _ranges: &[(u64, u64)], _stamp: u64) -> bool {
        false
    }
}

/// How a command uses a buffer range or an image; the recorder derives access, stage and layout from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Use {
    /// A shader reads it (sampled image, uniform or storage buffer read, vertex fetch).
    Read,
    /// A shader writes it (storage image or buffer).
    Write,
    /// Colour target of a draw.
    Color,
    /// Depth or stencil target; `write` false for a read-only depth test.
    Depth { write: bool },
    /// Depth or stencil target whose one plane a shader of the draw samples (so it is read-only) while the other plane is written:
    /// `depth_writes` false is a sampled depth plane with stencil written (DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL), true a
    /// sampled stencil plane with depth written (DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL).
    DepthSplit { depth_writes: bool },
    /// Arguments of an indirect draw or dispatch.
    Indirect,
    TransferSrc,
    TransferDst,
}

/// One image use at a rendering boundary. The colour attachment view names
/// one mip level (zero unless the draw's CB_COLORn_VIEW.MIP_LEVEL says otherwise) and exactly the layers the next instance loads, stores or resolves.
#[derive(Clone, Copy)]
pub struct ImageUse {
    pub image: vk::Image,
    pub aspect: vk::ImageAspectFlags,
    pub usage: Use,
    pub intent: super::barrier::ImageIntent,
}

impl ImageUse {
    pub fn new(image: vk::Image, aspect: vk::ImageAspectFlags, usage: Use) -> Self {
        Self { image, aspect, usage, intent: super::barrier::ImageIntent::Preserve }
    }

    pub fn color(image: vk::Image, range: (u32, u32)) -> Self {
        Self::color_level(image, 0, range)
    }

    /// A colour attachment of level `level` of the image's chain (CB_COLORn_VIEW.MIP_LEVEL), layers `(first, count)`.
    pub fn color_level(image: vk::Image, level: u32, (first, count): (u32, u32)) -> Self {
        Self {
            image, aspect: vk::ImageAspectFlags::COLOR, usage: Use::Color,
            intent: super::barrier::ImageIntent::ColorAttachment { level, first, count, general: false },
        }
    }

    /// The depth and stencil attachment's use of an instance that also samples other cells of the image (`DepthForm::General`): GENERAL.
    pub fn depth_general(image: vk::Image, aspect: vk::ImageAspectFlags) -> Self {
        Self { image, aspect, usage: Use::Depth { write: true }, intent: super::barrier::ImageIntent::DepthGeneral }
    }

    /// The depth and stencil attachment's use of an instance whose draws read a plane on the cell they render into, on a device without
    /// `unifiedImageLayouts` (`DepthForm::LoopOptimal`): ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT.
    pub fn depth_loop_optimal(image: vk::Image, aspect: vk::ImageAspectFlags) -> Self {
        Self { image, aspect, usage: Use::Depth { write: true }, intent: super::barrier::ImageIntent::DepthLoopOptimal }
    }

    /// This colour attachment use with its image held in ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT (`ImageIntent::ColorLoopOptimal`); any other use is
    /// unchanged. Applied after [`ImageUse::shared`].
    pub fn loop_optimal(mut self) -> Self {
        if let super::barrier::ImageIntent::ColorAttachment { level, first, count, .. } | super::barrier::ImageIntent::ColorLoopOptimal { level, first, count } = self.intent {
            self.intent = super::barrier::ImageIntent::ColorLoopOptimal { level, first, count };
        }
        self
    }

    /// This use with its image held in GENERAL: a colour attachment of an image the draw also samples or stores to on other cells (levels or
    /// layers). Any other use is unchanged.
    pub fn shared(mut self) -> Self {
        if let super::barrier::ImageIntent::ColorAttachment { level, first, count, .. } = self.intent {
            self.intent = super::barrier::ImageIntent::ColorAttachment { level, first, count, general: true };
        }
        self
    }
}

/// Lane A: records the frame's work into one `VkQueue`, in walk order.
///
/// `buffer_use` and `image_use` order a command after earlier uses in this recorder only; earlier recorders are
/// joined at submit. A consumer never keeps `cmd()` across calls; no consumer state outlives
/// `DrawConsumer::close` except Send+Sync caches. `read_back` belongs to the walk, ends a segment, and consumers do
/// not call it: a descriptor word a shader of the frame wrote is followed on the device (`resolve.rs`), or a hole is named.
pub trait Recorder {
    fn begin_resource_operation(
        &mut self, at: super::super::compute::At, ordinal: u32,
    ) -> Result<super::super::resource::Operation, &'static str> {
        self.write_claims()?.operation(at, ordinal)
    }

    fn defer_lookup(
        &mut self, _lookup: super::super::resolve::validation::DeferredLookup,
    ) -> Result<(), &'static str> {
        Err("lookup_publication_unavailable")
    }

    /// B supplies independent per-output reservations on the live recorder.
    /// Unsupported recorders must refuse, never manufacture a receipt.
    fn write_claims(&mut self) -> Result<&mut dyn resource::WriteClaims, &'static str> {
        Err("resource_write_claims_unavailable")
    }
    /// A color attachment is allowed to name the contents of a byte range only
    /// through the exact use that opened this rendering instance.
    fn color_claim(&self) -> Option<vk::Image> { None }
    fn has_color_claim(&self, image: vk::Image) -> bool { self.color_claim() == Some(image) }
    fn publish_resource_writes(
        &mut self,
        _writes: &mut Vec<resource::RecordedWrite>,
        _validation: Option<&dyn resource::LookupValidation>,
        _ids: &mut Vec<resource::VersionId>,
    ) -> Result<(), &'static str> {
        Err("resource_write_publication_unavailable")
    }
    fn write_image_stamps(&mut self, _claim: resource::Claim, _home: u64, _layer: u64) -> Result<(), &'static str> {
        Err("write_image_stamp_unproven")
    }
    /// Before the command's draw or dispatch, enter the ordered image
    /// initialization path. Return the ordinal for this bind's clear.
    fn begin_texture_lifetime(&mut self, _at: At) -> Result<u32, &'static str> {
        Err("resource_lifetime_order_unavailable")
    }
    /// Confirm the transaction actually published its issued clear receipts.
    fn finish_texture_lifetime(&mut self, _bound: bool) -> Result<(), &'static str> {
        Ok(())
    }
    fn reserve_color(&mut self, _cb: vk::CommandBuffer, _surface: Surface, _range: GuestRange) {}
    fn reserved_color(&self, _surface: Surface) -> bool { false }
    fn reserve_cell(&mut self, _cb: vk::CommandBuffer, _surface: Surface, _index: u32, _range: GuestRange, _count: u32) {}
    fn reserved_view(&self, _surface: Surface, _layers: (u32, u32)) -> bool { false }
    fn recorded_cell(&mut self, _cb: vk::CommandBuffer, _surface: Surface, _index: u32, _range: GuestRange, _layer: u64, _home: u64) {}
    fn publish_arena_word(&mut self, _fill: RecordedFill, _home: u64) {}
    fn fill_start(&self) -> Option<FillStart> { None }
    fn recorded_fill(&self, _start: FillStart, _cb: vk::CommandBuffer, _buffer: BufRef, _range: GuestRange) -> Option<FillPoint> { None }

    /// The executed-write index exists only on the WhatIf replay recorder.
    fn writer_log(&self) -> Option<&super::allwhy::writer_log::WriterFences> { None }

    /// The open command buffer; B and G record their commands into it. May change after a read back.
    fn cmd(&mut self) -> vk::CommandBuffer;
    /// A number that is another one each time the command buffer is begun again (after a submit): what a command buffer's
    /// bindings are valid for. Constant by default (a recorder that never submits).
    fn recording(&self) -> u64 {
        0
    }
    /// A number that grows with each write to a buffer the recorder was asked to order (every `buffer_use` that writes, so every
    /// CP write, fill and copy and every command that writes a buffer): equal at two points of the stream when nothing recorded
    /// between them wrote memory. Resolves of descriptor words are batched across commands only while it holds still.
    fn write_epoch(&self) -> u64 {
        0
    }
    /// Live only. Submit the producer of a pending scalar range before this
    /// command has declared any use. A batch number is never read authority.
    fn submit_pair_source(&mut self, _range: GuestRange) -> Result<Option<u64>, &'static str> { Ok(None) }
    /// One progress observation on this queue only. Never wait for completion.
    fn poll_pair_source(&mut self, _value: u64) -> Result<bool, &'static str> { Ok(false) }
    /// The live recorder may finish a previously submitted, effect-free source.
    fn finish_pair_source(&mut self, value: u64) -> Result<bool, &'static str> {
        self.finish_pair_observed(value).map(|(ready, _)| ready)
    }
    /// The completion result and the actual path taken. A poll alone never claims a wait.
    fn finish_pair_observed(&mut self, value: u64) -> Result<(bool, &'static str), &'static str> {
        self.poll_pair_source(value).map(|ready| (ready, "poll_only"))
    }
    /// Command-time replay probe. An unavailable recorder leaves a named residual.
    fn what_if_transfer_cmd(&self) -> Option<vk::CommandBuffer> {
        None
    }
    /// The resolver's job budget for the optional replay picture batch.
    fn picture_resolve_jobs(&self) -> Option<usize> {
        None
    }
    /// Starts a picture resolver batch in the buffer recycled after the last fence.
    fn begin_picture_resolve(&mut self) -> Result<u64, &'static str> {
        unreachable!("only the picture recorder supplies a job budget")
    }
    fn begin_picture_resolve_sealed(
        &mut self, _visits: &mut super::allwhy::what_if::wifimg::Visits,
    ) -> Result<u64, &'static str> {
        self.begin_picture_resolve()
    }
    fn wait_picture_resolve(&mut self) -> Result<(), &'static str> {
        unreachable!("only the picture recorder supplies a job budget")
    }
    fn wait_picture_resolve_sealed(
        &mut self, _: &mut super::allwhy::what_if::wifimg::Visits,
    ) -> Result<(), &'static str> {
        self.wait_picture_resolve()
    }
    /// Declares the next command's use of a range: a barrier is recorded if an earlier command wrote it (or now
    /// writes what an earlier one read). Not inside a rendering instance.
    fn buffer_use(&mut self, b: BufRef, u: Use);
    /// Whether [`Recorder::buffer_use`] of this range and use would record a barrier now (a pure query: nothing is
    /// noted). A barrier cannot sit inside a rendering instance: a draw whose only new uses would need none stays
    /// in the open instance. The default says "yes" (the safe answer: the instance ends and begins again).
    fn would_barrier(&self, _b: BufRef, _u: Use) -> bool {
        true
    }
    /// The same for an image (the whole `aspect` of it); also moves it to the layout `u` needs.
    fn image_use(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, u: Use);
    /// Declares a rendering boundary's image uses together, outside rendering.
    fn image_uses(&mut self, uses: &[ImageUse]) {
        for &ImageUse { image, aspect, usage, .. } in uses {
            self.image_use(image, aspect, usage);
        }
    }
    /// Replay records on the main graphics/compute family. Live uses the recording slot's family.
    fn graphics_queue(&self) -> bool { true }
    /// Whether a copy of `aspect` into an image can be recorded now. Replay and every graphics queue: yes (`graphics_queue`). A live compute queue:
    /// yes for a colour aspect; for DEPTH or STENCIL (VUID-vkCmdCopyBufferToImage-commandBuffer-07739: the pool's family needs GRAPHICS) only inside a
    /// map-work scope (`side_scope_begin`) on a device that offers graphics side batches (`submit::side`): the call opens one, and every command up
    /// to `side_scope_end` is recorded into it, ordered between the queue's batches by timeline semaphores.
    fn graphics_for(&mut self, _aspect: vk::ImageAspectFlags) -> bool { self.graphics_queue() }
    /// Whether graphics-only work (a depth or stencil clear, a multisample depth or stencil copy, a render pass: Vulkan, the pool "must support
    /// VK_QUEUE_GRAPHICS_BIT operations", VUID-vkCmdClearDepthStencilImage-commandBuffer-cmdpool, VUID-vkCmdBeginRendering-commandBuffer-cmdpool,
    /// VUID-vkCmdCopyImage-commandBuffer-12449) can be recorded: now, or in a scope the caller opens (`graphics_scoped`). Replay and every graphics
    /// queue: yes (`graphics_queue`). A live compute queue: yes only where the device offers graphics side batches (`submit::side`). It opens nothing.
    fn graphics_work_offered(&self) -> bool { self.graphics_queue() }
    /// Makes graphics-only work recordable: on a live compute queue inside a scope (`side_scope_begin`) with side batches offered it opens one
    /// (once per scope, `graphics_for`'s side batch), and every command up to `side_scope_end` is recorded into it. False: it cannot be (the
    /// caller names its own refusal; a failure of the queue is in `failed`). A graphics queue and a replay recorder: `graphics_queue`, nothing opens.
    fn graphics_work(&mut self) -> bool { self.graphics_queue() }
    /// A map-work scope begins (`apply_map_work`, the fill of a new image): depth or stencil copies may use a graphics side batch until it ends.
    fn side_scope_begin(&mut self) {}
    /// The outermost map-work scope ends: an open graphics side batch is closed and queued. Err: it could not be (named).
    fn side_scope_end(&mut self) -> Result<(), &'static str> { Ok(()) }
    /// Take the command buffer at an out-of-rendering boundary and invalidate
    /// any graphics state cached by the next caller of `recording`.
    fn graphics_utility_cmd(&mut self) -> vk::CommandBuffer { self.cmd() }
    /// Emit a color transfer clear after the caller transitions the image.
    fn clear_color_image(&mut self, cmd: vk::CommandBuffer, image: vk::Image, range: vk::ImageSubresourceRange, value: vk::ClearColorValue) {
        unsafe { crate::gpu::vk::ctx().device.cmd_clear_color_image(cmd, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &value, &[range]) };
    }
    /// Emit a transfer clear after the caller admits the queue and transitions the image.
    /// VUID-vkCmdClearDepthStencilImage-commandBuffer-cmdpool: the pool "must support VK_QUEUE_GRAPHICS_BIT operations".
    fn clear_depth_stencil_image(&mut self, cmd: vk::CommandBuffer, image: vk::Image, range: vk::ImageSubresourceRange, value: vk::ClearDepthStencilValue) {
        unsafe { crate::gpu::vk::ctx().device.cmd_clear_depth_stencil_image(cmd, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &value, &[range]) };
    }
    /// Declare a transfer that will fully initialize the named aspects and subresources before any read.
    fn image_initialize(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, _init: super::barrier::Initialize) {
        self.image_use(image, aspect, Use::TransferDst);
    }
    fn depth_attachment_clear(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, u: Use) {
        self.image_use(image, aspect, u);
    }
    fn depth_image_created(&mut self, _image: vk::Image, _range: super::barrier::Subresources, _compatible: bool, _initial: Option<super::barrier::Held>) {}
    fn depth_image_initial(&self, _image: vk::Image) -> Option<super::barrier::Held> { None }
    fn depth_copy_locations_offered(&self, _image: vk::Image, _caps: crate::gpu::native_pass::direct::device::Capabilities) -> bool { true }
    fn depth_pattern_check(&self, _image: vk::Image, _range: super::barrier::Subresources, _pattern: super::barrier::Held, _evidence: super::barrier::ClearEvidence) -> Result<Option<f32>, &'static str> { Ok(None) }
    fn depth_image_cleared(&mut self, _image: vk::Image, _init: super::barrier::Initialize, _depth: Option<f32>) {}
    fn depth_image_rendered(&mut self, _image: vk::Image, _range: super::barrier::Subresources, _pattern: super::barrier::Held, _written: vk::ImageAspectFlags) {}
    fn depth_image_copied(&mut self, _src: vk::Image, _dst: vk::Image, _range: super::barrier::Subresources) {}
    /// CP ops at their packet: WRITE_DATA and labels (words), COPY_DATA and DMA_DATA (copy), DMA fills (fill).
    fn cp_write(&mut self, dst: BufRef, words: &[u32]) -> Result<(), &'static str>;
    fn cp_copy(&mut self, src: BufRef, dst: BufRef) -> Result<(), &'static str>;
    fn cp_fill(&mut self, dst: BufRef, value: u32) -> Result<(), &'static str>;
    /// Submits everything recorded, waits its fence, and copies `src` back to the CPU: the words shaders wrote
    /// (wait words, the display buffer). Costs one submit and one wait each call.
    fn read_back(&mut self, src: BufRef, out: &mut [u8]) -> Result<(), &'static str>;
    /// Submits everything recorded and waits for it, so that memory the recorded work only needed until the GPU had read it can
    /// be freed (`ImageStore::settled`). Called by the walk between two commands, outside a rendering instance, when the image
    /// store holds more than its budget (`sched.rs` `HELD_BUDGET`). A recorder that never submits does nothing.
    fn settle(&mut self) -> Result<(), &'static str> {
        Ok(())
    }
    /// Replay test tool (`--compare-gimg`): the image just made at guest `base` holds its first contents (the recorded clear or
    /// upload); records a copy of all its levels and layers into a snapshot of the frame-start state (`VkRecorder::read_snapshot`).
    /// Nothing by default and without the tool.
    #[allow(clippy::too_many_arguments)]
    fn frame_start_snapshot(&mut self, base: u64, image: vk::Image, format: vk::Format, aspect: vk::ImageAspectFlags, width: u32, height: u32, levels: u32, layers: u32) {
        let _ = (base, image, format, aspect, width, height, levels, layers);
    }
    /// The command just recorded reads memory that no range names (a buffer a resolver kernel found by an address): the next
    /// write the recorder is asked for waits for it. Nothing by default.
    fn read_unbounded(&mut self) {}
    /// The command just recorded may have written any byte of guest memory (a store through a descriptor the resolver kernel
    /// decoded on the device: its range is on the device only). Vulkan: a write is visible to a later access only through a
    /// memory dependency whose source scope includes it, and no buffer range names this one, so the next use of any buffer or
    /// image, and the next resolve, starts with one global barrier (shader write to every later access). The device bytes are no
    /// longer the save's anywhere (`take_dirty`: the next frame sends the saved blocks again). `follow`: the CPU view of the arena
    /// is stale everywhere from here (`Written`: a descriptor word read from it is followed on the device); false in `--run-all`,
    /// where the unrun book's unknown writer taints the later reads instead. Nothing by default.
    fn write_unbounded(&mut self, _follow: bool) {}
    /// The command about to be recorded samples, loads or stores an image whose descriptor a shader wrote: no command names it, so no
    /// image use is declared for it and no image barrier can come from the recorder's own state. Whether one global memory
    /// barrier or a layout change is owed first: an image was written (attachment, storage or transfer) since the last global memory
    /// barrier, or an image a descriptor can name rests in a layout its descriptor does not name. `storage`: the command stores to
    /// (or loads as a storage image) a descriptor a shader wrote, which must name `GENERAL`. A pure query; false by default.
    fn would_sync_unbounded_images(&self, _storage: bool) -> bool {
        false
    }
    /// Records what [`Recorder::would_sync_unbounded_images`] says is owed (every earlier write visible to every later read, every
    /// image a descriptor can name in the layout its descriptor names), outside a rendering instance. Called before the command
    /// declares its own uses. Nothing by default.
    fn sync_unbounded_images(&mut self, _storage: bool) {}
    /// A live recorder that could not open its command buffer (the queue's ring stayed full, the device is lost): the name
    /// of the last such failure since this was last asked (it is taken), asked once per dispatch after [`Recorder::cmd`].
    /// Nothing was recorded then, and a consumer refuses by this name. A replay's recorder never fails that way.
    fn failed(&self) -> Option<&'static str> {
        None
    }
}

/// Runs `work` inside a scope in which graphics-only work of a compute queue may use a graphics side batch (`Recorder::graphics_work`, opened by
/// the first command that needs it, closed with the scope). Nested scopes join the outermost one's batch. The work's refusal wins; else the
/// close's. Cost: two trait calls on a graphics queue or a replay; on a compute queue that records graphics-only work, one batch split.
pub fn graphics_scoped<T>(rec: &mut dyn Recorder, work: impl FnOnce(&mut dyn Recorder) -> Result<T, &'static str>) -> Result<T, &'static str> {
    rec.side_scope_begin();
    let done = work(&mut *rec);
    let closed = rec.side_scope_end();
    match (done, closed) {
        (Ok(v), Ok(())) => Ok(v),
        (Err(why), _) | (Ok(_), Err(why)) => Err(why),
    }
}

pub(in crate::gpu::native_frame) mod ordered_args;

/// Probe-only. First stamps survive flips. The parallel stamp vector has
/// exactly the lifetime of the current-flip log used by the command detail.
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct LiveSources {
    pub first: FirstWriters,
    /// Texture memory checks ignore refused image writes. Keep their buffer history separate.
    pub first_buffer: FirstWriters,
    /// The newest publication over each byte, which survives a flip as `first` does. Filled by `Unrun::absorb` from the stamps
    /// pushed for the delta's entries just before it.
    pub last: LastWriters,
    pub stamps: Vec<u64>,
}

/// Evidence at the point a live read was blocked. Unlike the current-flip command
/// number, the first range stamp survives a flip as long as coverage does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveRead {
    pub range: GuestRange,
    pub first: Option<u64>,
    pub detail_stamp: Option<u64>,
    pub unknown: Option<u64>,
    pub known: bool,
}

/// Probe-only observation from the guard that rejected a texture's memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) struct LiveTextureMemory {
    pub range: GuestRange,
    pub buffer_overlap: bool,
    pub first_buffer_stamp: Option<u64>,
    pub unknown: bool,
    pub ranged: bool,
}

/// What the walk skipped that may have written guest memory: a command a consumer skipped (or could not record)
/// notes here the ranges it would have written, from its prepared stages and registers (no execution needed). Only
/// a command whose ranges truly cannot be known raises `unknown` (and says why in `why`). A later command that reads
/// memory such a command may have written (a vertex or index buffer, a texture, an indirect draw's argument records
/// and culled index buffer, a dispatch's buffers) cannot be proven and refuses by name. Owners: the walk
/// (`sched.rs`) holds it; consumers add to it through [`Ctx::unrun`].
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct Unrun {
    /// Present while a live dispatch with indirect arguments or a live draw is being considered (only their indirect argument and
    /// count reads ask it, `UnrunBook::covers_indirect`).
    pub(in crate::gpu::native_frame) live_indirect_slot: Option<usize>,
    /// The live book's exact same-queue argument replacement evidence.
    pub(in crate::gpu::native_frame) ordered_args: Option<Box<ordered_args::OrderedArgs>>,
    /// Live diagnostics only. On the shared book, the first unknown stamp since flip.
    /// On a call's delta, the stamp observed with a refusal count, never a command id.
    pub live_first_rseq: Option<u64>,
    pub live_count_detail: bool,
    /// Complete list supplied by the dispatch or draw after booking every
    /// possible output in ResourceHistory. The shared book holds its stamp.
    pub(in crate::gpu::native_frame) destination_set: Option<(At, usize)>,
    pub(in crate::gpu::native_frame) destinations: std::collections::BTreeMap<At, LiveDestination>,
    /// Opt-in live diagnostics. The shared book holds the stamp index. A call's
    /// delta holds its first blocked read, written by a shared BookRef.
    pub live_sources: Option<Box<LiveSources>>,
    pub live_read: std::sync::OnceLock<LiveRead>,
    /// Set with `live_read`: the newest refused publication over the same bytes. `live_read.first` names the oldest writer and
    /// `detail_stamp` only the current flip's log, so a later producer that overwrote the range in an earlier flip is named only here.
    pub live_latest: std::sync::OnceLock<LiveLatest>,
    pub(in crate::gpu::native_frame) live_texture_memory: std::sync::OnceLock<LiveTextureMemory>,
    /// First unread store descriptor word covered by a known skipped write.
    pub live_blocked_store: Option<u64>,
    /// Skipped commands that may have written anywhere (their written ranges are not known).
    pub unknown: u64,
    /// The same, by cause (a stable name each).
    pub why: std::collections::BTreeMap<&'static str, u64>,
    /// The cause of the first one (every later read follows it).
    pub first: Option<&'static str>,
    /// Ranges a skipped command is known to have written (not recorded on the device): buffer ranges and CP ops.
    pub ranges: super::arena::RangeSet,
    /// Memory of images a skipped command would have written (targets and storage images). Buffer-like reads check
    /// it; a texture read is checked against the image store's own record of the surface (by base) instead.
    pub images: super::arena::RangeSet,
    /// The number (`At::seq`) of the command the walk is at: the command a `note` or `note_image` is made for. [`Unrun::NO_CMD`]
    /// for a CP write, fill or copy (no command of the consumers).
    pub cmd: u64,
    /// Each noted range with the command that noted it: (start, end, command, whether it is an image's memory). The replay's
    /// reports and `roots` read it (a pass over the log); `writer` answers from `earliest` instead.
    pub log: Vec<(u64, u64, u64, bool)>,
    /// The lowest command that noted each byte of the log, as disjoint segments: what `writer` answers from, in the time of a
    /// search of the segments the range meets (not of the commands before it in the flip).
    pub earliest: FirstWriters,
    /// The replay runs every command it can (`--run-all`): input data nothing proved taints a command instead of refusing it.
    /// G487: this flag now means the test stand-ins (zero words for arena gaps, the lax compute store, diagnostic colour loads,
    /// the instance slot from the packet), the switch-off of live features and the replay's transitive taint ONLY. Whether a
    /// missing proof refuses or taints is [`BookRef::carry`]; whether a tainted command publishes its writes is
    /// [`UnrunBook::publishes_tainted`].
    pub run_all: bool,
    /// The commands that raised an unknown writer (the first `Unrun::MAX_UNKNOWN_LOG`), for the roots of a taint.
    pub unknown_cmds: Vec<u64>,
    /// fixlive5b: where the commands that raised an unknown writer with a bounded reach could have written (`Unrun::raise_with`): the guest span of the
    /// buffer or pointer they store through, as far as the game's own GPU-visible mapping runs (`ptrext::pointer_extent`, G391). Only a live call's delta reads it
    /// (the image store's `void_unknown`); `absorb` does not carry it. It is not an exact write range: it starts at the base (a store below it is not excluded)
    /// and the callers keep only `PointerBind::len`, not its engine-side `cut`. So `covers*` never answer from it and an unknown writer stays a blanket one.
    pub reach: super::arena::RangeSet,
    /// How many of `unknown` had no bounded reach (every `raise` that is not `raise_with(.., true)`): while it is zero on a call's delta, that call knows
    /// where its unknown writers could have written. The shared book is not told (`absorb` carries neither this nor `reach`).
    pub unbounded: u64,
    /// Commands that ran and wrote guest memory the CPU cannot bound (a store through a descriptor a shader of the frame wrote,
    /// `Unrun::device_ranged`): the device holds what they wrote, the CPU view does not. Their reach is the whole arena (the
    /// arena records no protection of a mapping), so a word the CPU reads after one is followed on the device
    /// (`Guest::gpu_written`) and a texture built from memory after one is refused (`covers_memory`).
    pub ranged: u64,
    /// The first `Unrun::MAX_UNKNOWN_LOG` of them (`At::cmd` keys), for the roots of a refusal.
    pub ranged_cmds: Vec<u64>,
    /// The taint book of the run (see `taint.rs`).
    pub taint: super::taint::Taint,
    /// Replay test tool (`--compare-gimg`), None otherwise: what each command the walk met is (`CmdNote`), by command key. Nothing
    /// reads it but the comparison table; a live engine and a plain replay never set it.
    pub notes: Option<std::collections::BTreeMap<u64, CmdNote>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) struct LiveDestination {
    pub stamp: u64,
    pub slot: usize,
    pub runs: Option<Vec<resource::Backing>>,
}

impl Unrun {
    fn destination_hits(
        &self, range: GuestRange,
        mut visit: impl FnMut(&LiveDestination),
    ) {
        if self.destinations.is_empty() { return; }
        let mut current = None;
        for destination in self.destinations.values() {
            let Some(runs) = &destination.runs else {
                visit(destination);
                continue;
            };
            let snapshot = current.get_or_insert_with(|| {
                let map = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
                let end = resource::checked_end(range).ok()?;
                let runs = crate::mem::resource_backing_runs(map, range)?;
                let mut at = range.base;
                for run in &runs {
                    let bytes = run.guest_range();
                    if bytes.base != at { return None; }
                    at = resource::checked_end(bytes).ok()?;
                }
                (at == end).then_some(runs)
            });
            if snapshot.as_ref().is_none_or(|current| current.iter().any(|run| {
                runs.iter().any(|candidate| match (candidate.storage, run.storage) {
                    (resource::Storage::Direct(_), resource::Storage::Owned { .. })
                    | (resource::Storage::Owned { .. }, resource::Storage::Direct(_)) => false,
                    _ => candidate.overlaps(*run).unwrap_or(true),
                })
            })) {
                visit(destination);
            }
        }
    }

    pub(in crate::gpu::native_frame) fn destination_stamp(&self, range: GuestRange, include_unbounded: bool) -> Option<u64> {
        let mut oldest = None;
        self.destination_hits(range, |writer| {
            if include_unbounded || writer.runs.is_some() {
                oldest = Some(oldest.map_or(writer.stamp, |stamp: u64| stamp.min(writer.stamp)));
            }
        });
        oldest
    }

    fn blanket_destinations(&self) -> u64 {
        self.destinations.values().filter(|writer| writer.runs.is_none()).count() as u64
    }
}

/// The lowest command that noted each byte: disjoint segments `[start, end)` with that command, kept by splitting at the ends of
/// every note. The answer for a range is the lowest over the segments it meets, which is the lowest over the notes it meets (every
/// note is a union of whole segments). A note costs a search and the segments it covers; an answer a search and the segments the
/// range meets: neither grows with the number of notes before it. (A note with no length meets no byte of its own and only a range
/// that strictly contains its point: those few are kept apart.)
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct FirstWriters {
    /// start -> (end, lowest command)
    seg: std::collections::BTreeMap<u64, (u64, u64)>,
    /// (point, command) of the notes with no length.
    points: Vec<(u64, u64)>,
}

impl FirstWriters {
    /// Notes `[start, end)` made by `cmd`.
    pub fn add(&mut self, start: u64, end: u64, cmd: u64) {
        if start >= end {
            self.points.push((start, cmd));
            return;
        }
        self.split(start);
        self.split(end);
        // The segments inside [start, end) take the lower command; what lies between them is new.
        let mut at = start;
        let mut gaps: Vec<(u64, u64)> = Vec::new();
        for (&s, v) in self.seg.range_mut(start..end) {
            if s > at {
                gaps.push((at, s));
            }
            v.1 = v.1.min(cmd);
            at = v.0;
        }
        if at < end {
            gaps.push((at, end));
        }
        for (s, e) in gaps {
            self.seg.insert(s, (e, cmd));
        }
    }

    /// Cuts the segment that holds `at` strictly inside it into two (both keep its command).
    fn split(&mut self, at: u64) {
        if let Some((&s, &(e, c))) = self.seg.range(..at).next_back() {
            if e > at {
                self.seg.insert(s, (at, c));
                self.seg.insert(at, (e, c));
            }
        }
    }

    /// Live-only first coverage in publication order. Later stamps cannot
    /// lower an earlier stamp. Stop extending at the cap, never discard older
    /// coverage or report a newer stamp as the first for an omitted byte.
    pub(in crate::gpu::native_frame) fn note_source(&mut self, start: u64, end: u64, stamp: u64) {
        if start < end && self.seg.len() < 1 << 17 {
            self.add(start, end, stamp);
        }
    }

    /// The lowest command that noted a byte of `[start, end)` (or a point strictly inside it), if any. A range with no length meets
    /// no byte: None (as `RangeSet::overlaps` says; a read of no bytes has no writer, and no caller asks).
    pub fn min_over(&self, start: u64, end: u64) -> Option<u64> {
        if start >= end {
            return None;
        }
        let mut best: Option<u64> = None;
        let mut take = |c: u64| best = Some(best.map_or(c, |b| b.min(c)));
        if let Some((_, &(e, c))) = self.seg.range(..start).next_back() {
            if e > start {
                take(c);
            }
        }
        for (_, &(_, c)) in self.seg.range(start..end) {
            take(c);
        }
        for &(p, c) in &self.points {
            if p < end && start < p {
                take(c);
            }
        }
        best
    }
}

/// The newest publication over each byte, kept across flips (live probe only). [`FirstWriters`] names who wrote a byte first; a later
/// refused writer over the same bytes is the one whose output the device would have held, and once a flip has cleared the log
/// (`Unrun::source_stamp` reads that log) only this still names it. Publication stamps only grow, so a note replaces what it covers.
/// A note older than something it covers, one past the cap, or one the stamp index lacks cannot be placed: `lost` is then set for good
/// and every answer says so, never an older writer in its place. It changes no verdict: the book's ranges still decide what blocks.
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct LastWriters {
    /// start -> (end, stamp of the newest publication over it)
    seg: std::collections::BTreeMap<u64, (u64, u64)>,
    lost: bool,
}

/// The newest refused publication over a blocked read's bytes (`LastWriters::over`), taken under the guard that blocked it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveLatest {
    pub range: GuestRange,
    /// Stamp of the newest publication that noted a byte of `range`. None: none did, or the index lost track (`complete`).
    pub stamp: Option<u64>,
    /// That publication owns every byte of `range`: no older writer's bytes remain in it. False when only some bytes are its own.
    pub whole: bool,
    /// False once a note could not be placed. `stamp` is then None, not a guess.
    pub complete: bool,
}

impl LastWriters {
    const CAP: usize = 1 << 17;

    /// Notes `[start, end)` as published at `stamp`, replacing every older note it covers.
    pub(in crate::gpu::native_frame) fn note(&mut self, start: u64, end: u64, stamp: u64) {
        if self.lost || start >= end {
            return;
        }
        if self.seg.len() + 3 > Self::CAP || self.newest(start, end).is_some_and(|(newest, _)| newest > stamp) {
            self.mark_lost();
            return;
        }
        self.split(start);
        self.split(end);
        while let Some((&s, _)) = self.seg.range(start..end).next() {
            self.seg.remove(&s);
        }
        self.seg.insert(start, (end, stamp));
    }

    /// The index no longer follows the book: answer nothing from here on.
    pub(in crate::gpu::native_frame) fn mark_lost(&mut self) {
        self.lost = true;
        self.seg.clear();
    }

    fn split(&mut self, at: u64) {
        if let Some((&s, &(e, c))) = self.seg.range(..at).next_back() {
            if e > at {
                self.seg.insert(s, (at, c));
                self.seg.insert(at, (e, c));
            }
        }
    }

    /// The newest stamp over `[start, end)` and whether one stamp owns every byte of it. None when no byte was noted.
    fn newest(&self, start: u64, end: u64) -> Option<(u64, bool)> {
        let left = self.seg.range(..start).next_back().filter(|&(_, &(e, _))| e > start);
        let (mut newest, mut whole, mut at) = (None::<u64>, true, start);
        for (&s, &(e, c)) in left.into_iter().chain(self.seg.range(start..end)) {
            whole &= s <= at && newest.is_none_or(|n| n == c);
            newest = Some(newest.map_or(c, |n| n.max(c)));
            at = e.min(end);
        }
        newest.map(|n| (n, whole && at >= end))
    }

    /// The newest publication over the bytes of `r`.
    pub fn over(&self, r: GuestRange) -> LiveLatest {
        let end = r.base.saturating_add(r.len);
        let found = if self.lost || end <= r.base { None } else { self.newest(r.base, end) };
        LiveLatest { range: r, stamp: found.map(|f| f.0), whole: found.is_some_and(|f| f.1), complete: !self.lost }
    }
}

/// One command of the walk as `--compare-gimg` names it.
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct CmdNote {
    /// The place in the walk's order (0 for the first command met).
    pub order: u64,
    /// `draw` or `dispatch`.
    pub kind: &'static str,
    /// The packet's guest address.
    pub packet: u64,
    /// The program: a draw's pair (code hashes of its stages and the shared store's key), a dispatch's code hash.
    pub program: String,
    /// What the consumer said of the command: `done`, `tainted` or the refusal name.
    pub verdict: String,
}

impl Unrun {
    /// The `cmd` of a note made for a CP operation of the walk itself.
    pub const NO_CMD: u64 = u64::MAX;
    /// How many unknown writers' commands the book lists.
    pub const MAX_UNKNOWN_LOG: usize = 64;

    /// A skipped command whose written ranges cannot be known: any later read may see what it wrote.
    pub fn raise(&mut self, why: &'static str) {
        self.raise_with(why, false);
    }

    /// [`Unrun::raise`] with whether the command's reach was bounded (its spans were added by `note_reach`): the same counters and causes, so a replay's
    /// results are those of `raise`; only `unbounded` differs.
    pub fn raise_with(&mut self, why: &'static str, bounded: bool) {
        if !bounded {
            self.unbounded += 1;
        }
        self.unknown += 1;
        self.first.get_or_insert(why);
        *self.why.entry(why).or_insert(0) += 1;
        if self.unknown_cmds.len() < Self::MAX_UNKNOWN_LOG && !self.unknown_cmds.contains(&self.cmd) {
            self.unknown_cmds.push(self.cmd);
        }
    }

    /// The span `[lo, hi)` an unknown writer of a bounded reach could have written.
    pub fn note_reach(&mut self, lo: u64, hi: u64) {
        self.reach.add(lo, hi);
    }

    /// A command that ran wrote memory the CPU cannot bound. A later texture built from memory is refused (`covers_memory`); the
    /// recorder notes the whole arena as written by the device (`Recorder::write_unbounded`), so a descriptor word read after it is
    /// followed on the device. `--run-all`: it is also an unknown writer, so every later read is tainted as it was when such a
    /// command was skipped.
    pub fn device_ranged(&mut self, why: &'static str) {
        self.ranged += 1;
        if self.ranged_cmds.len() < Self::MAX_UNKNOWN_LOG && !self.ranged_cmds.contains(&self.cmd) {
            self.ranged_cmds.push(self.cmd);
        }
        if self.run_all {
            self.raise(why);
        }
    }

    /// Every command that noted a range meeting `r` (buffer or image), lowest first, once each. The commands that raised
    /// an unknown writer (`unknown_cmds`) are not in it: they may have written anywhere.
    pub fn roots(&self, r: GuestRange) -> Vec<u64> {
        #[cfg(feature = "live5-timing")]
        let _t = super::super::live5time::part(super::super::live5time::Part::Roots);
        let end = r.base.saturating_add(r.len);
        let mut v: Vec<u64> = self.log.iter().filter(|&&(s, e, _, _)| s < end && r.base < e).map(|&(_, _, c, _)| c).collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// The commands whose writes a read of `r` may see: [`Unrun::roots`] and, with an unknown writer on the book, the
    /// commands that raised one.
    pub fn roots_or_unknown(&self, r: GuestRange) -> Vec<u64> {
        let mut v = self.roots(r);
        if self.unknown > 0 {
            v.extend(self.unknown_cmds.iter().copied());
            v.sort_unstable();
            v.dedup();
        }
        v
    }

    /// A skipped command wrote (would have written) this buffer range.
    pub fn note(&mut self, r: GuestRange) {
        #[cfg(feature = "live5-timing")]
        let _t = super::super::live5time::part(super::super::live5time::Part::Note);
        let end = r.base.saturating_add(r.len);
        self.ranges.add(r.base, end);
        self.earliest.add(r.base, end, self.cmd);
        self.log.push((r.base, end, self.cmd, false));
    }

    /// A skipped command would have written this image's memory.
    pub fn note_image(&mut self, r: GuestRange) {
        #[cfg(feature = "live5-timing")]
        let _t = super::super::live5time::part(super::super::live5time::Part::Note);
        let end = r.base.saturating_add(r.len);
        self.images.add(r.base, end);
        self.earliest.add(r.base, end, self.cmd);
        self.log.push((r.base, end, self.cmd, true));
    }

    /// The first command (the lowest number) that noted a range meeting `r`, buffer or image, if any. `Unrun::NO_CMD` when
    /// only a CP operation did.
    pub fn writer(&self, r: GuestRange) -> Option<u64> {
        #[cfg(feature = "live5-timing")]
        let _t = super::super::live5time::part(super::super::live5time::Part::Writer);
        self.earliest.min_over(r.base, r.base.saturating_add(r.len))
    }

    /// Forgets every note (the log and what answers from it); the unknown writers are the caller's.
    pub fn clear_log(&mut self) {
        self.log.clear();
        self.earliest = FirstWriters::default();
        if let Some(index) = &mut self.live_sources {
            index.stamps.clear();
        }
    }

    /// Whether the range may hold something a skipped command wrote (a buffer-like read: vertex, index, indirect
    /// arguments, a shader's buffer).
    pub fn covers(&self, r: GuestRange) -> bool {
        self.writer_coverage::<false>(r).value
    }

    #[inline]
    pub(in crate::gpu::native_frame) fn writer_coverage<const OBSERVE: bool>(&self, r: GuestRange) -> super::super::draw::ProductionCheck<bool> {
        let covered = self.unknown > 0 || self.covers_known(r);
        super::super::draw::ProductionCheck::new::<OBSERVE>("issue/seam.rs::Unrun::writer_coverage", covered, |covered| {
            if *covered { Err("unrun_writer") } else { Ok(()) }
        })
    }

    /// The command-local taint book's verdict for the command being decided: clean when no reason was found for
    /// it. A draw that ran adopts it (`draw.rs::adopt_clean_inputs`); a tainted one keeps its reasons.
    #[inline(always)]
    pub(in crate::gpu::native_frame) fn clean_inputs_predicate<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> bool {
        if self.taint.is_tainted_now() {
            return rdna::decide!(P, evaluation, "draw.native.clean_inputs.tainted", false);
        }
        rdna::decide!(P, evaluation, "draw.native.clean_inputs.clean", true)
    }

    /// [`Unrun::covers`] without the unknown writers: the ranges and images noted so far.
    pub fn covers_known(&self, r: GuestRange) -> bool {
        let end = r.base.saturating_add(r.len);
        self.ranges.overlaps(r.base, end) || self.images.overlaps(r.base, end)
    }

    /// The same for a texture read: an image a skipped command would have written is the image store's to name
    /// (`read_before_write`, by the surface's base), so only the buffer-like writes and the unknown count here.
    pub fn covers_memory(&self, r: GuestRange) -> bool {
        self.unknown > 0 || self.covers_memory_known(r)
    }

    /// Texture-memory coverage from the run-all book before considering a skipped writer with no destination.
    #[inline]
    pub(crate) fn covers_memory_known(&self, r: GuestRange) -> bool {
        self.ranged > 0 || self.ranges.overlaps(r.base, r.base.saturating_add(r.len))
    }
}

impl Unrun {
    /// A live call's notes are made on its own `Unrun` (the delta); this adds them to the shared book in the order they were made. Noting
    /// the same things directly on the shared book gives the same book (a test says so for every field): the log, the ranges, the first
    /// writer of each byte, the unknown writers by cause and the commands that raised them. The taint book and the report notes are not
    /// carried (a live engine reads neither across calls).
    pub fn absorb(&mut self, d: &Unrun) {
        self.absorb_live(d, false);
    }

    pub(in crate::gpu::native_frame) fn absorb_live(&mut self, d: &Unrun, tracked: bool) {
        if !d.log.is_empty() && let Some(index) = &mut self.live_sources {
            // The publisher pushed one stamp per entry of `d.log`, in order, before this call. Any other shape means the stamps
            // do not line up with the entries: the newest-writer index stops answering instead of guessing.
            match index.stamps.len().checked_sub(d.log.len()).filter(|&at| at == self.log.len()) {
                Some(at) => {
                    for (&(start, end, _, _), &stamp) in d.log.iter().zip(&index.stamps[at..]) {
                        index.last.note(start, end, stamp);
                    }
                }
                None => index.last.mark_lost(),
            }
        }
        for &(start, end, cmd, image) in &d.log {
            if image {
                self.images.add(start, end);
            } else {
                self.ranges.add(start, end);
            }
            self.earliest.add(start, end, cmd);
            self.log.push((start, end, cmd, image));
        }
        if !tracked {
            self.unknown += d.unknown;
        }
        for (&k, &v) in &d.why {
            *self.why.entry(k).or_insert(0) += v;
        }
        if self.first.is_none() {
            self.first = d.first;
        }
        for &c in &d.unknown_cmds {
            if self.unknown_cmds.len() < Self::MAX_UNKNOWN_LOG && !self.unknown_cmds.contains(&c) {
                self.unknown_cmds.push(c);
            }
        }
        self.ranged += d.ranged;
        for &c in &d.ranged_cmds {
            if self.ranged_cmds.len() < Self::MAX_UNKNOWN_LOG && !self.ranged_cmds.contains(&c) {
                self.ranged_cmds.push(c);
            }
        }
    }

    /// Index a live call's refused buffer ranges before absorbing its delta.
    pub(in crate::gpu::native_frame) fn note_argument_refusals(&mut self, slot: usize, delta: &Self) {
        if !delta.log.is_empty() {
            let args = self.ordered_args.get_or_insert_with(Default::default);
            for &(start, end, _, image) in &delta.log {
                if !image {
                    args.note(slot, start, end);
                }
            }
        }
        if delta.unknown != 0 && let Some(args) = &mut self.ordered_args {
            args.forget_replacements();
        }
    }

    /// Live diagnostics: the publication stamp of the refused writer a blocked read of `r` names. Otherwise the entry of
    /// the lowest command, as `writer` answers, with publication order breaking queue ties. `latest` (indirect arguments):
    /// the last publication over a byte of the read, the writer whose bytes the device would hold had it run. An older
    /// refused writer it overwrote is not the source. Stamps are publication order, so neither the queue bits of a key nor
    /// a wrapped sequence reorder them. An index that does not hold one stamp per log entry names nothing rather than a
    /// neighbouring entry.
    pub(in crate::gpu::native_frame) fn source_stamp(&self, index: &LiveSources, r: GuestRange, latest: bool) -> Option<u64> {
        let end = r.base.saturating_add(r.len);
        let hits = self.log.iter().zip(&index.stamps).filter(|&(&(s, e, _, _), _)| s < end && r.base < e);
        if !latest {
            return hits.min_by_key(|&(&(_, _, cmd, _), _)| cmd).map(|(_, &stamp)| stamp);
        }
        if index.stamps.len() != self.log.len() {
            return None;
        }
        hits.map(|(_, &stamp)| stamp).max()
    }

    /// Whether the delta added nothing the shared book keeps.
    pub fn adds_nothing(&self) -> bool {
        self.log.is_empty() && self.unknown == 0 && self.ranged == 0
    }

    /// Whether anything is on the book (a note, an unknown writer, a ranged writer).
    pub fn is_empty(&self) -> bool {
        self.log.is_empty() && self.unknown == 0 && self.ranged == 0 && self.ranges.len() == 0 && self.images.len() == 0
    }
}

/// The live engine's unrun book: the shared book behind a read-write lock, and a flag that says whether anything is on it (a read of an
/// empty book takes no lock). Every call of every queue notes on its own delta and publishes it in one write take (`LiveShared::publish`).
#[derive(Default)]
pub struct LiveBook {
    pub book: parking_lot::RwLock<Unrun>,
    nonempty: super::super::lockstat::Flag,
    destination_writers: std::sync::atomic::AtomicBool,
    /// Serializes a refresh of the destination runs. A refresh reads the
    /// resource history with no book lock, then installs under the book lock:
    /// the two are never held together.
    refresh: parking_lot::Mutex<()>,
    pub stats: super::super::lockstat::Locks,
}

impl LiveBook {
    /// The shared book for a query, or None while nothing was ever put on it.
    fn read(&self) -> Option<super::super::lockstat::Timed<'_, parking_lot::RwLockReadGuard<'_, Unrun>>> {
        self.nonempty.get().then(|| self.stats.book_r.read(&self.book))
    }

    pub fn write(&self) -> super::super::lockstat::Timed<'_, parking_lot::RwLockWriteGuard<'_, Unrun>> {
        self.stats.book_w.write(&self.book)
    }

    /// A successful CP fill or streamed immediate write, recorded before any later
    /// command on this slot. This deliberately uses no may-write or CPU overlay.
    pub(in crate::gpu::native_frame) fn replace_arguments(&self, slot: usize, ranges: &[GuestRange], mapping: u64) {
        if ranges.is_empty() || !self.nonempty.get() {
            return;
        }
        let mut book = self.write();
        if book.unknown != 0 {
            return;
        }
        if let Some(args) = &mut book.ordered_args {
            for range in ranges {
                if let Some(end) = range.base.checked_add(range.len) {
                    args.replace(slot, range.base, end, mapping);
                }
            }
        }
    }

    /// A recorded CP copy, before any later command on this slot, wrote every byte of `dst` from `src`. It replaces older refused
    /// arguments as a fill does, but only while no refused or unknown writer of the shared book reaches the source: a copy of bytes a
    /// skipped command may have written carries that dependency instead (`note_copy`, which runs first).
    pub(in crate::gpu::native_frame) fn replace_copied_arguments(&self, slot: usize, src: GuestRange, dst: GuestRange, mapping: u64) {
        if dst.len == 0 || !self.nonempty.get() {
            return;
        }
        let mut book = self.write();
        if book.unknown != 0 || book.covers_known(src) || book.destination_stamp(src, true).is_some() {
            return;
        }
        if let (Some(args), Some(end)) = (&mut book.ordered_args, dst.base.checked_add(dst.len)) {
            args.replace(slot, dst.base, end, mapping);
        }
    }

    pub(in crate::gpu::native_frame) fn refresh_guard(&self) -> parking_lot::MutexGuard<'_, ()> {
        self.refresh.lock()
    }

    /// Booked occurrences the caller wants refreshed, read under the shared lock only.
    pub(in crate::gpu::native_frame) fn destination_ats(&self, affected: impl Fn(At) -> bool) -> Vec<At> {
        if !self.has_destination_writers() { return Vec::new(); }
        self.stats.book_r.read(&self.book).destinations.keys().copied().filter(|&at| affected(at)).collect()
    }

    /// Install the history's current answer. An empty list has retired. An
    /// error keeps the entry as it was, which stays protective.
    pub(in crate::gpu::native_frame) fn install_destinations(
        &self, fresh: Vec<(At, Result<Option<Vec<resource::Backing>>, &'static str>)>,
    ) {
        let mut book = self.write();
        for (at, result) in fresh {
            match result {
                Ok(Some(runs)) if runs.is_empty() => { book.destinations.remove(&at); }
                Ok(runs) => {
                    if let Some(writer) = book.destinations.get_mut(&at) { writer.runs = runs; }
                }
                Err(_) => (),
            }
        }
        self.mark_destinations(!book.destinations.is_empty());
    }

    pub(in crate::gpu::native_frame) fn mark_destinations(&self, pending: bool) {
        self.destination_writers.store(pending, std::sync::atomic::Ordering::Release);
    }

    pub(in crate::gpu::native_frame) fn has_destination_writers(&self) -> bool {
        self.destination_writers.load(std::sync::atomic::Ordering::Acquire)
    }

    pub(in crate::gpu::native_frame) fn look_with_destinations<T>(
        &self,
        bytes: GuestRange,
        mut read_word: impl FnMut() -> (super::super::submit::waits::Book, T),
    ) -> (super::super::submit::waits::Book, T) {
        if !self.has_destination_writers() {
            let read = read_word();
            if !self.has_destination_writers() { return read; }
        }
        // The publisher shares this lock when it replaces the word notes
        // and inserts a destination. Read both parts in one protected view.
        let g = self.stats.book_r.read(&self.book);
        let (mut book, witness) = read_word();
        g.destination_hits(bytes, |writer| {
            if writer.runs.is_none() {
                book.unknown[writer.slot] = book.unknown[writer.slot].max(writer.stamp);
            } else if book.refused.is_none_or(|(stamp, _)| stamp < writer.stamp) {
                book.refused = Some((writer.stamp, writer.slot));
            }
        });
        (book, witness)
    }

    /// Marks the book as holding something (called under the write lock that put it there).
    pub fn mark(&self) {
        self.nonempty.set();
    }

    /// Whether anything was ever put on the book.
    pub fn is_clear(&self) -> bool {
        !self.nonempty.get()
    }
}

/// How a consumer sees the unrun book: a replay's `&mut Unrun`, or a live call's own delta over the shared [`LiveBook`].
enum Kind<'a> {
    None,
    Replay(&'a mut Unrun),
    Live(&'a LiveBook, &'a mut Unrun),
}

/// The unrun book as a consumer sees it. In a replay it is the walk's book, where commands are skipped and a later reader of what they
/// may have written cannot be proven. A live call holds its own delta: its notes go there, and a query asks the shared book (a short read
/// lock, none while the book is clear) and the delta. [`UnrunBook::live`] is no book (`covers*` are false, `unknown` is 0).
pub struct UnrunBook<'a>(Kind<'a>);

/// The book as a query reads it: a plain `Unrun`, or a live call's shared book and delta together. Copyable; the same question gives
/// the answer one book holding both would.
#[derive(Clone, Copy)]
pub enum BookRef<'a> {
    Plain(&'a Unrun),
    Live(&'a LiveBook, &'a Unrun),
}

impl BookRef<'_> {
    /// Capture only a blocked shared read, under the very same guard that
    /// decided it. A descriptor used to enumerate stores ignores unknowns.
    #[inline]
    fn shared_covers(b: &LiveBook, d: &Unrun, r: GuestRange, blanket: bool, indirect_slot: Option<usize>, latest: bool) -> bool {
        b.read().is_some_and(|g| {
            let narrowed = g.destination_stamp(r, blanket);
            let blocked = if blanket { g.covers(r) } else { g.covers_known(r) } || narrowed.is_some();
            if blocked && g.unknown == 0 && narrowed.is_none()
                && let (Some(slot), Some(args), Some(end)) = (indirect_slot, &g.ordered_args, r.base.checked_add(r.len))
                && !g.images.overlaps(r.base, end)
                && args.proves(slot, r.base, end, crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire))
            {
                return false;
            }
            if blocked && let Some(index) = &g.live_sources {
                d.live_read.get_or_init(|| LiveRead {
                    range: r,
                    first: index.first.min_over(r.base, r.base.saturating_add(r.len)),
                    detail_stamp: g.source_stamp(index, r, latest),
                    unknown: if blanket { g.live_first_rseq.or(narrowed) } else { narrowed },
                    known: g.covers_known(r),
                });
                d.live_latest.get_or_init(|| index.last.over(r));
            }
            blocked
        })
    }

    /// See [`Unrun::covers`].
    pub fn covers(&self, r: GuestRange) -> bool {
        match *self {
            BookRef::Plain(u) => u.covers(r),
            BookRef::Live(b, d) => d.covers(r) || Self::shared_covers(b, d, r, true, None, false),
        }
    }

    /// See [`Unrun::covers_known`].
    pub fn covers_known(&self, r: GuestRange) -> bool {
        match *self {
            BookRef::Plain(u) => u.covers_known(r),
            BookRef::Live(b, d) => d.covers_known(r) || Self::shared_covers(b, d, r, false, None, false),
        }
    }

    /// See [`Unrun::covers_memory`].
    pub fn covers_memory(&self, r: GuestRange) -> bool {
        match *self {
            BookRef::Plain(u) => u.covers_memory(r),
            BookRef::Live(b, d) => d.covers_memory(r) || b.read().is_some_and(|g| {
                let possible = g.destination_stamp(r, true).is_some();
                let blocked = g.covers_memory(r) || possible;
                if blocked && let Some(index) = &g.live_sources
                    && let Some(end) = r.base.checked_add(r.len).filter(|&end| end > r.base)
                {
                    d.live_texture_memory.get_or_init(|| {
                        let buffer_overlap = g.ranges.overlaps(r.base, end);
                        LiveTextureMemory {
                            range: r,
                            buffer_overlap,
                            first_buffer_stamp: if buffer_overlap { index.first_buffer.min_over(r.base, end) } else { None },
                            unknown: g.unknown != 0 || possible,
                            ranged: g.ranged != 0,
                        }
                    });
                }
                blocked
            }),
        }
    }

    /// How many notes the book's log holds (a live call: the shared log and the delta's).
    pub fn log_len(&self) -> usize {
        match *self {
            BookRef::Plain(u) => u.log.len(),
            BookRef::Live(b, d) => d.log.len() + b.read().map_or(0, |g| g.log.len()),
        }
    }

    pub fn unknown(&self) -> u64 {
        match *self {
            BookRef::Plain(u) => u.unknown,
            BookRef::Live(b, d) => d.unknown + b.read().map_or(0, |g| g.unknown + g.blanket_destinations()),
        }
    }

    /// The cause of the first unknown writer (a live call: the shared book's, else the call's own).
    pub fn first(&self) -> Option<&'static str> {
        match *self {
            BookRef::Plain(u) => u.first,
            BookRef::Live(b, d) => b.read().and_then(|g| g.first).or(d.first),
        }
    }

    /// Test stand-ins and the replay's transitive taint (`--run-all`): true for a `--run-all` replay only, false for every live
    /// call. G487: it no longer decides whether a missing proof refuses; [`BookRef::carry`] does.
    pub fn run_all(&self) -> bool {
        match *self {
            BookRef::Plain(u) => u.run_all,
            BookRef::Live(..) => false,
        }
    }

    /// G487 carry mode: a command whose input has no proof runs on the inputs as they stand in queue order, and the missing proof
    /// is noted as a taint reason (with its roots) instead of refusing the command. True for every live call and for a `--run-all`
    /// replay, false for a strict replay (a strict replay refuses by the same names as before).
    pub fn carry(&self) -> bool {
        match *self {
            BookRef::Plain(u) => u.run_all,
            BookRef::Live(..) => true,
        }
    }
}

/// Resolved before booking any output. A missing descriptor or veto can only
/// select the original conservative refusal. The raw words also serve the bounded trace.
pub struct SkippedStorageGroup {
    pub generation: u64,
    pub outputs: Vec<(usize, Option<[u32; 8]>)>,
    pub veto: Option<&'static str>,
}

#[test]
fn indirect_read_names_last_refused_writer_of_its_bytes() {
    let r = |base, len| GuestRange { base, len };
    let gfx = |seq: u64| (0xFFFF << 40) | seq;
    let shared = LiveBook::default();
    {
        let mut g = shared.write();
        // Published first: an argument writer over 65 dispatch records. Then a later writer over record 40 only.
        for (cmd, range, stamp) in [(gfx(4752), r(0x7a0, 0x30c), 0x5ea), (gfx(4760), r(0x980, 0xc), 0x5f0)] {
            g.cmd = cmd;
            g.note(range);
            let s = g.live_sources.get_or_insert_with(Default::default);
            s.first.note_source(range.base, range.base + range.len, stamp);
            s.stamps.push(stamp);
        }
        shared.mark();
    }
    let seen = |delta: &Unrun| delta.live_read.get().map(|s| (s.first, s.detail_stamp, s.known));
    // The indirect reader of record 40 names the later writer; the lowest command (4752) wrote bytes it overwrote.
    let mut delta = Unrun::default();
    assert!(UnrunBook::live_call(&shared, &mut delta).covers_indirect(r(0x980, 0xc)));
    assert_eq!(seen(&delta), Some((Some(0x5ea), Some(0x5f0), true)));
    // Record 39 only the first writer covers: it stays named, and the read stays refused.
    let mut delta = Unrun::default();
    assert!(UnrunBook::live_call(&shared, &mut delta).covers_indirect(r(0x974, 0xc)));
    assert_eq!(seen(&delta), Some((Some(0x5ea), Some(0x5ea), true)));
    // Negative control: a plain buffer read of record 40 keeps the lowest-command naming.
    let mut delta = Unrun::default();
    assert!(UnrunBook::live_call(&shared, &mut delta).covers(r(0x980, 0xc)));
    assert_eq!(seen(&delta), Some((Some(0x5ea), Some(0x5ea), true)));
    // A wrapped sequence: a later publication with the lowest key is still the last writer.
    {
        let mut g = shared.write();
        g.cmd = gfx(3);
        g.note(r(0x980, 0x4));
        let s = g.live_sources.as_mut().unwrap();
        s.first.note_source(0x980, 0x984, 0x5f4);
        s.stamps.push(0x5f4);
    }
    let mut delta = Unrun::default();
    assert!(UnrunBook::live_call(&shared, &mut delta).covers_indirect(r(0x980, 0xc)));
    assert_eq!(seen(&delta), Some((Some(0x5ea), Some(0x5f4), true)));
    // Negative control: arguments no refused writer reached are not blocked and name nothing.
    let mut delta = Unrun::default();
    assert!(!UnrunBook::live_call(&shared, &mut delta).covers_indirect(r(0x1000, 0xc)));
    assert_eq!(seen(&delta), None);
    // A log entry without its stamp: still refused, but no neighbouring writer is named.
    {
        let mut g = shared.write();
        g.cmd = gfx(9);
        g.note(r(0x980, 0xc));
    }
    let mut delta = Unrun::default();
    assert!(UnrunBook::live_call(&shared, &mut delta).covers_indirect(r(0x980, 0xc)));
    assert_eq!(seen(&delta), Some((Some(0x5ea), None, true)));
}

/// A publication as `LiveShared::publish_into` makes it: the entry's stamp goes on the index, then the delta is absorbed.
#[cfg(test)]
fn publish_refusal(shared: &LiveBook, slot: usize, range: GuestRange, stamp: u64) {
    let mut delta = Unrun { cmd: stamp, ..Unrun::default() };
    delta.note(range);
    let mut g = shared.write();
    let index = g.live_sources.get_or_insert_with(Default::default);
    index.first.note_source(range.base, range.base + range.len, stamp);
    index.stamps.push(stamp);
    g.note_argument_refusals(slot, &delta);
    g.absorb(&delta);
    drop(g);
    shared.mark();
}

/// What a blocked indirect read of `range` on queue `slot` saw: the verdict, the oldest writer's evidence and the newest's.
#[cfg(test)]
fn indirect_read(shared: &LiveBook, slot: usize, range: GuestRange) -> (bool, Option<LiveRead>, Option<LiveLatest>) {
    let mut delta = Unrun { live_indirect_slot: Some(slot), ..Unrun::default() };
    let blocked = UnrunBook::live_call(shared, &mut delta).covers_indirect(range);
    (blocked, delta.live_read.get().copied(), delta.live_latest.get().copied())
}

#[test]
fn a_later_refused_producer_is_named_across_a_flip_and_the_original_stays_the_first_writer() {
    let r = |base, len| GuestRange { base, len };
    let latest = |range, stamp, whole| Some(LiveLatest { range, stamp, whole, complete: true });
    let shared = LiveBook::default();
    publish_refusal(&shared, 0, r(0x1000, 0x40), 10);
    publish_refusal(&shared, 1, r(0x1010, 0x10), 20);
    shared.write().clear_log();
    // The log is gone, so the current-flip stamp names nothing; the first writer survives and is the overwritten original.
    let (blocked, read, newest) = indirect_read(&shared, 0, r(0x1010, 0x10));
    assert!(blocked);
    let read = read.unwrap();
    assert_eq!((read.first, read.detail_stamp, read.known), (Some(10), None, true));
    assert_eq!(newest, latest(r(0x1010, 0x10), Some(20), true));
    // Only part of the original's bytes were overwritten: the newest names itself, but does not own the whole read.
    let (blocked, _, newest) = indirect_read(&shared, 0, r(0x1000, 0x40));
    assert!(blocked);
    assert_eq!(newest, latest(r(0x1000, 0x40), Some(20), false));
    // Bytes nothing overwrote still name the original, whole.
    let (blocked, _, newest) = indirect_read(&shared, 0, r(0x1030, 0x10));
    assert!(blocked);
    assert_eq!(newest, latest(r(0x1030, 0x10), Some(10), true));
    // Negative control: a read no refusal reached is not blocked and names nothing.
    assert_eq!(indirect_read(&shared, 0, r(0x2000, 0x10)), (false, None, None));
    // A read that runs past the only note still names it, but not as the owner of every byte.
    let shared = LiveBook::default();
    publish_refusal(&shared, 0, r(0x1000, 0x10), 10);
    let (blocked, _, newest) = indirect_read(&shared, 0, r(0x1008, 0x10));
    assert!(blocked);
    assert_eq!(newest, latest(r(0x1008, 0x10), Some(10), false));
}

#[test]
fn the_newest_writer_index_stops_answering_instead_of_naming_an_older_writer() {
    let r = |base, len| GuestRange { base, len };
    let silent = |range| LiveLatest { range, stamp: None, whole: false, complete: false };
    // A note older than one it covers cannot be placed. The ranges still block.
    let shared = LiveBook::default();
    publish_refusal(&shared, 0, r(0x1000, 0x10), 20);
    publish_refusal(&shared, 0, r(0x1004, 0x4), 5);
    let (blocked, read, newest) = indirect_read(&shared, 1, r(0x1000, 0x10));
    assert!(blocked, "losing the index never admits a read");
    assert_eq!(read.map(|s| s.first), Some(Some(5)));
    assert_eq!(newest, Some(silent(r(0x1000, 0x10))));
    // A delta whose stamps were not pushed first (the index lacks them) is lost as well, for later reads of other bytes too.
    let shared = LiveBook::default();
    publish_refusal(&shared, 0, r(0x1000, 0x10), 10);
    {
        let mut delta = Unrun { cmd: 11, ..Unrun::default() };
        delta.note(r(0x3000, 0x10));
        shared.write().absorb(&delta);
    }
    let (blocked, _, newest) = indirect_read(&shared, 1, r(0x1000, 0x10));
    assert!(blocked);
    assert_eq!(newest, Some(silent(r(0x1000, 0x10))));
    // A book that keeps no index (the probe is off) names nothing and blocks as before.
    let shared = LiveBook::default();
    {
        let mut delta = Unrun { cmd: 1, ..Unrun::default() };
        delta.note(r(0x1000, 0x10));
        shared.write().absorb(&delta);
        shared.mark();
    }
    assert_eq!(indirect_read(&shared, 1, r(0x1000, 0x10)), (true, None, None));
    // The cap: past it the index is lost rather than extended with older answers.
    let mut last = LastWriters::default();
    for i in 0..LastWriters::CAP as u64 {
        last.note(i * 0x10, i * 0x10 + 8, i + 1);
    }
    assert_eq!(last.over(r(0, 8)), silent(r(0, 8)));
    let mut last = LastWriters::default();
    last.note(0x100, 0x110, 3);
    assert_eq!(last.over(r(0x100, 0)), LiveLatest { range: r(0x100, 0), stamp: None, whole: false, complete: true });
    assert_eq!(last.over(r(0x100, 0x10)), LiveLatest { range: r(0x100, 0x10), stamp: Some(3), whole: true, complete: true });
}

#[test]
fn an_overwritten_refusal_of_another_queue_still_blocks_after_a_recorded_replacement() {
    let r = |base, len| GuestRange { base, len };
    let args = r(0x4000, 0xc);
    let proves = |shared: &LiveBook, slot| {
        shared.book.read().ordered_args.as_ref().is_some_and(|a| a.proves(slot, args.base, args.base + args.len, 7))
    };
    let shared = LiveBook::default();
    publish_refusal(&shared, 0, args, 10);
    assert!(!proves(&shared, 0), "nothing replaced it yet");
    // A recorded write on the refusing queue, before any later command, replaces it: only that queue is proven.
    shared.replace_arguments(0, &[args], 7);
    assert!(proves(&shared, 0));
    assert!(!proves(&shared, 1));
    // The other queue's refusal over the same bytes is not ordered with that write: the replacement proves nothing about it.
    publish_refusal(&shared, 1, args, 20);
    assert!(!proves(&shared, 0));
    let (blocked, _, newest) = indirect_read(&shared, 0, args);
    assert!(blocked);
    assert_eq!(newest, Some(LiveLatest { range: args, stamp: Some(20), whole: true, complete: true }));
    // Even once that queue records its own replacement, queue 0's older refusal is still an unordered one for it.
    shared.replace_arguments(1, &[args], 7);
    assert!(!proves(&shared, 0));
    assert!(!proves(&shared, 1));
    // An unknown writer is never replaced away.
    let shared = LiveBook::default();
    publish_refusal(&shared, 0, args, 10);
    shared.write().unknown = 1;
    shared.replace_arguments(0, &[args], 7);
    assert!(!proves(&shared, 0));
}

#[test]
fn skipped_storage_group_veto_reads_local_and_shared_before_booking() {
    let shared = LiveBook::default();
    let mut delta = Unrun::default();
    assert_eq!(UnrunBook::live_call(&shared, &mut delta).storage_group_veto(), None);
    delta.unknown = 1;
    assert_eq!(UnrunBook::live_call(&shared, &mut delta).storage_group_veto(), Some("unbounded_writer"));
    delta.unknown = 0;
    {
        let mut g = shared.write();
        g.ranged = 1;
        shared.mark();
    }
    assert_eq!(UnrunBook::live_call(&shared, &mut delta).storage_group_veto(), Some("unbounded_writer"));
    assert_eq!(UnrunBook::live().storage_group_veto(), Some("not_live"));
}

#[test]
fn known_unrun_ranges_stay_exact_and_a_bounded_reach_does_not_narrow_an_unknown_writer() {
    let r = |base, len| GuestRange { base, len };
    let shared = LiveBook::default();
    {
        let mut first = Unrun { cmd: 7, ..Unrun::default() };
        first.note(r(0x2000, 0x40));
        let mut g = shared.write();
        g.absorb(&first);
        shared.mark();
    }
    // Positive: with no unknown writer, only the noted bytes are refused, on the shared book and through a later call.
    let mut delta = Unrun { cmd: 8, ..Unrun::default() };
    let book = UnrunBook::live_call(&shared, &mut delta);
    assert!(book.covers(r(0x203c, 4)) && book.book().unwrap().covers_memory(r(0x2000, 0x40)));
    assert!(!book.covers(r(0x2040, 4)) && !book.covers(r(0x1ffc, 4)), "a neighbour of a known write is not unknown memory");
    assert!(!book.book().unwrap().covers_memory(r(0x9000, 0x100)));
    assert_eq!(book.unknown(), 0);
    // Negative: a writer with only a bounded reach is still a writer of unknown range, on its own delta and after publication.
    let mut bounded = Unrun { cmd: 9, ..Unrun::default() };
    bounded.raise_with("stage_store_pointer", true);
    bounded.note_reach(0x4000, 0x4040);
    assert_eq!(bounded.unbounded, 0);
    assert!(bounded.covers(r(0x9000, 4)) && bounded.covers_memory(r(0x3ff0, 4)), "the reach starts at the base and may be cut: not exact");
    shared.write().absorb(&bounded);
    let mut later = Unrun { cmd: 10, ..Unrun::default() };
    let book = UnrunBook::live_call(&shared, &mut later);
    assert!(book.covers(r(0x9000, 4)) && book.covers_indirect(r(0x9000, 4)) && book.book().unwrap().covers_memory(r(0x9000, 4)));
    assert!(!book.book().unwrap().covers_known(r(0x9000, 4)) && book.book().unwrap().covers_known(r(0x2000, 4)), "known ranges stay answerable beside it");
    let g = shared.book.read();
    assert_eq!((g.unknown, g.unbounded, g.reach.len()), (1, 0, 0), "the shared book keeps no reach to narrow from");
}

/// The cause of the one unknown a command raises ("one command, one unknown: the first thing about it that cannot be bounded") and whether every thing about
/// the command that could not be bounded has a bounded reach (`bounded`, which also put the span on the book at once). A cause with no known base, or whose
/// extent no rule gives, is `get_or_insert`: the command's reach is unbounded.
#[derive(Default, Debug, Clone, Copy)]
pub struct Unknowns {
    first: Option<&'static str>,
    unbounded: bool,
}

impl Unknowns {
    /// A cause with no bound on where it wrote.
    pub fn get_or_insert(&mut self, why: &'static str) {
        self.unbounded = true;
        self.first.get_or_insert(why);
    }

    /// As `*unknown = Some(why)`: the cause is this one, unbounded.
    pub fn set(&mut self, why: &'static str) {
        self.unbounded = true;
        self.first = Some(why);
    }

    /// A cause whose writes lie in `[base, base + extent)` (`extent`: the game's mapping run that holds the base, `ptrext::pointer_extent`, asked only by a live
    /// call; a refused extent, or a replay, leaves the cause unbounded). The span goes on the book now.
    pub fn bounded(&mut self, book: &mut UnrunBook<'_>, why: &'static str, base: u64, extent: impl FnOnce() -> Result<u64, &'static str>) {
        if !book.is_live() {
            return self.get_or_insert(why);
        }
        match extent() {
            Ok(len) if len > 0 => {
                book.note_reach(base, base.saturating_add(len));
                self.first.get_or_insert(why);
            }
            _ => self.get_or_insert(why),
        }
    }

    /// The first cause.
    pub fn cause(&self) -> Option<&'static str> {
        self.first
    }

    /// Whether the cause (if any) has a bounded reach.
    pub fn is_bounded(&self) -> bool {
        self.first.is_some() && !self.unbounded
    }

    /// Raises the one unknown on the book.
    pub fn raise_on(self, book: &mut UnrunBook<'_>) {
        if let Some(why) = self.first {
            book.raise_with(why, !self.unbounded);
        }
    }
}

impl<'a> UnrunBook<'a> {
    /// The replay's book.
    pub fn replay(book: &'a mut Unrun) -> UnrunBook<'a> {
        UnrunBook(Kind::Replay(book))
    }

    /// A live call's book: the shared book and this call's own delta (empty at the start; `Unrun::cmd` is set by the caller).
    pub fn live_call(shared: &'a LiveBook, delta: &'a mut Unrun) -> UnrunBook<'a> {
        UnrunBook(Kind::Live(shared, delta))
    }

    /// No book: every command runs.
    pub fn live() -> UnrunBook<'a> {
        UnrunBook(Kind::None)
    }

    /// The book, in a replay or a live call.
    pub fn book(&self) -> Option<BookRef<'_>> {
        match &self.0 {
            Kind::None => None,
            Kind::Replay(u) => Some(BookRef::Plain(u)),
            Kind::Live(b, d) => Some(BookRef::Live(b, d)),
        }
    }

    /// The part of the book a note goes to: the replay's book, or a live call's delta.
    fn local(&self) -> Option<&Unrun> {
        match &self.0 {
            Kind::None => None,
            Kind::Replay(u) => Some(u),
            Kind::Live(_, d) => Some(d),
        }
    }

    /// A bounded descriptor cannot disprove a different, unbounded writer.
    pub(in crate::gpu::native_frame) fn storage_group_veto(&self) -> Option<&'static str> {
        let Kind::Live(shared, delta) = &self.0 else { return Some("not_live") };
        let unbounded = |b: &Unrun| b.unknown != 0 || b.ranged != 0 || !b.destinations.is_empty();
        if self.run_all() || self.tainted_now() { return Some("substitute"); }
        if unbounded(delta) || shared.read().is_some_and(|g| unbounded(&g)) { return Some("unbounded_writer"); }
        None
    }

    pub(in crate::gpu::native_frame) fn what_if_replay_book(&self) -> &Unrun {
        match &self.0 {
            Kind::Replay(book) => book,
            _ => unreachable!("WhatIf is selected only for saved replay"),
        }
    }

    fn local_mut(&mut self) -> Option<&mut Unrun> {
        match &mut self.0 {
            Kind::None => None,
            Kind::Replay(u) => Some(u),
            Kind::Live(_, d) => Some(d),
        }
    }

    pub fn is_replay(&self) -> bool {
        !matches!(self.0, Kind::None)
    }

    /// Whether the kernels append USE entries (what a GPU-resolved read bound) for the walk's strict check after the frame's fence
    /// (`resolve::strict_check`): a replay only. A live call has no such check, and its entries would only fill the refusal ring.
    pub fn records_uses(&self) -> bool {
        matches!(self.0, Kind::Replay(_))
    }

    /// Skipped commands that may have written anywhere (0 without a book).
    pub fn unknown(&self) -> u64 {
        self.book().map_or(0, |b| b.unknown())
    }

    /// Keep the first unknown writer and the displayed count from one read.
    /// An unstamped count must not fall through to a packet-number lookup.
    pub(in crate::gpu::native_frame) fn refusal_count(&mut self, indirect: bool) -> u32 {
        let n = match &mut self.0 {
            Kind::Live(shared, delta) => {
                let g = shared.read();
                let count = delta.unknown + g.as_ref().map_or(0, |u| u.unknown + u.blanket_destinations());
                if indirect || count > 0 {
                    delta.live_count_detail = true;
                    delta.live_first_rseq = g.as_ref().and_then(|u| u.live_first_rseq);
                }
                count
            }
            Kind::Replay(u) => u.unknown,
            Kind::None => 0,
        };
        n.min(u64::from(u32::MAX)) as u32
    }

    pub(in crate::gpu::native_frame) fn blocked_store_word(&mut self, addr: u64) {
        if let Kind::Live(_, d) = &mut self.0 {
            d.live_blocked_store.get_or_insert(addr);
        }
    }

    /// Opt in only after ResourceHistory has accepted every possible output
    /// of this command, including unbounded entries. Keep the blanket
    /// refusal if the full set is unavailable.
    pub(in crate::gpu::native_frame) fn track_destinations(&mut self, at: At, outputs: usize) {
        if let Kind::Live(_, delta) = &mut self.0 {
            delta.destination_set = Some((at, outputs));
        }
    }

    /// See [`Unrun::raise`]; nothing without a book.
    pub fn raise(&mut self, why: &'static str) {
        if let Some(u) = self.local_mut() {
            u.raise(why);
        }
    }

    /// See [`Unrun::raise_with`]; nothing without a book.
    pub fn raise_with(&mut self, why: &'static str, bounded: bool) {
        if let Some(u) = self.local_mut() {
            u.raise_with(why, bounded);
        }
    }

    /// See [`Unrun::note_reach`]; nothing without a book.
    pub fn note_reach(&mut self, lo: u64, hi: u64) {
        if let Some(u) = self.local_mut() {
            u.note_reach(lo, hi);
        }
    }

    /// Whether this is a live call's book (a live engine decides what an unknown writer could have written; a replay's results are not touched by it).
    pub fn is_live(&self) -> bool {
        matches!(self.0, Kind::Live(..))
    }

    /// See [`Unrun::device_ranged`]; nothing without a book (a live engine runs every command and reads no CPU view of memory).
    pub fn device_ranged(&mut self, why: &'static str) {
        if let Some(u) = self.local_mut() {
            u.device_ranged(why);
        }
    }

    /// See [`Unrun::note`]; nothing without a book.
    pub fn note(&mut self, r: GuestRange) {
        if let Some(u) = self.local_mut() {
            u.note(r);
        }
    }

    /// See [`Unrun::note_image`]; nothing without a book.
    pub fn note_image(&mut self, r: GuestRange) {
        if let Some(u) = self.local_mut() {
            u.note_image(r);
        }
    }

    /// Names the program of the command the walk is at in the `--compare-gimg` table; nothing without a book or without the table.
    /// `text` runs only when the table is on.
    pub fn note_program(&mut self, text: impl FnOnce() -> String) {
        if let Some(u) = self.local_mut() {
            let cmd = u.cmd;
            if let Some(n) = u.notes.as_mut().and_then(|n| n.get_mut(&cmd)) {
                n.program = text();
            }
        }
    }

    /// Whether the replay runs every command it can (`--run-all`); false in a live engine and in a plain replay. G487: this is
    /// the test stand-ins and the replay's transitive taint only; see [`UnrunBook::carry`].
    pub fn run_all(&self) -> bool {
        self.book().is_some_and(|b| b.run_all())
    }

    /// G487: a missing input proof taints the command and it runs, instead of refusing it (see [`BookRef::carry`]). False without
    /// a book (every command runs there anyway) and in a strict replay.
    pub fn carry(&self) -> bool {
        self.book().is_some_and(|b| b.carry())
    }

    /// G487: a tainted command's writes are published like a clean command's (versions, claims, pins). True for a live call only:
    /// a `--run-all` replay books a tainted command's writes as if it had been skipped, as before.
    pub fn publishes_tainted(&self) -> bool {
        self.is_live()
    }

    /// The commands that noted a write meeting `r` (empty without a book).
    pub fn roots(&self, r: GuestRange) -> Vec<u64> {
        match &self.0 {
            Kind::None => Vec::new(),
            Kind::Replay(u) => u.roots(r),
            Kind::Live(b, d) => {
                let mut v = d.roots(r);
                if let Some(g) = b.read() {
                    v.extend(g.roots(r));
                    v.sort_unstable();
                    v.dedup();
                }
                v
            }
        }
    }

    /// The commands whose writes (noted or unknown) a read of `r` may see (empty without a book).
    pub fn roots_or_unknown(&self, r: GuestRange) -> Vec<u64> {
        match &self.0 {
            Kind::None => Vec::new(),
            Kind::Replay(u) => u.roots_or_unknown(r),
            Kind::Live(b, d) => {
                let mut v = d.roots_or_unknown(r);
                if let Some(g) = b.read() {
                    v.extend(g.roots_or_unknown(r));
                    v.sort_unstable();
                    v.dedup();
                }
                v
            }
        }
    }

    /// The roots of every command that raised an unknown writer.
    pub fn unknown_roots(&self) -> Vec<u64> {
        match &self.0 {
            Kind::None => Vec::new(),
            Kind::Replay(u) => u.unknown_cmds.clone(),
            Kind::Live(b, d) => {
                let mut v = d.unknown_cmds.clone();
                if let Some(g) = b.read() {
                    v.extend(g.unknown_cmds.iter().copied());
                }
                v
            }
        }
    }

    /// The taint book (a replay's; a live call's own, which a live engine never reads across calls).
    pub fn taint(&self) -> Option<&super::taint::Taint> {
        self.local().map(|u| &u.taint)
    }

    /// A reason the command being decided is tainted (`--run-all`). Nothing without a book.
    pub fn taint_note(&mut self, kind: &str, addr: u64, roots: &[u64]) {
        if let Some(u) = self.local_mut() {
            u.taint.note(kind, addr, roots);
        }
    }

    /// `--run-all`: the command being decided used a stand-in: the hole it covers and `stand_in:<name>` are both reasons.
    pub fn taint_stand_in(&mut self, s: super::taint::StandIn) {
        self.taint_note(s.hole, s.addr, &[]);
        self.taint_note(&format!("{}{}", super::taint::STAND_IN, s.name), s.addr, &[]);
    }

    pub fn taint_begin(&mut self) {
        if let Some(u) = self.local_mut() {
            u.taint.begin();
        }
    }

    pub fn taint_discard(&mut self) {
        if let Some(u) = self.local_mut() {
            u.taint.discard();
        }
    }

    /// See [`Unrun::clean_inputs_predicate`]; clean without a book (a live engine skips nothing, so nothing taints).
    #[inline(always)]
    pub(in crate::gpu::native_frame) fn clean_inputs<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> bool {
        match self.local() {
            Some(u) => u.clean_inputs_predicate(evaluation),
            None => true,
        }
    }

    /// Whether a reason was found for the command being decided.
    pub fn tainted_now(&self) -> bool {
        self.local().is_some_and(|u| u.taint.is_tainted_now())
    }

    /// The command ran: tainted when reasons were found.
    pub fn taint_finish(&mut self, cmd: u64) -> bool {
        self.local_mut().is_some_and(|u| u.taint.finish(cmd))
    }

    /// A refused, skipped or tainted command wrote (or should have written) `rect` of the surface at `base`.
    pub fn taint_image(&mut self, base: u64, rect: super::taint::Rect) {
        if let Some(u) = self.local_mut() {
            let cmd = u.cmd;
            u.taint.image_note(base, rect, cmd);
        }
    }

    /// The commands that wrote the surface at `base` tainted or not at all (None: none did). A live call knows its own only.
    pub fn image_taint_roots(&self, base: u64) -> Option<Vec<u64>> {
        self.local().and_then(|u| u.taint.image_roots(base))
    }

    /// See [`Unrun::covers`]; false without a book.
    pub fn covers(&self, r: GuestRange) -> bool {
        self.book().is_some_and(|b| b.covers(r))
    }

    /// Indirect dispatch and draw argument reads can follow an exact prior
    /// replacement on the same live queue. A local refusal still vetoes the read.
    /// A blocked read names the last refused publication over its bytes (`Unrun::source_stamp`).
    pub(in crate::gpu::native_frame) fn covers_indirect(&self, r: GuestRange) -> bool {
        match &self.0 {
            Kind::Live(b, d) => d.covers(r) || BookRef::shared_covers(b, d, r, true, d.live_indirect_slot, true),
            _ => self.covers(r),
        }
    }

    /// See [`Unrun::writer`]; none without a book. A live call: the lowest of the shared book's and the delta's.
    pub fn writer(&self, r: GuestRange) -> Option<u64> {
        match &self.0 {
            Kind::None => None,
            Kind::Replay(u) => u.writer(r),
            Kind::Live(b, d) => {
                let a = d.writer(r);
                let s = b.read().and_then(|g| g.writer(r));
                match (a, s) {
                    (Some(a), Some(s)) => Some(a.min(s)),
                    (a, s) => a.or(s),
                }
            }
        }
    }

    /// See [`Unrun::covers_memory`]; false without a book.
    pub fn covers_memory(&self, r: GuestRange) -> bool {
        self.book().is_some_and(|b| b.covers_memory(r))
    }
}

/// Everything a consumer or a store reaches during the walk (one thread; the walk owns them all).
pub struct Io<'a> {
    pub arena: &'a dyn Arena,
    pub rec: &'a mut dyn Recorder,
    pub holes: &'a mut dyn HoleSink,
}

impl Io<'_> {
    pub(crate) fn reserve_resource_output(
        &mut self,
        images: &dyn ImageStore,
        cb: vk::CommandBuffer,
        output: resource::WriteDeclaration,
        bindings: &resource::BindingProof,
    ) -> Result<resource::Claim, &'static str> {
        let mut first = None;
        let mut pieces = Vec::new();
        images.with_aliases(&mut |aliases| aliases.resident(self.arena, output.reach, &mut |_, backing| {
            if let Some(first) = first {
                if pieces.is_empty() {
                    pieces.try_reserve(2).map_err(|_| "write_output_memory")?;
                    pieces.push(first);
                }
                pieces.try_reserve(1).map_err(|_| "write_output_memory")?;
                pieces.push(backing);
            } else {
                first = Some(backing);
            }
            Ok(())
        }))?;
        let first = first.ok_or("resource_missing_backing")?;
        let backing = if pieces.is_empty() { std::slice::from_ref(&first) } else { pieces.as_slice() };
        let claims = self.rec.write_claims()?;
        let claim = claims.declare(output, bindings)?;
        if let Err(why) = claims.reserve(claim, cb, backing) {
            if why != "write_reservation_conflict" {
                claims.cancel(claim)?;
            }
            return Err(why);
        }
        Ok(claim)
    }

    pub(crate) fn ordered_indirect(
        &mut self,
        reader: resource::Operation,
        range: GuestRange,
        backing: &[resource::Backing],
    ) -> Result<BufRef, &'static str> {
        let buffer = self.arena.visibility()?.indirect(reader, range, backing)?;
        self.rec.buffer_use(buffer, Use::Indirect);
        if self.rec.write_claims()?.operation(reader.at, reader.ordinal)? != reader {
            return Err("indirect_args_recording_changed");
        }
        Ok(buffer)
    }
}

// ---------------------------------------------------------------------------------------------
// Lane D: images
// ---------------------------------------------------------------------------------------------

/// A native surface: one `VkImage` per guest surface, uncompressed (DCC, HTILE and CMASK are not used by native).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Surface {
    /// Guest base address of the surface.
    pub base: u64,
    pub image: vk::Image,
    /// The view the request asked for (a texture's T# range, or the target's mip and slice).
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub extent: vk::Extent3D,
    /// The aspect of the view (a depth image's plane: `DEPTH` or `STENCIL`; a colour image's `COLOR`).
    pub aspect: vk::ImageAspectFlags,
    /// Every aspect of the image behind the view. The recorder keeps one layout per image, so a barrier or a layout
    /// change covers all of them (`DEPTH | STENCIL` for a depth and stencil image, whatever plane the view reads).
    pub image_aspect: vk::ImageAspectFlags,
}

impl Surface {
    /// Whether this is the NULL stand-in of an unbound resource (covdesc2t4, `images::null_stand_in`): no image and no view, bound as a robustness2 null descriptor (reads
    /// zero, stores and atomics discarded). It takes no use, barrier or layout, and no ledger entry.
    pub fn is_null(&self) -> bool {
        crate::gpu::native_frame::images::is_null_stand_in(self.base)
    }
}

/// The resident image and aspect selected by a private replay probe.
#[derive(Clone, Copy)]
pub struct ProbeImageSource {
    pub image: vk::Image,
    pub format: vk::Format,
    pub aspect: vk::ImageAspectFlags,
    pub image_aspect: vk::ImageAspectFlags,
}

/// One image use a group's resolve asked the store to serve (`ImageStore::refill_watch_end`): kept with the group so a later draw that
/// would join it can ask whether a write since left that use's cells owed (`ImageStore::refill_owed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefillUse {
    /// A texture or storage view by its T# words, as the use was asked (`write`: a storage use).
    Texture { tsharp: [u32; 8], write: bool, uses: ImageUses },
    /// A colour or depth target at guest `base`, the level it renders to, first slice and slice count.
    Target { base: u64, level: u32, layers: (u32, u32) },
    /// DCC metadata written by a recorded fill while this group was open.
    ColorMeta { lo: u64, hi: u64 },
    /// Every image a descriptor a shader wrote can name (the slots of the bindless table: the device picks one, the CPU does not know
    /// which), as the marks stood at `epoch` (`ImageStore::refill_for_slots`).
    Slots { epoch: u64 },
}

/// What a later frame of a session tells the image store when it starts (the first frame of a run needs none).
#[derive(Clone, Debug)]
pub struct FrameStart {
    /// The save's frame number.
    pub frame: usize,
    /// 64 KiB guest blocks whose bytes in this frame's list differ from the previous frame's: new, another hash, or
    /// no longer listed. A surface kept from an earlier frame whose range meets one is stale.
    pub changed: Arc<BTreeSet<u64>>,
    /// What the frame that just ended may have written without the image store's record of it (a surface it wrote may be
    /// only partly right where one of these touched it).
    pub prev: PrevWrites,
    /// The guest memory written since the session started by something that is not a command the image store records: what the
    /// device wrote to buffers (shaders, command processor and DMA writes, fills, copy destinations, a write of unknown extent),
    /// what the CPU wrote (the save's page lists, versions, changed blocks and holes) and what the replay mirrored, as of this
    /// frame's start. The save's GPU texels (`Arena::gpu_image`) hold none of it.
    pub memory: Arc<super::arena::RangeSet>,
}

/// What the frame that ended left that the image store cannot see in its own write record: the commands that were refused
/// or skipped (their writes are the unrun book's) and, in a `--run-all` replay, the commands that ran on unproven data.
#[derive(Clone, Debug, Default)]
pub struct PrevWrites {
    /// A skipped command may have written anywhere (its written ranges are not known): no surface is known whole.
    pub unknown_writer: bool,
    /// Guest memory the refused or skipped commands are known to have written: buffer ranges and image memory.
    pub ranges: Arc<super::arena::RangeSet>,
    /// Surfaces (guest base) a refused, skipped or tainted command wrote or should have written (the replay's taint book).
    pub surfaces: Arc<BTreeSet<u64>>,
}

/// The dimension a stage reads an image resource as, where it is not the T#'s own: the view type its translation declares the image variable with
/// (`stagedecode::dim_agrees` decides it, `translate::declared_view`). The draw keys each T#'s view by it (`Group::textures`, `Group::storage`): one T# read
/// as two dimensions has a view of each of the one image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ViewForm {
    /// The T#'s own view: a use made outside a stage's resolve (a table slot, an observation, a test), or a stage that declares the image as the dimension
    /// of its T# (`draw::form_uses` records no form for it, so every shader that agrees with its T# keeps the key it always had).
    #[default]
    Unset,
    /// The stage declares the image as this dimension, which is not the T#'s own: a view of the image as another type (`translate::view_need`).
    As(rdna::translate::ImageDim),
    /// Merged uses that declare different dimensions: one view cannot serve them (`merge`).
    Mixed,
    /// A volume (3D T#) the stage reads as this 2D dimension (2D or 2D array) where Vulkan has no descriptor view of the volume in that type
    /// (`compute::volume_shadow_needed`; unit N20-DC3): the T#'s own view of the volume is made as always (`tsharp::viewform::form_view` gives the
    /// own view for this form) and the consumer asks the store for the engine's own image of the declared type, a 2D array with one layer for each
    /// slice, kept current by `vkCmdCopyImage` when the volume changed.
    Shadow(rdna::translate::ImageDim),
    /// A 2D shadow whose storage format is the integer class of a volume atomic.
    ShadowClass(rdna::translate::ImageDim, vk::Format),
    /// An image the stage reads or atomically updates in another number class than its T#'s (`compute::class_route`; unit N20-DC3): the engine's own
    /// image of the same shape in this Vulkan format, a format of the compatibility class of the T#'s (a 32-bit one-channel format for a 32-bit
    /// atomic), kept current by `vkCmdCopyImage` between size-compatible formats (`ImageStore::shadow_bind`).
    Class(vk::Format),
}

impl ViewForm {
    /// The form of two uses of one T# taken together: equal forms stay, an unrecorded form takes the other, two recorded ones differ.
    pub fn merge(self, o: ViewForm) -> ViewForm {
        match (self, o) {
            (a, b) if a == b => a,
            (ViewForm::Unset, b) => b,
            (a, ViewForm::Unset) => a,
            _ => ViewForm::Mixed,
        }
    }

    /// Whether the stage declares the image as a 2D array: the form `ImageUses::array_form` names (the one-layer array of a 2D T#).
    pub fn is_array_2d(self) -> bool {
        self == ViewForm::As(rdna::translate::ImageDim::D2Array)
    }

    /// The form the draw keys a T#'s view by: the form itself. A form that is not the T#'s own is a view of its own, and the T#'s own view
    /// (`Unset`) is the key a table's entries have, since a table's uses record no form (`images::view_form_built` lists the views that are made).
    pub fn key(self) -> ViewForm {
        self
    }

    /// The place of the form among the views of one T# in a draw (`second_view`): the own view first, then the declared dimensions in a fixed order.
    pub fn rank(self) -> u8 {
        use rdna::translate::ImageDim::*;
        match self {
            ViewForm::Unset => 0,
            ViewForm::As(D1) => 1,
            ViewForm::As(D2) => 2,
            ViewForm::As(D3) => 3,
            ViewForm::As(Cube) => 4,
            ViewForm::As(D1Array) => 5,
            ViewForm::As(D2Array) => 6,
            ViewForm::As(D2Msaa) => 7,
            ViewForm::As(D2MsaaArray) => 8,
            ViewForm::As(CubeArray) => 9,
            ViewForm::Mixed => 10,
            ViewForm::As(D3OrD2) => 11,
            // The two engine-made images rank after every view of the T#'s own image (a draw keys them apart by the form itself).
            ViewForm::Shadow(D2) => 12,
            ViewForm::Shadow(_) => 13,
            ViewForm::Class(_) => 14,
            ViewForm::ShadowClass(..) => 15,
        }
    }

    /// Whether a 2D shadow of a volume supplies this view.
    pub fn volume_shadow(self) -> bool {
        matches!(self, ViewForm::Shadow(_) | ViewForm::ShadowClass(..))
    }

    pub fn is_shadow(self) -> bool {
        matches!(self, ViewForm::Shadow(_) | ViewForm::ShadowClass(..) | ViewForm::Class(_))
    }
}

/// Whether the view of a T# in `form` is the second view of that T# among `keys` (the `(T#, form)` keys of one draw's group): another view of the same T#
/// with a smaller rank is held. Two views of one T# in one draw would take one bindless key, so the second takes the array purposes
/// (`Purpose::array_of`: a purpose of its own for the view); the first keeps the plain ones, as the one view of a T# always did. A T# held in three forms has
/// no purpose left for the third: the caller refuses it (`forms_of`).
pub fn second_view<'a>(mut keys: impl Iterator<Item = &'a ([u32; 8], ViewForm)>, t: [u32; 8], form: ViewForm) -> bool {
    keys.any(|(k, f)| *k == t && f.rank() < form.rank())
}

/// The place of the view of a T# in `form` among the views of that T# in one draw's group (`bindless::Purpose::form_of`): how many DIFFERENT forms of `t`
/// among `keys` come before it by rank. 0 is the first view (the plain purposes), 1 the second (`array_of`), 2 the third (`third_of`); a form the group holds
/// more than once counts once, `form` itself and a form of another rank order after it count none, and another T# counts none. More than the places the
/// bindless table holds (`bindless::FORM_PURPOSES`, `layout_form_purposes`) is refused by the caller through `Purpose::form_of` (None). `second_view` is
/// `view_place(..) > 0`. Pure; one pass over the group's keys with at most one small vector of the forms met.
pub fn view_place<'a>(keys: impl Iterator<Item = &'a ([u32; 8], ViewForm)>, t: [u32; 8], form: ViewForm) -> usize {
    let mut before: Vec<ViewForm> = Vec::new();
    for (k, f) in keys {
        if *k == t && f.rank() < form.rank() && !before.contains(f) {
            before.push(*f);
        }
    }
    before.len()
}

/// How many different forms the T# `t` is held in among `keys`, with `form` counted.
pub fn forms_of<'a>(keys: impl Iterator<Item = &'a ([u32; 8], ViewForm)>, t: [u32; 8], form: ViewForm) -> usize {
    let mut seen = vec![form];
    for (k, f) in keys {
        if *k == t && !seen.contains(f) {
            seen.push(*f);
        }
    }
    seen.len()
}

/// `ImageUses::form`. It names the view a use is made through, not what the use does: two uses that do the same things are equal whatever
/// their form (the sites that ask whether a use "says nothing" compare an `ImageUses` with its forms cleared to `ImageUses::default()`, and the
/// form joins that clearing without every such site changing). The forms are told apart by `ViewForm` where a key needs them.
#[derive(Clone, Copy, Debug, Default)]
pub struct FormTag(pub ViewForm);

impl FormTag {
    /// The unrecorded form, for a constant `ImageUses`.
    pub const UNSET: FormTag = FormTag(ViewForm::Unset);
}

impl PartialEq for FormTag {
    fn eq(&self, _: &FormTag) -> bool {
        true
    }
}

impl Eq for FormTag {}

impl std::hash::Hash for FormTag {
    fn hash<H: std::hash::Hasher>(&self, _: &mut H) {}
}

/// The image operations a program applies to one image resource, by kind. All false: nothing is proven (a resource no
/// instruction names). `store` is `image_store` or `image_store_mip`. `other` is any instruction that is not a plain
/// sample, a non-compare gather, a fetch or a store (compare, atomic, resource info, lod query, a packed store, an unnamed opcode). Whether the
/// uses read a texel is one rule, `ImageUses::reads_texels` (`images/envelope.rs`): a size query, a LOD query and a packed store read none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ImageUses {
    pub sample: bool,
    pub gather: bool,
    pub fetch: bool,
    pub store: bool,
    pub other: bool,
    /// The exact instruction forms of the sample, gather, fetch and store uses (`images/envelope.rs` `F_*` bits; the bit
    /// `F_UNLISTED` for a plain form the probes did not run). Zero when there is no such use.
    pub forms: u16,
    /// The stage's program reads the resource as a 2D-array image (its spec's dimension is `D2Array`) and `plain_form` as a plain
    /// 2D one (`D2`): a 2D T# is then viewed as a one-layer 2D array (`stagedecode::dim_agrees`), or as a 2D image. Both set: a T#
    /// two bindings of the draw read in the two forms, which one view cannot be (`image_view_forms_differ`).
    pub array_form: bool,
    pub plain_form: bool,
    /// The dimension the stage reads the resource as (`ViewForm`), in place of `array_form` and `plain_form` as the key of the view. Set with
    /// them where a stage's resolve sets them (`draw.rs` `form_uses`); `array_form` and `plain_form` stay as its two cases for the sites that
    /// have not yet taken the form (`images/tsharp.rs` and `compute.rs` build the view from them).
    pub form: FormTag,
    /// The stage samples or gathers the resource with depth comparison (`images::is_compare_sample`): the image's home is a depth
    /// format (`images.rs` `depth_twin`), since Vulkan's depth-comparison sampling is a feature of depth formats.
    pub compared: bool,
    /// Every texel fetch of the resource the stage's program makes is a sampler fetch whose resolved S# has `blend_zero_prt` set and
    /// whose MIMG word has TFE and LWE clear (`draw.rs` `prt_zero_uses`), and at least one such fetch exists. RDNA 2 ISA
    /// (sampler word 2, `blend_zero_prt`): "For PRT fetches, zero out texel if not resident". False: no such fetch (a compute program's
    /// analysis, which holds no S#, never has one). It only splits the census of a read of a non-resident layer (`:blend_zero_prt` on
    /// `prt_nonresident_device_value`); the read is never refused for it.
    pub prt_proven: bool,
    /// Some use of the resource is not that fetch (a load, a store, an atomic, a compare, a sampler with the bit clear or one the stage
    /// cannot read, TFE or LWE set): a source defines no value for it, so the device's is the one it is given (`prt_nonresident_device_value`).
    pub prt_unproven: bool,
    /// Some sampling use of the resource goes through a sampler whose S# has `force_degamma` (word 0 bit 20, RDNA2 ISA Table 46: "force
    /// format to srgb if data_format allows"): the resource's view is then the sRGB twin of its format (`srgb_view`). False when no use does.
    pub degamma: bool,
    /// With `degamma`: some use of the resource (or of another binding of the same T# in the draw) is not such a sampling use (a sampler
    /// without the bit, a gather, a load, a store, a sampler the stage cannot read). One view cannot be both: the image store refuses it by
    /// name (`texture_force_degamma_mixed_uses`). False when `degamma` is false.
    pub no_degamma: bool,
    /// Some sampling use of the resource goes through a sampler whose S# has `skip_degamma` (word 0 bit 31, RDNA2 ISA Table 46: "disabled degamma
    /// (sRGBLinear) conversion"): of an sRGB T# the resource's view is then the UNORM couple of its format (`unorm_view`). False when no use does.
    pub skip: bool,
    /// With `skip`: some use of the resource is not such a sampling use (`texture_skip_degamma_mixed_uses`). False when `skip` is false.
    pub no_skip: bool,
    /// Some texel fetch of the resource has TFE or LWE set (MIMG dword 0 bits 16 and 17; `images/envelope.rs` `image_uses`): counted under the suffix
    /// `:tfe` of `prt_nonresident_device_value` when it reads a non-resident layer.
    pub prt_tfe: bool,
    /// Union of direct graphics image_sample_lz DMASKs. Zero means no
    /// evidence. An unsupported use forces all four channels.
    pub sample_mask: u8,
    /// The mip levels a fetch of the resource can reach, from its instructions and the S# each samples with
    /// ([`LevelReach`]); not known (the whole view) when the stage says nothing.
    pub reach: LevelReach,
}

/// The mip levels a read of an image resource can reach, as offsets above the T#'s base level (the unproven-contents check
/// asks only those levels, `LevelReach::levels`). The rule is Vulkan's level selection for the sampler object the engine makes
/// from the S# (`rres_sampler::create_info`) and the view it makes from the T#, applied to every fetch of the resource:
///
/// * Vulkan, Sampling, "LOD Operation" (`textures.adoc`): the sampled LOD is clamped, "lambda = lod_max when lambda' > lod_max;
///   lambda' when lod_min <= lambda' <= lod_max; lod_min when lambda' < lod_min", with "lod_min = max(sampler.lod_min,
///   shaderOp.lod_min)" and "lod_max = maxLod (from sampler descriptor)": so whatever the coordinates, derivatives, bias, explicit
///   Lod (`image_sample_l`, `_lz`) or clamp operand say, lambda lies in the sampler's `minLod..maxLod` (the S# MIN_LOD and MAX_LOD,
///   4.8 unsigned fixed point: PAL `gfx9Device.cpp` `CreateSamplerSrds`, `Math::FloatToUFixed(pInfo->minLod, 4, 8)`; Mesa
///   `gfx10-rsrc.json` `SQ_IMG_SAMP_WORD1` MIN_LOD bits [0, 11], MAX_LOD bits [12, 23]).
/// * "Image Level(s) Selection": `d' = max(level_base + clamp(lambda, 0, q), minLod_imageView)`; with mipmapMode NEAREST the
///   level is `nearest(d')`, "ceil(d' + 0.5) - 1 (preferred)" or "floor(d' + 0.5) (alternative)"; with LINEAR the levels are
///   "d_hi = floor(d_l)" and "d_lo = min(d_hi + 1, level_base + q)", weighted by the fraction "delta = d_l - d_hi" (a whole LOD
///   weighs the second level 0). The view's minLod is the T# MIN_LOD (`images::view_min_lod`).
/// * "Texel Gathering": "SPIR-V instructions with Gather in the name return a vector derived from 4 texels in the base level of
///   the image view".
///
/// A fetch with no sampler (a load, a store, an atomic) or a sampler the stage cannot read keeps the whole view (`whole`).
/// Offsets are in whole levels (a LOD is at most 15.996), so a byte each. Merging two resources' reach is the union; an operand
/// with no reach makes the merge whole.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LevelReach {
    /// At least one fetch with bounds was recorded.
    pub known: bool,
    /// Some fetch has no bound: the whole view.
    pub whole: bool,
    /// Some fetch is a gather (the base level, whatever the LOD range says).
    pub gather: bool,
    pub lo: u8,
    pub hi: u8,
}

impl LevelReach {
    pub const WHOLE: LevelReach = LevelReach { known: true, whole: true, gather: false, lo: 0, hi: 0 };
    /// A gather reads the view's base level only.
    pub const GATHER: LevelReach = LevelReach { known: true, whole: false, gather: true, lo: 0, hi: 0 };
    /// A plain load (`image_load`, `_pck`, `_pck_sgn`) reads the view's base level (RDNA2 ISA, MIMG opcode table). Vulkan leaves open whether the view's
    /// minimum LOD also raises a fetch, so the reach keeps both: the base level and the level the minimum LOD names (the shape of a gather's reach,
    /// `levels`), never fewer levels than a fetch can read.
    pub const BASE: LevelReach = LevelReach { known: true, whole: false, gather: true, lo: 0, hi: 0 };

    /// The reach of a fetch through a sampler whose Vulkan object clamps LOD to `min_lod..=max_lod` (1/256, `rres_sampler::lod_interval`)
    /// and whose `mipmapMode` is `linear` (`SamplerMipmapMode::LINEAR`). Nearest takes the lowest level the preferred rounding gives
    /// (`ceil(x + 0.5) - 1`) and the highest the alternative gives (`floor(x + 0.5)`); linear takes `floor` and `ceil` (a whole LOD gives
    /// no second level: its weight is 0).
    pub fn of_sampler(min_lod: u32, max_lod: u32, linear: bool) -> LevelReach {
        let (lo, hi) = if linear { (min_lod / 256, max_lod.div_ceil(256)) } else { ((min_lod + 127) / 256, (max_lod + 128) / 256) };
        LevelReach { known: true, whole: false, gather: false, lo: lo.min(255) as u8, hi: hi.max(lo).min(255) as u8 }
    }

    /// The union of two fetches of one resource (an operand with no reach adds nothing).
    pub fn merge_use(self, o: LevelReach) -> LevelReach {
        if !self.known {
            return o;
        }
        if !o.known {
            return self;
        }
        self.merge(o)
    }

    pub fn merge(self, o: LevelReach) -> LevelReach {
        if !self.known {
            return if o.known { LevelReach { whole: true, ..o } } else { o };
        }
        if !o.known {
            return LevelReach { whole: true, ..self };
        }
        LevelReach { known: true, whole: self.whole || o.whole, gather: self.gather || o.gather, lo: self.lo.min(o.lo), hi: self.hi.max(o.hi) }
    }

    /// The levels (first, last) of a T# whose view is `base..=last` with MIN_LOD `view_min_lod` (1/256) that a read can reach; the view's
    /// own levels when the reach is not known or whole. The view's minimum LOD raises both ends (`d' = max(..., minLod_imageView)`),
    /// except under a gather (the spec leaves a gather of a view whose minLod is above the base level a poison value; the base is kept).
    /// Cost: a few integer operations per texture per draw.
    pub fn levels(&self, base: u32, last: u32, view_min_lod: u32) -> (u32, u32) {
        if !self.known || self.whole || last < base {
            return (base, last);
        }
        let (mut lo, mut hi) = (base.saturating_add(u32::from(self.lo)).min(last), base.saturating_add(u32::from(self.hi)).min(last));
        if view_min_lod != 0 {
            if !self.gather {
                lo = lo.max((view_min_lod / 256).min(last));
            }
            hi = hi.max(view_min_lod.div_ceil(256).min(last));
        }
        (lo, hi.max(lo))
    }
}

impl ImageUses {
    /// The dimension the stage reads the resource as (`ViewForm`): the form a draw keys the T#'s view by.
    pub fn view_form(&self) -> ViewForm {
        self.form.0
    }

    /// The use with the form `form`.
    pub fn with_form(self, form: ViewForm) -> ImageUses {
        ImageUses { form: FormTag(form), ..self }
    }

    /// The form this use's view is keyed by (`ViewForm::key`); `array_form` set without a form (a use made outside a stage's resolve, or a stage whose spec is
    /// the 2D array, own T# or not) is the 2D-array form.
    pub fn key_form(&self) -> ViewForm {
        if self.array_form { ViewForm::As(rdna::translate::ImageDim::D2Array) } else { self.form.0.key() }
    }

    /// The use with its forms cleared (`array_form`, `plain_form`, the view form): what the use does, whatever the dimension it is read as.
    /// `== ImageUses::default()` is the test of a use that names no operation.
    pub fn without_forms(self) -> ImageUses {
        ImageUses { array_form: false, plain_form: false, form: FormTag::UNSET, ..self }
    }

    /// Every fetch of the resource is an S# fetch with the bit set (`prt_proven`, no `prt_unproven`): the source says zero texel for every one.
    pub fn prt_zero_ok(&self) -> bool {
        self.prt_proven && !self.prt_unproven
    }

    /// Every use of the resource is a sample through a force-degamma sampler: its view is the sRGB twin of its format.
    pub fn srgb_view(&self) -> bool {
        self.degamma && !self.no_degamma
    }

    /// Every use of the resource is a sample through a skip-degamma sampler: of an sRGB T# its view is the UNORM couple of its format (the stored bytes
    /// without the sRGB curve).
    pub fn unorm_view(&self) -> bool {
        self.skip && !self.no_skip
    }

    /// The bindless key purpose of the view this resource is read through: the sRGB twin's (`srgb_view`), the UNORM couple's (`unorm_view`), or the plain one.
    pub fn view_purpose(&self, plain: crate::gpu::native_frame::bindless::Purpose) -> crate::gpu::native_frame::bindless::Purpose {
        if self.unorm_view() {
            plain.unorm_of()
        } else if self.srgb_view() {
            plain.srgb_of()
        } else {
            plain
        }
    }

    pub fn merge(self, o: ImageUses) -> ImageUses {
        ImageUses {
            degamma: self.degamma || o.degamma,
            no_degamma: self.no_degamma || o.no_degamma,
            skip: self.skip || o.skip,
            no_skip: self.no_skip || o.no_skip,
            sample: self.sample || o.sample,
            gather: self.gather || o.gather,
            fetch: self.fetch || o.fetch,
            store: self.store || o.store,
            other: self.other || o.other,
            forms: self.forms | o.forms,
            array_form: self.array_form || o.array_form,
            plain_form: self.plain_form || o.plain_form,
            form: FormTag(self.form.0.merge(o.form.0)),
            compared: self.compared || o.compared,
            prt_proven: self.prt_proven || o.prt_proven,
            prt_unproven: self.prt_unproven || o.prt_unproven,
            prt_tfe: self.prt_tfe || o.prt_tfe,
            sample_mask: self.sample_mask | o.sample_mask,
            reach: self.reach.merge(o.reach),
        }
    }
}

/// What `--dump-image` asks of the image store about one (level, layer) of the image built at a guest base.
#[derive(Clone, Debug)]
pub struct DumpFacts {
    pub image: vk::Image,
    pub format: vk::Format,
    /// Every aspect of the image.
    pub aspect: vk::ImageAspectFlags,
    /// Size of level 0, mip levels and array layers the image was built with; a volume's depth (0: not a volume).
    pub width: u32,
    pub height: u32,
    pub levels: u32,
    pub layers: u32,
    pub volume_depth: u32,
    /// The level and layer are proven: None; else the refusal name a reader is met by, and whether a refused or skipped
    /// writer is the reason (`ImageStore::unproven_contents_why`).
    pub unproven: Option<(&'static str, bool)>,
    /// The commands (`At::seq`; `Unrun::NO_CMD` for none) whose recorded work wrote the level and layer this frame.
    pub writers: Vec<u64>,
    /// A refused or skipped writer of the level and layer is not followed by a recorded write.
    pub refused_writer: bool,
    /// The command (`At::seq`) of the first refused or skipped writer of the level and layer since its last recorded write.
    pub first_refused: Option<u64>,
    /// The same for any level and layer of the base: ((base, level, layer), command) of the first such row.
    pub first_refused_any: Option<((u64, u32, u32), u64)>,
    /// What took the ledger rows of the base away this frame (alias write, park, same-base reshape), in order, with the command.
    pub removals: Vec<String>,
    /// The reads of the image this frame that named its contents unproven, with the ledger rows each met.
    pub checks: Vec<String>,
    /// Every image whose contents a read named unproven this frame: (base, first name, reads, the first commands).
    pub named_by_image: Vec<(u64, String, u32, Vec<u64>)>,
    /// The T# and S# fields of the reads of the image and the levels they asked (`LevelReach`), the command first.
    pub read_fields: Vec<String>,
    /// Reads given the device's value of a non-resident layer this frame (`prt_nonresident_device_value`), by the format of the image and the
    /// census suffixes (`:blend_zero_prt`, `:tfe`, `:write`): (format and suffixes, reads, non-resident layers those reads met).
    pub prt_device_value: Vec<(String, u32, u64)>,
    /// The frame-start holes the image was built with and has not named yet.
    pub start_holes: Vec<String>,
}

/// What `--compare-gimg` asks of the image store about the image built at a guest base.
#[derive(Clone, Debug)]
pub struct CompareFacts {
    pub image: vk::Image,
    pub format: vk::Format,
    /// Every aspect of the image.
    pub aspect: vk::ImageAspectFlags,
    /// Size of level 0, mip levels and array layers the image was built with; a volume's depth (0: not a volume).
    pub width: u32,
    pub height: u32,
    pub levels: u32,
    pub layers: u32,
    pub volume_depth: u32,
    /// The commands (`At::cmd` keys; `Unrun::NO_CMD` for none) whose recorded work wrote any level or layer this frame.
    pub writers: Vec<u64>,
    /// A refused or skipped writer of some level or layer is not followed by a recorded write.
    pub refused_writer: bool,
    /// The surface's guest range (base, bytes) as the image store built it; None when `detile.rs` has no layout for it.
    pub guest_range: Option<(u64, u64)>,
}

/// Lane D: surfaces from saved memory and registers. A surface is created at its first use and found again by its
/// guest base, so a texture read after a target or a compute write in this frame is the same image. Contents of
/// a surface read before anything in the frame wrote it: detiled from the arena through `detile.rs` when the save
/// proves the bytes ([`Arena::save_hole`] is None), else the hole pattern and the hole
/// [`hole::READ_BEFORE_WRITE`] (named by the store). Uploads are recorded through `io.rec`.
/// What a live engine tells the image store about the device: whether every queue has finished the last use of an image, and that an
/// image is gone (the engine's own tables forget it).
pub trait RetireGate {
    /// Every queue's last use of `image` has completed.
    fn passed(&self, image: vk::Image) -> bool;
    /// `image` is about to be destroyed.
    fn forget(&self, image: vk::Image);
}

/// The part of a surface a write names: the levels `lo..=hi` of the surface at `base` and the layers `first..first + count` (a fetch for
/// writing that names no level or layer is the whole surface: `Span::whole`). The live host books refused writers by it and ends a
/// booking by a recorded write that covers it (`ImageStore::take_attempted`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Span {
    pub base: u64,
    pub lo: u32,
    pub hi: u32,
    pub first: u32,
    pub count: u32,
}

impl Span {
    /// Every level and layer of the surface at `base`.
    pub fn whole(base: u64) -> Span {
        Span { base, lo: 0, hi: u32::MAX, first: 0, count: u32::MAX }
    }

    /// Whether level `l` is one of the span's.
    pub fn has_level(&self, l: u32) -> bool {
        self.lo <= l && l <= self.hi
    }

    /// Whether the two spans of one surface share a level and a layer.
    pub fn intersects(&self, o: &Span) -> bool {
        let end = |s: &Span| u64::from(s.first) + u64::from(s.count);
        self.base == o.base && self.lo <= o.hi && o.lo <= self.hi && u64::from(self.first) < end(o) && u64::from(o.first) < end(self)
    }

    /// What of `self` the span `w` does not cover: up to four spans (the levels below and above `w`'s, then the layers below and above it
    /// within the levels they share). `self` itself when they do not intersect; none when `w` covers it.
    pub fn minus(&self, w: &Span) -> Vec<Span> {
        if !self.intersects(w) {
            return vec![*self];
        }
        let end = |s: &Span| u64::from(s.first) + u64::from(s.count);
        let clamp = |v: u64| v.min(u64::from(u32::MAX)) as u32;
        let mut out = Vec::new();
        if self.lo < w.lo {
            out.push(Span { hi: w.lo - 1, ..*self });
        }
        if w.hi < self.hi {
            out.push(Span { lo: w.hi + 1, ..*self });
        }
        let (lo, hi) = (self.lo.max(w.lo), self.hi.min(w.hi));
        if self.first < w.first {
            out.push(Span { lo, hi, count: w.first - self.first, ..*self });
        }
        if end(w) < end(self) {
            out.push(Span { lo, hi, first: clamp(end(w)), count: clamp(end(self) - end(w)), ..*self });
        }
        out
    }

    /// Whether `self` names every level and layer `o` names (the same surface).
    pub fn covers(&self, o: &Span) -> bool {
        let end = |s: &Span| u64::from(s.first) + u64::from(s.count);
        self.base == o.base && self.lo <= o.lo && o.hi <= self.hi && self.first <= o.first && end(o) <= end(self)
    }
}

/// The answer of [`ImageStore::want_feedback`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeedbackAsk {
    Ready,
    Remake,
    Unavailable,
}

/// G487 carry (unit N22-K1): the colour passes begun with LOAD over cells nothing proved, since boot, one per loaded slot (`color_load_carried_at_begin`).
/// The plan (`draw/color_pass.rs` `carry_load`) already noted the taint reasons; this counts the begin step that no longer refuses. For the status row
/// (the owner of `live.rs` reads it through [`color_load_carried_at_begin`]).
static COLOR_LOAD_CARRIED_AT_BEGIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The count `color_load_carried_at_begin`: loaded slots a live colour pass began over unproven holes. Cost: one atomic read.
pub fn color_load_carried_at_begin() -> u64 {
    COLOR_LOAD_CARRIED_AT_BEGIN.load(std::sync::atomic::Ordering::Relaxed)
}

/// Counts one carried begin (`first` holds one hole per slot) and, for the first 16 slots, prints one plain line naming the first hole.
/// Cost: one atomic add per carried begin, a line only for the first 16.
fn note_color_load_carried_at_begin(first: &[Hole]) {
    let before = COLOR_LOAD_CARRIED_AT_BEGIN.fetch_add(first.len() as u64, std::sync::atomic::Ordering::Relaxed);
    if before < 16 {
        for (i, hole) in first.iter().enumerate().take((16 - before) as usize) {
            crate::info!("NFRAME LIVE color_load_carried_at_begin n={} hole={} at={:#x}", before + i as u64 + 1, hole.name, hole.addr);
        }
    }
}

pub trait ImageStore {
    /// Integration exposes H's resident pieces and alias cuts to B without
    /// leaking a store guard. Take a snapshot only. A rechecks every version
    /// and run at commit, including changes between the two lock acquisitions.
    /// Refuses while game map changes wait: apply them with map_work(io) first.
    /// The store lock is not reentrant: never call this, with_history,
    /// Visibility or QueueOrder from inside either callback.
    fn with_aliases(&self, _visit: &mut dyn FnMut(&dyn resource::AliasInvalidation)
        -> Result<(), &'static str>) -> Result<(), &'static str> {
        Err("resource_aliases_unavailable")
    }
    /// Integration exposes A's single history. Run the callback exactly once
    /// under the store lock. Do not wait, record or reenter the store inside it.
    fn with_history(&mut self, _visit: &mut dyn FnMut(&mut dyn resource::ResourceHistory)
        -> Result<(), &'static str>) -> Result<(), &'static str> {
        Err("resource_history_unavailable")
    }
    fn publish_image_write(&self, _: &mut super::allwhy::writer_log::RecordedWrites<'_>, _: Surface, _: super::super::images::ImageWrite) {}

    fn publish_pass_clears(&self, _: &mut super::allwhy::writer_log::RecordedWrites<'_>, _: &[super::super::images::ColorClearJob],
        _: Option<&super::super::images::DepthClearJob>, _: super::super::images::CoverRect,
    ) {}
    /// A texture or storage image from its 8 T# dwords (`write`: a shader stores to it).
    fn texture(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], write: bool) -> Result<Surface, &'static str>;
    /// The words the memory of a 3D UAV T# of a level above 0 is read by (the volume the store holds, whole: `images::texture_span`, one rule for a draw and a dispatch), None for every
    /// other T#, the named `texture_3d_uav_depth_unknown` for a store that holds no such volume (covdesc2t4, covdesc2t5).
    fn uav_span_words(&self, tsharp: &[u32; 8], write: bool) -> Result<Option<[u32; 8]>, &'static str> {
        let _ = (tsharp, write);
        Ok(None)
    }
    /// A texture for a program that proved which image operations use it (`images/envelope.rs`: a T# with the resource
    /// level bit clear is accepted only inside the checked envelope, and the operation is part of it). The default
    /// ignores the proof, so a store that does not take it keeps its own rule.
    fn texture_used(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], write: bool, uses: ImageUses) -> Result<Surface, &'static str> {
        let _ = uses;
        self.texture(io, tsharp, write)
    }
    fn texture_used_range(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], write: bool, uses: ImageUses,
        _input: rdna::seal::Input,
    ) -> Result<Surface, &'static str> {
        self.texture_used(io, tsharp, write, uses)
    }
    /// `--run-all` (the replay's test side, set once before the first frame by `Session::with_diagnostics`; never set by a live
    /// engine or a plain replay): where a strict fetch would refuse a surface for what it was made as (another format, size or
    /// tiling), for a T# word it does not prove, or for a binding kind it does not bind, the store makes a TEST-ONLY STAND-IN
    /// and notes it (`take_stand_ins`). Off by default: nothing here changes without it.
    fn set_run_all(&mut self, on: bool) {
        let _ = on;
    }
    /// G487 carry mode (set once by the live engine at build; `--run-all` replays may set it too): the store's owed-read arms (a read of
    /// bytes a skipped writer owes) read the held bytes instead of refusing. It turns on no stand-in. The default ignores it.
    fn set_carry(&mut self, _on: bool) {}
    /// G487: the levels `lo..=hi` and layers `layers` (first, count) of the image at `base` that the engine never wrote get the game's
    /// memory bytes once, through the store's existing upload route, recorded as a Host version. A level the store did write is left
    /// as it is. The default does nothing.
    fn carry_contents(&mut self, _io: &mut Io<'_>, _base: u64, _lo: u32, _hi: u32, _layers: (u32, u32)) -> Result<(), &'static str> {
        Ok(())
    }
    /// The stand-ins made since the last call, drained: (the name `stand_in:<name>`, the address it is about) and, after each,
    /// the hole it covers as (the hole's name, the same address). The consumer notes each as a taint reason of its command.
    fn take_stand_ins(&mut self) -> Vec<(String, u64)> {
        Vec::new()
    }
    /// `--run-all`: a texture read of a surface the same command renders into (a colour target, or the depth target it writes):
    /// an image of the reader's own description filled from the target's plane by Vulkan copies, which the draw samples
    /// (Vulkan forbids sampling the image being rendered to). The default refuses.
    fn texture_copy(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], uses: ImageUses) -> Result<Surface, &'static str> {
        let _ = (io, tsharp, uses);
        Err("image_unresolved")
    }
    /// A texture read of a plane of the depth target the same draw writes, which the draw has proved sound to read as the plane stood
    /// before it (`draw::own_plane`): an image of the reader's description, filled from the plane by one Vulkan copy recorded now,
    /// before the draw's rendering begins, which the draw samples (the copy is the native way to sample a plane the draw also writes;
    /// Vulkan leaves a plane that is read and written in one pass undefined). The strict path: no stand-in, no taint; a plane the
    /// copy cannot hold (another texel size) is refused. The default refuses.
    fn texture_pre_draw_copy(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], uses: ImageUses) -> Result<Surface, &'static str> {
        let _ = (io, tsharp, uses);
        Err("image_unresolved")
    }
    /// A draw reads, as a texture, the (level, layer) cell of the colour image `base` that it also renders into, on a device that offers the
    /// attachment feedback loop (`Capabilities::attachment_feedback_loop`). A usage bit cannot be added to a live image: the answer says whether
    /// the image has `ATTACHMENT_FEEDBACK_LOOP` ([`FeedbackAsk::Ready`]), whether the store has now marked it to be made again with the bit by the
    /// next bind of its target ([`FeedbackAsk::Remake`], once in the image's life), or whether it cannot have it ([`FeedbackAsk::Unavailable`]: the
    /// default, a volume, a multisampled image, a depth plane, or a shape the device does not list the usage for). Cost: one map lookup, only for such a draw.
    fn want_feedback(&mut self, base: u64) -> FeedbackAsk {
        let _ = base;
        FeedbackAsk::Unavailable
    }
    /// Colour target `slot` (0 to 7) from the CB registers.
    fn color_target(&mut self, io: &mut Io<'_>, regs: &Regs, slot: u32) -> Result<Surface, &'static str>;
    fn color_target_what_if(&mut self, io: &mut Io<'_>, regs: &Regs, slot: u32, _visit: &mut super::allwhy::what_if::wifdraw::Visit<'_>) -> Result<Surface, &'static str> {
        self.color_target(io, regs, slot)
    }
    /// The depth (and stencil) target from the DB registers.
    /// A writable colour view and an exact begin clear, if it can remain pending until this pass.
    fn color_pass_target(&mut self, io: &mut Io<'_>, regs: &Regs, slot: u32, _begin: Option<(super::super::images::CoverRect, u32)>)
        -> Result<(Surface, Option<super::super::images::ColorClearJob>), &'static str>
    {
        self.color_target(io, regs, slot).map(|surface| (surface, None))
    }
    fn color_pass_target_what_if(&mut self, io: &mut Io<'_>, regs: &Regs, slot: u32, begin: Option<(super::super::images::CoverRect, u32)>,
        _visit: &mut super::allwhy::what_if::wifdraw::Visit<'_>) -> Result<(Surface, Option<super::super::images::ColorClearJob>), &'static str> {
        self.color_pass_target(io, regs, slot, begin)
    }

    /// Validate every pending fill before recording the attachment clear.
    fn claim_attachment_clears(&mut self, colors: &[super::super::images::ColorClearJob], depth: Option<&super::super::images::DepthClearJob>)
        -> Result<super::super::targets::DepthLoad, &'static str>
    {
        if !colors.is_empty() {
            return Err("color_attachment_clear_changed_before_recording");
        }
        depth.map_or(Ok(Default::default()), |clear| self.claim_depth_clear(clear))
    }

    /// Consume the validated fills once attachment clear recording has begun.
    fn take_attachment_clears(&mut self, _colors: &[super::super::images::ColorClearJob], _depth: Option<&super::super::images::DepthClearJob>) {}

    /// G487 carry (unit N22-K1): whether a colour pass that loads cells nothing proved may begin with `VK_ATTACHMENT_LOAD_OP_LOAD` on the memory as it
    /// stands. True for a store that runs live with its proofs counted, not required (`NativeImages::carrying`: `set_carry` on, run-all stand-ins off);
    /// false for every other store, a strict replay and a `--run-all` replay, which keep the refusal `color_attachment_load_unproven`.
    /// The default is false: a store that does not override it behaves as before. Cost: one field read, asked only when the recheck finds a hole.
    fn color_load_carry(&self) -> bool {
        false
    }

    /// The recheck half of [`ImageStore::begin_color_pass`]: nothing is recorded or claimed. `Ok(vec![])` when every loaded cell is proved (or nothing
    /// is loaded); `Ok` with the first hole of each loaded slot that has holes when [`ImageStore::color_load_carry`] lets the pass begin over them; the
    /// refusal `color_attachment_load_unproven` otherwise (as before this unit). One `color_pass_holes` call, the same one the old check made.
    fn color_load_begin_check(&self, loads: &[Option<super::super::draw::color_pass::Read>], area: super::super::images::CoverRect)
        -> Result<Vec<Hole>, &'static str>
    {
        if !loads.iter().any(Option::is_some) {
            return Ok(Vec::new());
        }
        let holes = self.color_pass_holes(loads, area);
        if holes.iter().all(|slot| slot.is_empty()) {
            return Ok(Vec::new());
        }
        if !self.color_load_carry() {
            return Err(super::super::draw::refusal::COLOR_LOAD_UNPROVEN);
        }
        Ok(holes.into_iter().filter_map(|slot| slot.into_iter().next()).collect())
    }

    /// Recheck loaded cells and claim clear jobs at the Vulkan begin boundary.
    fn begin_color_pass(
        &mut self, loads: &[Option<super::super::draw::color_pass::Read>], area: super::super::images::CoverRect,
        colors: &[super::super::images::ColorClearJob], depth: Option<&super::super::images::DepthClearJob>,
        begin: &mut dyn FnMut(super::super::targets::DepthLoad),
    ) -> Result<super::super::targets::DepthLoad, &'static str> {
        let carried = self.color_load_begin_check(loads, area)?;
        if !carried.is_empty() {
            note_color_load_carried_at_begin(&carried);
        }
        if colors.is_empty() && depth.is_none() {
            let depth_load = Default::default();
            begin(depth_load);
            return Ok(depth_load);
        }
        let depth_load = self.claim_attachment_clears(colors, depth)?;
        begin(depth_load);
        self.take_attachment_clears(colors, depth);
        Ok(depth_load)
    }

    fn finish_color_clears(&mut self, _clears: &[super::super::images::ColorClearJob], _end: Option<&std::sync::Arc<super::super::draw::color_pass::End>>) {}

    fn refuse_color_area(&mut self, base: u64, level: u32, layers: (u32, u32), _area: super::super::images::CoverRect) {
        self.refused_write_levels(base, level, level, layers);
    }

    fn record_color_resolve(&mut self, surface: Surface, level: u32, layer: u32, _at: At) {
        self.mark_written_cover(surface.base, level, level, (layer, 1), super::super::images::Must::Whole);
    }

    /// This exact LOAD failed solely on missing initialization of a fresh target.
    fn fresh_rgb_target(&self, _surface: &Surface) -> bool { false }

    /// Completed RGB-only raster store, exact sampled view and direct instruction uses.
    fn sampled_rgb_current(&self, _surface: &Surface, _uses: ImageUses) -> bool { false }

    /// Most stores do not publish live queue receipts. Their draw accounting is unchanged.
    fn record_draw_stores(&mut self, _rec: &mut dyn Recorder, _cb: vk::CommandBuffer,
        writes: &[Option<super::super::draw::color_pass::Read>], end: &std::sync::Arc<super::super::draw::color_pass::End>, at: At) {
        self.record_color_stores(writes, end, at);
    }

    fn record_color_stores(&mut self, writes: &[Option<super::super::draw::color_pass::Read>], _end: &std::sync::Arc<super::super::draw::color_pass::End>, _at: At) {
        for write in writes.iter().flatten() {
            self.mark_written_cover(write.surface.base, write.level, write.level, write.layers, super::super::images::Must::Nothing);
        }
    }

    /// The shading rate attachment of a pass whose depth surface holds an HTILE rate (covdbz4, `images::vrsrate`): built into the open command
    /// buffer outside a rendering instance, or the reason it cannot be (the draws then shade at the HTILE rate 1x1, `vrs_htile_rate_full`).
    fn htile_rate_attachment(&mut self, _io: &mut Io<'_>, _source: super::super::images::RateSource, _caps: &crate::gpu::offer::FsrCaps) -> Result<super::super::images::RateAttachment, &'static str> {
        Err("vrs_no_images")
    }
    fn depth_target(&mut self, io: &mut Io<'_>, regs: &Regs) -> Result<Surface, &'static str>;
    fn depth_target_what_if(&mut self, io: &mut Io<'_>, regs: &Regs, _visit: &mut super::allwhy::what_if::wifdraw::Visit<'_>) -> Result<Surface, &'static str> {
        self.depth_target(io, regs)
    }
    /// Read-only admission before binding any target of a multisampled draw.
    fn depth_preflight(&self, _rec: &dyn Recorder, _regs: &Regs, _range: super::barrier::Subresources, _pattern: super::barrier::Held, _custom: bool, _caps: crate::gpu::native_pass::direct::device::Capabilities) -> Result<(), &'static str> { Ok(()) }
    fn depth_target_draw(&mut self, io: &mut Io<'_>, regs: &Regs, _pattern: Option<(super::barrier::Held, bool)>, _defer: bool) -> Result<(Surface, Option<super::super::images::DepthClearJob>), &'static str> {
        self.depth_target(io, regs).map(|surface| (surface, None))
    }
    fn depth_target_draw_what_if(&mut self, io: &mut Io<'_>, regs: &Regs, pattern: Option<(super::barrier::Held, bool)>, defer: bool, _visit: &mut super::allwhy::what_if::wifdraw::Visit<'_>)
        -> Result<(Surface, Option<super::super::images::DepthClearJob>), &'static str> {
        self.depth_target_draw(io, regs, pattern, defer)
    }
    fn claim_depth_clear(&mut self, _clear: &super::super::images::DepthClearJob) -> Result<super::super::targets::DepthLoad, &'static str> { Err("msaa_depth_clear_changed_before_recording") }
    fn finish_depth_clear(&mut self, _clear: super::super::images::DepthClearJob) {}
    /// A sampler from the 4 S# dwords (the `rres_sampler.rs` decode); refusals by its names.
    fn sampler(&mut self, ssharp: &[u32; 4]) -> Result<vk::Sampler, &'static str>;
    /// A sampler for a draw that proved how every instruction uses it. The default ignores the proof.
    fn sampler_used(&mut self, ssharp: &[u32; 4], uses: crate::gpu::native_pass::rres_sampler::SampleUses) -> Result<vk::Sampler, &'static str> {
        let _ = uses;
        self.sampler(ssharp)
    }
    /// A sampler for a draw that proved how every instruction uses it, with depth comparison on when `compare` (the S#
    /// DEPTH_COMPARE_FUNC becomes the Vulkan compare op). A store that has no compare sampler refuses by name.
    fn sampler_compare(&mut self, ssharp: &[u32; 4], compare: bool, uses: crate::gpu::native_pass::rres_sampler::SampleUses) -> Result<vk::Sampler, &'static str> {
        if compare {
            return Err("compare_sampler_unsupported");
        }
        self.sampler_used(ssharp, uses)
    }
    fn sampler_compare_what_if(
        &mut self, words: &[u32; 4], compare: bool, uses: crate::gpu::native_pass::rres_sampler::SampleUses,
        _visit: &mut super::allwhy::what_if::wifdraw::Visit<'_>,
    ) -> Result<vk::Sampler, &'static str> {
        self.sampler_compare(words, compare, uses)
    }
    /// Optional read-only snapshot of the actual written color image for a direct Dref binding.
    /// No owner change. None keeps the original format refusal.
    fn compare_snapshot(&mut self, _io: &mut Io<'_>, _words: &[u32; 8], _source: Surface) -> Result<Option<Surface>, &'static str> {
        Ok(None)
    }
    /// Whether this optimal-tiling view format supports depth comparison on the device.
    fn depth_compare_format(&mut self, _format: vk::Format) -> bool {
        false
    }
    /// A sampled view of one plane (`aspect`: DEPTH or STENCIL) of the depth image held at `base`, the first level, `layers` (first, count) as a 2D view
    /// (or a 2D array view when `arrayed`): what a depth or stencil copy draw's pixel stage fetches (`DB_RENDER_CONTROL.DEPTH_COPY`, `STENCIL_COPY`, covdbs4).
    /// The image is the draw's own depth attachment, held read-only for that plane while the draw runs (`DepthForm`); the view is made once and cached with the
    /// image's other views. A store with no images refuses by name.
    fn depth_plane_view(&mut self, _base: u64, _aspect: vk::ImageAspectFlags, _layers: (u32, u32), _arrayed: bool) -> Result<Surface, &'static str> {
        Err(super::super::targets::refusal::DB_COPY_PLANE_UNREADABLE)
    }
    /// The surface at `base` if a command of this frame wrote it (the final copy reads the display buffer here).
    /// Only work that was actually recorded counts (see [`ImageStore::mark_written`]).
    fn written(&self, base: u64) -> Option<Surface>;

    /// The display copy reads mip 0, layer 0 in full and needs a current-frame writer.
    fn display_source(&self, base: u64) -> Result<Option<Surface>, &'static str> {
        Ok(self.written(base))
    }
    fn display_region(&self, _surface: Surface) -> Result<resource::Region, &'static str> {
        Err(hole::IMAGE_CONTENTS_UNPROVEN)
    }
    /// The surface the store holds at `base`, written in this frame or kept from an earlier one. None when it has
    /// none (a texture made now is a colour image from its T#). The default knows no more than `written`.
    fn held(&self, base: u64) -> Option<Surface> {
        self.written(base)
    }
    /// Diagnostic replay only. An exact, filled colour source for the T# view,
    /// or the reason the current image cannot stand for those subresources.
    /// Sampler objects owned by the canonical native replay image store.
    fn what_if_sampler_count(&self) -> Option<usize> { None }

    fn what_if_color_source(&self, _spec: &super::super::images::TextureSpec) -> Option<Result<vk::Image, &'static str>> {
        None
    }
    fn what_if_image_source(&self, _arena: &dyn Arena, spec: &super::super::images::TextureSpec) -> Option<Result<ProbeImageSource, &'static str>> {
        self.what_if_color_source(spec).map(|source| source.map(|image| ProbeImageSource {
            image, format: spec.format, aspect: vk::ImageAspectFlags::COLOR,
            image_aspect: vk::ImageAspectFlags::COLOR,
        }))
    }
    /// Same ownership check as a buffer reader, without booking an actual
    /// reader in the native image store.
    fn what_if_buffer_readable(&self, _arena: &dyn Arena, _range: GuestRange) -> bool {
        true
    }
    /// How many times the store made an image larger in layers (`NativeImages::grow`). A command that fetches several
    /// surfaces and sees this change between its first and last fetch may hold a handle of the image that was
    /// replaced, and refuses. Zero by default.
    fn grown(&self) -> u64 {
        0
    }
    /// A draw or dispatch that writes the surface at `base` was recorded. Fetching a target or a storage image does
    /// not count: a draw can still be refused after its targets were made. The default keeps no record.
    fn mark_written(&mut self, base: u64) {
        let _ = base;
    }
    /// A recorded command wrote the guest memory `r` through something that is not an image of this store (a buffer
    /// store of a dispatch or draw, a CP write, fill or copy): a fill of that memory proven earlier no longer holds
    /// where `r` lies. Nothing by default.
    fn memory_written(&mut self, r: GuestRange) {
        let _ = r;
    }
    /// A skipped command (one that did not run) would have written the guest memory `r`: through an image's own target or
    /// storage binding (`image`: a write of that image, which a stencil plane's earlier buffer write stays under) or a buffer
    /// store. A fill proven earlier no longer holds where `r` lies. `over`: the pieces of `r` a recorded command had already
    /// written as a buffer: their bytes are now the skipped command's, which the walk does not hold. As `memory_written` by
    /// default.
    fn skipped_wrote(&mut self, r: GuestRange, image: bool, over: &[(u64, u64)]) {
        let _ = (image, over);
        self.memory_written(r);
    }
    /// A command with no bounded write set can invalidate any pending fill.
    fn memory_write_unknown(&mut self) {}
    /// fixlive5b: as `memory_write_unknown`, for commands that could have written only the spans `reach` holds (every unknown cause of the call had a bounded
    /// reach, `Unrun::unbounded` is 0). A store that keeps no record of where may write takes it as an unbounded one.
    fn memory_write_unknown_reach(&mut self, reach: &super::arena::RangeSet) {
        let _ = reach;
        self.memory_write_unknown();
    }
    /// A command that was not recorded (a skipped or refused dispatch or draw) would have stored through this T#: when it
    /// has DCC, the metadata fills pending over its metadata no longer describe the image, as for a recorded store
    /// (`images::texture_dcc_write_void`). Nothing by default.
    fn unrun_texture_write(&mut self, tsharp: &[u32; 8]) {
        let _ = tsharp;
    }
    /// A draw that was not recorded (skipped, refused, or run-all tainted) would have written the colour target of slot
    /// `color_slot` (or, `None`, the depth and stencil target): the metadata fills pending over that target's DCC (or HTILE)
    /// no longer describe the image, as for a target a recorded draw binds (`images::color_meta_write_void`,
    /// `images::depth_meta_write_void`). Nothing by default.
    fn unrun_target_write(&mut self, regs: &Regs, color_slot: Option<u32>) {
        let _ = (regs, color_slot);
    }
    /// A fast-clear eliminate or DCC decompress pass (CB_COLOR_CONTROL.MODE 2 or 6) over a bound colour slot whose register clear (DCC code 0x20)
    /// was applied with CB_COLORn_CLEAR_WORD0/1 other than the registers hold now (`images::register_clear_words_changed`). False by default.
    fn register_clear_words_changed(&self, regs: &Regs) -> bool {
        let _ = regs;
        false
    }
    /// A recorded draw wrote colour slot `slot`'s target: with DCC on, its compression words are written over the DCC range its registers name
    /// (`images::color_meta_write_void`), bytes of other surfaces that share them are no longer what those surfaces held (ALIAS-08). Nothing by default.
    fn target_meta_written(&mut self, regs: &Regs, slot: u32) {
        let _ = (regs, slot);
    }
    /// A colour draw about to be recorded whose pixel program exports a proven constant (`psfillproof.rs`) to slot `slot`: when the registers say the
    /// colour block stores it without conversion and `cover` is `Some(true)` (every texel of the target is written), the one word every dword of the
    /// target's bytes then holds is armed for the writes `record_color_stores` reports next (ALIAS-07c, `images/alias/psword.rs`). `cover` None: the
    /// draw's cover was not proven (counted). Nothing by default.
    fn arm_color_word(&mut self, regs: &Regs, slot: u32, export: (bool, u8, [u32; 4]), cover: Option<bool>) {
        let _ = (regs, slot, export, cover);
    }
    /// The draw's colour writes are reported: the armed words go. Nothing by default.
    fn disarm_color_words(&mut self) {}
    /// The draw being recorded has no cover proof, by the name `coverproof` refused it (`cover_vs_load`, `cover_draw_kind`, ...): counted beside
    /// `cover_unproven` when an armed pixel constant is refused for it (ALIAS-07c). Nothing by default.
    fn color_cover_why(&mut self, why: &'static str) {
        let _ = why;
    }
    /// Whether the image at `base`, written by a dispatch, has a depth partner with HTILE words (ALIAS-07c-image: only then is the dispatch's
    /// constant store proved). False by default.
    fn image_word_partner(&self, base: u64) -> bool {
        let _ = base;
        false
    }
    /// A dispatch proved to store `word` in every dword of the image at `base` (`fillproof_image.rs`): armed like a colour draw's constant word
    /// for the writes reported next, gone with `disarm_color_words`. Nothing by default.
    fn arm_image_word(&mut self, base: u64, word: u32) {
        let _ = (base, word);
    }
    /// The dispatch's constant image store over HTILE words was not proven, by the name `fillproof_image` refused it: counted. Nothing by default.
    fn image_fill_refused(&mut self, why: &'static str) {
        let _ = why;
    }
    /// Whether a colour slot the draw writes has a depth partner with HTILE words (ALIAS-07c): only then is the draw asked for its cover proof
    /// in the live path, the same proof the strict replay makes. False by default (an image store that keeps no partners).
    fn color_word_partner(&self, regs: &Regs) -> bool {
        let _ = regs;
        false
    }
    /// A proved dispatch publishes its exact write and both fill records in one store call.
    /// `regs`: the game's DB_DEPTH_CLEAR and DB_STENCIL_CLEAR as the command processor held them for this dispatch (`ClearRegs::of`).
    fn dispatch_fill(
        &mut self, io: &mut Io<'_>, r: GuestRange, word: u32, byte: Option<u8>, _receipt: Option<RecordedFill>,
        regs: Option<super::super::metaclear::ClearRegs>,
    ) {
        self.memory_written(r);
        self.meta_filled_with(r, word, regs);
        if let Some(byte) = byte { self.memory_filled(io, r, byte); }
    }

    /// A recorded dispatch is proven to have stored `byte` in every byte of the guest range `r`
    /// (`native_frame/fillproof.rs`). A surface this frame has used whose whole extent lies in `r` is cleared to what
    /// the byte means in its format and counts as written; a surface made later in the frame from memory still so
    /// filled is cleared instead of uploaded. A surface whose format has no exact clear for the byte keeps its
    /// contents as before. Nothing by default.
    fn memory_filled(&mut self, io: &mut Io<'_>, r: GuestRange, byte: u8) {
        let _ = (io, r, byte);
    }
    /// A recorded dispatch is proven to have stored `word` in every four bytes of the guest range `r`: when a target
    /// then binds exactly that memory as its DCC or HTILE, the word is a clear of the whole image
    /// (`native_frame/metaclear.rs`). Nothing by default.
    fn meta_filled(&mut self, r: GuestRange, word: u32) {
        let _ = (r, word);
    }
    /// [`ImageStore::meta_filled`] with the game's clear registers as the command processor held them for the fill's own command
    /// (`metaclear::ClearRegs::of`, from the register file of the dispatch or DMA packet, never from another draw): a reader with no draw
    /// beside it (a sampled read of a depth image) names the value an interior HTILE word or the stencil half of a stencil-results word
    /// stands for from them. None: the command held no DB_DEPTH_CLEAR the game wrote. By default the registers are dropped.
    fn meta_filled_with(&mut self, r: GuestRange, word: u32, regs: Option<super::super::metaclear::ClearRegs>) {
        let _ = regs;
        self.meta_filled(r, word)
    }
    /// The command (the ledger's key, `compute::cmd_name`; `u64::MAX` is the CP) a `DccStart::ProducerBooked` texture at `base` waited on when it was
    /// made, for the census and the STOP chain to link the texture's hole to its booked writer (`images/dcckeys.rs` `dcc_booked_by`). None: the
    /// texture was not made so, or no command was recorded for it. Live engine only; nothing by default.
    fn texture_booker(&self, base: u64) -> Option<u64> {
        let _ = base;
        None
    }
    /// One line on what a fill did or why the proof refused it (for the frame's text). Nothing by default.
    fn note_fill(&mut self, line: String) {
        let _ = line;
    }
    /// The lines [`ImageStore::note_fill`] and the store's own fills made in this frame. None by default.
    fn fill_notes(&self) -> Vec<String> {
        Vec::new()
    }
    /// Census counts of the frame by name (a count, never a refusal), for the frame's summary line: what a store notes without refusing
    /// (`images::name::NOTED_*`). Empty by default and unless the census tool asked.
    fn census_names(&self) -> Vec<(&'static str, u64)> {
        Vec::new()
    }
    /// A draw or dispatch is about to run the shader object `handle` (a module whose f32 denormals the device decides: its program's flag
    /// `denorm32_left`); the census tool counts each module once per frame (`float_denorm32_device_choice`). Nothing by default and unless the
    /// census tool asked.
    fn note_float_module(&mut self, handle: u64) {
        let _ = handle;
    }
    /// A draw or dispatch bound `n` buffers by the arena run behind their base (a V# that checks no offset, `Vsharp::unchecked`, RDNA2 ISA
    /// Table 35 OOB_SELECT 1 and 2, or a pointer whose extent no proof gives): the stage's refusal ring names every lane that leaves the run. The
    /// census tool counts them (`buffer_unbounded_arena_run`). Nothing by default and unless the census tool asked.
    fn note_arena_runs(&mut self, n: u32) {
        let _ = n;
    }
    /// A draw or dispatch is about to run the shader object `handle`, a module that stores a scaled texel buffer format (USCALED, SSCALED)
    /// through the raw route; the census tool counts each module once per frame (`texel_scaled_store_cvt_rule`). Nothing by default and
    /// unless the census tool asked.
    fn note_scaled_store_module(&mut self, handle: u64) {
        let _ = handle;
    }
    /// A dispatch took one of the compute launch rules the census counts (`images::name::LAUNCH_ROWS`: `dispatch_order_any_valid`,
    /// `compute_shader_en_clear_noop`, `dispatch_start_past_end`, `dispatch_ordered_append_noop`, `dispatch_tunnel_noop`); counted once per dispatch, only when the census tool asked. Nothing by default.
    fn note_compute_launch(&mut self, row: &'static str) {
        let _ = row;
    }
    /// A draw met the pixel order: row `row` of `targets::ps_rows` (the census rows `ps_store_early_late`, `ps_store_late_fallback`,
    /// `ps_noop_no_fragment_stage`, `ps_store_early_alpha_to_mask` and the split of the draws that write memory). Nothing by default and unless
    /// the census tool asked.
    fn note_ps_order(&mut self, row: usize) {
        let _ = row;
    }
    /// A draw that would have written the surface at `base` was refused or skipped: nothing of it was recorded, so
    /// a later read of the surface is of contents the frame's writer did not produce (named `read_before_write`).
    fn refused_write(&mut self, base: u64) {
        let _ = base;
    }
    /// [`ImageStore::mark_written`] for mip levels `lo..=hi` and the array layers `layers` (first, count) of the surface
    /// at `base`. The default is the whole-surface call and keeps no level or layer record.
    fn mark_written_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
        let _ = (lo, hi, layers);
        self.mark_written(base);
    }
    /// [`ImageStore::mark_written_levels`] with what the write is proven to have overwritten (`must`): a store that proves less
    /// than the whole of each level and layer it reached leaves the rest unproven (`images/cover.rs`). The default is the
    /// whole-surface call and keeps no cover.
    fn mark_written_cover(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32), must: super::super::images::Must) {
        let _ = must;
        self.mark_written_levels(base, lo, hi, layers);
    }
    fn mark_depth_cover(&mut self, base: u64, level: u32, layers: (u32, u32), _aspects: vk::ImageAspectFlags, must: super::super::images::Must) {
        self.mark_written_cover(base, level, level, layers, must);
    }
    /// ALIAS-09-tiled: a DB stencil write (or clear, `clear`) of `layers` of the depth image at `base` was reported, with DB_RENDER_CONTROL's
    /// STENCIL_COMPRESS_DISABLE (bit 5) `compress_disabled`. A stencil plane that has HTILE keeps layers it holds expanded (stencil tiles
    /// uncompressed) through a write the DB makes with the bit set; any other write, and a clear, leaves them unknown. Nothing by default.
    fn stencil_db_write(&mut self, base: u64, layers: (u32, u32), compress_disabled: bool) {
        let _ = (base, layers, compress_disabled);
    }
    /// Whether the depth target `regs` binds has a stencil plane with HTILE whose layers this store tracks, and some surface overlaps (ALIAS-09-tiled):
    /// only then is an in-place decompress draw asked for its cover proof. False by default.
    fn stencil_decompress_wanted(&self, regs: &Regs) -> bool {
        let _ = regs;
        false
    }
    /// An in-place decompress draw (DB_RENDER_CONTROL.STENCIL_COMPRESS_DISABLE, no write) proved to cover the first layer of the depth target `regs`
    /// binds whole: that layer's stencil tiles are uncompressed, so its plane holds the logical stencil (ALIAS-09-tiled). Nothing by default.
    fn stencil_decompressed(&mut self, regs: &Regs) {
        let _ = regs;
    }
    /// The in-place decompress draw was not proved to cover its target, by the name `coverproof` gave: counted `alias_stencil_expand_cover`. Nothing by default.
    fn stencil_expand_refused(&mut self, why: &'static str) {
        let _ = why;
    }
    /// [`ImageStore::mark_written`] for the array layers `layers` (first, count) of the surface's base level: a target's
    /// slice range.
    fn mark_written_layers(&mut self, base: u64, layers: (u32, u32)) {
        self.mark_written_levels(base, 0, 0, layers);
    }
    /// [`ImageStore::refused_write`] for mip levels `lo..=hi` and the array layers `layers` (first, count).
    fn refused_write_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
        let _ = (lo, hi, layers);
        self.refused_write(base);
    }
    /// A skipped draw's color target with its current slot's register proof.
    fn refused_color_target(&mut self, spec: &super::super::images::TargetSpec, _regs: &Regs, _slot: u32) {
        self.refused_write_levels(spec.base, spec.mip, spec.mip, spec.store_layers());
    }
    /// Always book this owner, even when no grouped alias proof is available.
    fn refused_storage_group(&mut self, t: &crate::gpu::desc::Tsharp, _group: &SkippedStorageGroup) {
        let (lo, hi) = super::super::images::view_range(t);
        self.refused_write_levels(t.base, lo, hi, super::super::images::texture_layers(&t.raw));
    }
    /// Bound a refused pixel storage write together with all of its color planes.
    /// A backend without the combined proof must invalidate ordinary aliases.
    fn refused_storage_with_colors(&mut self, t: &crate::gpu::desc::Tsharp, _regs: &Regs) {
        let (lo, hi) = super::super::images::view_range(t);
        self.refused_write_levels(t.base, lo, hi, super::super::images::texture_layers(&t.raw));
    }
    /// A skipped dispatch with a single known storage output. Keep its descriptor for alias bounds.
    fn refused_storage_write(&mut self, t: &crate::gpu::desc::Tsharp) {
        let (lo, hi) = super::super::images::view_range(t);
        self.refused_write_levels(t.base, lo, hi, super::super::images::texture_layers(&t.raw));
    }
    /// [`ImageStore::refused_write_levels`] by a refused or skipped writer of a depth target that writes the `aspects` (the draw's own decision,
    /// `DsRegs::facts`): a store that keeps its rows per aspect (`NativeImages`) makes the row depth only when the STENCIL aspect is not in
    /// `aspects`. The default is the aspect-blind call (every row may have reached every aspect).
    fn refused_depth_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32), aspects: vk::ImageAspectFlags) {
        let _ = aspects;
        self.refused_write_levels(base, lo, hi, layers);
    }
    /// [`ImageStore::refused_write`] for the array layers `layers` (first, count) of the surface's base level.
    fn refused_write_layers(&mut self, base: u64, layers: (u32, u32)) {
        self.refused_write_levels(base, 0, 0, layers);
    }
    /// Whether a command that runs may read mip levels `lo..=hi` and the array layers `layers` (first, count) of the
    /// surface at `base` now: None when the contents of every one are proven (the save proves them, or a command that
    /// ran wrote the level and layer this frame with no refused or skipped writer of it since), else the name the
    /// reader is refused by and the first level that fails. The hole pattern a store fills a surface with is for the
    /// hole picture only; no command that runs reads it. A store that keeps no such record says None (the default).
    fn unproven_contents(&self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Option<(&'static str, u32)> {
        let _ = (base, lo, hi, layers);
        None
    }
    /// Prove a colour LOAD over the entire render area on every layer the pass binds.
    /// Stores without attachment contents evidence fail closed.
    /// Check a prospective colour attachment using existing metadata and views only.
    fn survey_color_target(&self, _regs: &Regs, _slot: u32, _layers: u32, _area: super::super::images::CoverRect) -> Option<Vec<Hole>> {
        None
    }

    /// Batch the colour LOAD checks under the same store access.
    fn color_pass_holes(&self, requests: &[Option<super::super::draw::color_pass::Read>], area: super::super::images::CoverRect)
        -> Vec<Vec<Hole>>
    {
        requests.iter().map(|request| request.map_or_else(Vec::new, |r| self.color_load_holes(&r.surface, r.layers, area))).collect()
    }

    fn color_load_holes(&self, surface: &Surface, layers: (u32, u32), rect: super::super::images::CoverRect) -> Vec<Hole> {
        let _ = (layers, rect);
        vec![Hole::new(hole::IMAGE_CONTENTS_UNPROVEN, surface.base)]
    }
    /// Report only (the replay's `also:` list): the refusals a read of this T# would meet that need no new surface, as far
    /// as the store can tell without making or changing anything. A texture whose surface the store would first have to make
    /// or take from an earlier frame is not simulated (the list is then empty). Empty by default.
    /// Run-all visitors use these read-only queries. Some legacy survey calls also update replay counters.
    fn observe_texture(&self, _arena: &dyn Arena, _tsharp: &[u32; 8], _write: bool, _uses: ImageUses, _evidence: &mut super::allwhy::Evidence) {}

    fn observe_target(&self, _io: &Io<'_>, _regs: &Regs, _slot: Option<u32>, _locations: Option<bool>, _evidence: &mut super::allwhy::Evidence) {}
    fn observe_target_what_if(&self, io: &Io<'_>, regs: &Regs, slot: Option<u32>, locations: Option<bool>, evidence: &mut super::allwhy::Evidence, _visit: &mut super::allwhy::what_if::wifdraw::Visit<'_>) {
        self.observe_target(io, regs, slot, locations, evidence);
    }

    fn observe_refill_slots(&self, _arena: &dyn Arena, _evidence: &mut super::allwhy::Evidence) {}

    fn observe_guest_sync_range(&self, _arena: &dyn Arena, _range: GuestRange, _evidence: &mut super::allwhy::Evidence) {}

    fn observe_image_frame(&mut self, _frame: usize) {}
    fn begin_range_replay(&mut self, _identity: Option<(u64, u64)>) {}

    fn observe_image_command(&mut self, _at: At) {}

    fn finish_image_findings(&mut self, _allwhy: &mut super::allwhy::Frame) {}
    fn picture_what_if_visits(&mut self) -> Option<&mut super::allwhy::what_if::wifimg::Visits> { None }

    fn finish_image_what_if(&mut self, _scope: &mut super::allwhy::what_if::Scope) {}

    fn observe_image_writes(&mut self, _cmd: u64, _ran: bool, evidence: &mut super::allwhy::Evidence, holes: Option<super::allwhy::CommandHoles<'_>>) {
        if let Some(holes) = holes { evidence.actual_holes(holes.at, holes.holes); }
    }

    fn observed_attachment_refused(&self, _base: u64, _layer: u32) -> bool {
        false
    }

    fn observe_attachment_history(&self, _surface: &Surface, _level: u32, _layer: u32, _rect: super::super::images::CoverRect, _evidence: &mut super::allwhy::Evidence) {}
    /// Run-all only. A read of this held image used the saved replay's dense fallback.
    fn replay_map_order_unproven(&self, _base: u64, _image: Option<vk::Image>) -> bool { false }
    fn what_if_color_attachment(&self, _surface: &Surface, _level: u32, _layers: (u32, u32), _rect: super::super::images::CoverRect, _part: u8, _visit: &mut super::allwhy::what_if::wifdraw::Visit<'_>) {}
    fn what_if_clear_claims(&self, _color: &[super::super::images::ColorClearJob], _depth: Option<&super::super::images::DepthClearJob>, _visit: &mut super::allwhy::what_if::wifdraw::Visit<'_>) {}

    fn observed_carried_writers(&self, _base: u64, _lo: u32, _hi: u32, _layers: (u32, u32)) -> Vec<super::allwhy::WriterRef> {
        Vec::new()
    }

    fn observed_refused_writers(&self, _base: u64, _lo: u32, _hi: u32, _layers: (u32, u32)) -> Vec<u64> {
        Vec::new()
    }

    fn observe_image_reads(&self, _base: u64, _lo: u32, _hi: u32, _layers: (u32, u32), _evidence: &mut super::allwhy::Evidence) {}
    fn what_if_read_view(&self, base: u64, _lo: u32, _hi: u32, _layers: (u32, u32), visit: &mut super::allwhy::what_if::wifdraw::Visit<'_>) {
        use super::allwhy::what_if::{Outcome, wifdraw::DrawRule};
        visit.check(DrawRule::new("draw.attachment.non_attachment_views", "-", "Vulkan VkImageSubresourceRange; native image ledger"),
            0, Outcome::Unresolved("image_store_has_no_read_view_ledger"), Some(base));
    }

    /// WhatIf: the guest bytes and resident subresource of each mip-0 cell an attachment LOAD of `layers` reads.
    fn attachment_cells(&self, _surface: &Surface, _layers: (u32, u32)) -> Vec<(std::ops::Range<u64>, super::allwhy::writer_log::ReadVersion)> {
        Vec::new()
    }

    /// `prev` is the executed-write view of the frame that ended (WhatIf only), held at its last position.
    fn what_if_carried_cover(&self, _frame: &FrameStart, _prev: Option<&super::allwhy::WriterView>, _scope: &mut super::allwhy::what_if::Scope) {}

    /// Replay-only view of the current image incarnation at this base.
    /// Replay reads the held image and its existing device offer under the same store borrow.
    fn held_srgb_image(&self, _base: u64, _visit: &mut super::super::images::HeldSrgbVisitor<'_>) -> bool { false }

    fn survey_texture(&self, tsharp: &[u32; 8], write: bool, uses: ImageUses) -> Vec<&'static str> {
        let _ = (tsharp, write, uses);
        Vec::new()
    }
    /// Report only: the refusal a sampler of these S# dwords would meet in decode (nothing is made). None by default.
    fn survey_sampler(&self, ssharp: &[u32; 4], uses: crate::gpu::native_pass::rres_sampler::SampleUses) -> Option<&'static str> {
        let _ = (ssharp, uses);
        None
    }
    /// Replay-only sampler state decision from the actual decoder.
    fn survey_sampler_branch(&self, _ssharp: &[u32; 4], _compare: bool, _uses: crate::gpu::native_pass::rres_sampler::SampleUses) -> Option<super::super::draw::DrawBranch> {
        None
    }
    /// [`ImageStore::survey_sampler`] for the depth-compare variant when `compare`.
    fn survey_sampler_compare(&self, ssharp: &[u32; 4], compare: bool, uses: crate::gpu::native_pass::rres_sampler::SampleUses) -> Option<&'static str> {
        if compare { Some("compare_sampler_unsupported") } else { self.survey_sampler(ssharp, uses) }
    }
    /// [`ImageStore::unproven_contents`] with whether the first unproven level is so because a writer of it was refused or
    /// skipped (a cascade: it goes away when that command runs) and not because of the save. Report only.
    fn unproven_contents_why(&self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Option<(&'static str, u32, bool)> {
        self.unproven_contents(base, lo, hi, layers).map(|(n, l)| (n, l, false))
    }
    /// Only the native image store seals a draw's read decision. Other stores
    /// can still supply the same report and refusal as their ordinary lookup.
    fn unproven_draw_view(
        &self, base: u64, lo: u32, hi: u32, layers: (u32, u32), reader: u8,
        _visit: &mut super::allwhy::what_if::wifdraw::Visit<'_>,
    ) -> Option<(&'static str, u32, bool)> {
        if reader == 2 {
            self.unproven_contents(base, lo, hi, layers).map(|(name, level)| (name, level, false))
        } else {
            self.unproven_contents_why(base, lo, hi, layers)
        }
    }
    /// Replay test tool (`--dump-image`): notes the T# and S# fields of a read of `base` and the levels it asked, `line` made only when the dump
    /// is on. Nothing by default.
    fn log_read(&self, base: u64, line: &dyn Fn() -> String) {
        let _ = (base, line);
    }
    /// Replay test tool (`--dump-image`): the command (`At::seq`, `Unrun::NO_CMD` for none) the walk is at, so the store
    /// can name which commands wrote a level. Nothing by default.
    fn set_command(&mut self, seq: u64) {
        let _ = seq;
    }
    /// Replay test tool (`--dump-image`): what the store built at the guest `base` and what its ledger says of `level`
    /// and `layer`. None: the store never built an image at `base`. None by default.
    fn dump_facts(&self, base: u64, level: u32, layer: u32) -> Option<DumpFacts> {
        let _ = (base, level, layer);
        None
    }
    /// Replay test tool (`--compare-gimg`): the image built at `base` as a whole, with every command that wrote any of its levels
    /// and layers this frame. None: no image at `base`, or the store keeps no writer log. None by default.
    fn compare_facts(&self, base: u64) -> Option<CompareFacts> {
        let _ = base;
        None
    }
    /// Replay test tool (`--compare-gimg`): the images (by guest base) each command read through a texture this frame, by command
    /// key. Empty by default and when the writer log is off.
    // Only the saved replay scheduler calls these methods.
    fn take_prt_reads(&mut self) -> super::super::prtpics::Reads {
        super::super::prtpics::Reads::default()
    }

    fn note_prt_resolver_reads(&mut self) {
    }

    fn prt_picture_key(&self, _arena: &dyn Arena, _base: u64) -> Option<super::super::prtpics::ImageKey> {
        None
    }

    fn prt_picture_slot(&self, _arena: &dyn Arena, _view: super::super::bindless::ViewInfo) -> Option<super::super::prtpics::ImageKey> {
        None
    }

    fn prt_picture_facts(&self, _key: super::super::prtpics::ImageKey) -> Option<super::super::prtpics::Facts> {
        None
    }

    fn command_reads(&self) -> std::collections::BTreeMap<u64, std::collections::BTreeSet<u64>> {
        std::collections::BTreeMap::new()
    }
    /// The frame-start holes of the target at `base` that are not named yet: its contents at the start of the frame, as
    /// far as the save does not prove them (unproven contents, DCC, depth, HTILE, stencil), each with the surface's
    /// whole area. A draw that reads the target's old contents names them. None by default.
    fn start_holes(&self, base: u64) -> Vec<Hole> {
        let _ = base;
        Vec::new()
    }
    fn depth_start_holes(&self, base: u64, _layers: (u32, u32), _stencil: bool) -> Vec<Hole> {
        self.start_holes(base)
    }

    /// The pieces a draw into the depth surface at `base` (target layers `layers`: first, count) is cut into where a partially resident plane's
    /// FAULT_BEHAVIOR acts on a page that is not resident (covdbz4, `images/prtfault.rs`); None where the draw is not cut (the default: a store
    /// with no depth image, and every draw whose planes ask nothing of a missing page).
    fn prt_fault_pieces(&self, _arena: &dyn Arena, _base: u64, _layers: (u32, u32), _ask: &super::super::images::PrtFaultAsk)
        -> Result<Option<super::super::images::PrtFaultCut>, &'static str> {
        Ok(None)
    }

    /// The scratch plan of a draw the cut does not serve (covdbz6, `images/prtfault.rs`: the scratch round trip): the holes of each plane the draw uses per
    /// layer of `layers` (first, count) inside its region, and the values the scratch holds over them. Ok(None) where there is no hole (the draw is as it is);
    /// Err with a name where it cannot be served. The default (a store with no depth image): no hole.
    fn prt_fault_scratch_plan(&self, _arena: &dyn Arena, _base: u64, _layers: (u32, u32), _ask: &super::super::images::PrtScratchAsk)
        -> Result<Option<super::super::images::PrtScratchPlan>, &'static str> {
        Ok(None)
    }

    /// The scratch depth/stencil image for the depth surface at `base` and its view over `layers` (first, count) (covdbz6, `images/prtscratch.rs`), made
    /// on the first call and kept. The default refuses by name.
    fn prt_fault_scratch(&mut self, _base: u64, _layers: (u32, u32), _level: u32) -> Result<Surface, &'static str> {
        Err("target_prt_fault_scratch_unmade")
    }

    /// Whether a running group's image generation or owed bytes require a rebind.
    fn group_refill_owed(&self, uses: &[RefillUse], _depth: Option<Surface>) -> bool {
        self.refill_owed(uses)
    }

    /// Whether the DB attachment is already bound with the requested layout.
    fn depth_planned(&self, regs: &Regs) -> bool {
        let _ = regs;
        true
    }
    /// One line on what the store did with surfaces of earlier frames in this frame (for the frame's text); None by default.
    fn carry_note(&self) -> Option<String> {
        None
    }
    /// Bytes the store holds only until a submit has completed (host staging of uploads, a replaced plane scratch buffer): the walk settles when this passes its budget. 0 for a store that holds none.
    fn held_bytes(&self) -> u64 {
        0
    }
    /// A [`Recorder::settle`] completed: everything recorded so far has run, so what [`ImageStore::held_bytes`] counts is freed.
    fn settled(&mut self, _rec: &mut dyn Recorder) {}
    /// The next frame of a session starts (every earlier frame was submitted and waited for): what was written is
    /// remembered, the frame's own record starts empty. Nothing by default.
    fn begin_frame(&mut self, f: &FrameStart) {
        let _ = f;
    }
    /// The guest memory `(start, bytes)` of every surface the store holds (the live write-watch probe counts CPU-written pages
    /// under them: `wwprobe`). Empty by default.
    fn held_ranges(&self) -> Vec<(u64, u64)> {
        Vec::new()
    }
    /// A live engine's store frees the surfaces it retires (replaced, grown, their plane taken) once the device is finished with
    /// them, instead of keeping them until the store goes. Called once before the first frame. Nothing by default.
    fn set_live_retire(&mut self) {}
    /// The live host's book of its own refused work: from now on the store lists the surface bases a command fetched for writing or
    /// would have written ([`ImageStore::take_attempted`]), so the host can name the command that left a surface unwritten. Off (and
    /// free) by default; the replay never turns it on.
    fn track_writers(&mut self) {}
    /// The surface spans queue `slot` fetched for writing, or that a refused or skipped writer of its call would have written, since the
    /// last call (`attempted`), and the spans its call recorded work into (`written`: what ends a link from a reader to an earlier refused
    /// writer). The command the host just ran is the one that did it; queues record at the same time, so each has its own lists.
    /// Replaces both vectors' contents; empty unless [`ImageStore::track_writers`] is on.
    fn take_attempted(&mut self, _slot: usize, attempted: &mut Vec<Span>, written: &mut Vec<Span>) {
        attempted.clear();
        written.clear();
    }
    /// A live engine's flip: the game gave back these guest ranges (sorted, joined, `[start, end)`): every surface whose memory meets one
    /// is retired (`set_live_retire`). Nothing by default.
    fn retire_ranges(&mut self, gone: &[(u64, u64)]) {
        let _ = gone;
    }
    /// A live engine's flip: free the retired surfaces whose last use on every queue has completed (`RetireGate`). Nothing by default.
    fn reap(&mut self, gate: &dyn RetireGate) {
        let _ = gate;
    }
    /// The surfaces (guest base) a command of an earlier frame of the session wrote, tried to write (fetched for writing), or
    /// a refused or skipped one would have written: the save's GPU texels (`Arena::gpu_image`) no longer hold their contents.
    /// Empty by default.
    fn written_bases(&self) -> BTreeSet<u64> {
        BTreeSet::new()
    }
    /// The guest memory of those surfaces ([`ImageStore::written_bases`]): another surface that shares it holds what they wrote.
    fn written_ranges(&self) -> super::arena::RangeSet {
        super::arena::RangeSet::default()
    }
    /// The lowest guest address above `base` where the bytes of an image the store holds are newer than the arena's (an image a command of
    /// this frame wrote, or the contents the save holds of one): a read by address that starts at `base` is bound to end there
    /// (`compute::unbounded_cap`). The engine's own registry of images, from the ledger's stamps; no save is needed. None (the default): no
    /// image of the store is newer than the arena's bytes above `base`.
    fn guest_cut(&self, arena: &dyn Arena, base: u64) -> Option<u64> {
        arena.gpu_image_from(base)
    }
    /// Starts the list of image uses the resolve of one rendering group asks this store to serve (`refill_watch_end` returns it). Nothing by default.
    fn refill_watch_begin(&mut self) {}
    /// The image uses (textures, storage views, targets) asked since [`ImageStore::refill_watch_begin`], and stops the list. Empty by default.
    fn refill_watch_end(&mut self) -> Vec<RefillUse> {
        Vec::new()
    }
    /// A command whose descriptors a shader wrote (the device picks the image slot, so no T# is known to the CPU): every image a slot of the
    /// bindless table views has the cells a write left owed refilled first (outside any rendering instance), or is refused by the name of
    /// what cannot be given. The use is noted for the draw lane's group while it watches. Nothing by default.
    fn refill_for_slots(&mut self, io: &mut Io<'_>) -> Result<(), &'static str> {
        let _ = io;
        Ok(())
    }
    /// Whether any of `uses` (a group's resolve) owes a refill now: a write over the guest memory of an image the group holds left a
    /// cell of its view older than the arena's bytes after the group began. A pure query (nothing is recorded). When true the group
    /// ends before the copy is recorded (Vulkan: no transfer command inside a render pass instance) and a new one resolves its
    /// resources again. False by default; one emptiness test while nothing is marked.
    fn refill_owed(&self, uses: &[RefillUse]) -> bool {
        let _ = uses;
        false
    }
    /// A dispatch's storage view `tsharp` (stored to, never read and never updated by an atomic in that dispatch) is about to be bound, and `rects` (asked only
    /// when a cell of the view is owed a refill: one call, nothing built otherwise) gives the texels of the T#'s base level the dispatch's stores are proven to
    /// overwrite, as (layer, rectangle) (`storeproof::dispatch_rects`). A cell of the view whose rectangles cover the whole level is not served or refused by
    /// the bind that follows (`texture_used` of this T#): Vulkan gives a fully overwritten image no need of its old contents, and the dispatch is no reader of
    /// them. The marks stay until [`ImageStore::refill_overwritten`] says the dispatch was recorded. Nothing by default (a store without it serves or refuses as before).
    fn refill_overwrite(&mut self, tsharp: &[u32; 8], rects: &dyn Fn() -> Vec<(u32, super::super::images::CoverRect)>) {
        let _ = (tsharp, rects);
    }
    /// The dispatch that stored through the view of `base` at `level` was recorded, and `rects` (asked only when the image has a cell owed) gives the texels of
    /// that level its stores are proven to overwrite: every (level, layer) cell they cover whole holds the image's own bytes, so the arena's older ones are not
    /// owed it. Nothing by default.
    fn refill_overwritten(&mut self, base: u64, level: u32, rects: &dyn Fn() -> Vec<(u32, super::super::images::CoverRect)>) {
        let _ = (base, level, rects);
    }
    /// Replay-only observation at the native lazy-refill guards.
    fn refill_overwrite_sealed(
        &mut self, tsharp: &[u32; 8], rects: &dyn Fn() -> Vec<(u32, super::super::images::CoverRect)>,
        _: &mut rdna::seal::Evaluation<'_, rdna::seal::On>,
    ) {
        self.refill_overwrite(tsharp, rects);
    }
    fn refill_overwritten_sealed(
        &mut self, base: u64, level: u32, rects: &dyn Fn() -> Vec<(u32, super::super::images::CoverRect)>,
        _: &mut rdna::seal::Evaluation<'_, rdna::seal::On>,
    ) {
        self.refill_overwritten(base, level, rects);
    }
    /// After `refill_overwritten`, for the same recorded dispatch: its proven rectangles with the store's T# words, for the DCC keys the store rewrote
    /// (`images/dcckeys.rs`, `store_proved_dcc_overwrite`; live only). Nothing by default.
    fn store_proved_dcc_overwrite(&mut self, words: &[u32; 8], base: u64, level: u32, rects: &dyn Fn() -> Vec<(u32, super::super::images::CoverRect)>) {
        let _ = (words, base, level, rects);
    }

    /// Whether a buffer reader of `r` is owed a [`ImageStore::sync_to_arena`]: an image whose guest memory meets `r` holds the newest bytes,
    /// or the save names GPU-image memory in `r` that no image of the store covers. A pure query (nothing is recorded); false by default.
    fn guest_sync_owed(&self, arena: &dyn Arena, r: GuestRange) -> bool {
        let _ = (arena, r);
        false
    }
    /// Report only: the name [`ImageStore::sync_to_arena`] of `r` would refuse by, or None when it would serve every image that meets
    /// `r` (or none does). Nothing is recorded. None by default.
    fn guest_sync_refusal(&self, arena: &dyn Arena, r: GuestRange) -> Option<&'static str> {
        let _ = (arena, r);
        None
    }
    /// Replay-only branch from the same preflight the image copy executes.
    fn guest_sync_branch(&self, _arena: &dyn Arena, _r: GuestRange) -> Option<super::super::draw::DrawBranch> {
        None
    }
    /// The same preflight decided under a sealed evaluation (the run-all diagnostics only).
    fn guest_sync_sealed(&self, _evaluation: &mut rdna::seal::Evaluation<'_, rdna::seal::On>, _arena: &dyn Arena, _r: GuestRange) {}
    /// Puts the guest-layout bytes of every image whose newest copy is the image's and whose guest memory meets `r` into the arena's device
    /// copy, in the recorder's order, before a buffer reader of `r` (an indirect argument, a V#, a texel buffer, a pointer, an index or a
    /// vertex fetch): `vkCmdCopyImageToBuffer` of each level and layer, then the engine's tile kernel into the arena run, then the memory is
    /// declared written. Returns the images synced. Err: the name the reader is refused by (the image's bytes cannot be given exactly:
    /// compressed, a layout the engine has none for, two homes, unproven contents). Not inside a rendering instance. Ok(0) by default.
    fn sync_to_arena(&mut self, io: &mut Io<'_>, r: GuestRange) -> Result<u32, &'static str> {
        let _ = (io, r);
        Ok(0)
    }
    /// The syncs of this frame so far: (images, guest bytes written). Zero by default.
    fn guest_syncs(&self) -> (u64, u64) {
        (0, 0)
    }
    fn live_cell_range(&self, _surface: Surface, _layer: u32) -> Option<GuestRange> { None }
    fn live_cell_stamps(&self, _surface: Surface, _layer: u32, _rect: super::super::images::CoverRect) -> Option<(GuestRange, u64, u64)> { None }
    fn live_view_layer(&self, surface: Surface, layer: u32, layers: (u32, u32)) -> Option<GuestRange> {
        if layers == (layer, 1) { self.live_cell_range(surface, layer) } else { None }
    }
    fn live_view_stamps(&self, surface: Surface, layer: u32, layers: (u32, u32), rect: super::super::images::CoverRect) -> Option<(GuestRange, u64, u64)> {
        if layers == (layer, 1) { self.live_cell_stamps(surface, layer, rect) } else { None }
    }
    fn live_complete_stamps(&self, _surface: Surface, _layer: u32, _layers: (u32, u32)) -> Option<(GuestRange, u64, u64)> { None }
    fn live_dispatch_prior(&self, _base: u64, _image: vk::Image, _layers: (u32, u32)) -> bool { false }
    fn mark_dispatch_update(&mut self, _io: &mut Io<'_>, _cb: vk::CommandBuffer, surface: Surface, layers: (u32, u32)) {
        self.mark_written_cover(surface.base, 0, 0, layers, super::super::images::Must::Nothing);
    }
    fn reserve_dispatch_cell(&mut self, _io: &mut Io<'_>, _cb: vk::CommandBuffer, _surface: Surface, _layers: (u32, u32)) {}
    fn mark_dispatch_volume(&mut self, _io: &mut Io<'_>, _cb: vk::CommandBuffer, surface: Surface) {
        self.mark_written_cover(surface.base, 0, 0, (0, 1), super::super::images::Must::Whole);
    }
    fn mark_dispatch_rect(&mut self, _io: &mut Io<'_>, _cb: vk::CommandBuffer, surface: Surface,
        level: u32, layer: u32, _layers: (u32, u32), rect: super::super::images::CoverRect) {
        self.mark_written_cover(surface.base, level, level, (layer, 1), super::super::images::Must::Rect { rect, extent: (0, 0) });
    }

    /// A live engine, one store behind a short lock for every queue (`live::LockedImages`): the queue (`slot`) whose fetch follows (the
    /// write ledger books its writes to that queue). Nothing by default.
    fn live_caller(&mut self, slot: usize) {
        let _ = slot;
    }
    /// A live engine with a sparse binder (`images/sparse`): the store follows the game's map changes through it. Nothing by default.
    fn preserve_sparse_depth(&mut self, _io: &mut Io<'_>, _change: &super::super::images::sparse::feed::ImageChange) -> bool { false }
    fn abandon_sparse_depth(&mut self) {}
    fn apply_sparse_depth(&mut self, _io: &mut Io<'_>, _changes: &[super::super::images::sparse::feed::ImageChange]) {}
    fn attach_sparse(&mut self, host: Option<super::super::images::sparse::host::SharedBinder>, lane: Arc<super::super::images::sparse::feed::SparseLane>, pending: Arc<super::super::images::sparse::host::PendingMaps>) {
        let _ = (host, lane, pending);
    }
    /// The game's map changes the change feed left (`PendingMaps`) are applied with this call's recorder: dense images zeroed or read again, the
    /// units that became resident of a sparse image given their texels. Nothing by default; the live engine calls it at a texture fetch when
    /// `PendingMaps::waiting`.
    fn map_work(&mut self, io: &mut Io<'_>) {
        let _ = io;
    }
    /// A live engine's images across queues: an image a reshape replaces is buried there (`ImageLife::bury`). Nothing by default.
    fn set_live_life(&mut self, life: Arc<super::super::imagelife::ImageLife>) {
        let _ = life;
    }
    /// A live engine's record of its in-flight consumer calls: a retired image is freed only when no call that began before its
    /// retirement is still running (`lockstat::Flight`). Nothing by default.
    fn set_live_flight(&mut self, flight: Arc<super::super::lockstat::Flight>) {
        let _ = flight;
    }
}

// ---------------------------------------------------------------------------------------------
// Lane F: shaders
// ---------------------------------------------------------------------------------------------

/// A graphics pair as the draw's registers name it. Each value is `compute::content_hash` of the stage's words up
/// to `compute::program_extent` (the census `code_hash`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GraphicsKey {
    /// The vertex-side stage (ES on this hardware, the census `es`).
    pub vertex: u64,
    /// None: the draw has no pixel stage.
    pub pixel: Option<u64>,
    /// The form of the vertex stage. None: the plain form (a direct draw, or an indirect one whose vertex shader
    /// names no start-instance slot). Some(slot): the base-instance form of an indirect draw, which takes the
    /// start instance from user-data word `slot` (`census::header_instance_slot`: the vertex shader object's header).
    /// A pair of the other form is never the answer to a lookup.
    pub instance_slot: Option<u8>,
    /// The shared store's key of the pair (`store::shared::SharedKey`: what the pair is made of, not where it was
    /// saved), when the replay uses the shared store; the stages' code hashes above must agree with the entry's.
    pub key: Option<u64>,
    /// The key of the pair with its typed buffers read at run time (the whole-game set's form), when the pair has any and the
    /// replay uses that set: asked only when `key` has no entry. Err: the refusal the form is given by.
    pub rt: Option<Result<u64, &'static str>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GfxStage {
    Vertex,
    Pixel,
}

/// What a second form (`forms`) made of a program's stages that the stored program has not: the generated minimal pixel stage of a draw whose
/// game binds no pixel program (or never invokes it) and that needs a pixel-stage output (`rdna::translate::psout`), and the vertex object made
/// again with `nextStage` FRAGMENT where the stored vertex object was made for a program with no fragment stage. The form owns the objects it made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Generated {
    /// Every stage is the stored program's.
    #[default]
    No,
    /// The fragment object is the form's own.
    Pixel,
    /// The fragment and the vertex object are the form's own.
    PixelAndVertex,
}

/// What the store holds for a pair: shader objects plus what the draw must bind.
#[derive(Clone, Debug)]
pub struct GraphicsProgram {
    pub vertex: vk::ShaderEXT,
    pub pixel: Option<vk::ShaderEXT>,
    pub set_layout: vk::DescriptorSetLayout,
    pub pipeline_layout: vk::PipelineLayout,
    pub bindings: Vec<(GfxStage, CsBinding)>,
    /// The program's images and samplers are in the bindless table (its layout is `[table, own set]`).
    pub bindless: bool,
    /// With `bindless`: (stage, plan resource index, the array's binding in the table) of each image and sampler the
    /// stored translation reads, and each storage image.
    pub bindless_slots: Vec<(GfxStage, u32, u32)>,
    /// A bindless program's buffer resources: (stage, resource, push set binding). Its translation numbers the push set
    /// without the images and samplers the table holds, so the bindings of the stage preparation do not apply.
    pub buffer_slots: Vec<(GfxStage, u32, u32)>,
    /// The buffers and global bases the stored translation reads by device address (`Spec::addresses`, the dyn_buffers form):
    /// (stage, plan resource index). They have no descriptor; the draw writes each one's address into the stage's SGPR data.
    pub addressed: Vec<(GfxStage, u32)>,
    /// The descriptor binding of each stage's loop-watchdog scratch buffer (a stage with a loop has one: a PC safety
    /// record, not one of the game's inputs; the draw gives each draw its own zeroed slot and reads them back).
    #[cfg(feature = "loop-watchdog")]
    pub watchdogs: Vec<(GfxStage, u32)>,
    /// Each stage's storage images: (stage, plan resource index, descriptor binding).
    pub storage_images: Vec<(GfxStage, u32, u32)>,
    /// Each stage's depth comparison samplers: (stage, plan resource index, descriptor binding).
    pub compare_samplers: Vec<(GfxStage, u32, u32)>,
    /// The pixel stage was built with the early depth and stencil tests (the game's own DEPTH_BEFORE_SHADER bit).
    pub ps_early_tests: bool,
    /// The order of the depth and stencil tests the pixel stage was built to declare beyond the game's DEPTH_BEFORE_SHADER (`Spec::tests_declare`,
    /// from the program's own DB_SHADER_CONTROL by `targets::tests_declare_of`): the draw's own word must give the same one, else the program
    /// met two order values (`ps_shader_control_differs`).
    pub ps_tests_declare: rdna::translate::TestsDeclare,
    /// The pixel stage was built with the pixel interlock (`Spec::pops_interlock`: the draw's PRIMITIVE_ORDERED_PIXEL_SHADER on a device that
    /// offers it, `targets::pops_form`): the draw's own word must give the same form.
    pub ps_pops_interlock: bool,
    pub pops_delivery_mask: u32,
    /// Whether the vertex and the pixel module leave their f32 denormals to the device (`spirv_code::denorm32_left`): the draw tells the image
    /// store the modules it ran by their handles, for the replay census's row `float_denorm32_device_choice` (`ImageStore::note_float_module`).
    pub denorm32_left: [bool; 2],
    /// The set layout is a push layout (its descriptors fit the least `maxPushDescriptors`): the draw pushes them. Else
    /// an ordinary set is allocated for the draw and bound.
    pub push: bool,
    /// The class of each colour slot the pixel stage exports (None: not exported), as the store built it. The draw
    /// refuses a target of another class (`mrt_class_mismatch`).
    pub mrt: MrtClasses,
    /// The program's own objects (set layouts, push ranges): what a second form's fragment object is created against
    /// (`forms`). None in a program a test built.
    pub objects: Option<crate::gpu::native_pass::direct::store::PreparedObjects>,
    /// Set on a second form (`forms::FormService`): the form's colour outputs, which the draw maps its attachments by instead of
    /// the stage's stored form's (`StageIo::mrt_*`).
    pub form: Option<super::super::forms::MrtMap>,
    /// Set on a second form that holds a generated pixel stage (`forms::build_generated`): the draw binds `pixel` though its stage pair has no pixel stage.
    pub generated: Generated,
    /// Set on a rect-list form (`forms::FormService::lookup_rect`): the geometry shader object that completes each rectangle's fourth
    /// corner (`rdna::translate::gs::rect_list_gs`), bound beside the form's own vertex object (made with the geometry stage as its next
    /// stage). None in every stored program.
    pub geometry: Option<vk::ShaderEXT>,
    /// Set on a copy form (`forms::FormService::lookup_copy`, a depth or stencil copy draw): the pipeline layout and set layout of the plane's set 1, which the draw
    /// binds beside the program's own set 0. None in every other program.
    pub copy: Option<CopyBind>,
}

/// The plane set of a copy form: its extended pipeline layout (the program's set 0 and the plane's set 1, the program's push ranges) and the plane set's layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyBind {
    pub layout: vk::PipelineLayout,
    pub set_layout: vk::DescriptorSetLayout,
}

impl GraphicsProgram {
    /// The program of a draw built with no fragment stage (`targets::ps_no_consumer`, DB_SHADER_CONTROL.EXEC_ON_NOOP clear and no consumer of
    /// the pixel program): the same vertex shader and layouts, nothing of the pixel stage bound or checked. A clone of the program's small
    /// tables, made only for a draw that has no consumer.
    pub fn without_pixel(&self) -> GraphicsProgram {
        let mut p = self.clone();
        p.pixel = None;
        p.bindings.retain(|(s, _)| *s != GfxStage::Pixel);
        p.bindless_slots.retain(|(s, ..)| *s != GfxStage::Pixel);
        p.buffer_slots.retain(|(s, ..)| *s != GfxStage::Pixel);
        p.addressed.retain(|(s, _)| *s != GfxStage::Pixel);
        #[cfg(feature = "loop-watchdog")]
        p.watchdogs.retain(|(s, _)| *s != GfxStage::Pixel);
        p.storage_images.retain(|(s, ..)| *s != GfxStage::Pixel);
        p.compare_samplers.retain(|(s, ..)| *s != GfxStage::Pixel);
        p.ps_early_tests = false;
        p.ps_tests_declare = rdna::translate::TestsDeclare::Nothing;
        p.ps_pops_interlock = false;
        p.pops_delivery_mask = 0;
        p.denorm32_left[1] = false;
        p.mrt = [None; 8];
        p.form = None;
        p.generated = Generated::No;
        p
    }
}

/// Lane F: the native store built from this save (only under `temp/perf-runs/m1-store/`). Lookup only, nothing
/// compiles in a frame. A miss is [`hole::STORE_MISS`]; a pair or program the store refused when it was built
/// returns that refusal's name. Compute programs: [`ComputeStore::compute`] (`compute.rs`).
pub trait ShaderStore: ComputeStore {
    fn conditional_compute(
        &self, _id: ComputeId, _ordinary: vk::ShaderEXT, _inputs: &dyn rdna::native_lowering::CommandInputs,
    ) -> Option<Arc<super::super::savedstore::ConditionalCompute>> {
        None
    }

    fn graphics(&self, key: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str>;

    fn what_if_bound_graphics(
        &self, _key: &GraphicsKey, _stage: GfxStage, _shader: vk::ShaderEXT,
    ) -> Result<Arc<super::allwhy::what_if::translation_seal::Adopted>, &'static str> {
        Err("selected_graphics_artifact_unavailable")
    }

    fn what_if_bound_compute(
        &self, _id: &ComputeId, _lookup: super::super::compute::ComputeLookup<'_>, _shader: vk::ShaderEXT,
    ) -> Result<Arc<super::allwhy::what_if::translation_seal::Adopted>, &'static str> {
        Err("selected_compute_artifact_unavailable")
    }

    fn what_if_stopped_compute(
        &self, _id: &ComputeId, _name: &'static str, _lookup_name: &'static str, _selector: Option<u64>,
    ) -> Result<Arc<super::allwhy::what_if::translation_seal::Adopted>, &'static str> {
        Err("compute_stop_origin_unavailable")
    }

    fn what_if_stopped_graphics(
        &self, _key: &GraphicsKey, _stage: GfxStage, _name: &'static str,
    ) -> Result<Arc<super::allwhy::what_if::translation_seal::Adopted>, &'static str> {
        Err("graphics_stop_origin_unavailable")
    }

    fn what_if_form_origin(&self, _program: &GraphicsProgram) -> Option<Arc<super::allwhy::what_if::translation_seal::Adopted>> {
        None
    }

    fn what_if_form_refusal(&self, _key: &super::super::forms::FormKey, _name: &'static str) -> Option<Arc<super::allwhy::what_if::translation_seal::Adopted>> {
        None
    }

    fn what_if_graphics_table_shader(
        &self, _key: &GraphicsKey, _program: &GraphicsProgram, _stage: rdna::translate::Stage,
        _code: &super::super::stagedecode::Code, _form: Option<&super::super::forms::FormSource>,
        _draw_index: rdna::translate::TableProbeDrawIndex,
    ) -> Result<super::super::compute::ReplayTableShader, &'static str> {
        Err("table_probe_graphics_spec_unavailable")
    }

    fn observe_compute(&self, _id: &ComputeId, _lookup: super::super::compute::ComputeLookup<'_>) -> Result<CsProgram, &'static str> {
        Err("unknown:compute_store_lookup")
    }
    /// The serialized specialization for this header and, when supplied, the
    /// dispatch's resource facts. WhatIf needs no driver object to read it.
    fn what_if_compute_spec(
        &self, _id: &ComputeId, _header: &super::super::compute::DispatchHeader, _rsrc1: u32,
        _resources: Option<&super::super::compute::WhatIfComputeResources>,
    ) -> Result<&str, &'static str> {
        Err(super::super::compute::refusal::STORE_MISS)
    }

    /// The second form of a pixel program a draw needs (`forms`): the same program with its colour outputs typed by the draw's
    /// targets, or as the dual-source form. It is translated and created on first use, in the background, and kept for the
    /// session only. A store with no service refuses by the name the draw had before forms existed.
    fn wait_for_form(&self, _pending: super::super::forms::PendingForm) -> Result<bool, &'static str> {
        Err(super::super::forms::refusal::UNPREPARED)
    }

    fn second_form(&self, req: &super::super::forms::FormRequest<'_>) -> super::super::forms::Form {
        super::super::forms::Form::Refused(if req.key.dual { super::super::drawstate::refusal::BLEND_DUAL_SOURCE } else { super::super::draw::refusal::MRT_CLASS_MISMATCH })
    }
    /// The rect form of a program a rect-list draw needs (`forms::build_rect`): its vertex object and a geometry object that completes each
    /// rectangle's fourth corner, made on first use in the background and kept for the session only. A store with no service refuses by name.
    fn rect_form(&self, req: &super::super::forms::RectRequest<'_>) -> super::super::forms::Form {
        let _ = req;
        super::super::forms::Form::Refused(super::super::forms::refusal::NO_SOURCE)
    }
    /// The copy form of a program a depth or stencil copy draw needs (`forms::build_copy`): the draw's vertex stage (and the rect geometry stage of a
    /// rect list) made again with the plane-fetch pixel stage, all against the program's set 0 and the plane's set 1; made on first use in the background and
    /// kept for the session only. A store with no service refuses by name.
    fn copy_form(&self, req: &super::super::forms::CopyRequest<'_>) -> super::super::forms::Form {
        let _ = req;
        super::super::forms::Form::Refused(super::super::forms::refusal::NO_SOURCE)
    }
    /// Candidates for saved code with no adjacent shader object. Module keys also
    /// require independent evidence of read-only module backing in the saved frame.
    fn headerless_compute(&self) -> Vec<super::super::compute::ReplayKey> {
        Vec::new()
    }
    /// The installed prepared compute forms a saved registration may be held by: the complete instruction words, the evidence
    /// kind, the local size, the translation-relevant register bits and the partial-tail support of each (`ReplayForms::holds`).
    /// A hash alone only indexes them. Empty without a store.
    fn headerless_forms(&self) -> crate::gpu::native_pass::direct::store::compute::ReplayForms {
        Default::default()
    }
    /// Why the store input refused the dispatch whose packet is at `packet` (the name `storecap` wrote), when the
    /// store has no program for it: a miss then names what is missing instead of `store_miss`. None: not known.
    fn compute_refusal(&self, packet: u64) -> Option<&'static str> {
        let _ = packet;
        None
    }
    /// The lax store's program for `id` (`--run-all` only: the caller asks after `compute`/`compute_for` refused it, and only
    /// when the replay runs every command), with its slots and the forms it was taken in. None: no lax store, or no program.
    fn lax_compute(&self, id: &ComputeId, specs: Option<&DispatchSpecs>) -> Option<LaxProgram> {
        let _ = (id, specs);
        None
    }
}

// ---------------------------------------------------------------------------------------------
// Lanes B and G: consumers the walk calls
// ---------------------------------------------------------------------------------------------

/// What a consumer is handed with each command.
pub struct Ctx<'a> {
    pub io: Io<'a>,
    pub images: &'a mut dyn ImageStore,
    pub shaders: &'a dyn ShaderStore,
    /// Commands skipped so far that may have written memory (a replay's book; none in a live engine, which skips
    /// nothing). A consumer that skips a command it cannot prove writes nothing notes the ranges it would have
    /// written here (`note`, `note_image`), or `raise`s when it cannot know them.
    pub unrun: UnrunBook<'a>,
    /// The device address of the GPU refusal ring (`ring.rs`), for the shaders that append to it; 0 where there is none.
    pub ring: u64,
    /// Where a lane leaves its notes on an image table's entries for the ring's holes (`ring::TableNote`); none where
    /// there is no ring.
    pub notes: Option<super::super::ring::Notes>,
    /// The command gates of the ring (`ring::Gates`): a bindless command takes its gate blocks from here for its push constants
    /// (`rdna::translate::ring::PUSH_GATE`); none where there is no ring (every `take` is 0).
    pub gates: super::super::ring::Gates,
    pub(crate) indirect_draw: Option<Result<super::super::reader::IndirectDraw, &'static str>>,
    pub(crate) graphics: Option<super::super::reader::GraphicsSelections>,
    pub(crate) retried_forms: Option<&'a [super::super::forms::PendingForm]>,
    pub(crate) pending_form: std::cell::Cell<Option<super::super::forms::PendingForm>>,
}

impl<'a> Ctx<'a> {
    pub(crate) fn defer_form(&self, pending: super::super::forms::PendingForm) {
        if self.retried_forms.is_some_and(|retried| !retried.contains(&pending)) {
            self.pending_form.set(Some(pending));
        }
    }

    /// The replay's context: the walk keeps the unrun book.
    pub fn replay(io: Io<'a>, images: &'a mut dyn ImageStore, shaders: &'a dyn ShaderStore, unrun: &'a mut Unrun) -> Ctx<'a> {
        Ctx { io, images, shaders, unrun: UnrunBook::replay(unrun), ring: 0, notes: None, gates: super::super::ring::Gates::none(), indirect_draw: None, graphics: None, retried_forms: None, pending_form: std::cell::Cell::new(None) }
    }

    /// A live call's context: the call's own delta over the shared book (`UnrunBook::live_call`).
    pub fn live_call(io: Io<'a>, images: &'a mut dyn ImageStore, shaders: &'a dyn ShaderStore, unrun: UnrunBook<'a>) -> Ctx<'a> {
        Ctx { io, images, shaders, unrun, ring: 0, notes: None, gates: super::super::ring::Gates::none(), indirect_draw: None, graphics: None, retried_forms: None, pending_form: std::cell::Cell::new(None) }
    }

    /// A live engine's context: it runs every command, so there is no unrun book.
    pub fn live(io: Io<'a>, images: &'a mut dyn ImageStore, shaders: &'a dyn ShaderStore) -> Ctx<'a> {
        Ctx { io, images, shaders, unrun: UnrunBook::live(), ring: 0, notes: None, gates: super::super::ring::Gates::none(), indirect_draw: None, graphics: None, retried_forms: None, pending_form: std::cell::Cell::new(None) }
    }
}

/// Lane B: called by the walk at each draw, with the register file after the packet's own writes (`c.regs`).
/// A skipped draw names its hole (address and screen area) and returns the verdict for the rows.
pub trait DrawConsumer {
    /// Single-frame strict replay only, selected before the first ring allocation.
    fn select_indirect_trace(&mut self, _windows: &str) -> bool { false }
    fn copy_indirect_trace(&mut self, _rec: &mut dyn Recorder) -> Option<super::super::draw::indirect_trace::Pending> { None }
    fn take_table_census(&mut self) -> Option<super::super::compute::TableExtentCounts> { None }
    fn take_census_rows(&mut self) -> super::allwhy::CensusRows { Default::default() }
    fn draw(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>) -> Verdict;
    fn what_if_stages(&mut self, _at: At, _c: &CommandCtx<'_>, _cx: &mut Ctx<'_>, _scope: &mut super::allwhy::what_if::Scope) {}
    fn draw_observed(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, _evidence: &mut super::allwhy::Evidence) -> Verdict {
        self.draw(at, c, cx)
    }
    fn draw_what_if(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, evidence: &mut super::allwhy::Evidence, _scope: &mut super::allwhy::what_if::Scope) -> Verdict {
        self.draw_observed(at, c, cx, evidence)
    }
    fn what_if_binding_ranges(&self, _at: &At, _c: &CommandCtx<'_>, _cx: &Ctx<'_>, capture: &super::allwhy::what_if::wifrange::Capture<'_>) {
        use super::allwhy::what_if::wifrange::{RangeRule, Watch};
        capture.unknown(RangeRule::ResourcePlan, "draw_binding_visitor_unavailable");
    }
    /// Research build (`live5-timing`): the draw as the live engine treats it (not run, its writes noted).
    #[cfg(feature = "live5-timing")]
    fn not_run(&mut self, _at: &At, _c: &CommandCtx<'_>, _cx: &mut Ctx<'_>) -> Verdict {
        Verdict::Skip("live_draw_not_run")
    }
    /// Ends an open rendering instance. The walk calls it before anything it records itself (a CP op, a read
    /// back, a dispatch, the final copy); the next draw begins rendering again.
    fn close(&mut self, cx: &mut Ctx<'_>);
    /// The next frame of a session starts: per-frame state (a ring of draw data, the last recorded state) starts over.
    fn begin_frame(&mut self) {}
    /// Called once after the last command and the final copy, before the final submit: what the draws left on the
    /// device that only the CPU can name (a hole per finding). Nothing by default.
    fn frame_end(&mut self, _cx: &mut Ctx<'_>) {}
}

#[derive(Clone, Copy)]
pub enum WhatIfImageSpecError {
    Unavailable(&'static str),
    Refused(&'static str),
}

/// Lane G: called by the walk at each dispatch, as `compute::DispatchSink` (`program`: the registered content
/// hash), with the seam's context. A skipped dispatch names its hole and returns the verdict for the rows.
pub trait DispatchConsumer {
    fn take_table_census(&mut self) -> Option<super::super::compute::TableExtentCounts> { None }
    /// Used only by the setup-selected diagnostic replay.
    fn what_if_group_limits(&self) -> Option<[u32; 3]> { None }
    fn what_if_resource_specs(&self, _at: &At, _regs: &Regs, _cx: &Ctx<'_>, plan: &rdna::analysis::Plan) -> Vec<super::super::compute::ReplayResourceSpec> {
        vec![super::super::compute::ReplayResourceSpec::Missing("compute_descriptor_reader_unavailable"); plan.resources.len()]
    }

    fn what_if_compute_specs(
        &self, _at: &At, _program: u64, _regs: &Regs, _cx: &Ctx<'_>,
    ) -> Result<super::super::compute::WhatIfComputeResources, super::super::compute::WhatIfComputeInputError> {
        Err(super::super::compute::WhatIfComputeInputError::Absent("compute_store_resource_inputs_unavailable"))
    }

    fn what_if_image_specs(&self, _at: &At, _regs: &Regs, _cx: &Ctx<'_>, _plan: &rdna::analysis::Plan, _user_sgprs: u32) -> Result<Vec<Option<rdna::translate::ResSpec>>, WhatIfImageSpecError> {
        Err(WhatIfImageSpecError::Unavailable("compute_specialization_resource_reader_unavailable"))
    }
    fn dispatch(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs, cx: &mut Ctx<'_>) -> Verdict;
    fn dispatch_observed(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs, cx: &mut Ctx<'_>, _evidence: &mut super::allwhy::Evidence) -> Verdict {
        self.dispatch(at, d, program, regs, cx)
    }
    fn dispatch_what_if(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs, cx: &mut Ctx<'_>, evidence: &mut super::allwhy::Evidence, _shadow: &mut super::allwhy::what_if::Scope) -> Verdict {
        self.dispatch_observed(at, d, program, regs, cx, evidence)
    }
    fn what_if_binding_ranges(&mut self, _at: &At, _d: &DispatchPacket, _program: u64, _regs: &Regs, _cx: &mut Ctx<'_>, capture: &super::allwhy::what_if::wifrange::Capture<'_>) {
        use super::allwhy::what_if::wifrange::{RangeRule, Watch};
        capture.unknown(RangeRule::ResourcePlan, "dispatch_binding_visitor_unavailable");
    }
    /// A dispatch the reader's book skipped before this consumer (its program is not identified, or its packet is
    /// short): `addr` is the program's address, `why` the book's name. The consumer notes what it may have written;
    /// by default that is unknown.
    fn skipped_before(&mut self, _at: &At, _addr: u64, _regs: &Regs, _why: &'static str, cx: &mut Ctx<'_>) {
        cx.unrun.raise("dispatch_not_identified");
    }
    /// `skipped_before` for a dispatch whose program identified (`program`: the registered content hash) and whose packet did
    /// not decode. By default the same as a dispatch not identified.
    fn packet_refused_before(&mut self, at: &At, addr: u64, _program: u64, regs: &Regs, why: &'static str, cx: &mut Ctx<'_>) {
        self.skipped_before(at, addr, regs, why, cx);
    }
    /// Called once after the last command and the final copy, before the final submit: what the dispatches left on the
    /// device that only the CPU can name (a hole per finding). Nothing by default.
    fn frame_end(&mut self, _cx: &mut Ctx<'_>) {}
    /// Replay WhatIf can receive the watchdog's existing readback result.
    fn frame_end_with_fence(&mut self, cx: &mut Ctx<'_>, _: &mut super::allwhy::what_if::Scope) -> Option<(At, Result<(), &'static str>)> {
        self.frame_end(cx);
        None
    }
    /// The next frame of a session starts: per-frame state (ranges written, watchdog slots, the data ring) starts over.
    fn begin_frame(&mut self) {}
}

// ---------------------------------------------------------------------------------------------
// Test fakes
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod reach_tests {
    use super::LevelReach;

    /// Vulkan level selection (`textures.adoc`, "Image Level(s) Selection"): nearest takes `nearest(d')`, linear `floor` and the next level
    /// unless the fraction is zero; the view clamps both ends to its levels.
    #[test]
    fn the_levels_a_sampler_reaches_follow_vulkans_level_selection() {
        // A sampler clamped to LOD 0 reaches the base level only, with either mip mode (a whole LOD gives the second linear level no weight).
        for linear in [false, true] {
            let r = LevelReach::of_sampler(0, 0, linear);
            assert_eq!(r.levels(0, 5, 0), (0, 0), "linear {linear}");
            assert_eq!(r.levels(2, 5, 0), (2, 2), "linear {linear}: from the view's base");
        }
        // Mip filter none is `min + 0.25` (nearest): level 0 still.
        assert_eq!(LevelReach::of_sampler(0, 64, false).levels(0, 5, 0), (0, 0));
        // 0.5 rounds to level 0 (preferred) or 1 (alternative): the alternative's is kept as the top; 0.51 is level 1.
        assert_eq!(LevelReach::of_sampler(0, 128, false).levels(0, 5, 0), (0, 1));
        assert_eq!(LevelReach::of_sampler(131, 131, false).levels(0, 5, 0), (1, 1));
        // Linear between 0 and 1.25 reaches levels 0, 1 and 2; the full range (0 to 15.996) reaches the whole view.
        assert_eq!(LevelReach::of_sampler(0, 320, true).levels(0, 5, 0), (0, 2));
        assert_eq!(LevelReach::of_sampler(0, 4095, true).levels(0, 5, 0), (0, 5));
        // Past the view's last level.
        assert_eq!(LevelReach::of_sampler(1024, 1536, true).levels(0, 2, 0), (2, 2));
        // The view's minimum LOD raises both ends; a gather keeps the base level.
        assert_eq!(LevelReach::of_sampler(0, 4095, true).levels(0, 5, 512), (2, 5));
        assert_eq!(LevelReach::of_sampler(0, 0, true).levels(0, 5, 512), (2, 2));
        assert_eq!(LevelReach::GATHER.levels(1, 5, 1024), (1, 4));
        // Not known, or a fetch with no sampler: the whole view.
        assert_eq!(LevelReach::default().levels(1, 4, 0), (1, 4));
        assert_eq!(LevelReach::WHOLE.levels(1, 4, 0), (1, 4));
        let m = LevelReach::of_sampler(0, 0, true).merge_use(LevelReach::WHOLE);
        assert_eq!(m.levels(1, 4, 0), (1, 4));
        // Union of two samplers of one resource; an operand with no reach makes a merge of resources whole.
        let u = LevelReach::of_sampler(0, 0, true).merge_use(LevelReach::of_sampler(256, 512, true));
        assert_eq!(u.levels(0, 5, 0), (0, 2));
        assert_eq!(LevelReach::of_sampler(0, 0, true).merge(LevelReach::default()).levels(0, 5, 0), (0, 5));
        assert_eq!(LevelReach::default().merge(LevelReach::default()), LevelReach::default());
    }
}

#[cfg(test)]
pub(crate) mod fakes {
    use super::*;
    use crate::gpu::native_frame::compute::{ComputeId, CsProgram, NoComputeStore};

    /// Keeps every hole in order.
    #[derive(Default)]
    pub struct HoleList(pub Vec<Hole>, pub Vec<Reasons>);

    impl HoleSink for HoleList {
        fn hole(&mut self, h: Hole) {
            self.0.push(h);
        }
        fn also(&mut self, reasons: Reasons) {
            self.1.push(reasons);
        }
    }

    /// One run of guest memory at `base`, CPU bytes only (no device buffer).
    pub struct OneRun {
        pub base: u64,
        pub bytes: Vec<u8>,
        pub save_holes: Vec<(GuestRange, String)>,
    }

    impl OneRun {
        fn inside(&self, r: GuestRange) -> Option<usize> {
            let off = r.base.checked_sub(self.base)?;
            (off + r.len <= self.bytes.len() as u64).then_some(off as usize)
        }
    }

    impl Arena for OneRun {
        fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
            let off = self.inside(r).ok_or(hole::ARENA_GAP)?;
            Ok(BufRef { buffer: vk::Buffer::null(), offset: off as u64, len: r.len })
        }

        fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
            let off = self.inside(r).ok_or(hole::ARENA_GAP)?;
            out.copy_from_slice(&self.bytes[off..off + r.len as usize]);
            Ok(())
        }

        fn save_hole(&self, r: GuestRange) -> Option<&str> {
            self.save_holes.iter().find(|(h, _)| h.base < r.base + r.len && r.base < h.base + h.len).map(|(_, n)| n.as_str())
        }

        fn gpu_image_from(&self, base: u64) -> Option<u64> {
            self.save_holes.iter().filter(|(h, n)| h.base >= base && crate::gpu::native_frame::images::is_gpu_kind(n)).map(|(h, _)| h.base).min()
        }

        /// A run table with no run (the fake has no device memory): a resolver job can be recorded, and finds nothing.
        fn device_runs(&self) -> Option<crate::gpu::native_frame::issue::arena::DeviceRuns> {
            Some(crate::gpu::native_frame::issue::arena::DeviceRuns { version: 1, runs: std::sync::Arc::new(Vec::new()) })
        }
    }

    /// Records nothing; notes what it was asked.
    #[derive(Default)]
    pub struct NoteRecorder(pub Vec<String>);

    impl Recorder for NoteRecorder {
        fn cmd(&mut self) -> vk::CommandBuffer {
            vk::CommandBuffer::null()
        }
        fn buffer_use(&mut self, b: BufRef, u: Use) {
            self.0.push(format!("buffer {:#x}+{:#x} {u:?}", b.offset, b.len));
        }
        fn image_use(&mut self, _image: vk::Image, _aspect: vk::ImageAspectFlags, u: Use) {
            self.0.push(format!("image {u:?}"));
        }
        fn cp_write(&mut self, dst: BufRef, words: &[u32]) -> Result<(), &'static str> {
            self.0.push(format!("cp_write {:#x} {}", dst.offset, words.len()));
            Ok(())
        }
        fn cp_copy(&mut self, _src: BufRef, _dst: BufRef) -> Result<(), &'static str> {
            Ok(())
        }
        fn cp_fill(&mut self, _dst: BufRef, _value: u32) -> Result<(), &'static str> {
            Ok(())
        }
        fn read_back(&mut self, _src: BufRef, _out: &mut [u8]) -> Result<(), &'static str> {
            Err("no_device")
        }
    }

    /// Unit fixture for a normal recorder consumer with the replay writer index attached.
    #[derive(Default)]
    pub(crate) struct WriterRecorder(pub(crate) super::super::allwhy::writer_log::WriterFences);

    impl Recorder for WriterRecorder {
        fn writer_log(&self) -> Option<&super::super::allwhy::writer_log::WriterFences> { Some(&self.0) }
        fn cmd(&mut self) -> vk::CommandBuffer { panic!("writer fixture must stop before Vulkan commands") }
        fn buffer_use(&mut self, _: BufRef, _: Use) { panic!("unexpected buffer recording") }
        fn image_use(&mut self, _: vk::Image, _: vk::ImageAspectFlags, _: Use) { panic!("unexpected image recording") }
        fn cp_write(&mut self, _: BufRef, _: &[u32]) -> Result<(), &'static str> { unreachable!() }
        fn cp_copy(&mut self, _: BufRef, _: BufRef) -> Result<(), &'static str> { unreachable!() }
        fn cp_fill(&mut self, _: BufRef, _: u32) -> Result<(), &'static str> { unreachable!() }
        fn read_back(&mut self, _: BufRef, _: &mut [u8]) -> Result<(), &'static str> { unreachable!() }
    }

    /// Every lookup misses.
    pub struct NoShaders;

    impl ComputeStore for NoShaders {
        fn compute(&self, id: &ComputeId) -> Result<CsProgram, &'static str> {
            NoComputeStore.compute(id)
        }
    }

    impl ShaderStore for NoShaders {
        fn graphics(&self, _key: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str> {
            Err(hole::STORE_MISS)
        }
    }

    /// No surface resolves.
    pub struct NoImages;

    impl ImageStore for NoImages {
        fn texture(&mut self, _io: &mut Io<'_>, _t: &[u32; 8], _write: bool) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn color_target(&mut self, _io: &mut Io<'_>, _regs: &Regs, _slot: u32) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn depth_target(&mut self, _io: &mut Io<'_>, _regs: &Regs) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn sampler(&mut self, _s: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
            Err("sampler_unresolved")
        }
        fn written(&self, _base: u64) -> Option<Surface> {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fakes::*;
    use super::*;

    #[test]
    fn hole_line() {
        let mut h = Hole::new(hole::ARENA_GAP, 0x10_0000);
        assert_eq!(h.to_string(), "hole arena_gap 0x100000");
        h.at = Some(At { queue: 0, submit: 1, packet: 0x2000, seq: 7 });
        h.area = Some(Area { surface: 0x1017f00000, x: 0, y: 8, w: 64, h: 32 });
        assert_eq!(h.to_string(), "hole arena_gap 0x100000 q0 #7 area 0x1017f00000 0,8 64x32");
    }

    /// A dispatch consumer that skips everything by the store's name: the shape lanes B and G code against.
    struct Skipper;

    impl DispatchConsumer for Skipper {
        fn dispatch(&mut self, at: &At, _d: &DispatchPacket, program: u64, _regs: &Regs, cx: &mut Ctx<'_>) -> Verdict {
            let id = crate::gpu::native_frame::compute::ComputeId {
                cs: std::num::NonZeroU64::new(program).unwrap(),
                spec: crate::gpu::native_frame::compute::ComputeSpec { wave64: true },
            };
            match cx.shaders.compute(&id) {
                Ok(_) => Verdict::Done,
                Err(n) => {
                    let mut h = Hole::new(n, at.packet);
                    h.at = Some(*at);
                    cx.io.holes.hole(h);
                    // A skipped dispatch may have written anywhere: later readers of its output cannot be proven.
                    cx.unrun.raise("test_skipper");
                    Verdict::Skip(n)
                }
            }
        }
    }

    #[test]
    fn consumer_names_its_hole_through_the_seam() {
        let arena = OneRun { base: 0x1000, bytes: vec![0; 0x100], save_holes: vec![(GuestRange { base: 0x1080, len: 0x10 }, "gpu_image_contents".into())] };
        let (mut rec, mut holes, mut images) = (NoteRecorder::default(), HoleList::default(), NoImages);
        let mut unrun = Unrun::default();
        let mut cx = Ctx::replay(Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &mut images, &NoShaders, &mut unrun);
        let at = At { queue: 0, submit: 1, packet: 0x2000, seq: 3 };
        let d = DispatchPacket { groups: Some([1, 1, 1]), indirect: None, initiator: 1, predicated: false };
        let regs = Regs::new();
        assert_eq!(Skipper.dispatch(&at, &d, 0x1234, &regs, &mut cx), Verdict::Skip(hole::STORE_MISS));
        assert_eq!(cx.io.arena.locate(GuestRange { base: 0x10F8, len: 0x10 }), Err(hole::ARENA_GAP));
        assert_eq!(cx.io.arena.save_hole(GuestRange { base: 0x1070, len: 0x14 }), Some("gpu_image_contents"));
        assert_eq!(cx.io.arena.save_hole(GuestRange { base: 0x1000, len: 0x80 }), None);
        // The skipped dispatch is on the book: any range may hold what it wrote.
        assert_eq!(cx.unrun.unknown(), 1);
        assert!(cx.unrun.covers(GuestRange { base: 0x5000, len: 4 }));
        assert_eq!(holes.0.len(), 1);
        assert_eq!(holes.0[0].to_string(), "hole store_miss 0x2000 q0 #3");
        // A hole with a detail prints it last; one without prints as before.
        let mut d = Hole::new("unrun_writer_read", 0x10_0936_22b0);
        d.at = Some(at);
        assert_eq!(d.to_string(), "hole unrun_writer_read 0x10093622b0 q0 #3");
        d.detail = Some(2044);
        assert_eq!(d.to_string(), "hole unrun_writer_read 0x10093622b0 q0 #3 detail 2044");
    }

    /// A live call's notes made on a delta and absorbed into the shared book are the notes made on the shared book directly: every field.
    #[test]
    fn absorbing_a_calls_delta_equals_noting_on_the_book() {
        // A fixed pseudo-random run of calls (a linear congruential sequence): each call has a command number and a few notes.
        let mut x: u64 = 0x2545_F491_4F6C_DD1D;
        let mut next = move || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            x >> 33
        };
        let mut direct = Unrun::default();
        let mut shared = Unrun::default();
        for call in 0..400u64 {
            let cmd = if next() % 17 == 0 { Unrun::NO_CMD } else { call };
            let mut delta = Unrun { cmd, ..Unrun::default() };
            direct.cmd = cmd;
            for _ in 0..(next() % 5) {
                let (base, len) = (0x1000 + (next() % 64) * 0x100, (next() % 4) * 0x80);
                let r = GuestRange { base, len };
                if next() % 3 == 0 {
                    delta.note_image(r);
                    direct.note_image(r);
                } else {
                    delta.note(r);
                    direct.note(r);
                }
            }
            if next() % 11 == 0 {
                delta.raise("cause_a");
                direct.raise("cause_a");
            }
            if next() % 13 == 0 {
                delta.raise("cause_b");
                direct.raise("cause_b");
            }
            if next() % 19 == 0 {
                delta.device_ranged("ranged");
                direct.device_ranged("ranged");
            }
            shared.absorb(&delta);
            if call % 50 == 49 {
                // (A flip forgets the unknown writers and the log, keeps the ranges: the same on both.)
                for u in [&mut direct, &mut shared] {
                    u.unknown = 0;
                    u.why.clear();
                    u.first = None;
                    u.clear_log();
                }
            }
        }
        assert_eq!(shared.unknown, direct.unknown);
        assert_eq!(shared.why, direct.why);
        assert_eq!(shared.first, direct.first);
        assert_eq!(shared.ranges, direct.ranges);
        assert_eq!(shared.images, direct.images);
        assert_eq!(shared.log, direct.log);
        assert_eq!(shared.earliest, direct.earliest);
        assert_eq!(shared.unknown_cmds, direct.unknown_cmds);
        assert_eq!(shared.ranged, direct.ranged);
        assert_eq!(shared.ranged_cmds, direct.ranged_cmds);
    }

    /// A live call asks the shared book and its own delta as one book.
    #[test]
    fn a_live_calls_queries_see_the_shared_book_and_its_delta() {
        let book = LiveBook::default();
        let r = |base: u64| GuestRange { base, len: 16 };
        {
            let mut delta = Unrun { cmd: 4, ..Unrun::default() };
            let mut b = UnrunBook::live_call(&book, &mut delta);
            assert!(!b.covers(r(0x1000)), "an empty book covers nothing");
            b.note(r(0x1000));
            assert!(b.covers(r(0x1000)), "the call sees its own note");
            assert_eq!(b.writer(r(0x1000)), Some(4));
            let mut w = book.write();
            w.absorb(&delta);
            book.mark();
        }
        let mut delta = Unrun { cmd: 9, ..Unrun::default() };
        let mut b = UnrunBook::live_call(&book, &mut delta);
        assert!(b.covers(r(0x1008)), "the call sees an earlier call's note on the shared book");
        assert_eq!(b.writer(r(0x1000)), Some(4));
        assert!(!b.covers(r(0x2000)));
        b.note(r(0x1000));
        assert_eq!(b.writer(r(0x1000)), Some(4), "the lowest command of the two");
        assert_eq!(b.roots(r(0x1000)), vec![4, 9]);
        b.raise("a_cause");
        assert_eq!(b.unknown(), 1);
        assert!(b.covers(r(0x9000)), "an unknown writer may have written anywhere");
        assert_eq!(book.book.read().unknown, 0, "nothing reaches the shared book before the call is published");
        assert!(b.is_replay() && !b.run_all());
    }

    /// G487: `carry` answers true for a live call and a `--run-all` replay, false for a strict replay and for no book. `run_all` keeps its
    /// old answers (the stand-ins and the replay's transitive taint are a `--run-all` replay's only).
    #[test]
    fn carry_is_true_live_and_run_all_and_false_strict() {
        let mut strict = Unrun::default();
        {
            let b = UnrunBook::replay(&mut strict);
            assert!(!b.carry() && !b.run_all(), "a strict replay refuses by the old names");
            assert!(!b.book().unwrap().carry() && !b.book().unwrap().run_all());
        }
        let mut ra = Unrun { run_all: true, ..Unrun::default() };
        {
            let b = UnrunBook::replay(&mut ra);
            assert!(b.carry() && b.run_all(), "a run-all replay carries and keeps its stand-ins");
            assert!(b.book().unwrap().carry() && b.book().unwrap().run_all());
        }
        let shared = LiveBook::default();
        let mut delta = Unrun::default();
        {
            let b = UnrunBook::live_call(&shared, &mut delta);
            assert!(b.carry(), "a live call carries");
            assert!(!b.run_all(), "a live call has no stand-ins and no transitive taint");
            assert!(b.book().unwrap().carry() && !b.book().unwrap().run_all());
        }
        let none = UnrunBook::live();
        assert!(!none.carry() && !none.run_all(), "no book: every command runs, nothing to carry");
    }

    /// G487: a tainted command publishes its writes in a live call only.
    #[test]
    fn publishes_tainted_is_true_live_only() {
        let mut strict = Unrun::default();
        assert!(!UnrunBook::replay(&mut strict).publishes_tainted());
        let mut ra = Unrun { run_all: true, ..Unrun::default() };
        assert!(!UnrunBook::replay(&mut ra).publishes_tainted(), "a run-all replay books a tainted command as skipped, as before");
        let shared = LiveBook::default();
        let mut delta = Unrun::default();
        assert!(UnrunBook::live_call(&shared, &mut delta).publishes_tainted());
        assert!(!UnrunBook::live().publishes_tainted());
    }

    /// G487: with nothing tainted the gate `!tainted_now() || publishes_tainted()` of the units equals the old `!tainted_now()` in a
    /// replay, and a taint in a live call no longer closes it.
    #[test]
    fn publishes_tainted_gate_changes_nothing_for_an_untainted_command_and_opens_for_a_live_taint() {
        let gate = |b: &UnrunBook<'_>| !b.tainted_now() || b.publishes_tainted();
        let mut ra = Unrun { run_all: true, ..Unrun::default() };
        let mut b = UnrunBook::replay(&mut ra);
        assert!(gate(&b), "untainted: open, as today");
        b.local_mut().unwrap().taint.begin();
        b.local_mut().unwrap().taint.note("unrun_writer_read", 0x10, &[]);
        assert!(b.tainted_now() && !gate(&b), "a run-all replay's tainted command still closes the gate");
        let shared = LiveBook::default();
        let mut delta = Unrun::default();
        let mut l = UnrunBook::live_call(&shared, &mut delta);
        assert!(gate(&l), "untainted: open, as today");
        l.local_mut().unwrap().taint.begin();
        l.local_mut().unwrap().taint.note("unrun_writer_read", 0x10, &[]);
        assert!(l.tainted_now() && gate(&l), "a live tainted command publishes");
    }

    /// Unit N22-K1: an image store that has holes under its loaded cells. `Strict` keeps the trait default of `color_load_carry` (false);
    /// `Live` answers true, as `NativeImages` does when `set_carry` is on and the run-all stand-ins are off.
    macro_rules! load_store {
        ($name:ident, $($carry:tt)*) => {
            struct $name(Vec<Vec<Hole>>);
            impl ImageStore for $name {
                fn texture(&mut self, _io: &mut Io<'_>, _t: &[u32; 8], _write: bool) -> Result<Surface, &'static str> { Err("image_unresolved") }
                fn color_target(&mut self, _io: &mut Io<'_>, _regs: &Regs, _slot: u32) -> Result<Surface, &'static str> { Err("image_unresolved") }
                fn depth_target(&mut self, _io: &mut Io<'_>, _regs: &Regs) -> Result<Surface, &'static str> { Err("image_unresolved") }
                fn sampler(&mut self, _s: &[u32; 4]) -> Result<vk::Sampler, &'static str> { Err("sampler_unresolved") }
                fn written(&self, _base: u64) -> Option<Surface> { None }
                fn color_pass_holes(&self, requests: &[Option<crate::gpu::native_frame::draw::color_pass::Read>], _area: crate::gpu::native_frame::images::CoverRect) -> Vec<Vec<Hole>> {
                    requests.iter().enumerate().map(|(i, r)| if r.is_some() { self.0.get(i).cloned().unwrap_or_default() } else { Vec::new() }).collect()
                }
                $($carry)*
            }
        };
    }
    load_store!(StrictLoads, );
    load_store!(LiveLoads, fn color_load_carry(&self) -> bool { true });

    fn load_read(base: u64) -> Option<crate::gpu::native_frame::draw::color_pass::Read> {
        use ash::vk::Handle as _;
        let aspect = vk::ImageAspectFlags::COLOR;
        let surface = Surface { base, image: vk::Image::from_raw(7), view: vk::ImageView::from_raw(8), format: vk::Format::R16G16B16A16_SFLOAT,
            extent: vk::Extent3D { width: 64, height: 64, depth: 1 }, aspect, image_aspect: aspect };
        Some(crate::gpu::native_frame::draw::color_pass::Read { surface, level: 0, layers: (0, 1), samples: 1 })
    }

    const LOAD_AREA: crate::gpu::native_frame::images::CoverRect = (0, 0, 64, 64);

    /// Unit N22-K1: a live (carry) call whose loaded cell has an unproven hole begins the pass (the recorded `begin` runs once, with the default
    /// depth load) and counts one `color_load_carried_at_begin` per loaded slot with holes. Two slots, one with holes and one proved: one counted.
    /// Filter: `colour_load_with_holes_begins_in_a_carry_call_and_counts`.
    #[test]
    fn colour_load_with_holes_begins_in_a_carry_call_and_counts() {
        let hole = Hole::new(hole::IMAGE_CONTENTS_UNPROVEN, 0x10c1_2500_00);
        let mut images = LiveLoads(vec![vec![hole.clone()], Vec::new()]);
        let loads = [load_read(0x10c1_2500_00), load_read(0x1017_f000_00)];
        let check = images.color_load_begin_check(&loads, LOAD_AREA).expect("a carry call does not refuse");
        assert_eq!(check, vec![hole], "one hole, the first of the one slot that has holes");
        let (before, mut began) = (color_load_carried_at_begin(), 0);
        let out = images.begin_color_pass(&loads, LOAD_AREA, &[], None, &mut |_| began += 1);
        assert!(out.is_ok(), "{:?}", out.as_ref().err());
        assert_eq!(began, 1, "the pass begins once, with LOAD");
        assert!(color_load_carried_at_begin() > before, "the carried begin is counted (another test may count too, so only a rise is checked)");
    }

    /// Unit N22-K1, must change nothing: a strict replay (the trait default `color_load_carry` is false) with the same hole still refuses by the old name
    /// and never begins; a carry call whose loads are proved, or that loads nothing, begins with no count and no `color_pass_holes` answer needed.
    /// Filter: `colour_load_with_holes_still_refuses_strict_and_proved_loads_change_nothing`.
    #[test]
    fn colour_load_with_holes_still_refuses_strict_and_proved_loads_change_nothing() {
        let holes = vec![vec![Hole::new(hole::READ_BEFORE_WRITE, 0x1000)]];
        let mut strict = StrictLoads(holes.clone());
        let loads = [load_read(0x1000)];
        assert_eq!(strict.color_load_begin_check(&loads, LOAD_AREA), Err(crate::gpu::native_frame::draw::refusal::COLOR_LOAD_UNPROVEN));
        let mut began = false;
        let out = strict.begin_color_pass(&loads, LOAD_AREA, &[], None, &mut |_| began = true);
        assert_eq!(out.err(), Some(crate::gpu::native_frame::draw::refusal::COLOR_LOAD_UNPROVEN), "a strict replay refuses as before");
        assert!(!began, "nothing begins");
        // A loaded cell with no hole: begins, nothing carried, in both modes.
        for carry in [false, true] {
            let proved = |loads: &[Option<crate::gpu::native_frame::draw::color_pass::Read>]| -> (Result<Vec<Hole>, &'static str>, bool) {
                let mut began = false;
                let (check, out) = if carry {
                    let mut s = LiveLoads(vec![Vec::new()]);
                    (s.color_load_begin_check(loads, LOAD_AREA), s.begin_color_pass(loads, LOAD_AREA, &[], None, &mut |_| began = true))
                } else {
                    let mut s = StrictLoads(vec![Vec::new()]);
                    (s.color_load_begin_check(loads, LOAD_AREA), s.begin_color_pass(loads, LOAD_AREA, &[], None, &mut |_| began = true))
                };
                assert!(out.is_ok());
                (check, began)
            };
            assert_eq!(proved(&loads), (Ok(Vec::new()), true), "a proved load changes nothing (carry={carry})");
        }
        // No loaded slot: the holes are not even asked, so the answer is the same with or without carry.
        let live = LiveLoads(holes);
        assert_eq!(live.color_load_begin_check(&[None, None], LOAD_AREA), Ok(Vec::new()));
        assert_eq!(live.color_load_begin_check(&[], LOAD_AREA), Ok(Vec::new()));
        assert!(!{ let d = StrictLoads(Vec::new()); d.color_load_carry() }, "the trait default does not carry");
    }

    /// G487: the `ImageStore` defaults for carry do nothing: `set_carry` is ignored and `carry_contents` answers Ok with no hole.
    #[test]
    fn carry_contents_default_does_nothing_and_set_carry_is_ignored() {
        let arena = OneRun { base: 0x1000, bytes: vec![0; 0x100], save_holes: Vec::new() };
        let (mut rec, mut holes, mut images) = (NoteRecorder::default(), HoleList::default(), NoImages);
        {
            let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
            images.set_carry(true);
            assert_eq!(images.carry_contents(&mut io, 0x1000, 0, 3, (0, 1)), Ok(()));
            images.set_carry(false);
            assert_eq!(images.carry_contents(&mut io, 0x1000, 0, 0, (0, 1)), Ok(()));
        }
        assert!(holes.0.is_empty(), "the default notes no hole");
    }

    #[test]
    fn unrun_covers_by_unknown_or_by_range() {
        let mut u = Unrun::default();
        assert!(!u.covers(GuestRange { base: 0x1000, len: 0x100 }), "nothing skipped");
        u.ranges.add(0x2000, 0x2100);
        assert!(u.covers(GuestRange { base: 0x20f0, len: 0x20 }), "overlaps the written range");
        assert!(!u.covers(GuestRange { base: 0x2100, len: 0x20 }), "starts where it ends");
        assert!(!u.covers(GuestRange { base: 0x1000, len: 0x100 }));
        u.raise("test");
        assert!(u.covers(GuestRange { base: 0x1000, len: 0x100 }), "an unknown writer may have written anywhere");
    }

    #[test]
    fn the_book_keeps_buffer_writes_image_writes_and_unknown_writers_apart() {
        let mut u = Unrun::default();
        u.note(GuestRange { base: 0x2000, len: 0x100 });
        u.note_image(GuestRange { base: 0x8000, len: 0x1000 });
        let (buffer_read, image_read, texture_of_image, texture_of_buffer) =
            (GuestRange { base: 0x2080, len: 4 }, GuestRange { base: 0x8800, len: 4 }, GuestRange { base: 0x8000, len: 0x1000 }, GuestRange { base: 0x2000, len: 0x100 });
        // A buffer-like read meets both; a texture read meets only buffer writes (an image written is the image store's).
        assert!(u.covers(buffer_read) && u.covers(image_read));
        assert!(!u.covers_memory(texture_of_image) && u.covers_memory(texture_of_buffer));
        assert!(!u.covers(GuestRange { base: 0x2100, len: 4 }) && !u.covers(GuestRange { base: 0x7ffc, len: 4 }));
        // An unknown writer covers everything, and says why; the known ranges stay answerable without it.
        u.raise("a");
        u.raise("b");
        u.raise("a");
        assert_eq!((u.unknown, u.first, u.why.get("a"), u.why.get("b")), (3, Some("a"), Some(&2), Some(&1)));
        assert!(u.covers(GuestRange { base: 0x9_0000, len: 4 }) && u.covers_memory(GuestRange { base: 0x9_0000, len: 4 }));
        assert!(!u.covers_known(GuestRange { base: 0x9_0000, len: 4 }) && u.covers_known(buffer_read));
    }

    #[test]
    fn the_book_names_the_first_command_that_noted_a_range_that_meets_the_read() {
        let mut u = Unrun::default();
        let r = |base: u64, len: u64| GuestRange { base, len };
        assert_eq!(u.writer(r(0x1000, 0x100)), None);
        u.cmd = 2044;
        u.note(r(0x1000, 0x28));
        u.cmd = 2056;
        u.note(r(0x1028, 0x28));
        u.note_image(r(0x8000, 0x100));
        u.cmd = Unrun::NO_CMD;
        u.note(r(0x1000, 0x1000));
        // The first (lowest) command among those whose range meets the read.
        assert_eq!(u.writer(r(0x1030, 4)), Some(2056));
        assert_eq!(u.writer(r(0x1020, 0x10)), Some(2044));
        assert_eq!(u.writer(r(0x8010, 4)), Some(2056));
        assert_eq!(u.writer(r(0x1800, 4)), Some(Unrun::NO_CMD), "only a CP operation noted it");
        assert_eq!(u.writer(r(0x3000, 4)), None);
        // Where it must change nothing: the answers of `covers` are the same ranges as before.
        assert!(u.covers(r(0x1030, 4)) && u.covers(r(0x8010, 4)) && !u.covers(r(0x3000, 4)));
    }

    #[test]
    fn a_command_that_ran_and_wrote_where_only_the_device_knows_covers_textures_but_no_buffer_range() {
        let mut u = Unrun::default();
        let (buffer, texture) = (GuestRange { base: 0x2000, len: 16 }, GuestRange { base: 0x9000, len: 16 });
        u.cmd = 7;
        u.device_ranged("desc_gpu_written_store");
        // It ran: its writes are on the device, so a read the device makes (a buffer by address, indirect arguments) is right and no
        // unknown writer is on the book; a texture built from the CPU view of memory is not the device's bytes.
        assert_eq!((u.ranged, u.unknown, u.ranged_cmds.clone()), (1, 0, vec![7]));
        assert!(!u.covers(buffer) && u.covers_memory(texture));
        // `--run-all`: the same command is also an unknown writer, so every later read is tainted as when it was skipped.
        let mut ra = Unrun { run_all: true, ..Unrun::default() };
        ra.device_ranged("desc_gpu_written_store");
        assert_eq!((ra.ranged, ra.unknown, ra.first), (1, 1, Some("desc_gpu_written_store")));
        assert!(ra.covers(buffer));
    }

    #[test]
    fn two_queues_number_their_commands_alike_and_the_books_key_them_apart() {
        let a = At { queue: 40, submit: 1, packet: 0x1000, seq: 17 };
        let b = At { queue: 80, submit: 1, packet: 0x2000, seq: 17 };
        let gfx = At { queue: crate::gpu::GFX, submit: 1, packet: 0x3000, seq: 17 };
        let keys = [a.cmd(), b.cmd(), gfx.cmd()];
        assert!(keys[0] != keys[1] && keys[1] != keys[2] && keys[0] != keys[2]);
        assert!(keys.iter().all(|k| *k != Unrun::NO_CMD && crate::gpu::native_frame::compute::cmd_seq(*k) == 17));
        assert_eq!(crate::gpu::native_frame::compute::cmd_name(a.cmd()), "q40#17");
        assert_eq!(crate::gpu::native_frame::compute::cmd_name(gfx.cmd()), "gfx#17");
        assert_eq!(crate::gpu::native_frame::compute::cmd_name(Unrun::NO_CMD), "cp");
        // A taint of one is not the other's.
        let mut t = super::super::taint::Taint::default();
        t.begin();
        t.note("unrun_writer_read", 0x10, &[]);
        assert!(t.finish(a.cmd()));
        assert!(t.is_tainted(a.cmd()) && !t.is_tainted(b.cmd()));
    }

    #[test]
    fn a_dispatch_skipped_before_its_consumer_is_an_unknown_writer_unless_the_consumer_says_more() {
        let arena = OneRun { base: 0x1000, bytes: vec![0; 0x100], save_holes: Vec::new() };
        let (mut rec, mut holes, mut images) = (NoteRecorder::default(), HoleList::default(), NoImages);
        let mut unrun = Unrun::default();
        let mut cx = Ctx::replay(Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &mut images, &NoShaders, &mut unrun);
        let at = At { queue: 0, submit: 1, packet: 0x2000, seq: 3 };
        Skipper.skipped_before(&at, 0x1000, &Regs::new(), "cs_pgm_unregistered", &mut cx);
        assert_eq!((cx.unrun.unknown(), cx.unrun.book().and_then(|u| u.first())), (1, Some("dispatch_not_identified")));
    }

    #[test]
    fn a_live_context_has_no_unrun_book_and_notes_and_checks_nothing() {
        let arena = OneRun { base: 0x1000, bytes: vec![0; 0x100], save_holes: Vec::new() };
        let (mut rec, mut holes, mut images) = (NoteRecorder::default(), HoleList::default(), NoImages);
        let mut cx = Ctx::live(Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &mut images, &NoShaders);
        assert!(!cx.unrun.is_replay() && cx.unrun.book().is_none());
        // A skipper's note and raise land nowhere; a later read of the same range is not checked.
        let at = At { queue: 0, submit: 1, packet: 0x2000, seq: 3 };
        let d = DispatchPacket { groups: Some([1, 1, 1]), indirect: None, initiator: 1, predicated: false };
        assert_eq!(Skipper.dispatch(&at, &d, 0x1234, &Regs::new(), &mut cx), Verdict::Skip(hole::STORE_MISS));
        cx.unrun.note(GuestRange { base: 0x5000, len: 4 });
        cx.unrun.note_image(GuestRange { base: 0x6000, len: 4 });
        assert_eq!(cx.unrun.unknown(), 0);
        for r in [GuestRange { base: 0x5000, len: 4 }, GuestRange { base: 0x6000, len: 4 }] {
            assert!(!cx.unrun.covers(r) && !cx.unrun.covers_memory(r), "{r:?}");
        }
    }

    /// The segments answer what a pass over the log answers, for every range with a length, and the answer does not depend on how many notes came
    /// before (the book of a long flip is as cheap to ask as a short one).
    #[test]
    fn the_first_writer_index_answers_what_the_log_answers() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move |m: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % m
        };
        let mut u = Unrun::default();
        for n in 0..600u64 {
            let (s, len) = (next(64) * 16, if n % 53 == 0 { 0 } else { 1 + next(9) * 16 });
            u.cmd = if n % 7 == 0 { 1000 - n } else { n };
            if n % 3 == 0 { u.note_image(GuestRange { base: s, len }) } else { u.note(GuestRange { base: s, len }) }
            let (qs, ql) = (next(70) * 16 + next(3), 1 + next(6) * 16);
            let end = qs + ql;
            let want = u.log.iter().filter(|&&(a, b, _, _)| a < end && qs < b).map(|&(_, _, c, _)| c).min();
            assert_eq!(u.writer(GuestRange { base: qs, len: ql }), want, "note {n}, query {qs:#x}+{ql:#x}");
        }
        u.clear_log();
        assert_eq!(u.writer(GuestRange { base: 0, len: 1 << 20 }), None);
        assert!(u.log.is_empty());
    }

    /// The view form of a use: merging two uses of one T# keeps equal forms, takes the recorded one beside an unrecorded one, and says `Mixed`
    /// for two that differ; the draw keys a view by the 2D-array form or by the T#'s own (every other dimension and an image table's
    /// uses, which record none); the form is no part of what a use does, so it changes no equality, hash or "names no operation" test; and
    /// `array_form` set alone (a use made outside a stage's resolve) is still the 2D-array key.
    #[test]
    fn a_use_carries_the_dimension_its_stage_reads_the_image_as() {
        use rdna::translate::ImageDim::*;
        let sample = ImageUses { sample: true, ..Default::default() };
        let (plain, array, cube) = (sample.with_form(ViewForm::As(D2)), sample.with_form(ViewForm::As(D2Array)), sample.with_form(ViewForm::As(CubeArray)));
        assert_eq!(ImageUses::default().view_form(), ViewForm::Unset);
        assert_eq!(plain.merge(plain).view_form(), ViewForm::As(D2));
        assert_eq!(ImageUses::default().merge(array).view_form(), ViewForm::As(D2Array));
        assert_eq!(array.merge(ImageUses::default()).view_form(), ViewForm::As(D2Array));
        assert_eq!(plain.merge(array).view_form(), ViewForm::Mixed);
        assert_eq!(plain.merge(array).merge(plain).view_form(), ViewForm::Mixed);
        // The key: the form where there is one (a view of another dimension is a view of its own), else the T#'s own.
        assert_eq!(array.key_form(), ViewForm::As(D2Array));
        assert_eq!(cube.key_form(), ViewForm::As(CubeArray));
        assert_eq!(plain.key_form(), ViewForm::As(D2));
        assert_eq!(sample.with_form(ViewForm::As(D3)).key_form(), ViewForm::As(D3));
        assert_eq!(sample.with_form(ViewForm::Mixed).key_form(), ViewForm::Mixed);
        for u in [ImageUses::default(), sample] {
            assert_eq!(u.key_form(), ViewForm::Unset, "{:?}", u.view_form());
        }
        assert_eq!(ImageUses { array_form: true, ..sample }.key_form(), ViewForm::As(D2Array));
        // The second view of a T# in a draw takes the array purposes: the smaller rank is the first, a third form has no purpose left.
        let t = [1u32; 8];
        let keys = [(t, ViewForm::Unset), (t, ViewForm::As(D2Array)), ([2u32; 8], ViewForm::As(D2))];
        assert!(!second_view(keys.iter(), t, ViewForm::Unset));
        assert!(second_view(keys.iter(), t, ViewForm::As(D2Array)));
        assert!(!second_view(keys.iter(), [3u32; 8], ViewForm::As(D2Array)));
        assert!(!second_view(keys[2..].iter(), [2u32; 8], ViewForm::As(D2)));
        assert_eq!(forms_of(keys.iter(), t, ViewForm::As(D2Array)), 2);
        assert_eq!(forms_of(keys.iter(), t, ViewForm::As(CubeArray)), 3);
        assert_eq!(forms_of(keys.iter(), [3u32; 8], ViewForm::As(D2)), 1);
        let all = [ViewForm::Unset, ViewForm::As(D1), ViewForm::As(D2), ViewForm::As(D3), ViewForm::As(Cube), ViewForm::As(D1Array), ViewForm::As(D2Array), ViewForm::As(D2Msaa), ViewForm::As(D2MsaaArray), ViewForm::As(CubeArray), ViewForm::Mixed];
        let ranks: std::collections::BTreeSet<u8> = all.iter().map(|f| f.rank()).collect();
        assert_eq!(ranks.len(), all.len(), "every form has a place of its own");
        // What the use does is not its form.
        assert_eq!(plain, sample);
        assert_eq!(array, cube);
        let hash = |u: ImageUses| {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            u.hash(&mut h);
            h.finish()
        };
        assert_eq!(hash(plain), hash(cube));
        assert_eq!(array.without_forms(), sample);
        assert_eq!(cube.without_forms().view_form(), ViewForm::Unset);
        let both = ImageUses { array_form: true, plain_form: true, ..cube };
        assert_eq!(both.without_forms(), sample);
        // A use that names nothing keeps naming nothing under a form (the `reads` tests of the image store and the view maker).
        assert_eq!(ImageUses::default().with_form(ViewForm::As(D3)).without_forms(), ImageUses::default());
        assert_eq!(ImageUses::default().with_form(ViewForm::As(D3)), ImageUses::default());
        // `array_form` and `is_array_2d` name the same case.
        assert!(ViewForm::As(D2Array).is_array_2d());
        assert!(![ViewForm::Unset, ViewForm::Mixed, ViewForm::As(D2), ViewForm::As(Cube)].iter().any(|f| f.is_array_2d()));
    }

    /// Unit N20-DC3: the forms the engine serves from an image of its own (`ViewForm::Shadow`, `ViewForm::Class`) have a place of their own after every view of the
    /// T#'s image, merge with a different form to `Mixed` and with the same form or `Unset` to themselves, and are the only forms `is_shadow` names. Must change nothing:
    /// the places of the dimension forms and their merges are the ones above.
    #[test]
    fn the_engine_served_forms_merge_and_rank_by_themselves() {
        use rdna::translate::ImageDim::*;
        let served = [ViewForm::Shadow(D2), ViewForm::Shadow(D2Array), ViewForm::Class(vk::Format::R32_UINT), ViewForm::Class(vk::Format::R32_SINT)];
        let all = [ViewForm::Unset, ViewForm::As(D1), ViewForm::As(D2), ViewForm::As(D3), ViewForm::As(Cube), ViewForm::As(D1Array), ViewForm::As(D2Array), ViewForm::As(D2Msaa),
            ViewForm::As(D2MsaaArray), ViewForm::As(CubeArray), ViewForm::Mixed, ViewForm::As(D3OrD2)];
        for f in served {
            assert!(f.is_shadow(), "{f:?}");
            assert!(all.iter().all(|a| a.rank() < f.rank()), "{f:?} ranks after the views of the T#'s image");
            assert_eq!(f.merge(f), f);
            assert_eq!(f.merge(ViewForm::Unset), f);
            assert_eq!(ViewForm::Unset.merge(f), f);
            assert_eq!(f.merge(ViewForm::As(D2)), ViewForm::Mixed);
            assert_eq!(ViewForm::As(D2Array).merge(f), ViewForm::Mixed);
            assert_eq!(f.key(), f);
            assert!(!f.is_array_2d());
            // A use that names nothing keeps naming nothing under it.
            assert_eq!(ImageUses::default().with_form(f).without_forms(), ImageUses::default());
        }
        assert_eq!(served[0].merge(served[1]), ViewForm::Mixed);
        assert_eq!(served[2].merge(served[3]), ViewForm::Mixed);
        assert_ne!(served[0].rank(), served[1].rank());
        assert_eq!(served[2].rank(), served[3].rank(), "classes of one T# are never both asked: they share a place");
        assert!(!all.iter().any(|f| f.is_shadow()));
    }

}

/// Unit FL item 4: the place of a view among the views of one T# in a draw (`view_place`), the number `bindless::Purpose::form_of` takes.
#[cfg(test)]
mod fl_view_place_tests {
    use super::*;
    use rdna::translate::ImageDim::*;

    #[test]
    fn the_third_view_of_one_t_sharp_is_place_two_and_a_form_held_twice_counts_once() {
        let t = [1u32; 8];
        let other = [2u32; 8];
        // One T# held in three forms: the smallest rank is place 0, the next 1, the largest 2.
        let keys = [(t, ViewForm::As(D2Array)), (t, ViewForm::Unset), (other, ViewForm::As(D3)), (t, ViewForm::As(CubeArray))];
        assert_eq!(view_place(keys.iter(), t, ViewForm::Unset), 0);
        assert_eq!(view_place(keys.iter(), t, ViewForm::As(D2Array)), 1);
        assert_eq!(view_place(keys.iter(), t, ViewForm::As(CubeArray)), 2);
        // Another T# has its own places; a T# held in no form has none before it; a form of no key is placed by the ranks below it.
        assert_eq!(view_place(keys.iter(), other, ViewForm::As(D3)), 0);
        assert_eq!(view_place(keys.iter(), [3u32; 8], ViewForm::As(CubeArray)), 0);
        assert_eq!(view_place(keys.iter(), t, ViewForm::As(D2)), 1, "only the T#'s own view ranks below a plain 2D one");
        assert_eq!(view_place(keys.iter(), t, ViewForm::Mixed), 3, "a fourth form has place 3, which `form_of` refuses");
        // The same form under two keys of one T# (a texture and a storage key, or a sampled twin) is one form.
        let twice = [(t, ViewForm::Unset), (t, ViewForm::Unset), (t, ViewForm::As(D2Array)), (t, ViewForm::As(D2Array))];
        assert_eq!(view_place(twice.iter(), t, ViewForm::As(CubeArray)), 2);
        assert_eq!(view_place(twice.iter(), t, ViewForm::As(D2Array)), 1);
        assert_eq!(view_place(std::iter::empty(), t, ViewForm::As(D2Array)), 0);
    }

    #[test]
    fn the_second_view_is_the_place_above_zero_for_every_group_of_forms() {
        let t = [7u32; 8];
        let forms = [ViewForm::Unset, ViewForm::As(D1), ViewForm::As(D2), ViewForm::As(D3), ViewForm::As(Cube), ViewForm::As(D1Array), ViewForm::As(D2Array),
            ViewForm::As(D2Msaa), ViewForm::As(D2MsaaArray), ViewForm::As(CubeArray), ViewForm::Mixed, ViewForm::As(D3OrD2)];
        for mask in 0u32..(1 << forms.len()) {
            let keys: Vec<([u32; 8], ViewForm)> = forms.iter().enumerate().filter(|(i, _)| mask >> i & 1 == 1).map(|(_, f)| (t, *f)).collect();
            for form in forms {
                assert_eq!(second_view(keys.iter(), t, form), view_place(keys.iter(), t, form) > 0, "{mask:#x} {form:?}");
            }
        }
    }

    #[test]
    fn the_place_picks_the_bindless_purpose_of_the_view_and_a_fourth_view_has_none() {
        use crate::gpu::native_frame::bindless::Purpose;
        let t = [1u32; 8];
        let keys = [(t, ViewForm::Unset), (t, ViewForm::As(D2Array)), (t, ViewForm::As(CubeArray))];
        let purposes: Vec<_> = [ViewForm::Unset, ViewForm::As(D2Array), ViewForm::As(CubeArray), ViewForm::Mixed]
            .map(|form| Purpose::Sampled.form_of(view_place(keys.iter(), t, form))).into();
        assert_eq!(purposes, [Some(Purpose::Sampled), Some(Purpose::Sampled.array_of()), Some(Purpose::SampledThird), None]);
        assert_eq!(Purpose::Storage.form_of(view_place(keys.iter(), t, ViewForm::As(CubeArray))), Some(Purpose::StorageThird));
    }
}
