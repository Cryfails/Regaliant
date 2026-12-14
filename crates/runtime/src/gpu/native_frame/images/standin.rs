//! `--run-all` test stand-ins of the image store (replay test side only).
//!
//! The strict store refuses a fetch for what a surface was made as (another format, size or tiling than the reader's), for a
//! T# word it does not prove (resource level 0 outside the measured envelope, unread bits), for a plane a buffer write
//! covered, or for a binding kind it does not bind. Under `--run-all` the replay wants every command to run, so that the
//! next break shows. Each place that refuses checks `self.stand.on` (set only by `ImageStore::set_run_all`, which only the
//! replay's `Session::with_diagnostics` calls) and makes a stand-in instead. A stand-in names itself (`stand_in:<name>`) and the
//! hole it covers in `State::notes`; the consumer notes both as taint reasons of its command, so the command and everything
//! it writes is tainted for every later reader. Nothing here runs without `--run-all`: the strict path and the live game
//! never set `on`.
//!
//! What a stand-in uses is the game's own data as it stands and Vulkan as the spec defines it:
//! * a T# word the strict decode does not prove is read at face value (the decode's own fields);
//! * a reader of another description of a surface gets a new image of ITS description, filled from the surface's bytes with
//!   `vkCmdCopyImageToBuffer` and `vkCmdCopyBufferToImage` where both planes have the same texel size (the buffer copy
//!   reinterprets the texels as the spec defines it), else from the arena bytes at the reader's address (the save's, as a
//!   new surface is made);
//! * a write through another description takes the surface out and makes it again as the writer describes it, with the old
//!   bytes copied over in the same way.

use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::images::refill::take_reach;
use crate::gpu::native_frame::images::refill::dcckeys::{CarryKeys, Compose, KeysMade};
use crate::gpu::native_frame::issue::seam::UnrunBook;
use crate::gpu::native_frame::issue::taint::STAND_IN;
use rdna::seal::{Evaluation, Off as SealOff};

// The converting depth draw of a depth comparison over a colour plane (`d16_snapshot`'s Convert route; a file beside this one, declared here so no other
// file takes a `mod` line).
#[path = "compare_convert.rs"]
pub(in crate::gpu::native_frame) mod compare_convert;

/// The plane a draw samples and writes cannot be copied (the copy goes through a buffer, which needs the same texel size on both sides).
pub const PLANE_COPY_UNAVAILABLE: &str = "texture_is_target:depth_written:plane_copy_unavailable";
/// Census count, never a refusal: the plane copies a draw sampled instead of the plane it also writes (`pre_draw_copy`), one per copy made.
pub const PREDRAW_COPY: &str = "texture_is_target:predraw_copy";

/// G487 carry census names. Owed-read notes (`stand_in:<what>_owed` beside the hole they cover), never stand-ins: no value is made up.
/// The levels of a carried view were taken from memory whose writer was skipped or refused (`carry_upload`).
pub const CARRY_CONTENTS_OWED: &str = "carry_contents_owed";
/// A view the strict store refuses as unfilled got no upload (`flush_carry_unfilled`); the command reads the image as it is.
pub const VIEW_UNFILLED_OWED: &str = "view_unfilled_owed";
/// A bound view's contents are still unproven after the upload (`carry_unproven_view`); the command reads the image as it is.
pub const VIEW_CONTENTS_OWED: &str = "view_contents_owed";
/// Kinds of image `carry_upload` has no upload route for (named by `carry_plan` or the stencil plane's route; the report says what a PC way would be for each).
/// `CARRY_NO_ROUTE_PLANE` is now only a multisampled stencil plane (its fused store is `heldstencil.rs`'s, which the carry call cannot reach).
/// `CARRY_NO_ROUTE_COMPRESSED` and `CARRY_NO_ROUTE_INCOMPLETE` are no longer given by `carry_plan` (owner G487, unit N3): a compressed image takes the DCC key
/// retake (`carry_keys_for`) or its data bytes as plain texels, an incomplete image takes the cells no recorded writer covered. They stay as the names of
/// the owed counts below, so a census reads one string for each kind.
pub const CARRY_NO_ROUTE_PLANE: &str = "carry_contents_depth_plane";
pub const CARRY_NO_ROUTE_COMPRESSED: &str = "carry_contents_compressed";
pub const CARRY_NO_ROUTE_INCOMPLETE: &str = "carry_contents_incomplete";
pub const CARRY_NO_ROUTE_LAYOUT: &str = "carry_contents_layout";
/// Owed counts of the kinds `carry_upload` now serves from the game's memory as it stands (`stand_in:<name>` beside `read_before_write`, never a refusal):
/// a compressed image whose keys could not be retaken (its data bytes were taken as plain texels), and an image an earlier writer of unknown extent may have
/// reached (`Entry::incomplete`: the cells no recorded writer covered were taken).
pub const CARRY_COMPRESSED_OWED: &str = CARRY_NO_ROUTE_COMPRESSED;
pub const CARRY_INCOMPLETE_OWED: &str = CARRY_NO_ROUTE_INCOMPLETE;
/// A cell whose memory is not resident or is a hole of a save: the game's memory holds nothing there to give.
pub const CARRY_NO_MEMORY: &str = "carry_contents_no_memory";
/// How many DCC specs `State::carry_specs` keeps before it starts again (a spec is a few hundred bytes).
const CARRY_SPEC_CAP: usize = 4096;

/// What `carry_upload` will give the image at a base: the cells to take from memory, the sparse cells no page backs (proven as the device's
/// value, nothing copied), whether a skipped or refused writer owes bytes of the cells (counted), and the first cell reason with no route.
#[derive(Default, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct CarryPlan {
    pub cells: Vec<(u32, u32)>,
    pub unbound: Vec<(u32, u32)>,
    pub owed: bool,
    pub blocked: Option<&'static str>,
    /// The image is compressed (DCC for colour, HTILE for depth): its data bytes are not texels. A colour image takes the DCC key retake first
    /// (`carry_keys_for`), else every compressed image takes its data bytes as plain texels, counted (`CARRY_COMPRESSED_OWED`).
    pub compressed: bool,
    /// An earlier writer of unknown extent may have reached the image (`Entry::incomplete`): the cells no recorded writer covered are taken and counted
    /// (`CARRY_INCOMPLETE_OWED`).
    pub incomplete: bool,
    /// G487 carry (unit N2b): the byte windows `[a, b)` of the cells that `two_homes` blocked and `carry_home_resolved` had not resolved yet. `carry_upload` writes
    /// the other home of each back (`carry_two_homes`) and plans again, so no cell stays blocked by `image_two_homes`.
    pub homes: Vec<(u64, u64)>,
}

/// The commands a read of `addr` that a refused or tainted writer owes comes from: the stand-in note of such a read
/// (`note_owed_read`: `stand_in:<what>_owed` and the `read_before_write` beside it) carries the roots of the surface at `addr`
/// (`UnrunBook::image_taint_roots`, every command that wrote it tainted or refused) and of the byte there (`UnrunBook::roots`).
/// Every other note has none. Cost: two book lookups per owed note; nothing for any other note.
pub(in crate::gpu::native_frame) fn owed_note_roots(unrun: &UnrunBook<'_>, kind: &str, addr: u64) -> Vec<u64> {
    let owed = kind == hole::READ_BEFORE_WRITE || kind.strip_prefix(STAND_IN).is_some_and(|what| what.ends_with("_owed"));
    if !owed {
        return Vec::new();
    }
    let mut roots = unrun.image_taint_roots(addr).unwrap_or_default();
    roots.extend(unrun.roots(GuestRange { base: addr, len: 1 }));
    roots.sort_unstable();
    roots.dedup();
    roots
}

/// `--run-all`: the image store's stand-in notes of the command being decided become its taint reasons, in the order the store made
/// them (the draw's and the dispatch's one rule). An owed read carries its writers' roots (`owed_note_roots`), so a command that reads
/// what a tainted writer owes is tainted by that writer.
pub(in crate::gpu::native_frame) fn note_stand_ins(unrun: &mut UnrunBook<'_>, notes: Vec<(String, u64)>) {
    for (kind, addr) in notes {
        let roots = owed_note_roots(unrun, &kind, addr);
        unrun.taint_note(&kind, addr, &roots);
    }
}

/// G487 carry memo of the store (units N3 and N2b): the DCC spec kept per base (`spec_face`, a `HashMap` by dereference, so every use of `carry_specs` as a map
/// reads as before) and the byte ranges `carry_two_homes` wrote the other home back over (`carry_home_resolved`). A range is resolved only for the command that
/// wrote it back (the frame number and command id are its stamp): a later command meets the history again.
#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct CarryMemo {
    specs: HashMap<u64, TextureSpec>,
    /// (first byte, end, (frame, command) of the write-back, whether the write-back was recorded). At most `CARRY_SYNCED_CAP`.
    synced: Vec<(u64, u64, (u64, u64), bool)>,
}

/// How many written-back ranges `CarryMemo` keeps for one command (a command meets a handful of two-home ranges).
const CARRY_SYNCED_CAP: usize = 64;

impl std::ops::Deref for CarryMemo {
    type Target = HashMap<u64, TextureSpec>;
    fn deref(&self) -> &Self::Target {
        &self.specs
    }
}

impl std::ops::DerefMut for CarryMemo {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.specs
    }
}

impl CarryMemo {
    /// `[a, b)` was written back to the arena by the command `stamp` (`ok`: the write-back was recorded; false: the store refused it and the memory stays as
    /// it is). Ranges of an earlier command are dropped first. Pure bookkeeping.
    pub(in crate::gpu::native_frame::images) fn note_synced(&mut self, a: u64, b: u64, stamp: (u64, u64), ok: bool) {
        self.synced.retain(|s| s.2 == stamp);
        if self.synced.len() >= CARRY_SYNCED_CAP {
            self.synced.remove(0);
        }
        self.synced.push((a, b, stamp, ok));
    }

    /// Whether one write-back of command `stamp` covers `[a, b)` whole. Pure.
    pub(in crate::gpu::native_frame::images) fn resolved(&self, a: u64, b: u64, stamp: (u64, u64)) -> bool {
        self.synced.iter().any(|s| s.2 == stamp && s.0 <= a && b <= s.1)
    }

    /// Whether the write-back of command `stamp` that covers `[a, b)` was recorded (not refused). False where none covers it. Pure.
    pub(in crate::gpu::native_frame::images) fn recorded(&self, a: u64, b: u64, stamp: (u64, u64)) -> bool {
        self.synced.iter().any(|s| s.2 == stamp && s.0 <= a && b <= s.1 && s.3)
    }
}

/// The state of the stand-ins: off unless `--run-all`.
#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct State {
    pub on: bool,
    /// G487 carry mode (live, set by `ImageStore::set_carry`): turns on the owed-read arms (`stand.on || stand.carry`) and the level upload
    /// (`carry_upload`) only. It never turns on a stand-in: every arm that makes up a value keeps `stand.on` alone.
    pub carry: bool,
    /// The unfilled views this bind met under carry (`unfilled_view_or_taint`): base and the refusal strict would have given. The bind
    /// uploads their levels once its surface is made (`flush_carry_unfilled`), then clears the list.
    pub carry_unfilled: Vec<(u64, &'static str)>,
    /// G487 carry (unit N3): the spec of the last DCC T# met at each base (`spec_face`), kept so the keys of a compressed image made earlier can be retaken
    /// for the levels it never held (`carry_keys_for`; `NativeImages::carry_keys_start` needs a `TextureSpec`). Carry only, one entry per base, at most
    /// `CARRY_SPEC_CAP` of them.
    pub carry_specs: CarryMemo,
    /// (kind, address): `stand_in:<name>` and the hole it covers, drained by the consumer after each command.
    pub notes: Vec<(String, u64)>,
    /// A counter that grows with every recorded or noted write: a side image copied at an earlier value is stale.
    pub epoch: u64,
    pub side: HashMap<SideKey, Side>,
    /// The frame's census count of the pre-draw plane copies a draw sampled (`pre_draw_copy`, row `texture_is_target:predraw_copy`): kept only
    /// when the census tool asked, from zero each frame (`begin_frame`).
    pub predraw: u64,
    /// Reads of bytes a refused or tainted writer owes that a `&self` check let through (`owe_read`): noted as stand-ins with the other
    /// notes when the consumer drains them (`flush_owed`).
    pub owed: std::cell::RefCell<Vec<(&'static str, u64)>>,
}

/// A reader's own image of a surface: what the reader describes, at the surface's base.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(in crate::gpu::native_frame::images) struct SideKey {
    base: u64,
    format: i32,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
    volume: bool,
    depth: u32,
    cube: bool,
    // Two queues can be sampling copies of the same image at once.
    snapshot_queue: Option<usize>,
    proven_source: Option<vk::Image>,
    plane_swizzle: Option<u32>,
}

pub(in crate::gpu::native_frame::images) struct Side {
    pub entry: Entry,
    /// The epoch it was last filled at (`u64::MAX`: never copied).
    epoch: u64,
    copied: bool,
}

/// What a copy needs of an image.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame::images) struct Img {
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    format: vk::Format,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
    samples: u32,
}

/// How a snapshot copy is made (`side_image_from`): `convert` the converting draw (else the byte copy), `min_lod` the T#'s MIN_LOD of the source view (a raw view
/// min LOD in 1/256, the copy's view clamps the same). A plain side image is `Snap::default()`.
#[derive(Clone, Copy, Default)]
struct Snap {
    convert: bool,
    min_lod: u32,
}

impl Img {
    fn of(e: &Entry) -> Img {
        Img { image: e.image, aspect: e.aspect, format: e.format, width: e.width, height: e.height, levels: e.levels, layers: e.layers, samples: e.samples }
    }
}

/// The plane a copy reads or writes in `format` and the bytes of one of its texels: the colour of a colour format, the depth
/// or the stencil of a depth format. 0 bytes: no plane this copy can reinterpret (compressed formats, 24-bit depth).
fn plane(format: vk::Format, stencil: bool) -> (vk::ImageAspectFlags, u32) {
    use vk::ImageAspectFlags as A;
    let aspects = vkformat::image_aspects(format);
    let aspect = if stencil || aspects == A::STENCIL {
        A::STENCIL
    } else if aspects.contains(A::DEPTH) {
        A::DEPTH
    } else {
        A::COLOR
    };
    let bytes = match aspect {
        A::DEPTH => depth_aspect_texel(format),
        A::COLOR => format_table::color(format).filter(|f| !f.compressed()).map(|f| f.block.bytes),
        _ => format_table::aspect_bytes(format, aspect),
    };
    (aspect, bytes.unwrap_or(0))
}

/// A comparison copy is queue-private device storage. It has no guest mapping
/// or change feed of its own. Fail any accidental read instead of sourcing data
/// from the owner's address. The plan skips every layer and copy_plane fills it.
struct SnapshotStorage;

impl Arena for SnapshotStorage {
    fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err(hole::ARENA_GAP) }
    fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { Err(hole::ARENA_GAP) }
    fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
}

/// A level mask only proves that *some* tile is resident. Compare the actual
/// binds, including opaque tails and metadata, to the entire mapped layout.
/// Sparse creation queues these places before publishing a record. Remapping
/// updates the units in place, and revokes color coverage before a refill.
fn snapshot_units(
    rec: &sparse::make::SparseRecord, image: vk::Image, layout: &NativeLayout, base: u64,
) -> Result<(), &'static str> {
    if rec.image != image || (rec.layers, rec.levels) != (1, 1) || rec.compressed
        || rec.stencil.is_some() || rec.extra.stencil.is_some()
    {
        return Err("sparse_owner");
    }
    if rec.units.is_empty() || !rec.mask.resident(0, 0) || rec.resident_count() != rec.units.len() {
        return Err("sparse_nonresident");
    }
    let expected = sparse::units::units_of_planes(layout, base, 1, 1, &[], &rec.fs, None, rec.extra.meta.as_ref())?;
    if expected != rec.units || rec.units.iter().any(|&(part, _)| rec.place(part).is_none_or(|p| p.bytes() == 0)) {
        return Err("sparse_bind");
    }
    Ok(())
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// PRT is selected for an aperture even with no missing pages. Require
    /// current guest mapping *and* fully bound device storage on every use.
    fn snapshot_prt(&self, arena: &dyn Arena, e: &Entry, spec: &TextureSpec, range: GuestRange) -> Result<(), &'static str> {
        let GuestRange { base, len } = range;
        let (Ok(held), Ok(asked)) = (&e.layout, &spec.layout) else { return Err("prt_layout") };
        if len == 0 || base.checked_add(len).is_none() || e.slice != Some(len) || held.slice_size != len
            || asked.slice_size != len || held.elem_log2 != 1 || held.sw != asked.sw || held.repack
            || held.msaa.is_some() || held.thick.is_some() || held.mips.len() != 1 || asked.mips.len() != 1
        {
            return Err("prt_layout");
        }
        let mip = |l: &NativeLayout| {
            let m = &l.mips[0];
            (m.width, m.height, m.pitch, m.padded_height, m.offset, m.tail)
        };
        if mip(held) != mip(asked) { return Err("prt_mip"); }
        if e.compressed() || e.stencil.is_some() || e.depth_layout.is_some()
            || self.aliases.overlap.get(&base).is_some_and(|others| !others.is_empty())
            || self.aliases.color_meta.values().any(|&(lo, hi)| base < hi && lo < base + len)
        {
            return Err("prt_alias");
        }
        let k = (base, 0, 0);
        let ledger = &self.contents.ledger;
        if !ledger.recorded.contains(&k) || ledger.refused.contains(&k) || !ledger.cover_full(&k) {
            return Err("prt_cover");
        }
        let written_since = if ledger.track {
            ledger.trace_snapshot_map(base, "compare", None, Some(e));
            Some(*ledger.snapshot_maps.get(&base).ok_or("prt_write_map_unknown")?)
        } else {
            None
        };
        if arena.save_hole(range).is_some() || arena.unordered_sparse_map(range, false) {
            return Err("prt_hole_or_unordered");
        }
        if arena.non_resident(range) || !arena.non_resident_spans(range).is_empty() || arena.locate(range).is_err() {
            return Err("prt_unmapped");
        }
        match (e.sparse, &e.dense) {
            (Some(id), None) if self.sparse.host.is_some() => {
                let rec = self.sparse.record(id).ok_or("sparse_missing")?;
                snapshot_units(rec, e.image, held, base)?;
            }
            (None, Some(d)) if d.base == base && d.layers == 1 && d.slice == len && d.spans.is_empty() => {}
            _ => return Err("prt_backing"),
        }
        let Some(lane) = &self.sparse.lane else { return Err("prt_no_feed") };
        let log = arena.saved_sparse_log().unwrap_or(&sparse::feed::KernelLog);
        // Creation registers the image before publishing the record and
        // retirement removes it under the same image lock.
        if self.sparse.pending.as_ref().is_none_or(|p| p.waiting()) {
            return Err("prt_remap");
        }
        lane.with(|feed, binder| {
            if e.sparse.is_some() && binder.is_none() {
                return Err("prt_remap");
            }
            feed.snapshot_map_ready(log, (base, base + len), e.sparse.map(|id| (id, e.image)), written_since)
        })
    }
    /// A stand-in was made: `stand_in:<name>` and the hole it covers, both about `addr`.
    pub(in crate::gpu::native_frame::images) fn stand_note(&mut self, name: &str, addr: u64, hole: &str) {
        self.push_stand_note(format!("stand_in:{name}"), addr);
        self.push_stand_note(hole.to_string(), addr);
    }

    /// `--run-all`, owner G271: a read of bytes a refused or tainted writer owes (`read_before_write`) is a taint, never a refusal. The
    /// stand-in names itself (`stand_in:<what>`) beside the hole it covers; the consumer notes both as taint reasons of its command
    /// with the roots of the surface's writers (`take_stand_ins`). A rule for any tainted writer and any image kind: strict and live
    /// never reach it (`stand.on` is set by the replay's run-all only).
    pub(in crate::gpu::native_frame::images) fn note_owed_read(&mut self, what: &str, addr: u64) {
        self.stand_note(what, addr, hole::READ_BEFORE_WRITE);
    }

    /// A view of levels nothing filled (`view_levels_check`: `texture_view_unfilled`, or `read_before_write` when a refused or
    /// skipped writer owes a level). Strict refuses by `refusal`. `--run-all`: the view reads the hole pattern the levels hold, and the
    /// command is tainted by the refusal's name (owner G271). Any image kind: the check names levels, not a format.
    ///
    /// G487 carry (live, `stand.carry`, `stand.on` unset): no hole pattern is made (that is a stand-in). The view is accepted and its
    /// levels are taken from the game's memory by the bind once its surface is made (`flush_carry_unfilled`, `carry_upload`); a level
    /// that cannot be given is counted as an owed read there. Cost: one push per unfilled view.
    pub(in crate::gpu::native_frame::images) fn unfilled_view_or_taint(&mut self, base: u64, refusal: &'static str) -> Result<(), &'static str> {
        if !self.stand.on {
            if self.stand.carry {
                if !self.stand.carry_unfilled.iter().any(|&(b, _)| b == base) {
                    self.stand.carry_unfilled.push((base, refusal));
                }
                return Ok(());
            }
            return Err(refusal);
        }
        self.stand_note("view_unfilled_pattern", base, refusal);
        Ok(())
    }

    /// G487 carry: the levels and layers a bind's unfilled views reach (`unfilled_view_or_taint` kept their bases) are taken from the
    /// game's memory once (`carry_upload`). A view whose levels could not all be given is counted as an owed read of the refusal strict
    /// would have given (`stand_in:view_unfilled_owed` beside that name), and the command goes on reading what the image holds.
    /// Err only when the recorder lost the device. Cost: nothing with no unfilled view; else one plan and at most one refill.
    pub(in crate::gpu::native_frame::images) fn flush_carry_unfilled(&mut self, io: &mut Io<'_>, levels: (u32, u32), layers: (u32, u32)) -> Result<(), &'static str> {
        if self.stand.carry_unfilled.is_empty() {
            return Ok(());
        }
        let pending = std::mem::take(&mut self.stand.carry_unfilled);
        for (base, refusal) in pending {
            if self.carry_upload(io, base, levels.0, levels.1, layers).is_err() {
                if let Some(why) = io.rec.failed() {
                    return Err(why);
                }
                self.stand_note(VIEW_UNFILLED_OWED, base, refusal);
            }
        }
        Ok(())
    }

    /// G487 carry: a bound view's contents nothing proved (`unproven_view`, the live fail-closed check of `bind_texture`). The levels the
    /// image never got are taken from the game's memory once (`carry_upload`); what is still unproven after that is counted as an owed
    /// read (`stand_in:view_contents_owed` beside the name) and the command goes on with the image as it is. Err only when the recorder
    /// lost the device. Cost: one `unproven_view` after the plan; the plan and refill only for a view that was refused before.
    pub(in crate::gpu::native_frame::images) fn carry_unproven_view(&mut self, io: &mut Io<'_>, image: u64, base: u64, levels: (u32, u32), layers: (u32, u32)) -> Result<(), &'static str> {
        if image == base && self.carry_upload(io, image, levels.0, levels.1, layers).is_err() {
            if let Some(why) = io.rec.failed() {
                return Err(why);
            }
        }
        if let Some((still, _, _)) = self.unproven_view(image, base, levels.0, levels.1, layers) {
            self.stand_note(VIEW_CONTENTS_OWED, base, still);
        }
        Ok(())
    }

    /// G487 carry: which cells of levels `lo..=hi` and `layers` (first, count) of the image at `base` the store never wrote, and whether
    /// the game's memory can give them. A cell is taken when no uploaded or covered write proves it (`filled`, a full cover), no command that ran touched it (`recorded`; a level an earlier frame's command wrote is in the book and is not taken, unless this frame
    /// refused its writer), and the memory is resident, not a hole of a save and not another image's newer bytes (`two_homes`, unless
    /// `carry_home_resolved`). A skipped or refused writer over the bytes (`has_skipped_writer`, `voided`) is NOT a reason to keep the cell: its bytes are
    /// the game's own, as memory holds them, and the plan says `owed` so the read is counted. A sparse cell no page backs is the device's value
    /// (`unbound`, proven as creation proves it).
    ///
    /// Unit N3 (owner G487): the three kinds that had no route are planned like any other image, the plan says what the route must do for them:
    /// * a depth or stencil image (`e.aspect`): the cells are the depth plane's; the refill detiles them into the DEPTH aspect (`refill_run`, one
    ///   `vkCmdCopyBufferToImage` of the aspect) and the stencil plane has its own route (`carry_stencil_plane`);
    /// * a compressed image (`compressed`): colour takes the DCC key retake first (`carry_keys_for`), every compressed image otherwise takes its data bytes as
    ///   plain texels, counted (`CARRY_COMPRESSED_OWED`);
    /// * an incomplete image (`incomplete`): the cells no recorded writer covered are taken, counted (`CARRY_INCOMPLETE_OWED`).
    ///
    /// Err: only a layout or device route that no PC way gives (`never_held_refusal`: a multisampled image whose refill the device does not offer, no
    /// byte window for a cell). Pure; cost: one range lookup per cell.
    pub(in crate::gpu::native_frame::images) fn carry_plan(&self, arena: &dyn Arena, base: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Result<CarryPlan, &'static str> {
        let mut plan = CarryPlan::default();
        let Some(e) = self.active.surfaces.get(&base) else { return Ok(plan) };
        plan.compressed = e.compressed();
        plan.incomplete = e.incomplete;
        if let Some(why) = self.never_held_refusal(e) {
            return Err(why);
        }
        if e.layout.is_err() {
            return Err(CARRY_NO_ROUTE_LAYOUT);
        }
        let (Some((start, _)), Some(slice)) = (e.range, e.slice) else { return Err(CARRY_NO_ROUTE_LAYOUT) };
        let hi = hi.min(e.levels.saturating_sub(1));
        let end_layer = layers.0.saturating_add(layers.1.max(1)).min(e.layers);
        let ledger = &self.contents.ledger;
        let book = self.contents.written_levels.get(&base).copied().unwrap_or(0);
        for l in lo..=hi {
            if (e.filled.0..=e.filled.1).contains(&l) {
                continue;
            }
            for y in layers.0..end_layer {
                let cell = (base, l, y);
                if ledger.cover_full(&cell) || ledger.recorded.contains(&cell) {
                    continue;
                }
                // A level an earlier frame wrote (the book) holds that frame's texels, unless this frame refused its writer.
                if l < u32::BITS && book & (1 << l) != 0 && !ledger.refused.contains(&cell) {
                    continue;
                }
                if e.sparse.and_then(|id| self.sparse.record(id)).is_some_and(|r| !r.mask.resident(y, l)) {
                    plan.unbound.push((l, y));
                    continue;
                }
                let layer_base = start + u64::from(y) * slice;
                let Some(window) = take_reach(&mut Evaluation::<SealOff>::off(), e, l, y, layer_base, slice) else {
                    plan.blocked.get_or_insert(CARRY_NO_ROUTE_LAYOUT);
                    continue;
                };
                let (a, b) = (layer_base + window.0, layer_base + window.1);
                let r = GuestRange { base: a, len: b - a };
                if arena.non_resident(r) {
                    plan.blocked.get_or_insert(CARRY_NO_MEMORY);
                } else if arena.save_hole(r).is_some() {
                    plan.blocked.get_or_insert(CARRY_NO_MEMORY);
                } else if self.two_homes(arena, base, a, b) && !self.carry_home_resolved(base, a, b) {
                    plan.homes.push((a, b));
                    plan.blocked.get_or_insert(name::IMAGE_TWO_HOMES);
                } else {
                    plan.owed |= self.refills.voided.overlaps(a, b) || ledger.homes.has_skipped_writer(a, b);
                    plan.cells.push((l, y));
                }
            }
        }
        Ok(plan)
    }

    /// Whether the other image's newer bytes of `a..b` were already written to the game's memory by this command (`carry_two_homes`, the guest sync's
    /// write-back: the newer home synced to the arena), so the bytes the arena holds there are the newest and the cell can be taken from them. True only
    /// under live carry, for a range one write-back of this same command covers whole (frame and command id are the stamp). `carry_plan` and
    /// `carry_stencil_plan` take the cell then instead of blocking it `image_two_homes`. Pure; cost: a scan of at most `CARRY_SYNCED_CAP` entries.
    pub(in crate::gpu::native_frame::images) fn carry_home_resolved(&self, _base: u64, a: u64, b: u64) -> bool {
        self.carrying() && self.stand.carry_specs.resolved(a, b, self.carry_stamp())
    }

    /// The stamp of the command being decided: what `CarryMemo` keeps a written-back range for. Two field reads.
    pub(in crate::gpu::native_frame::images) fn carry_stamp(&self) -> (u64, u64) {
        (self.contents.frame_no, self.contents.ledger.cmd)
    }

    /// G487 carry (unit N2b): the plane of a depth image's stencil that is still to be given the game's memory (`carry_stencil_plane` would copy it) is made
    /// ready first when another image holds newer bytes of it: that home is written back to the arena (`carry_two_homes`), which `carry_stencil_plan`
    /// then sees (`carry_home_resolved`). Nothing for any other image or a plane that was written or copied. Cost: a few field reads; one `two_homes` scan.
    fn carry_resolve_stencil_homes(&mut self, io: &mut Io<'_>, base: u64) {
        if !self.carrying() {
            return;
        }
        let Some(e) = self.active.surfaces.get(&base) else { return };
        let Some((lo, len)) = e.stencil else { return };
        if !e.aspect.contains(vk::ImageAspectFlags::STENCIL) || e.stencil_fill.is_some() || e.stencil_served.is_some_and(|stamp| stamp != 0) {
            return;
        }
        if !self.carry_stencil_unwritten(base) {
            return;
        }
        let hi = lo.saturating_add(len);
        if self.two_homes(io.arena, base, lo, hi) && !self.carry_home_resolved(base, lo, hi) {
            self.carry_two_homes(io, base, GuestRange { base: lo, len });
        }
    }

    /// Runs `f` with the image at `base` standing as plain texels: the compression flags (`Entry::metadata`, `Entry::dcc`, `Entry::compressed`) are down for the
    /// call and put back after it. The refill refuses the cells of a compressed image by name (`image_guest_bytes_compressed`: the game's bytes are
    /// the console's compressed bytes, no decoder is public), and the carry takes those bytes as texels all the same: the bytes are the game's own
    /// as memory holds them, counted unproven (`CARRY_COMPRESSED_OWED`), as the DCC key retake does for a texture that is made (`dcckeys.rs`, route
    /// "texels"). Nothing is decoded and nothing is made up. A base with no image just calls `f`.
    pub(in crate::gpu::native_frame::images) fn carry_as_plain<R>(&mut self, base: u64, f: impl FnOnce(&mut Self) -> R) -> R {
        let flags = self.active.surfaces.get_mut(&base).map(|e| (std::mem::take(&mut e.metadata), std::mem::take(&mut e.dcc)));
        let out = f(self);
        if let Some((metadata, dcc)) = flags && let Some(e) = self.active.surfaces.get_mut(&base) {
            e.metadata = metadata;
            e.dcc = dcc;
        }
        out
    }

    /// G487 carry (`ImageStore::carry_contents`): the levels of the image at `base` the store never wrote get the game's memory bytes once,
    /// by the route a never-held level already has: the cells are owed the arena's bytes (`owe_never_held`) and the refill serves them
    /// (`refill_view`: the detile of what a recorded buffer write left, or the staged bytes), which proves each cell in the ledger
    /// (`initialize_cell`), so a second call finds nothing to do. No hole pattern and no diagnostic clear. Recorded outside any rendering
    /// instance (call it before the pass opens). A read of bytes a skipped or refused writer owes is counted (`stand_in:carry_contents_owed`
    /// beside `read_before_write`, with the writers as roots). Ok: nothing was owed or every cell was given. Err: the first reason a cell
    /// has no upload route (`carry_plan`) or the refill's own name; the cells that could be given were. Does nothing unless `stand.carry`
    /// (and never with `stand.on`, whose stand-ins decide). Cost: nothing for a clean image; one plan and one refill per level served.
    ///
    /// Unit N3 (owner G487): every kind of never-written image is made from the game's memory under carry. A depth image takes its depth plane through the
    /// same refill (its DEPTH aspect) and then its stencil plane (`carry_stencil_plane`, the STENCIL aspect); a base that is a depth image's stencil plane
    /// names that image's plane. A compressed colour image takes the DCC key retake (`carry_keys_for`, `dcckeys::carry_keys_start`): keys that say one clear colour
    /// clear the cells, keys of several kinds compose over the plain upload for the planned cells only (`carry_filter_compose`), plain keys and no keys give the
    /// data bytes as plain texels. An incomplete image takes the cells no recorded writer covered and counts them.
    pub(in crate::gpu::native_frame::images) fn carry_upload(&mut self, io: &mut Io<'_>, base: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Result<(), &'static str> {
        if !self.stand.carry || self.stand.on || hi < lo {
            return Ok(());
        }
        // A T# at a depth image's stencil plane reads that plane: the image is the depth image's, the plane has its own route.
        let image = self.canon(base);
        if image != base {
            self.carry_resolve_stencil_homes(io, image);
            return self.carry_stencil_plane(io, image);
        }
        let mut plan = self.carry_plan(io.arena, base, lo, hi, layers)?;
        // G487 carry (unit N2b): a cell over bytes another image holds newer is not blocked. The other home is written back to the arena first
        // (`carry_two_homes`, which also notes the range resolved and counts it owed), and the cell is planned again from the memory as it then stands.
        if !plan.homes.is_empty() {
            for (a, b) in std::mem::take(&mut plan.homes) {
                self.carry_two_homes(io, base, GuestRange { base: a, len: b - a });
            }
            plan = self.carry_plan(io.arena, base, lo, hi, layers)?;
        }
        for &(l, y) in &plan.unbound {
            self.contents.ledger.initialize_cell((base, l, y));
        }
        let served = if plan.cells.is_empty() { Ok(()) } else { self.carry_cells(io, base, (lo, hi), layers, &plan) };
        // The depth image's stencil plane: never written, given the game's memory once (nothing for any other image).
        self.carry_resolve_stencil_homes(io, base);
        let stencil = self.carry_stencil_plane(io, base);
        served?;
        stencil?;
        plan.blocked.map_or(Ok(()), Err)
    }

    /// The cells of `plan` are given the game's memory: the keys of a compressed colour image first (`carry_keys_for`), then one of the three routes
    /// (a clear colour, the plain upload, the plain upload and the filtered compose), and the counts (`carry_contents_owed`, `carry_contents_incomplete`,
    /// `carry_contents_compressed`). Err: the route's own name; nothing is counted then.
    fn carry_cells(&mut self, io: &mut Io<'_>, base: u64, levels: (u32, u32), layers: (u32, u32), plan: &CarryPlan) -> Result<(), &'static str> {
        let mut keys = if plan.compressed { self.carry_keys_for(io.arena, base) } else { None };
        let clear = match keys.as_ref().map(|(k, _)| &k.keys) {
            Some(KeysMade::Clear(value)) => Some(*value),
            _ => None,
        };
        let served = match clear {
            Some(value) => self.carry_clear_cells(io, base, plan, value),
            None => self.carry_upload_cells(io, base, levels, layers, plan),
        };
        let keys_taken = keys.is_some();
        let composed = match (served, keys.take()) {
            (Ok(()), Some((k, spec))) => self.carry_compose_cells(io, base, plan, k, &spec),
            (served, Some((k, _))) => {
                self.carry_keys_abandon(k);
                served
            }
            (served, None) => served,
        };
        composed?;
        if plan.owed {
            self.stand_note(CARRY_CONTENTS_OWED, base, hole::READ_BEFORE_WRITE);
        }
        if plan.incomplete {
            self.stand_note(CARRY_INCOMPLETE_OWED, base, hole::READ_BEFORE_WRITE);
        }
        if plan.compressed && !keys_taken {
            self.stand_note(CARRY_COMPRESSED_OWED, base, hole::READ_BEFORE_WRITE);
        }
        Ok(())
    }

    /// The plain upload of the planned cells: owed the arena's bytes (`owe_never_held`), served by the refill (`refill_view`), the marks taken back whatever
    /// the answer. A compressed image stands as plain texels for the refill (`carry_as_plain`). Err: the refill's own name.
    fn carry_upload_cells(&mut self, io: &mut Io<'_>, base: u64, levels: (u32, u32), layers: (u32, u32), plan: &CarryPlan) -> Result<(), &'static str> {
        let added = self.owe_never_held(base, plan.cells.clone());
        let served = if plan.compressed {
            self.carry_as_plain(base, |images| images.refill_view(io, base, levels, layers))
        } else {
            self.refill_view(io, base, levels, layers)
        };
        if let Some(rec) = self.refills.refill.stale.get_mut(&base) {
            for c in &added {
                rec.cells.remove(c);
                rec.never.remove(c);
            }
            if rec.cells.is_empty() && !rec.all && rec.alias.is_empty() {
                self.refills.refill.stale.remove(&base);
            }
        }
        served
    }

    /// The keys of the compressed colour image at `base`, taken again from the game's memory (`dcckeys::carry_keys_start`, unit U5), with the spec they were
    /// taken for. None: the image is not a colour image whose spec this store met (`carry_note_spec`) at the image's own shape, or the key retake took nothing
    /// (it names its reason in its own line): the caller takes the data bytes as plain texels, counted. Cost: one clone of the spec, one key retake.
    fn carry_keys_for(&mut self, arena: &dyn Arena, base: u64) -> Option<(CarryKeys, TextureSpec)> {
        let e = self.active.surfaces.get(&base)?;
        let spec = self.stand.carry_specs.get(&base)?;
        if e.aspect != vk::ImageAspectFlags::COLOR || spec.format != e.format || spec.dim == Dim::D3
            || (spec.t.width, spec.t.height, spec.levels, spec.layers, spec.samples) != (e.width, e.height, e.levels, e.layers, e.samples)
        {
            return None;
        }
        let spec = spec.clone();
        let k = self.carry_keys_start(arena, &spec)?;
        Some((k, spec))
    }

    /// Keys that say one clear colour: the planned cells ARE that colour (one `vkCmdClearColorImage` of each cell's subresource; the driver converts the
    /// value to the format), no bytes are read. Each cell is proven in the ledger and its producer is the transfer, as the refill's own clear route does
    /// (`refill_run`, `fill_image`). Err: the recorder's name.
    fn carry_clear_cells(&mut self, io: &mut Io<'_>, base: u64, plan: &CarryPlan, value: vk::ClearColorValue) -> Result<(), &'static str> {
        let Some(image) = self.active.surfaces.get(&base).map(|e| e.image) else { return Ok(()) };
        io.rec.image_use(image, vk::ImageAspectFlags::COLOR, Use::TransferDst);
        let cmd = io.rec.cmd();
        if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(name::IMAGE_MEMORY_WRITE_NOT_APPLIED)) {
            return Err(why);
        }
        for &(level, layer) in &plan.cells {
            let range = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: level, level_count: 1, base_array_layer: layer, layer_count: 1,
            };
            io.rec.clear_color_image(cmd, image, range, value);
        }
        if let Some(why) = io.rec.failed() {
            return Err(why);
        }
        for &(level, layer) in &plan.cells {
            self.contents.ledger.initialize_cell((base, level, layer));
            self.contents.ledger.color_producer(base, (level, level), (layer, 1), ColorStore::Transfer { recording: io.rec.recording() });
        }
        self.stand.epoch += 1;
        self.refills.refill.counts[1] += plan.cells.len() as u64;
        Ok(())
    }

    /// After the plain upload of the planned cells: the tiles of the retaken keys that are clear codes or comp to single, composed over the cells the upload
    /// wrote and nowhere else (`carry_filter_compose`; the compose of `dcccompose.rs` copies tiles by (level, layer), and a cell that already held texels is
    /// not touched). Keys that are plain give nothing to compose. The keys held as the game's own bytes are noted (`meta_carry_note`) as a made texture's are. The
    /// scratch images `carry_keys_start` made are for the whole compose and go back; the filtered compose makes its own. Err: the compose's own name
    /// (a device that does not offer its copies, a full frame budget); the cells then hold the plain texels, counted by the caller as an error of the cell route.
    fn carry_compose_cells(&mut self, io: &mut Io<'_>, base: u64, plan: &CarryPlan, k: CarryKeys, spec: &TextureSpec) -> Result<(), &'static str> {
        let filtered = match &k.keys {
            KeysMade::Compose(c) => Some(carry_filter_compose(c, &plan.cells)),
            _ => None,
        };
        let held = k.held;
        self.carry_keys_abandon(k);
        if held && let Some((lo, hi)) = texture_dcc_meta(spec).ok().and_then(|(lo, size)| Some((lo, lo.checked_add(size)?))) {
            self.meta_carry_note(lo, hi);
        }
        let Some(c) = filtered else { return Ok(()) };
        if c.clears.is_empty() && c.singles.is_empty() {
            return Ok(());
        }
        let scratches = self.dcc_compose_prepare(spec, &c)?;
        self.dcc_compose_record(io, base, &c, scratches)
    }

    /// [`Self::note_owed_read`] from a check that only holds `&self`: kept until `flush_owed`. Cost: one push per owed read.
    pub(in crate::gpu::native_frame::images) fn owe_read(&self, what: &'static str, addr: u64) {
        self.stand.owed.borrow_mut().push((what, addr));
    }

    /// The owed reads `owe_read` kept become stand-in notes (the consumer's `take_stand_ins` calls it first).
    pub(in crate::gpu::native_frame::images) fn flush_owed(&mut self) {
        let owed = std::mem::take(&mut *self.stand.owed.borrow_mut());
        for (what, addr) in owed {
            self.note_owed_read(what, addr);
        }
    }

    fn push_stand_note(&mut self, kind: String, addr: u64) {
        if D::ENABLED {
            self.contents.ledger.diagnostics.record(|out| out.taints.push(kind.clone()));
        }
        self.stand.notes.push((kind, addr));
    }

    /// The T# spec of a fetch. A T# word the strict decode refuses as not proven (a bit the decode does not read, a mip range
    /// past the resource's chain) is, with the stand-ins on, taken at face value: the decode's own fields. Every other refusal
    /// (a type, format or mip range the decode cannot lay out) stands.
    ///
    /// G487 carry (unit N3): under carry (never with `--run-all`) the spec of a DCC T# is kept per base (`carry_note_spec`), so the keys of a compressed image
    /// made earlier can be retaken for the levels it never held. Cost: one `dcc` test; for a DCC spec in carry one map lookup and a compare.
    pub(in crate::gpu::native_frame::images) fn spec_face(&mut self, tsharp: &[u32; 8], uses: ImageUses, write: bool) -> Result<TextureSpec, &'static str> {
        let spec = self.spec_face_decode(tsharp, uses, write)?;
        if self.stand.carry && !self.stand.on && spec.dcc {
            self.carry_note_spec(&spec);
        }
        Ok(spec)
    }

    /// The spec of a DCC T# is kept for `carry_keys_for` (one per base, replaced when the T# words change). Carry only.
    pub(in crate::gpu::native_frame::images) fn carry_note_spec(&mut self, s: &TextureSpec) {
        let kept = self.stand.carry_specs.get(&s.t.base).is_some_and(|k| k.t.raw == s.t.raw && k.format == s.format);
        if kept {
            return;
        }
        if self.stand.carry_specs.len() >= CARRY_SPEC_CAP && !self.stand.carry_specs.contains_key(&s.t.base) {
            self.stand.carry_specs.clear();
        }
        self.stand.carry_specs.insert(s.t.base, s.clone());
    }

    fn spec_face_decode(&mut self, tsharp: &[u32; 8], uses: ImageUses, write: bool) -> Result<TextureSpec, &'static str> {
        let lax = self.texture_decode.lax_unread;
        let stand_in = self.stand.on;
        let strict = if D::WHAT_IF && !lax && let Some(replay) = self.contents.ledger.diagnostics.range_replay()
            && let Some(input) = replay.texture.take()
        {
            let keep = std::cell::Cell::new(true);
            replay.batch.while_proved(|batch| {
                let mut evaluation = crate::gpu::native_frame::issue::allwhy::what_if::wifrange::command_evaluation(batch, input);
                let result = tsharp::texture_spec_evaluated(tsharp, false, false, write, uses,
                    vkformat::resolve, &mut evaluation);
                keep.set(!(stand_in && matches!(result, Err(name::TEXTURE_WORDS | name::TEXTURE_MIPS))));
                result
            }, || keep.get())
        } else {
            texture_spec_view(tsharp, lax, uses, write)
        };
        let Err(n) = strict else { return strict };
        if !self.stand.on || !(n == name::TEXTURE_WORDS || n == name::TEXTURE_MIPS) {
            return Err(n);
        }
        let (mut s, mut notes) = match texture_spec_view(tsharp, true, uses, write) {
            Ok(s) => (s, Vec::new()),
            // The mip range names levels the resource does not have: the resource is taken to hold every level its size allows and
            // the view is clamped to them (Vulkan needs the view inside the image).
            Err(m) if m == name::TEXTURE_MIPS => {
                let mut s = texture_spec_levels(tsharp, true, true, write, uses)?;
                let last_level = s.levels - 1;
                let base = s.t.base_level.min(last_level);
                let last = s.t.last_level.clamp(base, last_level);
                s.t.base_level = base;
                s.t.last_level = last;
                s.base_level = base;
                s.view_levels = last - base + 1;
                (s, vec![("mip_range_clamped", name::TEXTURE_MIPS)])
            }
            Err(m) => return Err(m),
        };
        if n == name::TEXTURE_WORDS {
            notes.push(("t_words_face_value", n));
        }
        for (what, hole) in notes {
            self.stand_note(what, s.t.base, hole);
        }
        Ok(s)
    }

    /// `--run-all`: a read of a surface the command renders into. The reader gets its own image (`side_texture`), copied from the
    /// plane at the time of the fetch.
    pub(in crate::gpu::native_frame::images) fn copy_for_target_read(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], uses: ImageUses) -> Result<Surface, &'static str> {
        if !self.stand.on {
            return Err("image_unresolved");
        }
        if uses.degamma {
            return Err(name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT);
        }
        let s = self.spec_face(tsharp, uses, false)?;
        // (Nor a UNORM view of an sRGB format: a skip-degamma use of a copy is refused the same way.)
        if uses.skip && is_srgb_format(s.format) {
            return Err(name::TEXTURE_SKIP_DEGAMMA_NO_VIEW_FORMAT);
        }
        self.side_texture(io, &s, "texture_is_target")
    }

    /// A read of a plane of the depth target the draw also writes (`draw::own_plane`, every such plane): the reader's own image,
    /// copied from the plane now (before the draw's rendering instance begins; the recorder orders the copy before the draw's own use of the
    /// target). The strict decode of the T# (no face-value words), no stand-in note and no taint: the copy is the plane's bytes as the
    /// draw's first fragment finds them, the best evidence of the value a read of the plane has (on the console it races the depth block's
    /// cache and has none; owner G391). A plane the copy cannot hold (the texel sizes differ, so `copy_plane` copied nothing) is refused:
    /// an image made from the arena would not be the plane. One census count (`PREDRAW_COPY`) per copy; the copy is one `vkCmdCopyImageToBuffer`
    /// and one `vkCmdCopyBufferToImage` over the plane's levels and layers, with one barrier between them.
    pub(in crate::gpu::native_frame::images) fn pre_draw_copy(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], uses: ImageUses) -> Result<Surface, &'static str> {
        // (A copy has no sRGB view: a force-degamma use of it is refused, `texture_force_degamma_no_view_format`.)
        if uses.degamma {
            return Err(name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT);
        }
        let s = texture_spec_view(tsharp, self.texture_decode.lax_unread, uses, false)?;
        if uses.skip && is_srgb_format(s.format) {
            return Err(name::TEXTURE_SKIP_DEGAMMA_NO_VIEW_FORMAT);
        }
        let (surface, copied) = self.side_image(io, &s, true)?;
        if !copied {
            return Err(PLANE_COPY_UNAVAILABLE);
        }
        if self.census_on() {
            self.stand.predraw += 1;
        }
        Ok(surface)
    }

    /// A written color image stays the owner. Reuse only the allocation of a private sampling image, never its contents. The plane of the colour view a depth
    /// comparison reads is copied into a depth image the compare sampler can read (`native_sampler::compare_copy_route`, the route by the source's format):
    /// * Bytes (R16_UNORM into D16_UNORM, R32_SFLOAT into D32_SFLOAT where the device enabled VK_EXT_depth_range_unrestricted): `copy_plane`, an image to buffer
    ///   to image copy of every level and layer, texels unchanged;
    /// * Convert (every other UNORM, SNORM, SFLOAT or sRGB colour format, and R32_SFLOAT without the extension): `convert_plane`, one full-screen draw per level
    ///   and layer of the view into the D32_SFLOAT copy, the plane's red channel as the fragment depth, clamped to [0, 1] (`compare_convert`).
    /// The view is any the compare accepts: 2D, 2D array, cube and cube array, over any window of levels and layers of the plane (the copy's view is the source
    /// view's window). A 1D or 3D view is no image of a comparison (`compare_sampler_not_depth`, named by `native_sampler::check_copy`; here blocked with its own
    /// reason). No arena data may fill the copy. Every copy is recorded in queue order with the barriers of its route (`image_use` of the transfer, sampled or depth
    /// attachment use) and checked against `native_sampler::check_copy` before it is handed out.
    ///
    /// G487 (live carry, `stand.carry`): a source whose contents are unproven (unrecorded, owed, uncovered or written by the GPU since the arena was filled) is
    /// copied as the image holds it and counted as an owed read (`compare_snapshot_owed`); strict and replay keep the blocks. The blocks that remain are the ones
    /// where the copy cannot be made: another owner, a stale or partly resident image, a description the engine cannot copy.
    pub(in crate::gpu::native_frame::images) fn d16_snapshot(
        &mut self, io: &mut Io<'_>, words: &[u32; 8], source: Surface,
    ) -> Result<Option<Surface>, &'static str> {
        macro_rules! blocked {
            ($($detail:tt)*) => {{
                crate::gpu::native_frame::compute::compare::snapshot_blocked(|| format!($($detail)*));
                return Ok(None);
            }};
        }
        let base = source.base;
        if self.stand.on { blocked!("stand_in"); }
        let offer = native_sampler::process_copy_offer();
        let route = match native_sampler::compare_copy_route(source.format, source.aspect, offer) {
            Ok(route) => route,
            Err(why) => blocked!("route format={:?} aspect={:?} reason={why}", source.format, source.aspect),
        };
        let depth = route.depth();
        if !self.depth_compare_format(depth) { blocked!("depth_comparison format={depth:?}"); }
        let canonical = self.canon(base);
        if canonical != base { blocked!("alias canonical={canonical:#x}"); }
        let mut spec = match texture_spec(words) {
            Ok(spec) => spec,
            Err(why) => blocked!("texture_spec reason={why}"),
        };
        if spec.dim == Dim::D3 { blocked!("view_type_3d base={base:#x}"); }
        if spec.t.base != base || spec.format != source.format || spec.dcc || spec.samples != 1
            || matches!(spec.dim, Dim::D2Msaa | Dim::D2MsaaArray) || spec.view_levels == 0 || spec.view_layers == 0
            || words[3] & 7 != 4 || spec.layout.is_err()
        {
            blocked!("spec base={:#x} format={:?} dcc={} dim={:?} samples={} layers={} levels={} view={:?} x={} layout_ok={}",
                spec.t.base, spec.format, spec.dcc, spec.dim, spec.samples, spec.layers, spec.levels,
                (spec.base_level, spec.view_levels, spec.base_layer, spec.view_layers), words[3] & 7, spec.layout.is_ok());
        }
        let Some(e) = self.active.surfaces.get(&base) else { blocked!("owner_absent") };
        if e.image != source.image { blocked!("owner_changed"); }
        if e.aspect != source.aspect || e.layers != spec.layers || family_of(e) != family_of_spec(&spec) {
            blocked!("family aspect={:?} layers={} held={:?} asked={:?}", e.aspect, e.layers, family_of(e), family_of_spec(&spec));
        }
        if e.stale { blocked!("stale"); }
        if !e.device_value.is_empty() { blocked!("device_value"); }
        // The view the shader reads (it may have promoted the same descriptor to a one-layer array): its type and window are the copy's.
        let Some((key, _)) = e.views.iter().find(|(_, view)| **view == source.view) else { blocked!("missing_view") };
        if key.purpose != Purpose::Sampled || key.format != source.format.as_raw() {
            blocked!("view key={key:?}");
        }
        let (view_levels, view_layers, min_lod) = (key.levels, key.layers, key.min_lod);
        let view_ty = vk::ImageViewType::from_raw(key.ty);
        match (view_ty, spec.dim) {
            (vk::ImageViewType::TYPE_2D, Dim::D2) | (vk::ImageViewType::CUBE, Dim::Cube) | (vk::ImageViewType::CUBE_ARRAY, Dim::CubeArray) => {}
            (vk::ImageViewType::TYPE_2D_ARRAY, Dim::D2 | Dim::D2Array) => spec.dim = Dim::D2Array,
            (vk::ImageViewType::TYPE_1D | vk::ImageViewType::TYPE_1D_ARRAY, _) => blocked!("view_type_1d ty={}", key.ty),
            (vk::ImageViewType::TYPE_3D, _) => blocked!("view_type_3d ty={}", key.ty),
            _ => blocked!("view_type ty={} dim={:?}", key.ty, spec.dim),
        }
        let range = native_sampler::ViewRange { base_level: view_levels.0, levels: view_levels.1, base_layer: view_layers.0, layers: view_layers.1 };
        let (level_hi, layer_end) = (view_levels.0.saturating_add(view_levels.1).saturating_sub(1), view_layers.0.saturating_add(view_layers.1));
        if view_levels.1 == 0 || view_layers.1 == 0 || level_hi >= spec.levels || layer_end > spec.layers
            || !native_sampler::view_layers_fit(view_ty, view_layers.1)
        {
            blocked!("view_window levels={view_levels:?} layers={view_layers:?} image_levels={} image_layers={}", spec.levels, spec.layers);
        }
        // The copy's view is the source view's window.
        (spec.base_level, spec.view_levels, spec.base_layer, spec.view_layers) = (view_levels.0, view_levels.1, view_layers.0, view_layers.1);
        // Contents proofs (G487: counted, not blocked, under live carry; the copy is the image's contents as they stand).
        let carry = self.stand.carry;
        let mut owed = false;
        macro_rules! unproven {
            ($why:literal, $($detail:tt)*) => {{
                if !carry { blocked!($($detail)*); }
                owed = true;
            }};
        }
        if !self.contents.ledger.is_recorded(base) { unproven!("unrecorded", "unrecorded"); }
        if self.refill_view_owed(base, (view_levels.0, level_hi), view_layers) { unproven!("refill_owed", "refill_owed"); }
        if let Some((why, level, refused)) = self.unproven_view(base, base, view_levels.0, level_hi, view_layers) {
            unproven!("coverage", "coverage reason={why} level={level} refused={refused} incomplete={}", e.incomplete);
        }
        let Some((start, len)) = e.range else { blocked!("missing_range") };
        if start != base { blocked!("range_base start={start:#x} len={len:#x}"); }
        if io.arena.gpu_written(GuestRange { base, len }) { unproven!("gpu_written", "gpu_written len={len:#x}"); }
        if (e.sparse.is_some() || e.dense.is_some())
            && let Err(why) = self.snapshot_prt(io.arena, e, &spec, GuestRange { base, len })
        {
            blocked!("{why} sparse={} dense={} len={len:#x}", e.sparse.is_some(), e.dense.is_some());
        }
        let (dst_need, src_need) = match route {
            native_sampler::CompareCopyRoute::Bytes { .. } => (vk::FormatFeatureFlags::TRANSFER_DST | vk::FormatFeatureFlags::TRANSFER_SRC, vk::FormatFeatureFlags::TRANSFER_SRC),
            native_sampler::CompareCopyRoute::Convert { .. } => (vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT, vk::FormatFeatureFlags::SAMPLED_IMAGE),
        };
        if !vkformat::format_features(depth).contains(dst_need | vk::FormatFeatureFlags::SAMPLED_IMAGE) {
            blocked!("depth_features format={depth:?}");
        }
        if !vkformat::format_features(source.format).contains(src_need) {
            blocked!("source_features format={:?}", source.format);
        }
        let src = Img::of(e);
        depthcopy::gate(&*io.rec)?;
        if owed {
            self.owe_read("compare_snapshot_owed", base);
        }
        spec.format = depth;
        let snap = Snap { convert: matches!(route, native_sampler::CompareCopyRoute::Convert { .. }), min_lod };
        let (surface, copied) = self.side_image_from(io, &spec, true, Some(src), snap)?;
        if !copied { return Err(io.rec.failed().unwrap_or("compare_snapshot_copy_failed")); }
        // The copy is the depth image of exactly this view: the selection's own checks, before it is handed out (`native_sampler::check_copy`).
        let mapping = [vk::ComponentSwizzle::IDENTITY; 4];
        let selected = native_sampler::SamplingView {
            image: native_sampler::handle_id(source.image), surface: source, mapping, ty: view_ty, samples: vk::SampleCountFlags::TYPE_1,
            features: native_sampler::format_features2(source.format), border_swizzle: false,
        };
        let made = native_sampler::DepthCopy {
            source: (selected.image, source, mapping), image: native_sampler::handle_id(surface.image), surface, mapping, ty: view_ty,
            samples: vk::SampleCountFlags::TYPE_1, features: native_sampler::format_features2(depth), convert_pass: offer.convert_pass,
            source_range: range, range,
        };
        if let Err(why) = native_sampler::check_copy(&selected, &made, native_sampler::CopyFilter::default(), offer) {
            blocked!("check_copy reason={why} format={:?}", source.format);
        }
        Ok(Some(surface))
    }

    /// The Convert route's copy: one draw per level and layer of the view's window (`s.base_level` for `s.view_levels` levels, `s.base_layer` for `s.view_layers`
    /// layers) from the colour plane `owner` (the source image of the store) into the depth image of the side entry `side`, recorded in a graphics side batch
    /// scope like the byte copy (`depthcopy`). The source is read through a sampled 2D view of each level and layer, the destination written through a depth
    /// attachment view of it (both made once per image and kept with it). False: nothing was drawn (a view or the command buffer could not be made, or no
    /// graphics work); the caller's `compare_snapshot_copy_failed` stands.
    fn convert_plane(&mut self, io: &mut Io<'_>, owner: u64, side: &SideKey, s: &TextureSpec) -> bool {
        depthcopy::scoped(io, |io| Ok(self.convert_plane_in(io, owner, side, s))).unwrap_or(false)
    }

    fn convert_plane_in(&mut self, io: &mut Io<'_>, owner: u64, side: &SideKey, s: &TextureSpec) -> bool {
        let levels = (s.base_level, s.view_levels);
        let layers = (s.base_layer, s.view_layers);
        let Some(src) = self.active.surfaces.get_mut(&owner) else { return false };
        let (src_image, src_aspect, src_format, width, height) = (src.image, src.aspect, src.format, src.width, src.height);
        let passes = compare_convert::passes(width, height, levels, layers);
        if passes.is_empty() || src.samples != 1 {
            return false;
        }
        let mut from = Vec::with_capacity(passes.len());
        for p in &passes {
            let key = ViewKey {
                ty: vk::ImageViewType::TYPE_2D.as_raw(), format: src_format.as_raw(), aspect: vk::ImageAspectFlags::COLOR.as_raw(), comps: [0; 4],
                levels: (p.level, 1), layers: (p.layer, 1), min_lod: 0, slices: (0, 0), purpose: Purpose::Sampled,
            };
            match Self::view_in(src, owner, key) {
                Ok(view) => from.push(view),
                Err(_) => return false,
            }
        }
        let Some(sd) = self.stand.side.get_mut(side) else { return false };
        let (dst_image, dst_aspect) = (sd.entry.image, sd.entry.aspect);
        let mut jobs = Vec::with_capacity(passes.len());
        for (p, src_view) in passes.iter().zip(from) {
            let key = ViewKey {
                ty: vk::ImageViewType::TYPE_2D.as_raw(), format: sd.entry.format.as_raw(), aspect: vk::ImageAspectFlags::DEPTH.as_raw(), comps: [0; 4],
                levels: (p.level, 1), layers: (p.layer, 1), min_lod: 0, slices: (0, 0), purpose: Purpose::Depth,
            };
            match Self::view_in(&mut sd.entry, owner, key) {
                Ok(dst) => jobs.push(compare_convert::Job { src: src_view, dst, width: p.width, height: p.height }),
                Err(_) => return false,
            }
        }
        // The side batch (if the queue needs one) opens before either image is used: nothing of the draws was recorded before it.
        if depthcopy::open(&mut *io.rec).is_err() {
            return false;
        }
        io.rec.image_use(src_image, src_aspect, Use::Read);
        io.rec.image_use(dst_image, dst_aspect, Use::Depth { write: true });
        let cmd = io.rec.graphics_utility_cmd();
        if io.rec.failed().is_some() || cmd == vk::CommandBuffer::null() {
            return false;
        }
        compare_convert::record(cmd, &jobs).is_ok()
    }

    /// Copies one plane of `src` over one plane of `dst` through a buffer (Vulkan spec, `vkCmdCopyImageToBuffer` and
    /// `vkCmdCopyBufferToImage`: the texels are written to the buffer in the source plane's format and read from it in the
    /// destination's, so the planes need the same texel size). Levels and layers both hold, over the part of each level
    /// both have. False: nothing was copied (the texel sizes differ, or no plane can be copied).
    fn copy_plane(&mut self, io: &mut Io<'_>, src: Img, src_plane: (vk::ImageAspectFlags, u32), dst: Img, dst_plane: (vk::ImageAspectFlags, u32)) -> bool {
        depthcopy::scoped(io, |io| Ok(self.copy_plane_in(io, src, src_plane, dst, dst_plane))).unwrap_or(false)
    }

    fn copy_plane_in(&mut self, io: &mut Io<'_>, src: Img, src_plane: (vk::ImageAspectFlags, u32), dst: Img, dst_plane: (vk::ImageAspectFlags, u32)) -> bool {
        let bytes = u64::from(src_plane.1);
        // A multisampled image takes no buffer copy (Vulkan: `vkCmdCopyImageToBuffer` and `vkCmdCopyBufferToImage` need a one-sample image).
        if bytes == 0 || src_plane.1 != dst_plane.1 || src.samples > 1 || dst.samples > 1 {
            return false;
        }
        let levels = src.levels.min(dst.levels);
        let layers = src.layers.min(dst.layers);
        let (mut from, mut to) = (Vec::new(), Vec::new());
        let mut at = 0u64;
        for level in 0..levels {
            let (w, h) = ((src.width >> level).max(1).min((dst.width >> level).max(1)), (src.height >> level).max(1).min((dst.height >> level).max(1)));
            let region = |aspect: vk::ImageAspectFlags| vk::BufferImageCopy::default()
                .buffer_offset(at)
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: level, base_array_layer: 0, layer_count: layers })
                .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
            from.push(region(src_plane.0));
            to.push(region(dst_plane.0));
            at += (u64::from(w) * u64::from(h) * u64::from(layers) * bytes).next_multiple_of(16);
        }
        if at == 0 {
            return false;
        }
        // A depth or stencil plane's buffer copy is graphics-only work (VUID-vkCmdCopyBufferToImage-commandBuffer-07739, VUID-vkCmdCopyImageToBuffer-commandBuffer-10216):
        // where a live compute queue's device offers no side batch nothing is copied (the caller's named arena fallback).
        let plane_copy = depthcopy::is_plane(src_plane.0) || depthcopy::is_plane(dst_plane.0);
        if plane_copy && depthcopy::gate(&*io.rec).is_err() {
            return false;
        }
        let c = self.device();
        let Ok(scratch) = self.scratch_for(at) else { return false };
        if plane_copy && depthcopy::open(&mut *io.rec).is_err() {
            return false;
        }
        io.rec.image_use(src.image, src.aspect, Use::TransferSrc);
        io.rec.image_use(dst.image, dst.aspect, Use::TransferDst);
        let cmd = io.rec.cmd();
        let buffer = scratch.begin(&c.device, cmd);
        unsafe {
            c.device.cmd_copy_image_to_buffer(cmd, src.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer, &from);
            let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
            c.device.cmd_copy_buffer_to_image(cmd, buffer, dst.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &to);
        }
        true
    }

    /// The surface at `base` was taken out (`old`) and made again as a writer describes it: the old bytes are copied over the
    /// new image where the texel sizes allow, and the old image goes to the graveyard (a fetch that spans this sees the image
    /// it holds was replaced, as for `grow`).
    pub(in crate::gpu::native_frame::images) fn stand_replaced(&mut self, io: &mut Io<'_>, old: Entry, base: u64, what: &str) {
        let new = self.active.surfaces.get(&base).map(Img::of);
        let copied = match new {
            Some(n) => {
                let o = Img::of(&old);
                self.copy_plane(io, o, plane(o.format, false), n, plane(n.format, false))
            }
            None => false,
        };
        self.bury(old);
        self.contents.grown += 1;
        self.stand_note(&format!("{what}_{}", if copied { "copy" } else { "arena" }), base, name::SURFACE_ALIAS);
    }

    /// The 8-bit image a read made of a depth image's stencil plane memory was taken out: its bytes go to the depth image's
    /// stencil plane (one byte a texel on both sides).
    pub(in crate::gpu::native_frame::images) fn stand_stencil_plane(&mut self, io: &mut Io<'_>, old: Entry, depth_base: u64, stencil_base: u64) {
        let new = self.active.surfaces.get(&depth_base).map(Img::of);
        let copied = match new {
            Some(n) => {
                let o = Img::of(&old);
                self.copy_plane(io, o, plane(o.format, false), n, plane(n.format, true))
            }
            None => false,
        };
        self.bury(old);
        self.contents.grown += 1;
        self.stand_note(&format!("stencil_plane_{}", if copied { "copy" } else { "arena" }), stencil_base, name::SURFACE_ALIAS);
    }

    /// A reader of a surface made as another description: an image of the reader's own description at the same base, kept
    /// for the frame (by what it describes), filled from the surface's plane through a buffer where the texel sizes allow
    /// (again whenever something was written since), else from the arena bytes at the reader's address as a new surface is.
    /// `why`: the refusal it stands in for.
    pub(in crate::gpu::native_frame::images) fn side_texture(&mut self, io: &mut Io<'_>, s: &TextureSpec, why: &'static str) -> Result<Surface, &'static str> {
        let (surface, copied) = self.side_image(io, s, false)?;
        self.stand_note(if copied { "alias_copy" } else { "alias_arena" }, s.t.base, why);
        Ok(surface)
    }

    /// The proof of a strict plane copy's source. `--run-all` (`stand.on`), owner G271: bytes a refused or tainted writer owes
    /// (`read_before_write`: the plane's texels or HTILE, or a level the ledger names) are no refusal; the copy reads the plane as
    /// the image holds it and the read is a taint (`owe_read`, `pre_draw_copy_owed`) once every other check has passed. Strict and live
    /// (`stand.on` and `stand.carry` unset) get the same refusals as before; under live carry (G487) the owed read is a count, not a refusal.
    /// Cost: the checks it already made; one push per owed read.
    pub(in crate::gpu::native_frame::images) fn preflight_side_plane(&self, arena: &dyn Arena, s: &TextureSpec) -> Result<(Img, (vk::ImageAspectFlags, u32)), &'static str> {
        let owner = self.canon(s.t.base);
        let e = self.active.surfaces.get(&owner).ok_or(PLANE_COPY_UNAVAILABLE)?;
        let which = if owner == s.t.base { DsPlane::Depth } else { DsPlane::Stencil };
        if e.samples != 1 {
            return Err(name::IMAGE_MSAA_COPY);
        }
        // G487: the owed-read arm is on under carry too (an owed read is counted, no value is made up).
        let owed_ok = self.stand.on || self.stand.carry;
        let mut owed = false;
        if which == DsPlane::Depth {
            owed |= self.check_sampled_depth_owed(e, s, owed_ok)?;
        } else {
            e.check_texture_plane(which, s, false)?;
        }
        // The copy uses the source aspect's packed format (Vulkan Copy
        // Commands, Depth/Stencil Aspect Copy), over the complete destination.
        let levels = (0, s.levels);
        let layers = (0, s.layers);
        let backing = e.checked_plane(which, e.image, levels, layers)?;
        if which == DsPlane::Depth && e.native_only_depth_read(s, false)
            && ((s.base_level, s.view_levels) != levels || (s.base_layer, s.view_layers) != layers)
        {
            let range = backing.check(which, backing, levels, layers)?;
            owed |= self.held_depth_texels(e, owner, range, levels, layers, owed_ok)?;
        }
        if which == DsPlane::Stencil {
            e.check_stencil_read(arena, e.image, (0, s.levels), (0, s.layers))?;
        } else if e.depth_layout.is_some_and(|d| d.depth.is_some_and(|z| arena.gpu_written(z.range()))) {
            return Err(name::IMAGE_PLANE_BUFFER_WRITE);
        }
        match self.contents.ledger.unproven_of(owner, s.t.base, 0, s.levels - 1, (0, s.layers), e.holes_for_plane(which, (0, s.layers)), e.incomplete) {
            Some((hole::READ_BEFORE_WRITE, _)) if owed_ok => owed = true,
            Some((why, _)) => return Err(why),
            None => {}
        }
        let src_plane = plane(e.format, which == DsPlane::Stencil);
        if src_plane.1 == 0 || src_plane.1 != plane(s.format, false).1 {
            return Err(PLANE_COPY_UNAVAILABLE);
        }
        if owed {
            self.owe_read("pre_draw_copy_owed", s.t.base);
        }
        Ok((Img::of(e), src_plane))
    }

    /// The image `side_texture` hands out and whether it holds a copy of the surface's plane (else the arena's bytes), with no note.
    fn side_image(&mut self, io: &mut Io<'_>, s: &TextureSpec, strict: bool) -> Result<(Surface, bool), &'static str> {
        self.side_image_from(io, s, strict, None, Snap::default())
    }

    fn side_image_from(&mut self, io: &mut Io<'_>, s: &TextureSpec, strict: bool, color: Option<Img>, snap: Snap) -> Result<(Surface, bool), &'static str> {
        if s.samples > 1 {
            return Err(name::IMAGE_MSAA_COPY);
        }
        let t = &s.t;
        let image_base = self.canon(t.base);
        let strict_source = match color {
            Some(src) => Some((src, plane(src.format, false))),
            None => strict.then(|| self.preflight_side_plane(io.arena, s)).transpose()?,
        };
        let key = SideKey {
            base: t.base, format: s.format.as_raw(), width: t.width, height: t.height, levels: s.levels,
            layers: s.layers, volume: s.dim == Dim::D3, depth: s.depth, cube: matches!(s.dim, Dim::Cube | Dim::CubeArray),
            snapshot_queue: color.map(|_| self.contents.ledger.slot),
            proven_source: strict_source.map(|s| s.0.image), plane_swizzle: strict_source.map(|_| t.sw_mode),
        };
        let epoch = self.stand.epoch;
        let src = strict_source.or_else(|| self.active.surfaces.get(&image_base).map(|e| (Img::of(e), plane(e.format, image_base != t.base))));
        if src.is_some_and(|(image, _)| image.samples > 1) {
            // This path copies a rectangular plane through a buffer. Neither Vulkan buffer-copy
            // command accepts multisampled images, and a partial plane has no replacement history.
            return Err(name::IMAGE_MSAA_COPY);
        }
        if !self.stand.side.contains_key(&key) {
            let plan = Plan {
                base: t.base,
                format: s.format,
                width: t.width,
                height: t.height,
                levels: s.levels,
                layers: s.layers,
                sw_mode: t.sw_mode,
                cube: key.cube,
                volume: key.volume,
                depth: s.depth,
                made: Made::Texture,
                layout: s.layout.clone(),
                slice_extent: slice_extent(&s.layout, &s.desc),
                start_hole: None,
                stencil_hole: false,
                depth_layout: None,
                stencil_plane: None,
                view: None,
                dcc_saved: false,
                dcc_clear: None,
                // The checked copy supplies every subresource of this image.
                skip_layers: if strict { s.layers } else { 0 },
                samples: s.samples,
                locations: false,
            };
            let (entry, _, names, _) = if color.is_some() {
                let mut private = Io { arena: &SnapshotStorage, rec: &mut *io.rec, holes: &mut *io.holes };
                self.build(&mut private, &plan, false)?
            } else {
                self.build(io, &plan, false)?
            };
            if color.is_some() && (!names.is_empty() || entry.sparse.is_some() || entry.dense.is_some() || !entry.device_value.is_empty()) {
                self.bury(entry);
                return Err("compare_snapshot_backing_unproven");
            }
            for n in names {
                self.push_stand_note(n, t.base);
            }
            self.stand.side.insert(key, Side { entry, epoch: u64::MAX, copied: false });
        }
        let dst = self.stand.side.get(&key).map(|sd| (Img::of(&sd.entry), sd.epoch));
        let Some((dst, at)) = dst else { return Err(name::IMAGE_CREATE) };
        if color.is_some() || at != epoch {
            let copied = match src {
                Some(_) if snap.convert => self.convert_plane(io, image_base, &key, s),
                Some((o, p)) => self.copy_plane(io, o, p, dst, plane(dst.format, false)),
                None => false,
            };
            if let Some(sd) = self.stand.side.get_mut(&key) {
                sd.epoch = epoch;
                sd.copied = copied;
            }
        }
        let copied = self.stand.side.get(&key).is_some_and(|sd| sd.copied);
        let ty = match s.dim {
            Dim::D2 | Dim::D2Msaa => vk::ImageViewType::TYPE_2D,
            Dim::D2MsaaArray => vk::ImageViewType::TYPE_2D_ARRAY,
            Dim::D2Array => vk::ImageViewType::TYPE_2D_ARRAY,
            Dim::Cube => vk::ImageViewType::CUBE,
            Dim::CubeArray => vk::ImageViewType::CUBE_ARRAY,
            Dim::D3 => vk::ImageViewType::TYPE_3D,
        };
        let Some(sd) = self.stand.side.get_mut(&key) else { return Err(name::IMAGE_CREATE) };
        let aspect = sd.entry.aspect;
        let vk_key = ViewKey {
            ty: ty.as_raw(),
            format: s.format.as_raw(),
            aspect: aspect.as_raw(),
            comps: [s.swizzle.r.as_raw(), s.swizzle.g.as_raw(), s.swizzle.b.as_raw(), s.swizzle.a.as_raw()],
            levels: (s.base_level, s.view_levels),
            layers: (s.base_layer, s.view_layers),
            min_lod: snap.min_lod, slices: (0, 0),
            purpose: Purpose::Sampled,
        };
        let view = Self::view_in(&mut sd.entry, t.base, vk_key)?;
        let image = sd.entry.image;
        let extent = vk::Extent3D { width: (t.width >> s.base_level).max(1), height: (t.height >> s.base_level).max(1), depth: s.depth };
        Ok((Surface { base: t.base, image, view, format: s.format, extent, aspect, image_aspect: aspect }, copied))
    }

    /// The owning image is leaving the store. Retire its snapshots on the same lifetime rules.
    pub(in crate::gpu::native_frame::images) fn retire_snapshots(&mut self, owner: vk::Image) {
        let keys: Vec<_> = self.stand.side.keys()
            .filter(|k| k.snapshot_queue.is_some() && k.proven_source == Some(owner)).copied().collect();
        for key in keys {
            if let Some(copy) = self.stand.side.remove(&key) {
                self.bury(copy.entry);
            }
        }
    }

    /// A new frame: the images readers were given are of the last frame's memory; they are retired with the other images the
    /// recorder still knows.
    pub(in crate::gpu::native_frame::images) fn stand_begin_frame(&mut self) {
        let side: Vec<Side> = self.stand.side.drain().map(|(_, sd)| sd).collect();
        for sd in side {
            self.bury(sd.entry);
        }
        self.stand.notes.clear();
        self.stand.owed.borrow_mut().clear();
        self.stand.carry_unfilled.clear();
    }
}

/// The compose of retaken keys (`dcckeys::Compose`: the rectangles of the tiles whose keys are clear codes, and the tiles of comp to single with the block
/// corner each takes its colour from) cut down to the cells `cells` (level, layer): the tiles of any other cell are left out, so composing it over an image
/// writes only the cells a carry upload just filled and never a cell that already held texels. The tile size and the sample count are the keys' own. Pure; cost:
/// one pass over the rectangles.
pub(in crate::gpu::native_frame::images) fn carry_filter_compose(c: &Compose, cells: &[(u32, u32)]) -> Compose {
    let keep = |level: u32, layer: u32| cells.contains(&(level, layer));
    let clears = c.clears.iter()
        .map(|(value, rects)| (*value, rects.iter().copied().filter(|r| keep(r.level, r.layer)).collect::<Vec<_>>()))
        .filter(|(_, rects)| !rects.is_empty())
        .collect();
    let (mut singles, mut origins) = (Vec::new(), Vec::new());
    for (rect, origin) in c.singles.iter().zip(&c.origins) {
        if keep(rect.level, rect.layer) {
            singles.push(*rect);
            origins.push(*origin);
        }
    }
    Compose { clears, singles, origins, tile: c.tile, samples: c.samples }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_snapshot_sparse_needs_complete_current_binds() {
        use ash::vk::Handle;
        use sparse::{FormatSparse, Residency, bindcheck, make::SparseRecord, units};
        let words = [0x10000, 0xc0700000, 0x0005c00b, 0x90900204, 0, 0x00700000, 0, 0];
        let spec = texture_spec(&words).ok().unwrap();
        let base = spec.t.base;
        let layout = spec.layout.as_ref().ok().unwrap();
        assert_eq!((spec.t.width, spec.t.height, spec.t.sw_mode, layout.slice_size), (48, 24, 9, 65536));
        let image = vk::Image::from_raw(77);
        let mut fs = FormatSparse {
            granularity: [256, 128, 1], flags: vk::SparseImageFormatFlags::empty(),
            first_tail_lod: 0, tail_size: 65536, tail_offset: 0, tail_stride: 65536,
        };
        for tail in [true, false] {
            if !tail { fs.first_tail_lod = 1; fs.tail_size = 0; }
            let extra = units::Aspects::default();
            let parts = units::units_of_planes(layout, base, 1, 1, &[], &fs, None, None).unwrap();
            let mut rec = SparseRecord {
                image, fs, block_bytes: 65536, memory_type_bits: 1, levels: 1, layers: 1,
                compressed: false, block_mode: units::block_mode(layout, &fs),
                geom: bindcheck::levels_of_image([48, 24, 1], 1, false),
                extra, stencil: None, mask: units::LevelMask::of(&parts, 1, 1, &fs), units: parts, view: None,
            };
            assert_eq!(snapshot_units(&rec, image, layout, base), Ok(()));
            assert_eq!(snapshot_units(&rec, vk::Image::from_raw(78), layout, base), Err("sparse_owner"));
            // The level mask alone remains true even with an unbound or missing part.
            rec.units[0].1 = Residency::NonResident;
            assert_eq!(snapshot_units(&rec, image, layout, base), Err("sparse_nonresident"));
            rec.units[0].1 = Residency::Resident;
            let duplicate = rec.units[0];
            rec.units.push(duplicate);
            assert_eq!(snapshot_units(&rec, image, layout, base), Err("sparse_bind"));
            rec.units.clear();
            assert_eq!(snapshot_units(&rec, image, layout, base), Err("sparse_nonresident"));
        }
    }

    #[test]
    fn compare_snapshot_private_storage_has_no_guest_mapping_or_data() {
        let range = GuestRange { base: 65536, len: 65536 };
        assert!(!SnapshotStorage.prt_region(range));
        assert!(SnapshotStorage.non_resident_spans(range).is_empty());
        assert!(SnapshotStorage.locate(range).is_err());
        assert!(SnapshotStorage.read(GuestRange { base: range.base, len: 1 }, &mut [0]).is_err());
    }

    #[test]
    fn compare_snapshot_tracks_one_clipped_overwrite_but_never_a_late_observation() {
        let mut store = NativeImages::new();
        let ledger = &mut store.contents.ledger;
        ledger.track = true;
        let base = 0x20000;
        let k = (base, 0, 0);
        let rect = |x, end| Must::Rect { rect: (x, 0, end, 32), extent: (48, 24) };
        // Compute records a touch first, then the proven launch rectangle.
        ledger.record_command_write(base, 0, 0, (0, 1), Must::Nothing);
        ledger.record_command_write(base, 0, 0, (0, 1), rect(0, 48));
        assert!(ledger.cover_full(&k) && ledger.snapshot_maps.contains_key(&base));
        let rows = ledger.take_rows(base);
        ledger.put_rows(base, rows);
        assert!(ledger.cover_full(&k) && !ledger.snapshot_maps.contains_key(&base));
        ledger.unprove_cell(&k);
        ledger.record_command_write(base, 0, 0, (0, 1), rect(0, 47));
        assert!(!ledger.cover_full(&k) && !ledger.snapshot_maps.contains_key(&base));
        ledger.record_command_write(base, 0, 0, (0, 1), rect(47, 64));
        assert!(ledger.cover_full(&k) && !ledger.snapshot_maps.contains_key(&base));
        ledger.unprove_cell(&k);
        ledger.initialize_cell(k);
        ledger.record_command_write(base, 0, 0, (0, 1), Must::Nothing);
        assert!(ledger.recorded.contains(&k) && ledger.cover_full(&k));
        assert!(!ledger.snapshot_maps.contains_key(&base));
    }

    #[test]
    fn compare_snapshot_rechecks_dense_residency_and_cover_after_restart() {
        use crate::gpu::native_frame::issue::seam::fakes::OneRun;
        use std::sync::Arc;
        let spec = texture_spec(&[0x10000, 0xc0700000, 0x0005c00b, 0x90900204, 0, 0x00700000, 0, 0]).unwrap();
        let base = spec.t.base;
        let layout = spec.layout.as_ref().unwrap();
        let len = layout.slice_size;
        let r = GuestRange { base, len };
        let mut arena = OneRun { base, bytes: vec![0; len as usize], save_holes: vec![] };
        let mut e = alias::tests::entry(base, layout.clone(), 1, 1, Made::Color);
        e.format = spec.format;
        e.width = spec.t.width;
        e.height = spec.t.height;
        e.dense = Some(sparse::dense::Dense {
            fallback: "test", base, slice: len, layers: 1, lo: 0, hi: len, view: None,
            mips: 0..1, spans: Vec::new(), depth_runs: None,
        });
        let mut store = NativeImages::new();
        let pending = Arc::new(sparse::host::PendingMaps::default());
        store.sparse.pending = Some(pending.clone());
        let mut feed = sparse::feed::Feed::new();
        feed.register_dense(base, crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire));
        store.sparse.lane = Some(Arc::new(sparse::feed::SparseLane::from_feed(feed)));
        assert_eq!(store.snapshot_prt(&arena, &e, &spec, r), Err("prt_cover"));
        store.contents.ledger.record_levels(base, 0, 0, (0, 1));
        assert_eq!(store.snapshot_prt(&arena, &e, &spec, r), Ok(()));
        store.contents.ledger.track = true;
        assert_eq!(store.snapshot_prt(&arena, &e, &spec, r), Err("prt_write_map_unknown"));
        let rect = |width| Must::Rect { rect: (0, 0, width, 32), extent: (48, 24) };
        store.contents.ledger.record_command_write(base, 0, 0, (0, 1), rect(47));
        assert_eq!(store.snapshot_prt(&arena, &e, &spec, r), Err("prt_write_map_unknown"));
        store.contents.ledger.record_command_write(base, 0, 0, (0, 1), rect(64));
        assert_eq!(store.snapshot_prt(&arena, &e, &spec, r), Ok(()));
        store.contents.ledger.snapshot_maps.insert(base, u64::MAX);
        store.contents.ledger.record_command_write(base, 0, 0, (0, 1), rect(47));
        assert_eq!(store.snapshot_prt(&arena, &e, &spec, r), Err("prt_write_remapped"));
        store.contents.ledger.record_levels(base, 0, 0, (0, 1));
        pending.push(vec![sparse::MapEvent { map_gen: 1, start: base, end: base + len }], vec![]);
        assert_eq!(store.snapshot_prt(&arena, &e, &spec, r), Err("prt_remap"));
        let _ = pending.take();
        e.dense.as_mut().unwrap().spans.push((base, base + 1));
        assert_eq!(store.snapshot_prt(&arena, &e, &spec, r), Err("prt_backing"));
        e.dense.as_mut().unwrap().spans.clear();
        store.aliases.overlap.insert(base, vec![base + 1]);
        assert_eq!(store.snapshot_prt(&arena, &e, &spec, r), Err("prt_alias"));
        store.aliases.overlap.clear();
        arena.save_holes.push((r, "hole".into()));
        assert_eq!(store.snapshot_prt(&arena, &e, &spec, r), Err("prt_hole_or_unordered"));
        arena.save_holes.clear();
        assert_eq!(store.snapshot_prt(&arena, &e, &spec, r), Ok(()));
        arena.bytes.pop();
        assert_eq!(store.snapshot_prt(&arena, &e, &spec, r), Err("prt_unmapped"));
    }

    #[test]
    fn a_plane_copy_needs_equal_texel_sizes() {
        assert_eq!(plane(vk::Format::R32_SFLOAT, false).1, plane(vk::Format::D32_SFLOAT_S8_UINT, false).1);
        assert_eq!(plane(vk::Format::R8_UINT, false).1, plane(vk::Format::D32_SFLOAT_S8_UINT, true).1);
        assert_eq!(plane(vk::Format::BC7_UNORM_BLOCK, false).1, 0);
    }

    // ---- G487 carry (unit IM). Not run in the lane (G484); the merge runs the filter `carry`. ----

    /// A store with one 48x24 colour texture held at `base` (one level, one layer, no level uploaded at creation, so level 0 is never written),
    /// carry on, and an arena holding its bytes.
    fn carry_fixture() -> (NativeImages, crate::gpu::native_frame::issue::seam::fakes::OneRun, u64) {
        use crate::gpu::native_frame::issue::seam::fakes::OneRun;
        let spec = texture_spec(&[0x10000, 0xc0700000, 0x0005c00b, 0x90900204, 0, 0x00700000, 0, 0]).unwrap();
        let base = spec.t.base;
        let layout = spec.layout.as_ref().unwrap();
        let len = layout.slice_size;
        let mut e = alias::tests::entry(base, layout.clone(), 1, 1, Made::Texture);
        // The creating T# viewed no level: nothing was uploaded.
        e.filled = (1, 0);
        let mut store = NativeImages::new();
        store.active.surfaces.insert(base, e);
        store.stand.carry = true;
        (store, OneRun { base, bytes: vec![0; len as usize], save_holes: vec![] }, base)
    }

    #[test]
    fn carry_is_off_by_default_and_set_carry_turns_it_on() {
        use crate::gpu::native_frame::issue::seam::ImageStore as _;
        let mut store = NativeImages::new();
        assert!(!store.stand.carry && !store.stand.on);
        store.set_carry(true);
        assert!(store.stand.carry && !store.stand.on, "carry never turns a stand-in on");
        store.set_carry(false);
        assert!(!store.stand.carry);
    }

    /// An unfilled view: strict refuses it, carry accepts it and keeps its base for the bind's upload with no stand-in note (no hole pattern),
    /// `--run-all` keeps today's hole pattern whatever carry says.
    #[test]
    fn carry_unfilled_view_is_kept_for_the_upload_and_strict_refuses() {
        let mut strict = NativeImages::new();
        assert_eq!(strict.unfilled_view_or_taint(0x20000, name::TEXTURE_VIEW_UNFILLED), Err(name::TEXTURE_VIEW_UNFILLED));
        assert!(strict.stand.notes.is_empty() && strict.stand.carry_unfilled.is_empty());
        let mut carry = NativeImages::new();
        carry.stand.carry = true;
        assert_eq!(carry.unfilled_view_or_taint(0x20000, name::TEXTURE_VIEW_UNFILLED), Ok(()));
        assert_eq!(carry.unfilled_view_or_taint(0x20000, name::TEXTURE_VIEW_UNFILLED), Ok(()));
        assert_eq!(carry.stand.carry_unfilled, vec![(0x20000, name::TEXTURE_VIEW_UNFILLED)], "kept once");
        assert!(carry.stand.notes.is_empty(), "no stand-in under carry");
        carry.stand_begin_frame();
        assert!(carry.stand.carry_unfilled.is_empty(), "a new frame drops what a bind that failed left");
        let mut run_all = NativeImages::new();
        run_all.stand.on = true;
        run_all.stand.carry = true;
        assert_eq!(run_all.unfilled_view_or_taint(0x20000, name::TEXTURE_VIEW_UNFILLED), Ok(()));
        assert!(run_all.stand.carry_unfilled.is_empty());
        assert_eq!(run_all.stand.notes.first().map(|n| n.0.as_str()), Some("stand_in:view_unfilled_pattern"));
    }

    /// The cells the upload takes: a level nothing wrote, and a level whose writer was refused (a skipped writer over its bytes is counted as
    /// owed, not a reason to keep the cell). Not taken: a covered cell, a cell a command that ran touched, a level an earlier frame wrote.
    #[test]
    fn carry_contents_plan_takes_never_written_and_owed_cells() {
        let (mut store, arena, base) = carry_fixture();
        let plan = store.carry_plan(&arena, base, 0, 0, (0, 1)).unwrap();
        assert_eq!((plan.cells.as_slice(), plan.owed, plan.blocked), (&[(0, 0)][..], false, None), "a never-written level is taken");
        // A refused writer owes the bytes: its home is unknown. The cell is still taken, and the plan says the read is owed.
        let len = arena.bytes.len() as u64;
        store.contents.written_levels.insert(base, 1);
        store.contents.ledger.refused.insert((base, 0, 0));
        store.contents.ledger.homes.put(base, base + len, ledger::Home::Unknown(hole::READ_BEFORE_WRITE), 1);
        let plan = store.carry_plan(&arena, base, 0, 0, (0, 1)).unwrap();
        assert_eq!((plan.cells.as_slice(), plan.owed, plan.blocked), (&[(0, 0)][..], true, None), "a skipped writer's bytes are the game's own");
        // A level an earlier frame wrote and nothing refused this frame holds that frame's texels.
        store.contents.ledger.refused.clear();
        assert!(store.carry_plan(&arena, base, 0, 0, (0, 1)).unwrap().cells.is_empty());
        store.contents.written_levels.clear();
        // A cell a command that ran touched keeps its texels, whole or partial.
        store.contents.ledger.recorded.insert((base, 0, 0));
        assert!(store.carry_plan(&arena, base, 0, 0, (0, 1)).unwrap().cells.is_empty());
        store.contents.ledger.recorded.clear();
        // A cell a full cover proves needs nothing, and a second call after the upload finds nothing to do (the refill proves each cell).
        store.contents.ledger.initialize_cell((base, 0, 0));
        assert!(store.carry_plan(&arena, base, 0, 0, (0, 1)).unwrap().cells.is_empty());
    }

    /// A cell whose memory is a save's hole has nothing to give: named, not taken. Kinds with no upload route are named too.
    #[test]
    fn carry_contents_plan_names_what_it_cannot_give() {
        let (store, mut arena, base) = carry_fixture();
        let len = arena.bytes.len() as u64;
        arena.save_holes.push((GuestRange { base, len }, "hole".into()));
        let plan = store.carry_plan(&arena, base, 0, 0, (0, 1)).unwrap();
        assert!(plan.cells.is_empty());
        assert_eq!(plan.blocked, Some(CARRY_NO_MEMORY));
        arena.save_holes.clear();
        // No image held: the first read makes it from memory, nothing to do here.
        assert_eq!(store.carry_plan(&arena, base + 0x100000, 0, 0, (0, 1)), Ok(CarryPlan::default()));
    }

    /// The three kinds that had no route are planned now (owner G487, unit N3): an incomplete image takes the cells no recorded writer covered and says so, a
    /// compressed image is planned and says so (its route takes the keys or the data bytes as plain texels), a depth image is planned like a colour one (its
    /// depth plane goes through the refill). A cell a command that ran touched stays the image's in every kind.
    #[test]
    fn carry_contents_plan_serves_incomplete_compressed_and_depth_images() {
        let (mut store, arena, base) = carry_fixture();
        // Incomplete: the cell no recorded writer covered is taken and the plan says the image is incomplete.
        store.active.surfaces.get_mut(&base).unwrap().incomplete = true;
        let plan = store.carry_plan(&arena, base, 0, 0, (0, 1)).unwrap();
        assert_eq!((plan.cells.as_slice(), plan.incomplete, plan.compressed, plan.blocked), (&[(0, 0)][..], true, false, None));
        // A cell a command that ran touched keeps its texels in an incomplete image too.
        store.contents.ledger.recorded.insert((base, 0, 0));
        assert!(store.carry_plan(&arena, base, 0, 0, (0, 1)).unwrap().cells.is_empty());
        store.contents.ledger.recorded.clear();
        store.active.surfaces.get_mut(&base).unwrap().incomplete = false;
        // Compressed (either flag of `Entry::compressed`): planned, and the plan says it.
        for flag in 0..2 {
            let e = store.active.surfaces.get_mut(&base).unwrap();
            (e.metadata, e.dcc) = (flag == 0, flag == 1);
            let plan = store.carry_plan(&arena, base, 0, 0, (0, 1)).unwrap();
            assert_eq!((plan.cells.as_slice(), plan.compressed, plan.incomplete, plan.blocked), (&[(0, 0)][..], true, false, None), "flag {flag}");
        }
        let e = store.active.surfaces.get_mut(&base).unwrap();
        (e.metadata, e.dcc) = (false, false);
        // Depth: the plane's cell is planned like a colour cell.
        store.active.surfaces.get_mut(&base).unwrap().aspect = vk::ImageAspectFlags::DEPTH;
        let plan = store.carry_plan(&arena, base, 0, 0, (0, 1)).unwrap();
        assert_eq!((plan.cells.as_slice(), plan.compressed, plan.blocked), (&[(0, 0)][..], false, None));
        store.active.surfaces.get_mut(&base).unwrap().aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        assert_eq!(store.carry_plan(&arena, base, 0, 0, (0, 1)).unwrap().cells, vec![(0, 0)]);
        // A depth cell a command that ran touched, and one a cover proves, are not taken.
        store.contents.ledger.recorded.insert((base, 0, 0));
        assert!(store.carry_plan(&arena, base, 0, 0, (0, 1)).unwrap().cells.is_empty());
    }

    /// The compressed image stands as plain texels for one call and its flags come back exactly as they were, whatever the call answers.
    #[test]
    fn carry_as_plain_puts_the_compression_flags_back() {
        let (mut store, _arena, base) = carry_fixture();
        for (metadata, dcc) in [(true, false), (false, true), (true, true), (false, false)] {
            let e = store.active.surfaces.get_mut(&base).unwrap();
            (e.metadata, e.dcc) = (metadata, dcc);
            let seen = store.carry_as_plain(base, |images| {
                let e = &images.active.surfaces[&base];
                (e.compressed(), e.metadata, e.dcc)
            });
            assert_eq!(seen, (false, false, false), "plain inside the call");
            let e = &store.active.surfaces[&base];
            assert_eq!((e.metadata, e.dcc, e.compressed()), (metadata, dcc, metadata || dcc), "flags back after it");
        }
        // No image at the base: the call just runs.
        assert_eq!(store.carry_as_plain(base + 0x100000, |_| 7), 7);
    }

    /// The hook of `carry_plan` and `carry_stencil_plan` (unit N2b): a range is resolved only for the command whose `carry_two_homes` wrote the other home
    /// back over it whole, under live carry. Nothing is resolved before, after another command, with carry off or with the run-all stand-ins on.
    #[test]
    fn carry_home_resolved_is_true_only_for_a_range_this_command_wrote_back() {
        let (mut store, _arena, base) = carry_fixture();
        assert!(!store.carry_home_resolved(base, base, base + 64), "nothing written back yet");
        let stamp = store.carry_stamp();
        store.stand.carry_specs.note_synced(base, base + 128, stamp, true);
        assert!(store.carry_home_resolved(base, base, base + 64));
        assert!(store.carry_home_resolved(base, base, base + 128));
        assert!(!store.carry_home_resolved(base, base, base + 256), "a range the write-back did not cover whole");
        assert!(!store.carry_home_resolved(base, base + 64, base + 192));
        // A refused write-back is remembered too (the memory is taken as it is); `recorded` tells them apart.
        store.stand.carry_specs.note_synced(base + 0x1000, base + 0x1100, stamp, false);
        assert!(store.carry_home_resolved(base, base + 0x1000, base + 0x1100));
        assert!(store.stand.carry_specs.recorded(base, base + 128, stamp) && !store.stand.carry_specs.recorded(base + 0x1000, base + 0x1100, stamp));
        store.stand.carry = false;
        assert!(!store.carry_home_resolved(base, base, base + 64), "carry off");
        store.stand.carry = true;
        store.stand.on = true;
        assert!(!store.carry_home_resolved(base, base, base + 64), "run-all stand-ins are not carry");
        store.stand.on = false;
        // Another command: the ranges of the earlier one are dropped when the new one notes its own.
        let next = (stamp.0, stamp.1 + 1);
        store.stand.carry_specs.note_synced(base + 0x2000, base + 0x2100, next, true);
        assert!(!store.carry_home_resolved(base, base, base + 64), "this store's command is still the earlier one");
        assert!(!store.stand.carry_specs.resolved(base, base + 64, stamp), "the earlier command's ranges are gone");
        assert!(store.stand.carry_specs.resolved(base + 0x2000, base + 0x2100, next));
        // The DCC spec map reads as before through the same field.
        assert!(store.stand.carry_specs.is_empty());
    }

    /// Another image holding newer bytes over `base`'s cell, and the hook: `carry_plan` blocks the cell `image_two_homes` and lists its window (`homes`);
    /// once a write-back of the window is remembered the cell is planned from the memory. Carry off leaves the cell blocked whatever was remembered.
    #[test]
    fn carry_plan_lists_the_blocked_two_homes_window_and_takes_the_cell_once_it_is_resolved() {
        let (mut store, arena, base) = carry_fixture();
        let other = two_homes_holder(&mut store, base);
        let plan = store.carry_plan(&arena, base, 0, 0, (0, 1)).unwrap();
        assert!(plan.cells.is_empty(), "the cell is blocked ({other:#x})");
        assert_eq!((plan.blocked, plan.homes.len()), (Some(name::IMAGE_TWO_HOMES), 1), "named, and the window is listed");
        let (a, b) = plan.homes[0];
        assert!(a >= base && a < b);
        // The window is written back: the cell is taken, nothing is blocked or listed.
        let stamp = store.carry_stamp();
        store.stand.carry_specs.note_synced(a, b, stamp, true);
        let plan = store.carry_plan(&arena, base, 0, 0, (0, 1)).unwrap();
        assert_eq!((plan.cells.as_slice(), plan.blocked, plan.homes.len()), (&[(0, 0)][..], None, 0));
        // Must change nothing: carry off blocks it again (the hook says no), and a write-back of another command does not resolve it.
        store.stand.carry = false;
        assert_eq!(store.carry_plan(&arena, base, 0, 0, (0, 1)).unwrap().blocked, Some(name::IMAGE_TWO_HOMES));
        store.stand.carry = true;
        store.stand.carry_specs.note_synced(a, b, (stamp.0, stamp.1 + 1), true);
        assert_eq!(store.carry_plan(&arena, base, 0, 0, (0, 1)).unwrap().blocked, Some(name::IMAGE_TWO_HOMES));
    }

    /// An image the store holds at `base + 0x1000` whose GPU write is the newest of its bytes (`two_homes_at` says yes over them). Returns its base.
    fn two_homes_holder(store: &mut NativeImages, base: u64) -> u64 {
        use ash::vk::Handle;
        let spec = texture_spec(&[0x10000, 0xc0700000, 0x0005c00b, 0x90900204, 0, 0x00700000, 0, 0]).unwrap();
        let layout = spec.layout.as_ref().unwrap().clone();
        let other = base + 0x1000;
        let mut held = alias::tests::entry(other, layout, 1, 1, Made::Texture);
        held.image = vk::Image::from_raw(0x2a2);
        store.contents.ledger.history.fixture_image_write(held.image, other);
        store.surf_insert(other, held);
        other
    }

    /// The stencil plane of a depth image that nothing wrote and another image holds newer bytes of: `carry_resolve_stencil_homes` writes the other home
    /// back (counted `two_homes_owed`), so `carry_stencil_plan` sees the range resolved. A plane that was written, filled or already copied, an image with
    /// no stencil plane and carry off do nothing.
    #[test]
    fn carry_resolve_stencil_homes_writes_the_other_home_back_for_an_unwritten_plane_only() {
        use crate::gpu::native_frame::issue::seam::fakes::{HoleList, NoteRecorder};
        let (mut store, arena, base) = carry_fixture();
        two_homes_holder(&mut store, base);
        let e = store.active.surfaces.get_mut(&base).unwrap();
        e.aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let (lo, len) = (base + 0x1000, 0x1000);
        e.stencil = Some((lo, len));
        let (mut rec, mut holes) = (NoteRecorder::default(), HoleList::default());
        let owed = |store: &NativeImages| store.stand.notes.iter().filter(|(k, _)| k == "stand_in:two_homes_owed").count();
        // Written plane, filled plane, copied plane, carry off: nothing is written back.
        store.contents.stencil_levels.insert(base, 1);
        store.carry_resolve_stencil_homes(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, base);
        store.contents.stencil_levels.clear();
        store.active.surfaces.get_mut(&base).unwrap().stencil_fill = Some(0);
        store.carry_resolve_stencil_homes(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, base);
        store.active.surfaces.get_mut(&base).unwrap().stencil_fill = None;
        store.active.surfaces.get_mut(&base).unwrap().stencil_served = Some(9);
        store.carry_resolve_stencil_homes(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, base);
        store.active.surfaces.get_mut(&base).unwrap().stencil_served = None;
        store.stand.carry = false;
        store.carry_resolve_stencil_homes(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, base);
        store.stand.carry = true;
        assert_eq!(owed(&store), 0);
        assert!(!store.carry_home_resolved(base, lo, lo + len));
        // An unwritten plane over another image's newer bytes: written back once, resolved.
        store.carry_resolve_stencil_homes(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, base);
        assert_eq!(owed(&store), 1);
        assert!(store.carry_home_resolved(base, lo, lo + len));
        // Resolved: a second call does not write it back again.
        store.carry_resolve_stencil_homes(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, base);
        assert_eq!(owed(&store), 1);
        // An image with no stencil plane does nothing.
        store.active.surfaces.get_mut(&base).unwrap().stencil = None;
        store.carry_resolve_stencil_homes(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, base);
        assert_eq!(owed(&store), 1);
    }

    /// A DCC spec is kept per base under carry only, one entry for a T# that did not change, replaced when its words change; a plain T# keeps nothing.
    #[test]
    fn carry_keeps_one_dcc_spec_per_base() {
        let words = [0x10000, 0xc0700000, 0x0005c00b, 0x90900204, 0, 0x00700000, 0, 0];
        let mut plain = texture_spec(&words).unwrap();
        assert!(!plain.dcc, "the fixture T# has no compression bit");
        let mut store = NativeImages::new();
        store.stand.carry = true;
        // `spec_face` of a T# without DCC keeps nothing; the same words with the DCC flag of the spec are kept once.
        let face = store.spec_face(&words, ImageUses::default(), false).unwrap();
        assert!(!face.dcc && store.stand.carry_specs.is_empty());
        plain.dcc = true;
        let base = plain.t.base;
        store.carry_note_spec(&plain);
        store.carry_note_spec(&plain);
        assert_eq!(store.stand.carry_specs.len(), 1);
        assert_eq!(store.stand.carry_specs[&base].t.raw, plain.t.raw);
        // Other words at the same base replace the entry; another base adds one.
        let mut changed = plain.clone();
        changed.t.raw[3] ^= 1;
        store.carry_note_spec(&changed);
        assert_eq!((store.stand.carry_specs.len(), store.stand.carry_specs[&base].t.raw), (1, changed.t.raw));
        let mut other = plain.clone();
        other.t.base += 0x100000;
        store.carry_note_spec(&other);
        assert_eq!(store.stand.carry_specs.len(), 2);
    }

    /// Strict and `--run-all` keep no spec at all (`spec_face` keeps one only under carry and never with the stand-ins on).
    #[test]
    fn carry_spec_is_kept_only_under_carry() {
        // A DCC T#: the fixture words with the compression bit and a metadata address word (RDNA2 ISA Table 45, word 6 bit 21).
        let words = [0x10000, 0xc0700000, 0x0005c00b, 0x90900204, 0, 0x00700000, 1 << 21, 0x10];
        for (carry, on) in [(false, false), (false, true), (true, true)] {
            let mut store = NativeImages::new();
            store.stand.carry = carry;
            store.stand.on = on;
            let _ = store.spec_face(&words, ImageUses::default(), false);
            assert!(store.stand.carry_specs.is_empty(), "carry={carry} on={on}");
        }
    }

    /// The compose of retaken keys is cut to the planned cells: the tiles of every other cell are left out, the tile size and sample count are kept.
    #[test]
    fn carry_filter_compose_keeps_only_the_planned_cells() {
        use crate::gpu::native_frame::images::refill::dcckeymap::Rect;
        let rect = |level, layer, x| Rect { level, layer, x, y: 0, w: 8, h: 8 };
        let c = Compose {
            clears: vec![
                (vk::ClearColorValue { float32: [0.0; 4] }, vec![rect(0, 0, 0), rect(1, 0, 0), rect(1, 1, 8)]),
                (vk::ClearColorValue { float32: [1.0; 4] }, vec![rect(0, 0, 8)]),
            ],
            singles: vec![rect(0, 0, 16), rect(1, 0, 16), rect(2, 1, 16)],
            origins: vec![(16, 0), (16, 8), (24, 8)],
            tile: (8, 8),
            samples: 1,
        };
        let cut = carry_filter_compose(&c, &[(1, 0), (2, 1)]);
        assert_eq!(cut.clears.len(), 1, "the clear colour with no tile left is dropped");
        assert_eq!(cut.clears[0].1, vec![rect(1, 0, 0)]);
        assert_eq!(cut.singles, vec![rect(1, 0, 16), rect(2, 1, 16)]);
        assert_eq!(cut.origins, vec![(16, 8), (24, 8)], "each single keeps its own block corner");
        assert_eq!((cut.tile, cut.samples), ((8, 8), 1));
        // Every cell planned: nothing is dropped. No cell planned: nothing is left.
        let all = carry_filter_compose(&c, &[(0, 0), (1, 0), (1, 1), (2, 1)]);
        assert_eq!((all.clears.len(), all.singles.len(), all.origins.len()), (2, 3, 3));
        let none = carry_filter_compose(&c, &[]);
        assert!(none.clears.is_empty() && none.singles.is_empty() && none.origins.is_empty());
    }

    /// A depth image with a stencil plane nothing wrote and a stencil base: the plane's base names the depth image, and an image with no stencil plane
    /// gives the upload nothing more to do (the early exits of the stencil route, no recording).
    #[test]
    fn carry_upload_asks_the_stencil_route_only_for_an_unwritten_plane() {
        let (mut store, arena, base) = carry_fixture();
        // Mark the cell as covered so the cell route has nothing to do; the stencil route is the only thing asked.
        store.contents.ledger.initialize_cell((base, 0, 0));
        let mut rec = crate::gpu::native_frame::issue::seam::fakes::NoteRecorder::default();
        let mut holes = crate::gpu::native_frame::issue::seam::fakes::HoleList::default();
        {
            let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
            // No stencil plane: nothing is done, and a stencil base that is no image's is no image.
            assert_eq!(store.carry_upload(&mut io, base, 0, 0, (0, 1)), Ok(()));
            assert_eq!(store.carry_stencil_plane(&mut io, base), Ok(()));
            assert_eq!(store.carry_stencil_plane(&mut io, base + 0x100000), Ok(()));
            // A plane a clear of the aspect filled, or a copy already served, is not given again.
            let e = store.active.surfaces.get_mut(&base).unwrap();
            e.aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
            e.stencil = Some((base + 0x40000, 0x10000));
            e.stencil_fill = Some(0);
            assert_eq!(store.carry_stencil_plane(&mut io, base), Ok(()));
            let e = store.active.surfaces.get_mut(&base).unwrap();
            e.stencil_fill = None;
            e.stencil_served = Some(9);
            assert_eq!(store.carry_stencil_plane(&mut io, base), Ok(()));
        }
        assert!(store.stand.notes.is_empty() && store.refills.refill.stale.is_empty(), "nothing was owed or noted");
    }
    /// The upload does nothing without carry, and never with `--run-all` (whose stand-ins decide): no cell is owed.
    #[test]
    fn carry_contents_changes_nothing_without_carry() {
        let (mut store, arena, base) = carry_fixture();
        for (on, carry) in [(false, false), (true, false), (true, true)] {
            store.stand.on = on;
            store.stand.carry = carry;
            let mut rec = crate::gpu::native_frame::issue::seam::fakes::NoteRecorder::default();
            let mut holes = crate::gpu::native_frame::issue::seam::fakes::HoleList::default();
            let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
            assert_eq!(store.carry_upload(&mut io, base, 0, 0, (0, 1)), Ok(()), "on={on} carry={carry}");
            assert!(store.refills.refill.stale.is_empty(), "no cell is owed");
        }
    }

    /// The owed-read arm: strict refuses a raw source a skipped writer owes; carry reads it and counts it; every other refusal stands.
    #[test]
    fn carry_owed_raw_source_counts_instead_of_refusing() {
        let (mut store, arena, base) = carry_fixture();
        let range = GuestRange { base, len: 64 };
        store.stand.carry = false;
        assert_eq!(store.owed_raw_source(Err(hole::READ_BEFORE_WRITE), &arena, range), Err(hole::READ_BEFORE_WRITE));
        assert!(store.stand.owed.borrow().is_empty());
        store.stand.carry = true;
        assert_eq!(store.owed_raw_source(Err(hole::READ_BEFORE_WRITE), &arena, range), Ok(()));
        assert_eq!(store.stand.owed.borrow().as_slice(), &[("depth_restore_source_owed", base)]);
        assert_eq!(store.owed_raw_source(Err(name::IMAGE_MSAA_DEPTH), &arena, range), Err(name::IMAGE_MSAA_DEPTH));
        assert_eq!(store.owed_raw_source(Ok(()), &arena, range), Ok(()));
    }

    /// A display with a load hole, and a held image no command wrote: strict refuses the first and has nothing for the second; carry presents both.
    #[test]
    fn carry_presents_a_display_with_a_load_hole() {
        use crate::gpu::native_frame::issue::seam::ImageStore as _;
        use ash::vk::Handle;
        let (mut store, _arena, base) = carry_fixture();
        let surface = Surface {
            base, image: vk::Image::from_raw(77), view: vk::ImageView::from_raw(78), format: vk::Format::R8G8B8A8_UNORM,
            extent: vk::Extent3D { width: 512, height: 512, depth: 1 }, aspect: vk::ImageAspectFlags::COLOR, image_aspect: vk::ImageAspectFlags::COLOR,
        };
        store.active.surfaces.get_mut(&base).unwrap().last = Some(surface);
        let shown = |store: &NativeImages| store.display_source(base).map(|s| s.map(|s| s.base));
        // No command that ran wrote it.
        store.stand.carry = false;
        assert_eq!(shown(&store), Ok(None));
        store.stand.carry = true;
        assert_eq!(shown(&store), Ok(Some(base)), "the held image is presented");
        // A command wrote it, and a refused writer left a hole in it.
        store.contents.ledger.recorded.insert((base, 0, 0));
        store.contents.ledger.refused.insert((base, 0, 0));
        store.stand.carry = false;
        assert!(shown(&store).is_err(), "strict refuses a display with a load hole");
        store.stand.carry = true;
        assert_eq!(shown(&store), Ok(Some(base)), "carry presents it");
    }
}
