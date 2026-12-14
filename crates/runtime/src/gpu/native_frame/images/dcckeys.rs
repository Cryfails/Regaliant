//! Lifetime and write proof for game-issued metadata fills.
//!
//! The fixlive5 key decoder below is kept for reference fixtures only. Native
//! readers use recorded image values and game-issued logical clears.
//!
//! A texture whose T# says `Compression Enable` (RDNA2 ISA Table 45, word 6 bit 21) is read by the PS5 through its metadata: every block's key
//! says whether the block's data bytes are texels, or the block is fast cleared and the data is not read. The saved-frame runs know the memory
//! of the frame start; the live game has no save, and a first read of such a texture with no fill of its metadata proven in this engine was a
//! hole (`texture_dcc`) whose reads were then refused (`image_contents_unproven`). The keys of a texture the game initialised from the CPU
//! (or the memory the game never wrote: zeros) are in the game's own memory, and a read of them when the image is made is what an upload is
//! (the texels are read from the game's memory once; nothing is read per draw).
//!
//! What the keys mean (the sources the tree already cites for fills: Mesa 23.0.0 `si_pipe.h` `DCC_CODE`, `si_clear.c`
//! `vi_get_fast_clear_parameters`, PAL `gfx9MaskRam.h` `Gfx9DccClearColor`; `metaclear.rs`):
//! * every key 0xFF (`DCC_UNCOMPRESSED`): every block is uncompressed; DCC is lossless and keeps the data where it is
//!   (Mesa `ac_set_mutable_tex_desc_fields`: `va + surf_offset`, the metadata at `meta_offset`), so the data bytes are the texels in the T#'s own
//!   layout: the texture is made plain from them (the `texture_dcc_plain` rule);
//! * every key one clear code 0x00, 0x40, 0x80, 0xC0: the image is the code's colour in the T#'s format (the `texture_dcc_clear` rule, the same
//!   helper, `planes::dcc_code_value`);
//! * fixlive5b, keys that differ (`dcckeymap.rs`, addrlib's `HwlComputeDccAddrFromCoord`): the key of every tile of the image is found at its place and
//!   classed. 0xFF tiles keep the data bytes, a clear code's tiles are written as the code's colour, 0x10 (comp to single) tiles take the colour of the
//!   first texel of the 256 byte block they lie in (fixlive5c, every texel size: Mesa radv `radv_meta_clear.c` stores the clear value at the first texel of
//!   every block of addrlib's `Block256_2d`, `dcckeymap::block_dims`), all in the PC way: the plain upload
//!   first, then for 0x10 a gather and doubling of copies through one scratch image, then `vkCmdClearColorImage` of a small patch image and one
//!   `vkCmdCopyImage` of every clear rectangle (`dcccompose.rs`). No per-texel CPU loop: the CPU walks tiles (8x8, 8x4 or 4x4 texels), never texels;
//! * fixlive5c, 0x20 (the colour is in the writer's `CB_COLORn_CLEAR_WORD0/1`): a T# has no clear colour field (RDNA2 ISA Table 45), so the colour
//!   is the registers' the writer set. The engine records them with the writer's format and swap when it applies a register clear to a target
//!   (`ActiveImages::register_clear_words`, by the target's base); the 0x20 tiles of a texture at that base are cleared to the colour those words make
//!   (`register_value`: the target's own `metaclear::dcc_clear`, bit for bit through Vulkan), best evidence named (the fast clear eliminate pass expands such
//!   a block with those registers, `radv_cmd_buffer.c`; no source gives a T# read of an uneliminated block any other value). A texture with no writer
//!   recorded stays `texture_dcc_register_clear_unread`; a writer of another format `texture_dcc_register_writer_format`; the target bind
//!   (`partclear.rs`) is unchanged;
//! * a byte that is no code and not 0xFF (a compressed block): `texture_dcc_block_encoded`. Checked against the local texts of Mesa (`mesa-addrlib`,
//!   `mesa-addrlib-mem`, `mesa-rsrc`, `mesa-registers`, `mesa-sid`, `mesa-shadow`, `r6c`, `r8m`) and PAL (`pal-gfx10`, `pal-gfx9-pm4`): they give the place, size,
//!   clear codes and init values of DCC, and decompress with the hardware's own pass (`radv_decompress_dcc`); no text gives the bits of a compressed block.
//!
//! No CPU read of GPU-written memory: the engine keeps the game's memory as the game's CPU wrote it, never the bytes a GPU command wrote (they are
//! on the device), and keeps images plain (it never writes keys). So the keys are read only when no GPU command wrote, or would have written
//! (a refused or skipped one), any byte of the metadata since boot, and no command of unknown extent ever ran (`MetaWrites`). The arena's own
//! read still refuses a word a pending GPU write covers.
//!
//! Cost: per DCC texture made with no other proof (once, never per draw): one range query, one read of the metadata extent (64x64 RGBA8: one block;
//! 3840x2160 RGBA16F: 0x48000 bytes), one byte scan, then the existing clear or upload. The record: live only, one `RangeSet` insert (merged runs) per
//! GPU write the hooks name (about one per buffer-writing command); a replay run pays one bool test. Printed lines: refusals only, 64 a session at most.

use crate::gpu::native_frame::images::*;
#[cfg(test)]
use crate::gpu::native_frame::images::refill::metastate::MetaState;
use crate::gpu::native_frame::images::refill::dcckeymap::{self, Rect};
use crate::gpu::native_frame::resource::{
    Backing, ClearValue, Content, Coverage, Producer, Region, Resource, ResourceHistory, Store,
    VersionId, WriteDeclaration,
};

/// The reasons this rule leaves a texture's start hole, in the line `NFRAME LIVE dcc keys`.
pub(in crate::gpu::native_frame::images) mod why {
    /// A GPU command wrote (or was booked to write) a byte of the metadata since boot.
    pub const DEVICE_WRITTEN: &str = "texture_dcc_meta_device_written";
    /// A command of unknown extent ran since boot: any byte may have been written.
    pub const WRITER_UNKNOWN: &str = "texture_dcc_meta_writer_unknown";
    /// Blocks in different states that the compose cannot take (fixlive5b composes data, clear codes and single keys; this stays for a layout whose keys cannot be
    /// addressed and are not one byte throughout).
    pub const KEYS_MIXED: &str = "texture_dcc_keys_mixed";
    /// The device does not offer the copies the compose needs for the texture's format (`TRANSFER_SRC` and `TRANSFER_DST`).
    pub const COMPOSE_UNOFFERED: &str = "texture_dcc_keys_compose_unoffered";
    /// A key that is no clear code and not uncompressed: a compressed block, whose encoding no public source gives.
    pub const BLOCK_ENCODED: &str = "texture_dcc_block_encoded";
    /// 0x20 keys whose writer's registers were recorded for another format than the texture's image (the words are packed for the writer's format).
    pub const REGISTER_WRITER_FORMAT: &str = "texture_dcc_register_writer_format";
    /// The backing was exposed to a host CPU writer or the mapping changed.
    pub const FILL_CPU_WRITABLE: &str = "dcc_carried_fill_cpu_writable";
    /// The range under a carried fill is not one mapped direct allocation run (flexible memory, several allocations, unmapped, discontinuous): the memory
    /// manager keeps its CPU-writer fact only for direct allocations (`mem::DmemBlock`).
    pub const FILL_BACKING_UNKNOWN: &str = "dcc_carried_fill_backing_unknown";
    /// A live image asks for metadata from a fill whose carry proof ended.
    pub const FILL_STALE: &str = "dcc_carried_fill_stale";
    /// The fill a clear receipt was taken from is not the one the metadata holds now (`bind_ordered_texture_lifetime`). Under carry (G487) the receipt route is left
    /// and the ordinary bind takes the keys again.
    pub const CLEAR_FILL_CHANGED: &str = "resource_clear_fill_changed";
}

/// G487 carry: the DCC keys taken again, by the proof that ended, since boot (`NativeImages::carry_keys_start`). For the status row.
pub static DCC_KEYS_RETAKEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// G487 carry: binds and reads that went past a stale carried fill (`stale_carried_meta`) since boot. For the status row.
pub static DCC_STALE_PASSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The most `dcc keys retaken` lines a session prints.
const RETAKE_LINE_CAP: u32 = 32;

/// What the engine knows of a carried fill's memory against the title's own CPU code (fixlive5d).
#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame::images) enum Proof {
    /// The direct allocation under the fill has had no CPU-writable map or alias (`mem::direct_backing_current`): the title's CPU code cannot store there
    /// (the PS5 mapping has no CPU write bit), so no event is owed. Re-judged at a flip when the memory manager's map generation moved.
    Protected(crate::mem::DirectBacking),
    /// No proof for carrying this fill past the flip.
    Unproven(&'static str),
}

/// One carried metadata fill: the range, the held-copy table's event number when it was last judged fresh, and its proof.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame::images) struct Carried {
    pub lo: u64,
    pub hi: u64,
    pub stamp: u64,
    pub proof: Proof,
    generation: u64,
    /// A CPU-writable fill's write-watch claim (`mem::cell_watch`): its direct backing and the ledger stamp taken before the backing was looked up.
    /// It carries the fill past a flip only while the watch proves the CPU left the bytes alone since (`carried_watch`). None: no claim, dropped at a flip.
    watch: Option<(crate::mem::DirectBacking, u64)>,
    /// How the claim's stamp was dated (`WriterProof::date_marks_since`): the undated stamp the claim began at, and the take's number when a take answered (the
    /// claim's stamp began as it; a flip renews the stamp later). None: no claim. Only the trace line of a `cpu_marked` drop reads it (`claim_dating_line`).
    dating: Option<(u64, Option<u64>)>,
}

impl Carried {
    fn piece(self, lo: u64, hi: u64) -> Self {
        let cut = |b: crate::mem::DirectBacking| crate::mem::DirectBacking { physical: b.physical + (lo - self.lo), len: hi - lo, ..b };
        let proof = match self.proof {
            Proof::Protected(b) => Proof::Protected(cut(b)),
            other => other,
        };
        Self { lo, hi, proof, watch: self.watch.map(|(b, s)| (cut(b), s)), ..self }
    }

    fn split_backing(self, writers: &dyn WriterProof, watch: Option<u64>) -> Option<Vec<Self>> {
        // A full backing can fail solely because one direct allocation has
        // different exposure records. Each run then needs its own proof.
        let runs = writers.backing_runs(self.lo, self.hi, self.generation)?;
        if !(2..=CARRIED_CAP).contains(&runs.len()) || writers.writable_import_alias(self.lo, self.hi) {
            return None;
        }
        let first = runs[0].backing;
        let mut parts = Vec::with_capacity(runs.len());
        let mut at = self.lo;
        let mut protected = false;
        for run in runs {
            let hi = run.guest.checked_add(run.backing.len)?;
            if run.guest != at || hi <= at || hi > self.hi || hi & 3 != 0
                || run.backing.lifetime != first.lifetime
                || run.backing.physical != first.physical.checked_add(at - self.lo)?
            {
                return None;
            }
            let (proof, claim) = if run.writer_protected {
                protected = true;
                (Proof::Protected(run.backing), None)
            } else {
                (Proof::Unproven(why::FILL_CPU_WRITABLE), watch.map(|s| (run.backing, s)))
            };
            parts.push(Self { lo: at, hi, proof, watch: claim, ..self });
            at = hi;
        }
        if !(at == self.hi && protected && self.generation == writers.generation()) {
            return None;
        }
        // A CPU-writable part takes its claim as a whole fill's does (`meta_carry_note`): the CPU's writes from before the fill dated by one take of
        // its own range, only once the parts are accepted. No date: the part keeps the undated stamp and a mark from before refuses it.
        for part in &mut parts {
            if let Some((backing, since)) = part.watch {
                let date = writers.date_marks_since(part.lo, part.hi, since);
                part.watch = Some((backing, date.unwrap_or(since)));
                part.dating = Some((since, date));
            }
        }
        Some(parts)
    }
}

/// What the memory manager says of the allocations under carried fills (the seam of the tests: a made-up kernel report; `KernelWriters` asks the real one).
pub(in crate::gpu::native_frame::images) trait WriterProof {
    /// `mem::MAP_GEN` now (every map, unmap and protect bumps it).
    fn generation(&self) -> u64;
    /// `mem::direct_backing`: the one direct allocation run under `[lo, hi)`, if there is one.
    fn backing(&self, lo: u64, hi: u64) -> Option<crate::mem::DirectBacking>;
    /// The split direct runs for the same map generation, in guest address order.
    fn backing_runs(&self, _lo: u64, _hi: u64, _generation: u64) -> Option<Vec<crate::mem::BackingRun>> { None }
    /// `mem::direct_backings_current`: for each backing, whether no CPU writer was exposed to it since (one lock for all).
    fn current(&self, backings: &[crate::mem::DirectBacking]) -> Vec<bool>;
    /// Host import views may have independent writable permissions.
    fn writable_import_alias(&self, _lo: u64, _hi: u64) -> bool { false }
    /// Preserve proven subranges when a backing was only partially exposed.
    fn protected_parts(&self, _backing: crate::mem::DirectBacking) -> Vec<(u64, u64)> { Vec::new() }
    /// `mem::cell_watch::stamp` where write watching can answer. None: no watch, a CPU-writable fill keeps no claim.
    fn watch_stamp(&self) -> Option<u64> { None }
    /// Date the CPU's earlier writes over guest `[lo, hi)`: one take of its write marks (they are reset, every other reader of them is told), then the
    /// watch stamp just after that take alone. A page the CPU wrote before the fill (a title's own clear of the allocation) stays marked for good in a
    /// native boot, so without this take a CPU-writable fill is refused at its first flip for a write that came before it (`cell_watch::Refusal::Marked`).
    /// None: the take cannot be made or raced another take, and the caller keeps its undated stamp (the mark then refuses as before).
    fn date_marks(&self, _lo: u64, _hi: u64) -> Option<u64> { None }
    /// `date_marks` for a claim whose undated stamp is `since` (`watch_stamp`, read when the claim began). Another consumer's take over the range
    /// numbered after `since` has already reset a page the CPU wrote at an unknown time, perhaps after the claim's writer; the stamp after this take
    /// would hide it, so then None and the claim keeps `since` (its check sees that reset). The default is `date_marks`, which knows no `since`.
    fn date_marks_since(&self, lo: u64, hi: u64, _since: u64) -> Option<u64> { self.date_marks(lo, hi) }
    /// `mem::cell_watch::unwritten_since`: the CPU left guest `view` (its only view of `backing`) unwritten since `stamp`. No watch refuses.
    fn unwritten_since(&self, _view: (u64, u64), _backing: crate::mem::DirectBacking, _stamp: u64, _map: u64)
        -> Result<(), crate::mem::cell_watch::Refusal> { Err(crate::mem::cell_watch::Refusal::Unwatched) }
    /// Every other guest view of the physical bytes under `[lo, hi)` in the map generation now, as guest spans (`mem::resource_backing_aliases`, the projection
    /// the resource history cuts by; read only, nothing is changed). None: the views cannot be proven (a byte no backing run covers, an alias of another lifetime
    /// or storage, a map change while the question ran), and the caller then treats every held byte as possibly aliased. The default is None (no report).
    fn aliases_of(&self, _lo: u64, _hi: u64) -> Option<Vec<(u64, u64)>> { None }
}

/// The process's own memory manager.
pub(in crate::gpu::native_frame::images) struct KernelWriters;

impl WriterProof for KernelWriters {
    fn generation(&self) -> u64 {
        crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire)
    }
    fn backing(&self, lo: u64, hi: u64) -> Option<crate::mem::DirectBacking> {
        crate::mem::direct_backing(lo, hi)
    }

    fn backing_runs(&self, lo: u64, hi: u64, generation: u64) -> Option<Vec<crate::mem::BackingRun>> {
        crate::mem::direct_backing_runs(generation, &[(lo, hi)])
    }

    fn current(&self, backings: &[crate::mem::DirectBacking]) -> Vec<bool> {
        crate::mem::direct_backings_current(backings)
    }
    fn writable_import_alias(&self, lo: u64, hi: u64) -> bool {
        crate::mem::has_writable_import_alias(lo, hi)
    }
    fn protected_parts(&self, backing: crate::mem::DirectBacking) -> Vec<(u64, u64)> {
        crate::mem::direct_backing_protected_parts(backing)
    }
    fn watch_stamp(&self) -> Option<u64> {
        (crate::mem::write_watched() && !crate::sections::on()).then(crate::mem::cell_watch::stamp)
    }
    fn date_marks(&self, lo: u64, hi: u64) -> Option<u64> {
        // No undated stamp to order against: the ledger's number now (no earlier take is then after it).
        self.date_marks_since(lo, hi, crate::mem::cell_watch::stamp())
    }
    fn date_marks_since(&self, lo: u64, hi: u64, since: u64) -> Option<u64> {
        // The shared take of a live cell claim (`live.rs::take_cell_marks`): not while the probe owns the marks, never over a writable import alias.
        if hi <= lo || !crate::mem::write_watched() || crate::sections::on() || crate::gpu::native_frame::wwprobe::on()
            || crate::mem::has_writable_import_alias(lo, hi)
        { return None; }
        // Caller 7 is the "other" bucket of `mem::WW_WHO_NAMES`, as the cell claims'. The ledger decides the date (`cell_watch::dated_stamp`): this
        // take alone moved it, and no earlier take after `since` hid a write over the range.
        crate::mem::cell_watch::dated_stamp(lo, hi, since, |pages| crate::gpu::precache::take_written_for(lo, hi - lo, pages, None, 7))
    }
    fn unwritten_since(&self, view: (u64, u64), backing: crate::mem::DirectBacking, stamp: u64, map: u64)
        -> Result<(), crate::mem::cell_watch::Refusal> {
        crate::mem::cell_watch::unwritten_since(view, backing, stamp, map)
    }
    fn aliases_of(&self, lo: u64, hi: u64) -> Option<Vec<(u64, u64)>> {
        let generation = self.generation();
        let bytes = GuestRange { base: lo, len: hi.checked_sub(lo).filter(|n| *n > 0)? };
        let runs = crate::mem::resource_backing_runs(generation, bytes)?;
        // The runs must cover every byte of the span: a byte with no backing has no view set to name.
        let mut spans: Vec<GuestRange> = runs.iter().map(|r| r.guest_range()).collect();
        spans.sort_unstable_by_key(|r| r.base);
        let mut at = lo;
        for r in &spans {
            if r.base > at { return None }
            at = at.max(r.base.checked_add(r.len)?);
        }
        if at < hi { return None }
        let aliases = crate::mem::resource_backing_aliases(generation, &runs).ok()?;
        Some(aliases.iter().map(|a| { let g = a.guest_range(); (g.base, g.base.saturating_add(g.len)) }).collect())
    }
}

/// The most lines this rule prints in a session.
pub(in crate::gpu::native_frame::images) const LINE_CAP: u32 = 64;

/// The most carried fills tracked between two flips (a fill is one entry; a game's metadata clear is a handful a frame). Over it, at the flip, every fill
/// the engine holds is dropped, as a replay frame start drops them (named in a line and `carried_dropped.1`): never a fill carried with no record.
pub(in crate::gpu::native_frame::images) const CARRIED_CAP: usize = 1 << 12;

/// Guest ranges GPU commands wrote since boot (live only, never reset by a frame), and whether a write of unknown extent ran.
#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct MetaWrites {
    probe: Option<Box<DccProbe>>,
    touched: RangeSet,
    /// The command each `touched` range was booked by (`meta_writes_note`): `(lo, hi, command key)`, newest last, at most `BOOKED_CAP`, the oldest half
    /// dropped over it (a texture whose booker was dropped is named without one; `touched` alone still decides). Names the command a
    /// `no_fill_producer_booked` texture waits on (`dcc_booker`). A command key is the ledger's (`compute::cmd_name`), `u64::MAX` for none (the CP).
    pub(in crate::gpu::native_frame::images) booked: Vec<(u64, u64, u64)>,
    pub(in crate::gpu::native_frame::images) unknown: u32,
    first_unknown_frame: Option<u64>,
    first_unknown_cmd: Option<u64>,
    /// The (texture base, reason) pairs a line was printed for.
    pub(in crate::gpu::native_frame::images) said: BTreeSet<(u64, &'static str)>,
    lines: u32,
    /// The metadata fills the engine holds (`refills.meta`) and the held-copy table's event number when each was noted (`meta_carry_note`): live only.
    /// A fill carried across frames is dropped when an event of that table (the port's own CP write, a map change, the title's stream chunk) names its
    /// range after its number (`meta_carried_flip`). Entries are (lo, hi, event number, proof of the memory's CPU writers).
    pub(in crate::gpu::native_frame::images) carried: Vec<Carried>,
    /// Fill spans dropped by a stale decision, and by the cap, since boot.
    pub(in crate::gpu::native_frame::images) carried_dropped: (u64, u64),
    /// Separate lifetime counts of lost host-writer proof and unknown backing.
    pub(in crate::gpu::native_frame::images) unproven_dropped: [u64; 2],
    /// CPU-writable fill spans a write-watch claim carried past a flip, and the ones it refused (both in `unproven_dropped[0]`'s family), since boot.
    pub(in crate::gpu::native_frame::images) watch_kept: u64,
    pub(in crate::gpu::native_frame::images) watch_refused: u64,
    /// Expired fill bytes. A newer proved fill removes precisely its own span.
    stale: RangeSet,
    /// Last sampled map and event generations for the pre-bind fast path.
    pub(in crate::gpu::native_frame::images) map_gen_seen: u64,
    event_seen: u64,
    pub(in crate::gpu::native_frame::images) proven_checks: u64,
    /// The reasons (`FILL_CPU_WRITABLE`, `FILL_BACKING_UNKNOWN`) a line was printed for.
    said_fill: [bool; 2],
    /// Why each carried CPU-writable fill span ended (`drop_carried`'s cause: a `cell_watch::Refusal` name, `flip_unproven`, `writer_exposed`) and how many
    /// spans each cause ended since boot, in the order first seen. The stream row counts the refusals (`watch_refused`) without a cause; a cause a
    /// refusal never named cannot be told from a log of it.
    drop_causes: Vec<(&'static str, u64)>,
    /// The memory manager's answers; None: the process's own (`KernelWriters`). Set by tests with a made-up kernel report.
    pub(in crate::gpu::native_frame::images) writers: Option<Box<dyn WriterProof + Send + Sync>>,
    /// The cells whole stores through an image's DCC T# covered since a fill last named its metadata (`store_proved_dcc_overwrite`): live only, by image base.
    superseding: std::collections::BTreeMap<u64, Superseding>,
    /// Carried fill pieces a proven store retired (no stale mark) since boot.
    pub(in crate::gpu::native_frame::images) superseded: u64,
    /// Stale spans (a fill whose proof already ended) a later proven store rewrote whole and retired, since boot.
    pub(in crate::gpu::native_frame::images) stale_retired: u64,
    /// The first-bind decisions of DCC textures already said (`DccStart`): kept apart from the key lines above, so a replay's record stays as it was.
    pub(in crate::gpu::native_frame::images) starts: StartLog,
    /// The `dcc claim_dating` lines printed (`claim_dating_line`) and the `dcc comp_to_single` lines (`comp_to_single_line`), each under its own cap.
    pub(in crate::gpu::native_frame::images) claim_lines: u32,
    pub(in crate::gpu::native_frame::images) comp_lines: u32,
    /// What the bounded unknown writes did to the held fills (`void_unknown_writes`).
    pub(in crate::gpu::native_frame::images) bounded: BoundedCounts,
    /// The bytes the composes of one frame took (the copy scratch and the recorded copy regions, `dcccompose::NativeImages::compose_budget`): (frame number, bytes).
    pub(in crate::gpu::native_frame::images) compose_frame: (u64, u64),
    /// A made-up device memory report (tests); None: the device's own (`dcccompose::device_report`).
    pub(in crate::gpu::native_frame::images) compose_report: Option<super::dcccompose::MemoryReport>,
    /// G487 carry: the keys taken again, by (the proof that ended, how the keys were taken), since boot (`carry_note`), and the `dcc keys retaken` lines printed.
    pub(in crate::gpu::native_frame::images) retaken: std::collections::BTreeMap<(&'static str, &'static str), u64>,
    retake_lines: u32,
    /// G487 carry: the stale carried fills a bind or read went past (`stale_carried_meta`, a `&self` check, so atomic).
    pub(in crate::gpu::native_frame::images) stale_passed: std::sync::atomic::AtomicU64,
}

/// What the writes of bounded reach (`void_unknown_writes(Some(reach))`) did to the held metadata fills since boot.
#[derive(Default, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct BoundedCounts {
    /// Calls that cut only the spans the reach and its physical aliases meet.
    pub cuts: u64,
    /// Calls whose aliases could not be proven (`WriterProof::aliases_of` said None): every held fill was dropped, as an unbounded write drops them.
    pub whole: u64,
    /// Held fill pieces kept past a call, and held fill pieces a reach or an alias met (dropped), summed over the calls.
    pub kept: u64,
    pub met: u64,
    /// Lines printed, under `BOUNDED_LINE_CAP`.
    pub lines: u32,
}

/// The most `dcc fills: bounded` lines a session prints.
const BOUNDED_LINE_CAP: u32 = 16;
/// The most `dcc claim_dating` lines a session prints.
const CLAIM_LINE_CAP: u32 = 16;
/// The most `dcc comp_to_single` lines a session prints.
pub(in crate::gpu::native_frame::images) const COMP_LINE_CAP: u32 = 32;

/// The most first-bind lines (`DccStart`) printed in a session.
const START_LINE_CAP: u32 = 128;

/// The (texture base, case) pairs a first-bind line was said for, and how many were printed.
#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct StartLog {
    pub(in crate::gpu::native_frame::images) said: BTreeSet<(u64, &'static str)>,
    lines: u32,
    /// The `cpu_meta` lines (the game's own metadata bytes read: refused or mixed) printed, under their own cap.
    cpu_lines: u32,
    /// The command each `no_fill_producer_booked` texture (by base) waits on (`dcc_booker`), for the census link to its writer. At most `BOOKED_BY_CAP`.
    booked_by: std::collections::BTreeMap<u64, u64>,
    /// The creating bind reads no texel (a store, a size or LOD query): the texture's start hole is deferred, so the metadata lines of that bind are kind
    /// `deferred` (nothing is refused there). Set by `texture_surface_of` around its one call of `cpu_meta_start`, cleared after.
    pub(in crate::gpu::native_frame::images) deferring: bool,
    /// The textures a creating bind that reads texels found with mixed keys (or comp to single) in never-written DCC memory (`first_read_mixed_line`), by base.
    first_read_seen: BTreeSet<u64>,
    first_read_mixed: u32,
    /// The `dcc first read mixed` lines printed, under their own cap.
    first_read_lines: u32,
}

/// What the creating bind of a DCC texture did, for the first-bind line (`dcc_start_note_bind`): the binding's storage kind, the program's declared uses (before the
/// engine adds `store` for a storage binding), the view's levels and the ledger's current command.
#[derive(Clone, Copy, Debug)]
pub(in crate::gpu::native_frame::images) struct StartBind {
    pub(in crate::gpu::native_frame::images) write: bool,
    pub(in crate::gpu::native_frame::images) uses: crate::gpu::native_frame::issue::seam::ImageUses,
    pub(in crate::gpu::native_frame::images) levels: (u32, u32),
    pub(in crate::gpu::native_frame::images) cmd: u64,
}

impl StartBind {
    /// ` bind=.. uses=.. forms=.. view=a..b by <cmd>`.
    fn text(self) -> String {
        let u = self.uses;
        let bit = |b: bool| u8::from(b);
        format!(" bind={} uses=s{}g{}f{}st{}o{} forms={:#06x} view={}..{} by {}", if self.write { "storage" } else { "sampled" },
            bit(u.sample), bit(u.gather), bit(u.fetch), bit(u.store), bit(u.other), u.forms, self.levels.0, self.levels.1, crate::gpu::native_frame::compute::cmd_name(self.cmd))
    }
}

/// The most booking records `MetaWrites::booked` keeps.
const BOOKED_CAP: usize = 1 << 14;
/// The most textures `StartLog::booked_by` names a booker for (over it, the older ones are forgotten).
const BOOKED_BY_CAP: usize = 1024;
/// The most `cpu_meta` lines (`cpu_meta_line`) printed in a session.
const CPU_META_LINE_CAP: u32 = 64;
/// The most `dcc first read mixed` lines (`first_read_mixed_line`) printed in a session.
const FIRST_READ_LINE_CAP: u32 = 64;
/// The bytes of a texture's metadata read at once (`cpu_meta_word`).
const CPU_META_CHUNK: u64 = 1 << 20;

/// What decided the first contents of a DCC texture at its first bind (`texture_surface_of`), one value for every way the bind can go. No value
/// invents metadata: the contents come from a fill or clear the game issued, from a proven plain or saved image, or the image keeps its start hole
/// `texture_dcc` (the named path) until a later fill or write of the game proves them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum DccStart {
    /// The game's own metadata fill was taken: the image is made cleared to that fill's value.
    GameFill,
    /// The same inside an initialization scope: the image is made with the hole and cleared at once, with a history receipt of the game's fill or,
    /// where the receipt is missing (`planes::dcc_clear_unrecorded`), the plain clear of the game's value.
    GameFillScoped,
    /// The game's fill says every block is uncompressed: the data bytes are the texels, no hole.
    GameFillPlain,
    /// No GPU command wrote or fill named the metadata (`NoFill`) and the game's own CPU-side metadata bytes are one clear code: the image is made cleared to
    /// that code's value, as a fill of the same word makes it (`cpu_meta_start`). Held like a carried fill (`meta_carry_note`).
    CpuMetaClear,
    /// The same bytes are one uncompressed code (0xFF): the data bytes are the texels, no hole.
    CpuMetaPlain,
    /// An unbound resource's stand-in: a zero clear, nothing of the save or the game.
    StandIn,
    /// The old core's saved image of the texture, whole.
    Saved,
    /// A game GPU command produced the bytes (the save names a GPU kind): no start hole.
    GpuProduced,
    /// A store-only 3D view overwrites the whole volume (`volume_overwrite_armed`): the start bytes are never read.
    VolumeOverwrite,
    /// A recorded fill of the data bytes came after the frame start: the metadata is not proven by it and the hole stays.
    DataFilled,
    /// A fill of the metadata is held, but it is no clear this bind can take (the name says why); the hole stays.
    FillNotTaken(&'static str),
    /// No fill is held, and a GPU command wrote or may have written the metadata and was refused or skipped (the name says which): the hole stays,
    /// and its cause is that command.
    ProducerBooked(&'static str),
    /// No fill, no command that wrote the metadata: the game's metadata is not proven by anything the game issued; the hole stays (the named path).
    NoFill,
    /// The metadata extent of this T# is not proven (`texture_dcc_meta`); the hole stays.
    ExtentUnproven(&'static str),
    /// The creating bind reads no texel (`ImageUses::reads_texels` is false: stores, size and LOD queries, packed stores), so the image is made store-only and
    /// its start hole is deferred to the first read of a level no recorded write covers (`defer_start_holes`, `name_deferred_holes`). The game's own generator
    /// runs and writes the texture; no metadata byte is needed. The text is the case the start would have had (`no_game_fill`, `no_fill_producer_booked`, ...).
    StoreOnly(&'static str),
    /// G487 carry: the proof of the texture's keys had ended (a stale fill, a writer that is unknown or never ran, a partial fill, keys of more than one value)
    /// and the keys were taken again from the game's memory, or the data bytes were taken as plain texels where the memory cannot be read (`carry_keys_start`).
    /// The name is the reason the strict rule keeps the start hole for.
    KeysRetaken(&'static str),
}

/// The case text of `DccStart::ProducerBooked`.
const CASE_PRODUCER_BOOKED: &str = "no_fill_producer_booked";

impl DccStart {
    /// The case, in the words of the first-bind line.
    pub(in crate::gpu::native_frame::images) fn case(self) -> &'static str {
        match self {
            Self::GameFill | Self::CpuMetaClear => "game_fill_taken",
            Self::GameFillScoped => "game_fill_taken_in_scope",
            Self::GameFillPlain | Self::CpuMetaPlain => "game_fill_uncompressed",
            Self::StandIn => "stand_in",
            Self::Saved => "saved_image",
            Self::GpuProduced => "gpu_produced",
            Self::VolumeOverwrite => "volume_overwrite",
            Self::DataFilled => "data_filled",
            Self::FillNotTaken(_) => "game_fill_not_taken",
            Self::ProducerBooked(_) => CASE_PRODUCER_BOOKED,
            Self::NoFill => "no_game_fill",
            Self::ExtentUnproven(_) => "extent_unproven",
            Self::StoreOnly(_) => "store_only_deferred",
            Self::KeysRetaken(_) => "keys_retaken",
        }
    }

    /// The start of a bind that reads texels (`reads`) or not. A bind that reads none makes the image store-only: every case that keeps the start hole
    /// `texture_dcc` (`DataFilled`, `FillNotTaken`, `ProducerBooked`, `NoFill`, `ExtentUnproven`) becomes `StoreOnly` of its own case; a start that gave the image
    /// its contents (a taken fill, a plain or saved proof, a stand-in, a GPU producer) is as it was. Pure.
    pub(in crate::gpu::native_frame::images) fn when_store_only(self, reads: bool) -> DccStart {
        match self {
            Self::DataFilled | Self::FillNotTaken(_) | Self::ProducerBooked(_) | Self::NoFill | Self::ExtentUnproven(_) if !reads => Self::StoreOnly(self.case()),
            _ => self,
        }
    }

    /// Whether the start waits on a command that booked the texture's metadata (a `ProducerBooked` start, or the store-only form of one): the census links
    /// the texture's hole to that command (`dcc_booked_by`).
    pub(in crate::gpu::native_frame::images) fn booked(self) -> bool {
        matches!(self, Self::ProducerBooked(_)) || matches!(self, Self::StoreOnly(case) if case == CASE_PRODUCER_BOOKED)
    }

    /// The name a case carries (what is not taken, which producer), or `-`.
    pub(in crate::gpu::native_frame::images) fn detail(self) -> &'static str {
        match self {
            Self::FillNotTaken(why) | Self::ProducerBooked(why) | Self::ExtentUnproven(why) | Self::StoreOnly(why) | Self::KeysRetaken(why) => why,
            Self::CpuMetaClear | Self::CpuMetaPlain => "cpu_meta",
            _ => "-",
        }
    }
}

/// The most images `superseding` tracks; over it every partial record is forgotten (a cover is then counted again, never assumed).
const SUPERSEDING_CAP: usize = 256;

/// One image's covered cells: its metadata `[lo, hi)` and (levels, layers) when the first was covered (another extent starts over), and the (level, layer)s.
/// path86: `since` is the held-copy table's event number before the first cell was covered, the oldest version of any cell's keys in the record. A
/// stale span retires only when no CPU event named its bytes after it (`stale_superseded`), and a carried fill that lost its CPU-writer proof at an
/// unknown time resets every record over its bytes (`drop_carried`): a cover older than the loss never counts.
struct Superseding {
    span: (u64, u64),
    shape: (u32, u32),
    cells: BTreeSet<(u32, u32)>,
    since: u64,
}

/// The metadata of `cells` of the image `s` describes, inside `[lo, hi)` (`texture_dcc_view_parts`: each level's bytes of slice 0, moved to each layer).
/// A part other levels share (the tail block) only once every one of them is covered in that layer. None where a level's bytes are not proven.
fn superseded_parts(s: &TextureSpec, (levels, layers): (u32, u32), cells: &BTreeSet<(u32, u32)>, lo: u64, hi: u64) -> Option<Vec<(u64, u64)>> {
    let slice = (hi - lo) / u64::from(layers.max(1));
    let rel = (0..levels).map(|level| match texture_dcc_view_parts(s, (level, level), (0, 1))?.as_slice() {
        &[(a, b)] if lo <= a && a < b && b <= lo + slice => Some((a - lo, b - lo)),
        _ => None,
    }).collect::<Option<Vec<_>>>()?;
    let mut parts: Vec<(u64, u64)> = cells.iter().filter(|&&(level, layer)| {
        let (a, b) = rel[level as usize];
        (0..levels).all(|other| {
            let (c, d) = rel[other as usize];
            d <= a || b <= c || cells.contains(&(other, layer))
        })
    }).map(|&(level, layer)| {
        let (a, b) = rel[level as usize];
        let at = lo + u64::from(layer) * slice;
        (at + a, at + b)
    }).collect();
    parts.sort_unstable();
    parts.dedup();
    Some(parts)
}

// Diagnostic history only. The image lock serializes the events. They describe
// the store's observations, not GPU completion or a proof of any key's value.
const DCC_EVENT_CAP: usize = 8192;
type DccEvent = (u64, u64, &'static str, Option<u64>);

#[derive(Debug)]
struct DccSkip {
    index: usize,
    cmd: super::super::super::live::DccCommandId,
    words: [u32; 8],
    view: Option<Span>,
    slices: Option<(u32, u32)>,
}

// This range watch keeps the latest observations after the broad capture caps out.
// It reports event order only, not the queue or completion of a write.
const DCC_WATCH_EVENTS: usize = 8;
const DCC_WATCH_LINES: usize = 8;

struct DccWatch {
    image: u64,
    range: (u64, u64),
    first_frame: u64,
    events: std::collections::VecDeque<DccEvent>,
    last_fill: Option<DccEvent>,
    // Skipped storage writes over the range and the newest one's frame and
    // command. None: the skip scope was not the captured command.
    skips: u64,
    last_skip: Option<(DccEvent, u64, Option<super::super::super::live::DccCommandId>)>,
    lines: std::sync::atomic::AtomicUsize,
}

impl DccWatch {
    fn parse(value: &str) -> Option<Self> {
        let mut fields = value.split(',');
        let hex = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok();
        let image = hex(fields.next()?)?;
        let lo = hex(fields.next()?)?;
        let hi = hex(fields.next()?)?;
        let first_frame = fields.next()?.parse().ok()?;
        if image == 0 || lo >= hi || fields.next().is_some() {
            return None;
        }
        Some(Self {
            image, range: (lo, hi), first_frame,
            events: std::collections::VecDeque::with_capacity(DCC_WATCH_EVENTS),
            last_fill: None,
            skips: 0,
            last_skip: None,
            lines: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    fn note(&mut self, event: DccEvent) {
        let (lo, hi, source, _) = event;
        if lo >= hi || lo >= self.range.1 || hi <= self.range.0 {
            return;
        }
        if source == "fill" {
            self.last_fill = Some(event);
        }
        if self.events.len() == DCC_WATCH_EVENTS {
            self.events.pop_front();
        }
        self.events.push_back(event);
    }

    fn note_skip(&mut self, event: DccEvent, frame: u64, cmd: Option<super::super::super::live::DccCommandId>) {
        let (lo, hi, _, _) = event;
        if lo >= hi || lo >= self.range.1 || hi <= self.range.0 {
            return;
        }
        self.skips += 1;
        self.last_skip = Some((event, frame, cmd));
    }

    // Live flips reap images without calling the replay store's begin_frame.
    // Use the same frame clock as display_trace even after the early command cap.
    fn selected_frame(&self, image: u64, frames: &std::sync::atomic::AtomicU64) -> Option<u64> {
        if image != self.image { return None; }
        let frame = frames.load(std::sync::atomic::Ordering::Relaxed);
        self.selects(image, frame).then_some(frame)
    }

    fn selects(&self, image: u64, frame: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        image == self.image && frame >= self.first_frame
            && self.lines.load(Relaxed) < DCC_WATCH_LINES
            && self.lines.fetch_add(1, Relaxed) < DCC_WATCH_LINES
    }
}

// Why a span became stale (`drop_carried`): "cap", "flip_unproven" (no CPU-writer
// proof at a flip), "history_lost" (the held-copy table lost its log),
// "event_after_stamp" (a table event named the span after the fill's stamp) or
// "writer_exposed" (a map change exposed the backing to a CPU writer). Observation
// order only: `reader` is the command in scope, None at a flip.
const DCC_STALE_ORIGINS: usize = 1024;
const DCC_STALE_REPORTS: usize = 32;

#[derive(Debug)]
struct DccStaleOrigin {
    serial: u64,
    lo: u64,
    hi: u64,
    cause: &'static str,
    reason: Option<&'static str>,
    stamp: Option<u64>,
    now: u64,
    frame: u64,
    history: Option<usize>,
    reader: Option<super::super::super::live::DccCommandId>,
}

#[derive(Default)]
struct DccProbe {
    watch: Option<DccWatch>,
    refill_watch: Option<DccWatch>,
    events: Vec<DccEvent>,
    // Stamps are observation order only. A CP reservation can precede a failed
    // copy and a shader reservation may name more bytes than it stored.
    arena: std::collections::VecDeque<(u64, GuestRange, Option<super::super::super::live::DccCommandId>)>,
    home_reports: std::sync::atomic::AtomicUsize,
    bind_reports: std::sync::atomic::AtomicUsize,
    // The same cap as events. Store descriptor provenance only for the
    // skip-storage subset, ordered by its primary history index.
    skips: Vec<DccSkip>,
    truncated: bool,
    reported: std::sync::atomic::AtomicUsize,
    clear_checks: std::sync::atomic::AtomicUsize,
    stale_origins: std::collections::VecDeque<DccStaleOrigin>,
    stale_serial: u64,
    // One refusal sample per (origin, site), DCC_STALE_REPORTS a session.
    stale_reports: std::sync::atomic::AtomicUsize,
    stale_said: std::sync::Mutex<BTreeSet<(u64, &'static str, u32)>>,
}

impl DccProbe {
    fn stale_origin(&mut self, lo: u64, hi: u64, cause: &'static str, reason: Option<&'static str>, stamp: Option<u64>, now: u64) {
        if self.stale_origins.len() == DCC_STALE_ORIGINS {
            self.stale_origins.pop_front();
        }
        self.stale_serial += 1;
        // The drop-carried event was just pushed unless the history is capped.
        let history = (!self.truncated).then(|| self.events.len().wrapping_sub(1));
        self.stale_origins.push_back(DccStaleOrigin {
            serial: self.stale_serial, lo, hi, cause, reason, stamp, now,
            frame: crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed),
            history, reader: super::super::super::live::dcc_probe_reader(),
        });
    }

    fn note_watchers(&mut self, event: DccEvent) {
        if let Some(watch) = &mut self.watch {
            watch.note(event);
        }
        if let Some(watch) = &mut self.refill_watch {
            watch.note(event);
        }
    }

    fn history(&self, lo: u64, hi: u64) -> String {
        let mut hits = self.events.iter().enumerate().filter(|(_, e)| e.0 < e.1 && e.0 < hi && lo < e.1);
        let last = hits.clone().next_back();
        let first = hits.find(|(_, e)| !e.2.starts_with("take-") && !e.2.starts_with("store-only-")
            && !e.2.ends_with("-reset-all") && e.2 != "drop-carried");
        let fill = self.events.iter().enumerate().rev().find(|(_, e)| e.0 < hi && lo < e.1 && e.2 == "fill");
        format!("first={first:x?} last={last:x?} fill={fill:x?} truncated={}", self.truncated)
    }

    fn invalidators(&self, lo: u64, hi: u64) -> String {
        let invalidators = self.events.iter().enumerate().filter(|(_, e)| {
            e.0 < e.1 && e.0 < hi && lo < e.1 && matches!(e.2,
                "buffer" | "skip-buffer" | "skip-storage" | "skip-target" | "skip-aux" |
                "fill" | "bounded-reach" | "storage" | "color-bind" | "depth-bind" | "depth-dependency")
        });
        let skipped = invalidators.clone().filter(|(_, e)| e.2 == "skip-storage");
        let describe = |hit: Option<(usize, &DccEvent)>| {
            let Some((index, (lo, hi, source, word))) = hit else { return String::from("none") };
            let mut out = format!("{{index={index:x} range={lo:#x}..{hi:#x} source={source} word_or_base={word:x?}");
            if *source == "skip-storage" {
                if let Ok(i) = self.skips.binary_search_by_key(&index, |s| s.index) {
                    let skip = &self.skips[i];
                    let cmd = crate::gpu::native_frame::compute::cmd_name(skip.cmd.at.cmd());
                    let extent = if *hi == u64::MAX { "conservative" } else { "bounded" };
                    out.push_str(&format!(" cmd={cmd} submit={} packet={:#x} gfx={} kind={} program={:016x?} draw_addr={:x?} t={:08x?} view={:x?} slices={:x?} extent={extent}",
                        skip.cmd.at.submit, skip.cmd.at.packet, skip.cmd.gfx + 1, skip.cmd.kind, skip.cmd.program,
                        skip.cmd.draw_shader_addrs, skip.words, skip.view, skip.slices));
                } else {
                    out.push_str(" cmd=unavailable");
                }
            }
            out.push('}');
            out
        };
        format!("first_invalidator={} last_invalidator={} first_skip_storage={} last_skip_storage={}",
            describe(invalidators.clone().next()), describe(invalidators.rev().next()),
            describe(skipped.clone().next()), describe(skipped.rev().next()))
    }
}

impl MetaWrites {
    #[cold]
    pub(in crate::gpu::native_frame::images) fn probe_arena_declaration(&mut self, stamp: u64, r: GuestRange) {
        let Some(p) = &mut self.probe else { return };
        if p.arena.len() == 512 { p.arena.pop_front(); }
        // Never attribute a CP reservation by the shared ledger's last command.
        p.arena.push_back((stamp, r, super::super::super::live::dcc_probe_reader()));
    }

    pub(in crate::gpu::native_frame::images) fn enable_dcc_probe(&mut self) {
        if std::env::var("DS_LIVE_DCC_PROBE").as_deref() == Ok("1") && self.probe.is_none() {
            let watch = std::env::var("DS_LIVE_DCC_WATCH").ok().and_then(|value| DccWatch::parse(&value));
            let refill_watch = std::env::var("DS_LIVE_DCC_REFILL_WATCH").ok().and_then(|value| DccWatch::parse(&value));
            self.probe = Some(Box::new(DccProbe { watch, refill_watch, ..DccProbe::default() }));
            crate::info!("NFRAME LIVE dcc_probe enabled (hex events: index, lo, hi, source, word_or_texture_base)");
        }
    }

    #[inline]
    pub(in crate::gpu::native_frame::images) fn probe_note(&mut self, lo: u64, hi: u64, source: &'static str, word: Option<u64>) {
        if let Some(p) = self.probe.as_mut() {
            p.note_watchers((lo, hi, source, word));
            if p.events.len() < DCC_EVENT_CAP {
                p.events.push((lo, hi, source, word));
            } else {
                p.truncated = true;
            }
        }
    }

    #[inline]
    pub(in crate::gpu::native_frame::images) fn probe_skip_storage(&mut self, lo: u64, hi: u64,
        words: &[u32; 8], spec: Option<&TextureSpec>,
    ) {
        let Some(probe) = &mut self.probe else { return };
        let event = (lo, hi, "skip-storage", spec.map(|s| s.t.base));
        probe.note_watchers(event);
        let index = probe.events.len();
        let kept = index < DCC_EVENT_CAP;
        if kept {
            probe.events.push(event);
        } else {
            probe.truncated = true;
        }
        // Past the history cap the watches still name the skipped command. Its
        // skip_command row then has no history index (usize::MAX), never a false one.
        let cmd = super::super::super::live::dcc_probe_skip(if kept { index } else { usize::MAX });
        let frame = crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        for watch in [&mut probe.watch, &mut probe.refill_watch].into_iter().flatten() {
            watch.note_skip(event, frame, cmd);
        }
        let (true, Some(cmd)) = (kept, cmd) else { return };
        let view = spec.map(|s| Span {
            base: s.t.base,
            lo: s.base_level,
            hi: s.base_level.saturating_add(s.view_levels.saturating_sub(1)),
            first: s.base_layer,
            count: s.view_layers,
        });
        probe.skips.push(DccSkip { index, cmd, words: *words, view, slices: spec.map(|s| s.slices) });
    }

    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn probe_for_test(&mut self) {
        self.probe = Some(Box::default());
    }

    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn probe_history_for_test(&self, lo: u64, hi: u64) -> String {
        let probe = self.probe.as_ref().unwrap();
        format!("{} {}", probe.history(lo, hi), probe.invalidators(lo, hi))
    }

    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn probe_stale_origin_for_test(&self, lo: u64, hi: u64) -> Option<String> {
        let probe = self.probe.as_ref().unwrap();
        probe.stale_origins.iter().rev().find(|o| o.lo < hi && lo < o.hi).map(|o| format!("{o:x?}"))
    }

    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn probe_stale_reports_for_test(&self) -> usize {
        self.probe.as_ref().unwrap().stale_reports.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(in crate::gpu::native_frame::images) fn probing_dcc(&self) -> bool {
        self.probe.is_some()
    }

    /// The carried fills held now by proof: (protected, cpu writable, backing unknown).
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn proof_counts_of(carried: &[Carried]) -> [u64; 3] {
        let n = |f: &dyn Fn(&Proof) -> bool| carried.iter().filter(|c| f(&c.proof)).count() as u64;
        [
            n(&|p| matches!(p, Proof::Protected(_))),
            n(&|p| matches!(p, Proof::Unproven(r) if *r == why::FILL_CPU_WRITABLE)),
            n(&|p| matches!(p, Proof::Unproven(r) if *r == why::FILL_BACKING_UNKNOWN)),
        ]
    }

    /// The reasons a fill line was said for.
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn said_fill_count(&self) -> usize {
        self.said_fill.iter().filter(|&&b| b).count()
    }

    /// Whether nothing is recorded (what a replay run must keep).
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn is_empty(&self) -> bool {
        self.touched.len() == 0 && self.booked.is_empty() && self.first_unknown_cmd.is_none() && self.starts.booked_by.is_empty() && self.starts.cpu_lines == 0 && self.starts.first_read_mixed == 0 && !self.starts.deferring
            && self.unknown == 0 && self.said.is_empty() && self.lines == 0 && self.carried.is_empty() && self.carried_dropped == (0, 0)
            && self.unproven_dropped == [0; 2] && self.stale.len() == 0
            && self.watch_kept == 0 && self.watch_refused == 0
            && self.map_gen_seen == 0 && self.event_seen == 0
            && self.proven_checks == 0 && self.said_fill == [false; 2] && self.drop_causes.is_empty()
            && self.superseding.is_empty() && self.superseded == 0 && self.stale_retired == 0
            && self.claim_lines == 0 && self.comp_lines == 0 && self.bounded == BoundedCounts::default() && self.compose_frame == (0, 0)
    }
}

/// What the keys say.
pub(in crate::gpu::native_frame::images) enum KeysMade {
    /// Every key uncompressed: the data bytes are the texels.
    Plain,
    /// Every key one clear code: the image is this value (in the image's own channel order).
    Clear(vk::ClearColorValue),
    /// Keys of different kinds, each tile with its own: the plain upload, then the tiles of the clear codes and of comp to single composed over it
    /// (`dcccompose.rs`). Boxed: the common answers are small.
    Compose(Box<Compose>),
    /// No proof; the hole stays (the reason was printed).
    Hole,
}

/// Where `carry_keys_start` takes the keys from.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CarryRoute {
    /// The game's own metadata bytes, read once.
    Memory,
    /// Nothing is read: the data bytes stand as plain texels.
    Texels,
    /// A whole comp to single fill: every block takes its first texel's colour.
    Single,
}

/// The keys a creating bind took under carry (`NativeImages::carry_keys_start`).
pub(in crate::gpu::native_frame::images) struct CarryKeys {
    /// What the keys say: `Plain`, `Clear` or `Compose` (never `Hole`).
    pub keys: KeysMade,
    /// The proof that ended, in the words of the strict start (`DccStart::KeysRetaken`).
    pub why: &'static str,
    /// The keys are the game's bytes read from memory: the image is held like a carried fill (`meta_carry_note`), so a later CPU write over them drops it.
    pub held: bool,
    /// The compose's scratch images, made before the texture (`carry_keys_apply` uses them, `carry_keys_abandon` returns them).
    scratches: Option<super::dcccompose::Scratches>,
}

/// The tiles the compose writes over the plain upload.
pub(in crate::gpu::native_frame::images) struct Compose {
    /// A clear colour (the code's, in the image's channel order) and the rectangles of its tiles.
    pub clears: Vec<(vk::ClearColorValue, Vec<Rect>)>,
    /// The tiles of comp to single keys, each a rectangle of one tile of `tile` texels.
    pub singles: Vec<Rect>,
    /// The first texel of the 256 byte block each of `singles` lies in (`dcckeymap::block_origin`), in the texel's own level and layer: where the colour is.
    pub origins: Vec<(u32, u32)>,
    /// The tile size in texels.
    pub tile: (u32, u32),
    /// The image's sample count: 1, or 2, 4 or 8 for a multisampled colour target whose every block takes the colour of its first texel in every sample plane
    /// (`dcckeymap::uniform_singles`). The scratch images and the copies of `dcccompose.rs` have the same count, so each copy moves every sample of its region.
    pub samples: u32,
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Convert the actual recorded fill to an independent metadata store.
    /// The publisher must still consume the matching B reservation and let A
    /// validate its backing. A target bind supplies no such receipt.
    pub(crate) fn recorded_metadata_fill(
        declaration: WriteDeclaration,
        fill: issue::seam::RecordedFill,
        piece: Region,
    ) -> Result<Store, &'static str> {
        if declaration.reach.resource != Resource::Metadata(fill.point.buffer) {
            return Err("resource_clear_fill_changed");
        }
        Self::recorded_clear_fill(declaration, fill, piece)
    }

    pub(crate) fn recorded_clear_fill(
        declaration: WriteDeclaration,
        fill: issue::seam::RecordedFill,
        piece: Region,
    ) -> Result<Store, &'static str> {
        let op = declaration.op;
        if op.at != fill.at || op.batch.timeline != super::super::super::resource::Timeline::Queue(fill.point.slot)
            || op.batch.value != fill.point.batch || fill.point.version == 0
            || declaration.reach.bytes != fill.range
            || !matches!(declaration.reach.resource, Resource::Metadata(buffer) | Resource::Buffer(buffer)
                if buffer == fill.point.buffer)
            || declaration.overwrite != Coverage::Whole || declaration.load != Coverage::None
        {
            return Err("resource_clear_fill_changed");
        }
        let store = Store { region: piece, overwrite: Coverage::Whole, content: Content::Clear(ClearValue::Fill(fill.word)), origin: None };
        metaclear::ByteResult::store_binding(declaration, &store, piece.bytes)?;
        Ok(store)
    }

    /// Recover the colour-producing operation from A's current native image
    /// version. The separately recorded metadata may contain any word. Use
    /// this one subresource at a time with an order edge checked outside A.
    pub(crate) fn recorded_dcc_color(
        history: &dyn ResourceHistory,
        version: VersionId,
        request: Region,
        backing: Backing,
        order: metaclear::MetadataOrder,
    ) -> Result<Content, &'static str> {
        let current = history.revalidate(version, request, backing, order.reader())?;
        let Producer::Gpu { write, .. } = &current.producer else {
            return Err(metaclear::name::DCC_COMP_TO_SINGLE);
        };
        if current.id != version || !order.matches(write.declaration().op, order.reader())
            || current.content != write.store().content
        {
            return Err(metaclear::name::DCC_COMP_TO_SINGLE);
        }
        metaclear::recorded_color(request, write.store())
    }

    /// The frame starts (`begin_frame`): the proven metadata fills a target has not bound yet. A clear still pending at a frame's end carries over to
    /// the next frame (`RefillState::meta`), as a live game's fill of an earlier frame is the metadata the PS5 holds when a later frame reads it
    /// (Vulkan has no notion of a frame for memory's contents). Every void stays: a write over the bytes (`void_memory`), a write of unknown
    /// extent, a shader store through a DCC T#, a refused or skipped target or texture write, a bind that takes it. A saved-frame run starts each
    /// frame from its save, which already holds the fill's bytes, so it drops them (as before: its frame start is the save's). A CPU store over carried
    /// metadata between frames (fixlive5c): the game's CPU writes are seen where the engine already sees them, as events of the held-copy table
    /// (`copyfresh.rs`: the CP executor's bulk writes, the port's reads into the guest, the memory manager's map changes, the title's stream chunks),
    /// not by a watch of pages; `meta_carry_note` stamps each fill and `meta_carried_flip` (at the flip, `fresh_flip`) drops a fill an event named after
    /// its stamp. A plain CPU store the game makes with none of those events is not seen (the same limit every held copy of the engine has,
    /// `copyfresh::UNPROVEN`; a per-flip page watch is not shipped, owner D173); AMD's drivers write DCC metadata only on the GPU (Mesa radv initialises DCC
    /// with a GPU fill, radeonsi with a clear dispatch, `radv_cmd_buffer.c`), so that is not where a game's keys come from (owner G391, best evidence).
    /// Only fills protected against host CPU writes may cross a live flip. A
    /// mapping's actual host access and its aliases determine the writer proof.
    pub(in crate::gpu::native_frame::images) fn frame_start_meta(&mut self) {
        if !self.retirement.live_retire {
            self.refills.meta = metaclear::Pending::default();
        }
    }

    /// A proven metadata fill of `[lo, hi)` was taken (live only): the held-copy table's event number now is its stamp. The table's events are the points where
    /// the game's CPU writes into guest memory are already seen without any watch (`copyfresh.rs`: the CP executor's own bulk writes, the port's reads into
    /// the guest, the memory manager's map changes, the title's stream chunks), the same record the held images are retired by (`fresh.rs`). A fill made
    /// later over the same range replaces the older entry. A failed whole backing lookup can split a continuous allocation
    /// into its writer protection runs. The usual capture pays no split lookup.
    pub(in crate::gpu::native_frame::images) fn meta_carry_note(&mut self, lo: u64, hi: u64) {
        if !self.retirement.live_retire || hi <= lo || (lo | hi) & 3 != 0 {
            return;
        }
        // (The store is a holder of the table before the stamp is taken, as for a copy: `fresh_use`.)
        self.freshness.fresh.hold();
        let stamp = self.freshness.fresh.stamp();
        let w = &mut self.refills.meta_writes;
        let kernel = KernelWriters;
        let writers: &dyn WriterProof = match w.writers.as_deref() {
            Some(b) => b,
            None => &kernel,
        };
        // The generation is read before the backing: a map change between them only makes the next flip judge again.
        let generation = writers.generation();
        // The write-watch stamp is taken before the backing, as a live clip's (`live::ClipBinding::capture`): a CPU write from here on is a mark or a
        // recorded reset the flip's check sees; a mark already there refuses the claim (its time is unknown).
        let watch = writers.watch_stamp();
        let backing = writers.backing(lo, hi);
        let alias = backing.is_some() && writers.writable_import_alias(lo, hi);
        let proof = match backing {
            Some(b) if !alias && writers.current(&[b]).first() == Some(&true) => Proof::Protected(b),
            Some(_) => Proof::Unproven(why::FILL_CPU_WRITABLE),
            None => Proof::Unproven(why::FILL_BACKING_UNKNOWN),
        };
        // Only a CPU-writable direct backing with no import alias keeps a claim: an import view's writers set no mark here.
        // The claim's stamp follows one take of the range's marks (`WriterProof::date_marks`): the CPU's writes from before the fill are dated before
        // it, so only a store after the take marks the claim. No take: the stamp above stands and a mark from before refuses it, never assumed clean.
        let (claim, dating) = match (proof, backing) {
            (Proof::Unproven(why::FILL_CPU_WRITABLE), Some(b)) if !alias => match watch {
                Some(s) => {
                    let date = writers.date_marks_since(lo, hi, s);
                    (Some((b, date.unwrap_or(s))), Some((s, date)))
                }
                None => (None, None),
            },
            _ => (None, None),
        };
        let carried = Carried { lo, hi, stamp, proof, generation, watch: claim, dating };
        let parts = match proof {
            Proof::Unproven(why::FILL_BACKING_UNKNOWN) => carried.split_backing(writers, watch),
            _ => None,
        };
        if w.carried.is_empty() {
            w.event_seen = stamp;
            w.map_gen_seen = generation;
        }
        w.stale.remove(lo, hi);
        // The fill is newer than every store counted over its span: those cells start over.
        w.superseding.retain(|_, s| s.span.1 <= lo || hi <= s.span.0);
        // Match Pending::add: an older record owns only its portions outside
        // the newer fill. A split keeps the original stamp and physical basis.
        let mut tail = None;
        w.carried.retain_mut(|c| {
            if c.hi <= lo || c.lo >= hi { return true }
            if c.lo < lo {
                if c.hi > hi { tail = Some(c.piece(hi, c.hi)); }
                *c = c.piece(c.lo, lo);
                true
            } else if c.hi > hi {
                *c = c.piece(hi, c.hi);
                true
            } else {
                false
            }
        });
        w.carried.extend(tail);
        // Splitting a record cannot consume the budget of unrelated fills.
        let budget = CARRIED_CAP.saturating_sub(w.carried.len());
        if let Some(parts) = parts.filter(|parts| parts.len() <= budget) {
            w.carried.extend(parts);
        } else {
            w.carried.push(carried);
        }
    }

    /// One line per reason a carried fill is unproven (a session), under the same cap as the key lines (`LINE_CAP`; nothing is dropped silently).
    fn carried_fill_line(&mut self, reason: &'static str, lo: u64, hi: u64) {
        let w = &mut self.refills.meta_writes;
        let at = usize::from(reason == why::FILL_BACKING_UNKNOWN);
        if std::mem::replace(&mut w.said_fill[at], true) {
            return;
        }
        if w.lines >= LINE_CAP {
            if w.lines == LINE_CAP {
                w.lines += 1;
                crate::info!("NFRAME LIVE dcc keys: {LINE_CAP} lines printed, later ones are not (cap)");
            }
            return;
        }
        w.lines += 1;
        crate::info!("NFRAME LIVE dcc fills: first carried fill {lo:#x}+{:#x} dropped: {reason}", hi - lo);
    }

    /// A CPU-writable fill span's carry ended for `cause`: counted by cause, and the first span of each cause is named in a line (same cap as the others).
    /// Only the unproven-writer reason is judged here: a protected fill's or a cap's drop names no CPU writer.
    fn drop_cause_note(&mut self, reason: Option<&'static str>, cause: &'static str, lo: u64, hi: u64) {
        if reason != Some(why::FILL_CPU_WRITABLE) {
            return;
        }
        let w = &mut self.refills.meta_writes;
        if let Some(entry) = w.drop_causes.iter_mut().find(|e| e.0 == cause) {
            entry.1 += 1;
            return;
        }
        w.drop_causes.push((cause, 1));
        if w.lines >= LINE_CAP {
            return;
        }
        w.lines += 1;
        crate::info!("NFRAME LIVE dcc fills: first CPU-writable fill span {lo:#x}+{:#x} dropped by cause {cause}", hi - lo);
    }

    /// The stream row's current protected and cumulative dropped span counts.
    fn fill_counts(carried: &[Carried], [writable, unknown]: [u64; 2], [kept, refused]: [u64; 2]) {
        use crate::gpu::native_frame::streamnote::{
            DCC_CARRIED_BACKING_UNKNOWN, DCC_CARRIED_CPU_WRITABLE, DCC_CARRIED_PROTECTED, DCC_CARRIED_WATCHED, DCC_CARRIED_WATCH_KEPT, DCC_CARRIED_WATCH_REFUSED,
        };
        let protected = carried.iter().filter(|c| matches!(c.proof, Proof::Protected(_))).count() as u64;
        let watched = carried.iter().filter(|c| c.watch.is_some()).count() as u64;
        let store = |a: &std::sync::atomic::AtomicU64, v: u64| a.store(v, std::sync::atomic::Ordering::Relaxed);
        store(&DCC_CARRIED_PROTECTED, protected);
        store(&DCC_CARRIED_CPU_WRITABLE, writable);
        store(&DCC_CARRIED_BACKING_UNKNOWN, unknown);
        store(&DCC_CARRIED_WATCHED, watched);
        store(&DCC_CARRIED_WATCH_KEPT, kept);
        store(&DCC_CARRIED_WATCH_REFUSED, refused);
    }

    /// A CPU-writable fill's claim at a flip (G445): the write watch proves the CPU left its only guest view unwritten since the claim's stamp, with the
    /// backing's lifetime and exposure unchanged and no import alias (`mem::cell_watch::unwritten_since`). Ok: the claim renewed with a stamp taken before
    /// the check (a reset after the check is numbered above it, a write after it stays a mark). Err: the drop's cause. Nothing is read from guest memory.
    fn carried_watch(&self, c: &Carried) -> Result<((crate::mem::DirectBacking, u64), u64), &'static str> {
        use crate::mem::cell_watch::Refusal;
        let Some((backing, stamp)) = c.watch else { return Err("flip_unproven") };
        let kernel = KernelWriters;
        let writers: &dyn WriterProof = match self.refills.meta_writes.writers.as_deref() {
            Some(writers) => writers,
            None => &kernel,
        };
        let Some(next) = writers.watch_stamp() else { return Err(Refusal::Unwatched.name()) };
        // A concurrent map change can be disjoint. Retry once with the
        // original cursor. The check still proves the exact backing and
        // rejects an alias, a remapped range or an intervening write.
        for _ in 0..2 {
            let map = writers.generation();
            if writers.writable_import_alias(c.lo, c.hi) { return Err(Refusal::Aliased.name()); }
            match writers.unwritten_since((c.lo, c.hi), backing, stamp, map) {
                Ok(()) => return Ok(((backing, next), map)),
                Err(Refusal::MapMoved) => (),
                Err(reason) => return Err(reason.name()),
            }
        }
        Err(Refusal::MapMoved.name())
    }

    /// The text of the trace line for a carried fill dropped as `cpu_marked` (`claim_dating_line`): the span and its pages, how the claim was dated (the undated
    /// stamp it began at, and the number of the take that dated it, or `none` when no take answered, so a mark from before the claim refuses it), the claim's
    /// stamp now, the fill's own stamp, the watch ledger's number when it was judged, and what the proof of the span was. Pure.
    pub(in crate::gpu::native_frame::images) fn claim_dating_text(c: &Carried, judged_at: u64, watch_now: Option<u64>) -> String {
        let num = |v: Option<u64>| v.map_or("-".to_string(), |v| v.to_string());
        let pages = (c.hi.saturating_sub(c.lo) + (c.lo & 0xFFF)).div_ceil(0x1000);
        let (since, take) = match c.dating {
            Some((since, take)) => (Some(since), take),
            None => (None, None),
        };
        let proof = match c.proof {
            Proof::Protected(_) => "protected",
            Proof::Unproven(r) => r,
        };
        format!("NFRAME LIVE dcc claim_dating cpu_marked span={:#x}..{:#x} pages={pages} first_page={:#x} dated={} take={} since={} claim_stamp={} fill_stamp={} judged_at={judged_at} watch_now={} proof={proof}",
            c.lo, c.hi, c.lo & !0xFFF, if take.is_some() { "yes" } else if since.is_some() { "no" } else { "noclaim" }, num(take), num(since),
            num(c.watch.map(|w| w.1)), c.stamp, num(watch_now))
    }

    /// One capped line (`CLAIM_LINE_CAP`) for a carried fill the write watch refused as `cpu_marked`: whether its claim was dated, by which take, and the stamps
    /// the mark is judged against, so the next run says whether the mark is a write from before the claim that was never dated (`dated=no`), another consumer's take (the
    /// take number is below another take's), or a later write. Refusal path only; reads nothing from guest memory.
    fn claim_dating_line(&mut self, c: &Carried, now: u64) {
        if self.refills.meta_writes.claim_lines >= CLAIM_LINE_CAP {
            return;
        }
        self.refills.meta_writes.claim_lines += 1;
        let kernel = KernelWriters;
        let writers: &dyn WriterProof = match self.refills.meta_writes.writers.as_deref() {
            Some(w) => w,
            None => &kernel,
        };
        let watch_now = writers.watch_stamp();
        crate::info!("{}", Self::claim_dating_text(c, now, watch_now));
    }

    /// `NFRAME LIVE dcc comp_to_single <composed|refused> ...`: the trace of a whole 0x10 fill at a colour target's bind (`planes.rs::target_comp_to_single`), under
    /// `COMP_LINE_CAP`, then one line naming the cap. The fill's index and word, its metadata, the target (base, format, size, layers, levels, swizzle mode), the binding
    /// command, and the measured cost of the compose against the frame's allowance (`dcccompose::Measure`). Pure text; refusal and success paths only.
    pub(in crate::gpu::native_frame::images) fn comp_to_single_line(result: &Result<usize, &'static str>, index: u32, word: u32, meta: (u64, u64), t: &TargetSpec, cmd: &str,
        measure: Option<&super::dcccompose::Measure>) -> String {
        let outcome = match result {
            Ok(tiles) => format!("composed tiles={tiles}"),
            Err(why) => format!("refused reason={why}"),
        };
        let cost = match measure {
            Some(m) => format!("copy_calls={} regions={} tiles={} scratch_bytes={} region_bytes={} need={} allowance={} taken_this_frame={} grid={:?} fits={}",
                m.cost.calls, m.cost.regions, m.cost.tiles, m.cost.scratch_bytes, m.cost.region_bytes, m.cost.need(), m.allowance, m.taken, m.grid, m.fits()),
            None => "cost=unmeasured".to_string(),
        };
        format!("NFRAME LIVE dcc comp_to_single {outcome} fill=#{index} word={word:#010x} meta={:#x}+{:#x} target={:#x} {:?} {}x{} x{} lv{} samples={} sw_mode {} by {cmd} consumer=later(at bind) {cost}",
            meta.0, meta.1, t.base, t.format, t.width, t.height, t.layers, t.levels, t.samples, t.sw_mode)
    }

    /// The colour a whole comp to single fill gives an image whose data bytes are the game's own CPU-side data: the image `e` holds one proven one-byte fill over all of its
    /// memory (`fill_over`: a recorded dispatch's fill, the byte known to the engine, never read back from the GPU) that a clear of the image's format makes exactly
    /// (`fill_clear_value`: byte 0 in any format, byte 0xFF in a unorm, srgb, sint or uint format; any other byte, and 0xFF in a float format, is no exact clear).
    /// Every block's first texel is then that byte repeated, so every texel of the image is the value: one `vkCmdClearColorImage`. None: the bytes are not such a
    /// fill (the copies-only compose then reads them from the image). Returns the byte and the value. Cost: one search of the held fills.
    pub(in crate::gpu::native_frame::images) fn single_fill_value(&self, e: &Entry) -> Option<(u8, vk::ClearColorValue)> {
        let (base, len) = e.range?;
        let end = base.checked_add(len).filter(|end| *end > base)?;
        if !e.aspect.contains(vk::ImageAspectFlags::COLOR) {
            return None;
        }
        let byte = self.fill_over(base, end)?;
        fill_clear_value(e.format, byte).ok().map(|value| (byte, value))
    }

    /// [`NativeImages::single_fill_value`] for the texture `s` whose metadata a whole 0x10 fill covers (the texture twin): its data bytes (the layers of its layout from the T#'s
    /// base) are one held one-byte fill a clear of the T#'s format makes exactly. Err names the case that is not it. For the texture bind (`tsharp.rs`): with this the texture's
    /// first contents are that clear value and the DCC start hole is gone. Cost: one metadata lookup and one search of the held fills.
    pub(in crate::gpu::native_frame::images) fn texture_single_fill_value(&self, s: &TextureSpec) -> Result<(u8, vk::ClearColorValue), &'static str> {
        // Every dimension of a 2D texture (2D, array, cube, cube array; one level or a chain): the data bytes of every layer and level are the fill's byte, so the whole image is
        // the clear value. A volume and a multisampled T# have no metadata extent source (`pending_single_why`).
        if !self.retirement.live_retire || s.samples != 1 || matches!(s.dim, Dim::D3 | Dim::D2Msaa | Dim::D2MsaaArray) {
            return Err("shape");
        }
        let (lo, size) = texture_dcc_meta(s)?;
        let hi = lo.checked_add(size).ok_or(metaclear::name::EXTENT_UNPROVEN)?;
        let metaclear::Found::Whole(f) = self.refills.meta.find(lo, hi) else { return Err("no_whole_fill") };
        if (f.lo, f.hi, f.word) != (lo, hi, 0x1010_1010) {
            return Err("fill_not_exact_single");
        }
        self.carried_stale_overlap(lo, hi)?;
        let layout = s.layout.as_ref().map_err(|_| "data_layout")?;
        let bytes = layout.slice_size.checked_mul(u64::from(s.layers)).ok_or(metaclear::name::EXTENT_UNPROVEN)?;
        let end = s.t.base.checked_add(bytes).filter(|end| *end > s.t.base).ok_or(metaclear::name::EXTENT_UNPROVEN)?;
        let byte = self.fill_over(s.t.base, end).ok_or("data_not_a_byte_fill")?;
        fill_clear_value(s.format, byte).map(|value| (byte, value))
    }

    /// `NFRAME LIVE dcc comp_to_single cleared ...`: the trace of a whole 0x10 fill of a colour target taken as a clear (`single_fill_value`): the colour is the held byte fill's.
    pub(in crate::gpu::native_frame::images) fn comp_to_single_clear_line(index: u32, word: u32, meta: (u64, u64), t: &TargetSpec, cmd: &str, byte: u8, bits: [u32; 4]) -> String {
        format!("NFRAME LIVE dcc comp_to_single cleared fill=#{index} word={word:#010x} meta={:#x}+{:#x} target={:#x} {:?} {}x{} x{} lv{} samples={} sw_mode {} by {cmd} data_fill_byte={byte:#04x} value={bits:08x?} cost=one_clear",
            meta.0, meta.1, t.base, t.format, t.width, t.height, t.layers, t.levels, t.samples, t.sw_mode)
    }

    /// Prints one `comp_to_single_line` under its cap (`COMP_LINE_CAP`).
    pub(in crate::gpu::native_frame::images) fn comp_to_single_trace(&mut self, line: String) {
        let w = &mut self.refills.meta_writes;
        if w.comp_lines >= COMP_LINE_CAP {
            if w.comp_lines == COMP_LINE_CAP {
                w.comp_lines += 1;
                crate::info!("NFRAME LIVE dcc comp_to_single: {COMP_LINE_CAP} lines printed, later ones are not (cap)");
            }
            return;
        }
        w.comp_lines += 1;
        crate::info!("{line}");
    }

    /// A held image may still depend on a fill after a bind consumes its record.
    /// The probe keeps the decision that made the span stale (`DccStaleOrigin`).
    fn drop_carried(&mut self, lo: u64, hi: u64, reason: Option<&'static str>, cause: &'static str, stamp: Option<u64>, now: u64) {
        self.refills.meta_writes.probe_note(lo, hi, "drop-carried", None);
        if let Some(probe) = self.refills.meta_writes.probe.as_mut() {
            if let Some(reason) = reason {
                probe.note_watchers((lo, hi, reason, None));
            }
            probe.stale_origin(lo, hi, cause, reason, stamp, now);
        }
        self.refills.meta.subtract(lo, hi);
        self.meta_reset_over(lo, hi);
        self.refills.meta_writes.stale.add(lo, hi);
        // path86: a cut names its event, and `since` orders the covers against it (`stale_superseded`). Every other drop (lost or unproven CPU-writer
        // proof, a refused watch, lost history, the cap) has no time for the CPU's write: the cells covered before it start over.
        if cause != "event_after_stamp" {
            self.refills.meta_writes.superseding.retain(|_, s| s.span.1 <= lo || hi <= s.span.0);
        }
        if let Some(reason) = reason {
            let index = usize::from(reason == why::FILL_BACKING_UNKNOWN);
            self.refills.meta_writes.unproven_dropped[index] += 1;
            self.carried_fill_line(reason, lo, hi);
            self.drop_cause_note(Some(reason), cause, lo, hi);
        }
    }

    /// The stale test alone, for observations and gates that refuse nothing by it.
    fn carried_stale_overlap(&self, lo: u64, hi: u64) -> Result<(), &'static str> {
        if self.refills.meta_writes.stale.overlaps(lo, hi) { Err(why::FILL_STALE) } else { Ok(()) }
    }

    /// A refusal by a stale span. With DS_LIVE_DCC_PROBE=1 the caller's site is the sample's.
    ///
    /// G487 carry (`stand.carry`, live): a span whose carry proof ended is no refusal. The PS5 reads whatever keys its memory holds now, so a bind or read
    /// goes on: the engine's own image holds the texels it holds (no keys are needed to use it), and an image made after the proof ended takes its keys again
    /// from memory (`carry_keys_start`). The pass is counted (`stale_passed`, `DCC_STALE_PASSED`) under the name `dcc_carried_fill_stale`. Nothing is read here.
    #[track_caller]
    pub(in crate::gpu::native_frame::images) fn stale_carried_meta(&self, lo: u64, hi: u64) -> Result<(), &'static str> {
        let stale = self.carried_stale_overlap(lo, hi);
        if stale.is_err() && self.stand.carry {
            self.note_stale_passed(lo, hi);
            return Ok(());
        }
        if stale.is_err() && self.refills.meta_writes.probing_dcc() {
            self.probe_stale_refusal(lo, hi, std::panic::Location::caller());
        }
        stale
    }

    /// One count for a stale span carry went past, and one line for the first (the count is in the status row's `DCC_STALE_PASSED`).
    #[cold]
    fn note_stale_passed(&self, lo: u64, hi: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        DCC_STALE_PASSED.fetch_add(1, Relaxed);
        if self.refills.meta_writes.stale_passed.fetch_add(1, Relaxed) == 0 {
            crate::info!("NFRAME LIVE dcc keys: carry went past a stale fill {lo:#x}+{:#x} ({}); the image the engine holds stands, a new image takes its keys again", hi.saturating_sub(lo), why::FILL_STALE);
        }
    }

    // The refused span, the stale pieces over it, the newest decision that made one
    // of them and the history and invalidators over both. Never a refill proof.
    #[cold]
    fn probe_stale_refusal(&self, lo: u64, hi: u64, site: &'static std::panic::Location<'static>) {
        use std::sync::atomic::Ordering::Relaxed;
        let w = &self.refills.meta_writes;
        let Some(probe) = &w.probe else { return };
        if probe.stale_reports.load(Relaxed) >= DCC_STALE_REPORTS { return }
        let spans: Vec<_> = w.stale.spans().filter(|&(a, z)| a < hi && lo < z).collect();
        let origin = probe.stale_origins.iter().rev()
            .find(|o| o.lo < hi && lo < o.hi && spans.iter().any(|&(a, z)| o.lo < z && a < o.hi));
        let key = (origin.map_or(0, |o| o.serial), site.file(), site.line());
        if !probe.stale_said.lock().is_ok_and(|mut said| said.insert(key))
            || probe.stale_reports.fetch_add(1, Relaxed) >= DCC_STALE_REPORTS {
            return;
        }
        let cmd = crate::gpu::native_frame::compute::cmd_name(self.contents.ledger.cmd);
        let reader = super::super::super::live::dcc_probe_reader();
        let frame = crate::gpu::FRAMES.load(Relaxed);
        let (a, z) = origin.map_or((lo, hi), |o| (o.lo.min(lo), o.hi.max(hi)));
        crate::info!("NFRAME LIVE dcc_probe stale_refusal {cmd} frame={frame} site={}:{} reader={reader:x?} query={lo:#x}..{hi:#x} stale={:x?} origin={origin:x?} pending={:x?} {} {}",
            site.file(), site.line(), &spans[..spans.len().min(4)], self.refills.meta.find(lo, hi), probe.history(a, z), probe.invalidators(a, z));
    }

    #[cold]
    pub(in crate::gpu::native_frame::images) fn probe_stale_color(
        &self, regs: &Regs, target: &TargetSpec, slot: u32, incoming: Option<(u64, u64)>, failed: &'static str,
    ) {
        let writes = &self.refills.meta_writes;
        let Some(watch) = writes.probe.as_ref().and_then(|probe| probe.watch.as_ref()) else { return };
        let base = target.base;
        let Some(frame) = watch.selected_frame(base, &crate::gpu::FRAMES) else { return };
        let active = self.active.surfaces.get(&base);
        let held = active.and_then(|entry| self.meta_span(base, entry));
        let pending = |(lo, hi)| self.refills.meta.find(lo, hi);
        let is_stale = |(lo, hi)| writes.stale.overlaps(lo, hi);
        let data = active.and_then(|entry| entry.range);
        let shader = (
            crate::gpu::native_frame::stagedecode::vertex_addr(regs),
            crate::gpu::native_frame::stagedecode::pixel_addr(regs),
        );
        let masks = (ctx_reg(regs, 0x28238), ctx_reg(regs, 0x2823c));
        let blend = ctx_reg(regs, 0x28780 + 4 * slot);
        let control = ctx_reg(regs, 0x28808);
        let cmd = crate::gpu::native_frame::compute::cmd_name(self.contents.ledger.cmd);
        crate::info!(
            "NFRAME LIVE dcc_watch color_bind {cmd} frame={frame} slot={slot} failed={failed} target={target:x?} held={held:x?} held_pending={:x?} held_stale={:?} incoming={incoming:x?} incoming_pending={:x?} incoming_stale={:?} data={data:x?} shader={shader:x?} masks={masks:x?} blend={blend:#x} control={control:#x} event_seen={:x} map_seen={:x} watch={:x?} last_fill={:x?} events={:x?} skips={} last_skip={:x?}",
            held.map(pending), held.map(is_stale), incoming.map(pending), incoming.map(is_stale),
            writes.event_seen, writes.map_gen_seen, watch.range, watch.last_fill, watch.events, watch.skips, watch.last_skip,
        );
    }

    pub(in crate::gpu::native_frame::images) fn has_stale_carried_meta(&self) -> bool {
        self.refills.meta_writes.stale.len() != 0
    }

    /// A bind may follow a map or write event after a fill in this or an earlier frame.
    /// Quiet binds with pending or consumed fills only compare event and map generations.
    pub(in crate::gpu::native_frame::images) fn refresh_carried_meta(&mut self) {
        let w = &self.refills.meta_writes;
        if w.carried.is_empty() {
            return;
        }
        let kernel = KernelWriters;
        let writers: &dyn WriterProof = match w.writers.as_deref() {
            Some(writers) => writers,
            None => &kernel,
        };
        let now = self.freshness.fresh.stamp();
        if now != w.event_seen || writers.generation() != w.map_gen_seen {
            self.judge_carried_meta(now, false);
        }
    }

    /// Expire the spans named by events and the spans that lost host CPU write
    /// exclusion. Mapping changes recheck protected entries under one lock.
    pub(in crate::gpu::native_frame::images) fn meta_carried_flip(&mut self, now: u64) -> u64 {
        self.judge_carried_meta(now, true)
    }

    fn judge_carried_meta(&mut self, now: u64, flip: bool) -> u64 {
        if self.refills.meta_writes.carried.is_empty() {
            return 0;
        }
        let kernel = KernelWriters;
        let generation = match self.refills.meta_writes.writers.as_deref() {
            Some(writers) => writers.generation(),
            None => kernel.generation(),
        };
        let carried = std::mem::take(&mut self.refills.meta_writes.carried);
        if carried.len() > CARRIED_CAP {
            for c in &carried {
                self.drop_carried(c.lo, c.hi, None, "cap", Some(c.stamp), now);
            }
            let w = &self.refills.meta_writes;
            Self::fill_counts(&[], w.unproven_dropped, [w.watch_kept, w.watch_refused]);
            self.refills.meta_writes.carried_dropped.1 += carried.len() as u64;
            crate::info!("NFRAME LIVE dcc fills: {} carried fills are over the {CARRIED_CAP} cap, all dropped", carried.len());
            return carried.len() as u64;
        }
        let (mut kept, mut dropped) = (Vec::with_capacity(carried.len()), 0u64);
        let mut dependencies = None;
        for mut c in carried {
            if !flip && c.stamp == now && c.generation == generation {
                kept.push(c);
                continue;
            }
            let (lo, hi) = (c.lo, c.hi);
            if matches!(self.refills.meta.find(lo, hi), metaclear::Found::None)
                && !dependencies.get_or_insert_with(|| self.meta_held_ranges()).overlaps(lo, hi)
            {
                continue;
            }
            // An observed write invalidates a new fill too. Lack of CPU-writer
            // exclusion alone still ends its proof at the flip, unless its write-watch claim proves the CPU left it alone (`carried_watch`); the
            // event cuts below still apply to a fill the watch kept.
            if (flip || c.generation != generation) && let Proof::Unproven(reason) = c.proof {
                match self.carried_watch(&c) {
                    Ok((claim, map)) => {
                        c.watch = Some(claim);
                        c.generation = map;
                        self.refills.meta_writes.watch_kept += 1;
                    }
                    Err(cause) => {
                        if c.watch.is_some() { self.refills.meta_writes.watch_refused += 1 }
                        if cause == crate::mem::cell_watch::Refusal::Marked.name() {
                            self.claim_dating_line(&c, now);
                        }
                        self.drop_carried(lo, hi, Some(reason), cause, Some(c.stamp), now);
                        dropped += 1;
                        continue;
                    }
                }
            }
            let Some(cuts) = self.freshness.fresh.changed_parts(lo, hi, c.stamp) else {
                self.drop_carried(lo, hi, None, "history_lost", Some(c.stamp), now);
                dropped += 1;
                continue;
            };
            let taken = c.stamp;
            let c = Carried { stamp: c.stamp.max(now), ..c };
            let mut at = lo;
            for (start, end) in cuts {
                if at < start { kept.push(c.piece(at, start)); }
                self.drop_carried(start, end, None, "event_after_stamp", Some(taken), now);
                dropped += 1;
                at = end;
            }
            if at < hi { kept.push(c.piece(at, hi)); }
        }
        let w = &self.refills.meta_writes;
        let writers: &dyn WriterProof = match w.writers.as_deref() {
            Some(writers) => writers,
            None => &kernel,
        };
        let recheck = |c: &Carried| match c.proof {
            Proof::Protected(b) if c.generation != generation => Some(b),
            _ => None,
        };
        let backs: Vec<_> = kept.iter().filter_map(recheck).collect();
        if !backs.is_empty() {
            let mut current = writers.current(&backs).into_iter();
            let mut lost = Vec::new();
            let mut retained = Vec::with_capacity(kept.len());
            for mut c in kept {
                let Some(b) = recheck(&c) else {
                    retained.push(c);
                    continue;
                };
                c.generation = generation;
                if current.next() == Some(true) {
                    retained.push(c);
                    continue;
                }
                let mut at = c.lo;
                for (lo, hi) in writers.protected_parts(b) {
                    let start = c.lo + (lo - b.physical);
                    let end = c.lo + (hi - b.physical);
                    if at < start { lost.push((at, start)); }
                    retained.push(c.piece(start, end));
                    at = end;
                }
                if at < c.hi { lost.push((at, c.hi)); }
            }
            kept = retained;
            self.refills.meta_writes.proven_checks += 1;
            for (lo, hi) in lost {
                self.drop_carried(lo, hi, Some(why::FILL_CPU_WRITABLE), "writer_exposed", None, now);
                dropped += 1;
            }
        }
        let w = &mut self.refills.meta_writes;
        w.map_gen_seen = generation;
        w.event_seen = now;
        Self::fill_counts(&kept, w.unproven_dropped, [w.watch_kept, w.watch_refused]);
        w.carried = kept;
        w.carried_dropped.0 += dropped;
        dropped
    }

    /// The case of a DCC texture's first bind that took no clear, no plain or saved proof and no GPU producer of its bytes: which of the named paths
    /// its start hole `texture_dcc` stays on. Reads only the engine's own records of fills and writes (nothing from guest memory), once per texture made.
    pub(in crate::gpu::native_frame::images) fn dcc_unfilled_start(&self, s: &TextureSpec) -> DccStart {
        let Ok((lo, size)) = texture_dcc_meta(s) else { return DccStart::ExtentUnproven(metaclear::name::EXTENT_UNPROVEN) };
        let Some(hi) = lo.checked_add(size) else { return DccStart::ExtentUnproven(metaclear::name::EXTENT_UNPROVEN) };
        let w = &self.refills.meta_writes;
        // (Under carry a stale span is no fill and no refusal: the fill it stood for is gone from `refills.meta`, the case below says what is left.)
        if w.stale.overlaps(lo, hi) && !self.stand.carry {
            return DccStart::FillNotTaken(why::FILL_STALE);
        }
        match self.refills.meta.find(lo, hi) {
            metaclear::Found::Whole(f) => match metaclear::dcc_code(f.word).and_then(|code| planes::dcc_code_value(s, code)) {
                Err(refused) => DccStart::FillNotTaken(refused),
                // A fill of the exact extent is a clear; one of more bytes needs the placed image of a later bind (`held_dcc_clear`).
                Ok(_) => DccStart::FillNotTaken(crate::gpu::native_frame::images::name::TEXTURE_DCC_CLEAR),
            },
            metaclear::Found::Partial(_) => DccStart::FillNotTaken(crate::gpu::native_frame::images::name::TEXTURE_DCC_FILL_PARTIAL),
            metaclear::Found::None if w.unknown > 0 => DccStart::ProducerBooked(why::WRITER_UNKNOWN),
            metaclear::Found::None if w.touched.overlaps(lo, hi) => DccStart::ProducerBooked(why::DEVICE_WRITTEN),
            metaclear::Found::None => DccStart::NoFill,
        }
    }

    /// The first contents of a DCC texture whose metadata nothing of this engine wrote or filled (`DccStart::NoFill`) from the game's own bytes of that
    /// metadata (live only). No GPU command wrote or was booked to write a byte of it since boot and no command of unknown extent ran (`dcc_unfilled_start`),
    /// so the bytes are the game's CPU-side data, like the data bytes the opening upload reads (not a read of GPU-written memory; the arena's own read
    /// still refuses a byte a pending GPU write covers). `cpu_meta_word` reads them once, here, at creation; when they are one code the answer is the one a
    /// game fill of that word gets (`planes::dcc_word_start`: `metaclear::dcc_code`, `planes::dcc_code_value`): a clear of the code's value, or the plain
    /// upload for 0xFF; code 0x20 takes the clear words the game set on the writing target (`register_value`), else stays `texture_dcc_register_clear_unread`.
    /// Keys of more than one value and code 0x10 (comp to single) keep the hole `texture_dcc` until the owner rules (live17 OD1): one line names them
    /// (`dcc cpu_meta mixed ... codes=`). None: nothing taken, the hole stays and the line says why. The caller then holds the image like a carried fill
    /// (`meta_carry_note`), so a CPU write over the bytes later drops it (`cpu_marked`) and a later GPU writer stops this route (`touched`).
    /// Cost: once per DCC texture made with `NoFill`: one range query, one read of its metadata (4 KiB for 256x256, 0x48000 for 3840x2160 RGBA16F), one byte scan.
    pub(in crate::gpu::native_frame::images) fn cpu_meta_start(&mut self, arena: &dyn Arena, s: &TextureSpec) -> Option<planes::DccWordStart> {
        if !self.retirement.live_retire || !s.dcc || self.dcc_unfilled_start(s) != DccStart::NoFill {
            return None;
        }
        let register = self.register_value(s);
        match cpu_meta_word(arena, s) {
            Ok(word) => match planes::dcc_word_start(s, word, &register) {
                Ok(start) => Some(start),
                Err(why) if why == metaclear::name::DCC_COMP_TO_SINGLE => {
                    self.cpu_meta_line(s, "mixed", format!("codes={:#04x}", word & 0xFF));
                    self.first_read_mixed_line(s, format!("{:#04x}", word & 0xFF));
                    None
                }
                Err(why) => {
                    self.cpu_meta_line(s, "refused", format!("({why}, key {:#04x})", word & 0xFF));
                    None
                }
            },
            Err(CpuMetaRead::Mixed(codes)) => {
                let codes: Vec<String> = codes.iter().map(|c| format!("{c:#04x}")).collect();
                self.cpu_meta_line(s, "mixed", format!("codes={}", codes.join(",")));
                self.first_read_mixed_line(s, codes.join(","));
                None
            }
            Err(CpuMetaRead::Refused(why)) => {
                self.cpu_meta_line(s, "refused", format!("({why})"));
                None
            }
        }
    }

    /// `NFRAME LIVE dcc cpu_meta <mixed|refused|deferred> <base> <format> <w>x<h> <detail>`: once per texture and kind, 64 a session (`CPU_META_LINE_CAP`), then one
    /// line naming the cap. So the next live run counts the textures that keep `texture_dcc` for their metadata bytes. Kind `deferred`: the creating bind reads no
    /// texel, so the image is store-only and nothing is refused for these bytes (`DccStart::StoreOnly`); the detail is what `mixed` or `refused` would have said.
    fn cpu_meta_line(&mut self, s: &TextureSpec, kind: &'static str, detail: String) {
        let log = &mut self.refills.meta_writes.starts;
        // A bind that reads no texel makes the image store-only: nothing is refused for these bytes (`DccStart::StoreOnly`), the line says it was deferred.
        let kind = if log.deferring { "deferred" } else { kind };
        if !log.said.insert((s.t.base, kind)) {
            return;
        }
        if log.cpu_lines >= CPU_META_LINE_CAP {
            if log.cpu_lines == CPU_META_LINE_CAP {
                log.cpu_lines += 1;
                crate::info!("NFRAME LIVE dcc cpu_meta: {CPU_META_LINE_CAP} lines printed, later ones are not (cap)");
            }
            return;
        }
        log.cpu_lines += 1;
        crate::info!("NFRAME LIVE dcc cpu_meta {kind} {:#x} {:?} {}x{} {detail}", s.t.base, s.format, s.t.width, s.t.height);
    }

    /// G487 carry (`stand.carry`, live): the keys of a DCC texture whose creating bind the strict rule leaves the start hole `texture_dcc` for want of a proof. Asked by
    /// `texture_surface_of` only where `cpu_meta_start` took nothing, so every case the strict rule already takes is as it was. The proof that ended decides the route
    /// (`dcc_unfilled_start`, a stale span being no refusal under carry):
    /// * no fill, or a writer of unknown extent that was skipped or refused (`WRITER_UNKNOWN`: it never ran, so the memory is the CPU's): the game's own metadata bytes are
    ///   read once, as `cpu_meta_start` reads them, and decided by every key's meaning (`keys_of_bytes`): the clear codes, uncompressed, the register clear (0x20) and
    ///   comp to single (0x10), alone or mixed (the compose of `dcccompose.rs`: copies only, never a shader, never a CPU decode of texels);
    /// * a GPU command wrote or was booked to write the metadata (`DEVICE_WRITTEN`) or a fill covers part of it: the keys are on the device and a CPU read of them is NOT
    ///   NATIVE, so nothing is read and the data bytes stand as plain texels (the engine's own image holds the texels once it exists), counted `plain_unproven`;
    /// * a whole comp to single fill: every block takes the colour of its first texel (`uniform_single_compose`), no byte read, in every layout that has DCC.
    /// The read refused by the arena (a pending GPU write) falls to the second route. Refusals kept, each named in a `dcc keys` line: a key that is no code (a block the
    /// hardware compressed: no source gives its bits), 0x20 with no recorded writer or a writer of another format (AMD's own rule: the colour is in the writer's registers,
    /// and a block is read only after the fast clear eliminate pass), and a compose the device does not offer (`TRANSFER_SRC`/`TRANSFER_DST`, Vulkan formats). A layout whose
    /// keys cannot be placed takes the plain texels, counted `plain_unaddressed`. Cost: once per texture made with a missing proof: one range query, at most one read
    /// of its metadata and one pass over its tiles; nothing per draw.
    pub(in crate::gpu::native_frame::images) fn carry_keys_start(&mut self, arena: &dyn Arena, s: &TextureSpec) -> Option<CarryKeys> {
        if !self.stand.carry || !self.retirement.live_retire {
            return None;
        }
        let (lo, size) = texture_dcc_meta(s).ok()?;
        let hi = lo.checked_add(size)?;
        let case = self.dcc_unfilled_start(s);
        let (route, reason) = match case {
            DccStart::NoFill => (CarryRoute::Memory, case.case()),
            DccStart::ProducerBooked(cause) if cause == why::WRITER_UNKNOWN => (CarryRoute::Memory, cause),
            DccStart::ProducerBooked(cause) => (CarryRoute::Texels, cause),
            DccStart::FillNotTaken(cause) if cause == crate::gpu::native_frame::images::name::TEXTURE_DCC_FILL_PARTIAL => (CarryRoute::Texels, cause),
            DccStart::FillNotTaken(cause) if cause == metaclear::name::DCC_COMP_TO_SINGLE => (CarryRoute::Single, cause),
            _ => return None,
        };
        match route {
            CarryRoute::Texels => self.carry_finish(s, reason, Ok(KeysMade::Plain), false, "texels"),
            CarryRoute::Single => {
                let made = match dcc_shape(s) {
                    Some(shape) => uniform_single_compose(&shape, size).map(KeysMade::Compose),
                    None => Err((metaclear::name::EXTENT_UNPROVEN, String::new())),
                };
                self.carry_finish(s, reason, made, false, "single")
            }
            CarryRoute::Memory => {
                // The allocation starts at the 4 KiB block the address names; the keys of the walk lie from it (`texture_dcc_from_keys`).
                let base = dcckeymap::aligned_base(lo).min(lo);
                let len = hi - base;
                let mut keys = vec![0u8; usize::try_from(len).ok()?];
                match arena.read(GuestRange { base, len }, &mut keys) {
                    // A byte a GPU write covers, or none mapped: these keys are not the CPU's to read. The data bytes stand as plain texels, counted.
                    Err(_) => self.carry_finish(s, reason, Ok(KeysMade::Plain), false, "texels"),
                    Ok(()) => {
                        let made = self.keys_of_bytes(s, &keys, (lo - base) as usize, lo);
                        self.carry_finish(s, reason, made, true, "memory")
                    }
                }
            }
        }
    }

    /// The decision of `carry_keys_start` for `made`: the compose's scratch images are made (a device that does not offer the copies, or a full frame budget, is a named
    /// line and no keys), the route is counted, and the keys are returned. `held`: the bytes were read from the game's memory. `tag`: the route (`texels`, `single`, `memory`).
    fn carry_finish(&mut self, s: &TextureSpec, reason: &'static str, made: Result<KeysMade, (&'static str, String)>, held: bool, tag: &'static str) -> Option<CarryKeys> {
        let meta = texture_dcc_meta(s).ok();
        let (keys, held, how) = match made {
            Ok(KeysMade::Hole) => return None,
            Ok(keys) => {
                let how = match (&keys, tag) {
                    (KeysMade::Plain, "texels") => "plain_unproven",
                    (KeysMade::Plain, _) => "plain",
                    (KeysMade::Clear(_), _) => "clear",
                    (KeysMade::Compose(_), "single") => "single",
                    (KeysMade::Compose(_), _) => "compose",
                    (KeysMade::Hole, _) => return None,
                };
                (keys, held, how)
            }
            // A layout no key place is known for (a mode other than the one addrlib's table is copied for, a multisampled texture, a mip tail that is not one byte): the keys
            // cannot be placed, so the data bytes stand as plain texels, counted. (The place of other modes is addrlib's `GFX10_DCC_VAR_R_X` pattern, which `dcckeymap.rs`
            // does not hold yet.)
            Err((refusal, _)) if refusal == dcckeymap::MODE_UNADDRESSED || refusal == dcckeymap::TAIL_UNADDRESSED => (KeysMade::Plain, false, "plain_unaddressed"),
            Err((refusal, detail)) => {
                self.keys_line(s, meta, refusal, detail);
                return None;
            }
        };
        let scratches = match &keys {
            KeysMade::Compose(c) => match self.dcc_compose_prepare(s, c) {
                Ok(made) => Some(made),
                Err(refusal) => {
                    self.keys_line(s, meta, refusal, String::new());
                    return None;
                }
            },
            _ => None,
        };
        self.carry_note(s, reason, how);
        Some(CarryKeys { keys, why: reason, held, scratches })
    }

    /// One count for a route taken (`MetaWrites::retaken`, `DCC_KEYS_RETAKEN`) and one line per (texture, route), under `RETAKE_LINE_CAP`.
    fn carry_note(&mut self, s: &TextureSpec, reason: &'static str, how: &'static str) {
        DCC_KEYS_RETAKEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let w = &mut self.refills.meta_writes;
        *w.retaken.entry((reason, how)).or_insert(0) += 1;
        if !w.said.insert((s.t.base, how)) {
            return;
        }
        if w.retake_lines >= RETAKE_LINE_CAP {
            if w.retake_lines == RETAKE_LINE_CAP {
                w.retake_lines += 1;
                crate::info!("NFRAME LIVE dcc keys retaken: {RETAKE_LINE_CAP} lines printed, later ones are not (cap)");
            }
            return;
        }
        w.retake_lines += 1;
        crate::info!("NFRAME LIVE dcc keys retaken {:#x} {:?} {}x{} reason={reason} how={how}", s.t.base, s.format, s.t.width, s.t.height);
    }

    /// What the keys in `keys` say of the texture `s` (the decision of `texture_dcc_from_keys` for bytes already read, for the live route): `keys` are the bytes from the
    /// allocation's 4 KiB block to the end of the metadata, `skip` of them before the metadata's own address `lo`. A whole comp to single (0x10) is composed in every layout that
    /// has DCC (no key is placed, `dcckeymap::uniform_singles`); other keys are walked where addrlib's table places them (`dcckeymap::walk`: 64KB_R_X, one sample) and decided
    /// by key (`keys_decide`); a layout the walk does not place takes the answer of keys that are one byte throughout, else `MODE_UNADDRESSED`. Pure.
    fn keys_of_bytes(&self, s: &TextureSpec, keys: &[u8], skip: usize, lo: u64) -> Result<KeysMade, (&'static str, String)> {
        let Some(body) = keys.get(skip..).filter(|b| !b.is_empty()) else { return Err((metaclear::name::EXTENT_UNPROVEN, String::new())) };
        let first = body[0];
        let uniform = body.iter().all(|&b| b == first);
        let register = self.register_value(s);
        if uniform && first == 0x10 {
            let shape = dcc_shape(s).ok_or((metaclear::name::EXTENT_UNPROVEN, String::new()))?;
            let size = texture_dcc_meta(s).map_err(|refusal| (refusal, String::new()))?.1;
            return uniform_single_compose(&shape, size).map(KeysMade::Compose);
        }
        match dcc_shape(s) {
            Some(shape) => match dcckeymap::walk(&shape, keys, dcckeymap::pipe_xor(lo)) {
                Ok(walked) => keys_decide(s, &shape, &walked, &register),
                Err(dcckeymap::MODE_UNADDRESSED) if uniform => uniform_rule(s, first, &register),
                Err(refusal) => Err((refusal, String::new())),
            },
            None if uniform => uniform_rule(s, first, &register),
            None => Err((dcckeymap::MODE_UNADDRESSED, String::new())),
        }
    }

    /// After the texture of `carry_keys_start`'s keys was made plain from the game's bytes: the compose over it (`texture_dcc_compose_apply`; nothing for other keys). A
    /// failure leaves the texture a hole named `texture_dcc` and is the caller's refusal.
    pub(in crate::gpu::native_frame::images) fn carry_keys_apply(&mut self, io: &mut Io<'_>, base: u64, k: &mut CarryKeys) -> Result<(), &'static str> {
        let scratches = k.scratches.take();
        self.texture_dcc_compose_apply(io, base, &k.keys, scratches)
    }

    /// The texture was not made: the compose's scratch images go back (`dcc_compose_abandon`).
    pub(in crate::gpu::native_frame::images) fn carry_keys_abandon(&mut self, k: CarryKeys) {
        if let Some(scratches) = k.scratches {
            self.dcc_compose_abandon(scratches);
        }
    }

    /// The one line of a DCC texture's first bind: which case gave it its first contents (`DccStart`). Once per texture and case, 128 a session, then
    /// one line naming the cap; the pair is recorded for every engine, the line is printed by the live engine only. A texture whose start waits on a
    /// command that booked its metadata (`DccStart::booked`, `dcc_booker`) names it (` booked_by gfx#2043`; `cp` for the CP), and that command is kept for the
    /// census (`dcc_booked_by`). `bind` (the creating bind, when the caller has it) adds what the bind did, so a run shows which producers are stores
    /// and which read: ` bind=<storage|sampled> uses=s<0|1>g<0|1>f<0|1>st<0|1>o<0|1> forms=<hex> view=<base level>..<last level> by <creating command>`
    /// (the live twin of the run-all line "storage view made ..."). A start that is no longer a booked one drops the texture's stale booker entry.
    pub(in crate::gpu::native_frame::images) fn dcc_start_note(&mut self, s: &TextureSpec, start: DccStart) {
        self.dcc_start_note_bind(s, start, None);
    }

    /// [`NativeImages::dcc_start_note`] with the creating bind's facts.
    pub(in crate::gpu::native_frame::images) fn dcc_start_note_bind(&mut self, s: &TextureSpec, start: DccStart, bind: Option<StartBind>) {
        let live = self.retirement.live_retire;
        let booker = if live && start.booked() { self.dcc_booker(s) } else { None };
        let log = &mut self.refills.meta_writes.starts;
        match booker {
            Some(cmd) => {
                if log.booked_by.len() >= BOOKED_BY_CAP && !log.booked_by.contains_key(&s.t.base) {
                    log.booked_by.clear();
                }
                log.booked_by.insert(s.t.base, cmd);
            }
            // The texture was remade with a start that waits on no booked command: the earlier booker is not its writer any more.
            None if !start.booked() => {
                log.booked_by.remove(&s.t.base);
            }
            None => {}
        }
        if !log.said.insert((s.t.base, start.case())) || !live {
            return;
        }
        if log.lines >= START_LINE_CAP {
            if log.lines == START_LINE_CAP {
                log.lines += 1;
                crate::info!("NFRAME LIVE dcc first bind: {START_LINE_CAP} lines printed, later ones are not (cap)");
            }
            return;
        }
        log.lines += 1;
        let at = texture_dcc_meta(s).map_or(String::new(), |(lo, size)| format!(" meta {lo:#x}+{size:#x}"));
        let booked = booker.map_or(String::new(), |cmd| format!(" booked_by {}", crate::gpu::native_frame::compute::cmd_name(cmd)));
        let did = bind.map_or(String::new(), |b| b.text());
        crate::info!("NFRAME LIVE dcc first bind {:#x} {:?} {}x{} lv{} sw {}{at}: {} ({}){booked}{did}",
            s.t.base, s.format, s.t.width, s.t.height, s.levels, s.t.sw_mode, start.case(), start.detail());
    }

    /// `NFRAME LIVE dcc first read mixed <base> <format> <w>x<h> codes=<distinct> by <cmd>`: a creating bind that truly reads texels (`reads_texels`) of a DCC
    /// texture whose metadata no GPU command wrote since boot (`NoFill`) found keys that are not one clear code (mixed, or comp to single). The one place a
    /// `texture_dcc` start hole can still come from a texel read; the line and its count (`first_read_mixed_count`) say whether it exists in a run at all.
    /// Once per texture, 64 a session. Nothing is decoded here.
    fn first_read_mixed_line(&mut self, s: &TextureSpec, codes: String) {
        let cmd = crate::gpu::native_frame::compute::cmd_name(self.contents.ledger.cmd);
        let log = &mut self.refills.meta_writes.starts;
        if log.deferring || !log.first_read_seen.insert(s.t.base) {
            return;
        }
        log.first_read_mixed += 1;
        if log.first_read_lines >= FIRST_READ_LINE_CAP {
            if log.first_read_lines == FIRST_READ_LINE_CAP {
                log.first_read_lines += 1;
                crate::info!("NFRAME LIVE dcc first read mixed: {FIRST_READ_LINE_CAP} lines printed, later ones are not (cap)");
            }
            return;
        }
        log.first_read_lines += 1;
        crate::info!("NFRAME LIVE dcc first read mixed {:#x} {:?} {}x{} codes={codes} by {cmd}", s.t.base, s.format, s.t.width, s.t.height);
    }

    /// The textures counted by `first_read_mixed_line` so far.
    pub(in crate::gpu::native_frame::images) fn first_read_mixed_count(&self) -> u32 {
        self.refills.meta_writes.starts.first_read_mixed
    }

    /// The command that booked (refused or skipped) the metadata of the texture `s`, for a `ProducerBooked` start: the newest command whose booked range
    /// meets its metadata (`MetaWrites::booked`), or, when a command of unknown extent ran (`WRITER_UNKNOWN`), the first such command. None: no record
    /// (the record is bounded, `BOOKED_CAP`). The key is the ledger's (`compute::cmd_name`); `u64::MAX` is the CP. Cost: one walk of at most `BOOKED_CAP`
    /// records, once per texture made with this start.
    pub(in crate::gpu::native_frame::images) fn dcc_booker(&self, s: &TextureSpec) -> Option<u64> {
        let (lo, size) = texture_dcc_meta(s).ok()?;
        let hi = lo.checked_add(size)?;
        let w = &self.refills.meta_writes;
        if w.unknown > 0 { w.first_unknown_cmd } else { w.booked.iter().rev().find(|b| b.0 < hi && lo < b.1).map(|b| b.2) }
    }

    /// The command a `no_fill_producer_booked` texture at `base` waited on when it was made (`dcc_start_note`): the writer the census links the texture to.
    pub(in crate::gpu::native_frame::images) fn dcc_booked_by(&self, base: u64) -> Option<u64> {
        self.refills.meta_writes.starts.booked_by.get(&base).copied()
    }

    /// A GPU command wrote, or was booked to write (refused or skipped), the guest range `[lo, hi)`. Live engine only: a replay run keeps nothing.
    /// The command (the ledger's current one) is kept with the range (`dcc_booker`).
    pub(in crate::gpu::native_frame::images) fn meta_writes_note(&mut self, lo: u64, hi: u64) {
        if self.retirement.live_retire {
            let cmd = self.contents.ledger.cmd;
            let w = &mut self.refills.meta_writes;
            w.touched.add(lo, hi);
            if lo < hi {
                match w.booked.last_mut() {
                    Some(last) if last.2 == cmd && lo <= last.1 && last.0 <= hi => {
                        last.0 = last.0.min(lo);
                        last.1 = last.1.max(hi);
                    }
                    _ => {
                        if w.booked.len() >= BOOKED_CAP {
                            w.booked.drain(..BOOKED_CAP / 2);
                        }
                        w.booked.push((lo, hi, cmd));
                    }
                }
            }
        }
    }

    /// fixlive5e: a recorded dispatch's stores, proven by `compute/overwrite.rs::done_with` (the store proof's rectangles of level `level` of the image at
    /// `base`, the ones `refill_overwritten` takes), went through the DCC T# `words`. A store through a DCC T# rewrites the keys of the blocks it writes
    /// (the bind already books it a writer of the keys, `meta_writes_note`), so a carried fill no longer says what the keys of a cell it covers whole
    /// are: the carried record over that cell's metadata is retired, not left for a flip to make stale (pm11gi second L1794-1795, L1986). Retired: the
    /// whole metadata once every level and layer was covered since a fill last named it, before that each covered cell's own bytes
    /// (`superseded_parts`). The fill outside stays carried and judged. Nothing retires for a cell covered in part, compression off, a span the T# does
    /// not bound or that is not the image's held one, a write of unknown cells or alias debt on the image, metadata another held image shares, a fill
    /// still pending over the span, or a carried fill a CPU event named since its stamp (`meta_superseded`). Cost: one emptiness test while no fill is
    /// carried; else one T# decode, one record lookup, a walk of the held images, one cover walk and per level one DCC chain until the image is whole.
    pub(in crate::gpu::native_frame::images) fn store_proved_dcc_overwrite(&mut self, words: &[u32; 8], base: u64, level: u32, rects: &dyn Fn() -> Vec<(u32, CoverRect)>) {
        if !self.retirement.live_retire || words[6] & DCC_ENABLE == 0
            || (self.refills.meta_writes.carried.is_empty() && self.refills.meta_writes.stale.len() == 0)
        {
            return;
        }
        let Ok(s) = texture_spec(words) else { return };
        let Some((lo, hi)) = texture_dcc_meta(&s).ok().and_then(|(lo, len)| Some((lo, lo.checked_add(len)?))) else { return };
        if s.t.base != base || s.base_level != level || lo >= hi
            || !(self.refills.meta_writes.carried.iter().any(|c| c.lo < hi && lo < c.hi) || self.refills.meta_writes.stale.overlaps(lo, hi))
        {
            return;
        }
        let Some(e) = self.active.surfaces.get(&base) else { return };
        let shape = (e.levels.max(1), e.layers.max(1));
        if e.volume || !e.aspect.contains(vk::ImageAspectFlags::COLOR) || !e.dcc || e.stale || e.incomplete || e.prior_shape_wrote
            || shape != (s.levels.max(1), s.layers.max(1))
            || self.meta_span(base, e).is_some_and(|held| held != (lo, hi))
            || e.range.is_some_and(|(data, len)| data < hi && lo < data.saturating_add(len))
            || self.refills.refill.stale.get(&base).is_some_and(|rec| rec.all || !rec.alias.is_empty() || !rec.alias_only.is_empty())
            || !matches!(self.refills.meta.find(lo, hi), metaclear::Found::None)
        {
            return;
        }
        // Keys another held image (active, or parked at any base) reads still depend on the fill.
        let parked = self.contents.parked.iter().flat_map(|(&b, images)| images.iter().map(move |image| (b, &image.e)));
        let mut others = self.active.surfaces.iter().filter(|&(&b, _)| b != base).map(|(&b, image)| (b, image)).chain(parked);
        if others.any(|(b, other)| self.meta_span(b, other).is_some_and(|(a, z)| a < hi && lo < z)) {
            return;
        }
        let Some(extent) = self.refill_overwrite_extent_with::<false>(base, level, &mut |_, _| {}) else { return };
        let (first, count) = (s.base_layer, s.view_layers.max(1));
        let covered: Vec<u32> = super::refill_overwrite::covered_layers(extent, &rects()).into_iter()
            .filter(|&y| y >= first && y - first < count && y < shape.1)
            .collect();
        if covered.is_empty() {
            return;
        }
        // (Held before the stamp, as a fill's: `meta_carry_note`.)
        self.freshness.fresh.hold();
        let since = self.freshness.fresh.stamp();
        let w = &mut self.refills.meta_writes;
        if w.superseding.len() >= SUPERSEDING_CAP && !w.superseding.contains_key(&base) {
            w.superseding.clear();
        }
        let start = || Superseding { span: (lo, hi), shape, cells: BTreeSet::new(), since };
        let record = w.superseding.entry(base).or_insert_with(start);
        if record.span != (lo, hi) || record.shape != shape {
            *record = start();
        }
        record.cells.extend(covered.into_iter().map(|y| (level, y)));
        let since = record.since;
        let parts = if record.cells.len() as u64 == u64::from(shape.0) * u64::from(shape.1) {
            w.superseding.remove(&base);
            vec![(lo, hi)]
        } else {
            match superseded_parts(&s, shape, &record.cells, lo, hi) {
                Some(parts) if !parts.is_empty() => parts,
                _ => return,
            }
        };
        let first_retirement = self.refills.meta_writes.superseded == 0;
        if self.meta_superseded(&parts, base) != 0 && first_retirement {
            crate::info!("NFRAME LIVE dcc fills: first carried fill over {lo:#x}..{hi:#x} retired by a whole store of {base:#x} level {level} ({} parts)", parts.len());
        }
        let first_stale = self.refills.meta_writes.stale_retired == 0;
        if self.stale_superseded(&parts, base, since) != 0 && first_stale {
            crate::info!("NFRAME LIVE dcc fills: first stale span over {lo:#x}..{hi:#x} rewritten by a whole store of {base:#x} level {level} ({} parts)", parts.len());
        }
    }

    /// fill82: the raster form of `store_proved_dcc_overwrite`. The opening draw of a recorded colour pass proved every texel of the target's cell
    /// `(level, layer)` (`record_color_stores`: `color_pass::End::first_cover` kept as a rectangle over the level's whole extent, a DONT_CARE load with
    /// every channel written, the proof the ledger's cover takes). The CB writes the keys of every block it writes, so a carried fill no longer says
    /// what that cell's keys are. Before this a raster overwrite never retired a fill or a stale span, only a compute store did: a held target on
    /// CPU-writable memory went stale at the flip and every later bind of it was refused (pm11li-first L4307, 10c1250000, origin frame 42 at frame 444).
    /// The cells go in the stores' record (`superseding`); the metadata the bind gave the target retires once every level and layer was covered since a
    /// fill last named it (never in part: a target has no T# to place one level's keys). The store's refusals hold: no metadata span, compression off,
    /// data over the keys, alias debt, a pending fill, another held image on the keys, a CPU event since a carried fill's stamp (`meta_superseded`).
    /// A refused or skipped draw never reaches here; HTILE is not touched. Cost: one emptiness test while no fill is carried and nothing is stale.
    pub(in crate::gpu::native_frame::images) fn target_proved_dcc_overwrite(&mut self, base: u64, level: u32, layer: u32) {
        if !self.retirement.live_retire
            || (self.refills.meta_writes.carried.is_empty() && self.refills.meta_writes.stale.len() == 0)
        {
            return;
        }
        let Some(e) = self.active.surfaces.get(&base) else { return };
        let Some((lo, hi)) = self.meta_span(base, e) else { return };
        let shape = (e.levels.max(1), e.layers.max(1));
        if lo >= hi || level >= shape.0 || layer >= shape.1
            || e.volume || !e.aspect.contains(vk::ImageAspectFlags::COLOR) || !e.dcc || e.stale || e.incomplete || e.prior_shape_wrote
            || !(self.refills.meta_writes.carried.iter().any(|c| c.lo < hi && lo < c.hi) || self.refills.meta_writes.stale.overlaps(lo, hi))
            || e.range.is_some_and(|(data, len)| data < hi && lo < data.saturating_add(len))
            || self.refills.refill.stale.get(&base).is_some_and(|rec| rec.all || !rec.alias.is_empty() || !rec.alias_only.is_empty())
            || !matches!(self.refills.meta.find(lo, hi), metaclear::Found::None)
        {
            return;
        }
        let parked = self.contents.parked.iter().flat_map(|(&b, images)| images.iter().map(move |image| (b, &image.e)));
        let mut others = self.active.surfaces.iter().filter(|&(&b, _)| b != base).map(|(&b, image)| (b, image)).chain(parked);
        if others.any(|(b, other)| self.meta_span(b, other).is_some_and(|(a, z)| a < hi && lo < z)) {
            return;
        }
        self.freshness.fresh.hold();
        let since = self.freshness.fresh.stamp();
        let w = &mut self.refills.meta_writes;
        if w.superseding.len() >= SUPERSEDING_CAP && !w.superseding.contains_key(&base) {
            w.superseding.clear();
        }
        let start = || Superseding { span: (lo, hi), shape, cells: BTreeSet::new(), since };
        let record = w.superseding.entry(base).or_insert_with(start);
        if record.span != (lo, hi) || record.shape != shape {
            *record = start();
        }
        record.cells.insert((level, layer));
        if record.cells.len() as u64 != u64::from(shape.0) * u64::from(shape.1) {
            return;
        }
        let since = record.since;
        w.superseding.remove(&base);
        let parts = [(lo, hi)];
        let first_retirement = self.refills.meta_writes.superseded == 0;
        if self.meta_superseded(&parts, base) != 0 && first_retirement {
            crate::info!("NFRAME LIVE dcc fills: first carried fill over {lo:#x}..{hi:#x} retired by whole raster passes over {base:#x}");
        }
        let first_stale = self.refills.meta_writes.stale_retired == 0;
        if self.stale_superseded(&parts, base, since) != 0 && first_stale {
            crate::info!("NFRAME LIVE dcc fills: first stale span over {lo:#x}..{hi:#x} rewritten by whole raster passes over {base:#x}");
        }
    }

    /// The same covered keys `meta_superseded` retires, for spans whose carried fill was already dropped: a store through the image's DCC T# that rewrote
    /// every key of a part after the drop leaves the part's keys the store's own, so the dropped fill's contents no longer are what a read of them waits
    /// on, and the stale mark over the part ends (never over bytes the store did not cover). The held image is the store's recorded result; the proof is
    /// the one `store_proved_dcc_overwrite` already took (every cell whole, same held keys, no alias debt, no fill pending, no other image on the keys).
    /// path86: the covers are versioned. `since` is the record's oldest cover: a CPU event over a part after it (or a table that lost that history)
    /// may have rewritten keys a cover already wrote, so nothing retires and the record over the span starts over (a new whole cover after the event
    /// retires it). Returns the parts retired.
    fn stale_superseded(&mut self, parts: &[(u64, u64)], base: u64, since: u64) -> u64 {
        if !parts.iter().any(|&(a, b)| self.refills.meta_writes.stale.overlaps(a, b)) {
            return 0;
        }
        let fresh = &self.freshness.fresh;
        if !parts.iter().all(|&(a, b)| fresh.changed_parts(a, b, since).is_some_and(|cuts| cuts.is_empty())) {
            self.refills.meta_writes.superseding.remove(&base);
            self.refills.meta_writes.probe_note(parts[0].0, parts[parts.len() - 1].1, "stale-cover-outdated", Some(base));
            return 0;
        }
        let w = &mut self.refills.meta_writes;
        let mut retired = 0u64;
        for &(a, b) in parts {
            if w.stale.overlaps(a, b) {
                w.stale.remove(a, b);
                retired += 1;
            }
        }
        if retired != 0 {
            w.stale_retired += retired;
            for &(a, b) in parts {
                w.probe_note(a, b, "stale-superseded", Some(base));
            }
        }
        retired
    }

    /// Retire the carried fills over `parts` (metadata a proven store rewrote) with no stale mark; the fill outside each part stays carried and judged.
    /// Nothing retires when a CPU event named a carried fill over a part since its stamp or the table lost that history (the flip judges it then), or
    /// when the pieces would pass `CARRIED_CAP`. Returns the carried pieces retired.
    fn meta_superseded(&mut self, parts: &[(u64, u64)], base: u64) -> u64 {
        let over = |c: &Carried, &(a, b): &(u64, u64)| c.lo < b && a < c.hi;
        let fresh = &self.freshness.fresh;
        let w = &self.refills.meta_writes;
        let written = w.carried.iter().any(|c| parts.iter().filter(|p| over(c, *p)).any(|&(a, b)| {
            fresh.changed_parts(c.lo.max(a), c.hi.min(b), c.stamp).is_none_or(|cuts| !cuts.is_empty())
        }));
        if written {
            return 0;
        }
        let (mut kept, mut retired) = (Vec::with_capacity(w.carried.len() + 2), 0u64);
        for &c in &w.carried {
            let mut pieces = vec![c];
            for p in parts {
                let (a, b) = *p;
                if !pieces.iter().any(|q| over(q, p)) {
                    continue;
                }
                pieces = pieces.into_iter().flat_map(|q| {
                    if !over(&q, p) {
                        return vec![q];
                    }
                    retired += 1;
                    let mut out = Vec::with_capacity(2);
                    if q.lo < a { out.push(q.piece(q.lo, a)); }
                    if b < q.hi { out.push(q.piece(b, q.hi)); }
                    out
                }).collect();
            }
            kept.extend(pieces);
        }
        if retired == 0 || kept.len() > CARRIED_CAP {
            return 0;
        }
        for &(a, b) in parts {
            self.refills.meta_writes.probe_note(a, b, "superseded", Some(base));
            self.meta_reset_over(a, b);
        }
        let w = &mut self.refills.meta_writes;
        Self::fill_counts(&kept, w.unproven_dropped, [w.watch_kept, w.watch_refused]);
        w.carried = kept;
        w.superseded += retired;
        retired
    }

    // Snapshot the cells the failed plan would actually refill. No new arena
    // queries: a live read can prune in-flight writes. No re-evaluation of the
    // decision. A fill observation does not prove an ordered, completed write.
    #[cold]
    pub(super) fn probe_unordered_plan(&self, base: u64, e: &Entry, rec: &super::Record,
        plan: &super::Plan, failed: u32, lo: u64, stride: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(p) = &self.refills.meta_writes.probe else { return };
        if p.home_reports.load(Relaxed) >= 24 || p.home_reports.fetch_add(1, Relaxed) >= 24 { return; }
        let l = &self.contents.ledger;
        let cmd = crate::gpu::native_frame::compute::cmd_name(l.cmd);
        let reader = super::super::super::live::dcc_probe_reader();
        let map = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
        for c in plan.cells.iter().take(4) {
            let start = lo + u64::from(c.layer) * stride;
            let (a, z) = (start + c.window.0, start + c.window.1);
            if a >= z { continue; }
            let (homes, more) = l.homes.trace_sample(a, z);
            let declarations: Vec<_> = homes.iter().filter_map(|&(_, _, h, stamp)| {
                if h != crate::gpu::native_frame::images::ledger::Home::Arena { return None; }
                let decl = p.arena.iter().rev().find(|r| r.0 == stamp);
                Some((stamp, decl))
            }).collect();
            let key = (base, c.level, c.layer);
            let stamp = if e.volume { l.latest.get(&base) } else { l.latest_layer.get(&(base, c.layer)) };
            let alias = rec.alias.get(rec.alias.partition_point(|s| s.1 <= a)).filter(|s| s.0 < z);
            let byte = self.fill_over(a, z);
            let word = self.refills.meta.find(a, z);
            let events = p.history(a, z);
            crate::info!("NFRAME LIVE home_plan {cmd} reader={reader:x?} base={base:#x} format={:?} failed_layer={failed} cells={} cell=({}, {}) window={a:#x}..{z:#x} route={:?} stamp={stamp:x?} recorded={} full={} refused={} dropped={} voided={} alias={alias:x?} alias_only={} map={map:x} homes={homes:x?} more_homes={more} declarations={declarations:x?} byte_fill={byte:x?} word_fill={word:x?} events={events}",
                e.format, plan.cells.len(), c.level, c.layer, c.route, l.recorded.contains(&key), l.cover_full(&key),
                l.refused.contains(&key), l.dropped.contains(&key), self.refills.voided.overlaps(a, z), rec.alias_only.contains(&(c.level, c.layer)));
        }
    }

    #[cold]
    pub(super) fn probe_unordered_texture(&self, base: u64, t: &[u32; 8], write: bool, uses: ImageUses) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(p) = &self.refills.meta_writes.probe else { return };
        if p.bind_reports.load(Relaxed) >= 24 || p.bind_reports.fetch_add(1, Relaxed) >= 24 { return; }
        let cmd = crate::gpu::native_frame::compute::cmd_name(self.contents.ledger.cmd);
        crate::info!("NFRAME LIVE home_texture {cmd} base={base:#x} write={write} uses={uses:x?} t={t:08x?}");
    }

    #[cold]
    pub(in crate::gpu::native_frame::images) fn probe_compressed(
        &self, arena: &dyn Arena, base: u64, e: &Entry, rec: &super::Record, want: &[(u32, u32)], write: bool,
    ) {
        let Some(probe) = &self.refills.meta_writes.probe else { return };
        use std::sync::atomic::Ordering::Relaxed;
        let watch = probe.refill_watch.as_ref().and_then(|w| w.selected_frame(base, &crate::gpu::FRAMES).map(|frame| (w, frame)));
        if watch.is_none() && (probe.reported.load(Relaxed) >= 64 || probe.reported.fetch_add(1, Relaxed) >= 64) { return; }
        let cmd = crate::gpu::native_frame::compute::cmd_name(self.contents.ledger.cmd);
        let cell = want.iter().copied().find(|c| !rec.alias_only.contains(c)).or_else(|| want.first().copied());
        let span = cell.and_then(|(l, y)| e.cell_span(l, y));
        if let Some((watch, frame)) = watch {
            let alias = span.and_then(|(lo, hi)| rec.alias.iter().find(|a| a.0 < hi && lo < a.1));
            let ledger = &self.contents.ledger;
            let data_homes = span.map(|(lo, hi)| ledger.homes.trace_sample(lo, hi));
            let layer = cell.map(|(mip, layer)| {
                let key = (base, mip, layer);
                (ledger.latest_layer.get(&(base, layer)), ledger.recorded.contains(&key),
                    ledger.cover_full(&key), ledger.pending_color_store(key))
            });
            let metadata = self.meta_span(base, e);
            let meta_home = metadata.map(|(lo, hi)| ledger.homes.trace_sample(lo, hi));
            // Only a current receipt for the entire metadata span can report a
            // uniform ordered word. This is observation, never a refill proof.
            let ordered_word = metadata.and_then(|(lo, hi)| {
                let epoch = arena.clip_epoch()?;
                let stamp = ledger.homes.single_arena_stamp(lo, hi)?;
                let word = arena.ordered_arena_word(GuestRange { base: lo, len: hi.checked_sub(lo)? }, stamp)?;
                (arena.clip_epoch() == Some(epoch)).then_some((stamp, word))
            });
            crate::info!("NFRAME LIVE dcc_watch compressed {cmd} frame={frame} base={base:#x} image={:?} write={write} cell={cell:?} span={span:x?} wanted={} all={} alias={alias:x?} alias_only={} never={} layer_stamp_recorded_full_pending={layer:x?} data_homes={data_homes:x?} metadata={metadata:x?} meta_home={meta_home:x?} pending={:x?} stale={:?} plain={} cleared={} watch={:x?} ordered_word={ordered_word:x?} last_fill={:x?} events={:x?} skips={} last_skip={:x?}",
                e.image, want.len(), rec.all, cell.is_some_and(|c| rec.alias_only.contains(&c)),
                cell.is_some_and(|c| rec.never.contains(&c)), metadata.map(|(lo, hi)| self.refills.meta.find(lo, hi)),
                metadata.map(|(lo, hi)| self.carried_stale_overlap(lo, hi)), self.meta_plain_of(base, e),
                self.meta_cleared(base), watch.range, watch.last_fill, watch.events, watch.skips, watch.last_skip);
            return;
        }
        let data = span.map(|(lo, hi)| probe.history(lo, hi));
        let meta = self.meta_span(base, e).map(|(lo, hi)| (lo, hi, self.refills.meta.find(lo, hi), probe.history(lo, hi)));
        let alias = span.and_then(|(lo, hi)| rec.alias.iter().find(|a| a.0 < hi && lo < a.1));
        crate::info!("NFRAME LIVE dcc_probe compressed {cmd} base={base:#x} {}x{} {:?} write={write} cell={cell:?} span={span:x?} wanted={} all={} alias={alias:x?} alias_only={} never={} plain={} cleared={} data={data:?} meta={meta:x?}",
            e.width, e.height, e.format, want.len(), rec.all, cell.is_some_and(|c| rec.alias_only.contains(&c)),
            cell.is_some_and(|c| rec.never.contains(&c)), self.meta_plain_of(base, e), self.meta_cleared(base));
    }

    /// A GPU command of unknown extent ran (it may have written anywhere). Live engine only.
    pub(in crate::gpu::native_frame::images) fn meta_writes_unknown(&mut self) {
        if self.retirement.live_retire {
            let (frame, cmd) = (self.contents.frame_no, self.contents.ledger.cmd);
            let w = &mut self.refills.meta_writes;
            w.unknown = w.unknown.saturating_add(1);
            w.first_unknown_frame.get_or_insert(frame);
            w.first_unknown_cmd.get_or_insert(cmd);
        }
    }

    /// A write of unknown extent (`ImageStore::memory_write_unknown`), or, with `reach`, of commands that could have written only those spans
    /// (`memory_write_unknown_reach`: every unknown cause of the call had a bounded reach, `Unrun::unbounded` is 0). The legacy cache
    /// still drops its summaries because a virtual range alone does not describe every physical alias. A's history uses H's projected cuts.
    ///
    /// The held metadata (fills in `refills.meta`, what the engine knows of each surface's metadata in `meta_states`) follows the same rule as a recorded
    /// write over the bytes (`void_memory`): with a bounded reach, only the bytes the reach meets, or a physical alias of the reach in this map generation
    /// (`WriterProof::aliases_of`, the projection the history uses), end. A fill the reach cannot have written stays held. A write that may have reached
    /// anywhere (`None`), or whose aliases cannot be proven, ends every held fill as before, and raises `unknown` only when unbounded.
    pub(in crate::gpu::native_frame::images) fn void_unknown_writes(&mut self, reach: Option<&RangeSet>) {
        for e in self.active.surfaces.values_mut() {
            e.stencil_absorbed = false;
            if e.stencil.is_some_and(|(lo, len)| reach.is_none_or(|spans| spans.overlaps(lo, lo.saturating_add(len)))) {
                e.invalidate_stencil_copy();
            }
        }
        self.stencil_meta_forget(None);
        self.refills.fills.clear();
        let aliases = reach.and_then(|spans| self.reach_aliases(spans));
        match (&aliases, reach) {
            (Some(aliases), Some(spans)) => self.bounded_meta_cut(spans, aliases),
            _ => {
                self.refills.meta_writes.probe_note(0, u64::MAX, if reach.is_some() { "bounded-reset-all" } else { "unbounded-reset-all" }, None);
                if reach.is_some() && self.retirement.live_retire {
                    self.refills.meta_writes.bounded.whole += 1;
                }
                self.refills.meta = metaclear::Pending::default();
                self.meta_reset_all();
            }
        }
        match reach {
            Some(spans) => {
                spans.spans().for_each(|(lo, hi)| {
                    self.refills.meta_writes.probe_note(lo, hi, "bounded-reach", None);
                    self.meta_writes_note(lo, hi);
                });
                // A physical alias of the reach was written too: a texture over it is booked as the reach's is.
                for &(lo, hi) in aliases.iter().flatten() {
                    self.refills.meta_writes.probe_note(lo, hi, "bounded-alias", None);
                    self.meta_writes_note(lo, hi);
                }
            }
            None => self.meta_writes_unknown(),
        }
        self.invalidate_unknown_depth_writes();
        self.invalidate_unknown_color_writes();
        self.drop_all_lends();
        self.dcc_unknown_write();
    }

    /// The guest spans that are another view of the physical bytes under the spans of `reach`, in the map generation now: None when any span's views cannot be
    /// proven (`WriterProof::aliases_of`). Cost: one memory manager lock per span, on the refusal path only (a command skipped with a bounded reach).
    fn reach_aliases(&self, reach: &RangeSet) -> Option<Vec<(u64, u64)>> {
        // A replay run drops its fills at each frame start and is judged by its own rules: it keeps the whole drop.
        if !self.retirement.live_retire {
            return None;
        }
        let kernel = KernelWriters;
        let writers: &dyn WriterProof = match self.refills.meta_writes.writers.as_deref() {
            Some(w) => w,
            None => &kernel,
        };
        let mut out = Vec::new();
        for (lo, hi) in reach.spans() {
            out.extend(writers.aliases_of(lo, hi)?);
        }
        out.sort_unstable();
        out.dedup();
        Some(out)
    }

    /// The cut of a bounded unknown write: the held fills and metadata states over the reach and its aliases end (as `void_memory` ends them over a recorded
    /// write), the ones elsewhere stay. One capped line says how many of each.
    fn bounded_meta_cut(&mut self, reach: &RangeSet, aliases: &[(u64, u64)]) {
        let cut: Vec<(u64, u64)> = reach.spans().chain(aliases.iter().copied()).collect();
        let met: usize = cut.iter().map(|&(lo, hi)| self.refills.meta.runs_meeting(lo, hi).len()).sum();
        for &(lo, hi) in &cut {
            self.refills.meta.subtract(lo, hi);
            self.meta_reset_over(lo, hi);
        }
        let kept = self.refills.meta.len();
        let b = &mut self.refills.meta_writes.bounded;
        b.cuts += 1;
        b.kept += kept as u64;
        b.met += met as u64;
        if (kept > 0 || met > 0) && b.lines < BOUNDED_LINE_CAP {
            b.lines += 1;
            crate::info!("NFRAME LIVE dcc fills: bounded unknown write kept {kept} held fill pieces and cut {met} the reach meets ({} reach spans, {} alias spans)",
                reach.spans().count(), aliases.len());
        }
    }

    /// One line per (texture, reason), 64 a session, then one line naming the cap (nothing is dropped silently).
    fn keys_line(&mut self, s: &TextureSpec, meta: Option<(u64, u64)>, reason: &'static str, detail: String) {
        let w = &mut self.refills.meta_writes;
        if !w.said.insert((s.t.base, reason)) {
            return;
        }
        if w.lines >= LINE_CAP {
            if w.lines == LINE_CAP {
                w.lines += 1;
                crate::info!("NFRAME LIVE dcc keys: {LINE_CAP} lines printed, later ones are not (cap)");
            }
            return;
        }
        w.lines += 1;
        if let (Some(probe), Some((lo, size))) = (&w.probe, meta) {
            let hi = lo.saturating_add(size);
            let reader = super::super::super::live::dcc_probe_reader();
            let cmd = reader.map_or_else(|| "unavailable".to_string(), |r| {
                crate::gpu::native_frame::compute::cmd_name(r.at.cmd())
            });
            let first = dcckeymap::aligned_base(lo).min(lo);
            crate::info!("NFRAME LIVE dcc_probe keys {cmd} tex={:#x} meta={lo:#x}..{hi:#x} pending={:x?} {} {} reader={reader:x?}",
                s.t.base, self.refills.meta.find(lo, hi), probe.history(first, hi), probe.invalidators(first, hi));
        }
        let at = meta.map_or(String::new(), |(lo, size)| format!(" meta {lo:#x}+{size:#x}"));
        crate::info!("NFRAME LIVE dcc keys {:#x} {:?} {}x{} lv{} sw {}{at}: {reason}{detail}", s.t.base, s.format, s.t.width, s.t.height, s.levels, s.t.sw_mode);
    }

    /// A DCC read whose value comes entirely from the pending metadata. The ordinary
    /// resolver can apply the clear to this exact image, or create it from the same
    /// fill if first touch retires the old copy. Neither case uses the data bytes.
    /// Pending is ordered by the store: a later metadata writer subtracts its range,
    /// including skipped targets and storage writes. A data-only write cannot change
    /// the clear code (metastate.rs). A competing image handoff keeps its own path.
    pub(in crate::gpu::native_frame::images) fn held_dcc_clear(&self, s: &TextureSpec) -> Result<(), &'static str> {
        let base = s.t.base;
        let e = self.active.surfaces.get(&base).ok_or("missing_image")?;
        let rec = self.refills.refill.stale.get(&base).ok_or("missing_mark")?;
        if !e.compressed() || e.aspect != vk::ImageAspectFlags::COLOR || e.stencil.is_some()
            || e.volume || e.depth != s.depth || e.samples != 1 || e.layers != s.layers
            || family_of(e) != family_of_spec(s) {
            return Err("image_shape");
        }
        if rec.all || rec.cells.is_empty() || !rec.alias.is_empty() || !rec.alias_only.is_empty()
            || !rec.never.is_empty() || !rec.stencil.is_empty() {
            return Err("other_debt");
        }
        let (lo, size) = texture_dcc_meta(s)?;
        let hi = lo.checked_add(size).ok_or("metadata_overflow")?;
        if self.meta_span(base, e) != Some((lo, hi)) || dcckeymap::aligned_base(lo) != lo {
            return Err("metadata_mismatch");
        }
        let metaclear::Found::Whole(f) = self.refills.meta.find(lo, hi) else { return Err("no_whole_fill") };
        self.stale_carried_meta(lo, hi)?;
        let code = metaclear::dcc_code(f.word)?;
        planes::dcc_code_value(s, code)?;
        let layout = s.layout.as_ref().map_err(|_| "data_layout")?;
        let bytes = layout.slice_size.checked_mul(u64::from(s.layers)).ok_or("data_overflow")?;
        let end = base.checked_add(bytes).ok_or("data_overflow")?;
        if bytes == 0 || e.range != Some((base, bytes)) || (base < hi && lo < end)
            || self.fill_over(base, end).is_some() {
            return Err("data_extent_or_fill");
        }
        if (f.lo, f.hi) != (lo, hi) {
            // A single dispatch can initialize several adjacent metadata planes.
            // Only split complete blocks of a live, already placed 2D image. Require
            // the held span above and the one-level DCC block grid to agree with the
            // descriptor. A new image cannot infer its placement from a wider fill.
            let element = format_table::aspect_bytes(s.format, vk::ImageAspectFlags::COLOR).ok_or("data_layout")?;
            if !self.retirement.live_retire || s.dim != Dim::D2 || (s.levels, s.layers) != (1, 1)
                || s.t.raw[6] & DCC_PIPE_ALIGNED == 0 || layout.repack || layout.mips.len() != 1
                || (f.lo | f.hi | lo | hi) & (metaclear::COLOR_META_BLOCK - 1) != 0
                || (base < f.hi && f.lo < end) || !self.refill_will_serve(base)
                || e.cell_span(0, 0) != Some((base, end)) || e.sparse.is_some() || e.dense.is_some()
                || !e.device_value.is_empty() || e.stale
                || metaclear::dcc_size(e.width, e.height, 1, element, e.sw_mode, true, 1, false) != Ok(size) {
                return Err("fill_extent");
            }
        }
        Ok(())
    }

    // Separate cap from the general compression probe. It can fill before the first
    // relevant sample. Only log held metadata with a pending whole clear code.
    #[cold]
    pub(super) fn probe_held_clear(&self, base: u64, s: Option<&TextureSpec>, decision: Result<(), &'static str>) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(probe) = &self.refills.meta_writes.probe else { return };
        if probe.clear_checks.load(Relaxed) >= 64 { return }
        let Some(e) = self.active.surfaces.get(&base) else { return };
        let Some((lo, hi)) = self.meta_span(base, e) else { return };
        let metaclear::Found::Whole(f) = self.refills.meta.find(lo, hi) else { return };
        if metaclear::dcc_code(f.word).is_err() || probe.clear_checks.fetch_add(1, Relaxed) >= 64 { return }
        let cmd = crate::gpu::native_frame::compute::cmd_name(self.contents.ledger.cmd);
        let reader = s.map(texture_dcc_meta);
        crate::info!("NFRAME LIVE dcc_probe held_clear {cmd} base={base:#x} held={lo:#x}..{hi:#x} reader_base_size={reader:x?} range={:x?} fill={f:x?} decision={decision:?}", e.range);
    }

    /// The compose of a texture whose metadata a whole comp-to-single (0x10) fill covers: every block of every level (the mip tail's too) and layer takes the colour of the
    /// first texel of the 256 byte block it lies in (`dcccompose.rs`: copies only, no shader, no CPU decode). A fill of 0x10 supplies *keys*, never texels: the texels are the
    /// data bytes the held image gets from the arena, so the compose is only taken where those bytes are the device's own complete write (`touched` covers them, the arena's
    /// device write is whole or already retired) and the compose can read them back from the same image (`refill.rs::held_single` checks the held cell and the
    /// refill plan). `cells`: the `(level, layer)` cells the refresh uploads (`held_single` names them from the view the bind reads); the compose writes those cells only, so
    /// every first texel it reads was uploaded by the same refresh. None: every cell of the texture (the reference decoder). Every dimension of a 2D texture is covered:
    /// a 2D, array, cube or cube array T#, one level or a chain, one layer or many; a volume has no DCC extent source (`texture_dcc_meta`) and a multisampled T# none
    /// either (`dccextent.rs`: more than one sample is refused; `texture_clear_request`: the metadata geometry is of single-sample images), so those are `shape`.
    /// Err names the case that kept the hole, for the trace; the caller takes None.
    /// Cost: once per held image refreshed under a pending 0x10 fill: one metadata lookup, one pass over its blocks (`dcckeymap::uniform_singles`).
    pub(in crate::gpu::native_frame::images) fn pending_single_why(&self, arena: &dyn Arena, s: &TextureSpec, cells: Option<&[(u32, u32)]>) -> Result<Box<Compose>, &'static str> {
        if !self.retirement.live_retire || s.samples != 1 || matches!(s.dim, Dim::D3 | Dim::D2Msaa | Dim::D2MsaaArray) {
            return Err("shape");
        }
        if cells.is_some_and(|c| c.is_empty()) {
            return Err("no_cell");
        }
        let (lo, size) = texture_dcc_meta(s)?;
        let hi = lo.checked_add(size).ok_or(metaclear::name::EXTENT_UNPROVEN)?;
        let metaclear::Found::Whole(f) = self.refills.meta.find(lo, hi) else { return Err("no_whole_fill") };
        if (f.lo, f.hi, f.word) != (lo, hi, 0x1010_1010) || dcckeymap::aligned_base(lo) != lo {
            return Err("fill_not_exact_single");
        }
        self.carried_stale_overlap(lo, hi)?;
        let layout = s.layout.as_ref().map_err(|_| "data_layout")?;
        let base = s.t.base;
        let bytes = layout.slice_size.checked_mul(u64::from(s.layers)).ok_or(metaclear::name::EXTENT_UNPROVEN)?;
        let data = GuestRange { base, len: bytes };
        let end = base.checked_add(bytes).ok_or(metaclear::name::EXTENT_UNPROVEN)?;
        if data.len == 0 || (base < hi && lo < end) || layout.repack || arena.non_resident(data)
            || arena.save_hole(data).is_some() || self.refills.voided.overlaps(base, end)
            || self.contents.ledger.homes.has_skipped_writer(base, end) || self.fill_over(base, end).is_some()
            || !self.refills.meta_writes.touched.covers(base, end) || !arena.device_wrote(data)
            || self.two_homes(arena, base, base, end) {
            return Err("data_bytes_not_the_devices_own");
        }
        // Live buffers have no per-write ordering stamps. Require the device's own complete
        // pending span or an already retired write (ordinary upload then checks the host read).
        let pending = arena.gpu_pending_write_pieces(data).ok_or("data_pending_unknown")?;
        if !pending.is_empty() && !pending.contains(&(base, end)) {
            return Err("data_pending_partial");
        }
        let shape = dcc_shape(s).ok_or(metaclear::name::EXTENT_UNPROVEN)?;
        let whole = uniform_single_compose(&shape, size).map_err(|(why, _)| why)?;
        match cells {
            None => Ok(whole),
            Some(cells) => single_compose_of_cells(whole, cells).ok_or("no_cell"),
        }
    }

    /// The reference decoder's use of the compose (`texture_dcc_from_keys`, tests only): one complete 2D cell, no command of unknown extent since boot.
    #[cfg(test)]
    fn reference_pending_single(&self, arena: &dyn Arena, s: &TextureSpec) -> Option<Box<Compose>> {
        if self.refills.meta_writes.unknown != 0 || (s.levels, s.layers) != (1, 1) {
            return None;
        }
        self.pending_single(arena, s, None)
    }

    /// [`NativeImages::pending_single_why`] for the held-image refresh (`refill.rs::held_single`): the compose, or None (the named refusal of the refresh stays).
    pub(in crate::gpu::native_frame::images) fn pending_single(&self, arena: &dyn Arena, s: &TextureSpec, cells: Option<&[(u32, u32)]>) -> Option<Box<Compose>> {
        self.pending_single_why(arena, s, cells).ok()
    }

    /// A pending clear that supplies no color must keep its named refusal.
    /// This only examines recorded fills, never the console's stored keys.
    /// G487 carry: a whole comp to single (0x10) fill is no refusal here: its blocks take the colour of their first texel, composed over the plain upload
    /// (`carry_keys_start`, route `single`); every other code keeps its refusal (0x20 the register clear, a byte that is no code).
    pub(in crate::gpu::native_frame::images) fn require_native_dcc_color(&self, s: &TextureSpec) -> Result<(), &'static str> {
        let Ok((lo, len)) = texture_dcc_meta(s) else { return Ok(()); };
        let Some(hi) = lo.checked_add(len) else { return Err(metaclear::name::EXTENT_UNPROVEN); };
        for run in self.refills.meta.runs_meeting(lo, hi) {
            match metaclear::dcc_code(run.word) {
                Ok(metaclear::DccCode::Register) => return Err(metaclear::name::TEXTURE_DCC_REGISTER_CLEAR_UNREAD),
                Err(why) if why == metaclear::name::DCC_COMP_TO_SINGLE && self.stand.carry => (),
                Err(why) if why != metaclear::name::DCC_UNCOMPRESSED => return Err(why),
                _ => (),
            }
        }
        Ok(())
    }

    /// The contents of the DCC texture `s` (a T# with `Compression Enable` that no fill of this engine proved) from the keys the game's memory holds
    /// (module text). The caller asks only for a live engine, a texture with no image held, and a T# whose metadata nothing proved; the answer is
    /// `Plain`, `Clear` or `Compose` (and the caller makes the image that way, then calls `texture_dcc_keys_made`), or `Hole` (the start hole stays).
    /// Cost: once per texture made: one read of the metadata, one pass over its tiles (`dcckeymap::walk`), nothing per draw.
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn texture_dcc_from_keys(&mut self, arena: &dyn Arena, s: &TextureSpec) -> KeysMade {
        if !self.retirement.live_retire {
            return KeysMade::Hole;
        }
        let (lo, size) = match texture_dcc_meta(s) {
            Ok(m) => m,
            Err(extent) => {
                self.keys_line(s, None, extent, String::new());
                return KeysMade::Hole;
            }
        };
        // The allocation starts at the 4 KiB block the address names; the tile swizzle in bits 8 to 11 is the pipe xor of the keys' places (`dcckeymap::pipe_xor`).
        let base = dcckeymap::aligned_base(lo).min(lo);
        let hi = lo.saturating_add(size);
        let meta = Some((lo, size));
        if let Err(why) = self.stale_carried_meta(base, hi) {
            self.keys_line(s, meta, why, String::new());
            return KeysMade::Hole;
        }
        // A fresh exact fill supersedes earlier writes to the keys without reading GPU
        // metadata on the CPU. Pending invalidation still owns every later overlapping write.
        if let Some(c) = self.reference_pending_single(arena, s) {
            return KeysMade::Compose(c);
        }
        if self.refills.meta_writes.unknown > 0 {
            let frame = self.refills.meta_writes.first_unknown_frame.unwrap_or(0);
            self.keys_line(s, meta, why::WRITER_UNKNOWN, format!(" (first at frame {frame})"));
            return KeysMade::Hole;
        }
        if self.refills.meta_writes.touched.overlaps(base, hi) {
            self.keys_line(s, meta, why::DEVICE_WRITTEN, String::new());
            return KeysMade::Hole;
        }
        let Ok(len) = usize::try_from(hi - base) else { return KeysMade::Hole };
        let mut keys = vec![0u8; len];
        if let Err(read) = arena.read(GuestRange { base, len: hi - base }, &mut keys) {
            self.keys_line(s, meta, read, String::new());
            return KeysMade::Hole;
        }
        let register = self.register_value(s);
        let made = match dcc_shape(s) {
            Some(shape) => match dcckeymap::walk(&shape, &keys, dcckeymap::pipe_xor(lo)) {
                Ok(walked) => keys_decide(s, &shape, &walked, &register),
                // The layout of this mode has no table: keys that are one byte throughout are read as before; others are the named refusal.
                Err(dcckeymap::MODE_UNADDRESSED) => match keys.first() {
                    Some(&first) if keys.iter().all(|&b| b == first) => uniform_rule(s, first, &register),
                    _ => Err((dcckeymap::MODE_UNADDRESSED, String::new())),
                },
                Err(refusal) => Err((refusal, String::new())),
            },
            // The texel layout is not proven: only keys that are one byte throughout say anything.
            None => match keys.first() {
                Some(&first) if keys.iter().all(|&b| b == first) => uniform_rule(s, first, &register),
                Some(_) => Err((dcckeymap::MODE_UNADDRESSED, String::new())),
                None => return KeysMade::Hole,
            },
        };
        match made {
            Ok(made) => made,
            Err((refusal, detail)) => {
                self.keys_line(s, meta, refusal, detail);
                KeysMade::Hole
            }
        }
    }

    /// The colour of a texture's 0x20 keys (DCC code `Register`: the colour is in the writer's `CB_COLORn_CLEAR_WORD0/1`, which the metadata does not hold), from
    /// the engine's record of the register clear it applied to the target at this base (`ActiveImages::register_clear_words`, `complete_color_clear`).
    /// Best evidence, named (owner G391, no PS5): the PS5 returns the writer's clear colour for a texel whose key says the colour is in the registers (the
    /// fast clear eliminate pass of Mesa `si_clear.c`/`radv_cmd_buffer.c` expands such a block with those registers, so the colour a read sees is theirs; no source
    /// gives a T# read of an uneliminated block any other value), the value `metaclear::dcc_clear(Register)` makes of the words with the writer's format and
    /// swap, bit for bit through Vulkan's conversion. Refusals, each named: no register clear of this base was applied here
    /// (`texture_dcc_register_clear_unread`: no writer is recorded, so there are no words), the writer's format is not the texture's image format
    /// (`texture_dcc_register_writer_format`: the words' packing is the writer's, the image is read in another), and whatever `dcc_clear` refuses for the
    /// words (`target_clear_word_unproven`, `target_clear_inexact`). Cost: one map lookup and a few shifts, once per texture made from keys.
    fn register_value(&self, s: &TextureSpec) -> Result<vk::ClearColorValue, &'static str> {
        let rec = self.active.register_clear_words.get(&s.t.base).ok_or(metaclear::name::TEXTURE_DCC_REGISTER_CLEAR_UNREAD)?;
        if rec.format != s.format {
            return Err(why::REGISTER_WRITER_FORMAT);
        }
        metaclear::dcc_clear(metaclear::DccCode::Register, rec.format, rec.comp_swap, Some(rec.words))
    }

    /// Before the image of a texture whose keys compose is made: the scratch images the compose needs (`dcccompose.rs`). A device that does not offer the copies, or a full
    /// scratch budget, is a named line and the texture stays a hole with nothing made (`Hole` is returned in place of the compose).
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn texture_dcc_compose_prepare(&mut self, s: &TextureSpec, keys: KeysMade) -> (KeysMade, Option<super::dcccompose::Scratches>) {
        let KeysMade::Compose(c) = &keys else { return (keys, None) };
        match self.dcc_compose_prepare(s, c) {
            Ok(scratches) => (keys, Some(scratches)),
            Err(refusal) => {
                let meta = texture_dcc_meta(s).ok();
                self.keys_line(s, meta, refusal, String::new());
                (KeysMade::Hole, None)
            }
        }
    }

    /// After the image was made from the plain bytes: records the compose over it. A failure leaves the image a hole (the plain bytes alone are wrong where a key
    /// says clear), named by `texture_dcc`, and is the caller's refusal.
    pub(in crate::gpu::native_frame::images) fn texture_dcc_compose_apply(&mut self, io: &mut Io<'_>, base: u64, keys: &KeysMade, scratches: Option<super::dcccompose::Scratches>) -> Result<(), &'static str> {
        let (KeysMade::Compose(c), Some(scratches)) = (keys, scratches) else { return Ok(()) };
        let done = self.dcc_compose_record(io, base, c, scratches);
        if done.is_err() {
            if let Some(e) = self.active.surfaces.get_mut(&base) {
                e.pending.push(name::TEXTURE_DCC.to_string());
                e.created_holes = true;
            }
        }
        done
    }

    /// The image of the texture `s` was made from its keys (`texture_dcc_from_keys`): the engine now knows its metadata state, so a buffer write over
    /// its data is judged by it (`metastate.rs`, ALIAS-12): uncompressed keys make the bytes plain texels, a fast clear owes nothing to a write.
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn texture_dcc_keys_made(&mut self, s: &TextureSpec, made: &KeysMade) {
        let state = match made {
            KeysMade::Plain => MetaState::Plain,
            KeysMade::Clear(_) => MetaState::Cleared,
            // Tiles of different states: the engine keeps no per-tile state (`metastate.rs` knows one state a surface), so a later buffer write over the data
            // stays the named refusal it was (`image_guest_bytes_compressed`); only the fact that the surface is compressed is noted.
            KeysMade::Compose(_) => {
                self.note_compression(s.t.base, true);
                return;
            }
            KeysMade::Hole => return,
        };
        let Ok((lo, size)) = texture_dcc_meta(s) else { return };
        self.note_compression(s.t.base, true);
        self.meta_set_state(s.t.base, lo, lo.saturating_add(size), state);
    }
}

/// Why the game's own metadata bytes of a texture are not one code (`cpu_meta_word`).
pub(in crate::gpu::native_frame::images) enum CpuMetaRead {
    /// The bytes could not be taken as the CPU sees them: the name (a pending GPU write over a byte, an unmapped span, an extent of no whole words).
    Refused(&'static str),
    /// The keys have more than one value: every distinct key byte, ascending.
    Mixed(Vec<u8>),
}

/// The one word the game's own bytes of a DCC texture's metadata (`texture_dcc_meta`) repeat: every key byte one value `b`, the word `b` in every byte
/// (the shape of a fill word, `metaclear::dcc_code`). Read once, in chunks of `CPU_META_CHUNK`; the arena refuses a byte a pending GPU write covers.
/// Keys of more than one value are `CpuMetaRead::Mixed` with every distinct key. Cost: one read of the extent and one byte scan.
pub(in crate::gpu::native_frame::images) fn cpu_meta_word(arena: &dyn Arena, s: &TextureSpec) -> Result<u32, CpuMetaRead> {
    let extent = || CpuMetaRead::Refused(metaclear::name::EXTENT_UNPROVEN);
    let (lo, size) = texture_dcc_meta(s).map_err(CpuMetaRead::Refused)?;
    let hi = lo.checked_add(size).ok_or_else(extent)?;
    if size == 0 || (lo | size) & 3 != 0 {
        return Err(extent());
    }
    let mut seen = [false; 256];
    let mut buf = Vec::new();
    let mut at = lo;
    while at < hi {
        let len = (hi - at).min(CPU_META_CHUNK);
        buf.resize(usize::try_from(len).map_err(|_| extent())?, 0u8);
        arena.read(GuestRange { base: at, len }, &mut buf).map_err(CpuMetaRead::Refused)?;
        for &b in &buf {
            seen[usize::from(b)] = true;
        }
        at += len;
    }
    let mut keys = (0..=255u8).filter(|&b| seen[usize::from(b)]);
    match (keys.next(), keys.next()) {
        (Some(b), None) => Ok(u32::from_ne_bytes([b; 4])),
        _ => Err(CpuMetaRead::Mixed((0..=255u8).filter(|&b| seen[usize::from(b)]).collect())),
    }
}

/// What `dcckeymap::walk` needs of a texture: its texel layout's levels and tail, the element size, mode and pipe alignment. None: the layout is not proven.
pub(in crate::gpu::native_frame::images) fn dcc_shape(s: &TextureSpec) -> Option<dcckeymap::Shape> {
    let layout = s.layout.as_ref().ok()?;
    let levels = layout.mips.len() as u32;
    if levels != s.levels {
        return None;
    }
    let first_tail = if levels > 1 { layout.mips.iter().position(|m| m.tail.is_some()).map_or(levels, |i| i as u32) } else { 1 };
    Some(dcckeymap::Shape {
        width: s.t.width,
        height: s.t.height,
        layers: s.layers,
        levels,
        bytes: format_table::aspect_bytes(s.format, vk::ImageAspectFlags::COLOR)?,
        sw_mode: s.t.sw_mode,
        samples: s.samples,
        pipe_aligned: s.t.raw[6] & DCC_PIPE_ALIGNED != 0,
        first_tail,
        mips: layout.mips.iter().map(|m| (m.texel_w.max(1), m.texel_h.max(1))).collect(),
    })
}

/// Every key one byte (the rule of fixlive5): 0xFF is plain, a clear code is its colour, any other is the refusal `metaclear::dcc_code` names (key printed
/// for an unknown byte).
fn uniform_rule(s: &TextureSpec, first: u8, register: &Result<vk::ClearColorValue, &'static str>) -> Result<KeysMade, (&'static str, String)> {
    match metaclear::dcc_code(u32::from_ne_bytes([first; 4])) {
        Err(refusal) if refusal == metaclear::name::DCC_UNCOMPRESSED => Ok(KeysMade::Plain),
        Err(refusal) => Err((refusal, if refusal == metaclear::name::DCC_CODE_UNKNOWN { format!(" (key {first:#04x})") } else { String::new() })),
        Ok(metaclear::DccCode::Register) => register.map(KeysMade::Clear).map_err(|refusal| (refusal, String::new())),
        Ok(code) => planes::dcc_code_value(s, code).map(KeysMade::Clear).map_err(|refusal| (refusal, String::new())),
    }
}

/// The tiles of comp to single keys of a walk (one tile each, clipped to the level) and the first texel of the 256 byte block each lies in (`dcckeymap::block_origin`).
/// A comp to single key in a mip tail level is composed like one before it: the walk gives a tail level as one rectangle of the whole level (its keys are one byte
/// throughout), cut here into tiles. A tail level's tail coordinates are whole multiples of `Block256_2d` (`detile.rs`, `MipLayout::tail`), so the block of a texel is
/// by the level's own coordinates and the first texel of each block is a texel of the level.
fn singles_of(shape: &dcckeymap::Shape, w: &dcckeymap::Walked) -> Result<(Vec<Rect>, Vec<(u32, u32)>), (&'static str, String)> {
    let (tw, th) = w.tile;
    let elem_log2 = shape.bytes.trailing_zeros();
    let (mut singles, mut origins) = (Vec::new(), Vec::new());
    if w.seen[0x10] {
        for r in w.rects.get(&0x10).map(Vec::as_slice).unwrap_or_default() {
            let mut y = r.y;
            while y < r.y + r.h {
                let mut x = r.x;
                while x < r.x + r.w {
                    // The colour is in the first texel of the 256 byte block the tile lies in (`dcckeymap::block_origin`): the tile itself for 4, 8 and 16 byte
                    // texels, the block's corner for 1 and 2 byte texels (their tiles are parts of a block).
                    origins.push(dcckeymap::block_origin(elem_log2, x, y).ok_or((metaclear::name::EXTENT_UNPROVEN, String::new()))?);
                    singles.push(Rect { x, y, w: tw.min(r.x + r.w - x), h: th.min(r.y + r.h - y), ..*r });
                    x += tw;
                }
                y += th;
            }
        }
    }
    Ok((singles, origins))
}

/// The compose of an image every one of whose keys is comp to single (a whole fill of 0x10 over its metadata of `meta_size` bytes): every block takes the colour of
/// its first texel (`dcccompose.rs`), for every level (the mip tail's too), layer, swizzle mode that has DCC and sample count (`dcckeymap::uniform_singles`). No key
/// is placed and no byte of guest memory is read. For one sample the metadata the shape needs (`dccextent::dcc_extent`) must fit `meta_size`; for more there is no
/// extent source in the tree (`dccextent.rs`: more than one sample is refused), so the fill's whole-ness is the caller's proof. Err: `MODE_UNADDRESSED` (a mode with
/// no DCC), `EXTENT_UNPROVEN` (an element size with no block rule, a shape no layout fills, metadata too small) and a detail.
pub(in crate::gpu::native_frame::images) fn uniform_single_compose(shape: &dcckeymap::Shape, meta_size: u64) -> Result<Box<Compose>, (&'static str, String)> {
    let unproven = || (metaclear::name::EXTENT_UNPROVEN, String::new());
    if meta_size == 0 {
        return Err(unproven());
    }
    let tiles = dcckeymap::uniform_singles(shape).map_err(|refusal| (refusal, String::new()))?;
    if shape.samples == 1 {
        let need = crate::gpu::native_frame::dccextent::dcc_extent(shape.width, shape.height, shape.layers, shape.bytes, shape.sw_mode, shape.pipe_aligned, shape.levels, shape.first_tail)
            .map_err(|_| unproven())?;
        if need > meta_size {
            return Err(unproven());
        }
    }
    if tiles.singles.is_empty() {
        return Err(unproven());
    }
    Ok(Box::new(Compose { clears: Vec::new(), singles: tiles.singles, origins: tiles.origins, tile: tiles.tile, samples: shape.samples }))
}

/// [`uniform_single_compose`] cut to the cells `(level, layer)` a refresh uploads (`refill.rs::held_single`): the compose of a held image writes only cells the same refresh
/// made from the arena's bytes, so every first texel it reads is one of those. None when the cut leaves no tile.
pub(in crate::gpu::native_frame::images) fn single_compose_of_cells(mut c: Box<Compose>, cells: &[(u32, u32)]) -> Option<Box<Compose>> {
    let cells: BTreeSet<(u32, u32)> = cells.iter().copied().collect();
    let keep: Vec<bool> = c.singles.iter().map(|r| cells.contains(&(r.level, r.layer))).collect();
    let mut at = 0;
    c.singles.retain(|_| { at += 1; keep[at - 1] });
    let mut at = 0;
    c.origins.retain(|_| { at += 1; keep[at - 1] });
    (!c.singles.is_empty()).then_some(c)
}

/// What `dcckeymap::walk` needs of a colour target's image: its first level (or chain, as the entry's layout gives it), element size, mode and pipe alignment (the
/// metadata bind's PIPE_ALIGNED). None: the layout is not proven.
pub(in crate::gpu::native_frame::images) fn target_shape(t: &TargetSpec, e: &Entry, pipe_aligned: bool) -> Option<dcckeymap::Shape> {
    let bytes = format_table::aspect_bytes(t.format, vk::ImageAspectFlags::COLOR)?;
    let (levels, first_tail, mips) = if t.levels <= 1 {
        (1, 1, vec![(t.width.max(1), t.height.max(1))])
    } else {
        let layout = e.layout.as_ref().ok()?;
        let levels = layout.mips.len() as u32;
        if levels != t.levels {
            return None;
        }
        let first_tail = layout.mips.iter().position(|m| m.tail.is_some()).map_or(levels, |i| i as u32);
        (levels, first_tail, layout.mips.iter().map(|m| (m.texel_w.max(1), m.texel_h.max(1))).collect())
    };
    Some(dcckeymap::Shape { width: t.width, height: t.height, layers: t.layers, levels, bytes, sw_mode: t.sw_mode, samples: t.samples, pipe_aligned, first_tail, mips })
}

/// The answer for the keys of every tile of the image (`dcckeymap::Walked`).
fn keys_decide(s: &TextureSpec, shape: &dcckeymap::Shape, w: &dcckeymap::Walked, register: &Result<vk::ClearColorValue, &'static str>) -> Result<KeysMade, (&'static str, String)> {
    let distinct: Vec<u8> = (0..=255u8).filter(|&b| w.seen[b as usize]).collect();
    let Some(&first) = distinct.first() else { return Err((metaclear::name::EXTENT_UNPROVEN, String::new())) };
    // Tiles of one key that is not comp to single: the rule of fixlive5 on that key (padding keys no tile reads do not count).
    if distinct.len() == 1 && first != 0x10 {
        return uniform_rule(s, first, register);
    }
    if let Some((key, at)) = w.first_bad {
        return Err((why::BLOCK_ENCODED, format!(" (key {key:#04x} at +{at:#x})")));
    }
    let (tw, th) = w.tile;
    let (singles, origins) = singles_of(shape, w)?;
    let mut clears = Vec::new();
    for key in [0x00u8, 0x40, 0x80, 0xC0] {
        if !w.seen[key as usize] {
            continue;
        }
        let code = metaclear::dcc_code(u32::from_ne_bytes([key; 4])).map_err(|refusal| (refusal, String::new()))?;
        let value = planes::dcc_code_value(s, code).map_err(|refusal| (refusal, String::new()))?;
        clears.push((value, w.rects.get(&key).cloned().unwrap_or_default()));
    }
    if w.seen[0x20] {
        // The colour is the writer's clear registers' (`register_value`): the tiles are written as it, as a clear code's are.
        let value = register.map_err(|refusal| (refusal, String::new()))?;
        clears.push((value, w.rects.get(&0x20).cloned().unwrap_or_default()));
    }
    Ok(KeysMade::Compose(Box::new(Compose { clears, singles, origins, tile: (tw, th), samples: 1 })))
}

#[cfg(test)]
mod package_e_tests {
    use super::*;
    use crate::mem::{DirectBacking, cell_watch::Refusal};
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    struct Watch {
        map: AtomicU64,
        remapped: bool,
    }

    impl WriterProof for Watch {
        fn generation(&self) -> u64 { self.map.load(Relaxed) }
        fn backing(&self, _: u64, _: u64) -> Option<DirectBacking> { None }
        fn current(&self, _: &[DirectBacking]) -> Vec<bool> { Vec::new() }
        fn watch_stamp(&self) -> Option<u64> { Some(10) }

        fn unwritten_since(&self, view: (u64, u64), _: DirectBacking, stamp: u64, map: u64) -> Result<(), Refusal> {
            assert_eq!(view, (0x2000, 0x2040));
            assert_eq!(stamp, 7);
            if map == 3 {
                self.map.store(4, Relaxed);
                return Err(Refusal::MapMoved);
            }
            if self.remapped { Err(Refusal::Lifetime) } else { Ok(()) }
        }
    }

    #[test]
    fn carried_metadata_rechecks_the_original_backing_after_a_map_race() {
        let backing = DirectBacking { physical: 0x3000, len: 64, lifetime: 1, exposure: 2 };
        let fill = Carried { lo: 0x2000, hi: 0x2040, stamp: 1, proof: Proof::Unproven(why::FILL_CPU_WRITABLE),
            generation: 3, watch: Some((backing, 7)), dating: None };
        let mut store = NativeImages::new();
        store.refills.meta_writes.writers = Some(Box::new(Watch { map: AtomicU64::new(3), remapped: false }));
        assert_eq!(store.carried_watch(&fill), Ok(((backing, 10), 4)));
        store.refills.meta_writes.writers = Some(Box::new(Watch { map: AtomicU64::new(3), remapped: true }));
        assert_eq!(store.carried_watch(&fill), Err(Refusal::Lifetime.name()));
    }
}

#[cfg(test)]
#[path = "dcckeys_claim_tests.rs"]
mod claim_tests;

#[cfg(test)]
#[path = "dcckeys_cover_tests.rs"]
mod cover_tests;

#[cfg(test)]
mod watch_tests {
    use super::*;
    use crate::mem::{BackingRun, DirectBacking};
    use std::sync::{Arc, Mutex};

    const LO: u64 = 0x10_bf93_0000;
    const HI: u64 = LO + 0x8000;

    /// A made-up memory manager over `[LO, HI)`: one CPU-writable allocation (`whole`) or two runs, the first protected and the second CPU-writable.
    /// `date_marks_since` answers `since + 7` unless `refuse`, and records what it was asked.
    struct Fake { whole: bool, watching: bool, refuse: bool, asks: Mutex<Vec<(u64, u64, u64)>> }

    struct Writers(Arc<Fake>);

    impl Fake {
        fn up(whole: bool, watching: bool, refuse: bool) -> Arc<Self> { Arc::new(Self { whole, watching, refuse, asks: Mutex::new(Vec::new()) }) }
    }

    impl WriterProof for Writers {
        fn generation(&self) -> u64 { 5 }
        fn backing(&self, lo: u64, hi: u64) -> Option<DirectBacking> {
            self.0.whole.then(|| DirectBacking { physical: 0x1000_0000, len: hi - lo, lifetime: 1, exposure: 0 })
        }
        fn backing_runs(&self, lo: u64, hi: u64, generation: u64) -> Option<Vec<BackingRun>> {
            (generation == 5).then(|| vec![
                BackingRun { guest: lo, writer_protected: true, backing: DirectBacking { physical: 0x1000_0000, len: 0x4000, lifetime: 1, exposure: 0 } },
                BackingRun { guest: lo + 0x4000, writer_protected: false,
                    backing: DirectBacking { physical: 0x1000_4000, len: hi - lo - 0x4000, lifetime: 1, exposure: 0 } },
            ])
        }
        fn current(&self, backings: &[DirectBacking]) -> Vec<bool> { vec![false; backings.len()] }
        fn watch_stamp(&self) -> Option<u64> { self.0.watching.then_some(10) }
        fn date_marks_since(&self, lo: u64, hi: u64, since: u64) -> Option<u64> {
            self.0.asks.lock().unwrap().push((lo, hi, since));
            (!self.0.refuse).then_some(since + 7)
        }
    }

    fn filled(f: &Arc<Fake>) -> NativeImages<ImageCensusOnly> {
        let t: &'static crate::gpu::native_frame::copyfresh::Freshness = Box::leak(Box::new(crate::gpu::native_frame::copyfresh::Freshness::new()));
        let mut im = NativeImages::<ImageCensusOnly>::with_diagnostics();
        im.retirement.live_retire = true;
        im.freshness.fresh = crate::gpu::native_frame::streamnote::Cursor::over(t);
        im.refills.meta_writes.writers = Some(Box::new(Writers(f.clone())));
        crate::gpu::native_frame::issue::seam::ImageStore::meta_filled(&mut im, GuestRange { base: LO, len: HI - LO }, 0xFFFF_FFFF);
        im
    }

    fn stamps(im: &NativeImages<ImageCensusOnly>) -> Vec<Option<u64>> {
        im.refills.meta_writes.carried.iter().map(|c| c.watch.map(|w| w.1)).collect()
    }

    /// The claim's undated stamp goes to the take that dates it, for a whole fill and for each CPU-writable part of a split one, so the take can refuse a
    /// date over a reset it did not see. Negative controls: a protected part is not asked; no write watching asks nothing; no date keeps the undated stamp.
    #[test]
    fn a_claim_asks_its_dating_take_for_the_undated_stamp_it_began_at() {
        let whole = Fake::up(true, true, false);
        assert_eq!(stamps(&filled(&whole)), vec![Some(17)]);
        assert_eq!(*whole.asks.lock().unwrap(), vec![(LO, HI, 10)], "the stamp read before the backing, not the ledger's later number");

        let split = Fake::up(false, true, false);
        let im = filled(&split);
        assert_eq!(stamps(&im), vec![None, Some(17)], "the protected part keeps no claim; the writable part is dated like a whole fill");
        assert_eq!(*split.asks.lock().unwrap(), vec![(LO + 0x4000, HI, 10)], "one take, of the writable part only");
        assert_eq!(im.refills.meta_writes.carried[1].lo, LO + 0x4000);

        for whole_fill in [true, false] {
            let refused = Fake::up(whole_fill, true, true);
            let writable = *stamps(&filled(&refused)).last().unwrap();
            assert_eq!(writable, Some(10), "no date: the undated stamp stands, a mark from before refuses it");
            let unwatched = Fake::up(whole_fill, false, false);
            assert!(stamps(&filled(&unwatched)).iter().all(Option::is_none), "no write watching, no claim");
            assert!(unwatched.asks.lock().unwrap().is_empty(), "and no take");
        }
    }

    #[test]
    fn dcc_watch_uses_live_frames_after_the_early_command_cap() {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        let frames = AtomicU64::new(289);
        let color = DccWatch::parse("10,20,30,290").unwrap();
        let refill = DccWatch::parse("40,50,60,321").unwrap();
        assert_eq!(color.selected_frame(0x10, &frames), None);
        frames.store(290, Relaxed);
        assert_eq!(color.selected_frame(0x10, &frames), Some(290));
        assert_eq!(refill.selected_frame(0x40, &frames), None);
        frames.store(357, Relaxed);
        assert_eq!(color.selected_frame(0x40, &frames), None);
        assert_eq!(refill.selected_frame(0x40, &frames), Some(357));
        assert_eq!(color.lines.load(Relaxed), 1);
        assert_eq!(refill.lines.load(Relaxed), 1);
    }

    #[test]
    fn dcc_watch_retains_late_overlaps_and_filters_other_images() {
        assert!(DccWatch::parse("10,20,20,50").is_none());
        assert!(DccWatch::parse("10,20,30,50,extra").is_none());
        let mut watch = DccWatch::parse("0x10,20,30,50").unwrap();
        let fill = (0x20, 0x30, "fill", Some(0x1010_1010));
        watch.note(fill);
        for i in 0..12 {
            watch.note((0x20 + i, 0x21 + i, "buffer", None));
        }
        watch.note((0x30, 0x40, "right neighbour", None));
        watch.note((0x10, 0x20, "left neighbour", None));
        assert_eq!(watch.events.len(), DCC_WATCH_EVENTS);
        assert_eq!(watch.events[0], (0x24, 0x25, "buffer", None));
        assert_eq!(watch.last_fill, Some(fill));
        assert!(!watch.selects(0x11, 50));
        assert!(!watch.selects(0x10, 49));
        for _ in 0..DCC_WATCH_LINES {
            assert!(watch.selects(0x10, 50));
        }
        assert!(!watch.selects(0x10, 51));

        let mut writes = MetaWrites {
            probe: Some(Box::new(DccProbe {
                watch: Some(watch),
                refill_watch: DccWatch::parse("40,50,60,90"),
                events: vec![(0, 0, "unrelated", None); DCC_EVENT_CAP],
                ..DccProbe::default()
            })),
            ..MetaWrites::default()
        };
        writes.probe_note(0x2f, 0x30, "drop-carried", None);
        writes.probe_note(0x50, 0x60, "fill", Some(0xFFFF_FFFF));
        let probe = writes.probe.unwrap();
        assert!(probe.truncated);
        assert_eq!(probe.watch.unwrap().events.back(), Some(&(0x2f, 0x30, "drop-carried", None)));
        let refill = probe.refill_watch.unwrap();
        assert_eq!(refill.events.as_slices().0, [(0x50, 0x60, "fill", Some(0xFFFF_FFFF))]);
        assert!(!refill.selects(0x40, 89));
        assert!(!refill.selects(0x10, 90));
        assert!(refill.selects(0x40, 90));
    }
}

/// live17 unit D (n20dq): a bounded unknown write keeps the metadata fills it cannot meet, and the claim of a `cpu_marked` drop is dated in a trace line.
/// Made-up memory reports only (`WriterProof`); no device.
#[cfg(test)]
mod dq_tests {
    use super::*;

    /// A made-up kernel: no direct backing, no watch, and the physical aliases its test names (None: not provable).
    struct Aliases(Option<Vec<(u64, u64)>>);

    impl WriterProof for Aliases {
        fn generation(&self) -> u64 { 1 }
        fn backing(&self, _: u64, _: u64) -> Option<crate::mem::DirectBacking> { None }
        fn current(&self, _: &[crate::mem::DirectBacking]) -> Vec<bool> { Vec::new() }
        fn aliases_of(&self, _: u64, _: u64) -> Option<Vec<(u64, u64)>> { self.0.clone() }
    }

    const A: (u64, u64) = (0x10_0000, 0x10_1000);
    const B: (u64, u64) = (0x20_0000, 0x20_1000);

    fn held(aliases: Option<Vec<(u64, u64)>>, live: bool) -> NativeImages<ImageCensusOnly> {
        let mut im = NativeImages::<ImageCensusOnly>::with_diagnostics();
        im.retirement.live_retire = live;
        im.refills.meta_writes.writers = Some(Box::new(Aliases(aliases)));
        im.refills.meta.add(A.0, A.1, 0x4040_4040);
        im.refills.meta.add(B.0, B.1, 0x8080_8080);
        im
    }

    fn reach(lo: u64, hi: u64) -> RangeSet {
        let mut r = RangeSet::default();
        r.add(lo, hi);
        r
    }

    fn whole(im: &NativeImages<ImageCensusOnly>, r: (u64, u64)) -> bool {
        matches!(im.refills.meta.find(r.0, r.1), metaclear::Found::Whole(_))
    }

    /// Item 1: the reach meets one fill; the other stays, and the unbounded counter is not raised.
    #[test]
    fn a_bounded_reach_keeps_the_fill_it_cannot_meet() {
        let mut im = held(Some(Vec::new()), true);
        im.void_unknown_writes(Some(&reach(A.0 + 0x10, A.0 + 0x20)));
        // The fill the reach meets is cut where the reach lies (what a recorded write there leaves, `void_memory`): the bytes it did not reach stay a fill, the whole is gone.
        assert!(!whole(&im, A) && matches!(im.refills.meta.find(A.0, A.1), metaclear::Found::Partial(_)));
        assert!(matches!(im.refills.meta.find(A.0 + 0x10, A.0 + 0x20), metaclear::Found::None), "the bytes the reach meets are not held");
        assert!(matches!(im.refills.meta.find(A.0, A.0 + 0x10), metaclear::Found::Whole(_)) && matches!(im.refills.meta.find(A.0 + 0x20, A.1), metaclear::Found::Whole(_)));
        assert!(whole(&im, B), "the fill the reach cannot meet is kept");
        assert_eq!(im.refills.meta_writes.unknown, 0);
        let b = &im.refills.meta_writes.bounded;
        assert_eq!((b.cuts, b.whole, b.kept, b.met), (1, 0, 3, 1), "the pieces left of A (two) and B (one) are kept; the reach met one fill");
    }

    /// Item 1: a physical alias of the reach is met too.
    #[test]
    fn a_physical_alias_of_the_reach_ends_the_fill_it_meets() {
        let mut im = held(Some(vec![B]), true);
        im.void_unknown_writes(Some(&reach(A.0 + 0x10, A.0 + 0x20)));
        assert!(matches!(im.refills.meta.find(B.0, B.1), metaclear::Found::None), "the alias met B: it is gone");
        assert!(matches!(im.refills.meta.find(A.0, A.0 + 0x10), metaclear::Found::Whole(_)), "A's bytes outside the reach stay");
        let b = &im.refills.meta_writes.bounded;
        assert_eq!((b.cuts, b.whole, b.met, b.kept), (1, 0, 2, 2), "the reach met one fill and its alias the other");
    }

    /// Item 1, must change nothing: aliases that cannot be proven, or an unbounded write, end every held fill as before; only the unbounded one raises `unknown`.
    #[test]
    fn unproven_aliases_and_unbounded_writes_end_every_fill() {
        let mut im = held(None, true);
        im.void_unknown_writes(Some(&reach(A.0 + 0x10, A.0 + 0x20)));
        assert!(im.refills.meta.is_empty());
        assert_eq!((im.refills.meta_writes.bounded.whole, im.refills.meta_writes.unknown), (1, 0));
        let mut im = held(Some(Vec::new()), true);
        im.void_unknown_writes(None);
        assert!(im.refills.meta.is_empty());
        assert_eq!(im.refills.meta_writes.unknown, 1);
        // A replay run keeps no live record: its whole drop and an empty record, as before.
        let mut im = held(Some(Vec::new()), false);
        im.void_unknown_writes(Some(&reach(A.0 + 0x10, A.0 + 0x20)));
        assert!(im.refills.meta.is_empty());
        assert_eq!(im.refills.meta_writes.bounded, BoundedCounts::default());
    }

    fn claim(dating: Option<(u64, Option<u64>)>) -> Carried {
        let backing = crate::mem::DirectBacking { physical: 0x3000, len: 0x2000, lifetime: 1, exposure: 0 };
        Carried { lo: 0x10ea_83f0_00, hi: 0x10ea_8410_00, stamp: 12, proof: Proof::Unproven(why::FILL_CPU_WRITABLE), generation: 1, watch: Some((backing, 9)), dating }
    }

    /// Item 3: the line says whether the claim was dated, the take, the claim stamp and the mark stamp (the stamp the fill was judged at).
    #[test]
    fn the_cpu_marked_trace_dates_the_claim() {
        let line = NativeImages::<ImageCensusOnly>::claim_dating_text(&claim(Some((5, Some(9)))), 20, Some(31));
        assert!(line.contains("cpu_marked") && line.contains("dated=yes take=9 since=5 claim_stamp=9 fill_stamp=12 judged_at=20 watch_now=31"), "{line}");
        assert!(line.contains("pages=2 first_page=0x10ea83f000"), "{line}");
        let line = NativeImages::<ImageCensusOnly>::claim_dating_text(&claim(Some((5, None))), 20, None);
        assert!(line.contains("dated=no take=- since=5") && line.contains("watch_now=-"), "{line}");
        let line = NativeImages::<ImageCensusOnly>::claim_dating_text(&claim(None), 20, None);
        assert!(line.contains("dated=noclaim"), "{line}");
    }

    /// Item 3: the line is capped.
    #[test]
    fn the_cpu_marked_trace_is_capped() {
        let mut im = NativeImages::<ImageCensusOnly>::with_diagnostics();
        im.refills.meta_writes.writers = Some(Box::new(Aliases(None)));
        for _ in 0..CLAIM_LINE_CAP + 5 {
            im.claim_dating_line(&claim(Some((5, None))), 20);
        }
        assert_eq!(im.refills.meta_writes.claim_lines, CLAIM_LINE_CAP);
    }
}

/// G487 carry (unit DK): the keys of a DCC texture whose proof ended are taken again, by every key value's own route. Made-up T# words, metadata bytes and device
/// reports only (no device): a compose is asked for on a made-up device that offers nothing, so no scratch image is made.
#[cfg(test)]
mod dk_tests {
    use super::*;
    use std::cell::Cell;
    use std::sync::atomic::Ordering::Relaxed;

    /// An arena whose byte at address `a` is `pattern[a % pattern.len()]` (the metadata base of these tests is a multiple of 4096), counting its reads; or one that refuses.
    struct KeyArena {
        pattern: Vec<u8>,
        reads: Cell<u32>,
        refuse: Option<&'static str>,
    }

    impl KeyArena {
        fn of(pattern: &[u8]) -> KeyArena {
            KeyArena { pattern: pattern.to_vec(), reads: Cell::new(0), refuse: None }
        }
    }

    impl Arena for KeyArena {
        fn locate(&self, _r: GuestRange) -> Result<BufRef, &'static str> {
            Err(hole::ARENA_GAP)
        }
        fn save_hole(&self, _r: GuestRange) -> Option<&str> {
            None
        }
        fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
            self.reads.set(self.reads.get() + 1);
            if let Some(why) = self.refuse {
                return Err(why);
            }
            for (i, b) in out.iter_mut().enumerate() {
                *b = self.pattern[(r.base as usize + i) % self.pattern.len()];
            }
            Ok(())
        }
    }

    /// A made-up T# of a DCC texture at `base`: RGBA8 (format 56), swizzle mode 27, one level, pipe aligned, alpha on the MSB, the metadata `0x10_0000` after the data.
    fn spec_at(base: u64, width: u32, height: u32) -> TextureSpec {
        let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
        let (w, h) = (width - 1, height - 1);
        let meta = (base + 0x10_0000) >> 8;
        let on = DCC_ENABLE | DCC_PIPE_ALIGNED | DCC_ALPHA_ON_MSB;
        let words = [(base >> 8) as u32, (56 << 20) | ((w & 3) << 30), (w >> 2) | (h << 14), dst | (27 << 20) | (9 << 28), 0, 0, on | (((meta & 0xFF) as u32) << 24), (meta >> 8) as u32];
        texture_spec(&words).expect("a DCC T#")
    }

    fn live() -> NativeImages<ImageCensusOnly> {
        let mut s = NativeImages::<ImageCensusOnly>::with_diagnostics();
        s.retirement.live_retire = true;
        s
    }

    fn carrying() -> NativeImages<ImageCensusOnly> {
        let mut s = live();
        s.stand.carry = true;
        s
    }

    fn said(im: &NativeImages<ImageCensusOnly>) -> Vec<&'static str> {
        im.refills.meta_writes.said.iter().map(|(_, r)| *r).collect()
    }

    /// The metadata bytes of `s` as `carry_keys_start` reads them (from the allocation's block, `skip` bytes before the metadata): byte `a` is `pattern[a % len]`.
    fn bytes_of(s: &TextureSpec, pattern: &[u8]) -> (Vec<u8>, usize, u64) {
        let (lo, size) = texture_dcc_meta(s).expect("extent");
        let base = dcckeymap::aligned_base(lo).min(lo);
        let keys: Vec<u8> = (base..lo + size).map(|a| pattern[(a as usize) % pattern.len()]).collect();
        (keys, (lo - base) as usize, lo)
    }

    fn made_of(im: &NativeImages<ImageCensusOnly>, s: &TextureSpec, pattern: &[u8]) -> Result<KeysMade, (&'static str, String)> {
        let (keys, skip, lo) = bytes_of(s, pattern);
        im.keys_of_bytes(s, &keys, skip, lo)
    }

    fn meta_range(s: &TextureSpec) -> (u64, u64) {
        let (lo, size) = texture_dcc_meta(s).expect("extent");
        (lo, lo + size)
    }

    fn unoffered_device() {
        vkformat::made_up_device(Some((true, std::collections::HashMap::new())));
    }

    /// Every key value has its route (the key set: Mesa `si_pipe.h` `DCC_CODE` and `GFX9_DCC_CLEAR_SINGLE`, PAL `Gfx9DccClearColor`, see the module text): the four clear
    /// codes are their colours, 0xFF is plain, 0x20 is the writer's registers' colour (refused with none recorded: AMD's rule), 0x10 is composed (alone or beside others), keys of
    /// different kinds are composed by tile, and a key that is no code is the named refusal (a compressed block).
    #[test]
    fn dcc_key_carry_every_key_value_has_its_route() {
        let s = spec_at(0x10_bf90_0000, 64, 64);
        let mut im = live();
        for key in [0x00u8, 0x40, 0x80, 0xC0] {
            assert!(matches!(made_of(&im, &s, &[key]), Ok(KeysMade::Clear(_))), "{key:#x}");
        }
        assert!(matches!(made_of(&im, &s, &[0xFF]), Ok(KeysMade::Plain)));
        assert!(matches!(made_of(&im, &s, &[0x20]), Err((r, _)) if r == metaclear::name::TEXTURE_DCC_REGISTER_CLEAR_UNREAD), "no writer recorded");
        assert!(matches!(made_of(&im, &s, &[0x10]), Ok(KeysMade::Compose(c)) if c.clears.is_empty() && c.singles.len() == 64), "every tile a single");
        assert!(matches!(made_of(&im, &s, &[0x37]), Err((r, _)) if r == metaclear::name::DCC_CODE_UNKNOWN), "no code");
        assert!(matches!(made_of(&im, &s, &[0xFF, 0x00]), Ok(KeysMade::Compose(_))), "data beside a clear");
        assert!(matches!(made_of(&im, &s, &[0xFF, 0x40]), Ok(KeysMade::Compose(c)) if c.clears.len() == 1 && c.singles.is_empty()), "a clear beside data");
        assert!(matches!(made_of(&im, &s, &[0xFF, 0x10]), Ok(KeysMade::Compose(c)) if c.clears.is_empty() && c.singles.len() == 32), "comp to single beside data");
        assert!(matches!(made_of(&im, &s, &[0xFF, 0x37]), Err((r, _)) if r == why::BLOCK_ENCODED), "a compressed block beside data");
        assert!(matches!(made_of(&im, &s, &[0xFF, 0x20]), Err((r, _)) if r == metaclear::name::TEXTURE_DCC_REGISTER_CLEAR_UNREAD), "a register clear beside data, no writer");
        // 0x20 takes the colour of the clear registers the writer set; a writer of another format stays refused.
        let words = [0xFF80_4020u32, 0];
        im.active.register_clear_words.insert(s.t.base, crate::gpu::native_frame::images::create::RegisterClear { words, format: s.format, comp_swap: 0 });
        assert!(matches!(made_of(&im, &s, &[0x20]), Ok(KeysMade::Clear(_))), "the writer's registers");
        assert!(matches!(made_of(&im, &s, &[0xFF, 0x20]), Ok(KeysMade::Compose(c)) if c.clears.len() == 1), "the writer's registers beside data");
        im.active.register_clear_words.insert(s.t.base, crate::gpu::native_frame::images::create::RegisterClear { words, format: vk::Format::R16G16B16A16_SFLOAT, comp_swap: 0 });
        assert!(matches!(made_of(&im, &s, &[0x20]), Err((r, _)) if r == why::REGISTER_WRITER_FORMAT), "a writer of another format");
    }

    /// A stale carried fill is no refusal under carry, and counted; a span with no stale overlap is neither. Carry off: the refusal as before.
    #[test]
    fn dcc_key_carry_stale_fill_is_passed_only_under_carry() {
        let s = spec_at(0x10_bf90_0000, 64, 64);
        let (lo, hi) = meta_range(&s);
        let mut im = live();
        im.refills.meta_writes.stale.add(lo, hi);
        assert_eq!(im.stale_carried_meta(lo, hi), Err(why::FILL_STALE));
        assert_eq!(im.refills.meta_writes.stale_passed.load(Relaxed), 0);
        assert_eq!(im.dcc_unfilled_start(&s), DccStart::FillNotTaken(why::FILL_STALE));
        im.stand.carry = true;
        assert_eq!(im.stale_carried_meta(lo, hi), Ok(()));
        assert_eq!(im.stale_carried_meta(hi + 0x1000, hi + 0x2000), Ok(()), "no stale span there");
        assert_eq!(im.refills.meta_writes.stale_passed.load(Relaxed), 1);
        assert_eq!(im.carried_stale_overlap(lo, hi), Err(why::FILL_STALE), "the observation still says stale");
        assert_eq!(im.dcc_unfilled_start(&s), DccStart::NoFill, "the stale span is no fill and no refusal: what is left decides");
    }

    /// The route by the proof that ended: a writer of unknown extent (memory read once), metadata a GPU command wrote (nothing read, plain texels), a partial fill (plain
    /// texels), and the arena's own refusal of a pending GPU write (plain texels). Carry off, or no live engine: nothing taken, nothing read.
    #[test]
    fn dcc_key_carry_the_proof_that_ended_decides_the_route() {
        let s = spec_at(0x10_bf90_0000, 64, 64);
        let (lo, hi) = meta_range(&s);
        // An unknown writer that never ran: the keys are the CPU's, read once.
        let arena = KeyArena::of(&[0x40]);
        let mut im = carrying();
        ImageStore::memory_write_unknown(&mut im);
        let k = im.carry_keys_start(&arena, &s).expect("the keys are taken again");
        assert!(matches!(k.keys, KeysMade::Clear(_)) && k.held && k.why == why::WRITER_UNKNOWN);
        assert_eq!(arena.reads.get(), 1);
        assert_eq!(im.refills.meta_writes.retaken.get(&(why::WRITER_UNKNOWN, "clear")), Some(&1));
        // The same read refused (a pending GPU write over it): plain texels, not held.
        let mut refusing = KeyArena::of(&[0x40]);
        refusing.refuse = Some("gpu_write_pending_fixture");
        let mut im = carrying();
        ImageStore::memory_write_unknown(&mut im);
        let k = im.carry_keys_start(&refusing, &s).expect("plain texels");
        assert!(matches!(k.keys, KeysMade::Plain) && !k.held);
        assert_eq!(im.refills.meta_writes.retaken.get(&(why::WRITER_UNKNOWN, "plain_unproven")), Some(&1));
        // A GPU command wrote the metadata: nothing is read (a CPU read of GPU memory is not native), the texels stand as plain.
        let arena = KeyArena::of(&[0x40]);
        let mut im = carrying();
        ImageStore::memory_written(&mut im, GuestRange { base: lo, len: hi - lo });
        let k = im.carry_keys_start(&arena, &s).expect("plain texels");
        assert!(matches!(k.keys, KeysMade::Plain) && !k.held && k.why == why::DEVICE_WRITTEN);
        assert_eq!(arena.reads.get(), 0);
        // A fill over part of the metadata: the same.
        let mut im = carrying();
        ImageStore::meta_filled(&mut im, GuestRange { base: lo, len: (hi - lo) / 2 }, 0);
        let k = im.carry_keys_start(&arena, &s).expect("plain texels");
        assert!(matches!(k.keys, KeysMade::Plain) && !k.held && k.why == crate::gpu::native_frame::images::name::TEXTURE_DCC_FILL_PARTIAL);
        assert_eq!(arena.reads.get(), 0);
        // Must change nothing: carry off, and a replay engine, take nothing and read nothing.
        for (what, mut im) in [("carry off", live()), ("replay", { let mut r = carrying(); r.retirement.live_retire = false; r })] {
            ImageStore::memory_write_unknown(&mut im);
            im.meta_writes_unknown();
            assert!(im.carry_keys_start(&arena, &s).is_none(), "{what}");
            assert!(im.refills.meta_writes.retaken.is_empty(), "{what}");
        }
        assert_eq!(arena.reads.get(), 0);
        // The cases a fill or a clear takes at the bind are not asked: a whole fill of a code waits for the bind that applies it.
        let mut im = carrying();
        ImageStore::meta_filled(&mut im, GuestRange { base: lo, len: hi - lo }, 0xC0C0_C0C0);
        assert!(im.carry_keys_start(&arena, &s).is_none());
        // Keys that stay refusals, each named: no code, and 0x20 with no writer recorded.
        for (pattern, reason) in [(0x37u8, metaclear::name::DCC_CODE_UNKNOWN), (0x20, metaclear::name::TEXTURE_DCC_REGISTER_CLEAR_UNREAD)] {
            let arena = KeyArena::of(&[pattern]);
            let mut im = carrying();
            ImageStore::memory_write_unknown(&mut im);
            assert!(im.carry_keys_start(&arena, &s).is_none(), "{pattern:#x}");
            assert_eq!(said(&im), [reason], "{pattern:#x}");
        }
    }

    /// A whole comp to single fill and keys of different kinds are composed (copies only); a device that offers no copies leaves the named refusal and makes nothing.
    #[test]
    fn dcc_key_carry_compose_needs_the_copies_the_device_offers() {
        let s = spec_at(0x10_bf90_0000, 64, 64);
        let (lo, hi) = meta_range(&s);
        unoffered_device();
        let mut im = carrying();
        ImageStore::meta_filled(&mut im, GuestRange { base: lo, len: hi - lo }, 0x1010_1010);
        assert_eq!(im.dcc_unfilled_start(&s), DccStart::FillNotTaken(metaclear::name::DCC_COMP_TO_SINGLE));
        assert!(im.carry_keys_start(&KeyArena::of(&[0xFF]), &s).is_none());
        assert_eq!(said(&im), [why::COMPOSE_UNOFFERED]);
        let mut im = carrying();
        let arena = KeyArena::of(&[0xFF, 0x00]);
        assert!(im.carry_keys_start(&arena, &s).is_none());
        assert_eq!(said(&im), [why::COMPOSE_UNOFFERED]);
        assert!(im.refills.meta_writes.retaken.is_empty(), "nothing was taken");
        vkformat::made_up_device(None);
    }

    /// A layout no key place is known for takes the plain texels (counted); a refusal that has no PC way stays a refusal.
    #[test]
    fn dcc_key_carry_unaddressed_keys_take_plain_texels() {
        let s = spec_at(0x10_bf90_0000, 64, 64);
        let mut im = carrying();
        let k = im.carry_finish(&s, why::WRITER_UNKNOWN, Err((dcckeymap::MODE_UNADDRESSED, String::new())), true, "memory").expect("plain texels");
        assert!(matches!(k.keys, KeysMade::Plain) && !k.held);
        let k = im.carry_finish(&s, why::WRITER_UNKNOWN, Err((dcckeymap::TAIL_UNADDRESSED, String::new())), true, "memory").expect("plain texels");
        assert!(matches!(k.keys, KeysMade::Plain) && !k.held);
        assert_eq!(im.refills.meta_writes.retaken.get(&(why::WRITER_UNKNOWN, "plain_unaddressed")), Some(&2));
        assert!(im.carry_finish(&s, why::WRITER_UNKNOWN, Err((why::BLOCK_ENCODED, " (key 0x37 at +0x0)".to_string())), true, "memory").is_none());
        // `said` holds every printed line, the plain route's and the refusal's: one line per (texture, name).
        assert_eq!(said(&im), ["plain_unaddressed", why::BLOCK_ENCODED]);
    }

    /// The first-bind line: a retaken start has its own case and carries the reason; a store-only bind does not turn it into a deferred hole.
    #[test]
    fn dcc_key_carry_the_start_case_names_the_reason() {
        let start = DccStart::KeysRetaken(why::WRITER_UNKNOWN);
        assert_eq!((start.case(), start.detail(), start.booked()), ("keys_retaken", why::WRITER_UNKNOWN, false));
        assert_eq!(start.when_store_only(false), start);
        assert_eq!(start.when_store_only(true), start);
    }
}
