//! Levels of a held image that nothing ever wrote into it ("never held"), and the arena's bytes that are their contents (fixlive6).
//!
//! An image the engine made over guest memory holds, level by level, only what put texels into it: an upload at its creation (`Entry::filled`,
//! the interval of levels the creating T# viewed), a recorded write (the ledger's rows), a refill of the arena's newer bytes (`refill.rs`) or a
//! copy from another image. A level of the image that none of them reached holds nothing of the memory: its bytes ARE the arena's, because the
//! console reads the memory and the engine's image never took a texel of it. Vulkan, "Memory Aliasing": the contents of memory seen through an
//! image are defined by the writes made through that image (or its aliases) and the bytes copied into it explicitly ("Copying Data Between
//! Buffers and Images"); where nothing wrote the image, the memory's bytes are the memory's, so the copy that gives them is the engine's.
//!
//! * A read of such a level (a texture or storage view through a T# whose reach meets it, `view_levels_check`) is served before the command
//!   by the refill the engine already has (`refill_run`: the device detile of the bytes a recorded command wrote, the CPU's staging of the
//!   others, the layer's own newer bytes written back first), by marking the (level, layer) cells as owed. The ledger then proves the cells
//!   (`initialize_cell`), so the check passes with no new rule of its own.
//! * A guest sync (`guestsync.rs`, the image's bytes given to a buffer reader of its memory) does not copy such a level back and does not
//!   refuse the layer because of it: the memory already holds what the level would have given.
//!
//! "Never held" is the conservative side of the question: the book (`Contents::written_levels`) is only ever added to while the surface lives
//! (a grow or a made-again image at the base keeps it), a level any command attempted, recorded or had refused is in it, and a surface that
//! was carried incomplete or is compressed is never asked. A level that is not provably never held keeps the refusal it had
//! (`texture_view_unfilled`, `read_before_write`, `image_contents_unproven`).
//!
//! Every surface kind (fixlive6b, G272). The rule is about what wrote the image's levels, not about how the image is shaped, so each kind of
//! surface is asked, with the route that kind's refill already has:
//! * A plain 2D or array colour texture (fixlive6): the buffer-to-image copy of the detile or the staged bytes.
//! * A volume: the same copy through the thick layout's own detile (`device_layer`: `Layout::device_words` with the mip's depth, the route the
//!   image's creation upload takes for every level of a volume). The refill's stride rule takes a volume's base level only for a cell some write
//!   marked; a never-held cell is owed under `Record::never` and the rule stands aside for it alone (`Record::volume_strict`).
//! * A multisampled colour image (one level): the refill's multisample store kernel (`refill_msaa.rs`), where the device offers it
//!   (`msaa_refill_served`); where it does not, the view is refused by the refill's own name for it (`image_msaa_copy_unserved`, or
//!   `image_refill_depth_range`), which says why: Vulkan's `vkCmdCopyBufferToImage` needs a one-sample image and nothing else gives the fragments.
//! * A render target the engine made (`Made::Color`): a draw's write is a ledger row like any other (attempted, recorded, refused or dropped
//!   rows are the book), so a level no row names was never drawn into. Its frame-start holes (`pending`, the names creation left) are each
//!   owned by a cell or by the image (fixlive6c, `pending_owner`): a hole whose cause the vouching below already tests per cell (a save hole,
//!   skipped writers, a second home, memory the GPU wrote as a buffer that the refill's device route detiles) is the cell's, and the rule
//!   serves the cell like any never-held level; a hole that is the image's (compression metadata, a depth plane's, carried or unproven
//!   contents, a layout nobody knows) keeps today's answer, by its own name.
//! * A sparse image: only a cell the page table makes resident is the arena's (`SparseRecord::mask`); a cell no page backs reads as the device's
//!   zero value, which the image's creation already took as proven (Vulkan sparse, `residencyNonResidentStrict`), so it is proven the same way
//!   here and nothing is copied for it.
//! * A depth image (Z_16 and Z_32_FLOAT, `guest_plane`): a depth plane has no per-level view check (`depth_contents` is per plane and layer, a
//!   T# of the plane returns before `view_levels_check`), so the rule serves nothing for it; a buffer reader's layer sync skips its never-held
//!   levels as a colour one does (`guestsync.rs`). The stencil plane is memory of its own with one level, never a level of the depth plane.
//!
//! Cost. Per T# use that passes its check: nothing. Per refused view check (the case that was a refusal): one pass over the levels of the
//! reach (a few ordered-set range lookups per level). Per level served: once the refill's own cost (a detile dispatch and one copy, or one
//! staging copy: about three times the level's bytes, or one time for the CPU route). Per frame boundary: one pass over the frame's rows
//! (`begin_write_frame` already walks them) and one retain over the book. Per synced layer: one test per mip.

use super::*;
use std::sync::{
    OnceLock,
    atomic::{AtomicUsize, Ordering},
};

/// Select a queue and inclusive command sequence range for this live-only probe.
struct ProbeWindow {
    queue: u16,
    first: u64,
    last: u64,
}

impl ProbeWindow {
    fn parse(value: &str) -> Option<Self> {
        let (queue, seq) = value.split_once(':')?;
        let queue = if queue == "gfx" { u16::MAX } else { queue.strip_prefix('q')?.parse().ok()? };
        let (first, last) = seq.split_once('-').unwrap_or((seq, seq));
        let first = first.parse().ok()?;
        let last = last.parse().ok()?;
        (first <= last && last < 1 << compute::CMD_SEQ_BITS).then_some(Self { queue, first, last })
    }

    fn contains(&self, cmd: u64) -> bool {
        cmd >> compute::CMD_SEQ_BITS == u64::from(self.queue)
            && (self.first..=self.last).contains(&compute::cmd_seq(cmd))
    }
}

const PROBE_LIMIT: usize = 64;

pub(in crate::gpu::native_frame::images) struct NeverHeldProbe(usize);

impl NeverHeldProbe {
    #[cold]
    pub(in crate::gpu::native_frame::images) fn begin<D: ImageDiagnostics>(
        images: &NativeImages<D>,
        base: u64,
        raw: &[u32; 8],
        levels: (u32, u32),
        layers: (u32, u32),
        write: bool,
        reads: bool,
        initial: &'static str,
    ) -> Option<Self> {
        if !images.retirement.live_retire {
            return None;
        }
        static WINDOW: OnceLock<Option<ProbeWindow>> = OnceLock::new();
        static SAMPLES: AtomicUsize = AtomicUsize::new(0);
        let cmd = images.contents.ledger.cmd;
        let window = WINDOW.get_or_init(|| {
            ProbeWindow::parse(&std::env::var("DS_LIVE_NEVER_HELD_TRACE").ok()?)
        }).as_ref()?;
        if !window.contains(cmd) {
            return None;
        }
        // Match ordinals are shared by queues. Only the first exhausted reservation logs a gap.
        let Ok(id) = SAMPLES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
            (n <= PROBE_LIMIT).then_some(n + 1)
        }) else {
            return None;
        };
        if id == PROBE_LIMIT {
            crate::info!("NFRAME LIVE never_held_probe limit={PROBE_LIMIT} dropped_from_cmd={}", compute::cmd_name(cmd));
            return None;
        }
        let entry = &images.active.surfaces[&base];
        let frame = images.contents.frame_no;
        let shape = (entry.made, entry.aspect, entry.format, entry.width, entry.height,
            entry.depth, entry.levels, entry.layers, entry.samples, entry.sw_mode);
        crate::info!("NFRAME LIVE never_held_probe id={id} stage=initial cmd={} frame={frame} base={base:#x} image={:#x} raw={raw:08x?} levels_inclusive={levels:?} layers_first_count={layers:?} write={write} reads={reads} reason={initial} shape={shape:?} filled={:?} range_base_len={:x?} slice={:x?} dcc={} metadata={} incomplete={} sparse={}",
            compute::cmd_name(cmd), entry.image.as_raw(), entry.filled, entry.range, entry.slice,
            entry.dcc, entry.metadata, entry.incomplete, entry.sparse.is_some());
        Some(Self(id))
    }

    #[cold]
    fn stop(&self, stage: &'static str, why: &str, point: Point) {
        crate::info!("NFRAME LIVE never_held_probe id={} stage={stage} reason={why:?} at={point:x?}", self.0);
    }

    #[cold]
    fn served(&self, unbound: usize, refill: usize, added: usize, result: Result<(), &'static str>) {
        crate::info!("NFRAME LIVE never_held_probe id={} stage=refill unbound={unbound} refill={refill} newly_owed={added} result={result:?}", self.0);
    }

    #[cold]
    pub(in crate::gpu::native_frame::images) fn view_refused<D: ImageDiagnostics>(
        &self, images: &NativeImages<D>, base: u64, levels: (u32, u32),
        layers: (u32, u32), stage: &'static str, refusal: Option<&'static str>,
    ) {
        let Some(why) = refusal else {
            self.stop(stage, "no_view_refusal", Point::View);
            return;
        };
        let Some(e) = images.active.surfaces.get(&base) else {
            self.stop(stage, why, Point::View);
            return;
        };
        let ledger = &images.contents.ledger;
        // The check names a refused writer only at a level the view doesn't have.
        let first = (levels.0..=levels.1.max(levels.0))
            .filter(|l| !(e.filled.0..=e.filled.1).contains(l))
            .filter(|&l| !ledger.level_recorded(base, l, layers))
            .find_map(|l| layer_span(layers).find(|&y| {
                if why == hole::READ_BEFORE_WRITE {
                    ledger.refused.contains(&(base, l, y))
                } else {
                    !ledger.cover_full(&(base, l, y))
                }
            }).map(|y| Point::Cell(l, y, None)));
        self.stop(stage, why, first.unwrap_or(Point::View));
    }
}

/// Where the real check stopped. Cell ranges, when available, are half-open guest byte intervals.
#[derive(Clone, Copy, Debug)]
enum Point {
    View,
    Level(u32),
    Cell(u32, u32, Option<(u64, u64)>),
}

#[derive(Clone, Copy)]
struct Block<'a> {
    why: &'a str,
    point: Point,
}

impl Block<'_> {
    fn report(self, probe: Option<&NeverHeldProbe>, stage: &'static str) {
        if let Some(probe) = probe {
            probe.stop(stage, self.why, self.point);
        }
    }
}

/// The bit of `level` in a level mask; a level of 32 or more is every bit (it counts as written: the conservative side).
#[inline]
pub(in crate::gpu::native_frame::images) fn level_bit(level: u32) -> u32 {
    if level < 32 { 1 << level } else { u32::MAX }
}

/// Whether `level` is in the level mask `mask` (a level of 32 or more is in no mask a caller of `never_held_mask` made).
#[inline]
pub(in crate::gpu::native_frame::images) fn in_mask(mask: u32, level: u32) -> bool {
    level < 32 && mask & (1 << level) != 0
}

/// Who answers for one frame-start hole a render target's creation named (`Entry::pending`, fixlive6c).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum HoleOwner {
    /// The hole is about the bytes of a cell, and the cell's own vouching (`never_held_cells_of`: no save hole, resident, no skipped writer or voided
    /// write, no second home) and the refill's route (its device detile of memory the GPU wrote, its own refusals by name) decide it: the rule
    /// serves the cell, or the view keeps the name the refusal gives.
    Cell,
    /// The hole is the image's, or its cause is not one a cell test sees (compression metadata, a depth plane's hole, carried or unproven
    /// contents, a layout nobody knows, an unnamed name): the surface is not asked and keeps today's answer.
    Image,
}

/// Who reads the levels (fixlive6d): the answer to a frame-start hole depends on what the reader does with the memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum Reader {
    /// A buffer read (a shader's buffer descriptor, a copy, a DMA): RDNA2 ISA, Table "Buffer Resource Descriptor" has no compression or metadata
    /// field, so a buffer read takes the memory as stored whatever carries it.
    Buffer,
    /// A texture read through a T#. `meta`: its word 6 bit 21, "Compression Enable: enable delta color compression (DCC)" (RDNA2 ISA, Table 45, bit 213;
    /// Mesa `ac_descriptors.c` sets it whenever the T# carries the metadata address, DCC or Z/S HTILE): with it clear the TA reads the data bytes as stored.
    Texture { meta: bool },
}

impl Reader {
    /// The reader of a T# with the words `raw`.
    pub(in crate::gpu::native_frame::images) fn of_tsharp(raw: &[u32; 8]) -> Self {
        Reader::Texture { meta: crate::gpu::native_frame::images::tsharp::guest_compression_enabled(raw) }
    }
}

/// The owner of the frame-start hole `pending` of the surface `e` for `reader` (every name creation, a clear or an alias can leave in
/// `Entry::pending`; a name not listed is the image's, the conservative side). The cell's names for every reader, each with its source:
/// * `read_before_write`: a save hole of GPU image contents (`hole_name_of_save_kind`) or bytes only a skipped writer made (`source_voided`): the cell
///   tests `arena.save_hole`, `refills.voided` and `has_skipped_writer`.
/// * `desc_gpu_written_load` and `desc_block_gpu_written`: the CPU's bytes under the range are not the device's (`take_pending_write_name`): the
///   arena's device copy holds them and the refill's device route detiles them (`image_gpu_detile_unavailable` when the device has no kernel).
/// * `image_two_homes`: another image holds newer bytes over the range (`two_homes`, tested per cell).
/// * `image_gpu_detile_unavailable`: the device route is not offered; the refill names it again if the cell is served.
///
/// The names that say how the PS5 reads the data through metadata (fixlive6d), the cell's for the readers that take none:
/// * a `Reader::Buffer` (`target_dcc`, `target_htile`, `target_depth`, `target_stencil`, `image_msaa_depth_contents_unserved`): the metadata is no part
///   of a buffer read, and a level the image never wrote is the memory's bytes.
/// * a `Reader::Texture { meta: false }` of a one-sample surface (`target_dcc`): the T# does not enable compression, so the TA reads the data bytes as
///   stored, which the plain refill copies. A T# with `meta` set keeps the name: the PC way (the DCC compose of `texture_dcc_from_keys`) is the DCC key
///   code's, which has no pure per-read form here (the next pass); a multisampled target's FMASK has no held text for its compressed encoding.
/// * `carry_incomplete`: the owner of every name it carried (`Entry::carried`); nothing carried is the cell's (the surface was carried with no hole
///   named); a surface carried because its earlier frames may have written it incompletely carries itself, which is the image's.
/// Pure; a few comparisons, run per asked surface.
pub(in crate::gpu::native_frame::images) fn hole_owner(pending: &str, reader: Reader, e: &Entry) -> HoleOwner {
    match pending {
        hole::READ_BEFORE_WRITE | name::IMAGE_TWO_HOMES | name::IMAGE_GPU_DETILE_UNAVAILABLE
        | crate::gpu::native_frame::compute::refusal::DESC_GPU_WRITTEN_LOAD | crate::gpu::native_frame::live::name::DESC_BLOCK_GPU_WRITTEN => HoleOwner::Cell,
        name::TARGET_DCC if reader == (Reader::Texture { meta: false }) && e.samples == 1 => HoleOwner::Cell,
        name::TARGET_DCC | name::TARGET_HTILE | "target_depth" | name::TARGET_STENCIL | name::IMAGE_MSAA_DEPTH if reader == Reader::Buffer => HoleOwner::Cell,
        name::CARRY_INCOMPLETE => {
            if e.carried.iter().all(|n| n != name::CARRY_INCOMPLETE && hole_owner(n, reader, e) == HoleOwner::Cell) { HoleOwner::Cell } else { HoleOwner::Image }
        }
        _ => HoleOwner::Image,
    }
}

/// The names a first touch of a later frame carries instead of the frame-start holes `pending` (`Entry::carried`): the names `pending` held but
/// `carry_incomplete` itself, and, when `pending` was already the carry, the names that carry held (`carried`). In order, no repeat. Pure.
pub(in crate::gpu::native_frame::images) fn carried_names(pending: &[String], carried: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for n in pending.iter().filter(|n| *n != name::CARRY_INCOMPLETE) {
        if !out.contains(n) {
            out.push(n.clone());
        }
    }
    if pending.iter().any(|n| n == name::CARRY_INCOMPLETE) {
        for n in carried {
            if !out.contains(n) {
                out.push(n.clone());
            }
        }
    }
    out
}

/// The levels `lo..=hi` that `skip` does not leave out, as the runs `(first, last)` they form. Pure. Empty: every level is left out.
pub(in crate::gpu::native_frame::images) fn runs_without(lo: u32, hi: u32, skip: impl Fn(u32) -> bool) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    if hi < lo {
        return out;
    }
    for l in lo..=hi {
        if skip(l) {
            continue;
        }
        match out.last_mut() {
            Some(run) if run.1 + 1 == l => run.1 = l,
            _ => out.push((l, l)),
        }
    }
    out
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The levels of the surface at `base` any command attempted, recorded or had refused in an earlier frame (the book), or in this one (the
    /// ledger's rows).
    pub(in crate::gpu::native_frame::images) fn written_level_mask(&self, base: u64) -> u32 {
        let l = &self.contents.ledger;
        let mut mask = self.contents.written_levels.get(&base).copied().unwrap_or(0);
        for &(_, level) in l.attempted.range((base, 0)..=(base, u32::MAX)) {
            mask |= level_bit(level);
        }
        for set in [&l.recorded, &l.refused, &l.dropped] {
            for &(_, level, _) in set.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)) {
                mask |= level_bit(level);
            }
        }
        mask
    }

    /// The levels of the surface at `base` whose attempted, recorded, refused or dropped rows may have reached its STENCIL aspect, in an earlier
    /// frame (the stencil book) or this one (the ledger's stencil rows). A subset of `written_level_mask`: a depth-only write is not here.
    pub(in crate::gpu::native_frame::images) fn stencil_level_mask(&self, base: u64) -> u32 {
        let mut mask = self.contents.stencil_levels.get(&base).copied().unwrap_or(0);
        for &(_, level) in self.contents.ledger.stencil.range((base, 0)..=(base, u32::MAX)) {
            mask |= level_bit(level);
        }
        mask
    }

    /// Whether `level` of the held colour texture `e` (at `base`) holds nothing of the memory: no upload put texels there (`filled`), no cover
    /// proves it, and no command ever attempted, recorded or had refused a write of it while the surface lived. Pure; cost: see the module text.
    pub(in crate::gpu::native_frame::images) fn level_never_held(&self, base: u64, e: &Entry, level: u32, reader: Reader) -> bool {
        Self::asked_by(e, reader) && Self::never_by(e, level, self.written_level_mask(base))
    }

    /// A surface the engine can read the memory's bytes of as plain texels and that no writer of unknown extent may have reached: its colour
    /// plane, or the depth plane of a Z_16 or Z_32_FLOAT image (`guestsync::guest_plane`), of any shape (volume, multisampled, sparse, with a stencil
    /// plane) and any maker, but never a compressed or carried-incomplete surface (the bytes are the console compressor's, or a writer of
    /// unknown extent may have reached them), and a render target only once its frame-start holes are named (`pending`) and each is the cell's for
    /// `reader` (`hole_owner`). A compressed surface (`Entry::compressed`: DCC or HTILE) is asked only by a reader that takes no metadata (fixlive6d): a
    /// buffer read, or a texture read whose T# does not enable compression, of a one-sample colour surface; the bytes it reads are the memory's as stored.
    fn asked_by(e: &Entry, reader: Reader) -> bool {
        Self::asked_by_check(e, reader).is_ok()
    }

    fn asked_by_check(e: &Entry, reader: Reader) -> Result<(), &str> {
        let plane = e.aspect == vk::ImageAspectFlags::COLOR
            || (e.aspect.contains(vk::ImageAspectFlags::DEPTH) && crate::gpu::native_frame::images::guestsync::guest_plane(e).is_some());
        let metadata_free = match reader {
            Reader::Buffer => true,
            Reader::Texture { meta } => !meta && e.samples == 1 && e.aspect == vk::ImageAspectFlags::COLOR,
        };
        if !plane {
            return Err("unsupported_plane");
        }
        if e.compressed() && !metadata_free {
            return Err("compressed_surface");
        }
        if e.incomplete {
            return Err("incomplete_surface");
        }
        if e.made != Made::Texture && let Some(name) = e.pending.iter().find(|n| hole_owner(n, reader, e) == HoleOwner::Image) {
            return Err(name);
        }
        Ok(())
    }

    /// The name a view of never-held levels of `e` is refused by when the kind has no route on this device: a multisampled image whose refill the
    /// device does not offer (`msaa_refill_served`) is `image_msaa_copy_unserved` (or `image_refill_depth_range`), the refill's own name for it. None:
    /// the kind is served. Pure.
    pub(in crate::gpu::native_frame::images) fn never_held_refusal(&self, e: &Entry) -> Option<&'static str> {
        let caps = self.transfer_caps();
        (e.samples > 1 && !msaa_refill_served(e, caps)).then(|| msaa_copy_refusal(Some(e), caps))
    }

    /// Whether the cell (`level`, `layer`) of the sparse image `e` is backed by no page: it reads as the device's zero value
    /// (`residencyNonResidentStrict`), which is what the memory of an unmapped page gives; the image's creation proves such cells the same way.
    fn cell_unbound(&self, e: &Entry, level: u32, layer: u32) -> bool {
        e.sparse.and_then(|id| self.sparse.record(id)).is_some_and(|r| !r.mask.resident(layer, level))
    }

    fn never_by(e: &Entry, level: u32, written: u32) -> bool {
        level < e.levels && level < 32 && !(e.filled.0..=e.filled.1).contains(&level) && written & level_bit(level) == 0
    }

    /// The mask of the levels of `e` that are never held (`level_never_held`); 0 for a surface that is never asked. Cost: one `written_level_mask`.
    pub(in crate::gpu::native_frame::images) fn never_held_mask(&self, base: u64, e: &Entry, reader: Reader) -> u32 {
        if !Self::asked_by(e, reader) {
            return 0;
        }
        let written = self.written_level_mask(base);
        (0..e.levels.min(32)).filter(|&l| Self::never_by(e, l, written)).fold(0, |m, l| m | level_bit(l))
    }

    /// Whether a view of the levels `levels` and `layers` of the surface at `base` meets a level that is never held and every other level it
    /// meets is proven (`filled`, or a recorded write's cover): the view is a case for `serve_never_held`. Engine-side facts only (no arena),
    /// so the survey and the act agree on what is served. Pure.
    pub(in crate::gpu::native_frame::images) fn serves_never_held(&self, base: u64, levels: (u32, u32), layers: (u32, u32), reader: Reader) -> bool {
        self.check_never_held_view(base, levels, layers, reader).is_ok()
    }

    fn check_never_held_view(&self, base: u64, levels: (u32, u32), layers: (u32, u32), reader: Reader) -> Result<&Entry, Block<'_>> {
        let e = self.active.surfaces.get(&base)
            .ok_or(Block { why: "no_held_surface", point: Point::View })?;
        let mut any = false;
        for l in levels.0..=levels.1.max(levels.0) {
            if (e.filled.0..=e.filled.1).contains(&l) || self.contents.ledger.level_recorded(base, l, layers) {
                continue;
            }
            let point = Point::Level(l);
            Self::asked_by_check(e, reader).map_err(|why| Block { why, point })?;
            let written = self.written_level_mask(base);
            if !Self::never_by(e, l, written) {
                let why = if l >= e.levels || l >= u32::BITS { "level_out_of_range" } else { "level_may_have_been_written" };
                return Err(Block { why, point });
            }
            any = true;
        }
        any.then_some(e).ok_or(Block { why: "no_unproven_level", point: Point::View })
    }

    /// The frame's rows go into the book: every level a command attempted, recorded or had refused (this frame's rows and the parked images'),
    /// and the book of a base no surface holds any more is dropped (a surface made fresh over that memory starts a new book). Called at the
    /// frame boundary before the rows expire (`begin_write_frame`). Cost: one pass over the frame's rows and one retain over the book.
    pub(in crate::gpu::native_frame::images) fn fold_written_levels(&mut self) {
        let book = &mut self.contents.written_levels;
        let l = &self.contents.ledger;
        for &(base, level) in &l.attempted {
            *book.entry(base).or_insert(0) |= level_bit(level);
        }
        for set in [&l.recorded, &l.refused, &l.dropped] {
            for &(base, level, _) in set {
                *book.entry(base).or_insert(0) |= level_bit(level);
            }
        }
        for (base, list) in &self.contents.parked {
            for p in list {
                let r = &p.rows;
                for &(b, level) in &r.attempted {
                    *book.entry(b).or_insert(0) |= level_bit(level);
                }
                for &(b, level, _) in r.recorded.iter().chain(&r.refused).chain(&r.dropped) {
                    *book.entry(b).or_insert(0) |= level_bit(level);
                }
                book.entry(*base).or_insert(0);
            }
        }
        let (active, parked) = (&self.active.surfaces, &self.contents.parked);
        book.retain(|b, _| active.contains_key(b) || parked.contains_key(b));
        // The stencil book (fixlive6d): the rows that may have reached the STENCIL aspect, folded the same way and dropped with the same retain.
        let stencil = &mut self.contents.stencil_levels;
        for &(base, level) in &l.stencil {
            *stencil.entry(base).or_insert(0) |= level_bit(level);
        }
        for list in self.contents.parked.values() {
            for p in list {
                for &(b, level) in &p.rows.stencil {
                    *stencil.entry(b).or_insert(0) |= level_bit(level);
                }
            }
        }
        stencil.retain(|b, _| active.contains_key(b) || parked.contains_key(b));
    }

    /// The cells (level, layer) of the view `levels`, `layers` of the surface at `base` that are the arena's to give: every level of the view that
    /// nothing proved is never held (`serves_never_held`) and the arena's bytes of its cells are the memory's (the layout gives the cell, no save
    /// hole, no non-resident memory, no skipped writer or two homes over it). None: not this case (a level that something wrote and nothing
    /// proved, a cell the arena cannot vouch for) and the check stays refused as it was. Pure; cost: one `reach` and a few range lookups per cell.
    pub(in crate::gpu::native_frame::images) fn never_held_cells(&self, arena: &dyn Arena, base: u64, levels: (u32, u32), layers: (u32, u32), reader: Reader) -> Option<Vec<(u32, u32)>> {
        self.never_held_cells_of(arena, base, levels, layers, reader).map(|(cells, _)| cells)
    }

    /// [`Self::never_held_cells`] with the cells of a sparse image no page backs (`cell_unbound`) apart: the second list is proven as the device's value
    /// and copies nothing. A depth or stencil plane is not served here (its reads have no per-level check; see the module text): None.
    pub(in crate::gpu::native_frame::images) fn never_held_cells_of(&self, arena: &dyn Arena, base: u64, levels: (u32, u32), layers: (u32, u32), reader: Reader) -> Option<(Vec<(u32, u32)>, Vec<(u32, u32)>)> {
        let e = self.check_never_held_view(base, levels, layers, reader).ok()?;
        self.check_never_held_cells(arena, base, e, levels, layers).ok()
    }

    fn check_never_held_cells<'a>(&self, arena: &'a dyn Arena, base: u64, e: &Entry,
        levels: (u32, u32), layers: (u32, u32),
    ) -> Result<(Vec<(u32, u32)>, Vec<(u32, u32)>), Block<'a>> {
        if e.aspect != vk::ImageAspectFlags::COLOR {
            return Err(Block { why: "non_color_view_refill", point: Point::View });
        }
        if let Err(why) = e.layout {
            return Err(Block { why: why.name(), point: Point::View });
        }
        let (Some((lo, _)), Some(slice)) = (e.range, e.slice) else {
            return Err(Block { why: "missing_surface_range_or_slice", point: Point::View });
        };
        if let Some(why) = arena.save_hole_at(base) {
            return Err(Block { why, point: Point::View });
        }
        if layers.0.saturating_add(layers.1.max(1)) > e.layers {
            return Err(Block { why: "layer_out_of_range", point: Point::View });
        }
        let mut cells: Vec<(u32, u32)> = Vec::new();
        let mut unbound: Vec<(u32, u32)> = Vec::new();
        for l in levels.0..=levels.1.min(e.levels.saturating_sub(1)) {
            if (e.filled.0..=e.filled.1).contains(&l) || self.contents.ledger.level_recorded(base, l, layers) {
                continue;
            }
            for y in layer_span(layers) {
                if self.contents.ledger.cover_full(&(base, l, y)) {
                    continue;
                }
                if self.cell_unbound(e, l, y) {
                    unbound.push((l, y));
                    continue;
                }
                let layer_base = lo + u64::from(y) * slice;
                // The cell's bytes in the layer (the refill's own reach rule); a cell the layout does not give is not served here.
                let window = take_reach(&mut Evaluation::<SealOff>::off(), e, l, y, layer_base, slice)
                    .ok_or(Block { why: "no_cell_byte_window", point: Point::Cell(l, y, None) })?;
                let (a, b) = (layer_base + window.0, layer_base + window.1);
                let r = GuestRange { base: a, len: b - a };
                // The arena's bytes are the console's only where no skipped or refused command wrote the memory after the bytes the arena holds,
                // the memory is resident and not a hole of the save, and no other surface's image holds newer bytes of it.
                let why = if arena.non_resident(r) {
                    Some("non_resident")
                } else if let Some(why) = arena.save_hole(r) {
                    Some(why)
                } else if self.refills.voided.overlaps(a, b) {
                    Some("voided_write")
                } else if self.contents.ledger.homes.has_skipped_writer(a, b) {
                    Some("skipped_writer")
                } else if !self.carrying() && self.two_homes(arena, base, a, b) {
                    // Unit N2c, G487 carry: no refusal. The other home's newer bytes are written back first by the act (`serve_never_held`,
                    // `carry_resolve_view_homes`), and the cell is then read from the memory.
                    Some(name::IMAGE_TWO_HOMES)
                } else {
                    None
                };
                if let Some(why) = why {
                    return Err(Block { why, point: Point::Cell(l, y, Some((a, b))) });
                }
                cells.push((l, y));
            }
        }
        (!cells.is_empty() || !unbound.is_empty()).then_some((cells, unbound))
            .ok_or(Block { why: "no_cells_to_serve", point: Point::View })
    }

    /// G487 carry (unit N2c): the other home of every cell of the view `levels`, `layers` of the surface at `base` that another image holds newer bytes of is
    /// written back to the arena first (`carry_two_homes`, once per window, remembered for this command by `CarryMemo`), so `check_never_held_cells` finds the
    /// arena's bytes the newest. Nothing for a surface with no layout, no range or no layer stride, or for a window already written back this command.
    /// Cost: one reach and one `two_homes` walk per cell; one write-back per window that has a second home.
    fn carry_resolve_view_homes(&mut self, io: &mut Io<'_>, base: u64, levels: (u32, u32), layers: (u32, u32)) {
        let mut windows: Vec<(u64, u64)> = Vec::new();
        {
            let Some(e) = self.active.surfaces.get(&base) else { return };
            let (Some((lo, _)), Some(slice)) = (e.range, e.slice) else { return };
            if e.layout.is_err() {
                return;
            }
            for l in levels.0..=levels.1.min(e.levels.saturating_sub(1)) {
                if (e.filled.0..=e.filled.1).contains(&l) || self.contents.ledger.level_recorded(base, l, layers) {
                    continue;
                }
                for y in layer_span(layers) {
                    if y >= e.layers || self.contents.ledger.cover_full(&(base, l, y)) || self.cell_unbound(e, l, y) {
                        continue;
                    }
                    let layer_base = lo + u64::from(y) * slice;
                    let Some(window) = take_reach(&mut Evaluation::<SealOff>::off(), e, l, y, layer_base, slice) else { continue };
                    let (a, b) = (layer_base + window.0, layer_base + window.1);
                    if a < b && self.two_homes(io.arena, base, a, b) && !self.carry_home_resolved(base, a, b) && !windows.contains(&(a, b)) {
                        windows.push((a, b));
                    }
                }
            }
        }
        for (a, b) in windows {
            self.carry_two_homes(io, base, GuestRange { base: a, len: b - a });
        }
    }

    /// The cells are owed the arena's bytes (marked in the refill record of `base`, `refill.rs`); the cells newly marked are returned (a cell
    /// a write already owed is not, and stays owed whatever happens). Cost: one record lookup and one set insert a cell.
    pub(in crate::gpu::native_frame::images) fn owe_never_held(&mut self, base: u64, cells: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
        self.refill_current(base);
        let (image, grown) = (self.active.surfaces[&base].image.as_raw(), self.contents.grown);
        let rec = self.refills.refill.stale.entry(base).or_insert_with(|| Record::new(image, grown));
        let added: Vec<(u32, u32)> = cells.into_iter().filter(|c| !rec.all && rec.cells.insert(*c)).collect();
        rec.never.extend(added.iter().copied());
        self.refills.refill.epoch += 1;
        added
    }

    /// A refused view check (`texture_view_unfilled`) of the levels `levels` and `layers` of the surface at `base`: when every level the view
    /// meets that nothing proved is never held and the arena's bytes of those cells are the memory's (`never_held_cells`), they are the arena's,
    /// and the cells are served by the refill before the command (`refill_view`: the detile of what a recorded command wrote, the CPU staging of
    /// the rest, the layer's own newer bytes written back first).
    /// Ok(true): cells were served (the caller checks again). Ok(false): not this case, nothing done. Err: the refill could not serve them,
    /// by its own name (`image_gpu_detile_unavailable`, `image_memory_write_not_applied`, a layer sync's refusal ...); the marks are taken back.
    pub(in crate::gpu::native_frame::images) fn serve_never_held(&mut self, io: &mut Io<'_>, base: u64,
        levels: (u32, u32), layers: (u32, u32), reader: Reader, probe: Option<&NeverHeldProbe>,
    ) -> Result<bool, &'static str> {
        let e = match self.check_never_held_view(base, levels, layers, reader) {
            Ok(e) => e,
            Err(stop) => {
                stop.report(probe, "eligibility");
                return Ok(false);
            }
        };
        // The survey and the bind share the eligibility and device route checks.
        if let Some(why) = self.never_held_refusal(e) {
            if let Some(probe) = probe {
                probe.stop("device_route", why, Point::View);
            }
            return Err(why);
        }
        // Unit N2c, G487 carry: bytes another image holds newer are written back to the arena before the cells are read (`carry_two_homes`), so the cells
        // below take the memory's newest bytes and are not blocked `image_two_homes`.
        if self.carrying() {
            self.carry_resolve_view_homes(io, base, levels, layers);
        }
        let Ok(e) = self.check_never_held_view(base, levels, layers, reader) else { return Ok(false) };
        let (cells, unbound) = match self.check_never_held_cells(io.arena, base, e, levels, layers) {
            Ok(plan) => plan,
            Err(stop) => {
                stop.report(probe, "cell_plan");
                return Ok(false);
            }
        };
        let refill_count = cells.len();
        // The cells no page backs are the device's value, proven as the image's creation proves them: nothing is copied.
        for &(l, y) in &unbound {
            self.contents.ledger.initialize_cell((base, l, y));
        }
        if cells.is_empty() {
            if let Some(probe) = probe {
                probe.served(unbound.len(), 0, 0, Ok(()));
            }
            return Ok(true);
        }
        let added = self.owe_never_held(base, cells);
        let served = self.refill_view(io, base, levels, layers);
        if let Some(rec) = self.refills.refill.stale.get_mut(&base) {
            for c in &added {
                rec.cells.remove(c);
                rec.never.remove(c);
            }
            if rec.cells.is_empty() && !rec.all && rec.alias.is_empty() {
                self.refills.refill.stale.remove(&base);
            }
        }
        if let Some(probe) = probe {
            probe.served(unbound.len(), refill_count, added.len(), served);
        }
        served.map(|()| true)
    }
}

#[cfg(test)]
#[test]
fn never_held_probe_window_matches_queue_and_inclusive_sequence() {
    let window = ProbeWindow::parse("gfx:1179-1193").unwrap();
    let gfx = u64::from(u16::MAX) << compute::CMD_SEQ_BITS;
    for seq in [1179, 1182, 1193] {
        assert!(window.contains(gfx | seq));
    }
    for cmd in [gfx | 1178, gfx | 1194, (56 << compute::CMD_SEQ_BITS) | 1179, u64::MAX] {
        assert!(!window.contains(cmd));
    }
    assert!(ProbeWindow::parse("q56:1179").unwrap().contains((56 << compute::CMD_SEQ_BITS) | 1179));
    for invalid in ["", "1179", "gfx:3-2", "gfx:1099511627776", "q65536:1"] {
        assert!(ProbeWindow::parse(invalid).is_none(), "{invalid}");
    }
}
