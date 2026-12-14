//! Held live images against the events that rewrote their memory (`streamnote`; rows L1-ex3-0077, -0081, L1-ex1-0141, L1-im2-0057).
//!
//! An image a live engine made from a texture's bytes holds what the guest memory held then. An event that names memory under it
//! (the port's own write into the guest, or the game's streaming code finishing a texture chunk) retires it: the same retire a
//! decommit takes (`retire_meeting`: views out of the table, `bury`), freed only when every queue's last use of the image is
//! finished (`RetireGate`, `imagelife`), and the next use of the base makes the image again from the guest's current bytes (the
//! normal creation path, `create.rs` and `tsharp.rs`). Nothing is patched in place and nothing uploads a second way.
//!
//! Only a live engine (`set_live_retire`) does this; a saved-frame run has no such events and is not changed.
//!
//! A parked image whose memory reaches past the held image's range keeps its own GPU bytes there when it comes back (`parked_tail`,
//! ALIAS-14 f). The homes ledger only knows GPU writes, so before the read that may restore it (`fresh_use`, ahead of `reshape`) that
//! memory must also be proven untouched by the CPU since the park (`judge_parked_tails`): no event named it since the last flip (an event
//! before it met the image at that flip and retired it), no host import view can write it, and it is direct memory no CPU writer was ever
//! exposed to in its lifetime (`mem`'s sticky writer flag; a new lifetime is a decommit, which retires the image), or CPU-writable direct
//! memory whose write watch shows no CPU write since a GPU write of the image (`tail_unwritten`). That date is taken where the write is
//! recorded (`date_whole_write`, the producer: a whole-cover write (`Must::Whole`, or a depth-only draw's or colour image's rectangle that is one
//! layer's whole level extent, `overwrote_layers`, `rect_may_date`) of every level of whole layers of a one-sample image, no bind but the recording
//! command's own, a sparse or dense owner only where every cell of those layers is bound and mapped (`dateable_in`), over
//! direct memory that tiles exactly): one take of the written run's marks, then the watch stamp just after it (`WriterProof::date_marks`), kept
//! per image and run with the run's backing (lifetime and exposure). The write overwrote the run, so a CPU write before it is not the image's
//! bytes; the take is made nowhere else, and the read only asks `unwritten_since` from that stamp (no mark now, no take since reset a written
//! page), never resets a mark, and refuses a run whose backing, lifetime, exposure or map moved. A part with no dated run covering it whole
//! is asked from stamp 0 (no mark and no reset ever there: stricter, so still sound). A tail with no such proof is marked stale, the mark a changed save block makes (`ledger.rs`), so `parked_tail` refuses it as `parked`: the read keeps its named
//! refusal and no old GPU bytes are taken as the memory's. A flip whose events were lost marks every parked tail so. Each mark is noted live
//! (`parked_tail_unproven`, at most 16 lines: base, image, parts and cause), so a refused restore names its CPU cause in the log.
//!
//! G487 carry (`stand.carry`, live): a tail with no CPU proof is not marked. The parked image is dropped (`bury`) unless the history holds versions of it (readers are
//! ordered against it: it keeps the mark), so the next use of the base makes the image again from the game's memory as it is now (`PARKED_TAIL_RETAKEN`, a line
//! `parked_tail_retaken`, at most 16). The cause is still counted in `Freshness::tail_unproven`.

use ash::vk::Handle as _;
use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::images::refill::dcckeys::{KernelWriters, WriterProof};
use crate::gpu::native_frame::resource::{Backing, CpuWriteHistory, Storage, WriteCursor};
use crate::gpu::native_frame::streamnote::Cursor;

/// Look back from the producer's cursor on this piece. A different global
/// watch stamp may be a write to an entirely different allocation.
pub(in crate::gpu::native_frame::images) fn check_resource_cpu_cursor(
    old: Backing, current: Backing, cpu: Option<&dyn CpuWriteHistory>, live: bool,
) -> Result<(), &'static str> {
    if let (Some(cpu), Storage::Direct(run)) = (cpu, old.storage) {
        if current.mark.map < old.mark.map || current.mark.copies < old.mark.copies
            || current.watch < old.watch
        {
            return Err("cpu_write_history_regressed");
        }
        use crate::gpu::native_frame::cpu_writes::revalidate_cpu_clip;
        let bytes = GuestRange { base: run.guest, len: run.backing.len };
        let checked = revalidate_cpu_clip(cpu, WriteCursor { run: old }, bytes)?.run;
        if checked.mark.map < current.mark.map || checked.watch < current.watch {
            return Err("resource_cpu_history_unproven");
        }
        if live {
            // Stream completion also has its own event feed. Check the
            // producer and consumer virtual exposures in addition to O's
            // physical write-watch and port-write history.
            let table = crate::gpu::native_frame::copyfresh::global();
            let consumer = super::alias::run_bytes(current);
            let exposures = [(bytes.base, bytes.len), (consumer.base, consumer.len)];
            let now = table.latest();
            if now < current.mark.copies
                || (now != old.mark.copies && table.changed_since(&exposures, old.mark.copies))
            {
                return Err("cpu_write_clip_changed");
            }
        } else if old.mark.copies != current.mark.copies {
            return Err("resource_cpu_history_unproven");
        }
        return Ok(());
    }
    if old.mark.map != current.mark.map {
        return Err("cpu_write_mapping_changed");
    }
    if old.watch != current.watch || old.mark.copies != current.mark.copies {
        return Err("resource_cpu_history_unproven");
    }
    Ok(())
}

/// Why a parked image's memory past the held range is not proven untouched by the CPU since its park (`judge_parked_tails`).
pub(in crate::gpu::native_frame::images) mod tail_why {
    /// An event (a port write, a streamed chunk, a label write) named the memory since the last flip, or the table lost its history.
    pub const EVENT: &str = "parked_tail_event";
    /// A host import view of the memory has its own write permission (`mem::has_writable_import_alias`).
    pub const IMPORT_ALIAS: &str = "parked_tail_import_alias";
    /// Direct memory a CPU writer was exposed to: the title's own stores raise no event, and no write-watch claim reaches back to the park.
    pub const CPU_WRITABLE: &str = "parked_tail_cpu_writable";
    /// Not mapped direct memory, or several runs that do not cover it: the memory manager keeps no CPU-writer fact for it.
    pub const BACKING_UNKNOWN: &str = "parked_tail_backing_unknown";
    /// The order of `Freshness::tail_unproven`.
    pub const ALL: [&str; 4] = [EVENT, IMPORT_ALIAS, CPU_WRITABLE, BACKING_UNKNOWN];
}

/// Parked images marked stale because their memory past the held range has no CPU proof (every cause; a count of marks, never of GPU work).
pub static PARKED_TAIL_UNPROVEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// G487 carry: parked images whose tail had no CPU proof and that were dropped so the next use makes the image again from the game's memory (`judge_parked_tails`),
/// since boot (a count of drops, never of GPU work). Also in `PARKED_TAIL_UNPROVEN`, which counts every cause.
pub static PARKED_TAIL_RETAKEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Dated runs `date_whole_write` kept (a mark take at a recorded whole write), and tail runs a dated claim proved at a read.
pub static TAIL_DATED_TAKEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static TAIL_DATED_PROVEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// One run of guest memory a whole GPU write of an image overwrote, dated by the write watch (`date_whole_write`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct Dated {
    pub lo: u64,
    pub hi: u64,
    /// The direct backing of `[lo, hi)` when the write was recorded: its physical place, lifetime and exposure are the claim's.
    pub backing: crate::mem::DirectBacking,
    /// `cell_watch::stamp` just after the take of the run's marks (`WriterProof::date_marks`).
    pub stamp: u64,
}

impl Dated {
    /// The claim over `[lo, hi)` inside the run: the same stamp, the backing cut as `BackingRun::covering` cuts it.
    fn part(self, lo: u64, hi: u64) -> Self {
        let backing = crate::mem::DirectBacking { physical: self.backing.physical.saturating_add(lo - self.lo), len: hi - lo, ..self.backing };
        Self { lo, hi, backing, ..self }
    }
}

/// What the dated runs of an image say of a guest view (`Freshness::dated_cover`).
enum DatedCover {
    Tiled(Vec<Dated>),
    Moved,
    Open,
}

/// The dated runs of each image (by handle), sorted by start and disjoint: a newer whole write replaces what it overlaps (it overwrote it, so a
/// CPU write before it is no longer the memory's). Bounded; at a bound a run is not kept, never an old one dropped for it (no claim is the safe side).
#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct WriteDates {
    by_image: std::collections::HashMap<u64, Vec<Dated>>,
}

impl WriteDates {
    const PER_IMAGE: usize = 64;
    const IMAGES: usize = 256;

    pub(in crate::gpu::native_frame::images) fn of(&self, image: u64) -> &[Dated] {
        self.by_image.get(&image).map_or(&[], Vec::as_slice)
    }

    pub(in crate::gpu::native_frame::images) fn is_empty(&self) -> bool {
        self.by_image.is_empty()
    }

    /// Keeps `new` for `image` over whatever it overlaps (the older runs keep their remainders). False when it is not kept.
    pub(in crate::gpu::native_frame::images) fn put(&mut self, image: u64, new: Dated) -> bool {
        if new.lo >= new.hi || new.backing.len != new.hi - new.lo || (!self.by_image.contains_key(&image) && self.by_image.len() >= Self::IMAGES) {
            return false;
        }
        let old = self.of(image);
        let mut next: Vec<Dated> = Vec::with_capacity(old.len() + 2);
        for d in old {
            if d.hi <= new.lo || d.lo >= new.hi {
                next.push(*d);
                continue;
            }
            if d.lo < new.lo {
                next.push(d.part(d.lo, new.lo));
            }
            if d.hi > new.hi {
                next.push(d.part(new.hi, d.hi));
            }
        }
        next.push(new);
        if next.len() > Self::PER_IMAGE {
            return false;
        }
        next.sort_unstable_by_key(|d| d.lo);
        self.by_image.insert(image, next);
        true
    }

    /// Drops the images `keep` says are gone (a destroyed image's handle may name another one later).
    fn retain(&mut self, keep: impl Fn(u64) -> bool) {
        self.by_image.retain(|image, _| keep(*image));
    }
}

/// The live note of a parked tail `judge_parked_tails` marked stale: a mark, never GPU work. Cost: one atomic load past the cap of 16.
#[cold]
fn trace_tail_mark(base: u64, image: u64, parts: &[(u64, u64)], why: &str, fact: &str, part: Option<(u64, u64)>) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static SEEN: AtomicUsize = AtomicUsize::new(0);
    if SEEN.load(Relaxed) >= 16 || SEEN.fetch_add(1, Relaxed) >= 16 {
        return;
    }
    // `fact`: the first thing that refused (the write watch's own refusal for a CPU-writable run); `part`: the tail part it was asked of, if one.
    crate::info!("NFRAME LIVE parked_tail_unproven base={base:#x} image={image:#x} parts={parts:x?} why={why} fact={fact} part={part:x?}");
}

/// The live note of a parked tail `judge_parked_tails` dropped under carry (G487): the memory is the game's now, the image is made again from it. At most 16 lines.
#[cold]
fn trace_tail_retaken(base: u64, image: u64, parts: &[(u64, u64)], why: &str) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static SEEN: AtomicUsize = AtomicUsize::new(0);
    if SEEN.load(Relaxed) >= 16 || SEEN.fetch_add(1, Relaxed) >= 16 {
        return;
    }
    crate::info!("NFRAME LIVE parked_tail_retaken base={base:#x} image={image:#x} parts={parts:x?} why={why}");
}

/// The live note of a dated take (`date_whole_write`): the image, the bytes its whole write overwrote and the runs kept, at most 8 lines.
#[cold]
fn trace_dated(base: u64, image: u64, bytes: (u64, u64), runs: u64) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static SEEN: AtomicUsize = AtomicUsize::new(0);
    if SEEN.load(Relaxed) >= 8 || SEEN.fetch_add(1, Relaxed) >= 8 {
        return;
    }
    crate::info!("NFRAME LIVE parked_tail_dated base={base:#x} image={image:#x} bytes={bytes:x?} runs={runs}");
}

pub(in crate::gpu::native_frame::images) struct Freshness {
    /// This store's place in the held-copy table's event log (`streamnote`): the events that rewrote memory under a surface it holds.
    pub(in crate::gpu::native_frame::images) fresh: Cursor,
    /// The table's event number at the last flip (the store's start before one): an event above it over a parked tail is not yet retired
    /// (`judge_parked_tails`). The flip keeps the table's prune at or below it while an image is parked (`flip_prune`).
    pub(in crate::gpu::native_frame::images) tail_floor: u64,
    /// Parked images `judge_parked_tails` marked stale, by cause in the order of `tail_why::ALL`.
    pub(in crate::gpu::native_frame::images) tail_unproven: [u64; 4],
    /// The runs a recorded whole GPU write overwrote, dated by the write watch (`date_whole_write`), by image.
    pub(in crate::gpu::native_frame::images) dates: WriteDates,
    /// Tail runs (a part of a tail per CPU-writable run) a dated claim proved at a read (`tail_unwritten`).
    pub(in crate::gpu::native_frame::images) tail_dated: u64,
}

impl Default for Freshness {
    fn default() -> Self {
        let fresh = Cursor::global();
        Self { tail_floor: fresh.stamp(), tail_unproven: [0; 4], dates: WriteDates::default(), tail_dated: 0, fresh }
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// A surface that is only a copy of the bytes it was made from: a texture, made from the guest's memory, that no recorded
    /// command wrote, that native did not make, that no command of an earlier frame wrote and that no writer tried to write. Its
    /// contents are the guest's bytes of then and nothing else, so an event naming its memory makes it stale and rebuilding it is
    /// always right. A surface that holds GPU-made contents is not one.
    pub(in crate::gpu::native_frame::images) fn is_pure_copy(&self, base: u64, e: &Entry) -> bool {
        e.made == Made::Texture && !e.saved_gpu && !self.wrote(base, e) && !self.contents.ledger.is_recorded(base) && !self.contents.session_written.contains(&base)
    }

    /// The guest ranges a surface's contents were read from, `(start, len)`: its memory and a depth image's stencil plane.
    fn fresh_ranges(e: &Entry) -> Vec<(u64, u64)> {
        e.backing_ranges().collect()
    }

    /// Whether an event named the memory a pure copy was made of since its stamp (a copy of unknown extent is named by any event
    /// after its stamp: nothing proves otherwise).
    fn fresh_stale(&self, base: u64, e: &Entry) -> bool {
        let stamp = self.freshness.fresh.born_of(base);
        let ranges = Self::fresh_ranges(e);
        if ranges.is_empty() {
            return self.freshness.fresh.stamp() != stamp;
        }
        // Held by the table: a label-class CPU write over it is an event; one the table skipped before it was held makes it stale.
        let stale = self.freshness.fresh.hold_copy(base, &ranges) || self.freshness.fresh.changed_since(&ranges, stamp);
        if !stale {
            // Kept: the chunks published over its memory before its stamp are in its bytes, whatever base they were published under.
            self.freshness.fresh.claim_held(base, &ranges);
        }
        stale
    }

    /// A use of the surface at `base` (the texture path). Held and a pure copy that an event named since its stamp: retired now, and
    /// the use makes it again from the current bytes. Not held: the stamp of the copy about to be made is taken now, before its
    /// bytes are read. Cost: nothing for a surface that is not a pure copy; one atomic load when no event came since its stamp; else
    /// one lock and one range lookup.
    pub(in crate::gpu::native_frame::images) fn fresh_use(&mut self, base: u64) {
        if !self.retirement.live_retire {
            return;
        }
        // (A holder of copies in the table before the stamp of the copy about to be made is taken: `streamnote::Cursor::hold`.)
        self.freshness.fresh.hold();
        let stale = match self.active.surfaces.get(&base) {
            Some(e) => (self.is_pure_copy(base, e) && self.fresh_stale(base, e)).then(|| Self::fresh_ranges(e)),
            None => {
                self.freshness.fresh.born_now(base);
                // The first descriptor use after the texture's chunks were published makes its image from guest memory: it claims
                // them, each judged against its memory's lifetime then (`streamnote::publish`).
                self.freshness.fresh.claim_first(base);
                return;
            }
        };
        if let Some(ranges) = stale {
            let stamp = self.freshness.fresh.born_of(base);
            self.retire(base);
            self.freshness.fresh.born_now(base);
            self.freshness.fresh.claim_since(&ranges, stamp);
            crate::gpu::native_frame::streamnote::RETIRED_USE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        // The read may restore a parked image of the base past the held range (`parked_tail`): its tail is judged first.
        self.judge_parked_tails(base, false);
    }

    /// The parts `[lo, hi)` of `e`'s memory outside the held range `[hlo, hhi)`: what a restore keeps of its own bytes (`parked_tail`).
    fn tail_parts(e: &Entry, (hlo, hhi): (u64, u64)) -> Vec<(u64, u64)> {
        let mut parts = Vec::new();
        for (b, l) in e.backing_ranges() {
            let end = b.saturating_add(l);
            parts.extend([(b, hlo.min(end)), (hhi.max(b), end)].into_iter().filter(|(lo, hi)| lo < hi));
        }
        parts
    }

    /// The dated runs that tile guest `view` exactly (`Tiled`, each cut to the part it covers) when each run's backing at its write is the backing
    /// `view` has now over the same bytes. `Moved`: a run over `view` was dated under another backing (physical place, length, lifetime or
    /// exposure: a remap, a release and reuse, or a new CPU exposure of the allocation since the write), so its stamp says nothing of these bytes
    /// and the read is refused. `Open`: a gap, so the dated runs cannot stand for the whole of `view`.
    fn dated_cover(dates: &[Dated], view: (u64, u64), backing: crate::mem::DirectBacking) -> DatedCover {
        if view.0 >= view.1 || backing.len != view.1 - view.0 {
            return DatedCover::Open;
        }
        let mut at = view.0;
        let mut parts = Vec::new();
        for d in dates {
            if d.hi <= at {
                continue;
            }
            if d.lo > at {
                return DatedCover::Open;
            }
            let part = d.part(at, d.hi.min(view.1));
            let Some(physical) = backing.physical.checked_add(at - view.0) else { return DatedCover::Moved };
            if part.backing != (crate::mem::DirectBacking { physical, len: part.hi - part.lo, ..backing }) {
                return DatedCover::Moved;
            }
            at = part.hi;
            parts.push(part);
            if at == view.1 {
                break;
            }
        }
        if at == view.1 { DatedCover::Tiled(parts) } else { DatedCover::Open }
    }

    /// A CPU-writable direct run `backing` (guest `view`) the write watch proves the CPU did not write since the image's GPU write:
    /// `WriterProof::unwritten_since` from the stamp of each dated run that tiles it (`dated_cover`: the stamp of the take made where the write
    /// was recorded; the read resets nothing). Ok(runs proven that way). With no dated tiling it asks from stamp 0, the ledger's start: no
    /// page marked now and no take ever reset a written page there, which includes the span since any write, so a run the CPU ever wrote stays
    /// refused. Else the cause and the watch's own refusal (`cell_watch::Refusal::name`: `unwatched`, `map_moved`, `lifetime`, `aliased`,
    /// `cpu_marked`, `cpu_reset`).
    fn tail_unwritten(writers: &dyn WriterProof, dates: &[Dated], view: (u64, u64), backing: crate::mem::DirectBacking, map: u64)
        -> Result<u64, (&'static str, &'static str)> {
        let refused = |refusal: crate::mem::cell_watch::Refusal| (tail_why::CPU_WRITABLE, refusal.name());
        // A Marked or Reset answer prints its own capped line (`cpu_watch verdict=`) naming this held target's tail: `cell_watch::with_site`.
        crate::mem::cell_watch::with_site("parked_tail", view.0, || -> Result<u64, (&'static str, &'static str)> { match Self::dated_cover(dates, view, backing) {
            DatedCover::Tiled(parts) => {
                for d in &parts {
                    writers.unwritten_since((d.lo, d.hi), d.backing, d.stamp, map).map_err(refused)?;
                }
                Ok(parts.len() as u64)
            }
            DatedCover::Moved => Err((tail_why::CPU_WRITABLE, "dated_backing_moved")),
            DatedCover::Open => writers.unwritten_since(view, backing, 0, map).map(|()| 0).map_err(refused),
        } })
    }

    /// What the memory manager says of the CPU against guest `[lo, hi)`: Ok when no CPU store can have reached it (one direct allocation
    /// run, or contiguous runs, each either never exposed to a CPU writer in its lifetime or CPU-writable with a write-watch history that
    /// shows no CPU write since the image's GPU write (`tail_unwritten`), and no writable import view), with the dated runs that proved it; else
    /// the cause and the first fact behind it.
    fn tail_cpu_unproven(writers: &dyn WriterProof, dates: &[Dated], lo: u64, hi: u64) -> Result<u64, (&'static str, &'static str)> {
        if writers.writable_import_alias(lo, hi) {
            return Err((tail_why::IMPORT_ALIAS, "import_alias"));
        }
        // The map generation is read before the backing is looked up: a map change between them is refused by the watch (`map_moved`).
        let map = writers.generation();
        match writers.backing(lo, hi) {
            Some(b) => match writers.current(&[b]).first().copied() {
                Some(true) => Ok(0),
                Some(false) => Self::tail_unwritten(writers, dates, (lo, hi), b, map),
                None => Err((tail_why::BACKING_UNKNOWN, "no_current")),
            },
            None => {
                let Some(runs) = writers.backing_runs(lo, hi, map) else { return Err((tail_why::BACKING_UNKNOWN, "no_runs")) };
                let mut at = lo;
                let mut dated = 0;
                for r in &runs {
                    if r.guest > at || r.end() <= at {
                        return Err((tail_why::BACKING_UNKNOWN, "runs_gap"));
                    }
                    if !r.writer_protected {
                        dated += Self::tail_unwritten(writers, dates, (r.guest, r.end()), r.backing, map)?;
                    }
                    at = r.end();
                }
                if at < hi { Err((tail_why::BACKING_UNKNOWN, "runs_short")) } else { Ok(dated) }
            }
        }
    }

    /// The memory a recorded whole write of `base`'s cells overwrote, as `(image handle, guest [lo, hi))`: every level of the layers, a
    /// one-sample plain image with a known layer stride that no legacy bind holds (`bound_writer`) and that is not sparse, dense or a volume.
    /// None: the write does not name a run that exactly (the layers outside the image, a write of some levels only, bytes past the range).
    #[cfg(test)]
    fn dateable(e: &Entry, lo: u32, hi: u32, layers: (u32, u32)) -> Option<(u64, (u64, u64))> {
        Self::dateable_with(e, lo, hi, layers, None, false)
    }

    /// `dateable`, with the two admissions `dateable_in` decides: `writer`, the command now recording the write (`(frame, cmd)`), may be the one
    /// bind the image holds (`Entry::bound_writer`: the draw's own fetch for writing, which `mark_cover` follows; a bind of any other command is
    /// still a legacy bind), and `bound`, a sparse or dense owner (its cells are checked by the caller).
    fn dateable_with(e: &Entry, lo: u32, hi: u32, (first, count): (u32, u32), writer: Option<(u64, u64)>, bound: bool) -> Option<(u64, (u64, u64))> {
        let (start, len) = e.range?;
        let count = count.max(1);
        let all_levels = lo == 0 && hi.saturating_add(1) >= e.levels;
        let plain = e.samples == 1 && !e.volume && (bound || (e.sparse.is_none() && e.dense.is_none()))
            && e.bound_writer.is_none_or(|w| Some(w) == writer);
        if !all_levels || !plain || e.image.as_raw() == 0 || first.checked_add(count)? > e.layers {
            return None;
        }
        let (a, b) = match (e.layers, e.slice) {
            (1, _) => (start, start.checked_add(len)?),
            (_, Some(stride)) if stride > 0 => (start.checked_add(u64::from(first).checked_mul(stride)?)?, start.checked_add(u64::from(first + count).checked_mul(stride)?)?),
            _ => return None,
        };
        (a < b && b <= start.checked_add(len)?).then_some((e.image.as_raw(), (a, b)))
    }

    /// The most cells (levels of layers) of a sparse or dense owner one dated write checks for a binding (`ordered_bound_cell`, one pass over the
    /// image's units per cell); a larger write dates nothing.
    const BOUND_CELLS: u64 = 256;

    /// `dateable` for the image held at `base` as the command now recording its write sees it. The command's own bind for writing is no legacy
    /// bind (`dateable_with`; `remember` makes it before every draw or dispatch fetch that writes and nothing clears it, so a rendered image
    /// had one for ever and was never dated). A sparse or dense owner is dated only where every level of every written layer is bound
    /// and mapped now (`ordered_bound_cell`: no missing block or byte, no device-valued layer, no pending map) and lies inside the dated run:
    /// the write then reached every texel of the run's layers, as it does of a plain image's. One unbound cell, or a cell the image does
    /// not span, dates nothing.
    fn dateable_in(&self, base: u64, e: &Entry, lo: u32, hi: u32, layers: (u32, u32)) -> Option<(u64, (u64, u64))> {
        let cmd = self.contents.ledger.cmd;
        let writer = (cmd != Unrun::NO_CMD).then_some((self.contents.frame_no, cmd));
        let bound = e.sparse.is_some() || e.dense.is_some();
        let dated = Self::dateable_with(e, lo, hi, layers, writer, bound)?;
        if !bound {
            return Some(dated);
        }
        let (first, count) = (layers.0, layers.1.max(1));
        if u64::from(count) * u64::from(e.levels) > Self::BOUND_CELLS {
            return None;
        }
        let (a, b) = dated.1;
        for layer in first..first.checked_add(count)? {
            for level in 0..e.levels {
                let (lo, hi) = e.cell_span(level, layer)?;
                if lo >= hi || lo < a || hi > b
                    || !self.ordered_bound_cell(e, base, level, layer, crate::gpu::native_frame::compute::GuestRange { base: lo, len: hi - lo }) {
                    return None;
                }
            }
        }
        Some(dated)
    }

    /// Whether a texel rectangle recorded for `base` may date its layer (`date_whole_write`, `overwrote_layers`): a depth draw's that names no stencil
    /// plane (`depth_only_of`), or any write of a colour image (colour aspect, no depth layout, no depth or stencil format; a colour draw's rectangle
    /// is the opening cover of a load-less pass, a dispatch's the whole-group stores it proved: `color_pass::first_cover`, `storeproof`). A depth or
    /// stencil image whose write may reach a plane the rectangle does not name is never dated by one.
    pub(in crate::gpu::native_frame::images) fn rect_may_date(&self, base: u64) -> bool {
        self.contents.ledger.depth_only_of == Some(base)
            || self.active.surfaces.get(&base).is_some_and(|e| {
                e.aspect == vk::ImageAspectFlags::COLOR && e.depth_layout.is_none() && !super::vkformat::is_depth_stencil(e.format)
            })
    }

    /// Whether `must` proves the write overwrote every texel of the cells it names. `Must::Whole` does. A depth draw never reports that
    /// (`draw.rs::mark_cover` proves a rectangle of its first layer, one call per layer), so a rectangle counts when it is the whole
    /// extent of one level of one layer, in the extent the held image has for that level (not the one the caller carried): it overwrote
    /// the same texels a whole write of that layer does. A part of the extent, several layers, several levels and a volume are not whole.
    fn overwrote_layers(e: &Entry, lo: u32, hi: u32, (_, count): (u32, u32), must: Must) -> bool {
        match must {
            Must::Whole => true,
            Must::Rect { rect, extent } => {
                let level_extent = ((e.width >> lo).max(1), (e.height >> lo).max(1));
                lo == hi && lo < e.levels && count <= 1 && !e.volume && extent == level_extent
                    && crate::gpu::native_frame::images::ledger::cover::clip(rect, level_extent) == Some((0, 0, level_extent.0, level_extent.1))
            }
            Must::Nothing => false,
        }
    }

    /// The producer of the dated history. A recorded write of `base` that proved it overwrote every texel of its cells (`Must::Whole`, or the
    /// whole extent of one layer's level: `overwrote_layers`; never a partial cover) takes the marks of the CPU-writable direct runs under the bytes it wrote, once, and keeps the watch stamp just after that
    /// take with each run's backing (`Dated`). A CPU write before the write is not the image's bytes (it overwrote them); every CPU write after
    /// the stamp is a mark or a reset take for the read. Nothing is taken for a run no CPU writer was exposed to (its sticky flag says so), for a
    /// write that is not whole, for an image the watch cannot date (`dateable`), or when the runs do not tile the bytes exactly, a writable import
    /// view reaches them, the map moved while it was taken, or the take raced another one (`WriterProof::date_marks` is None): the older claims
    /// stay as they were and the read asks from stamp 0 where none covers. Cost: nothing but one compare for a write that is not whole; for a
    /// whole write of a live image one memory-manager lock, and per CPU-writable run one `GetWriteWatch` take. Returns the runs kept.
    pub(in crate::gpu::native_frame::images) fn date_whole_write(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32), must: Must) -> u64 {
        if !self.retirement.live_retire || must == Must::Nothing {
            return 0;
        }
        let Some((image, (a, b))) = self.active.surfaces.get(&base)
            .filter(|e| Self::overwrote_layers(e, lo, hi, layers, must))
            .and_then(|e| self.dateable_in(base, e, lo, hi, layers)) else { return 0 };
        let kernel = KernelWriters;
        let writers: &dyn WriterProof = match self.refills.meta_writes.writers.as_deref() {
            Some(writers) => writers,
            None => &kernel,
        };
        if writers.watch_stamp().is_none() || writers.writable_import_alias(a, b) {
            return 0;
        }
        let map = writers.generation();
        let Some(runs) = writers.backing_runs(a, b, map) else { return 0 };
        let mut at = a;
        for r in &runs {
            if r.guest != at || r.end() <= at {
                return 0;
            }
            at = r.end();
        }
        if at != b {
            return 0;
        }
        let mut taken = Vec::new();
        for r in runs.iter().filter(|r| !r.writer_protected) {
            if let Some(stamp) = writers.date_marks(r.guest, r.end()) {
                taken.push(Dated { lo: r.guest, hi: r.end(), backing: r.backing, stamp });
            }
        }
        // A map change during the takes may have moved a run under them.
        if writers.generation() != map {
            return 0;
        }
        let kept = taken.into_iter().filter(|d| self.freshness.dates.put(image, *d)).count() as u64;
        if kept > 0 {
            trace_dated(base, image, (a, b), kept);
            TAIL_DATED_TAKEN.fetch_add(kept, std::sync::atomic::Ordering::Relaxed);
        }
        kept
    }

    /// Forgets the dated runs of images no surface or parked image holds any more (their handles may name other images later). Cost: nothing
    /// without a dated run; else one pass over the held and parked images.
    fn prune_dates(&mut self) {
        if self.freshness.dates.is_empty() {
            return;
        }
        let live: std::collections::HashSet<u64> = self.active.surfaces.values().map(|e| e.image.as_raw())
            .chain(self.contents.parked.values().flatten().map(|p| p.e.image.as_raw())).collect();
        self.freshness.dates.retain(|image| live.contains(&image));
    }

    /// The parked images of `base` whose memory reaches past the held image's range: a tail no proof keeps untouched by the CPU since the park
    /// (see the module text) is marked stale, so `parked_tail` refuses it. `lost`: the flip's events were lost, every tail is marked. Only a
    /// live engine; a parked image already stale or wholly inside the held range is not asked. Returns how many were marked. Cost: nothing
    /// without a parked image of the base; else per tail part one atomic load (one lock with news) and one or two memory-manager locks.
    pub(in crate::gpu::native_frame::images) fn judge_parked_tails(&mut self, base: u64, lost: bool) -> u64 {
        if !self.retirement.live_retire || !self.contents.parked.contains_key(&base) {
            return 0;
        }
        // No held image: nothing restores past it now, but a loss is not judged again after the floor moves, so its whole memory is the tail.
        let held = match self.active.surfaces.get(&base).and_then(|e| e.range).and_then(|(lo, len)| Some((lo, lo.checked_add(len)?))) {
            Some(held) => held,
            None if lost => (0, 0),
            None => return 0,
        };
        let kernel = KernelWriters;
        let writers: &dyn WriterProof = match self.refills.meta_writes.writers.as_deref() {
            Some(writers) => writers,
            None => &kernel,
        };
        let (fresh, floor, all_dates) = (&self.freshness.fresh, self.freshness.tail_floor, &self.freshness.dates);
        // G487 carry: a tail with no CPU proof is not marked stale (a read of it would keep its refusal `parked`): the parked image is dropped, so the next use makes the
        // image again from the game's memory as it is now. An image the history holds versions of (readers are ordered against it) keeps the mark.
        let carry = self.stand.carry;
        let history = &self.contents.ledger.history;
        let Some(list) = self.contents.parked.get_mut(&base) else { return 0 };
        let mut marked = [0u64; 4];
        let mut dated = 0u64;
        let mut retake: Vec<usize> = Vec::new();
        for (index, p) in list.iter_mut().enumerate().filter(|(_, p)| !p.e.stale) {
            let parts = Self::tail_parts(&p.e, held);
            if parts.is_empty() {
                continue;
            }
            let spans: Vec<(u64, u64)> = parts.iter().map(|&(lo, hi)| (lo, hi - lo)).collect();
            let image_dates = all_dates.of(p.e.image.as_raw());
            let mut proven = 0u64;
            let refused = if lost {
                Some((tail_why::EVENT, "events_lost", None))
            } else if fresh.changed_since(&spans, floor) {
                Some((tail_why::EVENT, "event_over_tail", None))
            } else {
                parts.iter().find_map(|&(lo, hi)| match Self::tail_cpu_unproven(writers, image_dates, lo, hi) {
                    Ok(n) => {
                        proven += n;
                        None
                    }
                    Err((why, fact)) => Some((why, fact, Some((lo, hi)))),
                })
            };
            if let Some((why, fact, part)) = refused {
                if carry && !history.has_image_versions(p.e.image) {
                    trace_tail_retaken(base, p.e.image.as_raw(), &parts, why);
                    retake.push(index);
                } else {
                    p.e.stale = true;
                    trace_tail_mark(base, p.e.image.as_raw(), &parts, why, fact, part);
                }
                marked[tail_why::ALL.iter().position(|w| *w == why).unwrap_or(0)] += 1;
            } else {
                dated += proven;
            }
        }
        let gone: Vec<_> = retake.into_iter().rev().map(|index| list.remove(index)).collect();
        if !gone.is_empty() && list.is_empty() {
            self.contents.parked.remove(&base);
        }
        let n: u64 = marked.iter().sum();
        for (c, m) in self.freshness.tail_unproven.iter_mut().zip(marked) {
            *c += m;
        }
        if !gone.is_empty() {
            PARKED_TAIL_RETAKEN.fetch_add(gone.len() as u64, std::sync::atomic::Ordering::Relaxed);
            self.srgb_views.srgb_family.remove(&base);
            self.srgb_views.unorm_family.remove(&base);
            for parked in gone {
                self.bury(parked.e);
            }
        }
        self.freshness.tail_dated += dated;
        TAIL_DATED_PROVEN.fetch_add(dated, std::sync::atomic::Ordering::Relaxed);
        PARKED_TAIL_UNPROVEN.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        n
    }

    /// The flip (`ImageStore::reap`): a pure copy an event named since its stamp is retired (the gate frees it after every queue's
    /// last use of it); every other surface and parked image whose memory meets an event since the last flip is retired too. Events
    /// the log lost leave the surfaces that hold GPU-made contents as they are (counted). Counts the pure copies that stay with no
    /// event over them: the hole `live_copy_freshness_unproven`. Cost: nothing without news but one pass over the surfaces for the
    /// count; with news one sort and join of the new events and one binary search per held surface. Returns the surfaces and parked
    /// images retired and the pure copies kept.
    pub(in crate::gpu::native_frame::images) fn fresh_flip(&mut self) -> (u64, u64) {
        if !self.retirement.live_retire {
            return (0, 0);
        }
        // The event number before the copies are judged: a copy no event named is as fresh as of it (`flip_prune`).
        let now = self.freshness.fresh.now();
        // The metadata fills carried to the next frame: the ones an event named since they were taken are dropped (`dcckeys.rs`).
        self.meta_carried_flip(now);
        self.freshness.fresh.pull();
        let (gone, lost) = self.freshness.fresh.take();
        if lost {
            crate::gpu::native_frame::streamnote::LOST.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let mut n = 0;
        let mut copies = 0u64;
        // The title's stream-chunk source is not installed: no event can come from its streaming code, so no pure copy is held across
        // a flip (it is made again at its next use). The copies are held under the named refusal; the row says so.
        let absent = self.freshness.fresh.source_absent();
        let mut absent_copies = 0u64;
        let mut gpu_newer = 0u64;
        let bases: Vec<u64> = self.active
            .surfaces
            .iter()
            .filter(|(b, e)| {
                if self.is_pure_copy(**b, e) {
                    let stale = absent || self.fresh_stale(**b, e);
                    copies += u64::from(!stale);
                    absent_copies += u64::from(absent);
                    stale
                } else {
                    let meets = |r: Option<(u64, u64)>| r.is_some_and(|(s, l)| meets_sorted(&gone, s, s.saturating_add(l)));
                    if !e.backing_ranges().any(|r| meets(Some(r))) {
                        return false;
                    }
                    // GPU-made contents over memory an event named this frame: an event before the surface's stamp (taken before its
                    // bytes were read, never after its creation) is already in its bytes, and the writes since are newer than it, so
                    // only an event after the stamp retires it. No stamp (made outside a use) or a table that lost what came after the
                    // stamp: retired as before.
                    let born = self.freshness.fresh.born_of(**b);
                    let after = born == 0 || self.freshness.fresh.changed_since(&Self::fresh_ranges(e), born);
                    gpu_newer += u64::from(!after);
                    after
                }
            })
            .map(|(b, _)| *b)
            .collect();
        self.freshness.fresh.note_gpu_newer_kept(gpu_newer);
        n += bases.len() as u64;
        for b in bases {
            self.retire(b);
        }
        n += self.fresh_parked(&gone);
        // Lost events cannot be met against a parked tail: every one is marked. Then the floor moves to this flip, whose events met the
        // parked images above (`retire_parked_meeting`).
        if lost {
            let parked: Vec<u64> = self.contents.parked.keys().copied().collect();
            for b in parked {
                self.judge_parked_tails(b, true);
            }
        }
        self.freshness.tail_floor = now;
        self.prune_dates();
        if n > 0 {
            crate::gpu::native_frame::streamnote::RETIRED_FLIP.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        }
        crate::gpu::native_frame::streamnote::HOOK_ABSENT.store(u64::from(absent), std::sync::atomic::Ordering::Relaxed);
        if absent_copies > 0 {
            self.freshness.fresh.absent_retired += absent_copies;
            crate::gpu::native_frame::streamnote::HOOK_ABSENT_RETIRED.fetch_add(absent_copies, std::sync::atomic::Ordering::Relaxed);
        }
        crate::gpu::native_frame::streamnote::FRESH_UNPROVEN.store(copies + absent_copies, std::sync::atomic::Ordering::Relaxed);
        let surfaces = &self.active.surfaces;
        self.freshness.fresh.prune(&|b| surfaces.contains_key(&b));
        self.flip_prune(now);
        (n, copies)
    }

    /// The flip's part of the table's prune (`copyfresh/mapchange.rs`): the oldest stamp among the pure copies held after this flip's
    /// retires, and how many have stamp 0 (unseen: they block the prune and are counted). When the table's map is half full a copy no
    /// event named is judged fresh as of `now` (read before the judgement), so its stamp becomes `now`: a long-held copy that nothing
    /// named does not hold the prune back until the table drops whole. Cost: one pass over the surfaces for the oldest stamp (the
    /// pass the count already makes), one lock for the publish; under pressure one more pass with a map write per held copy.
    fn flip_prune(&mut self, now: u64) {
        let held = |this: &Self| -> Vec<u64> { this.active.surfaces.iter().filter(|(b, e)| this.is_pure_copy(**b, e)).map(|(b, _)| *b).collect() };
        if self.freshness.fresh.under_pressure() {
            for b in held(self) {
                self.freshness.fresh.restamp(b, now);
            }
        }
        let (mut oldest, mut unseen) = (self.contents.ledger.history.oldest_copy_mark(), 0u64);
        // A carried metadata fill holds its stamp as a copy does (`meta_carried_flip` set it to the flip's number).
        if let Some(stamp) = self.refills.meta_writes.carried.iter().map(|c| c.stamp).min() {
            oldest = Some(oldest.map_or(stamp, |prior| prior.min(stamp)));
        }
        // A parked image's tail is judged against the events since the floor (`judge_parked_tails`): the prune keeps them.
        if !self.contents.parked.is_empty() {
            let floor = self.freshness.tail_floor;
            oldest = Some(oldest.map_or(floor, |o| o.min(floor)));
        }
        for (b, e) in &self.active.surfaces {
            if self.is_pure_copy(*b, e) {
                let st = self.freshness.fresh.born_of(*b);
                oldest = Some(oldest.map_or(st, |o| o.min(st)));
                unseen += u64::from(st == 0);
            }
        }
        self.freshness.fresh.publish(oldest, unseen);
    }

    /// A stream event can make only one layer of a retained GPU image stale.
    /// Preserve the registered object for ordered readers. The legacy
    /// restore has no per-piece producer cursors and keeps its refusal.
    fn fresh_parked(&mut self, gone: &[(u64, u64)]) -> u64 {
        if gone.is_empty() {
            return 0;
        }
        let mut retired = Vec::new();
        let history = &self.contents.ledger.history;
        for (&base, list) in &mut self.contents.parked {
            let removed = list.extract_if(.., |parked| {
                if !parked.e.backing_ranges().any(|(lo, len)| meets_sorted(gone, lo, lo.saturating_add(len))) {
                    false
                } else if history.has_image_versions(parked.e.image) {
                    parked.e.stale = true;
                    false
                } else {
                    true
                }
            });
            retired.extend(removed.map(|parked| (base, parked.e)));
        }
        self.contents.parked.retain(|_, list| !list.is_empty());
        let count = retired.len() as u64;
        for (base, e) in retired {
            self.srgb_views.srgb_family.remove(&base);
            self.srgb_views.unorm_family.remove(&base);
            self.bury(e);
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::copyfresh::{Event, Freshness as Table};
    use crate::gpu::native_frame::detile::{GAME_PIPES, SurfaceDesc};
    use crate::gpu::native_frame::images::ledger::alias::tests::entry;
    use crate::gpu::native_frame::images::ledger::{family_of, AskedShape};
    use crate::mem::DirectBacking;

    const A: u64 = 0x1000_0000;

    /// A made-up memory manager: the tail is one direct run (`mapped`) whose CPU-writer flag is clear (`protected`), with or without a
    /// writable import view (`alias`).
    struct Kernel {
        protected: bool,
        alias: bool,
        mapped: bool,
    }

    impl WriterProof for Kernel {
        fn generation(&self) -> u64 { 1 }
        fn backing(&self, lo: u64, hi: u64) -> Option<DirectBacking> {
            self.mapped.then(|| DirectBacking { physical: lo, len: hi - lo, lifetime: 3, exposure: 0 })
        }
        fn current(&self, backings: &[DirectBacking]) -> Vec<bool> { vec![self.protected; backings.len()] }
        fn writable_import_alias(&self, _: u64, _: u64) -> bool { self.alias }
    }

    const SAFE: Kernel = Kernel { protected: true, alias: false, mapped: true };

    fn layout(height: u32, slices: u32) -> NativeLayout {
        NativeLayout::new_evidence(&SurfaceDesc { sw_mode: 27, format: 56, width: 512, height, levels: 1, slices, linear_pitch: None }, GAME_PIPES).expect("layout")
    }

    /// pm11ni first q48#92 in small (as `alias/creation.rs`): a four-layer D32 array parked at `A` under a recorded colour image whose range ends
    /// inside the array's layer 1, in a live store over its own event table. Returns the store, the read of the parked shape, the table and the
    /// parked layer stride.
    fn live(k: Kernel) -> (NativeImages, AskedShape, &'static Table, u64) {
        live_with(Box::new(k))
    }

    fn live_with(k: Box<dyn WriterProof + Send + Sync>) -> (NativeImages, AskedShape, &'static Table, u64) {
        live_written(k, &[])
    }

    /// `live_with`, the four-layer image first held at `A` with a whole-cover write recorded for each `(first layer, count)` of `writes`
    /// (`mark_written_cover_with`, the producer of `date_whole_write`) before it is parked under the colour image.
    fn live_written(k: Box<dyn WriterProof + Send + Sync>, writes: &[(u32, u32)]) -> (NativeImages, AskedShape, &'static Table, u64) {
        use ash::vk::Handle as _;
        let t: &'static Table = Box::leak(Box::new(Table::new()));
        let mut s = NativeImages::new();
        s.retirement.live_retire = true;
        s.freshness.fresh = Cursor::over(t);
        s.freshness.tail_floor = t.latest();
        s.refills.meta_writes.writers = Some(k);
        let mut parked = entry(A, layout(512, 4), 1, 4, Made::Depth);
        parked.format = vk::Format::D32_SFLOAT;
        parked.aspect = vk::ImageAspectFlags::DEPTH;
        parked.image = vk::Image::from_raw(0x8e);
        let ss = parked.slice.expect("stride");
        let parked = if writes.is_empty() {
            parked
        } else {
            s.surf_insert(A, parked);
            for &w in writes {
                s.mark_written_cover_with(A, 0, 0, w, Must::Whole, true);
            }
            s.surf_remove(&A).expect("the written image")
        };
        let mut held = entry(A, layout(256, 3), 1, 3, Made::Texture);
        held.format = vk::Format::R16G16B16A16_SFLOAT;
        held.height = 256;
        let ask = AskedShape { family: family_of(&parked), stencil: false, plane_of_held: false, write: false };
        s.surf_insert(A, held);
        s.contents.ledger.record_levels(A, 0, 0, (0, 3));
        // A real image starts a tracking entry when park_current moves it out of the active set.
        s.contents.parked_shadow.insert((A, parked.image.as_raw()), Vec::new());
        s.contents.parked.entry(A).or_default().push(Parked { e: parked, rows: Rows::default(), shadowed: true });
        (s, ask, t, ss)
    }

    fn done(mut s: NativeImages) {
        s.contents.parked.clear();
        s.active.surfaces.clear();
    }

    /// The control: a tail in direct memory no CPU writer was exposed to, with no event over it (one elsewhere), is not marked at the use or
    /// the flip, and `parked_tail` still restores it with only the overlap owed. The flip moves the floor to its event number.
    #[test]
    fn a_parked_tail_the_cpu_cannot_reach_keeps_its_restore() {
        let (mut s, ask, t, _) = live(SAFE);
        t.invalidate(A + 0x1000_0000, 0x1000, Event::StreamChunk);
        s.fresh_use(A);
        assert!(!s.contents.parked[&A][0].e.stale);
        let tail = s.parked_tail(A, &ask).expect("a parked image past the held range").expect("its tail is its own");
        assert_eq!((tail.index, tail.owed, tail.split), (0, [(0, 0)].into(), [(0, 1)].into()));
        s.fresh_flip();
        assert_eq!(s.freshness.tail_floor, t.latest());
        s.fresh_use(A);
        assert!(!s.contents.parked[&A][0].e.stale && s.parked_tail(A, &ask).is_some_and(|r| r.is_ok()));
        assert_eq!(s.freshness.tail_unproven, [0; 4]);
        done(s);
    }

    /// Item 5 of short85: a tail the CPU may have written since the park is not taken as the image's own. Direct memory a CPU writer was
    /// exposed to, a writable import view, memory with no direct backing, an event over the tail and a table that lost its history each mark
    /// the parked image stale, so `parked_tail` refuses it (`parked`) under the cause's count.
    #[test]
    fn a_parked_tail_without_cpu_proof_is_refused() {
        let cases: [(Kernel, usize); 3] = [
            (Kernel { protected: false, alias: false, mapped: true }, 2),
            (Kernel { protected: true, alias: true, mapped: true }, 1),
            (Kernel { protected: true, alias: false, mapped: false }, 3),
        ];
        for (k, cause) in cases {
            let (mut s, ask, _, _) = live(k);
            s.fresh_use(A);
            assert!(s.contents.parked[&A][0].e.stale, "{}", tail_why::ALL[cause]);
            assert_eq!(s.parked_tail(A, &ask), Some(Err("parked")));
            let mut want = [0; 4];
            want[cause] = 1;
            assert_eq!(s.freshness.tail_unproven, want);
            done(s);
        }

        let (mut s, ask, t, ss) = live(SAFE);
        t.invalidate(A + 3 * ss, 0x100, Event::StreamChunk);
        s.fresh_use(A);
        assert_eq!((s.parked_tail(A, &ask), s.freshness.tail_unproven), (Some(Err("parked")), [1, 0, 0, 0]));
        done(s);

        let (mut s, ask, t, _) = live(SAFE);
        t.invalidate_all();
        s.fresh_use(A);
        assert_eq!((s.parked_tail(A, &ask), s.freshness.tail_unproven), (Some(Err("parked")), [1, 0, 0, 0]));
        done(s);

        // The same loss met first at a flip (the cursor's read is lost): the tail is marked there, before any use.
        let (mut s, ask, t, _) = live(SAFE);
        t.invalidate_all();
        s.fresh_flip();
        assert_eq!((s.parked_tail(A, &ask), s.freshness.tail_unproven), (Some(Err("parked")), [1, 0, 0, 0]));
        done(s);
    }

    /// G487 carry: a tail the CPU may have written since the park is not marked stale; the parked image is dropped, so the next use makes the image again from the
    /// game's memory as it is now, and the count of unproven tails still names the cause. Carry off (must change nothing): the mark and the refusal `parked`, as before.
    #[test]
    fn a_parked_tail_without_cpu_proof_is_taken_again_under_carry() {
        use std::sync::atomic::Ordering::Relaxed;
        let (mut s, ask, _, _) = live(Kernel { protected: false, alias: false, mapped: true });
        s.stand.carry = true;
        let before = PARKED_TAIL_RETAKEN.load(Relaxed);
        s.fresh_use(A);
        assert!(!s.contents.parked.contains_key(&A), "the parked image is taken away, not marked");
        assert_eq!(s.parked_tail(A, &ask), None, "nothing is parked to restore from");
        assert_eq!(s.freshness.tail_unproven, [0, 0, 1, 0], "the cause is still counted");
        assert!(PARKED_TAIL_RETAKEN.load(Relaxed) > before);
        s.retirement.doomed.clear();
        done(s);

        let (mut s, ask, _, _) = live(Kernel { protected: false, alias: false, mapped: true });
        s.fresh_use(A);
        assert!(s.contents.parked[&A][0].e.stale, "carry off: marked stale as before");
        assert_eq!(s.parked_tail(A, &ask), Some(Err("parked")));
        done(s);

        // A tail with CPU proof is kept under carry as well.
        let (mut s, ask, _, _) = live(SAFE);
        s.stand.carry = true;
        s.fresh_use(A);
        assert!(!s.contents.parked[&A][0].e.stale && s.parked_tail(A, &ask).is_some_and(|r| r.is_ok()));
        done(s);
    }

    /// The bounds: a parked image wholly inside the held range keeps nothing of its own (the arena holds every byte) and a saved-frame store
    /// has no live CPU, so neither is asked or marked however the memory stands.
    #[test]
    fn only_a_live_parked_tail_is_judged() {
        let (mut s, ask, _, _) = live(Kernel { protected: false, alias: true, mapped: true });
        let held = s.active.surfaces[&A].range;
        s.contents.parked.get_mut(&A).expect("parked")[0].e.range = held;
        s.fresh_use(A);
        assert!(!s.contents.parked[&A][0].e.stale);
        assert_eq!(s.parked_tail(A, &ask), None);
        done(s);

        let (mut s, ask, _, _) = live(Kernel { protected: false, alias: false, mapped: true });
        s.retirement.live_retire = false;
        s.fresh_use(A);
        assert!(!s.contents.parked[&A][0].e.stale && s.parked_tail(A, &ask).is_some_and(|r| r.is_ok()));
        assert_eq!(s.freshness.tail_unproven, [0; 4]);
        done(s);
    }

    type Asked = std::sync::Arc<std::sync::Mutex<Vec<((u64, u64), u64, u64)>>>;

    /// A made-up memory manager whose tail is CPU-writable (`protected` clear) and whose write watch answers `answer`, noting each ask as
    /// (view, stamp, map). `split`: no one backing, two runs, the first protected and the second writable (a tail over two allocations).
    type Takes = std::sync::Arc<std::sync::Mutex<Vec<(u64, u64)>>>;
    type Knob = std::sync::Arc<std::sync::atomic::AtomicU64>;

    /// `date`: the take of marks (`date_marks`) answers with the next stamp from 10 (and the watch answers a stamp); `race`: the watch is on
    /// but the take cannot be made (a raced take, None). `drift`: the map
    /// generation moves at each read after the first. `exposure` and `shift`: the lifetime facts the backing has now (a CPU exposure of the
    /// allocation, a remap of the guest view onto other physical bytes), which a test moves after a dated take.
    struct Watch {
        protected: bool,
        alias: bool,
        split: bool,
        date: bool,
        race: bool,
        drift: bool,
        answer: Result<(), crate::mem::cell_watch::Refusal>,
        asked: Asked,
        takes: Takes,
        stamps: Knob,
        reads: Knob,
        exposure: Knob,
        shift: Knob,
    }

    impl Watch {
        fn new(answer: Result<(), crate::mem::cell_watch::Refusal>) -> (Box<Self>, Asked) {
            let asked = Asked::default();
            let knob = |v: u64| Knob::new(std::sync::atomic::AtomicU64::new(v));
            let w = Self {
                protected: false, alias: false, split: false, date: false, race: false, drift: false, answer, asked: asked.clone(), takes: Takes::default(),
                stamps: knob(10), reads: knob(0), exposure: knob(1), shift: knob(0),
            };
            (Box::new(w), asked)
        }
        fn run(&self, guest: u64, len: u64, writer_protected: bool) -> crate::mem::BackingRun {
            let (exposure, shift) = (self.exposure.load(Ordering::SeqCst), self.shift.load(Ordering::SeqCst));
            crate::mem::BackingRun { guest, backing: DirectBacking { physical: guest + shift, len, lifetime: 3, exposure }, writer_protected }
        }
    }

    use std::sync::atomic::Ordering;

    impl WriterProof for Watch {
        fn generation(&self) -> u64 {
            let n = self.reads.fetch_add(1, Ordering::SeqCst);
            1 + if self.drift { n } else { 0 }
        }
        fn backing(&self, lo: u64, hi: u64) -> Option<DirectBacking> {
            (!self.split).then(|| self.run(lo, hi - lo, false).backing)
        }
        fn backing_runs(&self, lo: u64, hi: u64, generation: u64) -> Option<Vec<crate::mem::BackingRun>> {
            if generation != 1 {
                return None;
            }
            let mid = lo + (hi - lo) / 2;
            Some(if self.split { vec![self.run(lo, mid - lo, true), self.run(mid, hi - mid, false)] } else { vec![self.run(lo, hi - lo, self.protected)] })
        }
        fn watch_stamp(&self) -> Option<u64> { (self.date || self.race).then_some(1) }
        fn date_marks(&self, lo: u64, hi: u64) -> Option<u64> {
            self.takes.lock().expect("takes").push((lo, hi));
            (self.date && !self.race).then(|| self.stamps.fetch_add(1, Ordering::SeqCst))
        }
        fn current(&self, backings: &[DirectBacking]) -> Vec<bool> { vec![self.protected; backings.len()] }
        fn writable_import_alias(&self, _: u64, _: u64) -> bool { self.alias }
        fn unwritten_since(&self, view: (u64, u64), _: DirectBacking, stamp: u64, map: u64) -> Result<(), crate::mem::cell_watch::Refusal> {
            self.asked.lock().expect("asked").push((view, stamp, map));
            self.answer
        }
    }

    /// q48#92 (pm11wi first L1867, `parked_tail_cpu_writable`): a CPU-writable tail is restored only when the write watch shows the CPU never
    /// wrote it (no mark, no reset: asked from stamp 0, the one date the parked image's history has), for the tail part itself. The watch's
    /// every refusal, an event over the tail, a writable import view, and memory the CPU writer never reached (never asked) are the controls.
    #[test]
    fn a_writable_parked_tail_the_watch_never_saw_written_keeps_its_restore() {
        use crate::mem::cell_watch::Refusal;
        let (w, asked) = Watch::new(Ok(()));
        let (mut s, ask, _, _) = live_with(w);
        let (hlo, hlen) = s.active.surfaces[&A].range.expect("held range");
        s.fresh_use(A);
        assert!(!s.contents.parked[&A][0].e.stale);
        assert!(s.parked_tail(A, &ask).is_some_and(|r| r.is_ok()));
        assert_eq!(s.freshness.tail_unproven, [0; 4]);
        let asks = asked.lock().expect("asked").clone();
        assert_eq!(asks.len(), 1);
        assert_eq!((asks[0].0 .0, asks[0].1, asks[0].2), (hlo + hlen, 0, 1), "the tail part past the held range, since the ledger's start");
        done(s);

        for refusal in [Refusal::Marked, Refusal::Reset, Refusal::Aliased, Refusal::Unwatched, Refusal::MapMoved, Refusal::Lifetime] {
            let (w, asked) = Watch::new(Err(refusal));
            let (mut s, ask, _, _) = live_with(w);
            s.fresh_use(A);
            assert!(s.contents.parked[&A][0].e.stale, "{refusal:?}");
            assert_eq!((s.parked_tail(A, &ask), s.freshness.tail_unproven), (Some(Err("parked")), [0, 0, 1, 0]), "{refusal:?}");
            assert_eq!(asked.lock().expect("asked").len(), 1);
            done(s);
        }

        // An event over the tail wins over a clean watch, and the watch is not asked.
        let (w, asked) = Watch::new(Ok(()));
        let (mut s, ask, t, ss) = live_with(w);
        t.invalidate(A + 3 * ss, 0x100, Event::StreamChunk);
        s.fresh_use(A);
        assert_eq!((s.parked_tail(A, &ask), s.freshness.tail_unproven), (Some(Err("parked")), [1, 0, 0, 0]));
        assert!(asked.lock().expect("asked").is_empty());
        done(s);

        // A writable import view is refused before any watch answer; memory the CPU writer never reached needs none.
        let (mut w, asked) = Watch::new(Ok(()));
        w.alias = true;
        let (mut s, ask, _, _) = live_with(w);
        s.fresh_use(A);
        assert_eq!((s.parked_tail(A, &ask), s.freshness.tail_unproven), (Some(Err("parked")), [0, 1, 0, 0]));
        assert!(asked.lock().expect("asked").is_empty());
        done(s);

        let (mut w, asked) = Watch::new(Err(Refusal::Marked));
        w.protected = true;
        let (mut s, ask, _, _) = live_with(w);
        s.fresh_use(A);
        assert!(s.parked_tail(A, &ask).is_some_and(|r| r.is_ok()));
        assert!(asked.lock().expect("asked").is_empty());
        done(s);
    }

    /// A tail over two allocations: only the CPU-writable run is asked of the watch, for its own bytes, and a refusal there refuses the tail
    /// (the protected run proves nothing for it); a clean answer keeps the restore.
    #[test]
    fn a_split_writable_parked_tail_asks_the_watch_only_of_its_writable_run() {
        use crate::mem::cell_watch::Refusal;
        for (answer, stale) in [(Ok(()), false), (Err(Refusal::Marked), true)] {
            let (mut w, asked) = Watch::new(answer);
            w.split = true;
            let (mut s, ask, _, _) = live_with(w);
            let (hlo, hlen) = s.active.surfaces[&A].range.expect("held range");
            s.fresh_use(A);
            assert_eq!(s.contents.parked[&A][0].e.stale, stale);
            assert_eq!(s.parked_tail(A, &ask).is_some_and(|r| r.is_ok()), !stale);
            assert_eq!(s.freshness.tail_unproven, [0, 0, u64::from(stale), 0]);
            let asks = asked.lock().expect("asked").clone();
            assert_eq!(asks.len(), 1, "one writable run");
            assert!(asks[0].0 .0 > hlo + hlen && asks[0].1 == 0, "the second run, not the protected first");
            done(s);
        }
    }

    fn dated_watch() -> (Box<Watch>, Asked, Takes) {
        let (mut w, asked) = Watch::new(Ok(()));
        w.date = true;
        let takes = w.takes.clone();
        (w, asked, takes)
    }

    fn backing_at(guest: u64, len: u64) -> DirectBacking {
        DirectBacking { physical: guest, len, lifetime: 3, exposure: 1 }
    }

    /// q48#92: the parked D32 array's tail is proven from the watch stamp taken at its own whole GPU write, not from the ledger's start: one
    /// take of the written run when the write is recorded (the producer), and at the read only `unwritten_since` from that stamp, no further
    /// take. A refusal of the watch (a mark, a reset) from the dated stamp is the negative control.
    #[test]
    fn a_writable_parked_tail_is_proven_from_the_stamp_of_its_whole_gpu_write() {
        use crate::mem::cell_watch::Refusal;
        let (w, asked, takes) = dated_watch();
        let (mut s, _, _, ss) = live_written(w, &[(0, 4)]);
        let (hlo, hlen) = s.active.surfaces[&A].range.expect("held range");
        assert_eq!(*takes.lock().expect("takes"), vec![(A, A + 4 * ss)], "one take, of the whole written run, at the write");
        let dated = Dated { lo: A, hi: A + 4 * ss, backing: backing_at(A, 4 * ss), stamp: 10 };
        assert_eq!(s.freshness.dates.of(0x8e), &[dated]);
        s.fresh_use(A);
        assert!(!s.contents.parked[&A][0].e.stale);
        assert_eq!(*asked.lock().expect("asked"), vec![((hlo + hlen, A + 4 * ss), 10, 1)], "the tail past the held range, from the write's stamp");
        assert_eq!((s.freshness.tail_unproven, s.freshness.tail_dated), ([0; 4], 1));
        assert_eq!(takes.lock().expect("takes").len(), 1, "the read took no marks");
        done(s);

        for refusal in [Refusal::Marked, Refusal::Reset, Refusal::Lifetime, Refusal::MapMoved, Refusal::Aliased, Refusal::Unwatched] {
            let (mut w, asked, takes) = dated_watch();
            w.answer = Err(refusal);
            let (mut s, _, _, _) = live_written(w, &[(0, 4)]);
            s.fresh_use(A);
            assert!(s.contents.parked[&A][0].e.stale, "{refusal:?}");
            assert_eq!((s.freshness.tail_unproven, s.freshness.tail_dated), ([0, 0, 1, 0], 0), "{refusal:?}");
            assert_eq!(asked.lock().expect("asked").iter().map(|a| a.1).collect::<Vec<_>>(), vec![10], "{refusal:?}: asked from the dated stamp");
            assert_eq!(takes.lock().expect("takes").len(), 1, "{refusal:?}: a refusal resets nothing");
            done(s);
        }
    }

    /// A newer whole write of some layers replaces the older claim over them only (it overwrote those bytes): the tail is asked in the pieces,
    /// each from its own write's stamp. Writes that leave a hole in the tail's cover (layers 0-1 only) keep the ledger-start question.
    #[test]
    fn a_newer_whole_write_dates_only_the_layers_it_overwrote_and_a_hole_keeps_stamp_zero() {
        let (w, asked, _) = dated_watch();
        let (mut s, _, _, ss) = live_written(w, &[(0, 4), (2, 1)]);
        let (hlo, hlen) = s.active.surfaces[&A].range.expect("held range");
        s.fresh_use(A);
        assert!(!s.contents.parked[&A][0].e.stale);
        assert_eq!(
            *asked.lock().expect("asked"),
            vec![((hlo + hlen, A + 2 * ss), 10, 1), ((A + 2 * ss, A + 3 * ss), 11, 1), ((A + 3 * ss, A + 4 * ss), 10, 1)]
        );
        assert_eq!(s.freshness.tail_dated, 3);
        done(s);

        let (w, asked, _) = dated_watch();
        let (mut s, _, _, ss) = live_written(w, &[(0, 2)]);
        let (hlo, hlen) = s.active.surfaces[&A].range.expect("held range");
        s.fresh_use(A);
        assert_eq!(*asked.lock().expect("asked"), vec![((hlo + hlen, A + 4 * ss), 0, 1)], "layers 2-3 were never dated: the whole tail from stamp 0");
        assert_eq!(s.freshness.tail_dated, 0);
        done(s);

        // No dated write at all: the stamp-0 question of before.
        let (mut w, asked, _) = dated_watch();
        w.date = false;
        let (mut s, _, _, _) = live_written(w, &[(0, 4)]);
        assert!(s.freshness.dates.is_empty());
        s.fresh_use(A);
        assert_eq!(asked.lock().expect("asked").iter().map(|a| a.1).collect::<Vec<_>>(), vec![0]);
        done(s);
    }

    /// The producer takes marks only for a whole write over exactly the bytes of a dateable image's CPU-writable direct runs. Every other
    /// write, image or memory takes nothing and keeps nothing, so the read stays as strict as before.
    #[test]
    fn only_a_whole_write_over_exact_writable_runs_takes_marks() {
        use ash::vk::Handle as _;
        let held = |edit: &dyn Fn(&mut Watch), live: bool, e: &dyn Fn(&mut Entry)| {
            let (mut w, _, takes) = dated_watch();
            edit(&mut *w);
            let mut s = NativeImages::new();
            s.retirement.live_retire = live;
            s.refills.meta_writes.writers = Some(w);
            let mut img = entry(A, layout(512, 4), 1, 4, Made::Depth);
            img.image = vk::Image::from_raw(0x8e);
            e(&mut img);
            s.surf_insert(A, img);
            (s, takes)
        };
        let nothing: &dyn Fn(&mut Watch) = &|_| {};
        let plain: &dyn Fn(&mut Entry) = &|_| {};
        let (mut s, takes) = held(nothing, true, plain);
        assert_eq!(s.date_whole_write(A, 0, 0, (0, 4), Must::Whole), 1, "the control: a whole write of a plain image");
        assert_eq!(takes.lock().expect("takes").len(), 1);
        done(s);

        let rect = Must::Rect { rect: (0, 0, 8, 8), extent: (512, 512) };
        for must in [Must::Nothing, rect] {
            let (mut s, takes) = held(nothing, true, plain);
            assert_eq!(s.date_whole_write(A, 0, 0, (0, 4), must), 0);
            assert!(takes.lock().expect("takes").is_empty() && s.freshness.dates.is_empty(), "{must:?}");
            done(s);
        }
        let cases: [(&str, &dyn Fn(&mut Watch), bool, &dyn Fn(&mut Entry), (u32, u32)); 8] = [
            ("not a live engine", nothing, false, plain, (0, 4)),
            ("layers past the image", nothing, true, plain, (3, 2)),
            ("a legacy bind holds the image", nothing, true, &|e| e.bound_writer = Some((1, 2)), (0, 4)),
            ("a multisampled image", nothing, true, &|e| e.samples = 4, (0, 4)),
            ("a nameless image", nothing, true, &|e| e.image = vk::Image::null(), (0, 4)),
            ("no layer stride", nothing, true, &|e| e.slice = None, (0, 4)),
            ("memory no CPU writer reached", &|w| w.protected = true, true, plain, (0, 4)),
            ("a writable import view", &|w| w.alias = true, true, plain, (0, 4)),
        ];
        for (name, edit, live, e, layers) in cases {
            let (mut s, takes) = held(edit, live, e);
            assert_eq!(s.date_whole_write(A, 0, 0, layers, Must::Whole), 0, "{name}");
            assert!(takes.lock().expect("takes").is_empty() && s.freshness.dates.is_empty(), "{name}");
            done(s);
        }
        // A take that raced another one, or a map that moved while the runs were taken: nothing kept.
        let race: &dyn Fn(&mut Watch) = &|w| w.race = true;
        let drift: &dyn Fn(&mut Watch) = &|w| w.drift = true;
        for (name, edit) in [("a raced take", race), ("a moving map", drift)] {
            let (mut s, takes) = held(edit, true, plain);
            assert_eq!(s.date_whole_write(A, 0, 0, (0, 4), Must::Whole), 0, "{name}");
            assert_eq!(takes.lock().expect("takes").len(), 1, "{name}: the take was tried");
            assert!(s.freshness.dates.is_empty(), "{name}");
            done(s);
        }
        // Part of the levels is not the whole of the bytes of a layer.
        let mut two = entry(A, layout(512, 4), 2, 4, Made::Depth);
        two.image = vk::Image::from_raw(0x8e);
        assert!(NativeImages::<NoDiag>::dateable(&two, 0, 0, (0, 4)).is_none());
        assert_eq!(NativeImages::<NoDiag>::dateable(&two, 0, 1, (1, 2)).map(|d| d.0), Some(0x8e));
        let ss = two.slice.expect("stride");
        assert_eq!(NativeImages::<NoDiag>::dateable(&two, 0, 1, (1, 2)).map(|d| d.1), Some((A + ss, A + 3 * ss)));
    }

    /// pm11zi first q48#92: a depth draw proves a rectangle of one layer (`draw.rs::mark_cover`), never `Must::Whole`. The rectangle that is the
    /// level's whole extent of one layer dates that layer's run like a whole write does, and each layer of the array is dated by its own draw;
    /// a part of the extent, a wrong extent, several layers, some levels of a mipped image and no write are the negative controls.
    #[test]
    fn a_depth_rectangle_over_the_whole_layer_dates_that_layer_and_a_part_does_not() {
        use ash::vk::Handle as _;
        let img = |layers: u32| {
            let mut e = entry(A, layout(512, layers), 1, layers, Made::Depth);
            e.image = vk::Image::from_raw(0x8e);
            e
        };
        let full = Must::Rect { rect: (0, 0, 512, 512), extent: (512, 512) };
        let overshoot = Must::Rect { rect: (0, 0, 4096, 4096), extent: (512, 512) };
        let ss = img(4).slice.expect("stride");
        for layer in 0..4u32 {
            let (w, asked, takes) = dated_watch();
            let mut s = NativeImages::new();
            s.retirement.live_retire = true;
            s.refills.meta_writes.writers = Some(w);
            s.surf_insert(A, img(4));
            assert_eq!(s.date_whole_write(A, 0, 0, (layer, 1), full), 1, "layer {layer}");
            let lo = A + u64::from(layer) * ss;
            assert_eq!(*takes.lock().expect("takes"), vec![(lo, lo + ss)], "one take, of the layer's own run");
            assert_eq!(s.freshness.dates.of(0x8e).iter().map(|d| (d.lo, d.hi)).collect::<Vec<_>>(), vec![(lo, lo + ss)]);
            assert!(asked.lock().expect("asked").is_empty());
            done(s);
        }
        // One layer of a one-layer image: the whole range.
        let (w, _, takes) = dated_watch();
        let mut s = NativeImages::new();
        s.retirement.live_retire = true;
        s.refills.meta_writes.writers = Some(w);
        s.surf_insert(A, img(1));
        let (start, len) = s.active.surfaces[&A].range.expect("range");
        assert_eq!(s.date_whole_write(A, 0, 0, (0, 1), overshoot), 1, "a rectangle past the extent still covers it");
        assert_eq!(*takes.lock().expect("takes"), vec![(start, start + len)]);
        done(s);

        let no: [(&str, Must, (u32, u32)); 7] = [
            ("part of the extent", Must::Rect { rect: (0, 0, 512, 256), extent: (512, 512) }, (0, 1)),
            ("a rectangle off the origin", Must::Rect { rect: (1, 0, 512, 512), extent: (512, 512) }, (0, 1)),
            ("an extent the image does not have", Must::Rect { rect: (0, 0, 256, 256), extent: (256, 256) }, (0, 1)),
            ("an unset extent", Must::Rect { rect: (0, 0, 512, 512), extent: (0, 0) }, (0, 1)),
            ("a rectangle named for several layers", full, (0, 2)),
            ("an empty rectangle", Must::Rect { rect: (0, 0, 0, 0), extent: (512, 512) }, (0, 1)),
            ("no write", Must::Nothing, (0, 1)),
        ];
        for (name, must, layers) in no {
            let (w, _, takes) = dated_watch();
            let mut s = NativeImages::new();
            s.retirement.live_retire = true;
            s.refills.meta_writes.writers = Some(w);
            s.surf_insert(A, img(4));
            assert_eq!(s.date_whole_write(A, 0, 0, layers, must), 0, "{name}");
            assert!(takes.lock().expect("takes").is_empty() && s.freshness.dates.is_empty(), "{name}");
            done(s);
        }
        // A level other than the one the image's extent was asked for (level 1 of 512 is 256) and a level past the image.
        let (w, _, takes) = dated_watch();
        let mut s = NativeImages::new();
        s.retirement.live_retire = true;
        s.refills.meta_writes.writers = Some(w);
        let mut two = entry(A, layout(512, 4), 2, 4, Made::Depth);
        two.image = vk::Image::from_raw(0x8e);
        s.surf_insert(A, two);
        for (lo, hi) in [(1, 1), (2, 2), (0, 0)] {
            assert_eq!(s.date_whole_write(A, lo, hi, (0, 1), full), 0, "level {lo}: only some of the image's levels, or none of it");
        }
        assert!(takes.lock().expect("takes").is_empty() && s.freshness.dates.is_empty());
        done(s);
    }

    /// pm12ai first L3353 (`parked_tail_unproven ... fact=cpu_marked`, no `parked_tail_dated` line in the whole log): an image a draw rendered holds the
    /// bind that draw fetched it with (`remember`, never cleared), and the dated history refused every image that had one. The command recording
    /// the write may hold its own bind, and a whole-layer colour rectangle (the opening cover of a load-less pass) then dates the layer like a depth
    /// one. Negatives: another command's bind, no command, a depth or stencil image (unless the draw is depth-only), a part of the layer and a
    /// mipped image's level 0 date nothing and take nothing.
    #[test]
    fn a_colour_rectangle_dates_a_layer_under_the_recording_commands_own_bind_only() {
        use ash::vk::Handle as _;
        let full = Must::Rect { rect: (0, 0, 512, 512), extent: (512, 512) };
        let rig = |bound: Option<(u64, u64)>, levels: u32, e: &dyn Fn(&mut Entry)| {
            let (w, _, takes) = dated_watch();
            let mut s = NativeImages::new();
            s.retirement.live_retire = true;
            s.refills.meta_writes.writers = Some(w);
            s.contents.frame_no = 5;
            s.contents.ledger.cmd = 77;
            let mut img = entry(A, layout(512, 4), levels, 4, Made::Texture);
            img.image = vk::Image::from_raw(0x8e);
            img.bound_writer = bound;
            e(&mut img);
            s.surf_insert(A, img);
            s.contents.ledger.record_levels(A, 0, 0, (0, 4));
            (s, takes)
        };
        let plain: &dyn Fn(&mut Entry) = &|_| {};
        let depth: &dyn Fn(&mut Entry) = &|e| {
            e.format = vk::Format::D32_SFLOAT;
            e.aspect = vk::ImageAspectFlags::DEPTH;
        };
        let ss = entry(A, layout(512, 4), 1, 4, Made::Texture).slice.expect("stride");
        for bound in [Some((5, 77)), None] {
            for layer in 0..4u32 {
                let (mut s, takes) = rig(bound, 1, plain);
                s.mark_written_cover_with(A, 0, 0, (layer, 1), full, true);
                let lo = A + u64::from(layer) * ss;
                assert_eq!(*takes.lock().expect("takes"), vec![(lo, lo + ss)], "{bound:?} layer {layer}: one take, of the layer's own run");
                assert_eq!(s.freshness.dates.of(0x8e).iter().map(|d| (d.lo, d.hi)).collect::<Vec<_>>(), vec![(lo, lo + ss)]);
                done(s);
            }
        }
        // A depth-only draw of a depth image dates (runtime94); the same image written by a draw that may reach its stencil plane does not.
        let (mut s, takes) = rig(Some((5, 77)), 1, depth);
        s.contents.ledger.depth_only_of = Some(A);
        s.mark_written_cover_with(A, 0, 0, (0, 1), full, true);
        assert_eq!(takes.lock().expect("takes").len(), 1, "a depth-only rectangle");
        done(s);

        let part = Must::Rect { rect: (0, 0, 512, 256), extent: (512, 512) };
        let cases: [(&str, Option<(u64, u64)>, u32, &dyn Fn(&mut Entry), Must); 7] = [
            ("another command's bind", Some((5, 76)), 1, plain, full),
            ("another frame's bind", Some((4, 77)), 1, plain, full),
            ("a depth image of a draw that may reach its stencil", Some((5, 77)), 1, depth, full),
            ("part of the layer", Some((5, 77)), 1, plain, part),
            ("level 0 of a mipped image", Some((5, 77)), 2, plain, full),
            ("a multisampled image", Some((5, 77)), 1, &|e| e.samples = 4, full),
            ("no write", Some((5, 77)), 1, plain, Must::Nothing),
        ];
        for (name, bound, levels, e, must) in cases {
            let (mut s, takes) = rig(bound, levels, e);
            s.mark_written_cover_with(A, 0, 0, (0, 1), must, true);
            assert!(takes.lock().expect("takes").is_empty() && s.freshness.dates.is_empty(), "{name}");
            done(s);
        }
        // No command is recording: its own bind cannot be named, so a bind still refuses.
        let (mut s, takes) = rig(Some((5, Unrun::NO_CMD)), 1, plain);
        s.contents.ledger.cmd = Unrun::NO_CMD;
        assert_eq!(s.date_whole_write(A, 0, 0, (0, 1), full), 0);
        assert!(takes.lock().expect("takes").is_empty());
        done(s);
    }

    /// pm12ai first L3353, a dense or sparse owner: a layer dates only when every cell of it is bound and mapped now (`ordered_bound_cell`). A
    /// dense image with a missing byte in layer 0 dates layers 1-3 and not layer 0; an owner with no map feed, or whose bind covers no level of the
    /// layer, dates nothing. The dated claim is still asked of the watch from its stamp, so a CPU write after the write still refuses the tail.
    #[test]
    fn a_dense_owner_dates_only_the_layers_it_has_bound_whole() {
        use crate::gpu::native_frame::images::sparse::{dense::Dense, host::PendingMaps};
        use ash::vk::Handle as _;
        let rig = |spans: Vec<(u64, u64)>, feed: bool, mips: std::ops::Range<usize>| {
            let (w, _, takes) = dated_watch();
            let mut s = NativeImages::new();
            s.retirement.live_retire = true;
            s.refills.meta_writes.writers = Some(w);
            s.contents.frame_no = 5;
            s.contents.ledger.cmd = 77;
            let mut img = entry(A, layout(512, 4), 1, 4, Made::Texture);
            img.image = vk::Image::from_raw(0x8e);
            img.bound_writer = Some((5, 77));
            let slice = img.slice.expect("stride");
            img.dense = Some(Dense { fallback: "test_dense_image", base: A, slice, layers: 4, lo: 0, hi: slice, view: None, mips, spans, depth_runs: None });
            s.sparse.pending = feed.then(|| std::sync::Arc::new(PendingMaps::default()));
            s.surf_insert(A, img);
            s.contents.ledger.record_levels(A, 0, 0, (0, 4));
            (s, takes, slice)
        };
        let (mut s, takes, ss) = rig(vec![(A + 8, A + 16)], true, 0..1);
        for layer in 0..4u32 {
            s.mark_written_cover_with(A, 0, 0, (layer, 1), Must::Whole, true);
        }
        assert_eq!(*takes.lock().expect("takes"), vec![(A + ss, A + 2 * ss), (A + 2 * ss, A + 3 * ss), (A + 3 * ss, A + 4 * ss)], "layer 0 has a missing byte");
        done(s);

        let (mut s, takes, ss) = rig(Vec::new(), true, 0..1);
        s.mark_written_cover_with(A, 0, 0, (0, 4), Must::Whole, true);
        assert_eq!(*takes.lock().expect("takes"), vec![(A, A + 4 * ss)], "the control: every cell bound, one take of the whole run");
        done(s);

        for (name, spans, feed, mips) in [("no map feed", Vec::new(), false, 0..1), ("no level bound", Vec::new(), true, 0..0)] {
            let (mut s, takes, _) = rig(spans, feed, mips);
            s.mark_written_cover_with(A, 0, 0, (0, 4), Must::Whole, true);
            assert!(takes.lock().expect("takes").is_empty() && s.freshness.dates.is_empty(), "{name}");
            done(s);
        }
    }

    /// A dated run is a claim about its own backing: a CPU exposure of the allocation, a remap of the guest bytes onto other physical bytes, or
    /// a map that moved since the write refuses the read (`dated_backing_moved`), never asks the watch from the old stamp, and never falls back
    /// to a question that would pass.
    #[test]
    fn a_dated_tail_whose_backing_moved_since_the_write_is_refused() {
        for knob in 0..2 {
            let (w, asked, _) = dated_watch();
            let (exposure, shift) = (w.exposure.clone(), w.shift.clone());
            let (mut s, _, _, _) = live_written(w, &[(0, 4)]);
            match knob {
                0 => exposure.store(2, Ordering::SeqCst),
                _ => shift.store(0x10_0000, Ordering::SeqCst),
            }
            s.fresh_use(A);
            assert!(s.contents.parked[&A][0].e.stale, "{knob}");
            assert_eq!((s.freshness.tail_unproven, s.freshness.tail_dated), ([0, 0, 1, 0], 0), "{knob}");
            assert!(asked.lock().expect("asked").is_empty(), "{knob}: the old stamp is not asked of other bytes");
            done(s);
        }
    }

    /// The dated runs are kept only for the images that are held or parked (a flip drops the rest: a freed handle may name another image),
    /// replaced and trimmed by a newer overlapping run, and bounded without ever dropping an old claim.
    #[test]
    fn dated_runs_follow_their_image_and_stay_bounded() {
        let (w, _, _) = dated_watch();
        let (mut s, _, _, _) = live_written(w, &[(0, 4)]);
        assert_eq!(s.freshness.dates.of(0x8e).len(), 1);
        s.fresh_flip();
        assert_eq!(s.freshness.dates.of(0x8e).len(), 1, "the image is still parked");
        s.contents.parked.clear();
        s.fresh_flip();
        assert!(s.freshness.dates.is_empty(), "no image holds the handle any more");
        done(s);

        let d = |lo: u64, hi: u64, stamp: u64| Dated { lo, hi, backing: backing_at(lo, hi - lo), stamp };
        let mut dates = WriteDates::default();
        assert!(dates.put(7, d(100, 400, 1)));
        assert!(dates.put(7, d(200, 300, 2)));
        assert_eq!(dates.of(7), &[d(100, 200, 1), d(200, 300, 2), d(300, 400, 1)], "the older run keeps what the newer did not overwrite");
        assert!(!dates.put(7, d(500, 500, 3)) && !dates.put(7, Dated { backing: backing_at(0, 9), ..d(500, 600, 3) }), "empty or inconsistent runs are not kept");
        let mut full = WriteDates::default();
        for i in 0..WriteDates::PER_IMAGE as u64 {
            assert!(full.put(1, d(i * 10, i * 10 + 5, i)));
        }
        let before = full.of(1).to_vec();
        assert!(!full.put(1, d(10_000, 10_005, 99)), "a full list keeps its claims and refuses the new one");
        assert_eq!(full.of(1), &before[..]);
        assert!(full.put(1, d(0, 1000, 99)) && full.of(1).len() == 1, "a newer run that overwrote many replaces them and fits");
    }

    /// `dated_cover` against the backing the view has now.
    #[test]
    fn dated_runs_tile_a_view_only_over_the_same_backing() {
        let d = |lo: u64, hi: u64, stamp: u64| Dated { lo, hi, backing: backing_at(lo, hi - lo), stamp };
        let dates = [d(0x1000, 0x3000, 5), d(0x3000, 0x4000, 6)];
        let tiled = |view: (u64, u64)| NativeImages::<NoDiag>::dated_cover(&dates, view, backing_at(view.0, view.1 - view.0));
        match tiled((0x2000, 0x3800)) {
            DatedCover::Tiled(p) => assert_eq!(p, vec![d(0x2000, 0x3000, 5), d(0x3000, 0x3800, 6)]),
            _ => panic!("two runs tile the view"),
        }
        assert!(matches!(tiled((0x0800, 0x2000)), DatedCover::Open), "bytes before the first run");
        assert!(matches!(tiled((0x3800, 0x5000)), DatedCover::Open), "bytes after the last run");
        let moved = DirectBacking { exposure: 2, ..backing_at(0x2000, 0x1800) };
        assert!(matches!(NativeImages::<NoDiag>::dated_cover(&dates, (0x2000, 0x3800), moved), DatedCover::Moved));
        let remapped = DirectBacking { physical: 0x9000, ..backing_at(0x2000, 0x1800) };
        assert!(matches!(NativeImages::<NoDiag>::dated_cover(&dates, (0x2000, 0x3800), remapped), DatedCover::Moved));
        assert!(matches!(NativeImages::<NoDiag>::dated_cover(&dates, (0x2000, 0x3800), backing_at(0x2000, 0x10)), DatedCover::Open), "a backing that is not the view's");
    }
}
