//! Live reads use A's physical history and J's queue dependencies. Only
//! evidence collection runs under the image store lock.

use super::super::{
    compute::{At, GuestRange, refusal},
    issue::seam::{Arena, BufRef, Use},
    resource::{
        Access, AliasInvalidation, Backing, Batch, Blocker, ClearValue, Content, Coverage, CpuWriteHistory, Dependency, Destination, Evidence,
        LookupValidation, Operation, Phase, Producer, QueueOrder, RecordedWrite, Region, Resource,
        ResourceHistory, Storage, Timeline, UnresolvedDestination, VerifiedWrites, VersionId, Visibility,
        WriteCursor, checked_end,
    },
};
use super::{LiveArena, LiveShared, QueueArena};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

/// The refusal of a mapping that moved under a check, with a capped line naming the site and the bytes that first saw it (R8: which
/// of the places that compare the map generation is the one a run trips).
fn map_changed(site: &'static str, range: GuestRange) -> &'static str {
    static ROWS: AtomicU64 = AtomicU64::new(0);
    if ROWS.fetch_add(1, Ordering::Relaxed) < 24 {
        crate::info!("NFRAME LIVE map_changed site=visibility.{site} range={:#x}+{:#x}", range.base, range.len);
    }
    "cpu_write_mapping_changed"
}

/// The first byte range of `bytes` that no run of `runs` covers (`None`: the runs cover it, as `covered_backing` says), where the runs are the game's
/// own, in address order, of one map, each with an allocation. Every other fault of the runs (out of order, overlapping, no allocation, another map, a
/// run that does not clip) is `why`, the refusal the caller already had. No run at all is one hole over the whole range. Pure.
fn cpu_hole(bytes: GuestRange, runs: &[Backing], why: &'static str) -> Result<Option<GuestRange>, &'static str> {
    if runs.is_empty() {
        return Ok(Some(bytes));
    }
    let mut gap = None;
    // Every gap is taken (`Ok(true)`): the order, the allocation, the map generation and the clip of each run are still checked.
    super::write_claims::covered_backing_over(bytes, runs, &mut |hole| {
        gap.get_or_insert(hole);
        Ok(true)
    })
    .map_err(|_| why)?;
    Ok(gap)
}

pub(crate) struct Providers {
    pub order: Weak<dyn QueueOrder + Send + Sync>,
    pub cpu: Arc<dyn CpuWriteHistory + Send + Sync>,
    pub store: Weak<LiveShared>,
}

enum CpuRuns {
    One(Backing),
    Many(Vec<Backing>),
    /// G487 carry (unit N22-KC2): the runs that exist inside a range that has bytes no mapping holds (a hole around or between them; none at all when
    /// nothing in the range is mapped). The game's own bytes are the runs'; the hole is counted (`cpu_runs`) and read by no one.
    Gap(Vec<Backing>),
}

impl CpuRuns {
    fn pieces(&self) -> &[Backing] {
        match self {
            Self::One(run) => std::slice::from_ref(run),
            Self::Many(runs) | Self::Gap(runs) => runs,
        }
    }

    /// The answer of `inspect` for the range: over the whole range for the runs that cover it, and for a range with a hole over the bytes of each run
    /// that exists (a hole has no run and no version to inspect; the runs are in address order and disjoint, as `covered_backing_over` checked).
    fn inspect(
        &self, history: &dyn ResourceHistory, access: Access, request: Region,
    ) -> Result<super::write_claims::OutputList<ReadPiece>, &'static str> {
        let Self::Gap(runs) = self else { return inspect(history, access, request, self.pieces()) };
        let mut all = super::write_claims::OutputList::default();
        for run in runs {
            let part = Region { bytes: super::write_claims::backing_bytes(*run), ..request };
            all.append(inspect(history, access, part, std::slice::from_ref(run))?)?;
        }
        Ok(all)
    }
}

impl Providers {
    pub(super) fn order(&self) -> Result<Arc<dyn QueueOrder + Send + Sync>, &'static str> {
        self.order
            .upgrade()
            .ok_or("resource_queue_order_unavailable")
    }

    pub(super) fn store(&self) -> Result<Arc<LiveShared>, &'static str> {
        self.store.upgrade().ok_or("resource_history_unavailable")
    }

    fn check_mapping(&self, pieces: &[Backing]) -> Result<(), &'static str> {
        let generation = self.cpu.generation();
        for &piece in pieces {
            if piece.mapping() != generation {
                return Err(map_changed("check_mapping", piece.guest_range()));
            }
        }
        Ok(())
    }

    /// The runs of the bytes a CPU read asks about. Bytes no mapping holds (a hole around or inside the range, with or without a partially-resident-texture
    /// aperture over them) are not a refusal under G487 carry (unit N22-KC2, was `arena_gap`): the game has no byte there, so the read is judged over the runs
    /// that exist and the hole is counted unproven (`note_range_gap_carried`, one count and one capped line, case `non_resident` or `run_gap`). The live
    /// engine is always carry (`ImageStore::set_carry` at install). Every other check of the runs stays: one map generation, address order, a run
    /// with an allocation, each run's clip. A range with no run at all has no output to wait for (`CpuRuns::Gap` with no piece).
    fn cpu_runs(&self, arena: &LiveArena, request: Region) -> Result<CpuRuns, &'static str> {
        let bytes = request.bytes;
        let non_resident = arena.non_resident(bytes);
        let copies = super::super::copyfresh::global().latest();
        // Bytes the arena names non-resident have no run to capture as one: the runs that exist are asked for directly.
        let why = if non_resident {
            "resource_missing_backing"
        } else {
            match self.cpu.capture(bytes) {
                Ok(mut cursor) => {
                    cursor.run.mark.copies = copies;
                    return Ok(CpuRuns::One(cursor.run));
                }
                Err(why) => why,
            }
        };
        let generation = self.cpu.generation().0;
        let mut runs = crate::mem::resource_backing_runs(generation, bytes)
            .ok_or_else(|| map_changed("cpu_runs", bytes))?;
        let gap = cpu_hole(bytes, &runs, why)?;
        if let Some(hole) = gap {
            super::super::images::sparse::host::note_range_gap_carried(
                "visibility.cpu_runs", if non_resident { "non_resident" } else { "run_gap" }, hole);
        }
        for run in &mut runs {
            run.mark.copies = copies;
            *run = super::super::cpu_writes::capture_cpu_clip(&*self.cpu, *run)?.run;
        }
        Ok(if gap.is_some() { CpuRuns::Gap(runs) } else { CpuRuns::Many(runs) })
    }

    pub(super) fn cpu_read(
        &self,
        arena: &LiveArena,
        bytes: GuestRange,
        deadline: std::time::Instant,
        pending: &[(usize, u64)],
    ) -> Result<(), &'static str> {
        let order = self.order()?;
        let access = Access::CpuRead { slot: None };
        let request = Region {
            resource: Resource::Host,
            bytes,
            rect: None,
            z: None,
            samples: None,
        };
        let store = self.store()?;
        let runs = self.cpu_runs(arena, request)?;
        self.check_mapping(runs.pieces())?;
        let mut proof = None;
        store.live_history(&mut |history| {
            proof = Some(runs.inspect(history, access, request)?);
            Ok(())
        })?;
        let proof = proof.ok_or("resource_missing_contents")?;
        for &(slot, value) in pending {
            if !proof.iter().any(|piece| piece.cpu_destination.is_some_and(|source| source.covers_pending(slot, value))) {
                return Err("cpu_readback_writer_unproven");
            }
        }
        // Verify every piece before starting a wait. A disjoint alias or
        // an unbound output cannot be read through a different host view.
        for piece in proof.iter().filter(|piece| piece.writer.is_some()) {
            let source = piece.cpu_destination.ok_or("cpu_readback_unpublished")?.backing();
            if source.allocation != piece.backing.allocation || source.storage != piece.backing.storage {
                return Err("cpu_readback_source_changed");
            }
        }
        // Select once. Completing a batch cannot replace the source of this read.
        for piece in proof.iter() {
            if let Some(writer) = piece.writer {
                let bytes = piece.region.bytes;
                let source = piece.cpu_destination.ok_or("cpu_readback_unpublished")?;
                let target = super::super::cpu_writes::ReadbackTarget::capture(&*self.cpu, writer, source.backing())?;
                super::wait_cpu_output(&*order, writer, deadline)?;
                target.before_publish(&*self.cpu, writer, order.phase(writer.batch).map_err(|stop| stop.0)?, bytes)?;
                if !arena.host.mapped(bytes.base, bytes.len) {
                    return Err("cpu_readback_unpublished");
                }
            }
        }
        store.live_history(&mut |history| revalidate_read(history, access, &proof))?;
        self.check_mapping(runs.pieces())?;
        #[cfg(test)]
        {
            use super::super::resource::fixtures::joined::proof::{Event, collecting, observe};
            if bytes.len <= 4096 && collecting() {
                let mut data = vec![0; bytes.len as usize];
                if arena.read(bytes, &mut data).is_ok() {
                    observe(|| Event::Readback {
                        region: request, bytes: data,
                        versions: proof.iter().map(|piece| piece.version).collect(),
                        backing: proof.iter().map(|piece| piece.backing).collect(),
                    });
                }
            }
        }
        Ok(())
    }

    /// The check of a GPU read, with one answer added for reads of bytes: a clip no GPU version, blocker or pending effect speaks for
    /// (nothing wrote it, or only the CPU did, or a completed GPU version the CPU has changed since) is the CPU's bytes as they are
    /// in memory, as they are for any GPU work submitted after the CPU wrote them. The clip enters the history as a Host version
    /// numbered by this read's own capture, and the read looks once more. Every other refusal stays as it was.
    fn check(
        &self,
        order: &dyn QueueOrder,
        access: Access,
        request: Region,
        runs: &[Backing],
        gate: &HostGate<'_>,
    ) -> Result<Dependency, &'static str> {
        let answer = self.check_covered(order, access, request, runs, gate);
        if answer != Err(MISSING_BACKING) || !carries_gpu_read(access) {
            return answer;
        }
        check_gpu_read_over_holes(request, runs, |part, run| {
            self.check_covered(order, access, part, std::slice::from_ref(run), gate)
        })
    }

    fn check_covered(
        &self,
        order: &dyn QueueOrder,
        access: Access,
        request: Region,
        runs: &[Backing],
        gate: &HostGate<'_>,
    ) -> Result<Dependency, &'static str> {
        match self.check_versions(order, access, request, runs) {
            Err(why) if host_answerable(why) && host_read(access, request, runs) => {
                if self.adopt_host_bytes(access, request, runs, gate) > 0 {
                    return self.check_versions(order, access, request, runs);
                }
                Err(why)
            }
            Err(why) if host_answerable(why) => {
                note_no_host_answer(access, request, runs, why);
                Err(why)
            }
            done => done,
        }
    }

    /// Give the clips of the read that only memory speaks for a Host version each. Returns how many were given. Nothing is given
    /// for a clip a pending GPU write of the arena or a pending CP effect of any queue covers, or one a Host version cannot cut
    /// (`History::host_write_over`). The guards read the arena and the queues, so they run with no history lock held, and the
    /// history is read again under its lock before anything is written.
    fn adopt_host_bytes(&self, access: Access, request: Region, runs: &[Backing], gate: &HostGate<'_>) -> usize {
        let Ok(store) = self.store() else { return 0 };
        let mut found = Vec::new();
        let seen = store.live_history(&mut |history| {
            found = host_candidates(history, access, request, runs)?;
            Ok(())
        });
        if seen.is_err() {
            return 0;
        }
        found.retain(|&(bytes, _)| gate.allows(bytes));
        if found.is_empty() {
            return 0;
        }
        let mut adopted = 0;
        let _ = store.live_history(&mut |history| {
            adopted = adopt_host_bytes(history, access, request, runs, Some(&found), &in_place).len();
            Ok(())
        });
        adopted
    }

    fn check_versions(
        &self,
        order: &dyn QueueOrder,
        access: Access,
        request: Region,
        runs: &[Backing],
    ) -> Result<Dependency, &'static str> {
        let store = self.store()?;
        self.check_mapping(runs)?;
        let mut proof = None;
        store.live_history(&mut |history| {
            let read = inspect(history, access, request, runs)?;
            if read.iter().any(|piece| piece.writer.is_some()) {
                proof = Some(read);
            } else {
                revalidate_read(history, access, &read)?;
            }
            Ok(())
        })?;
        if let Some(proof) = proof {
            // Queue state can acquire submit locks. Check it after dropping
            // the history lock, then revalidate before using the receipts.
            for piece in proof.iter() {
                let Some(writer) = piece.writer else { continue };
                let dependency = order.dependency(writer, access).map_err(|stop| stop.0)?;
                if dependency != Dependency::Ready {
                    self.check_mapping(runs)?;
                    return Ok(dependency);
                }
            }
            store.live_history(&mut |history| revalidate_read(history, access, &proof))?;
        }
        self.check_mapping(runs)?;
        Ok(Dependency::Ready)
    }
}

/// The blocker's own verdict (the refusal of the writer it was booked for). A read that is not a carry call (`reader_named`) takes it as
/// its refusal; a carry call takes its own name instead (`read_piece`).
fn blocker_reason(blocked: &Blocker) -> &'static str {
    match blocked {
        Blocker::Skipped { why, .. } => why,
        Blocker::Possible(write) => write.why,
    }
}

/// The command a blocker was booked for: its queue, packet number and packet.
fn blocker_at(blocked: &Blocker) -> At {
    match blocked {
        Blocker::Skipped { at, .. } => *at,
        Blocker::Possible(write) => write.at,
    }
}

/// What a read of bytes asks of the arena and the queues before the CPU's bytes may answer for it. Both are read with no history
/// lock held.
pub(super) struct HostGate<'a> {
    /// A CPU effect (a RELEASE_MEM label, a stamp, a deferred word) of any queue is still to be written over `start..end`, and this
    /// read is not ordered after it (`Spine::gpu_read_hits_cp_effect`). The effect stays a dependency, never host bytes.
    pub cp_pending: &'a dyn Fn(u64, u64) -> bool,
    /// A recorded GPU write of the arena covers the bytes and has not finished (`Arena::gpu_written`, the check a CPU read of a
    /// word makes). Its version is not in the history yet, so the bytes are not the CPU's.
    pub gpu_written: &'a dyn Fn(GuestRange) -> bool,
}

impl HostGate<'_> {
    /// Whether neither guard speaks for the bytes.
    fn allows(&self, bytes: GuestRange) -> bool {
        let end = bytes.base.saturating_add(bytes.len);
        !(self.gpu_written)(bytes) && !(self.cp_pending)(bytes.base, end)
    }
}

/// The refusals of a clip that memory can answer: nothing wrote it, or a version of it is stale because the CPU wrote since
/// (the write watch of the version's own capture), or the watch lost the history of that capture. Every other name is another cause
/// (a blocker, a pending writer, an alias, a changed map) and keeps its answer.
fn host_answerable(why: &str) -> bool {
    matches!(why, "read_before_write" | "cpu_write_clip_changed" | "cpu_write_history_expired")
}

/// Whether the read is a GPU read of bytes whose every run is the game's own memory (`Storage::Direct`), where the device reads the
/// memory in place. An image's contents, a write, and an engine-owned allocation (the device reads its own copy, which memory says
/// nothing about) are not.
///
/// An owned run (and a completed GPU write that is not in place) keeps its refusal here, and no PC way is missing for it: a PC engine
/// stages the CPU's bytes and copies them into the allocation, in queue order, before the read, then the history records a Host
/// version once that copy is recorded. The copy is a command, and this check has no command buffer. It belongs where the buffer
/// input is pinned with one: `resolve.rs` `pin_buffer_input` (and `pin_copy_source`), called from the dispatch recorder in
/// `compute.rs` and `draw/color_pass.rs`. `History::host_write_over` already takes the Owned run and the capture event for that
/// record. (Files outside H1's list.)
fn host_read(access: Access, request: Region, runs: &[Backing]) -> bool {
    matches!(access, Access::Gpu { usage: Use::Read | Use::Indirect | Use::TransferSrc, .. })
        && matches!(request.resource, Resource::Host | Resource::Buffer(_) | Resource::Metadata(_))
        && !runs.is_empty()
        && runs.iter().all(|run| matches!(run.storage, Storage::Direct(_)))
}

/// The storage kind that kept memory from answering a GPU read of bytes no version speaks for (`host_read` said no for a run that is
/// not the game's own memory), or None when the read is not that kind of read.
fn not_in_place(access: Access, request: Region, runs: &[Backing]) -> Option<&'static str> {
    let bytes = matches!(access, Access::Gpu { usage: Use::Read | Use::Indirect | Use::TransferSrc, .. })
        && matches!(request.resource, Resource::Host | Resource::Buffer(_) | Resource::Metadata(_));
    let owned = runs.iter().filter(|run| matches!(run.storage, Storage::Owned { .. })).count();
    (bytes && owned > 0).then_some(if owned == runs.len() { "owned" } else { "direct_and_owned" })
}

/// A capped line for a GPU read of bytes that nothing wrote and that memory cannot answer for because a run is the engine's own
/// allocation (gfx #90: `read_before_write writer_unbooked` at a dmem address). Names the command, the bytes and the storage kind, so
/// the next run says which reads meet an Owned run. The refusal is unchanged. Refusal path only.
fn note_no_host_answer(access: Access, request: Region, runs: &[Backing], why: &'static str) {
    static ROWS: AtomicU64 = AtomicU64::new(0);
    let (Some(storage), Access::Gpu { op, .. }) = (not_in_place(access, request, runs), access) else { return };
    if ROWS.fetch_add(1, Ordering::Relaxed) < 24 {
        let At { queue, seq, packet, .. } = op.at;
        crate::info!(
            "NFRAME LIVE host_unanswered why={why} q{queue} #{seq} packet={packet:#x} range={:#x}+{:#x} storage={storage}",
            request.bytes.base, request.bytes.len
        );
    }
}

/// The capped line of a `resource_alias_unproven` return of this file: the site, the command and the storage kinds of the runs.
fn alias_unproven(site: &'static str, at: At, runs: &[Backing], range: GuestRange) -> &'static str {
    static ROWS: AtomicU64 = AtomicU64::new(0);
    if ROWS.fetch_add(1, Ordering::Relaxed) < 24 {
        let owned = runs.iter().filter(|run| matches!(run.storage, Storage::Owned { .. })).count();
        let storage = match (owned, runs.len()) {
            (0, 0) => "none",
            (0, _) => "direct",
            (o, n) if o == n => "owned",
            _ => "direct_and_owned",
        };
        crate::info!(
            "NFRAME LIVE alias_unproven site=visibility.{site} q{} #{} range={:#x}+{:#x} storage={storage}",
            at.queue, at.seq, range.base, range.len
        );
    }
    "resource_alias_unproven"
}

/// Whether `declared` (the aliases a resolved destination names) names every view `current` has (the aliases the kernel's map gives now,
/// `mem::resource_backing_aliases`). A view is named by an alias of the same allocation that covers its guest bytes with the same
/// physical bytes under them, or, for runs that are not Direct, by an equal run. Extra declared aliases are fine: they block more bytes,
/// never fewer. Cost: one pass over the views, each tested against the declared aliases.
fn views_named(declared: &[Backing], current: &[Backing]) -> bool {
    current.iter().all(|&view| declared.iter().any(|&alias| view_covers(alias, view)))
}

fn view_covers(alias: Backing, view: Backing) -> bool {
    if alias.allocation != view.allocation {
        return false;
    }
    match (alias.storage, view.storage) {
        (Storage::Direct(a), Storage::Direct(v)) => {
            let ends = (a.guest.checked_add(a.backing.len), v.guest.checked_add(v.backing.len));
            let shifted = v.guest.checked_sub(a.guest).and_then(|shift| a.backing.physical.checked_add(shift));
            matches!(ends, (Some(a_end), Some(v_end)) if v_end <= a_end) && shifted == Some(v.backing.physical)
        }
        (alias, view) => alias == view,
    }
}

/// A GPU write the memory holds in place: the device wrote the game's own window, so the bytes of a finished write are in memory.
fn in_place(write: &RecordedWrite) -> bool {
    write.host_destination().is_some()
}

type Clipped = (GuestRange, Backing);

/// The clips of a read of bytes that the history answers `Missing` for a reason memory can answer (`host_answerable`), each with
/// the run that backs it. A blocked clip, a version, and any other refusal are not in it.
fn host_candidates(
    history: &dyn ResourceHistory,
    access: Access,
    request: Region,
    runs: &[Backing],
) -> Result<Vec<Clipped>, &'static str> {
    let mut found = Vec::new();
    history.inspect(request, runs, access, &mut |clip, evidence| {
        if let Evidence::Missing(why) = evidence
            && host_answerable(why)
        {
            let run = runs.iter().find_map(|run| run.clip(clip.bytes).ok()).ok_or("resource_missing_backing")?;
            found.push((clip.bytes, run));
        }
        Ok(())
    })?;
    Ok(found)
}

/// Record each candidate clip (all of them, or the `approved` ones) as a Host version numbered by its run's own capture, where the
/// history lets host bytes cut what it holds there. A clip the history refuses (a pending GPU version, an image's) stays as it was.
fn adopt_host_bytes(
    history: &mut dyn ResourceHistory,
    access: Access,
    request: Region,
    runs: &[Backing],
    approved: Option<&[Clipped]>,
    replaces: &dyn Fn(&RecordedWrite) -> bool,
) -> Vec<VersionId> {
    let Ok(found) = host_candidates(history, access, request, runs) else { return Vec::new() };
    let mut adopted = Vec::new();
    for (bytes, run) in found {
        if approved.is_some_and(|approved| !approved.contains(&(bytes, run))) {
            continue;
        }
        let region = Region { resource: Resource::Host, bytes, rect: None, z: None, samples: None };
        if let Ok(id) = history.host_write_over(region, run, run.watch, &[], replaces) {
            adopted.push(id);
        }
    }
    adopted
}

/// Whether the store covers every byte of its region.
fn overwrites_whole(write: &RecordedWrite) -> bool {
    let store = write.store();
    match store.overwrite {
        Coverage::Whole => true,
        Coverage::Bytes(bytes) => bytes == store.region.bytes,
        Coverage::None | Coverage::Texels { .. } => false,
    }
}

/// A store of plain bytes to the game's own memory that no lookup stands behind: the only stores whose old bytes, or whose
/// freshness against the CPU, this file decides here.
fn byte_store(write: &RecordedWrite) -> bool {
    write.lookup().is_none()
        && matches!(write.store().region.resource, Resource::Buffer(_) | Resource::Host)
        && matches!(write.backing().storage, Storage::Direct(_))
}

/// Whether publishing the write needs the bytes it replaces to be known (`History::publish` checks them): a declared load, or a
/// store that does not cover its region and holds contents of its own.
fn old_bytes_wanted(write: &RecordedWrite) -> bool {
    let unproven = matches!(write.store().content, Content::Pending { .. } | Content::Unknown(_));
    write.declaration().load != Coverage::None || (!overwrites_whole(write) && !unproven)
}

/// A store that replaces all of its bytes with plain contents and keeps none of the old ones.
fn replaces_whole(write: &RecordedWrite) -> bool {
    byte_store(write)
        && overwrites_whole(write)
        && write.declaration().load == Coverage::None
        && matches!(write.store().content, Content::Plain | Content::Clear(ClearValue::Fill(_)))
}

/// Why a piece of a read cannot be used. A GPU read that an earlier refused or unrun writer still blocks is the reader's own refusal
/// (G487, a carry call, `reader_named`): `unrun_writer_read` for bytes, `read_before_write` for an image. Both are proof names the
/// caller carries (`resolve::carries`). The writer's verdict stays on the writer, and the reader names the writer through `blocker`, so the
/// census still books the writer as the root. Any other read the same writer blocks (a CPU read, a transfer or indirect read) keeps the
/// writer's name as its refusal and still carries `blocker` (a CPU read names nobody).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Unread {
    why: &'static str,
    blocker: Option<At>,
}

impl From<&'static str> for Unread {
    fn from(why: &'static str) -> Self {
        Self { why, blocker: None }
    }
}

/// The refusal of an image read that an unrun writer blocks: the image has no version of its own to read from yet (G487), the same name
/// the history gives a read of an image nothing wrote.
const IMAGE_BLOCKED_READ: &str = "read_before_write";

/// Whether the read is a carry call that takes its own name under a blocker. Every GPU read of the live arena is a live call, and a live
/// call is a carry call (`BookRef::carry`: a missing proof taints the command and it runs). A read of bytes is named when it is a shader
/// read (`Use::Read`: the engine's plain bytes read; indirect and transfer reads keep the writer's name, as before). A read of an image is
/// named when it is a shader read or a colour load (`Use::Color`, the load of an attachment the draw blends over, which the draw carries by
/// `resolve::carries` too). A CPU read keeps the writer's verdict: its hook decides on what the readers took (`Hooks`), not here.
fn reader_named(access: Access, is_bytes: bool) -> bool {
    match access {
        Access::Gpu { usage, .. } if is_bytes => matches!(usage, Use::Read),
        Access::Gpu { usage, .. } => matches!(usage, Use::Read | Use::Color),
        Access::CpuRead { .. } | Access::CpuWrite { .. } => false,
    }
}

const MISSING_BACKING: &str = "resource_missing_backing";

fn carries_gpu_read(access: Access) -> bool {
    match access {
        Access::Gpu { usage, .. } => match usage {
            Use::Read | Use::Indirect | Use::TransferSrc | Use::Color | Use::Depth { .. } | Use::DepthSplit { .. } => true,
            Use::Write | Use::TransferDst => false,
        },
        Access::CpuRead { .. } | Access::CpuWrite { .. } => false,
    }
}

/// Reach each resident piece through the same version check as a covered read. A missing proof on one piece
/// cannot hide a dependency on another. Queue progress and revalidation stay with the caller.
fn check_gpu_read_over_holes(
    request: Region, runs: &[Backing], mut check: impl FnMut(Region, &Backing) -> Result<Dependency, &'static str>,
) -> Result<Dependency, &'static str> {
    checked_end(request.bytes)?;
    let mut gaps = Vec::new();
    if runs.is_empty() {
        gaps.push(request.bytes);
    } else {
        super::write_claims::covered_backing_over(request.bytes, runs, &mut |gap| {
            gaps.push(gap);
            Ok(true)
        })?;
    }
    if gaps.is_empty() {
        return Err(MISSING_BACKING);
    }
    for gap in gaps {
        super::super::images::sparse::host::note_range_gap_carried("visibility.gpu_read", "run_gap", gap);
    }

    let mut dependency = None;
    let mut failure = None;
    for run in runs {
        let bytes = super::write_claims::backing_bytes(*run);
        let mut part = Region { bytes, ..request };
        if let Resource::Buffer(buffer) | Resource::Metadata(buffer) = &mut part.resource {
            let offset = bytes.base - request.bytes.base;
            let limit = offset.checked_add(bytes.len).ok_or(PHYSICAL_OVERFLOW)?;
            if limit > buffer.len {
                return Err(MISSING_BACKING);
            }
            buffer.offset.checked_add(limit).ok_or(PHYSICAL_OVERFLOW)?;
            buffer.offset += offset;
            buffer.len = bytes.len;
        }
        match check(part, run) {
            Ok(Dependency::Ready) => {}
            Ok(step) => { dependency.get_or_insert(step); }
            Err(why) => { failure.get_or_insert(why); }
        }
    }
    match (dependency, failure) {
        (Some(step), _) => Ok(step),
        (None, Some(why)) => Err(why),
        (None, None) => Ok(Dependency::Ready),
    }
}

const PHYSICAL_OVERFLOW: &str = "resource_physical_overflow";

struct ReadPiece {
    version: VersionId,
    region: Region,
    backing: Backing,
    writer: Option<Operation>,
    cpu_destination: Option<super::super::submit::pending::CpuReadbackSource>,
}

fn revalidate_read(
    history: &mut dyn ResourceHistory,
    access: Access,
    proof: &super::write_claims::OutputList<ReadPiece>,
) -> Result<(), &'static str> {
    for piece in proof.iter() {
        let current = history.revalidate(piece.version, piece.region, piece.backing, access)?;
        if let Some(source) = piece.cpu_destination
            && super::super::submit::pending::CpuReadbackSource::capture(current, piece.region.bytes).ok() != Some(source)
        {
            return Err("cpu_readback_source_changed");
        }
        #[cfg(test)]
        if let Access::Gpu { op, usage } = access {
            use super::super::resource::fixtures::joined::proof::{Event, observe};
            observe(|| Event::Pinned { reader: op, usage, region: piece.region,
                version: piece.version, backing: piece.backing });
        }
    }
    if let Access::Gpu { op, .. } = access {
        for piece in proof.iter() {
            history.retain(piece.version, op.batch)?;
        }
    }
    Ok(())
}

fn inspect(
    history: &dyn ResourceHistory,
    access: Access,
    request: Region,
    runs: &[Backing],
) -> Result<super::write_claims::OutputList<ReadPiece>, &'static str> {
    super::write_claims::covered_backing(request.bytes, runs)?;
    let mut result = super::write_claims::OutputList::default();
    let is_bytes = matches!(
        request.resource,
        Resource::Host | Resource::Buffer(_) | Resource::Metadata(_)
    );
    let end = checked_end(request.bytes)?;
    let mut next = request.bytes.base;
    // A carry call (a live GPU shader read, or an image's colour load) is named after its own refusal, never the writer's verdict. A
    // CPU read keeps the writer's own verdict.
    let named_by_reader = reader_named(access, is_bytes);
    let mut blocker = None;
    let walked = history.inspect(request, runs, access, &mut |clip, evidence| {
        if is_bytes {
            let clip_end = checked_end(clip.bytes)?;
            if clip.bytes.base != next || clip_end > end {
                return Err("resource_incomplete_contents");
            }
            next = clip_end;
        }
        let piece = read_piece(is_bytes, clip, evidence, runs, matches!(access, Access::CpuRead { .. }), named_by_reader)
            .map_err(|unread| {
                blocker = unread.blocker;
                unread.why
            })?;
        result.push_piece(piece)
    });
    if walked.is_err() {
        note_blocked(access, request, blocker);
        if !is_bytes && let Access::Gpu { op, .. } = access {
            // The image's bytes the refused read asked for: the census looks for a refused writer anywhere over them.
            super::refusal_census::note_image_backing(op.at, request.bytes);
        }
    }
    walked?;
    if result.is_empty() {
        return Err("resource_missing_contents");
    }
    if is_bytes && next != end {
        return Err("resource_incomplete_contents");
    }
    Ok(result)
}

/// Tell the refusal census which writer blocks this GPU read, so the census books the writer as the root
/// and the reader as derived. Nothing is recorded unless the census runs.
fn note_blocked(access: Access, request: Region, blocker: Option<At>) {
    if let (Some(by), Access::Gpu { op, .. }) = (blocker, access) {
        super::refusal_census::note_blocked_read(op.at, request.bytes.base, by);
    }
}

fn read_piece(
    is_bytes: bool,
    clip: Region,
    evidence: Evidence<'_>,
    runs: &[Backing],
    cpu_read: bool,
    named_by_reader: bool,
) -> Result<ReadPiece, Unread> {
    let version = match evidence {
        Evidence::Version(version) => version,
        // G487 carry: the reader's own name for the proof it lacks, whatever the blocker's verdict is (a skipped or refused writer's, or an
        // unbounded blocker's). The blocker stays named, so the census books the writer as the root and the reader as derived. The
        // command then runs on the memory or image as it stands in queue order, counted unproven by its caller.
        Evidence::Blocked(blocker) if named_by_reader => {
            let why = if is_bytes { refusal::UNRUN_WRITER_READ } else { IMAGE_BLOCKED_READ };
            return Err(Unread { why, blocker: Some(blocker_at(blocker)) });
        }
        // Not named by its reader: the refusal keeps the blocker's own name, and the blocker stays with it, so the census books the reader
        // as derived of that writer. A CPU read keeps the writer's own verdict and names nobody.
        Evidence::Blocked(blocker) => return Err(Unread { why: blocker_reason(blocker), blocker: (!cpu_read).then(|| blocker_at(blocker)) }),
        Evidence::Missing(why) => return Err(why.into()),
    };
    let backing = runs
        .iter()
        .find_map(|run| run.clip(clip.bytes).ok())
        .ok_or("resource_missing_backing")?;
    if let Content::Unknown(why) = version.content {
        return Err(why.into());
    }
    if matches!(version.content, Content::Pending { .. }) {
        return Err("resource_contents_pending".into());
    }
    if is_bytes && !matches!(version.content, Content::Plain | Content::Clear(ClearValue::Fill(_))) {
        return Err("resource_bytes_unavailable".into());
    }
    let (writer, cpu_destination) = match &version.producer {
        Producer::Gpu { write, .. } => {
            // The receipt holds the command-time buffer and byte placement.
            // A newly looked-up descriptor cannot stand for this destination.
            let direct = cpu_read && write.host_destination().is_some_and(|dst| {
                dst.base <= clip.bytes.base && checked_end(dst).ok().zip(checked_end(clip.bytes).ok())
                    .is_some_and(|(end, clip_end)| clip_end <= end)
            });
            let source = direct.then(|| super::super::submit::pending::CpuReadbackSource::capture(version, clip.bytes))
                .transpose().map_err(|stop| stop.0)?;
            (Some(write.declaration().op), source)
        }
        Producer::Host { .. } => (None, None),
    };
    Ok(ReadPiece {
        version: version.id,
        region: clip,
        backing,
        writer,
        cpu_destination,
    })
}

/// Check the resolver's witness before asking A to replace a blocker.
/// A owns the occurrence comparison and indexes the resulting physical reach.
fn validate_resolution(
    previous: &UnresolvedDestination,
    resolved: &Destination,
    generation: u64,
) -> Result<(), &'static str> {
    let descriptor = previous
        .descriptor
        .as_ref()
        .ok_or("resource_descriptor_unproven")?;
    if descriptor.generation == 0 || descriptor.mark.map != generation {
        return Err("resource_stale_descriptor");
    }
    let (bounds, runs, aliases) = match resolved {
        Destination::Allocation {
            bounds,
            runs,
            aliases,
        } => (*bounds, &**runs, &**aliases),
        Destination::Exact {
            region,
            runs,
            aliases,
        } => (region.bytes, &**runs, &**aliases),
        Destination::Unbounded => return Err("resource_destination_unbounded"),
    };
    super::write_claims::covered_backing(bounds, runs)?;
    if runs
        .iter()
        .chain(aliases)
        .any(|run| run.mark.map != generation)
    {
        return Err(map_changed("validate_resolution", bounds));
    }
    for alias in aliases {
        let mut proven = false;
        for run in runs {
            proven |= run.overlaps(*alias)?;
        }
        if !proven {
            return Err(alias_unproven("validate_resolution", previous.at, runs, bounds));
        }
    }
    Ok(())
}

impl Visibility for QueueArena<'_> {
    fn check(
        &self,
        access: Access,
        request: Region,
        runs: &[Backing],
    ) -> Result<Dependency, &'static str> {
        let providers = self.inner.resource_providers()?;
        let order = providers.order()?;
        let gate = HostGate {
            cp_pending: &|start, end| self.spine.gpu_read_hits_cp_effect(self.slot, start, end),
            gpu_written: &|bytes| self.inner.gpu_written(bytes),
        };
        providers.check(&*order, access, request, runs, &gate)
    }

    fn narrow(
        &self,
        previous: &UnresolvedDestination,
        resolved: Destination,
    ) -> Result<(), &'static str> {
        let providers = self.inner.resource_providers()?;
        let store = providers.store()?;
        // A compares the original descriptor generation, inputs and current
        // blocker under the store lock before replacing that one occurrence.
        let (runs, aliases) = match &resolved {
            Destination::Allocation { runs, aliases, .. } | Destination::Exact { runs, aliases, .. } => (runs, aliases),
            Destination::Unbounded => return Err("resource_destination_unbounded"),
        };
        let reach = match &resolved {
            Destination::Allocation { bounds, .. } => *bounds,
            Destination::Exact { region, .. } => region.bytes,
            Destination::Unbounded => GuestRange { base: 0, len: 0 },
        };
        let map = providers.cpu.generation().0;
        validate_resolution(previous, &resolved, map)?;
        let current = crate::mem::resource_backing_aliases(map, runs)?;
        // The destination must name every view the kernel's map gives now. It may name more (n20xq item 1: the resolver's walk is
        // conservative, it keeps every run of every other mapping of the physical bytes, whatever its lifetime, exposure, offset or
        // contiguity, so the same views are named in pieces of another size), never fewer: a view left out could be written unordered.
        if !views_named(aliases, &current) {
            return Err(alias_unproven("narrow", previous.at, runs, reach));
        }
        store.live_history(&mut |history| {
            if providers.cpu.generation().0 != map { return Err(map_changed("narrow", reach)); }
            history.narrow(previous, resolved.clone())
        })?;
        store.refresh_destinations(|at| at == previous.at);
        Ok(())
    }

    fn indirect(
        &self,
        reader: Operation,
        request: GuestRange,
        runs: &[Backing],
    ) -> Result<BufRef, &'static str> {
        checked_end(request)?;
        let b = self.locate_dispatch_buffer(request)?;
        let region = Region {
            resource: Resource::Buffer(b),
            bytes: request,
            rect: None,
            z: None,
            samples: None,
        };
        (self.check(
            Access::Gpu {
                op: reader,
                usage: Use::Indirect,
            },
            region,
            runs,
        )? == Dependency::Ready)
            .then_some(b)
            .ok_or("indirect_args_dependency_pending")
    }
}

impl LiveArena {
    pub(super) fn resource_providers(&self) -> Result<&Providers, &'static str> {
        self.resource_providers
            .get()
            .ok_or("resource_visibility_unavailable")
    }
}

impl LiveShared {
    /// Apply the exact completed writes and old map incarnations reported by
    /// the kernel. A dirty page remains freshness evidence only.
    pub(super) fn sync_cpu_resource_events(&self) -> Result<(), &'static str> {
        use super::super::resource::CpuChange;
        let Ok(providers) = self.arena.resource_providers() else { return Ok(()) };
        let mut cursor = self.resource_cpu_cursor.lock();
        if *cursor == super::super::cpu_writes::windows::stamp() {
            return Ok(());
        }
        let (next, events, _) = match super::super::cpu_writes::windows::changes_since(*cursor, &[]) {
            Err("cpu_write_history_expired") => {
                *cursor = super::super::cpu_writes::windows::stamp();
                return Err("cpu_write_history_expired");
            }
            result => result?,
        };
        let generation = providers.cpu.generation();
        for change in events {
            match change {
                CpuChange::Written { event, run } if run.mapping() == generation => {
                    let bytes = super::super::resolve::backing_bytes(run);
                    if super::super::cpu_writes::revalidate_cpu_clip(&*providers.cpu, WriteCursor { run }, bytes).is_err() {
                        continue;
                    }
                    let change = CpuChange::Written { event, run };
                    let mut images = self.lock_images();
                    if let super::StoredImages::Native(native) = &mut images.0 {
                        // A port write supplies exact bytes, but the watch
                        // does not prove it ordered after an overlapping GPU
                        // producer. History rejects that case independently.
                        if let Err(why) = native.record_initial_host_contents(change, &[])
                            && why != "resource_unordered_writers"
                        {
                            return Err(why);
                        }
                    }
                }
                CpuChange::Remapped { old, .. } => {
                    let bytes = super::super::resolve::backing_bytes(old);
                    let mark = super::super::issue::seam::RangeMark { map: generation.0, ..old.mark };
                    let after = crate::mem::resource_backing_runs(mark.map, bytes)
                        .ok_or_else(|| map_changed("sync_remap", bytes))?;
                    let mut images = self.lock_images();
                    if let super::StoredImages::Native(native) = &mut images.0 {
                        native.remap_resource_backing(bytes, &[old], &after)?;
                    }
                }
                _ => {}
            }
        }
        *cursor = next;
        Ok(())
    }

    /// Install once after A, J and O have supplied the live providers.
    pub(crate) fn bind_resource_visibility(
        self: &Arc<Self>,
        order: &Arc<dyn QueueOrder + Send + Sync>,
        cpu: Arc<dyn CpuWriteHistory + Send + Sync>,
    ) -> Result<(), &'static str> {
        self.arena
            .resource_providers
            .set(Providers {
                order: Arc::downgrade(order),
                cpu,
                store: Arc::downgrade(self),
            })
            .map_err(|_| "resource_visibility_already_bound")
    }

    pub(super) fn live_history(
        &self,
        visit: &mut dyn FnMut(&mut dyn ResourceHistory) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        self.lock_images().0.with_history(visit)
    }

    /// Booking an actual identified destination must happen before
    /// returning from its producer, so no consumer can read a stale version.
    pub(crate) fn block_destination(
        &self,
        cause: UnresolvedDestination,
    ) -> Result<(), &'static str> {
        self.live_history(&mut |history| history.block(Blocker::Possible(cause.clone())))
    }

    /// Re-read the remaining possible stores of booked destinations from the
    /// resource history, then install them in the book. The two locks are
    /// never held together. The refresh guard keeps a slower, older read from
    /// replacing a newer one.
    pub(super) fn refresh_destinations(&self, affected: impl Fn(super::At) -> bool) {
        if !self.book.has_destination_writers() { return; }
        let _serial = self.book.refresh_guard();
        let ats = self.book.destination_ats(affected);
        if ats.is_empty() { return; }
        let mut fresh = Vec::with_capacity(ats.len());
        let _ = self.live_history(&mut |history| {
            fresh.clear();
            fresh.extend(ats.iter().map(|&at| (at, history.destination_runs(at, None))));
            Ok(())
        });
        self.book.install_destinations(fresh);
    }

    /// A store that replaces all of its bytes, recorded and not yet run, does not care what the CPU wrote to them, or to the rest of
    /// their page, since its capture: the GPU write comes after and replaces them. Its capture moves to now, so a CPU mark set before
    /// the publication is not a change after the write, and does not refuse it (`cp_unpublished cpu_write_clip_changed`). A store that
    /// keeps old bytes keeps the check; one whose capture cannot be redone keeps the capture it has.
    fn keep_whole_overwrites_fresh(&self, writes: &mut [RecordedWrite]) {
        let Ok(providers) = self.arena.resource_providers() else { return };
        let Ok(order) = providers.order() else { return };
        let Some(first) = writes.first() else { return };
        if !matches!(order.phase(first.declaration().op.batch), Ok(Phase::Recorded)) {
            return;
        }
        for write in writes.iter_mut().filter(|write| replaces_whole(write)) {
            let Ok(clip) = write.backing.clip(write.store().region.bytes) else { continue };
            if let Ok(cursor) = super::super::cpu_writes::capture_cpu_clip(&*providers.cpu, clip) {
                write.backing.watch = cursor.run.watch;
            }
        }
    }

    /// A store of bytes whose old bytes no GPU command and no blocker speaks for takes them as the CPU's, as a GPU read of them
    /// would (`adopt_host_bytes`): without them the publication refuses (`publication_previous_contents_unproven`). Done before the
    /// publication cuts what it replaces, so the cuts see them. The store's own bytes are in the arena's pending write table, so
    /// that guard cannot be asked here; the history's answer alone decides, and a pending CP effect over a binding the shader
    /// writes was refused when the binding was located.
    fn adopt_old_contents(&self, writes: &[RecordedWrite], cp_pending: Option<&dyn Fn(u64, u64) -> bool>) {
        // The spine's pending CP effects (a label booked and not yet written) are the caller's to ask: `LiveShared` holds no spine.
        // Without the check adoption stays off, so a label can never become host bytes here.
        let Some(cp_pending) = cp_pending else { return };
        let mut wanted = Vec::new();
        for (index, write) in writes.iter().enumerate().filter(|(_, write)| byte_store(write) && old_bytes_wanted(write)) {
            let bytes = write.store().region.bytes;
            let end = bytes.base.saturating_add(bytes.len);
            // Another store of this publication over the same bytes comes first or after: its version is not in the history yet, so
            // the old bytes are not the CPU's to take. The publication refuses as it did.
            let shared = writes.iter().enumerate().any(|(other, w)| {
                let theirs = w.store().region.bytes;
                other != index && theirs.base < end && bytes.base < theirs.base.saturating_add(theirs.len)
            });
            if shared || self.arena_speaks_for(bytes, write.declaration().op.batch) || cp_pending(bytes.base, end) {
                continue;
            }
            wanted.push(write);
        }
        if wanted.is_empty() {
            return;
        }
        let _ = self.live_history(&mut |history| {
            for write in &wanted {
                let declaration = write.declaration();
                let region = write.store().region;
                let Ok(run) = write.backing().clip(region.bytes) else { continue };
                let access = Access::Gpu { op: declaration.op, usage: declaration.usage };
                adopt_host_bytes(history, access, region, &[run], None, &in_place);
            }
            Ok(())
        });
    }

    fn publication_aliases(
        images: &super::StoredImages, gaps: &mut Vec<Region>,
        visit: &mut dyn FnMut(&dyn AliasInvalidation) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        match images {
            super::StoredImages::Native(native) => native.with_publication_alias_plan(gaps, |plan| visit(plan)),
            super::StoredImages::Custom(custom) => custom.with_aliases(visit),
        }
    }

    /// The publisher's own GPU batch is excluded. Other GPU writers and pending CP words still speak for the bytes.
    fn arena_speaks_for(&self, bytes: GuestRange, own: Batch) -> bool {
        self.arena.has_pending_other_than(bytes, own)
    }

    /// `publish_claims` for a caller that holds no spine to ask about pending CP effects: a store's old bytes are never taken as the
    /// CPU's (`adopt_old_contents`), so a publication that needs them refuses as before.
    pub(crate) fn publish_claims(
        &self,
        writes: &mut Vec<RecordedWrite>,
        validation: Option<&dyn LookupValidation>,
        ids: &mut Vec<VersionId>,
    ) -> Result<Operation, &'static str> {
        self.publish_claims_with(writes, validation, ids, None)
    }

    /// `cp_pending(start, end)`: a CPU effect of any queue (a label, a stamp, a deferred word) is still to be written over the bytes
    /// and this publication is not ordered after it. A recorder passes `Spine::gpu_read_hits_cp_effect` for its slot.
    pub(crate) fn publish_claims_with(
        &self,
        writes: &mut Vec<RecordedWrite>,
        validation: Option<&dyn LookupValidation>,
        ids: &mut Vec<VersionId>,
        cp_pending: Option<&dyn Fn(u64, u64) -> bool>,
    ) -> Result<Operation, &'static str> {
        let first_id = ids.len();
        let count = writes.len();
        self.keep_whole_overwrites_fresh(writes);
        self.adopt_old_contents(writes, cp_pending);
        let mut replacements = super::write_claims::OutputList::default();
        if self.words.has_notes() {
            for fresh in writes.iter().filter_map(|write| write.replacement) {
                replacements.push_piece(fresh)?;
            }
        }
        let checked = match super::write_claims::publication_operation(writes) {
            Ok(op) => {
                // All dynamic pieces have the same ticket. Fetch the positive
                // result once, even for a dispatch with many output pieces.
                let result = writes[0].lookup().map(|ticket| {
                    validation.ok_or("gpu_lookup_validation_unavailable")?.result(ticket)
                }).transpose();
                match result {
                    Ok(result) => VerifiedWrites::check(writes, |_| result.ok_or("lookup_pending")).map(|writes| (op, writes)),
                    Err(why) => Err(why),
                }
            }
            Err(why) => Err(why),
        };
        let error = match checked {
            Ok((op, verified)) => {
                let result = (|| {
                    let providers = self.arena.resource_providers()?;
                    let order = providers.order()?;
                    order.phase(op.batch).map_err(|stop| stop.0)?;
                    let mut cuts = Vec::new();
                    let mut gaps = Vec::new();
                    let mut edges = Vec::new();
                    let mut images = self.lock_images();
                    if self.maps_waiting() { return Err("resource_maps_pending"); }
                    Self::publication_aliases(&images.0, &mut gaps, &mut |aliases| {
                        for write in verified.pieces() {
                            let first = cuts.len();
                            aliases.cuts(write.store().region, &[write.backing()], &mut cuts)?;
                            aliases.cut_producers(&cuts[first..], &mut |writer| {
                                let edge = (writer, write.declaration().usage);
                                if !edges.contains(&edge) {
                                    edges.push(edge);
                                }
                                Ok(())
                            })?;
                        }
                        Ok(())
                    })?;

                    // Native cuts without producer edges can stay in the same
                    // history transaction. If we unlock to order an edge, even
                    // an empty first lookup needs rechecking against insertions.
                    let rediscover = !edges.is_empty() || matches!(&images.0, super::StoredImages::Custom(_));
                    if rediscover {
                        drop(images);
                        for (writer, usage) in edges {
                            if order.dependency(writer, Access::Gpu { op, usage }).map_err(|stop| stop.0)? != Dependency::Ready {
                                return Err("resource_cut_dependency_pending");
                            }
                        }
                        images = self.lock_images();
                        if self.maps_waiting() { return Err("resource_maps_pending"); }
                    }

                    let generation = providers.cpu.generation();
                    let revalidate = |write: &RecordedWrite| {
                        let region = write.store().region;
                        let backing = write.backing();
                        if backing.mapping() != generation {
                            return Err(map_changed("publish_backing", region.bytes));
                        }
                        super::super::cpu_writes::revalidate_cpu_clip(
                            &*providers.cpu, WriteCursor { run: backing }, region.bytes,
                        )
                    };
                    if rediscover {
                        let mut current = Vec::new();
                        gaps.clear();
                        Self::publication_aliases(&images.0, &mut gaps, &mut |aliases| {
                            for write in verified.pieces() {
                                revalidate(write)?;
                                aliases.cuts(write.store().region, &[write.backing()], &mut current)?;
                            }
                            Ok(())
                        })?;
                        if current != cuts {
                            return Err("resource_version_changed");
                        }
                    } else {
                        for write in verified.pieces() {
                            revalidate(write)?;
                        }
                    }
                    let first_bytes = verified.pieces().first().map_or(
                        GuestRange { base: 0, len: 0 }, |write| write.store().region.bytes);
                    let check_mapping = || {
                        if self.maps_waiting() || providers.cpu.generation() != generation {
                            return Err(map_changed("publish_history", first_bytes));
                        }
                        Ok(())
                    };
                    if let super::StoredImages::Native(native) = &mut images.0 {
                        native.publish_recorded_images(op, verified, &cuts, ids, check_mapping)?;
                    } else {
                        let mut verified = Some(verified);
                        images.0.with_history(&mut |history| {
                            check_mapping()?;
                            history.publish(verified.take().ok_or("publication_reentered")?, &cuts, ids)
                        })?;
                    }
                    drop(images);
                    super::super::images::publish_cut_gaps(op, gaps);
                    Ok(())
                })();
                match result {
                    Ok(())
                        if writes.is_empty() && ids.len().checked_sub(first_id) == Some(count) =>
                    {
                        self.refresh_destinations(|at| {
                            at.queue == op.at.queue && at.seq < op.at.seq && at.submit <= op.at.submit
                        });
                        self.words.replace_recorded(replacements.iter().copied(), || {
                            crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire)
                        });
                        return Ok(op);
                    }
                    Ok(()) => "publication_incomplete",
                    Err(why) => why,
                }
            }
            Err(why) => why,
        };
        // Dynamic reservations installed protection at issue. Polling for a
        // result must not add another blocker on every pending read.
        if !writes.is_empty() && writes.iter().all(|write| write.lookup().is_some()) {
            return Err(error);
        }
        self.live_history(&mut |history| {
            for write in writes.iter().filter(|write| write.lookup().is_none()) {
                let intent = write.declaration();
                history.block(Blocker::Skipped {
                    at: intent.op.at,
                    region: intent.reach,
                    backing: write.backing().clip(intent.reach.bytes).ok(),
                    why: error,
                })?;
            }
            Ok(())
        })?;
        Err(error)
    }
}

#[cfg(test)]
pub(in crate::gpu::native_frame) fn fixture_destination_proof() {
    use super::super::{
        compute::At,
        issue::seam::RangeMark,
        resource::{Descriptor, Storage},
    };
    use crate::mem::{BackingRun, DirectBacking};
    use rdna::analysis::{ResKind, Resource as ShaderResource};

    let mark = RangeMark {
        touched: 1,
        image: 1,
        cp: 1,
        map: 5,
        copies: 1,
    };
    let at = At {
        queue: 4,
        submit: 2,
        packet: 0x80,
        seq: 3,
    };
    let shader = ShaderResource {
        kind: ResKind::Global,
        dwords: Vec::new(),
        written: true,
        read: false,
        formatted: false,
        atomic: false,
        table: None,
        extent: None,
        proven_extent: Some(4),
        proven_index: 0,
        proven_voffset: 0,
        proven_soffset: 0,
        scalar: false,
    };
    let write = UnresolvedDestination {
        at,
        output: 1,
        descriptor: Some(Descriptor {
            program: 1,
            binding: 1,
            source: Arc::new(shader),
            words: Some(GuestRange {
                base: 0x1000,
                len: 8,
            }),
            captured: Arc::from([]),
            generation: 2,
            mark,
        }),
        reach: Destination::Unbounded,
        inputs: Arc::from([]),
        why: "unknown_writer",
    };
    let direct = |guest, physical| Backing {
        allocation: 3,
        mark,
        watch: 5,
        storage: Storage::Direct(BackingRun {
            guest,
            backing: DirectBacking {
                physical,
                len: 4,
                lifetime: 2,
                exposure: 1,
            },
            writer_protected: true,
        }),
    };
    let bytes = GuestRange {
        base: 0x2000,
        len: 4,
    };
    let store = direct(bytes.base, 0x4000);
    let alias = direct(0x3000, 0x4000);
    let disjoint = direct(0x5000, 0x6000);
    let resolved = |aliases: Arc<[Backing]>| Destination::Allocation {
        bounds: bytes,
        runs: Arc::from([store]),
        aliases,
    };
    assert_eq!(
        validate_resolution(&write, &resolved(Arc::from([alias])), 5),
        Ok(())
    );
    assert!(store.overlaps(alias).unwrap());
    assert!(!store.overlaps(disjoint).unwrap());
    assert_eq!(
        validate_resolution(&write, &resolved(Arc::from([disjoint])), 5),
        Err("resource_alias_unproven")
    );
    assert_eq!(
        validate_resolution(&write, &resolved(Arc::from([alias])), 6),
        Err("resource_stale_descriptor")
    );
    assert_eq!(
        validate_resolution(&write, &Destination::Unbounded, 5),
        Err("resource_destination_unbounded")
    );

    // The lane fixture supplies the same evidence shapes A exposes.
    // The production read decision must propagate possible destinations
    // and require a real byte version in both consumers.
    use super::super::resource::ResourceVersion;
    use ash::vk::{self, Handle};
    let access = |resource, backing| Region {
        resource,
        bytes: super::write_claims::backing_bytes(backing),
        rect: None,
        z: None,
        samples: None,
    };
    for resource in [
        Resource::Host,
        Resource::Buffer(BufRef {
            buffer: vk::Buffer::from_raw(1),
            offset: 0,
            len: 4,
        }),
    ] {
        let allow = access(resource, disjoint);
        let version = ResourceVersion {
            id: VersionId(1),
            region: allow,
            backing: disjoint,
            producer: Producer::Host { event: 1 },
            content: Content::Plain,
            origin: None,
        };
        let narrowed = Blocker::Possible(UnresolvedDestination {
            reach: resolved(Arc::from([alias])),
            ..write.clone()
        });
        let unresolved = Blocker::Possible(write.clone());
        assert!(read_piece(true, allow, Evidence::Version(&version), &[disjoint], true, false).is_ok());
        let overlap = access(resource, alias);
        assert_eq!(
            read_piece(true, overlap, Evidence::Blocked(&narrowed), &[alias], true, false).err().map(|e| e.why),
            Some("unknown_writer")
        );
        assert_eq!(
            read_piece(true, allow, Evidence::Blocked(&unresolved), &[disjoint], true, false).err().map(|e| e.why),
            Some("unknown_writer")
        );
        assert_eq!(
            read_piece(
                true,
                allow,
                Evidence::Missing("resource_missing_contents"),
                &[disjoint],
                true,
                false,
            )
            .err()
            .map(|e| e.why),
            Some("resource_missing_contents")
        );
    }
}

#[cfg(test)]
mod blocked_read_tests {
    use super::super::super::{
        compute::At,
        issue::seam::RangeMark,
        resource::{Batch, Descriptor, Storage, Timeline},
    };
    use super::*;
    use crate::mem::{BackingRun, DirectBacking};

    const MARK: RangeMark = RangeMark { touched: 1, image: 1, cp: 1, map: 5, copies: 1 };

    fn at(queue: u32, seq: u64) -> At {
        At { queue, submit: 1, packet: 0x1000 + seq, seq }
    }

    fn operation(at: At) -> Operation {
        Operation { at, batch: Batch { timeline: Timeline::Queue(0), value: 1 }, recording: 1, ordinal: 0 }
    }

    fn backing(guest: u64) -> Backing {
        Backing {
            allocation: 3,
            mark: MARK,
            watch: 5,
            storage: Storage::Direct(BackingRun {
                guest,
                backing: DirectBacking { physical: guest + 0x10_0000, len: 16, lifetime: 2, exposure: 1 },
                writer_protected: true,
            }),
        }
    }

    fn host(base: u64) -> Region {
        Region { resource: Resource::Host, bytes: GuestRange { base, len: 4 }, rect: None, z: None, samples: None }
    }

    fn skipped(writer: At, region: Region, run: Backing, why: &'static str) -> Blocker {
        Blocker::Skipped { at: writer, region, backing: run.clip(region.bytes).ok(), why }
    }

    fn possible(writer: At) -> Blocker {
        Blocker::Possible(UnresolvedDestination {
            at: writer,
            output: 1,
            descriptor: None::<Descriptor>,
            reach: Destination::Unbounded,
            inputs: Arc::from([]),
            why: "unknown_writer",
        })
    }

    #[test]
    fn a_blocked_gpu_read_is_the_readers_refusal_and_names_the_blocking_writer() {
        let region = host(0x2000);
        let run = backing(0x2000);
        let writer = at(32, 7);
        let skipped_writer = skipped(writer, region, run, "image_unresolved");
        let unrun = |blocker: &Blocker, named| read_piece(true, region, Evidence::Blocked(blocker), &[run], false, named).err();
        // A GPU read of bytes: the reader's name, the writer's command. The writer's own verdict is not the reader's.
        assert_eq!(unrun(&skipped_writer, true), Some(Unread { why: "unrun_writer_read", blocker: Some(writer) }));
        assert_eq!(unrun(&possible(writer), true), Some(Unread { why: "unrun_writer_read", blocker: Some(writer) }));
        // A GPU read no reader names keeps the writer's verdict as its refusal, and still names the writer it is blocked by.
        assert_eq!(unrun(&skipped_writer, false), Some(Unread { why: "image_unresolved", blocker: Some(writer) }));
        assert_eq!(unrun(&possible(writer), false), Some(Unread { why: "unknown_writer", blocker: Some(writer) }));
        // A CPU read keeps the writer's verdict and names nobody.
        let cpu = |blocker: &Blocker| read_piece(true, region, Evidence::Blocked(blocker), &[run], true, false).err();
        assert_eq!(cpu(&skipped_writer), Some(Unread { why: "image_unresolved", blocker: None }));
        assert_eq!(cpu(&possible(writer)), Some(Unread { why: "unknown_writer", blocker: None }));
        // No blocker and no version: the read is still before any write.
        let before = read_piece(true, region, Evidence::Missing("read_before_write"), &[run], false, true).err();
        assert_eq!(before, Some(Unread { why: "read_before_write", blocker: None }));
    }

    #[test]
    fn the_blocked_reader_is_noted_for_the_census_and_other_reads_are_not() {
        let blocked = host(0x2000);
        let (writer, reader) = (at(32, 7), at(32, 9));
        let run = backing(0x2000);
        let gpu = Access::Gpu { op: operation(reader), usage: Use::Read };
        let cpu = Access::CpuRead { slot: None };
        let blocker = skipped(writer, blocked, run, "image_unresolved");
        let noted = || super::super::refusal_census::take_noted_blocked_read();
        let _ = noted();

        // The walk of a GPU read stops at the blocked clip: its own refusal, then the note names the writer.
        let unread = read_piece(true, blocked, Evidence::Blocked(&blocker), &[run], false, true).err().expect("blocked");
        assert_eq!(unread.why, "unrun_writer_read");
        note_blocked(gpu, blocked, unread.blocker);
        assert_eq!(noted(), Some(((32, 9, 0x1009), 0x2000, (32, 7, 0x1007))));
        // The CPU read of the same bytes stops with the writer's own verdict, as before, and notes nobody.
        let unread = read_piece(true, blocked, Evidence::Blocked(&blocker), &[run], true, false).err().expect("blocked");
        assert_eq!(unread, Unread { why: "image_unresolved", blocker: None });
        note_blocked(cpu, blocked, unread.blocker);
        assert_eq!(noted(), None);
        // A GPU read no reader names (an image's, say) keeps the writer's name and notes the writer as well.
        let unread = read_piece(true, blocked, Evidence::Blocked(&blocker), &[run], false, false).err().expect("blocked");
        assert_eq!(unread.why, "image_unresolved");
        note_blocked(gpu, blocked, unread.blocker);
        assert_eq!(noted(), Some(((32, 9, 0x1009), 0x2000, (32, 7, 0x1007))));
        // A read no writer blocks and no version covers: read_before_write for both, and no note.
        for access in [gpu, cpu] {
            let before = read_piece(true, host(0x2100), Evidence::Missing("read_before_write"), &[run], false, true).err().expect("before");
            assert_eq!(before.why, "read_before_write");
            note_blocked(access, host(0x2100), before.blocker);
            assert_eq!(noted(), None);
        }
    }

    /// N21-VB (G487): a GPU read of an image that an unrun writer blocks is the reader's own `read_before_write`, whatever the writer's
    /// verdict is (a refused writer's, or an unbounded blocker's), and it still names the writer for the census. The writer's verdict
    /// stays on the writer.
    #[test]
    fn a_blocked_gpu_read_of_an_image_is_the_readers_read_before_write_and_names_the_blocking_writer() {
        let region = host(0x2000);
        let run = backing(0x2000);
        let writer = at(32, 7);
        let image = |blocker: &Blocker, named| read_piece(false, region, Evidence::Blocked(blocker), &[run], false, named).err();
        for (blocker, verdict) in [
            (skipped(writer, region, run, "image_unresolved"), "image_unresolved"),
            (skipped(writer, region, run, "stage_prepare_failed"), "stage_prepare_failed"),
            (possible(writer), "unknown_writer"),
        ] {
            // The carry call: the reader's own name, the writer as the blocker.
            assert_eq!(image(&blocker, true), Some(Unread { why: "read_before_write", blocker: Some(writer) }), "{verdict}");
            // Must change nothing: a call that is not a carry call keeps the writer's name and still names the writer.
            assert_eq!(image(&blocker, false), Some(Unread { why: verdict, blocker: Some(writer) }), "{verdict}");
            // A CPU read keeps the writer's verdict and names nobody.
            let cpu = read_piece(false, region, Evidence::Blocked(&blocker), &[run], true, false).err();
            assert_eq!(cpu, Some(Unread { why: verdict, blocker: None }), "{verdict}");
        }
        // Must change nothing: an image no writer blocks and no version covers is still the read before any write, and a version is a piece.
        let before = read_piece(false, region, Evidence::Missing("read_before_write"), &[run], false, true).err();
        assert_eq!(before, Some(Unread { why: "read_before_write", blocker: None }));
    }

    /// N21-VB: which reads are carry calls that take their own name under a blocker. A shader read of bytes or an image, and the colour
    /// load of an image, are. An indirect or transfer read, a write, and a CPU read or write are not and keep the writer's name.
    #[test]
    fn only_a_gpu_shader_read_or_an_image_colour_load_takes_its_own_name_under_a_blocker() {
        let gpu = |usage| Access::Gpu { op: operation(at(32, 9)), usage };
        for is_bytes in [true, false] {
            assert!(reader_named(gpu(Use::Read), is_bytes), "a shader read, bytes={is_bytes}");
            for usage in [Use::Write, Use::Indirect, Use::TransferSrc, Use::TransferDst, Use::Depth { write: false }] {
                assert!(!reader_named(gpu(usage), is_bytes), "{usage:?} bytes={is_bytes} keeps the writer's name");
            }
            assert!(!reader_named(Access::CpuRead { slot: None }, is_bytes));
            assert!(!reader_named(Access::CpuWrite { slot: None }, is_bytes));
        }
        assert!(reader_named(gpu(Use::Color), false), "the colour load of an image");
        assert!(!reader_named(gpu(Use::Color), true), "no colour load of bytes exists: it keeps the writer's name");
    }
}

#[cfg(test)]
mod owned_run_line_tests {
    use super::super::super::{issue::seam::RangeMark, resource::Storage};
    use super::*;
    use crate::mem::{BackingRun, DirectBacking};

    fn run(owned: bool) -> Backing {
        let mark = RangeMark { touched: 1, image: 1, cp: 1, map: 5, copies: 1 };
        let storage = if owned {
            Storage::Owned { bytes: GuestRange { base: 0x1000, len: 16 }, offset: 0, lifetime: 2 }
        } else {
            Storage::Direct(BackingRun {
                guest: 0x1000,
                backing: DirectBacking { physical: 0x10_1000, len: 16, lifetime: 2, exposure: 1 },
                writer_protected: true,
            })
        };
        Backing { allocation: 3, mark, watch: 5, storage }
    }

    fn gpu(usage: Use) -> Access {
        use super::super::super::resource::{Batch, Timeline};
        let at = At { queue: 32, submit: 1, packet: 0x1000, seq: 90 };
        Access::Gpu { op: Operation { at, batch: Batch { timeline: Timeline::Queue(0), value: 1 }, recording: 1, ordinal: 0 }, usage }
    }

    fn bytes(resource: Resource) -> Region {
        Region { resource, bytes: GuestRange { base: 0x1000, len: 4 }, rect: None, z: None, samples: None }
    }

    /// gfx #90's shape: a GPU read of bytes nothing wrote, over a run that is not the game's own memory, is the one case the line names. Every
    /// read memory can answer (all Direct), every CPU read and every write is not.
    #[test]
    fn the_unanswered_host_read_names_the_storage_kind_of_a_run_that_is_not_in_place() {
        let host = bytes(Resource::Host);
        assert_eq!(not_in_place(gpu(Use::Read), host, &[run(true)]), Some("owned"));
        assert_eq!(not_in_place(gpu(Use::Indirect), host, &[run(true), run(true)]), Some("owned"));
        assert_eq!(not_in_place(gpu(Use::TransferSrc), host, &[run(false), run(true)]), Some("direct_and_owned"));
        // Must change nothing: a read memory answers, a CPU read, a write and an empty run list name no storage.
        assert_eq!(not_in_place(gpu(Use::Read), host, &[run(false)]), None);
        assert!(host_read(gpu(Use::Read), host, &[run(false)]));
        assert!(!host_read(gpu(Use::Read), host, &[run(true)]));
        assert_eq!(not_in_place(Access::CpuRead { slot: None }, host, &[run(true)]), None);
        assert_eq!(not_in_place(gpu(Use::Write), host, &[run(true)]), None);
        assert_eq!(not_in_place(gpu(Use::Read), host, &[]), None);
        // The line itself runs and changes no answer (a capped log line).
        note_no_host_answer(gpu(Use::Read), host, &[run(true)], "read_before_write");
        assert_eq!(alias_unproven("narrow", At { queue: 48, submit: 1, packet: 0x1000, seq: 17 }, &[run(true)], host.bytes), "resource_alias_unproven");
    }
}

#[cfg(test)]
mod h1_host_bytes_tests {
    use super::super::super::{
        compute::{At, ComputeId, ComputeStore, CsProgram},
        effects::Host,
        images::NativeImages,
        issue::seam::{GraphicsKey, GraphicsProgram, RangeMark, ShaderStore, Span, Surface},
        resource::{
            Batch, CpuChange, ImageId, Invalidation, MappingGeneration, Store, Timeline, WriteDeclaration,
        },
        submit::Stop,
    };
    use super::super::{Progress, StoredImages, Windows};
    use super::*;
    use crate::mem::{BackingRun, DirectBacking};
    use ash::vk::{self, Handle};

    const NO_CAPTURE: &str = "fixture_has_no_capture";
    const UNPROVEN: &str = "publication_previous_contents_unproven";
    /// What the made-up stores and queues answer.
    const STUB: &str = "stub_unavailable";
    const MARK: RangeMark = RangeMark { touched: 1, image: 1, cp: 1, map: 5, copies: 1 };

    /// A CPU write history: each recorded write numbers the write watch, and a cursor taken before it sees it as a change.
    struct Cpu {
        stamp: AtomicU64,
        writes: parking_lot::Mutex<Vec<(u64, GuestRange)>>,
        /// The run a capture hands out (with the watch at the time of the capture). None: a capture fails, as it did.
        template: parking_lot::Mutex<Option<Backing>>,
    }

    impl Cpu {
        fn now(&self) -> u64 {
            self.stamp.load(Ordering::SeqCst)
        }

        fn write(&self, bytes: GuestRange) {
            let stamp = self.stamp.fetch_add(1, Ordering::SeqCst) + 1;
            self.writes.lock().push((stamp, bytes));
        }
    }

    impl CpuWriteHistory for Cpu {
        fn generation(&self) -> MappingGeneration {
            MappingGeneration(MARK.map)
        }

        fn capture(&self, _: GuestRange) -> Result<WriteCursor, &'static str> {
            let run = self.template.lock().ok_or(NO_CAPTURE)?;
            Ok(WriteCursor { run: Backing { watch: self.now(), ..run } })
        }

        fn record(&mut self, _: CpuChange) -> Result<(), &'static str> {
            Ok(())
        }

        fn since(
            &self,
            mut cursor: WriteCursor,
            visit: &mut dyn FnMut(CpuChange) -> Result<(), &'static str>,
        ) -> Result<WriteCursor, &'static str> {
            let held = cursor.run.guest_range();
            for &(stamp, bytes) in self.writes.lock().iter() {
                if stamp > cursor.run.watch && bytes.base < held.base + held.len && held.base < bytes.base + bytes.len {
                    visit(CpuChange::PossiblyWritten(cursor.run))?;
                }
            }
            cursor.run.watch = self.now();
            Ok(cursor)
        }
    }

    fn rig() -> (NativeImages, Arc<Cpu>) {
        let cpu = Arc::new(Cpu {
            stamp: AtomicU64::new(0), writes: parking_lot::Mutex::new(Vec::new()), template: parking_lot::Mutex::new(None),
        });
        let mut images = NativeImages::new();
        images.bind_resource_cpu_history(cpu.clone());
        (images, cpu)
    }

    fn range(base: u64, len: u64) -> GuestRange {
        GuestRange { base, len }
    }

    /// The game's own memory at `base`, captured when the write watch stood at `watch`.
    fn direct(base: u64, len: u64, watch: u64) -> Backing {
        Backing {
            allocation: 3,
            mark: MARK,
            watch,
            storage: Storage::Direct(BackingRun {
                guest: base,
                backing: DirectBacking { physical: base + 0x10_0000, len, lifetime: 2, exposure: 1 },
                writer_protected: true,
            }),
        }
    }

    fn buffer(bytes: GuestRange) -> Region {
        let resource = Resource::Buffer(BufRef { buffer: vk::Buffer::from_raw(1), offset: 0, len: bytes.len });
        Region { resource, bytes, rect: None, z: None, samples: None }
    }

    fn operation(seq: u64, batch: u64) -> Operation {
        Operation {
            at: At { queue: 0, submit: 1, packet: 0x1000 + seq, seq },
            batch: Batch { timeline: Timeline::Queue(0), value: batch },
            recording: 1,
            ordinal: 0,
        }
    }

    fn reader() -> Access {
        Access::Gpu { op: operation(9, 9), usage: Use::Read }
    }

    fn gpu_write(writer: Operation, region: Region, run: Backing, overwrite: Coverage) -> RecordedWrite {
        let declaration = WriteDeclaration { op: writer, output: 0, usage: Use::Write, reach: region, load: Coverage::None, overwrite };
        RecordedWrite::fixture(declaration, run, Store { region, overwrite, content: Content::Plain, origin: None })
    }

    fn publish(history: &mut dyn ResourceHistory, write: RecordedWrite, cuts: &[Invalidation]) -> Result<Vec<VersionId>, &'static str> {
        let mut writes = vec![write];
        let mut ids = Vec::new();
        history.publish(VerifiedWrites::check(&mut writes, |_| unreachable!())?, cuts, &mut ids)?;
        Ok(ids)
    }

    /// What the history answers for each cell of a read: "host", "gpu", "blocked" or the refusal.
    fn answers(history: &dyn ResourceHistory, request: Region, runs: &[Backing]) -> Vec<String> {
        answers_as(history, reader(), request, runs)
    }

    fn answers_as(history: &dyn ResourceHistory, access: Access, request: Region, runs: &[Backing]) -> Vec<String> {
        let mut found = Vec::new();
        history.inspect(request, runs, access, &mut |_, evidence| {
            found.push(match evidence {
                Evidence::Version(version) => match version.producer {
                    Producer::Host { .. } => "host".to_string(),
                    Producer::Gpu { .. } => "gpu".to_string(),
                },
                Evidence::Missing(why) => why.to_string(),
                Evidence::Blocked(_) => "blocked".to_string(),
            });
            Ok(())
        }).unwrap();
        found
    }

    fn adopt(history: &mut dyn ResourceHistory, request: Region, runs: &[Backing], replaces: bool) -> usize {
        adopt_host_bytes(history, reader(), request, runs, None, &|_| replaces).len()
    }

    #[test]
    fn n23kc3_gpu_read_orders_the_resident_pieces_of_a_gapped_buffer() {
        let (mut images, cpu) = rig();
        let history = images.resource_history();
        let whole = range(0x8000, 0x50);
        let a = direct(0x8010, 16, cpu.now());
        let b = direct(0x8030, 16, cpu.now());
        let runs = [a, b];
        let mut request = buffer(whole);
        let Resource::Buffer(ref mut buf) = request.resource else { unreachable!() };
        buf.offset = 0x200;
        let host = Region { resource: Resource::Host, ..request };
        for run in runs {
            assert_eq!(adopt(history, Region { bytes: run.guest_range(), ..host }, &[run], false), 1);
        }

        let before = super::super::super::images::sparse::host::arena_gap_carried();
        let mut visited = Vec::new();
        let dependency = Batch { timeline: Timeline::Queue(1), value: 3 };
        assert_eq!(check_gpu_read_over_holes(request, &runs, |part, run| {
            let Resource::Buffer(buf) = part.resource else { unreachable!() };
            visited.push((part.bytes, buf.offset, buf.len));
            let proof = inspect(&*history, reader(), part, std::slice::from_ref(run))?;
            assert_eq!(proof.iter().next().unwrap().region, part);
            if part.bytes.base == a.guest_range().base {
                Err("cpu_write_clip_changed")
            } else {
                Ok(Dependency::Wait(dependency))
            }
        }), Ok(Dependency::Wait(dependency)), "one missing proof does not hide another piece's edge");
        assert_eq!(visited, [(a.guest_range(), 0x210, 16), (b.guest_range(), 0x230, 16)]);
        assert!(super::super::super::images::sparse::host::arena_gap_carried() >= before + 3);

        let metadata = Region { resource: Resource::Metadata(BufRef { buffer: vk::Buffer::from_raw(3),
            offset: 0x200, len: whole.len }), ..request };
        assert_eq!(check_gpu_read_over_holes(metadata, &[b], |part, _| {
            let Resource::Metadata(buf) = part.resource else { unreachable!() };
            assert_eq!((buf.offset, buf.len), (0x230, 16));
            Ok(Dependency::Ready)
        }), Ok(Dependency::Ready));
        assert_eq!(check_gpu_read_over_holes(request, &[], |_, _| unreachable!()), Ok(Dependency::Ready));

        let covered = [direct(whole.base, whole.len, cpu.now())];
        assert_eq!(check_gpu_read_over_holes(request, &covered, |_, _| unreachable!()), Err(MISSING_BACKING),
            "a failure after whole-range coverage keeps its original answer");
        let invalid = [
            [b, a],
            [a, Backing { allocation: 0, ..b }],
            [a, Backing { mark: RangeMark { map: MARK.map + 1, ..MARK }, ..b }],
            [a, direct(0x8050, 16, cpu.now())],
        ];
        for runs in invalid {
            assert_eq!(check_gpu_read_over_holes(request, &runs, |_, _| unreachable!()), Err(MISSING_BACKING));
        }
        let overflow = Region { resource: Resource::Buffer(BufRef { buffer: vk::Buffer::from_raw(1),
            offset: u64::MAX - 16, len: whole.len }), ..request };
        assert_eq!(check_gpu_read_over_holes(overflow, &[b], |_, _| unreachable!()), Err(PHYSICAL_OVERFLOW));
        let short = Region { resource: Resource::Buffer(BufRef { buffer: vk::Buffer::from_raw(1),
            offset: 0, len: 1 }), ..request };
        assert_eq!(check_gpu_read_over_holes(short, &[b], |_, _| unreachable!()), Err(MISSING_BACKING));
    }

    #[test]
    fn n23kc3_only_gpu_input_uses_take_gapped_visibility() {
        let op = operation(1, 1);
        for usage in [Use::Read, Use::Indirect, Use::TransferSrc, Use::Color,
            Use::Depth { write: false }, Use::Depth { write: true },
            Use::DepthSplit { depth_writes: false }, Use::DepthSplit { depth_writes: true }] {
            assert!(carries_gpu_read(Access::Gpu { op, usage }));
        }
        for usage in [Use::Write, Use::TransferDst] {
            assert!(!carries_gpu_read(Access::Gpu { op, usage }));
        }
        assert!(!carries_gpu_read(Access::CpuRead { slot: None }));
        assert!(!carries_gpu_read(Access::CpuWrite { slot: Some(0) }));
    }

    /// N22-KC2 (was `arena_gap` in `cpu_runs`): a CPU read of a range with bytes no mapping holds is judged over the runs that exist. The hole is found as
    /// the first range no run covers, in the middle, at the start, at the end, and over the whole range; every other fault of the runs is still the refusal
    /// (`why`). Must change nothing: a range the runs cover has no hole, and the pieces of a covered read are the whole-range answer.
    #[test]
    fn n22kc2_a_cpu_read_over_a_hole_is_judged_over_the_runs_that_exist() {
        const WHY: &str = "stub_unavailable";
        let (mut images, cpu) = rig();
        let history = images.resource_history();
        let (a, b) = (direct(0x8000, 16, cpu.now()), direct(0x8020, 16, cpu.now()));
        let whole = range(0x8000, 0x30);
        assert_eq!(cpu_hole(whole, &[a, b], WHY), Ok(Some(range(0x8010, 16))), "between the runs");
        assert_eq!(cpu_hole(whole, &[b], WHY), Ok(Some(range(0x8000, 0x20))), "before the first run");
        assert_eq!(cpu_hole(whole, &[a], WHY), Ok(Some(range(0x8010, 0x20))), "after the last run");
        assert_eq!(cpu_hole(whole, &[], WHY), Ok(Some(whole)), "no run at all");
        // Must change nothing: covered ranges have no hole, and a fault of the runs is the refusal the caller had.
        let covered = [direct(0x8000, 0x20, cpu.now()), direct(0x8020, 0x10, cpu.now())];
        assert_eq!(cpu_hole(whole, &covered, WHY), Ok(None));
        assert_eq!(cpu_hole(whole, &[b, a], WHY), Err(WHY), "out of order");
        let moved = Backing { mark: RangeMark { map: MARK.map + 1, ..MARK }, ..b };
        assert_eq!(cpu_hole(whole, &[a, moved], WHY), Err(WHY), "a run of another map");
        let unowned = Backing { allocation: 0, ..b };
        assert_eq!(cpu_hole(whole, &[a, unowned], WHY), Err(WHY), "a run with no allocation");
        // The history is asked over each run that exists; the whole range is not covered, as before.
        let host = Region { resource: Resource::Host, bytes: whole, rect: None, z: None, samples: None };
        let part = |run: Backing| Region { bytes: run.guest_range(), ..host };
        for run in [a, b] {
            assert_eq!(adopt(history, part(run), &[run], false), 1);
        }
        assert_eq!(inspect(&*history, reader(), host, &[a, b]).err(), Some("resource_missing_backing"));
        let pieces = CpuRuns::Gap(vec![a, b]).inspect(&*history, reader(), host).unwrap();
        assert_eq!(pieces.iter().map(|piece| piece.region.bytes).collect::<Vec<_>>(), [range(0x8000, 16), range(0x8020, 16)]);
        assert!(CpuRuns::Gap(Vec::new()).inspect(&*history, reader(), host).unwrap().is_empty(), "no run: nothing to inspect");
        // A range the runs cover is the whole-range answer, from `Many` and from `One` alike.
        let whole_run = direct(0x8000, 16, cpu.now());
        let one = Region { bytes: whole_run.guest_range(), ..host };
        adopt(history, one, &[whole_run], false);
        let many = CpuRuns::Many(vec![whole_run]).inspect(&*history, reader(), one).unwrap();
        let single = CpuRuns::One(whole_run).inspect(&*history, reader(), one).unwrap();
        assert_eq!((many.iter().count(), single.iter().count()), (1, 1));
    }

    /// CPU-only bytes read by the GPU: the clip nothing wrote becomes a Host version numbered by the read's own capture, once, and the
    /// next read of it needs nothing more. Bytes already written by a GPU command are not touched. Memory the CPU changed later asks
    /// again, and only a newer capture is believed.
    #[test]
    fn h1_a_gpu_read_of_bytes_only_the_cpu_wrote_pins_a_host_version() {
        let (mut images, cpu) = rig();
        let history = images.resource_history();
        let bytes = range(0x8000, 16);
        let (region, run) = (buffer(bytes), direct(0x8000, 16, cpu.now()));
        assert!(host_read(reader(), region, &[run]));
        assert_eq!(answers(&*history, region, &[run]), ["read_before_write"]);
        assert_eq!(host_candidates(&*history, reader(), region, &[run]), Ok(vec![(bytes, run)]));
        assert_eq!(adopt(history, region, &[run], false), 1);
        assert_eq!(answers(&*history, region, &[run]), ["host"]);
        assert_eq!(host_candidates(&*history, reader(), region, &[run]), Ok(vec![]));
        assert_eq!(adopt(history, region, &[run], false), 0);
        // Two clips in one read: the written one stays as it is, the other is adopted.
        let (wide, wide_run) = (buffer(range(0x8000, 32)), direct(0x8000, 32, cpu.now()));
        assert_eq!(answers(&*history, wide, &[wide_run]), ["host", "read_before_write"]);
        assert_eq!(adopt(history, wide, &[wide_run], false), 1);
        assert_eq!(answers(&*history, wide, &[wide_run]), ["host", "host"]);
        // The CPU writes the bytes again: the version is stale for a read that captured after the write ...
        cpu.write(bytes);
        let (stale, newer) = (direct(0x8000, 16, cpu.now() - 1), direct(0x8000, 16, cpu.now()));
        assert_eq!(answers(&*history, region, &[newer]), ["cpu_write_clip_changed"]);
        // ... and a capture from before the write is not believed over it: the same event is only retried, the refusal stays.
        assert_eq!(adopt(history, region, &[stale], false), 1);
        assert_eq!(answers(&*history, region, &[newer]), ["cpu_write_clip_changed"]);
        assert_eq!(adopt(history, region, &[newer], false), 1);
        assert_eq!(answers(&*history, region, &[newer]), ["host"]);
    }

    /// A GPU version that is complete and then changed by the CPU reads as the CPU's bytes when the memory holds what the GPU wrote;
    /// a write still to come, and a write the memory does not hold, keep the refusal.
    #[test]
    fn h1_a_completed_gpu_version_the_cpu_changed_since_reads_as_host() {
        let bytes = range(0x9000, 16);
        let (region, written) = (buffer(bytes), direct(0x9000, 16, 0));
        let writer = operation(1, 1);
        for (phase, held, adopted) in [
            (Phase::Recorded, true, 0),
            (Phase::Submitted, true, 0),
            (Phase::Completed, false, 0),
            (Phase::Completed, true, 1),
        ] {
            let (mut images, cpu) = rig();
            let history = images.resource_history();
            publish(history, gpu_write(writer, region, written, Coverage::Whole), &[]).unwrap();
            assert_eq!(answers(&*history, region, &[written]), ["gpu"]);
            if phase != Phase::Recorded {
                history.progress(writer.batch, phase).unwrap();
            }
            cpu.write(bytes);
            let run = direct(0x9000, 16, cpu.now());
            assert_eq!(answers(&*history, region, &[run]), ["cpu_write_clip_changed"], "{phase:?}");
            assert_eq!(host_candidates(&*history, reader(), region, &[run]).map(|found| found.len()), Ok(1));
            assert_eq!(adopt(history, region, &[run], held), adopted, "{phase:?} held={held}");
            assert_eq!(answers(&*history, region, &[run]), [if adopted == 1 { "host" } else { "cpu_write_clip_changed" }]);
        }
    }

    /// Everything that must keep today's answer: a clip a blocker speaks for (bounded or not), an image's region, an engine-owned run,
    /// a write, a CPU read, a read with a pending effect or a pending GPU write of the arena over it.
    #[test]
    fn h1_nothing_is_adopted_where_something_else_speaks_for_the_bytes() {
        let (mut images, cpu) = rig();
        let history = images.resource_history();
        let (bytes, other) = (range(0xa000, 16), range(0xb000, 16));
        let (region, run) = (buffer(bytes), direct(0xa000, 16, cpu.now()));
        // A refused writer's blocker over the bytes: the read is refused by it, nothing is adopted under it, the rest of memory is free.
        let refused = At { queue: 0, submit: 1, packet: 0x1004, seq: 4 };
        history.block(Blocker::Skipped { at: refused, region, backing: Some(run), why: "dispatch_unproven" }).unwrap();
        assert_eq!(answers(&*history, region, &[run]), ["blocked"]);
        assert_eq!(host_candidates(&*history, reader(), region, &[run]), Ok(vec![]));
        assert_eq!(adopt(history, region, &[run], true), 0);
        assert_eq!(answers(&*history, region, &[run]), ["blocked"]);
        let (free, free_run) = (buffer(other), direct(0xb000, 16, cpu.now()));
        assert_eq!(adopt(history, free, &[free_run], true), 1);
        // An unbounded blocker may have written anything: nothing is adopted anywhere.
        history.block(Blocker::Possible(UnresolvedDestination {
            at: refused, output: 1, descriptor: None, reach: Destination::Unbounded, inputs: Arc::from([]), why: "unknown_writer",
        })).unwrap();
        let (third, third_run) = (buffer(range(0xc000, 16)), direct(0xc000, 16, cpu.now()));
        assert_eq!(host_candidates(&*history, reader(), third, &[third_run]), Ok(vec![]));
        assert_eq!(adopt(history, third, &[third_run], true), 0);

        // The shape of the read: only a GPU read of bytes whose runs are the game's own memory.
        let host = Region { resource: Resource::Host, ..region };
        let surface = Surface {
            base: 0xa000, image: vk::Image::from_raw(1), view: vk::ImageView::from_raw(1), format: vk::Format::R8G8B8A8_UNORM,
            extent: vk::Extent3D { width: 4, height: 4, depth: 1 }, aspect: vk::ImageAspectFlags::COLOR,
            image_aspect: vk::ImageAspectFlags::COLOR,
        };
        let image = Region {
            resource: Resource::Image { id: ImageId { logical: 1, incarnation: 1 }, surface, span: Span { base: 0xa000, lo: 0, hi: 0, first: 0, count: 1 } },
            ..region
        };
        let owned = Backing { storage: Storage::Owned { bytes, offset: 0, lifetime: 1 }, ..run };
        let gpu = |usage| Access::Gpu { op: operation(9, 9), usage };
        assert!(host_read(gpu(Use::Read), region, &[run]));
        assert!(host_read(gpu(Use::Read), host, &[run]));
        assert!(host_read(gpu(Use::Indirect), region, &[run]));
        assert!(host_read(gpu(Use::TransferSrc), region, &[run]));
        assert!(!host_read(gpu(Use::Write), region, &[run]));
        assert!(!host_read(gpu(Use::Color), region, &[run]));
        assert!(!host_read(gpu(Use::TransferDst), region, &[run]));
        assert!(!host_read(Access::CpuRead { slot: None }, region, &[run]));
        assert!(!host_read(gpu(Use::Read), image, &[run]));
        assert!(!host_read(gpu(Use::Read), region, &[owned]));
        assert!(!host_read(gpu(Use::Read), region, &[run, owned]));
        assert!(!host_read(gpu(Use::Read), region, &[]));
        // Only the CPU-answerable refusals are asked about.
        for why in ["read_before_write", "cpu_write_clip_changed", "cpu_write_history_expired"] {
            assert!(host_answerable(why), "{why}");
        }
        for why in ["unrun_writer_read", "resource_writer_after_reader", "cpu_write_mapping_changed", "resource_alias_unproven",
                    "resource_cpu_history_unproven", "resource_unordered_writers", "arena_gap", "resource_missing_backing"] {
            assert!(!host_answerable(why), "{why}");
        }
    }

    /// The two guards, asked with no history lock held: a pending CP effect over the bytes, and a pending GPU write of the arena.
    #[test]
    fn h1_a_pending_effect_or_a_pending_gpu_write_keeps_the_bytes_out_of_the_history() {
        let (label, bytes) = (0x9008, range(0x9000, 16));
        let asked = std::cell::RefCell::new(Vec::new());
        for (pending, written, allowed) in [(false, false, true), (true, false, false), (false, true, false), (true, true, false)] {
            let cp = |start: u64, end: u64| {
                asked.borrow_mut().push((start, end));
                pending && (start..end).contains(&label)
            };
            let gpu = |_: GuestRange| written;
            let gate = HostGate { cp_pending: &cp, gpu_written: &gpu };
            assert_eq!(gate.allows(bytes), allowed, "pending={pending} written={written}");
        }
        assert!(asked.borrow().iter().all(|&range| range == (0x9000, 0x9010)));
        // A label elsewhere does not hold these bytes.
        let elsewhere = |start: u64, end: u64| (start..end).contains(&0xf000);
        assert!(HostGate { cp_pending: &elsewhere, gpu_written: &|_| false }.allows(bytes));
    }

    /// A store of bytes that keeps old ones asks for them: with the CPU's bytes as the old contents the publication stands, and the
    /// bytes it did not write stay the CPU's. A store that replaces every byte asks for nothing, and one that is not a store of the
    /// game's own bytes (an image's, a metadata's, an engine-owned run) is left alone.
    #[test]
    fn h1_a_store_that_keeps_old_bytes_takes_the_cpus_as_its_old_contents() {
        let (mut images, cpu) = rig();
        let history = images.resource_history();
        let bytes = range(0xd000, 16);
        let (region, run) = (buffer(bytes), direct(0xd000, 16, cpu.now()));
        let half = range(0xd000, 8);
        let writer = operation(2, 2);
        let partial = || gpu_write(writer, region, run, Coverage::Bytes(half));
        let whole = gpu_write(writer, region, run, Coverage::Whole);
        assert!(byte_store(&partial()) && old_bytes_wanted(&partial()) && !replaces_whole(&partial()));
        assert!(byte_store(&whole) && !old_bytes_wanted(&whole) && replaces_whole(&whole));
        let declared = |load| {
            let declaration = WriteDeclaration { load, ..*whole.declaration() };
            RecordedWrite::fixture(declaration, run, *whole.store())
        };
        assert!(old_bytes_wanted(&declared(Coverage::Whole)) && !replaces_whole(&declared(Coverage::Whole)));
        assert!(!old_bytes_wanted(&declared(Coverage::None)));
        let unknown = |content| RecordedWrite::fixture(*whole.declaration(), run, Store { content, overwrite: Coverage::None, ..*whole.store() });
        assert!(!old_bytes_wanted(&unknown(Content::Unknown("dispatch_unproven"))));
        assert!(old_bytes_wanted(&unknown(Content::Plain)));
        let owned = RecordedWrite::fixture(*whole.declaration(), Backing { storage: Storage::Owned { bytes, offset: 0, lifetime: 1 }, ..run }, *whole.store());
        assert!(!byte_store(&owned));
        let metadata = Region { resource: Resource::Metadata(BufRef { buffer: vk::Buffer::from_raw(2), offset: 0, len: 16 }), ..region };
        let on_metadata = RecordedWrite::fixture(*whole.declaration(), run, Store { region: metadata, ..*whole.store() });
        assert!(!byte_store(&on_metadata));

        // Without the old bytes the publication refuses.
        let mut ids = Vec::new();
        let mut writes = vec![partial()];
        assert_eq!(
            history.publish(VerifiedWrites::check(&mut writes, |_| unreachable!()).unwrap(), &[], &mut ids),
            Err(UNPROVEN)
        );
        // The CPU's bytes as a Host version are enough, once the publication cuts them as the alias plan does.
        let access = Access::Gpu { op: writer, usage: Use::Write };
        let adopted = adopt_host_bytes(history, access, region, &[run], None, &|_| false);
        assert_eq!(adopted.len(), 1);
        let cut = Invalidation { previous: adopted[0], affected: Region { resource: Resource::Host, ..region }, old: run, new: Some(run) };
        assert_eq!(publish(history, partial(), &[cut]).map(|ids| ids.len()), Ok(1));
        // The store's version covers its whole region (the half it kept is the CPU's bytes it was published over).
        assert_eq!(answers(&*history, region, &[run]), ["gpu"]);
    }

    /// A made-up host, windows, queue order and shader store: the smallest `LiveShared` the publication checks of this file can run on.
    struct NoHost;

    impl Host for NoHost {
        fn valid(&self, _: u64, _: u64) -> bool { true }
        fn mapped(&self, _: u64, _: u64) -> bool { true }
        fn rd32(&self, _: u64) -> u32 { 0 }
        fn rd64(&self, _: u64) -> u64 { 0 }
        fn wr32(&self, _: u64, _: u32) {}
        fn wr64(&self, _: u64, _: u64) {}
        fn copy(&self, _: u64, _: u64, _: u64) {}
        fn clock(&self) -> u64 { 0 }
        fn shutting_down(&self) -> bool { false }
        fn eop(&self, _: u32) {}
        fn flip(&self, _: i32, _: i32, _: i64) -> Result<crate::gpu::native_frame::effects::FlipInfo, i32> { Err(0) }
        fn display_busy(&self, _: i32, _: i32) -> bool { false }
        fn note_flip(&self) -> u64 { 0 }
        fn pause(&self, _: u32) {}
        fn wait_budget(&self) -> std::time::Duration { std::time::Duration::ZERO }
    }

    struct NoQueues;

    impl Progress for NoQueues {
        fn done(&self, _: usize) -> u64 { 0 }
    }

    struct NoWindows;

    impl Windows for NoWindows {
        fn window(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err(STUB) }
        fn guest_of(&self, _: vk::Buffer) -> Option<u64> { None }
    }

    struct NoShaders;

    impl ComputeStore for NoShaders {
        fn compute(&self, _: &ComputeId) -> Result<CsProgram, &'static str> { Err(STUB) }
    }

    impl ShaderStore for NoShaders {
        fn graphics(&self, _: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str> { Err(STUB) }
    }

    /// Every batch is in the one phase.
    struct OnePhase(Phase);

    impl QueueOrder for OnePhase {
        fn phase(&self, _: Batch) -> Result<Phase, Stop> { Ok(self.0) }
        fn dependency(&self, _: Operation, _: Access) -> Result<Dependency, Stop> { Err(Stop(STUB)) }
        fn advance(&self, _: Batch, _: Access) -> Result<Dependency, Stop> { Err(Stop(STUB)) }
        fn pending_word(&self, _: Access, _: GuestRange, _: crate::gpu::native_frame::submit::pending::ReadRefusal)
            -> Result<Dependency, Stop> { Err(Stop(STUB)) }
    }

    struct OnDependency(parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>);

    impl QueueOrder for OnDependency {
        fn phase(&self, _: Batch) -> Result<Phase, Stop> { Ok(Phase::Submitted) }
        fn dependency(&self, _: Operation, _: Access) -> Result<Dependency, Stop> {
            if let Some(on_dependency) = self.0.lock().take() {
                on_dependency();
            }
            Ok(Dependency::Ready)
        }
        fn advance(&self, _: Batch, _: Access) -> Result<Dependency, Stop> { Err(Stop(STUB)) }
        fn pending_word(&self, _: Access, _: GuestRange, _: crate::gpu::native_frame::submit::pending::ReadRefusal)
            -> Result<Dependency, Stop> { Err(Stop(STUB)) }
    }

    /// A `LiveShared` over a native history and the CPU write history, with the visibility providers bound. `held` is the run a CPU
    /// capture hands out.
    fn shared(phase: Phase, held: Backing) -> (Arc<LiveShared>, Arc<Cpu>, Arc<dyn QueueOrder + Send + Sync>) {
        let order: Arc<dyn QueueOrder + Send + Sync> = Arc::new(OnePhase(phase));
        let (shared, cpu) = shared_using(held, &order);
        (shared, cpu, order)
    }

    fn shared_using(held: Backing, order: &Arc<dyn QueueOrder + Send + Sync>) -> (Arc<LiveShared>, Arc<Cpu>) {
        let cpu = Arc::new(Cpu {
            stamp: AtomicU64::new(0), writes: parking_lot::Mutex::new(Vec::new()), template: parking_lot::Mutex::new(Some(held)),
        });
        let arena = Arc::new(LiveArena::new(Arc::new(NoHost), Arc::new(NoWindows), Arc::new(NoQueues)));
        let mut images = NativeImages::new();
        images.bind_resource_cpu_history(cpu.clone());
        let shared = LiveShared::with_images(
            arena, Arc::new(NoShaders), StoredImages::Native(Box::new(images)), None, Box::new(|| Err(STUB.into())), None,
        );
        shared.bind_resource_visibility(order, cpu.clone()).unwrap();
        (shared, cpu)
    }

    fn history_answers(shared: &LiveShared, request: Region, runs: &[Backing]) -> Vec<String> {
        let mut found = Vec::new();
        shared.live_history(&mut |history| {
            found = answers(&*history, request, runs);
            Ok(())
        }).unwrap();
        found
    }

    #[test]
    fn n23sp1c_native_publication_keeps_receipt_order_with_empty_alias_hits() {
        let late_bytes = range(0xe100, 16);
        let early_bytes = range(0xe000, 16);
        let late = direct(late_bytes.base, late_bytes.len, 0);
        let early = direct(early_bytes.base, early_bytes.len, 0);
        let (live, _cpu, _order) = shared(Phase::Submitted, late);
        let op = operation(2, 2);
        let first = gpu_write(op, buffer(late_bytes), late, Coverage::Whole);
        let second = gpu_write(op, buffer(early_bytes), early, Coverage::Whole);
        let mut second = RecordedWrite::fixture(
            WriteDeclaration { output: 1, ..*second.declaration() }, early, *second.store(),
        );
        // Fixture claims default to the occurrence sequence. These two
        // outputs belong to the same occurrence but have separate claims.
        second.claim.0 += 1;
        let mut writes = vec![first, second];
        let mut ids = Vec::new();

        assert_eq!(live.publish_claims(&mut writes, None, &mut ids), Ok(op));
        assert!(writes.is_empty());
        assert_eq!(ids.len(), 2);
        assert_eq!(ids[1].0, ids[0].0 + 1);
        for (bytes, run, id) in [(late_bytes, late, ids[0]), (early_bytes, early, ids[1])] {
            live.live_history(&mut |history| {
                let mut found = Vec::new();
                history.inspect(buffer(bytes), &[run], reader(), &mut |_, evidence| {
                    if let Evidence::Version(version) = evidence {
                        found.push(version.id);
                    }
                    Ok(())
                })?;
                assert_eq!(found, [id]);
                Ok(())
            }).unwrap();
        }
    }

    #[test]
    fn n23sp1c_native_publication_rechecks_cpu_writes_with_empty_alias_hits() {
        let bytes = range(0xe000, 16);
        let run = direct(bytes.base, bytes.len, 0);
        let (live, cpu, _order) = shared(Phase::Submitted, run);
        cpu.write(range(bytes.base + 4, 4));
        let mut writes = vec![gpu_write(operation(2, 2), buffer(bytes), run, Coverage::Whole)];
        let mut ids = Vec::new();

        assert_eq!(live.publish_claims(&mut writes, None, &mut ids), Err("cpu_write_clip_changed"));
        assert_eq!(writes.len(), 1);
        assert!(ids.is_empty());
        assert_eq!(cpu.generation(), run.mapping());
    }

    #[test]
    fn n23sp1c_publication_rechecks_empty_hits_after_ordering_a_producer() {
        for overlapping in [false, true] {
            let with_edge = range(0xe000, 16);
            let second_output = range(0xe100, 16);
            let incoming = range(0xe200, 16);
            let first_run = direct(with_edge.base, with_edge.len, 0);
            let second_run = direct(second_output.base, second_output.len, 0);
            let mut incoming_run = direct(incoming.base, incoming.len, 0);
            if overlapping {
                let (Storage::Direct(new), Storage::Direct(old)) = (&mut incoming_run.storage, second_run.storage) else {
                    unreachable!("fixture uses direct backing")
                };
                new.backing.physical = old.backing.physical;
            }
            let order = Arc::new(OnDependency(parking_lot::Mutex::new(None)));
            let as_order: Arc<dyn QueueOrder + Send + Sync> = order.clone();
            let (live, _cpu) = shared_using(first_run, &as_order);
            live.live_history(&mut |history| {
                publish(history, gpu_write(operation(1, 1), buffer(with_edge), first_run, Coverage::Whole), &[])?;
                Ok(())
            }).unwrap();

            let weak = Arc::downgrade(&live);
            *order.0.lock() = Some(Box::new(move || {
                let live = weak.upgrade().unwrap();
                assert!(live.images.try_lock().is_some(), "dependency ordering holds the image store");
                live.live_history(&mut |history| {
                    publish(history, gpu_write(operation(2, 2), buffer(incoming), incoming_run, Coverage::Whole), &[])?;
                    Ok(())
                }).unwrap();
            }));

            let op = operation(3, 3);
            let first = gpu_write(op, buffer(with_edge), first_run, Coverage::Whole);
            let mut second = gpu_write(op, buffer(second_output), second_run, Coverage::Whole);
            second.claim.0 += 1;
            second.declaration.output = 1;
            let mut writes = vec![first, second];
            let mut ids = Vec::new();
            let result = live.publish_claims(&mut writes, None, &mut ids);

            if overlapping {
                assert_eq!(result, Err("resource_version_changed"));
                assert_eq!(writes.len(), 2);
                assert!(ids.is_empty());
            } else {
                assert_eq!(result, Ok(op));
                assert!(writes.is_empty());
                assert_eq!(ids.len(), 2);
                assert_eq!(history_answers(&live, buffer(incoming), &[incoming_run]), ["gpu"]);
            }
            assert!(order.0.lock().is_none());
        }
    }

    /// `keep_whole_overwrites_fresh`: a store that replaces all of its bytes and is recorded, not yet run, takes a capture of now, so a
    /// CPU mark elsewhere in its page since its first capture is no change after the write. A store that keeps old bytes, a store
    /// with a declared load, one whose batch has run, and one that is not plain game bytes keep the capture they have.
    #[test]
    fn h1_a_whole_overwrite_recorded_and_not_run_takes_a_fresh_capture_and_nothing_else_does() {
        let bytes = range(0xe000, 16);
        let (region, run) = (buffer(bytes), direct(0xe000, 16, 0));
        let writer = operation(3, 3);
        let whole = || gpu_write(writer, region, run, Coverage::Whole);
        let partial = || gpu_write(writer, region, run, Coverage::Bytes(range(0xe000, 8)));
        let loading = || {
            let declaration = WriteDeclaration { load: Coverage::Whole, ..*whole().declaration() };
            RecordedWrite::fixture(declaration, run, *whole().store())
        };
        let owned = || {
            RecordedWrite::fixture(*whole().declaration(), Backing { storage: Storage::Owned { bytes, offset: 0, lifetime: 1 }, ..run }, *whole().store())
        };
        let unknown = || {
            let store = Store { content: Content::Unknown("dispatch_unproven"), ..*whole().store() };
            RecordedWrite::fixture(*whole().declaration(), run, store)
        };
        let metadata = || {
            let store = Store { region: Region { resource: Resource::Metadata(BufRef { buffer: vk::Buffer::from_raw(2), offset: 0, len: 16 }), ..region }, ..*whole().store() };
            RecordedWrite::fixture(*whole().declaration(), run, store)
        };
        let (live, cpu, _order) = shared(Phase::Recorded, run);
        // The CPU wrote another word of the page after the first capture: a change the write never saw.
        cpu.write(range(0xe100, 4));
        assert_eq!(cpu.now(), 1);
        let mut writes = vec![whole(), partial(), loading(), owned(), unknown(), metadata()];
        live.keep_whole_overwrites_fresh(&mut writes);
        let watches: Vec<u64> = writes.iter().map(|write| write.backing().watch).collect();
        assert_eq!(watches, [1, 0, 0, 0, 0, 0], "only the plain whole overwrite is recaptured");
        // The same store with its batch submitted or complete: the write is not still to come, so the capture it has stays.
        for phase in [Phase::Submitted, Phase::Completed] {
            let (live, cpu, _order) = shared(phase, run);
            cpu.write(range(0xe100, 4));
            let mut writes = vec![whole()];
            live.keep_whole_overwrites_fresh(&mut writes);
            assert_eq!(writes[0].backing().watch, 0, "{phase:?}");
        }
        // No capture to hand out (the CPU history lost the run): the capture it has stays.
        let (live, cpu, _order) = shared(Phase::Recorded, run);
        *cpu.template.lock() = None;
        cpu.write(range(0xe100, 4));
        let mut writes = vec![whole()];
        live.keep_whole_overwrites_fresh(&mut writes);
        assert_eq!(writes[0].backing().watch, 0);
    }

    /// `adopt_old_contents`: a store that keeps old bytes takes the CPU's as a Host version only where neither the arena nor the spine
    /// speaks for them. The guards: no spine closure (adoption stays off), a pending CP effect, a recorded GPU write of another
    /// batch, a write that names no range, a CP word of the overlay, and another store of the same publication over the bytes.
    #[test]
    fn h1_a_publication_takes_the_cpus_old_bytes_only_where_the_arena_and_the_spine_are_silent() {
        let bytes = range(0xf000, 16);
        let (region, run) = (buffer(bytes), direct(0xf000, 16, 0));
        let writer = operation(2, 2);
        let partial = || gpu_write(writer, region, run, Coverage::Bytes(range(0xf000, 8)));
        let quiet = |_: u64, _: u64| false;
        let label = |start: u64, end: u64| (start..end).contains(&0xf008);
        let adopted = |setup: &dyn Fn(&LiveShared), cp: Option<&dyn Fn(u64, u64) -> bool>, writes: Vec<RecordedWrite>| {
            let (live, _cpu, _order) = shared(Phase::Recorded, run);
            setup(&*live);
            live.adopt_old_contents(&writes, cp);
            history_answers(&live, region, &[run]) == ["host"]
        };
        let nothing = |_: &LiveShared| {};
        // Nothing speaks for the bytes: they are the CPU's.
        assert!(adopted(&nothing, Some(&quiet), vec![partial()]));
        // No spine closure: the pending CP effects cannot be asked, so adoption is off.
        assert!(!adopted(&nothing, None, vec![partial()]));
        // A CP effect of any queue pending over the bytes.
        assert!(!adopted(&nothing, Some(&label), vec![partial()]));
        // The publishing batch's own entry in the write table is not another writer (slot 0, batch 2 is the writer's own) ...
        assert!(adopted(&|live| live.arena.mem.lock().note_gpu(bytes, 0, 2), Some(&quiet), vec![partial()]));
        assert!(adopted(&|live| live.arena.mem.lock().note_gpu_arena(0, 2), Some(&quiet), vec![partial()]));
        // ... another batch's recorded write is, over the bytes, but not elsewhere.
        assert!(!adopted(&|live| live.arena.mem.lock().note_gpu(bytes, 0, 7), Some(&quiet), vec![partial()]));
        assert!(!adopted(&|live| live.arena.mem.lock().note_gpu(bytes, 1, 2), Some(&quiet), vec![partial()]));
        assert!(adopted(&|live| live.arena.mem.lock().note_gpu(range(0xf100, 16), 0, 7), Some(&quiet), vec![partial()]));
        assert!(!adopted(&|live| live.arena.mem.lock().note_gpu_arena(0, 7), Some(&quiet), vec![partial()]));
        // A CP word of the overlay whose effect has not run.
        assert!(!adopted(&|live| live.arena.mem.lock().note_cp(&[(0xf004, 1)], 0, 5), Some(&quiet), vec![partial()]));
        assert!(adopted(&|live| live.arena.mem.lock().note_cp(&[(0xf100, 1)], 0, 5), Some(&quiet), vec![partial()]));
        // Another store of the same publication over the bytes: its version is not in the history yet.
        let other = gpu_write(operation(3, 2), buffer(range(0xf008, 8)), direct(0xf008, 8, 0), Coverage::Whole);
        assert!(!adopted(&nothing, Some(&quiet), vec![partial(), other]));
        // A store that replaces everything asks for nothing.
        assert!(!adopted(&nothing, Some(&quiet), vec![gpu_write(writer, region, run, Coverage::Whole)]));
    }

    /// The Metadata and TransferSrc cases of a read of bytes: a game metadata buffer read, and a transfer source read, take the CPU's
    /// bytes as a Host version like any other GPU read of bytes, and read back as it. A write usage and an image region do not.
    #[test]
    fn h1_a_metadata_read_and_a_transfer_source_read_take_the_cpus_bytes() {
        let (mut images, cpu) = rig();
        let history = images.resource_history();
        let source = Access::Gpu { op: operation(9, 9), usage: Use::TransferSrc };
        let metadata_of = |bytes: GuestRange| Region {
            resource: Resource::Metadata(BufRef { buffer: vk::Buffer::from_raw(2), offset: 0, len: bytes.len }),
            ..buffer(bytes)
        };
        // Metadata, read by a dispatch.
        let (bytes, run) = (range(0x1_0000, 16), direct(0x1_0000, 16, cpu.now()));
        let meta = metadata_of(bytes);
        assert!(host_read(reader(), meta, &[run]));
        assert_eq!(answers_as(&*history, reader(), meta, &[run]), ["read_before_write"]);
        assert_eq!(host_candidates(&*history, reader(), meta, &[run]), Ok(vec![(bytes, run)]));
        assert_eq!(adopt_host_bytes(history, reader(), meta, &[run], None, &|_| false).len(), 1);
        assert_eq!(answers_as(&*history, reader(), meta, &[run]), ["host"]);
        // The same bytes seen as a buffer, and as a transfer source, are the same Host version.
        assert_eq!(answers_as(&*history, reader(), buffer(bytes), &[run]), ["host"]);
        assert_eq!(answers_as(&*history, source, meta, &[run]), ["host"]);
        // A transfer source read of other bytes (a buffer, then a metadata region) is adopted by its own access.
        let (other, other_run) = (range(0x2_0000, 16), direct(0x2_0000, 16, cpu.now()));
        assert!(host_read(source, buffer(other), &[other_run]));
        assert_eq!(answers_as(&*history, source, buffer(other), &[other_run]), ["read_before_write"]);
        assert_eq!(adopt_host_bytes(history, source, buffer(other), &[other_run], None, &|_| false).len(), 1);
        assert_eq!(answers_as(&*history, source, buffer(other), &[other_run]), ["host"]);
        let (third, third_run) = (range(0x3_0000, 16), direct(0x3_0000, 16, cpu.now()));
        assert_eq!(adopt_host_bytes(history, source, metadata_of(third), &[third_run], None, &|_| false).len(), 1);
        assert_eq!(answers_as(&*history, source, metadata_of(third), &[third_run]), ["host"]);
        // A GPU write of bytes the CPU changed since, completed and in place, is read as Host by a transfer source too.
        let (written, written_run) = (range(0x4_0000, 16), direct(0x4_0000, 16, 0));
        let writer = operation(1, 1);
        publish(history, gpu_write(writer, buffer(written), written_run, Coverage::Whole), &[]).unwrap();
        history.progress(writer.batch, Phase::Completed).unwrap();
        cpu.write(written);
        let fresh = direct(0x4_0000, 16, cpu.now());
        assert_eq!(answers_as(&*history, source, buffer(written), &[fresh]), ["cpu_write_clip_changed"]);
        assert_eq!(adopt_host_bytes(history, source, buffer(written), &[fresh], None, &|_| false).len(), 0);
        assert_eq!(adopt_host_bytes(history, source, buffer(written), &[fresh], None, &|_| true).len(), 1);
        assert_eq!(answers_as(&*history, source, buffer(written), &[fresh]), ["host"]);
    }

    /// N21-VB (G487), the live history end to end: bytes a refused writer's blocker covers, read by the GPU as a shader read, are the
    /// reader's own `unrun_writer_read` and the census is told the writer; an unbounded blocker (it may have written anything) is the
    /// same for every read of bytes anywhere. The same bytes read by the CPU, as a transfer source or as indirect arguments keep the
    /// writer's verdict (must change nothing), and bytes no blocker covers are not refused.
    #[test]
    fn l2_a_blocked_gpu_shader_read_of_bytes_takes_the_readers_name_and_other_reads_keep_the_writers() {
        let (mut images, cpu) = rig();
        let history = images.resource_history();
        let (region, run) = (buffer(range(0xa000, 16)), direct(0xa000, 16, cpu.now()));
        let refused = At { queue: 0, submit: 1, packet: 0x1004, seq: 4 };
        history.block(Blocker::Skipped { at: refused, region, backing: Some(run), why: "image_unresolved" }).unwrap();
        let noted = || super::super::refusal_census::take_noted_blocked_read();
        let _ = noted();
        let gpu = |usage| Access::Gpu { op: operation(9, 9), usage };

        assert_eq!(inspect(&*history, gpu(Use::Read), region, &[run]).err(), Some("unrun_writer_read"));
        assert_eq!(noted(), Some(((0, 9, 0x1009), 0xa000, (0, 4, 0x1004))), "the writer stays the blocker the census books");
        // Must change nothing: every other kind of read keeps the writer's verdict; the GPU ones still name the writer.
        for usage in [Use::Indirect, Use::TransferSrc] {
            assert_eq!(inspect(&*history, gpu(usage), region, &[run]).err(), Some("image_unresolved"), "{usage:?}");
            assert_eq!(noted(), Some(((0, 9, 0x1009), 0xa000, (0, 4, 0x1004))), "{usage:?}");
        }
        assert_eq!(inspect(&*history, Access::CpuRead { slot: None }, region, &[run]).err(), Some("image_unresolved"));
        assert_eq!(noted(), None, "a CPU read names nobody");

        // An unbounded blocker holds every read of bytes: under carry each is the reader's own name, not the writer's `unknown_writer`.
        history.block(Blocker::Possible(UnresolvedDestination {
            at: refused, output: 1, descriptor: None, reach: Destination::Unbounded, inputs: Arc::from([]), why: "unknown_writer",
        })).unwrap();
        let (free, free_run) = (buffer(range(0xc000, 16)), direct(0xc000, 16, cpu.now()));
        assert_eq!(inspect(&*history, gpu(Use::Read), free, &[free_run]).err(), Some("unrun_writer_read"));
        assert_eq!(inspect(&*history, Access::CpuRead { slot: None }, free, &[free_run]).err(), Some("unknown_writer"));
        let _ = noted();
    }
}

#[cfg(test)]
mod n20xq_tests {
    use super::*;
    use crate::gpu::native_frame::issue::seam::RangeMark;
    use crate::mem::{BackingRun, DirectBacking};

    fn direct(allocation: u64, guest: u64, physical: u64, len: u64, exposure: u64) -> Backing {
        Backing {
            allocation,
            storage: Storage::Direct(BackingRun {
                guest, backing: DirectBacking { physical, len, lifetime: allocation, exposure }, writer_protected: true,
            }),
            mark: RangeMark { map: 5, touched: 0, image: 0, cp: 0, copies: 0 },
            watch: 0,
        }
    }

    fn owned(allocation: u64, base: u64, len: u64) -> Backing {
        Backing {
            allocation,
            storage: Storage::Owned { bytes: GuestRange { base, len }, offset: 0, lifetime: allocation },
            mark: RangeMark { map: 5, touched: 0, image: 0, cp: 0, copies: 0 },
            watch: 0,
        }
    }

    /// n20xq item 1: `narrow` accepts a destination whose aliases name every view the map gives now, in pieces of any size, with any
    /// exposure; it refuses one that leaves a view out. Must change nothing: an equal list passes, an empty `current` passes, and a
    /// view of another allocation or another physical place is not named.
    #[test]
    fn n20xq_a_destination_may_name_more_views_than_the_map_gives_and_never_fewer() {
        let view = direct(7, 0x9000, 0x4000, 0x1000, 0);
        // Equal.
        assert!(views_named(&[view], &[view]));
        // Nothing to name.
        assert!(views_named(&[], &[]));
        assert!(views_named(&[view], &[]));
        // The same view in one bigger piece (the resolver's walk gave the whole mapping), and under another exposure.
        let whole = direct(7, 0x9000, 0x4000, 0x4000, 3);
        assert!(views_named(&[whole], &[view]));
        let inner = direct(7, 0x9800, 0x4800, 0x400, 0);
        assert!(views_named(&[whole], &[inner]), "a piece inside a declared one");
        // Two declared pieces name a view that lies in either; one view split across the two is named by neither alone.
        let (lo, hi) = (direct(7, 0x9000, 0x4000, 0x800, 0), direct(7, 0x9800, 0x4800, 0x800, 0));
        assert!(views_named(&[lo, hi], &[direct(7, 0x9800, 0x4800, 0x400, 0)]));
        assert!(!views_named(&[lo, hi], &[view]), "a view across two declared pieces is not named by one");
        // A view left out, a view of another allocation, one at another physical place, one that sticks out: not named.
        assert!(!views_named(&[], &[view]));
        assert!(!views_named(&[direct(8, 0x9000, 0x4000, 0x1000, 0)], &[view]));
        assert!(!views_named(&[direct(7, 0x9000, 0x5000, 0x1000, 0)], &[view]));
        assert!(!views_named(&[direct(7, 0x9000, 0x4000, 0x800, 0)], &[view]));
        assert!(!views_named(&[direct(7, 0x9800, 0x4800, 0x1000, 0)], &[view]), "starts after the view");
        // A wrapping end names nothing.
        assert!(!views_named(&[direct(7, u64::MAX - 8, 0x4000, 0x100, 0)], &[direct(7, u64::MAX - 8, 0x4000, 0x10, 0)]));
        // A run that is not Direct is named by an equal run only.
        let held = owned(9, 0x20000, 0x100);
        assert!(views_named(&[held], &[held]));
        assert!(!views_named(&[owned(9, 0x20000, 0x80)], &[held]));
        assert!(!views_named(&[view], &[held]));
    }
}
