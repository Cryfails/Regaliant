//! O owns the only reset/query service. A owns contents. A watch hit
//! invalidates confidence but does not prove which bytes a host wrote.
//! Never clear evidence as a side effect of reading an unrelated range.

use super::super::compute::GuestRange;
use super::{Backing, Batch, Phase, Storage, checked_end};

/// O assigns this on mapping, unmapping, protection or alias changes.
/// RangeMark.map carries the same sequence. No independent cache epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MappingGeneration(pub u64);

impl Backing {
    pub(crate) fn mapping(self) -> MappingGeneration {
        MappingGeneration(self.mark.map)
    }
}

/// Per reader AND clipped run. Fork explicitly by copying the cursor.
/// A later cursor for another interval cannot acknowledge this interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WriteCursor {
    pub run: Backing,
}

impl WriteCursor {
    /// O has checked all intervening map events (including aliases).
    /// A disjoint map change can advance the global sequence. Reject
    /// lost history, reuse, changed exposure and out-of-order snapshots.
    pub(crate) fn advance(
        &mut self,
        next: Backing,
        oldest_watch: u64,
        oldest_map: MappingGeneration,
    ) -> Result<(), &'static str> {
        let old = self.run;
        if old.watch < oldest_watch || old.mark.map < oldest_map.0 {
            return Err("cpu_write_history_expired");
        }
        if next.watch < old.watch || next.mark.map < old.mark.map {
            return Err("cpu_write_history_regressed");
        }
        if old.allocation != next.allocation || old.storage != next.storage {
            return Err("cpu_write_mapping_changed");
        }
        self.run = next;
        Ok(())
    }
}

/// Completed writes alone can enter ResourceHistory::host_write. A dirty
/// page, a failed copy or an uncertain extent only invalidates affected
/// clips. Forward changes through physical aliases, including writable ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CpuChange {
    Written {
        event: u64,
        run: Backing,
    },
    PossiblyWritten(Backing),
    Remapped {
        old: Backing,
        generation: MappingGeneration,
    },
}

pub(crate) trait CpuWriteHistory {
    fn generation(&self) -> MappingGeneration;
    /// Capture writer protection and reset evidence together. Refuse gaps
    /// or multiple runs. H first partitions at real backing boundaries.
    fn capture(&self, bytes: GuestRange) -> Result<WriteCursor, &'static str>;
    /// O records every reset before releasing it to readers. Include port
    /// fills and streamed writes. Never wait for GPU work under this lock.
    fn record(&mut self, change: CpuChange) -> Result<(), &'static str>;
    /// Return a candidate next cursor only after complete delivery. Caller
    /// commits it only after A applies the cuts and host events atomically.
    /// Expiration requires fresh proof, never an empty successful scan.
    fn since(
        &self,
        cursor: WriteCursor,
        visit: &mut dyn FnMut(CpuChange) -> Result<(), &'static str>,
    ) -> Result<WriteCursor, &'static str>;
}

/// O seals this physical lifetime against new uses before any destructive
/// change. J includes readers, uploads, writes, side and sparse submissions.
/// Compress to the highest use per timeline. Never compare across timelines.
#[derive(Debug)]
pub(crate) struct Retirement {
    pub run: Backing,
    pub last_uses: Box<[Batch]>,
}

impl Retirement {
    /// A queue completion does not imply completion of a different queue.
    /// An empty set is valid only for a sealed allocation with no GPU uses.
    pub(crate) fn check(
        &self,
        mut phase: impl FnMut(Batch) -> Result<Phase, &'static str>,
    ) -> Result<(), &'static str> {
        match self.run.storage {
            Storage::Direct(r) => checked_end(GuestRange {
                base: r.guest,
                len: r.backing.len,
            })?,
            Storage::Owned { bytes, .. } => checked_end(bytes)?,
        };
        for &batch in &self.last_uses {
            if batch.value == 0 || phase(batch)? != Phase::Completed {
                return Err("allocation_gpu_use_pending");
            }
        }
        Ok(())
    }
}

pub(crate) trait AllocationLifetime {
    /// Pair with A.retain for every version used. Include unversioned
    /// scratch and pending recordings. Reject use of a sealed lifetime.
    fn retain_run(&mut self, run: Backing, until: Batch) -> Result<(), &'static str>;
    fn seal(&mut self, run: Backing) -> Result<Retirement, &'static str>;
    /// After J advances and A.progress runs outside the map lock, recheck
    /// check(), seal, aliases and generation under lock. Invalidate A via
    /// H before reuse. A failed attempt leaves the lifetime sealed.
    fn retire(&mut self, sealed: &Retirement) -> Result<MappingGeneration, &'static str>;
}
