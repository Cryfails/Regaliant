//! CPU-write evidence and physical allocation lifetime for the native renderer.
//! The kernel map still owns address resolution. Consumers own their cursors.
mod history;
pub(crate) use crate::mem::cell_watch as windows;
#[allow(unused_imports)] // H and J share the allocation retirement service.
pub(crate) use history::{Allocations, CompletedRetirement, CpuWrites};

use super::{
    compute::GuestRange,
    resource::{Backing, CpuChange, CpuWriteHistory, Operation, Phase, Storage, WriteCursor, checked_end},
};

/// Capture at the actual producer boundary, before recording the producer.
/// Use one cursor per physical clip of the image plane or buffer. The caller
/// supplies the backing already resolved for that operation.
pub(crate) fn capture_cpu_clip(
    history: &dyn CpuWriteHistory,
    expected: Backing,
) -> Result<WriteCursor, &'static str> {
    let (bytes, _, _) = history::coordinates(expected);
    expected.clip(bytes)?;
    let mut cursor = history.capture(bytes)?;
    if cursor.run.allocation != expected.allocation
        || cursor.run.storage != expected.storage
        || cursor.run.mapping() != expected.mapping()
    {
        return Err("cpu_write_mapping_changed");
    }
    cursor.run.mark = expected.mark;
    Ok(cursor)
}

/// Recheck an existing producer's CPU evidence for an exact subrange. A
/// fresh reset here would hide writes since the producer. Any CPU change
/// invalidates this producer's proof, even when the written bytes are known.
pub(crate) fn revalidate_cpu_clip(
    history: &dyn CpuWriteHistory,
    cursor: WriteCursor,
    bytes: GuestRange,
) -> Result<WriteCursor, &'static str> {
    let clip = WriteCursor {
        run: cursor.run.clip(bytes)?,
    };
    let next = history.since(clip, &mut |change| match change {
        CpuChange::Written { .. } | CpuChange::PossiblyWritten(_) => Err("cpu_write_clip_changed"),
        CpuChange::Remapped { .. } => Err("cpu_write_mapping_changed"),
    })?;
    let mut checked = clip;
    checked.advance(next.run, clip.run.watch, clip.run.mapping())?;
    Ok(checked)
}

/// Snapshot direct pieces in one mapping generation. This is a producer
/// cursor only if captured before recording that producer.
pub(crate) fn direct_cpu_clips(
    bytes: GuestRange,
    mark: super::issue::seam::RangeMark,
) -> Result<Vec<Backing>, &'static str> {
    let end = checked_end(bytes)?;
    let direct = crate::mem::direct_backing_runs(mark.map, &[(bytes.base, end)])
        .ok_or("cpu_write_mapping_changed")?;
    let cpu = CpuWrites;
    let mut captured = Vec::with_capacity(direct.len());
    for run in direct {
        let mut cursor = cpu.capture(GuestRange { base: run.guest, len: run.backing.len })?;
        if cursor.run.mapping().0 != mark.map || cursor.run.storage != Storage::Direct(run) {
            return Err("cpu_write_mapping_changed");
        }
        cursor.run.mark = mark;
        captured.push(cursor.run);
    }
    if cpu.generation().0 != mark.map {
        return Err("cpu_write_mapping_changed");
    }
    Ok(captured)
}

/// CPU-side evidence for a readback booked against an exact GPU writer.
/// B and J still own selecting the current writer and the completed staging
/// copy. This check is for publication, before any bytes are copied to guest.
pub(crate) struct ReadbackTarget {
    writer: Operation,
    cursor: WriteCursor,
}

impl ReadbackTarget {
    pub(crate) fn capture(
        history: &dyn CpuWriteHistory,
        writer: Operation,
        destination: Backing,
    ) -> Result<Self, &'static str> {
        if writer.batch.value == 0 {
            return Err("cpu_read_of_unrun_output");
        }
        let cursor = capture_cpu_clip(history, destination)?;
        Ok(Self { writer, cursor })
    }

    pub(crate) fn before_publish(
        &self,
        history: &dyn CpuWriteHistory,
        writer: Operation,
        phase: Phase,
        bytes: GuestRange,
    ) -> Result<WriteCursor, &'static str> {
        if writer != self.writer || phase != Phase::Completed {
            return Err("cpu_read_of_unrun_output");
        }
        revalidate_cpu_clip(history, self.cursor, bytes)
    }
}

/// Take marks without entering the reference renderer's copy cache. The same
/// reset ledger records these marks before any other CPU reader can advance.
pub(crate) fn take_written(base: u64, len: u64, pages: &mut Vec<u64>, who: usize) -> Option<()> {
    crate::mem::native_take_written(base, len, pages, who)
}

#[cfg(test)]
#[path = "resource/fixtures/o.rs"]
mod fixtures;
