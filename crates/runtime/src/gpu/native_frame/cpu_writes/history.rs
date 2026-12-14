use super::windows;
use crate::gpu::native_frame::{
    compute::GuestRange,
    resource::{
        AllocationLifetime, Backing, Batch, CpuChange, CpuWriteHistory, MappingGeneration, Phase,
        Retirement, Storage, WriteCursor, checked_end,
    },
};
use crate::mem::{self, MAP_GEN, MEM};
use std::{collections::BTreeMap, sync::atomic::Ordering::Acquire};

/// The live provider. The kernel map, write-watch reset ledger and port
/// write events are shared. Each consumer keeps its own `WriteCursor`.
pub(crate) struct CpuWrites;

impl CpuWriteHistory for CpuWrites {
    fn generation(&self) -> MappingGeneration {
        MappingGeneration(MAP_GEN.load(Acquire))
    }

    fn capture(&self, bytes: GuestRange) -> Result<WriteCursor, &'static str> {
        let mem = MEM.lock();
        let _guest = mem::GUEST_READERS.read();
        let generation = self.generation();
        let (mut run, views) = mem.cpu_write_views(bytes, generation)?;
        let _reset = windows::query_guard();
        let mut pages = Vec::new();
        for &(view, _) in &views {
            mem::native_take_under_guard(view.base, view.len, &mut pages, 7)
                .ok_or("cpu_writes_windows_unavailable")?;
            pages.clear();
        }
        if self.generation() != generation {
            return Err("cpu_write_mapping_changed");
        }
        run.watch = windows::stamp();
        Ok(WriteCursor { run })
    }

    fn record(&mut self, change: CpuChange) -> Result<(), &'static str> {
        let run = match change {
            CpuChange::Written { run, .. } | CpuChange::PossiblyWritten(run) => run,
            CpuChange::Remapped { old, .. } => old,
        };
        let (bytes, physical, lifetime) = coordinates(run);
        checked_end(bytes)?;
        physical
            .checked_add(bytes.len)
            .ok_or("resource_physical_overflow")?;
        if lifetime == 0 || run.allocation == 0 {
            return Err("cpu_write_mapping_changed");
        }
        windows::record(change);
        Ok(())
    }

    fn since(
        &self,
        mut cursor: WriteCursor,
        visit: &mut dyn FnMut(CpuChange) -> Result<(), &'static str>,
    ) -> Result<WriteCursor, &'static str> {
        let previous = cursor.run;
        let bytes = coordinates(cursor.run).0;
        let changes = {
            let mem = MEM.lock();
            let _guest = mem::GUEST_READERS.read();
            let generation = self.generation();
            let (mut run, views) = mem.cpu_write_views(bytes, generation)?;
            if run.allocation != cursor.run.allocation || run.storage != cursor.run.storage {
                return Err("cpu_write_mapping_changed");
            }
            let (now, maps) = mem::sparse_poll_changes_since(cursor.run.mark.map)
                .ok_or("cpu_write_history_expired")?;
            if now != generation.0 {
                return Err("cpu_write_mapping_changed");
            }
            let ranges: Vec<_> = views
                .iter()
                .map(|(v, _)| (v.base, v.base + v.len))
                .collect();
            if maps
                .iter()
                .any(|&(_, lo, hi)| ranges.iter().any(|&(a, b)| a < hi && lo < b))
            {
                return Err("cpu_write_mapping_changed");
            }

            let _reset = windows::query_guard();
            let mut pages = Vec::new();
            for &(view, _) in &views {
                mem::native_take_under_guard(view.base, view.len, &mut pages, 7)
                    .ok_or("cpu_writes_windows_unavailable")?;
                pages.clear();
            }
            let (stamp, exact, dirty) = windows::changes_since(cursor.run.watch, &ranges)?;
            if self.generation() != generation {
                return Err("cpu_write_mapping_changed");
            }
            // Preserve the other owners' cursors. O advances only map and CPU watch.
            run.mark = super::super::issue::seam::RangeMark {
                map: generation.0,
                ..cursor.run.mark
            };
            run.watch = stamp;
            cursor.advance(run, 0, MappingGeneration(0))?;
            let mut changes = Vec::new();
            // A page observation has no known write time within this window.
            // Deliver it after exact events so uncertainty cannot be obscured
            // by a completed write whose ordering against that page is unknown.
            for change in exact {
                let reader = if matches!(change, CpuChange::Remapped { .. }) {
                    previous
                } else {
                    run
                };
                if let Some(change) = clip_change(reader, change)? {
                    changes.push(change);
                }
            }
            for (lo, hi) in dirty {
                for &(view, offset) in &views {
                    let start = lo.max(view.base);
                    let end = hi.min(view.base + view.len);
                    if start < end {
                        let sub = GuestRange {
                            base: bytes.base + offset + (start - view.base),
                            len: end - start,
                        };
                        changes.push(CpuChange::PossiblyWritten(run.clip(sub)?));
                    }
                }
            }
            changes
        };
        for change in changes {
            visit(change)?;
        }
        Ok(cursor)
    }
}

pub(super) fn coordinates(run: Backing) -> (GuestRange, u64, u64) {
    match run.storage {
        Storage::Direct(direct) => (
            GuestRange {
                base: direct.guest,
                len: direct.backing.len,
            },
            direct.backing.physical,
            direct.backing.lifetime,
        ),
        Storage::Owned {
            bytes,
            offset,
            lifetime,
        } => (bytes, offset, lifetime),
    }
}

pub(super) fn clip_change(
    reader: Backing,
    change: CpuChange,
) -> Result<Option<CpuChange>, &'static str> {
    let writer = match change {
        CpuChange::Written { run, .. } | CpuChange::PossiblyWritten(run) => run,
        CpuChange::Remapped { old, .. } => old,
    };
    let (w, from, wl) = coordinates(writer);
    let (r, to, rl) = coordinates(reader);
    if writer.allocation != reader.allocation
        || wl != rl
        || std::mem::discriminant(&writer.storage) != std::mem::discriminant(&reader.storage)
    {
        return Ok(None);
    }
    let lo = from.max(to);
    let hi = physical_bounds(writer)?.1.min(physical_bounds(reader)?.1);
    if lo >= hi {
        return Ok(None);
    }
    let reader_clip = || {
        reader.clip(GuestRange {
            base: r.base + (lo - to),
            len: hi - lo,
        })
    };
    Ok(Some(match change {
        // The physical overlap tells the reader which event to consume.
        // The original guest view tells A where the bytes were actually written.
        CpuChange::Written { event, .. } => CpuChange::Written {
            event,
            run: writer.clip(GuestRange {
                base: w.base + (lo - from),
                len: hi - lo,
            })?,
        },
        CpuChange::PossiblyWritten(_) => CpuChange::PossiblyWritten(reader_clip()?),
        CpuChange::Remapped { generation, .. } => CpuChange::Remapped {
            old: reader_clip()?,
            generation,
        },
    }))
}

#[derive(Default)]
struct Allocation {
    uses: BTreeMap<(u64, u64), Vec<Batch>>,
    sealed: BTreeMap<(u64, u64), Seal>,
}

impl Allocation {
    fn is_sealed(&self, span: (u64, u64)) -> bool {
        // Seals are disjoint. Only the last one starting before the end can overlap.
        self.sealed
            .range(..(span.1, 0))
            .next_back()
            .is_some_and(|(&other, _)| overlaps(span, other))
    }
}

fn note_batch(batches: &mut Vec<Batch>, until: Batch) {
    match batches.iter_mut().find(|b| b.timeline == until.timeline) {
        Some(batch) => batch.value = batch.value.max(until.value),
        None => batches.push(until),
    }
}

struct Seal {
    run: Backing,
    batches: Box<[Batch]>,
    completed: bool,
    retired: bool,
}

/// J retains every native GPU use under the map lock. It observes real
/// queue completion outside that lock, then revalidates before removal.
#[derive(Default)]
pub(crate) struct Allocations {
    runs: BTreeMap<(bool, u64, u64), Allocation>,
}

/// J creates this after observing completion with no map or history lock
/// held. H presents it back to the same seal before destroying the mapping.
pub(crate) struct CompletedRetirement(Retirement);

impl CompletedRetirement {
    pub(crate) fn observe(
        sealed: &Retirement,
        phase: impl FnMut(Batch) -> Result<Phase, &'static str>,
    ) -> Result<Self, &'static str> {
        sealed.check(phase)?;
        Ok(Self(Retirement {
            run: sealed.run,
            last_uses: sealed.last_uses.clone(),
        }))
    }
}

fn allocation_key(run: Backing) -> Result<(bool, u64, u64), &'static str> {
    let (_, _, lifetime) = coordinates(run);
    if lifetime == 0 || run.allocation == 0 {
        return Err("allocation_lifetime_unproven");
    }
    Ok((
        matches!(run.storage, Storage::Direct(_)),
        run.allocation,
        lifetime,
    ))
}

fn physical_bounds(run: Backing) -> Result<(u64, u64), &'static str> {
    let (bytes, offset, _) = coordinates(run);
    checked_end(bytes)?;
    let end = offset
        .checked_add(bytes.len)
        .ok_or("resource_physical_overflow")?;
    Ok((offset, end))
}

fn overlaps((a, b): (u64, u64), (lo, hi): (u64, u64)) -> bool {
    a < hi && lo < b
}

impl AllocationLifetime for Allocations {
    fn retain_run(&mut self, run: Backing, until: Batch) -> Result<(), &'static str> {
        self.retain_runs(&[run], until)
    }

    fn seal(&mut self, run: Backing) -> Result<Retirement, &'static str> {
        let span = physical_bounds(run)?;
        let state = self.runs.entry(allocation_key(run)?).or_default();
        if let Some(seal) = state.sealed.get_mut(&span) {
            if seal.retired {
                return Err("allocation_lifetime_retired");
            }
            if seal.run.storage != run.storage || run.mark.map < seal.run.mark.map {
                return Err("allocation_retirement_unproven");
            }
            seal.run = run;
            return Ok(Retirement {
                run,
                last_uses: seal.batches.clone(),
            });
        }
        if state.is_sealed(span) {
            return Err("allocation_lifetime_sealed");
        }
        let mut last_uses = Vec::new();
        for (&used, batches) in state.uses.range(..(span.1, 0)) {
            if overlaps(span, used) {
                for &batch in batches {
                    note_batch(&mut last_uses, batch);
                }
            }
        }
        let last_uses = last_uses.into_boxed_slice();
        state.sealed.insert(
            span,
            Seal {
                run,
                batches: last_uses.clone(),
                completed: false,
                retired: false,
            },
        );
        Ok(Retirement { run, last_uses })
    }

    fn retire(&mut self, sealed: &Retirement) -> Result<MappingGeneration, &'static str> {
        let state = self.sealed_state(sealed)?;
        if !state.completed && !state.batches.is_empty() {
            return Err("allocation_gpu_use_pending");
        }
        if MAP_GEN.load(Acquire) != sealed.run.mark.map {
            return Err("cpu_write_mapping_changed");
        }
        state.retired = true;
        Ok(sealed.run.mapping())
    }
}

impl Allocations {
    pub(crate) const fn new() -> Self {
        Self {
            runs: BTreeMap::new(),
        }
    }

    /// Retain all clips of a single recording together. A sealed or invalid
    /// clip cannot leave an unsubmitted batch pinned on the earlier clips.
    pub(crate) fn retain_runs(
        &mut self,
        runs: &[Backing],
        until: Batch,
    ) -> Result<(), &'static str> {
        if until.value == 0 {
            return Err("allocation_gpu_use_pending");
        }
        for &run in runs {
            let key = allocation_key(run)?;
            let span = physical_bounds(run)?;
            if self
                .runs
                .get(&key)
                .is_some_and(|state| state.is_sealed(span))
            {
                return Err("allocation_lifetime_sealed");
            }
        }
        for &run in runs {
            let state = self.runs.entry(allocation_key(run)?).or_default();
            note_batch(state.uses.entry(physical_bounds(run)?).or_default(), until);
        }
        Ok(())
    }

    fn sealed_state(&mut self, sealed: &Retirement) -> Result<&mut Seal, &'static str> {
        let key = allocation_key(sealed.run)?;
        let span = physical_bounds(sealed.run)?;
        self.runs
            .get_mut(&key)
            .and_then(|s| s.sealed.get_mut(&span))
            .filter(|s| s.run == sealed.run && !s.retired && s.batches == sealed.last_uses)
            .ok_or("allocation_retirement_unproven")
    }

    /// Apply an observation made outside the map lock. A refreshed or
    /// already-consumed seal cannot be retired with this observation.
    pub(crate) fn observe_completion(
        &mut self,
        completed: CompletedRetirement,
    ) -> Result<(), &'static str> {
        self.sealed_state(&completed.0)?.completed = true;
        Ok(())
    }

    /// Drop the seal after H invalidates the old ownership and the map
    /// removes the clip. Keep the portions of each use outside that clip.
    pub(crate) fn forget_retired(
        &mut self,
        run: Backing,
        allocation_removed: bool,
    ) -> Result<(), &'static str> {
        let key = allocation_key(run)?;
        let span = physical_bounds(run)?;
        let state = self
            .runs
            .get_mut(&key)
            .ok_or("allocation_retirement_unproven")?;
        if !state
            .sealed
            .get(&span)
            .is_some_and(|s| s.retired && s.run == run)
        {
            return Err("allocation_retirement_unproven");
        }
        if allocation_removed {
            if state.sealed.len() != 1
                || state
                    .uses
                    .keys()
                    .any(|&(lo, hi)| lo < span.0 || span.1 < hi)
            {
                return Err("allocation_retirement_unproven");
            }
            self.runs.remove(&key);
        } else {
            state.sealed.remove(&span);
            let overlapping: Vec<_> = state
                .uses
                .range(..(span.1, 0))
                .filter_map(|(&used, _)| overlaps(used, span).then_some(used))
                .collect();
            for (lo, hi) in overlapping {
                let batches = state.uses.remove(&(lo, hi)).expect("retained span");
                for rest in [(lo, hi.min(span.0)), (lo.max(span.1), hi)] {
                    if rest.0 < rest.1 {
                        let held = state.uses.entry(rest).or_default();
                        for &batch in &batches {
                            note_batch(held, batch);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
