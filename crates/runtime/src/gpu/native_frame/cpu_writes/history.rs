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

fn coordinates(run: Backing) -> (GuestRange, u64, u64) {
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
    let hi = (from + w.len).min(to + r.len);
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
    batches: Vec<Batch>,
    sealed: BTreeMap<(u64, u64), Seal>,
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

fn allocation_key(run: Backing) -> Result<(bool, u64, u64), &'static str> {
    let (bytes, offset, lifetime) = coordinates(run);
    checked_end(bytes)?;
    offset
        .checked_add(bytes.len)
        .ok_or("resource_physical_overflow")?;
    if lifetime == 0 || run.allocation == 0 {
        return Err("allocation_lifetime_unproven");
    }
    Ok((
        matches!(run.storage, Storage::Direct(_)),
        run.allocation,
        lifetime,
    ))
}

fn physical_bounds(run: Backing) -> (u64, u64) {
    let (bytes, offset, _) = coordinates(run);
    (offset, offset + bytes.len)
}

fn overlaps((a, b): (u64, u64), (lo, hi): (u64, u64)) -> bool {
    a < hi && lo < b
}

impl AllocationLifetime for Allocations {
    fn retain_run(&mut self, run: Backing, until: Batch) -> Result<(), &'static str> {
        if until.value == 0 {
            return Err("allocation_gpu_use_pending");
        }
        let state = self.runs.entry(allocation_key(run)?).or_default();
        let span = physical_bounds(run);
        if state.sealed.keys().any(|&other| overlaps(span, other)) {
            return Err("allocation_lifetime_sealed");
        }
        match state
            .batches
            .iter_mut()
            .find(|b| b.timeline == until.timeline)
        {
            Some(batch) => batch.value = batch.value.max(until.value),
            None => state.batches.push(until),
        }
        Ok(())
    }

    fn seal(&mut self, run: Backing) -> Result<Retirement, &'static str> {
        let state = self.runs.entry(allocation_key(run)?).or_default();
        let span = physical_bounds(run);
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
        if state.sealed.keys().any(|&other| overlaps(span, other)) {
            return Err("allocation_lifetime_sealed");
        }
        // Waiting for the highest recorded value per timeline also covers
        // any earlier use of this clip on that timeline. Disjoint uses can
        // continue recording without changing this seal or its dependencies.
        let last_uses = state.batches.clone().into_boxed_slice();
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
    fn sealed_state(&mut self, sealed: &Retirement) -> Result<&mut Seal, &'static str> {
        let key = allocation_key(sealed.run)?;
        self.runs
            .get_mut(&key)
            .and_then(|s| s.sealed.get_mut(&physical_bounds(sealed.run)))
            .filter(|s| s.run == sealed.run && !s.retired && s.batches == sealed.last_uses)
            .ok_or("allocation_retirement_unproven")
    }

    /// Takes observed phases only. Do any submissions, waits and resource
    /// progress before acquiring the map lock and calling this method.
    pub(crate) fn observe_completion(
        &mut self,
        sealed: &Retirement,
        phase: impl FnMut(Batch) -> Result<Phase, &'static str>,
    ) -> Result<(), &'static str> {
        let state = self.sealed_state(sealed)?;
        sealed.check(phase)?;
        state.completed = true;
        Ok(())
    }

    /// Drop the seal after the map removes the retired clip. Drop the
    /// accumulated queue values only after the allocation's last clip goes.
    pub(crate) fn forget_retired(
        &mut self,
        run: Backing,
        allocation_removed: bool,
    ) -> Result<(), &'static str> {
        let key = allocation_key(run)?;
        let span = physical_bounds(run);
        let state = self
            .runs
            .get_mut(&key)
            .ok_or("allocation_retirement_unproven")?;
        if !state.sealed.get(&span).is_some_and(|s| s.retired)
            || allocation_removed && state.sealed.values().any(|s| !s.retired)
        {
            return Err("allocation_retirement_unproven");
        }
        state.sealed.remove(&span);
        if allocation_removed {
            self.runs.remove(&key);
        }
        Ok(())
    }
}
