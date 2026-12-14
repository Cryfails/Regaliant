//! Guest virtual memory.
//!
//! The PS4 address range used by the guest is reserved once in the host process
//! and pages are committed/decommitted at 4 KiB granularity inside it, so guest
//! pointers are host pointers. A VMA map mirrors what the guest has mapped, and a
//! separate allocator models PS4 "direct memory" (physical) ranges. The range is
//! one placeholder whose 64 MiB windows become write-watched allocations of
//! their own at first use (`mixed`; `DS_MIXED=0`: one write-watched
//! reservation): the kernel serializes write-watch queries within one
//! allocation.
//!
//! Limitation (reported, never silent): mapping the same direct-memory range at
//! two virtual addresses (aliasing) is not shared; it is detected and logged.
//! With `DS_SECTIONS=1` guest memory is section-backed instead (`sections`):
//! mappings are views, physical pages keep their contents across remaps and
//! aliases share them, and the GPU imports alias views.

use crate::gpu::native_observe as obs;
use crate::gpu::native_observe::code::publication;
pub mod kernel_fill;
#[path = "gpu/native_frame/cpu_writes/windows.rs"]
pub(crate) mod cell_watch;
use parking_lot::Mutex;
use std::collections::{BTreeMap, BTreeSet};
use windows_sys::Win32::System::Memory::*;

pub const GUEST_BASE: u64 = 0x4_0000_0000; // 16 GiB
pub const GUEST_END: u64 = 0x800_0000_0000; // 8 TiB (the title reserves ~1 TiB for virtual textures)
pub const MODULE_BASE: u64 = 0x8_0000_0000; // eboot image base (matches reference loaders)
pub const MODULE_END: u64 = 0x10_0000_0000;
pub const MMAP_BASE: u64 = 0x10_0000_0000; // default search start for guest mappings
pub const INTERNAL_BASE: u64 = 0x4_0000_0000; // runtime-owned guest-visible memory
pub const PAGE: u64 = 0x4000; // PS5 page size
/// Direct memory available to the title: PS5 game memory of 13.5 GiB minus the
/// default 1 GiB flexible budget (values from public reverse engineering, unconfirmed).
pub const DMEM_SIZE: u64 = 12800 << 20;

pub const PROT_CPU_READ: u32 = 0x1;
pub const PROT_CPU_WRITE: u32 = 0x2;
pub const PROT_CPU_EXEC: u32 = 0x4;
pub const PROT_GPU_READ: u32 = 0x10;
pub const PROT_GPU_WRITE: u32 = 0x20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmaKind {
    Reserved,
    Direct,
    Flexible,
    Module,
    Internal,
}

#[derive(Clone, Debug)]
pub struct Vma {
    pub start: u64,
    pub size: u64,
    pub kind: VmaKind,
    pub prot: u32,
    pub phys: u64,
    pub mtype: i32,
    pub name: String,
    /// Section-backed memory (`sections`): the alias slots holding alias
    /// views of its pages that it references (bit per slot: the slot its
    /// mapping took, and slots `bridge_aliases` added) and, for memory other
    /// than direct, its offset in the anonymous section.
    pub slots: u8,
    pub off: u64,
    /// The flip it was mapped at (diagnostics; its pieces keep it).
    pub born: u64,
}
/// The anonymous section's size (`sections`): flexible memory, modules and
/// runtime-owned guest memory.
const ANON_SIZE: u64 = 4 << 30;

impl Vma {
    pub fn end(&self) -> u64 {
        self.start + self.size
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DmemBlock {
    pub size: u64,
    pub mtype: i32,
    lifetime: u64,
    image_exposure: u64,
    // CPU writes are not in the native GPU write ledger. Conflicting guest
    // aliases also make the identity of an image's writer insufficient.
    image_writer_unproven: bool,
}

#[cfg(test)]
impl DmemBlock {
    pub(crate) fn test_block(size: u64, mtype: i32) -> Self {
        Self { size, mtype, ..Default::default() }
    }

    pub(crate) fn test_image_allocation(size: u64, lifetime: u64, exposure: u64) -> Self {
        Self { size, lifetime, image_exposure: exposure, ..Default::default() }
    }
}

/// A fully mapped run of one direct allocation. Releasing and reusing the
/// physical address gives it a new lifetime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DirectBacking {
    pub physical: u64,
    pub len: u64,
    pub lifetime: u64,
    pub exposure: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct BackingMapping {
    pub kind: VmaKind,
    pub prot: u32,
    pub physical: Option<u64>,
    pub end: u64,
}

#[derive(Clone, Copy)]
pub(crate) enum DirectBackingRefusal {
    EmptyRange,
    Unmapped,
    OtherKind(VmaKind),
    Inaccessible,
    Overflow,
    Discontinuous,
    AllocationLifetime,
}

/// The result of resolving a range against the native map and allocation tables.
#[derive(Clone, Copy)]
pub(crate) struct DirectBackingCheck(Result<DirectBacking, DirectBackingRefusal>);

impl DirectBackingCheck {
    pub(crate) fn result(self) -> Result<DirectBacking, DirectBackingRefusal> { self.0 }
}

use rdna::seal::{Evaluation, EvaluationPolicy, Off};

#[inline(always)]
pub(crate) fn check_direct_backing<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    start: u64,
    end: u64,
    mapping_at: impl FnMut(u64) -> Option<BackingMapping>,
    lifetime_at: impl FnOnce(u64, u64) -> Option<(u64, u64)>,
    adopt: impl FnOnce(&DirectBackingCheck) -> bool,
) -> DirectBackingCheck {
    let check = resolve_direct_backing(evaluation, start, end, mapping_at, lifetime_at);
    if adopt(&check) {
        return rdna::consume_decision!(P, evaluation, "image.map.backing.consume", check);
    }
    check
}

#[inline(always)]
fn resolve_direct_backing<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    start: u64,
    end: u64,
    mut mapping_at: impl FnMut(u64) -> Option<BackingMapping>,
    lifetime_at: impl FnOnce(u64, u64) -> Option<(u64, u64)>,
) -> DirectBackingCheck {
    use DirectBackingRefusal as Refusal;
    let Some(len) = end.checked_sub(start).filter(|&len| len != 0) else {
        return rdna::decide!(P, evaluation, "image.map.backing.empty", DirectBackingCheck(Err(Refusal::EmptyRange)));
    };
    let mut at = start;
    let mut physical: Option<u64> = None;
    while at < end {
        let Some(row) = mapping_at(at).filter(|row| row.end > at) else {
            return rdna::decide!(P, evaluation, "image.map.backing.unmapped", DirectBackingCheck(Err(Refusal::Unmapped)));
        };
        if row.kind != VmaKind::Direct {
            return rdna::decide!(P, evaluation, "image.map.backing.other_kind", DirectBackingCheck(Err(Refusal::OtherKind(row.kind))));
        }
        if row.prot == 0 {
            return rdna::decide!(P, evaluation, "image.map.backing.inaccessible", DirectBackingCheck(Err(Refusal::Inaccessible)));
        }
        let Some(offset) = row.physical else {
            return rdna::decide!(P, evaluation, "image.map.backing.missing_offset", DirectBackingCheck(Err(Refusal::Overflow)));
        };
        if let Some(base) = physical {
            let Some(expected) = base.checked_add(at - start) else {
                return rdna::decide!(P, evaluation, "image.map.backing.offset_overflow", DirectBackingCheck(Err(Refusal::Overflow)));
            };
            if offset != expected {
                return rdna::decide!(P, evaluation, "image.map.backing.discontinuous", DirectBackingCheck(Err(Refusal::Discontinuous)));
            }
        } else {
            physical = Some(offset);
        }
        at = row.end;
    }
    let Some(physical) = physical else {
        // A nonempty range enters the loop. Every iteration that advances
        // `at` has already assigned or verified the physical base.
        return DirectBackingCheck(Err(Refusal::Unmapped));
    };
    let Some(physical_end) = physical.checked_add(len) else {
        return rdna::decide!(P, evaluation, "image.map.backing.end_overflow", DirectBackingCheck(Err(Refusal::Overflow)));
    };
    let Some((lifetime, exposure)) = lifetime_at(physical, physical_end) else {
        return rdna::decide!(P, evaluation, "image.map.backing.allocation_lifetime", DirectBackingCheck(Err(Refusal::AllocationLifetime)));
    };
    rdna::decide!(P, evaluation, "image.map.backing.direct", DirectBackingCheck(Ok(DirectBacking { physical, len, lifetime, exposure })))
}

/// A direct map exposes an existing writer if any existing direct physical
/// range intersects it. Endpoints are half-open, as in the kernel map table.
#[derive(Clone, Copy)]
pub(crate) struct DirectPhysicalAlias<T>(Option<T>);

impl<T> DirectPhysicalAlias<T> {
    pub(crate) fn existing(self) -> Option<T> { self.0 }
}

#[inline(always)]
pub(crate) fn direct_physical_alias<T, I: Iterator<Item = (T, (u64, u64))>>(
    ranges: impl Iterator<Item = (u64, u64)>,
    direct: impl FnMut() -> I,
) -> DirectPhysicalAlias<T> {
    check_direct_physical_alias(&mut Evaluation::<Off>::off(), ranges, direct)
}

#[inline(always)]
pub(crate) fn check_direct_physical_alias<P: EvaluationPolicy, T, I: Iterator<Item = (T, (u64, u64))>>(
    evaluation: &mut Evaluation<'_, P>,
    ranges: impl Iterator<Item = (u64, u64)>,
    direct: impl FnMut() -> I,
) -> DirectPhysicalAlias<T> {
    let check = find_direct_physical_alias(evaluation, ranges, direct);
    rdna::consume_decision!(P, evaluation, "image.map.alias.consume", check)
}

#[inline(always)]
fn find_direct_physical_alias<P: EvaluationPolicy, T, I: Iterator<Item = (T, (u64, u64))>>(
    evaluation: &mut Evaluation<'_, P>,
    ranges: impl Iterator<Item = (u64, u64)>,
    mut direct: impl FnMut() -> I,
) -> DirectPhysicalAlias<T> {
    for (lo, hi) in ranges {
        for (identity, (other_lo, other_hi)) in direct() {
            if lo < other_hi && other_lo < hi {
                return rdna::decide!(P, evaluation, "image.map.alias.overlap", DirectPhysicalAlias(Some(identity)));
            }
        }
    }
    rdna::decide!(P, evaluation, "image.map.alias.disjoint", DirectPhysicalAlias(None))
}

/// Direct memory visible at a guest interval while the map generation is stable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BackingRun {
    pub guest: u64,
    pub backing: DirectBacking,
    pub writer_protected: bool,
}

use crate::gpu::native_frame::{
    compute::GuestRange,
    issue::seam::RangeMark,
    resource::{Backing, MappingGeneration, Storage, checked_end},
};

#[derive(Clone, Copy)]
struct OwnedAllocation {
    id: u64,
    base: u64,
}

fn next_backing_lifetime() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .expect("allocation lifetime exhausted")
}

impl MemState {
    // Return the maximal provable run beginning at start, clipped to limit.
    fn backing_at(&self, start: u64, limit: u64, generation: MappingGeneration) -> Option<Backing> {
        let vma = self.find(start).filter(|v| v.prot != 0)?;
        let end = limit.min(vma.end());
        let len = end.checked_sub(start).filter(|&len| len != 0)?;
        let (allocation, storage) = match vma.kind {
            VmaKind::Reserved => return None,
            VmaKind::Direct => {
                let physical = vma.phys.checked_add(start - vma.start)?;
                let (&base, block) = self.dmem.range(..=physical).next_back()?;
                let len = len.min(base.checked_add(block.size)?.checked_sub(physical)?);
                if len == 0 || block.lifetime == 0 { return None; }
                let backing = DirectBacking { physical, len, lifetime: block.lifetime, exposure: block.image_exposure };
                (block.lifetime, Storage::Direct(BackingRun {
                    guest: start, backing, writer_protected: !block.image_writer_unproven,
                }))
            }
            VmaKind::Flexible | VmaKind::Module | VmaKind::Internal => {
                let owned = self.owned.get(&vma.start)?;
                (owned.id, Storage::Owned {
                    bytes: GuestRange { base: start, len },
                    offset: start.checked_sub(owned.base)?,
                    lifetime: owned.id,
                })
            }
        };
        Some(Backing {
            allocation, storage,
            mark: RangeMark { map: generation.0, touched: 0, image: 0, cp: 0, copies: 0 },
            watch: 0,
        })
    }

    fn cpu_write_backing(&self, bytes: GuestRange, generation: MappingGeneration) -> Result<Backing, &'static str> {
        let end = checked_end(bytes)?;
        let run = self.backing_at(bytes.base, end, generation).ok_or("cpu_write_backing_unavailable")?;
        run.clip(bytes).map_err(|_| "cpu_write_multiple_runs")
    }

    pub(crate) fn cpu_write_views(
        &self, bytes: GuestRange, generation: MappingGeneration,
    ) -> Result<(Backing, Vec<(GuestRange, u64)>), &'static str> {
        let run = self.cpu_write_backing(bytes, generation)?;
        let Storage::Direct(view) = run.storage else { return Ok((run, vec![(bytes, 0)])); };
        let start = view.backing.physical;
        let end = start + bytes.len;
        let views = self.vmas.values().filter(|v| v.kind == VmaKind::Direct && v.prot != 0)
            .filter_map(|v| {
                let lo = start.max(v.phys);
                let hi = end.min(v.phys + v.size);
                (lo < hi).then(|| (GuestRange { base: v.start + (lo - v.phys), len: hi - lo }, lo - start))
            }).collect();
        Ok((run, views))
    }

    /// Walk proven parts, preserving gaps so callers can distinguish a
    /// partial snapshot from complete coverage.
    pub(crate) fn visit_resource_backing(
        &self, start: u64, end: u64, generation: MappingGeneration, mut visit: impl FnMut(Backing, GuestRange),
    ) {
        let first = self.find(start).map_or(start, |v| v.start);
        for (_, v) in self.vmas.range(first..end) {
            let mut at = v.start.max(start);
            let end = v.end().min(end);
            while at < end {
                if let Some(run) = self.backing_at(at, end, generation) {
                    let bytes = match run.storage {
                        Storage::Direct(run) => GuestRange { base: run.guest, len: run.backing.len },
                        Storage::Owned { bytes, .. } => bytes,
                    };
                    visit(run, bytes);
                    at = bytes.base + bytes.len;
                } else if v.kind == VmaKind::Direct && v.prot != 0 {
                    let Some(physical) = v.phys.checked_add(at - v.start) else { break; };
                    let Some(next) = self.dmem.range((std::ops::Bound::Excluded(physical), std::ops::Bound::Unbounded)).next()
                        .and_then(|(&physical, _)| v.start.checked_add(physical - v.phys))
                    else { break; };
                    at = next;
                } else {
                    break;
                }
            }
        }
    }

    /// The first byte of [start, end) that `backing_at` cannot cover, with the mapping state behind it. A plain sentence for the one
    /// log line of an `arena_gap` (`backing_gap_report`): no mapping, a reserved or protected-none mapping, a direct mapping over
    /// physical memory that no allocation holds, or a non-direct mapping that has no allocation identity.
    pub(crate) fn first_backing_gap(&self, start: u64, end: u64) -> Option<(u64, String)> {
        let mut at = start;
        while at < end {
            if let Some(run) = self.backing_at(at, end, MappingGeneration(0)) {
                let next = match run.storage {
                    Storage::Direct(run) => run.guest + run.backing.len,
                    Storage::Owned { bytes, .. } => bytes.base + bytes.len,
                };
                at = next.max(at + 1);
                continue;
            }
            let why = match self.find(at) {
                None => "no mapping".to_string(),
                Some(v) if v.kind == VmaKind::Reserved => {
                    format!("reserved range {:#x}..{:#x} '{}'", v.start, v.end(), v.name)
                }
                Some(v) if v.prot == 0 => {
                    format!("{:?} mapping {:#x}..{:#x} '{}' with no protection", v.kind, v.start, v.end(), v.name)
                }
                Some(v) if v.kind == VmaKind::Direct => {
                    let physical = v.phys.saturating_add(at - v.start);
                    match self.dmem.range(..=physical).next_back().filter(|(base, b)| physical < **base + b.size) {
                        None => format!("direct mapping {:#x}..{:#x} '{}' over physical {physical:#x} that no allocation holds",
                            v.start, v.end(), v.name),
                        Some((base, b)) => format!("direct mapping {:#x}..{:#x} '{}' over allocation {base:#x}+{:#x} with lifetime {}",
                            v.start, v.end(), v.name, b.size, b.lifetime),
                    }
                }
                Some(v) => format!("{:?} mapping {:#x}..{:#x} '{}' with no allocation identity", v.kind, v.start, v.end(), v.name),
            };
            return Some((at, why));
        }
        None
    }

    /// An alias can disappear before its Windows write marks are polled.
    /// Keep the old backing invalidation visible to earlier consumers.
    fn note_cpu_unmap(&self, vma: &Vma, generation: u64) {
        use crate::gpu::native_frame::resource::CpuChange;
        if !crate::gpu::native_frame::selected() || vma.prot == 0 { return; }
        self.visit_resource_backing(vma.start, vma.end(), MappingGeneration(generation - 1), |old, _| {
            cell_watch::record(CpuChange::Remapped { old, generation: MappingGeneration(generation) });
        });
    }

    fn record_cpu_port_runs(&self, start: u64, end: u64, generation: u64) {
        let mut next = start;
        self.visit_resource_backing(start, end, MappingGeneration(generation), |run, bytes| {
            cell_watch::lost(next, bytes.base);
            cell_watch::record_port(run);
            next = bytes.base + bytes.len;
        });
        cell_watch::lost(next, end);
    }
}

/// Snapshot the proven Direct and Owned parts under the map lock.
pub(crate) fn resource_backing_runs(generation: u64, bytes: GuestRange) -> Option<Vec<Backing>> {
    use std::sync::atomic::Ordering::Acquire;
    let end = checked_end(bytes).ok()?;
    let mem = MEM.lock();
    if MAP_GEN.load(Acquire) != generation { return None; }
    let mut runs = Vec::new();
    mem.visit_resource_backing(bytes.base, end, MappingGeneration(generation), |run, _| runs.push(run));
    (MAP_GEN.load(Acquire) == generation).then_some(runs)
}

/// One plain sentence for the log when a resource reach has a gap: the first byte no backing run covers and the mapping state
/// behind it, the first unmapped byte of the kernel map (what a partially-resident-texture aperture reads as non-resident), and the
/// map generation now. Takes the map lock once. Never on a frame path that succeeds.
pub(crate) fn backing_gap_report(bytes: GuestRange) -> String {
    use std::sync::atomic::Ordering::Acquire;
    let Ok(end) = checked_end(bytes) else { return "reach overflows the address space".to_string() };
    let mem = MEM.lock();
    let uncovered = match mem.first_backing_gap(bytes.base, end) {
        Some((at, why)) => format!("first uncovered byte {at:#x}: {why}"),
        None => "every byte has backing".to_string(),
    };
    let unmapped = match unmapped_runs_in(&mem.vmas, bytes.base, end).first() {
        Some(&(lo, hi)) => format!("first unmapped span {lo:#x}..{hi:#x}"),
        None => "no unmapped span".to_string(),
    };
    format!("{uncovered}; {unmapped}; map generation {}", MAP_GEN.load(Acquire))
}

/// The command an alias check runs for, as the queue number and the queue's packet number (the key's two halves), or None when the caller
/// has not said. Set by `with_alias_command` around a plan call; read only when a `resource_alias_unproven` line is printed.
thread_local! {
    static ALIAS_COMMAND: std::cell::Cell<Option<(u32, u64)>> = const { std::cell::Cell::new(None) };
}

/// Run `work` with `at` (queue, packet number) as the command the `alias_unproven` lines of this thread name. Restores the previous value.
/// Cost: two thread-local cell writes per call; the caller makes one call per plan, not one per check.
pub(crate) fn with_alias_command<T>(at: Option<(u32, u64)>, work: impl FnOnce() -> T) -> T {
    struct Restore(Option<(u32, u64)>);
    impl Drop for Restore {
        fn drop(&mut self) { ALIAS_COMMAND.set(self.0); }
    }
    let _restore = Restore(ALIAS_COMMAND.replace(at));
    work()
}

/// A command key (`At::cmd`: the queue in the bits above the 40-bit packet number) as the queue and packet number; None for the
/// "no command" key.
pub(crate) fn alias_command_of_key(key: u64) -> Option<(u32, u64)> {
    (key != u64::MAX).then(|| ((key >> 40) as u32, key & ((1 << 40) - 1)))
}

/// The refusal name `resource_alias_unproven` with one capped line that says which site took it (live run: which of the many sites refused
/// q48 #17). `at` is the command when the site knows it (else the thread's `with_alias_command`, else unknown, printed `q? #?`); `storage`
/// and `range` are built only when the line prints. Refusal path only: nothing is counted or printed when no check refuses. The cap is per
/// site (12 lines), so one busy site does not hide the others.
pub(crate) fn alias_unproven(
    site: &'static str, at: Option<(u32, u64)>, storage: impl FnOnce() -> String, range: impl FnOnce() -> String,
) -> &'static str {
    static LINES: Mutex<Vec<(&'static str, u32)>> = Mutex::new(Vec::new());
    if !alias_line_open(&mut LINES.lock(), site) { return "resource_alias_unproven"; }
    let line = alias_unproven_text(site, at.or_else(|| ALIAS_COMMAND.get()), &storage(), &range());
    crate::info!("{line}");
    "resource_alias_unproven"
}

/// Whether the site may print one more line (12 per site), counting it.
fn alias_line_open(lines: &mut Vec<(&'static str, u32)>, site: &'static str) -> bool {
    let at = match lines.iter().position(|(name, _)| *name == site) {
        Some(at) => at,
        None => { lines.push((site, 0)); lines.len() - 1 }
    };
    let count = &mut lines[at].1;
    if *count >= 12 { return false; }
    *count += 1;
    true
}

/// The text of one `alias_unproven` line. The command is `gfx #<n>` for the graphics queue, `q<queue> #<n>` for another, `q? #?` unknown.
fn alias_unproven_text(site: &str, at: Option<(u32, u64)>, storage: &str, range: &str) -> String {
    let command = match at {
        Some((queue, seq)) if queue & 0xFFFF == 0xFFFF => format!("gfx #{seq}"),
        Some((queue, seq)) => format!("q{queue} #{seq}"),
        None => "q? #?".to_string(),
    };
    format!("NFRAME LIVE alias_unproven site={site} {command} storage={storage} range={range}")
}

fn storage_kind(storage: Storage) -> &'static str {
    match storage { Storage::Direct(_) => "direct", Storage::Owned { .. } => "owned" }
}

/// Return every other view of these proven runs in the same map snapshot.
/// Owned allocations have one view. Every other mapping of the physical bytes of a Direct run is a view, and every run it has there is
/// an alias of the source, whatever its offset, length, contiguity, lifetime or exposure (n20xq item 1): a PC engine tracks aliased
/// memory conservatively, so a write through one view cuts and blocks every view that can meet the bytes, and a read through another view
/// waits on those writers. This is the same set `resolve::aliases_in_map` gives. The one refusal left is a record that contradicts the
/// kernel's map: a view run that lies outside the physical bytes of the run it was found for, or a source that is not Direct but has views.
pub(crate) fn resource_backing_aliases(generation: u64, runs: &[Backing]) -> Result<Vec<Backing>, &'static str> {
    // The refusal line is printed after the map lock is let go.
    use std::sync::atomic::Ordering::Acquire;
    let (why, site) = {
        let mem = MEM.lock();
        let moved = || -> AliasRefusal { ("cpu_write_mapping_changed", None) };
        if MAP_GEN.load(Acquire) != generation { moved() } else {
            match backing_aliases_locked(&mem, generation, runs) {
                Ok(aliases) if MAP_GEN.load(Acquire) == generation => return Ok(aliases),
                Ok(_) => moved(),
                Err(refused) => refused,
            }
        }
    };
    let Some((site, source, view)) = site else { return Err(why) };
    let lifetime = |b: Backing| match b.storage { Storage::Direct(run) => run.backing.lifetime, Storage::Owned { lifetime, .. } => lifetime };
    Err(alias_unproven(
        site, None,
        || format!("{}+{}", storage_kind(source.storage), view.map_or("none", |view| storage_kind(view.storage))),
        || {
            let a = source.guest_range();
            match view {
                Some(view) => {
                    let b = view.guest_range();
                    format!("{:#x}+{:#x}/{:#x}+{:#x} allocation={}/{} lifetime={}/{}", a.base, a.len, b.base, b.len,
                        source.allocation, view.allocation, lifetime(source), lifetime(view))
                }
                None => format!("{:#x}+{:#x} allocation={} lifetime={}", a.base, a.len, source.allocation, lifetime(source)),
            }
        },
    ))
}

/// One refusal of `resource_backing_aliases`: its name and, for `resource_alias_unproven`, the site, the source run and the other view
/// (None when the view has no backing).
type AliasRefusal = (&'static str, Option<(&'static str, Backing, Option<Backing>)>);

fn backing_aliases_locked(mem: &MemState, generation: u64, runs: &[Backing]) -> Result<Vec<Backing>, AliasRefusal> {
    let moved: AliasRefusal = ("cpu_write_mapping_changed", None);
    let mut aliases = Vec::new();
    for &source in runs {
        let bytes = source.guest_range();
        let map = MappingGeneration(generation);
        let (current, views) = mem.cpu_write_views(bytes, map).map_err(|why| (why, None))?;
        if source.mapping() != map || current.allocation != source.allocation || current.storage != source.storage {
            return Err(moved);
        }
        for (view, offset) in views.into_iter().filter(|(view, _)| *view != bytes) {
            let original = GuestRange { base: bytes.base + offset, len: view.len };
            let clipped = source.clip(original).map_err(|why| (why, None))?;
            let Storage::Direct(want) = clipped.storage else {
                return Err(("resource_alias_unproven", Some(("mem.backing_aliases.owned_source", source, None))));
            };
            let end = checked_end(view).map_err(|why| (why, None))?;
            // Every run the other mapping has over these physical bytes is an alias (split at the mapping's and the allocations' edges, as
            // the map gives them), carried with the source's own mark and watch. A run of another lifetime or exposure is kept: it shares
            // the bytes, so a write through one reaches the other.
            let mut contradiction = None;
            mem.visit_resource_backing(view.base, end, map, |alias, _| match alias.storage {
                Storage::Direct(got) if inside_physical(want, got) => {
                    aliases.push(Backing { mark: source.mark, watch: source.watch, ..alias });
                }
                _ => {
                    contradiction.get_or_insert(alias);
                }
            });
            if let Some(alias) = contradiction {
                return Err(("resource_alias_unproven", Some(("mem.backing_aliases.view_outside_source", clipped, Some(alias)))));
            }
        }
    }
    Ok(aliases)
}

/// Whether the physical bytes of `got` lie inside those of `want`: the one fact a view run found for a source run must keep, whatever
/// else differs. A run that does not is a record that contradicts the kernel's map.
fn inside_physical(want: BackingRun, got: BackingRun) -> bool {
    let end = |run: BackingRun| run.backing.physical.checked_add(run.backing.len);
    got.backing.physical >= want.backing.physical && matches!((end(got), end(want)), (Some(g), Some(w)) if g <= w)
}

impl BackingRun {
    pub(crate) fn end(self) -> u64 { self.guest + self.backing.len }

    pub(crate) fn covering(self, lo: u64, hi: u64) -> Option<DirectBacking> {
        if lo < self.guest || hi > self.end() || lo >= hi { return None }
        Some(DirectBacking { physical: self.backing.physical + lo - self.guest, len: hi - lo, ..self.backing })
    }
}

/// Snapshot all requested direct runs under one kernel map lock. Unmapped
/// and non-direct addresses have no run. Split at both VMA and allocation edges.
pub(crate) fn direct_backing_runs(generation: u64, ranges: &[(u64, u64)]) -> Option<Vec<BackingRun>> {
    let mem = MEM.lock();
    let at = || MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
    if at() != generation { return None }
    let mut runs = Vec::new();
    for &(lo, hi) in ranges {
        if lo >= hi { continue }
        let first_vma = mem.vmas.range(..=lo).next_back().map_or(lo, |(&a, _)| a);
        for v in mem.vmas.range(first_vma..hi).filter(|(_, v)| v.end() > lo && v.kind == VmaKind::Direct && v.prot != 0)
            .map(|(_, v)| v)
        {
            let min = lo.max(v.start);
            let max = hi.min(v.end());
            let phys_lo = v.phys.checked_add(min - v.start)?;
            let phys_hi = v.phys.checked_add(max - v.start)?;
            let first = mem.dmem.range(..=phys_lo).next_back().map_or(phys_lo, |(&b, _)| b);
            for (&base, block) in mem.dmem.range(first..phys_hi) {
                let a = base.max(phys_lo);
                let b = (base + block.size).min(phys_hi);
                if a >= b || block.lifetime == 0 { continue }
                runs.push(BackingRun {
                    guest: min + (a - phys_lo),
                    backing: DirectBacking {
                        physical: a, len: b - a, lifetime: block.lifetime, exposure: block.image_exposure,
                    },
                    writer_protected: !block.image_writer_unproven,
                });
            }
        }
    }
    runs.sort_unstable_by_key(|r| r.guest);
    (at() == generation).then_some(runs)
}

/// Query just the requested range from the kernel's actual mapping table.
pub(crate) fn direct_backing(start: u64, end: u64) -> Option<DirectBacking> {
    MEM.lock().direct_backing(start, end)
}

pub(crate) fn direct_backing_current(backing: DirectBacking) -> bool {
    MEM.lock().direct_lifetime(backing.physical, backing.len) == Some((backing.lifetime, backing.exposure, true))
}

/// A section has a writable import alias, even if its guest view is
/// read-only. A bridge can add another alias without changing MAP_GEN.
/// Mixed mappings create such aliases only for their view windows.
pub(crate) fn has_writable_import_alias(lo: u64, hi: u64) -> bool {
    crate::sections::on() || views_on() && window_pieces(lo, hi).any(|(a, _)| view_window(a))
}

/// `direct_backing_current` of every entry under ONE `MEM` lock (fixlive5d: the DCC fills a live store carries are re-judged together at a flip).
pub(crate) fn direct_backings_current(backings: &[DirectBacking]) -> Vec<bool> {
    MEM.lock().backings_current(backings)
}

/// Parts of one previously proven backing that kept their writer proof.
pub(crate) fn direct_backing_protected_parts(backing: DirectBacking) -> Vec<(u64, u64)> {
    MEM.lock().backing_protected_parts(backing)
}

pub(crate) fn direct_backing_survived(backing: DirectBacking) -> bool {
    MEM.lock().direct_lifetime(backing.physical, backing.len).is_some_and(|(lifetime, exposure, exclusive)| {
        exclusive && lifetime == backing.lifetime
            && (backing.exposure..=backing.exposure.saturating_add(1)).contains(&exposure)
    })
}

pub struct MemState {
    pub vmas: BTreeMap<u64, Vma>,
    pub dmem: BTreeMap<u64, DmemBlock>,
    pub flexible_used: u64,
    // One identity per non-Direct allocation. Split VMAs share the original base.
    owned: BTreeMap<u64, OwnedAllocation>,
    // H and J use this one table under MEM for mapping changes and GPU uses.
    pub(crate) allocation_lifetimes: crate::gpu::native_frame::cpu_writes::Allocations,
    internal_cursor: u64,
    mapped_without_direct_alloc: bool,
}

/// Direct-memory mappings whose contents live with the physical pages on the
/// console but with the virtual pages here (diagnostics): `in_place` maps the
/// same physical pages again over their own mapping (we zero them), `moved`
/// maps physical pages last mapped at another address (their data stays
/// there). `released`: physical start -> (address, size) of unmapped ranges.
struct RemapStats {
    in_place: u64,
    in_place_bytes: u64,
    moved: u64,
    moved_bytes: u64,
    logged: u32,
    released: BTreeMap<u64, (u64, u64)>,
}

static REMAP: Mutex<RemapStats> = Mutex::new(RemapStats { in_place: 0, in_place_bytes: 0, moved: 0, moved_bytes: 0, logged: 0, released: BTreeMap::new() });

/// `readable_span` calls and cache misses (diagnostics). Calls are counted
/// per thread and added here every SPAN_CALLS_BATCH (one shared counter
/// bumped by every recording thread ~2.3 million times per second was
/// 0.5-1% of their busy samples, run 20261013-115322).
static SPAN_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const SPAN_CALLS_BATCH: u32 = 1024;
static SPAN_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Per-thread span caches found full by a miss (`readable_span`).
static SPAN_FULL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// One status line (diagnostics).
/// Contents of unmapped direct memory kept with its physical pages
/// (`DS_PHYS_CARRY=1`). On the console a physical page keeps its data while
/// unmapped and shows it wherever it is mapped next; here a mapping's pages
/// are private to its addresses, so the title's remaps of physical memory to
/// new addresses (~27k per tour, 8 GB, mostly `sceKernelBatchMap`) arrived
/// zeroed. Unmapping parks the non-zero 4 KiB pages by physical address
/// (`park`), the next mapping of them copies them in (`unpark`), releasing
/// the physical memory drops them (`drop_parked`).
static PARKED: Mutex<BTreeMap<u64, Box<[u8]>>> = Mutex::new(BTreeMap::new());
/// [pages parked, zero pages left out, pages copied into a new mapping,
/// pages dropped by releases, bytes held, pages not parked (cap)].
pub static PARK_STATS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
/// Most bytes kept parked.
const PARK_CAP: u64 = 4 << 30;
/// Direct mappings whose address, size and physical offset are all 64 KiB
/// aligned, 16 KiB aligned, or neither.
static MAP_ALIGN: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
const PARK_PAGE: u64 = 4096;

/// `DS_PHYS_CARRY=1`: unmapped direct memory keeps its contents (`PARKED`).
pub fn phys_carry() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_is("DS_PHYS_CARRY", "1"))
}

/// Parks the non-zero pages of the direct mapping [va, va+size) of physical
/// `phys` (before its pages are decommitted).
fn park(va: u64, phys: u64, size: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if !os_readable(va, size) {
        return;
    }
    let mut g = PARKED.lock();
    let mut off = 0;
    while off < size {
        let page = unsafe { std::slice::from_raw_parts((va + off) as *const u64, (PARK_PAGE / 8) as usize) };
        let key = phys + off;
        if page.iter().all(|&w| w == 0) {
            if g.remove(&key).is_some() {
                PARK_STATS[4].fetch_sub(PARK_PAGE, Relaxed);
            }
            PARK_STATS[1].fetch_add(1, Relaxed);
        } else if PARK_STATS[4].load(Relaxed) + PARK_PAGE > PARK_CAP && !g.contains_key(&key) {
            PARK_STATS[5].fetch_add(1, Relaxed);
        } else {
            let bytes = unsafe { std::slice::from_raw_parts((va + off) as *const u8, PARK_PAGE as usize) };
            if g.insert(key, bytes.into()).is_none() {
                PARK_STATS[4].fetch_add(PARK_PAGE, Relaxed);
            }
            PARK_STATS[0].fetch_add(1, Relaxed);
        }
        off += PARK_PAGE;
    }
}

/// Copies the parked pages of physical [phys, phys+size) into the new
/// direct mapping at `va` (protection `prot`), and forgets them.
fn unpark(va: u64, phys: u64, size: u64, prot: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut g = PARKED.lock();
    let keys: Vec<u64> = g.range(phys..phys + size).map(|(k, _)| *k).collect();
    if keys.is_empty() {
        return;
    }
    let writable = matches!(win_prot(prot), PAGE_READWRITE | PAGE_EXECUTE_READWRITE);
    let mut old = 0u32;
    if !writable {
        for (a, e) in host_pieces(va, va + size) {
            unsafe { VirtualProtect(a as _, (e - a) as usize, PAGE_READWRITE, &mut old) };
        }
    }
    let mut copied: Vec<u64> = Vec::with_capacity(keys.len());
    for k in keys {
        if let Some(b) = g.remove(&k) {
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), (va + (k - phys)) as *mut u8, PARK_PAGE as usize) };
            PARK_STATS[4].fetch_sub(PARK_PAGE, Relaxed);
            PARK_STATS[2].fetch_add(1, Relaxed);
            copied.push(va + (k - phys));
        }
    }
    // The pages the port copied into the new mapping: one event per run of adjacent ones.
    kernel_fill::note_pages(&copied, PARK_PAGE);
    if !writable {
        for (a, e) in host_pieces(va, va + size) {
            unsafe { VirtualProtect(a as _, (e - a) as usize, win_prot(prot), &mut old) };
        }
    }
}

/// Forgets the parked pages of released physical [start, end).
fn drop_parked(start: u64, end: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut g = PARKED.lock();
    let keys: Vec<u64> = g.range(start..end).map(|(k, _)| *k).collect();
    for k in keys {
        g.remove(&k);
        PARK_STATS[4].fetch_sub(PARK_PAGE, Relaxed);
        PARK_STATS[3].fetch_add(1, Relaxed);
    }
}

/// A mapping's access class from the title's protection bits: "CPU+GPU",
/// "GPU only" (no CPU bit: the title's CPU code cannot touch it), "CPU only"
/// or "none".
pub fn prot_class(prot: u32) -> &'static str {
    match (prot & 7 != 0, prot & (PROT_GPU_READ | PROT_GPU_WRITE) != 0) {
        (true, true) => "CPU+GPU",
        (false, true) => "GPU only",
        (true, false) => "CPU only",
        (false, false) => "none",
    }
}

/// The title's protection bits of the mapping holding `a` (None: unmapped).
pub fn prot_at(a: u64) -> Option<u32> {
    MEM.lock().find(a).filter(|v| v.kind != VmaKind::Reserved).map(|v| v.prot)
}

/// What `gpu_write_class` found for a guest range (a read-only census of the title's own prot bits; count only).
/// Unreadable* never mean yes. Precedence when several apply: unreadable, unmapped, refused kind, born, gpu write, alias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GpuWriteClass {
    /// Empty or overflowing range.
    UnreadableRange,
    /// `MEM.try_lock()` failed.
    UnreadableLock,
    /// A Flexible piece with more than one alias slot, or a Direct piece whose physical range overflows.
    UnreadableAlias,
    /// Some byte is in no mapping or in a Reserved one.
    Unmapped,
    /// Some piece is a Module or Internal mapping or a file mmap (their prot is ours, not the title's).
    RefusedKind,
    /// Some piece was born after `arm_flip`.
    Born,
    /// Some piece has `PROT_GPU_WRITE`.
    GpuWrite,
    /// A Direct piece's physical range overlaps another Direct mapping with `PROT_GPU_WRITE`.
    AliasGpuWrite,
    NoGpuWrite,
}

/// `gpu_write_class_in` over the live table, without waiting for the lock.
pub(crate) fn gpu_write_class(lo: u64, hi: u64, arm_flip: u64) -> GpuWriteClass {
    match MEM.try_lock() {
        Some(g) => gpu_write_class_in(&g.vmas, lo, hi, arm_flip),
        None => GpuWriteClass::UnreadableLock,
    }
}

/// Walks every piece of `[lo, hi)` in `vmas` (read only) and classifies the range.
pub(crate) fn gpu_write_class_in(vmas: &BTreeMap<u64, Vma>, lo: u64, hi: u64, arm_flip: u64) -> GpuWriteClass {
    use GpuWriteClass as C;
    if lo >= hi {
        return C::UnreadableRange;
    }
    let (mut unreadable, mut unmapped, mut refused, mut born, mut gpu, mut alias) = (false, false, false, false, false, false);
    let mut at = lo;
    while at < hi {
        let Some(v) = vmas.range(..=at).next_back().map(|(_, v)| v).filter(|v| at < v.end() && v.kind != VmaKind::Reserved) else {
            unmapped = true;
            at = vmas.range(at + 1..).next().map_or(hi, |(s, _)| *s).min(hi);
            continue;
        };
        let end = v.end().min(hi);
        refused |= matches!(v.kind, VmaKind::Module | VmaKind::Internal) || v.name == "mmap-file";
        born |= v.born > arm_flip;
        gpu |= v.prot & PROT_GPU_WRITE != 0;
        match v.kind {
            VmaKind::Flexible => unreadable |= v.slots.count_ones() > 1,
            VmaKind::Direct => match v.phys.checked_add(at - v.start).and_then(|p| Some((p, p.checked_add(end - at)?))) {
                Some((p_lo, p_end)) => {
                    alias |= vmas.values().any(|o| o.kind == VmaKind::Direct && o.start != v.start && o.prot & PROT_GPU_WRITE != 0
                        && o.phys < p_end && p_lo < o.phys.saturating_add(o.size));
                }
                None => unreadable = true,
            },
            _ => {}
        }
        at = end;
    }
    if unreadable { C::UnreadableAlias } else if unmapped { C::Unmapped } else if refused { C::RefusedKind }
    else if born { C::Born } else if gpu { C::GpuWrite } else if alias { C::AliasGpuWrite } else { C::NoGpuWrite }
}

impl VmaKind {
    /// The byte a saved map table holds for the kind (`MapRec::kind`): the order of the enum.
    pub fn code(self) -> u8 {
        match self {
            VmaKind::Reserved => 0,
            VmaKind::Direct => 1,
            VmaKind::Flexible => 2,
            VmaKind::Module => 3,
            VmaKind::Internal => 4,
        }
    }

    /// The kind a saved byte names; None for a byte no kind has (a reader refuses it).
    pub fn from_code(c: u8) -> Option<VmaKind> {
        Some(match c {
            0 => VmaKind::Reserved,
            1 => VmaKind::Direct,
            2 => VmaKind::Flexible,
            3 => VmaKind::Module,
            4 => VmaKind::Internal,
            _ => return None,
        })
    }
}

/// `MapRec::flags` bit 0: the mapping is a file map (its name is "mmap-file"; `gpu_write_class_in` refuses it as ours, not the title's).
pub const MAP_FLAG_FILE: u8 = 1;
/// `MapRec::flags` bit 1: the reservation of memory this process held at its start (`HOST_HOLE_NAME`), not the title's.
pub const MAP_FLAG_HOST_HOLE: u8 = 2;
/// `MapRec::flags` bit 2: `prot` has bits other than the five the kernel acts on (`PROT_*`); kept whole and named.
pub const MAP_FLAG_EXTRA_PROT: u8 = 4;
/// Every protection bit the kernel acts on (`win_prot`, `gpu_write_class_in`).
pub const PROT_KNOWN: u32 = PROT_CPU_READ | PROT_CPU_WRITE | PROT_CPU_EXEC | PROT_GPU_READ | PROT_GPU_WRITE;

/// One run of the kernel's own mapping table, as a save holds it (`map_snapshot`): the values the title's map calls gave
/// `MemState::map`, unchanged. The save tool interprets nothing: `prot` is the title's word whole, `kind` the kernel's kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MapRec {
    pub start: u64,
    pub size: u64,
    /// The physical offset of a Direct mapping (`Vma::phys`); as the table holds it for the others.
    pub phys: u64,
    pub prot: u32,
    pub mtype: i32,
    /// `VmaKind::code`.
    pub kind: u8,
    /// `MAP_FLAG_*`.
    pub flags: u8,
}

impl MapRec {
    pub fn end(&self) -> u64 {
        self.start + self.size
    }
}

/// The mapping table `vmas` as sorted, disjoint runs: reserved ranges and every mapping, merged where two neighbours that touch
/// agree in kind, protection, memory type and flags (and are physically contiguous for Direct memory, equal in `phys` for the
/// rest). Unmapped gaps stay gaps. Pure; one pass over the table.
pub fn map_snapshot_in(vmas: &BTreeMap<u64, Vma>) -> Vec<MapRec> {
    let mut out: Vec<MapRec> = Vec::with_capacity(vmas.len());
    for v in vmas.values().filter(|v| v.size != 0) {
        let mut flags = 0u8;
        if v.name == "mmap-file" {
            flags |= MAP_FLAG_FILE;
        }
        if v.kind == VmaKind::Reserved && v.name == HOST_HOLE_NAME {
            flags |= MAP_FLAG_HOST_HOLE;
        }
        if v.prot & !PROT_KNOWN != 0 {
            flags |= MAP_FLAG_EXTRA_PROT;
        }
        let r = MapRec { start: v.start, size: v.size, phys: v.phys, prot: v.prot, mtype: v.mtype, kind: v.kind.code(), flags };
        if let Some(l) = out.last_mut() {
            let phys_ok = if r.kind == VmaKind::Direct.code() { l.phys.checked_add(l.size) == Some(r.phys) } else { l.phys == r.phys };
            if l.end() == r.start && l.kind == r.kind && l.prot == r.prot && l.mtype == r.mtype && l.flags == r.flags && phys_ok {
                l.size += r.size;
                continue;
            }
        }
        out.push(r);
    }
    out
}

/// The mapping table now and the generation (`MAP_GEN`) it is of, read under one `MEM` lock (the generation is bumped inside it):
/// what the save tool takes once per saved frame, at the hold.
pub fn map_snapshot() -> (u64, Vec<MapRec>) {
    let g = MEM.lock();
    let generation = MAP_GEN.load(std::sync::atomic::Ordering::SeqCst);
    (generation, map_snapshot_in(&g.vmas))
}

/// What the kernel changed in the guest mapping table. Protection and host
/// writes preserve physical offsets, including ranges spanning several VMAs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapOperation {
    Map { kind: VmaKind, prot: u32, physical: Option<u64> },
    Unmap,
    ProtectBegin,
    Protect { prot: u32, end: u64 },
    HostWrite,
}

/// One publication on the existing map generation clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MapChange {
    pub generation: u64,
    pub start: u64,
    pub end: u64,
    /// None is a range-only record from an older save.
    pub operation: Option<MapOperation>,
}

impl MapChange {
    pub fn range(self) -> (u64, u64, u64) {
        (self.generation, self.start, self.end)
    }
}

fn changes_since_in<T>(
    log: &std::collections::VecDeque<MapChange>, now: u64, generation: u64,
    keep: usize, project: impl Fn(MapChange) -> T,
) -> Option<Vec<T>> {
    // The caller reads the generation under CHANGES, and each bump stores one
    // entry. Index the contiguous suffix to avoid scanning its older prefix.
    let count = usize::try_from(now.checked_sub(generation)?).ok()?;
    if count > keep {
        return None;
    }
    let start = log.len().checked_sub(count)?;
    let mut out = Vec::with_capacity(count);
    for (index, entry) in log.range(start..).enumerate() {
        // A recreated or discontinuous map history must fail closed, even if
        // its retained length happens to match the requested interval.
        if entry.generation != generation + index as u64 + 1 {
            return None;
        }
        out.push(project(*entry));
    }
    Some(out)
}

/// The short range-only view for checking an existing image snapshot.
pub fn changes_since(generation: u64) -> Option<(u64, Vec<(u64, u64, u64)>)> {
    changes_since_with(generation, CHANGES_KEEP, MapChange::range)
}

/// The longer, exact history for sparse submission polls. A missed poll
/// otherwise refreshes every followed image, including dense depth images.
pub(crate) fn sparse_poll_changes_since(generation: u64) -> Option<(u64, Vec<(u64, u64, u64)>)> {
    changes_since_with(generation, SPARSE_CHANGES_KEEP, MapChange::range)
}

/// The save holds the guest here. Taking MEM before CHANGES also guarantees
/// that an in-flight protect writer has published its final prefix.
pub fn map_changes_since(generation: u64) -> Option<(u64, Vec<MapChange>)> {
    let _mem = MEM.lock();
    changes_since_with(generation, CHANGES_KEEP, |entry| entry)
}

fn changes_since_with<T>(generation: u64, keep: usize, project: impl Fn(MapChange) -> T) -> Option<(u64, Vec<T>)> {
    let c = CHANGES.read();
    let now = MAP_GEN.load(std::sync::atomic::Ordering::SeqCst);
    changes_since_in(&c, now, generation, keep, project).map(|v| (now, v))
}

/// The memory type the title allocated the direct memory under `a` with
/// (None: unmapped or not direct memory).
pub fn mtype_at(a: u64) -> Option<i32> {
    let g = MEM.lock();
    let v = g.find(a).filter(|v| v.kind == VmaKind::Direct)?;
    let phys = v.phys + (a - v.start);
    g.dmem.range(..=phys).next_back().filter(|(s, b)| phys < **s + b.size).map(|(_, b)| b.mtype)
}

/// Guest mappings by kind, access class and memory type (MiB, mappings;
/// status report). The memory type is the one the title asked for (direct
/// memory: `sceKernelAllocateDirectMemory`'s), which says how it means to
/// use the memory (CPU-cached for what the CPU reads back, GPU-cached or
/// write-combined for GPU work).
pub fn prot_census() -> String {
    let g = MEM.lock();
    let mut m: std::collections::BTreeMap<(String, &'static str, i32), (u64, u64)> = std::collections::BTreeMap::new();
    for v in g.vmas.values() {
        if v.kind == VmaKind::Reserved {
            continue;
        }
        let e = m.entry((format!("{:?}", v.kind), prot_class(v.prot), v.mtype)).or_insert((0, 0));
        e.0 += v.size;
        e.1 += 1;
    }
    // Direct memory by the type the title allocated it with.
    let mut types: std::collections::BTreeMap<i32, (u64, u64)> = std::collections::BTreeMap::new();
    for b in g.dmem.values() {
        let e = types.entry(b.mtype).or_insert((0, 0));
        e.0 += b.size;
        e.1 += 1;
    }
    drop(g);
    let dm: Vec<String> = types.iter().map(|(t, (b, n))| format!("type {t} {} MiB ({n})", b >> 20)).collect();
    let parts: Vec<String> = m.iter().map(|((k, c, t), (b, n))| format!("{k} {c} type {t} {} MiB ({n})", b >> 20)).collect();
    format!("    direct memory by the type the title allocated it with: {}\n", dm.join(", "))
        + &format!("    guest mappings by kind, the title's access bits and memory type: {}\n", parts.join(", "))
}

pub fn remap_status() -> String {
    let r = REMAP.lock();
    let o = std::sync::atomic::Ordering::Relaxed;
    let carry = if phys_carry() {
        let v: Vec<u64> = PARK_STATS.iter().map(|c| c.load(o)).collect();
        format!(
            "; contents carried (DS_PHYS_CARRY): {} pages parked ({} zero left out), {} copied into later mappings, {} dropped by releases, {} MiB held, {} not parked (cap)",
            v[0],
            v[1],
            v[2],
            v[3],
            v[4] >> 20,
            v[5]
        )
    } else {
        String::new()
    };
    format!(
        "    direct memory remaps: {} in place ({} MiB, zeroed here), {} of pages last mapped elsewhere ({} MiB, contents not carried); mapping changes {}; readable-range checks {} ({} cache misses, {} with the cache full, {} served by the shared runs); decommits deferred under GPU imports {} ({} MiB; {} done later, {} mapped again first, {} waiting)\n",
        r.in_place,
        r.in_place_bytes >> 20,
        r.moved,
        r.moved_bytes >> 20,
        MAP_GEN.load(o),
        SPAN_CALLS.load(o),
        SPAN_MISSES.load(o),
        SPAN_FULL.load(o),
        SPAN_SHARED_HITS.load(o),
        DEFERRED_STATS[0].load(o),
        DEFERRED_STATS[3].load(o) >> 20,
        DEFERRED_STATS[1].load(o),
        DEFERRED_STATS[2].load(o),
        DEFERRED_LEN.load(o)
    )
    .replace(
        " waiting)\n",
        &format!(
            " waiting){carry}; direct mappings aligned to 64 KiB {}, to 16 KiB {}, less {}; other mappings {}, {}, {}{}\n",
            MAP_ALIGN[0].load(o),
            MAP_ALIGN[1].load(o),
            MAP_ALIGN[2].load(o),
            MAP_ALIGN[3].load(o),
            MAP_ALIGN[4].load(o),
            MAP_ALIGN[5].load(o),
            if mixed() { format!("; {}", mixed_state()) } else { String::new() }
        ),
    )
}

/// Incremented whenever guest mappings or their protections change (inside
/// the MEM lock): per-thread caches of readable ranges are valid for one
/// value (`readable_span`).
pub static MAP_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The latest mapping changes: (generation it made, start, end), oldest
/// first. A thread's cached readable runs that no change since its
/// generation touched stay valid: the title's texture streaming remaps
/// 64 KiB pieces many times per second, and every change used to empty
/// every command processor's cache (`readable_span` was ~12% of the
/// graphics thread's busy samples, run 20261011-111123).
static CHANGES: parking_lot::RwLock<std::collections::VecDeque<MapChange>> = parking_lot::RwLock::new(std::collections::VecDeque::new());
// Keep the CPU caches, snapshot proofs and save format at their original lookback.
const CHANGES_KEEP: usize = 256;
const SPARSE_CHANGES_KEEP: usize = 8192;

fn oldest_short_change(log: &std::collections::VecDeque<MapChange>) -> Option<&MapChange> {
    log.get(log.len().saturating_sub(CHANGES_KEEP))
}

fn observe_memory_lifetime(op: u64, generation: u64, base: u64, bytes: u64, backing: u64) {
    obs::emit(obs::Tag::Lifetime, 0, [op, obs::U, generation, base, bytes, obs::U, backing, obs::U]);
}

/// Notes a mapping change of [start, end) (inside the MEM lock). Every change of the guest map reaches it (`mapsites` lists them).
fn bump_gen(start: u64, end: u64, operation: MapOperation) -> (u64, bool) {
    let mut c = CHANGES.write();
    let generation = MAP_GEN.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
    if c.len() >= SPARSE_CHANGES_KEEP {
        c.pop_front();
    }
    c.push_back(MapChange { generation, start, end, operation: Some(operation) });
    crate::gpu::native_pass::mapping_changed(generation, start, end);
    drop(c);
    // The held-copy table learns of the change from this call (`copyfresh::mapchange`): one insert, once per call. A split of one
    // view with its contents kept (`split_at`, `section_split`) does not come here and raises nothing.
    crate::gpu::native_frame::copyfresh::note_protection_change(start, end.saturating_sub(start));
    let observed = obs::history(obs::group::RESOURCES);
    if observed {
        observe_memory_lifetime(publication::MAPPING_CHANGE, generation, start, end - start, obs::U);
    }
    if let Some(p) = (!crate::gpu::native_frame::selected()).then(|| crate::gpu::fe2::traced(start, end)).flatten() {
        crate::gpu::fe2::trace_event(p, &format!("a mapping change over it: {start:#x}..{end:#x} (generation {generation})"));
    }
    (generation, observed)
}

/// Brings a thread's cached runs from generation `from` to `to`: drops the
/// runs a change in between touched; false when the changes are not all
/// known any more (the caller empties the cache).
fn revalidate(runs: &mut Vec<(u64, u64, bool)>, from: u64, to: u64) -> bool {
    if from == u64::MAX {
        return false;
    }
    // (Read by every recording thread after each change: shared, and only
    // the entries after `from`, newest first: generations rise along it.)
    let c = CHANGES.read();
    if oldest_short_change(&c).is_none_or(|entry| entry.generation > from + 1) {
        return false;
    }
    for entry in c.iter().rev() {
        let (g, s, e) = entry.range();
        if g <= from {
            break;
        }
        if g <= to {
            runs.retain(|&(rs, re, _)| e <= rs || re <= s);
        }
    }
    true
}

thread_local! {
    /// This thread's recently found mappings (`vma_bounds`): [start, end),
    /// sorted and disjoint, valid for one MAP_GEN value.
    static VMAS: std::cell::RefCell<(u64, Vec<(u64, u64)>)> = const { std::cell::RefCell::new((u64::MAX, Vec::new())) };
}

/// Mappings cached per thread (`vma_bounds`).
const VMA_CACHED: usize = 256;

/// The guest mapping holding `a`: start, size, name (diagnostics: takes the
/// mapping table's lock).
pub fn vma_label(a: u64) -> Option<(u64, u64, String)> {
    MEM.lock().find(a).map(|v| (v.start, v.size, v.name.clone()))
}

/// [start, end) of the guest mapping holding `a` as the mapping table has
/// it (None in a gap or a reservation), from a per-thread cache while the
/// table has not changed since (`tune vma_cache`: the GPU executors look up
/// every range of a GPU-resolved command's chains and every unsized
/// binding, and the table's lock is shared with the title's threads).
pub fn vma_bounds(a: u64) -> Option<(u64, u64)> {
    let generation = MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
    let hit = VMAS.with(|c| {
        let mut c = c.borrow_mut();
        if c.0 != generation {
            c.0 = generation;
            c.1.clear();
            return None;
        }
        let i = c.1.partition_point(|r| r.0 <= a);
        i.checked_sub(1).map(|i| c.1[i]).filter(|r| a < r.1)
    });
    if hit.is_some() {
        return hit;
    }
    let found = {
        let st = MEM.lock();
        st.find(a).filter(|v| v.kind != VmaKind::Reserved).map(|v| (v.start, v.end()))
    };
    if let Some((s, e)) = found {
        VMAS.with(|c| {
            let mut c = c.borrow_mut();
            if c.0 != generation {
                c.0 = generation;
                c.1.clear();
            }
            c.1.retain(|r| r.1 <= s || e <= r.0);
            if c.1.len() >= VMA_CACHED {
                c.1.clear();
            }
            let i = c.1.partition_point(|r| r.0 < s);
            c.1.insert(i, (s, e));
        });
    }
    found
}

/// Cached runs per thread, all cleared when full (512 with one evicted at a
/// time and a last-hit check were level in replay A/Bs: FINDINGS.md 2026-10-29).
const READABLE_RUNS: usize = 64;

/// The runs the threads' misses found (`readable_span`), shared: [start,
/// end) and readability, sorted and disjoint, for one
/// MAP_GEN value (carried over changes by `revalidate`, as the threads' own
/// are). Written under the MEM lock; read without it, as a thread's own
/// cache is (a change right after the generation was read is seen by the
/// next call). Every recording thread misses the runs a change dropped, and
/// each miss took the mapping table's lock for a walk of up to 64 mappings
/// either side (~3% of the graphics CP, half of it contended: sampler
/// -055047; in-run A/B: the graphics CP 0.4-0.6 ms a flip less, FINDINGS.md
/// 2026-11-03 morning).
static SHARED_RUNS: parking_lot::RwLock<(u64, Vec<(u64, u64, bool)>)> = parking_lot::RwLock::new((u64::MAX, Vec::new()));
const SHARED_RUNS_MAX: usize = 4096;
/// Misses `SHARED_RUNS` served (diagnostics).
static SPAN_SHARED_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The shared run holding `a` if it is current for generation `generation`.
fn shared_run(a: u64, generation: u64) -> Option<(u64, u64, bool)> {
    let sh = SHARED_RUNS.read();
    if sh.0 != generation {
        return None;
    }
    let i = sh.1.partition_point(|r| r.0 <= a);
    i.checked_sub(1).map(|i| sh.1[i]).filter(|r| a < r.1)
}

/// Adds a run found under the MEM lock (`generation`: MAP_GEN read there).
fn share_run(run: (u64, u64, bool), generation: u64) {
    let mut sh = SHARED_RUNS.write();
    if sh.0 != generation {
        let from = sh.0;
        if !crate::gpu::tune::map_ranges() || !revalidate(&mut sh.1, from, generation) {
            sh.1.clear();
        }
        sh.0 = generation;
    }
    let (start, end, _) = run;
    sh.1.retain(|r| r.1 <= start || end <= r.0);
    if sh.1.len() >= SHARED_RUNS_MAX {
        sh.1.clear();
    }
    let i = sh.1.partition_point(|r| r.0 < start);
    sh.1.insert(i, run);
}

// ---------------------------------------------------------------------------
// Readability of guest memory per 64 KiB granule (R2): kept under the MEM
// lock at every change of the mapping table (`MemState::rg_update`) and read
// without it (`rg_readable`). A granule's `ok` bit: it lies in one usable
// mapping (not reserved, some protection: `readable_span`'s rule); `mixed`:
// part of it is usable, or several mappings share it. Nearly every mapping is 64 KiB aligned, so the
// recording threads' readability checks need no lock, cache or walk of the
// table; mixed granules go the earlier way. (The title's texture streaming
// remaps 64 KiB pieces ~250 times a second in a walk: every change dropped
// the threads' cached runs, and each miss walked up to 64 mappings either
// side under the lock the title's allocator holds: 7.5% of the parallel
// workers' busy samples in the 1-1 walk, FINDINGS.md 2026-11-10 evening.)
// ---------------------------------------------------------------------------

const RG_SHIFT: u32 = 16;
const RG_GRAN: u64 = 1 << RG_SHIFT;
const RG_LEAF_SHIFT: u32 = 30;
const RG_LEAF_GRANULES: usize = 1 << (RG_LEAF_SHIFT - RG_SHIFT);
const RG_LEAF_WORDS: usize = RG_LEAF_GRANULES / 64;
const RG_LEAVES: usize = (GUEST_END >> RG_LEAF_SHIFT) as usize;

struct RgLeaf {
    ok: [std::sync::atomic::AtomicU64; RG_LEAF_WORDS],
    mixed: [std::sync::atomic::AtomicU64; RG_LEAF_WORDS],
}

static RG: [std::sync::atomic::AtomicPtr<RgLeaf>; RG_LEAVES] = [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; RG_LEAVES];

/// Sets granules [g0, g1) to (`ok`, `mixed`) (under the MEM lock). Leaves are
/// made only to hold set bits: a missing leaf reads as nothing usable.
fn rg_set_range(g0: u64, g1: u64, ok: bool, mixed: bool) {
    use std::sync::atomic::Ordering;
    let per = RG_LEAF_GRANULES as u64;
    let mut g = g0;
    while g < g1 {
        let li = (g / per) as usize;
        let lend = ((g / per + 1) * per).min(g1);
        if li >= RG_LEAVES {
            return;
        }
        let mut p = RG[li].load(Ordering::Acquire);
        if p.is_null() {
            if !ok && !mixed {
                g = lend;
                continue;
            }
            let leaf = Box::new(RgLeaf { ok: [const { std::sync::atomic::AtomicU64::new(0) }; RG_LEAF_WORDS], mixed: [const { std::sync::atomic::AtomicU64::new(0) }; RG_LEAF_WORDS] });
            p = Box::into_raw(leaf);
            RG[li].store(p, Ordering::Release);
        }
        let leaf = unsafe { &*p };
        let mut i = (g % per) as usize;
        let iend = (lend - (g / per) * per) as usize;
        while i < iend {
            let w = i / 64;
            let b0 = i % 64;
            let n = (iend - i).min(64 - b0);
            let m = if n == 64 { u64::MAX } else { ((1u64 << n) - 1) << b0 };
            if ok {
                leaf.ok[w].fetch_or(m, Ordering::AcqRel);
            } else {
                leaf.ok[w].fetch_and(!m, Ordering::AcqRel);
            }
            if mixed {
                leaf.mixed[w].fetch_or(m, Ordering::AcqRel);
            } else {
                leaf.mixed[w].fetch_and(!m, Ordering::AcqRel);
            }
            i += n;
        }
        g = lend;
    }
}

/// Usable granules over [start, end) made mixed at once (before an
/// unmapping or a protection change: readers go the earlier way, through the
/// table's lock, until the update after the change sets what holds then; a
/// change that fails between leaves them so).
fn rg_clear(start: u64, end: u64) {
    use std::sync::atomic::Ordering;
    if end <= start {
        return;
    }
    let per = RG_LEAF_GRANULES as u64;
    let (g0, g1) = (start >> RG_SHIFT, end.saturating_add(RG_GRAN - 1) >> RG_SHIFT);
    let mut g = g0;
    while g < g1 {
        let li = (g / per) as usize;
        let lend = ((g / per + 1) * per).min(g1);
        if li >= RG_LEAVES {
            return;
        }
        let p = RG[li].load(Ordering::Acquire);
        if !p.is_null() {
            let leaf = unsafe { &*p };
            let mut i = (g % per) as usize;
            let iend = (lend - (g / per) * per) as usize;
            while i < iend {
                let w = i / 64;
                let b0 = i % 64;
                let n = (iend - i).min(64 - b0);
                let m = if n == 64 { u64::MAX } else { ((1u64 << n) - 1) << b0 };
                let ok = leaf.ok[w].load(Ordering::Acquire) & m;
                if ok != 0 {
                    leaf.mixed[w].fetch_or(ok, Ordering::AcqRel);
                    leaf.ok[w].fetch_and(!ok, Ordering::AcqRel);
                }
                i += n;
            }
        }
        g = lend;
    }
}

/// Whether guest [a, a + len) is accessible by the readability map: Some
/// when it decides (every granule usable, or one with nothing usable), None
/// when a granule is mixed or the range lies outside the guest span (then
/// `readable_span` decides).
#[inline]
pub fn rg_readable(a: u64, len: u64) -> Option<bool> {
    let end = a.checked_add(len.max(1))?;
    rg_table(a, end).and_then(|readable| rg_checked(a, len, end, readable))
}

#[inline]
pub(crate) fn rg_table(a: u64, end: u64) -> Option<bool> {
    use std::sync::atomic::Ordering;
    if a < GUEST_BASE || end > GUEST_END || end <= a {
        return None;
    }
    let (g0, g1) = (a >> RG_SHIFT, (end - 1) >> RG_SHIFT);
    let mut mixed = false;
    let per = RG_LEAF_GRANULES as u64;
    let mut g = g0;
    while g <= g1 {
        let p = RG[(g / per) as usize].load(Ordering::Acquire);
        if p.is_null() {
            return Some(false);
        }
        let leaf = unsafe { &*p };
        let i = (g % per) as usize;
        let (w, b) = (i / 64, 1u64 << (i % 64));
        if leaf.ok[w].load(Ordering::Acquire) & b == 0 {
            if leaf.mixed[w].load(Ordering::Acquire) & b == 0 {
                return Some(false);
            }
            mixed = true;
        }
        g += 1;
    }
    if mixed {
        None
    } else {
        Some(true)
    }
}

/// `rg_readable`'s decided answer `b` (`DS_R2_CHECK=1`: checked against the
/// table's: `readable_span`, else `mapped`).
fn rg_checked(a: u64, len: u64, end: u64, b: bool) -> Option<bool> {
    // (Only "readable" is used: `readable`, `Reader::readable`.)
    if b && crate::gpu::shaders::r2_check() {
        use std::sync::atomic::Ordering;
        let old = match readable_span(a) {
            Some((_, e)) if end <= e => true,
            Some(_) => mapped(a, len),
            None => false,
        };
        crate::gpu::shaders::R2_CHECKS[0].fetch_add(1, Ordering::Relaxed);
        if old != b && crate::gpu::shaders::R2_CHECKS[1].fetch_add(1, Ordering::Relaxed) < 40 {
            crate::info!("r2 check: readability map says {b} for {a:#x}+{len:#x}, the table {old}");
        }
    }
    Some(b)
}

impl MemState {
    /// Walk readers must skip the generation in which a new grid entry
    /// becomes visible, until the map writer publishes the next generation.
    fn publish_readable(&self, start: u64, end: u64, operation: MapOperation) -> Option<u64> {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        if WALK_COPY_IP.load(Relaxed) != 0 {
            WALK_PUBLISHING_GEN.store(MAP_GEN.load(Relaxed), Release);
        }
        self.rg_update(start, end);
        let (generation, observed) = bump_gen(start, end, operation);
        observed.then_some(generation)
    }

    /// The readability map's granules over [start, end) made again from the
    /// table (under the MEM lock, after a change).
    fn rg_update(&self, start: u64, end: u64) {
        if end <= start {
            return;
        }
        let usable = |v: &Vma| v.kind != VmaKind::Reserved && v.prot != 0;
        let g1 = end.saturating_add(RG_GRAN - 1) >> RG_SHIFT;
        let mut g = start >> RG_SHIFT;
        while g < g1 {
            let gs = g << RG_SHIFT;
            let ge = gs + RG_GRAN;
            match self.find(gs) {
                // Granules wholly inside one mapping: by its kind.
                Some(v) if v.end() >= ge => {
                    let last = (v.end() >> RG_SHIFT).min(g1).max(g + 1);
                    rg_set_range(g, last, usable(v), false);
                    g = last;
                    continue;
                }
                // Granules wholly inside a gap: nothing usable.
                None => {
                    let next = self.vmas.range(gs..).next().map(|(&k, _)| k).unwrap_or(u64::MAX);
                    if next >= ge {
                        let last = (next >> RG_SHIFT).min(g1).max(g + 1);
                        rg_set_range(g, last, false, false);
                        g = last;
                        continue;
                    }
                }
                _ => {}
            }
            // A granule shared by several mappings or a gap: mixed when any
            // piece is usable (`ok` is one usable mapping over the whole
            // granule: k such granules hold at most k mappings, which
            // `fe2_place_inner`'s run ends rely on).
            let (mut any_ok, mut any_bad) = (false, false);
            let mut p = gs;
            while p < ge {
                match self.find(p) {
                    Some(v) => {
                        if usable(v) {
                            any_ok = true;
                        } else {
                            any_bad = true;
                        }
                        p = v.end();
                    }
                    None => {
                        any_bad = true;
                        p = self.vmas.range(p..).next().map(|(&k, _)| k).unwrap_or(ge).max(p + 1);
                    }
                }
            }
            let _ = any_bad;
            rg_set_range(g, g + 1, false, any_ok);
            g += 1;
        }
    }
}

thread_local! {
    /// This thread's recently confirmed runs: [start, end) and whether they
    /// are readable (unmapped gaps are kept too: descriptors of unbound
    /// resources point there again and again), sorted by start and
    /// disjoint; valid for one MAP_GEN value (`revalidate` carries them
    /// over changes elsewhere).
    static READABLE: std::cell::RefCell<(u64, Vec<(u64, u64, bool)>)> = const { std::cell::RefCell::new((u64::MAX, Vec::new())) };
    /// This thread's `readable_span` calls not yet added to SPAN_CALLS.
    static SPAN_CALLS_LOCAL: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// The run of adjacent accessible mappings containing `a` as [start, end)
/// (at most 64 mappings either side), from a per-thread cache when the
/// mappings have not changed since (the GPU command processors check every
/// descriptor and buffer they read, ~2.3 million times per second in the
/// courtyard; the mapping table lock is shared with the title's threads).
pub fn readable_span(a: u64) -> Option<(u64, u64)> {
    SPAN_CALLS_LOCAL.with(|n| {
        let k = n.get() + 1;
        if k == SPAN_CALLS_BATCH {
            SPAN_CALLS.fetch_add(k as u64, std::sync::atomic::Ordering::Relaxed);
            n.set(0);
        } else {
            n.set(k);
        }
    });
    let generation = MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
    let hit = READABLE.with(|c| {
        let mut c = c.borrow_mut();
        if c.0 != generation {
            let from = c.0;
            if !crate::gpu::tune::map_ranges() || !revalidate(&mut c.1, from, generation) {
                c.1.clear();
            }
            c.0 = generation;
        }
        let i = c.1.partition_point(|r| r.0 <= a);
        i.checked_sub(1).map(|i| c.1[i]).filter(|r| a < r.1)
    });
    if let Some((s, e, ok)) = hit {
        return ok.then_some((s, e));
    }
    SPAN_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let found = shared_run(a, generation);
    if found.is_some() {
        SPAN_SHARED_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let (start, end, ok) = found.unwrap_or_else(|| {
        let st = MEM.lock();
        // (Unchanged while the lock is held: changes bump it inside.)
        let now = MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
        let usable = |v: &Vma| v.kind != VmaKind::Reserved && v.prot != 0;
        let run = match st.find(a) {
            Some(v) if usable(v) => {
                let (mut start, mut end) = (v.start, v.end());
                for _ in 0..64 {
                    match st.vmas.range(..start).next_back().map(|(_, p)| p).filter(|p| p.end() == start && usable(p)) {
                        Some(p) => start = p.start,
                        None => break,
                    }
                }
                for _ in 0..64 {
                    match st.vmas.get(&end).filter(|p| usable(p)) {
                        Some(p) => end = p.end(),
                        None => break,
                    }
                }
                (start, end, true)
            }
            // Reserved or inaccessible: that mapping.
            Some(v) => (v.start, v.end(), false),
            // Between mappings: the gap.
            None => {
                let lo = st.vmas.range(..=a).next_back().map(|(_, p)| p.end()).filter(|&e| e <= a).unwrap_or(a);
                let hi = st.vmas.range(a..).next().map(|(&k, _)| k).filter(|&k| k > a).unwrap_or(a + 1);
                (lo, hi, false)
            }
        };
        share_run(run, now);
        run
    });
    READABLE.with(|c| {
        let mut c = c.borrow_mut();
        if c.0 != generation {
            c.0 = generation;
            c.1.clear();
        }
        // Newer runs replace the ones they overlap.
        c.1.retain(|r| r.1 <= start || end <= r.0);
        let mut i = c.1.partition_point(|r| r.0 < start);
        if c.1.len() >= READABLE_RUNS {
            SPAN_FULL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            c.1.clear();
            i = 0;
        }
        c.1.insert(i, (start, end, ok));
    });
    ok.then_some((start, end))
}

/// Whether guest [a, a+len) is accessible (`readable_span`, else `mapped`).
pub fn readable(a: u64, len: u64) -> bool {
    // (R2: the map's "readable" stands; any other answer goes the table's
    // way, which waits for a change in progress.)
    if crate::gpu::tune::r2() && rg_readable(a, len) == Some(true) {
        return true;
    }
    let end = a.saturating_add(len.max(1));
    match readable_span(a) {
        Some((_, e)) if end <= e => true,
        Some(_) => mapped(a, len),
        None => false,
    }
}

/// Guest ranges whose host pages were committed or decommitted since the
/// GPU executor last looked: its imports of guest memory pin the pages they
/// were made with, so an import over a range that was remapped (even with
/// identical bounds, as the title's sceKernelBatchMap streaming does) is stale.
static REPAGED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
static REPAGED_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Every repaged range with its sequence, the last `REPAGE_LOG` of them (`repaged_since`).
static REPAGE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REPAGE_RING: Mutex<std::collections::VecDeque<(u64, u64, u64)>> = Mutex::new(std::collections::VecDeque::new());
const REPAGE_LOG: usize = 8192;

/// The repage sequence now (`repaged_since`).
pub fn repage_seq() -> u64 {
    REPAGE_SEQ.load(std::sync::atomic::Ordering::Acquire)
}

/// Whether guest [lo, hi) had pages committed or decommitted after repage sequence `since`
/// (true too when the log no longer reaches back that far). For the GPU's write-backs stored by
/// the CPU after their batch (`gpu::fe2::release_unimported`): a page remapped meanwhile is
/// another page.
pub fn repaged_since(lo: u64, hi: u64, since: u64) -> bool {
    let r = REPAGE_RING.lock();
    if REPAGE_SEQ.load(std::sync::atomic::Ordering::Acquire) <= since {
        return false;
    }
    if r.front().is_none_or(|&(first, _, _)| first > since + 1) {
        return true;
    }
    r.iter().rev().take_while(|e| e.0 > since).any(|&(_, a, b)| a < hi && lo < b)
}

fn repaged(addr: u64, size: u64) {
    {
        let mut ring = REPAGE_RING.lock();
        let seq = REPAGE_SEQ.load(std::sync::atomic::Ordering::Relaxed) + 1;
        if ring.len() >= REPAGE_LOG {
            ring.pop_front();
        }
        ring.push_back((seq, addr, addr + size));
        REPAGE_SEQ.store(seq, std::sync::atomic::Ordering::Release);
    }
    let mut r = REPAGED.lock();
    if r.len() >= 1024 {
        // Nobody collected them (no GPU work in between): one covering range.
        let (lo, hi) = r.iter().fold((addr, addr + size), |(a, b), &(s, e)| (a.min(s), b.max(e)));
        r.clear();
        r.push((lo, hi));
    } else {
        r.push((addr, addr + size));
    }
    REPAGED_PENDING.store(true, std::sync::atomic::Ordering::Release);
}

/// Whether page changes are queued for collection. The collector clears this
/// signal when it starts draining the queue.
pub(crate) fn repaged_pending() -> bool {
    REPAGED_PENDING.load(std::sync::atomic::Ordering::Acquire)
}

/// Takes the ranges whose pages changed since the last call ([start, end)).
pub fn take_repaged() -> Vec<(u64, u64)> {
    if !REPAGED_PENDING.swap(false, std::sync::atomic::Ordering::Acquire) {
        return Vec::new();
    }
    std::mem::take(&mut *REPAGED.lock())
}

/// Whether guest [a, a+len) is covered by accessible mappings (from the
/// mapping table: VirtualQuery walks page tables and is very slow on the
/// title's multi-GiB mappings).
pub fn mapped(a: u64, len: u64) -> bool {
    let st = MEM.lock();
    let end = a.saturating_add(len.max(1));
    let mut p = a;
    while p < end {
        match st.find(p) {
            Some(v) if v.kind != VmaKind::Reserved && v.prot != 0 => p = v.end(),
            _ => return false,
        }
    }
    true
}

/// `mapped` that never waits: false when the map's lock is held by another thread (the caller treats that as "not known"). For the
/// research hooks of `heapprobe` (ring mode), which run inside the guest's own allocator calls and must not queue behind a map change.
pub fn mapped_try(a: u64, len: u64) -> bool {
    let Some(st) = MEM.try_lock() else { return false };
    let end = a.saturating_add(len.max(1));
    let mut p = a;
    while p < end {
        match st.find(p) {
            Some(v) if v.kind != VmaKind::Reserved && v.prot != 0 => p = v.end(),
            _ => return false,
        }
    }
    true
}

/// Whether the mapping table holds [a, a+len) in mappings whose host pages
/// are committed and readable (`win_prot` not PAGE_NOACCESS): what
/// `os_readable` asks the operating system, from the table (bulk readers
/// under `GUEST_READERS` use it from before the lock: `table_view_held`).
pub fn host_readable(a: u64, len: u64) -> bool {
    use windows_sys::Win32::System::Memory::PAGE_NOACCESS;
    let st = MEM.lock();
    let end = a.saturating_add(len.max(1));
    let mut p = a;
    while p < end {
        match st.find(p) {
            Some(v) if v.kind != VmaKind::Reserved && win_prot(v.prot) != PAGE_NOACCESS => p = v.end(),
            _ => return false,
        }
    }
    true
}

/// Accessible guest mappings the GPU can see, by kind: (direct bytes, flexible bytes, mappings counted).
pub fn gpu_visible_totals() -> (u64, u64, u64) {
    let st = MEM.lock();
    let (mut direct, mut flexible, mut n) = (0, 0, 0);
    for v in st.vmas.values().filter(|v| v.prot != 0) {
        match v.kind {
            VmaKind::Direct => direct += v.size,
            VmaKind::Flexible => flexible += v.size,
            _ => continue,
        }
        n += 1;
    }
    (direct, flexible, n)
}

/// The parts of [lo, hi) that are not mapped, as sorted, disjoint [start, end) runs: a byte is mapped when a mapping that is not Reserved
/// and has a protection holds it (the test of `mapped`, `readable` and `mapped_span`; a Reserved or protection-less mapping holds no bytes
/// the guest can use, so it counts as unmapped here too). Pure over the table.
fn unmapped_runs_in(vmas: &BTreeMap<u64, Vma>, lo: u64, hi: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    if lo >= hi {
        return out;
    }
    // (The mapping holding `lo`, if any, then the ones that start inside the range: one ordered walk, no allocation but the output.)
    let from = vmas.range(..=lo).next_back().filter(|(_, v)| lo < v.end()).map_or(lo, |(&k, _)| k);
    let mut at = lo;
    for (_, v) in vmas.range(from..hi) {
        if v.kind == VmaKind::Reserved || v.prot == 0 {
            continue;
        }
        if v.start > at {
            out.push((at, v.start));
        }
        at = at.max(v.end().min(hi));
    }
    if at < hi {
        out.push((at, hi));
    }
    out
}

/// The parts of [lo, hi) that are not mapped (`unmapped_runs_in`), under one `MEM` lock: what the sparse residency of a partially-resident
/// texture reads as its non-resident pages (the unmapped pages of a PRT aperture, `ps5::PRT_APERTURES`). One lock take and one walk of the
/// mappings the range meets; the caller asks for a texture's span, never the whole address space.
pub fn unmapped_runs(lo: u64, hi: u64) -> Vec<(u64, u64)> {
    let st = MEM.lock();
    unmapped_runs_in(&st.vmas, lo, hi)
}

/// The mapped, readable mapping containing `a` as [start, end), if any.
pub fn mapped_span(a: u64) -> Option<(u64, u64)> {
    let st = MEM.lock();
    st.find(a).filter(|v| v.kind != VmaKind::Reserved && v.prot != 0).map(|v| (v.start, v.end()))
}

pub static MEM: Mutex<MemState> = Mutex::new(MemState {
    vmas: BTreeMap::new(),
    dmem: BTreeMap::new(),
    flexible_used: 0,
    owned: BTreeMap::new(),
    allocation_lifetimes: crate::gpu::native_frame::cpu_writes::Allocations::new(),
    internal_cursor: INTERNAL_BASE,
    mapped_without_direct_alloc: false,
});

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemError {
    NoSpace,
    Invalid,
    Busy,
    HostFailure(u32),
}

pub fn align_up(v: u64, a: u64) -> u64 {
    if a <= 1 { v } else { (v + a - 1) & !(a - 1) }
}
pub fn align_down(v: u64, a: u64) -> u64 {
    if a <= 1 { v } else { v & !(a - 1) }
}

// GPU-accessible guest memory can be written through the host mirror even
// without the guest CPU-write bit. Use the same rule for its writer proof.
fn host_cpu_writable(prot: u32) -> bool {
    prot & (PROT_CPU_WRITE | PROT_GPU_READ | PROT_GPU_WRITE) != 0
}

pub fn win_prot(prot: u32) -> u32 {
    let cpu = prot & 7;
    let gpu_rw = prot & (PROT_GPU_READ | PROT_GPU_WRITE) != 0;
    let exec = cpu & PROT_CPU_EXEC != 0;
    let write = host_cpu_writable(prot);
    let read = cpu != 0 || gpu_rw;
    match (read, write, exec) {
        (_, true, true) => PAGE_EXECUTE_READWRITE,
        (_, false, true) => PAGE_EXECUTE_READ,
        (_, true, false) => PAGE_READWRITE,
        (true, false, false) => PAGE_READONLY,
        (false, false, false) => PAGE_NOACCESS,
    }
}

fn last_error() -> u32 {
    unsafe { windows_sys::Win32::Foundation::GetLastError() }
}

static RESERVED_EARLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The guest range was reserved with write watching (`take_written`).
static WRITE_WATCH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Why a requested write-watched reservation failed (Win32 error; 0: none).
static WRITE_WATCH_ERROR: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Whether environment variable `name` (ASCII) equals `value`, read without
/// allocating (the heap may not be set up yet).
pub fn env_is(name: &str, value: &str) -> bool {
    use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
    let mut n = [0u16; 64];
    if name.len() >= n.len() {
        return false;
    }
    for (d, c) in n.iter_mut().zip(name.bytes()) {
        *d = c as u16;
    }
    let mut buf = [0u16; 64];
    let len = unsafe { GetEnvironmentVariableW(n.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) } as usize;
    len == value.len() && buf[..len].iter().zip(value.bytes()).all(|(&a, b)| a == b as u16)
}

/// Reserves the whole guest range once, allocating nothing: called by
/// `reserve_guest_range` at the start of `main` and by the first heap
/// allocation should one come earlier (`heap`). With write watching (the
/// system notes which pages the CPU writes; `take_written`) unless
/// `DS_WRITE_WATCH=0`, in 64 MiB windows made at first use unless
/// `DS_MIXED=0` (`mixed`).
pub fn reserve_guest_range_early() {
    if RESERVED_EARLY.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    // (Something taking part of the range while the process starts may let go of it soon, e.g.
    // a module another program puts into every process, in its own setup: the first call tries
    // again for up to a second (issue #15, 2026-11-25: a player's every shader preparation ended
    // at status 10). Here, at the first allocation and before the heap is chosen: a retry after
    // it would meet the heap's own memory, mimalloc's segments are hinted into 2-6 TiB (the
    // review of 2026-11-25). Sleeping allocates nothing.)
    static TRIED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let tries = if TRIED.swap(true, std::sync::atomic::Ordering::AcqRel) { 1 } else { 11 };
    for i in 0..tries {
        if i > 0 {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        reserve_guest_range_once();
        if RESERVED_EARLY.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
    }
}

/// Whether the guest range is reserved (`reserve_guest_range_early`): the heap uses Windows'
/// own when it is not, so a failed start's report names only what really holds the range.
pub fn guest_range_reserved() -> bool {
    RESERVED_EARLY.load(std::sync::atomic::Ordering::Acquire)
}

/// One attempt at the whole range (`reserve_guest_range_early`).
fn reserve_guest_range_once() {
    let size = (GUEST_END - GUEST_BASE) as usize;
    // (`DS_SIM_OCCUPIED`, a test: part of the range taken first, as another program's module or
    // Windows' own threads' stacks took part of it on players' PCs (issue #15): `1` 64 KiB at
    // 16.25 GiB, `0x<address>` 64 KiB there, both left out since 2026-11-25 night
    // (`reserve_around_holes`); `big` 8 GiB, more than is left out: the start ends with status
    // 10, naming the region.)
    let sim = if env_is("DS_SIM_OCCUPIED", "1") {
        Some((GUEST_BASE + 0x1000_0000, 0x1_0000u64))
    } else if env_is("DS_SIM_OCCUPIED", "big") {
        Some((GUEST_BASE + 0x1000_0000, 8u64 << 30))
    } else {
        env_hex("DS_SIM_OCCUPIED").filter(|a| (GUEST_BASE..GUEST_END - 0x1_0000).contains(a)).map(|a| (a & !0xFFFF, 0x1_0000u64))
    };
    if let Some((a, n)) = sim {
        unsafe { VirtualAlloc(a as _, n as usize, MEM_RESERVE, PAGE_NOACCESS) };
        sim_module();
    }
    // Section-backed guest memory (no write watching: views have none).
    if env_is("DS_SECTIONS", "1") && crate::sections::reserve(GUEST_BASE, size as u64, DMEM_SIZE, ANON_SIZE).is_ok() {
        RESERVED_EARLY.store(true, std::sync::atomic::Ordering::Release);
        return;
    }
    // The mixed range (`mixed`): one placeholder, windows made at first use.
    if !env_is("DS_MIXED", "0") && !env_is("DS_WRITE_WATCH", "0") {
        if let Some(s) = env_u32("DS_MIXED_SHIFT").filter(|s| (MIXED_MIN_SHIFT..=30).contains(s)) {
            MIXED_SHIFT.store(s, std::sync::atomic::Ordering::Relaxed);
        }
        let p = unsafe { VirtualAlloc2(std::ptr::null_mut(), GUEST_BASE as _, size, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0) };
        // (Part of the range held already: the rest reserved around the windows it touches.)
        let err = if p.is_null() { last_error() } else { 0 };
        if !p.is_null() || reserve_around_holes() {
            MIXED.store(true, std::sync::atomic::Ordering::Release);
            WRITE_WATCH.store(true, std::sync::atomic::Ordering::Release);
            RESERVED_EARLY.store(true, std::sync::atomic::Ordering::Release);
            return;
        }
        WRITE_WATCH_ERROR.store(err, std::sync::atomic::Ordering::Release);
    }
    if !env_is("DS_WRITE_WATCH", "0") {
        let p = unsafe { VirtualAlloc(GUEST_BASE as _, size, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_NOACCESS) };
        if !p.is_null() {
            WRITE_WATCH.store(true, std::sync::atomic::Ordering::Release);
            RESERVED_EARLY.store(true, std::sync::atomic::Ordering::Release);
            return;
        }
        WRITE_WATCH_ERROR.store(last_error(), std::sync::atomic::Ordering::Release);
    }
    let p = unsafe { VirtualAlloc(GUEST_BASE as _, size, MEM_RESERVE, PAGE_NOACCESS) };
    if !p.is_null() {
        RESERVED_EARLY.store(true, std::sync::atomic::Ordering::Release);
    }
}

/// `DS_SIM_MODULE=<dll path>` (a test, with `DS_SIM_OCCUPIED=1`): that module loaded before the
/// reservation, as a tool another program puts into every process would be, for the failed
/// start's list of such modules (`foreign_modules`). Read without allocating (the heap may not be
/// set up yet).
fn sim_module() {
    use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
    use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;
    const NAME: [u16; 14] = {
        let b = b"DS_SIM_MODULE\0";
        let mut a = [0u16; 14];
        let mut i = 0;
        while i < a.len() {
            a[i] = b[i] as u16;
            i += 1;
        }
        a
    };
    let mut buf = [0u16; 520];
    let len = unsafe { GetEnvironmentVariableW(NAME.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if len > 0 && len < buf.len() {
        unsafe { LoadLibraryW(buf.as_ptr()) };
    }
}

/// VirtualAlloc's MEM_WRITE_WATCH and GetWriteWatch's WRITE_WATCH_FLAG_RESET
/// (not named by windows-sys).
const MEM_WRITE_WATCH: u32 = 0x0020_0000;
const WRITE_WATCH_FLAG_RESET: u32 = 1;

/// The mixed guest range (default; `DS_MIXED=0`, boot: one write-watched
/// reservation as before), first stage (FRONTEND2.md "GPU-quiet mappings on
/// sections"): the guest range is one placeholder,
/// and each 64 MiB window of it (`mixed_shift`: front end 2's chunks, the
/// import windows) is replaced at its first commit by a reserve-only private
/// allocation with write watching, in which pages are committed, decommitted
/// and protected as in the one reservation otherwise. No host call or
/// write-watch query may span two allocations (commits and protection
/// changes fail with error 487, decommits with 87:
/// `sections::tests::windowed_private_allocations`): they split at window
/// boundaries (`host_pieces`), and a take skips windows never made. Every
/// mapping is private so far (views for GPU-quiet mappings come next).
/// Write-watch queries in different allocations do not wait for each other
/// (in one they queue in the kernel, ~10 us more for each in flight): +5.3%
/// for front end 2 at the vista, +5.0% for the default (FINDINGS.md
/// 2026-10-29).
static MIXED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The window size as a power of two (`DS_MIXED_SHIFT=<21..30>`, boot; 26:
/// 64 MiB).
static MIXED_SHIFT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(26);
const MIXED_MIN_SHIFT: u32 = 21;
const MIXED_MAX_WINDOWS: usize = ((GUEST_END - GUEST_BASE) >> MIXED_MIN_SHIFT) as usize;
/// The windows made (their allocation in place), a bit each.
static MIXED_MADE: [std::sync::atomic::AtomicU64; MIXED_MAX_WINDOWS.div_ceil(64)] = [const { std::sync::atomic::AtomicU64::new(0) }; MIXED_MAX_WINDOWS.div_ceil(64)];
/// Windows of the mixed range left out at the reservation, a bit each: other memory of the
/// process sat in them (issue #15, 2026-11-25: on a player's PC the stacks of Windows' own
/// threads lay inside the range at every start, and the start ended with status 10). The guest
/// map holds them as taken (`note_host_holes`) and none is made (`mixed_make`).
static MIXED_HOLES: [std::sync::atomic::AtomicU64; MIXED_MAX_WINDOWS.div_ceil(64)] = [const { std::sync::atomic::AtomicU64::new(0) }; MIXED_MAX_WINDOWS.div_ceil(64)];
/// Windows left out (`MIXED_HOLES`) and what sat in them: (base, size, type) of at most 16
/// regions, kept without allocating for `note_host_holes`.
static HOLE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static HOLE_OCC: [std::sync::atomic::AtomicU64; 48] = [const { std::sync::atomic::AtomicU64::new(0) }; 48];
static HOLE_OCC_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// At most this many windows are left out (4 GiB of 64 MiB windows): more is no stray block.
const MAX_HOLE_WINDOWS: usize = 64;
/// The guest map's name for a window left out (`note_host_holes`; `map` never replaces one).
const HOST_HOLE_NAME: &str = "held by the host at the start";
/// The main module's fixed place (`MODULE_BASE`, its image and trampolines): a held window there
/// fails the reservation as before (status 10 naming the region) instead of the module's load.
const MODULE_SPAN: u64 = 256 << 20;

/// Whether the window holding guest address `a` was left out (`MIXED_HOLES`).
fn mixed_hole(a: u64) -> bool {
    if !(GUEST_BASE..GUEST_END).contains(&a) {
        return false;
    }
    let w = ((a - GUEST_BASE) >> mixed_shift()) as usize;
    MIXED_HOLES[w / 64].load(std::sync::atomic::Ordering::Acquire) >> (w % 64) & 1 != 0
}

/// The mixed range reserved in pieces, one placeholder for each run of windows nothing holds
/// yet, the windows other memory of the process holds left out (`MIXED_HOLES`). False, nothing
/// kept: nothing held (the whole range failed for another reason), more than
/// `MAX_HOLE_WINDOWS` windows held, or a piece failed. Allocates nothing (it may run inside the
/// heap's first allocation).
fn reserve_around_holes() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let win = mixed_window();
    let shift = mixed_shift();
    let clear = || MIXED_HOLES.iter().for_each(|b| b.store(0, Relaxed));
    let (mut holes, mut occ) = (0usize, 0usize);
    let mut addr = GUEST_BASE;
    while addr < GUEST_END {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(addr as _, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            clear();
            return false;
        }
        let (start, end) = (info.BaseAddress as u64, info.BaseAddress as u64 + info.RegionSize as u64);
        if info.State != MEM_FREE {
            if occ < 16 {
                HOLE_OCC[3 * occ].store(start, Relaxed);
                HOLE_OCC[3 * occ + 1].store(end - start, Relaxed);
                HOLE_OCC[3 * occ + 2].store(info.Type as u64, Relaxed);
                occ += 1;
            }
            if start < MODULE_BASE + MODULE_SPAN && MODULE_BASE < end {
                clear();
                return false;
            }
            let mut w = start.max(GUEST_BASE) & !(win - 1);
            while w < end.min(GUEST_END) {
                let i = ((w - GUEST_BASE) >> shift) as usize;
                if MIXED_HOLES[i / 64].fetch_or(1 << (i % 64), Relaxed) >> (i % 64) & 1 == 0 {
                    holes += 1;
                }
                w += win;
            }
            if holes > MAX_HOLE_WINDOWS {
                clear();
                return false;
            }
        }
        addr = end.max(addr + PAGE);
    }
    if holes == 0 {
        return false;
    }
    let mut made = [(0u64, 0u64); MAX_HOLE_WINDOWS + 1];
    let mut n = 0;
    let mut w = GUEST_BASE;
    while w < GUEST_END {
        if mixed_hole(w) {
            w += win;
            continue;
        }
        let s = w;
        while w < GUEST_END && !mixed_hole(w) {
            w += win;
        }
        let p = unsafe { VirtualAlloc2(std::ptr::null_mut(), s as _, (w - s) as usize, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0) };
        if p.is_null() || n == made.len() {
            for &(a, _) in &made[..n] {
                unsafe { VirtualFree(a as _, 0, MEM_RELEASE) };
            }
            if !p.is_null() {
                unsafe { VirtualFree(p, 0, MEM_RELEASE) };
            }
            clear();
            return false;
        }
        made[n] = (s, w - s);
        n += 1;
    }
    HOLE_COUNT.store(holes, Relaxed);
    HOLE_OCC_N.store(occ, Relaxed);
    true
}

/// The windows the reservation left out (`reserve_around_holes`), once the log exists: logged
/// with what sat in them, and entered in the guest map as taken, so no mapping is placed there.
pub fn note_host_holes() {
    use std::sync::atomic::Ordering::Relaxed;
    let n = HOLE_COUNT.load(Relaxed);
    if n == 0 {
        return;
    }
    let win = mixed_window();
    let mut runs = Vec::new();
    let mut w = GUEST_BASE;
    while w < GUEST_END {
        if !mixed_hole(w) {
            w += win;
            continue;
        }
        let s = w;
        while w < GUEST_END && mixed_hole(w) {
            w += win;
        }
        runs.push((s, w - s));
    }
    let occ: Vec<String> = (0..HOLE_OCC_N.load(Relaxed))
        .map(|i| {
            let (b, z, t) = (HOLE_OCC[3 * i].load(Relaxed), HOLE_OCC[3 * i + 1].load(Relaxed), HOLE_OCC[3 * i + 2].load(Relaxed) as u32);
            let kind = match t {
                MEM_IMAGE => "a module",
                MEM_MAPPED => "a mapped file",
                _ => "private memory",
            };
            let mut name = [0u16; 512];
            let len = if t == MEM_IMAGE || t == MEM_MAPPED {
                unsafe { windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW(windows_sys::Win32::System::Threading::GetCurrentProcess(), b as _, name.as_mut_ptr(), name.len() as u32) as usize }
            } else {
                0
            };
            let file = if len > 0 { format!(" {}", users_folder_hidden(&crate::log::redact(&String::from_utf16_lossy(&name[..len.min(name.len())])))) } else { String::new() };
            format!("{b:#x}+{z:#x} {kind}{file}")
        })
        .collect();
    let list: Vec<String> = runs.iter().map(|&(s, z)| format!("{s:#x}+{z:#x}")).collect();
    crate::info!("mem: the guest range is reserved around {n} window(s) of {} MiB that other memory of this process held at the start ({}); held there: {}", win >> 20, list.join(", "), occ.join("; "));
    let mut st = MEM.lock();
    for &(s, z) in &runs {
        st.vmas.insert(s, Vma { start: s, size: z, kind: VmaKind::Reserved, prot: 0, phys: 0, mtype: 0, name: HOST_HOLE_NAME.to_string(), slots: 0, off: 0, born: 0 });
    }
}

/// Serializes the making of windows.
static MIXED_LOCK: Mutex<()> = Mutex::new(());
/// [windows made, failures to make one, host calls split at a window
/// boundary, takes split].
static MIXED_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
/// Takes split at window boundaries by caller (`WW_WHO_NAMES`).
static MIXED_SPLIT_WHO: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];
const _: () = assert!(GUEST_BASE % (1 << 30) == 0 && GUEST_END % (1 << 30) == 0);

/// The windows' size as a power of two (`MIXED_SHIFT`).
#[inline]
fn mixed_shift() -> u32 {
    MIXED_SHIFT.load(std::sync::atomic::Ordering::Relaxed)
}

/// The windows' size.
#[inline]
fn mixed_window() -> u64 {
    1 << mixed_shift()
}

/// Environment variable `name` (ASCII) as a decimal number, read without
/// allocating (`env_is`).
fn env_u32(name: &str) -> Option<u32> {
    use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
    let mut n = [0u16; 64];
    if name.len() >= n.len() {
        return None;
    }
    for (d, c) in n.iter_mut().zip(name.bytes()) {
        *d = c as u16;
    }
    let mut buf = [0u16; 16];
    let len = unsafe { GetEnvironmentVariableW(n.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if len == 0 || len >= buf.len() {
        return None;
    }
    let mut v = 0u32;
    for &c in &buf[..len] {
        let d = (c as u32).checked_sub('0' as u32).filter(|d| *d < 10)?;
        v = v.checked_mul(10)?.checked_add(d)?;
    }
    Some(v)
}

/// Environment variable `name` (ASCII) as a hexadecimal number (`0x` first), read without
/// allocating (`env_is`).
fn env_hex(name: &str) -> Option<u64> {
    use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
    let mut n = [0u16; 64];
    if name.len() >= n.len() {
        return None;
    }
    for (d, c) in n.iter_mut().zip(name.bytes()) {
        *d = c as u16;
    }
    let mut buf = [0u16; 24];
    let len = unsafe { GetEnvironmentVariableW(n.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if len < 3 || len >= buf.len() || buf[0] != '0' as u16 || (buf[1] | 0x20) != 'x' as u16 {
        return None;
    }
    let mut v = 0u64;
    for &c in &buf[2..len] {
        let d = (c as u8 as char).to_digit(16).filter(|_| c < 128)? as u64;
        v = v.checked_mul(16)?.checked_add(d)?;
    }
    Some(v)
}

/// The mixed guest range is on (unless `DS_MIXED=0`; set at the reservation).
pub fn mixed() -> bool {
    MIXED.load(std::sync::atomic::Ordering::Acquire)
}

/// Whether the window holding guest address `a` has its allocation.
fn mixed_made(a: u64) -> bool {
    if !(GUEST_BASE..GUEST_END).contains(&a) {
        return false;
    }
    let w = ((a - GUEST_BASE) >> mixed_shift()) as usize;
    MIXED_MADE[w / 64].load(std::sync::atomic::Ordering::Acquire) >> (w % 64) & 1 != 0
}

/// Makes the allocations of the windows overlapping guest [a, e) that have
/// none (their placeholders split off and replaced); the Win32 error.
fn mixed_make(a: u64, e: u64) -> Result<(), u32> {
    use std::sync::atomic::Ordering;
    let win = mixed_window();
    let mut w = a & !(win - 1);
    while w < e {
        // (Left out at the reservation: other memory of the process is in it.)
        if mixed_hole(w) {
            MIXED_STATS[1].fetch_add(1, Ordering::Relaxed);
            crate::warn!("mem: the guest range's window {w:#x} was left out at the start (other memory of the process is in it): no mapping there");
            return Err(487);
        }
        if !mixed_made(w) && !view_window(w) {
            let _g = MIXED_LOCK.lock();
            if !mixed_made(w) {
                if let Err(err) = crate::sections::isolate(w, win) {
                    MIXED_STATS[1].fetch_add(1, Ordering::Relaxed);
                    crate::warn!("mem: making the mixed range's window {w:#x}: {err}");
                    return Err(0);
                }
                let p = unsafe { VirtualAlloc2(std::ptr::null_mut(), w as _, win as usize, MEM_RESERVE | MEM_REPLACE_PLACEHOLDER | MEM_WRITE_WATCH, PAGE_NOACCESS, std::ptr::null_mut(), 0) };
                if p.is_null() {
                    let err = last_error();
                    MIXED_STATS[1].fetch_add(1, Ordering::Relaxed);
                    crate::warn!("mem: making the mixed range's window {w:#x}: error {err}");
                    return Err(err);
                }
                let i = ((w - GUEST_BASE) >> mixed_shift()) as usize;
                MIXED_MADE[i / 64].fetch_or(1 << (i % 64), Ordering::AcqRel);
                MIXED_STATS[0].fetch_add(1, Ordering::Relaxed);
                if let Some(p) = (!crate::gpu::native_frame::selected()).then(|| crate::gpu::fe2::traced(w, w + win)).flatten() {
                    crate::gpu::fe2::trace_event(p, &format!("its mixed window {w:#x} made"));
                }
            }
        }
        w += win;
    }
    Ok(())
}

/// The pieces of guest [a, e) one host memory call may take: all of it, or
/// with the mixed range (`mixed`) its part in each window.
pub(crate) fn host_pieces(a: u64, e: u64) -> impl Iterator<Item = (u64, u64)> {
    if mixed() && e > a && a >> mixed_shift() != (e - 1) >> mixed_shift() {
        MIXED_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    window_pieces(a, e)
}

/// `host_pieces` without its count (takes count their own).
fn window_pieces(a: u64, e: u64) -> impl Iterator<Item = (u64, u64)> {
    let split = mixed();
    let win = mixed_window();
    let mut p = a;
    std::iter::from_fn(move || {
        if p >= e {
            return None;
        }
        let q = if split { ((p | (win - 1)) + 1).min(e) } else { e };
        let r = (p, q);
        p = q;
        Some(r)
    })
}

/// `DS_MIXED_VIEWS=<name>:<hex size>,...` (boot; the mixed range): direct
/// mappings of that name and size map their whole windows that are still
/// placeholders as views of the direct-memory section at their physical
/// offset, each with an alias view that GPU imports are made of (FRONTEND2.md
/// "GPU-quiet mappings on sections", step 2); their other parts stay private.
/// Takes in view windows are the residency's protection tracking through the
/// host (`gpu::resident::take_written`), and front end 2 may arm the
/// GPU-written pages there (`fe2::try_arm`): the pages the GPU writes through
/// its imports are never the ones protected.
fn view_rules() -> &'static [(String, u64)] {
    static R: std::sync::OnceLock<Vec<(String, u64)>> = std::sync::OnceLock::new();
    R.get_or_init(|| {
        let Ok(v) = std::env::var("DS_MIXED_VIEWS") else { return Vec::new() };
        v.split(',')
            .filter_map(|r| {
                let (name, size) = r.split_once(':')?;
                Some((name.trim().to_string(), u64::from_str_radix(size.trim().trim_start_matches("0x"), 16).ok()?))
            })
            .collect()
    })
}

/// The view windows (`view_rules`), a bit each.
static MIXED_VIEW: [std::sync::atomic::AtomicU64; MIXED_MAX_WINDOWS.div_ceil(64)] = [const { std::sync::atomic::AtomicU64::new(0) }; MIXED_MAX_WINDOWS.div_ceil(64)];
/// A window was made a view: the per-window checks run from then on.
static VIEWS_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Each view window's alias slot.
static VIEW_SLOTS: Mutex<BTreeMap<u64, u8>> = Mutex::new(BTreeMap::new());
/// [windows made views, released, made private again, windows of chosen
/// mappings left private (made already), takes of view windows, pages they
/// reported, their ns].
static VIEW_STATS: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Some window of the mixed range is (or was) a view (`view_rules`).
#[inline]
pub fn views_on() -> bool {
    VIEWS_ON.load(std::sync::atomic::Ordering::Acquire)
}

/// Whether guest address `a` lies in a view window.
#[inline]
pub fn view_window(a: u64) -> bool {
    if !views_on() || !(GUEST_BASE..GUEST_END).contains(&a) {
        return false;
    }
    let w = ((a - GUEST_BASE) >> mixed_shift()) as usize;
    MIXED_VIEW[w / 64].load(std::sync::atomic::Ordering::Acquire) >> (w % 64) & 1 != 0
}

/// Whether every window of [a, e) is a view window.
pub fn view_span(a: u64, e: u64) -> bool {
    if !views_on() || e <= a {
        return false;
    }
    let win = mixed_window();
    let mut w = a & !(win - 1);
    while w < e {
        if !view_window(w) {
            return false;
        }
        w += win;
    }
    true
}

/// [lo, hi) clipped to the windows around `a` backed as its own is (views or
/// private memory): one GPU import cannot be of both.
pub fn same_backing(a: u64, lo: u64, hi: u64) -> (u64, u64) {
    if !views_on() {
        return (lo, hi);
    }
    let win = mixed_window();
    let v = view_window(a);
    let mut s = a & !(win - 1);
    while s > lo && s > GUEST_BASE && view_window(s - win) == v {
        s -= win;
    }
    let mut e = (a & !(win - 1)) + win;
    while e < hi && e < GUEST_END && view_window(e) == v {
        e += win;
    }
    (lo.max(s), hi.min(e))
}

#[cfg(test)]
mod same_backing_tests;

fn set_view(w: u64, on: bool) {
    use std::sync::atomic::Ordering;
    let i = ((w - GUEST_BASE) >> mixed_shift()) as usize;
    if on {
        MIXED_VIEW[i / 64].fetch_or(1 << (i % 64), Ordering::AcqRel);
    } else {
        MIXED_VIEW[i / 64].fetch_and(!(1 << (i % 64)), Ordering::AcqRel);
    }
}

/// The parts of guest [a, e) outside view windows.
fn private_parts(a: u64, e: u64) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (p, q) in window_pieces(a, e) {
        if view_window(p) {
            continue;
        }
        match out.last_mut() {
            Some(last) if last.1 == p => last.1 = q,
            _ => out.push((p, q)),
        }
    }
    out
}

/// Maps the whole windows of the chosen direct mapping [addr, addr+size)
/// (physical `phys`) that are still placeholders as views with aliases
/// (`view_rules`); returns how many.
fn mixed_views_make(addr: u64, size: u64, phys: u64, prot: u32) -> u64 {
    use crate::sections::{self as sec, Sec};
    use std::sync::atomic::Ordering;
    let win = mixed_window();
    let (mut w, end) = (addr.next_multiple_of(win), (addr + size) & !(win - 1));
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 16 {
        crate::info!("mem: chosen mapping {addr:#x}+{size:#x}: whole windows {w:#x}..{end:#x} (sections made: {})", sec::ready());
    }
    if w >= end {
        return 0;
    }
    if !sec::ready() {
        if let Err(e) = sec::reserve_aliases(GUEST_BASE, GUEST_END - GUEST_BASE, DMEM_SIZE, ANON_SIZE) {
            crate::warn!("mem: the mixed range's views need the sections and alias ranges: error {e} (mappings stay private)");
            return 0;
        }
    }
    let mut made = 0;
    while w < end {
        if mixed_made(w) || view_window(w) {
            VIEW_STATS[3].fetch_add(1, Ordering::Relaxed);
            w += win;
            continue;
        }
        let off = phys + (w - addr);
        mapped_over_gpu_writes(w, win, true, off);
        let _arm = reference_remap_guard();
        match sec::map_new_view(w, win, Sec::Dmem, off, win_prot(prot)) {
            Ok(()) => match sec::map_alias(w, win, Sec::Dmem, off) {
                Ok(slot) => {
                    VIEW_SLOTS.lock().insert(w, slot);
                    VIEWS_ON.store(true, Ordering::Release);
                    set_view(w, true);
                    mapping_settled(w, win, false);
                    VIEW_STATS[0].fetch_add(1, Ordering::Relaxed);
                    made += 1;
                }
                Err(e) => {
                    crate::warn!("mem: the mixed range's view at {w:#x}: {e} (the window stays private)");
                    let _ = sec::unmap_view(w);
                }
            },
            Err(e) => crate::warn!("mem: the mixed range's view at {w:#x}: {e} (the window stays private)"),
        }
        w += win;
    }
    made
}

/// Unmaps view window `w`: its guest view now (a placeholder again), its
/// alias once no GPU import may use it (`sections::alias_unref`).
fn mixed_view_release(w: u64) {
    let win = mixed_window();
    {
        let _readers_out = GUEST_READERS.write();
        let _arm = reference_remap_guard();
        if let Err(e) = crate::sections::unmap_view(w) {
            crate::warn!("mem: {e}");
        }
        set_view(w, false);
        mapping_settled(w, win, false);
    }
    if let Some(slot) = VIEW_SLOTS.lock().remove(&w) {
        crate::sections::alias_unref(w, win, slot, crate::gpu::imports_may_cover);
    }
    VIEW_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// View window `w` becomes private memory with the same contents (its
/// mapping is split inside it: views cannot be unmapped in part): GPU work
/// writing it through its alias is waited for, its pages copied out, the
/// view released, the window made private and its pages committed with the
/// copy and the mapping's protection `prot`.
fn mixed_view_privatize(w: u64, prot: u32) {
    use std::sync::atomic::Ordering;
    let win = mixed_window();
    if let Some(seq) = pending_gpu_writes(w, win) {
        if !crate::gpu::exec::wait_done_for(seq, std::time::Duration::from_secs(2)) {
            crate::warn!("mem: view window {w:#x} made private while batch {seq} may still write it");
        }
    }
    let mut copy = vec![0u8; win as usize];
    {
        let _readers_out = GUEST_READERS.write();
        let _arm = reference_remap_guard();
        // (Readable first: the guest's protection may forbid our reads.)
        let mut old = 0u32;
        unsafe {
            VirtualProtect(w as _, win as usize, PAGE_READONLY, &mut old);
            std::ptr::copy_nonoverlapping(w as *const u8, copy.as_mut_ptr(), win as usize);
        }
        if let Err(e) = crate::sections::unmap_view(w) {
            crate::warn!("mem: {e}");
        }
        set_view(w, false);
        mapping_settled(w, win, false);
    }
    if let Some(slot) = VIEW_SLOTS.lock().remove(&w) {
        crate::sections::alias_unref(w, win, slot, crate::gpu::imports_may_cover);
    }
    let ok = mixed_make(w, w + win).is_ok() && {
        let _readers_out = GUEST_READERS.write();
        let _arm = reference_remap_guard();
        let p = unsafe { VirtualAlloc(w as _, win as usize, MEM_COMMIT, PAGE_READWRITE) };
        if !p.is_null() {
            let mut old = 0u32;
            unsafe {
                std::ptr::copy_nonoverlapping(copy.as_ptr(), w as *mut u8, win as usize);
                VirtualProtect(w as _, win as usize, win_prot(prot), &mut old);
            }
        }
        mapping_settled(w, win, false);
        !p.is_null()
    };
    let n = VIEW_STATS[2].fetch_add(1, Ordering::Relaxed);
    if !ok {
        crate::error!("mem: view window {w:#x} could not be made private: its contents are lost");
    } else if n < 8 {
        crate::info!("mem: view window {w:#x} made private (its mapping split inside it)");
    }
}

/// The views' part of the mixed range's state.
fn views_state() -> String {
    let v: Vec<u64> = VIEW_STATS.iter().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)).collect();
    format!(
        "; views ({}): {} windows made ({} MiB live), {} released, {} made private again, {} windows of chosen mappings left private; {} takes of view windows ({:.2} us each) reported {} pages{}",
        view_rules().iter().map(|(n, s)| format!("'{n}' of {} MiB", s >> 20)).collect::<Vec<_>>().join(", "),
        v[0],
        VIEW_SLOTS.lock().len() as u64 * (mixed_window() >> 20),
        v[1],
        v[2],
        v[3],
        v[4],
        v[6] as f64 / v[4].max(1) as f64 / 1000.0,
        v[5],
        crate::gpu::resident::view_census()
    )
}

/// The mixed range's state, for the start-up log and the status.
fn mixed_state() -> String {
    let v: Vec<u64> = MIXED_STATS.iter().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)).collect();
    let who: Vec<String> = WW_WHO_NAMES.iter().zip(MIXED_SPLIT_WHO.iter()).map(|(n, c)| (n, c.load(std::sync::atomic::Ordering::Relaxed))).filter(|(_, c)| *c > 0).map(|(n, c)| format!("{n} {c}")).collect();
    let views = if view_rules().is_empty() { String::new() } else { views_state() };
    format!("mixed range: {} windows of {} MiB made ({} failed), {} host calls and {} takes split at window boundaries (takes by caller: {}){views}", v[0], mixed_window() >> 20, v[1], v[2], v[3], who.join(", "))
}

/// Whether CPU writes to the guest range are tracked (`take_written`):
/// write watching, or page protection for section-backed memory.
pub fn write_watched() -> bool {
    WRITE_WATCH.load(std::sync::atomic::Ordering::Acquire) || crate::sections::on()
}

/// Write watching of the guest range, for the start-up log.
pub fn write_watch_state() -> String {
    match (write_watched(), WRITE_WATCH_ERROR.load(std::sync::atomic::Ordering::Acquire)) {
        (true, _) if mixed() => format!("on ({})", mixed_state()),
        (true, _) => "on".into(),
        (false, 0) => "off".into(),
        (false, e) => format!("off (reserving with write watch failed: error {e})"),
    }
}

/// Statistics of `take_written`: [calls, ns, pages reported].
pub static WRITE_WATCH_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
/// Takes that the probe query found clean (`tune ww_probe`).
pub static PROBE_CLEAN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// `take_written` by caller (`WW_WHO_NAMES`) and by size (log2 of the 4 KiB
/// pages, the last bucket 2^20 and more): [calls, ns, found clean by the
/// probe] (profile windows).
pub static WW_BY_WHO: [[std::sync::atomic::AtomicU64; 3]; 10] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 10];
pub static WW_BY_SIZE: [[std::sync::atomic::AtomicU64; 3]; 21] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 21];
pub const WW_WHO_NAMES: [&str; 10] = ["copy-cache checks", "copy-cache inserts", "homes watch", "texture scrubbing", "texture re-uploads", "homes candidates", "shadow windows", "other", "resident data", "front end 2"];
/// `take_written` for front end 2's placements (`gpu::fe2`).
pub const WW_WHO_FE2: usize = 9;

/// Queries in flight (`InFlight`), and the calls and ns by how many other
/// queries were in flight when each began (0..7, 8 or more).
static WW_INFLIGHT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WW_BY_CONC: [[std::sync::atomic::AtomicU64; 3]; 9] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 9];

/// A query in flight (counted while it lives); `others`: those in flight
/// when it began.
struct InFlight {
    others: u64,
}

impl InFlight {
    fn new() -> InFlight {
        InFlight { others: WW_INFLIGHT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) }
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        WW_INFLIGHT.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The slow ones by caller: [of 1 ms or more, of 5 ms or more, their ns,
/// the longest's ns] (stutters' takes of a few pages took 12-16 ms at
/// Castlewall's arrival, FINDINGS.md 2026-10-31).
pub static WW_TAIL: [[std::sync::atomic::AtomicU64; 4]; 10] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 4] }; 10];

fn ww_note(who: usize, pages: u64, ns: u64, clean: bool, others: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if crate::gpu::epochcensus::on() {
        crate::gpu::epochcensus::query_note(others, ns);
    }
    if ns >= 1_000_000 {
        let t = &WW_TAIL[who.min(9)];
        t[0].fetch_add(1, Relaxed);
        if ns >= 5_000_000 {
            t[1].fetch_add(1, Relaxed);
        }
        t[2].fetch_add(ns, Relaxed);
        t[3].fetch_max(ns, Relaxed);
    }
    let b = (64 - pages.max(1).leading_zeros() as usize - 1).min(20);
    for s in [&WW_BY_WHO[who.min(9)], &WW_BY_SIZE[b], &WW_BY_CONC[(others as usize).min(8)]] {
        s[0].fetch_add(1, Relaxed);
        s[1].fetch_add(ns, Relaxed);
        s[2].fetch_add(clean as u64, Relaxed);
    }
}

/// The breakdown of `take_written` since the last profile reset.
pub fn ww_lines() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let f = |s: &[std::sync::atomic::AtomicU64; 3]| {
        let n = s[0].load(Relaxed);
        format!("{n} ({:.1} us, {} clean)", s[1].load(Relaxed) as f64 / n.max(1) as f64 / 1000.0, s[2].load(Relaxed))
    };
    let who: Vec<String> = WW_WHO_NAMES.iter().zip(WW_BY_WHO.iter()).filter(|(_, s)| s[0].load(Relaxed) > 0).map(|(n, s)| format!("{n} {}", f(s))).collect();
    let size: Vec<String> = WW_BY_SIZE.iter().enumerate().filter(|(_, s)| s[0].load(Relaxed) > 0).map(|(k, s)| format!("{}+ {}", 1u64 << k, f(s))).collect();
    let conc: Vec<String> = WW_BY_CONC.iter().enumerate().filter(|(_, s)| s[0].load(Relaxed) > 0).map(|(k, s)| format!("{k}{} {}", if k == 8 { "+" } else { "" }, f(s))).collect();
    let tail: Vec<String> = WW_WHO_NAMES
        .iter()
        .zip(WW_TAIL.iter())
        .filter(|(_, t)| t[0].load(Relaxed) > 0)
        .map(|(n, t)| format!("{n} {} (5 ms or more {}; {} ms, longest {:.1} ms)", t[0].load(Relaxed), t[1].load(Relaxed), t[2].load(Relaxed) / 1_000_000, t[3].load(Relaxed) as f64 / 1e6))
        .collect();
    format!("    write-watch queries by caller: {}\n    by pages: {}\n    by other queries in flight when one began: {}\n    of 1 ms or more by caller: {}\n", who.join(", "), size.join(", "), conc.join(", "), tail.join(", ")) + &ww_census_lines()
}

pub fn ww_reset() {
    use std::sync::atomic::Ordering::Relaxed;
    for c in WW_BY_WHO.iter().chain(WW_BY_SIZE.iter()).chain(WW_BY_CONC.iter()).flatten().chain(WW_TAIL.iter().flatten()) {
        c.store(0, Relaxed);
    }
}

/// The 4 KiB pages of guest [base, base+size) the CPU wrote since they were
/// last taken (their write marks are reset), into `out` (page addresses);
/// None without write watching or when the query fails (treat as written).
/// `who`: the caller (`WW_WHO_NAMES`; statistics).
/// Whether the CPU wrote guest page `page` (4 KiB) since its last take,
/// without resetting anything (a diagnosis's look: `DS_IMPORT_AUDIT_GPU`).
/// None: not write-watched memory or the query failed.
pub fn written_since_take(page: u64) -> Option<bool> {
    let _gate = save_gate();
    let mut addrs = [std::ptr::null_mut::<std::ffi::c_void>(); 1];
    let mut count: usize = 1;
    let mut gran = 0u32;
    let r = unsafe { GetWriteWatch(0, (page & !4095) as _, 4096, addrs.as_mut_ptr(), &mut count, &mut gran) };
    (r == 0).then_some(count != 0 || debt_has(page & !4095))
}

// ---------------------------------------------------------------------------------------------
// The saved-frame tool's takes (`gpu::replay`, `native_frame::save`)
// ---------------------------------------------------------------------------------------------
//
// The tool resets the CPU's write marks at every title submission to learn in which interval each page was written. A
// reset takes the marks from the other callers (front end 2, the precache, `gpu::zk`), so each page the tool's own
// takes reset goes into a debt (`WW_DEBT`) that the next take of another caller covering it receives, and that the
// callers' queries that reset nothing report too: they see what they would have seen without the tool. The other way
// round, while a tool is armed (`WW_SAVE`) the pages another caller's take resets are noted (`WW_NOTES`) for the tool's
// next take. One lock (`WW_NOTES`) keeps a tool take and another caller's takes and queries from interleaving, so a page
// lands in one interval of the tool, never none, and no query runs between a tool query's reset and the debt that pays
// it (`SaveGate`). With no tool armed the costs are two atomic adds and two loads per take or query (`SaveGate`,
// `WW_DEBT_N`).

/// A saved-frame tool is armed: other callers' resetting takes note the pages they reset.
static WW_SAVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Pages the tool's takes reset that no other caller's take has received since (page addresses).
static WW_DEBT: Mutex<BTreeSet<u64>> = Mutex::new(BTreeSet::new());
/// The debt's size (read without the lock).
static WW_DEBT_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Pages other callers' takes reset while the tool is armed, until the tool's next take. Held across the resets of every
/// take while armed.
static WW_NOTES: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Write-watch takes and queries of other callers that began with no tool armed and have not ended (`save_ww_arm` waits
/// for them: none of them overlaps a tool take).
static WW_UNNOTED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// A resetting query of another caller failed while a tool was armed: the pages it reset are unknown, so the tool's next
/// take fails (its interval is named `cpu_take_failed`).
static WW_NOTES_LOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Arms (or, with `false`, disarms) the tool's side of the write marks. Disarming drops the notes; the debt stays. Arming
/// returns once every take or query of another caller that began unarmed has ended, so each later one holds `WW_NOTES`
/// (its resets are noted, and it never runs between a tool query's reset and the debt that pays it).
pub fn save_ww_arm(on: bool) {
    save_ww_arm_noted(on, None);
}

/// `save_ww_arm`, with the notes it would drop kept: the pages other callers' takes reset since the tool's last take go into `kept`
/// (unsorted, page addresses). Returns false when a resetting query of another caller failed meanwhile (those pages are unknown:
/// `kept` is then incomplete). One lock, no extra work when `kept` is None.
pub fn save_ww_arm_noted(on: bool, kept: Option<&mut Vec<u64>>) -> bool {
    use std::sync::atomic::Ordering::SeqCst;
    WW_SAVE.store(on, SeqCst);
    if on {
        while WW_UNNOTED.load(SeqCst) != 0 {
            std::thread::yield_now();
        }
    }
    let mut n = WW_NOTES.lock();
    match kept {
        Some(k) => k.extend(n.drain(..)),
        None => n.clear(),
    }
    !WW_NOTES_LOST.swap(false, SeqCst)
}

/// Another caller's take or query, as the tool sees it: with a tool armed it holds `WW_NOTES` (no tool take interleaves);
/// otherwise it is counted in `WW_UNNOTED` until it ends. With no tool armed the cost is two atomic adds and a load.
struct SaveGate {
    notes: Option<parking_lot::MutexGuard<'static, Vec<u64>>>,
}

fn save_gate() -> SaveGate {
    use std::sync::atomic::Ordering::SeqCst;
    WW_UNNOTED.fetch_add(1, SeqCst);
    if WW_SAVE.load(SeqCst) {
        WW_UNNOTED.fetch_sub(1, SeqCst);
        SaveGate { notes: Some(WW_NOTES.lock()) }
    } else {
        SaveGate { notes: None }
    }
}

impl SaveGate {
    /// The pages this take reset, for the tool's next take.
    fn note(&mut self, pages: &[u64]) {
        if let Some(n) = self.notes.as_mut() {
            n.extend_from_slice(pages);
        }
    }

    /// A resetting query failed: with a tool armed its next take fails.
    fn failed(&self) {
        if self.notes.is_some() {
            WW_NOTES_LOST.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

impl Drop for SaveGate {
    fn drop(&mut self) {
        if self.notes.is_none() {
            WW_UNNOTED.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

/// (Tests only.) The locks and helpers that keep one test's process-wide state from reaching another test.
#[cfg(test)]
#[path = "test_state.rs"]
pub(crate) mod test_state;

/// (Tests.) The tests that read or change the tool's debt and notes take this: they share the process.
#[cfg(test)]
pub(crate) use test_state::SAVE as SAVE_STATE_TEST;

/// (Tests.) The debt's size and the notes held: both zero when no tool was ever armed.
#[cfg(test)]
pub(crate) fn save_state_len() -> (usize, usize) {
    (WW_DEBT_N.load(std::sync::atomic::Ordering::Relaxed), WW_NOTES.lock().len())
}

/// Whether the tool's takes can be made: write watching on guest memory, not section-backed, no view windows.
pub fn save_ww_possible() -> bool {
    write_watched() && !crate::sections::on() && !views_on()
}

fn debt_has(page: u64) -> bool {
    WW_DEBT_N.load(std::sync::atomic::Ordering::Relaxed) != 0 && WW_DEBT.lock().contains(&page)
}

fn debt_add(pages: &[u64]) {
    if pages.is_empty() {
        return;
    }
    let mut g = WW_DEBT.lock();
    g.extend(pages.iter().copied());
    WW_DEBT_N.store(g.len(), std::sync::atomic::Ordering::Relaxed);
}

/// The debt's pages in [lo, hi) (sorted), left in the debt.
fn debt_in(lo: u64, hi: u64) -> Vec<u64> {
    if WW_DEBT_N.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return Vec::new();
    }
    WW_DEBT.lock().range(lo..hi).copied().collect()
}

/// `out[first..]` sorted and without duplicates.
fn sort_dedup_from(out: &mut Vec<u64>, first: usize) {
    out[first..].sort_unstable();
    let mut w = first;
    for r in first..out.len() {
        if r == first || out[r] != out[w - 1] {
            out[w] = out[r];
            w += 1;
        }
    }
    out.truncate(w);
}

/// Moves the debt's pages in [lo, hi) into `out` (a take of another caller receives them) and leaves `out[first..]`
/// sorted and without duplicates.
fn debt_take(lo: u64, hi: u64, out: &mut Vec<u64>, first: usize) {
    if WW_DEBT_N.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return;
    }
    let mut g = WW_DEBT.lock();
    let pages: Vec<u64> = g.range(lo..hi).copied().collect();
    if pages.is_empty() {
        return;
    }
    for p in &pages {
        g.remove(p);
    }
    WW_DEBT_N.store(g.len(), std::sync::atomic::Ordering::Relaxed);
    drop(g);
    out.extend(pages);
    sort_dedup_from(out, first);
}

/// The debt's pages in [lo, hi) added to `out[first..]` (sorted, no duplicates), left in the debt: for the queries that
/// reset nothing.
fn debt_report(lo: u64, hi: u64, out: &mut Vec<u64>, first: usize) {
    let pages = debt_in(lo, hi);
    if pages.is_empty() {
        return;
    }
    out.extend(pages);
    sort_dedup_from(out, first);
}

/// The mapped Direct and Flexible memory split at the windows' boundaries, each piece inside one made window: what a
/// tool take queries. None where a view window is in the range.
fn save_pieces() -> Option<Vec<(u64, u64)>> {
    let mut runs: Vec<(u64, u64)> = Vec::new();
    {
        let st = MEM.lock();
        for v in st.vmas.values().filter(|v| matches!(v.kind, VmaKind::Direct | VmaKind::Flexible) && v.prot != 0) {
            match runs.last_mut() {
                Some(l) if l.1 == v.start => l.1 = v.end(),
                _ => runs.push((v.start, v.end())),
            }
        }
    }
    let mut out = Vec::new();
    for (lo, hi) in runs {
        for (a, e) in window_pieces(lo, hi) {
            if view_window(a) {
                return None;
            }
            if mixed() && !mixed_made(a) {
                continue;
            }
            out.push((a, e));
        }
    }
    Some(out)
}

/// The guest memory a saved frame's hold copy can cover: the mapped Direct and Flexible memory the tool's takes watch
/// (`save_pieces`), as sorted, disjoint [start, end) runs. Empty where the takes cannot be made (`save_ww_possible`): then
/// no page is reported written and none needs its start copied. One pass over the mapping table, once per hold.
pub fn save_copy_runs() -> Vec<(u64, u64)> {
    if !save_ww_possible() {
        return Vec::new();
    }
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for (a, e) in save_pieces().unwrap_or_default() {
        match runs.last_mut() {
            Some(l) if l.1 == a => l.1 = e,
            _ => runs.push((a, e)),
        }
    }
    runs
}

/// The resetting queries of `pieces` into `out`; false when one failed (the pages found before it are in `out`).
fn save_take_pieces(pieces: &[(u64, u64)], out: &mut Vec<u64>) -> bool {
    let mut addrs = vec![std::ptr::null_mut::<std::ffi::c_void>(); 16384];
    for &(a, e) in pieces {
        let mut at = a;
        while at < e {
            let mut count: usize = addrs.len();
            let mut gran = 0u32;
            if unsafe { GetWriteWatch(WRITE_WATCH_FLAG_RESET, at as _, (e - at) as usize, addrs.as_mut_ptr(), &mut count, &mut gran) } != 0 {
                return false;
            }
            out.extend(addrs[..count].iter().map(|&p| p as u64));
            if count < addrs.len() {
                break;
            }
            at = addrs[count - 1] as u64 + 4096;
        }
    }
    true
}

/// One tool take over `pieces`: the pages written since the last tool take, resetting their marks, into `out` (sorted,
/// no duplicates): the pages the queries found (they go into the debt) and the pages other callers' takes reset since
/// (`WW_NOTES`).
fn save_take_in(pieces: &[(u64, u64)], out: &mut Vec<u64>) -> bool {
    let first = out.len();
    let resets = cell_watch::reset_guard();
    let mut notes = WW_NOTES.lock();
    let ok = save_take_pieces(pieces, out);
    cell_watch::taken(&out[first..]);
    if !ok {
        for &(a, e) in pieces { cell_watch::lost(a, e) }
    }
    drop(resets);
    debt_add(&out[first..]);
    out.extend(notes.drain(..));
    let lost = WW_NOTES_LOST.swap(false, std::sync::atomic::Ordering::SeqCst);
    drop(notes);
    sort_dedup_from(out, first);
    ok && !lost
}

/// The tool's take: the pages of the mapped Direct and Flexible memory the CPU wrote since the last tool take (page
/// addresses, sorted), their marks reset. None where it cannot be made (`save_ww_possible`, a view window, a failed
/// query: treat the interval as unknown).
pub fn save_take(out: &mut Vec<u64>) -> Option<()> {
    if !save_ww_possible() {
        return None;
    }
    let pieces = save_pieces()?;
    save_take_in(&pieces, out).then_some(())
}

pub fn take_written(base: u64, size: u64, out: &mut Vec<u64>, who: usize) -> Option<()> {
    if crate::gpu::native_frame::selected() {
        return native_take_written(base, size, out, who);
    }
    let first = out.len();
    // (The pages a take resets are recorded before a cell claim's check can look: `cell_watch`.)
    let resets = cell_watch::reset_guard();
    let r = take_written_census(base, size, out, who);
    match r {
        Some(()) => cell_watch::taken(&out[first..]),
        None if write_watched() && !crate::sections::on() => cell_watch::lost(base, base.saturating_add(size)),
        None => {}
    }
    drop(resets);
    if ww_census_on() && out.len() > first {
        ww_census(&out[first..]);
    }
    // (Pages found written lose their zero-known bits before the next zero store over them:
    // the take resets what the store's own query would see.)
    if out.len() > first {
        crate::gpu::zk::cpu_written(&out[first..]);
    }
    r
}

pub(crate) fn native_take_written(base: u64, size: u64, out: &mut Vec<u64>, who: usize) -> Option<()> {
    let _resets = cell_watch::reset_guard();
    native_take_under_guard(base, size, out, who)
}

/// Native queries never enter the reference resident mirror. The caller
/// holds the reset guard until the result is published to the ledger.
pub(crate) fn native_take_under_guard(base: u64, size: u64, out: &mut Vec<u64>, who: usize) -> Option<()> {
    if size == 0 || !write_watched() || crate::sections::on() {
        return None;
    }
    let lo = base & !4095;
    let hi = base.checked_add(size)?.checked_add(4095)? & !4095;
    if lo < GUEST_BASE || hi > GUEST_END {
        return None;
    }
    let first = out.len();
    let result = if mixed() {
        note_mixed_watch_split(lo, hi, who);
        window_pieces(lo, hi).try_for_each(|(a, e)| {
            if view_window(a) || !mixed_made(a) { return None; }
            take_written_query(a, e, out, who)
        })
    } else {
        take_written_query(lo, hi, out, who)
    };
    if result.is_some() {
        cell_watch::taken(&out[first..]);
    } else {
        cell_watch::lost(lo, hi);
        out.truncate(first);
    }
    result
}

/// A returned kernel byte count is exact. Keep it tied to the backing
/// valid before the operation. Fall back to possible-write evidence if
/// the range or the map cannot be proven.
pub(crate) fn record_cpu_port_write(base: u64, len: u64, generation: Option<u64>) {
    use std::sync::atomic::Ordering::Acquire;
    let Some(end) = base.checked_add(len) else { return };
    let base = base.max(GUEST_BASE);
    let end = end.min(GUEST_END);
    if base >= end {
        return;
    }
    if let Some(mem) = MEM.try_lock() {
        let now = MAP_GEN.load(Acquire);
        if generation == Some(now) {
            mem.record_cpu_port_runs(base, end, now);
            return;
        }
    }
    cell_watch::lost(base, end);
}

/// The pages of guest [lo, hi) written since their last take, into `out` (page addresses in
/// order), resetting nothing (`gpu::zk`: the pages of a zero store the CPU wrote); None where a
/// query cannot tell (no write watching, section-backed memory, a view window, whose writes
/// faults tell).
pub fn written_pages(lo: u64, hi: u64, out: &mut Vec<u64>) -> Option<()> {
    if !write_watched() || crate::sections::on() || hi <= lo {
        return None;
    }
    let first = out.len();
    let _gate = save_gate();
    let mut addrs = vec![std::ptr::null_mut::<std::ffi::c_void>(); 4096];
    let mut query = |a: u64, e: u64, out: &mut Vec<u64>| -> Option<()> {
        let mut at = a;
        while at < e {
            let mut count: usize = addrs.len();
            let mut gran = 0u32;
            if unsafe { GetWriteWatch(0, at as _, (e - at) as usize, addrs.as_mut_ptr(), &mut count, &mut gran) } != 0 {
                return None;
            }
            out.extend(addrs[..count].iter().map(|&p| p as u64));
            if count < addrs.len() {
                break;
            }
            at = addrs[count - 1] as u64 + 4096;
        }
        Some(())
    };
    let (lo, hi) = (lo & !4095, hi.next_multiple_of(4096));
    if mixed() {
        for (a, e) in window_pieces(lo, hi) {
            if view_window(a) {
                return None;
            }
            if mixed_made(a) {
                query(a, e, out)?;
            }
        }
    } else {
        query(lo, hi, out)?;
    }
    // (The pages a saved-frame tool's takes reset are still owed to the callers: they are reported too.)
    debt_report(lo, hi, out, first);
    Some(())
}

/// `DS_WW_CENSUS=1` (diagnosis; docs/FRONTEND3.md, sizing a take per title
/// submission): where front end 2's per-binding takes find the CPU's writes,
/// by 64 MiB window, and how many windows each epoch's writes touch (epochs
/// end at title submissions and CPU-released waits, `precache::epoch`).
fn ww_census_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_WW_CENSUS").ok().as_deref() == Some("1"))
}

/// window -> pages found written; the current epoch, its windows and pages;
/// closed epochs with writes: [count, windows summed, pages summed] and a
/// histogram of their windows (1, 2, 3, 4-7, 8+); pages each closed epoch.
struct WwCensus {
    by_window: std::collections::HashMap<u64, u64>,
    /// 1 MiB granule -> pages found written.
    by_mib: std::collections::HashMap<u64, u64>,
    epoch: u64,
    epoch_windows: std::collections::HashSet<u64>,
    epoch_pages: u64,
    closed: [u64; 3],
    hist: [u64; 5],
    pages_in_epochs: Vec<u64>,
}

static WW_CENSUS: Mutex<Option<WwCensus>> = Mutex::new(None);

fn ww_census(pages: &[u64]) {
    let ep = crate::gpu::precache::epoch();
    let mut g = WW_CENSUS.lock();
    let c = g.get_or_insert_with(|| WwCensus { by_window: Default::default(), by_mib: Default::default(), epoch: ep, epoch_windows: Default::default(), epoch_pages: 0, closed: [0; 3], hist: [0; 5], pages_in_epochs: Vec::new() });
    if c.epoch != ep {
        if !c.epoch_windows.is_empty() {
            let n = c.epoch_windows.len() as u64;
            c.closed[0] += 1;
            c.closed[1] += n;
            c.closed[2] += c.epoch_pages;
            c.hist[match n {
                1 => 0,
                2 => 1,
                3 => 2,
                4..=7 => 3,
                _ => 4,
            }] += 1;
            if c.pages_in_epochs.len() < 1 << 16 {
                c.pages_in_epochs.push(c.epoch_pages);
            }
        }
        c.epoch = ep;
        c.epoch_windows.clear();
        c.epoch_pages = 0;
    }
    for &p in pages {
        *c.by_window.entry(p >> 26).or_insert(0) += 1;
        *c.by_mib.entry(p >> 20).or_insert(0) += 1;
        c.epoch_windows.insert(p >> 26);
    }
    c.epoch_pages += pages.len() as u64;
}

/// The census as a status line (`DS_WW_CENSUS=1`).
pub fn ww_census_lines() -> String {
    if !ww_census_on() {
        return String::new();
    }
    let g = WW_CENSUS.lock();
    let Some(c) = g.as_ref() else { return String::new() };
    let flips = crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed).max(1) as f64;
    let mut w: Vec<(u64, u64)> = c.by_window.iter().map(|(&k, &v)| (k, v)).collect();
    w.sort_by(|a, b| b.1.cmp(&a.1));
    let total: u64 = w.iter().map(|x| x.1).sum();
    let top: Vec<String> = w.iter().take(12).map(|(k, v)| format!("{:#x} {:.1}", k << 26, *v as f64 / flips)).collect();
    let mut m: Vec<u64> = c.by_mib.values().copied().collect();
    m.sort_unstable_by(|a, b| b.cmp(a));
    let cover = |share: f64| {
        let (mut acc, mut k) = (0u64, 0usize);
        while k < m.len() && (acc as f64) < share * total as f64 {
            acc += m[k];
            k += 1;
        }
        k
    };
    let mib = format!("; 1 MiB granules written: {}, holding half the pages {}, 90% {}, 99% {}", m.len(), cover(0.5), cover(0.9), cover(0.99));
    let mut pe = c.pages_in_epochs.clone();
    pe.sort_unstable();
    let pct = |q: f64| pe.get(((pe.len().max(1) as f64 - 1.0) * q).round() as usize).copied().unwrap_or(0);
    format!(
        "    write-watch census (since boot, {flips:.0} flips): pages found written {:.1} a flip in {} windows of 64 MiB, a flip by window: {}; epochs with writes {:.1} a flip, windows each {:.2} on average (1: {}, 2: {}, 3: {}, 4-7: {}, 8+: {}), pages each p50 {} p90 {} max {}\n",
        total as f64 / flips,
        w.len(),
        top.join(", "),
        c.closed[0] as f64 / flips,
        c.closed[1] as f64 / c.closed[0].max(1) as f64,
        c.hist[0],
        c.hist[1],
        c.hist[2],
        c.hist[3],
        c.hist[4],
        pct(0.5),
        pct(0.9),
        pe.last().copied().unwrap_or(0)
    )
    .replace("
", &(mib + "
"))
}

fn take_written_census(base: u64, size: u64, out: &mut Vec<u64>, who: usize) -> Option<()> {
    use std::sync::atomic::Ordering::Relaxed;
    if crate::sections::on() {
        let inflight = InFlight::new();
        let t = std::time::Instant::now();
        let r = crate::gpu::resident::take_written(base, size, out);
        let ns = t.elapsed().as_nanos() as u64;
        ww_note(who, size.div_ceil(4096), ns, out.is_empty(), inflight.others);
        WRITE_WATCH_STATS[0].fetch_add(1, Relaxed);
        WRITE_WATCH_STATS[1].fetch_add(ns, Relaxed);
        WRITE_WATCH_STATS[2].fetch_add(out.len() as u64, Relaxed);
        return r;
    }
    if !write_watched() || size == 0 {
        return None;
    }
    let (lo, hi) = (base & !4095, (base + size).next_multiple_of(4096));
    take_written_inner(lo, hi, out, who)
}

fn take_written_inner(lo: u64, hi: u64, out: &mut Vec<u64>, who: usize) -> Option<()> {
    if mixed() {
        // One query per window's allocation (none may span two); a window
        // never made holds no written page.
        if lo < GUEST_BASE || hi > GUEST_END {
            return None;
        }
        let split = note_mixed_watch_split(lo, hi, who);
        if split || views_on() {
            for (a, e) in window_pieces(lo, hi) {
                if view_window(a) {
                    // (Views have no write watching: their pages are armed
                    // through the host and faults tell their writes.)
                    let (first, t) = (out.len(), std::time::Instant::now());
                    crate::gpu::resident::take_written(a, e - a, out)?;
                    VIEW_STATS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    VIEW_STATS[5].fetch_add((out.len() - first) as u64, std::sync::atomic::Ordering::Relaxed);
                    VIEW_STATS[6].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                } else if mixed_made(a) {
                    take_written_query(a, e, out, who)?;
                }
            }
            return Some(());
        }
        if !mixed_made(lo) {
            return Some(());
        }
    }
    take_written_query(lo, hi, out, who)
}

fn note_mixed_watch_split(lo: u64, hi: u64, who: usize) -> bool {
    let split = lo >> mixed_shift() != (hi - 1) >> mixed_shift();
    if split {
        MIXED_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        MIXED_SPLIT_WHO[who.min(9)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    split
}

/// Front end 4's census (`engine::arena_scan_census`): pages of [lo, hi)
/// written since their last take, by write-watch queries that reset nothing
/// (one per window piece; front end 2's takes see the same pages after it).
/// (pages, queries); None where the memory is not write-watched.
pub fn query_written(lo: u64, hi: u64) -> Option<(u64, u64)> {
    if !write_watched() || crate::sections::on() || hi <= lo {
        return None;
    }
    let _gate = save_gate();
    let mut addrs = vec![std::ptr::null_mut::<std::ffi::c_void>(); 4096];
    let (mut pages, mut calls) = (0u64, 0u64);
    let mut query = |a: u64, e: u64| -> Option<()> {
        let mut at = a;
        while at < e {
            let mut count: usize = addrs.len();
            let mut gran = 0u32;
            calls += 1;
            if unsafe { GetWriteWatch(0, at as _, (e - at) as usize, addrs.as_mut_ptr(), &mut count, &mut gran) } != 0 {
                return None;
            }
            pages += count as u64;
            if count < addrs.len() {
                break;
            }
            at = addrs[count - 1] as u64 + 4096;
        }
        Some(())
    };
    let (lo, hi) = (lo & !4095, hi.next_multiple_of(4096));
    if mixed() {
        for (a, e) in window_pieces(lo, hi) {
            if !view_window(a) && mixed_made(a) {
                query(a, e)?;
            }
        }
    } else {
        query(lo, hi)?;
    }
    // (The pages a saved-frame tool's takes reset are still owed to the callers: counted too. A page in the debt that
    // was written again is counted once: the pages found are listed only while the debt holds any in the range.)
    let debt = debt_in(lo, hi);
    if !debt.is_empty() {
        let mut found = Vec::new();
        written_pages_raw(lo, hi, &mut found);
        let extra = debt.iter().filter(|p| found.binary_search(p).is_err()).count() as u64;
        pages += extra;
    }
    Some((pages, calls))
}

/// The pages of [lo, hi) the operating system marks written (sorted), without the debt and resetting nothing.
fn written_pages_raw(lo: u64, hi: u64, out: &mut Vec<u64>) {
    let mut addrs = vec![std::ptr::null_mut::<std::ffi::c_void>(); 4096];
    let first = out.len();
    let pieces: Vec<(u64, u64)> = if mixed() { window_pieces(lo, hi).filter(|&(a, _)| !view_window(a) && mixed_made(a)).collect() } else { vec![(lo, hi)] };
    for (a, e) in pieces {
        let mut at = a;
        while at < e {
            let mut count: usize = addrs.len();
            let mut gran = 0u32;
            if unsafe { GetWriteWatch(0, at as _, (e - at) as usize, addrs.as_mut_ptr(), &mut count, &mut gran) } != 0 {
                break;
            }
            out.extend(addrs[..count].iter().map(|&p| p as u64));
            if count < addrs.len() {
                break;
            }
            at = addrs[count - 1] as u64 + 4096;
        }
    }
    sort_dedup_from(out, first);
}

/// One write-watch take of [lo, hi) (inside one allocation).
fn take_written_query(lo: u64, hi: u64, out: &mut Vec<u64>, who: usize) -> Option<()> {
    use std::sync::atomic::Ordering::Relaxed;
    let first = out.len();
    let inflight = InFlight::new();
    let t = std::time::Instant::now();
    // (A saved-frame tool armed: its takes and this take do not interleave, the pages reset here are noted for its next
    // take, and a failed resetting query fails that take.)
    let mut gate = save_gate();
    let mut addrs = [std::ptr::null_mut::<std::ffi::c_void>(); 256];
    let mut at = lo;
    if crate::gpu::tune::ww_probe() {
        // Clean ranges (most takes) end with one query that resets nothing;
        // otherwise the resetting queries start at the first written page.
        let mut count: usize = 1;
        let mut gran = 0u32;
        let r = unsafe { GetWriteWatch(0, lo as _, (hi - lo) as usize, addrs.as_mut_ptr(), &mut count, &mut gran) };
        if r == 0 && count == 0 {
            let ns = t.elapsed().as_nanos() as u64;
            ww_note(who, (hi - lo) / 4096, ns, true, inflight.others);
            WRITE_WATCH_STATS[0].fetch_add(1, Relaxed);
            WRITE_WATCH_STATS[1].fetch_add(ns, Relaxed);
            PROBE_CLEAN.fetch_add(1, Relaxed);
            debt_take(lo, hi, out, first);
            return Some(());
        }
        if r == 0 && count == 1 {
            at = (addrs[0] as u64).clamp(lo, hi);
        }
    }
    while at < hi {
        let mut count: usize = addrs.len();
        let mut gran = 0u32;
        let r = unsafe { GetWriteWatch(WRITE_WATCH_FLAG_RESET, at as _, (hi - at) as usize, addrs.as_mut_ptr(), &mut count, &mut gran) };
        if r != 0 {
            gate.failed();
            return None;
        }
        out.extend(addrs[..count].iter().map(|&a| a as u64));
        if count < addrs.len() {
            break;
        }
        // More than fit: continue after the last page reported.
        at = addrs[count - 1] as u64 + 4096;
    }
    gate.note(&out[first..]);
    debt_take(lo, hi, out, first);
    let ns = t.elapsed().as_nanos() as u64;
    ww_note(who, (hi - lo) / 4096, ns, false, inflight.others);
    WRITE_WATCH_STATS[0].fetch_add(1, Relaxed);
    WRITE_WATCH_STATS[1].fetch_add(ns, Relaxed);
    WRITE_WATCH_STATS[2].fetch_add(out.len() as u64, Relaxed);
    Some(())
}

/// Reserves the whole guest range (`reserve_guest_range_early`). Must run
/// before anything else allocates widely.
pub fn reserve_guest_range() -> Result<(), String> {
    // (Tried again for up to a second at the first allocation: `reserve_guest_range_early`.)
    reserve_guest_range_early();
    if !RESERVED_EARLY.load(std::sync::atomic::Ordering::Acquire) {
        let err = last_error();
        // Find what occupies the range for a useful diagnostic: each region's kind and, for a
        // module or a mapped file, its file (it names the program that put it there).
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let mut addr = GUEST_BASE;
        let mut busy = Vec::new();
        let mut private = false;
        while addr < GUEST_END {
            let n = unsafe { VirtualQuery(addr as _, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
            if n == 0 {
                break;
            }
            if info.State != MEM_FREE && info.Type != MEM_IMAGE && info.Type != MEM_MAPPED {
                private = true;
            }
            if info.State != MEM_FREE && busy.len() < 16 {
                let kind = match info.Type {
                    MEM_IMAGE => "a module",
                    MEM_MAPPED => "a mapped file",
                    _ => "private memory",
                };
                let mut name = [0u16; 512];
                let len = if info.Type == MEM_IMAGE || info.Type == MEM_MAPPED {
                    unsafe { windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW(windows_sys::Win32::System::Threading::GetCurrentProcess(), info.BaseAddress, name.as_mut_ptr(), name.len() as u32) as usize }
                } else {
                    0
                };
                let file = if len > 0 { format!(" {}", users_folder_hidden(&crate::log::redact(&String::from_utf16_lossy(&name[..len.min(name.len())])))) } else { String::new() };
                busy.push(format!("{:#x}+{:#x} {kind}{file}", info.BaseAddress as u64, info.RegionSize));
            }
            addr = info.BaseAddress as u64 + info.RegionSize as u64;
        }
        // (Private memory names no owner: the modules other programs put into this process
        // before it reserved the range are its likely owners, issue #15. Listed only then: a
        // module or mapped file names its own, and a bystander listed beside it would be blamed;
        // the review of 2026-11-25 evening.)
        let others = if private { foreign_modules() } else { Vec::new() };
        let others = if others.is_empty() { String::new() } else { format!("; private memory names no owner, other programs' modules loaded then: {}", others.join(", ")) };
        return Err(format!("reserving guest range failed (error {err}); occupied: {}{others}", busy.join("; ")));
    }
    Ok(())
}

/// The modules loaded in this process that are neither Windows' own (under its folder) nor this
/// program's (its folder): on a failed start, the likely owners of private memory in the guest
/// range, such as a tool another program puts into every process (issue #15). At most 16.
fn foreign_modules() -> Vec<String> {
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::ProcessStatus::{K32EnumProcessModules, K32GetModuleFileNameExW};
    use windows_sys::Win32::System::SystemInformation::GetSystemWindowsDirectoryW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let proc = unsafe { GetCurrentProcess() };
    // (The program itself, by its handle: its folder may be a drive's root, which the folder test
    // below leaves out, or unknown.)
    let exe = unsafe { GetModuleHandleW(std::ptr::null()) };
    let mut mods: [HMODULE; 512] = [std::ptr::null_mut(); 512];
    let mut needed = 0u32;
    if unsafe { K32EnumProcessModules(proc, mods.as_mut_ptr(), std::mem::size_of_val(&mods) as u32, &mut needed) } == 0 {
        return Vec::new();
    }
    let n = (needed as usize / std::mem::size_of::<HMODULE>()).min(mods.len());
    let mut wdir = [0u16; 260];
    let wl = unsafe { GetSystemWindowsDirectoryW(wdir.as_mut_ptr(), wdir.len() as u32) } as usize;
    let windows = if wl > 0 && wl < wdir.len() { format!("{}\\", String::from_utf16_lossy(&wdir[..wl]).trim_end_matches('\\').to_ascii_lowercase()) } else { String::new() };
    // (The program's folder, unless it is a drive's root: then every module on that drive would
    // be left out; the review of 2026-11-25 evening.)
    let own = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| format!("{}\\", d.to_string_lossy().trim_end_matches('\\').to_ascii_lowercase()))).filter(|d| d.len() > 3);
    let mut out = Vec::new();
    for &m in &mods[..n] {
        if m == exe {
            continue;
        }
        let mut name = [0u16; 512];
        let len = unsafe { K32GetModuleFileNameExW(proc, m, name.as_mut_ptr(), name.len() as u32) } as usize;
        if len == 0 || len >= name.len() {
            continue;
        }
        let path = String::from_utf16_lossy(&name[..len]);
        let low = path.to_ascii_lowercase();
        if (!windows.is_empty() && low.starts_with(&windows)) || own.as_deref().is_some_and(|d| low.starts_with(d)) {
            continue;
        }
        out.push(users_folder_hidden(&crate::log::redact(&path)));
        if out.len() == 16 {
            break;
        }
    }
    out
}

/// `path` with the folder after `\Users\` shown as `<user>`: a mapped file's name comes as a
/// device path (`\Device\HarddiskVolumeN\...`), which the log's own rule for the profile folder
/// does not meet (the review of 2026-11-25).
fn users_folder_hidden(path: &str) -> String {
    let low = path.to_ascii_lowercase();
    let Some(i) = low.find("\\users\\") else { return path.to_string() };
    let start = i + "\\users\\".len();
    let end = path[start..].find('\\').map_or(path.len(), |j| start + j);
    format!("{}<user>{}", &path[..start], &path[end..])
}

/// Host memory calls for guest mappings in the profile window
/// (`host_calls_line`): [commits, ns, decommits, ns, decommits deferred
/// under GPU imports, protection changes, ns, unmap notes, ns].
pub static HOST_CALLS: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];
static FAULTS_AT_RESET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Adds a call and its time to HOST_CALLS[k], [k + 1].
fn note_host_call(k: usize, t0: std::time::Instant) {
    use std::sync::atomic::Ordering::Relaxed;
    HOST_CALLS[k].fetch_add(1, Relaxed);
    HOST_CALLS[k + 1].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    // (A long one, its waits for the guest memory's readers and armings
    // included, is a hitch cause.)
    crate::gpu::hitch::note_since(crate::gpu::hitch::Kind::Mirror, t0, || ["a commit", "", "a decommit", "", "", "a protection change", "", "an unmap note"].get(k).copied().unwrap_or("a host memory call").to_string());
}

/// This process's page faults so far.
fn page_faults() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    let ok = unsafe { GetProcessMemoryInfo(windows_sys::Win32::System::Threading::GetCurrentProcess(), &mut c, c.cb) };
    if ok != 0 { c.PageFaultCount as u64 } else { 0 }
}

/// Clears the window's host-call counts (`profile reset`).
pub fn reset_host_calls() {
    use std::sync::atomic::Ordering::Relaxed;
    for c in &HOST_CALLS {
        c.store(0, Relaxed);
    }
    FAULTS_AT_RESET.store(page_faults(), Relaxed);
}

/// One profile line: the window's host memory calls and page faults.
pub fn host_calls_line() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let v: Vec<u64> = HOST_CALLS.iter().map(|c| c.load(Relaxed)).collect();
    let faults = page_faults().saturating_sub(FAULTS_AT_RESET.load(Relaxed));
    format!(
        "    host memory calls in the window: commits {} ({} ms), decommits {} ({} ms; {} more deferred under GPU imports), protection changes {} ({} ms), unmap notes {} ({} ms); page faults {}\n",
        v[0],
        v[1] / 1_000_000,
        v[2],
        v[3] / 1_000_000,
        v[4],
        v[5],
        v[6] / 1_000_000,
        v[7],
        v[8] / 1_000_000,
        faults
    )
}

/// A commit Windows refused for want of memory (its commit limit: RAM and page file): tried
/// again for about 3 s while memory frees up, then the game ends with a message (the title
/// would fail on the refused mapping in a way the player cannot read). Other failures: false.
fn commit_retry(a: u64, n: u64, prot: u32) -> bool {
    const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
    const ERROR_COMMITMENT_LIMIT: u32 = 1455;
    let e = last_error();
    if e != ERROR_NOT_ENOUGH_MEMORY && e != ERROR_COMMITMENT_LIMIT {
        return false;
    }
    crate::warn!("mem: Windows refused to commit {n:#x} bytes at {a:#x} (error {e}: out of memory); trying again");
    for _ in 0..30 {
        std::thread::sleep(std::time::Duration::from_millis(100));
        if !unsafe { VirtualAlloc(a as _, n as usize, MEM_COMMIT, prot) }.is_null() {
            crate::info!("mem: the commit at {a:#x} went through on a later try");
            return true;
        }
    }
    crate::error!("mem: Windows still refuses to commit {n:#x} bytes at {a:#x} (error {}): out of memory", last_error());
    crate::fatal_exit(crate::EXIT_MEMORY, "out of memory")
}

fn reference_remap_guard() -> Option<parking_lot::RwLockWriteGuard<'static, ()>> {
    (!crate::gpu::native_frame::selected()).then(crate::gpu::resident::remap_guard)
}

fn mapping_settled(base: u64, size: u64, split_preserved: bool) {
    if crate::gpu::native_frame::selected() {
        crate::hosted::forget(base, size);
    } else {
        crate::gpu::resident::settled_with_split(base, size, split_preserved);
    }
}

fn notify_remap(base: u64, size: u64, op: u8) {
    if crate::gpu::native_frame::selected() {
        if op == crate::gpu::track::REMAP_DECOMMIT {
            crate::gpu::native_frame::live::note_decommit(base, size);
        }
    } else {
        crate::gpu::track::remapped(base, size, op);
    }
}

fn host_commit(addr: u64, size: u64, prot: u32, reused: &mut Vec<(u64, u64)>) -> Result<(), MemError> {
    let t0 = std::time::Instant::now();
    notify_remap(addr, size, crate::gpu::track::REMAP_COMMIT);
    repaged(addr, size);
    if mixed() {
        mixed_make(addr, addr + size).map_err(MemError::HostFailure)?;
    }
    // Parts whose decommit was deferred are still committed with their old
    // contents: a new mapping starts zeroed, as after a decommit.
    let stale = cancel_deferred(addr, addr + size);
    // (Its parts, when long, are hitch causes of their own: `gpu::hitch`.)
    use crate::gpu::hitch::{note_since, Kind::Mirror};
    if !stale.is_empty() {
        let t = std::time::Instant::now();
        let _readers_out = GUEST_READERS.write();
        note_since(Mirror, t, || format!("a commit of {addr:#x}+{size:#x} waiting for the guest memory's readers"));
        let t = std::time::Instant::now();
        for &(a, e) in &stale {
            for (a, e) in host_pieces(a, e).filter(|&(a, _)| !view_window(a)) {
                let p = unsafe { VirtualAlloc(a as _, (e - a) as usize, MEM_COMMIT, PAGE_READWRITE) };
                if !p.is_null() {
                    unsafe { std::ptr::write_bytes(a as *mut u8, 0, (e - a) as usize) };
                    crate::gpu::native_frame::wwprobe::note_port_write(a, e - a);
                }
            }
        }
        note_since(Mirror, t, || format!("a commit of {addr:#x}+{size:#x} zeroing {} bytes left by deferred decommits", stale.iter().map(|r| r.1 - r.0).sum::<u64>()));
    }
    // (Front end 4's held pages there released first: a commit resets their
    // protection.)
    if !crate::gpu::native_frame::selected() {
        crate::gpu::fe2::c4_release_sync(addr, size, false);
    }
    let t = std::time::Instant::now();
    let _arm = reference_remap_guard();
    note_since(Mirror, t, || format!("a commit of {addr:#x}+{size:#x} waiting for armings"));
    // Pages armed through the host read-write first: whether committing
    // already committed pages resets their protection is not ours to rely
    // on, and `settled` only clears their bits.
    let t = std::time::Instant::now();
    crate::hosted::disarm(addr, size);
    note_since(Mirror, t, || format!("a commit of {addr:#x}+{size:#x}: its disarm"));
    let t = std::time::Instant::now();
    let mut ok = true;
    // (View windows are committed with their views.)
    for (a, e) in host_pieces(addr, addr + size).filter(|&(a, _)| !view_window(a)) {
        if unsafe { VirtualAlloc(a as _, (e - a) as usize, MEM_COMMIT, win_prot(prot)) }.is_null() && !commit_retry(a, e - a, win_prot(prot)) {
            ok = false;
            break;
        }
    }
    note_since(Mirror, t, || format!("a commit of {addr:#x}+{size:#x}: VirtualAlloc"));
    let t = std::time::Instant::now();
    mapping_settled(addr, size, false);
    note_since(Mirror, t, || format!("a commit of {addr:#x}+{size:#x}: its pages' states reset"));
    note_host_call(0, t0);
    *reused = stale;
    if !ok { Err(MemError::HostFailure(last_error())) } else { Ok(()) }
}

/// Guest ranges [start, end) unmapped while a GPU import covered them: their
/// host pages stay committed until no import does (`retry_deferred`). A
/// decommit under an import that batches in flight still used lost the
/// device at level loads (the title unmaps memory it is done with inside
/// the 64 MiB windows the GPU imports; FINDINGS.md 2026-10-13).
static DEFERRED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
static DEFERRED_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// [deferred, decommitted later, mapped again first, bytes deferred].
pub static DEFERRED_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Decommits under GPU imports wait for them (`DS_DEFER_DECOMMIT=0`: at
/// once, as before; for A/B).
pub fn defer_decommits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_DEFER_DECOMMIT").ok().as_deref() != Some("0"))
}

/// Removes [start, end) from the deferred decommits; the parts that were
/// deferred (still committed).
fn cancel_deferred(start: u64, end: u64) -> Vec<(u64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    if DEFERRED_LEN.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let mut d = DEFERRED.lock();
    let mut hit = Vec::new();
    let mut keep = Vec::with_capacity(d.len());
    for &(a, e) in d.iter() {
        if e <= start || end <= a {
            keep.push((a, e));
            continue;
        }
        hit.push((a.max(start), e.min(end)));
        if a < start {
            keep.push((a, start));
        }
        if end < e {
            keep.push((end, e));
        }
    }
    if !hit.is_empty() {
        DEFERRED_STATS[2].fetch_add(hit.len() as u64, Relaxed);
    }
    *d = keep;
    DEFERRED_LEN.store(d.len(), std::sync::atomic::Ordering::Release);
    hit
}

/// Decommits the deferred ranges no import covers any more (the GPU
/// completion thread, after freeing dropped imports).
pub fn retry_deferred() {
    if crate::sections::on() {
        crate::sections::retry_deferred(crate::gpu::imports_may_cover);
        return;
    }
    if views_on() {
        crate::sections::retry_deferred(crate::gpu::imports_may_cover);
    }
    if DEFERRED_LEN.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    // The memory manager's lock: no mapping changes meanwhile.
    let _st = MEM.lock();
    let mut d = DEFERRED.lock();
    let mut keep = Vec::new();
    for &(a, e) in d.iter() {
        if crate::gpu::imports_may_cover(a, e - a) {
            keep.push((a, e));
            continue;
        }
        let _readers_out = GUEST_READERS.write();
        let _arm = reference_remap_guard();
        for (a, e) in host_pieces(a, e) {
            unsafe { VirtualFree(a as _, (e - a) as usize, MEM_DECOMMIT) };
        }
        // Their page states go with them, armed bits too: decommitted pages
        // still marked armed made a disarm over them and their armed
        // neighbours fail (FINDINGS.md 2026-10-27 night).
        mapping_settled(a, e - a, false);
        DEFERRED_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    *d = keep;
    DEFERRED_LEN.store(d.len(), std::sync::atomic::Ordering::Release);
}

/// Bulk readers of guest memory on our threads (texture uploads) hold this
/// shared while they check that pages are mapped and read them; decommits and
/// protection changes take it exclusively. A title thread unmapped a layer of
/// a streamed texture array during a level load while a queue thread
/// detiled it (fatal access violation, run 20261012-082109). Holders must not
/// take `MEM` (decommits hold it while they wait here): they check pages with
/// `os_readable`, or with the mapping table before taking this and
/// `table_view_held` after.
pub static GUEST_READERS: parking_lot::RwLock<()> = parking_lot::RwLock::new(());

/// Whether a view of the mapping table taken at generation `g0` (`MAP_GEN`
/// read before the table checks) still holds now that `GUEST_READERS` is
/// held: no mapping or protection change since. Unmaps and protection
/// changes move the generation before they change pages, and wait for the
/// readers, so ranges the table showed readable stay readable while the
/// lock is held. (`VirtualQuery` sizes its region by walking page tables:
/// thousands of checks per streamed texture array cost 0.5-0.6 s.)
pub fn table_view_held(g0: u64) -> bool {
    MAP_GEN.load(std::sync::atomic::Ordering::SeqCst) == g0
}

/// `table_view_held` for one range: no mapping or protection change since generation `g0`
/// touched guest [start, end) (the latest changes are kept, `CHANGES`; when they no longer
/// reach back to `g0`, as `table_view_held`). A change elsewhere leaves the range's table view
/// and import windows as they were: arrivals map and unmap memory many times a second, and
/// textures uploaded meanwhile (the 1-1 arrival's 138 and 184 MB arrays) fell back to the CPU's
/// detiling on the recording threads (2026-11-21).
pub fn table_view_held_for(g0: u64, start: u64, end: u64) -> bool {
    if MAP_GEN.load(std::sync::atomic::Ordering::SeqCst) == g0 {
        return true;
    }
    let c = CHANGES.read();
    // (Every change after g0 still listed: generations rise by one along the list.)
    if oldest_short_change(&c).is_none_or(|entry| entry.generation > g0 + 1) {
        return false;
    }
    !c.iter().rev().take_while(|entry| entry.generation > g0).any(|entry| entry.start < end && start < entry.end)
}

/// Exact source instruction of the Native Pass copy. Registered only on a
/// prepared boot so unrelated faults take their existing paths.
static WALK_COPY_IP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// Map writers hold MEM. After bump_gen, this marker belongs to the
// previous generation and no longer excludes readers of the current one.
static WALK_PUBLISHING_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

core::arch::global_asm!(
    ".text",
    ".globl ds_walk_copy",
    ".globl ds_walk_copy_load",
    ".globl ds_walk_copy_abort",
    "ds_walk_copy:",
    "mov rcx, rdx",
    "mov eax, 1",
    "ds_walk_copy_load:",
    "rep movsb",
    "ret",
    "ds_walk_copy_abort:",
    // RIP alone is changed by the handler. RCX still holds the number
    // of source bytes left at the faulting rep movsb.
    "lea rax, [rcx + 1]",
    "ret",
);

unsafe extern "sysv64" {
    fn ds_walk_copy(dst: *mut u8, src: *const u8, len: usize) -> usize;
    fn ds_walk_copy_load();
    fn ds_walk_copy_abort();
}

pub(crate) fn enable_walk_copy() {
    use std::sync::atomic::Ordering::Release;
    if crate::exception::handler_installed() {
        let ip = ds_walk_copy_load as *const () as u64;
        if crate::hosted::register_walk_copy(ip) {
            WALK_COPY_IP.store(ip, Release);
        }
    }
}

pub(crate) fn walk_copy_abort_ip(code: u32, access: u64, ip: u64) -> Option<u64> {
    use std::sync::atomic::Ordering::Relaxed;
    let load = WALK_COPY_IP.load(Relaxed);
    (load != 0 && ip == load && walk_read_fault(code, access))
        .then_some(ds_walk_copy_abort as *const () as u64)
}

pub(crate) fn walk_read_fault(code: u32, access: u64) -> bool {
    access == 0 && matches!(code, 0xc000_0005 | 0xc000_0006)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum GuestCopyError {
    Table,
    Generation,
    Armed,
    Fault,
}

/// Copy only from the MEM table's proven readable granules. The probe can
/// abort a race with an unmap or no-access transition without servicing it.
pub(crate) fn copy_checked_walk(
    start: u64, bytes: &mut [u8], expected_mapping: u64,
) -> Result<(), GuestCopyError> {
    copy_checked_walk_with(start, bytes, expected_mapping, crate::hosted::range_armed, |copy| copy())
}

/// The native guest read. It ignores the old core's armed bit (write tracking: an armed page's
/// bytes are current) and refuses only a held page (its newest words live in the mirror), before
/// and after the copy. A refusal leaves `bytes` zeroed. Delete the held check with the old core.
///
/// A generation miss is retried once through the change log (`rebinding_walk`): the mapping
/// generation is one global counter, and a remap anywhere else made the copy refuse.
pub(crate) fn copy_checked_walk_current(
    start: u64, bytes: &mut [u8], expected_mapping: u64,
) -> Result<(), GuestCopyError> {
    let held = |start: u64, end: u64| crate::hosted::first_held_page(start, end).is_some();
    rebinding_walk(
        start, bytes.len(), expected_mapping,
        |generation| copy_checked_walk_current_with(start, bytes, generation, held),
        rebind_generation,
    )
}

/// `walk` at `expected`; on a generation miss only, one more `walk` at the generation `rebind`
/// names (never a third try). Any other result is final.
fn rebinding_walk(
    start: u64, len: usize, expected: u64,
    mut walk: impl FnMut(u64) -> Result<(), GuestCopyError>,
    rebind: impl FnOnce(u64, u64, u64) -> Option<u64>,
) -> Result<(), GuestCopyError> {
    let result = walk(expected);
    if result != Err(GuestCopyError::Generation) {
        return result;
    }
    let Ok(end) = walk_copy_end(start, len) else { return result };
    match rebind(expected, start, end) {
        Some(now) => walk(now),
        None => result,
    }
}

/// The generation a copy of [start, end) that missed `expected` may be made at: sections or mixed
/// views on never (`rebind_with`).
fn rebind_generation(expected: u64, start: u64, end: u64) -> Option<u64> {
    rebind_with(
        expected, start, end, crate::sections::on() || views_on(),
        || MAP_GEN.load(std::sync::atomic::Ordering::SeqCst), table_view_held_for,
    )
}

/// The generation now, if no change since `expected` touched [start, end) and the change log still
/// reaches back to it (`unchanged`, as `table_view_held_for`); None otherwise.
///
/// Never while section-backed memory or mixed views are on (`remapped`): a split remaps a whole view
/// window (fresh pages, contents copied back after), and the log names only the range asked for, so
/// a copy at a later generation could read zeros as bytes. `now` is read before the log, and
/// `MAP_GEN` has one writer that bumps under the log's write lock: every change up to `now` is listed.
fn rebind_with(
    expected: u64, start: u64, end: u64, remapped: bool,
    now: impl FnOnce() -> u64, unchanged: impl FnOnce(u64, u64, u64) -> bool,
) -> Option<u64> {
    if remapped {
        return None;
    }
    let now = now();
    (now != expected && unchanged(expected, start, end)).then_some(now)
}

fn copy_checked_walk_current_with(
    start: u64, bytes: &mut [u8], expected_mapping: u64, held: impl Fn(u64, u64) -> bool,
) -> Result<(), GuestCopyError> {
    let result = copy_checked_walk_with(start, bytes, expected_mapping, held, |copy| copy());
    if result.is_err() { bytes.fill(0); }
    result
}

pub(crate) fn copy_checked_walk_observed(
    start: u64, bytes: &mut [u8], expected_mapping: u64,
    refusing_page: &std::cell::Cell<Option<(u64, bool)>>,
) -> Result<(), GuestCopyError> {
    copy_checked_walk_with(start, bytes, expected_mapping, |start, end| {
        let found = crate::hosted::first_armed_page(start, end);
        refusing_page.set(found);
        found.is_some()
    }, |copy| copy())
}

pub(crate) enum WalkArmChoice {
    Copy,
    Refuse,
    KnownFault(u64),
}

pub(crate) trait WalkArmPolicy {
    /// Called after the table and generation checks, and only if no page
    /// is held. An armed Copy decision reserves one possible fault.
    fn choose(&self, start: u64, end: u64, armed: bool) -> WalkArmChoice;
    fn completed(&self, armed: bool, result: Result<(), u64>);
}

#[derive(Default)]
pub(crate) struct WalkCopyObservation {
    pub(crate) refusal: Option<(u64, bool)>,
    pub(crate) fault: Option<u64>,
    pub(crate) armed: bool,
    pub(crate) k2_eligible: bool,
    pub(crate) clock: Option<fn() -> u64>,
    pub(crate) timing: [u64; 3],
    pub(crate) pairs: u64,
}

fn walk_protection(start: u64, end: u64) -> Option<(u64, bool)> {
    crate::hosted::first_held_page(start, end).map(|page| (page, true))
        .or_else(|| crate::hosted::first_armed_page(start, end))
}

pub(crate) fn copy_checked_walk_armed(
    start: u64, bytes: &mut [u8], expected_mapping: u64, legacy_reads: bool,
    policy: &impl WalkArmPolicy, observation: &mut WalkCopyObservation,
) -> Result<(), GuestCopyError> {
    use std::sync::atomic::Ordering::Acquire;
    if WALK_COPY_IP.load(Acquire) == 0 { return Err(GuestCopyError::Fault); }
    checked_armed_walk_copy(
        start, bytes.len(),
        || MAP_GEN.load(Acquire) == expected_mapping && WALK_PUBLISHING_GEN.load(Acquire) != expected_mapping,
        |start, end| rg_table(start, end) == Some(true),
        walk_protection,
        |start, end| if legacy_reads {
            walk_protection(start, end).filter(|&(_, held)| held).map(|(page, _)| page)
        } else {
            crate::hosted::first_held_page(start, end)
        },
        policy, observation,
        // SAFETY: the whole source range was checked by the guest table,
        // and the registered probe catches a read fault before servicing.
        || unsafe { guarded_walk_transfer(start, bytes) },
    )
}

/// SAFETY: the caller must have installed a handler for ds_walk_copy_load
/// and must own the destination and allow the requested source reads.
unsafe fn guarded_walk_transfer(start: u64, bytes: &mut [u8]) -> Result<(), u64> {
    let result = unsafe { ds_walk_copy(bytes.as_mut_ptr(), start as *const u8, bytes.len()) };
    if result == 1 { return Ok(()); }
    let remaining = result.saturating_sub(1);
    let offset = bytes.len().checked_sub(remaining).filter(|&offset| offset < bytes.len()).unwrap_or(0);
    Err(start + offset as u64)
}

pub(crate) fn checked_armed_walk_copy(
    start: u64, len: usize,
    generation_matches: impl Fn() -> bool,
    table: impl FnOnce(u64, u64) -> bool,
    protection: impl FnOnce(u64, u64) -> Option<(u64, bool)>,
    held_after: impl FnOnce(u64, u64) -> Option<u64>,
    policy: &impl WalkArmPolicy, observation: &mut WalkCopyObservation,
    copy: impl FnOnce() -> Result<(), u64>,
) -> Result<(), GuestCopyError> {
    let end = walk_copy_end(start, len)?;
    if !generation_matches() { return Err(GuestCopyError::Generation); }
    let readable = table(start, end);
    let protect = observation.clock.map(|clock| clock());
    let before = if readable { protection(start, end) } else { None };
    if let Some(stamp) = protect {
        observation.timing[0] = observation.clock.unwrap()().saturating_sub(stamp);
        observation.pairs += 1;
    }
    observation.armed = before.is_some();
    observation.k2_eligible = before.is_some_and(|(_, held)| !held);
    if !observation.k2_eligible { observation.clock = None; }
    if !generation_matches() { return Err(GuestCopyError::Generation); }
    if !readable { return Err(GuestCopyError::Table); }
    if before.is_some_and(|(_, held)| held) {
        observation.refusal = before;
        return Err(GuestCopyError::Armed);
    }
    let armed = before.is_some();
    let start_policy = observation.clock.map(|clock| clock());
    let choice = policy.choose(start, end, armed);
    if let Some(stamp) = start_policy {
        observation.timing[1] = observation.clock.unwrap()().saturating_sub(stamp);
        observation.pairs += 1;
    }
    match choice {
        WalkArmChoice::Copy => {}
        WalkArmChoice::Refuse => {
            observation.refusal = before;
            return Err(GuestCopyError::Armed);
        }
        WalkArmChoice::KnownFault(address) => {
            observation.fault = Some(address);
            return Err(GuestCopyError::Fault);
        }
    }
    let start_copy = observation.clock.map(|clock| clock());
    let copied = copy();
    if let Some(stamp) = start_copy {
        observation.timing[2] = observation.clock.unwrap()().saturating_sub(stamp);
        observation.pairs += 1;
    }
    let complete = observation.clock.map(|clock| clock());
    policy.completed(armed, copied);
    if let Some(stamp) = complete {
        observation.timing[1] += observation.clock.unwrap()().saturating_sub(stamp);
        observation.pairs += 1;
    }
    let protect = observation.clock.map(|clock| clock());
    let after = if copied.is_ok() { held_after(start, end) } else { None };
    if let Some(stamp) = protect {
        observation.timing[0] += observation.clock.unwrap()().saturating_sub(stamp);
        observation.pairs += 1;
    }
    if !generation_matches() { return Err(GuestCopyError::Generation); }
    if let Err(address) = copied {
        observation.fault = Some(address);
        return Err(GuestCopyError::Fault);
    }
    if let Some(page) = after {
        observation.refusal = Some((page, true));
        return Err(GuestCopyError::Armed);
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn np12_unarmed_fixture(run: impl FnOnce(u64, u64)) {
    use std::sync::atomic::Ordering::{Acquire, AcqRel, Release};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree};

    // MEM_BODY first (it excludes the tests that hold MEM only through their own code), then MEM, then the marker.
    let _body = test_state::mem_body();
    // The early heap reserved the guest range before the harness started.
    let address = GUEST_END - (2 << 20);
    if mixed() { mixed_make(address, address + RG_GRAN).unwrap(); }
    let page = unsafe { VirtualAlloc(address as _, RG_GRAN as usize, MEM_COMMIT, PAGE_READWRITE) };
    assert_eq!(page as u64, address, "fixture commit failed: {}", last_error());
    let previous = WALK_COPY_IP.swap(ds_walk_copy_load as *const () as u64, AcqRel);
    struct Fixture { address: u64, previous: u64 }
    impl Drop for Fixture {
        fn drop(&mut self) {
            WALK_COPY_IP.store(self.previous, Release);
            let first = self.address >> RG_SHIFT;
            rg_set_range(first, first + 1, false, false);
            unsafe { VirtualFree(self.address as _, RG_GRAN as usize, MEM_DECOMMIT); }
        }
    }
    let fixture = Fixture { address, previous };
    let first = address >> RG_SHIFT;
    rg_set_range(first, first + 1, true, false);
    // The fixture owns the committed page for the lifetime of every copy.
    unsafe { std::ptr::write_bytes(page.cast::<u8>(), 0x37, RG_GRAN as usize); }
    run(address, MAP_GEN.load(Acquire));
    drop(fixture);
}

#[cfg(test)]
pub(crate) fn np12_read_steps(
    address: u64, mapping: u64, policy: &impl WalkArmPolicy,
    mut counter: impl FnMut(usize),
    mut total: impl FnMut(u64, &mut [u8]) -> Result<(), GuestCopyError>,
) {
    use std::hint::black_box;
    use std::sync::atomic::Ordering::Acquire;
    use std::time::Instant;
    const READS: usize = 12_000;

    fn median(address: u64, mut operation: impl FnMut(u64, &mut [u8]) -> u8) -> f64 {
        let mut samples = [0; 9];
        let mut bytes = [0x37; 20];
        for i in 0..=samples.len() {
            let mut checksum = 0u64;
            let start = Instant::now();
            for j in 0..READS {
                let at = black_box(address + ((j & 63) * 32) as u64);
                checksum += u64::from(operation(at, black_box(&mut bytes)));
            }
            let elapsed = start.elapsed().as_nanos();
            assert_eq!(checksum, READS as u64 * 0x37);
            if i != 0 { samples[i - 1] = elapsed; }
        }
        samples.sort_unstable();
        samples[4] as f64 / READS as f64
    }

    let harness = median(address, |_, bytes| bytes[0]);
    let generation = median(address, |_, bytes| {
        black_box(WALK_COPY_IP.load(Acquire));
        for _ in 0..3 {
            black_box(MAP_GEN.load(Acquire) == mapping && WALK_PUBLISHING_GEN.load(Acquire) != mapping);
        }
        bytes[0]
    }) - harness;
    let table_page = median(address, |at, bytes| {
        let end = walk_copy_end(at, bytes.len()).unwrap();
        black_box(rg_table(at, end));
        black_box(walk_protection(at, end));
        black_box(crate::hosted::first_held_page(at, end));
        bytes[0]
    }) - harness;
    let copy = median(address, |at, bytes| {
        unsafe { guarded_walk_transfer(at, bytes) }.unwrap();
        bytes[0]
    }) - harness;
    let mut counter_calls = 0;
    let count = median(address, |_, bytes| {
        counter(bytes.len());
        counter_calls += 1;
        bytes[0]
    }) - harness;
    assert_eq!(counter_calls, READS * 10);
    let full = median(address, |at, bytes| {
        total(at, bytes).unwrap();
        bytes[0]
    }) - harness;
    for (step, ns) in [("generation", generation), ("table_page", table_page), ("copy", copy),
        ("counter", count), ("total", full), ("residual", full - generation - table_page - copy - count)]
    {
        println!("NP12 UNARMED_STEP step={step} reads={READS} ns_per_read={ns:.3}");
    }
    let resolution = (0..64).map(|_| Instant::now().elapsed().as_nanos()).filter(|&ns| ns != 0).min();
    println!("NP12 UNARMED_RESOLUTION counter_calls_per_read=1 batch_clock_ns={} ns_per_read={}",
        resolution.map_or_else(|| "unavailable".into(), |ns| ns.to_string()),
        resolution.map_or_else(|| "unavailable".into(), |ns| format!("{:.4}", ns as f64 / READS as f64)));

    let changed = std::cell::Cell::new(false);
    let rechecks = std::cell::Cell::new(0);
    let mut bytes = [0; 20];
    let result = checked_armed_walk_copy(address, bytes.len(), || {
        rechecks.set(rechecks.get() + 1);
        !changed.get()
    }, |a, b| rg_table(a, b) == Some(true), walk_protection, crate::hosted::first_held_page,
        policy, &mut WalkCopyObservation::default(), || {
            let result = unsafe { guarded_walk_transfer(address, &mut bytes) };
            changed.set(true);
            result
        });
    assert_eq!(result, Err(GuestCopyError::Generation));
    assert_eq!(rechecks.get(), 3);
    assert_eq!(bytes, [0x37; 20]);
    assert_eq!(total(address, &mut bytes), Ok(()));
}

fn walk_copy_end(start: u64, len: usize) -> Result<u64, GuestCopyError> {
    let end = start.checked_add(len as u64).ok_or(GuestCopyError::Table)?;
    if len == 0 || len > 2 * 1024 * 1024 { return Err(GuestCopyError::Table); }
    Ok(end)
}

pub(crate) fn copy_checked_walk_measured(
    start: u64, bytes: &mut [u8], expected_mapping: u64, ticks: &std::cell::Cell<u64>,
) -> Result<(), GuestCopyError> {
    copy_checked_walk_with(start, bytes, expected_mapping, crate::hosted::range_armed, |copy| {
        let before = crate::gpu::flightrec::now();
        let ok = copy();
        let elapsed = crate::gpu::flightrec::now().saturating_sub(before);
        ticks.set(ticks.get() + elapsed);
        ok
    })
}

#[inline]
fn copy_checked_walk_with(
    start: u64, bytes: &mut [u8], expected_mapping: u64,
    armed: impl Fn(u64, u64) -> bool,
    transfer: impl FnOnce(&mut dyn FnMut() -> bool) -> bool,
) -> Result<(), GuestCopyError> {
    use std::sync::atomic::Ordering::Acquire;
    if WALK_COPY_IP.load(Acquire) == 0 {
        return Err(GuestCopyError::Fault);
    }
    let len = bytes.len();
    checked_walk_copy(
        start,
        len,
        || MAP_GEN.load(Acquire) == expected_mapping && WALK_PUBLISHING_GEN.load(Acquire) != expected_mapping,
        |start, end| rg_table(start, end) == Some(true),
        armed,
        // SAFETY: the destination is our live slice. A source read fault
        // at the copy instruction resumes at its abort return.
        || transfer(&mut || unsafe { ds_walk_copy(bytes.as_mut_ptr(), start as *const u8, len) == 1 }),
    )
}

fn checked_walk_copy(
    start: u64,
    len: usize,
    generation_matches: impl Fn() -> bool,
    table: impl FnOnce(u64, u64) -> bool,
    armed: impl Fn(u64, u64) -> bool,
    copy: impl FnOnce() -> bool,
) -> Result<(), GuestCopyError> {
    let end = walk_copy_end(start, len)?;
    if !generation_matches() {
        return Err(GuestCopyError::Generation);
    }
    let readable = table(start, end);
    let protected = readable && armed(start, end);
    if !generation_matches() {
        return Err(GuestCopyError::Generation);
    }
    if !readable {
        return Err(GuestCopyError::Table);
    }
    if protected {
        return Err(GuestCopyError::Armed);
    }
    let copied = copy();
    let protected = copied && armed(start, end);
    if !generation_matches() {
        return Err(GuestCopyError::Generation);
    }
    if !copied {
        return Err(GuestCopyError::Fault);
    }
    if protected {
        return Err(GuestCopyError::Armed);
    }
    Ok(())
}

#[cfg(test)]
mod native_pass_walk_copy_tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn guarded_walk_transfer_reads_protected_bytes_and_returns_the_exact_fault() {
        use windows_sys::Win32::System::Diagnostics::Debug::{
            AddVectoredExceptionHandler, EXCEPTION_POINTERS, RemoveVectoredExceptionHandler,
        };
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualProtect};

        unsafe extern "system" fn abort_probe(info: *mut EXCEPTION_POINTERS) -> i32 {
            unsafe {
                let record = &*(*info).ExceptionRecord;
                if record.ExceptionAddress as usize == ds_walk_copy_load as *const () as usize
                    && record.NumberParameters >= 2
                    && walk_read_fault(record.ExceptionCode as u32, record.ExceptionInformation[0] as u64)
                {
                    (*(*info).ContextRecord).Rip = ds_walk_copy_abort as *const () as u64;
                    -1
                } else { 0 }
            }
        }
        struct Fixture {
            pages: *mut core::ffi::c_void,
            handler: *mut core::ffi::c_void,
        }
        impl Drop for Fixture {
            fn drop(&mut self) {
                unsafe {
                    if !self.handler.is_null() { RemoveVectoredExceptionHandler(self.handler); }
                    if !self.pages.is_null() { VirtualFree(self.pages, 0, MEM_RELEASE); }
                }
            }
        }
        let fixture = Fixture {
            pages: unsafe { VirtualAlloc(std::ptr::null(), 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) },
            handler: unsafe { AddVectoredExceptionHandler(1, Some(abort_probe)) },
        };
        assert!(!fixture.pages.is_null());
        assert!(!fixture.handler.is_null());
        let base = fixture.pages as u64;
        let second = base + 4096;
        let mut old = 0;
        unsafe {
            (base as *mut u8).write(0x37);
            assert_ne!(VirtualProtect(fixture.pages, 4096, PAGE_READONLY, &mut old), 0);
            assert_ne!(VirtualProtect(second as *const _, 4096, PAGE_NOACCESS, &mut old), 0);
        }
        let mut word = [0; 4];
        assert_eq!(unsafe { guarded_walk_transfer(base, &mut word) }, Ok(()));
        assert_eq!(word[0], 0x37);
        assert_eq!(unsafe { guarded_walk_transfer(second - 2, &mut word) }, Err(second));
        assert_eq!(unsafe { guarded_walk_transfer(second, &mut word) }, Err(second));
    }

    #[test]
    fn armed_walk_after_copy_only_refuses_newly_held_pages() {
        struct TryCopy;
        impl WalkArmPolicy for TryCopy {
            fn choose(&self, _: u64, _: u64, _: bool) -> WalkArmChoice { WalkArmChoice::Copy }
            fn completed(&self, _: bool, _: Result<(), u64>) {}
        }
        for new_held in [false, true] {
            let protection = Cell::new(None);
            let mut observation = WalkCopyObservation::default();
            let result = checked_armed_walk_copy(0x1000, 4, || true, |_, _| true,
                |_, _| protection.get(), |_, _| {
                    protection.get().filter(|&(_, held)| held).map(|(page, _)| page)
                }, &TryCopy, &mut observation, || {
                    protection.set(Some((0x1000, new_held)));
                    Ok(())
                });
            assert_eq!(result, if new_held { Err(GuestCopyError::Armed) } else { Ok(()) });
            assert_eq!(observation.refusal, new_held.then_some((0x1000, true)));
        }
    }

    #[test]
    fn strict_walk_copy_still_declines_armed_and_held_ranges() {
        for protected in [(0x1000, false), (0x2000, false), (0x3000, true)] {
            assert_eq!(checked_walk_copy(protected.0, 4, || true, |_, _| true, |_, _| true,
                || panic!("the strict path attempted a protected read")), Err(GuestCopyError::Armed));
        }
    }

    #[test]
    fn current_walk_copy_matches_the_strict_copy_on_an_unarmed_unheld_range() {
        np12_unarmed_fixture(|base, mapping| {
            let (mut strict, mut current) = ([0u8; 8], [0u8; 8]);
            let wanted = copy_checked_walk(base + 4090, &mut strict, mapping);
            assert_eq!(copy_checked_walk_current_with(base + 4090, &mut current, mapping, |_, _| false), wanted);
            assert_eq!((wanted, strict), (Ok(()), [0x37; 8]));
            assert_eq!(current, strict);
        });
    }

    #[test]
    fn current_walk_copy_reads_an_armed_range_that_is_not_held() {
        np12_unarmed_fixture(|base, mapping| {
            // The strict walk refuses a range its armed bit marks; the native read asks only for held.
            assert_eq!(checked_walk_copy(base, 4, || true, |_, _| true, |_, _| true, || panic!("armed")),
                Err(GuestCopyError::Armed));
            let mut bytes = [0u8; 4];
            assert_eq!(copy_checked_walk_current_with(base, &mut bytes, mapping, |_, _| false), Ok(()));
            assert_eq!(bytes, [0x37; 4]);
        });
    }

    #[test]
    fn current_walk_copy_refuses_a_held_range_before_the_copy_without_bytes() {
        np12_unarmed_fixture(|base, mapping| {
            let mut bytes = [0xeeu8; 4];
            assert_eq!(copy_checked_walk_current_with(base, &mut bytes, mapping, |_, _| true), Err(GuestCopyError::Armed));
            assert_eq!(bytes, [0; 4]);
            // The pre-copy refusal never attempts the read at all.
            assert_eq!(checked_walk_copy(base, 4, || true, |_, _| true, |_, _| true, || panic!("held read")),
                Err(GuestCopyError::Armed));
        });
    }

    #[test]
    fn current_walk_copy_refuses_a_page_held_during_the_copy_without_bytes() {
        np12_unarmed_fixture(|base, mapping| {
            let checks = Cell::new(0);
            let mut bytes = [0xeeu8; 4];
            let result = copy_checked_walk_current_with(base, &mut bytes, mapping, |_, _| {
                checks.set(checks.get() + 1);
                checks.get() > 1
            });
            assert_eq!(result, Err(GuestCopyError::Armed));
            assert_eq!(checks.get(), 2, "held is checked before and after the copy");
            assert_eq!(bytes, [0; 4], "the copied bytes are not returned on a refusal");
        });
    }

    #[test]
    fn rebinding_walk_with_a_matching_generation_walks_once_and_never_reads_the_log() {
        let walks = Cell::new(0);
        let no_log = |_, _, _| -> Option<u64> { panic!("the log is read only after a generation miss") };
        let result = rebinding_walk(0x1000, 4, 7, |generation| {
            walks.set(walks.get() + 1);
            assert_eq!(generation, 7);
            Ok(())
        }, no_log);
        assert_eq!((result, walks.get()), (Ok(()), 1));
        // Every other refusal is final: one walk, the log untouched.
        for error in [GuestCopyError::Table, GuestCopyError::Armed, GuestCopyError::Fault] {
            walks.set(0);
            let result = rebinding_walk(0x1000, 4, 7, |_| { walks.set(walks.get() + 1); Err(error) }, no_log);
            assert_eq!((result, walks.get()), (Err(error), 1));
        }
        // The real copy returns what the single walk returns, bytes included.
        np12_unarmed_fixture(|base, mapping| {
            let (mut single, mut rebinding) = ([0u8; 8], [0u8; 8]);
            let wanted = copy_checked_walk_current_with(base + 4090, &mut single, mapping, |_, _| false);
            let got = rebinding_walk(base + 4090, 8, mapping, |g| copy_checked_walk_current_with(base + 4090, &mut rebinding, g, |_, _| false), no_log);
            assert_eq!((got, rebinding), (wanted, single));
            assert_eq!(wanted, Ok(()));
        });
    }

    /// The production rule with the sections/views flag read as off, so the test does not depend on it.
    fn rebind_by_log(expected: u64, start: u64, end: u64) -> Option<u64> {
        rebind_with(expected, start, end, false, || MAP_GEN.load(std::sync::atomic::Ordering::SeqCst), table_view_held_for)
    }

    /// One real copy of 8 bytes at `base + 4090` that started at `mapping`: (result, bytes, generations tried).
    fn rebinding_copy(base: u64, mapping: u64) -> (Result<(), GuestCopyError>, [u8; 8], Vec<u64>) {
        let (mut bytes, tried) = ([0xeeu8; 8], std::cell::RefCell::new(Vec::new()));
        let result = rebinding_walk(base + 4090, 8, mapping, |generation| {
            tried.borrow_mut().push(generation);
            copy_checked_walk_current_with(base + 4090, &mut bytes, generation, |_, _| false)
        }, rebind_by_log);
        (result, bytes, tried.into_inner())
    }

    #[test]
    fn a_generation_miss_with_no_touching_change_copies_once_at_the_current_generation() {
        np12_unarmed_fixture(|base, mapping| {
            // A remap elsewhere (texture streaming) moved the one global counter.
            bump_gen(base + 0x10_0000, base + 0x10_1000, MapOperation::HostWrite);
            let now = MAP_GEN.load(std::sync::atomic::Ordering::SeqCst);
            assert_ne!(now, mapping);
            let (result, bytes, tried) = rebinding_copy(base, mapping);
            assert_eq!((result, bytes, tried), (Ok(()), [0x37; 8], vec![mapping, now]));
        });
    }

    #[test]
    fn a_generation_miss_with_a_touching_change_or_a_lost_log_refuses_as_before() {
        np12_unarmed_fixture(|base, mapping| {
            // A change that touches the range (here its second half): refused, no second walk, no bytes.
            bump_gen(base + 4094, base + 8192, MapOperation::HostWrite);
            let (result, bytes, tried) = rebinding_copy(base, mapping);
            assert_eq!((result, bytes, tried), (Err(GuestCopyError::Generation), [0; 8], vec![mapping]));
        });
        np12_unarmed_fixture(|base, mapping| {
            // Changes elsewhere only, but so many that the log no longer reaches back to `mapping`.
            for _ in 0..CHANGES_KEEP + 1 {
                bump_gen(base + 0x10_0000, base + 0x10_1000, MapOperation::HostWrite);
            }
            let (result, bytes, tried) = rebinding_copy(base, mapping);
            assert_eq!((result, bytes, tried), (Err(GuestCopyError::Generation), [0; 8], vec![mapping]));
        });
    }

    #[test]
    fn rebinding_never_happens_with_sections_or_views_and_never_makes_a_third_try() {
        let (read_now, read_log) = (Cell::new(false), Cell::new(false));
        let refused = rebind_with(5, 0x1000, 0x1004, true, || { read_now.set(true); 9 }, |_, _, _| { read_log.set(true); true });
        assert_eq!((refused, read_now.get(), read_log.get()), (None, false, false), "sections or views on: nothing is read");
        // The same miss through the walk: one try, the old refusal.
        let walks = Cell::new(0);
        let result = rebinding_walk(0x1000, 4, 5, |_| { walks.set(walks.get() + 1); Err(GuestCopyError::Generation) },
            |e, s, end| rebind_with(e, s, end, true, || 9, |_, _, _| true));
        assert_eq!((result, walks.get()), (Err(GuestCopyError::Generation), 1));
        // Off: the log decides, asked for the range from the generation the copy started at.
        assert_eq!(rebind_with(5, 0x1000, 0x1004, false, || 9, |g, s, e| { assert_eq!((g, s, e), (5, 0x1000, 0x1004)); true }), Some(9));
        assert_eq!(rebind_with(5, 0x1000, 0x1004, false, || 9, |_, _, _| false), None);
        assert_eq!(rebind_with(5, 0x1000, 0x1004, false, || 5, |_, _, _| panic!("nothing moved: nothing to rebind")), None);
        // A second miss at the new generation is final: two walks, never a third.
        let walks = Cell::new(0);
        let result = rebinding_walk(0x1000, 4, 5, |_| { walks.set(walks.get() + 1); Err(GuestCopyError::Generation) }, |_, _, _| Some(9));
        assert_eq!((result, walks.get()), (Err(GuestCopyError::Generation), 2));
    }

    #[test]
    fn reads_in_table_and_rejects_outside_or_changed_mapping() {
        let _mapping_lock = test_state::mem_body();
        // Exercise the production grid without requiring Windows to give
        // this test process a specific address for its backing bytes.
        let start = GUEST_END - (1 << 20);
        struct Fixture(u64);
        impl Drop for Fixture {
            fn drop(&mut self) {
                rg_set_range(self.0, self.0 + 1, false, false);
            }
        }
        let fixture = Fixture(start >> RG_SHIFT);
        rg_set_range(fixture.0, fixture.0 + 1, true, false);
        let source = [0xa5u8, 0x5a, 0x30, 0x11];
        let current = Cell::new(4);
        let run = |address, expected, change, protected| {
            let mut result = [0u8; 2];
            checked_walk_copy(
                address, result.len(), || current.get() == expected,
                |a, b| rg_table(a, b) == Some(true),
                |_, _| protected,
                || {
                    let offset = address.checked_sub(start).unwrap() as usize;
                    let range = &source[offset..offset + result.len()];
                    let ok = unsafe { ds_walk_copy(result.as_mut_ptr(), range.as_ptr(), result.len()) };
                    if change { current.set(5); }
                    ok == 1
                },
            ).map(|_| result)
        };
        assert_eq!(run(start + 1, 4, false, false), Ok([0x5a, 0x30]));
        assert_eq!(run(start - 1, 4, false, false), Err(GuestCopyError::Table));
        assert_eq!(run(start + RG_GRAN - 1, 4, false, false), Err(GuestCopyError::Table));
        assert_eq!(run(start, 4, false, true), Err(GuestCopyError::Armed));
        assert_eq!(run(start, 3, false, false), Err(GuestCopyError::Generation));
        assert_eq!(run(start, 4, true, false), Err(GuestCopyError::Generation));
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(usize)]
pub(crate) enum CopyRefusalCause {
    Bounds,
    GenEntry,
    Query,
    Protect,
    GenMid,
    ArmedPlain,
    ArmedHeld,
    RpmFail,
    RpmShort,
    GenPost,
    ArmedPost,
}

impl CopyRefusalCause {
    pub(crate) const NAMES: [&str; 11] = [
        "bounds", "gen_entry", "query", "protect", "gen_mid", "armed_plain",
        "armed_held", "rpm_fail", "rpm_short", "gen_post", "armed_post",
    ];
}

#[derive(Debug)]
pub(crate) struct CopyRefusal {
    pub(crate) cause: CopyRefusalCause,
    pub(crate) gen_now: u64,
    pub(crate) err: u32,
    region: Option<(u32, u32)>,
    armed_page: Option<(u64, bool)>,
}

impl CopyRefusal {
    fn new(cause: CopyRefusalCause, gen_now: u64) -> Self {
        Self { cause, gen_now, err: 0, region: None, armed_page: None }
    }

    #[cold]
    fn observed(cause: CopyRefusalCause) -> Self {
        Self::new(cause, MAP_GEN.load(std::sync::atomic::Ordering::Acquire))
    }

    #[cold]
    fn armed(page: u64, held: bool, gen_now: u64, post: bool) -> Self {
        use CopyRefusalCause::*;
        let cause = if post { ArmedPost } else if held { ArmedHeld } else { ArmedPlain };
        Self { armed_page: Some((page, held)), ..Self::new(cause, gen_now) }
    }

    /// Sample any missing fields only when capture logs this refusal.
    pub(crate) fn log_details(&self, start: u64, size: usize) -> (u32, u32, bool, bool) {
        if self.cause == CopyRefusalCause::Bounds {
            return (0, 0, false, false);
        }
        let armed = self.armed_page.or_else(|| {
            crate::hosted::first_armed_page(start.max(GUEST_BASE), (start + size as u64).min(GUEST_END))
        });
        let (state, protect) = self.region.unwrap_or_else(|| {
            let addr = armed.map_or(start, |(page, _)| page);
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let queried = unsafe { VirtualQuery(addr as *const _, &mut info, std::mem::size_of_val(&info)) };
            if queried == 0 { (0, 0) } else { (info.State, info.Protect) }
        });
        (state, protect, armed.is_some(), armed.is_some_and(|(_, held)| held))
    }
}

pub(crate) fn copy_checked_diagnostic(
    start: u64, bytes: &mut [u8], expected_mapping: u64,
) -> Option<()> {
    copy_checked_reason(start, bytes, expected_mapping).ok()
}

#[cfg(test)]
thread_local! {
    static DIAGNOSTIC_PAGE_ARMED: std::cell::RefCell<Option<Box<dyn FnMut(u64) -> bool>>> =
        const { std::cell::RefCell::new(None) };
}

#[test]
fn diagnostic_copy_refuses_a_page_armed_after_the_first_page_check() {
    np12_unarmed_fixture(|base, mapping| {
        let mut bytes = [0; 2];
        assert_eq!(copy_checked_diagnostic(base + 4095, &mut bytes, mapping), Some(()));
        assert_eq!(bytes, [0x37; 2]);

        let mut second_armed = false;
        DIAGNOSTIC_PAGE_ARMED.with(|check| {
            *check.borrow_mut() = Some(Box::new(move |page| {
                if page == base {
                    second_armed = true;
                    return false;
                }
                assert_eq!(page, base + 4096);
                second_armed
            }));
        });
        bytes.fill(0);
        let result = copy_checked_diagnostic(base + 4095, &mut bytes, mapping);
        DIAGNOSTIC_PAGE_ARMED.with(|check| check.borrow_mut().take());
        assert_eq!(result, None);
        assert_eq!(bytes, [0; 2], "the play path must refuse before reading");
    });
}

/// Copies a bounded diagnostic range without directly dereferencing guest memory.
/// The caller supplies the mapping generation for its whole snapshot.
pub(crate) fn copy_checked_reason(
    start: u64, bytes: &mut [u8], expected_mapping: u64,
) -> Result<(), CopyRefusal> {
    use CopyRefusalCause::*;
    use std::sync::atomic::Ordering::Acquire;
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    const MAX_BYTES: usize = 2 * 1024 * 1024;
    const HOST_PAGE: u64 = 4096;
    let size = bytes.len();
    let end = start.checked_add(size as u64).ok_or_else(|| CopyRefusal::observed(Bounds))?;
    if start < 0x10000 || size == 0 || size > MAX_BYTES {
        return Err(CopyRefusal::observed(Bounds));
    }
    let gen_now = MAP_GEN.load(Acquire);
    if gen_now != expected_mapping {
        return Err(CopyRefusal::new(GenEntry, gen_now));
    }
    let armed_page = || {
        (start & !(HOST_PAGE - 1)..end)
            .step_by(HOST_PAGE as usize)
            .find(|&page| {
                #[cfg(test)]
                if let Some(armed) = DIAGNOSTIC_PAGE_ARMED.with(|check| {
                    check.borrow_mut().as_mut().map(|check| check(page))
                }) {
                    return armed;
                }
                crate::hosted::armed(page)
            })
            .map(|page| (page, crate::hosted::page_held(page)))
    };
    let mut region = start;
    while region < end {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let queried = unsafe {
            VirtualQuery(region as *const _, &mut info, std::mem::size_of_val(&info))
        };
        let refusal = |cause, err| CopyRefusal {
            region: Some((info.State, info.Protect)), err, ..CopyRefusal::observed(cause)
        };
        if queried == 0 {
            return Err(refusal(Query, last_error()));
        }
        if info.State != MEM_COMMIT {
            return Err(refusal(Query, 0));
        }
        if !matches!(info.Protect, PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY
            | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)
        {
            return Err(refusal(Protect, 0));
        }
        let base = info.BaseAddress as u64;
        let region_end = base.checked_add(info.RegionSize as u64).ok_or_else(|| refusal(Query, 0))?;
        if base > region || region_end <= region {
            return Err(refusal(Query, 0));
        }
        region = region_end;
    }
    let gen_now = MAP_GEN.load(Acquire);
    if gen_now != expected_mapping {
        return Err(CopyRefusal::new(GenMid, gen_now));
    }
    if let Some((page, held)) = armed_page() {
        return Err(CopyRefusal::armed(page, held, gen_now, false));
    }
    let mut copied = 0;
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(), start as *const _, bytes.as_mut_ptr().cast(), size, &mut copied,
        )
    };
    if ok == 0 {
        return Err(CopyRefusal { err: last_error(), ..CopyRefusal::observed(RpmFail) });
    }
    if copied != size {
        return Err(CopyRefusal::observed(RpmShort));
    }
    let gen_now = MAP_GEN.load(Acquire);
    if gen_now != expected_mapping {
        return Err(CopyRefusal::new(GenPost, gen_now));
    }
    if let Some((page, held)) = armed_page() {
        return Err(CopyRefusal::armed(page, held, gen_now, true));
    }
    Ok(())
}

/// Whether every page of [a, a+len) is committed and readable now (operating
/// system query; takes none of our locks).
pub fn os_readable(a: u64, len: u64) -> bool {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    let end = a.saturating_add(len.max(1));
    let mut p = a;
    while p < end {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(p as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            return false;
        }
        if mbi.State != MEM_COMMIT || mbi.Protect == 0 || mbi.Protect & PAGE_GUARD != 0 {
            return false;
        }
        let next = mbi.BaseAddress as u64 + mbi.RegionSize as u64;
        if next <= p {
            return false;
        }
        // (No-access pages armed through the host read as readable: an
        // access is answered there, or waits for the page's words when it is
        // held: `hosted::hold`.)
        if mbi.Protect & PAGE_NOACCESS != 0 && !(p & !4095..next.min(end)).step_by(4096).all(crate::hosted::armed) {
            return false;
        }
        p = next;
    }
    true
}

/// The operating system's regions over [a, a+len): one clause each
/// (state, protection, type), at most `max` (diagnostics of failed imports).
pub fn os_regions(a: u64, len: u64, max: usize) -> String {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let end = a.saturating_add(len.max(1));
    let mut p = a;
    let mut out = Vec::new();
    while p < end && out.len() < max {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(p as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            out.push(format!("{p:#x}: query failed"));
            break;
        }
        let next = (mbi.BaseAddress as u64 + mbi.RegionSize as u64).min(end);
        let state = match mbi.State {
            0x1000 => "commit",
            0x2000 => "reserve",
            0x10000 => "free",
            _ => "?",
        };
        let ty = match mbi.Type {
            0x20000 => "private",
            0x40000 => "mapped",
            0x1000000 => "image",
            _ => "-",
        };
        out.push(format!("{p:#x}+{:#x} {state} prot {:#x} {ty}", next - p, mbi.Protect));
        if next <= p {
            break;
        }
        p = next;
    }
    out.join(", ")
}

/// Kernel-mode accesses of guest memory that failed and were retried
/// (`kernel_io`): [calls, retries, calls that failed for good].
pub static KERNEL_IO: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Runs `op`, one kernel-mode access of guest [base, base+len) (a file read
/// into it: `into_guest`, or a file write from it). Such accesses cannot
/// fault into our exception handler: a page inaccessible for a moment (a
/// section view being split, `sections::wait_split`; a page armed for write
/// tracking) fails them with os error 998 or 1784 instead, and the title
/// sees a failed read (the 8-1 load of tour 20261015-151613 never ended).
/// They are run again after the split (pages disarmed again), a few times,
/// with what the range looked like logged.
pub fn kernel_io<T: kernel_fill::GuestFill>(what: &dyn Fn() -> String, base: u64, len: u64, into_guest: bool, mut op: impl FnMut() -> std::io::Result<T>) -> std::io::Result<T> {
    use std::sync::atomic::Ordering::Relaxed;
    // Mirror mode: no-access pages with GPU-written dwords first.
    if !crate::gpu::native_frame::selected() {
        crate::gpu::resident::release_range(base, len);
    }
    const TRIES: u32 = 8;
    let mut tries = 0;
    let traced = (!crate::gpu::native_frame::selected()).then(|| crate::gpu::fe2::traced(base & !4095, base.saturating_add(len))).flatten();
    loop {
        if let Some(p) = traced {
            crate::gpu::fe2::trace_event(p, &format!("kernel I/O over it begins (try {tries}, into guest {into_guest}): {} ({base:#x}+{len:#x})", what()));
        }
        let generation = crate::gpu::native_frame::selected()
            .then(|| MAP_GEN.load(std::sync::atomic::Ordering::Acquire));
        let r = op();
        // What the port's own read code filled, exactly (`kernel_fill`): the held-copy table's port-write event.
        kernel_fill::note_at(base, len, into_guest, &r, generation);
        if let Some(p) = traced {
            crate::gpu::fe2::trace_event(p, &format!("kernel I/O over it ended (try {tries}): {}", if r.is_ok() { "ok".to_string() } else { format!("{:?}", r.as_ref().err().and_then(|e| e.raw_os_error())) }));
        }
        match &r {
            Err(e) if matches!(e.raw_os_error(), Some(998 | 1784)) && tries < TRIES => {
                if tries == 0 && KERNEL_IO[0].fetch_add(1, Relaxed) < 32 {
                    crate::warn!("{}: {e}; retrying ({})", what(), describe_host(base, len));
                }
                tries += 1;
                KERNEL_IO[1].fetch_add(1, Relaxed);
                crate::sections::wait_split_range(base, base.saturating_add(len));
                if into_guest && !crate::gpu::native_frame::selected() {
                    crate::gpu::resident::disarm_for_host(base, len);
                }
                // Pages armed through the host (`hosted`; reads from
                // no-access pages fail too); front end 4's held pages
                // released first.
                crate::hostcensus::release(base, len);
                if !crate::gpu::native_frame::selected() {
                    crate::gpu::fe2::c4_release_sync(base, len, false);
                }
                crate::hosted::disarm(base, len);
                std::thread::sleep(std::time::Duration::from_millis(1 << tries.min(5)));
                continue;
            }
            Err(e) if tries > 0 => {
                KERNEL_IO[2].fetch_add(1, Relaxed);
                crate::warn!("{}: still failing after {tries} retries: {e} ({})", what(), describe_host(base, len));
            }
            Ok(_) if tries > 0 && KERNEL_IO[0].load(Relaxed) <= 32 => crate::info!("{}: succeeded on retry {tries}", what()),
            _ => {}
        }
        return r;
    }
}

/// What guest [base, base+len) looks like now (diagnostics): its mappings,
/// the operating system's regions, the write tracking's page states and the
/// last view split.
pub fn describe_host(base: u64, len: u64) -> String {
    let end = base.saturating_add(len.max(1));
    let mut out = format!("{base:#x}+{len:#x}:");
    match MEM.try_lock_for(std::time::Duration::from_millis(20)) {
        Some(st) => {
            for v in st.overlapping(base, end).iter().take(4) {
                out += &format!(" mapping {:#x}+{:#x} {:?} prot {:#x} '{}';", v.start, v.size, v.kind, v.prot, v.name);
            }
        }
        None => out += " (mappings busy);",
    }
    let mut p = base;
    let mut n = 0;
    while p < end && n < 6 {
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(p as _, &mut m, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            out += " (no region)";
            break;
        }
        out += &format!(" region {:#x}+{:#x} state {:#x} protect {:#x} type {:#x};", m.BaseAddress as u64, m.RegionSize, m.State, m.Protect, m.Type);
        p = m.BaseAddress as u64 + m.RegionSize as u64;
        n += 1;
    }
    out += &format!(" {}; {}", crate::gpu::resident::describe(base, len), crate::sections::split_line());
    out
}

fn host_decommit(addr: u64, size: u64) {
    let t0 = std::time::Instant::now();
    // (Front end 4's held pages there: dropped, their pending words dead.)
    if !crate::gpu::native_frame::selected() {
        crate::gpu::fe2::c4_drop_sync(addr, size);
    }
    notify_remap(addr, size, crate::gpu::track::REMAP_DECOMMIT);
    repaged(addr, size);
    // View windows go now (their guest views: imports are of their aliases),
    // the private parts as below.
    let parts = if views_on() {
        let win = mixed_window();
        let mut w = addr & !(win - 1);
        while w < addr + size {
            if view_window(w) {
                mixed_view_release(w);
            }
            w += win;
        }
        private_parts(addr, addr + size)
    } else {
        vec![(addr, addr + size)]
    };
    let mut decommitted = false;
    for (addr, end) in parts {
        let size = end - addr;
        if defer_decommits() && crate::gpu::imports_may_cover(addr, size) {
            let mut d = DEFERRED.lock();
            d.push((addr, addr + size));
            DEFERRED_LEN.store(d.len(), std::sync::atomic::Ordering::Release);
            DEFERRED_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            DEFERRED_STATS[3].fetch_add(size, std::sync::atomic::Ordering::Relaxed);
            HOST_CALLS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            continue;
        }
        let _readers_out = GUEST_READERS.write();
        let _arm = reference_remap_guard();
        for (a, e) in host_pieces(addr, addr + size) {
            unsafe { VirtualFree(a as _, (e - a) as usize, MEM_DECOMMIT) };
        }
        mapping_settled(addr, size, false);
        decommitted = true;
    }
    // (Counted as before: deferred decommits are counted apart.)
    if decommitted {
        note_host_call(2, t0);
    }
}

pub fn host_protect(addr: u64, size: u64, prot: u32) -> Result<(), MemError> {
    let t0 = std::time::Instant::now();
    // Mirror mode: GPU-written dwords reach guest memory before its
    // protection changes (their pages' protections are restored first);
    // front end 4's held pages likewise (released first).
    if !crate::gpu::native_frame::selected() {
        crate::gpu::resident::release_range(addr, size);
        crate::gpu::fe2::c4_release_sync(addr, size, false);
    }
    notify_remap(addr, size, crate::gpu::track::REMAP_PROTECT);
    let mut old = 0u32;
    let _readers_out = GUEST_READERS.write();
    let _arm = reference_remap_guard();
    let (mut ok, mut done) = (1, addr);
    for (a, e) in host_pieces(addr, addr + size) {
        ok = unsafe { VirtualProtect(a as _, (e - a) as usize, win_prot(prot), &mut old) };
        if ok == 0 {
            break;
        }
        done = e;
    }
    // After the change (a failed one left armed pages armed).
    if done > addr {
        mapping_settled(addr, done - addr, false);
    }
    note_host_call(5, t0);
    if ok == 0 { Err(MemError::HostFailure(last_error())) } else { Ok(()) }
}

/// Runs `f` (which writes into the host pages of [addr, addr+size)) with those pages set to `writable`, then puts `back` on them and
/// notes a mapping change of the range (`bump_gen`): the held-copy table (`copyfresh`) hears that the bytes under it were written, as
/// for any other change of the guest map. The guest map's own protection word is not touched. Cost: two `host_protect` calls and one
/// table event per call (a load-time replay of a saved run, once per non-writable run). The error names the step that failed.
pub fn with_host_pages_writable<R>(addr: u64, size: u64, writable: u32, back: u32, f: impl FnOnce() -> R) -> Result<R, (&'static str, MemError)> {
    host_protect(addr, size, writable).map_err(|e| ("host_protect writable", e))?;
    let r = f();
    let put_back = host_protect(addr, size, back).map_err(|e| ("host_protect back", e));
    bump_gen(addr, addr.saturating_add(size), MapOperation::HostWrite);
    put_back?;
    Ok(r)
}

/// A recent unmap or protection removal (`note_unmap`): its guest range,
/// when (ms since the first note, flip), the thread and its guest frames.
struct UnmapNote {
    start: u64,
    end: u64,
    op: &'static str,
    ms: u64,
    flip: u64,
    thread: String,
    /// Guest return addresses (`exception::current_guest_returns`).
    frames: Vec<u64>,
}

/// The last UNMAP_NOTES unmaps and protection removals (a separate lock:
/// fault reports read it while the memory map's lock may be held).
static UNMAPS: Mutex<std::collections::VecDeque<UnmapNote>> = Mutex::new(std::collections::VecDeque::new());
const UNMAP_NOTES: usize = 8192;

/// `DS_UNMAP_FRAMES=0` (boot): unmap notes without the unmapping thread's
/// guest frames.
fn unmap_frames() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !env_is("DS_UNMAP_FRAMES", "0"))
}

/// Notes an unmap (or a protection change to no access) for fault reports
/// (`unmaps_covering`): the title's level changes free memory that jobs
/// still read in a share of loads (FINDINGS.md 2026-10-19).
fn note_unmap(st: &MemState, op: &'static str, start: u64, end: u64) {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let t = std::time::Instant::now();
    let ms = T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    let n = UnmapNote {
        start,
        end,
        op,
        ms,
        flip: crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed),
        thread: crate::log::thread_name(),
        // Guest frames checked against the memory map (the caller holds
        // it), not by an operating-system query per frame: that took ~10 ms
        // per unmap while a level streamed in (11.5 s of a 20 s window at
        // 1-1, the frame rate a third of normal; FINDINGS.md 2026-10-19).
        frames: if unmap_frames() {
            crate::exception::current_guest_returns(6, &|a| st.find(a).is_some_and(|v| v.kind != VmaKind::Reserved && v.prot != 0))
        } else {
            Vec::new()
        },
    };
    // The first notes with frames, once (the walk works where it matters).
    static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if !n.frames.is_empty() && SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3 {
        let v: Vec<String> = n.frames.iter().map(|&a| crate::exception::describe_guest(a)).collect();
        crate::info!("mem: unmap note {op} {start:#x}..{end:#x} by {}: {}", n.thread, v.join(" <- "));
    }
    let mut g = UNMAPS.lock();
    if g.len() >= UNMAP_NOTES {
        g.pop_front();
    }
    g.push_back(n);
    drop(g);
    note_host_call(7, t);
}

/// The noted unmaps covering `addr`, newest first (at most four): fault
/// reports of reads from memory the title freed. Empty while the notes are
/// being written.
pub fn unmaps_covering(addr: u64) -> Vec<String> {
    let Some(g) = UNMAPS.try_lock() else { return vec!["(notes busy)".into()] };
    let now = g.back().map_or(0, |n| n.ms);
    g.iter()
        .rev()
        .filter(|n| n.start <= addr && addr < n.end)
        .take(4)
        .map(|n| {
            let frames = if n.frames.is_empty() {
                String::new()
            } else {
                let v: Vec<String> = n.frames.iter().map(|&a| crate::exception::describe_guest(a)).collect();
                format!(": {}", v.join(" <- "))
            };
            format!("{} {:#x}..{:#x} at flip {} ({} ms before the last note) by {}{frames}", n.op, n.start, n.end, n.flip, now.saturating_sub(n.ms), n.thread)
        })
        .collect()
}

/// `DS_TRACE_MAP=<hex lo>-<hex hi>`: logs every map, unmap and protection
/// change that touches [lo, hi), with the calling thread's guest frames.
fn trace_map(op: &str, start: u64, end: u64, detail: std::fmt::Arguments) {
    static RANGE: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    let r = RANGE.get_or_init(|| {
        let v = std::env::var("DS_TRACE_MAP").ok()?;
        let (lo, hi) = v.split_once('-')?;
        let h = |x: &str| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok();
        Some((h(lo)?, h(hi)?))
    });
    if let Some((lo, hi)) = *r {
        if start < hi && lo < end {
            crate::info!("mem trace: {op} {start:#x}..{end:#x} {detail} [{}]: {}", crate::log::thread_name(), crate::exception::current_guest_frames(8).join(" <- "));
        }
    }
}

/// Maps the views of a new mapping (`sections`): the guest view and its
/// alias. Returns (alias slots, as `Vma::slots`; anonymous-section offset).
fn section_commit(addr: u64, size: u64, kind: VmaKind, prot: u32, phys: u64) -> Result<(u8, u64), MemError> {
    use crate::sections::{self as sec, Sec};
    notify_remap(addr, size, crate::gpu::track::REMAP_COMMIT);
    repaged(addr, size);
    let (which, off) = if kind == VmaKind::Direct { (Sec::Dmem, phys) } else { (Sec::Anon, sec::anon_alloc(size).ok_or(MemError::NoSpace)?) };
    mapped_over_gpu_writes(addr, size, which == Sec::Dmem, off);
    let _arm = reference_remap_guard();
    if let Err(e) = sec::map_new_view(addr, size, which, off, win_prot(prot)) {
        crate::warn!("mem: {e}");
        if which == Sec::Anon {
            sec::anon_free(off, size);
        }
        return Err(MemError::HostFailure(0));
    }
    let slots = match sec::map_alias(addr, size, which, off) {
        Ok(s) => 1u8 << s,
        Err(e) => {
            crate::warn!("mem: {e} (the GPU cannot import it)");
            0
        }
    };
    mapping_settled(addr, size, false);
    Ok((slots, if which == Sec::Anon { off } else { 0 }))
}

/// Unmaps the views of mapping `v` (`sections`): its guest view now, its
/// alias once nothing maps through it and no GPU import may use it.
fn section_release(v: &Vma) {
    notify_remap(v.start, v.size, crate::gpu::track::REMAP_DECOMMIT);
    repaged(v.start, v.size);
    {
        let _readers_out = GUEST_READERS.write();
        let _arm = reference_remap_guard();
        if let Err(e) = crate::sections::unmap_view(v.start) {
            crate::warn!("mem: {e}");
        }
        mapping_settled(v.start, v.size, false);
    }
    for slot in 0..crate::sections::ALIAS_SLOTS as u8 {
        if v.slots & (1 << slot) != 0 {
            crate::sections::alias_unref(v.start, v.size, slot, crate::gpu::imports_may_cover);
        }
    }
    if v.kind != VmaKind::Direct {
        crate::sections::anon_free(v.off, v.size);
    }
}

/// Guest mappings unmapped while unfinished GPU work writes them: their
/// physical pages (section offset) and the batch: with section-backed memory
/// those writes land in the pages wherever they are mapped next
/// (`section_commit` waits for the batch with `DS_PHYS_WAIT=1`). Counts:
/// [unmapped with writes pending, of them direct, mapped again while
/// pending, waits that ended in time].
static PENDING_REUSE: Mutex<Vec<(bool, u64, u64, u64, u64)>> = Mutex::new(Vec::new());
pub static PENDING_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

fn phys_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_is("DS_PHYS_WAIT", "1"))
}

/// Only the previous engine's batch log. Native imports are pinned separately
/// (gpu::imports_may_cover), and decommit notices schedule image retirement.
/// Neither proves that copying a view or reusing a page waits for its writers.
fn pending_gpu_writes(base: u64, size: u64) -> Option<u64> {
    if crate::gpu::native_frame::selected() {
        return None;
    }
    crate::gpu::exec::pending_writes(base, size)
}

fn unmapped_with_gpu_writes(v: &Vma) {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(seq) = pending_gpu_writes(v.start, v.size) else { return };
    let direct = v.kind == VmaKind::Direct;
    let n = PENDING_STATS[0].fetch_add(1, Relaxed);
    if direct {
        PENDING_STATS[1].fetch_add(1, Relaxed);
    }
    if n < 16 {
        crate::info!(
            "mem: {:?} {:#x}+{:#x} '{}' unmapped while batch {seq} (completed up to {}) writes it",
            v.kind,
            v.start,
            v.size,
            v.name,
            crate::gpu::exec::completed_seq()
        );
    }
    if crate::sections::on() {
        let off = if direct { v.phys } else { v.off };
        let mut g = PENDING_REUSE.lock();
        let done = crate::gpu::exec::completed_seq();
        g.retain(|e| e.3 > done);
        if g.len() < 4096 {
            g.push((direct, off, v.size, seq, v.start));
        }
    }
}

/// A new mapping of section pages [off, off+size) (`direct`: direct memory,
/// else anonymous): GPU work still writing them through an earlier mapping
/// is counted, and waited for with `DS_PHYS_WAIT=1` (at most 250 ms).
fn mapped_over_gpu_writes(addr: u64, size: u64, direct: bool, off: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    // Only unmapped_with_gpu_writes adds old batches to PENDING_REUSE.
    if crate::gpu::native_frame::selected() {
        return;
    }
    let hit = {
        let mut g = PENDING_REUSE.lock();
        if g.is_empty() {
            return;
        }
        let done = crate::gpu::exec::completed_seq();
        g.retain(|e| e.3 > done);
        g.iter().filter(|e| e.0 == direct && e.1 < off + size && off < e.1 + e.2).max_by_key(|e| e.3).copied()
    };
    let Some((_, o, n, seq, va)) = hit else { return };
    let k = PENDING_STATS[2].fetch_add(1, Relaxed);
    let waited = phys_wait() && crate::gpu::exec::wait_done_for(seq, std::time::Duration::from_millis(250));
    if waited {
        PENDING_STATS[3].fetch_add(1, Relaxed);
    }
    if k < 16 {
        crate::info!(
            "mem: {} {off:#x}+{size:#x} mapped at {addr:#x} while batch {seq} still writes {o:#x}+{n:#x} through its previous mapping at {va:#x}{}",
            if direct { "direct memory" } else { "anonymous memory" },
            if phys_wait() { if waited { " (waited for it)" } else { " (wait timed out)" } } else { "" }
        );
    }
}

/// Alias views mapped by `bridge_aliases`.
pub static BRIDGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Makes one alias slot cover guest [start, end) without a gap (`sections`;
/// a GPU import is of one slot's alias views): a binding over mappings whose
/// aliases lie in different slots (a mapping takes another slot while an
/// older alias at its addresses is still referenced or imported) could not
/// be imported (24,448 such bindings in tour 20261015-163640, bound as zeros
/// or left out). Each mapping there without an alias in the first slot that
/// is free or covered over all of them gets one, referenced like its first.
/// Returns that slot.
pub fn bridge_aliases(start: u64, end: u64) -> Option<u8> {
    use crate::sections::{self as sec, Sec};
    let mut st = MEM.lock();
    let vmas = st.overlapping(start, end);
    let mut p = start;
    for v in &vmas {
        if v.start > p || v.kind == VmaKind::Reserved {
            return None;
        }
        p = v.end();
    }
    if p < end {
        return None;
    }
    let slot = (0..sec::ALIAS_SLOTS as u8).find(|&slot| vmas.iter().all(|v| sec::alias_covers(v.start, v.size, slot) || sec::alias_free(v.start, v.size, slot)))?;
    for v in &vmas {
        if sec::alias_covers(v.start, v.size, slot) {
            continue;
        }
        let (which, off) = if v.kind == VmaKind::Direct { (Sec::Dmem, v.phys) } else { (Sec::Anon, v.off) };
        if let Err(e) = sec::map_alias_in(v.start, v.size, which, off, slot) {
            crate::warn!("mem: bridging aliases for {start:#x}..{end:#x}: {e}");
            return None;
        }
        if let Some(m) = st.vmas.get_mut(&v.start) {
            m.slots |= 1 << slot;
        }
        BRIDGES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    Some(slot)
}

/// Splits the guest view of mapping `v` at `at` (`sections`): views cannot
/// be unmapped in part, so it is unmapped and mapped again as two views of
/// the same section pages (contents kept). Faults of other threads inside it
/// meanwhile wait (`sections::wait_split`); the residency's protections of its
/// pages are reset.
fn section_split(v: &Vma, at: u64, why: usize) {
    use crate::sections::{self as sec, Sec};
    let (which, off) = if v.kind == VmaKind::Direct { (Sec::Dmem, v.phys) } else { (Sec::Anon, v.off) };
    notify_remap(v.start, v.size, crate::gpu::track::REMAP_PROTECT);
    let _readers_out = GUEST_READERS.write();
    let _arm = reference_remap_guard();
    sec::split_begin(v.start, v.end(), why);
    let lo = at - v.start;
    let r = sec::unmap_view(v.start)
        .and_then(|_| sec::map_view(v.start, lo, which, off, win_prot(v.prot)))
        .and_then(|_| sec::map_view(at, v.end() - at, which, off + lo, win_prot(v.prot)));
    sec::split_end();
    mapping_settled(v.start, v.size, r.is_ok());
    if let Err(e) = r {
        crate::error!("mem: splitting the view {:#x}+{:#x} at {at:#x}: {e}", v.start, v.size);
    }
}

impl MemState {
    /// An empty map (tests of the memory trail).
    #[cfg(test)]
    pub fn for_test() -> MemState {
        MemState {
            vmas: BTreeMap::new(),
            dmem: BTreeMap::new(),
            flexible_used: 0,
            owned: BTreeMap::new(),
            allocation_lifetimes: crate::gpu::native_frame::cpu_writes::Allocations::new(),
            internal_cursor: INTERNAL_BASE,
            mapped_without_direct_alloc: false,
        }
    }

    /// Finds a free, aligned range of `size` bytes at or above `hint`.
    pub fn find_free(&self, hint: u64, size: u64, align: u64, limit: u64) -> Option<u64> {
        let align = align.max(PAGE);
        let mut cand = align_up(hint, align);
        for (_, v) in self.vmas.range(..) {
            if v.end() <= cand {
                continue;
            }
            if v.start >= cand + size {
                break;
            }
            cand = align_up(v.end(), align);
        }
        if cand + size <= limit { Some(cand) } else { None }
    }

    pub fn find(&self, addr: u64) -> Option<&Vma> {
        self.vmas.range(..=addr).next_back().map(|(_, v)| v).filter(|v| addr < v.end())
    }

    /// Ensures a VMA boundary exists at `addr`.
    fn split_at(&mut self, addr: u64, why: usize) {
        let Some(v) = self.vmas.range(..addr).next_back().map(|(_, v)| v.clone()) else { return };
        if addr > v.start && addr < v.end() {
            if view_window(addr) && addr & (mixed_window() - 1) != 0 {
                mixed_view_privatize(addr & !(mixed_window() - 1), v.prot);
            }
            if crate::sections::on() && v.kind != VmaKind::Reserved {
                section_split(&v, addr, why);
            }
            let mut lo = v.clone();
            lo.size = addr - v.start;
            let mut hi = v;
            hi.size = hi.end() - addr;
            if hi.kind == VmaKind::Direct {
                hi.phys += lo.size;
            } else {
                hi.off += lo.size;
            }
            hi.start = addr;
            if let Some(&owned) = self.owned.get(&lo.start) {
                self.owned.insert(addr, owned);
            }
            self.vmas.insert(lo.start, lo);
            self.vmas.insert(hi.start, hi);
        }
    }

    fn overlapping(&self, start: u64, end: u64) -> Vec<Vma> {
        let mut out = Vec::new();
        if let Some((_, v)) = self.vmas.range(..start).next_back() {
            if v.end() > start {
                out.push(v.clone());
            }
        }
        for (_, v) in self.vmas.range(start..end) {
            out.push(v.clone());
        }
        out
    }

    /// Removes mappings in [start, end), decommitting host pages. Reserved ranges
    /// are left reserved only if `keep_reserved`.
    pub fn unmap_range(&mut self, start: u64, end: u64) {
        self.unmap_range_for(start, end, crate::sections::SPLIT_UNMAP);
    }

    /// `unmap_range`; `why` names the cause of view splits (diagnostics).
    fn unmap_range_for(&mut self, start: u64, end: u64, why: usize) {
        trace_map("unmap", start, end, format_args!(""));
        crate::memtrail::engine(self, "drop", start, end, format_args!("(split cause {why})"), false);
        note_unmap(self, "unmap", start, end);
        rg_clear(start, end);
        let (generation, observed) = bump_gen(start, end, MapOperation::Unmap);
        let observed_generation = observed.then_some(generation);
        self.split_at(start, why);
        self.split_at(end, why);
        let keys: Vec<u64> = self.vmas.range(start..end).map(|(k, _)| *k).collect();
        for k in keys {
            self.note_cpu_unmap(&self.vmas[&k], generation);
            let v = self.vmas.remove(&k).unwrap();
            self.owned.remove(&k);
            if matches!(v.kind, VmaKind::Direct | VmaKind::Flexible) {
                unmapped_with_gpu_writes(&v);
            }
            if v.kind == VmaKind::Direct {
                let mut r = REMAP.lock();
                if r.released.len() > 1 << 16 {
                    r.released.clear();
                }
                r.released.insert(v.phys, (v.start, v.size));
            }
            if v.kind == VmaKind::Direct && phys_carry() && !crate::sections::on() {
                park(v.start, v.phys, v.size);
            }
            if v.kind != VmaKind::Reserved {
                if crate::sections::on() {
                    section_release(&v);
                } else {
                    host_decommit(v.start, v.size);
                }
                if let Some(generation) = observed_generation {
                    let op = if why == crate::sections::SPLIT_MAP_OVER {
                        publication::UNMAPPED_FOR_REPLACEMENT
                    } else {
                        publication::UNMAPPED
                    };
                    let backing = if v.kind == VmaKind::Direct { v.phys } else { obs::U };
                    observe_memory_lifetime(op, generation, v.start, v.size, backing);
                }
            }
            if v.kind == VmaKind::Flexible {
                self.flexible_used = self.flexible_used.saturating_sub(v.size);
            }
        }
        self.rg_update(start, end);
    }

    /// Maps [addr, addr+size). For fixed mappings any existing mapping there is replaced.
    #[allow(clippy::too_many_arguments)]
    pub fn map(
        &mut self,
        addr: u64,
        size: u64,
        kind: VmaKind,
        prot: u32,
        phys: u64,
        mtype: i32,
        name: &str,
    ) -> Result<u64, MemError> {
        if addr < GUEST_BASE || addr + size > GUEST_END || size == 0 {
            return Err(MemError::Invalid);
        }
        crate::memtrail::engine(self, "add", addr, addr + size, format_args!("{kind:?} prot {prot:#x} phys {phys:#x} type {mtype} '{name}'"), false);
        let existing = self.overlapping(addr, addr + size);
        // (A window other memory of the process held at the start is never mapped over: its
        // window cannot be made, `mixed_make`; the review of 2026-11-25 night.)
        if existing.iter().any(|v| v.kind == VmaKind::Reserved && v.name == HOST_HOLE_NAME) {
            return Err(MemError::Busy);
        }
        if kind == VmaKind::Direct {
            // Diagnostics: contents the console would keep.
            let same = existing
                .iter()
                .filter(|v| v.kind == VmaKind::Direct && v.phys.wrapping_sub(phys) == v.start.wrapping_sub(addr))
                .map(|v| v.end().min(addr + size) - v.start.max(addr))
                .sum::<u64>();
            let mut r = REMAP.lock();
            if same > 0 {
                r.in_place += 1;
                r.in_place_bytes += same;
                if r.logged < 24 {
                    r.logged += 1;
                    crate::info!("mem: direct {addr:#x}+{size:#x} (phys {phys:#x}) mapped again over its own pages ({same:#x} bytes zeroed here) '{name}'");
                }
            }
            let prior: Vec<(u64, u64, u64)> = r
                .released
                .range(phys.saturating_sub(1 << 30)..phys + size)
                .filter(|(p, (_, n))| **p < phys + size && phys < **p + *n)
                .map(|(p, (va, n))| (*p, *va, *n))
                .collect();
            for (p, va, n) in prior {
                if va.wrapping_sub(p) != addr.wrapping_sub(phys) {
                    r.moved += 1;
                    r.moved_bytes += n.min(size);
                    if r.logged < 24 {
                        r.logged += 1;
                        crate::info!("mem: direct phys {p:#x}+{n:#x}, last mapped at {va:#x}, now mapped at {:#x} '{name}' (contents not carried over)", addr + p.saturating_sub(phys));
                    }
                }
            }
        }
        if !existing.is_empty() {
            self.unmap_range_for(addr, addr + size, crate::sections::SPLIT_MAP_OVER);
        }
        let (mut slots, mut off) = (0u8, 0);
        let mut reused = Vec::new();
        if kind == VmaKind::Direct && size >= 64 << 20 {
            // (What `DS_MIXED_VIEWS` rules name.)
            static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
                crate::info!("mem: direct mapping '{name}' {addr:#x}+{size:#x} (phys {phys:#x}, prot {prot:#x})");
            }
        }
        if kind == VmaKind::Direct && mixed() && !crate::sections::on() && view_rules().iter().any(|(n, s)| n == name && *s == size) {
            mixed_views_make(addr, size, phys, prot);
        }
        if kind != VmaKind::Reserved {
            if crate::sections::on() {
                (slots, off) = section_commit(addr, size, kind, prot, phys)?;
            } else if let Err(e) = host_commit(addr, size, prot, &mut reused) {
                if views_on() {
                    let win = mixed_window();
                    let mut w = addr & !(win - 1);
                    while w < addr + size {
                        if view_window(w) {
                            mixed_view_release(w);
                        }
                        w += win;
                    }
                }
                return Err(e);
            }
        }
        if kind == VmaKind::Direct && phys_carry() && !crate::sections::on() {
            unpark(addr, phys, size, prot);
        }
        if kind != VmaKind::Reserved {
            // Alignment of mappings (64 KiB: what section views may need);
            // direct ones counted with their physical offset.
            let bits = if kind == VmaKind::Direct { addr | size | phys } else { addr | size };
            let k = if bits & 0xFFFF == 0 { 0 } else if bits & 0x3FFF == 0 { 1 } else { 2 };
            MAP_ALIGN[k + if kind == VmaKind::Direct { 0 } else { 3 }].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if kind == VmaKind::Direct {
            // Diagnostics: physical memory mapped without an allocation
            // (with sections it shows whatever those pages hold).
            let covered: u64 = self.dmem.range(..phys + size).filter(|(s, b)| **s + b.size > phys).map(|(s, b)| (s + b.size).min(phys + size) - (*s).max(phys)).sum();
            if covered < size {
                self.mapped_without_direct_alloc = true;
                static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                    crate::warn!("mem: direct {addr:#x}+{size:#x} maps phys {phys:#x} of which {:#x} bytes are not allocated '{name}'", size - covered);
                }
            }
        }
        if kind == VmaKind::Direct {
            let alias = direct_physical_alias(
                std::iter::once((phys, phys + size)),
                || self.vmas.values().filter(|v| v.kind == VmaKind::Direct).map(|v| (v.start, (v.phys, v.phys + v.size))),
            ).existing();
            if let Some(old) = alias.filter(|_| !crate::sections::on()) {
                crate::warn!(
                    "direct memory aliasing: phys {phys:#x}+{size:#x} already mapped at {old:#x} (new va {addr:#x}); contents are NOT shared",
                );
            }
            self.expose_image_mapping(phys, phys + size, prot, alias.is_some());
            // A deferred decommit reuses committed host pages. Recommitting with
            // read-only flags does not prove the earlier write access ended.
            if !host_cpu_writable(prot) {
                for (lo, hi) in reused {
                    self.expose_image_writer(phys + (lo - addr), phys + (hi - addr), true);
                }
            }
        }
        if kind == VmaKind::Flexible {
            self.flexible_used += size;
        }
        self.vmas.insert(addr, Vma { start: addr, size, kind, prot, phys, mtype, name: name.to_string(), slots, off, born: crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed) });
        if matches!(kind, VmaKind::Flexible | VmaKind::Module | VmaKind::Internal) {
            self.owned.insert(addr, OwnedAllocation { id: next_backing_lifetime(), base: addr });
        }
        let physical = (kind == VmaKind::Direct).then_some(phys);
        let operation = MapOperation::Map { kind, prot, physical };
        if let Some(generation) = self.publish_readable(addr, addr + size, operation).filter(|_| kind != VmaKind::Reserved) {
            let backing = physical.unwrap_or(obs::U);
            observe_memory_lifetime(publication::MAPPED, generation, addr, size, backing);
        }
        trace_map("map", addr, addr + size, format_args!("{kind:?} prot {prot:#x} phys {phys:#x} '{name}'"));
        Ok(addr)
    }

    /// Maximal run of adjacent committed direct/flexible mappings containing
    /// `addr`: [start, end).
    pub fn committed_span(&self, addr: u64) -> Option<(u64, u64)> {
        let usable = |v: &Vma| matches!(v.kind, VmaKind::Direct | VmaKind::Flexible);
        let v = self.find(addr).filter(|v| usable(v))?;
        let (mut start, mut end) = (v.start, v.end());
        while let Some(p) = self.vmas.range(..start).next_back().map(|(_, p)| p).filter(|p| p.end() == start && usable(p)) {
            start = p.start;
        }
        while let Some(n) = self.vmas.get(&end).filter(|n| usable(n)) {
            end = n.end();
        }
        Some((start, end))
    }

    pub fn protect(&mut self, start: u64, end: u64, prot: u32) -> Result<(), MemError> {
        trace_map("protect", start, end, format_args!("prot {prot:#x}"));
        crate::memtrail::engine(self, "protect", start, end, format_args!("prot {prot:#x}"), false);
        if prot & 7 == 0 {
            note_unmap(self, "protect none", start, end);
        }
        self.split_at(start, crate::sections::SPLIT_PROTECT);
        self.split_at(end, crate::sections::SPLIT_PROTECT);
        if host_cpu_writable(prot) {
            let writable: Vec<_> = self.vmas.range(start..end).filter_map(|(_, v)| {
                (v.kind == VmaKind::Direct).then_some((v.phys, v.phys + v.size))
            }).collect();
            for (lo, hi) in writable {
                self.expose_image_writer(lo, hi, true);
            }
        }
        rg_clear(start, end);
        // Before the pages change too: a bulk reader that checked the table
        // before taking `GUEST_READERS` sees the generation move
        // (`table_view_held`).
        let (generation, _) = bump_gen(start, end, MapOperation::ProtectBegin);
        let keys: Vec<u64> = self.vmas.range(start..end).map(|(k, _)| *k).collect();
        for k in keys {
            let v = self.vmas.get_mut(&k).unwrap();
            if v.kind == VmaKind::Reserved {
                continue;
            }
            v.prot = prot;
            if let Err(err) = host_protect(v.start, v.size, prot) {
                // The guest table already has the new protection through this VMA.
                // Keep the same publication and the original failing host behaviour.
                let changed_end = v.end();
                if let Some(entry) = CHANGES.write().iter_mut().rev().find(|entry| entry.generation == generation) {
                    entry.operation = Some(MapOperation::Protect { prot, end: changed_end });
                }
                return Err(err);
            }
        }
        self.publish_readable(start, end, MapOperation::Protect { prot, end });
        Ok(())
    }

    /// Protection and memory type over `[start, end)` (`sceKernelMtypeprotect`, and `sceKernelBatchMap` operation 4,
    /// ORBIS_KERNEL_MAP_OP_TYPE_PROTECT; shadPS4 `memory.cpp` `sceKernelMtypeprotect` -> `ProtectType`). Pieces are split at both
    /// ends as `protect` does. The type is recorded on every mapped (not reserved) piece in the range; for direct memory it is the
    /// type of the physical allocation they map (`dmem_set_type`: shadPS4 `vm_map.cpp` `VmMap::ProtectType` calls
    /// `DmemManager::UpdateMtype` on the physical range), so every mapping of that range, and `sceKernelGetDirectMemoryType`,
    /// answer with it. A flexible piece has no physical allocation: it keeps the type on the piece itself (shadPS4 refuses
    /// ProtectType there with ENOTSUP; the port keeps what the previous version recorded). On a PC the type changes no host
    /// attribute (the engine owns GPU coherence); only the answers the title reads. Cost: one protect plus a walk of the
    /// pieces and blocks in the range, at the call, nothing per frame.
    pub fn protect_type(&mut self, start: u64, end: u64, prot: u32, mtype: i32) -> Result<(), MemError> {
        self.protect(start, end, prot)?;
        let mut phys: Vec<(u64, u64)> = Vec::new();
        for (_, v) in self.vmas.range_mut(start..end) {
            if v.kind == VmaKind::Reserved {
                continue;
            }
            // (A direct piece with no allocation under it keeps the type here; one with an allocation is set again below.)
            v.mtype = mtype;
            if v.kind == VmaKind::Direct {
                phys.push((v.phys, v.phys + v.size));
            }
        }
        for (lo, hi) in phys {
            self.dmem_set_type(lo, hi, mtype);
        }
        Ok(())
    }

    /// The type of the allocated direct memory in `[lo, hi)` (blocks split at the ends; unallocated gaps stay unallocated).
    ///
    /// THE RULE (owner G391, best evidence): the memory type of direct memory belongs to the physical allocation, not to a
    /// mapping. shadPS4 `dmem_map.h` keeps `mtype` on `DmemEntry` only (the VM entry has no type field);
    /// `DmemManager::UpdateMtype` and `SetDirectMemoryType` change it for a physical range; `MemoryManager::VirtualQuery`
    /// (`kernel.cpp`) answers a direct mapping's `memory_type` and its extent from `DmemManager::GetDirectMemoryType` of the
    /// physical address behind the queried address; `sceKernelMapDirectMemory2` with a type other than -1 sets the type of
    /// the physical range it maps (`MapDirectMemory`, `mtype_override`). So retyping through one mapping retypes every mapping
    /// of that physical range and both queries answer the same. `Vma::mtype` of a direct mapping is kept equal to the type at
    /// its first physical page (what the save table holds) and is set again here for every direct mapping touching the range.
    pub fn dmem_set_type(&mut self, lo: u64, hi: u64, mtype: i32) {
        let keys: Vec<u64> = self.dmem.range(..hi).filter(|(s, b)| **s + b.size > lo).map(|(s, _)| *s).collect();
        for s in keys {
            let b = self.dmem.remove(&s).unwrap();
            let e = s + b.size;
            if s < lo {
                self.dmem.insert(s, DmemBlock { size: lo - s, ..b });
            }
            if e > hi {
                self.dmem.insert(hi, DmemBlock { size: e - hi, ..b });
            }
            self.dmem.insert(s.max(lo), DmemBlock { size: e.min(hi) - s.max(lo), mtype, ..b });
        }
        let touched: Vec<u64> = self.vmas.iter().filter(|(_, v)| v.kind == VmaKind::Direct && v.phys < hi && v.phys + v.size > lo).map(|(k, _)| *k).collect();
        for k in touched {
            let phys = self.vmas[&k].phys;
            if let Some(t) = self.dmem_type_at(phys) {
                self.vmas.get_mut(&k).unwrap().mtype = t;
            }
        }
    }

    /// The type a new direct mapping of physical `phys` carries from the start: the one its call passes (`given`, not -1:
    /// `sceKernelMapDirectMemory2`), else the type of the allocation at `phys` (`sceKernelMapDirectMemory`, `...Named...`,
    /// `sceKernelBatchMap` operation 0), 0 where nothing is allocated. Pure.
    pub fn direct_map_type(&self, phys: u64, given: i32) -> i32 {
        if given != -1 { given } else { self.dmem_type_at(phys).unwrap_or(0) }
    }

    fn expose_image_mapping(&mut self, start: u64, end: u64, prot: u32, alias: bool) {
        let writable = host_cpu_writable(prot);
        if writable || !alias {
            self.expose_image_writer(start, end, writable);
            return;
        }
        let mut aliases: Vec<_> = self.vmas.values().filter(|v| v.kind == VmaKind::Direct)
            .filter_map(|v| {
                let lo = start.max(v.phys);
                let hi = end.min(v.phys + v.size);
                (lo < hi).then_some((lo, hi))
            }).collect();
        aliases.sort_unstable();
        let mut at = start;
        for (lo, hi) in aliases {
            self.expose_image_writer(at, lo, false);
            self.expose_image_writer(at.max(lo), hi, true);
            at = at.max(hi);
        }
        self.expose_image_writer(at, end, false);
    }

    fn expose_image_writer(&mut self, start: u64, end: u64, unproved: bool) {
        if start >= end { return }
        for at in [start, end] {
            if let Some((&base, &block)) = self.dmem.range(..at).next_back() {
                let block_end = base + block.size;
                if at < block_end {
                    self.dmem.insert(base, DmemBlock { size: at - base, ..block });
                    self.dmem.insert(at, DmemBlock { size: block_end - at, ..block });
                }
            }
        }
        for (_, block) in self.dmem.range_mut(start..end) {
            block.image_writer_unproven |= unproved;
            block.image_exposure = block.image_exposure.saturating_add(1);
        }
    }

    fn direct_lifetime(&self, physical: u64, len: u64) -> Option<(u64, u64, bool)> {
        let end = physical.checked_add(len)?;
        self.direct_lifetime_until(physical, end)
    }

    /// Each backing's `direct_backing_current` answer against this table.
    fn backings_current(&self, backings: &[DirectBacking]) -> Vec<bool> {
        backings.iter().map(|b| self.direct_lifetime(b.physical, b.len) == Some((b.lifetime, b.exposure, true))).collect()
    }

    fn backing_protected_parts(&self, backing: DirectBacking) -> Vec<(u64, u64)> {
        let start = backing.physical;
        let Some(end) = start.checked_add(backing.len) else { return Vec::new() };
        let first = self.dmem.range(..=start).next_back().map_or(start, |(&base, _)| base);
        self.dmem.range(first..end).filter_map(|(&base, block)| {
            let lo = start.max(base);
            let hi = end.min(base + block.size);
            (lo < hi && block.lifetime == backing.lifetime && block.image_exposure == backing.exposure
                && !block.image_writer_unproven).then_some((lo, hi))
        }).collect()
    }

    fn direct_lifetime_until(&self, physical: u64, end: u64) -> Option<(u64, u64, bool)> {
        let mut at = physical;
        let mut lifetime = None;
        let mut protected = true;
        while at < end {
            let (&base, block) = self.dmem.range(..=at).next_back()?;
            let next = base.checked_add(block.size)?;
            let identity = (block.lifetime, block.image_exposure);
            if next <= at || block.lifetime == 0 || lifetime.is_some_and(|l| l != identity) {
                return None;
            }
            lifetime = Some(identity);
            protected &= !block.image_writer_unproven;
            at = next;
        }
        let (id, exposure) = lifetime?;
        Some((id, exposure, protected))
    }

    fn direct_backing_check(&self, start: u64, end: u64) -> DirectBackingCheck {
        self.direct_backing_with(&mut Evaluation::<Off>::off(), start, end)
    }

    #[inline(always)]
    pub(crate) fn direct_backing_with<P: EvaluationPolicy>(
        &self,
        evaluation: &mut Evaluation<'_, P>,
        start: u64,
        end: u64,
    ) -> DirectBackingCheck {
        check_direct_backing(evaluation, start, end, |at| {
            let v = self.find(at)?;
            Some(BackingMapping {
                kind: v.kind,
                prot: v.prot,
                physical: v.phys.checked_add(at - v.start),
                end: v.end(),
            })
        }, |physical, physical_end| {
            self.direct_lifetime_until(physical, physical_end).map(|(lifetime, exposure, _)| (lifetime, exposure))
        }, |_| true)
    }

    fn direct_backing(&self, start: u64, end: u64) -> Option<DirectBacking> {
        self.direct_backing_check(start, end).result().ok()
    }

    /// The type of the allocated direct memory at physical `phys` (None: not allocated).
    pub fn dmem_type_at(&self, phys: u64) -> Option<i32> {
        self.dmem.range(..=phys).next_back().filter(|(s, b)| phys < **s + b.size).map(|(_, b)| b.mtype)
    }

    /// The run of touching allocated blocks of one type around physical `phys`: (type, start, end). `sceKernelVirtualQuery`
    /// clips a direct mapping to it (shadPS4 `VirtualQuery` clips to the `DmemEntry`, which it merges with equal neighbours).
    pub fn dmem_type_run(&self, phys: u64) -> Option<(i32, u64, u64)> {
        let (&s0, b0) = self.dmem.range(..=phys).next_back().filter(|(s, b)| phys < **s + b.size)?;
        let (mut lo, mut hi) = (s0, s0 + b0.size);
        while let Some((&s, b)) = self.dmem.range(..lo).next_back() {
            if s + b.size != lo || b.mtype != b0.mtype {
                break;
            }
            lo = s;
        }
        while let Some(b) = self.dmem.get(&hi) {
            if b.mtype != b0.mtype {
                break;
            }
            hi += b.size;
        }
        Some((b0.mtype, lo, hi))
    }

    pub fn dmem_allocate(&mut self, search_start: u64, search_end: u64, len: u64, align: u64, mtype: i32) -> Option<u64> {
        let align = align.max(PAGE);
        let end_limit = search_end.min(DMEM_SIZE);
        let mut cand = align_up(search_start, align);
        for (&s, b) in self.dmem.iter() {
            if s + b.size <= cand {
                continue;
            }
            if s >= cand + len {
                break;
            }
            cand = align_up(s + b.size, align);
        }
        if cand + len > end_limit {
            return None;
        }
        crate::memtrail::engine(self, "dmem alloc", cand, cand + len, format_args!("type {mtype} align {align:#x}"), true);
        let lifetime = next_backing_lifetime();
        self.dmem.insert(cand, DmemBlock { size: len, mtype, lifetime, ..Default::default() });
        // Some modes permit direct mappings before there is an allocation.
        // Their prior host-writer history is unknown, restricted to the mapped parts.
        if self.mapped_without_direct_alloc {
            let end = cand + len;
            let mapped: Vec<_> = self.vmas.values().filter(|v| v.kind == VmaKind::Direct)
                .filter_map(|v| {
                    let lo = cand.max(v.phys);
                    let hi = end.min(v.phys + v.size);
                    (lo < hi).then_some((lo, hi))
                }).collect();
            for (lo, hi) in mapped {
                self.expose_image_writer(lo, hi, true);
            }
        }
        if crate::sections::on() || (mixed() && crate::sections::ready()) {
            crate::sections::dmem_allocated(cand, len);
        }
        if obs::history(obs::group::RESOURCES) {
            observe_memory_lifetime(publication::DIRECT_ALLOCATED, obs::U, obs::U, len, cand);
        }
        Some(cand)
    }

    pub fn dmem_release(&mut self, start: u64, len: u64) {
        let end = start + len;
        crate::memtrail::engine(self, "dmem release", start, end, format_args!(""), true);
        let observe = obs::history(obs::group::RESOURCES);
        let keys: Vec<u64> = self.dmem.range(..end).filter(|(s, b)| **s + b.size > start).map(|(s, _)| *s).collect();
        for s in keys {
            let b = self.dmem.remove(&s).unwrap();
            if s < start {
                self.dmem.insert(s, DmemBlock { size: start - s, ..b });
            }
            if s + b.size > end {
                self.dmem.insert(end, DmemBlock { size: s + b.size - end, ..b });
            }
            if observe {
                let base = start.max(s);
                let bytes = end.min(s + b.size).saturating_sub(base);
                if bytes != 0 {
                    observe_memory_lifetime(publication::DIRECT_FREED, obs::U, obs::U, bytes, base);
                }
            }
        }
        // Unmap any virtual mappings of the released physical range.
        let vas: Vec<(u64, u64)> = self
            .vmas
            .values()
            .filter(|v| v.kind == VmaKind::Direct && v.phys < end && start < v.phys + v.size)
            .map(|v| {
                let s = v.start + start.saturating_sub(v.phys);
                let e = v.start + (end.min(v.phys + v.size) - v.phys);
                (s, e)
            })
            .collect();
        for (s, e) in vas {
            self.unmap_range(s, e);
        }
        if phys_carry() {
            drop_parked(start, end);
        }
    }

    pub fn dmem_used(&self) -> u64 {
        self.dmem.values().map(|b| b.size).sum()
    }

    /// Largest free direct-memory block within [start, end).
    pub fn dmem_largest_free(&self, start: u64, end: u64) -> (u64, u64) {
        let end = end.min(DMEM_SIZE);
        let mut best = (0u64, 0u64);
        let mut cursor = start;
        for (&s, b) in self.dmem.iter() {
            if s + b.size <= cursor {
                continue;
            }
            if s > cursor && s.min(end) > cursor {
                let len = s.min(end) - cursor;
                if len > best.1 {
                    best = (cursor, len);
                }
            }
            cursor = cursor.max(s + b.size);
            if cursor >= end {
                break;
            }
        }
        if end > cursor && end - cursor > best.1 {
            best = (cursor, end - cursor);
        }
        best
    }

    /// Allocates runtime-owned guest-visible memory (stub code, HLE data objects).
    pub fn alloc_internal(&mut self, size: u64, prot: u32, name: &str) -> Result<u64, MemError> {
        let size = align_up(size, PAGE);
        let addr = self.find_free(self.internal_cursor, size, PAGE, MODULE_BASE).ok_or(MemError::NoSpace)?;
        self.map(addr, size, VmaKind::Internal, prot, 0, 0, name)?;
        self.internal_cursor = addr + size;
        Ok(addr)
    }
}

/// Simple bump allocator over internal guest memory for small HLE-owned objects.
pub struct GuestArena {
    cur: u64,
    end: u64,
}

pub static ARENA: Mutex<GuestArena> = Mutex::new(GuestArena { cur: 0, end: 0 });

pub fn arena_alloc(size: u64, align: u64) -> u64 {
    let mut a = ARENA.lock();
    let mut p = align_up(a.cur, align.max(8));
    if a.cur == 0 || p + size > a.end {
        let chunk = align_up(size.max(1 << 20), PAGE);
        let base = MEM
            .lock()
            .alloc_internal(chunk, PROT_CPU_READ | PROT_CPU_WRITE, "hle-arena")
            .expect("internal arena exhausted");
        a.cur = base;
        a.end = base + chunk;
        p = align_up(a.cur, align.max(8));
    }
    a.cur = p + size;
    p
}

/// Copies a NUL-terminated string into the guest arena and returns its address.
pub fn arena_cstr(s: &str) -> u64 {
    let p = arena_alloc(s.len() as u64 + 1, 1);
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr(), p as *mut u8, s.len());
        *((p + s.len() as u64) as *mut u8) = 0;
    }
    p
}

#[cfg(test)]
mod mapsites;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn n16bcd_backing_covers_owned_and_direct_with_a_gap_and_reuse_control() {
        let base = MMAP_BASE;
        let mut mem = MemState::for_test();
        let put = |mem: &mut MemState, start, kind| {
            mem.vmas.insert(start, vma_of(start, PAGE, kind, PROT_GPU_READ, 0, 0, "test"));
        };
        put(&mut mem, base, VmaKind::Flexible);
        put(&mut mem, base + PAGE, VmaKind::Direct);
        put(&mut mem, base + 3 * PAGE, VmaKind::Flexible);
        let owned = OwnedAllocation { id: next_backing_lifetime(), base };
        mem.owned.insert(base, owned);
        // The other Flexible mapping has a distinct allocation, even at offset zero.
        mem.owned.insert(base + 3 * PAGE, OwnedAllocation {
            id: next_backing_lifetime(), base: base + 3 * PAGE,
        });
        let direct = next_backing_lifetime();
        mem.dmem.insert(0, DmemBlock::test_image_allocation(PAGE / 2, direct, 0));
        let snapshot = |mem: &MemState, generation| {
            let mut runs = Vec::new();
            mem.visit_resource_backing(base, base + 4 * PAGE, MappingGeneration(generation), |run, _| runs.push(run));
            runs
        };
        let runs = snapshot(&mem, 12);
        assert_eq!(runs.iter().map(|run| run.guest_range()).collect::<Vec<_>>(), [
            GuestRange { base, len: PAGE },
            GuestRange { base: base + PAGE, len: PAGE / 2 },
            GuestRange { base: base + 3 * PAGE, len: PAGE },
        ]);
        assert_eq!(runs[0].storage, Storage::Owned { bytes: runs[0].guest_range(), offset: 0, lifetime: owned.id });
        assert_eq!(runs[1].allocation, direct);
        assert_eq!(runs[1].mapping(), MappingGeneration(12));
        assert!(!runs[0].overlaps(runs[2]).unwrap());
        // Different allocations of Direct and Owned memory share no byte, whichever comes first.
        assert_eq!(runs[0].overlaps(runs[1]), Ok(false));
        assert_eq!(runs[1].overlaps(runs[0]), Ok(false));
        // One allocation id on both kinds contradicts the records and stays refused.
        let same = Backing { allocation: runs[0].allocation, ..runs[1] };
        assert_eq!(runs[0].overlaps(same), Err("resource_alias_unproven"));
        let tail = GuestRange { base: base + PAGE / 2, len: PAGE / 2 };
        mem.split_at(tail.base, crate::sections::SPLIT_PROTECT);
        assert_eq!(mem.cpu_write_views(tail, MappingGeneration(13)).unwrap().1, [(tail, 0)]);
        assert_eq!(mem.cpu_write_backing(tail, MappingGeneration(13)).unwrap().storage, runs[0].clip(tail).unwrap().storage);
        mem.owned.insert(tail.base, OwnedAllocation { id: next_backing_lifetime(), base: tail.base });
        let replaced = mem.cpu_write_backing(tail, MappingGeneration(14)).unwrap();
        assert!(!runs[0].overlaps(replaced).unwrap());
    }

    /// The site lines of `resource_alias_unproven`: the text names the site, the command (graphics, another queue, unknown), the storage
    /// kinds and the range; the cap is per site; the thread's command is the fallback and is restored; and the refusal name is the same
    /// whether or not the line prints.
    #[test]
    fn alias_unproven_lines_name_site_command_storage_and_range() {
        assert_eq!(alias_unproven_text("version.overlaps.one_allocation_two_kinds", Some((48, 17)), "owned+direct", "0x1000+0x10/0x2000+0x10"),
            "NFRAME LIVE alias_unproven site=version.overlaps.one_allocation_two_kinds q48 #17 storage=owned+direct range=0x1000+0x10/0x2000+0x10");
        assert!(alias_unproven_text("s", Some((u32::MAX, 765)), "direct", "r").contains(" gfx #765 "));
        assert!(alias_unproven_text("s", None, "direct", "r").contains(" q? #? "));
        assert_eq!(alias_command_of_key(u64::MAX), None);
        assert_eq!(alias_command_of_key((48 << 40) | 17), Some((48, 17)));
        assert_eq!(alias_command_of_key((0xFFFF << 40) | 5), Some((0xFFFF, 5)));
        let mut lines = Vec::new();
        for _ in 0..12 { assert!(alias_line_open(&mut lines, "a")); }
        assert!(!alias_line_open(&mut lines, "a"), "a site prints 12 lines");
        assert!(alias_line_open(&mut lines, "b"), "another site has its own cap");
        assert_eq!(with_alias_command(Some((7, 9)), || ALIAS_COMMAND.get()), Some((7, 9)));
        assert_eq!(ALIAS_COMMAND.get(), None, "the thread's command is restored");
        let mut built = false;
        assert_eq!(alias_unproven("test.site", Some((1, 2)), || { built = true; "direct+owned".into() }, || "r".into()), "resource_alias_unproven");
        assert!(built, "a line under its cap builds its detail");
        let mut quiet = 0;
        for _ in 0..40 { alias_unproven("test.cap", None, || { quiet += 1; String::new() }, String::new); }
        assert_eq!(quiet, 12, "the detail is built only for the lines that print");
    }

    /// `resource_backing_aliases` splits into a pure walk and the lock and map checks: a mirror of the same backing is an alias, an Owned
    /// run has none, and a run of another map generation is still a retake. (The three `alias_unproven` sites of the walk need a second view
    /// over one block with another lifetime or exposure, or a non-Direct second view, which no mapping the engine makes can give.)
    #[test]
    fn alias_unproven_mem_sites_keep_their_refusals() {
        let base = MMAP_BASE;
        let mut mem = MemState::for_test();
        let (a, b) = (base, base + 4 * PAGE);
        mem.vmas.insert(a, vma_of(a, PAGE, VmaKind::Direct, PROT_GPU_READ, 0, 0, "a"));
        mem.vmas.insert(b, vma_of(b, PAGE, VmaKind::Direct, PROT_GPU_READ, 0, 0, "b"));
        mem.dmem.insert(0, DmemBlock::test_image_allocation(PAGE, next_backing_lifetime(), 0));
        let run = |mem: &MemState, at: u64| mem.cpu_write_backing(GuestRange { base: at, len: PAGE }, MappingGeneration(5)).unwrap();
        let first = run(&mem, a);
        let aliases = backing_aliases_locked(&mem, 5, &[first]).unwrap();
        assert_eq!(aliases.iter().map(|alias| alias.guest_range().base).collect::<Vec<_>>(), [b]);
        // An Owned run has one view and no alias.
        let owned_at = base + 8 * PAGE;
        mem.vmas.insert(owned_at, vma_of(owned_at, PAGE, VmaKind::Flexible, PROT_GPU_READ, 0, 0, "o"));
        mem.owned.insert(owned_at, OwnedAllocation { id: next_backing_lifetime(), base: owned_at });
        let owned = run(&mem, owned_at);
        assert_eq!(backing_aliases_locked(&mem, 5, &[owned]).unwrap(), Vec::new());
        // A run of another map generation is a retake, not an alias refusal.
        assert_eq!(backing_aliases_locked(&mem, 6, &[first]).unwrap_err().0, "cpu_write_mapping_changed");
    }

    /// n20xq item 1: every mapping of the physical bytes of a Direct run is a view, and every run it has there is an alias, whatever its
    /// offset, length, contiguity, lifetime or exposure. The source covers two allocations (two lifetimes and exposures); another view is
    /// shifted by half a page and crosses from the first allocation into the second; a third is the first half page and the second half
    /// page of the first allocation as two mappings far apart. None is refused, each run of a view is its own alias (split at the
    /// allocation edge), and each alias keeps its own lifetime and exposure.
    #[test]
    fn n20xq_every_view_of_the_same_physical_bytes_is_an_alias_whatever_its_offset_or_contiguity() {
        let base = MMAP_BASE;
        let mut mem = MemState::for_test();
        let (first, second) = (next_backing_lifetime(), next_backing_lifetime());
        mem.dmem.insert(0, DmemBlock::test_image_allocation(PAGE, first, 0));
        mem.dmem.insert(PAGE, DmemBlock::test_image_allocation(PAGE, second, 3));
        let (a, b, c1, c2) = (base, base + 8 * PAGE, base + 16 * PAGE, base + 20 * PAGE);
        mem.vmas.insert(a, vma_of(a, 2 * PAGE, VmaKind::Direct, PROT_GPU_READ, 0, 0, "a"));
        mem.vmas.insert(b, vma_of(b, PAGE, VmaKind::Direct, PROT_GPU_READ, PAGE / 2, 0, "b"));
        mem.vmas.insert(c1, vma_of(c1, PAGE / 2, VmaKind::Direct, PROT_GPU_READ, 0, 0, "c1"));
        mem.vmas.insert(c2, vma_of(c2, PAGE / 2, VmaKind::Direct, PROT_GPU_READ, PAGE / 2, 0, "c2"));
        let mut runs = Vec::new();
        mem.visit_resource_backing(a, a + 2 * PAGE, MappingGeneration(5), |run, _| runs.push(run));
        // The source is split at the allocation edge: one run for each lifetime.
        assert_eq!(runs.len(), 2);
        let direct = |run: &Backing| match run.storage { Storage::Direct(run) => run, Storage::Owned { .. } => panic!("direct") };
        let of = |alias: &Backing| { let run = direct(alias); (run.guest, run.backing.physical, run.backing.len, run.backing.lifetime, run.backing.exposure) };
        // The first allocation: the shifted view's first half page, and the two mappings of its halves.
        let aliases = backing_aliases_locked(&mem, 5, &runs[..1]).unwrap();
        assert_eq!(aliases.iter().map(of).collect::<Vec<_>>(), [
            (b, PAGE / 2, PAGE / 2, first, 0),
            (c1, 0, PAGE / 2, first, 0),
            (c2, PAGE / 2, PAGE / 2, first, 0),
        ]);
        // The second allocation: the shifted view's second half page, which carries the second lifetime and exposure.
        let aliases = backing_aliases_locked(&mem, 5, &runs[1..]).unwrap();
        assert_eq!(aliases.iter().map(of).collect::<Vec<_>>(), [(b + PAGE / 2, PAGE, PAGE / 2, second, 3)]);
        // Both runs together are the union, and every alias takes the source's mark and watch.
        let all = backing_aliases_locked(&mem, 5, &runs).unwrap();
        assert_eq!(all.len(), 4);
        assert!(all.iter().all(|alias| alias.mark == runs[0].mark && alias.watch == runs[0].watch));
        // Must change nothing: a run of another map generation is still a retake, and a run with no other view has no alias.
        assert_eq!(backing_aliases_locked(&mem, 6, &runs).unwrap_err().0, "cpu_write_mapping_changed");
        let lone = base + 40 * PAGE;
        mem.vmas.insert(lone, vma_of(lone, PAGE, VmaKind::Direct, PROT_GPU_READ, 4 * PAGE, 0, "lone"));
        mem.dmem.insert(4 * PAGE, DmemBlock::test_image_allocation(PAGE, next_backing_lifetime(), 0));
        let run = mem.cpu_write_backing(GuestRange { base: lone, len: PAGE }, MappingGeneration(5)).unwrap();
        assert_eq!(backing_aliases_locked(&mem, 5, &[run]).unwrap(), Vec::new());
    }

    /// The one contradiction left: a view run outside the physical bytes of the source run it was found for is refused, by name.
    #[test]
    fn n20xq_a_view_run_outside_the_source_bytes_is_the_one_contradiction() {
        let run = |physical: u64, len: u64| BackingRun {
            guest: 0, backing: DirectBacking { physical, len, lifetime: 1, exposure: 0 }, writer_protected: true,
        };
        assert!(inside_physical(run(0x1000, 0x100), run(0x1000, 0x100)));
        assert!(inside_physical(run(0x1000, 0x100), run(0x1040, 0x40)));
        assert!(!inside_physical(run(0x1000, 0x100), run(0x0fc0, 0x80)), "starts before the source");
        assert!(!inside_physical(run(0x1000, 0x100), run(0x1080, 0x100)), "ends after the source");
        assert!(!inside_physical(run(0x1000, 0x100), run(u64::MAX - 1, 8)), "a wrapping end is never inside");
    }

    /// The arena_gap log line names the first byte backing cannot cover and the mapping state behind it; a fully backed range names none.
    #[test]
    fn n18u5_gap_report_names_the_uncovered_mapping() {
        let base = MMAP_BASE;
        let mut mem = MemState::for_test();
        let put = |mem: &mut MemState, start, kind, prot| {
            mem.vmas.insert(start, vma_of(start, PAGE, kind, prot, 0, 0, "test"));
        };
        put(&mut mem, base, VmaKind::Flexible, PROT_GPU_READ);
        mem.owned.insert(base, OwnedAllocation { id: next_backing_lifetime(), base });
        put(&mut mem, base + PAGE, VmaKind::Direct, PROT_GPU_READ);
        mem.dmem.insert(0, DmemBlock::test_image_allocation(PAGE / 2, next_backing_lifetime(), 0));
        put(&mut mem, base + 3 * PAGE, VmaKind::Reserved, 0);
        put(&mut mem, base + 4 * PAGE, VmaKind::Module, PROT_GPU_READ);
        put(&mut mem, base + 5 * PAGE, VmaKind::Flexible, 0);
        // A fully backed range has no gap.
        assert_eq!(mem.first_backing_gap(base, base + PAGE), None);
        assert_eq!(mem.first_backing_gap(base + PAGE, base + PAGE + PAGE / 2), None);
        // A direct mapping over physical memory no allocation holds.
        let (at, why) = mem.first_backing_gap(base, base + 4 * PAGE).unwrap();
        assert_eq!(at, base + PAGE + PAGE / 2);
        assert!(why.contains("no allocation holds"), "{why}");
        // Nothing mapped.
        let (at, why) = mem.first_backing_gap(base + 2 * PAGE, base + 3 * PAGE).unwrap();
        assert_eq!((at, why.as_str()), (base + 2 * PAGE, "no mapping"));
        // Reserved, a non-direct mapping without an identity, and protection none are named for what they are.
        assert!(mem.first_backing_gap(base + 3 * PAGE, base + 4 * PAGE).unwrap().1.contains("reserved"));
        assert!(mem.first_backing_gap(base + 4 * PAGE, base + 5 * PAGE).unwrap().1.contains("no allocation identity"));
        assert!(mem.first_backing_gap(base + 5 * PAGE, base + 6 * PAGE).unwrap().1.contains("no protection"));
    }

    #[test]
    fn diagnostic_copy_agrees_with_reason_on_success_and_refusal() {
        let _mapping_lock = test_state::mem_body();
        let source = [0x52, 0x45, 0x41, 0x44u8];
        let mut diagnostic = [0; 4];
        let mut reason = [0; 4];
        let map = MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
        let addr = source.as_ptr() as u64;

        let checked = copy_checked_reason(addr, &mut reason, map);
        assert!(checked.is_ok(), "{checked:?}");
        assert_eq!(copy_checked_diagnostic(addr, &mut diagnostic, map), checked.ok());
        assert_eq!((diagnostic, reason), (source, source));

        let checked = copy_checked_reason(0, &mut reason, map);
        assert!(matches!(checked.as_ref(), Err(r) if r.cause == CopyRefusalCause::Bounds));
        assert_eq!(copy_checked_diagnostic(0, &mut diagnostic, map), checked.ok());
        assert_eq!((diagnostic, reason), (source, source));
    }

    /// Cached readable runs survive mapping changes that do not touch them.
    #[test]
    fn readable_runs_survive_unrelated_changes() {
        let _mapping_lock = test_state::mem_body();
        let g0 = MAP_GEN.load(std::sync::atomic::Ordering::SeqCst);
        let mut runs = vec![(0x1_0000, 0x2_0000, true), (0x5_0000, 0x6_0000, false)];
        bump_gen(0x2_0000, 0x3_0000, MapOperation::HostWrite); // adjacent to the first run
        bump_gen(0x5_8000, 0x5_9000, MapOperation::HostWrite); // inside the second
        let g1 = MAP_GEN.load(std::sync::atomic::Ordering::SeqCst);
        assert!(revalidate(&mut runs, g0, g1));
        assert_eq!(runs, vec![(0x1_0000, 0x2_0000, true)]);
        assert!(!revalidate(&mut runs, u64::MAX, g1), "a cache never filled");
        for _ in 0..CHANGES_KEEP + 1 {
            bump_gen(0x9_0000, 0x9_1000, MapOperation::HostWrite);
        }
        let g2 = MAP_GEN.load(std::sync::atomic::Ordering::SeqCst);
        assert!(!revalidate(&mut runs, g1, g2), "changes no longer all known");
    }

    /// `dmem_set_type`: blocks split at both ends of the range and the covered parts take the type; a gap of unallocated
    /// physical memory stays unallocated; blocks outside the range and a range holding no block change nothing.
    #[test]
    fn dmem_set_type_splits_blocks_and_leaves_gaps() {
        let mut st = MemState::for_test();
        st.dmem.insert(0, DmemBlock { size: 0x8000, mtype: 3, ..Default::default() });
        st.dmem.insert(0x10000, DmemBlock { size: 0x8000, mtype: 2, ..Default::default() });
        let blocks = |st: &MemState| st.dmem.iter().map(|(s, b)| (*s, b.size, b.mtype)).collect::<Vec<_>>();
        st.dmem_set_type(0x4000, 0x14000, 9);
        assert_eq!(blocks(&st), vec![(0, 0x4000, 3), (0x4000, 0x4000, 9), (0x10000, 0x4000, 9), (0x14000, 0x4000, 2)]);
        // A range wholly inside the gap, and one past every block: nothing.
        let before = blocks(&st);
        st.dmem_set_type(0x8000, 0x10000, 5);
        st.dmem_set_type(0x20000, 0x30000, 5);
        assert_eq!(blocks(&st), before);
        // A range inside one block: three pieces; a range equal to a block: no split.
        st.dmem_set_type(0x1000, 0x2000, 7);
        assert_eq!(blocks(&st)[..4], [(0, 0x1000, 3), (0x1000, 0x1000, 7), (0x2000, 0x2000, 3), (0x4000, 0x4000, 9)]);
        st.dmem_set_type(0x14000, 0x18000, 1);
        assert_eq!(*blocks(&st).last().unwrap(), (0x14000, 0x4000, 1));
    }

    /// fixlive5d: whether a CPU writer was ever exposed to a direct allocation follows the CPU-write maps, the aliases and the protects
    /// (`expose_image_writer`); `backings_current` answers each backing of one call on its own, a new lifetime or a different exposure is not current.
    #[test]
    fn writer_exposure_follows_cpu_write_maps_aliases_and_protects() {
        let mut st = MemState::for_test();
        st.dmem.insert(0, DmemBlock::test_image_allocation(0x4000, 11, 0));
        st.dmem.insert(0x4000, DmemBlock::test_image_allocation(0x4000, 12, 0));
        let backing = |st: &MemState, a: u64, b: u64| {
            let (lifetime, exposure, _) = st.direct_lifetime(a, b - a).expect("allocated");
            DirectBacking { physical: a, len: b - a, lifetime, exposure }
        };
        let (a, b) = (backing(&st, 0, 0x4000), backing(&st, 0x4000, 0x8000));
        // No CPU writer exposed: both are current.
        assert_eq!(st.backings_current(&[a, b]), vec![true, true]);
        // A new map of the allocation that is not CPU writable and not an alias leaves the writer fact proven but moves the exposure count: the backing
        // taken before is no longer current (judged again, the safe side), one taken after is.
        st.expose_image_writer(0, 0x4000, false);
        assert_eq!(st.direct_lifetime(0, 0x4000).map(|l| l.2), Some(true), "no CPU writer: still protected");
        assert_eq!(st.backings_current(&[a, b]), vec![false, true]);
        let a = backing(&st, 0, 0x4000);
        assert_eq!(st.backings_current(&[a]), vec![true]);
        // A CPU-writable map (or an alias) of the first allocation exposes a writer: it is no longer current, the second is, in the same call.
        st.expose_image_writer(0, 0x4000, true);
        assert_eq!(st.direct_lifetime(0, 0x4000).map(|l| l.2), Some(false));
        assert_eq!(st.backings_current(&[a, b]), vec![false, true]);
        // A backing taken after the exposure is judged with the writer in it: never current again, and the other allocation is untouched.
        let again = backing(&st, 0, 0x4000);
        assert_eq!(st.backings_current(&[again, b]), vec![false, true]);
        // A range over both allocations is not one lifetime: not current. Memory that is not allocated has no answer: not current.
        let both = DirectBacking { physical: 0, len: 0x8000, lifetime: 11, exposure: 0 };
        let gap = DirectBacking { physical: 0x10000, len: 0x1000, lifetime: 1, exposure: 0 };
        assert_eq!(st.backings_current(&[both, gap]), vec![false, false]);
        // The empty list asks nothing.
        assert!(st.backings_current(&[]).is_empty());
    }

    #[test]
    fn gpu_only_host_mapping_and_alias_expose_only_their_physical_spans() {
        for prot in [PROT_GPU_READ, PROT_GPU_WRITE, PROT_CPU_WRITE, PROT_CPU_READ] {
            let mut st = MemState::for_test();
            st.dmem.insert(0, DmemBlock::test_image_allocation(0xc000, 1, 0));
            let whole = DirectBacking { physical: 0, len: 0xc000, lifetime: 1, exposure: 0 };
            assert!(st.backings_current(&[whole])[0]);
            assert_eq!(host_cpu_writable(prot), matches!(win_prot(prot), PAGE_READWRITE | PAGE_EXECUTE_READWRITE));
            st.expose_image_mapping(0x4000, 0x8000, prot, false);
            assert_eq!(st.direct_lifetime(0x4000, 0x4000), Some((1, 1, prot == PROT_CPU_READ)));
            assert_eq!(st.backing_protected_parts(whole), [(0, 0x4000), (0x8000, 0xc000)]);
        }

        let mut st = MemState::for_test();
        st.dmem.insert(0, DmemBlock::test_image_allocation(0xc000, 1, 0));
        st.vmas.insert(GUEST_BASE, vma_of(GUEST_BASE, 0x4000, VmaKind::Direct, PROT_CPU_READ, 0x4000, 0, "test alias"));
        st.expose_image_mapping(0, 0x8000, PROT_CPU_READ, true);
        assert_eq!(st.direct_lifetime(0, 0x4000), Some((1, 1, true)));
        assert_eq!(st.direct_lifetime(0x4000, 0x4000), Some((1, 1, false)));
        assert_eq!(st.direct_lifetime(0x8000, 0x4000), Some((1, 0, true)));
    }

    /// `dmem_type_run`: touching blocks of one type are one run, a different type or a gap ends it, an unallocated address has none;
    /// `dmem_type_at` and `direct_map_type` agree (a type given wins, -1 gives the allocation's, a gap gives 0); `dmem_set_type`
    /// sets the type of every direct mapping of the range and no other.
    #[test]
    fn dmem_type_run_and_map_type() {
        let mut st = MemState::for_test();
        st.dmem.insert(0, DmemBlock { size: 0x4000, mtype: 3, ..Default::default() });
        st.dmem.insert(0x4000, DmemBlock { size: 0x4000, mtype: 3, ..Default::default() });
        st.dmem.insert(0x8000, DmemBlock { size: 0x4000, mtype: 5, ..Default::default() });
        st.dmem.insert(0x10000, DmemBlock { size: 0x4000, mtype: 5, ..Default::default() });
        assert_eq!(st.dmem_type_run(0x5000), Some((3, 0, 0x8000)));
        assert_eq!(st.dmem_type_run(0), Some((3, 0, 0x8000)));
        assert_eq!(st.dmem_type_run(0x8000), Some((5, 0x8000, 0xC000)));
        assert_eq!(st.dmem_type_run(0xC000), None, "the gap");
        assert_eq!(st.dmem_type_run(0x10000), Some((5, 0x10000, 0x14000)), "a gap ends a run");
        assert_eq!(st.dmem_type_run(0x14000), None);
        assert_eq!((st.dmem_type_at(0x9000), st.dmem_type_at(0xC000)), (Some(5), None));
        assert_eq!((st.direct_map_type(0x9000, -1), st.direct_map_type(0xC000, -1), st.direct_map_type(0x9000, 7), st.direct_map_type(0xC000, 0)), (5, 0, 7, 0));
        st.vmas.insert(0x1000_0000, vma_of(0x1000_0000, 0x8000, VmaKind::Direct, 3, 0x4000, 3, "a"));
        st.vmas.insert(0x2000_0000, vma_of(0x2000_0000, 0x4000, VmaKind::Direct, 3, 0x10000, 5, "b"));
        st.vmas.insert(0x3000_0000, vma_of(0x3000_0000, 0x4000, VmaKind::Flexible, 3, 0, 7, "f"));
        st.dmem_set_type(0x8000, 0xC000, 9);
        let t = |st: &MemState, k: u64| st.vmas[&k].mtype;
        assert_eq!((t(&st, 0x1000_0000), t(&st, 0x2000_0000), t(&st, 0x3000_0000)), (3, 5, 7), "a mapping starting before the range keeps the type at its start; others are untouched");
        st.dmem_set_type(0x4000, 0x8000, 4);
        assert_eq!(t(&st, 0x1000_0000), 4, "the mapping starting in the range follows the allocation");
    }

    /// `unmapped_runs_in`: gaps between mappings, a Reserved and a protection-less mapping count as unmapped, the range's own edges cut the
    /// runs, adjacent mappings leave no run, and an empty or reversed range has none.
    #[test]
    fn unmapped_runs_are_the_gaps_a_reserved_and_a_protectionless_mapping_and_the_edges() {
        let mut t: BTreeMap<u64, Vma> = BTreeMap::new();
        let mut put = |start: u64, size: u64, kind: VmaKind, prot: u32| {
            t.insert(start, vma_of(start, size, kind, prot, 0, 0, "t"));
        };
        put(0x1_0000, 0x1_0000, VmaKind::Flexible, 3); // 1_0000..2_0000 mapped
        put(0x2_0000, 0x1_0000, VmaKind::Direct, 1); // adjacent: no run between
        put(0x4_0000, 0x1_0000, VmaKind::Reserved, 3); // reserved: unmapped
        put(0x5_0000, 0x1_0000, VmaKind::Flexible, 0); // no protection: unmapped
        put(0x7_0000, 0x1_0000, VmaKind::Flexible, 3);
        assert_eq!(unmapped_runs_in(&t, 0, 0x9_0000), vec![(0, 0x1_0000), (0x3_0000, 0x7_0000), (0x8_0000, 0x9_0000)]);
        // cut to the range, from inside a mapping and ending inside one
        assert_eq!(unmapped_runs_in(&t, 0x1_8000, 0x7_8000), vec![(0x3_0000, 0x7_0000)]);
        assert_eq!(unmapped_runs_in(&t, 0x2_8000, 0x3_8000), vec![(0x3_0000, 0x3_8000)]);
        // wholly mapped, wholly unmapped, empty, reversed
        assert!(unmapped_runs_in(&t, 0x1_0000, 0x3_0000).is_empty());
        assert_eq!(unmapped_runs_in(&t, 0x4_1000, 0x4_2000), vec![(0x4_1000, 0x4_2000)]);
        assert!(unmapped_runs_in(&t, 0x1_0000, 0x1_0000).is_empty() && unmapped_runs_in(&t, 0x2_0000, 0x1_0000).is_empty());
        assert_eq!(unmapped_runs_in(&BTreeMap::new(), 0x1000, 0x3000), vec![(0x1000, 0x3000)]);
        // must change nothing: a range wholly inside one mapping has no run
        assert!(unmapped_runs_in(&t, 0x1_2000, 0x1_4000).is_empty());
    }

    fn vma_of(start: u64, size: u64, kind: VmaKind, prot: u32, phys: u64, mtype: i32, name: &str) -> Vma {
        Vma { start, size, kind, prot, phys, mtype, name: name.into(), slots: 0, off: 0, born: 0 }
    }

    /// `map_snapshot_in`: every kind and the GPU-only protection are kept whole, neighbours that agree merge (Direct only when
    /// physically contiguous), gaps stay gaps, and the flags name a file map, the host's hole and protection bits outside the five.
    #[test]
    fn map_snapshot_keeps_kind_prot_and_merges_neighbours() {
        let mut t: BTreeMap<u64, Vma> = BTreeMap::new();
        let mut put = |v: Vma| {
            t.insert(v.start, v);
        };
        let rw = PROT_CPU_READ | PROT_CPU_WRITE;
        let gpu = PROT_GPU_READ | PROT_GPU_WRITE;
        // Direct, physically contiguous, same protection: one record. A third piece with a gap in physical memory: its own.
        put(vma_of(0x10_0000_0000, 0x40000, VmaKind::Direct, rw | gpu, 0x1000_0000, 3, "d"));
        put(vma_of(0x10_0004_0000, 0x40000, VmaKind::Direct, rw | gpu, 0x1004_0000, 3, "d"));
        put(vma_of(0x10_0008_0000, 0x40000, VmaKind::Direct, rw | gpu, 0x2000_0000, 3, "d"));
        // Flexible, GPU only (no CPU bit), a gap before it.
        put(vma_of(0x10_0010_0000, 0x10000, VmaKind::Flexible, gpu, 0, 0, "f"));
        // A reserved range, a module (CPU read and exec), an internal map, a file map.
        put(vma_of(0x20_0000_0000, 0x10_0000_0000, VmaKind::Reserved, 0, 0, 0, "virtual textures"));
        put(vma_of(0x8_0000_0000, 0x20000, VmaKind::Module, PROT_CPU_READ | PROT_CPU_EXEC, 0, 0, "eboot"));
        put(vma_of(0x4_0000_0000, 0x10000, VmaKind::Internal, rw, 0, 0, "arena"));
        put(vma_of(0x30_0000_0000, 0x4000, VmaKind::Flexible, rw, 0, 0, "mmap-file"));
        put(vma_of(0x30_0000_4000, 0x4000, VmaKind::Flexible, rw, 0, 0, "other"));
        put(vma_of(0x40_0000_0000, 0x4000, VmaKind::Reserved, 0, 0, 0, HOST_HOLE_NAME));
        put(vma_of(0x40_0000_4000, 0x4000, VmaKind::Flexible, rw | 0x100, 0, 0, "odd"));
        let recs = map_snapshot_in(&t);
        let starts: Vec<u64> = recs.iter().map(|r| r.start).collect();
        assert_eq!(starts, vec![0x4_0000_0000, 0x8_0000_0000, 0x10_0000_0000, 0x10_0008_0000, 0x10_0010_0000, 0x20_0000_0000, 0x30_0000_0000, 0x30_0000_4000, 0x40_0000_0000, 0x40_0000_4000]);
        assert!(recs.windows(2).all(|w| w[0].end() <= w[1].start), "sorted and disjoint");
        let at = |a: u64| *recs.iter().find(|r| r.start == a).unwrap();
        assert_eq!((at(0x10_0000_0000).size, at(0x10_0000_0000).kind, at(0x10_0000_0000).prot, at(0x10_0000_0000).phys, at(0x10_0000_0000).mtype), (0x80000, 1, rw | gpu, 0x1000_0000, 3));
        assert_eq!(at(0x10_0008_0000).phys, 0x2000_0000, "a physical gap keeps Direct pieces apart");
        assert_eq!((at(0x10_0010_0000).kind, at(0x10_0010_0000).prot), (2, gpu), "GPU only, kept as the title passed it");
        assert_eq!((at(0x20_0000_0000).kind, at(0x20_0000_0000).size), (0, 0x10_0000_0000), "reserved ranges are in the table");
        assert_eq!((at(0x8_0000_0000).kind, at(0x4_0000_0000).kind), (3, 4));
        assert_eq!(at(0x30_0000_0000).flags, MAP_FLAG_FILE);
        assert_eq!(at(0x30_0000_4000).flags, 0, "a neighbour of another name is its own record");
        assert_eq!(at(0x40_0000_0000).flags, MAP_FLAG_HOST_HOLE);
        assert_eq!((at(0x40_0000_4000).flags, at(0x40_0000_4000).prot), (MAP_FLAG_EXTRA_PROT, rw | 0x100), "the whole word is kept");
        // Flexible neighbours that agree merge.
        let mut t2: BTreeMap<u64, Vma> = BTreeMap::new();
        for k in 0..3u64 {
            t2.insert(0x50_0000_0000 + k * 0x4000, vma_of(0x50_0000_0000 + k * 0x4000, 0x4000, VmaKind::Flexible, rw, 0, 0, "f"));
        }
        assert_eq!(map_snapshot_in(&t2).len(), 1);
        assert!(map_snapshot_in(&BTreeMap::new()).is_empty());
        for k in [VmaKind::Reserved, VmaKind::Direct, VmaKind::Flexible, VmaKind::Module, VmaKind::Internal] {
            assert_eq!(VmaKind::from_code(k.code()), Some(k));
        }
        assert_eq!(VmaKind::from_code(5), None);
    }

    /// `changes_since_in`: known (nothing, some) and the ring that no longer reaches back.
    #[test]
    fn changes_since_knows_what_the_log_holds() {
        use std::collections::VecDeque;
        let log: VecDeque<_> = (11..=14u64).map(|generation| MapChange {
            generation, start: generation * 0x1000, end: generation * 0x1000 + 0x1000,
            operation: Some(MapOperation::Unmap),
        }).collect();
        let ranges = |now, from| changes_since_in(&log, now, from, CHANGES_KEEP, MapChange::range);
        assert_eq!(ranges(14, 14), Some(vec![]), "nothing changed");
        assert_eq!(ranges(14, 12), Some(vec![(13, 0xd000, 0xe000), (14, 0xe000, 0xf000)]));
        assert_eq!(ranges(14, 10), Some(log.iter().copied().map(MapChange::range).collect()), "the oldest kept entry is the next generation");
        assert_eq!(changes_since_in(&log, 14, 12, CHANGES_KEEP, |entry| entry), Some(log.iter().skip(2).copied().collect()));
        assert_eq!(ranges(14, 9), None, "the ring no longer reaches back");
        assert_eq!(changes_since_in(&VecDeque::new(), 5, 3, CHANGES_KEEP, MapChange::range), None, "an empty log after changes");
        assert_eq!(ranges(14, 15), None, "a generation from the future");
    }

    #[test]
    fn sparse_poll_history_keeps_exact_changes_across_ring_wrap() {
        use std::collections::VecDeque;
        let mut log = VecDeque::with_capacity(SPARSE_CHANGES_KEEP);
        let now = SPARSE_CHANGES_KEEP as u64 + 17;
        for generation in 1..=now {
            let operation = match generation % 3 {
                0 => MapOperation::Unmap,
                1 => MapOperation::Map { kind: VmaKind::Direct, prot: PROT_GPU_READ, physical: Some(0x20000) },
                _ => MapOperation::Map { kind: VmaKind::Direct, prot: PROT_GPU_READ, physical: Some(0x40000) },
            };
            if log.len() == SPARSE_CHANGES_KEEP {
                log.pop_front();
            }
            log.push_back(MapChange { generation, start: 0x10000, end: 0x20000, operation: Some(operation) });
        }
        let burst = CHANGES_KEEP + 1;
        assert_eq!(changes_since_in(&log, now, now - burst as u64, SPARSE_CHANGES_KEEP, MapChange::range).unwrap().len(), burst);
        let first = now - SPARSE_CHANGES_KEEP as u64;
        let long = changes_since_in(&log, now, first, SPARSE_CHANGES_KEEP, |entry| entry).unwrap();
        let ranges = changes_since_in(&log, now, first, SPARSE_CHANGES_KEEP, MapChange::range).unwrap();
        assert_eq!(long, log.iter().copied().collect::<Vec<_>>());
        assert_eq!(ranges, long.iter().copied().map(MapChange::range).collect::<Vec<_>>());
        assert_eq!(changes_since_in(&log, now, first - 1, SPARSE_CHANGES_KEEP, MapChange::range), None);
        let short_first = now - CHANGES_KEEP as u64 + 1;
        assert_eq!(oldest_short_change(&log).unwrap().generation, short_first);
        assert_eq!(changes_since_in(&log, now, short_first - 1, CHANGES_KEEP, MapChange::range).unwrap().len(), CHANGES_KEEP);
        assert_eq!(changes_since_in(&log, now, short_first - 2, CHANGES_KEEP, MapChange::range), None);
        assert_eq!(changes_since_in(&log, now + 1, now - 1, CHANGES_KEEP, MapChange::range), None);
        assert_eq!(changes_since_in(&log, now - 1, now - 2, CHANGES_KEEP, MapChange::range), None);
        let middle = log.len() - 2;
        log[middle].generation -= 1;
        assert_eq!(changes_since_in(&log, now, now - 3, CHANGES_KEEP, MapChange::range), None);
        assert_eq!(changes_since_in(&log, now, now, CHANGES_KEEP, MapChange::range), Some(Vec::new()));
    }

    /// `vma_bounds` answers as the mapping table does, and a mapping change
    /// empties its per-thread cache.
    #[test]
    fn vma_bounds_follows_the_table() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::vma_bounds_follows_the_table")) {
            return;
        }
        let (a, n) = (0x7F12_0000_0000u64, 0x30_0000u64);
        let vma = |start: u64, size: u64, kind: VmaKind| Vma { start, size, kind, prot: 3, phys: 0, mtype: 0, name: "test".into(), slots: 0, off: 0, born: 0 };
        {
            let mut st = MEM.lock();
            st.vmas.insert(a, vma(a, n, VmaKind::Flexible));
            st.vmas.insert(a + n, vma(a + n, 0x1_0000, VmaKind::Reserved));
            bump_gen(a, a + n + 0x1_0000, MapOperation::HostWrite);
        }
        assert_eq!(vma_bounds(a + 0x123), Some((a, a + n)));
        assert_eq!(vma_bounds(a + n - 1), Some((a, a + n)), "cached");
        assert_eq!(vma_bounds(a + n), None, "a reservation");
        assert_eq!(vma_bounds(a + n + 0x1_0000), None, "a gap");
        // The mapping split in two: the cached bounds go with the change.
        {
            let mut st = MEM.lock();
            st.vmas.insert(a, vma(a, 0x10_0000, VmaKind::Flexible));
            st.vmas.insert(a + 0x10_0000, vma(a + 0x10_0000, n - 0x10_0000, VmaKind::Flexible));
            bump_gen(a, a + n, MapOperation::HostWrite);
        }
        assert_eq!(vma_bounds(a + 0x123), Some((a, a + 0x10_0000)));
        assert_eq!(vma_bounds(a + 0x20_0000), Some((a + 0x10_0000, a + n)));
        {
            let mut st = MEM.lock();
            st.vmas.remove(&a);
            st.vmas.remove(&(a + 0x10_0000));
            st.vmas.remove(&(a + n));
            bump_gen(a, a + n + 0x1_0000, MapOperation::HostWrite);
        }
        assert_eq!(vma_bounds(a + 0x123), None, "unmapped");
    }

    /// The tool's take (`save_take_in`) and another caller's take (`take_written_query`) on a private write-watched
    /// range: the other caller receives the same pages with or without a tool take between its takes, and with no tool
    /// armed nothing is owed or noted.
    #[test]
    fn a_tool_take_leaves_the_other_callers_their_pages() {
        use std::sync::atomic::Ordering::SeqCst;
        let _one = SAVE_STATE_TEST.lock();
        let base = 0x6300_0000_0000u64;
        let size = 1u64 << 20;
        let p = unsafe { VirtualAlloc(base as _, size as usize, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) };
        assert!(!p.is_null(), "private write-watched memory: error {}", last_error());
        let w = |off: u64| unsafe { std::ptr::write_volatile((base + off) as *mut u32, 1) };
        let pieces = [(base, base + size)];
        WW_DEBT.lock().clear();
        WW_DEBT_N.store(0, SeqCst);
        WW_NOTES.lock().clear();
        let want = vec![base + 0x1000, base + 0x5000];
        // Control: no tool. The take finds the writes, and nothing is owed or noted.
        w(0x1000);
        w(0x5000);
        let mut a = Vec::new();
        take_written_query(base, base + size, &mut a, 7).unwrap();
        assert_eq!(a, want);
        assert_eq!(WW_DEBT_N.load(SeqCst), 0);
        assert!(WW_NOTES.lock().is_empty(), "nothing is noted while no tool is armed");
        // The same writes with a tool take before the other caller's: it still receives them, once.
        w(0x1000);
        w(0x5000);
        let mut t = Vec::new();
        assert!(save_take_in(&pieces, &mut t));
        assert_eq!(t, want, "the tool's take finds them and resets the marks");
        assert_eq!(WW_DEBT_N.load(SeqCst), 2);
        assert_eq!(written_since_take(base + 0x1000), Some(true), "a query that resets nothing sees the debt");
        assert_eq!(written_since_take(base + 0x2000), Some(false));
        let mut r = Vec::new();
        debt_report(base, base + size, &mut r, 0);
        assert_eq!(r, want);
        assert_eq!(WW_DEBT_N.load(SeqCst), 2, "a query leaves the debt");
        w(0x5000); // written again after the tool's take: found by the system and owed: received once
        let mut b = Vec::new();
        take_written_query(base, base + size, &mut b, 7).unwrap();
        assert_eq!(b, want);
        assert_eq!(WW_DEBT_N.load(SeqCst), 0, "paid");
        let mut c = Vec::new();
        take_written_query(base, base + size, &mut c, 7).unwrap();
        assert!(c.is_empty(), "taken once: {c:x?}");
        // A debt outside the other caller's range stays owed.
        w(0x9000);
        let mut t2 = Vec::new();
        assert!(save_take_in(&pieces, &mut t2));
        let mut d = Vec::new();
        take_written_query(base, base + 0x8000, &mut d, 7).unwrap();
        assert!(d.is_empty());
        assert_eq!(WW_DEBT_N.load(SeqCst), 1);
        take_written_query(base + 0x8000, base + size, &mut d, 7).unwrap();
        assert_eq!(d, vec![base + 0x9000]);
        // A tool armed: the pages another caller's take resets reach the tool's next take, which finds the writes since.
        save_ww_arm(true);
        w(0xA000);
        let mut e = Vec::new();
        take_written_query(base, base + size, &mut e, 7).unwrap();
        assert_eq!(e, vec![base + 0xA000]);
        w(0xB000);
        let mut t3 = Vec::new();
        assert!(save_take_in(&pieces, &mut t3));
        assert_eq!(t3, vec![base + 0xA000, base + 0xB000], "the noted page and the one the tool's own query found");
        assert_eq!(WW_DEBT_N.load(SeqCst), 1, "only the tool's own page is owed");
        // Another caller's resetting query that failed while armed fails the tool's next take (its interval is unknown).
        save_gate().failed();
        assert!(!save_take_in(&pieces, &mut Vec::new()), "a failed reset of another caller fails the tool's take");
        assert!(save_take_in(&pieces, &mut Vec::new()), "once");
        save_ww_arm(false);
        assert!(WW_NOTES.lock().is_empty());
        let mut f = Vec::new();
        take_written_query(base, base + size, &mut f, 7).unwrap();
        assert_eq!(f, vec![base + 0xB000]);
        // The arm that starts a hold keeps the pages other callers' takes reset since the tool's last take (`save_ww_arm_noted`), and says
        // when a query of another caller was lost meanwhile; with no `kept` it drops them as `save_ww_arm` always did.
        save_ww_arm(true);
        w(0xC000);
        take_written_query(base, base + size, &mut Vec::new(), 7).unwrap();
        let mut kept = Vec::new();
        assert!(save_ww_arm_noted(true, Some(&mut kept)));
        assert_eq!(kept, vec![base + 0xC000]);
        assert!(WW_NOTES.lock().is_empty(), "the notes moved out");
        w(0xD000);
        take_written_query(base, base + size, &mut Vec::new(), 7).unwrap();
        save_gate().failed();
        let mut lost = Vec::new();
        assert!(!save_ww_arm_noted(true, Some(&mut lost)), "a lost query is said");
        assert_eq!(lost, vec![base + 0xD000]);
        assert!(save_ww_arm_noted(true, None), "said once");
        save_ww_arm(false);
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) };
    }
}
