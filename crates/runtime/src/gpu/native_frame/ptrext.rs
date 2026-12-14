//! The bound length of a pointer whose extent no proof gives (an unproven global or `s_load` base, an unchecked V#).
//!
//! RULE (G391, best evidence; no AMD document states the reach of an unbounded pointer): the console GPU's page tables are built
//! from the game's own map calls, and an access outside a GPU-visible mapping faults, so the bytes such a pointer can legally reach
//! are the contiguous run of GPU-visible mappings in the game's own map table that holds its base. A read needs `PROT_GPU_READ`, a
//! write `PROT_GPU_WRITE`; a CPU-only, reserved or unmapped neighbour ends the run. The run is then cut:
//! - at the engine's next newer image (`ImageStore::guest_cut`): a range never covers an image the store holds newer;
//! - at the end of the arena's device run behind the base (`Arena::locate`): a lane past it is named by the shader (`arena_gap`);
//! - at what the DEVICE reports for a storage binding, `VkPhysicalDeviceLimits::maxStorageBufferRange` (Vulkan spec: "the maximum
//!   value that can be specified in the range member of any VkDescriptorBufferInfo structures passed to a call to
//!   vkUpdateDescriptorSets for descriptors of type VK_DESCRIPTOR_TYPE_STORAGE_BUFFER"), named `global_extent_over_device_limit`; a
//!   range read by address has the VkBuffer behind it as its limit, which is the arena run above;
//! - at `u32::MAX` rounded down to a dword (the translated shader's offset and length are 32-bit), named `global_extent_over_4g`.
//!
//! The translated shader already compares every lane with the bound length and names a lane past it (`rdna::translate::mem`,
//! `CODE_GLOBAL_OUT_OF_EXTENT`, `CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT`), so no cut drops an access silently.
//!
//! A base in a gap (or in a mapping without the needed GPU bit) is `global_base_unmapped`; a save or host with no map table is
//! `global_extent_no_map_table`. Both are named refusals: never a guessed length.
//!
//! Cost: one sorted search of the map table (a per-thread copy rebuilt only when `MAP_GEN` changes, live; the frame's saved table,
//! replay) plus a walk over the joined neighbours, one `guest_cut` sorted search and one `Arena::locate` (a binary search over
//! locate only when the arena run is shorter than the map run). Per unbounded resource of a draw or dispatch; no GPU work.

use super::compute::GuestRange;
use super::issue::seam::{Arena, ImageStore};
use crate::mem::MapRec;
use std::sync::atomic::{AtomicU64, Ordering};

pub mod name {
    /// The pointer's base lies in no GPU-visible mapping with the access's bit.
    pub const GLOBAL_BASE_UNMAPPED: &str = "global_base_unmapped";
    /// The arena or host has no map table to bound the pointer by.
    pub const GLOBAL_EXTENT_NO_MAP_TABLE: &str = "global_extent_no_map_table";
    /// The save names a map table for the frame that cannot be read.
    pub const GLOBAL_EXTENT_MAP_TABLE_UNREADABLE: &str = "global_extent_map_table_unreadable";
    /// The run was cut at the device's storage-range limit.
    pub const GLOBAL_EXTENT_OVER_DEVICE_LIMIT: &str = "global_extent_over_device_limit";
    /// The run was cut at the shader's 32-bit length.
    pub const GLOBAL_EXTENT_OVER_4G: &str = "global_extent_over_4g";
    /// The run was cut where the arena's device run ends.
    pub const ARENA_GAP: &str = super::super::issue::seam::hole::ARENA_GAP;
    /// The run was cut at the base of an image the store holds newer.
    pub const GLOBAL_EXTENT_IMAGE_CUT: &str = "global_extent_image_cut";
    /// The census row: a buffer bound by its map extent.
    pub const BUFFER_UNBOUNDED_MAP_EXTENT: &str = "buffer_unbounded_map_extent";
}

/// The largest dword-aligned length a 32-bit shader offset can bound.
pub const SHADER_LEN_MAX: u64 = (u32::MAX as u64) & !3;

/// The length of the contiguous run of GPU-visible mappings in `recs` (sorted by start, disjoint, `MapRec` as the kernel table holds it)
/// from `base` to its end. Reads need `PROT_GPU_READ`, writes `PROT_GPU_WRITE`; a reserved mapping, one without the bit or a gap ends
/// the run. `global_base_unmapped` when the mapping holding `base` does not qualify (or there is none).
pub fn map_run_extent(recs: &[MapRec], base: u64, write: bool) -> Result<u64, &'static str> {
    let need = if write { crate::mem::PROT_GPU_WRITE } else { crate::mem::PROT_GPU_READ };
    let reserved = crate::mem::VmaKind::Reserved.code();
    let ok = |r: &MapRec| r.prot & need != 0 && r.kind != reserved && r.size != 0;
    let i = recs.partition_point(|r| r.start <= base).checked_sub(1).ok_or(name::GLOBAL_BASE_UNMAPPED)?;
    let first = &recs[i];
    if base >= first.end() || !ok(first) {
        return Err(name::GLOBAL_BASE_UNMAPPED);
    }
    let mut end = first.end();
    for r in &recs[i + 1..] {
        if r.start != end || !ok(r) {
            break;
        }
        end = r.end();
    }
    Ok(end - base)
}

thread_local! {
    /// The live map table as of `MAP_GEN` (the generation, the sorted runs): rebuilt on the first lookup after the table changed.
    static LIVE_MAPS: std::cell::RefCell<(u64, std::sync::Arc<Vec<MapRec>>)> = std::cell::RefCell::new((u64::MAX, std::sync::Arc::new(Vec::new())));
}

/// [`map_run_extent`] over the live kernel table (`mem::map_snapshot`, one pass under the table's lock, taken again only when
/// `MAP_GEN` moved since this thread's last lookup).
pub fn live_map_extent(base: u64, write: bool) -> Result<u64, &'static str> {
    let (_, recs) = live_map_snapshot();
    map_run_extent(&recs, base, write)
}

pub(super) fn live_map_snapshot() -> (u64, std::sync::Arc<Vec<MapRec>>) {
    let generation = crate::mem::MAP_GEN.load(Ordering::Acquire);
    LIVE_MAPS.with(|c| {
        let mut c = c.borrow_mut();
        if c.0 != generation {
            let (g, recs) = crate::mem::map_snapshot();
            *c = (g, std::sync::Arc::new(recs));
        }
        (c.0, c.1.clone())
    })
}

/// What a pointer is bound as: its length (whole dwords) and the cut that ended it below the map run, if one did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PointerBind {
    pub len: u64,
    pub cut: Option<&'static str>,
}

/// Apply J's decision to the exact failed lookup before rebuilding the
/// binding. A finished effect does not validate the old address or extent.
pub(super) fn pending_pointer(
    arena: &dyn Arena,
    reader: super::resource::Operation,
    request: GuestRange,
    blocked: super::submit::pending::ReadRefusal,
) -> Result<super::resource::Dependency, &'static str> {
    use super::resource::{Access, Dependency};
    use super::issue::seam::Use;
    let access = Access::Gpu { op: reader, usage: Use::Read };
    arena.queue_order()?.pending_word(access, request, blocked)
        .map(|dependency| if dependency == Dependency::Ready { Dependency::Retry } else { dependency })
        .map_err(|stop| stop.0)
}

/// The dispatch is retried from its original pointer after J orders the
/// exact failed lookup. Do not reuse the previous extent or placement.
pub(in crate::gpu::native_frame) fn retry_dispatch_pointer_extent(
    arena: &dyn Arena, images: &dyn ImageStore, reader: super::resource::Operation,
    base: u64, write: bool, blocked_range: GuestRange, blocked: super::submit::pending::ReadRefusal,
) -> Result<PointerBind, &'static str> {
    use super::resource::Dependency;
    use super::submit::pending::GPU_READ_OF_PENDING_CP_EFFECT;
    if blocked_range.base != base || pending_pointer(arena, reader, blocked_range, blocked)? != Dependency::Retry {
        return Err(GPU_READ_OF_PENDING_CP_EFFECT);
    }
    dispatch_pointer_extent(arena, images, base, write)
}

/// The bytes an unproven pointer at `base` is bound as (see the module text). `device_cap`: the device's storage-range limit when the
/// range is bound as a storage descriptor, None when it is read by address (the VkBuffer behind it, the arena run, is the limit).
#[track_caller]
pub fn pointer_extent(arena: &dyn Arena, images: &dyn ImageStore, base: u64, write: bool, device_cap: Option<u64>) -> Result<PointerBind, &'static str> {
    pointer_extent_with(arena, images, base, write, device_cap, |_| {})
}

/// A dispatch keeps the queue's exact pending-effect receipt for J. Other
/// extent users only query the backing and cannot replace that receipt.
#[track_caller]
pub(super) fn dispatch_pointer_extent(arena: &dyn Arena, images: &dyn ImageStore, base: u64, write: bool) -> Result<PointerBind, &'static str> {
    pointer_extent_with(arena, images, base, write, None, |range| {
        let _ = arena.locate_dispatch_buffer(range);
    })
}

#[track_caller]
fn pointer_extent_with(
    arena: &dyn Arena, images: &dyn ImageStore, base: u64, write: bool,
    device_cap: Option<u64>, capture_pending: impl Fn(GuestRange),
) -> Result<PointerBind, &'static str> {
    let map_len = arena.pointer_extent(base, write)?;
    let mut len = map_len;
    let mut cut = None;
    let mut cut_at = |len: &mut u64, at: u64, why: &'static str| {
        if at < *len {
            *len = at;
            cut = Some(why);
        }
    };
    // (`guest_cut` looks one window, `compute::UNBOUNDED_MAX`, above the address it is given: a longer run is looked at window by window.)
    let mut from = base;
    while from < base.saturating_add(len) {
        if let Some(h) = images.guest_cut(arena, from) {
            cut_at(&mut len, h.saturating_sub(base), name::GLOBAL_EXTENT_IMAGE_CUT);
            break;
        }
        from = from.saturating_add(super::compute::UNBOUNDED_MAX);
    }
    if let Some(cap) = device_cap {
        cut_at(&mut len, cap, name::GLOBAL_EXTENT_OVER_DEVICE_LIMIT);
    }
    cut_at(&mut len, SHADER_LEN_MAX, name::GLOBAL_EXTENT_OVER_4G);
    len &= !3;
    let probe_len = len;
    let (run, arena_refusal) = arena_run(arena, base, probe_len, capture_pending)?;
    cut_at(&mut len, run, name::ARENA_GAP);
    if let Some(why) = cut && first_cut(why) {
        let caller = std::panic::Location::caller();
        let file = caller.file().rsplit(['/', '\\']).next().unwrap_or("<unknown>");
        let line = caller.line();
        let need = if write { "gpu_write" } else { "gpu_read" };
        let (full_refusal, edge_refusal) = arena_refusal.map_or(("-", "-"), |r| (r.full, r.edge));
        crate::warn!(
            "native_frame: pointer extent cut by {why} (first of its kind) caller={file}:{line} base={base:#x} need={need} \
             map_len={map_len:#x} probe_len={probe_len:#x} bound_len={len:#x} full_refusal={full_refusal} edge_refusal={edge_refusal}"
        );
    }
    Ok(PointerBind { len, cut })
}

#[derive(Debug, PartialEq, Eq)]
struct ArenaRefusal {
    full: &'static str,
    edge: &'static str,
}

/// The longest whole-dword length up to `len` that the arena holds as one device run from `base`. When cut, retain the
/// locate answers for the full request and the smallest refused prefix, one dword longer than the returned length.
fn arena_run(
    arena: &dyn Arena, base: u64, len: u64, capture_pending: impl Fn(GuestRange),
) -> Result<(u64, Option<ArenaRefusal>), &'static str> {
    use super::submit::pending::GPU_READ_OF_PENDING_CP_EFFECT;
    if len == 0 {
        return Ok((0, None));
    }
    let Err(full) = arena.locate(GuestRange { base, len }) else {
        return Ok((len, None));
    };
    // A queued label can have mapped memory on both sides. Its current
    // visibility says nothing about the physical end of this binding.
    if full == GPU_READ_OF_PENDING_CP_EFFECT {
        capture_pending(GuestRange { base, len });
        return Err(full);
    }
    let mut edge = full;
    let (mut lo, mut hi) = (0u64, len / 4);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        match arena.locate(GuestRange { base, len: mid * 4 }) {
            Ok(_) => lo = mid,
            Err(GPU_READ_OF_PENDING_CP_EFFECT) => {
                capture_pending(GuestRange { base, len: mid * 4 });
                return Err(GPU_READ_OF_PENDING_CP_EFFECT);
            }
            Err(why) => {
                hi = mid - 1;
                edge = why;
            }
        }
    }
    let bound = lo * 4;
    Ok((bound, (bound < len).then_some(ArenaRefusal { full, edge })))
}

/// The process's count of each cut (the report's named lines: a cut is never silent).
static CUTS: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
const CUT_NAMES: [&str; 4] = [name::GLOBAL_EXTENT_IMAGE_CUT, name::GLOBAL_EXTENT_OVER_DEVICE_LIMIT, name::GLOBAL_EXTENT_OVER_4G, name::ARENA_GAP];

fn first_cut(why: &'static str) -> bool {
    CUT_NAMES.iter().position(|n| *n == why).is_some_and(|i| CUTS[i].fetch_add(1, Ordering::Relaxed) == 0)
}

/// A replay's map table for the frame it answers for (`Save::maps`, `maps-<i>.bin`, sorted and checked by the reader), read once per
/// frame and kept: (frame, the table or None for a save with none, or the reader's error).
#[derive(Default)]
pub struct SavedMaps(std::sync::Mutex<Option<(usize, Result<Option<std::sync::Arc<Vec<MapRec>>>, ()>)>>);

impl SavedMaps {
    /// [`map_run_extent`] over frame `frame`'s saved table: `global_extent_no_map_table` for a save with none,
    /// `global_extent_map_table_unreadable` for one the reader refuses (never an empty table).
    pub fn extent(&self, save: &super::file_host::Save, frame: usize, base: u64, write: bool) -> Result<u64, &'static str> {
        let recs = {
            let mut c = self.0.lock().unwrap_or_else(|e| e.into_inner());
            if c.as_ref().is_none_or(|(f, _)| *f != frame) {
                let read = save.maps(frame).map(|m| m.map(std::sync::Arc::new)).map_err(|e| {
                    crate::warn!("native_frame: frame {frame} map table unreadable ({e}): pointers it would bound are refused");
                });
                *c = Some((frame, read));
            }
            match &c.as_ref().expect("set above").1 {
                Ok(Some(recs)) => recs.clone(),
                Ok(None) => return Err(name::GLOBAL_EXTENT_NO_MAP_TABLE),
                Err(()) => return Err(name::GLOBAL_EXTENT_MAP_TABLE_UNREADABLE),
            }
        };
        map_run_extent(&recs, base, write)
    }
}

/// A test arena over a made-up map table: one device run `[run.0, run.1)`, an optional GPU-image base the save names.
#[cfg(test)]
pub(crate) mod fixture {
    use super::super::compute::GuestRange;
    use super::super::issue::seam::{Arena, BufRef, hole};
    use crate::mem::MapRec;

    pub struct MapArena {
        pub recs: Option<Vec<MapRec>>,
        pub run: (u64, u64),
        pub image: Option<u64>,
    }

    pub fn rec(start: u64, size: u64, prot: u32) -> MapRec {
        MapRec { start, size, phys: 0, prot, mtype: 0, kind: crate::mem::VmaKind::Direct.code(), flags: 0 }
    }

    impl Arena for MapArena {
        fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
            if r.base < self.run.0 || r.base.checked_add(r.len).is_none_or(|e| e > self.run.1) {
                return Err(hole::ARENA_GAP);
            }
            Ok(BufRef { buffer: ash::vk::Buffer::null(), offset: r.base - self.run.0, len: r.len })
        }
        fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> {
            panic!("a pointer extent never reads guest memory")
        }
        fn save_hole(&self, _: GuestRange) -> Option<&str> {
            None
        }
        fn gpu_image_from(&self, base: u64) -> Option<u64> {
            self.image.filter(|&i| i >= base)
        }
        fn pointer_extent(&self, base: u64, write: bool) -> Result<u64, &'static str> {
            match &self.recs {
                Some(recs) => super::map_run_extent(recs, base, write),
                None => Err(super::name::GLOBAL_EXTENT_NO_MAP_TABLE),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ArenaRefusal, arena_run, fixture::MapArena};
    use crate::gpu::native_frame::{compute::GuestRange, issue::seam::{Arena, BufRef}};

    #[test]
    fn ptrext_preserves_full_and_first_refused_dword() {
        struct RefusedTail(MapArena, &'static str);

        impl Arena for RefusedTail {
            fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
                if r.len >= 0x40 {
                    return Err("import_refused");
                }
                self.0.locate(r).map_err(|_| self.1)
            }

            fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
                self.0.read(r, out)
            }

            fn save_hole(&self, r: GuestRange) -> Option<&str> {
                self.0.save_hole(r)
            }
        }

        let base = 0x1000;
        let arena = RefusedTail(MapArena { recs: None, run: (base, base + 0x10), image: None }, "ordinary_gap");
        assert_eq!(
            arena_run(&arena, base, 0x40, |_| panic!("ordinary gap")),
            Ok((0x10, Some(ArenaRefusal { full: "import_refused", edge: "ordinary_gap" })))
        );
        assert_eq!(arena_run(&arena, base, 0x10, |_| panic!("mapped")), Ok((0x10, None)));
        assert_eq!(
            arena_run(&arena, base + 0x10, 0x4, |_| panic!("ordinary gap")),
            Ok((0, Some(ArenaRefusal { full: "ordinary_gap", edge: "ordinary_gap" })))
        );
        let pending = crate::gpu::native_frame::submit::pending::GPU_READ_OF_PENDING_CP_EFFECT;
        let arena = RefusedTail(arena.0, pending);
        let blocked = std::cell::Cell::new(None);
        assert_eq!(arena_run(&arena, base, 0x40, |r| blocked.set(Some(r))), Err(pending));
        assert_eq!(blocked.get(), Some(GuestRange { base, len: 0x20 }));
        assert_eq!(arena_run(&arena, base, 0x20, |r| blocked.set(Some(r))), Err(pending));
        assert_eq!(blocked.get(), Some(GuestRange { base, len: 0x20 }));
        assert_eq!(arena_run(&arena, base, 0x10, |_| panic!("mapped")), Ok((0x10, None)));
    }
}
