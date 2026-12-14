//! Guest HTILE only proves the representation of ingested texels. Vulkan
//! sparse metadata has its own lifetime and is never populated with these words.

use crate::gpu::native_frame::issue::allwhy::writer_log::{ReadVersion, Resource};
use crate::gpu::native_frame::issue::allwhy::what_if::wifimg as w;
use crate::gpu::native_frame::issue::allwhy::what_if::wifimg::fence::{self as wf, Predicate};
use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::issue::barrier::{ClearEvidence, Held, Subresources};
use crate::gpu::native_frame::issue::seam::RetireGate;
use crate::mem::{BackingRun, DirectBacking, direct_backing_current, direct_backing_survived};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed}};
use rdna::seal::{Evaluation, EvaluationPolicy, Off as SealOff};
use super::{Part, Residency, Tail, units};
use super::make::SparseRecord;
use super::feed::{ImageChange, UnitBacking};

pub(in crate::gpu::native_frame::images) const SINGLE_STATE: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/sparse/depth_remap.rs::restore_single_sample_htile",
    check: "image.depth.restore.source",
    part: "2",
    prerequisite: "matching depth contents and saved plane layout",
};

pub(in crate::gpu::native_frame::images) const MAP_COPY_RECORD: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/sparse/depth_remap.rs::apply_incoming",
    check: "image.sparse.map_apply",
    part: "8",
    prerequisite: "queue permits transfer",
};

pub(in crate::gpu::native_frame::images) const MAP_QUEUE: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    part: "7", prerequisite: "nonempty transfer list", ..MAP_COPY_RECORD
};

pub(in crate::gpu::native_frame::images) const MAP_RESTORE: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    part: "9", prerequisite: "sample jobs and held state", ..MAP_COPY_RECORD
};

#[inline(always)]
fn decide_map_queue<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, aspects: vk::ImageAspectFlags, graphics: bool,
) -> Result<(), &'static str> {
    // VUID-vkCmdCopyBufferToImage-commandBuffer-07739 applies to depth and stencil on this recorder.
    match super::dense::check_map_copy_queue(aspects, graphics) {
        Ok(()) => rdna::decide!(P, evaluation, "image.sparse.depth_map_queue.offered", Ok(())),
        Err(why) => rdna::decide!(P, evaluation, "image.sparse.depth_map_queue.refused", Err(why)),
    }
}

#[inline(always)]
pub(in crate::gpu::native_frame::images) fn take_map_queue<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, aspects: vk::ImageAspectFlags, graphics: bool,
) -> Result<(), &'static str> {
    let queue = decide_map_queue(evaluation, aspects, graphics);
    rdna::consume_decision!(P, evaluation, "image.sparse.depth_map_queue.consume", queue)
}

#[inline(always)]
fn decide_map_restore<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, restore: Result<(), &'static str>,
) -> Result<(), &'static str> {
    match restore {
        Ok(()) => rdna::decide!(P, evaluation, "image.sparse.depth_map_restore.applied", Ok(())),
        Err(why) => rdna::decide!(P, evaluation, "image.sparse.depth_map_restore.refused", Err(why)),
    }
}

#[inline(always)]
pub(in crate::gpu::native_frame::images) fn take_map_restore<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, restore: Result<(), &'static str>,
) -> Result<(), &'static str> {
    let restore = decide_map_restore(evaluation, restore);
    rdna::consume_decision!(P, evaluation, "image.sparse.depth_map_restore.consume", restore)
}

pub(in crate::gpu::native_frame::images) const MAP_CLEAR: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    part: "10",
    prerequisite: "clear jobs and held state",
    ..MAP_COPY_RECORD
};

pub(in crate::gpu::native_frame::images) const SINGLE_BATCH: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    check: "image.depth.restore.batch",
    part: "3",
    prerequisite: "CPU/clear commands and actual result",
    ..SINGLE_STATE
};

pub(super) const SOURCE_UNPROVEN: &str = "image_map_depth_stencil_source_unproven";
pub(in crate::gpu::native_frame::images) const CLEAR_VALUE_UNPROVEN: &str = "image_map_htile_clear_value_unproven";
const SCRATCH_BUDGET: u64 = 64 << 20;
/// G487 (l19/hang.md 3.4): a departing depth backing whose writer is not proven is still kept (the PS5's result is the bytes in physical memory, and no
/// CPU write was seen), logged and counted under this name.
pub(in crate::gpu::native_frame::images) const DEPTH_MOVE_WRITER_UNPROVEN: &str = "depth_move_writer_unproven";
/// G398: a dense image's departure that could not be prepared (its layout, planes or map snapshot were not available) is counted by this name.
pub(in crate::gpu::native_frame::images) const DEPTH_MOVE_UNPREPARED: &str = "depth_move_departure_unprepared";
/// G487: an unproven departure whose copy could not be made: the destination reads the game's memory as it holds it.
pub(in crate::gpu::native_frame::images) const DEPTH_MOVE_NOT_KEPT: &str = "depth_move_unproven_not_kept";
/// How many `DepthMoves::expire` rounds a kept scratch whose writer is not proven stays before it is let go: its backing is only ever matched by the
/// same allocation, so a stale one is harmless, but the scratch budget is finite.
const UNPROVEN_KEEP_ROUNDS: u32 = 256;
const SCRATCH_FULL: &str = "image_map_depth_stencil_scratch_budget";

#[derive(Clone, Copy, Debug)]
pub(in crate::gpu::native_frame::images) struct Rectangle {
    pub plane: DsPlane,
    pub layer: u32,
    pub level: u32,
    pub rect: vk::Rect2D,
}

fn part_rectangles(rec: &SparseRecord, part: Part, primary: DsPlane) -> Result<Vec<Rectangle>, &'static str> {
    use units::Place;
    let Some(place) = units::place_of_in(part, &rec.fs, &rec.geom, rec.block_bytes, rec.compressed, rec.block_mode, &rec.extra) else {
        return Err(primary.layout_error());
    };
    let (planes, fs, levels) = match part {
        Part::Meta(_) => return Ok(Vec::new()),
        Part::Stencil(_) | Part::StencilTail(_) => {
            let stencil = rec.extra.stencil.as_ref().ok_or(DsPlane::Stencil.layout_error())?;
            (&[DsPlane::Stencil][..], &stencil.fs, &stencil.levels)
        }
        _ if primary == DsPlane::Depth && rec.stencil.is_some() && rec.extra.stencil.is_none() =>
            (&[DsPlane::Depth, DsPlane::Stencil][..], &rec.fs, &rec.geom),
        _ => (std::slice::from_ref(&primary), &rec.fs, &rec.geom),
    };
    let rect = |x, y, width, height| vk::Rect2D {
        offset: vk::Offset2D { x: x as i32, y: y as i32 }, extent: vk::Extent2D { width, height },
    };
    let mut out = Vec::new();
    match place {
        Place::Blocks { mip_level, array_layer, offset: [x, y, 0], extent: [width, height, 1], .. } => {
            for &plane in planes {
                out.push(Rectangle { plane, layer: array_layer, level: mip_level, rect: rect(x, y, width, height) });
            }
        }
        Place::Opaque { .. } => {
            let (Part::Tail(Tail { layer }) | Part::StencilTail(Tail { layer })) = part else { return Err(primary.layout_error()) };
            // Vulkan VkSparseImageMemoryRequirements: SINGLE_MIPTAIL means
            // "the size of the whole mip tail"; otherwise the tail is per layer.
            let layers = if fs.single_miptail() { 0..rec.layers } else { layer..layer + 1 };
            let (lo, hi) = units::part_levels(fs, rec.levels, part);
            for level in lo..=hi {
                let m = levels.get(level as usize).ok_or(primary.layout_error())?;
                for layer in layers.clone() {
                    for &plane in planes {
                        out.push(Rectangle { plane, layer, level, rect: rect(0, 0, m.texel_w, m.texel_h) });
                    }
                }
            }
        }
        _ => return Err(primary.layout_error()),
    }
    Ok(out)
}

impl Rectangle {
    fn subresources(self) -> Subresources {
        Subresources { mip: self.level, levels: 1, layer: self.layer, layers: 1 }
    }

    fn layers(self, scratch: bool) -> vk::ImageSubresourceLayers {
        vk::ImageSubresourceLayers::default().aspect_mask(match self.plane {
            DsPlane::Depth => vk::ImageAspectFlags::DEPTH, DsPlane::Stencil => vk::ImageAspectFlags::STENCIL,
        }).mip_level(if scratch { 0 } else { self.level }).base_array_layer(if scratch { 0 } else { self.layer }).layer_count(1)
    }

    fn copy(self, to_scratch: bool) -> vk::ImageCopy {
        let zero = vk::Offset3D::default();
        let offset = vk::Offset3D { x: self.rect.offset.x, y: self.rect.offset.y, z: 0 };
        let extent = vk::Extent3D { width: self.rect.extent.width, height: self.rect.extent.height, depth: 1 };
        vk::ImageCopy::default().src_subresource(self.layers(!to_scratch)).dst_subresource(self.layers(to_scratch))
            .src_offset(if to_scratch { offset } else { zero }).dst_offset(if to_scratch { zero } else { offset }).extent(extent)
    }
}

fn backing_for(part: Part, plane: DsPlane, primary: DsPlane, backing: UnitBacking) -> Option<DirectBacking> {
    if plane == primary || matches!(part, Part::Stencil(_) | Part::StencilTail(_)) { backing.primary } else { backing.stencil }
}

fn same_allocation(old: DirectBacking, new: DirectBacking) -> bool {
    old.physical == new.physical && old.len == new.len && old.lifetime == new.lifetime
        && new.exposure == old.exposure.saturating_add(1)
}

pub(in crate::gpu::native_frame::images) fn depth_meets(e: &Entry, events: &[super::MapEvent]) -> bool {
    e.backing_ranges().any(|(lo, len)| events.iter().any(|ev| ev.start < lo + len && lo < ev.end))
}

pub(super) fn depth_runs(layout: DepthLayout, generation: u64) -> Option<Vec<BackingRun>> {
    let ranges = [layout.depth.map(|p| p.range()), layout.stencil.map(|p| p.range()), layout.htile_range()];
    let ranges: Vec<_> = ranges.into_iter().flatten().map(|r| (r.base, r.base + r.len)).collect();
    crate::mem::direct_backing_runs(generation, &ranges)
}

/// How far the guest map a feed change was derived at still stands at the moment of use.
#[derive(Debug, PartialEq, Eq)]
enum MapHold {
    /// Every change after the stamp lies outside the image's own memory.
    Held,
    /// A change over the image's planes or HTILE: the preflight read bytes that may no longer belong to it.
    Touched { generation: u64, start: u64, end: u64 },
    /// The exact change log no longer reaches back to the stamp (overflow or a gap): nothing is known of what moved.
    LogLost,
    /// The image names no guest memory, so a moved map cannot be called unrelated.
    Unbounded,
    /// The map kept moving through every look.
    Racing,
}

const MAP_HOLD_LOOKS: usize = 4;

/// Whether the map generation `stamp` (where the feed derived the change's backings) still describes `ranges` ((start, len) of the
/// image's depth, stencil and HTILE memory). Each change published since is read from the exact log (`changes`: the changes after a
/// generation and the generation that read reached; None on overflow or a gap) and must miss every range. A generation that moved
/// during a look is looked at again from where that look reached, so the answer is of the generation `now` named last. An unmoved
/// generation needs no log.
fn map_hold(
    stamp: u64, ranges: &[(u64, u64)],
    changes: impl Fn(u64) -> Option<(u64, Vec<(u64, u64, u64)>)>, mut now: impl FnMut() -> u64,
) -> MapHold {
    if now() == stamp { return MapHold::Held }
    if ranges.is_empty() { return MapHold::Unbounded }
    let mut from = stamp;
    for _ in 0..MAP_HOLD_LOOKS {
        let Some((through, events)) = changes(from) else { return MapHold::LogLost };
        for (generation, start, end) in events {
            if ranges.iter().any(|&(lo, len)| start < lo.saturating_add(len) && lo < end) {
                return MapHold::Touched { generation, start, end };
            }
        }
        if now() == through { return MapHold::Held }
        from = through;
    }
    MapHold::Racing
}

fn live_map_hold(stamp: u64, ranges: &[(u64, u64)]) -> MapHold {
    map_hold(stamp, ranges, crate::mem::sparse_poll_changes_since,
        || crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire))
}

/// A later global generation is usable when its intervening map events
/// missed every registered aspect and its metadata. Snapshot the real runs
/// at the current generation and let direct_backing_runs catch a racing map.
fn dense_incoming_runs(e: &Entry, layout: DepthLayout, event: u64) -> Option<Vec<BackingRun>> {
    let generation = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
    if generation != event {
        let ranges: Vec<_> = e.backing_ranges().collect();
        if live_map_hold(event, &ranges) != MapHold::Held {
            return None;
        }
    }
    depth_runs(layout, generation)
}

fn plane_aspect(plane: DsPlane) -> vk::ImageAspectFlags {
    match plane {
        DsPlane::Depth => vk::ImageAspectFlags::DEPTH,
        DsPlane::Stencil => vk::ImageAspectFlags::STENCIL,
    }
}

fn all_samples(samples: u32) -> u32 { (1 << samples) - 1 }

#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct Incoming {
    staged: Vec<u8>,
    transfers: Vec<vk::BufferImageCopy>,
    multisample: Vec<depth_restore::Samples>,
    clears: Vec<depth_restore::ClearRegion>,
    pub(in crate::gpu::native_frame::images) refused: Vec<(Rectangle, &'static str)>,
}

impl Incoming {
    fn push_samples(&mut self, region: Rectangle, job: depth_restore::Samples, samples: u32) {
        if samples == 1 {
            let copy = region.copy(false);
            self.transfers.push(vk::BufferImageCopy::default().buffer_offset(job.offset)
                .image_subresource(copy.dst_subresource).image_offset(copy.dst_offset).image_extent(copy.extent));
        } else {
            self.multisample.push(job);
        }
    }

    fn zero_region(&mut self, layout: &NativeLayout, region: Rectangle, samples: u32, mask: u32) -> Result<(), &'static str> {
        if mask == all_samples(samples) {
            self.clears.push(depth_restore::ClearRegion { region, value: 0 });
        } else {
            let zero = [0; 4];
            let bytes = zero.get(..1usize << layout.elem_log2).ok_or(region.plane.layout_error())?;
            let job = stage_constant(layout, region, samples, mask, bytes, &mut self.staged)?;
            self.push_samples(region, job, samples);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct DenseAction {
    read: u32,
    zero: u32,
    departing: u32,
    unknown: bool,
}

fn sample_address(layout: &NativeLayout, base: u64, level: usize, layer: u32, x: u32, y: u32, sample: u32) -> Option<u64> {
    let m = layout.mips.get(level)?;
    if x >= m.texel_w || y >= m.texel_h { return None }
    let offset = match layout.msaa.as_deref() {
        Some(m) if level == 0 && sample < m.frags => m.offset(layer, x, y, sample),
        None if sample == 0 => layout.offset(level, layer, x, y),
        _ => return None,
    };
    base.checked_add(offset)
}

// Losing the event list widens the search to every image. Exact protected
// identities still prove that a layer was never replaced or exposed again.
fn unchanged_dense_backing(old: &[BackingRun], now: &[BackingRun], data: GuestRange, htile: Option<GuestRange>) -> bool {
    std::iter::once(data).chain(htile).all(|range| {
        let Some(end) = range.base.checked_add(range.len) else { return false };
        range.base < end && !crate::mem::has_writable_import_alias(range.base, end)
            && same_protected_runs(old, now, range.base, end)
    })
}

// A dense layer may contain several allocations. Compare the identity of
// each byte interval at the union of the old and current run boundaries.
fn same_protected_runs(mut old: &[BackingRun], mut now: &[BackingRun], mut start: u64, end: u64) -> bool {
    old = &old[old.partition_point(|run| run.end() <= start)..];
    now = &now[now.partition_point(|run| run.end() <= start)..];
    while start < end {
        let Some((a, b)) = old.first().zip(now.first()) else { return false };
        let next = end.min(a.end()).min(b.end());
        let source = a.covering(start, next);
        if !a.writer_protected || !b.writer_protected || source.is_none() || source != b.covering(start, next) {
            return false;
        }
        if next == a.end() { old = &old[1..]; }
        if next == b.end() { now = &now[1..]; }
        start = next;
    }
    true
}

fn dense_regions(
    layout: &NativeLayout, base: u64, plane: DsPlane, layer: u32, level: usize, samples: u32,
    changed: &RangeSet, htile: Option<GuestRange>, absent: &RangeSet, old: &[BackingRun], new: &[BackingRun], log_lost: bool,
) -> Result<Vec<(Rectangle, DenseAction)>, &'static str> {
    let fail = plane.layout_error();
    let m = layout.mips.get(level).ok_or(fail)?;
    let (width, height) = (m.texel_w, m.texel_h);
    let elem = 1u64 << layout.elem_log2;
    let (bw, bh) = if layout.linear { (width, 1) }
        else if m.tail.is_some() { (width, height) }
        else { (layout.block_w, layout.block_h) };
    let mip_base = base.checked_add(layout.slice_size.checked_mul(u64::from(layer)).ok_or(fail)?)
        .and_then(|at| at.checked_add(m.offset)).ok_or(fail)?;
    let metadata_touched = htile.is_some_and(|r| changed.overlaps(r.base, r.base + r.len));
    let mut out: Vec<(Rectangle, DenseAction)> = Vec::new();
    let mut above: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    for y0 in (0..height).step_by(bh as usize) {
        let mut blocks = Vec::new();
        for x0 in (0..width).step_by(bw as usize) {
            let start = sample_address(layout, base, level, layer, x0, y0, 0).ok_or(fail)?;
            let block = if layout.linear { start }
                else {
                    let bytes = 1u64 << layout.block_log2;
                    mip_base + (start.checked_sub(mip_base).ok_or(fail)? & !(bytes - 1))
                };
            let len = if layout.linear { u64::from(width) * elem } else { 1u64 << layout.block_log2 };
            if metadata_touched || changed.overlaps(block, block.checked_add(len).ok_or(fail)?) {
                blocks.push((x0, width.min(x0 + bw)));
            }
        }
        if blocks.is_empty() {
            above.clear();
            continue;
        }
        for y in y0..height.min(y0 + bh) {
            let mut strips: Vec<(u32, u32, DenseAction)> = Vec::new();
            for &(lo, hi) in &blocks {
                for x in lo..hi {
                    let meta_changed = if metadata_touched {
                        let r = htile.unwrap();
                        let off = htile_offset(width, samples, layer, x, y).ok_or(metaclear::name::EXTENT_UNPROVEN)? as u64;
                        if off.checked_add(4).is_none_or(|end| end > r.len) { return Err(metaclear::name::EXTENT_UNPROVEN) }
                        changed.overlaps(r.base + off, r.base + off + 4)
                    } else {
                        false
                    };
                    let mut action = DenseAction::default();
                    for sample in 0..samples {
                        let start = sample_address(layout, base, level, layer, x, y, sample).ok_or(fail)?;
                        let stop = start.checked_add(elem).ok_or(fail)?;
                        let touched = changed.overlaps(start, stop);
                        if !touched && !meta_changed { continue }
                        let bit = 1 << sample;
                        let old_id = super::feed::find_backing(old, start, stop);
                        if absent.covers(start, stop) {
                            action.zero |= bit;
                            if old_id.is_some() { action.departing |= bit; }
                            continue;
                        }
                        let new_id = super::feed::find_backing(new, start, stop);
                        if touched && old_id.is_some() && old_id != new_id { action.departing |= bit; }
                        if absent.overlaps(start, stop) || new_id.is_none()
                            || (touched && !changed.covers(start, stop) && !meta_changed) {
                            action.unknown = true;
                            continue;
                        }
                        if !meta_changed && !log_lost {
                            // Keep bytes only if their allocation and exposure
                            // still identify the same resident component.
                            if old_id.is_some() && old_id == new_id { continue }
                        }
                        action.read |= bit;
                    }
                    if action == DenseAction::default() { continue }
                    if let Some((_, end, _)) = strips.last_mut().filter(|(_, end, last)| *end == x && *last == action) {
                        *end += 1;
                    } else {
                        strips.push((x, x + 1, action));
                    }
                }
            }
            let mut row = BTreeMap::new();
            for (x, end, action) in strips {
                let key = (x, end);
                let i = match above.get(&key).copied().filter(|&i| out[i].1 == action) {
                    Some(i) => {
                        out[i].0.rect.extent.height += 1;
                        i
                    }
                    None => {
                        let rect = vk::Rect2D { offset: vk::Offset2D { x: x as i32, y: y as i32 },
                            extent: vk::Extent2D { width: end - x, height: 1 } };
                        out.push((Rectangle { plane, layer, level: level as u32, rect }, action));
                        out.len() - 1
                    }
                };
                row.insert(key, i);
            }
            above = row;
        }
    }
    Ok(out)
}

fn dense_region_backing(
    layout: &NativeLayout, base: u64, r: Rectangle, samples: u32, runs: &[BackingRun],
) -> Option<(DirectBacking, u64)> {
    let mut lo = u64::MAX;
    let mut hi = 0;
    let elem = 1 << layout.elem_log2;
    for y in 0..r.rect.extent.height {
        for x in 0..r.rect.extent.width {
            for sample in 0..samples {
                let at = sample_address(layout, base, r.level as usize, r.layer,
                    r.rect.offset.x as u32 + x, r.rect.offset.y as u32 + y, sample)?;
                lo = lo.min(at);
                hi = hi.max(at.checked_add(elem)?);
            }
        }
    }
    Some((super::feed::find_backing(runs, lo, hi)?, lo))
}

fn reserve_samples(
    layout: &NativeLayout, r: Rectangle, samples: u32, mask: u32, staged: &mut Vec<u8>,
) -> Result<depth_restore::Samples, &'static str> {
    let fail = name::IMAGE_UPLOAD;
    let (width, height) = (r.rect.extent.width, r.rect.extent.height);
    let tight = (u64::from(width) * u64::from(height)).checked_shl(layout.elem_log2).ok_or(fail)?;
    let stride = if samples == 1 { tight } else { tight.checked_next_multiple_of(16).ok_or(fail)? };
    let stride = u32::try_from(stride).map_err(|_| fail)?;
    let bytes = stride.checked_mul(samples).ok_or(fail)? as usize;
    let at = staged.len().checked_next_multiple_of(upload::STAGE_ALIGN).ok_or(fail)?;
    let end = at.checked_add(bytes).ok_or(fail)?;
    if end as u64 > SCRATCH_BUDGET { return Err(SCRATCH_FULL) }
    staged.try_reserve(end - staged.len()).map_err(|_| fail)?;
    staged.resize(end, 0);
    Ok(depth_restore::Samples { plane: r.plane, layer: r.layer, rect: r.rect, offset: at as u64, stride,
        mask: (mask != all_samples(samples)).then_some(mask) })
}

fn stage_constant(
    layout: &NativeLayout, r: Rectangle, samples: u32, mask: u32, value: &[u8], staged: &mut Vec<u8>,
) -> Result<depth_restore::Samples, &'static str> {
    let job = reserve_samples(layout, r, samples, mask, staged)?;
    let tight = (r.rect.extent.width * r.rect.extent.height) as usize * value.len();
    for s in (0..samples).filter(|s| mask & (1 << s) != 0) {
        let at = job.offset as usize + s as usize * job.stride as usize;
        for texel in staged[at..at + tight].chunks_exact_mut(value.len()) {
            texel.copy_from_slice(value);
        }
    }
    Ok(job)
}

fn gather_rectangle(
    images: &NativeImages<impl crate::gpu::native_frame::images::ImageDiagnostics>, arena: &dyn Arena, layout: &NativeLayout, base: u64, r: Rectangle, e: &Entry,
    mask: u32, staged: &mut Vec<u8>,
) -> Result<depth_restore::Samples, &'static str> {
    let samples = e.samples;
    let job = reserve_samples(layout, r, samples, mask, staged)?;
    let elem = 1usize << layout.elem_log2;
    let (x0, y0) = (r.rect.offset.x as u32, r.rect.offset.y as u32);
    let (width, height) = (r.rect.extent.width as usize, r.rect.extent.height as usize);
    let sample_bits = (0..samples).filter(|s| mask & (1 << s) != 0);
    // Bound the sorting scratch. A batch reads only consecutive requested
    // component bytes, never padding or data from an unrelated sample.
    let mut offsets = Vec::with_capacity(8192);
    let mut input = Vec::new();
    for index in (0..width * height).step_by(8192 / samples as usize) {
        let end = (width * height).min(index + 8192 / samples as usize);
        offsets.clear();
        for s in sample_bits.clone() {
            for at in index..end {
                let address = sample_address(layout, base, r.level as usize, r.layer,
                    x0 + (at % width) as u32, y0 + (at / width) as u32, s).ok_or(r.plane.layout_error())?;
                let destination = job.offset as usize + s as usize * job.stride as usize + at * elem;
                offsets.push((address, destination));
            }
        }
        offsets.sort_unstable_by_key(|&(address, _)| address);
        for run in offsets.chunk_by(|a, b| a.0 + elem as u64 == b.0) {
            let len = run.len() * elem;
            let range = GuestRange { base: run[0].0, len: len as u64 };
            images.raw_source_check(arena, range).map_err(|why| {
                images.trace_depth_failure("map_raw_source", false, || {
                    let end = range.base + range.len;
                    let ledger = &images.contents.ledger;
                    let homes = ledger.homes.trace_sample(range.base, end);
                    let skipped_home = ledger.homes.has_skipped_writer(range.base, end);
                    let voided = images.refills.voided.overlaps(range.base, end);
                    let session_image = images.contents.session_written_ranges.overlaps(range.base, end);
                    let generation = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
                    let attachment = e.range.map(|(lo, _)| lo);
                    format!("owner={base:#x} region={r:?} range={range:x?} source={why} attachment={attachment:x?} map_gen_now={generation} homes={homes:x?} skipped_home={skipped_home} voided={voided} session_image={session_image} device_write={} image_dirty={} nonresident={} saved_hole={}",
                        arena.gpu_written(range), arena.gpu_image_dirty(range), arena.non_resident(range), arena.save_hole(range).is_some())
                });
                SOURCE_UNPROVEN
            })?;
            input.resize(len, 0);
            arena.read(range, &mut input)?;
            for ((_, destination), bytes) in run.iter().zip(input.chunks_exact(elem)) {
                staged[*destination..*destination + elem].copy_from_slice(bytes);
            }
        }
    }
    Ok(job)
}

struct Scratch {
    image: vk::Image,
    memory: vk::DeviceMemory,
    bytes: u64,
    backing: DirectBacking,
    htile: Option<DirectBacking>,
    region: Rectangle,
    format: vk::Format,
    aspects: vk::ImageAspectFlags,
    samples: u32,
    addressing: Addressing,
    pattern: Option<Held>,
    source: (Option<super::SparseId>, u64),
    confirmed: bool,
    /// How the engine stood on the backing's writer when the copy was made (`MoveProof`).
    proof: MoveProof,
    /// `DepthMoves::expire` rounds a copy whose writer is not protected has stayed.
    age: u32,
}

/// How the engine stands on the writer of a departing depth backing (G487, l19/hang.md 3.4). Every kind is kept; the kind says how well it is proven.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum MoveProof {
    /// `direct_backing_survived`: the allocation is the same and no CPU writer is possible.
    Protected,
    /// The allocation is the same and `mem::cell_watch::unwritten_since` proves the CPU left the guest `view` unwritten since `stamp` (the ledger's
    /// number at the image's last whole GPU write).
    Watched { view: (u64, u64), stamp: u64 },
    /// Neither holds: kept anyway (the bytes are the game's own), logged by name and counted as unproven. The word says why no proof exists.
    Unproven(&'static str),
}

impl MoveProof {
    /// A copy that is not `Protected`: the checks that need a protected writer (the HTILE backing, the destination's exclusivity) carry on and count.
    fn carried(self) -> bool { !matches!(self, MoveProof::Protected) }
}

/// The proof of a departing backing from what the engine knows (pure; `watch` is only asked when the backing did not survive protected and a
/// claim exists). `claim`: the guest view the backing is mapped at now and the stamp of the image's last GPU write, or the reason there is none.
fn move_proof(
    survived: bool, claim: Result<((u64, u64), u64), &'static str>, watch: impl FnOnce((u64, u64), u64) -> Result<(), &'static str>,
) -> MoveProof {
    if survived { return MoveProof::Protected }
    match claim {
        Err(why) => MoveProof::Unproven(why),
        Ok((view, stamp)) => match watch(view, stamp) {
            Ok(()) => MoveProof::Watched { view, stamp },
            Err(why) => MoveProof::Unproven(why),
        },
    }
}

/// The guest view that `backing` (a departing region's bytes) is mapped at in `now` (the runs at the current map generation), with the backing's
/// identity as the table holds it now. A single run of the same allocation (the lifetime, and the exposure as it was or one more after the
/// remap) must hold the whole region; no run (unmapped) or a split one has no single view.
fn current_view(backing: DirectBacking, now: &[BackingRun]) -> Result<((u64, u64), DirectBacking), &'static str> {
    let end = backing.physical.checked_add(backing.len).ok_or("no_view")?;
    for run in now {
        let b = run.backing;
        let Some(run_end) = b.physical.checked_add(b.len) else { continue };
        if b.physical > backing.physical || end > run_end { continue }
        if b.lifetime != backing.lifetime || !(backing.exposure..=backing.exposure.saturating_add(1)).contains(&b.exposure) {
            return Err("identity_changed");
        }
        let guest = run.guest.checked_add(backing.physical - b.physical).ok_or("no_view")?;
        return Ok(((guest, guest + backing.len), DirectBacking { physical: backing.physical, len: backing.len, ..b }));
    }
    Err("no_view")
}

/// The age of a copy kept without a protected writer after one more `expire` round; None once it has stayed `UNPROVEN_KEEP_ROUNDS` rounds.
fn next_age(age: u32) -> Option<u32> {
    let age = age.saturating_add(1);
    (age <= UNPROVEN_KEEP_ROUNDS).then_some(age)
}

/// The proof of a departing `backing` (see `MoveProof`): `stamp` is the image's last whole GPU write, `incoming` the runs at the generation of the
/// departure (where the same physical bytes are mapped now).
fn departure_proof(stamp: Option<u64>, backing: DirectBacking, incoming: &[BackingRun]) -> MoveProof {
    let (claim, now) = match stamp {
        None => (Err("no_stamp"), backing),
        Some(stamp) => match current_view(backing, incoming) {
            Ok((view, now)) => (Ok((view, stamp)), now),
            Err(why) => (Err(why), backing),
        },
    };
    move_proof(direct_backing_survived(backing), claim, |view, stamp| watch_unwritten(view, now, stamp))
}

/// `cell_watch::unwritten_since` at the current map generation; the refusal's name on failure.
fn watch_unwritten(view: (u64, u64), backing: DirectBacking, stamp: u64) -> Result<(), &'static str> {
    crate::mem::cell_watch::unwritten_since(view, backing, stamp, crate::mem::MAP_GEN.load(Acquire)).map_err(|why| why.name())
}

/// Always-on counts of the depth moves (one relaxed add each; printed with the log lines below).
static MOVES_PROTECTED: AtomicU64 = AtomicU64::new(0);
static MOVES_WATCHED: AtomicU64 = AtomicU64::new(0);
static MOVES_UNPROVEN: AtomicU64 = AtomicU64::new(0);
static MOVES_NOT_KEPT: AtomicU64 = AtomicU64::new(0);
static MOVES_UNPREPARED: AtomicU64 = AtomicU64::new(0);
static MOVES_LOGGED: AtomicU64 = AtomicU64::new(0);
const MOVES_LOG_CAP: u64 = 24;

/// What the depth moves counted so far: kept protected, kept watched, kept unproven, unproven and not kept, departures not prepared.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu::native_frame) struct DepthMoveCounts {
    pub protected: u64,
    pub watched: u64,
    pub unproven: u64,
    pub not_kept: u64,
    pub unprepared: u64,
}

#[allow(dead_code)] // read by the census row of the live engine (a file outside this lane)
pub(in crate::gpu::native_frame) fn depth_move_counts() -> DepthMoveCounts {
    DepthMoveCounts {
        protected: MOVES_PROTECTED.load(Relaxed), watched: MOVES_WATCHED.load(Relaxed), unproven: MOVES_UNPROVEN.load(Relaxed),
        not_kept: MOVES_NOT_KEPT.load(Relaxed), unprepared: MOVES_UNPREPARED.load(Relaxed),
    }
}

/// One count by name and, for the first `MOVES_LOG_CAP` of all, one log line: `NFRAME LIVE <name> base=<owner> why=<word> <detail>`.
fn count_move(counter: &AtomicU64, name: &'static str, base: u64, why: &str, detail: impl FnOnce() -> String) {
    let total = counter.fetch_add(1, Relaxed) + 1;
    if MOVES_LOGGED.fetch_add(1, Relaxed) < MOVES_LOG_CAP {
        crate::info!("NFRAME LIVE {name} base={base:#x} why={why} total={total} {}", detail());
    }
}

#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct DepthMoves {
    saved: Vec<Scratch>,
    retired: Vec<Scratch>,
    uint_retired: Vec<depth_restore::UintScratch>,
    clear_producers: Vec<ClearProducer>,
    lost: Vec<(DsPlane, DirectBacking)>,
    bytes: u64,
    /// Per dense depth image (its base): `cell_watch::stamp` at its last whole GPU write (`note_depth_gpu_write`). No entry: no proof of a
    /// write the CPU did not follow.
    written: HashMap<u64, u64>,
}

struct ClearProducer {
    data: DirectBacking,
    htile: DirectBacking,
    plane: DsPlane,
    format: vk::Format,
    layout: depth_layout::PlaneLayout,
    layer: u32,
    generation: u64,
    writer: u64,
    word: u32,
    value: u32,
}

#[derive(Clone)]
struct Addressing {
    layout: Arc<NativeLayout>,
    plane_base: u64,
    unit_base: u64,
}

impl Addressing {
    fn at(&self, r: Rectangle, x: u32, y: u32, sample: u32, len: u64) -> Option<u64> {
        let address = sample_address(&self.layout, self.plane_base, r.level as usize, r.layer,
            u32::try_from(r.rect.offset.x).ok()?.checked_add(x)?,
            u32::try_from(r.rect.offset.y).ok()?.checked_add(y)?, sample)?;
        let offset = address.checked_sub(self.unit_base)?;
        (offset.checked_add(1 << self.layout.elem_log2)? <= len).then_some(offset)
    }

    fn matches(&self, source: Rectangle, dst: &Self, dest: Rectangle, samples: u32, len: u64) -> bool {
        if source.plane != dest.plane || source.rect.extent != dest.rect.extent || self.layout.elem_log2 != dst.layout.elem_log2 {
            return false;
        }
        // AddrLib HwlComputeSurfaceAddrFromCoordTiled includes block pitch,
        // slice XOR and fragment ordinal. Relative physical offsets must
        // match for every component before an equal-N logical image copy.
        (0..samples).all(|sample| (0..source.rect.extent.height).all(|y| (0..source.rect.extent.width).all(|x| {
            self.at(source, x, y, sample, len).zip(dst.at(dest, x, y, sample, len)).is_some_and(|(a, b)| a == b)
        })))
    }
}

fn sparse_addressing(e: &Entry, rec: &SparseRecord, part: Part, primary: DsPlane, r: Rectangle, p: depth_layout::PlaneLayout) -> Result<Addressing, &'static str> {
    let layout = if r.plane == primary { e.layout.as_ref().map_err(|e| e.name())? } else {
        &rec.stencil.as_ref().ok_or(r.plane.layout_error())?.layout
    };
    let layout = if e.samples > 1 { p.raw_msaa_layout(r.plane)? } else { layout.clone() };
    p.check_map_layout(r.plane, p.range().base, &layout, e.levels, e.layers)?;
    let backing = part_read_range(rec, part, primary, p, &layout)?;
    Ok(Addressing { layout: Arc::new(layout), plane_base: p.range().base, unit_base: backing.base })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum TileSource {
    Expanded,
    Clear(u32),
    Unproven(&'static str),
}

#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct MetadataCache {
    layers: HashMap<(u64, u64), Result<Vec<u8>, &'static str>>,
}

impl DepthMoves {
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn assert_cold(&self) {
        let Self { saved, retired, uint_retired, clear_producers, lost, bytes, written } = self;
        assert_eq!((saved.capacity(), retired.capacity(), uint_retired.capacity()), (0, 0, 0));
        assert_eq!((clear_producers.capacity(), lost.capacity(), *bytes, written.capacity()), (0, 0, 0, 0));
    }

    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn retired_count(&self) -> usize {
        self.retired.len()
    }

    pub(in crate::gpu::native_frame::images) fn is_empty(&self) -> bool {
        self.saved.is_empty() && self.retired.is_empty() && self.uint_retired.is_empty()
    }

    pub(in crate::gpu::native_frame::images) fn check_scratch_budget(&self, bytes: u64) -> Result<(), &'static str> {
        if self.bytes.checked_add(bytes).is_some_and(|total| total <= SCRATCH_BUDGET) {
            Ok(())
        } else {
            Err(SCRATCH_FULL)
        }
    }

    pub(in crate::gpu::native_frame::images) fn retire_uint(&mut self, scratch: depth_restore::UintScratch) {
        self.bytes += scratch.bytes;
        self.uint_retired.push(scratch);
    }

    /// The ledger's number at the last whole GPU write of dense depth image `base` (None: there is none to keep).
    pub(in crate::gpu::native_frame::images) fn set_written(&mut self, base: u64, stamp: Option<u64>) {
        match stamp {
            Some(stamp) => { self.written.insert(base, stamp); }
            None => { self.written.remove(&base); }
        }
    }

    pub(in crate::gpu::native_frame::images) fn written_stamp(&self, base: u64) -> Option<u64> {
        self.written.get(&base).copied()
    }

    /// Forgets the stamps of images the store no longer holds.
    pub(in crate::gpu::native_frame::images) fn retain_written(&mut self, held: impl Fn(u64) -> bool) {
        self.written.retain(|&base, _| held(base));
    }

    /// Lets go of what no longer holds. A copy whose writer is `Protected` stays while its allocation survives protected (as before). Any other
    /// copy (G487) stays while `unwritten_since` still proves its view unwritten, else for `UNPROVEN_KEEP_ROUNDS` rounds: its backing is matched
    /// only by the same allocation, so a stale copy is never restored over another one.
    fn expire(&mut self) {
        self.lost.retain(|&(_, backing)| direct_backing_survived(backing));
        let mut i = 0;
        while i < self.saved.len() {
            let item = &mut self.saved[i];
            let protected = direct_backing_survived(item.backing) && item.htile.is_none_or(direct_backing_survived);
            if protected || (item.proof.carried() && Self::still_held(item)) {
                i += 1;
            } else {
                self.retired.push(self.saved.swap_remove(i));
            }
        }
    }

    /// Whether a copy whose writer was not protected stays another round: its watch claim still holds, else it has not grown too old.
    fn still_held(item: &mut Scratch) -> bool {
        if let MoveProof::Watched { view, stamp } = item.proof {
            let now = |exposure| DirectBacking { exposure, ..item.backing };
            let held = [item.backing.exposure, item.backing.exposure.saturating_add(1)].into_iter()
                .any(|exposure| watch_unwritten(view, now(exposure), stamp).is_ok());
            if held { return true }
            item.proof = MoveProof::Unproven("watch_lost");
        }
        match next_age(item.age) {
            Some(age) => { item.age = age; true }
            None => false,
        }
    }

    pub(in crate::gpu::native_frame::images) fn finish(&mut self, changes: &[ImageChange]) {
        for change in changes.iter().filter(|c| c.depth_tracked) {
            let mut i = 0;
            while i < self.saved.len() {
                let item = &mut self.saved[i];
                if item.source != (Some(change.id), change.generation) {
                    i += 1;
                } else if change.refusal.is_some() {
                    self.retired.push(self.saved.swap_remove(i));
                } else {
                    item.confirmed = true;
                    i += 1;
                }
            }
        }
    }

    pub(in crate::gpu::native_frame::images) fn reap(&mut self, gate: &dyn RetireGate, placer: &memplace::SharedPlacer) {
        let mut i = 0;
        while i < self.retired.len() {
            let image = self.retired[i].image;
            if gate.passed(image) {
                gate.forget(image);
                let item = self.retired.swap_remove(i);
                self.bytes -= item.bytes;
                item.free(placer);
            } else {
                i += 1;
            }
        }
        let mut i = 0;
        while i < self.uint_retired.len() {
            let image = self.uint_retired[i].image;
            if gate.passed(image) {
                gate.forget(image);
                let item = self.uint_retired.swap_remove(i);
                self.bytes -= item.bytes;
                item.free(placer);
            } else {
                i += 1;
            }
        }
    }

    pub(in crate::gpu::native_frame::images) fn free(&mut self, placer: &memplace::SharedPlacer) {
        for item in self.saved.drain(..).chain(self.retired.drain(..)) {
            item.free(placer);
        }
        for item in self.uint_retired.drain(..) {
            item.free(placer);
        }
        self.bytes = 0;
    }
}

impl Scratch {
    fn free(self, placer: &memplace::SharedPlacer) {
        let c = ctx();
        unsafe {
            crate::gpu::native_frame::bindless::destroy_owned_image(&c.device, self.image);
            if !placer.release_on(c, self.image) {
                c.device.free_memory(self.memory, None);
            }
        }
    }
}

fn pattern(e: &Entry, rec: &dyn Recorder, r: Rectangle) -> Result<Option<Held>, &'static str> {
    if e.samples == 1 {
        return Ok(None);
    }
    let p = rec.depth_image_initial(e.image).ok_or(name::IMAGE_DEPTH_LOCATIONS)?;
    if rec.depth_pattern_check(e.image, r.subresources(), p, ClearEvidence::PendingUnproven)?.is_some() {
        return Err(name::IMAGE_DEPTH_LOCATIONS);
    }
    Ok(Some(p))
}

type MapStage = (vk::Buffer, vk::DeviceMemory, *mut u8);

#[inline(always)]
fn decide_map_upload<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, c: &crate::gpu::vk::Ctx,
    size: u64,
) -> Result<MapStage, &'static str> {
    match c.host_buffer(size, vk::BufferUsageFlags::TRANSFER_SRC) {
        Ok(stage) => rdna::decide!(P, evaluation, "image.sparse.depth_map_upload.allocated", Ok(stage)),
        Err(_) => rdna::decide!(P, evaluation, "image.sparse.depth_map_upload.failed", Err(name::IMAGE_UPLOAD)),
    }
}

#[inline(always)]
fn take_map_upload<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, c: &crate::gpu::vk::Ctx,
    size: u64,
) -> Result<MapStage, &'static str> {
    let staging = decide_map_upload(evaluation, c, size);
    rdna::consume_decision!(P, evaluation, "image.sparse.depth_map_upload.consume", staging)
}

fn decide_map_copy<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, rec: &mut dyn Recorder,
    c: &crate::gpu::vk::Ctx, image: vk::Image, aspects: vk::ImageAspectFlags,
    buffer: vk::Buffer, transfers: &[vk::BufferImageCopy],
) -> Result<(), &'static str> {
    rec.image_use(image, aspects, Use::TransferDst);
    let cmd = rec.cmd();
    if let Some(why) = rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(SOURCE_UNPROVEN)) {
        return rdna::decide!(P, evaluation, "image.sparse.depth_map_copy.command", Err(why));
    }
    unsafe { c.device.cmd_copy_buffer_to_image(cmd, buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, transfers) };
    rdna::decide!(P, evaluation, "image.sparse.depth_map_copy.recorded", Ok(()))
}

#[inline(always)]
fn take_map_copy<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, rec: &mut dyn Recorder,
    c: &crate::gpu::vk::Ctx, image: vk::Image, aspects: vk::ImageAspectFlags,
    buffer: vk::Buffer, transfers: &[vk::BufferImageCopy],
) -> Result<(), &'static str> {
    let result = decide_map_copy(evaluation, rec, c, image, aspects, buffer, transfers);
    rdna::consume_decision!(P, evaluation, "image.sparse.depth_map_copy.consume", result)
}

pub(in crate::gpu::native_frame::images) const HTILE_PENDING_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg", owner: "images/sparse/depth_remap.rs::restore_single_sample_htile",
    check: "image.depth.pending_htile_fill", part: "0", prerequisite: "HTILE range and pending writes",
};

#[inline(always)]
fn decide_pending_htile<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    fills: &metaclear::Pending, range: GuestRange,
) -> bool {
    match fills.find(range.base, range.base + range.len) {
        metaclear::Found::None => rdna::decide!(P, evaluation, "image.depth.pending_htile.no_fill", false),
        metaclear::Found::Partial(_) => rdna::decide!(P, evaluation, "image.depth.pending_htile.partial", true),
        metaclear::Found::Whole(_) => rdna::decide!(P, evaluation, "image.depth.pending_htile.whole", true),
    }
}

#[inline(always)]
fn take_pending_htile<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    fills: &metaclear::Pending, range: GuestRange,
) -> bool {
    let pending = decide_pending_htile(evaluation, fills, range);
    rdna::consume_decision!(P, evaluation, "image.depth.pending_htile.consume", pending)
}

pub(in crate::gpu::native_frame::images) const FORWARD_SINGLE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    check: "forward:single_sample_sources", part: "0|1",
    prerequisite: "per applicable plane and layer", ..HTILE_PENDING_ROW
};

pub(in crate::gpu::native_frame::images) const SINGLE_INGEST_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    check: "image.depth.single_sample_ingest", part: "0|1",
    prerequisite: "known raw layout and region or a pending metadata encoding", ..HTILE_PENDING_ROW
};

#[inline(always)]
fn decide_single_completion<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    incoming: &Incoming, before: usize,
) -> bool {
    if incoming.refused.len() == before {
        rdna::decide!(P, evaluation, "image.depth.single_completion.complete", true)
    } else {
        rdna::decide!(P, evaluation, "image.depth.single_completion.refused", false)
    }
}

#[inline(always)]
fn take_single_completion<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    incoming: &Incoming, before: usize,
) -> bool {
    let complete = decide_single_completion(evaluation, incoming, before);
    rdna::consume_decision!(P, evaluation, "image.depth.single_completion.consume", complete)
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame::images) enum SingleIngest {
    Raw,
    Clear(u32),
    Refuse(&'static str),
}

#[inline(always)]
fn decide_single_ingest<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    source: TileSource,
) -> SingleIngest {
    match source {
        TileSource::Expanded => rdna::decide!(P, evaluation, "image.depth.single_ingest.raw", SingleIngest::Raw),
        TileSource::Clear(value) => rdna::decide!(P, evaluation, "image.depth.single_ingest.clear", SingleIngest::Clear(value)),
        TileSource::Unproven(why) => rdna::decide!(P, evaluation, "image.depth.single_ingest.refused", SingleIngest::Refuse(why)),
    }
}

#[inline(always)]
fn take_single_ingest<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    source: TileSource,
) -> SingleIngest {
    let source = decide_single_ingest(evaluation, source);
    rdna::consume_decision!(P, evaluation, "image.depth.single_ingest.consume", source)
}

pub(in crate::gpu::native_frame::images) const REFUSED_REGIONS_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/sparse/depth_remap.rs::apply_incoming", check: "image.sparse.apply_refused_regions",
    part: "0", prerequisite: "incoming refused regions and still-held images", ..HTILE_PENDING_ROW
};

#[inline(always)]
fn decide_refused_regions<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    refused: Vec<(Rectangle, &'static str)>,
) -> Option<Vec<(Rectangle, &'static str)>> {
    if refused.is_empty() {
        rdna::decide!(P, evaluation, "image.sparse.refused_regions.none", None)
    } else {
        rdna::decide!(P, evaluation, "image.sparse.refused_regions.present", Some(refused))
    }
}

#[inline(always)]
fn take_refused_regions<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    refused: Vec<(Rectangle, &'static str)>,
) -> Option<Vec<(Rectangle, &'static str)>> {
    let refused = decide_refused_regions(evaluation, refused);
    rdna::consume_decision!(P, evaluation, "image.sparse.refused_regions.consume", refused)
}

/// Whether an HTILE fill is pending over the range, taken where the executed-write index names the writer of the metadata bytes.
#[inline(always)]
pub(in crate::gpu::native_frame::images) fn select_pending_htile<D: ImageDiagnostics>(
    diag: &D, rec: &dyn Recorder, fills: &metaclear::Pending, range: GuestRange,
) -> bool {
    w::with_image_writer(diag, Some(rec), HTILE_PENDING_ROW, range, ReadVersion::Ordered(Resource::Buffer),
        |evaluation| match evaluation {
            Some(evaluation) => take_pending_htile(evaluation, fills, range),
            None => take_pending_htile(&mut Evaluation::<SealOff>::off(), fills, range),
        })
}

/// Whether every region of the layer was ingested, taken where the executed-write index names the writer of the plane bytes.
#[inline(always)]
pub(in crate::gpu::native_frame::images) fn select_single_completion<D: ImageDiagnostics>(
    diag: &D, rec: &dyn Recorder, range: Option<GuestRange>, upload: &Incoming, before: usize,
) -> bool {
    match range {
        Some(range) if D::WHAT_IF => w::with_image_writer(diag, Some(rec), FORWARD_SINGLE_ROW, range,
            ReadVersion::Ordered(Resource::Buffer), |evaluation| match evaluation {
                Some(evaluation) => take_single_completion(evaluation, upload, before),
                None => take_single_completion(&mut Evaluation::<SealOff>::off(), upload, before),
            }),
        _ => take_single_completion(&mut Evaluation::<SealOff>::off(), upload, before),
    }
}

/// How one region of the layer is ingested, taken where the executed-write index names the writer of the bytes it reads.
#[inline(always)]
pub(in crate::gpu::native_frame::images) fn select_single_ingest<D: ImageDiagnostics>(
    diag: &D, rec: Option<&dyn Recorder>, range: Option<GuestRange>, source: TileSource,
) -> SingleIngest {
    match range {
        Some(range) if D::WHAT_IF && rec.is_some() => w::with_image_writer(diag, rec, SINGLE_INGEST_ROW, range,
            ReadVersion::Ordered(Resource::Buffer), |evaluation| match evaluation {
                Some(evaluation) => take_single_ingest(evaluation, source),
                None => take_single_ingest(&mut Evaluation::<SealOff>::off(), source),
            }),
        _ => take_single_ingest(&mut Evaluation::<SealOff>::off(), source),
    }
}

/// The regions the incoming ingest refused, taken where the executed-write index names the writer of the held image's bytes.
#[inline(always)]
pub(in crate::gpu::native_frame::images) fn select_refused_regions<D: ImageDiagnostics>(
    diag: &D, rec: &dyn Recorder, span: Option<GuestRange>, refused: Vec<(Rectangle, &'static str)>,
) -> Option<Vec<(Rectangle, &'static str)>> {
    match span {
        Some(span) if D::WHAT_IF => w::with_image_writer(diag, Some(rec), REFUSED_REGIONS_ROW, span,
            ReadVersion::Ordered(Resource::Buffer), |evaluation| match evaluation {
                Some(evaluation) => take_refused_regions(evaluation, refused),
                None => take_refused_regions(&mut Evaluation::<SealOff>::off(), refused),
            }),
        _ => take_refused_regions(&mut Evaluation::<SealOff>::off(), refused),
    }
}


#[inline(always)]
fn decide_single_state<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    entry: &'a Entry,
) -> Option<(&'a depth_layout::DepthContents, DepthLayout)> {
    match (&entry.depth_contents, entry.depth_layout) {
        (Some(contents), Some(proof)) => rdna::decide!(P, evaluation, "image.depth.restore.single_state.ready", Some((&**contents, proof))),
        (None, _) => rdna::decide!(P, evaluation, "image.depth.restore.single_state.no_contents", None),
        (_, None) => rdna::decide!(P, evaluation, "image.depth.restore.single_state.no_layout", None),
    }
}

#[inline(always)]
pub(in crate::gpu::native_frame::images) fn take_single_state<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    entry: &'a Entry,
) -> Option<(&'a depth_layout::DepthContents, DepthLayout)> {
    let state = decide_single_state(evaluation, entry);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.single_state.consume", state)
}

impl<D: crate::gpu::native_frame::images::ImageDiagnostics> NativeImages<D> {
    pub(in crate::gpu::native_frame::images) fn remember_htile_clear(
        &mut self, base: u64, layers: (u32, u32), clear: metaclear::DepthClear, fill: metaclear::MetaFill,
    ) {
        // A previously recorded word alone survives neither a later
        // writer nor a different allocation behind the same VA.
        let Some(e) = self.active.surfaces.get(&base) else { return };
        let Some(layout) = e.depth_layout else { return };
        let writer = self.stand.epoch;
        let generation = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
        self.depth_bindings.depth_moves.clear_producers.retain(|p| p.writer == writer);
        for (which, value) in [(DsPlane::Depth, Some(clear.depth.to_bits())), (DsPlane::Stencil, clear.stencil)] {
            let (Ok(p), Some(value)) = (layout.plane(which), value) else { continue };
            for layer in layers.0..layers.0 + layers.1 {
                let (Some(data), Ok(Some((htile, _)))) = (p.layer_range(layer), p.raw_metadata(layer)) else { continue };
                if htile.base < fill.lo || htile.base + htile.len > fill.hi { continue }
                let Some(data) = current_backing(data) else { continue };
                let Some(htile) = current_backing(htile) else { continue };
                if crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire) != generation { return }
                self.depth_bindings.depth_moves.clear_producers.push(ClearProducer {
                    data, htile, plane: which, format: e.format, layout: p, layer, generation, writer,
                    word: fill.word, value,
                });
            }
        }
    }

    pub(in crate::gpu::native_frame::images) fn htile_regions(
        &self, arena: &dyn Arena, cache: &mut MetadataCache, p: depth_layout::PlaneLayout,
        format: vk::Format, which: DsPlane, size: (u32, u32), samples: u32, layer: u32, rect: vk::Rect2D,
    ) -> Result<Vec<(vk::Rect2D, TileSource)>, &'static str> {
        let Some((range, tiled_stencil)) = p.raw_metadata(layer)? else {
            return Ok(vec![(rect, TileSource::Expanded)]);
        };
        let generation = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
        let matches = |s: &ClearProducer| s.plane == which && s.format == format && s.layer == layer
            && s.layout == p && s.writer == self.stand.epoch && s.generation <= generation;
        let mut payload = None;
        for s in self.depth_bindings.depth_moves.clear_producers.iter().filter(|s| matches(s)) {
            if current_backing(range).is_some_and(|now| now == s.htile || same_allocation(s.htile, now))
                && p.layer_range(layer).and_then(current_backing).is_some_and(|now| now == s.data || same_allocation(s.data, now))
                && crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire) == generation
            {
                let proven = (s.word, s.value);
                if payload.is_some_and(|before| before != proven) {
                    self.trace_depth_failure("map_htile_conflicting_clear", false, || {
                        format!("owner={:#x} plane={which:?} layer={layer} metadata={range:x?} generation={generation}", p.range().base)
                    });
                    return Err(CLEAR_VALUE_UNPROVEN);
                }
                payload = Some(proven);
            }
        }
        // CP fill evidence can prove a clear when there is no readable host
        // texel array. Any later image/metadata write changes the writer epoch.
        if let Some((word, value)) = payload {
            return Ok(vec![(rect, classify_tile(word, which, tiled_stencil, Some((word, value))))]);
        }
        let bytes = cache.layers.entry((range.base, range.len)).or_insert_with(|| {
            if self.refills.meta.find(range.base, range.base + range.len) != metaclear::Found::None {
                self.note_guest_compressed("remap_htile_fill_pending", range.base, Some(range));
                return Err(name::IMAGE_GUEST_BYTES_COMPRESSED);
            }
            self.raw_source_check(arena, range).map_err(|_| {
                self.note_guest_compressed("remap_raw_source_unproven", range.base, Some(range));
                name::IMAGE_GUEST_BYTES_COMPRESSED
            })?;
            let mut bytes = Vec::new();
            let len = usize::try_from(range.len).map_err(|_| metaclear::name::EXTENT_UNPROVEN)?;
            bytes.try_reserve_exact(len).map_err(|_| name::IMAGE_UPLOAD)?;
            bytes.resize(len, 0);
            arena.read(range, &mut bytes)?;
            Ok(bytes)
        });
        classify_regions(bytes.as_ref().map_err(|&e| e)?, which, tiled_stencil, size, samples, layer, rect)
    }

    // A growth can copy a current prefix and still need captured depth in the suffix.
    // Consult packed texels only for a whole missing layer, never to replace a newer
    // write, an unreadable partial region or a pending guest metadata clear.
    fn saved_growth_depth<'a>(&self, arena: &'a dyn Arena, p: &Plan, e: &Entry, layer: u32)
        -> Option<(&'a [u8], bool)>
    {
        if p.skip_layers == 0 || p.made != Made::Depth || p.levels != 1 || p.samples != 1
            || e.sparse.is_some() || e.dense.is_some() || !upload::saved_kind_ok(arena.save_hole_at(p.base), &["target_depth"])
        {
            return None;
        }
        let plane = p.depth_layout?.plane(DsPlane::Depth).ok()?;
        let data = plane.layer_range(layer)?;
        let meta = plane.htile_layers((layer, 1))?;
        for range in [data, meta] {
            let end = range.base.checked_add(range.len)?;
            if self.contents.ledger.homes.has_skipped_writer(range.base, end)
                || self.refills.voided.overlaps(range.base, end)
                || self.contents.session_written_ranges.overlaps(range.base, end)
                || arena.gpu_image_dirty(range) || arena.non_resident(range)
                || self.fill_over(range.base, end).is_some()
            { return None; }
        }
        let choice = depth_layout::select_saved_range(arena, p, DsPlane::Depth,
            &|| self.transfer_caps(), None, Some(layer)).ok()??;
        Some((depth_layout::packed_level(choice.texels, layer, 0)?, choice.from_consumer))
    }

    pub(in crate::gpu::native_frame::images) fn restore_single_sample_htile(&mut self, io: &mut Io<'_>, p: &Plan, e: &mut Entry) {
        use crate::gpu::native_frame::issue::allwhy::what_if::{Outcome, wifimg as w};
        let state = w::with_image_evaluation(&self.contents.ledger.diagnostics, SINGLE_STATE, SINGLE_STATE.prerequisite,
            |eval| take_single_state(eval, e),
            || take_single_state(&mut Evaluation::<SealOff>::off(), e));
        let Some((contents, proof)) = state else { return };

        let mut upload = Incoming::default();
        let mut cache = MetadataCache::default();
        let mut completed = Vec::new();
        let mut saved_consumer = false;
        let mut previous_saved: Option<usize> = None;
        let rect = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: e.width, height: e.height } };
        for which in [DsPlane::Depth, DsPlane::Stencil] {
            let Ok(plane) = proof.plane(which) else { continue };
            if !contents.missing(which, (p.skip_layers, p.layers - p.skip_layers)) { continue }
            for layer in p.skip_layers..p.layers {
                if !contents.missing(which, (layer, 1)) { continue }
                let r = Rectangle { plane: which, layer, level: 0, rect };
                let result = (|| {
                    let layout = plane.raw_db_layout_with(&self.contents.ledger.diagnostics, which, false)?;
                    if !plane.is_plain() && e.levels != 1 { return Err(metaclear::name::EXTENT_UNPROVEN) }
                    // The DB bind consumes pending fills using the register payload
                    // and slice coverage. Frame-start ingestion only handles already
                    // proved producers or raw words without a pending fill.
                    if let Some((range, _)) = plane.raw_metadata(layer)? {
                        let pending = select_pending_htile(&self.contents.ledger.diagnostics, &*io.rec, &self.refills.meta, range);
                        if pending {
                            return Ok(());
                        }
                    }
                    let before = upload.refused.len();
                    let jobs = (upload.transfers.len(), upload.clears.len());
                    self.ingest_incoming(io.arena, &mut cache, &mut upload, e, plane, &layout, r,
                        (e.width, e.height), 1, Some(&*io.rec))?;
                    if which == DsPlane::Depth && upload.refused.len() == before + 1
                        && upload.refused[before].1 == hole::ARENA_GAP && upload.refused[before].0.rect == rect
                        && jobs == (upload.transfers.len(), upload.clears.len())
                        && let Some((bytes, consumer)) = self.saved_growth_depth(io.arena, p, e, layer)
                        && io.rec.graphics_for(e.aspect)
                    {
                        // Identical layers may read the same staging bytes. The destinations
                        // remain distinct and are committed only after the batch succeeds.
                        let at = if let Some(at) = previous_saved.filter(|&at| upload.staged[at..].starts_with(bytes)) {
                            at
                        } else {
                            let start = upload.staged.len();
                            let at = start.checked_next_multiple_of(upload::STAGE_ALIGN).ok_or(name::IMAGE_UPLOAD)?;
                            let end = at.checked_add(bytes.len()).ok_or(name::IMAGE_UPLOAD)?;
                            upload.staged.try_reserve(end - start).map_err(|_| name::IMAGE_UPLOAD)?;
                            upload.staged.resize(at, 0);
                            upload.staged.extend_from_slice(bytes);
                            at
                        };
                        let copy = r.copy(false);
                        upload.transfers.push(vk::BufferImageCopy::default().buffer_offset(at as u64)
                            .image_subresource(copy.dst_subresource).image_offset(copy.dst_offset).image_extent(copy.extent));
                        previous_saved = Some(at);
                        saved_consumer |= consumer;
                        upload.refused.pop();
                    }
                    let complete = select_single_completion(&self.contents.ledger.diagnostics, &*io.rec,
                        plane.layer_range(layer), &upload, before);
                    if complete {
                        completed.push((layer, plane_aspect(which)));
                    }
                    Ok(())
                })();
                self.contents.ledger.diagnostics.what_if(|v| v.result(w::DEPTH_RESTORE_SOURCE, which as u8, &result, Some(u64::from(layer))));
                if let Err(why) = result { upload.refused.push((r, why)); }
            }
        }
        use crate::gpu::native_frame::issue::allwhy::{ImageResult, ImageStage};
        self.contents.ledger.diagnostics.record(|out| {
            for &(region, why) in &upload.refused {
                out.image_finding(ImageStage::DepthRestoreSource, Some(depth_restore::depth_region(p, e, region)), ImageResult::Failed(why));
            }
        });
        let record = (|| {
            if !upload.transfers.is_empty() {
                let result = super::dense::check_map_copy_queue(e.aspect, io.rec.graphics_for(e.aspect)).and_then(|()| {
                    self.upload_single_sample_remap(io, e.image, e.aspect, &upload.staged, &upload.transfers, SINGLE_BATCH)
                });
                if let Err(why) = result {
                    if D::ENABLED { self.observe_clear_inputs(p, e, &upload.clears); }
                    self.contents.ledger.diagnostics.record(|out| {
                        let region = Some(depth_restore::depth_batch_region(p, e));
                        out.image_finding(ImageStage::DepthRestoreCpu, region, ImageResult::Failed(why));
                        if !upload.clears.is_empty() {
                            out.image_finding(ImageStage::DepthRestoreClear, region, ImageResult::Blocked(ImageStage::DepthRestoreCpu));
                        }
                    });
                    return Err(why);
                }
            }
            let result = depth_restore::record_clear_regions_with(&self.contents.ledger.diagnostics, SINGLE_BATCH,
                io.rec, e, p.base, &upload.clears, None);
            if D::ENABLED && result.is_err() { self.observe_clear_inputs(p, e, &upload.clears); }
            self.observe_image_result(ImageStage::DepthRestoreClear, &result, || Some(depth_restore::depth_batch_region(p, e)));
            result
        })();
        if let Err(why) = record {
            e.pending.push(why.into());
            return;
        }
        if saved_consumer && self.census_on() { self.frame_census.saved_layout_from_consumer += 1; }
        let contents = e.depth_contents.as_mut().unwrap();
        for (layer, aspect) in completed { contents.clear((layer, 1), aspect); }
        let layers = (p.skip_layers, p.layers - p.skip_layers);
        let depth_missing = contents.missing(DsPlane::Depth, layers);
        e.stencil_hole = contents.missing(DsPlane::Stencil, layers);
        if !depth_missing {
            e.metadata = false;
            e.pending.retain(|n| !matches!(n.as_str(), name::TARGET_HTILE | "target_depth"));
        }
        if !e.stencil_hole { e.pending.retain(|n| n != name::TARGET_STENCIL); }
        e.created_holes = depth_missing || e.stencil_hole || !e.pending.is_empty();
        for (_, why) in upload.refused {
            if !e.pending.iter().any(|n| n == why) {
                // Preserve the original reason and the per-region findings. A pre-existing
                // whole-image gap must keep its scope even if a layer also failed here.
                if why == hole::ARENA_GAP { contents.restore_gap_only = true; }
                e.pending.push(why.into());
            }
        }
    }

    pub(in crate::gpu::native_frame) fn preserve_depth_remap(&mut self, io: &mut Io<'_>, change: &ImageChange) -> bool {
        self.depth_bindings.depth_moves.expire();
        let Some(base) = self.active.surfaces.iter().find_map(|(&base, e)| (e.sparse == Some(change.id) && e.image == change.image).then_some(base)) else {
            return false;
        };
        let mut saved = false;
        for delta in &change.depth {
            let setup = (|| {
                let e = self.active.surfaces.get(&base).ok_or(SOURCE_UNPROVEN)?;
                let r = self.sparse.records.get(&change.id).ok_or(SOURCE_UNPROVEN)?;
                let primary = DsPlane::of_aspect(super::dense::copy_aspect(e.format, e.aspect)).ok_or(SOURCE_UNPROVEN)?;
                Ok::<_, &'static str>((primary, part_rectangles(r, delta.part, primary)?))
            })();
            let Ok((primary, rects)) = setup else { continue };
            for r in rects {
                let Some(old) = backing_for(delta.part, r.plane, primary, delta.old) else { continue };
                let incoming = backing_for(delta.part, r.plane, primary, delta.incoming);
                if (incoming == Some(old) || incoming.is_some_and(|new| same_allocation(old, new))) && !delta.metadata_replaced
                    || !direct_backing_survived(old)
                {
                    continue;
                }
                let prepared = (|| {
                    let e = &self.active.surfaces[&base];
                    let plane = e.checked_plane(r.plane, e.image, (r.level, 1), (r.layer, 1))?;
                    let rec = self.sparse.records.get(&change.id).ok_or(SOURCE_UNPROVEN)?;
                    let addressing = sparse_addressing(e, rec, delta.part, primary, r, plane)?;
                    Ok::<_, &'static str>((addressing, if plane.is_plain() { None } else { delta.old.htile }))
                })();
                let result = prepared.and_then(|(addressing, htile)| {
                    self.preserve_rectangle(io, base, old, htile, r, addressing, (Some(change.id), change.generation), MoveProof::Protected)
                });
                if let Err(why) = result {
                    self.depth_bindings.depth_moves.lost.push((r.plane, old));
                    if why == SCRATCH_FULL {
                        io.holes.hole(Hole::new(why, base));
                    }
                } else {
                    saved = true;
                }
            }
        }
        saved
    }

    fn preserve_rectangle(
        &mut self, io: &mut Io<'_>, base: u64, backing: DirectBacking, htile: Option<DirectBacking>, region: Rectangle,
        addressing: Addressing, transaction: (Option<super::SparseId>, u64), proof: MoveProof,
    ) -> Result<(), &'static str> {
        let e = &self.active.surfaces[&base];
        let plane = e.checked_plane(region.plane, e.image, (region.level, 1), (region.layer, 1))?;
        // A protected move still needs its HTILE protected. A carried one (G487) copies the GPU's depth anyway: the HTILE only proves how guest bytes
        // are to be read, and the copy reads none.
        if !plane.is_plain() && !proof.carried() && !htile.is_some_and(direct_backing_survived) {
            return Err(SOURCE_UNPROVEN);
        }
        let range = plane.layer_range(region.layer).ok_or(region.plane.layout_error())?;
        let sub = (region.layer, 1);
        if e.stale || io.arena.gpu_written(range) || self.refill_view_owed(base, (region.level, region.level), sub)
            || self.contents.ledger.homes.has_skipped_writer(range.base, range.base + range.len)
            || e.depth_contents.as_ref().is_some_and(|c| c.missing(region.plane, sub))
        {
            return Err(SOURCE_UNPROVEN);
        }
        if region.plane == DsPlane::Depth && !plane.is_plain() {
            // `--run-all` (`stand.on`), owner G271: bytes a refused or tainted writer owes (an HTILE or a level one owes) are kept as the
            // image holds them and the read is a taint (`remap_source_owed`); strict keeps the refusal. Live carry (`stand.carry`, G487) does the same.
            if self.held_depth_texels(e, base, range, (region.level, 1), sub, self.stand.on || self.stand.carry)? {
                self.owe_read("remap_source_owed", base);
            }
        } else {
            if region.plane == DsPlane::Stencil {
                e.check_stencil_read(io.arena, e.image, (region.level, 1), sub)?;
            }
            if let Some(meta) = plane.htile_layers(sub) {
                if io.arena.gpu_written(meta) || self.refills.meta.find(meta.base, meta.base + meta.len) != metaclear::Found::None
                    || self.contents.ledger.homes.has_skipped_writer(meta.base, meta.base + meta.len)
                {
                    return Err(SOURCE_UNPROVEN);
                }
            }
            if self.contents.ledger.unproven_of(base, range.base, region.level, region.level, sub, e.holes_for_plane(region.plane, sub), e.incomplete).is_some() {
                return Err(SOURCE_UNPROVEN);
            }
        }
        super::dense::check_map_copy_queue(e.aspect, io.rec.graphics_for(e.aspect))?;
        let pattern = pattern(e, io.rec, region)?;
        // A 2x2 pattern is anchored at absolute framebuffer coordinates.
        if pattern.is_some_and(|p| p.1 && (region.rect.offset.x | region.rect.offset.y) & 1 != 0) {
            return Err(name::IMAGE_DEPTH_LOCATIONS);
        }
        let spec = createinfo::CreateSpec {
            flags: msaaimg::create_flags(true, false, e.locations), image_type: vk::ImageType::TYPE_2D, format: e.format,
            extent: region.copy(true).extent, mip_levels: 1, array_layers: 1, samples: vk::SampleCountFlags::from_raw(e.samples),
            tiling: vk::ImageTiling::OPTIMAL, usage: msaaimg::usage_ms(true, false, false),
            initial_layout: vk::ImageLayout::UNDEFINED, cube_ok: false,
        };
        let (source, aspects, format, samples, custom) = (e.image, e.aspect, e.format, e.samples, e.locations);
        let logical_bytes: u64 = [vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL]
            .into_iter().filter_map(|a| format_table::aspect_bytes(format, a)).map(u64::from).sum();
        let bytes = (u64::from(spec.extent.width) * u64::from(spec.extent.height) * u64::from(samples) * logical_bytes).next_multiple_of(65536);
        self.depth_bindings.depth_moves.check_scratch_budget(bytes)?;
        let sharing = self.sharing_for_new_image();
        let (image, memory) = self.make_image(&spec, None, &sharing)?;
        let bytes = self.active.placer.placed_of(&[image])[0].expect("make_image placed scratch").size;
        let scratch = Scratch { image, memory, bytes, backing, htile, region, format, aspects, samples,
            addressing, pattern, source: transaction, confirmed: transaction.0.is_none(), proof, age: 0 };
        if self.depth_bindings.depth_moves.bytes.checked_add(bytes).is_none_or(|total| total > SCRATCH_BUDGET) {
            scratch.free(&self.active.placer);
            return Err(SCRATCH_FULL);
        }
        let dst = Subresources { mip: 0, levels: 1, layer: 0, layers: 1 };
        if samples > 1 {
            io.rec.depth_image_created(image, dst, custom, pattern);
        }
        // Vulkan vkCmdCopyImage VUID 00136: "The sample count of srcImage and
        // dstImage must match". The recorder transitions the driver's image
        // (RADV radv_handle_depth_image_transition), not the guest HTILE.
        io.rec.image_use(source, aspects, Use::TransferSrc);
        io.rec.image_use(image, aspects, Use::TransferDst);
        let cmd = io.rec.cmd();
        self.depth_bindings.depth_moves.bytes += bytes;
        if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(SOURCE_UNPROVEN)) {
            self.depth_bindings.depth_moves.retired.push(scratch);
            return Err(why);
        }
        unsafe { ctx().device.cmd_copy_image(cmd, source, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region.copy(true)]) };
        if let Some(p) = pattern {
            io.rec.depth_image_rendered(image, dst, p, region.layers(true).aspect_mask);
        }
        self.depth_bindings.depth_moves.saved.push(scratch);
        Ok(())
    }

    pub(in crate::gpu::native_frame) fn abandon_unsubmitted_depth_remaps(&mut self) {
        self.depth_bindings.depth_moves.retired.append(&mut self.depth_bindings.depth_moves.saved);
    }

    pub(super) fn remap_depth(&mut self, io: &mut Io<'_>, base: u64, change: &ImageChange) -> Result<(), &'static str> {
        let result = self.remap_depth_parts(io, base, change);
        if result == Err(SOURCE_UNPROVEN) {
            self.trace_depth_failure("map_remap_unproven", false, || {
                let held = self.active.surfaces.get(&base).map(|e| (e.image == change.image, e.samples, e.sparse.is_some()));
                format!("owner={base:#x} generation={} map_gen_now={} mapped={} unmapped={} deltas={} record={} held_same_image_samples_sparse={held:?}",
                    change.generation, crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire),
                    change.mapped.len(), change.unmapped.len(), change.depth.len(), self.sparse.records.get(&change.id).is_some())
            });
        }
        result
    }

    fn remap_depth_parts(&mut self, io: &mut Io<'_>, base: u64, change: &ImageChange) -> Result<(), &'static str> {
        if let Some(why) = change.refusal {
            return Err(why);
        }
        let e = self.active.surfaces.get(&base).ok_or(SOURCE_UNPROVEN)?;
        let primary = DsPlane::of_aspect(super::dense::copy_aspect(e.format, e.aspect)).ok_or(SOURCE_UNPROVEN)?;
        let rec = self.sparse.records.get(&change.id).ok_or(SOURCE_UNPROVEN)?;
        if e.image != change.image || (change.depth.is_empty() && change.generation != 0 && change.mapped.is_empty() && change.unmapped.is_empty()) {
            return Err(SOURCE_UNPROVEN);
        }
        let mut upload = Incoming::default();
        let mut copies = Vec::new();
        let mut htile = MetadataCache::default();
        for &part in &change.mapped {
            if matches!(part, Part::Meta(_)) { continue }
            let backing = change.depth.iter().find(|d| d.part == part).ok_or(SOURCE_UNPROVEN)?;
            for r in part_rectangles(rec, part, primary)? {
                let old = backing_for(part, r.plane, primary, backing.old);
                let incoming = backing_for(part, r.plane, primary, backing.incoming);
                let plane = e.checked_plane(r.plane, change.image, (r.level, 1), (r.layer, 1))?;
                let changed_meta = !plane.is_plain() && backing.metadata_replaced;
                if !changed_meta && incoming.is_some_and(|new| {
                    old == incoming || old.is_some_and(|old| same_allocation(old, new) && direct_backing_current(new))
                }) {
                    // The binder kept the engine-owned page. Neither the
                    // component's backing nor its interpretation changed.
                    continue;
                }
                let addressing = sparse_addressing(e, rec, part, primary, r, plane)?;
                let saved_copy = incoming.map(|data| {
                    let meta = if plane.is_plain() { None } else { backing.incoming.htile };
                    self.select_preserved(io, e, data, meta, r, &addressing)
                }).transpose();
                match saved_copy {
                    Ok(Some(Some(index))) => {
                        copies.push((index, r));
                        continue;
                    }
                    Err(why) => {
                        upload.refused.push((r, why));
                        continue;
                    }
                    Ok(_) => {}
                }
                let mip = addressing.layout.mips.get(r.level as usize).ok_or(r.plane.layout_error())?;
                self.ingest_incoming(io.arena, &mut htile, &mut upload, e, plane, &addressing.layout, r,
                    (mip.texel_w, mip.texel_h), all_samples(e.samples), None)?;
            }
        }
        // A concurrent mutation of this image's own memory invalidates the preflight before any write. The map clock is global: a
        // change elsewhere leaves the feed's backings and the bytes read as they were, so every change since the stamp is read from the
        // exact log and must miss the planes and HTILE.
        let ranges: Vec<(u64, u64)> = e.backing_ranges().collect();
        let hold = live_map_hold(change.generation, &ranges);
        if hold != MapHold::Held {
            self.trace_depth_failure("map_remap_moved", false, || {
                format!("owner={base:#x} stamp={} map_gen_now={} ranges={ranges:x?} hold={hold:x?}", change.generation,
                    crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire))
            });
            return Err(SOURCE_UNPROVEN);
        }
        let (image, aspects) = (e.image, e.aspect);
        if !copies.is_empty() {
            super::dense::check_map_copy_queue(aspects, io.rec.graphics_for(aspects))?;
        }
        self.apply_incoming(io, base, image, aspects, upload)?;
        self.copy_preserved_rectangles(io, image, aspects, &copies)?;
        self.commit_depth_residency(io.arena, base, change);
        Ok(())
    }

    fn select_preserved(
        &self, io: &Io<'_>, e: &Entry, data: DirectBacking, htile: Option<DirectBacking>,
        r: Rectangle, addressing: &Addressing,
    ) -> Result<Option<usize>, &'static str> {
        let mut exists = false;
        let mut candidate = None;
        for (i, src) in self.depth_bindings.depth_moves.saved.iter().enumerate() {
            if src.region.plane != r.plane || (src.backing != data && !same_allocation(src.backing, data)) { continue }
            exists = true;
            let meta_matches = match (src.htile, htile) {
                (None, None) => true,
                // A copy kept without a protected writer (G487) is restored whatever the destination's writer proof: the HTILE only says how guest
                // bytes would be read, and the copy is the GPU's own depth.
                (Some(old), Some(now)) => (old == now || same_allocation(old, now)) && (src.proof.carried() || direct_backing_current(now)),
                _ => false,
            };
            if !src.confirmed || !meta_matches || src.format != e.format || src.samples != e.samples || src.aspects != e.aspect {
                continue;
            }
            if candidate.is_some_and(|(_, generation)| generation > src.source.1) { continue }
            let expected = pattern(e, io.rec, r)?;
            if expected != src.pattern || expected.is_some_and(|p| p.1 && (r.rect.offset.x | r.rect.offset.y) & 1 != 0) {
                continue;
            }
            if !src.addressing.matches(src.region, addressing, r, e.samples, data.len) { continue }
            candidate = Some((i, src.source.1));
        }
        if let Some((i, _)) = candidate {
            let plane = e.checked_plane(r.plane, e.image, (r.level, 1), (r.layer, 1))?;
            let range = plane.layer_range(r.layer).ok_or(r.plane.layout_error())?;
            // The destination's own writer proof (`direct_backing_current`) is missing for every CPU-writable or GPU-visible mapping. A copy that was
            // kept unproven (G487) is restored anyway and the destination is counted as unproven, by the same name; a protected copy keeps its rule.
            let carried = self.depth_bindings.depth_moves.saved[i].proof.carried();
            let current = direct_backing_current(data);
            if !current && carried {
                count_move(&MOVES_UNPROVEN, DEPTH_MOVE_WRITER_UNPROVEN, addressing.plane_base, "destination_writer",
                    || format!("plane={:?} level={} layer={} destination={data:x?}", r.plane, r.level, r.layer));
                if self.stand.on || self.stand.carry { self.owe_read(DEPTH_MOVE_WRITER_UNPROVEN, addressing.plane_base) }
            }
            if !(current || carried) || io.arena.gpu_written(range)
                || self.contents.ledger.homes.has_skipped_writer(range.base, range.base + range.len)
            {
                self.trace_depth_failure("map_preserved_writer", false, || {
                    format!("owner={:#x} region={r:?} range={range:x?} source={data:x?}", addressing.plane_base)
                });
                return Err(SOURCE_UNPROVEN);
            }
            return Ok(Some(i));
        }
        if exists || self.depth_bindings.depth_moves.lost.iter().any(|&(p, old)| p == r.plane && (old == data || same_allocation(old, data))) {
            self.trace_depth_failure("map_preserved_incompatible", false, || {
                format!("owner={:#x} region={r:?} source={data:x?} htile={htile:x?} candidate={exists}", addressing.plane_base)
            });
            return Err(SOURCE_UNPROVEN);
        }
        Ok(None)
    }

    pub(super) fn preserve_dense_departures(&mut self, io: &mut Io<'_>, bases: &[u64], events: &[super::MapEvent]) {
        let Some(generation) = events.last().map(|e| e.map_gen) else { return };
        if bases.is_empty() { return }
        self.depth_bindings.depth_moves.expire();
        let surfaces = &self.active.surfaces;
        self.depth_bindings.depth_moves.retain_written(|held| surfaces.contains_key(&held));
        let mut changed = RangeSet::default();
        for event in events { changed.add(event.start, event.end) }
        for &base in bases {
            // G487 (l19/hang.md 3.4): a departing backing is kept when it survived protected, or when the allocation is the same and the write watch proves the
            // CPU left its view unwritten since the image's last whole GPU write; with neither it is kept anyway and counted (`MoveProof::Unproven`). One
            // judgement per backing (a layer's levels share it).
            let stamp = self.depth_bindings.depth_moves.written_stamp(base);
            let mut proofs: HashMap<DirectBacking, MoveProof> = HashMap::new();
            let prepared = (|| {
                let e = &self.active.surfaces[&base];
                let d = e.dense.as_ref().ok_or(SOURCE_UNPROVEN)?;
                let old = d.depth_runs.as_deref().ok_or(SOURCE_UNPROVEN)?;
                let incoming = dense_incoming_runs(e, e.depth_layout.ok_or(SOURCE_UNPROVEN)?, generation).ok_or(SOURCE_UNPROVEN)?;
                let mut jobs = Vec::new();
                // After an overflow we cannot order an old image against
                // the writers in the missing portion of the map log.
                if events.iter().any(|e| e.start == 0 && e.end == u64::MAX) { return Err(SOURCE_UNPROVEN) }
                for which in [DsPlane::Depth, DsPlane::Stencil] {
                    if !e.aspect.contains(plane_aspect(which)) { continue }
                    let p = e.checked_plane(which, e.image, (0, e.levels), (0, e.layers))?;
                    let layout = Arc::new(dense_plane_layout(e, p, which)?);
                    let plane = p.range();
                    let mut absent = RangeSet::default();
                    for (lo, hi) in io.arena.non_resident_spans(plane) { absent.add(lo, hi) }
                    for layer in 0..e.layers {
                        let range = p.layer_range(layer).ok_or(which.layout_error())?;
                        if !changed.overlaps(range.base, range.base + range.len) { continue }
                        let meta = p.htile_layers((layer, 1)).and_then(|r| super::feed::find_backing(old, r.base, r.base + r.len));
                        for level in d.mips.clone() {
                            let selected = dense_regions(&layout, plane.base, which, layer, level, e.samples, &changed,
                                None, &absent, old, &incoming, false)?;
                            for (r, action) in selected {
                                if action.departing != all_samples(e.samples) { continue }
                                if let Some((backing, unit_base)) = dense_region_backing(&layout, plane.base, r, e.samples, old) {
                                    let proof = *proofs.entry(backing).or_insert_with(|| departure_proof(stamp, backing, &incoming));
                                    jobs.push((r, backing, meta, Addressing { layout: layout.clone(), plane_base: plane.base, unit_base }, proof));
                                }
                            }
                        }
                    }
                }
                Ok::<_, &'static str>(jobs)
            })();
            let jobs = match prepared {
                Ok(jobs) => jobs,
                // G398: no longer silent. The departure of this image could not be prepared, so its depth is not kept; the name and the reason are counted.
                Err(why) => {
                    count_move(&MOVES_UNPREPARED, DEPTH_MOVE_UNPREPARED, base, why, || format!("events={}", events.len()));
                    continue;
                }
            };
            let mut unproven = 0u32;
            for (r, backing, meta, addressing, proof) in jobs {
                match proof {
                    MoveProof::Protected => { MOVES_PROTECTED.fetch_add(1, Relaxed); }
                    MoveProof::Watched { .. } => { MOVES_WATCHED.fetch_add(1, Relaxed); }
                    MoveProof::Unproven(why) => {
                        unproven += 1;
                        count_move(&MOVES_UNPROVEN, DEPTH_MOVE_WRITER_UNPROVEN, base, why,
                            || format!("plane={:?} level={} layer={} backing={backing:x?}", r.plane, r.level, r.layer));
                    }
                }
                if let Err(why) = self.preserve_rectangle(io, base, backing, meta, r, addressing, (None, generation), proof) {
                    // A copy that could not be made is `lost` (the destination refuses to read memory in its place) only where the writer was proven; an
                    // unproven one leaves the destination reading the game's memory as it holds it, counted by name (G487).
                    match proof {
                        MoveProof::Unproven(_) => count_move(&MOVES_NOT_KEPT, DEPTH_MOVE_NOT_KEPT, base, why, || format!("plane={:?}", r.plane)),
                        _ => self.depth_bindings.depth_moves.lost.push((r.plane, backing)),
                    }
                    if why == SCRATCH_FULL { io.holes.hole(Hole::new(why, base)); }
                }
            }
            // The census route: the depth the next command reads was kept without a proof of its writer (`owe_read` is flushed into that command's
            // taint notes, only where stand-ins or the live carry are on).
            if unproven != 0 && (self.stand.on || self.stand.carry) {
                self.owe_read(DEPTH_MOVE_WRITER_UNPROVEN, base);
            }
        }
    }

    /// A dense image is updated only at samples corresponding to changed
    /// guest components. Padding never becomes a Vulkan write.
    pub(super) fn dense_depth_remap(&mut self, io: &mut Io<'_>, base: u64, events: &[super::MapEvent]) -> Result<(u32, u32), &'static str> {
        let result = self.dense_depth_parts(io, base, events);
        if result == Err(SOURCE_UNPROVEN) {
            self.trace_depth_failure("map_dense_unproven", false, || {
                let held = self.active.surfaces.get(&base).map(|e| (e.dense.is_some(), e.depth_layout.is_some(), e.samples));
                format!("owner={base:#x} events={} last_generation={:?} map_gen_now={} held_dense_layout_samples={held:?}",
                    events.len(), events.last().map(|e| e.map_gen), crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire))
            });
        }
        result
    }

    fn dense_depth_parts(&mut self, io: &mut Io<'_>, base: u64, events: &[super::MapEvent]) -> Result<(u32, u32), &'static str> {
        let e = self.active.surfaces.get(&base).ok_or(SOURCE_UNPROVEN)?;
        let d = e.dense.as_ref().ok_or(SOURCE_UNPROVEN)?;
        let proof = e.depth_layout.ok_or(SOURCE_UNPROVEN)?;
        if e.volume { return Err(DsPlane::Depth.layout_error()) }
        let generation = events.last().map(|e| e.map_gen).ok_or(SOURCE_UNPROVEN)?;
        let incoming = dense_incoming_runs(e, proof, generation).ok_or_else(|| {
            self.trace_depth_failure("map_dense_snapshot", false, || format!("owner={base:#x} generation={generation} layout={proof:x?}"));
            SOURCE_UNPROVEN
        })?;
        let old = d.depth_runs.as_deref().unwrap_or(&[]);
        let mut changed = RangeSet::default();
        for event in events { changed.add(event.start, event.end) }
        let log_lost = events.iter().any(|e| e.start == 0 && e.end == u64::MAX);
        let mut upload = Incoming::default();
        let mut copies = Vec::new();
        let mut count = (0, 0);
        let mut htile_cache = MetadataCache::default();
        for which in [DsPlane::Depth, DsPlane::Stencil] {
            if !e.aspect.contains(plane_aspect(which)) { continue }
            let p = e.checked_plane(which, e.image, (0, e.levels), (0, e.layers))?;
            let native = Arc::new(dense_plane_layout(e, p, which)?);
            let plane = p.range();
            let mut absent = RangeSet::default();
            for (lo, hi) in io.arena.non_resident_spans(plane) { absent.add(lo, hi) }
            for layer in 0..e.layers {
                let range = p.layer_range(layer).ok_or(which.layout_error())?;
                if log_lost {
                    let sub = (layer, 1);
                    let levels = (0, e.levels.saturating_sub(1));
                    let metadata = p.htile_layers(sub);
                    let ordered = |r: GuestRange| !io.arena.gpu_written(r)
                        && !self.contents.ledger.homes.has_skipped_writer(r.base, r.base + r.len);
                    if p.is_plain() == metadata.is_none()
                        && unchanged_dense_backing(old, &incoming, range, metadata)
                        && !absent.overlaps(range.base, range.base + range.len)
                        && !e.stale && !self.refill_view_owed(base, levels, sub) && ordered(range)
                        && metadata.is_none_or(|r| ordered(r) && !io.arena.non_resident(r)
                            && self.refills.meta.find(r.base, r.base + r.len) == metaclear::Found::None)
                        && self.contents.ledger.unproven_of(base, range.base, levels.0, levels.1,
                            sub, e.holes_for_plane(which, sub), e.incomplete).is_none()
                    {
                        continue;
                    }
                }
                let htile = p.raw_metadata(layer)?;
                if !changed.overlaps(range.base, range.base + range.len)
                    && htile.is_none_or(|(r, _)| !changed.overlaps(r.base, r.base + r.len)) { continue }
                for level in d.mips.clone() {
                    let m = native.mips.get(level).ok_or(which.layout_error())?;
                    let extent = (m.texel_w, m.texel_h);
                    let selected = dense_regions(&native, plane.base, which, layer, level, e.samples, &changed,
                        htile.map(|(r, _)| r), &absent, old, &incoming, log_lost)?;
                    for (region, action) in selected {
                        if action.unknown {
                            self.trace_depth_failure("map_dense_components", false, || {
                                format!("owner={base:#x} region={region:?} generation={generation} overflow={log_lost} data={range:x?} htile={htile:x?} old_runs={} new_runs={}", old.len(), incoming.len())
                            });
                            upload.refused.push((region, SOURCE_UNPROVEN));
                        }
                        if action.zero != 0 {
                            upload.zero_region(&native, region, e.samples, action.zero)?;
                            count.0 += 1;
                        }
                        if action.read != 0 {
                            if action.read == all_samples(e.samples) {
                                if let Some((data, unit_base)) = dense_region_backing(&native, plane.base, region, e.samples, &incoming) {
                                    let addressing = Addressing { layout: native.clone(), plane_base: plane.base, unit_base };
                                    let meta = htile.and_then(|(r, _)| super::feed::find_backing(&incoming, r.base, r.base + r.len));
                                    match self.select_preserved(io, e, data, meta, region, &addressing) {
                                        Ok(Some(i)) => {
                                            copies.push((i, region));
                                            count.1 += 1;
                                            continue;
                                        }
                                        Err(why) => {
                                            upload.refused.push((region, why));
                                            continue;
                                        }
                                        Ok(None) => {}
                                    }
                                }
                            }
                            self.ingest_incoming(io.arena, &mut htile_cache, &mut upload, e, p, &native, region, extent, action.read, None)?;
                            count.1 += 1;
                        }
                    }
                }
            }
        }
        let now = io.arena.non_resident_spans(d.range());
        let ranges: Vec<_> = e.backing_ranges().collect();
        if live_map_hold(generation, &ranges) != MapHold::Held {
            return Err(SOURCE_UNPROVEN);
        }
        let (image, aspects) = (e.image, e.aspect);
        self.apply_incoming(io, base, image, aspects, upload)?;
        self.copy_preserved_rectangles(io, image, aspects, &copies)?;
        if let Some(e) = self.active.surfaces.get_mut(&base) {
            if let Some(d) = &mut e.dense {
                d.spans = now;
                d.depth_runs = Some(incoming);
            }
            if let Ok(layout) = &e.layout {
                let all = (0..e.layers).collect::<BTreeSet<_>>();
                e.device_value = device_value_layers(0, base, e.layers, layout, None, &all, io.arena);
            }
        }
        Ok(count)
    }

    fn ingest_incoming(
        &self, arena: &dyn Arena, htile: &mut MetadataCache, upload: &mut Incoming,
        e: &Entry, plane: depth_layout::PlaneLayout, layout: &NativeLayout,
        region: Rectangle, extent: (u32, u32), mask: u32, recorder: Option<&dyn Recorder>,
    ) -> Result<(), &'static str> {
        let regions = self.htile_regions(arena, htile, plane, e.format, region.plane, extent, e.samples, region.layer, region.rect);
        let regions = match regions {
            Ok(regions) => regions,
            Err(why) => {
                upload.refused.push((region, why));
                return Ok(());
            }
        };
        for (rect, source) in regions {
            let r = Rectangle { rect, ..region };
            let range = if D::WHAT_IF && recorder.is_some() {
                match source {
                    TileSource::Expanded => plane.layer_range(r.layer),
                    _ => plane.raw_metadata(r.layer).ok().flatten().map(|(range, _)| range),
                }
            } else { None };
            let source = select_single_ingest(&self.contents.ledger.diagnostics, recorder, range, source);
            match source {
                SingleIngest::Raw => {
                    let staged = upload.staged.len();
                    let result = gather_rectangle(self, arena, layout, plane.range().base, r, e, mask, &mut upload.staged)
                        .and_then(|job| {
                            let data = &upload.staged[job.offset as usize..];
                            if e.samples == 1 {
                                super::dense::check_copy_depth_range(e.format, plane_aspect(r.plane),
                                    data, &|| self.transfer_caps())?;
                            } else {
                                depth_restore::check_sample_region(e, r.plane, data)?;
                            }
                            upload.push_samples(r, job, e.samples);
                            Ok(())
                        });
                    if let Err(why) = result {
                        upload.staged.truncate(staged);
                        upload.refused.push((r, why));
                    }
                }
                SingleIngest::Clear(value) if mask == all_samples(e.samples) => {
                    upload.clears.push(depth_restore::ClearRegion { region: r, value });
                }
                SingleIngest::Clear(value) => {
                    // A historical clear holds the same value in every
                    // sample, but only the remapped samples are written.
                    let bytes = match (r.plane, format_table::aspect_bytes(e.format, plane_aspect(r.plane))) {
                        (DsPlane::Depth, Some(2)) if value == 0 => 0u16.to_le_bytes().to_vec(),
                        (DsPlane::Depth, Some(2)) if value == 1.0f32.to_bits() => u16::MAX.to_le_bytes().to_vec(),
                        (DsPlane::Depth, Some(4)) => value.to_le_bytes().to_vec(),
                        (DsPlane::Stencil, Some(1)) if value <= 255 => vec![value as u8],
                        _ => {
                            upload.refused.push((r, CLEAR_VALUE_UNPROVEN));
                            continue;
                        }
                    };
                    let job = stage_constant(layout, r, e.samples, mask, &bytes, &mut upload.staged)?;
                    upload.push_samples(r, job, e.samples);
                }
                SingleIngest::Refuse(why) => {
                    if why == CLEAR_VALUE_UNPROVEN {
                        self.trace_depth_failure("map_htile_missing_clear", false, || {
                            let producers = &self.depth_bindings.depth_moves.clear_producers;
                            let alike = producers.iter().filter(|s| s.plane == r.plane && s.format == e.format && s.layer == r.layer && s.layout == plane).count();
                            format!("owner={:#x} region={r:?} metadata={:x?} epoch={} producers={} alike={alike} producer_writer={:?} map_gen={}",
                                plane.range().base, plane.htile_layers((r.layer, 1)), self.stand.epoch, producers.len(),
                                producers.first().map(|s| s.writer), crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire))
                        });
                    }
                    upload.refused.push((r, why));
                }
            }
        }
        Ok(())
    }

    fn apply_incoming(&mut self, io: &mut Io<'_>, base: u64, image: vk::Image, aspects: vk::ImageAspectFlags, upload: Incoming) -> Result<(), &'static str> {
        use crate::gpu::native_frame::issue::allwhy::what_if::{Outcome, wifimg as w};
        if !upload.transfers.is_empty() {
            let graphics = io.rec.graphics_for(aspects);
            let queue = w::with_image_evaluation(&self.contents.ledger.diagnostics, MAP_QUEUE, MAP_QUEUE.prerequisite,
                |evaluation| take_map_queue(evaluation, aspects, graphics),
                || take_map_queue(&mut Evaluation::<SealOff>::off(), aspects, graphics));
            self.contents.ledger.diagnostics.what_if(|v| v.result(w::MAP_APPLY, 7, &queue, Some(base)));
            queue?;
            let recorded = self.upload_single_sample_remap(io, image, aspects, &upload.staged, &upload.transfers, MAP_COPY_RECORD);
            self.contents.ledger.diagnostics.what_if(|v| v.result(w::MAP_APPLY, 8, &recorded, Some(base)));
            recorded?;
        }
        let restore = self.restore_samples_to_held(io, base, &upload.staged, &upload.multisample);
        let restore = w::with_image_evaluation(&self.contents.ledger.diagnostics, MAP_RESTORE, MAP_RESTORE.prerequisite,
            |evaluation| take_map_restore(evaluation, restore),
            || take_map_restore(&mut Evaluation::<SealOff>::off(), restore));
        self.contents.ledger.diagnostics.what_if(|v| v.result(w::MAP_APPLY, 9, &restore, Some(base)));
        restore?;
        let clear = self.clear_regions_to_held(io, base, &upload.clears);
        clear?;
        let span = if D::WHAT_IF {
            self.active.surfaces.get(&base).and_then(|e| e.range).map(|(base, len)| GuestRange { base, len })
        } else { None };
        let refused = select_refused_regions(&self.contents.ledger.diagnostics, &*io.rec, span, upload.refused);
        for (r, why) in refused.into_iter().flatten() {
            io.holes.hole(Hole { name: why.into(), addr: base, at: None, detail: None, span: None,
                area: Some(Area { surface: base, x: r.rect.offset.x as u32, y: r.rect.offset.y as u32, w: r.rect.extent.width, h: r.rect.extent.height }) });
            if let Some(e) = self.active.surfaces.get_mut(&base) {
                let contents = e.depth_contents.get_or_insert_with(Default::default);
                let range = if r.plane == DsPlane::Depth { &mut contents.depth } else { &mut contents.stencil };
                range.add(u64::from(r.layer), u64::from(r.layer) + 1);
                e.created_holes = true;
                let pending = if r.plane == DsPlane::Depth { "target_depth" } else { name::TARGET_STENCIL };
                if !e.pending.iter().any(|n| n == pending) { e.pending.push(pending.into()); }
            }
        }
        Ok(())
    }

    pub(in crate::gpu::native_frame::images) fn upload_single_sample_remap(
        &mut self, io: &mut Io<'_>, image: vk::Image, aspects: vk::ImageAspectFlags, bytes: &[u8], transfers: &[vk::BufferImageCopy],
        row: rdna::seal::RowKey<'static>,
    ) -> Result<(), &'static str> {
        use crate::gpu::native_frame::issue::allwhy::what_if::wifimg as w;
        let c = ctx();
        let size = bytes.len() as u64;
        let (buffer, memory, ptr) = w::with_image_evaluation(&self.contents.ledger.diagnostics, row, row.prerequisite,
            |eval| take_map_upload(eval, c, size),
            || take_map_upload(&mut Evaluation::<SealOff>::off(), c, size))?;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()) };
        self.hold(memstat::Kind::Upload, buffer, memory, size);
        depth_restore::with_depth_evaluation(&self.contents.ledger.diagnostics, row,
            (&mut *io.rec, c, image, aspects, buffer, transfers),
            |eval, (rec, c, image, aspects, buffer, transfers)| take_map_copy(eval, rec, c, image, aspects, buffer, transfers),
            |eval, (rec, c, image, aspects, buffer, transfers)| take_map_copy(eval, rec, c, image, aspects, buffer, transfers))
    }

    fn copy_preserved_rectangles(
        &mut self, io: &mut Io<'_>, image: vk::Image, aspects: vk::ImageAspectFlags, copies: &[(usize, Rectangle)],
    ) -> Result<(), &'static str> {
        for &(index, rect) in copies {
            let old = &self.depth_bindings.depth_moves.saved[index];
            io.rec.image_use(old.image, aspects, Use::TransferSrc);
            io.rec.image_use(image, aspects, Use::TransferDst);
            let cmd = io.rec.cmd();
            if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(SOURCE_UNPROVEN)) {
                return Err(why);
            }
            unsafe { ctx().device.cmd_copy_image(cmd, old.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[rect.copy(false)]) };
            if let Some(p) = old.pattern {
                io.rec.depth_image_rendered(image, rect.subresources(), p, rect.layers(false).aspect_mask);
            }
        }
        let mut used = copies.iter().map(|&(i, _)| i).collect::<Vec<_>>();
        used.sort_unstable();
        used.dedup();
        for i in used.into_iter().rev() {
            self.depth_bindings.depth_moves.retired.push(self.depth_bindings.depth_moves.saved.swap_remove(i));
        }
        Ok(())
    }

    fn commit_depth_residency(&mut self, arena: &dyn Arena, base: u64, change: &ImageChange) {
        let Some(rec) = self.sparse.records.get_mut(&change.id) else { return };
        let mapped = change.mapped.iter().copied().collect::<BTreeSet<_>>();
        let unmapped = change.unmapped.iter().copied().collect::<BTreeSet<_>>();
        for (part, state) in &mut rec.units {
            if mapped.contains(part) { *state = Residency::Resident }
            if unmapped.contains(part) { *state = Residency::NonResident }
        }
        rec.mask = units::LevelMask::of_planes(&rec.units, rec.layers, rec.levels, &rec.fs, &rec.extra);
        // A move publishes the new writes only after commands have been
        // recorded. Leave any older incomplete layer proof in place.
        if let Some(e) = self.active.surfaces.get_mut(&base) {
            if let Ok(layout) = &e.layout {
                let all = (0..rec.layers).collect::<BTreeSet<_>>();
                e.device_value = device_value_layers(0, base, rec.layers, layout, rec.view.as_ref(), &all, arena);
            }
        }
    }
}

fn dense_plane_layout(e: &Entry, p: depth_layout::PlaneLayout, plane: DsPlane) -> Result<NativeLayout, &'static str> {
    if e.made == Made::Depth {
        if plane == DsPlane::Depth {
            // The register proof also has to describe the allocation held by
            // this image. Rebuilding a layout from the same proof cannot check it.
            let held = e.layout.as_ref().map_err(|why| why.name())?;
            p.check_map_layout(plane, p.range().base, held, e.levels, e.layers)?;
        }
        p.raw_db_layout(plane, e.samples > 1)
    } else if plane == DsPlane::Depth {
        e.layout.as_ref().map_err(|why| why.name()).cloned()
    } else {
        Err(plane.layout_error())
    }
}

fn current_backing(range: GuestRange) -> Option<DirectBacking> {
    let backing = crate::mem::direct_backing(range.base, range.base.checked_add(range.len)?)?;
    direct_backing_current(backing).then_some(backing)
}

fn part_read_range(
    rec: &SparseRecord, part: Part, primary: DsPlane, plane: depth_layout::PlaneLayout, layout: &NativeLayout,
) -> Result<GuestRange, &'static str> {
    let (part, fs, block_mode) = match part {
        Part::Stencil(u) => {
            let st = rec.extra.stencil.as_ref().ok_or(DsPlane::Stencil.layout_error())?;
            (Part::Unit(u), &st.fs, st.block_mode)
        }
        Part::StencilTail(t) => {
            let st = rec.extra.stencil.as_ref().ok_or(DsPlane::Stencil.layout_error())?;
            (Part::Tail(t), &st.fs, st.block_mode)
        }
        Part::Unit(u) if primary == DsPlane::Depth && rec.stencil.is_some() && plane.range().base == rec.stencil.as_ref().unwrap().base => {
            (Part::Unit(super::Unit { block: None, ..u }), &rec.fs, false)
        }
        Part::Tail(_) if primary == DsPlane::Depth && rec.stencil.is_some() && plane.range().base == rec.stencil.as_ref().unwrap().base => {
            (part, &rec.fs, false)
        }
        _ => (part, &rec.fs, rec.block_mode),
    };
    let (base, end) = super::host::extent_of_plane(layout, plane.range().base, rec.layers, rec.levels, fs, block_mode, part)
        .ok_or(primary.layout_error())?;
    Ok(GuestRange { base, len: end - base })
}

pub(in crate::gpu::native_frame::images) fn stage_rectangle(
    layout: &NativeLayout, plane_base: u64, src_base: u64, src: &[u8],
    r: Rectangle, samples: u32, dst: &mut Vec<u8>,
) -> Result<depth_restore::Samples, &'static str> {
    take_stage_rectangle(&mut Evaluation::<SealOff>::off(), layout, plane_base, src_base, src, r, samples, dst)
}

#[inline(always)]
pub(in crate::gpu::native_frame::images) fn take_stage_rectangle<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, layout: &NativeLayout, plane_base: u64,
    src_base: u64, src: &[u8], r: Rectangle, samples: u32, dst: &mut Vec<u8>,
) -> Result<depth_restore::Samples, &'static str> {
    let staged = decide_stage_rectangle(evaluation, layout, plane_base, src_base, src, r, samples, dst);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.rect.consume", staged)
}

fn decide_stage_rectangle<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, layout: &NativeLayout, plane_base: u64,
    src_base: u64, src: &[u8], r: Rectangle, samples: u32, dst: &mut Vec<u8>,
) -> Result<depth_restore::Samples, &'static str> {
    let why = r.plane.layout_error();
    let width = r.rect.extent.width;
    let height = r.rect.extent.height;
    let geometry = || {
        let elem = 1usize.checked_shl(layout.elem_log2)?;
        let stride = if samples == 1 { u64::from(width) * u64::from(height) * elem as u64 }
            else { msaaimg::plane_stride(width, height, layout.elem_log2) };
        let stride = u32::try_from(stride).ok()?;
        let size = stride.checked_mul(samples)? as usize;
        let at = dst.len().checked_next_multiple_of(upload::STAGE_ALIGN)?;
        let end = at.checked_add(size)?;
        Some((elem, stride, at, end))
    };
    let Some((elem, stride, at, end)) = geometry() else {
        return rdna::decide!(P, evaluation, "image.depth.restore.rect.geometry", Err(why));
    };
    dst.try_reserve(end - dst.len()).map_err(|_| name::IMAGE_UPLOAD)?;
    dst.resize(end, 0);
    let x0 = r.rect.offset.x as u32;
    let y0 = r.rect.offset.y as u32;
    for sample in 0..samples {
        for y in 0..height {
            for x in 0..width {
                let off = if let Some(ms) = &layout.msaa { ms.offset(r.layer, x0 + x, y0 + y, sample) }
                    else { layout.offset(r.level as usize, r.layer, x0 + x, y0 + y) };
                let texel = plane_base.checked_add(off).and_then(|a| a.checked_sub(src_base))
                    .and_then(|offset| usize::try_from(offset).ok())
                    .and_then(|offset| src.get(offset..offset.checked_add(elem)?));
                let Some(texel) = texel else {
                    return rdna::decide!(P, evaluation, "image.depth.restore.rect.source", Err(why));
                };
                let out = at + sample as usize * stride as usize + (y as usize * width as usize + x as usize) * elem;
                dst[out..out + elem].copy_from_slice(texel);
            }
        }
    }
    rdna::decide!(P, evaluation, "image.depth.restore.rect.staged",
        Ok(depth_restore::Samples { plane: r.plane, layer: r.layer, rect: r.rect, offset: at as u64, stride, mask: None }))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;

    pub(in crate::gpu::native_frame) fn wifimg_fence_htile_and_refused_regions_witnesses(_witnesses: &mut wf::Witnesses) {
        use crate::gpu::native_frame::issue::{allwhy::what_if::Outcome, seam::fakes::{HoleList, NoteRecorder}};
        let base = 0x20000;
        let arena = OneRun { base, bytes: Vec::new(), save_holes: Vec::new() };
        let mut rec = NoteRecorder::default();
        let mut holes = HoleList::default();
        let mut store = NativeImages::<WithImageWhatIf<ImageDiagnosticsOn>>::with_diagnostics();
        for refused in [false, true] {
            let mut upload = Incoming::default();
            if refused {
                upload.refused.push((Rectangle {
                    plane: DsPlane::Stencil, layer: 17, level: 0,
                    rect: vk::Rect2D { offset: vk::Offset2D { x: 4, y: 8 }, extent: vk::Extent2D { width: 3, height: 7 } },
                }, SOURCE_UNPROVEN));
            }
            let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
            store.apply_incoming(&mut io, base, vk::Image::null(), vk::ImageAspectFlags::STENCIL, upload).unwrap();
        }
        assert_eq!(holes.0.len(), 1);
        assert_eq!(holes.0[0].name, SOURCE_UNPROVEN);
        let area = holes.0[0].area.as_ref().unwrap();
        assert_eq!((area.surface, area.x, area.y, area.w, area.h), (base, 4, 8, 3, 7));
        assert!(rec.0.is_empty());

        use crate::gpu::native_frame::images::tests::{depthslice7::target_regs, refill::entry};
        let mut regs = target_regs(0, 1, false, 24);
        for (address, value) in [(0x28040, 1 | (24 << 4) | (1 << 29)), (0x28014, 0x4000), (0x28abc, 1 << 18)] {
            regs.ctx[((address - 0x28000) / 4) as usize] = value;
        }
        let target = depth_target_spec(&regs).unwrap();
        assert_eq!(target.samples, 1);
        let bind = htile_bind(&regs, &target);
        let proof = DepthLayout::for_target(&target, Some(&bind), None).unwrap();
        let layout = proof.dz().raw_db_layout(DsPlane::Depth, false).unwrap();
        let (htile, _tiled_stencil) = proof.dz().raw_metadata(0).unwrap().unwrap();
        let off = (htile.base - target.base) as usize;
        let mut arena = OneRun { base: target.base, bytes: vec![0; off + htile.len as usize], save_holes: Vec::new() };
        for word in arena.bytes[off..].chunks_exact_mut(4) { word.copy_from_slice(&0xfu32.to_le_bytes()); }
        let e = entry(target.base, layout.clone(), target.format, Made::Depth, 1, target.layers);
        let r = Rectangle { plane: DsPlane::Depth, layer: 0, level: 0,
            rect: vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: target.width, height: target.height } } };
        for damaged in [false, true] {
            if damaged {
                let late = off + htile_offset(target.width, 1, 0, 64, 64).unwrap();
                arena.bytes[late..late + 4].copy_from_slice(&0x10u32.to_le_bytes());
            }
            let mut upload = Incoming::default();
            let result = store.ingest_incoming(&arena, &mut MetadataCache::default(), &mut upload, &e, proof.dz(), &layout, r, (target.width, target.height), 1, None);
            assert!(result.is_ok());
            assert!(!upload.transfers.is_empty());
            assert_eq!(!upload.refused.is_empty(), damaged);
        }
    }

    fn far(g: u64) -> (u64, u64, u64) { (g, 0x40_0000 + g * 0x1_0000, 0x41_0000 + g * 0x1_0000) }

    fn log_of(through: u64, events: &[(u64, u64, u64)]) -> impl Fn(u64) -> Option<(u64, Vec<(u64, u64, u64)>)> + '_ {
        move |from| Some((through, events.iter().copied().filter(|e| e.0 > from).collect()))
    }

    #[test]
    fn depthmap66_changes_outside_the_image_leave_the_stamp_standing() {
        let ranges = [(0x1000, 0x1000), (0x8000, 0x400)];
        let mut events: Vec<_> = (11..=19).map(far).collect();
        events.extend([(20, 0x800, 0x1000), (21, 0x2000, 0x8000), (22, 0x8400, 0x9000)]);
        assert_eq!(map_hold(10, &ranges, log_of(22, &events), || 22), MapHold::Held);
        let nolog = |_: u64| -> Option<(u64, Vec<(u64, u64, u64)>)> { panic!("the log was read") };
        assert_eq!(map_hold(10, &[], nolog, || 10), MapHold::Held);
    }

    #[test]
    fn depthmap66_a_change_over_a_plane_or_htile_refuses() {
        let ranges = [(0x1000, 0x1000), (0x8000, 0x400)];
        for hit in [(15, 0x1ff0, 0x2010), (15, 0xfff, 0x1001), (15, 0x83ff, 0x9000), (15, 0, u64::MAX)] {
            let mut events: Vec<_> = (11..15).map(far).collect();
            events.push(hit);
            events.extend((16..=18).map(far));
            assert_eq!(map_hold(10, &ranges, log_of(18, &events), || 18),
                MapHold::Touched { generation: 15, start: hit.1, end: hit.2 }, "{hit:x?}");
        }
    }

    #[test]
    fn depthmap66_a_lost_log_or_missing_ranges_refuse() {
        let lost = |_: u64| -> Option<(u64, Vec<(u64, u64, u64)>)> { None };
        assert_eq!(map_hold(10, &[(0x1000, 0x1000)], lost, || 11), MapHold::LogLost);
        let events = [far(11)];
        assert_eq!(map_hold(10, &[], log_of(11, &events), || 11), MapHold::Unbounded);
    }

    #[test]
    fn depthmap66_a_change_published_during_the_look_is_checked_too() {
        let ranges = [(0x1000, 0x1000)];
        let log = |events: Vec<(u64, u64, u64)>| move |from: u64| {
            let through = if from < 12 { 12 } else { 13 };
            Some((through, events.iter().copied().filter(|e| e.0 > from && e.0 <= through).collect::<Vec<_>>()))
        };
        let mut clock = [12u64, 13, 13].into_iter();
        assert_eq!(map_hold(10, &ranges, log((11..=13).map(far).collect()), || clock.next().unwrap()), MapHold::Held);
        let mut clock = [12u64, 13].into_iter();
        let mut late: Vec<_> = (11..=12).map(far).collect();
        late.push((13, 0x1800, 0x1900));
        assert_eq!(map_hold(10, &ranges, log(late), || clock.next().unwrap()),
            MapHold::Touched { generation: 13, start: 0x1800, end: 0x1900 });
        let churn = |from: u64| Some((from + 1, vec![far(from + 1)]));
        assert_eq!(map_hold(10, &ranges, churn, || u64::MAX), MapHold::Racing);
    }

    #[test]
    fn depthslice8_htile_aspects_are_independent_and_clear_payloads_are_required() {
        let a = 0.5f32;
        let b = f32::from_bits(a.to_bits() + 1);
        let word = metaclear::htile_word(a, true);
        assert_eq!(word, metaclear::htile_word(b, true));
        for (plane, value) in [(DsPlane::Depth, a.to_bits()), (DsPlane::Stencil, 0x51)] {
            assert_eq!(classify_tile(word, plane, true, None), TileSource::Unproven(CLEAR_VALUE_UNPROVEN));
            assert_eq!(classify_tile(word, plane, true, Some((word, value))), TileSource::Clear(value));
            let changed_payload = if plane == DsPlane::Depth { b.to_bits() } else { 0x9a };
            assert_eq!(classify_tile(word, plane, true, Some((word, changed_payload))), TileSource::Clear(changed_payload));
        }
        assert_eq!(classify_tile(word | 0xf, DsPlane::Depth, true, None), TileSource::Expanded);
        assert_eq!(classify_tile(word | 0x300, DsPlane::Stencil, true, None), TileSource::Expanded);
        assert_eq!(classify_tile(word | 0x1000, DsPlane::Depth, true, None), TileSource::Unproven(name::IMAGE_GUEST_BYTES_COMPRESSED));
        assert_eq!(classify_tile(word | 0x200, DsPlane::Stencil, true, None), TileSource::Unproven(name::IMAGE_GUEST_BYTES_COMPRESSED));
        let z_only = metaclear::htile_word(a, false);
        assert_eq!(classify_tile(z_only, DsPlane::Depth, false, Some((z_only, a.to_bits()))), TileSource::Clear(a.to_bits()));
        assert_eq!(classify_tile(z_only ^ (1 << 4), DsPlane::Depth, false, None), TileSource::Unproven(name::IMAGE_GUEST_BYTES_COMPRESSED));

        let mut bytes = vec![0; BLOCK_BYTES as usize];
        for (x, value) in [(0, word | 0xf), (8, word), (16, word | 0x1000)] {
            let at = htile_offset(19, 4, 0, x, 8).unwrap();
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        let rect = vk::Rect2D { offset: vk::Offset2D { x: 6, y: 9 }, extent: vk::Extent2D { width: 13, height: 4 } };
        let tiles = classify_regions(&bytes, DsPlane::Depth, true, (19, 13), 4, 0, rect).unwrap();
        assert_eq!(tiles.iter().map(|(r, state)| (r.offset.x, r.extent.width, r.extent.height, *state)).collect::<Vec<_>>(),
            vec![(6, 2, 4, TileSource::Expanded), (8, 8, 4, TileSource::Unproven(CLEAR_VALUE_UNPROVEN)),
                (16, 3, 4, TileSource::Unproven(name::IMAGE_GUEST_BYTES_COMPRESSED))]);
    }

    #[test]
    fn depthslice8_dense_overflow_requires_unchanged_protected_backing() {
        let data = GuestRange { base: 0x100000, len: 0x10000 };
        let htile = GuestRange { base: 0x200000, len: 0x4000 };
        let run = |range: GuestRange, physical| BackingRun {
            guest: range.base, writer_protected: true,
            backing: DirectBacking { physical, len: range.len, lifetime: 1, exposure: 2 },
        };
        let old = [run(data, 0x400000), run(htile, 0x500000)];
        assert!(unchanged_dense_backing(&old, &old, data, Some(htile)));
        let mut now = old;
        now[1].backing.exposure += 1;
        assert!(unchanged_dense_backing(&old, &now, data, None));
        assert!(!unchanged_dense_backing(&old, &now, data, Some(htile)));
        now = old;
        now[0].backing.lifetime += 1;
        assert!(!unchanged_dense_backing(&old, &now, data, Some(htile)));
        now = old;
        now[0].writer_protected = false;
        assert!(!unchanged_dense_backing(&old, &now, data, Some(htile)));
        assert!(!unchanged_dense_backing(&old, &old[1..], data, Some(htile)));
    }

    #[test]
    fn depthslice8_dense_overflow_compares_split_protected_backings() {
        let start = 0x100000;
        let run = |guest, physical, len, lifetime| BackingRun {
            guest, writer_protected: true,
            backing: DirectBacking { physical, len, lifetime, exposure: 2 },
        };
        let old = [run(start, 0x400000, 0x2000, 1), run(start + 0x2000, 0x600000, 0x2000, 2)];
        let now = [run(start, 0x400000, 0x1000, 1), run(start + 0x1000, 0x401000, 0x1000, 1), old[1]];
        let data = GuestRange { base: start, len: 0x4000 };
        assert!(super::super::feed::find_protected_backing(&old, start, start + data.len).is_none());
        assert!(unchanged_dense_backing(&old, &old, data, None));
        assert!(unchanged_dense_backing(&old, &now, data, None));
        assert!(unchanged_dense_backing(&now, &old, data, None));
        let mut moved = now;
        moved[2].backing.physical += 0x1000;
        assert!(!unchanged_dense_backing(&old, &moved, data, None));
        let mut gap = now;
        gap[1].guest += 0x100;
        assert!(!unchanged_dense_backing(&old, &gap, data, None));
    }

    #[test]
    fn depthslice8_dense_remaps_select_only_changed_components_and_ignore_padding() {
        let base = 0x100000;
        for samples in [1, 2, 4, 8] {
            let desc = SurfaceDesc { sw_mode: 24, format: 22, width: 65, height: 67, levels: 1, slices: 2, linear_pitch: None };
            let layout = if samples == 1 { NativeLayout::for_game(&desc) } else { NativeLayout::for_game_msaa(&desc, samples) }.unwrap();
            let run = |physical, exposure| BackingRun { guest: base, writer_protected: true,
                backing: DirectBacking { physical, exposure, len: 2 * layout.slice_size, lifetime: exposure } };
            let old = [run(0x200000, 1)];
            let new = [run(0x400000, 2)];
            let (x, y) = (64, 66);
            let last = samples - 1;
            let offset = sample_address(&layout, base, 0, 1, x, y, last).unwrap();
            let m = &layout.mips[0];
            assert!(m.pitch > x + 1);
            let padding = base + layout.msaa.as_deref().map_or_else(|| layout.offset(0, 1, x + 1, y), |l| l.offset(1, x + 1, y, last));
            let mut changed = RangeSet::default();
            let mut absent = RangeSet::default();
            changed.add(offset, offset + 4);
            changed.add(padding, padding + 4);
            let select = |c: &RangeSet, a: &RangeSet, n: &[BackingRun]| {
                dense_regions(&layout, base, DsPlane::Depth, 1, 0, samples, c, None, a, &old, n, false).unwrap()
            };
            let regions = select(&changed, &absent, &new);
            assert_eq!(regions.len(), 1);
            assert_eq!(regions[0].0.rect, vk::Rect2D { offset: vk::Offset2D { x: x as i32, y: y as i32 }, extent: vk::Extent2D { width: 1, height: 1 } });
            assert_eq!(regions[0].1, DenseAction { read: 1 << last, zero: 0, departing: 1 << last, unknown: false });
            assert!(select(&changed, &absent, &old).is_empty(), "same allocation and exposure");
            absent.add(offset, offset + 4);
            assert_eq!(select(&changed, &absent, &[])[0].1.zero, 1 << last);
            absent = RangeSet::default();
            changed = RangeSet::default();
            changed.add(offset + 1, offset + 4);
            let result = select(&changed, &absent, &new)[0].1;
            assert!(result.unknown);
            assert_eq!(result.read | result.zero, 0, "partial component stays unwritten");
        }
    }

    #[test]
    fn depthslice8_relocation_compares_per_sample_physical_offsets() {
        // Same logical rectangle and sample order can move to another VA.
        // A shifted pixel within the allocation is a different proof.
        let d = SurfaceDesc { sw_mode: 24, format: 22, width: 96, height: 96, levels: 1, slices: 2, linear_pitch: None };
        let layout = Arc::new(NativeLayout::for_game_msaa(&d, 4).unwrap());
        let a = Addressing { layout: layout.clone(), plane_base: 0x100000, unit_base: 0x100000 };
        let b = Addressing { layout, plane_base: 0x200000, unit_base: 0x200000 };
        let r = Rectangle { plane: DsPlane::Depth, layer: 0, level: 0, rect: vk::Rect2D {
            offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 8, height: 8 },
        } };
        assert!(a.matches(r, &b, r, 4, 65536));
        let mut moved = r;
        moved.rect.offset.x = 1;
        assert!(!a.matches(r, &b, moved, 4, 65536));
        assert!(!a.matches(r, &b, r, 4, 16));
    }

    #[test]
    fn depthslice7_remap_contents() {
        // Distinct rows in AMD's 16-pipe HTILE table at slice 1.
        assert_eq!(htile_offset(1032, 4, 1, 0, 0), Some(2048));
        assert_eq!(htile_offset(1032, 8, 1, 0, 0), Some(1024));
        assert_eq!(htile_offset(1032, 4, 1, 1024, 0), Some(32768 + 2048));
        assert_eq!(htile_offset(1032, 4, 1, 0, 512), Some(65536 + 2048));
        let src = DirectBacking { physical: 0x20000, len: 65536, lifetime: 11, exposure: 3 };
        assert!(same_allocation(src, DirectBacking { exposure: 4, ..src }));
        assert!(!same_allocation(src, DirectBacking { exposure: 5, ..src }));
        assert!(!same_allocation(src, DirectBacking { lifetime: 12, exposure: 4, ..src }));
        assert!(!same_allocation(src, DirectBacking { physical: 0x40000, exposure: 4, ..src }));
        let mut raw = OneRun { base: 0x20000, bytes: vec![0; BLOCK_BYTES as usize], save_holes: Vec::new() };
        let range = GuestRange { base: raw.base, len: BLOCK_BYTES };
        let rect = vk::Rect2D { offset: vk::Offset2D { x: 8, y: 0 }, extent: vk::Extent2D { width: 3, height: 7 } };
        let at = htile_offset(64, 2, 0, 8, 0).unwrap();
        raw.bytes[at..at+4].copy_from_slice(&0x0000_030fu32.to_le_bytes());
        for plane in [DsPlane::Depth, DsPlane::Stencil] {
            assert_eq!(prove_expanded(&raw, plane, true, range, 64, 2, 0, rect), Ok(()));
        }
        raw.bytes[at + 1] = 0;
        assert_eq!(prove_expanded(&raw, DsPlane::Depth, true, range, 64, 2, 0, rect), Ok(()));
        assert_eq!(prove_expanded(&raw, DsPlane::Stencil, true, range, 64, 2, 0, rect), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
        raw.bytes[at] = 0;
        assert_eq!(prove_expanded(&raw, DsPlane::Depth, true, range, 64, 2, 0, rect), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
    }
}

const BLOCK_WIDTH: u32 = 1024;
const BLOCK_HEIGHT: u32 = 512;
const BLOCK_BYTES: u64 = 32768;
const TILE_WIDTH: u32 = 8;

// AMD AddrLib gfx10SwizzlePattern.h, GFX10_HTILE_PATIDX and
// GFX10_HTILE_SW_PATTERN rows 4 and 5 (16 pipes, non-RB+, pipe-aligned).
// Only nibble-address bits 3..=15 are nonzero. Each tuple masks x, y, slice.
// Copyright (c) 2007-2024 Advanced Micro Devices, Inc. SPDX-License-Identifier: MIT
const HTILE_1_2_4: [(u32, u32, u32); 13] = [
    (8, 0, 0), (0, 16, 0), (64, 0, 0), (0, 64, 0), (128, 0, 0), (0, 128, 0),
    (8, 8, 8), (16, 16, 4), (64, 32, 2), (32, 64, 1), (256, 0, 0), (0, 256, 0), (512, 0, 0),
];
const HTILE_8: [(u32, u32, u32); 13] = [
    (8, 0, 0), (0, 16, 0), (64, 0, 0), (0, 64, 0), (128, 0, 0), (0, 128, 0),
    (8, 8, 4), (16, 16, 2), (64, 32, 1), (32, 64, 0), (256, 0, 0), (0, 256, 0), (512, 0, 0),
];

/// Return the metadata word offset relative to the start of this array slice.
pub(in crate::gpu::native_frame::images) fn htile_offset(width: u32, samples: u32, layer: u32, x: u32, y: u32) -> Option<usize> {
    let table = match samples {
        1 | 2 | 4 => &HTILE_1_2_4,
        8 => &HTILE_8,
        _ => return None,
    };
    // Gfx10Lib::HwlComputeHtileAddrFromCoord computes a nibble offset from
    // the input coordinates and applies the pipe XOR to the byte address.
    // The allocation and base proof established zero address XOR.
    let byte = table.iter().enumerate().fold(0, |offset, (bit, (xm, ym, zm))| {
        let parity = ((x & xm).count_ones() ^ (y & ym).count_ones() ^ (layer & zm).count_ones()) & 1;
        offset | u64::from(parity) << (bit + 2)
    });
    let block = u64::from(y / BLOCK_HEIGHT) * u64::from(width.div_ceil(BLOCK_WIDTH)) + u64::from(x / BLOCK_WIDTH);
    usize::try_from(block.checked_mul(BLOCK_BYTES)?.checked_add(byte)?).ok()
}

/// What one HTILE dword says of its 8 x 8 tile to a sampled read (`depth_layout::sampled_word`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum TileWord {
    /// The fast-clear word of this depth (the bits of an f32, 0.0 or 1.0): the tile is cleared to it.
    Clear(u32),
    /// The uncompressed word: the plane's bytes of the tile are its data.
    Plain,
}

/// The tiles of one layer a fill left a word over, by what each says (`plan_tiles`).
#[derive(Debug, Default, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct TileClears {
    /// The rectangles (in texels) of the cleared tiles with the depth bits each is cleared to: strips of one row with one value merged, and equal
    /// strips of the rows above merged.
    pub rects: Vec<(u32, vk::Rect2D)>,
    pub clear_tiles: u32,
    pub plain_tiles: u32,
}

/// The tiles of the layer `layer` of a `(width, height)` image read through the fills `runs` (sorted, disjoint, over the layer's HTILE range
/// `range`): each tile's word is the run that holds its dword, read by `read` (which sees the run, so the clear registers the run was
/// recorded with can name its value); a tile no run holds is untouched. The rule of `alias/htile_part.rs::plan_layer`, with a clear value per
/// run instead of one for the fill. One aspect at a time: a stencil-results layout is planned twice, once per aspect (`depth_layout`).
/// `samples` 1, 2, 4 and 8 have a placement (`htile_offset`: one HTILE dword covers the 8 x 8 pixels of every sample, so a rectangle of tiles
/// is a rectangle of pixels and `vkCmdClearAttachments` clears all samples of it); any other count is `EXTENT_UNPROVEN`. Err:
/// `EXTENT_UNPROVEN` (the placement is not proven for a tile) or `read`'s refusal. Pure. Cost: one `htile_offset` and one binary search per
/// tile (32,400 tiles at 1080p: about 0.2 ms, once per fill).
pub(in crate::gpu::native_frame::images) fn plan_tiles(
    (width, height): (u32, u32), samples: u32, layer: u32, range: GuestRange, runs: &[metaclear::MetaFill],
    read: &dyn Fn(&metaclear::MetaFill) -> Result<TileWord, &'static str>,
) -> Result<TileClears, &'static str> {
    use std::collections::BTreeMap;
    const TILE: u32 = 8;
    let extent = metaclear::name::EXTENT_UNPROVEN;
    let mut plan = TileClears::default();
    // The index into `plan.rects` of the strip above, by (x, width, depth bits).
    let mut above: BTreeMap<(i32, u32, u32), usize> = BTreeMap::new();
    for by in (0..height.div_ceil(TILE)).map(|r| r * TILE) {
        let mut strips: Vec<(u32, vk::Rect2D)> = Vec::new();
        // The value of the strip the previous tile of this row extends, if it was a cleared tile.
        let mut open: Option<u32> = None;
        for bx in (0..width.div_ceil(TILE)).map(|c| c * TILE) {
            let off = htile_offset(width, samples, layer, bx, by).ok_or(extent)? as u64;
            if off.checked_add(4).is_none_or(|end| end > range.len) {
                return Err(extent);
            }
            let at = range.base + off;
            let i = runs.partition_point(|f| f.hi <= at);
            let part = match runs.get(i).filter(|f| f.lo <= at) {
                Some(f) => Some(read(f)?),
                None => None,
            };
            match part {
                Some(TileWord::Clear(bits)) => {
                    plan.clear_tiles += 1;
                    let (right, bottom) = ((bx + TILE).min(width), (by + TILE).min(height));
                    match strips.last_mut().filter(|(v, _)| open == Some(*v) && *v == bits) {
                        Some((_, strip)) => strip.extent.width += right - bx,
                        None => strips.push((bits, vk::Rect2D {
                            offset: vk::Offset2D { x: bx as i32, y: by as i32 },
                            extent: vk::Extent2D { width: right - bx, height: bottom - by },
                        })),
                    }
                    open = Some(bits);
                }
                other => {
                    plan.plain_tiles += u32::from(other == Some(TileWord::Plain));
                    open = None;
                }
            }
        }
        let mut row: BTreeMap<(i32, u32, u32), usize> = BTreeMap::new();
        for (bits, strip) in strips {
            let key = (strip.offset.x, strip.extent.width, bits);
            let index = match above.get(&key).copied() {
                Some(i) => {
                    plan.rects[i].1.extent.height += strip.extent.height;
                    i
                }
                None => {
                    plan.rects.push((bits, strip));
                    plan.rects.len() - 1
                }
            };
            row.insert(key, index);
        }
        above = row;
    }
    Ok(plan)
}

/// The words `gpudetile::Job` gathers the HTILE dwords of one array slice with, in tight rows of one dword a tile (covdbz4, the shading rate
/// attachment of a pass): the kernel's address is the same XOR-linear rule `htile_offset` is, in tile units (a tile is the 8 x 8 pixels one HTILE
/// dword covers, so a pattern mask of the table is its pixel mask shifted right by 3, and the block is 128 x 64 tiles of 4 bytes, 32 KiB).
/// `src` is byte 0 of the slice (the base plus `layer` slices), and the layer index enters only through the slice word (the parity of
/// `layer & zm` of each table row, as `htile_offset`). None for a sample count the table does not have. Words: [src_off, w, h, tx, ty,
/// pitch_blocks, shifts (block_log2 15, lw 7, lh 6, elem_log2 2), count, slice word, lo, hi, slab, masks x | y << 16 of address bits 0 to 15].
pub(in crate::gpu::native_frame::images) fn htile_rate_gather(width: u32, height: u32, samples: u32, layer: u32) -> Option<[u32; 28]> {
    let table = match samples {
        1 | 2 | 4 => &HTILE_1_2_4,
        8 => &HTILE_8,
        _ => return None,
    };
    let (tw, th) = (width.div_ceil(TILE_WIDTH), height.div_ceil(TILE_WIDTH));
    if tw == 0 || th == 0 {
        return None;
    }
    let pitch = width.div_ceil(BLOCK_WIDTH);
    let bytes = u64::from(pitch) * u64::from(height.div_ceil(BLOCK_HEIGHT)) * BLOCK_BYTES;
    let mut words = [0u32; 28];
    words[1] = tw;
    words[2] = th;
    words[5] = pitch;
    // Elements of 4 bytes (log2 2) in blocks of 2^15 bytes: 128 x 64 tiles.
    words[6] = 15 | 7 << 8 | 6 << 16 | 2 << 24;
    words[7] = tw.checked_mul(th)?;
    words[10] = u32::try_from(bytes).ok()?;
    for (bit, &(xm, ym, zm)) in table.iter().enumerate() {
        let at = bit + 2;
        words[8] |= ((layer & zm).count_ones() & 1) << at;
        words[12 + at] = (xm >> 3) | ((ym >> 3) << 16);
    }
    Some(words)
}

fn expanded(word: u32, plane: DsPlane, tiled_stencil: bool) -> bool {
    // AMD PAL Gfx9Htile::GetInitialValue: ZMask=0xf means "No Z
    // compression", SMem=0x3 "No stencil compression" in the Z/S layout.
    match plane {
        DsPlane::Depth => word & 0xf == 0xf,
        DsPlane::Stencil => tiled_stencil && (word >> 8) & 3 == 3,
    }
}

pub(in crate::gpu::native_frame::images) fn classify_tile(word: u32, plane: DsPlane, tiled_stencil: bool, payload: Option<(u32, u32)>) -> TileSource {
    if expanded(word, plane, tiled_stencil) {
        return TileSource::Expanded;
    }
    // PAL Gfx9Htile::GetClearValue and GetPlaneMask. Equal depth
    // bounds and the two stencil test results describe the clear shape,
    // but neither gives the original depth/stencil value.
    let (clear, mask) = match plane {
        DsPlane::Depth if tiled_stencil => (word & 0x0003_f00f == 0, 0xffff_fc0f),
        DsPlane::Depth => (word & 0xf == 0 && (word >> 18) == (word >> 4) & 0x3fff, u32::MAX),
        DsPlane::Stencil => (tiled_stencil && word & 0x3f0 == 0xf0, 0x3f0),
    };
    if !clear {
        return TileSource::Unproven(name::IMAGE_GUEST_BYTES_COMPRESSED);
    }
    match payload {
        Some((encoded, value)) if (encoded ^ word) & mask == 0 => TileSource::Clear(value),
        _ => TileSource::Unproven(CLEAR_VALUE_UNPROVEN),
    }
}

fn classify_regions(
    bytes: &[u8], plane: DsPlane, tiled_stencil: bool, (width, height): (u32, u32),
    samples: u32, layer: u32, rect: vk::Rect2D,
) -> Result<Vec<(vk::Rect2D, TileSource)>, &'static str> {
    let extent = metaclear::name::EXTENT_UNPROVEN;
    let x = u32::try_from(rect.offset.x).map_err(|_| extent)?;
    let y = u32::try_from(rect.offset.y).map_err(|_| extent)?;
    let r = x.checked_add(rect.extent.width).ok_or(extent)?;
    let b = y.checked_add(rect.extent.height).ok_or(extent)?;
    if x == r || y == b || r > width || b > height { return Err(extent) }
    let mut regions: Vec<(vk::Rect2D, TileSource)> = Vec::new();
    let mut above: BTreeMap<(i32, u32), usize> = BTreeMap::new();
    for by in ((y / TILE_WIDTH * TILE_WIDTH)..b).step_by(TILE_WIDTH as usize) {
        let mut strips: Vec<(vk::Rect2D, TileSource)> = Vec::new();
        let top = y.max(by);
        let bottom = b.min(by + TILE_WIDTH);
        for bx in ((x / TILE_WIDTH * TILE_WIDTH)..r).step_by(TILE_WIDTH as usize) {
            let at = htile_offset(width, samples, layer, bx, by).ok_or(extent)?;
            let word = u32::from_le_bytes(bytes.get(at..at.checked_add(4).ok_or(extent)?)
                .ok_or(extent)?.try_into().unwrap());
            let state = classify_tile(word, plane, tiled_stencil, None);
            let left = x.max(bx);
            let right = r.min(bx + TILE_WIDTH);
            if let Some((strip, _)) = strips.last_mut().filter(|(_, last)| *last == state) {
                strip.extent.width += right - left;
            } else {
                strips.push((vk::Rect2D { offset: vk::Offset2D { x: left as i32, y: top as i32 },
                    extent: vk::Extent2D { width: right - left, height: bottom - top } }, state));
            }
        }
        let mut row = BTreeMap::new();
        for (strip, source) in strips {
            let key = (strip.offset.x, strip.extent.width);
            let index = match above.get(&key).copied().filter(|&i| regions[i].1 == source) {
                Some(i) => {
                    regions[i].0.extent.height += strip.extent.height;
                    i
                }
                None => {
                    regions.push((strip, source));
                    regions.len() - 1
                }
            };
            row.insert(key, index);
        }
        above = row;
    }
    Ok(regions)
}

#[cfg(test)]
fn prove_expanded(
    arena: &dyn Arena, plane: DsPlane, tiled_stencil: bool, range: GuestRange,
    width: u32, samples: u32, layer: u32, rect: vk::Rect2D,
) -> Result<(), &'static str> {
    let extent = metaclear::name::EXTENT_UNPROVEN;
    if arena.gpu_written(range) || arena.gpu_image_dirty(range) || arena.save_hole(range).is_some() || arena.non_resident(range) {
        return Err(name::IMAGE_GUEST_BYTES_COMPRESSED);
    }
    let x = u32::try_from(rect.offset.x).map_err(|_| extent)?;
    let y = u32::try_from(rect.offset.y).map_err(|_| extent)?;
    let r = x.checked_add(rect.extent.width).ok_or(extent)?;
    let b = y.checked_add(rect.extent.height).ok_or(extent)?;
    if x == r || y == b || r > width {
        return Err(extent);
    }
    let len = usize::try_from(range.len).map_err(|_| extent)?;
    let mut htile = Vec::new();
    htile.try_reserve_exact(len).map_err(|_| name::IMAGE_UPLOAD)?;
    htile.resize(len, 0);
    arena.read(range, &mut htile)?;
    for y in ((y / TILE_WIDTH * TILE_WIDTH)..b).step_by(TILE_WIDTH as usize) {
        for x in ((x / TILE_WIDTH * TILE_WIDTH)..r).step_by(TILE_WIDTH as usize) {
            let index = htile_offset(width, samples, layer, x, y).ok_or(extent)?;
            let word = htile.get(index..index.checked_add(4).ok_or(extent)?).ok_or(extent)?;
            if !expanded(u32::from_le_bytes(word.try_into().unwrap()), plane, tiled_stencil) {
                return Err(name::IMAGE_GUEST_BYTES_COMPRESSED);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod rate_tests {
    use super::*;

    /// The kernel's address arithmetic for a thin layout (the one `gpudetile` tests as `emulate`), on the words `htile_rate_gather` gives.
    fn gathered(w: &[u32; 28], el: u32) -> u64 {
        let (src_off, ww, pitch, shifts, zxor) = (w[0], w[1], w[5], w[6], w[8]);
        let (bl, lw, lh) = (shifts & 0xff, (shifts >> 8) & 0xff, (shifts >> 16) & 0xff);
        let (x, y) = (el % ww, el / ww);
        let mut inner = 0u32;
        for i in 0..16 {
            let m = w[12 + i];
            inner |= (((x & (m & 0xffff)).count_ones() + (y & (m >> 16)).count_ones()) & 1) << i;
        }
        u64::from(src_off) + ((u64::from(y >> lh) * u64::from(pitch) + u64::from(x >> lw)) << bl) + u64::from(inner ^ zxor)
    }

    /// The gather words reproduce `htile_offset` for every tile, in every table (1, 2, 4 and 8 samples) and slice index of a few extents, among
    /// them sizes that are not a whole block and a width of more than one block row.
    #[test]
    fn covdbz4_the_htile_gather_words_reproduce_the_htile_offset_of_every_tile() {
        let mut checked = 0u64;
        for (width, height) in [(64u32, 64u32), (130, 77), (1032, 100), (1920, 1080), (2048, 600), (7, 5)] {
            for samples in [1u32, 2, 4, 8] {
                for layer in [0u32, 1, 3, 6, 15] {
                    let w = htile_rate_gather(width, height, samples, layer).expect("words");
                    let (tw, th) = (w[1], w[2]);
                    assert_eq!(w[7], tw * th);
                    for el in 0..tw * th {
                        let (x, y) = (el % tw, el / tw);
                        let want = htile_offset(width, samples, layer, x * TILE_WIDTH, y * TILE_WIDTH).expect("offset") as u64;
                        assert_eq!(gathered(&w, el), want, "{width}x{height} samples {samples} layer {layer} tile {x},{y}");
                        assert!(gathered(&w, el) < u64::from(w[10]), "inside the slice bytes");
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 100_000, "{checked}");
        assert!(htile_rate_gather(64, 64, 3, 0).is_none());
        assert!(htile_rate_gather(0, 64, 1, 0).is_none());
    }
}

#[cfg(test)]
mod sampled_tiles_tests {
    use super::*;

    const BASE: u64 = 0x2000_0000;

    fn fill(lo: u64, word: u32) -> metaclear::MetaFill {
        metaclear::MetaFill { lo, hi: lo + 4, word, index: 0 }
    }

    /// Reads 1 as a clear to 0.0, 2 as a clear to 1.0, 3 as the uncompressed word, anything else is the refusal.
    fn read(f: &metaclear::MetaFill) -> Result<TileWord, &'static str> {
        match f.word {
            1 => Ok(TileWord::Clear(0.0f32.to_bits())),
            2 => Ok(TileWord::Clear(1.0f32.to_bits())),
            3 => Ok(TileWord::Plain),
            _ => Err(metaclear::name::HTILE_WORD),
        }
    }

    fn at(width: u32, x: u32, y: u32) -> u64 {
        BASE + htile_offset(width, 1, 0, x, y).unwrap() as u64
    }

    #[test]
    fn a_word_names_its_own_value_so_a_neighbour_of_another_value_makes_its_own_rectangle() {
        let range = GuestRange { base: BASE, len: 0x8000 };
        let w = 32;
        let mut runs = vec![fill(at(w, 0, 0), 1), fill(at(w, 8, 0), 1), fill(at(w, 16, 0), 2), fill(at(w, 24, 8), 3)];
        runs.sort_by_key(|f| f.lo);
        let plan = plan_tiles((32, 16), 1, 0, range, &runs, &read).unwrap();
        let zero = 0.0f32.to_bits();
        let one = 1.0f32.to_bits();
        assert_eq!(plan.rects, vec![
            (zero, vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 16, height: 8 } }),
            (one, vk::Rect2D { offset: vk::Offset2D { x: 16, y: 0 }, extent: vk::Extent2D { width: 8, height: 8 } }),
        ]);
        assert_eq!((plan.clear_tiles, plan.plain_tiles), (3, 1));
    }

    #[test]
    fn equal_strips_of_one_value_merge_down_and_a_strip_of_another_value_does_not() {
        let range = GuestRange { base: BASE, len: 0x8000 };
        let w = 16;
        // Rows of two tiles: the upper row both 0.0, the lower row 0.0 then 1.0.
        let mut runs = vec![fill(at(w, 0, 0), 1), fill(at(w, 8, 0), 1), fill(at(w, 0, 8), 1), fill(at(w, 8, 8), 2)];
        runs.sort_by_key(|f| f.lo);
        let plan = plan_tiles((16, 16), 1, 0, range, &runs, &read).unwrap();
        let zero = 0.0f32.to_bits();
        let one = 1.0f32.to_bits();
        assert_eq!(plan.rects, vec![
            (zero, vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 16, height: 8 } }),
            (zero, vk::Rect2D { offset: vk::Offset2D { x: 0, y: 8 }, extent: vk::Extent2D { width: 8, height: 8 } }),
            (one, vk::Rect2D { offset: vk::Offset2D { x: 8, y: 8 }, extent: vk::Extent2D { width: 8, height: 8 } }),
        ]);
    }

    #[test]
    fn a_word_no_rule_reads_and_a_range_too_short_are_refused() {
        let range = GuestRange { base: BASE, len: 0x8000 };
        let w = 16;
        assert_eq!(plan_tiles((16, 16), 1, 0, range, &[fill(at(w, 0, 0), 9)], &read), Err(metaclear::name::HTILE_WORD));
        assert_eq!(plan_tiles((16, 16), 1, 0, GuestRange { base: BASE, len: 4 }, &[], &read), Err(metaclear::name::EXTENT_UNPROVEN));
        for samples in [0, 3, 5, 16] {
            assert_eq!(plan_tiles((16, 16), samples, 0, range, &[], &read), Err(metaclear::name::EXTENT_UNPROVEN), "samples {samples}");
        }
        let none = plan_tiles((16, 16), 1, 0, range, &[fill(BASE + 0x7000, 1)], &read).unwrap();
        assert_eq!((none.clear_tiles, none.plain_tiles, none.rects.len()), (0, 0, 0));
    }

    /// A multisampled image has a placement for 2, 4 and 8 samples (one dword covers the 8 x 8 pixels of every sample): the same rectangles of
    /// pixels come out, with the tile addresses each count's table gives.
    #[test]
    fn a_multisampled_layer_is_planned_as_rectangles_of_pixels() {
        let range = GuestRange { base: BASE, len: 0x8000 };
        for samples in [2u32, 4, 8] {
            for layer in [0u32, 1, 3] {
                let w = 16;
                let place = |x: u32, y: u32| BASE + htile_offset(w, samples, layer, x, y).unwrap() as u64;
                let mut runs = vec![fill(place(0, 0), 1), fill(place(8, 0), 1), fill(place(8, 8), 2)];
                runs.sort_by_key(|f| f.lo);
                let plan = plan_tiles((16, 16), samples, layer, range, &runs, &read).unwrap();
                let rect = |x, y, w, h| vk::Rect2D { offset: vk::Offset2D { x, y }, extent: vk::Extent2D { width: w, height: h } };
                assert_eq!(plan.rects, vec![
                    (0.0f32.to_bits(), rect(0, 0, 16, 8)),
                    (1.0f32.to_bits(), rect(8, 8, 8, 8)),
                ], "samples {samples} layer {layer}");
                assert_eq!((plan.clear_tiles, plan.plain_tiles), (3, 0));
            }
        }
        // The 8 sample table puts a layer's tiles somewhere other than the 1, 2 and 4 sample table does.
        assert_ne!(htile_offset(64, 8, 1, 8, 8), htile_offset(64, 4, 1, 8, 8));
        assert_eq!(htile_offset(64, 2, 1, 8, 8), htile_offset(64, 4, 1, 8, 8));
    }
}

/// G487 (l19/hang.md 3.4): a depth target the game moves keeps its GPU depth. The tests make up the allocation table's answers and the watch's.
#[cfg(test)]
mod depth_move_proof_tests {
    use super::*;
    use std::cell::Cell;

    fn backing(physical: u64, len: u64, lifetime: u64, exposure: u64) -> DirectBacking {
        DirectBacking { physical, len, lifetime, exposure }
    }

    fn run(guest: u64, b: DirectBacking) -> BackingRun {
        BackingRun { guest, backing: b, writer_protected: false }
    }

    /// A backing that survived protected is kept protected and the watch is never asked; a claim that is missing, or that the watch refuses, is
    /// kept unproven with the reason; a claim the watch proves is kept watched. Every outcome is a kept copy (G487).
    #[test]
    fn depthslice8_move_proof_keeps_every_backing_and_names_how() {
        let asked = Cell::new(0);
        let watch = |ok: bool| { let asked = &asked; move |_: (u64, u64), _: u64| { asked.set(asked.get() + 1); if ok { Ok(()) } else { Err("cpu_marked") } } };
        assert_eq!(move_proof(true, Ok(((0x1000, 0x2000), 7)), watch(false)), MoveProof::Protected);
        assert_eq!(move_proof(true, Err("no_stamp"), watch(false)), MoveProof::Protected);
        assert_eq!(asked.get(), 0, "a protected backing needs no watch");
        assert_eq!(move_proof(false, Err("no_stamp"), watch(true)), MoveProof::Unproven("no_stamp"));
        assert_eq!(move_proof(false, Err("no_view"), watch(true)), MoveProof::Unproven("no_view"));
        assert_eq!(asked.get(), 0, "no claim, no watch");
        assert_eq!(move_proof(false, Ok(((0x1000, 0x2000), 7)), watch(false)), MoveProof::Unproven("cpu_marked"));
        assert_eq!(move_proof(false, Ok(((0x1000, 0x2000), 7)), watch(true)), MoveProof::Watched { view: (0x1000, 0x2000), stamp: 7 });
        assert_eq!(asked.get(), 2);
        assert!(MoveProof::Unproven("x").carried() && MoveProof::Watched { view: (0, 1), stamp: 0 }.carried() && !MoveProof::Protected.carried());
    }

    /// The single view of a moved backing: the guest address the same physical bytes are mapped at now, with the identity the table holds now.
    /// Must change nothing: a run elsewhere is skipped. No run, a run that does not hold the whole region, or another allocation names its reason.
    #[test]
    fn depthslice8_current_view_is_the_one_run_of_the_same_allocation() {
        let old = backing(0xb0000, 0x10000, 6, 1);
        let moved = run(0x4000_0000, backing(0xb0000, 0x34000, 6, 2));
        let (view, now) = current_view(old, &[run(0x1000, backing(0x9000_0000, 0x1000, 1, 1)), moved]).unwrap();
        assert_eq!(view, (0x4000_0000, 0x4001_0000));
        assert_eq!(now, backing(0xb0000, 0x10000, 6, 2));
        // A region inside a larger run keeps its offset.
        let inner = backing(0xb4000, 0x4000, 6, 1);
        assert_eq!(current_view(inner, &[moved]).unwrap().0, (0x4000_4000, 0x4000_8000));
        // The exposure may be as it was or one more (the remap); two more is another story.
        assert!(current_view(old, &[run(0x4000_0000, backing(0xb0000, 0x10000, 6, 1))]).is_ok());
        assert_eq!(current_view(old, &[run(0x4000_0000, backing(0xb0000, 0x10000, 6, 3))]), Err("identity_changed"));
        assert_eq!(current_view(old, &[run(0x4000_0000, backing(0xb0000, 0x10000, 7, 2))]), Err("identity_changed"));
        // Unmapped, or mapped only in part: no single view.
        assert_eq!(current_view(old, &[]), Err("no_view"));
        assert_eq!(current_view(old, &[run(0x4000_0000, backing(0xb0000, 0x8000, 6, 2))]), Err("no_view"));
        assert_eq!(current_view(backing(u64::MAX - 1, 0x10, 6, 1), &[moved]), Err("no_view"));
    }

    /// With no stamp (no whole GPU write was recorded) or no allocation of that physical address, the departure is kept unproven, not dropped.
    #[test]
    fn depthslice8_departure_without_a_stamp_or_a_table_entry_is_kept_unproven() {
        let b = backing(0xfeed_0000, 0x10000, 99, 1);
        assert_eq!(departure_proof(None, b, &[]), MoveProof::Unproven("no_stamp"));
        assert_eq!(departure_proof(Some(5), b, &[]), MoveProof::Unproven("no_view"));
        let mapped = [run(0x5000_0000, backing(0xfeed_0000, 0x10000, 99, 2))];
        assert!(matches!(departure_proof(Some(5), b, &mapped), MoveProof::Unproven(_)), "no watch in a unit test: kept, never dropped");
    }

    /// A copy kept without a protected writer is let go after `UNPROVEN_KEEP_ROUNDS` rounds, not before.
    #[test]
    fn depthslice8_unproven_copy_ages_out_after_the_keep_rounds() {
        let mut age = 0;
        for round in 1..=UNPROVEN_KEEP_ROUNDS {
            age = next_age(age).unwrap_or_else(|| panic!("round {round} still keeps the copy"));
            assert_eq!(age, round);
        }
        assert_eq!(next_age(age), None);
        assert_eq!(next_age(u32::MAX), None);
    }

    /// The write stamps of dense depth images: set, replaced, dropped by an unwatchable write, and forgotten with the image.
    #[test]
    fn depthslice8_depth_moves_keep_the_last_whole_write_stamp_per_image() {
        let mut moves = DepthMoves::default();
        assert_eq!(moves.written_stamp(0x1000), None);
        moves.set_written(0x1000, Some(4));
        moves.set_written(0x2000, Some(9));
        moves.set_written(0x1000, Some(6));
        assert_eq!((moves.written_stamp(0x1000), moves.written_stamp(0x2000)), (Some(6), Some(9)));
        moves.set_written(0x1000, None);
        assert_eq!(moves.written_stamp(0x1000), None);
        moves.retain_written(|base| base != 0x2000);
        assert_eq!(moves.written_stamp(0x2000), None);
        assert!(moves.is_empty());
    }

    /// The counts and the capped log line: each name counts once per call.
    #[test]
    fn depthslice8_move_counts_are_by_name() {
        let before = depth_move_counts();
        count_move(&MOVES_UNPROVEN, DEPTH_MOVE_WRITER_UNPROVEN, 0x1000, "no_stamp", || "detail".to_string());
        count_move(&MOVES_UNPREPARED, DEPTH_MOVE_UNPREPARED, 0x1000, SOURCE_UNPROVEN, String::new);
        count_move(&MOVES_NOT_KEPT, DEPTH_MOVE_NOT_KEPT, 0x1000, SCRATCH_FULL, String::new);
        let after = depth_move_counts();
        assert!(after.unproven > before.unproven && after.unprepared > before.unprepared && after.not_kept > before.not_kept);
        assert_eq!(DEPTH_MOVE_WRITER_UNPROVEN, "depth_move_writer_unproven");
    }
}
