//! Route C of the partially-resident textures (DRAFT-B, piece prtb6dense): the dense image the named fallbacks send an image to.
//!
//! An image whose span holds non-resident bytes (the arena's `non_resident` spans: memory not mapped inside a PRT aperture) is made as
//! sparse (route B, prtb2make) where the device offers it; where it does not, one of the fallback names ([`FALLBACKS`]) sends it here.
//! Here it is the dense image of today (`placer.bind_on`, memory for the whole reserved span), with every non-resident span uploaded as zero
//! bytes (`Arena::read_texture` already gives zero bytes under a span) and the fallback name noted once per image (`fill_lines`). The read of
//! it is not refused (owner G391, 12-10: no stop for want of a console; the value is the one a strict device gives, zero bytes decoded).
//!
//! A read over an unmapped page of it is the device's value: `NativeImages::dense_reach` (`images/alias/resident_reach.rs`) names the image's non-resident
//! spans, cut to the reach (`Dense::device_ranges`), as the zero bytes it holds, the way a sparse image's unbound block is named (unit N22-KC, K7), so no reader
//! of the image is refused `arena_gap` for them and no run or version is asked of memory the game does not hold.
//!
//! The game's own map and unmap calls keep it in step ([`NativeImages::dense_apply`], called with the change log's events by the feed piece
//! prtb4feed): a layer whose bytes are now wholly unmapped is overwritten with zero bytes by `vkCmdCopyBufferToImage` from a zero buffer
//! (a compressed colour format has no clear, and a depth plane is written by a copy as `fill` writes it); a layer that became mapped or is
//! cut by the change is read again from the arena by the upload path (`upload_layers_from`: zero bytes under what is still unmapped).
//!
//! A multisampled image (piece prtb8msaa, `msaaimg`) takes this route too, and every copy into it goes through the engine's own kernels, never a buffer-image copy
//! (Vulkan, `vkCmdCopyBufferToImage`: "dstImage must have a sample count equal to VK_SAMPLE_COUNT_1_BIT"): its first contents (`NativeImages::fill_msaa`), the zero
//! bytes of a layer the game unmapped and the layer read again after a map (`dense_apply` below: one `msaa_image_store` dispatch a layer over every sample plane, from
//! a zero buffer or from the layer's detiled planes), and its sync back (`msaa_image_load`, `guestsync`). A depth image's contents have no kernel
//! (`image_msaa_depth_contents_unserved`) and a device without `shaderStorageImageMultisample` has none (`image_msaa_storage_unsupported`): the layers keep what
//! they held and the name is the image's hole. Which layers are written is the single-sample rule's (`changes`): only a layer the change met.
//!
//! Sources, quoted from the Vulkan specification:
//! - Sparse Resources, `VkPhysicalDeviceSparseProperties::residencyNonResidentStrict`: "access to non-resident regions of resources will be
//!   guaranteed to return values as if the resource was populated with 0". The dense image gives the same value by holding zero bytes there.
//! - `vkCmdCopyBufferToImage`: copies buffer data to image subresources; with `bufferRowLength` and `bufferImageHeight` 0 the rows are tightly
//!   packed by the image extent, which is the layout the upload path's staging already uses (`Region`). A depth aspect copy of a 32-bit float
//!   plane takes the buffer's bytes as the float, so zero bytes are 0.0. `vkCmdClearColorImage` is not used: it is not valid on a block
//!   compressed format ("image must not have a compressed or depth/stencil format").
//! - `VkPhysicalDeviceFeatures::sparseBinding` ("whether resource memory can be managed at opaque sparse block level instead of at the object
//!   level"), `sparseResidencyImage2D` ("whether the device can access partially resident 2D images with 1 sample per pixel") and
//!   `sparseResidencyImage3D` (the same for 3D images): without them a sparse image cannot be created, so the dense route is the only one.
//!   `VK_QUEUE_SPARSE_BINDING_BIT` ("queues in this queue family support sparse memory management operations"): without a family that has it
//!   `vkQueueBindSparse` has no queue. The device facts enter only as the device reports them (`SparseOffer`, owner G372): no card, vendor or
//!   driver key.
//!
//! What this route does not do, by name: a write to a non-resident region of the dense image lands in its memory (the device discards it
//! on a sparse image), and is zeroed again only by the next unmap of the layer; the memory is the whole reserved span (1-1: about 996 MiB
//! against 546 MiB sparse). Both are the price of a device without sparse images, not a refusal.
//!
//! Per-frame cost: none unless the game maps or unmaps inside a dense image. Creation: one `non_resident` query of the image's span and, for
//! a PRT image, one `non_resident_spans` query; nothing per draw or dispatch. A change set: one `non_resident_spans` query and one cut per
//! layer of each dense image the change meets, one zero buffer for all the layers zeroed by the call (host memory, held to the frame's fence)
//! with one `vkCmdCopyBufferToImage` per call and image (a region per level of each layer), and the refilled layers' staging as the
//! creation's upload does. A multisampled image (prtb8msaa): one host zero buffer for all its zeroed layers (`layer_bytes` of the largest) and the refilled layers'
//! staging, each readable by the GPU by address, and one store-kernel dispatch per written layer over every sample plane (`msaa_store_layers`: one storage view
//! made once, two barriers a call); the CPU work is the detile of each refilled layer, as for any image. Per draw and dispatch: nothing.

use crate::gpu::native_frame::issue::allwhy::what_if::wifimg::fence::{self as wf, Predicate};
use super::super::*;
use super::feed::MapLog;
use super::{MapEvent, SparseOffer};
use crate::gpu::native_frame::resource::{Backing, checked_end};
use std::ops::Range;
use rdna::seal::{Evaluation, EvaluationPolicy, Off, RowKey};

/// Names that send an image to route C, including saved replay's map-order fallback. `prt_replay_map_change` and `prt_change_log_overflow` are
/// notes of sparse images, not fallbacks, and `prt_nonresident_device_value` is the count of a read; none of them sends an image here.
pub const FALLBACKS: [&str; 13] = [
    name::PRT_DEVICE_NOT_STRICT,
    name::PRT_SPARSE_UNSUPPORTED,
    name::PRT_SPARSE_NO_QUEUE,
    name::PRT_SPARSE_FORMAT_UNSUPPORTED,
    name::PRT_SPARSE_SINGLE_MIPTAIL,
    name::PRT_BIND_GRANULARITY,
    name::PRT_BIND_OUTSIDE_SUBRESOURCE,
    name::PRT_BIND_TAIL_RANGE,
    name::PRT_BIND_MEMORY_RANGE,
    name::PRT_BIND_MEMORY_TYPE,
    name::PRT_BIND_ALIAS,
    name::PRT_PAGE_POOL_FULL,
    name::PRT_REPLAY_MAP_ORDER_UNPROVEN,
];

impl Entry {
    pub(in crate::gpu::native_frame::images) fn replay_map_order_unproven(&self) -> bool {
        self.dense.as_ref().is_some_and(|dense| dense.fallback == name::PRT_REPLAY_MAP_ORDER_UNPROVEN)
    }
}

/// Where an image goes: today's path, or route C under the fallback name that sent it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// Not this route's: made as before.
    Normal,
    /// The dense image with zero bytes under its non-resident spans, noted under the name.
    Dense(&'static str),
}

impl Route {
    pub fn is_dense(self) -> bool {
        matches!(self, Route::Dense(_))
    }
}

/// The route a fallback name gives: `Dense` for each of [`FALLBACKS`] and for `attempt::PRT_VOLUME_VIEW2D_DENSE` (a volume the game views as 2D: not a
/// device fallback, so not in the list the device tests enumerate), `Normal` for no name and for any other (a note or a value name never sends an image here).
pub fn route_of(fallback: Option<&str>) -> Route {
    use super::attempt::PRT_VOLUME_VIEW2D_DENSE;
    match fallback {
        Some(n) if n == PRT_VOLUME_VIEW2D_DENSE => Route::Dense(PRT_VOLUME_VIEW2D_DENSE),
        _ => match fallback.and_then(|n| FALLBACKS.iter().find(|f| **f == n)) {
            Some(f) => Route::Dense(f),
            None => Route::Normal,
        },
    }
}

/// A dense replacement uses the old native image only where its bound
/// backing survived. Every retained clip still needs a current content
/// receipt and copy order. This plan grants neither.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) enum MigrationSource {
    Retain { old: Backing, current: Backing },
    Import(Backing),
    NonResident,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) struct MigrationClip {
    pub bytes: GuestRange,
    pub source: MigrationSource,
}

#[derive(Debug)]
pub(in crate::gpu::native_frame) struct MigrationUnit {
    pub part: super::Part,
    pub clips: Vec<MigrationClip>,
}

impl MigrationUnit {
    /// Native same-format copies for a retained block or mip tail. A mixed
    /// unit has no whole-unit copy. The recorder requires ordered source
    /// receipts for every region before it records any of these copies.
    pub(in crate::gpu::native_frame) fn retained_copies(
        &self, record: &super::make::SparseRecord, primary: vk::ImageAspectFlags,
    ) -> Result<Vec<vk::ImageCopy>, &'static str> {
        use super::{Part, Tail, units::Place};
        if !matches!(primary, vk::ImageAspectFlags::COLOR | vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
            return Err(name::PRT_BIND_GRANULARITY);
        }
        if self.clips.is_empty() || self.clips.iter().any(|clip| !matches!(clip.source, MigrationSource::Retain { .. })) {
            return Ok(Vec::new());
        }
        let stencil = vk::ImageAspectFlags::STENCIL;
        let (fs, geometry, aspects) = match self.part {
            Part::Stencil(_) | Part::StencilTail(_) => {
                let plane = record.extra.stencil.as_ref().ok_or(name::PRT_BIND_GRANULARITY)?;
                (&plane.fs, &plane.levels, [stencil, vk::ImageAspectFlags::empty()])
            }
            _ if record.stencil.is_some() && record.extra.stencil.is_none() && primary == vk::ImageAspectFlags::DEPTH =>
                (&record.fs, &record.geom, [primary, stencil]),
            _ => (&record.fs, &record.geom, [primary, vk::ImageAspectFlags::empty()]),
        };
        let mut copies = Vec::new();
        let mut copy = |mip, layer, count, [x, y, z]: [u32; 3], [width, height, depth]: [u32; 3]| {
            for aspect in aspects.into_iter().filter(|aspect| !aspect.is_empty()) {
                let subresource = vk::ImageSubresourceLayers::default().aspect_mask(aspect)
                    .mip_level(mip).base_array_layer(layer).layer_count(count);
                let offset = vk::Offset3D { x: x as i32, y: y as i32, z: z as i32 };
                copies.push(vk::ImageCopy::default().src_subresource(subresource).dst_subresource(subresource)
                    .src_offset(offset).dst_offset(offset).extent(vk::Extent3D { width, height, depth }));
            }
        };
        match (self.part, record.place(self.part)) {
            (_, Some(Place::Blocks { mip_level, array_layer, offset, extent, .. })) => {
                copy(mip_level, array_layer, 1, offset, extent);
            }
            (Part::Tail(Tail { layer }) | Part::StencilTail(Tail { layer }), Some(Place::Opaque { .. })) => {
                let (first, last) = super::units::part_levels(fs, record.levels, self.part);
                let (layer, count) = if fs.single_miptail() { (0, record.layers) } else { (layer, 1) };
                for level in first..=last {
                    let geom = geometry.get(level as usize).ok_or(name::PRT_BIND_GRANULARITY)?;
                    copy(level, layer, count, [0; 3], [geom.texel_w, geom.texel_h, geom.depth]);
                }
            }
            _ => return Err(name::PRT_BIND_GRANULARITY),
        }
        Ok(copies)
    }
}

/// Snapshots for the one failed sparse image, ordered by guest address.
/// `before` contains only backing still bound to the old native image. O
/// must have checked intervening changes and retained the same mapping for
/// any source offered from it. `after` and `unmapped` describe one current
/// map snapshot including every plane; a gap in proof is not a sparse hole.
pub(in crate::gpu::native_frame) struct MigrationMap<'a> {
    pub generation: u64,
    pub before: &'a [Backing],
    pub after: &'a [Backing],
    pub unmapped: &'a [GuestRange],
}

impl MigrationMap<'_> {
    /// The late refusal leaves the old Vulkan binds intact. Classify the
    /// old image's actual blocks and tails before allocating a dense image.
    /// A cut through a unit stays split: the recorder must use native texel
    /// coverage or a real producer for each clip, or leave the bind refused.
    pub(in crate::gpu::native_frame) fn plan(
        &self, why: &'static str, record: &super::make::SparseRecord, planes: &super::host::ImagePlanes,
    ) -> Result<Vec<MigrationUnit>, &'static str> {
        use super::Residency;
        use crate::gpu::native_frame::images::alias::{run_bytes, validate_runs};
        if why != name::PRT_BIND_GRANULARITY { return Err(why); }
        if (record.layers, record.levels, &record.fs) != (planes.primary.layers, planes.primary.levels, &planes.primary.fs)
            || record.block_mode != super::units::block_mode(&planes.primary.layout, &record.fs)
            || record.units.is_empty()
        {
            return Err(why);
        }
        validate_runs(self.before)?;
        validate_runs(self.after)?;
        if self.after.iter().any(|run| run.mark.map != self.generation)
            || self.before.iter().any(|run| run.mark.map > self.generation)
        {
            return Err("resource_alias_unproven");
        }
        let mut end = 0;
        for &gap in self.unmapped {
            if gap.base < end { return Err("resource_alias_unproven"); }
            end = checked_end(gap)?;
            let first = self.after.partition_point(|&run| run_bytes(run).base + run_bytes(run).len <= gap.base);
            if self.after.get(first).is_some_and(|&run| run_bytes(run).base < end) {
                return Err("resource_alias_unproven");
            }
        }

        let mut plan = Vec::new();
        for &(part, residency) in &record.units {
            if matches!(part, super::Part::Meta(_)) { continue; }
            if !record.place(part).is_some_and(|place| place.bytes() > 0) { return Err(why); }
            let ranges = super::units::replay_unit_ranges(planes, part).ok_or(why)?;
            let mut clips = Vec::new();
            for (lo, hi) in ranges {
                if lo >= hi { return Err(why); }
                self.split(lo, hi, residency == Residency::Resident, &mut clips)?;
            }
            if clips.is_empty() { return Err(why); }
            plan.push(MigrationUnit { part, clips });
        }
        if plan.is_empty() { return Err(why); }
        Ok(plan)
    }

    fn split(&self, mut at: u64, end: u64, bound: bool, clips: &mut Vec<MigrationClip>) -> Result<(), &'static str> {
        use crate::gpu::native_frame::images::alias::{run_bytes, same_mapping};
        let run_end = |run| { let bytes = run_bytes(run); bytes.base + bytes.len };
        let gap_end = |gap: GuestRange| gap.base + gap.len;
        let mut old_index = self.before.partition_point(|&run| run_end(run) <= at);
        let mut new_index = self.after.partition_point(|&run| run_end(run) <= at);
        let mut gap_index = self.unmapped.partition_point(|&gap| gap_end(gap) <= at);
        while at < end {
            let current = self.after.get(new_index).copied().filter(|&run| run_bytes(run).base <= at);
            let gap = self.unmapped.get(gap_index).copied().filter(|gap| gap.base <= at);
            let (next, source) = if let Some(current) = current {
                let old = if bound { self.before.get(old_index).copied() } else { None };
                let next = old.map_or(end, |run| {
                    let start = run_bytes(run).base;
                    if at < start { start } else { run_end(run) }
                }).min(end).min(run_end(current));
                let bytes = GuestRange { base: at, len: next - at };
                let current = current.clip(bytes)?;
                let old = old.filter(|&run| run_bytes(run).base <= at).map(|run| run.clip(bytes)).transpose()?;
                let source = match old {
                    Some(old) if same_mapping(old, current) && old.watch <= current.watch => MigrationSource::Retain { old, current },
                    _ => MigrationSource::Import(current),
                };
                (next, source)
            } else if let Some(gap) = gap {
                (end.min(gap_end(gap)), MigrationSource::NonResident)
            } else {
                return Err(hole::ARENA_GAP);
            };
            clips.push(MigrationClip { bytes: GuestRange { base: at, len: next - at }, source });
            at = next;
            while self.before.get(old_index).is_some_and(|&run| run_end(run) <= at) { old_index += 1; }
            if self.after.get(new_index).is_some_and(|&run| run_end(run) <= at) { new_index += 1; }
            if self.unmapped.get(gap_index).is_some_and(|&gap| gap_end(gap) <= at) { gap_index += 1; }
        }
        Ok(())
    }
}

/// The fallback name the device's own report gives for an image of this kind, or None when the device offers sparse images for it: no
/// `sparseBinding`, or no `sparseResidencyImage2D` (`sparseResidencyImage3D` for a volume) is [`name::PRT_SPARSE_UNSUPPORTED`]; no queue family
/// with `VK_QUEUE_SPARSE_BINDING_BIT` is [`name::PRT_SPARSE_NO_QUEUE`]; a device without `residencyNonResidentStrict` (Vulkan leaves the value
/// of a non-resident read undefined) is [`name::PRT_DEVICE_NOT_STRICT`]. The format's own entry (`prt_sparse_format_unsupported`), the units
/// (`prt_sparse_single_miptail`, `prt_bind_granularity`) and the page pool (`prt_page_pool_full`) are decided where those facts are known
/// (prtb2make, prtb3bind) and come to [`route_of`] by name. Pure: no card, vendor or driver key.
pub fn offer_fallback(offer: &SparseOffer, volume: bool) -> Option<&'static str> {
    // The one rule is the offer's own (`SparseOffer::fallback`, prtb1dev).
    offer_fallback_kind(offer, if volume { super::offer::ImageKind::Image3D } else { super::offer::ImageKind::Image2D })
}

/// [`offer_fallback`] for any kind of image, a multisampled one included: an image of 2, 4, 8 or 16 samples asks for the feature of its own count
/// (`sparseResidency2Samples` ... `16Samples`, `offer::ImageKind::Msaa`), so a device that offers 4 samples and not 8 sends only the 8-sample image here
/// (`prt_sparse_unsupported`, route C with the engine's kernels). Pure: the offer's own rule, no card key.
pub fn offer_fallback_kind(offer: &SparseOffer, kind: super::offer::ImageKind) -> Option<&'static str> {
    offer.fallback(kind)
}

/// What the device offers for sparse images, as it reports it (`Ctx::sparse`, prtb1dev: the features, `residencyNonResidentStrict` and the family that
/// binds). No card, vendor or driver key (owner G372).
pub fn device_offer() -> SparseOffer {
    crate::gpu::vk::ctx().sparse
}

/// The route of an image of `layers` layers of `slice` bytes at `base`: route C only for a PRT image (its span holds a non-resident byte, a byte of
/// a PRT aperture the game left unmapped, or lies in an aperture so that the game can unmap it later: `attempt::prt_case`) for which the device's
/// report gives a fallback name. An image outside every aperture with no non-resident byte (every image that is not a partially resident texture)
/// is `Normal`, whatever the device offers. Cost: one `non_resident` query and, when it says no, one `prt_region` test.
pub fn route_for(arena: &dyn Arena, base: u64, slice: u64, layers: u32, volume: bool, offer: &SparseOffer) -> Route {
    route_for_kind(arena, base, slice, layers, if volume { super::offer::ImageKind::Image3D } else { super::offer::ImageKind::Image2D }, offer)
}

/// [`route_for`] for any kind of image (a multisampled one: `ImageKind::Msaa(samples)`).
pub fn route_for_kind(arena: &dyn Arena, base: u64, slice: u64, layers: u32, kind: super::offer::ImageKind, offer: &SparseOffer) -> Route {
    let whole = GuestRange { base, len: slice.saturating_mul(u64::from(layers)) };
    if slice == 0 || !(arena.non_resident(whole) || arena.prt_region(whole)) {
        return Route::Normal;
    }
    route_of(offer_fallback_kind(offer, kind))
}

/// What happens to a layer when the game's map state changes under it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// The layer's bytes are now wholly unmapped: overwritten with zero bytes.
    Zero,
    /// The layer became (partly) mapped, or the unmapped part moved: read again from the arena (zero bytes under what is still unmapped).
    Refill,
}

/// The record of a dense image: the layers' geometry and the non-resident spans its layers were last made to match.
#[derive(Clone, Debug)]
pub struct Dense {
    /// The fallback name that sent the image here.
    pub fallback: &'static str,
    pub base: u64,
    /// Bytes of one array slice (`NativeLayout::slice_size`).
    pub slice: u64,
    pub layers: u32,
    /// The bytes of a slice the upload covered (the T#'s view interval, else the whole slice): a layer's residency is that of these bytes.
    pub lo: u64,
    pub hi: u64,
    /// The view interval of the upload, kept so a refill reads what the creation read.
    pub view: Option<ViewFill>,
    /// The mip levels the upload covered.
    pub mips: Range<usize>,
    /// The non-resident spans of the whole image the layers match now: sorted, disjoint.
    pub spans: Vec<(u64, u64)>,
    pub(in crate::gpu::native_frame::images) depth_runs: Option<Vec<crate::mem::BackingRun>>,
}

impl Dense {
    /// The record of the image of `p` (whose layout is `layout`), made when its non-resident spans were `spans`.
    pub fn new(p: &Plan, layout: &NativeLayout, fallback: &'static str, spans: Vec<(u64, u64)>) -> Dense {
        let (lo, hi, mips) = match &p.view {
            Some(v) => (v.lo, v.hi, v.base_level as usize..v.last_level as usize + 1),
            None => (0, layout.slice_size, 0..layout.mips.len()),
        };
        Dense { fallback, base: p.base, slice: layout.slice_size, layers: p.layers, lo, hi, view: p.view, mips, spans, depth_runs: None }
    }

    /// The guest range of the whole image.
    pub fn range(&self) -> GuestRange {
        GuestRange { base: self.base, len: self.slice.saturating_mul(u64::from(self.layers)) }
    }

    /// The guest bytes of layer `layer` the upload covered.
    pub fn interval(&self, layer: u32) -> (u64, u64) {
        let start = self.base.saturating_add(u64::from(layer).saturating_mul(self.slice));
        (start.saturating_add(self.lo), start.saturating_add(self.hi))
    }

    /// Whether any of the changes `events` overlaps the image's span.
    pub fn meets(&self, events: &[MapEvent]) -> bool {
        let r = self.range();
        let end = r.base.saturating_add(r.len);
        events.iter().any(|e| e.start < end && r.base < e.end)
    }

    /// Whether any non-resident span the layers match now meets `[lo, hi)`: one binary search.
    pub(in crate::gpu::native_frame::images) fn meets_spans(&self, lo: u64, hi: u64) -> bool {
        let first = self.spans.partition_point(|span| span.1 <= lo);
        self.spans.get(first).is_some_and(|span| span.0 < hi)
    }

    /// The guest bytes of `[lo, hi)` the image holds zero bytes under (its non-resident spans cut to the range, sorted, disjoint, touching parts
    /// joined): the device's value for a non-resident read, `residencyNonResidentStrict` (owner G391). The one answer route C gives a read over an
    /// unmapped page, the one a sparse image's unbound block gives (`SparseReach::Device`). Empty when no span meets the range. Cost: two binary
    /// searches and the parts' own allocation.
    pub(in crate::gpu::native_frame::images) fn device_ranges(&self, lo: u64, hi: u64) -> Vec<GuestRange> {
        cut(&self.spans, lo, hi).into_iter().map(|(a, b)| GuestRange { base: a, len: b - a }).collect()
    }

    /// Does this write reach the resident bytes of the given cell?
    /// The dense allocation is independent of logical game residency.
    pub(in crate::gpu::native_frame::images) fn reached_resident(&self, cell: (u64, u64), spans: &[(u64, u64)]) -> bool {
        let first = spans.partition_point(|span| span.1 <= cell.0);
        spans[first..].iter().take_while(|span| span.0 < cell.1).any(|&(lo, hi)| {
            let (start, end) = (lo.max(cell.0), hi.min(cell.1));
            let first = self.spans.partition_point(|hole| hole.1 <= start);
            let mut next = start;
            for &(a, b) in &self.spans[first..] {
                if a > next || next >= end { break; }
                next = b;
            }
            next < end
        })
    }
}

/// The guest ranges (`(start, end)`) a dense image's memory occupies, which the change feed follows it by: its layers (`slice` bytes each, `layers` of
/// them from `base`) and, for a depth image, its depth plane, its stencil plane and its HTILE. The registration and the unregistration derive them from
/// the same facts (the plan's, the entry's `Dense` and `depth_layout`), so the unregistration finds its own. A change outside every one of them is no
/// work for `dense_apply` (its `Dense::meets` and `depth_remap::depth_meets` test the same ranges). Cost: a few additions, once per image made or buried.
pub(in crate::gpu::native_frame::images) fn follow_ranges(base: u64, slice: u64, layers: u32, depth: Option<depth_layout::DepthLayout>) -> Vec<(u64, u64)> {
    let whole = (base, base.saturating_add(slice.saturating_mul(u64::from(layers))));
    let planes = depth.into_iter().flat_map(|d| [d.depth.map(|p| p.range()), d.stencil.map(|p| p.range()), d.htile_range()]).flatten();
    std::iter::once(whole).chain(planes.map(|r| (r.base, r.base.saturating_add(r.len)))).filter(|r| r.0 < r.1).collect()
}

/// The parts of the sorted, disjoint `spans` inside `lo..hi`, cut to it, touching parts joined.
pub fn cut(spans: &[(u64, u64)], lo: u64, hi: u64) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    if lo >= hi {
        return out;
    }
    let first = spans.partition_point(|s| s.1 <= lo);
    for &(a, b) in spans[first..].iter().take_while(|s| s.0 < hi) {
        let (a, b) = (a.max(lo), b.min(hi));
        if a >= b {
            continue;
        }
        match out.last_mut() {
            Some(l) if l.1 >= a => l.1 = l.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// The residency decision common to dense remaps and the saved-map audit.
pub(in crate::gpu::native_frame) fn layer_action(was: &[(u64, u64)], now: &[(u64, u64)], range: (u64, u64)) -> Option<Action> {
    evaluate_layer_action(&mut rdna::seal::Evaluation::<rdna::seal::Off>::off(), was, now, range)
}

#[inline]
fn decide_layer_action<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>,
    was: &[(u64, u64)],
    now: &[(u64, u64)],
    range: (u64, u64),
) -> Option<Action> {
    if was == now {
        return rdna::decide!(P, evaluation, "image.map.layer.keep", None);
    }
    if now == [range] {
        rdna::decide!(P, evaluation, "image.map.layer.zero", Some(Action::Zero))
    } else {
        rdna::decide!(P, evaluation, "image.map.layer.refill", Some(Action::Refill))
    }
}

#[inline]
pub(in crate::gpu::native_frame) fn evaluate_layer_action<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>,
    was: &[(u64, u64)],
    now: &[(u64, u64)],
    range: (u64, u64),
) -> Option<Action> {
    let result = decide_layer_action(evaluation, was, now, range);
    rdna::consume_decision!(P, evaluation, "image.map.layer.consume", result)
}

/// The layers of `d` whose bytes the move from `d.spans` to `now` (the image's non-resident spans now) changed, with what each needs, in
/// layer order. A layer that is now wholly unmapped is zeroed; any other changed layer (newly mapped, or its unmapped part moved) is
/// refilled; a layer whose own unmapped parts are the same is not in the list. Cost: two cuts (binary search) per layer.
pub fn changes(d: &Dense, now: &[(u64, u64)]) -> Vec<(u32, Action)> {
    let mut out = Vec::new();
    for layer in 0..d.layers {
        let (a, b) = d.interval(layer);
        let was = cut(&d.spans, a, b);
        let is = cut(now, a, b);
        if let Some(action) = layer_action(&was, &is, (a, b)) {
            out.push((layer, action));
        }
    }
    out
}

/// Compare the exact layout ranges inside a changed layer. Game mips that
/// share bytes in a tail move together, and independent mips keep their image
/// contents. Stage by layer using the existing upload and copy by this set.
fn changed_cells(d: &Dense, now: &[(u64, u64)], layout: &NativeLayout, actions: &[(u32, Action)]) -> BTreeSet<(u32, u32)> {
    let mut cells = BTreeSet::new();
    for &(layer, _) in actions {
        let start = d.base + u64::from(layer) * d.slice;
        let (lo, hi) = d.interval(layer);
        for level in d.mips.clone().map(|level| level as u32) {
            if super::units::level_range(layout, level).is_none_or(|(offset, len)| {
                let a = lo.max(start + offset);
                let b = hi.min(start + offset + len);
                a < b && cut(&d.spans, a, b) != cut(now, a, b)
            }) {
                cells.insert((layer, level));
            }
        }
    }
    cells
}

/// The copies that overwrite layers with zero bytes: one region per level of each layer, every region reading the buffer from offset 0 (all of
/// them read the same zeros), and the size the zero buffer needs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ZeroPlan {
    pub regions: Vec<Region>,
    /// The bytes of the largest region: the zero buffer's size.
    pub bytes: u64,
}

/// A volume is one array layer with one region per requested mip, including all of that mip's logical slices.
/// The copy extent is in texels. The zero buffer stores tightly packed elements (blocks for a compressed 2D image).
pub fn zero_plan(layout: &NativeLayout, mips: &Range<usize>, layers: &[u32]) -> ZeroPlan {
    let mut plan = ZeroPlan::default();
    let elem = 1u64 << layout.elem_log2;
    let mips = mips.start..mips.end.min(layout.mips.len());
    for &layer in layers {
        for mip in mips.clone() {
            let m = &layout.mips[mip];
            let depth = layout.thick.as_ref().map_or(1, |thick| thick.mip_depth[mip]);
            plan.regions.push(Region { mip: mip as u32, layer, buffer_offset: 0, width: m.texel_w, height: m.texel_h, depth });
            plan.bytes = plan.bytes.max(u64::from(m.width) * u64::from(m.height) * u64::from(depth) * elem);
        }
    }
    plan
}

/// The layers of `layers` read again from the arena, staged and listed as the creation's upload does (`upload_layers_from`: zero bytes under
/// a span still unmapped, the saved holes and unreadable bytes named). Returns the layers read and the names of those not. The layers are
/// not proven by the creation's gate (`prt_zero` true): this route reads every unmapped span as zero bytes.
pub fn refill(arena: &dyn Arena, layout: &NativeLayout, d: &Dense, layers: &[u32], staging: &mut Vec<u8>, regions: &mut Vec<Region>) -> (Vec<u32>, BTreeSet<String>) {
    let (mut read, mut names) = (Vec::new(), BTreeSet::new());
    for &layer in layers {
        let done = upload_layers_from(layer, d.base, layer + 1, layout, d.view.as_ref(), arena, &mut names, staging, regions);
        if done.contains(&layer) {
            read.push(layer);
        }
    }
    (read, names)
}

/// What one call of [`NativeImages::dense_apply`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Applied {
    /// Dense images a change met.
    pub images: u32,
    /// Layers overwritten with zero bytes.
    pub zeroed: u32,
    /// Layers read again from the arena.
    pub refilled: u32,
}

/// The copies one image's changes need, worked out before anything is recorded.
struct Job {
    base: u64,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    zero: ZeroPlan,
    zeroed: u32,
    staging: Vec<u8>,
    refill: Vec<Region>,
    refilled: u32,
    unread: BTreeSet<String>,
    spans: Vec<(u64, u64)>,
    area: (u32, u32),
    /// A multisampled image: the layers to zero and the bytes of one layer's planes (`msaaimg::layer_bytes`); its copies are the kernel's.
    ms: Option<MsJob>,
}

/// What a multisampled dense image needs of a call of [`NativeImages::dense_apply`]: the layers that are now wholly unmapped (zero planes) and the bytes of one
/// layer's planes.
struct MsJob {
    zero_layers: Vec<u32>,
    layer_bytes: u64,
}

/// The aspect a copy into an image of `format` and image aspects `aspect` writes: the depth plane of a depth image (a 32-bit float plane takes
/// the buffer's bytes as the float, so zero bytes are 0.0; `fill` writes the creation's depth the same way), the stencil plane of a
/// stencil-only image, the colour plane of any other. The stencil plane of a depth-stencil image keeps what it held.
pub fn copy_aspect(format: vk::Format, aspect: vk::ImageAspectFlags) -> vk::ImageAspectFlags {
    if vkformat::image_aspects(format) != vk::ImageAspectFlags::COLOR && aspect.contains(vk::ImageAspectFlags::DEPTH) {
        vk::ImageAspectFlags::DEPTH
    } else {
        aspect
    }
}

pub(in crate::gpu::native_frame::images) fn check_map_copy_queue(aspects: vk::ImageAspectFlags, graphics_queue: bool) -> Result<(), &'static str> {
    take_map_copy_queue(&mut rdna::seal::Evaluation::<rdna::seal::Off>::off(), aspects, graphics_queue)
}

pub(super) const DENSE_QUEUE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg", owner: "images/sparse/dense.rs::dense_apply", check: "image.sparse.dense_copy_queue", part: "0",
    prerequisite: "nonempty zero/refill regions",
};

#[inline(always)]
fn decide_map_copy_queue<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, aspects: vk::ImageAspectFlags, graphics_queue: bool,
) -> Result<(), &'static str> {
    // VUID-vkCmdCopyBufferToImage-commandBuffer-07739: on a non-graphics
    // family without maintenance10, the mask "must not be
    // VK_IMAGE_ASPECT_DEPTH_BIT or VK_IMAGE_ASPECT_STENCIL_BIT".
    // `graphics_queue` is what the recorder answers for this aspect (`Recorder::graphics_for`): a live compute queue offers a graphics side batch
    // (`submit::side`, ordered between its batches by timeline semaphores) inside a map-work scope; where it offers none (replay fakes, a device with no
    // graphics family to send it to) this is the named refusal.
    if !graphics_queue && aspects.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
        return rdna::decide!(P, evaluation, "image.map.copy_queue.requires_graphics",
            Err(name::IMAGE_MAP_DEPTH_STENCIL_COPY_QUEUE));
    }
    rdna::decide!(P, evaluation, "image.map.copy_queue.allowed", Ok(()))
}

#[inline(always)]
pub(super) fn take_map_copy_queue<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, aspects: vk::ImageAspectFlags, graphics_queue: bool,
) -> Result<(), &'static str> {
    let result = decide_map_copy_queue(evaluation, aspects, graphics_queue);
    rdna::consume_decision!(P, evaluation, "image.map.copy_queue.consume", result)
}

pub(super) fn check_copy_depth_range(
    format: vk::Format, aspect: vk::ImageAspectFlags, bytes: &[u8], caps: &dyn Fn() -> TransferCaps,
) -> Result<(), &'static str> {
    // Vulkan VUID-vkCmdCopyBufferToImage-pRegions-07931: depth data "must be
    // in the range [0,1]" without VK_EXT_depth_range_unrestricted.
    if aspect == vk::ImageAspectFlags::DEPTH && depth_aspect_texel(format) == Some(4) && !bytes.is_empty()
        && !caps().depth_range_unrestricted && !depth_layout::depth_floats_in_range(bytes)
    {
        return Err(IMAGE_REFILL_DEPTH_RANGE);
    }
    Ok(())
}

const DENSE_LAYER_ROW: RowKey<'static> = RowKey {
    check: "image.sparse.map_apply", part: "4", prerequisite: "dense residency changed for any layer", ..DENSE_QUEUE_ROW
};
const DENSE_PLANE_ROW: RowKey<'static> = RowKey {
    part: "5", prerequisite: "changed depth/stencil plane", ..DENSE_LAYER_ROW
};
const DENSE_DEPTH_ROW: RowKey<'static> = RowKey {
    check: "image.sparse.dense_depth_route", prerequisite: "tracked depth changed", ..DENSE_QUEUE_ROW
};
const DENSE_MSAA_ROW: RowKey<'static> = RowKey {
    check: "image.sparse.dense_msaa", prerequisite: "MSAA image contents route", ..DENSE_QUEUE_ROW
};

#[inline(always)]
fn decide_dense_layer_changes<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, actions: &[(u32, Action)]) -> bool {
    if actions.is_empty() {
        return rdna::decide!(P, evaluation, "image.map.changed_layers.same", false);
    }
    rdna::decide!(P, evaluation, "image.map.changed_layers.changed", true)
}

#[inline(always)]
fn take_dense_layer_changes<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, actions: &[(u32, Action)]) -> bool {
    let result = decide_dense_layer_changes(evaluation, actions);
    rdna::consume_decision!(P, evaluation, "image.map.changed_layers.consume", result)
}

#[inline]
fn decide_dense_plane<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, e: &Entry, dense: &Dense, base: u64, layout: &NativeLayout, aspect: vk::ImageAspectFlags,
) -> Result<(), &'static str> {
    if let Err(why) = e.check_map_plane(e.image, dense.base, layout, aspect, e.levels, dense.layers) {
        return rdna::decide!(P, evaluation, "image.map.dense_plane.layout", Err(why));
    }
    if let Some(which) = DsPlane::of_aspect(aspect) {
        if dense.base != base || dense.slice != layout.slice_size || dense.lo >= dense.hi || dense.hi > dense.slice
            || dense.mips.is_empty() || dense.mips.end > e.levels as usize
        {
            return Err(which.layout_error());
        }
    }
    Ok(())
}

#[inline]
fn take_dense_plane<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, e: &Entry, dense: &Dense, base: u64, layout: &NativeLayout, aspect: vk::ImageAspectFlags,
) -> Result<(), &'static str> {
    let result = decide_dense_plane(evaluation, e, dense, base, layout, aspect);
    rdna::consume_decision!(P, evaluation, "image.map.dense_plane.consume", result)
}

#[inline(always)]
fn decide_dense_depth_route<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, e: &Entry, events: &[MapEvent],
) -> bool {
    if super::depth_remap::depth_meets(e, events) {
        return rdna::decide!(P, evaluation, "image.map.dense_depth.meets", true);
    }
    rdna::decide!(P, evaluation, "image.map.dense_depth.disjoint", false)
}

#[inline(always)]
fn queue_dense_depth_route<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, e: &Entry, events: &[MapEvent], jobs: &mut Vec<u64>, base: u64,
) -> bool {
    let meets = decide_dense_depth_route(evaluation, e, events);
    if meets {
        jobs.push(base);
    }
    rdna::consume_decision!(P, evaluation, "image.map.dense_depth.consume", meets)
}

#[inline(always)]
fn decide_dense_msaa<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, samples: u32, format: vk::Format, storage: bool,
) -> Option<&'static str> {
    match msaaimg::store_refusal_of(samples, format, storage) {
        Some(name::IMAGE_MSAA_DEPTH) => rdna::decide!(P, evaluation, "image.map.dense_msaa.depth", Some(name::IMAGE_MSAA_DEPTH)),
        Some(why) => rdna::decide!(P, evaluation, "image.map.dense_msaa.storage", Some(why)),
        None => rdna::decide!(P, evaluation, "image.map.dense_msaa.ready", None),
    }
}

#[inline(always)]
fn take_dense_msaa<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, samples: u32, format: vk::Format, storage: bool,
) -> Option<&'static str> {
    let refusal = decide_dense_msaa(evaluation, samples, format, storage);
    rdna::consume_decision!(P, evaluation, "image.map.dense_msaa.consume", refusal)
}

pub(super) fn copy_of(r: &Region, aspect: vk::ImageAspectFlags) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(r.buffer_offset)
        .image_subresource(vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: r.mip, base_array_layer: r.layer, layer_count: 1 })
        .image_extent(vk::Extent3D { width: r.width, height: r.height, depth: r.depth })
}

pub(in crate::gpu::native_frame::images) fn observe_dense_depth(
    v: &mut crate::gpu::native_frame::issue::allwhy::what_if::wifimg::Visits, base: u64,
    entry: &Entry, events: &[MapEvent],
) {
    let meets = super::depth_remap::depth_meets(entry, events);
    v.native_check(wf::DENSE_DEPTH, 0, Predicate::DepthIntersection(meets), Some(base), None);
    if entry.depth_layout.is_none() {
        wf::residual(v, wf::DENSE_DEPTH, "untracked_depth_plane_and_metadata_ranges", Some(base));
    }
}

pub(in crate::gpu::native_frame::images) fn observe_dense_msaa(
    v: &mut crate::gpu::native_frame::issue::allwhy::what_if::wifimg::Visits, base: u64,
    samples: u32, format: vk::Format, storage: bool,
) {
    let refusal = msaaimg::store_refusal_of(samples, format, storage);
    v.native_check(wf::DENSE_MSAA, 0, Predicate::DenseMsaa(refusal), Some(base), refusal);
}

#[cfg(test)]
pub(super) fn observe_dense_copy_queue(
    v: &mut crate::gpu::native_frame::issue::allwhy::what_if::wifimg::Visits,
    aspect: vk::ImageAspectFlags, graphics_queue: bool, range_proven: bool,
) {
    note_dense_copy_queue(v, aspect, check_map_copy_queue(aspect, graphics_queue), range_proven);
}

#[cfg(test)]
fn note_dense_copy_queue(
    v: &mut crate::gpu::native_frame::issue::allwhy::what_if::wifimg::Visits,
    aspect: vk::ImageAspectFlags, result: Result<(), &'static str>, range_proven: bool,
) {
    v.native_check(wf::DENSE_QUEUE, 0, Predicate::DenseCopyQueue { result, range_proven },
        Some(u64::from(aspect.as_raw())), result.err());
}

/// Whether a GPU write of levels `lo..=hi` and layers `layers` (first, count) covers every level and layer of an image of `levels` and `total` layers:
/// only such a write supersedes the bytes the CPU wrote before it (a partial one leaves the rest to whoever held them).
pub(in crate::gpu::native_frame::images) fn write_covers_image(lo: u32, hi: u32, layers: (u32, u32), levels: u32, total: u32) -> bool {
    lo == 0 && hi.saturating_add(1) >= levels && layers.0 == 0 && layers.1 >= total
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// A GPU write of image `base` is recorded (`mark_written_levels`, `mark_written_cover_with`): a dense depth image keeps the write-watch ledger's
    /// number of a write that covers all of it (`DepthMoves::written`). A depth target the game later unmaps and maps elsewhere keeps its GPU depth when
    /// `mem::cell_watch::unwritten_since` proves the CPU left the bytes alone since that number (`depth_remap::departure_proof`). A partial write keeps the
    /// older number (it hides nothing); a write that cannot be watched (no write watching, section-backed memory) drops it. Cost: one ledger lock per
    /// whole write of a dense depth image; nothing for any other image.
    #[allow(dead_code)] // called from `mark_written_cover_with` and `mark_written_levels` (images.rs, a file outside this lane)
    pub(in crate::gpu::native_frame::images) fn note_depth_gpu_write(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
        let base = self.canon(base);
        let Some(e) = self.active.surfaces.get(&base) else { return };
        if e.depth_layout.is_none() || e.dense.as_ref().is_none_or(|d| d.depth_runs.is_none()) { return }
        if !write_covers_image(lo, hi, layers, e.levels, e.layers) { return }
        let stamp = (crate::mem::write_watched() && !crate::sections::on()).then(crate::mem::cell_watch::stamp);
        self.depth_bindings.depth_moves.set_written(base, stamp);
    }

    pub(super) fn observe_map_failure(&mut self, base: u64, aspect: Option<vk::ImageAspectFlags>, why: &'static str, generations: impl FnOnce() -> (u64, u64)) {
        use crate::gpu::native_frame::issue::allwhy::{ImageRegion, ImageResult, ImageStage};
        self.contents.ledger.diagnostics.record(|out| {
            let (first_generation, last_generation) = generations();
            let region = self.active.surfaces.get(&base).map(|e| ImageRegion { base, image: e.image,
                aspect: aspect.unwrap_or(e.aspect).as_raw(), levels: (0, e.levels), layers: (0, e.layers), rect: None, samples: None });
            // A map-feed interval has no guest packet. The next command only discovers it.
            out.image_finding_at(None, ImageStage::MapCopy { first_generation, last_generation }, region, ImageResult::Failed(why));
        });
    }

    pub(super) fn refuse_map_copy(&mut self, io: &mut Io<'_>, base: u64, why: &'static str, generations: impl FnOnce() -> (u64, u64)) {
        self.observe_map_failure(base, None, why, generations);
        self.contents.ledger.diagnostics.record(|out| { out.unowned_image_holes.insert(io.holes.emitted()); });
        let e = &self.active.surfaces[&base];
        io.holes.hole(Hole {
            name: why.into(), addr: base, at: None,
            area: Some(Area { surface: base, x: 0, y: 0, w: e.width, h: e.height }),
            detail: None, span: None,
        });
        // The map feed has advanced. The old image and its rows cannot
        // witness the new residency state on the next bind.
        self.take_from_partner(base, super::super::alias::Marks::Whole);
        self.retire(base);
    }

    /// The map work of image `base` did not finish (`why` is the error that stopped it): the image is refused by its own name and retired, as a failed
    /// copy of it is, and named in the apply's summary (`remap::note_not_current`). Its next bind makes it again from the arena. An image the store no
    /// longer holds is left alone. Never a store-wide flag.
    pub(super) fn refuse_unfinished(&mut self, io: &mut Io<'_>, base: u64, why: &'static str, generations: impl FnOnce() -> (u64, u64)) {
        if !self.active.surfaces.contains_key(&base) {
            return;
        }
        super::remap::note_not_current(base);
        self.refuse_map_copy(io, base, why, generations);
    }

    /// Records the notes and the record of a dense image just made: the fallback name once per image (`fill_lines`), and the non-resident spans
    /// its layers match. Returns the record for the entry.
    pub(in crate::gpu::native_frame::images) fn dense_record(&mut self, arena: &dyn Arena, p: &Plan, fallback: &'static str) -> Option<Dense> {
        let layout = p.layout.as_ref().ok()?;
        // The change feed follows the image (its layers are zeroed or read again by `dense_apply` from the same log): the generation is read before the
        // spans are asked, so a change after it reaches the image at the feed's next poll.
        let saved = if D::SAVED_REPLAY { arena.saved_sparse_log() } else { None };
        let generation = saved.unwrap_or(&super::feed::KernelLog).generation();
        let spans = arena.non_resident_spans(GuestRange { base: p.base, len: layout.slice_size.saturating_mul(u64::from(p.layers)) });
        self.fill_line(format!("{fallback}: surface {:#x} {:?} {}x{} lv{} x{} made dense, {} non-resident span(s) uploaded as zero bytes", p.base, p.format, p.width, p.height, p.levels, p.layers, spans.len()));
        if let Some(lane) = &self.sparse.lane {
            let ranges = follow_ranges(p.base, layout.slice_size, p.layers, p.depth_layout);
            lane.with(|feed, _| feed.register_dense_planes(p.base, &ranges, generation));
        }
        let mut dense = Dense::new(p, layout, fallback, spans);
        if saved.is_none() {
            dense.depth_runs = p.depth_layout.and_then(|layout| super::depth_remap::depth_runs(layout, generation));
        }
        self.contents.ledger.diagnostics.what_if(|v| v.replay_planes.register_dense(&dense));
        Some(dense)
    }

    /// The game mapped or unmapped inside the memory of dense images (`events`: the change log since the last call): each dense image a change
    /// meets takes the layers it changed, wholly unmapped ones overwritten with zero bytes and the others read again from the arena
    /// (`changes`). Nothing is recorded for an image no event meets or whose layers did not change. A layer that cannot be read again is named
    /// as a hole of the image (the layer keeps what it held). Called by the feed with the events of one read of the change log.
    ///
    /// What was done is kept for the live engine's line (`remap::note_dense_applied`: the dense images a change met, the layers zeroed and read again) even when
    /// a job fails. An image whose job did not finish (the call's zero buffer or its own staging could not be made, the recorder failed) is refused by its
    /// own name and retired (`refuse_unfinished`), so its next bind takes it again from the arena instead of finding the stale spans the lost work left.
    pub(in crate::gpu::native_frame::images) fn dense_apply(&mut self, io: &mut Io<'_>, events: &[MapEvent]) -> Result<Applied, &'static str> {
        let mut done = Applied::default();
        let result = self.dense_apply_into(io, events, &mut done);
        super::remap::note_dense_applied(done);
        result.map(|()| done)
    }

    fn dense_apply_into(&mut self, io: &mut Io<'_>, events: &[MapEvent], done: &mut Applied) -> Result<(), &'static str> {
        use crate::gpu::native_frame::issue::allwhy::what_if::{Outcome, wifimg as w};
        if events.is_empty() {
            self.contents.ledger.diagnostics.what_if(|v| v.check(w::MAP_APPLY, 4, Outcome::NotApplicable("no_dense_map_events"), None, None));
            return Ok(());
        }
        let generations = || (events[0].map_gen, events[events.len() - 1].map_gen);
        // What each image needs, before anything is recorded (the store is borrowed here, recording takes it mutably).
        let mut jobs: Vec<Job> = Vec::new();
        let mut refused = Vec::new();
        let mut depth = Vec::new();
        for (base, e) in self.active.surfaces.iter() {
            let Some(d) = &e.dense else { continue };
            if e.depth_layout.is_some() {
                let mut observed = false;
                if D::WHAT_IF {
                    self.contents.ledger.diagnostics.what_if(|v| {
                        if let Some(mut evaluation) = v.image_evaluation(DENSE_DEPTH_ROW, DENSE_DEPTH_ROW.prerequisite) {
                            queue_dense_depth_route(&mut evaluation, e, events, &mut depth, *base);
                            observed = true;
                        }
                    });
                }
                if !observed {
                    queue_dense_depth_route(&mut Evaluation::<Off>::off(), e, events, &mut depth, *base);
                }
                continue;
            }
            if !d.meets(events) {
                continue;
            }
            let now = io.arena.non_resident_spans(d.range());
            let ch = changes(d, &now);

            done.images += 1;
            if ch.is_empty() && !D::WHAT_IF {
                continue;
            }
            let aspect = copy_aspect(e.format, e.aspect);
            let layout = match &e.layout {
                Ok(l) => l,
                Err(why) => {
                    if DsPlane::of_aspect(aspect).is_some() {
                        refused.push((*base, why.name()));
                    }
                    continue;
                }
            };
            let changed = w::with_image_evaluation(&self.contents.ledger.diagnostics, DENSE_LAYER_ROW,
                DENSE_LAYER_ROW.prerequisite, |evaluation| take_dense_layer_changes(evaluation, &ch),
                || take_dense_layer_changes(&mut Evaluation::<Off>::off(), &ch));
            if changed {
                let check = w::with_image_evaluation(&self.contents.ledger.diagnostics, DENSE_PLANE_ROW,
                    DENSE_PLANE_ROW.prerequisite, |evaluation| take_dense_plane(evaluation, e, d, *base, layout, aspect),
                    || take_dense_plane(&mut Evaluation::<Off>::off(), e, d, *base, layout, aspect));
                if let Err(why) = check {
                    refused.push((*base, why));
                    continue;
                }
            }
            let zero: Vec<u32> = ch.iter().filter(|c| c.1 == Action::Zero).map(|c| c.0).collect();
            let again: Vec<u32> = ch.iter().filter(|c| c.1 == Action::Refill).map(|c| c.0).collect();
            let (mut staging, mut regions) = (Vec::new(), Vec::new());
            // A multisampled image: the kernels move its bytes, or the image says why they cannot (no layer is written, the layers keep what they held).
            if let Some(ms) = layout.msaa.as_deref() {
                // VkPhysicalDeviceFeatures: shaderStorageImageMultisample "specifies whether
                // multisampled storage images are supported".
                let msaa_refusal = w::with_image_evaluation(&self.contents.ledger.diagnostics, DENSE_MSAA_ROW,
                    DENSE_MSAA_ROW.prerequisite,
                    |evaluation| take_dense_msaa(evaluation, e.samples, e.format, e.msaa_storage && msaaimg::available()),
                    || msaaimg::store_refusal(e));
                if let Some(why) = msaa_refusal {
                    let unread: BTreeSet<String> = std::iter::once(why.to_string()).collect();
                    jobs.push(Job { base: *base, image: e.image, aspect, zero: ZeroPlan::default(), zeroed: 0, staging, refill: regions, refilled: 0, unread, spans: now, area: (e.width, e.height), ms: None });
                    continue;
                }
                let (read, unread) = refill(io.arena, layout, d, &again, &mut staging, &mut regions);
                let ms_job = MsJob { zero_layers: zero.clone(), layer_bytes: msaaimg::layer_bytes(ms) };
                jobs.push(Job { base: *base, image: e.image, aspect, zero: ZeroPlan::default(), zeroed: zero.len() as u32, staging, refill: regions, refilled: read.len() as u32, unread, spans: now, area: (e.width, e.height), ms: Some(ms_job) });
                continue;
            }
            let cells = changed_cells(d, &now, layout, &ch);
            let (read, unread) = refill(io.arena, layout, d, &again, &mut staging, &mut regions);
            regions.retain(|r| cells.contains(&(r.layer, r.mip)));
            let range = check_copy_depth_range(e.format, aspect, &staging, &|| self.transfer_caps());
            if let Err(why) = range {
                refused.push((*base, why));
                continue;
            }
            let mut zero_plan = zero_plan(layout, &d.mips, &zero);
            zero_plan.regions.retain(|r| cells.contains(&(r.layer, r.mip)));
            if !zero_plan.regions.is_empty() || !regions.is_empty() {
                let graphics = io.rec.graphics_for(aspect);
                let queue = w::with_image_evaluation(&self.contents.ledger.diagnostics, DENSE_QUEUE_ROW,
                    DENSE_QUEUE_ROW.prerequisite, |evaluation| take_map_copy_queue(evaluation, aspect, graphics),
                    || check_map_copy_queue(aspect, graphics));
                if let Err(why) = queue {
                    refused.push((*base, why));
                    continue;
                }
            }
            jobs.push(Job { base: *base, image: e.image, aspect, zero: zero_plan, zeroed: zero.len() as u32, staging, refill: regions, refilled: read.len() as u32, unread, spans: now, area: (e.width, e.height), ms: None });
        }
        for (base, why) in refused {
            self.refuse_map_copy(io, base, why, generations);
        }
        self.preserve_dense_departures(io, &depth, events);
        for base in depth {
            match self.dense_depth_remap(io, base, events) {
                Ok((zeroed, refilled)) => {
                    done.images += 1;
                    done.zeroed += zeroed;
                    done.refilled += refilled;
                }
                Err(why) => self.refuse_map_copy(io, base, why, generations),
            }
        }
        if jobs.is_empty() {
            return Ok(());
        }
        let bases: Vec<u64> = jobs.iter().map(|j| j.base).collect();
        let mut finished = 0;
        let result = self.dense_jobs(io, jobs, done, &mut finished);
        if let Err(why) = result {
            // The jobs from the first one that did not finish keep their old spans and no later event need meet them: each image is refused by its own
            // name and retired, so its next bind takes it again.
            for &base in &bases[finished..] {
                self.refuse_unfinished(io, base, why, generations);
            }
        }
        result
    }

    /// The copies of the call's jobs, in order; `finished` counts the jobs that are done (their spans are the arena's now).
    fn dense_jobs(&mut self, io: &mut Io<'_>, jobs: Vec<Job>, done: &mut Applied, finished: &mut usize) -> Result<(), &'static str> {
        let c = self.device();
        // One zero buffer for every layer zeroed by this call: the largest region's bytes, held to the frame's fence.
        let zero_bytes = jobs.iter().map(|j| j.zero.bytes).max().unwrap_or(0);
        let zero_buffer = if zero_bytes > 0 {
            let (buffer, memory, ptr) = c.host_buffer(zero_bytes, vk::BufferUsageFlags::TRANSFER_SRC).map_err(|e| {
                crate::warn!("native images: dense zero buffer {zero_bytes} bytes: {e}");
                name::IMAGE_UPLOAD
            })?;
            // Host memory from the allocator holds anything: the zeros are written, not assumed.
            unsafe { std::ptr::write_bytes(ptr, 0, zero_bytes as usize) };
            self.hold(super::super::memstat::Kind::Upload, buffer, memory, zero_bytes);
            Some(buffer)
        } else {
            None
        };
        // One zero buffer for the multisampled layers zeroed by this call (the planes of a layer read the same zeros), the kernel's: addressable storage.
        let ms_zero_bytes = jobs.iter().filter_map(|j| j.ms.as_ref().filter(|m| !m.zero_layers.is_empty()).map(|m| m.layer_bytes)).max().unwrap_or(0);
        let ms_zero = if ms_zero_bytes > 0 { Some(self.msaa_stage(&vec![0u8; ms_zero_bytes as usize])?) } else { None };
        for j in jobs {
            if let Some(m) = &j.ms {
                let mut fills = ms_zero.map_or_else(Vec::new, |a| msaaimg::zero_fills_of(&m.zero_layers, a));
                if !j.refill.is_empty() {
                    let addr = self.msaa_stage(&j.staging)?;
                    fills.extend(msaaimg::fills_of(&j.refill, addr));
                }
                self.msaa_store_layers(io, j.base, &fills)?;
                if let Some(why) = io.rec.failed() {
                    return Err(why);
                }
            } else {
                let has_copies = !j.zero.regions.is_empty() || !j.refill.is_empty();
                if has_copies {
                    io.rec.image_use(j.image, j.aspect, Use::TransferDst);
                }
                let command = has_copies.then(|| io.rec.cmd());
                if let Some(why) = io.rec.failed().or_else(|| {
                    (command == Some(vk::CommandBuffer::null())).then_some(name::IMAGE_UPLOAD)
                }) {
                    return Err(why);
                }
                if let (Some(buffer), false) = (zero_buffer, j.zero.regions.is_empty()) {
                    let copies: Vec<vk::BufferImageCopy> = j.zero.regions.iter().map(|r| copy_of(r, j.aspect)).collect();
                    unsafe { c.device.cmd_copy_buffer_to_image(command.expect("zero copy needs a command buffer"), buffer, j.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &copies) };
                }
                if !j.refill.is_empty() {
                    let (buffer, memory, ptr) = c.host_buffer(j.staging.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC).map_err(|e| {
                        crate::warn!("native images: dense refill staging {} bytes: {e}", j.staging.len());
                        name::IMAGE_UPLOAD
                    })?;
                    unsafe { std::ptr::copy_nonoverlapping(j.staging.as_ptr(), ptr, j.staging.len()) };
                    self.hold(super::super::memstat::Kind::Upload, buffer, memory, j.staging.len() as u64);
                    let copies: Vec<vk::BufferImageCopy> = j.refill.iter().map(|r| copy_of(r, j.aspect)).collect();
                    unsafe { c.device.cmd_copy_buffer_to_image(command.expect("refill needs a command buffer"), buffer, j.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &copies) };
                }
            }
            for n in j.unread {
                io.holes.hole(Hole { name: n, addr: j.base, at: None, area: Some(Area { surface: j.base, x: 0, y: 0, w: j.area.0, h: j.area.1 }), detail: None, span: None });
            }
            done.zeroed += j.zeroed;
            done.refilled += j.refilled;
            if let Some(d) = self.active.surfaces.get_mut(&j.base).and_then(|e| e.dense.as_mut()) {
                d.spans = j.spans;
            }
            *finished += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod residency_tests {
    use super::*;

    /// Only a GPU write of every level and layer supersedes the CPU's earlier writes; any partial write keeps the older stamp (depthslice8).
    #[test]
    fn depthslice8_only_a_write_of_the_whole_image_advances_the_write_stamp() {
        assert!(write_covers_image(0, 0, (0, 1), 1, 1));
        assert!(write_covers_image(0, 3, (0, 2), 4, 2));
        assert!(write_covers_image(0, 9, (0, 5), 4, 2), "a wider write still covers it");
        assert!(!write_covers_image(0, 0, (0, 1), 1, 2), "one layer of two");
        assert!(!write_covers_image(0, 2, (0, 2), 4, 2), "three levels of four");
        assert!(!write_covers_image(1, 3, (0, 2), 4, 2), "levels start at 1");
        assert!(!write_covers_image(0, 0, (1, 1), 1, 1), "layers start at 1");
        assert!(!write_covers_image(0, 0, (0, 0), 1, 1), "no layer");
        assert!(write_covers_image(0, u32::MAX, (0, 1), 16, 1), "no overflow at the top of the range");
    }

    #[test]
    fn dense_remap_keeps_unchanged_mips_and_layers() {
        let layout = NativeLayout::for_game(&SurfaceDesc {
            sw_mode: 27, format: 71, width: 512, height: 256, levels: 2, slices: 2, linear_pitch: None,
        }).unwrap();
        let base = 0x10_0000;
        let dense = Dense {
            fallback: name::PRT_BIND_GRANULARITY, base, slice: layout.slice_size, layers: 2,
            lo: 0, hi: layout.slice_size, view: None, mips: 0..2, spans: vec![], depth_runs: None,
        };
        let (off, len) = super::super::units::level_range(&layout, 1).unwrap();
        let now = [(base + off, base + off + len)];
        let actions = changes(&dense, &now);
        assert_eq!(actions, [(0, Action::Refill)]);
        assert_eq!(changed_cells(&dense, &now, &layout, &actions), BTreeSet::from([(0, 1)]));
        let dense = Dense { spans: now.to_vec(), ..dense };
        assert!(!dense.reached_resident((base + off, base + off + len), &now));
        let (off, len) = super::super::units::level_range(&layout, 0).unwrap();
        let other = (base + off, base + off + len);
        assert!(dense.reached_resident(other, &[other]));
    }
}

#[cfg(test)]
pub(crate) mod fiximgk_witnesses {
    use super::*;
    use crate::seal_audit::{Direction, DomainProof};
    use rdna::seal::{Input, Occurrence, On, Provenance, Run, WitnessBatch};

    const PLANE_PREMISE: &str = "A changed depth or stencil plane reaches the ordinary dense transfer after rejecting the tracked depth route.";
    const PLANE_DOMAIN: &[(&str, &str)] = &[("dense_map_domain", "tracked_plane")];
    const PLANE_SOURCE: &str = "native check_map_plane";

    const STAGED_DEPTH_ROW: RowKey<'static> = RowKey {
        part: "6", prerequisite: "copy staged bytes for depth", ..DENSE_LAYER_ROW
    };
    const DEPTH_STOP_OCCURRENCE: Occurrence = Occurrence { command: 32, version: 0, generation: 3 };
    const DEPTH_STOP_INPUT: Input = Input {
        row: DENSE_PLANE_ROW, scenario: "dense_map_domain", class: "tracked_plane", run: Run::Fixture,
        occurrence: DEPTH_STOP_OCCURRENCE,
        provenance: Provenance::Premise {
            missing: "changed depth/stencil plane",
            preserved: "ordinary dense route with a changed layer and no registered DepthLayout",
        },
        device_offer: 0, specialization: "dense map application",
    };
    pub(crate) const STAGED_DEPTH_INPUTS: &[Input] = &[Input {
        row: STAGED_DEPTH_ROW, scenario: "dense_map_domain", class: "ordinary_dense_depth_copy", run: Run::Fixture,
        occurrence: DEPTH_STOP_OCCURRENCE,
        provenance: Provenance::Varied {
            domain: "all possible staged D32 texel bytes",
            representative: "unreachable before any staging",
            preserved: "ordinary dense path and its changed untracked depth layer",
        },
        device_offer: 0, specialization: "dense map application",
    }];

    fn prove_staged_depth_unreachable(classes: &[(&str, &str)], premise: &str) -> bool {
        if !classes.is_empty() || premise != "A nonempty ordinary dense depth transfer would require a changed layer" {
            return false;
        }
        let (mut entry, dense, layout, _) = fixture();
        entry.aspect = vk::ImageAspectFlags::DEPTH;
        entry.format = vk::Format::D32_SFLOAT;
        if entry.depth_layout.is_some() || !changes(&dense, &dense.spans).is_empty() {
            return false;
        }
        let changed = changes(&dense, &[dense.interval(0)]);
        take_dense_layer_changes(&mut Evaluation::<Off>::off(), &changed) &&
            take_dense_plane(&mut Evaluation::<Off>::off(), &entry, &dense, dense.base, &layout, entry.aspect)
                == Err(DsPlane::Depth.layout_error())
    }

    fn fixture() -> (Entry, Dense, NativeLayout, SurfaceDesc) {
        let desc = SurfaceDesc { sw_mode: 24, format: 22, width: 128, height: 128, levels: 1, slices: 2, linear_pitch: None };
        let layout = NativeLayout::for_game(&desc).unwrap();
        let base = 0x30_0000;
        let entry = super::super::super::alias::tests::entry(base, layout.clone(), 1, 2, Made::Depth);
        let dense = Dense {
            fallback: name::PRT_SPARSE_UNSUPPORTED, base, slice: layout.slice_size, layers: 2,
            lo: 0, hi: layout.slice_size, view: None, mips: 0..1, spans: vec![], depth_runs: None,
        };
        (entry, dense, layout, desc)
    }

    fn prove_untracked_plane_never_passes(classes: &[(&str, &str)], premise: &str) -> bool {
        if classes != PLANE_DOMAIN || premise != PLANE_PREMISE { return false; }
        let (entry, dense, layout, _) = fixture();
        assert!(entry.depth_layout.is_none());
        [DsPlane::Depth, DsPlane::Stencil].into_iter().all(|plane| {
            let aspect = match plane { DsPlane::Depth => vk::ImageAspectFlags::DEPTH, DsPlane::Stencil => vk::ImageAspectFlags::STENCIL };
            take_dense_plane(&mut Evaluation::<Off>::off(), &entry, &dense, dense.base, &layout, aspect) == Err(plane.layout_error())
        })
    }

    pub(crate) const PROOFS: &[DomainProof<'static>] = &[DomainProof {
        row: DENSE_PLANE_ROW, direction: Direction::FailsForAll, predicate: "image.map.dense_plane",
        branch: "image.map.dense_plane.layout", source: PLANE_SOURCE, premises: PLANE_PREMISE, classes: PLANE_DOMAIN,
        exclusion: "The earlier depth_layout.is_some() route unconditionally continues, so every ordinary dense depth/stencil candidate lacks a DepthLayout. Entry::checked_plane requires that layout before it can admit either depth or stencil.",
        test: "wifimg_fiximgk_dense_map_domains", executable: prove_untracked_plane_never_passes, earlier_stop: None, stop_inputs: &[],
    }, DomainProof {
        row: STAGED_DEPTH_ROW, direction: Direction::UpstreamInaccessible,
        predicate: "image.map.dense_plane", branch: "image.map.dense_plane.layout",
        source: "Vulkan Copy Commands depth-range rules",
        premises: "A nonempty ordinary dense depth transfer would require a changed layer", classes: &[],
        exclusion: "Tracked depth leaves the ordinary dense loop before staging. Without a tracked layout, a changed depth layer takes the earlier plane refusal. If no layers changed, the refill set is empty and cannot stage depth bytes. Changing any byte value cannot reach this predicate.",
        test: "wifimg_fiximgk_dense_map_domains", executable: prove_staged_depth_unreachable,
        earlier_stop: Some("image.map.dense_plane.layout"), stop_inputs: &[DEPTH_STOP_INPUT],
    }];

    pub(crate) fn dense_batch() -> WitnessBatch {
        let mut batch = WitnessBatch::default();
        let (mut entry, mut dense, layout, desc) = fixture();
        let (lo, hi) = dense.interval(0);
        let mut ordinal = 0;
        let mut input = |row, class, varied, domain| {
            ordinal += 1;
            Input {
                row, class, scenario: "dense_map_domain", run: Run::Fixture,
                occurrence: Occurrence { command: ordinal, version: 0, generation: 3 },
                provenance: if varied {
                    Provenance::Varied { domain, representative: class, preserved: "unchanged image and its native visible layer intervals" }
                } else {
                    Provenance::Premise { missing: row.prerequisite, preserved: domain }
                },
                device_offer: 0, specialization: "dense map application",
            }
        };
        // A layer's native actions are empty exactly when the old and new
        // clipped intervals agree on every layer; otherwise it needs zero or refill.
        for (was, now, changed) in [
            (vec![], vec![], false),
            (vec![(lo, hi)], vec![(lo, hi)], false),
            (vec![], vec![(lo, hi)], true),
            (vec![(lo, hi)], vec![], true),
            (vec![(lo, lo + 2)], vec![(lo + 1, lo + 3)], true),
            (vec![], vec![(lo + 1, lo + 3)], true),
        ] {
            dense.spans = was;
            let actions = changes(&dense, &now);
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(DENSE_LAYER_ROW, "saved_spans", true,
                "equality of complete per-layer interval lists; full, partial or empty current nonresident span"));
            assert_eq!(take_dense_layer_changes(&mut evaluation, &actions), changed);
        }

        for (aspect, plane) in [(vk::ImageAspectFlags::DEPTH, DsPlane::Depth), (vk::ImageAspectFlags::STENCIL, DsPlane::Stencil)] {
            entry.aspect = aspect;
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || {
                if plane == DsPlane::Depth {
                    DEPTH_STOP_INPUT.clone()
                } else {
                    input(DENSE_PLANE_ROW, "tracked_plane", false,
                        "the ordinary dense path has already excluded the tracked depth route")
                }
            });
            assert_eq!(take_dense_plane(&mut evaluation, &entry, &dense, dense.base, &layout, aspect), Err(plane.layout_error()));
        }
        assert_eq!(take_dense_plane(&mut Evaluation::<Off>::off(), &entry, &dense, dense.base, &layout, vk::ImageAspectFlags::COLOR), Ok(()));

        let depth = depth_layout::PlaneLayout::from_native(dense.base, desc, &layout, 1);
        entry.depth_layout = Some(DepthLayout { depth: Some(depth), stencil: None, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact });
        let end = dense.range().base + dense.range().len;
        for (start, stop, expected) in [(lo - 4096, lo, false), (lo - 4096, lo + 1, true), (lo + 1, hi, true), (end, end + 4096, false)] {
            let events = [MapEvent { map_gen: 3, start, end: stop }];
            let mut jobs = Vec::new();
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(DENSE_DEPTH_ROW, "tracked_ranges", false,
                "actual backing ranges of the held depth image and exact map events"));
            queue_dense_depth_route(&mut evaluation, &entry, &events, &mut jobs, lo);
            assert_eq!(jobs, if expected { vec![lo] } else { vec![] });
        }

        for samples in [2, 4, 8, 16] {
            for available in [false, true] {
                for (format, why) in [
                    (vk::Format::R8G8B8A8_UNORM, (!available).then_some(name::IMAGE_MSAA_STORAGE)),
                    (vk::Format::D32_SFLOAT, Some(name::IMAGE_MSAA_DEPTH)),
                ] {
                    let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(DENSE_MSAA_ROW, "msaa_storage_offer", false,
                        "actual image aspect, multisample count and advertised storage/kernel capability"));
                    assert_eq!(take_dense_msaa(&mut evaluation, samples, format, available), why);
                }
            }
        }
        batch
    }

    /// The ranges the feed follows a dense image by are the ranges its map routes test: a plain image's layers, and a depth image's depth plane, stencil
    /// plane and HTILE. Every event either route says meets the image is met by the ranges (the feed never withholds one `dense_apply` would act on). Must
    /// change nothing: an event outside every part (below, above, touching an end) meets neither.
    #[test]
    fn follow_ranges_cover_what_the_map_routes_test() {
        use super::super::feed::meets_ranges;
        let (mut entry, dense, layout, desc) = fixture();
        let whole = (dense.base, dense.base + dense.slice * u64::from(dense.layers));
        assert_eq!(follow_ranges(dense.base, dense.slice, dense.layers, None), vec![whole]);
        assert_eq!(follow_ranges(dense.base, 0, 2, None), Vec::<(u64, u64)>::new(), "an image with no bytes follows nothing");
        let depth = depth_layout::PlaneLayout::from_native(dense.base, desc, &layout, 1);
        let layout_of = DepthLayout { depth: Some(depth), stencil: None, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact };
        entry.depth_layout = Some(layout_of);
        let ranges = {
            let mut r = follow_ranges(dense.base, dense.slice, dense.layers, Some(layout_of));
            r.sort_unstable();
            r
        };
        assert!(ranges.contains(&whole) && ranges.iter().all(|r| r.0 < r.1));
        let plane = depth.range();
        assert!(ranges.contains(&(plane.base, plane.base + plane.len)), "the depth plane is followed");
        let merged = {
            let mut m: Vec<(u64, u64)> = Vec::new();
            for r in ranges {
                match m.last_mut() {
                    Some(l) if r.0 <= l.1 => l.1 = l.1.max(r.1),
                    _ => m.push(r),
                }
            }
            m
        };
        let (lo, end) = (whole.0, whole.1);
        for (start, stop) in [(lo - 4096, lo), (lo - 4096, lo + 1), (lo + 1, lo + 2), (end - 1, end + 4096), (end, end + 4096), (lo, end), (lo - 4096, end + 4096)] {
            let event = MapEvent { map_gen: 3, start, end: stop };
            let by_range = meets_ranges(&merged, &event);
            if dense.meets(&[event]) || super::super::depth_remap::depth_meets(&entry, &[event]) {
                assert!(by_range, "event {start:#x}..{stop:#x} meets the image and must be handed over");
            }
            if start < lo && stop <= lo || start >= end {
                assert!(!by_range, "event {start:#x}..{stop:#x} is outside every part");
            }
        }
    }

    #[test]
    fn wifimg_fiximgk_dense_map_domains() {
        use crate::seal_audit::{AuditMode, Proofs, catalogues, verify};
        let catalogue = catalogues::Catalogue::in_tree(catalogues::runtime_path(), "wifimg").unwrap();
        let keys = [DENSE_LAYER_ROW, DENSE_PLANE_ROW, STAGED_DEPTH_ROW, DENSE_DEPTH_ROW, DENSE_MSAA_ROW];
        let rows: Vec<_> = catalogue.catalogue_rows().unwrap().into_iter()
            .filter(|row| keys.contains(&row.key)).collect();
        let entries: Vec<_> = catalogue.entries().unwrap().into_iter()
            .filter(|entry| keys.contains(&entry.row)).collect();
        assert_eq!(rows.len(), keys.len());
        assert_eq!(entries.len(), 8);
        let batch = dense_batch();
        let audit = verify(rows, &entries, [&batch], AuditMode::Unit { expected: STAGED_DEPTH_INPUTS }, &Proofs { domains: PROOFS, ..Proofs::default() }).unwrap();
        assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
    }
}
