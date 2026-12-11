//! Where an image lives in device memory (rows L1-im2-0101, L1-im2-0102): images are bound into large device-local blocks,
//! one `vkAllocateMemory` per block with a free list per block, instead of one allocation per image, so the count of device
//! allocations stays far below `maxMemoryAllocationCount`; an image that needs (or, being large, prefers) its own memory gets
//! a dedicated allocation.
//!
//! Sources (Vulkan 1.3 specification):
//! - "Memory Allocation": `maxMemoryAllocationCount` is the most `VkDeviceMemory` objects that can exist at once; the
//!   guaranteed minimum is 4096. Every block and every dedicated allocation counts one.
//! - `VkMemoryRequirements`: `alignment` is the alignment of the offset the image is bound at; `size` is what the image uses
//!   from that offset; `memoryTypeBits` the types it may live in. `vkBindImageMemory` needs `memoryOffset` to be a multiple
//!   of `alignment` and `memoryOffset + size` inside the allocation.
//! - `VkMemoryDedicatedRequirements`: `requiresDedicatedAllocation` is set when the image must be bound to memory allocated
//!   with a `VkMemoryDedicatedAllocateInfo` naming it (VUID-vkBindImageMemory-image-01445: then the offset must be zero and
//!   the memory the dedicated one); `prefersDedicatedAllocation` is a performance hint only.
//! - "Buffer-Image Granularity": it only separates linear and non-linear resources of one allocation; a block here holds
//!   optimal-tiling images only (this engine's images are all `TILING_OPTIMAL`), so the granularity adds no padding.
//!
//! Every number below comes from the device report (its limits and memory properties), never from a card name. A full device
//! is still the named stop `image_create_failed`: there is no system-memory placement here.
//!
//! One placer serves every image the engine makes (`SharedPlacer`): the images of the store (`create.rs`), the picture's
//! display image (`offscreen.rs`) and the present worker's image (`worker.rs`) all draw on the one device-wide
//! `maxMemoryAllocationCount`, so they share one budget and one set of blocks. Blocks left with no image in them are given back
//! by `free_idle` (at a store's drop and at the worker's stop) and, for a live store, by its reaper thread (`images/evict.rs`:
//! all of them under memory pressure, all but one per memory type otherwise).
//!
//! Cost: per image made, one free-list search (one pass over the free ranges of the blocks of its memory type) and one
//! `vkGetImageMemoryRequirements2`; per block, one `vkAllocateMemory` (at most 256 MiB each); per draw or dispatch, nothing. The shared placer takes one
//! uncontended lock per image made or destroyed (never per draw); a block allocation holds it for the one `vkAllocateMemory`.

use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::issue::allwhy::what_if::wifimg::{self as w, wifimg_create as wi};
use crate::gpu::native_frame::issue::allwhy::what_if::Outcome;

// The constructor is local to the producer. Ordinary diagnostic visits carry no proof.
pub(crate) struct PlacementProof(());
#[cfg(test)]
impl PlacementProof {
    pub(crate) const SOURCE: &'static str = file!();
}
use ash::vk::Handle;
use parking_lot::Mutex;
use rdna::seal::{Evaluation, EvaluationPolicy, Off as SealOff, On as SealOn};
use std::sync::LazyLock;

/// The most a block holds, bytes ("about 256 MiB"): the block is smaller where the heap is (`Policy`).
pub(in crate::gpu::native_frame::images) const BLOCK_CAP: u64 = 256 << 20;
/// The images' share of the device's allocation count, as a divisor: the rest is left to the buffers, rings and mirrors that
/// draw on the same device-wide `maxMemoryAllocationCount`.
const SHARE_DIV: u32 = 2;
/// A prefers-dedicated image takes its own allocation from this fraction of a block up (below it, the hint is not worth an
/// allocation of the count: the image goes into a block).
const LARGE_DIV: u64 = 8;

/// What the device report says that decides the placement of images of one memory type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct Policy {
    /// Bytes of one block: the smaller of `BLOCK_CAP` and a quarter of the heap, and not less than the heap divided by the
    /// image budget (so a device with a small `maxMemoryAllocationCount` still reaches all its heap).
    pub block: u64,
    /// The most allocations (blocks and dedicated ones together) the images hold at once.
    pub budget: u32,
}

impl Policy {
    pub(in crate::gpu::native_frame::images) fn new(max_allocations: u32, heap_size: u64) -> Policy {
        let budget = (max_allocations / SHARE_DIV).max(1);
        let base = BLOCK_CAP.min(heap_size / 4);
        let reach = heap_size.div_ceil(budget as u64);
        Policy { block: base.max(reach).max(1), budget }
    }

    /// An image of `size` bytes goes into a block unless it must (or, large, prefers to) have its own memory or does not fit a block.
    pub(super) fn dedicated(&self, size: u64, requires: bool, prefers: bool) -> bool {
        requires || size > self.block || (prefers && size >= self.block / LARGE_DIV)
    }
}

/// An image's memory requirements and dedicated need, as the device reported them.
#[derive(Clone, Copy, Debug)]
pub(in crate::gpu::native_frame::images) struct Req {
    pub size: u64,
    pub alignment: u64,
    /// `VkMemoryDedicatedRequirements`: the image must have its own allocation / would do better with one.
    pub requires_dedicated: bool,
    pub prefers_dedicated: bool,
}

pub(super) const DEVICE_LOCAL_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/memplace.rs::place_on", check: "image.placement.device_local_type",
    part: "0", prerequisite: "requirements bits and reported types", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_device_local<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, r: vk::MemoryRequirements, properties: &vk::PhysicalDeviceMemoryProperties) -> Option<u32> {
    match (0..properties.memory_type_count).find(|&i| r.memory_type_bits & (1 << i) != 0
        && properties.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)) {
        Some(ty) => rdna::decide!(P, evaluation, "image.seal.memory.type.found", Some(ty)),
        None => None,
    }
}

#[inline(always)]
fn take_device_local<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, r: vk::MemoryRequirements, properties: &vk::PhysicalDeviceMemoryProperties) -> Option<u32> {
    let result = decide_device_local(evaluation, r, properties);
    rdna::consume_decision!(P, evaluation, "image.seal.memory.type.consume", result)
}

pub(super) const DEDICATED_ROUTE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/memplace.rs::Placer::place", check: "image.placement.dedicated_route",
    part: "0", prerequisite: "reported dedication and bytes", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_dedication<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, policy: Policy, req: Req) -> bool {
    if policy.dedicated(req.size, req.requires_dedicated, req.prefers_dedicated) {
        rdna::decide!(P, evaluation, "image.seal.memory.dedication.dedicated", true)
    } else {
        rdna::decide!(P, evaluation, "image.seal.memory.dedication.pool", false)
    }
}

#[inline(always)]
fn take_dedication<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, policy: Policy, req: Req) -> bool {
    let result = decide_dedication(evaluation, policy, req);
    rdna::consume_decision!(P, evaluation, "image.seal.memory.dedication.consume", result)
}

pub(super) const DEDICATED_BUDGET_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/memplace.rs::Placer::place", check: "image.placement.dedicated_budget",
    part: "0", prerequisite: "dedicated route", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_budget<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, count: u32, policy: Policy) -> bool {
    if count < policy.budget {
        rdna::decide!(P, evaluation, "image.seal.memory.budget.available", true)
    } else {
        rdna::decide!(P, evaluation, "image.seal.memory.budget.spent", false)
    }
}

#[inline(always)]
fn take_budget<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, count: u32, policy: Policy) -> bool {
    let result = decide_budget(evaluation, count, policy);
    rdna::consume_decision!(P, evaluation, "image.seal.memory.budget.consume", result)
}

pub(super) const POOL_BUDGET_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/memplace.rs::Placer::place", check: "image.placement.pool_budget",
    part: "0", prerequisite: "no sufficiently big free block range", ..w::HOST_STAGING_ROW
};

pub(super) const FREE_TOTAL_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/memplace.rs::Block::carve", check: "image.placement.free_total",
    part: "0", prerequisite: "candidate block", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_free_total<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, total: u64, size: u64) -> bool {
    if total >= size {
        rdna::decide!(P, evaluation, "image.seal.memory.free_total.enough", true)
    } else {
        rdna::decide!(P, evaluation, "image.seal.memory.free_total.short", false)
    }
}

#[inline(always)]
fn take_free_total<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, total: u64, size: u64) -> bool {
    let result = decide_free_total(evaluation, total, size);
    rdna::consume_decision!(P, evaluation, "image.seal.memory.free_total.consume", result)
}

pub(super) const ALIGN_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/memplace.rs::Block::carve", check: "image.placement.align_overflow",
    part: "0", prerequisite: "candidate free span and alignment", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_alignment<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, offset: u64, align: u64) -> Option<u64> {
    match offset.checked_next_multiple_of(align) {
        Some(at) => rdna::decide!(P, evaluation, "image.seal.memory.alignment.representable", Some(at)),
        None => None,
    }
}

#[inline(always)]
fn take_alignment<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, offset: u64, align: u64) -> Option<u64> {
    let result = decide_alignment(evaluation, offset, align);
    rdna::consume_decision!(P, evaluation, "image.seal.memory.alignment.consume", result)
}

pub(super) const EXTENT_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/memplace.rs::Block::carve", check: "image.placement.extent_overflow",
    part: "0", prerequisite: "aligned span and requested size", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_extent<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, at: u64, size: u64) -> Option<u64> {
    match at.checked_add(size) {
        Some(end) => rdna::decide!(P, evaluation, "image.seal.memory.extent.representable", Some(end)),
        None => None,
    }
}

#[inline(always)]
fn take_extent<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, at: u64, size: u64) -> Option<u64> {
    let result = decide_extent(evaluation, at, size);
    rdna::consume_decision!(P, evaluation, "image.seal.memory.extent.consume", result)
}

pub(super) const PREFIX_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/memplace.rs::Block::carve", check: "image.placement.retained_prefix",
    part: "0", prerequisite: "successful carve leaves prefix", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_prefix<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, at: u64, off: u64) -> bool {
    if at > off {
        rdna::decide!(P, evaluation, "image.seal.memory.prefix.retained", true)
    } else {
        rdna::decide!(P, evaluation, "image.seal.memory.prefix.empty", false)
    }
}

#[inline(always)]
fn take_prefix<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, at: u64, off: u64) -> bool {
    let result = decide_prefix(evaluation, at, off);
    rdna::consume_decision!(P, evaluation, "image.seal.memory.prefix.consume", result)
}

pub(super) const SUFFIX_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/memplace.rs::Block::carve", check: "image.placement.retained_suffix",
    part: "0", prerequisite: "successful carve leaves suffix", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_suffix<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, end: u64, limit: u64) -> bool {
    if end < limit {
        rdna::decide!(P, evaluation, "image.seal.memory.suffix.retained", true)
    } else {
        rdna::decide!(P, evaluation, "image.seal.memory.suffix.empty", false)
    }
}

#[inline(always)]
fn take_suffix<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, end: u64, limit: u64) -> bool {
    let result = decide_suffix(evaluation, end, limit);
    rdna::consume_decision!(P, evaluation, "image.seal.memory.suffix.consume", result)
}

pub(super) const REUSED_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/memplace.rs::Placer::place", check: "image.placement.reuse_block",
    part: "0", prerequisite: "pooled route", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_reusable<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, placed: Option<Placed>) -> Option<Placed> {
    match placed {
        Some(placed) => rdna::decide!(P, evaluation, "image.seal.memory.reuse.found", Some(placed)),
        None => rdna::decide!(P, evaluation, "image.seal.memory.reuse.missing", None),
    }
}

#[inline(always)]
fn take_reusable<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, placed: Option<Placed>) -> Option<Placed> {
    let result = decide_reusable(evaluation, placed);
    rdna::consume_decision!(P, evaluation, "image.seal.memory.reuse.consume", result)
}

pub(super) const PLACE_IMAGE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/create.rs::make_image_with", check: "image.create.placement",
    part: "0", prerequisite: "image created", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_placement_for_bind<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, placement: Result<Placed, String>) -> Result<Placed, String> {
    match placement {
        Ok(placed) => rdna::decide!(P, evaluation, "image.seal.memory.placement.ready", Ok(placed)),
        Err(why) => rdna::decide!(P, evaluation, "image.seal.memory.placement.refused", Err(why)),
    }
}

#[inline(always)]
fn take_placement_for_bind<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, placement: Result<Placed, String>) -> Result<Placed, String> {
    let result = decide_placement_for_bind(evaluation, placement);
    rdna::consume_decision!(P, evaluation, "image.seal.memory.placement.consume", result)
}

pub(super) const REQUIREMENTS_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/memplace.rs::place_on", check: "image.placement.memory_requirements",
    part: "0", prerequisite: "successful image create", ..w::HOST_STAGING_ROW
};

#[inline(always)]
fn decide_image_requirements<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, c: &crate::gpu::vk::Ctx, image: vk::Image) -> (vk::MemoryRequirements, Req) {
    let mut dedicated = vk::MemoryDedicatedRequirements::default();
    let mut report = vk::MemoryRequirements2::default().push_next(&mut dedicated);
    // vkGetImageMemoryRequirements2 returns the requirements through pMemoryRequirements.
    // A query for a successfully created internal image has no VkResult.
    unsafe { c.device.get_image_memory_requirements2(&vk::ImageMemoryRequirementsInfo2::default().image(image), &mut report) };
    let memory = report.memory_requirements;
    let req = Req {
        size: memory.size,
        alignment: memory.alignment,
        requires_dedicated: dedicated.requires_dedicated_allocation != 0,
        prefers_dedicated: dedicated.prefers_dedicated_allocation != 0,
    };
    rdna::decide!(P, evaluation, "image.seal.memory.requirements.returned", (memory, req))
}

#[inline(always)]
fn take_image_requirements<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, c: &crate::gpu::vk::Ctx, image: vk::Image) -> (vk::MemoryRequirements, Req) {
    let result = decide_image_requirements(evaluation, c, image);
    rdna::consume_decision!(P, evaluation, "image.seal.memory.requirements.consume", result)
}

fn budget_check(v: &mut w::Visits, rule: w::Rule, count: u32, policy: Policy) {
    // Vulkan maxMemoryAllocationCount is a device limit; Policy reserves half for images.
    wi::threshold(v, PlacementProof(()), rule, 0, "image_allocation_count", u64::from(u32::MAX),
        Some(u64::from(policy.budget - 1)), u64::from(count));
}

fn allocation_check(v: &mut w::Visits, rule: w::Rule, result: Option<bool>, size: u64) {
    let proof = if rule == wi::DEDICATED_ALLOCATION { "dedicated_route_and_allocation_slot" }
        else if rule == wi::ALLOCATE_BLOCK { "no_reusable_block_and_allocation_slot" }
        else { "block_allocation_failed_and_request_is_smaller" };
    let outcome = result.map_or(Outcome::Unresolved(proof), |pass| Outcome::Assumed { proof, pass });
    v.check(rule, 0, outcome, Some(size),
        (!result.unwrap_or(false)).then_some(if result.is_some() { "image_create_failed" } else { "unattempted_vkAllocateMemory_return" }));
}

fn place_allocation<D: ImageDiagnostics>(dev: &mut dyn Device, diag: &D, rule: w::Rule, ty: u32,
    size: u64, dedicated: Option<vk::Image>,
) -> Result<vk::DeviceMemory, String> {
    if !D::WHAT_IF {
        return dev.allocate(ty, size, dedicated);
    }
    let row = if rule == wi::DEDICATED_ALLOCATION { w::DEDICATED_ALLOC_ROW }
        else if rule == wi::ALLOCATE_BLOCK { w::BLOCK_ALLOC_ROW }
        else { w::BLOCK_RETRY_ROW };
    let mut observed = None;
    diag.what_if(|visits| {
        if let Some(mut evaluation) = visits.image_evaluation(row, row.prerequisite) {
            observed = Some(dev.allocate_observed(Some(&mut evaluation), ty, size, dedicated));
        }
    });
    let (result, vulkan_attempted) = observed.unwrap_or_else(|| dev.allocate_observed(None, ty, size, dedicated));
    diag.what_if(|v| allocation_check(v, rule, vulkan_attempted.then(|| result.is_ok()), size));
    result
}

pub(super) fn device_local_type<D: ImageDiagnostics>(diag: &D, r: vk::MemoryRequirements,
    p: &vk::PhysicalDeviceMemoryProperties,
) -> Option<u32> {
    let ty = w::with_image_evaluation(diag, DEVICE_LOCAL_ROW, DEVICE_LOCAL_ROW.prerequisite,
            |evaluation| take_device_local(evaluation, r, p),
            || take_device_local(&mut Evaluation::<SealOff>::off(), r, p));
    diag.what_if(|v| {
        let possible = u32::MAX.checked_shr(32 - p.memory_type_count.min(32)).unwrap_or(0);
        let local = p.memory_types.iter().take(p.memory_type_count as usize).enumerate()
            .filter(|(_, t)| t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
            .fold(0u32, |mask, (i, _)| mask | (1 << i));
        // VkMemoryRequirements: "Bit i is set if and only if the memory type i ... is supported for the resource."
        let available = r.memory_type_bits & possible;
        wi::values(v, PlacementProof(()), wi::MEMORY_REQUIREMENTS, 0, wi::Set::Intersects {
            field: "returned_memoryTypeBits", possible, required: possible,
        }, Some(available != 0), Some(u64::from(r.memory_type_bits)));
        wi::values(v, PlacementProof(()), wi::DEVICE_LOCAL_TYPE, 0, wi::Set::Intersects {
            field: "memoryTypeBits", possible, required: local,
        }, Some(ty.is_some()), Some(u64::from(r.memory_type_bits)));
    });
    ty
}

/// What the placer needs of the device: its allocation count limit, a heap's size, and allocating and freeing memory.
pub(in crate::gpu::native_frame::images) trait Device {
    fn max_allocations(&self) -> u32;
    fn heap_size(&self, ty: u32) -> u64;
    /// One `vkAllocateMemory` of `size` bytes in type `ty`, with a `VkMemoryDedicatedAllocateInfo` naming `dedicated` if given.
    fn allocate(&mut self, ty: u32, size: u64, dedicated: Option<vk::Image>) -> Result<vk::DeviceMemory, String>;
    /// The second field confirms a real Vulkan call, independently of the
    /// placer accepting the result. Software budget stops and model devices
    /// have no Vulkan result to report.
    fn allocate_observed(&mut self, _: Option<&mut Evaluation<'_, SealOn>>, ty: u32, size: u64, dedicated: Option<vk::Image>)
        -> (Result<vk::DeviceMemory, String>, bool) {
        (self.allocate(ty, size, dedicated), false)
    }
    fn free(&mut self, memory: vk::DeviceMemory);
}

/// Why no memory was given: both are the named stop `image_create_failed`.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum Refusal {
    /// The images' share of the allocation count is spent.
    CountSpent,
    /// The device has no room (the driver or the video-memory gate refused the allocation).
    DeviceFull(String),
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refusal::CountSpent => write!(f, "the images' share of maxMemoryAllocationCount is spent"),
            Refusal::DeviceFull(e) => write!(f, "{e}"),
        }
    }
}

/// Where an image was bound: the allocation and the offset in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Placed {
    pub memory: vk::DeviceMemory,
    pub offset: u64,
}

#[inline(always)]
fn bind_image_on_device<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    c: &crate::gpu::vk::Ctx, image: vk::Image, placed: Placed,
) -> Result<(), vk::Result> {
    // Vulkan vkBindImageMemory binds the given memory interval on VK_SUCCESS.
    let call = || unsafe { c.device.bind_image_memory(image, placed.memory, placed.offset).map_err(vk_lost("vkBindImageMemory")) };
    #[cfg(test)]
    let call = || crate::gpu::vk::test_failure::take(crate::gpu::vk::test_failure::Call::BindImageMemory)
        .map_or_else(call, Err);
    match call() {
        Ok(()) => rdna::decide!(P, evaluation, "image.create.bind.bound", Ok(())),
        Err(why) => rdna::decide!(P, evaluation, "image.create.bind.failed", Err(why)),
    }
}

#[inline(always)]
fn take_image_binding<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    c: &crate::gpu::vk::Ctx, image: vk::Image, placed: Placed,
) -> Result<(), vk::Result> {
    let result = bind_image_on_device(evaluation, c, image, placed);
    rdna::consume_decision!(P, evaluation, "image.create.bind.consume", result)
}

pub(super) struct Block {
    memory: vk::DeviceMemory,
    size: u64,
    /// Free ranges: offset -> length, never touching (a returned range is joined to its neighbours).
    free: BTreeMap<u64, u64>,
    free_total: u64,
}

impl Block {
    pub(super) fn new(memory: vk::DeviceMemory, size: u64) -> Block {
        Block { memory, size, free: BTreeMap::from([(0, size)]), free_total: size }
    }

    /// The first free range that holds `size` bytes at a multiple of `align`, carved out; its offset.
    pub(super) fn carve<D: ImageDiagnostics>(&mut self, size: u64, align: u64, diag: &D) -> Option<u64> {
        let enough = w::with_image_evaluation(diag, FREE_TOTAL_ROW, FREE_TOTAL_ROW.prerequisite,
            |evaluation| take_free_total(evaluation, self.free_total, size),
            || take_free_total(&mut Evaluation::<SealOff>::off(), self.free_total, size));
        diag.what_if(|v| {
            wi::threshold(v, PlacementProof(()), wi::FREE_TOTAL, 0, "allocation_size", u64::MAX, Some(self.free_total), size);
            for (&off, &len) in &self.free {
                let aligned = off.checked_next_multiple_of(align.max(1));
                // For a positive alignment, its greatest representable multiple is the upper endpoint.
                let limit = u64::MAX - u64::MAX % align.max(1);
                wi::threshold(v, PlacementProof(()), wi::ALIGN_OVERFLOW, 0, "free_range_offset", u64::MAX, Some(limit), off);
                if let Some(at) = aligned {
                    wi::threshold(v, PlacementProof(()), wi::EXTENT_OVERFLOW, 0, "allocation_size", u64::MAX, Some(u64::MAX - at), size);
                    if (off + len).checked_sub(at).is_some_and(|room| size <= room) {
                        wi::partition(v, PlacementProof(()), wi::RETAINED_PREFIX, 0, "successful_carve", "aligned_start>range_start",
                            "aligned_start=range_start", at > off, Some(at - off));
                        wi::partition(v, PlacementProof(()), wi::RETAINED_SUFFIX, 0, "successful_carve", "aligned_start+size<range_end",
                            "aligned_start+size=range_end", at + size < off + len, Some(off + len - at - size));
                    } else {
                        wi::na(v, &[wi::RETAINED_PREFIX, wi::RETAINED_SUFFIX], "carve_does_not_fit");
                    }
                } else {
                    wi::blocked(v, &[wi::EXTENT_OVERFLOW], "aligned_range_start_overflows");
                    wi::na(v, &[wi::RETAINED_PREFIX, wi::RETAINED_SUFFIX], "carve_does_not_fit");
                }
            }
        });
        if !enough {
            return None;
        }
        let align = align.max(1);
        let (off, len, at) = self.free.iter().find_map(|(&off, &len)| {
            let at = w::with_image_evaluation(diag, ALIGN_ROW, ALIGN_ROW.prerequisite,
            |evaluation| take_alignment(evaluation, off, align),
            || take_alignment(&mut Evaluation::<SealOff>::off(), off, align))?;
            let end = w::with_image_evaluation(diag, EXTENT_ROW, EXTENT_ROW.prerequisite,
            |evaluation| take_extent(evaluation, at, size),
            || take_extent(&mut Evaluation::<SealOff>::off(), at, size))?;
            (end <= off + len).then_some((off, len, at))
        })?;
        self.free.remove(&off);
        if w::with_image_evaluation(diag, PREFIX_ROW, PREFIX_ROW.prerequisite,
            |evaluation| take_prefix(evaluation, at, off),
            || take_prefix(&mut Evaluation::<SealOff>::off(), at, off)) {
            self.free.insert(off, at - off);
        }
        let end = at + size;
        if w::with_image_evaluation(diag, SUFFIX_ROW, SUFFIX_ROW.prerequisite,
            |evaluation| take_suffix(evaluation, end, off + len),
            || take_suffix(&mut Evaluation::<SealOff>::off(), end, off + len)) {
            self.free.insert(end, off + len - end);
        }
        self.free_total -= size;
        Some(at)
    }

    /// Gives `off..off + size` back, joined to a free neighbour on either side.
    fn give_back(&mut self, off: u64, size: u64) {
        let (mut start, mut len) = (off, size);
        if let Some((&p, &pl)) = self.free.range(..off).next_back() {
            if p + pl == off {
                self.free.remove(&p);
                start = p;
                len += pl;
            }
        }
        if let Some(&nl) = self.free.get(&(off + size)) {
            self.free.remove(&(off + size));
            len += nl;
        }
        self.free.insert(start, len);
        self.free_total += size;
    }
}

enum Owned {
    /// A range of the block of type `ty` whose memory is `memory` (the block is found by it: blocks come and go in `free_idle`).
    Range { ty: u32, memory: vk::DeviceMemory, offset: u64, size: u64 },
    /// An allocation of its own, in type `ty`, of `size` bytes.
    Dedicated { ty: u32, memory: vk::DeviceMemory, size: u64 },
}

/// An image's range or allocation taken out of the placer's books but not given back yet (`Placer::detach`): the image's handle is
/// free to be placed again, the range stays reserved until [`Placer::give_back`].
pub(in crate::gpu::native_frame::images) struct Held(Owned);

/// What the placer holds of one placed image (`Placer::placed`): the memory type, the bytes it takes (its `VkMemoryRequirements::size`),
/// and whether its memory is an allocation of its own (freeing it frees one allocation of the count at once; a range of a block
/// frees none until the block is idle).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct PlacedInfo {
    pub ty: u32,
    pub size: u64,
    pub dedicated: bool,
}

/// What the placer holds now, taken under one lock (`Placer::survey`): the allocations alive, the memory types it holds anything in
/// (bit `ty`), the bytes free inside the blocks of each type, the blocks no image is in, and what each asked image takes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct Survey {
    pub allocations: u32,
    pub held_types: u32,
    /// (type, free bytes inside its blocks), only types that have blocks.
    pub room: Vec<(u32, u64)>,
    /// Blocks with no image in them.
    pub idle_blocks: u32,
    /// For each image asked, in order: what it takes, None when the placer did not place it.
    pub images: Vec<Option<PlacedInfo>>,
}

/// The images' share of the device's allocation count (`Policy::budget`): the number the count rule of the store's eviction measures.
pub(in crate::gpu::native_frame::images) fn image_allocation_cap(max_allocations: u32) -> u32 {
    (max_allocations / SHARE_DIV).max(1)
}

/// The device memory of the store's images.
#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct Placer {
    blocks: HashMap<u32, Vec<Block>>,
    owned: HashMap<u64, Owned>,
    /// Allocations alive now (blocks and dedicated ones).
    count: u32,
}

impl Placer {
    /// Memory for `image` (raw handle `image`) in type `ty`: a range of a block of the type, or an allocation of its own.
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn place(&mut self, dev: &mut dyn Device, image: vk::Image, ty: u32, req: Req) -> Result<Placed, Refusal> {
        self.place_with(dev, image, ty, req, &NoDiag::default())
    }

    pub(in crate::gpu::native_frame::images) fn place_with<D: ImageDiagnostics>(&mut self, dev: &mut dyn Device, image: vk::Image, ty: u32, req: Req, diag: &D) -> Result<Placed, Refusal> {
        let pol = Policy::new(dev.max_allocations(), dev.heap_size(ty));
        let dedicated = w::with_image_evaluation(diag, DEDICATED_ROUTE_ROW, DEDICATED_ROUTE_ROW.prerequisite,
            |evaluation| take_dedication(evaluation, pol, req),
            || take_dedication(&mut Evaluation::<SealOff>::off(), pol, req));
        diag.what_if(|v| wi::partition(v, PlacementProof(()), wi::DEDICATED_ROUTE, 0, "requires,prefers,size,block",
            "requires||size>block||(prefers&&size>=block/8)",
            "!requires&&size<=block&&(!prefers||size<block/8)", dedicated, Some(req.size)));
        if dedicated {
            let budget = w::with_image_evaluation(diag, DEDICATED_BUDGET_ROW, DEDICATED_BUDGET_ROW.prerequisite,
            |evaluation| take_budget(evaluation, self.count, pol),
            || take_budget(&mut Evaluation::<SealOff>::off(), self.count, pol));
            diag.what_if(|v| {
                budget_check(v, wi::DEDICATED_BUDGET, self.count, pol);
                wi::na(v, &[wi::POOL_BUDGET, wi::REUSE_BLOCK, wi::ALLOCATE_BLOCK, wi::TRY_MINIMUM_BLOCK], "dedicated");
                if !budget {
                    allocation_check(v, wi::DEDICATED_ALLOCATION, None, req.size);
                }
            });
            if !budget {
                return Err(Refusal::CountSpent);
            }
            let memory = place_allocation(dev, diag, wi::DEDICATED_ALLOCATION, ty, req.size, Some(image))
                .map_err(Refusal::DeviceFull)?;
            self.count += 1;
            self.owned.insert(image.as_raw(), Owned::Dedicated { ty, memory, size: req.size });
            return Ok(Placed { memory, offset: 0 });
        }
        let blocks = self.blocks.entry(ty).or_default();
        diag.what_if(|v| {
            wi::na(v, &[wi::DEDICATED_BUDGET, wi::DEDICATED_ALLOCATION], "pooled");
            let align = req.alignment.max(1);
            let capacity = blocks.iter().flat_map(|b| b.free.iter()).filter_map(|(&off, &len)| {
                (off + len).checked_sub(off.checked_next_multiple_of(align)?)
            }).max();
            wi::threshold(v, PlacementProof(()), wi::REUSE_BLOCK, 0, "allocation_size", u64::MAX, capacity, req.size);
        });
        let reused = blocks.iter_mut().find_map(|block| {
            block.carve(req.size, req.alignment, diag).map(|offset| Placed { memory: block.memory, offset })
        });
        if let Some(placed) = w::with_image_evaluation(diag, REUSED_ROW, REUSED_ROW.prerequisite,
            |evaluation| take_reusable(evaluation, reused),
            || take_reusable(&mut Evaluation::<SealOff>::off(), reused)) {
            diag.what_if(|v| wi::na(v, &[wi::POOL_BUDGET, wi::ALLOCATE_BLOCK, wi::TRY_MINIMUM_BLOCK], "free_block_reused"));
            self.owned.insert(image.as_raw(), Owned::Range { ty, memory: placed.memory, offset: placed.offset, size: req.size });
            return Ok(placed);
        }
        let budget = w::with_image_evaluation(diag, POOL_BUDGET_ROW, POOL_BUDGET_ROW.prerequisite,
            |evaluation| take_budget(evaluation, self.count, pol),
            || take_budget(&mut Evaluation::<SealOff>::off(), self.count, pol));
        diag.what_if(|v| {
            budget_check(v, wi::POOL_BUDGET, self.count, pol);
            if !budget {
                allocation_check(v, wi::ALLOCATE_BLOCK, None, pol.block);
                if req.size < pol.block {
                    allocation_check(v, wi::TRY_MINIMUM_BLOCK, None, req.size);
                } else {
                    wi::na(v, &[wi::TRY_MINIMUM_BLOCK], "no_smaller_allocation");
                }
            }
        });
        if !budget {
            return Err(Refusal::CountSpent);
        }
        // A new block; where the device cannot give a whole block, one of this image's size (the least that holds it).
        let allocated = place_allocation(dev, diag, wi::ALLOCATE_BLOCK, ty, pol.block, None);
        diag.what_if(|v| {
            if allocated.is_ok() || req.size >= pol.block {
                wi::na(v, &[wi::TRY_MINIMUM_BLOCK], "no_smaller_retry_needed");
            }
        });
        let (memory, size) = match allocated {
            Ok(m) => (m, pol.block),
            Err(_) if req.size < pol.block => {
                let minimum = place_allocation(dev, diag, wi::TRY_MINIMUM_BLOCK, ty, req.size, None)
                    .map_err(Refusal::DeviceFull)?;
                (minimum, req.size)
            }
            Err(e) => return Err(Refusal::DeviceFull(e)),
        };
        self.count += 1;
        let mut b = Block::new(memory, size);
        let offset = b.carve(req.size, req.alignment, diag).expect("a new block holds an image no larger than itself at offset 0");
        blocks.push(b);
        self.owned.insert(image.as_raw(), Owned::Range { ty, memory, offset, size: req.size });
        Ok(Placed { memory, offset })
    }

    /// Returns `image`'s memory (call after `vkDestroyImage`): a range goes back to its block's free list, a dedicated
    /// allocation is freed. False when the placer did not place the image.
    pub(in crate::gpu::native_frame::images) fn release(&mut self, dev: &mut dyn Device, image: vk::Image) -> bool {
        match self.detach(image) {
            Some(h) => {
                self.give_back(dev, h);
                true
            }
            None => false,
        }
    }

    /// Takes `image` out of the books (its raw handle may be placed again at once, as Vulkan hands a destroyed image's value to a later
    /// one) and keeps its range or allocation reserved. Call before `vkDestroyImage`, and [`Placer::give_back`] after it: a store whose
    /// frees run on another thread than the one that makes images (`images/evict.rs`) cannot have the new image's entry taken by the
    /// old one's release.
    pub(in crate::gpu::native_frame::images) fn detach(&mut self, image: vk::Image) -> Option<Held> {
        self.owned.remove(&image.as_raw()).map(Held)
    }

    /// Gives a detached range back to its block's free list, or frees a detached allocation.
    pub(in crate::gpu::native_frame::images) fn give_back(&mut self, dev: &mut dyn Device, held: Held) {
        match held.0 {
            Owned::Range { ty, memory, offset, size } => {
                let blocks = self.blocks.get_mut(&ty).expect("a placed range's type has blocks");
                blocks.iter_mut().find(|b| b.memory == memory).expect("a placed range's block is alive while the range is").give_back(offset, size);
            }
            Owned::Dedicated { memory, .. } => {
                dev.free(memory);
                self.count -= 1;
            }
        }
    }

    /// Frees every block and dedicated allocation still held (the images are destroyed first).
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn free_all(&mut self, dev: &mut dyn Device) {
        for (_, o) in self.owned.drain() {
            if let Owned::Dedicated { memory, .. } = o {
                dev.free(memory);
            }
        }
        for (_, bs) in self.blocks.drain() {
            for b in bs {
                dev.free(b.memory);
            }
        }
        self.count = 0;
    }

    /// Frees every block that has no image in it (one `vkFreeMemory` each). Blocks that still hold an image stay, so the
    /// placer can be shared: whoever drops its images calls this and the memory nobody uses goes back to the device.
    pub(in crate::gpu::native_frame::images) fn free_idle(&mut self, dev: &mut dyn Device) {
        self.free_idle_keep(dev, 0);
    }

    /// [`Placer::free_idle`], but of the idle blocks of each memory type the `keep` first stay (the store's reaper keeps one per type
    /// while nothing presses, so images that come and go do not allocate and free a block each time; under pressure it keeps none).
    pub(in crate::gpu::native_frame::images) fn free_idle_keep(&mut self, dev: &mut dyn Device, keep: usize) {
        let mut freed = 0;
        for bs in self.blocks.values_mut() {
            let mut kept = 0;
            bs.retain(|b| {
                let idle = b.free_total == b.size;
                if idle && kept < keep {
                    kept += 1;
                    return true;
                }
                if idle {
                    dev.free(b.memory);
                    freed += 1;
                }
                !idle
            });
        }
        self.blocks.retain(|_, bs| !bs.is_empty());
        self.count -= freed;
    }

    /// What the placer holds of each of `images` and in total, under the one lock the caller took: the store's per-flip read for its
    /// memory budget rule (`images/evict.rs`). Cost: one pass over the blocks and one lookup per image asked.
    pub(in crate::gpu::native_frame::images) fn survey(&self, images: &[vk::Image]) -> Survey {
        let mut held_types = 0u32;
        let mut room = Vec::new();
        let mut idle_blocks = 0;
        for (&ty, bs) in &self.blocks {
            if !bs.is_empty() && ty < 32 {
                held_types |= 1 << ty;
                room.push((ty, bs.iter().map(|b| b.free_total).sum()));
                idle_blocks += bs.iter().filter(|b| b.free_total == b.size).count() as u32;
            }
        }
        for o in self.owned.values() {
            if let Owned::Dedicated { ty, .. } = o {
                if *ty < 32 {
                    held_types |= 1 << *ty;
                }
            }
        }
        room.sort_unstable();
        Survey { allocations: self.count, held_types, room, idle_blocks, images: images.iter().map(|i| self.placed(*i)).collect() }
    }

    /// What `image` takes of the placer, None when the placer did not place it.
    pub(in crate::gpu::native_frame::images) fn placed(&self, image: vk::Image) -> Option<PlacedInfo> {
        match self.owned.get(&image.as_raw())? {
            Owned::Range { ty, size, .. } => Some(PlacedInfo { ty: *ty, size: *size, dedicated: false }),
            Owned::Dedicated { ty, size, .. } => Some(PlacedInfo { ty: *ty, size: *size, dedicated: true }),
        }
    }

    /// Whether the placer holds nothing.
    pub(in crate::gpu::native_frame::images) fn is_empty(&self) -> bool {
        self.owned.is_empty() && self.blocks.is_empty()
    }

    /// Allocations alive now.
    pub(in crate::gpu::native_frame::images) fn allocations(&self) -> u32 {
        self.count
    }
}

/// The one placer of the process's images, shared by every site that makes an image (see the module doc). A handle is cheap to
/// copy around; all handles reach the same blocks and the same count.
#[derive(Clone)]
pub(crate) struct SharedPlacer(Arc<Mutex<Placer>>);

static DEVICE_PLACER: LazyLock<SharedPlacer> = LazyLock::new(SharedPlacer::new);

impl Default for SharedPlacer {
    /// The device's placer (what every store, the worker and the picture use).
    fn default() -> Self {
        DEVICE_PLACER.clone()
    }
}

impl SharedPlacer {
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn assert_device_default(&self) {
        assert!(Arc::ptr_eq(&self.0, &DEVICE_PLACER.0));
    }

    /// A placer of its own (the device's is `default()`).
    pub(in crate::gpu::native_frame::images) fn new() -> SharedPlacer {
        SharedPlacer(Arc::new(Mutex::new(Placer::default())))
    }

    /// [`Placer::place`] under the lock.
    pub(in crate::gpu::native_frame::images) fn place(&self, dev: &mut dyn Device, image: vk::Image, ty: u32, req: Req) -> Result<Placed, Refusal> {
        self.0.lock().place_with(dev, image, ty, req, &NoDiag::default())
    }

    /// [`Placer::detach`] under the lock.
    pub(in crate::gpu::native_frame::images) fn detach(&self, image: vk::Image) -> Option<Held> {
        self.0.lock().detach(image)
    }

    /// [`Placer::give_back`] under the lock.
    pub(in crate::gpu::native_frame::images) fn give_back(&self, dev: &mut dyn Device, held: Held) {
        self.0.lock().give_back(dev, held)
    }

    /// [`Placer::release`] under the lock.
    pub(in crate::gpu::native_frame::images) fn release(&self, dev: &mut dyn Device, image: vk::Image) -> bool {
        self.0.lock().release(dev, image)
    }

    /// [`Placer::free_idle`] under the lock.
    pub(in crate::gpu::native_frame::images) fn free_idle(&self, dev: &mut dyn Device) {
        self.0.lock().free_idle(dev)
    }

    /// Whether the placer holds nothing (no block, no image).
    pub(crate) fn is_empty(&self) -> bool {
        self.0.lock().is_empty()
    }

    /// Allocations alive now.
    pub(in crate::gpu::native_frame::images) fn allocations(&self) -> u32 {
        self.0.lock().allocations()
    }

    /// [`Placer::survey`] under the lock.
    pub(in crate::gpu::native_frame::images) fn survey(&self, images: &[vk::Image]) -> Survey {
        self.0.lock().survey(images)
    }

    /// [`Placer::placed`] for each of `images` under one lock.
    pub(in crate::gpu::native_frame::images) fn placed_of(&self, images: &[vk::Image]) -> Vec<Option<PlacedInfo>> {
        let p = self.0.lock();
        images.iter().map(|i| p.placed(*i)).collect()
    }

    /// [`Placer::free_all`] under the lock (tests: the images are gone and the made-up device is given everything back).
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn free_all(&self, dev: &mut dyn Device) {
        self.0.lock().free_all(dev)
    }

    /// [`Placer::free_idle_keep`] under the lock.
    pub(in crate::gpu::native_frame::images) fn free_idle_keep(&self, dev: &mut dyn Device, keep: usize) {
        self.0.lock().free_idle_keep(dev, keep)
    }

    /// Makes memory for `image` as the device asks (`VkMemoryDedicatedRequirements` of `vkGetImageMemoryRequirements2`),
    /// device-local, without binding it: the allocation and the offset in it. The caller binds (`vkBindImageMemory`) and
    /// names a failure there itself; the image's range is its own to give back with [`SharedPlacer::release_on`].
    /// The error is the refusal text (`no suitable memory type`, or `image memory (N bytes): <why>`).
    pub(crate) fn place_on(&self, c: &crate::gpu::vk::Ctx, image: vk::Image) -> Result<Placed, String> {
        self.place_on_with(c, image, &NoDiag::default())
    }

    fn place_on_with<D: ImageDiagnostics>(&self, c: &crate::gpu::vk::Ctx, image: vk::Image, diag: &D) -> Result<Placed, String> {
        let (r, req) = w::with_image_evaluation(diag, REQUIREMENTS_ROW, REQUIREMENTS_ROW.prerequisite,
            |evaluation| take_image_requirements(evaluation, c, image),
            || take_image_requirements(&mut Evaluation::<SealOff>::off(), c, image));
        let ty = device_local_type(diag, r, &c.mem_props);
        diag.what_if(|v| {
            if ty.is_none() {
                wi::blocked(v, &wi::PLACEMENT_RULES[2..], "device_local_memory_type");
            }
        });
        let ty = ty.ok_or("no suitable memory type")?;
        self.0.lock().place_with(&mut CtxDevice(c), image, ty, req, diag)
            .map_err(|e| format!("image memory ({} bytes): {e}", r.size))
    }

    /// [`SharedPlacer::place_on`] and `vkBindImageMemory`. The memory handle is the block's or the dedicated allocation's.
    pub(crate) fn bind_on(&self, c: &crate::gpu::vk::Ctx, image: vk::Image) -> Result<vk::DeviceMemory, String> {
        self.bind_on_with(c, image, &mut NoDiag::default(), |_, _, _| {})
    }

    pub(in crate::gpu::native_frame::images) fn bind_on_with<D: ImageDiagnostics>(
        &self, c: &crate::gpu::vk::Ctx, image: vk::Image, diag: &mut D,
        mut observed: impl FnMut(&mut D, super::createinfo::CreateStage, bool),
    ) -> Result<vk::DeviceMemory, String> {
        use super::createinfo::CreateStage;
        let placed = self.place_on_with(c, image, diag);
        observed(diag, CreateStage::Memory, placed.is_ok());
        let placed = if D::WHAT_IF {
            let mut pending = Some(placed);
            let mut adopted = None;
            diag.what_if(|visits| {
                if let Some(mut evaluation) = visits.image_evaluation(PLACE_IMAGE_ROW, PLACE_IMAGE_ROW.prerequisite) {
                    adopted = Some(take_placement_for_bind(&mut evaluation, pending.take().unwrap()));
                }
            });
            adopted.unwrap_or_else(|| take_placement_for_bind(&mut Evaluation::<SealOff>::off(), pending.take().unwrap()))
        } else {
            take_placement_for_bind(&mut Evaluation::<SealOff>::off(), placed)
        }?;
        let bound = w::with_image_evaluation(diag, w::BIND_IMAGE_ROW, "image created and placed",
            |evaluation| take_image_binding(evaluation, c, image, placed),
            || take_image_binding(&mut Evaluation::<SealOff>::off(), c, image, placed));
        if let Err(e) = bound {
            self.release_on(c, image);
            observed(diag, CreateStage::Bind, false);
            return Err(format!("bind image memory: {e}"));
        }
        observed(diag, CreateStage::Bind, true);
        Ok(placed.memory)
    }

    /// [`SharedPlacer::release`] on the real device (call after `vkDestroyImage`).
    pub(crate) fn release_on(&self, c: &crate::gpu::vk::Ctx, image: vk::Image) -> bool {
        self.release(&mut CtxDevice(c), image)
    }

    /// [`SharedPlacer::free_idle`] on the real device.
    pub(crate) fn free_idle_on(&self, c: &crate::gpu::vk::Ctx) {
        self.free_idle(&mut CtxDevice(c));
    }

    /// [`SharedPlacer::free_idle_keep`] on the real device.
    pub(in crate::gpu::native_frame::images) fn free_idle_keep_on(&self, c: &crate::gpu::vk::Ctx, keep: usize) {
        self.free_idle_keep(&mut CtxDevice(c), keep);
    }
}

/// The real device: the context's limits and heaps, allocations through its gate (`Ctx::refuse_alloc`, `note_alloc_fail`).
pub(in crate::gpu::native_frame::images) struct CtxDevice<'a>(pub(in crate::gpu::native_frame::images) &'a crate::gpu::vk::Ctx);

impl Device for CtxDevice<'_> {
    fn max_allocations(&self) -> u32 {
        self.0.limits.max_memory_allocation_count
    }

    fn heap_size(&self, ty: u32) -> u64 {
        let p = &self.0.mem_props;
        p.memory_heaps[p.memory_types[ty as usize].heap_index as usize].size
    }

    fn allocate(&mut self, ty: u32, size: u64, dedicated: Option<vk::Image>) -> Result<vk::DeviceMemory, String> {
        self.allocate_checked(&mut Evaluation::<SealOff>::off(), ty, size, dedicated).0
    }

    fn allocate_observed(&mut self, evaluation: Option<&mut Evaluation<'_, SealOn>>, ty: u32, size: u64, dedicated: Option<vk::Image>)
        -> (Result<vk::DeviceMemory, String>, bool) {
        match evaluation {
            Some(evaluation) => self.allocate_checked(evaluation, ty, size, dedicated),
            None => self.allocate_checked(&mut Evaluation::<SealOff>::off(), ty, size, dedicated),
        }
    }

    fn free(&mut self, memory: vk::DeviceMemory) {
        unsafe { self.0.device.free_memory(memory, None) };
    }
}

impl CtxDevice<'_> {
    #[inline(always)]
    fn allocate_checked<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>, ty: u32,
        size: u64, dedicated: Option<vk::Image>,
    ) -> (Result<vk::DeviceMemory, String>, bool) {
        let c = self.0;
        if c.refuse_alloc(ty, size) {
            return (Err(format!("vkAllocateMemory({size}): {} (refused: video memory ran out recently, or DS_SIM_VRAM_MIB)", crate::gpu::vk::SIM_OOM)), false);
        }
        (self.take_allocated_memory(evaluation, ty, size, dedicated), true)
    }

    #[inline(always)]
    fn take_allocated_memory<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>, ty: u32,
        size: u64, dedicated: Option<vk::Image>,
    ) -> Result<vk::DeviceMemory, String> {
        let result = self.allocate_image_memory(evaluation, ty, size, dedicated);
        rdna::consume_decision!(P, evaluation, "image.placement.allocate.consume", result)
    }

    #[inline(always)]
    fn allocate_image_memory<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>, ty: u32,
        size: u64, dedicated: Option<vk::Image>,
    ) -> Result<vk::DeviceMemory, String> {
        let c = self.0;
        let mut di = vk::MemoryDedicatedAllocateInfo::default();
        let mut ai = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty);
        if let Some(image) = dedicated {
            di = di.image(image);
            ai = ai.push_next(&mut di);
        }
        let t0 = std::time::Instant::now();
        let allocate = || unsafe { c.device.allocate_memory(&ai, None).map_err(vk_lost("vkAllocateMemory")) };
        #[cfg(test)]
        let injected = {
            use crate::gpu::vk::test_failure::{self, Call};
            test_failure::take(Call::ImageMemory { bytes: ai.allocation_size, dedicated: dedicated.is_some() })
        };
        #[cfg(test)]
        let allocate = || injected.map_or_else(allocate, Err);
        let r = allocate().map_err(|e| {
            // A unit-test response must not open the process-wide VRAM refusal window.
            #[cfg(test)]
            if injected.is_some() { return format!("vkAllocateMemory({size}): {e}") }
            c.note_alloc_fail(ty, size);
            format!("vkAllocateMemory({size}): {e}")
        });
        crate::gpu::vk::note_alloc("image memory", size, t0);
        match r {
            Ok(memory) => rdna::decide!(P, evaluation, "image.placement.allocate.allocated", Ok(memory)),
            Err(why) => rdna::decide!(P, evaluation, "image.placement.allocate.failed", Err(why)),
        }
    }
}

#[cfg(test)]
#[path = "tests/memplace.rs"]
mod tests;

#[cfg(test)]
#[path = "tests/placeall.rs"]
mod placeall_tests;

#[cfg(test)]
mod what_if_tests {
    use super::*;
    use crate::gpu::native_frame::issue::allwhy::what_if::Outcome;

    #[test]
    fn wifimg_free_range_rare_alignment_and_extent_overflow() {
        let memory = vk::DeviceMemory::from_raw(1);
        // Interior offsets check the carry out of the high bits, while other
        // free ranges make the free-total predicate pass.
        for (off, align, size, checked) in [
            (u64::MAX - 128, 256, 128, wi::ALIGN_OVERFLOW),
            (u64::MAX - 127, 64, 128, wi::EXTENT_OVERFLOW),
        ] {
            let mut block = Block {
                memory, size: u64::MAX,
                free: BTreeMap::from([(9, 5), (off, u64::MAX - off)]),
                free_total: 5 + (u64::MAX - off),
            };
            let before = block.free.clone();
            let diag = WithImageWhatIf::<NoDiag>::default();
            assert_eq!(block.carve(size, align, &diag), None);
            assert!(wi::outcomes(&diag, checked).iter().any(|o| matches!(o, Outcome::ImageValues { actual: Some(false), .. })));
            assert_eq!(block.free, before);
        }
    }

    #[test]
    fn wifimg_carve_publishes_only_the_real_prefix_and_suffix() {
        for (off, len, size, alignment, offset, prefix, suffix) in [
            (3, 30, 9, 8, 8, 5, 16),
            (8, 9, 9, 8, 8, 0, 0),
            (8, 10, 9, 8, 8, 0, 1),
            (3, 14, 9, 8, 8, 5, 0),
        ] {
            let memory = vk::DeviceMemory::from_raw(1);
            let mut block = Block { memory, size: off + len, free: BTreeMap::from([(off, len)]), free_total: len };
            let mut reference = Block { memory, size: off + len, free: block.free.clone(), free_total: len };
            let diag = WithImageWhatIf::<NoDiag>::default();
            assert_eq!(block.carve(size, alignment, &diag), Some(offset));
            assert_eq!(reference.carve(size, alignment, &NoDiag::default()), Some(offset));
            assert_eq!(block.free, reference.free);
            assert_eq!(block.free_total, prefix + suffix);
            for (rule, expected) in [(wi::RETAINED_PREFIX, prefix != 0), (wi::RETAINED_SUFFIX, suffix != 0)] {
                assert!(matches!(wi::outcomes(&diag, rule).as_slice(), [Outcome::ImageValues { actual: Some(pass), .. }] if *pass == expected));
            }
        }
    }
}

#[cfg(test)]
pub(super) fn wifimg_memory_witnesses(witness: &mut wi::Witnesses) {
    tests::wifimg_placement_witnesses(witness);
    let memory = vk::DeviceMemory::from_raw(1);
    for (off, len, align, size) in [
        (3, 30, 8, 9), (8, 9, 8, 9), (8, 9, 8, 10),
        (u64::MAX - 128, 128, 256, 1), (u64::MAX - 127, 127, 64, 128),
    ] {
        let make = || Block { memory, size: off + len, free: BTreeMap::from([(off, len)]), free_total: len };
        let mut strict = make();
        let mut replay = make();
        let diag = WithImageWhatIf::<NoDiag>::default();
        assert_eq!(replay.carve(size, align, &diag), strict.carve(size, align, &NoDiag::default()));
        assert_eq!((replay.free, replay.free_total), (strict.free, strict.free_total));
        witness.producer(&diag);
    }
    let diag = WithImageWhatIf::<NoDiag>::default();
    for mask in [0, 1, 1 << 16, 1 << 31] {
        let r = vk::MemoryRequirements { size: 4096, alignment: 256, memory_type_bits: mask };
        for local in [0, 16, 31] {
            let mut report = vk::PhysicalDeviceMemoryProperties { memory_type_count: 32, ..Default::default() };
            report.memory_types[local].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
            assert_eq!(device_local_type(&diag, r, &report), (mask & (1 << local) != 0).then_some(local as u32));
        }
    }
    witness.producer(&diag);
    if let Some(c) = crate::gpu::vk::try_ctx() {
        wifimg_allocation_witnesses(witness, c);
    }
}

#[cfg(test)]
fn wifimg_allocation_witnesses(witness: &mut wi::Witnesses, c: &crate::gpu::vk::Ctx) {
    use crate::gpu::vk::test_failure::{Call, with_failures};

    for (dedicated, fail_first, fail_retry) in [
        (true, true, false), (true, false, false),
        (false, true, true), (false, true, false), (false, false, false),
    ] {
        let info = vk::ImageCreateInfo::default().image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM).extent(vk::Extent3D { width: 1, height: 1, depth: 1 })
            .mip_levels(1).array_layers(1).samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL).usage(vk::ImageUsageFlags::SAMPLED);
        let image = unsafe { c.device.create_image(&info, None) }.expect("allocation witness image");
        let mut requirements = vk::MemoryDedicatedRequirements::default();
        let mut memory = vk::MemoryRequirements2::default().push_next(&mut requirements);
        unsafe { c.device.get_image_memory_requirements2(&vk::ImageMemoryRequirementsInfo2::default().image(image), &mut memory) };
        let memory = memory.memory_requirements;
        assert!(dedicated || requirements.requires_dedicated_allocation == vk::FALSE);
        let ty = c.memory_type(memory.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap();
        let mut placer = Placer::default();
        let mut device = CtxDevice(c);
        // Vulkan permits requesting an image's dedicated memory even if the
        // driver did not mandate it. Use its real requirements and type bits.
        let request = Req { size: memory.size, alignment: memory.alignment, requires_dedicated: dedicated,
            prefers_dedicated: requirements.prefers_dedicated_allocation != vk::FALSE };
        let block = Policy::new(device.max_allocations(), device.heap_size(ty)).block;
        let first = if dedicated { memory.size } else { block };
        assert!(dedicated || memory.size < block);
        let mut failures = Vec::new();
        if fail_first { failures.push(Call::ImageMemory { bytes: first, dedicated }); }
        if fail_retry { failures.push(Call::ImageMemory { bytes: memory.size, dedicated: false }); }
        let diag = WithImageWhatIf::<NoDiag>::default();
        diag.what_if(w::Visits::staging_fixture);
        let placed = with_failures(&failures, || placer.place_with(&mut device, image, ty, request, &diag));
        let rule = if dedicated { wi::DEDICATED_ALLOCATION } else { wi::ALLOCATE_BLOCK };
        wi::assert_attempt(&diag, rule, !fail_first, Some(first), fail_first.then_some(name::IMAGE_CREATE));
        if !dedicated && fail_first {
            wi::assert_attempt(&diag, wi::TRY_MINIMUM_BLOCK, !fail_retry, Some(memory.size), fail_retry.then_some(name::IMAGE_CREATE));
        }
        match &placed {
            Ok(placed) => {
                assert_eq!(placed.offset, 0);
                assert_eq!(placer.allocations(), 1);
                if !dedicated {
                    let expected = if fail_first { memory.size } else { block };
                    assert_eq!(placer.blocks[&ty][0].size, expected);
                }
                unsafe { c.device.bind_image_memory(image, placed.memory, placed.offset) }.expect("valid witness image binding");
            }
            Err(Refusal::DeviceFull(why)) => {
                assert!((dedicated && fail_first) || fail_retry, "{why}");
                assert!(why.ends_with(&vk::Result::ERROR_OUT_OF_HOST_MEMORY.to_string()), "{why}");
                assert_eq!(placer.allocations(), 0);
                assert!(placer.placed(image).is_none());
            }
            Err(other) => panic!("unexpected placement refusal: {other}"),
        }
        unsafe { crate::gpu::native_frame::bindless::destroy_owned_image(&c.device, image) };
        assert_eq!(placer.release(&mut device, image), placed.is_ok());
        placer.free_idle(&mut device);
        assert!(placer.is_empty());
        witness.producer(&diag);
    }
}
