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
//! Cost: per image made, one free-list search (one pass over the free ranges of the blocks of its memory type) and one
//! `vkGetImageMemoryRequirements2`; per block, one `vkAllocateMemory` (at most 256 MiB each); per draw or dispatch, nothing.

use super::*;
use ash::vk::Handle;

/// The most a block holds, bytes ("about 256 MiB"): the block is smaller where the heap is (`Policy`).
pub(super) const BLOCK_CAP: u64 = 256 << 20;
/// The images' share of the device's allocation count, as a divisor: the rest is left to the buffers, rings and mirrors that
/// draw on the same device-wide `maxMemoryAllocationCount`.
const SHARE_DIV: u32 = 2;
/// A prefers-dedicated image takes its own allocation from this fraction of a block up (below it, the hint is not worth an
/// allocation of the count: the image goes into a block).
const LARGE_DIV: u64 = 8;

/// What the device report says that decides the placement of images of one memory type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Policy {
    /// Bytes of one block: the smaller of `BLOCK_CAP` and a quarter of the heap, and not less than the heap divided by the
    /// image budget (so a device with a small `maxMemoryAllocationCount` still reaches all its heap).
    pub block: u64,
    /// The most allocations (blocks and dedicated ones together) the images hold at once.
    pub budget: u32,
}

impl Policy {
    pub(super) fn new(max_allocations: u32, heap_size: u64) -> Policy {
        let budget = (max_allocations / SHARE_DIV).max(1);
        let base = BLOCK_CAP.min(heap_size / 4);
        let reach = heap_size.div_ceil(budget as u64);
        Policy { block: base.max(reach).max(1), budget }
    }

    /// An image of `size` bytes goes into a block unless it must (or, large, prefers to) have its own memory or does not fit a block.
    fn dedicated(&self, size: u64, requires: bool, prefers: bool) -> bool {
        requires || size > self.block || (prefers && size >= self.block / LARGE_DIV)
    }
}

/// An image's memory requirements and dedicated need, as the device reported them.
#[derive(Clone, Copy, Debug)]
pub(super) struct Req {
    pub size: u64,
    pub alignment: u64,
    /// `VkMemoryDedicatedRequirements`: the image must have its own allocation / would do better with one.
    pub requires_dedicated: bool,
    pub prefers_dedicated: bool,
}

/// What the placer needs of the device: its allocation count limit, a heap's size, and allocating and freeing memory.
pub(super) trait Device {
    fn max_allocations(&self) -> u32;
    fn heap_size(&self, ty: u32) -> u64;
    /// One `vkAllocateMemory` of `size` bytes in type `ty`, with a `VkMemoryDedicatedAllocateInfo` naming `dedicated` if given.
    fn allocate(&mut self, ty: u32, size: u64, dedicated: Option<vk::Image>) -> Result<vk::DeviceMemory, String>;
    fn free(&mut self, memory: vk::DeviceMemory);
}

/// Why no memory was given: both are the named stop `image_create_failed`.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Refusal {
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
pub(super) struct Placed {
    pub memory: vk::DeviceMemory,
    pub offset: u64,
}

struct Block {
    memory: vk::DeviceMemory,
    size: u64,
    /// Free ranges: offset -> length, never touching (a returned range is joined to its neighbours).
    free: BTreeMap<u64, u64>,
    free_total: u64,
}

impl Block {
    fn new(memory: vk::DeviceMemory, size: u64) -> Block {
        Block { memory, size, free: BTreeMap::from([(0, size)]), free_total: size }
    }

    /// The first free range that holds `size` bytes at a multiple of `align`, carved out; its offset.
    fn carve(&mut self, size: u64, align: u64) -> Option<u64> {
        if self.free_total < size {
            return None;
        }
        let align = align.max(1);
        let (off, len, at) = self.free.iter().find_map(|(&off, &len)| {
            let at = off.checked_next_multiple_of(align)?;
            (at.checked_add(size)? <= off + len).then_some((off, len, at))
        })?;
        self.free.remove(&off);
        if at > off {
            self.free.insert(off, at - off);
        }
        let end = at + size;
        if end < off + len {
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
    /// A range of block `block` of type `ty`.
    Range { ty: u32, block: usize, offset: u64, size: u64 },
    /// An allocation of its own.
    Dedicated(vk::DeviceMemory),
}

/// The device memory of the store's images.
#[derive(Default)]
pub(super) struct Placer {
    blocks: HashMap<u32, Vec<Block>>,
    owned: HashMap<u64, Owned>,
    /// Allocations alive now (blocks and dedicated ones).
    count: u32,
}

impl Placer {
    /// Memory for `image` (raw handle `image`) in type `ty`: a range of a block of the type, or an allocation of its own.
    pub(super) fn place(&mut self, dev: &mut dyn Device, image: vk::Image, ty: u32, req: Req) -> Result<Placed, Refusal> {
        let pol = Policy::new(dev.max_allocations(), dev.heap_size(ty));
        if pol.dedicated(req.size, req.requires_dedicated, req.prefers_dedicated) {
            if self.count >= pol.budget {
                return Err(Refusal::CountSpent);
            }
            let memory = dev.allocate(ty, req.size, Some(image)).map_err(Refusal::DeviceFull)?;
            self.count += 1;
            self.owned.insert(image.as_raw(), Owned::Dedicated(memory));
            return Ok(Placed { memory, offset: 0 });
        }
        let blocks = self.blocks.entry(ty).or_default();
        for (i, b) in blocks.iter_mut().enumerate() {
            if let Some(offset) = b.carve(req.size, req.alignment) {
                self.owned.insert(image.as_raw(), Owned::Range { ty, block: i, offset, size: req.size });
                return Ok(Placed { memory: b.memory, offset });
            }
        }
        if self.count >= pol.budget {
            return Err(Refusal::CountSpent);
        }
        // A new block; where the device cannot give a whole block, one of this image's size (the least that holds it).
        let (memory, size) = match dev.allocate(ty, pol.block, None) {
            Ok(m) => (m, pol.block),
            Err(_) if req.size < pol.block => (dev.allocate(ty, req.size, None).map_err(Refusal::DeviceFull)?, req.size),
            Err(e) => return Err(Refusal::DeviceFull(e)),
        };
        self.count += 1;
        let mut b = Block::new(memory, size);
        let offset = b.carve(req.size, req.alignment).expect("a new block holds an image no larger than itself at offset 0");
        blocks.push(b);
        self.owned.insert(image.as_raw(), Owned::Range { ty, block: blocks.len() - 1, offset, size: req.size });
        Ok(Placed { memory, offset })
    }

    /// Returns `image`'s memory (call after `vkDestroyImage`): a range goes back to its block's free list, a dedicated
    /// allocation is freed. False when the placer did not place the image.
    pub(super) fn release(&mut self, dev: &mut dyn Device, image: vk::Image) -> bool {
        match self.owned.remove(&image.as_raw()) {
            Some(Owned::Range { ty, block, offset, size }) => {
                self.blocks.get_mut(&ty).expect("a placed range's type has blocks")[block].give_back(offset, size);
                true
            }
            Some(Owned::Dedicated(m)) => {
                dev.free(m);
                self.count -= 1;
                true
            }
            None => false,
        }
    }

    /// Frees every block and dedicated allocation still held (the images are destroyed first).
    pub(super) fn free_all(&mut self, dev: &mut dyn Device) {
        for (_, o) in self.owned.drain() {
            if let Owned::Dedicated(m) = o {
                dev.free(m);
            }
        }
        for (_, bs) in self.blocks.drain() {
            for b in bs {
                dev.free(b.memory);
            }
        }
        self.count = 0;
    }

    /// Whether the placer holds nothing.
    pub(super) fn is_empty(&self) -> bool {
        self.owned.is_empty() && self.blocks.is_empty()
    }

    /// Allocations alive now.
    #[cfg(test)]
    pub(super) fn allocations(&self) -> u32 {
        self.count
    }

    /// Makes memory for `image` as the device asks (`VkMemoryDedicatedRequirements` of `vkGetImageMemoryRequirements2`),
    /// device-local, and binds it. The memory handle is the block's or the dedicated allocation's.
    pub(super) fn bind(&mut self, c: &crate::gpu::vk::Ctx, image: vk::Image) -> Result<vk::DeviceMemory, String> {
        let mut ded = vk::MemoryDedicatedRequirements::default();
        let mut req2 = vk::MemoryRequirements2::default().push_next(&mut ded);
        unsafe { c.device.get_image_memory_requirements2(&vk::ImageMemoryRequirementsInfo2::default().image(image), &mut req2) };
        let r = req2.memory_requirements;
        let (requires, prefers) = (ded.requires_dedicated_allocation != 0, ded.prefers_dedicated_allocation != 0);
        let ty = c.memory_type(r.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no suitable memory type")?;
        let req = Req { size: r.size, alignment: r.alignment, requires_dedicated: requires, prefers_dedicated: prefers };
        let mut dev = CtxDevice(c);
        let placed = self.place(&mut dev, image, ty, req).map_err(|e| format!("image memory ({} bytes): {e}", r.size))?;
        if let Err(e) = unsafe { c.device.bind_image_memory(image, placed.memory, placed.offset) } {
            self.release(&mut dev, image);
            return Err(format!("bind image memory: {e}"));
        }
        Ok(placed.memory)
    }

    /// [`Placer::release`] on the real device.
    pub(super) fn release_on(&mut self, c: &crate::gpu::vk::Ctx, image: vk::Image) -> bool {
        self.release(&mut CtxDevice(c), image)
    }

    /// [`Placer::free_all`] on the real device.
    pub(super) fn free_all_on(&mut self, c: &crate::gpu::vk::Ctx) {
        self.free_all(&mut CtxDevice(c));
    }
}

/// The real device: the context's limits and heaps, allocations through its gate (`Ctx::refuse_alloc`, `note_alloc_fail`).
struct CtxDevice<'a>(&'a crate::gpu::vk::Ctx);

impl Device for CtxDevice<'_> {
    fn max_allocations(&self) -> u32 {
        self.0.limits.max_memory_allocation_count
    }

    fn heap_size(&self, ty: u32) -> u64 {
        let p = &self.0.mem_props;
        p.memory_heaps[p.memory_types[ty as usize].heap_index as usize].size
    }

    fn allocate(&mut self, ty: u32, size: u64, dedicated: Option<vk::Image>) -> Result<vk::DeviceMemory, String> {
        let c = self.0;
        if c.refuse_alloc(ty, size) {
            return Err(format!("vkAllocateMemory({size}): {} (refused: video memory ran out recently, or DS_SIM_VRAM_MIB)", crate::gpu::vk::SIM_OOM));
        }
        let mut di = vk::MemoryDedicatedAllocateInfo::default();
        let mut ai = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty);
        if let Some(image) = dedicated {
            di = di.image(image);
            ai = ai.push_next(&mut di);
        }
        let t0 = std::time::Instant::now();
        let r = unsafe { c.device.allocate_memory(&ai, None) }.map_err(|e| {
            c.note_alloc_fail(ty, size);
            format!("vkAllocateMemory({size}): {e}")
        });
        crate::gpu::vk::note_alloc("image memory", size, t0);
        r
    }

    fn free(&mut self, memory: vk::DeviceMemory) {
        unsafe { self.0.device.free_memory(memory, None) };
    }
}

#[cfg(test)]
#[path = "tests/memplace.rs"]
mod tests;
