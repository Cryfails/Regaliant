//! The one check of every sparse bind against the Vulkan valid-usage rules and the image's own Vulkan facts (piece fixm5bind). It runs once per bind when
//! the binder queues it (`bind::Binder::apply_with`), never per frame; a bind that breaks a rule is a named refusal and its image takes the dense route
//! (`dense::FALLBACKS`), so the content of a bind never reaches `vkQueueBindSparse` unchecked and never makes the submit spine fatal.
//!
//! Sources, quoted from the Vulkan specification (Sparse Resources; `VkSparseImageMemoryBind`, `VkSparseMemoryBind`, `VkBindSparseInfo` valid usage):
//! - `VkSparseImageMemoryBind`: "subresource must be a valid image subresource for image"; "offset.x must be a multiple of the sparse image block width
//!   (VkSparseImageFormatProperties::imageGranularity.width) of the image" (likewise y with the height and z with the depth); "extent.width must either
//!   be a multiple of the sparse image block width of the image, or else (extent.width + offset.x) must equal the width of the image subresource"
//!   (likewise height and depth). A level's size is the image's extent at that level: "max(1, floor(width / 2^level))" (Image Mip Level Sizing), and
//!   `imageGranularity` is "in texels or compressed texel blocks" (a block-compressed element is 4x4 texels). [`check_block`]; `prt_bind_outside_subresource`
//!   (a subresource the image has not, a level in the mip tail, a region past the level's edge, an aspect no requirements entry names) and
//!   `prt_bind_granularity` (an offset or extent off the block grid).
//! - Memory of both kinds of bind: "memory and memoryOffset must match the memory requirements of the resource" (`VkMemoryRequirements::memoryTypeBits`
//!   holds the memory's type, `memoryOffset` is a multiple of `alignment`), "memoryOffset must be less than the size of memory", "size must be less than
//!   or equal to the size of memory minus memoryOffset". [`check_memory`]; `prt_bind_memory_type`, `prt_bind_memory_range`.
//! - `VkSparseMemoryBind` (the opaque ranges: mip tails and the metadata region): "resourceOffset must be less than the size of the resource", "size
//!   must be less than or equal to the size of the resource minus resourceOffset", "size must be greater than 0"; the tail is at "imageMipTailOffset +
//!   layer * imageMipTailStride" or, with `VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT`, one region at `imageMipTailOffset`, of `imageMipTailSize` bytes;
//!   "the application must use the VK_SPARSE_MEMORY_BIND_METADATA_BIT in the VkSparseMemoryBind::flags field when binding memory" for the metadata
//!   aspect. [`check_opaque`]; `prt_bind_tail_range`.
//! - Aliasing: "If the sparseResidencyAliased feature is not enabled, and if any other resources are bound to ranges of memory, the range of memory
//!   being bound must not overlap with those bound ranges". The engine never enables `sparseResidencyAliased` (`offer::SparseEnable` has no such
//!   member), so [`Bound`] holds every memory range bound now and a new range that meets one is `prt_bind_alias`.
//! - `sparseAddressSpaceSize`: "the total amount of address space available, in bytes, for sparse memory resources. This is an upper bound on the
//!   sum of the sizes of all sparse resources, regardless of whether any memory is bound to them." [`check_space`]; `prt_bind_memory_range`.
//! - `VkBindSparseInfo` with `VkTimelineSemaphoreSubmitInfo`: the value counts equal the semaphore counts; a signal value is greater than the
//!   semaphore's current value; no wait or signal value differs from the current value by more than `maxTimelineSemaphoreValueDifference`.
//!   [`check_timeline`], run by the device backend before `vkQueueBindSparse`; the spine orders its own values, so a failure is the spine's
//!   `prt_bind_timeline` stop, not a bind's content.
//! - The queue: "queues in this queue family support sparse memory management operations" (`VK_QUEUE_SPARSE_BINDING_BIT`): the bind queue is only
//!   ever one of a family with the bit (`offer::pick_queue_family`, `Ctx::with_sparse_queue`), and none is a named stop.
//!
//! Every fact is the image's or the device's own report, recorded when the image is made ([`VkFacts`], `bind::ImageGeom`); no card, vendor, save,
//! address or command key. Per-bind cost: about 15 integer compares and one chunk lookup when queued; one `BTreeMap` search per bound range on a
//! change set (the page-owner lookup). Nothing runs without binds.

use super::bind::ImageGeom;
use super::units::{self, LevelGeom};
use super::FormatSparse;
use crate::gpu::native_frame::images::name;
use crate::gpu::native_frame::submit::binds::{BlockBind, ChunkRef, ImageBindOp, OpaqueBind};
use std::collections::BTreeMap;

/// The image's own Vulkan facts, recorded when it is made (`attempt::sparse_try`): its create info, its `VkMemoryRequirements`, and what the device
/// reports that every bind of it depends on. The requirements entries (`imageGranularity`, flags, mip tail) are `ImageGeom::fs` and `ImageGeom::extra`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VkFacts {
    /// `VkImageCreateInfo::extent` (width, height, depth).
    pub extent: [u32; 3],
    /// `VkImageCreateInfo::flags` raw bits.
    pub flags: u32,
    /// `VkMemoryRequirements::size`: the size of the resource an opaque bind's `resourceOffset` lies in.
    pub size: u64,
    /// `VkMemoryRequirements::memoryTypeBits`.
    pub memory_type_bits: u32,
    /// `VkPhysicalDeviceLimits::sparseAddressSpaceSize`.
    pub address_space: u64,
    /// `sparseResidencyAliased` is enabled on the device (never today: `offer::SparseEnable`).
    pub aliased: bool,
}

impl VkFacts {
    /// The facts of an image whose levels are `levels` (a test's guest layout): its extent is level 0's, every limit wide. Tests only.
    #[cfg(test)]
    pub fn for_levels(levels: &[LevelGeom]) -> VkFacts {
        let l0 = levels.first().copied().unwrap_or(LevelGeom { texel_w: 1, texel_h: 1, width: 1, height: 1, depth: 1 });
        VkFacts { extent: [l0.texel_w, l0.texel_h, l0.depth.max(1)], flags: 0, size: 1 << 48, memory_type_bits: !0, address_space: u64::MAX, aliased: false }
    }
}

/// What the page pool knows of one of its device-memory chunks: its size and its memory type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkFacts {
    pub size: u64,
    pub memory_type: u32,
}

/// The size of level `level` of an image of `extent`: "max(1, floor(width / 2^level))" in each dimension (Vulkan, Image Mip Level Sizing).
pub fn level_extent(extent: [u32; 3], level: u32) -> [u32; 3] {
    extent.map(|e| e.checked_shr(level).unwrap_or(0).max(1))
}

/// The levels of an image of `extent` with `mip_levels` levels as a bind sees them: texels from the image's own extent, elements in texels or 4x4
/// compressed blocks (`imageGranularity` counts in these). This, not the guest layout, sizes every bind (piece fixm5bind rule 2).
pub fn levels_of_image(extent: [u32; 3], mip_levels: u32, compressed: bool) -> Vec<LevelGeom> {
    let tex = if compressed { 4 } else { 1 };
    (0..mip_levels)
        .map(|l| {
            let [w, h, d] = level_extent(extent, l);
            LevelGeom { texel_w: w, texel_h: h, width: w.div_ceil(tex), height: h.div_ceil(tex), depth: d }
        })
        .collect()
}

/// The requirements entry whose `aspectMask` is `aspect`: its format facts and whether its elements are 4x4 texel blocks.
fn entry_of(geom: &ImageGeom, aspect: u32) -> Option<(&FormatSparse, bool)> {
    if aspect == geom.aspect {
        return Some((&geom.fs, geom.compressed));
    }
    geom.extra.stencil.as_ref().filter(|s| s.aspect == aspect).map(|s| (&s.fs, false))
}

/// The memory of a bind of `bytes` at `m`: the chunk is known, its type is one of the image's `memoryTypeBits`, the offset a multiple of the
/// alignment, the range inside the chunk.
pub fn check_memory(geom: &ImageGeom, m: ChunkRef, bytes: u64, chunk: &dyn Fn(u32) -> Option<ChunkFacts>) -> Result<(), &'static str> {
    let c = chunk(m.chunk).ok_or(name::PRT_BIND_MEMORY_RANGE)?;
    if c.memory_type >= 32 || geom.vk.memory_type_bits & (1 << c.memory_type) == 0 {
        return Err(name::PRT_BIND_MEMORY_TYPE);
    }
    if geom.block_bytes == 0 || m.offset % geom.block_bytes != 0 || m.offset >= c.size || bytes > c.size - m.offset {
        return Err(name::PRT_BIND_MEMORY_RANGE);
    }
    Ok(())
}

/// One `VkSparseImageMemoryBind` against the image's subresources, its level's size and its entry's block shape.
pub fn check_block(geom: &ImageGeom, b: &BlockBind, chunk: &dyn Fn(u32) -> Option<ChunkFacts>) -> Result<(), &'static str> {
    let outside = Err(name::PRT_BIND_OUTSIDE_SUBRESOURCE);
    let Some((fs, compressed)) = entry_of(geom, b.aspect) else { return outside };
    if b.layer >= geom.array_layers || b.level >= geom.mip_levels || b.level >= units::tail_first(fs, geom.mip_levels) {
        return outside;
    }
    let lv = level_extent(geom.vk.extent, b.level);
    let tex = if compressed { 4u32 } else { 1 };
    let blk = [fs.granularity[0].saturating_mul(tex), fs.granularity[1].saturating_mul(tex), fs.granularity[2]];
    if blk.contains(&0) {
        return Err(name::PRT_BIND_GRANULARITY);
    }
    let mut blocks = 1u64;
    for d in 0..3 {
        let (o, x, l, k) = (b.offset[d], b.extent[d], lv[d], blk[d]);
        if x == 0 || o >= l || x > l - o {
            return outside;
        }
        if o % k != 0 || (x % k != 0 && o + x != l) {
            return Err(name::PRT_BIND_GRANULARITY);
        }
        blocks *= u64::from(x.div_ceil(k));
    }
    match b.memory {
        Some(m) => check_memory(geom, m, blocks.saturating_mul(geom.block_bytes), chunk),
        None => Ok(()),
    }
}

/// `offset` and `size` are a mip tail of `fs` for one of `layers` layers: one region at `imageMipTailOffset` with SINGLE_MIPTAIL, else at
/// `imageMipTailOffset + layer * imageMipTailStride`; `imageMipTailSize` bytes either way.
fn is_tail(fs: &FormatSparse, layers: u32, offset: u64, size: u64) -> bool {
    if fs.tail_size == 0 || size != fs.tail_size || offset < fs.tail_offset {
        return false;
    }
    let past = offset - fs.tail_offset;
    if fs.single_miptail() || fs.tail_stride == 0 {
        return past == 0;
    }
    past % fs.tail_stride == 0 && past / fs.tail_stride < u64::from(layers)
}

/// One `VkSparseMemoryBind` of the image's opaque memory: inside the resource, exactly one entry's tail (the metadata entry's with the METADATA flag,
/// the colour, depth or stencil entry's without it), memory as [`check_memory`].
pub fn check_opaque(geom: &ImageGeom, o: &OpaqueBind, chunk: &dyn Fn(u32) -> Option<ChunkFacts>) -> Result<(), &'static str> {
    let bad = Err(name::PRT_BIND_TAIL_RANGE);
    if o.size == 0 || o.resource_offset >= geom.vk.size || o.size > geom.vk.size - o.resource_offset {
        return bad;
    }
    let layers = geom.array_layers;
    let tail = if o.metadata {
        geom.extra.meta.as_ref().is_some_and(|m| is_tail(m, layers, o.resource_offset, o.size))
    } else {
        is_tail(&geom.fs, layers, o.resource_offset, o.size) || geom.extra.stencil.as_ref().is_some_and(|s| is_tail(&s.fs, layers, o.resource_offset, o.size))
    };
    if !tail {
        return bad;
    }
    match o.memory {
        Some(m) => check_memory(geom, m, o.size, chunk),
        None => Ok(()),
    }
}

/// Every bind of one image's op.
pub fn check_op(geom: &ImageGeom, op: &ImageBindOp, chunk: &dyn Fn(u32) -> Option<ChunkFacts>) -> Result<(), &'static str> {
    for b in &op.blocks {
        check_block(geom, b, chunk)?;
    }
    for o in &op.opaque {
        check_opaque(geom, o, chunk)?;
    }
    Ok(())
}

/// The sum of the sizes of the sparse images made (`used`, this one included) fits the device's `sparseAddressSpaceSize`.
pub fn check_space(used: u64, address_space: u64) -> Result<(), &'static str> {
    if used > address_space { Err(name::PRT_BIND_MEMORY_RANGE) } else { Ok(()) }
}

/// The values of one `vkQueueBindSparse` batch: `wait_sems` semaphores with `waits` (current value, wait value) and one signal (current value, signal
/// value), each count equal to its values' count; the signal above its current value; no value further than `max_diff` from its semaphore's current one.
pub fn check_timeline(wait_sems: usize, waits: &[(u64, u64)], signal_sems: usize, signals: &[(u64, u64)], max_diff: u64) -> Result<(), &'static str> {
    let bad = Err(name::PRT_BIND_TIMELINE);
    if wait_sems != waits.len() || signal_sems != signals.len() {
        return bad;
    }
    for &(now, v) in waits {
        if now.abs_diff(v) > max_diff {
            return bad;
        }
    }
    for &(now, v) in signals {
        if v <= now || v - now > max_diff {
            return bad;
        }
    }
    Ok(())
}

/// The device-memory ranges bound now (the page owners): chunk and first byte to the end and the image. Updated only on change sets.
#[derive(Default, Debug)]
pub struct Bound {
    ranges: BTreeMap<(u32, u64, u64), u64>,
}

impl Bound {
    /// `[lo, hi)` of `chunk` meets a bound range. The ranges are disjoint (no aliasing), so the one that starts last before `hi` is the only candidate.
    pub fn overlaps(&self, chunk: u32, lo: u64, hi: u64) -> bool {
        self.ranges.range((chunk, 0, 0)..(chunk, hi, 0)).next_back().is_some_and(|(_, &end)| end > lo)
    }
    pub fn insert(&mut self, chunk: u32, lo: u64, hi: u64, image: u64) {
        self.ranges.insert((chunk, lo, image), hi);
    }
    pub fn remove(&mut self, chunk: u32, lo: u64, image: u64) {
        self.ranges.remove(&(chunk, lo, image));
    }
    pub fn len(&self) -> usize {
        self.ranges.len()
    }
}

/// New memory ranges of one change set (`(chunk, lo, hi)`) against the bound ranges and each other: `prt_bind_alias` when one meets another and the
/// device has not enabled `sparseResidencyAliased`.
pub fn check_alias(bound: &Bound, new: &[(u32, u64, u64)], aliased: bool) -> Result<(), &'static str> {
    if aliased {
        return Ok(());
    }
    for (i, &(c, lo, hi)) in new.iter().enumerate() {
        if bound.overlaps(c, lo, hi) || new[..i].iter().any(|&(c2, lo2, hi2)| c2 == c && lo < hi2 && lo2 < hi) {
            return Err(name::PRT_BIND_ALIAS);
        }
    }
    Ok(())
}

/// The image's create info and requirements in one line, said once when it is made: what the log of a batch the driver refuses shows for each image.
pub fn describe(geom: &ImageGeom) -> String {
    let fs = |f: &FormatSparse| {
        format!("granularity {:?} flags {:#x} tail lod {} offset {:#x} size {:#x} stride {:#x}", f.granularity, f.flags.as_raw(), f.first_tail_lod, f.tail_offset, f.tail_size, f.tail_stride)
    };
    let v = &geom.vk;
    let mut s = format!(
        "extent {:?} levels {} layers {} flags {:#x} size {:#x} alignment {:#x} memoryTypeBits {:#x} aspect {:#x} [{}]",
        v.extent, geom.mip_levels, geom.array_layers, v.flags, v.size, geom.block_bytes, v.memory_type_bits, geom.aspect, fs(&geom.fs)
    );
    if let Some(st) = &geom.extra.stencil {
        s.push_str(&format!(" stencil aspect {:#x} [{}]", st.aspect, fs(&st.fs)));
    }
    if let Some(m) = &geom.extra.meta {
        s.push_str(&format!(" metadata [{}]", fs(m)));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::units::{Aspects, PlaneGeom};
    use ash::vk;

    const COLOR: u32 = 1;
    const DEPTH: u32 = 2;
    const STENCIL: u32 = 4;
    const PAGE: u64 = 0x1_0000;
    const CHUNK: u64 = 64 * PAGE;

    /// A made-up device report: a 300x200 image of 5 levels and 3 layers, 128x64 texel blocks of 64 KiB, the tail from level 2, per-layer tails, memory
    /// types 1 and 2 allowed, chunks of 64 pages of type 1 (chunk 0) and type 3 (chunk 1).
    fn geom() -> ImageGeom {
        let extent = [300, 200, 1];
        ImageGeom {
            levels: levels_of_image(extent, 5, false),
            mip_levels: 5,
            array_layers: 3,
            aspect: COLOR,
            fs: FormatSparse { granularity: [128, 64, 1], flags: vk::SparseImageFormatFlags::empty(), first_tail_lod: 2, tail_size: 2 * PAGE, tail_offset: 0x40_0000, tail_stride: 4 * PAGE },
            block_bytes: PAGE,
            memory_type: 1,
            compressed: false,
            block_mode: false,
            extra: Aspects::default(),
            vk: VkFacts { extent, flags: 0, size: 0x50_0000, memory_type_bits: 0b110, address_space: 1 << 40, aliased: false },
        }
    }
    fn chunks(c: u32) -> Option<ChunkFacts> {
        match c {
            0 => Some(ChunkFacts { size: CHUNK, memory_type: 1 }),
            1 => Some(ChunkFacts { size: CHUNK, memory_type: 3 }),
            _ => None,
        }
    }
    fn blk(aspect: u32, level: u32, layer: u32, offset: [u32; 3], extent: [u32; 3], mem: Option<u64>) -> BlockBind {
        BlockBind { aspect, level, layer, offset, extent, memory: mem.map(|o| ChunkRef { chunk: 0, offset: o }) }
    }
    fn op(blocks: Vec<BlockBind>, opaque: Vec<OpaqueBind>) -> ImageBindOp {
        ImageBindOp { image: 9, blocks, opaque, ..Default::default() }
    }

    #[test]
    fn bindcheck_level_size_is_the_images_own_extent_at_that_level() {
        assert_eq!(level_extent([300, 200, 1], 0), [300, 200, 1]);
        assert_eq!(level_extent([300, 200, 1], 1), [150, 100, 1]);
        assert_eq!(level_extent([300, 200, 1], 9), [1, 1, 1], "max(1, ...)");
        assert_eq!(level_extent([300, 200, 1], 40), [1, 1, 1], "a shift past the width is 1, not a panic");
        assert_eq!(level_extent([64, 64, 32], 2), [16, 16, 8]);
        let l = levels_of_image([320, 180, 1], 3, true);
        assert_eq!((l[0].texel_w, l[0].width, l[0].texel_h, l[0].height), (320, 80, 180, 45));
        assert_eq!((l[2].texel_w, l[2].width, l[2].texel_h, l[2].height), (80, 20, 45, 12), "compressed elements round up");
    }

    #[test]
    fn bindcheck_edge_block_and_last_level_before_the_tail_pass_and_off_grid_is_granularity() {
        let g = geom();
        // Level 0 is 300x200: the edge column is 300 - 256 = 44 wide, the edge row 200 - 192 = 8 high.
        assert_eq!(check_block(&g, &blk(COLOR, 0, 0, [256, 192, 0], [44, 8, 1], Some(0)), &chunks), Ok(()));
        assert_eq!(check_block(&g, &blk(COLOR, 0, 2, [128, 64, 0], [128, 64, 1], Some(PAGE)), &chunks), Ok(()));
        // Level 1 (150x100) is the last level before the tail (lod 2): one whole block and the cut edge.
        assert_eq!(check_block(&g, &blk(COLOR, 1, 0, [128, 64, 0], [22, 36, 1], None), &chunks), Ok(()));
        // An offset off the grid, or an extent neither whole blocks nor reaching the edge.
        assert_eq!(check_block(&g, &blk(COLOR, 0, 0, [64, 0, 0], [128, 64, 1], None), &chunks), Err(name::PRT_BIND_GRANULARITY));
        assert_eq!(check_block(&g, &blk(COLOR, 0, 0, [256, 0, 0], [40, 64, 1], None), &chunks), Err(name::PRT_BIND_GRANULARITY));
        // The guest's level size, not the image's: a 48-wide edge where the image's level ends at 44.
        assert_eq!(check_block(&g, &blk(COLOR, 0, 0, [256, 0, 0], [48, 64, 1], None), &chunks), Err(name::PRT_BIND_OUTSIDE_SUBRESOURCE));
    }

    #[test]
    fn bindcheck_a_subresource_the_image_has_not_is_outside_subresource() {
        let g = geom();
        for b in [
            blk(COLOR, 2, 0, [0, 0, 0], [75, 50, 1], None),  // in the mip tail
            blk(COLOR, 5, 0, [0, 0, 0], [1, 1, 1], None),    // past mipLevels
            blk(COLOR, 0, 3, [0, 0, 0], [128, 64, 1], None), // past arrayLayers
            blk(COLOR, 0, 0, [384, 0, 0], [128, 64, 1], None), // past the level's edge
            blk(COLOR, 0, 0, [0, 0, 0], [0, 64, 1], None),   // an empty extent
            blk(DEPTH, 0, 0, [0, 0, 0], [128, 64, 1], None), // an aspect no entry names
        ] {
            assert_eq!(check_block(&g, &b, &chunks), Err(name::PRT_BIND_OUTSIDE_SUBRESOURCE), "{b:?}");
        }
    }

    #[test]
    fn bindcheck_a_stencil_entry_of_its_own_binds_with_its_own_aspect_and_block() {
        let st = PlaneGeom { aspect: STENCIL, fs: FormatSparse { granularity: [256, 256, 1], ..geom().fs }, levels: vec![], block_mode: false };
        let g = ImageGeom { aspect: DEPTH, extra: Aspects { stencil: Some(st), meta: None }, ..geom() };
        assert_eq!(check_block(&g, &blk(STENCIL, 0, 0, [256, 0, 0], [44, 200, 1], Some(0)), &chunks), Ok(()), "the stencil entry's 256 block");
        assert_eq!(check_block(&g, &blk(STENCIL, 0, 0, [128, 0, 0], [128, 64, 1], None), &chunks), Err(name::PRT_BIND_GRANULARITY), "the depth entry's block is not the stencil's");
        assert_eq!(check_block(&g, &blk(DEPTH, 0, 0, [128, 0, 0], [128, 64, 1], None), &chunks), Ok(()));
        assert_eq!(check_block(&g, &blk(DEPTH | STENCIL, 0, 0, [0, 0, 0], [128, 64, 1], None), &chunks), Err(name::PRT_BIND_OUTSIDE_SUBRESOURCE), "aspect equal to an entry's");
    }

    #[test]
    fn bindcheck_memory_type_and_range_and_alignment() {
        let g = geom();
        let at = |chunk, offset| BlockBind { memory: Some(ChunkRef { chunk, offset }), ..blk(COLOR, 0, 0, [0, 0, 0], [128, 64, 1], None) };
        assert_eq!(check_block(&g, &at(0, 63 * PAGE), &chunks), Ok(()), "the last page of the chunk");
        assert_eq!(check_block(&g, &at(1, 0), &chunks), Err(name::PRT_BIND_MEMORY_TYPE), "type 3 is not in memoryTypeBits 0b110");
        assert_eq!(check_block(&g, &at(2, 0), &chunks), Err(name::PRT_BIND_MEMORY_RANGE), "an unknown chunk");
        assert_eq!(check_block(&g, &at(0, 64 * PAGE), &chunks), Err(name::PRT_BIND_MEMORY_RANGE), "past the chunk");
        assert_eq!(check_block(&g, &at(0, PAGE / 2), &chunks), Err(name::PRT_BIND_MEMORY_RANGE), "memoryOffset not a multiple of alignment");
        // Two blocks in one bind need two pages: the last page alone is too little.
        let two = BlockBind { extent: [256, 64, 1], ..at(0, 63 * PAGE) };
        assert_eq!(check_block(&g, &two, &chunks), Err(name::PRT_BIND_MEMORY_RANGE));
    }

    #[test]
    fn bindcheck_mip_tail_per_layer_single_miptail_and_over_size() {
        let g = geom();
        let tail = |offset, size, mem: Option<u64>| OpaqueBind { resource_offset: offset, size, memory: mem.map(|o| ChunkRef { chunk: 0, offset: o }), metadata: false };
        assert_eq!(check_opaque(&g, &tail(0x40_0000, 2 * PAGE, Some(0)), &chunks), Ok(()));
        assert_eq!(check_opaque(&g, &tail(0x40_0000 + 2 * 4 * PAGE, 2 * PAGE, None), &chunks), Ok(()), "layer 2 at offset + 2 x stride");
        assert_eq!(check_opaque(&g, &tail(0x40_0000 + 3 * 4 * PAGE, 2 * PAGE, None), &chunks), Err(name::PRT_BIND_TAIL_RANGE), "layer 3 of 3 layers");
        assert_eq!(check_opaque(&g, &tail(0x40_0000 + PAGE, 2 * PAGE, None), &chunks), Err(name::PRT_BIND_TAIL_RANGE), "not on a stride");
        assert_eq!(check_opaque(&g, &tail(0x40_0000, 3 * PAGE, None), &chunks), Err(name::PRT_BIND_TAIL_RANGE), "not imageMipTailSize");
        assert_eq!(check_opaque(&g, &tail(0x40_0000, 0, None), &chunks), Err(name::PRT_BIND_TAIL_RANGE), "size 0");
        // An over-size tail: the device's tail ends past VkMemoryRequirements::size.
        let over = ImageGeom { vk: VkFacts { size: 0x40_0000 + PAGE, ..geom().vk }, ..geom() };
        assert_eq!(check_opaque(&over, &tail(0x40_0000, 2 * PAGE, None), &chunks), Err(name::PRT_BIND_TAIL_RANGE));
        // SINGLE_MIPTAIL: one region at the offset; another layer's place is no tail.
        let single = ImageGeom { fs: FormatSparse { flags: vk::SparseImageFormatFlags::SINGLE_MIPTAIL, ..geom().fs }, ..geom() };
        assert_eq!(check_opaque(&single, &tail(0x40_0000, 2 * PAGE, None), &chunks), Ok(()));
        assert_eq!(check_opaque(&single, &tail(0x40_0000 + 4 * PAGE, 2 * PAGE, None), &chunks), Err(name::PRT_BIND_TAIL_RANGE));
        // The tail's memory: a type the image does not allow.
        let wrong = OpaqueBind { memory: Some(ChunkRef { chunk: 1, offset: 0 }), ..tail(0x40_0000, 2 * PAGE, None) };
        assert_eq!(check_opaque(&g, &wrong, &chunks), Err(name::PRT_BIND_MEMORY_TYPE));
    }

    #[test]
    fn bindcheck_metadata_needs_the_metadata_flag_and_its_own_entry() {
        let meta = FormatSparse { granularity: [1, 1, 1], flags: vk::SparseImageFormatFlags::SINGLE_MIPTAIL, first_tail_lod: 0, tail_size: PAGE, tail_offset: 0x48_0000, tail_stride: 0 };
        let g = ImageGeom { extra: Aspects { stencil: None, meta: Some(meta) }, ..geom() };
        let m = |offset, metadata| OpaqueBind { resource_offset: offset, size: PAGE, memory: Some(ChunkRef { chunk: 0, offset: 0 }), metadata };
        assert_eq!(check_opaque(&g, &m(0x48_0000, true), &chunks), Ok(()));
        assert_eq!(check_opaque(&g, &m(0x48_0000, false), &chunks), Err(name::PRT_BIND_TAIL_RANGE), "the metadata region without METADATA");
        assert_eq!(check_opaque(&geom(), &m(0x48_0000, true), &chunks), Err(name::PRT_BIND_TAIL_RANGE), "no metadata entry");
        let colour_tail = OpaqueBind { resource_offset: 0x40_0000, size: 2 * PAGE, memory: None, metadata: true };
        assert_eq!(check_opaque(&g, &colour_tail, &chunks), Err(name::PRT_BIND_TAIL_RANGE), "METADATA on a colour tail");
    }

    #[test]
    fn bindcheck_overlap_is_alias_without_the_aliased_feature_and_passes_with_it() {
        let mut b = Bound::default();
        b.insert(0, 0, 4 * PAGE, 7);
        b.insert(0, 8 * PAGE, 9 * PAGE, 8);
        assert_eq!(check_alias(&b, &[(0, 4 * PAGE, 8 * PAGE)], false), Ok(()), "the gap between two ranges");
        assert_eq!(check_alias(&b, &[(1, 0, 4 * PAGE)], false), Ok(()), "another chunk");
        assert_eq!(check_alias(&b, &[(0, 3 * PAGE, 5 * PAGE)], false), Err(name::PRT_BIND_ALIAS));
        assert_eq!(check_alias(&b, &[(0, 7 * PAGE, 10 * PAGE)], false), Err(name::PRT_BIND_ALIAS), "a range that covers a bound one");
        assert_eq!(check_alias(&b, &[(0, 5 * PAGE, 6 * PAGE), (0, 5 * PAGE, 7 * PAGE)], false), Err(name::PRT_BIND_ALIAS), "two new ranges of one change set");
        assert_eq!(check_alias(&b, &[(0, 3 * PAGE, 5 * PAGE)], true), Ok(()), "sparseResidencyAliased enabled");
        b.remove(0, 0, 7);
        assert_eq!((check_alias(&b, &[(0, 3 * PAGE, 5 * PAGE)], false), b.len()), (Ok(()), 1));
    }

    #[test]
    fn bindcheck_address_space_and_timeline_values() {
        assert_eq!(check_space(1 << 30, 1 << 30), Ok(()));
        assert_eq!(check_space((1 << 30) + 1, 1 << 30), Err(name::PRT_BIND_MEMORY_RANGE));
        assert_eq!(check_timeline(2, &[(5, 7), (0, 3)], 1, &[(4, 5)], 100), Ok(()));
        assert_eq!(check_timeline(2, &[(5, 7)], 1, &[(4, 5)], 100), Err(name::PRT_BIND_TIMELINE), "counts differ");
        assert_eq!(check_timeline(0, &[], 1, &[(5, 5)], 100), Err(name::PRT_BIND_TIMELINE), "signal not above current");
        assert_eq!(check_timeline(0, &[], 1, &[(5, 106)], 100), Err(name::PRT_BIND_TIMELINE), "signal past maxTimelineSemaphoreValueDifference");
        assert_eq!(check_timeline(1, &[(0, 101)], 1, &[(0, 1)], 100), Err(name::PRT_BIND_TIMELINE), "wait past the difference");
    }

    #[test]
    fn bindcheck_a_whole_op_passes_or_names_its_first_bad_bind() {
        let g = geom();
        let good = op(vec![blk(COLOR, 0, 0, [0, 0, 0], [128, 64, 1], Some(0)), blk(COLOR, 0, 0, [256, 192, 0], [44, 8, 1], Some(PAGE))], vec![OpaqueBind { resource_offset: 0x40_0000, size: 2 * PAGE, memory: Some(ChunkRef { chunk: 0, offset: 2 * PAGE }), metadata: false }]);
        assert_eq!(check_op(&g, &good, &chunks), Ok(()));
        let mut bad = good.clone();
        bad.opaque[0].size = PAGE;
        assert_eq!(check_op(&g, &bad, &chunks), Err(name::PRT_BIND_TAIL_RANGE));
        assert!(describe(&g).contains("extent [300, 200, 1] levels 5 layers 3"));
    }
}
