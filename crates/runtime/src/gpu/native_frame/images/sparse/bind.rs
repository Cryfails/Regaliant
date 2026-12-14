//! The sparse binder (piece prtb3bind): turns an image's residency (which units hold memory) into sparse binds of pages from the page pool, and hands
//! them to the submit spine, which orders them against queue work by semaphores (`submit::binds`).
//!
//! Sources, quoted from the Vulkan specification (Sparse Resources, `VkSparseImageMemoryBind`, `VkSparseMemoryBind`, `vkQueueBindSparse`):
//! - `VkSparseImageMemoryBind`: "offset.x must be a multiple of the sparse image block width" (likewise y and z), and "extent.width must either be a
//!   multiple of the sparse image block" width or reach the subresource's edge. Each bind here is exactly one sparse image block, or the edge block cut
//!   at the level's size, so the rule holds for every level, format and block shape the device reports (`FormatSparse::granularity`).
//! - "memory and memoryOffset must match the memory requirements": each block's memory offset is a multiple of `VkMemoryRequirements::alignment`, which
//!   is the sparse block's size in bytes (`ImageGeom::block_bytes`). A whole-level unit is one run of pages cut into one bind per block, so no bind
//!   depends on how an implementation lays several blocks of one bind out in memory.
//! - Mip tail: "Binding the mip tail for any aspect must only be performed using VkSparseImageOpaqueMemoryBindInfo"; with SINGLE_MIPTAIL "it can be
//!   bound with a single VkSparseMemoryBind structure" with `resourceOffset = imageMipTailOffset`, `size = imageMipTailSize`; without it each array layer's
//!   tail is at `imageMipTailOffset + layer * imageMipTailStride` (`FormatSparse::tail_offset_of`), and "this size is guaranteed to be an integer multiple
//!   of the sparse block size in bytes".
//! - "If memory is VK_NULL_HANDLE, the sparse image blocks are unbound" (the range for an opaque bind): an unbind is a bind with no memory.
//!
//! - 3D images (piece prtb8vol): `imageGranularity.depth` is the block's depth, so a whole-level unit of a volume is cut into one bind per block over x, y and every z
//!   (`VkSparseImageMemoryBind::offset.z` a multiple of the block depth, `extent.depth` the block's or reaching the last slice), and a block unit of it is one block at its z block.
//!
//! One `apply` is one change set of one image; every change set of a game submission joins one `vkQueueBindSparse` batch in the spine.
//!
//! Aspects (Vulkan, `vkGetImageSparseMemoryRequirements`: one entry per aspect the implementation separates): the first entry's parts bind with that entry's
//! `aspectMask` (`ImageGeom::aspect`: colour, depth, or depth and stencil together under one shared entry); a stencil entry of its own binds its blocks with
//! its own `aspectMask` and its tail as its own opaque range (`Part::Stencil`, `Part::StencilTail`); the metadata aspect's tail is an opaque range with
//! `VK_SPARSE_MEMORY_BIND_METADATA_BIT` (`Part::Meta`): "All metadata must be bound prior to device use of the sparse image", so the creation's change set
//! binds it with the rest and only the image's release unbinds it.
//!
//! Every bind is checked when it is queued against the Vulkan rules and the image's own facts (`bindcheck`, piece fixm5bind): a bind that breaks one is
//! a named refusal before it reaches the spine, and the image takes the dense route. The regions are sized from the image's own levels
//! (`bindcheck::levels_of_image`: `max(1, extent >> level)`), not from the guest layout; a guest unit outside them is `prt_bind_granularity`.
//!
//! Per-frame cost: none unless the game maps or unmaps inside a sparse image's span. A change set costs one walk of its units, one pool allocation per
//! unit that becomes resident, about 15 integer compares per bind and one search of the bound memory ranges per changed part (`bindcheck`), and one
//! `vkQueueBindSparse` for the whole gap. No CPU wait, no readback.

use ash::vk::{self, Handle};
use std::collections::BTreeMap;

use super::bindcheck::{self, Bound, VkFacts};
use super::pool::Pools;
use super::units::{self, LevelGeom, Place};
use super::{BindList, FormatSparse, PageRef, Part, Residency, SparseBinds, Tail, Unit};
use crate::gpu::native_frame::images::name;
use crate::gpu::native_frame::submit::Spine;
use crate::gpu::native_frame::submit::binds::{BlockBind, ChunkRef, ImageBindOp, OpaqueBind};
use std::sync::Arc;

/// What the binder needs of one sparse image: its levels, the one aspect, what the device says of its blocks and tail, the size of a block in bytes, and
/// the memory type its pages come from. Filled when the image is made (`NativeImages::sparse_try`) from the layout and the device's answers. The place of a
/// unit is `units::place_of` (the one geometry rule of the mechanism: prtb2make's), not a second one here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageGeom {
    /// The size of each level, derived from the image's own extent (`bindcheck::levels_of_image`), never the guest layout.
    pub levels: Vec<LevelGeom>,
    pub mip_levels: u32,
    pub array_layers: u32,
    /// `VkImageAspectFlags` raw bits of the image's one aspect.
    pub aspect: u32,
    pub fs: FormatSparse,
    /// `VkMemoryRequirements::alignment` of the image: the size of a sparse block in bytes, and the alignment of every bind's memory offset.
    pub block_bytes: u64,
    /// The memory type of the pool the pages come from (`pool::pick_memory_type` over the image's `memoryTypeBits`).
    pub memory_type: u32,
    /// The layout's elements are 4x4 texel blocks (a block-compressed format).
    pub compressed: bool,
    /// The layout's 64 KiB tiles are the device's blocks (`units::block_mode`): a block unit exists.
    pub block_mode: bool,
    /// The image's other requirements entries: the stencil aspect's own entry and the metadata aspect's tail (`units::Aspects`; both None for the image of one entry).
    pub extra: units::Aspects,
    /// The image's own Vulkan facts (create info, `VkMemoryRequirements`, the device's limits) every bind is checked against (`bindcheck`).
    pub vk: VkFacts,
}

/// One bind region of a unit: the texel offset and extent of a sparse block (the edge block is cut at the level's size).
type Region = ([u32; 3], [u32; 3]);

/// What a part binds: its blocks (a unit) or its opaque range (a tail), and the bytes of memory it needs.
#[derive(Debug, PartialEq, Eq)]
enum Shape {
    Blocks { level: u32, layer: u32, regions: Vec<Region> },
    Opaque { offset: u64, size: u64 },
}

impl Shape {
    fn bytes(&self, block_bytes: u64) -> u64 {
        match self {
            Shape::Blocks { regions, .. } => regions.len() as u64 * block_bytes,
            Shape::Opaque { size, .. } => *size,
        }
    }
}

impl ImageGeom {
    /// The regions or range a part binds, from `units::place_of`. A whole-level unit is cut into one region per sparse block (each at a multiple of the
    /// block's size in texels, the edge block cut at the level's size), so no bind depends on how an implementation lays several blocks of one bind out
    /// in memory. Err `prt_bind_granularity`: the part is not one the image's blocks can express (a level in the mip tail, a layer or block outside the
    /// image, a tail that is not a whole number of blocks, a block shape of zero).
    fn shape(&self, part: Part) -> Result<Shape, &'static str> {
        let bad = Err(name::PRT_BIND_GRANULARITY);
        if self.block_bytes == 0 {
            return bad;
        }
        // Each aspect retains the texel dimensions reported by its own entry.
        let fs = match part {
            Part::Unit(_) | Part::Tail(_) => &self.fs,
            Part::Stencil(_) | Part::StencilTail(_) => match &self.extra.stencil {
                Some(s) => &s.fs,
                None => return bad,
            },
            Part::Meta(_) => match &self.extra.meta {
                Some(m) => m,
                None => return bad,
            },
        };
        let g = fs.granularity;
        if g.contains(&0) {
            return bad;
        }
        let Some(place) = units::place_of_in(part, &self.fs, &self.levels, self.block_bytes, self.compressed, self.block_mode, &self.extra) else { return bad };
        match (part, place) {
            (Part::Unit(Unit { layer, level, .. }) | Part::Stencil(Unit { layer, level, .. }), Place::Blocks { offset, extent, .. }) => {
                if layer >= self.array_layers || level >= self.mip_levels || level >= fs.first_tail_lod {
                    return bad;
                }
                let [bw, bh, bd] = g;
                let mut regions = Vec::new();
                // z, then y, then x: for a 2D image (`extent[2]` 1, `imageGranularity.depth` 1) one z step, the order it always had.
                let mut z = 0;
                while z < extent[2] {
                    let mut y = 0;
                    while y < extent[1] {
                        let mut x = 0;
                        while x < extent[0] {
                            regions.push(([offset[0] + x, offset[1] + y, offset[2] + z], [bw.min(extent[0] - x), bh.min(extent[1] - y), bd.min(extent[2] - z)]));
                            x += bw;
                        }
                        y += bh;
                    }
                    z += bd;
                }
                Ok(Shape::Blocks { level, layer, regions })
            }
            (Part::Tail(Tail { layer }) | Part::StencilTail(Tail { layer }) | Part::Meta(Tail { layer }), Place::Opaque { resource_offset, bytes } | Place::Meta { resource_offset, bytes }) => {
                // With SINGLE_MIPTAIL there is one tail (layer 0); without it every layer has its own.
                if (fs.single_miptail() && layer != 0) || layer >= self.array_layers {
                    return bad;
                }
                if bytes == 0 || bytes % self.block_bytes != 0 {
                    return bad;
                }
                Ok(Shape::Opaque { offset: resource_offset, size: bytes })
            }
            _ => bad,
        }
    }

    /// The `aspectMask` the blocks of `part` are bound with: its entry's own.
    fn aspect_of(&self, part: Part) -> u32 {
        match part {
            Part::Stencil(_) => self.extra.stencil.as_ref().map_or(self.aspect, |s| s.aspect),
            _ => self.aspect,
        }
    }
}

/// Where binds go and where pool memory comes from: the submit spine in the engine, a recorder in the tests.
pub trait BindSink {
    /// Queues one image's binds for the open bind batch; returns the batch's value on the bind timeline. Err: the spine's stop name.
    fn queue_bind(&self, op: ImageBindOp) -> Result<u64, &'static str>;
    /// The end of a change set: the open bind batch is submitted.
    fn submit_binds(&self) -> Result<(), &'static str>;
    /// The newest bind value the device has executed.
    fn bind_done(&self) -> u64;
    /// Makes chunk `chunk` of `bytes` of memory type `type_index`; false when the device refuses.
    fn grow(&self, type_index: u32, chunk: u32, bytes: u64) -> bool;
}

impl BindSink for Arc<Spine> {
    fn queue_bind(&self, op: ImageBindOp) -> Result<u64, &'static str> {
        Spine::queue_bind(self, vec![op]).map_err(|s| s.0)
    }
    fn submit_binds(&self) -> Result<(), &'static str> {
        Spine::submit_binds(self).map_err(|s| s.0)
    }
    fn bind_done(&self) -> u64 {
        Spine::bind_done(self)
    }
    fn grow(&self, type_index: u32, chunk: u32, bytes: u64) -> bool {
        Spine::alloc_bind_chunk(self, type_index, chunk, bytes)
    }
}

struct Img {
    geom: ImageGeom,
    /// The image's facts in one line (`bindcheck::describe`), made once when registered: what the log of a batch the driver refuses shows.
    about: Arc<str>,
    /// The parts that hold pages now, with the pages and their bytes.
    resident: BTreeMap<Part, (PageRef, u64)>,
}

/// The binder: the images that are sparse, what each holds, and the page pool.
pub struct Binder<S: BindSink> {
    sink: S,
    images: BTreeMap<u64, Img>,
    pools: Pools,
    /// The device-memory ranges bound now, with their image (`bindcheck::Bound`): a new range is checked against them on its change set.
    bound: Bound,
    /// The sum of `VkMemoryRequirements::size` of the images registered (`sparseAddressSpaceSize` bounds it).
    space_used: u64,
    /// The name of the newest refusal (`SparseBinds::queue` has no error channel; `try_queue` does).
    pub last_refusal: Option<&'static str>,
}

impl<S: BindSink> Binder<S> {
    pub fn new(sink: S) -> Binder<S> {
        Binder { sink, images: BTreeMap::new(), pools: Pools::default(), bound: Bound::default(), space_used: 0, last_refusal: None }
    }

    /// Makes `image` known to the binder, nothing bound yet.
    pub fn register(&mut self, image: vk::Image, geom: ImageGeom) {
        let about: Arc<str> = bindcheck::describe(&geom).into();
        self.space_used = self.space_used.saturating_add(geom.vk.size);
        if let Some(old) = self.images.insert(image.as_raw(), Img { geom, about, resident: BTreeMap::new() }) {
            self.space_used = self.space_used.saturating_sub(old.geom.vk.size);
        }
    }

    pub fn is_registered(&self, image: vk::Image) -> bool {
        self.images.contains_key(&image.as_raw())
    }

    /// The parts of `image` that hold pages now.
    pub fn resident(&self, image: vk::Image) -> Vec<Part> {
        self.images.get(&image.as_raw()).map_or_else(Vec::new, |i| i.resident.keys().copied().collect())
    }

    /// Part `part` of `image` holds pages now: its bind is queued (later work on the image waits its bind value). False for an image not registered.
    pub fn holds(&self, image: vk::Image, part: Part) -> bool {
        self.images.get(&image.as_raw()).is_some_and(|i| i.resident.contains_key(&part))
    }

    pub fn pools(&self) -> &Pools {
        &self.pools
    }

    /// One change set of one image given as residency: a part that becomes resident gets pages from the pool, one that becomes non-resident is unbound and
    /// its pages go back when the batch's value passes; a part already as asked is left alone (no bind, no allocation). Returns the bind value the later
    /// work waits (0: nothing changed). Err: `prt_page_pool_full` (the pool cannot grow: nothing changed, the image takes route C), `prt_bind_granularity`
    /// (a part the image's blocks cannot express), `prt_sparse_unsupported` (the image is not registered), or the spine's stop name.
    pub fn set_residency(&mut self, image: vk::Image, parts: &[(Part, Residency)]) -> Result<u64, &'static str> {
        let r = self.set_residency_inner(image, parts);
        if let Err(n) = r {
            self.last_refusal = Some(n);
        }
        r
    }

    fn set_residency_inner(&mut self, image: vk::Image, parts: &[(Part, Residency)]) -> Result<u64, &'static str> {
        let img = self.images.get(&image.as_raw()).ok_or(name::PRT_SPARSE_UNSUPPORTED)?;
        // The last word per part, then only the differences.
        let mut want: BTreeMap<Part, Residency> = BTreeMap::new();
        for &(p, r) in parts {
            want.insert(p, r);
        }
        // Which parts change, and the bytes each new one needs: every part is checked before any page is taken, so a part the image cannot express changes nothing.
        let mut todo: Vec<(Part, Residency, u64)> = Vec::new();
        for (&part, &r) in &want {
            match (r, img.resident.contains_key(&part)) {
                (Residency::Resident, false) => todo.push((part, r, img.geom.shape(part)?.bytes(img.geom.block_bytes))),
                (Residency::NonResident, true) => todo.push((part, r, 0)),
                _ => {}
            }
        }
        let mut list = BindList::default();
        let mut made: Vec<(PageRef, u64)> = Vec::new();
        for (part, r, bytes) in todo {
            match r {
                Residency::Resident => {
                    let sink = &self.sink;
                    match self.pools.alloc(img.geom.memory_type, bytes, img.geom.block_bytes, &mut || sink.bind_done(), &mut |t, c, b| sink.grow(t, c, b)) {
                        Ok(at) => {
                            made.push((at, bytes));
                            list.bind(part, at);
                        }
                        Err(n) => {
                            for (at, bytes) in made {
                                self.pools.free_now(at, bytes);
                            }
                            return Err(n);
                        }
                    }
                }
                Residency::NonResident => list.unbind(part),
            }
        }
        let r = self.apply(image, list);
        if r.is_err() {
            for (at, bytes) in made {
                self.pools.free_now(at, bytes);
            }
        }
        r
    }

    /// Queues a list of binds and unbinds with pages the caller took (a creation's, grow's or release's change set: no game work is ordered before it).
    /// Returns the batch's bind value (0: the list changed nothing).
    pub fn apply(&mut self, image: vk::Image, list: BindList) -> Result<u64, &'static str> {
        self.apply_with(image, list, false)
    }

    /// [`Binder::apply`] for `ordered` change sets: the game's own map and unmap calls (`SparseBinds::queue`). A draw the game recorded before such a change
    /// must run before it (the spine submits the work recorded so far first, `Spine::queue_bind`), so the game's order holds.
    pub fn apply_with(&mut self, image: vk::Image, list: BindList, ordered: bool) -> Result<u64, &'static str> {
        let img = self.images.get_mut(&image.as_raw()).ok_or(name::PRT_SPARSE_UNSUPPORTED)?;
        let mut net: BTreeMap<Part, Option<PageRef>> = BTreeMap::new();
        for (p, at) in list.0 {
            net.insert(p, at);
        }
        let mut op = ImageBindOp { image: image.as_raw(), ordered, about: Some(img.about.clone()), ..Default::default() };
        // (part, new state, the pages that part held and now frees).
        let mut change: Vec<(Part, Option<(PageRef, u64)>, Option<(PageRef, u64)>)> = Vec::new();
        for (&part, &at) in &net {
            let held = img.resident.get(&part).copied();
            if held.map(|h| h.0) == at {
                continue; // already as asked
            }
            let shape = img.geom.shape(part)?;
            let bytes = shape.bytes(img.geom.block_bytes);
            let mem = |i: u64| at.map(|a| ChunkRef { chunk: a.chunk, offset: a.offset + i * img.geom.block_bytes });
            match shape {
                Shape::Blocks { level, layer, regions } => {
                    for (i, (offset, extent)) in regions.into_iter().enumerate() {
                        op.blocks.push(BlockBind { aspect: img.geom.aspect_of(part), level, layer, offset, extent, memory: mem(i as u64) });
                    }
                }
                Shape::Opaque { offset, size } => op.opaque.push(OpaqueBind { resource_offset: offset, size, memory: at.map(|a| ChunkRef { chunk: a.chunk, offset: a.offset }), metadata: matches!(part, Part::Meta(_)) }),
            }
            change.push((part, at.map(|a| (a, bytes)), held));
        }
        if op.is_empty() {
            return Ok(0);
        }
        // The one check (`bindcheck`), before anything reaches the spine: every bind against the Vulkan rules and the image's own facts, the sum of the
        // sparse images against `sparseAddressSpaceSize`, and the new memory ranges against the ranges bound now.
        bindcheck::check_space(self.space_used, img.geom.vk.address_space)?;
        let pools = &self.pools;
        bindcheck::check_op(&img.geom, &op, &|c| pools.chunk_facts(c))?;
        let new: Vec<(u32, u64, u64)> = change.iter().filter_map(|(_, now, _)| now.map(|(a, b)| (a.chunk, a.offset, a.offset.saturating_add(b)))).collect();
        bindcheck::check_alias(&self.bound, &new, img.geom.vk.aliased)?;
        let value = self.sink.queue_bind(op)?;
        let raw = image.as_raw();
        for (part, now, freed) in change {
            if let Some((at, _)) = freed {
                self.bound.remove(at.chunk, at.offset, raw);
            }
            match now {
                Some(n) => {
                    self.bound.insert(n.0.chunk, n.0.offset, n.0.offset.saturating_add(n.1), raw);
                    img.resident.insert(part, n);
                }
                None => {
                    img.resident.remove(&part);
                }
            }
            // Pages a part held and no longer holds (unbound, or rebound elsewhere) are free once this batch has run.
            if let Some((at, bytes)) = freed {
                self.pools.free_after(at, bytes, value);
            }
        }
        Ok(value)
    }

    /// The pages for `part` of `image` from the pool (the change feed takes them before it lists the bind: `Pages::place`). Err: `prt_page_pool_full`,
    /// `prt_bind_granularity` (a part the image's blocks cannot express), `prt_sparse_unsupported` (the image is not registered).
    pub fn take_pages(&mut self, image: vk::Image, part: Part) -> Result<PageRef, &'static str> {
        let img = self.images.get(&image.as_raw()).ok_or(name::PRT_SPARSE_UNSUPPORTED)?;
        let bytes = img.geom.shape(part)?.bytes(img.geom.block_bytes);
        let sink = &self.sink;
        self.pools.alloc(img.geom.memory_type, bytes, img.geom.block_bytes, &mut || sink.bind_done(), &mut |t, c, b| sink.grow(t, c, b))
    }

    /// The end of a change set: submits the open bind batch (every `set_residency` of the gap is in it).
    pub fn submit(&mut self) -> Result<(), &'static str> {
        self.sink.submit_binds()
    }

    /// The newest bind value the device has executed.
    pub fn bind_done(&self) -> u64 {
        self.sink.bind_done()
    }

    /// The image is destroyed with the device idle: its pages return to the pool now and nothing is queued (nothing can still use them).
    pub fn forget(&mut self, image: vk::Image) {
        if let Some(img) = self.images.remove(&image.as_raw()) {
            self.space_used = self.space_used.saturating_sub(img.geom.vk.size);
            for (_, (at, bytes)) in img.resident {
                self.bound.remove(at.chunk, at.offset, image.as_raw());
                self.pools.free_now(at, bytes);
            }
        }
    }

    /// The image goes away: unbinds every resident part (its pages return when the batch passes) and forgets it. Returns the bind value that the image's
    /// destruction must wait for (0: it held nothing).
    pub fn release(&mut self, image: vk::Image) -> Result<u64, &'static str> {
        let Some(img) = self.images.get(&image.as_raw()) else { return Ok(0) };
        let all: Vec<(Part, Residency)> = img.resident.keys().map(|&p| (p, Residency::NonResident)).collect();
        let v = self.set_residency(image, &all)?;
        if let Some(img) = self.images.remove(&image.as_raw()) {
            self.space_used = self.space_used.saturating_sub(img.geom.vk.size);
        }
        Ok(v)
    }
}

impl<S: BindSink> SparseBinds for Binder<S> {
    /// The binds of one image's change set with pages the caller took from the pool. A refusal leaves `last_refusal` and returns 0 (no wait); callers that
    /// route a refusal to the dense fallback use `try_queue`.
    fn queue(&mut self, image: vk::Image, list: BindList) -> u64 {
        self.try_queue(image, list).unwrap_or_else(|n| {
            self.last_refusal = Some(n);
            0
        })
    }

    fn try_queue(&mut self, image: vk::Image, list: BindList) -> Result<u64, &'static str> {
        // The pages of the binds were taken by the caller (`take_pages`): a list that is refused returns them, and a bind of a part already at that page keeps them.
        let taken: Vec<(Part, PageRef)> = list.0.iter().filter_map(|(p, at)| at.map(|a| (*p, a))).collect();
        let r = self.apply_with(image, list, true);
        if r.is_err() {
            for (part, at) in taken {
                let Some(img) = self.images.get(&image.as_raw()) else { continue };
                if img.resident.get(&part).map(|h| h.0) == Some(at) {
                    continue;
                }
                if let Ok(shape) = img.geom.shape(part) {
                    self.pools.free_now(at, shape.bytes(img.geom.block_bytes));
                }
            }
        }
        r
    }
}

/// Bytes of pool memory a part of `geom` needs (None: the part is not one the image can express).
pub fn part_bytes(geom: &ImageGeom, part: Part) -> Option<u64> {
    geom.shape(part).ok().map(|s| s.bytes(geom.block_bytes))
}

#[cfg(test)]
mod tests {
    use super::super::pool::PAGE;
    use super::*;
    use std::cell::{Cell, RefCell};

    /// A recording sink: every queued op, a bind timeline the test moves by hand, a device that makes `grow_left` chunks.
    struct Rec {
        ops: RefCell<Vec<ImageBindOp>>,
        next: Cell<u64>,
        /// Bind values that share a batch: the value the next op returns, when set (two binds in one gap).
        same_gap: Cell<bool>,
        done: Cell<u64>,
        grow_left: Cell<u32>,
        submits: Cell<u32>,
    }
    impl Rec {
        fn new(chunks: u32) -> Rec {
            Rec { ops: RefCell::new(vec![]), next: Cell::new(0), same_gap: Cell::new(false), done: Cell::new(0), grow_left: Cell::new(chunks), submits: Cell::new(0) }
        }
    }
    impl BindSink for &Rec {
        fn queue_bind(&self, op: ImageBindOp) -> Result<u64, &'static str> {
            self.ops.borrow_mut().push(op);
            if !self.same_gap.get() || self.next.get() == 0 {
                self.next.set(self.next.get() + 1);
            }
            Ok(self.next.get())
        }
        fn submit_binds(&self) -> Result<(), &'static str> {
            self.submits.set(self.submits.get() + 1);
            Ok(())
        }
        fn bind_done(&self) -> u64 {
            self.done.get()
        }
        fn grow(&self, _t: u32, _c: u32, _b: u64) -> bool {
            if self.grow_left.get() == 0 {
                return false;
            }
            self.grow_left.set(self.grow_left.get() - 1);
            true
        }
    }

    const ASPECT: u32 = 1;

    /// The levels of an image of `extent` texels (uncompressed elements: one per texel).
    fn levels_of(extent: [u32; 2], mips: u32) -> Vec<LevelGeom> {
        (0..mips).map(|l| { let (w, h) = ((extent[0] >> l).max(1), (extent[1] >> l).max(1)); LevelGeom { texel_w: w, texel_h: h, width: w, height: h, depth: 1 } }).collect()
    }

    /// 256x256 texel blocks of 64 KiB, 1024x1024, 11 levels, the tail from level 3 (128 texels), per-layer tails.
    fn geom(single_tail: bool) -> ImageGeom {
        ImageGeom {
            levels: levels_of([1024, 1024], 11),
            mip_levels: 11,
            array_layers: 4,
            aspect: ASPECT,
            fs: FormatSparse {
                granularity: [256, 256, 1],
                flags: if single_tail { vk::SparseImageFormatFlags::SINGLE_MIPTAIL } else { vk::SparseImageFormatFlags::empty() },
                first_tail_lod: 3,
                tail_size: 0x1_0000,
                tail_offset: 0x100_0000,
                tail_stride: 0x2_0000,
            },
            block_bytes: PAGE,
            memory_type: 1,
            compressed: false,
            block_mode: true,
            extra: units::Aspects::default(),
            vk: VkFacts::for_levels(&levels_of([1024, 1024], 11)),
        }
    }
    const IMG: u64 = 0x77;
    fn image() -> vk::Image {
        vk::Image::from_raw(IMG)
    }
    fn unit(layer: u32, level: u32, block: Option<(u32, u32)>) -> Part {
        Part::Unit(Unit { layer, level, block, slab: 0 })
    }

    #[test]
    fn a_whole_level_is_one_bind_per_block_and_the_edge_block_is_cut_at_the_level_size() {
        let g = geom(false);
        let Shape::Blocks { regions, .. } = g.shape(unit(0, 0, None)).unwrap() else { panic!() };
        assert_eq!(regions.len(), 16, "1024/256 squared");
        assert_eq!(regions[0], ([0, 0, 0], [256, 256, 1]));
        assert_eq!(regions[5], ([256, 256, 0], [256, 256, 1]));
        // Level 2 is 256x256: one block. Level 1 is 512: four.
        assert_eq!(g.shape(unit(0, 1, None)).unwrap().bytes(g.block_bytes), 4 * PAGE);
        assert_eq!(g.shape(unit(0, 2, None)).unwrap().bytes(g.block_bytes), PAGE);
        // A level smaller than a block (a 300x300 image's level 1 is 150x150): one block, cut at the edge.
        let small = ImageGeom { levels: levels_of([300, 300], 11), ..g.clone() };
        let Shape::Blocks { regions, .. } = small.shape(unit(0, 0, None)).unwrap() else { panic!() };
        assert_eq!(regions.iter().map(|r| r.1[0]).collect::<Vec<_>>(), vec![256, 44, 256, 44], "offset + extent reaches the edge of the level");
        let Shape::Blocks { regions, .. } = small.shape(unit(0, 1, None)).unwrap() else { panic!() };
        assert_eq!(regions, vec![([0, 0, 0], [150, 150, 1])]);
    }

    #[test]
    fn sparse_bc_reported_texel_granularity_binds_all_pages_before_the_mip_tail() {
        use crate::gpu::native_frame::detile::{NativeLayout, SurfaceDesc};
        use std::collections::BTreeSet;

        let extent = [2048, 2048, 1];
        let fs = FormatSparse {
            granularity: [512, 256, 1], flags: vk::SparseImageFormatFlags::empty(),
            first_tail_lod: 3, tail_offset: 0x2a_0000, tail_size: PAGE, tail_stride: 0x2a_b400,
        };
        let layout = NativeLayout::for_game(&SurfaceDesc {
            sw_mode: 9, format: 170, width: extent[0], height: extent[1], levels: 12, slices: 1, linear_pitch: None,
        }).unwrap();
        assert!(units::block_mode(&layout, &fs));
        let g = ImageGeom {
            levels: bindcheck::levels_of_image(extent, 12, true), mip_levels: 12, array_layers: 1, fs,
            compressed: true, block_mode: true,
            vk: VkFacts { extent, flags: 3, size: 0x2b_0000, memory_type_bits: 3, ..geom(false).vk },
            ..geom(false)
        };
        for block_mode in [true, false] {
            let units = units::units_of_with(&layout, 0, 1, 12, &[], &fs, block_mode).unwrap();
            let place = |part| units::place_of(part, &fs, &g.levels, PAGE, true, block_mode);
            let parts = super::super::make::initial_parts(&units, &place);
            assert_eq!(parts.len(), if block_mode { 43 } else { 4 });
            assert_eq!(parts.iter().map(|&(part, _)| place(part).unwrap().bytes()).sum::<u64>(), 43 * PAGE);
            let rec = Rec::new(1);
            let mut binder = Binder::new(&rec);
            binder.register(image(), ImageGeom { block_mode, ..g.clone() });
            assert_eq!(binder.set_residency(image(), &parts), Ok(1));
            let ops = rec.ops.borrow();
            assert_eq!(ops.len(), 1);
            let op = &ops[0];
            let mut pages = BTreeSet::new();
            for (level, expected) in [(0, 32), (1, 8), (2, 2)] {
                let mut offsets = BTreeSet::new();
                for block in op.blocks.iter().filter(|b| b.level == level) {
                    assert_eq!((block.aspect, block.layer, block.extent), (ASPECT, 0, fs.granularity));
                    assert!(offsets.insert(block.offset));
                    let mem = block.memory.unwrap();
                    assert_eq!(mem.offset % PAGE, 0);
                    assert!(pages.insert((mem.chunk, mem.offset)));
                }
                assert_eq!(offsets.len(), expected);
            }
            assert_eq!(op.blocks.len(), 42);
            assert_eq!(op.opaque.len(), 1);
            assert_eq!((op.opaque[0].resource_offset, op.opaque[0].size), (0x2a_0000, PAGE));
            let mem = op.opaque[0].memory.unwrap();
            assert!(pages.insert((mem.chunk, mem.offset)));
            assert_eq!(pages, (0..43).map(|i| (0, i * PAGE)).collect());
        }

        // The oversized bind from the retained batch needs sixteen pages, not one.
        let old = BlockBind { aspect: ASPECT, level: 0, layer: 0, offset: [0; 3], extent: [2048, 1024, 1], memory: Some(ChunkRef { chunk: 0, offset: 0 }) };
        let one_page = |_| Some(bindcheck::ChunkFacts { size: PAGE, memory_type: 1 });
        assert_eq!(bindcheck::check_block(&g, &old, &one_page), Err(name::PRT_BIND_MEMORY_RANGE));

        // A non-aligned compressed mip clips the edge in texels and still uses a full page.
        let odd = [2051, 1031, 1];
        let edge = ImageGeom { levels: bindcheck::levels_of_image(odd, 12, true), vk: VkFacts { extent: odd, ..g.vk }, ..g.clone() };
        let expected = [([1024, 512, 0], [1, 3, 1])];
        let Shape::Blocks { regions, .. } = edge.shape(unit(0, 1, Some((2, 2)))).unwrap() else { panic!() };
        assert_eq!(regions, expected);
        let block = BlockBind { level: 1, offset: expected[0].0, extent: expected[0].1, ..old };
        assert_eq!(bindcheck::check_block(&edge, &block, &one_page), Ok(()));
    }

    #[test]
    fn a_block_unit_is_one_block_and_a_part_outside_the_image_is_prt_bind_granularity() {
        let g = geom(false);
        let Shape::Blocks { regions, level, layer } = g.shape(unit(2, 0, Some((3, 1)))).unwrap() else { panic!() };
        assert_eq!((regions, level, layer), (vec![([768, 256, 0], [256, 256, 1])], 0, 2));
        for bad in [unit(2, 0, Some((4, 0))), unit(2, 0, Some((0, 4))), unit(4, 0, None), unit(0, 3, None), unit(0, 11, None), Part::Tail(Tail { layer: 4 })] {
            assert_eq!(g.shape(bad), Err(name::PRT_BIND_GRANULARITY), "{bad:?}");
        }
        let zero = ImageGeom { fs: FormatSparse { granularity: [0, 256, 1], ..g.fs }, ..g.clone() };
        assert_eq!(zero.shape(unit(0, 0, None)), Err(name::PRT_BIND_GRANULARITY));
    }

    #[test]
    fn a_mip_tail_is_one_opaque_range_per_layer_or_one_for_the_image() {
        let g = geom(false);
        assert_eq!(g.shape(Part::Tail(Tail { layer: 0 })).unwrap(), Shape::Opaque { offset: 0x100_0000, size: 0x1_0000 });
        assert_eq!(g.shape(Part::Tail(Tail { layer: 3 })).unwrap(), Shape::Opaque { offset: 0x100_0000 + 3 * 0x2_0000, size: 0x1_0000 });
        let s = geom(true);
        assert_eq!(s.shape(Part::Tail(Tail { layer: 0 })).unwrap(), Shape::Opaque { offset: 0x100_0000, size: 0x1_0000 }, "the stride is never read");
        assert_eq!(s.shape(Part::Tail(Tail { layer: 1 })), Err(name::PRT_BIND_GRANULARITY), "one tail for the whole image");
        let odd = ImageGeom { fs: FormatSparse { tail_size: 0x1_8000, ..g.fs }, ..g.clone() };
        assert_eq!(odd.shape(Part::Tail(Tail { layer: 0 })), Err(name::PRT_BIND_GRANULARITY), "a tail is a whole number of blocks");
    }

    #[test]
    fn becoming_resident_binds_pages_block_by_block_and_the_tail_as_an_opaque_range() {
        let rec = Rec::new(1);
        let mut b = Binder::new(&rec);
        b.register(image(), geom(false));
        let v = b.set_residency(image(), &[(unit(1, 1, None), Residency::Resident), (Part::Tail(Tail { layer: 1 }), Residency::Resident)]).unwrap();
        assert_eq!(v, 1);
        let ops = rec.ops.borrow();
        assert_eq!(ops.len(), 1, "one op for the image's change set");
        let op = &ops[0];
        assert_eq!((op.image, op.blocks.len(), op.opaque.len()), (IMG, 4, 1));
        // The tail sorts after the units: unit first. Four blocks run on from the unit's first page, the tail follows.
        let mems: Vec<u64> = op.blocks.iter().map(|b| b.memory.unwrap().offset).collect();
        assert_eq!(mems, vec![0, PAGE, 2 * PAGE, 3 * PAGE]);
        assert!(op.blocks.iter().all(|e| e.memory.unwrap().chunk == 0 && e.level == 1 && e.layer == 1 && e.aspect == ASPECT));
        assert_eq!(op.opaque[0], OpaqueBind { resource_offset: 0x100_0000 + 0x2_0000, size: 0x1_0000, memory: Some(ChunkRef { chunk: 0, offset: 4 * PAGE }), metadata: false });
        assert_eq!(b.resident(image()).len(), 2);
    }

    #[test]
    fn a_part_already_as_asked_binds_nothing_and_allocates_nothing() {
        let rec = Rec::new(1);
        let mut b = Binder::new(&rec);
        b.register(image(), geom(false));
        b.set_residency(image(), &[(unit(0, 2, None), Residency::Resident)]).unwrap();
        let before = b.pools().counts(1);
        let n = rec.ops.borrow().len();
        // Resident again, and non-resident for a part that holds nothing: no op, no queue_bind, value 0.
        assert_eq!(b.set_residency(image(), &[(unit(0, 2, None), Residency::Resident), (unit(0, 1, None), Residency::NonResident)]), Ok(0));
        assert_eq!((rec.ops.borrow().len(), b.pools().counts(1)), (n, before));
        assert_eq!(b.set_residency(image(), &[]), Ok(0));
    }

    #[test]
    fn an_unbind_frees_its_pages_only_after_its_bind_value_has_passed() {
        let rec = Rec::new(1);
        let mut b = Binder::new(&rec);
        b.register(image(), geom(false));
        // Fill the chunk but one page so reuse is visible: one unit of 4 blocks, the rest taken by a second image.
        let big = ImageGeom { array_layers: 4, ..geom(false) };
        b.register(vk::Image::from_raw(0x78), big);
        b.set_residency(image(), &[(unit(0, 1, None), Residency::Resident)]).unwrap();
        let first = rec.ops.borrow()[0].blocks[0].memory.unwrap().offset;
        assert_eq!(first, 0);
        let v = b.set_residency(image(), &[(unit(0, 1, None), Residency::NonResident)]).unwrap();
        assert_eq!(v, 2);
        assert!(rec.ops.borrow()[1].blocks.iter().all(|e| e.memory.is_none()), "an unbind carries no memory");
        assert_eq!(b.pools().counts(1), (1020, 4), "the four pages wait for value 2");
        // A new unit lands after the free run, not on the unbound pages (the bind timeline is at 1).
        rec.done.set(1);
        b.set_residency(vk::Image::from_raw(0x78), &[(unit(0, 2, None), Residency::Resident)]).unwrap();
        let second = rec.ops.borrow()[2].blocks[0].memory.unwrap().offset;
        assert_eq!(second, 4 * PAGE, "pages 0 to 3 are not reused before value 2 passes");
        // The timeline passes 2: a unit of four blocks can take the freed run if the rest is consumed; here the free list is first fit, so the freed run is the first free one.
        rec.done.set(2);
        b.set_residency(vk::Image::from_raw(0x78), &[(unit(1, 1, None), Residency::Resident)]).unwrap();
        // Page 4 is taken; the next free run is 5..: but after reclaim the joined run starts at 0.
        let third = rec.ops.borrow()[3].blocks[0].memory.unwrap().offset;
        assert_eq!(third, 0, "once value 2 has passed, the freed pages are the first free run");
    }

    #[test]
    fn two_residency_sets_in_one_gap_ask_the_sink_twice_and_one_submit_ends_the_gap() {
        let rec = Rec::new(1);
        rec.same_gap.set(true);
        let mut b = Binder::new(&rec);
        b.register(image(), geom(false));
        let a = b.set_residency(image(), &[(unit(0, 2, None), Residency::Resident)]).unwrap();
        let c = b.set_residency(image(), &[(unit(1, 2, None), Residency::Resident)]).unwrap();
        assert_eq!((a, c), (1, 1), "the spine joins both into bind batch 1");
        assert_eq!(rec.submits.get(), 0);
        b.submit().unwrap();
        assert_eq!(rec.submits.get(), 1);
    }

    #[test]
    fn growth_refused_is_prt_page_pool_full_with_nothing_changed_and_no_page_kept() {
        let rec = Rec::new(1);
        let mut b = Binder::new(&rec);
        // One unit of 16 blocks per layer-level 0: 1 MiB. 64 of them fill the chunk; the 65th needs a second chunk, which the device refuses.
        let g = ImageGeom { array_layers: 70, ..geom(false) };
        b.register(image(), g);
        for l in 0..64 {
            b.set_residency(image(), &[(unit(l, 0, None), Residency::Resident)]).unwrap();
        }
        let ops = rec.ops.borrow().len();
        assert_eq!(b.pools().counts(1), (0, 0));
        // Two parts in one call: the first fits nothing either, so both fail and the call changes nothing.
        let r = b.set_residency(image(), &[(unit(64, 0, None), Residency::Resident), (unit(65, 0, None), Residency::Resident)]);
        assert_eq!(r, Err(name::PRT_PAGE_POOL_FULL));
        assert_eq!(b.last_refusal, Some(name::PRT_PAGE_POOL_FULL));
        assert_eq!((rec.ops.borrow().len(), b.resident(image()).len(), b.pools().chunks()), (ops, 64, 1));
        // Free one layer: the retry takes its pages once the unbind has passed.
        let v = b.set_residency(image(), &[(unit(0, 0, None), Residency::NonResident)]).unwrap();
        rec.done.set(v);
        assert!(b.set_residency(image(), &[(unit(64, 0, None), Residency::Resident)]).is_ok());
    }

    #[test]
    fn a_partly_failed_change_set_returns_the_pages_it_took() {
        let rec = Rec::new(1);
        let mut b = Binder::new(&rec);
        let g = ImageGeom { array_layers: 70, ..geom(false) };
        b.register(image(), g);
        for l in 0..63 {
            b.set_residency(image(), &[(unit(l, 0, None), Residency::Resident)]).unwrap();
        }
        // 16 pages are left: the first unit of the call fits, the second does not.
        let r = b.set_residency(image(), &[(unit(63, 0, None), Residency::Resident), (unit(64, 0, None), Residency::Resident)]);
        assert_eq!(r, Err(name::PRT_PAGE_POOL_FULL));
        assert_eq!(b.pools().counts(1), (16, 0), "the pages the first unit took are back");
        assert!(b.set_residency(image(), &[(unit(63, 0, None), Residency::Resident)]).is_ok());
    }

    #[test]
    fn a_sink_that_refuses_changes_no_state_and_frees_the_new_pages() {
        struct Fail(Rec);
        impl BindSink for &Fail {
            fn queue_bind(&self, _op: ImageBindOp) -> Result<u64, &'static str> {
                Err("shutdown")
            }
            fn submit_binds(&self) -> Result<(), &'static str> {
                Ok(())
            }
            fn bind_done(&self) -> u64 {
                0
            }
            fn grow(&self, t: u32, c: u32, b: u64) -> bool {
                (&self.0).grow(t, c, b)
            }
        }
        let f = Fail(Rec::new(1));
        let mut b = Binder::new(&f);
        b.register(image(), geom(false));
        assert_eq!(b.set_residency(image(), &[(unit(0, 2, None), Residency::Resident)]), Err("shutdown"));
        assert_eq!((b.resident(image()).len(), b.pools().counts(1)), (0, (1024, 0)));
    }

    #[test]
    fn the_sparse_binds_trait_takes_the_callers_pages_and_unbinds_free_them() {
        let rec = Rec::new(1);
        let mut b = Binder::new(&rec);
        b.register(image(), geom(false));
        // The pool makes chunk 0 (the check knows only chunks the pool made); the caller's pages below lie in it.
        let first = b.take_pages(image(), unit(0, 1, None)).unwrap();
        assert_eq!(first, PageRef { chunk: 0, offset: 0 });
        let mut l = BindList::default();
        l.bind(unit(0, 2, None), PageRef { chunk: 0, offset: 7 * PAGE });
        l.bind(Part::Tail(Tail { layer: 0 }), PageRef { chunk: 0, offset: 8 * PAGE });
        let s: &mut dyn SparseBinds = &mut b;
        assert_eq!(s.queue(image(), l), 1);
        let ops = rec.ops.borrow();
        assert_eq!(ops[0].blocks[0].memory, Some(ChunkRef { chunk: 0, offset: 7 * PAGE }));
        assert_eq!(ops[0].opaque[0].memory, Some(ChunkRef { chunk: 0, offset: 8 * PAGE }));
        drop(ops);
        // An unknown image is a refusal by name through try_queue, and 0 through queue.
        let mut l2 = BindList::default();
        l2.unbind(unit(0, 2, None));
        assert_eq!(s.try_queue(vk::Image::from_raw(9), l2.clone()), Err(name::PRT_SPARSE_UNSUPPORTED));
        assert_eq!(s.queue(vk::Image::from_raw(9), l2), 0);
        // The same list twice with the same pages queues nothing the second time.
        let mut again = BindList::default();
        again.bind(unit(0, 2, None), PageRef { chunk: 0, offset: 7 * PAGE });
        assert_eq!(s.queue(image(), again), 0);
    }

    #[test]
    fn bindcheck_a_bind_past_the_images_own_level_is_refused_before_the_spine_and_its_pages_return() {
        // The guest layout says 1024 wide; the image was made 1000 wide: level 0's edge block reaches past the image's level, so nothing is queued.
        let rec = Rec::new(1);
        let mut b = Binder::new(&rec);
        let g = ImageGeom { vk: VkFacts { extent: [1000, 1024, 1], ..geom(false).vk }, ..geom(false) };
        b.register(image(), g);
        assert_eq!(b.set_residency(image(), &[(unit(0, 0, None), Residency::Resident)]), Err(name::PRT_BIND_OUTSIDE_SUBRESOURCE));
        assert_eq!((rec.ops.borrow().len(), b.resident(image()).len(), b.pools().counts(1)), (0, 0, (1024, 0)));
        assert_eq!(b.last_refusal, Some(name::PRT_BIND_OUTSIDE_SUBRESOURCE));
        // The same image with regions sized from its own levels (`bindcheck::levels_of_image`) binds: the edge block ends at 1000.
        let own = ImageGeom { levels: bindcheck::levels_of_image([1000, 1024, 1], 11, false), vk: VkFacts { extent: [1000, 1024, 1], ..geom(false).vk }, ..geom(false) };
        b.register(vk::Image::from_raw(0x79), own);
        b.set_residency(vk::Image::from_raw(0x79), &[(unit(0, 0, None), Residency::Resident)]).unwrap();
        let op = &rec.ops.borrow()[0];
        assert_eq!(op.blocks.iter().map(|e| e.offset[0] + e.extent[0]).max(), Some(1000));
        assert!(op.about.as_deref().is_some_and(|a| a.starts_with("extent [1000, 1024, 1] levels 11 layers 4")));
    }

    #[test]
    fn bindcheck_pages_bound_to_another_image_are_alias_and_a_wrong_memory_type_is_named() {
        let rec = Rec::new(2);
        let mut b = Binder::new(&rec);
        b.register(image(), geom(false));
        b.register(vk::Image::from_raw(0x78), geom(false));
        b.set_residency(image(), &[(unit(0, 2, None), Residency::Resident)]).unwrap();
        let held = rec.ops.borrow()[0].blocks[0].memory.unwrap();
        let mut l = BindList::default();
        l.bind(unit(0, 2, None), PageRef { chunk: held.chunk, offset: held.offset });
        assert_eq!(SparseBinds::try_queue(&mut b, vk::Image::from_raw(0x78), l), Err(name::PRT_BIND_ALIAS), "sparseResidencyAliased is not enabled");
        // With the feature enabled the same bind is allowed.
        let aliased = ImageGeom { vk: VkFacts { aliased: true, ..geom(false).vk }, ..geom(false) };
        b.register(vk::Image::from_raw(0x7a), aliased);
        let mut l = BindList::default();
        l.bind(unit(0, 2, None), PageRef { chunk: held.chunk, offset: held.offset });
        assert_eq!(SparseBinds::try_queue(&mut b, vk::Image::from_raw(0x7a), l), Ok(2));
        // The pool's memory type 1 is not in an image's memoryTypeBits 0b100.
        let other = ImageGeom { vk: VkFacts { memory_type_bits: 0b100, ..geom(false).vk }, ..geom(false) };
        b.register(vk::Image::from_raw(0x7b), other);
        assert_eq!(b.set_residency(vk::Image::from_raw(0x7b), &[(unit(0, 2, None), Residency::Resident)]), Err(name::PRT_BIND_MEMORY_TYPE));
        // Once the first image unbinds, its pages are no longer bound to it.
        let v = b.set_residency(image(), &[(unit(0, 2, None), Residency::NonResident)]).unwrap();
        assert_eq!(v, 3);
    }

    #[test]
    fn bindcheck_images_past_the_sparse_address_space_are_refused_and_release_returns_the_space() {
        let rec = Rec::new(1);
        let mut b = Binder::new(&rec);
        let g = |size| ImageGeom { vk: VkFacts { size, address_space: 3 << 20, ..geom(false).vk }, ..geom(false) };
        b.register(image(), g(2 << 20));
        b.set_residency(image(), &[(unit(0, 2, None), Residency::Resident)]).unwrap();
        b.register(vk::Image::from_raw(0x78), g(2 << 20));
        assert_eq!(b.set_residency(vk::Image::from_raw(0x78), &[(unit(0, 2, None), Residency::Resident)]), Err(name::PRT_BIND_MEMORY_RANGE));
        b.release(vk::Image::from_raw(0x78)).unwrap();
        b.register(vk::Image::from_raw(0x79), g(1 << 20));
        assert!(b.set_residency(vk::Image::from_raw(0x79), &[(unit(0, 2, None), Residency::Resident)]).is_ok(), "3 MiB of 3 MiB");
    }

    #[test]
    fn releasing_an_image_unbinds_everything_it_holds_and_forgets_it() {
        let rec = Rec::new(1);
        let mut b = Binder::new(&rec);
        b.register(image(), geom(false));
        b.set_residency(image(), &[(unit(0, 2, None), Residency::Resident), (Part::Tail(Tail { layer: 2 }), Residency::Resident)]).unwrap();
        let v = b.release(image()).unwrap();
        assert_eq!(v, 2);
        assert!(!b.is_registered(image()));
        let ops = rec.ops.borrow();
        assert!(ops[1].blocks.iter().all(|e| e.memory.is_none()) && ops[1].opaque.iter().all(|e| e.memory.is_none()));
        assert_eq!(ops[1].blocks.len() + ops[1].opaque.len(), 2);
        drop(ops);
        assert_eq!(b.pools().counts(1), (1022, 2));
        // An image that was never registered, or already released, releases to nothing.
        assert_eq!(b.release(image()), Ok(0));
    }
}
