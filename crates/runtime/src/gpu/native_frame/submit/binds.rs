//! Sparse binds in the submit spine, device free (piece prtb3bind): what one `vkQueueBindSparse` batch holds, how binds queued in the same gap merge
//! into one batch, and the order the spine gives a bind against queue work.
//!
//! Sources, quoted from the Vulkan specification (Sparse Resources, `vkQueueBindSparse`):
//! - "sparse binding operations are not automatically ordered against command buffer execution": a bind is ordered with the queues' work only by
//!   semaphores. So a bind waits the work already submitted (the timeline value each game queue has submitted), and every batch recorded after
//!   it, on every queue, waits the bind's own timeline value.
//! - "Within a batch, a given range of a resource must not be bound more than once": two binds of the same range queued in one gap merge by
//!   replacing the earlier one (the later list is the net result).
//! - "If memory is VK_NULL_HANDLE, the sparse image blocks are unbound" (and for an opaque range "the range is unbound"): an unbind is a bind with no memory.
//!
//! Rule of the spine (`Spine::queue_bind`): the bind waits, for every game queue, the newest value that queue had submitted when the bind was queued;
//! every batch of every queue not yet submitted at that moment (the open batch and the closed ones) waits the bind once (`Batch::bind_wait`, carried to the
//! device as `SubmitItem::bind_wait`). Nothing on the CPU waits a bind and nothing reads GPU memory. A bind waits only values already submitted and a batch
//! waits only binds queued before it was recorded, so the wait-for edges point to earlier work and cannot make a cycle (the rule of the module header).
//!
//! Per-frame cost: zero when no bind is queued (one relaxed atomic load per `submit_closed` on the readiness check, plus a `None` test per batch). A bind
//! change set costs one lock of each of the eight queues and one `vkQueueBindSparse` call.

/// A place in a device-memory chunk of the page pool: the chunk's number (the device side maps it to its `VkDeviceMemory`) and the byte offset in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ChunkRef {
    pub chunk: u32,
    pub offset: u64,
}

/// One `VkSparseImageMemoryBind`: a region of one subresource of an image, bound to memory or (`memory` None) unbound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockBind {
    /// `VkImageSubresource::aspectMask` raw bits.
    pub aspect: u32,
    pub level: u32,
    pub layer: u32,
    /// `VkSparseImageMemoryBind::offset` (texels) and `extent` (texels).
    pub offset: [u32; 3],
    pub extent: [u32; 3],
    pub memory: Option<ChunkRef>,
}

impl BlockBind {
    /// The range this bind names (a range is bound at most once in a batch).
    fn key(&self) -> (u32, u32, u32, [u32; 3], [u32; 3]) {
        (self.aspect, self.level, self.layer, self.offset, self.extent)
    }
}

/// One `VkSparseMemoryBind` of an image's opaque memory (a mip tail): `size` bytes at `resource_offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpaqueBind {
    pub resource_offset: u64,
    pub size: u64,
    pub memory: Option<ChunkRef>,
    /// The range is the metadata aspect's mip tail region: `VkSparseMemoryBind::flags` has `VK_SPARSE_MEMORY_BIND_METADATA_BIT` ("When binding memory
    /// explicitly for the VK_IMAGE_ASPECT_METADATA_BIT the application must use the VK_SPARSE_MEMORY_BIND_METADATA_BIT in the VkSparseMemoryBind::flags
    /// field when binding memory"), an unbind too.
    pub metadata: bool,
}

/// All the binds one image has in one batch.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImageBindOp {
    /// The raw `VkImage` handle.
    pub image: u64,
    /// The change is the game's own map or unmap of memory the image already used (the change feed), not a creation's or a release's: every batch
    /// the game recorded before it must run before it (`Spine::queue_bind` submits the work recorded so far first).
    pub ordered: bool,
    pub blocks: Vec<BlockBind>,
    pub opaque: Vec<OpaqueBind>,
    /// The image's create info and requirements in one line (`images::sparse::bindcheck::describe`, made once when the image is registered): only read by
    /// the log of a batch the driver refuses ([`log_refused_batch_once`]).
    pub about: Option<std::sync::Arc<str>>,
}

impl ImageBindOp {
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty() && self.opaque.is_empty()
    }

    /// Adds `later`'s binds; a range `later` binds again replaces the earlier bind of that range (the net result of the two change sets).
    fn merge(&mut self, later: ImageBindOp) {
        self.ordered |= later.ordered;
        if self.about.is_none() {
            self.about = later.about;
        }
        for b in later.blocks {
            self.blocks.retain(|e| e.key() != b.key());
            self.blocks.push(b);
        }
        for o in later.opaque {
            self.opaque.retain(|e| (e.resource_offset, e.size, e.metadata) != (o.resource_offset, o.size, o.metadata));
            self.opaque.push(o);
        }
    }
}

/// One `vkQueueBindSparse` batch as it goes to the device: it waits `waits[w]` on game queue `w`'s timeline (0: no wait) and signals the bind
/// timeline with `value`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindBatch {
    pub value: u64,
    pub waits: super::WaitValues,
    /// Waits `side_waits[w]` on game queue `w`'s side timeline (`side`): the graphics side batches submitted when the bind was queued. All 0 when no queue
    /// has a side batch (the waits are then those of a build without them).
    pub side_waits: super::WaitValues,
    pub images: Vec<ImageBindOp>,
}

impl BindBatch {
    /// Merges `more` into the batch: binds of an image already in it are joined (later wins per range), other images are added.
    pub fn merge(&mut self, more: Vec<ImageBindOp>) {
        for op in more {
            if op.is_empty() {
                continue;
            }
            match self.images.iter_mut().find(|i| i.image == op.image) {
                Some(have) => have.merge(op),
                None => self.images.push(op),
            }
        }
    }
}

/// The whole batch in words: its value and waits, and for each image its facts and every bind.
pub fn describe_batch(batch: &BindBatch) -> String {
    let mut s = format!("bind batch value {} waits {:?}", batch.value, batch.waits);
    for i in &batch.images {
        s.push_str(&format!("\n  image {:#x} ordered {} [{}]", i.image, i.ordered, i.about.as_deref().unwrap_or("facts not recorded")));
        for b in &i.blocks {
            s.push_str(&format!("\n    block aspect {:#x} level {} layer {} offset {:?} extent {:?} memory {:?}", b.aspect, b.level, b.layer, b.offset, b.extent, b.memory));
        }
        for o in &i.opaque {
            s.push_str(&format!("\n    opaque offset {:#x} size {:#x} metadata {} memory {:?}", o.resource_offset, o.size, o.metadata, o.memory));
        }
    }
    s
}

/// The driver refused a batch every bind of which passed `bindcheck`: the whole batch is logged once (each image's facts and each bind) before the
/// spine stops, so the refusal can be named. Later refusals log nothing more.
pub fn log_refused_batch_once(batch: &BindBatch) {
    static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
        crate::warn!("native_frame submit: vkQueueBindSparse refused a checked batch: {}", describe_batch(batch));
    }
}

/// The spine's bind state: the newest bind value handed out and the batch of binds not yet submitted (the open gap's batch).
#[derive(Default)]
pub struct BindState {
    /// The value of the newest bind batch created (submitted or not); the next batch takes this plus one.
    pub last: u64,
    /// The batch that has not been submitted: later change sets in the same gap join it.
    pub open: Option<BindBatch>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blk(level: u32, x: u32, mem: Option<u64>) -> BlockBind {
        BlockBind { aspect: 1, level, layer: 0, offset: [x, 0, 0], extent: [128, 64, 1], memory: mem.map(|o| ChunkRef { chunk: 0, offset: o }) }
    }

    #[test]
    fn a_later_bind_of_a_range_replaces_the_earlier_one_in_a_merged_batch() {
        let mut b = BindBatch { value: 3, waits: [0; super::super::MAX_QUEUES], side_waits: [0; super::super::MAX_QUEUES], images: vec![ImageBindOp { image: 7, blocks: vec![blk(0, 0, Some(0)), blk(0, 128, Some(0x10000))], opaque: vec![], ordered: false, about: None }] };
        b.merge(vec![ImageBindOp { image: 7, blocks: vec![blk(0, 0, None)], opaque: vec![OpaqueBind { resource_offset: 0x40000, size: 0x10000, memory: None, metadata: false }], ordered: false, about: None }]);
        assert_eq!(b.images.len(), 1);
        let i = &b.images[0];
        assert_eq!(i.blocks.iter().filter(|e| e.offset[0] == 0).count(), 1, "a range is bound once in a batch");
        assert_eq!(i.blocks.iter().find(|e| e.offset[0] == 0).unwrap().memory, None, "the later list is the net result");
        assert_eq!(i.blocks.len(), 2);
        assert_eq!(i.opaque.len(), 1);
    }

    #[test]
    fn another_image_is_added_and_an_empty_op_is_dropped() {
        let mut b = BindBatch { value: 1, waits: [0; super::super::MAX_QUEUES], side_waits: [0; super::super::MAX_QUEUES], images: vec![] };
        b.merge(vec![ImageBindOp { image: 1, blocks: vec![blk(0, 0, Some(0))], opaque: vec![], ordered: false, about: None }, ImageBindOp { image: 2, ..Default::default() }, ImageBindOp { image: 3, blocks: vec![blk(1, 0, Some(0))], opaque: vec![], ordered: false, about: None }]);
        assert_eq!(b.images.iter().map(|i| i.image).collect::<Vec<_>>(), vec![1, 3]);
    }

    #[test]
    fn bindcheck_a_refused_batch_is_described_bind_by_bind_with_each_images_facts() {
        let mut b = BindBatch { value: 4, waits: [0; super::super::MAX_QUEUES], side_waits: [0; super::super::MAX_QUEUES], images: vec![] };
        b.merge(vec![ImageBindOp { image: 0x10, blocks: vec![blk(1, 64, Some(0x20000))], opaque: vec![OpaqueBind { resource_offset: 0x40000, size: 0x10000, memory: None, metadata: true }], ordered: false, about: Some("extent [320, 180, 1]".into()) }]);
        b.merge(vec![ImageBindOp { image: 0x10, blocks: vec![blk(2, 0, None)], opaque: vec![], ordered: true, about: None }]);
        let d = describe_batch(&b);
        assert!(d.contains("image 0x10 ordered true [extent [320, 180, 1]]"), "{d}");
        assert!(d.contains("block aspect 0x1 level 1 layer 0 offset [64, 0, 0] extent [128, 64, 1] memory Some(ChunkRef { chunk: 0, offset: 131072 })"), "{d}");
        assert!(d.contains("opaque offset 0x40000 size 0x10000 metadata true memory None"), "{d}");
        assert_eq!(d.lines().count(), 5);
    }
}
