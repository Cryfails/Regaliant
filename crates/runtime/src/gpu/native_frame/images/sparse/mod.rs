//! Sparse residency of partially-resident textures: the shared types and names every piece of the mechanism uses (DRAFT-B, piece prtb0skel).
//!
//! Types only, no behaviour: nothing in the engine builds, reads or binds any of them yet (`Entry::sparse` is None for every image). The pieces
//! that follow fill them: the device facts (`SparseOffer`, `FormatSparse`), the residency units of an image (`Unit`, `Tail`, `Residency`), the
//! page binds (`BindList`, `SparseBinds`) and the game's map and unmap calls (`MapEvent`).
//!
//! Native standard: Vulkan sparse residency as the spec defines it, driven by the game's own map and unmap calls. A device fact enters only as
//! what the device reports (`SparseOffer` is filled from the reported features, properties and queue families, never from a card, vendor or
//! driver); an image the device cannot make sparse takes a named dense route, and a read of a non-resident region is given the value the device
//! gives (`residencyNonResidentStrict`), never computed by the engine and never refused. No shader zero texel, no per-fetch layer check, no GPU
//! readback to decide a bind.
//!
//! Sources, quoted from the Vulkan specification (Sparse Resources, `VkPhysicalDeviceSparseProperties`, `VkSparseImageFormatProperties`,
//! `VkSparseImageMemoryRequirements`, `vkQueueBindSparse`):
//! - `residencyNonResidentStrict`: "access to non-resident regions of resources will be guaranteed to return values as if the resource was
//!   populated with 0" (writes to non-resident regions are discarded).
//! - `residencyStandard2DBlockShape`: the device "will access all single-sample 2D sparse resources using the standard sparse image block shapes".
//! - `VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT`: "the image uses a single mip tail region for all array layers".
//! - `VK_SPARSE_IMAGE_FORMAT_ALIGNED_MIP_SIZE_BIT`: the mip tail begins at "the first mip level whose dimensions are not integer multiples" of the
//!   sparse image block's dimensions.
//! - `VK_SPARSE_IMAGE_FORMAT_NONSTANDARD_BLOCK_SIZE_BIT`: "the image uses non-standard sparse image block dimensions".
//! - `imageMipTailFirstLod`: "the first mip level at which image subresources are included in the mip tail region"; `imageMipTailSize`: the
//!   size of the whole tail with SINGLE_MIPTAIL, "otherwise ... the mip tail of a single array layer"; `imageMipTailOffset`: "the opaque memory
//!   offset used with VkSparseImageOpaqueMemoryBindInfo to bind the mip tail region(s)"; `imageMipTailStride`: "the offset stride between each
//!   array-layer's mip tail" when SINGLE_MIPTAIL is not set.
//! - `vkQueueBindSparse` orders binds with other queue work only through semaphores; this module's [`SparseBinds::queue`] hands back the value of
//!   the bind's timeline semaphore for that reason.
//!
//! Per-frame cost of this piece: none (types and names; no code runs).

#![allow(dead_code)]

pub mod attempt;
#[cfg(test)]
pub(crate) use attempt::fiximgc_witnesses as fiximgc_attempt_witnesses;
pub mod bind;
pub mod make;
pub mod offer;
pub mod pool;
pub mod units;

use ash::vk;

pub mod dense;
pub(super) mod depth_remap;
pub mod feed;
pub mod host;
mod pictures;
pub mod remap;

#[cfg(test)]
pub(super) fn wifimg_fence_witnesses(witnesses: &mut crate::gpu::native_frame::issue::allwhy::what_if::wifimg::fence::Witnesses) {
    attempt::tests::wifimg_fence_sparse_creation_witnesses(witnesses);
    feed::tests::wifimg_fence_feed_witnesses(witnesses);
    remap::tests::wifimg_fence_layout_proof_checks_the_held_layer_count_and_layout(witnesses);
    remap::tests::wifimg_fence_queue_domain_covers_every_plane_combination(witnesses);
    depth_remap::tests::wifimg_fence_htile_and_refused_regions_witnesses(witnesses);
}

/// Names an image's sparse record (`Entry::sparse`). Handed out by the piece that creates sparse images (prtb2make); a plain index, never reused in a store's life.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SparseId(pub u32);

/// What the device offers for sparse images, as the device reports it (`VkPhysicalDeviceFeatures`, `VkPhysicalDeviceSparseProperties`, the queue
/// families). The default is a device that offers nothing sparse (every image keeps today's dense creation). Filled by [`offer::offer_of`] from the
/// reported values only; no card, vendor or driver key (owner G372). The features are enabled at device creation when the offer is usable
/// ([`SparseOffer::usable`]); an image asks [`SparseOffer::fallback`] first and takes the named dense route when it answers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SparseOffer {
    /// `VkPhysicalDeviceFeatures::sparseBinding`: `vkQueueBindSparse` and `VK_IMAGE_CREATE_SPARSE_BINDING_BIT` may be used.
    pub binding: bool,
    /// `sparseResidencyImage2D` (`VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT` on a single-sample 2D image; `sparseResidencyImage3D` is [`SparseOffer::image3d`]).
    pub image2d: bool,
    /// `sparseResidencyImage3D`.
    pub image3d: bool,
    /// `sparseResidency2Samples`: sparse residency on 2-sample 2D images.
    pub samples2: bool,
    /// `sparseResidency4Samples`.
    pub samples4: bool,
    /// `sparseResidency8Samples`.
    pub samples8: bool,
    /// `sparseResidency16Samples`.
    pub samples16: bool,
    /// `VkPhysicalDeviceSparseProperties::residencyNonResidentStrict`.
    pub strict: bool,
    /// `VkPhysicalDeviceSparseProperties::residencyStandard2DBlockShape` (single-sample 2D images use the standard block shapes).
    pub std2d_shape: bool,
    /// `VkPhysicalDeviceSparseProperties::residencyStandard2DMultisampleBlockShape` (multisample 2D images).
    pub std2d_ms_shape: bool,
    /// `VkPhysicalDeviceSparseProperties::residencyStandard3DBlockShape` (3D images).
    pub std3d_shape: bool,
    /// The queue family of the queue that binds (one with `VK_QUEUE_SPARSE_BINDING_BIT`), None when no family has it.
    pub queue_family: Option<u32>,
}

/// What `vkGetPhysicalDeviceSparseImageFormatProperties` and `vkGetImageSparseMemoryRequirements` say of one (format, usage, flags) of a sparse
/// image: the block shape in texels, the format flags and the mip tail. Taken from the two structures' members as they are named in the spec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormatSparse {
    /// `VkSparseImageFormatProperties::imageGranularity`: the sparse image block's width, height and depth in texels.
    pub granularity: [u32; 3],
    /// `VkSparseImageFormatProperties::flags` (`SINGLE_MIPTAIL`, `ALIGNED_MIP_SIZE`, `NONSTANDARD_BLOCK_SIZE`).
    pub flags: vk::SparseImageFormatFlags,
    /// `VkSparseImageMemoryRequirements::imageMipTailFirstLod`.
    pub first_tail_lod: u32,
    /// `VkSparseImageMemoryRequirements::imageMipTailSize` (bytes; the whole tail with SINGLE_MIPTAIL, else one layer's tail).
    pub tail_size: u64,
    /// `VkSparseImageMemoryRequirements::imageMipTailOffset` (the opaque memory offset of the first tail).
    pub tail_offset: u64,
    /// `VkSparseImageMemoryRequirements::imageMipTailStride` (the offset between layers' tails; poison with SINGLE_MIPTAIL, so only read without it).
    pub tail_stride: u64,
}

impl FormatSparse {
    /// The format has one mip tail for all array layers (`VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT`).
    pub fn single_miptail(&self) -> bool {
        self.flags.contains(vk::SparseImageFormatFlags::SINGLE_MIPTAIL)
    }
    /// The first level whose dimensions are not whole blocks begins the tail (`ALIGNED_MIP_SIZE_BIT`).
    pub fn aligned_mip_size(&self) -> bool {
        self.flags.contains(vk::SparseImageFormatFlags::ALIGNED_MIP_SIZE)
    }
    /// The block shape is not the standard one for the format (`NONSTANDARD_BLOCK_SIZE_BIT`).
    pub fn nonstandard_block(&self) -> bool {
        self.flags.contains(vk::SparseImageFormatFlags::NONSTANDARD_BLOCK_SIZE)
    }
    /// The offset of layer `layer`'s mip tail: `imageMipTailOffset + layer * imageMipTailStride`; with SINGLE_MIPTAIL there is one tail, at the offset. None on overflow.
    pub fn tail_offset_of(&self, layer: u32) -> Option<u64> {
        if self.single_miptail() {
            return Some(self.tail_offset);
        }
        u64::from(layer).checked_mul(self.tail_stride).and_then(|d| self.tail_offset.checked_add(d))
    }
}

/// One residency unit below the mip tail: level `level` of array layer `layer`, whole (`block` None: the level is one unit), or one sparse image
/// block of it at block coordinates (x, y) (`block` Some: per-block residency). `slab` is the block's coordinate along the depth of a 3D image (the
/// z block, `imageGranularity.depth` slices each); it is 0 for every unit of a 2D image and for a whole-level unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Unit {
    pub layer: u32,
    pub level: u32,
    pub block: Option<(u32, u32)>,
    pub slab: u32,
}

/// The mip tail of array layer `layer` (all levels from `imageMipTailFirstLod`): one unit, bound through the opaque memory bind. With
/// SINGLE_MIPTAIL there is one tail whatever the layer (`layer` 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Tail {
    pub layer: u32,
}

/// A unit of either kind, as a bind names it. `Unit` and `Tail` are the image's first requirements entry (`offer::AspectSparse::primary`: the colour, or the
/// depth, or the depth and stencil together when the device reports one shared entry). The other three exist only for an image whose requirements have more
/// entries (`vkGetImageSparseMemoryRequirements` "one entry per aspect"): `Stencil` and `StencilTail` the stencil aspect's own entry (a device that splits depth
/// from stencil), `Meta` the metadata aspect's mip tail region (bound with `VK_SPARSE_MEMORY_BIND_METADATA_BIT`, never from the game's map).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Part {
    Unit(Unit),
    Tail(Tail),
    /// A unit of the stencil aspect's own entry.
    Stencil(Unit),
    /// The mip tail of the stencil aspect's own entry.
    StencilTail(Tail),
    /// The metadata aspect's mip tail region (`layer` 0 with SINGLE_MIPTAIL, else one per array layer).
    Meta(Tail),
}

/// Whether a unit holds memory, by the game's own map state of its guest bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Residency {
    /// Bound to pages; its texels come from the upload path.
    Resident,
    /// Unbound: a read gives the device's value for a non-resident region (the ledger cell `Layer::DeviceValue`), never uploaded.
    NonResident,
}

/// A place in the engine's sparse page pool: chunk number and byte offset in that chunk. The size of a bind is the unit's own (the pool piece, prtb3bind, owns the chunk layout).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PageRef {
    pub chunk: u32,
    pub offset: u64,
}

/// The binds one change set asks of one image: `(part, Some(pages))` binds the part to pages, `(part, None)` unbinds it (Vulkan: a bind with a null memory handle).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BindList(pub Vec<(Part, Option<PageRef>)>);

impl BindList {
    pub fn bind(&mut self, part: Part, pages: PageRef) {
        self.0.push((part, Some(pages)));
    }
    pub fn unbind(&mut self, part: Part) {
        self.0.push((part, None));
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// One change of the game's own memory map, as the kernel's change log gives it: the map generation after it (`mem::MAP_GEN`; named `map_gen` because `gen` is a reserved word in edition 2024) and the guest
/// byte range `start..end` it mapped or unmapped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MapEvent {
    pub map_gen: u64,
    pub start: u64,
    pub end: u64,
}

/// Where sparse binds go. One call queues the binds of one image for the next `vkQueueBindSparse` batch and returns the value of the bind
/// timeline semaphore that batch will signal: later submissions that touch the image wait that value (Vulkan orders a bind and queue work only
/// by semaphores). Nothing on the CPU waits for a bind. Implemented by prtb3bind; a test double records the lists.
pub trait SparseBinds {
    fn queue(&mut self, image: vk::Image, list: BindList) -> u64;
    /// The same, with the refusal by name (`prt_page_pool_full` and the others of `images::name`, or the spine's stop name) for a caller that sends an
    /// image to the dense fallback. The default cannot refuse (a test double). A binder's `queue` returns 0, "nothing to wait", on a refusal.
    fn try_queue(&mut self, image: vk::Image, list: BindList) -> Result<u64, &'static str> {
        Ok(self.queue(image, list))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A recording double: the lists it was given and the values it handed back.
    #[derive(Default)]
    struct Rec {
        lists: Vec<(vk::Image, BindList)>,
    }
    impl SparseBinds for Rec {
        fn queue(&mut self, image: vk::Image, list: BindList) -> u64 {
            self.lists.push((image, list));
            self.lists.len() as u64
        }
    }

    #[test]
    fn a_default_offer_offers_nothing_sparse() {
        let o = SparseOffer::default();
        assert_eq!((o.binding, o.image2d, o.image3d, o.strict, o.std2d_shape, o.queue_family), (false, false, false, false, false, None));
    }

    fn fs(flags: vk::SparseImageFormatFlags) -> FormatSparse {
        FormatSparse { granularity: [128, 64, 1], flags, first_tail_lod: 3, tail_size: 0x10000, tail_offset: 0x4_0000, tail_stride: 0x2_0000 }
    }

    #[test]
    fn format_flags_read_each_bit_alone_and_together() {
        let none = fs(vk::SparseImageFormatFlags::empty());
        assert_eq!((none.single_miptail(), none.aligned_mip_size(), none.nonstandard_block()), (false, false, false));
        assert!(fs(vk::SparseImageFormatFlags::SINGLE_MIPTAIL).single_miptail());
        assert!(fs(vk::SparseImageFormatFlags::ALIGNED_MIP_SIZE).aligned_mip_size());
        assert!(fs(vk::SparseImageFormatFlags::NONSTANDARD_BLOCK_SIZE).nonstandard_block());
        let all = fs(vk::SparseImageFormatFlags::SINGLE_MIPTAIL | vk::SparseImageFormatFlags::ALIGNED_MIP_SIZE | vk::SparseImageFormatFlags::NONSTANDARD_BLOCK_SIZE);
        assert_eq!((all.single_miptail(), all.aligned_mip_size(), all.nonstandard_block()), (true, true, true));
        assert!(!fs(vk::SparseImageFormatFlags::ALIGNED_MIP_SIZE).single_miptail());
    }

    #[test]
    fn tail_offsets_follow_the_stride_unless_the_tail_is_single() {
        let per_layer = fs(vk::SparseImageFormatFlags::empty());
        assert_eq!((per_layer.tail_offset_of(0), per_layer.tail_offset_of(1), per_layer.tail_offset_of(5)), (Some(0x4_0000), Some(0x6_0000), Some(0xE_0000)));
        let single = fs(vk::SparseImageFormatFlags::SINGLE_MIPTAIL);
        assert_eq!((single.tail_offset_of(0), single.tail_offset_of(7)), (Some(0x4_0000), Some(0x4_0000)), "the stride is poison with SINGLE_MIPTAIL: never read");
        let huge = FormatSparse { tail_stride: u64::MAX, ..per_layer };
        assert_eq!((huge.tail_offset_of(0), huge.tail_offset_of(2)), (Some(0x4_0000), None), "overflow is None, not a wrapped offset");
    }

    #[test]
    fn a_bind_list_holds_binds_and_unbinds_in_order_and_the_binder_hands_back_values() {
        let mut l = BindList::default();
        assert!(l.is_empty());
        let u = Part::Unit(Unit { layer: 2, level: 1, block: Some((3, 4)), slab: 0 });
        let t = Part::Tail(Tail { layer: 2 });
        l.bind(u, PageRef { chunk: 0, offset: 0x1_0000 });
        l.unbind(t);
        assert_eq!(l.0, vec![(u, Some(PageRef { chunk: 0, offset: 0x1_0000 })), (t, None)]);
        let mut rec = Rec::default();
        let b: &mut dyn SparseBinds = &mut rec;
        assert_eq!((b.queue(vk::Image::null(), l.clone()), b.queue(vk::Image::null(), BindList::default())), (1, 2));
        assert_eq!(rec.lists[0].1, l);
        assert!(rec.lists[1].1.is_empty());
    }

    #[test]
    fn the_value_types_order_and_compare_by_field() {
        assert!(Unit { layer: 0, level: 5, block: None, slab: 0 } < Unit { layer: 1, level: 0, block: None, slab: 0 });
        assert!(Unit { layer: 0, level: 0, block: None, slab: 0 } < Unit { layer: 0, level: 0, block: Some((0, 0)), slab: 0 });
        assert_ne!(Residency::Resident, Residency::NonResident);
        assert_eq!(MapEvent { map_gen: 3, start: 0x1000, end: 0x2000 }, MapEvent { map_gen: 3, start: 0x1000, end: 0x2000 });
        assert_ne!(Part::Tail(Tail { layer: 0 }), Part::Unit(Unit { layer: 0, level: 0, block: None, slab: 0 }));
        assert!(Unit { layer: 0, level: 0, block: Some((9, 9)), slab: 0 } < Unit { layer: 0, level: 0, block: Some((9, 9)), slab: 1 }, "the z block orders last");
    }

    /// The ten names are the census names of DRAFT-B, exactly, and the one the join added (`prt_layout_unavailable`, a named plain case).
    #[test]
    fn the_sparse_names_are_the_drafts_ten() {
        assert_eq!(super::super::name::PRT_LAYOUT_UNAVAILABLE, "prt_layout_unavailable");
        assert!(!super::dense::FALLBACKS.contains(&super::super::name::PRT_LAYOUT_UNAVAILABLE), "a note, not a fallback");
        use super::super::name;
        assert_eq!(
            [name::PRT_NONRESIDENT_DEVICE_VALUE, name::PRT_DEVICE_NOT_STRICT, name::PRT_SPARSE_UNSUPPORTED, name::PRT_SPARSE_FORMAT_UNSUPPORTED, name::PRT_SPARSE_NO_QUEUE, name::PRT_SPARSE_SINGLE_MIPTAIL, name::PRT_BIND_GRANULARITY, name::PRT_PAGE_POOL_FULL, name::PRT_REPLAY_MAP_CHANGE, name::PRT_CHANGE_LOG_OVERFLOW],
            ["prt_nonresident_device_value", "prt_device_not_strict", "prt_sparse_unsupported", "prt_sparse_format_unsupported", "prt_sparse_no_queue", "prt_sparse_single_miptail", "prt_bind_granularity", "prt_page_pool_full", "prt_replay_map_change", "prt_change_log_overflow"]
        );
    }
}
