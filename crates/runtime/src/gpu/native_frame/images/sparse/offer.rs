//! The device facts of sparse residency (DRAFT-B, piece prtb1dev): what the device offers, as the device reports it, and the named dense
//! fallback an image takes when it does not offer enough. Pure: every function here takes a report (the values Vulkan returned) and answers;
//! the device code (`gpu/vk/mod.rs`) only fills the report and acts on the answers. No card, vendor, driver or program key (owner G372): a
//! made-up report is a device, and the tests below are made-up reports.
//!
//! Sources (Vulkan specification, Sparse Resources; each quoted or restated where it is used):
//! - `sparseBinding`: resource memory can be managed at opaque sparse block level; with the feature not enabled, no `VK_*_CREATE_SPARSE_*`
//!   flag may be used.
//! - `sparseResidencyImage2D`: partially resident 2D images with 1 sample per pixel; `sparseResidencyImage3D`: 3D images;
//!   `sparseResidency2Samples`, `4Samples`, `8Samples`, `16Samples`: 2D images with that many samples per pixel. With the matching feature
//!   not enabled the image must not be created with `VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT`.
//! - `VkPhysicalDeviceSparseProperties::residencyNonResidentStrict`: "access to non-resident regions of resources will be guaranteed to return
//!   values as if the resource was populated with 0"; with it false the value is undefined. `residencyStandard2DBlockShape`,
//!   `residencyStandard2DMultisampleBlockShape`, `residencyStandard3DBlockShape`: the device uses the standard sparse image block shapes for
//!   that kind of image.
//! - `VK_QUEUE_SPARSE_BINDING_BIT`: the queue family supports sparse binding operations (`vkQueueBindSparse` is called on a queue of such a
//!   family).
//! - `vkGetPhysicalDeviceImageFormatProperties2` with the `SPARSE_BINDING` and `SPARSE_RESIDENCY` create flags: fails with
//!   `VK_ERROR_FORMAT_NOT_SUPPORTED` for a format, type, tiling, usage and flags the device cannot make a sparse image of.
//! - `vkGetPhysicalDeviceSparseImageFormatProperties2` (`VkPhysicalDeviceSparseImageFormatInfo2`: format, type, samples, usage, tiling):
//!   one `VkSparseImageFormatProperties` (aspect mask, `imageGranularity`, flags) per aspect; no entries when the combination is not
//!   supported for sparse images. `vkGetImageSparseMemoryRequirements2`: one `VkSparseImageMemoryRequirements` per aspect (the same format
//!   properties plus `imageMipTailFirstLod`, `imageMipTailSize`, `imageMipTailOffset`, `imageMipTailStride`); the `VK_IMAGE_ASPECT_METADATA_BIT`
//!   entry is the image's sparse metadata, which must also be bound.
//!
//! Per-frame cost: none. One query pair per new (format, type, samples, usage, flags), once each ([`SparseMemo`]); the offer is read at image
//! creation (a few bool tests).

use super::{FormatSparse, SparseOffer};
use crate::gpu::native_frame::images::name;
use ash::vk;
use rdna::seal::{Evaluation, EvaluationPolicy, Off};
use std::collections::HashMap;
use std::hash::Hash;

/// One queue family as the device reports it (`VkQueueFamilyProperties`): its flags and how many queues it has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseFamily {
    pub flags: vk::QueueFlags,
    pub count: u32,
}

/// The values the device reports that sparse residency depends on: the sparse features, the sparse properties, the queue families and the main (graphics) family's index.
/// The default reports nothing sparse and no family.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SparseReport {
    pub binding: bool,
    pub image2d: bool,
    pub image3d: bool,
    pub samples2: bool,
    pub samples4: bool,
    pub samples8: bool,
    pub samples16: bool,
    pub strict: bool,
    pub std2d_shape: bool,
    pub std2d_ms_shape: bool,
    pub std3d_shape: bool,
    /// Index of the main queue's family (the graphics and compute family the engine's frames run on).
    pub main_family: u32,
    /// Every queue family, in the device's order (the index is the family index).
    pub families: Vec<SparseFamily>,
}

impl SparseReport {
    /// The report of a real device: its core features, its sparse properties and its queue families (what `vkGetPhysicalDeviceFeatures`,
    /// `VkPhysicalDeviceProperties::sparseProperties` and `vkGetPhysicalDeviceQueueFamilyProperties` returned).
    pub fn from_vk(features: &vk::PhysicalDeviceFeatures, props: &vk::PhysicalDeviceSparseProperties, families: &[vk::QueueFamilyProperties], main_family: u32) -> Self {
        SparseReport {
            binding: features.sparse_binding != 0,
            image2d: features.sparse_residency_image2_d != 0,
            image3d: features.sparse_residency_image3_d != 0,
            samples2: features.sparse_residency2_samples != 0,
            samples4: features.sparse_residency4_samples != 0,
            samples8: features.sparse_residency8_samples != 0,
            samples16: features.sparse_residency16_samples != 0,
            strict: props.residency_non_resident_strict != 0,
            std2d_shape: props.residency_standard2_d_block_shape != 0,
            std2d_ms_shape: props.residency_standard2_d_multisample_block_shape != 0,
            std3d_shape: props.residency_standard3_d_block_shape != 0,
            main_family,
            families: families.iter().map(|f| SparseFamily { flags: f.queue_flags, count: f.queue_count }).collect(),
        }
    }
}

/// The family whose queue binds sparse memory: the main family when it has `VK_QUEUE_SPARSE_BINDING_BIT` (and a queue), else the first
/// family that has it (and a queue), else None.
pub fn pick_queue_family(main_family: u32, families: &[SparseFamily]) -> Option<u32> {
    let has = |f: &SparseFamily| f.count > 0 && f.flags.contains(vk::QueueFlags::SPARSE_BINDING);
    if families.get(main_family as usize).is_some_and(has) {
        return Some(main_family);
    }
    families.iter().position(has).map(|i| i as u32)
}

/// The offer of a report: each fact as the device reports it, and the family that binds ([`pick_queue_family`]).
pub fn offer_of(r: &SparseReport) -> SparseOffer {
    SparseOffer {
        binding: r.binding,
        image2d: r.image2d,
        image3d: r.image3d,
        samples2: r.samples2,
        samples4: r.samples4,
        samples8: r.samples8,
        samples16: r.samples16,
        strict: r.strict,
        std2d_shape: r.std2d_shape,
        std2d_ms_shape: r.std2d_ms_shape,
        std3d_shape: r.std3d_shape,
        queue_family: pick_queue_family(r.main_family, &r.families),
    }
}

/// The kind of sparse image an image would be: the feature that allows `VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT` on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageKind {
    /// A 2D image with 1 sample per pixel (`sparseResidencyImage2D`).
    Image2D,
    /// A 3D image (`sparseResidencyImage3D`).
    Image3D,
    /// A 2D image with 2, 4, 8 or 16 samples per pixel (`sparseResidency2Samples` ... `16Samples`).
    Msaa(u32),
}

/// The kind of an image of this type and sample count. Vulkan has no sparse residency feature for 1D images, for a 3D image with more than one
/// sample, or for 32 and 64 samples: those are `prt_sparse_unsupported`.
pub fn kind_of(ty: vk::ImageType, samples: vk::SampleCountFlags) -> Result<ImageKind, &'static str> {
    match (ty, samples) {
        (vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_1) => Ok(ImageKind::Image2D),
        (vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_2) => Ok(ImageKind::Msaa(2)),
        (vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_4) => Ok(ImageKind::Msaa(4)),
        (vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_8) => Ok(ImageKind::Msaa(8)),
        (vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_16) => Ok(ImageKind::Msaa(16)),
        (vk::ImageType::TYPE_3D, vk::SampleCountFlags::TYPE_1) => Ok(ImageKind::Image3D),
        _ => Err(name::PRT_SPARSE_UNSUPPORTED),
    }
}

/// The sparse features the device is created with (all false: nothing sparse is asked of the device, every other creation input unchanged).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SparseEnable {
    pub binding: bool,
    pub image2d: bool,
    pub image3d: bool,
    pub samples2: bool,
    pub samples4: bool,
    pub samples8: bool,
    pub samples16: bool,
}

impl SparseOffer {
    /// The offer holds what any sparse image needs: sparse binding, a family with a queue that binds, `residencyNonResidentStrict`, and at
    /// least one residency feature. When false the device is created without any sparse image feature and without a queue for it.
    pub fn usable(&self) -> bool {
        self.binding && self.queue_family.is_some() && self.strict && (self.image2d || self.image3d || self.samples2 || self.samples4 || self.samples8 || self.samples16)
    }

    /// The sparse features to enable at device creation: each one the device offers, when the offer is usable; none otherwise.
    pub fn enable(&self) -> SparseEnable {
        if !self.usable() {
            return SparseEnable::default();
        }
        SparseEnable { binding: true, image2d: self.image2d, image3d: self.image3d, samples2: self.samples2, samples4: self.samples4, samples8: self.samples8, samples16: self.samples16 }
    }

    fn offers_kind(&self, kind: ImageKind) -> bool {
        match kind {
            ImageKind::Image2D => self.image2d,
            ImageKind::Image3D => self.image3d,
            ImageKind::Msaa(2) => self.samples2,
            ImageKind::Msaa(4) => self.samples4,
            ImageKind::Msaa(8) => self.samples8,
            ImageKind::Msaa(16) => self.samples16,
            ImageKind::Msaa(_) => false,
        }
    }

    /// Why an image of this kind cannot be made sparse on this device, as a census name; None when it can (route B). Checked in order: no
    /// `sparseBinding` or no residency feature for the kind (`prt_sparse_unsupported`), no family with `VK_QUEUE_SPARSE_BINDING_BIT`
    /// (`prt_sparse_no_queue`), `residencyNonResidentStrict` false (`prt_device_not_strict`: the value of a non-resident read is undefined).
    /// Each answer sends the image to the dense route (route C); none refuses a read.
    pub fn fallback(&self, kind: ImageKind) -> Option<&'static str> {
        if !self.binding || !self.offers_kind(kind) {
            return Some(name::PRT_SPARSE_UNSUPPORTED);
        }
        if self.queue_family.is_none() {
            return Some(name::PRT_SPARSE_NO_QUEUE);
        }
        if !self.strict {
            return Some(name::PRT_DEVICE_NOT_STRICT);
        }
        None
    }

    /// The device uses the standard sparse image block shapes for this kind of image (`residencyStandard2DBlockShape`,
    /// `residencyStandard2DMultisampleBlockShape`, `residencyStandard3DBlockShape`) and the format's own entry has no
    /// `NONSTANDARD_BLOCK_SIZE` flag: the block is the standard one of the format.
    pub fn standard_block(&self, kind: ImageKind, format: &FormatSparse) -> bool {
        let shape = match kind {
            ImageKind::Image2D => self.std2d_shape,
            ImageKind::Image3D => self.std3d_shape,
            ImageKind::Msaa(_) => self.std2d_ms_shape,
        };
        shape && !format.nonstandard_block()
    }
}

/// Where the sparse binds go, as a plan for device creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueuePlan {
    /// The main queue (the main family has the flag): binds take the main queue's lock.
    Main,
    /// The copy queue's family has the flag: binds take the copy queue's lock.
    Copy,
    /// The compute queue's family has the flag: binds take the compute queue's lock.
    Compute,
    /// Another family: one queue of it is created with the device.
    New(u32),
}

/// Where binds go for an offer: None when the offer is not usable (nothing is created for it); else the main queue, or the queue the engine
/// already creates in that family, or one new queue in that family. `copy` and `compute` are the families of the engine's copy and compute queues.
pub fn plan_queue(offer: &SparseOffer, main_family: u32, copy: Option<u32>, compute: Option<u32>) -> Option<QueuePlan> {
    if !offer.usable() {
        return None;
    }
    let f = offer.queue_family?;
    Some(if f == main_family {
        QueuePlan::Main
    } else if copy == Some(f) {
        QueuePlan::Copy
    } else if compute == Some(f) {
        QueuePlan::Compute
    } else {
        QueuePlan::New(f)
    })
}

/// One entry of `VkSparseImageFormatProperties` (from the physical-device query), per aspect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormatEntry {
    pub aspect: vk::ImageAspectFlags,
    pub granularity: [u32; 3],
    pub flags: vk::SparseImageFormatFlags,
}

impl FormatEntry {
    pub fn from_vk(p: &vk::SparseImageFormatProperties) -> Self {
        FormatEntry { aspect: p.aspect_mask, granularity: [p.image_granularity.width, p.image_granularity.height, p.image_granularity.depth], flags: p.flags }
    }
}

/// One entry of `VkSparseImageMemoryRequirements` (from an image), per aspect: its format properties and the mip tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReqEntry {
    pub format: FormatEntry,
    pub first_tail_lod: u32,
    pub tail_size: u64,
    pub tail_offset: u64,
    pub tail_stride: u64,
}

impl ReqEntry {
    pub fn from_vk(r: &vk::SparseImageMemoryRequirements) -> Self {
        ReqEntry { format: FormatEntry::from_vk(&r.format_properties), first_tail_lod: r.image_mip_tail_first_lod, tail_size: r.image_mip_tail_size, tail_offset: r.image_mip_tail_offset, tail_stride: r.image_mip_tail_stride }
    }
}

/// Whether the physical-device format query `props` offers the aspect and block shape of an image's requirement entry `f`: the feature gate.
///
/// The query is a gate, not the source of the image's flags. The flags of an entry describe how one image's mip levels lie: "`VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT`
/// specifies that the image uses a single mip tail region for all array layers", "`VK_SPARSE_IMAGE_FORMAT_ALIGNED_MIP_SIZE_BIT` ... specifies that the first mip level whose
/// dimensions are not integer multiples of the corresponding dimensions of the sparse image block begins the mip tail region" (Vulkan specification, `VkSparseImageFormatFlagBits`).
/// What the image's own `vkGetImageSparseMemoryRequirements` says of this image is what its mip tail does, so the flags are the image's (an image smaller than a block
/// can report `SINGLE_MIPTAIL` where the format's query reports none). The aspect and the `imageGranularity` block must be the query's: a block shape the query does not
/// offer for the aspect is a disagreement, not a flag difference. Pure, no card key.
fn query_offers(props: &[FormatEntry], f: &FormatEntry) -> bool {
    props.iter().any(|p| p.aspect == f.aspect && p.granularity == f.granularity)
}

/// The sparse description of an image's format: the block shape, the format flags and the mip tail, taken from the device's own entries
/// (the physical-device format entries `props` as the gate and the image's requirements `reqs` as the facts of the image).
///
/// The shape is the entry's (`imageGranularity`), whether or not it is the standard one (`NONSTANDARD_BLOCK_SIZE` is kept in the flags). The flags are the
/// image's own per-image flags ([`query_offers`]), whatever the format query's flags say.
/// Refused by `prt_sparse_format_unsupported` (the dense route): no format entry or no requirement entry; a requirement whose aspect or block shape
/// the physical-device query did not give; a zero block dimension; a `METADATA` aspect (the image's sparse
/// metadata would have to be bound too, which `FormatSparse` does not carry); more than one image aspect (depth with stencil: `FormatSparse` holds
/// one aspect's mip tail).
pub fn format_sparse(props: &[FormatEntry], reqs: &[ReqEntry]) -> Result<FormatSparse, &'static str> {
    let no = Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED);
    if props.is_empty() || reqs.is_empty() {
        return no;
    }
    if reqs.iter().any(|r| r.format.aspect.contains(vk::ImageAspectFlags::METADATA)) {
        return no;
    }
    if reqs.len() != 1 {
        return no;
    }
    let r = &reqs[0];
    if !query_offers(props, &r.format) {
        return no;
    }
    if r.format.granularity.contains(&0) {
        return no;
    }
    Ok(FormatSparse { granularity: r.format.granularity, flags: r.format.flags, first_tail_lod: r.first_tail_lod, tail_size: r.tail_size, tail_offset: r.tail_offset, tail_stride: r.tail_stride })
}

/// One entry of an image's requirements as the first-entry facts of [`FormatSparse`] plus the aspects the entry names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneSparse {
    /// The entry's `aspectMask`.
    pub aspect: vk::ImageAspectFlags,
    pub fs: FormatSparse,
}

/// The sparse description of an image of every aspect: one [`PlaneSparse`] per entry of the image's own aspects, and the metadata aspect's tail.
///
/// `vkGetImageSparseMemoryRequirements` returns one entry for each aspect the implementation separates: a colour image one entry (`COLOR`); a depth image
/// one (`DEPTH`); a depth and stencil image either one entry whose `aspectMask` is `DEPTH | STENCIL` (the two share their blocks) or two ("depth/stencil
/// images where the implementation separates ... The depth and stencil data planes each have unique VkSparseImageFormatProperties data"); and any image
/// may have one more entry, `METADATA`, the image's sparse metadata ("All metadata must be bound prior to device use of the sparse image").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AspectSparse {
    /// The entry of the colour or depth aspect (the depth and stencil entry when shared; the stencil entry of a stencil-only format).
    pub primary: PlaneSparse,
    /// The stencil aspect's own entry, when the device reports depth and stencil as two.
    pub stencil: Option<PlaneSparse>,
    /// The metadata aspect's entry; None when the device reports none or reports a tail of no bytes (nothing to bind).
    pub meta: Option<FormatSparse>,
}

impl AspectSparse {
    /// One shared entry names depth and stencil: a block holds both aspects.
    pub fn shared_stencil(&self) -> bool {
        self.primary.aspect.contains(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
    }
    /// The image has a stencil aspect beside its depth, under a shared or an own entry (a stencil-only format's one entry is its first entry).
    pub fn has_stencil(&self) -> bool {
        self.stencil.is_some() || self.shared_stencil()
    }
}

fn entry_sparse(r: &ReqEntry) -> FormatSparse {
    FormatSparse { granularity: r.format.granularity, flags: r.format.flags, first_tail_lod: r.first_tail_lod, tail_size: r.tail_size, tail_offset: r.tail_offset, tail_stride: r.tail_stride }
}

/// The sparse description of an image whose own aspects are `aspect`, from the device's entries for every aspect: the physical-device format entries
/// `props` and the image's requirements `reqs` (the query offers each entry's aspect and block, the flags are the image's: [`query_offers`]).
///
/// Taken: the entries that name the image's own aspects, each aspect in exactly one entry (colour; depth; depth and stencil in one entry or in two; stencil),
/// and at most one entry whose `aspectMask` is exactly `METADATA` (the image's own, not gated by the format query). Refused by `prt_sparse_format_unsupported` (the dense route): no entry; an entry the
/// physical-device query did not give; a zero block dimension; an entry with no aspect, or with `METADATA` beside another aspect; two metadata entries; an
/// aspect in two entries, or an aspect of the image in none, or an entry of an aspect the image does not have. Pure, no card key.
pub fn aspects_sparse(props: &[FormatEntry], reqs: &[ReqEntry], aspect: vk::ImageAspectFlags) -> Result<AspectSparse, &'static str> {
    take_sparse_aspects(&mut Evaluation::<Off>::off(), props, reqs, aspect)
}

#[inline]
pub(super) fn take_sparse_aspects<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, props: &[FormatEntry], reqs: &[ReqEntry], aspect: vk::ImageAspectFlags,
) -> Result<AspectSparse, &'static str> {
    let result = decide_sparse_aspects(evaluation, props, reqs, aspect);
    rdna::consume_decision!(P, evaluation, "image.sparse.requirements.consume", result)
}

fn decide_sparse_aspects<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, props: &[FormatEntry], reqs: &[ReqEntry], aspect: vk::ImageAspectFlags,
) -> Result<AspectSparse, &'static str> {
    let no = Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED);
    if props.is_empty() || reqs.is_empty() {
        return rdna::decide!(P, evaluation, "image.sparse.requirements.empty", no);
    }
    let mut own: Vec<PlaneSparse> = Vec::new();
    let mut meta: Option<FormatSparse> = None;
    for r in reqs {
        // The metadata aspect is the image's own (Vulkan specification, `vkGetPhysicalDeviceSparseImageFormatProperties`: the entries it returns are for "one set of
        // image aspects that are bound simultaneously" of depth, stencil and colour data, and its description names no metadata aspect): the format query does not
        // gate it, the image's requirement entry says whether and where the image has metadata. Every other aspect's block is offered by the query.
        let own_aspect = r.format.aspect != vk::ImageAspectFlags::METADATA;
        if (own_aspect && !query_offers(props, &r.format)) || r.format.granularity.contains(&0) || r.format.aspect.is_empty() {
            return rdna::decide!(P, evaluation, "image.sparse.requirements.unoffered_entry", no);
        }
        if r.format.aspect.contains(vk::ImageAspectFlags::METADATA) {
            if r.format.aspect != vk::ImageAspectFlags::METADATA || meta.is_some() {
                return rdna::decide!(P, evaluation, "image.sparse.requirements.metadata", no);
            }
            meta = Some(entry_sparse(r));
        } else {
            own.push(PlaneSparse { aspect: r.format.aspect, fs: entry_sparse(r) });
        }
    }
    let mut union = vk::ImageAspectFlags::empty();
    for e in &own {
        if union.intersects(e.aspect) {
            return rdna::decide!(P, evaluation, "image.sparse.requirements.repeated_aspect", no);
        }
        union |= e.aspect;
    }
    if union != aspect {
        return rdna::decide!(P, evaluation, "image.sparse.requirements.coverage", no);
    }
    let meta = meta.filter(|m| m.tail_size > 0);
    match own.as_slice() {
        [only] => rdna::decide!(P, evaluation, "image.sparse.requirements.primary",
            Ok(AspectSparse { primary: *only, stencil: None, meta })),
        [a, b] => {
            // Two entries: depth and stencil, in either order.
            let (d, s) = if a.aspect == vk::ImageAspectFlags::DEPTH { (a, b) } else { (b, a) };
            if d.aspect == vk::ImageAspectFlags::DEPTH && s.aspect == vk::ImageAspectFlags::STENCIL {
                rdna::decide!(P, evaluation, "image.sparse.requirements.split",
                    Ok(AspectSparse { primary: *d, stencil: Some(*s), meta }))
            } else {
                no
            }
        }
        _ => no,
    }
}

/// The answers of the format queries, kept per key so each query runs once. `V` is cloned out. The query is made under the caller's lock,
/// outside any frame loop (once per new key).
pub struct SparseMemo<K, V> {
    map: HashMap<K, Result<V, &'static str>>,
}

impl<K, V> Default for SparseMemo<K, V> {
    fn default() -> Self {
        SparseMemo { map: HashMap::new() }
    }
}

impl<K: Hash + Eq + Clone, V: Clone> SparseMemo<K, V> {
    /// The answer for `key`; `query` runs only the first time the key is asked (its Err is kept too).
    pub fn get_or_query(&mut self, key: &K, query: impl FnOnce(&K) -> Result<V, &'static str>) -> Result<V, &'static str> {
        if let Some(v) = self.map.get(key) {
            return v.clone();
        }
        let v = query(key);
        self.map.insert(key.clone(), v.clone());
        v
    }
}

/// The key of one format query: format, image type, samples, usage and create flags (raw Vulkan values).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FormatKey {
    pub format: i32,
    pub ty: i32,
    pub samples: u32,
    pub usage: u32,
    pub flags: u32,
}

impl FormatKey {
    pub fn new(format: vk::Format, ty: vk::ImageType, samples: vk::SampleCountFlags, usage: vk::ImageUsageFlags, flags: vk::ImageCreateFlags) -> Self {
        FormatKey { format: format.as_raw(), ty: ty.as_raw(), samples: samples.as_raw(), usage: usage.as_raw(), flags: flags.as_raw() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gfx() -> vk::QueueFlags {
        vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER
    }

    fn fam(flags: vk::QueueFlags, count: u32) -> SparseFamily {
        SparseFamily { flags, count }
    }

    /// A made-up device that offers everything, with the main family (0) carrying the sparse bit.
    fn all() -> SparseReport {
        SparseReport {
            binding: true,
            image2d: true,
            image3d: true,
            samples2: true,
            samples4: true,
            samples8: true,
            samples16: true,
            strict: true,
            std2d_shape: true,
            std2d_ms_shape: true,
            std3d_shape: true,
            main_family: 0,
            families: vec![fam(gfx() | vk::QueueFlags::SPARSE_BINDING, 16), fam(vk::QueueFlags::TRANSFER, 2)],
        }
    }

    #[test]
    fn a_device_that_offers_everything_offers_every_kind_on_the_main_family() {
        let o = offer_of(&all());
        assert_eq!(o.queue_family, Some(0));
        assert!(o.usable());
        for k in [ImageKind::Image2D, ImageKind::Image3D, ImageKind::Msaa(2), ImageKind::Msaa(4), ImageKind::Msaa(8), ImageKind::Msaa(16)] {
            assert_eq!(o.fallback(k), None, "{k:?}");
        }
        let e = o.enable();
        assert_eq!((e.binding, e.image2d, e.image3d, e.samples2, e.samples4, e.samples8, e.samples16), (true, true, true, true, true, true, true));
        assert_eq!((o.strict, o.std2d_shape, o.std2d_ms_shape, o.std3d_shape), (true, true, true, true));
    }

    #[test]
    fn strict_false_sends_every_kind_to_the_not_strict_name_and_enables_nothing() {
        let o = offer_of(&SparseReport { strict: false, ..all() });
        assert!(!o.usable());
        for k in [ImageKind::Image2D, ImageKind::Image3D, ImageKind::Msaa(4)] {
            assert_eq!(o.fallback(k), Some(name::PRT_DEVICE_NOT_STRICT));
        }
        assert_eq!(o.enable(), SparseEnable::default(), "a device that cannot give the strict value is asked for no sparse feature");
        assert_eq!(plan_queue(&o, 0, None, None), None);
    }

    #[test]
    fn no_image2d_is_unsupported_for_a_single_sample_image_only() {
        let o = offer_of(&SparseReport { image2d: false, ..all() });
        assert_eq!(o.fallback(ImageKind::Image2D), Some(name::PRT_SPARSE_UNSUPPORTED));
        assert_eq!(o.fallback(ImageKind::Image3D), None);
        assert_eq!(o.fallback(ImageKind::Msaa(2)), None);
        assert!(o.usable());
        assert!(!o.enable().image2d && o.enable().image3d, "only what the device offers is enabled");
    }

    #[test]
    fn each_msaa_count_needs_its_own_feature() {
        for (n, off) in [(2u32, SparseReport { samples2: false, ..all() }), (4, SparseReport { samples4: false, ..all() }), (8, SparseReport { samples8: false, ..all() }), (16, SparseReport { samples16: false, ..all() })] {
            let o = offer_of(&off);
            assert_eq!(o.fallback(ImageKind::Msaa(n)), Some(name::PRT_SPARSE_UNSUPPORTED), "{n} samples");
            for other in [2u32, 4, 8, 16].into_iter().filter(|&m| m != n) {
                assert_eq!(o.fallback(ImageKind::Msaa(other)), None, "{other} samples stay offered when {n} is not");
            }
        }
        assert_eq!(offer_of(&all()).fallback(ImageKind::Msaa(32)), Some(name::PRT_SPARSE_UNSUPPORTED), "Vulkan has no 32-sample sparse feature");
    }

    #[test]
    fn no_sparse_binding_at_all_is_unsupported_and_enables_nothing() {
        let o = offer_of(&SparseReport { binding: false, ..all() });
        assert_eq!(o.fallback(ImageKind::Image2D), Some(name::PRT_SPARSE_UNSUPPORTED));
        assert!(!o.usable());
        assert_eq!(o.enable(), SparseEnable::default());
    }

    #[test]
    fn no_family_with_the_sparse_bit_is_no_queue() {
        let o = offer_of(&SparseReport { families: vec![fam(gfx(), 16), fam(vk::QueueFlags::TRANSFER, 2)], ..all() });
        assert_eq!(o.queue_family, None);
        assert_eq!(o.fallback(ImageKind::Image2D), Some(name::PRT_SPARSE_NO_QUEUE));
        assert!(!o.usable());
        assert_eq!(o.enable(), SparseEnable::default());
        // A flagged family with no queue does not count either.
        let o = offer_of(&SparseReport { families: vec![fam(gfx(), 16), fam(vk::QueueFlags::SPARSE_BINDING | vk::QueueFlags::TRANSFER, 0)], ..all() });
        assert_eq!(o.queue_family, None);
        // No families at all.
        assert_eq!(offer_of(&SparseReport { families: vec![], ..all() }).queue_family, None);
    }

    #[test]
    fn the_flag_only_on_another_family_picks_that_family_and_plans_one_queue_there() {
        let r = SparseReport { families: vec![fam(gfx(), 16), fam(vk::QueueFlags::COMPUTE, 8), fam(vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING, 2)], ..all() };
        let o = offer_of(&r);
        assert_eq!(o.queue_family, Some(2));
        assert!(o.usable());
        assert_eq!(plan_queue(&o, 0, None, None), Some(QueuePlan::New(2)), "a queue of its own, made at device creation");
        assert_eq!(plan_queue(&o, 0, Some(2), None), Some(QueuePlan::Copy), "the engine's copy queue family: its queue is shared");
        assert_eq!(plan_queue(&o, 0, None, Some(2)), Some(QueuePlan::Compute));
    }

    #[test]
    fn the_main_family_wins_when_it_has_the_flag_even_if_another_has_it_first() {
        let r = SparseReport { main_family: 2, families: vec![fam(vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING, 2), fam(vk::QueueFlags::COMPUTE, 8), fam(gfx() | vk::QueueFlags::SPARSE_BINDING, 16)], ..all() };
        let o = offer_of(&r);
        assert_eq!(o.queue_family, Some(2));
        assert_eq!(plan_queue(&o, 2, Some(0), None), Some(QueuePlan::Main));
    }

    #[test]
    fn a_report_with_no_sparse_leaves_every_creation_input_as_it_was() {
        let none = SparseReport { families: vec![fam(gfx(), 16), fam(vk::QueueFlags::TRANSFER, 2)], ..SparseReport::default() };
        let o = offer_of(&none);
        assert_eq!(o, SparseOffer::default());
        assert_eq!(o.enable(), SparseEnable::default(), "no sparse feature is asked of the device");
        assert_eq!(plan_queue(&o, 0, Some(1), None), None, "no queue is created for sparse binds");
        for k in [ImageKind::Image2D, ImageKind::Image3D, ImageKind::Msaa(8)] {
            assert_eq!(o.fallback(k), Some(name::PRT_SPARSE_UNSUPPORTED));
        }
        // Sparse buffers alone (the old core's gate) change nothing for images either: binding without an image feature is not usable.
        let buf_only = offer_of(&SparseReport { image2d: false, image3d: false, samples2: false, samples4: false, samples8: false, samples16: false, ..all() });
        assert!(!buf_only.usable());
        assert_eq!(buf_only.enable(), SparseEnable::default());
    }

    #[test]
    fn the_report_of_a_real_device_reads_each_field() {
        let mut f = vk::PhysicalDeviceFeatures::default();
        f.sparse_binding = 1;
        f.sparse_residency_image2_d = 1;
        f.sparse_residency4_samples = 1;
        let mut p = vk::PhysicalDeviceSparseProperties::default();
        p.residency_non_resident_strict = 1;
        p.residency_standard3_d_block_shape = 1;
        let fams = [vk::QueueFamilyProperties { queue_flags: gfx() | vk::QueueFlags::SPARSE_BINDING, queue_count: 4, ..Default::default() }];
        let r = SparseReport::from_vk(&f, &p, &fams, 0);
        assert_eq!((r.binding, r.image2d, r.image3d, r.samples2, r.samples4, r.samples8, r.samples16), (true, true, false, false, true, false, false));
        assert_eq!((r.strict, r.std2d_shape, r.std2d_ms_shape, r.std3d_shape), (true, false, false, true));
        assert_eq!(r.families, vec![fam(gfx() | vk::QueueFlags::SPARSE_BINDING, 4)]);
        let o = offer_of(&r);
        assert!(o.usable() && o.fallback(ImageKind::Msaa(4)).is_none() && o.fallback(ImageKind::Msaa(2)).is_some());
    }

    #[test]
    fn the_image_kind_follows_type_and_samples() {
        use vk::{ImageType as T, SampleCountFlags as S};
        assert_eq!(kind_of(T::TYPE_2D, S::TYPE_1), Ok(ImageKind::Image2D));
        assert_eq!(kind_of(T::TYPE_3D, S::TYPE_1), Ok(ImageKind::Image3D));
        assert_eq!(kind_of(T::TYPE_2D, S::TYPE_8), Ok(ImageKind::Msaa(8)));
        assert_eq!(kind_of(T::TYPE_1D, S::TYPE_1), Err(name::PRT_SPARSE_UNSUPPORTED));
        assert_eq!(kind_of(T::TYPE_3D, S::TYPE_4), Err(name::PRT_SPARSE_UNSUPPORTED));
        assert_eq!(kind_of(T::TYPE_2D, S::TYPE_32), Err(name::PRT_SPARSE_UNSUPPORTED));
    }

    fn entry(aspect: vk::ImageAspectFlags, granularity: [u32; 3], flags: vk::SparseImageFormatFlags) -> FormatEntry {
        FormatEntry { aspect, granularity, flags }
    }

    fn req(f: FormatEntry) -> ReqEntry {
        ReqEntry { format: f, first_tail_lod: 4, tail_size: 0x1_0000, tail_offset: 0x20_0000, tail_stride: 0x1_0000 }
    }

    #[test]
    fn the_format_entry_gives_the_shape_the_flags_and_the_tail() {
        let bc1 = entry(vk::ImageAspectFlags::COLOR, [128, 64, 1], vk::SparseImageFormatFlags::empty());
        let got = format_sparse(&[bc1], &[req(bc1)]).unwrap();
        assert_eq!((got.granularity, got.first_tail_lod, got.tail_size, got.tail_offset, got.tail_stride), ([128, 64, 1], 4, 0x1_0000, 0x20_0000, 0x1_0000));
        assert!(!got.single_miptail() && !got.nonstandard_block());
        let o = offer_of(&all());
        assert!(o.standard_block(ImageKind::Image2D, &got));
    }

    #[test]
    fn a_non_standard_block_shape_is_taken_from_the_entry_and_flagged() {
        let odd = entry(vk::ImageAspectFlags::COLOR, [32, 32, 1], vk::SparseImageFormatFlags::NONSTANDARD_BLOCK_SIZE | vk::SparseImageFormatFlags::SINGLE_MIPTAIL);
        let got = format_sparse(&[odd], &[req(odd)]).unwrap();
        assert_eq!(got.granularity, [32, 32, 1], "the shape is the device's, not a table's");
        assert!(got.nonstandard_block() && got.single_miptail());
        assert!(!offer_of(&all()).standard_block(ImageKind::Image2D, &got), "the format flag says non-standard");
        // The device saying its shapes are not standard says the same for a format that carries no flag.
        let plain = entry(vk::ImageAspectFlags::COLOR, [128, 128, 1], vk::SparseImageFormatFlags::empty());
        let g2 = format_sparse(&[plain], &[req(plain)]).unwrap();
        assert!(!offer_of(&SparseReport { std2d_shape: false, ..all() }).standard_block(ImageKind::Image2D, &g2));
        assert!(offer_of(&SparseReport { std2d_shape: false, ..all() }).standard_block(ImageKind::Image3D, &g2), "each kind has its own device fact");
        assert!(!offer_of(&SparseReport { std2d_ms_shape: false, ..all() }).standard_block(ImageKind::Msaa(4), &g2));
    }

    #[test]
    fn a_format_with_no_entry_is_format_unsupported() {
        let c = entry(vk::ImageAspectFlags::COLOR, [128, 64, 1], vk::SparseImageFormatFlags::empty());
        assert_eq!(format_sparse(&[], &[req(c)]), Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED), "the physical-device query returned nothing");
        assert_eq!(format_sparse(&[c], &[]), Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED), "the image has no sparse requirements");
        // The image's requirement disagrees with the format's entry (other block shape, other flags, other aspect).
        let other = entry(vk::ImageAspectFlags::COLOR, [64, 64, 1], vk::SparseImageFormatFlags::empty());
        assert_eq!(format_sparse(&[c], &[req(other)]), Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED));
        let d = entry(vk::ImageAspectFlags::DEPTH, [128, 128, 1], vk::SparseImageFormatFlags::empty());
        assert_eq!(format_sparse(&[c], &[req(d)]), Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED));
        // A zero block dimension is not a block.
        let z = entry(vk::ImageAspectFlags::COLOR, [0, 64, 1], vk::SparseImageFormatFlags::empty());
        assert_eq!(format_sparse(&[z], &[req(z)]), Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED));
    }

    /// The flags are the image's: an image smaller than a block reports `SINGLE_MIPTAIL` where the format query reports none (this machine's device), and the
    /// other way round; the query still has to offer the aspect and the block shape.
    #[test]
    fn the_per_image_flags_are_taken_and_the_format_query_is_the_gate_in_both_shapes() {
        let none = vk::SparseImageFormatFlags::empty();
        let single = vk::SparseImageFormatFlags::SINGLE_MIPTAIL;
        let query_plain = entry(vk::ImageAspectFlags::COLOR, [128, 128, 1], none);
        let image_single = entry(vk::ImageAspectFlags::COLOR, [128, 128, 1], single);
        let got = format_sparse(&[query_plain], &[req(image_single)]).unwrap();
        assert!(got.single_miptail(), "the image's SINGLE_MIPTAIL, the query's none");
        assert_eq!(got.granularity, [128, 128, 1]);
        let got = format_sparse(&[image_single], &[req(query_plain)]).unwrap();
        assert!(!got.single_miptail(), "the image's none, the query's SINGLE_MIPTAIL: the query's flag is not the image's");
        // Must change nothing: equal flags give the same answer as before; another block shape or aspect is still the named dense route.
        assert_eq!(format_sparse(&[query_plain], &[req(query_plain)]).unwrap().flags, none);
        let other_block = entry(vk::ImageAspectFlags::COLOR, [64, 64, 1], single);
        assert_eq!(format_sparse(&[other_block], &[req(image_single)]), Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED));
        let other_aspect = entry(vk::ImageAspectFlags::DEPTH, [128, 128, 1], single);
        assert_eq!(format_sparse(&[other_aspect], &[req(image_single)]), Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED));
    }

    #[test]
    fn a_depth_only_format_is_taken_but_metadata_and_two_aspects_are_named_refusals() {
        let d = entry(vk::ImageAspectFlags::DEPTH, [128, 128, 1], vk::SparseImageFormatFlags::empty());
        assert!(format_sparse(&[d], &[req(d)]).is_ok(), "a D32 array is one aspect");
        let s = entry(vk::ImageAspectFlags::STENCIL, [128, 128, 1], vk::SparseImageFormatFlags::empty());
        assert_eq!(format_sparse(&[d, s], &[req(d), req(s)]), Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED), "depth with stencil: two tails");
        let m = entry(vk::ImageAspectFlags::METADATA, [1, 1, 1], vk::SparseImageFormatFlags::SINGLE_MIPTAIL);
        assert_eq!(format_sparse(&[d, m], &[req(d), req(m)]), Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED), "sparse metadata would have to be bound too");
    }

    #[test]
    fn the_memo_asks_each_key_once_and_keeps_failures() {
        let c = entry(vk::ImageAspectFlags::COLOR, [128, 64, 1], vk::SparseImageFormatFlags::empty());
        let k1 = FormatKey::new(vk::Format::BC1_RGBA_UNORM_BLOCK, vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_1, vk::ImageUsageFlags::SAMPLED, vk::ImageCreateFlags::empty());
        let k2 = FormatKey::new(vk::Format::BC1_RGBA_UNORM_BLOCK, vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_1, vk::ImageUsageFlags::SAMPLED, vk::ImageCreateFlags::CUBE_COMPATIBLE);
        let k3 = FormatKey::new(vk::Format::BC1_RGBA_UNORM_BLOCK, vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_1, vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE, vk::ImageCreateFlags::empty());
        let mut calls = 0u32;
        let mut m: SparseMemo<FormatKey, Vec<FormatEntry>> = SparseMemo::default();
        for _ in 0..3 {
            assert_eq!(m.get_or_query(&k1, |_| { calls += 1; Ok(vec![c]) }), Ok(vec![c]));
        }
        assert_eq!(calls, 1);
        // The flags, the usage (and format, type, samples) are part of the key: each is its own query.
        assert_eq!(m.get_or_query(&k2, |_| { calls += 1; Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED) }), Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED));
        assert_eq!(m.get_or_query(&k3, |_| { calls += 1; Ok(vec![c]) }), Ok(vec![c]));
        assert_eq!(calls, 3);
        // A failure is kept: not asked again.
        assert_eq!(m.get_or_query(&k2, |_| { calls += 1; Ok(vec![c]) }), Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED));
        assert_eq!(calls, 3);
    }
}

/// Made-up device reports for every aspect shape of an image's requirements (piece prtb8ds): colour, depth, depth and stencil shared and split, metadata.
#[cfg(test)]
mod aspect_tests {
    use super::*;

    const C: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
    const D: vk::ImageAspectFlags = vk::ImageAspectFlags::DEPTH;
    const S: vk::ImageAspectFlags = vk::ImageAspectFlags::STENCIL;
    const M: vk::ImageAspectFlags = vk::ImageAspectFlags::METADATA;
    const NONE: vk::SparseImageFormatFlags = vk::SparseImageFormatFlags::empty();

    fn fe(aspect: vk::ImageAspectFlags, g: u32, flags: vk::SparseImageFormatFlags) -> FormatEntry {
        FormatEntry { aspect, granularity: [g, g, 1], flags }
    }
    fn re(f: FormatEntry, first: u32, tail: u64, offset: u64) -> ReqEntry {
        ReqEntry { format: f, first_tail_lod: first, tail_size: tail, tail_offset: offset, tail_stride: 0x2_0000 }
    }

    #[test]
    fn every_aspect_entry_takes_the_images_flags_and_the_query_only_gates_it() {
        let single = vk::SparseImageFormatFlags::SINGLE_MIPTAIL;
        // A colour image, a split depth and stencil image and its metadata: the image's entries carry SINGLE_MIPTAIL, the query's none (and the reverse).
        let (qc, ic) = (fe(C, 128, NONE), fe(C, 128, single));
        assert!(aspects_sparse(&[qc], &[re(ic, 0, 0, 0)], C).unwrap().primary.fs.single_miptail());
        assert!(!aspects_sparse(&[ic], &[re(qc, 0, 0, 0)], C).unwrap().primary.fs.single_miptail());
        let (qd, qs, qm) = (fe(D, 128, NONE), fe(S, 64, NONE), fe(M, 64, NONE));
        let (id, is, im) = (fe(D, 128, NONE), fe(S, 64, single), fe(M, 64, single));
        let got = aspects_sparse(&[qd, qs, qm], &[re(id, 0, 0, 0), re(is, 0, 0, 0), re(im, 0, 0x1_0000, 0)], D | S).unwrap();
        assert!(got.stencil.unwrap().fs.single_miptail() && !got.primary.fs.single_miptail());
        assert!(got.meta.unwrap().single_miptail(), "the metadata entry is the image's too");
        // The metadata entry is the image's own: a format query that lists none is no disagreement (a metadata entry beside another aspect is still refused).
        let (qd1, id1, im1) = (fe(D, 128, NONE), fe(D, 128, NONE), fe(M, 64, single));
        let got = aspects_sparse(&[qd1], &[re(id1, 0, 0, 0), re(im1, 0, 0x1_0000, 0)], D).unwrap();
        assert!(got.meta.unwrap().single_miptail() && !got.primary.fs.single_miptail());
        // The query still offers the block: another shape for the aspect is the named dense route.
        assert_eq!(aspects_sparse(&[fe(C, 64, single)], &[re(ic, 0, 0, 0)], C), Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED));
    }

    #[test]
    fn a_colour_or_depth_image_of_one_entry_has_no_stencil_and_no_metadata() {
        for a in [C, D, S] {
            let f = fe(a, 128, NONE);
            let r = aspects_sparse(&[f], &[re(f, 3, 0x1_0000, 0x40_0000)], a).unwrap();
            assert_eq!((r.primary.aspect, r.stencil, r.meta, r.shared_stencil(), r.has_stencil()), (a, None, None, false, false), "{a:?}");
            assert_eq!((r.primary.fs.granularity, r.primary.fs.first_tail_lod, r.primary.fs.tail_size, r.primary.fs.tail_offset), ([128, 128, 1], 3, 0x1_0000, 0x40_0000));
        }
    }

    #[test]
    fn a_shared_depth_and_stencil_entry_is_the_first_entry_and_names_both_aspects() {
        let ds = D | S;
        let f = fe(ds, 128, NONE);
        let r = aspects_sparse(&[f], &[re(f, 0, 0, 0)], ds).unwrap();
        assert_eq!((r.primary.aspect, r.stencil, r.shared_stencil(), r.has_stencil()), (ds, None, true, true));
        // Depth only in the entries for a depth and stencil image: the stencil aspect is not covered.
        let d = fe(D, 128, NONE);
        assert_eq!(aspects_sparse(&[d], &[re(d, 0, 0, 0)], ds), Err("prt_sparse_format_unsupported"));
    }

    #[test]
    fn a_split_depth_and_stencil_image_has_its_own_stencil_entry_in_either_order() {
        let (d, s) = (fe(D, 128, NONE), fe(S, 256, vk::SparseImageFormatFlags::SINGLE_MIPTAIL));
        for reqs in [vec![re(d, 2, 0x1_0000, 0x10_0000), re(s, 1, 0x2_0000, 0x20_0000)], vec![re(s, 1, 0x2_0000, 0x20_0000), re(d, 2, 0x1_0000, 0x10_0000)]] {
            let r = aspects_sparse(&[d, s], &reqs, D | S).unwrap();
            assert_eq!((r.primary.aspect, r.shared_stencil(), r.has_stencil()), (D, false, true));
            let st = r.stencil.unwrap();
            assert_eq!((st.aspect, st.fs.granularity, st.fs.first_tail_lod, st.fs.tail_size, st.fs.tail_offset, st.fs.single_miptail()), (S, [256, 256, 1], 1, 0x2_0000, 0x20_0000, true));
            assert_eq!((r.primary.fs.granularity, r.primary.fs.first_tail_lod, r.primary.fs.single_miptail()), ([128, 128, 1], 2, false), "each entry keeps its own facts");
        }
        // The physical-device query must give both entries; one missing is the dense route.
        let reqs = [re(d, 0, 0, 0), re(s, 0, 0, 0)];
        assert_eq!(aspects_sparse(&[d], &reqs, D | S), Err("prt_sparse_format_unsupported"));
        assert_eq!(aspects_sparse(&[s], &reqs, D | S), Err("prt_sparse_format_unsupported"));
    }

    #[test]
    fn the_metadata_aspect_is_its_own_tail_beside_every_other_shape() {
        let m = fe(M, 64, vk::SparseImageFormatFlags::SINGLE_MIPTAIL);
        let rm = re(m, 0, 0x4_0000, 0x80_0000);
        // Colour, depth, shared depth and stencil, split depth and stencil: each with a metadata entry before or after.
        let cases: Vec<(vk::ImageAspectFlags, Vec<FormatEntry>)> = vec![(C, vec![fe(C, 64, NONE)]), (D, vec![fe(D, 64, NONE)]), (D | S, vec![fe(D | S, 64, NONE)]), (D | S, vec![fe(D, 64, NONE), fe(S, 64, NONE)])];
        for (aspect, own) in cases {
            let mut props = own.clone();
            props.push(m);
            let mut reqs: Vec<ReqEntry> = own.iter().map(|f| re(*f, 0, 0, 0)).collect();
            reqs.push(rm);
            let at_end = aspects_sparse(&props, &reqs, aspect).unwrap();
            reqs.rotate_right(1);
            let at_start = aspects_sparse(&props, &reqs, aspect).unwrap();
            assert_eq!(at_end, at_start, "the order of the entries is not a fact {aspect:?}");
            let meta = at_end.meta.expect("the metadata entry");
            assert_eq!((meta.tail_size, meta.tail_offset, meta.single_miptail()), (0x4_0000, 0x80_0000, true), "{aspect:?}");
            assert_eq!(at_end.stencil.is_some(), own.len() == 2);
        }
    }

    #[test]
    fn a_metadata_entry_of_no_bytes_is_nothing_to_bind() {
        let (c, m) = (fe(C, 64, NONE), fe(M, 64, vk::SparseImageFormatFlags::SINGLE_MIPTAIL));
        let r = aspects_sparse(&[c, m], &[re(c, 0, 0, 0), re(m, 0, 0, 0x80_0000)], C).unwrap();
        assert_eq!(r.meta, None);
    }

    #[test]
    fn metadata_beside_another_aspect_or_twice_and_every_malformed_shape_are_the_dense_route() {
        let no = Err("prt_sparse_format_unsupported");
        let (c, d, s, m) = (fe(C, 64, NONE), fe(D, 64, NONE), fe(S, 64, NONE), fe(M, 64, NONE));
        let ok = re(c, 0, 0, 0);
        assert_eq!(aspects_sparse(&[], &[ok], C), no, "no physical-device entry");
        assert_eq!(aspects_sparse(&[c], &[], C), no, "no requirement entry");
        assert_eq!(aspects_sparse(&[m], &[re(m, 0, 0x1_0000, 0)], C), no, "metadata alone covers no aspect");
        let cm = fe(C | M, 64, NONE);
        assert_eq!(aspects_sparse(&[cm], &[re(cm, 0, 0, 0)], C), no, "metadata beside another aspect in one entry");
        assert_eq!(aspects_sparse(&[c, m], &[ok, re(m, 0, 1, 0), re(m, 0, 1, 0)], C), no, "two metadata entries");
        assert_eq!(aspects_sparse(&[c], &[ok, ok], C), no, "an aspect in two entries");
        assert_eq!(aspects_sparse(&[d], &[re(d, 0, 0, 0)], C), no, "an entry of an aspect the image does not have");
        assert_eq!(aspects_sparse(&[d, s], &[re(d, 0, 0, 0), re(s, 0, 0, 0)], D), no, "a stencil entry for a depth-only image");
        let z = fe(C, 0, NONE);
        assert_eq!(aspects_sparse(&[z], &[re(z, 0, 0, 0)], C), no, "a block of no size");
        let none = fe(vk::ImageAspectFlags::empty(), 64, NONE);
        assert_eq!(aspects_sparse(&[none], &[re(none, 0, 0, 0)], C), no, "an entry of no aspect");
        assert_eq!(aspects_sparse(&[c], &[re(fe(C, 128, NONE), 0, 0, 0)], C), no, "the two queries disagree");
        let (ds, d2) = (fe(D | S, 64, NONE), fe(D, 64, NONE));
        assert_eq!(aspects_sparse(&[ds, d2], &[re(ds, 0, 0, 0), re(d2, 0, 0, 0)], D | S), no, "depth in two entries");
    }
}
