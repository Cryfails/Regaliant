//! Making a sparse image (DRAFT-B, piece prtb2make): the decision, the creation flags, the residency record, the initial binds.
//!
//! An image whose guest span holds non-resident bytes (`Arena::non_resident_spans`: memory the game reserved in a PRT aperture and has not
//! mapped) is made `SPARSE_BINDING | SPARSE_RESIDENCY` when the device offers it for the image's format, usage and flags; its memory is pages of the
//! engine's sparse page pool, bound per residency unit (`units::units_of`) by one bind list queued through [`SparseBinds`]. It takes no placer bind.
//! Every other image is made exactly as before; an image the device cannot make sparse, or whose units cannot be formed, takes the dense route
//! (today's path) and the name of the reason is counted once ([`State::notes`]).
//!
//! Sources (Vulkan specification, quoted):
//! - `VUID-VkImageCreateInfo-flags-00987`: "If flags contains VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT or VK_IMAGE_CREATE_SPARSE_ALIASED_BIT, it must also
//!   contain VK_IMAGE_CREATE_SPARSE_BINDING_BIT"; `-imageType-00971` / `-00972`: the residency bit needs `sparseResidencyImage2D` for a 2D image and
//!   `sparseResidencyImage3D` for a 3D one; `-tiling-04121`: not with `LINEAR` tiling (the engine's images are `OPTIMAL`); `-None-01925`: not with
//!   `TRANSIENT_ATTACHMENT` (the engine never asks it).
//! - `VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT` has no rule against the sparse bits, so a cube array pool keeps it as today.
//! - `vkGetImageSparseMemoryRequirements`: one entry for each aspect the device separates, and a metadata aspect where the device needs one
//!   ([`pick_aspects`], `offer::aspects_sparse`): a colour or a depth image one entry; depth and stencil one shared entry or two; any image one more
//!   for its metadata, whose tail ("All metadata must be bound prior to device use of the sparse image") the creation binds with the first units
//!   (`units::meta_parts`). An entry the image's aspects do not cover exactly is `prt_sparse_format_unsupported` (the dense route), as is a depth and
//!   stencil image whose stencil plane the game's memory does not name (the stencil aspect's units have no bytes to follow).
//! - `VkMemoryRequirements::alignment`: "the sparse block size in bytes for sparse buffers and fully-resident images"; `imageMipTailSize`: "guaranteed
//!   to be a multiple of the sparse block size in bytes"; `VkSparseImageMemoryBind`: the extent "must be a multiple of the sparse image block
//!   dimensions, except when binding sparse image blocks along the edge of an image subresource". So a unit's memory is its blocks times the block size
//!   (`units::place_of`).
//! - `residencyNonResidentStrict` (`SparseOffer::strict`): "access to non-resident regions of resources will be guaranteed to return values as if
//!   the resource was populated with 0"; writes to them are discarded, so an upload skips a non-resident unit and the copy of a level into a partly
//!   resident one is legal. Copies into a sparse image need no complete bind (the VUIDs of `vkCmdCopyBufferToImage` ask completeness only "If dstImage
//!   is non-sparse").
//!
//! Multisampled images (piece prtb8msaa): the ask carries the image's sample count; the feature, the format query and the creation limits are those of that count
//! (`ask_kind`, `CtxProbe`), each asked once per key as for any image.
//!
//! Per-frame cost: none. One `Arena::non_resident_spans` call per image made (a plain image: one binary search); everything else only for an image
//! that is made sparse, once: one sparse requirements query, one walk of the spans, one page request and one bind list queued.

use super::feed::SparseLane;
use super::host::{PendingMaps, SharedBinder, StencilGuest};
use super::offer::{self, FormatEntry, ImageKind, ReqEntry};
use super::units::{self, LevelGeom, LevelMask, Place};
use super::{FormatSparse, Part, Residency, SparseId, SparseOffer};
use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::native_frame::images::name;
use crate::gpu::native_frame::images::tsharp::ViewFill;
use ash::vk;
use rdna::seal::{Evaluation, EvaluationPolicy, Off};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// What the image to make asks of the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ask {
    pub format: vk::Format,
    pub usage: vk::ImageUsageFlags,
    /// The image's create flags as they will be passed, the sparse bits included.
    pub flags: vk::ImageCreateFlags,
    pub volume: bool,
    /// The image's sample count (`VkImageCreateInfo::samples`): 1 for every image but a multisampled one (`msaaimg`). It picks the residency feature
    /// (`offer::kind_of`), the format query and the creation limits.
    pub samples: vk::SampleCountFlags,
    pub width: u32,
    pub height: u32,
    /// The image's depth in slices (1 for a 2D image): the 3D creation limit `maxExtent.depth` covers it.
    pub depth: u32,
    pub layers: u32,
    pub levels: u32,
}

/// The create flags of a sparse image made from an image of flags `base` (`CUBE_COMPATIBLE` where it is asked, as for a dense image): the
/// binding bit is required by the residency bit.
pub fn sparse_flags(base: vk::ImageCreateFlags) -> vk::ImageCreateFlags {
    base | vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY
}

/// The device's answer for one (format, usage, flags) asked as a sparse image, behind a trait so a made-up device can answer in tests.
pub trait Probe {
    /// Ok when the device can make the image sparse: its creation limits cover the ask and the format has a sparse entry for this type and
    /// usage; else the name (`prt_sparse_format_unsupported`).
    fn support(&mut self, ask: &Ask) -> Result<(), &'static str>;
}

/// The offer and the probe against one ask: Ok, or the name of the first thing the device lacks (in the order the spec's rules come: the
/// features, a queue family, strict reads: `SparseOffer::fallback`, prtb1dev; then the format).
pub fn check_offer(offer: &SparseOffer, ask: &Ask, probe: &mut dyn Probe) -> Result<(), &'static str> {
    let kind = ask_kind(ask)?;
    if let Some(n) = offer.fallback(kind) {
        return Err(n);
    }
    probe.support(ask)
}

/// The kind of sparse image the ask is: the feature that allows `VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT` on it (Vulkan, `VkPhysicalDeviceFeatures`:
/// `sparseResidencyImage2D` "partially resident 2D images with 1 sample per pixel", `sparseResidencyImage3D`, `sparseResidency2Samples`, `4Samples`,
/// `8Samples`, `16Samples` "2D images with 2 samples per pixel" ...). A multisampled image takes the feature of its own count (`offer::kind_of`); a count with
/// no feature (32, 64) or a 3D image with several samples is `prt_sparse_unsupported`. Pure: the answer is the ask's and the offer's, no card key.
pub fn ask_kind(ask: &Ask) -> Result<ImageKind, &'static str> {
    offer::kind_of(if ask.volume { vk::ImageType::TYPE_3D } else { vk::ImageType::TYPE_2D }, ask.samples)
}

/// What the creation rule says of an image before the device is asked to make it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// No byte of the image is non-resident: made as it always was (nothing is asked of the device, nothing counted).
    Plain,
    /// Made dense (today's path), for this named reason.
    Dense(&'static str),
    /// Made sparse (the units and the device's requirements may still send it the dense route).
    Sparse,
}

/// The rule: an image is sparse exactly when it has non-resident bytes (`has_spans`), the binder and the pool are attached, the offer and the
/// probe allow its ask, and its layout can form units (`unitless`: the layout names no bytes for its first level, `units::forms_units`, `prt_bind_granularity`;
/// a volume's thick layout names its whole volume and forms units, 3D residency of piece prtb8vol). A plain image costs one test.
pub fn verdict(has_spans: bool, attached: bool, unitless: bool, offer: &SparseOffer, ask: &Ask, probe: &mut dyn Probe) -> Verdict {
    if !has_spans {
        return Verdict::Plain;
    }
    take_verdict(&mut Evaluation::<Off>::off(), attached, unitless, offer, ask, probe)
}

#[inline(always)]
fn decide_verdict<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, attached: bool, unitless: bool,
    offer: &SparseOffer, ask: &Ask, probe: &mut dyn Probe,
) -> Verdict {
    if !attached {
        return rdna::decide!(P, evaluation, "image.sparse.verdict.host_missing", Verdict::Dense(name::PRT_SPARSE_UNSUPPORTED));
    }
    if let Err(n) = check_offer(offer, ask, probe) {
        return rdna::decide!(P, evaluation, "image.sparse.verdict.offer_refused", Verdict::Dense(n));
    }
    if unitless {
        return rdna::decide!(P, evaluation, "image.sparse.verdict.unitless", Verdict::Dense(name::PRT_BIND_GRANULARITY));
    }
    rdna::decide!(P, evaluation, "image.sparse.verdict.sparse", Verdict::Sparse)
}

#[inline(always)]
pub(super) fn take_verdict<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, attached: bool, unitless: bool,
    offer: &SparseOffer, ask: &Ask, probe: &mut dyn Probe,
) -> Verdict {
    let result = decide_verdict(evaluation, attached, unitless, offer, ask, probe);
    rdna::consume_decision!(P, evaluation, "image.sparse.verdict.consume", result)
}

/// The format's sparse facts of an image whose aspects are `aspect`, from the device's own entries (`offer::format_sparse`, prtb1dev: the entries of
/// `vkGetPhysicalDeviceSparseImageFormatProperties` `props` and of `vkGetImageSparseMemoryRequirements` `reqs`: the query offers the entry's aspect and block, the flags are the image's; one entry, no metadata aspect,
/// no zero block dimension) with the entry's aspect the image's own. Else `prt_sparse_format_unsupported`: the dense route.
pub fn pick_requirements(reqs: &[vk::SparseImageMemoryRequirements], aspect: vk::ImageAspectFlags, props: &[FormatEntry]) -> Result<FormatSparse, &'static str> {
    let entries: Vec<ReqEntry> = reqs.iter().map(ReqEntry::from_vk).collect();
    if entries.len() == 1 && entries[0].format.aspect != aspect {
        return Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED);
    }
    offer::format_sparse(props, &entries)
}

/// The sparse facts of an image of every aspect it has (`offer::aspects_sparse`): the first entry, the stencil aspect's own entry and the metadata tail,
/// each from the device's own entries; the entry of an aspect the image has not, a repeated aspect and an uncovered one are `prt_sparse_format_unsupported`.
pub fn pick_aspects(reqs: &[vk::SparseImageMemoryRequirements], aspect: vk::ImageAspectFlags, props: &[FormatEntry]) -> Result<offer::AspectSparse, &'static str> {
    take_image_requirements(&mut Evaluation::<Off>::off(), reqs, aspect, props)
}

#[inline]
pub(super) fn take_image_requirements<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, reqs: &[vk::SparseImageMemoryRequirements],
    aspect: vk::ImageAspectFlags, props: &[FormatEntry],
) -> Result<offer::AspectSparse, &'static str> {
    let entries: Vec<ReqEntry> = reqs.iter().map(ReqEntry::from_vk).collect();
    offer::take_sparse_aspects(evaluation, props, &entries, aspect)
}

/// The units a creation or a remap binds: every resident part that has a place with memory, in the order of `units` (a part with no place or no bytes
/// holds no memory: a format with no tail has none to bind). The binder takes the pages (`StoreBinder::set_residency`).
pub fn initial_parts(units: &[(Part, Residency)], place: &dyn Fn(Part) -> Option<Place>) -> Vec<(Part, Residency)> {
    units.iter().filter(|(p, r)| *r == Residency::Resident && place(*p).is_some_and(|pl| pl.bytes() > 0)).copied().collect()
}

/// What the store knows of one sparse image. The pages it holds are the binder's (`bind::Binder` tracks each resident part's extent).
#[derive(Debug)]
pub struct SparseRecord {
    pub image: vk::Image,
    pub fs: FormatSparse,
    /// `VkMemoryRequirements::alignment`: the sparse block size in bytes.
    pub block_bytes: u64,
    pub memory_type_bits: u32,
    pub levels: u32,
    pub layers: u32,
    pub compressed: bool,
    pub block_mode: bool,
    pub geom: Vec<LevelGeom>,
    /// The stencil aspect's own entry and the metadata tail (`units::Aspects`).
    pub extra: units::Aspects,
    /// The guest stencil backing registered with the change feed, when separate from the primary plane.
    pub stencil: Option<Box<StencilGuest>>,
    pub units: Vec<(Part, Residency)>,
    pub mask: LevelMask,
    /// The T#'s view interval the creation's upload used (a later read of newly mapped units reads the same bytes).
    pub view: Option<ViewFill>,
}

impl SparseRecord {
    /// Where `part` goes in the image (`units::place_of`).
    pub fn place(&self, part: Part) -> Option<Place> {
        units::place_of_in(part, &self.fs, &self.geom, self.block_bytes, self.compressed, self.block_mode, &self.extra)
    }
    pub fn resident_count(&self) -> usize {
        self.units.iter().filter(|u| u.1 == Residency::Resident).count()
    }
}

/// The residency of a larger or reshaped image's units from the image it replaces: a unit the old image had keeps the old image's state (the state its
/// binds are in); a unit it had not (a new layer) keeps what the arena says. Cost: one map of the old units.
pub fn carry_units(new: &mut [(Part, Residency)], old: &[(Part, Residency)]) {
    carry_units_with(&mut Evaluation::<Off>::off(), new, old);
}

#[inline(always)]
fn decide_carried_residency<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, held: &HashMap<Part, Residency>, part: &Part,
) -> Option<Residency> {
    match held.get(part) {
        Some(&value) => rdna::decide!(P, evaluation, "image.sparse.carry.retained", Some(value)),
        None => rdna::decide!(P, evaluation, "image.sparse.carry.new_part", None),
    }
}

#[inline]
pub(super) fn carry_units_with<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, new: &mut [(Part, Residency)], old: &[(Part, Residency)],
) {
    let held: HashMap<Part, Residency> = old.iter().copied().collect();
    for (part, residency) in new.iter_mut() {
        let carried = decide_carried_residency(evaluation, &held, part);
        if let Some(value) = carried {
            *residency = value;
        }
    }
    rdna::consume_decision!(P, evaluation, "image.sparse.carry.consume", ())
}

/// The store's sparse state: where binds and pages go, the records, and the counted fallbacks. What the device offers is `Ctx::sparse`
/// (`dense::device_offer`), never a copy kept here.
#[derive(Default)]
pub struct State {
    /// The binder (the page pool and the bind queue), shared with the change feed's lane; None where no spine binds (a replay with no live engine).
    pub host: Option<SharedBinder>,
    /// The change feed's lane (`LiveShared::sparse`): sparse and dense images are registered with it. None: nothing follows the game's map.
    pub lane: Option<Arc<SparseLane>>,
    /// The work the lane's polls left for the store (`PendingMaps`).
    pub pending: Option<Arc<PendingMaps>>,
    pub records: HashMap<SparseId, SparseRecord>,
    next: u32,
    /// Each fallback name and the images it sent the dense route (a census; the reason is counted once per image).
    pub notes: BTreeMap<&'static str, u64>,
    /// The old image's units while a grown image is made over it (`NativeImages::grow`).
    pub carry: Option<Vec<(Part, Residency)>>,
    memo: ProbeMemo,
    /// Images made sparse (for the frame text and the tests).
    pub made: u64,
    /// Retired sparse images and the bind value their unbinds are queued at: the image is destroyed only after the bind timeline passes it.
    pub retiring: HashMap<vk::Image, u64>,
    /// Sparse images a build made and could not fill, and the bind value their unbinds wait for: destroyed once the timeline passes it.
    pub discarded: Vec<(vk::Image, u64)>,
    /// The guest bases of volumes the game viewed as 2D (the T# history `attempt::volume_view2d_dense` reads): a volume made there takes the dense route.
    viewed_2d: std::collections::BTreeSet<u64>,
}

/// The most volume bases `State::note_volume_viewed_2d` keeps (a game has a handful of volumes): past it a base is not kept and its volume keeps the
/// creation rule's answer, so the set cannot grow with a long session.
pub const VIEWED_2D_CAP: usize = 256;

impl State {
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn assert_cold(&self) {
        let Self { host, lane, pending, records, next, notes, carry, memo, made, retiring, discarded, viewed_2d } = self;
        assert!(host.is_none() && lane.is_none() && pending.is_none() && carry.is_none() && notes.is_empty() && viewed_2d.is_empty());
        assert_eq!((records.capacity(), memo.capacity(), retiring.capacity(), discarded.capacity()), (0, 0, 0, 0));
        assert_eq!((*next, *made), (0, 0));
    }

    /// The binder is attached: an image can be made sparse. (A device that offers nothing sparse never reaches the probe: [`check_offer`] names it.)
    pub fn attached(&self) -> bool {
        self.host.is_some()
    }
    /// The game viewed the volume at `base` as 2D (see `viewed_2d`).
    pub fn note_volume_viewed_2d(&mut self, base: u64) {
        if self.viewed_2d.len() < VIEWED_2D_CAP {
            self.viewed_2d.insert(base);
        }
    }
    /// Whether the volume at `base` was viewed as 2D.
    pub fn volume_viewed_2d(&self, base: u64) -> bool {
        self.viewed_2d.contains(&base)
    }
    pub fn note(&mut self, why: &'static str) {
        *self.notes.entry(why).or_insert(0) += 1;
        if let Some(p) = &self.pending {
            p.note(why);
        }
    }
    /// The name the next sparse image takes (a plain index).
    pub fn next_id(&mut self) -> SparseId {
        let id = SparseId(self.next);
        self.next += 1;
        id
    }
    pub fn insert(&mut self, id: SparseId, rec: SparseRecord) {
        self.made += 1;
        self.records.insert(id, rec);
    }
    pub fn record(&self, id: SparseId) -> Option<&SparseRecord> {
        self.records.get(&id)
    }
    /// Takes the record of a retired or failed image (its pages are the binder's: `StoreBinder::release`).
    pub fn take(&mut self, id: SparseId) -> Option<SparseRecord> {
        self.records.remove(&id)
    }
    /// The device probe of this state (memoized by format, usage and flags).
    pub fn probe(&mut self) -> CtxProbe<'_> {
        CtxProbe { memo: &mut self.memo }
    }
}

/// The real device's answer: the format's own sparse entries (`Ctx::sparse_format_entries`, prtb1dev: the creation with the sparse flags and
/// `vkGetPhysicalDeviceSparseImageFormatProperties2`, once per key) and the creation limits of the combination (`vkGetPhysicalDeviceImageFormatProperties`
/// with the sparse flags, as `cube_supported` asks for the cube flag), once per (format, usage, flags).
pub struct CtxProbe<'a> {
    memo: &'a mut ProbeMemo,
}

/// The creation limits of a (format, usage, flags, 3D) as the device reports them: the smaller of `maxExtent.width` and `maxExtent.height`,
/// `maxExtent.depth`, `maxArrayLayers`, `maxMipLevels`, and the sample counts the combination is made with (`sampleCounts`); None when the device
/// cannot make the image at all.
pub(in crate::gpu::native_frame) type ProbeMemo = HashMap<(i32, u32, u32, bool), Option<((u32, u32, u32, u32), vk::SampleCountFlags)>>;

impl<'a> CtxProbe<'a> {
    pub(super) fn shadow(memo: &'a mut ProbeMemo) -> Self { Self { memo } }

    /// The format's sparse entries for `ask` (at the ask's sample count: the block shape of a multisampled image is its own), or the name of the dense route.
    /// Vulkan's sparse image format query returns zero entries when sparse residency is unsupported for the requested arguments.
    pub fn entries(&mut self, ask: &Ask) -> Result<Vec<FormatEntry>, &'static str> {
        let ty = if ask.volume { vk::ImageType::TYPE_3D } else { vk::ImageType::TYPE_2D };
        crate::gpu::vk::ctx().sparse_format_entries(ask.format, ty, ask.samples, ask.usage, ask.flags & !(vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY))
    }
}

impl Probe for CtxProbe<'_> {
    fn support(&mut self, ask: &Ask) -> Result<(), &'static str> {
        self.entries(ask)?;
        let c = crate::gpu::vk::ctx();
        let ty = if ask.volume { vk::ImageType::TYPE_3D } else { vk::ImageType::TYPE_2D };
        let lim = *self.memo.entry((ask.format.as_raw(), ask.usage.as_raw(), ask.flags.as_raw(), ask.volume)).or_insert_with(|| {
            let f = unsafe { c.instance.get_physical_device_image_format_properties(c.pdev, ask.format, ty, vk::ImageTiling::OPTIMAL, ask.usage, ask.flags).map_err(vk_lost("vkGetPhysicalDeviceImageFormatProperties")) }.ok()?;
            Some(((f.max_extent.width.min(f.max_extent.height), f.max_extent.depth, f.max_array_layers, f.max_mip_levels), f.sample_counts))
        });
        match lim {
            Some((l, counts)) => within_limits(l, ask).and_then(|()| samples_listed(counts, ask)),
            None => Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED),
        }
    }
}

/// The ask's sample count against the counts the device lists for the combination (`VkImageFormatProperties::sampleCounts`, which for an image of more
/// than one sample must list the count: Vulkan, `VkImageCreateInfo::samples`). A count the device does not list makes no sparse image of it.
pub fn samples_listed(counts: vk::SampleCountFlags, ask: &Ask) -> Result<(), &'static str> {
    if counts.contains(ask.samples) {
        Ok(())
    } else {
        Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED)
    }
}

/// The ask against the device's creation limits (`vkGetPhysicalDeviceImageFormatProperties`: `maxExtent`, `maxArrayLayers`, `maxMipLevels`): a 3D image's
/// depth is held to `maxExtent.depth` (a 2D image's depth is 1, so the test costs it nothing).
pub fn within_limits((extent, depth, layers, mips): (u32, u32, u32, u32), ask: &Ask) -> Result<(), &'static str> {
    if ask.width <= extent && ask.height <= extent && ask.depth <= depth && ask.layers <= layers && ask.levels <= mips {
        Ok(())
    } else {
        Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED)
    }
}

#[cfg(test)]
pub(crate) mod fakes {
    use super::*;

    /// A device that answers `answer` and remembers every ask.
    pub struct FakeProbe {
        pub answer: Result<(), &'static str>,
        pub asked: Vec<Ask>,
    }
    impl FakeProbe {
        pub fn yes() -> FakeProbe {
            FakeProbe { answer: Ok(()), asked: Vec::new() }
        }
    }
    impl Probe for FakeProbe {
        fn support(&mut self, ask: &Ask) -> Result<(), &'static str> {
            self.asked.push(*ask);
            self.answer
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fakes::*;
    use super::*;
    use crate::gpu::native_frame::detile::{NativeLayout, Pipes, SurfaceDesc};
    use crate::gpu::native_frame::images::sparse::Tail;

    fn offer() -> SparseOffer {
        SparseOffer { binding: true, image2d: true, image3d: true, strict: true, std2d_shape: true, queue_family: Some(0), ..Default::default() }
    }
    fn ask(format: vk::Format, usage: vk::ImageUsageFlags, flags: vk::ImageCreateFlags) -> Ask {
        Ask { format, usage, flags: sparse_flags(flags), volume: false, samples: vk::SampleCountFlags::TYPE_1, width: 128, height: 128, depth: 1, layers: 192, levels: 8 }
    }
    const SAMPLED: vk::ImageUsageFlags = vk::ImageUsageFlags::SAMPLED;

    #[test]
    fn the_sparse_flags_add_binding_with_residency_and_keep_the_cube_bit() {
        assert_eq!(sparse_flags(vk::ImageCreateFlags::empty()), vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY);
        let cube = sparse_flags(vk::ImageCreateFlags::CUBE_COMPATIBLE);
        assert!(cube.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE | vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY));
        // The residency bit is never without the binding bit (VUID-VkImageCreateInfo-flags-00987).
        assert!(cube.contains(vk::ImageCreateFlags::SPARSE_BINDING));
        // Nothing else is added: no aliasing bit.
        assert!(!cube.contains(vk::ImageCreateFlags::SPARSE_ALIASED));
    }

    #[test]
    fn a_cube_array_is_asked_with_the_cube_flag_and_a_depth_array_with_its_attachment_usage() {
        // The device is asked exactly the image's own format, usage and flags.
        let mut p = FakeProbe::yes();
        let cube = ask(vk::Format::BC1_RGBA_SRGB_BLOCK, SAMPLED | vk::ImageUsageFlags::TRANSFER_DST, vk::ImageCreateFlags::CUBE_COMPATIBLE);
        assert_eq!(check_offer(&offer(), &cube, &mut p), Ok(()));
        assert!(p.asked[0].flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE | vk::ImageCreateFlags::SPARSE_RESIDENCY));
        assert_eq!((p.asked[0].layers, p.asked[0].format), (192, vk::Format::BC1_RGBA_SRGB_BLOCK));
        let depth = ask(vk::Format::D32_SFLOAT, SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT, vk::ImageCreateFlags::empty());
        assert_eq!(check_offer(&offer(), &depth, &mut p), Ok(()));
        assert!(p.asked[1].usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT));
        assert!(!p.asked[1].flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE), "a plain array is not asked as a cube");
        // The device's answer for the format is taken as it is.
        let mut no = FakeProbe { answer: Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED), asked: Vec::new() };
        assert_eq!(check_offer(&offer(), &depth, &mut no), Err("prt_sparse_format_unsupported"));
    }

    #[test]
    fn every_missing_device_fact_is_its_own_name_in_the_specs_order() {
        let a = ask(vk::Format::BC3_UNORM_BLOCK, SAMPLED, vk::ImageCreateFlags::empty());
        let mut p = FakeProbe::yes();
        let with = |f: &dyn Fn(&mut SparseOffer)| {
            let mut o = offer();
            f(&mut o);
            o
        };
        assert_eq!(check_offer(&SparseOffer::default(), &a, &mut p), Err("prt_sparse_unsupported"));
        assert_eq!(check_offer(&with(&|o| o.binding = false), &a, &mut p), Err("prt_sparse_unsupported"));
        assert_eq!(check_offer(&with(&|o| o.image2d = false), &a, &mut p), Err("prt_sparse_unsupported"));
        assert_eq!(check_offer(&with(&|o| o.queue_family = None), &a, &mut p), Err("prt_sparse_no_queue"));
        assert_eq!(check_offer(&with(&|o| o.strict = false), &a, &mut p), Err("prt_device_not_strict"));
        // The block shape fact is not a refusal: the units use the shape the device reports.
        assert_eq!(check_offer(&with(&|o| o.std2d_shape = false), &a, &mut p), Ok(()));
        // A volume asks the 3D feature, not the 2D one.
        let vol = Ask { volume: true, ..a };
        assert_eq!(check_offer(&with(&|o| o.image3d = false), &vol, &mut p), Err("prt_sparse_unsupported"));
        assert_eq!(check_offer(&with(&|o| o.image2d = false), &vol, &mut p), Ok(()));
        assert_eq!(check_offer(&with(&|o| o.image2d = false), &a, &mut p), Err("prt_sparse_unsupported"));
        // The device was asked only when every fact before it held.
        assert_eq!(p.asked.len(), 2);
    }

    #[test]
    fn a_plain_image_asks_the_device_nothing_and_a_prt_image_is_sparse_only_when_everything_is_offered() {
        let a = ask(vk::Format::BC3_UNORM_BLOCK, SAMPLED, vk::ImageCreateFlags::empty());
        let mut p = FakeProbe::yes();
        // Nothing non-resident: plain, whatever the device offers or lacks (must change nothing).
        for attached in [true, false] {
            for o in [offer(), SparseOffer::default()] {
                assert_eq!(verdict(false, attached, false, &o, &a, &mut p), Verdict::Plain);
            }
        }
        assert!(p.asked.is_empty(), "a plain image never reaches the device");
        // Non-resident bytes: every missing piece is a named dense route, the full offer is sparse.
        assert_eq!(verdict(true, true, false, &offer(), &a, &mut p), Verdict::Sparse);
        assert_eq!(verdict(true, false, false, &offer(), &a, &mut p), Verdict::Dense("prt_sparse_unsupported"));
        assert_eq!(verdict(true, true, false, &SparseOffer { strict: false, ..offer() }, &a, &mut p), Verdict::Dense("prt_device_not_strict"));
        assert_eq!(verdict(true, true, true, &offer(), &a, &mut p), Verdict::Dense("prt_bind_granularity"));
        let mut no = FakeProbe { answer: Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED), asked: Vec::new() };
        assert_eq!(verdict(true, true, false, &offer(), &a, &mut no), Verdict::Dense("prt_sparse_format_unsupported"));
    }

    #[test]
    fn depthslice9_sparse_relocation_requires_multisampled_depth_format_offer() {
        // VkPhysicalDeviceSparseImageFormatInfo2 asks for format, type, samples,
        // usage and tiling. A count feature alone cannot supply a format entry.
        let offered = SparseOffer { samples2: true, samples4: true, samples8: true, ..offer() };
        for format in [vk::Format::D16_UNORM, vk::Format::D32_SFLOAT, vk::Format::D32_SFLOAT_S8_UINT] {
            let usage = SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
            for samples in [vk::SampleCountFlags::TYPE_2, vk::SampleCountFlags::TYPE_4, vk::SampleCountFlags::TYPE_8] {
                let depth = Ask { levels: 1, samples, ..ask(format, usage, vk::ImageCreateFlags::empty()) };
                let mut probe = FakeProbe { answer: Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED), asked: Vec::new() };
                assert_eq!(verdict(true, true, false, &offer(), &depth, &mut probe), Verdict::Dense(name::PRT_SPARSE_UNSUPPORTED));
                assert!(probe.asked.is_empty());
                assert_eq!(verdict(true, true, false, &offered, &depth, &mut probe), Verdict::Dense(name::PRT_SPARSE_FORMAT_UNSUPPORTED));
                assert_eq!(probe.asked, [depth]);
                probe.answer = Ok(());
                assert_eq!(verdict(true, true, false, &offered, &depth, &mut probe), Verdict::Sparse);
                assert_eq!(verdict(false, true, false, &offered, &depth, &mut probe), Verdict::Plain);
            }
        }
    }

    fn req(aspect: vk::ImageAspectFlags, first: u32, tail: u64, flags: vk::SparseImageFormatFlags) -> vk::SparseImageMemoryRequirements {
        vk::SparseImageMemoryRequirements {
            format_properties: vk::SparseImageFormatProperties { aspect_mask: aspect, image_granularity: vk::Extent3D { width: 64, height: 64, depth: 1 }, flags },
            image_mip_tail_first_lod: first,
            image_mip_tail_size: tail,
            image_mip_tail_offset: 0x40_0000,
            image_mip_tail_stride: 0x1_0000,
        }
    }

    /// The physical-device entry that offers the aspect and block of `req(...)` (`offer::format_sparse`: the query is the gate, the flags are the image's).
    fn props_of(aspect: vk::ImageAspectFlags, flags: vk::SparseImageFormatFlags) -> Vec<FormatEntry> {
        vec![FormatEntry { aspect, granularity: [64, 64, 1], flags }]
    }

    #[test]
    fn the_requirements_become_the_format_facts_and_odd_shapes_go_dense() {
        let color = vk::ImageAspectFlags::COLOR;
        let none = vk::SparseImageFormatFlags::empty();
        let r = req(color, 3, 0x1_0000, none);
        let f = pick_requirements(&[r], color, &props_of(color, none)).unwrap();
        assert_eq!((f.granularity, f.first_tail_lod, f.tail_size, f.tail_offset, f.tail_stride), ([64, 64, 1], 3, 0x1_0000, 0x40_0000, 0x1_0000));
        let single = vk::SparseImageFormatFlags::SINGLE_MIPTAIL;
        assert!(pick_requirements(&[req(color, 0, 0, single)], color, &props_of(color, single)).unwrap().single_miptail());
        // No entry, two entries, another aspect, a metadata entry, an entry the physical-device query did not give: the dense route.
        assert_eq!(pick_requirements(&[], color, &props_of(color, none)), Err("prt_sparse_format_unsupported"));
        assert_eq!(pick_requirements(&[r, r], color, &props_of(color, none)), Err("prt_sparse_format_unsupported"));
        let depth = vk::ImageAspectFlags::DEPTH;
        assert_eq!(pick_requirements(&[req(depth, 0, 0, none)], color, &props_of(depth, none)), Err("prt_sparse_format_unsupported"));
        let meta = vk::ImageAspectFlags::METADATA;
        assert_eq!(pick_requirements(&[req(meta, 0, 0, none)], color, &props_of(meta, none)), Err("prt_sparse_format_unsupported"));
        assert_eq!(pick_requirements(&[r], color, &[]), Err("prt_sparse_format_unsupported"));
        // The flags are the image's own (the Vulkan specification's per-image requirements), the format query is the gate: a query that gives other flags
        // for the same aspect and block is no disagreement (both shapes), a block the query does not offer is.
        let got = pick_requirements(&[r], color, &props_of(color, single)).unwrap();
        assert!(!got.single_miptail(), "the image reports no single mip tail, the query's flag is not taken");
        let got = pick_requirements(&[req(color, 0, 0, single)], color, &props_of(color, none)).unwrap();
        assert!(got.single_miptail(), "the image reports a single mip tail, the query reports none: the image's flag is taken");
        let other_block = vec![FormatEntry { aspect: color, granularity: [32, 32, 1], flags: none }];
        assert_eq!(pick_requirements(&[r], color, &other_block), Err("prt_sparse_format_unsupported"), "the query offers another block shape");
        // A depth image asks its own aspect.
        assert!(pick_requirements(&[req(depth, 0, 0, none)], depth, &props_of(depth, none)).is_ok());
    }

    fn pool_layout() -> (NativeLayout, FormatSparse) {
        let l = NativeLayout::new_evidence(&SurfaceDesc { sw_mode: 9, format: 174, width: 1024, height: 1024, levels: 11, slices: 256, linear_pitch: None }, Pipes::NonRbPlus { pipes_log2: 4 }).unwrap();
        (l, FormatSparse { granularity: [256, 256, 1], flags: vk::SparseImageFormatFlags::empty(), first_tail_lod: 3, tail_size: 0x1_0000, tail_offset: 0x1000_0000, tail_stride: 0x1_0000 })
    }

    #[test]
    fn the_initial_parts_are_the_resident_units_with_their_own_bytes() {
        // 24 of 256 layers mapped: each resident layer holds 16 + 4 + 1 blocks and a tail, 22 extents of 64 KiB each: 1.375 MiB a layer.
        let (l, f) = pool_layout();
        let base = 0x10_8a50_0000u64;
        let spans = vec![(base + 24 * l.slice_size, base + 256 * l.slice_size)];
        let units = units::units_of(&l, base, 256, 11, &spans, &f).unwrap();
        let geom = LevelGeom::of(&l);
        let bm = units::block_mode(&l, &f);
        let place = |p| units::place_of(p, &f, &geom, 0x1_0000, true, bm);
        let parts = initial_parts(&units, &place);
        assert_eq!(parts.len(), 24 * 22);
        assert_eq!(parts.iter().map(|(p, _)| place(*p).unwrap().bytes()).sum::<u64>(), 24 * 0x16_0000);
        // They are resident parts only, none in a non-resident layer.
        assert!(parts.iter().all(|(p, r)| *r == Residency::Resident && (matches!(p, Part::Unit(u) if u.layer < 24) || matches!(p, Part::Tail(Tail { layer }) if *layer < 24))));
        // A part with no place or no bytes holds no memory.
        assert!(initial_parts(&units, &|_| None).is_empty());
        // A block size of 0 leaves only the tails (an opaque range's size is the device's own, `imageMipTailSize`).
        assert!(initial_parts(&units, &|p| units::place_of(p, &f, &geom, 0, true, bm).filter(|pl| pl.bytes() > 0)).iter().all(|(p, _)| matches!(p, Part::Tail(_))));
    }

    #[test]
    fn a_non_resident_image_asks_for_no_parts() {
        let (l, f) = pool_layout();
        let base = 0x10_8a50_0000u64;
        let units = units::units_of(&l, base, 8, 11, &[(base, base + 8 * l.slice_size)], &f).unwrap();
        let geom = LevelGeom::of(&l);
        assert!(initial_parts(&units, &|p| units::place_of(p, &f, &geom, 0x1_0000, true, true)).is_empty());
    }

    #[test]
    fn a_grown_image_keeps_the_old_states_and_takes_the_arena_for_new_layers() {
        let (l, f) = pool_layout();
        let base = 0x10_8a50_0000u64;
        // The old image of 4 layers: layer 1 unmapped. The arena now says layers 0..4 mapped and 4..8 unmapped.
        let old = units::units_of(&l, base, 4, 11, &[(base + l.slice_size, base + 2 * l.slice_size)], &f).unwrap();
        let mut new = units::units_of(&l, base, 8, 11, &[(base + 4 * l.slice_size, base + 8 * l.slice_size)], &f).unwrap();
        carry_units(&mut new, &old);
        let state = |layer: u32| {
            new.iter()
                .filter(|x| matches!(x.0, Part::Unit(u) if u.layer == layer) || matches!(x.0, Part::Tail(t) if t.layer == layer))
                .map(|x| x.1)
                .collect::<std::collections::BTreeSet<_>>()
        };
        assert_eq!(state(1), [Residency::NonResident].into(), "the old image's state is carried over the arena's");
        assert_eq!(state(0), [Residency::Resident].into());
        assert_eq!(state(5), [Residency::NonResident].into(), "a new layer is what the arena says");
        // Carrying an image onto itself changes nothing.
        let mut same = old.clone();
        carry_units(&mut same, &old);
        assert_eq!(same, old);
    }

    #[test]
    fn the_state_counts_its_fallbacks_and_names_its_images() {
        let mut s = State::default();
        assert!(!s.attached());
        s.note("prt_bind_granularity");
        s.note("prt_bind_granularity");
        s.note("prt_page_pool_full");
        assert_eq!(s.notes.get("prt_bind_granularity"), Some(&2));
        let (l, f) = pool_layout();
        let units = units::units_of(&l, 0x1000_0000, 2, 11, &[], &f).unwrap();
        let mask = LevelMask::of(&units, 2, 11, &f);
        let (a, b) = (s.next_id(), s.next_id());
        assert_ne!(a, b);
        s.insert(a, SparseRecord { image: vk::Image::null(), fs: f, block_bytes: 0x1_0000, memory_type_bits: 1, levels: 11, layers: 2, compressed: true, block_mode: true, geom: LevelGeom::of(&l), extra: units::Aspects::default(), stencil: None, units, mask, view: None });
        assert_eq!((s.made, s.record(a).map(|r| r.resident_count() > 0)), (1, Some(true)));
        assert!(s.take(a).is_some() && s.record(a).is_none() && s.take(a).is_none());
    }

    /// The slices of the game's eleven pools equal the span the game reserved over its layer count: the layout is the guest's own.
    #[test]
    fn the_slice_size_of_each_pool_is_the_reserved_span_over_its_layers() {
        // (sw_mode, format, side, levels, layers, slice) from the frame-3 table of the plan (title, 1-1, 4-2 saves).
        let rows: [(u32, u16, u32, u32, u32, u64); 11] = [
            (9, 174, 128, 8, 256, 0x1_0000),
            (9, 174, 256, 9, 256, 0x2_0000),
            (9, 174, 512, 10, 256, 0x6_0000),
            (9, 174, 1024, 11, 256, 0x16_0000),
            (9, 181, 128, 8, 64, 0x1_0000),
            (9, 181, 256, 9, 64, 0x2_0000),
            (9, 181, 512, 10, 64, 0x6_0000),
            (9, 181, 1024, 11, 64, 0x16_0000),
            (9, 170, 1024, 11, 64, 0xb_0000),
            (9, 170, 128, 8, 192, 0x1_0000),
            (24, 22, 1024, 1, 80, 0x40_0000),
        ];
        for (sw, fmt, side, levels, layers, slice) in rows {
            let l = NativeLayout::new_evidence(&SurfaceDesc { sw_mode: sw, format: fmt, width: side, height: side, levels, slices: layers, linear_pitch: None }, Pipes::NonRbPlus { pipes_log2: 4 }).unwrap_or_else(|e| panic!("{sw} {fmt} {side}: {e:?}"));
            assert_eq!(l.slice_size, slice, "sw {sw} fmt {fmt} {side}px");
            assert_eq!(l.slice_size * layers as u64 % 0x1_0000, 0, "a pool's span is whole pages");
        }
    }
}
