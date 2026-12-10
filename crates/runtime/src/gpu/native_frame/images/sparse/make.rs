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
//! - `vkGetImageSparseMemoryRequirements`: one entry per aspect (and a metadata aspect where the device needs one); this module accepts an image
//!   whose requirements are exactly one entry of the image's own aspects, and sends any other shape (metadata aspect, aspects with their own
//!   tails) to the dense route as `prt_sparse_format_unsupported`: the binds of those are not modelled.
//! - `VkMemoryRequirements::alignment`: "the sparse block size in bytes for sparse buffers and fully-resident images"; `imageMipTailSize`: "guaranteed
//!   to be a multiple of the sparse block size in bytes"; `VkSparseImageMemoryBind`: the extent "must be a multiple of the sparse image block
//!   dimensions, except when binding sparse image blocks along the edge of an image subresource". So a unit's memory is its blocks times the block size
//!   (`units::place_of`).
//! - `residencyNonResidentStrict` (`SparseOffer::strict`): "access to non-resident regions of resources will be guaranteed to return values as if
//!   the resource was populated with 0"; writes to them are discarded, so an upload skips a non-resident unit and the copy of a level into a partly
//!   resident one is legal. Copies into a sparse image need no complete bind (the VUIDs of `vkCmdCopyBufferToImage` ask completeness only "If dstImage
//!   is non-sparse").
//!
//! Per-frame cost: none. One `Arena::non_resident_spans` call per image made (a plain image: one binary search); everything else only for an image
//! that is made sparse, once: one sparse requirements query, one walk of the spans, one page request and one bind list queued.

use super::units::{self, LevelGeom, LevelMask, Place};
use super::{BindList, FormatSparse, PageRef, Part, Residency, SparseBinds, SparseId, SparseOffer};
use crate::gpu::native_frame::images::name;
use ash::vk;
use std::collections::{BTreeMap, HashMap};

/// What the image to make asks of the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ask {
    pub format: vk::Format,
    pub usage: vk::ImageUsageFlags,
    /// The image's create flags as they will be passed, the sparse bits included.
    pub flags: vk::ImageCreateFlags,
    pub volume: bool,
    pub width: u32,
    pub height: u32,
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
/// features, a queue family, strict reads, then the format).
pub fn check_offer(offer: &SparseOffer, ask: &Ask, probe: &mut dyn Probe) -> Result<(), &'static str> {
    if !offer.binding || !(if ask.volume { offer.image3d } else { offer.image2d }) {
        return Err(name::PRT_SPARSE_UNSUPPORTED);
    }
    if offer.queue_family.is_none() {
        return Err(name::PRT_SPARSE_NO_QUEUE);
    }
    if !offer.strict {
        return Err(name::PRT_DEVICE_NOT_STRICT);
    }
    probe.support(ask)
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
/// probe allow its ask, and its layout can form units (`thick`: a volume's bytes are not laid out by level and layer, `prt_bind_granularity`).
/// A plain image costs one test.
pub fn verdict(has_spans: bool, attached: bool, thick: bool, offer: &SparseOffer, ask: &Ask, probe: &mut dyn Probe) -> Verdict {
    if !has_spans {
        return Verdict::Plain;
    }
    if !attached {
        return Verdict::Dense(name::PRT_SPARSE_UNSUPPORTED);
    }
    if let Err(n) = check_offer(offer, ask, probe) {
        return Verdict::Dense(n);
    }
    if thick {
        return Verdict::Dense(name::PRT_BIND_GRANULARITY);
    }
    Verdict::Sparse
}

/// The members of one `VkSparseImageMemoryRequirements` as the engine's [`FormatSparse`].
pub fn format_sparse_of(r: &vk::SparseImageMemoryRequirements) -> FormatSparse {
    let g = r.format_properties.image_granularity;
    FormatSparse {
        granularity: [g.width, g.height, g.depth],
        flags: r.format_properties.flags,
        first_tail_lod: r.image_mip_tail_first_lod,
        tail_size: r.image_mip_tail_size,
        tail_offset: r.image_mip_tail_offset,
        tail_stride: r.image_mip_tail_stride,
    }
}

/// The one requirements entry of an image whose aspects are `aspect`: exactly one entry, of those aspects, no metadata (else
/// `prt_sparse_format_unsupported`: the dense route).
pub fn pick_requirements(reqs: &[vk::SparseImageMemoryRequirements], aspect: vk::ImageAspectFlags) -> Result<FormatSparse, &'static str> {
    match reqs {
        [one] if one.format_properties.aspect_mask == aspect => Ok(format_sparse_of(one)),
        _ => Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED),
    }
}

/// Where the engine's sparse memory comes from: pages of its own pool, a contiguous extent per request. Implemented by the page pool piece
/// (prtb3bind); a test double records the requests.
pub trait PageSource: Send {
    /// `bytes` (a multiple of `align`, the sparse block size) of memory of a type in `memory_type_bits`; `prt_page_pool_full` when the pool cannot grow.
    fn take(&mut self, bytes: u64, align: u64, memory_type_bits: u32) -> Result<PageRef, &'static str>;
    /// Gives extents back: the image they backed is destroyed (or never made) and no submission can use it.
    fn give(&mut self, pages: &[(PageRef, u64)]);
}

/// What the store knows of one sparse image.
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
    pub units: Vec<(Part, Residency)>,
    pub mask: LevelMask,
    /// The pages each resident part holds (the extent and its size).
    pub pages: BTreeMap<Part, (PageRef, u64)>,
    /// The value of the bind timeline semaphore the initial binds signal (0: none queued).
    pub bind_value: u64,
}

impl SparseRecord {
    /// Where `part` goes in the image (`units::place_of`).
    pub fn place(&self, part: Part) -> Option<Place> {
        units::place_of(part, &self.fs, &self.geom, self.block_bytes, self.compressed, self.block_mode)
    }
    pub fn resident_count(&self) -> usize {
        self.units.iter().filter(|u| u.1 == Residency::Resident).count()
    }
    /// The extents the image holds, for giving back.
    pub fn held(&self) -> Vec<(PageRef, u64)> {
        self.pages.values().copied().collect()
    }
}

/// The pages and the bind list of the resident units of an image: one extent per resident part, bound in the order of `units`. On the first part the
/// pool cannot give, everything taken is given back and the pool's name is the answer.
pub fn initial_binds(units: &[(Part, Residency)], place: &dyn Fn(Part) -> Option<Place>, block_bytes: u64, memory_type_bits: u32, pool: &mut dyn PageSource) -> Result<(BindList, BTreeMap<Part, (PageRef, u64)>), &'static str> {
    let mut list = BindList::default();
    let mut held: BTreeMap<Part, (PageRef, u64)> = BTreeMap::new();
    for (part, r) in units {
        if *r != Residency::Resident {
            continue;
        }
        let bytes = match place(*part) {
            Some(p) if p.bytes() > 0 => p.bytes(),
            // A part with no place or no bytes holds no memory (a format with no tail has none to bind).
            _ => continue,
        };
        match pool.take(bytes, block_bytes, memory_type_bits) {
            Ok(page) => {
                list.bind(*part, page);
                held.insert(*part, (page, bytes));
            }
            Err(n) => {
                let all: Vec<(PageRef, u64)> = held.values().copied().collect();
                pool.give(&all);
                return Err(n);
            }
        }
    }
    Ok((list, held))
}

/// The residency of a larger or reshaped image's units from the image it replaces: a unit the old image had keeps the old image's state (the state its
/// binds are in); a unit it had not (a new layer) keeps what the arena says. Cost: one map of the old units.
pub fn carry_units(new: &mut [(Part, Residency)], old: &[(Part, Residency)]) {
    let held: HashMap<Part, Residency> = old.iter().copied().collect();
    for (p, r) in new.iter_mut() {
        if let Some(o) = held.get(p) {
            *r = *o;
        }
    }
}

/// The store's sparse state: what the device offers, where binds and pages go, the records, and the counted fallbacks.
#[derive(Default)]
pub struct State {
    pub offer: SparseOffer,
    pub binds: Option<Box<dyn SparseBinds + Send>>,
    pub pages: Option<Box<dyn PageSource>>,
    pub records: HashMap<SparseId, SparseRecord>,
    next: u32,
    /// Each fallback name and the images it sent the dense route (a census; the reason is counted once per image).
    pub notes: BTreeMap<&'static str, u64>,
    /// The old image's units while a grown image is made over it (`NativeImages::grow`).
    pub carry: Option<Vec<(Part, Residency)>>,
    memo: HashMap<(i32, u32, u32), Option<(u32, u32, u32)>>,
    /// Images made sparse (for the frame text and the tests).
    pub made: u64,
}

impl State {
    /// The device offers sparse images and the binds and the pages are attached: an image can be made sparse. (A device that offers nothing
    /// sparse never reaches the probe: [`check_offer`] names it.)
    pub fn attached(&self) -> bool {
        self.binds.is_some() && self.pages.is_some()
    }
    pub fn note(&mut self, why: &'static str) {
        *self.notes.entry(why).or_insert(0) += 1;
    }
    pub fn insert(&mut self, rec: SparseRecord) -> SparseId {
        let id = SparseId(self.next);
        self.next += 1;
        self.made += 1;
        self.records.insert(id, rec);
        id
    }
    pub fn record(&self, id: SparseId) -> Option<&SparseRecord> {
        self.records.get(&id)
    }
    /// Takes the record of a retired or failed image and gives its pages back to the pool.
    pub fn release(&mut self, id: SparseId) -> Option<SparseRecord> {
        let rec = self.records.remove(&id)?;
        if let Some(p) = self.pages.as_mut() {
            p.give(&rec.held());
        }
        Some(rec)
    }
    /// The device probe of this state (memoized by format, usage and flags).
    pub fn probe(&mut self) -> CtxProbe<'_> {
        CtxProbe { memo: &mut self.memo }
    }
}

/// The real device's answer: `vkGetPhysicalDeviceImageFormatProperties` with the sparse flags (the creation limits of the combination, as
/// `cube_supported` asks for the cube flag) and `vkGetPhysicalDeviceSparseImageFormatProperties` (some entry for this type and usage). Once per
/// (format, usage, flags).
pub struct CtxProbe<'a> {
    memo: &'a mut HashMap<(i32, u32, u32), Option<(u32, u32, u32)>>,
}

impl Probe for CtxProbe<'_> {
    fn support(&mut self, ask: &Ask) -> Result<(), &'static str> {
        let c = crate::gpu::vk::ctx();
        let ty = if ask.volume { vk::ImageType::TYPE_3D } else { vk::ImageType::TYPE_2D };
        let lim = *self.memo.entry((ask.format.as_raw(), ask.usage.as_raw(), ask.flags.as_raw())).or_insert_with(|| {
            let f = unsafe { c.instance.get_physical_device_image_format_properties(c.pdev, ask.format, ty, vk::ImageTiling::OPTIMAL, ask.usage, ask.flags) }.ok()?;
            let sparse = unsafe { c.instance.get_physical_device_sparse_image_format_properties(c.pdev, ask.format, ty, vk::SampleCountFlags::TYPE_1, ask.usage, vk::ImageTiling::OPTIMAL) };
            (!sparse.is_empty()).then_some((f.max_extent.width.min(f.max_extent.height), f.max_array_layers, f.max_mip_levels))
        });
        match lim {
            Some((extent, layers, mips)) if ask.width <= extent && ask.height <= extent && ask.layers <= layers && ask.levels <= mips => Ok(()),
            _ => Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED),
        }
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

    /// A pool of `room` bytes that hands out consecutive extents and takes them back.
    pub struct FakePool {
        pub room: u64,
        pub at: u64,
        pub given: Vec<(PageRef, u64)>,
        pub taken: Vec<(u64, u64, u32)>,
    }
    impl FakePool {
        pub fn new(room: u64) -> FakePool {
            FakePool { room, at: 0, given: Vec::new(), taken: Vec::new() }
        }
    }
    impl PageSource for FakePool {
        fn take(&mut self, bytes: u64, align: u64, bits: u32) -> Result<PageRef, &'static str> {
            if self.at + bytes > self.room {
                return Err(name::PRT_PAGE_POOL_FULL);
            }
            self.taken.push((bytes, align, bits));
            let p = PageRef { chunk: 0, offset: self.at };
            self.at += bytes;
            Ok(p)
        }
        fn give(&mut self, pages: &[(PageRef, u64)]) {
            self.given.extend_from_slice(pages);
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
        SparseOffer { binding: true, image2d: true, image3d: true, strict: true, std2d_shape: true, queue_family: Some(0) }
    }
    fn ask(format: vk::Format, usage: vk::ImageUsageFlags, flags: vk::ImageCreateFlags) -> Ask {
        Ask { format, usage, flags: sparse_flags(flags), volume: false, width: 128, height: 128, layers: 192, levels: 8 }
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

    fn req(aspect: vk::ImageAspectFlags, first: u32, tail: u64, flags: vk::SparseImageFormatFlags) -> vk::SparseImageMemoryRequirements {
        vk::SparseImageMemoryRequirements {
            format_properties: vk::SparseImageFormatProperties { aspect_mask: aspect, image_granularity: vk::Extent3D { width: 64, height: 64, depth: 1 }, flags },
            image_mip_tail_first_lod: first,
            image_mip_tail_size: tail,
            image_mip_tail_offset: 0x40_0000,
            image_mip_tail_stride: 0x1_0000,
        }
    }

    #[test]
    fn the_requirements_become_the_format_facts_and_odd_shapes_go_dense() {
        let color = vk::ImageAspectFlags::COLOR;
        let r = req(color, 3, 0x1_0000, vk::SparseImageFormatFlags::empty());
        let f = pick_requirements(&[r], color).unwrap();
        assert_eq!((f.granularity, f.first_tail_lod, f.tail_size, f.tail_offset, f.tail_stride), ([64, 64, 1], 3, 0x1_0000, 0x40_0000, 0x1_0000));
        assert_eq!(pick_requirements(&[req(color, 0, 0, vk::SparseImageFormatFlags::SINGLE_MIPTAIL)], color).unwrap().single_miptail(), true);
        // No entry, two entries, another aspect, a metadata entry: the dense route.
        assert_eq!(pick_requirements(&[], color), Err("prt_sparse_format_unsupported"));
        assert_eq!(pick_requirements(&[r, r], color), Err("prt_sparse_format_unsupported"));
        assert_eq!(pick_requirements(&[req(vk::ImageAspectFlags::DEPTH, 0, 0, vk::SparseImageFormatFlags::empty())], color), Err("prt_sparse_format_unsupported"));
        assert_eq!(pick_requirements(&[req(vk::ImageAspectFlags::METADATA, 0, 0, vk::SparseImageFormatFlags::empty())], color), Err("prt_sparse_format_unsupported"));
        // A depth image asks its own aspect.
        assert!(pick_requirements(&[req(vk::ImageAspectFlags::DEPTH, 0, 0, vk::SparseImageFormatFlags::empty())], vk::ImageAspectFlags::DEPTH).is_ok());
    }

    fn pool_layout() -> (NativeLayout, FormatSparse) {
        let l = NativeLayout::new_evidence(&SurfaceDesc { sw_mode: 9, format: 174, width: 1024, height: 1024, levels: 11, slices: 256, linear_pitch: None }, Pipes::NonRbPlus { pipes_log2: 4 }).unwrap();
        (l, FormatSparse { granularity: [64, 64, 1], flags: vk::SparseImageFormatFlags::empty(), first_tail_lod: 3, tail_size: 0x1_0000, tail_offset: 0x1000_0000, tail_stride: 0x1_0000 })
    }

    #[test]
    fn the_initial_binds_cover_the_resident_units_with_their_own_bytes() {
        // 24 of 256 layers mapped: each resident layer holds 16 + 4 + 1 blocks and a tail, 22 extents of 64 KiB each: 1.375 MiB a layer.
        let (l, f) = pool_layout();
        let base = 0x10_8a50_0000u64;
        let spans = vec![(base + 24 * l.slice_size, base + 256 * l.slice_size)];
        let units = units::units_of(&l, base, 256, 11, &spans, &f).unwrap();
        let geom = LevelGeom::of(&l);
        let bm = units::block_mode(&l, &f);
        let mut pool = FakePool::new(u64::MAX);
        let (list, held) = initial_binds(&units, &|p| units::place_of(p, &f, &geom, 0x1_0000, true, bm), 0x1_0000, 0b101, &mut pool).unwrap();
        assert_eq!(list.0.len(), 24 * 22);
        assert_eq!(held.values().map(|h| h.1).sum::<u64>(), 24 * 0x16_0000);
        assert_eq!(held.len(), list.0.len());
        // Every request is a multiple of the block size and carries the image's memory types.
        assert!(pool.taken.iter().all(|t| t.0 % t.1 == 0 && t.1 == 0x1_0000 && t.2 == 0b101));
        // The binds are binds (no unbind) and name only resident parts, none in a non-resident layer.
        assert!(list.0.iter().all(|(p, pg)| pg.is_some() && matches!(p, Part::Unit(u) if u.layer < 24) || matches!(p, Part::Tail(Tail { layer }) if *layer < 24)));
    }

    #[test]
    fn a_pool_that_runs_out_gives_everything_back_and_names_itself() {
        let (l, f) = pool_layout();
        let base = 0x10_8a50_0000u64;
        let units = units::units_of(&l, base, 4, 11, &[], &f).unwrap();
        let geom = LevelGeom::of(&l);
        let bm = units::block_mode(&l, &f);
        // Room for three extents of the first layer only.
        let mut pool = FakePool::new(3 * 0x1_0000);
        let r = initial_binds(&units, &|p| units::place_of(p, &f, &geom, 0x1_0000, true, bm), 0x1_0000, 1, &mut pool);
        assert_eq!(r.err(), Some("prt_page_pool_full"));
        assert_eq!(pool.given.len(), 3, "what was taken goes back");
    }

    #[test]
    fn a_non_resident_image_asks_the_pool_for_nothing() {
        let (l, f) = pool_layout();
        let base = 0x10_8a50_0000u64;
        let units = units::units_of(&l, base, 8, 11, &[(base, base + 8 * l.slice_size)], &f).unwrap();
        let geom = LevelGeom::of(&l);
        let mut pool = FakePool::new(0);
        let (list, held) = initial_binds(&units, &|p| units::place_of(p, &f, &geom, 0x1_0000, true, true), 0x1_0000, 1, &mut pool).unwrap();
        assert!(list.is_empty() && held.is_empty() && pool.taken.is_empty());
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
    fn the_state_counts_its_fallbacks_and_gives_pages_back_with_a_released_record() {
        let mut s = State::default();
        assert!(!s.attached());
        s.note("prt_bind_granularity");
        s.note("prt_bind_granularity");
        s.note("prt_page_pool_full");
        assert_eq!(s.notes.get("prt_bind_granularity"), Some(&2));
        s.pages = Some(Box::new(FakePool::new(u64::MAX)));
        let (l, f) = pool_layout();
        let units = units::units_of(&l, 0x1000_0000, 2, 11, &[], &f).unwrap();
        let mask = LevelMask::of(&units, 2, 11, &f);
        let mut pages = BTreeMap::new();
        pages.insert(units[0].0, (PageRef { chunk: 0, offset: 0 }, 0x1_0000));
        let id = s.insert(SparseRecord { image: vk::Image::null(), fs: f, block_bytes: 0x1_0000, memory_type_bits: 1, levels: 11, layers: 2, compressed: true, block_mode: true, geom: LevelGeom::of(&l), units, mask, pages, bind_value: 0 });
        assert_eq!((s.made, s.record(id).map(|r| r.resident_count() > 0)), (1, Some(true)));
        assert!(s.release(id).is_some() && s.record(id).is_none() && s.release(id).is_none());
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
