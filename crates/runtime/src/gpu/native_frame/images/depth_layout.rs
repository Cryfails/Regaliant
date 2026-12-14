//! Guest allocation identity for Vulkan's depth and stencil aspects.
use super::*;
use rdna::seal::{Evaluation, EvaluationPolicy, Off as SealOff, RowKey};
use super::super::issue::allwhy::what_if::{Outcome, wifimg as w};
use super::super::resource::{
    Access, Backing, Content, DepthImport, DepthRoute, ImageLayout, Region, Resource,
    ResourceHistory, ResourceVersion, checked_end,
};
use sparse::depth_remap::{Rectangle, TileWord, plan_tiles};

#[path = "depth_restore.rs"]
pub(in crate::gpu) mod depth_restore;
#[path = "planes.rs"]
pub(super) mod planes;
#[path = "depth_lend.rs"]
pub(super) mod depth_lend;
#[path = "msaaimg.rs"]
pub(super) mod msaaimg;
#[path = "plane_msaa.rs"]
pub(in crate::gpu::native_frame) mod plane_msaa;
pub(in crate::gpu::native_frame) use planes::DepthArrayRestore;

impl ImageLayout {
    /// Check one native 2D subresource in the coordinates used by history.
    /// Bytes bound the selected mip and layers. Rectangles and sample masks
    /// describe logical coverage within that bound.
    pub(super) fn check_native_region(&self, region: Region) -> Result<(), &'static str> {
        let bad = "image_plane_region_unproven";
        let Resource::Image { surface, span, .. } = region.resource else { return Err(bad) };
        let layout = &self.layout;
        let mip = layout.mips.get(span.lo as usize).ok_or(bad)?;
        let end_layer = span.first.checked_add(span.count).ok_or(bad)?;
        if surface.format != self.format || surface.aspect != self.aspect
            || !surface.image_aspect.contains(self.aspect)
            || surface.image == vk::Image::null() || surface.view == vk::ImageView::null()
            || surface.base != span.base || span.lo != span.hi
            || span.count == 0 || end_layer > self.layers
            || self.extent.depth != 1 || layout.thick.is_some() || region.z.is_some()
            || self.stride == 0 || layout.slice_size > self.stride
            || !matches!(self.samples, 1 | 2 | 4 | 8 | 16 | 32 | 64)
            || self.samples != layout.msaa.as_ref().map_or(1, |samples| samples.frags)
        {
            return Err(bad);
        }
        let mask = u64::MAX >> (64 - self.samples);
        if region.samples.is_some_and(|s| s == 0 || s & !mask != 0)
            || region.rect.is_some_and(|(x0, y0, x1, y1)| {
                x0 >= x1 || y0 >= y1 || x1 > mip.texel_w || y1 > mip.texel_h
            })
        {
            return Err(bad);
        }
        let (offset, len) = if self.samples == 1 {
            layout.level_bytes(span.lo).ok_or(bad)?
        } else {
            (0, layout.slice_size)
        };
        let mip_base = |layer: u32| self.stride.checked_mul(u64::from(layer))?
            .checked_add(self.plane.base)?.checked_add(offset);
        let first = mip_base(span.first).ok_or(bad)?;
        let end = mip_base(end_layer - 1).and_then(|last| last.checked_add(len)).ok_or(bad)?;
        if len == 0 || offset.checked_add(len).is_none_or(|end| end > self.stride)
            || region.bytes.base < first || checked_end(region.bytes)? > end || end > checked_end(self.plane)?
        {
            return Err(bad);
        }
        Ok(())
    }

    /// The backing envelope of a complete mip in one non-volume layer.
    pub(super) fn native_layer_bytes(&self, level: u32, layer: u32) -> Option<GuestRange> {
        let (offset, len) = if self.samples == 1 {
            self.layout.level_bytes(level)?
        } else {
            (0, self.layout.slice_size)
        };
        let base = self.plane.base.checked_add(self.stride.checked_mul(u64::from(layer))?)?;
        Some(GuestRange { base: base.checked_add(offset)?, len })
    }
}

/// D supplies the current backing from H and the actual recorder/device
/// offers. A revalidates the exact version and its ordering before planning.
pub(crate) struct NativeDepthImport<'a> {
    pub history: &'a dyn ResourceHistory,
    pub backing: Backing,
    pub unrestricted_depth: bool,
    pub graphics: bool,
    pub offer: plane_msaa::PlaneMsaaOffer,
}

impl DepthImport for NativeDepthImport<'_> {
    fn import(
        &self, source: &ResourceVersion, target: &ImageLayout, region: Region, access: Access,
    ) -> Result<DepthRoute, &'static str> {
        let clip = source.region;
        let current = self.history.revalidate(source.id, clip, self.backing.clip(clip.bytes)?, access)?;
        let Resource::Image { id: source_id, surface, .. } = clip.resource else {
            return Err(name::TARGET_DEPTH_LAYOUT_CHANGED);
        };
        let source_layout = self.history.layout(source_id, surface.aspect)?;
        let Resource::Image { id: destination_id, surface: destination, .. } = region.resource else {
            return Err(name::TARGET_DEPTH_LAYOUT_CHANGED);
        };
        match self.history.identity(destination) {
            Ok(bound) if bound == destination_id => (),
            Err("resource_image_inactive") if source_id == destination_id
                && matches!(current.region.resource, Resource::Image { surface: held, .. } if held == destination) => (),
            _ => return Err(name::TARGET_DEPTH_LAYOUT_CHANGED),
        }
        let registered = self.history.layout(destination_id, destination.aspect)?;
        registered.check_native_region(region)?;
        if !target.same_plane_layout(registered) {
            return Err(name::TARGET_DEPTH_LAYOUT_CHANGED);
        }
        select_depth_route(
            clip, current.content, current.origin.is_some(), source_layout, target, region,
            access, self.unrestricted_depth, self.graphics, self.offer,
        )
    }
}

impl ImageLayout {
    fn same_plane_layout(&self, other: &Self) -> bool {
        self.format == other.format && self.aspect == other.aspect && self.extent == other.extent
            && self.layers == other.layers && self.samples == other.samples && self.stride == other.stride
            && self.plane == other.plane && self.metadata == other.metadata
            && self.layout.sw == other.layout.sw && self.layout.mips.len() == other.layout.mips.len()
            && self.layout.mips.iter().zip(&other.layout.mips).all(|(a, b)| {
                (a.texel_w, a.texel_h, a.pitch, a.padded_height, a.offset, a.tail)
                    == (b.texel_w, b.texel_h, b.pitch, b.padded_height, b.offset, b.tail)
            })
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::gpu::native_frame) fn select_depth_route(
    source: Region, content: Content, exported: bool, source_layout: &ImageLayout, target: &ImageLayout,
    region: Region, access: Access,
    unrestricted_depth: bool, graphics: bool, offer: plane_msaa::PlaneMsaaOffer,
) -> Result<DepthRoute, &'static str> {
    let plane = DsPlane::of_aspect(target.aspect).ok_or(name::TARGET_DEPTH_LAYOUT_CHANGED)?;
    let layout_error = plane.layout_error();
    let storage_error = plane.storage_error();
    let Resource::Image { id, surface, span } = source.resource else { return Err(layout_error) };
    let Resource::Image { id: dst_id, surface: dst, span: dst_span } = region.resource else { return Err(layout_error) };
    source_layout.check_native_region(source)?;
    target.check_native_region(region)?;
    let span_shape = |s: Span| (s.lo, s.first, s.count);
    let all_samples = u64::MAX >> (64 - target.samples);
    if source_layout.samples != target.samples || source_layout.extent != target.extent
        || source_layout.stride != target.stride
        || span_shape(span) != span_shape(dst_span) || source.rect != region.rect
        || source.samples.unwrap_or(all_samples) != region.samples.unwrap_or(all_samples)
        || source.bytes.len != region.bytes.len
        || source.bytes.base - source_layout.plane.base != region.bytes.base - target.plane.base
    {
        return Err(layout_error);
    }
    let Access::Gpu { usage, .. } = access else { return Err("image_depth_import_gpu_required") };
    match content {
        Content::Unknown(why) => return Err(why),
        Content::Pending { .. } => return Err(hole::READ_BEFORE_WRITE),
        Content::Native => (),
        Content::Clear(super::super::resource::ClearValue::Depth(_)) if surface.aspect == vk::ImageAspectFlags::DEPTH
            || (exported && surface.aspect == vk::ImageAspectFlags::COLOR && plane == DsPlane::Depth) => (),
        Content::Clear(super::super::resource::ClearValue::Stencil(_)) if surface.aspect == vk::ImageAspectFlags::STENCIL
            || (exported && surface.aspect == vk::ImageAspectFlags::COLOR && plane == DsPlane::Stencil) => (),
        Content::Clear(super::super::resource::ClearValue::Color { format, .. }) if surface.aspect == vk::ImageAspectFlags::COLOR && surface.format == format => (),
        _ => return Err(storage_error),
    }
    if id.logical != dst_id.logical || (id == dst_id) != (surface.image == dst.image) {
        return Err(storage_error);
    }
    let same_plane = surface.aspect == target.aspect && surface.format == target.format;
    if same_plane && id == dst_id && surface.image == dst.image {
        return if matches!(usage, Use::Read | Use::Depth { .. } | Use::DepthSplit { .. } | Use::TransferSrc) {
            Ok(DepthRoute::Sample)
        } else {
            Err("image_depth_import_use_unproven")
        };
    }
    if surface.image == dst.image {
        return Err(storage_error);
    }
    if region.samples.is_some_and(|s| s != all_samples) {
        return Err("image_depth_import_sample_mask_unserved");
    }
    if same_plane {
        if !graphics {
            return Err(depthcopy::QUEUE);
        }
        if region.rect.is_none() && depth_restore::import_clear(target.format, plane, surface.format, content).is_some() {
            return Ok(DepthRoute::Render);
        }
        return Ok(DepthRoute::Copy);
    }
    // A linked colour export is the only cross-aspect source. Its bytes
    // may have been updated by a store, so arbitrary float values still
    // require the unrestricted path.
    if surface.aspect != vk::ImageAspectFlags::COLOR || !exported || id == dst_id {
        return Err(storage_error);
    }
    if !plane_msaa::pair_listed(plane, target.format, surface.format) {
        return Err(layout_error);
    }
    if graphics && region.rect.is_none() && depth_restore::import_clear(target.format, plane, surface.format, content).is_some() {
        return Ok(DepthRoute::Render);
    }
    if plane == DsPlane::Depth && target.format != vk::Format::D16_UNORM && !unrestricted_depth {
        return Err(IMAGE_REFILL_DEPTH_RANGE);
    }
    if target.samples == 1 {
        return Ok(DepthRoute::Copy);
    }
    match plane_msaa::route(offer, plane_msaa::Dir::Import, plane, target.format, surface.format, target.samples)? {
        plane_msaa::Route::Copy => Ok(DepthRoute::Copy),
        plane_msaa::Route::Pass { .. } if graphics => Ok(DepthRoute::Render),
        plane_msaa::Route::Pass { .. } => Err(name::IMAGE_DEPTH_CLEAR_QUEUE),
    }
}

#[derive(Default)]
pub(super) struct DepthBindings {
    /// Sample positions of the draw whose depth target is being acquired.
    pub(super) depth_pattern: Option<(issue::barrier::Held, bool)>,
    pub(super) depth_moves: sparse::depth_remap::DepthMoves,
    /// The guest base of each depth image's stencil plane, to the depth image's base.
    pub(super) stencil_of: HashMap<u64, u64>,
    /// Depth images lent to the colour image that holds their plane (`depth_lend.rs`).
    pub(super) lent: depth_lend::Lends,
    /// The scratch depth images of the PRT fault round trip (covdbz6, `prtscratch.rs`).
    pub(super) prt_scratch: super::prtscratch::PrtScratches,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum DsPlane {
    Depth,
    Stencil,
}

impl DsPlane {
    pub(super) fn of_aspect(aspect: vk::ImageAspectFlags) -> Option<Self> {
        match aspect {
            vk::ImageAspectFlags::DEPTH => Some(Self::Depth),
            vk::ImageAspectFlags::STENCIL => Some(Self::Stencil),
            _ => None,
        }
    }

    pub(super) fn layout_error(self) -> &'static str {
        match self {
            Self::Depth => name::TARGET_DEPTH_LAYOUT_CHANGED,
            Self::Stencil => name::TARGET_STENCIL_LAYOUT_CHANGED,
        }
    }

    pub(super) fn storage_error(self) -> &'static str {
        match self {
            Self::Depth => name::TARGET_DEPTH_STORAGE_CHANGED,
            Self::Stencil => name::TARGET_STENCIL_STORAGE_CHANGED,
        }
    }

    #[inline(always)]
    pub(super) fn seal_slot(self) -> &'static str {
        match self {
            Self::Depth => "DB depth plane",
            Self::Stencil => "DB stencil plane",
        }
    }

    fn producer_error(self) -> &'static str {
        match self {
            Self::Depth => name::SAVED_DEPTH_PRODUCER_UNIDENTIFIED,
            Self::Stencil => name::SAVED_STENCIL_PRODUCER_UNIDENTIFIED,
        }
    }
}

pub(super) const TEXTURE_PLANE: RowKey<'static> = RowKey {
    family: "wifimg",
    owner: "images/depth_layout.rs::observe_texture_planes",
    check: "image.depth.texture_plane",
    part: "0",
    prerequisite: "base may name current depth or stencil plane",
};
pub(super) const TEXTURE_HELD: RowKey<'static> = RowKey {
    part: "1",
    prerequisite: "tracked plane owner must have held image",
    ..TEXTURE_PLANE
};
pub(super) const TEXTURE_COMPRESSION: RowKey<'static> = RowKey {
    part: "2",
    prerequisite: "plane is held",
    ..TEXTURE_PLANE
};
pub(super) const TEXTURE_DEPTH: RowKey<'static> = RowKey {
    part: "3",
    prerequisite: "decoded texture reads depth plane rather than color alias",
    ..TEXTURE_PLANE
};
pub(super) const TEXTURE_STENCIL: RowKey<'static> = RowKey {
    part: "4",
    prerequisite: "stencil texture plane known",
    ..TEXTURE_PLANE
};
pub(super) const TEXTURE_STENCIL_READ: RowKey<'static> = RowKey {
    part: "5",
    prerequisite: "valid descriptor and proved stencil view",
    ..TEXTURE_PLANE
};

pub(super) const DEPTH_REBIND_ROW: RowKey<'static> = RowKey {
    owner: "images/depth_layout.rs::observe_rebind",
    check: "image.depth.rebind",
    prerequisite: "held and requested depth or stencil planes",
    ..RAW_SWIZZLE
};

pub(super) const RAW_SWIZZLE: RowKey<'static> = RowKey {
    family: "wifimg",
    owner: "images/depth_layout.rs::raw_db_swizzle",
    check: "image.depth.raw_swizzle",
    part: "0|1",
    prerequisite: "known aspect and raw DB plane candidate",
};

pub(super) const RAW_MIPS: RowKey<'static> = RowKey {
    owner: "images/depth_layout.rs::raw_msaa_shape",
    check: "image.depth.raw_mips",
    prerequisite: "known raw MSAA plane candidate",
    ..RAW_SWIZZLE
};

pub(super) const RAW_SAMPLES: RowKey<'static> = RowKey {
    check: "image.depth.raw_samples",
    ..RAW_MIPS
};

#[inline(always)]
pub(super) fn raw_db_swizzle(mode: u32) -> Result<(), &'static str> {
    take_raw_swizzle(&mut Evaluation::<SealOff>::off(), mode)
}

#[inline(always)]
fn decide_raw_swizzle<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, mode: u32) -> Result<(), &'static str> {
    // AMD AddrLib Gfx10Lib::ValidateSwModeParams rejects zbuffer on linear,
    // standard, display and render-optimized swizzles. gfx10addrlib.h's
    // Gfx10ZSwModeMask contains only 64KB_Z_X and VAR_Z_X. ValidateSwModeParams
    // rejects VAR when m_blockVarSizeLog2 is zero, as on the proved non-RB+ guest.
    match mode {
        24 => rdna::decide!(P, evaluation, "image.depth.raw_swizzle.z64", Ok(())),
        28 => rdna::decide!(P, evaluation, "image.depth.raw_swizzle.var", Err("image_depth_restore_var_z_requires_rbplus")),
        0 | 1 | 2 | 5 | 6 | 9 | 10 | 17 | 18 | 21 | 22 | 25 | 26 | 27 | 31 =>
            rdna::decide!(P, evaluation, "image.depth.raw_swizzle.non_z", Err("image_depth_restore_db_requires_z_swizzle")),
        _ => rdna::decide!(P, evaluation, "image.depth.raw_swizzle.outside", Err("image_depth_restore_swizzle_outside_guest_2d_mask")),
    }
}

#[inline(always)]
pub(super) fn take_raw_swizzle<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, mode: u32) -> Result<(), &'static str> {
    let layout = decide_raw_swizzle(evaluation, mode);
    rdna::consume_decision!(P, evaluation, "image.depth.raw_swizzle.consume", layout)
}

#[inline(always)]
pub(super) fn raw_msaa_shape(samples: u32, levels: u32) -> Result<(), &'static str> {
    take_raw_mips(&mut Evaluation::<SealOff>::off(), levels)?;
    take_raw_samples(&mut Evaluation::<SealOff>::off(), samples)
}

#[inline(always)]
fn decide_raw_mips<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, levels: u32) -> Result<(), &'static str> {
    // AddrLib Gfx10Lib::ValidateNonSwModeParams rejects 2D msaa && mipmap.
    // Vulkan VkImageCreateInfo-samples-02257: "mipLevels must be equal to 1".
    if levels == 1 {
        return rdna::decide!(P, evaluation, "image.depth.raw_mips.single", Ok(()));
    }
    rdna::decide!(P, evaluation, "image.depth.raw_mips.unsupported", Err("image_depth_restore_msaa_mip_count"))
}

#[inline(always)]
pub(super) fn take_raw_mips<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, levels: u32) -> Result<(), &'static str> {
    let layout = decide_raw_mips(evaluation, levels);
    rdna::consume_decision!(P, evaluation, "image.depth.raw_mips.consume", layout)
}

#[inline(always)]
fn decide_raw_samples<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, samples: u32) -> Result<(), &'static str> {
    if matches!(samples, 2 | 4 | 8) {
        return rdna::decide!(P, evaluation, "image.depth.raw_samples.supported", Ok(()));
    }
    rdna::decide!(P, evaluation, "image.depth.raw_samples.unsupported", Err(name::IMAGE_MSAA_SAMPLES))
}

#[inline(always)]
pub(super) fn take_raw_samples<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, samples: u32) -> Result<(), &'static str> {
    let layout = decide_raw_samples(evaluation, samples);
    rdna::consume_decision!(P, evaluation, "image.depth.raw_samples.consume", layout)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Htile {
    base: u64,
    stride: u64,
    depth_sw_mode: u32,
    pipe_aligned: bool,
    stencil: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PlaneLayout {
    base: u64,
    // A normalized description of a single slice. The native layout decoder
    // derives every mip offset, the pipe mapping and slice XOR from these fields.
    desc: SurfaceDesc,
    stride: u64,
    samples: u32,
    layers: u32,
    htile: Option<Htile>,
}

fn checked_range(base: u64, stride: u64, first: u32, count: u32) -> Option<GuestRange> {
    if base == 0 || stride == 0 || count == 0 {
        return None;
    }
    let base = base.checked_add(stride.checked_mul(u64::from(first))?)?;
    let len = stride.checked_mul(u64::from(count))?;
    base.checked_add(len)?;
    Some(GuestRange { base, len })
}

/// What a colour image written over a depth plane's memory cannot give the depth bind back: the plane's HTILE (a colour image holds
/// none, so the guest's metadata describes tiles the texels do not carry) or the colour image's own texels (compressed bytes are the
/// console's, not texels). `None`: the colour image's texels are the plane's bytes. Pure.
fn storage_gap(plane_plain: bool, colour_compressed: bool) -> Option<&'static str> {
    match (plane_plain, colour_compressed) {
        (true, false) => None,
        (false, false) => Some("plane_htile_backed"),
        (true, true) => Some("colour_compressed"),
        (false, true) => Some("plane_htile_backed_and_colour_compressed"),
    }
}

/// One line for each of the first refusals of `colour_source`, naming the missing half of the proof with the facts the engine holds
/// (cost: a relaxed counter load on a refusal, nothing on a pass).
#[cold]
fn trace_storage_gap(plane: DsPlane, base: u64, gap: &'static str, colour: &Entry, htile: Option<Htile>) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static SEEN: AtomicUsize = AtomicUsize::new(0);
    const CAP: usize = 32;
    if SEEN.load(Relaxed) >= CAP || SEEN.fetch_add(1, Relaxed) >= CAP {
        return;
    }
    crate::info!("NFRAME LIVE depth_storage_gap plane={plane:?} base={base:#x} gap={gap} colour={:?} {}x{} layers={} levels={} range={:?} htile={htile:x?}",
        colour.format, colour.width, colour.height, colour.layers, colour.levels, colour.range);
}

fn intersects(a: GuestRange, b: GuestRange) -> bool {
    a.base < b.base.saturating_add(b.len) && b.base < a.base.saturating_add(a.len)
}

impl PlaneLayout {
    fn new(base: u64, mut desc: SurfaceDesc, stride: u64, samples: u32, htile: Option<Htile>) -> Self {
        let layers = desc.slices;
        desc.slices = 1;
        Self { base, desc, stride, samples, layers, htile }
    }

    pub(super) fn from_native(base: u64, mut desc: SurfaceDesc, layout: &NativeLayout, samples: u32) -> Self {
        let bytes = 1 << layout.elem_log2;
        desc.format = layout_format(bytes).expect("element width admitted by NativeLayout");
        desc.linear_pitch = layout.linear.then(|| layout.mips[0].pitch);
        Self::new(base, desc, layout.slice_size, samples, None)
    }

    pub(super) fn range(self) -> GuestRange {
        checked_range(self.base, self.stride, 0, self.layers).expect("checked plane layout")
    }

    /// The detile layout of the plane's memory under the console's pipe input (`NativeLayout::for_game`), one slice repeated for each layer, as
    /// `from_native` took it. Err: the layout does not exist for this description.
    pub(super) fn native_layout(self) -> Result<NativeLayout, Refusal> {
        NativeLayout::for_game(&SurfaceDesc { slices: self.layers, ..self.desc })
    }

    pub(super) fn sw_mode(self) -> u32 {
        self.desc.sw_mode
    }

    /// The multisample layout of this plane (`MsaaLayout::for_game`: one byte an element for a stencil plane, its own swizzle mode, one slice a layer), or None
    /// for a plane of one sample, with HTILE (its bytes are not texels) or a layout addrlib has no multisample form of. fixm6alias5m.
    pub(super) fn msaa_layout(self) -> Option<crate::gpu::native_frame::detile::MsaaLayout> {
        if self.samples <= 1 || !self.is_plain() {
            return None;
        }
        let layout = crate::gpu::native_frame::detile::MsaaLayout::for_game(&SurfaceDesc { slices: self.layers, ..self.desc }, self.samples).ok()?;
        (layout.slice_size == self.stride).then_some(layout)
    }

    pub(super) fn slice_stride(self) -> u64 {
        self.stride
    }

    pub(super) fn colour_source(self, plane: DsPlane, base: u64, colour: &Entry) -> Result<(), &'static str> {
        if let Some(gap) = storage_gap(self.is_plain(), colour.compressed()) {
            // The refusal keeps its one name; the first few name which half of the storage proof the bind lacks (the live
            // log of pm12ai showed the name alone, `target_depth_storage_changed`, for two different missing proofs).
            trace_storage_gap(plane, base, gap, colour, self.htile);
            return Err(plane.storage_error());
        }
        self.colour_source_layout(plane, base, colour)
    }

    fn colour_source_layout(self, plane: DsPlane, base: u64, colour: &Entry) -> Result<(), &'static str> {
        let native = colour.layout.as_ref().map_err(|r| r.name())?;
        if native.repack || colour.volume {
            return Err(plane.layout_error());
        }
        let desc = SurfaceDesc {
            sw_mode: colour.sw_mode, format: self.desc.format, width: colour.width, height: colour.height,
            levels: colour.levels, slices: colour.layers, linear_pitch: None,
        };
        let ask = Self::from_native(base, desc, native, colour.samples);
        let r = self.check(plane, ask, (0, colour.levels), (0, colour.layers))?;
        if colour.range != Some((r.base, r.len)) || colour.slice != Some(self.stride) {
            return Err(plane.layout_error());
        }
        Ok(())
    }

    /// `colour_source` for a depth plane HTILE backs (depth-only layout, one sample) that the bind clears before use
    /// (`planes.rs::whole_depth_clear`): the colour image's texels are overwritten by that clear, so the
    /// storage proof does not owe their old texels or their compression state.
    /// The old range, stride, shape and sample count still have to match.
    /// A clear that leaves any layer untouched goes through ordinary import.
    pub(super) fn colour_source_cleared(self, plane: DsPlane, base: u64, colour: &Entry, clear: (u32, u32)) -> Result<(), &'static str> {
        if plane != DsPlane::Depth || self.samples != 1 || clear != (0, self.layers) || !self.htile.is_some_and(|h| !h.stencil) {
            return Err(plane.storage_error());
        }
        Self { htile: None, ..self }.colour_source_layout(plane, base, colour)
    }

    fn meta_plane(self) -> Option<Self> {
        self.htile.map(|h| Self { base: h.base, stride: h.stride, htile: None, ..self })
    }

    pub(super) fn layers_meeting(self, write: GuestRange) -> Option<(u32, u32)> {
        let data = self.range();
        if write.len == 0 || !intersects(data, write) {
            return None;
        }
        let first = (write.base.saturating_sub(data.base) / self.stride) as u32;
        let end = (write.base.saturating_add(write.len).min(data.base + data.len) - data.base).div_ceil(self.stride) as u32;
        Some((first, end))
    }

    fn meta_range(self) -> Option<GuestRange> {
        self.htile_layers((0, self.layers))
    }

    pub(super) fn htile_layers(self, (first, count): (u32, u32)) -> Option<GuestRange> {
        let h = self.htile?;
        (first.checked_add(count)? <= self.layers).then_some(())?;
        checked_range(h.base, h.stride, first, count)
    }

    /// Vulkan VkImageViewCreateInfo: subresourceRange selects "the set of mipmap
    /// levels and array layers to be accessible to the view".
    pub(super) fn check(self, plane: DsPlane, requested: Self, levels: (u32, u32), layers: (u32, u32)) -> Result<GuestRange, &'static str> {
        if self.htile != requested.htile {
            return Err(plane.storage_error());
        }
        let lo = plane.layout_error();
        if (self.base, self.desc, self.stride, self.samples) != (requested.base, requested.desc, requested.stride, requested.samples)
            || levels.1 == 0 || levels.0.checked_add(levels.1).is_none_or(|end| end > self.desc.levels)
            || layers.0.checked_add(layers.1).is_none_or(|end| end > self.layers.min(requested.layers))
        {
            return Err(lo);
        }
        checked_range(self.base, self.stride, layers.0, layers.1).ok_or(lo)
    }

    /// The field a sampled depth view differs from this held plane by, once `check` refused it with the layout name, the
    /// first of: the level count or level range (`TEXTURE_DEPTH_VIEW_LEVELS`; a longer chain also has a longer slice), the
    /// slice description apart from its level count (`_DESC`), the slice stride (`_STRIDE`), the layer range (`_LAYERS`).
    /// `None` when the base or sample count differs (the layout name stays). Pure, run only on a refusal: no cost to a
    /// matched view.
    pub(super) fn view_field(self, requested: Self, levels: (u32, u32), layers: (u32, u32)) -> Option<&'static str> {
        if (self.base, self.samples) != (requested.base, requested.samples) {
            return None;
        }
        if requested.desc.levels != self.desc.levels || levels.1 == 0
            || levels.0.checked_add(levels.1).is_none_or(|end| end > self.desc.levels)
        {
            return Some(name::TEXTURE_DEPTH_VIEW_LEVELS);
        }
        if (SurfaceDesc { levels: self.desc.levels, ..requested.desc }) != self.desc {
            return Some(name::TEXTURE_DEPTH_VIEW_DESC);
        }
        if self.stride != requested.stride {
            return Some(name::TEXTURE_DEPTH_VIEW_STRIDE);
        }
        if layers.0.checked_add(layers.1).is_none_or(|end| end > self.layers.min(requested.layers)) {
            return Some(name::TEXTURE_DEPTH_VIEW_LAYERS);
        }
        None
    }

    fn check_saved(self, which: DsPlane, t: &SavedTexels, proof: SavedPlaneLayouts, first_layer: u32) -> Result<(), &'static str> {
        if let Some(why) = proof.producer_refusal {
            return Err(why);
        }
        let known = match which {
            DsPlane::Depth => proof.depth.map(|p| (p.sw_mode, p.bytes, p.linear_pitch, p.htile)),
            DsPlane::Stencil => proof.stencil.map(|p| (p.sw_mode, p.bytes, None, p.htile.map(|h| (h, true)))),
        };
        let (sw_mode, bytes, linear_pitch, htile) = known.ok_or(which.producer_error())?;
        let backing = htile.map(|(h, _)| (h.base, h.pipe_aligned));
        if self.htile.map(|h| (h.base, h.pipe_aligned)) != backing {
            return Err(which.storage_error());
        }
        if t.layers == 0 || bytes % u64::from(t.layers) != 0 || t.levels != self.desc.levels {
            return Err(which.layout_error());
        }
        let mut asked = Self {
            stride: bytes / u64::from(t.layers),
            desc: SurfaceDesc { sw_mode, linear_pitch, ..self.desc },
            layers: t.layers,
            ..self
        };
        if let Some((h, stencil)) = htile {
            if h.bytes % u64::from(t.layers) != 0 {
                return Err(which.layout_error());
            }
            asked.htile = Some(Htile { base: h.base, stride: h.bytes / u64::from(t.layers), depth_sw_mode: h.depth_sw_mode, pipe_aligned: h.pipe_aligned, stencil });
            if asked.htile != self.htile {
                return Err(which.layout_error());
            }
        }
        let count = self.layers.checked_sub(first_layer).ok_or(which.layout_error())?;
        self.check(which, asked, (0, self.desc.levels), (first_layer, count))?;
        Ok(())
    }

    pub(super) fn is_plain(self) -> bool {
        self.htile.is_none()
    }

    /// The guest bytes of layers `first..first + count` of this plane (None: past its layers or no stride).
    pub(super) fn layers_range(self, first: u32, count: u32) -> Option<GuestRange> {
        (first.checked_add(count)? <= self.layers).then_some(())?;
        checked_range(self.base, self.stride, first, count)
    }

    #[inline(always)]
    pub(super) fn layer_range(self, layer: u32) -> Option<GuestRange> {
        self.take_layer_range(&mut Evaluation::<SealOff>::off(), layer)
    }

    #[inline(always)]
    fn decide_layer_range<P: EvaluationPolicy>(self, evaluation: &mut Evaluation<'_, P>, layer: u32)
        -> Option<GuestRange>
    {
        if layer >= self.layers {
            return rdna::decide!(P, evaluation, "image.depth.restore.plane_range.outside", None);
        }
        // A normalized layout has already passed the full range check.
        // Preserve the defensive overflow refusal for malformed layouts.
        let range = checked_range(self.base, self.stride, layer, 1)?;
        rdna::decide!(P, evaluation, "image.depth.restore.plane_range.present", Some(range))
    }

    #[inline(always)]
    pub(super) fn take_layer_range<P: EvaluationPolicy>(self, evaluation: &mut Evaluation<'_, P>, layer: u32)
        -> Option<GuestRange>
    {
        let range = self.decide_layer_range(evaluation, layer);
        rdna::consume_decision!(P, evaluation, "image.depth.restore.plane_range.consume", range)
    }

    pub(super) fn raw_msaa_layout(self, which: DsPlane) -> Result<NativeLayout, &'static str> {
        self.raw_db_layout(which, true)
    }

    #[inline(always)]
    pub(super) fn raw_db_layout(self, which: DsPlane, msaa: bool) -> Result<NativeLayout, &'static str> {
        self.raw_db_layout_with(&NoDiag::default(), which, msaa)
    }

    #[inline(always)]
    pub(super) fn raw_db_layout_with<D: ImageDiagnostics>(self, diag: &D, which: DsPlane, msaa: bool)
        -> Result<NativeLayout, &'static str>
    {
        if msaa {
            w::with_image_evaluation_in(diag, RAW_MIPS, RAW_MIPS.prerequisite, which.seal_slot(),
                |eval| self.take_plane_mips(eval),
                || self.take_plane_mips(&mut Evaluation::<SealOff>::off()))?;
            w::with_image_evaluation_in(diag, RAW_SAMPLES, RAW_SAMPLES.prerequisite, which.seal_slot(),
                |eval| self.take_plane_samples(eval),
                || self.take_plane_samples(&mut Evaluation::<SealOff>::off()))?;
        } else if self.samples != 1 {
            return Err(which.layout_error());
        }
        let swizzle = w::with_image_evaluation_in(diag, RAW_SWIZZLE, RAW_SWIZZLE.prerequisite, which.seal_slot(),
            |eval| self.take_plane_swizzle(eval),
            || self.take_plane_swizzle(&mut Evaluation::<SealOff>::off()));
        if msaa {
            swizzle?;
        } else if swizzle.is_err() {
            return Err(which.layout_error());
        }
        if !super::depthproof::base_ok(self.base, self.desc.sw_mode) {
            return Err(which.layout_error());
        }
        let desc = SurfaceDesc { slices: self.layers, ..self.desc };
        let layout = if msaa { NativeLayout::for_game_msaa(&desc, self.samples) } else { NativeLayout::for_game(&desc) }
            .map_err(|r| r.name())?;
        self.check_map_layout(which, self.base, &layout, desc.levels, self.layers)?;
        Ok(layout)
    }

    #[inline(always)]
    pub(super) fn take_plane_mips<P: EvaluationPolicy>(self, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
        take_raw_mips(evaluation, self.desc.levels)
    }

    #[inline(always)]
    pub(super) fn take_plane_samples<P: EvaluationPolicy>(self, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
        take_raw_samples(evaluation, self.samples)
    }

    #[inline(always)]
    pub(super) fn take_plane_swizzle<P: EvaluationPolicy>(self, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
        take_raw_swizzle(evaluation, self.desc.sw_mode)
    }

    #[cfg(test)]
    pub(super) fn with_raw_db_fixture(mut self, levels: u32, samples: u32, swizzle: u32) -> Self {
        self.desc.levels = levels;
        self.samples = samples;
        self.desc.sw_mode = swizzle;
        self
    }

    pub(super) fn raw_metadata(self, layer: u32) -> Result<Option<(GuestRange, bool)>, &'static str> {
        let Some(h) = self.htile else { return Ok(None) };
        // Gfx10Lib::HwlComputeHtileInfo: baseAlign is at least 2 KiB per
        // pipe. Mesa ac_init_gfx9_ds_surface programs the aligned metadata
        // base independently of the data base. HwlComputeHtileAddrFromCoord
        // returns ADDR_NOTIMPLEMENTED for numMipLevels > 1.
        if h.base & ((1 << 15) - 1) != 0 || !h.pipe_aligned || h.depth_sw_mode != 24 || self.desc.levels != 1 {
            return Err(metaclear::name::EXTENT_UNPROVEN);
        }
        let range = self.htile_layers((layer, 1)).ok_or(metaclear::name::EXTENT_UNPROVEN)?;
        Ok(Some((range, h.stencil)))
    }

    /// A residency upload reads guest bytes through this NativeLayout. The
    /// guest DB swizzle and HTILE controls are independent of Vulkan residency.
    pub(super) fn check_map_layout(
        self, which: DsPlane, base: u64, layout: &NativeLayout, levels: u32, layers: u32,
    ) -> Result<(), &'static str> {
        let head = layout.mips.first().ok_or(which.layout_error())?;
        if layout.repack || layout.thick.is_some() || self.layers != layers
            || self.desc.levels != levels || layout.mips.len() != levels as usize
        {
            return Err(which.layout_error());
        }
        let desc = SurfaceDesc {
            sw_mode: layout.sw, width: head.texel_w, height: head.texel_h,
            levels, slices: layers, ..self.desc
        };
        let mut ask = Self::from_native(base, desc, layout, layout.msaa.as_ref().map_or(1, |ms| ms.frags));
        // Registration uses the held backing, while the guest-byte copy
        // entry point additionally requires a plain representation.
        ask.htile = self.htile;
        self.check(which, ask, (0, levels), (0, layers))?;
        Ok(())
    }

    /// Candidate made solely from this held plane's normalized declaration.
    /// The caller still checks the image, base and requested intervals.
    pub(super) fn remap_reference_layout(self) -> Result<NativeLayout, &'static str> {
        let desc = SurfaceDesc { slices: self.layers, ..self.desc };
        if self.samples == 1 { NativeLayout::for_game(&desc) }
        else { NativeLayout::for_game_msaa(&desc, self.samples) }.map_err(|r| r.name())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DepthLayout {
    /// The depth plane; None only for a stencil-only guest (DB_Z_INFO.FORMAT 0 with DB_STENCIL_INFO.FORMAT 1, `S8_UINT`, covdbz4): it then
    /// has no depth plane at all and `stencil` is the only plane. At least one of the two is Some.
    pub(super) depth: Option<PlaneLayout>,
    pub(super) stencil: Option<PlaneLayout>,
    /// How the device holds the guest's depth values (`depth_formats::DepthConv`): `Exact` where the held format is the guest's own. A
    /// surface held in another format has no plain copy of its depth plane (the guest's bytes are not the image's); a 24 bit or 16 bit unorm
    /// held as a float or a 24 bit unorm is converted word by word (`depth_formats::DepthConv::word_mapped`).
    pub(super) conv: DepthConv,
}

impl DepthLayout {
    /// Whether the image's depth texels are the guest's own bytes (a transfer of the plane to or from guest memory is a copy).
    pub(super) fn guest_bytes_are_texels(self) -> bool {
        self.conv == DepthConv::Exact && self.depth.is_some()
    }

    /// The plane that carries the HTILE (the depth plane, or for a stencil-only guest the stencil plane): the HTILE is one allocation
    /// for the surface whichever plane names it.
    pub(super) fn htile_plane(self) -> Option<PlaneLayout> {
        self.depth.filter(|d| d.htile.is_some()).or(self.stencil.filter(|s| s.htile.is_some()))
    }

    /// The plane that fixes the surface's layer count and sample count: the depth plane, else the stencil plane.
    pub(super) fn anchor(self) -> PlaneLayout {
        self.depth.or(self.stencil).expect("a depth layout has a plane")
    }

    /// The depth plane of a layout asked only where the surface has one (the callers hold a depth aspect); a stencil-only layout names its
    /// layout refusal.
    pub(super) fn depth_plane(self) -> Result<PlaneLayout, &'static str> {
        self.depth.ok_or(name::TARGET_DEPTH_LAYOUT_CHANGED)
    }

    /// The depth plane of a layout known to have one (a test fixture's, or a twin texture's).
    #[cfg(test)]
    pub(crate) fn dz(self) -> PlaneLayout {
        self.depth.expect("the layout has a depth plane")
    }

    fn checked(self) -> Result<Self, &'static str> {
        let z = self.depth.map(|d| checked_range(d.base, d.stride, 0, d.layers).ok_or(name::TARGET_DEPTH_LAYOUT_CHANGED)).transpose()?;
        let s = self.stencil.map(|s| checked_range(s.base, s.stride, 0, s.layers).ok_or(name::TARGET_STENCIL_LAYOUT_CHANGED)).transpose()?;
        if z.zip(s).is_some_and(|(z, s)| intersects(z, s)) {
            return Err(name::TARGET_STENCIL_LAYOUT_CHANGED);
        }
        if let Some(plane) = self.htile_plane() {
            let meta = plane.meta_range().ok_or(metaclear::name::EXTENT_UNPROVEN)?;
            if z.is_some_and(|z| intersects(z, meta)) || s.is_some_and(|s| intersects(s, meta)) {
                return Err(metaclear::name::EXTENT_UNPROVEN);
            }
        }
        Ok(self)
    }

    pub(super) fn for_target(t: &TargetSpec, meta: Option<&MetaBind>, stencil: Option<GuestRange>) -> Result<Self, &'static str> {
        // AMD gc_10_3_0_sh_mask.h: DB_Z_INFO.TILE_SURFACE_ENABLE selects
        // HTILE. DB_STENCIL_INFO.TILE_STENCIL_DISABLE excludes stencil.
        let htile = if t.compressed {
            let (bind, h) = meta.and_then(|m| m.htile_layout().map(|h| (m, h))).ok_or(name::TARGET_DEPTH_STORAGE_CHANGED)?;
            let stride = htile_stride(t, h.pipe_aligned)?;
            if t.stencil && t.stencil_tiled == h.stencil_disabled {
                return Err(name::TARGET_STENCIL_STORAGE_CHANGED);
            }
            let expected = stride.checked_mul(u64::from(t.layers)).ok_or(metaclear::name::EXTENT_UNPROVEN)?;
            if bind.size? != expected {
                return Err(metaclear::name::EXTENT_UNPROVEN);
            }
            Some(Htile { base: h.base, stride, depth_sw_mode: t.sw_mode, pipe_aligned: h.pipe_aligned, stencil: !h.stencil_disabled })
        } else {
            None
        };
        // A stencil-only guest (`TargetSpec::has_depth` false) has no depth plane: the extent of the depth plane is not asked.
        let depth = t.has_depth().then(|| target_bytes(t, true)).transpose()?;
        let stride = |r: GuestRange, plane: DsPlane| {
            if t.layers == 0 || r.len % u64::from(t.layers) != 0 {
                return Err(plane.layout_error());
            }
            Ok(r.len / u64::from(t.layers))
        };
        let s = if t.stencil {
            let r = stencil.filter(|r| r.base == t.stencil_base).ok_or(name::TARGET_STENCIL_LAYOUT_CHANGED)?;
            let desc = stencil_desc(t);
            if stencil_bytes(t, t.stencil_sw_mode << 4, r.base)? != r {
                return Err(name::TARGET_STENCIL_LAYOUT_CHANGED);
            }
            Some(PlaneLayout::new(r.base, desc, stride(r, DsPlane::Stencil)?, t.samples, htile.filter(|_| t.stencil_tiled)))
        } else {
            None
        };
        let depth = match depth {
            Some(depth) => Some(PlaneLayout::new(depth.base, target_desc(t, true)?, stride(depth, DsPlane::Depth)?, t.samples, htile)),
            // Its one plane is the stencil's.
            None if s.is_none() => return Err(name::TARGET_STENCIL_LAYOUT_CHANGED),
            None => None,
        };
        let layout = Self { depth, stencil: s, conv: t.conv }.checked()?;
        layout.bind_view(t)?;
        Ok(layout)
    }

    pub(super) fn for_twin(s: &TextureSpec) -> Result<Self, &'static str> {
        if tsharp::guest_compression_enabled(&s.t.raw) || s.samples != 1 || s.dim == Dim::D3 || depth_twin(s.format).is_none() {
            return Err(name::TARGET_DEPTH_LAYOUT_CHANGED);
        }
        let native = s.layout.as_ref().map_err(|r| r.name())?;
        let plane = PlaneLayout::from_native(s.t.base, s.desc, native, s.samples);
        plane.check(DsPlane::Depth, plane, (s.base_level, s.view_levels), (s.base_layer, s.view_layers))?;
        Self { depth: Some(plane), stencil: None, conv: DepthConv::Exact }.checked()
    }

    fn bind_view(self, t: &TargetSpec) -> Result<(), &'static str> {
        if let Some(d) = self.depth {
            d.check(DsPlane::Depth, d, (0, 1), (t.slice, t.slice_count))?;
        }
        if let Some(s) = self.stencil {
            s.check(DsPlane::Stencil, s, (0, 1), (t.slice, t.slice_count))?;
        }
        Ok(())
    }

    pub(super) fn resized(self, layers: u32) -> Result<Self, &'static str> {
        let resize = |p: PlaneLayout, side| -> Result<PlaneLayout, &'static str> {
            let next = PlaneLayout { layers, ..p };
            let prefix = p.layers.min(layers);
            p.check(side, next, (0, p.desc.levels), (0, prefix))?;
            Ok(next)
        };
        Self {
            depth: self.depth.map(|d| resize(d, DsPlane::Depth)).transpose()?,
            stencil: self.stencil.map(|s| resize(s, DsPlane::Stencil)).transpose()?,
            conv: self.conv,
        }.checked()
    }

    pub(super) fn check_rebind(self, next: Self) -> Result<(), &'static str> {
        self.check_rebind_with(next, &NoDiag::default())
    }

    pub(super) fn check_rebind_with<D: ImageDiagnostics>(self, next: Self, diag: &D) -> Result<(), &'static str> {
        w::with_image_evaluation(diag, DEPTH_REBIND_ROW, DEPTH_REBIND_ROW.prerequisite,
            |eval| self.take_stencil_rebind(eval, next),
            || self.take_stencil_rebind(&mut Evaluation::<SealOff>::off(), next))?;
        w::with_image_evaluation(diag, DEPTH_REBIND_ROW, DEPTH_REBIND_ROW.prerequisite,
            |eval| self.take_depth_rebind(eval, next),
            || self.take_depth_rebind(&mut Evaluation::<SealOff>::off(), next))
    }

    #[inline(always)]
    fn check_stencil_rebind<P: EvaluationPolicy>(self, evaluation: &mut Evaluation<'_, P>, next: Self)
        -> Result<(), &'static str>
    {
        match (self.stencil, next.stencil) {
            (Some(old), Some(new)) => {
                if let Err(why) = old.check(DsPlane::Stencil, new, (0, 1), (0, old.layers.min(new.layers))) {
                    return rdna::decide!(P, evaluation, "image.depth.rebind.stencil.changed", Err(why));
                }
            }
            (None, None) => return rdna::decide!(P, evaluation, "image.depth.rebind.stencil.absent", Ok(())),
            _ => return rdna::decide!(P, evaluation, "image.depth.rebind.stencil.unpaired", Err(name::TARGET_STENCIL_LAYOUT_CHANGED)),
        }
        rdna::decide!(P, evaluation, "image.depth.rebind.stencil.match", Ok(()))
    }

    #[inline(always)]
    fn check_depth_rebind<P: EvaluationPolicy>(self, evaluation: &mut Evaluation<'_, P>, next: Self)
        -> Result<(), &'static str>
    {
        // A stencil-only layout rebinds only to a stencil-only one (no depth plane on either side matches; one side only changed).
        let checked = match (self.depth, next.depth) {
            // Held in another format: the image is not the surface of the other holding (its values are another quantity).
            _ if self.conv != next.conv => Err(name::TARGET_DEPTH_LAYOUT_CHANGED),
            (Some(old), Some(new)) => old.check(DsPlane::Depth, new, (0, 1), (0, old.layers.min(new.layers))).map(|_| ()),
            (None, None) => Ok(()),
            _ => Err(name::TARGET_DEPTH_LAYOUT_CHANGED),
        };
        match checked {
            Ok(()) => rdna::decide!(P, evaluation, "image.depth.rebind.depth.match", Ok(())),
            Err(why) => rdna::decide!(P, evaluation, "image.depth.rebind.depth.changed", Err(why)),
        }
    }

    #[inline(always)]
    pub(super) fn take_stencil_rebind<P: EvaluationPolicy>(self, evaluation: &mut Evaluation<'_, P>, next: Self)
        -> Result<(), &'static str>
    {
        let result = self.check_stencil_rebind(evaluation, next);
        rdna::consume_decision!(P, evaluation, "image.depth.rebind.stencil.consume", result)
    }

    #[inline(always)]
    pub(super) fn take_depth_rebind<P: EvaluationPolicy>(self, evaluation: &mut Evaluation<'_, P>, next: Self)
        -> Result<(), &'static str>
    {
        let result = self.check_depth_rebind(evaluation, next);
        rdna::consume_decision!(P, evaluation, "image.depth.rebind.depth.consume", result)
    }

    /// The rebind in the native order (`target_rebind_layout`: the stencil plane, then the depth plane, stopping at the first refusal);
    /// a refusal after the stop is a research line (`NativeStop`).
    pub(super) fn observe_rebind(self, next: Self, stop: &mut super::super::issue::allwhy::NativeStop, evidence: &mut super::super::issue::allwhy::Evidence) {
        let stencil = self.check_stencil_rebind(&mut Evaluation::<SealOff>::off(), next);
        let depth = self.check_depth_rebind(&mut Evaluation::<SealOff>::off(), next);
        for check in [stencil, depth] {
            if let Err(name) = check {
                stop.refuse(evidence, name, None);
            }
        }
    }

    pub(super) fn plane(self, which: DsPlane) -> Result<PlaneLayout, &'static str> {
        match which {
            DsPlane::Depth => self.depth.ok_or(which.layout_error()),
            DsPlane::Stencil => self.stencil.ok_or(which.layout_error()),
        }
    }

    pub(super) fn matches_target(self, t: &TargetSpec, h: Option<HtileLayout>) -> bool {
        let matches_plane = |p: PlaneLayout, base, sw| {
            (p.base, p.desc.sw_mode, p.desc.width, p.desc.height, p.samples) == (base, sw, t.width, t.height, t.samples)
        };
        let backing = self.htile_plane().and_then(|p| p.htile).map(|m| HtileLayout { base: m.base, pipe_aligned: m.pipe_aligned, stencil_disabled: !m.stencil, vrs_encoding: 0 });
        let depth_matches = match self.depth {
            Some(p) => t.has_depth() && matches_plane(p, t.base, t.sw_mode),
            None => !t.has_depth(),
        };
        depth_matches && self.conv == t.conv && h == backing && t.layers <= self.anchor().layers
            && match (self.stencil, t.stencil) {
                (Some(p), true) => matches_plane(p, t.stencil_base, t.stencil_sw_mode) && p.htile.is_some() == t.stencil_tiled,
                (None, false) => true,
                _ => false,
            }
            && self.bind_view(t).is_ok()
    }

    pub(super) fn written_dependencies(self, layers: (u32, u32), aspects: vk::ImageAspectFlags) -> [Option<GuestRange>; 2] {
        let (first, count) = layers;
        let depth = aspects.contains(vk::ImageAspectFlags::DEPTH);
        let stencil = aspects.contains(vk::ImageAspectFlags::STENCIL);
        let range = |p: PlaneLayout| checked_range(p.base, p.stride, first, count);
        [
            self.stencil.filter(|_| stencil).and_then(range),
            self.htile_plane().and_then(|p| p.meta_plane()).filter(|_| depth || (stencil && self.stencil.is_some_and(|p| !p.is_plain()))).and_then(range),
        ]
    }

    pub(super) fn metadata_layers_meeting(self, write: GuestRange) -> Option<(u32, u32)> {
        self.htile_plane()?.meta_plane()?.layers_meeting(write)
    }

    pub(super) fn htile_range(self) -> Option<GuestRange> {
        self.htile_plane()?.meta_range()
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    pub(super) fn invalidate_unknown_depth_writes(&mut self) {
        self.stencil_lose_all();
        let bases: Vec<_> = self.active.surfaces.iter().filter_map(|(b, e)| e.depth_layout.is_some().then_some(*b)).collect();
        for base in bases {
            self.take_from_partner(base, super::alias::Marks::Whole);
        }
        for p in self.contents.parked.values_mut().flatten() {
            p.shadowed |= p.e.depth_layout.is_some();
        }
    }

    /// A sampled view's growth of a depth image to `layers` layers against the device's own limit: Vulkan
    /// VkPhysicalDeviceLimits::maxImageArrayLayers is "the maximum number of layers (arrayLayers) for an image", read from
    /// the device's report (`offer::current`). Over it, the named stop `depth_layers_over_device_limit`. A run with no
    /// device report checks nothing here (image creation then decides). Cost: one compare per growth, none per frame.
    pub(super) fn depth_layers_fit_device(&self, layers: u32) -> Result<(), &'static str> {
        let offer = crate::gpu::offer::current();
        #[cfg(test)]
        let offer = self.active.create_offer.as_ref().or(offer);
        match offer {
            Some(o) if layers > o.report.limits.max_image_array_layers => Err(name::DEPTH_LAYERS_OVER_DEVICE_LIMIT),
            _ => Ok(()),
        }
    }

    pub(super) fn preflight_growth(&self, base: u64, layers: u32, locations: bool, rec: &dyn Recorder) -> Result<Option<DepthLayout>, &'static str> {
        self.preflight_growth_with(base, layers, locations, rec, || self.depth_bindings.depth_pattern.is_some_and(|(_, custom)| custom))
    }

    pub(super) fn preflight_growth_with(&self, base: u64, layers: u32, locations: bool, rec: &dyn Recorder,
        has_pattern: impl FnOnce() -> bool) -> Result<Option<DepthLayout>, &'static str> {
        self.admit_preflight_growth(&mut Evaluation::off(), base, layers, locations, rec, has_pattern)
    }

    #[inline(always)]
    pub(super) fn admit_preflight_growth<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>,
        base: u64, layers: u32, locations: bool, rec: &dyn Recorder, has_pattern: impl FnOnce() -> bool,
    ) -> Result<Option<DepthLayout>, &'static str> {
        let resize = self.preflight_growth_predicate(evaluation, base, layers, locations, rec, has_pattern);
        rdna::consume_decision!(P, evaluation, "draw.depth.resize_preflight.consume", resize)
    }

    fn preflight_growth_predicate<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>,
        base: u64, layers: u32, locations: bool, rec: &dyn Recorder, has_pattern: impl FnOnce() -> bool,
    ) -> Result<Option<DepthLayout>, &'static str> {
        // The target only requests resize for an already held depth image.
        let Some(e) = self.active.surfaces.get(&base) else { return Ok(None) };
        if !e.aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
            return Ok(None);
        }
        // A target reaching this preflight passed target_bound_plane for
        // each enabled aspect. Target images have one mip, so that check
        // proved these same subresources. Other callers still check here.
        e.checked_plane(DsPlane::Depth, e.image, (0, e.levels), (0, e.layers))?;
        if e.aspect.contains(vk::ImageAspectFlags::STENCIL) {
            e.checked_plane(DsPlane::Stencil, e.image, (0, e.levels), (0, e.layers))?;
        }
        // VK_EXT_sample_locations requires the locations last used to render in
        // preserving barriers. The recorder carries that history across the
        // copy. A remake also needs the pattern validated by draw preflight.
        if e.samples > 1 {
            let missing_history = e.locations && rec.depth_image_initial(e.image).is_none();
            let unproved_remake = locations && !has_pattern();
            if missing_history || unproved_remake {
                return rdna::decide!(P, evaluation, "draw.depth.resize_preflight.locations", Err(name::IMAGE_DEPTH_LOCATIONS));
            }
        }
        if layers < e.layers {
            // A draw resize asks for max(requested layers, held layers).
            // Preserve the refusal for other callers of this preflight.
            return Err(name::TARGET_DEPTH_LAYOUT_CHANGED);
        }
        match e.depth_layout.ok_or(name::TARGET_DEPTH_LAYOUT_CHANGED).and_then(|layout| layout.resized(layers)) {
            Ok(layout) => rdna::decide!(P, evaluation, "draw.depth.resize_preflight.resized", Ok(Some(layout))),
            // Target rebind retained the plane geometry. The requested
            // growth was checked by target_import_layout already, or a
            // sample-location remake retains the held, checked layer count.
            Err(why) => Err(why),
        }
    }

    #[inline(always)]
    fn texture_plane_owner<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>, base: u64) -> Option<(DsPlane, u64)> {
        if let Some(&owner) = self.depth_bindings.stencil_of.get(&base) {
            rdna::decide!(P, evaluation, "image.depth.texture_plane.stencil", Some((DsPlane::Stencil, owner)))
        } else if self.active.surfaces.get(&base).is_some_and(|e| e.aspect.contains(vk::ImageAspectFlags::DEPTH)) {
            rdna::decide!(P, evaluation, "image.depth.texture_plane.depth", Some((DsPlane::Depth, base)))
        } else {
            rdna::decide!(P, evaluation, "image.depth.texture_plane.outside", None)
        }
    }

    #[inline(always)]
    pub(super) fn take_texture_owner<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>, base: u64) -> Option<(DsPlane, u64)> {
        let owner = self.texture_plane_owner(evaluation, base);
        rdna::consume_decision!(P, evaluation, "image.depth.texture_plane.consume", owner)
    }

    #[inline(always)]
    fn lookup_texture_plane<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>,
        which: DsPlane, owner: u64,
    ) -> Result<&Entry, &'static str> {
        match self.active.surfaces.get(&owner) {
            Some(entry) => rdna::decide!(P, evaluation, "image.depth.texture_held.present", Ok(entry)),
            // The owner lookup and this access share the same immutable store.
            // Preserve the refusal if an invalid incarnation reaches this read.
            None => Err(which.layout_error()),
        }
    }

    #[inline(always)]
    pub(super) fn take_held_texture<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>,
        which: DsPlane, owner: u64,
    ) -> Result<&Entry, &'static str> {
        let entry = self.lookup_texture_plane(evaluation, which, owner);
        rdna::consume_decision!(P, evaluation, "image.depth.texture_held.consume", entry)
    }

    pub(super) fn preflight_texture_planes(&self, arena: &dyn Arena, words: &[u32; 8], write: bool, uses: ImageUses) -> Result<Option<TextureSpec>, &'static str> {
        let base = Tsharp::decode(words).base;
        let diag = &self.contents.ledger.diagnostics;
        let owner = w::with_image_evaluation(diag, TEXTURE_PLANE, TEXTURE_PLANE.prerequisite,
            |eval| self.take_texture_owner(eval, base),
            || self.take_texture_owner(&mut Evaluation::<SealOff>::off(), base));
        let Some((which, owner)) = owner else { return Ok(None); };
        let e = w::with_image_evaluation(diag, TEXTURE_HELD, TEXTURE_HELD.prerequisite,
            |eval| self.take_held_texture(eval, which, owner),
            || self.take_held_texture(&mut Evaluation::<SealOff>::off(), which, owner))?;
        let conflict = w::with_image_evaluation(diag, TEXTURE_COMPRESSION, TEXTURE_COMPRESSION.prerequisite,
            |eval| take_stencil_conflict(eval, which, e, words),
            || take_stencil_conflict(&mut Evaluation::<SealOff>::off(), which, e, words));
        if conflict {
            return Err(name::TEXTURE_STENCIL_COMPRESSION_ON_PLAIN_PLANE);
        }
        let uses = if write { ImageUses { store: true, ..uses } } else { uses };
        let s = texture_spec_view(words, self.texture_decode.lax_unread, uses, write)?;
        if which == DsPlane::Depth {
            // Same-base colour aliases are decided by reshape and its writer history.
            if !self.facts(base).is_some_and(|f| reads_depth_plane(&f, &s)) {
                return Ok(None);
            }
            let native_only = e.native_only_depth_read(&s, write);
            w::with_image_evaluation(diag, TEXTURE_DEPTH, TEXTURE_DEPTH.prerequisite,
                |eval| e.take_texture_range(eval, which, &s, write, native_only),
                || e.texture_plane_range(which, &s, write, native_only))?;
        } else {
            w::with_image_evaluation(diag, TEXTURE_STENCIL, TEXTURE_STENCIL.prerequisite,
                |eval| e.take_texture_range(eval, which, &s, write, false),
                || e.texture_plane_range(which, &s, write, false))?;
            let levels = (s.base_level, s.view_levels);
            let layers = (s.base_layer, s.view_layers);
            w::with_image_evaluation(diag, TEXTURE_STENCIL_READ, TEXTURE_STENCIL_READ.prerequisite,
                |eval| e.take_stencil_read(eval, arena, e.image, levels, layers),
                || e.check_stencil_read(arena, e.image, levels, layers))?;
        }
        Ok(Some(s))
    }

    pub(super) fn observe_texture_planes(&self, arena: &dyn Arena, words: &[u32; 8], write: bool, spec: Option<&TextureSpec>,
        stop: &mut super::super::issue::allwhy::NativeStop, evidence: &mut super::super::issue::allwhy::Evidence) {
        let base = Tsharp::decode(words).base;
        let visit = |part, outcome, reason| self.contents.ledger.diagnostics.what_if(|v| v.check(w::DEPTH_PLANE, part, outcome, Some(base), reason));
        let Some((which, owner)) = self.texture_plane_owner(&mut Evaluation::<SealOff>::off(), base) else {
            visit(0, Outcome::NotApplicable("texture_is_not_a_tracked_db_plane"), None);
            return;
        };
        let Some(e) = self.active.surfaces.get(&owner) else {
            visit(1, Outcome::Exact(false), Some(which.layout_error()));
            visit(5, Outcome::Unresolved("held_depth_image"), None);
            stop.refuse(evidence, which.layout_error(), None);
            evidence.unevaluated("texture_plane_view:held_image");
            return;
        };
        // The native order (`preflight_texture_planes`): the plain-plane compression conflict, the descriptor, then the plane's range and
        // the stencil read, stopping at the first refusal. After the stop the later checks are research lines and their survey row is
        // `earlier_texture_plane_predicate_refused` (`NativeStop`).
        let conflict = plain_stencil_conflict(which, e, words);
        visit(2, Outcome::Exact(!conflict), conflict.then_some(name::TEXTURE_STENCIL_COMPRESSION_ON_PLAIN_PLANE));
        if conflict {
            stop.refuse(evidence, name::TEXTURE_STENCIL_COMPRESSION_ON_PLAIN_PLANE, Some(format!("stencil={base:#x} owner={owner:#x}")));
        }
        let Some(s) = spec else {
            visit(5, Outcome::Unresolved("valid_texture_descriptor"), None);
            evidence.unevaluated("texture_plane_view:valid_descriptor");
            return;
        };
        match which {
            DsPlane::Depth if self.facts(base).is_some_and(|f| reads_depth_plane(&f, s)) => {
                let check = e.texture_plane_range(which, s, write, e.native_only_depth_read(s, write));
                if let Err(why) = check {
                    stop.refuse(evidence, why, None);
                }
            }
            DsPlane::Stencil => match e.check_texture_plane(which, s, write) {
                Err(why) => {
                    visit(5, Outcome::Unresolved("proved_stencil_plane_view"), None);
                    stop.refuse(evidence, why, None);
                    evidence.unevaluated("texture_stencil_read:proved_plane_view");
                }
                Ok(()) => {
                    let check = e.check_stencil_read(arena, e.image, (s.base_level, s.view_levels), (s.base_layer, s.view_layers));
                    if stop.at().is_none() {
                        visit(5, Outcome::Exact(check.is_ok()), check.as_ref().err().copied());
                    } else {
                        visit(5, Outcome::Unresolved("earlier_texture_plane_predicate_refused"), check.as_ref().err().copied());
                    }
                    if let Err(why) = check {
                        stop.refuse(evidence, why, None);
                    }
                }
            },
            _ => visit(3, Outcome::NotApplicable("texture_routes_as_colour_alias"), None),
        }
    }

    /// A plain sampled descriptor can select texels already held in a native
    /// depth aspect backed by HTILE on the guest. Use the same proof for the
    /// view, the read-only survey and the source of a strict pre-draw copy.
    ///
    /// A raw read (T# compression off) does not consult HTILE (RDNA2 ISA, image resource table, bit 213 "Compression Enable" is what turns the
    /// metadata on; Mesa `ac_descriptors` / radv put the HTILE address in the descriptor only with it): the plane's bytes are what the read
    /// returns, and an HTILE fill that is pending over them changes none of those bytes. So no pending fill refuses a raw read, and none is
    /// taken: the fill stays pending for the DB bind or the compression-on read that does consult it (`take_sampled_depth_fill`).
    pub(super) fn check_sampled_depth(&self, e: &Entry, s: &TextureSpec) -> Result<(), &'static str> {
        self.sampled_depth_checked(e, s, false).map(|_| ())
    }

    /// [`Self::check_sampled_depth`] for the bind of a sampled view. `owed_ok` (`--run-all` only, `ImageStore::set_run_all`): bytes a
    /// refused or tainted writer owes are no refusal; `Ok(true)` says they are owed, and the caller notes the read as a taint
    /// (`NativeImages::note_owed_read`). Every other refusal stands. Strict and live pass `false` and see the same refusals as before.
    pub(super) fn check_sampled_depth_owed(&self, e: &Entry, s: &TextureSpec, owed_ok: bool) -> Result<bool, &'static str> {
        self.sampled_depth_checked(e, s, owed_ok)
    }

    fn sampled_depth_checked(&self, e: &Entry, s: &TextureSpec, owed_ok: bool) -> Result<bool, &'static str> {
        let native_only = e.native_only_depth_read(s, false);
        let range = e.texture_plane_range(DsPlane::Depth, s, false, native_only)?;
        if !native_only {
            return Ok(false);
        }
        // A raw read: HTILE is not consulted, so a pending fill over it is not a refusal (`htile_blind`).
        self.held_depth_texels_with(e, s.t.base, range, (s.base_level, s.view_levels), (s.base_layer, s.view_layers), owed_ok, true)
    }

    /// `range` is the layout-checked guest data range for these subresources.
    pub(super) fn check_held_depth_texels(&self, e: &Entry, base: u64, range: GuestRange, levels: (u32, u32), layers: (u32, u32)) -> Result<(), &'static str> {
        self.held_depth_texels(e, base, range, levels, layers, false).map(|_| ())
    }

    /// The proof of `check_held_depth_texels`. A writer of the texels or of their HTILE that was refused or skipped leaves them owed
    /// (`read_before_write`): refused, or with `owed_ok` carried on as `Ok(true)` after every other check has passed (a read of
    /// bytes owed by a tainted writer is a taint with that writer's roots, owner G271). The ledger's own refusal by that name
    /// (a level a refused writer owes) is the same case. Any other name is refused as before.
    ///
    /// A pending HTILE fill over the layers is a refusal of every reader but a raw sampled read (the copies and stand-ins that read the plane to
    /// keep it: the guest's tiles are in a state the plane does not hold). Cost: the same range lookups as before; no allocation.
    pub(super) fn held_depth_texels(&self, e: &Entry, base: u64, range: GuestRange, levels: (u32, u32), layers: (u32, u32), owed_ok: bool) -> Result<bool, &'static str> {
        self.held_depth_texels_with(e, base, range, levels, layers, owed_ok, false)
    }

    /// `htile_blind`: the reader is a raw sampled read, which does not consult HTILE, so a pending HTILE fill over the layers is no refusal: the
    /// plane's bytes stand as the engine holds them (item 4 of unit Z, fix round; the sources are at `check_sampled_depth`). The cells a write
    /// over the HTILE alone marked owed are no refusal either (`raw_depth_meta_only`). Every other check stands.
    #[allow(clippy::too_many_arguments)]
    fn held_depth_texels_with(&self, e: &Entry, base: u64, range: GuestRange, (level, levels): (u32, u32), layers: (u32, u32), owed_ok: bool, htile_blind: bool) -> Result<bool, &'static str> {
        if e.touched != self.contents.frame_no {
            return Err(name::CARRY_INCOMPLETE);
        }
        let last_level = level + levels - 1;
        let proof = e.depth_layout.ok_or(name::TARGET_DEPTH_LAYOUT_CHANGED)?;
        let meta = proof.htile_plane().and_then(|p| p.htile_layers(layers)).ok_or(metaclear::name::EXTENT_UNPROVEN)?;
        // A raw read of cells their own recorded write homes is not owed by a write over their HTILE alone (`raw_depth_meta_only`).
        let raw = || self.raw_depth_meta_only(base, (level, last_level), layers);
        let pending = !htile_blind && self.refills.meta.find(meta.base, meta.base + meta.len) != metaclear::Found::None;
        if pending || (self.refill_view_owed(base, (level, last_level), layers) && !raw()) {
            if pending {
                self.note_guest_compressed("held_depth_htile_fill_pending", meta.base, Some(meta));
            } else {
                self.note_guest_compressed("held_depth_cells_owed", range.base, Some(range));
            }
            return Err(name::IMAGE_GUEST_BYTES_COMPRESSED);
        }
        let mut owed = false;
        if self.contents.ledger.homes.has_skipped_writer(range.base, range.base + range.len)
            || (self.contents.ledger.homes.has_skipped_writer(meta.base, meta.base + meta.len) && !raw())
        {
            if !owed_ok {
                return Err(hole::READ_BEFORE_WRITE);
            }
            owed = true;
        }
        match self.contents.ledger.unproven(base, level, last_level, layers, e.holes_for_plane(DsPlane::Depth, layers), e.incomplete) {
            Some((hole::READ_BEFORE_WRITE, _)) if owed_ok => owed = true,
            Some((why, _)) => return Err(why),
            None => {}
        }
        Ok(owed)
    }
}

/// What one HTILE word (Z-only layout) says to a read that consults HTILE: the fast-clear word of depth 0.0 or 1.0 is a clear to that
/// value, the uncompressed word says the plane's bytes are the data. Mesa `ac_descriptors.h` (`HTILE_Z_CLEAR_REG`: "This only clears HiZ and
/// sets the Z/S state to cleared. The DB register contain the full clear values"; `HTILE_Z_UNCOMPRESSED`), PAL `Gfx9Htile::GetClearValue`
/// (`metaclear::htile_word`: the word keeps the depth in 14 bits, so it names the value exactly only at the endpoints), radv
/// `radv_is_fast_clear_depth_allowed` (a texture-compatible HTILE is fast cleared to 0.0 or 1.0 only: the texture unit has no DB_DEPTH_CLEAR to ask).
/// With no register recorded beside the word, these are the values the word proves. Every word is covered:
/// - zmask 0 and the word of depth 0.0 or 1.0: `Clear` of that depth, by `metaclear::htile_clear` (its format rules stand: `CLEAR_INEXACT`
///   for D16 other than 0 and 1, `HTILE_WORD` for a format that has no clear);
/// - zmask 0xF: `Plain`, whatever the Z range (`metaclear::htile_parts`);
/// - zmask 0 with any other Z range: the value is an interior depth the word holds in 14 bits and the full value is in DB_DEPTH_CLEAR, which
///   this function does not carry: `CLEAR_INEXACT` (`sampled_parts` reads it from the registers the fill was recorded with);
/// - zmask 1 to 0xE (compressed Z planes, an AMD encoding no held source defines): `HTILE_WORD`.
pub(super) fn sampled_word(word: u32, format: vk::Format) -> Result<TileWord, &'static str> {
    for depth in [0.0f32, 1.0] {
        if word == metaclear::htile_word(depth, false) {
            return metaclear::htile_clear(word, depth.to_bits(), 0, true, format).map(|c| TileWord::Clear(c.depth.to_bits()));
        }
    }
    match metaclear::htile_parts(word, 0, 0, true, format) {
        Ok(p) if p.depth == metaclear::Part::Plain => Ok(TileWord::Plain),
        _ if word & 0xF == 0 => Err(metaclear::name::CLEAR_INEXACT),
        _ => Err(metaclear::name::HTILE_WORD),
    }
}

/// What one HTILE word says to a read that consults HTILE, aspect by aspect, with the clear registers its fill was recorded with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SampledParts {
    pub depth: TileWord,
    /// The stencil half (only in the layout with stencil results): a clear to DB_STENCIL_CLEAR's low byte, or the plane's bytes.
    pub stencil: Option<TileWord>,
    /// The DB_DEPTH_CLEAR bits the word is the fast-clear word of (`MetaKind::Htile`), and the stencil value of the layout.
    pub depth_bits: u32,
    pub stencil_clear: u32,
}

/// [`sampled_word`] for both layouts, with the clear registers the fill was recorded with (`metaclear::Pending::regs_of`). The registers only
/// ever name a value the word itself proves: a word counts as the clear of DB_DEPTH_CLEAR only when it is exactly the fast-clear word of that
/// value (`metaclear::htile_parts`), so a register that is not the one the fill was made with (a stale capture) names nothing and the word is
/// read alone. Every value of the word and of the registers has an answer:
/// - Z-only layout: the word alone (`sampled_word`) when it says anything; else, with registers, an interior-depth fast-clear word of
///   DB_DEPTH_CLEAR is `Clear` of that depth (Vulkan clears the f32 exactly; D16 keeps `CLEAR_INEXACT`: only 0 and 1 are exact there);
///   without registers `CLEAR_INEXACT`;
/// - layout with stencil results: needs DB_STENCIL_CLEAR (the stencil value is not in the word: Mesa "The DB register contain the full clear
///   values"), so without registers it is `STENCIL_REGS`; with them each aspect is read by `metaclear::htile_parts` for DB_DEPTH_CLEAR, then
///   0.0 and 1.0; the stencil half is `Clear` of the register's low byte (smem 0), `Plain` (smem 3), or `HTILE_WORD` (smem 1 and 2, an AMD
///   encoding no source defines). A format that is not D32_SFLOAT_S8_UINT is `HTILE_WORD`.
/// Pure. Cost: a few comparisons.
pub(super) fn sampled_parts(word: u32, format: vk::Format, stencil_layout: bool, regs: Option<metaclear::ClearRegs>) -> Result<SampledParts, &'static str> {
    use metaclear::Part;
    let valid = |bits: u32| (0.0..=1.0).contains(&f32::from_bits(bits));
    let plain_bits = regs.map(|r| r.depth_bits).filter(|&b| valid(b)).unwrap_or(0.0f32.to_bits());
    if !stencil_layout {
        let alone = sampled_word(word, format);
        return match alone {
            Ok(depth) => Ok(SampledParts { depth, stencil: None, depth_bits: match depth { TileWord::Clear(bits) => bits, TileWord::Plain => plain_bits }, stencil_clear: 0 }),
            Err(why) => {
                if let Some(r) = regs
                    && let Ok(p) = metaclear::htile_parts(word, r.depth_bits, 0, true, format)
                    && p.depth == Part::Clear
                {
                    return Ok(SampledParts { depth: TileWord::Clear(p.depth_value.to_bits()), stencil: None, depth_bits: r.depth_bits, stencil_clear: 0 });
                }
                Err(why)
            }
        };
    }
    let Some(regs) = regs else { return Err(sampled_why::STENCIL_REGS) };
    let Some(stencil) = regs.stencil_clear else { return Err(sampled_why::STENCIL_REGS) };
    let mut first = None;
    for depth_bits in [regs.depth_bits, 0.0f32.to_bits(), 1.0f32.to_bits()] {
        match metaclear::htile_parts(word, depth_bits, stencil, false, format) {
            Ok(p) => {
                let part = |part: Part, value: u32| match part { Part::Clear => TileWord::Clear(value), Part::Plain => TileWord::Plain };
                return Ok(SampledParts {
                    depth: part(p.depth, p.depth_value.to_bits()),
                    stencil: p.stencil.map(|s| part(s, p.stencil_value)),
                    depth_bits,
                    stencil_clear: stencil & 0xFF,
                });
            }
            Err(why) => {
                first.get_or_insert(why);
            }
        }
    }
    Err(first.unwrap_or(metaclear::name::HTILE_WORD))
}

/// What a pending HTILE fill over the layers a sampled read names asks of the engine's depth image (`NativeImages::sampled_fill_plan`).
struct SampledFill {
    /// The target description of the held layout, for the engine's own HTILE clear (`check_htile_clear`, `htile_by_parts`).
    t: TargetSpec,
    m: MetaBind,
    /// The HTILE bytes of the read's layers.
    meta: GuestRange,
    layers: (u32, u32),
    what: SampledWhat,
}

enum SampledWhat {
    /// One fill holds the HTILE of every layer of the read.
    Whole { fill: metaclear::MetaFill, parts: SampledParts },
    /// Fills reach some tiles of the layers: the rectangles of the cleared tiles of each aspect, with their values.
    Partial { jobs: Vec<depth_restore::ClearRegion>, clear_tiles: u32, plain_tiles: u32 },
}

/// The names the trace line `NFRAME LIVE sampled_depth_fill` gives a fill the sampled read could not take (each is a refusal of the read it
/// belongs to, `image_guest_bytes_compressed`, when the read consults HTILE).
mod sampled_why {
    /// The layout with stencil results needs DB_STENCIL_CLEAR (and DB_DEPTH_CLEAR) recorded with the fill (`metaclear::ClearRegs`), and the
    /// capture that records them is not wired where the fill is recorded: the fill was recorded without them.
    pub const STENCIL_REGS: &str = "htile_stencil_layout_no_clear_registers";
    pub const STENCIL_PLANE: &str = "htile_stencil_layout_no_stencil_plane";
    pub const SAMPLES: &str = "partial_samples";
    pub const NOT_OWED_BY_WORDS: &str = "partial_not_owed_by_words";
    pub const NO_TILE: &str = "partial_no_tile_reached";
    pub const NOT_RECORDED: &str = "whole_not_recorded";
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The pending HTILE fill over the HTILE bytes of `layers` of the depth image `e`, read as the depth clear it is (`sampled_parts`), or why not.
    /// Pure: nothing is recorded or changed. Ok(None): no fill is pending there (or the image has no HTILE to fill). Err: the name of what
    /// stops it (a refusal of `check_htile_clear`, `sampled_parts`, or `sampled_why`); the fill stays pending.
    /// The clear registers come from the fill (`metaclear::Pending::regs_of`): with them an interior depth word and the stencil half of the
    /// layout with stencil results are read; without them those two keep their names (`CLEAR_INEXACT`, `STENCIL_REGS`).
    /// Cost: one lookup while nothing is pending; a partial fill walks its tiles (about 0.2 ms at 1080p, twice with stencil results), once.
    fn sampled_fill_plan(&self, e: &Entry, layers: (u32, u32)) -> Result<Option<SampledFill>, &'static str> {
        use metaclear::{Found, name as mname};
        if self.refills.meta.is_empty() {
            return Ok(None);
        }
        let Some(proof) = e.depth_layout else { return Ok(None) };
        let Some(depth) = proof.depth else { return Ok(None) };
        let Some(h) = depth.htile else { return Ok(None) };
        let Some(meta) = depth.htile_layers(layers) else { return Ok(None) };
        let end = meta.base.checked_add(meta.len).ok_or(mname::EXTENT_UNPROVEN)?;
        let found = self.refills.meta.find(meta.base, end);
        if found == Found::None {
            return Ok(None);
        }
        let stencil_layout = h.stencil;
        let full = depth.htile_layers((0, depth.layers)).ok_or(mname::EXTENT_UNPROVEN)?;
        let stencil = proof.stencil;
        // The layout with stencil results has a stencil plane to clear: the image must hold it, tiled by this HTILE.
        if stencil_layout && (stencil.is_none_or(|p| p.htile.is_none()) || !e.aspect.contains(vk::ImageAspectFlags::STENCIL)) {
            return Err(sampled_why::STENCIL_PLANE);
        }
        let t = TargetSpec {
            base: depth.base, format: e.format, width: depth.desc.width, height: depth.desc.height, layers: depth.layers,
            slice: layers.0, slice_count: layers.1, sw_mode: depth.desc.sw_mode, compressed: true,
            stencil: stencil.is_some(), stencil_base: stencil.map_or(0, |p| p.base),
            stencil_tiled: stencil.is_some_and(|p| p.htile.is_some()), stencil_sw_mode: stencil.map_or(0, |p| p.desc.sw_mode),
            samples: depth.samples, mip: 0, levels: depth.desc.levels, form: ColorForm::Plain, conv: proof.conv,
        };
        let kind = |depth_bits: u32, stencil_clear: u32| MetaKind::Htile { depth_bits, stencil_clear, tile_stencil_disabled: !stencil_layout };
        let m = MetaBind { base: h.base, size: Ok(full.len), pipe_aligned: h.pipe_aligned, kind: kind(0, 0) };
        let guest = t.guest_format();
        let regs_of = |f: &metaclear::MetaFill| self.refills.meta.regs_of(f);
        match found {
            Found::None => Ok(None),
            Found::Whole(fill) => {
                let parts = sampled_parts(fill.word, guest, stencil_layout, regs_of(&fill))?;
                let m = MetaBind { kind: kind(parts.depth_bits, parts.stencil_clear), ..m };
                let clear = metaclear::DepthClear { depth: f32::from_bits(parts.depth_bits), stencil: stencil_layout.then_some(parts.stencil_clear) };
                e.check_htile_clear(m, &t, layers, clear)?;
                // The uncompressed word leaves the plane's bytes standing: only where the words alone owed them (`lift_htile_marks`).
                if parts.depth == TileWord::Plain && !self.htile_lift_ready(t.base, layers) {
                    return Err(mname::HTILE_WORD);
                }
                Ok(Some(SampledFill { t, m, meta, layers, what: SampledWhat::Whole { fill, parts } }))
            }
            Found::Partial(_) => {
                // The words are placed per tile only where addrlib's placement is proven (`PlaneLayout::raw_metadata`: one level, 32 KiB
                // aligned pipe-aligned HTILE of a 64 KiB depth swizzle) and for the sample counts the table has (1, 2, 4, 8:
                // `sparse/depth_remap.rs::htile_offset`; any other count is `EXTENT_UNPROVEN` from `plan_tiles`). One HTILE dword covers
                // the 8 x 8 pixels of every sample, and `vkCmdClearAttachments` clears all samples of a rectangle, so a multisampled image
                // is planned and cleared by rectangles of pixels exactly as a single sample one is.
                if e.samples != depth.samples {
                    return Err(sampled_why::SAMPLES);
                }
                if !self.htile_lift_ready(t.base, layers) {
                    return Err(sampled_why::NOT_OWED_BY_WORDS);
                }
                let none = metaclear::DepthClear { depth: 0.0, stencil: stencil_layout.then_some(0) };
                e.check_htile_clear(m, &t, layers, none)?;
                let runs: Vec<metaclear::MetaFill> = self.refills.meta.runs_meeting(meta.base, end).to_vec();
                let read_depth = |f: &metaclear::MetaFill| sampled_parts(f.word, guest, stencil_layout, regs_of(f)).map(|p| p.depth);
                let read_stencil = |f: &metaclear::MetaFill| sampled_parts(f.word, guest, stencil_layout, regs_of(f))
                    .and_then(|p| p.stencil.ok_or(mname::HTILE_WORD));
                let (mut clear_tiles, mut plain_tiles) = (0u32, 0u32);
                let mut jobs = Vec::new();
                for layer in layers.0..layers.0 + layers.1 {
                    let Some((range, _)) = depth.raw_metadata(layer)? else { return Err(mname::EXTENT_UNPROVEN) };
                    let plan = plan_tiles((t.width, t.height), depth.samples, layer, range, &runs, &read_depth)?;
                    clear_tiles += plan.clear_tiles;
                    plain_tiles += plan.plain_tiles;
                    jobs.extend(plan.rects.into_iter().map(|(bits, rect)| depth_restore::ClearRegion {
                        region: Rectangle { plane: DsPlane::Depth, layer, level: 0, rect },
                        value: bits,
                    }));
                    if stencil_layout {
                        // The stencil half of the same words: its own tiles (smem 0 cleared to DB_STENCIL_CLEAR, smem 3 the plane's bytes).
                        let plan = plan_tiles((t.width, t.height), depth.samples, layer, range, &runs, &read_stencil)?;
                        jobs.extend(plan.rects.into_iter().map(|(value, rect)| depth_restore::ClearRegion {
                            region: Rectangle { plane: DsPlane::Stencil, layer, level: 0, rect },
                            value,
                        }));
                    }
                }
                if clear_tiles + plain_tiles == 0 {
                    return Err(sampled_why::NO_TILE);
                }
                Ok(Some(SampledFill { t, m, meta, layers, what: SampledWhat::Partial { jobs, clear_tiles, plain_tiles } }))
            }
        }
    }

    /// A read of the depth image at `base` over `layers` that consults HTILE (T# compression on: the descriptor names the HTILE, RDNA2 ISA
    /// bit 213 "Compression Enable"; Mesa puts the HTILE address in the descriptor only with it) with a pending HTILE fill over their HTILE:
    /// the fill is what the texture unit returns for the tiles it clears, so it is the depth clear the game issued, taken the way the target
    /// bind takes it (`planes.rs::meta_clear`) before the read is bound:
    /// - a whole fill of a clear word: `vkCmdClearDepthStencilImage` of its value on the engine's depth image (`htile_by_parts`, the shared
    ///   route; the stencil half of the layout with stencil results is cleared with DB_STENCIL_CLEAR when the fill carries it);
    /// - a whole fill of the uncompressed word: the plane's bytes stand, the marks the words made are lifted (`lift_htile_marks`);
    /// - a fill that reaches some tiles: the rectangles of the cleared tiles are cleared inside the depth image (`clear_regions_to_held`,
    ///   `vkCmdClearAttachments` of the rectangles, all samples), the tiles of an uncompressed word stand, tiles no fill reached keep what
    ///   they hold.
    /// The fill is spent for these layers; the fills of the image's other layers stay. A raw read never gets here: it does not consult HTILE
    /// (`check_sampled_depth`). A fill that cannot be taken is refused as `image_guest_bytes_compressed` with one capped line naming why
    /// (`guest_bytes_compressed case=`), never read through: the read would return the clear and the engine's image does not hold it.
    /// Cost: nothing while no fill is pending (one `is_empty`); else the plan, and one clear per fill, once.
    pub(super) fn take_sampled_depth_fill(&mut self, io: &mut Io<'_>, base: u64, layers: (u32, u32)) -> Result<(), &'static str> {
        if self.refills.meta.is_empty() {
            return Ok(());
        }
        let plan = {
            let Some(e) = self.active.surfaces.get(&base) else { return Ok(()) };
            if !e.aspect.contains(vk::ImageAspectFlags::DEPTH) || e.touched != self.contents.frame_no {
                return Ok(());
            }
            match self.sampled_fill_plan(e, layers) {
                Ok(Some(plan)) => plan,
                Ok(None) => return Ok(()),
                Err(why) => {
                    self.note_sampled_fill(base, layers, why);
                    self.note_guest_compressed("compressed_read_fill_not_taken", base, None);
                    return Err(name::IMAGE_GUEST_BYTES_COMPRESSED);
                }
            }
        };
        let SampledFill { t, m, meta, layers, what } = plan;
        let end = meta.base + meta.len;
        let slices = (layers != (0, t.layers)).then_some(layers);
        match what {
            SampledWhat::Whole { fill, parts } => {
                // `htile_by_parts` voids the HTILE of every layer (`MetaBind::void_range`): the fills of the layers this read does not name stay.
                let kept: Vec<(metaclear::MetaFill, Option<metaclear::ClearRegs>)> =
                    self.fills_outside(&m, meta).into_iter().map(|f| (f, self.refills.meta.regs_of(&f))).collect();
                let head = format!("meta fill #{} htile {:#x}+{:#x} word {:#010x}: sampled depth {:#x} {:?} layers {}..{}",
                    fill.index, meta.base, meta.len, fill.word, t.base, t.format, layers.0, layers.0 + layers.1);
                self.htile_by_parts(io, &t, m, fill, slices, &head);
                if self.refills.meta.find(meta.base, end) == metaclear::Found::None {
                    for (f, regs) in kept {
                        self.refills.meta.add_with_regs(f.lo, f.hi, f.word, regs);
                    }
                    self.note_sampled_fill(t.base, layers, if matches!(parts.depth, TileWord::Plain) { "whole_plain_taken" } else { "whole_clear_taken" });
                    Ok(())
                } else {
                    self.note_sampled_fill(t.base, layers, sampled_why::NOT_RECORDED);
                    self.note_guest_compressed("compressed_read_fill_not_recorded", base, Some(meta));
                    Err(name::IMAGE_GUEST_BYTES_COMPRESSED)
                }
            }
            SampledWhat::Partial { jobs, clear_tiles, plain_tiles } => {
                if !jobs.is_empty() {
                    // Vulkan, vkCmdClearAttachments: "clears all samples in the named rectangle and aspect" of the bound attachment.
                    self.clear_regions_to_held(io, t.base, &jobs)?;
                }
                // Only the HTILE bytes of the read's layers are spent: the fills of the other layers stay.
                self.refills.meta.take(meta.base, end);
                let _ = self.lift_htile_marks(t.base, layers);
                if !jobs.is_empty() {
                    // A command wrote the image: its plane bytes are no longer its contents for a later word (`wrote`), and the partners over its
                    // plane and words are marked as a whole-range clear marks them (the rule of `alias/htile_part.rs`).
                    self.contents.ledger.attempted.insert((t.base, 0));
                    self.contents.ledger.note_stencil(t.base, 0);
                    self.stand.epoch += 1;
                    self.alias_depth_dependencies(t.base, layers, vk::ImageAspectFlags::DEPTH);
                    self.alias_write_extent(t.base, Some((0, 0, layers)));
                    self.fills_subtract_written(t.base, Some((0, 0, layers)));
                }
                if jobs.iter().any(|j| j.region.plane == DsPlane::Stencil)
                    && let Some(e) = self.active.surfaces.get_mut(&t.base)
                {
                    // Rectangles of the stencil plane were cleared: the plane is no longer one value or the bytes the guest holds, so no whole-plane
                    // fact about it stands (a later stencil read proves its contents again, or is refused by its own rule).
                    e.stencil_fill = None;
                    e.stencil_absorbed = false;
                    e.stencil_served = None;
                }
                self.refills.refill.alias3.htile_partial_rects += jobs.len() as u64;
                self.fill_line(format!("meta fill htile {:#x}+{:#x}: sampled depth {:#x} {:?} layers {}..{}: part of each layer: {clear_tiles} tiles cleared in {} rectangles, {plain_tiles} tiles left standing (the uncompressed word)",
                    meta.base, meta.len, t.base, t.format, layers.0, layers.0 + layers.1, jobs.len()));
                self.note_sampled_fill(t.base, layers, "partial_taken");
                Ok(())
            }
        }
    }

    /// The pieces of the pending fills over the whole HTILE `m` that lie outside `meta` (the HTILE bytes of the layers a read names), so a take of
    /// the whole range can give them back.
    fn fills_outside(&self, m: &MetaBind, meta: GuestRange) -> Vec<metaclear::MetaFill> {
        let (lo, hi) = m.void_range();
        let end = meta.base.saturating_add(meta.len);
        let mut out = Vec::new();
        for f in self.refills.meta.runs_meeting(lo, hi) {
            if f.lo < meta.base {
                out.push(metaclear::MetaFill { hi: f.hi.min(meta.base), ..*f });
            }
            if f.hi > end {
                out.push(metaclear::MetaFill { lo: f.lo.max(end), ..*f });
            }
        }
        out
    }

    /// One capped line: what a sampled read did with, or could not do with, the HTILE fill over its layers. 48 lines in all. No behaviour change.
    fn note_sampled_fill(&self, base: u64, layers: (u32, u32), what: &str) {
        static LINES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if LINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
            crate::info!("NFRAME LIVE sampled_depth_fill base={base:#x} layers={}..{} {what}", layers.0, layers.0 + layers.1);
        }
    }
}

// Mesa gfx10-rsrc.json SQ_IMG_RSRC_WORD6.COMPRESSION_EN. A plain stencil plane
// has no compressed metadata representation for that descriptor to name.
#[inline(always)]
fn decide_stencil_conflict<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    which: DsPlane, e: &Entry, words: &[u32; 8],
) -> bool {
    if which == DsPlane::Stencil && !e.stencil_tiled && words[6] & DCC_ENABLE != 0 {
        return rdna::decide!(P, evaluation, "image.depth.texture_compression.conflict", true);
    }
    rdna::decide!(P, evaluation, "image.depth.texture_compression.compatible", false)
}

#[inline(always)]
pub(super) fn take_stencil_conflict<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    which: DsPlane, e: &Entry, words: &[u32; 8],
) -> bool {
    let conflict = decide_stencil_conflict(evaluation, which, e, words);
    rdna::consume_decision!(P, evaluation, "image.depth.texture_compression.consume", conflict)
}

fn plain_stencil_conflict(which: DsPlane, e: &Entry, words: &[u32; 8]) -> bool {
    take_stencil_conflict(&mut Evaluation::<SealOff>::off(), which, e, words)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SavedPlane<'a> {
    pub(super) texels: &'a SavedTexels,
    pub(super) from_consumer: bool,
}

/// Match each packed record at the bind that needs its frame-start contents.
/// More than one matching record can be used only when the texels agree.
pub(super) fn select_saved_plane<'a>(
    arena: &'a dyn Arena, p: &Plan, which: DsPlane, caps: &dyn Fn() -> TransferCaps, mask: Option<&sparse::units::LevelMask>,
) -> Result<Option<SavedPlane<'a>>, &'static str> {
    select_saved_range(arena, p, which, caps, mask, None)
}

// Keep the complete producer shape, narrowing only the bytes to prove and compare.
// The ordinary initial upload continues to require its original whole metadata.
pub(super) fn select_saved_range<'a>(
    arena: &'a dyn Arena, p: &Plan, which: DsPlane, caps: &dyn Fn() -> TransferCaps,
    mask: Option<&sparse::units::LevelMask>, single: Option<u32>,
) -> Result<Option<SavedPlane<'a>>, &'static str> {
    if p.samples != 1 || p.skip_layers >= p.layers {
        return Ok(None);
    }
    let (first, end) = match single {
        Some(layer) if (p.skip_layers..p.layers).contains(&layer) => (layer, layer + 1),
        Some(_) => return Ok(None),
        None => (p.skip_layers, p.layers),
    };
    let layout = p.depth_layout.ok_or(which.layout_error())?.plane(which)?;
    let mips = p.view.as_ref().map_or((0, p.levels - 1), |v| (v.base_level, v.last_level));
    let range = checked_range(layout.base, layout.stride, first, end - first).ok_or(which.layout_error())?;
    let meta = if single.is_some() { layout.htile_layers((first, 1)) } else { layout.meta_range() };
    if arena.gpu_written(range) || meta.is_some_and(|r| arena.gpu_written(r) || arena.gpu_image_dirty(r)) {
        return Ok(None);
    }
    if mask.is_some_and(|m| !(first..end).any(|l| m.layer_any(l, mips.0, mips.1))) {
        return Ok(None);
    }

    let compatible = |t: &SavedTexels| {
        t.base == layout.base && match which {
            DsPlane::Depth => t.levels > mips.1 && saved_depth_fits(t, p.format, p.width, p.height, p.layers),
            DsPlane::Stencil => t.vkformat == vk::Format::R8_UINT.as_raw() && t.depth.max(1) == 1 && t.levels > mips.1
                && (t.width, t.height, t.layers) == (p.width, p.height, p.layers) && t.texel_bytes() == Some(1),
        }
    };
    let mut selected: Option<SavedPlane<'_>> = None;
    let mut ambiguous = false;
    let mut refusals = BTreeSet::new();
    arena.gpu_plane_records(layout.base, &mut |record, proof| {
        let from_consumer = proof.allow_consumer_layout
            && proof.depth.is_none() && proof.stencil.is_none() && proof.producer_refusal.is_none();
        let fits = compatible(record);
        if from_consumer {
            // Owner G391: the bind is the available layout evidence for
            // packed frame-start texels. The capture's plan_gimg identifies
            // the packed plane by base and format. DB (or the depth twin's
            // T#) supplies the swizzle and backing absent from the record.
            // The bind is evidence only for a record that fits this plane. A
            // record that does not (another format, another size, another
            // layer or level count) is not a source for this plane: it is the
            // record of another resource that shares the base (the game keeps a
            // colour target and a depth array at one address in one frame), or
            // it only partly covers this one. It is skipped, never a refusal:
            // the caller takes the start-hole route and the image is made from
            // memory, counted unproven (owner G487). One rule for every format,
            // extent, layer and level count.
            if !fits || (record.depth, record.levels, record.layers) != (1, layout.desc.levels, layout.layers) {
                return;
            }
        } else {
            if !fits {
                return;
            }
            if let Err(why) = layout.check_saved(which, record, proof, first) {
                refusals.insert(why);
                return;
            }
        }
        if let Some(other) = selected {
            if !packed_agrees(other.texels, record, (0, p.levels - 1), first..end, mask) {
                ambiguous = true;
            }
        }
        if selected.is_none_or(|other| other.from_consumer && !from_consumer) {
            selected = Some(SavedPlane { texels: record, from_consumer });
        }
    });
    // Two fitting records that disagree on the bytes cannot be told apart: no pick is proven, so none is made. The image is made from
    // memory as it is, with the start-hole route naming it unproven (owner G487), not refused.
    if ambiguous {
        return Ok(None);
    }
    if let Some(selected) = selected {
        let record = selected.texels;
        if which == DsPlane::Depth && depth_aspect_texel(p.format) == Some(4) && !caps().depth_range_unrestricted
            && !(first..end).all(|layer| (0..p.levels).all(|mip| {
                mask.is_some_and(|m| !m.resident(layer, mip)) || packed_level(record, layer, mip).is_some_and(depth_floats_in_range)
            }))
        {
            return Err(IMAGE_REFILL_DEPTH_RANGE);
        }
        return Ok(Some(selected));
    }
    if refusals.contains(which.storage_error()) {
        Err(which.storage_error())
    } else if refusals.contains(which.layout_error()) {
        Err(which.layout_error())
    } else if let Some(why) = refusals.first() {
        Err(*why)
    } else {
        Ok(None)
    }
}

pub(super) fn packed_level(t: &SavedTexels, layer: u32, mip: u32) -> Option<&[u8]> {
    let (off, _, _) = t.region(mip, layer)?;
    let end = off.checked_add(t.level_len(mip)?)?;
    t.data.get(usize::try_from(off).ok()?..usize::try_from(end).ok()?)
}

fn packed_agrees(a: &SavedTexels, b: &SavedTexels, mips: (u32, u32), layers: std::ops::Range<u32>, mask: Option<&sparse::units::LevelMask>) -> bool {
    layers.into_iter().all(|layer| (mips.0..=mips.1).all(|mip| {
        mask.is_some_and(|m| !m.resident(layer, mip)) || packed_level(a, layer, mip) == packed_level(b, layer, mip)
    }))
}

/// Vulkan Copy Commands: values outside [0,1] copied to a depth aspect
/// without VK_EXT_depth_range_unrestricted "will be written as poison".
pub(super) fn depth_floats_in_range(bytes: &[u8]) -> bool {
    bytes.len() % 4 == 0 && bytes.chunks_exact(4).all(|v| {
        (0.0..=1.0).contains(&f32::from_le_bytes(v.try_into().expect("one float")))
    })
}

/// The DB target of one recorded graphics queue at the hold. Only a record
/// that identifies this target as its producer can take its plane proof.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame) struct SavedDbTarget {
    spec: TargetSpec,
    layout: DepthLayout,
}

impl SavedDbTarget {
    pub(in crate::gpu::native_frame) fn from_seed(seed: &savefmt::RegSeed) -> Option<Result<Self, &'static str>> {
        // AMD gc_10_3_0_sh_mask.h: DB Z/STENCIL READ_BASE and WRITE_BASE have
        // distinct addresses, in 256-byte units with eight extension bits.
        let word = |addr: u32| seed.ctx.get(((addr - 0x28000) / 4) as usize).copied();
        let base = |lo, hi| Some((u64::from(word(lo)?) << 8) | (u64::from(word(hi)? & 0xff) << 40));
        let (zinfo, sinfo) = (word(0x28040)?, word(0x28044)?);
        let stencil = sinfo & 1 != 0;
        word(0x28008)?; // DB_DEPTH_VIEW
        word(0x2801c)?; // DB_DEPTH_SIZE_XY
        if zinfo & 3 == 0 {
            return None;
        }
        if zinfo & (1 << 12) != 0 {
            return Some(Err(name::TARGET_DEPTH_LAYOUT_CHANGED));
        }
        if stencil && sinfo & (1 << 12) != 0 {
            return Some(Err(name::TARGET_STENCIL_LAYOUT_CHANGED));
        }
        if base(0x28048, 0x28068)? != base(0x28050, 0x28070)? {
            return Some(Err(name::TARGET_DEPTH_LAYOUT_CHANGED));
        }
        if stencil && base(0x2804c, 0x2806c)? != base(0x28054, 0x28074)? {
            return Some(Err(name::TARGET_STENCIL_LAYOUT_CHANGED));
        }
        if depth_htile_enabled(zinfo) {
            base(0x28014, 0x28078)?;
            // DB_HTILE_SURFACE.VRS_HTILE_ENCODING is independent of PIPE_ALIGNED.
            // The shared extent rule covers the non-VRS HTILE layout.
            if word(0x28abc)? & (3 << 19) != 0 {
                return Some(Err(metaclear::name::EXTENT_UNPROVEN));
            }
        }
        Some((|| {
            let mut regs = Regs::new();
            regs.ctx.clone_from(&seed.ctx);
            let spec = depth_target_spec(&regs)?;
            if spec.samples != 1 {
                return Err(name::TARGET_DEPTH_LAYOUT_CHANGED);
            }
            let s = stencil.then(|| stencil_bytes(&spec, sinfo, spec.stencil_base)).transpose()?;
            let meta = spec.compressed.then(|| htile_bind(&regs, &spec));
            let layout = DepthLayout::for_target(&spec, meta.as_ref(), s)?;
            Ok(Self { spec, layout })
        })())
    }

    fn proof(self, which: DsPlane, record: &SavedTexels) -> Result<PlaneLayout, &'static str> {
        let p = self.layout.plane(which)?;
        let t = self.spec;
        let fits = match which {
            DsPlane::Depth => saved_depth_fits(record, t.format, t.width, t.height, t.layers),
            DsPlane::Stencil => record.vkformat == vk::Format::R8_UINT.as_raw() && record.texel_bytes() == Some(1),
        };
        if !fits || record.levels != 1 || record.depth != 1
            || (p.base, t.width, t.height, t.layers) != (record.base, record.width, record.height, record.layers)
        {
            return Err(which.layout_error());
        }
        Ok(p)
    }
    /// Diagnostic read of the same producer proof from a GimgRec header.
    /// The byte count checks the packed record's identity only.
    fn gimg_proof(self, which: DsPlane, record: &savefmt::GimgRec) -> Result<PlaneLayout, &'static str> {
        let plane = self.layout.plane(which)?;
        let target = self.spec;
        let format = vk::Format::from_raw(record.vkformat);
        let element = match (which, format) {
            (DsPlane::Stencil, vk::Format::R8_UINT) => 1,
            (DsPlane::Depth, vk::Format::R16_UNORM) if vkformat::depth_family(format).contains(&target.format) => 2,
            (DsPlane::Depth, vk::Format::R32_SFLOAT) if vkformat::depth_family(format).contains(&target.format) => 4,
            _ => return Err(which.layout_error()),
        };
        let packed = u64::from(record.width).checked_mul(u64::from(record.height))
            .and_then(|size| size.checked_mul(u64::from(record.layers)))
            .and_then(|size| size.checked_mul(element));
        if (record.base, record.width, record.height, record.layers, record.levels, record.depth)
            != (plane.base, target.width, target.height, target.layers, 1, 1)
            || packed != Some(record.bytes)
        {
            return Err(which.layout_error());
        }
        Ok(plane)
    }

}

pub(in crate::gpu::native_frame) fn saved_db_evidence(
    db: Option<Result<SavedDbTarget, &'static str>>, record: &SavedTexels,
    producer: savefmt::SavedDbProducer, evidence: SavedPlaneLayouts,
) -> SavedPlaneLayouts {
    apply_saved_db_evidence(producer, evidence, |which| {
        db.ok_or(which.producer_error())??.proof(which, record)
    })
}

pub(in crate::gpu::native_frame) fn saved_gimg_db_evidence(
    db: Option<Result<SavedDbTarget, &'static str>>, record: &savefmt::GimgRec,
    producer: savefmt::SavedDbProducer, evidence: SavedPlaneLayouts,
) -> SavedPlaneLayouts {
    apply_saved_db_evidence(producer, evidence, |which| {
        db.ok_or(which.producer_error())??.gimg_proof(which, record)
    })
}

fn apply_saved_db_evidence(
    producer: savefmt::SavedDbProducer, mut evidence: SavedPlaneLayouts,
    proof: impl FnOnce(DsPlane) -> Result<PlaneLayout, &'static str>,
) -> SavedPlaneLayouts {
    let which = match producer {
        savefmt::SavedDbProducer::Depth => DsPlane::Depth,
        savefmt::SavedDbProducer::Stencil => DsPlane::Stencil,
    };
    let apply = || -> Result<(), &'static str> {
        let p = proof(which)?;
        let meta = p.htile.zip(p.meta_range()).map(|(h, r)| (
            SavedStencilHtile { base: r.base, bytes: r.len, depth_sw_mode: h.depth_sw_mode, pipe_aligned: h.pipe_aligned },
            h.stencil,
        ));
        let conflict = match which {
            DsPlane::Depth => {
                let derived = savefmt::SavedDepthLayout {
                    sw_mode: p.sw_mode(), bytes: p.range().len, linear_pitch: p.desc.linear_pitch, htile: meta,
                };
                let conflict = evidence.depth.is_some_and(|explicit| explicit != derived);
                evidence.depth = Some(derived);
                conflict
            }
            DsPlane::Stencil => {
                let derived = SavedStencilLayout {
                    sw_mode: p.sw_mode(), bytes: p.range().len, htile: meta.map(|(h, _)| h),
                };
                let conflict = evidence.stencil.is_some_and(|explicit| explicit != derived);
                evidence.stencil = Some(derived);
                conflict
            }
        };
        if conflict {
            return Err(which.layout_error());
        }
        Ok(())
    };
    evidence.producer_refusal = apply().err();
    evidence
}

pub(super) fn htile_stride(t: &TargetSpec, pipe_aligned: bool) -> Result<u64, &'static str> {
    // AMD AddrLib Gfx10Lib::HwlComputeHtileInfo uses GetMetaBlkSize with a
    // fixed sample argument for HTILE. The single-mip extent is independent
    // of DB_Z_INFO.NUM_SAMPLES. This does not prove how to decode HTILE bytes.
    if !matches!(t.samples, 1 | 2 | 4 | 8) || t.layers == 0 {
        return Err(metaclear::name::EXTENT_UNPROVEN);
    }
    // The HTILE of a depth chain: `HwlComputeHtileInfo` with `numMipLevels` above 1 (`metaclear::htile_size_chain`), the tail level from the target's
    // own layout (the texture chain's rule).
    if t.levels != 1 {
        let tail = super::target_spec::target_desc(t, true).and_then(|d| super::target_spec::chain_first_tail(&d))?;
        return metaclear::htile_size_chain(t.width, t.height, 1, t.sw_mode, pipe_aligned, t.levels, tail);
    }
    metaclear::htile_size(t.width, t.height, 1, t.sw_mode, pipe_aligned)
}

/// Layer contents left open by creation or growth, independently of the
/// allocation identity. Depth-only HTILE and stencil may be cleared separately.
#[derive(Clone, Default)]
pub(super) struct DepthContents {
    pub(super) depth: RangeSet,
    pub(super) stencil: RangeSet,
    // True only when every pending arena gap came from a failed layer restore.
    // depth and stencil above retain the missing layers until a real write.
    pub(super) restore_gap_only: bool,
}

impl DepthContents {
    pub(super) fn initial(p: &Plan, depth_hole: bool, stencil_hole: bool) -> Option<Box<Self>> {
        if p.depth_layout.is_none() || (!depth_hole && !stencil_hole) {
            return None;
        }
        let mut contents = Box::new(Self::default());
        let (lo, hi) = (u64::from(p.skip_layers), u64::from(p.layers));
        if depth_hole {
            contents.depth.add(lo, hi);
        }
        if stencil_hole {
            contents.stencil.add(lo, hi);
        }
        Some(contents)
    }

    pub(super) fn extend(&mut self, older: &Self) {
        self.depth.union_with(&older.depth);
        self.stencil.union_with(&older.stencil);
    }

    pub(super) fn clear(&mut self, layers: (u32, u32), aspects: vk::ImageAspectFlags) {
        let (lo, end) = (u64::from(layers.0), u64::from(layers.0) + u64::from(layers.1));
        if aspects.contains(vk::ImageAspectFlags::DEPTH) {
            self.depth.remove(lo, end);
        }
        if aspects.contains(vk::ImageAspectFlags::STENCIL) {
            self.stencil.remove(lo, end);
        }
    }

    pub(super) fn missing(&self, plane: DsPlane, (first, count): (u32, u32)) -> bool {
        let (lo, hi) = (u64::from(first), u64::from(first) + u64::from(count));
        match plane {
            DsPlane::Depth => self.depth.overlaps(lo, hi),
            DsPlane::Stencil => self.stencil.overlaps(lo, hi),
        }
    }
}

impl Entry {
    pub(super) fn unscoped_arena_gap(&self) -> bool {
        self.pending.iter().any(|n| n == hole::ARENA_GAP)
            && !self.depth_contents.as_deref().is_some_and(|c| c.restore_gap_only)
    }

    pub(super) fn backing_ranges(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.range.into_iter().chain(self.stencil).chain(self.metadata_range())
    }

    pub(super) fn metadata_range(&self) -> Option<(u64, u64)> {
        self.depth_layout?.htile_range().map(|r| (r.base, r.len))
    }

    pub(super) fn checked_plane(
        &self, plane: DsPlane, image: vk::Image, levels: (u32, u32), layers: (u32, u32),
    ) -> Result<PlaneLayout, &'static str> {
        let aspect = match plane {
            DsPlane::Depth => vk::ImageAspectFlags::DEPTH,
            DsPlane::Stencil => vk::ImageAspectFlags::STENCIL,
        };
        if self.image != image || !self.aspect.contains(aspect) {
            return Err(plane.layout_error());
        }
        let p = self.depth_layout.ok_or(plane.layout_error())?.plane(plane)?;
        p.check(plane, p, levels, layers)?;
        let range = p.range();
        let held = if plane == DsPlane::Depth { self.range } else { self.stencil };
        if held != Some((range.base, range.len)) || p.layers != self.layers || p.samples != self.samples {
            return Err(plane.layout_error());
        }
        Ok(p)
    }

    pub(super) fn check_map_plane(
        &self, image: vk::Image, base: u64, layout: &NativeLayout, aspect: vk::ImageAspectFlags,
        levels: u32, layers: u32,
    ) -> Result<(), &'static str> {
        if let Some(which) = DsPlane::of_aspect(aspect) {
            let p = self.checked_plane(which, image, (0, levels), (0, layers))?;
            if !p.is_plain() {
                return Err(which.storage_error());
            }
            p.check_map_layout(which, base, layout, levels, layers)?;
        }
        Ok(())
    }

    pub(super) fn stencil_clear_proved(&self) -> bool {
        self.checked_plane(DsPlane::Stencil, self.image, (0, self.levels), (0, self.layers)).is_ok_and(|p| p.is_plain())
    }

    /// Zero is reserved by the write clock. Keep the need for a refill after the arena drops its write record.
    const STALE_STENCIL_COPY: u64 = 0;

    pub(super) fn invalidate_stencil_copy(&mut self) {
        if self.stencil_served.is_some() {
            self.stencil_served = Some(Self::STALE_STENCIL_COPY);
        }
    }

    pub(super) fn forget_stencil_copy_proof(&mut self) {
        self.stencil_served = self.stencil_served.filter(|&stamp| stamp == Self::STALE_STENCIL_COPY);
    }

    pub(super) fn check_stencil_read(&self, arena: &dyn Arena, image: vk::Image, levels: (u32, u32), layers: (u32, u32)) -> Result<u64, &'static str> {
        self.take_stencil_read(&mut Evaluation::<SealOff>::off(), arena, image, levels, layers)
    }

    #[inline(always)]
    pub(super) fn take_stencil_read<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>,
        arena: &dyn Arena, image: vk::Image, levels: (u32, u32), layers: (u32, u32),
    ) -> Result<u64, &'static str> {
        let base = self.decide_stencil_read(evaluation, arena, image, levels, layers);
        rdna::consume_decision!(P, evaluation, "image.depth.texture_stencil_read.consume", base)
    }

    #[inline(always)]
    fn decide_stencil_read<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>,
        arena: &dyn Arena, image: vk::Image, levels: (u32, u32), layers: (u32, u32),
    ) -> Result<u64, &'static str> {
        let plane = self.checked_plane(DsPlane::Stencil, image, levels, layers)?;
        let r = plane.range();
        // A copy is current only while no byte of the plane has a later buffer write. The stale marker also
        // covers completed live writes and the previous replay frame's writes after the arena forgets them.
        let stale = self.stencil_served == Some(Self::STALE_STENCIL_COPY);
        let written = stale || arena.gpu_written(r);
        let copied = written && !stale && self.stencil_served.is_some_and(|stamp| arena.stencil_copy_current(r, stamp));
        // A plane HTILE carries is in the image only through the serve (`heldstencil.rs`, Tiled): the stamp is voided by every write that changes
        // what the tile words say (`stencil_meta.rs`).
        if let Some(why) = stencil_plane_refusal(written, (plane.is_plain() && self.stencil_absorbed) || copied) {
            return rdna::decide!(P, evaluation, "image.depth.texture_stencil_read.dirty", Err(why));
        }
        rdna::decide!(P, evaluation, "image.depth.texture_stencil_read.proved", Ok(r.base))
    }

    pub(super) fn check_texture_plane(&self, plane: DsPlane, s: &TextureSpec, write: bool) -> Result<(), &'static str> {
        self.texture_plane_range(plane, s, write, false).map(|_| ())
    }

    /// This read relies on native texels despite the descriptor's different
    /// guest storage mode. The caller still has to establish contents.
    pub(super) fn native_only_depth_read(&self, s: &TextureSpec, write: bool) -> bool {
        !write && !tsharp::guest_compression_enabled(&s.t.raw) && self.depth_layout.is_some_and(|d| d.depth.is_some_and(|p| !p.is_plain()))
    }

    /// Whether a CUBE or CUBE_ARRAY view of this depth image, as `s` asks, has the shape of a cube. Vulkan,
    /// VkImageCreateInfo valid usage for `VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT`: "imageType must be VK_IMAGE_TYPE_2D,
    /// extent.width and extent.height must be equal, arrayLayers must be greater than or equal to 6"; VUID-VkImageCreateInfo-
    /// samples-02257: a multisampled image has no such flag; VkImageViewCreateInfo: a cube array view's layerCount is a
    /// multiple of 6. An image of fewer layers than the view is grown first (`texture_surface_of`), so only the square face and
    /// the whole cubes are asked here. Pure: two integer compares per cube sample, nothing per frame.
    pub(super) fn cube_view_refusal(&self, s: &TextureSpec) -> Option<&'static str> {
        if self.samples > 1 {
            Some(name::TEXTURE_DEPTH_CUBE_MSAA)
        } else if self.width != self.height || s.t.width != s.t.height || s.view_layers == 0 || s.view_layers % 6 != 0 {
            Some(name::TEXTURE_DEPTH_CUBE_SHAPE)
        } else {
            None
        }
    }

    fn texture_plane_range(&self, plane: DsPlane, s: &TextureSpec, write: bool, native_only: bool) -> Result<GuestRange, &'static str> {
        self.take_texture_range(&mut Evaluation::<SealOff>::off(), plane, s, write, native_only)
    }

    #[inline(always)]
    pub(super) fn take_texture_range<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>,
        plane: DsPlane, s: &TextureSpec, write: bool, native_only: bool,
    ) -> Result<GuestRange, &'static str> {
        let range = self.decide_texture_range(evaluation, plane, s, write, native_only);
        rdna::consume_decision!(P, evaluation, "image.depth.texture_range.consume", range)
    }

    #[inline(always)]
    fn decide_texture_range<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>,
        plane: DsPlane, s: &TextureSpec, write: bool, native_only: bool,
    ) -> Result<GuestRange, &'static str> {
        let p = match self.checked_plane(plane, self.image, (0, self.levels), (0, self.layers)) {
            Ok(plane) => plane,
            Err(why) => return rdna::decide!(P, evaluation, "image.depth.texture_range.held", Err(why)),
        };
        let allowed = match plane {
            // A CUBE or CUBE_ARRAY view (a sampled read only: a cube store is a 2D_ARRAY storage view of the colour image) of a
            // depth image the depth target made is a view of its layers when the image is, or can be made, cube compatible
            // (`cube_view_refusal`, `NativeImages::depth_make_cube_compatible`); a depth image a texture read made keeps its own rule.
            DsPlane::Depth => matches!(s.dim, Dim::D2 | Dim::D2Array | Dim::D2Msaa | Dim::D2MsaaArray)
                || (matches!(s.dim, Dim::Cube | Dim::CubeArray) && (self.made == Made::Texture || (!write && self.made == Made::Depth))),
            DsPlane::Stencil => !write && s.format == vk::Format::R8_UINT && s.dim == Dim::D2 && s.samples == 1
                && (s.base_level, s.view_levels, s.levels, s.base_layer, s.view_layers, s.layers) == (0, 1, 1, 0, 1, 1),
        };
        let compressed_view = tsharp::guest_compression_enabled(&s.t.raw);
        if plane == DsPlane::Stencil && p.is_plain() && compressed_view {
            return rdna::decide!(P, evaluation, "image.depth.texture_range.plain_stencil", Err(name::TEXTURE_STENCIL_COMPRESSION_ON_PLAIN_PLANE));
        }
        // A view that cannot be of this image is the alias refusal, named by the field when the image is a depth image the depth
        // target made and the view a cube: the shape of a cube (`cube_view_refusal`) is the field.
        let view_refusal = if !allowed || (plane == DsPlane::Depth && !vkformat::depth_family(s.format).contains(&self.format)) {
            Some(name::SURFACE_ALIAS)
        } else if plane == DsPlane::Depth && self.made == Made::Depth && matches!(s.dim, Dim::Cube | Dim::CubeArray) {
            self.cube_view_refusal(s)
        } else {
            None
        };
        if let Some(why) = view_refusal {
            return rdna::decide!(P, evaluation, "image.depth.texture_range.alias", Err(why));
        }
        // Mesa gfx10-rsrc.json SQ_IMG_RSRC_WORD3/4: SW_MODE addresses memory,
        // and DST_SEL independently maps the components of an accessible texel.
        let layout = match &s.layout {
            Ok(layout) => layout,
            Err(why) => return rdna::decide!(P, evaluation, "image.depth.texture_range.layout", Err(why.name())),
        };
        let mut ask = PlaneLayout::from_native(s.t.base, s.desc, layout, s.samples);
        match (p.htile, compressed_view) {
            (None, false) => {}
            // VkImageViewCreateInfo: subresourceRange selects "the set of mipmap
            // levels and array layers to be accessible to the view". A sampled
            // depth aspect uses the held VkImage's own format and storage.
            (Some(meta), false) if native_only => ask.htile = Some(meta),
            // A store into the depth plane through a T# with COMPRESSION_EN and WRITE_COMPRESS_ENABLE clear (RDNA2 ISA Table 45:
            // bit 213 "Compression Enable", bit 212 "Write compression enable: Enable compressed writes from shader") writes
            // plain texels and no metadata. The store goes to the colour image the depth plane gives its texels to
            // (`depth_plane_to_colour`), whose copy reads the held VkImage's depth aspect: Vulkan "Depth/Stencil Aspect
            // Copies", the aspect is the image's own depth values, and the guest HTILE is no part of them. The contents
            // proof (owed metadata fills, holes, refused writers) is the store's (`depth_plane_to_colour`).
            (Some(meta), false) if write && plane == DsPlane::Depth && s.t.raw[6] & (1 << 20) == 0 => ask.htile = Some(meta),
            (Some(meta), true) if !write => {
                // Mesa ac_set_mutable_tex_desc_fields: META_DATA_ADDRESS is
                // in 256-byte units. TC-compatible MSAA HTILE requires ITERATE_256.
                let words = &s.t.raw;
                let base = (u64::from(words[6] >> 24) << 8) | (u64::from(words[7]) << 16);
                let pipe_aligned = words[6] & (1 << 19) != 0;
                if (base, pipe_aligned) != (meta.base, meta.pipe_aligned) || p.samples != 1 || words[6] & (1 << 20) != 0 {
                    // A different metadata base is a different allocation (named by the field for a depth plane).
                    let why = if plane == DsPlane::Depth && (base, pipe_aligned) != (meta.base, meta.pipe_aligned) {
                        name::TEXTURE_DEPTH_METADATA_BASE
                    } else {
                        plane.storage_error()
                    };
                    return rdna::decide!(P, evaluation, "image.depth.texture_range.metadata", Err(why));
                }
                ask.htile = Some(meta);
            }
            _ => {
                // Named by the field that differs for a depth plane: a compressed store (COMPRESSION_EN or
                // WRITE_COMPRESS_ENABLE on a store), or metadata named over a plane bound without HTILE.
                let why = match (plane, p.htile, compressed_view) {
                    (DsPlane::Depth, _, _) if write && (compressed_view || s.t.raw[6] & (1 << 20) != 0) => name::TEXTURE_DEPTH_COMPRESSED_STORE,
                    (DsPlane::Depth, None, true) => name::TEXTURE_DEPTH_METADATA_ON_PLAIN,
                    _ => plane.storage_error(),
                };
                return rdna::decide!(P, evaluation, "image.depth.texture_range.storage", Err(why));
            }
        }
        // A sampled view naming more layers than the held depth image has (a bind of fewer slices came first): the image
        // takes the layer count of the largest view that names its allocation, on the plain and the HTILE-backed route
        // alike (`DepthLayout::resized` refuses overlap with the stencil plane or the HTILE; the image grows in
        // `texture_surface_of`, `grow`). Cost: one compare per depth sample.
        let candidate = if plane == DsPlane::Depth && self.made == Made::Depth && ask.layers > p.layers {
            match self.depth_layout.ok_or(plane.layout_error()).and_then(|layout| layout.resized(ask.layers)) {
                Ok(layout) => layout.depth.unwrap_or(p),
                Err(why) => return rdna::decide!(P, evaluation, "image.depth.texture_range.growth", Err(why)),
            }
        } else {
            p
        };
        match candidate.check(plane, ask, (s.base_level, s.view_levels), (s.base_layer, s.view_layers)) {
            Ok(range) => rdna::decide!(P, evaluation, "image.depth.texture_range.matched", Ok(range)),
            Err(why) => {
                let why = if plane == DsPlane::Depth && why == plane.layout_error() {
                    candidate.view_field(ask, (s.base_level, s.view_levels), (s.base_layer, s.view_layers)).unwrap_or(why)
                } else {
                    why
                };
                rdna::decide!(P, evaluation, "image.depth.texture_range.mismatch", Err(why))
            }
        }
    }
}

#[cfg(test)]
mod storage_gap_tests {
    use super::storage_gap;

    /// Positive: each missing half of the storage proof is named; a plain plane over an uncompressed colour image is not a gap
    /// (the existing route proves it again from the colour bytes). Negative: no case that lacks a proof passes as `None`.
    #[test]
    fn names_the_missing_half_of_the_proof() {
        assert_eq!(storage_gap(true, false), None);
        assert_eq!(storage_gap(false, false), Some("plane_htile_backed"));
        assert_eq!(storage_gap(true, true), Some("colour_compressed"));
        assert_eq!(storage_gap(false, true), Some("plane_htile_backed_and_colour_compressed"));
        for (plain, compressed) in [(false, false), (true, true), (false, true)] {
            assert!(storage_gap(plain, compressed).is_some(), "plain {plain} compressed {compressed}");
        }
    }
}

#[cfg(test)]
#[test]
fn native_depth_import_keeps_the_revalidated_clip_of_a_parked_producer() {
    use ash::vk::Handle as _;
    use super::super::resource::{Batch, ImageId, Operation, Storage, Timeline};

    let mut versions = super::version::History::default();
    let format = vk::Format::D32_SFLOAT;
    let aspect = vk::ImageAspectFlags::DEPTH;
    let base = 0x10000;
    let native = Arc::new(NativeLayout::for_game(&detile::SurfaceDesc {
        sw_mode: 24, format: 22, width: 64, height: 64, levels: 1, slices: 4, linear_pitch: None,
    }).unwrap());
    let extent = vk::Extent3D { width: 64, height: 64, depth: 1 };
    let layout = Arc::new(ImageLayout {
        format, aspect, extent, layers: 4, samples: 1, stride: native.slice_size,
        plane: GuestRange { base, len: 4 * native.slice_size }, layout: native, metadata: Arc::from([]),
    });
    let image = vk::Image::from_raw(1);
    let id: ImageId = versions.register(image, None, layout.clone()).unwrap();
    let surface = Surface { base, image, view: vk::ImageView::from_raw(1), format, extent, aspect, image_aspect: aspect };
    versions.bind_view(id, surface).unwrap();
    let resource = Resource::Image { id, surface, span: Span { base, lo: 0, hi: 0, first: 2, count: 1 } };
    let full = Region { resource, bytes: layout.native_layer_bytes(0, 2).unwrap(), rect: None, z: None, samples: None };
    let backing = Backing {
        allocation: 1, storage: Storage::Owned { bytes: full.bytes, offset: 0, lifetime: 1 },
        mark: issue::seam::RangeMark { touched: 1, image: 1, cp: 1, map: 1, copies: 1 }, watch: 1,
    };
    let writer = versions.fixture_upload(full, backing);
    versions.set_active(image, false);
    let access = Access::Gpu {
        op: Operation { at: compute::At { queue: 0, submit: 1, packet: 1, seq: 1 },
            batch: Batch { timeline: Timeline::Queue(0), value: 1 }, recording: 1, ordinal: 0 },
        usage: Use::Read,
    };
    let clip = Region { bytes: GuestRange { base: full.bytes.base + 4, len: full.bytes.len - 4 }, ..full };
    let current = backing.clip(clip.bytes).unwrap();
    let proof = versions.revalidate(writer, clip, current, access).unwrap();
    assert_eq!(proof.region, full);
    let source = ResourceVersion { region: clip, backing: current, ..proof.clone() };
    let importer = NativeDepthImport { history: &versions, backing: current, unrestricted_depth: false, graphics: false,
        offer: plane_msaa::PlaneMsaaOffer::NONE };
    assert_eq!(importer.import(&source, &layout, clip, access), Ok(DepthRoute::Sample));
    assert!(importer.import(&source, &layout, full, access).is_err());
}

#[cfg(test)]
mod sampled_fill_tests {
    use super::*;
    use super::super::tests::refill as fixture;
    use crate::gpu::native_frame::issue::seam::fakes::{HoleList, OneRun};
    use crate::gpu::native_frame::issue::seam::Recorder;
    use ash::vk::Handle as _;
    use metaclear::{ClearRegs, name as mname};
    use sparse::depth_remap::htile_offset;

    const BASE: u64 = 0x1030_0000_00;
    const META: u64 = 0x1031_0000_00;
    const STENCIL: u64 = 0x1032_0000_00;

    /// What one depth clear it was asked for was: (first layer, layer count, depth, stencil, aspects).
    type Clear = (u32, u32, f32, u32, vk::ImageAspectFlags);

    /// Notes the depth clears it is asked for.
    #[derive(Default)]
    struct ClearRec { clears: Vec<Clear> }

    impl Recorder for ClearRec {
        fn cmd(&mut self) -> vk::CommandBuffer { vk::CommandBuffer::from_raw(1) }
        fn buffer_use(&mut self, _: BufRef, _: Use) {}
        fn image_use(&mut self, _: vk::Image, _: vk::ImageAspectFlags, _: Use) {}
        fn cp_write(&mut self, _: BufRef, _: &[u32]) -> Result<(), &'static str> { Ok(()) }
        fn cp_copy(&mut self, _: BufRef, _: BufRef) -> Result<(), &'static str> { Ok(()) }
        fn cp_fill(&mut self, _: BufRef, _: u32) -> Result<(), &'static str> { Ok(()) }
        fn read_back(&mut self, _: BufRef, _: &mut [u8]) -> Result<(), &'static str> { Err("no_device") }
        fn clear_depth_stencil_image(&mut self, _: vk::CommandBuffer, _: vk::Image, range: vk::ImageSubresourceRange, value: vk::ClearDepthStencilValue) {
            self.clears.push((range.base_array_layer, range.layer_count, value.depth, value.stencil, range.aspect_mask));
        }
    }

    struct Rig {
        images: NativeImages,
        proof: DepthLayout,
        /// The HTILE bytes of one layer.
        stride: u64,
        samples: u32,
    }

    const DEPTH: vk::ImageAspectFlags = vk::ImageAspectFlags::DEPTH;
    const BOTH: vk::ImageAspectFlags = vk::ImageAspectFlags::from_raw(vk::ImageAspectFlags::DEPTH.as_raw() | vk::ImageAspectFlags::STENCIL.as_raw());

    /// A depth image of `layers` layers of 64 x 64 D32_SFLOAT with HTILE (swizzle 24, pipe aligned, no stencil results), made this frame.
    fn rig(layers: u32) -> Rig {
        rig_with(layers, 1, false)
    }

    /// The same with `samples` samples, or as D32_SFLOAT_S8_UINT with a tiled stencil plane (the layout with stencil results).
    fn rig_with(layers: u32, samples: u32, stencil: bool) -> Rig {
        let t = TargetSpec {
            base: BASE, format: if stencil { vk::Format::D32_SFLOAT_S8_UINT } else { vk::Format::D32_SFLOAT }, width: 64, height: 64, layers,
            slice: 0, slice_count: layers, sw_mode: 24, compressed: true, stencil,
            stencil_base: if stencil { STENCIL } else { 0 }, stencil_tiled: stencil, stencil_sw_mode: if stencil { 24 } else { 0 },
            samples, mip: 0, levels: 1, form: ColorForm::Plain, conv: DepthConv::Exact,
        };
        let stride = htile_stride(&t, true).unwrap();
        let meta = MetaBind {
            base: META, size: Ok(stride * u64::from(layers)), pipe_aligned: true,
            kind: MetaKind::Htile { depth_bits: 0, stencil_clear: 0, tile_stencil_disabled: !stencil },
        };
        let plane = stencil.then(|| stencil_bytes(&t, t.stencil_sw_mode << 4, STENCIL).unwrap());
        let proof = DepthLayout::for_target(&t, Some(&meta), plane).unwrap();
        let desc = target_desc(&t, true).unwrap();
        let layout = if samples == 1 { NativeLayout::for_game(&desc) } else { NativeLayout::for_game_msaa(&desc, samples) }.unwrap();
        let mut e = fixture::entry(BASE, layout, t.format, Made::Depth, 1, layers);
        (e.width, e.height, e.samples, e.aspect) = (t.width, t.height, samples, if stencil { BOTH } else { DEPTH });
        if let Some(plane) = plane {
            e.stencil = Some((plane.base, plane.len));
            e.stencil_sw_mode = t.stencil_sw_mode;
            e.stencil_tiled = true;
        }
        e.depth_layout = Some(proof);
        let mut images = NativeImages::new();
        images.refills.transfer_caps = Some(TransferCaps::default());
        images.surf_insert(BASE, e);
        let frame = images.contents.frame_no;
        images.active.surfaces.get_mut(&BASE).unwrap().touched = frame;
        Rig { images, proof, stride, samples }
    }

    fn fill(r: &mut Rig, layer_from: u32, layer_to: u32, word: u32) {
        r.images.refills.meta.add(META + r.stride * u64::from(layer_from), META + r.stride * u64::from(layer_to), word);
    }

    fn fill_regs(r: &mut Rig, layer_from: u32, layer_to: u32, word: u32, regs: ClearRegs) {
        r.images.refills.meta.add_with_regs(META + r.stride * u64::from(layer_from), META + r.stride * u64::from(layer_to), word, Some(regs));
    }

    fn regs(depth: f32, stencil: Option<u32>) -> ClearRegs {
        ClearRegs { depth_bits: depth.to_bits(), stencil_clear: stencil }
    }

    fn take(r: &mut Rig, layers: (u32, u32)) -> (Result<(), &'static str>, Vec<Clear>) {
        let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
        let mut rec = ClearRec::default();
        let mut holes = HoleList::default();
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        let result = r.images.take_sampled_depth_fill(&mut io, BASE, layers);
        (result, rec.clears)
    }

    /// The raw read's answer for the layers.
    fn held(r: &Rig, layers: (u32, u32)) -> Result<bool, &'static str> {
        let e = &r.images.active.surfaces[&BASE];
        let range = r.proof.dz().range();
        r.images.held_depth_texels_with(e, BASE, range, (0, 1), layers, false, true)
    }

    /// The same for a reader that is not a raw sampled read (a copy that keeps the plane).
    fn held_other(r: &Rig, layers: (u32, u32)) -> Result<bool, &'static str> {
        let e = &r.images.active.surfaces[&BASE];
        let range = r.proof.dz().range();
        r.images.held_depth_texels(e, BASE, range, (0, 1), layers, false)
    }

    fn plan(r: &Rig, layers: (u32, u32)) -> Result<Option<SampledFill>, &'static str> {
        r.images.sampled_fill_plan(&r.images.active.surfaces[&BASE], layers)
    }

    fn at(r: &Rig, x: u32, y: u32) -> u64 {
        META + htile_offset(64, r.samples, 0, x, y).unwrap() as u64
    }

    const ZERO: u32 = 0;
    fn one() -> u32 { metaclear::htile_word(1.0, false) }

    /// Every value of the word the read newly reads has an answer: the two clear words, the uncompressed word with any Z range, an interior depth,
    /// each compressed zmask, and the formats `htile_clear` has rules for.
    #[test]
    fn sampled_word_covers_every_value_of_the_word() {
        let d32 = vk::Format::D32_SFLOAT;
        assert_eq!(sampled_word(ZERO, d32), Ok(TileWord::Clear(0.0f32.to_bits())));
        assert_eq!(sampled_word(one(), d32), Ok(TileWord::Clear(1.0f32.to_bits())));
        // The endpoints are exact in D16 too (Vulkan float to normalized: an integer result is returned as is).
        assert_eq!(sampled_word(ZERO, vk::Format::D16_UNORM), Ok(TileWord::Clear(0.0f32.to_bits())));
        assert_eq!(sampled_word(one(), vk::Format::D16_UNORM), Ok(TileWord::Clear(1.0f32.to_bits())));
        // HTILE_Z_UNCOMPRESSED and a narrower Z range of an uncompressed word.
        assert_eq!(sampled_word(0xFFFC_000F, d32), Ok(TileWord::Plain));
        assert_eq!(sampled_word(0x0000_0FFF | 0xF, d32), Ok(TileWord::Plain));
        // An interior depth: zmask 0, the word keeps 14 bits only.
        assert_eq!(sampled_word(metaclear::htile_word(0.5, false), d32), Err(mname::CLEAR_INEXACT));
        assert_eq!(sampled_word(0x10, d32), Err(mname::CLEAR_INEXACT));
        // Compressed Z planes: zmask 1 to 0xE.
        for zmask in 1..0xF {
            assert_eq!(sampled_word(zmask, d32), Err(mname::HTILE_WORD), "zmask {zmask}");
            assert_eq!(sampled_word(zmask | 0xFFFC_0000, d32), Err(mname::HTILE_WORD), "zmask {zmask}");
        }
        // A format `htile_clear` has no rule for keeps its refusal.
        assert_eq!(sampled_word(ZERO, vk::Format::X8_D24_UNORM_PACK32), Err(mname::HTILE_WORD));
    }

    /// Every value of the word and of the clear registers has an answer, in both layouts: the registers name a value only when the word is
    /// exactly that value's fast-clear word.
    #[test]
    fn sampled_parts_covers_every_value_of_the_word_and_of_the_registers() {
        let d32 = vk::Format::D32_SFLOAT;
        let ds = vk::Format::D32_SFLOAT_S8_UINT;
        let bits = |d: f32| d.to_bits();
        let half = metaclear::htile_word(0.5, false);
        let z_only = |word, format, regs| sampled_parts(word, format, false, regs).map(|p| (p.depth, p.stencil, p.depth_bits));
        // Z-only, no registers: the word alone, as `sampled_word`.
        assert_eq!(z_only(ZERO, d32, None), Ok((TileWord::Clear(bits(0.0)), None, bits(0.0))));
        assert_eq!(z_only(half, d32, None), Err(mname::CLEAR_INEXACT));
        // Z-only, an interior fast-clear word of the register's depth is that depth, whatever the stencil register says.
        for r in [regs(0.5, None), regs(0.5, Some(9))] {
            assert_eq!(z_only(half, d32, Some(r)), Ok((TileWord::Clear(bits(0.5)), None, bits(0.5))));
        }
        // A register that is not the one the word was made from names nothing: the word is read alone.
        assert_eq!(z_only(half, d32, Some(regs(0.25, None))), Err(mname::CLEAR_INEXACT));
        assert_eq!(z_only(ZERO, d32, Some(regs(0.5, None))), Ok((TileWord::Clear(bits(0.0)), None, bits(0.0))));
        // Out of range or NaN registers: the word is read alone.
        for bad in [2.0f32, -1.0, f32::NAN] {
            assert_eq!(z_only(half, d32, Some(regs(bad, None))), Err(mname::CLEAR_INEXACT));
        }
        // D16: only the endpoints are exact, with or without registers.
        assert_eq!(z_only(half, vk::Format::D16_UNORM, Some(regs(0.5, None))), Err(mname::CLEAR_INEXACT));
        assert_eq!(z_only(one(), vk::Format::D16_UNORM, Some(regs(0.5, None))), Ok((TileWord::Clear(bits(1.0)), None, bits(1.0))));
        // The uncompressed word and the compressed zmasks.
        assert_eq!(z_only(0xFFFC_000F, d32, Some(regs(0.5, None))), Ok((TileWord::Plain, None, bits(0.5))));
        assert_eq!(z_only(0xFFFC_000F, d32, None), Ok((TileWord::Plain, None, bits(0.0))));
        for zmask in 1..0xF {
            assert_eq!(z_only(zmask, d32, Some(regs(0.5, None))), Err(mname::HTILE_WORD), "zmask {zmask}");
        }
        // Layout with stencil results: the stencil register is not in the word, so no registers (or no stencil register) is `STENCIL_REGS`.
        let both = |d: f32| metaclear::htile_word(d, true);
        assert_eq!(sampled_parts(both(0.0), ds, true, None).err(), Some(sampled_why::STENCIL_REGS));
        assert_eq!(sampled_parts(both(0.0), ds, true, Some(regs(0.0, None))).err(), Some(sampled_why::STENCIL_REGS));
        let parts = |word, format, r| sampled_parts(word, format, true, Some(r)).map(|p| (p.depth, p.stencil, p.depth_bits, p.stencil_clear));
        // Both aspects cleared: depth by the word (any interior value of the register), stencil by the register's low byte.
        assert_eq!(parts(both(0.5), ds, regs(0.5, Some(0x1_07))), Ok((TileWord::Clear(bits(0.5)), Some(TileWord::Clear(7)), bits(0.5), 7)));
        assert_eq!(parts(both(1.0), ds, regs(1.0, Some(0))), Ok((TileWord::Clear(bits(1.0)), Some(TileWord::Clear(0)), bits(1.0), 0)));
        // A register that is not the word's depth: the endpoints still read from the word alone.
        assert_eq!(parts(both(1.0), ds, regs(0.5, Some(3))), Ok((TileWord::Clear(bits(1.0)), Some(TileWord::Clear(3)), bits(1.0), 3)));
        assert_eq!(parts(both(0.5), ds, regs(0.25, Some(3))).err(), Some(mname::HTILE_WORD));
        // The uncompressed word of this layout is plain in both aspects; one half cleared and the other plain is each half read alone.
        assert_eq!(parts(metaclear::htile_uncompressed(true), ds, regs(0.5, Some(1))), Ok((TileWord::Plain, Some(TileWord::Plain), bits(0.5), 1)));
        let depth_clear_stencil_plain = (both(0.5) & metaclear::HTILE_DEPTH_WRITEMASK) | (metaclear::htile_uncompressed(true) & metaclear::HTILE_STENCIL_WRITEMASK);
        assert_eq!(parts(depth_clear_stencil_plain, ds, regs(0.5, Some(5))), Ok((TileWord::Clear(bits(0.5)), Some(TileWord::Plain), bits(0.5), 5)));
        let depth_plain_stencil_clear = (metaclear::htile_uncompressed(true) & metaclear::HTILE_DEPTH_WRITEMASK) | (both(0.5) & metaclear::HTILE_STENCIL_WRITEMASK);
        assert_eq!(parts(depth_plain_stencil_clear, ds, regs(0.5, Some(5))), Ok((TileWord::Plain, Some(TileWord::Clear(5)), bits(0.5), 5)));
        // smem 1 and 2 (compressed stencil) and a format that is not D32S8 are refused.
        for smem in [1u32, 2] {
            let word = (both(0.5) & !0x300) | (smem << 8);
            assert_eq!(parts(word, ds, regs(0.5, Some(5))).err(), Some(mname::HTILE_WORD), "smem {smem}");
        }
        assert_eq!(parts(both(0.5), d32, regs(0.5, Some(5))).err(), Some(mname::HTILE_WORD));
    }

    /// A raw read does not consult HTILE: no pending fill, whatever its word, refuses it or changes its answer, and none is taken.
    #[test]
    fn a_raw_read_keeps_the_plane_bytes_whatever_fill_is_pending() {
        let baseline = held(&rig(1), (0, 1));
        for word in [ZERO, one(), metaclear::htile_word(0.5, false), 0x3, 0x10, 0xFFFC_000F] {
            let mut r = rig(1);
            fill(&mut r, 0, 1, word);
            assert_eq!(held(&r, (0, 1)), baseline, "word {word:#x}: the fill is no part of what a raw read returns");
            assert!(!r.images.refills.meta.is_empty(), "word {word:#x}: the fill stays pending for the bind that consults it");
        }
        // The other readers of the plane keep the refusal they had.
        let mut r = rig(1);
        fill(&mut r, 0, 1, ZERO);
        assert_eq!(held_other(&r, (0, 1)), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
        // A partial fill is no different, and neither is one with registers.
        let mut r = rig(1);
        let tile = at(&r, 8, 0);
        r.images.refills.meta.add_with_regs(tile, tile + 4, ZERO, Some(regs(0.5, None)));
        assert_eq!(held(&r, (0, 1)), baseline);
        assert!(!r.images.refills.meta.is_empty());
    }

    /// A whole fill of the clear word of depth 0.0 or 1.0 over the layers of a read that consults HTILE is one depth clear of exactly those
    /// layers on the engine's image, and the fill is spent.
    #[test]
    fn a_whole_fill_of_a_clear_word_is_taken_as_one_depth_clear() {
        for (word, depth) in [(ZERO, 0.0f32), (one(), 1.0)] {
            let mut r = rig(1);
            fill(&mut r, 0, 1, word);
            let (result, clears) = take(&mut r, (0, 1));
            assert_eq!(result, Ok(()));
            assert_eq!(clears, vec![(0, 1, depth, 0, DEPTH)], "one clear of the value, whole image, depth only");
            assert!(r.images.refills.meta.is_empty(), "the fill is spent");
        }
    }

    /// The fills of the layers a read does not name stay, and only the named layers are cleared.
    #[test]
    fn a_read_of_one_layer_takes_that_layers_fill_and_leaves_the_others() {
        let mut r = rig(2);
        fill(&mut r, 0, 2, ZERO);
        let (result, clears) = take(&mut r, (1, 1));
        assert_eq!(result, Ok(()));
        assert_eq!(clears, vec![(1, 1, 0.0, 0, DEPTH)], "layer 1 only");
        let stride = r.stride;
        assert_eq!(r.images.refills.meta.find(META + stride, META + 2 * stride), metaclear::Found::None, "layer 1's fill is spent");
        assert!(matches!(r.images.refills.meta.find(META, META + stride), metaclear::Found::Whole(_)), "layer 0's fill stays");
    }

    /// An interior depth word is the game's DB_DEPTH_CLEAR when the fill carries it: one clear of that value. The registers of the fills of
    /// other layers survive the take.
    #[test]
    fn an_interior_depth_word_is_cleared_to_the_registers_value() {
        let mut r = rig(2);
        fill_regs(&mut r, 0, 2, metaclear::htile_word(0.5, false), regs(0.5, None));
        let (result, clears) = take(&mut r, (1, 1));
        assert_eq!(result, Ok(()));
        assert_eq!(clears, vec![(1, 1, 0.5, 0, DEPTH)]);
        let stride = r.stride;
        let metaclear::Found::Whole(kept) = r.images.refills.meta.find(META, META + stride) else { panic!("layer 0's fill stays") };
        assert_eq!(r.images.refills.meta.regs_of(&kept), Some(regs(0.5, None)), "and keeps its registers");
        let (result, clears) = take(&mut r, (0, 1));
        assert_eq!((result, clears), (Ok(()), vec![(0, 1, 0.5, 0, DEPTH)]));
        assert!(r.images.refills.meta.is_empty());
    }

    /// Without the registers an interior word, a compressed word and a format without a clear rule are not taken: nothing is recorded, the fill
    /// stays, and the read that consults HTILE is refused by its name, never read through.
    #[test]
    fn a_word_no_rule_reads_is_left_pending_and_the_read_is_refused() {
        for word in [metaclear::htile_word(0.5, false), 0x3, 0x10] {
            let mut r = rig(1);
            fill(&mut r, 0, 1, word);
            assert!(plan(&r, (0, 1)).is_err(), "word {word:#x}");
            let (result, clears) = take(&mut r, (0, 1));
            assert_eq!((result, clears.len()), (Err(name::IMAGE_GUEST_BYTES_COMPRESSED), 0), "word {word:#x}");
            assert!(!r.images.refills.meta.is_empty(), "word {word:#x}: the fill stays");
        }
        // A register that is not the word's value does not make it one.
        let mut r = rig(1);
        fill_regs(&mut r, 0, 1, metaclear::htile_word(0.5, false), regs(0.25, None));
        assert_eq!(plan(&r, (0, 1)).err(), Some(mname::CLEAR_INEXACT));
        // A compressed word with registers is still refused.
        let mut r = rig(1);
        fill_regs(&mut r, 0, 1, 0x3, regs(0.5, None));
        assert_eq!(plan(&r, (0, 1)).err(), Some(mname::HTILE_WORD));
    }

    /// The layout with stencil results needs the stencil register. Without it the fill stays and the read is refused; with it, the whole fill is
    /// one clear of both aspects, the stencil to DB_STENCIL_CLEAR's low byte.
    #[test]
    fn the_htile_layout_with_stencil_results_clears_the_stencil_with_its_register() {
        let word = metaclear::htile_word(0.5, true);
        let mut r = rig_with(1, 1, true);
        fill(&mut r, 0, 1, word);
        assert_eq!(plan(&r, (0, 1)).err(), Some(sampled_why::STENCIL_REGS));
        let (result, clears) = take(&mut r, (0, 1));
        assert_eq!((result, clears.len()), (Err(name::IMAGE_GUEST_BYTES_COMPRESSED), 0));
        assert!(!r.images.refills.meta.is_empty());
        let mut r = rig_with(1, 1, true);
        fill_regs(&mut r, 0, 1, word, regs(0.5, Some(0x1_07)));
        let (result, clears) = take(&mut r, (0, 1));
        assert_eq!(result, Ok(()));
        assert_eq!(clears, vec![(0, 1, 0.5, 7, BOTH)], "depth and stencil in one clear");
        assert!(r.images.refills.meta.is_empty());
        // A depth-only image whose HTILE says it holds stencil results has no stencil plane to clear.
        let mut r = rig(1);
        fill_regs(&mut r, 0, 1, ZERO, regs(0.0, Some(0)));
        let mut proof = r.proof;
        let mut depth = proof.depth.unwrap();
        depth.htile.as_mut().unwrap().stencil = true;
        proof.depth = Some(depth);
        r.images.active.surfaces.get_mut(&BASE).unwrap().depth_layout = Some(proof);
        assert_eq!(plan(&r, (0, 1)).err(), Some(sampled_why::STENCIL_PLANE));
    }

    /// Must change nothing: no pending fill means no plan, no clear, and the same answer from the raw read.
    #[test]
    fn with_no_fill_pending_nothing_changes() {
        let mut r = rig(2);
        for layers in [(0, 1), (0, 2), (1, 1)] {
            assert!(plan(&r, layers).unwrap().is_none());
            let (result, clears) = take(&mut r, layers);
            assert_eq!((result, clears.len()), (Ok(()), 0));
        }
        // A fill over some other memory is not this image's.
        r.images.refills.meta.add(META + 0x100_0000, META + 0x100_1000, ZERO);
        assert!(plan(&r, (0, 2)).unwrap().is_none());
        let (result, clears) = take(&mut r, (0, 2));
        assert_eq!((result, clears.len()), (Ok(()), 0));
    }

    /// A partial fill: refused while the words are not alone what owes the layer; planned tile by tile when they are (one rectangle of the tiles
    /// the fill names, by its value), the tiles no fill reached untouched.
    #[test]
    fn a_partial_fill_clears_only_the_rectangles_of_its_tiles() {
        let mut r = rig(1);
        // The tiles (0,0) and (8,0) cleared to 0.0, (16,0) cleared to 1.0, (24,0) uncompressed; the other 60 tiles no fill reached.
        for (x, word) in [(0, ZERO), (8, ZERO), (16, one()), (24, 0xFFFC_000F)] {
            let tile = at(&r, x, 0);
            r.images.refills.meta.add(tile, tile + 4, word);
        }
        assert_eq!(plan(&r, (0, 1)).err(), Some(sampled_why::NOT_OWED_BY_WORDS), "contents the words alone do not account for");
        // Owed by the words alone (`htile_owed`), never written by a command.
        r.images.aliases.htile_owed.entry(BASE).or_default().insert(0);
        let planned = plan(&r, (0, 1)).unwrap().expect("a plan");
        let SampledWhat::Partial { jobs, clear_tiles, plain_tiles } = planned.what else { panic!("a partial fill") };
        assert_eq!((clear_tiles, plain_tiles), (3, 1));
        let rects: Vec<(DsPlane, u32, i32, i32, u32, u32)> = jobs.iter().map(|j| (j.region.plane, j.value, j.region.rect.offset.x, j.region.rect.offset.y, j.region.rect.extent.width, j.region.rect.extent.height)).collect();
        assert_eq!(rects, vec![(DsPlane::Depth, 0.0f32.to_bits(), 0, 0, 16, 8), (DsPlane::Depth, 1.0f32.to_bits(), 16, 0, 8, 8)]);
        // A word no rule reads in one tile refuses the whole fill; with the register that makes it a clear it is one more rectangle.
        let tile = at(&r, 32, 0);
        r.images.refills.meta.add(tile, tile + 4, metaclear::htile_word(0.5, false));
        assert_eq!(plan(&r, (0, 1)).err(), Some(mname::CLEAR_INEXACT));
        r.images.refills.meta.add_with_regs(tile, tile + 4, metaclear::htile_word(0.5, false), Some(regs(0.5, None)));
        let planned = plan(&r, (0, 1)).unwrap().expect("a plan");
        let SampledWhat::Partial { jobs, clear_tiles, .. } = planned.what else { panic!("a partial fill") };
        assert_eq!(clear_tiles, 4);
        assert_eq!(jobs.last().map(|j| (j.value, j.region.rect.offset.x)), Some((0.5f32.to_bits(), 32)));
    }

    /// A multisampled image is planned by rectangles of pixels too: the same tiles, placed by the table of its sample count.
    #[test]
    fn a_multisampled_partial_fill_is_planned_by_rectangles_of_pixels() {
        for samples in [2u32, 4, 8] {
            let mut r = rig_with(1, samples, false);
            for x in [0, 8] {
                let tile = at(&r, x, 8);
                r.images.refills.meta.add(tile, tile + 4, ZERO);
            }
            r.images.aliases.htile_owed.entry(BASE).or_default().insert(0);
            let planned = plan(&r, (0, 1)).unwrap().expect("a plan");
            let SampledWhat::Partial { jobs, clear_tiles, .. } = planned.what else { panic!("a partial fill") };
            assert_eq!(clear_tiles, 2, "samples {samples}");
            let rects: Vec<(i32, i32, u32, u32)> = jobs.iter().map(|j| (j.region.rect.offset.x, j.region.rect.offset.y, j.region.rect.extent.width, j.region.rect.extent.height)).collect();
            assert_eq!(rects, vec![(0, 8, 16, 8)], "samples {samples}");
        }
    }

    /// The stencil half of a partial fill of the layout with stencil results: its own rectangles of the stencil plane, by the register's byte.
    #[test]
    fn a_partial_fill_of_the_stencil_layout_clears_both_planes_by_rectangles() {
        let mut r = rig_with(1, 1, true);
        let word = metaclear::htile_word(0.5, true);
        let plain_stencil = (word & metaclear::HTILE_DEPTH_WRITEMASK) | (metaclear::htile_uncompressed(true) & metaclear::HTILE_STENCIL_WRITEMASK);
        for (x, w) in [(0, word), (8, word), (16, plain_stencil)] {
            let tile = at(&r, x, 0);
            r.images.refills.meta.add_with_regs(tile, tile + 4, w, Some(regs(0.5, Some(9))));
        }
        r.images.aliases.htile_owed.entry(BASE).or_default().insert(0);
        let planned = plan(&r, (0, 1)).unwrap().expect("a plan");
        let SampledWhat::Partial { jobs, .. } = planned.what else { panic!("a partial fill") };
        let rects: Vec<(DsPlane, u32, i32, u32)> = jobs.iter().map(|j| (j.region.plane, j.value, j.region.rect.offset.x, j.region.rect.extent.width)).collect();
        assert_eq!(rects, vec![
            (DsPlane::Depth, 0.5f32.to_bits(), 0, 24),
            (DsPlane::Stencil, 9, 0, 16),
        ], "depth cleared in all three tiles, stencil in the first two (the third keeps the plane's bytes)");
    }
}
