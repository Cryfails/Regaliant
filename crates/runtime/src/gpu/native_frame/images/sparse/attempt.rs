//! The sparse creation path of `NativeImages::build` (DRAFT-B, pieces prtb2make and prtb7join): decide, make the image, read its sparse requirements, form
//! its units, have the binder take pages for the resident ones and queue the initial binds, and let the change feed follow the image.
//!
//! The rule ([`prt_case`], prtb7join gate gaps 1 and 2): an image is a PRT image exactly when its guest span holds non-resident bytes now
//! (`Arena::non_resident_spans` is not empty) or can hold them later, because the span lies in a PRT aperture the game may unmap from
//! (`Arena::prt_region`: only the pages of an aperture can be non-resident, `feed::live_non_resident_spans`, so an image over none can never gain
//! a non-resident byte). A PRT image is sparse when the device offers sparse images for its format, usage and flags (`Ctx::sparse` and the format's
//! own entry, `make::check_offer`), the binder is attached, its layout names the bytes of its levels, and its units can be bound as they are
//! (`units::units_of`); an image fully resident at creation gets all its units resident, and the change feed (route B) or the dense route's events
//! (route C) follow its later unmaps. Any other image is made as before. A reason that sends a PRT image to the dense route (route C, `dense.rs`) is
//! a named fallback ([`Made::Dense`]): counted by name ([`make::State::notes`]) and noted once per image, the image is then made by the unchanged
//! dense path, whole, and a read of it is never refused here.
//!
//! Multisampled images (piece prtb8msaa): an image of 2, 4, 8 or 16 samples asks the feature of its own count (`make::ask_kind`, `offer::kind_of`:
//! `sparseResidency2Samples` ... `16Samples`) and the device's format query at that count (`Ask::samples`); its layout (`NativeLayout::for_game_msaa`) names one
//! level of the slice's 64 KiB tiles, which form units like a 2D layout's (`units::level_range`). Where the report lacks the count's feature, or the device lists
//! no sparse entry for it, the image is the named dense route and its copies are the engine's kernels (`dense.rs`, `remap.rs`, `NativeImages::fill_msaa`): never a
//! buffer-image copy, which Vulkan forbids for a multisampled image. The masks are the single-sample ones' (a layer that holds no memory is not staged).
//!
//! Aspects (piece prtb8ds): the requirements have one entry for each aspect the device separates and one for the metadata (`make::pick_aspects`). A depth
//! and stencil image whose stencil plane the game keeps in memory of its own (`Plan::stencil_plane`) has that plane's spans asked as well, its units formed
//! from the plane's layout (a stencil entry of its own) or required to agree with the depth plane's (one shared entry), and the feed follows both ranges.
//! The metadata aspect's tail is bound with the first units. A shape the requirements do not give, or a stencil aspect with no plane known, is the named
//! dense route (`prt_sparse_format_unsupported`, `prt_bind_granularity`).
//!
//! The plain cases, each named or proven empty:
//! - the layout is unavailable (`Plan::layout` is a refusal) and the image's first byte lies in a PRT aperture: [`name::PRT_LAYOUT_UNAVAILABLE`],
//!   counted once for the image. No span can be formed without a layout, so the image is made by the plain path, its contents hole is the layout's own
//!   refusal, and the game's map changes under it are not followed. Outside every aperture the image cannot be a PRT image: plain, no name.
//! - the layout's slice has no byte (`slice_size` 0): an empty range holds no byte (`Arena::non_resident_spans` of one is empty for every arena), so
//!   no byte of the image can be non-resident or become so; plain, nothing to name.
//! - an aperture set after the image was made does not reach it: the image was outside every aperture when the rule asked, and a page outside every
//!   aperture is no PRT page (`ps5::PRT_APERTURES`: "an unmapped page inside an aperture is non-resident"). A title sets its apertures before it
//!   makes textures; the rule asks the apertures as they are at the image's creation.
//!
//! Per-frame cost: per image made, one `non_resident_spans` call (two for a depth image with a stencil plane; a binary search when nothing is non-resident) and,
//! when none is, one `prt_region` test per plane (one lock of the three-entry aperture table; none for an image with a non-resident byte; false at once on a
//! replay). The rest only for a sparse image, once at its creation: one sparse requirements query, one walk of the spans per plane, one bind change set (pages
//! taken from the pool, binds queued, no wait), one lane registration. Per draw, per dispatch and per submission: nothing.

use crate::gpu::native_frame::issue::allwhy::what_if::wifimg::fence::{self as wf, CheckResult, Predicate};
use super::bind::ImageGeom;
use super::bindcheck;
use super::feed::{KernelLog, MapLog};
use super::host::{ImagePlanes, ImageUnits, StencilGuest};
use super::make::{self, Ask, SparseRecord};
use super::pool;
use super::units::{self, LevelGeom, LevelMask};
use super::{FormatSparse, Part, Residency, SparseId};
use crate::gpu::native_frame::compute::GuestRange;
use crate::gpu::native_frame::detile::{NativeLayout, SurfaceDesc};
use crate::gpu::native_frame::hostlife::{lost_code, vk_lost};
use crate::gpu::native_frame::images::{DsPlane, ImageDiagnostics, Io, NativeImages, Plan, ctx, is_compressed, name};
use crate::gpu::native_frame::issue::seam::Arena;
use ash::vk;
use rdna::seal::{Evaluation, EvaluationPolicy, Off, RowKey};

/// A sparse image made by [`NativeImages::sparse_try`].
pub(in crate::gpu::native_frame::images) struct SparseMade {
    pub image: vk::Image,
    pub id: SparseId,
    pub sampled_pair: Option<vk::Format>,
    /// Which levels of which layers hold memory, for the upload.
    pub mask: LevelMask,
}

/// What the creation rule decided for an image.
pub(in crate::gpu::native_frame::images) enum Made {
    /// No non-resident byte: made as it always was.
    Plain,
    /// Made sparse (route B).
    Sparse(SparseMade),
    /// Made dense under the named fallback (route C): one of `dense::FALLBACKS`.
    Dense(&'static str),
    /// Guest-plane geometry cannot be registered for map changes.
    Refused(&'static str),
}

/// The stencil plane of a depth and stencil image, as far as the game's memory names it.
enum StencilPlane {
    /// The image has no stencil aspect.
    Absent,
    /// The image has a stencil aspect and the plane's bytes are not known (no plane of its own named, a layout the engine refuses, a chain of levels): its units
    /// would have no bytes to follow.
    Unknown,
    /// The plane's layout and guest base.
    Known(NativeLayout, u64),
}

/// The stencil plane of an image of `aspect`, `width` x `height` texels, `levels` levels and `layers` layers whose depth target names `plane` (the plane's guest base
/// and DB_STENCIL_INFO swizzle mode, `Plan::stencil_plane`): one byte a texel, one level (the guest's stencil plane is a single level), `layers` slices.
/// Cost: one layout build per sparse candidate with a stencil aspect.
fn stencil_plane_of(plane: Option<(u64, u32)>, width: u32, height: u32, levels: u32, layers: u32, samples: u32, aspect: vk::ImageAspectFlags) -> StencilPlane {
    take_stencil_plane(&mut Evaluation::<Off>::off(), plane, width, height, levels, layers, samples, aspect)
}

#[inline(always)]
fn decide_stencil_plane<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, plane: Option<(u64, u32)>,
    width: u32, height: u32, levels: u32, layers: u32, samples: u32, aspect: vk::ImageAspectFlags,
) -> StencilPlane {
    // A stencil-only format's layout is the plane itself.
    if !aspect.contains(vk::ImageAspectFlags::STENCIL | vk::ImageAspectFlags::DEPTH) {
        return StencilPlane::Absent;
    }
    let Some((base, sw_mode)) = plane else {
        return rdna::decide!(P, evaluation, "image.sparse.stencil_layout.plane_missing", StencilPlane::Unknown);
    };
    if levels != 1 {
        return rdna::decide!(P, evaluation, "image.sparse.stencil_layout.levels", StencilPlane::Unknown);
    }
    match stencil_layout(sw_mode, width, height, layers, samples) {
        Some(layout) => rdna::decide!(P, evaluation, "image.sparse.stencil_layout.known", StencilPlane::Known(layout, base)),
        None => rdna::decide!(P, evaluation, "image.sparse.stencil_layout.layout_refused", StencilPlane::Unknown),
    }
}

#[inline(always)]
fn take_stencil_plane<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, plane: Option<(u64, u32)>,
    width: u32, height: u32, levels: u32, layers: u32, samples: u32, aspect: vk::ImageAspectFlags,
) -> StencilPlane {
    let plane = decide_stencil_plane(evaluation, plane, width, height, levels, layers, samples, aspect);
    rdna::consume_decision!(P, evaluation, "image.sparse.stencil_layout.consume", plane)
}

fn stencil_layout(sw_mode: u32, width: u32, height: u32, layers: u32, samples: u32) -> Option<NativeLayout> {
    let desc = SurfaceDesc { sw_mode, format: 1, width, height, levels: 1, slices: layers, linear_pitch: None };
    // Gfx10Lib::ComputeSurfaceInfoMacroTiled includes numFrags in the slice
    // size of both DB allocations. Stencil does not inherit the depth stride.
    let layout = if samples == 1 { NativeLayout::for_game(&desc) } else { NativeLayout::for_game_msaa(&desc, samples) };
    layout.ok().filter(|layout| layout.slice_size > 0)
}

fn stencil_input<'a>(stencil: &'a StencilPlane, asp: &'a super::offer::AspectSparse) -> Result<Option<units::StencilIn<'a>>, &'static str> {
    take_stencil_input(&mut Evaluation::<Off>::off(), stencil, asp)
}

#[inline(always)]
fn take_stencil_input<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, stencil: &'a StencilPlane, asp: &'a super::offer::AspectSparse,
) -> Result<Option<units::StencilIn<'a>>, &'static str> {
    let result = decide_stencil_input(evaluation, stencil, asp);
    rdna::consume_decision!(P, evaluation, "image.sparse.stencil_geometry.consume", result)
}

#[inline(always)]
fn decide_stencil_input<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, stencil: &'a StencilPlane, asp: &'a super::offer::AspectSparse,
) -> Result<Option<units::StencilIn<'a>>, &'static str> {
    // VkSparseImageMemoryRequirements: formatProperties "describes properties
    // of the sparse image format". Both split and shared stencil need guest bytes.
    match (stencil, asp.has_stencil()) {
        (StencilPlane::Known(layout, base), true) => rdna::decide!(P, evaluation, "image.sparse.stencil_geometry.known",
            Ok(Some(units::StencilIn { layout, base: *base, split: asp.stencil.as_ref().map(|s| &s.fs) }))),
        (_, false) => Ok(None),
        _ => rdna::decide!(P, evaluation, "image.sparse.stencil_geometry.missing",
            Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED)),
    }
}

#[cfg(test)]
fn observe_stencil_requirements(
    v: &mut crate::gpu::native_frame::issue::allwhy::what_if::wifimg::Visits,
    aspect: vk::ImageAspectFlags, stencil: &StencilPlane, base: u64, result: Option<Result<(), &'static str>>,
) {
    if !aspect.contains(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
        v.native_check(wf::STENCIL_GEOMETRY, 0, Predicate::Outside("no_secondary_stencil_requirement"), Some(base), None);
        return;
    }
    let domain = wf::Domain::StencilRequirement { guest_plane: matches!(stencil, StencilPlane::Known(..)) };
    v.native_check(wf::STENCIL_GEOMETRY, 0, Predicate::Domain(domain), Some(base), None);
    if let Some(result) = result {
        v.native_check(wf::STENCIL_GEOMETRY, 0, Predicate::Result(CheckResult::StencilRequirements, result), Some(base), result.err());
    } else {
        // The format query cannot supply the per-image aspect requirements.
        wf::residual(v, wf::STENCIL_GEOMETRY, "sparse_image_memory_requirements_not_created", Some(base));
    }
}

#[cfg(test)]
fn shadow_host_route(offer: &super::SparseOffer, ask: &Ask, unitless: bool, probe: &mut dyn make::Probe) -> Result<(), &'static str> {
    match make::verdict(true, true, unitless, offer, ask, probe) {
        make::Verdict::Sparse => Ok(()),
        make::Verdict::Dense(why) => Err(why),
        make::Verdict::Plain => unreachable!("the image is a PRT candidate"),
    }
}

#[cfg(test)]
fn carry_overlap(new: &[(Part, Residency)], old: &[(Part, Residency)]) -> usize {
    let old: std::collections::HashSet<_> = old.iter().map(|&(part, _)| part).collect();
    new.iter().filter(|(part, _)| old.contains(part)).count()
}

#[cfg(test)]
fn observe_sparse_host(
    v: &mut crate::gpu::native_frame::issue::allwhy::what_if::wifimg::Visits, base: u64,
    attached: bool, actual: make::Verdict, shadow: impl FnOnce(&mut make::ProbeMemo) -> Result<(), &'static str>,
) {
    let route = if attached {
        match actual { make::Verdict::Dense(why) => Err(why), _ => Ok(()) }
    } else {
        shadow(&mut v.sparse_host_offer)
    };
    v.native_check(wf::SPARSE_HOST, 0, Predicate::SparseHost(route), Some(base), route.err());
}

#[cfg(test)]
fn observe_carry_overlap(
    v: &mut crate::gpu::native_frame::issue::allwhy::what_if::wifimg::Visits,
    base: u64, units: &[(Part, Residency)], carried: Option<&[(Part, Residency)]>,
) {
    if let Some(old) = carried {
        let matches = carry_overlap(units, old);
        v.native_check(wf::CARRY_UNITS, 0, Predicate::CarryOverlap(matches), Some(matches as u64), None);
    } else {
        v.native_check(wf::CARRY_UNITS, 0, Predicate::Outside("no_prior_sparse_incarnation"), Some(base), None);
    }
}

#[inline(always)]
fn decide_depth_registration<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, proof: Option<super::super::DepthLayout>, which: DsPlane,
    layout: &NativeLayout, base: u64, levels: u32, layers: u32, stencil: &StencilPlane,
) -> Result<(), &'static str> {
    let Some(proof) = proof else {
        return rdna::decide!(P, evaluation, "image.sparse.depth_layout.missing", Err(which.layout_error()));
    };
    if let Err(why) = proof.plane(which).and_then(|plane| plane.check_map_layout(which, base, layout, levels, layers)) {
        return rdna::decide!(P, evaluation, "image.sparse.depth_layout.primary", Err(why));
    }
    let result = match stencil {
        StencilPlane::Known(layout, base) => proof.plane(DsPlane::Stencil).and_then(|plane|
            plane.check_map_layout(DsPlane::Stencil, *base, layout, levels, layers)),
        StencilPlane::Unknown => Err(DsPlane::Stencil.layout_error()),
        StencilPlane::Absent => Ok(()),
    };
    match result {
        Ok(()) => rdna::decide!(P, evaluation, "image.sparse.depth_layout.matches", Ok(())),
        Err(why) => rdna::decide!(P, evaluation, "image.sparse.depth_layout.stencil", Err(why)),
    }
}

#[inline(always)]
fn take_depth_registration<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, proof: Option<super::super::DepthLayout>, which: DsPlane,
    layout: &NativeLayout, base: u64, levels: u32, layers: u32, stencil: &StencilPlane,
) -> Result<(), &'static str> {
    let checked = decide_depth_registration(evaluation, proof, which, layout, base, levels, layers, stencil);
    rdna::consume_decision!(P, evaluation, "image.sparse.depth_layout.consume", checked)
}

#[cfg(test)]
fn observe_depth_registration(
    v: &mut crate::gpu::native_frame::issue::allwhy::what_if::wifimg::Visits,
    checked: Result<(), &'static str>, base: u64, generation: u64, attached: bool,
) {
    v.native_check(wf::DEPTH_FEED, 0, Predicate::DepthRegistration(checked), Some(base), checked.err());
    if checked.is_ok() && !attached {
        wf::residual(v, wf::DEPTH_FEED, "replay_has_no_generation_matched_direct_backing_feed", Some(generation));
    }
}

/// What the creation rule says of an image before the device is asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum Case {
    /// Not a PRT image: made as it always was, nothing counted.
    Plain,
    /// Made as it always was, and counted under the name (a PRT image the rule cannot form units for).
    PlainNamed(&'static str),
    /// A PRT image (non-resident bytes now or later): sparse, or a named dense route.
    Prt,
}

const PRT_CASE_ROW: RowKey<'static> = RowKey {
    family: "wifimg", owner: "images/sparse/attempt.rs::prt_case", check: "image.sparse.route",
    part: "0", prerequisite: "slice size or PRT aperture or nonresident span",
};
const SPARSE_VERDICT_ROW: RowKey<'static> = RowKey {
    owner: "images/sparse/attempt.rs::sparse_try", part: "1", prerequisite: "PRT case and sparse offer", ..PRT_CASE_ROW
};
const STENCIL_OVERLAP_ROW: RowKey<'static> = RowKey {
    check: "image.sparse.stage", part: "1", prerequisite: "stencil and primary plane spans", ..SPARSE_VERDICT_ROW
};
const MEMORY_TYPE_ROW: RowKey<'static> = RowKey {
    part: "6", prerequisite: "reported memory type bits", ..STENCIL_OVERLAP_ROW
};

const STENCIL_LAYOUT_ROW: RowKey<'static> = RowKey {
    check: "image.sparse.stencil_span", part: "0", prerequisite: "layout supplies nonzero slice", ..STENCIL_OVERLAP_ROW
};
const DEPTH_LAYOUT_ROW: RowKey<'static> = RowKey {
    part: "0", prerequisite: "DB/stencil copy aspects and layout", ..STENCIL_OVERLAP_ROW
};

const SPARSE_CREATE_ROW: RowKey<'static> = RowKey {
    part: "2", prerequisite: "enabled sparse creation route", ..STENCIL_OVERLAP_ROW
};
const SPARSE_PROPERTIES_ROW: RowKey<'static> = RowKey {
    part: "3", prerequisite: "created image and device offer cache", ..SPARSE_CREATE_ROW
};
const SPARSE_REQUIREMENTS_ROW: RowKey<'static> = RowKey {
    part: "4", prerequisite: "actual format properties and memory requirements", ..SPARSE_CREATE_ROW
};
const SPARSE_UNITS_ROW: RowKey<'static> = RowKey {
    part: "5", prerequisite: "layout, spans and sparse aspect sizes", ..SPARSE_CREATE_ROW
};
const SPARSE_HOST_ROW: RowKey<'static> = RowKey {
    check: "image.sparse.host", part: "0", prerequisite: "sparse selected", ..SPARSE_CREATE_ROW
};
const REPLAY_MAP_ORDER_ROW: RowKey<'static> = RowKey {
    check: "image.sparse.replay_map_order", prerequisite: "saved replay selected sparse creation", ..SPARSE_HOST_ROW
};
const SPARSE_STENCIL_ROW: RowKey<'static> = RowKey {
    check: "image.sparse.stencil_geometry", prerequisite: "Vulkan stencil aspect requires guest stencil layout", ..SPARSE_HOST_ROW
};
const SPARSE_CARRY_ROW: RowKey<'static> = RowKey {
    check: "image.sparse.carry_units", prerequisite: "prior sparse image at same identity", ..SPARSE_HOST_ROW
};

#[inline(always)]
fn decide_replay_map_order<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, arena: &dyn Arena, whole: GuestRange, depth: bool,
    stencil: Option<GuestRange>, metadata_range: impl FnOnce() -> Option<GuestRange>,
) -> Result<(), &'static str> {
    // NFSAVE4 records map generations and submission ordinals on separate clocks.
    // A touching change cannot be ordered against the submission using any of these planes.
    if arena.unordered_sparse_map(whole, depth)
        || stencil.is_some_and(|range| arena.unordered_sparse_map(range, true))
        || metadata_range().is_some_and(|range| arena.unordered_sparse_map(range, true))
    {
        return rdna::decide!(P, evaluation, "image.sparse.map_order.dense", Err(name::PRT_REPLAY_MAP_ORDER_UNPROVEN));
    }
    rdna::decide!(P, evaluation, "image.sparse.map_order.sparse", Ok(()))
}

#[inline(always)]
fn take_replay_map_order<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, arena: &dyn Arena, whole: GuestRange, depth: bool,
    stencil: Option<GuestRange>, metadata_range: impl FnOnce() -> Option<GuestRange>,
) -> Result<(), &'static str> {
    let order = decide_replay_map_order(evaluation, arena, whole, depth, stencil, metadata_range);
    rdna::consume_decision!(P, evaluation, "image.sparse.map_order.consume", order)
}

#[inline(always)]
fn decide_sparse_host<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, state: &make::State,
) -> Option<super::host::SharedBinder> {
    match &state.host {
        Some(host) => rdna::decide!(P, evaluation, "image.sparse.host.attached", Some(host.clone())),
        None => None,
    }
}

#[inline(always)]
fn take_sparse_host<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, state: &make::State,
) -> Option<super::host::SharedBinder> {
    let host = decide_sparse_host(evaluation, state);
    rdna::consume_decision!(P, evaluation, "image.sparse.host.consume", host)
}

fn decide_sparse_creation<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, device: &ash::Device,
    info: &vk::ImageCreateInfo<'_>, mutable: Option<&vk::ImageCreateInfo<'_>>,
) -> Result<(vk::Image, bool), vk::Result> {
    #[cfg(test)]
    let mock = crate::gpu::vk::test_failure::take(crate::gpu::vk::test_failure::Call::CreateImage);
    #[cfg(not(test))]
    let mock = None::<vk::Result>;
    let created = match mock {
        Some(error) => Err(lost_code(error, "vkCreateImage")),
        None => {
            let create = |ci: &vk::ImageCreateInfo<'_>| unsafe {
                device.create_image(ci, None).map_err(vk_lost("vkCreateImage"))
            };
            create_sparse_with_optional_view(info, mutable, create)
        }
    };
    match created {
        Ok(image) => rdna::decide!(P, evaluation, "image.sparse.create.created", Ok(image)),
        Err(error) => rdna::decide!(P, evaluation, "image.sparse.create.refused", Err(error)),
    }
}

fn create_sparse_with_optional_view(
    info: &vk::ImageCreateInfo<'_>, mutable: Option<&vk::ImageCreateInfo<'_>>,
    create: impl Fn(&vk::ImageCreateInfo<'_>) -> Result<vk::Image, vk::Result>,
) -> Result<(vk::Image, bool), vk::Result> {
    if let Some(ci) = mutable {
        match create(ci) {
            Ok(image) => return Ok((image, true)),
            Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED) => {}
            Err(error) => return Err(error),
        }
    }
    create(info).map(|image| (image, false))
}

#[test]
fn sparse_byte_view_creation_retains_plain_fallback_and_real_errors() {
    use ash::vk::Handle;
    use std::cell::Cell;
    let plain = vk::ImageCreateInfo::default().flags(make::sparse_flags(vk::ImageCreateFlags::empty()));
    let pair = plain.flags(plain.flags | vk::ImageCreateFlags::MUTABLE_FORMAT);
    let image = vk::Image::from_raw(1);
    let calls = Cell::new(0);
    let try_make = |answer| {
        create_sparse_with_optional_view(&plain, Some(&pair), |info| {
            calls.set(calls.get() + 1);
            if info.flags == pair.flags { answer } else { Ok(image) }
        })
    };
    assert_eq!(try_make(Ok(image)), Ok((image, true)));
    assert_eq!(calls.replace(0), 1);
    assert_eq!(try_make(Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)), Ok((image, false)));
    assert_eq!(calls.replace(0), 2);
    assert_eq!(try_make(Err(vk::Result::ERROR_DEVICE_LOST)), Err(vk::Result::ERROR_DEVICE_LOST));
    assert_eq!(calls.replace(0), 1);
    assert_eq!(create_sparse_with_optional_view(&plain, None, |info| {
        calls.set(calls.get() + 1);
        assert_eq!(info.flags, plain.flags);
        Ok(image)
    }), Ok((image, false)));
    assert_eq!(calls.get(), 1);
}

#[inline]
fn take_sparse_creation<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, device: &ash::Device,
    info: &vk::ImageCreateInfo<'_>, mutable: Option<&vk::ImageCreateInfo<'_>>,
) -> Result<(vk::Image, bool), vk::Result> {
    let created = decide_sparse_creation(evaluation, device, info, mutable);
    rdna::consume_decision!(P, evaluation, "image.sparse.create.consume", created)
}

fn decide_sparse_properties<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, probe: &mut make::CtxProbe<'_>, ask: &Ask,
) -> Result<Vec<super::offer::FormatEntry>, &'static str> {
    // The same immutable device and key already passed Probe::support.
    match probe.entries(ask) {
        Ok(entries) => rdna::decide!(P, evaluation, "image.sparse.properties.cached", Ok(entries)),
        Err(why) => Err(why),
    }
}

#[inline]
fn take_sparse_properties<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, probe: &mut make::CtxProbe<'_>, ask: &Ask,
) -> Result<Vec<super::offer::FormatEntry>, &'static str> {
    let props = decide_sparse_properties(evaluation, probe, ask);
    rdna::consume_decision!(P, evaluation, "image.sparse.properties.consume", props)
}

const SPARSE_BIND_ROW: RowKey<'static> = RowKey {
    part: "7", prerequisite: "registered image, bind parts and native sparse host", ..SPARSE_CREATE_ROW
};
const SPARSE_DEPTH_FEED_ROW: RowKey<'static> = RowKey {
    check: "image.sparse.register_depth_feed", prerequisite: "attached lane and depth origin", ..SPARSE_HOST_ROW
};

fn decide_initial_sparse_bind<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, binder: &mut dyn super::host::StoreBinder,
    image: vk::Image, parts: &[(Part, Residency)],
) -> Result<u64, &'static str> {
    match binder.set_residency(image, parts) {
        Ok(0) => rdna::decide!(P, evaluation, "image.sparse.initial_bind.empty", Ok(0)),
        Ok(value) => rdna::decide!(P, evaluation, "image.sparse.initial_bind.queued", Ok(value)),
        Err(why) => rdna::decide!(P, evaluation, "image.sparse.initial_bind.refused", Err(why)),
    }
}

#[inline]
fn take_initial_sparse_bind<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, binder: &mut dyn super::host::StoreBinder,
    id: SparseId, image: vk::Image, parts: &[(Part, Residency)],
) -> Result<u64, &'static str> {
    let bound = decide_initial_sparse_bind(evaluation, binder, image, parts);
    if bound.is_err() {
        let _ = binder.release(id, image);
    }
    rdna::consume_decision!(P, evaluation, "image.sparse.initial_bind.consume", bound)
}

#[inline(always)]
fn decide_depth_feed<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, copy_aspect: vk::ImageAspectFlags, depth_origin: bool,
) -> bool {
    if DsPlane::of_aspect(copy_aspect).is_some() && depth_origin {
        return rdna::decide!(P, evaluation, "image.sparse.depth_feed.follow", true);
    }
    rdna::decide!(P, evaluation, "image.sparse.depth_feed.ordinary", false)
}

#[inline]
fn register_sparse_depth<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, copy_aspect: vk::ImageAspectFlags, depth_origin: bool,
    feed: &mut super::feed::Feed, log: &dyn MapLog, base: u64, id: SparseId, generation: u64, htile: Option<(u64, u64)>,
) -> bool {
    let track = decide_depth_feed(evaluation, copy_aspect, depth_origin);
    if track {
        feed.register_depth(log, base, id, generation, htile);
    }
    rdna::consume_decision!(P, evaluation, "image.sparse.depth_feed.consume", track)
}

#[cfg(test)]
#[path = "attempt/fiximgc_witnesses.rs"]
pub(crate) mod fiximgc_witnesses;
#[cfg(test)]
#[path = "attempt/fixrsparse2_tests.rs"]
pub(crate) mod fixrsparse2_tests;
#[cfg(test)]
#[path = "attempt/fixm3b4_proof.rs"]
pub(crate) mod fixm3b4_proof;

/// The creation rule (pure). `slice`: the layout's `slice_size`, None when the layout is unavailable. `has_spans`: the span holds a non-resident byte
/// now (asked only for a layout with bytes). `region`: whether the image's span meets a PRT aperture (asked only when the answer decides: no byte is
/// non-resident now, or the layout is unavailable).
pub(in crate::gpu::native_frame::images) fn prt_case(slice: Option<u64>, has_spans: bool, region: &dyn Fn() -> bool) -> Case {
    take_prt_case(&mut Evaluation::<Off>::off(), slice, has_spans, region)
}

#[inline(always)]
fn decide_prt_case<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, slice: Option<u64>, has_spans: bool, region: &dyn Fn() -> bool,
) -> Case {
    match slice {
        None if region() => rdna::decide!(P, evaluation, "image.sparse.prt.missing_in_aperture",
            Case::PlainNamed(name::PRT_LAYOUT_UNAVAILABLE)),
        None => rdna::decide!(P, evaluation, "image.sparse.prt.missing_outside_aperture", Case::Plain),
        Some(0) => rdna::decide!(P, evaluation, "image.sparse.prt.empty", Case::Plain),
        Some(_) if has_spans || region() => rdna::decide!(P, evaluation, "image.sparse.prt.sparse", Case::Prt),
        Some(_) => rdna::decide!(P, evaluation, "image.sparse.prt.mapped_outside_aperture", Case::Plain),
    }
}

#[inline(always)]
fn take_prt_case<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, slice: Option<u64>, has_spans: bool, region: &dyn Fn() -> bool,
) -> Case {
    let case = decide_prt_case(evaluation, slice, has_spans, region);
    rdna::consume_decision!(P, evaluation, "image.sparse.prt.consume", case)
}

// VkSparseImageMemoryRequirements names the requests per image aspect; a
// guest span shared by two planes cannot be registered as two distinct planes.
#[inline(always)]
fn decide_stencil_disjoint<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, primary: GuestRange, stencil: Option<GuestRange>,
) -> bool {
    if stencil.is_some_and(|w| w.base < primary.base + primary.len && primary.base < w.base + w.len) {
        return rdna::decide!(P, evaluation, "image.sparse.stencil_span.overlap", false);
    }
    rdna::decide!(P, evaluation, "image.sparse.stencil_span.disjoint", true)
}

#[inline(always)]
fn take_stencil_disjoint<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, primary: GuestRange, stencil: Option<GuestRange>,
) -> bool {
    let result = decide_stencil_disjoint(evaluation, primary, stencil);
    rdna::consume_decision!(P, evaluation, "image.sparse.stencil_span.consume", result)
}

/// Without per-layer uploads this case needs a dense texture, even if it starts fully mapped.
fn live_array_tail_requires_dense(ask: &Ask, fs: &FormatSparse, base: u64, slice: u64) -> bool {
    let shader_or_target_write = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::COLOR_ATTACHMENT;
    ask.layers > 1
        && !ask.volume
        && ask.samples == vk::SampleCountFlags::TYPE_1
        && !ask.usage.intersects(shader_or_target_write)
        && fs.single_miptail()
        && fs.first_tail_lod == 0
        && fs.tail_size != 0
        && slice != 0
        && base.is_multiple_of(crate::mem::PAGE)
        && slice.is_multiple_of(crate::mem::PAGE)
}

fn shared_tail_follows_layers(ask: &Ask, aspect: vk::ImageAspectFlags, skip_layers: u32, made_texture: bool, fs: &FormatSparse) -> bool {
    aspect == vk::ImageAspectFlags::COLOR && skip_layers == 0 && made_texture
        && ask.layers > 1 && !ask.volume && ask.samples == vk::SampleCountFlags::TYPE_1
        && ask.usage.contains(vk::ImageUsageFlags::SAMPLED)
        && !ask.usage.intersects(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        && fs.single_miptail() && fs.first_tail_lod == 0 && fs.tail_size != 0
}

/// The units of a sparse image from `generic`, the evaluated generic route's result (`units::take_units_of_planes`), and `tail_layers`, each layer's tail state
/// when the engine can follow the layers of a shared tail (`Feed::register_tail_layers`). `need_feed`: the image is a live array whose layers can outgrow one
/// shared tail ([`live_array_tail_requires_dense`]). The generic result is returned as it is unless the layers are followed (`units::follow_shared_tail`); an
/// image that needs the follow and has none stays the named dense route even when its layers agree now.
fn tracked_units(
    generic: Result<Vec<(Part, Residency)>, &'static str>, tail_layers: Option<&[Residency]>, need_feed: bool,
    stencil: bool, meta: Option<&FormatSparse>, layers: u32,
) -> Result<Vec<(Part, Residency)>, &'static str> {
    match tail_layers {
        Some(states) => units::follow_shared_tail(generic, states, stencil, meta, layers),
        None if need_feed && generic.is_ok() => Err(name::PRT_SPARSE_SINGLE_MIPTAIL),
        None => generic,
    }
}

/// The named dense route of a volume the game views (or may view) as 2D (route C, `dense.rs::route_of`): the volume is made dense with the zero bytes under every
/// non-resident span, so it can carry `2D_VIEW_COMPATIBLE`. Vulkan forbids that flag on a sparse image (VUID-VkImageCreateInfo-imageType-10197), and a
/// sampled or storage 2D view of a 3D image needs it (VUID-VkImageViewCreateInfo-image-06728, VUID-VkDescriptorImageInfo-imageView-07796), so a sparse volume has no
/// such view and its read is refused `image_view_2d_of_3d_image_not_compatible` (`createinfo::view2d_refusal`).
pub(in crate::gpu::native_frame::images) const PRT_VOLUME_VIEW2D_DENSE: &str = "prt_volume_view2d_dense";

/// Whether a PRT volume is made dense (`PRT_VOLUME_VIEW2D_DENSE`) in place of sparse. Only a volume on a device that offers a 2D view of a volume in a
/// descriptor (`offer`: the device's own report, `images::view_offer`; `sampler2DViewOf3D` or `image2DViewOf3D`, the features `createinfo::view2d_flag` sets
/// the flag on) can gain from it: with neither offered no image carries the flag and the decode already refuses a 2D view of a volume by name, so the volume
/// stays sparse. Then:
/// - `viewed_2d`: the game's T# history shows a 2D view of a volume at this base (`NativeImages::sparse_note_volume_view_2d`): dense, whatever its residency;
/// - no use is known at creation: dense where every byte of the volume is backed by the game now (`has_spans` false: no non-resident span, the image only lies
///   in a PRT aperture), sparse where the game left blocks unbound (`has_spans`), the one case a sparse volume is worth its blocks. Route C follows the
///   game's later map changes under a dense volume as it does for any dense image.
/// Pure: the offer is the device's report, no card or vendor key.
pub(in crate::gpu::native_frame::images) fn volume_view2d_dense(volume: bool, offer: &rdna::translate::ViewOffer, has_spans: bool, viewed_2d: bool) -> bool {
    volume && (offer.sampled_2d_of_3d || offer.storage_2d_of_3d) && (viewed_2d || !has_spans)
}

impl<D: ImageDiagnostics> NativeImages<D> {
    pub(in crate::gpu::native_frame::images) fn observe_saved_residency_layout(
        records: &make::State, base: u64, entry: &super::super::Entry, planes: &mut super::feed::ReplayPlanes,
    ) {
        let Some(id) = entry.sparse else { return };
        let Some(record) = records.record(id) else { return };
        let Ok(layout) = &entry.layout else { return };
        let primary = ImageUnits { layout: layout.clone(), base, layers: record.layers, levels: record.levels, fs: record.fs };
        let geometry = ImagePlanes { primary, stencil: record.stencil.as_deref().cloned(), meta: record.extra.meta };
        planes.register_units(base, record.units.iter().filter_map(|&(part, _)| units::replay_unit_ranges(&geometry, part)));
    }

    /// Makes the image of `ci` sparse when the rule says so; else the named dense route or the plain path (the caller makes the dense image from the same
    /// `ci`). The returned image has no memory yet: its resident units' binds are queued, not done (every batch not yet submitted waits the bind's
    /// semaphore value, `Spine::queue_bind`, so the frame's uses run after it).
    pub(in crate::gpu::native_frame::images) fn sparse_try<P: EvaluationPolicy>(
        &mut self, evaluation: &mut Evaluation<'_, P>,
        io: &mut Io<'_>, p: &Plan, ci: &vk::ImageCreateInfo<'_>, aspect: vk::ImageAspectFlags,
    ) -> Made {
        use crate::gpu::native_frame::issue::allwhy::what_if::wifimg as w;
        let slice = p.layout.as_ref().ok().map(|l| l.slice_size);
        // The bytes the image's span covers: the layout's, else the extent a layout refusal still names, else its first byte.
        let whole = GuestRange { base: p.base, len: slice.or(p.slice_extent).unwrap_or(1).saturating_mul(p.layers as u64) };
        // The generation the feed follows from: read before the spans are asked, so a change after it is applied by the feed's next poll.
        let log: &dyn MapLog = if D::SAVED_REPLAY { io.arena.saved_sparse_log().unwrap_or(&KernelLog) } else { &KernelLog };
        let generation = log.generation();
        let mut spans = if slice.is_some_and(|s| s > 0) { io.arena.non_resident_spans(whole) } else { Vec::new() };
        // The stencil plane the game keeps beside the depth plane: its own span, asked the same way (only for a layout with bytes).
        let stencil = if slice.is_some_and(|s| s > 0) {
            w::with_image_evaluation(&self.contents.ledger.diagnostics, STENCIL_LAYOUT_ROW,
                STENCIL_LAYOUT_ROW.prerequisite,
                |evaluation| take_stencil_plane(evaluation, p.stencil_plane, p.width, p.height, p.levels, p.layers, p.samples, aspect),
                || stencil_plane_of(p.stencil_plane, p.width, p.height, p.levels, p.layers, p.samples, aspect))
        } else {
            StencilPlane::Absent
        };
        let stencil_whole = match &stencil {
            StencilPlane::Known(l, base) => Some(GuestRange { base: *base, len: l.slice_size.saturating_mul(p.layers as u64) }),
            _ => None,
        };
        let stencil_spans = stencil_whole.map_or_else(Vec::new, |w| io.arena.non_resident_spans(w));
        // The rule asks either plane: a plane in a PRT aperture may be unmapped later.
        let has_spans = !spans.is_empty() || !stencil_spans.is_empty();
        let region = || io.arena.prt_region(whole) || stencil_whole.is_some_and(|w| io.arena.prt_region(w));
        let case = w::with_image_evaluation(&self.contents.ledger.diagnostics, PRT_CASE_ROW,
            PRT_CASE_ROW.prerequisite, |evaluation| take_prt_case(evaluation, slice, has_spans, &region),
            || prt_case(slice, has_spans, &region));
        if D::WHAT_IF && slice.is_some_and(|bytes| bytes != 0) {
            self.contents.ledger.diagnostics.what_if(|v| {
                v.replay_planes.register_image(p.base, aspect, whole, stencil_whole,
                    p.depth_layout.and_then(|layout| layout.htile_range()));
                if case == Case::Prt { v.replay_planes.register_copy_samples(p.base, p.samples); }
            });
        }
        match case {
            Case::Plain => return Made::Plain,
            Case::PlainNamed(n) => {
                self.sparse.note(n);
                self.fill_line(format!("{n}: surface {:#x} {:?} {}x{} lv{} x{} made plain, its layout is unavailable and it lies in a PRT aperture", p.base, p.format, p.width, p.height, p.levels, p.layers));
                return Made::Plain;
            }
            Case::Prt => {}
        }
        let Ok(layout) = p.layout.as_ref() else { return Made::Plain };
        // The binder's geometry is immutable after registration. Prove its
        // guest addressing before any Vulkan residency bind can be queued.
        let copy_aspect = super::dense::copy_aspect(p.format, aspect);
        if let Some(which) = DsPlane::of_aspect(copy_aspect) {
            let checked = w::with_image_evaluation(&self.contents.ledger.diagnostics, DEPTH_LAYOUT_ROW,
                DEPTH_LAYOUT_ROW.prerequisite,
                |evaluation| take_depth_registration(evaluation, p.depth_layout, which, layout, p.base, p.levels, p.layers, &stencil),
                || take_depth_registration(&mut Evaluation::<Off>::off(), p.depth_layout, which, layout, p.base, p.levels, p.layers, &stencil));
            if let Err(why) = checked {
                // No legal depth plan reaches this arm: a depth target bind and a depth twin texture both carry the layout proof of
                // the very layout the registration asks. The branch is closed by the branch-level domain proof `fixm3b4_proof::proof`
                // (seal_audit::BranchProof), whose test walks the legal domain through the production builders.
                return rdna::decide!(P, evaluation, "draw.target.create_attempt.sparse_layout_refused", Made::Refused(why));
            }
        }
        // From here the image has bytes the game has not mapped, or may unmap: sparse, or a named dense route.
        // A colour target's volume is made with `2D_ARRAY_COMPATIBLE`, which Vulkan forbids with a sparse flag (VUID-VkImageCreateInfo-flags-09403): its
        // bytes over unmapped pages take the named dense route, as a format the device has no sparse entry for does.
        if ci.flags.contains(vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE) {
            return self.sparse_dense(name::PRT_VOLUME_TARGET_DENSE);
        }
        let ask = Ask { format: p.format, usage: ci.usage, flags: make::sparse_flags(ci.flags), volume: p.volume, samples: ci.samples, width: p.width, height: p.height, depth: p.depth, layers: p.layers, levels: p.levels };
        let offer = super::dense::device_offer();
        let attached = self.sparse.attached();
        let unitless = !units::forms_units(layout);
        let mut observed_verdict = None;
        if D::WHAT_IF {
            self.contents.ledger.diagnostics.what_if(|v| {
                if let Some(mut evaluation) = v.image_evaluation(SPARSE_VERDICT_ROW, SPARSE_VERDICT_ROW.prerequisite) {
                    observed_verdict = Some(make::take_verdict(&mut evaluation, attached, unitless, &offer,
                        &ask, &mut self.sparse.probe()));
                }
            });
        }
        let verdict = observed_verdict.unwrap_or_else(||
            make::verdict(true, attached, unitless, &offer, &ask, &mut self.sparse.probe()));
        match verdict {
            make::Verdict::Sparse => {}
            make::Verdict::Dense(n) => return self.sparse_dense(n),
            make::Verdict::Plain => return Made::Plain,
        }
        if let Some(dense) = self.replay_map_fallback(io.arena, whole, copy_aspect != vk::ImageAspectFlags::COLOR,
            stencil_whole, || p.depth_layout.and_then(|depth| depth.htile_range()))
        {
            return dense;
        }
        // A volume the game views as 2D cannot be sparse and carry `2D_VIEW_COMPATIBLE` (see `volume_view2d_dense`): dense, as a colour target's volume is.
        if volume_view2d_dense(p.volume, &crate::gpu::native_frame::images::view_offer(), has_spans, self.sparse.volume_viewed_2d(p.base)) {
            return self.sparse_dense(PRT_VOLUME_VIEW2D_DENSE);
        }
        let host = w::with_image_evaluation(&self.contents.ledger.diagnostics, SPARSE_HOST_ROW,
            SPARSE_HOST_ROW.prerequisite, |evaluation| take_sparse_host(evaluation, &self.sparse),
            || take_sparse_host(&mut Evaluation::<Off>::off(), &self.sparse));
        let Some(host) = host else { return self.sparse_dense(name::PRT_SPARSE_UNSUPPORTED) };
        // The planes are memory of their own: spans of two planes that overlap cannot be told apart.
        let disjoint = w::with_image_evaluation(&self.contents.ledger.diagnostics, STENCIL_OVERLAP_ROW,
            STENCIL_OVERLAP_ROW.prerequisite, |evaluation| take_stencil_disjoint(evaluation, whole, stencil_whole),
            || take_stencil_disjoint(&mut Evaluation::<Off>::off(), whole, stencil_whole));
        if !disjoint {
            return self.sparse_dense(name::PRT_BIND_GRANULARITY);
        }
        // Every plane's non-resident spans as one sorted list (the planes are disjoint): what `units_of_planes` and the feed's query both see.
        spans.extend(stencil_spans);
        spans.sort_unstable();
        let c = self.device();
        // The queue that binds may be in a family of its own (a device whose graphics family lacks `VK_QUEUE_SPARSE_BINDING_BIT`, prtb8queue): then the
        // image is `CONCURRENT` over the families in use and that one (`imagelife::sparse_sharing_families`); otherwise it is made as the dense image is.
        let mut in_use = vec![c.queue_family];
        if self.retirement.live_retire {
            in_use.extend(c.compute.as_ref().map(|k| k.family));
        }
        let sharing = crate::gpu::native_frame::imagelife::sparse_sharing_families(&in_use, offer.queue_family);
        let sci = (*ci).flags(ask.flags);
        let sci = match &sharing {
            Some(f) => sci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(f),
            None => sci,
        };
        // One sparse allocation is shared by the storage and sampled views.
        // Keep the ordinary sparse request available if the driver rejects the pair.
        let sampled_pair = self.sparse_byte_pair_for(&ask);
        let formats = [p.format, sampled_pair.unwrap_or(p.format)];
        let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&formats);
        let mutable = if sampled_pair.is_some() {
            Some(sci.flags(sci.flags | vk::ImageCreateFlags::MUTABLE_FORMAT).push_next(&mut list))
        } else {
            None
        };
        let created = w::with_image_evaluation(&self.contents.ledger.diagnostics, SPARSE_CREATE_ROW,
            SPARSE_CREATE_ROW.prerequisite,
            |evaluation| take_sparse_creation(evaluation, &c.device, &sci, mutable.as_ref()),
            || take_sparse_creation(&mut Evaluation::<Off>::off(), &c.device, &sci, mutable.as_ref()));
        let (image, made_mutable) = match created {
            Ok(result) => result,
            Err(e) => {
                crate::warn!("native images: sparse vkCreateImage {:?} {}x{} lv{} x{}: {e}", p.format, p.width, p.height, p.levels, p.layers);
                return self.sparse_dense(name::PRT_SPARSE_FORMAT_UNSUPPORTED);
            }
        };
        let fail = |this: &mut NativeImages<D>, why: &'static str| -> Made {
            unsafe { crate::gpu::native_frame::bindless::destroy_owned_image(&c.device, image) };
            this.sparse_dense(why)
        };
        let reqs = unsafe { c.device.get_image_sparse_memory_requirements(image) };
        let mut observed = None;
        if D::WHAT_IF {
            self.contents.ledger.diagnostics.what_if(|v| {
                if let Some(mut evaluation) = v.image_evaluation(SPARSE_PROPERTIES_ROW, SPARSE_PROPERTIES_ROW.prerequisite) {
                    observed = Some(take_sparse_properties(&mut evaluation, &mut self.sparse.probe(), &ask));
                }
            });
        }
        let props = observed.unwrap_or_else(|| take_sparse_properties(&mut Evaluation::<Off>::off(), &mut self.sparse.probe(), &ask));
        let props = match props {
            Ok(p) => p,
            Err(n) => return fail(self, n),
        };
        let asp = w::with_image_evaluation(&self.contents.ledger.diagnostics, SPARSE_REQUIREMENTS_ROW,
            SPARSE_REQUIREMENTS_ROW.prerequisite,
            |evaluation| make::take_image_requirements(evaluation, &reqs, aspect, &props),
            || make::pick_aspects(&reqs, aspect, &props));
        let asp = match asp {
            Ok(a) => a,
            Err(n) => return fail(self, n),
        };
        let fs = asp.primary.fs;
        // The stencil aspect needs the plane's bytes: an image that has one with none known is not made sparse (no byte of it would be followed).
        let stencil_in = w::with_image_evaluation(&self.contents.ledger.diagnostics, SPARSE_STENCIL_ROW,
            SPARSE_STENCIL_ROW.prerequisite, |evaluation| take_stencil_input(evaluation, &stencil, &asp),
            || stencil_input(&stencil, &asp));
        let stencil_in = match stencil_in {
            Ok(input) => input,
            Err(why) => return fail(self, why),
        };
        let mem = unsafe { c.device.get_image_memory_requirements(image) };
        // Every image takes the generic route first, and its decision is the row's record (`take_units_of_planes`, registered): a tracked shared tail is never
        // formed without it. What follows only reads its result.
        let generic = w::with_image_evaluation(&self.contents.ledger.diagnostics, SPARSE_UNITS_ROW,
            SPARSE_UNITS_ROW.prerequisite,
            |evaluation| units::take_units_of_planes(evaluation, layout, p.base, p.layers, p.levels, &spans, &fs, stencil_in, asp.meta.as_ref()),
            || units::units_of_planes(layout, p.base, p.layers, p.levels, &spans, &fs, stencil_in, asp.meta.as_ref()));
        // Only the live, tracked, fully tail-resident layout can represent different layer states.
        // All other consumers use the generic units, including depth and saved inputs.
        let need_feed = !D::SAVED_REPLAY && aspect == vk::ImageAspectFlags::COLOR && p.skip_layers == 0
            && p.made == super::super::Made::Texture && live_array_tail_requires_dense(&ask, &fs, p.base, layout.slice_size);
        // A stencil plane or a metadata aspect with parts is a second part the feed cannot follow (`units::follow_shared_tail`, which holds that rule).
        let tail_layers = if need_feed && self.sparse.lane.is_some()
            && shared_tail_follows_layers(&ask, aspect, p.skip_layers, p.made == super::super::Made::Texture, &fs) {
            units::shared_tail_layers(layout, p.base, p.layers, p.levels, &spans, &fs)
        } else {
            None
        };
        let units = tracked_units(generic, tail_layers.as_deref(), need_feed, stencil_in.is_some(), asp.meta.as_ref(), p.layers);
        // The feed's follow of the layers is registered only for units the helper admitted.
        let tail_layers = tail_layers.filter(|_| units.is_ok());
        let mut units = match units {
            Ok(u) => u,
            Err(n) => return fail(self, n),
        };
        if let Some(old) = self.sparse.carry.take() {
            let mut observed = false;
            if D::WHAT_IF {
                self.contents.ledger.diagnostics.what_if(|v| {
                    if let Some(mut evaluation) = v.image_evaluation(SPARSE_CARRY_ROW, SPARSE_CARRY_ROW.prerequisite) {
                        make::carry_units_with(&mut evaluation, &mut units, &old);
                        observed = true;
                    }
                });
            }
            if !observed {
                make::carry_units(&mut units, &old);
            }
        }
        let types: Vec<vk::MemoryPropertyFlags> = c.mem_props.memory_types[..c.mem_props.memory_type_count as usize].iter().map(|t| t.property_flags).collect();
        let memory_type = w::with_image_evaluation(&self.contents.ledger.diagnostics, MEMORY_TYPE_ROW,
            MEMORY_TYPE_ROW.prerequisite, |evaluation| pool::take_memory_type(evaluation, mem.memory_type_bits, &types),
            || pool::pick_memory_type(mem.memory_type_bits, &types));
        let Some(memory_type) = memory_type else { return fail(self, name::PRT_PAGE_POOL_FULL) };
        // Every bind is sized from the image's own levels: `max(1, extent >> level)` of the create info (piece fixm5bind rule 2), not the guest layout's;
        // a guest unit outside them is `prt_bind_granularity` (`ImageGeom::shape`). The image's facts are what each bind is checked against (`bindcheck`).
        let (compressed, block_mode) = (is_compressed(p.format), units::block_mode(layout, &fs));
        let extent = [sci.extent.width, sci.extent.height, sci.extent.depth];
        let geom = bindcheck::levels_of_image(extent, sci.mip_levels, compressed);
        let flags = if made_mutable { sci.flags | vk::ImageCreateFlags::MUTABLE_FORMAT } else { sci.flags };
        let vk_facts = bindcheck::VkFacts { extent, flags: flags.as_raw(), size: mem.size, memory_type_bits: mem.memory_type_bits, address_space: c.limits.sparse_address_space_size, aliased: false };
        let extra = units::Aspects {
            stencil: match (&stencil_in, &asp.stencil) {
                (Some(si), Some(se)) => Some(units::PlaneGeom { aspect: se.aspect.as_raw(), fs: se.fs, levels: bindcheck::levels_of_image(extent, sci.mip_levels, false), block_mode: units::block_mode(si.layout, &se.fs) }),
                _ => None,
            },
            meta: asp.meta,
        };
        let place = |part| units::place_of_in(part, &fs, &geom, mem.alignment, compressed, block_mode, &extra);
        let parts = make::initial_parts(&units, &place);
        let id = self.sparse.next_id();
        {
            let mut h = host.lock();
            h.register(id, image, ImageGeom { levels: geom.clone(), mip_levels: sci.mip_levels, array_layers: sci.array_layers, aspect: asp.primary.aspect.as_raw(), fs, block_bytes: mem.alignment, memory_type, compressed, block_mode, extra: extra.clone(), vk: vk_facts });
            let mut observed = None;
            if D::WHAT_IF {
                self.contents.ledger.diagnostics.what_if(|v| {
                    if let Some(mut evaluation) = v.image_evaluation(SPARSE_BIND_ROW, SPARSE_BIND_ROW.prerequisite) {
                        observed = Some(take_initial_sparse_bind(&mut evaluation, &mut *h, id, image, &parts));
                    }
                });
            }
            let bound = observed.unwrap_or_else(|| take_initial_sparse_bind(&mut Evaluation::<Off>::off(), &mut *h, id, image, &parts));
            if let Err(n) = bound {
                drop(h);
                return fail(self, n);
            }
        }
        let mask = LevelMask::of_planes(&units, p.layers, p.levels, &fs, &extra);
        debug_assert!(units.iter().any(|u| u.1 == Residency::Resident) || parts.is_empty());
        let guest = match stencil {
            StencilPlane::Known(layout, base) if asp.has_stencil() => {
                Some(StencilGuest { layout, base, split: asp.stencil.as_ref().map(|s| s.fs) })
            }
            _ => None,
        };
        self.contents.ledger.diagnostics.what_if(|v| {
            let primary = ImageUnits { layout: layout.clone(), base: p.base, layers: p.layers, levels: p.levels, fs };
            let geometry = ImagePlanes { primary, stencil: guest.clone(), meta: asp.meta };
            v.replay_planes.register_units(p.base, units.iter().filter_map(|&(part, _)| units::replay_unit_ranges(&geometry, part)));
        });
        // The change feed follows the image: the game's map and unmap calls become its binds (`feed`).
        if let Some(lane) = &self.sparse.lane {
            let primary = ImageUnits { layout: layout.clone(), base: p.base, layers: p.layers, levels: p.levels, fs };
            let mut planes = vec![(p.base, p.base + whole.len)];
            if let (Some(_), Some(w)) = (&guest, stencil_whole) {
                planes.push((w.base, w.base + w.len));
            }
            let htile_range = p.depth_layout.and_then(|p| p.htile_range()).map(|r| (r.base, r.base + r.len));
            planes.extend(htile_range);
            let map = Box::new(ImagePlanes { primary, stencil: guest.clone(), meta: asp.meta });
            lane.with(|feed, _| {
                feed.register_planes(id, image, &planes, map, units.clone(), generation);
                if let Some(layers) = tail_layers {
                    feed.register_tail_layers(p.base, id, layers);
                }
                if D::WHAT_IF {
                    let mut observed = false;
                    self.contents.ledger.diagnostics.what_if(|v| {
                        if let Some(mut evaluation) = v.image_evaluation(SPARSE_DEPTH_FEED_ROW, SPARSE_DEPTH_FEED_ROW.prerequisite) {
                            register_sparse_depth(&mut evaluation, copy_aspect, p.depth_layout.is_some(), feed, log,
                                p.base, id, generation, htile_range);
                            observed = true;
                        }
                    });
                    if observed { return; }
                }
                register_sparse_depth(&mut Evaluation::<Off>::off(), copy_aspect, p.depth_layout.is_some(), feed, log,
                    p.base, id, generation, htile_range);
            });
        }
        self.sparse.insert(id, SparseRecord { image, fs, block_bytes: mem.alignment, memory_type_bits: mem.memory_type_bits, levels: p.levels, layers: p.layers, compressed, block_mode, geom, extra, stencil: guest.map(Box::new), units, mask: mask.clone(), view: p.view });
        let sampled_pair = sampled_pair.filter(|_| made_mutable);
        rdna::decide!(P, evaluation, "draw.target.create_attempt.sparse_allocated", Made::Sparse(SparseMade { image, id, mask, sampled_pair }))
    }

    #[inline(always)]
    pub(in crate::gpu::native_frame::images) fn admit_sparse_target<P: EvaluationPolicy>(
        &mut self, evaluation: &mut Evaluation<'_, P>,
        io: &mut Io<'_>, p: &Plan, ci: &vk::ImageCreateInfo<'_>, aspect: vk::ImageAspectFlags,
    ) -> Made {
        let sparse = self.sparse_try(evaluation, io, p, ci, aspect);
        rdna::consume_decision!(P, evaluation, "draw.target.create_attempt.sparse_consume", sparse)
    }

    #[inline(always)]
    fn replay_map_fallback(
        &mut self, arena: &dyn Arena, whole: GuestRange, depth: bool, stencil: Option<GuestRange>,
        metadata_range: impl Fn() -> Option<GuestRange>,
    ) -> Option<Made> {
        if !D::SAVED_REPLAY {
            return None;
        }
        use crate::gpu::native_frame::issue::allwhy::what_if::wifimg::with_image_evaluation;
        let order = with_image_evaluation(&self.contents.ledger.diagnostics, REPLAY_MAP_ORDER_ROW,
            REPLAY_MAP_ORDER_ROW.prerequisite,
            |evaluation| take_replay_map_order(evaluation, arena, whole, depth, stencil, &metadata_range),
            || take_replay_map_order(&mut Evaluation::<Off>::off(), arena, whole, depth, stencil, &metadata_range));
        order.err().map(|why| self.sparse_dense(why))
    }

    /// The game's T# history shows a 2D view of the volume at `base` (a sampled or storage 2D view of a volume refused
    /// `image_view_2d_of_3d_image_not_compatible`, `createinfo::view2d_refusal`): the next image made at `base` takes the dense route whatever its residency
    /// (`volume_view2d_dense`). Cost: one set insert per refused view, never per frame; the set holds at most `make::VIEWED_2D_CAP` bases.
    pub(in crate::gpu::native_frame::images) fn sparse_note_volume_view_2d(&mut self, base: u64) {
        self.sparse.note_volume_viewed_2d(base);
    }

    /// The named dense route of an image with non-resident bytes: counted once for the image.
    fn sparse_dense(&mut self, why: &'static str) -> Made {
        self.sparse.note(why);
        Made::Dense(why)
    }

    /// A sparse image the build made and then could not fill: its binds are unbound and its pages go back to the pool; the image is destroyed at once when it
    /// holds nothing, else once the bind timeline has passed its unbinds (a bind that names a destroyed image is invalid), `sparse_reap_discards`.
    pub(in crate::gpu::native_frame::images) fn sparse_discard(&mut self, m: &SparseMade) {
        self.sparse_forget_follow(m.id);
        self.sparse.take(m.id);
        let v = match self.sparse.host.clone() {
            Some(host) => host.lock().release(m.id, m.image).unwrap_or(0),
            None => 0,
        };
        if v == 0 {
            // (A store that made no device object holds a made-up handle: nothing to destroy.)
            if let Some(c) = self.owned_device() {
                unsafe { crate::gpu::native_frame::bindless::destroy_owned_image(&c.device, m.image) };
            }
        } else {
            self.sparse.discarded.push((m.image, v));
        }
    }

    /// Destroys the discarded images whose unbinds the bind timeline has passed. Cost: nothing when none waits.
    pub(in crate::gpu::native_frame::images) fn sparse_reap_discards(&mut self) {
        if self.sparse.discarded.is_empty() {
            return;
        }
        let done = self.sparse.host.as_ref().map_or(u64::MAX, |h| h.lock().bind_done());
        let device = self.owned_device();
        self.sparse.discarded.retain(|&(image, v)| {
            if v > done {
                return true;
            }
            if let Some(c) = device {
                unsafe { crate::gpu::native_frame::bindless::destroy_owned_image(&c.device, image) };
            }
            false
        });
    }

    /// The feed stops following sparse image `id`.
    fn sparse_forget_follow(&self, id: SparseId) {
        if let Some(lane) = &self.sparse.lane {
            lane.with(|feed, _| feed.unregister(id));
        }
    }

    /// The images the store buries are no longer followed by the change feed (a sparse image's units, a dense image's layers). Cost: nothing for a plain image.
    pub(in crate::gpu::native_frame::images) fn sparse_unfollow(&self, e: &super::super::Entry) {
        if let Some(id) = e.sparse {
            self.sparse_forget_follow(id);
        }
        if let (Some(d), Some(lane)) = (&e.dense, &self.sparse.lane) {
            let base = d.base;
            lane.with(|feed, _| feed.unregister_dense(base));
        }
    }

    /// An image the store retires for good (the reaper's batch): its resident units are unbound and their pages go back to the pool once the unbind has
    /// passed, and the image waits for that value before it is destroyed (`hand_off`). Called when no submission can use the image any more (the retire gate
    /// has passed); a plain image does nothing (one `Option` test). Cost: one bind change set for a sparse image.
    pub(in crate::gpu::native_frame::images) fn sparse_release_of(&mut self, image: vk::Image, sparse: Option<SparseId>) {
        let Some(id) = sparse else { return };
        self.sparse.take(id);
        if let Some(host) = self.sparse.host.clone() {
            match host.lock().release(id, image) {
                Ok(0) => {}
                Ok(v) => {
                    self.sparse.retiring.insert(image, v);
                }
                Err(n) => crate::warn!("native images: sparse release of an image: {n}"),
            }
        }
    }

    /// The units of the sparse image `id`, for a larger or reshaped image made over it to carry (`make::carry_units`): the state its binds are in.
    pub(in crate::gpu::native_frame::images) fn sparse_units_of(&self, id: Option<SparseId>) -> Option<Vec<(Part, Residency)>> {
        self.sparse.record(id?).map(|r| r.units.clone())
    }

    /// Whether a retired image still waits for its unbind (the bind timeline has not passed the value its unbinds were queued at): it is not destroyed yet.
    pub(in crate::gpu::native_frame::images) fn sparse_unbind_pending(&mut self, image: vk::Image) -> bool {
        let Some(&v) = self.sparse.retiring.get(&image) else { return false };
        let done = self.sparse.host.as_ref().map_or(u64::MAX, |h| h.lock().bind_done());
        if done >= v {
            self.sparse.retiring.remove(&image);
            return false;
        }
        true
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    #[test]
    fn live_read_only_array_uses_dense_when_layers_can_outgrow_a_shared_tail() {
        let base = 0x20_0000;
        let desc = SurfaceDesc { sw_mode: 9, format: 174, width: 128, height: 128,
            levels: 8, slices: 8, linear_pitch: None };
        let layout = NativeLayout::for_game(&desc).unwrap();
        let ask = Ask { format: vk::Format::BC3_UNORM_BLOCK, usage: vk::ImageUsageFlags::SAMPLED,
            flags: make::sparse_flags(vk::ImageCreateFlags::empty()), volume: false,
            samples: vk::SampleCountFlags::TYPE_1, width: 128, height: 128, depth: 1, layers: 8, levels: 8 };
        let fs = FormatSparse { granularity: [256, 256, 1], flags: vk::SparseImageFormatFlags::SINGLE_MIPTAIL,
            first_tail_lod: 0, tail_size: 0x1_0000, tail_offset: 0, tail_stride: 0 };
        let slice = layout.slice_size;
        let later_spans = [(base + 4 * slice, base + 8 * slice)];
        let initial = units::units_of(&layout, base, ask.layers, ask.levels, &[], &fs).unwrap();
        assert_eq!(initial, [(Part::Tail(super::super::Tail { layer: 0 }), Residency::Resident)]);
        assert_eq!(units::units_of(&layout, base, ask.layers, ask.levels, &later_spans, &fs),
            Err(name::PRT_SPARSE_SINGLE_MIPTAIL));
        assert!(live_array_tail_requires_dense(&ask, &fs, base, slice));

        let per_layer = FormatSparse { flags: vk::SparseImageFormatFlags::empty(), tail_stride: 0x1_0000, ..fs };
        assert!(units::units_of(&layout, base, ask.layers, ask.levels, &later_spans, &per_layer).is_ok());
        assert!(!live_array_tail_requires_dense(&ask, &per_layer, base, slice));
        assert!(!live_array_tail_requires_dense(&Ask { layers: 1, ..ask }, &fs, base, slice));
        assert!(!live_array_tail_requires_dense(&Ask { usage: ask.usage | vk::ImageUsageFlags::STORAGE, ..ask }, &fs, base, slice));
        assert!(!live_array_tail_requires_dense(&ask, &FormatSparse { first_tail_lod: 1, ..fs }, base, slice));
        assert!(!live_array_tail_requires_dense(&ask, &FormatSparse { tail_size: 0, ..fs }, base, slice));
        assert!(!live_array_tail_requires_dense(&ask, &fs, base + 1, slice));
    }

    #[test]
    fn live_read_only_array_follows_its_layers_through_a_shared_tail() {
        let base = 0x20_0000;
        let desc = SurfaceDesc { sw_mode: 9, format: 174, width: 128, height: 128,
            levels: 8, slices: 8, linear_pitch: None };
        let layout = NativeLayout::for_game(&desc).unwrap();
        let ask = Ask { format: vk::Format::BC3_UNORM_BLOCK, usage: vk::ImageUsageFlags::SAMPLED,
            flags: make::sparse_flags(vk::ImageCreateFlags::empty()), volume: false,
            samples: vk::SampleCountFlags::TYPE_1, width: 128, height: 128, depth: 1, layers: 8, levels: 8 };
        let fs = FormatSparse { granularity: [256, 256, 1], flags: vk::SparseImageFormatFlags::SINGLE_MIPTAIL,
            first_tail_lod: 0, tail_size: 0x1_0000, tail_offset: 0, tail_stride: 0 };
        let slice = layout.slice_size;
        let later_spans = [(base + 4 * slice, base + 8 * slice)];
        let initial = units::units_of(&layout, base, ask.layers, ask.levels, &[], &fs).unwrap();
        assert_eq!(initial, [(Part::Tail(super::super::Tail { layer: 0 }), Residency::Resident)]);
        // The upload feed must be present before the shared region can follow different mappings.
        let layers = units::shared_tail_layers(&layout, base, ask.layers, ask.levels, &later_spans, &fs).unwrap();
        assert!(units::shared_tail_differs(&layers));
        let color = vk::ImageAspectFlags::COLOR;
        assert!(shared_tail_follows_layers(&ask, color, 0, true, &fs));
        // The cases that are not followed keep the named route for layers that differ.
        let per_layer = FormatSparse { flags: vk::SparseImageFormatFlags::empty(), tail_stride: 0x1_0000, ..fs };
        assert!(units::units_of(&layout, base, ask.layers, ask.levels, &later_spans, &per_layer).is_ok());
        assert!(!shared_tail_follows_layers(&ask, color, 0, true, &per_layer));
        assert!(!shared_tail_follows_layers(&Ask { layers: 1, ..ask }, color, 0, true, &fs));
        assert!(!shared_tail_follows_layers(&Ask { usage: ask.usage | vk::ImageUsageFlags::STORAGE, ..ask }, color, 0, true, &fs));
        assert!(!shared_tail_follows_layers(&Ask { usage: ask.usage | vk::ImageUsageFlags::COLOR_ATTACHMENT, ..ask }, color, 0, true, &fs));
        assert!(!shared_tail_follows_layers(&Ask { samples: vk::SampleCountFlags::TYPE_4, ..ask }, color, 0, true, &fs));
        assert!(!shared_tail_follows_layers(&Ask { volume: true, ..ask }, color, 0, true, &fs));
        assert!(!shared_tail_follows_layers(&ask, vk::ImageAspectFlags::DEPTH, 0, true, &fs));
        assert!(!shared_tail_follows_layers(&ask, color, 2, true, &fs), "layers carried from an older image");
        assert!(!shared_tail_follows_layers(&ask, color, 0, false, &fs));
        assert!(!shared_tail_follows_layers(&ask, color, 0, true, &FormatSparse { tail_size: 0, ..fs }));
        assert!(!shared_tail_follows_layers(&ask, color, 0, true, &FormatSparse { first_tail_lod: 1, ..fs }));
    }

    #[test]
    fn tracked_shared_tails_take_the_generic_result_first_and_lift_only_its_one_refusal() {
        let base = 0x20_0000;
        let desc = SurfaceDesc { sw_mode: 9, format: 174, width: 128, height: 128,
            levels: 8, slices: 8, linear_pitch: None };
        let layout = NativeLayout::for_game(&desc).unwrap();
        let fs = FormatSparse { granularity: [256, 256, 1], flags: vk::SparseImageFormatFlags::SINGLE_MIPTAIL,
            first_tail_lod: 0, tail_size: 0x1_0000, tail_offset: 0, tail_stride: 0 };
        let slice = layout.slice_size;
        let region = |state| vec![(Part::Tail(super::super::Tail { layer: 0 }), state)];
        let generic = |spans: &[(u64, u64)]| units::units_of_planes(&layout, base, 8, 8, spans, &fs, None, None);
        let later = [(base + 4 * slice, base + 8 * slice)];
        let states = units::shared_tail_layers(&layout, base, 8, 8, &later, &fs).unwrap();
        // Positive: layers that differ were refused by the generic route and are followed.
        assert_eq!(generic(&later), Err(name::PRT_SPARSE_SINGLE_MIPTAIL));
        assert_eq!(tracked_units(generic(&later), Some(&states), true, false, None, 8), Ok(region(Residency::Resident)));
        // Positive: layers that agree and are followed form the generic units.
        let agree = units::shared_tail_layers(&layout, base, 8, 8, &[], &fs).unwrap();
        assert_eq!(tracked_units(generic(&[]), Some(&agree), true, false, None, 8), generic(&[]));
        // Negative: an image that needs the follow and has none is dense even when it starts fully mapped; the refusal is the generic one when layers differ.
        assert_eq!(tracked_units(generic(&[]), None, true, false, None, 8), Err(name::PRT_SPARSE_SINGLE_MIPTAIL));
        assert_eq!(tracked_units(generic(&later), None, true, false, None, 8), Err(name::PRT_SPARSE_SINGLE_MIPTAIL));
        // An image that needs no follow keeps the generic result whole: units when they form, the generic refusal when they do not.
        assert_eq!(tracked_units(generic(&[]), None, false, false, None, 8), generic(&[]));
        assert_eq!(tracked_units(generic(&later), None, false, false, None, 8), generic(&later));
        // Negative: a stencil plane, or a metadata aspect with parts, is more than the singleton the feed follows.
        assert_eq!(tracked_units(generic(&later), Some(&states), true, true, None, 8), Err(name::PRT_SPARSE_SINGLE_MIPTAIL));
        let meta = FormatSparse { tail_offset: 0x80_0000, tail_size: 0x4_0000, ..fs };
        assert_eq!(tracked_units(generic(&later), Some(&states), true, false, Some(&meta), 8), Err(name::PRT_SPARSE_SINGLE_MIPTAIL));
        // A refusal other than the one the follow answers is never admitted.
        let part = [(base + 2 * slice + 0x100, base + 3 * slice)];
        assert_eq!(tracked_units(generic(&part), Some(&states), true, false, None, 8), Err(name::PRT_BIND_GRANULARITY));
    }

    const DS: vk::ImageAspectFlags = vk::ImageAspectFlags::from_raw(vk::ImageAspectFlags::DEPTH.as_raw() | vk::ImageAspectFlags::STENCIL.as_raw());

    pub(in crate::gpu::native_frame) fn wifimg_fence_sparse_creation_witnesses(witnesses: &mut wf::Witnesses) {
        use super::super::offer::{FormatEntry, SparseFamily, SparseReport, offer_of};
        use crate::gpu::native_frame::issue::allwhy::what_if::wifimg::Visits;
        let aspect_modes = [vec![DS], vec![vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL]];
        let known = stencil_plane_of(Some((0x20_0000, 24)), 256, 256, 1, 4, 1, DS);
        for aspects in aspect_modes {
            let props: Vec<_> = aspects.iter().map(|&aspect| FormatEntry {
                aspect, granularity: [256, 128, 1], flags: vk::SparseImageFormatFlags::empty(),
            }).collect();
            for widths in [256, 255] {
                let requirements: Vec<_> = aspects.iter().map(|&aspect| vk::SparseImageMemoryRequirements::default()
                    .format_properties(vk::SparseImageFormatProperties::default().aspect_mask(aspect)
                        .image_granularity(vk::Extent3D { width: widths, height: 128, depth: 1 }))
                    .image_mip_tail_first_lod(1)).collect();
                for (plane, have_guest) in [(&known, true), (&StencilPlane::Unknown, false)] {
                    let result = make::pick_aspects(&requirements, DS, &props).and_then(|report| {
                        stencil_input(plane, &report).map(|input| assert!(input.is_some()))
                    });
                    assert_eq!(result.is_ok(), have_guest && widths == 256);
                    let mut visits = Visits::default();
                    observe_stencil_requirements(&mut visits, DS, plane, 0x10_0000, Some(result));
                    witnesses.record(wf::STENCIL_GEOMETRY, &visits);
                }
            }
        }

        let ask = Ask { format: vk::Format::R8G8B8A8_UNORM, usage: vk::ImageUsageFlags::SAMPLED,
            flags: make::sparse_flags(vk::ImageCreateFlags::empty()), volume: false,
            samples: vk::SampleCountFlags::TYPE_1, width: 256, height: 128, depth: 1, layers: 1, levels: 1 };
        for available in [false, true] {
            let offer = offer_of(&SparseReport { binding: true, image2d: available, strict: true,
                families: vec![SparseFamily { flags: vk::QueueFlags::SPARSE_BINDING, count: 1 }], ..Default::default() });
            let denied = make::verdict(true, false, false, &offer, &ask, &mut make::fakes::FakeProbe::yes());
            assert_eq!(denied, make::Verdict::Dense(name::PRT_SPARSE_UNSUPPORTED));
            let mut probe = make::fakes::FakeProbe::yes();
            let shadow = shadow_host_route(&offer, &ask, false, &mut probe);
            let actual = make::verdict(true, true, false, &offer, &ask, &mut probe);
            assert_eq!(shadow.is_ok(), available);
            assert_eq!(shadow.is_ok(), actual == make::Verdict::Sparse);
            let mut visits = Visits::default();
            observe_sparse_host(&mut visits, 0, false, denied, |_| shadow_host_route(&offer, &ask, false, &mut probe));
            assert_eq!(visits.fence_outcomes(wf::SPARSE_HOST), [wf::assumed(available, "sparse_binder_attached")]);
            witnesses.record(wf::SPARSE_HOST, &visits);
        }

        let unit = |layer| Part::Unit(super::super::Unit { layer, level: 0, block: None, slab: 0 });
        for layer in [0, 257] {
            let mut proposed = [(unit(0), Residency::Resident), (unit(5), Residency::Resident)];
            let old = [(unit(layer), Residency::NonResident)];
            let mut visits = Visits::default();
            observe_carry_overlap(&mut visits, 0, &proposed, Some(&old));
            let matches = carry_overlap(&proposed, &old);
            make::carry_units(&mut proposed, &old);
            assert_eq!(matches != 0, proposed[0].1 == Residency::NonResident);
            assert_eq!(proposed[1].1, Residency::Resident);
            witnesses.record(wf::CARRY_UNITS, &visits);
        }
        let desc = SurfaceDesc { sw_mode: 24, format: 56, width: 256, height: 128, levels: 1, slices: 2, linear_pitch: None };
        let native = NativeLayout::for_game(&desc).unwrap();
        let base = 0x20_0000;
        let depth = super::super::super::depth_layout::PlaneLayout::from_native(base, desc, &native, 1);
        let proof = super::super::super::DepthLayout { depth: Some(depth), stencil: None, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact };
        let mut visits = Visits::default();
        for layers in [2, 3] {
            let result = take_depth_registration(&mut Evaluation::<Off>::off(), Some(proof), DsPlane::Depth, &native, base, 1, layers, &StencilPlane::Absent);
            assert_eq!(result, depth.check_map_layout(DsPlane::Depth, base, &native, 1, layers));
            assert_eq!(result.is_ok(), layers == 2);
            observe_depth_registration(&mut visits, result, base, 0, false);
        }
        witnesses.record(wf::DEPTH_FEED, &visits);
    }

    /// The stencil plane of a depth and stencil image is the one the target names, one level of one byte a texel; any image without the pair, or without a
    /// plane the engine can lay out, has none (named by the caller as `prt_sparse_format_unsupported` for the pair, nothing for the rest).
    #[test]
    fn the_stencil_plane_of_a_depth_and_stencil_image_is_the_one_the_target_names() {
        let plane = Some((0x20_0000_0000u64, 24u32));
        match stencil_plane_of(plane, 256, 256, 1, 4, 1, DS) {
            StencilPlane::Known(l, base) => assert_eq!((base, l.slice_size, l.elem_log2), (0x20_0000_0000, 0x1_0000, 0), "256 x 256 bytes a slice, one byte a texel"),
            _ => panic!("a stencil plane of mode 24 is laid out"),
        }
        // Colour, depth-only and stencil-only images have nothing beside their own layout, whatever the target names.
        for a in [vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL] {
            assert!(matches!(stencil_plane_of(plane, 256, 256, 1, 4, 1, a), StencilPlane::Absent), "{a:?}");
        }
        // A depth and stencil image with no plane named, a chain of levels, or a layout the engine refuses: unknown bytes.
        assert!(matches!(stencil_plane_of(None, 256, 256, 1, 4, 1, DS), StencilPlane::Unknown));
        assert!(matches!(stencil_plane_of(plane, 256, 256, 3, 4, 1, DS), StencilPlane::Unknown), "the guest's stencil plane is one level");
        assert!(matches!(stencil_plane_of(Some((0x20_0000_0000, 31)), 256, 256, 1, 4, 1, DS), StencilPlane::Unknown), "a mode with no layout");
    }
}

/// Unit SX: a PRT volume the game views as 2D is made dense where the device offers a 2D view of a volume, on made-up device reports.
#[cfg(test)]
mod n20sx_tests {
    use super::*;
    use crate::gpu::native_frame::images::view_offer_of;

    /// Every device report of the two features, every shape: only a volume on a device that offers a 2D view of a volume changes, and then only where
    /// the game viewed it as 2D or holds every byte of it.
    #[test]
    fn a_volume_is_dense_only_where_the_device_offers_its_2d_view_and_the_bytes_are_backed_or_viewed() {
        for cube_array in [false, true] {
            for (sampled, storage) in [(false, false), (true, false), (false, true), (true, true)] {
                let offer = view_offer_of(cube_array, sampled, storage);
                let offered = sampled || storage;
                for volume in [false, true] {
                    for has_spans in [false, true] {
                        for viewed in [false, true] {
                            let dense = volume_view2d_dense(volume, &offer, has_spans, viewed);
                            let expected = volume && offered && (viewed || !has_spans);
                            assert_eq!(dense, expected,
                                "cube_array {cube_array} sampled {sampled} storage {storage} volume {volume} spans {has_spans} viewed {viewed}");
                        }
                    }
                }
            }
        }
    }

    /// The must-change-nothing cases, by name: a 2D image, a volume on a device with neither feature, and a volume with unbound blocks and no 2D view seen
    /// all stay sparse; the volume the game viewed as 2D, and a fully backed one, go dense where the device offers it.
    #[test]
    fn the_cases_that_stay_sparse_and_the_cases_that_go_dense() {
        let none = view_offer_of(true, false, false);
        let both = view_offer_of(true, true, true);
        assert!(!volume_view2d_dense(false, &both, false, true), "a 2D image is never a volume");
        assert!(!volume_view2d_dense(true, &none, false, true), "no 2D view of a volume offered: no image has the flag, nothing to gain");
        assert!(!volume_view2d_dense(true, &both, true, false), "blocks the game left unbound and no 2D view seen: sparse");
        assert!(volume_view2d_dense(true, &both, false, false), "every byte backed: dense before any use is known");
        assert!(volume_view2d_dense(true, &both, true, true), "a 2D view seen: dense whatever the residency");
        assert!(volume_view2d_dense(true, &view_offer_of(false, true, false), false, false), "the sampled feature alone");
        assert!(volume_view2d_dense(true, &view_offer_of(false, false, true), false, false), "the storage feature alone");
    }

    /// The name is route C's: the dense route with the zero bytes, by `route_of`; it is no device fallback (`FALLBACKS` is unchanged), and every other
    /// answer of `route_of` is as before.
    #[test]
    fn the_volume_name_is_a_dense_route_and_no_fallback_and_route_of_is_otherwise_as_before() {
        use super::super::dense::{FALLBACKS, Route, route_of};
        assert_eq!(route_of(Some(PRT_VOLUME_VIEW2D_DENSE)), Route::Dense(PRT_VOLUME_VIEW2D_DENSE));
        assert!(!FALLBACKS.contains(&PRT_VOLUME_VIEW2D_DENSE));
        assert_eq!(FALLBACKS.len(), 13);
        for name in FALLBACKS {
            assert_eq!(route_of(Some(name)), Route::Dense(name));
        }
        for other in [None, Some(name::PRT_VOLUME_TARGET_DENSE), Some(name::PRT_LAYOUT_UNAVAILABLE), Some("")] {
            assert_eq!(route_of(other), Route::Normal);
        }
    }

    /// The T# history of 2D views of volumes: noted by base, read by base, bounded, and empty in a cold store.
    #[test]
    fn the_volumes_viewed_as_2d_are_kept_by_base_and_bounded() {
        let mut state = make::State::default();
        state.assert_cold();
        assert!(!state.volume_viewed_2d(0x10_0000));
        state.note_volume_viewed_2d(0x10_0000);
        state.note_volume_viewed_2d(0x10_0000);
        assert!(state.volume_viewed_2d(0x10_0000));
        assert!(!state.volume_viewed_2d(0x20_0000));
        for base in 0..make::VIEWED_2D_CAP as u64 + 8 {
            state.note_volume_viewed_2d(0x4000_0000 + base);
        }
        let kept = (0..make::VIEWED_2D_CAP as u64 + 8).filter(|&base| state.volume_viewed_2d(0x4000_0000 + base)).count();
        assert_eq!(kept + 1, make::VIEWED_2D_CAP, "the cap holds, the first base counted");
        assert!(state.volume_viewed_2d(0x10_0000), "a base kept stays kept");
    }
}
