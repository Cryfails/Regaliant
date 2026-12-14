//! A dispatch that stores a whole level of a storage image and reads none of it owes that level no bytes of the arena (rule P1, `images/refill_overwrite.rs`).
//!
//! The dispatch lane calls [`arm`] before it binds a storage image and [`done`] after the dispatch is recorded. Both ask only for the stores the program's
//! own code makes (`storeproof.rs`: `image_store`s whose coordinates are the thread's own grid position, bounded by what the program names and the launch
//! gives) over a direct launch of whole groups from the origin; an indirect launch, a start offset, a store the proof has no rule for or a launch that
//! rounds a group up proves nothing and the bind is as it was. A resource the code also loads from or updates by an image atomic (`Resource::read`,
//! `Resource::atomic`) reads the bytes the dispatch would skip, so it is left alone (AMD RDNA2 ISA, MIMG: `image_atomic_*` returns or combines with the
//! old texel; `image_load` reads it).
//!
//! Cost per dispatch: nothing for a resource that is not a stored-only storage image; for one, one call of the store (an emptiness test while no cell of
//! any surface is owed; else the T# decode and one record lookup, and `dispatch_rects` only when a cell of the view is owed).

use super::*;
use crate::gpu::native_frame::images::CoverRect;
use crate::gpu::native_frame::issue::seam::ImageStore;
use crate::gpu::native_frame::storeproof::{self, StoreShape};
use rdna::analysis::{ResKind, Resource};

/// The launch the store proof is asked about.
pub(in crate::gpu::native_frame) struct Launch<'a> {
    /// The dispatch's user data (`COMPUTE_USER_DATA_n`, the first `USER_SGPR` dwords).
    pub user: &'a [u32],
    pub groups: [u32; 3],
    pub local: [u32; 3],
    /// Direct launch of whole groups from the origin (`dispatch_rects`' own condition).
    pub whole_groups: bool,
}

#[inline]
pub(in crate::gpu::native_frame) fn whole_groups(start: [u32; 3], indirect: bool, whole_threads: bool) -> bool {
    start == [0; 3] && !indirect && whole_threads
}

/// Store coverage is independent of the shader's reads. The caller pins
/// all actual inputs separately, including loads of a read/write binding.
/// The native store writes a full texel, including masked components.
pub(super) fn history_rects(
    analysed: &Analysed, res: usize, texture: &Tsharp, layers: (u32, u32),
    launch: &Launch<'_>, wave64: bool,
) -> Vec<(u32, u32, CoverRect)> {
    if !launch.whole_groups || texture.ty == 10 {
        return Vec::new();
    }
    if !rdna::format::gfx10(texture.format).is_some_and(|f| !f.block && f.components() != 0) {
        return Vec::new();
    }
    let mut rects = analysed.stores[res].as_ref().map_or_else(|_| Vec::new(), |shapes| {
        storeproof::dispatch_rects(shapes, launch.user, launch.groups, launch.local, true, layers)
    });
    if texture.ty == 9 && layers.1 == 1 {
        rects.extend(analysed.group_stores.iter().filter_map(|&(index, shape)| {
            (index == res).then(|| shape.rect(launch.groups, launch.local, wave64, true))
                .flatten().map(|rect| (layers.0, 0, rect))
        }));
    }
    rects
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum CellStores {
    Whole,
    Partial { overwrite: Option<CoverRect>, prior: Vec<CoverRect> },
}

/// Disjoint launch proofs may complete a cell. For a partial result the
/// current declaration format can express one rectangular overwrite.
/// Preserve the rest against resource history, including any old holes.
pub(super) fn cell_stores(
    size: (u32, u32), rects: impl Iterator<Item = CoverRect>, whole: bool,
) -> CellStores {
    let (width, height) = size;
    if whole { return CellStores::Whole; }
    let mut clips = Vec::new();
    for (x, y, r, b) in rects {
        let (r, b) = (r.min(width), b.min(height));
        if x < r && y < b {
            if (x, y, r, b) == (0, 0, width, height) { return CellStores::Whole; }
            clips.push((x, y, r, b));
        }
    }
    if clips.len() > 1 {
        let bounds = clips.iter().copied().reduce(|(x, y, r, b), (a, c, d, e)|
            (x.min(a), y.min(c), r.max(d), b.max(e))).unwrap();
        let (x, y, r, b) = bounds;
        if storeproof::rects_cover(
            clips.iter().map(|&(l, t, r, b)| (l - x, t - y, r - x, b - y)), r - x, b - y,
        ) {
            if bounds == (0, 0, width, height) { return CellStores::Whole; }
            clips.clear();
            clips.push(bounds);
        }
    }
    let overwrite = clips.into_iter().max_by_key(|&(x, y, r, b)| u64::from(r - x) * u64::from(b - y));
    let prior = match overwrite {
        Some((x, y, r, b)) => [(0, 0, width, y), (0, b, width, height),
            (0, y, x, b), (r, y, width, b)].into_iter().filter(|&(x, y, r, b)| x < r && y < b).collect(),
        None => Vec::new(),
    };
    CellStores::Partial { overwrite, prior }
}

#[test]
fn n16e_indirect_store_union_keeps_seams_and_clips_the_view() {
    let size = (8, 4);
    let first = [(0, 0, 8, 2)];
    let second = [(0, 2, 12, 4)];
    assert_eq!(cell_stores(size, first.into_iter().chain(second), false), CellStores::Whole);
    assert_eq!(
        cell_stores(size, first.into_iter().chain([(0, 3, 8, 4)]), false),
        CellStores::Partial { overwrite: Some(first[0]), prior: vec![(0, 2, 8, 4)] },
    );
    assert_eq!(
        cell_stores(size, [(1, 1, 5, 3)].into_iter(), false),
        CellStores::Partial {
            overwrite: Some((1, 1, 5, 3)), prior: vec![(0, 0, 8, 1), (0, 3, 8, 4), (0, 1, 1, 3), (5, 1, 8, 3)],
        },
    );
    assert_eq!(cell_stores(size, [(8, 0, 12, 4)].into_iter(), false),
        CellStores::Partial { overwrite: None, prior: vec![] });
}

/// A Vulkan 3D mip is one cell. Send one rectangle per proved Z slice
/// so refill can check coverage against the image selected by the bind.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame) struct VolumeCell {
    extent: vk::Extent3D,
    base: u64,
}

impl VolumeCell {
    pub(in crate::gpu::native_frame) fn prove(
        proof: &storeproof::BoundedVolume, res: &Resource, resource: usize,
        words: &[u32; 8], l: &Launch<'_>, block: &[u32],
    ) -> Option<Self> {
        let t = Tsharp::decode(words);
        if proof.resource != resource || !write_only_image(res) || !l.whole_groups
            || t.ty != 10 || t.base_level != 0 || t.last_level != 0 || t.base_array != 0
            || super::super::images::is_unbound_base(t.base)
            || super::super::images::texture_spec(words).ok()?.format != vk::Format::R32_UINT
            || !proof.covers(block, l.groups, l.local, [t.width, t.height, t.depth])
        {
            return None;
        }
        Some(Self { base: t.base, extent: vk::Extent3D { width: t.width, height: t.height, depth: t.depth } })
    }

    pub(super) fn arm(self, images: &mut dyn ImageStore, words: &[u32; 8]) {
        images.refill_overwrite(words, &|| self.rectangles());
    }

    pub(super) fn matches(self, surface: Surface) -> bool {
        surface.base == self.base && !surface.is_null() && surface.view != vk::ImageView::null()
            && surface.image != vk::Image::null() && surface.extent == self.extent
            && surface.aspect == vk::ImageAspectFlags::COLOR && surface.format == vk::Format::R32_UINT
    }

    pub(super) fn done(self, images: &mut dyn ImageStore) {
        images.refill_overwritten(self.base, 0, &|| self.rectangles());
    }

    pub(in crate::gpu::native_frame) fn rectangles(self) -> Vec<(u32, CoverRect)> {
        let rect = (0, 0, self.extent.width, self.extent.height);
        (0..self.extent.depth).map(|z| (z, rect)).collect()
    }
}

use super::{ShadowCheck, ShadowOutcome, ShadowTrace};

macro_rules! overwrite_decision {
    ($trace:expr, $row:ident, $function:ident($($arg:expr),* $(,)?)) => {{
        let scope = $trace.as_deref_mut().and_then(|trace| trace.overwrite_scope());
        if let Some((at, epoch, scope)) = scope {
            let mut evaluation = scope.compute_evaluation(at, epoch, dispatch_seal::$row);
            dispatch_seal::$function(&mut evaluation, $($arg),*)
        } else {
            dispatch_seal::$function(&mut Evaluation::off(), $($arg),*)
        }
    }};
}

pub(in crate::gpu::native_frame) const REQUEST: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifcomp",
    owner: "compute/overwrite.rs::arm_with/done_with",
    check: "dispatch.overwrite.request",
    part: "0",
    prerequisite: "store notified",
};

fn branch<const WHAT_IF: bool>(
    trace: &mut Option<&mut ShadowTrace<'_, WHAT_IF>>, check: ShadowCheck,
    instance: u64, part: u8, taken: bool, pass: &'static str, fail: &'static str,
) {
    if WHAT_IF && let Some(trace) = trace {
        trace.native(check, instance, part, ShadowOutcome::Selector { taken, route: if taken { pass } else { fail } }, None);
    }
}

/// Run the real store gate; only the replay specialization observes the operands.
fn stores_only<'a, const WHAT_IF: bool>(
    res: &Resource, stores: Option<&'a Result<Vec<StoreShape>, &'static str>>,
    trace: &mut Option<&mut ShadowTrace<'_, WHAT_IF>>, instance: u64, part: u8,
) -> Option<&'a [StoreShape]> {
    // An absent or refused proof never requires the resource flag gate on
    // the ordinary path. The replay path attributes a shape only to a
    // storage-only image and never promotes an ineligible resource.
    let shapes = if WHAT_IF && write_only_image(res) {
        overwrite_decision!(trace, OVERWRITE_SHAPE, overwrite_shapes(stores))
    } else {
        dispatch_seal::overwrite_shapes(&mut Evaluation::off(), stores)
    };
    let shapes = shapes.filter(|_| overwrite_decision!(trace, OVERWRITE_WRITE_ONLY, overwrite_write_only(res)));
    let shapes = overwrite_decision!(trace, OVERWRITE_ELIGIBLE, overwrite_eligibility(shapes));
    if WHAT_IF && let Some(trace) = trace {
        for (field, flag) in [res.kind == ResKind::Image, res.written, !res.read, !res.atomic].into_iter().enumerate() {
            trace.native(ShadowCheck::OverwriteWriteOnly, instance, part * 4 + field as u8,
                ShadowOutcome::Selector { taken: flag, route: "overwrite_resource_flag" }, None);
        }
        let shape = if !write_only_image(res) {
            ShadowOutcome::NotApplicable("resource_not_storage_write_only")
        } else if let Some(stores) = stores {
            ShadowOutcome::Exact(stores.is_ok())
        } else {
            ShadowOutcome::Unresolved("overwrite_store_shape_missing")
        };
        trace.native(ShadowCheck::OverwriteShape, instance, part, shape, stores.and_then(|s| s.as_ref().err().copied()));
    }
    branch(trace, ShadowCheck::OverwriteEligible, instance, part, shapes.is_some(),
        "overwrite_store_shapes_available", "overwrite_no_usable_store_shape");
    shapes
}

#[inline]
fn write_only_image(res: &Resource) -> bool {
    dispatch_seal::overwrite_write_only(&mut Evaluation::off(), res)
}

fn rects_at<const WHAT_IF: bool>(
    shapes: &[StoreShape], l: &Launch<'_>, layers: (u32, u32), rel: u32,
    mut decide: impl FnMut(&'static str, bool), mut trace: Option<&mut ShadowTrace<'_, WHAT_IF>>,
) -> Vec<(u32, CoverRect)> {
    let rectangles = if WHAT_IF {
        storeproof::dispatch_rects_with::<true, _>(shapes, l.user, l.groups, l.local, l.whole_groups, layers, &mut decide)
    } else {
        storeproof::dispatch_rects(shapes, l.user, l.groups, l.local, l.whole_groups, layers)
    };
    rectangles.into_iter().filter_map(|(layer, mip, rect)| {
        if overwrite_decision!(trace, OVERWRITE_RECTANGLES, overwrite_matches_level(mip, rel)) {
            if WHAT_IF { decide("rect_mip_requested_level", true); }
            Some((layer, rect))
        } else {
            if WHAT_IF { decide("rect_mip_other_level", false); }
            None
        }
    }).collect()
}

#[inline]
fn apply<const WHAT_IF: bool>(
    res: &Resource, stores: Option<&Result<Vec<StoreShape>, &'static str>>,
    words: &[u32; 8], rel: u32, launch: &Launch<'_>, resource: usize,
    part: u8, mut trace: Option<&mut ShadowTrace<'_, WHAT_IF>>,
    notify: impl FnOnce(&dyn Fn() -> Vec<(u32, CoverRect)>, Option<&mut Evaluation<'_, rdna::seal::On>>),
) {
    let instance = (resource as u64) << 32 | u64::from(rel);
    let shapes = stores_only(res, stores, &mut trace, instance, part);
    let accepted = shapes.is_some() && overwrite_decision!(trace, OVERWRITE_WHOLE, overwrite_whole_launch(launch));
    if WHAT_IF && shapes.is_some() {
        branch(&mut trace, ShadowCheck::OverwriteWhole, instance, part, launch.whole_groups,
            "overwrite_whole_origin_launch", "overwrite_launch_refused");
    }
    let stage = if part == 0 { ShadowCheck::OverwriteArm } else { ShadowCheck::OverwriteDone };
    let shapes = if part == 0 {
        overwrite_decision!(trace, OVERWRITE_ARM, overwrite_notification(shapes, accepted))
    } else {
        overwrite_decision!(trace, OVERWRITE_DONE, overwrite_notification(shapes, accepted))
    };
    let Some(shapes) = shapes else {
        branch(&mut trace, stage, instance, 0, false, "overwrite_notify", "overwrite_skip_notify");
        return;
    };
    branch(&mut trace, stage, instance, 0, true, "overwrite_notify", "overwrite_skip_notify");
    let layers = crate::gpu::native_frame::images::texture_layers(words);
    let count = std::cell::Cell::new(None);
    // Store at most one visit per branch for this arm/done call, even
    // when many layers or stores reach the same decision.
    let decisions = std::cell::RefCell::new(Vec::new());
    let observing = WHAT_IF && trace.as_deref_mut().is_some_and(|trace| trace.scope().is_some());
    let request = if WHAT_IF {
        trace.as_deref_mut().and_then(ShadowTrace::overwrite_scope).map(|(at, epoch, scope)| {
            scope.take_compute_overwrite_request(at, epoch, REQUEST, if part == 0 { "arm" } else { "done" })
        })
    } else { None };
    let (mut request_batch, input) = request.unzip();
    let mut evaluation = request_batch.as_mut().zip(input).map(|(batch, input)| Evaluation::begin(batch, || input));
    let rectangle_trace = std::cell::RefCell::new(if WHAT_IF { trace.as_deref_mut() } else { None });
    notify(&|| {
        let rectangles = if observing {
            let mut current = rectangle_trace.borrow_mut();
            rects_at::<WHAT_IF>(shapes, launch, layers, rel, |route, taken| {
                let mut decisions = decisions.borrow_mut();
                if !decisions.contains(&(route, taken)) {
                    decisions.push((route, taken));
                }
            }, current.as_deref_mut())
        } else {
            rects_at::<false>(shapes, launch, layers, rel, |_, _| {}, None)
        };
        if WHAT_IF { count.set(Some(rectangles.len())); }
        rectangles
    }, evaluation.as_mut());
    drop(rectangle_trace);
    drop(evaluation);
    if let Some(batch) = request_batch
        && let Some(scope) = trace.as_deref_mut().and_then(ShadowTrace::scope)
    {
        scope.restore_compute_overwrite_request(batch);
    }
    if WHAT_IF {
        for (route, taken) in decisions.into_inner() {
            branch(&mut trace, ShadowCheck::OverwriteRects, instance, 2 + part, taken, route, route);
        }
        let requested = count.get();
        branch(&mut trace, ShadowCheck::OverwriteRequest, instance, part, requested.is_some(),
            "overwrite_rectangles_requested", "overwrite_rectangles_not_requested");
        if let Some(n) = requested {
            branch(&mut trace, ShadowCheck::OverwriteRects, instance, part, n != 0,
                "overwrite_level_has_rectangles", "overwrite_level_has_no_rectangles");
        }
    }
}

/// Before the storage view `words` of this resource is bound: the cells of its level `rel` above the T#'s base level that the stores overwrite whole are
/// not served or refused by the bind. (A view that is the T#'s own base level is `rel` 0; the per-level view of a mip-selecting resource has the
/// level as its base level, and `rel` is that level's number counted from the resource's T#.)
#[cfg(test)]
pub(super) fn arm(images: &mut dyn ImageStore, res: &Resource, stores: Option<&Result<Vec<StoreShape>, &'static str>>, words: &[u32; 8], rel: u32, l: &Launch<'_>) {
    arm_with::<false>(images, res, stores, words, rel, l, 0, None);
}

pub(super) fn arm_with<const WHAT_IF: bool>(
    images: &mut dyn ImageStore, res: &Resource, stores: Option<&Result<Vec<StoreShape>, &'static str>>,
    words: &[u32; 8], rel: u32, l: &Launch<'_>, resource: usize, trace: Option<&mut ShadowTrace<'_, WHAT_IF>>,
) {
    apply(res, stores, words, rel, l, resource, 0, trace, |rects, evaluation| {
        if let Some(evaluation) = evaluation {
            images.refill_overwrite_sealed(words, rects, evaluation);
        } else {
            images.refill_overwrite(words, rects);
        }
    });
}

/// After the dispatch that stored through level `level` (an absolute level of the image at `base`; `rel` above the resource's T#) was recorded: the
/// cells its stores overwrite whole are the image's own bytes, the arena's older ones are not owed them.
#[cfg(test)]
pub(super) fn done(images: &mut dyn ImageStore, res: &Resource, stores: Option<&Result<Vec<StoreShape>, &'static str>>, base: u64, level: u32, words: &[u32; 8], rel: u32, l: &Launch<'_>) {
    done_with::<false>(images, res, stores, base, level, words, rel, l, 0, None);
}

pub(super) fn done_with<const WHAT_IF: bool>(
    images: &mut dyn ImageStore, res: &Resource, stores: Option<&Result<Vec<StoreShape>, &'static str>>,
    base: u64, level: u32, words: &[u32; 8], rel: u32, l: &Launch<'_>, resource: usize, trace: Option<&mut ShadowTrace<'_, WHAT_IF>>,
) {
    apply(res, stores, words, rel, l, resource, 1, trace, |rects, evaluation| {
        if let Some(evaluation) = evaluation {
            images.refill_overwritten_sealed(base, level, rects, evaluation);
        } else {
            images.refill_overwritten(base, level, rects);
        }
        // The same proof for the keys a store through a DCC T# rewrote (`images/dcckeys.rs`, live only; never at the bind).
        images.store_proved_dcc_overwrite(words, base, level, rects);
    });
}

#[cfg(test)]
pub(in crate::gpu::native_frame) mod tests {
    use super::*;
    use crate::gpu::native_frame::issue::seam::{Io, Surface};
    use crate::gpu::native_frame::regs::Regs;
    use crate::gpu::native_frame::storeproof::{Bound, Grid, Level, Slice};

    /// A store that answers nothing and notes the two calls of this module.
    #[derive(Default)]
    struct Note {
        skip_rectangles: bool,
        armed: Vec<([u32; 8], Vec<(u32, CoverRect)>)>,
        done: Vec<(u64, u32, Vec<(u32, CoverRect)>)>,
        keys: Vec<([u32; 8], u64, u32)>,
    }

    impl ImageStore for Note {
        fn texture(&mut self, _io: &mut Io<'_>, _t: &[u32; 8], _write: bool) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn color_target(&mut self, _io: &mut Io<'_>, _regs: &Regs, _slot: u32) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn depth_target(&mut self, _io: &mut Io<'_>, _regs: &Regs) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn sampler(&mut self, _s: &[u32; 4]) -> Result<ash::vk::Sampler, &'static str> {
            Err("sampler_unresolved")
        }
        fn written(&self, _base: u64) -> Option<Surface> {
            None
        }
        fn refill_overwrite(&mut self, tsharp: &[u32; 8], rects: &dyn Fn() -> Vec<(u32, CoverRect)>) {
            self.armed.push((*tsharp, if self.skip_rectangles { Vec::new() } else { rects() }));
        }
        fn refill_overwritten(&mut self, base: u64, level: u32, rects: &dyn Fn() -> Vec<(u32, CoverRect)>) {
            self.done.push((base, level, if self.skip_rectangles { Vec::new() } else { rects() }));
        }
        // (The rectangles are not asked again: the audits count the visits of `refill_overwritten`.)
        fn store_proved_dcc_overwrite(&mut self, words: &[u32; 8], base: u64, level: u32, _rects: &dyn Fn() -> Vec<(u32, CoverRect)>) {
            self.keys.push((*words, base, level));
        }
    }

    fn res(kind: ResKind, written: bool, read: bool, atomic: bool) -> Resource {
        Resource { kind, dwords: Vec::new(), written, read, formatted: false, atomic, table: None, extent: None, proven_extent: None, proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false }
    }

    /// A store at the thread's own grid position of a 2D image: the rectangle of the launch.
    fn plane(level: Level, slice: Slice) -> StoreShape {
        let g = |axis| Grid { axis, shift: 3, bound: None };
        StoreShape { x: g(0), y: Some(g(1)), slice, level }
    }

    fn launch(user: &[u32], whole: bool) -> Launch<'_> {
        Launch { user, groups: [32, 32, 1], local: [8, 8, 1], whole_groups: whole }
    }

    const W: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

    #[test]
    fn only_a_storage_image_the_code_stores_to_and_never_reads_or_updates_is_asked() {
        let ok: Result<Vec<StoreShape>, &'static str> = Ok(vec![plane(Level::Base, Slice::Plane)]);
        // Every combination of the resource's flags: only (image, written, not read, not atomic) gives the stores.
        for kind in [ResKind::Image, ResKind::Buffer, ResKind::Sampler, ResKind::Global, ResKind::ImageTable] {
            for (written, read, atomic) in [(false, false, false), (true, false, false), (true, true, false), (true, false, true), (true, true, true), (false, true, false)] {
                let got = stores_only::<false>(&res(kind, written, read, atomic), Some(&ok), &mut None, 0, 0).is_some();
                assert_eq!(got, kind == ResKind::Image && written && !read && !atomic, "{kind:?} written {written} read {read} atomic {atomic}");
            }
        }
        // A program the proof refused, or none for the resource: nothing is asked.
        let bad: Result<Vec<StoreShape>, &'static str> = Err("store_proof_branch");
        assert!(stores_only::<false>(&res(ResKind::Image, true, false, false), Some(&bad), &mut None, 0, 0).is_none());
        assert!(stores_only::<false>(&res(ResKind::Image, true, false, false), None, &mut None, 0, 0).is_none());
    }

    #[test]
    fn the_bind_is_armed_with_the_rectangles_of_the_launch_at_the_level_asked_and_the_dispatch_marks_them_done() {
        let stores: Result<Vec<StoreShape>, &'static str> = Ok(vec![plane(Level::Base, Slice::Plane), plane(Level::Const(2), Slice::Plane)]);
        let r = res(ResKind::Image, true, false, false);
        let mut n = Note::default();
        // The plain view is level 0 of the T#: the store at the base level; the 32x32 groups of 8x8 threads are 256x256 texels.
        arm(&mut n, &r, Some(&stores), &W, 0, &launch(&[], true));
        assert_eq!(n.armed, vec![(W, vec![(0, (0, 0, 256, 256))])]);
        // The per-level view of a mip-selecting resource: level 2 above the T#'s base is the second store's.
        arm(&mut n, &r, Some(&stores), &W, 2, &launch(&[], true));
        assert_eq!(n.armed[1].1, vec![(0, (0, 0, 256, 256))]);
        // A level no store names has no rectangle (the store is still asked: it decides nothing owed is covered).
        arm(&mut n, &r, Some(&stores), &W, 1, &launch(&[], true));
        assert_eq!(n.armed[2].1, Vec::new());
        done(&mut n, &r, Some(&stores), 0x10_0000, 3, &W, 0, &launch(&[], true));
        assert_eq!(n.done, vec![(0x10_0000, 3, vec![(0, (0, 0, 256, 256))])]);
    }

    #[test]
    fn what_the_launch_does_not_prove_asks_nothing_and_a_store_that_is_not_asked_builds_no_list() {
        let stores: Result<Vec<StoreShape>, &'static str> = Ok(vec![plane(Level::Base, Slice::Plane)]);
        let mut n = Note::default();
        // Not a direct launch of whole groups from the origin (indirect, a start offset, a rounded-up group): no call, no list.
        arm(&mut n, &res(ResKind::Image, true, false, false), Some(&stores), &W, 0, &launch(&[], false));
        done(&mut n, &res(ResKind::Image, true, false, false), Some(&stores), 1, 0, &W, 0, &launch(&[], false));
        // A resource that also reads or updates the image: no call.
        for r in [res(ResKind::Image, true, true, false), res(ResKind::Image, true, false, true), res(ResKind::Image, false, false, false), res(ResKind::Buffer, true, false, false)] {
            arm(&mut n, &r, Some(&stores), &W, 0, &launch(&[], true));
            done(&mut n, &r, Some(&stores), 1, 0, &W, 0, &launch(&[], true));
        }
        assert!(n.armed.is_empty() && n.done.is_empty(), "{:?} {:?}", n.armed, n.done);
    }

    #[test]
    fn only_the_recorded_dispatch_hands_its_store_words_to_the_keys_and_the_bind_does_not() {
        let stores: Result<Vec<StoreShape>, &'static str> = Ok(vec![plane(Level::Base, Slice::Plane)]);
        let r = res(ResKind::Image, true, false, false);
        let mut n = Note::default();
        arm(&mut n, &r, Some(&stores), &W, 0, &launch(&[], true));
        assert!(n.keys.is_empty(), "a bind retires nothing");
        done(&mut n, &r, Some(&stores), 0x10_0000, 0, &W, 0, &launch(&[], true));
        assert_eq!(n.keys, vec![(W, 0x10_0000, 0)]);
        assert_eq!(n.done, vec![(0x10_0000, 0, vec![(0, (0, 0, 256, 256))])], "the same proven rectangles");
        // No proof (not a whole origin launch, a resource that also reads): no call.
        done(&mut n, &r, Some(&stores), 0x10_0000, 0, &W, 0, &launch(&[], false));
        done(&mut n, &res(ResKind::Image, true, true, false), Some(&stores), 0x10_0000, 0, &W, 0, &launch(&[], true));
        assert_eq!(n.keys.len(), 1);
    }

    pub(in crate::gpu::native_frame) fn overwrite_witnesses(
        mut witness: impl FnMut(&ShadowScope),
    ) {
        use crate::gpu::native_frame::issue::allwhy::what_if::Scope;
        let shape = plane(Level::Base, Slice::Plane);
        let valid = Ok(vec![shape]);
        let refusal = Err("store_proof_branch");
        let at = crate::gpu::native_frame::compute::At { queue: 0, submit: 1, seq: 2, packet: 3 };
        // T# base and last mip are unsigned four-bit fields. Exercise every
        // relative mip, all eight flag combinations, and both lazy request routes.
        for rel in 0..16 {
            for (kind, flags, store, whole, skip_rectangles) in [
                (ResKind::Image, 1, Some(&valid), true, false),
                (ResKind::Image, 1, Some(&valid), true, true),
                (ResKind::Image, 1, Some(&valid), false, false),
                (ResKind::Image, 1, Some(&refusal), true, false),
                (ResKind::Image, 1, None, true, false),
                (ResKind::Buffer, 1, Some(&valid), true, false),
            ].into_iter().chain((0..8).map(|flags| (ResKind::Image, flags, Some(&valid), true, false))) {
                let res = res(kind, flags & 1 != 0, flags & 2 != 0, flags & 4 != 0);
                let mut observed = Note { skip_rectangles, ..Default::default() };
                let mut canonical = Note { skip_rectangles, ..Default::default() };
                let launch = launch(&[], whole);
                let mut scope = Scope::default();
                let mut trace = ShadowTrace::<true>::new(Some(&mut scope), at);
                arm_with(&mut observed, &res, store, &W, rel, &launch, 0, Some(&mut trace));
                arm(&mut canonical, &res, store, &W, rel, &launch);
                done_with(&mut observed, &res, store, 1, rel, &W, rel, &launch, 0, Some(&mut trace));
                done(&mut canonical, &res, store, 1, rel, &W, rel, &launch);
                assert_eq!(canonical.armed, observed.armed);
                assert_eq!(canonical.done, observed.done);
                let accepted = kind == ResKind::Image && flags == 1 && whole && store.is_some_and(Result::is_ok);
                assert_eq!(observed.armed.len(), usize::from(accepted));
                assert_eq!(observed.done.len(), usize::from(accepted));
                if accepted && !skip_rectangles {
                    assert!(trace.has_outcome(ShadowCheck::OverwriteRects, ShadowOutcome::Selector {
                        taken: rel == 0,
                        route: if rel == 0 { "overwrite_level_has_rectangles" } else { "overwrite_level_has_no_rectangles" },
                    }));
                }
                witness(&scope);
            }
        }
        launch_shape_witnesses(at, &mut witness);
        deciding_rectangle_witnesses(at, &mut witness);
    }

    fn launch_shape_witnesses(at: At, witness: &mut impl FnMut(&ShadowScope)) {
        // StoreShape::prove supports 1D, 2D, and 2D-array stores. These
        // are all its constructors: axis permutations, optional Y, plane
        // or constant/user/group slice, base/constant/user mip, and each
        // coordinate's absent/constant/user bound. A group's other axes
        // are independent, so use each mask of axes with count > 1.
        // Nonempty group counts and matching powers of two are equivalent
        // for coverage until a bound clamps, a grid misses, or the 24-bit
        // coordinate limit is crossed (guard witnesses below).
        let image = res(ResKind::Image, true, false, false);
        let user = [2, 1, 3];
        let array = [1, 0, 0, 13 << 28, 3, 0, 0, 0];
        for multi_axes in 0..8 {
            let groups: [u32; 3] = std::array::from_fn(|axis| 1 + ((multi_axes >> axis) & 1));
            let local = [2, 4, 8];
            let limits = [16; 3];
            let threads = std::array::from_fn(|axis| groups[axis] * local[axis]);
            // Direct group counts and aligned thread counts reach the
            // same branch. Rounded thread dimensions, dispatch base and
            // indirect arguments each fail the native whole-launch gate.
            let mut partial = threads;
            partial[0] -= 1;
            let launches = [
                (direct_launch(groups, [0; 3], 0, local, limits).unwrap(), false, true),
                (direct_launch(threads, [0; 3], INITIATOR_USE_THREAD_DIMENSIONS, local, limits).unwrap(), false, true),
                (direct_launch(partial, [0; 3], INITIATOR_USE_THREAD_DIMENSIONS, local, limits).unwrap(), false, false),
                (direct_launch(groups.map(|n| n + 1), [1; 3], 0, local, limits).unwrap(), false, false),
                // The indirect path holds no host-known group counts.
                (DirectLaunch { base: [0; 3], end: [0; 3], count: [0; 3], whole_threads: true, past_end: false }, true, false),
            ];
            for x in 0..3 {
                let grid = |axis: u8, bound| Grid { axis, shift: u32::from(axis) + 1, bound };
                for y in (0..3).filter(|&y| y != x) {
                    let z = 3 - x - y;
                    let kinds = [(None, Slice::Plane), (Some(y), Slice::Plane), (Some(y), Slice::Const(1)),
                        (Some(y), Slice::User(1)), (Some(y), Slice::Group(z))];
                    for (y, slice) in kinds {
                        let words = if slice == Slice::Plane { &W } else { &array };
                        for (level, mip) in [(Level::Base, 0), (Level::Const(4), 4), (Level::User(2), user[2])] {
                            for x_bound in [None, Some(Bound::Const(1)), Some(Bound::User(0))] {
                                for y_bound in [None, Some(Bound::Const(1)), Some(Bound::User(0))] {
                                    if y.is_none() && y_bound.is_some() { continue; }
                                    let shape = StoreShape { x: grid(x, x_bound), y: y.map(|y| grid(y, y_bound)), slice, level };
                                    for (geometry, indirect, eligible) in &launches {
                                        let launch = Launch { user: &user, groups: geometry.end, local,
                                            whole_groups: whole_groups(geometry.base, *indirect, geometry.whole_threads) };
                                        audit_shape(at, &image, words, shape, &launch, mip, *eligible, witness);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // Numeric branch boundaries independent of shape constructors.
        for (groups, local, bound, expected) in [
            (0, 2, None, false), (1, 1, None, false), (1, 3, None, false),
            (1, 2, Some(Bound::Const(0)), false), (1, 2, Some(Bound::User(3)), false),
            (1 << 23, 2, None, true), ((1 << 23) + 1, 2, None, false),
            ((1 << 23) + 1, 2, Some(Bound::Const(4)), true),
        ] {
            let shape = StoreShape { x: Grid { axis: 0, shift: 1, bound }, y: None, slice: Slice::Plane, level: Level::Base };
            let launch = Launch { user: &user, groups: [groups, 1, 1], local: [local, 1, 1], whole_groups: true };
            audit_rectangles(at, &image, &W, shape, &launch, 0, expected, witness);
        }
    }

    fn deciding_rectangle_witnesses(at: At, witness: &mut impl FnMut(&ShadowScope)) {
        let image = res(ResKind::Image, true, false, false);
        let array = [1, 0, 0, 13 << 28, 2, 0, 0, 0];
        let grid = |axis| Grid { axis, shift: 1, bound: None };
        let shape = StoreShape { x: grid(0), y: Some(grid(1)), slice: Slice::Plane, level: Level::Base };
        let launch = Launch { user: &[0, 2, 3, u32::MAX], groups: [2; 3], local: [2; 3], whole_groups: true };
        let mut check = |words, shape, launch: &Launch<'_>, mip, route, taken, has_rects| {
            audit_rectangles(at, &image, words, shape, launch, mip, has_rects, &mut |scope| {
                for part in 2..4 {
                    assert!(scope.native_outcomes(ShadowCheck::OverwriteRects.rule(), part)
                        .any(|outcome| outcome == (ShadowOutcome::Selector { taken, route })), "{route}, arm/done part {part}");
                }
                witness(scope);
            })
        };
        // For each slice form: plane vs array, the endpoints of 0..layer
        // count, a missing user word, and groups below/at/above that count.
        assert_eq!(crate::gpu::native_frame::images::texture_layers(&array), (0, 3));
        check(&W, shape, &launch, 0, "rect_slice_plane", true, true);
        check(&array, shape, &launch, 0, "rect_slice_plane_on_array", false, false);
        for (slice, route, taken) in [
            (Slice::Const(0), "rect_slice_constant_in_range", true),
            (Slice::Const(2), "rect_slice_constant_in_range", true),
            (Slice::Const(3), "rect_slice_constant_outside_view", false),
            (Slice::Const(u32::MAX), "rect_slice_constant_outside_view", false),
            (Slice::User(0), "rect_slice_user_in_range", true),
            (Slice::User(1), "rect_slice_user_in_range", true),
            (Slice::User(2), "rect_slice_user_outside_view", false),
            (Slice::User(3), "rect_slice_user_outside_view", false),
            (Slice::User(4), "rect_slice_word_missing", false),
        ] {
            check(&array, StoreShape { slice, ..shape }, &launch, 0, route, taken, taken);
        }
        for (z, route, taken) in [
            (0, "rect_slice_group_empty", false),
            (2, "rect_slice_group_in_range", true),
            (3, "rect_slice_group_in_range", true),
            (4, "rect_slice_group_clamped", true),
        ] {
            let launch = Launch { groups: [2, 2, z], ..launch };
            check(&array, StoreShape { slice: Slice::Group(2), ..shape }, &launch, 0, route, taken, taken);
        }
        // Both grid axes run this same predicate. Values on each side of
        // the exact coordinate endpoint and each earlier rejection reach it.
        for axis in 0..2 {
            for (groups, local, bound, route, taken) in [
                (0, 2, None, "rect_grid_no_groups", false),
                (1, 3, None, "rect_grid_local_not_power_of_two", false),
                (1, 1, None, "rect_grid_shift_mismatch", false),
                (1, 2, Some(Bound::User(4)), "rect_grid_bound_word_missing", false),
                (1, 2, Some(Bound::User(0)), "rect_grid_zero_extent", false),
                (1, 2, Some(Bound::Const(0)), "rect_grid_zero_extent", false),
                (1 << 23, 2, None, "rect_grid_unclamped", true),
                ((1 << 23) + 1, 2, None, "rect_grid_outside_exact_extent", false),
                ((1 << 23) + 1, 2, Some(Bound::Const(4)), "rect_grid_clamped", true),
                (2, 2, Some(Bound::User(1)), "rect_grid_clamped", true),
                (2, 2, Some(Bound::User(3)), "rect_grid_unclamped", true),
            ] {
                let mut launch = Launch { ..launch };
                launch.groups[axis] = groups;
                launch.local[axis] = local;
                let grid = Grid { bound, ..grid(axis as u8) };
                let shape = if axis == 0 { StoreShape { x: grid, ..shape } } else { StoreShape { y: Some(grid), ..shape } };
                check(&W, shape, &launch, 0, route, taken, taken);
            }
        }
        for slice in [Slice::Plane, Slice::Group(2)] {
            let words = if slice == Slice::Plane { &W } else { &array };
            for (level, mip, route, taken) in [
                (Level::Base, 0, "rect_mip_base", true),
                (Level::Const(15), 15, "rect_mip_constant", true),
                (Level::User(2), 3, "rect_mip_user_in_register", true),
                (Level::User(4), 0, "rect_mip_word_missing", false),
                (Level::Const(16), 0, "rect_mip_other_level", false),
                (Level::User(3), 0, "rect_mip_other_level", false),
            ] {
                check(words, StoreShape { slice, level, ..shape }, &launch, mip, route, taken, taken);
            }
            let shape = StoreShape { slice, level: Level::Const(1), ..shape };
            check(words, shape, &launch, 1, "rect_mip_requested_level", true, true);
            check(words, shape, &launch, 0, "rect_mip_other_level", false, false);
        }
    }

    fn audit_shape(at: At, image: &Resource, words: &[u32; 8], shape: StoreShape, launch: &Launch<'_>,
        mip: u32, eligible: bool, witness: &mut impl FnMut(&ShadowScope)) {
        if eligible {
            // Both branches must reach the rectangle predicate with the
            // same shape and launch. Only the requested mip changes.
            audit_rectangles(at, image, words, shape, launch, mip, true, witness);
            audit_rectangles(at, image, words, shape, launch, (mip + 1) % 16, false, witness);
        } else {
            audit_rectangles(at, image, words, shape, launch, mip, false, witness);
        }
    }

    fn audit_rectangles(at: At, image: &Resource, words: &[u32; 8], shape: StoreShape, launch: &Launch<'_>,
        mip: u32, has_rects: bool, witness: &mut impl FnMut(&ShadowScope)) {
        let mut observed = Note::default();
        let mut canonical = Note::default();
        let store = Ok(vec![shape]);
        let mut scope = ShadowScope::default();
        let mut trace = ShadowTrace::<true>::new(Some(&mut scope), at);
        arm_with(&mut observed, image, Some(&store), words, mip, launch, 0, Some(&mut trace));
        done_with(&mut observed, image, Some(&store), 1, mip, words, mip, launch, 0, Some(&mut trace));
        arm(&mut canonical, image, Some(&store), words, mip, launch);
        done(&mut canonical, image, Some(&store), 1, mip, words, mip, launch);
        assert_eq!(observed.armed, canonical.armed);
        assert_eq!(observed.done, canonical.done);
        for part in 0..2 {
            let whole = launch.whole_groups;
            let whole_route = if whole { "overwrite_whole_origin_launch" } else { "overwrite_launch_refused" };
            assert!(trace.has_native_branch(ShadowCheck::OverwriteWhole, part, whole, whole_route));
            let stage = if part == 0 { ShadowCheck::OverwriteArm } else { ShadowCheck::OverwriteDone };
            let notify = if whole { "overwrite_notify" } else { "overwrite_skip_notify" };
            assert!(trace.has_native_branch(stage, 0, whole, notify));
            if whole {
                let branch = if has_rects { "overwrite_level_has_rectangles" } else { "overwrite_level_has_no_rectangles" };
                assert!(trace.has_native_branch(ShadowCheck::OverwriteRects, part, has_rects, branch));
            }
        }
        assert_eq!(observed.armed.first().is_some_and(|(_, rects)| !rects.is_empty()), has_rects);
        assert_eq!(observed.done.first().is_some_and(|(_, _, rects)| !rects.is_empty()), has_rects);
        witness(&scope);
    }

    #[test]
    fn overwrite_visits_match_actual_requests_at_proved_and_missing_levels() {
        overwrite_witnesses(|_| {});
    }

    #[test]
    fn a_bound_the_launch_names_narrows_the_rectangle_and_a_user_word_bound_is_read_from_the_dispatch() {
        let g = |axis, bound| Grid { axis, shift: 3, bound };
        let stores: Result<Vec<StoreShape>, &'static str> = Ok(vec![StoreShape { x: g(0, Some(crate::gpu::native_frame::storeproof::Bound::User(1))), y: Some(g(1, Some(crate::gpu::native_frame::storeproof::Bound::Const(100)))), slice: Slice::Plane, level: Level::Base }]);
        let r = res(ResKind::Image, true, false, false);
        let mut n = Note::default();
        arm(&mut n, &r, Some(&stores), &W, 0, &launch(&[0, 200], true));
        assert_eq!(n.armed[0].1, vec![(0, (0, 0, 200, 100))]);
    }
}
