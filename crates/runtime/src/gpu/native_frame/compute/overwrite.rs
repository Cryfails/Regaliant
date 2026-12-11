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
pub(super) struct Launch<'a> {
    /// The dispatch's user data (`COMPUTE_USER_DATA_n`, the first `USER_SGPR` dwords).
    pub user: &'a [u32],
    pub groups: [u32; 3],
    pub local: [u32; 3],
    /// Direct launch of whole groups from the origin (`dispatch_rects`' own condition).
    pub whole_groups: bool,
}

use super::{ShadowCheck, ShadowOutcome, ShadowTrace};

/// Run the real store gate; only the replay specialization observes the operands.
fn stores_only<'a, const WHAT_IF: bool>(
    res: &Resource, stores: Option<&'a Result<Vec<StoreShape>, &'static str>>,
    trace: &mut Option<&mut ShadowTrace<'_, WHAT_IF>>, instance: u64, part: u8,
) -> Option<&'a [StoreShape]> {
    let shapes = stores.and_then(|s| s.as_ref().ok())
        .filter(|_| write_only_image(res)).map(Vec::as_slice);
    if WHAT_IF && let Some(trace) = trace {
        for (field, flag) in [res.kind == ResKind::Image, res.written, !res.read, !res.atomic].into_iter().enumerate() {
            trace.native(ShadowCheck::OverwriteWriteOnly, instance, part * 4 + field as u8,
                ShadowOutcome::Selector { taken: flag, route: "overwrite_resource_flag" }, None);
        }
        trace.native(ShadowCheck::OverwriteEligible, instance, part,
            ShadowOutcome::Selector { taken: shapes.is_some(), route: "overwrite_resource_and_shape" }, None);
        let shape = if !write_only_image(res) {
            ShadowOutcome::NotApplicable("resource_not_storage_write_only")
        } else if let Some(stores) = stores {
            ShadowOutcome::Exact(stores.is_ok())
        } else {
            ShadowOutcome::Unresolved("overwrite_store_shape_missing")
        };
        trace.native(ShadowCheck::OverwriteShape, instance, part, shape, stores.and_then(|s| s.as_ref().err().copied()));
    }
    shapes
}

#[inline]
fn write_only_image(res: &Resource) -> bool {
    res.kind == ResKind::Image && res.written && !res.read && !res.atomic
}

fn rects_at(
    shapes: &[StoreShape], l: &Launch<'_>, layers: (u32, u32), rel: u32,
) -> Vec<(u32, CoverRect)> {
    storeproof::dispatch_rects(shapes, l.user, l.groups, l.local, l.whole_groups, layers)
        .into_iter().filter(|r| r.1 == rel).map(|(y, _, r)| (y, r)).collect()
}

#[inline]
fn apply<const WHAT_IF: bool>(
    res: &Resource, stores: Option<&Result<Vec<StoreShape>, &'static str>>,
    words: &[u32; 8], rel: u32, launch: &Launch<'_>, resource: usize,
    part: u8, mut trace: Option<&mut ShadowTrace<'_, WHAT_IF>>,
    notify: impl FnOnce(&dyn Fn() -> Vec<(u32, CoverRect)>),
) {
    let instance = (resource as u64) << 32 | u64::from(rel);
    let shapes = stores_only(res, stores, &mut trace, instance, part);
    let accepted = shapes.is_some() && launch.whole_groups;
    if WHAT_IF && let Some(trace) = &mut trace {
        if shapes.is_some() {
            trace.native(ShadowCheck::OverwriteWhole, instance, part,
                ShadowOutcome::Selector { taken: launch.whole_groups, route: "overwrite_launch_whole_groups" }, None);
        }
        let stage = if part == 0 { ShadowCheck::OverwriteArm } else { ShadowCheck::OverwriteDone };
        trace.native(stage, instance, 0,
            ShadowOutcome::Selector { taken: accepted, route: "overwrite_proof_delivered" }, None);
    }
    let Some(shapes) = shapes.filter(|_| accepted) else { return };
    let layers = crate::gpu::native_frame::images::texture_layers(words);
    let count = std::cell::Cell::new(None);
    notify(&|| {
        let rectangles = rects_at(shapes, launch, layers, rel);
        if WHAT_IF { count.set(Some(rectangles.len())); }
        rectangles
    });
    if WHAT_IF && let Some(trace) = trace {
        let count = count.get();
        trace.native(ShadowCheck::OverwriteRequest, instance, part,
            ShadowOutcome::Selector { taken: count.is_some(), route: "image_store_requested_rectangles" }, None);
        if let Some(n) = count {
            trace.native(ShadowCheck::OverwriteRects, instance, part,
                ShadowOutcome::Selector { taken: n != 0, route: "proved_overwrite_rectangles" }, None);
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
    apply(res, stores, words, rel, l, resource, 0, trace, |rects| images.refill_overwrite(words, rects));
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
    apply(res, stores, words, rel, l, resource, 1, trace, |rects| images.refill_overwritten(base, level, rects));
}

#[cfg(test)]
pub(in crate::gpu::native_frame) mod tests {
    use super::*;
    use crate::gpu::native_frame::issue::seam::{Io, Surface};
    use crate::gpu::native_frame::regs::Regs;
    use crate::gpu::native_frame::storeproof::{Grid, Level, Slice};

    /// A store that answers nothing and notes the two calls of this module.
    #[derive(Default)]
    struct Note {
        skip_rectangles: bool,
        armed: Vec<([u32; 8], Vec<(u32, CoverRect)>)>,
        done: Vec<(u64, u32, Vec<(u32, CoverRect)>)>,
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

    pub(in crate::gpu::native_frame) fn overwrite_witnesses(
        mut witness: impl FnMut(&crate::gpu::native_frame::issue::allwhy::what_if::Scope),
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
                        taken: rel == 0, route: "proved_overwrite_rectangles",
                    }));
                }
                witness(&scope);
            }
        }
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
