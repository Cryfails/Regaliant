//! The close's resolver: R-RES's slot resolver (`rres_slot::RresSlots`) behind the lowering's `SlotResolver` and the
//! close's `CloseResolver`.
//!
//! `NativeSlots` is the shape R-RES's resolver has (`resolve_index`, `resolve_resource` with the store's spec, named
//! refusals); `CloseSlots` adapts it. R-RES's names pass through unchanged (`rres_native_source_missing`,
//! `rres_index_width`, ...), as `ResolveRefusal`, which the lowering reports under that name.
//!
//! The walk ends in `end`: the write set (the target's depth, stencil and HTILE ranges) goes to R-RES's `finish`, which
//! refuses a copied range the pass writes; then `Closing::commit` runs the settle on the copied ranges (the span from the
//! part's open to its last member), the re-read and the batch check. Any refusal drops every answer and keeps R-RES's
//! own name. A span that could not be listed (`end.refused`: the record's veto, `own_unprotected`) refuses first by that name;
//! streamout and the stage modes are proven off at every member from the record's protected register words (`span_own`),
//! else `end` refuses `slot_streamout_unproven` (see `STREAMOUT_UNPROVEN`).
//!
//! `available()` is the bind-time check (cost fix): a static unavailability of the resolver (no native source) refuses
//! at the bind, before the claim and before anything is suppressed, instead of after the whole interval ran
//! suppressed and was replayed. The close still re-checks every call (strict).
#![allow(dead_code)]

use rdna::translate::ResSpec;

use super::whole::{CloseResolver, SlotEnd};
use crate::gpu::images::{Plane, ProvenTarget};
use crate::gpu::native_pass::direct::{
    bindings::{Descriptor, GuestWords, INFO_DWORDS},
    depth_slots::{ResolveRefusal, SlotResolver},
    derive::Index,
    plan::LoweredResource,
    walk::IndexBinding,
};
use crate::gpu::native_pass::rres_settle::CopyStamp;
use crate::gpu::native_pass::rres_slot::{Closing, CopyReads, Copied, IndexArgs, PassBytes, SlotRefusal};

/// Streamout is not proven off. The only other proof in the tree (`setters::streamout_at`) is a stamp the CP's packet
/// hook takes at a DRAW_INDEX_INDIRECT draw; a Spot member is a DRAW_INDEX_OFFSET_2 and the close runs at the close
/// address, so it can never be asked. The proof here is the dp record's own: each member draw's 0x2e5, 0x2e6, 0x290 and
/// 0x2d5 as set by a packet or a pair load of the record, from its protected copy (`span_own`, `dp::STAGE_REGS`). While
/// any member's value is not such a word the close refuses by this name, a refusal local to the C2-W resolver path (it
/// is no `dp::Refusal`).
pub(in crate::gpu) const STREAMOUT_UNPROVEN: &str = "slot_streamout_unproven";

/// The target's planes are not proven, so the pass's write set is unknown.
pub(in crate::gpu) const WRITE_SET_UNPROVEN: &str = "slot_write_set_unproven";

/// The pass's own write set: the `Plane::Range` entries of the target's checked planes (depth, stencil, HTILE). The
/// planes are the bind's proven facts (`images::depth_planes`); colour and member writes are proven empty by the draws'
/// own refusals and add nothing. No planes, or no depth range (a depth target always has one), is no proven set.
pub(in crate::gpu) fn write_set(target: &ProvenTarget) -> Result<Vec<(u64, u64)>, &'static str> {
    let planes = target.planes.ok_or(WRITE_SET_UNPROVEN)?;
    if !matches!(planes.depth, Plane::Range { .. }) { return Err(WRITE_SET_UNPROVEN); }
    Ok([planes.depth, planes.stencil, planes.htile].into_iter()
        .filter_map(|plane| match plane { Plane::Range { base, len } => Some((base, len)), Plane::Absent => None })
        .collect())
}

/// The first end of the close's walk: a span that could not be listed, the write set (or the refusal that it is unknown), then the streamout proof, then
/// R-RES's `finish` over the write set, which refuses a copied range the pass writes. The resolver is consumed (its
/// arena and guest borrows end), the answers stay held in the `Closing` (None: the resolver placed nothing).
pub(in crate::gpu) fn finish<R: CloseResolver>(resolver: R, end: &SlotEnd<'_>) -> Result<Option<Closing>, &'static str> {
    end.refused?;
    let written = end.written.as_deref().map_err(|why| *why)?;
    end.streamout?;
    resolver.finish(written)
}

/// The second end: R-RES's `Closing::commit` over the three closures the caller builds from the executor (the settle of
/// the copied ranges over the part's span, the re-read, the batch check), in that order. The answers are given out only
/// when all three pass, and dropped on the first refusal, which keeps R-RES's own name.
pub(in crate::gpu) fn commit(
    closing: Option<Closing>,
    settle: impl FnOnce(CopyReads<'_>) -> Result<(), &'static str>,
    reread: impl FnOnce(&[Copied]) -> Result<(), SlotRefusal>,
    batch: impl FnOnce() -> Result<(), &'static str>,
) -> Result<(), &'static str> {
    let Some(closing) = closing else { return Ok(()) };
    closing.commit(settle, reread, batch).map(|_| ()).map_err(|refusal| refusal.0)
}

/// What the close needs of R-RES's resolver. Every refusal is a name R-RES gave.
pub(in crate::gpu) trait NativeSlots {
    fn resolve_index(&mut self, index: Index, args: Option<IndexArgs>) -> Result<IndexBinding, &'static str>;
    fn resolve_resource(&mut self, resource: &LoweredResource, spec: &ResSpec, pixel: bool, raw: &[u32])
        -> Result<(Descriptor, [u32; INFO_DWORDS]), &'static str>;
    /// R-RES's `finish`: every copied range must be disjoint from `written`. The answers stay held in the `Closing`.
    fn finish(self, written: &[(u64, u64)]) -> Result<Closing, &'static str>;
}

/// The close's resolver over R-RES's.
pub(in crate::gpu) struct CloseSlots<N> {
    native: N,
}

impl<N: NativeSlots> CloseSlots<N> {
    pub(in crate::gpu) fn new(native: N) -> Self { Self { native } }

}

impl<N: NativeSlots> SlotResolver for CloseSlots<N> {
    fn index(&mut self, index: Index, args: IndexArgs) -> Result<IndexBinding, ResolveRefusal> {
        // The draw's own first index and count (a proven read of the dp record's protected copy).
        self.native.resolve_index(index, Some(args)).map_err(ResolveRefusal)
    }

    fn resource(&mut self, resource: &LoweredResource, spec: &ResSpec, pixel: bool, raw: &[u32])
        -> Result<(Descriptor, [u32; INFO_DWORDS]), ResolveRefusal>
    {
        self.native.resolve_resource(resource, spec, pixel, raw).map_err(ResolveRefusal)
    }
}

impl<N: NativeSlots> CloseResolver for CloseSlots<N> {
    fn finish(self, written: &[(u64, u64)]) -> Result<Option<Closing>, &'static str> { self.native.finish(written).map(Some) }
}

/// The bind-time check: `Err` is the name every call of the production resolver would refuse under. It builds no arena
/// and reads no guest memory.
pub(in crate::gpu) fn available() -> Result<(), ResolveRefusal> { super::rres_native::available().map_err(ResolveRefusal) }

/// The resolver production runs: R-RES's `RresSlots`, over the walk's arena and guest reader, holding the copy stamp of
/// the pass's settle (taken before it exists: no stamp, no copy).
pub(in crate::gpu) fn native<'a>(bytes: &'a mut dyn PassBytes, mem: &'a mut dyn GuestWords, stamp: CopyStamp) -> CloseSlots<super::rres_native::Slots<'a>> {
    CloseSlots::new(super::rres_native::Slots::new(bytes, mem, stamp))
}

/// A resolver that refuses every call by name and places nothing (a test's stand-in for "no resolver").
#[cfg(test)]
pub(in crate::gpu) const RESOLVER_UNBUILT: &str = "slot_resolver_unbuilt";

#[cfg(test)]
pub(in crate::gpu) struct RefuseAllResolver;

#[cfg(test)]
impl SlotResolver for RefuseAllResolver {
    fn index(&mut self, _: Index, _: IndexArgs) -> Result<IndexBinding, ResolveRefusal> { Err(ResolveRefusal(RESOLVER_UNBUILT)) }

    fn resource(&mut self, _: &LoweredResource, _: &ResSpec, _: bool, _: &[u32]) -> Result<(Descriptor, [u32; INFO_DWORDS]), ResolveRefusal> {
        Err(ResolveRefusal(RESOLVER_UNBUILT))
    }
}

#[cfg(test)]
impl CloseResolver for RefuseAllResolver {
    fn finish(self, _: &[(u64, u64)]) -> Result<Option<Closing>, &'static str> { Ok(None) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::forward::PacketWord;
    use crate::gpu::images::{CheckedPlanes, ImageKey};
    use crate::gpu::native_pass::direct::plan::Kind;
    use crate::mem::GuestCopyError;
    use ash::vk;
    use std::{cell::{Cell, RefCell}, rc::Rc};

    /// A native resolver with scripted answers. `finish` cannot build a `Closing` (only R-RES's resolver can), so it records
    /// the write set it was given and refuses by a name of its own.
    struct Script {
        index: Result<(), &'static str>,
        resource: Result<(), &'static str>,
        args: Rc<RefCell<Vec<Option<IndexArgs>>>>,
        written: Rc<RefCell<Option<Vec<(u64, u64)>>>>,
    }

    impl Script {
        fn new(index: Result<(), &'static str>, resource: Result<(), &'static str>) -> Self {
            Self { index, resource, args: Rc::default(), written: Rc::default() }
        }
    }

    impl NativeSlots for Script {
        fn resolve_index(&mut self, _: Index, args: Option<IndexArgs>) -> Result<IndexBinding, &'static str> {
            self.args.borrow_mut().push(args);
            self.index.map(|()| IndexBinding { buffer: ash::vk::Buffer::null(), offset: 0, format: ash::vk::IndexType::UINT16 })
        }

        fn resolve_resource(&mut self, _: &LoweredResource, _: &ResSpec, _: bool, _: &[u32]) -> Result<(Descriptor, [u32; INFO_DWORDS]), &'static str> {
            self.resource.map(|()| (Descriptor::Sgpr(0, crate::gpu::native_pass::direct::bindings::SgprBlock::STORAGE), [0; INFO_DWORDS]))
        }

        fn finish(self, written: &[(u64, u64)]) -> Result<Closing, &'static str> {
            *self.written.borrow_mut() = Some(written.to_vec());
            Err("script_finish")
        }
    }

    fn resource() -> LoweredResource {
        LoweredResource { kind: Kind::Buffer, resource: 0, binding: 1, info_dst: 0, written: false, global: Some(false),
            words: Box::new([]), descriptor: Box::new([]) }
    }

    const INDEX: Index = Index { base: 0x4_0010_0000, width: 4, count: 256 };
    const ARGS: IndexArgs = IndexArgs { first: 6, count: 30 };

    #[test]
    fn rres_refusals_pass_through_under_their_own_names() {
        let spec = ResSpec::Buffer { format: 4, dst_sel: 0xfac };
        for name in ["rres_native_source_missing", "rres_index_width", "rres_buffer_unsized", "rres_pixel_words_unread"] {
            let mut slots = CloseSlots::new(Script::new(Err(name), Err(name)));
            assert_eq!(slots.index(INDEX, ARGS).err(), Some(ResolveRefusal(name)));
            for pixel in [false, true] {
                assert_eq!(slots.resource(&resource(), &spec, pixel, &[0; 4]).err(), Some(ResolveRefusal(name)));
            }
        }
    }

    #[test]
    fn an_index_carries_the_draws_own_args_and_an_answer_is_given_back() {
        let spec = ResSpec::Buffer { format: 4, dst_sel: 0xfac };
        let script = Script::new(Ok(()), Ok(()));
        let args = Rc::clone(&script.args);
        let mut slots = CloseSlots::new(script);
        // (Item 4: first index and count of the DRAW_INDEX_OFFSET_2 record, never `None`, never the V#'s word 0.)
        assert!(slots.index(INDEX, ARGS).is_ok());
        assert!(slots.resource(&resource(), &spec, false, &[0; 4]).is_ok());
        assert_eq!(*args.borrow(), vec![Some(ARGS)]);
    }

    #[test]
    fn available_reports_the_static_state_by_the_resolvers_name() {
        assert_eq!(available(), Err(ResolveRefusal("rres_native_source_missing")));
    }

    #[test]
    fn the_refuse_all_resolver_refuses_every_call_by_name_and_places_nothing() {
        let mut resolver = RefuseAllResolver;
        let unbuilt = Some(ResolveRefusal("slot_resolver_unbuilt"));
        assert_eq!(RESOLVER_UNBUILT, "slot_resolver_unbuilt");
        assert_eq!(resolver.index(INDEX, ARGS).err(), unbuilt);
        let spec = ResSpec::Buffer { format: 4, dst_sel: 0xfac };
        for pixel in [false, true] {
            assert_eq!(resolver.resource(&resource(), &spec, pixel, &[0; 4]).err(), unbuilt);
        }
        assert!(resolver.finish(&[]).unwrap().is_none(), "nothing was placed: no commit");
    }

    // -- the write set --

    fn target(planes: Option<CheckedPlanes>) -> ProvenTarget {
        let key = ImageKey { base: 0x4000, format: vk::Format::D32_SFLOAT_S8_UINT, width: 64, height: 64, layers: 1, levels: 1, ty3d: false, cube: false };
        let view_key = (key.format, vk::ImageViewType::TYPE_2D, 0, 1, 0, 1, [4u8, 5, 6, 7], 2u8);
        ProvenTarget { key, view_key, mip: 0, layer: 0, planes }
    }

    #[test]
    fn the_write_set_is_the_range_planes_of_the_target_and_nothing_else() {
        let range = |base, len| Plane::Range { base, len };
        let all = CheckedPlanes { depth: range(0x10_0000, 0x4000), stencil: range(0x20_0000, 0x1000), htile: range(0x30_0000, 0x800) };
        assert_eq!(write_set(&target(Some(all))), Ok(vec![(0x10_0000, 0x4000), (0x20_0000, 0x1000), (0x30_0000, 0x800)]));
        // An absent plane (its enable bit proves it off) adds nothing.
        let depth_only = CheckedPlanes { depth: range(0x10_0000, 0x4000), stencil: Plane::Absent, htile: Plane::Absent };
        assert_eq!(write_set(&target(Some(depth_only))), Ok(vec![(0x10_0000, 0x4000)]));
        // No planes, or no depth range, is no proven set (never an empty one).
        assert_eq!(write_set(&target(None)), Err(WRITE_SET_UNPROVEN));
        let no_depth = CheckedPlanes { depth: Plane::Absent, stencil: range(0x20_0000, 0x1000), htile: Plane::Absent };
        assert_eq!(write_set(&target(Some(no_depth))), Err(WRITE_SET_UNPROVEN));
    }

    // -- the end of the walk --

    /// A real R-RES resolver over a Vec arena and a pattern memory: the only way to hold a `Closing`.
    struct Arena { mem: Vec<u8>, used: u64 }

    impl PassBytes for Arena {
        fn reserve(&mut self, len: u64, align: u64) -> Result<(u64, &mut [u8]), SlotRefusal> {
            let start = self.used.next_multiple_of(align.max(1));
            let end = start + len;
            if end > self.mem.len() as u64 { return Err(SlotRefusal("rres_arena_full")); }
            self.used = end;
            Ok((start, &mut self.mem[start as usize..end as usize]))
        }
        fn bytes(&self, offset: u64, len: u64) -> Option<&[u8]> { self.mem.get(offset as usize..(offset + len) as usize) }
        fn buffer(&self) -> vk::Buffer { vk::Buffer::null() }
        fn storage_align(&self) -> u64 { 16 }
        fn max_storage_range(&self) -> u64 { 1 << 20 }
    }

    struct Memory;

    impl GuestWords for Memory {
        fn copy(&mut self, address: u64, out: &mut [u8]) -> Result<(), GuestCopyError> {
            for (i, byte) in out.iter_mut().enumerate() { *byte = (address as u8).wrapping_add(i as u8); }
            Ok(())
        }
        fn forwarded(&mut self, _: u64, _: u32) -> PacketWord { PacketWord::Unknown }
    }

    const BASE: u64 = 0x4_0000_1000;

    /// One draw's index resolved (12 bytes copied from `BASE`), the walk ended with `written` and `streamout`.
    fn ended(written: Result<Vec<(u64, u64)>, &'static str>, streamout: Result<(), &'static str>) -> Result<Option<Closing>, &'static str> {
        let (mut arena, mut memory) = (Arena { mem: vec![0; 4096], used: 0 }, Memory);
        let mut slots = native(&mut arena, &mut memory, CopyStamp::test(1));
        assert!(slots.index(Index { base: BASE, count: 3, width: 4 }, IndexArgs { first: 0, count: 3 }).is_ok());
        finish(slots, &SlotEnd { packets: &[], members: &[], own: &[], written, streamout, refused: Ok(()) })
    }

    #[test]
    fn finish_refuses_a_copied_range_the_pass_writes_and_passes_a_disjoint_one() {
        // The depth plane overlaps the index copy: R-RES's name.
        assert_eq!(ended(Ok(vec![(BASE + 8, 0x4000)]), Ok(())).err(), Some("rres_copy_pass_written"));
        assert!(matches!(ended(Ok(vec![(BASE + 12, 0x4000), (0x10_0000, 16)]), Ok(())), Ok(Some(_))));
        assert!(matches!(ended(Ok(Vec::new()), Ok(())), Ok(Some(_))));
    }

    #[test]
    fn the_write_set_then_streamout_refuse_before_finish_runs() {
        struct Counting(Rc<Cell<u32>>);
        impl SlotResolver for Counting {
            fn index(&mut self, _: Index, _: IndexArgs) -> Result<IndexBinding, ResolveRefusal> { unreachable!() }
            fn resource(&mut self, _: &LoweredResource, _: &ResSpec, _: bool, _: &[u32]) -> Result<(Descriptor, [u32; INFO_DWORDS]), ResolveRefusal> { unreachable!() }
        }
        impl CloseResolver for Counting {
            fn finish(self, _: &[(u64, u64)]) -> Result<Option<Closing>, &'static str> { self.0.set(self.0.get() + 1); Ok(None) }
        }
        let calls = Rc::new(Cell::new(0));
        let end = |written, streamout| SlotEnd { packets: &[], members: &[], own: &[], written, streamout, refused: Ok(()) };
        // Streamout unproven (the path's only answer today): finish never runs.
        let unproven = end(Ok(Vec::new()), Err(STREAMOUT_UNPROVEN));
        assert_eq!(STREAMOUT_UNPROVEN, "slot_streamout_unproven");
        assert_eq!(finish(Counting(Rc::clone(&calls)), &unproven).err(), Some("slot_streamout_unproven"));
        // An unknown write set is named first.
        let both = end(Err(WRITE_SET_UNPROVEN), Err(STREAMOUT_UNPROVEN));
        assert_eq!(finish(Counting(Rc::clone(&calls)), &both).err(), Some("slot_write_set_unproven"));
        assert_eq!(calls.get(), 0);
        // Proven off and a proven set: finish runs once.
        assert!(finish(Counting(Rc::clone(&calls)), &end(Ok(Vec::new()), Ok(()))).is_ok());
        assert_eq!(calls.get(), 1);
        // A resolver of the walk that is handed the set sees the very ranges.
        let script = Script::new(Ok(()), Ok(()));
        let seen = Rc::clone(&script.written);
        assert_eq!(finish(CloseSlots::new(script), &end(Ok(vec![(1, 2), (3, 4)]), Ok(()))).err(), Some("script_finish"));
        assert_eq!(*seen.borrow(), Some(vec![(1, 2), (3, 4)]));
        // A span that could not be listed is named before anything else, by the veto's own name, and finish never runs.
        let vetoed = SlotEnd { refused: Err("clip_stamp_writes_unknown"), ..end(Err(WRITE_SET_UNPROVEN), Err(STREAMOUT_UNPROVEN)) };
        assert_eq!(finish(Counting(Rc::clone(&calls)), &vetoed).err(), Some("clip_stamp_writes_unknown"));
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn the_commit_runs_settle_then_reread_then_batch_and_stops_at_the_first_refusal() {
        let order = RefCell::new(Vec::new());
        let run = |settle: Result<(), &'static str>, reread: Result<(), SlotRefusal>, batch: Result<(), &'static str>| {
            order.borrow_mut().clear();
            let closing = ended(Ok(Vec::new()), Ok(())).unwrap();
            commit(closing,
                |copied| {
                    assert_eq!(copied.reads, &[(BASE, 12)], "the settle sees the copied guest range");
                    assert_eq!(copied.stamp, Some(CopyStamp::test(1)), "and the stamp the resolver was built with");
                    order.borrow_mut().push("settle");
                    settle
                },
                |copied| { assert_eq!(copied.len(), 1); order.borrow_mut().push("reread"); reread },
                || { order.borrow_mut().push("batch"); batch })
        };
        assert_eq!(run(Ok(()), Ok(()), Ok(())), Ok(()));
        assert_eq!(*order.borrow(), ["settle", "reread", "batch"]);
        // R-RES's and the settle's own names pass through, and nothing after the refusal runs.
        assert_eq!(run(Err("rres_settle_in_span_writer"), Ok(()), Ok(())), Err("rres_settle_in_span_writer"));
        assert_eq!(*order.borrow(), ["settle"]);
        assert_eq!(run(Ok(()), Err(SlotRefusal("rres_reread_moved")), Ok(())), Err("rres_reread_moved"));
        assert_eq!(*order.borrow(), ["settle", "reread"]);
        assert_eq!(run(Ok(()), Ok(()), Err("rres_arena_batch_moved")), Err("rres_arena_batch_moved"));
        assert_eq!(*order.borrow(), ["settle", "reread", "batch"]);
        // A resolver that placed nothing has nothing to commit: no closure runs.
        let untouched = Cell::new(0);
        assert_eq!(commit(None, |_| { untouched.set(1); Ok(()) }, |_| { untouched.set(2); Ok(()) }, || { untouched.set(3); Ok(()) }), Ok(()));
        assert_eq!(untouched.get(), 0);
    }
}
