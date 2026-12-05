//! The close's resolver: R-RES's slot resolver (`rres_slot::RresSlots`) behind the lowering's `SlotResolver` and the
//! close's `CloseResolver`.
//!
//! `NativeSlots` is the shape R-RES's resolver has (`resolve_index`, `resolve_resource` with the store's spec, named
//! refusals); `CloseSlots` adapts it. R-RES's names pass through unchanged (`rres_native_source_missing`,
//! `rres_index_width`, ...), as `ResolveRefusal`, which the lowering reports under that name.
//!
//! A resolver that answers is not yet committed here: `CloseResolver::finish` needs a `PlacementWalk`, which R-RES's
//! resolver does not hand over. An answer is refused `slot_placement_walk_unwired` (never used unplaced); today R-RES
//! answers nothing (it refuses `rres_native_source_missing` for every valid input), so it never comes up.
//!
//! `available` is the bind-time check (cost fix): a static unavailability of the resolver (no native source) refuses
//! at the bind, before the claim and before anything is suppressed, instead of after the whole interval ran
//! suppressed and was replayed. The close still re-checks every call (strict).
#![allow(dead_code)]

use rdna::translate::ResSpec;

use super::whole::CloseResolver;
use crate::gpu::exec::rres::{Placement, PlacementWalk};
use crate::gpu::native_pass::direct::{
    bindings::{Descriptor, INFO_DWORDS},
    depth_slots::{ResolveRefusal, SlotResolver},
    derive::Index,
    plan::LoweredResource,
    walk::IndexBinding,
};

/// An answer R-RES gave that this close cannot commit (no placement walk to commit it with).
pub(in crate::gpu) const WALK_UNWIRED: &str = "slot_placement_walk_unwired";

/// What the close needs of R-RES's resolver. Every refusal is a name R-RES gave.
pub(in crate::gpu) trait NativeSlots {
    fn resolve_index(&mut self, index: Index) -> Result<IndexBinding, &'static str>;
    fn resolve_resource(&mut self, resource: &LoweredResource, spec: &ResSpec, pixel: bool, raw: &[u32])
        -> Result<(Descriptor, [u32; INFO_DWORDS]), &'static str>;
    /// A static unavailability: the name every call refuses under, whatever the pass. Pure and cheap (no allocation).
    fn available(&self) -> Result<(), &'static str>;
}

/// The close's resolver over R-RES's.
pub(in crate::gpu) struct CloseSlots<N> {
    native: N,
}

impl<N: NativeSlots> CloseSlots<N> {
    pub(in crate::gpu) fn new(native: N) -> Self { Self { native } }

    /// The bind-time check: `Err` is the name every call of this resolver would refuse under.
    pub(in crate::gpu) fn available(&self) -> Result<(), ResolveRefusal> { self.native.available().map_err(ResolveRefusal) }
}

impl<N: NativeSlots> SlotResolver for CloseSlots<N> {
    fn index(&mut self, index: Index) -> Result<IndexBinding, ResolveRefusal> {
        self.native.resolve_index(index).map_err(ResolveRefusal).and(Err(ResolveRefusal(WALK_UNWIRED)))
    }

    fn resource(&mut self, resource: &LoweredResource, spec: &ResSpec, pixel: bool, raw: &[u32])
        -> Result<(Descriptor, [u32; INFO_DWORDS]), ResolveRefusal>
    {
        self.native.resolve_resource(resource, spec, pixel, raw).map_err(ResolveRefusal).and(Err(ResolveRefusal(WALK_UNWIRED)))
    }
}

impl<N: NativeSlots> CloseResolver for CloseSlots<N> {
    /// Nothing is placed (an answer is refused above), so there is nothing to commit.
    fn finish(self) -> Option<(PlacementWalk, Vec<Placement>)> { None }
}

/// The resolver production runs: R-RES's `RresSlots`.
pub(in crate::gpu) fn native() -> CloseSlots<super::rres_native::Slots> { CloseSlots::new(super::rres_native::Slots::new()) }

/// A resolver that refuses every call by name and places nothing (a test's stand-in for "no resolver").
#[cfg(test)]
pub(in crate::gpu) const RESOLVER_UNBUILT: &str = "slot_resolver_unbuilt";

#[cfg(test)]
pub(in crate::gpu) struct RefuseAllResolver;

#[cfg(test)]
impl SlotResolver for RefuseAllResolver {
    fn index(&mut self, _: Index) -> Result<IndexBinding, ResolveRefusal> { Err(ResolveRefusal(RESOLVER_UNBUILT)) }

    fn resource(&mut self, _: &LoweredResource, _: &ResSpec, _: bool, _: &[u32]) -> Result<(Descriptor, [u32; INFO_DWORDS]), ResolveRefusal> {
        Err(ResolveRefusal(RESOLVER_UNBUILT))
    }
}

#[cfg(test)]
impl CloseResolver for RefuseAllResolver {
    fn finish(self) -> Option<(PlacementWalk, Vec<Placement>)> { None }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_pass::direct::plan::Kind;

    /// A native resolver with scripted answers.
    struct Script {
        index: Result<(), &'static str>,
        resource: Result<(), &'static str>,
        available: Result<(), &'static str>,
    }

    impl NativeSlots for Script {
        fn resolve_index(&mut self, _: Index) -> Result<IndexBinding, &'static str> {
            self.index.map(|()| IndexBinding { buffer: ash::vk::Buffer::null(), offset: 0, format: ash::vk::IndexType::UINT16 })
        }

        fn resolve_resource(&mut self, _: &LoweredResource, _: &ResSpec, _: bool, _: &[u32]) -> Result<(Descriptor, [u32; INFO_DWORDS]), &'static str> {
            self.resource.map(|()| (Descriptor::Sgpr(0), [0; INFO_DWORDS]))
        }

        fn available(&self) -> Result<(), &'static str> { self.available }
    }

    fn resource() -> LoweredResource {
        LoweredResource { kind: Kind::Buffer, resource: 0, binding: 1, info_dst: 0, written: false, global: Some(false),
            words: Box::new([]), descriptor: Box::new([]) }
    }

    const INDEX: Index = Index { base: 0x4_0010_0000, width: 4, count: 256 };

    #[test]
    fn rres_refusals_pass_through_under_their_own_names() {
        let spec = ResSpec::Buffer { format: 4, dst_sel: 0xfac };
        for name in ["rres_native_source_missing", "rres_index_width", "rres_buffer_unsized", "rres_pixel_words_unread"] {
            let mut slots = CloseSlots::new(Script { index: Err(name), resource: Err(name), available: Ok(()) });
            assert_eq!(slots.index(INDEX).err(), Some(ResolveRefusal(name)));
            for pixel in [false, true] {
                assert_eq!(slots.resource(&resource(), &spec, pixel, &[0; 4]).err(), Some(ResolveRefusal(name)));
            }
        }
    }

    #[test]
    fn an_answer_is_refused_unplaced_and_nothing_is_committed() {
        let spec = ResSpec::Buffer { format: 4, dst_sel: 0xfac };
        let mut slots = CloseSlots::new(Script { index: Ok(()), resource: Ok(()), available: Ok(()) });
        assert_eq!(slots.index(INDEX).err(), Some(ResolveRefusal(WALK_UNWIRED)));
        assert_eq!(slots.resource(&resource(), &spec, false, &[0; 4]).err(), Some(ResolveRefusal(WALK_UNWIRED)));
        assert!(slots.finish().is_none(), "nothing placed: no commit");
    }

    #[test]
    fn available_reports_the_static_state_by_the_resolvers_name() {
        let slots = CloseSlots::new(Script { index: Ok(()), resource: Ok(()), available: Err("rres_native_source_missing") });
        assert_eq!(slots.available(), Err(ResolveRefusal("rres_native_source_missing")));
        assert_eq!(CloseSlots::new(Script { index: Ok(()), resource: Ok(()), available: Ok(()) }).available(), Ok(()));
    }

    #[test]
    fn the_refuse_all_resolver_refuses_every_call_by_name_and_places_nothing() {
        let mut resolver = RefuseAllResolver;
        let unbuilt = Some(ResolveRefusal("slot_resolver_unbuilt"));
        assert_eq!(RESOLVER_UNBUILT, "slot_resolver_unbuilt");
        assert_eq!(resolver.index(INDEX).err(), unbuilt);
        let spec = ResSpec::Buffer { format: 4, dst_sel: 0xfac };
        for pixel in [false, true] {
            assert_eq!(resolver.resource(&resource(), &spec, pixel, &[0; 4]).err(), unbuilt);
        }
        assert!(resolver.finish().is_none(), "nothing was placed: no commit");
    }
}
