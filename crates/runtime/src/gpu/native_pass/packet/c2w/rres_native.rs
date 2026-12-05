//! R-RES's `RresSlots` as the close's `NativeSlots`: names pass through unchanged. The resolver borrows the pass's
//! upload arena (`PassBytes`) and a guest reader (`GuestWords`) for the one walk; it holds no walk, executor or cache
//! handle. Nothing is placed from the fe2 mirror or the old image cache.
//!
//! The close's `SlotResolver::index` carries the draw's own `IndexArgs` (its DRAW_INDEX_OFFSET_2 first index and count),
//! so an index is answered or refused by R-RES's own names. An image or sampler refuses `rres_native_source_missing`.
//! `finish` hands R-RES's `finish` the write set; the `Closing` it returns is committed by `close_resolver::commit`.
#![allow(dead_code)]

use rdna::translate::ResSpec;

use super::close_resolver::NativeSlots;
use crate::gpu::native_pass::direct::{
    bindings::{Descriptor, GuestWords, INFO_DWORDS},
    derive::Index,
    plan::{Kind, LoweredResource},
    walk::IndexBinding,
};
use crate::gpu::native_pass::rres_settle::CopyStamp;
use crate::gpu::native_pass::rres_slot::{self, Closing, IndexArgs, PassBytes, RresSlots, SlotRefusal};
use crate::gpu::forward::PacketWord;
use crate::mem::GuestCopyError;

pub(in crate::gpu) struct Slots<'a>(RresSlots<'a>);

impl<'a> Slots<'a> {
    /// The resolver of a pass's close, holding the copy stamp of its settle.
    pub(in crate::gpu) fn new(bytes: &'a mut dyn PassBytes, mem: &'a mut dyn GuestWords, stamp: CopyStamp) -> Self {
        Self(RresSlots::with_stamp(bytes, mem, stamp))
    }
}

impl NativeSlots for Slots<'_> {
    fn resolve_index(&mut self, index: Index, args: Option<IndexArgs>) -> Result<IndexBinding, &'static str> {
        self.0.resolve_index(index, args).map_err(|refusal| refusal.0)
    }

    fn resolve_resource(&mut self, resource: &LoweredResource, spec: &ResSpec, pixel: bool, raw: &[u32])
        -> Result<(Descriptor, [u32; INFO_DWORDS]), &'static str>
    {
        self.0.resolve_resource(resource, Some(spec), pixel, raw).map_err(|refusal| refusal.0)
    }

    fn finish(self, written: &[(u64, u64)]) -> Result<Closing, &'static str> {
        self.0.finish(written).map_err(|refusal| refusal.0)
    }
}

/// A resolver with no arena and no memory: it only gets as far as the checks that need neither.
struct Nothing;

impl PassBytes for Nothing {
    fn reserve(&mut self, _: u64, _: u64) -> Result<(u64, &mut [u8]), SlotRefusal> { Err(SlotRefusal("rres_arena_unbuilt")) }
    fn bytes(&self, _: u64, _: u64) -> Option<&[u8]> { None }
    fn buffer(&self) -> ash::vk::Buffer { ash::vk::Buffer::null() }
    fn storage_align(&self) -> u64 { 0 }
    fn max_storage_range(&self) -> u64 { 0 }
}

impl GuestWords for Nothing {
    fn copy(&mut self, _: u64, _: &mut [u8]) -> Result<(), GuestCopyError> { Err(GuestCopyError::Fault) }
    fn forwarded(&mut self, _: u64, _: u32) -> PacketWord { PacketWord::Unknown }
}

/// The static missing-source state (cost fix: refused at the bind, with nothing suppressed). A sampler passes every
/// input check of `RresSlots` and then reaches the native source, so its answer is the resolver's own state: it refuses
/// `rres_native_source_missing` while no image or sampler can be answered. It needs no arena and no guest memory.
pub(in crate::gpu) fn available() -> Result<(), &'static str> {
    let sampler = LoweredResource {
        kind: Kind::Sampler { compare: false }, resource: 0, binding: 0, info_dst: 0, written: false, global: None,
        words: Box::new([]), descriptor: Box::new([]),
    };
    let (mut bytes, mut mem) = (Nothing, Nothing);
    match RresSlots::new(&mut bytes, &mut mem).resolve_resource(&sampler, Some(&ResSpec::Sampler), false, &[0; 4]) {
        Err(refusal) if refusal.0 == rres_slot::NATIVE_SOURCE_MISSING => Err(rres_slot::NATIVE_SOURCE_MISSING),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Vec-backed arena and a pattern memory: enough to reach every refusal the adapter passes through.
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
        fn buffer(&self) -> ash::vk::Buffer { ash::vk::Buffer::null() }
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

    #[test]
    fn the_static_missing_source_is_unavailable_by_rress_name_and_inputs_keep_their_names() {
        assert_eq!(available(), Err("rres_native_source_missing"));
        let (mut arena, mut memory) = (Arena { mem: vec![0; 4096], used: 0 }, Memory);
        let mut slots = Slots::new(&mut arena, &mut memory, CopyStamp::test(1));
        // A bad input is refused by R-RES's own check name, through the adapter.
        let bad = Index { base: 0x1000, count: 3, width: 8 };
        assert_eq!(slots.resolve_index(bad, None).err(), Some("rres_index_width"));
        // An index without its args refuses by name, before anything is copied.
        let good = Index { base: 0x1000, count: 3, width: 4 };
        assert_eq!(slots.resolve_index(good, None).err(), Some("rres_index_args_unread"));
        assert_eq!(arena.used, 0);
    }

    #[test]
    fn a_resolver_with_no_stamp_copies_nothing_and_the_adapter_keeps_the_name() {
        let (mut arena, mut memory) = (Arena { mem: vec![0; 4096], used: 0 }, Memory);
        let mut slots = Slots(RresSlots::new(&mut arena, &mut memory));
        let good = Index { base: 0x4_0000_1000, count: 3, width: 4 };
        assert_eq!(slots.resolve_index(good, Some(IndexArgs { first: 0, count: 3 })).err(), Some("rres_copy_epoch_missing"));
        assert_eq!(arena.used, 0);
    }

    #[test]
    fn an_index_with_its_args_is_answered_from_the_arena() {
        let (mut arena, mut memory) = (Arena { mem: vec![0; 4096], used: 0 }, Memory);
        let mut slots = Slots::new(&mut arena, &mut memory, CopyStamp::test(1));
        let good = Index { base: 0x4_0000_1000, count: 3, width: 4 };
        let args = Some(IndexArgs { first: 0, count: 3 });
        assert!(slots.resolve_index(good, args).is_ok());
        assert_eq!(arena.used, 12);
    }
}
