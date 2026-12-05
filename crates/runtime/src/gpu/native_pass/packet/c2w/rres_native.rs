//! R-RES's `RresSlots` as the close's `NativeSlots`: names pass through unchanged. Nothing is placed from the fe2
//! mirror or the old image cache; `RresSlots` refuses `rres_native_source_missing` for every input that passes its own
//! checks, and this adapter adds nothing.
#![allow(dead_code)]

use rdna::translate::ResSpec;

use super::close_resolver::NativeSlots;
use crate::gpu::native_pass::direct::{bindings::{Descriptor, INFO_DWORDS}, derive::Index, plan::LoweredResource, walk::IndexBinding};
use crate::gpu::native_pass::rres_slot::{self, RresSlots};

pub(in crate::gpu) struct Slots(RresSlots);

impl Slots {
    pub(in crate::gpu) fn new() -> Self { Self(RresSlots::new()) }
}

/// An input that passes `RresSlots`' own checks: a 2-byte index of one element at a 2-byte aligned base. It reaches the
/// native source, so its answer is the resolver's static state.
const PROBE: Index = Index { base: 2, count: 1, width: 2 };

impl NativeSlots for Slots {
    fn resolve_index(&mut self, index: Index) -> Result<IndexBinding, &'static str> { self.0.resolve_index(index).map_err(|refusal| refusal.0) }

    fn resolve_resource(&mut self, resource: &LoweredResource, spec: &ResSpec, pixel: bool, raw: &[u32])
        -> Result<(Descriptor, [u32; INFO_DWORDS]), &'static str>
    {
        self.0.resolve_resource(resource, Some(spec), pixel, raw).map_err(|refusal| refusal.0)
    }

    /// The static missing-source state: the probe reaches the native source, and refuses `rres_native_source_missing`
    /// while there is none. (A fresh resolver each time: it is empty, so no allocation.)
    fn available(&self) -> Result<(), &'static str> {
        match RresSlots::new().resolve_index(PROBE) {
            Err(refusal) if refusal.0 == rres_slot::NATIVE_SOURCE_MISSING => Err(rres_slot::NATIVE_SOURCE_MISSING),
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_static_missing_source_is_unavailable_by_rress_name_and_inputs_keep_their_names() {
        assert_eq!(Slots::new().available(), Err("rres_native_source_missing"));
        // A bad input is refused by R-RES's own check name, through the adapter.
        let bad = Index { base: 0x1000, count: 3, width: 8 };
        assert_eq!(Slots::new().resolve_index(bad).err(), Some("rres_index_width"));
        let good = Index { base: 0x1000, count: 3, width: 4 };
        assert_eq!(Slots::new().resolve_index(good).err(), Some("rres_native_source_missing"));
    }
}
