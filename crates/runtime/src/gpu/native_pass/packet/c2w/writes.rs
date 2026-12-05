//! Adapt KM's confirmed, same-epoch draws to 7B's reusable write facts.

use std::sync::Arc;

use crate::gpu::native_pass::clip::stamp::reach::{DrawKey, DrawWrites, STAGES, WriteFacts};
use crate::gpu::native_pass::direct::{plan::Lowered, store_client::{self, SealedPair}};

use super::{KeyMapRecord, keymap::{KeyMap, PS, VS}};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Refusal {
    ShaderWriteUnknown,
    BindingRangeUnproven,
}

impl Refusal {
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::ShaderWriteUnknown => "shader_write_unknown",
            Self::BindingRangeUnproven => "binding_range_unproven",
        }
    }
}

/// The sealed pair proves which stages issued. Its immutable lowering must
/// prove both the binding masks and the memory effects of every such stage.
pub(super) fn empty_bindings(pair: SealedPair, lowered: &Lowered) -> Result<[u64; STAGES], Refusal> {
    if lowered.pixel.as_ref().map(|(_, word)| *word) != pair.ps.map(|_| pair.ps_word) {
        return Err(Refusal::ShaderWriteUnknown);
    }
    let bits = lowered.binding_write_masks().ok_or(Refusal::ShaderWriteUnknown)?;
    if bits != [0; STAGES] { return Err(Refusal::BindingRangeUnproven); }
    if !lowered.scans_prove_no_memory_stores() { return Err(Refusal::ShaderWriteUnknown); }
    Ok(bits)
}

struct Provider {
    epoch: u64,
    map: Arc<KeyMap<KeyMapRecord>>,
}

pub(super) fn provider(
    armed: bool, epoch: u64, map: &Arc<KeyMap<KeyMapRecord>>,
) -> Option<Arc<dyn WriteFacts>> {
    (armed && map.is_current(epoch)).then(|| {
        Arc::new(Provider { epoch, map: Arc::clone(map) }) as Arc<dyn WriteFacts>
    })
}

impl Provider {
    fn fill_confirmed(&self, key: &DrawKey, epoch: u64, out: &mut DrawWrites) -> Result<(), Refusal> {
        let unknown = Refusal::ShaderWriteUnknown;
        if epoch != self.epoch { return Err(unknown); }
        let record = self.map.lookup(epoch, key).map_err(|_| unknown)?;
        let issued = VS | if record.pair.ps.is_some() { PS } else { 0 };
        if record.stages != issued || !record.targets.complete() { return Err(unknown); }

        let lowered = store_client::plan::lowered(record.pair.handle).and_then(Result::ok).ok_or(unknown)?;
        let bits = empty_bindings(record.pair, lowered)?;
        if !self.map.is_current(epoch) { return Err(unknown); }
        out.write_bits = bits;
        out.bindings.clear();
        out.targets.clear();
        out.targets.extend(record.targets.intervals().map(|(_, range)| range));
        out.no_address_stores = true;
        self.map.is_current(epoch).then_some(()).ok_or(unknown)
    }
}

impl WriteFacts for Provider {
    fn epoch(&self) -> u64 {
        if self.map.is_current(self.epoch) { self.epoch } else { 0 }
    }

    fn fill(&self, key: &DrawKey, epoch: u64, out: &mut DrawWrites) -> bool {
        self.fill_confirmed(key, epoch, out).is_ok()
    }

    fn complete_through(&self, _queue: u32) -> u64 { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_pass::direct::{
        store::{kinds::{BUFFER_STORE, IMAGE_STORE, VERSION}, startup::NativeStore},
        store_client::StageReceipt,
    };

    const VS_RECEIPT: StageReceipt = StageReceipt {
        address_slot: 1,
        version_index: std::num::NonZeroU16::MIN,
    };

    fn pair(ps_word: Option<u32>) -> SealedPair {
        SealedPair { handle: 0, vs: VS_RECEIPT, ps: ps_word.map(|_| VS_RECEIPT), ps_word: ps_word.unwrap_or(0) }
    }

    #[test]
    fn ba_empty_bindings_pass_for_every_issued_stage() {
        let mut lowered = NativeStore::p7_fixture_lowering(0, VERSION);
        assert_eq!(empty_bindings(pair(None), &lowered), Ok([0; STAGES]));
        lowered.pixel = Some((NativeStore::p7_fixture_lowering(0, VERSION).vertex, 0x40));
        assert_eq!(empty_bindings(pair(Some(0x40)), &lowered), Ok([0; STAGES]));
        assert_eq!(empty_bindings(pair(None), &lowered), Err(Refusal::ShaderWriteUnknown));
    }

    #[test]
    fn ba_a_scanned_store_or_missing_scan_refuses_zero_masks() {
        let mut lowered = NativeStore::p7_fixture_lowering(0, VERSION);
        for (store, version) in [(BUFFER_STORE, VERSION), (IMAGE_STORE, VERSION), (0, VERSION + 1)] {
            let pixel = NativeStore::p7_fixture_lowering(store, version).vertex;
            lowered.pixel = Some((pixel, 0x40));
            assert_eq!(lowered.binding_write_masks(), Some([0; STAGES]));
            assert_eq!(empty_bindings(pair(Some(0x40)), &lowered).unwrap_err().name(), "shader_write_unknown");
        }
    }

    #[test]
    fn ba_a_nonzero_mask_needs_a_binding_range() {
        let mut lowered = NativeStore::p7_fixture_lowering(0, VERSION);
        lowered.vertex.bound_slots = Some(1 << 63);
        assert_eq!(empty_bindings(pair(None), &lowered).unwrap_err().name(), "binding_range_unproven");
    }

    #[test]
    fn ba_off_does_not_retain_the_map_and_stale_providers_refuse() {
        let map = KeyMap::arm(7).unwrap();
        assert!(provider(false, 7, &map).is_none());
        assert_eq!(Arc::strong_count(&map), 1);
        assert!(provider(true, 8, &map).is_none());

        let provider = provider(true, 7, &map).unwrap();
        let key = DrawKey { packet: 0x1000, sequence: 1, ..DrawKey::default() };
        let mut out = DrawWrites::default();
        assert_eq!(provider.epoch(), 7);
        assert!(!provider.fill(&key, 8, &mut out));
        assert!(!provider.fill(&key, 7, &mut out));
        assert_eq!(out, DrawWrites::default());

        map.invalidate();
        assert_eq!(provider.epoch(), 0);
        assert!(!provider.fill(&key, 7, &mut out));
        for queue in [0, 3, crate::gpu::GFX] {
            assert_eq!(provider.complete_through(queue), 0);
        }
    }
}
