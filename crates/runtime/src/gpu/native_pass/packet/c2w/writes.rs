//! Adapt KM's confirmed, same-epoch draws to 7B's reusable write facts.

use std::sync::Arc;

use crate::gpu::native_pass::clip::stamp::reach::{DrawKey, DrawWrites, FillRefusal, STAGES, WriteFacts};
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

/// The pair's immutable lowering. Tests answer with their own (there is no store in a unit test).
fn lowered_of(handle: u16) -> Option<Result<&'static Lowered, crate::gpu::native_pass::direct::part::Refusal>> {
    #[cfg(test)]
    if let Some(lowered) = TEST_LOWERED.with(std::cell::Cell::get) { return Some(Ok(lowered)); }
    store_client::plan::lowered(handle)
}

#[cfg(test)]
thread_local! {
    static TEST_LOWERED: std::cell::Cell<Option<&'static Lowered>> = const { std::cell::Cell::new(None) };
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

        let lowered = lowered_of(record.pair.handle).and_then(Result::ok).ok_or(unknown)?;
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

    fn fill_checked(&self, key: &DrawKey, epoch: u64, out: &mut DrawWrites) -> Result<(), FillRefusal> {
        self.fill_confirmed(key, epoch, out).map_err(|refusal| match refusal {
            Refusal::ShaderWriteUnknown => FillRefusal::Unknown,
            Refusal::BindingRangeUnproven => FillRefusal::BindingRange,
        })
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

    use super::super::targets::{TargetKind, Targets};
    use crate::gpu::native_pass::packet::keymap::{BindingsProof, IssueRecord};

    const EPOCH: u64 = 9;

    fn key() -> DrawKey { DrawKey { packet: 0x1000, sequence: 3, entry: 1, ordinal: 2, ..DrawKey::default() } }

    /// A map with `key()` published as a confirmed vertex-only issue that writes `targets`, and a lowering the
    /// provider finds for any handle.
    fn confirmed(lowered: Lowered, targets: &[(TargetKind, std::ops::Range<u64>)]) -> (Arc<KeyMap<KeyMapRecord>>, Arc<dyn WriteFacts>) {
        TEST_LOWERED.with(|slot| slot.set(Some(Box::leak(Box::new(lowered)))));
        let map = KeyMap::arm(EPOCH).unwrap();
        let ticket = map.reserve(EPOCH, Some(key())).unwrap().ticket();
        let record = IssueRecord {
            pair: pair(None), vs_generation: 1, ps_generation: None, stages: VS,
            bindings_proof: BindingsProof { producer: 0, encoder: 0, serial: 0, words: Arc::from([]) },
            targets: Targets::fixture(targets),
        };
        ticket.finish(&Ok(record)).unwrap();
        let facts = provider(true, EPOCH, &map).unwrap();
        (map, facts)
    }

    fn fill_of(facts: &Arc<dyn WriteFacts>, key: DrawKey) -> Option<DrawWrites> {
        let mut out = DrawWrites::default();
        facts.fill(&key, EPOCH, &mut out).then_some(out)
    }

    #[test]
    fn ba_a_confirmed_draw_fills_its_targets_and_no_address_stores() {
        let (_map, facts) = confirmed(NativeStore::p7_fixture_lowering(0, VERSION), &[(TargetKind::Color, 0x1000..0x2000)]);
        let out = fill_of(&facts, key()).unwrap();
        assert_eq!(out.targets, vec![0x1000..0x2000]);
        assert!(out.no_address_stores && out.bindings.is_empty());
    }

    #[test]
    fn ba_an_unproven_binding_range_fills_nothing() {
        let mut lowered = NativeStore::p7_fixture_lowering(0, VERSION);
        lowered.vertex.bound_slots = Some(1 << 63);
        let (_map, facts) = confirmed(lowered, &[(TargetKind::Color, 0x1000..0x2000)]);
        assert_eq!(fill_of(&facts, key()), None);
        let mut out = DrawWrites::default();
        assert_eq!(facts.fill_checked(&key(), EPOCH, &mut out), Err(FillRefusal::BindingRange));
        assert_eq!(facts.fill_checked(&DrawKey { ordinal: 3, ..key() }, EPOCH, &mut out), Err(FillRefusal::Unknown));
    }

    #[test]
    fn ba_the_whole_key_must_match_a_confirmed_record() {
        let (_map, facts) = confirmed(NativeStore::p7_fixture_lowering(0, VERSION), &[(TargetKind::Color, 0x1000..0x2000)]);
        let mut caller = key();
        caller.depth = 1;
        caller.callers[0] = 0x500;
        for other in [DrawKey { ordinal: 3, ..key() }, DrawKey { sequence: 4, ..key() }, DrawKey { entry: 2, ..key() },
            DrawKey { packet: 0x1004, ..key() }, caller]
        {
            assert_eq!(fill_of(&facts, other), None, "{other:?}");
        }
    }

    #[test]
    fn ba_a_pending_or_stale_record_fills_nothing() {
        TEST_LOWERED.with(|slot| slot.set(Some(Box::leak(Box::new(NativeStore::p7_fixture_lowering(0, VERSION))))));
        let map = KeyMap::arm(EPOCH).unwrap();
        let _reservation = map.reserve(EPOCH, Some(key())).unwrap();
        let facts = provider(true, EPOCH, &map).unwrap();
        assert_eq!(fill_of(&facts, key()), None, "reserved, not published");
        let (map, facts) = confirmed(NativeStore::p7_fixture_lowering(0, VERSION), &[]);
        map.invalidate();
        assert_eq!(fill_of(&facts, key()), None);
    }

    use crate::gpu::native_pass::clip::stamp::reach::{Reach, reach_of};

    fn reach_for(facts: Arc<dyn WriteFacts>, key: DrawKey, reread: std::ops::Range<u64>) -> Reach {
        reach_of(facts, &|visit| { visit(Some(key)); }, &|| vec![reread.clone()])
    }

    #[test]
    fn ba_7b36_a_confirmed_draw_that_overlaps_nothing_is_proven_none() {
        let (_map, facts) = confirmed(NativeStore::p7_fixture_lowering(0, VERSION), &[(TargetKind::Color, 0x1000..0x2000)]);
        assert_eq!(reach_for(facts, key(), 0x8000..0x8100), Reach::ProvenNone);
    }

    #[test]
    fn ba_7b36_a_confirmed_target_over_what_is_reread_is_unknown() {
        let (_map, facts) = confirmed(NativeStore::p7_fixture_lowering(0, VERSION), &[(TargetKind::Color, 0x1000..0x2000)]);
        assert_eq!(reach_for(facts, key(), 0x1800..0x1900), Reach::Unknown);
    }

    #[test]
    fn ba_7b36_an_unproven_binding_range_is_its_own_refusal() {
        let mut lowered = NativeStore::p7_fixture_lowering(0, VERSION);
        lowered.vertex.bound_slots = Some(1 << 63);
        let (_map, facts) = confirmed(lowered, &[(TargetKind::Color, 0x1000..0x2000)]);
        assert_eq!(reach_for(facts, key(), 0x8000..0x8100), Reach::BindingRangeUnproven);
    }

    #[test]
    fn ba_7b36_the_whole_key_must_match_a_confirmed_record() {
        let (_map, facts) = confirmed(NativeStore::p7_fixture_lowering(0, VERSION), &[(TargetKind::Color, 0x1000..0x2000)]);
        let mut caller = key();
        caller.depth = 1;
        caller.callers[0] = 0x500;
        for other in [DrawKey { ordinal: 3, ..key() }, DrawKey { sequence: 4, ..key() }, DrawKey { entry: 2, ..key() },
            DrawKey { packet: 0x1004, ..key() }, caller]
        {
            assert_eq!(reach_for(Arc::clone(&facts), other, 0x8000..0x8100), Reach::Unknown, "{other:?}");
        }
    }

    #[test]
    fn ba_7b36_a_pending_or_stale_record_is_unknown() {
        TEST_LOWERED.with(|slot| slot.set(Some(Box::leak(Box::new(NativeStore::p7_fixture_lowering(0, VERSION))))));
        let map = KeyMap::arm(EPOCH).unwrap();
        let _reservation = map.reserve(EPOCH, Some(key())).unwrap();
        let facts = provider(true, EPOCH, &map).unwrap();
        assert_eq!(reach_for(Arc::clone(&facts), key(), 0x8000..0x8100), Reach::Unknown, "reserved, not published");
        let (map, facts) = confirmed(NativeStore::p7_fixture_lowering(0, VERSION), &[]);
        map.invalidate();
        assert_eq!(reach_for(facts, key(), 0x8000..0x8100), Reach::Unknown);
    }
}
