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
