//! Adapt KM's confirmed, same-epoch draws to 7B's reusable write facts.

use std::sync::Arc;

use crate::gpu::native_pass::clip::stamp::reach::{DrawKey, DrawWrites, FillRefusal, Peek as Peeking, STAGES, WriteFacts};
use crate::gpu::native_pass::direct::{plan::Lowered, store_client::{self, SealedPair}};

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{KeyMapRecord, keymap::{KeyMap, KmRefusal, Peeked, PS, VS}};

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

/// The lookups that answered no record, by the key map's own reason (`KmRefusal::ALL` order). Each such lookup is answered
/// `shader_write_unknown` (7B's name, no new one): this says why the map had none. Armed only, one relaxed add on the
/// refused path.
static UNKNOWN_BY_REASON: [AtomicU64; KmRefusal::ALL.len()] = [const { AtomicU64::new(0) }; KmRefusal::ALL.len()];

fn count_unknown(reason: KmRefusal) {
    if let Some(at) = KmRefusal::ALL.iter().position(|&each| each == reason) { UNKNOWN_BY_REASON[at].fetch_add(1, Relaxed); }
}

/// (reason, lookups that answered `shader_write_unknown` for it), the nonzero ones.
pub(super) fn unknown_counts() -> Vec<(&'static str, u64)> {
    KmRefusal::ALL.iter().zip(&UNKNOWN_BY_REASON)
        .filter_map(|(reason, count)| Some((reason.name(), count.load(Relaxed))).filter(|(_, count)| *count != 0)).collect()
}

pub(super) fn reset_unknown_counts() { for count in &UNKNOWN_BY_REASON { count.store(0, Relaxed); } }

/// What a read that must not close a slot found (`Provider::peek`).
#[derive(Debug, Eq, PartialEq)]
pub(super) enum Peek {
    /// The confirmed facts, written to `out`.
    Facts,
    /// The record is still to be published (its batch has not settled): the caller defers it, never credits it.
    Pending,
    /// No usable facts, by the same refusal `fill_checked` gives.
    Refused(FillRefusal),
}

impl Provider {
    fn fill_confirmed(&self, key: &DrawKey, epoch: u64, out: &mut DrawWrites) -> Result<(), Refusal> {
        let unknown = Refusal::ShaderWriteUnknown;
        if epoch != self.epoch { return Err(unknown); }
        let record = match self.map.lookup(epoch, key) {
            Ok(record) => record,
            Err(reason) => { count_unknown(reason); return Err(unknown); }
        };
        self.facts_of(record, epoch, out)
    }

    /// What the confirmed `record` writes, checked against its sealed pair's lowering. The same body for the final read
    /// and for `peek`.
    fn facts_of(&self, record: &KeyMapRecord, epoch: u64, out: &mut DrawWrites) -> Result<(), Refusal> {
        let unknown = Refusal::ShaderWriteUnknown;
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

    /// `fill_checked` for a reader that is not final: the slot is read, never closed. A pending slot is `Pending` (7B's
    /// `WriteFacts::peek` defers it to the credit's own `at`), anything refused or unknown is `Refused`. Counts nothing.
    pub(super) fn peek(&self, key: &DrawKey, epoch: u64, out: &mut DrawWrites) -> Peek {
        if epoch != self.epoch { return Peek::Refused(FillRefusal::Unknown); }
        match self.map.peek(epoch, key) {
            Peeked::Pending => Peek::Pending,
            Peeked::Refused(_) => Peek::Refused(FillRefusal::Unknown),
            Peeked::Ready(record) => match self.facts_of(record, epoch, out) {
                Ok(()) => Peek::Facts,
                Err(refusal) => Peek::Refused(fill_refusal(refusal)),
            },
        }
    }
}

fn fill_refusal(refusal: Refusal) -> FillRefusal {
    match refusal {
        Refusal::ShaderWriteUnknown => FillRefusal::Unknown,
        Refusal::BindingRangeUnproven => FillRefusal::BindingRange,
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
        self.fill_confirmed(key, epoch, out).map_err(fill_refusal)
    }

    /// The credit's precheck read (7B's `WriteFacts::peek`): `Provider::peek`, a pure load. No compare-and-swap, no counter
    /// and no state a later `fill` reads: a pending slot stays pending and is deferred to the credit's own `at`. Whatever
    /// `Provider::peek` refuses (an unknown key, a stale epoch, an unproven binding range) is `Unknown` here: 7B's `Peek`
    /// has no binding-range answer, so the precheck names it `shader_write_unknown` where the final read would name it.
    fn peek(&self, key: &DrawKey, epoch: u64, out: &mut DrawWrites) -> Peeking {
        match Provider::peek(self, key, epoch, out) {
            Peek::Facts => Peeking::Facts,
            Peek::Pending => Peeking::Pending,
            Peek::Refused(_) => Peeking::Unknown,
        }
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
        let _g = super::super::whole::quiet();
        let (_map, facts) = confirmed(NativeStore::p7_fixture_lowering(0, VERSION), &[(TargetKind::Color, 0x1000..0x2000)]);
        assert_eq!(reach_for(facts, key(), 0x8000..0x8100), Reach::ProvenNone);
    }

    #[test]
    fn ba_7b36_a_confirmed_target_over_what_is_reread_is_unknown() {
        let _g = super::super::whole::quiet();
        let (_map, facts) = confirmed(NativeStore::p7_fixture_lowering(0, VERSION), &[(TargetKind::Color, 0x1000..0x2000)]);
        assert_eq!(reach_for(facts, key(), 0x1800..0x1900), Reach::Unknown);
    }

    #[test]
    fn ba_7b36_an_unproven_binding_range_is_its_own_refusal() {
        let _g = super::super::whole::quiet();
        let mut lowered = NativeStore::p7_fixture_lowering(0, VERSION);
        lowered.vertex.bound_slots = Some(1 << 63);
        let (_map, facts) = confirmed(lowered, &[(TargetKind::Color, 0x1000..0x2000)]);
        assert_eq!(reach_for(facts, key(), 0x8000..0x8100), Reach::BindingRangeUnproven);
    }

    #[test]
    fn ba_7b36_the_whole_key_must_match_a_confirmed_record() {
        let _g = super::super::whole::quiet();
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
        let _g = super::super::whole::quiet();
        TEST_LOWERED.with(|slot| slot.set(Some(Box::leak(Box::new(NativeStore::p7_fixture_lowering(0, VERSION))))));
        let map = KeyMap::arm(EPOCH).unwrap();
        let _reservation = map.reserve(EPOCH, Some(key())).unwrap();
        let facts = provider(true, EPOCH, &map).unwrap();
        assert_eq!(reach_for(Arc::clone(&facts), key(), 0x8000..0x8100), Reach::Unknown, "reserved, not published");
        let (map, facts) = confirmed(NativeStore::p7_fixture_lowering(0, VERSION), &[]);
        map.invalidate();
        assert_eq!(reach_for(facts, key(), 0x8000..0x8100), Reach::Unknown);
    }

    // -- peek and the keymap reason of a lookup that answered no record --

    fn concrete(map: &Arc<KeyMap<KeyMapRecord>>) -> Provider { Provider { epoch: EPOCH, map: Arc::clone(map) } }

    fn record(targets: &[(TargetKind, std::ops::Range<u64>)]) -> IssueRecord<Targets> {
        IssueRecord {
            pair: pair(None), vs_generation: 1, ps_generation: None, stages: VS,
            bindings_proof: BindingsProof { producer: 0, encoder: 0, serial: 0, words: Arc::from([]) },
            targets: Targets::fixture(targets),
        }
    }

    #[test]
    fn a_peek_of_a_pending_slot_defers_it_and_leaves_it_to_be_published() {
        let _g = super::super::whole::quiet();
        TEST_LOWERED.with(|slot| slot.set(Some(Box::leak(Box::new(NativeStore::p7_fixture_lowering(0, VERSION))))));
        let map = KeyMap::arm(EPOCH).unwrap();
        let reservation = map.reserve(EPOCH, Some(key())).unwrap();
        let provider = concrete(&map);
        let mut out = DrawWrites::default();
        assert_eq!(provider.peek(&key(), EPOCH, &mut out), Peek::Pending);
        assert_eq!(provider.peek(&key(), EPOCH, &mut out), Peek::Pending, "a second peek still finds it pending");
        // No CAS: the slot was not closed, so the record still publishes at its settle, and then a peek reads it.
        assert_eq!(reservation.ticket().finish(&Ok(record(&[(TargetKind::Depth, 0x4000..0x5000)]))), Ok(()));
        assert_eq!(provider.peek(&key(), EPOCH, &mut out), Peek::Facts);
        assert_eq!(out.targets, vec![0x4000..0x5000]);
        assert!(out.no_address_stores);
        assert_eq!(unknown_counts(), Vec::<(&str, u64)>::new(), "a peek counts nothing");
        assert_eq!(map.refusal_count(KmRefusal::IssueFactsUnproven), 0, "and closes nothing");
    }

    #[test]
    fn a_peek_refuses_what_the_final_read_refuses_by_the_same_name() {
        let _g = super::super::whole::quiet();
        let mut out = DrawWrites::default();
        // Another epoch, an unreserved key and a stale map.
        let (map, _) = confirmed(NativeStore::p7_fixture_lowering(0, VERSION), &[(TargetKind::Color, 0x1000..0x2000)]);
        let provider = concrete(&map);
        assert_eq!(provider.peek(&key(), EPOCH + 1, &mut out), Peek::Refused(FillRefusal::Unknown));
        assert_eq!(provider.peek(&DrawKey { ordinal: 9, ..key() }, EPOCH, &mut out), Peek::Refused(FillRefusal::Unknown));
        assert_eq!(provider.peek(&key(), EPOCH, &mut out), Peek::Facts);
        // An unproven binding range keeps its own name.
        let mut lowered = NativeStore::p7_fixture_lowering(0, VERSION);
        lowered.vertex.bound_slots = Some(1 << 63);
        let (map, _) = confirmed(lowered, &[(TargetKind::Color, 0x1000..0x2000)]);
        assert_eq!(concrete(&map).peek(&key(), EPOCH, &mut out), Peek::Refused(FillRefusal::BindingRange));
        map.invalidate();
        assert_eq!(concrete(&map).peek(&key(), EPOCH, &mut out), Peek::Refused(FillRefusal::Unknown));
        assert_eq!(unknown_counts(), Vec::<(&str, u64)>::new(), "no peek counted a reason");
    }

    #[test]
    fn the_write_facts_peek_answers_facts_pending_and_unknown_and_has_no_side_effect() {
        let _g = super::super::whole::quiet();
        TEST_LOWERED.with(|slot| slot.set(Some(Box::leak(Box::new(NativeStore::p7_fixture_lowering(0, VERSION))))));
        let map = KeyMap::arm(EPOCH).unwrap();
        let reservation = map.reserve(EPOCH, Some(key())).unwrap();
        let facts = provider(true, EPOCH, &map).unwrap();
        let mut out = DrawWrites::default();
        reset_unknown_counts();
        // Pending (twice: a peek closes nothing), and the slot is still publishable and then final-readable.
        assert_eq!(facts.peek(&key(), EPOCH, &mut out), Peeking::Pending);
        assert_eq!(facts.peek(&key(), EPOCH, &mut out), Peeking::Pending);
        assert_eq!(map.refusal_count(KmRefusal::IssueFactsUnproven), 0);
        assert_eq!(reservation.ticket().finish(&Ok(record(&[(TargetKind::Depth, 0x4000..0x5000)]))), Ok(()));
        // Facts: the same writes the final read gives, with the final read still working after any number of peeks.
        assert_eq!(facts.peek(&key(), EPOCH, &mut out), Peeking::Facts);
        assert_eq!((out.targets.clone(), out.no_address_stores), (vec![0x4000..0x5000], true));
        let mut finalout = DrawWrites::default();
        assert!(facts.fill(&key(), EPOCH, &mut finalout));
        assert_eq!((finalout.targets, finalout.write_bits), (out.targets.clone(), out.write_bits));
        // Unknown: an unreserved key, another epoch, an unproven binding range; and a source with no peek is Unknown.
        assert_eq!(facts.peek(&DrawKey { ordinal: 9, ..key() }, EPOCH, &mut out), Peeking::Unknown);
        assert_eq!(facts.peek(&key(), EPOCH + 1, &mut out), Peeking::Unknown);
        let mut lowered = NativeStore::p7_fixture_lowering(0, VERSION);
        lowered.vertex.bound_slots = Some(1 << 63);
        let (_, ranged) = confirmed(lowered, &[(TargetKind::Color, 0x1000..0x2000)]);
        assert_eq!(ranged.peek(&key(), EPOCH, &mut out), Peeking::Unknown);
        // Only the one final read above counted anything (it found a record: no reason counted).
        assert_eq!(unknown_counts(), Vec::<(&str, u64)>::new(), "no peek counted a keymap reason");
    }

    #[test]
    fn the_final_read_counts_the_keymap_reason_of_a_lookup_that_answered_no_record() {
        let _g = super::super::whole::quiet();
        TEST_LOWERED.with(|slot| slot.set(Some(Box::leak(Box::new(NativeStore::p7_fixture_lowering(0, VERSION))))));
        let map = KeyMap::arm(EPOCH).unwrap();
        let _reservation = map.reserve(EPOCH, Some(key())).unwrap();
        let facts = provider(true, EPOCH, &map).unwrap();
        let mut out = DrawWrites::default();
        // Never reserved: `key_unreserved`. Still pending: the read closes it, `issue_facts_unproven`.
        assert!(!facts.fill(&DrawKey { ordinal: 9, ..key() }, EPOCH, &mut out));
        assert!(!facts.fill(&key(), EPOCH, &mut out));
        assert!(!facts.fill(&key(), EPOCH, &mut out), "closed early: the same answer, a second time");
        // A wrong epoch is not a lookup of the map: no reason.
        assert!(!facts.fill(&key(), EPOCH + 1, &mut out));
        assert_eq!(unknown_counts(), vec![("issue_facts_unproven", 2), ("key_unreserved", 1)]);
        assert_eq!(facts.fill_checked(&key(), EPOCH, &mut out), Err(FillRefusal::Unknown), "still 7B's own name, no new one");
        reset_unknown_counts();
        assert_eq!(unknown_counts(), Vec::<(&str, u64)>::new());
        // A confirmed record is no refusal at all.
        let (_map, facts) = confirmed(NativeStore::p7_fixture_lowering(0, VERSION), &[(TargetKind::Color, 0x1000..0x2000)]);
        assert!(facts.fill(&key(), EPOCH, &mut out));
        assert_eq!(unknown_counts(), Vec::<(&str, u64)>::new());
    }
}
