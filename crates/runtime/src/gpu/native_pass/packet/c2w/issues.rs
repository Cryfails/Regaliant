//! The live key map on the whole Spot pass (TRACE-C2W-KEYMAP-LIVE.md with the fixes of CHECK-C2W-KEYMAP-LIVE.md): each
//! draw's issue is sealed before the draws are recorded, compared with what the CP and the close saw after the pass
//! published, and published into the key map only at the Submitted settle of the batch the draws were recorded in.
//!
//! - `seal_draw` (close, before the draws are recorded, armed only): the draw's seal (`seal_spot_issue`: its bind-time
//!   sealed pair, the pair's lowering that proves no memory store, its bindings and its targets) and the ticket of the
//!   slot 7B reserved at the guest submit, taken without closing it. A refusal is a named local reason, counted.
//! - `confirm_draw` (after `publish_spot`): the witness is the CP's own. Its key is the draw packet's address, the
//!   CP's submission, entry and indirect-buffer path (`DrawRegs::place`); `ps_word` is the CP's own 0x203; the issued pair
//!   is the close-time `Stored::sealed` (not the bind's lookup again); `recorded` is `append`'s own answer for the draw. Any
//!   difference is `issue_facts_unproven` or `issue_generation_differs`, kept in the attempt.
//! - `PassIssues` (the settlement on the recording batch): at Submitted, the attempts publish first (`publish_accepted`),
//!   then 7B's credit commits and is asked at every draw (`whole_feed::audit`), so the audit finds this pass's own earlier
//!   draws final instead of closing their slots early. A refusal of the audit is counted and withdraws the credit and the
//!   registry's entry; the records already published stay (a record describes executed draws and makes no clip claim). At
//!   Failed or Discarded nothing is published, the credit is withdrawn by `pass_batch_not_submitted`, and then retired.
//!
//! Off (no key map window): `seal_issues` returns before reading anything, no attempt exists, and `settlement` hands the
//! credit over alone. Counters are armed only (`render_row` prints nothing while all are zero).
//! native: the keys are 7B's ordered-apply keys; the pair, its lowering, the recording and the submit result are ours.
//! Not yet checked on a boot.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use parking_lot::Mutex;

use super::targets::Targets;
use super::whole::{self, Place, name};
use super::whole_feed::{Credit, WantedBits, audit};
use super::KeyMapRecord;
use crate::gpu::native_pass::{
    clip::stamp::reach::DrawKey,
    direct::store_client::{self, SealedPair, StageReceipt},
    packet::keymap::{
        self, BindingsProof, IssueAttempt, IssueTicket, IssueWitness, IssuedStage, KmRefusal, PS, ReceiptCheck, SealedIssue, Settlement, VS,
    },
    sw_feed,
    witness::BatchDisposition,
};

/// One draw sealed: the seal the witness can only veto, and the ticket of the slot 7B reserved for the draw's key.
pub(in crate::gpu) struct Sealed {
    ticket: IssueTicket<KeyMapRecord>,
    seal: SealedIssue<Targets>,
}

/// Seals the draw `key` of the stamp epoch `epoch`: its seal, then its ticket. The ticket is probed last, so a draw whose
/// seal refuses touches no slot. `armed` is the key map's window with the pass's epoch. The refusal is a local name.
pub(super) fn seal_draw(
    armed: bool, epoch: u64, key: DrawKey, pair: SealedPair, bindings: BindingsProof, targets: Targets,
) -> Result<Sealed, &'static str> {
    let seal = super::seal_spot_issue(armed, epoch, key, pair, bindings, targets, store_client::plan::lowered)?;
    let ticket = keymap::issue_ticket(epoch, &key).map_err(KmRefusal::name)?;
    Ok(Sealed { ticket, seal })
}

/// The store's answers a confirm reads: a stage's generation for the witness, and the check the key map repeats. A
/// test, with no store, has its own.
pub(super) struct Store {
    pub check: ReceiptCheck,
    pub generation: fn(StageReceipt) -> Option<u64>,
}

pub(super) const STORE: Store = Store { check: keymap::current_generation, generation: store_client::receipt_generation };

/// What the CP and the close saw of one draw, after the pass published.
pub(super) struct Observed<'a> {
    /// The stamp epoch now.
    pub epoch: u64,
    /// The draw packet's address as the CP ran it (`DrawRegs::at`), and its rank in its buffer (the dp key's: the CP does
    /// not count draws before the pass).
    pub at: u64,
    pub ordinal: u32,
    /// The CP's submission, entry and indirect-buffer path. None: the CP cannot say (a nested buffer).
    pub place: Option<Place>,
    /// The CP's own 0x203 at the draw (None: its register file did not hold it).
    pub cp_ps_word: Option<u32>,
    /// The sealed pair of the close's store lookup: the pair the draw was recorded under.
    pub issued_pair: SealedPair,
    /// `append`'s answer for the draw.
    pub recorded: bool,
    /// The draw's bindings as the close staged them. None: they could not be rebuilt.
    pub bindings: Option<BindingsProof>,
    pub check_targets: &'a dyn Fn(&Targets) -> bool,
}

/// The draw's attempt: the seal compared with what was seen. Every way the comparison cannot be made is an attempt that
/// carries `issue_facts_unproven`, so the slot is closed by name at the settle instead of left for a late reader.
pub(super) fn confirm_draw(sealed: Sealed, seen: &Observed<'_>, store: Store) -> IssueAttempt<Targets> {
    let Sealed { ticket, seal } = sealed;
    let unproven = KmRefusal::IssueFactsUnproven;
    let Some(place) = seen.place.filter(|_| seen.recorded) else { return keymap::refused_attempt(ticket, unproven) };
    let Some(bindings) = seen.bindings.as_ref() else { return keymap::refused_attempt(ticket, unproven) };
    let key = DrawKey {
        packet: seen.at, sequence: place.sequence, entry: place.entry, ordinal: seen.ordinal, depth: place.depth, callers: place.callers,
    };
    let issued = seen.issued_pair;
    let stage = |receipt| (store.generation)(receipt).map(|generation| IssuedStage { receipt, generation });
    let vs = stage(issued.vs);
    let ps = match issued.ps { Some(receipt) => stage(receipt).map(Some), None => Some(None) };
    let (Some(vs), Some(ps)) = (vs, ps) else { return keymap::refused_attempt(ticket, unproven) };
    let witness = IssueWitness {
        epoch: seen.epoch, key, vs, ps,
        // The pixel stage's control word only exists with a pixel stage: a vertex-only pair has none to compare.
        ps_word: issued.ps.and(seen.cp_ps_word),
        stages: VS | if issued.ps.is_some() { PS } else { 0 },
        bindings: Some(bindings), check_targets: seen.check_targets,
    };
    keymap::confirm_native_with(ticket, &seal, issued, witness, store.check)
}

/// What the recording batch runs at its disposition (see the module header).
pub(super) struct PassIssues {
    key: sw_feed::PassKey,
    attempts: Vec<IssueAttempt<Targets>>,
    /// Kept alive until the settle: its drop settles the registry's entry.
    credit: Option<Box<dyn Credit>>,
    /// `commit_pass`'s answer, right after the publish.
    committed: bool,
    map_gen: u64,
    /// Each draw's packet and the clip bits its record holds (`audit`'s input). Empty with no credit.
    draws: Vec<(u64, WantedBits)>,
}

impl PassIssues {
    /// The settlement, or None when there is nothing to settle (no attempt and no credit).
    pub(super) fn boxed(
        key: sw_feed::PassKey, attempts: Vec<IssueAttempt<Targets>>, credit: Option<Box<dyn Credit>>, committed: bool, map_gen: u64,
        draws: Vec<(u64, WantedBits)>,
    ) -> Option<Box<dyn Settlement>> {
        if attempts.is_empty() && credit.is_none() { return None; }
        Some(Box::new(Self { key, attempts, credit, committed, map_gen, draws }))
    }
}

impl Settlement for PassIssues {
    fn settle(&self, disposition: BatchDisposition) {
        if !matches!(disposition, BatchDisposition::Submitted) {
            COUNTS.lock().unsubmitted += self.attempts.len() as u64;
            self.refuse(name::NOT_SUBMITTED);
            return;
        }
        // 1. The records first: the audit below reads this pass's own earlier draws through the key map.
        let (mut published, mut refused) = (0u64, 0u64);
        for attempt in &self.attempts {
            match keymap::publish_accepted(Some(attempt), disposition) {
                Some(Ok(())) => published += 1,
                Some(Err(_)) => refused += 1,
                None => {}
            }
        }
        { let mut counts = COUNTS.lock(); counts.published += published; counts.publish_refused += refused; }
        // 2. Then 7B's credit: its own commit, and `at` for every draw.
        let Some(credit) = &self.credit else { return };
        if let Err(why) = audit(&**credit, self.committed, self.map_gen, &self.draws) {
            COUNTS.lock().kept_after_refusal += published;
            self.refuse(why);
        }
    }

    fn refuse(&self, why: &'static str) {
        whole::count_refusal(why);
        if let Some(credit) = &self.credit {
            credit.withdraw(why);
            sw_feed::retire_pass(self.key, Some(why));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Counts (armed only)

struct Counts {
    /// The Spot regions bound, how many held a draw before the bind, and those draws.
    before_regions: u64,
    before_nonzero: u64,
    before_draws: u64,
    /// The draws sealed, and the draws that could not be, by name.
    sealed: u64,
    seal_refused: BTreeMap<&'static str, u64>,
    /// The attempts handed to a batch, published into the key map at Submitted, refused by the key map, and dropped
    /// because the batch was not submitted.
    attempted: u64,
    published: u64,
    publish_refused: u64,
    unsubmitted: u64,
    /// The records that stood although the credit's audit refused (they make no clip claim).
    kept_after_refusal: u64,
}

static COUNTS: Mutex<Counts> = Mutex::new(Counts {
    before_regions: 0, before_nonzero: 0, before_draws: 0, sealed: 0, seal_refused: BTreeMap::new(), attempted: 0, published: 0,
    publish_refused: 0, unsubmitted: 0, kept_after_refusal: 0,
});

pub(super) fn reset() {
    let mut counts = COUNTS.lock();
    *counts = Counts {
        before_regions: 0, before_nonzero: 0, before_draws: 0, sealed: 0, seal_refused: BTreeMap::new(), attempted: 0, published: 0,
        publish_refused: 0, unsubmitted: 0, kept_after_refusal: 0,
    };
    drop(counts);
    sw_feed::reset_epoch_poisoned();
    super::writes::reset_unknown_counts();
}

/// A Spot region bound with `draws` draws before the bind (7B-ANSWER-C2W-KEYMAP item 5).
pub(super) fn count_before_bind(draws: u32) {
    let mut counts = COUNTS.lock();
    counts.before_regions += 1;
    counts.before_nonzero += u64::from(draws != 0);
    counts.before_draws += u64::from(draws);
}

/// A draw that could not be sealed (or confirmed), by its local name.
pub(super) fn count_seal_refused(why: &'static str) { *COUNTS.lock().seal_refused.entry(why).or_insert(0) += 1; }

/// The draws sealed so far in this pass's close (counted when the attempts are made).
pub(super) fn count_attempts(sealed: u64, attempted: u64) {
    let mut counts = COUNTS.lock();
    counts.sealed += sealed;
    counts.attempted += attempted;
}

/// The key map row of the window: nothing while this feed's own counts are zero (off, or no region bound). The window's
/// refusals (`km_<reason>`) ride along on a row that prints; they never start one (the window is shared with 7B's own
/// callers).
/// `NPASS SPOT_KEYMAP`: the regions and draws before the bind; the epoch poisonings from a busy registry; the draws
/// sealed, the attempts and what became of them; each refused seal by name (`seal_<name>`); the lookups that answered
/// `shader_write_unknown` by the key map's own reason (`shader_write_unknown_<reason>`); and the window's own refusals
/// (`km_<reason>`).
pub(super) fn render_row(out: &mut String, label: &str, view: &str) {
    let counts = COUNTS.lock();
    let poisoned = sw_feed::epoch_poisoned();
    let unknown = super::writes::unknown_counts();
    let window = keymap::refusal_counts().unwrap_or([0; KmRefusal::ALL.len()]);
    let idle = counts.before_regions == 0 && counts.sealed == 0 && counts.attempted == 0 && counts.unsubmitted == 0
        && counts.seal_refused.is_empty() && counts.published == 0 && counts.publish_refused == 0 && counts.kept_after_refusal == 0
        && poisoned == 0 && unknown.is_empty();
    if idle { return; }
    let _ = write!(out, "NPASS SPOT_KEYMAP label={label} view={view} before_bind_regions={} before_bind_nonzero={} before_bind_draws={} \
        epoch_poisoned={poisoned} sealed={} attempted={} published={} publish_refused={} unsubmitted={} kept_after_refusal={}",
        counts.before_regions, counts.before_nonzero, counts.before_draws, counts.sealed, counts.attempted, counts.published,
        counts.publish_refused, counts.unsubmitted, counts.kept_after_refusal);
    for (why, count) in &counts.seal_refused { let _ = write!(out, " seal_{why}={count}"); }
    for (reason, count) in &unknown { let _ = write!(out, " shader_write_unknown_{reason}={count}"); }
    for (reason, count) in KmRefusal::ALL.iter().zip(window) { if count != 0 { let _ = write!(out, " km_{}={count}", reason.name()); } }
    let _ = writeln!(out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::targets::TargetKind;
    use crate::gpu::native_pass::clip::stamp::reach::PATH;
    use crate::gpu::native_pass::packet::keymap::{KeyMap, Peeked};
    use std::num::NonZeroU16;
    use std::sync::Arc;

    const EPOCH: u64 = 51;

    fn key(ordinal: u32) -> DrawKey { DrawKey { packet: 0x4000 + 16 * u64::from(ordinal), sequence: 8, entry: 1, ordinal, ..DrawKey::default() } }

    fn stage(slot: u16) -> StageReceipt { StageReceipt { address_slot: slot, version_index: NonZeroU16::MIN } }

    fn pair(pixel: bool) -> SealedPair { SealedPair { handle: 7, vs: stage(1), ps: pixel.then(|| stage(2)), ps_word: u32::from(pixel) * 0x77 } }

    fn check(receipt: StageReceipt) -> Result<u64, KmRefusal> { Ok(100 + u64::from(receipt.address_slot)) }

    fn generation(receipt: StageReceipt) -> Option<u64> { Some(100 + u64::from(receipt.address_slot)) }

    fn moved(receipt: StageReceipt) -> Option<u64> { Some(101 + u64::from(receipt.address_slot)) }

    const STORE_OK: fn() -> Store = || Store { check, generation };

    fn bindings() -> BindingsProof { BindingsProof { producer: 4, encoder: 7, serial: 6, words: Arc::from([0u32, 0x200, 0x400]) } }

    fn targets() -> Targets { Targets::fixture(&[(TargetKind::Depth, 0x8000..0x9000)]) }

    /// The CP's own place of draw `key`.
    fn place(key: &DrawKey) -> Place { Place { sequence: key.sequence, entry: key.entry, depth: key.depth, callers: key.callers } }

    struct Case {
        map: Arc<KeyMap<KeyMapRecord>>,
        sealed: Sealed,
        key: DrawKey,
    }

    fn case(ordinal: u32, pixel: bool) -> Case {
        let map = KeyMap::arm(EPOCH).unwrap();
        let key = key(ordinal);
        let ticket = map.reserve(EPOCH, Some(key)).unwrap().ticket();
        let seal = SealedIssue::from_receipts(EPOCH, key, pair(pixel), VS | if pixel { PS } else { 0 }, bindings(), targets(), check).unwrap();
        Case { map, sealed: Sealed { ticket, seal }, key }
    }

    fn observed<'a>(key: &DrawKey, pixel: bool, check_targets: &'a dyn Fn(&Targets) -> bool) -> Observed<'a> {
        Observed {
            epoch: EPOCH, at: key.packet, ordinal: key.ordinal, place: Some(place(key)), cp_ps_word: pixel.then_some(0x77),
            issued_pair: pair(pixel), recorded: true, bindings: Some(bindings()), check_targets,
        }
    }

    fn settle_one(case: Case, seen: &Observed<'_>, store: Store) -> (Option<Result<(), KmRefusal>>, Arc<KeyMap<KeyMapRecord>>, DrawKey) {
        let attempt = confirm_draw(case.sealed, seen, store);
        (keymap::publish_accepted(Some(&attempt), BatchDisposition::Submitted), case.map, case.key)
    }

    #[test]
    fn a_draw_the_cp_and_the_close_saw_as_sealed_publishes_its_record_at_the_submit() {
        let _g = whole::quiet();
        for pixel in [false, true] {
            let case = case(0, pixel);
            let all = |_: &Targets| true;
            let key = case.key;
            let seen = observed(&key, pixel, &all);
            let (published, map, key) = settle_one(case, &seen, STORE_OK());
            assert_eq!(published, Some(Ok(())), "pixel {pixel}");
            assert!(matches!(map.peek(EPOCH, &key), Peeked::Ready(_)));
        }
    }

    #[test]
    fn the_witness_key_is_the_cps_own_place_and_never_a_copy_of_the_seals_key() {
        let _g = whole::quiet();
        let all = |_: &Targets| true;
        let base = key(0);
        let others: [(&str, Place); 4] = [
            ("sequence", Place { sequence: base.sequence + 1, ..place(&base) }),
            ("entry", Place { entry: base.entry + 1, ..place(&base) }),
            ("depth", Place { depth: 1, ..place(&base) }),
            ("callers", Place { depth: 1, callers: [0x500; PATH], ..place(&base) }),
        ];
        for (field, other) in others {
            let case = case(0, false);
            let mut seen = observed(&base, false, &all);
            seen.place = Some(other);
            let (published, _, _) = settle_one(case, &seen, STORE_OK());
            assert_eq!(published, Some(Err(KmRefusal::IssueFactsUnproven)), "{field}");
        }
        // The packet address and the ordinal too.
        let case_a = case(0, false);
        let mut seen_a = observed(&base, false, &all);
        seen_a.at += 4;
        assert_eq!(settle_one(case_a, &seen_a, STORE_OK()).0, Some(Err(KmRefusal::IssueFactsUnproven)));
        let case_b = case(0, false);
        let mut seen_b = observed(&base, false, &all);
        seen_b.ordinal += 1;
        assert_eq!(settle_one(case_b, &seen_b, STORE_OK()).0, Some(Err(KmRefusal::IssueFactsUnproven)));
        // No place at all (a nested buffer: the CP keeps no caller path).
        let case_c = case(0, false);
        let mut seen_c = observed(&base, false, &all);
        seen_c.place = None;
        assert_eq!(settle_one(case_c, &seen_c, STORE_OK()).0, Some(Err(KmRefusal::IssueFactsUnproven)));
    }

    #[test]
    fn the_cps_pixel_control_word_must_be_the_pairs_and_a_vertex_only_pair_has_none_to_compare() {
        let _g = whole::quiet();
        let all = |_: &Targets| true;
        let base = key(0);
        for (word, expect) in [(Some(0x77), Ok(())), (Some(0x78), Err(KmRefusal::IssueFactsUnproven)), (None, Err(KmRefusal::IssueFactsUnproven))] {
            let case = case(0, true);
            let mut seen = observed(&base, true, &all);
            seen.cp_ps_word = word;
            assert_eq!(settle_one(case, &seen, STORE_OK()).0, Some(expect), "{word:?}");
        }
        // A pair with no pixel stage: whatever the CP's 0x203 holds is not a pixel word.
        let case = case(0, false);
        let mut seen = observed(&base, false, &all);
        seen.cp_ps_word = Some(0x1234);
        assert_eq!(settle_one(case, &seen, STORE_OK()).0, Some(Ok(())));
    }

    #[test]
    fn the_issued_pair_is_the_close_time_pair_and_a_different_one_cannot_publish_the_seal() {
        let _g = whole::quiet();
        let all = |_: &Targets| true;
        let base = key(0);
        // Another handle under the same receipts: the key map's pair compare.
        let case_a = case(0, true);
        let mut seen_a = observed(&base, true, &all);
        seen_a.issued_pair = SealedPair { handle: 9, ..pair(true) };
        assert_eq!(settle_one(case_a, &seen_a, STORE_OK()).0, Some(Err(KmRefusal::IssueFactsUnproven)));
        // Another vertex receipt: the stage compare.
        let case_b = case(0, true);
        let mut seen_b = observed(&base, true, &all);
        seen_b.issued_pair = SealedPair { vs: stage(3), ..pair(true) };
        assert_eq!(settle_one(case_b, &seen_b, STORE_OK()).0, Some(Err(KmRefusal::IssueGenerationDiffers)));
        // A store entry that moved since the seal.
        let case_c = case(0, true);
        let seen_c = observed(&base, true, &all);
        assert_eq!(settle_one(case_c, &seen_c, Store { check, generation: moved }).0, Some(Err(KmRefusal::IssueGenerationDiffers)));
        // A receipt the store cannot date at all.
        let case_d = case(0, true);
        let seen_d = observed(&base, true, &all);
        assert_eq!(settle_one(case_d, &seen_d, Store { check, generation: |_| None }).0, Some(Err(KmRefusal::IssueFactsUnproven)));
    }

    #[test]
    fn a_draw_that_was_not_recorded_or_whose_bindings_or_targets_differ_refuses_and_is_kept_per_draw() {
        let _g = whole::quiet();
        let all = |_: &Targets| true;
        let none = |_: &Targets| false;
        let base = key(0);
        let case_a = case(0, false);
        let mut seen_a = observed(&base, false, &all);
        seen_a.recorded = false;
        assert_eq!(settle_one(case_a, &seen_a, STORE_OK()).0, Some(Err(KmRefusal::IssueFactsUnproven)));
        let case_b = case(0, false);
        let mut seen_b = observed(&base, false, &all);
        seen_b.bindings = None;
        assert_eq!(settle_one(case_b, &seen_b, STORE_OK()).0, Some(Err(KmRefusal::IssueFactsUnproven)));
        let case_c = case(0, false);
        let mut seen_c = observed(&base, false, &all);
        seen_c.bindings = Some(BindingsProof { words: Arc::from([1u32]), ..bindings() });
        assert_eq!(settle_one(case_c, &seen_c, STORE_OK()).0, Some(Err(KmRefusal::IssueFactsUnproven)));
        let case_d = case(0, false);
        let seen_d = observed(&base, false, &none);
        assert_eq!(settle_one(case_d, &seen_d, STORE_OK()).0, Some(Err(KmRefusal::IssueFactsUnproven)));
        // Epoch moved on.
        let case_e = case(0, false);
        let mut seen_e = observed(&base, false, &all);
        seen_e.epoch += 1;
        assert_eq!(settle_one(case_e, &seen_e, STORE_OK()).0, Some(Err(KmRefusal::KeyEpochStale)));
    }

    #[test]
    fn a_seal_with_no_armed_window_or_no_lowering_refuses_by_a_named_local_reason_and_touches_no_slot() {
        let _g = whole::quiet();
        let map = KeyMap::<KeyMapRecord>::arm(EPOCH).unwrap();
        let _reserved = map.reserve(EPOCH, Some(key(0))).unwrap();
        // Not armed: `shader_write_unknown`, before any lowering is read.
        assert_eq!(super::super::seal_spot_issue(false, EPOCH, key(0), pair(false), bindings(), targets(), |_| None).err(), Some("shader_write_unknown"));
        // Armed, but the store has no lowering for the pair.
        assert_eq!(super::super::seal_spot_issue(true, EPOCH, key(0), pair(false), bindings(), targets(), |_| None).err(), Some("shader_write_unknown"));
        assert_eq!(map.peek(EPOCH, &key(0)), Peeked::Pending);
    }

    // -- the settlement --

    use std::sync::atomic::{AtomicBool, Ordering::*};

    /// A credit that notes what the key map held for `key` when `at` ran (`peek`: no close), and answers `answer`.
    struct Watching {
        map: Arc<KeyMap<KeyMapRecord>>,
        key: DrawKey,
        answer: Result<u8, &'static str>,
        events: Arc<parking_lot::Mutex<Vec<String>>>,
        withdrawn: AtomicBool,
    }

    impl Credit for Watching {
        fn at(&self, _: u64, _: u64) -> Result<u8, &'static str> {
            let held = match self.map.peek(EPOCH, &self.key) { Peeked::Ready(_) => "ready", Peeked::Pending => "pending", Peeked::Refused(_) => "refused" };
            self.events.lock().push(format!("at:{held}"));
            self.answer
        }
        fn precheck(&self, _: u64, _: u64) -> Result<(), &'static str> { Ok(()) }
        fn commit(&self) -> bool { self.events.lock().push("commit".into()); true }
        fn withdraw(&self, why: &'static str) { self.withdrawn.store(true, Release); self.events.lock().push(format!("withdraw:{why}")); }
    }

    impl Drop for Watching {
        fn drop(&mut self) { self.events.lock().push("drop".into()); }
    }

    const PASS: sw_feed::PassKey = sw_feed::PassKey { epoch: EPOCH, producer: 4, bind_serial: 6 };

    fn issues(case: Case, answer: Result<u8, &'static str>) -> (Box<dyn Settlement>, Arc<KeyMap<KeyMapRecord>>, DrawKey, Arc<parking_lot::Mutex<Vec<String>>>) {
        let events = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let all = |_: &Targets| true;
        let key = case.key;
        let attempt = confirm_draw(case.sealed, &observed(&key, false, &all), STORE_OK());
        let credit = Watching { map: Arc::clone(&case.map), key, answer, events: Arc::clone(&events), withdrawn: AtomicBool::new(false) };
        let settlement = PassIssues::boxed(PASS, vec![attempt], Some(Box::new(credit)), true, 3, vec![(key.packet, Ok(0))]).unwrap();
        (settlement, case.map, key, events)
    }

    #[test]
    fn at_the_submit_the_records_publish_before_the_audit_so_it_finds_its_own_draws_final() {
        let _g = whole::quiet();
        let _ = sw_feed::log::take();
        let (settlement, map, key, events) = issues(case(0, false), Ok(0));
        // Nothing before the submit: the slot is still pending and a peek does not close it.
        assert_eq!(map.peek(EPOCH, &key), Peeked::Pending);
        settlement.settle(BatchDisposition::Submitted);
        assert_eq!(*events.lock(), ["commit", "at:ready"], "the record was final when the credit read it");
        assert!(matches!(map.peek(EPOCH, &key), Peeked::Ready(_)));
        let row = { let mut out = String::new(); render_row(&mut out, "A", "1"); out };
        assert!(row.contains("sealed=0 attempted=0 published=1 publish_refused=0 unsubmitted=0 kept_after_refusal=0"), "{row}");
        assert_eq!(sw_feed::log::take(), Vec::<sw_feed::Call>::new());
        drop(settlement);
        assert_eq!(events.lock().last().map(String::as_str), Some("drop"));
    }

    #[test]
    fn a_refused_audit_is_counted_withdraws_and_retires_before_the_drop_and_the_published_record_stands() {
        let _g = whole::quiet();
        let _ = sw_feed::log::take();
        let (settlement, map, key, events) = issues(case(0, false), Err("clip_stamp_shared_writer"));
        settlement.settle(BatchDisposition::Submitted);
        assert_eq!(*events.lock(), ["commit", "at:ready", "withdraw:clip_stamp_shared_writer"]);
        assert_eq!(sw_feed::log::take(), [sw_feed::Call::Retire(PASS, Some("clip_stamp_shared_writer"))]);
        assert_eq!(whole::totals().3, vec![("clip_stamp_shared_writer", 1)]);
        assert!(matches!(map.peek(EPOCH, &key), Peeked::Ready(_)), "a record describes executed draws: it stays");
        let mut row = String::new();
        render_row(&mut row, "A", "1");
        assert!(row.contains("published=1") && row.contains("kept_after_refusal=1"), "{row}");
        drop(settlement);
        assert_eq!(events.lock().last().map(String::as_str), Some("drop"));
    }

    #[test]
    fn a_batch_that_is_not_submitted_publishes_no_record_and_withdraws_before_the_drop() {
        let _g = whole::quiet();
        for disposition in [BatchDisposition::Failed, BatchDisposition::Discarded] {
            let _ = sw_feed::log::take();
            let (settlement, map, key, events) = issues(case(0, false), Ok(0));
            settlement.settle(disposition);
            assert_eq!(*events.lock(), [format!("withdraw:{}", name::NOT_SUBMITTED)]);
            assert_eq!(sw_feed::log::take(), [sw_feed::Call::Retire(PASS, Some(name::NOT_SUBMITTED))]);
            assert_eq!(map.peek(EPOCH, &key), Peeked::Pending, "nothing was published");
            drop(settlement);
            assert_eq!(events.lock().last().map(String::as_str), Some("drop"));
        }
        let mut row = String::new();
        render_row(&mut row, "A", "1");
        assert!(row.contains("unsubmitted=2"), "{row}");
    }

    #[test]
    fn a_record_the_key_map_refuses_is_counted_and_does_not_block_the_audit() {
        let _g = whole::quiet();
        let (settlement, map, key, events) = issues(case(0, false), Ok(0));
        // A reader closed the slot early (the audit of an earlier pass, say): the attempt is refused late.
        assert!(map.lookup(EPOCH, &key).is_err());
        settlement.settle(BatchDisposition::Submitted);
        assert_eq!(*events.lock(), ["commit", "at:refused"]);
        let mut row = String::new();
        render_row(&mut row, "A", "1");
        assert!(row.contains("published=0 publish_refused=1"), "{row}");
    }

    #[test]
    fn nothing_to_settle_is_no_settlement_and_an_unreferenced_pass_prints_no_row() {
        let _g = whole::quiet();
        assert!(PassIssues::boxed(PASS, Vec::new(), None, false, 0, Vec::new()).is_none());
        let mut out = String::new();
        render_row(&mut out, "A", "1");
        assert_eq!(out, "", "off: nothing counted, nothing printed");
        count_before_bind(0);
        count_before_bind(3);
        count_seal_refused("shader_write_unknown");
        render_row(&mut out, "A", "1");
        assert!(out.starts_with("NPASS SPOT_KEYMAP label=A view=1 before_bind_regions=2 before_bind_nonzero=1 before_bind_draws=3 epoch_poisoned=0 sealed=0"), "{out}");
        assert!(out.contains(" seal_shader_write_unknown=1"), "{out}");
    }
}
