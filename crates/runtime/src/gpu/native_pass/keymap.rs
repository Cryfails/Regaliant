//! One write-facts record per sealed execution in a clip-stamp epoch.
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock};

use crate::gpu::native_pass::clip::stamp::{self, reach::DrawKey};
use crate::gpu::native_pass::direct::store_client::{self, SealedPair, StageReceipt};
use crate::gpu::native_pass::witness::BatchDisposition;

pub(in crate::gpu) const CAPACITY: usize = 16_384;

struct Window {
    map: Arc<KeyMap<super::KeyMapRecord>>,
    submitted_before_arm: u64,
    /// C2-W's confirmed draw-writes provider for this window's epoch; 7B pins it at ordered apply.
    facts: Option<Arc<dyn stamp::reach::WriteFacts>>,
}

static WINDOW: parking_lot::RwLock<Option<Window>> = parking_lot::RwLock::new(None);

/// Arms a window whose provider a test chooses (none: the window has no provider).
#[cfg(test)]
pub(in crate::gpu) fn arm_window_fixture(
    epoch: u64, facts: Option<Arc<dyn stamp::reach::WriteFacts>>,
) -> Arc<KeyMap<super::KeyMapRecord>> {
    let map = KeyMap::arm(epoch).unwrap();
    *WINDOW.write() = Some(Window { map: Arc::clone(&map), submitted_before_arm: 0, facts });
    map
}

#[cfg(test)]
pub(in crate::gpu) fn clear_window_fixture() {
    if let Some(old) = WINDOW.write().take() { old.map.invalidate(); }
}

pub(super) fn arm_window(epoch: u64) {
    let mut window = WINDOW.write();
    if let Some(old) = window.take() { old.map.invalidate(); }
    if let Some(map) = KeyMap::arm(epoch) {
        // A submission already numbered before this arm may still be applying
        // a stamp from the preceding window.
        let submitted_before_arm = crate::gpu::submitted_counts().into_iter()
            .find_map(|(queue, sequence)| (queue == crate::gpu::GFX).then_some(sequence)).unwrap_or(0);
        let facts = super::c2w::write_facts(epoch, &map);
        *window = Some(Window { map, submitted_before_arm, facts });
    }
}

pub(super) fn stop_window(epoch: u64) {
    let mut window = WINDOW.write();
    if window.as_ref().is_some_and(|window| window.map.epoch == epoch) {
        window.take().unwrap().map.invalidate();
    }
}

/// What ordered apply pins for the shader-write check.
pub(in crate::gpu) enum PinFacts {
    /// No window is armed (the key map is off): the caller's own source decides.
    NoWindow,
    /// A window is armed but has no provider for this epoch: nothing is confirmed, every earlier draw refuses.
    Refused,
    /// The window's lock was busy and the caller may not wait.
    Busy,
    Source(Arc<dyn stamp::reach::WriteFacts>),
}

/// The armed window's provider if it is of the stamp's `epoch` and still current. One short read lock, taken only
/// with the stamp on (`stamp::apply` returns before it with the stamp off).
pub(in crate::gpu) fn pin_facts(epoch: u64, wait: bool) -> PinFacts {
    let window = if wait { Some(WINDOW.read()) } else { WINDOW.try_read() };
    let Some(window) = window else { return PinFacts::Busy; };
    let Some(window) = window.as_ref() else { return PinFacts::NoWindow; };
    match &window.facts {
        Some(facts) if window.map.is_current(epoch) => PinFacts::Source(Arc::clone(facts)),
        _ => PinFacts::Refused,
    }
}

pub(in crate::gpu) fn armed() -> bool {
    let mask = super::CLIP_STAMP | super::C2W;
    super::ACTIVE.load(Acquire) & mask == mask
}

pub(in crate::gpu) fn reserve(walk_ordinal: u32, _member: u32, key: Option<DrawKey>) -> bool {
    let Some(window) = WINDOW.try_read() else { return false; };
    let Some(window) = window.as_ref() else { return false; };
    let map = &window.map;
    let epoch = stamp::epoch();
    if !map.is_current(epoch) {
        let _ = map.refused::<()>(KmRefusal::KeyEpochStale);
        return false;
    }
    let key = match key {
        Some(key) if key.sequence <= window.submitted_before_arm => {
            let _ = map.refused::<()>(KmRefusal::KeyEpochStale);
            return false;
        }
        // The walk ordinal is its submitted entry index. The member ordinal
        // is local to a walk and cannot identify an execution.
        Some(key) if key.entry != walk_ordinal => {
            let _ = map.refused::<()>(KmRefusal::KeyUnreserved);
            return true;
        }
        key => key,
    };
    // A refused key does not prevent later draws of the same walk reserving.
    let _ = map.reserve(epoch, key);
    true
}

/// The armed window's ticket for the draw `key` of `epoch`: the slot 7B reserved at the guest submit, taken without
/// closing it. A window busy for a writer is `issue_facts_unproven`, no window `key_unreserved`.
pub(super) fn issue_ticket(epoch: u64, key: &DrawKey) -> Result<IssueTicket<super::KeyMapRecord>, KmRefusal> {
    let window = WINDOW.try_read().ok_or(KmRefusal::IssueFactsUnproven)?;
    window.as_ref().ok_or(KmRefusal::KeyUnreserved)?.map.issue_ticket_for(epoch, key)
}

/// The refusals the armed window's map counted so far, by reason in `KmRefusal::ALL` order. None: no window, or its
/// lock is busy (the row skips it).
pub(in crate::gpu) fn refusal_counts() -> Option<[usize; KmRefusal::ALL.len()]> {
    let window = WINDOW.try_read()?;
    let map = &window.as_ref()?.map;
    Some(KmRefusal::ALL.map(|reason| map.refusal_count(reason)))
}

// A slot's state is pending, ready, or one of these terminal refusal codes.
const PENDING: u8 = 0;
const READY: u8 = 1;
const EARLY: u8 = 2;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub(in crate::gpu) enum KmRefusal {
    KeyDuplicate = 3,
    KeyEpochStale,
    KeyIssueLate,
    IssueGenerationDiffers,
    IssueFactsUnproven,
    UnsealedIb,
    KeyMapFull,
    KeyUnreserved,
}

impl KmRefusal {
    pub(in crate::gpu) const ALL: [Self; 8] = [
        Self::KeyDuplicate, Self::KeyEpochStale, Self::KeyIssueLate,
        Self::IssueGenerationDiffers, Self::IssueFactsUnproven, Self::UnsealedIb, Self::KeyMapFull,
        Self::KeyUnreserved,
    ];

    pub(in crate::gpu) fn name(self) -> &'static str {
        match self {
            Self::KeyDuplicate => "key_duplicate",
            Self::KeyEpochStale => "key_epoch_stale",
            Self::KeyIssueLate => "key_issue_late",
            Self::IssueGenerationDiffers => "issue_generation_differs",
            Self::IssueFactsUnproven => "issue_facts_unproven",
            Self::UnsealedIb => "unsealed_ib",
            Self::KeyMapFull => "key_map_full",
            Self::KeyUnreserved => "key_unreserved",
        }
    }

    fn index(self) -> usize { (self as u8 - Self::KeyDuplicate as u8) as usize }
}

struct Slot<P> {
    key: OnceLock<DrawKey>,
    payload: OnceLock<P>,
    state: AtomicU8,
}

impl<P> Slot<P> {
    fn new() -> Self {
        Self { key: OnceLock::new(), payload: OnceLock::new(), state: AtomicU8::new(PENDING) }
    }
}

/// The 7B epoch owner allocates this at arm, finishes reserving an entry before
/// exposing it to lookup, and invalidates it before stop or replacement. Old
/// walks and tickets may pin the table, so its slots are never reused.
pub(in crate::gpu) struct KeyMap<P: Clone + Send + Sync + 'static> {
    epoch: u64,
    active: AtomicBool,
    slots: Box<[Slot<P>]>,
    reservations: Mutex<()>,
    high_water: AtomicUsize,
    refusals: [AtomicUsize; KmRefusal::ALL.len()],
}

impl<P: Clone + Send + Sync + 'static> KeyMap<P> {
    pub(in crate::gpu) fn arm(epoch: u64) -> Option<Arc<Self>> {
        (epoch != 0).then(|| Arc::new(Self {
            epoch,
            active: AtomicBool::new(true),
            slots: (0..CAPACITY).map(|_| Slot::new()).collect(),
            reservations: Mutex::new(()),
            high_water: AtomicUsize::new(0),
            refusals: Default::default(),
        }))
    }

    pub(in crate::gpu) fn invalidate(&self) { self.active.store(false, Release); }

    pub(in crate::gpu) fn is_current(&self, epoch: u64) -> bool {
        self.epoch == epoch && self.active.load(Acquire)
    }

    pub(in crate::gpu) fn storage(&self) -> (usize, usize) {
        let bytes = std::mem::size_of_val(self) + std::mem::size_of_val(&*self.slots);
        (bytes, self.high_water.load(Relaxed))
    }

    pub(in crate::gpu) fn refusal_count(&self, reason: KmRefusal) -> usize {
        self.refusals[reason.index()].load(Relaxed)
    }

    fn refused<T>(&self, reason: KmRefusal) -> Result<T, KmRefusal> {
        self.refusals[reason.index()].fetch_add(1, Relaxed);
        Err(reason)
    }

    fn probe(&self, key: &DrawKey) -> impl Iterator<Item = usize> {
        let mut hash = DefaultHasher::new();
        let DrawKey { packet, sequence, entry, ordinal, depth, callers } = key;
        (packet, sequence, entry, ordinal, depth, callers).hash(&mut hash);
        let start = hash.finish() as usize;
        (0..CAPACITY).map(move |step| start.wrapping_add(step) & (CAPACITY - 1))
    }

    pub(in crate::gpu) fn reserve(
        self: &Arc<Self>, epoch: u64, key: Option<DrawKey>,
    ) -> Result<Reservation<P>, KmRefusal> {
        if !self.is_current(epoch) { return self.refused(KmRefusal::KeyEpochStale); }
        let Some(key) = key.filter(|key| usize::from(key.depth) <= key.callers.len()) else {
            return self.refused(KmRefusal::UnsealedIb);
        };
        // Reservation is ordered by 7B. Serialize key initialization here too,
        // so an empty slot always ends a reader's probe.
        let _writer = self.reservations.lock().unwrap();
        for index in self.probe(&key) {
            let slot = &self.slots[index];
            match slot.key.get() {
                Some(held) if *held != key => continue,
                Some(_) => {
                    slot.state.store(KmRefusal::KeyDuplicate as u8, Release);
                    return self.refused(KmRefusal::KeyDuplicate);
                }
                None => {
                    assert!(slot.key.set(key).is_ok());
                    self.high_water.fetch_add(1, Relaxed);
                    if !self.is_current(epoch) { return self.refused(KmRefusal::KeyEpochStale); }
                    return Ok(Reservation { map: Arc::clone(self), index });
                }
            }
        }
        self.refused(KmRefusal::KeyMapFull)
    }

    /// A reader may close a pending slot. It never waits for an in-flight
    /// publisher, and it never accesses a payload before READY is acquired.
    pub(in crate::gpu) fn lookup(&self, epoch: u64, key: &DrawKey) -> Result<&P, KmRefusal> {
        if !self.is_current(epoch) { return self.refused(KmRefusal::KeyEpochStale); }
        for index in self.probe(key) {
            let slot = &self.slots[index];
            match slot.key.get() {
                Some(held) if held == key => {
                    let mut state = slot.state.load(Acquire);
                    if state == PENDING {
                        state = slot.state.compare_exchange(PENDING, EARLY, AcqRel, Acquire)
                            .unwrap_or_else(|state| state);
                    }
                    if !self.is_current(epoch) { return self.refused(KmRefusal::KeyEpochStale); }
                    return match state {
                        READY => Ok(slot.payload.get().unwrap()),
                        PENDING => self.refused(KmRefusal::IssueFactsUnproven),
                        _ => Err(refusal(state)),
                    };
                }
                Some(_) => {}
                None => break,
            }
        }
        self.refused(KmRefusal::KeyUnreserved)
    }

    /// `lookup` without the PENDING to EARLY close: a read only, which counts nothing. A pending slot stays pending, so
    /// a reader that is not final (7B's `WriteFacts::peek`, the credit's precheck) cannot close the slot of a record
    /// that is still to be published at its batch's Submitted settle.
    pub(in crate::gpu) fn peek(&self, epoch: u64, key: &DrawKey) -> Peeked<'_, P> {
        if !self.is_current(epoch) { return Peeked::Refused(KmRefusal::KeyEpochStale); }
        for index in self.probe(key) {
            let slot = &self.slots[index];
            match slot.key.get() {
                Some(held) if held == key => {
                    let state = slot.state.load(Acquire);
                    if !self.is_current(epoch) { return Peeked::Refused(KmRefusal::KeyEpochStale); }
                    return match state {
                        READY => Peeked::Ready(slot.payload.get().unwrap()),
                        PENDING => Peeked::Pending,
                        _ => Peeked::Refused(refusal(state)),
                    };
                }
                Some(_) => {}
                None => break,
            }
        }
        Peeked::Refused(KmRefusal::KeyUnreserved)
    }

    /// The ticket of the slot 7B reserved for `key`, taken without closing it (the probe of `peek`, never the CAS of
    /// `lookup`). The slot has to be pending: a duplicate key is `key_duplicate`, a slot a reader closed early or one
    /// already final is `key_issue_late`, no slot `key_unreserved`, another epoch `key_epoch_stale`.
    pub(in crate::gpu) fn issue_ticket_for(
        self: &Arc<Self>, epoch: u64, key: &DrawKey,
    ) -> Result<IssueTicket<P>, KmRefusal> {
        if !self.is_current(epoch) { return self.refused(KmRefusal::KeyEpochStale); }
        for index in self.probe(key) {
            let slot = &self.slots[index];
            match slot.key.get() {
                Some(held) if held == key => {
                    let state = slot.state.load(Acquire);
                    if !self.is_current(epoch) { return self.refused(KmRefusal::KeyEpochStale); }
                    return match state {
                        PENDING => Ok(IssueTicket(Reservation { map: Arc::clone(self), index })),
                        state if state == KmRefusal::KeyDuplicate as u8 => self.refused(KmRefusal::KeyDuplicate),
                        _ => self.refused(KmRefusal::KeyIssueLate),
                    };
                }
                Some(_) => {}
                None => break,
            }
        }
        self.refused(KmRefusal::KeyUnreserved)
    }
}

/// What a `peek` found: the published record, a slot still to be published, or the refusal a final slot holds.
#[derive(Debug, Eq, PartialEq)]
pub(in crate::gpu) enum Peeked<'a, P> {
    Ready(&'a P),
    Pending,
    Refused(KmRefusal),
}

fn refusal(state: u8) -> KmRefusal {
    KmRefusal::ALL.get(state.wrapping_sub(KmRefusal::KeyDuplicate as u8) as usize)
        .copied().unwrap_or(KmRefusal::IssueFactsUnproven)
}

/// Kept by the ordered entry. Every recording, including a retry, takes its
/// own ticket from the same reservation.
pub(in crate::gpu) struct Reservation<P: Clone + Send + Sync + 'static> {
    map: Arc<KeyMap<P>>,
    index: usize,
}

impl<P: Clone + Send + Sync + 'static> Reservation<P> {
    pub(in crate::gpu) fn ticket(&self) -> IssueTicket<P> {
        IssueTicket(Reservation { map: Arc::clone(&self.map), index: self.index })
    }
}

pub(in crate::gpu) struct IssueTicket<P: Clone + Send + Sync + 'static>(Reservation<P>);

impl<P: Clone + Send + Sync + 'static> IssueTicket<P> {
    fn identity(&self) -> (u64, DrawKey) {
        let Reservation { map, index } = &self.0;
        (map.epoch, *map.slots[*index].key.get().unwrap())
    }

    pub(super) fn finish(&self, result: &Result<P, KmRefusal>) -> Result<(), KmRefusal> {
        let Reservation { map, index } = &self.0;
        if !map.is_current(map.epoch) { return map.refused(KmRefusal::KeyEpochStale); }
        let slot = &map.slots[*index];
        let late = || map.refused(KmRefusal::KeyIssueLate);
        if slot.state.load(Acquire) != PENDING { return late(); }
        let state = match result {
            Ok(payload) => {
                if slot.payload.set(payload.clone()).is_err() { return late(); }
                READY
            }
            Err(reason) => *reason as u8,
        };
        if !map.is_current(map.epoch) { return map.refused(KmRefusal::KeyEpochStale); }
        if slot.state.compare_exchange(PENDING, state, Release, Acquire).is_err() { return late(); }
        match result {
            Ok(_) => Ok(()),
            Err(reason) => map.refused(*reason),
        }
    }
}

pub(in crate::gpu::native_pass) const VS: u8 = 1;
pub(in crate::gpu::native_pass) const PS: u8 = 2;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) struct BindingsProof {
    /// The sealed bind identity and exact settled binding words in stage and recipe order.
    pub producer: u64,
    pub encoder: u64,
    pub serial: u64,
    pub words: Arc<[u32]>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) struct IssueRecord<T> {
    pub pair: SealedPair,
    pub vs_generation: u64,
    pub ps_generation: Option<u64>,
    pub stages: u8,
    pub bindings_proof: BindingsProof,
    pub targets: T,
}

/// The generation of a stage receipt's store entry now (`current_generation`; a test's differs).
pub(in crate::gpu::native_pass) type ReceiptCheck = fn(StageReceipt) -> Result<u64, KmRefusal>;

pub(in crate::gpu::native_pass) fn current_generation(receipt: StageReceipt) -> Result<u64, KmRefusal> {
    let head = store_client::receipt_head(receipt).ok_or(KmRefusal::IssueFactsUnproven)?;
    if head != receipt.version_index.get() { return Err(KmRefusal::IssueGenerationDiffers); }
    store_client::receipt_generation(receipt).ok_or(KmRefusal::IssueFactsUnproven)
}

type RecordTicket<T> = IssueTicket<IssueRecord<T>>;

/// The seal owns these values. The witness can only veto them.
pub(in crate::gpu::native_pass) struct SealedIssue<T> {
    epoch: u64,
    key: DrawKey,
    record: IssueRecord<T>,
}

impl<T> SealedIssue<T> {
    pub(in crate::gpu::native_pass) fn from_seal(
        epoch: u64, key: DrawKey, pair: SealedPair, stages: u8, bindings_proof: BindingsProof, targets: T,
    ) -> Result<Self, KmRefusal> {
        Self::from_receipts(epoch, key, pair, stages, bindings_proof, targets, current_generation)
    }

    pub(in crate::gpu::native_pass) fn from_receipts(
        epoch: u64, key: DrawKey, pair: SealedPair, stages: u8, bindings_proof: BindingsProof, targets: T,
        generation: ReceiptCheck,
    ) -> Result<Self, KmRefusal> {
        let supported = VS | if pair.ps.is_some() { PS } else { 0 };
        if stages != supported {
            return Err(KmRefusal::IssueFactsUnproven);
        }
        let vs_generation = generation(pair.vs)?;
        let ps_generation = pair.ps.map(generation).transpose()?;
        Ok(Self { epoch, key, record: IssueRecord { pair, vs_generation, ps_generation, stages, bindings_proof, targets } })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) struct IssuedStage {
    pub receipt: StageReceipt,
    pub generation: u64,
}

/// These comparisons have to describe the actual recorded execution. In
/// particular an absent PS is explicit, and an inherited draw needs the
/// exact binding receipt for that execution.
pub(in crate::gpu::native_pass) struct IssueWitness<'a, T> {
    pub epoch: u64,
    pub key: DrawKey,
    pub vs: IssuedStage,
    pub ps: Option<IssuedStage>,
    pub ps_word: Option<u32>,
    pub stages: u8,
    pub bindings: Option<&'a BindingsProof>,
    pub check_targets: &'a dyn Fn(&T) -> bool,
}

/// Private to a discardable recording until its accepted disposition. Keep
/// this on that recording's receipt, even when the comparison refused.
pub(in crate::gpu::native_pass) struct IssueAttempt<T: Clone + Send + Sync + 'static> {
    ticket: RecordTicket<T>,
    result: Result<IssueRecord<T>, KmRefusal>,
    settled: AtomicBool,
}

fn confirm<T: Clone + Send + Sync + 'static>(
    ticket: RecordTicket<T>, seal: &SealedIssue<T>, witness: Option<IssueWitness<'_, T>>,
    issued_pair: Option<SealedPair>, generation: ReceiptCheck,
) -> IssueAttempt<T> {
    let result = (|| {
        let (epoch, key) = ticket.identity();
        let witness = witness.ok_or(KmRefusal::IssueFactsUnproven)?;
        if epoch != seal.epoch || epoch != witness.epoch { return Err(KmRefusal::KeyEpochStale); }
        if key != seal.key || key != witness.key { return Err(KmRefusal::IssueFactsUnproven); }
        let record = &seal.record;
        let expected_vs = IssuedStage { receipt: record.pair.vs, generation: record.vs_generation };
        let expected_ps = record.pair.ps.zip(record.ps_generation)
            .map(|(receipt, generation)| IssuedStage { receipt, generation });
        if expected_ps.is_some() != witness.ps.is_some() { return Err(KmRefusal::IssueFactsUnproven); }
        if witness.vs != expected_vs || witness.ps != expected_ps { return Err(KmRefusal::IssueGenerationDiffers); }
        for stage in [Some(expected_vs), expected_ps].into_iter().flatten() {
            if generation(stage.receipt)? != stage.generation { return Err(KmRefusal::IssueGenerationDiffers); }
        }
        if issued_pair.is_some_and(|pair| pair != record.pair)
            || witness.ps_word != record.pair.ps.map(|_| record.pair.ps_word)
            || witness.stages != record.stages || witness.bindings != Some(&record.bindings_proof)
            || !(witness.check_targets)(&record.targets)
        {
            return Err(KmRefusal::IssueFactsUnproven);
        }
        Ok(record.clone())
    })();
    IssueAttempt { ticket, result, settled: AtomicBool::new(false) }
}

/// C2W.41 calls this after the successful member emitter invocation.
pub(in crate::gpu::native_pass) fn confirm_native<T: Clone + Send + Sync + 'static>(
    ticket: RecordTicket<T>, seal: &SealedIssue<T>, issued_pair: SealedPair, witness: IssueWitness<'_, T>,
) -> IssueAttempt<T> {
    confirm_native_with(ticket, seal, issued_pair, witness, current_generation)
}

/// `confirm_native` with the store generation a caller reads (production passes `current_generation`; a test has no store).
pub(in crate::gpu::native_pass) fn confirm_native_with<T: Clone + Send + Sync + 'static>(
    ticket: RecordTicket<T>, seal: &SealedIssue<T>, issued_pair: SealedPair, witness: IssueWitness<'_, T>, generation: ReceiptCheck,
) -> IssueAttempt<T> {
    confirm(ticket, seal, Some(witness), Some(issued_pair), generation)
}

/// The old emitter contributes only a ticket. Issue comparisons are supplied
/// separately and never contribute a payload word.
pub(in crate::gpu::native_pass) struct OldAck<T: Clone + Send + Sync + 'static>(pub(super) RecordTicket<T>);

pub(in crate::gpu::native_pass) fn confirm_old<T: Clone + Send + Sync + 'static>(
    ack: OldAck<T>, seal: &SealedIssue<T>, witness: Option<IssueWitness<'_, T>>,
) -> IssueAttempt<T> {
    confirm(ack.0, seal, witness, None, current_generation)
}

/// An attempt that carries its refusal: the recording could not be compared with the seal (no witness, a draw that
/// recorded nothing). It publishes that refusal into the slot at the Submitted settle, as a failed comparison does.
pub(in crate::gpu::native_pass) fn refused_attempt<T: Clone + Send + Sync + 'static>(
    ticket: RecordTicket<T>, reason: KmRefusal,
) -> IssueAttempt<T> {
    IssueAttempt { ticket, result: Err(reason), settled: AtomicBool::new(false) }
}

/// What the pass owner leaves on its recording's batch: everything that may happen only at the batch's disposition
/// (the issue attempts' publication, the credit's commit and audit). The batch calls `settle` once, from its own
/// settle, in the order its entries were attached.
pub(in crate::gpu) trait Settlement: Send + Sync {
    fn settle(&self, disposition: BatchDisposition);
    /// The settlement could not be put on the batch the draws were recorded in: nothing was or will be published, and
    /// the pass is withdrawn by `why`.
    fn refuse(&self, why: &'static str);
}

struct OldRoute {
    ticket: Option<RecordTicket<super::TargetsFact>>,
    ack: Option<OldAck<super::TargetsFact>>,
}

thread_local! {
    static OLD_ROUTE: std::cell::Cell<Option<OldRoute>> = const { std::cell::Cell::new(None) };
}

pub(in crate::gpu) struct OldScope(Option<OldRoute>);

impl Drop for OldScope {
    fn drop(&mut self) { OLD_ROUTE.with(|old| old.set(self.0.take())); }
}

// The packet route checks the stamp epoch before accessing this TLS.
pub(super) fn begin_old_route(ticket: Option<RecordTicket<super::TargetsFact>>) -> Option<OldScope> {
    let route = ticket.map(|ticket| OldRoute { ticket: Some(ticket), ack: None });
    // An untracked nested draw must not acknowledge its caller's ticket.
    OLD_ROUTE.with(|old| {
        let tracking = route.is_some();
        let previous = old.replace(route);
        (tracking || previous.is_some()).then(|| OldScope(previous))
    })
}

pub(super) fn acknowledge_old() {
    OLD_ROUTE.with(|slot| {
        if let Some(mut route) = slot.take() {
            if let Some(ticket) = route.ticket.take() { route.ack = Some(OldAck(ticket)); }
            slot.set(Some(route));
        }
    });
}

pub(super) fn take_old_ack() -> Option<OldAck<super::TargetsFact>> {
    OLD_ROUTE.with(|slot| {
        let mut route = slot.take()?;
        let ack = route.ack.take();
        slot.set(Some(route));
        ack
    })
}


/// Both C3 settlement arms pass the attempt owned by their receipt here.
pub(in crate::gpu::native_pass) fn publish_accepted<T: Clone + Send + Sync + 'static>(
    attempt: Option<&IssueAttempt<T>>, disposition: BatchDisposition,
) -> Option<Result<(), KmRefusal>> {
    let attempt = attempt?;
    if attempt.settled.swap(true, AcqRel) || !matches!(disposition, BatchDisposition::Submitted) { return None; }
    Some(super::publish_keymap_issue(&attempt.ticket, &attempt.result))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU16;
    use std::sync::Barrier;

    const EPOCH: u64 = 41;

    fn key(ordinal: u32) -> DrawKey {
        DrawKey { packet: 0x4000, sequence: 8, entry: 1, ordinal, ..DrawKey::default() }
    }

    fn stage(slot: u16) -> StageReceipt {
        StageReceipt { address_slot: slot, version_index: NonZeroU16::new(1).unwrap() }
    }

    fn generation(receipt: StageReceipt) -> Result<u64, KmRefusal> {
        Ok(100 + u64::from(receipt.address_slot))
    }

    fn seal(ordinal: u32, pixel: bool) -> SealedIssue<u64> {
        SealedIssue::from_receipts(
            EPOCH, key(ordinal),
            SealedPair { handle: 7, vs: stage(1), ps: pixel.then(|| stage(2)), ps_word: u32::from(pixel) },
            VS | if pixel { PS } else { 0 },
            BindingsProof { producer: 4, encoder: 5, serial: 6, words: Arc::from([0, 0x200, 0x400]) },
            0x8000, generation,
        ).unwrap()
    }

    fn witness(seal: &SealedIssue<u64>) -> IssueWitness<'_, u64> {
        let stage = |receipt| IssuedStage { receipt, generation: generation(receipt).unwrap() };
        IssueWitness {
            epoch: seal.epoch, key: seal.key, vs: stage(seal.record.pair.vs), ps: seal.record.pair.ps.map(stage),
            ps_word: seal.record.pair.ps.map(|_| seal.record.pair.ps_word), stages: seal.record.stages,
            bindings: Some(&seal.record.bindings_proof), check_targets: &|target| *target == 0x8000,
        }
    }

    fn fixture_old(
        ack: OldAck<u64>, seal: &SealedIssue<u64>, witness: Option<IssueWitness<'_, u64>>,
    ) -> IssueAttempt<u64> {
        confirm(ack.0, seal, witness, None, generation)
    }

    fn accepted(attempt: &IssueAttempt<u64>) -> Result<(), KmRefusal> {
        publish_accepted(Some(attempt), BatchDisposition::Submitted).unwrap()
    }

    #[test]
    fn native_and_old_publish_sealed_payload_once() {
        let map = KeyMap::arm(EPOCH).unwrap();
        let native = seal(0, true);
        let old = seal(1, false);
        let native_ticket = map.reserve(EPOCH, Some(key(0))).unwrap().ticket();
        let old_ack = OldAck(map.reserve(EPOCH, Some(key(1))).unwrap().ticket());
        let native_attempt = confirm(native_ticket, &native, Some(witness(&native)), Some(native.record.pair), generation);
        let old_attempt = fixture_old(old_ack, &old, Some(witness(&old)));
        assert!(map.slots.iter().all(|slot| slot.payload.get().is_none()));
        assert_eq!(accepted(&native_attempt), Ok(()));
        assert_eq!(accepted(&old_attempt), Ok(()));
        assert_eq!(publish_accepted(Some(&old_attempt), BatchDisposition::Submitted), None);
        assert_eq!(map.lookup(EPOCH, &native.key), Ok(&native.record));
        assert_eq!(map.lookup(EPOCH, &old.key), Ok(&old.record));
    }

    #[test]
    fn whole_key_distinguishes_reused_packets() {
        let map = KeyMap::arm(EPOCH).unwrap();
        let different = [
            key(0),
            DrawKey { sequence: 9, ..key(0) },
            DrawKey { entry: 2, ..key(0) },
            key(1),
            DrawKey { depth: 1, ..key(0) },
            DrawKey { depth: 1, callers: [1; 8], ..key(0) },
            DrawKey { depth: 1, callers: [2; 8], ..key(0) },
        ];
        for (id, key) in different.into_iter().enumerate() {
            let reservation = map.reserve(EPOCH, Some(key)).unwrap();
            assert_eq!(reservation.ticket().finish(&Ok(id)), Ok(()));
            let key = reservation.ticket().identity().1;
            assert_eq!(map.lookup(EPOCH, &key), Ok(&id));
        }
        assert_eq!(map.storage().1, 7);
    }

    #[test]
    fn collision_and_duplicate_keep_other_slot_intact() {
        let map = KeyMap::arm(EPOCH).unwrap();
        let first = key(0);
        let bucket = map.probe(&first).next();
        let collision = (1..).find(|&ordinal| {
            map.probe(&key(ordinal)).next() == bucket
        }).unwrap();
        let a = map.reserve(EPOCH, Some(key(0))).unwrap();
        let b = map.reserve(EPOCH, Some(key(collision))).unwrap();
        assert_ne!(a.index, b.index);
        assert_eq!(map.reserve(EPOCH, Some(key(0))).err(), Some(KmRefusal::KeyDuplicate));
        assert_eq!(a.ticket().finish(&Ok(1)), Err(KmRefusal::KeyIssueLate));
        assert_eq!(b.ticket().finish(&Ok(2)), Ok(()));
        assert_eq!(map.lookup(EPOCH, &first), Err(KmRefusal::KeyDuplicate));
        assert_eq!(map.lookup(EPOCH, &b.ticket().identity().1), Ok(&2));
        assert_eq!(map.refusal_count(KmRefusal::KeyDuplicate), 1);
    }

    #[test]
    fn capacity_plus_one_refuses_without_eviction() {
        let map: Arc<KeyMap<IssueRecord<()>>> = KeyMap::arm(EPOCH).unwrap();
        for ordinal in 0..CAPACITY as u32 { assert!(map.reserve(EPOCH, Some(key(ordinal))).is_ok()); }
        assert_eq!(map.reserve(EPOCH, Some(key(CAPACITY as u32))).err(), Some(KmRefusal::KeyMapFull));
        assert_eq!(map.refusal_count(KmRefusal::KeyMapFull), 1);
        let (bytes, high_water) = map.storage();
        assert_eq!(high_water, CAPACITY);
        assert_eq!(map.reserve(EPOCH, Some(key(0))).err(), Some(KmRefusal::KeyDuplicate));
        eprintln!("KM placeholder storage bytes={bytes} high_water={high_water}");
    }

    #[test]
    fn missing_ps_and_changed_stage_generations_refuse_separately() {
        let map = KeyMap::arm(EPOCH).unwrap();
        for (ordinal, expected) in [
            KmRefusal::IssueFactsUnproven, KmRefusal::IssueGenerationDiffers, KmRefusal::IssueGenerationDiffers,
        ].into_iter().enumerate() {
            let ordinal = ordinal as u32;
            let seal = seal(ordinal, true);
            let mut witness = witness(&seal);
            match ordinal {
                0 => witness.ps = None,
                1 => witness.ps.as_mut().unwrap().generation += 1,
                _ => witness.vs.generation += 1,
            }
            let ticket = map.reserve(EPOCH, Some(key(ordinal))).unwrap().ticket();
            assert_eq!(accepted(&confirm(ticket, &seal, Some(witness), Some(seal.record.pair), generation)), Err(expected));
            assert_eq!(map.lookup(EPOCH, &seal.key), Err(expected));
        }
        assert_eq!(map.refusal_count(KmRefusal::IssueFactsUnproven), 1);
        assert_eq!(map.refusal_count(KmRefusal::IssueGenerationDiffers), 2);
    }

    #[test]
    fn a_different_pair_or_ps_control_cannot_publish_the_seal() {
        let map = KeyMap::arm(EPOCH).unwrap();
        let native = seal(0, true);
        let issued = SealedPair { handle: native.record.pair.handle + 1, ..native.record.pair };
        let ticket = map.reserve(EPOCH, Some(key(0))).unwrap().ticket();
        assert_eq!(accepted(&confirm(ticket, &native, Some(witness(&native)), Some(issued), generation)),
            Err(KmRefusal::IssueFactsUnproven));
        let old = seal(1, true);
        let mut actual = witness(&old);
        actual.ps_word = Some(old.record.pair.ps_word ^ 1);
        let ack = OldAck(map.reserve(EPOCH, Some(key(1))).unwrap().ticket());
        assert_eq!(accepted(&fixture_old(ack, &old, Some(actual))), Err(KmRefusal::IssueFactsUnproven));
    }

    #[test]
    fn a_matching_execution_still_needs_current_native_store_receipts() {
        let map = KeyMap::arm(EPOCH).unwrap();
        let seal = seal(0, false);
        let ticket = map.reserve(EPOCH, Some(key(0))).unwrap().ticket();
        let attempt = confirm(ticket, &seal, Some(witness(&seal)), Some(seal.record.pair), |_| Err(KmRefusal::IssueGenerationDiffers));
        assert_eq!(accepted(&attempt), Err(KmRefusal::IssueGenerationDiffers));
    }

    #[test]
    fn old_ack_requires_matching_identity_stages_bindings_and_targets() {
        let map = KeyMap::arm(EPOCH).unwrap();
        for ordinal in 0..6 {
            let seal = seal(ordinal, true);
            let mut witness = witness(&seal);
            let expected = match ordinal {
                0 => { witness.bindings = None; KmRefusal::IssueFactsUnproven }
                1 => { witness.check_targets = &|_| false; KmRefusal::IssueFactsUnproven }
                2 => { witness.stages |= 4; KmRefusal::IssueFactsUnproven }
                3 => { witness.key.callers[7] = 1; KmRefusal::IssueFactsUnproven }
                4 => { witness.epoch += 1; KmRefusal::KeyEpochStale }
                _ => KmRefusal::IssueFactsUnproven,
            };
            let ack = OldAck(map.reserve(EPOCH, Some(key(ordinal))).unwrap().ticket());
            let attempt = fixture_old(ack, &seal, (ordinal != 5).then_some(witness));
            assert_eq!(accepted(&attempt), Err(expected));
            assert_eq!(map.lookup(EPOCH, &seal.key), Err(expected));
        }
        assert_eq!(map.refusal_count(KmRefusal::IssueFactsUnproven), 5);
    }

    #[test]
    fn early_lookup_races_release_publication_without_waiting() {
        let map = KeyMap::arm(EPOCH).unwrap();
        for ordinal in 0..32 {
            let key = key(ordinal);
            let ticket = map.reserve(EPOCH, Some(key)).unwrap().ticket();
            let barrier = Barrier::new(2);
            std::thread::scope(|scope| {
                let writer = scope.spawn(|| {
                    barrier.wait();
                    ticket.finish(&Ok([ordinal; 8]))
                });
                barrier.wait();
                match map.lookup(EPOCH, &key) {
                    Ok(record) => {
                        assert_eq!(*record, [ordinal; 8]);
                        assert_eq!(writer.join().unwrap(), Ok(()));
                    }
                    Err(KmRefusal::IssueFactsUnproven) => {
                        assert_eq!(writer.join().unwrap(), Err(KmRefusal::KeyIssueLate));
                        assert_eq!(map.lookup(EPOCH, &key), Err(KmRefusal::IssueFactsUnproven));
                    }
                    result => panic!("unexpected lookup result: {result:?}"),
                }
            });
        }
    }

    #[test]
    fn dependent_lookup_before_disposition_closes_the_ticket() {
        let map = KeyMap::arm(EPOCH).unwrap();
        let seal = seal(0, false);
        let ticket = map.reserve(EPOCH, Some(key(0))).unwrap().ticket();
        let attempt = confirm(ticket, &seal, Some(witness(&seal)), Some(seal.record.pair), generation);
        assert_eq!(map.lookup(EPOCH, &seal.key), Err(KmRefusal::IssueFactsUnproven));
        assert_eq!(map.lookup(EPOCH, &seal.key), Err(KmRefusal::IssueFactsUnproven));
        assert_eq!(map.refusal_count(KmRefusal::IssueFactsUnproven), 1);
        assert_eq!(accepted(&attempt), Err(KmRefusal::KeyIssueLate));
        assert_eq!(map.refusal_count(KmRefusal::KeyIssueLate), 1);
    }

    #[test]
    fn discard_and_failed_recordings_cannot_publish_a_retry() {
        let map = KeyMap::arm(EPOCH).unwrap();
        let seal = seal(0, true);
        let reservation = map.reserve(EPOCH, Some(key(0))).unwrap();
        let native = confirm(reservation.ticket(), &seal, Some(witness(&seal)), Some(seal.record.pair), generation);
        assert_eq!(publish_accepted(Some(&native), BatchDisposition::Discarded), None);
        assert_eq!(publish_accepted(Some(&native), BatchDisposition::Submitted), None);
        let failed = fixture_old(OldAck(reservation.ticket()), &seal, None);
        assert_eq!(publish_accepted(Some(&failed), BatchDisposition::Failed), None);
        assert_eq!(map.slots[reservation.index].state.load(Acquire), PENDING);
        let retry = fixture_old(OldAck(reservation.ticket()), &seal, Some(witness(&seal)));
        assert_eq!(accepted(&retry), Ok(()));
        assert_eq!(map.lookup(EPOCH, &seal.key), Ok(&seal.record));
    }

    #[test]
    fn retained_old_provider_and_tickets_refuse_after_stop_and_rearm() {
        let old = KeyMap::arm(EPOCH).unwrap();
        let provider = Arc::clone(&old);
        let reservation = old.reserve(EPOCH, Some(key(0))).unwrap();
        let pending = old.reserve(EPOCH, Some(key(1))).unwrap();
        let old_key = reservation.ticket().identity().1;
        assert_eq!(reservation.ticket().finish(&Ok(1)), Ok(()));
        old.invalidate();
        let new = KeyMap::arm(EPOCH + 1).unwrap();
        assert_eq!(new.reserve(EPOCH + 1, Some(key(0))).unwrap().ticket().finish(&Ok(2)), Ok(()));
        assert_eq!(provider.lookup(EPOCH, &old_key), Err(KmRefusal::KeyEpochStale));
        assert_eq!(provider.lookup(EPOCH + 1, &old_key), Err(KmRefusal::KeyEpochStale));
        assert_eq!(pending.ticket().finish(&Ok(3)), Err(KmRefusal::KeyEpochStale));
        assert_eq!(new.lookup(EPOCH, &old_key), Err(KmRefusal::KeyEpochStale));
        assert_eq!(new.lookup(EPOCH + 1, &old_key), Ok(&2));
    }

    #[test]
    fn matched_indirect_draw_and_sealed_ib_can_reserve() {
        let map = KeyMap::<u8>::arm(EPOCH).unwrap();
        let nested = DrawKey { depth: 1, callers: [0x1000, 0, 0, 0, 0, 0, 0, 0], ..key(0) };
        // DRAW_INDEX_INDIRECT is a draw in the entry, even without an IB path.
        assert!(map.reserve(EPOCH, Some(key(0))).is_ok());
        assert_eq!(map.reserve(EPOCH, None).err(), Some(KmRefusal::UnsealedIb));
        assert_eq!(map.lookup(EPOCH, &nested), Err(KmRefusal::KeyUnreserved));
        assert!(map.reserve(EPOCH, Some(nested)).is_ok());
        assert_eq!(map.refusal_count(KmRefusal::UnsealedIb), 1);
    }

    #[test]
    fn nested_untracked_draw_leaves_its_callers_ticket_unacknowledged() {
        let map = KeyMap::arm(EPOCH).unwrap();
        let ticket = map.reserve(EPOCH, Some(key(0))).unwrap().ticket();
        let identity = ticket.identity();
        let _outer = begin_old_route(Some(ticket)).unwrap();
        {
            let _nested = begin_old_route(None).unwrap();
            acknowledge_old();
            assert!(take_old_ack().is_none());
        }
        assert!(take_old_ack().is_none());
        acknowledge_old();
        assert_eq!(take_old_ack().unwrap().0.identity(), identity);
        acknowledge_old();
        assert!(take_old_ack().is_none());
    }

    #[test]
    fn stamp_off_reserves_no_keymap_storage() {
        assert!(KeyMap::<IssueRecord<()>>::arm(0).is_none());
    }

    // -- the live keymap on the whole Spot pass: peek, the ticket taken without a close, the refused attempt --

    #[test]
    fn peek_reads_a_slot_without_the_early_close_and_counts_nothing() {
        let map: Arc<KeyMap<u64>> = KeyMap::arm(EPOCH).unwrap();
        let reservation = map.reserve(EPOCH, Some(key(0))).unwrap();
        assert_eq!(map.peek(EPOCH, &key(0)), Peeked::Pending);
        assert_eq!(map.peek(EPOCH, &key(0)), Peeked::Pending, "a second peek still finds it pending");
        assert_eq!(map.peek(EPOCH, &key(1)), Peeked::Refused(KmRefusal::KeyUnreserved));
        assert_eq!(map.peek(EPOCH + 1, &key(0)), Peeked::Refused(KmRefusal::KeyEpochStale));
        for reason in KmRefusal::ALL { assert_eq!(map.refusal_count(reason), 0, "a peek counts nothing: {reason:?}"); }
        // No CAS: the owner's record still publishes, and a peek then reads it.
        assert_eq!(reservation.ticket().finish(&Ok(5)), Ok(()));
        assert_eq!(map.peek(EPOCH, &key(0)), Peeked::Ready(&5));
        assert_eq!(map.lookup(EPOCH, &key(0)), Ok(&5));
        // `lookup` is the closing read: after it the peek shows the closed slot, and the owner is late.
        let late = map.reserve(EPOCH, Some(key(2))).unwrap();
        assert_eq!(map.lookup(EPOCH, &key(2)), Err(KmRefusal::IssueFactsUnproven));
        assert_eq!(map.peek(EPOCH, &key(2)), Peeked::Refused(KmRefusal::IssueFactsUnproven));
        assert_eq!(late.ticket().finish(&Ok(6)), Err(KmRefusal::KeyIssueLate));
        // A duplicate key shows as the duplicate; a stopped map is stale.
        let _ = map.reserve(EPOCH, Some(key(3))).unwrap();
        assert_eq!(map.reserve(EPOCH, Some(key(3))).err(), Some(KmRefusal::KeyDuplicate));
        assert_eq!(map.peek(EPOCH, &key(3)), Peeked::Refused(KmRefusal::KeyDuplicate));
        map.invalidate();
        assert_eq!(map.peek(EPOCH, &key(0)), Peeked::Refused(KmRefusal::KeyEpochStale));
    }

    #[test]
    fn a_ticket_is_taken_from_a_pending_slot_only_and_closes_nothing() {
        let map: Arc<KeyMap<u64>> = KeyMap::arm(EPOCH).unwrap();
        let _a = map.reserve(EPOCH, Some(key(0))).unwrap();
        let ticket = map.issue_ticket_for(EPOCH, &key(0)).unwrap();
        assert_eq!(map.peek(EPOCH, &key(0)), Peeked::Pending, "taking the ticket did not close the slot");
        assert_eq!(ticket.finish(&Ok(1)), Ok(()));
        // Final already: late. Closed early by a reader: late. Duplicate: the duplicate. No slot: unreserved. Other epoch: stale.
        assert_eq!(map.issue_ticket_for(EPOCH, &key(0)).err(), Some(KmRefusal::KeyIssueLate));
        let _b = map.reserve(EPOCH, Some(key(1))).unwrap();
        assert!(map.lookup(EPOCH, &key(1)).is_err());
        assert_eq!(map.issue_ticket_for(EPOCH, &key(1)).err(), Some(KmRefusal::KeyIssueLate));
        let _c = map.reserve(EPOCH, Some(key(2))).unwrap();
        assert_eq!(map.reserve(EPOCH, Some(key(2))).err(), Some(KmRefusal::KeyDuplicate));
        assert_eq!(map.issue_ticket_for(EPOCH, &key(2)).err(), Some(KmRefusal::KeyDuplicate));
        assert_eq!(map.issue_ticket_for(EPOCH, &key(9)).err(), Some(KmRefusal::KeyUnreserved));
        assert_eq!(map.issue_ticket_for(EPOCH + 1, &key(0)).err(), Some(KmRefusal::KeyEpochStale));
        assert_eq!(map.refusal_count(KmRefusal::KeyIssueLate), 2);
    }

    #[test]
    fn a_refused_attempt_publishes_its_refusal_once_and_only_at_the_submit() {
        let map: Arc<KeyMap<IssueRecord<u64>>> = KeyMap::arm(EPOCH).unwrap();
        let attempt = refused_attempt(map.reserve(EPOCH, Some(key(0))).unwrap().ticket(), KmRefusal::IssueFactsUnproven);
        assert_eq!(map.peek(EPOCH, &key(0)), Peeked::Pending, "nothing before the settle");
        assert_eq!(publish_accepted(Some(&attempt), BatchDisposition::Submitted), Some(Err(KmRefusal::IssueFactsUnproven)));
        assert_eq!(publish_accepted(Some(&attempt), BatchDisposition::Submitted), None, "once");
        assert_eq!(map.peek(EPOCH, &key(0)), Peeked::Refused(KmRefusal::IssueFactsUnproven));
        // A batch that failed or was discarded publishes nothing, not even the refusal, and cannot retry it.
        for disposition in [BatchDisposition::Failed, BatchDisposition::Discarded] {
            let at = key(if matches!(disposition, BatchDisposition::Failed) { 1 } else { 2 });
            let attempt = refused_attempt(map.reserve(EPOCH, Some(at)).unwrap().ticket(), KmRefusal::IssueFactsUnproven);
            assert_eq!(publish_accepted(Some(&attempt), disposition), None);
            assert_eq!(publish_accepted(Some(&attempt), BatchDisposition::Submitted), None);
            assert_eq!(map.peek(EPOCH, &at), Peeked::Pending);
        }
    }
}
