//! Construction receipts and checked submission and recorder byte samples.

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};

use super::span::Mailbox;
use std::sync::OnceLock;

use crate::mem::{MAP_GEN, copy_checked_walk};

const CONSTRUCTION_CAP: usize = 4096;
const WRITE_CAP: usize = 4096;
const SCRATCH_BYTES: usize = 4096;

// Capture bit and published marker references share the lifecycle gate.
const ORDER_INIT: u32 = 1 << 31;
const CLIP_INIT: u32 = 1 << 30;
static LIVE: AtomicU32 = AtomicU32::new(0);
static INVALIDATED: AtomicU64 = AtomicU64::new(0);
static CONSTRUCTIONS: OnceLock<Mailbox<ConstructionBook>> = OnceLock::new();

pub(super) fn install() {
    CONSTRUCTIONS.get_or_init(|| {
        let slot = Mailbox::new();
        let _ = slot.put(ConstructionBook::new());
        slot
    });
}

fn with_book<T>(f: impl FnOnce(&mut ConstructionBook) -> T) -> Option<T> {
    CONSTRUCTIONS.get()?.try_update(f)
}

pub(crate) fn init_gate_address() -> u64 { LIVE.as_ptr() as u64 }

pub(crate) fn init_active() -> bool { LIVE.load(Relaxed) != 0 }

#[inline]
pub(crate) fn tracking() -> bool { LIVE.load(Relaxed) & !(ORDER_INIT | CLIP_INIT) != 0 }

pub(super) fn set_order_init(enabled: bool) {
    if enabled { LIVE.fetch_or(ORDER_INIT, Release); }
    else { LIVE.fetch_and(!ORDER_INIT, Release); }
}

pub(super) fn set_clip_init(enabled: bool) {
    if enabled { LIVE.fetch_or(CLIP_INIT, Release); }
    else { LIVE.fetch_and(!CLIP_INIT, Release); }
}

pub(super) fn set_capture(active: bool) {
    if active {
        LIVE.fetch_or(1, Release);
    } else {
        LIVE.fetch_and(!1, Release);
    }
}

struct Published;
impl Published {
    fn new() -> Self {
        LIVE.fetch_add(2, AcqRel);
        Self
    }
}
impl Drop for Published {
    fn drop(&mut self) {
        LIVE.fetch_sub(2, AcqRel);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Construction {
    object: u64,
    begin: u64,
    end: u64,
    construction: u64,
    backing: u64,
    capture: u64,
    mapping: u64,
    invalidated: u64,
}

impl Construction {
    pub(super) fn contains_submission(self, range: &Range<u64>) -> bool {
        range.start & 3 == 0 && self.begin <= range.start && range.end <= self.end
    }
}

struct Intent {
    id: Construction,
    confirmed: bool,
    submitted: u64,
    live: Arc<AtomicBool>,
}

impl Drop for Intent {
    fn drop(&mut self) {
        self.live.store(false, Release);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WriteOp {
    Address,
    CountSet,
    CountAdd,
    PacketCopy,
}

#[derive(Clone, Copy)]
#[allow(dead_code)]
struct WriteReceipt {
    id: Construction,
    start: u64,
    end: u64,
    op: WriteOp,
    sequence: u64,
}

struct ConstructionBook {
    by_object: BTreeMap<u64, u64>,
    by_backing: BTreeMap<u64, Intent>,
    receipts: VecDeque<WriteReceipt>,
}

impl ConstructionBook {
    const fn new() -> Self {
        Self { by_object: BTreeMap::new(), by_backing: BTreeMap::new(), receipts: VecDeque::new() }
    }

    fn retire(&mut self, object: u64) {
        if let Some(begin) = self.by_object.remove(&object) {
            self.by_backing.remove(&begin);
        }
    }

    fn intent(&mut self, id: Construction) {
        self.retire(id.object);
        while let Some((_, prior)) = self.by_backing.range(..id.end).next_back() {
            if prior.id.end <= id.begin { break; }
            let object = prior.id.object;
            self.retire(object);
        }
        if self.by_object.len() >= CONSTRUCTION_CAP {
            self.by_object.clear();
            self.by_backing.clear();
        }
        self.by_object.insert(id.object, id.begin);
        self.by_backing.insert(id.begin, Intent { id, confirmed: false, submitted: 0, live: Arc::new(AtomicBool::new(true)) });
    }

    fn confirm(&mut self, object: u64, backing: Range<u64>, capture: u64, invalidated: u64) -> Option<Construction> {
        let begin = self.by_object.get(&object)?;
        let intent = self.by_backing.get_mut(begin)?;
        let id = intent.id;
        if id.begin != backing.start || id.end != backing.end || id.capture != capture || id.invalidated != invalidated {
            return None;
        }
        intent.confirmed = true;
        Some(id)
    }

    fn submission_stamp(&self, id: Construction) -> Option<u64> {
        self.by_backing.get(&id.begin)
            .filter(|entry| entry.confirmed && entry.id == id)
            .map(|entry| entry.submitted)
    }

    #[cfg(test)]
    fn contains(&self, id: Construction) -> bool {
        self.submission_stamp(id).is_some()
    }

    fn note_accepted(&mut self, buffers: &[(u64, u32)], sequence: u64) {
        for &(start, words) in buffers {
            let Some(end) = start.checked_add(u64::from(words) * 4).filter(|&end| end > start) else {
                continue;
            };
            let first = self.by_backing.range(..=start).next_back().map_or(start, |(&base, _)| base);
            for (_, intent) in self.by_backing.range_mut(first..end) {
                if start < intent.id.end {
                    intent.submitted = sequence;
                }
            }
        }
    }

    fn prepare_write(&self, object: Option<u64>, start: u64, bytes: u64, op: WriteOp, invalidated: u64) -> Option<WriteTicket> {
        let end = start.checked_add(bytes).filter(|&end| end > start)?;
        let (_, intent) = self.by_backing.range(..=start).next_back()?;
        let id = intent.id;
        if end > id.end || id.invalidated != invalidated || object.is_some_and(|o| o != id.object) {
            return None;
        }
        Some(WriteTicket { id, start, end, op })
    }

    fn complete_write(&mut self, write: WriteTicket, invalidated: u64) {
        let WriteTicket { id, start, end, op } = write;
        if id.invalidated != invalidated || self.by_backing.get(&id.begin).is_none_or(|entry| entry.id != id) {
            return;
        }
        if self.receipts.len() == WRITE_CAP { self.receipts.pop_front(); }
        self.receipts.push_back(WriteReceipt { id, start, end, op, sequence: super::span::serial() });
    }
}

pub(crate) fn init_intent(object: u64, begin: u64, end: u64) {
    let invalidated = INVALIDATED.load(Acquire);
    if with_book(|book| {
        if object == 0 || begin == 0 || (object | begin | end) & 3 != 0 || end <= begin || end - begin > 1 << 30 {
            book.retire(object);
            return;
        }
        let generation = super::span::serial();
        book.intent(Construction {
            object, begin, end, construction: generation, backing: generation,
            capture: super::span::capture_generation(), mapping: MAP_GEN.load(Acquire), invalidated,
        });
    }).is_none() {
        INVALIDATED.fetch_add(1, AcqRel);
    }
}

#[inline]
pub(crate) fn invalidate_grow(object: u64) -> bool {
    if !tracking() { return false; }
    retire(object);
    true
}

pub(crate) fn retire(object: u64) {
    if with_book(|book| book.retire(object)).is_none() {
        INVALIDATED.fetch_add(1, AcqRel);
    }
}

pub(super) fn confirm(object: u64, backing: Range<u64>, capture: u64) -> Option<(Construction, u64)> {
    let (id, stamp) = with_book(|book| {
        let id = book.confirm(object, backing, capture, INVALIDATED.load(Acquire))?;
        Some((id, book.submission_stamp(id)?))
    })??;
    super::span::mapping_unchanged(id.mapping, id.begin..id.end).then_some((id, stamp))
}

pub(super) fn unsubmitted(id: Construction, stamp: u64) -> bool {
    id.invalidated == INVALIDATED.load(Acquire)
        && with_book(|book| book.submission_stamp(id)) == Some(Some(stamp))
        && super::span::mapping_unchanged(id.mapping, id.begin..id.end)
}

/// Called in graphics queue order even when this submission has no marker.
pub(in crate::gpu) fn note_acceptance(buffers: &[(u64, u32)], sequence: u64) {
    if LIVE.load(Relaxed) & 1 == 0 { return; }
    if with_book(|book| book.note_accepted(buffers, sequence)).is_none() {
        // Missing the acceptance would let a late close claim a later submit.
        INVALIDATED.fetch_add(1, AcqRel);
    }
}

pub(crate) struct WriteTicket {
    id: Construction,
    start: u64,
    end: u64,
    op: WriteOp,
}

pub(crate) fn prepare_write(object: Option<u64>, start: u64, bytes: u64, op: WriteOp) -> Option<WriteTicket> {
    with_book(|book| book.prepare_write(object, start, bytes, op, INVALIDATED.load(Acquire)))?
}

impl WriteTicket {
    pub(crate) fn complete(self) {
        let _ = with_book(|book| book.complete_write(self, INVALIDATED.load(Acquire)));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum HashError {
    InvalidRange,
    Unreadable,
    ExecutionImage,
}

pub(in crate::gpu) struct Digest {
    value: u64,
    bytes: u64,
    mapping: u64,
    construction: Construction,
    live: Arc<AtomicBool>,
    _published: Published,
}

thread_local! {
    static SCRATCH: RefCell<[u8; SCRATCH_BYTES]> = const { RefCell::new([0; SCRATCH_BYTES]) };
}

fn hash(
    range: Range<u64>,
    image: Option<&[u32]>,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), HashError>,
) -> Result<u64, HashError> {
    let size = range.end.checked_sub(range.start).filter(|&n| n > 0).ok_or(HashError::InvalidRange)?;
    if (range.start | range.end) & 3 != 0 { return Err(HashError::InvalidRange); }
    if image.is_some_and(|words| words.len() as u64 != size / 4) { return Err(HashError::ExecutionImage); }
    SCRATCH.with(|scratch| {
        let mut scratch = scratch.try_borrow_mut().map_err(|_| HashError::Unreadable)?;
        let mut address = range.start;
        let mut value = super::super::BUFFER_HASH_SEED;
        let mut image_changed = false;
        while address < range.end {
            let n = (range.end - address).min(SCRATCH_BYTES as u64) as usize;
            read(address, &mut scratch[..n])?;
            for (i, word) in scratch[..n].chunks_exact(4).enumerate() {
                let word = u32::from_le_bytes(word.try_into().unwrap());
                image_changed |= image.is_some_and(|words| words[((address - range.start) / 4) as usize + i] != word);
                value = super::super::fold_buffer_hash(value, word);
            }
            address += n as u64;
        }
        if image_changed { Err(HashError::ExecutionImage) } else { Ok(value) }
    })
}

fn read_hash(range: Range<u64>, mapping: u64, image: Option<&[u32]>, counts: Option<&HashCounts>) -> Result<u64, HashError> {
    let before = counts.map(|_| super::super::flightrec::now());
    let mut copied = 0u64;
    let result = hash(range, image, |address, bytes| {
        copy_checked_walk(address, bytes, mapping).map_err(|_| HashError::Unreadable)?;
        copied += bytes.len() as u64;
        Ok(())
    });
    if let Some((counts, before)) = counts.zip(before) {
        let ticks = super::super::flightrec::now().saturating_sub(before);
        counts.reads.fetch_add(1, Relaxed);
        counts.bytes.fetch_add(copied, Relaxed);
        counts.ticks.fetch_add(ticks, Relaxed);
    }
    result
}

impl Digest {
    pub(super) fn seal(id: Construction, stamp: u64, range: Range<u64>, mapping: u64, counts: Option<&HashCounts>) -> Result<Self, HashError> {
        let published = Published::new();
        if !unsubmitted(id, stamp) || range.start < id.begin || range.end > id.end {
            return Err(HashError::Unreadable);
        }
        let value = read_hash(range.clone(), mapping, None, counts)?;
        let live = with_book(|book| {
            let intent = book.by_backing.get(&id.begin)?;
            (intent.confirmed && intent.id == id && intent.submitted == stamp).then(|| intent.live.clone())
        }).flatten().ok_or(HashError::Unreadable)?;
        if id.invalidated != INVALIDATED.load(Acquire) || !super::span::mapping_unchanged(id.mapping, id.begin..id.end) {
            return Err(HashError::Unreadable);
        }
        Ok(Self { value, bytes: range.end - range.start, mapping, construction: id, live, _published: published })
    }

    // The recorder checks the title's published lifetime without claiming its book.
    fn construction_is_live(&self) -> bool {
        let id = self.construction;
        self.live.load(Acquire) && id.invalidated == INVALIDATED.load(Acquire)
            && super::span::mapping_unchanged(id.mapping, id.begin..id.end)
    }

    fn compare(&self, range: Range<u64>, image: Option<&[u32]>, counts: Option<&HashCounts>) -> Result<bool, HashError> {
        if range.end.checked_sub(range.start) != Some(self.bytes)
            || !self.construction_is_live()
            || !super::span::mapping_unchanged(self.mapping, range.clone())
        {
            return Err(HashError::Unreadable);
        }
        let value = read_hash(range, MAP_GEN.load(Acquire), image, counts)?;
        if !self.construction_is_live() { return Err(HashError::Unreadable); }
        Ok(self.value == value)
    }
}

#[derive(Clone, Copy)]
#[repr(usize)]
pub(in crate::gpu) enum Refusal {
    NoSeal,
    OverlappingHelper,
    LateFill,
    Nesting,
    UnknownReplay,
    ChangedAfterSeal,
    UnsettledLegacy,
}

use std::fmt::Write;

const REASONS: usize = 7;
const EPOCHS_KEPT: usize = 16;
struct ScoreSlot {
    value: Mailbox<Option<Arc<Score>>>,
    lost_epoch: AtomicU64,
}

static SCORES: OnceLock<[ScoreSlot; EPOCHS_KEPT]> = OnceLock::new();

#[derive(Default)]
pub(super) struct HashCounts {
    reads: AtomicU64,
    bytes: AtomicU64,
    ticks: AtomicU64,
}

#[derive(Default)]
pub(super) struct Score {
    epoch: u64,
    sealed: AtomicU64,
    hash_equal: AtomicU64,
    handed_over: AtomicU64,
    pre: AtomicU64,
    after: AtomicU64,
    reasons: [AtomicU64; REASONS],
    pending: AtomicU64,
    lookahead_bounded: AtomicU64,
    chunks_split: AtomicU64,
    held_flushed: AtomicU64,
    split_ticks: AtomicU64,
    seal_hash: HashCounts,
    marker_hash: HashCounts,
}

impl Score {
    pub(super) fn arm(epoch: u64) -> Result<Arc<Self>, &'static str> {
        let score = Arc::new(Self { epoch, ..Self::default() });
        let slots = SCORES.get_or_init(|| std::array::from_fn(|_| {
            let value = Mailbox::new();
            let _ = value.put(None);
            ScoreSlot { value, lost_epoch: AtomicU64::new(0) }
        }));
        let slot = &slots[epoch as usize % EPOCHS_KEPT];
        slot.value.try_update(|stored| *stored = Some(score.clone()))
            .ok_or("handover score slot busy")?;
        Ok(score)
    }

    fn refusal(&self, after_seal: bool, reason: Refusal) {
        self.reasons[reason as usize].fetch_add(1, Relaxed);
        let count = if after_seal { &self.after } else { &self.pre };
        count.fetch_add(1, Relaxed);
    }

    pub(super) fn render(&self, out: &mut String, flips: usize, hz: u64) {
        let number = |counter: &AtomicU64| counter.load(Relaxed);
        let us = |ticks: u64, count: u64| {
            if count == 0 || hz == 0 { "unavailable".to_owned() }
            else { format!("{:.3}", ticks as f64 * 1e6 / (hz as f64 * count as f64)) }
        };
        let pending_before = self.pending.load(Acquire);
        let handovers = number(&self.handed_over);
        let sealed = number(&self.sealed);
        let equal = number(&self.hash_equal);
        let pre = number(&self.pre);
        let after = number(&self.after);
        let [no_seal, overlapping_helper, late_fill, nesting, unknown_replay, changed_after_seal, unsettled_legacy] =
            std::array::from_fn(|i| number(&self.reasons[i]));
        let lost = SCORES.get().is_some_and(|slots|
            slots[self.epoch as usize % EPOCHS_KEPT].lost_epoch.load(Acquire) == self.epoch);
        let pending = pending_before.max(self.pending.load(Acquire)) + u64::from(lost);
        let epoch = self.epoch;
        let _ = writeln!(out, "NPASS HANDOVER label=S epoch={epoch} owner=LEGACY sealed={sealed} hash_equal={equal} handed_over={handovers} refused_preseal={pre} refused_after_seal={after} no_seal={no_seal} overlapping_helper={overlapping_helper} late_fill={late_fill} nesting={nesting} unknown_replay={unknown_replay} changed_after_seal={changed_after_seal} unsettled_legacy={unsettled_legacy} pending={pending} score_lookup_lost={}", u8::from(lost));
        let split = number(&self.split_ticks);
        let _ = writeln!(out, "NPASS SPLIT label=S epoch={epoch} lookahead_bounded={} chunks_split={} held_flushed={} split_ticks={split} hz={hz} split_us_per_flip={} split_us_per_handover={}",
            number(&self.lookahead_bounded), number(&self.chunks_split), number(&self.held_flushed), us(split, flips as u64), us(split, handovers));
        let seal = number(&self.seal_hash.ticks);
        let marker = number(&self.marker_hash.ticks);
        let _ = writeln!(out, "NPASS HASH label=S epoch={epoch} seal_reads={} marker_reads={} seal_bytes={} marker_bytes={} seal_ticks={seal} marker_ticks={marker} hz={hz} seal_us_per_flip={} marker_us_per_flip={} hash_us_per_flip={}",
            number(&self.seal_hash.reads), number(&self.marker_hash.reads),
            number(&self.seal_hash.bytes), number(&self.marker_hash.bytes),
            us(seal, flips as u64), us(marker, flips as u64), us(seal.saturating_add(marker), flips as u64));
    }
}

fn score_at(epoch: u64) -> Option<Arc<Score>> {
    if epoch == 0 { return None; }
    thread_local! {
        static LAST: RefCell<Option<Arc<Score>>> = const { RefCell::new(None) };
    }
    LAST.with(|cache| {
        if let Some(score) = cache.borrow().as_ref().filter(|score| score.epoch == epoch) {
            return Some(score.clone());
        }
        let slot = &SCORES.get()?[epoch as usize % EPOCHS_KEPT];
        let score = slot.value.try_update(|stored| stored.as_ref().filter(|score| score.epoch == epoch).cloned())
            .unwrap_or_else(|| {
                // A missing score leaves this window incomplete.
                slot.lost_epoch.fetch_max(epoch, Release);
                None
            })?;
        *cache.borrow_mut() = Some(score.clone());
        Some(score)
    })
}

pub(in crate::gpu) fn bounded_lookahead(epoch: Option<u64>) {
    if let Some(score) = epoch.and_then(score_at) {
        score.lookahead_bounded.fetch_add(1, Relaxed);
    }
}

pub(in crate::gpu) fn split_chunk_plan(epoch: Option<u64>) {
    if let Some(score) = epoch.and_then(score_at) {
        score.chunks_split.fetch_add(1, Relaxed);
    }
}

/// The original epoch owns the attempt through title close and queue exposure.
pub(super) struct Attempt {
    score: Arc<Score>,
    pending: AtomicBool,
}

impl Attempt {
    pub(super) fn begin(epoch: u64) -> Option<Self> {
        score_at(epoch).map(Self::with_score)
    }

    fn with_score(score: Arc<Score>) -> Self {
        score.pending.fetch_add(1, AcqRel);
        Self { score, pending: AtomicBool::new(true) }
    }

    fn ack(&self) {
        if self.pending.swap(false, AcqRel) {
            self.score.pending.fetch_sub(1, Release);
        }
    }

    pub(super) fn preseal(&self, reason: Refusal) {
        if self.pending.swap(false, AcqRel) {
            self.score.refusal(false, reason);
            self.score.pending.fetch_sub(1, Release);
        }
    }

    pub(super) fn seal_hash(&self) -> &HashCounts { &self.score.seal_hash }
}

impl Drop for Attempt {
    fn drop(&mut self) { self.ack(); }
}

pub(in crate::gpu) struct SplitTime(Option<(Arc<Score>, u64)>);

impl SplitTime {
    fn start(score: Option<Arc<Score>>) -> Self {
        Self(score.map(|score| (score, super::super::flightrec::now())))
    }
}

impl Drop for SplitTime {
    fn drop(&mut self) {
        if let Some((score, before)) = self.0.take() {
            score.split_ticks.fetch_add(super::super::flightrec::now().saturating_sub(before), Relaxed);
        }
    }
}

use std::sync::Arc;
use super::span::Submitted;

impl Submitted {
    pub(in crate::gpu) fn marker_contains(&self, ordinal: usize, at: u64) -> bool {
        self.spans.iter().any(|span| span.accepted_ordinal as usize == ordinal
            && span.digest.is_some() && span.walk.bytes.contains(&at))
    }

    pub(in crate::gpu) fn first_entry(&self, ordinal: usize, after: u64) -> Option<u64> {
        self.spans.iter()
            .find(|span| span.accepted_ordinal as usize == ordinal && span.digest.is_some() && span.walk.bytes.start >= after)
            .map(|span| span.walk.bytes.start)
    }
}

const REWINDS_KEPT: usize = 128;

#[derive(Default)]
pub(in crate::gpu) struct Rewinds(Vec<Occurrence>);

impl Rewinds {
    pub(in crate::gpu) fn take(&mut self, submission: &Arc<Submitted>, ordinal: usize) -> Option<Occurrence> {
        let index = self.0.iter().position(|item| item.matches(submission, ordinal))?;
        Some(self.0.remove(index))
    }

    pub(in crate::gpu) fn keep(&mut self, item: Occurrence) {
        if !item.known { return; }
        if self.0.len() == REWINDS_KEPT { self.0.remove(0); }
        self.0.push(item);
    }

    pub(in crate::gpu) fn clear(&mut self) {
        self.0.clear();
    }
}

pub(in crate::gpu) struct Occurrence {
    submission: Arc<Submitted>,
    ordinal: usize,
    invocation: u64,
    next: usize,
    end: usize,
    inside: bool,
    compared: bool,
    disposition: Option<Attempt>,
    known: bool,
}

impl Occurrence {
    pub(in crate::gpu) fn new(submission: &Arc<Submitted>, ordinal: usize, start: u64, known: bool) -> Option<Self> {
        let spans = &submission.spans;
        let next = spans.partition_point(|span| (span.accepted_ordinal as usize) < ordinal);
        let end = spans.partition_point(|span| (span.accepted_ordinal as usize) <= ordinal);
        if spans[next..end].iter().all(|span| span.digest.is_none()) {
            return None;
        }
        let mut this = Self { submission: submission.clone(), ordinal, invocation: super::span::serial(),
            next, end, inside: false, compared: false, disposition: None, known };
        this.skip_diagnostics();
        this.advance_past(start);
        Some(this)
    }

    pub(in crate::gpu) fn matches(&self, submission: &Arc<Submitted>, ordinal: usize) -> bool {
        Arc::ptr_eq(&self.submission, submission) && self.ordinal == ordinal
    }

    fn skip_diagnostics(&mut self) {
        while self.next < self.end && self.submission.spans[self.next].digest.is_none() {
            self.next += 1;
        }
    }

    fn advance(&mut self) {
        self.next += 1;
        self.compared = false;
        self.inside = false;
        self.skip_diagnostics();
    }

    pub(in crate::gpu) fn span(&self) -> Option<&Range<u64>> {
        (self.next < self.end).then(|| &self.submission.spans[self.next].walk.bytes)
    }

    pub(in crate::gpu) fn epoch(&self) -> u64 {
        self.span().map_or(0, |_| self.submission.spans[self.next].walk.id.epoch)
    }

    pub(in crate::gpu) fn inside(&self) -> bool { self.inside }

    pub(in crate::gpu) fn boundary(&self) -> Option<u64> {
        self.span().map(|range| if self.inside { range.end } else { range.start })
    }

    pub(in crate::gpu) fn advance_past(&mut self, cursor: u64) {
        while self.boundary().is_some_and(|edge| edge < cursor) {
            self.refuse(Refusal::UnknownReplay);
        }
        if self.inside && self.span().is_some_and(|range| cursor < range.start) {
            self.refuse(Refusal::UnknownReplay);
        }
    }

    pub(in crate::gpu) fn invalidate(&mut self) {
        while self.span().is_some() {
            self.refuse(Refusal::UnknownReplay);
        }
    }

    fn attempt(&self) -> Option<&Attempt> {
        self.submission.spans.get(self.next)?.walk.attempt.as_ref()
    }

    pub(in crate::gpu) fn split_time(&self) -> SplitTime {
        SplitTime::start(self.attempt().map(|attempt| attempt.score.clone()))
    }

    pub(in crate::gpu) fn refuse(&mut self, reason: Refusal) {
        if let Some(attempt) = self.disposition.take() {
            attempt.score.refusal(true, reason);
        } else if let Some(attempt) = self.attempt() {
            // A transfer that never reached the entry earns no execution seal.
            attempt.ack();
        }
        self.advance();
    }

    pub(in crate::gpu) fn reached(&mut self) {
        if self.compared { return; }
        self.compared = true;
        if let Some(attempt) = self.attempt() {
            let score = attempt.score.clone();
            let disposition = Attempt::with_score(score.clone());
            score.sealed.fetch_add(1, Relaxed);
            attempt.ack();
            self.disposition = Some(disposition);
        }
    }

    pub(in crate::gpu) fn finish(&mut self) {
        if let Some(attempt) = self.disposition.take() {
            attempt.score.handed_over.fetch_add(1, Relaxed);
        }
        self.advance();
    }

    pub(in crate::gpu) fn resolve_at_entry<'a>(&mut self, queue: u32, sequence: u64, expected: impl FnOnce(Range<u64>) -> Result<Option<&'a [u32]>, HashError>) {
        self.resolve_with(queue, sequence, |digest, range, counts| {
            expected(range.clone()).and_then(|image| digest.compare(range, image, counts))
        });
    }

    fn resolve_with(&mut self, queue: u32, sequence: u64,
        compare: impl FnOnce(&Digest, Range<u64>, Option<&HashCounts>) -> Result<bool, HashError>,
    ) {
        if !self.known || self.submission.queue != queue || self.submission.sequence != sequence || self.invocation == 0 {
            self.refuse(Refusal::UnknownReplay);
            return;
        }
        let span = &self.submission.spans[self.next];
        let range = span.walk.bytes.clone();
        let counts = self.disposition.as_ref().map(|attempt| &attempt.score.marker_hash);
        let result = compare(span.digest.as_ref().unwrap(), range, counts);
        let _split = self.split_time();
        // This records the comparison. Exit settlement separately records
        // the disposition, so an unproved transfer after an equal comparison
        // cannot be mistaken for a clean hand-over in the done-list.
        match result {
            Ok(true) => {
                if let Some(attempt) = &self.disposition {
                    attempt.score.hash_equal.fetch_add(1, Relaxed);
                }
                self.inside = true;
            }
            Ok(false) | Err(HashError::ExecutionImage) => self.refuse(Refusal::ChangedAfterSeal),
            Err(_) => self.refuse(Refusal::NoSeal),
        }
    }
}

impl Drop for Occurrence {
    fn drop(&mut self) {
        if let Some(attempt) = self.disposition.take() {
            attempt.score.refusal(true, Refusal::UnknownReplay);
        }
        for span in &self.submission.spans[self.next..self.end] {
            if let Some(attempt) = &span.walk.attempt { attempt.ack(); }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::span::{SubmitEntry, accepted_extents, exclusive_spans, fixture_exposure_refused, fixture_marker};
    use crate::gpu::{GFX, cp::planner_packet_fits};

    const BASE: u64 = 0x1000;
    const NOP: u32 = 0x80000000;
    const STATE: u32 = 0xc0016900;
    const DRAW: u32 = 0xc0012d00;
    const DISPATCH: u32 = 0xc0031500;

    fn construction(generation: u64) -> Construction {
        Construction { object: 0x8000, begin: BASE, end: BASE + 0x1000,
            construction: generation, backing: generation, capture: 1, mapping: 1, invalidated: 0 }
    }

    fn hash_words(words: &[u32], range: Range<u64>, image: Option<&[u32]>) -> Result<u64, HashError> {
        hash(range, image, |at, out| {
            let from = ((at - BASE) / 4) as usize;
            let values = words.get(from..from + out.len() / 4).ok_or(HashError::Unreadable)?;
            for (dst, word) in out.chunks_exact_mut(4).zip(values) {
                dst.copy_from_slice(&word.to_le_bytes());
            }
            Ok(())
        })
    }

    fn marker(words: &[u32], range: Range<u64>, score: &Arc<Score>) -> super::super::span::Sealed {
        let digest = Digest {
            value: hash_words(words, range.clone(), None).unwrap(),
            bytes: range.end - range.start, mapping: 1, construction: construction(1), live: Arc::new(AtomicBool::new(true)),
            _published: Published::new(),
        };
        fixture_marker(2, 0, BASE..BASE + words.len() as u64 * 4, range, digest,
            Some(Attempt::with_score(score.clone())))
    }

    fn submit(spans: Vec<super::super::span::Sealed>) -> Arc<Submitted> {
        Arc::new(Submitted { queue: GFX, sequence: 7, entries: Box::new([]), order: None, spans: spans.into_boxed_slice() })
    }

    fn test_score() -> Arc<Score> {
        Arc::new(Score { epoch: 1, ..Score::default() })
    }

    fn compare_fixture(occurrence: &mut Occurrence, words: &[u32], image: Option<&[u32]>) {
        occurrence.reached();
        occurrence.resolve_with(GFX, 7, |digest, range, _| {
            hash_words(words, range, image).map(|value| value == digest.value)
        });
    }

    #[test]
    fn completed_hle_storage_operations_carry_the_exact_range() {
        let mut book = ConstructionBook::new();
        let id = construction(1);
        book.intent(id);
        let mut bytes = [0, 0, 0, 0, NOP];
        bytes[1..3].copy_from_slice(&[123, 456]);
        let write = book.prepare_write(None, BASE + 4, 8, WriteOp::Address, 0).unwrap();
        book.complete_write(write, 0);
        bytes[3] = 10;
        let write = book.prepare_write(None, BASE + 12, 4, WriteOp::CountSet, 0).unwrap();
        book.complete_write(write, 0);
        bytes[3] += 5;
        let write = book.prepare_write(None, BASE + 12, 4, WriteOp::CountAdd, 0).unwrap();
        book.complete_write(write, 0);
        bytes[4] = 0xc0000000;
        let write = book.prepare_write(Some(id.object), BASE + 16, 4, WriteOp::PacketCopy, 0).unwrap();
        book.complete_write(write, 0);
        assert!(book.prepare_write(Some(id.object + 1), BASE + 16, 4, WriteOp::PacketCopy, 0).is_none());
        assert!(book.prepare_write(None, BASE + 16, 0, WriteOp::Address, 0).is_none());
        let receipts: Vec<_> = book.receipts.iter().map(|r| (r.id, r.start, r.end, r.op)).collect();
        assert_eq!(receipts, [
            (id, BASE + 4, BASE + 12, WriteOp::Address),
            (id, BASE + 12, BASE + 16, WriteOp::CountSet),
            (id, BASE + 12, BASE + 16, WriteOp::CountAdd),
            (id, BASE + 16, BASE + 20, WriteOp::PacketCopy),
        ]);
        assert!(book.receipts.iter().zip(book.receipts.iter().skip(1)).all(|(a, b)| a.sequence < b.sequence));
        assert_eq!(book.confirm(id.object, id.begin..id.end, 1, 0), Some(id));
        let score = test_score();
        let submission = submit(vec![marker(&bytes, BASE..BASE + 20, &score)]);
        let mut occurrence = Occurrence::new(&submission, 0, BASE, true).unwrap();
        compare_fixture(&mut occurrence, &bytes, None);
        occurrence.finish();
        assert_eq!(score.handed_over.load(Relaxed), 1);
    }

    #[test]
    fn hard_boundaries_survive_same_address_reuse_and_filtered_submit() {
        let mut book = ConstructionBook::new();
        let first = construction(2);
        let second = construction(3);
        book.intent(first);
        assert_eq!(book.confirm(first.object, first.begin..first.end, 1, 0), Some(first));
        let stamp = book.submission_stamp(first);
        book.note_accepted(&[(0x4000, 4)], 7);
        assert_eq!(book.submission_stamp(first), stamp);
        book.note_accepted(&[(BASE, 4)], 8);
        assert_eq!(book.submission_stamp(first), Some(8));
        assert_ne!(book.submission_stamp(first), stamp);
        let stale = book.prepare_write(None, BASE + 4, 8, WriteOp::Address, 0).unwrap();
        book.intent(second);
        book.complete_write(stale, 0);
        assert!(book.receipts.is_empty());
        assert!(!book.contains(first));
        assert_eq!(book.confirm(first.object, first.begin..first.end, 2, 0), None);
        assert_eq!(book.confirm(first.object, first.begin..first.end, 1, 0), Some(second));
        book.retire(second.object);
        assert!(!book.contains(second));
        let entries = [
            SubmitEntry { address: 0, words: 0, original: 0, accepted: None },
            SubmitEntry { address: 0, words: 4, original: 1, accepted: None },
            SubmitEntry { address: BASE, words: 8, original: 2, accepted: Some(0) },
        ];
        assert_eq!(accepted_extents(&[(BASE, 8)], &entries), [(0, 2, BASE..BASE + 32)]);
        let words = [NOP; 8];
        let score = test_score();
        let mut spans = vec![marker(&words, BASE..BASE + 8, &score), marker(&words, BASE + 8..BASE + 16, &score)];
        assert_eq!(exclusive_spans(&spans), [true, true]);
        spans.insert(0, marker(&words, BASE..BASE + 12, &score));
        assert_eq!(exclusive_spans(&spans), [false, false, false]);
    }

    #[test]
    fn retained_pointer_and_preseal_fill_need_no_write_receipt() {
        assert!(fixture_exposure_refused(BASE..BASE + 12));
        for filled in [false, true] {
            let score = test_score();
            let mut words = [STATE, 0, 4];
            if filled { words[2] = 9; }
            let submission = submit(vec![marker(&words, BASE..BASE + 12, &score)]);
            let mut occurrence = Occurrence::new(&submission, 0, BASE, true).unwrap();
            compare_fixture(&mut occurrence, &words, None);
            assert_eq!(occurrence.boundary(), Some(BASE + 12));
            occurrence.finish();
            assert_eq!(score.hash_equal.load(Relaxed), 1);
            assert_eq!(score.handed_over.load(Relaxed), 1);
            assert_eq!(score.reasons[Refusal::LateFill as usize].load(Relaxed), 0);
        }
    }

    #[test]
    fn changed_header_payload_and_execution_image_refuse_at_the_entry() {
        for change in [0, 2, 3, 4] {
            let sealed = [STATE, 0, 4, NOP, NOP];
            let score = test_score();
            let submission = submit(vec![marker(&sealed, BASE..BASE + 12, &score)]);
            let mut live = sealed;
            let mut fetched = sealed;
            if change == 4 { fetched[2] ^= 1; }
            else { live[change] ^= 1 << 16; }
            let mut occurrence = Occurrence::new(&submission, 0, BASE, true).unwrap();
            let image = (change == 4).then_some(&fetched[..3]);
            compare_fixture(&mut occurrence, &live, image);
            assert_eq!(score.sealed.load(Relaxed), 1);
            if change == 3 {
                assert_eq!(occurrence.boundary(), Some(BASE + 12));
                occurrence.finish();
                assert_eq!(score.handed_over.load(Relaxed), 1);
            } else {
                assert_eq!(occurrence.boundary(), None);
                assert_eq!(score.handed_over.load(Relaxed), 0);
                assert_eq!(score.reasons[Refusal::ChangedAfterSeal as usize].load(Relaxed), 1);
                assert_eq!(live[0], if change == 0 { STATE ^ (1 << 16) } else { STATE });
            }
        }
        assert_eq!(hash_words(&[STATE], BASE..BASE + 12, None), Err(HashError::Unreadable));
        assert_eq!(hash_words(&[STATE], BASE + 1..BASE + 4, None), Err(HashError::InvalidRange));
        assert_eq!(hash_words(&[], BASE..BASE, None), Err(HashError::InvalidRange));
    }

    #[derive(Debug, PartialEq, Eq)]
    enum Event {
        Header(u64),
        PrefixSettled,
        Decide(u64),
        ExitSettled(u64),
        Draw(u32),
        Dispatch(u32),
    }

    fn fake_record(words: &[u32], submission: Option<&Arc<Submitted>>) -> Vec<Event> {
        let mut log = Vec::new();
        let mut occurrence = submission.and_then(|submission| Occurrence::new(submission, 0, BASE, true));
        let end = BASE + words.len() as u64 * 4;
        let mut at = BASE;
        let mut state = 0;
        let mut prefix = true;
        while at <= end {
            if let Some(marker) = &mut occurrence {
                marker.advance_past(at);
                if marker.boundary() == Some(at) && marker.inside() {
                    log.push(Event::ExitSettled(at));
                    marker.finish();
                }
                if marker.boundary() == Some(at) {
                    if prefix {
                        log.push(Event::PrefixSettled);
                        prefix = false;
                    }
                    log.push(Event::Decide(at));
                    compare_fixture(marker, words, None);
                }
            }
            if at == end { break; }
            log.push(Event::Header(at));
            let i = ((at - BASE) / 4) as usize;
            let header = words[i];
            match header {
                STATE => state = words[i + 2],
                DRAW => log.push(Event::Draw(state)),
                DISPATCH => log.push(Event::Dispatch(state)),
                _ => {}
            }
            at += if header == NOP { 4 } else { 4 * (u64::from((header >> 16) & 0x3fff) + 2) };
        }
        log
    }

    #[test]
    fn recorder_settles_touching_and_buffer_end_markers_in_legacy_order() {
        let words = [NOP, STATE, 0, 42, DRAW, 0, 0, DISPATCH, 0, 0, 0, 0];
        let entry = BASE + 4;
        let end = BASE + 48;
        let score = test_score();
        let submission = submit(vec![
            marker(&words, entry..BASE + 16, &score),
            marker(&words, BASE + 16..BASE + 28, &score),
            marker(&words, BASE + 28..end, &score),
        ]);
        let plan = |limit| {
            let mut at = BASE;
            let mut headers = Vec::new();
            while at < limit {
                let header = words[((at - BASE) / 4) as usize];
                if !planner_packet_fits(at, limit, header) { break; }
                headers.push(at);
                at += if header == NOP { 4 } else { 4 * (u64::from((header >> 16) & 0x3fff) + 2) };
            }
            headers
        };
        let unfenced = plan(end);
        assert!(unfenced.contains(&entry));
        let prefix = plan(submission.first_entry(0, BASE).unwrap());
        assert_eq!(prefix, [BASE]);
        assert!(!planner_packet_fits(entry, entry, STATE));
        assert!(!planner_packet_fits(entry, BASE + 12, STATE));
        assert!(!planner_packet_fits(entry, end, 0xc0003800)); // Short multi-draw payload.
        let marked = fake_record(&words, Some(&submission));
        assert_eq!(marked, [
            Event::Header(BASE), Event::PrefixSettled, Event::Decide(entry),
            Event::Header(entry), Event::ExitSettled(BASE + 16), Event::Decide(BASE + 16),
            Event::Header(BASE + 16), Event::Draw(42), Event::ExitSettled(BASE + 28),
            Event::Decide(BASE + 28), Event::Header(BASE + 28), Event::Dispatch(42), Event::ExitSettled(end),
        ]);
        let ordinary = fake_record(&words, None);
        let effects: Vec<_> = marked.into_iter().filter(|event| matches!(event, Event::Header(_) | Event::Draw(_) | Event::Dispatch(_))).collect();
        assert_eq!(effects, ordinary);
        assert_eq!(score.handed_over.load(Relaxed), 3);
        assert_eq!(score.pending.load(Acquire), 0);
    }

    // The score of a replay and helper-overlap flow (sealed 3, handed over 2, one overlapping helper),
    // as the S window prints it: the HANDOVER row, which holds no clock.
    fn overlap_flow_handover_row() -> String {
        let words = [NOP; 3];
        let score = test_score();
        let range = BASE + 4..BASE + 12;
        let submission = submit(vec![marker(&words, range.clone(), &score)]);
        let mut interior = Occurrence::new(&submission, 0, range.start + 4, false).unwrap();
        assert!(interior.boundary().is_none());
        interior.invalidate();
        let mut overlap = Occurrence::new(&submission, 0, BASE, true).unwrap();
        overlap.reached();
        overlap.refuse(Refusal::OverlappingHelper);
        let mut first = Occurrence::new(&submission, 0, BASE, true).unwrap();
        first.advance_past(BASE);
        compare_fixture(&mut first, &words, None);
        let mut rewinds = Rewinds::default();
        rewinds.keep(first);
        let mut first = rewinds.take(&submission, 0).unwrap();
        first.advance_past(range.start + 4);
        first.finish();
        let mut replay = Occurrence::new(&submission, 0, BASE, true).unwrap();
        compare_fixture(&mut replay, &words, None);
        replay.finish();
        assert_eq!(score.pending.load(Acquire), 0);
        let mut out = String::new();
        score.render(&mut out, 0, 10_000_000);
        out.lines().find(|row| row.starts_with("NPASS HANDOVER label=S ")).unwrap().to_owned()
    }

    // Trunk 8a5122c6 uses the same fixture and row renderer as d3b4c918.
    // The stamp is process-wide state, so the test runs in a child of its own.
    const HANDOVER_S_TRUNK_ROW: &str = include_str!("packet/stamp_off_trunk_handover_row_8a5122c6.txt");

    #[test]
    fn stamp_off_and_armed_handover_s_row_match_base_trunk() {
        const CHILD: &str = "NPASS_HANDOVER_S_FIXTURE";
        if std::env::var_os(CHILD).is_none() {
            let module = module_path!().split_once("::").unwrap().1;
            let test = format!("{module}::stamp_off_and_armed_handover_s_row_match_base_trunk");
            let ran = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", &test, "--nocapture"]).env(CHILD, "1").output().unwrap();
            assert!(ran.status.success(), "{}
{}", String::from_utf8_lossy(&ran.stdout), String::from_utf8_lossy(&ran.stderr));
            return;
        }
        assert_eq!(super::super::clip::stamp::epoch(), 0, "the stamp is off");
        let trunk = HANDOVER_S_TRUNK_ROW.trim_end();
        assert_eq!(overlap_flow_handover_row(), trunk, "stamp off");
        // What the window's arming does: the stamp is armed and the construction hooks are live.
        super::super::clip::stamp::arm(1, true);
        set_clip_init(true);
        let armed = overlap_flow_handover_row();
        set_clip_init(false);
        super::super::clip::stamp::stop();
        assert_eq!(armed, trunk, "stamp armed");
    }

    #[test]
    fn replay_and_helper_overlap_receipts_settle_once() {
        let words = [NOP; 3];
        let score = test_score();
        let range = BASE + 4..BASE + 12;
        let submission = submit(vec![marker(&words, range.clone(), &score)]);
        let mut interior = Occurrence::new(&submission, 0, range.start + 4, false).unwrap();
        assert!(interior.boundary().is_none());
        interior.invalidate();
        let mut overlap = Occurrence::new(&submission, 0, BASE, true).unwrap();
        overlap.reached();
        overlap.refuse(Refusal::OverlappingHelper);
        let mut first = Occurrence::new(&submission, 0, BASE, true).unwrap();
        // Settle returned to an earlier cursor, then back to entry.
        first.advance_past(BASE);
        assert_eq!(first.boundary(), Some(range.start));
        compare_fixture(&mut first, &words, None);
        let invocation = first.invocation;
        let mut rewinds = Rewinds::default();
        rewinds.keep(first);
        // The legacy collector replays a previous buffer before this one.
        assert!(rewinds.take(&submission, 1).is_none());
        let unrelated = submit(vec![]);
        assert!(rewinds.take(&unrelated, 0).is_none());
        let mut first = rewinds.take(&submission, 0).unwrap();
        assert_eq!(first.invocation, invocation);
        first.advance_past(range.start + 4);
        assert_eq!(first.boundary(), Some(range.end));
        first.finish();
        let mut replay = Occurrence::new(&submission, 0, BASE, true).unwrap();
        assert_ne!(first.invocation, replay.invocation);
        compare_fixture(&mut replay, &words, None);
        replay.finish();
        assert_eq!(score.sealed.load(Relaxed), 3);
        assert_eq!(score.handed_over.load(Relaxed), 2);
        assert_eq!(score.reasons[Refusal::OverlappingHelper as usize].load(Relaxed), 1);
        assert_eq!(score.pending.load(Acquire), 0);
    }

    #[test]
    fn equal_sample_followed_by_an_unproved_transfer_gets_no_handover() {
        let words = [NOP; 3];
        let score = test_score();
        let submission = submit(vec![marker(&words, BASE..BASE + 12, &score)]);
        let mut occurrence = Occurrence::new(&submission, 0, BASE, true).unwrap();
        compare_fixture(&mut occurrence, &words, None);
        assert!(occurrence.inside());
        occurrence.invalidate();
        assert_eq!(score.hash_equal.load(Relaxed), 1);
        assert_eq!(score.handed_over.load(Relaxed), 0);
        assert_eq!(score.after.load(Relaxed), 1);
        assert_eq!(score.pending.load(Acquire), 0);
    }

    #[test]
    fn report_exact_fields_and_unavailable_denominators() {
        let score = test_score();
        let mut result = String::new();
        score.render(&mut result, 0, 10_000_000);
        for tag in ["HANDOVER", "SPLIT", "HASH"] {
            assert_eq!(result.lines().filter(|row| row.starts_with(&format!("NPASS {tag} label=S epoch=1 "))).count(), 1);
        }
        assert!(result.contains("late_fill=0 nesting=0 unknown_replay=0 changed_after_seal=0 unsettled_legacy=0 pending=0"));
        assert!(result.contains("split_us_per_flip=unavailable split_us_per_handover=unavailable"));
        assert!(result.contains("seal_us_per_flip=unavailable marker_us_per_flip=unavailable hash_us_per_flip=unavailable"));
    }
}
