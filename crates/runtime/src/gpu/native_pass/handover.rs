//! Construction receipts and checked submission and recorder byte samples.

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};

use parking_lot::Mutex;

use crate::mem::{MAP_GEN, copy_checked_walk};

const CONSTRUCTION_CAP: usize = 4096;
const WRITE_CAP: usize = 4096;
const SCRATCH_BYTES: usize = 4096;

// Capture bit and published marker references share the lifecycle gate.
static LIVE: AtomicU32 = AtomicU32::new(0);
static INVALIDATED: AtomicU64 = AtomicU64::new(0);
static CONSTRUCTIONS: Mutex<ConstructionBook> = Mutex::new(ConstructionBook::new());

pub(crate) fn init_gate_address() -> u64 { LIVE.as_ptr() as u64 }

#[inline]
pub(crate) fn tracking() -> bool { LIVE.load(Relaxed) != 0 }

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

struct Intent {
    id: Construction,
    confirmed: bool,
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
        self.by_backing.insert(id.begin, Intent { id, confirmed: false });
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

    fn contains(&self, id: Construction) -> bool {
        self.by_backing.get(&id.begin).is_some_and(|entry| entry.confirmed && entry.id == id)
    }

    fn complete_write(&mut self, object: Option<u64>, start: u64, bytes: u64, op: WriteOp, invalidated: u64) {
        let Some(end) = start.checked_add(bytes).filter(|&end| end > start) else { return };
        let Some((_, intent)) = self.by_backing.range(..=start).next_back() else { return };
        let id = intent.id;
        if end > id.end || id.invalidated != invalidated || object.is_some_and(|o| o != id.object) { return; }
        if self.receipts.len() == WRITE_CAP { self.receipts.pop_front(); }
        self.receipts.push_back(WriteReceipt { id, start, end, op, sequence: super::span::serial() });
    }
}

pub(crate) fn init_intent(object: u64, begin: u64, end: u64) {
    let Some(mut book) = CONSTRUCTIONS.try_lock() else {
        INVALIDATED.fetch_add(1, AcqRel);
        return;
    };
    if object == 0 || begin == 0 || (object | begin | end) & 3 != 0 || end <= begin || end - begin > 1 << 30 {
        book.retire(object);
        return;
    }
    let generation = super::span::serial();
    book.intent(Construction {
        object, begin, end, construction: generation, backing: generation,
        capture: super::span::capture_generation(), mapping: MAP_GEN.load(Acquire),
        invalidated: INVALIDATED.load(Acquire),
    });
}

#[inline]
pub(crate) fn invalidate_grow(object: u64) -> bool {
    if !tracking() { return false; }
    retire(object);
    true
}

pub(crate) fn retire(object: u64) {
    if let Some(mut book) = CONSTRUCTIONS.try_lock() {
        book.retire(object);
    } else {
        INVALIDATED.fetch_add(1, AcqRel);
    }
}

pub(super) fn confirm(object: u64, backing: Range<u64>, capture: u64) -> Option<Construction> {
    let id = CONSTRUCTIONS.try_lock()?.confirm(object, backing, capture, INVALIDATED.load(Acquire))?;
    super::span::mapping_unchanged(id.mapping, id.begin..id.end).then_some(id)
}

pub(super) fn construction_is_live(id: Construction) -> bool {
    id.invalidated == INVALIDATED.load(Acquire)
        && CONSTRUCTIONS.try_lock().is_some_and(|book| book.contains(id))
        && super::span::mapping_unchanged(id.mapping, id.begin..id.end)
}

pub(crate) fn complete_write(object: Option<u64>, start: u64, bytes: u64, op: WriteOp) {
    if let Some(mut book) = CONSTRUCTIONS.try_lock() {
        book.complete_write(object, start, bytes, op, INVALIDATED.load(Acquire));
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
        while address < range.end {
            let n = (range.end - address).min(SCRATCH_BYTES as u64) as usize;
            read(address, &mut scratch[..n])?;
            for (i, word) in scratch[..n].chunks_exact(4).enumerate() {
                let word = u32::from_le_bytes(word.try_into().unwrap());
                if image.is_some_and(|words| words[((address - range.start) / 4) as usize + i] != word) {
                    return Err(HashError::ExecutionImage);
                }
                value = super::super::fold_buffer_hash(value, word);
            }
            address += n as u64;
        }
        Ok(value)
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
    pub(super) fn seal(id: Construction, range: Range<u64>, mapping: u64, counts: Option<&HashCounts>) -> Result<Self, HashError> {
        let published = Published::new();
        if !construction_is_live(id) || range.start < id.begin || range.end > id.end {
            return Err(HashError::Unreadable);
        }
        let value = read_hash(range.clone(), mapping, None, counts)?;
        if !construction_is_live(id) { return Err(HashError::Unreadable); }
        Ok(Self { value, bytes: range.end - range.start, mapping, construction: id, _published: published })
    }

    fn compare(&self, range: Range<u64>, image: Option<&[u32]>, counts: Option<&HashCounts>) -> Result<bool, HashError> {
        if range.end.checked_sub(range.start) != Some(self.bytes)
            || !construction_is_live(self.construction)
            || !super::span::mapping_unchanged(self.mapping, range.clone())
        {
            return Err(HashError::Unreadable);
        }
        let value = read_hash(range, MAP_GEN.load(Acquire), image, counts)?;
        if !construction_is_live(self.construction) { return Err(HashError::Unreadable); }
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
}

use std::fmt::Write;

const REASONS: usize = 6;
const EPOCHS_KEPT: usize = 16;
static SCORES: parking_lot::RwLock<VecDeque<Arc<Score>>> = parking_lot::RwLock::new(VecDeque::new());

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
    pub(super) fn arm(epoch: u64) -> Arc<Self> {
        let score = Arc::new(Self { epoch, ..Self::default() });
        let mut epochs = SCORES.write();
        if epochs.len() == EPOCHS_KEPT { epochs.pop_front(); }
        epochs.push_back(score.clone());
        score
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
        let [no_seal, overlapping_helper, late_fill, nesting, unknown_replay, changed_after_seal] =
            std::array::from_fn(|i| number(&self.reasons[i]));
        let pending = pending_before.max(self.pending.load(Acquire));
        let epoch = self.epoch;
        let _ = writeln!(out, "NPASS HANDOVER label=S epoch={epoch} owner=LEGACY sealed={sealed} hash_equal={equal} handed_over={handovers} refused_preseal={pre} refused_after_seal={after} no_seal={no_seal} overlapping_helper={overlapping_helper} late_fill={late_fill} nesting={nesting} unknown_replay={unknown_replay} changed_after_seal={changed_after_seal} pending={pending}");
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
    SCORES.try_read()?.iter().find(|score| score.epoch == epoch).cloned()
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

    pub(in crate::gpu) fn held_flushed(&self) {
        if let Some((score, _)) = &self.0 {
            score.held_flushed.fetch_add(1, Relaxed);
        }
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
        if !self.known || self.submission.queue != queue || self.submission.sequence != sequence || self.invocation == 0 {
            self.refuse(Refusal::UnknownReplay);
            return;
        }
        let span = &self.submission.spans[self.next];
        let range = span.walk.bytes.clone();
        let counts = self.disposition.as_ref().map(|attempt| &attempt.score.marker_hash);
        let result = expected(range.clone()).and_then(|image| span.digest.as_ref().unwrap().compare(range, image, counts));
        let _split = self.split_time();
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
