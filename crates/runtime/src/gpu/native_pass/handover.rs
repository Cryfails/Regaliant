//! Construction receipts and checked submission and recorder byte samples.

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};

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

pub(super) fn read_hash(range: Range<u64>, mapping: u64, image: Option<&[u32]>) -> Result<u64, HashError> {
    hash(range, image, |address, bytes| {
        copy_checked_walk(address, bytes, mapping).map_err(|_| HashError::Unreadable)
    })
}

impl Digest {
    pub(super) fn seal(id: Construction, range: Range<u64>, mapping: u64) -> Result<Self, HashError> {
        let published = Published::new();
        if !construction_is_live(id) || range.start < id.begin || range.end > id.end {
            return Err(HashError::Unreadable);
        }
        let value = read_hash(range.clone(), mapping, None)?;
        if !construction_is_live(id) { return Err(HashError::Unreadable); }
        Ok(Self { value, bytes: range.end - range.start, mapping, construction: id, _published: published })
    }

    pub(super) fn compare(&self, range: Range<u64>, image: Option<&[u32]>) -> Result<bool, HashError> {
        if range.end.checked_sub(range.start) != Some(self.bytes)
            || !construction_is_live(self.construction)
            || !super::span::mapping_unchanged(self.mapping, range.clone())
        {
            return Err(HashError::Unreadable);
        }
        let value = read_hash(range, MAP_GEN.load(Acquire), image)?;
        if !construction_is_live(self.construction) { return Err(HashError::Unreadable); }
        Ok(self.value == value)
    }
}

#[derive(Clone, Copy)]
pub(in crate::gpu) enum Refusal {
    NoSeal,
    OverlappingHelper,
    Nesting,
    UnknownReplay,
    ChangedAfterSeal,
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
            next, end, inside: false, compared: false, known };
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

    pub(in crate::gpu) fn refuse(&mut self, _reason: Refusal) {
        self.advance();
    }

    pub(in crate::gpu) fn reached(&mut self) {
        self.compared = true;
    }

    pub(in crate::gpu) fn finish(&mut self) {
        self.advance();
    }

    pub(in crate::gpu) fn resolve_at_entry<'a>(&mut self, queue: u32, sequence: u64, expected: impl FnOnce(Range<u64>) -> Result<Option<&'a [u32]>, HashError>) {
        if !self.known || self.submission.queue != queue || self.submission.sequence != sequence || self.invocation == 0 {
            self.refuse(Refusal::UnknownReplay);
            return;
        }
        let span = &self.submission.spans[self.next];
        let range = span.walk.bytes.clone();
        let result = expected(range.clone()).and_then(|image| span.digest.as_ref().unwrap().compare(range, image));
        match result {
            Ok(true) => self.inside = true,
            Ok(false) | Err(HashError::ExecutionImage) => self.refuse(Refusal::ChangedAfterSeal),
            Err(_) => self.refuse(Refusal::NoSeal),
        }
    }
}
