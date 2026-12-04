//! Clip setter receipts in accepted graphics order. The source is the game's
//! cached setter word. Block and pair reads can invalidate a receipt.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::time::Instant;

use parking_lot::Mutex;
use crate::hle::libs::agc_cmd::op;
use crate::gpu::native_pass::order::Entry;
use crate::mem::{MAP_GEN, copy_checked_walk};
use super::{Event, word_matches};

const DCB_CAP: usize = 512;
const SETTERS_PER_DCB: usize = 32;
const MAX_ENTRIES: usize = 1024;
const PAIRS_PER_CHECK: usize = 32;
const MAX_PAIRS_PER_BLOCK: u32 = 4096;
const CLIP_REGISTER: u32 = 0x0204;
const BLOCK_SIZE: u64 = 16;

// +1d182f0..+1d18456, including the append and count update. Only
// reaching capture uses the DCB fields exposed by this helper.
pub(in crate::gpu::native_pass) fn image_matches(image: &[u8]) -> bool {
    image.get(0x1d182f0..0x1d18456).map(crate::titlefix::fnv1a) == Some(0xa68698ac58338a27)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum Refusal {
    UnknownEntry, ResetWithoutSetter, StaleGeneration, Ordering,
    OpenWindow, ChangedInWalk, Image, Loss,
}

impl Refusal {
    const ALL: [Self; 8] = [Self::UnknownEntry, Self::ResetWithoutSetter, Self::StaleGeneration,
        Self::Ordering, Self::OpenWindow, Self::ChangedInWalk, Self::Image, Self::Loss];

    fn name(self) -> &'static str {
        match self {
            Self::UnknownEntry => "unknown_entry_state",
            Self::ResetWithoutSetter => "reset_without_setter",
            Self::StaleGeneration => "stale_generation",
            Self::Ordering => "ordering",
            Self::OpenWindow => "open_window",
            Self::ChangedInWalk => "changed_in_walk",
            Self::Image => "image",
            Self::Loss => "loss",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Setter {
    site: u64,
    encoder: u64,
    generation: u64,
    bits: u8,
    // The game's append target, and the cursor when it appended.
    pairs: u64,
    pair: u32,
    cursor: u64,
    data_cb: u64,
    data_begin: u64,
    data_end: u64,
}

#[derive(Clone, Copy, Debug)]
struct Write {
    block: u64,
    setter: Option<Setter>,
}

impl Write {
    fn order(self) -> (u64, u32) { (self.block, self.setter.map_or(0, |setter| setter.pair)) }
}

fn validate_block(writes: &[Write], mapping: u64, bytes: &Range<u64>, cb: u64) -> bool {
    let block = writes[0].block;
    if !bytes.contains(&block) { return false; }
    let Some(first) = writes[0].setter else { return writes.len() == 1; };
    if block.checked_add(BLOCK_SIZE).is_none_or(|end| end > bytes.end) { return false; }
    let Some(header) = checked::<16>(block, mapping) else { return false; };
    let count = dword(&header, 12);
    let Some(pair_end) = first.pairs.checked_add(u64::from(count) * 8) else { return false; };
    let Some(data) = checked::<32>(first.data_cb, mapping) else { return false; };
    if count > MAX_PAIRS_PER_BLOCK || dword(&header, 0) != crate::hle::libs::agc::pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false)
        || qword(&header, 4) != first.pairs || qword(&data, 0) != first.data_begin || qword(&data, 8) != first.data_end
        || (first.data_cb == cb && first.pairs < bytes.end) || first.pairs < qword(&data, 24) || pair_end > first.data_end
    {
        return false;
    }
    // Every clip pair in a captured block must still be one of its game
    // receipts. These reads can veto a setter, including after an append.
    let mut receipts = writes.iter();
    let mut staging = [0; PAIRS_PER_CHECK * 8];
    let mut pair = 0;
    while pair < count {
        let n = ((count - pair) as usize).min(PAIRS_PER_CHECK);
        let staging = &mut staging[..n * 8];
        if copy_checked_walk(first.pairs + u64::from(pair) * 8, staging, mapping).is_err() { return false; }
        for bytes in staging.chunks_exact(8) {
            if dword(bytes, 0) & 0xffff == CLIP_REGISTER {
                let Some(setter) = receipts.next().and_then(|write| write.setter) else { return false; };
                if setter.pair != pair || setter.pairs != first.pairs || setter.data_cb != first.data_cb
                    || setter.data_begin != first.data_begin || setter.data_end != first.data_end
                    || ((dword(bytes, 4) >> 26) & 3) as u8 != setter.bits || dword(bytes, 4) & (1 << 22) != 0
                {
                    return false;
                }
            }
            pair += 1;
        }
    }
    receipts.next().is_none()
}

#[derive(Clone, Copy, Debug)]
struct Located {
    entry: Entry,
    offset: u32,
    setter: Setter,
}

#[derive(Clone, Copy)]
struct State {
    last: Option<Located>,
    missing: Refusal,
}

impl State {
    const UNKNOWN: Self = Self { last: None, missing: Refusal::UnknownEntry };

    fn apply(&mut self, entry: Entry, write: Write) {
        if let Some(setter) = write.setter {
            let open = self.last.filter(|last| last.setter.site == super::OPEN);
            let mismatched_close = setter.site == super::CLOSE && open.is_none_or(|last| {
                last.setter.encoder != setter.encoder || last.setter.generation != setter.generation
            });
            if (setter.site == super::OPEN && open.is_some()) || mismatched_close {
                *self = State { last: None, missing: Refusal::Ordering };
                return;
            }
        }
        self.last = write.setter.map(|setter| Located { entry, offset: (write.block - entry.base) as u32, setter });
        self.missing = Refusal::ResetWithoutSetter;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum Source { Local, Inherited }

#[derive(Clone, Copy, Debug)]
pub(in crate::gpu::native_pass) struct Proof {
    pub source: Result<Source, Refusal>,
    pub bits: u8,
    interval: Interval,
}

#[derive(Clone, Copy, Debug)]
struct Interval {
    setter: Option<Located>,
    walk: Entry,
    start: u64,
    last: u64,
}

struct Dcb {
    bytes: Range<u64>,
    mapping: u64,
    generation: u64,
    writes: Vec<Write>,
    failed: Option<Refusal>,
}

pub(in crate::gpu::native_pass) struct Accepted {
    entry: Entry,
    dcb: Option<Dcb>,
    before: State,
    error: Option<Refusal>,
}

impl Accepted {
    pub(in crate::gpu::native_pass) fn prove(
        &self, generation: u64, start: u64, last: u64, local: bool, changed: bool,
    ) -> Proof {
        let mut interval = Interval { setter: self.before.last, walk: self.entry, start, last };
        let result = (|| {
            if changed { return Err(Refusal::ChangedInWalk); }
            if let Some(error) = self.error { return Err(error); }
            let dcb = self.dcb.as_ref().ok_or(Refusal::UnknownEntry)?;
            if generation == 0 { return Err(Refusal::UnknownEntry); }
            if dcb.generation != generation { return Err(Refusal::StaleGeneration); }
            let end = self.entry.base + u64::from(self.entry.words) * 4;
            if start < self.entry.base || last < start || last >= end { return Err(Refusal::Ordering); }
            let mut current = self.before;
            for &write in &dcb.writes {
                if (start..=last).contains(&write.block)
                    || write.setter.is_some_and(|setter| start < setter.cursor && setter.cursor <= last)
                {
                    return Err(Refusal::ChangedInWalk);
                }
                if write.block < start {
                    current.apply(self.entry, write);
                    interval.setter = current.last;
                }
            }
            match current.last {
                Some(setter) if setter.setter.bits != 1 => Err(Refusal::OpenWindow),
                Some(setter) => Ok((if local { Source::Local } else { Source::Inherited }, setter.setter.bits)),
                None if local && current.missing == Refusal::UnknownEntry => Ok((Source::Local, 1)),
                None => Err(current.missing),
            }
        })();
        let (source, bits) = match result {
            Ok((source, bits)) => (Ok(source), bits),
            Err(reason) => (Err(reason), 0),
        };
        Proof { source, bits, interval }
    }

    pub(in crate::gpu::native_pass) fn refused(entry: Entry, error: Refusal) -> Self {
        Self { entry, dcb: None, before: State::UNKNOWN, error: Some(error) }
    }
}

struct Book {
    epoch: u64,
    image_ok: bool,
    next_generation: u64,
    dcbs: HashMap<u64, Dcb>,
    tail: State,
    sequence: Option<u64>,
    lost: bool,
    first_failure: Option<(&'static str, Interval)>,
}

impl Book {
    fn new(epoch: u64, image_ok: bool) -> Self {
        Self { epoch, image_ok, next_generation: 0, dcbs: HashMap::new(), tail: State::UNKNOWN,
            sequence: None, lost: false, first_failure: None }
    }

    fn invalidate_data(&mut self, cb: u64) {
        for dcb in self.dcbs.values_mut() {
            if dcb.writes.iter().any(|write| write.setter.is_some_and(|setter| setter.data_cb == cb)) {
                dcb.failed = Some(Refusal::StaleGeneration);
            }
        }
    }

    fn entry(&mut self, entry: Entry, repeated: bool, generation: Option<Result<u64, Refusal>>) -> Accepted {
        let before = self.tail;
        let mut found = self.dcbs.iter().filter(|(_, dcb)| dcb.bytes.start == entry.base).map(|(&cb, _)| cb);
        let object = found.next();
        let ambiguous = repeated || found.next().is_some();
        let mut dcb = object.and_then(|cb| self.dcbs.remove(&cb).map(|dcb| (cb, dcb)));
        let result = (|| {
            if !self.image_ok { return Err(Refusal::Image); }
            if self.lost { return Err(Refusal::Loss); }
            if ambiguous { return Err(Refusal::Ordering); }
            let (object, dcb) = dcb.as_mut().ok_or(Refusal::UnknownEntry)?;
            if let Some(generation) = generation && generation? != dcb.generation { return Err(Refusal::StaleGeneration); }
            if let Some(error) = dcb.failed { return Err(error); }
            if dcb.mapping != MAP_GEN.load(Acquire) { return Err(Refusal::StaleGeneration); }
            let end = entry.base.checked_add(u64::from(entry.words) * 4).filter(|&end| {
                end > entry.base && end <= dcb.bytes.end
            }).ok_or(Refusal::Ordering)?;
            let cb = checked::<24>(*object, dcb.mapping).ok_or(Refusal::StaleGeneration)?;
            if qword(&cb, 0) != dcb.bytes.start || qword(&cb, 8) != dcb.bytes.end || qword(&cb, 16) != end {
                return Err(Refusal::StaleGeneration);
            }
            dcb.writes.sort_unstable_by_key(|write| write.order());
            if dcb.writes.chunk_by(|left, right| left.block == right.block)
                .any(|group| !validate_block(group, dcb.mapping, &(entry.base..end), *object))
            {
                return Err(Refusal::Ordering);
            }
            for &write in &dcb.writes { self.tail.apply(entry, write); }
            Ok(())
        })();
        if let Err(missing) = result { self.tail = State { last: None, missing }; }
        Accepted { entry, dcb: dcb.map(|(_, dcb)| dcb), before, error: result.err() }
    }
}

#[derive(Default)]
struct Counts {
    sealed: AtomicU64,
    local: AtomicU64,
    inherited: AtomicU64,
    missing: [AtomicU64; Refusal::ALL.len()],
    equal: AtomicU64,
    different: AtomicU64,
    witness: AtomicU64,
    loss: AtomicU64,
    nanos: AtomicU64,
}

static ACTIVE: AtomicU64 = AtomicU64::new(0);
static BOOK: OnceLock<Mutex<Book>> = OnceLock::new();
static COUNTS: OnceLock<Counts> = OnceLock::new();

pub(in crate::gpu::native_pass) fn epoch() -> u64 { ACTIVE.load(Relaxed) }

#[cfg(test)]
pub(in crate::gpu::native_pass) fn fixture_initialized() -> bool { BOOK.get().is_some() }

pub(in crate::gpu::native_pass) fn arm(epoch: u64, image_ok: bool) {
    *BOOK.get_or_init(|| Mutex::new(Book::new(epoch, image_ok))).lock() = Book::new(epoch, image_ok);
    let counts = COUNTS.get_or_init(Counts::default);
    for value in [&counts.sealed, &counts.local, &counts.inherited, &counts.equal, &counts.different,
        &counts.witness, &counts.loss, &counts.nanos].into_iter().chain(&counts.missing)
    {
        value.store(0, Relaxed);
    }
    ACTIVE.store(epoch, Release);
}

pub(in crate::gpu::native_pass) fn stop(epoch: u64) {
    let _ = ACTIVE.compare_exchange(epoch, 0, Release, Relaxed);
}

pub(in crate::gpu::native_pass) struct Time(Instant);

impl Time {
    pub(in crate::gpu::native_pass) fn start() -> Self { Self(Instant::now()) }
}

impl Drop for Time {
    fn drop(&mut self) {
        if let Some(counts) = COUNTS.get() { counts.nanos.fetch_add(self.0.elapsed().as_nanos() as u64, Relaxed); }
    }
}

fn book(epoch: u64) -> Option<parking_lot::MutexGuard<'static, Book>> {
    let book = BOOK.get()?.lock();
    (epoch != 0 && self::epoch() == epoch && book.epoch == epoch).then_some(book)
}

pub(in crate::gpu::native_pass) fn construct(epoch: u64, cb: u64, begin: u64, end: u64) {
    let _time = Time::start();
    let Some(mut book) = book(epoch) else { return; };
    // Retire an earlier use of this address even if the replacement is malformed.
    book.dcbs.remove(&cb);
    book.invalidate_data(cb);
    if cb == 0 || begin == 0 || begin & 3 != 0 || end <= begin || end - begin > 1 << 30 || book.dcbs.len() == DCB_CAP {
        lose(&mut book);
        return;
    }
    book.next_generation += 1;
    let generation = book.next_generation;
    book.dcbs.insert(cb, Dcb { bytes: begin..end, mapping: MAP_GEN.load(Acquire), generation,
        writes: Vec::new(), failed: None });
}

pub(in crate::gpu::native_pass) fn invalidate(epoch: u64, cb: u64) {
    let _time = Time::start();
    if let Some(mut book) = book(epoch) {
        if let Some(dcb) = book.dcbs.get_mut(&cb) { dcb.failed = Some(Refusal::StaleGeneration); }
        book.invalidate_data(cb);
    }
}

pub(in crate::gpu::native_pass) fn generation(epoch: u64, cb: u64) -> u64 {
    let _time = Time::start();
    book(epoch).and_then(|book| book.dcbs.get(&cb).map(|dcb| dcb.generation)).unwrap_or(0)
}

fn lose(book: &mut Book) {
    book.lost = true;
    if let Some(counts) = COUNTS.get() { counts.loss.fetch_add(1, Relaxed); }
}

fn push(dcb: &mut Dcb, write: Write) {
    if dcb.writes.len() == SETTERS_PER_DCB {
        if dcb.failed.is_none() && let Some(counts) = COUNTS.get() { counts.loss.fetch_add(1, Relaxed); }
        dcb.failed = Some(Refusal::Loss);
    } else {
        dcb.writes.push(write);
    }
}

pub(in crate::gpu::native_pass) fn reset(epoch: u64, cb: u64, at: u64) {
    let _time = Time::start();
    if at != 0 && let Some(mut book) = book(epoch) && let Some(dcb) = book.dcbs.get_mut(&cb) {
        push(dcb, Write { block: at, setter: None });
    }
}

pub(in crate::gpu::native_pass) fn setter(epoch: u64, site: u64, encoder: u64, word: Option<u32>) {
    let _time = Time::start();
    let Some(mut book) = book(epoch) else { return; };
    if !book.image_ok { return; }
    let Some(event) = Event::at(site) else { return; };
    let mapping = MAP_GEN.load(Acquire);
    let Some(cb) = checked::<8>(encoder, mapping).map(u64::from_le_bytes) else { lose(&mut book); return; };
    let Some(dcb) = book.dcbs.get_mut(&cb) else { return; };
    if !word_matches(event, word) {
        dcb.failed = Some(Refusal::Loss);
        if let Some(counts) = COUNTS.get() { counts.loss.fetch_add(1, Relaxed); }
        return;
    }
    if dcb.mapping != mapping {
        dcb.failed = Some(Refusal::StaleGeneration);
        return;
    }
    let capture = (|| {
        let data_cb = checked::<8>(cb.checked_add(0x200)?, mapping).map(u64::from_le_bytes)?;
        let data = checked::<32>(data_cb, mapping)?;
        let data_begin = qword(&data, 0);
        let data_end = qword(&data, 8);
        let block_state = checked::<0x38>(cb.checked_add(0x218)?, mapping)?;
        let block = qword(&block_state, 0);
        let pairs = qword(&block_state, 8);
        // Helper stores the packet at +20h, data at +28h, remaining at
        // +44h and capacity at +54h, relative to the DCB's +1f8h.
        let remaining = dword(&block_state, 0x24);
        let capacity = dword(&block_state, 0x34);
        let pair = capacity.checked_sub(remaining)?.checked_sub(1)?;
        let cursor = checked::<8>(cb.checked_add(16)?, mapping).map(u64::from_le_bytes)?;
        (block & 3 == 0 && pairs & 3 == 0 && dcb.bytes.contains(&block) && pairs >= data_begin
            && pairs >= qword(&data, 24) && pairs.checked_add(u64::from(capacity) * 8)? <= data_end
            && block.checked_add(BLOCK_SIZE)? <= cursor && cursor <= dcb.bytes.end).then_some(())?;
        Some(Write { block, setter: Some(Setter { site, encoder, generation: dcb.generation,
            bits: ((word? >> 26) & 3) as u8, pairs, pair, cursor, data_cb, data_begin, data_end }) })
    })();
    if let Some(write) = capture { push(dcb, write); } else { dcb.failed = Some(Refusal::Ordering); }
}

pub(in crate::gpu::native_pass) fn accept(
    epoch: u64, queue: u32, sequence: u64, buffers: &[(u64, u32)], claims: &[Option<Result<u64, Refusal>>],
) -> Vec<Accepted> {
    let Some(mut book) = book(epoch) else { return Vec::new(); };
    if buffers.len() > MAX_ENTRIES || sequence == 0 || book.sequence.is_some_and(|last| sequence <= last) {
        lose(&mut book);
        return Vec::new();
    }
    if book.sequence.is_some_and(|last| last.checked_add(1) != Some(sequence)) {
        book.tail = State { last: None, missing: Refusal::Ordering };
    }
    book.sequence = Some(sequence);
    let mut accepted = Vec::with_capacity(buffers.len());
    for (ordinal, &(base, words)) in buffers.iter().enumerate() {
        let entry = Entry { queue, sequence, original: ordinal as u32, ordinal: ordinal as u32, base, words };
        let repeated = buffers.iter().filter(|&&(at, _)| at == base).take(2).count() > 1;
        accepted.push(book.entry(entry, repeated, claims.get(ordinal).copied().flatten()));
    }
    accepted
}

fn first_failure(epoch: u64, name: &'static str, interval: Interval) {
    if let Some(mut book) = book(epoch) {
        book.first_failure.get_or_insert((name, interval));
    }
}

pub(in crate::gpu::native_pass) fn count(epoch: u64, proof: Proof, members: usize) {
    let Some(counts) = COUNTS.get() else { return; };
    let members = members as u64;
    match proof.source {
        Ok(Source::Local) => { counts.local.fetch_add(members, Relaxed); }
        Ok(Source::Inherited) => { counts.inherited.fetch_add(members, Relaxed); }
        Err(reason) => {
            counts.missing[reason as usize].fetch_add(members, Relaxed);
            first_failure(epoch, reason.name(), proof.interval);
        }
    }
}

pub(in crate::gpu::native_pass) fn sealed(members: usize) {
    let _time = Time::start();
    if let Some(counts) = COUNTS.get() { counts.sealed.fetch_add(members as u64, Relaxed); }
}

pub(in crate::gpu::native_pass) fn witness_differs(epoch: u64, proof: Proof) {
    if let Some(counts) = COUNTS.get() { counts.witness.fetch_add(1, Relaxed); }
    first_failure(epoch, "witness_differs", proof.interval);
}

pub(in crate::gpu::native_pass) fn compared(equal: bool) {
    let _time = Time::start();
    if let Some(counts) = COUNTS.get() {
        let counter = if equal { &counts.equal } else { &counts.different };
        counter.fetch_add(1, Relaxed);
    }
}

pub(in crate::gpu::native_pass) fn render(out: &mut String, label: &str, view: Option<u32>, epoch: u64, flips: usize) {
    let Some(book) = BOOK.get().map(Mutex::lock).filter(|book| book.epoch == epoch) else { return; };
    let counts = COUNTS.get().unwrap();
    let local = counts.local.load(Relaxed);
    let inherited = counts.inherited.load(Relaxed);
    let equal = counts.equal.load(Relaxed);
    let different = counts.different.load(Relaxed);
    let loss_events = counts.loss.load(Relaxed);
    let witness_failures = counts.witness.load(Relaxed);
    let missing = counts.missing.each_ref().map(|count| count.load(Relaxed));
    let resolved_missing = missing.iter().sum::<u64>();
    let not_accepted = counts.sealed.load(Relaxed).saturating_sub(local + inherited + resolved_missing);
    let total_missing = resolved_missing + not_accepted;
    let view = view.map_or_else(|| "unavailable".into(), |view| view.to_string());
    let _ = write!(out, "NPASS CLIP_REACH label={label} view={view} epoch={epoch} local={local} inherited={inherited} missing={total_missing} equal={equal} different={different} local_source=game_immediate_closed_window inherited_source=game_reaching_setter");
    for (reason, count) in Refusal::ALL.into_iter().zip(missing) {
        let _ = write!(out, " missing_{}={count}", reason.name());
    }
    let _ = write!(out, " missing_not_accepted={not_accepted} loss_events={loss_events} witness_failures={witness_failures}");
    if let Some((reason, interval)) = book.first_failure {
        let _ = write!(out, " first_reason={reason} first_setter=");
        if let Some(source) = interval.setter {
            let _ = write!(out, "{:#x}/{}:{}:{}+{:#x}.{}@{:#x}/{}", source.setter.site, source.entry.queue,
                source.entry.sequence, source.entry.ordinal, source.offset, source.setter.pair, source.setter.encoder,
                source.setter.generation);
        } else {
            out.push_str("none");
        }
        let entry = interval.walk;
        let _ = write!(out, " first_walk={}:{}:{}+{:#x}..{:#x}", entry.queue, entry.sequence, entry.ordinal,
            interval.start.saturating_sub(entry.base), interval.last.saturating_sub(entry.base));
    } else {
        out.push_str(" first_reason=none first_setter=none first_walk=none");
    }
    if flips != 0 {
        let _ = writeln!(out, " cpu_us_per_flip={:.3}", counts.nanos.load(Relaxed) as f64 / flips as f64 / 1_000.0);
    } else {
        out.push_str(" cpu_us_per_flip=unavailable\n");
    }
}

fn checked<const N: usize>(at: u64, mapping: u64) -> Option<[u8; N]> {
    let mut bytes = [0; N];
    copy_checked_walk(at, &mut bytes, mapping).ok()?;
    Some(bytes)
}

fn qword(bytes: &[u8], at: usize) -> u64 { u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()) }
fn dword(bytes: &[u8], at: usize) -> u32 { u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) }
