//! Lifetime receipts and upper walk capture. The old CP still owns every packet.

use std::cell::UnsafeCell;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering::*, fence};

use super::game::{
    GameField, GameMemory, GameScope, IndexCache, WalkInputs, read_index_cache, read_walk,
};
use super::predict::{GameMaps, PredictedWalk, predict_with_cache};
use super::report;
use crate::mem::{MAP_GEN, copy_checked_diagnostic};

pub(crate) const ADMISSION: u32 = 1;
pub(crate) const LIFETIMES: u32 = 2;
const WITNESSES: u32 = 4;
pub(crate) const ACTIVE_WALKS: u32 = !7;
const ONE_WALK: u32 = 8;
const PROBES: usize = 16;
const MAX_SUBMIT_ENTRIES: u32 = 64;
const OPEN_CAP: usize = 4096;
const CLOSED_CAP: usize = 4096;
const SECTION_CAP: usize = 65536;
const CB_CAP: usize = 16384;
const WRITER_CAP: usize = 32768;
const MAP_CAP: usize = 4096;
const FRAME_BYTES: u64 = 0xc8;
const SAVED_RSP_BIAS: u64 = 0x80 + 11 * 8;

static GATE: AtomicU32 = AtomicU32::new(0);
static SERIAL: AtomicU64 = AtomicU64::new(1);
static OPEN_RESET: AtomicU64 = AtomicU64::new(1);
static BOOK: OnceLock<Book> = OnceLock::new();

pub(crate) fn gate_address() -> u64 {
    GATE.as_ptr() as u64
}

#[inline(always)]
pub(crate) fn lifetimes_active() -> bool {
    GATE.load(Relaxed) & LIFETIMES != 0
}

#[inline(always)]
pub(in crate::gpu) fn witnesses_active() -> bool {
    GATE.load(Relaxed) & WITNESSES != 0
}

pub(in crate::gpu) fn set_sample_rate(rate: u64) {
    if lifetimes_active() {
        if rate == 0 {
            GATE.fetch_and(!WITNESSES, AcqRel);
        } else {
            GATE.fetch_or(WITNESSES, Release);
        }
    }
}

pub(crate) fn new_fiber_lifetime() -> u64 {
    if lifetimes_active() { serial() } else { 0 }
}

fn serial() -> u64 {
    SERIAL.fetch_add(1, Relaxed)
}

pub(super) fn install() {
    BOOK.get_or_init(Book::new);
    GATE.fetch_or(LIFETIMES, Release);
    set_sample_rate(crate::gpu::tune::native_pass_sample());
}

pub(super) fn admission(on: bool) {
    if on {
        GATE.fetch_or(ADMISSION, Release);
    } else {
        GATE.fetch_and(!ADMISSION, AcqRel);
    }
}

pub(super) fn reset() {
    OPEN_RESET.fetch_add(1, AcqRel);
    // The title reclaims old mailboxes. The control thread does not claim them.
}

fn admit() -> bool {
    let current = GATE.load(Acquire);
    current & ADMISSION != 0
        && current / ONE_WALK < OPEN_CAP as u32
        && GATE
            .compare_exchange(current, current + ONE_WALK, AcqRel, Relaxed)
            .is_ok()
}

struct Active;
impl Drop for Active {
    fn drop(&mut self) {
        GATE.fetch_sub(ONE_WALK, AcqRel);
    }
}

// Only title hooks and title submitters use these mailboxes. The GPU gets
// owned, immutable data. Claims are single attempts and never wait.
struct Mailbox<T> {
    state: AtomicU8,
    value: UnsafeCell<Option<T>>,
}
unsafe impl<T: Send> Sync for Mailbox<T> {}

impl<T> Mailbox<T> {
    fn new() -> Self {
        Self {
            state: AtomicU8::new(0),
            value: UnsafeCell::new(None),
        }
    }

    fn put(&self, value: T) -> Result<(), T> {
        if self.state.compare_exchange(0, 1, Acquire, Relaxed).is_err() {
            return Err(value);
        }
        // The claim starts from an empty slot and excludes all readers.
        unsafe { *self.value.get() = Some(value) };
        self.state.store(2, Release);
        Ok(())
    }

    fn take_if(&self, predicate: impl FnOnce(&T) -> bool) -> Option<T> {
        if self.state.compare_exchange(2, 1, Acquire, Relaxed).is_err() {
            return None;
        }
        // The claim excludes other readers and writers until release.
        let value = unsafe { &mut *self.value.get() };
        let out = value
            .as_ref()
            .is_some_and(predicate)
            .then(|| value.take())
            .flatten();
        self.state.store(if out.is_some() { 0 } else { 2 }, Release);
        out
    }
}

struct Record<const N: usize> {
    sequence: AtomicU64,
    words: [AtomicU64; N],
}

impl<const N: usize> Record<N> {
    fn new() -> Self {
        Self {
            sequence: AtomicU64::new(0),
            words: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    fn load(&self) -> Option<(u64, [u64; N])> {
        let sequence = self.sequence.load(Acquire);
        if sequence & 1 != 0 {
            return None;
        }
        let words = std::array::from_fn(|i| self.words[i].load(Relaxed));
        fence(Acquire);
        (self.sequence.load(Relaxed) == sequence).then_some((sequence, words))
    }

    fn store(&self, sequence: u64, words: [u64; N]) -> bool {
        if self
            .sequence
            .compare_exchange(sequence, sequence + 1, Acquire, Relaxed)
            .is_err()
        {
            return false;
        }
        fence(Release);
        for (field, value) in self.words.iter().zip(words) {
            field.store(value, Relaxed);
        }
        self.sequence.store(sequence + 2, Release);
        true
    }
}

fn bucket(key: u64, len: usize) -> usize {
    let mixed = (key ^ (key >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    ((mixed ^ (mixed >> 33)) as usize) & (len - 1)
}

struct Versions<const N: usize>(Box<[Record<N>]>);

impl<const N: usize> Versions<N> {
    fn new(cap: usize) -> Self {
        Self((0..cap).map(|_| Record::new()).collect())
    }

    fn slots(&self, key: u64) -> impl Iterator<Item = &Record<N>> {
        let base = bucket(key, self.0.len());
        (0..PROBES).map(move |p| &self.0[(base + p) & (self.0.len() - 1)])
    }

    fn get(&self, key: u64) -> Option<[u64; N]> {
        if key == 0 {
            return None;
        }
        self.slots(key).find_map(|slot| {
            let (_, words) = slot.load()?;
            (words[0] == key).then_some(words)
        })
    }

    // Keep the probe chain intact. Retired records stay under their original
    // keys with a dead stamp. A second key never inherits the old identity.
    fn change(&self, key: u64, update: impl FnOnce([u64; N]) -> [u64; N]) -> bool {
        if key == 0 {
            return false;
        }
        for slot in self.slots(key) {
            let Some((v, prior)) = slot.load() else {
                return false;
            };
            if prior[0] == 0 || prior[0] == key {
                return slot.store(v, update(prior));
            }
        }
        false
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WalkId {
    pub(super) epoch: u64,
    pub(super) producer: u64,
    pub(super) activation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CbId {
    object: u64,
    construction: u64,
    backing: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cursor {
    encoder: u64,
    object: u64,
    bottom: u64,
    top: u64,
    up: u64,
    down: u64,
}

impl Cursor {
    fn checked(encoder: u64, object: u64, words: [u64; 4]) -> Option<Self> {
        let [bottom, top, up, down] = words;
        if encoder == 0
            || object == 0
            || bottom == 0
            || (bottom | top | up | down) & 3 != 0
            || !(bottom <= up && up <= down && down <= top)
        {
            return None;
        }
        Some(Self {
            encoder,
            object,
            bottom,
            top,
            up,
            down,
        })
    }
}

#[derive(PartialEq, Eq)]
struct WalkStamp {
    section: [u64; 6],
    cb: CbId,
    mapping: u64,
    inputs: WalkInputs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reject {
    Section,
    Cursor,
    Cb,
    Mapping,
    ReadChanged,
    CursorChanged,
    Cancelled,
    Overlap,
    LateFill,
    Grow,
    WriterGap,
    Unmatched,
    Full,
}

impl Reject {
    const ALL: [Self; 13] = [
        Self::Section,
        Self::Cursor,
        Self::Cb,
        Self::Mapping,
        Self::ReadChanged,
        Self::CursorChanged,
        Self::Cancelled,
        Self::Overlap,
        Self::LateFill,
        Self::Grow,
        Self::WriterGap,
        Self::Unmatched,
        Self::Full,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Section => "section_untracked",
            Self::Cursor => "cursor_unreadable",
            Self::Cb => "cb_untracked_or_changed",
            Self::Mapping => "mapping_changed",
            Self::ReadChanged => "title_inputs_changed",
            Self::CursorChanged => "cursor_changed",
            Self::Cancelled => "activation_cancelled",
            Self::Overlap => "overlap",
            Self::LateFill => "late_fill_unwitnessed",
            Self::Grow => "grow_or_backing_changed",
            Self::WriterGap => "writer_history_gap",
            Self::Unmatched => "accepted_range_missing",
            Self::Full => "pending_full",
        }
    }
}

fn accept_walk(start: &WalkStamp, end: &WalkStamp) -> Result<(), Reject> {
    if start.mapping != end.mapping {
        return Err(Reject::Mapping);
    }
    if start.section != end.section {
        return Err(Reject::Section);
    }
    if start.cb != end.cb {
        return Err(Reject::Cb);
    }
    if start.inputs != end.inputs {
        return Err(Reject::ReadChanged);
    }
    Ok(())
}

struct Open {
    id: WalkId,
    rsp: u64,
    ctx: u64,
    section: u64,
    mask: u64,
    draw: u64,
    reset: u64,
    cursor: Cursor,
    sample: bool,
    index_cache: Option<IndexCache>,
    stamp: WalkStamp,
    _active: Active,
}

pub(in crate::gpu) struct Closed {
    pub(super) id: WalkId,
    pub(super) bytes: Range<u64>,
    pub(super) predicted: Option<PredictedWalk>,
    members: u64,
    cb: CbId,
    writer_end: u64,
    mapping: u64,
    reset: u64,
}

pub(in crate::gpu) struct Sealed {
    pub(in crate::gpu) original_ordinal: u32,
    pub(in crate::gpu) accepted_ordinal: u32,
    pub(in crate::gpu) accepted: Range<u64>,
    pub(in crate::gpu) walk: Closed,
}

pub(crate) struct SubmitEntry {
    pub(crate) address: u64,
    pub(crate) words: u32,
    pub(crate) original: u32,
    pub(crate) accepted: Option<u32>,
}

pub(in crate::gpu) struct Submitted {
    pub(in crate::gpu) queue: u32,
    pub(in crate::gpu) sequence: u64,
    pub(in crate::gpu) spans: Box<[Sealed]>,
    pub(in crate::gpu) entries: Box<[SubmitEntry]>,
}

const WRITER_EXPOSE: u64 = 1;
const WRITER_GROW: u64 = 2;
const WRITER_INIT: u64 = 3;

pub(super) const HITS: usize = 0;
pub(super) const EXITS: usize = 1;
pub(super) const ENTERED: usize = 2;
pub(super) const CLOSED: usize = 3;
pub(super) const EMPTY: usize = 4;
pub(super) const CANDIDATES: usize = 5;
pub(super) const LIFECYCLE: usize = 6;
pub(super) const WRONG_KIND: usize = 7;
pub(super) const SEALED: usize = 8;
pub(super) const COUNTERS: usize = 9 + 3 * Reject::ALL.len();

struct Book {
    sections: Versions<6>,
    cbs: Versions<9>,
    open: Box<[Mailbox<Open>]>,
    closed: Box<[Mailbox<Closed>]>,
    closed_next: AtomicU64,
    section_fault: AtomicU64,
    cb_fault: AtomicU64,
    writers: Box<[Record<4>]>,
    writer_next: AtomicU64,
    maps: Box<[Record<3>]>,
    counts: [AtomicU64; COUNTERS],
}

impl Book {
    fn new() -> Self {
        Self {
            sections: Versions::new(SECTION_CAP),
            cbs: Versions::new(CB_CAP),
            open: (0..OPEN_CAP).map(|_| Mailbox::new()).collect(),
            closed: (0..CLOSED_CAP).map(|_| Mailbox::new()).collect(),
            closed_next: AtomicU64::new(0),
            section_fault: AtomicU64::new(0),
            cb_fault: AtomicU64::new(0),
            writers: (0..WRITER_CAP).map(|_| Record::new()).collect(),
            writer_next: AtomicU64::new(1),
            maps: (0..MAP_CAP).map(|_| Record::new()).collect(),
            counts: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    fn count(&self, field: usize, n: u64) {
        self.counts[field].fetch_add(n, Relaxed);
    }

    fn reject(&self, reason: Reject, members: u64, bytes: u64) {
        let i = 9 + 3 * reason as usize;
        self.count(i, 1);
        self.count(i + 1, members);
        self.count(i + 2, bytes);
    }

    fn open_slots(&self, producer: u64) -> impl Iterator<Item = &Mailbox<Open>> {
        let start = bucket(producer, OPEN_CAP);
        (0..PROBES).map(move |i| &self.open[(start + i) & (OPEN_CAP - 1)])
    }

    fn cancel(&self, producer: u64, reason: Reject) {
        for slot in self.open_slots(producer) {
            if slot.take_if(|item| item.id.producer == producer).is_some() {
                self.reject(reason, 0, 0);
            }
        }
    }

    fn writer(&self, begin: u64, end: u64, kind: u64) -> u64 {
        let n = self.writer_next.fetch_add(1, AcqRel);
        let slot = &self.writers[n as usize & (WRITER_CAP - 1)];
        let Some((v, w)) = slot.load() else { return n };
        if w[0] < n {
            slot.store(v, [n, begin, end, kind]);
        }
        n
    }

    fn scan_writers(&self, begin: u64, end: u64, range: &Range<u64>) -> Result<(), Reject> {
        if end < begin || end - begin > WRITER_CAP as u64 {
            return Err(Reject::WriterGap);
        }
        for n in begin..end {
            let Some((_, [id, lo, hi, kind])) = self.writers[n as usize & (WRITER_CAP - 1)].load()
            else {
                return Err(Reject::WriterGap);
            };
            if id != n {
                return Err(Reject::WriterGap);
            }
            if lo < range.end && range.start < hi {
                return Err(match kind {
                    WRITER_EXPOSE => Reject::LateFill,
                    WRITER_GROW => Reject::Grow,
                    _ => Reject::Overlap,
                });
            }
        }
        Ok(())
    }

    fn mappings_unchanged(&self, old: u64, new: u64, ranges: &[Range<u64>]) -> bool {
        if old == new {
            return true;
        }
        if new < old || new - old > MAP_CAP as u64 {
            return false;
        }
        for n in old + 1..=new {
            let slot = &self.maps[n as usize & (MAP_CAP - 1)];
            let Some((_, [generation, begin, end])) = slot.load() else {
                return false;
            };
            if generation != n || ranges.iter().any(|range| intersects(range, &(begin..end))) {
                return false;
            }
        }
        true
    }

    fn section(&self, section: u64, mapping: u64) -> Option<[u64; 6]> {
        let found = self.sections.get(section)?;
        let [_, owner, stamp, mapped, fault, _] = found;
        let owner_field = owner.checked_add(0x38)?;
        let extents = [
            section..section.checked_add(0x68)?,
            owner_field..owner_field.checked_add(8)?,
        ];
        if stamp == 0
            || !self.mappings_unchanged(mapped, mapping, &extents)
            || fault != self.section_fault.load(Acquire)
            || read64(owner_field, mapping)? != section
        {
            return None;
        }
        Some(found)
    }

    fn claim_cb(&self, id: CbId, producer: u64) -> bool {
        let mut valid = false;
        let changed = self.cbs.change(id.object, |mut record| {
            if record[1] != id.construction || record[2] != id.backing {
                return record;
            }
            valid = record[8] == 0 || record[8] == producer;
            if valid {
                record[8] = producer;
            } else {
                record[2] = 0;
            }
            record
        });
        valid && changed
    }

    fn cb(&self, cursor: Cursor, mapping: u64) -> Option<(CbId, u64)> {
        let [
            object,
            construction,
            backing,
            bottom,
            top,
            mapped,
            writer,
            fault,
            _,
        ] = self.cbs.get(cursor.object)?;
        if construction == 0
            || backing == 0
            || !self.mappings_unchanged(
                mapped,
                mapping,
                &[object..object.checked_add(0x20)?, bottom..top],
            )
            || bottom != cursor.bottom
            || top != cursor.top
            || self.cb_fault.load(Acquire) != fault
        {
            return None;
        }
        Some((
            CbId {
                object,
                construction,
                backing,
            },
            writer,
        ))
    }
}

/// The existing memory-map writer publishes this alongside its generation.
#[inline]
pub(crate) fn mapping_changed(generation: u64, start: u64, end: u64) {
    if !lifetimes_active() {
        return;
    }
    if let Some(book) = BOOK.get() {
        let slot = &book.maps[generation as usize & (MAP_CAP - 1)];
        if let Some((sequence, _)) = slot.load() {
            slot.store(sequence, [generation, start, end]);
        }
    }
}

fn read<const N: usize>(address: u64, mapping: u64) -> Option<[u8; N]> {
    let mut data = [0; N];
    copy_checked_diagnostic(address, &mut data, mapping)?;
    Some(data)
}

fn read64(address: u64, mapping: u64) -> Option<u64> {
    read(address, mapping).map(u64::from_le_bytes)
}

fn cursor(ctx: u64, mapping: u64) -> Option<Cursor> {
    let encoder = read64(ctx, mapping)?;
    let object = read64(encoder, mapping)?;
    let words = read::<32>(object, mapping)?;
    Cursor::checked(
        encoder,
        object,
        std::array::from_fn(|i| u64::from_le_bytes(words[i * 8..i * 8 + 8].try_into().unwrap())),
    )
}

fn saved(regs: *const u64, index: usize) -> u64 {
    // The patcher supplies a live, aligned register bank for the callback.
    unsafe { *regs.add(index) }
}

struct ThreadLifetime(u64);
impl Drop for ThreadLifetime {
    fn drop(&mut self) {
        cancel_fiber(self.0);
    }
}
thread_local! {
    static THREAD_LIFETIME: ThreadLifetime = ThreadLifetime(serial());
}

fn producer() -> Option<u64> {
    let (fiber, generation) = crate::hle::libs::fiber::native_pass_lifetime();
    if fiber {
        (generation != 0).then_some(generation)
    } else {
        THREAD_LIFETIME.try_with(|thread| thread.0).ok()
    }
}

pub(crate) fn cancel_fiber(producer: u64) {
    if producer != 0 {
        if let Some(book) = BOOK.get() {
            book.cancel(producer, Reject::Cancelled);
        }
    }
}

pub(crate) extern "sysv64" fn publish_section_hook(regs: *const u64, _: u32) {
    let Some(book) = BOOK.get() else { return };
    book.count(LIFECYCLE, 1);
    let owner = saved(regs, 14);
    let mapping = MAP_GEN.load(Acquire);
    let Some(section) = owner.checked_add(0x38).and_then(|at| read64(at, mapping)) else {
        book.section_fault.fetch_add(1, AcqRel);
        return;
    };
    if !book.sections.change(section, |old| {
        let stamp = if old[2] != 0 && old[1] != owner {
            0
        } else {
            serial()
        };
        [
            section,
            owner,
            stamp,
            mapping,
            book.section_fault.load(Acquire),
            0,
        ]
    }) {
        book.section_fault.fetch_add(1, AcqRel);
    }
}

pub(crate) extern "sysv64" fn retire_section_hook(regs: *const u64, _: u32) {
    let Some(book) = BOOK.get() else { return };
    book.count(LIFECYCLE, 1);
    let owner = saved(regs, 7);
    let mapping = MAP_GEN.load(Acquire);
    let Some(section) = owner.checked_add(0x38).and_then(|at| read64(at, mapping)) else {
        book.section_fault.fetch_add(1, AcqRel);
        return;
    };
    if section != 0
        && !book.sections.change(section, |mut old| {
            old[0] = section;
            old[2] = 0;
            old
        })
    {
        book.section_fault.fetch_add(1, AcqRel);
    }
}

pub(crate) extern "sysv64" fn cb_init_hook(regs: *const u64, _: u32) {
    if !lifetimes_active() {
        return;
    }
    let Some(book) = BOOK.get() else { return };
    book.count(LIFECYCLE, 1);
    let (object, bottom, top) = (saved(regs, 0), saved(regs, 6), saved(regs, 2));
    let mapping = MAP_GEN.load(Acquire);
    if object == 0 || bottom == 0 || bottom > top || (bottom | top) & 3 != 0 {
        return;
    }
    let writer = book.writer(bottom, top, WRITER_INIT) + 1;
    let construction = serial();
    let backing = serial();
    let fault = book.cb_fault.load(Acquire);
    if !book.cbs.change(object, |_| {
        [
            object,
            construction,
            backing,
            bottom,
            top,
            mapping,
            writer,
            fault,
            0,
        ]
    }) {
        book.cb_fault.fetch_add(1, AcqRel);
    }
}

pub(crate) fn grow_attempt(object: u64) {
    if !lifetimes_active() {
        return;
    }
    let Some(book) = BOOK.get() else { return };
    let Some([_, _, _, bottom, top, _, _, _, _]) = book.cbs.get(object) else {
        return;
    };
    book.writer(bottom, top, WRITER_GROW);
    if !book.cbs.change(object, |mut record| {
        record[2] = 0;
        record
    }) {
        book.cb_fault.fetch_add(1, AcqRel);
    }
}

pub(crate) fn exposed(address: u64, bytes: Option<u64>) {
    if !lifetimes_active() {
        return;
    }
    let Some(book) = BOOK.get() else { return };
    let end = bytes
        .and_then(|len| address.checked_add(len))
        .unwrap_or(u64::MAX);
    if end > address {
        book.writer(address, end, WRITER_EXPOSE);
    }
}

pub(crate) extern "sysv64" fn walk_entry_hook(regs: *const u64, _: u32) {
    let Some(book) = BOOK.get() else { return };
    let reset = OPEN_RESET.load(Acquire);
    let epoch = report::scored_epoch().unwrap_or(0);
    book.count(HITS, 1);
    let Some(producer) = producer() else { return };
    book.cancel(producer, Reject::Overlap);
    if !admit() {
        book.reject(Reject::Full, 0, 0);
        return;
    }
    let active = Active;
    let Some(rsp) = saved(regs, 4).checked_add(SAVED_RSP_BIAS) else {
        return;
    };
    let (section, mask, draw, ctx) = (
        saved(regs, 7),
        saved(regs, 6),
        saved(regs, 2),
        saved(regs, 1),
    );
    let mapping = MAP_GEN.load(Acquire);
    let reader = |at, bytes: &mut [u8]| copy_checked_diagnostic(at, bytes, mapping);
    let memory = GameMemory::new(&reader);
    let Some(game) = GameScope::single_mask_kind_zero(section, mask, draw, ctx, &memory) else {
        book.count(WRONG_KIND, 1);
        return;
    };
    let Some(section_stamp) = book.section(section, mapping) else {
        book.reject(Reject::Section, 0, 0);
        return;
    };
    let Some(cursor) = cursor(ctx, mapping) else {
        book.reject(Reject::Cursor, 0, 0);
        return;
    };
    let Some((cb, _)) = book.cb(cursor, mapping) else {
        book.reject(Reject::Cb, 0, 0);
        return;
    };
    if !book.claim_cb(cb, producer) {
        book.reject(Reject::Overlap, 0, 0);
        return;
    }
    if reset != OPEN_RESET.load(Acquire) {
        book.reject(Reject::Cancelled, 0, 0);
        return;
    }
    let sample = report::select_walk(epoch) && witnesses_active();
    let stamp = WalkStamp {
        section: section_stamp,
        cb,
        mapping,
        inputs: read_walk(&game, &memory),
    };
    let id = WalkId {
        epoch,
        producer,
        activation: serial(),
    };
    let mut opening = Open {
        id,
        rsp,
        ctx,
        section,
        mask,
        draw,
        reset,
        cursor,
        sample,
        index_cache: sample
            .then(|| read_index_cache(&memory, cursor.encoder))
            .and_then(|field| field.get().ok().copied()),
        stamp,
        _active: active,
    };
    for slot in book.open_slots(producer) {
        match slot.put(opening) {
            Ok(()) => {
                book.count(ENTERED, 1);
                return;
            }
            Err(returned) => opening = returned,
        }
    }
    book.reject(Reject::Full, 0, 0);
}

pub(crate) extern "sysv64" fn walk_exit_hook(regs: *const u64, _: u32) {
    let Some(book) = BOOK.get() else { return };
    book.count(EXITS, 1);
    let Some(producer) = producer() else { return };
    let Some(rsp) = saved(regs, 4).checked_add(SAVED_RSP_BIAS + FRAME_BYTES) else {
        return;
    };
    let open = book
        .open_slots(producer)
        .find_map(|slot| slot.take_if(|scope| scope.id.producer == producer && scope.rsp == rsp));
    let Some(open) = open else {
        book.cancel(producer, Reject::Cancelled);
        return;
    };
    match close_walk(book, &open) {
        Ok(None) => {}
        Ok(Some(mut closed)) => {
            let first = book.closed_next.fetch_add(1, Relaxed) as usize;
            for step in 0..PROBES {
                let slot = &book.closed[(first + step) & (CLOSED_CAP - 1)];
                slot.take_if(|item| item.reset < closed.reset);
                match slot.put(closed) {
                    Ok(()) => return,
                    Err(value) => closed = value,
                }
            }
            book.reject(
                Reject::Full,
                closed.members,
                closed.bytes.end - closed.bytes.start,
            );
        }
        Err(reason) => book.reject(reason, 0, 0),
    }
}

fn close_walk(book: &Book, open: &Open) -> Result<Option<Closed>, Reject> {
    if open.reset != OPEN_RESET.load(Acquire) {
        return Err(Reject::Cancelled);
    }
    let mapping = MAP_GEN.load(Acquire);
    if mapping != open.stamp.mapping {
        return Err(Reject::Mapping);
    }
    let end = cursor(open.ctx, mapping).ok_or(Reject::Cursor)?;
    let (cb, writer_start) = book.cb(end, mapping).ok_or(Reject::Cb)?;
    if end.encoder != open.cursor.encoder
        || end.object != open.cursor.object
        || end.bottom != open.cursor.bottom
        || end.top != open.cursor.top
        || end.up < open.cursor.up
    {
        return Err(Reject::CursorChanged);
    }
    let section = book.section(open.section, mapping).ok_or(Reject::Section)?;
    let reader = |at, bytes: &mut [u8]| copy_checked_diagnostic(at, bytes, mapping);
    let memory = GameMemory::new(&reader);
    let game =
        GameScope::single_mask_kind_zero(open.section, open.mask, open.draw, open.ctx, &memory)
            .ok_or(Reject::ReadChanged)?;
    let stamp = WalkStamp {
        section,
        cb,
        mapping,
        inputs: read_walk(&game, &memory),
    };
    accept_walk(&open.stamp, &stamp)?;
    let bytes = open.cursor.up..end.up;
    let members = stamp.inputs.members.get().map_or(0, |items| items.len() as u64);
    book.count(CLOSED, 1);
    book.count(CANDIDATES, members);
    if bytes.is_empty() {
        if matches!(stamp.inputs.indirect_base, GameField::Read(None)) {
            book.count(EMPTY, 1);
        }
        return Ok(None);
    }
    let writer_end = book.writer_next.load(Acquire);
    book.scan_writers(writer_start, writer_end, &bytes)?;
    let predicted = (open.sample && witnesses_active()).then(|| {
        let verified_cache = open.index_cache.filter(|start| {
            read_index_cache(&memory, end.encoder)
                .get()
                .is_ok_and(|finish| start.force == finish.force)
        });
        predict_with_cache(&stamp.inputs, &GameMaps, verified_cache)
    });
    Ok(Some(Closed {
        id: open.id,
        bytes,
        predicted,
        members,
        cb,
        writer_end,
        mapping,
        reset: open.reset,
    }))
}

fn intersects(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

#[inline(always)]
pub(crate) fn sealing_active(queue: u32, entries: u32) -> bool {
    if GATE.load(Relaxed) & (ADMISSION | ACTIVE_WALKS) == 0 || queue != crate::gpu::GFX {
        return false;
    }
    if entries > MAX_SUBMIT_ENTRIES {
        // The skipped submission may consume any pending span.
        reset();
        if let Some(book) = BOOK.get() {
            book.reject(Reject::Full, 0, 0);
        }
        return false;
    }
    true
}

pub(in crate::gpu) fn seal_submission(
    queue: u32,
    buffers: &[(u64, u32)],
    entries: &[SubmitEntry],
) -> Vec<Sealed> {
    if !sealing_active(queue, entries.len() as u32) {
        return Vec::new();
    }
    let Some(book) = BOOK.get() else {
        return Vec::new();
    };
    let Some(producer) = producer() else {
        return Vec::new();
    };
    let reset = OPEN_RESET.load(Acquire);
    let mapping = MAP_GEN.load(Acquire);
    let accepted: Vec<_> = entries
        .iter()
        .filter_map(|entry| {
            let i = entry.accepted? as usize;
            let &(base, dw) = buffers.get(i)?;
            if entry.address != base || entry.words != dw {
                return None;
            }
            let end = base.checked_add(u64::from(dw) * 4)?;
            (end > base).then_some((i, entry.original, base..end))
        })
        .collect();
    let mut spans = Vec::new();
    for slot in &book.closed {
        let Some(walk) = slot.take_if(|closed| {
            closed.reset < reset
                || (closed.reset == reset && accepted
                    .iter()
                    .any(|(_, _, range)| intersects(range, &closed.bytes)))
        }) else {
            continue;
        };
        let members = walk.members;
        let bytes = walk.bytes.end - walk.bytes.start;
        if walk.reset != reset {
            book.reject(Reject::Cancelled, members, bytes);
            continue;
        }
        let Some(cb_end) = walk.cb.object.checked_add(0x20) else {
            book.reject(Reject::Cb, members, bytes);
            continue;
        };
        if !book.mappings_unchanged(
            walk.mapping,
            mapping,
            &[walk.bytes.clone(), walk.cb.object..cb_end],
        ) {
            book.reject(Reject::Mapping, members, bytes);
            continue;
        }
        if walk.id.producer != producer {
            book.reject(Reject::WriterGap, members, bytes);
            continue;
        }
        let Some([_, construction, backing, _, _, _, _, fault, _]) = book.cbs.get(walk.cb.object)
        else {
            book.reject(Reject::Cb, members, bytes);
            continue;
        };
        if construction != walk.cb.construction
            || backing != walk.cb.backing
            || fault != book.cb_fault.load(Acquire)
        {
            book.reject(Reject::Grow, members, bytes);
            continue;
        }
        let mut hits = accepted
            .iter()
            .filter(|(_, _, range)| intersects(range, &walk.bytes));
        let Some((i, original, range)) = hits.next() else {
            book.reject(Reject::Unmatched, members, bytes);
            continue;
        };
        if hits.next().is_some() || walk.bytes.start < range.start || walk.bytes.end > range.end {
            book.reject(Reject::Overlap, members, bytes);
            continue;
        }
        if let Err(reason) =
            book.scan_writers(walk.writer_end, book.writer_next.load(Acquire), &walk.bytes)
        {
            book.reject(reason, members, bytes);
            continue;
        }
        spans.push(Sealed {
            original_ordinal: *original,
            accepted_ordinal: *i as u32,
            accepted: range.clone(),
            walk,
        });
    }
    spans.sort_unstable_by_key(|span| (span.accepted_ordinal, span.walk.bytes.start));
    let mut start = 0;
    let mut exclusive = vec![true; spans.len()];
    while start < spans.len() {
        let first = &spans[start];
        let mut top = first.walk.bytes.end;
        let mut end = start + 1;
        while let Some(next) = spans.get(end).filter(|next| {
            next.accepted_ordinal == first.accepted_ordinal && next.walk.bytes.start < top
        }) {
            top = top.max(next.walk.bytes.end);
            end += 1;
        }
        if end > start + 1 {
            exclusive[start..end].fill(false);
        }
        start = end;
    }
    let mut flags = exclusive.into_iter();
    spans.retain(|span| {
        let keep = flags.next().unwrap_or(false);
        if !keep {
            book.reject(
                Reject::Overlap,
                span.walk.members,
                span.walk.bytes.end - span.walk.bytes.start,
            );
        }
        keep
    });
    book.count(SEALED, spans.len() as u64);
    spans
}

pub(super) fn writer_still_known(walk: &Closed) -> bool {
    let Some(book) = BOOK.get() else { return false };
    let Some([_, construction, backing, _, _, _, _, fault, producer]) =
        book.cbs.get(walk.cb.object)
    else {
        return false;
    };
    let Some(cb_end) = walk.cb.object.checked_add(0x20) else {
        return false;
    };
    book.mappings_unchanged(
        walk.mapping,
        MAP_GEN.load(Acquire),
        &[walk.bytes.clone(), walk.cb.object..cb_end],
    ) && walk.reset == OPEN_RESET.load(Acquire)
        && construction == walk.cb.construction
        && backing == walk.cb.backing
        && fault == book.cb_fault.load(Acquire)
        && producer == walk.id.producer
        && book
            .scan_writers(walk.writer_end, book.writer_next.load(Acquire), &walk.bytes)
            .is_ok()
}

pub(super) fn capture_counts() -> [u64; COUNTERS] {
    BOOK.get().map_or([0; COUNTERS], |book| {
        std::array::from_fn(|i| book.counts[i].load(Relaxed))
    })
}

pub(super) fn rejected_rows() -> impl Iterator<Item = (&'static str, usize)> {
    Reject::ALL
        .into_iter()
        .map(|reason| (reason.name(), 9 + 3 * reason as usize))
}

#[derive(Clone)]
pub(in crate::gpu) struct Invocation {
    pub(in crate::gpu) submitted: std::sync::Arc<Submitted>,
    pub(in crate::gpu) ordinal: u32,
    pub(in crate::gpu) number: u64,
    pub(in crate::gpu) replay: u64,
    pub(in crate::gpu) evidence: std::sync::Arc<super::witness::Execution>,
    start: u64,
}

impl Invocation {
    fn begin(
        submitted: &std::sync::Arc<Submitted>,
        ordinal: usize,
        start: u64,
        replay: bool,
    ) -> Option<Self> {
        let ordinal = u32::try_from(ordinal).ok()?;
        if !witnesses_active()
            || submitted.sequence == 0
            || !submitted
                .spans
                .iter()
                .any(|span| span.accepted_ordinal == ordinal && span.walk.predicted.is_some())
        {
            return None;
        }
        let number = serial();
        Some(Self {
            submitted: submitted.clone(),
            ordinal,
            number,
            replay: if replay { number } else { 0 },
            evidence: std::sync::Arc::new(super::witness::Execution::new(
                submitted.clone(),
                ordinal,
            )),
            start,
        })
    }

    pub(in crate::gpu) fn span_index(&self, packet: u64, words: u64) -> Option<usize> {
        let end = packet.checked_add(words.checked_mul(4)?)?;
        let spans = &self.submitted.spans;
        let index = spans
            .partition_point(|span| {
                (span.accepted_ordinal, span.walk.bytes.start) <= (self.ordinal, packet)
            })
            .checked_sub(1)?;
        let span = &spans[index];
        if span.accepted_ordinal != self.ordinal
            || span.walk.predicted.is_none()
            || self.start > span.walk.bytes.start
            || !span.accepted.contains(&packet)
            || words == 0
            || end > span.walk.bytes.end
        {
            return None;
        }
        Some(index)
    }
}

thread_local! {
    static INVOCATION: std::cell::RefCell<Option<Invocation>> = const { std::cell::RefCell::new(None) };
}

pub(in crate::gpu) struct OriginGuard(Option<Invocation>);

impl OriginGuard {
    fn enter(invocation: Option<Invocation>) -> Self {
        Self(INVOCATION.with(|slot| slot.replace(invocation)))
    }

    pub(in crate::gpu) fn buffer(
        submitted: &std::sync::Arc<Submitted>,
        ordinal: usize,
        start: u64,
        replay: bool,
    ) -> Option<Self> {
        Invocation::begin(submitted, ordinal, start, replay).map(|item| Self::enter(Some(item)))
    }

    pub(in crate::gpu) fn worker(invocation: &Invocation) -> Self {
        Self::enter(Some(invocation.clone()))
    }

    pub(in crate::gpu) fn unproved_child() -> Option<Self> {
        if !super::witness::recording_packets() {
            return None;
        }
        INVOCATION.with(|slot| slot.replace(None).map(|previous| Self(Some(previous))))
    }
}

impl Drop for OriginGuard {
    fn drop(&mut self) {
        INVOCATION.with(|slot| {
            slot.replace(self.0.take());
        });
    }
}

pub(in crate::gpu) fn current_origin() -> Option<Invocation> {
    if !super::witness::recording_packets() {
        return None;
    }
    INVOCATION.with(|slot| slot.borrow().clone())
}

pub(in crate::gpu) fn packet_origin(at: u64, words: u64) -> Option<(Invocation, usize)> {
    if !super::witness::recording_packets() {
        return None;
    }
    INVOCATION.with(|slot| {
        let current = slot.borrow();
        let invocation = current.as_ref()?;
        let index = invocation.span_index(at, words)?;
        Some((invocation.clone(), index))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cursor_checks_every_boundary_and_accepts_zero_bytes() {
        let start = Cursor::checked(1, 2, [0x1000, 0x2000, 0x1800, 0x1900]).unwrap();
        assert!((start.up..start.up).is_empty());
        for invalid in [
            [0x1001, 0x2000, 0x1800, 0x1900],
            [0x1000, 0x2001, 0x1800, 0x1900],
            [0x1000, 0x2000, 0x1801, 0x1900],
            [0x1000, 0x2000, 0x1800, 0x1901],
            [0x1000, 0x2000, 0x1900, 0x1800],
            [0x1000, 0x2000, 0x1800, 0x2400],
        ] {
            assert!(Cursor::checked(1, 2, invalid).is_none());
        }
    }

    #[test]
    fn version_slots_keep_retirement_and_republication_distinct() {
        let table = Versions::<4>::new(32);
        assert!(table.change(0x1000, |_| [0x1000, 17, 3, 0x8000]));
        assert!(table.change(0x1000, |old| [old[0], 0, 0, old[3]]));
        assert_eq!(table.get(0x1000), Some([0x1000, 0, 0, 0x8000]));
        assert!(table.change(0x1000, |_| [0x1000, 18, 4, 0x8000]));
        assert_eq!(table.get(0x1000), Some([0x1000, 18, 4, 0x8000]));
    }

    #[test]
    fn intervals_do_not_match_a_touching_boundary() {
        assert!(!intersects(&(0x1000..0x1080), &(0x1080..0x2000)));
        assert!(intersects(&(0x1000..0x1080), &(0x107c..0x2000)));
    }
}
