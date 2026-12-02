//! Native recorder shared by the observation lanes.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static BOOT_LEVEL: AtomicU64 = AtomicU64::new(0);

pub(crate) fn initialize(boot_level: u64) {
    BOOT_LEVEL.store(boot_level, Relaxed);
}

pub(crate) fn boot_level() -> u64 {
    BOOT_LEVEL.load(Relaxed)
}

#[inline(always)]
pub(crate) fn level() -> u64 {
    // The loader initializes this word before starting the title.
    unsafe { (*super::tune::native_observe_word()).load(Relaxed) }
}

pub(super) fn set_level(value: u64) -> bool {
    if value > 2 {
        return false;
    }
    unsafe { (*super::tune::native_observe_word()).store(value, Relaxed) };
    true
}

use std::cell::{Cell, UnsafeCell};
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::rc::Rc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::{Acquire, Release, SeqCst}};
use windows_sys::Win32::System::Performance::QueryPerformanceCounter;

pub(crate) const U: u64 = u64::MAX;
pub(crate) const WIRE_VERSION: u32 = 1;
pub(crate) const ROW_BYTES: usize = 96;

#[repr(u16)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Tag {
    Flip = 1, Submit, Root, Packet, Outcome, Batch, Stage, Slot, Words,
    Class, Sync, Upper, Identity, Span, Buffer, Patch, Copy, Fiber,
    Visibility, Wait, Publish, Lifetime, Gap, Signature,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Row {
    pub tick: u64,
    pub id: u64,
    pub parent: u64,
    pub w: [u64; 8],
    pub epoch: u32,
    pub tag: u16,
    pub writer: u16,
}

const _: () = assert!(std::mem::size_of::<Row>() == ROW_BYTES);

impl Row {
    pub(crate) fn encode(self) -> [u8; ROW_BYTES] {
        let mut bytes = [0; ROW_BYTES];
        for (word, dest) in [self.tick, self.id, self.parent].into_iter().chain(self.w).zip(bytes[..88].chunks_exact_mut(8)) {
            dest.copy_from_slice(&word.to_le_bytes());
        }
        bytes[88..92].copy_from_slice(&self.epoch.to_le_bytes());
        bytes[92..94].copy_from_slice(&self.tag.to_le_bytes());
        bytes[94..96].copy_from_slice(&self.writer.to_le_bytes());
        bytes
    }

    pub(crate) fn decode(bytes: &[u8; ROW_BYTES]) -> Self {
        let word = |i: usize| u64::from_le_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap());
        Self {
            tick: word(0),
            id: word(1),
            parent: word(2),
            w: std::array::from_fn(|i| word(i + 3)),
            epoch: u32::from_le_bytes(bytes[88..92].try_into().unwrap()),
            tag: u16::from_le_bytes(bytes[92..94].try_into().unwrap()),
            writer: u16::from_le_bytes(bytes[94..96].try_into().unwrap()),
        }
    }
}

/// Version 1 wire codes. Code values are local to their field.
pub(crate) mod code {
    pub(crate) mod kind {
        pub(crate) const DRAW: u64 = 0;
        pub(crate) const DISPATCH: u64 = 1;
        pub(crate) const SIDE_EFFECT: u64 = 2;
        pub(crate) const HOST_HELPER: u64 = 3;
    }

    pub(crate) mod words {
        pub(crate) const PIPELINE_KEY: u64 = 1;
        pub(crate) const STAGE_KEY: u64 = 2;
        pub(crate) const VIEW: u64 = 3;
        pub(crate) const DESCRIPTOR: u64 = 4;
        pub(crate) const ARGUMENTS: u64 = 5;
        pub(crate) const SITE: u64 = 6;
        pub(crate) const BOUND_SET: u64 = 7;
        pub(crate) const SAMPLER: u64 = 8;
        pub(crate) const INLINE: u64 = 9;
    }

    pub(crate) mod disposition {
        pub(crate) const ACCEPTED: u64 = 1;
        pub(crate) const REJECTED: u64 = 2;
        pub(crate) const KEPT: u64 = 3;
        pub(crate) const DISCARDED: u64 = 4;
        pub(crate) const SUBSTITUTE: u64 = 5;
        pub(crate) const NO_OP: u64 = 6;
        pub(crate) const SKIPPED: u64 = 7;
        pub(crate) const TRUNCATED: u64 = 8;
        pub(crate) const CONDITIONAL: u64 = 9;
        pub(crate) const INVALID: u64 = 10;
        pub(crate) const UNSUPPORTED: u64 = 11;
        pub(crate) const PENDING: u64 = 12;
        pub(crate) const SUBMITTED: u64 = 13;
        pub(crate) const COMPLETE: u64 = 14;
        pub(crate) const FAILED: u64 = 15;
        pub(crate) const OBSERVED: u64 = 16;
        pub(crate) const UNPROVEN: u64 = 17;
    }

    pub(crate) mod stage {
        pub(crate) const INDEX: u64 = 0xfffc;
        pub(crate) const ARGUMENTS: u64 = 0xfffd;
        pub(crate) const ATTACHMENTS: u64 = 0xfffe;
        pub(crate) const SIDE_EFFECT: u64 = 0xffff;
    }

    pub(crate) mod buffer {
        pub(crate) const INIT: u64 = 1;
    }
}

pub(crate) fn packed_slot(stage: u64, set: u64, binding: u64, array_index: u64) -> Option<u64> {
    if stage > 0xffff || set > 0xff || binding > 0xff_ffff || array_index > 0xffff {
        return None;
    }
    Some((stage << 48) | (set << 40) | (binding << 16) | array_index)
}

#[inline]
pub(crate) fn now() -> u64 {
    let mut tick = 0i64;
    unsafe { QueryPerformanceCounter(&mut tick) };
    tick as u64
}

const WRITERS: usize = 128;
const PAGE_ROWS: usize = 1024;
const DETAIL_PAGES: usize = 4096;
const HISTORY_PAGES: usize = (32 << 20) / (PAGE_ROWS * ROW_BYTES);
const NO_SLOT: usize = usize::MAX;
const MAX_EPOCH: u32 = 0x7f_ffff;
const HISTORY_ID: u64 = 1 << 55;
const DETAIL: usize = 0;
const HISTORY: usize = 1;

static DETAIL_EPOCH: AtomicU32 = AtomicU32::new(0);
static DETAIL_RECORD: AtomicU32 = AtomicU32::new(0);
static HISTORY_EPOCH: AtomicU32 = AtomicU32::new(0);
static STORAGE: OnceLock<Storage> = OnceLock::new();

#[inline]
pub(crate) fn detail() -> bool {
    DETAIL_RECORD.load(Relaxed) != 0
}

struct Page {
    committed: AtomicUsize,
    rows: Box<[UnsafeCell<MaybeUninit<Row>>]>,
}

// A page has one writer up to reset. Readers only access the immutable prefix
// published by that writer. Reset requires closed admission and quiescence.
unsafe impl Sync for Page {}

impl Page {
    fn new() -> Self {
        let mut rows = Vec::with_capacity(PAGE_ROWS);
        rows.resize_with(PAGE_ROWS, || UnsafeCell::new(MaybeUninit::<Row>::uninit()));
        let bytes = rows.as_mut_ptr().cast::<u8>();
        for offset in (0..PAGE_ROWS * ROW_BYTES).step_by(4096) {
            unsafe { bytes.add(offset).write_volatile(0) };
        }
        unsafe { bytes.add(PAGE_ROWS * ROW_BYTES - 1).write_volatile(0) };
        Self { committed: AtomicUsize::new(0), rows: rows.into_boxed_slice() }
    }

    fn push(&self, index: usize, row: Row) {
        unsafe { (*self.rows[index].get()).write(row) };
        self.committed.store(index + 1, Release);
    }

    fn prefix(&self) -> impl Iterator<Item = Row> + '_ {
        self.rows[..self.committed.load(Acquire)].iter().map(|r| unsafe { *(*r.get()).assume_init_ref() })
    }
}

#[derive(Default)]
struct Drops {
    no_writer: AtomicU64,
    no_page: AtomicU64,
    reentrant: AtomicU64,
    definition: AtomicU64,
    no_id: AtomicU64,
}

struct Bank {
    next: AtomicUsize,
    pages: Box<[Page]>,
    drops: Drops,
}

impl Bank {
    fn new(pages: usize) -> Self {
        Self {
            next: AtomicUsize::new(0),
            pages: (0..pages).map(|_| Page::new()).collect(),
            drops: Drops::default(),
        }
    }
}

struct Writer {
    live: [AtomicU32; 2],
    scope: AtomicU32,
}

impl Writer {
    const fn new() -> Self {
        Self { live: [const { AtomicU32::new(0) }; 2], scope: AtomicU32::new(0) }
    }
}

struct Storage {
    next_writer: AtomicUsize,
    writers: [Writer; WRITERS],
    banks: [Bank; 2],
}

impl Storage {
    fn new() -> Self {
        Self {
            next_writer: AtomicUsize::new(0),
            writers: [const { Writer::new() }; WRITERS],
            banks: [Bank::new(DETAIL_PAGES), Bank::new(HISTORY_PAGES)],
        }
    }
}

fn claim(next: &AtomicUsize, end: usize) -> Option<usize> {
    if next.load(Relaxed) >= end {
        return None;
    }
    let i = next.fetch_add(1, Relaxed);
    (i < end).then_some(i)
}

#[derive(Clone, Copy)]
struct PageCursor {
    epoch: u32,
    page: usize,
    used: usize,
}

impl PageCursor {
    const EMPTY: Self = Self { epoch: 0, page: NO_SLOT, used: 0 };
}

#[derive(Clone, Copy)]
struct Cursor {
    writer: usize,
    seq: u32,
    pages: [PageCursor; 2],
}

thread_local! {
    static CURSOR: Cell<Cursor> = const { Cell::new(Cursor { writer: NO_SLOT, seq: 0, pages: [PageCursor::EMPTY; 2] }) };
    static BUSY: Cell<bool> = const { Cell::new(false) };
    static PARENT: Cell<u64> = const { Cell::new(0) };
}

pub(crate) struct Scope {
    previous: Option<u64>,
    pin: Option<(&'static AtomicU32, u32)>,
    thread_bound: PhantomData<Rc<()>>,
}

impl Drop for Scope {
    fn drop(&mut self) {
        if let Some(previous) = self.previous {
            PARENT.with(|p| p.set(previous));
        }
        if let Some((live, previous)) = self.pin {
            live.store(previous, SeqCst);
        }
    }
}

fn id_epoch(id: u64) -> u32 {
    ((id >> 32) as u32) & MAX_EPOCH
}

/// A scope holds detail admission for synchronous children through a stop.
pub(crate) fn scope(parent: u64) -> Scope {
    if level() == 0 {
        return Scope { previous: None, pin: None, thread_bound: PhantomData };
    }
    let previous = Some(PARENT.with(|p| p.replace(parent)));
    let pin = if parent != 0 && parent & HISTORY_ID == 0 {
        STORAGE.get().and_then(|storage| {
            let epoch = id_epoch(parent);
            let mut cursor = CURSOR.with(Cell::get);
            if cursor.writer == NO_SLOT {
                if DETAIL_EPOCH.load(SeqCst) != epoch {
                    return None;
                }
                cursor.writer = writer_for(storage, &storage.banks[DETAIL], cursor.writer)?;
                CURSOR.with(|c| c.set(cursor));
            }
            let live = &storage.writers[cursor.writer].scope;
            let old = live.load(Relaxed);
            if old == epoch {
                return None;
            }
            // A nested stale parent must not release the outer scope's pin.
            if old != 0 || epoch == 0 {
                return None;
            }
            live.store(epoch, SeqCst);
            if DETAIL_EPOCH.load(SeqCst) == epoch {
                Some((live, old))
            } else {
                live.store(old, SeqCst);
                None
            }
        })
    } else {
        None
    };
    Scope { previous, pin, thread_bound: PhantomData }
}

pub(crate) fn current() -> u64 {
    if level() == 0 { 0 } else { PARENT.with(Cell::get) }
}

fn writer_for(storage: &Storage, bank: &Bank, writer: usize) -> Option<usize> {
    if writer != NO_SLOT {
        return Some(writer);
    }
    let claimed = claim(&storage.next_writer, WRITERS);
    if claimed.is_none() {
        bank.drops.no_writer.fetch_add(1, Relaxed);
    }
    claimed
}

struct Emission<'a> {
    live: &'a AtomicU32,
    busy: &'a Cell<bool>,
}

impl Drop for Emission<'_> {
    fn drop(&mut self) {
        self.live.store(0, SeqCst);
        self.busy.set(false);
    }
}

fn history_tag(tag: Tag, w: &[u64; 8]) -> bool {
    matches!(tag, Tag::Publish | Tag::Lifetime) || (tag == Tag::Buffer && w[5] == code::buffer::INIT)
}

fn history_context(tag: Tag) -> bool {
    matches!(tag, Tag::Upper | Tag::Identity | Tag::Words | Tag::Gap)
}

pub(crate) fn emit(tag: Tag, parent: u64, w: [u64; 8]) -> u64 {
    if level() == 0 {
        return 0;
    }
    let Some(storage) = STORAGE.get() else { return 0 };
    let detail_epoch = DETAIL_EPOCH.load(SeqCst);
    let parent_epoch = id_epoch(parent);
    let parent_history = parent & HISTORY_ID != 0;
    let recording = DETAIL_RECORD.load(Relaxed);
    let bank_id = if history_tag(tag, &w) || parent_history || (parent == 0 && recording == 0 && history_context(tag)) {
        HISTORY
    } else {
        DETAIL
    };
    let epoch = if bank_id == DETAIL {
        if parent != 0 { parent_epoch } else { recording }
    } else {
        HISTORY_EPOCH.load(SeqCst)
    };
    if epoch == 0 {
        return 0;
    }
    let bank = &storage.banks[bank_id];
    BUSY.with(|busy| {
        if busy.replace(true) {
            bank.drops.reentrant.fetch_add(1, Relaxed);
            return 0;
        }
        let mut cursor = CURSOR.with(Cell::get);
        if cursor.writer == NO_SLOT {
            let Some(writer) = writer_for(storage, bank, cursor.writer) else {
                busy.set(false);
                return 0;
            };
            cursor.writer = writer;
            CURSOR.with(|c| c.set(cursor));
        }
        let writer = &storage.writers[cursor.writer];
        let live = &writer.live[bank_id];
        live.store(epoch, SeqCst);
        let _emission = Emission { live, busy };
        let admitted = if bank_id == HISTORY {
            HISTORY_EPOCH.load(SeqCst) == epoch
        } else {
            let pinned = writer.scope.load(Relaxed) == epoch;
            let late = parent != 0 && matches!(tag, Tag::Outcome | Tag::Batch | Tag::Gap | Tag::Words);
            pinned || (detail_epoch == epoch && DETAIL_EPOCH.load(SeqCst) == epoch && (recording == epoch || late))
        };
        if !admitted {
            return 0;
        }
        if tag == Tag::Words && (w[2] > 5 || w[1].checked_add(w[2]).is_none()) {
            bank.drops.definition.fetch_add(1, Relaxed);
            return 0;
        }
        let Some(seq) = cursor.seq.checked_add(1) else {
            bank.drops.no_id.fetch_add(1, Relaxed);
            return 0;
        };
        let page = &mut cursor.pages[bank_id];
        if bank_id == DETAIL && page.epoch != epoch {
            *page = PageCursor::EMPTY;
            page.epoch = epoch;
        }
        if page.page == NO_SLOT || page.used == PAGE_ROWS {
            let Some(index) = claim(&bank.next, bank.pages.len()) else {
                bank.drops.no_page.fetch_add(1, Relaxed);
                if tag == Tag::Words {
                    bank.drops.definition.fetch_add(1, Relaxed);
                }
                return 0;
            };
            page.page = index;
            page.used = 0;
        }
        let id = ((cursor.writer as u64 + 1) << 56) | ((bank_id as u64) << 55) | ((epoch as u64) << 32) | u64::from(seq);
        let row = Row { tick: now(), id, parent, w, epoch, tag: tag as u16, writer: cursor.writer as u16 };
        bank.pages[page.page].push(page.used, row);
        page.used += 1;
        cursor.seq = seq;
        CURSOR.with(|c| c.set(cursor));
        id
    })
}

/// Emit a full definition without heap storage. The first row belongs to
/// parent. Every continuation names the first row instead.
pub(crate) fn words(parent: u64, kind: u64, words: &[u64]) -> u64 {
    let mut first = 0;
    for (i, chunk) in words.chunks(5).enumerate() {
        let mut w = [U; 8];
        w[..3].copy_from_slice(&[kind, (i * 5) as u64, chunk.len() as u64]);
        w[3..3 + chunk.len()].copy_from_slice(chunk);
        let id = emit(Tag::Words, if first == 0 { parent } else { first }, w);
        if id == 0 {
            return 0;
        }
        if first == 0 {
            first = id;
        }
    }
    first
}
