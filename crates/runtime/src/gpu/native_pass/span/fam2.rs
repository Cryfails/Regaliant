//! Second control family: the CPU model consumers at +0xab57d0 and +0xab5d30.
//!
//! Diagnostic only. The old core still draws every row. These hooks scope the
//! family: its spans, its lists, the join to the old core's decoded draws and
//! its share. A span is the command bytes one consumer call wrote. It travels
//! through the same closed table, sealing and execution lookup as the first
//! family, with a family field on the closed span.

use std::fmt::Write;
use std::ops::Range;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering::*};

use super::{
    BOOK, CLOSED_CAP, CLOSED_PENDING, Closed, Cursor, DataRanges, Mailbox, OPEN_RESET, PROBES, Sealed, WalkId, bucket,
    producer, saved, serial,
};
use crate::gpu::native_pass::cost::{self, Group, TickPair};
use crate::gpu::native_pass::report;
use crate::mem::{MAP_GEN, copy_checked_walk};

pub(in crate::gpu::native_pass) mod rows;
pub(in crate::gpu::native_pass) use rows::memory_usage;

// ---------------------------------------------------------------------------
// Sites. The entries and exits are the only places this family hooks.

pub(crate) struct Site {
    pub(crate) rva: u64,
    pub(crate) len: usize,
    pub(crate) hash: u64,
    pub(crate) consumer: u32,
    pub(crate) exit: bool,
}

pub(crate) const SITES: [Site; 4] = [
    Site { rva: 0xab57d0, len: 6, hash: 0x82d75a35aabe38aa, consumer: 0, exit: false },
    Site { rva: 0xab5d0c, len: 7, hash: 0x98fe5dc0e092a9e3, consumer: 0, exit: true },
    Site { rva: 0xab5d30, len: 6, hash: 0x82d75a35aabe38aa, consumer: 1, exit: false },
    Site { rva: 0xab605e, len: 5, hash: 0xf09bb2dab950a421, consumer: 1, exit: true },
];

/// Which consumers may be hooked, and how many sites failed their fingerprint.
/// A consumer needs both its entry and its exit. Nothing is patched otherwise.
pub(crate) fn judge(hash_at: impl Fn(u64, usize) -> Option<u64>) -> ([bool; 2], u64) {
    let mut ok = [true; 2];
    let mut refused = 0;
    for site in &SITES {
        if hash_at(site.rva, site.len) != Some(site.hash) {
            ok[site.consumer as usize] = false;
            refused += 1;
        }
    }
    (ok, refused)
}

pub(crate) fn admit(hash_at: impl Fn(u64, usize) -> Option<u64>) -> [bool; 2] {
    let (ok, refused) = judge(hash_at);
    count(REFUSED + Refuse::Fingerprint as usize, refused);
    ok
}

pub(crate) fn patch_refused(sites: u64) {
    count(REFUSED + Refuse::Patch as usize, sites);
}

/// The entry hook runs only while a native_pass window is armed. That is the
/// same word the first family's timing diversion uses.
pub(crate) fn entry_gate_address() -> u64 {
    cost::armed_address()
}

/// The exit hook runs only while a span of this family is open.
pub(crate) fn exit_gate_address() -> u64 {
    OPEN_COUNT.as_ptr() as u64
}

// ---------------------------------------------------------------------------
// Counters. The cumulative ones travel in the flip cuts like the first
// family's. The join cells carry their window epoch, because the draws are
// decoded after the window.

const ENTERED: usize = 0;
const EMPTY: usize = 1;
const OPENED: usize = 2;
const ROWS: usize = 3;
const CLOSED: usize = 4;
const SEALED: usize = 5;
const DRAWS: usize = 6;
const REFUSED: usize = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum Refuse {
    Fingerprint,
    Bounds,
    Generation,
    Nested,
    MissingExit,
    Full,
    Patch,
}

impl Refuse {
    const ALL: [Self; 7] = [
        Self::Fingerprint, Self::Bounds, Self::Generation, Self::Nested, Self::MissingExit, Self::Full, Self::Patch,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Fingerprint => "fingerprint",
            Self::Bounds => "bounds",
            Self::Generation => "generation",
            Self::Nested => "nested",
            Self::MissingExit => "missing_exit",
            Self::Full => "full",
            Self::Patch => "patch",
        }
    }
}

pub(super) const FIELDS: usize = REFUSED + Refuse::ALL.len();
static COUNTS: [AtomicU64; FIELDS] = [const { AtomicU64::new(0) }; FIELDS];

fn count(field: usize, n: u64) {
    if n != 0 {
        COUNTS[field].fetch_add(n, Relaxed);
    }
}

fn refuse(reason: Refuse) {
    count(REFUSED + reason as usize, 1);
}

pub(super) fn load(field: usize) -> u64 {
    COUNTS.get(field).map_or(0, |cell| cell.load(Relaxed))
}

const J_SPANS: usize = 0;
const J_ROWS: usize = 1;
const J_ROWS_0: usize = 2;
const J_ROWS_1: usize = 3;
const J_ROWS_2: usize = 4;
const J_UNRESOLVED: usize = 5;
const J_DRAWS: usize = 6;
const J_NO_ROW: usize = 7;
const J_OUTSIDE: usize = 8;
const J_UNEXECUTED: usize = 9;
// The row marker's cells. They stay zero while `fam2_rows` is off.
const J_MARKED: usize = 10;
const J_BY_MARKER: usize = 11;
const J_MARKS_DROPPED: usize = 12;
const J_BLOCKS_FULL: usize = 13;
const J_DRAWS_BY_ROW: usize = 14;
const J_FIELDS: usize = 15;
static JOIN: [AtomicU64; J_FIELDS] = [const { AtomicU64::new(0) }; J_FIELDS];

/// Add to a cell of one window. A cell that holds an older window restarts.
/// A late add from an older window is dropped.
fn bump_in(cells: &[AtomicU64; J_FIELDS], field: usize, epoch: u64, n: u64) {
    if n == 0 || epoch == 0 {
        return;
    }
    let _ = cells[field].fetch_update(Relaxed, Relaxed, |word| {
        let (held, sum) = (word >> 32, word & 0xffff_ffff);
        if held > epoch {
            None
        } else if held < epoch {
            Some((epoch << 32) | n.min(u64::from(u32::MAX)))
        } else {
            Some((epoch << 32) | (sum + n).min(u64::from(u32::MAX)))
        }
    });
}

fn read_in(cells: &[AtomicU64; J_FIELDS], field: usize, epoch: u64) -> u64 {
    let word = cells[field].load(Relaxed);
    if word >> 32 == epoch { word & 0xffff_ffff } else { 0 }
}

// ---------------------------------------------------------------------------
// The join of one span's rows to the old core's decoded draws.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Join {
    pub(super) rows_0: u64,
    pub(super) rows_1: u64,
    pub(super) rows_2: u64,
    pub(super) unresolved: u64,
    pub(super) draws_no_row: u64,
    // Set only by the row marker: rows that had a mark, and rows it resolved.
    pub(super) marked: u64,
    pub(super) by_marker: u64,
}

/// A row issues at most two draws. The hooks see the span, not each row, so a
/// row count is proved only where the totals force it: no draws, or two for
/// every row. Anything between is unresolved, never guessed. Draws beyond two
/// a row have no row to belong to.
pub(super) fn join_counts(rows: u64, draws: u64) -> Join {
    if rows == 0 {
        return Join { draws_no_row: draws, ..Join::default() };
    }
    let capacity = rows.saturating_mul(2);
    if draws == 0 {
        Join { rows_0: rows, ..Join::default() }
    } else if draws == capacity {
        Join { rows_2: rows, ..Join::default() }
    } else {
        Join { unresolved: rows, draws_no_row: draws.saturating_sub(capacity), ..Join::default() }
    }
}

const OPEN_STATE: u8 = 0;
const SEALED_STATE: u8 = 1;
const REJECTED_STATE: u8 = 2;

/// One consumer call that wrote command bytes. The record keeps what the
/// entry saw: consumer, slot, owner, list begin and end, and the row count.
/// The command bytes are on the closed span that carries this record.
#[allow(dead_code)]
pub(super) struct Span {
    epoch: u64,
    consumer: u8,
    slot: i32,
    owner: u64,
    begin: u64,
    end: u64,
    rows: u64,
    outcome: AtomicU8,
    seen: AtomicBool,
    // Invocation tag in the high word, draws in that invocation below it.
    tally: AtomicU64,
    // The best earlier invocation, so a replay is not counted twice.
    best: AtomicU32,
    // The row marker's block, only while `fam2_rows` is on.
    lease: Option<rows::Lease>,
}

impl Span {
    fn new(epoch: u64, consumer: u8, slot: i32, owner: u64, begin: u64, end: u64, rows: u64) -> Self {
        Self {
            epoch, consumer, slot, owner, begin, end, rows,
            outcome: AtomicU8::new(OPEN_STATE),
            seen: AtomicBool::new(false),
            tally: AtomicU64::new(0),
            best: AtomicU32::new(0),
            lease: None,
        }
    }

    fn with_lease(mut self, lease: rows::Lease) -> Self {
        self.lease = Some(lease);
        self
    }

    fn touch(&self, number: u64, add: u32) {
        let tag = number & 0xffff_ffff;
        self.seen.store(true, Relaxed);
        if let Ok(prior) = self.tally.fetch_update(Relaxed, Relaxed, |word| {
            Some(if word >> 32 == tag {
                (word & !0xffff_ffff) | (word as u32).saturating_add(add) as u64
            } else {
                (tag << 32) | u64::from(add)
            })
        }) && prior >> 32 != tag
        {
            self.best.fetch_max(prior as u32, Relaxed);
        }
    }

    /// The span's bytes were reached by an execution of its buffer.
    pub(super) fn seen(&self, number: u64) {
        self.touch(number, 0);
    }

    /// A decoded draw fell inside the span's bytes.
    pub(super) fn draw(&self, number: u64) {
        self.touch(number, 1);
    }

    fn draws(&self) -> u64 {
        u64::from(self.best.load(Relaxed).max(self.tally.load(Relaxed) as u32))
    }

    fn sealed(&self) {
        self.outcome.store(SEALED_STATE, Relaxed);
    }

    pub(super) fn rejected(&self) {
        self.outcome.store(REJECTED_STATE, Relaxed);
    }
}

fn fold_in(cells: &[AtomicU64; J_FIELDS], epoch: u64, rows: u64, draws: u64) {
    // +ad8f11 is a family 1 draw. This span has no family 2 row marker on
    // this base. The B8 join supplies measured rows after accepted execution.
    fold_span(cells, epoch, rows, draws, None);
}

fn fold_span(cells: &[AtomicU64; J_FIELDS], epoch: u64, rows: u64, draws: u64, marked: Option<Join>) {
    let (join, draws_by_row) = match marked {
        Some(join) if join.rows_0 + join.rows_1 + join.rows_2 + join.unresolved == rows
            && join.rows_1 + 2 * join.rows_2 + join.draws_no_row == draws => {
            (join, join.rows_1 + 2 * join.rows_2)
        }
        Some(_) => (Join { unresolved: rows, draws_no_row: draws, ..Join::default() }, 0),
        None => (join_counts(rows, draws), 0),
    };
    bump_in(cells, J_SPANS, epoch, 1);
    bump_in(cells, J_ROWS, epoch, rows);
    bump_in(cells, J_ROWS_0, epoch, join.rows_0);
    bump_in(cells, J_ROWS_1, epoch, join.rows_1);
    bump_in(cells, J_ROWS_2, epoch, join.rows_2);
    bump_in(cells, J_UNRESOLVED, epoch, join.unresolved);
    bump_in(cells, J_DRAWS, epoch, draws);
    bump_in(cells, J_NO_ROW, epoch, join.draws_no_row);
    bump_in(cells, J_MARKED, epoch, join.marked);
    bump_in(cells, J_BY_MARKER, epoch, join.by_marker);
    bump_in(cells, J_DRAWS_BY_ROW, epoch, draws_by_row);
}

impl Drop for Span {
    fn drop(&mut self) {
        let _cost = TickPair::start(Group::Fam2Join);
        bump_in(&JOIN, J_MARKS_DROPPED, self.epoch, rows::dropped(self));
        match self.outcome.load(Relaxed) {
            SEALED_STATE if self.seen.load(Relaxed) => {
                let draws = self.draws();
                match rows::marked_join(self, draws) {
                    Some(join) => fold_span(&JOIN, self.epoch, self.rows, draws, Some(join)),
                    None => fold_in(&JOIN, self.epoch, self.rows, draws),
                }
            }
            SEALED_STATE => bump_in(&JOIN, J_UNEXECUTED, self.epoch, self.rows),
            // Never sealed: no accepted command bytes held this span.
            _ => bump_in(&JOIN, J_OUTSIDE, self.epoch, self.rows),
        }
    }
}

// ---------------------------------------------------------------------------
// Entry and exit.

const OPEN_SLOTS: usize = 1024;
const MAX_ROWS: u64 = 1 << 20;
static OPEN: OnceLock<Box<[Mailbox<Open>]>> = OnceLock::new();
static OPEN_COUNT: AtomicU32 = AtomicU32::new(0);

struct OpenGuard;

impl OpenGuard {
    fn new() -> Self {
        OPEN_COUNT.fetch_add(1, Relaxed);
        Self
    }
}

impl Drop for OpenGuard {
    fn drop(&mut self) {
        OPEN_COUNT.fetch_sub(1, Relaxed);
    }
}

struct Open {
    producer: u64,
    consumer: u8,
    rsp: u64,
    ctx: u64,
    slot: i32,
    owner: u64,
    begin: u64,
    end: u64,
    rows: u64,
    cursor: Cursor,
    mapping: u64,
    reset: u64,
    epoch: u64,
    // The row marker's block and the window gate it was claimed under.
    lease: Option<rows::Lease>,
    rows_gate: u32,
    _guard: OpenGuard,
}

pub(super) fn install() {
    OPEN.get_or_init(|| (0..OPEN_SLOTS).map(|_| Mailbox::new()).collect());
}

fn open_slots(table: &[Mailbox<Open>], producer: u64) -> impl Iterator<Item = &Mailbox<Open>> {
    let start = bucket(producer, OPEN_SLOTS);
    (0..PROBES).map(move |i| &table[(start + i) & (OPEN_SLOTS - 1)])
}

/// A fiber ended or moved. Its open spans cannot close.
pub(super) fn cancel(producer: u64) {
    if OPEN_COUNT.load(Relaxed) == 0 {
        return;
    }
    let Some(table) = OPEN.get() else { return };
    for slot in open_slots(table, producer) {
        if slot.take_if(|open| open.producer == producer).is_some() {
            refuse(Refuse::Generation);
        }
    }
}

fn read<const N: usize>(address: u64, mapping: u64) -> Option<[u8; N]> {
    let mut data = [0; N];
    copy_checked_walk(address, &mut data, mapping).ok()?;
    Some(data)
}

fn read_cursor(ctx: u64, mapping: u64) -> Option<Cursor> {
    let encoder = u64::from_le_bytes(read(ctx, mapping)?);
    let object = u64::from_le_bytes(read(encoder, mapping)?);
    let words = read::<32>(object, mapping)?;
    Cursor::checked(
        encoder,
        object,
        std::array::from_fn(|i| u64::from_le_bytes(words[i * 8..i * 8 + 8].try_into().unwrap())),
    )
}

/// The begin and end qwords are at owner + 40 * slot + 0x178.
fn list_address(owner: u64, slot: i32) -> Option<u64> {
    owner.checked_add_signed(40 * i64::from(slot) + 0x178)
}

/// Rows in the list. Rows are 32 bytes. None when the pair cannot be a list.
fn list_rows(begin: u64, end: u64) -> Option<u64> {
    let bytes = end.checked_sub(begin)?;
    (bytes % 32 == 0 && bytes / 32 <= MAX_ROWS).then_some(bytes / 32)
}

fn list_words(words: [u8; 16]) -> (u64, u64) {
    (u64::from_le_bytes(words[..8].try_into().unwrap()), u64::from_le_bytes(words[8..].try_into().unwrap()))
}

enum Entry {
    Empty,
    Refused(Refuse),
    Open { rows: u64, cursor: Cursor },
}

/// Decide from the list words. An empty list returns before `cursor` is
/// called, so it reads nothing more.
fn decide(list: Option<[u8; 16]>, cursor: impl FnOnce() -> Option<Cursor>) -> Entry {
    let Some(words) = list else { return Entry::Refused(Refuse::Bounds) };
    let (begin, end) = list_words(words);
    match list_rows(begin, end) {
        None => Entry::Refused(Refuse::Bounds),
        Some(0) => Entry::Empty,
        Some(rows) => cursor().map_or(Entry::Refused(Refuse::Bounds), |cursor| Entry::Open { rows, cursor }),
    }
}

/// At +0xab57d0 and +0xab5d30. rcx is the signed slot, rsi the list owner and
/// rdx the context. `consumer` is 0 for the first entry and 1 for the second.
pub(crate) extern "sysv64" fn entry_hook(regs: *const u64, consumer: u32) {
    let _cost = TickPair::start(Group::Fam2Entry);
    let Some(table) = OPEN.get() else { return };
    let Some(epoch) = report::scored_epoch() else { return };
    count(ENTERED, 1);
    let consumer = (consumer & 1) as u8;
    let slot = saved(regs, 1) as u32 as i32;
    let (owner, ctx) = (saved(regs, 6), saved(regs, 2));
    let Some(rsp) = saved(regs, 4).checked_add(super::SAVED_RSP_BIAS) else { return };
    let mapping = MAP_GEN.load(Acquire);
    let reset = OPEN_RESET.load(Acquire);
    let list = list_address(owner, slot).and_then(|at| read::<16>(at, mapping));
    let (rows, cursor) = match decide(list, || read_cursor(ctx, mapping)) {
        Entry::Empty => {
            count(EMPTY, 1);
            return;
        }
        Entry::Refused(reason) => {
            refuse(reason);
            return;
        }
        Entry::Open { rows, cursor } => (rows, cursor),
    };
    let Some(producer) = producer() else {
        refuse(Refuse::Bounds);
        return;
    };
    // A deeper entry while another is open is nested. An open span at the
    // same depth or deeper never got its exit, so it is replaced.
    let mut nested = false;
    for slot in open_slots(table, producer) {
        if slot.take_if(|open| open.producer == producer && open.rsp <= rsp).is_some() {
            refuse(Refuse::MissingExit);
        } else if slot.update(|open| open.producer == producer && rsp < open.rsp) {
            nested = true;
            break;
        }
    }
    if nested {
        refuse(Refuse::Nested);
        return;
    }
    count(OPENED, 1);
    count(ROWS, rows);
    let (begin, end) = list.map_or((0, 0), list_words);
    // The row marker is off unless its arm control is on for this window.
    let rows_gate = rows::gate_for(epoch, consumer);
    let lease = if rows_gate == 0 {
        None
    } else {
        let lease = rows::claim(cursor.up);
        if lease.is_none() {
            bump_in(&JOIN, J_BLOCKS_FULL, epoch, 1);
        }
        lease
    };
    let handle = lease.as_ref().map(rows::Lease::handle);
    let track = (rows_gate != 0).then(|| rows::Track {
        producer, rsp, up: cursor.object.wrapping_add(16), mapping, gate: rows_gate, consumer,
    });
    let mut open = Open {
        producer, consumer, rsp, ctx, slot, owner, begin, end, rows, cursor, mapping, reset, epoch, lease, rows_gate,
        _guard: OpenGuard::new(),
    };
    for slot in open_slots(table, producer) {
        match slot.put(open) {
            Ok(()) => {
                if let Some(track) = &track {
                    rows::track(handle, track);
                }
                return;
            }
            Err(returned) => open = returned,
        }
    }
    refuse(Refuse::Full);
}

/// At +0xab5d0c and +0xab605e. The saved entry context gives the object and
/// generation again. Nothing is read when no span is open.
pub(crate) extern "sysv64" fn exit_hook(regs: *const u64, consumer: u32) {
    let _cost = TickPair::start(Group::Fam2Exit);
    let (Some(table), Some(book)) = (OPEN.get(), BOOK.get()) else { return };
    let Some(producer) = producer() else { return };
    let consumer = (consumer & 1) as u8;
    // Both prologues push rbp and set it to rsp. Both exit sites precede the pops.
    let Some(rsp) = saved(regs, 5).checked_add(8) else { return };
    let Some(mut open) = open_slots(table, producer)
        .find_map(|slot| slot.take_if(|open| open.producer == producer && open.consumer == consumer && open.rsp == rsp))
    else {
        return;
    };
    rows::untrack(producer, rsp);
    // The marks count only if the control stayed on for the whole span.
    let lease = if open.rows_gate != 0 && open.rows_gate == rows::gate_now() { open.lease.take() } else { None };
    if open.reset != OPEN_RESET.load(Acquire) || open.mapping != MAP_GEN.load(Acquire) {
        refuse(Refuse::Generation);
        return;
    }
    let Some(end) = read_cursor(open.ctx, open.mapping) else {
        refuse(Refuse::Bounds);
        return;
    };
    let Ok(bytes) = open.cursor.span_to(end) else {
        refuse(Refuse::Generation);
        return;
    };
    count(CLOSED, 1);
    let epoch = open.epoch;
    let span = Span::new(epoch, open.consumer, open.slot, open.owner, open.begin, open.end, open.rows);
    let span = match lease {
        Some(lease) => span.with_lease(lease),
        None => span,
    };
    if bytes.is_empty() {
        // Rows that wrote no command bytes issued no draws.
        span.sealed();
        span.seen.store(true, Relaxed);
        return;
    }
    // Keep room in the shared closed table for the first family.
    if CLOSED_PENDING.load(Relaxed) >= (CLOSED_CAP / 2) as u64 {
        span.rejected();
        refuse(Refuse::Full);
        return;
    }
    let mut closed = Closed {
        attempt: None,
        construction: None,
        id: WalkId { epoch, producer, activation: serial() },
        bytes,
        predicted: None,
        reader_capture: false, reader_lifetime: None,
        sample: None,
        issues: Vec::new(),
        oldcore_issues: None,
        issues_full: false,
        members: open.rows,
        edited: false,
        data: DataRanges::default(),
        writer_start: 0,
        mapping: open.mapping,
        reset: open.reset,
        fam2: Some(Arc::new(span)),
    };
    let first = book.closed_next.fetch_add(1, Relaxed) as usize;
    for step in 0..PROBES {
        match book.put_closed((first + step) & (CLOSED_CAP - 1), closed) {
            Ok(()) => return,
            Err(value) => closed = value,
        }
    }
    if let Some(span) = &closed.fam2 {
        span.rejected();
    }
    refuse(Refuse::Full);
}

// ---------------------------------------------------------------------------
// Sealing and decoding.

/// Spans sorted by accepted buffer and start. A span of this family conflicts
/// with every span in its chain of overlaps. The first family's spans are
/// never removed for it.
fn conflicts(view: &[(u32, Range<u64>, bool)]) -> Vec<bool> {
    let mut out = vec![false; view.len()];
    let mut start = 0;
    while start < view.len() {
        let mut top = view[start].1.end;
        let mut end = start + 1;
        while let Some(next) = view.get(end).filter(|next| next.0 == view[start].0 && next.1.start < top) {
            top = top.max(next.1.end);
            end += 1;
        }
        if end > start + 1 {
            for k in start..end {
                out[k] = view[k].2;
            }
        }
        start = end;
    }
    out
}

/// Join this family's sealed spans to the first family's list. The first
/// family's spans were already settled and keep their order.
pub(super) fn merge(spans: &mut Vec<Sealed>, extra: Vec<Sealed>) {
    if extra.is_empty() {
        return;
    }
    spans.extend(extra);
    spans.sort_unstable_by_key(|span| (span.accepted_ordinal, span.walk.bytes.start));
    let view: Vec<_> = spans
        .iter()
        .map(|span| (span.accepted_ordinal, span.walk.bytes.clone(), span.walk.fam2.is_some()))
        .collect();
    let mut remove = conflicts(&view).into_iter();
    spans.retain(|span| {
        let remove = remove.next().unwrap_or(false);
        if let Some(record) = &span.walk.fam2 {
            if remove {
                record.rejected();
            } else {
                record.sealed();
                count(SEALED, 1);
            }
        }
        !remove
    });
}

/// A decoded draw fell in this family's span. The window total counts it only
/// while its own window is scored.
pub(super) fn note_draw(record: &Span, number: u64, scored: bool, at: u64) {
    record.draw(number);
    rows::note_draw(record, number, at);
    if scored {
        count(DRAWS, 1);
    }
}

// ---------------------------------------------------------------------------
// Report.

struct Totals {
    flips: u64,
    cut: bool,
    cumulative: [u64; FIELDS],
    all_draws: Option<u64>,
    join: [u64; J_FIELDS],
    marker_refused: u64,
}

fn per_flip(total: u64, flips: u64, cut: bool) -> String {
    if cut && flips != 0 { format!("{:.3}", total as f64 / flips as f64) } else { "unavailable".to_owned() }
}

fn share(family: u64, all: u64) -> Option<f64> {
    (all != 0).then(|| family as f64 / all as f64)
}

fn lines(label: &str, t: &Totals) -> String {
    let c = &t.cumulative;
    let refused: u64 = c[REFUSED..].iter().sum();
    let by: Vec<String> = Refuse::ALL.iter().map(|r| format!("{}:{}", r.name(), c[REFUSED + *r as usize])).collect();
    let j = &t.join;
    let rows_proved = j[J_ROWS_0] + j[J_ROWS_1] + j[J_ROWS_2];
    let rows_unresolved = c[ROWS].saturating_sub(rows_proved);
    let draws_by_row = j[J_DRAWS_BY_ROW];
    let complete = c[ROWS] != 0 && t.cut && j[J_SPANS] != 0
        && j[J_SPANS] == c[OPENED]
        && j[J_ROWS] == c[ROWS]
        && j[J_NO_ROW] == 0
        && j[J_OUTSIDE] == 0
        && j[J_UNEXECUTED] == 0
        && j[J_UNRESOLVED] == 0
        && rows_unresolved == 0;
    let join_reason = if c[ROWS] == 0 { "no_rows" } else if complete { "none" } else { "incomplete" };
    let mut out = String::new();
    let _ = writeln!(out,
        "NPASS FAM2 label={label} spans={} empty={} refused={refused} refused_by={} rows={} rows_0={} rows_1={} rows_2={} draws_in_spans={} draws_no_row={} rows_outside={} join_complete={} rows_marked={} rows_resolved_by_marker={} marks_dropped={} mark_blocks_full={} marker_refused={} rows_proved={rows_proved} rows_unresolved={rows_unresolved} draws_by_row={draws_by_row} join_reason={join_reason}",
        c[ENTERED], c[EMPTY], by.join(","), c[ROWS], j[J_ROWS_0], j[J_ROWS_1], j[J_ROWS_2],
        j[J_DRAWS], j[J_NO_ROW], j[J_OUTSIDE], u8::from(complete),
        j[J_MARKED], j[J_BY_MARKER], j[J_MARKS_DROPPED], j[J_BLOCKS_FULL], t.marker_refused);
    let family = per_flip(c[DRAWS], t.flips, t.cut);
    let all = t.all_draws.map_or_else(|| "unavailable".to_owned(), |n| per_flip(n, t.flips, t.cut));
    let ratio = t.all_draws.filter(|_| t.cut).and_then(|all| share(c[DRAWS], all))
        .map_or_else(|| "unavailable".to_owned(), |value| format!("{value:.6}"));
    let _ = writeln!(out,
        "NPASS FAM2 SHARE label={label} fam2_draws_per_flip={family} all_draws_per_flip={all} share={ratio} spans_per_flip={} rows_per_flip={}",
        per_flip(c[ENTERED], t.flips, t.cut), per_flip(c[ROWS], t.flips, t.cut));
    let _ = writeln!(out,
        "NPASS FAM2 DETAIL label={label} opened={} closed={} sealed={} joined_spans={} joined_rows={} rows_unresolved={} rows_unexecuted={} cut={}",
        c[OPENED], c[CLOSED], c[SEALED], j[J_SPANS], j[J_ROWS], j[J_UNRESOLVED], j[J_UNEXECUTED], u8::from(t.cut));
    out
}

/// `delta` gives the change of one counter field over the scored flips, or
/// None without both cuts. The two install refusals are absolute counts.
pub(in crate::gpu::native_pass) fn render(
    out: &mut String, label: &str, epoch: u64, flips: u64, delta: impl Fn(usize) -> Option<u64>,
    all_draws: Option<u64>,
) {
    let cut = delta(ENTERED).is_some();
    let cumulative = std::array::from_fn(|i| {
        if i == REFUSED + Refuse::Fingerprint as usize || i == REFUSED + Refuse::Patch as usize {
            load(i)
        } else {
            delta(i).unwrap_or(0)
        }
    });
    let join = std::array::from_fn(|i| read_in(&JOIN, i, epoch));
    out.push_str(&lines(label, &Totals {
        flips, cut, cumulative, all_draws: all_draws.filter(|_| cut), join, marker_refused: rows::refused(),
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cursor() -> Cursor {
        Cursor::checked(1, 2, [0x1000, 0x2000, 0x1800, 0x1900]).unwrap()
    }

    fn words(begin: u64, end: u64) -> Option<[u8; 16]> {
        let mut out = [0; 16];
        out[..8].copy_from_slice(&begin.to_le_bytes());
        out[8..].copy_from_slice(&end.to_le_bytes());
        Some(out)
    }

    #[test]
    fn rows_with_zero_and_two_draws_are_proved_and_one_draw_is_not_guessed() {
        assert_eq!(join_counts(3, 0), Join { rows_0: 3, ..Join::default() });
        assert_eq!(join_counts(3, 6), Join { rows_2: 3, ..Join::default() });
        // One draw each cannot be told from a mix of none and two.
        assert_eq!(join_counts(3, 3), Join { unresolved: 3, ..Join::default() });
        assert_eq!(join_counts(3, 5), Join { unresolved: 3, ..Join::default() });
    }

    #[test]
    fn draws_without_a_row_are_counted_in_both_directions() {
        assert_eq!(join_counts(0, 2), Join { draws_no_row: 2, ..Join::default() });
        assert_eq!(join_counts(2, 7), Join { unresolved: 2, draws_no_row: 3, ..Join::default() });
        assert_eq!(join_counts(0, 0), Join::default());
    }

    #[test]
    fn one_span_counts_each_invocation_once_and_keeps_the_best() {
        let span = Span::new(0, 0, 1, 0x100, 0x200, 0x240, 2);
        assert!(!span.seen.load(Relaxed));
        span.seen(7);
        assert!(span.seen.load(Relaxed));
        for _ in 0..3 {
            span.draw(7);
        }
        assert_eq!(span.draws(), 3);
        span.draw(8);
        assert_eq!(span.draws(), 3);
        for _ in 0..4 {
            span.draw(8);
        }
        assert_eq!(span.draws(), 5);
        span.draw(7);
        assert_eq!(span.draws(), 5);
    }

    #[test]
    fn fold_follows_its_window_and_drops_late_adds() {
        let cells: [AtomicU64; J_FIELDS] = std::array::from_fn(|_| AtomicU64::new(0));
        fold_in(&cells, 4, 2, 4);
        fold_in(&cells, 4, 3, 0);
        assert_eq!(read_in(&cells, J_SPANS, 4), 2);
        assert_eq!(read_in(&cells, J_ROWS, 4), 5);
        assert_eq!(read_in(&cells, J_ROWS_2, 4), 2);
        assert_eq!(read_in(&cells, J_ROWS_0, 4), 3);
        assert_eq!(read_in(&cells, J_DRAWS, 4), 4);
        assert_eq!(read_in(&cells, J_ROWS, 3), 0);
        fold_in(&cells, 3, 9, 9);
        assert_eq!(read_in(&cells, J_ROWS, 4), 5);
        fold_in(&cells, 5, 1, 0);
        assert_eq!(read_in(&cells, J_ROWS, 4), 0);
        assert_eq!(read_in(&cells, J_ROWS, 5), 1);
    }

    #[test]
    fn an_empty_list_reads_nothing_more() {
        let read = std::cell::Cell::new(0);
        let probe = || {
            read.set(read.get() + 1);
            Some(cursor())
        };
        assert!(matches!(decide(words(0x5000, 0x5000), probe), Entry::Empty));
        assert!(matches!(decide(words(0, 0), probe), Entry::Empty));
        assert_eq!(read.get(), 0);
        assert!(matches!(decide(words(0x5000, 0x5040), probe), Entry::Open { rows: 2, .. }));
        assert_eq!(read.get(), 1);
    }

    #[test]
    fn a_list_that_cannot_be_a_list_is_refused_by_bounds() {
        let never = || -> Option<Cursor> { panic!("read") };
        for (begin, end) in [(0x5020, 0x5000), (0x5000, 0x5010), (0x5000, 0x5000 + 32 * (MAX_ROWS + 1))] {
            assert!(matches!(decide(words(begin, end), never), Entry::Refused(Refuse::Bounds)));
        }
        assert!(matches!(decide(None, never), Entry::Refused(Refuse::Bounds)));
        assert!(matches!(decide(words(0x5000, 0x5020), || None), Entry::Refused(Refuse::Bounds)));
        assert_eq!(list_rows(0x5000, 0x5000 + 32 * MAX_ROWS), Some(MAX_ROWS));
    }

    #[test]
    fn the_list_sits_at_forty_bytes_a_slot_past_0x178() {
        assert_eq!(list_address(0x1000, 0), Some(0x1178));
        assert_eq!(list_address(0x1000, 3), Some(0x1000 + 120 + 0x178));
        assert_eq!(list_address(0x1000, -2), Some(0x1000 + 0x178 - 80));
        assert_eq!(list_address(u64::MAX, 1), None);
    }

    #[test]
    fn a_missing_fingerprint_refuses_its_consumer_and_counts_the_site() {
        let good = |rva: u64, _len: usize| SITES.iter().find(|s| s.rva == rva).map(|s| s.hash);
        assert_eq!(judge(good), ([true, true], 0));
        let bad_exit = |rva: u64, len: usize| if rva == 0xab5d0c { Some(1) } else { good(rva, len) };
        assert_eq!(judge(bad_exit), ([false, true], 1));
        assert_eq!(judge(|_, _| None), ([false, false], 4));
    }

    #[test]
    fn only_this_familys_spans_leave_a_shared_overlap() {
        // Buffer 0: a first-family span, a second-family span inside it, a
        // lone second-family span, then two second-family spans that touch.
        let view = vec![
            (0, 0..100, false),
            (0, 40..60, true),
            (0, 200..220, true),
            (0, 220..240, true),
            (1, 0..10, false),
            (1, 5..15, false),
        ];
        assert_eq!(conflicts(&view), vec![false, true, false, false, false, false]);
    }

    #[test]
    fn the_share_is_the_family_draws_over_all_decoded_draws() {
        let mut cumulative = [0; FIELDS];
        cumulative[ENTERED] = 160;
        cumulative[EMPTY] = 40;
        cumulative[ROWS] = 800;
        cumulative[DRAWS] = 100;
        cumulative[REFUSED + Refuse::Nested as usize] = 3;
        cumulative[REFUSED + Refuse::Fingerprint as usize] = 1;
        let mut join = [0; J_FIELDS];
        join[J_SPANS] = 2;
        join[J_ROWS_0] = 4;
        join[J_ROWS_2] = 6;
        join[J_DRAWS] = 12;
        let text = lines("L", &Totals { flips: 8, cut: true, cumulative, all_draws: Some(800), join, marker_refused: 0 });
        let rows: Vec<_> = text.lines().collect();
        assert_eq!(rows[0], "NPASS FAM2 label=L spans=160 empty=40 refused=4 refused_by=fingerprint:1,bounds:0,generation:0,nested:3,missing_exit:0,full:0,patch:0 rows=800 rows_0=4 rows_1=0 rows_2=6 draws_in_spans=12 draws_no_row=0 rows_outside=0 join_complete=0 rows_marked=0 rows_resolved_by_marker=0 marks_dropped=0 mark_blocks_full=0 marker_refused=0 rows_proved=10 rows_unresolved=790 draws_by_row=0 join_reason=incomplete");
        assert_eq!(rows[1], "NPASS FAM2 SHARE label=L fam2_draws_per_flip=12.500 all_draws_per_flip=100.000 share=0.125000 spans_per_flip=20.000 rows_per_flip=100.000");
        assert_eq!(share(0, 0), None);
        assert_eq!(share(1, 4), Some(0.25));
        let none = lines("L", &Totals {
            flips: 8, cut: false, cumulative: [0; FIELDS], all_draws: None, join: [0; J_FIELDS], marker_refused: 0,
        });
        assert!(none.contains("fam2_draws_per_flip=unavailable all_draws_per_flip=unavailable share=unavailable "));
        let main = none.lines().next().unwrap();
        assert!(main.contains(" rows=0 "));
        assert!(main.contains(" join_complete=0 "));
        assert!(main.ends_with(" join_reason=no_rows"));
    }

    #[test]
    fn marker_keys_are_appended_after_join_complete() {
        let mut cumulative = [0; FIELDS];
        cumulative[OPENED] = 2;
        cumulative[ROWS] = 5;
        let mut join = [0; J_FIELDS];
        join[J_SPANS] = 2;
        join[J_ROWS] = 5;
        join[J_ROWS_0] = 3;
        join[J_ROWS_1] = 2;
        join[J_DRAWS] = 2;
        join[J_MARKED] = 3;
        join[J_BY_MARKER] = 5;
        join[J_MARKS_DROPPED] = 1;
        join[J_BLOCKS_FULL] = 4;
        let text = lines("L", &Totals { flips: 8, cut: true, cumulative, all_draws: Some(9), join, marker_refused: 2 });
        let first = text.lines().next().unwrap();
        assert!(first.ends_with(
            "join_complete=1 rows_marked=3 rows_resolved_by_marker=5 marks_dropped=1 mark_blocks_full=4 marker_refused=2 rows_proved=5 rows_unresolved=0 draws_by_row=0 join_reason=none"
        ));
        // The marker resolved every row, so only its own cells moved.
        assert!(first.contains("rows_0=3 rows_1=2 rows_2=0 draws_in_spans=2"));
    }

    #[test]
    fn a_marked_span_folds_its_rows_into_the_window_cells() {
        let cells: [AtomicU64; J_FIELDS] = std::array::from_fn(|_| AtomicU64::new(0));
        let join = rows::join_rows(0, 4, [(0, 1), (0, 0)].into_iter(), 0).unwrap();
        fold_span(&cells, 6, 4, 1, Some(join));
        assert_eq!(read_in(&cells, J_SPANS, 6), 1);
        assert_eq!(read_in(&cells, J_ROWS, 6), 4);
        assert_eq!(read_in(&cells, J_ROWS_0, 6), 3);
        assert_eq!(read_in(&cells, J_ROWS_1, 6), 1);
        assert_eq!(read_in(&cells, J_UNRESOLVED, 6), 0);
        assert_eq!(read_in(&cells, J_MARKED, 6), 2);
        assert_eq!(read_in(&cells, J_BY_MARKER, 6), 4);
        // Without marks the same span stays unresolved.
        fold_in(&cells, 7, 4, 1);
        assert_eq!(read_in(&cells, J_UNRESOLVED, 7), 4);
        assert_eq!(read_in(&cells, J_BY_MARKER, 7), 0);
    }

    #[test]
    fn single_draw_rows_require_accepted_row_evidence() {
        let cells = std::array::from_fn(|_| AtomicU64::new(0));
        // One verified packet in each row of the same accepted span.
        let packets_by_row = [[20], [120], [184]];
        let mut marked = Join::default();
        for [_packet] in packets_by_row {
            marked.rows_1 += 1;
        }
        fold_in(&cells, 5, 3, 3);
        let mut cumulative = [0; FIELDS];
        cumulative[OPENED] = 1;
        cumulative[ROWS] = 3;
        let render = |epoch| lines("L", &Totals {
            flips: 8, cut: true, cumulative, all_draws: Some(3),
            join: std::array::from_fn(|i| read_in(&cells, i, epoch)), marker_refused: 0,
        });
        assert_eq!(read_in(&cells, J_ROWS_1, 5), 0);
        assert!(render(5).contains("rows_proved=0 rows_unresolved=3 draws_by_row=0"));
        fold_span(&cells, 6, 3, 3, Some(marked));
        assert!(render(6).contains("rows_proved=3 rows_unresolved=0 draws_by_row=3"));
        // Six decoded draws could force a totals-only result. A conflicting
        // marker result is a gap even on that otherwise conclusive total.
        fold_span(&cells, 7, 3, 6, Some(marked));
        assert!(render(7).contains("rows_proved=0 rows_unresolved=3 draws_by_row=0"));
    }

    #[test]
    fn the_join_is_incomplete_while_any_row_or_draw_is_unmatched() {
        let mut join = [0; J_FIELDS];
        join[J_SPANS] = 1;
        join[J_ROWS] = 2;
        join[J_ROWS_0] = 2;
        let mut cumulative = [0; FIELDS];
        cumulative[OPENED] = 1;
        cumulative[ROWS] = 2;
        let base = |join: [u64; J_FIELDS]| Totals {
            flips: 8, cut: true, cumulative, all_draws: Some(1), join, marker_refused: 0,
        };
        assert!(lines("L", &base(join)).contains("join_complete=1"));
        let mut pending = base(join);
        pending.cumulative[OPENED] += 1;
        pending.cumulative[ROWS] += 2;
        assert!(lines("L", &pending).contains("join_complete=0"));
        for field in [J_NO_ROW, J_OUTSIDE, J_UNEXECUTED, J_UNRESOLVED] {
            let mut broken = join;
            broken[field] = 1;
            assert!(lines("L", &base(broken)).contains("join_complete=0"));
        }
    }
}
