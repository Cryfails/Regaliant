//! Checked upper walk capture. The old CP still owns every packet.

use std::cell::{Cell, RefCell, UnsafeCell};
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering::*, fence};

use super::cost::{self, ExitMeter, ExitPhase, Group, ReadMeter, TickPair};
use super::game::{
    AttachmentInputs, BlendRun, GameField, GameMemory, GameScope, IndexCache, InstanceBinding, TraceId, WalkInputs, count_candidates,
    read_attachments, read_blend_runs, read_index_cache, read_live_walk, visible_at_entry,
};
use super::members::{Sample, Stage};
use super::predict::{GameMaps, PredictedMember, PredictedWalk, predict_with_projection};
use super::readers::{Projection, WalkVersions};
use super::{handover, report};
use crate::mem::{MAP_GEN, copy_checked_walk, copy_checked_walk_measured};

pub(super) mod fam2;
pub(in crate::gpu::native_pass) mod writer;

pub(crate) const ADMISSION: u32 = 1;
const LIFETIMES: u32 = 2;
pub(crate) const WITNESSES: u32 = 4;
const HANDOVER: u32 = 8;
pub(crate) const ORDER_WALKS: u32 = 16;
pub(crate) const PACKET_WALKS: u32 = 32;
pub(crate) const OLDCORE_WALKS: u32 = 64;
const ONE_WALK: u32 = 128;
/// The clip stamp is armed: the title's patch writers read this bit in the word `patch_mode_stamp` loads, so a stamp
/// that is off costs them no further load. Not a walk counter bit (this word is not the E1 draw_sites word).
pub(crate) const STAMP_BIT: u32 = 1 << 31;
pub(crate) const ACTIVE_WALKS: u32 = !(ONE_WALK - 1) & !STAMP_BIT;
const PROBES: usize = 16;
const MAX_SUBMIT_ENTRIES: u32 = 64;
const OPEN_CAP: usize = 4096;
const CLOSED_CAP: usize = 4096;
const SECTION_CAP: usize = 65536;
// 1-1 produced about 66,000 writer receipts per flip before any
// settled checks. Keep several flips while the GPU batch can be in flight.
const WRITER_CAP: usize = 1 << 18;
const MAP_CAP: usize = 4096;
const FRAME_BYTES: u64 = 0xc8;
const SAVED_RSP_BIAS: u64 = 0x80 + 11 * 8;

pub(crate) static GATE: AtomicU32 = AtomicU32::new(0);
static SERIAL: AtomicU64 = AtomicU64::new(1);
static CLOSED_PENDING: AtomicU64 = AtomicU64::new(0);
static OPEN_RESET: AtomicU64 = AtomicU64::new(1);
static BOOK: OnceLock<Book> = OnceLock::new();

pub(crate) fn gate_address() -> u64 {
    GATE.as_ptr() as u64
}

#[inline(always)]
pub(crate) fn lifetimes_active() -> bool {
    GATE.load(Relaxed) & LIFETIMES != 0
}

/// Tests: turns the lifetimes bit on or off for a run and returns whether it was on (the bit is process-wide and
/// nothing else clears it, so a test of the lifetimes-off paths puts it back after).
#[cfg(test)]
pub(crate) fn test_set_lifetimes(on: bool) -> bool {
    let before = if on { GATE.fetch_or(LIFETIMES, AcqRel) } else { GATE.fetch_and(!LIFETIMES, AcqRel) };
    before & LIFETIMES != 0
}

#[inline(always)]
pub(crate) fn witnesses_active() -> bool {
    witnesses_enabled(GATE.load(Relaxed))
}

#[inline(always)]
pub(super) fn witnesses_enabled(gate: u32) -> bool {
    let required = ADMISSION | WITNESSES;
    gate & (required | OLDCORE_WALKS) == required
}

pub(in crate::gpu) fn set_sample_rate(rate: u64) {
    let _ = GATE.fetch_update(AcqRel, Relaxed, |gate| {
        (gate & LIFETIMES != 0).then_some(if gate & HANDOVER != 0 || rate == 0 {
            gate & !WITNESSES
        } else {
            gate | WITNESSES
        })
    });
}

pub(crate) fn new_fiber_lifetime() -> u64 {
    if !lifetimes_active() { return 0; }
    let _cost = TickPair::start(Group::Lifecycle);
    serial()
}

pub(super) fn serial() -> u64 {
    SERIAL.fetch_add(1, Relaxed)
}

pub(super) fn install() {
    BOOK.get_or_init(Book::new);
    fam2::install();
    handover::install();
    GATE.fetch_or(LIFETIMES, Release);
    set_sample_rate(crate::gpu::tune::native_pass_sample());
}

pub(super) fn available() -> bool { BOOK.get().is_some() }

pub(super) fn admission(level: u64) {
    let before = GATE.load(Acquire) & (ADMISSION | HANDOVER);
    let after = match level {
        1 => ADMISSION,
        3 => ADMISSION | HANDOVER,
        _ => 0,
    };
    if before == after {
        return;
    }
    if level != 1 { super::packet::stop(); }
    if before != 0 {
        GATE.fetch_and(!(ADMISSION | HANDOVER | WITNESSES), AcqRel);
        handover::set_capture(false);
        // A capture cannot cross a gap in writer or construction history.
        reset();
    }
    if after != 0 {
        handover::set_capture(level == 3);
        let witnesses = if level == 1 && crate::gpu::tune::native_pass_sample() != 0 {
            WITNESSES
        } else {
            0
        };
        let _ = GATE.fetch_update(AcqRel, Relaxed, |gate| {
            Some((gate & !WITNESSES) | after | witnesses)
        });
    }
}

#[inline]
pub(crate) fn handover_active() -> bool {
    GATE.load(Relaxed) & HANDOVER != 0
}

pub(super) fn capture_generation() -> u64 {
    OPEN_RESET.load(Acquire)
}

pub(super) fn reset() {
    OPEN_RESET.fetch_add(1, AcqRel);
    // The title reclaims old mailboxes. The control thread does not claim them.
}

fn admit(handover: bool) -> bool {
    let current = GATE.load(Acquire);
    current & ADMISSION != 0
        && (current & HANDOVER != 0) == handover
        && (current & !STAMP_BIT) / ONE_WALK < OPEN_CAP as u32
        && GATE
            .compare_exchange(current, current + ONE_WALK, AcqRel, Relaxed)
            .is_ok()
}

// The material-bind diversion is needed only while a sampled activation
// can collect an instance declaration. The exit diversion has its own gate.
static INSTANCE_WALKS: AtomicU32 = AtomicU32::new(0);

pub(crate) fn instance_gate_address() -> u64 {
    INSTANCE_WALKS.as_ptr() as u64
}

struct InstanceActive;

impl InstanceActive {
    fn begin() -> Self {
        INSTANCE_WALKS.fetch_add(1, Relaxed);
        Self
    }
}

impl Drop for InstanceActive {
    fn drop(&mut self) {
        INSTANCE_WALKS.fetch_sub(1, Relaxed);
    }
}

struct Active;
impl Drop for Active {
    fn drop(&mut self) {
        GATE.fetch_sub(ONE_WALK, AcqRel);
    }
}

// Only title hooks and title submitters use these mailboxes. The GPU gets
// owned, immutable data. Claims are single attempts and never wait.
pub(super) struct Mailbox<T> {
    state: AtomicU8,
    value: UnsafeCell<Option<T>>,
}
unsafe impl<T: Send> Sync for Mailbox<T> {}

impl<T> Mailbox<T> {
    pub(super) fn new() -> Self {
        Self {
            state: AtomicU8::new(0),
            value: UnsafeCell::new(None),
        }
    }

    pub(super) fn occupied(&self) -> bool {
        self.state.load(Relaxed) == 2
    }

    pub(super) fn put(&self, value: T) -> Result<(), T> {
        self.put_with(value, || {})
    }

    fn put_with(&self, value: T, publish: impl FnOnce()) -> Result<(), T> {
        if self.state.compare_exchange(0, 1, Acquire, Relaxed).is_err() {
            return Err(value);
        }
        // The claim starts from an empty slot and excludes all readers.
        unsafe { *self.value.get() = Some(value) };
        publish();
        self.state.store(2, Release);
        Ok(())
    }

    fn update(&self, update: impl FnOnce(&mut T) -> bool) -> bool {
        self.try_update(update).unwrap_or(false)
    }

    pub(super) fn try_update<R>(&self, update: impl FnOnce(&mut T) -> R) -> Option<R> {
        if self.state.load(Relaxed) != 2
            || self.state.compare_exchange(2, 1, Acquire, Relaxed).is_err()
        {
            return None;
        }
        // The claim excludes all other accesses to the value.
        let updated = unsafe { &mut *self.value.get() }.as_mut().map(update);
        self.state.store(2, Release);
        updated
    }

    pub(super) fn take_if(&self, predicate: impl FnOnce(&T) -> bool) -> Option<T> {
        self.take_with(predicate, || {}, || {})
    }

    fn take_with(
        &self, predicate: impl FnOnce(&T) -> bool, unpublish: impl FnOnce(), busy: impl FnOnce(),
    ) -> Option<T> {
        // Exit and cancellation look through mostly empty probe slots.
        // A vacant slot needs no locked read-modify-write.
        if self.state.load(Relaxed) == 0 {
            return None;
        }
        if let Err(state) = self.state.compare_exchange(2, 1, Acquire, Relaxed) {
            if state == 1 { busy(); }
            return None;
        }
        // The claim excludes other readers and writers until release.
        let value = unsafe { &mut *self.value.get() };
        let out = value
            .as_ref()
            .is_some_and(predicate)
            .then(|| value.take())
            .flatten();
        if out.is_some() { unpublish(); }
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
pub(in crate::gpu) struct WalkId {
    pub(in crate::gpu) epoch: u64,
    pub(super) producer: u64,
    pub(super) activation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SectionWords {
    address: u64,
    metadata: u64,
    counts: u64,
}

impl SectionWords {
    fn read(address: u64, reader: &WalkMemory<'_>) -> Option<Self> {
        let words = reader.read::<22>(address.checked_add(0x50)?)?;
        let mut counts = [0; 8];
        counts[..6].copy_from_slice(&words[16..22]);
        Some(Self {
            address,
            metadata: u64::from_le_bytes(words[..8].try_into().unwrap()),
            counts: u64::from_le_bytes(counts),
        })
    }

    fn agrees(self, end: Self) -> Result<(), Reject> {
        (self == end).then_some(()).ok_or(Reject::SectionChanged)
    }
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

    fn span_to(self, end: Self) -> Result<Range<u64>, Reject> {
        if self.object != end.object || self.bottom != end.bottom || self.top != end.top {
            return Err(Reject::Grow);
        }
        if self.encoder != end.encoder || self.up > end.up {
            return Err(Reject::CursorChanged);
        }
        Ok(self.up..end.up)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Reject {
    Section,
    Cursor,
    SectionChanged,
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
    pub(super) const ALL: [Self; 13] = [
        Self::Section,
        Self::Cursor,
        Self::SectionChanged,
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

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Section => "section_first_sight_or_unreadable",
            Self::Cursor => "cursor_unreadable",
            Self::SectionChanged => "section_words_changed",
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

#[derive(Clone, Copy)]
pub(super) struct Issue {
    pub(super) bit: u16,
    pub(super) packet: u64,
    pub(super) order: Option<super::order::Token>,
}

// Revalidate the exact game bytes already used by the sampled predictor.
const MAX_TITLE_STAMP_BYTES: usize = 256 * 1024;
const MAX_TITLE_STAMP_RANGES: usize = 16;

#[derive(Default)]
struct TitleStamp {
    ranges: Vec<(u64, Range<usize>)>,
    bytes: Vec<u8>,
    complete: bool,
}

impl TitleStamp {
    fn begin() -> Self {
        TITLE_STAMPS.with(|spare| {
            let (ranges, bytes) = spare.borrow_mut().take().unwrap_or_default();
            Self { ranges, bytes, complete: true }
        })
    }

    fn append(&mut self, address: u64, bytes: &[u8]) {
        if !self.complete {
            return;
        }
        if self.ranges.len() >= MAX_TITLE_STAMP_RANGES
            || self.bytes.len() + bytes.len() > MAX_TITLE_STAMP_BYTES
        {
            self.complete = false;
            return;
        }
        let start = self.bytes.len();
        self.bytes.extend_from_slice(bytes);
        self.ranges.push((address, start..self.bytes.len()));
    }

    fn unchanged(&self, read: &dyn Fn(u64, &mut [u8]) -> Option<()>) -> bool {
        TITLE_SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            self.ranges.iter().all(|(address, range)| {
                if scratch.len() < range.len() {
                    scratch.resize(range.len(), 0);
                }
                let current = &mut scratch[..range.len()];
                read(*address, current).is_some() && self.bytes[range.clone()] == *current
            })
        })
    }
}

impl Drop for TitleStamp {
    fn drop(&mut self) {
        if self.bytes.capacity() == 0 {
            return;
        }
        self.ranges.clear();
        self.bytes.clear();
        let _ = TITLE_STAMPS.try_with(|spare| {
            if let Ok(mut spare) = spare.try_borrow_mut()
                && spare.as_ref().is_none_or(|(_, bytes)| self.bytes.capacity() > bytes.capacity())
            {
                *spare = Some((std::mem::take(&mut self.ranges), std::mem::take(&mut self.bytes)));
            }
        });
    }
}

type StampBuffers = (Vec<(u64, Range<usize>)>, Vec<u8>);

thread_local! {
    static TITLE_STAMPS: RefCell<Option<StampBuffers>> = const { RefCell::new(None) };
    static TITLE_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn live_inputs(game: &GameScope, memory: &GameMemory<'_>, section: SectionWords) -> WalkInputs {
    read_live_walk(game, memory, (section.counts >> 32) as u16, section.metadata, (section.counts >> 16) as u16)
}

struct Open {
    id: WalkId,
    handover: bool,
    invalid_nested: bool,
    attempt: Option<handover::Attempt>,
    construction: Option<(handover::Construction, u64)>,
    rsp: u64,
    ctx: u64,
    section: SectionWords,
    mask: u64,
    draw: u64,
    reset: u64,
    cursor: Cursor,
    index_cache: Option<IndexCache>,
    reader_versions: Option<WalkVersions>,
    mapping: u64,
    writer_start: u64,
    inputs: Option<WalkInputs>,
    attachments: AttachmentInputs,
    stamp: TitleStamp,
    blend_runs: Option<GameField<Vec<BlendRun>>>,
    issues: Vec<Issue>,
    oldcore_capture: Option<OldcoreCapture>,
    _instance_active: Option<InstanceActive>,
    instance_binding: InstanceBinding,
    instance_locations: Vec<(u16, GameField<u32>)>,
    /// The title's own arguments at each issue, in issue order.
    calls: Vec<super::direct::members::IssueCall>,
    /// The title encoder's clip word at each issue, beside `calls`.
    clip_words: Vec<Result<u32, TraceId>>,
    issues_full: bool,
    sample: Option<Sample>,
    _active: Active,
}

struct OldcoreCapture {
    counters: std::sync::Arc<super::oldcore::Counters>,
    sample: usize,
    addresses: Vec<u64>,
}

pub(in crate::gpu) struct Closed {
    pub(in crate::gpu) id: WalkId,
    pub(super) attempt: Option<handover::Attempt>,
    pub(super) construction: Option<(handover::Construction, u64)>,
    pub(in crate::gpu) bytes: Range<u64>,
    pub(super) predicted: Option<ClosedPrediction>,
    pub(super) reader_capture: bool,
    reader_lifetime: Option<super::readers::Lifetime>,
    pub(super) sample: Option<Sample>,
    pub(super) issues: Vec<Issue>,
    oldcore_issues: Option<std::sync::Arc<super::oldcore::Issues>>,
    pub(super) issues_full: bool,
    members: u64,
    edited: bool,
    data: DataRanges,
    writer_start: u64,
    mapping: u64,
    reset: u64,
    // Set only on a second-family span. The first family leaves it empty.
    fam2: Option<std::sync::Arc<fam2::Span>>,
}

pub(super) struct ClosedPrediction {
    pub(super) walk: PredictedWalk<Option<Projection>>,
    pub(super) run_members: Option<Vec<super::runs::TitleMember>>,
}

impl ClosedPrediction {
    pub(super) fn members(&self) -> &GameField<Vec<PredictedMember<Option<Projection>>>> {
        self.walk.members()
    }

    fn read_submitted_arguments(&mut self, memory: &GameMemory<'_>) {
        self.walk.read_submitted_arguments(memory);
    }
}

pub(in crate::gpu) struct Sealed {
    pub(in crate::gpu) original_ordinal: u32,
    pub(in crate::gpu) accepted_ordinal: u32,
    pub(in crate::gpu) accepted: Range<u64>,
    edited: bool,
    writer_end: u64,
    pub(in crate::gpu) walk: Closed,
    pub(in crate::gpu) digest: Option<handover::Digest>,
}

impl Sealed {
    pub(super) fn from_packet(
        ordinal: u32, accepted: Range<u64>, bytes: Range<u64>, epoch: u64, producer: u64,
        serial: u64, members: usize,
    ) -> Self {
        Self {
            original_ordinal: ordinal, accepted_ordinal: ordinal, accepted, edited: false, writer_end: 0,
            digest: None, walk: Closed {
                id: WalkId { epoch, producer, activation: serial }, bytes, attempt: None, construction: None,
                predicted: None, reader_capture: false, reader_lifetime: None, sample: None, issues: Vec::new(),
                oldcore_issues: None,
                issues_full: false, members: members as u64, edited: false, data: DataRanges::default(),
                writer_start: 0, mapping: 0, reset: 0, fam2: None,
            },
        }
    }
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
    pub(in crate::gpu) order: Option<super::order::Accepted>,
    pub(in crate::gpu) spans: Box<[Sealed]>,
    pub(in crate::gpu) entries: Box<[SubmitEntry]>,
}

#[derive(Clone, Copy)]
#[repr(u64)]
pub(crate) enum WriterKind {
    RegAddr,
    RegCount,
    PayloadRange,
    PayloadAddress,
    ShValues,
    DataPayloadRange,
}

#[derive(Clone, Copy)]
#[repr(usize)]
pub(super) enum WriterSite {
    Exit,
    Seal,
    Settlement,
}

pub(super) const WRITER_SITES: [&str; 3] = ["exit", "seal", "settle"];
pub(super) const WRITER_SOURCES: [&str; 6] = [
    "reg_addr", "reg_count", "payload_range", "payload_address", "sh_values", "sh_partial",
];

#[derive(Default)]
struct WriterScan {
    sources: u8,
    error: Option<Reject>,
}

impl WriterScan {
    fn result(self, epoch: u64, site: WriterSite) -> Result<bool, Reject> {
        report::note_late(epoch, site, self.sources, self.error);
        self.error.map_or(Ok(self.sources != 0), Err)
    }
}

pub(super) const HITS: usize = 0;
pub(super) const EXITS: usize = 1;
pub(super) const EMPTY: usize = 2;
pub(super) const CANDIDATES: usize = 3;
pub(super) const LIFECYCLE: usize = 4;
pub(super) const WRONG_KIND: usize = 5;
pub(super) const SEALED: usize = 6;
pub(super) const ELIGIBILITY_UNREADABLE: usize = 7;
pub(super) const FIELD_SCOPES: usize = 8;
const REJECT_BASE: usize = 9;
const READ_FAILURE_BASE: usize = REJECT_BASE + 3 * Reject::ALL.len();
const READ_FAILURES: [&str; 4] = [
    "range_not_readable_in_guest_table",
    "mapping_generation_changed",
    "hosted_page_armed",
    "copy_fault_or_unavailable",
];
pub(super) const VISIBLE: usize = READ_FAILURE_BASE + READ_FAILURES.len();
// The second family's counters follow. They are cut with the others.
pub(super) const FAM2_BASE: usize = VISIBLE + 1;
pub(super) const COUNTERS: usize = FAM2_BASE + fam2::FIELDS;

/// The title's raw calls into this collector, counted on entry before any gate, window, producer or sample, and
/// each early return named. They tell a call lost between an installed entry point and the book from a title that
/// made no call. Handling counts only: none is a recorded, completed, transferred or presented draw.
pub(super) const ROUTE_NAMES: [&str; 11] = [
    "entry_calls", "entry_packet_only", "entry_oldcore_unsampled", "entry_no_book", "entry_reached_book",
    "entry_outside_window", "entry_no_producer", "exit_calls", "issue_calls", "issue_no_producer", "issue_unopened",
];
pub(super) const ROUTES: usize = ROUTE_NAMES.len();
pub(super) const ROUTE_ENTRY: usize = 0;
const ROUTE_ENTRY_PACKET_ONLY: usize = 1;
const ROUTE_ENTRY_OLDCORE_UNSAMPLED: usize = 2;
const ROUTE_ENTRY_NO_BOOK: usize = 3;
pub(super) const ROUTE_ENTRY_BOOK: usize = 4;
const ROUTE_ENTRY_OUTSIDE_WINDOW: usize = 5;
const ROUTE_ENTRY_NO_PRODUCER: usize = 6;
pub(super) const ROUTE_EXIT: usize = 7;
pub(super) const ROUTE_ISSUE: usize = 8;
const ROUTE_ISSUE_NO_PRODUCER: usize = 9;
const ROUTE_ISSUE_UNOPENED: usize = 10;

// One line each: the title's job workers call these hooks at once.
#[repr(align(64))]
struct RouteCell(AtomicU64);
static ROUTE: [RouteCell; ROUTES] = [const { RouteCell(AtomicU64::new(0)) }; ROUTES];

#[inline(always)]
fn route(index: usize) {
    ROUTE[index].0.fetch_add(1, Relaxed);
}

/// The raw route counts since boot. A window takes its own deltas.
pub(super) fn route_counts() -> [u64; ROUTES] {
    std::array::from_fn(|i| ROUTE[i].0.load(Relaxed))
}

/// Each edge of a window walk's typed input path: the entry that reached the book in a window, then where its inputs
/// stopped or how far they went at entry and at close. A window's first walk at each edge is named once, from the
/// title's own thread as it happens (`report::shadow_edge_row`), so a window the process does not outlive still names
/// how far its typed inputs got: pm11si window 4 had its first walks at flip 447 and the CPU stop at 448, inside one
/// host tick. Handling results only: no edge is recorded, completed, transferred or presented GPU work, and none feeds
/// a gate, a walk, a sample or a receipt.
pub(super) const EDGE_NAMES: [&str; 21] = [
    "entry_in_window", "entry_scope_unread", "entry_section_refused", "entry_no_producer", "entry_refused",
    "entry_not_visible", "entry_visibility_unread", "entry_eligible", "entry_readers_unarmed", "entry_unsampled",
    "entry_inputs_read", "entry_slots_full", "exit_refused", "exit_empty_span", "exit_unsampled",
    "exit_inputs_dropped", "exit_versions_missing", "exit_observed", "exit_typed", "exit_bridge",
    "exit_writer_order",
];
pub(super) const EDGES: usize = EDGE_NAMES.len();
const EDGE_IN_WINDOW: usize = 0;
const EDGE_SCOPE_UNREAD: usize = 1;
const EDGE_SECTION_REFUSED: usize = 2;
const EDGE_NO_PRODUCER: usize = 3;
const EDGE_ENTRY_REFUSED: usize = 4;
const EDGE_NOT_VISIBLE: usize = 5;
const EDGE_VISIBILITY_UNREAD: usize = 6;
const EDGE_ELIGIBLE: usize = 7;
const EDGE_READERS_UNARMED: usize = 8;
const EDGE_UNSAMPLED: usize = 9;
const EDGE_INPUTS_READ: usize = 10;
const EDGE_SLOTS_FULL: usize = 11;
const EDGE_EXIT_REFUSED: usize = 12;
const EDGE_EXIT_EMPTY: usize = 13;
const EDGE_EXIT_UNSAMPLED: usize = 14;
const EDGE_INPUTS_DROPPED: usize = 15;
const EDGE_VERSIONS_MISSING: usize = 16;
const EDGE_OBSERVED: usize = 17;
const EDGE_TYPED: usize = 18;
const EDGE_BRIDGE: usize = 19;
/// The window's producer-order tally and first refusal (`writer::render`), named by the first closing walk with inputs
/// once the window has a refusal or a proved handoff to name.
const EDGE_WRITER_ORDER: usize = 20;

/// The newest epoch each edge was named for. Epochs only grow, so a late walk of a closed window never names an edge
/// again for the window after it.
#[repr(align(64))]
struct EdgeCell(AtomicU64);
static EDGE: [EdgeCell; EDGES] = [const { EdgeCell(AtomicU64::new(0)) }; EDGES];

/// Whether `epoch` is the first to reach edge `index`. Once named, an edge costs its walks one relaxed load.
fn edge_first(epoch: u64, index: usize) -> bool {
    epoch != 0 && EDGE[index].0.load(Relaxed) < epoch && EDGE[index].0.fetch_max(epoch, Relaxed) < epoch
}

/// Names edge `index` for window `epoch` once. `detail` is formatted only for that first walk.
#[inline]
fn edge(epoch: u64, index: usize, detail: impl FnOnce() -> String) {
    if edge_first(epoch, index)
        && let Some(row) = report::shadow_edge_row(epoch, EDGE_NAMES[index], &detail())
    {
        crate::info!("{row}");
    }
}

fn not_owned(reason: &super::direct::record::NotOwned) -> String {
    format!("result=refused field={} trace={} next_rva={:#x}", reason.field, reason.trace, reason.next_rva)
}

struct OpenSlot {
    mailbox: Mailbox<Open>,
    sampled_producer: AtomicU64,
    sampled_epoch: AtomicU64,
}

impl OpenSlot {
    fn new() -> Self {
        Self { mailbox: Mailbox::new(), sampled_producer: AtomicU64::new(0), sampled_epoch: AtomicU64::new(0) }
    }

    fn put(&self, open: Open) -> Result<(), Open> {
        let sampled = open.inputs.is_some();
        let id = open.id;
        self.mailbox.put_with(open, || {
            if sampled {
                self.sampled_epoch.store(id.epoch, Relaxed);
                self.sampled_producer.store(id.producer, Release);
            }
        })
    }

    fn take_if(&self, predicate: impl FnOnce(&Open) -> bool) -> Option<Open> {
        self.mailbox.take_with(predicate, || {
            if self.sampled_producer.load(Relaxed) != 0 {
                self.sampled_producer.store(0, Release);
            }
        }, || {})
    }

    fn sampled(&self, producer: u64, epoch: u64) -> bool {
        self.sampled_producer.load(Acquire) == producer && self.sampled_epoch.load(Relaxed) == epoch
    }
}

struct Book {
    sections: Versions<4>,
    open: Box<[OpenSlot]>,
    closed: Box<[Mailbox<Closed>]>,
    closed_next: AtomicU64,
    closed_bits: [AtomicU64; CLOSED_CAP / 64],
    writers: Box<[Record<4>]>,
    writer_next: AtomicU64,
    maps: Box<[Record<3>]>,
    counts: [AtomicU64; COUNTERS],
}

impl Book {
    fn new() -> Self {
        Self {
            sections: Versions::new(SECTION_CAP),
            open: (0..OPEN_CAP).map(|_| OpenSlot::new()).collect(),
            closed: (0..CLOSED_CAP).map(|_| Mailbox::new()).collect(),
            closed_next: AtomicU64::new(0),
            closed_bits: std::array::from_fn(|_| AtomicU64::new(0)),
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
        let i = REJECT_BASE + 3 * reason as usize;
        self.count(i, 1);
        self.count(i + 1, members);
        self.count(i + 2, bytes);
    }

    fn open_slots(&self, producer: u64) -> impl Iterator<Item = &OpenSlot> {
        let start = bucket(producer, OPEN_CAP);
        (0..PROBES).map(move |i| &self.open[(start + i) & (OPEN_CAP - 1)])
    }

    fn cancel(&self, producer: u64, reason: Reject) {
        let current = capture_generation();
        for slot in self.open_slots(producer) {
            if let Some(item) = slot.take_if(|item| item.id.producer == producer) {
                if item.handover && item.reset == current {
                    preseal(&item.attempt, reason);
                }
                if let Some(sample) = item.sample {
                    sample.reject(reason);
                }
                self.reject(reason, 0, 0);
            }
        }
    }

    fn handover_nested(&self, producer: u64, reset: u64) -> bool {
        for slot in self.open_slots(producer) {
            if slot.mailbox.update(|outer| {
                if outer.id.producer != producer || outer.reset != reset || !outer.handover {
                    return false;
                }
                // Keep the outer activation until its matched exit. A later
                // nested call cannot become a fresh candidate in that scope.
                outer.invalid_nested = true;
                true
            }) {
                return true;
            }
            let _ = slot.take_if(|outer| outer.id.producer == producer && outer.reset < reset);
        }
        false
    }

    fn writer(&self, begin: u64, end: u64, kind: WriterKind) -> u64 {
        let n = self.writer_next.fetch_add(1, AcqRel);
        let slot = &self.writers[n as usize & (WRITER_CAP - 1)];
        let Some((v, w)) = slot.load() else { return n };
        if w[0] < n {
            slot.store(v, [n, begin, end, kind as u64]);
        }
        n
    }

    fn scan_writers(
        &self, begin: u64, end: u64, range: &Range<u64>, mut data: Option<&mut DataRanges>,
    ) -> WriterScan {
        let mut scan = WriterScan::default();
        if end < begin || end - begin > WRITER_CAP as u64 {
            scan.error = Some(Reject::WriterGap);
            return scan;
        }
        for n in begin..end {
            let Some((_, [id, lo, hi, kind])) = self.writers[n as usize & (WRITER_CAP - 1)].load()
            else {
                scan.error = Some(Reject::WriterGap);
                break;
            };
            if id != n {
                scan.error = Some(Reject::WriterGap);
                break;
            }
            if lo < range.end && range.start < hi {
                let mut source = kind;
                if kind == WriterKind::DataPayloadRange as u64 {
                    source = WriterKind::PayloadRange as u64;
                    if lo >= range.start && hi <= range.end && let Some(data) = data.as_deref_mut() {
                        data.add(lo..hi);
                    }
                }
                if kind == WriterKind::ShValues as u64 && (lo < range.start || hi > range.end) {
                    source += 1;
                }
                scan.sources |= 1 << source;
                // Known edits are property of this occurrence. Only a hole
                // in provenance or an open-ended exposure bars the join.
                if hi == u64::MAX {
                    scan.error = Some(Reject::LateFill);
                    break;
                }
            }
        }
        scan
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

    // Two sightings qualify the live words for one diagnostic walk. They do
    // not establish an allocation generation or a reusable definition key.
    fn section_seen(&self, words: SectionWords, mapping: u64) -> Result<(), Reject> {
        let SectionWords { address, metadata, counts } = words;
        let prior = self.sections.get(address);
        if let Some([_, old_metadata, old_counts, old_mapping]) = prior {
            let end = address.checked_add(0x66).ok_or(Reject::Section)?;
            if metadata == old_metadata && counts == old_counts
                && self.mappings_unchanged(old_mapping, mapping, &[address..end])
            {
                return Ok(());
            }
        }
        if !self.sections.change(address, |_| [address, metadata, counts, mapping]) {
            return Err(Reject::Full);
        }
        Err(if prior.is_some() { Reject::SectionChanged } else { Reject::Section })
    }

    fn take_closed(
        &self, slot: usize, predicate: impl FnOnce(&Closed) -> bool, busy: impl FnOnce(),
    ) -> Option<Closed> {
        let mask = 1u64 << (slot % 64);
        self.closed[slot].take_with(predicate, || {
            self.closed_bits[slot / 64].fetch_and(!mask, Relaxed);
            CLOSED_PENDING.fetch_sub(1, Relaxed);
        }, busy)
    }

    fn put_closed(&self, slot: usize, closed: Closed) -> Result<(), Closed> {
        let mask = 1u64 << (slot % 64);
        self.closed[slot].put_with(closed, || {
            self.closed_bits[slot / 64].fetch_or(mask, Release);
            CLOSED_PENDING.fetch_add(1, Release);
        })
    }

    fn occupied_slots(&self) -> impl Iterator<Item = usize> + '_ {
        self.closed_bits.iter().enumerate().flat_map(|(word, bits)| {
            let mut bits = bits.load(Acquire);
            std::iter::from_fn(move || {
                if bits == 0 { return None; }
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                Some(word * 64 + bit)
            })
        })
    }
}

/// The existing memory-map writer publishes this alongside its generation.
#[inline]
pub(crate) fn mapping_changed(generation: u64, start: u64, end: u64) {
    if super::census::armed() { super::census::changed(generation, start, end); }
    if !lifetimes_active() {
        return;
    }
    let _cost = TickPair::start(Group::Lifecycle);
    if let Some(book) = BOOK.get() {
        let slot = &book.maps[generation as usize & (MAP_CAP - 1)];
        if let Some((sequence, _)) = slot.load() {
            slot.store(sequence, [generation, start, end]);
        }
    }
}

const DATA_RANGES: usize = 8;
const DATA_BYTES: usize = 64 * 1024;

#[derive(Default)]
struct DataRanges {
    ranges: Vec<Range<u64>>,
    skipped: u64,
}

impl DataRanges {
    fn add(&mut self, range: Range<u64>) {
        if self.ranges.contains(&range) { return; }
        if self.ranges.len() == DATA_RANGES {
            self.skipped += 1;
        } else {
            self.ranges.push(range);
        }
    }
}

// The API identified this as a data body. Check the boundary and the fixed
// prefix again at submit so an ordinary/private command cannot become data.
// The prefix is attribution only. None of its words reach the predictor.
fn read_submitted_payload<'a>(
    range: &Range<u64>, walk_start: u64, scratch: &'a mut Vec<u8>, remaining: &mut usize,
    read: impl Fn(u64, &mut [u8]) -> Option<()>,
) -> Option<&'a [u8]> {
    use crate::hle::libs::agc_cmd::{DS_MAGIC, op};
    let packet = range.start.checked_sub(8)?;
    let size = usize::try_from(range.end.checked_sub(range.start)?).ok()?;
    if packet < walk_start || size == 0 || size > *remaining { return None; }
    scratch.resize(size.checked_add(8)?, 0);
    *remaining -= size;
    read(packet, scratch)?;
    let header = u32::from_le_bytes(scratch[..4].try_into().unwrap());
    let tag = u32::from_le_bytes(scratch[4..8].try_into().unwrap());
    if (header >> 8) & 0xff != op::NOP || tag == DS_MAGIC
        || packet_payload_bytes(header, 1) != Some(size as u64)
    {
        return None;
    }
    Some(&scratch[8..])
}

fn snapshot_submitted_data(
    book: &Book, data: &DataRanges, walk_start: u64, mapping: u64, timed: bool, sample: Option<Sample>,
) {
    if data.ranges.is_empty() { return; }
    let meter = timed.then(|| ReadMeter::new(Group::SealSubmit));
    let memory = WalkMemory::new(book, mapping, meter);
    let mut scratch = Vec::new();
    let mut remaining = DATA_BYTES;
    let mut bytes = 0;
    let mut ranges = 0;
    let mut skipped = data.skipped;
    for range in &data.ranges {
        if let Some(payload) = read_submitted_payload(range, walk_start, &mut scratch, &mut remaining, |at, out| memory.copy(at, out)) {
            bytes += payload.len();
            ranges += 1;
            if ranges == 1 && let Some(sample) = sample {
                // A bounded raw class-2 example, without claiming an
                // association to any semantic field or reaching GPU version.
                sample.record_payload(u32::from_le_bytes(payload[..4].try_into().unwrap()));
            }
        } else {
            skipped += 1;
        }
    }
    if timed {
        cost::note_submitted_data(bytes as u64, ranges, skipped);
    }
}

struct WalkMemory<'a> {
    book: &'a Book,
    mapping: u64,
    failed: Cell<bool>,
    meter: Option<ReadMeter>,
    measuring_predict: Cell<bool>,
    transfer_ticks: Cell<u64>,
}

impl<'a> WalkMemory<'a> {
    fn new(book: &'a Book, mapping: u64, meter: Option<ReadMeter>) -> Self {
        Self {
            book, mapping, failed: Cell::new(false), meter,
            measuring_predict: Cell::new(false), transfer_ticks: Cell::new(0),
        }
    }

    fn copy(&self, address: u64, bytes: &mut [u8]) -> Option<()> {
        let mut read = || {
            if self.measuring_predict.get() {
                copy_checked_walk_measured(address, bytes, self.mapping, &self.transfer_ticks)
            } else {
                copy_checked_walk(address, bytes, self.mapping)
            }
        };
        let result = if let Some(meter) = &self.meter {
            meter.measure(read)
        } else {
            read()
        };
        match result {
            Ok(()) => Some(()),
            Err(error) => {
                self.failed.set(true);
                self.book.count(READ_FAILURE_BASE + error as usize, 1);
                None
            }
        }
    }

    // A sub-phase brackets the existing checked guest copies and partitions
    // its elapsed time into transfer, validation, and record construction.
    fn prediction<T>(&self, validation: bool, run: impl FnOnce() -> T) -> T {
        let Some(meter) = &self.meter else { return run() };
        let Some(timer) = TickPair::start(Group::Predict) else { return run() };
        let previous = meter.ticks();
        self.transfer_ticks.set(0);
        self.measuring_predict.set(true);
        let result = run();
        self.measuring_predict.set(false);
        cost::note_predict_work(timer.finish(), meter.ticks() - previous, self.transfer_ticks.get(), validation);
        result
    }

    fn read<const N: usize>(&self, address: u64) -> Option<[u8; N]> {
        let mut data = [0; N];
        self.copy(address, &mut data)?;
        Some(data)
    }
}

fn cursor(ctx: u64, reader: &WalkMemory<'_>) -> Option<Cursor> {
    let encoder = u64::from_le_bytes(reader.read(ctx)?);
    let object = u64::from_le_bytes(reader.read(encoder)?);
    let words = reader.read::<32>(object)?;
    Cursor::checked(
        encoder,
        object,
        std::array::from_fn(|i| u64::from_le_bytes(words[i * 8..i * 8 + 8].try_into().unwrap())),
    )
}

/// Why `Book::section_seen` refused a readable section: the first sighting of its address is the requirement of two
/// sightings working as designed, a change since the last one is a new definition, and a full table keeps neither.
fn section_refusal_cause(reason: Reject) -> &'static str {
    match reason {
        Reject::Section => "first_sight",
        Reject::SectionChanged => "words_or_mapping_changed",
        _ => "table_full",
    }
}

/// The draw descriptor's kind and index words (`+0x20`), the pair `GameScope::single_mask_kind_zero` reads.
fn draw_words(memory: &GameMemory<'_>, draw: u64) -> Option<(i32, i32)> {
    let words = memory.scalar::<8>(draw, 0x20)?;
    Some((
        i32::from_le_bytes(words[..4].try_into().unwrap()),
        i32::from_le_bytes(words[4..].try_into().unwrap()),
    ))
}

/// The guest ranges an unsampled window walk reads at entry and compares again at exit: its section words, the
/// descriptor's kind and index words, and the context, encoder and command buffer words that make its cursor. A walk
/// that kept no typed inputs depends on nothing else it read at entry. `None` where a range overflows the address
/// space.
fn unsampled_reads(section: u64, draw: u64, ctx: u64, cursor: &Cursor) -> Option<[Range<u64>; 5]> {
    let span = |start: u64, len: u64| Some(start..start.checked_add(len)?);
    Some([
        span(section, 0x66)?,
        span(draw.checked_add(0x20)?, 8)?,
        span(ctx, 8)?,
        span(cursor.encoder, 8)?,
        span(cursor.object, 32)?,
    ])
}

/// A window walk that kept no typed inputs: not a handover, not an old-core capture, not sampled.
fn unsampled_window_walk(handover: bool, oldcore: bool, sampled: bool) -> bool {
    !handover && !oldcore && !sampled
}

/// Whether a mapping change since the walk's entry left every guest range an unsampled window walk read untouched.
/// The generation counter is global: any remap anywhere advances it. The change log names the ranges, and a log that
/// no longer reaches back to the walk's entry cannot say, so it answers no. A walk with typed inputs (its later issue
/// reads, stamp, attachments and blend sources are bound to its own generation), a handover or an old-core walk keep
/// the exact generation requirement.
fn unsampled_reads_unchanged(book: &Book, open: &Open, now: u64) -> bool {
    unsampled_window_walk(open.handover, open.oldcore_capture.is_some(), open.inputs.is_some())
        && unsampled_reads(open.section.address, open.draw, open.ctx, &open.cursor)
            .is_some_and(|reads| book.mappings_unchanged(open.mapping, now, &reads))
}

pub(super) fn read_failure_rows() -> impl Iterator<Item = (&'static str, usize)> {
    READ_FAILURES.into_iter().enumerate().map(|(index, name)| (name, READ_FAILURE_BASE + index))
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

pub(super) fn producer() -> Option<u64> {
    let (fiber, generation) = crate::hle::libs::fiber::native_pass_lifetime();
    if fiber {
        (generation != 0).then_some(generation)
    } else {
        THREAD_LIFETIME.try_with(|thread| thread.0).ok()
    }
}

pub(super) fn reader_mapping_unchanged(old: u64, new: u64, encoder: u64, cb: u64) -> bool {
    let Some(end_encoder) = encoder.checked_add(8) else { return false };
    let Some(end_cb) = cb.checked_add(32) else { return false };
    BOOK.get().is_some_and(|book| book.mappings_unchanged(
        old, new, &[encoder..end_encoder, cb..end_cb],
    )) && MAP_GEN.load(Acquire) == new
}

pub(super) fn sampled_walk_active(epoch: u64) -> bool {
    if INSTANCE_WALKS.load(Relaxed) == 0 {
        return false;
    }
    let Some(book) = BOOK.get() else { return false };
    let Some(producer) = producer() else { return false };
    book.open_slots(producer).any(|slot| slot.sampled(producer, epoch))
}

pub(crate) fn cancel_fiber(producer: u64) {
    if producer != 0 {
        // First, so an observer that finds this producer named in an encoder generation also finds it retired.
        writer::note_retired(producer);
        super::packet::retire_producer(producer);
        let order_epoch = super::order::epoch();
        if order_epoch != 0 { super::order::cancel_walks(order_epoch, producer); }
        if let Some(book) = BOOK.get() {
            let _cost = TickPair::start(Group::Lifecycle);
            book.cancel(producer, Reject::Cancelled);
            fam2::cancel(producer);
        }
    }
}

fn payload_tracking() -> Option<&'static Book> {
    if GATE.load(Relaxed) & (ADMISSION | HANDOVER) != ADMISSION {
        return None;
    }
    BOOK.get()
}

fn note_exposure(book: &Book, address: u64, bytes: Option<u64>, kind: WriterKind) {
    let end = bytes.and_then(|len| address.checked_add(len)).unwrap_or(u64::MAX);
    if end > address {
        book.writer(address, end, kind);
    }
}

/// Whether the title's patch should be taken over by the handover (first), and whether the clip stamp is armed
/// (second), from the one gate load.
#[inline]
pub(crate) fn patch_mode_stamp(address: u64, bytes: u64, kind: WriterKind) -> (bool, bool) {
    let word = GATE.load(Relaxed);
    let gate = word & (ADMISSION | HANDOVER);
    if gate == ADMISSION && let Some(book) = BOOK.get() {
        let _cost = TickPair::start(Group::PayloadReceipt);
        note_exposure(book, address, Some(bytes), kind);
    }
    (gate & HANDOVER != 0, word & STAMP_BIT != 0)
}

/// The clip stamp sets this when it arms and clears it when it stops.
pub(in crate::gpu) fn set_stamp_bit(on: bool) {
    if on { GATE.fetch_or(STAMP_BIT, Release); } else { GATE.fetch_and(!STAMP_BIT, Release); }
}

pub(crate) fn exposed_payload_range(header: u32, kind: i32, address: u64, bytes: u64) {
    use crate::hle::libs::agc_cmd::op;
    let Some(book) = payload_tracking() else { return };
    let _cost = TickPair::start(Group::PayloadReceipt);
    let writer = if kind == 1 && witnesses_active() && (header >> 8) & 0xff == op::NOP
        && packet_payload_bytes(header, kind) == Some(bytes)
    {
        WriterKind::DataPayloadRange
    } else {
        WriterKind::PayloadRange
    };
    note_exposure(book, address, Some(bytes), writer);
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ShReservation {
    packet: u64,
    values: u64,
    mapping: u64,
    reset: u64,
}

thread_local! {
    static SH_RESERVATION: Cell<Option<ShReservation>> = const { Cell::new(None) };
}

pub(crate) fn reserve_sh_values(packet: u64, words: u32) {
    if packet == 0 {
        return;
    }
    let _cost = TickPair::start(Group::PayloadReceipt);
    SH_RESERVATION.with(|slot| slot.set(Some(ShReservation {
        packet,
        values: u64::from(words) * 4,
        mapping: MAP_GEN.load(Acquire),
        reset: OPEN_RESET.load(Acquire),
    })));
}

fn packet_payload_bytes(header: u32, kind: i32) -> Option<u64> {
    use crate::hle::libs::agc_cmd::op;
    let opcode = (header >> 8) & 0xff;
    let count = (header >> 16) & 0x3fff;
    if header >> 30 != 3 || count == 0x3fff
        || !matches!(opcode, op::NOP | op::SET_SH_REG | op::SET_UCONFIG_REG)
    {
        return None;
    }
    Some(u64::from(count + u32::from(kind == 0)) * 4)
}

// The unnamed export gives the title a pointer but no byte count. Bound
// the pointer by the checked packet extent when its packet type is known.
pub(crate) fn exposed_payload_address(packet: u64, address: u64, kind: i32) {
    let Some(book) = payload_tracking() else { return };
    let _cost = TickPair::start(Group::PayloadReceipt);
    if !witnesses_active() {
        // The hooks-only window retains the conservative exposure receipt.
        note_exposure(book, address, None, WriterKind::PayloadAddress);
        return;
    }
    let mapping = MAP_GEN.load(Acquire);
    let reset = OPEN_RESET.load(Acquire);
    let mut bytes = [0; 4];
    let header = copy_checked_walk(packet, &mut bytes, mapping).ok()
        .map(|()| u32::from_le_bytes(bytes));
    let extent = header.and_then(|header| packet_payload_bytes(header, kind));
    let typed = kind == 1 && packet.checked_add(8) == Some(address)
        && header.is_some_and(|h| (h >> 8) & 0xff == crate::hle::libs::agc_cmd::op::SET_SH_REG)
        && extent.is_some_and(|values| {
            SH_RESERVATION.with(|slot| {
                if slot.get() == Some(ShReservation { packet, values, mapping, reset }) {
                    slot.set(None);
                    true
                } else {
                    false
                }
            })
        });
    note_exposure(book, address, extent, if typed { WriterKind::ShValues } else { WriterKind::PayloadAddress });
}

// At +0xa84e1f, the material selector has loaded the two wrappers and
// rbx is the encoder. The gated hook bypasses this callback while off.
pub(crate) extern "sysv64" fn instance_bind_hook(regs: *const u64, _: u32) {
    if !witnesses_active() { return; }
    let cost = TickPair::start(Group::InstanceBind);
    let Some(book) = BOOK.get() else { return };
    let Some(producer) = producer() else { return };
    let (vertex, pixel, encoder, ctx) = (
        saved(regs, 6), saved(regs, 2), saved(regs, 3), saved(regs, 15),
    );
    for slot in book.open_slots(producer) {
        if slot.mailbox.update(|open| {
            if open.id.producer != producer || open.ctx != ctx || open.cursor.encoder != encoder {
                return false;
            }
            if open.inputs.is_some() {
                let meter = cost.is_some().then(|| ReadMeter::new(Group::InstanceBind));
                let reader = WalkMemory::new(book, open.mapping, meter);
                let read = |at, bytes: &mut [u8]| reader.copy(at, bytes);
                reader.prediction(false, || open.instance_binding.select_material(
                    &GameMemory::new(&read), encoder, open.cursor.object, vertex, pixel,
                    crate::hle::libs::agc::shader_registrations,
                ));
            }
            true
        }) {
            break;
        }
    }
}

pub(super) fn note_indirect_range(epoch: u64, section: u64, draw: super::readers::DrawRange) {
    let Some(book) = BOOK.get() else { return; };
    let Some(producer) = producer() else { return; };
    for slot in book.open_slots(producer) {
        if slot.mailbox.update(|open| {
            if open.id.epoch != epoch || open.id.producer != producer || open.section.address != section {
                return false;
            }
            if let Some(readers) = &mut open.reader_versions {
                readers.indirect_range(draw);
            }
            true
        }) {
            break;
        }
    }
}

/// Called by the existing indexed-indirect import only for the selected
/// child. The title's r12 identifies the bit without using the draw operand.
pub(crate) fn indexed_issue(cb: u64, packet: u64, bit: u64, guest_rbp: u64, offset: u32, modifier: u64) {
    // The import routes here only from the walk's own issue return, so a count with no entry names a lost entry.
    route(ROUTE_ISSUE);
    let gate = GATE.load(Relaxed);
    if gate & OLDCORE_WALKS != 0 {
        oldcore_issue(cb, packet, guest_rbp);
        return;
    }
    if gate & PACKET_WALKS != 0 {
        super::packet::member(cb, packet, bit, guest_rbp, offset, modifier);
        if super::packet::only() { return; }
    }
    let Some(book) = BOOK.get() else { return };
    let Ok(bit) = u16::try_from(bit) else { return };
    let Some(producer) = producer() else {
        route(ROUTE_ISSUE_NO_PRODUCER);
        return;
    };
    let order_epoch = super::order::epoch();
    let order = if order_epoch == 0 { None } else { super::order::draw(order_epoch, cb, producer, packet, bit) };
    let _cost = TickPair::start(Group::IssueReceipt);
    let mut opened = false;
    for slot in book.open_slots(producer) {
        if slot.mailbox.update(|open| {
            if open.id.producer != producer || open.cursor.object != cb {
                return false;
            }
            let within = packet >= open.cursor.up && packet < open.cursor.top;
            if order_epoch != 0 && within && order.is_none() {
                super::order::lose(order_epoch);
            }
            if open.inputs.is_some() && within {
                if open.issues.len() < open.issues.capacity() {
                    open.issues.push(Issue { bit, packet, order });
                    open.calls.push(super::direct::members::IssueCall { bit, offset, modifier });
                    if let Some(versions) = &mut open.reader_versions {
                        versions.issue(open.id.epoch, open.cursor.encoder, cb, open.mapping, producer, bit);
                    }
                    let _reader_cost = TickPair::start(Group::InstanceIssue);
                    let meter = _reader_cost.is_some().then(|| ReadMeter::new(Group::InstanceIssue));
                    let reader = WalkMemory::new(book, open.mapping, meter);
                    let read = |at, bytes: &mut [u8]| reader.copy(at, bytes);
                    // The clip word the title's encoder holds at this draw's issue.
                    let mut word = [0; 4];
                    open.clip_words.push(open.cursor.encoder.checked_add(super::direct::members::CLIP_WORD_OFFSET)
                        .and_then(|at| read(at, &mut word))
                        .map(|()| u32::from_le_bytes(word))
                        .ok_or(super::direct::members::CLIP_WORD_UNREAD));
                    reader.prediction(false, || {
                        let location = open.instance_binding.at_issue(
                            &GameMemory::new(&read), cb, crate::hle::libs::agc::shader_registrations,
                        );
                        open.instance_locations.push((bit, location));
                    });
                } else {
                    open.issues_full = true;
                }
            }
            true
        }) {
            opened = true;
            break;
        }
    }
    if !opened {
        route(ROUTE_ISSUE_UNOPENED);
    }
}

/// The walk's own primitive restart state for its close. The title has no restart call and states
/// GE_MULTI_PRIM_IB_RESET_EN (uconfig 0x24b) only through register writers. No such writer is
/// known in the title image: the pm11vi walks hold no encoder field for it (the clip word's
/// `[encoder+0xfc]` has no restart counterpart), `readers::registry()` carries no restart image
/// check, no hook window reaches the direct walk, and the command scans never write 0x24b. So the
/// walk has no issue word, no image proof and no coverage of the queue's start. A register the
/// title never wrote has no proved value, so the walk's restart row refuses by its real reason
/// and is never answered by the console reset census or by a restart-off default.
fn restart_evidence() -> super::direct::members::RestartEvidence {
    super::direct::members::RestartEvidence::unwritten(
        None, Err(super::direct::members::RESTART_WINDOW_UNROUTED),
    )
}

fn oldcore_issue(cb: u64, packet: u64, guest_rbp: u64) {
    let Some(book) = BOOK.get() else { return; };
    let Some(who) = producer() else { return; };
    for slot in book.open_slots(who) {
        if slot.mailbox.update(|open| {
            if open.id.producer != who || open.cursor.object != cb
                || open.rsp.checked_sub(8) != Some(guest_rbp) || !super::oldcore::armed(open.id.epoch)
            {
                return false;
            }
            let Some(capture) = &mut open.oldcore_capture else { return false; };
            capture.counters.issued();
            // Keep the real issue receipt. Metadata and draw arguments are
            // intentionally absent from the meter's producer work.
            if packet >= open.cursor.up && packet.checked_add(20).is_some_and(|end| end <= open.cursor.top)
                && capture.addresses.len() < super::oldcore::ISSUE_CAP
            {
                capture.addresses.push(packet);
            } else {
                capture.counters.issue_drop();
            }
            true
        }) { break; }
    }
}

pub(crate) extern "sysv64" fn walk_entry_hook(regs: *const u64, _: u32) {
    route(ROUTE_ENTRY);
    if GATE.load(Relaxed) & PACKET_WALKS != 0 {
        if let Some(rsp) = saved(regs, 4).checked_add(SAVED_RSP_BIAS) {
            super::packet::walk_open(saved(regs, 7), saved(regs, 2), saved(regs, 1), rsp,
                || saved(regs, 6));
        }
        if super::packet::only() {
            route(ROUTE_ENTRY_PACKET_ONLY);
            return;
        }
    }
    let proof_epoch = super::readers::proof::active();
    if proof_epoch != 0 && let Some(stack) = saved(regs, 4).checked_add(SAVED_RSP_BIAS) {
        super::readers::proof::walk_entry(proof_epoch, stack, saved(regs, 7), saved(regs, 2), saved(regs, 1));
    }
    let handover = handover_active();
    let _cost = (!handover).then(|| TickPair::start(Group::WalkEntry)).flatten();
    let Some(book) = BOOK.get() else {
        route(ROUTE_ENTRY_NO_BOOK);
        return;
    };
    let reset = OPEN_RESET.load(Acquire);
    let epoch = if handover { report::handover_epoch() } else { report::scored_epoch() }.unwrap_or(0);
    let oldcore_only = GATE.load(Relaxed) & OLDCORE_WALKS != 0;
    let oldcore_sample = if oldcore_only {
        let Some(sample) = report::oldcore_sample(epoch) else {
            route(ROUTE_ENTRY_OLDCORE_UNSAMPLED);
            return;
        };
        Some(sample)
    } else { None };
    route(ROUTE_ENTRY_BOOK);
    book.count(HITS, 1);
    let (section, mask, draw, ctx) = (
        saved(regs, 7),
        saved(regs, 6),
        saved(regs, 2),
        saved(regs, 1),
    );
    let mapping = MAP_GEN.load(Acquire);
    let meter = _cost.is_some().then(|| ReadMeter::new(Group::WalkEntry));
    let reader = WalkMemory::new(book, mapping, meter);
    let read = |at, bytes: &mut [u8]| reader.copy(at, bytes);
    let memory = GameMemory::new(&read);
    // Even a filtered inner walk invalidates the enclosing candidate.
    let handover_producer = handover.then(producer).flatten();
    let nested = handover_producer.is_some_and(|who| book.handover_nested(who, reset));
    let game = GameScope::single_mask_kind_zero(section, mask, draw, ctx, &memory);
    let order_epoch = super::order::epoch();
    if order_epoch != 0 {
        if game.is_none() && reader.failed.get() { super::order::lose(order_epoch); }
        if let Some(rsp) = saved(regs, 4).checked_add(SAVED_RSP_BIAS) {
            super::order::enter_walk(order_epoch, rsp, section, ctx, game.is_some());
        }
    }
    let window = !handover && !oldcore_only;
    let Some(game) = game else {
        if !reader.failed.get() {
            book.count(WRONG_KIND, 1);
        }
        if window {
            let failed = reader.failed.get();
            edge(epoch, EDGE_SCOPE_UNREAD, || {
                // The descriptor's own kind and index words, as the scope read them. A kind this walk does not own
                // keeps its value visible: nothing here maps it onto the kind-zero layout.
                let words = if failed { None } else { draw_words(&memory, draw) };
                format!("reason={} draw_kind={} draw_index={} section={section:#x} draw={draw:#x} ctx={ctx:#x}",
                    if failed { "read_failed" } else { "wrong_kind" },
                    words.map_or_else(|| "unread".to_owned(), |(kind, _)| kind.to_string()),
                    words.map_or_else(|| "unread".to_owned(), |(_, index)| index.to_string()))
            });
        }
        return;
    };
    let section = if handover || oldcore_only {
        SectionWords { address: section, metadata: 0, counts: 0 }
    } else {
        let Some(section) = SectionWords::read(section, &reader) else {
            book.reject(Reject::Section, 0, 0);
            edge(epoch, EDGE_SECTION_REFUSED, || {
                format!("reason={} cause=unreadable section={section:#x}", Reject::Section.name())
            });
            return;
        };
        if let Err(reason) = book.section_seen(section, mapping) {
            book.reject(reason, 0, 0);
            edge(epoch, EDGE_SECTION_REFUSED, || {
                format!("reason={} cause={} section={:#x}", reason.name(), section_refusal_cause(reason), section.address)
            });
            return;
        }
        // Keep identifying first-family spans for pictures taken after the score cut.
        if epoch == 0 && !super::fault::armed() {
            route(ROUTE_ENTRY_OUTSIDE_WINDOW);
            return;
        }
        section
    };
    if window {
        edge(epoch, EDGE_IN_WINDOW, || format!("section={:#x} draw={draw:#x} ctx={ctx:#x}", section.address));
    }
    let refused = |reason: Reject| if window { edge(epoch, EDGE_ENTRY_REFUSED, || format!("reason={}", reason.name())) };
    let attempt = handover.then(|| handover::Attempt::begin(epoch)).flatten();
    let Some(producer) = (if handover { handover_producer } else { producer() }) else {
        // Outside a handover no reject names this return: a title walk without a fiber or thread lifetime.
        route(ROUTE_ENTRY_NO_PRODUCER);
        if window { edge(epoch, EDGE_NO_PRODUCER, String::new); }
        preseal(&attempt, Reject::Unmatched);
        return;
    };
    let Some(rsp) = saved(regs, 4).checked_add(SAVED_RSP_BIAS) else {
        preseal(&attempt, Reject::Cursor);
        refused(Reject::Cursor);
        return;
    };
    let writer_start = book.writer_next.load(Acquire);
    let Some(cursor) = cursor(ctx, &reader) else {
        preseal(&attempt, Reject::Cursor);
        book.reject(Reject::Cursor, 0, 0);
        refused(Reject::Cursor);
        return;
    };
    let construction = handover.then(|| handover::confirm(cursor.object, cursor.bottom..cursor.top, reset)).flatten();
    if reset != OPEN_RESET.load(Acquire) {
        book.reject(Reject::Cancelled, 0, 0);
        refused(Reject::Cancelled);
        return;
    }
    if handover {
        if nested {
            preseal(&attempt, Reject::Overlap);
            return;
        }
    } else {
        book.cancel(producer, Reject::Overlap);
    }
    if !admit(handover) {
        preseal(&attempt, Reject::Full);
        book.reject(Reject::Full, 0, 0);
        refused(Reject::Full);
        return;
    }
    let active = Active;
    let eligible = if !handover && !oldcore_only && epoch != 0 && witnesses_active() {
        let visible = visible_at_entry(&game, &memory, (section.counts >> 32) as u16);
        if visible.is_none() {
            book.count(ELIGIBILITY_UNREADABLE, 1);
        }
        let at = match visible {
            None => EDGE_VISIBILITY_UNREAD,
            Some(false) => EDGE_NOT_VISIBLE,
            Some(true) => EDGE_ELIGIBLE,
        };
        edge(epoch, at, || format!("draw_index={}", game.draw_index));
        visible == Some(true)
    } else {
        false
    };
    let reader_versions = if eligible {
        super::readers::WalkVersions::enter(epoch, super::readers::WalkTitle {
            section: section.address, descriptor: draw, context: ctx,
            encoder: cursor.encoder, cb: cursor.object,
        }, mapping, producer, &memory)
    } else {
        None
    };
    if eligible && reader_versions.is_none() {
        edge(epoch, EDGE_READERS_UNARMED, String::new);
    }
    let (sampled, sample) = if handover { (false, None) } else { report::select_walk(epoch, eligible) };
    if eligible && !sampled {
        edge(epoch, EDGE_UNSAMPLED, || format!("sample_rate={}", crate::gpu::tune::native_pass_sample()));
    }
    let id = WalkId {
        epoch,
        producer,
        activation: serial(),
    };
    let (inputs, index_cache, stamp, blend_runs, attachments) = if sampled {
        reader.prediction(false, || {
            let index_cache = read_index_cache(&memory, cursor.encoder).get().ok().copied();
            let stamp = RefCell::new(TitleStamp::begin());
            let record = |at, bytes: &mut [u8]| {
                let result = reader.copy(at, bytes);
                if result.is_some() {
                    stamp.borrow_mut().append(at, bytes);
                } else {
                    stamp.borrow_mut().complete = false;
                }
                result
            };
            let inputs = live_inputs(&game, &GameMemory::new(&record), section);
            let blend_runs = read_blend_runs(
                &game, &memory, &inputs.members, section.metadata, section.counts as u16,
                crate::jobidle::image_base,
            );
            let attachments = if inputs.members.get().is_ok_and(|members| !members.is_empty()) {
                read_attachments(&memory, super::ATTACHMENT_TITLE_BASE.load(Acquire), rsp, saved(regs, 5))
            } else {
                AttachmentInputs::UNREADABLE
            };
            (Some(inputs), index_cache, stamp.into_inner(), Some(blend_runs), attachments)
        })
    } else {
        (None, None, TitleStamp::default(), None, AttachmentInputs::UNREADABLE)
    };
    if let Some(inputs) = &inputs {
        edge(epoch, EDGE_INPUTS_READ, || {
            let members = inputs.members.get()
                .map_or_else(|trace| format!("members=unread trace={}", trace.reason), |m| format!("members={}", m.len()));
            format!("{members} stamp_complete={} readers={}", u8::from(stamp.complete), u8::from(reader_versions.is_some()))
        });
    }
    let issues = inputs.as_ref().and_then(|inputs| inputs.members.get().ok())
        .map_or_else(Vec::new, |members| Vec::with_capacity(members.len()));
    let instance_locations = Vec::with_capacity(issues.capacity());
    let calls = Vec::with_capacity(issues.capacity());
    let clip_words = Vec::with_capacity(issues.capacity());
    let oldcore_capture = oldcore_sample.map(|(sample, counters)| OldcoreCapture {
        counters,
        sample, addresses: Vec::with_capacity(super::oldcore::ISSUE_CAP),
    });
    let mut opening = Open {
        id,
        handover,
        invalid_nested: false,
        attempt,
        construction,
        rsp,
        ctx,
        section,
        mask,
        draw,
        reset,
        cursor,
        index_cache,
        reader_versions,
        mapping,
        writer_start,
        inputs,
        attachments,
        stamp,
        blend_runs,
        issues,
        oldcore_capture,
        _instance_active: sampled.then(InstanceActive::begin),
        instance_binding: InstanceBinding::new(),
        instance_locations,
        calls,
        clip_words,
        issues_full: false,
        sample,
        _active: active,
    };
    for slot in book.open_slots(producer) {
        match slot.put(opening) {
            Ok(()) => {
                if !handover && epoch != 0 { report::note_walk(epoch, false); }
                return;
            }
            Err(returned) => opening = returned,
        }
    }
    preseal(&opening.attempt, Reject::Full);
    if let Some(sample) = sample { sample.reject(Reject::Full); }
    book.reject(Reject::Full, 0, 0);
    if window { edge(epoch, EDGE_SLOTS_FULL, || format!("sampled={}", u8::from(sampled))); }
}

pub(crate) extern "sysv64" fn walk_exit_hook(regs: *const u64, _: u32) {
    route(ROUTE_EXIT);
    if GATE.load(Relaxed) & PACKET_WALKS != 0 {
        super::packet::walk_exit(saved(regs, 5));
        if super::packet::only() { return; }
    }
    let order_epoch = super::order::epoch();
    if order_epoch != 0 {
        if let Some(rsp) = saved(regs, 4).checked_add(SAVED_RSP_BIAS + FRAME_BYTES) {
            super::order::leave_walk(order_epoch, rsp);
        }
        if GATE.load(Relaxed) & ACTIVE_WALKS == 0 { return; }
    }
    let _cost = TickPair::start(Group::WalkExit);
    let Some(book) = BOOK.get() else { return };
    book.count(EXITS, 1);
    let timed = _cost.is_some();
    let matching = ExitMeter::start(ExitPhase::Match, timed);
    let Some(producer) = producer() else { return };
    let Some(rsp) = saved(regs, 4).checked_add(SAVED_RSP_BIAS + FRAME_BYTES) else {
        return;
    };
    let open = book
        .open_slots(producer)
        .find_map(|slot| slot.take_if(|scope| scope.id.producer == producer && scope.rsp == rsp));
    drop(matching);
    let Some(mut open) = open else { return };
    if !open.handover && open.id.epoch != 0 { report::note_walk(open.id.epoch, true); }
    let meter = _cost.is_some().then(|| ReadMeter::new(Group::WalkExit));
    // Handover and old-core walks are not a window's typed input.
    let window = if !open.handover && open.oldcore_capture.is_none() { open.id.epoch } else { 0 };
    match close_walk(book, &mut open, meter) {
        Ok(None) => {
            edge(window, EDGE_EXIT_EMPTY, || format!("sampled={}", u8::from(open.inputs.is_some())));
            if let Some(sample) = open.sample { sample.mark(Stage::EmptySpan); }
        }
        Ok(Some(mut closed)) => {
            let _publish = ExitMeter::start(ExitPhase::Publish, timed);
            if let Some(sample) = closed.sample { sample.mark(Stage::NoSubmission); }
            let first = book.closed_next.fetch_add(1, Relaxed) as usize;
            for step in 0..PROBES {
                let slot = (first + step) & (CLOSED_CAP - 1);
                let stale = book.take_closed(slot, |item| item.reset < closed.reset, || {});
                if let Some(sample) = stale.and_then(|stale| stale.sample) {
                    sample.reject(Reject::Cancelled);
                }
                match book.put_closed(slot, closed) {
                    Ok(()) => return,
                    Err(value) => closed = value,
                }
            }
            preseal(&closed.attempt, Reject::Full);
            if let Some(sample) = closed.sample { sample.reject(Reject::Full); }
            book.reject(
                Reject::Full,
                closed.members,
                closed.bytes.end - closed.bytes.start,
            );
        }
        Err(reason) => {
            edge(window, EDGE_EXIT_REFUSED, || {
                format!("reason={} sampled={} mapping={}->{}", reason.name(), u8::from(open.inputs.is_some()),
                    open.mapping, MAP_GEN.load(Acquire))
            });
            if reason != Reject::Cancelled { preseal(&open.attempt, reason); }
            if let Some(sample) = open.sample { sample.reject(reason); }
            book.reject(reason, 0, 0);
        }
    }
}

fn close_walk(book: &Book, open: &mut Open, meter: Option<ReadMeter>) -> Result<Option<Closed>, Reject> {
    let timed = meter.is_some();
    let inputs_meter = ExitMeter::start(ExitPhase::Inputs, timed);
    if open.reset != OPEN_RESET.load(Acquire) {
        return Err(Reject::Cancelled);
    }
    let mapping = MAP_GEN.load(Acquire);
    if mapping != open.mapping && !unsampled_reads_unchanged(book, open, mapping) {
        return Err(Reject::Mapping);
    }
    let reader = WalkMemory::new(book, mapping, meter);
    let end = cursor(open.ctx, &reader).ok_or(Reject::Cursor)?;
    let bytes = open.cursor.span_to(end)?;
    // The command bytes the walk wrote must be untouched since its entry too. The closed span keeps the entry
    // generation (`Closed::mapping`), so sealing and settlement judge the whole interval, not only the part after exit.
    if mapping != open.mapping && !book.mappings_unchanged(open.mapping, mapping, std::slice::from_ref(&bytes)) {
        return Err(Reject::Mapping);
    }
    if let Some(capture) = &mut open.oldcore_capture {
        capture.counters.issue_peak(capture.addresses.len());
        capture.addresses.sort_unstable();
        capture.addresses.dedup();
        let valid = capture.addresses.partition_point(|at| at.checked_add(20).is_some_and(|end| end <= bytes.end));
        if valid == 0 { return Ok(None); }
        return Ok(Some(Closed {
            id: open.id, attempt: None, construction: None, bytes, predicted: None,
            reader_capture: false, reader_lifetime: None, sample: None,
            oldcore_issues: Some(super::oldcore::Issues::new(open.id.epoch, capture.sample, capture.addresses[..valid].iter().copied(), capture.counters.clone())),
            issues: Vec::new(), issues_full: false, members: valid as u64,
            edited: false, data: DataRanges::default(), writer_start: open.writer_start,
            mapping, reset: open.reset, fam2: None,
        }));
    }
    if open.handover {
        if open.invalid_nested { return Err(Reject::Overlap); }
        if bytes.is_empty() { return Ok(None); }
        let construction = open.construction.filter(|&(id, stamp)| handover::unsubmitted(id, stamp)).ok_or(Reject::Grow)?;
        return Ok(Some(Closed {
            id: open.id,
            attempt: open.attempt.take(),
            construction: Some(construction),
            bytes,
            predicted: None,
            reader_capture: false, reader_lifetime: None,
            sample: None,
            issues: Vec::new(),
            oldcore_issues: None,
            issues_full: false,
            members: 0,
            edited: false,
            data: DataRanges::default(),
            writer_start: open.writer_start,
            mapping,
            reset: open.reset,
            fam2: None,
        }));
    }
    let address = open.section.address;
    let section = SectionWords::read(address, &reader).ok_or(Reject::Section)?;
    open.section.agrees(section)?;
    let read = |at, bytes: &mut [u8]| reader.copy(at, bytes);
    let memory = GameMemory::new(&read);
    let game =
        GameScope::single_mask_kind_zero(address, open.mask, open.draw, open.ctx, &memory)
            .ok_or(Reject::ReadChanged)?;
    let (members, empty, visible) = match &open.inputs {
        Some(inputs) => {
            let unchanged = reader.prediction(true, || {
                game.draw_index == inputs.draw_index && open.stamp.complete && open.stamp.unchanged(&read)
            });
            if game.draw_index != inputs.draw_index
                || (!unchanged && !reader.prediction(false, || *inputs == live_inputs(&game, &memory, section)))
            {
                return Err(Reject::ReadChanged);
            }
            (
                inputs.members.get().map_or(0, |items| items.len() as u64),
                matches!(inputs.indirect_base, GameField::Read(None)),
                inputs.mask_words.get().is_ok_and(|words| words.iter().any(|&word| word != 0)),
            )
        }
        None => count_candidates(&game, &memory, (section.counts >> 32) as u16, section.metadata)
            .map_or((0, false, false), |(members, empty)| (members, empty, !empty)),
    };
    book.count(CANDIDATES, members);
    if visible {
        book.count(VISIBLE, 1);
    }
    drop(inputs_meter);
    if bytes.is_empty() {
        if empty {
            book.count(EMPTY, 1);
        }
        return Ok(None);
    }
    let inputs = open.inputs.as_ref().filter(|_| witnesses_active());
    // Where a closing window walk's typed inputs stop before the direct observer, each named once per window.
    let epoch = open.id.epoch;
    match (open.inputs.is_some(), inputs.is_some()) {
        (false, _) => edge(epoch, EDGE_EXIT_UNSAMPLED, || {
            format!("members={members} bytes={} mapping={}->{mapping}", bytes.end - bytes.start, open.mapping)
        }),
        (true, false) => edge(epoch, EDGE_INPUTS_DROPPED, || "reason=witnesses_off".to_owned()),
        (true, true) if open.reader_versions.is_none() => edge(epoch, EDGE_VERSIONS_MISSING, String::new),
        (true, true) => if writer::seen(epoch) {
            edge(epoch, EDGE_WRITER_ORDER, || writer::render(epoch).unwrap_or_default());
        },
    }
    let mut edited = false;
    let mut data = DataRanges::default();
    let mut writer_start = open.writer_start;
    if inputs.is_some() {
        let _writers = ExitMeter::start(ExitPhase::Writers, timed);
        let _witness = TickPair::start(Group::WitnessExit);
        let end = book.writer_next.load(Acquire);
        edited = book.scan_writers(writer_start, end, &bytes, Some(&mut data))
            .result(open.id.epoch, WriterSite::Exit)?;
        writer_start = end;
    }
    let predicted = inputs.map(|inputs| {
        cost::note_predict_members(members);
        let verified_cache = reader.prediction(true, || open.index_cache.filter(|start| {
            read_index_cache(&memory, end.encoder)
                .get()
                .is_ok_and(|finish| start.force == finish.force)
        }));
        // Reader failures do not alter the walk's admission or join.
        let blend_runs = open.blend_runs.take().map(|entry| {
            let exit = reader.prediction(true, || read_blend_runs(
                &game, &memory, &inputs.members, section.metadata, section.counts as u16,
                crate::jobidle::image_base,
            ));
            if entry == exit {
                entry
            } else {
                GameField::Unreadable(TraceId { reason: "blend_source_changed", next_rva: 0xa84e2f })
            }
        });
        reader.prediction(false, || {
            let mut predicted = predict_with_projection(
                inputs, &GameMaps, verified_cache, &open.instance_locations,
                WalkVersions::project_members(open.reader_versions.as_ref()),
            )
                .with_blend_runs(blend_runs);
            predicted.attachments = open.attachments;
            predicted
        })
    });
    // The direct member and run input, from the title's own issue and root calls, the reaching
    // index and A10's frozen records. It is checked and counted only; the walk's packets keep
    // their existing owner.
    if let (Some(inputs), Some(versions)) = (inputs, open.reader_versions.as_ref()) {
        let listed = inputs.members.get().ok();
        let observed = super::direct::members::observe(
            versions.title(), versions.issue_readings(), versions.rows_dropped(), open.issues_full,
            &open.calls, &open.instance_locations,
            |bit| listed?.iter().find(|member| member.visible.bit == bit).map(|member| member.run),
            versions.issue_runs(), mapping,
            |run| inputs.runs.get(usize::from(run))?.material.get().ok().map(|material| material.ordinal),
            // Each run's root slot bytes and material, read at the title's root call and read again
            // here. The prepared walk becomes the typed walk with the members' reader projections
            // and is checked as the recorder will; it still records nothing.
            versions.issue_records(), super::readers::take_root_record, &read,
            |prepared| {
                let technique = open.ctx.checked_add(0x138).and_then(|at| {
                    let mut bytes = [0; 4];
                    read(at, &mut bytes).map(|_| i32::from_le_bytes(bytes) as u32)
                }).ok_or(TraceId { reason: "technique", next_rva: 0xa84dea });
                // The issue calls' clip words, under the title image check of the clip writers. The
                // writer hooks' window proof has no route to this walk yet, so they stay unproved.
                let clip = super::direct::members::ClipEvidence::from_issues(
                    &open.clip_words, super::readers::registry().and_then(|registry| registry.clip_image),
                    Err(super::direct::members::CLIP_WINDOW_UNROUTED),
                );
                let close = super::direct::members::WalkClose::shadow(
                    versions.title(), open.mask, game.draw_index, versions.receipt(), technique,
                ).with_clip(clip).with_restart(restart_evidence());
                let readers = ClosedReaders::new(predicted.as_ref());
                let typed = if super::shadow_requested() && crate::gpu::native_frame::selected() {
                    // Use only this walk's checked, still-live byte range. No packet is consumed
                    // by the observer. The reader independently judges the claim when it arrives.
                    super::direct::members::typed_walk_with(prepared, close, &readers, |walk| {
                        let bridged = super::direct::bridge::close_walk(walk, bytes.clone(), &read);
                        edge(epoch, EDGE_BRIDGE, || match &bridged {
                            Ok(()) => format!("result=claimed members={}", walk.members.len()),
                            Err(reason) => not_owned(reason),
                        });
                    })
                } else {
                    super::direct::members::typed_walk(prepared, close, &readers)
                };
                edge(epoch, EDGE_TYPED, || match &typed {
                    Ok(members) => format!("result=derived members={members} checked={}", u8::from(prepared.checked)),
                    Err(reason) => format!("{} checked={}", not_owned(reason), u8::from(prepared.checked)),
                });
            },
        );
        edge(epoch, EDGE_OBSERVED, || match &observed {
            Ok(members) => format!("result=members_checked members={members}"),
            Err(reason) => not_owned(reason),
        });
    }
    // This is title identity for the witness summary. It never goes into
    // prediction. The technique is the walk context's material selector.
    let run_members = inputs.and_then(|inputs| {
        let mut bytes = [0; 4];
        read(open.ctx.checked_add(0x138)?, &mut bytes)?;
        super::runs::title_members(inputs, i32::from_le_bytes(bytes))
    });
    Ok(Some(Closed {
        id: open.id,
        construction: None,
        attempt: None,
        bytes,
        predicted: predicted.map(|walk| ClosedPrediction { walk, run_members }),
        reader_capture: open.reader_versions.is_some(),
        reader_lifetime: open.reader_versions.as_ref().and_then(WalkVersions::lifetime),
        sample: open.sample,
        issues: std::mem::take(&mut open.issues),
        oldcore_issues: None,
        issues_full: open.issues_full,
        members,
        edited,
        data,
        writer_start,
        // The entry generation: equal to `mapping` unless an unsampled walk proved the change unrelated.
        mapping: open.mapping,
        reset: open.reset,
        fam2: None,
    }))
}

/// The walk's reader projections at its close, by member bit, for the typed walk.
struct ClosedReaders<'p> {
    by_bit: Vec<Option<&'p Projection>>,
}

fn reader_fields() -> &'static [&'static super::readers::Field] {
    static FIELDS: OnceLock<Vec<&'static super::readers::Field>> = OnceLock::new();
    FIELDS.get_or_init(|| super::readers::fields().collect())
}

impl<'p> ClosedReaders<'p> {
    fn new(predicted: Option<&'p PredictedWalk<Option<Projection>>>) -> Self {
        let members = predicted.and_then(|walk| walk.members().get().ok()).map_or(&[][..], Vec::as_slice);
        let mut by_bit = vec![None; members.iter().map(|m| usize::from(m.bit()) + 1).max().unwrap_or(0)];
        for m in members {
            by_bit[usize::from(m.bit())] = m.reader.as_ref();
        }
        Self { by_bit }
    }
}

impl super::direct::members::Readers for ClosedReaders<'_> {
    fn field(&self, name: &'static str) -> Option<usize> {
        reader_fields().iter().position(|field| field.name == name && field.slot.is_none() && field.face.is_none())
    }

    fn value(&self, bit: u16, field: usize) -> GameField<super::readers::Value> {
        let Some(&at) = reader_fields().get(field) else {
            return GameField::Unreadable(TraceId { reason: "reader_field_absent", next_rva: 0xad8bc0 });
        };
        match self.by_bit.get(usize::from(bit)).copied().flatten() {
            Some(projection) => projection.value(field, at),
            None => GameField::Unreadable(TraceId { reason: "no_reader_snapshot", next_rva: at.next_rva }),
        }
    }
}

fn intersects(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

#[inline(always)]
pub(crate) fn sealing_active(queue: u32, entries: u32) -> bool {
    if queue != crate::gpu::GFX { return false; }
    let gate = GATE.load(Relaxed);
    if gate & PACKET_WALKS != 0 && super::packet::only() { return false; }
    if gate & (ADMISSION | ACTIVE_WALKS) == 0 {
        return false;
    }
    if entries > MAX_SUBMIT_ENTRIES {
        // The skipped submission can consume bytes from an open or closed walk.
        reset();
        if let Some(book) = BOOK.get() {
            book.reject(Reject::Full, 0, 0);
        }
        return false;
    }
    CLOSED_PENDING.load(Acquire) != 0
}

pub(super) fn accepted_extents(buffers: &[(u64, u32)], entries: &[SubmitEntry]) -> Vec<(usize, u32, Range<u64>)> {
    entries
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
        .collect()
}

pub(in crate::gpu) fn prepare_submission(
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
    let _cost = TickPair::start(Group::SealSubmit);
    let reset = OPEN_RESET.load(Acquire);
    let mapping = MAP_GEN.load(Acquire);
    let accepted = accepted_extents(buffers, entries);
    let mut spans = Vec::new();
    let writer_end = book.writer_next.load(Acquire);
    let mut contention = false;
    let reader_epoch = super::readers::capture_epoch();
    let mut reader_lifetimes = (reader_epoch != 0).then(|| [None; MAX_SUBMIT_ENTRIES as usize]);
    let mut ambiguous_lifetime = 0u64;
    for slot in book.occupied_slots() {
        let Some(mut walk) = book.take_closed(slot, |closed| {
            closed.reset < reset
                || (closed.reset == reset && accepted
                    .iter()
                    .any(|(_, _, range)| intersects(range, &closed.bytes)))
        }, || contention = true) else {
            continue;
        };
        let members = walk.members;
        let bytes = walk.bytes.end - walk.bytes.start;
        let reject = |reason| {
            // The second family keeps its own counts and leaves these rows alone.
            if let Some(record) = &walk.fam2 {
                record.rejected();
                return;
            }
            if reason != Reject::Cancelled { preseal(&walk.attempt, reason); }
            if let Some(sample) = walk.sample { sample.reject(reason); }
            book.reject(reason, members, bytes);
        };
        if walk.reset != reset {
            reject(Reject::Cancelled);
            continue;
        }
        if !book.mappings_unchanged(walk.mapping, mapping, std::slice::from_ref(&walk.bytes)) {
            reject(Reject::Mapping);
            continue;
        }
        let mut hits = accepted
            .iter()
            .filter(|(_, _, range)| intersects(range, &walk.bytes));
        let Some((i, original, range)) = hits.next() else {
            reject(Reject::Unmatched);
            continue;
        };
        if hits.next().is_some() || walk.bytes.start < range.start || walk.bytes.end > range.end {
            reject(Reject::Overlap);
            continue;
        }
        if let Some(lifetime) = walk.reader_lifetime
            && lifetime.epoch == reader_epoch
            && let Some(lifetimes) = &mut reader_lifetimes
        {
            let slot = &mut lifetimes[*i];
            if slot.is_some_and(|current| current != lifetime) {
                ambiguous_lifetime |= 1u64 << *i;
            }
            *slot = Some(lifetime);
        }
        if let Some((id, stamp)) = walk.construction {
            if !id.contains_submission(range) || !handover::unsubmitted(id, stamp) {
                reject(Reject::Grow);
                continue;
            }
            spans.push(Sealed {
                original_ordinal: *original, accepted_ordinal: *i as u32,
                accepted: range.clone(), edited: false, writer_end, walk, digest: None,
            });
            continue;
        }
        let sampled = walk.predicted.is_some();
        let _witness_cost = sampled.then(|| TickPair::start(Group::WitnessSeal)).flatten();
        let scan = if walk.fam2.is_some() || walk.id.epoch == 0 || walk.oldcore_issues.is_some() {
            // Family 2 draw counts and out-of-window faults only need the byte range.
            Ok(false)
        } else {
            book.scan_writers(
                walk.writer_start, writer_end, &walk.bytes, sampled.then_some(&mut walk.data),
            ).result(walk.id.epoch, WriterSite::Seal)
        };
        let edited = match scan {
            Ok(edited) => walk.edited || edited,
            Err(reason) => {
                reject(reason);
                continue;
            }
        };
        drop(_witness_cost);
        if let Some(predicted) = &mut walk.predicted {
            let meter = _cost.is_some().then(|| ReadMeter::new(Group::SealSubmit));
            let reader = WalkMemory::new(book, mapping, meter);
            let read = |at, bytes: &mut [u8]| reader.copy(at, bytes);
            reader.prediction(false, || predicted.read_submitted_arguments(&GameMemory::new(&read)));
            drop(reader);
            let _witness_cost = TickPair::start(Group::WitnessSeal);
            snapshot_submitted_data(book, &walk.data, walk.bytes.start, mapping, _cost.is_some(), walk.sample);
            // The join needs the range and the title prediction, not raw data.
            walk.data = DataRanges::default();
        }
        spans.push(Sealed {
            original_ordinal: *original,
            accepted_ordinal: *i as u32,
            accepted: range.clone(),
            edited,
            writer_end,
            walk,
            digest: None,
        });
    }
    for (index, lifetime) in reader_lifetimes.into_iter().flatten().enumerate() {
        if let Some(lifetime) = lifetime && ambiguous_lifetime & (1 << index) == 0 {
            let _cost = cost::reader::PhaseTimer::start(cost::reader::Phase::Retire, lifetime.epoch);
            super::readers::retire(lifetime);
        }
    }
    // An occupied slot may have overlapped this submit while another thread
    // held it. Invalidate the generation before any address can be reused.
    if contention {
        let _ = OPEN_RESET.compare_exchange(reset, reset + 1, AcqRel, Relaxed);
        book.reject(Reject::WriterGap, 0, 0);
    }
    if reset != OPEN_RESET.load(Acquire) {
        for span in spans {
            if let Some(record) = &span.walk.fam2 {
                record.rejected();
                continue;
            }
            if let Some(sample) = span.walk.sample { sample.reject(Reject::Cancelled); }
            book.reject(Reject::Cancelled, span.walk.members, span.walk.bytes.end - span.walk.bytes.start);
        }
        return Vec::new();
    }
    // The first family settles alone, so its outcome is the same as before
    // the second family existed. The second family joins the list afterwards.
    let (extra, mut spans): (Vec<_>, Vec<_>) = spans.into_iter().partition(|span| span.walk.fam2.is_some());
    spans.sort_unstable_by_key(|span| (span.accepted_ordinal, span.walk.bytes.start));
    let mut flags = exclusive_spans(&spans).into_iter();
    spans.retain(|span| {
        let keep = flags.next().unwrap_or(false);
        if !keep {
            preseal(&span.walk.attempt, Reject::Overlap);
            if let Some(sample) = span.walk.sample { sample.reject(Reject::Overlap); }
            book.reject(
                Reject::Overlap,
                span.walk.members,
                span.walk.bytes.end - span.walk.bytes.start,
            );
        }
        keep
    });
    for span in &spans {
        if let Some(sample) = span.walk.sample { sample.mark(Stage::NoExecution); }
    }
    let field_scopes = spans.iter().filter(|span| span.edited).count();
    book.count(SEALED, spans.iter().filter(|span| span.walk.construction.is_none()).count() as u64);
    book.count(FIELD_SCOPES, field_scopes as u64);
    fam2::merge(&mut spans, extra);
    spans
}

pub(super) fn exclusive_spans(spans: &[Sealed]) -> Vec<bool> {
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
    exclusive
}

#[cfg(test)]
pub(super) fn fixture_exposure_refused(range: Range<u64>) -> bool {
    let book = Book::new();
    let before = book.writer_next.load(Relaxed);
    note_exposure(&book, range.start, None, WriterKind::PayloadAddress);
    book.scan_writers(before, book.writer_next.load(Relaxed), &range, None).error == Some(Reject::LateFill)
}

#[cfg(test)]
pub(super) fn fixture_marker(original: u32, ordinal: u32, accepted: Range<u64>, bytes: Range<u64>,
    digest: handover::Digest, attempt: Option<handover::Attempt>,
) -> Sealed {
    Sealed {
        original_ordinal: original, accepted_ordinal: ordinal, accepted, edited: false, writer_end: 0,
        digest: Some(digest),
        walk: Closed {
            id: WalkId { epoch: 0, producer: 2, activation: serial() }, attempt, bytes,
            construction: None, predicted: None, reader_capture: false, reader_lifetime: None, sample: None, issues: Vec::new(),
            oldcore_issues: None,
            issues_full: false, members: 0, edited: false, data: DataRanges::default(),
            writer_start: 0, mapping: 0, reset: 0, fam2: None,
        },
    }
}

// The queue assigns its sequence under the existing enqueue guard. The
// expensive walk preparation stays outside that guard.
pub(in crate::gpu) fn seal_submission(
    queue: u32, sequence: u64, buffers: &[(u64, u32)], attempt: Option<super::order::Attempt>,
) -> Option<super::order::Accepted> {
    super::order::accept(attempt?, queue, sequence, buffers)
}

pub(in crate::gpu) fn finalize_submission(spans: &mut Vec<Sealed>) {
    let generation = capture_generation();
    spans.retain_mut(|span| {
        let Some((id, stamp)) = span.walk.construction else { return true; };
        if span.walk.reset != generation { return false; }
        let mapping = MAP_GEN.load(Acquire);
        let counts = span.walk.attempt.as_ref().map(handover::Attempt::seal_hash);
        span.digest = handover::Digest::seal(id, stamp, span.walk.bytes.clone(), mapping, counts).ok();
        if span.walk.reset != capture_generation() { return false; }
        if span.digest.is_none() { preseal(&span.walk.attempt, Reject::Mapping); }
        span.digest.is_some()
    });
}

fn handover_reason(reason: Reject) -> handover::Refusal {
    match reason {
        Reject::Overlap => handover::Refusal::Nesting,
        _ => handover::Refusal::NoSeal,
    }
}

fn preseal(attempt: &Option<handover::Attempt>, reason: Reject) {
    if let Some(attempt) = attempt {
        attempt.preseal(handover_reason(reason));
    }
}

pub(super) fn mapping_unchanged(old: u64, range: Range<u64>) -> bool {
    BOOK.get().is_some_and(|book| {
        book.mappings_unchanged(old, MAP_GEN.load(Acquire), &[range])
    })
}

pub(super) fn check_settled_writers(span: &Sealed) -> Result<(), Reject> {
    check_settled_writers_in(BOOK.get().ok_or(Reject::WriterGap)?, span)
}

fn check_settled_writers_in(book: &Book, span: &Sealed) -> Result<(), Reject> {
    let walk = &span.walk;
    if walk.reset != OPEN_RESET.load(Acquire) {
        return Err(Reject::Cancelled);
    }
    if !book.mappings_unchanged(walk.mapping, MAP_GEN.load(Acquire), std::slice::from_ref(&walk.bytes)) {
        return Err(Reject::Mapping);
    }
    book.scan_writers(span.writer_end, book.writer_next.load(Acquire), &walk.bytes, None)
        .result(walk.id.epoch, WriterSite::Settlement)?;
    Ok(())
}

pub(super) fn capture_counts(fam2_enabled: bool) -> [u64; COUNTERS] {
    BOOK.get().map_or([0; COUNTERS], |book| {
        std::array::from_fn(|i| {
            if i < FAM2_BASE {
                book.counts[i].load(Relaxed)
            } else if fam2_enabled {
                fam2::load(i - FAM2_BASE)
            } else {
                0
            }
        })
    })
}

pub(super) fn rejected_rows() -> impl Iterator<Item = (&'static str, usize)> {
    Reject::ALL
        .into_iter()
        .map(|reason| (reason.name(), REJECT_BASE + 3 * reason as usize))
}

#[derive(Clone)]
pub(in crate::gpu) struct Invocation {
    pub(in crate::gpu) submitted: std::sync::Arc<Submitted>,
    pub(in crate::gpu) ordinal: u32,
    pub(in crate::gpu) number: u64,
    pub(in crate::gpu) replay: u64,
    pub(in crate::gpu) evidence: Option<std::sync::Arc<super::witness::Execution>>,
    start: u64,
}

impl Invocation {
    pub(super) fn oldcore_issue(&self, at: u64, epoch: u64) -> Option<(&std::sync::Arc<super::oldcore::Issues>, usize)> {
        if at < self.start { return None; }
        let end = at.checked_add(20)?;
        let spans = &self.submitted.spans;
        let i = spans.partition_point(|span| (span.accepted_ordinal, span.walk.bytes.start) <= (self.ordinal, at)).checked_sub(1)?;
        let span = &spans[i];
        if span.accepted_ordinal != self.ordinal || span.walk.id.epoch != epoch
            || !span.accepted.contains(&at) || end > span.accepted.end || end > span.walk.bytes.end
        {
            return None;
        }
        let seen_gen = MAP_GEN.load(Acquire);
        if span.walk.mapping != seen_gen {
            if let Some(issues) = &span.walk.oldcore_issues
                && issues.lookup_armed() && span.walk.reset == OPEN_RESET.load(Acquire)
            {
                let source = super::oldcore::LookupSource {
                    submission: self.submitted.sequence,
                    ordinal: self.ordinal,
                    saved_gen: span.walk.mapping,
                };
                issues.note_map_refusal(at, source, seen_gen);
            }
            return None;
        }
        if span.walk.reset != OPEN_RESET.load(Acquire) {
            return None;
        }
        let issues = span.walk.oldcore_issues.as_ref()?;
        Some((issues, issues.find(at)?))
    }

    fn begin(
        submitted: &std::sync::Arc<Submitted>,
        ordinal: usize,
        start: u64,
        replay: bool,
    ) -> Option<Self> {
        let ordinal = u32::try_from(ordinal).ok()?;
        let spans = &submitted.spans;
        let first = spans.partition_point(|span| span.accepted_ordinal < ordinal);
        let end = spans.partition_point(|span| span.accepted_ordinal <= ordinal);
        let spans = &spans[first..end];
        if submitted.sequence == 0 || spans.iter().all(|span| span.digest.is_some()) {
            return None;
        }
        let number = serial();
        for span in spans {
            if let Some(record) = &span.walk.fam2 && start <= span.walk.bytes.start {
                record.seen(number);
            }
        }
        let evidence = (witnesses_active() && spans.iter().any(|span| span.walk.predicted.is_some()))
            .then(|| {
                let _cost = TickPair::start(Group::OriginReceipt);
                for span in spans {
                    if span.walk.predicted.is_some() && start <= span.walk.bytes.start {
                        if let Some(sample) = span.walk.sample { sample.mark(Stage::PendingSettlement); }
                    }
                }
                let issues = spans.iter().filter(|span| start <= span.walk.bytes.start)
                    .filter_map(|span| span.walk.predicted.as_ref()?.members().get().ok())
                    .map(|members| members.len()).sum();
                std::sync::Arc::new(super::witness::Execution::new(submitted.clone(), ordinal, start, issues, replay))
            });
        Some(Self {
            submitted: submitted.clone(),
            ordinal,
            number,
            replay: if replay { number } else { 0 },
            evidence,
            start,
        })
    }

    pub(in crate::gpu) fn order_receipt(&self, token: super::order::Token) -> Option<super::order::Receipt> {
        self.submitted.order?.occurrence(self.ordinal, self.start, self.replay != 0)?.receipt(token)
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

#[cfg(test)]
pub(super) fn oldcore_fixture_origin(epoch: u64, at: u64, sample: usize, counters: std::sync::Arc<super::oldcore::Counters>) -> Invocation {
    oldcore_fixture_walk(epoch, &[at], sample, counters)
}

#[cfg(test)]
pub(super) fn oldcore_fixture_walk(epoch: u64, addresses: &[u64], sample: usize, counters: std::sync::Arc<super::oldcore::Counters>) -> Invocation {
    let at = addresses[0];
    let bytes = at..addresses.last().unwrap() + 20;
    let span = Sealed {
        original_ordinal: 0, accepted_ordinal: 0, accepted: bytes.clone(), edited: false,
        writer_end: 0, digest: None,
        walk: Closed {
            id: WalkId { epoch, producer: 2, activation: serial() },
            bytes, attempt: None, construction: None, predicted: None,
            reader_capture: false, reader_lifetime: None, sample: None, issues: Vec::new(),
            oldcore_issues: Some(super::oldcore::Issues::new(epoch, sample, addresses.iter().copied(), counters)),
            issues_full: false, members: addresses.len() as u64, edited: false, data: DataRanges::default(), writer_start: 0,
            mapping: MAP_GEN.load(Acquire), reset: OPEN_RESET.load(Acquire), fam2: None,
        },
    };
    let submitted = std::sync::Arc::new(Submitted {
        queue: crate::gpu::GFX, sequence: 1, order: None,
        spans: Box::new([span]), entries: Box::new([]),
    });
    Invocation::begin(&submitted, 0, at, false).unwrap()
}

#[cfg(test)]
pub(super) fn edited_fixture_origin(predicted: PredictedWalk<Option<Projection>>) -> Invocation {
    let book = Book::new();
    let bytes = 0x1000..0x1014;
    let writer_end = book.writer_next.load(Relaxed);
    let walk = Closed {
        construction: None,
        attempt: None,
        id: WalkId { epoch: 0, producer: 2, activation: 3 },
        bytes: bytes.clone(),
        predicted: Some(ClosedPrediction { walk: predicted, run_members: None }),
        reader_capture: false, reader_lifetime: None,
        sample: None,
        issues: vec![Issue { bit: 0, packet: bytes.start, order: None }],
        oldcore_issues: None,
        issues_full: false,
        members: 1,
        edited: false,
        data: DataRanges::default(),
        writer_start: writer_end,
        mapping: MAP_GEN.load(Acquire),
        reset: OPEN_RESET.load(Acquire),
        fam2: None,
    };
    let span = Sealed {
        original_ordinal: 1,
        accepted_ordinal: 0,
        accepted: bytes,
        edited: true,
        writer_end,
        walk,
        digest: None,
    };
    book.writer(0x1008, 0x100c, WriterKind::RegCount);
    check_settled_writers_in(&book, &span).unwrap();
    let submitted = std::sync::Arc::new(Submitted {
        queue: crate::gpu::GFX,
        sequence: 1,
        order: None,
        spans: Box::new([span]),
        entries: Box::new([]),
    });
    Invocation::begin(&submitted, 0, 0x1000, false).unwrap()
}

thread_local! {
    static INVOCATION: std::cell::RefCell<Option<Invocation>> = const { std::cell::RefCell::new(None) };
}

static LIVE_ORIGINS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn origins_active() -> bool {
    LIVE_ORIGINS.load(Relaxed) != 0
}

/// Shares the established byte-range origin with the witness transport.
pub(in crate::gpu) fn count_decoded(at: u64, words: u64, draw: bool) {
    if !origins_active() {
        return;
    }
    INVOCATION.with(|slot| {
        let current = slot.borrow();
        let Some(invocation) = current.as_ref() else { return };
        let _cost = TickPair::start(Group::FamilyDecode);
        let Some(index) = invocation.span_index(at, words) else { return };
        let walk = &invocation.submitted.spans[index].walk;
        let epoch = walk.id.epoch;
        if let Some(record) = &walk.fam2 {
            if draw {
                fam2::note_draw(record, invocation.number, report::scored_epoch() == Some(epoch), at);
            }
            return;
        }
        if report::scored_epoch() == Some(epoch) {
            report::note_family_decode(draw);
        }
    });
}

/// Test-only broken shadow (`npass fault_shadow 1`): true when this decoded
/// draw lies in a first-family span. Only scored skips enter the counter.
/// One relaxed load when the switch is 0.
#[inline]
pub(in crate::gpu) fn fault_skip(at: u64, words: u64) -> bool {
    if !super::fault::armed() || crate::gpu::tune::native_pass() == 0 || !origins_active() {
        return false;
    }
    INVOCATION.with(|slot| {
        let current = slot.borrow();
        let Some(invocation) = current.as_ref() else { return false };
        let Some(index) = invocation.span_index(at, words) else { return false };
        let walk = &invocation.submitted.spans[index].walk;
        if walk.fam2.is_some() {
            return false;
        }
        if report::scored_epoch() == Some(walk.id.epoch) {
            super::fault::note_skipped();
        }
        true
    })
}

pub(in crate::gpu) struct OriginGuard {
    prior: Option<Invocation>,
    counted: bool,
}

impl OriginGuard {
    fn enter(invocation: Option<Invocation>) -> Self {
        let counted = invocation.is_some();
        if counted {
            LIVE_ORIGINS.fetch_add(1, Relaxed);
        }
        Self { prior: INVOCATION.with(|slot| slot.replace(invocation)), counted }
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
        if !origins_active() {
            return None;
        }
        INVOCATION.with(|slot| slot.replace(None).map(|prior| Self { prior: Some(prior), counted: false }))
    }
}

impl Drop for OriginGuard {
    fn drop(&mut self) {
        super::oldcore::flush();
        INVOCATION.with(|slot| {
            slot.replace(self.prior.take());
        });
        if self.counted {
            LIVE_ORIGINS.fetch_sub(1, Relaxed);
        }
    }
}

pub(in crate::gpu) fn current_origin() -> Option<Invocation> {
    if !origins_active() {
        return None;
    }
    INVOCATION.with(|slot| slot.borrow().clone())
}

pub(super) fn with_pricing_origin<T>(inspect: impl FnOnce(&Invocation) -> Option<T>) -> Option<T> {
    INVOCATION.with(|slot| inspect(slot.borrow().as_ref()?))
}

pub(super) fn packet_origin(at: u64, words: u64) -> Option<(Invocation, usize)> {
    INVOCATION.with(|slot| {
        let current = slot.borrow();
        let invocation = current.as_ref()?;
        invocation.evidence.as_ref()?;
        let index = invocation.span_index(at, words)?;
        invocation.submitted.spans[index].walk.predicted.as_ref()?;
        Some((invocation.clone(), index))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_closing_walk_routes_restart_evidence_that_proves_nothing_it_never_saw() {
        use super::super::direct::members::{RestartEvidence, RESTART_WINDOW_UNROUTED};
        // Positive: the production close carries restart evidence, and it is the unwritten,
        // unrouted state: no image check and no hook window, so no word is read from it.
        assert_eq!(restart_evidence(), RestartEvidence::unwritten(None, Err(RESTART_WINDOW_UNROUTED)));
        // Negative: it is neither a proved word nor a proved unwritten queue, and an image check
        // alone (still without a window) would not make it one.
        assert_ne!(restart_evidence(), RestartEvidence::from_issues(&[Ok(0)], Some(true), Ok(())));
        assert_ne!(restart_evidence(), RestartEvidence::unwritten(Some(true), Ok(())));
        // Source control: the close attaches it beside the clip word, and no word is invented.
        let source = include_str!("span.rs").replace('\r', "");
        let production = source.split_once("\nmod tests {").unwrap().0;
        assert!(production.contains(".with_clip(clip).with_restart(restart_evidence())"));
        assert!(!production.contains("RestartEvidence::from_issues(&["));
    }

    #[test]
    fn title_stamp_rechecks_the_exact_captured_bytes() {
        let mut stamp = TitleStamp::begin();
        stamp.append(0x100, &[1, 2]);
        stamp.append(0x200, &[3, 4, 5]);
        let check = |last| stamp.unchanged(&|address, out| {
            match address {
                0x100 => out.copy_from_slice(&[1, 2]),
                0x200 => out.copy_from_slice(&[3, 4, last]),
                _ => return None,
            }
            Some(())
        });
        assert!(check(5));
        assert!(!check(6));
        assert!(!stamp.unchanged(&|_, _| None));
    }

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
    fn live_cursor_bounds_must_match() {
        let start = Cursor::checked(1, 2, [0x1000, 0x2000, 0x1800, 0x1900]).unwrap();
        let end = Cursor::checked(1, 2, [0x1000, 0x2000, 0x1830, 0x1900]).unwrap();
        assert_eq!(start.span_to(end), Ok(0x1800..0x1830));
        assert_eq!(start.span_to(Cursor { top: 0x2100, ..end }), Err(Reject::Grow));
        assert_eq!(start.span_to(Cursor { bottom: 0x1100, ..end }), Err(Reject::Grow));
        assert_eq!(start.span_to(Cursor { object: 3, ..end }), Err(Reject::Grow));
        assert_eq!(end.span_to(start), Err(Reject::CursorChanged));
    }

    #[test]
    fn section_requires_two_sightings_after_each_change() {
        let book = Book::new();
        let start = SectionWords { address: 0x1000, metadata: 0x2000, counts: 4 };
        assert_eq!(book.section_seen(start, 1), Err(Reject::Section));
        assert_eq!(book.section_seen(start, 1), Ok(()));
        let metadata = SectionWords { metadata: 0x3000, ..start };
        assert_eq!(book.section_seen(metadata, 1), Err(Reject::SectionChanged));
        assert_eq!(book.section_seen(metadata, 1), Ok(()));
        let counts = SectionWords { counts: 5, ..metadata };
        assert_eq!(metadata.agrees(counts), Err(Reject::SectionChanged));
        assert_eq!(counts.agrees(counts), Ok(()));
        assert_eq!(book.section_seen(counts, 1), Err(Reject::SectionChanged));
        assert_eq!(book.section_seen(counts, 1), Ok(()));
    }

    fn seed_map(book: &Book, generation: u64, range: Range<u64>) {
        assert!(book.maps[generation as usize & (MAP_CAP - 1)].store(0, [generation, range.start, range.end]));
    }

    #[test]
    fn an_unsampled_walk_survives_a_remap_elsewhere_but_not_one_under_what_it_read() {
        let cursor = Cursor::checked(0x5000, 0x6000, [0x7000, 0x8000, 0x7800, 0x7900]).unwrap();
        let reads = unsampled_reads(0x1000, 0x2000, 0x3000, &cursor).unwrap();
        assert_eq!(reads[0], 0x1000..0x1066);
        assert_eq!(reads[1], 0x2020..0x2028);
        assert_eq!(reads[4], 0x6000..0x6020);
        // Positive: generation 11 remapped a range none of the walk's reads touch.
        let book = Book::new();
        seed_map(&book, 11, 0x9_0000..0x9_1000);
        assert!(book.mappings_unchanged(10, 11, &reads));
        assert!(book.mappings_unchanged(11, 11, &reads));
        // Negative: a remap inside any one read range refuses.
        for (i, range) in reads.iter().enumerate() {
            let book = Book::new();
            seed_map(&book, 11, range.start + 1..range.start + 2);
            assert!(!book.mappings_unchanged(10, 11, &reads), "read {i}");
        }
        // Negative: a change log that does not reach back to the entry cannot say the range was left alone.
        assert!(!Book::new().mappings_unchanged(10, 11, &reads));
        // Negative: a range past the address space names no reads.
        assert!(unsampled_reads(u64::MAX - 8, 0x2000, 0x3000, &cursor).is_none());
        assert!(unsampled_reads(0x1000, u64::MAX - 0x20, 0x3000, &cursor).is_none());
    }

    #[test]
    fn only_a_window_walk_without_typed_inputs_may_cross_a_generation() {
        assert!(unsampled_window_walk(false, false, false));
        assert!(!unsampled_window_walk(false, false, true));
        assert!(!unsampled_window_walk(true, false, false));
        assert!(!unsampled_window_walk(false, true, false));
    }

    #[test]
    fn a_section_refusal_names_first_sight_apart_from_a_change() {
        let book = Book::new();
        let words = SectionWords { address: 0x1000, metadata: 0x2000, counts: 4 };
        let first = book.section_seen(words, 1).unwrap_err();
        assert_eq!(section_refusal_cause(first), "first_sight");
        let changed = book.section_seen(SectionWords { counts: 5, ..words }, 1).unwrap_err();
        assert_eq!(section_refusal_cause(changed), "words_or_mapping_changed");
        assert_eq!(section_refusal_cause(Reject::Full), "table_full");
    }

    #[test]
    fn draw_words_name_the_descriptor_kind_and_index_or_nothing() {
        const BASE: u64 = 0x4000;
        let mut guest = [0u8; 0x30];
        guest[0x20..0x24].copy_from_slice(&6i32.to_le_bytes());
        guest[0x24..0x28].copy_from_slice(&3i32.to_le_bytes());
        let read = |at: u64, out: &mut [u8]| {
            let start = usize::try_from(at.checked_sub(BASE)?).ok()?;
            out.copy_from_slice(guest.get(start..start.checked_add(out.len())?)?);
            Some(())
        };
        let memory = GameMemory::new(&read);
        assert_eq!(draw_words(&memory, BASE), Some((6, 3)));
        // Negative: an unreadable descriptor yields no kind, never a default of zero.
        assert_eq!(draw_words(&memory, 0), None);
        assert_eq!(draw_words(&memory, BASE + 0x10), None);
        assert_eq!(draw_words(&memory, u64::MAX - 0x10), None);
    }

    #[test]
    fn mailbox_exposes_contention_before_publication() {
        let slot = Mailbox::new();
        let mut busy = false;
        assert_eq!(slot.put_with(7, || {
            assert_eq!(slot.take_with(|_| true, || {}, || busy = true), None);
        }), Ok(()));
        assert!(busy);
        assert_eq!(slot.take_if(|_| true), Some(7));
    }

    #[test]
    fn bounded_writers_keep_coverage_and_unknown_or_missing_history_reject() {
        let book = Book::new();
        let begin = book.writer_next.load(Relaxed);
        book.writer(0x1028, 0x1040, WriterKind::ShValues);
        book.writer(0x1040, 0x1044, WriterKind::RegCount);
        book.writer(0x1080, 0x1088, WriterKind::RegAddr);
        let end = book.writer_next.load(Relaxed);
        let scan = book.scan_writers(begin, end, &(0x1030..0x1080), None);
        assert_eq!(scan.sources, 1 << WriterKind::RegCount as u64 | 1 << 5);
        assert_eq!(scan.result(0, WriterSite::Exit), Ok(true));
        book.writer(0x1060, u64::MAX, WriterKind::PayloadAddress);
        let scan = book.scan_writers(end, end + 1, &(0x1000..0x1080), None);
        assert_eq!(scan.sources, 1 << WriterKind::PayloadAddress as u64);
        assert_eq!(scan.error, Some(Reject::LateFill));
        assert_eq!(book.scan_writers(begin, end + 2, &(0x1000..0x1020), None).error, Some(Reject::WriterGap));
    }

    #[test]
    fn data_payload_read_uses_submission_bytes_and_rejects_private_commands() {
        use crate::hle::libs::agc_cmd::{DS_MAGIC, op};
        let tag = Cell::new(0u32);
        let payload = Cell::new([3, 5, 7, 9]);
        let header = 0xc001_0000u32 | (op::NOP << 8);
        let read = |at, out: &mut [u8]| match at {
            0x1000 => {
                out[..4].copy_from_slice(&header.to_le_bytes());
                out[4..8].copy_from_slice(&tag.get().to_le_bytes());
                out[8..].copy_from_slice(&payload.get());
                Some(())
            }
            _ => None,
        };
        let range = 0x1008..0x100c;
        let mut snapshot = Vec::new();
        // The receipt retains only the extent. A later title write wins
        // until the submission-time copy actually occurs.
        payload.set([11, 13, 17, 19]);
        let mut remaining = 8;
        assert_eq!(read_submitted_payload(&range, 0x1008, &mut snapshot, &mut remaining, read), None);
        assert_eq!(remaining, 8);
        assert_eq!(read_submitted_payload(&range, 0x1000, &mut snapshot, &mut remaining, read), Some([11, 13, 17, 19].as_slice()));
        tag.set(DS_MAGIC);
        assert_eq!(read_submitted_payload(&range, 0x1000, &mut snapshot, &mut remaining, read), None);
        assert_eq!(remaining, 0);
    }

    #[test]
    fn intervals_do_not_match_a_touching_boundary() {
        assert!(!intersects(&(0x1000..0x1080), &(0x1080..0x2000)));
        assert!(intersects(&(0x1000..0x1080), &(0x107c..0x2000)));
    }
}

#[cfg(test)]
mod route_tests {
    use super::*;

    fn body<'a>(source: &'a str, start: &str, end: &str) -> &'a str {
        source.split_once(start).unwrap().1.split_once(end).unwrap().0
    }

    /// Every `return` in `segment` is preceded by its own named route.
    fn returns_named(segment: &str) -> usize {
        let lines: Vec<&str> = segment.lines().map(str::trim).filter(|line| !line.is_empty()).collect();
        let mut named = 0;
        for (i, line) in lines.iter().enumerate() {
            if line.starts_with("return") || line.contains(" return;") || line.contains("{ return") {
                assert!(i > 0 && lines[i - 1].starts_with("route(ROUTE_"), "unnamed return: {line}");
                named += 1;
            }
        }
        named
    }

    #[test]
    fn each_title_call_is_counted_before_any_gate_and_each_loss_before_the_book_is_named() {
        let source = include_str!("span.rs").replace('\r', "");
        let source = source.as_str();
        // Positive: the first statement of each title entry point counts the raw call.
        for (start, first) in [
            ("extern \"sysv64\" fn walk_entry_hook(regs: *const u64, _: u32) {", "route(ROUTE_ENTRY);"),
            ("extern \"sysv64\" fn walk_exit_hook(regs: *const u64, _: u32) {", "route(ROUTE_EXIT);"),
            ("fn indexed_issue(cb: u64, packet: u64, bit: u64, guest_rbp: u64, offset: u32, modifier: u64) {", "route(ROUTE_ISSUE);"),
        ] {
            let code = body(source, start, "\n}\n").lines().map(str::trim)
                .find(|line| !line.is_empty() && !line.starts_with("//")).unwrap();
            assert_eq!(code, first, "{start}");
        }
        // Every return between the entry and the book hit names its route; the book hit itself is counted.
        let entry = body(source, "fn walk_entry_hook(", "book.count(HITS, 1);");
        assert_eq!(returns_named(entry), 3);
        assert!(entry.trim_end().ends_with("route(ROUTE_ENTRY_BOOK);"));
        // The two silent returns after the hit (no window, no producer lifetime) are named too.
        let after = body(source, "book.count(HITS, 1);", "let Some(rsp) = saved(regs, 4).checked_add(SAVED_RSP_BIAS) else {");
        assert!(after.contains("route(ROUTE_ENTRY_OUTSIDE_WINDOW);\n            return;"));
        assert!(after.contains("route(ROUTE_ENTRY_NO_PRODUCER);"));
        // An issue that finds no open walk is named, and only when no slot took it.
        let issue = body(source, "fn indexed_issue(", "fn oldcore_issue(");
        assert!(issue.contains("opened = true;\n            break;"));
        assert!(issue.contains("if !opened {\n        route(ROUTE_ISSUE_UNOPENED);"));
        // Negative: the counts never feed a gate, a walk or a receipt.
        let production = source.split_once("mod route_tests").unwrap().0;
        assert_eq!(production.matches("ROUTE[").count(), 2, "only route() and route_counts() touch the cells");
    }

    #[test]
    fn route_cells_count_their_own_call_on_separate_lines() {
        assert_eq!(std::mem::size_of::<RouteCell>(), 64);
        assert_eq!(ROUTE_NAMES.len(), ROUTES);
        assert_eq!(ROUTE_NAMES[ROUTE_ENTRY], "entry_calls");
        assert_eq!(ROUTE_NAMES[ROUTE_ENTRY_BOOK], "entry_reached_book");
        assert_eq!(ROUTE_NAMES[ROUTE_ISSUE], "issue_calls");
        assert_eq!(ROUTE_NAMES[ROUTE_ISSUE_UNOPENED], "issue_unopened");
        let before = route_counts();
        route(ROUTE_ENTRY_OUTSIDE_WINDOW);
        route(ROUTE_ENTRY_OUTSIDE_WINDOW);
        let after = route_counts();
        // Positive: the counted cell moves by at least its own calls (another test may also count).
        assert!(after[ROUTE_ENTRY_OUTSIDE_WINDOW] >= before[ROUTE_ENTRY_OUTSIDE_WINDOW] + 2);
        // Negative: no count runs backwards.
        assert!(before.iter().zip(&after).all(|(b, a)| a >= b));
    }

    #[test]
    fn an_edge_is_named_once_per_window_and_never_for_an_older_or_unnumbered_one() {
        assert_eq!(std::mem::size_of::<EdgeCell>(), 64);
        assert_eq!(EDGE_NAMES.len(), EDGES);
        // Far past any epoch another test arms, so the cell is this test's own.
        let epoch = EDGE[EDGE_BRIDGE].0.load(Relaxed) + 1_000_000;
        // Positive: the window's first walk at the edge names it.
        assert!(edge_first(epoch, EDGE_BRIDGE));
        // Negative: the same window's later walks, a closed window's late walk and an unnumbered walk name nothing.
        assert!(!edge_first(epoch, EDGE_BRIDGE));
        assert!(!edge_first(epoch - 1, EDGE_BRIDGE));
        assert!(!edge_first(0, EDGE_BRIDGE));
        // The next window names it again; other edges are untouched by it.
        assert!(edge_first(epoch + 1, EDGE_BRIDGE));
        assert!(EDGE[EDGE_TYPED].0.load(Relaxed) < epoch);
    }

    #[test]
    fn each_typed_input_edge_is_named_where_its_walk_stops_and_feeds_nothing() {
        let source = include_str!("span.rs").replace('\r', "");
        let source = source.as_str();
        let production = source.split_once("mod route_tests").unwrap().0;
        // Only edge_first touches the cells: an edge is never a gate, a walk or a receipt.
        assert_eq!(production.matches("EDGE[").count(), 2);
        for (index, name) in [
            ("EDGE_IN_WINDOW", "entry_in_window"), ("EDGE_SCOPE_UNREAD", "entry_scope_unread"),
            ("EDGE_SECTION_REFUSED", "entry_section_refused"), ("EDGE_NO_PRODUCER", "entry_no_producer"),
            ("EDGE_ENTRY_REFUSED", "entry_refused"), ("EDGE_NOT_VISIBLE", "entry_not_visible"),
            ("EDGE_VISIBILITY_UNREAD", "entry_visibility_unread"), ("EDGE_ELIGIBLE", "entry_eligible"),
            ("EDGE_READERS_UNARMED", "entry_readers_unarmed"), ("EDGE_UNSAMPLED", "entry_unsampled"),
            ("EDGE_INPUTS_READ", "entry_inputs_read"), ("EDGE_SLOTS_FULL", "entry_slots_full"),
            ("EDGE_EXIT_REFUSED", "exit_refused"), ("EDGE_EXIT_EMPTY", "exit_empty_span"),
            ("EDGE_EXIT_UNSAMPLED", "exit_unsampled"), ("EDGE_INPUTS_DROPPED", "exit_inputs_dropped"),
            ("EDGE_VERSIONS_MISSING", "exit_versions_missing"), ("EDGE_OBSERVED", "exit_observed"),
            ("EDGE_TYPED", "exit_typed"), ("EDGE_BRIDGE", "exit_bridge"),
        ] {
            let at: usize = production.split_once(&format!("const {index}: usize = ")).unwrap().1
                .split_once(';').unwrap().0.parse().unwrap();
            assert_eq!(EDGE_NAMES[at], name, "{index}");
            // Its definition and at least one naming site.
            assert!(production.matches(index).count() >= 2, "{index} is never named");
        }
        // The entry names its inputs before the walk waits in a slot, so a walk the process does not outlive still
        // shows them; the pre-book routes are unchanged.
        let entry = body(source, "fn walk_entry_hook(", "\n}\n");
        let at = |needle: &str| entry.find(needle).unwrap_or_else(|| panic!("missing {needle}"));
        assert!(at("book.count(HITS, 1);") < at("edge(epoch, EDGE_IN_WINDOW"));
        assert!(at("edge(epoch, EDGE_INPUTS_READ") < at("for slot in book.open_slots(producer)"));
        assert!(at("let (sampled, sample) =") < at("edge(epoch, EDGE_UNSAMPLED"));
        // The close keeps the typed walk observer and claims nothing beyond the bridge's own judgement.
        let close = body(source, "fn close_walk(book: &Book", "\n}\n");
        assert!(close.contains("typed_walk_with(prepared, close, &readers, |walk| {"));
        assert!(close.contains("let bridged = super::direct::bridge::close_walk(walk, bytes.clone(), &read);"));
        assert!(close.find("edge(epoch, EDGE_VERSIONS_MISSING").unwrap() < close.find("members::observe(").unwrap());
    }
}
