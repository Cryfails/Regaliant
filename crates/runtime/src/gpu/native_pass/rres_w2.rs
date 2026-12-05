//! W2 collects evidence without claiming or emitting a draw.
use std::cell::{Cell, RefCell};
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::{Duration, Instant};
use super::packet::{self, RresMode};

mod coverage;
pub(super) mod plan;
pub(in crate::gpu) mod route;
use std::sync::atomic::{
    AtomicU8, AtomicU32, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};

const DETAILS: usize = 16;
const MOVE_DETAILS: usize = 8192;
const RECORDINGS_CLOSED: u64 = 1 << 63;
static EPOCH: AtomicU64 = AtomicU64::new(0);
static WINDOW: parking_lot::RwLock<Option<Arc<Score>>> = parking_lot::RwLock::new(None);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MemberId {
    pub slot: usize,
    pub producer: u64,
    pub walk: u64,
    pub ordinal: usize,
}

#[derive(Clone, Copy)]
struct Duplicate {
    id: MemberId,
    first: u64,
    next: u64,
}

#[derive(Clone, Copy)]
struct AccountGap {
    id: MemberId,
    cause: &'static str,
}

#[derive(Clone, Copy)]
struct Close {
    id: MemberId,
    incarnation: u64,
    first: usize,
    at: u64,
    opcode: u32,
    between: bool,
    part_close: u64,
    operation: usize,
    closing: (&'static str, &'static str),
    from: u64,
    to: Option<u64>,
    disposition: Disposition,
    deferred: bool,
    claims: u64,
    cause: Cause,
    pre: bool,
}

// The first close number is unique to this part within the score's epoch.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::gpu) struct Reopen {
    epoch: u64,
    recording: u64,
    part_close: u64,
    close: u64,
    from: u64,
    to: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Disposition {
    Reopen,
    End,
    Unresolved,
}

impl Disposition {
    fn name(self) -> &'static str {
        match self {
            Self::Reopen => "confirmed_reopen",
            Self::End => "part_end",
            Self::Unresolved => "unresolved_continuation",
        }
    }
}

impl Close {
    fn attributed(&self) -> bool {
        self.disposition == Disposition::Reopen && self.operation != UNKNOWN
    }

    fn reopen(&self, epoch: u64, close: u64, to: u64) -> Reopen {
        Reopen { epoch, recording: self.incarnation, part_close: self.part_close, close, from: self.from, to }
    }
}

// The original close has one recording-side writer. Playback publishes only
// the result bit, so replay may finish even before batch_open saves the close.
#[derive(Default)]
struct CloseDetail {
    close: Detail<Close>,
    flags: AtomicU8,
}
const REPLAY_ARMED: u8 = 1;
const REPLAY_OK: u8 = 2;
const REPLAY_ERROR: u8 = 4;
const REPLAY_SKIPPED: u8 = 8;
const DIRECT_PART_MOVE: u8 = 16;

// One writer per sequence number. Reporting may skip a detail whose writer is still in flight.
pub(super) struct Detail<T>(
    std::cell::UnsafeCell<std::mem::MaybeUninit<T>>,
    std::sync::atomic::AtomicBool,
);
unsafe impl<T: Copy + Send> Sync for Detail<T> {}
impl<T: Copy> Default for Detail<T> {
    fn default() -> Self {
        Self(
            std::cell::UnsafeCell::new(std::mem::MaybeUninit::uninit()),
            false.into(),
        )
    }
}
impl<T: Copy> Detail<T> {
    pub(super) fn save(&self, value: T) {
        unsafe {
            (*self.0.get()).write(value);
        }
        self.1.store(true, Release);
    }
    pub(super) fn read(&self) -> Option<T> {
        self.1
            .load(Acquire)
            .then(|| unsafe { (*self.0.get()).assume_init_read() })
    }
}

const OPERATIONS: &[(&str, &str)] = &[
    ("discard", "discard"),
    ("reserve", "full"),
    ("submit_for", "sync"),
    ("submit_for", "effect"),
    ("submit_for", "effect order"),
    ("submit_for", "rc3 label drain"),
    ("submit_for", "image-cache work"),
    ("submit_for", "par"),
    ("submit_for", "repair"),
    ("submit_for", "core2 piece"),
    ("submit_for", "held run"),
    ("submit_for", "chunk"),
    ("submit_for", "parallel run"),
    ("submit_for", "wait"),
    ("submit_for", "label"),
    ("submit_for", "cmdbuf"),
    ("submit_for", "overlap"),
    ("submit_for", "split (diagnostics)"),
    ("submit_for", "flip slot wait"),
    ("submit_for", "display buffer wait"),
    ("unknown", "unknown"),
];
const UNKNOWN: usize = OPERATIONS.len() - 1;

/// The flush that closed a batch (RRES.28 receipt). Token order is the row order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum Site {
    CpIndirect, Stage, FwdOrder, Texture, Index, DepthGrowth, FastClear, ReserveFull, PartEnd,
    HomeWriteback, Other, Unknown,
    /// RRES.29: the sync a caller makes to ask the settled query again (`settle_scope`). Not a read: its close is never settled.
    SettleQuery,
}
const SITES: usize = 13;
const SITE_ALL: [Site; SITES] = [
    Site::CpIndirect, Site::Stage, Site::FwdOrder, Site::Texture, Site::Index, Site::DepthGrowth,
    Site::FastClear, Site::ReserveFull, Site::PartEnd, Site::HomeWriteback, Site::Other, Site::Unknown,
    Site::SettleQuery,
];

impl Site {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::CpIndirect => "cp_indirect", Self::Stage => "stage", Self::FwdOrder => "fwd_order",
            Self::Texture => "texture", Self::Index => "index", Self::DepthGrowth => "depth_growth",
            Self::FastClear => "fast_clear", Self::ReserveFull => "reserve_full", Self::PartEnd => "part_end",
            Self::HomeWriteback => "home_writeback", Self::Other => "other", Self::Unknown => "unknown",
            Self::SettleQuery => "settle_query",
        }
    }

    /// The five reads a draw makes of its own operands before the handover.
    pub(super) fn is_read(self) -> bool {
        matches!(self, Self::CpIndirect | Self::Stage | Self::FwdOrder | Self::Texture | Self::Index)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum Branch { HomeWriteback, OwnWrites, Named, None }

impl Branch {
    fn name(self) -> &'static str {
        match self {
            Self::HomeWriteback => "home_writeback", Self::OwnWrites => "own_writes",
            Self::Named => "named", Self::None => "none",
        }
    }
}

impl From<super::rres_w::SyncBranch> for Branch {
    fn from(branch: super::rres_w::SyncBranch) -> Self {
        match branch {
            super::rres_w::SyncBranch::HomeWriteback => Self::HomeWriteback,
            super::rres_w::SyncBranch::OwnWrites => Self::OwnWrites,
        }
    }
}

/// Site in the low four bits, branch in the next two.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Cause(u8);

impl Cause {
    fn new(site: Site, branch: Branch) -> Self { Self(site as u8 | (branch as u8) << 4) }
    fn site(self) -> Site { SITE_ALL[usize::from(self.0 & 15)] }
    fn branch(self) -> Branch {
        match (self.0 >> 4) & 3 { 0 => Branch::HomeWriteback, 1 => Branch::OwnWrites, 2 => Branch::Named, _ => Branch::None }
    }
}

// The flush in progress on this thread: a cause (SET) and whether the stage
// reads are the fwd_order retry (FWD). Guards restore the previous value.
// (RRES.29: a third flag, SETTLE, a sync made to ask the settled query again; the cause widened to u16 for it.)
const CAUSE_SET: u16 = 0x80;
const CAUSE_FWD: u16 = 0x40;
const CAUSE_SETTLE: u16 = 0x100;
thread_local! { static CAUSE: Cell<u16> = const { Cell::new(0) }; }

pub(in crate::gpu) struct CauseGuard(u16);
impl Drop for CauseGuard {
    fn drop(&mut self) { CAUSE.with(|cause| cause.set(self.0)); }
}

fn cause_now() -> Option<Cause> {
    let raw = CAUSE.with(Cell::get);
    (raw & CAUSE_SET != 0).then_some(Cause((raw & 0x3f) as u8))
}

fn replace_cause(cause: Cause) -> CauseGuard {
    let previous = CAUSE.with(Cell::get);
    CAUSE.with(|raw| raw.set(u16::from(cause.0) | CAUSE_SET | (previous & (CAUSE_FWD | CAUSE_SETTLE))));
    CauseGuard(previous)
}

pub(super) fn site_for(branch: Branch, why: usize, cp_ind: bool, fwd: bool, settle: bool) -> Site {
    use crate::gpu::exec::{SYNC_CP, SYNC_DRAW_INDICES, SYNC_DRAW_READS, SYNC_DRAW_TEXTURES};
    match why {
        SYNC_CP if cp_ind => Site::CpIndirect,
        SYNC_DRAW_READS if settle => Site::SettleQuery,
        SYNC_DRAW_READS if fwd => Site::FwdOrder,
        SYNC_DRAW_READS => Site::Stage,
        SYNC_DRAW_TEXTURES => Site::Texture,
        SYNC_DRAW_INDICES => Site::Index,
        _ if branch == Branch::HomeWriteback => Site::HomeWriteback,
        _ => Site::Other,
    }
}

/// Names the read sync that flushes in `Exec::flush_read_sync`. Only armed windows pay.
#[inline]
pub(in crate::gpu) fn read_sync_cause(
    branch: super::rres_w::SyncBranch, why: usize, cp_ind: impl FnOnce() -> bool,
) -> Option<CauseGuard> {
    if packet::w_epoch() == 0 { return None; }
    let branch = Branch::from(branch);
    let fwd = CAUSE.with(Cell::get) & CAUSE_FWD != 0;
    let cp_ind = why == crate::gpu::exec::SYNC_CP && cp_ind();
    Some(replace_cause(Cause::new(site_for(branch, why, cp_ind, fwd, settle_now()), branch)))
}

/// Names a flush made for a stated reason. A cause already set (the own-writes
/// flush inside a read sync) is never replaced.
#[inline]
pub(in crate::gpu) fn named_cause(why: &'static str) -> Option<CauseGuard> {
    if packet::w_epoch() == 0 || CAUSE.with(Cell::get) & CAUSE_SET != 0 { return None; }
    Some(replace_cause(Cause::new(named_cause_site(why), Branch::Named)))
}

pub(super) fn named_cause_site(why: &str) -> Site {
    match why {
        "depth growth" => Site::DepthGrowth,
        "fast clear" | "overwritten image" => Site::FastClear,
        _ => Site::Other,
    }
}

/// Marks the fwd_order retry's stage reads.
#[inline]
pub(in crate::gpu) fn fwd_scope() -> Option<CauseGuard> {
    if packet::w_epoch() == 0 { return None; }
    let previous = CAUSE.with(Cell::get);
    CAUSE.with(|raw| raw.set(previous | CAUSE_FWD));
    Some(CauseGuard(previous))
}

/// A sync a caller makes to ask the settled query again (`Exec::settled`): `let _s = settle_scope(); exec.sync_for(full,
/// SYNC_DRAW_READS);`. Its read sync is named `settle_query`; that close is not a read, so it is never settled and stays
/// a move.
#[inline]
pub(in crate::gpu) fn settle_scope() -> Option<CauseGuard> {
    if packet::w_epoch() == 0 { return None; }
    Some(set_settle())
}

fn set_settle() -> CauseGuard {
    let previous = CAUSE.with(Cell::get);
    CAUSE.with(|raw| raw.set(previous | CAUSE_SETTLE));
    CauseGuard(previous)
}

/// A settle scope is open on this thread.
pub(super) fn settle_now() -> bool {
    CAUSE.with(Cell::get) & CAUSE_SETTLE != 0
}

#[cfg(test)]
pub(super) fn fixture_settle_scope() -> CauseGuard {
    set_settle()
}

#[cfg(test)]
pub(super) fn fixture_cause(site: Site, branch: Branch) -> CauseGuard {
    replace_cause(Cause::new(site, branch))
}

/// A close the receipt names, whether or not it counts as a move.
#[derive(Clone, Copy)]
struct Receipt {
    close: Close,
    settled: bool,
}

/// RRES.28 settle rule: the draw's own read sync, before its handover.
fn settles(pre: bool, closing: (&'static str, &'static str), site: Site) -> bool {
    pre && closing == ("submit_for", "sync") && site.is_read()
}

/// The read site now flushing on this thread, if one is named (RRES.28, W0 half).
pub(super) fn cause_read_site() -> Option<Site> {
    cause_now().map(Cause::site).filter(|site| site.is_read())
}

#[derive(Default)]
pub(super) struct Score {
    epoch: u64,
    first_recordings: Option<super::readers::pool::DemandZero<AtomicU32>>,
    matched: AtomicU64,
    visits: AtomicU64,
    seen: AtomicU64,
    repeats: AtomicU64,
    refused: AtomicU64,
    resolved: AtomicU64,
    foreign: AtomicU64,
    lost: AtomicU64,
    main: AtomicU64,
    repeat_draws: AtomicU64,
    repeat_change: AtomicU64,
    next_recording: AtomicU64,
    recordings: AtomicU64, // Admission bit and live scope count.
    parts: AtomicU64,
    moved_parts: AtomicU64,
    closes: AtomicU64,
    terminal_closes: AtomicU64,
    events: AtomicU64,
    after_first: AtomicU64,
    proved_before_first: AtomicU64,
    details: [CloseDetail; DETAILS],
    extra_moves: Box<[CloseDetail]>,
    pending_begins: AtomicU64,
    duplicates: [Detail<Duplicate>; DETAILS],
    gaps: [Detail<AccountGap>; DETAILS],
    gap_count: AtomicU64,
    overflow: [[AtomicU64; OPERATIONS.len()]; 2],
    packets: AtomicU64,
    close_checks: AtomicU64,
    open_checks: AtomicU64,
    pairs: AtomicU64,
    routes: route::Counts,
    clear_causes: [AtomicU64; 4],
    direct: coverage::Coverage,
    probe_lookups: AtomicU64,
    probe_checks: AtomicU64,
    probe_exhausted: AtomicU64,
    probe_high: AtomicU64,
    probe_ticks: AtomicU64,
    settled_closes: AtomicU64,
    unhanded_parts: AtomicU64,
    receipts: [[AtomicU64; 2]; SITES],
    settled_by: [AtomicU64; SITES],
    receipt_n: AtomicU64,
    receipt_details: [Detail<Receipt>; DETAILS],
}

impl Score {
    /// Counted at close time; the detail is saved once the close has its `to`.
    fn save_receipt(&self, receipt: Receipt) {
        let close = receipt.close;
        if receipt.settled || close.cause.site() == Site::Unknown || close.disposition != Disposition::End {
            let n = self.receipt_n.fetch_add(1, Relaxed);
            if let Some(detail) = self.receipt_details.get(n as usize) { detail.save(receipt); }
        }
    }

    fn pending_recordings(&self) -> u64 {
        self.recordings.load(Acquire) & !RECORDINGS_CLOSED
    }

    fn close_detail(&self, n: u64) -> Option<&CloseDetail> {
        let n = n as usize;
        if n < DETAILS { self.details.get(n) } else { self.extra_moves.get(n - DETAILS) }
    }

    fn admit_begin(&self, reopen: Reopen) -> bool {
        if reopen.epoch != self.epoch { return false; }
        let Some(detail) = self.close_detail(reopen.close) else { return false; };
        if detail.flags.fetch_or(REPLAY_ARMED, Relaxed) & REPLAY_ARMED != 0 { return false; }
        self.pending_begins.fetch_add(1, Relaxed);
        true
    }

    fn settle_begin(&self, reopen: Reopen, result: Option<bool>) {
        let flag = match result { Some(true) => REPLAY_OK, Some(false) => REPLAY_ERROR, None => REPLAY_SKIPPED };
        self.close_detail(reopen.close).unwrap().flags.fetch_or(flag, Release);
        self.pending_begins.fetch_sub(1, Release);
    }

    pub(super) fn cell(&self, physical: u32) -> &AtomicU32 {
        &self.first_recordings.as_ref().unwrap()[physical as usize]
    }

    fn gap(&self, id: MemberId, cause: &'static str) {
        let n = self.gap_count.fetch_add(1, Relaxed);
        if let Some(detail) = self.gaps.get(n as usize) {
            detail.save(AccountGap { id, cause });
        }
    }

    pub(super) fn release_slot(&self, slot: usize, producer: u64, walk: u64, cells: impl Iterator<Item = u32>) {
        for (ordinal, physical) in cells.enumerate() {
            if self.cell(physical).load(Relaxed) == 0 {
                self.gap(MemberId { slot, producer, walk, ordinal }, "missing");
            }
        }
    }

    pub(super) fn reset(&self, cells: impl Iterator<Item = u32>) {
        for physical in cells { self.cell(physical).store(0, Relaxed); }
    }

    pub(super) fn admit(&self, members: usize) {
        self.matched.fetch_add(members as u64, Relaxed);
    }

    fn visit(
        &self,
        id: MemberId,
        first: &AtomicU32,
        recording: u64,
        worker: bool,
        reason: Refusal,
        index_required: Option<bool>,
    ) -> bool {
        let Ok(number) = u32::try_from(recording) else {
            self.lost.fetch_add(1, Relaxed);
            return false;
        };
        match first.compare_exchange(0, number, Relaxed, Relaxed) {
            Ok(_) => {
                self.seen.fetch_add(1, Relaxed);
                self.refused.fetch_add(1, Relaxed);
                match reason {
                    Refusal::Base(reason) => self.routes.refused(reason),
                    Refusal::Extra(reason) => self.routes.extra(reason, true),
                }
                self.direct.observe_index(index_required);
                if !worker {
                    self.main.fetch_add(1, Relaxed);
                }
                true
            }
            Err(original) => {
                let n = self.repeats.fetch_add(1, Relaxed);
                if let Some(row) = self.duplicates.get(n as usize) {
                    row.save(Duplicate {
                        id,
                        first: original.into(),
                        next: recording,
                    });
                }
                false
            }
        }
    }

    fn record_close(&self, n: u64, close: Close) {
        let terminal = close.disposition == Disposition::End;
        if terminal {
            self.terminal_closes.fetch_add(1, Relaxed);
        } else {
            self.events.fetch_add(1, Relaxed);
        }
        if let Some(detail) = self.close_detail(n) {
            detail.close.save(close);
            if close.attributed() {
                if close.claims == 0 { self.proved_before_first.fetch_add(1, Relaxed); }
                else { self.after_first.fetch_add(1, Relaxed); }
            }
        } else if !terminal {
            self.overflow[usize::from(close.claims != 0)][close.operation].fetch_add(1, Relaxed);
        }
    }
}

pub(super) fn arm(epoch: u64) -> Result<Arc<Score>, &'static str> {
    let cells = unsafe { super::readers::pool::DemandZero::try_new(super::packet::CHUNKS * 32) }
        .ok_or("npass W2 chunk sidecar allocation failed")?;
    let score = Arc::new(Score {
        epoch,
        first_recordings: Some(cells),
        extra_moves: (DETAILS..MOVE_DETAILS).map(|_| CloseDetail::default()).collect(),
        ..Score::default()
    });
    *WINDOW.write() = Some(score.clone());
    EPOCH.store(epoch, Release);
    Ok(score)
}

pub(super) fn stop() {
    if armed() {
        let mut window = WINDOW.write();
        EPOCH.store(0, Release);
        *window = None;
    }
}

#[derive(Clone, Copy)]
pub(super) enum Drain {
    Complete,
    Timeout { pending: u64, in_flight: u64, begin_pending: u64 },
}

/// Only the report thread waits. Existing scopes retain their score and can
/// finish recording while the packet hooks are still installed for this epoch.
pub(super) fn drain(score: &Score, timeout: Duration, mut wait: impl FnMut(), seal: impl FnOnce()) -> Drain {
    let deadline = Instant::now() + timeout;
    let mut scopes_closed = false;
    let (pending, in_flight) = loop {
        let in_flight = packet::rres_submission_status(score.epoch).in_flight;
        // Let earlier submissions publish before closing scope admission.
        // Keep WINDOW readable during the drain so rejected visits can still
        // be recorded until stop() takes the score out of the window.
        if !scopes_closed && in_flight == 0 {
            score.recordings.fetch_or(RECORDINGS_CLOSED, AcqRel);
            scopes_closed = true;
        }
        let pending = score.pending_recordings();
        if scopes_closed && pending == 0 || Instant::now() >= deadline {
            break (pending, in_flight);
        }
        wait();
    };
    // Seal packet accounting at its original cutoff. The tape owns its
    // epoch's score and can still settle after the packet hooks are off.
    seal();
    loop {
        let begin_pending = score.pending_begins.load(Acquire);
        if pending == 0 && in_flight == 0 && begin_pending == 0 { return Drain::Complete; }
        if Instant::now() >= deadline { return Drain::Timeout { pending, in_flight, begin_pending }; }
        wait();
    }
}

pub(super) fn score(epoch: u64) -> Option<Arc<Score>> {
    if epoch == 0 || EPOCH.load(Relaxed) != epoch {
        return None;
    }
    try_score(&WINDOW, epoch)
}

pub(super) fn try_score(window: &parking_lot::RwLock<Option<Arc<Score>>>, epoch: u64) -> Option<Arc<Score>> {
    let window = window.try_read()?;
    window
        .as_ref()
        .filter(|window| window.epoch == epoch)
        .cloned()
}

#[cfg(test)]
impl Score {
    pub(super) fn for_epoch(epoch: u64) -> Arc<Self> {
        Arc::new(Self { epoch, ..Self::default() })
    }
}

#[inline]
pub(in crate::gpu) fn armed() -> bool {
    EPOCH.load(Relaxed) != 0
}

struct Recording {
    score: Arc<Score>,
    incarnation: u64,
    end: u64,
    part: Option<Part>,
    packet: (u64, u32, bool),
    close: Option<(u64, Close)>,
    settled: Option<Receipt>,
}

struct Part {
    member: MemberId,
    first: usize,
    at: u64,
    next_at: Option<u64>,
    ended: bool,
    moved: bool,
    claims: u64,
    first_close: Option<u64>,
    first_visit: bool,
    clear_seen: bool,
    full_range_seen: bool,
    handed: bool,
}

impl Recording {
    fn finish_settled(&mut self, to: Option<u64>) {
        if let Some(mut receipt) = self.settled.take() {
            receipt.close.to = to;
            self.score.save_receipt(receipt);
        }
    }

    fn pending_reopen(&self, to: u64) -> Option<Reopen> {
        let (n, close) = self.close.as_ref()?;
        (close.from != to).then(|| close.reopen(self.score.epoch, *n, to))
    }

    fn flush_close(&mut self, disposition: Disposition, to: Option<u64>, deferred: bool) {
        if let Some((n, mut close)) = self.close.take() {
            if disposition == Disposition::Reopen {
                self.score.pairs.fetch_add(1, Relaxed);
                let part = self.part.as_mut().unwrap();
                if !part.moved {
                    part.moved = true;
                    if let Some(anchor) = self.score.close_detail(close.part_close) {
                        anchor.flags.fetch_or(DIRECT_PART_MOVE, Relaxed);
                    }
                    self.score.moved_parts.fetch_add(1, Relaxed);
                }
            }
            close.to = to;
            close.disposition = disposition;
            close.deferred = deferred;
            self.score.save_receipt(Receipt { close, settled: false });
            self.score.record_close(n, close);
        }
    }

    fn end_part(&mut self) {
        if let Some(part) = &mut self.part {
            if !part.ended && !part.handed { self.score.unhanded_parts.fetch_add(1, Relaxed); }
            part.ended = true;
            self.finish_settled(None);
            self.flush_close(Disposition::End, None, false);
        }
    }
}

thread_local! { static LOCAL: RefCell<Option<Recording>> = const { RefCell::new(None) }; }

pub(super) struct Chunk(Option<Recording>);
pub(super) fn chunk(epoch: u64, end: u64) -> Option<Chunk> {
    if epoch == 0 || EPOCH.load(Relaxed) != epoch { return None; }
    let score = {
        let window = WINDOW.try_read()?;
        let score = window.as_ref().filter(|score| score.epoch == epoch)?;
        score.recordings.fetch_update(AcqRel, Acquire, |state| {
            (state & RECORDINGS_CLOSED == 0).then(|| state + 1)
        }).ok()?;
        score.clone()
    };
    let incarnation = 1 + score.next_recording.fetch_add(1, Relaxed);
    Some(Chunk(LOCAL.replace(Some(Recording {
        score,
        incarnation,
        end,
        part: None,
        packet: (0, 0, false),
        close: None,
        settled: None,
    }))))
}

pub(super) fn suspend_chunk() -> Option<Chunk> {
    LOCAL.with_borrow_mut(|local| local.take().map(|previous| Chunk(Some(previous))))
}

impl Chunk {
    pub(super) fn bound(&self, end: u64) {
        LOCAL.with_borrow_mut(|local| {
            if let Some(r) = local {
                if end > r.end {
                    r.end_part();
                    r.part = None;
                } else if r.part.as_ref().is_some_and(|p| p.next_at.is_some_and(|next| next >= end)) {
                    r.end_part();
                }
                r.end = end;
            }
        });
    }
}

impl Drop for Chunk {
    fn drop(&mut self) {
        if let Some(mut recording) = LOCAL.replace(self.0.take()) {
            recording.end_part();
            recording.score.recordings.fetch_sub(1, Release);
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Refusal {
    Base(super::rres_w::Reason),
    Extra(route::ExtraRefusal),
}

pub(super) fn member(
    bank: &Score,
    id: MemberId,
    first: &AtomicU32,
    at: u64,
    next_at: Option<u64>,
    worker: bool,
    reason: Refusal,
    index_required: Option<bool>,
) {
    LOCAL.with_borrow_mut(|local| {
        let Some(recording) = local.as_mut().filter(|r| r.score.epoch == bank.epoch) else {
            // Keep final publication behind this receipt. A rejected child
            // can still visit the epoch while its admitted parent drains.
            if let Some(window) = WINDOW.try_read()
                && window.as_deref().is_some_and(|score| std::ptr::eq(score, bank))
            {
                bank.visits.fetch_add(1, Relaxed);
                bank.foreign.fetch_add(1, Relaxed);
                bank.gap(id, "foreign_recording");
            }
            return;
        };
        bank.visits.fetch_add(1, Relaxed);
        if recording.part.as_ref().is_none_or(|p| {
            p.ended || p.member.slot != id.slot
                || p.member.walk != id.walk
                || p.member.ordinal.checked_add(1) != Some(id.ordinal)
        }) {
            recording.end_part();
            recording.score.parts.fetch_add(1, Relaxed);
            recording.part = Some(Part {
                member: id,
                first: id.ordinal,
                at,
                next_at,
                ended: false,
                moved: false,
                claims: 0,
                first_close: None,
                first_visit: false,
                clear_seen: false,
                full_range_seen: false,
                handed: false,
            });
        } else if let Some(p) = &mut recording.part {
            p.member = id;
            p.at = at;
            p.next_at = next_at;
        }
        let first_visit = bank.visit(
            id,
            first,
            recording.incarnation,
            worker,
            reason,
            index_required,
        );
        if let Some(part) = &mut recording.part {
            part.first_visit = first_visit;
            part.clear_seen = false;
            part.full_range_seen = false;
        }
    });
}

/// The main CP reaches a delegated range without necessarily reducing its
/// byte bound. The part's next member belongs to the worker or a later replay.
pub(in crate::gpu) fn handoff(bounds: impl FnOnce() -> (u64, u64)) {
    let Some(mode) = packet::rres_mode() else { return; };
    let (from, to) = bounds();
    match mode {
        RresMode::Shadow => super::rres_w::handoff(from, to),
        RresMode::Preflight => LOCAL.with_borrow_mut(|local| {
            if let Some(r) = local && r.part.as_ref().is_some_and(|p| {
                p.at < from && p.next_at.is_some_and(|next| (from..to).contains(&next))
            }) {
                r.end_part();
            }
        }),
    }
}

/// The draw has made its own read syncs and is about to bind or record. One
/// hook with two halves: W0 (the resolver's batch) and W2 (the member's part).
#[inline]
pub(in crate::gpu) fn handover(exec: &mut crate::gpu::exec::Exec) {
    match packet::rres_mode() {
        None => {}
        Some(RresMode::Shadow) => super::rres_w::handover(exec),
        Some(RresMode::Preflight) => handover_preflight(),
    }
}

fn handover_preflight() {
    LOCAL.with_borrow_mut(|local| {
        if let Some(r) = local
            && let Some(p) = &mut r.part
            && r.packet.2 && r.packet.0 == p.at && p.member.ordinal == p.first
        {
            p.handed = true;
        }
    });
}

#[cfg(test)]
pub(super) fn fixture_handover() { handover_preflight(); }

#[cfg(test)]
pub(super) fn fixture_member_and_next() -> Option<(MemberId, Option<u64>)> {
    LOCAL.with_borrow(|local| local.as_ref()?.part.as_ref().map(|p| (p.member, p.next_at)))
}

pub(in crate::gpu) fn clear_candidate() -> bool {
    armed()
        && LOCAL.with_borrow(|local| {
            local.as_ref().is_some_and(|r| {
                r.packet.2
                    && r.part
                        .as_ref()
                        .is_some_and(|p| p.at == r.packet.0 && p.first_visit && !p.clear_seen)
            })
        })
}

#[derive(Clone, Copy)]
pub(in crate::gpu) enum ClearCause {
    SampledImageOrTable,
    DepthStencilClearWithColor,
    MissingCachedTarget,
    UncertainMetadata,
}

#[derive(Clone, Copy, Default)]
pub(in crate::gpu) struct ClearCauses(u8);

impl ClearCauses {
    pub(in crate::gpu) fn insert(&mut self, cause: ClearCause) {
        self.0 |= 1 << cause as usize;
    }

    pub(in crate::gpu) fn is_empty(&self) -> bool { self.0 == 0 }
}

pub(in crate::gpu) enum ClearProof {
    Safe,
    Refused(route::ExtraRefusal),
    Unproved(ClearCauses),
}

impl ClearProof {
    pub(in crate::gpu) fn unproved(cause: ClearCause) -> Self {
        let mut causes = ClearCauses::default();
        causes.insert(cause);
        Self::Unproved(causes)
    }
}

pub(in crate::gpu) fn clear_result(proof: ClearProof) {
    LOCAL.with_borrow_mut(|local| {
        if let Some(r) = local
            && let Some(part) = &mut r.part
            && !part.clear_seen
        {
            part.clear_seen = true;
            match proof {
                ClearProof::Safe => {}
                ClearProof::Refused(reason) => r.score.routes.extra(reason, false),
                ClearProof::Unproved(causes) => {
                    r.score.routes.extra(route::ExtraRefusal::ClearUnknown, false);
                    for (i, count) in r.score.clear_causes.iter().enumerate() {
                        if causes.0 & (1 << i) != 0 { count.fetch_add(1, Relaxed); }
                    }
                }
            }
        }
    });
}

pub(in crate::gpu) enum IndexSource {
    /// Offset and bytes available in the chosen home or copy.
    Bound(Option<(u64, u64)>),
    /// Guest start and exclusive end of the chosen imported window.
    Mapped(Option<(u64, u64)>),
}

pub(in crate::gpu) fn index_extent(base: u64, bytes: u64, source: IndexSource) {
    if bytes == 0 { return; }
    let span = match source {
        IndexSource::Bound(span) => span,
        IndexSource::Mapped(window) => window.and_then(|(start, end)| {
            Some((base.checked_sub(start)?, end.checked_sub(base)?))
        }),
    };
    range_extent(base, Some(bytes), 0, span);
}

pub(in crate::gpu) fn range_extent(base: u64, bytes: Option<u64>, bias: u64, span: Option<(u64, u64)>) {
    use crate::gpu::exec::rres::whole::Interval;
    if bytes.zip(span).is_some_and(|(bytes, (offset, available))|
        Interval::covered(base, bytes, bias, offset, available).is_ok()) { return; }
    LOCAL.with_borrow_mut(|local| {
        if let Some(recording) = local
            && let Some(part) = &mut recording.part
            && recording.packet.2 && recording.packet.0 == part.at
            && part.first_visit && !part.full_range_seen
        {
            part.full_range_seen = true;
            recording.score.routes.extra(route::ExtraRefusal::Full, false);
        }
    });
}

#[inline]
pub(in crate::gpu) fn packet(at: u64, opcode: u32) -> Option<Packet> {
    if matches!(packet::rres_mode()?, RresMode::Shadow) {
        return Some(Packet { _shadow: Some(super::rres_w::packet(at, opcode)), _preflight: None });
    }
    LOCAL.with_borrow_mut(|local| {
        let r = local.as_mut()?;
        r.score.packets.fetch_add(1, Relaxed);
        let previous = r.packet;
        r.packet = (at, opcode, true);
        Some(Packet { _shadow: None, _preflight: Some(PreflightPacket(previous)) })
    })
}

pub(in crate::gpu) struct Packet {
    _shadow: Option<super::rres_w::Packet>,
    _preflight: Option<PreflightPacket>,
}
struct PreflightPacket((u64, u32, bool));
impl Drop for PreflightPacket {
    fn drop(&mut self) {
        LOCAL.with_borrow_mut(|local| {
            if let Some(r) = local {
                if self.0.2 {
                    r.packet = self.0;
                } else {
                    r.packet.2 = false;
                }
            }
        });
    }
}

#[inline]
pub(in crate::gpu) fn batch_close(batch: u64, site: &'static str, reason: &'static str) {
    match packet::rres_mode() {
        None => return,
        Some(RresMode::Shadow) => return super::rres_w::batch_close(batch, site, reason),
        Some(RresMode::Preflight) => {}
    }
    LOCAL.with_borrow_mut(|local| {
        let Some(r) = local else {
            return;
        };
        r.score.close_checks.fetch_add(1, Relaxed);
        let Some(p) = &mut r.part else {
            return;
        };
        let (at, opcode, inside) = r.packet;
        let on_member = inside && at == p.at;
        let between = p
            .next_at
            .is_some_and(|next| next < r.end && p.at <= at && at < next);
        if !on_member && !between {
            return;
        }
        let terminal = p.ended;
        let site = if site == "submit_for" && reason == "full" {
            "reserve"
        } else {
            site
        };
        let operation = OPERATIONS
            .iter()
            .position(|&op| op == (site, reason))
            .unwrap_or(UNKNOWN);
        // Only the member's own packet, on the part's first member, before its handover.
        let pre = on_member && p.member.ordinal == p.first && !p.handed && !terminal;
        let (id, first, claims) = (p.member, p.first, p.claims);
        let cause = cause_now().unwrap_or_else(|| Cause::new(
            if (site, reason) == ("reserve", "full") { Site::ReserveFull }
            else if terminal { Site::PartEnd }
            else if (site, reason) != ("submit_for", "sync") { Site::Other }
            else { Site::Unknown },
            Branch::None,
        ));
        r.finish_settled(None);
        r.score.receipts[cause.site() as usize][usize::from(!pre)].fetch_add(1, Relaxed);
        let settled = settles(pre, (site, reason), cause.site());
        let mut close = Close {
                id,
                incarnation: r.incarnation,
                first,
                at,
                opcode,
                between: !on_member,
                part_close: 0,
                operation,
                closing: (site, reason),
                from: batch,
                to: None,
                disposition: Disposition::Unresolved,
                deferred: false,
                claims,
                cause,
                pre,
        };
        if settled {
            // A read the draw made of its own operands: counted, not a move.
            r.flush_close(Disposition::Unresolved, None, false);
            r.score.settled_closes.fetch_add(1, Relaxed);
            r.score.settled_by[cause.site() as usize].fetch_add(1, Relaxed);
            r.settled = Some(Receipt { close, settled: true });
            return;
        }
        let n = r.score.closes.fetch_add(1, Relaxed);
        close.part_close = *r.part.as_mut().unwrap().first_close.get_or_insert(n);
        r.flush_close(Disposition::Unresolved, None, false);
        r.close = Some((n, close));
        if terminal { r.flush_close(Disposition::End, None, false); }
    });
}

#[inline]
pub(in crate::gpu) fn batch_open(batch: u64, recorded: bool, observation: route::BeginObservation, executor: u64) {
    match packet::rres_mode() {
        None => return,
        Some(RresMode::Shadow) => return super::rres_w::batch_open(batch, recorded, executor),
        Some(RresMode::Preflight) => {}
    }
    LOCAL.with_borrow_mut(|local| {
        if let Some(r) = local {
            r.score.open_checks.fetch_add(1, Relaxed);
            r.finish_settled(recorded.then_some(batch));
            if let Some((_, close)) = &r.close {
                let disposition = if recorded && observation == route::BeginObservation::Direct && batch != close.from {
                    Disposition::Reopen
                } else {
                    Disposition::Unresolved
                };
                let deferred = recorded && r.pending_reopen(batch)
                    .is_some_and(|reopen| observation == route::BeginObservation::Deferred(reopen));
                r.flush_close(disposition, recorded.then_some(batch), deferred);
            }
        }
    });
}

pub(in crate::gpu) fn repeat_setting_changed() {
    if let Some(score) = score(EPOCH.load(Relaxed)) {
        score.repeat_change.fetch_add(1, Relaxed);
    }
}

#[inline]
pub(in crate::gpu) fn repeat_draw() {
    if EPOCH.load(Relaxed) == 0 {
        return;
    }
    LOCAL.with_borrow(|local| {
        if let Some(r) = local {
            r.score.repeat_draws.fetch_add(1, Relaxed);
        }
    });
}

fn phase(claims: u64, attributed: bool) -> &'static str {
    if claims != 0 { "after_first" } else if attributed { "before_first" } else { "unproved" }
}

pub(super) fn probe(probes: usize, exhausted: bool, ticks: u64) {
    LOCAL.with_borrow(|local| {
        if let Some(r) = local {
            r.score.probe_lookups.fetch_add(1, Relaxed);
            r.score.probe_checks.fetch_add(probes as u64, Relaxed);
            r.score.probe_ticks.fetch_add(ticks, Relaxed);
            if exhausted {
                r.score.probe_exhausted.fetch_add(1, Relaxed);
            }
        }
    });
}

pub(super) fn unit_high(high: usize) {
    LOCAL.with_borrow(|local| {
        if let Some(r) = local {
            r.score.probe_high.fetch_max(high as u64, Relaxed);
        }
    });
}

pub(super) fn render_account(out: &mut String, view: &str, score: &Score, submissions: packet::SubmissionStatus, drain: Drain) -> (u64, u64, u64, bool) {
    let load = |value: &AtomicU64| value.load(Acquire);
    let matched = load(&score.matched);
    let unique = load(&score.seen);
    let repeats = load(&score.repeats);
    let foreign = load(&score.foreign);
    let missing = matched.saturating_sub(unique);
    let pending = score.pending_recordings();
    let begin_pending = load(&score.pending_begins);
    let packet::SubmissionStatus { losses: batches_lost, in_flight } = submissions;
    let (drain_status, pending, in_flight, begin_pending) = match drain {
        Drain::Complete => ("complete", pending, in_flight, begin_pending),
        Drain::Timeout { pending: recorded, in_flight: submitted, begin_pending: replaying } =>
            ("timeout", pending.max(recorded), in_flight.max(submitted), begin_pending.max(replaying)),
    };
    let lost = load(&score.lost) + unique.saturating_sub(matched) + batches_lost;
    let refused = load(&score.refused);
    let resolved = load(&score.resolved);
    let members = load(&score.visits);
    let _ = writeln!(out, "NPASS RRES_BATCH_LOSS label=W2 view={view} batches={batches_lost} in_flight={in_flight}");
    let _ = writeln!(
        out,
        "NPASS RRES_ACCOUNT label=W2 view={view} matched={matched} part_members={members} unique_seen={unique} repeat_attempts={repeats} foreign={foreign} missing={missing} pending={pending} lost={lost} in_flight={in_flight} first_refused={refused} resolved={resolved} begin_pending={begin_pending} drain={drain_status}"
    );
    let reconciled = matched > 0
        && matched == unique
        && unique == refused + resolved
        && members == unique + repeats + foreign
        && foreign + missing + pending + lost + in_flight == 0
        && matches!(drain, Drain::Complete);
    (matched, members, resolved, reconciled)
}

#[derive(Default)]
struct ReplayMoves {
    before: u64,
    after: u64,
    parts: u64,
    reopens: u64,
}

impl Score {
    fn replay_moves(&self, closes: u64) -> ReplayMoves {
        let mut totals = ReplayMoves::default();
        let mut parts = [0u64; MOVE_DETAILS.div_ceil(64)];
        for detail in self.details.iter().chain(&self.extra_moves).take(closes as usize) {
            if detail.flags.load(Acquire) & REPLAY_OK == 0 { continue; }
            let Some(mut close) = detail.close.read().filter(|close| close.deferred) else { continue; };
            close.disposition = Disposition::Reopen;
            totals.reopens += 1;
            if close.attributed() {
                if close.claims == 0 { totals.before += 1; } else { totals.after += 1; }
            }
            // A direct reopen may also have moved this part, even if that
            // particular close ran out of detail space.
            let anchor = self.close_detail(close.part_close).unwrap();
            if anchor.flags.load(Relaxed) & DIRECT_PART_MOVE == 0 {
                let part = close.part_close as usize;
                let bit = 1u64 << (part % 64);
                if parts[part / 64] & bit == 0 {
                    parts[part / 64] |= bit;
                    totals.parts += 1;
                }
            }
        }
        totals
    }
}

fn render_receipts(out: &mut String, view: &str, score: &Score, closes: u64) {
    let load = |value: &AtomicU64| value.load(Acquire);
    let hooks = ["pre", "post"];
    let (mut receipts, mut pre_hook, mut post_hook) = (0, 0, 0);
    for site in SITE_ALL {
        for (hook, name) in hooks.into_iter().enumerate() {
            let count = load(&score.receipts[site as usize][hook]);
            receipts += count;
            if hook == 0 { pre_hook += count; } else { post_hook += count; }
            if count == 0 { continue; }
            let settled = if hook == 0 { load(&score.settled_by[site as usize]) } else { 0 };
            let _ = writeln!(
                out,
                "NPASS RRES_CLOSE_SITE label=W2 view={view} site={} hook={name} receipts={count} settled={settled}",
                site.name()
            );
        }
    }
    let mut detailed = 0;
    for Receipt { close, settled } in score.receipt_details.iter().filter_map(Detail::read) {
        detailed += 1;
        let Close { id, at, opcode, between, closing: (operation, reason), from, to, cause, pre, .. } = close;
        let member = if between { format!("between({},{})", id.ordinal, id.ordinal + 1) } else { id.ordinal.to_string() };
        let to = to.map_or_else(|| "none".into(), |n| n.to_string());
        let _ = writeln!(
            out,
            "NPASS RRES_CLOSE_RECEIPT label=W2 view={view} receipt={detailed} site={} branch={} hook={} settled={} member={member} at={at:#x} opcode={opcode:#x} operation={operation}/{reason} from_batch={from} to_batch={to}",
            cause.site().name(), cause.branch().name(), hooks[usize::from(!pre)], u8::from(settled)
        );
    }
    let settled_closes = load(&score.settled_closes);
    let unknown = load(&score.receipts[Site::Unknown as usize][0]) + load(&score.receipts[Site::Unknown as usize][1]);
    let _ = writeln!(
        out,
        "NPASS RRES_CLOSE_SITE_TOTAL label=W2 view={view} receipts={receipts} closes={closes} settled_closes={settled_closes} pre_hook={pre_hook} post_hook={post_hook} unknown={unknown} detailed={detailed}"
    );
}

pub(super) fn render(out: &mut String, view: Option<u32>, flips: usize, score: &Score, submissions: packet::SubmissionStatus, drain: Drain) {
    let view = view.map_or_else(|| "unavailable".into(), |n| n.to_string());
    let load = |value: &AtomicU64| value.load(Acquire);
    let (matched, members, resolved, reconciled) = render_account(out, &view, score, submissions, drain);
    for d in score.duplicates.iter().filter_map(Detail::read) {
        let MemberId {
            producer,
            walk,
            ordinal,
            ..
        } = d.id;
        let _ = writeln!(
            out,
            "NPASS RRES_ACCOUNT_DETAIL label=W2 view={view} epoch={} producer={producer} walk={walk} member={ordinal} recordings={}/{} cause=repeat_identity attempts=2",
            score.epoch, d.first, d.next
        );
    }
    for AccountGap {
        id:
            MemberId {
                producer,
                walk,
                ordinal,
                ..
            },
        cause,
    } in score.gaps.iter().filter_map(Detail::read)
    {
        let _ = writeln!(
            out,
            "NPASS RRES_ACCOUNT_DETAIL label=W2 view={view} epoch={} producer={producer} walk={walk} member={ordinal} recordings=none cause={cause} attempts={}",
            score.epoch,
            u8::from(cause != "missing")
        );
    }
    score.routes.render(out, &view, matched, reconciled);
    let [sampled, clear_color, missing, metadata] = score.clear_causes.each_ref().map(load);
    let _ = writeln!(out,
        "NPASS RRES_CLEAR label=W2 view={view} sampled_image_or_table={sampled} depth_stencil_clear_with_color={clear_color} missing_cached_target={missing} uncertain_metadata={metadata}"
    );
    let closes = load(&score.closes);
    let detail_capacity = (score.details.len() + score.extra_moves.len()) as u64;
    // The complete drain holds no outstanding tape receipts. A late success
    // cannot upgrade any close in a timed-out report.
    let allow_replay = matches!(drain, Drain::Complete);
    let replay = if allow_replay { score.replay_moves(closes) } else { ReplayMoves::default() };
    let before = load(&score.proved_before_first) + replay.before;
    score.direct.render(
        out,
        &view,
        resolved,
        matched,
        reconciled && flips != 0 && closes <= detail_capacity
            && load(&score.events) == before,
        load(&score.repeat_draws),
        load(&score.repeat_change) != 0,
    );
    // No live reservation or paired span can be proved from the sealed plan.
    let _ = writeln!(
        out,
        "NPASS RRES_W2 label=W2 view={view} matched_members={matched} resolvable_members={resolved} resolvable_share=unavailable"
    );
    let format_start = super::rres_w::tick();
    let mut detailed = 0;
    let mut closes_detailed = 0;
    let mut attributed = 0;
    for (i, close) in score
        .details
        .iter()
        .chain(&score.extra_moves)
        .take(closes as usize)
        .enumerate()
        .filter_map(|(i, detail)| {
            let mut close = detail.close.read()?;
            if allow_replay && close.deferred && detail.flags.load(Acquire) & REPLAY_OK != 0 {
                close.disposition = Disposition::Reopen;
            }
            Some((i, close))
        })
    {
        closes_detailed += 1;
        let Close {
            id,
            incarnation,
            first,
            at,
            opcode,
            between,
            closing: (site, reason),
            from,
            to,
            disposition,
            claims,
            ..
        } = close;
        let member = if between { format!("between({},{})", id.ordinal, id.ordinal + 1) } else { id.ordinal.to_string() };
        let to = to.map_or_else(|| "none".into(), |n| n.to_string());
        let close_kind = disposition.name();
        let _ = writeln!(
            out,
            "NPASS RRES_CLOSE label=W2 view={view} event={} part={}/{}/{incarnation}/{first} member={member} at={at:#x} opcode={opcode:#x} operation={site}/{reason} from_batch={from} to_batch={to} claims={claims} disposition={close_kind}",
            i + 1, id.slot, id.walk
        );
        if disposition == Disposition::End { continue; }
        detailed += 1;
        attributed += u64::from(close.attributed());
        let _ = writeln!(
            out,
            "NPASS RRES_MOVE label=W2 view={view} event={} part={}/{}/{incarnation}/{first} member={member} at={at:#x} opcode={opcode:#x} operation={site}/{reason} from_batch={from} to_batch={to} phase={} claims={claims} begin_confirmed={}",
            i + 1,
            id.slot,
            id.walk,
            phase(claims, close.attributed()),
            u8::from(disposition == Disposition::Reopen)
        );
    }
    let mut overflow = 0;
    for (when, row) in score.overflow.iter().enumerate() {
        for (&(site, reason), count) in OPERATIONS.iter().zip(row) {
            let events = load(count);
            overflow += events;
            if events != 0 {
                let _ = writeln!(
                    out,
                    "NPASS RRES_MOVE_OVERFLOW label=W2 view={view} phase={} operation={site}/{reason} events={events}",
                    phase(when as u64, false)
                );
            }
        }
    }
    let parts = load(&score.moved_parts) + replay.parts;
    let ended = load(&score.terminal_closes);
    let reopens = load(&score.pairs) + replay.reopens;
    let continuation = closes.saturating_sub(ended + reopens);
    let lost = closes.saturating_sub(closes_detailed);
    let _ = writeln!(
        out,
        "NPASS RRES_CLOSE_TOTAL label=W2 view={view} closes={closes} confirmed_reopen={reopens} part_end={ended} unresolved_continuation={continuation} detailed={closes_detailed} lost={lost}"
    );
    render_receipts(out, &view, score, closes);
    let events = load(&score.events);
    let after = load(&score.after_first) + replay.after;
    let unproved = events.saturating_sub(before + after);
    let unknown = events.saturating_sub(attributed);
    let _ = writeln!(
        out,
        "NPASS RRES_MOVE_TOTAL label=W2 view={view} parts={parts} events={events} detailed={detailed} overflow={overflow} before_first={before} after_first={after} unproved={unproved} unknown={unknown}"
    );
    let _ = writeln!(
        out,
        "NPASS RRES rres_batch_moved label=W2 view={view} parts={parts}"
    );
    let _ = writeln!(
        out,
        "NPASS RRES_HANDOVER label=W2 view={view} settled_closes={} unhanded_parts={}",
        load(&score.settled_closes), load(&score.unhanded_parts)
    );
    let slots = super::rres_w::UNIT_CAP;
    let limit = super::rres_w::W2_PROBES;
    let (lookups, probes, hits, high) = (
        load(&score.probe_lookups),
        load(&score.probe_checks),
        load(&score.probe_exhausted),
        load(&score.probe_high),
    );
    let hz = crate::hle::kernel::time::tsc_hz().max(1) as f64;
    let format = super::rres_w::tick().wrapping_sub(format_start) as f64 * 1e6 / hz;
    let (packets, checks, opens, pairs) = (
        load(&score.packets),
        load(&score.close_checks),
        load(&score.open_checks),
        reopens,
    );
    let _ = writeln!(
        out,
        "NPASS RRES_MOVE_COST label=W2 view={view} packets={packets} members={members} close_checks={checks} closes={closes} open_checks={opens} pairs={pairs} detailed={closes_detailed} overflow={lost} on_us_per_flip=0.000 off_us_per_flip=0.000 delta_us_per_flip=0.000 format_us={format:.3} paired=0"
    );
    let us = load(&score.probe_ticks) as f64 * 1e6 / hz / flips.max(1) as f64;
    let _ = writeln!(
        out,
        "NPASS RRES_PROBES label=W2 view={view} slots={slots} limit={limit} lookups={lookups} probes={probes} exhausted={hits} high_water={high} lookup_us_per_flip={us:.3}"
    );
    // No prefix has the independently sealed resource plan on this tree.
    let _ = writeln!(
        out,
        "NPASS RRES_PAIR label=W2 view={view} parts=0 members=0 unpaired={resolved} rres_us=0.000 old_bind_us=0.000 rres_begin_us=0.000 refused_open_us=0.000"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rres_w2_checks_the_selected_index_window_after_a_home_miss() {
        let report = |source| {
            let score = Arc::new(Score::default());
            let at = 0x8000;
            let recording = Recording {
                score: score.clone(), incarnation: 1, end: at + 20, part: None,
                packet: (at, 0x25, true), close: None, settled: None,
            };
            let previous = LOCAL.replace(Some(recording));
            let first = AtomicU32::new(0);
            let id = MemberId { slot: 1, producer: 2, walk: 3, ordinal: 0 };
            member(&score, id, &first, at, None, true,
                Refusal::Base(super::super::rres_w::Reason::NoPlan), Some(true));
            index_extent(0x1080, 0x80, source);
            LOCAL.replace(previous);
            let mut out = String::new();
            score.routes.render(&mut out, "6", 1, true);
            out.lines().find(|line| line.contains("reason=resolver_full_range_unproven count=any"))
                .unwrap().to_owned()
        };
        let mapped = report(IndexSource::Mapped(Some((0x1000, 0x1100))));
        assert!(mapped.contains("members=0"), "{mapped}");
        assert!(report(IndexSource::Mapped(Some((0x1000, 0x10ff)))).contains("members=1"));
        assert!(report(IndexSource::Mapped(None)).contains("members=1"));
    }

    #[test]
    fn rres_w2_recording_cells_follow_physical_chunks() {
        let cells = unsafe { super::super::readers::pool::DemandZero::try_new(64) }.unwrap();
        let score = Score { first_recordings: Some(cells), ..Score::default() };
        let a = MemberId { slot: 1, producer: 2, walk: 3, ordinal: 31 };
        let b = MemberId { slot: 2, producer: 2, walk: 4, ordinal: 0 };
        let reason = Refusal::Base(super::super::rres_w::Reason::NoPlan);
        score.visit(a, score.cell(31), 4, true, reason, Some(true));
        score.visit(a, score.cell(31), 5, true, reason, Some(true));
        score.visit(b, score.cell(32), 6, true, reason, Some(true));
        assert_eq!(score.repeats.load(Relaxed), 1);
        score.release_slot(b.slot, b.producer, b.walk, [32].into_iter());
        assert_eq!(score.gap_count.load(Relaxed), 0);
        score.reset([31].into_iter());
        assert_eq!(score.cell(31).load(Relaxed), 0);
        assert_eq!(score.cell(32).load(Relaxed), 6);
        score.visit(b, score.cell(31), 7, true, reason, Some(true));
        assert_eq!(score.repeats.load(Relaxed), 1);
        assert_eq!(score.seen.load(Relaxed), 3);
    }

    #[test]
    fn rres_w2_counts_repeat_identity_once_across_recordings() {
        let score = Score::default();
        let member = MemberId {
            slot: 37,
            producer: 1,
            walk: 151,
            ordinal: 3,
        };
        let first = AtomicU32::new(0);
        score.admit(1);
        score.visit(
            member,
            &first,
            4,
            true,
            Refusal::Base(super::super::rres_w::Reason::NoPlan),
            Some(true),
        );
        score.visit(
            member,
            &first,
            5,
            true,
            Refusal::Base(super::super::rres_w::Reason::NoPlan),
            Some(true),
        );
        assert_eq!(score.seen.load(Relaxed), 1);
        assert_eq!(score.refused.load(Relaxed), 1);
        assert_eq!(score.repeats.load(Relaxed), 1);
        let duplicate = score.duplicates[0].read().unwrap();
        assert_eq!(
            (duplicate.id, duplicate.first, duplicate.next),
            (member, 4, 5)
        );
    }

    #[test]
    fn rres_w2_replay_proof_keeps_one_part_and_the_original_claim_phase() {
        let score = Score::for_epoch(7);
        let mut close = Close {
            id: MemberId { slot: 1, producer: 2, walk: 3, ordinal: 0 },
            incarnation: 4, first: 0, at: 0x1000, opcode: 0x25, between: false, part_close: 0,
            operation: 2, closing: ("submit_for", "sync"), from: 10, to: Some(11),
            disposition: Disposition::Unresolved, deferred: true, claims: 0,
            cause: Cause::new(Site::Unknown, Branch::None), pre: false,
        };
        let first = close.reopen(7, 0, 11);
        assert!(score.admit_begin(first));
        assert!(!score.admit_begin(first));
        assert!(!score.admit_begin(close.reopen(8, 1, 12)));
        assert!(!score.admit_begin(close.reopen(7, DETAILS as u64, 11)));
        assert_eq!(score.pending_begins.load(Relaxed), 1);
        score.settle_begin(first, Some(true));
        score.record_close(0, close); // Playback can beat the recording-side acknowledgement.
        close.from = 11;
        close.to = Some(12);
        close.claims = 1;
        let second = close.reopen(7, 1, 12);
        assert!(score.admit_begin(second));
        score.record_close(1, close);
        score.settle_begin(second, Some(true));
        assert_eq!(score.pending_begins.load(Relaxed), 0);
        let ReplayMoves { before, after, parts, reopens } = score.replay_moves(2);
        assert_eq!((before, after, parts, reopens), (1, 1, 1, 2));
        score.details[0].flags.fetch_or(DIRECT_PART_MOVE, Relaxed);
        assert_eq!(score.replay_moves(2).parts, 0);
    }

    #[test]
    fn rres_w2_keeps_exact_overflow_after_sixteen_closes() {
        let score = Score::default();
        for n in 0..18 {
            score.record_close(
                n,
                Close {
                    id: MemberId {
                        slot: 37,
                        producer: 1,
                        walk: 11,
                        ordinal: n as usize,
                    },
                    incarnation: 1,
                    first: 0,
                    at: n,
                    opcode: 0,
                    between: false,
                    part_close: n,
                    operation: 1,
                    closing: ("reserve", "full"),
                    from: n,
                    to: Some(n + 1),
                    disposition: Disposition::Reopen,
                    deferred: false,
                    claims: u64::from(n == 17),
                    cause: Cause::new(Site::Unknown, Branch::None),
                    pre: false,
                },
            );
        }
        assert_eq!(score.details.iter().filter_map(|detail| detail.close.read()).count(), 16);
        assert_eq!(score.overflow[0][1].load(Relaxed), 1);
        assert_eq!(score.overflow[1][1].load(Relaxed), 1);
        assert_eq!(score.proved_before_first.load(Relaxed), 16);
    }
}
