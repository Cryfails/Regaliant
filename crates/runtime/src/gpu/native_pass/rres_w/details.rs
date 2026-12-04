use super::{Part, Scratch, SyncBranch, SyncOutcome, Walk};
use super::super::rres_w2::Detail;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, AcqRel, Relaxed, Release}};
use parking_lot::RwLock;

const RANGE_ROWS: usize = 32_768;
const MOVE_ROWS: usize = 8192;
static WINDOW: RwLock<Option<Log>> = RwLock::new(None);
const CLAIMED: u64 = 1 << 63;
static SYNC_ARM: AtomicU64 = AtomicU64::new(0);

struct Log {
    epoch: u64,
    range_count: AtomicU64,
    ranges: Box<[Detail<Ranges>]>,
    move_count: AtomicU64,
    moves: Box<[Detail<Move>]>,
    sync: Option<SyncSlot>,
}

#[derive(Clone, Copy)]
pub(super) struct SyncCause {
    pub walk: Walk,
    pub first: usize,
    pub member: usize,
    pub draw: u64,
    pub packet: u64,
    pub opcode: u32,
    pub scope_end: u64,
    pub worker: bool,
    pub executor: u64,
    pub batch: u64,
    pub why: usize,
    pub rd_cp_ind: bool,
    pub branch: SyncBranch,
    pub outcome: SyncOutcome,
}

#[derive(Default)]
struct SyncSlot {
    cause: Detail<SyncCause>,
    following: Detail<u64>,
}

pub(super) struct SyncFollow {
    executor: u64,
    batch: u64,
}

impl SyncFollow {
    pub(super) fn matches(&self, executor: u64, movement: &Move) -> bool {
        self.executor == executor && self.batch == movement.from
            && movement.operation == Some(("submit_for", "sync"))
    }
}

pub(in crate::gpu::native_pass) fn arm_sync_cause(epoch: u64) {
    SYNC_ARM.store(epoch, Release);
}

#[inline]
pub(in crate::gpu) fn sync_cause_epoch() -> u64 {
    let state = SYNC_ARM.load(Acquire);
    if state & CLAIMED == 0 { state } else { 0 }
}

pub(super) fn capture(epoch: u64, cause: impl FnOnce() -> SyncCause) -> Option<SyncFollow> {
    // Claim before the try-read so report can distinguish contention from no match.
    SYNC_ARM.compare_exchange(epoch, epoch | CLAIMED, AcqRel, Relaxed).ok()?;
    let window = WINDOW.try_read()?;
    let slot = window.as_ref().filter(|log| log.epoch == epoch)?.sync.as_ref()?;
    let cause = cause();
    slot.cause.save(cause);
    matches!(cause.outcome, SyncOutcome::Submit(_)).then(|| SyncFollow {
        executor: cause.executor, batch: cause.batch,
    })
}

impl SyncSlot {
    fn render(&self, out: &mut String, label: &str, view: &str, epoch: u64, claimed: bool) {
        if let Some(cause) = self.cause.read() {
            let SyncCause { walk: (_, producer, walk), first, member, draw, packet, opcode,
                scope_end, worker, executor, batch, why, rd_cp_ind, branch, outcome } = cause;
            let recorder = if worker { "worker" } else { "main" };
            let rd_cp_ind = u8::from(rd_cp_ind);
            let (outcome, seq) = match outcome {
                SyncOutcome::Submit(seq) => ("main_submit", seq),
                SyncOutcome::GiveBack => ("deferred_giveback", 0),
            };
            let branch = match branch {
                SyncBranch::HomeWriteback => "home_writeback",
                SyncBranch::OwnWrites => "own_writes",
            };
            let to_batch = self.following.read().map_or_else(|| "none".into(), |n| n.to_string());
            let _ = writeln!(out, "NPASS RRES_SYNC_CAUSE label={label} view={view} epoch={epoch} capacity=1 status=recorded lost=0 reason=none part={epoch}/{producer}/{walk}/{first} member={member} draw={draw:#x} packet={packet:#x} opcode={opcode:#x} scope_end={scope_end:#x} recorder={recorder} recording={executor}/{batch} from_batch={batch} to_batch={to_batch} phase=before_first claims=0 sync_why={why} rd_cp_ind={rd_cp_ind} branch={branch} outcome={outcome} submit_seq={seq}");
        } else {
            let (status, lost, reason) = if claimed { ("lost", 1, "receipt_unpublished") } else { ("empty", 0, "no_match") };
            let _ = writeln!(out, "NPASS RRES_SYNC_CAUSE label={label} view={view} epoch={epoch} capacity=1 status={status} lost={lost} reason={reason}");
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Move {
    walk: Walk,
    first: usize,
    member: usize,
    at: u64,
    opcode: u32,
    operation: Option<(&'static str, &'static str)>,
    from: u64,
    to: u64,
}

impl Move {
    pub(super) fn closed(part: &Part, at: u64, opcode: u32, from: u64, site: &'static str, reason: &'static str) -> Self {
        let site = if site == "submit_for" && reason == "full" { "reserve" } else { site };
        Self { walk: part.walk, first: part.first, member: part.last, at, opcode, operation: Some((site, reason)), from, to: from }
    }

    pub(super) fn unattributed(part: &Part, at: u64, opcode: u32, from: u64, to: u64) -> Self {
        Self { walk: part.walk, first: part.first, member: part.last, at, opcode,
            operation: None, from, to }
    }

    fn render(self, out: &mut String, label: &str, view: &str) {
        let (epoch, producer, walk) = self.walk;
        let Self { first, member, at, opcode, from, to, .. } = self;
        let (site, reason) = self.operation.unwrap_or(("unknown", "unknown"));
        let phase = if self.operation.is_some() { "before_first" } else { "unknown" };
        let _ = writeln!(out, "NPASS RRES_MOVE label={label} view={view} part={epoch}/{producer}/{walk}/{first} member={member} at={at:#x} opcode={opcode:#x} operation={site}/{reason} from_batch={from} to_batch={to} phase={phase} claims=0");
    }
}

#[derive(Default)]
pub(super) struct Closes { pending: Option<Move> }
impl Closes {
    pub(super) fn discard_pending(&mut self) { self.pending = None; }
    pub(super) fn close(&mut self, close: Move) { self.pending = Some(close); }
    pub(super) fn sync_closed(&self, batch: u64, at: u64) -> bool {
        self.pending.is_some_and(|close| close.from == batch && close.at == at
            && close.operation == Some(("submit_for", "sync")))
    }
    pub(super) fn reopen(&mut self, to: u64) -> Option<Move> {
        let mut close = self.pending.take().filter(|close| close.from != to)?;
        close.to = to;
        Some(close)
    }
}

#[derive(Clone, Copy)]
struct Ranges {
    walk: Walk,
    first: usize,
    shortened: bool,
    counts: [u32; 5],
}

impl Ranges {
    fn count(scratch: Option<&Scratch>) -> [u32; 5] {
        let mut counts = [0; 5];
        if let Some(scratch) = scratch {
            for probe in scratch.ranges.iter(&scratch.ids) {
                let resolved = matches!(probe.answer, Some(Ok(_)));
                counts[0] += 1;
                counts[1] += u32::from(resolved);
                counts[2] += u32::from(probe.reached);
                counts[3] += u32::from(probe.reached && resolved);
                counts[4] += u32::from(probe.compared);
            }
        }
        counts
    }

    fn render(&self, out: &mut String, label: &str, view: &str) {
        let (epoch, producer, walk) = self.walk;
        let first = self.first;
        let shortened = u8::from(self.shortened);
        let [prepared, prepared_resolved, reached, reached_resolved, witnessed] = self.counts;
        let _ = writeln!(out, "NPASS RRES_PART_RANGES label={label} view={view} epoch={epoch} producer={producer} walk={walk} first={first} shortened={shortened} prepared={prepared} prepared_resolved={prepared_resolved} reached={reached} reached_resolved={reached_resolved} witnessed={witnessed}");
    }
}

pub(in crate::gpu::native_pass) fn arm(epoch: u64) {
    *WINDOW.write() = Some(Log {
        epoch,
        range_count: AtomicU64::new(0),
        ranges: (0..RANGE_ROWS).map(|_| Detail::default()).collect(),
        move_count: AtomicU64::new(0),
        moves: (0..MOVE_ROWS).map(|_| Detail::default()).collect(),
        sync: (sync_cause_epoch() == epoch).then(SyncSlot::default),
    });
}

pub(in crate::gpu::native_pass) fn discard() {
    let mut window = WINDOW.write();
    SYNC_ARM.store(0, Release);
    drop(window.take());
}

pub(super) fn movement(epoch: u64, movement: Move, sync_follow: bool) {
    let Some(window) = WINDOW.try_read() else { return; };
    let Some(log) = window.as_ref().filter(|log| log.epoch == epoch) else { return; };
    let next = log.move_count.fetch_add(1, Relaxed);
    if let Some(slot) = log.moves.get(next as usize) {
        slot.save(movement);
        // Only the part that recorded the cause can publish its successor. Reuse
        // the move's admission so a successor always has a matching move row.
        if sync_follow && let Some(sync) = &log.sync { sync.following.save(movement.to); }
    }
}

pub(super) fn ranges(part: &Part, scratch: Option<&Scratch>) {
    let Some(window) = WINDOW.try_read() else { return; };
    let Some(log) = window.as_ref().filter(|log| log.epoch == part.walk.0) else { return; };
    let next = log.range_count.fetch_add(1, Relaxed);
    if let Some(slot) = log.ranges.get(next as usize) {
        slot.save(Ranges { walk: part.walk, first: part.first, shortened: part.shortened, counts: Ranges::count(scratch) });
    }
}

pub(super) fn render(out: &mut String, label: &str, view: &str, epoch: u64, parts: u64, moved: u64) {
    let mut window = WINDOW.write();
    let mut published = 0_u64;
    let (mut events, mut detailed, mut unknown) = (0_u64, 0_u64, 0_u64);
    if window.as_ref().is_some_and(|log| log.epoch == epoch) && let Some(log) = window.take() {
        let claimed = log.sync.as_ref().is_some_and(|_| SYNC_ARM.swap(0, AcqRel) == (epoch | CLAIMED));
        drop(window);
        if let Some(sync) = &log.sync { sync.render(out, label, view, epoch, claimed); }
        for row in log.ranges.iter().take(log.range_count.load(Relaxed) as usize).filter_map(Detail::read) {
            row.render(out, label, view);
            published += 1;
        }
        events = log.move_count.load(Relaxed);
        for row in log.moves.iter().take(events as usize).filter_map(Detail::read) {
            row.render(out, label, view);
            detailed += 1;
            unknown += u64::from(row.operation.is_none());
        }
    }
    let lost = parts.saturating_sub(published);
    let _ = writeln!(out, "NPASS RRES_PART_RANGES_TOTAL label={label} view={view} parts={parts} published={published} lost={lost} capacity={RANGE_ROWS}");
    let lost = events.max(moved).saturating_sub(detailed);
    let _ = writeln!(out, "NPASS RRES_MOVE_DETAIL_TOTAL label={label} view={view} parts={moved} events={events} detailed={detailed} unknown={unknown} lost={lost} capacity={MOVE_ROWS}");
}

#[cfg(test)]
#[test]
fn rres_w0_sync_cause_names_a_lost_receipt() {
    let _test = super::tests::WINDOW_TESTS.lock();
    let epoch = 46;
    arm_sync_cause(epoch);
    arm(epoch);
    {
        let _window = WINDOW.write();
        assert!(capture(epoch, || panic!("busy receipt slot")).is_none());
    }
    assert!(capture(epoch, || panic!("the one claim was consumed")).is_none());
    let mut out = String::new();
    render(&mut out, "W0", "1", epoch, 0, 0);
    assert!(out.contains("capacity=1 status=lost lost=1 reason=receipt_unpublished"));
}

#[cfg(test)]
#[test]
fn rres_w_shortened_part_reports_unreached_prepared_ranges() {
    use super::{Handle, IndexRange};
    let mut scratch = Scratch::new();
    scratch.fill((0..3).map(|i| (0, Ok(Some(IndexRange { base: 0x1000 + 4 * i, bytes: 4 })))));
    for i in 0..scratch.ranges.len() {
        scratch.ranges.get_mut(i, &scratch.ids).unwrap().answer = Some(Ok(Handle([1, 0, 4])));
    }
    for i in 0..2 {
        scratch.reach_index(i);
        scratch.ranges.get_mut(i, &scratch.ids).unwrap().compared = true;
    }
    let mut out = String::new();
    Ranges { walk: (8, 2, 3), first: 0, shortened: true, counts: Ranges::count(Some(&scratch)) }.render(&mut out, "W0", "6");
    assert!(out.contains("shortened=1 prepared=3 prepared_resolved=3 reached=2 reached_resolved=2 witnessed=2"));
    scratch.reach_index(2);
    scratch.ranges.get_mut(2, &scratch.ids).unwrap().compared = true;
    Ranges { walk: (8, 2, 4), first: 0, shortened: false, counts: Ranges::count(Some(&scratch)) }.render(&mut out, "W0", "6");
    assert!(out.contains("shortened=0 prepared=3 prepared_resolved=3 reached=3 reached_resolved=3 witnessed=3"));
}

#[cfg(test)]
#[test]
fn rres_w_forced_move_reports_close_and_new_serial_against_stable_control() {
    let mut timeline = Closes::default();
    assert!(timeline.reopen(29).is_none());
    let close = Move { walk: (5, 2, 10), first: 1, member: 2, at: 0x1014, opcode: 0x38,
        operation: Some(("reserve", "full")), from: 29, to: 29 };
    timeline.close(close);
    assert!(timeline.reopen(29).is_none());
    timeline.close(close);
    let mut out = String::new();
    timeline.reopen(30).unwrap().render(&mut out, "W0", "1");
    assert!(timeline.reopen(30).is_none());
    assert!(out.contains("operation=reserve/full from_batch=29 to_batch=30 phase=before_first claims=0"));
}
