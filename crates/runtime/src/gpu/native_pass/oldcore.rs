//! Packet-off family 1 timing. Accepted issue identity is shared with the
//! old submission origin. Recording only takes ownership of prebuilt links.
use std::cell::{Cell, RefCell, UnsafeCell};
use std::fmt::Write;
use std::sync::Arc;
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(u8)]
pub(super) enum Mode {
    #[default]
    Off,
    Match,
    Timed,
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(usize)]
pub(in crate::gpu) enum Path {
    Full,
    Repeat,
    Append,
    #[default]
    Unknown,
}
#[derive(Clone, Copy)]
#[repr(usize)]
pub(in crate::gpu) enum Segment {
    Decode,
    Index,
    Pipeline,
    Resource,
    State,
    Emit,
    TailIndex,
    AppendSetup,
}
pub(super) const SEGMENTS: usize = 8;
const PHASES: [&str; 4] = ["decode", "bind", "pipeline_state", "emit"];
const GROUP: [usize; SEGMENTS] = [0, 1, 2, 1, 2, 3, 1, 0];
const PATHS: [&str; 4] = ["full", "repeat", "append", "unknown"];
const THREADS: [&str; 2] = ["worker", "main"];
pub(super) const ISSUE_CAP: usize = 512;
const LINKS: usize = 2;
const PATH_THREAD: usize = PATHS.len() * THREADS.len();

static ACTIVE: AtomicU64 = AtomicU64::new(0);
static COUNTER_EPOCH: AtomicU64 = AtomicU64::new(0);
static CUT_CPU: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static CUT_ARMED: AtomicBool = AtomicBool::new(false);
static CAPTURED: AtomicU64 = AtomicU64::new(0);
static MATCHED: AtomicU64 = AtomicU64::new(0);
static ISSUE_DROPS: AtomicU64 = AtomicU64::new(0);
static ADDRESS_PEAK: AtomicU64 = AtomicU64::new(0);
static ISSUE_PEAK: AtomicU64 = AtomicU64::new(0);
static LINK_DROPS: AtomicU64 = AtomicU64::new(0);
static LINK_PEAK: AtomicU64 = AtomicU64::new(0);
static UNPUBLISHED_ORIGINS: AtomicU64 = AtomicU64::new(0);
static PENDING_LINKS: AtomicU64 = AtomicU64::new(0);
static COUNTS: [Rows; PATH_THREAD] = [const { Rows::new() }; PATH_THREAD];

#[derive(Clone, Copy, Default)]
struct Measure {
    attempts: u64,
    ticks: u64,
    replays: u64,
    failed: u64,
    reached: [u64; SEGMENTS],
    samples: [u64; SEGMENTS],
    sample_ticks: [u64; SEGMENTS],
}
struct Rows {
    attempts: AtomicU64,
    ticks: AtomicU64,
    replays: AtomicU64,
    failed: AtomicU64,
    members: AtomicU64,
    discarded: AtomicU64,
    reached: [AtomicU64; SEGMENTS],
    samples: [AtomicU64; SEGMENTS],
    sample_ticks: [AtomicU64; SEGMENTS],
}
impl Rows {
    const fn new() -> Self {
        Self {
            attempts: AtomicU64::new(0),
            ticks: AtomicU64::new(0),
            replays: AtomicU64::new(0),
            failed: AtomicU64::new(0),
            members: AtomicU64::new(0),
            discarded: AtomicU64::new(0),
            reached: [const { AtomicU64::new(0) }; SEGMENTS],
            samples: [const { AtomicU64::new(0) }; SEGMENTS],
            sample_ticks: [const { AtomicU64::new(0) }; SEGMENTS],
        }
    }
    fn clear(&self) {
        for a in [
            &self.attempts,
            &self.ticks,
            &self.replays,
            &self.failed,
            &self.members,
            &self.discarded,
        ]
        .into_iter()
        .chain(&self.reached)
        .chain(&self.samples)
        .chain(&self.sample_ticks)
        {
            a.store(0, Relaxed);
        }
    }
    fn add(&self, m: Measure) {
        for (to, value) in [
            (&self.attempts, m.attempts),
            (&self.ticks, m.ticks),
            (&self.replays, m.replays),
            (&self.failed, m.failed),
        ]
        .into_iter()
        .chain(self.reached.iter().zip(m.reached))
        .chain(self.samples.iter().zip(m.samples))
        .chain(self.sample_ticks.iter().zip(m.sample_ticks))
        {
            if value != 0 {
                to.fetch_add(value, Relaxed);
            }
        }
    }
}

pub(super) fn arm(epoch: u64, mode: Mode, meter_price: bool) {
    for a in [
        &CAPTURED,
        &MATCHED,
        &ISSUE_DROPS,
        &ADDRESS_PEAK,
        &ISSUE_PEAK,
        &LINK_DROPS,
        &LINK_PEAK,
        &UNPUBLISHED_ORIGINS,
        &PENDING_LINKS,
    ]
    .into_iter()
    .chain(&CUT_CPU)
    {
        a.store(0, Relaxed);
    }
    for row in &COUNTS {
        row.clear();
    }
    COUNTER_EPOCH.store(epoch, Release);
    CUT_ARMED.store(meter_price, Release);
    if mode != Mode::Off {
        ACTIVE.store((epoch << 2) | mode as u64, Release);
        super::span::GATE.fetch_or(super::span::OLDCORE_WALKS, Release);
    }
}
pub(super) fn stop() {
    ACTIVE.store(0, Release);
    CUT_ARMED.store(false, Release);
    super::span::GATE.fetch_and(!super::span::OLDCORE_WALKS, Release);
}
pub(super) fn armed(epoch: u64) -> bool {
    epoch != 0 && ACTIVE.load(Acquire) >> 2 == epoch
}
pub(super) fn issue_drop() {
    ISSUE_DROPS.fetch_add(1, Relaxed);
}
pub(super) fn issued() {
    CAPTURED.fetch_add(1, Relaxed);
}

pub(super) fn issue_peak(count: usize) {
    ADDRESS_PEAK.fetch_max(count as u64, Relaxed);
}

struct Link {
    used: AtomicBool,
    // Exactly one Receipt owns a checked-out Link, including its next link.
    next: UnsafeCell<Option<Receipt>>,
}
unsafe impl Sync for Link {}
impl Link {
    fn new() -> Self {
        Self {
            used: AtomicBool::new(false),
            next: UnsafeCell::new(None),
        }
    }
}
struct Issue {
    at: u64,
    attempted: AtomicBool,
    done: AtomicBool,
    links: [Link; LINKS],
}
pub(super) struct Issues {
    epoch: u64,
    sample: usize,
    issues: Box<[Issue]>,
}
impl Issues {
    pub(super) fn new(
        epoch: u64,
        sample: usize,
        addresses: impl ExactSizeIterator<Item = u64>,
    ) -> Arc<Self> {
        ISSUE_PEAK.fetch_max(addresses.len() as u64, Relaxed);
        let issues = addresses
            .map(|at| Issue {
                at,
                attempted: AtomicBool::new(false),
                done: AtomicBool::new(false),
                links: std::array::from_fn(|_| Link::new()),
            })
            .collect();
        Arc::new(Self {
            epoch,
            sample,
            issues,
        })
    }
    pub(super) fn find(&self, at: u64) -> Option<usize> {
        self.issues.binary_search_by_key(&at, |item| item.at).ok()
    }
}

struct Receipt {
    issues: Arc<Issues>,
    index: usize,
    link: usize,
    row: usize,
}
impl Receipt {
    fn node(&self) -> &Link {
        &self.issues.issues[self.index].links[self.link]
    }
}
#[derive(Default)]
pub(in crate::gpu) struct Batch {
    head: UnsafeCell<Option<Receipt>>,
    terminal: AtomicBool,
}
// Recording has exclusive &mut access. Only the winning terminal transition
// may drain the received chain, even if teardown and submission race.
unsafe impl Sync for Batch {}
impl Batch {
    fn append(&mut self, receipt: Receipt) {
        // This node was acquired in recorded(); submitting sees it only
        // after this batch leaves the recording thread.
        unsafe { *receipt.node().next.get() = self.head.get_mut().take() };
        *self.head.get_mut() = Some(receipt);
    }
    pub(in crate::gpu) fn settle(&self, submitted: bool) {
        if self.terminal.swap(true, AcqRel) {
            return;
        }
        let head = unsafe { &mut *self.head.get() };
        while let Some(receipt) = head.take() {
            *head = unsafe { (*receipt.node().next.get()).take() };
            if COUNTER_EPOCH.load(Acquire) == receipt.issues.epoch {
                if submitted {
                    if !receipt.issues.issues[receipt.index].done.swap(true, AcqRel) {
                        COUNTS[receipt.row].members.fetch_add(1, Relaxed);
                    }
                } else {
                    COUNTS[receipt.row].discarded.fetch_add(1, Relaxed);
                }
                PENDING_LINKS.fetch_sub(1, Release);
            }
            receipt.node().used.store(false, Release);
        }
    }
}
impl Drop for Batch {
    fn drop(&mut self) {
        self.settle(false);
    }
}

struct Attempt {
    issues: Arc<Issues>,
    index: usize,
    timed: bool,
    thread: usize,
    replay: bool,
    path: Path,
    emitted: bool,
    sample: usize,
    reached: u8,
    started: u64,
    sample_ticks: Option<u64>,
}
#[derive(Default)]
struct Totals {
    epoch: u64,
    rows: [Measure; PATH_THREAD],
}
thread_local! {
    static ATTEMPT: RefCell<Option<Attempt>> = const { RefCell::new(None) };
    static LOCAL: RefCell<Totals> = const { RefCell::new(Totals { epoch: 0, rows: [Measure {
        attempts: 0, ticks: 0, replays: 0, failed: 0, reached: [0; SEGMENTS],
        samples: [0; SEGMENTS], sample_ticks: [0; SEGMENTS],
    }; PATH_THREAD] }) };
    static IN_BODY: Cell<bool> = const { Cell::new(false) };
}
#[inline]
fn clock() -> u64 {
    unsafe {
        use core::arch::x86_64::{_mm_lfence, _rdtsc};
        _mm_lfence();
        let tick = _rdtsc();
        _mm_lfence();
        tick
    }
}
fn find(at: u64, main: bool, flags: u64) -> Option<Attempt> {
    super::span::with_pricing_origin(|origin| {
        let (issues, index) = origin.oldcore_issue(at, flags >> 2)?;
        let item = &issues.issues[index];
        let prior = item.attempted.swap(true, Relaxed);
        if !prior {
            MATCHED.fetch_add(1, Relaxed);
        }
        Some(Attempt {
            issues: Arc::clone(issues),
            index,
            timed: flags & 3 == Mode::Timed as u64,
            thread: usize::from(main),
            replay: prior || origin.replay != 0,
            path: Path::Unknown,
            emitted: false,
            sample: issues.sample,
            reached: 0,
            started: 0,
            sample_ticks: None,
        })
    })
}

/// Kept at the existing packet-body entry, after the family lookup.
#[inline]
pub(in crate::gpu) fn packet<T>(
    opcode: u32,
    n: u64,
    at: u64,
    main: bool,
    body: impl FnOnce() -> T,
) -> T {
    let flags = ACTIVE.load(Relaxed);
    if flags == 0 {
        return body();
    }
    let attempt = (opcode == crate::hle::libs::agc_cmd::op::DRAW_INDEX_INDIRECT && n == 4)
        .then(|| find(at, main, flags))
        .flatten();
    if attempt.is_none() && !IN_BODY.get() {
        return body();
    }
    measured(attempt, body)
}

fn measured<T>(attempt: Option<Attempt>, body: impl FnOnce() -> T) -> T {
    // A recursive packet cannot borrow or assign the enclosing attempt.
    let previous_body = IN_BODY.replace(attempt.is_some());
    let Some(attempt) = attempt else {
        let result = body();
        IN_BODY.set(previous_body);
        return result;
    };
    let timed = attempt.timed;
    let decode = attempt.sample == Segment::Decode as usize;
    LOCAL.with_borrow_mut(|tally| {
        if tally.epoch != attempt.issues.epoch {
            *tally = Totals {
                epoch: attempt.issues.epoch,
                ..Totals::default()
            };
            UNPUBLISHED_ORIGINS.fetch_add(1, Relaxed);
        }
    });
    let old = ATTEMPT.replace(Some(attempt));
    let start = if timed { clock() } else { 0 };
    let result = body();
    let end = if timed { clock() } else { 0 };
    IN_BODY.set(previous_body);
    if let Some(mut a) = ATTEMPT.replace(old) {
        if timed && decode {
            a.sample_ticks = Some(a.sample_ticks.unwrap_or(end).saturating_sub(start));
        }
        if timed && a.started != 0 && a.sample_ticks.is_none() {
            a.sample_ticks = Some(end.saturating_sub(a.started));
        }
        if timed {
            a.reached |= 1 << Segment::Decode as usize;
        }
        LOCAL.with_borrow_mut(|tally| {
            let row = &mut tally.rows[a.path as usize * 2 + a.thread];
            row.attempts += 1;
            row.ticks += end.saturating_sub(start);
            row.replays += u64::from(a.replay);
            row.failed += u64::from(!a.emitted);
            if timed {
                for segment in 0..SEGMENTS {
                    row.reached[segment] += u64::from(a.reached & (1 << segment) != 0);
                }
                if let Some(ticks) = a.sample_ticks {
                    row.samples[a.sample] += 1;
                    row.sample_ticks[a.sample] += ticks;
                }
            }
        });
    }
    result
}

pub(super) fn flush() {
    if ACTIVE.load(Relaxed) == 0 && UNPUBLISHED_ORIGINS.load(Relaxed) == 0 {
        return;
    }
    LOCAL.with_borrow_mut(|tally| {
        if tally.epoch == 0 {
            return;
        }
        let tally = std::mem::take(tally);
        if tally.epoch == COUNTER_EPOCH.load(Acquire) {
            for (row, delta) in COUNTS.iter().zip(tally.rows) {
                row.add(delta);
            }
            UNPUBLISHED_ORIGINS.fetch_sub(1, Release);
        }
    });
}

#[inline]
pub(in crate::gpu) fn boundary(segment: Segment) {
    if ACTIVE.load(Relaxed) & 3 != Mode::Timed as u64 || !IN_BODY.get() {
        return;
    }
    ATTEMPT.with_borrow_mut(|slot| {
        let Some(a) = slot else {
            return;
        };
        let next = segment as usize;
        let bit = 1 << next;
        // A failed repeat may reach a later segment before the full fallback.
        // The first contiguous visit is sampled. The total includes both.
        if a.reached & bit != 0 {
            return;
        }
        if a.sample_ticks.is_none() {
            if a.started != 0 {
                a.sample_ticks = Some(clock().saturating_sub(a.started));
            } else if a.sample == Segment::Decode as usize {
                a.reached |= 1 << Segment::Decode as usize;
                a.sample_ticks = Some(clock());
            } else if a.sample == next {
                a.started = clock();
            }
        }
        a.reached |= bit | 1 << Segment::Decode as usize;
    });
}

pub(in crate::gpu) fn repeat_path() {
    if ACTIVE.load(Relaxed) != 0 && IN_BODY.get() {
        ATTEMPT.with_borrow_mut(|slot| {
            if let Some(a) = slot {
                a.path = Path::Repeat;
            }
        });
    }
}

pub(in crate::gpu) fn recorded(path: Path, push: impl FnOnce(ReceiptHandle)) {
    if ACTIVE.load(Relaxed) == 0 || !IN_BODY.get() {
        return;
    }
    ATTEMPT.with_borrow_mut(|slot| {
        let Some(a) = slot.as_mut().filter(|a| !a.emitted) else {
            return;
        };
        a.path = path;
        a.emitted = true;
        let issue = &a.issues.issues[a.index];
        let Some(link) = issue.links.iter().position(|link| {
            link.used
                .compare_exchange(false, true, Acquire, Relaxed)
                .is_ok()
        }) else {
            LINK_DROPS.fetch_add(1, Relaxed);
            return;
        };
        let occupancy = link as u64 + 1;
        if LINK_PEAK.load(Relaxed) < occupancy {
            LINK_PEAK.fetch_max(occupancy, Relaxed);
        }
        PENDING_LINKS.fetch_add(1, Relaxed);
        push(ReceiptHandle(Receipt {
            issues: Arc::clone(&a.issues),
            index: a.index,
            link,
            row: path as usize * 2 + a.thread,
        }));
    });
}

pub(in crate::gpu) struct ReceiptHandle(Receipt);
impl ReceiptHandle {
    pub(in crate::gpu) fn attach(self, batch: &mut Batch) {
        batch.append(self.0);
    }
}

pub(super) fn cut_cpu(sequence: u64, first: u64, last: u64) {
    if first == 0 || !CUT_ARMED.load(Relaxed) {
        return;
    }
    if let Some(i) = (sequence == first)
        .then_some(0)
        .or_else(|| (sequence == last).then_some(1))
    {
        use windows_sys::Win32::{
            Foundation::FILETIME,
            System::Threading::{GetCurrentProcess, GetProcessTimes},
        };
        let zero = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
        if unsafe {
            GetProcessTimes(
                GetCurrentProcess(),
                &mut created,
                &mut exited,
                &mut kernel,
                &mut user,
            )
        } != 0
        {
            let count = |time: FILETIME| {
                (u64::from(time.dwHighDateTime) << 32) | u64::from(time.dwLowDateTime)
            };
            CUT_CPU[i].store(count(kernel) + count(user), Relaxed);
        }
    }
}

pub(super) fn cpu_per_flip(flips: usize) -> Option<f64> {
    let [start, end] = CUT_CPU.each_ref().map(|cell| cell.load(Relaxed));
    (start != 0 && end >= start && flips > 0).then(|| (end - start) as f64 / (flips as f64 * 10.0))
}

#[derive(Default)]
pub(super) struct Price {
    pub base: Option<f64>,
    pub matched: Option<f64>,
}
pub(super) fn render(
    out: &mut String,
    label: &str,
    view: Option<u32>,
    mode: Mode,
    flips: usize,
    correction_ticks: u64,
    price: &Price,
) {
    let view = view.map_or_else(|| "unavailable".into(), |view| view.to_string());
    let mode_name = if mode == Mode::Timed {
        "timed"
    } else {
        "match"
    };
    let hz = crate::hle::kernel::time::tsc_hz().max(1) as f64;
    let us = |ticks: f64| ticks * 1e6 / hz / flips.max(1) as f64;
    let corrected =
        |ticks: u64, n: u64| ticks.saturating_sub(n.saturating_mul(correction_ticks)) as f64;
    let at = |p, t| &COUNTS[p * 2 + t];
    let load = |a: &AtomicU64| a.load(Relaxed);
    let unpublished_origins = UNPUBLISHED_ORIGINS.load(Acquire);
    let pending_links = PENDING_LINKS.load(Acquire);
    let unmatched = CAPTURED.load(Relaxed).saturating_sub(MATCHED.load(Relaxed));
    let mut paths = [0.0; PATHS.len()];
    let mut total_members = 0;
    for (path, name) in std::iter::once((None, "all")).chain(
        PATHS
            .into_iter()
            .enumerate()
            .map(|(i, name)| (Some(i), name)),
    ) {
        let selected = |p| path.is_none_or(|i| i == p);
        let sum = |t, f: &dyn Fn(&Rows) -> u64| {
            (0..PATHS.len())
                .filter(|&p| selected(p))
                .map(|p| f(at(p, t)))
                .sum::<u64>()
        };
        let ticks = |t| {
            (0..PATHS.len())
                .filter(|&p| selected(p))
                .map(|p| {
                    let row = at(p, t);
                    corrected(load(&row.ticks), load(&row.attempts))
                })
                .sum::<f64>()
        };
        let (work, main) = (ticks(0), ticks(1));
        let (members_worker, members_main) =
            (sum(0, &|r| load(&r.members)), sum(1, &|r| load(&r.members)));
        let members = members_worker + members_main;
        let (worker_us_per_flip, main_us_per_flip) = (us(work), us(main));
        let total_us_per_flip = worker_us_per_flip + main_us_per_flip;
        let ns_per_member = if members == 0 {
            0.0
        } else {
            (work + main) * 1e9 / hz / members as f64
        };
        let replays = sum(0, &|r| load(&r.replays)) + sum(1, &|r| load(&r.replays));
        let failed_attempts = sum(0, &|r| load(&r.failed) + load(&r.discarded))
            + sum(1, &|r| load(&r.failed) + load(&r.discarded));
        let unmatched = if path.is_none() { unmatched } else { 0 };
        let _ = writeln!(
            out,
            "NPASS OLDCORE_TIME label={label} view={view} mode={mode_name} path={name} flips={flips} members={members} members_worker={members_worker} members_main={members_main} unmatched={unmatched} replays={replays} failed_attempts={failed_attempts} total_us_per_flip={total_us_per_flip:.3} worker_us_per_flip={worker_us_per_flip:.3} main_us_per_flip={main_us_per_flip:.3} ns_per_member={ns_per_member:.3} correction_ticks={correction_ticks}"
        );
        if let Some(i) = path {
            paths[i] = total_us_per_flip;
        } else {
            total_members = members;
        }
        for (t, thread) in THREADS.into_iter().enumerate() {
            let (mut estimates, mut samples) = ([0.0; 4], [0; 4]);
            for p in (0..PATHS.len()).filter(|&p| selected(p)) {
                let row = at(p, t);
                for (i, group) in GROUP.into_iter().enumerate() {
                    let n = load(&row.samples[i]);
                    samples[group] += n;
                    if n != 0 {
                        let mean = corrected(load(&row.sample_ticks[i]), n) / n as f64;
                        estimates[group] += mean * load(&row.reached[i]) as f64;
                    }
                }
            }
            let residual_us_per_flip = us(ticks(t) - estimates.iter().sum::<f64>());
            for (i, phase) in PHASES.into_iter().enumerate() {
                let samples = samples[i];
                let us_per_flip = us(estimates[i]);
                let _ = writeln!(
                    out,
                    "NPASS OLDCORE_PHASE label={label} view={view} thread={thread} path={name} phase={phase} samples={samples} us_per_flip={us_per_flip:.3} residual_us_per_flip={residual_us_per_flip:.3} basis=sampled"
                );
            }
        }
    }
    for (table, size, drops, occupied_peak, bytes_per_slot) in [
        (
            "oldcore_issue_addresses",
            ISSUE_CAP,
            ISSUE_DROPS.load(Relaxed),
            ADDRESS_PEAK.load(Relaxed),
            std::mem::size_of::<u64>(),
        ),
        (
            "oldcore_issues",
            ISSUE_CAP,
            0,
            ISSUE_PEAK.load(Relaxed),
            std::mem::size_of::<Issue>(),
        ),
        (
            "oldcore_issue_links",
            LINKS,
            LINK_DROPS.load(Relaxed),
            LINK_PEAK.load(Relaxed),
            std::mem::size_of::<Link>(),
        ),
    ] {
        let _ = writeln!(
            out,
            "NPASS OLDCORE_CAP label={label} view={view} table={table} size={size} drops={drops} occupied_peak={occupied_peak} bytes_per_slot={bytes_per_slot}"
        );
    }
    let _ = writeln!(
        out,
        "NPASS OLDCORE_CUT label={label} view={view} unpublished_origins={unpublished_origins} pending_links={pending_links}"
    );
    if mode == Mode::Timed {
        let [full, repeat, append, unknown] = paths;
        let total = paths.iter().sum::<f64>();
        let per_flip = total_members as f64 / flips.max(1) as f64;
        let value =
            |cpu: Option<f64>| cpu.map_or_else(|| "unavailable".to_string(), |n| format!("{n:.3}"));
        let current = cpu_per_flip(flips);
        let estimate = value(current.zip(price.matched).map(|(t, m)| t - m));
        let (base, matched, timed) = (value(price.base), value(price.matched), value(current));
        let _ = writeln!(
            out,
            "NPASS OLDCORE_SUMMARY view={view} flips={flips} total_us_per_flip={total:.3} full_us_per_flip={full:.3} repeat_us_per_flip={repeat:.3} append_us_per_flip={append:.3} unknown_us_per_flip={unknown:.3} members_per_flip={per_flip:.3} meter_price_us_per_flip={estimate} meter_basis=INFERRED base_cpu_us_per_flip={base} match_cpu_us_per_flip={matched} timed_cpu_us_per_flip={timed}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_pass::direct::count_allocations;
    use crate::gpu::native_pass::{span, witness};
    use crate::hle::libs::agc_cmd::op::DRAW_INDEX_INDIRECT;

    #[test]
    fn oldcore_meter_preserves_commands_and_settles_replays_once_without_allocating() {
        let epoch = 580;
        let at = 0x1000;
        let origin = span::oldcore_fixture_origin(epoch, at, Segment::Index as usize);
        let run = |origin: &span::Invocation, main, path, submit| {
            let _origin = span::OriginGuard::worker(origin);
            let mut batch = None;
            let mut commands = [0; 3];
            let result = packet(DRAW_INDEX_INDIRECT, 4, at, main, || {
                commands[0] = 0x11;
                boundary(Segment::Index);
                commands[1] = 0x22;
                boundary(Segment::Emit);
                commands[2] = 0x33;
                witness::Batch::record_old(&mut batch, path);
                7
            });
            if let Some(batch) = batch {
                if submit {
                    batch.settle(witness::BatchDisposition::Submitted);
                }
            }
            (commands, result)
        };
        let off = run(&origin, false, Path::Full, false);
        assert_eq!(off, ([0x11, 0x22, 0x33], 7));

        arm(epoch, Mode::Match, false);
        issued();
        let (matched, allocated) = count_allocations(|| run(&origin, false, Path::Full, false));
        assert_eq!(off, matched);
        assert_eq!(allocated, 0);
        assert_eq!(COUNTS[0].ticks.load(Relaxed), 0);
        assert_eq!(COUNTS[0].members.load(Relaxed), 0);
        stop();

        let epoch = epoch + 1;
        let origin = span::oldcore_fixture_origin(epoch, at, Segment::Index as usize);
        arm(epoch, Mode::Timed, false);
        issued();
        issued(); // A captured issue that was never decoded.
        let (results, allocated) = count_allocations(|| {
            [
                run(&origin, false, Path::Full, false), // Discarded worker batch.
                run(&origin, true, Path::Repeat, true), // Completed by the main CP replay.
                run(&origin, true, Path::Append, true), // A duplicate receipt.
            ]
        });
        stop();
        assert_eq!(allocated, 0);
        assert_eq!(results, [off; 3]);
        assert_eq!(UNPUBLISHED_ORIGINS.load(Relaxed), 0);
        assert_eq!(PENDING_LINKS.load(Relaxed), 0);
        assert_eq!(CAPTURED.load(Relaxed) - MATCHED.load(Relaxed), 1);
        let [worker, main, duplicate] = [&COUNTS[0], &COUNTS[3], &COUNTS[5]];
        let read = |counter: &AtomicU64| counter.load(Relaxed);
        assert_eq!(
            [
                read(&worker.members),
                read(&main.members),
                read(&duplicate.members)
            ],
            [0, 1, 0]
        );
        assert_eq!(
            [
                read(&worker.replays),
                read(&main.replays),
                read(&duplicate.replays)
            ],
            [0, 1, 1]
        );
        assert_eq!(
            [
                read(&worker.discarded),
                read(&main.discarded),
                read(&duplicate.discarded)
            ],
            [1, 0, 0]
        );
        for row in [worker, main, duplicate] {
            assert!(read(&row.ticks) > 0);
            assert_eq!(read(&row.samples[Segment::Index as usize]), 1);
        }
    }
}
