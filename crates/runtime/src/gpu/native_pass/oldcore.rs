//! Packet-off family 1 timing. Accepted issue identity is shared with the
//! old submission origin. Recording only takes ownership of prebuilt links.
use std::cell::{Cell, RefCell, UnsafeCell};
use std::fmt::Write;
use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::{Arc, OnceLock};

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
const PROVISIONAL_ROW: usize = Path::Unknown as usize * 2 + 1;
const SUBMITTED: u8 = 1;
const RETRY_WON: u8 = 2;
const RETRY_CANCELLED: u8 = 0x40;
const RETRY_CREDIT: u8 = 0x80;

static ACTIVE: AtomicU64 = AtomicU64::new(0);
// Only the control thread publishes. Title producers can share the pointer
// concurrently. Recorders already have it in the accepted issue.
static PUBLISHED: parking_lot::RwLock<Option<(u64, Arc<Counters>)>> =
    parking_lot::RwLock::new(None);
static CUT_CPU: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static CUT_ARMED: AtomicBool = AtomicBool::new(false);
// OLDCORE_FAIL (`npass arm T ... oldcore_fail=1`): why each unemitted attempt stopped.
static FAIL: AtomicBool = AtomicBool::new(false);
// Stop classes, indexed by `Attempt::stop`. 0 is "never noted" and is not printed.
const STOPS: usize = 6;
const STOP_NONE: u8 = 1;
const STOP_BUFFER_END: u8 = 2;
const STOP_OWN_WRITES: u8 = 3;
const STOP_STORAGE_IMAGE: u8 = 4;
const STOP_OTHER: u8 = 5;
#[derive(Default)]
pub(super) struct Counters {
    captured: AtomicU64,
    matched: AtomicU64,
    issue_drops: AtomicU64,
    address_peak: AtomicU64,
    issue_peak: AtomicU64,
    link_drops: AtomicU64,
    link_peak: AtomicU64,
    unpublished_origins: AtomicU64,
    pending_links: AtomicU64,
    lookup_armed: AtomicBool,
    lookup_walks: parking_lot::Mutex<Vec<Arc<LookupWalk>>>,
    rows: [Rows; PATH_THREAD],
}

#[derive(Clone, Copy, Default)]
struct Measure {
    attempts: u64,
    ticks: u64,
    replays: u64,
    failed: u64,
    stops: [u64; STOPS],
    in_stretch: u64,
    reached: [u64; SEGMENTS],
    samples: [u64; SEGMENTS],
    sample_ticks: [u64; SEGMENTS],
}
#[derive(Default)]
struct Rows {
    attempts: AtomicU64,
    ticks: AtomicU64,
    replays: AtomicU64,
    failed: AtomicU64,
    stops: [AtomicU64; STOPS],
    in_stretch: AtomicU64,
    members: AtomicU64,
    discarded: AtomicU64,
    retry_pairs: AtomicU64,
    cancelled_retry_pairs: AtomicU64,
    reached: [AtomicU64; SEGMENTS],
    samples: [AtomicU64; SEGMENTS],
    sample_ticks: [AtomicU64; SEGMENTS],
}
impl Rows {
    fn add(&self, m: Measure) {
        for (to, value) in [
            (&self.attempts, m.attempts),
            (&self.ticks, m.ticks),
            (&self.replays, m.replays),
            (&self.failed, m.failed),
            (&self.in_stretch, m.in_stretch),
        ]
        .into_iter()
        .chain(self.stops.iter().zip(m.stops))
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

pub(super) fn arm(epoch: u64, mode: Mode, meter_price: bool, counters: Option<&Arc<Counters>>) {
    for cut in &CUT_CPU {
        cut.store(0, Relaxed);
    }
    CUT_ARMED.store(meter_price, Release);
    if let Some(counters) = counters {
        counters
            .lookup_armed
            .store(mode == Mode::Timed && FAIL.load(Relaxed), Relaxed);
        *PUBLISHED.write() = Some((epoch, Arc::clone(counters)));
        ACTIVE.store((epoch << 2) | mode as u64, Release);
        super::span::GATE.fetch_or(super::span::OLDCORE_WALKS, Release);
    }
}
pub(super) fn arm_fail(on: bool) {
    FAIL.store(on, Release);
}
pub(super) fn stop() {
    FAIL.store(false, Release);
    if ACTIVE.swap(0, AcqRel) != 0 {
        *PUBLISHED.write() = None;
    }
    CUT_ARMED.store(false, Release);
    super::span::GATE.fetch_and(!super::span::OLDCORE_WALKS, Release);
}
pub(super) fn armed(epoch: u64) -> bool {
    epoch != 0 && ACTIVE.load(Acquire) >> 2 == epoch
}
pub(super) fn window_counters(epoch: u64) -> Option<Arc<Counters>> {
    let slot = PUBLISHED.try_read()?;
    let (published, counters) = slot.as_ref()?;
    (*published == epoch).then(|| Arc::clone(counters))
}

impl Counters {
    pub(super) fn issue_drop(&self) {
        self.issue_drops.fetch_add(1, Relaxed);
    }

    pub(super) fn issued(&self) {
        self.captured.fetch_add(1, Relaxed);
    }

    pub(super) fn issue_peak(&self, count: usize) {
        self.address_peak.fetch_max(count as u64, Relaxed);
    }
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
    done: AtomicU8,
    retry: AtomicU8,
    links: [Link; LINKS],
}
impl Issue {
    fn update_retry(&self, counters: &Counters, step: u8) {
        let previous = self.retry.fetch_or(step, AcqRel);
        let state = previous | step;
        let row = state & !(RETRY_CREDIT | RETRY_CANCELLED);
        if state != previous
            && previous & RETRY_CANCELLED == 0
            && state & RETRY_CREDIT != 0
            && row != 0
        {
            let row = &counters.rows[usize::from(row - 1)];
            if step == RETRY_CANCELLED {
                // The completing thread may still be publishing its pair count.
                row.cancelled_retry_pairs.fetch_add(1, Relaxed);
            } else {
                row.retry_pairs.fetch_add(1, Relaxed);
            }
        }
    }
}
#[derive(Clone, Copy)]
pub(super) struct LookupSource {
    pub submission: u64,
    pub ordinal: u32,
    pub saved_gen: u64,
}

const LOOKUP_MARKING: u8 = 1;
const LOOKUP_REFUSED: u8 = 2;
const LOOKUP_MATCHED: u8 = 3;

#[derive(Default)]
struct LookupIssue {
    at: u64,
    seen_gen: AtomicU64,
    state: AtomicU8,
}

struct LookupWalk {
    source: OnceLock<LookupSource>,
    issues: Box<[LookupIssue]>,
}

pub(super) struct Issues {
    counters: Arc<Counters>,
    epoch: u64,
    sample: usize,
    issues: Box<[Issue]>,
    lookup: Option<Arc<LookupWalk>>,
}
impl Issues {
    pub(super) fn new(
        epoch: u64,
        sample: usize,
        addresses: impl ExactSizeIterator<Item = u64>,
        counters: Arc<Counters>,
    ) -> Arc<Self> {
        counters
            .issue_peak
            .fetch_max(addresses.len() as u64, Relaxed);
        let issues: Box<[_]> = addresses
            .map(|at| Issue {
                at,
                attempted: AtomicBool::new(false),
                done: AtomicU8::new(0),
                retry: AtomicU8::new(0),
                links: std::array::from_fn(|_| Link::new()),
            })
            .collect();
        // Keep only the diagnostic data alive through the cut, even after the walk retires.
        // The tables are allocated at walk close, before any lookup runs.
        let lookup = counters.lookup_armed.load(Relaxed).then(|| {
            let walk = Arc::new(LookupWalk {
                source: OnceLock::new(),
                issues: issues
                    .iter()
                    .map(|issue| LookupIssue {
                        at: issue.at,
                        ..Default::default()
                    })
                    .collect(),
            });
            counters.lookup_walks.lock().push(Arc::clone(&walk));
            walk
        });
        Arc::new(Self {
            counters,
            epoch,
            sample,
            issues,
            lookup,
        })
    }
    pub(super) fn find(&self, at: u64) -> Option<usize> {
        self.issues.binary_search_by_key(&at, |item| item.at).ok()
    }

    pub(super) fn lookup_armed(&self) -> bool {
        self.lookup.is_some()
    }

    pub(super) fn note_map_refusal(&self, at: u64, source: LookupSource, seen_gen: u64) {
        let Some(walk) = &self.lookup else { return };
        let Some(index) = self.find(at) else { return };
        let issue = &walk.issues[index];
        if issue
            .state
            .compare_exchange(0, LOOKUP_MARKING, Relaxed, Relaxed)
            .is_ok()
        {
            walk.source.get_or_init(|| source);
            issue.seen_gen.store(seen_gen, Relaxed);
            // A successful lookup can clear the mark while the refusal is being recorded.
            let _ = issue
                .state
                .compare_exchange(LOOKUP_MARKING, LOOKUP_REFUSED, Release, Relaxed);
        }
    }
}

struct Receipt {
    issues: Arc<Issues>,
    index: usize,
    link: usize,
    row: u8,
    retry: bool,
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
            let counters = &receipt.issues.counters;
            let row = &counters.rows[usize::from(receipt.row)];
            if submitted {
                let issue = &receipt.issues.issues[receipt.index];
                let done = if receipt.retry { RETRY_WON } else { SUBMITTED };
                match issue.done.compare_exchange(0, done, AcqRel, Acquire) {
                    Ok(_) => {
                        row.members.fetch_add(1, Relaxed);
                        if receipt.retry {
                            issue.update_retry(counters, RETRY_CREDIT);
                        }
                    }
                    Err(_) => {
                        row.failed.fetch_add(1, Relaxed);
                        issue.update_retry(counters, RETRY_CANCELLED);
                    }
                }
            } else {
                row.discarded.fetch_add(1, Relaxed);
            }
            counters.pending_links.fetch_sub(1, Release);
            receipt.node().used.store(false, Release);
        }
    }
}
impl Drop for Batch {
    fn drop(&mut self) {
        self.settle(false);
    }
}

#[derive(Clone, Copy)]
struct Retry {
    // The unique invocation and epoch bind this address to a live accepted Issues object.
    issues: *const Issues,
    index: usize,
    at: u64,
    epoch: u64,
    invocation: u64,
    armed: bool,
}

struct Attempt {
    issues: Arc<Issues>,
    index: usize,
    invocation: u64,
    retry: bool,
    timed: bool,
    thread: usize,
    replay: bool,
    path: Path,
    emitted: bool,
    stop: u8,
    stretch: bool,
    sample: usize,
    reached: u8,
    started: u64,
    sample_ticks: Option<u64>,
}
#[derive(Default)]
struct Totals {
    counters: Option<Arc<Counters>>,
    rows: [Measure; PATH_THREAD],
}
thread_local! {
    static ATTEMPT: RefCell<Option<Attempt>> = const { RefCell::new(None) };
    static RETRY: Cell<Option<Retry>> = const { Cell::new(None) };
    static LOCAL_DIRTY: Cell<bool> = const { Cell::new(false) };
    static LOCAL: RefCell<Totals> = const { RefCell::new(Totals { counters: None, rows: [Measure {
        attempts: 0, ticks: 0, replays: 0, failed: 0, stops: [0; STOPS], in_stretch: 0, reached: [0; SEGMENTS],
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
fn find(at: u64, main: bool, flags: u64, retry: Option<&Retry>) -> Option<Attempt> {
    super::span::with_pricing_origin(|origin| {
        let (issues, index) = origin.oldcore_issue(at, flags >> 2)?;
        let item = &issues.issues[index];
        let prior = item.attempted.swap(true, Relaxed);
        if !prior {
            if let Some(walk) = &issues.lookup {
                walk.issues[index].state.store(LOOKUP_MATCHED, Release);
            }
            issues.counters.matched.fetch_add(1, Relaxed);
        }
        Some(Attempt {
            issues: Arc::clone(issues),
            index,
            invocation: origin.number,
            retry: main
                && retry.is_some_and(|retry| {
                    retry.armed
                        && retry.epoch == flags >> 2
                        && retry.invocation == origin.number
                        && retry.index == index
                        && retry.issues == Arc::as_ptr(issues)
                }),
            timed: flags & 3 == Mode::Timed as u64,
            thread: usize::from(main),
            replay: prior || origin.replay != 0,
            path: Path::Unknown,
            emitted: false,
            stop: 0,
            stretch: false,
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
    let retry = RETRY.take();
    let attempt = (opcode == crate::hle::libs::agc_cmd::op::DRAW_INDEX_INDIRECT && n == 4)
        .then(|| find(at, main, flags, retry.as_ref()))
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
    LOCAL.with_borrow_mut(|tally| tally.claim(&attempt.issues.counters));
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
        let row_index = a.path as usize * 2 + a.thread;
        LOCAL.with_borrow_mut(|tally| {
            tally.claim(&a.issues.counters);
            let row = &mut tally.rows[row_index];
            row.attempts += 1;
            row.ticks += end.saturating_sub(start);
            row.replays += u64::from(a.replay);
            row.failed += u64::from(!a.emitted);
            if !a.emitted && a.stop != 0 {
                row.stops[a.stop as usize] += 1;
                row.in_stretch += u64::from(a.stretch);
            }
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
        if a.retry && a.emitted && a.stop == STOP_NONE {
            // Submission can happen inside the packet body. The second transition counts the pair.
            let issue = &a.issues.issues[a.index];
            issue.update_retry(&a.issues.counters, row_index as u8 + 1);
        }
        if !a.replay
            && !a.emitted
            && row_index == PROVISIONAL_ROW
            && a.stop == STOP_OWN_WRITES
            && a.stretch
        {
            RETRY.replace(Some(Retry {
                issues: Arc::as_ptr(&a.issues),
                index: a.index,
                at: a.issues.issues[a.index].at,
                epoch: a.issues.epoch,
                invocation: a.invocation,
                armed: false,
            }));
        }
    }
    result
}

impl Totals {
    fn claim(&mut self, counters: &Arc<Counters>) {
        if self
            .counters
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(current, counters))
        {
            return;
        }
        self.publish();
        self.counters = Some(Arc::clone(counters));
        LOCAL_DIRTY.set(true);
        counters.unpublished_origins.fetch_add(1, Relaxed);
    }

    fn publish(&mut self) {
        if let Some(counters) = self.counters.take() {
            for (row, delta) in counters.rows.iter().zip(std::mem::take(&mut self.rows)) {
                row.add(delta);
            }
            counters.unpublished_origins.fetch_sub(1, Release);
        }
    }
}

pub(super) fn flush() {
    if LOCAL_DIRTY.get() {
        LOCAL.with_borrow_mut(Totals::publish);
        LOCAL_DIRTY.set(false);
        RETRY.take();
    }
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

/// Called after settle_held returns the same packet on main.
#[inline]
pub(in crate::gpu) fn arm_same_packet_retry(at: u64) {
    let epoch = ACTIVE.load(Relaxed) >> 2;
    if epoch == 0 {
        return;
    }
    if let Some(mut retry) = RETRY.take()
        && retry.epoch == epoch
        && retry.at == at
        && super::span::with_pricing_origin(|origin| Some(origin.number)) == Some(retry.invocation)
    {
        retry.armed = true;
        RETRY.replace(Some(retry));
    }
}

/// Called after the packet body. The executor state is read only for a measured attempt.
#[inline]
pub(in crate::gpu) fn note_stop(what: impl FnOnce() -> (Option<&'static str>, bool)) {
    if ACTIVE.load(Relaxed) == 0 || !IN_BODY.get() {
        return;
    }
    ATTEMPT.with_borrow_mut(|slot| {
        let Some(a) = slot.as_mut().filter(|a| !a.emitted || a.retry) else {
            return;
        };
        let (why, stretch) = what();
        if a.retry || why == Some("reads own writes") || FAIL.load(Relaxed) {
            a.stop = match why {
                None => STOP_NONE,
                Some("buffer end") => STOP_BUFFER_END,
                Some("reads own writes") => STOP_OWN_WRITES,
                Some(why) if why.starts_with("storage image") => STOP_STORAGE_IMAGE,
                Some(_) => STOP_OTHER,
            };
            a.stretch = stretch;
        }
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
        let counters = &a.issues.counters;
        let issue = &a.issues.issues[a.index];
        let Some(link) = issue.links.iter().position(|link| {
            link.used
                .compare_exchange(false, true, Acquire, Relaxed)
                .is_ok()
        }) else {
            counters.link_drops.fetch_add(1, Relaxed);
            return;
        };
        let occupancy = link as u64 + 1;
        if counters.link_peak.load(Relaxed) < occupancy {
            counters.link_peak.fetch_max(occupancy, Relaxed);
        }
        counters.pending_links.fetch_add(1, Relaxed);
        push(ReceiptHandle(Receipt {
            issues: Arc::clone(&a.issues),
            index: a.index,
            link,
            row: (path as usize * 2 + a.thread) as u8,
            retry: a.retry,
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
    counters: &Counters,
    fail: bool,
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
    let at = |p: usize, t: usize| &counters.rows[p * 2 + t];
    let load = |a: &AtomicU64| a.load(Relaxed);
    let unpublished_origins = counters.unpublished_origins.load(Acquire);
    let pending_links = counters.pending_links.load(Acquire);
    let lookup = (label == "T" && mode == Mode::Timed && fail).then(|| lookup_cut(counters));
    let recorded_matches = load(&counters.matched);
    let (captured, matched) = lookup.as_ref().map_or_else(
        || (load(&counters.captured), recorded_matches),
        |cut| (cut.captured, cut.matched),
    );
    let unmatched = captured.saturating_sub(matched);
    let issue_drops = load(&counters.issue_drops);
    let link_drops = load(&counters.link_drops);
    let credited = counters.rows.each_ref().map(|row| load(&row.members));
    let pairs = if captured == matched
        && matched == recorded_matches
        && matched == credited.iter().sum::<u64>()
        && issue_drops == 0
        && link_drops == 0
        && unpublished_origins == 0
        && pending_links == 0
    {
        counters.rows.each_ref().map(|row| {
            load(&row.retry_pairs).saturating_sub(load(&row.cancelled_retry_pairs))
        })
    } else {
        [0; PATH_THREAD]
    };
    let provisional = pairs.iter().sum::<u64>();
    let mut paths = [0.0; PATHS.len()];
    let mut total_members = 0;
    for (path, name) in std::iter::once((None, "all")).chain(
        PATHS
            .into_iter()
            .enumerate()
            .map(|(i, name)| (Some(i), name)),
    ) {
        let selected = |p| path.is_none_or(|i| i == p);
        let sum = |t, f: &dyn Fn(usize) -> u64| {
            (0..PATHS.len())
                .filter(|&p| selected(p))
                .map(|p| f(p * 2 + t))
                .sum::<u64>()
        };
        let ticks = |t| {
            (0..PATHS.len())
                .filter(|&p| selected(p))
                .map(|p| {
                    let row = at(p, t);
                    // Timer overhead is incurred on both visits of a corrected pair.
                    corrected(load(&row.ticks), load(&row.attempts))
                })
                .sum::<f64>()
        };
        let (work, main) = (ticks(0), ticks(1));
        let (members_worker, members_main) = (sum(0, &|i| credited[i]), sum(1, &|i| credited[i]));
        let members = members_worker + members_main;
        let (worker_us_per_flip, main_us_per_flip) = (us(work), us(main));
        let total_us_per_flip = worker_us_per_flip + main_us_per_flip;
        let ns_per_member = if members == 0 {
            0.0
        } else {
            (work + main) * 1e9 / hz / members as f64
        };
        let replays = |i: usize| load(&counters.rows[i].replays).saturating_sub(pairs[i]);
        let failures = |i: usize| {
            let row = &counters.rows[i];
            let failed = load(&row.failed) + load(&row.discarded);
            if i == PROVISIONAL_ROW {
                failed.saturating_sub(provisional)
            } else {
                failed
            }
        };
        let replays = sum(0, &replays) + sum(1, &replays);
        let failed_attempts = sum(0, &failures) + sum(1, &failures);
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
            issue_drops,
            counters.address_peak.load(Relaxed),
            std::mem::size_of::<u64>(),
        ),
        (
            "oldcore_issues",
            ISSUE_CAP,
            0,
            counters.issue_peak.load(Relaxed),
            std::mem::size_of::<Issue>(),
        ),
        (
            "oldcore_issue_links",
            LINKS,
            link_drops,
            counters.link_peak.load(Relaxed),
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
    if let Some(cut) = lookup {
        cut.render(out, label, &view, unmatched);
    }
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
    if fail {
        // Raw stop counts on main, including provisional failures later paired with a retry.
        let main = |f: &dyn Fn(&Rows) -> u64| (0..PATHS.len()).map(|p| f(at(p, 1))).sum::<u64>();
        let stop = |code: u8| main(&|r| load(&r.stops[code as usize]));
        let (not_stopped, buffer_end, reads_own_writes, storage_image, other) = (
            stop(STOP_NONE),
            stop(STOP_BUFFER_END),
            stop(STOP_OWN_WRITES),
            stop(STOP_STORAGE_IMAGE),
            stop(STOP_OTHER),
        );
        let in_stretch = main(&|r| load(&r.in_stretch));
        let _ = writeln!(
            out,
            "NPASS OLDCORE_FAIL label={label} view={view} thread=main not_stopped={not_stopped} buffer_end={buffer_end} reads_own_writes={reads_own_writes} storage_image={storage_image} other={other} in_stretch={in_stretch}"
        );
    }
}

#[derive(Default)]
struct LookupCut {
    captured: u64,
    matched: u64,
    map_only_still_unmatched: u64,
    affected_walks: u64,
    example: Option<(LookupSource, u64, u64)>,
}

fn lookup_cut(counters: &Counters) -> LookupCut {
    let walks = counters.lookup_walks.lock();
    let mut cut = LookupCut {
        captured: counters.captured.load(Relaxed),
        ..LookupCut::default()
    };
    for walk in walks.iter() {
        let mut affected = false;
        for issue in &walk.issues {
            // Read each issue once so a late match moves it between the two counts.
            match issue.state.load(Acquire) {
                LOOKUP_MATCHED => cut.matched += 1,
                LOOKUP_REFUSED => {
                    cut.map_only_still_unmatched += 1;
                    affected = true;
                    if cut.example.is_none() {
                        cut.example = walk.source.get().map(|source| {
                            (*source, issue.at, issue.seen_gen.load(Relaxed))
                        });
                    }
                }
                _ => {}
            }
        }
        cut.affected_walks += u64::from(affected);
    }
    cut
}

impl LookupCut {
    fn render(self, out: &mut String, label: &str, view: &str, unmatched: u64) {
        let Self { map_only_still_unmatched, affected_walks, example, .. } = self;
        let example = example.map_or_else(
            || "none".to_owned(),
            |(source, at, seen_gen)| {
                format!(
                    "{}:{}:{at:#x}:{}:{seen_gen}",
                    source.submission, source.ordinal, source.saved_gen
                )
            },
        );
        let remaining = unmatched.saturating_sub(map_only_still_unmatched);
        let _ = writeln!(
            out,
            "NPASS OLDCORE_LOOKUP label={label} view={view} unmatched={unmatched} map_only_still_unmatched={map_only_still_unmatched} affected_walks={affected_walks} remaining={remaining} example={example}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::exec::rres_submit_tests::{in_isolated_process, submit_meter_batches};
    use crate::gpu::native_pass::direct::count_allocations;
    use crate::gpu::native_pass::{span, witness};
    use crate::hle::libs::agc_cmd::op::DRAW_INDEX_INDIRECT;

    #[test]
    fn oldcore_meter_counts_members_through_the_submit_callback() {
        if !in_isolated_process(concat!(
            module_path!(),
            "::oldcore_meter_counts_members_through_the_submit_callback"
        )) {
            return;
        }
        crate::gpu::native_pass::install_ready(None);
        crate::hle::kernel::time::init();
        let open_window = |epoch, mode| {
            let counters = Arc::new(Counters::default());
            arm(epoch, mode, false, Some(&counters));
            counters
        };
        let record = |counters: &Arc<Counters>, epoch, at, main, path| {
            counters.issued();
            let origin = span::oldcore_fixture_origin(epoch, at, 0, counters.clone());
            let guard = span::OriginGuard::worker(&origin);
            let mut batch = None;
            packet(DRAW_INDEX_INDIRECT, 4, at, main, || {
                witness::Batch::record_old(&mut batch, path)
            });
            (batch.expect("recorded an old-core receipt"), guard)
        };
        let report = |label, mode, counters: &Counters| {
            let mut out = String::new();
            render(
                &mut out,
                label,
                Some(6),
                mode,
                1,
                0,
                &Price::default(),
                counters,
                false,
            );
            out
        };

        for (epoch, label, mode) in [(591, "TM", Mode::Match), (592, "T", Mode::Timed)] {
            let counters = open_window(epoch, mode);
            let (full, full_origin) = record(&counters, epoch, 0x1000, false, Path::Full);
            let (repeat, repeat_origin) = record(&counters, epoch, 0x2000, true, Path::Repeat);
            submit_meter_batches([full, repeat], true);
            drop(repeat_origin);
            drop(full_origin);
            stop();

            let out = report(label, mode, &counters);
            let all = out
                .lines()
                .find(|line| line.starts_with("NPASS OLDCORE_TIME ") && line.contains(" path=all "))
                .unwrap();
            assert!(all.contains(" flips=1 members=2 members_worker=1 members_main=1 unmatched=0 replays=0 failed_attempts=0 "),
                "two submitted meter members must be credited, got {all}");
            for path in ["full", "repeat"] {
                assert!(
                    out.lines()
                        .any(|line| line.contains(&format!(" path={path} flips=1 members=1 "))),
                    "one member on path {path}"
                );
            }
            if mode == Mode::Match {
                assert!(all.contains(" total_us_per_flip=0.000 "));
            } else {
                for row in [
                    &counters.rows[Path::Full as usize * 2],
                    &counters.rows[Path::Repeat as usize * 2 + 1],
                ] {
                    assert!(row.ticks.load(Relaxed) > 0, "T retains timed body ticks");
                }
            }
        }

        let original = open_window(593, Mode::Match);
        let (late, late_origin) = record(&original, 593, 0x3000, false, Path::Full);
        stop();
        let next = open_window(594, Mode::Match);
        assert_eq!(submit_meter_batches([late], true), [true]);
        drop(late_origin);
        assert_eq!(original.rows[0].members.load(Relaxed), 1);
        assert_eq!(next.rows[0].members.load(Relaxed), 0);
        assert_eq!(original.pending_links.load(Relaxed), 0);

        let (failed, failed_origin) = record(&next, 594, 0x4000, false, Path::Full);
        assert_eq!(submit_meter_batches([failed], false), [true]);
        drop(failed_origin);
        stop();
        assert_eq!(next.rows[0].members.load(Relaxed), 0);
        assert_eq!(next.rows[0].discarded.load(Relaxed), 1);
        assert_eq!(next.pending_links.load(Relaxed), 0);
    }

    #[test]
    fn oldcore_meter_preserves_commands_and_settles_replays_once_without_allocating() {
        let _whole = crate::mem::test_state::whole();
        let epoch = 580;
        let at = 0x1000;
        let counters = Arc::new(Counters::default());
        let origin =
            span::oldcore_fixture_origin(epoch, at, Segment::Index as usize, counters.clone());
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

        arm(epoch, Mode::Match, false, Some(&counters));
        counters.issued();
        let (matched, allocated) = count_allocations(|| run(&origin, false, Path::Full, false));
        assert_eq!(off, matched);
        assert_eq!(allocated, 0);
        assert_eq!(counters.rows[0].ticks.load(Relaxed), 0);
        assert_eq!(counters.rows[0].members.load(Relaxed), 0);
        stop();

        let epoch = epoch + 1;
        let counters = Arc::new(Counters::default());
        let origin =
            span::oldcore_fixture_origin(epoch, at, Segment::Index as usize, counters.clone());
        arm(epoch, Mode::Timed, false, Some(&counters));
        counters.issued();
        counters.issued(); // A captured issue that was never decoded.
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
        assert_eq!(counters.unpublished_origins.load(Relaxed), 0);
        assert_eq!(counters.pending_links.load(Relaxed), 0);
        assert_eq!(
            counters.captured.load(Relaxed) - counters.matched.load(Relaxed),
            1
        );
        let [worker, main, duplicate] = [&counters.rows[0], &counters.rows[3], &counters.rows[5]];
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
        assert_eq!(read(&duplicate.failed), 1);
        for row in [worker, main, duplicate] {
            assert!(read(&row.ticks) > 0);
            assert_eq!(read(&row.samples[Segment::Index as usize]), 1);
        }

        // A recording and its thread tally can outlive the arm that accepted them.
        let old_epoch = epoch + 1;
        let old = Arc::new(Counters::default());
        let origin = span::oldcore_fixture_origin(old_epoch, at, 0, old.clone());
        arm(old_epoch, Mode::Match, false, Some(&old));
        let guard = span::OriginGuard::worker(&origin);
        let mut late = None;
        packet(DRAW_INDEX_INDIRECT, 4, at, false, || {
            witness::Batch::record_old(&mut late, Path::Full)
        });
        stop();
        let next = Arc::new(Counters::default());
        arm(old_epoch + 1, Mode::Timed, false, Some(&next));
        late.unwrap().settle(witness::BatchDisposition::Submitted);
        drop(guard);
        stop();
        assert_eq!(read(&old.rows[0].members), 1);
        assert_eq!(read(&old.rows[0].attempts), 1);
        for counters in [&old, &next] {
            assert_eq!(read(&counters.pending_links), 0);
            assert_eq!(read(&counters.unpublished_origins), 0);
        }
        assert_eq!(read(&next.rows[0].members), 0);
        assert_eq!(read(&next.rows[0].attempts), 0);
    }

    type Planned = (bool, Option<Path>, Option<(Option<&'static str>, bool)>);

    /// Runs `attempts` (main thread, recorded path, what the CP reports after the body) in a
    /// fresh window. Recorded main attempts are dropped unsubmitted, recorded worker attempts are
    /// submitted.
    fn run_fixture(epoch: u64, attempts: &[Planned], mode: Mode, fail: bool) -> Arc<Counters> {
        let counters = Arc::new(Counters::default());
        arm_fail(fail);
        arm(epoch, mode, false, Some(&counters));
        for (i, &(main, path, stop)) in attempts.iter().enumerate() {
            let at = 0x1000 + 0x100 * i as u64;
            counters.issued();
            let origin = span::oldcore_fixture_origin(epoch, at, 0, counters.clone());
            let _guard = span::OriginGuard::worker(&origin);
            let mut batch = None;
            packet(DRAW_INDEX_INDIRECT, 4, at, main, || {
                if let Some(path) = path {
                    witness::Batch::record_old(&mut batch, path);
                }
                if let Some(stop) = stop {
                    note_stop(|| stop);
                }
            });
            if let (Some(batch), false) = (batch, main) {
                batch.settle(witness::BatchDisposition::Submitted);
            }
        }
        stop();
        counters
    }

    fn render_fixture(epoch: u64, attempts: &[Planned], fail: bool) -> (Arc<Counters>, String) {
        let counters = run_fixture(epoch, attempts, Mode::Match, fail);
        let mut out = String::new();
        render(&mut out, "TM", Some(1), Mode::Match, 1, 0, &Price::default(), &counters, fail);
        (counters, out)
    }

    fn render_hash(text: &str) -> u64 {
        text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    fn retry_fixture_report(counters: &Counters, fail: bool) -> String {
        let mut out = String::new();
        render(
            &mut out,
            "T",
            Some(1),
            Mode::Timed,
            1,
            20,
            &Price::default(),
            counters,
            fail,
        );
        out
    }

    fn time_row<'a>(report: &'a str, path: &str) -> &'a str {
        report
            .lines()
            .find(|line| {
                line.starts_with("NPASS OLDCORE_TIME ")
                    && line
                        .split_whitespace()
                        .any(|s| s.strip_prefix("path=") == Some(path))
            })
            .unwrap()
    }

    #[test]
    fn oldcore_own_writes_retry_settles_through_submit() {
        if !in_isolated_process(concat!(
            module_path!(),
            "::oldcore_own_writes_retry_settles_through_submit"
        )) {
            return;
        }
        crate::gpu::native_pass::install_ready(None);
        crate::hle::kernel::time::init();

        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        enum Case {
            Pair,
            PairWithDiag,
            Missing,
            MissingArm,
            WrongIssue,
            WrongInvocation,
            SecondStop,
            StopAfterReceipt,
            DisarmedRetry,
            DroppedReceipt,
            OtherReason,
            NotInStretch,
            DuplicateSubmit,
            DuplicateBeforePair,
            RetryLosesCredit,
        }
        for (i, (case, replays, failed)) in [
            (Case::Pair, 0, 0),
            (Case::PairWithDiag, 0, 0),
            (Case::Missing, 0, 1),
            (Case::MissingArm, 1, 1),
            (Case::WrongIssue, 1, 1),
            (Case::WrongInvocation, 1, 1),
            (Case::SecondStop, 2, 2),
            (Case::StopAfterReceipt, 1, 1),
            (Case::DisarmedRetry, 1, 1),
            (Case::DroppedReceipt, 2, 2),
            (Case::OtherReason, 1, 1),
            (Case::NotInStretch, 1, 1),
            (Case::DuplicateSubmit, 2, 2),
            (Case::DuplicateBeforePair, 2, 2),
            (Case::RetryLosesCredit, 2, 2),
        ]
        .into_iter()
        .enumerate()
        {
            let epoch = 610 + i as u64;
            let at = 0x1000;
            let fail = case == Case::PairWithDiag;
            let counters = Arc::new(Counters::default());
            arm_fail(fail);
            arm(epoch, Mode::Timed, false, Some(&counters));
            counters.issued();
            let origin = span::oldcore_fixture_origin(epoch, at, 0, counters.clone());
            let guard = span::OriginGuard::worker(&origin);
            packet(DRAW_INDEX_INDIRECT, 4, at, true, || {
                let reason = if case == Case::OtherReason {
                    "buffer end"
                } else {
                    "reads own writes"
                };
                note_stop(|| (Some(reason), case != Case::NotInStretch));
            });
            if case != Case::MissingArm {
                arm_same_packet_retry(at);
            }

            let record = |stop_reason| {
                let mut batch = None;
                packet(DRAW_INDEX_INDIRECT, 4, at, true, || {
                    witness::Batch::record_old(&mut batch, Path::Repeat);
                    note_stop(|| (stop_reason, false));
                });
                batch.unwrap()
            };
            let submit = |batch, ok| assert_eq!(submit_meter_batches([batch], ok), [true]);
            match case {
                Case::Missing => {}
                Case::WrongIssue => {
                    counters.issued();
                    let mut other = span::oldcore_fixture_origin(epoch, at, 0, counters.clone());
                    other.number = origin.number;
                    {
                        let _other = span::OriginGuard::worker(&other);
                        submit(record(None), true);
                    }
                    submit(record(None), true);
                }
                Case::WrongInvocation => {
                    let mut other = origin.clone();
                    other.number += 1;
                    let _other = span::OriginGuard::worker(&other);
                    submit(record(None), true);
                }
                Case::SecondStop => {
                    packet(DRAW_INDEX_INDIRECT, 4, at, true, || {
                        note_stop(|| (Some("reads own writes"), true));
                    });
                    arm_same_packet_retry(at);
                    submit(record(None), true);
                }
                Case::StopAfterReceipt => submit(record(Some("reads own writes")), true),
                Case::DisarmedRetry => {
                    let mut batch = None;
                    packet(DRAW_INDEX_INDIRECT, 4, at, true, || {
                        witness::Batch::record_old(&mut batch, Path::Repeat);
                        stop();
                        note_stop(|| (Some("reads own writes"), false));
                    });
                    submit(batch.unwrap(), true);
                }
                Case::DroppedReceipt => {
                    submit(record(None), false);
                    submit(record(None), true);
                }
                Case::DuplicateSubmit => {
                    submit(record(None), true);
                    submit(record(None), true);
                }
                Case::DuplicateBeforePair => {
                    packet(DRAW_INDEX_INDIRECT, 4, at, true, || {
                        let mut batch = None;
                        witness::Batch::record_old(&mut batch, Path::Repeat);
                        submit(batch.unwrap(), true);
                        submit(record(None), true);
                        note_stop(|| (None, false));
                    });
                }
                Case::RetryLosesCredit => {
                    let retry = record(None);
                    submit(record(None), true);
                    submit(retry, true);
                }
                Case::Pair => {
                    // Exercise a submit callback inside the body as well as the usual later submit.
                    let (_, allocations) = count_allocations(|| {
                        packet(DRAW_INDEX_INDIRECT, 4, at, true, || {
                            let mut batch = None;
                            witness::Batch::record_old(&mut batch, Path::Repeat);
                            submit(batch.unwrap(), true);
                            note_stop(|| (None, false));
                        });
                    });
                    assert_eq!(allocations, 0);
                }
                _ => submit(record(None), true),
            }
            drop(guard);
            stop();

            let report = retry_fixture_report(&counters, fail);
            let all = time_row(&report, "all");
            assert!(
                all.contains(&format!(" replays={replays} failed_attempts={failed} ")),
                "{case:?}: {all}"
            );
            if fail {
                assert!(report.contains("not_stopped=0 buffer_end=0 reads_own_writes=1 storage_image=0 other=0 in_stretch=1"));
            }
            if case != Case::Pair {
                continue;
            }
            assert!(all.contains(" members=1 members_worker=0 members_main=1 unmatched=0 "));
            let replay_row = &counters.rows[Path::Repeat as usize * 2 + 1];
            let provisional = &counters.rows[PROVISIONAL_ROW];
            for row in [provisional, replay_row] {
                assert_eq!(row.attempts.load(Relaxed), 1);
                assert!(row.ticks.load(Relaxed) > 0);
                assert_eq!(row.samples[Segment::Decode as usize].load(Relaxed), 1);
            }
            assert!(time_row(&report, "unknown").contains(" replays=0 failed_attempts=0 "));
            assert!(time_row(&report, "repeat").contains(" replays=0 failed_attempts=0 "));
            for (name, counter, value) in [
                ("unmatched", &counters.captured, 859),
                ("issue drops", &counters.issue_drops, 1),
                ("link drops", &counters.link_drops, 1),
                ("unpublished origins", &counters.unpublished_origins, 1),
                ("pending links", &counters.pending_links, 1),
                ("missing credit", &replay_row.members, 0),
            ] {
                let previous = counter.swap(value, Relaxed);
                let red = retry_fixture_report(&counters, false);
                let red_all = time_row(&red, "all");
                assert!(
                    red_all.contains(" replays=1 failed_attempts=1 "),
                    "{name}: {red_all}"
                );
                assert!(time_row(&red, "unknown").contains(" replays=0 failed_attempts=1 "));
                assert!(time_row(&red, "repeat").contains(" replays=1 failed_attempts=0 "));
                if name == "unmatched" {
                    assert!(red_all.contains(" unmatched=858 "));
                    assert_eq!(
                        all.split_once(" total_us_per_flip=").unwrap().1,
                        red_all.split_once(" total_us_per_flip=").unwrap().1
                    );
                    assert!(
                        report
                            .lines()
                            .filter(|line| line.starts_with("NPASS OLDCORE_PHASE "))
                            .eq(red
                                .lines()
                                .filter(|line| line.starts_with("NPASS OLDCORE_PHASE ")))
                    );
                }
                counter.store(previous, Relaxed);
            }
        }
    }

    #[test]
    fn oldcore_lookup_counts_distinct_refusals_and_clears_matches() {
        if !in_isolated_process(concat!(
            module_path!(),
            "::oldcore_lookup_counts_distinct_refusals_and_clears_matches"
        )) {
            return;
        }
        crate::gpu::native_pass::install_ready(None);
        crate::hle::kernel::time::init();
        use crate::mem::MAP_GEN;

        let epoch = 640;
        let counters = Arc::new(Counters::default());
        arm_fail(true);
        arm(epoch, Mode::Timed, false, Some(&counters));
        let saved = MAP_GEN.load(Acquire);
        let origin = span::oldcore_fixture_walk(epoch, &[0x1000, 0x1040], 0, counters.clone());
        let other = span::oldcore_fixture_origin(epoch, 0x2000, 0, counters.clone());
        for _ in 0..4 {
            counters.issued();
        }
        let record = |origin: &span::Invocation, at| {
            let _guard = span::OriginGuard::worker(origin);
            let mut batch = None;
            packet(DRAW_INDEX_INDIRECT, 4, at, true, || {
                witness::Batch::record_old(&mut batch, Path::Full);
            });
            batch
        };
        let assert_lookup = |unmatched, marked, walks, remaining, example: &str| {
            let out = retry_fixture_report(&counters, true);
            let cut = out
                .lines()
                .skip_while(|line| !line.starts_with("NPASS OLDCORE_CUT "))
                .nth(1);
            let expected = format!(
                "NPASS OLDCORE_LOOKUP label=T view=1 unmatched={unmatched} map_only_still_unmatched={marked} affected_walks={walks} remaining={remaining} example={example}"
            );
            assert_eq!(cut, Some(expected.as_str()));
        };

        MAP_GEN.store(saved + 1, Release);
        let (_, allocations) = count_allocations(|| {
            assert!(record(&origin, 0x1000).is_none());
            assert!(record(&origin, 0x1000).is_none());
            assert!(record(&origin, 0x1020).is_none()); // In range, with no exact issue.
        });
        assert_eq!(allocations, 0);
        MAP_GEN.store(saved + 2, Release);
        assert!(record(&origin, 0x1040).is_none());
        assert!(record(&other, 0x2000).is_none());
        assert_lookup(4, 3, 2, 1, &format!("1:0:0x1000:{saved}:{}", saved + 1));

        MAP_GEN.store(saved, Release);
        record(&origin, 0x1000)
            .unwrap()
            .settle(witness::BatchDisposition::Submitted);
        assert_lookup(3, 2, 2, 1, &format!("1:0:0x1040:{saved}:{}", saved + 2));
        record(&origin, 0x1040)
            .unwrap()
            .settle(witness::BatchDisposition::Submitted);
        drop(origin);
        assert_lookup(2, 1, 1, 1, &format!("1:0:0x2000:{saved}:{}", saved + 2));
        record(&other, 0x2000)
            .unwrap()
            .settle(witness::BatchDisposition::Submitted);
        MAP_GEN.store(saved + 2, Release);
        assert!(record(&other, 0x2000).is_none());
        assert_lookup(1, 0, 0, 1, "none");
        stop();
    }

    #[test]
    fn oldcore_lookup_is_disabled_in_match_mode() {
        if !in_isolated_process(concat!(
            module_path!(),
            "::oldcore_lookup_is_disabled_in_match_mode"
        )) {
            return;
        }
        crate::gpu::native_pass::install_ready(None);
        crate::hle::kernel::time::init();

        let make_walk = |epoch, fail| {
            let counters = Arc::new(Counters::default());
            arm_fail(fail);
            arm(epoch, Mode::Match, false, Some(&counters));
            let (_, allocations) = count_allocations(|| {
                Issues::new(epoch, 0, [0x1000, 0x1040].into_iter(), counters.clone())
            });
            stop();
            (counters, allocations)
        };
        let (_, baseline) = make_walk(641, false);
        let (counters, allocations) = make_walk(642, true);
        assert_eq!(allocations, baseline);
        assert_eq!(counters.lookup_walks.lock().capacity(), 0);

        let mut out = String::new();
        render(&mut out, "TM", Some(1), Mode::Match, 1, 0, &Price::default(), &counters, true);
        assert!(out.contains("NPASS OLDCORE_FAIL label=TM "));
        assert!(!out.contains("OLDCORE_LOOKUP"));
    }

    #[test]
    fn oldcore_render_rows_are_unchanged_by_the_fail_diag() {
        if !in_isolated_process(concat!(
            module_path!(),
            "::oldcore_render_rows_are_unchanged_by_the_fail_diag"
        )) {
            return;
        }
        crate::gpu::native_pass::install_ready(None);
        crate::hle::kernel::time::init();
        // The rows the meter printed before OLDCORE_FAIL existed, for this fixture, as a length and
        // an FNV-1a hash (captured from the tree at 11b24699).
        let before: [Planned; 5] = [
            (true, None, Some((Some("buffer end"), true))),
            (true, None, Some((Some("reads own writes"), false))),
            (false, None, Some((Some("storage image (first write)"), false))),
            (false, Some(Path::Full), None),
            (true, Some(Path::Repeat), None),
        ];
        let (_, out) = render_fixture(600, &before, false);
        assert!(!out.contains("OLDCORE_FAIL"));
        assert_eq!(
            (out.len(), render_hash(&out)),
            (7420, 0x9b7a_e13a_5505_cfc7),
            "{out}"
        );

        let clean = [(false, Some(Path::Full), Some((None, false)))];
        let (_, clean_off) = render_fixture(603, &clean, false);
        let (_, clean_on) = render_fixture(604, &clean, true);
        let without_lookup = |report: &str| {
            report
                .split_inclusive('\n')
                .filter(|line| !line.starts_with("NPASS OLDCORE_LOOKUP "))
                .collect::<String>()
        };
        let (rows, _) = clean_on.split_once("NPASS OLDCORE_FAIL ").unwrap();
        assert_eq!(rows, clean_off);
        assert!(!clean_on.contains("OLDCORE_LOOKUP"));
        assert!(!clean_off.contains("OLDCORE_LOOKUP"));
        let timed = run_fixture(605, &clean, Mode::Timed, true);
        let timed_on = retry_fixture_report(&timed, true);
        assert!(timed_on.contains("NPASS OLDCORE_LOOKUP label=T view=1 unmatched=0 map_only_still_unmatched=0 affected_walks=0 remaining=0 example=none"));
        let timed_on = without_lookup(&timed_on);
        let (timed_rows, _) = timed_on.split_once("NPASS OLDCORE_FAIL ").unwrap();
        assert_eq!(timed_rows, retry_fixture_report(&timed, false));
        // Captured from the same no-stop fixture at 9b78bbde.
        assert_eq!(
            (clean_off.len(), render_hash(&clean_off)),
            (7420, 0x69ea_b6b3_7011_82f3)
        );
        assert!(time_row(rows, "all").contains(
            " members=1 members_worker=1 members_main=0 unmatched=0 replays=0 failed_attempts=0 "
        ));

        // The diagnostic rows leave the existing rows byte-equal.
        let attempts: [Planned; 8] = [
            (true, None, Some((Some("buffer end"), true))),
            (true, None, Some((Some("reads own writes"), false))),
            (true, None, Some((None, false))),
            (true, None, Some((Some("storage image (first write)"), false))),
            (true, None, Some((Some("held page"), true))),
            (false, None, Some((Some("buffer end"), false))),
            (false, Some(Path::Full), None),
            (true, Some(Path::Repeat), None),
        ];
        let (_, off) = render_fixture(601, &attempts, false);
        let (counters, on) = render_fixture(602, &attempts, true);
        assert!(!off.contains("OLDCORE_FAIL"));
        let (rest, row): (Vec<_>, Vec<_>) = on.lines().partition(|l| !l.contains("OLDCORE_FAIL"));
        let rest = rest.into_iter().map(|l| format!("{l}
")).collect::<String>();
        assert_eq!(rest.replace("label=TM", ""), off.replace("label=TM", ""));
        assert_eq!(
            row,
            ["NPASS OLDCORE_FAIL label=TM view=1 thread=main not_stopped=1 buffer_end=1 reads_own_writes=1 storage_image=1 other=1 in_stretch=2"]
        );

        // The counts add up to the main thread's failed attempts, not its discarded one.
        let failed = |t: usize| -> u64 {
            (0..PATHS.len()).map(|p| counters.rows[p * 2 + t].failed.load(Relaxed)).sum()
        };
        let noted: u64 = (0..PATHS.len())
            .flat_map(|p| counters.rows[p * 2 + 1].stops[1..].iter())
            .map(|n| n.load(Relaxed))
            .sum();
        assert_eq!((failed(1), noted), (5, 5));
        let all = on.lines().find(|l| l.contains("OLDCORE_TIME") && l.contains(" path=all ")).unwrap();
        assert!(all.contains(" failed_attempts=7 "), "5 main + 1 worker + 1 discarded: {all}");
    }
}
