//! Armed Spot measurements. Receipts copy checked identity and timing at settlement.
#![allow(dead_code)] // The whole-pass integration supplies the CP and executor call sites.

use std::cell::{RefCell, UnsafeCell};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::mem::MaybeUninit;
use std::sync::{Arc, atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering}};
use std::time::Duration;

use crate::gpu::native_pass::direct::counts::WholePassPrice;

const MEMBER_CAP: usize = 131_072;
const EVENT_CAP: usize = 16_384;
const BLOCK: usize = 64;
const SHARED_DRAW: u32 = u32::MAX;
const MISSING_DRAW: u32 = u32::MAX - 1;

#[inline]
fn tsc() -> u64 {
    use std::arch::x86_64::{_mm_lfence, _rdtsc};
    unsafe {
        _mm_lfence();
        let value = _rdtsc();
        _mm_lfence();
        value
    }
}

pub(super) static OLD_DRAW_ARMED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static OLD_DRAW: RefCell<Option<OldDraw>> = const { RefCell::new(None) };
}

struct OldDraw {
    pass: PassId,
    at: u64,
    timer: Option<DrawTimer>,
    timing: Option<DrawTiming>,
    /// The CP gave this draw back: it credits nothing and cannot be armed again.
    cancelled: bool,
}

/// Installed by the checked old route for one DRAW on its issuing thread.
pub(in crate::gpu) struct OldDrawScope;

impl Drop for OldDrawScope {
    fn drop(&mut self) {
        OLD_DRAW.with_borrow_mut(|slot| { slot.take(); });
    }
}

/// The CP enters this after old capture. Drop closes every exit from the arm.
pub(in crate::gpu) struct OldDrawArm;

pub(in crate::gpu) fn enter_old_draw(at: u64) -> Option<OldDrawArm> {
    if !OLD_DRAW_ARMED.load(Ordering::Relaxed) { return None; }
    enter_armed(at)
}

fn enter_armed(at: u64) -> Option<OldDrawArm> {
    OLD_DRAW.with_borrow_mut(|slot| {
        let draw = slot.as_mut()?;
        if draw.at != at || draw.cancelled || draw.timer.is_some() || draw.timing.is_some() { return None; }
        draw.timer = Some(DrawTimer::at(draw.pass, tsc()));
        Some(OldDrawArm)
    })
}

impl OldDrawArm {
    /// The draw was given back (an indirect draw the card path refused): drop the timer with no timing.
    /// Call before `ind_refused`, while the arm is still held. The drop that follows credits nothing.
    pub(in crate::gpu) fn cancel(self) { cancel_armed(); }
}

/// `OldDrawArm::cancel` for a give-back site that cannot reach the arm (it lives in the caller's frame).
/// One relaxed load when not armed.
pub(in crate::gpu) fn cancel_old_draw() {
    if !OLD_DRAW_ARMED.load(Ordering::Relaxed) { return; }
    cancel_armed();
}

fn cancel_armed() {
    OLD_DRAW.with_borrow_mut(|slot| {
        if let Some(draw) = slot.as_mut() {
            draw.timer = None;
            draw.timing = None;
            draw.cancelled = true;
        }
    });
}

impl Drop for OldDrawArm {
    fn drop(&mut self) {
        OLD_DRAW.with_borrow_mut(|slot| {
            if let Some(draw) = slot.as_mut() && let Some(timer) = draw.timer.take() {
                draw.timing = Some(timer.finish_at(tsc()));
            }
        });
    }
}

/// Bracket each actual stage sync. Not armed: one relaxed load, then the action.
#[inline]
pub(in crate::gpu) fn old_stage_wait<T>(action: impl FnOnce() -> T) -> T {
    if !OLD_DRAW_ARMED.load(Ordering::Relaxed) { return action(); }
    timed_stage_wait(action)
}

#[inline(never)]
fn timed_stage_wait<T>(action: impl FnOnce() -> T) -> T {
    let excluded = OLD_DRAW.with_borrow(|slot| Some(slot.as_ref()?.timer.as_ref()?.excluded));
    let Some(excluded) = excluded else { return action(); };
    let start = tsc();
    let result = action();
    let end = tsc();
    OLD_DRAW.with_borrow_mut(|slot| {
        if let Some(timer) = slot.as_mut().and_then(|draw| draw.timer.as_mut()) {
            if let Some(excluded) = timer.excluded.checked_sub(excluded) {
                timer.add_wait(start, end, excluded);
            } else {
                timer.valid = false;
            }
        }
    });
    result
}

pub(in crate::gpu) fn old_stage_wait_not_applicable() {
    if !OLD_DRAW_ARMED.load(Ordering::Relaxed) { return; }
    OLD_DRAW.with_borrow_mut(|slot| {
        if let Some(timer) = slot.as_mut().and_then(|draw| draw.timer.as_mut()) {
            timer.no_wait = true;
        }
    });
}
const SEALED: usize = 1 << (usize::BITS - 1);
static NEXT_RECORDER: AtomicUsize = AtomicUsize::new(1);

#[derive(Default)]
struct Cursors {
    tag: usize,
    members: std::ops::Range<usize>,
    events: std::ops::Range<usize>,
}

thread_local! {
    // Preserve a producer's partially filled blocks between submissions.
    static CURSORS: RefCell<Cursors> = const { RefCell::new(Cursors { tag: 0, members: 0..0, events: 0..0 }) };
}

/// Root submission and accepted buffer are relative to the scored flip.
/// The occurrence ordinal is in decode order within that buffer, including reached children.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(in crate::gpu) struct PassId {
    view: u16,
    flip: u16,
    submission: u32,
    buffer: u32,
    occurrence: u32,
}

impl std::fmt::Display for PassId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{}:{}:{}:{}", self.view, self.flip, self.submission, self.buffer, self.occurrence)
    }
}

impl PassId {
    pub(in crate::gpu) fn new(view: u32, flip: u32, submission: u32, buffer: u32, occurrence: u32) -> Option<Self> {
        Some(Self { view: view.try_into().ok()?, flip: flip.try_into().ok()?, submission, buffer, occurrence })
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(in crate::gpu) struct MemberId {
    pub pass: PassId,
    pub walk: u32,
    pub member: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu) struct MemberValue {
    pub caller: u32,
    pub run: u64,
    pub words: [u32; 5],
}

#[derive(Clone, Copy)]
pub(in crate::gpu) struct TimedMember {
    pub id: MemberId,
    pub value: MemberValue,
    pub ticks: u32,
    pub wait_ticks: u32,
}

impl TimedMember {
    pub(in crate::gpu::native_pass) fn old_ticks(self) -> Option<(u64, u64)> {
        (self.wait_ticks < MISSING_DRAW && self.wait_ticks <= self.ticks).then_some((self.ticks.into(), self.wait_ticks.into()))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu) enum Side { Old = 1, Native = 2 }

#[derive(Clone, Copy)]
pub(in crate::gpu) enum SetupPhase { Begin, Clear, BeginClear, Close }

impl SetupPhase {
    fn bits(self) -> u8 {
        match self { Self::Begin => 1, Self::Clear => 2, Self::BeginClear => 3, Self::Close => 4 }
    }
}

#[derive(Clone, Copy)]
pub(in crate::gpu) struct SetupExpected {
    pub clear: bool,
    pub close: bool,
}

impl SetupExpected {
    pub(super) fn bits(self) -> u8 { 1 | (u8::from(self.clear) << 1) | (u8::from(self.close) << 2) }
}

#[derive(Clone, Copy)]
pub(in crate::gpu) struct SetupTimer {
    pass: PassId,
    phase: SetupPhase,
    start: u64,
}

pub(in crate::gpu) struct DrawTimer {
    pass: PassId,
    start: u64,
    wait: u64,
    excluded: u64,
    last_setup_end: u64,
    wait_pairs: u64,
    no_wait: bool,
    valid: bool,
}

impl DrawTimer {
    fn at(pass: PassId, start: u64) -> Self {
        Self { pass, start, wait: 0, excluded: 0, last_setup_end: start, wait_pairs: 0, no_wait: false, valid: true }
    }

    fn add_wait(&mut self, start: u64, end: u64, excluded: u64) {
        self.wait_pairs += 1;
        match end.checked_sub(start).and_then(|elapsed| elapsed.checked_sub(excluded))
            .and_then(|elapsed| self.wait.checked_add(elapsed))
        {
            Some(wait) => self.wait = wait,
            None => self.valid = false,
        }
    }

    fn exclude_setup(&mut self, setup: SetupTimer, end: u64) {
        let start = setup.start.max(self.start);
        if setup.pass != self.pass || start < self.last_setup_end || end < start {
            self.valid = false;
            return;
        }
        self.excluded += end - start;
        self.last_setup_end = end;
    }

    fn ticks_at(&self, end: u64) -> Option<(u32, u32)> {
        let ticks = end.checked_sub(self.start)?.checked_sub(self.excluded)?;
        if !self.valid || self.wait > ticks || self.no_wait == (self.wait_pairs != 0)
            || self.wait >= u64::from(MISSING_DRAW)
        { return None; }
        Some((ticks.try_into().ok()?, self.wait.try_into().ok()?))
    }

    fn finish_at(self, end: u64) -> DrawTiming {
        DrawTiming { pass: self.pass, ticks: self.ticks_at(end), pairs: 1 + self.wait_pairs }
    }
}

pub(in crate::gpu) struct DrawTiming {
    pass: PassId,
    ticks: Option<(u32, u32)>,
    pairs: u64,
}

#[derive(Clone, Copy)]
pub(in crate::gpu) struct OldSample {
    pass: PassId,
    ticks: u32,
    wait_ticks: u32,
}

impl DrawTiming {
    /// Copy this token to each submitted member. Partial groups cannot price.
    pub(in crate::gpu) fn submitted_members(self, writer: &mut Writer, count: u32) -> Option<OldSample> {
        writer.note_producer();
        writer.extra_pairs += self.pairs;
        let (ticks, wait_ticks) = self.ticks?;
        if count == 0 || !writer.recorder.accepts(self.pass) { return None; }
        if count == 1 { return Some(OldSample { pass: self.pass, ticks, wait_ticks }); }
        let group = writer.recorder.next_group.fetch_add(1, Ordering::Relaxed).try_into().ok()?;
        writer.event(Event::DrawGroup { pass: self.pass, group, count, ticks, wait_ticks });
        Some(OldSample { pass: self.pass, ticks: group, wait_ticks: SHARED_DRAW })
    }
}

impl OldDrawScope {
    /// Finish after the CP's old arm has returned and before leaving this thread.
    pub(in crate::gpu) fn finish(self) -> Option<DrawTiming> {
        OLD_DRAW.with_borrow_mut(|slot| slot.as_mut()?.timing.take())
    }
}

#[derive(Clone, Copy)]
pub(super) struct Settled { pub(super) member: TimedMember, pub(super) side: Side }

#[derive(Clone, Copy, Default)]
struct Group {
    ticks: u64,
    pairs: u64,
    bad: bool,
}

#[derive(Clone, Copy)]
pub(super) enum Event {
    Setup { pass: PassId, phase: SetupPhase, ticks: Option<u64>, thread: u32 },
    Owned { pass: PassId, members: u32, setup: SetupExpected, price: WholePassPrice },
    Refused { capture: Option<u64>, preflight: Option<u64> },
    ExpectedSetup { pass: PassId, setup: SetupExpected },
    Submitted { pass: PassId, old: u32, native: u32 },
    DrawGroup { pass: PassId, group: u32, count: u32, ticks: u32, wait_ticks: u32 },
    Overhead { thread: u32, group: (u64, u64, bool), expected: Option<u64>, extra_pairs: u64 },
}

struct Slot<T: Copy>(UnsafeCell<MaybeUninit<T>>);

// A reserved block gives one writer exclusive access to each slot. Readers
// acquire its publication flag before reading; published values are immutable.
unsafe impl<T: Copy + Send + Sync> Sync for Slot<T> {}

struct Table<T: Copy> {
    slots: Box<[Slot<T>]>,
    flags: Box<[AtomicU8]>,
    next: AtomicUsize,
    dropped: AtomicUsize,
}

impl<T: Copy> Table<T> {
    fn new(cap: usize) -> Self {
        Self {
            slots: (0..cap).map(|_| Slot(UnsafeCell::new(MaybeUninit::uninit()))).collect(),
            flags: (0..cap).map(|_| AtomicU8::new(0)).collect(),
            next: 0.into(),
            dropped: 0.into(),
        }
    }

    fn append(&self, block: &mut std::ops::Range<usize>, value: T, flag: u8) {
        if block.start >= block.end {
            let first = self.next.fetch_add(BLOCK, Ordering::Relaxed);
            *block = first..(first + BLOCK).min(self.slots.len());
        }
        let Some(slot) = block.next() else {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return;
        };
        // SAFETY: this writer owns the reserved slot until publication.
        unsafe { (*self.slots[slot].0.get()).write(value); }
        self.flags[slot].store(flag, Ordering::Release);
    }

    fn entries(&self) -> impl Iterator<Item = (T, u8)> + '_ {
        let end = self.next.load(Ordering::Acquire).min(self.slots.len());
        (0..end).filter_map(|i| {
            let flag = self.flags[i].load(Ordering::Acquire);
            if flag == 0 { return None; }
            // SAFETY: publication initialized the slot and made it immutable.
            Some((unsafe { (*self.slots[i].0.get()).assume_init() }, flag))
        })
    }

    fn bytes(&self) -> usize { size_of_val(self.slots.as_ref()) + size_of_val(self.flags.as_ref()) }
}

/// Only live in an armed window. Acquire a writer once for a producer or receipt batch.
pub(in crate::gpu) struct Recorder {
    pub(super) epoch: u64,
    tag: usize,
    pub(super) side: Side,
    pub(super) view: Option<u32>,
    flips: usize,
    members: Option<Table<TimedMember>>,
    events: Table<Event>,
    leases: AtomicUsize,
    dropped: AtomicUsize,
    pub(super) memory_high: AtomicUsize,
    next_group: AtomicUsize,
}

impl Recorder {
    pub(super) fn new(epoch: u64, side: Side, view: Option<u32>, flips: usize, member_ids: bool) -> Arc<Self> {
        Self::with_caps(epoch, side, view, flips, if member_ids { MEMBER_CAP } else { 0 }, EVENT_CAP)
    }

    #[allow(deprecated)] // fetch_update is available on the workspace Rust version.
    fn with_caps(epoch: u64, side: Side, view: Option<u32>, flips: usize, members: usize, events: usize) -> Arc<Self> {
        Arc::new(Self { epoch, tag: NEXT_RECORDER.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |tag| tag.checked_add(1))
                .expect("whole-pass recorder generation exhausted"), side, view, flips, members: (members != 0).then(|| Table::new(members)),
            events: Table::new(events), leases: 0.into(), dropped: 0.into(), memory_high: 0.into(), next_group: 0.into() })
    }

    #[allow(deprecated)] // fetch_update is available on the workspace Rust version.
    pub(in crate::gpu) fn writer(self: &Arc<Self>) -> Option<Writer> {
        self.leases.fetch_update(Ordering::AcqRel, Ordering::Acquire,
            |count| (count & SEALED == 0).then(|| count + 1)).ok()?;
        let cursors = CURSORS.with_borrow_mut(|cached| {
            if cached.tag == self.tag { std::mem::take(cached) }
            else { Cursors { tag: self.tag, ..Default::default() } }
        });
        Some(Writer { recorder: Arc::clone(self), cursors, identity: Group::default(), expected: None, thread: None, extra_pairs: 0, appending: false })
    }

    pub(in crate::gpu) fn records_members(&self) -> bool { self.members.is_some() }

    /// The window's area view (None: not set).
    pub(in crate::gpu) fn view(&self) -> Option<u32> { self.view }

    /// The side this window measures.
    pub(in crate::gpu) fn side(&self) -> Side { self.side }

    fn accepts(&self, pass: PassId) -> bool {
        self.view.is_none_or(|view| view == u32::from(pass.view)) && usize::from(pass.flip) < self.flips
    }

    pub(super) fn seal(&self) -> bool {
        self.leases.fetch_or(SEALED, Ordering::AcqRel);
        // A lease may belong to a late submission. A partial table can never price.
        let deadline = std::time::Instant::now() + Duration::from_millis(250);
        while self.leases.load(Ordering::Acquire) != SEALED {
            if std::time::Instant::now() >= deadline { return false; }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    }

    pub(super) fn storage_bytes(&self) -> usize {
        self.members.as_ref().map_or(0, Table::bytes) + self.events.bytes() + size_of::<Self>()
    }

    pub(super) fn dropped(&self) -> usize {
        self.dropped.load(Ordering::Relaxed) + self.events.dropped.load(Ordering::Relaxed)
            + self.members.as_ref().map_or(0, |table| table.dropped.load(Ordering::Relaxed))
    }
}

pub(in crate::gpu) struct Writer {
    recorder: Arc<Recorder>,
    cursors: Cursors,
    appending: bool,
    identity: Group,
    expected: Option<u64>,
    thread: Option<u32>,
    extra_pairs: u64,
}

impl Writer {
    fn event(&mut self, event: Event) { self.recorder.events.append(&mut self.cursors.events, event, 1); }

    /// Mark missing checked identity, timing provenance, or an unrecordable settled execution.
    pub(in crate::gpu) fn drop_evidence(&self) { self.recorder.dropped.fetch_add(1, Ordering::Relaxed); }

    /// Arm one checked old DRAW. Its CP and executor seams run on this thread.
    pub(in crate::gpu) fn old_draw_begin(&self, pass: PassId, at: u64) -> Option<OldDrawScope> {
        if self.recorder.side != Side::Old || !self.recorder.records_members() { return None; }
        if !self.recorder.accepts(pass) {
            self.drop_evidence();
            return None;
        }
        OLD_DRAW.with_borrow_mut(|slot| {
            if slot.is_some() { self.drop_evidence(); return None; }
            *slot = Some(OldDraw { pass, at, timer: None, timing: None, cancelled: false });
            Some(OldDrawScope)
        })
    }

    /// Declare the setup required by the checked pass record, even if a read is lost.
    pub(in crate::gpu) fn expect_setup(&mut self, pass: PassId, setup: SetupExpected) {
        if self.recorder.accepts(pass) { self.event(Event::ExpectedSetup { pass, setup }); }
        else { self.drop_evidence(); }
    }

    /// Call only at the actual pass operation. Use BeginClear for a fused load-op clear.
    pub(in crate::gpu) fn pass_setup_begin(&self, pass: PassId, side: Side, phase: SetupPhase) -> Option<SetupTimer> {
        if side != self.recorder.side { return None; }
        if !self.recorder.accepts(pass) {
            self.drop_evidence();
            return None;
        }
        Some(SetupTimer { pass, phase, start: tsc() })
    }

    /// Supply the old DRAW timer only when this setup operation overlaps that DRAW.
    pub(in crate::gpu) fn pass_setup_end(&mut self, timer: SetupTimer, draw: Option<&mut DrawTimer>) {
        let end = tsc();
        if let Some(draw) = draw {
            draw.exclude_setup(timer, end);
        } else if self.recorder.side == Side::Old {
            OLD_DRAW.with_borrow_mut(|slot| {
                if let Some(draw) = slot.as_mut().and_then(|draw| draw.timer.as_mut()) {
                    draw.exclude_setup(timer, end);
                }
            });
        }
        if self.recorder.side == Side::Old { self.extra_pairs += 1; }
        self.event(Event::Setup { pass: timer.pass, phase: timer.phase, ticks: end.checked_sub(timer.start),
            thread: unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } });
    }

    /// Copy only submitted executions. Native windows include kept old executions too.
    pub(in crate::gpu) fn settled_member(
        &mut self, id: MemberId, value: MemberValue, side: Side, old: Option<OldSample>,
    ) {
        if !self.recorder.records_members() { return; }
        if !self.recorder.accepts(id.pass) {
            self.drop_evidence();
            return;
        }
        let (ticks, wait_ticks) = if self.recorder.side == Side::Old {
            old.filter(|timing| timing.pass == id.pass).map(|timing| (timing.ticks, timing.wait_ticks)).unwrap_or((0, MISSING_DRAW))
        } else {
            (0, 0)
        };
        if !self.appending { self.drop_evidence(); }
        let table = self.recorder.members.as_ref().unwrap();
        table.append(&mut self.cursors.members, TimedMember { id, value, ticks, wait_ticks }, side as u8);
    }

    fn note_producer(&mut self) {
        let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        if self.thread.is_some_and(|previous| previous != thread) { self.drop_evidence(); }
        self.thread = Some(thread);
    }

    /// Wrap the submitted copy-out loop outside the existing scored timers.
    pub(in crate::gpu) fn identity_append<T>(&mut self, append: impl FnOnce(&mut Self) -> T) -> T {
        self.note_producer();
        let start = tsc();
        self.appending = true;
        let result = append(self);
        self.appending = false;
        self.identity.pairs += 1;
        match tsc().checked_sub(start).and_then(|elapsed| self.identity.ticks.checked_add(elapsed)) {
            Some(ticks) => self.identity.ticks = ticks,
            None => self.identity.bad = true,
        }
        result
    }

    /// Count copy-out batches independently of the timing wrapper.
    /// Zero attests that this producer only supplies counts or timing tokens.
    pub(in crate::gpu) fn complete_identity(&mut self, batches: u64) {
        if self.expected.replace(batches).is_some() { self.drop_evidence(); }
        self.note_producer();
    }

    /// Record queue-confirmed Spot totals independently of the identity copies.
    pub(in crate::gpu) fn submitted_counts(&mut self, pass: PassId, old: u32, native: u32) {
        if !self.recorder.accepts(pass) || (old == 0 && native == 0) {
            self.drop_evidence();
            return;
        }
        if self.recorder.side == Side::Old { self.note_producer(); }
        self.event(Event::Submitted { pass, old, native });
    }

    /// Credit only an owned, submitted part. C2 phases must exclude separately timed setup.
    pub(in crate::gpu) fn owned_part(&mut self, pass: PassId, members: u32, setup: SetupExpected, price: WholePassPrice) {
        if self.recorder.side == Side::Native && self.recorder.accepts(pass) && members > 0 {
            self.event(Event::Owned { pass, members, setup, price });
        } else {
            self.drop_evidence();
        }
    }

    pub(in crate::gpu) fn refused(&mut self, capture_ticks: Option<u64>, preflight_ticks: Option<u64>) {
        self.event(Event::Refused { capture: capture_ticks, preflight: preflight_ticks });
    }

    pub(in crate::gpu) fn note_memory_high_water(&self, bytes: usize) {
        if let Some(encoded) = bytes.checked_add(1) {
            self.recorder.memory_high.fetch_max(encoded, Ordering::Relaxed);
        } else { self.drop_evidence(); }
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        if let Some(thread) = self.thread {
            self.event(Event::Overhead { thread, expected: self.expected, extra_pairs: self.extra_pairs,
                group: (self.identity.ticks, self.identity.pairs, self.identity.bad) });
        } else if self.extra_pairs != 0 {
            self.drop_evidence();
        }
        let _ = CURSORS.try_with(|cache| {
            let mut cached = cache.borrow_mut();
            if cached.tag != self.cursors.tag { *cached = Cursors { tag: self.cursors.tag, ..Default::default() }; }
            if self.cursors.members.len() > cached.members.len() { cached.members = std::mem::take(&mut self.cursors.members); }
            if self.cursors.events.len() > cached.events.len() { cached.events = std::mem::take(&mut self.cursors.events); }
        });
        self.recorder.leases.fetch_sub(1, Ordering::AcqRel);
    }
}



#[derive(Clone, Copy, Default)]
pub(super) struct Frame {
    pub(super) flips: usize,
    pub(super) ticks: u64,
    pub(super) complete: bool,
}

impl Frame {
    pub(super) fn mean_us(self, hz: u64) -> Option<f64> {
        (self.complete && self.flips > 0 && self.ticks > 0 && hz > 0)
            .then(|| self.ticks as f64 * 1e6 / hz as f64 / self.flips as f64)
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Setup {
    seen: u8,
    pub(super) ticks: [u64; 4],
    pub(super) pairs: [u64; 4],
    pub(super) bad: bool,
}

impl Setup {
    fn note(&mut self, phase: SetupPhase, ticks: Option<u64>) {
        let bits = phase.bits();
        self.bad |= self.seen & bits != 0 || ticks.is_none();
        self.seen |= bits;
        self.ticks[phase as usize] += ticks.unwrap_or(0);
        self.pairs[phase as usize] += 1;
    }

    pub(super) fn matches(self, expected: SetupExpected) -> bool { !self.bad && self.seen == expected.bits() }

    pub(super) fn net(self, pair: f64) -> [f64; 4] {
        std::array::from_fn(|i| (self.ticks[i] as f64 - self.pairs[i] as f64 * pair).max(0.0))
    }
}

pub(super) struct WindowData {
    pub(super) recorder: Arc<Recorder>,
    pub(super) frame: Frame,
    pub(super) pair: f64,
    pub(super) tsc_pair: f64,
    pub(super) tsc_hz: f64,
    pub(super) thread_bound: Option<f64>,
    pub(super) drained: bool,
}

impl WindowData {
    pub(super) fn expected_setups(&self) -> BTreeMap<PassId, Option<SetupExpected>> {
        let mut expected = BTreeMap::new();
        for event in self.events() {
            if let Event::ExpectedSetup { pass, setup } = event {
                expected.entry(pass).and_modify(|value| *value = None).or_insert(Some(setup));
            }
        }
        expected
    }

    pub(super) fn setups(&self) -> BTreeMap<PassId, Setup> {
        let mut setups = BTreeMap::<_, Setup>::new();
        for event in self.events() {
            if let Event::Setup { pass, phase, ticks, .. } = event {
                setups.entry(pass).or_default().note(phase, ticks);
            }
        }
        setups
    }

    pub(super) fn events(&self) -> impl Iterator<Item = Event> + '_ {
        self.recorder.events.entries().map(|(event, _)| event)
    }

    pub(super) fn members(&self) -> impl Iterator<Item = Settled> + '_ {
        self.recorder.members.iter().flat_map(Table::entries).map(|(member, flag)| {
            Settled { member, side: if flag == Side::Native as u8 { Side::Native } else { Side::Old } }
        })
    }

    pub(super) fn owned(&self) -> BTreeMap<PassId, (u64, SetupExpected, bool)> {
        let mut owned = BTreeMap::new();
        for event in self.events() {
            if let Event::Owned { pass, members, setup, .. } = event {
                let part = owned.entry(pass).or_insert((0, setup, true));
                part.0 += u64::from(members);
                part.2 &= part.1.bits() == setup.bits();
            }
        }
        owned
    }

    pub(super) fn dropped(&self) -> usize {
        self.recorder.dropped() + usize::from(!self.drained)
    }

    pub(super) fn member_row(&self, out: &mut String, label: &str) {
        let Some(table) = &self.recorder.members else { return; };
        let view = view_field(self.recorder.view);
        let rows = self.members().count();
        let dropped = self.dropped();
        let flips = self.frame.flips;
        let table_bytes = table.bytes();
        let _ = writeln!(out, "NPASS MEMBER_ID label={label} view={view} flips={flips} rows={rows} table_bytes={table_bytes} dropped={dropped}");
    }

    pub(super) fn complete(&self) -> bool {
        self.dropped() == 0 && self.frame.complete && self.frame.flips == self.recorder.flips
    }

    pub(super) fn submitted(&self) -> BTreeMap<PassId, (u64, u64)> {
        let mut counts = BTreeMap::<_, (u64, u64)>::new();
        for event in self.events() {
            if let Event::Submitted { pass, old, native } = event {
                let total = counts.entry(pass).or_default();
                total.0 += u64::from(old);
                total.1 += u64::from(native);
            }
        }
        counts
    }

    pub(super) fn identities_complete(&self) -> bool {
        let mut ids = BTreeSet::new();
        let mut seen = BTreeMap::<_, (u64, u64)>::new();
        for row in self.members() {
            if !ids.insert(row.member.id) { return false; }
            let counts = seen.entry(row.member.id.pass).or_default();
            match row.side { Side::Old => counts.0 += 1, Side::Native => counts.1 += 1 }
        }
        !seen.is_empty() && self.complete() && seen == self.submitted()
    }

    pub(super) fn group_cost_rows(
        &self, out: &mut String, label: &str, capture: &[super::super::cost::reader::CaptureGroup],
    ) -> Option<f64> {
        if !self.recorder.records_members() { return None; }
        let (mut ticks, mut pairs, mut expected, mut extra_pairs) = (0, 0, 0, 0);
        let mut valid = self.complete();
        let mut by_thread = BTreeMap::<_, u64>::new();
        for event in self.events() {
            if let Event::Overhead { thread, group: (raw, hits, bad), expected: batches, extra_pairs: extra } = event {
                valid &= !bad && batches == Some(hits);
                ticks += raw;
                pairs += hits;
                expected += batches.unwrap_or(0);
                extra_pairs += extra;
                if hits > 0 { *by_thread.entry(thread).or_default() += raw; }
            }
        }
        let count = |n: Option<u64>| n.map_or_else(|| "unavailable".into(), |n| n.to_string());
        let view = view_field(self.recorder.view);
        valid &= pairs > 0 && expected == pairs;
        let identity = super::super::cost::reader::CaptureGroup {
            name: "identity_append", starts: Some(expected), pairs: Some(pairs), ticks: valid.then_some(ticks),
            workers: Some(by_thread.len()),
        };
        let groups = || std::iter::once(&identity).chain(capture);
        for group in groups() {
            let _ = writeln!(out, "NPASS D1_GROUP label={label} view={view} group={} complete={} pairs={} expected_pairs={} workers={}",
                group.name, u8::from(group.ticks.is_some() && self.complete()), count(group.pairs), count(group.starts),
                count(group.workers.map(|n| n as u64)));
        }
        let calibrated = self.tsc_scale().filter(|_| self.complete());
        for group in groups() {
            let measured = calibrated.zip(group.ticks).zip(group.pairs).map(|((us, ticks), pairs)| {
                let net = (ticks as f64 - pairs as f64 * self.tsc_pair).max(0.0);
                (per(net * us * 1e3, pairs), per(net * us, self.frame.flips as u64))
            });
            let largest = calibrated.zip(by_thread.values().copied().max())
                .filter(|_| group.name == "identity_append" && measured.is_some()).map(|(us, ticks)| us * ticks as f64);
            let _ = writeln!(out, "NPASS C3_COST label={label} group={} hits={} ticks={} timer_pair_ticks={} per_unit_ns={} us_per_flip={} largest_thread_us={}",
                group.name, count(group.pairs), count(group.ticks.filter(|_| measured.is_some())),
                field(measured.map(|_| self.tsc_pair)), field(measured.map(|v| v.0)), field(measured.map(|v| v.1)), field(largest));
        }
        let members = self.members().count() as u64;
        let scale = calibrated.filter(|_| valid && !capture.is_empty() && self.identities_complete() && members != 0)?;
        let ticks = groups().try_fold(0.0, |sum, group| {
            Some(sum + group.ticks? as f64 + group.pairs? as f64 * self.tsc_pair)
        })?;
        Some(per((ticks + extra_pairs as f64 * self.tsc_pair) * scale, members))
    }

    pub(super) fn tsc_scale(&self) -> Option<f64> {
        (self.tsc_hz.is_finite() && self.tsc_hz > 0.0 && self.tsc_pair.is_finite() && self.tsc_pair > 0.0)
            .then(|| 1e6 / self.tsc_hz)
    }

    /// Price only if each selected shared interval includes its entire submitted group.
    pub(super) fn old_draw_totals(&self, select: impl Fn(MemberId) -> bool) -> (u64, u64, u64, u64) {
        self.old_draw_by_pass(select).into_values().fold((0, 0, 0, 0), |a, b| {
            (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3)
        })
    }

    pub(super) fn old_draw_by_pass(
        &self, select: impl Fn(MemberId) -> bool,
    ) -> BTreeMap<PassId, (u64, u64, u64, u64)> {
        let mut totals = BTreeMap::<_, (u64, u64, u64, u64)>::new();
        let mut selected = BTreeMap::<_, (u64, PassId)>::new();
        let mut all = BTreeMap::<_, u64>::new();
        for row in self.members() {
            let shared = row.member.wait_ticks == SHARED_DRAW;
            let group = row.member.ticks;
            if shared { *all.entry(group).or_default() += 1; }
            if !select(row.member.id) { continue; }
            let pass = row.member.id.pass;
            let (members, draw, wait, missing) = totals.entry(pass).or_default();
            *members += 1;
            if row.side != Side::Old {
                *missing += 1;
            } else if shared {
                let item = selected.entry(group).or_insert((0, pass));
                item.0 += 1;
                *missing += u64::from(item.1 != pass);
            } else if let Some((ticks, wait_ticks)) = row.member.old_ticks() {
                *draw += ticks;
                *wait += wait_ticks;
            } else {
                *missing += 1;
            }
        }
        for event in self.events() {
            if let Event::DrawGroup { pass, group, count, ticks, wait_ticks } = event
                && let Some((picked, member_pass)) = selected.remove(&group)
            {
                let (_, draw, wait, missing) = totals.get_mut(&member_pass).unwrap();
                if picked == u64::from(count) && all.get(&group) == Some(&picked) && pass == member_pass {
                    *draw += u64::from(ticks);
                    *wait += u64::from(wait_ticks);
                } else {
                    *missing += picked;
                }
            }
        }
        for (count, pass) in selected.into_values() {
            totals.get_mut(&pass).unwrap().3 += count;
        }
        totals
    }
}

pub(super) fn field(value: Option<f64>) -> String {
    value.filter(|value| value.is_finite()).map_or_else(|| "unavailable".into(), |value| format!("{value:.3}"))
}

pub(super) fn view_field(view: Option<u32>) -> String { view.map_or_else(|| "unknown".into(), |value| value.to_string()) }

pub(super) fn per(total: f64, count: u64) -> f64 { if count == 0 { 0.0 } else { total / count as f64 } }

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::wholepass_report::{ControlCost, Proof, frame_bound, join_control, old_supplement};
    use crate::gpu::native_pass::direct::counts::{C2Phase, C2Price};

    const HZ: u64 = 1_000_000;
    const FRAME: Frame = Frame { flips: 128, ticks: 1_280_000, complete: true };
    const EXPECTED: SetupExpected = SetupExpected { clear: true, close: true };

    fn recorder(side: Side, ids: bool) -> Arc<Recorder> {
        Recorder::with_caps(1, side, Some(6), 128, if ids { BLOCK * 2 } else { 0 }, BLOCK * 2)
    }

    fn pass() -> PassId { PassId::new(6, 0, 1, 2, 3).unwrap() }

    fn member(index: u32) -> MemberId { MemberId { pass: pass(), walk: 4, member: index } }

    fn value(index: u32) -> MemberValue { MemberValue { caller: 7, run: 8, words: [1, 2, 3, 4, index] } }

    fn setup(writer: &mut Writer) {
        writer.expect_setup(pass(), EXPECTED);
        for (phase, ticks) in [(SetupPhase::BeginClear, 7), (SetupPhase::Close, 5)] {
            writer.event(Event::Setup { pass: pass(), phase, ticks: Some(ticks), thread: 1 });
        }
    }

    fn old(indices: &[u32], complete: bool) -> Arc<Recorder> {
        let recorder = recorder(Side::Old, true);
        let mut writer = recorder.writer().unwrap();
        writer.appending = true;
        for &index in indices {
            writer.settled_member(member(index), value(index), Side::Old,
                Some(OldSample { pass: pass(), ticks: 100, wait_ticks: 20 }));
        }
        setup(&mut writer);
        writer.submitted_counts(pass(), indices.len() as u32, 0);
        writer.complete_identity(u64::from(complete));
        writer.identity = Group { ticks: 2, pairs: 1, bad: false };
        drop(writer);
        recorder
    }

    fn native(indices: &[u32], parts: u32, price: WholePassPrice) -> Arc<Recorder> {
        let recorder = recorder(Side::Native, true);
        let mut writer = recorder.writer().unwrap();
        writer.appending = true;
        for &index in indices {
            writer.settled_member(member(index), value(index), Side::Native, None);
        }
        if parts != 0 {
            setup(&mut writer);
            writer.submitted_counts(pass(), 0, indices.len() as u32);
            for _ in 0..parts {
                writer.owned_part(pass(), indices.len() as u32 / parts, EXPECTED, price);
            }
        }
        writer.refused(Some(13), Some(17));
        writer.note_memory_high_water(4096);
        drop(writer);
        recorder
    }

    fn price() -> WholePassPrice {
        WholePassPrice { ticks: [5, 4, 3, 2, 5, 20, 4], pairs: [1; 7], wait_ticks: 4, wait_pairs: 1,
            waited_parts: 1, thread: 1, not_applicable: 0 }
    }

    fn capture() -> [super::super::super::cost::reader::CaptureGroup; 2] {
        ["packet_open", "packet_compare"].map(|name| super::super::super::cost::reader::CaptureGroup {
            name, starts: Some(2), pairs: Some(2), ticks: Some(3), workers: Some(1),
        })
    }

    fn data(recorder: Arc<Recorder>, label: &str, out: &mut String) -> WindowData {
        let drained = recorder.seal();
        let mut data = WindowData { recorder, frame: FRAME, pair: 1.0, tsc_pair: 1.0, tsc_hz: HZ as f64,
            drained, thread_bound: None };
        data.thread_bound = data.group_cost_rows(out, label, &capture());
        data
    }

    fn report(proof: &mut Proof, out: &mut String, label: &str, view: u32, recorder: Option<Arc<Recorder>>) {
        proof.report(out, label, Some(view), recorder, FRAME, HZ, 1.0, 1.0, HZ as f64, &capture());
    }

    #[test]
    fn wholepass_draw_excludes_setup_and_measures_wait() {
        assert_eq!(size_of::<TimedMember>(), 64);
        let mut draw = DrawTimer::at(pass(), 100);
        assert_eq!(draw.ticks_at(110), None);
        draw.exclude_setup(SetupTimer { pass: pass(), phase: SetupPhase::BeginClear, start: 95 }, 115);
        draw.add_wait(120, 128, 0);
        draw.add_wait(135, 149, 3);
        assert_eq!(draw.ticks_at(160), Some((45, 19)));

        let mut no_wait = DrawTimer::at(pass(), 4);
        no_wait.no_wait = true;
        assert_eq!(no_wait.ticks_at(4 + u64::from(u32::MAX)), Some((u32::MAX, 0)));
        assert_eq!(no_wait.ticks_at(5 + u64::from(u32::MAX)), None);
        no_wait.add_wait(5, 4, 0);
        assert_eq!(no_wait.ticks_at(8), None);
    }

    fn timed_draw(recorder: &Arc<Recorder>, at: u64, cancel: bool) -> Option<DrawTiming> {
        let writer = recorder.writer().unwrap();
        let scope = writer.old_draw_begin(pass(), at).unwrap();
        let arm = enter_armed(at).unwrap();
        assert_eq!(timed_stage_wait(|| 5), 5);
        if cancel { arm.cancel(); } else { drop(arm); }
        assert!(enter_armed(at).is_none());
        scope.finish()
    }

    #[test]
    fn wholepass_cancelled_old_draw_credits_nothing() {
        let recorder = recorder(Side::Old, true);
        assert!(timed_draw(&recorder, 9, true).is_none());
        // The slot is clear again, and a stage wait after the cancel does not panic or record.
        assert_eq!(timed_stage_wait(|| 6), 6);
        let writer = recorder.writer().unwrap();
        let scope = writer.old_draw_begin(pass(), 10).unwrap();
        let arm = enter_armed(10).unwrap();
        arm.cancel();
        assert_eq!(timed_stage_wait(|| 7), 7);
        assert!(scope.finish().is_none());
        drop(writer);
        // The members the given-back draw would have covered stay unpriced.
        let mut writer = recorder.writer().unwrap();
        writer.identity_append(|writer| writer.settled_member(member(0), value(0), Side::Old, None));
        writer.complete_identity(1);
        drop(writer);
        let data = data(recorder, "IA", &mut String::new());
        assert_eq!(data.old_draw_totals(|_| true), (1, 0, 0, 1));
    }

    #[test]
    fn wholepass_finished_old_draw_credits_once_and_submitted_counts_reconcile() {
        let recorder = recorder(Side::Old, true);
        let timing = timed_draw(&recorder, 9, false).unwrap();
        assert_eq!(timing.pairs, 2);
        let (ticks, wait) = timing.ticks.unwrap();
        assert!(wait <= ticks);
        let mut writer = recorder.writer().unwrap();
        let shared = timing.submitted_members(&mut writer, 2).unwrap();
        writer.identity_append(|writer| {
            writer.settled_member(member(0), value(0), Side::Old, Some(shared));
            writer.settled_member(member(1), value(1), Side::Old, Some(shared));
        });
        writer.complete_identity(1);
        writer.submitted_counts(pass(), 2, 0);
        drop(writer);
        let data = data(recorder, "IA", &mut String::new());
        assert!(data.identities_complete());
        assert_eq!(data.submitted().get(&pass()), Some(&(2, 0)));
        // One shared interval, charged once for the two members.
        assert_eq!(data.old_draw_totals(|_| true), (2, u64::from(ticks), u64::from(wait), 0));
    }

    #[test]
    fn wholepass_not_armed_stage_wait_touches_nothing() {
        // No old draw is installed on this thread: the action runs once and the slot stays empty.
        let mut calls = 0;
        assert_eq!(old_stage_wait(|| { calls += 1; 3 }), 3);
        assert_eq!(timed_stage_wait(|| { calls += 1; 4 }), 4);
        assert_eq!(calls, 2);
        assert!(enter_armed(1).is_none());
        cancel_armed();
        assert!(OLD_DRAW.with_borrow(|slot| slot.is_none()));
    }

    #[test]
    fn wholepass_shared_draw_requires_all_submitted_members() {
        let recorder = recorder(Side::Old, true);
        let mut writer = recorder.writer().unwrap();
        let draw = DrawTiming { pass: pass(), ticks: Some((80, 20)), pairs: 2 };
        let shared = draw.submitted_members(&mut writer, 2).unwrap();
        writer.identity_append(|writer| {
            writer.settled_member(member(0), value(0), Side::Old, Some(shared));
            writer.settled_member(member(1), value(1), Side::Old, Some(shared));
        });
        writer.complete_identity(1);
        drop(writer);
        let data = data(recorder, "IA", &mut String::new());
        assert_eq!(data.old_draw_totals(|_| true), (2, 80, 20, 0));
        assert_eq!(data.old_draw_totals(|id| id.member == 1), (1, 0, 0, 1));
    }

    #[test]
    fn wholepass_controls_keep_draw_and_setup_separate_and_check_group_pairs() {
        let mut out = String::new();
        let native = data(native(&[0, 1], 1, price()), "N", &mut out);
        let ia = data(old(&[1, 0], true), "IA", &mut out);
        ia.member_row(&mut out, "IA");
        old_supplement(&mut out, "IA", &ia, HZ);
        let control = join_control(&mut out, "IA", &native, &ia, HZ);
        assert!(control.parity);
        assert_eq!(control.raw, Some((100.0, 20.0)));
        assert_eq!(control.thread_bound, Some(6.5));
        assert!(out.contains("pass_id=6:0:1:2:3 side=old members=2 setup_available=1 draw_us=200.000 setup_us=12.000"));
        assert!(out.contains("draw_ticks=200 wait_ticks=40 setup_available=1 setup_ticks=12"));
        let a = out.find("group=packet_compare complete=1 pairs=2").unwrap();
        let b = out.find("C3_COST label=IA group=identity_append").unwrap();
        assert!(a < b);

        let incomplete = data(old(&[0, 1], false), "IA2", &mut out);
        assert!(incomplete.thread_bound.is_none());
        assert!(out.contains("group=identity_append complete=0 pairs=1 expected_pairs=0"));
    }

    #[test]
    fn wholepass_join_rejects_missing_duplicates_and_different_values() {
        let mut out = String::new();
        let n = data(native(&[0, 0, 1, 3], 1, price()), "N", &mut out);
        let old = old(&[0, 2, 2, 5], true);
        let mut writer = old.writer().unwrap();
        writer.identity_append(|writer| writer.settled_member(member(1), value(9), Side::Old, None));
        writer.complete_identity(1);
        writer.drop_evidence();
        drop(writer);
        let control = join_control(&mut out, "IA", &n, &data(old, "IA", &mut String::new()), HZ);
        assert!(!control.parity);
        assert!(out.contains("matched=0 unmatched=4 ambiguous=1 duplicate=1 value_different=1 dropped=1"));
        assert!(out.contains("old_member_us=unavailable old_sync_wait_us=unavailable"));
    }

    #[test]
    fn wholepass_drift_floor_and_strict_cost() {
        let mut out = String::new();
        let control = ControlCost { members: 2, raw: Some((11.0, 2.0)), parity: true,
            ia_mean: Some(21.0), ia_members_per_flip: 2.0, thread_bound: Some(4.0), ..Default::default() };
        assert_eq!(frame_bound(Some(9.0), Some(4.0), Some(11.0), 2.0), Some(1.0));
        assert_eq!(control.render(&mut out, "IA", 6, Some(9.0), Some(11.0), Some((3.0, 3.0, 0.0))), "PASS");
        assert!(out.contains("bound_frame_us=7.000 bound_thread_us=4.000 bound_us=7.000 old_member_us_corr=4.000 old_sync_wait_us_corr=0.000"));
        let second = ControlCost { thread_bound: Some(12.0), ..control };
        assert_eq!(second.render(&mut out, "IA2", 6, Some(9.0), Some(11.0), Some((0.0, 0.0, 0.0))), "FAIL");
        let missing = ControlCost { thread_bound: None, ..second };
        assert_eq!(missing.render(&mut out, "IA2", 6, Some(9.0), Some(11.0), Some((0.0, 0.0, 0.0))), "NOT_RUN");
        assert!(out.lines().last().unwrap().contains("bound_frame_us=unavailable bound_thread_us=unavailable bound_us=unavailable"));
    }

    #[test]
    fn wholepass_native_keeps_one_row_and_charges_setup_once() {
        let mut proof = Proof::default();
        let mut out = String::from("NPASS C2_PRICE old=1
NPASS NATIVE_COST old=2
NPASS C3 old=3
");
        report(&mut proof, &mut out, "N", 6, Some(native(&[0, 1], 2, price())));
        assert_eq!(out.matches("NPASS NATIVE_COST").count(), 1);
        assert!(out.starts_with("NPASS C2_PRICE old=1
NPASS NATIVE_COST label=N view=6 flips=128 owned_parts=2 owned_members=2 status=OK c2_us_per_member=41.000"));
        assert!(out.contains("setup_passes=1 setup_available=1 setup_us=10.000"));
        assert!(out.contains("sync_wait_us=6.000 sync_wait_us_per_member=3.000"));
        assert!(out.contains("refused_capture_us=13.000 refused_preflight_us=17.000 working_high_water_bytes=4096"));
        assert!(out.contains("NPASS C3 old=3
"));
    }

    #[test]
    fn wholepass_missing_price_and_no_owned_parts_never_print_prices() {
        let mut proof = Proof::default();
        let mut out = String::new();
        let mut partial = price();
        partial.ticks[0] = 0;
        partial.pairs[0] = 0;
        report(&mut proof, &mut out, "N", 6, Some(native(&[0], 1, partial)));
        assert!(out.contains("status=NOT_RUN c2_us_per_member=unavailable c2_us_per_flip=unavailable"));
        report(&mut proof, &mut out, "F", 6, Some(recorder(Side::Native, false)));
        assert!(out.contains("status=HOLD c2_us_per_member=unavailable c2_us_per_flip=unavailable"));
        assert!(out.contains("refused_capture_us=unavailable refused_preflight_us=unavailable working_high_water_bytes=unavailable"));
    }

    #[test]
    fn wholepass_part_excludes_earlier_refusals_and_requires_explicit_omissions() {
        let mut price = C2Price::with_clock(true, || 0);
        price.note(C2Phase::Preflight, 90);
        let start = price.whole_pass_begin().unwrap();
        price.note(C2Phase::Issue, 31);
        let measured = price.whole_pass(start, &[C2Phase::Preflight, C2Phase::Sync, C2Phase::Bindings,
            C2Phase::Resolve, C2Phase::State, C2Phase::Close]).unwrap();
        assert!(measured.complete());
        assert_eq!(measured.ticks, [0, 0, 0, 0, 0, 31, 0]);
    }

    #[test]
    fn wholepass_blocks_and_submitted_totals_detect_omissions() {
        let recorder = Recorder::with_caps(2, Side::Old, Some(6), 128, BLOCK, BLOCK * 2);
        for index in 0..=BLOCK as u32 {
            let mut writer = recorder.writer().unwrap();
            writer.appending = true;
            writer.settled_member(member(index), value(index), Side::Old, None);
        }
        recorder.writer().unwrap().submitted_counts(pass(), BLOCK as u32 + 1, 0);
        let data = data(recorder, "IA", &mut String::new());
        assert_eq!(data.members().count(), BLOCK);
        assert!(!data.identities_complete());
        assert_eq!(data.dropped(), 1);
        assert!(data.recorder.writer().is_none());
    }

    #[test]
    fn wholepass_proof_requires_order_view_and_both_controls() {
        let mut out = String::new();
        for view in [6, 1] {
            let mut proof = Proof::default();
            report(&mut proof, &mut out, "A", 6, None);
            report(&mut proof, &mut out, "IA", 6, Some(old(&[0, 1], true)));
            report(&mut proof, &mut out, "N", 6, Some(native(&[0, 1], 1, price())));
            report(&mut proof, &mut out, "IA2", 6, Some(old(&[0, 1], true)));
            report(&mut proof, &mut out, "A2", view, None);
            assert!(out.lines().last().unwrap().contains(if view == 6 {
                "status=PASS ia=PASS ia2=PASS"
            } else { "status=NOT_RUN ia=NOT_RUN ia2=NOT_RUN" }));
        }
    }
}
