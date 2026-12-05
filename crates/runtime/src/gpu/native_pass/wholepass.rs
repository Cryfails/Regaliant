//! Armed Spot measurements. Receipts copy checked identity and timing at settlement.
#![allow(dead_code)] // The whole-pass integration supplies the CP and executor call sites.

use std::cell::{RefCell, UnsafeCell};
use std::collections::BTreeMap;
use std::fmt::Write;
use std::mem::MaybeUninit;
use std::sync::{Arc, atomic::{AtomicU8, AtomicUsize, Ordering}};
use std::time::Duration;

use crate::gpu::flightrec;
use crate::gpu::native_pass::direct::counts::WholePassPrice;

const MEMBER_CAP: usize = 131_072;
const EVENT_CAP: usize = 16_384;
const BLOCK: usize = 64;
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
    pub(super) fn old_ticks(self) -> Option<(u64, u64)> {
        (self.wait_ticks <= self.ticks).then_some((self.ticks.into(), self.wait_ticks.into()))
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
    valid: bool,
}

impl DrawTimer {
    fn at(pass: PassId, start: u64) -> Self {
        Self { pass, start, wait: 0, excluded: 0, last_setup_end: start, wait_pairs: 0, valid: true }
    }

    /// Wrap each actual sync_stage call, including calls that return without blocking.
    pub(in crate::gpu) fn stage_wait<T>(&mut self, action: impl FnOnce() -> T) -> T {
        let start = flightrec::now();
        let value = action();
        self.add_wait(start, flightrec::now());
        value
    }

    fn add_wait(&mut self, start: u64, end: u64) {
        self.wait_pairs += 1;
        match end.checked_sub(start).and_then(|elapsed| self.wait.checked_add(elapsed)) {
            Some(wait) => self.wait = wait,
            None => self.valid = false,
        }
    }

    fn exclude_setup(&mut self, setup: SetupTimer, end: u64) {
        let start = setup.start.max(self.start);
        if start < self.last_setup_end || end < start {
            self.valid = false;
            return;
        }
        self.excluded += end - start;
        self.last_setup_end = end;
    }

    fn ticks_at(&self, end: u64) -> Option<(u32, u32)> {
        let ticks = end.checked_sub(self.start)?.checked_sub(self.excluded)?;
        if !self.valid || self.wait > ticks { return None; }
        Some((ticks.try_into().ok()?, self.wait.try_into().ok()?))
    }

    /// Finish at the old DRAW arm's exit. Settlement can happen on another thread.
    pub(in crate::gpu) fn finish(self, writer: &mut Writer) -> DrawTiming {
        let end = flightrec::now();
        writer.overhead.pairs += 1 + self.wait_pairs;
        DrawTiming { pass: self.pass, ticks: self.ticks_at(end) }
    }
}

pub(in crate::gpu) struct DrawTiming {
    pass: PassId,
    ticks: Option<(u32, u32)>,
}

impl DrawTiming {
    /// A single old DRAW may issue several records in this pass. Attribute its
    /// time once and propagate an invalid sample to every record it covered.
    pub(in crate::gpu) fn submitted_members(self, count: u32) -> impl Iterator<Item = Self> {
        (0..count).map(move |i| Self {
            pass: self.pass,
            ticks: if i == 0 { self.ticks } else { self.ticks.map(|_| (0, 0)) },
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Settled { pub(super) member: TimedMember, pub(super) side: Side }

#[derive(Clone, Copy, Default)]
pub(super) struct Overhead {
    identity: Option<u64>,
    identity_pairs: u64,
    identity_thread: Option<u32>,
    capture: Option<u64>,
    pairs: u64,
}

#[derive(Clone, Copy)]
pub(super) enum Event {
    Setup { pass: PassId, phase: SetupPhase, ticks: Option<u64>, thread: u32 },
    Owned { pass: PassId, members: u32, setup: SetupExpected, price: WholePassPrice },
    Refused { capture: u64, preflight: u64 },
    Overhead(Overhead),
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
}

impl Recorder {
    pub(super) fn new(epoch: u64, side: Side, view: Option<u32>, flips: usize, member_ids: bool) -> Arc<Self> {
        Self::with_caps(epoch, side, view, flips, if member_ids { MEMBER_CAP } else { 0 }, EVENT_CAP)
    }

    #[allow(deprecated)] // fetch_update is available on the workspace Rust version.
    fn with_caps(epoch: u64, side: Side, view: Option<u32>, flips: usize, members: usize, events: usize) -> Arc<Self> {
        Arc::new(Self { epoch, tag: NEXT_RECORDER.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |tag| tag.checked_add(1))
                .expect("whole-pass recorder generation exhausted"), side, view, flips, members: (members != 0).then(|| Table::new(members)),
            events: Table::new(events), leases: 0.into(), dropped: 0.into(), memory_high: 0.into() })
    }

    #[allow(deprecated)] // fetch_update is available on the workspace Rust version.
    pub(in crate::gpu) fn writer(self: &Arc<Self>) -> Option<Writer> {
        self.leases.fetch_update(Ordering::AcqRel, Ordering::Acquire,
            |count| (count & SEALED == 0).then(|| count + 1)).ok()?;
        let cursors = CURSORS.with_borrow_mut(|cached| {
            if cached.tag == self.tag { std::mem::take(cached) }
            else { Cursors { tag: self.tag, ..Default::default() } }
        });
        Some(Writer { recorder: Arc::clone(self), cursors, overhead: Overhead::default() })
    }

    pub(in crate::gpu) fn records_members(&self) -> bool { self.members.is_some() }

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
    overhead: Overhead,
}

impl Writer {
    fn event(&mut self, event: Event) { self.recorder.events.append(&mut self.cursors.events, event, 1); }

    /// Mark missing checked identity, timing provenance, or an unrecordable settled execution.
    pub(in crate::gpu) fn drop_evidence(&self) { self.recorder.dropped.fetch_add(1, Ordering::Relaxed); }

    /// Take the old DRAW timer only on an armed identity-control route.
    pub(in crate::gpu) fn old_draw_begin(&self, pass: PassId) -> Option<DrawTimer> {
        if self.recorder.side != Side::Old || !self.recorder.records_members() { return None; }
        if !self.recorder.accepts(pass) {
            self.drop_evidence();
            return None;
        }
        Some(DrawTimer::at(pass, flightrec::now()))
    }

    /// Call only at the actual pass operation. Use BeginClear for a fused load-op clear.
    pub(in crate::gpu) fn pass_setup_begin(&self, pass: PassId, side: Side, phase: SetupPhase) -> Option<SetupTimer> {
        if side != self.recorder.side { return None; }
        if !self.recorder.accepts(pass) {
            self.drop_evidence();
            return None;
        }
        Some(SetupTimer { pass, phase, start: flightrec::now() })
    }

    /// Supply the old DRAW timer only when this setup operation overlaps that DRAW.
    pub(in crate::gpu) fn pass_setup_end(&mut self, timer: SetupTimer, draw: Option<&mut DrawTimer>) {
        let end = flightrec::now();
        if let Some(draw) = draw { draw.exclude_setup(timer, end); }
        if self.recorder.side == Side::Old { self.overhead.pairs += 1; }
        self.event(Event::Setup { pass: timer.pass, phase: timer.phase, ticks: end.checked_sub(timer.start),
            thread: unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } });
    }

    /// Copy only submitted executions. Native windows include kept old executions too.
    pub(in crate::gpu) fn settled_member(
        &mut self, id: MemberId, value: MemberValue, side: Side, old: Option<DrawTiming>,
    ) {
        let Some(table) = &self.recorder.members else { return; };
        if !self.recorder.accepts(id.pass) {
            self.drop_evidence();
            return;
        }
        let (ticks, wait_ticks) = if self.recorder.side == Side::Old {
            old.filter(|timing| timing.pass == id.pass).and_then(|timing| timing.ticks).unwrap_or((0, 1))
        } else {
            (0, 0)
        };
        table.append(&mut self.cursors.members, TimedMember { id, value, ticks, wait_ticks }, side as u8);
    }

    /// Wrap the settled copy-out loop outside the existing scored timers.
    pub(in crate::gpu) fn identity_append<T>(&mut self, append: impl FnOnce(&mut Self) -> T) -> T {
        if !self.recorder.records_members() { return append(self); }
        let start = flightrec::now();
        let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        if self.overhead.identity_pairs == 0 { self.overhead.identity_thread = Some(thread); }
        else if self.overhead.identity_thread != Some(thread) { self.overhead.identity_thread = None; }
        let result = append(self);
        let end = flightrec::now();
        let totals = end.checked_sub(start).and_then(|ticks| self.overhead.identity.unwrap_or(0).checked_add(ticks));
        if totals.is_none() { self.drop_evidence(); }
        self.overhead.identity = totals;
        self.overhead.identity_pairs += 1;
        self.overhead.pairs += 1;
        result
    }

    /// All IA/IA2 capture groups, in flightrec ticks, with the number of timer pairs.
    pub(in crate::gpu) fn capture_overhead(&mut self, ticks: u64, pairs: u64) {
        self.overhead.capture = self.overhead.capture.unwrap_or(0).checked_add(ticks);
        if self.overhead.capture.is_none() || pairs == 0 { self.drop_evidence(); }
        self.overhead.pairs += pairs;
    }

    /// Credit only an owned, submitted part. C2 phases must exclude separately timed setup.
    pub(in crate::gpu) fn owned_part(&mut self, pass: PassId, members: u32, setup: SetupExpected, price: WholePassPrice) {
        if self.recorder.side == Side::Native && self.recorder.accepts(pass) && members > 0 {
            self.event(Event::Owned { pass, members, setup, price });
        } else {
            self.drop_evidence();
        }
    }

    pub(in crate::gpu) fn refused(&mut self, capture_ticks: u64, preflight_ticks: u64) {
        self.event(Event::Refused { capture: capture_ticks, preflight: preflight_ticks });
    }

    pub(in crate::gpu) fn note_memory_high_water(&self, bytes: usize) {
        self.recorder.memory_high.fetch_max(bytes, Ordering::Relaxed);
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        if self.overhead.pairs != 0 { self.event(Event::Overhead(self.overhead)); }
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
    pub(super) drained: bool,
}

impl WindowData {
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

    pub(super) fn identity_cost_row(&self, out: &mut String, label: &str, hz: u64) {
        if !self.recorder.records_members() { return; }
        let (mut hits, mut ticks) = (0, 0);
        let mut threads = BTreeMap::<u32, u64>::new();
        let mut known_threads = true;
        for event in self.events() {
            if let Event::Overhead(overhead) = event {
                let Some(elapsed) = overhead.identity else { continue; };
                hits += overhead.identity_pairs;
                ticks += elapsed;
                if let Some(thread) = overhead.identity_thread { *threads.entry(thread).or_default() += elapsed; }
                else { known_threads = false; }
            }
        }
        if hits == 0 || hz == 0 { return; }
        let pair = self.pair;
        let net = (ticks as f64 - hits as f64 * pair).max(0.0);
        let per_unit = per(net * 1e9 / hz as f64, hits);
        let per_flip = per(net * 1e6 / hz as f64, self.frame.flips as u64);
        let largest = if known_threads {
            format!("{:.3}", threads.values().copied().max().unwrap_or(0) as f64 * 1e6 / hz as f64)
        } else { "unavailable".into() };
        let _ = writeln!(out, "NPASS C3_COST label={label} group=identity_append hits={hits} ticks={ticks} timer_pair_ticks={pair:.3} per_unit_ns={per_unit:.3} us_per_flip={per_flip:.3} largest_thread_us={largest}");
    }

    pub(super) fn thread_bound(&self, members: u64, hz: u64) -> Option<f64> {
        let (mut identity, mut capture, mut pairs) = (None, None, 0u64);
        for event in self.events() {
            if let Event::Overhead(oh) = event {
                if let Some(ticks) = oh.identity { identity = Some(identity.unwrap_or(0u64).checked_add(ticks)?); }
                if let Some(ticks) = oh.capture { capture = Some(capture.unwrap_or(0u64).checked_add(ticks)?); }
                pairs = pairs.checked_add(oh.pairs)?;
            }
        }
        if self.dropped() != 0 || members == 0 || hz == 0 || !self.pair.is_finite() || self.pair <= 0.0 { return None; }
        Some((identity?.checked_add(capture?)? as f64 + self.pair * pairs as f64) * 1e6 / hz as f64 / members as f64)
    }
}

pub(super) fn view_field(view: Option<u32>) -> String { view.map_or_else(|| "unknown".into(), |value| value.to_string()) }

pub(super) fn per(total: f64, count: u64) -> f64 { if count == 0 { 0.0 } else { total / count as f64 } }

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::wholepass_report::{ControlCost, Proof, frame_bound, join_control, old_supplement};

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
        for (phase, ticks) in [(SetupPhase::BeginClear, 7), (SetupPhase::Close, 5)] {
            writer.event(Event::Setup { pass: pass(), phase, ticks: Some(ticks), thread: 1 });
        }
    }

    fn old(indices: &[u32]) -> Arc<Recorder> {
        let recorder = recorder(Side::Old, true);
        let mut writer = recorder.writer().unwrap();
        for &index in indices {
            writer.settled_member(member(index), value(index), Side::Old,
                Some(DrawTiming { pass: pass(), ticks: Some((100, 20)) }));
        }
        setup(&mut writer);
        writer.event(Event::Overhead(Overhead { identity: Some(2), identity_pairs: 1, identity_thread: Some(1), capture: Some(3), pairs: 4 }));
        drop(writer);
        recorder
    }

    fn native(indices: &[u32], owned: u32) -> Arc<Recorder> {
        let recorder = recorder(Side::Native, true);
        let mut writer = recorder.writer().unwrap();
        for &index in indices {
            writer.settled_member(member(index), value(index), Side::Native, None);
        }
        if owned != 0 {
            setup(&mut writer);
            writer.owned_part(pass(), owned, EXPECTED, WholePassPrice {
                ticks: [5, 4, 3, 2, 5, 20, 4], pairs: [1; 7], wait_ticks: 4, wait_pairs: 1,
                waited_parts: 1, thread: 1,
            });
        }
        writer.refused(13, 17);
        writer.note_memory_high_water(4096);
        drop(writer);
        recorder
    }

    fn data(recorder: Arc<Recorder>) -> WindowData {
        let drained = recorder.seal();
        WindowData { recorder, frame: FRAME, pair: 1.0, drained }
    }

    #[test]
    fn wholepass_draw_removes_fused_setup_and_times_both_stage_calls() {
        assert_eq!(size_of::<TimedMember>(), 64);
        let mut draw = DrawTimer::at(pass(), 100);
        draw.exclude_setup(SetupTimer { pass: pass(), phase: SetupPhase::BeginClear, start: 95 }, 115);
        draw.add_wait(120, 128);
        draw.add_wait(135, 146);
        assert_eq!(draw.ticks_at(160), Some((45, 19)));
        let mut setup = Setup::default();
        setup.note(SetupPhase::BeginClear, Some(20));
        setup.note(SetupPhase::Close, Some(6));
        assert!(setup.matches(EXPECTED));
        assert_eq!(setup.net(1.0), [0.0, 0.0, 19.0, 5.0]);
        setup.note(SetupPhase::Clear, Some(3));
        assert!(!setup.matches(EXPECTED));
    }

    #[test]
    fn wholepass_timing_overflow_and_invalid_wait_unpriceable() {
        let mut draw = DrawTimer::at(pass(), 4);
        assert_eq!(draw.ticks_at(4 + u64::from(u32::MAX)), Some((u32::MAX, 0)));
        assert_eq!(draw.ticks_at(5 + u64::from(u32::MAX)), None);
        draw.add_wait(4, 5 + u64::from(u32::MAX));
        assert_eq!(draw.ticks_at(6 + u64::from(u32::MAX)), None);
        draw.add_wait(5, 4);
        assert_eq!(draw.ticks_at(8), None);
        let shared = DrawTiming { pass: pass(), ticks: Some((8, 2)) };
        assert_eq!(shared.submitted_members(3).map(|part| part.ticks).collect::<Vec<_>>(),
            [Some((8, 2)), Some((0, 0)), Some((0, 0))]);

        let old = recorder(Side::Old, true);
        old.writer().unwrap().settled_member(member(0), value(0), Side::Old, None);
        let old = data(old);
        let mut out = String::new();
        old_supplement(&mut out, "IA", &old, HZ);
        assert!(out.contains("old_member_us=unavailable old_sync_wait_us=unavailable unpriceable=1"));
    }

    #[test]
    fn wholepass_member_and_supplement_rows_and_bidirectional_parity() {
        let n = data(native(&[0, 1], 2));
        let ia = data(old(&[1, 0]));
        let ia2 = data(old(&[0, 1]));
        let mut out = String::new();
        ia.member_row(&mut out, "IA");
        old_supplement(&mut out, "IA", &ia, HZ);
        old_supplement(&mut out, "IA2", &ia2, HZ);
        ia.identity_cost_row(&mut out, "IA", HZ);
        assert!(out.contains("NPASS C3_COST label=IA group=identity_append hits=1 ticks=2"));
        let a = join_control(&mut out, "IA", &n, &ia, HZ);
        let a2 = join_control(&mut out, "IA2", &n, &ia2, HZ);
        assert!(a.parity && a2.parity);
        assert_eq!(a.raw, Some((106.0, 20.0)));
        assert_eq!(a.thread_bound, Some(4.5));
        assert!(out.contains("NPASS MEMBER_ID label=IA view=6 flips=128 rows=2 table_bytes="));
        assert!(out.contains("NPASS D1_OLD_TIME_SUPPLEMENT label=IA2 view=6 members=2 draw_ticks=200 wait_ticks=40 setup_ticks=12"));
        assert!(out.contains("vs=IA2 view=6 matched=2 unmatched=0 ambiguous=0 duplicate=0 value_different=0 dropped=0 owned=2"));
    }

    #[test]
    fn wholepass_detects_drops_repeated_ids_different_words_and_old_only_rows() {
        let n = data(native(&[0, 0, 1, 3], 4));
        let old = old(&[0, 2, 2, 5]);
        let mut writer = old.writer().unwrap();
        writer.settled_member(member(1), value(9), Side::Old, None);
        writer.drop_evidence();
        drop(writer);

        let mut out = String::new();
        let control = join_control(&mut out, "IA", &n, &data(old), HZ);
        assert!(!control.parity);
        assert!(out.contains("matched=0 unmatched=4 ambiguous=1 duplicate=1 value_different=1 dropped=1"));
    }

    #[test]
    fn wholepass_cost_bound_uses_max_and_floors_both_corrected_costs() {
        let mut out = String::new();
        let control = ControlCost { members: 2, raw: Some((11.0, 2.0)), parity: true,
            ia_mean: Some(21.0), ia_members_per_flip: 2.0, thread_bound: Some(4.0) };
        assert_eq!(frame_bound(Some(9.0), Some(4.0), Some(11.0), 2.0), Some(0.0));
        assert_eq!(control.render(&mut out, "IA", 6, Some(9.0), Some(11.0), Some((3.0, 0.0))), "PASS");
        assert!(out.contains("bound_frame_us=7.000 bound_thread_us=4.000 bound_us=7.000 old_member_us_corr=4.000 old_sync_wait_us_corr=0.000"));
        let second = ControlCost { thread_bound: Some(12.0), ..control };
        assert_eq!(second.render(&mut out, "IA2", 6, Some(9.0), Some(11.0), Some((0.0, 0.0))), "FAIL");
        assert!(out.contains("bound_us=12.000 old_member_us_corr=0.000 old_sync_wait_us_corr=0.000"));
    }

    #[test]
    fn wholepass_missing_bound_or_missing_raw_are_not_run() {
        let mut out = String::new();
        let control = ControlCost { members: 2, raw: Some((11.0, 3.0)), parity: true,
            ia_mean: Some(21.0), ia_members_per_flip: 2.0, thread_bound: None };
        assert_eq!(control.render(&mut out, "IA", 6, Some(9.0), Some(11.0), Some((1.0, 0.0))), "NOT_RUN");
        assert!(out.contains("bound_frame_us=7.000 bound_thread_us=unavailable bound_us=unavailable"));
        let control = ControlCost { thread_bound: Some(5.0), raw: None, ..control };
        assert_eq!(control.render(&mut out, "IA2", 6, Some(9.0), Some(11.0), Some((1.0, 0.0))), "NOT_RUN");
        assert_eq!(control.render(&mut out, "IA2", 6, None, Some(11.0), Some((1.0, 0.0))), "NOT_RUN");
    }

    #[test]
    fn wholepass_native_cost_keeps_one_row_and_charges_refusals_separately() {
        let mut proof = Proof::default();
        let recorder = native(&[0, 1], 2);
        let mut out = String::from("NPASS C2_PRICE old=1\nNPASS NATIVE_COST old=2\nNPASS C3 old=3\n");
        proof.report(&mut out, "N", Some(6), Some(recorder), FRAME, HZ, 1.0);
        assert_eq!(out.matches("NPASS NATIVE_COST").count(), 1);
        assert!(out.starts_with("NPASS C2_PRICE old=1\nNPASS NATIVE_COST label=N view=6 flips=128 owned_parts=1 owned_members=2 status=OK c2_us_per_member=23.000"));
        assert!(out.contains("setup_passes=1 setup_us=10.000 setup_begin_us=0.000 setup_clear_us=0.000 setup_fused_us=6.000 setup_close_us=4.000"));
        assert!(out.contains("sync_wait_us=3.000 sync_wait_us_per_member=1.500"));
        assert!(out.contains("refused_capture_us=13.000 refused_preflight_us=17.000 working_high_water_bytes=4096"));
        assert!(out.contains("memory_high_water_bytes="));
        assert!(out.contains("NPASS C3 old=3\n"));
    }

    #[test]
    fn wholepass_setup_is_charged_once_when_a_pass_owns_two_parts() {
        let recorder = recorder(Side::Native, false);
        let mut writer = recorder.writer().unwrap();
        setup(&mut writer);
        let mut price = WholePassPrice::default();
        price.pairs[crate::gpu::native_pass::direct::counts::C2Phase::Issue as usize] = 1;
        writer.owned_part(pass(), 1, EXPECTED, price);
        writer.owned_part(pass(), 1, EXPECTED, price);
        drop(writer);
        let mut out = String::new();
        Proof::default().report(&mut out, "N", Some(6), Some(recorder), FRAME, HZ, 1.0);
        assert!(out.contains("owned_parts=2 owned_members=2 status=OK c2_us_per_member=5.000"));
        assert!(out.contains("setup_passes=1 setup_us=10.000"));
    }

    #[test]
    fn wholepass_writers_reuse_blocks_and_report_capacity_loss() {
        let recorder = Recorder::with_caps(2, Side::Old, Some(6), 128, BLOCK, BLOCK);
        for index in 0..=BLOCK as u32 {
            let mut writer = recorder.writer().unwrap();
            writer.settled_member(member(index), value(index), Side::Old,
                Some(DrawTiming { pass: pass(), ticks: Some((8, 2)) }));
        }
        let data = data(recorder);
        assert_eq!(data.members().count(), BLOCK);
        assert_eq!(data.dropped(), 1);
        assert!(data.recorder.writer().is_none());
    }

    #[test]
    fn wholepass_native_zero_members_holds_with_refusal_cost_and_no_identity_table() {
        let mut out = String::new();
        let recorder = recorder(Side::Native, false);
        recorder.writer().unwrap().refused(13, 17);
        Proof::default().report(&mut out, "F", Some(6), Some(recorder), FRAME, HZ, 1.0);
        assert!(out.contains("label=F view=6 flips=128 owned_parts=0 owned_members=0 status=HOLD"));
        assert!(out.contains("refused_capture_us=13.000 refused_preflight_us=17.000"));
        assert!(!out.contains("MEMBER_ID"));
    }

    #[test]
    fn wholepass_off_keeps_bytes_and_armed_sequence_requires_both_controls() {
        let mut proof = Proof::default();
        let mut out = String::from("NPASS FLIP label=A j=1\n");
        proof.report(&mut out, "A", None, None, FRAME, HZ, 1.0);
        assert_eq!(out, "NPASS FLIP label=A j=1\n");
        proof.report(&mut out, "A", Some(6), None, FRAME, HZ, 1.0);
        proof.report(&mut out, "IA", Some(6), Some(old(&[0, 1])), FRAME, HZ, 1.0);
        proof.report(&mut out, "N", Some(6), Some(native(&[0, 1], 2)), FRAME, HZ, 1.0);
        proof.report(&mut out, "IA2", Some(6), Some(old(&[0, 1])), FRAME, HZ, 1.0);
        proof.report(&mut out, "A2", Some(6), None, FRAME, HZ, 1.0);
        assert!(out.contains("NPASS D1_COST label=N view=6 status=PASS ia=PASS ia2=PASS"));

        proof.report(&mut out, "A", Some(6), None, FRAME, HZ, 1.0);
        proof.report(&mut out, "IA", Some(6), Some(old(&[0, 1])), FRAME, HZ, 1.0);
        proof.report(&mut out, "A2", Some(6), None, FRAME, HZ, 1.0);
        assert!(out.contains("NPASS D1_COST label=N view=6 status=NOT_RUN ia=NOT_RUN ia2=NOT_RUN"));
    }
}
