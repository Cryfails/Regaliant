use super::super::{DETAIL_EPOCH, code};
use super::{Incoming, SubmitInfo, U};
use std::cell::UnsafeCell;
use std::sync::{
    OnceLock,
    atomic::{
        AtomicU64, AtomicUsize,
        Ordering::{AcqRel, Acquire, Relaxed, Release},
    },
};

pub(in crate::gpu) const DESCRIPTORS: usize = 2048;
const ENTRIES: usize = 16384;
const DEMANDS: usize = 16384;
const ATTEMPTS: usize = 4096;
const GROUPS: usize = 8192;
const QUEUES: usize = 64;
const WINDOWS: usize = 8;
const ROLES: usize = 12;
const ABSENT: usize = usize::MAX;
const FULL: usize = 0;
const CONFLICT: usize = 1;
const MISSING: usize = 2;
const DUPLICATE: usize = 3;
const OVERSIZE: usize = 4;
const RANGE: usize = 5;
const INCOMPLETE: usize = 6;
const DEMAND_LIMIT: usize = 7;
const GROUP_LIMIT: usize = 8;

fn boxed<T>(n: usize, init: impl Fn() -> T) -> Box<[T]> {
    (0..n).map(|_| init()).collect()
}

// Each bit owns its cell. A failed compare exchange moves on immediately.
// Writers never spin on busy slots. A release publishes the cell for reuse.
struct Pool<T> {
    cells: Box<[UnsafeCell<T>]>,
    bits: Box<[AtomicU64]>,
    next: AtomicUsize,
}

unsafe impl<T: Send + Sync> Sync for Pool<T> {}

impl<T> Pool<T> {
    fn new(n: usize, init: impl Fn() -> T) -> Self {
        Self {
            cells: boxed(n, || UnsafeCell::new(init())),
            bits: boxed(n / 64, || AtomicU64::new(0)),
            next: AtomicUsize::new(0),
        }
    }

    fn claim(&self, limit: usize) -> Result<usize, usize> {
        let words = limit.min(self.cells.len()) / 64;
        if words == 0 {
            return Err(FULL);
        }
        let first = self.next.fetch_add(1, Relaxed) % words;
        let mut reason = FULL;
        for i in 0..words {
            let word = (first + i) % words;
            let used = self.bits[word].load(Relaxed);
            let bit = (!used).trailing_zeros();
            if bit == 64 {
                continue;
            }
            if self.bits[word]
                .compare_exchange(used, used | (1 << bit), Acquire, Relaxed)
                .is_ok()
            {
                return Ok(64 * word + bit as usize);
            }
            reason = CONFLICT;
        }
        Err(reason)
    }

    fn release(&self, i: usize) {
        self.bits[i / 64].fetch_and(!(1u64 << (i % 64)), Release);
    }

    // Only the claim owner writes. Cells containing atomics are never replaced.
    unsafe fn put(&self, i: usize, value: T) {
        unsafe { *self.cells[i].get() = value };
    }
    unsafe fn at(&self, i: usize) -> &T {
        unsafe { &*self.cells[i].get() }
    }
}

#[derive(Default)]
struct Gauge {
    live: AtomicU64,
    high: AtomicU64,
}

impl Gauge {
    fn add(&self, n: u64) -> u64 {
        let v = self.live.fetch_add(n, Relaxed) + n;
        self.high.fetch_max(v, Relaxed);
        v
    }
    fn sub(&self, n: u64) {
        self.live.fetch_sub(n, Relaxed);
    }
}

struct Counts {
    key: AtomicU64,
    gauges: [Gauge; 2],
}
impl Counts {
    fn new() -> Self {
        Self {
            key: AtomicU64::new(U),
            gauges: Default::default(),
        }
    }
}

// Bin 0 is the reset-to-b0 interval; bins 1..8 are scored, 9 is guard.
// Bin 10 holds post-guard work and 11 an unknown sequence.
struct QueueWindow {
    peaks: [AtomicU64; 2],
    events: [AtomicU64; 10],
    roles: [[AtomicU64; 10]; ROLES],
    stop_live: [AtomicU64; 2],
}
impl QueueWindow {
    fn new() -> Self {
        Self {
            peaks: Default::default(),
            events: Default::default(),
            roles: Default::default(),
            stop_live: Default::default(),
        }
    }
}
struct Window {
    epoch: AtomicU64,
    seq: AtomicU64,
    queues: Box<[QueueWindow]>,
    capacity: [AtomicU64; 2],
    measured: [AtomicU64; 2],
    losses: [AtomicU64; 9],
}
impl Window {
    fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
            seq: AtomicU64::new(U),
            queues: boxed(QUEUES + 1, QueueWindow::new),
            capacity: Default::default(),
            measured: Default::default(),
            losses: Default::default(),
        }
    }
}

struct Demand {
    refs: AtomicUsize,
    q: usize,
    count: u64,
    epoch: u32,
    sub: u64,
    detail: usize,
}

#[derive(Clone, Copy)]
struct Descriptor {
    first: usize,
    count: usize,
}
struct Entry {
    v: Incoming,
    next: usize,
}

#[derive(Clone, Copy)]
struct Group {
    next: usize,
    demand: usize,
    window: usize,
    queue: usize,
    role: usize,
    members: u64,
}

struct Attempt {
    id: AtomicU64,
    sent: AtomicU64,
    head: AtomicUsize,
}

struct Store {
    demands: Pool<Demand>,
    descriptors: Pool<Descriptor>,
    entries: Pool<Entry>,
    attempts: Pool<Attempt>,
    groups: Pool<Group>,
    queues: Box<[Counts]>,
    windows: Box<[Window]>,
    used: [AtomicUsize; 2],
    limit: [AtomicUsize; 2],
    dropped: AtomicU64,
}

static STORE: OnceLock<Store> = OnceLock::new();

pub(in crate::gpu) fn init_submissions() {
    STORE.get_or_init(|| Store {
        demands: Pool::new(DEMANDS, || Demand {
            refs: AtomicUsize::new(0),
            q: 0,
            count: 0,
            epoch: 0,
            sub: 0,
            detail: ABSENT,
        }),
        descriptors: Pool::new(DESCRIPTORS, || Descriptor {
            first: ABSENT,
            count: 0,
        }),
        entries: Pool::new(ENTRIES, || Entry {
            v: Incoming::EMPTY,
            next: ABSENT,
        }),
        attempts: Pool::new(ATTEMPTS, || Attempt {
            id: AtomicU64::new(0),
            sent: AtomicU64::new(0),
            head: AtomicUsize::new(ABSENT),
        }),
        groups: Pool::new(GROUPS, || Group {
            next: ABSENT,
            demand: ABSENT,
            window: 0,
            queue: 0,
            role: 0,
            members: 0,
        }),
        queues: boxed(QUEUES + 1, Counts::new),
        windows: boxed(WINDOWS, Window::new),
        used: Default::default(),
        limit: [AtomicUsize::new(DESCRIPTORS), AtomicUsize::new(ENTRIES)],
        dropped: AtomicU64::new(0),
    });
}

fn window(s: &Store, epoch: u32) -> Option<&Window> {
    if epoch == 0 {
        return None;
    }
    let w = &s.windows[epoch as usize % WINDOWS];
    (w.epoch.load(Acquire) == u64::from(epoch)).then_some(w)
}

fn loss(s: &Store, reason: usize) {
    s.dropped.fetch_add(1, Relaxed);
    if let Some(w) = window(s, DETAIL_EPOCH.load(Relaxed)) {
        w.losses[reason].fetch_add(1, Relaxed);
    }
}

fn qidx(s: &Store, key: u64) -> Option<usize> {
    for (i, q) in s.queues[..QUEUES].iter().enumerate() {
        match q.key.load(Acquire) {
            v if v == key => return Some(i),
            U => match q.key.compare_exchange(U, key, AcqRel, Acquire) {
                Ok(_) => return Some(i),
                Err(v) if v == key => return Some(i),
                _ => {}
            },
            _ => {}
        }
    }
    loss(s, DEMAND_LIMIT);
    None
}

pub(in crate::gpu) fn provision(epoch: u32, reset_sequence: Option<u64>) -> bool {
    let Some(s) = STORE.get() else { return false; };
    if epoch == 0 {
        return false;
    }
    let w = &s.windows[epoch as usize % WINDOWS];
    // Old windows remain immutable in identity so delayed actors can settle safely.
    if w.epoch.load(Acquire) != 0 {
        loss(s, GROUP_LIMIT);
        return false;
    }
    for (k, (maximum, size)) in [
        (DESCRIPTORS, std::mem::size_of::<Descriptor>()),
        (ENTRIES, std::mem::size_of::<Entry>()),
    ]
    .into_iter()
    .enumerate()
    {
        let measured = s.queues[QUEUES].gauges[k].high.load(Relaxed);
        // Entries per group of pages containing whole entries and bitmap words.
        let page = (4096usize / (1usize << size.trailing_zeros().min(12))).max(64);
        let n = ((measured.max(1) as usize).div_ceil(page) * page).min(maximum);
        w.capacity[k].store(n as u64, Relaxed);
        w.measured[k].store(measured, Relaxed);
        s.limit[k].store(n, Release);
    }
    for (slot, counts) in w.queues.iter().zip(s.queues.iter()) {
        for k in 0..2 {
            slot.peaks[k].store(counts.gauges[k].live.load(Relaxed), Relaxed);
        }
    }
    w.seq.store(reset_sequence.unwrap_or(U), Relaxed);
    w.epoch.store(epoch.into(), Release);
    true
}

pub(in crate::gpu) fn submission_footprint() -> [u64; 3] {
    let Some(s) = STORE.get() else { return [0; 3] };
    let bytes = DESCRIPTORS * std::mem::size_of::<Descriptor>()
        + ENTRIES * std::mem::size_of::<Entry>()
        + DEMANDS * std::mem::size_of::<Demand>()
        + ATTEMPTS * std::mem::size_of::<Attempt>()
        + GROUPS * std::mem::size_of::<Group>()
        + (DEMANDS + ENTRIES + DESCRIPTORS + ATTEMPTS + GROUPS) / 8
        + (QUEUES + 1) * std::mem::size_of::<Counts>()
        + WINDOWS
            * (std::mem::size_of::<Window>() + (QUEUES + 1) * std::mem::size_of::<QueueWindow>())
        + std::mem::size_of::<Store>();
    [
        s.limit[0].load(Acquire) as u64,
        bytes as u64,
        s.dropped.load(Relaxed),
    ]
}

pub(in crate::gpu) struct SubmissionLease(usize);

impl Clone for SubmissionLease {
    fn clone(&self) -> Self {
        Self::pin(self.0)
    }
}
impl Drop for SubmissionLease {
    fn drop(&mut self) {
        let s = STORE.get().unwrap();
        let d = unsafe { s.demands.at(self.0) };
        if d.refs.fetch_sub(1, AcqRel) != 1 {
            return;
        }
        if d.detail != ABSENT {
            let descriptor = unsafe { s.descriptors.at(d.detail) };
            release_entries(s, descriptor.first);
            s.descriptors.release(d.detail);
            s.used[0].fetch_sub(1, Release);
            s.used[1].fetch_sub(d.count as usize, Release);
        }
        for q in [d.q, QUEUES] {
            s.queues[q].gauges[0].sub(1);
            s.queues[q].gauges[1].sub(d.count);
        }
        s.demands.release(self.0);
    }
}

fn release_entries(s: &Store, mut i: usize) {
    while i != ABSENT {
        let next = unsafe { s.entries.at(i).next };
        s.entries.release(i);
        i = next;
    }
}

fn admit(
    s: &Store,
    queue: u32,
    sub: u64,
    sequence: u64,
    info: Option<SubmitInfo<'_>>,
    count: usize,
) -> Result<usize, usize> {
    let info = info.ok_or(MISSING)?;
    // The producer explicitly caps the metadata prefix. Rejected ordinals never consume slab entries.
    if count > super::INPUT_LIMIT || info.truncated {
        return Err(OVERSIZE);
    }
    let mut mask = 0u64;
    for e in info.entries.iter().filter(|e| e.accepted != U) {
        if e.accepted >= count as u64 {
            return Err(RANGE);
        }
        let bit = 1u64 << e.accepted;
        if mask & bit != 0 {
            return Err(DUPLICATE);
        }
        mask |= bit;
    }
    if mask.count_ones() as usize != count {
        return Err(INCOMPLETE);
    }
    let reserve = |k: usize, n: usize| -> Result<(), usize> {
        let old = s.used[k].fetch_add(n, AcqRel);
        if old + n <= s.limit[k].load(Acquire) {
            return Ok(());
        }
        s.used[k].fetch_sub(n, Release);
        Err(FULL)
    };
    reserve(0, 1)?;
    if let Err(reason) = reserve(1, count) {
        s.used[0].fetch_sub(1, Release);
        return Err(reason);
    }
    let descriptor = match s.descriptors.claim(DESCRIPTORS) {
        Ok(d) => d,
        Err(reason) => {
            s.used[0].fetch_sub(1, Release);
            s.used[1].fetch_sub(count, Release);
            return Err(reason);
        }
    };
    let mut first = ABSENT;
    let mut seen = 0usize;
    let result = (|| {
        for (original, e) in info
            .entries
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, e)| e.accepted != U)
        {
            if e.accepted >= count as u64 {
                return Err(RANGE);
            }
            if seen >= count || e.accepted > (count - 1 - seen) as u64 {
                return Err(DUPLICATE);
            }
            if e.accepted != (count - 1 - seen) as u64 {
                return Err(INCOMPLETE);
            }
            let bytes = u64::from(e.dw) * 4;
            if e.base == 0 || bytes == 0 || e.base & 3 != 0 || e.base.checked_add(bytes).is_none() {
                return Err(RANGE);
            }
            let i = s.entries.claim(ENTRIES)?;
            unsafe {
                s.entries.put(
                    i,
                    Entry {
                        v: Incoming {
                            queue: queue.into(),
                            submission: sub,
                            original_ordinal: original as u64,
                            accepted_ordinal: e.accepted,
                            base: e.base,
                            bytes,
                            graphics_sequence: sequence,
                            seal: e.seal,
                        },
                        next: first,
                    },
                )
            };
            first = i;
            seen += 1;
        }
        if seen != count {
            return Err(INCOMPLETE);
        }
        Ok(())
    })();
    if let Err(reason) = result {
        release_entries(s, first);
        s.descriptors.release(descriptor);
        s.used[0].fetch_sub(1, Release);
        s.used[1].fetch_sub(count, Release);
        return Err(reason);
    }
    unsafe { s.descriptors.put(descriptor, Descriptor { first, count }) };
    Ok(descriptor)
}

impl SubmissionLease {
    fn pin(id: usize) -> Self {
        let d = unsafe { STORE.get().unwrap().demands.at(id) };
        d.refs.fetch_add(1, Relaxed);
        Self(id)
    }

    pub(in crate::gpu) fn capture(
        queue: u32,
        sub: u64,
        sequence: u64,
        info: Option<SubmitInfo<'_>>,
        count: usize,
    ) -> Option<Self> {
        let s = STORE.get()?;
        let q = qidx(s, u64::from(queue))?;
        let epoch = DETAIL_EPOCH.load(Relaxed);
        let w = window(s, epoch);
        if let Some(w) = w {
            w.queues[q].events[if count == 0 { 1 } else { 0 }].fetch_add(1, Relaxed);
            if let Some(info) = info {
                let rejected = info.rejected;
                w.queues[q].events[2].fetch_add(rejected, Relaxed);
            }
        }
        let slot = match s.demands.claim(DEMANDS) {
            Ok(i) => i,
            Err(_) => {
                loss(s, DEMAND_LIMIT);
                return None;
            }
        };
        for qi in [q, QUEUES] {
            for (k, n) in [1, count as u64].into_iter().enumerate() {
                let v = s.queues[qi].gauges[k].add(n);
                if let Some(w) = w {
                    w.queues[qi].peaks[k].fetch_max(v, Relaxed);
                }
            }
        }
        let detail = if count == 0 {
            ABSENT
        } else {
            admit(s, queue, sub, sequence, info, count).unwrap_or_else(|reason| {
                loss(s, reason);
                ABSENT
            })
        };
        unsafe {
            s.demands.put(
                slot,
                Demand {
                    refs: AtomicUsize::new(1),
                    q,
                    count: count as u64,
                    epoch,
                    sub,
                    detail,
                },
            )
        };
        Some(Self(slot))
    }

    pub(in crate::gpu) fn incoming(&self, ordinal: usize, base: u64, dw: u32) -> Option<Incoming> {
        let s = STORE.get()?;
        let d = unsafe { s.demands.at(self.0) };
        if d.detail == ABSENT {
            return None;
        }
        let descriptor = unsafe { s.descriptors.at(d.detail) };
        if ordinal >= descriptor.count {
            return None;
        }
        let mut i = descriptor.first;
        for _ in 0..ordinal {
            i = unsafe { s.entries.at(i).next };
        }
        let v = unsafe { s.entries.at(i).v };
        (v.accepted_ordinal == ordinal as u64 && v.base == base && v.bytes == u64::from(dw) * 4)
            .then_some(v)
    }

    pub(super) fn identity(&self) -> (usize, u32, u64) {
        let d = unsafe { STORE.get().unwrap().demands.at(self.0) };
        (self.0, d.epoch, d.sub)
    }

    pub(super) fn from_owned_origin(id: usize) -> Option<Self> {
        (id != ABSENT).then(|| Self::pin(id))
    }

    pub(in crate::gpu) fn event(&self, field: usize) {
        let s = STORE.get().unwrap();
        let d = unsafe { s.demands.at(self.0) };
        if let Some(w) = window(s, DETAIL_EPOCH.load(Relaxed)) {
            w.queues[d.q].events[field].fetch_add(1, Relaxed);
        }
    }
}

pub(in crate::gpu) fn packet_event(queue: u32, field: usize) {
    let Some(s) = STORE.get() else { return };
    if let Some(w) = window(s, DETAIL_EPOCH.load(Relaxed)) {
        if let Some(q) = qidx(s, u64::from(queue)) {
            w.queues[q].events[field].fetch_add(1, Relaxed);
        }
    }
}

pub(in crate::gpu) fn bounded_submit_event(queue: u32, n: u64) {
    let Some(s) = STORE.get() else { return };
    if let Some(w) = window(s, DETAIL_EPOCH.load(Relaxed)) {
        if let Some(q) = qidx(s, u64::from(queue)) {
            w.queues[q].events[2].fetch_add(n, Relaxed);
        }
    }
}

pub(in crate::gpu) const NO_DEMAND: usize = ABSENT;

#[derive(Clone, Copy)]
pub(in crate::gpu) struct AttemptToken(usize);

impl AttemptToken {
    pub(in crate::gpu) fn claim(attempt: u64) -> Option<Self> {
        let s = STORE.get()?;
        let slot = s
            .attempts
            .claim(ATTEMPTS)
            .map_err(|_| loss(s, GROUP_LIMIT))
            .ok()?;
        let a = unsafe { s.attempts.at(slot) };
        a.head.store(ABSENT, Relaxed);
        a.id.store(attempt, Release);
        Some(Self(slot))
    }

    pub(in crate::gpu) fn member(self, demand: usize, queue: u64, sequence: u64, epoch: u32) {
        let s = STORE.get().unwrap();
        let window = window(s, epoch);
        if window.is_none() && (epoch != 0 || demand == ABSENT) { return; }
        let q = if demand != ABSENT {
            unsafe { s.demands.at(demand).q }
        } else {
            let Some(q) = qidx(s, queue) else { return };
            q
        };
        // Before reset this group holds only the demand lease through settlement.
        let role = window.map_or(11, |w| {
            let start = w.seq.load(Relaxed);
            let role = if sequence == U || start == U { 11 } else { sequence.saturating_sub(start).min(10) as usize };
            w.queues[q].roles[role][0].fetch_add(1, Relaxed);
            role
        });
        let a = unsafe { s.attempts.at(self.0) };
        let head = a.head.load(Relaxed);
        let mut i = head;
        while i != ABSENT {
            let g = unsafe { &mut *s.groups.cells[i].get() };
            if g.demand == demand && g.window == epoch as usize && g.queue == q && g.role == role {
                g.members += 1;
                return;
            }
            i = g.next;
        }
        let Ok(i) = s.groups.claim(GROUPS) else {
            loss(s, GROUP_LIMIT);
            return;
        };
        if demand != ABSENT {
            std::mem::forget(SubmissionLease::pin(demand));
        }
        unsafe {
            s.groups.put(
                i,
                Group {
                    next: head,
                    demand,
                    window: epoch as usize,
                    queue: q,
                    role,
                    members: 1,
                },
            )
        };
        a.head.store(i, Release);
        if let Some(w) = window {
            w.queues[q].roles[role][1].fetch_add(1, Relaxed);
        }
    }

    pub(in crate::gpu) fn submitted(self, attempt: u64) {
        let a = unsafe { STORE.get().unwrap().attempts.at(self.0) };
        a.sent.fetch_max(attempt, Release);
    }

    pub(in crate::gpu) fn finish(self, attempt: u64, disposition: u64) {
        let field = match disposition {
            code::disposition::DISCARDED => 2,
            code::disposition::COMPLETE => 3,
            code::disposition::FAILED => 4,
            // This internal sentinel marks a device loss before the attempt's turn.
            U => 5,
            _ => return,
        };
        let s = STORE.get().unwrap();
        let a = unsafe { s.attempts.at(self.0) };
        if a.id.compare_exchange(attempt, 0, AcqRel, Acquire).is_err() {
            return;
        }
        let submitted = a.sent.load(Acquire) == attempt;
        let mut i = a.head.swap(ABSENT, Acquire);
        while i != ABSENT {
            let g = unsafe { *s.groups.at(i) };
            if let Some(w) = window(s, g.window as u32) {
                w.queues[g.queue].roles[g.role][field].fetch_add(g.members, Relaxed);
                let role = &w.queues[g.queue].roles[g.role];
                role[6].fetch_add(1, Relaxed);
                if submitted {
                    role[7].fetch_add(g.members, Relaxed);
                    role[8].fetch_add(1, Relaxed);
                }
            }
            if g.demand != ABSENT {
                drop(SubmissionLease(g.demand));
            }
            s.groups.release(i);
            i = g.next;
        }
        s.attempts.release(self.0);
    }
}

pub(in crate::gpu) fn capacity_rows(epoch: u32) -> Vec<[u64; 8]> {
    let Some(s) = STORE.get() else {
        return Vec::new();
    };
    let Some(w) = window(s, epoch) else {
        return Vec::new();
    };
    let mut rows = Vec::new();
    for (k, limit) in [DESCRIPTORS, ENTRIES].into_iter().enumerate() {
        let q = &w.queues[QUEUES];
        rows.push([
            0,
            k as u64,
            w.measured[k].load(Relaxed),
            w.capacity[k].load(Relaxed),
            limit as u64,
            q.peaks[k].load(Relaxed),
            4096,
            0,
        ]);
    }
    rows.push([
        3,
        DEMANDS as u64,
        ATTEMPTS as u64,
        GROUPS as u64,
        QUEUES as u64,
        WINDOWS as u64,
        submission_footprint()[1],
        0,
    ]);
    for (i, drop) in w.losses.iter().enumerate() {
        rows.push([1, i as u64, drop.load(Relaxed), 0, 0, 0, 0, 0]);
    }
    for (i, q) in s.queues[..QUEUES].iter().enumerate() {
        let key = q.key.load(Acquire);
        if key != U {
            for k in 0..2 {
                rows.push([
                    2,
                    key,
                    k as u64,
                    w.queues[i].peaks[k].load(Relaxed),
                    0,
                    0,
                    0,
                    0,
                ]);
            }
        }
    }
    rows
}

pub(in crate::gpu) fn snapshot_stop(epoch: u32) {
    let Some(s) = STORE.get() else { return };
    let Some(w) = window(s, epoch) else { return };
    for (q, counts) in w.queues.iter().zip(s.queues.iter()) {
        for k in 0..2 {
            q.stop_live[k].store(counts.gauges[k].live.load(Acquire), Relaxed);
        }
        for r in &q.roles {
            let begun = r[1].load(Acquire);
            let closed = r[6].load(Acquire);
            r[9].store(begun.saturating_sub(closed), Relaxed);
        }
    }
}

pub(in crate::gpu) fn queue_rows(epoch: u32) -> Vec<[u64; 8]> {
    let Some(s) = STORE.get() else {
        return Vec::new();
    };
    let Some(w) = window(s, epoch) else {
        return Vec::new();
    };
    let mut rows = Vec::new();
    for (i, q) in s.queues[..QUEUES].iter().enumerate() {
        let queue = q.key.load(Acquire);
        if queue == U {
            continue;
        }
        let e = &w.queues[i].events;
        rows.push([
            0,
            queue,
            e[0].load(Relaxed),
            e[1].load(Relaxed),
            e[2].load(Relaxed),
            e[3].load(Relaxed),
            e[4].load(Relaxed),
            e[5].load(Relaxed),
        ]);
        rows.push([
            1,
            queue,
            e[6].load(Relaxed),
            e[7].load(Relaxed),
            e[8].load(Relaxed),
            e[9].load(Relaxed),
            w.queues[i].stop_live[0].load(Relaxed),
            w.queues[i].stop_live[1].load(Relaxed),
        ]);
        for (role, a) in w.queues[i].roles.iter().enumerate() {
            rows.push([
                2,
                queue,
                role as u64,
                a[0].load(Relaxed),
                a[1].load(Relaxed),
                a[2].load(Relaxed),
                a[3].load(Relaxed),
                a[4].load(Relaxed),
            ]);
            rows.push([
                3,
                queue,
                role as u64,
                a[5].load(Relaxed),
                a[6].load(Relaxed),
                a[7].load(Relaxed),
                a[8].load(Relaxed),
                a[9].load(Relaxed),
            ]);
        }
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_observe::lower::SubmitEntry;

    #[test]
    fn admission_failure_and_former_home_collision_preserve_demand_through_settlement() {
        init_submissions();
        let s = STORE.get().unwrap();
        let queue = 0x1234_0001;
        let q = qidx(s, queue.into()).unwrap();
        let entry = [SubmitEntry::prepare(0x1000, 32, 0)];
        let info = SubmitInfo {
            api: 1,
            entries: &entry,
            rejected: 0,
            truncated: false,
        };
        let one = SubmissionLease::capture(queue, 1, 64, Some(info), 1).unwrap();
        let two = SubmissionLease::capture(queue, 513, 65, Some(info), 1).unwrap();
        let missing = SubmissionLease::capture(queue, 514, 65, None, 17).unwrap();
        assert_eq!(one.incoming(0, 0x1000, 32).unwrap().submission, 1);
        assert_eq!(two.incoming(0, 0x1000, 32).unwrap().submission, 513);
        assert!(missing.incoming(0, 0x1000, 32).is_none());
        let hold = missing.clone();
        assert_eq!(s.queues[q].gauges[0].live.load(Relaxed), 3);
        assert_eq!(s.queues[q].gauges[1].high.load(Relaxed), 19);
        drop(missing);
        drop(two);
        assert_eq!(s.queues[q].gauges[0].live.load(Relaxed), 2);
        let epoch = 0x6001;
        assert!(provision(epoch, Some(60)));
        let id = 0x6666;
        let token = AttemptToken::claim(id).unwrap();
        token.member(hold.0, queue.into(), 61, epoch);
        token.member(one.0, queue.into(), 61, epoch);
        drop(hold);
        drop(one);
        assert_eq!(s.queues[q].gauges[0].live.load(Relaxed), 2);
        snapshot_stop(epoch);
        token.submitted(id);
        token.finish(id, code::disposition::COMPLETE);
        token.finish(id, code::disposition::FAILED);
        let w = window(s, epoch).unwrap();
        let bin = &w.queues[q].roles[1];
        assert_eq!(
            (
                bin[0].load(Relaxed),
                bin[3].load(Relaxed),
                bin[4].load(Relaxed)
            ),
            (2, 2, 0)
        );
        assert_eq!(
            (
                bin[1].load(Relaxed),
                bin[6].load(Relaxed),
                bin[9].load(Relaxed)
            ),
            (2, 2, 2)
        );
        assert_eq!(s.queues[q].gauges[0].live.load(Relaxed), 0);
    }

    #[test]
    fn exhausted_pool_releases_for_reuse_without_a_home_slot() {
        let pool = Pool::new(64, || 0u64);
        let claims: Vec<_> = (0..64).map(|_| pool.claim(64).unwrap()).collect();
        assert_eq!(pool.claim(64), Err(FULL));
        pool.release(claims[27]);
        assert_eq!(pool.claim(64), Ok(claims[27]));
    }
}
