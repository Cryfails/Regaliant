//! Bounded admission and publication for the executor's existing pipeline workers.

use super::{PreOut, Prog};
use crate::native_rt::prep::{self, Seed, Variant};
use ash::vk;
use parking_lot::{Condvar, Mutex};
use rdna::translate::Spec;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::Hash;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Priority {
    Pending(u64),
    // A draw or dispatch requested this variant and can use a fallback meanwhile.
    Requested,
    Predicted(Option<Instant>),
    Recorded,
    Optional,
}

impl Priority {
    pub(super) fn predicted(need: Instant, remaining: Duration) -> Self {
        Self::Predicted(need.checked_sub(remaining))
    }

    fn background(self) -> bool {
        !matches!(self, Self::Pending(_))
    }

    fn prediction(self) -> bool {
        matches!(self, Self::Predicted(_) | Self::Recorded | Self::Optional)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Limits {
    pub(super) workers: usize,
    pub(super) speculative: usize,
    jobs: usize,
    bytes: usize,
    results: usize,
    reserved_results: usize,
}

impl Limits {
    pub(super) fn new(requested_workers: usize, requested_speculative: usize) -> Self {
        let workers = requested_workers.clamp(1, 6);
        Self {
            workers,
            speculative: requested_speculative.min(4).min(workers - 1),
            jobs: 128,
            bytes: 64 << 20,
            results: 96,
            reserved_results: 8,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Trace {
    pub(super) admitted: Instant,
    pub(super) claimed: Option<Instant>,
    pub(super) ready: Option<Instant>,
    pub(super) by: u8,
}

struct Scheduled<J> {
    job: J,
    bytes: usize,
    order: u64,
    priority: Priority,
    expires: Option<Instant>,
    trace: Trace,
}

impl<J> Scheduled<J> {
    fn rank(&self) -> (Priority, u64) {
        (self.priority, self.order)
    }

    fn stale(&self, now: Instant) -> bool {
        self.expires.is_some_and(|until| now >= until)
    }
}

struct Running {
    bytes: usize,
    retained: bool,
    speculative: bool,
    expires: Option<Instant>,
    cancelled: bool,
    trace: Trace,
}

struct Ready<T> {
    value: T,
    bytes: usize,
    expires: Option<Instant>,
    cancelled: bool,
    trace: Trace,
}

struct State<K, J, T> {
    queued: HashMap<K, Scheduled<J>>,
    running: HashMap<K, Running>,
    ready: HashMap<K, Ready<T>>,
    // Only recipe references wait here. Decode and Vulkan allocation happen
    // after a worker reserves space. No scanning this list on every submission.
    recorded: [BTreeMap<(Priority, u64), (K, Scheduled<J>)>; 2],
    positions: HashMap<K, (Priority, u64)>,
    retained: HashMap<K, Ready<T>>,
    retained_bytes: [usize; 2],
    retained_count: [usize; 2],
    retained_dirty: bool,
    bytes: usize,
    speculative: usize,
    order: u64,
    closed: bool,
}

pub(super) struct Queue<K, J, T> {
    limits: Limits,
    recorded_links: SharedBudget,
    state: Mutex<State<K, J, T>>,
    work: Condvar,
    changed: Condvar,
}

pub(super) struct Claim<K, J> {
    pub(super) key: K,
    pub(super) job: J,
    priority: Priority,
    retained: bool,
    pub(super) trace: Trace,
}

pub(super) enum Take<T> {
    Ready(T, Trace),
    Queued(Trace),
    Miss,
}

// Separate from the short-lived speculation budget. Charge decoded code at
// Job::charge rates and bound the number of unused driver handles separately.
const RETAINED_BYTES: usize = 256 << 20;
const RETAINED_RESULTS: usize = 2048;
// Compute has no graphics link charge. Keep separate heads and reservations
// so either kind can progress when the other fills its warm cache. Charge
// running claims too. Live jobs still share the original, reserved slots.
const GRAPHICS: usize = 0;
const COMPUTE: usize = 1;
const BYTE_LIMITS: [usize; 2] = [RETAINED_BYTES, 320 << 20];

pub(super) trait QueueKey: Clone + Eq + Hash {
    fn pool(&self) -> usize;
}

impl<K: QueueKey, J, T> State<K, J, T> {
    fn release(&mut self, key: &K, bytes: usize) {
        self.retained_bytes[key.pool()] -= bytes;
        self.retained_count[key.pool()] -= 1;
    }
}

impl<K: QueueKey, J, T> Queue<K, J, T> {
    pub(super) fn new(limits: Limits) -> Self {
        Self {
            limits,
            recorded_links: SharedBudget::with_limit(RETAINED_RESULTS),
            state: Mutex::new(State {
                queued: HashMap::new(),
                running: HashMap::new(),
                ready: HashMap::new(),
                recorded: Default::default(),
                positions: HashMap::new(),
                retained: HashMap::new(),
                retained_bytes: [0; 2],
                retained_count: [0; 2],
                retained_dirty: false,
                bytes: 0,
                speculative: 0,
                order: 0,
                closed: false,
            }),
            work: Condvar::new(),
            changed: Condvar::new(),
        }
    }

    /// Promotions coordinate with claims under the same lock. A live command can keep a
    /// completed prediction whose expiry has not yet passed.
    pub(super) fn promote(
        &self,
        key: &K,
        priority: Priority,
        expires: Option<Instant>,
        now: Instant,
    ) -> bool {
        let mut s = self.state.lock();
        let found = Self::promote_locked(&mut s, key, priority, expires, now);
        if found && (s.positions.contains_key(key) || s.queued.contains_key(key)) {
            self.work.notify_all();
        }
        found
    }

    fn promote_locked(
        s: &mut State<K, J, T>,
        key: &K,
        priority: Priority,
        expires: Option<Instant>,
        now: Instant,
    ) -> bool {
        if let Some(rank) = s.positions.get_mut(key) {
            if priority < rank.0 {
                let records = &mut s.recorded[key.pool()];
                let (key, mut entry) = records.remove(rank).unwrap();
                entry.priority = priority;
                // Only used if the claim must borrow a live slot.
                entry.expires = expires;
                *rank = entry.rank();
                records.insert(*rank, (key, entry));
            }
            return true;
        }
        if s.retained.contains_key(key) {
            return true;
        }
        if let Some(entry) = s.queued.get_mut(key) {
            if priority < entry.priority
                || entry.stale(now) && expires.is_none_or(|until| now < until)
            {
                entry.priority = priority;
                entry.expires = expires;
            }
            return true;
        }
        if let Some(entry) = s.running.get_mut(key) {
            if !entry.retained && !priority.background() && !entry.cancelled {
                entry.expires = expires;
            }
            return true;
        }
        if let Some(entry) = s.ready.get_mut(key) {
            if !priority.background()
                && !entry.cancelled
                && entry.expires.is_none_or(|until| now < until)
            {
                entry.expires = expires;
            }
            return true;
        }
        false
    }

    /// Offer a job without waiting. The speculative entry with the worst priority is displaced
    /// first, and expired predictions are dropped before a live one. Driver work has no access
    /// to this lock. Payloads removed here are dropped after releasing it.
    pub(super) fn offer(
        &self,
        key: K,
        job: J,
        bytes: usize,
        priority: Priority,
        expires: Option<Instant>,
        now: Instant,
        by: u8,
    ) -> bool {
        let mut discarded = Vec::new();
        let mut s = self.state.lock();
        if s.closed
            || bytes > self.limits.bytes
            || expires.is_some_and(|until| now >= until)
            || (priority.background() && self.limits.speculative == 0)
        {
            return false;
        }
        if Self::promote_locked(&mut s, &key, priority, expires, now) {
            self.work.notify_all();
            return false;
        }
        Self::prune_queued(&mut s, now, &mut discarded);
        let live_jobs = s.queued.len() + s.running.values().filter(|e| !e.retained).count();
        if live_jobs >= self.limits.jobs
            || bytes > self.limits.bytes - s.bytes
        {
            let meets_limit = |count, released| {
                live_jobs - count < self.limits.jobs
                    && bytes <= self.limits.bytes - (s.bytes - released)
            };
            let mut victims: Vec<_> = s
                .queued
                .iter()
                .filter(|(_, e)| e.priority.background() && priority < e.priority)
                .map(|(key, e)| (e.rank(), e.bytes, key.clone()))
                .collect();
            victims.sort_unstable_by_key(|(rank, _, _)| std::cmp::Reverse(*rank));
            let (mut count, mut released) = (0, 0);
            while !meets_limit(count, released) {
                let Some((_, size, _)) = victims.get(count) else {
                    return false;
                };
                count += 1;
                released += *size;
            }
            for (_, _, victim) in victims.into_iter().take(count) {
                if let Some(entry) = s.queued.remove(&victim) {
                    s.bytes -= entry.bytes;
                    discarded.push(entry.job);
                }
            }
        }
        let order = s.order;
        s.order += 1;
        s.bytes += bytes;
        s.queued.insert(
            key,
            Scheduled {
                job,
                bytes,
                order,
                priority,
                expires,
                trace: Trace {
                    admitted: now,
                    claimed: None,
                    ready: None,
                    by,
                },
            },
        );
        self.work.notify_all();
        true
    }

    /// Boot and shader activation use the same per-key claim as live demand.
    /// The catalog bounds metadata. These references occupy no live job slots.
    fn record(&self, key: K, job: J, bytes: usize, priority: Priority, now: Instant) -> bool {
        let mut s = self.state.lock();
        if s.closed || self.limits.speculative == 0 || bytes > self.limits.bytes {
            return false;
        }
        if Self::promote_locked(&mut s, &key, priority, now.checked_add(Duration::from_secs(5)), now) {
            if s.positions.contains_key(&key) || s.queued.contains_key(&key) {
                self.work.notify_all();
            }
            return false;
        }
        // A row can have a requested and a served form, plus a legacy row.
        if s.positions.len() >= prep::MAX_RECIPES * 3 {
            return false;
        }
        let entry = Scheduled {
            job, bytes, priority, order: s.order, expires: None,
            trace: Trace { admitted: now, claimed: None, ready: None, by: 2 },
        };
        s.order += 1;
        let pool = key.pool();
        s.positions.insert(key.clone(), entry.rank());
        s.recorded[pool].insert(entry.rank(), (key, entry));
        // Worker zero never claims background jobs. A single wake can strand
        // an isolated activation on that worker.
        if s.recorded[pool].len() <= self.limits.workers || priority < Priority::Recorded {
            self.work.notify_all();
        }
        true
    }

    fn prune_queued(s: &mut State<K, J, T>, now: Instant, discarded: &mut Vec<J>) {
        let stale: Vec<_> = s
            .queued
            .iter()
            .filter(|(_, e)| e.stale(now))
            .map(|(key, _)| key.clone())
            .collect();
        for key in stale {
            if let Some(entry) = s.queued.remove(&key) {
                s.bytes -= entry.bytes;
                discarded.push(entry.job);
            }
        }
    }

    fn try_claim(
        &self,
        s: &mut State<K, J, T>,
        now: Instant,
        allow_background: bool,
    ) -> Option<Claim<K, J>> {
        if s.closed {
            return None;
        }
        let retained_running = s.running.values().filter(|e| e.retained).count();
        let reserved = s.running.len() - retained_running + s.ready.len();
        let background_slot = allow_background && s.speculative < self.limits.speculative;
        let live_slot = reserved < self.limits.results;
        let allow_speculative = background_slot && reserved < self.limits.results - self.limits.reserved_results;
        let live = s
            .queued
            .iter()
            .filter(|(_, e)| live_slot && !e.stale(now) && (!e.priority.background() || allow_speculative))
            .min_by_key(|(_, e)| e.rank())
            .map(|(key, e)| (e.rank(), key.clone()));
        let candidate = s.recorded.iter().enumerate().filter_map(|(pool, records)| {
            let (&rank, (_, e)) = records.first_key_value()?;
            if (e.priority.background() && !background_slot)
                || live.as_ref().is_some_and(|(other, _)| *other <= rank)
            {
                return None;
            }
            let retain = s.retained_count[pool] < RETAINED_RESULTS
                && e.bytes <= BYTE_LIMITS[pool] - s.retained_bytes[pool]
                && (pool == COMPUTE || self.recorded_links.available());
            // A full warm cache must not block an actual hint or submitted draw.
            let live_room = if e.priority.background() { allow_speculative } else { live_slot };
            (retain || (live_room && e.priority <= Priority::Requested && e.bytes <= self.limits.bytes - s.bytes))
                .then_some((rank, pool, retain))
        }).min_by_key(|&(rank, _, _)| rank);
        let (key, mut entry, retained) = if let Some((_, pool, retain)) = candidate {
            let (_, (key, mut entry)) = s.recorded[pool].pop_first().unwrap();
            s.positions.remove(&key);
            if retain {
                s.retained_bytes[pool] += entry.bytes;
                s.retained_count[pool] += 1;
                entry.expires = None;
            } else {
                s.bytes += entry.bytes;
                if entry.expires.is_none_or(|at| at <= now) {
                    entry.expires = now.checked_add(Duration::from_secs(5));
                }
            }
            (key, entry, retain)
        } else {
            let (_, key) = live?;
            let entry = s.queued.remove(&key)?;
            (key, entry, false)
        };
        let background = entry.priority.background();
        s.speculative += background as usize;
        entry.trace.claimed = Some(now);
        s.running.insert(
            key.clone(),
            Running {
                bytes: entry.bytes,
                retained,
                speculative: background,
                expires: entry.expires,
                cancelled: false,
                trace: entry.trace,
            },
        );
        Some(Claim {
            key,
            job: entry.job,
            priority: entry.priority,
            retained,
            trace: entry.trace,
        })
    }

    pub(super) fn claim(&self, allow_background: bool) -> Option<Claim<K, J>> {
        let mut s = self.state.lock();
        loop {
            if s.closed {
                return None;
            }
            if let Some(claim) = self.try_claim(&mut s, Instant::now(), allow_background) {
                return Some(claim);
            }
            self.work.wait(&mut s);
        }
    }

    /// Every claim reserves an output slot. The executor owns destruction of unused handles
    /// via `reap`, including workers that finish after the executor cancelled their claim.
    pub(super) fn complete(&self, key: K, value: Option<T>, now: Instant) {
        let mut s = self.state.lock();
        let mut running = s
            .running
            .remove(&key)
            .expect("completion must own a live claim");
        s.speculative -= running.speculative as usize;
        if let Some(value) = value {
            running.trace.ready = Some(now);
            let cancelled = s.closed || running.cancelled;
            let ready = if running.retained {
                s.retained_dirty |= cancelled;
                &mut s.retained
            } else {
                &mut s.ready
            };
            ready.insert(
                key,
                Ready {
                    value,
                    bytes: running.bytes,
                    expires: running.expires,
                    cancelled,
                    trace: running.trace,
                },
            );
        } else if running.retained {
            s.release(&key, running.bytes);
        } else {
            s.bytes -= running.bytes;
        }
        self.changed.notify_all();
        self.work.notify_all();
    }

    /// A queued job falls through to the existing inline path at use. A matching claim can use
    /// the stock in-progress wait budget. A timed-out claim is discarded whenever it finishes.
    pub(super) fn take(&self, key: &K, timeout: Duration) -> Take<T> {
        let started = Instant::now();
        let mut s = self.state.lock();
        if let Some(rank) = s.positions.remove(key) {
            let (_, entry) = s.recorded[key.pool()].remove(&rank).unwrap();
            self.work.notify_all();
            drop(s);
            return Take::Queued(entry.trace);
        }
        if let Some(entry) = s.queued.remove(key) {
            s.bytes -= entry.bytes;
            let trace = entry.trace;
            drop(s);
            drop(entry);
            return Take::Queued(trace);
        }
        loop {
            let now = Instant::now();
            if s.closed {
                return Take::Miss;
            }
            if s.retained.get(key).is_some_and(|entry| !entry.cancelled) {
                let entry = s.retained.remove(key).unwrap();
                s.release(key, entry.bytes);
                self.work.notify_all();
                return Take::Ready(entry.value, entry.trace);
            }
            if s.ready.get(key).is_some_and(|entry| {
                !entry.cancelled && entry.expires.is_none_or(|until| now < until)
            }) {
                let entry = s.ready.remove(key).unwrap();
                s.bytes -= entry.bytes;
                self.work.notify_all();
                return Take::Ready(entry.value, entry.trace);
            }
            let Some(entry) = s.running.get_mut(key).filter(|entry| !entry.cancelled) else {
                return Take::Miss;
            };
            let remaining = timeout.saturating_sub(now.saturating_duration_since(started));
            if remaining.is_zero() {
                entry.cancelled = true;
                return Take::Miss;
            }
            entry.expires = None;
            self.changed.wait_for(&mut s, remaining);
        }
    }

    pub(super) fn contains(&self, key: &K) -> bool {
        let s = self.state.lock();
        s.queued.contains_key(key) || s.running.contains_key(key) || s.ready.contains_key(key)
            || s.positions.contains_key(key) || s.retained.contains_key(key)
    }

    pub(super) fn is_ready(&self, key: &K, now: Instant) -> bool {
        let s = self.state.lock();
        s.ready
            .get(key)
            .or_else(|| s.retained.get(key))
            .is_some_and(|entry| !entry.cancelled && entry.expires.is_none_or(|until| now < until))
    }

    pub(super) fn cancel(&self, key: &K) {
        let mut s = self.state.lock();
        if let Some(rank) = s.positions.remove(key) {
            s.recorded[key.pool()].remove(&rank);
            self.work.notify_all();
        }
        if let Some(entry) = s.retained.get_mut(key) {
            entry.cancelled = true;
            s.retained_dirty = true;
        }
        let queued = s.queued.remove(key);
        if let Some(entry) = &queued {
            s.bytes -= entry.bytes;
        }
        if let Some(entry) = s.running.get_mut(key) {
            entry.cancelled = true;
        }
        if let Some(entry) = s.ready.get_mut(key) {
            entry.cancelled = true;
        }
        self.changed.notify_all();
        drop(s);
        drop(queued);
    }

    /// Move old or cancelled results out of the lock before Vulkan destruction.
    pub(super) fn reap(&self, now: Instant) -> Vec<T> {
        let mut discarded = Vec::new();
        let mut s = self.state.lock();
        Self::prune_queued(&mut s, now, &mut discarded);
        let expired: Vec<_> = s
            .ready
            .iter()
            .filter(|(_, entry)| {
                s.closed || entry.cancelled || entry.expires.is_some_and(|until| now >= until)
            })
            .map(|(key, _)| key.clone())
            .collect();
        let mut results = Vec::with_capacity(expired.len());
        for key in expired {
            if let Some(entry) = s.ready.remove(&key) {
                s.bytes -= entry.bytes;
                results.push(entry.value);
            }
        }
        if s.closed || s.retained_dirty {
            let dead: Vec<_> = s.retained.iter().filter(|(_, e)| s.closed || e.cancelled)
                .map(|(key, _)| key.clone()).collect();
            for key in dead {
                let entry = s.retained.remove(&key).unwrap();
                s.release(&key, entry.bytes);
                results.push(entry.value);
            }
            s.retained_dirty = false;
        }
        if !results.is_empty() {
            self.work.notify_all();
        }
        results
    }

    /// The owner closes, joins its existing workers, and reaps before the device is dropped.
    pub(super) fn close(&self) {
        let mut s = self.state.lock();
        s.closed = true;
        s.positions.clear();
        let recorded = std::mem::take(&mut s.recorded);
        let queued = std::mem::take(&mut s.queued);
        s.bytes -= queued.values().map(|entry| entry.bytes).sum::<usize>();
        self.work.notify_all();
        self.changed.notify_all();
        drop(s);
        drop(recorded);
        drop(queued);
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Key {
    Pipeline(Arc<Variant>),
    Library(Seed),
}

impl QueueKey for Key {
    fn pool(&self) -> usize {
        match self {
            Key::Pipeline(v) if matches!(v.as_ref(), Variant::Cs { .. }) => COMPUTE,
            _ => GRAPHICS,
        }
    }
}

pub(super) type PipelineQueue = Queue<Key, Job, Completion>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GroupLimits {
    dimensions: [u32; 3],
    invocations: u32,
}

impl GroupLimits {
    fn permits(self, local: [u32; 3]) -> bool {
        local
            .into_iter()
            .zip(self.dimensions)
            .all(|(value, limit)| value != 0 && value <= limit)
            && local
                .into_iter()
                .try_fold(1u32, u32::checked_mul)
                .is_some_and(|n| n <= self.invocations)
    }
}

/// The executor creates one scope per worker pool and uses it for both build and publish.
/// The native device chooses whether the stock builder may link graphics libraries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DeviceScope {
    device: vk::Device,
    heap_layout: vk::DescriptorSetLayout,
    partitioned: bool,
    libraries: bool,
    draw_params: bool,
    subgroup_size: u32,
    max_reconv: bool,
    groups: GroupLimits,
    translator: &'static str,
}

impl DeviceScope {
    pub(super) fn new(gpu: &::native::gpu::Gpu) -> Self {
        // SAFETY: the executor owns this instance and selected the physical device from it.
        let limits = unsafe { gpu.instance.get_physical_device_properties(gpu.pdev) }.limits;
        Self {
            device: gpu.device.handle(),
            heap_layout: gpu.heap_layout,
            partitioned: gpu.partitioned,
            libraries: gpu.gfx_libs.is_some() && ::native::exec::gpl_in_play(),
            draw_params: gpu.draw_params,
            subgroup_size: gpu.subgroup_size,
            max_reconv: gpu.max_reconv,
            groups: GroupLimits {
                dimensions: limits.max_compute_work_group_size,
                invocations: limits.max_compute_work_group_invocations,
            },
            translator: rdna::SOURCE_HASH,
        }
    }

    fn current(self, gpu: &::native::gpu::Gpu) -> bool {
        self.device == gpu.device.handle()
            && self.heap_layout == gpu.heap_layout
            && self.partitioned == gpu.partitioned
            && self.libraries == (gpu.gfx_libs.is_some() && ::native::exec::gpl_in_play())
            && self.draw_params == gpu.draw_params
            && self.subgroup_size == gpu.subgroup_size
            && self.max_reconv == gpu.max_reconv
    }
}

#[derive(Clone)]
enum Program {
    Live(&'static Prog),
    Saved(Arc<Prog>),
}

impl Program {
    fn get(&self) -> &Prog {
        match self {
            Self::Live(p) => p,
            Self::Saved(p) => p,
        }
    }

    fn open(id: u64, stage: u8) -> Option<Self> {
        Some(Self::Saved(Arc::new(prep::read_program(id, Some(stage))?)))
    }
}

#[derive(Clone)]
struct Stage {
    program: Program,
    spec: Spec,
}

impl Stage {
    fn matches(&self, other: &Stage) -> bool {
        let (a, b) = (self.program.get(), other.program.get());
        // make_prog derives the analysis plan from these instructions and the stage/user SGPRs.
        // A disk decode has a different allocation from the live program, so compare its code.
        self.spec == other.spec
            && (std::ptr::eq(a, b)
                || (a.id == b.id
                    && a.hash == b.hash
                    && a.layout == b.layout
                    && code_matches(&a.insts, &b.insts)))
    }
}

fn code_matches(a: &[rdna::Inst], b: &[rdna::Inst]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(a, b)| {
            a.enc == b.enc
                && a.op == b.op
                && a.pc == b.pc
                && a.len == b.len
                && a.w0 == b.w0
                && a.w1 == b.w1
                && a.lit == b.lit
                && a.ext == b.ext
                && a.nsa == b.nsa
        })
}

/// The exact inputs fed to the stock Vulkan builders. The executor supplies its current specs
/// after all runtime overrides. This comparison only runs when a candidate is available.
#[derive(Clone)]
pub(super) struct Inputs {
    first: Stage,
    pixel: Option<Stage>,
    desc: Option<::native::exec::GfxDesc>,
}

impl Inputs {
    pub(super) fn compute(prog: &'static Prog, spec: Spec) -> Self {
        Self {
            first: Stage {
                program: Program::Live(prog),
                spec,
            },
            pixel: None,
            desc: None,
        }
    }

    pub(super) fn graphics(
        vs: &'static Prog,
        vspec: Spec,
        ps: Option<(&'static Prog, Spec)>,
        desc: ::native::exec::GfxDesc,
    ) -> Self {
        Self {
            first: Stage {
                program: Program::Live(vs),
                spec: vspec,
            },
            pixel: ps.map(|(prog, spec)| Stage {
                program: Program::Live(prog),
                spec,
            }),
            desc: Some(desc),
        }
    }

    fn read(v: &Variant, scope: DeviceScope) -> Option<Self> {
        match v {
            Variant::Cs {
                prog,
                wave64,
                local,
                rsrc2,
                classes,
                batched,
            } => {
                let program = Program::open(*prog, 0)?;
                let spec = super::cs_spec(
                    program.get(),
                    *wave64,
                    *local,
                    *rsrc2,
                    classes,
                    *batched,
                    scope.partitioned,
                );
                Some(Self {
                    first: Stage { program, spec },
                    pixel: None,
                    desc: None,
                })
            }
            Variant::Gfx {
                vs,
                ps,
                vclasses,
                pclasses,
                desc,
                ps_state,
                vs_wave64,
                base_instance,
                batched,
            } => {
                let program = Program::open(*vs, 2)?;
                let pixel = match ps {
                    Some(id) => Some(Program::open(*id, 1)?),
                    None => None,
                };
                let (vspec, pspec) = super::gfx_specs_of(
                    program.get(),
                    pixel.as_ref().map(Program::get),
                    vclasses,
                    pclasses,
                    ps_state,
                    *vs_wave64,
                    *base_instance,
                    *batched,
                    scope.partitioned,
                );
                Some(Self {
                    first: Stage {
                        program,
                        spec: vspec,
                    },
                    pixel: pixel
                        .zip(pspec)
                        .map(|(program, spec)| Stage { program, spec }),
                    desc: Some(*desc),
                })
            }
        }
    }

    fn matches(&self, other: &Self) -> bool {
        self.desc == other.desc
            && self.first.matches(&other.first)
            && match (&self.pixel, &other.pixel) {
                (Some(a), Some(b)) => a.matches(b),
                (None, None) => true,
                _ => false,
            }
    }

    fn stages(&self) -> impl Iterator<Item = &Stage> {
        std::iter::once(&self.first).chain(self.pixel.iter())
    }
}

pub(super) enum Job {
    Live(Box<Inputs>),
    Saved,
    Library(Option<&'static Prog>),
}

impl Job {
    fn code_bytes(&self, key: &Key) -> usize {
        let saved = |id| prep::code_bytes(id).unwrap_or(2 << 20);
        let live = |p: &Prog| {
            p.insts
                .last()
                .map_or(0, |inst| inst.pc as usize + inst.len as usize * 4)
        };
        match (self, key) {
            (Self::Live(inputs), _) => inputs.stages().map(|stage| live(stage.program.get())).sum(),
            (Self::Saved, Key::Pipeline(variant)) => {
                variant.programs().into_iter().flatten().map(saved).sum()
            }
            (Self::Library(program), Key::Library(form)) => {
                program.map_or_else(|| saved(form.program()), live)
            }
            _ => 0,
        }
    }

    /// Account for the code and a multiple of its size for decoding and translation work.
    /// The stock Vulkan builders own their temporary driver allocations.
    pub(super) fn charge(&self, key: &Key) -> usize {
        (64 << 10) + self.code_bytes(key).saturating_mul(12)
    }

    pub(super) fn estimated_build(&self, key: &Key) -> Duration {
        Duration::from_millis(1 + (self.code_bytes(key) as u64 / 1024).min(250))
    }

    pub(super) fn build(
        self,
        key: &Key,
        f: &::native::exec::PipeFactory,
        scope: DeviceScope,
        prediction_budget: Option<&SharedBudget>,
    ) -> Option<Completion> {
        use ::native::exec as vk_exec;
        if f.device().handle() != scope.device
            || (f.gfx_libs().is_some() && vk_exec::gpl_in_play()) != scope.libraries
        {
            return None;
        }
        match (self, key) {
            (Self::Library(program), Key::Library(form)) => {
                let _ = warm_library(f, scope, form, program);
                None
            }
            (job, Key::Pipeline(recipe)) => {
                match recipe.as_ref() {
                    Variant::Cs { local, .. } if !super::group_ok(*local) || !scope.groups.permits(*local) => return None,
                    Variant::Gfx { batched: true, .. } if !scope.draw_params => return None,
                    _ => {}
                }
                let inputs = match job {
                    Self::Live(inputs) => inputs,
                    Self::Saved => Box::new(Inputs::read(recipe, scope)?),
                    Self::Library(_) => return None,
                };
                let cycles = crate::gpu::threadcpu::own_cycles();
                let a = inputs.first.program.get();
                let (out, shared) = if let Some(desc) = &inputs.desc {
                    let charge = match prediction_budget {
                        Some(budget) => Some(budget.reserve()?),
                        None => None,
                    };
                    let pixel = inputs
                        .pixel
                        .as_ref()
                        .map(|stage| (stage.program.get(), &stage.spec));
                    let built = vk_exec::build_gfx(
                        f,
                        a.hash,
                        pixel.map_or(0, |(p, _)| p.hash),
                        (&a.insts, &a.plan, &inputs.first.spec),
                        pixel.map(|(p, s)| (&p.insts[..], &p.plan, s)),
                        desc,
                    );
                    (PreOut::Gfx(built), charge)
                } else {
                    (
                        PreOut::Cs(vk_exec::build_compute(
                            f,
                            a.hash,
                            &a.insts,
                            &a.plan,
                            &inputs.first.spec,
                        )),
                        None,
                    )
                };
                let cpu = Duration::from_secs_f64(
                    crate::gpu::threadcpu::ms(
                        crate::gpu::threadcpu::own_cycles().wrapping_sub(cycles),
                    ) / 1e3,
                );
                let mut out = out;
                match &mut out {
                    PreOut::Cs(Ok(b)) => b.cpu_in = cpu,
                    PreOut::Gfx(Ok(b)) => b.cpu_in = cpu,
                    _ => return None,
                }
                Some(Completion {
                    recipe: Arc::clone(recipe),
                    inputs,
                    scope,
                    out,
                    shared,
                })
            }
            _ => None,
        }
    }
}

fn warm_library(
    f: &::native::exec::PipeFactory,
    scope: DeviceScope,
    form: &Seed,
    live: Option<&'static Prog>,
) -> Option<()> {
    use ::native::exec as vk_exec;
    let stage = match form {
        Seed::Vertex { .. } => 2,
        Seed::Pixel { .. } => 1,
        Seed::Compute { .. } => return None,
    };
    let program = match live {
        Some(p) if p.id == form.program() => Program::Live(p),
        Some(_) => return None,
        None => Program::open(form.program(), stage)?,
    };
    let p = program.get();
    let dynamic = [(super::DYN_FORM, rdna::translate::NumClass::Uint)];
    let all_classes: &[&[(usize, rdna::translate::NumClass)]] = if p.dyn_images == 0 {
        &[&[]]
    } else {
        &[&[], &dynamic]
    };
    for classes in all_classes {
        let spec = match form {
            Seed::Vertex { base_instance, .. } => {
                super::vs_spec_of(p, classes, true, *base_instance, scope.partitioned)
            }
            Seed::Pixel { state, .. } => super::ps_spec_of(p, classes, state, scope.partitioned),
            Seed::Compute { .. } => unreachable!(),
        };
        let mut code = vk_exec::trcache::translate(p.hash, &p.insts, &p.plan, &spec).ok()?;
        if let Some(libs) = f.gfx_libs().filter(|_| scope.libraries) {
            if code
                .bindings
                .iter()
                .any(|b| matches!(b.kind, rdna::translate::BindingKind::Marks))
                && vk_exec::spv_blocks(&code.spirv) > vk_exec::MARKED_BLOCKS_MAX
            {
                code = vk_exec::trcache::translate(
                    p.hash,
                    &p.insts,
                    &p.plan,
                    &vk_exec::unmarked(&spec),
                )
                .ok()?;
            }
            // The preparation entry points discard the temporary handle and keep only the
            // native driver record. Whole-pipeline devices can still reuse the translation.
            match form {
                Seed::Vertex { rect, clamp, .. } => {
                    libs.prepare_vertex(f, &code, *rect, *clamp).ok()?
                }
                Seed::Pixel { .. } => libs.prepare_pixel(f, &code).ok()?,
                Seed::Compute { .. } => unreachable!(),
            }
        }
    }
    Some(())
}

/// A prediction can leave up to four libraries in the device cache even if its link fails
/// or expires. Only publication repays that charge. Submitted draws already need their
/// libraries and must still reach the workers when all prediction credits are spent.
#[derive(Clone)]
pub(super) struct SharedBudget(Arc<AtomicUsize>, usize);

impl SharedBudget {
    pub(super) fn new() -> Self {
        Self::with_limit(64)
    }

    fn with_limit(limit: usize) -> Self {
        Self(Arc::new(AtomicUsize::new(0)), limit)
    }

    fn available(&self) -> bool {
        self.0.load(Ordering::Relaxed) < self.1
    }

    fn for_link(&self, libraries: bool, priority: Priority) -> Option<&Self> {
        (libraries && priority.prediction()).then_some(self)
    }

    fn permits(&self, libraries: bool, graphics: bool, priority: Priority) -> bool {
        !graphics || self.for_link(libraries, priority).is_none_or(Self::available)
    }

    fn reserve(&self) -> Option<Self> {
        self.0
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                (used < self.1).then_some(used + 1)
            })
            .ok()?;
        Some(self.clone())
    }

    fn mark_used(self) -> bool {
        self.0.fetch_sub(1, Ordering::Relaxed) == self.1
    }
}

pub(super) struct Completion {
    recipe: Arc<Variant>,
    inputs: Box<Inputs>,
    scope: DeviceScope,
    out: PreOut,
    shared: Option<SharedBudget>,
}

impl Completion {
    pub(super) fn matches(&self, recipe: &Variant, inputs: &Inputs, scope: DeviceScope) -> bool {
        self.scope == scope && self.recipe.as_ref() == recipe && self.inputs.matches(inputs)
    }

    pub(super) fn into_output(self) -> (PreOut, Option<SharedBudget>) {
        (self.out, self.shared)
    }

    pub(super) fn discard(self, ex: &::native::exec::Exec) {
        match self.out {
            PreOut::Cs(Ok(b)) => ex.free_built(b),
            PreOut::Gfx(Ok(b)) => ex.free_built_gfx(b),
            _ => {}
        }
    }
}

/// Index full recipes, including class entries. PipeKey is only the executor's
/// lookup key. Never use its compact class hash to identify a worker result.
#[derive(Default)]
struct ComputeStats {
    previous: HashMap<Arc<Variant>, super::PipeKey>,
    programs: HashMap<u64, Vec<Arc<Variant>>>,
    hinted: HashMap<Key, Instant>,
    new_program: usize,
    new_shape: usize,
    new_variant: usize,
    recorded: usize,
    key_mismatch: usize,
    rejected: usize,
    install_failed: usize,
    hinted_inline: usize,
    late_hint: usize,
    queued: usize,
    inline_time: Duration,
    last_report: Option<Instant>,
    dirty: bool,
}

impl ComputeStats {
    fn seed(&mut self, queue: Option<&PipelineQueue>, variant: Variant) -> bool {
        self.dirty = true;
        let Variant::Cs { prog, wave64, local, rsrc2, classes, batched } = &variant else { unreachable!() };
        let key = (*prog, *wave64, *local, *rsrc2, super::class_key(classes), *batched);
        let recipe = Arc::new(variant);
        self.previous.insert(recipe.clone(), key);
        self.programs.entry(key.0).or_default().push(recipe.clone());
        queue.is_some_and(|q| Self::enqueue(q, recipe, Priority::Recorded, Instant::now()))
    }

    fn enqueue(q: &PipelineQueue, recipe: Arc<Variant>, priority: Priority, now: Instant) -> bool {
        let key = Key::Pipeline(recipe);
        let bytes = Job::Saved.charge(&key);
        q.record(key, Job::Saved, bytes, priority, now)
    }

    // take_made_cs reports each program once. Only visit that program's
    // recipes, including those held because the previous level never used it.
    fn activate(&self, q: &PipelineQueue, id: u64, now: Instant, cached: impl Fn(&Variant) -> bool) -> u64 {
        let Some(forms) = self.programs.get(&id) else { return 0 };
        let mut started = 0;
        for form in forms {
            if !cached(form) {
                started += Self::enqueue(q, form.clone(), Priority::Predicted(Some(now)), now) as u64;
            }
        }
        started
    }

    fn inline(&mut self, key: &Key, dispatch: super::PipeKey, first_use: Instant, made: Duration, queued: bool) -> &'static str {
        let Key::Pipeline(recipe) = key else { unreachable!() };
        let Variant::Cs { prog, wave64, local, rsrc2, .. } = recipe.as_ref() else { unreachable!() };
        let why = if let Some(boot) = self.previous.get(recipe) {
            self.recorded += 1;
            self.key_mismatch += (*boot != dispatch) as usize;
            "recorded compute recipe unavailable"
        } else if let Some(forms) = self.programs.get(prog) {
            if forms.iter().any(|v| matches!(v.as_ref(), Variant::Cs { wave64: w, local: l, rsrc2: r, .. }
                if (w, l, r) == (wave64, local, rsrc2))) {
                self.new_variant += 1;
                "new classes or batch mode"
            } else {
                self.new_shape += 1;
                "new wave, group or RSRC2"
            }
        } else {
            self.new_program += 1;
            "no recorded compute program"
        };
        if let Some(hint) = self.hinted.remove(key) {
            self.hinted_inline += 1;
            self.late_hint += (first_use.saturating_duration_since(hint) < made) as usize;
        }
        self.queued += queued as usize;
        self.inline_time += made;
        self.dirty = true;
        why
    }

    fn report(&self) {
        crate::info!(
            "native prep: compute inline {} ({:.1} ms): new program {}, new wave/group/RSRC2 {}, new classes/batch {}, recorded but unavailable {}; overlapping counts: boot/dispatch key mismatch {}, rejected inputs {}, failed installs {}, hinted {} (lead shorter than build {}), queued at use {}",
            self.new_program + self.new_shape + self.new_variant + self.recorded, self.inline_time.as_secs_f64() * 1e3,
            self.new_program, self.new_shape, self.new_variant, self.recorded, self.key_mismatch, self.rejected,
            self.install_failed, self.hinted_inline, self.late_hint, self.queued
        );
    }
}

#[derive(Default)]
struct GraphicsStats {
    previous: HashMap<Arc<Variant>, u64>,
    pairs: HashSet<(u64, Option<u64>)>,
    hinted: HashMap<Key, Instant>,
    new_pair: usize,
    new_variant: usize,
    recorded: usize,
    key_mismatch: usize,
    rejected: usize,
    hinted_inline: usize,
    late_hint: usize,
    queued: usize,
    linked: usize,
    link_time: Duration,
    warm_links: usize,
    warm_time: Duration,
    inline_time: Duration,
    last_report: Option<Instant>,
    dirty: bool,
}

impl GraphicsStats {
    fn seed(&mut self, queue: Option<&PipelineQueue>, rows: Vec<Variant>, last: Option<&HashSet<u64>>) -> usize {
        let mut seeded = 0;
        let now = Instant::now();
        for v in rows {
            let Variant::Gfx { vs, ps, .. } = &v else { continue };
            self.pairs.insert((*vs, *ps));
            let eligible = last.is_none_or(|ids| v.programs().into_iter().flatten().all(|id| ids.contains(&id)));
            let recipe = Arc::new(v);
            self.previous.insert(recipe.clone(), super::graphics_hash(&recipe));
            if let Some(queue) = queue.filter(|_| eligible) {
                let key = Key::Pipeline(recipe);
                let bytes = Job::Saved.charge(&key);
                seeded += queue.record(key, Job::Saved, bytes, Priority::Recorded, now) as usize;
            }
        }
        seeded
    }

    fn report(&self) {
        crate::info!(
            "native prep: graphics inline {} ({:.1} ms): new pair {}, new variant of known pair {}, recorded but unavailable {}; overlapping counts: boot/draw key mismatch {}, rejected inputs {}, hinted {} (lead shorter than build {}), queued at use {}, linked {} ({:.2} ms in final link), of those warm stages {} ({:.2} ms in final link)",
            self.new_pair + self.new_variant + self.recorded, self.inline_time.as_secs_f64() * 1e3,
            self.new_pair, self.new_variant, self.recorded, self.key_mismatch, self.rejected,
            self.hinted_inline, self.late_hint, self.queued,
            self.linked, self.link_time.as_secs_f64() * 1e3, self.warm_links, self.warm_time.as_secs_f64() * 1e3
        );
    }
}

/// The only pool used for readiness. The lister supplies the Vulkan factory and drains unused
/// outputs before that executor and its device go away.
pub(super) struct Workers {
    pub(super) queue: Arc<PipelineQueue>,
    scope: DeviceScope,
    threads: Vec<std::thread::JoinHandle<()>>,
    background: Arc<Mutex<HashMap<Key, usize>>>,
    raised: AtomicUsize,
    shared: SharedBudget,
    compute: ComputeStats,
    graphics: GraphicsStats,
}

impl Workers {
    pub(super) fn start(ex: &::native::exec::Exec, limits: Limits) -> Self {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::{
            GetCurrentThreadId, OpenThread, THREAD_SET_INFORMATION,
        };
        let f = ex.pipe_factory();
        let scope = DeviceScope::new(&ex.gpu);
        let queue = Arc::new(PipelineQueue::new(limits));
        let shared = SharedBudget::new();
        let background = Arc::new(Mutex::new(HashMap::new()));
        let mut threads = Vec::with_capacity(limits.workers);
        for index in 0..limits.workers {
            let (queue, f, shared, background) =
                (queue.clone(), f.clone(), shared.clone(), background.clone());
            let worker = std::thread::Builder::new()
                .name(format!("native-prebuild{index}"))
                .spawn(move || {
                    // SAFETY: the handle belongs to this worker and is closed after removing its
                    // last entry from the background map.
                    let handle =
                        unsafe { OpenThread(THREAD_SET_INFORMATION, 0, GetCurrentThreadId()) };
                    let _ = crate::gpu::threadcpu::tsc_hz();
                    while let Some(claim) = queue.claim(index != 0) {
                        let low = claim.priority.background();
                        super::set_priority(low);
                        if low && !handle.is_null() {
                            background.lock().insert(claim.key.clone(), handle as usize);
                        }
                        // A queued prediction may have been promoted before this claim.
                        // Failed or discarded links can leave live libraries. Keep
                        // their charge until publication, independently of hints.
                        let budget = if claim.retained {
                            scope.libraries.then_some(&queue.recorded_links)
                        } else {
                            shared.for_link(scope.libraries, claim.priority)
                        };
                        let out = claim.job.build(&claim.key, &f, scope, budget);
                        if low && !handle.is_null() {
                            background.lock().remove(&claim.key);
                        }
                        queue.complete(claim.key, out, Instant::now());
                    }
                    if !handle.is_null() {
                        unsafe { CloseHandle(handle) };
                    }
                });
            match worker {
                Ok(worker) => threads.push(worker),
                Err(e) => {
                    crate::warn!("native prep: could not start readiness worker {index}: {e}");
                    break;
                }
            }
        }
        let mut workers = Self {
            queue,
            scope,
            threads,
            background,
            raised: AtomicUsize::new(0),
            shared,
            compute: ComputeStats::default(),
            graphics: GraphicsStats::default(),
        };
        if prep::on() && super::prebuild_gfx_on() && super::probe_spec().is_none() {
            let last = prep::last_made_gfx();
            let filter = super::prep_last_gfx_on() && !last.is_empty();
            let queue = workers.can_defer().then_some(workers.queue.as_ref());
            let seeded = workers.graphics.seed(queue, prep::recorded_graphics(), filter.then_some(last));
            crate::info!("native prep: {seeded} graphics recipes queued at boot of {} recorded", workers.graphics.previous.len());
        }
        workers
    }

    pub(super) fn seed_compute(&mut self, variant: Variant, eligible: bool) -> bool {
        let queue = (eligible && self.can_defer()).then_some(self.queue.as_ref());
        self.compute.seed(queue, variant)
    }

    pub(super) fn activate_compute(&self, id: u64, now: Instant, cached: impl Fn(&Variant) -> bool) -> u64 {
        if !self.can_defer() { return 0; }
        self.compute.activate(&self.queue, id, now, cached)
    }

    pub(super) fn hint_compute(&mut self, key: Key) {
        if self.compute.hinted.len() < prep::MAX_RECIPES {
            self.compute.hinted.entry(key).or_insert_with(Instant::now);
        }
    }

    pub(super) fn inline_compute(&mut self, key: &Key, dispatch: super::PipeKey, first_use: Instant, made: Duration, queued: bool) -> &'static str {
        self.compute.inline(key, dispatch, first_use, made, queued)
    }

    pub(super) fn compute_install(&mut self, key: &Key, installed: bool) {
        if installed {
            self.compute.hinted.remove(key);
        } else {
            // Keep the hint through the inline retry so it counts in the census.
            self.compute.install_failed += 1;
        }
    }

    pub(super) fn hint_graphics(&mut self, key: Key) {
        if self.graphics.hinted.len() < prep::MAX_RECIPES {
            self.graphics.hinted.entry(key).or_insert_with(Instant::now);
        }
    }

    pub(super) fn published(&self, charge: SharedBudget) {
        if charge.mark_used() {
            // A worker may have gone back to sleep between take and gfx_from.
            let _state = self.queue.state.lock();
            self.queue.work.notify_all();
        }
    }

    pub(super) fn inline_graphics(&mut self, key: &Key, draw_key: u64, first_use: Instant, pipe: &::native::exec::GfxPipe, queued: bool) -> &'static str {
        let Key::Pipeline(recipe) = key else { unreachable!() };
        let Variant::Gfx { vs, ps, .. } = recipe.as_ref() else { unreachable!() };
        let g = &mut self.graphics;
        let why = if let Some(&boot_key) = g.previous.get(recipe) {
            g.recorded += 1;
            g.key_mismatch += (boot_key != draw_key) as usize;
            "recorded recipe unavailable"
        } else if g.pairs.contains(&(*vs, *ps)) {
            g.new_variant += 1;
            "new variant of a recorded stage pair"
        } else {
            g.new_pair += 1;
            "no recorded stage pair"
        };
        if let Some(hint) = g.hinted.remove(key) {
            g.hinted_inline += 1;
            g.late_hint += (first_use.saturating_duration_since(hint) < pipe.made_in) as usize;
        }
        g.queued += queued as usize;
        g.inline_time += pipe.made_in;
        if let Some((time, warm)) = pipe.link {
            g.linked += 1;
            g.link_time += time;
            if warm {
                g.warm_links += 1;
                g.warm_time += time;
            }
        }
        g.dirty = true;
        why
    }

    pub(super) fn offer(
        &self,
        key: Key,
        job: Job,
        priority: Priority,
        expires: Option<Instant>,
        by: u8,
    ) -> bool {
        if self.threads.is_empty() || (priority.background() && !self.can_defer())
            || !self.can_link(&key, priority) {
            return false;
        }
        let bytes = job.charge(&key);
        self.queue
            .offer(key, job, bytes, priority, expires, Instant::now(), by)
    }

    pub(super) fn raises(&self) -> usize {
        self.raised.load(Ordering::Relaxed)
    }

    pub(super) fn prepared_ready(&self) -> usize {
        let s = self.queue.state.lock();
        s.ready.values().filter(|e| e.trace.by == 2).count() + s.retained.len()
    }

    /// Copy only identities for the existing memory census. No driver calls or
    /// shader registry lookups while the queue is locked.
    pub(super) fn handles(&self) -> Vec<(Arc<Variant>, u64, bool)> {
        use ash::vk::Handle;
        let s = self.queue.state.lock();
        s.ready.values().chain(s.retained.values()).filter_map(|entry| {
            let handle = match &entry.value.out {
                PreOut::Cs(Ok(b)) => b.pipeline.as_raw(),
                PreOut::Gfx(Ok(b)) => b.pipeline.as_raw(),
                _ => return None,
            };
            Some((entry.value.recipe.clone(), handle, entry.trace.by == 2))
        }).collect()
    }

    fn can_link(&self, key: &Key, priority: Priority) -> bool {
        let graphics = matches!(key, Key::Pipeline(v) if matches!(v.as_ref(), Variant::Gfx { .. }));
        self.shared.permits(self.scope.libraries, graphics, priority)
    }

    pub(super) fn can_defer(&self) -> bool {
        self.threads.len() > 1 && self.queue.limits.speculative != 0
    }

    pub(super) fn can_forecast(&self, key: &Key) -> bool {
        self.can_defer() && self.can_link(key, Priority::Optional)
            && Job::Saved.charge(key) <= self.queue.limits.bytes
    }

    pub(super) fn forecast(&self, key: Key, job: Job, need: Option<Instant>) -> bool {
        let now = Instant::now();
        let priority = need.map_or(Priority::Optional, |first_use| {
            Priority::predicted(first_use, job.estimated_build(&key))
        });
        if matches!(&key, Key::Pipeline(v) if matches!(v.as_ref(), Variant::Gfx { .. })) {
            let bytes = job.charge(&key);
            return self.can_defer() && self.queue.record(key, job, bytes, priority, now);
        }
        let expires = need
            .unwrap_or(now)
            .max(now)
            .checked_add(Duration::from_secs(5));
        self.offer(key, job, priority, expires, 2)
    }

    pub(super) fn take(
        &mut self,
        key: &Key,
        inputs: &Inputs,
        ex: &::native::exec::Exec,
        timeout: Duration,
    ) -> Take<(PreOut, Option<SharedBudget>)> {
        if !self.scope.current(&ex.gpu) {
            self.queue.cancel(key);
            return Take::Miss;
        }
        if !timeout.is_zero() {
            use windows_sys::Win32::Foundation::HANDLE;
            use windows_sys::Win32::System::Threading::{
                SetThreadPriority, THREAD_PRIORITY_NORMAL,
            };
            let background = self.background.lock();
            if let Some(&handle) = background.get(key) {
                // SAFETY: the worker keeps this handle open until it removes the map entry.
                if unsafe { SetThreadPriority(handle as HANDLE, THREAD_PRIORITY_NORMAL) } != 0 {
                    self.raised.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        match self.queue.take(key, timeout) {
            Take::Ready(result, trace) => {
                if let Key::Pipeline(recipe) = key {
                    if result.matches(recipe, inputs, self.scope) {
                        if matches!(recipe.as_ref(), Variant::Gfx { .. }) {
                            self.graphics.hinted.remove(key);
                        }
                        return Take::Ready(result.into_output(), trace);
                    }
                    match recipe.as_ref() {
                        Variant::Gfx { .. } => self.graphics.rejected += 1,
                        Variant::Cs { .. } => self.compute.rejected += 1,
                    }
                }
                result.discard(ex);
                Take::Miss
            }
            Take::Queued(trace) => Take::Queued(trace),
            Take::Miss => Take::Miss,
        }
    }

    pub(super) fn reap(&mut self, ex: &::native::exec::Exec, now: Instant) {
        let c = &mut self.compute;
        if c.dirty && c.last_report.is_none_or(|last| now.saturating_duration_since(last) >= Duration::from_secs(5)) {
            c.report();
            c.last_report = Some(now);
            c.dirty = false;
        }
        let g = &mut self.graphics;
        if g.dirty && g.last_report.is_none_or(|last| now.saturating_duration_since(last) >= Duration::from_secs(5)) {
            g.report();
            g.last_report = Some(now);
            g.dirty = false;
        }
        for result in self.queue.reap(now) {
            result.discard(ex);
        }
    }

    pub(super) fn shutdown(mut self, ex: &::native::exec::Exec) {
        self.join();
        self.compute.report();
        self.compute.dirty = false;
        self.graphics.report();
        self.graphics.dirty = false;
        self.reap(ex, Instant::now());
    }

    fn join(&mut self) {
        self.queue.close();
        for worker in self.threads.drain(..) {
            let _ = worker.join();
        }
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        if !self.threads.is_empty() {
            self.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestQueue = Queue<u8, u8, u8>;

    impl QueueKey for u8 {
        fn pool(&self) -> usize { GRAPHICS }
    }

    fn limits(workers: usize) -> Limits {
        Limits {
            jobs: 3,
            bytes: 5,
            results: 3,
            reserved_results: 1,
            ..Limits::new(workers, 10)
        }
    }

    fn next(q: &TestQueue, now: Instant, background: bool) -> Option<Claim<u8, u8>> {
        q.try_claim(&mut q.state.lock(), now, background)
    }

    #[test]
    fn compute_boot_and_activation_share_one_claim_per_full_recipe() {
        let q = PipelineQueue::new(Limits::new(3, 2));
        let mut stats = ComputeStats::default();
        let now = Instant::now();
        let form = |prog, batched| Variant::Cs {
            prog, local: [8, 8, 1], wave64: true, rsrc2: 0x90, classes: vec![], batched,
        };
        let a = form(1, false);
        let b = form(1, true);
        let c = form(2, true);
        let d = form(2, false);
        assert!(stats.seed(Some(&q), a.clone()));
        assert!(stats.seed(Some(&q), b.clone()));
        assert!(!stats.seed(None, c.clone()));
        assert!(!stats.seed(None, d.clone()));
        assert_eq!(stats.activate(&q, 2, now, |v| *v == d), 1);
        assert_eq!(stats.activate(&q, 1, now, |_| false), 0);
        assert_eq!(stats.activate(&q, 3, now, |_| false), 0);
        assert_eq!(q.state.lock().positions.len(), 3);
        assert!(q.promote(&Key::Pipeline(Arc::new(b.clone())), Priority::Pending(0), None, now));
        for (v, background) in [(b, false), (a, true), (c, true)] {
            let claim = q.try_claim(&mut q.state.lock(), now, background).unwrap();
            assert_eq!(claim.key, Key::Pipeline(Arc::new(v)));
            assert!(claim.retained && matches!(claim.job, Job::Saved));
            q.complete(claim.key, None, now);
        }
        assert_eq!(q.state.lock().retained_count, [0; 2]);
        assert_eq!(q.state.lock().retained_bytes, [0; 2]);
    }

    fn compute_key(prog: u64, batched: bool) -> Key {
        Key::Pipeline(Arc::new(Variant::Cs {
            prog, local: [32, 1, 1], wave64: false, rsrc2: 0x90, classes: vec![], batched,
        }))
    }

    #[test]
    fn recorded_compute_survives_a_level_load_and_full_graphics_budget() {
        let mut q = Queue::<Key, (), usize>::new(Limits::new(4, 2));
        q.recorded_links = SharedBudget::with_limit(0);
        let now = Instant::now();
        let later = now + Duration::from_secs(120);
        let graphics = Key::Library(Seed::Vertex { prog: 1, base_instance: None, rect: false, clamp: false });
        assert!(q.record(graphics.clone(), (), 1, Priority::Recorded, now));
        for id in 0..=RETAINED_RESULTS {
            assert!(q.record(compute_key(id as u64, false), (), 1, Priority::Recorded, now));
        }
        for id in 0..RETAINED_RESULTS {
            let claim = q.try_claim(&mut q.state.lock(), now, true).unwrap();
            assert_eq!(claim.key, compute_key(id as u64, false));
            q.complete(claim.key, Some(id), now);
        }
        assert!(q.reap(later).is_empty());
        assert!(q.try_claim(&mut q.state.lock(), later, true).is_none());
        q.recorded_links = SharedBudget::new();
        let claim = q.try_claim(&mut q.state.lock(), later, true).unwrap();
        assert_eq!(claim.key, graphics);
        q.complete(claim.key, None, later);
        let urgent = compute_key(RETAINED_RESULTS as u64, false);
        assert!(q.promote(&urgent, Priority::Requested, None, later));
        let claim = q.try_claim(&mut q.state.lock(), later, true).unwrap();
        assert_eq!(claim.key, urgent);
        assert!(!claim.retained);
        q.complete(claim.key, Some(42), later);
        assert!(matches!(q.take(&urgent, Duration::ZERO), Take::Ready(42, _)));
        assert!(matches!(q.take(&compute_key(0, false), Duration::ZERO), Take::Ready(0, _)));
        q.close();
        assert_eq!(q.reap(later).len(), RETAINED_RESULTS - 1);
        assert_eq!(q.state.lock().retained_count, [0; 2]);
        assert_eq!(q.state.lock().retained_bytes, [0; 2]);
    }

    #[test]
    fn compute_census_distinguishes_new_forms_from_missed_recordings() {
        let mut stats = ComputeStats::default();
        let exact = compute_key(1, false);
        let Key::Pipeline(v) = &exact else { unreachable!() };
        stats.seed(None, v.as_ref().clone());
        let now = Instant::now();
        let made = Duration::from_millis(4);
        stats.hinted.insert(exact.clone(), now);
        let dispatch = (1, false, [32, 1, 1], 0x90, 0, false);
        stats.inline(&exact, dispatch, now, made, true);
        assert_eq!(stats.key_mismatch, 0);
        let mut changed = dispatch;
        changed.4 = 1;
        stats.inline(&exact, changed, now, made, false);
        stats.inline(&compute_key(2, false), dispatch, now, made, false);
        stats.inline(&compute_key(1, true), dispatch, now, made, false);
        let mut other = v.as_ref().clone();
        let Variant::Cs { wave64, .. } = &mut other else { unreachable!() };
        *wave64 = true;
        stats.inline(&Key::Pipeline(Arc::new(other)), dispatch, now, made, false);
        assert_eq!((stats.new_program, stats.new_shape, stats.new_variant, stats.recorded), (1, 1, 1, 2));
        assert_eq!((stats.queued, stats.key_mismatch, stats.hinted_inline, stats.late_hint), (1, 1, 1, 1));
        assert_eq!(stats.inline_time, made * 5);
    }

    #[test]
    fn boot_seeds_each_exact_state_and_activation_releases_the_other_pair() {
        let q = PipelineQueue::new(Limits::new(3, 2));
        let recipe = |ps, format| Variant::Gfx {
            vs: 1, ps, vclasses: vec![], pclasses: vec![], vs_wave64: true,
            base_instance: None, batched: false,
            desc: ::native::exec::GfxDesc {
                colors: [format; 8], depth: vk::Format::UNDEFINED, blend: [0; 8],
                masks: [15; 8], topology_class: 2, depth_clamp: false, rect: false,
            },
            ps_state: crate::native_rt::draws::PsState {
                inputs: vec![], input_addr: 0, mrt: [(0, 0); 8], early: false,
                early_ok: true, wave64: false,
            },
        };
        let a = recipe(Some(2), vk::Format::R8G8B8A8_UNORM);
        let b = recipe(Some(2), vk::Format::R16G16B16A16_SFLOAT);
        let depth = recipe(None, vk::Format::UNDEFINED);
        let other = recipe(Some(3), vk::Format::R8G8B8A8_UNORM);
        let mut stats = GraphicsStats::default();
        let last = HashSet::from([1, 2]);
        let rows = vec![a.clone(), b.clone(), depth.clone(), other.clone()];
        assert_eq!(stats.seed(Some(&q), rows, Some(&last)), 3);
        for v in [a, b, depth] {
            let key = Key::Pipeline(Arc::new(v.clone()));
            assert!(q.contains(&key));
            assert_eq!(stats.previous.get(&v), Some(&super::super::graphics_hash(&v)));
        }
        let key = Key::Pipeline(Arc::new(other));
        assert!(!q.contains(&key));
        let now = Instant::now();
        assert!(q.record(key.clone(), Job::Saved, 1, Priority::Predicted(Some(now)), now));
        let claim = q.try_claim(&mut q.state.lock(), now, true).unwrap();
        assert_eq!(claim.key, key);
        assert!(matches!(claim.job, Job::Saved));
        q.complete(key, None, now);
        q.close();
    }

    #[test]
    fn recorded_graphics_outlive_forecasts_without_consuming_live_slots() {
        let q = TestQueue::new(limits(3));
        let now = Instant::now();
        let later = now + Duration::from_secs(90);
        // More than the prediction credits, queued jobs and result slots combined.
        for key in 0..128 {
            assert!(q.record(key, key, 1, Priority::Recorded, now));
        }
        assert!(!q.record(127, 0, 1, Priority::Predicted(Some(now)), now));
        assert!(q.promote(&126, Priority::Pending(3), Some(now + Duration::from_secs(5)), now));
        let urgent = next(&q, now, false).unwrap();
        assert_eq!(urgent.key, 126);
        q.complete(126, Some(126), now);
        for key in std::iter::once(127).chain(0..126) {
            let claim = next(&q, now, true).unwrap();
            assert_eq!((claim.key, claim.job), (key, key));
            assert!(claim.retained);
            q.complete(key, Some(key), now);
        }
        assert!(q.reap(later).is_empty());
        assert!(q.offer(200, 200, 5, Priority::Pending(7), None, later, 0));
        assert_eq!(next(&q, later, false).unwrap().key, 200);
        q.complete(200, Some(200), later);
        assert!(matches!(q.take(&200, Duration::ZERO), Take::Ready(200, _)));
        for key in 0..128 {
            assert!(q.is_ready(&key, later));
            let Take::Ready(value, trace) = q.take(&key, Duration::ZERO) else { panic!() };
            assert_eq!((value, trace.by), (key, 2));
            assert!(!q.contains(&key));
        }
        assert_eq!(q.state.lock().retained_bytes, [0; 2]);
    }

    #[test]
    fn full_recorded_budget_keeps_demand_moving_and_releases_cancelled_results() {
        let q = TestQueue::new(Limits { bytes: RETAINED_BYTES, ..limits(3) });
        let now = Instant::now();
        assert!(q.record(1, 1, RETAINED_BYTES, Priority::Recorded, now));
        assert!(q.record(2, 2, 1, Priority::Recorded, now));
        assert!(q.record(3, 3, 1, Priority::Recorded, now));
        assert_eq!(next(&q, now, true).unwrap().key, 1);
        // Even a running retained job must leave all three live slots available.
        for key in 4..=6 {
            assert!(q.offer(key, key, 1, Priority::Pending(key as u64), None, now, 0));
        }
        for key in 4..=6 {
            assert_eq!(next(&q, now, false).unwrap().key, key);
            q.complete(key, None, now);
        }
        q.complete(1, Some(1), now);
        assert!(next(&q, now, true).is_none());
        let expires = now + Duration::from_secs(2);
        assert!(q.promote(&3, Priority::Pending(1), Some(expires), now));
        let live = next(&q, now, false).unwrap();
        assert_eq!(live.key, 3);
        assert!(!live.retained);
        q.complete(3, Some(3), now);
        assert!(q.is_ready(&3, now));
        assert_eq!(q.reap(expires), [3]);
        q.cancel(&1);
        assert_eq!(q.reap(now), [1]);
        assert_eq!(next(&q, now, true).unwrap().key, 2);
        q.close();
        q.complete(2, Some(2), now);
        assert_eq!(q.reap(now), [2]);
        assert_eq!(q.state.lock().retained_bytes, [0; 2]);
    }

    #[test]
    fn abandoned_recorded_links_stay_charged_but_do_not_block_live_builds() {
        let mut q = TestQueue::new(limits(3));
        q.recorded_links = SharedBudget::with_limit(2);
        let now = Instant::now();
        let used = q.recorded_links.reserve().unwrap();
        drop(q.recorded_links.reserve().unwrap());
        assert!(q.recorded_links.reserve().is_none());
        assert!(q.record(1, 1, 1, Priority::Recorded, now));
        assert!(next(&q, now, true).is_none());
        assert!(q.offer(2, 2, 1, Priority::Pending(0), None, now, 0));
        assert_eq!(next(&q, now, false).unwrap().key, 2);
        q.complete(2, None, now);
        assert!(used.mark_used());
        assert_eq!(next(&q, now, true).unwrap().key, 1);
        q.complete(1, None, now);
    }

    #[test]
    fn queued_or_failed_recorded_recipe_leaves_the_inline_path_open() {
        let q = TestQueue::new(limits(2));
        let now = Instant::now();
        assert!(q.record(1, 1, 1, Priority::Recorded, now));
        assert!(matches!(q.take(&1, Duration::ZERO), Take::Queued(_)));
        assert!(!q.contains(&1));
        assert!(q.record(1, 1, 1, Priority::Recorded, now));
        assert_eq!(next(&q, now, true).unwrap().key, 1);
        q.complete(1, None, now);
        assert!(matches!(q.take(&1, Duration::ZERO), Take::Miss));
        assert_eq!(q.state.lock().retained_bytes, [0; 2]);
        assert!(!TestQueue::new(limits(1)).record(2, 2, 1, Priority::Recorded, now));
    }

    #[test]
    fn pending_then_least_slack_then_optional() {
        let q = TestQueue::new(limits(6));
        let now = Instant::now();
        let near = Priority::predicted(now + Duration::from_millis(8), Duration::from_millis(2));
        let far_but_slow =
            Priority::predicted(now + Duration::from_millis(12), Duration::from_millis(10));
        assert!(q.offer(1, 1, 1, near, None, now, 2));
        assert!(q.offer(2, 2, 1, far_but_slow, None, now, 2));
        assert!(q.offer(3, 3, 1, Priority::Pending(5), None, now, 1));
        assert_eq!(next(&q, now, true).unwrap().key, 3);
        q.complete(3, None, now);
        assert!(q.offer(4, 4, 1, Priority::Optional, None, now, 3));
        assert_eq!(next(&q, now, true).unwrap().key, 2);
        q.complete(2, None, now);
        assert_eq!(next(&q, now, true).unwrap().key, 1);
        q.complete(1, None, now);
        assert_eq!(next(&q, now, true).unwrap().key, 4);
        q.complete(4, None, now);
    }

    #[test]
    fn bounds_preserve_demand_on_small_and_large_pools() {
        assert_eq!(Limits::new(12, 10).workers, 6);
        assert_eq!(Limits::new(12, 10).speculative, 4);
        assert_eq!(Limits::new(2, 10).speculative, 1);
        let now = Instant::now();
        let q = TestQueue::new(limits(1));
        assert!(!q.offer(1, 1, 1, Priority::Optional, None, now, 3));
        assert!(q.offer(2, 2, 5, Priority::Pending(1), None, now, 1));
        let claim = next(&q, now, false).unwrap();
        assert_eq!(claim.key, 2);
        assert!(!q.offer(3, 3, 1, Priority::Pending(2), None, now, 1));
        q.complete(2, Some(2), now);
        assert!(!q.offer(3, 3, 1, Priority::Pending(2), None, now, 1));
        assert!(matches!(q.take(&2, Duration::ZERO), Take::Ready(2, _)));
        assert!(q.offer(3, 3, 1, Priority::Pending(2), None, now, 1));

        let q = TestQueue::new(limits(6));
        for key in 1..=2 {
            assert!(q.offer(key, key, 1, Priority::Optional, None, now, 3));
            assert_eq!(next(&q, now, true).unwrap().key, key);
            q.complete(key, Some(key), now);
        }
        assert!(q.offer(3, 3, 1, Priority::Optional, None, now, 3));
        assert!(next(&q, now, true).is_none());
        assert!(q.offer(4, 4, 1, Priority::Pending(1), None, now, 1));
        assert_eq!(next(&q, now, false).unwrap().key, 4);
        q.complete(4, None, now);
        q.close();
        assert_eq!(q.reap(now).len(), 2);
        assert!(q.claim(true).is_none());
    }

    #[test]
    fn stale_then_optional_are_shed_and_cancelled_results_reap() {
        let q = TestQueue::new(limits(6));
        let now = Instant::now();
        let later = now + Duration::from_millis(10);
        assert!(q.offer(1, 1, 2, Priority::Optional, Some(later), now, 3));
        assert!(q.offer(2, 2, 2, Priority::Optional, None, now, 3));
        assert!(q.offer(
            3,
            3,
            1,
            Priority::predicted(later, Duration::ZERO),
            None,
            now,
            2
        ));
        assert!(q.offer(4, 4, 4, Priority::Pending(1), None, later, 1));
        assert!(matches!(q.take(&1, Duration::ZERO), Take::Miss));
        assert!(matches!(q.take(&2, Duration::ZERO), Take::Miss));
        let claim = next(&q, later, true).unwrap();
        assert_eq!(claim.key, 4);
        q.cancel(&4);
        assert!(matches!(q.take(&4, Duration::ZERO), Take::Miss));
        q.complete(claim.key, Some(4), later);
        assert_eq!(q.reap(later), [4]);
        assert!(matches!(q.take(&3, Duration::ZERO), Take::Queued(_)));
        assert!(next(&q, later, true).is_none());
    }

    #[test]
    fn spent_prediction_credits_never_block_submitted_or_requested_links() {
        let budget = SharedBudget::new();
        let mut charges: Vec<_> = (0..64).map(|_| budget.reserve().unwrap()).collect();
        assert!(budget.reserve().is_none());
        for p in [Priority::Optional, Priority::Predicted(Some(Instant::now()))] {
            assert!(!budget.permits(true, true, p));
            assert!(budget.for_link(true, p).unwrap().reserve().is_none());
            assert!(budget.permits(true, false, p));
            assert!(budget.permits(false, true, p));
            assert!(budget.for_link(false, p).is_none());
        }
        for p in [Priority::Pending(42), Priority::Requested] {
            assert!(budget.permits(true, true, p));
            assert!(budget.for_link(true, p).is_none());
        }
        charges.pop().unwrap().mark_used();
        assert!(budget.permits(true, true, Priority::Optional));
        assert!(budget.reserve().is_some());
    }

    #[test]
    fn promoted_links_use_the_claim_priority_and_keep_an_urgent_worker_free() {
        let q = TestQueue::new(limits(2));
        let now = Instant::now();
        let budget = SharedBudget::new();
        let prediction = Priority::Predicted(Some(now));
        assert!(q.offer(1, 1, 1, prediction, None, now, 2));
        assert!(q.offer(2, 2, 1, Priority::Optional, None, now, 3));
        assert!(q.promote(&2, Priority::Requested, None, now));
        assert!(next(&q, now, false).is_none());
        let variant = next(&q, now, true).unwrap();
        assert_eq!((variant.key, variant.priority), (2, Priority::Requested));
        assert!(budget.for_link(true, variant.priority).is_none());
        assert!(next(&q, now, true).is_none());
        assert!(q.promote(&1, Priority::Pending(7), None, now));
        let urgent = next(&q, now, false).unwrap();
        assert_eq!((urgent.key, urgent.priority), (1, Priority::Pending(7)));
        assert!(budget.for_link(true, urgent.priority).is_none());
        q.complete(urgent.key, Some(1), now);
        q.complete(variant.key, Some(2), now);
        assert!(matches!(q.take(&1, Duration::ZERO), Take::Ready(1, _)));
        assert!(matches!(q.take(&2, Duration::ZERO), Take::Ready(2, _)));
    }

    #[test]
    fn late_claim_is_reaped_and_unchanged_hit_keeps_its_trace() {
        let q = TestQueue::new(limits(3));
        let now = Instant::now();
        assert!(q.offer(1, 1, 1, Priority::Optional, None, now, 2));
        assert!(q.contains(&1));
        assert!(q.promote(&1, Priority::Pending(1), None, now));
        assert_eq!(next(&q, now, false).unwrap().key, 1);
        assert!(matches!(q.take(&1, Duration::ZERO), Take::Miss));
        q.complete(1, Some(8), now);
        assert!(!q.is_ready(&1, now));
        assert_eq!(q.reap(now), [8]);
        assert!(!q.contains(&1));
        assert!(q.offer(1, 2, 1, Priority::Pending(2), None, now, 0));
        let claim = next(&q, now, false).unwrap();
        q.complete(claim.key, Some(9), now);
        assert!(q.is_ready(&1, now));
        let Take::Ready(9, trace) = q.take(&1, Duration::ZERO) else { panic!() };
        assert_eq!((trace.admitted, trace.claimed, trace.ready), (now, Some(now), Some(now)));
        assert!(q.reap(now).is_empty());
    }

    #[test]
    fn promotion_racing_a_claim_never_queues_a_second_build() {
        let q = TestQueue::new(limits(6));
        let now = Instant::now();
        assert!(q.offer(1, 1, 1, Priority::Optional, None, now, 2));
        std::thread::scope(|threads| {
            let claiming = threads.spawn(|| next(&q, now, true).unwrap());
            assert!(q.promote(&1, Priority::Pending(0), None, now));
            assert!(!q.offer(1, 7, 1, Priority::Pending(0), None, now, 1));
            let claim = claiming.join().unwrap();
            assert_eq!(claim.job, 1);
            assert!(claim.trace.claimed.is_some());
            assert!(next(&q, now, true).is_none());
            q.complete(claim.key, Some(1), now);
        });
        assert!(matches!(q.take(&1, Duration::ZERO), Take::Ready(1, _)));
    }

    fn program(stage: u8, word: u32) -> Program {
        let words = [word, 0xBF81_0000];
        Program::Saved(Arc::new(
            crate::native_rt::shadow::make_prog(stage, 0, &words, Some(false))
                .unwrap()
                .0,
        ))
    }

    fn device(libraries: bool) -> DeviceScope {
        DeviceScope {
            device: vk::Device::null(),
            heap_layout: vk::DescriptorSetLayout::null(),
            partitioned: false,
            libraries,
            draw_params: true,
            subgroup_size: 32,
            max_reconv: false,
            groups: GroupLimits {
                dimensions: [1024, 1024, 64],
                invocations: 512,
            },
            translator: rdna::SOURCE_HASH,
        }
    }

    #[test]
    fn exact_result_rechecks_code_settings_classes_and_device() {
        let program = program(0, 0xBF80_0000);
        let spec = program.get().spec.clone();
        let id = program.get().id;
        let recipe = Variant::Cs {
            prog: id,
            local: [32, 1, 1],
            wave64: false,
            rsrc2: 0x90,
            classes: vec![(0, rdna::translate::NumClass::Uint)],
            batched: false,
        };
        let inputs = Inputs {
            first: Stage { program, spec },
            pixel: None,
            desc: None,
        };
        let completed = Completion {
            recipe: Arc::new(recipe.clone()),
            inputs: Box::new(inputs.clone()),
            scope: device(true),
            out: PreOut::Cs(Err("no driver in this test".into())),
            shared: None,
        };
        assert!(completed.matches(&recipe, &inputs, device(true)));
        assert!(!completed.matches(&recipe, &inputs, device(false)));
        let mut changed = recipe.clone();
        let Variant::Cs { classes, .. } = &mut changed else {
            unreachable!()
        };
        classes[0].1 = rdna::translate::NumClass::Sint;
        assert!(!completed.matches(&changed, &inputs, device(true)));
        let mut translated = inputs.clone();
        translated.first.spec.lean_loads = !translated.first.spec.lean_loads;
        assert!(!completed.matches(&recipe, &translated, device(true)));
        let mut reloaded = inputs;
        reloaded.first.program = self::program(0, 0xBF80_0001);
        assert!(!completed.matches(&recipe, &reloaded, device(true)));
        assert!(device(false).groups.permits([32, 16, 1]));
        assert!(!device(false).groups.permits([32, 16, 2]));
        assert!(!device(false).groups.permits([0, 16, 2]));
    }

    #[test]
    fn graphics_same_stages_changed_format_or_pixel_state_do_not_match() {
        let vs = program(2, 0xBF80_0000);
        let ps = program(1, 0xBF80_0000);
        let desc = ::native::exec::GfxDesc {
            colors: [vk::Format::R8G8B8A8_UNORM; 8],
            depth: vk::Format::UNDEFINED,
            blend: [0; 8],
            masks: [15; 8],
            topology_class: 2,
            depth_clamp: false,
            rect: false,
        };
        let inputs = Inputs {
            first: Stage {
                spec: vs.get().spec.clone(),
                program: vs,
            },
            pixel: Some(Stage {
                spec: ps.get().spec.clone(),
                program: ps,
            }),
            desc: Some(desc),
        };
        let mut changed = inputs.clone();
        changed.desc.as_mut().unwrap().colors[0] = vk::Format::R16G16B16A16_SFLOAT;
        assert!(!inputs.matches(&changed));
        changed.desc = inputs.desc;
        let spec = &mut changed.pixel.as_mut().unwrap().spec;
        spec.wave64 = !spec.wave64;
        assert!(!inputs.matches(&changed));
        assert!(inputs.matches(&inputs));
    }
}
