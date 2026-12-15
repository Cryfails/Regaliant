//! Bounded admission and publication for the executor's existing pipeline workers.

use super::{PreOut, Prog};
use crate::native_rt::prep::{self, Seed, Variant};
use ash::vk;
use parking_lot::{Condvar, Mutex};
use rdna::translate::Spec;
use std::collections::HashMap;
use std::hash::Hash;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Priority {
    Pending(u64),
    // A real draw requested this variant and can use its general form meanwhile.
    Requested,
    Predicted(Option<Instant>),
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
        matches!(self, Self::Predicted(_) | Self::Optional)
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
    bytes: usize,
    speculative: usize,
    order: u64,
    closed: bool,
}

pub(super) struct Queue<K, J, T> {
    limits: Limits,
    state: Mutex<State<K, J, T>>,
    work: Condvar,
    changed: Condvar,
}

pub(super) struct Claim<K, J> {
    pub(super) key: K,
    pub(super) job: J,
    priority: Priority,
    pub(super) trace: Trace,
}

pub(super) enum Take<T> {
    Ready(T, Trace),
    Queued(Trace),
    Miss,
}

impl<K: Clone + Eq + Hash, J, T> Queue<K, J, T> {
    pub(super) fn new(limits: Limits) -> Self {
        Self {
            limits,
            state: Mutex::new(State {
                queued: HashMap::new(),
                running: HashMap::new(),
                ready: HashMap::new(),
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
        if found {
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
            if !priority.background() && !entry.cancelled {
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
        if s.queued.len() + s.running.len() >= self.limits.jobs
            || bytes > self.limits.bytes - s.bytes
        {
            let meets_limit = |count, released| {
                s.queued.len() + s.running.len() - count < self.limits.jobs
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
        let reserved = s.running.len() + s.ready.len();
        if s.closed || reserved >= self.limits.results {
            return None;
        }
        let allow_speculative = allow_background
            && s.speculative < self.limits.speculative
            && reserved < self.limits.results - self.limits.reserved_results;
        let key = s
            .queued
            .iter()
            .filter(|(_, e)| !e.stale(now) && (!e.priority.background() || allow_speculative))
            .min_by_key(|(_, e)| e.rank())
            .map(|(key, _)| key.clone())?;
        let mut entry = s.queued.remove(&key)?;
        let background = entry.priority.background();
        s.speculative += background as usize;
        entry.trace.claimed = Some(now);
        s.running.insert(
            key.clone(),
            Running {
                bytes: entry.bytes,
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
            s.ready.insert(
                key,
                Ready {
                    value,
                    bytes: running.bytes,
                    expires: running.expires,
                    cancelled,
                    trace: running.trace,
                },
            );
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
    }

    pub(super) fn is_ready(&self, key: &K, now: Instant) -> bool {
        self.state
            .lock()
            .ready
            .get(key)
            .is_some_and(|entry| !entry.cancelled && entry.expires.is_none_or(|until| now < until))
    }

    pub(super) fn cancel(&self, key: &K) {
        let mut s = self.state.lock();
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
        if !results.is_empty() {
            self.work.notify_all();
        }
        results
    }

    /// The owner closes, joins its existing workers, and reaps before the device is dropped.
    pub(super) fn close(&self) {
        let mut s = self.state.lock();
        s.closed = true;
        let queued = std::mem::take(&mut s.queued);
        s.bytes -= queued.values().map(|entry| entry.bytes).sum::<usize>();
        self.work.notify_all();
        self.changed.notify_all();
        drop(s);
        drop(queued);
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Key {
    Pipeline(Arc<Variant>),
    Library(Seed),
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
pub(super) struct SharedBudget(Arc<AtomicUsize>);

impl SharedBudget {
    pub(super) fn new() -> Self {
        Self(Arc::new(AtomicUsize::new(0)))
    }

    fn for_link(&self, libraries: bool, priority: Priority) -> Option<&Self> {
        (libraries && priority.prediction()).then_some(self)
    }

    fn permits(&self, libraries: bool, graphics: bool, priority: Priority) -> bool {
        !graphics || self.for_link(libraries, priority).is_none_or(|b| b.0.load(Ordering::Relaxed) < 64)
    }

    fn reserve(&self) -> Option<Self> {
        self.0
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                (used < 64).then_some(used + 1)
            })
            .ok()?;
        Some(self.clone())
    }

    pub(super) fn mark_used(self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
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

/// The only pool used for readiness. The lister supplies the Vulkan factory and drains unused
/// outputs before that executor and its device go away.
pub(super) struct Workers {
    pub(super) queue: Arc<PipelineQueue>,
    scope: DeviceScope,
    threads: Vec<std::thread::JoinHandle<()>>,
    background: Arc<Mutex<HashMap<Key, usize>>>,
    raised: AtomicUsize,
    shared: SharedBudget,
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
                        let budget = shared.for_link(scope.libraries, claim.priority);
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
        Self {
            queue,
            scope,
            threads,
            background,
            raised: AtomicUsize::new(0),
            shared,
        }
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
        self.queue.state.lock().ready.values().filter(|e| e.trace.by == 2).count()
    }

    /// Copy only identities for the existing memory census. No driver calls or
    /// shader registry lookups while the queue is locked.
    pub(super) fn handles(&self) -> Vec<(Arc<Variant>, u64, bool)> {
        use ash::vk::Handle;
        self.queue.state.lock().ready.values().filter_map(|entry| {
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
        let expires = need
            .unwrap_or(now)
            .max(now)
            .checked_add(Duration::from_secs(5));
        self.offer(key, job, priority, expires, 2)
    }

    pub(super) fn take(
        &self,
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
                        return Take::Ready(result.into_output(), trace);
                    }
                }
                result.discard(ex);
                Take::Miss
            }
            Take::Queued(trace) => Take::Queued(trace),
            Take::Miss => Take::Miss,
        }
    }

    pub(super) fn reap(&self, ex: &::native::exec::Exec, now: Instant) {
        for result in self.queue.reap(now) {
            result.discard(ex);
        }
    }

    pub(super) fn shutdown(mut self, ex: &::native::exec::Exec) {
        self.join();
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
            crate::native_rt::shadow::make_prog(stage, 0, &words)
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
