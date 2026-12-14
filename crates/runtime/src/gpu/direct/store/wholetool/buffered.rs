//! Bounded whole compute preparation. Keep stages private until every refusal
//! has been resolved. DS_WHOLE_COMPUTE_PIPELINE=0 selects the legacy path.
use super::super::{
    atomic_write,
    compute::{Lowered, Refusal},
    computevk,
    shared::{self, Added, Kind, SharedRoot},
    tool::Folder,
};
use crate::gpu::{
    native_frame::issue::allwhy::what_if::translation_seal::Adopted, native_pass::direct::device::Device, vk::Ctx,
};
use std::collections::{HashSet, VecDeque};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::{Condvar, Mutex, MutexGuard, mpsc::sync_channel};
use std::time::{Duration, Instant};

pub(super) type Translation = (Result<Lowered, Refusal>, Option<Adopted>);

const DRIVER_MIB_ENV: &str = "DS_WHOLE_COMPUTE_DRIVER_MIB";
const MIB: usize = 1024 * 1024;

pub(super) fn enabled(value: Result<&str, &std::env::VarError>) -> bool {
    matches!(value, Err(std::env::VarError::NotPresent) | Ok("1"))
}

pub(super) fn limits(
    translator_override: Option<usize>,
    driver_override: Option<usize>,
) -> Result<(usize, usize, Option<NonZeroUsize>), String> {
    let host_threads = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let budget = std::env::var(DRIVER_MIB_ENV);
    choose_limits(translator_override, driver_override, host_threads, budget.as_deref())
}

fn choose_limits(
    translator_override: Option<usize>,
    driver_override: Option<usize>,
    host_threads: usize,
    budget: Result<&str, &std::env::VarError>,
) -> Result<(usize, usize, Option<NonZeroUsize>), String> {
    let scaled_drivers = (host_threads / 2).clamp(1, 8);
    let (default_translators, default_drivers) = if host_threads >= 24 {
        (16, 16)
    } else {
        (super::DEFAULT_THREADS, scaled_drivers)
    };
    let translators = translator_override.unwrap_or(default_translators);
    let drivers = driver_override.unwrap_or(default_drivers).min(translators).max(1);
    // Keep the host-scaled default active SPIR-V budget of at most 24 MiB.
    // This proxies compile cost. A single oversized module may still run alone.
    let budget = match budget {
        Ok(value) => value.parse::<usize>().ok()
            .and_then(|mib| mib.checked_mul(MIB))
            .ok_or_else(|| format!("{DRIVER_MIB_ENV} must be a nonnegative whole MiB count that fits in memory size"))?,
        Err(std::env::VarError::NotPresent) => scaled_drivers * 3 * MIB,
        Err(e) => return Err(format!("{DRIVER_MIB_ENV}: {e}")),
    };
    Ok((translators, drivers, NonZeroUsize::new(budget)))
}

/// A stage stays private until the stop barrier. Abandon it on any ordinary
/// failure, including a later stop error. None means the key was already present.
pub(super) struct Stage(Option<PathBuf>);

impl Drop for Stage {
    fn drop(&mut self) {
        if let Some(dir) = &self.0 {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

impl Stage {
    pub(super) fn publish(mut self, root: &SharedRoot, key: u64) -> Result<Added, String> {
        let Some(dir) = &self.0 else { return Ok(Added::Already) };
        let added = shared::publish_entry(root, key, dir, Kind::Compute)?;
        self.0 = None;
        Ok(added)
    }
}

/// The preparation half of sharedtool::publish_compute. Keep its existing
/// stage layout, binary verification, reuse checks and error text.
pub(super) fn stage(
    c: &Ctx,
    d: &Device,
    root: &SharedRoot,
    key: u64,
    lowered: &Lowered,
    receipt: Option<&Adopted>,
) -> Result<Stage, String> {
    if root.has_entry(key) {
        return Ok(Stage(None));
    }
    let dir = root.new_stage(key)?;
    let pending = Stage(Some(dir.clone()));
    let folder = Folder { dir, identity: root.identity().to_owned() };
    let record = lowered.program.encode()?;
    atomic_write(&folder.dir.join(format!("{key:016x}.a7cp")), &record).map_err(|e| e.to_string())?;
    drop(record);
    computevk::make_binary(c, d, &folder, lowered, receipt).map_err(|r| format!("{} {}", r.name, r.detail))?;
    Ok(pending)
}

const REPORT_EVERY: Duration = Duration::from_secs(30);

type SpirvFingerprint = (u64, usize);

struct Job<P> {
    index: usize,
    key: u64,
    payload: P,
    bytes: usize,
    fingerprint: Option<SpirvFingerprint>,
}

struct DriverState<P> {
    pending: VecDeque<Job<P>>,
    accepting: bool,
    panicked: bool,
    active: usize,
    active_fingerprints: HashSet<SpirvFingerprint>,
    spirv_bytes: usize,
    peak_bytes: usize,
    completed: usize,
    report_at: Option<Instant>,
}

struct DriverQueue<P> {
    capacity: usize,
    budget: Option<NonZeroUsize>,
    state: Mutex<DriverState<P>>,
    work: Condvar,
    progress: Condvar,
}

impl<P> DriverQueue<P> {
    fn new(capacity: usize, budget: Option<NonZeroUsize>) -> Self {
        Self {
            capacity,
            budget,
            state: Mutex::new(DriverState {
                pending: VecDeque::with_capacity(capacity),
                accepting: true,
                panicked: false,
                active: 0,
                active_fingerprints: HashSet::new(),
                spirv_bytes: 0,
                peak_bytes: 0,
                completed: 0,
                report_at: budget.map(|_| Instant::now() + REPORT_EVERY),
            }),
            work: Condvar::new(),
            progress: Condvar::new(),
        }
    }

    fn take(&self) -> Option<(Job<P>, Running<'_, P>)> {
        let mut state = self.state.lock().unwrap();
        while !state.panicked {
            // Scan in queue order for work that fits and has no matching active
            // module. A later take starts at the front again. The hash is only a
            // scheduling hint. Preparation still checks the exact reuse witnesses.
            let ready = state.pending.iter().position(|job| {
                self.budget.is_none_or(|budget| {
                    state.active == 0 || budget.get().checked_sub(state.spirv_bytes)
                        .is_some_and(|available| job.bytes <= available)
                }) && job.fingerprint.is_none_or(|fingerprint| !state.active_fingerprints.contains(&fingerprint))
            });
            if let Some(index) = ready {
                let job = state.pending.remove(index).unwrap();
                state.active += 1;
                if let Some(fingerprint) = job.fingerprint {
                    state.active_fingerprints.insert(fingerprint);
                }
                state.spirv_bytes += job.bytes;
                state.peak_bytes = state.peak_bytes.max(state.spirv_bytes);
                self.progress.notify_one();
                if state.pending.is_empty() && !state.accepting {
                    self.work.notify_all();
                } else if !state.pending.is_empty() {
                    self.work.notify_one();
                }
                let running = Running { queue: self, bytes: job.bytes, fingerprint: job.fingerprint };
                return Some((job, running));
            }
            if state.pending.is_empty() && !state.accepting {
                return None;
            }
            state = self.work.wait(state).unwrap();
        }
        None
    }

    fn report(&self, state: &DriverState<P>) {
        if let Some(budget) = self.budget {
            println!("A7 WHOLE_COMPUTE_DRIVER budget_bytes={budget} completed={} queued={} active={} active_spirv_bytes={} peak_spirv_bytes={}",
                state.completed, state.pending.len(), state.active, state.spirv_bytes, state.peak_bytes);
        }
    }

    fn report_if_due(&self, state: &mut DriverState<P>) {
        if let Some(at) = state.report_at {
            let now = Instant::now();
            if now >= at {
                self.report(state);
                state.report_at = Some(now + REPORT_EVERY);
            }
        }
    }

    fn wait_for_progress<'a>(&self, state: MutexGuard<'a, DriverState<P>>) -> MutexGuard<'a, DriverState<P>> {
        if let Some(at) = state.report_at {
            self.progress.wait_timeout(state, at.saturating_duration_since(Instant::now())).unwrap().0
        } else {
            self.progress.wait(state).unwrap()
        }
    }

    fn wait_until_done(&self) {
        let mut state = self.state.lock().unwrap();
        while !state.panicked && (!state.pending.is_empty() || state.active != 0) {
            self.report_if_due(&mut state);
            state = self.wait_for_progress(state);
        }
        self.report(&state);
    }
}

/// Drop closes submission even if selection fails before reaching the stop barrier.
struct DriverInput<'a, P>(&'a DriverQueue<P>);

impl<P> DriverInput<'_, P> {
    fn send(&self, job: Job<P>) {
        let queue = self.0;
        let mut state = queue.state.lock().unwrap();
        while state.pending.len() == queue.capacity && !state.panicked {
            queue.report_if_due(&mut state);
            state = queue.wait_for_progress(state);
        }
        if state.panicked {
            drop(state);
            panic!("driver worker panicked");
        }
        queue.report_if_due(&mut state);
        state.pending.push_back(job);
        queue.work.notify_one();
    }
}

impl<P> Drop for DriverInput<'_, P> {
    fn drop(&mut self) {
        self.0.state.lock().unwrap().accepting = false;
        self.0.work.notify_all();
    }
}

struct Running<'a, P> {
    queue: &'a DriverQueue<P>,
    bytes: usize,
    fingerprint: Option<SpirvFingerprint>,
}

impl<P> Drop for Running<'_, P> {
    fn drop(&mut self) {
        let queue = self.queue;
        let mut state = queue.state.lock().unwrap();
        state.active -= 1;
        if let Some(fingerprint) = self.fingerprint {
            state.active_fingerprints.remove(&fingerprint);
        }
        state.spirv_bytes -= self.bytes;
        if std::thread::panicking() {
            state.panicked = true;
            queue.work.notify_all();
            queue.progress.notify_one();
        } else {
            state.completed += 1;
            if !state.pending.is_empty() {
                queue.work.notify_one();
            }
            if !state.accepting {
                queue.progress.notify_one();
            }
        }
    }
}

/// Each translator owns a stripe and one mailbox. Receiving in input order
/// needs no reorder buffer and cannot block a missing index behind later work.
/// Only the coordinator selects keys and notes refusals. Between mailboxes,
/// workers and coordinator at most 2 * translators + 2 * drivers + 1 large
/// records are live. Only stage paths and errors accumulate across the set.
pub(super) fn pipeline<T: Sync, L: Send, P: Send, S: Send>(
    items: &[T],
    translators: usize,
    drivers: usize,
    budget: Option<NonZeroUsize>,
    lower: impl Fn(&T) -> L + Sync,
    mut select: impl FnMut(&T, L) -> Result<Option<(u64, P)>, String>,
    spirv_info: impl Fn(&P) -> (usize, Option<u64>),
    prepare: impl Fn(u64, P) -> Result<S, String> + Sync,
) -> Result<Vec<(u64, Result<S, String>)>, String> {
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let translators = translators.clamp(1, items.len());
    let drivers = drivers.clamp(1, items.len());
    let queue = DriverQueue::new(drivers, budget);
    let budget_bytes = budget.map_or(0, NonZeroUsize::get);
    println!("A7 WHOLE_COMPUTE_DRIVER budget_bytes={budget_bytes} workers={drivers} inputs={} translators={translators}", items.len());
    std::thread::scope(|scope| {
        let input = DriverInput(&queue);
        let mut stripes = Vec::with_capacity(translators);
        for start in 0..translators {
            let (send, recv) = sync_channel(1);
            stripes.push(recv);
            let lower = &lower;
            scope.spawn(move || {
                for item in items[start..].iter().step_by(translators) {
                    if send.send(lower(item)).is_err() {
                        break; // A stop failed. The coordinator dropped its receivers.
                    }
                }
            });
        }
        let mut workers = Vec::with_capacity(drivers);
        for _ in 0..drivers {
            let queue = &queue;
            let prepare = &prepare;
            workers.push(scope.spawn(move || {
                let mut done = Vec::new();
                while let Some((Job { index, key, payload, .. }, running)) = queue.take() {
                    let result = prepare(key, payload);
                    drop(running);
                    done.push((index, key, result));
                }
                done
            }));
        }
        for (index, item) in items.iter().enumerate() {
            let output = stripes[index % translators].recv().expect("translator stopped");
            if let Some((key, payload)) = select(item, output)? {
                let (spirv_bytes, hash) = spirv_info(&payload);
                let bytes = budget.map_or(0, |_| spirv_bytes);
                let fingerprint = hash.map(|hash| (hash, spirv_bytes));
                input.send(Job { index, key, payload, bytes, fingerprint });
            }
        }
        drop(input);
        if budget.is_some() {
            queue.wait_until_done();
        }
        let mut done: Vec<_> = workers.into_iter().flat_map(|w| w.join().unwrap()).collect();
        done.sort_unstable_by_key(|&(index, _, _)| index);
        Ok(done.into_iter().map(|(_, key, result)| (key, result)).collect())
    })
}

#[cfg(test)]
mod tests {
    use super::{MIB, choose_limits, enabled, pipeline};
    use std::collections::BTreeSet;
    use std::env::VarError;
    use std::ffi::OsString;
    use std::num::NonZeroUsize;
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering::SeqCst},
        mpsc::channel,
    };
    use std::time::Duration;

    #[test]
    fn pipeline_defaults_on_and_preserves_explicit_selection() {
        assert!(enabled(Err(&VarError::NotPresent)));
        assert!(enabled(Ok("1")));
        assert!(!enabled(Ok("0")));
        assert!(!enabled(Ok("other")));
        assert!(!enabled(Err(&VarError::NotUnicode(OsString::new()))));
    }

    #[test]
    fn limits_use_more_workers_on_capable_hosts_and_keep_the_default_budget() {
        let no_budget = Err(&VarError::NotPresent);
        for (host, translators, drivers, mib) in [
            (1, 12, 1, 3), (5, 12, 2, 6), (16, 12, 8, 24), (23, 12, 8, 24),
            (24, 16, 16, 24), (64, 16, 16, 24),
        ] {
            assert_eq!(
                choose_limits(None, None, host, no_budget),
                Ok((translators, drivers, NonZeroUsize::new(mib * MIB))),
            );
        }
    }

    #[test]
    fn limits_preserve_worker_and_budget_overrides_and_reject_invalid_budgets() {
        let no_budget = Err(&VarError::NotPresent);
        let full_budget = NonZeroUsize::new(24 * MIB);
        assert_eq!(choose_limits(Some(4), None, 24, no_budget), Ok((4, 4, full_budget)));
        assert_eq!(choose_limits(None, Some(8), 24, no_budget), Ok((16, 8, full_budget)));
        assert_eq!(choose_limits(Some(20), Some(20), 24, no_budget), Ok((20, 20, full_budget)));
        assert_eq!(choose_limits(Some(4), Some(9), 2, Ok("32")), Ok((4, 4, NonZeroUsize::new(32 * MIB))));
        assert_eq!(choose_limits(None, Some(9), 2, no_budget), Ok((12, 9, NonZeroUsize::new(3 * MIB))));
        assert_eq!(choose_limits(Some(0), Some(0), 64, Ok("0")), Ok((0, 1, None)));
        assert!(choose_limits(None, None, 24, Ok("-1")).is_err());
        assert!(choose_limits(None, None, 24, Ok(&usize::MAX.to_string())).is_err());
        assert!(choose_limits(None, None, 24, Err(&VarError::NotUnicode(OsString::new()))).is_err());
    }

    #[test]
    fn matches_ordered_selection_refusals_and_first_error() {
        // Unequal duplicates must keep the first payload. Refusals still
        // count on every occurrence. Driver errors don't cancel later keys.
        let records = [(9, 1), (2, 2), (9, 3), (0, 4), (3, 5), (0, 6), (1, 7)];
        let prepare = |key: u64, payload: u32| match key {
            2 | 3 => Err(format!("error {key}")),
            _ => Ok(payload),
        };
        let mut seen = BTreeSet::new();
        let reference: Vec<_> =
            records.iter().copied().filter(|&(k, _)| k != 0 && seen.insert(k)).map(|(k, v)| (k, prepare(k, v))).collect();
        let capable_host = choose_limits(None, None, 24, Err(&VarError::NotPresent)).unwrap();
        for (t, d, budget) in [(0, 0, None), (3, 2, None), capable_host] {
            let mut seen = BTreeSet::new();
            let mut stops = Vec::new();
            let out = pipeline(
                &records,
                t,
                d,
                budget,
                |&r| r,
                |_, (k, v)| {
                    if k == 0 {
                        stops.push(v);
                        Ok(None)
                    } else {
                        Ok(seen.insert(k).then_some((k, v)))
                    }
                },
                |_| (12 * MIB, None),
                prepare,
            )
            .unwrap();
            assert_eq!(out, reference);
            assert_eq!(stops, [4, 6]);
            assert_eq!(out.iter().find_map(|(_, r)| r.as_ref().err()).unwrap(), "error 2");
        }
    }

    #[test]
    fn stop_failure_discards_pending_stages_and_joins_a_full_queue() {
        let records: Vec<u64> = (0..1024).collect();
        let guard = Arc::new(());
        let mut selected = Vec::new();
        let result = pipeline(
            &records,
            4,
            2,
            NonZeroUsize::new(1),
            |&i| i,
            |_, i| {
                selected.push(i);
                if i >= 10 { Err(format!("stop {i}")) } else { Ok(Some((i, i))) }
            },
            |_| (1, None),
            |_, _| Ok(Arc::clone(&guard)),
        );
        assert_eq!(result.unwrap_err(), "stop 10");
        assert_eq!(selected, records[..=10]);
        assert_eq!(Arc::strong_count(&guard), 1);
    }

    #[test]
    fn retained_bytes_are_bounded_including_blocked_senders() {
        const T: usize = 4;
        const D: usize = 2;
        const MAX: usize = 4096;
        struct Payload<'a>(&'a AtomicUsize, Box<[u8]>);
        impl Drop for Payload<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(self.1.len(), SeqCst);
            }
        }
        let (live, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let records: Vec<u64> = (0..1024).collect();
        let result = pipeline(
            &records,
            T,
            D,
            NonZeroUsize::new(MAX),
            |&i| {
                let n = MAX - (i as usize % 16);
                peak.fetch_max(live.fetch_add(n, SeqCst) + n, SeqCst);
                Payload(&live, vec![0; n].into_boxed_slice())
            },
            |&i, p| Ok(Some((i, p))),
            |p| (p.1.len(), None),
            |_, p| {
                std::thread::yield_now();
                Ok(p.1.len())
            },
        )
        .unwrap();
        assert_eq!(result.len(), records.len());
        assert_eq!(live.load(SeqCst), 0);
        assert!((MAX..=(2 * T + 2 * D + 1) * MAX).contains(&peak.load(SeqCst)));
    }

    #[test]
    fn driver_fingerprint_skips_repeats_and_clears_failed_jobs() {
        let records = [(0, (1, 6)), (1, (1, 6)), (2, (1, 4)), (3, (2, 6))];
        for reuse in [true, false] {
            let (started, starts) = channel();
            let (release, wait): (Vec<_>, Vec<_>) = (0..records.len())
                .map(|_| {
                    let (send, recv) = channel();
                    (send, Mutex::new(recv))
                })
                .unzip();
            std::thread::scope(|scope| {
                // Dropping the senders on failure panics workers and closes the queue.
                let release = release;
                let result = scope.spawn(|| {
                    pipeline(
                        &records,
                        2,
                        3,
                        NonZeroUsize::new(20),
                        |&record| record,
                        |_, record| Ok(Some(record)),
                        |&(hash, bytes)| (bytes, reuse.then_some(hash)),
                        |key, payload| {
                            started.send(key).unwrap();
                            wait[key as usize].lock().unwrap().recv().expect("driver test aborted");
                            if key == 0 { Err("compile failed".into()) } else { Ok(payload) }
                        },
                    )
                    .unwrap()
                });
                let next = || starts.recv_timeout(Duration::from_secs(5)).unwrap();
                let mut first = [next(), next(), next()];
                first.sort_unstable();
                assert_eq!(first, if reuse { [0, 2, 3] } else { [0, 1, 2] });
                release[0].send(()).unwrap();
                assert_eq!(next(), if reuse { 1 } else { 3 });
                for send in &release[1..] {
                    send.send(()).unwrap();
                }
                assert_eq!(result.join().unwrap(), [
                    (0, Err("compile failed".into())), (1, Ok((1, 6))),
                    (2, Ok((1, 4))), (3, Ok((2, 6))),
                ]);
            });
        }
    }

    #[test]
    fn driver_budget_runs_fitting_jobs_releases_errors_and_isolates_oversize() {
        const LIMIT: usize = 10;
        let records = [(0, 6), (1, 6), (2, 4), (3, 12), (4, 7)];
        let running = Mutex::new((0, 0));
        let (started, starts) = channel();
        let (release, wait): (Vec<_>, Vec<_>) = (0..records.len())
            .map(|_| {
                let (send, recv) = channel();
                (send, Mutex::new(recv))
            })
            .unzip();
        std::thread::scope(|scope| {
            // Release gates if a progress assertion fails, so the scope can still join.
            let release = release;
            let pipeline = scope.spawn(|| {
                pipeline(
                    &records,
                    2,
                    3,
                    NonZeroUsize::new(LIMIT),
                    |&record| record,
                    |_, record| Ok(Some(record)),
                    |&bytes| (bytes, None),
                    |key, bytes| {
                        {
                            let mut active = running.lock().unwrap();
                            active.0 += 1;
                            active.1 += bytes;
                            assert!(active.1 <= LIMIT || (active.0 == 1 && bytes > LIMIT));
                        }
                        started.send(key).unwrap();
                        let _ = wait[key as usize].lock().unwrap().recv();
                        {
                            let mut active = running.lock().unwrap();
                            active.0 -= 1;
                            active.1 -= bytes;
                        }
                        if key == 0 { Err("compile failed".into()) } else { Ok(bytes) }
                    },
                )
                .unwrap()
            });
            let next = || starts.recv_timeout(Duration::from_secs(5)).unwrap();
            let mut first = [next(), next()];
            first.sort_unstable();
            assert_eq!(first, [0, 2]); // 2 fits while the earlier key 1 waits.
            release[0].send(()).unwrap(); // An error still returns the six bytes.
            assert_eq!(next(), 1);
            release[1].send(()).unwrap();
            release[2].send(()).unwrap();
            assert_eq!(next(), 3);
            release[3].send(()).unwrap();
            assert_eq!(next(), 4);
            release[4].send(()).unwrap();
            assert_eq!(pipeline.join().unwrap(), [
                (0, Err("compile failed".into())), (1, Ok(6)), (2, Ok(4)), (3, Ok(12)), (4, Ok(7)),
            ]);
        });
    }
}
