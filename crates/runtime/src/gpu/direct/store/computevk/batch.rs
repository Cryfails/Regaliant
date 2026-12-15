//! Opt-in batched driver object creation for the trusted compute load.
//!
//! `DS_COMPUTE_LOAD_BATCH=<n>` (2..=16) makes each load worker create the objects of up to `n` consecutive entries in ONE `vkCreateShadersEXT` call
//! instead of one call per entry. Nothing else changes: every entry still reads and checks its own record, binary, recipe and module, makes its own
//! layouts and create info, and gets its own distinct handle, which is installed, observed and destroyed exactly as before. Calls hold at most `n`
//! entries and `LOAD_BATCH_BYTES` of binary, except when a larger binary goes alone. Unset, invalid or 1 keeps the one-call-per-entry loader. The first batch that fails (a driver
//! error, a null or repeated handle) has every handle it returned destroyed and turns batching off for the rest of that load: its entries are then
//! created one at a time from the bytes already read, with the same retry policy as before, so each gets its own result. Startup only; nothing here
//! runs after the load.
//! Diagnostic SPIR-V startup uses the single-entry route even when a batch size is set.

use super::*;
use crate::gpu::native_pass::direct::shaders::StageRequest;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

pub(super) const MAX_LOAD_BATCH: usize = 16;
/// The most binary bytes a worker holds waiting for one call (a single larger binary still goes alone).
const LOAD_BATCH_BYTES: usize = 8 << 20;

/// The batch size `DS_COMPUTE_LOAD_BATCH` asks for; 1 (no batching) unless it is a number from 2 to `MAX_LOAD_BATCH`.
fn load_batch_size_of(value: Option<&str>) -> usize {
    value.and_then(|v| v.trim().parse::<usize>().ok()).filter(|n| (2..=MAX_LOAD_BATCH).contains(n)).unwrap_or(1)
}

pub(super) fn load_batch_size(spirv: bool) -> usize {
    startup_batch_size(spirv, || std::env::var("DS_COMPUTE_LOAD_BATCH").ok())
}

fn startup_batch_size(spirv: bool, requested: impl FnOnce() -> Option<String>) -> usize {
    if spirv { 1 } else { load_batch_size_of(requested().as_deref()) }
}

/// Whether the batch waiting for a call goes to the driver before a binary of `next` bytes joins it.
fn batch_full(waiting: usize, held: usize, next: usize, size: usize, cap: usize) -> bool {
    waiting != 0 && (waiting >= size || held + next > cap)
}

/// The receipts of one load's batching.
pub(super) struct BatchStats {
    size: usize,
    off: AtomicBool,
    calls: AtomicU64,
    objects: AtomicU64,
    singles: AtomicU64,
    errors: AtomicU64,
    driver_us: AtomicU64,
    first_error: Mutex<Option<String>>,
}

impl BatchStats {
    pub(super) fn new(size: usize) -> Self {
        Self {
            size, off: AtomicBool::new(false), calls: AtomicU64::new(0), objects: AtomicU64::new(0), singles: AtomicU64::new(0),
            errors: AtomicU64::new(0), driver_us: AtomicU64::new(0), first_error: Mutex::new(None),
        }
    }

    pub(super) fn enabled(&self) -> bool {
        self.size > 1
    }

    pub(super) fn size(&self) -> usize {
        self.size
    }

    fn usable(&self) -> bool {
        self.enabled() && !self.off.load(Relaxed)
    }

    /// A batch of `objects` failed with `reason`: batching is off from now on, and its entries are made one at a time.
    fn fail(&self, reason: vk::Result, objects: usize) {
        self.errors.fetch_add(1, Relaxed);
        self.singles.fetch_add(objects as u64, Relaxed);
        self.off.store(true, Relaxed);
        let mut first = self.first_error.lock().unwrap();
        if first.is_none() {
            *first = Some(format!("{reason:?}"));
        }
    }

    pub(super) fn log(&self) {
        if !self.enabled() {
            return;
        }
        crate::info!(
            "compute load batch: size {} calls {} objects {} driver {} ms of work, errors {} (first {}), objects redone one at a time {}, batching {}",
            self.size, self.calls.load(Relaxed), self.objects.load(Relaxed), self.driver_us.load(Relaxed) / 1000, self.errors.load(Relaxed),
            self.first_error.lock().unwrap().as_deref().unwrap_or("-"), self.singles.load(Relaxed),
            if self.off.load(Relaxed) { "turned off by the first error" } else { "on to the end" }
        );
    }
}

/// A checked entry and what its object will carry.
struct Entry {
    id: u64,
    program: ComputeProgram,
    rows: Vec<recipe::RecipeRow>,
}

/// An entry whose record and binary passed every check and whose create info is ready, waiting for its call.
struct Waiting {
    entry: Entry,
    folder: Folder,
    binary: Aligned,
    parts: CreateParts,
    us: [u128; 3],
    staged_us: u128,
}

enum Slot {
    Waiting(Waiting),
    Made(Made),
    Taken,
}

fn take(slots: &mut [Slot], at: usize) -> Waiting {
    match std::mem::replace(&mut slots[at], Slot::Taken) {
        Slot::Waiting(waiting) => waiting,
        _ => unreachable!("only queued entries are waiting"),
    }
}

/// Everything the one-entry route does for a trusted entry before the driver call, with the same refusals.
fn stage_entry(
    c: &runtime_vk::Ctx, expected: u64, path: &Path, folder_of: FolderOf<'_>, mut timings: Option<&mut LoadTimings>,
) -> Result<Waiting, Made> {
    let start = Instant::now();
    let mut us = [0u128; 3];
    let (id, program, folder) = match trusted_record(expected, path, folder_of, timings.as_deref_mut()) {
        Ok(record) => record,
        Err(why) => return Err((Err(why), start.elapsed().as_micros(), us)),
    };
    let (rows, binary) = match reload_checked(c, &folder, &program, &mut us, timings.as_deref_mut(), true) {
        Ok(checked) => checked,
        Err(why) => return Err((Err((id, why)), start.elapsed().as_micros(), us)),
    };
    let binary = Aligned::from_bytes(&binary);
    let parts = match create_parts(c, &program, vk::ShaderCodeTypeEXT::BINARY, binary.bytes(), timings) {
        Ok(parts) => parts,
        Err(why) => return Err((Err((id, why)), start.elapsed().as_micros(), us)),
    };
    Ok(Waiting { entry: Entry { id, program, rows }, folder, binary, parts, us, staged_us: start.elapsed().as_micros() })
}

fn complete(
    c: &runtime_vk::Ctx, d: &Device, entry: Entry, made: Result<ComputeObject, Refusal>, mut us: [u128; 3], staged_us: u128, driver_us: u128,
) -> Made {
    us[2] = driver_us;
    let Entry { id, program, rows } = entry;
    let out = match made {
        Ok(object) => finish_entry(c, d, id, program, object, rows),
        Err(why) => Err((id, why)),
    };
    (out, staged_us + driver_us, us)
}

/// One driver call for the waiting entries. Its time is shared evenly. On an error every entry is made on its own from the bytes it holds.
fn flush_batch(
    c: &runtime_vk::Ctx, d: &Device, slots: &mut [Slot], waiting: &mut Vec<usize>, rebuild_rejected: bool, batch: &BatchStats,
    mut timings: Option<&mut LoadTimings>,
) {
    let queued = std::mem::take(waiting);
    if queued.is_empty() {
        return;
    }
    // A previous flush or a concurrent worker can disable grouping after
    // these entries were validated. Reuse each staged binary individually.
    if !batch.usable() {
        for &at in &queued {
            let Waiting { entry, folder, binary, parts, us, staged_us } = take(slots, at);
            parts.release(c);
            let once = Instant::now();
            let made = reload_create(c, d, &folder, &entry.program, &binary, rebuild_rejected, timings.as_deref_mut());
            slots[at] = Slot::Made(complete(c, d, entry, made, us, staged_us, once.elapsed().as_micros()));
        }
        return;
    }
    let start = Instant::now();
    let created = {
        let requests: Vec<StageRequest<'_>> = queued.iter().map(|&at| match &slots[at] {
            Slot::Waiting(w) => StageRequest { interface: w.parts.interface(), code: w.binary.bytes(), required_subgroup_size: w.parts.subgroup, full: w.parts.full },
            _ => unreachable!("only queued entries are waiting"),
        }).collect();
        LoadPhase::BinaryShader.measure(timings.as_deref_mut(), || unsafe { d.create_stage_batch(vk::ShaderStageFlags::COMPUTE, &requests) })
    };
    let spent = start.elapsed().as_micros();
    let share = spent / queued.len() as u128;
    batch.calls.fetch_add(1, Relaxed);
    batch.objects.fetch_add(queued.len() as u64, Relaxed);
    batch.driver_us.fetch_add(spent as u64, Relaxed);
    match created {
        Ok(shaders) => {
            work::store_shaders_created(vk::ShaderStageFlags::COMPUTE, vk::ShaderCodeTypeEXT::BINARY, shaders.len());
            for (&at, shader) in queued.iter().zip(shaders) {
                let Waiting { entry, parts, us, staged_us, .. } = take(slots, at);
                let object = parts.object(&entry.program, shader);
                slots[at] = Slot::Made(complete(c, d, entry, Ok(object), us, staged_us, share));
            }
        }
        Err(reason) => {
            batch.fail(reason, queued.len());
            for &at in &queued {
                let Waiting { entry, folder, binary, parts, us, staged_us } = take(slots, at);
                parts.release(c);
                let once = Instant::now();
                let made = reload_create(c, d, &folder, &entry.program, &binary, rebuild_rejected, timings.as_deref_mut());
                slots[at] = Slot::Made(complete(c, d, entry, made, us, staged_us, share + once.elapsed().as_micros()));
            }
        }
    }
}

/// The entries of one chunk of the trusted load, in order, with the objects of up to `batch.size` of them made per driver call. After a batch
/// error the rest of the load takes the one-entry route (`single`).
pub(super) fn load_chunk(
    c: &runtime_vk::Ctx, d: &Device, chunk: &[(u64, std::path::PathBuf)], rebuild_rejected: bool, folder_of: FolderOf<'_>, batch: &BatchStats,
    single: &impl Fn(&(u64, std::path::PathBuf)) -> Made, progress_at: (&AtomicUsize, usize, usize), totals: Option<&Mutex<LoadTimings>>,
) -> Vec<Made> {
    if !batch.usable() {
        return chunk.iter().map(single).collect();
    }
    let start = Instant::now();
    let mut timings = totals.map(|_| LoadTimings::default());
    let mut slots = Vec::with_capacity(chunk.len());
    let mut waiting = Vec::new();
    let mut held = 0usize;
    for (expected, path) in chunk {
        match stage_entry(c, *expected, path, folder_of, timings.as_mut()) {
            Ok(staged) => {
                let bytes = staged.binary.bytes().len();
                if batch_full(waiting.len(), held, bytes, batch.size, LOAD_BATCH_BYTES) {
                    flush_batch(c, d, &mut slots, &mut waiting, rebuild_rejected, batch, timings.as_mut());
                    held = 0;
                }
                held += bytes;
                waiting.push(slots.len());
                slots.push(Slot::Waiting(staged));
            }
            Err(made) => slots.push(Slot::Made(made)),
        }
    }
    flush_batch(c, d, &mut slots, &mut waiting, rebuild_rejected, batch, timings.as_mut());
    let made: Vec<Made> = slots.into_iter().map(|slot| match slot {
        Slot::Made(made) => made,
        _ => unreachable!("every entry of a chunk is made or refused"),
    }).collect();
    let (done, step, total) = progress_at;
    let after = done.fetch_add(made.len(), Relaxed) + made.len();
    if after / step > (after - made.len()) / step || after == total {
        progress("compute", after, total);
    }
    if let (Some(totals), Some(timings)) = (totals, timings) {
        // Do not hold the reduction lock across path checks, reads or Vulkan calls.
        totals.lock().unwrap().add_worker(timings, start.elapsed().as_micros());
    }
    made
}

#[cfg(test)]
#[test]
fn native_store_shader_mode_bypasses_only_the_binary_batch() {
    assert_eq!(startup_batch_size(true, || panic!("SPIR-V startup consulted the binary batch size")), 1);
    assert_eq!(startup_batch_size(false, || Some("16".into())), 16);
    assert_eq!(startup_batch_size(false, || None), 1);
}

#[cfg(test)]
#[test]
fn batch_size_is_opt_in_and_bounded() {
    assert_eq!(load_batch_size_of(None), 1);
    assert_eq!(load_batch_size_of(Some("8")), 8);
    assert_eq!(load_batch_size_of(Some(" 16 ")), 16);
    assert_eq!(load_batch_size_of(Some("2")), 2);
    for off in ["", "0", "1", "17", "-2", "eight", "8 8"] {
        assert_eq!(load_batch_size_of(Some(off)), 1, "{off:?}");
    }
}

#[cfg(test)]
#[test]
fn batch_closes_on_count_or_bytes_and_never_when_empty() {
    let cap = LOAD_BATCH_BYTES;
    assert!(!batch_full(0, 0, cap * 4, 8, cap), "a larger binary still goes alone");
    assert!(!batch_full(3, 100, 10, 4, cap));
    assert!(batch_full(4, 100, 10, 4, cap));
    assert!(!batch_full(2, cap - 6, 6, 8, cap));
    assert!(batch_full(2, cap - 5, 6, 8, cap));
}

#[cfg(test)]
#[test]
fn batch_failure_turns_batching_off_once_and_keeps_the_first_reason() {
    assert!(!BatchStats::new(1).enabled());
    let stats = BatchStats::new(8);
    assert!(stats.enabled() && stats.usable());
    stats.fail(vk::Result::ERROR_INITIALIZATION_FAILED, 8);
    stats.fail(vk::Result::ERROR_UNKNOWN, 3);
    assert!(stats.enabled() && !stats.usable());
    assert_eq!(stats.errors.load(Relaxed), 2);
    assert_eq!(stats.singles.load(Relaxed), 11);
    assert_eq!(stats.first_error.lock().unwrap().as_deref(), Some("ERROR_INITIALIZATION_FAILED"));
}
