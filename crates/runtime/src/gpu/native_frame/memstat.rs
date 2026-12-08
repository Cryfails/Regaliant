//! Host and device memory the native frame holds while its work is recorded (test side: the replay's `MEMTRACE` line).
//!
//! The walk records a whole frame into one command buffer, so everything a command needs only until the GPU has read it (the
//! host staging of an image upload, the buffer a plane copy goes through, an image a later one replaced) stays alive until a
//! submit has completed. These counters say how much of that is alive now and how much each kind has made in all: the
//! budget (`images.rs` `settle`) is judged on the live figure.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The kinds of memory the image store holds until a submit completes.
#[derive(Clone, Copy)]
pub enum Kind {
    Upload = 0,
    PlaneCopy = 1,
    PlaneExport = 2,
    PlaneImport = 3,
    /// An image taken out of the store (kept until the store goes).
    Retired = 4,
}

const KINDS: [&str; 5] = ["upload", "plane_copy", "plane_export", "plane_import", "retired_images"];
const Z: AtomicU64 = AtomicU64::new(0);
static MADE_N: [AtomicU64; 5] = [Z; 5];
static MADE_BYTES: [AtomicU64; 5] = [Z; 5];
static LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
static LIVE_N: AtomicU64 = AtomicU64::new(0);
static PEAK_LIVE: AtomicU64 = AtomicU64::new(0);
static SETTLES: AtomicU64 = AtomicU64::new(0);
static SETTLE_NS: AtomicU64 = AtomicU64::new(0);
static HDR_SEARCHES: AtomicU64 = AtomicU64::new(0);
static HDR_FIRST_NS: AtomicU64 = AtomicU64::new(0);
static HDR_ALL_NS: AtomicU64 = AtomicU64::new(0);

/// `bytes` of `kind` were made and are held until the next submit has completed.
pub fn held(kind: Kind, bytes: u64) {
    MADE_N[kind as usize].fetch_add(1, Relaxed);
    MADE_BYTES[kind as usize].fetch_add(bytes, Relaxed);
    LIVE_N.fetch_add(1, Relaxed);
    let now = LIVE_BYTES.fetch_add(bytes, Relaxed) + bytes;
    PEAK_LIVE.fetch_max(now, Relaxed);
}

/// `bytes` of `kind` were made and are not freed in the frame (reported only).
pub fn made(kind: Kind, bytes: u64) {
    MADE_N[kind as usize].fetch_add(1, Relaxed);
    MADE_BYTES[kind as usize].fetch_add(bytes, Relaxed);
}

/// `bytes` of what was `held` were freed.
pub fn freed(bytes: u64, n: u64) {
    LIVE_BYTES.fetch_sub(bytes.min(LIVE_BYTES.load(Relaxed)), Relaxed);
    LIVE_N.fetch_sub(n.min(LIVE_N.load(Relaxed)), Relaxed);
}

/// A mid-frame settle (submit, wait, free) was made.
pub fn settled() {
    SETTLES.fetch_add(1, Relaxed);
}

/// How long a mid-frame settle took (the walk waits for it).
pub fn settle_time(d: std::time::Duration) {
    SETTLE_NS.fetch_add(d.as_nanos() as u64, Relaxed);
}

/// One shader-header search (`SavedRegistry::header_after`, once per code address and frame): the time of its first 256 KiB (the
/// search before the registry's whole size range) and of all of it.
pub fn header_search(first: std::time::Duration, all: std::time::Duration) {
    HDR_SEARCHES.fetch_add(1, Relaxed);
    HDR_FIRST_NS.fetch_add(first.as_nanos() as u64, Relaxed);
    HDR_ALL_NS.fetch_add(all.as_nanos() as u64, Relaxed);
}

/// Bytes held now.
pub fn live_bytes() -> u64 {
    LIVE_BYTES.load(Relaxed)
}

pub fn report() -> String {
    let kinds: Vec<String> = (0..KINDS.len()).map(|i| format!("{} {} ({} MiB)", KINDS[i], MADE_N[i].load(Relaxed), MADE_BYTES[i].load(Relaxed) >> 20)).collect();
    format!("header searches {} (first 256 KiB {} us, whole range {} us); held now {} MiB in {}, peak {} MiB, mid-frame settles {} ({} ms); made: {}", HDR_SEARCHES.load(Relaxed), HDR_FIRST_NS.load(Relaxed) / 1000, HDR_ALL_NS.load(Relaxed) / 1000, LIVE_BYTES.load(Relaxed) >> 20, LIVE_N.load(Relaxed), PEAK_LIVE.load(Relaxed) >> 20, SETTLES.load(Relaxed), SETTLE_NS.load(Relaxed) / 1_000_000, kinds.join(", "))
}

/// The process's committed bytes and the Vulkan heaps' use now.
pub fn process_line() -> String {
    let c = crate::gpu::vk::ctx();
    format!("private {} MiB; {}", crate::gpu::compbench::private_bytes() >> 20, c.heap_report())
}

/// `DS_MEMTRACE=1`: a thread logs the process's memory, the heaps and these counters every two seconds (replay test side).
pub fn start_trace() {
    if std::env::var_os("DS_MEMTRACE").is_none() {
        return;
    }
    let t0 = std::time::Instant::now();
    let _ = std::thread::Builder::new().name("memtrace".into()).spawn(move || loop {
        crate::info!("MEMTRACE t={:.0}s {}; {}", t0.elapsed().as_secs_f64(), process_line(), report());
        std::thread::sleep(std::time::Duration::from_secs(2));
    });
}
