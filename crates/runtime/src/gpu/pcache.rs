//! Persistent Vulkan pipeline caches, one per pipeline
//! (`local-data/pipelines/<kind><key>.bin`).
//!
//! Creating the title's pipelines from scratch takes minutes per run (~700 in
//! 122 s at the 2026-10-11 courtyard), so compiled pipelines are kept across
//! runs. One cache file for all of them grew without bound (Vulkan caches
//! never drop entries: 1.5 GB by 2026-10-11, entries of earlier translations
//! and variants included, copied out of the driver and rewritten 26 times in
//! one run), and over its 1 GiB load limit it was dropped whole, so the next
//! run recompiled everything. Now each pipeline is created with a small cache
//! of its own, loaded from the file named by the pipeline's key (translation
//! and state: `exec::compute_pipe`, the graphics state hash); the file is
//! written when creation added data (a miss, or another translation under
//! the same key) and touched when it was used as is. At startup the files used
//! longest ago go beyond `BUDGET` bytes. Data of another driver or GPU is
//! rejected by the driver's header check and replaced.
//!
//! The data of every one-pipeline cache on the RTX 4090 driver (610.88)
//! carries the same ~2 MB block (2,097,212 bytes, at varying offsets) besides
//! the pipeline's own entries (tens of KB), so files store the pipeline's
//! bytes and a reference to the block, which is kept once (`<hash>.blk`;
//! found by comparing two pipelines' data, `discover`). Files written whole
//! are converted when read.
//!
//! Pipeline binaries (VK_KHR_pipeline_binary, `vk::pipeline_binaries`):
//! the driver's binaries of a pipeline kept in `binaries/<kind><key>.pb`
//! (`create_with`), which later sessions make the pipeline from without a
//! cache object or the driver's own cache. On this driver the cache data
//! alone did not spare a compile once the driver's cache was reset
//! (FINDINGS.md 2026-11-08 evening).
//!
//! Each pipeline's binaries are kept with the pipeline key of the create info they were made from
//! (`pbin::Fns::pipeline_key`, Vulkan's vkGetPipelineKeyKHR: matching keys mean the pipelines
//! produce identical binary contents) and are used only when the current create info's key is that
//! one (`check_key`). A different key, a file made before keys were kept, or a key the driver did
//! not give means that one pipeline compiles and its binaries are captured again, counted by name
//! (`KEY`); binaries are never switched off for the whole store (until 2026-12-10 `binaries-mode.txt`
//! did that after 24 refusals, and every later create was a full driver compile).

use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use super::vk::ctx;
use ash::vk;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use parking_lot::Mutex;

static DIR: OnceLock<PathBuf> = OnceLock::new();
/// The pipeline binaries' directory (`create_with`).
static BIN_DIR: OnceLock<PathBuf> = OnceLock::new();
/// The binaries' own budget (pruned as the cache files are).
const BIN_BUDGET: u64 = 4 << 30;
/// Pipeline binary files: magic, the global key, the fingerprint of the
/// pipeline's SPIR-V (`fingerprint`: the store's keys name translations, not
/// their code, and binaries of other code must never be used), the binaries
/// (key, data; data of SHARED_MIN bytes or more kept once, in `<key>.shared`,
/// and marked u64::MAX here), an FNV-1a hash of all before it.
/// (The pipeline's own key follows the fingerprint in `DSPBIN04`; `DSPBIN03` files hold none and
/// are made again, `check_key`.)
const PB_MAGIC: &[u8; 8] = b"DSPBIN04";
const PB_MAGIC_V3: &[u8; 8] = b"DSPBIN03";
const SHARED_MIN: usize = 1 << 20;
/// [pipelines made from binaries, their ns, binaries refused or failed,
/// pipelines whose binaries were captured, their bytes, capture ns, captures
/// failed, ns reading and decoding the files, making the binary objects,
/// making the pipelines, destroying the binary objects, ns asking the driver for pipeline keys].
static PB: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
/// What the pipeline-key check found, by name [binaries used with a matching key, key differs
/// (compiled and captured again), file without a key (made before keys were kept: compiled and
/// captured again), the driver gave no key (compiled, the file kept without one), key queries made].
static KEY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Binary files of other code under a pipeline's key (made again).
static PB_STALE: AtomicU64 = AtomicU64::new(0);
/// Stored binaries made under another global key (the driver's: a store it no longer takes).
static PB_OTHER_KEY: AtomicU64 = AtomicU64::new(0);

/// File header of data stored without its shared block: the magic, the
/// block's offset and length (u32 each) and its hash (u64), then the data
/// before and after it.
const MAGIC: &[u8; 8] = b"DSPCDDP1";
const HEADER: usize = 8 + 4 + 4 + 8;
/// Shortest block stored apart.
const MIN_BLOCK: usize = 1 << 20;
/// Known shared blocks by hash (loaded from `<hash>.blk` when first needed).
static BLOCKS: Mutex<Vec<(u64, Arc<Vec<u8>>)>> = Mutex::new(Vec::new());
/// The last data written whole: a shared block is found by comparing two.
static LAST_WHOLE: Mutex<Option<Vec<u8>>> = Mutex::new(None);

fn hash64(b: &[u8]) -> u64 {
    // FNV-1a.
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3))
}

/// First position of `needle` in `hay`.
fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    find_from(hay, needle, 0)
}

/// First position of `needle` in `hay` from `start`.
fn find_from(hay: &[u8], needle: &[u8], start: usize) -> Option<usize> {
    let n = needle.len();
    if n == 0 || n > hay.len() {
        return None;
    }
    let sig = &needle[..n.min(64)];
    let last = hay.len() - n;
    let mut i = start;
    while i <= last {
        let p = hay[i..=last].iter().position(|&b| b == sig[0])?;
        let j = i + p;
        if &hay[j..j + sig.len()] == sig && &hay[j..j + n] == needle {
            return Some(j);
        }
        i = j + 1;
    }
    None
}

/// A run of `b` of at least MIN_BLOCK bytes that `a` also contains, grown
/// from 64-byte windows near the middle of `b` (each occurrence in `a` is
/// tried: the data may repeat short patterns).
fn discover(a: &[u8], b: &[u8]) -> Option<Vec<u8>> {
    if b.len() < MIN_BLOCK || a.len() < MIN_BLOCK {
        return None;
    }
    for k in 0..8 {
        let mid = (b.len() / 2 + k * 4099).min(b.len() - 64);
        let w = &b[mid..mid + 64];
        let mut from = 0;
        for _ in 0..256 {
            let Some(t) = find_from(a, w, from) else { break };
            let (mut s, mut u) = (mid, t);
            while s > 0 && u > 0 && b[s - 1] == a[u - 1] {
                s -= 1;
                u -= 1;
            }
            let (mut e, mut v) = (mid + 64, t + 64);
            while e < b.len() && v < a.len() && b[e] == a[v] {
                e += 1;
                v += 1;
            }
            if e - s >= MIN_BLOCK {
                return Some(b[s..e].to_vec());
            }
            from = t + 1;
        }
    }
    None
}

fn block_path(dir: &Path, h: u64) -> PathBuf {
    dir.join(format!("{h:016x}.blk"))
}

/// The shared block with hash `h` (from its file when first needed).
fn block(h: u64) -> Option<Arc<Vec<u8>>> {
    if let Some((_, b)) = BLOCKS.lock().iter().find(|(k, _)| *k == h) {
        return Some(b.clone());
    }
    let data = std::fs::read(block_path(DIR.get()?, h)).ok()?;
    if hash64(&data) != h {
        return None;
    }
    let b = Arc::new(data);
    BLOCKS.lock().push((h, b.clone()));
    Some(b)
}

/// The blocks stored so far (their files: `<hash>.blk`).
fn load_blocks(dir: &Path) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if let Some(h) = name.strip_suffix(".blk").and_then(|x| u64::from_str_radix(x, 16).ok()) {
            let _ = block(h);
        }
    }
}

/// Pipeline cache data as stored: without a known shared block when it
/// contains one (a new block is found by comparing with the last data
/// written whole, and stored).
fn encode(data: &[u8]) -> Vec<u8> {
    let known: Vec<(u64, Arc<Vec<u8>>)> = BLOCKS.lock().clone();
    for (h, b) in &known {
        if let Some(o) = find(data, b) {
            let mut out = Vec::with_capacity(HEADER + data.len() - b.len());
            out.extend_from_slice(MAGIC);
            out.extend_from_slice(&(o as u32).to_le_bytes());
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(&h.to_le_bytes());
            out.extend_from_slice(&data[..o]);
            out.extend_from_slice(&data[o + b.len()..]);
            return out;
        }
    }
    // (The launcher's probe stores nothing, a shared block either; the review of 2026-11-21.)
    if READ_ONLY.load(Ordering::Relaxed) {
        return data.to_vec();
    }
    let prev = LAST_WHOLE.lock().replace(data.to_vec());
    if let (Some(prev), Some(dir)) = (prev, DIR.get()) {
        if let Some(b) = discover(&prev, data) {
            let h = hash64(&b);
            if std::fs::write(block_path(dir, h), &b).is_ok() {
                crate::info!("pipeline cache: a {} KiB block shared by the pipelines' data is stored once ({h:016x}.blk)", b.len() >> 10);
                BLOCKS.lock().push((h, Arc::new(b)));
                *LAST_WHOLE.lock() = None;
                return encode(data);
            }
        }
    }
    data.to_vec()
}

/// The pipeline cache data of a file (None: a block it names is missing).
#[cfg(test)]
fn decode(file: &[u8]) -> Option<Vec<u8>> {
    let mut out = Decoded::default();
    decode_into(file, &mut out).then_some(out.data)
}

/// A file's decoded data, and where its shared block lies in it (offset and
/// the block's hash; None: no block, or not known to be in place).
#[derive(Default)]
struct Decoded {
    data: Vec<u8>,
    block_at: Option<(usize, u64)>,
}

/// `decode` into `out` (its capacity kept): false when a block the file
/// names is missing. When `out` holds that block at the same offset already
/// (the last file of this thread put it there), only the pipeline's own
/// bytes around it are copied (53% of the files hold the block at offset
/// 36, after the cache's header).
fn decode_into(file: &[u8], out: &mut Decoded) -> bool {
    if file.len() < HEADER || &file[..8] != MAGIC {
        out.data.clear();
        out.data.extend_from_slice(file);
        out.block_at = None;
        return true;
    }
    let word = |r: std::ops::Range<usize>| file[r].iter().rev().fold(0u64, |a, &b| a << 8 | b as u64);
    let (o, n, h) = (word(8..12) as usize, word(12..16) as usize, word(16..24));
    let rest = &file[HEADER..];
    let Some(b) = block(h) else { return false };
    if b.len() != n || o > rest.len() {
        return false;
    }
    if out.block_at == Some((o, h)) && out.data.len() >= o + n {
        out.data[..o].copy_from_slice(&rest[..o]);
        out.data.truncate(o + n);
        out.data.extend_from_slice(&rest[o..]);
        return true;
    }
    out.data.clear();
    out.data.reserve(rest.len() + n);
    out.data.extend_from_slice(&rest[..o]);
    out.data.extend_from_slice(&b);
    out.data.extend_from_slice(&rest[o..]);
    out.block_at = Some((o, h));
    true
}

thread_local! {
    /// This thread's buffer for a file's decoded data (`with_cache`): ~2 MB
    /// a pipeline with the driver's shared block, which a fresh allocation
    /// committed page by page on every creation.
    static DATA: std::cell::RefCell<Decoded> = std::cell::RefCell::new(Decoded::default());
}

/// Pipeline files used as they were, whose last use the `pcache-touch`
/// thread records (for pruning; ~0.2 ms a file on the creating thread).
static TOUCH: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

fn touch_later(p: &Path) {
    // (Nor does the probe change the files' times.)
    if READ_ONLY.load(Ordering::Relaxed) {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("pcache-touch".into()).spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_secs(2));
            // (Taken first: a guard in the loop's head would be held through it.)
            let due = std::mem::take(&mut *TOUCH.lock());
            for p in due {
                if let Ok(f) = std::fs::File::options().write(true).open(&p) {
                    let _ = f.set_modified(std::time::SystemTime::now());
                }
            }
        });
    });
    TOUCH.lock().push(p.to_path_buf());
}

/// Pipeline files that could not be written (a full drive, no rights; the first 8 logged).
pub static WRITE_FAILS: AtomicU64 = AtomicU64::new(0);

/// Writes a pipeline file (temporary name first: two threads may make the
/// same pipeline).
fn write_file(p: &Path, bytes: &[u8]) -> bool {
    // (The launcher's probe writes nothing: a refused pipeline it makes again must stay refused in
    // the store, or the next probe would find the store sound while the rest of it is not.)
    if READ_ONLY.load(Ordering::Relaxed) {
        return false;
    }
    let tmp = p.with_extension(format!("{:x}.tmp", std::thread::current().id().as_u64_compat()));
    let write = || {
        if sim_disk_full() {
            Err(std::io::Error::other("there is not enough space on the disk (DS_SIM_DISK_FULL, a test)"))
        } else if sim_unwritable() {
            Err(std::io::Error::other("access is denied (DS_SIM_UNWRITABLE, a test)"))
        } else {
            std::fs::write(&tmp, bytes).and_then(|_| std::fs::rename(&tmp, p))
        }
    };
    match write() {
        Ok(()) => {
            WRITES_OK.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        Err(e) => {
            if WRITE_FAILS.fetch_add(1, Ordering::Relaxed) < 8 {
                crate::warn!("pipeline store: {} not written: {e}", p.display());
            }
        }
    }
    let _ = std::fs::remove_file(&tmp);
    false
}

/// Pipeline files written (`write_file`).
pub static WRITES_OK: AtomicU64 = AtomicU64::new(0);
/// The store is only read (`--pb-check probe`, set before the store opens: `set_read_only`):
/// `write_file` writes nothing.
static READ_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The store only read from now on (the launcher's probe), set before it opens.
pub fn set_read_only() {
    READ_ONLY.store(true, Ordering::Relaxed);
}

/// The store's folder refuses writes (not for lack of space: a folder whose permissions or a
/// security program block them): at least 16 writes failed and none was written. The steps of
/// the shader preparation end then (`prepplay::EXIT_UNWRITABLE`): nothing they make is kept.
pub fn store_unwritable() -> bool {
    WRITE_FAILS.load(Ordering::Relaxed) >= 16 && WRITES_OK.load(Ordering::Relaxed) == 0
}

/// `DS_SIM_UNWRITABLE=1` (a test): the store's writes fail, its drive with its own free space.
fn sim_unwritable() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("DS_SIM_UNWRITABLE").ok().as_deref() == Some("1"))
}

/// `DS_SIM_DISK_FULL=1` (a test): the store's writes fail and its drive has 100 MiB free.
fn sim_disk_full() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("DS_SIM_DISK_FULL").ok().as_deref() == Some("1"))
}

/// The free bytes on the store's drive (None: no store, or unknown).
pub fn store_free_bytes() -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    let dir = DIR.get()?;
    if sim_disk_full() {
        return Some(100 << 20);
    }
    let w: Vec<u16> = dir.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let mut free = 0u64;
    let ok = unsafe { windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(w.as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut()) };
    (ok != 0).then_some(free)
}

/// The store's drive is full: pipeline files could not be written and under 1 GiB is free there
/// (the shader preparation's steps end then, the launcher tells the player).
pub fn store_full() -> bool {
    WRITE_FAILS.load(Ordering::Relaxed) > 0 && store_free_bytes().is_some_and(|f| f < 1 << 30)
}

/// Stores the pipeline files written whole without their shared block
/// (before pruning, which goes by size).
fn convert(dir: &Path) {
    load_blocks(dir);
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut n = 0;
    for e in rd.flatten() {
        let path = e.path();
        if path.extension().is_none_or(|x| x != "bin") {
            continue;
        }
        let Ok(file) = std::fs::read(&path) else { continue };
        if file.starts_with(MAGIC) {
            continue;
        }
        let enc = encode(&file);
        if enc.len() < file.len() && write_file(&path, &enc) {
            n += 1;
        }
    }
    if n > 0 {
        crate::info!("pipeline cache: {n} pipeline files stored without their shared block");
    }
}

/// Bytes of pipeline files kept (the least recently used beyond it go at
/// startup, down to three quarters of it). 4 GiB since 2026-11-04: the
/// files the 1-1 walk, the fights and the tours use passed 2 GiB with an
/// experiment's variants, and a prune to 1.5 GiB (4,068 files) left the
/// next suite compiling an arrival's particle programs anew (a 1.85 s frame).
const BUDGET: u64 = 4 << 30;

/// [pipelines created from their file unchanged, files written (misses),
/// bytes written, files pruned].
pub static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Files rewritten after a slow creation from them (`SLOW_CREATION`): the
/// driver refused their data, and its new data had the same size.
static REFRESHED: AtomicU64 = AtomicU64::new(0);

/// A creation from a file that took this long compiled (one from data the
/// driver accepts takes ~1-2 ms): its data is read back and compared even
/// when its size did not change. (On 2026-11-08, after a reboot, the
/// driver's ~2 MB shared block changed while its size did not: 6,021
/// creations took 776 ms each and only 37 files were rewritten, so every
/// boot compiled them again.)
const SLOW_CREATION: std::time::Duration = std::time::Duration::from_millis(20);

/// Nanoseconds of `with_cache`'s steps, summed: the file's read and its
/// decode, the cache object, the pipeline's creation, reading the cache's
/// size (its data when it grew), writing the file or queueing its last-use
/// mark, destroying the cache; then the calls.
static LAPS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Shader modules made for the title's pipelines (`note_module`): count, ns.
static MODULES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A shader module for a pipeline of the title took `ns` (graphics and
/// compute pipelines make theirs before `with_cache`; a cached creation
/// still hands the driver the module's whole SPIR-V).
pub fn note_module(ns: u64) {
    MODULES[0].fetch_add(1, Ordering::Relaxed);
    MODULES[1].fetch_add(ns, Ordering::Relaxed);
}

/// Where the pipeline files live (set once at startup; none: no persistence).
/// Prunes the directory in the background.
pub fn set_dir(dir: PathBuf) {
    // (A read-only session, `DS_STORE_READONLY` (`storero`), makes no folder: a store that is not
    // there reads as an empty one.)
    let ro = super::storero::active();
    if (!ro && std::fs::create_dir_all(&dir).is_err()) || DIR.set(dir.clone()).is_err() {
        return;
    }
    let bin = dir.join("binaries");
    let bins = (ro || std::fs::create_dir_all(&bin).is_ok()) && BIN_DIR.set(bin.clone()).is_ok();
    // (The probe neither converts nor prunes.)
    if READ_ONLY.load(Ordering::Relaxed) {
        return;
    }
    let _ = std::thread::Builder::new().name("pcache-prune".into()).spawn(move || {
        convert(&dir);
        prune(&dir, "bin", BUDGET);
        if bins {
            prune(&bin, "pb", BIN_BUDGET);
        }
    });
}

/// Removes the files (extension `ext`) used longest ago while the directory
/// is over `budget`.
fn prune(dir: &Path, ext: &str, budget: u64) {
    if READ_ONLY.load(Ordering::Relaxed) {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    // (Not the store check's four pipelines (`q`): no session uses them, so they would go first,
    // and the launcher's probe needs them to tell a store the driver refuses; the review of
    // 2026-11-21.)
    let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = rd
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == ext) && !e.file_name().to_string_lossy().starts_with('q'))
        .filter_map(|e| {
            let m = e.metadata().ok()?;
            Some((m.modified().ok()?, m.len(), e.path()))
        })
        .collect();
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    crate::info!("pipeline cache: {} pipeline .{ext} files, {} MiB", files.len(), total >> 20);
    if total <= budget {
        return;
    }
    files.sort_by_key(|f| f.0);
    let mut removed = 0u64;
    for (_, len, path) in files {
        if total <= budget / 4 * 3 {
            break;
        }
        if std::fs::remove_file(&path).is_ok() {
            total -= len;
            removed += 1;
        }
    }
    STATS[3].fetch_add(removed, Ordering::Relaxed);
    crate::info!("pipeline cache: {removed} pipeline files used longest ago removed ({} MiB left)", total >> 20);
}

/// Creates a pipeline through the cache file of `key` (`kind`: 'c' compute,
/// 'g' graphics, 'i' the runtime's own): `create` gets the pipeline cache to
/// pass to vkCreate*Pipelines.
/// Pipeline creations running now (any thread; diagnosis of stalled submissions).
pub static CREATING: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub fn with_cache<T>(kind: char, key: u64, create: impl FnOnce(vk::PipelineCache) -> T) -> T {
    let d = &ctx().device;
    let t = std::time::Instant::now();
    let lap = |k: usize, t: &mut std::time::Instant| {
        let n = std::time::Instant::now();
        LAPS[k].fetch_add((n - *t).as_nanos() as u64, Ordering::Relaxed);
        *t = n;
    };
    let mut t = t;
    LAPS[7].fetch_add(1, Ordering::Relaxed);
    let path = DIR.get().map(|dir| dir.join(format!("{kind}{key:016x}.bin")));
    let file = path.as_ref().and_then(|p| std::fs::read(p).ok()).unwrap_or_default();
    lap(6, &mut t);
    let whole = !file.starts_with(MAGIC);
    // (Taken out of the thread's slot while in use: `create` may make
    // another pipeline.)
    let mut decoded = DATA.with(|b| std::mem::take(&mut *b.borrow_mut()));
    if !decode_into(&file, &mut decoded) {
        decoded.data.clear();
        decoded.block_at = None;
    }
    let data = &decoded.data;
    lap(0, &mut t);
    let cache = unsafe { d.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(data), None) }
        .or_else(|_| unsafe { d.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) })
        .unwrap_or(vk::PipelineCache::null());
    lap(1, &mut t);
    CREATING.fetch_add(1, Ordering::Relaxed);
    let tc = std::time::Instant::now();
    if file.is_empty() {
        crate::perfhud::note_shader(true);
        sim_compile_delay();
    }
    let r = create(cache);
    let slow = !file.is_empty() && tc.elapsed() >= SLOW_CREATION;
    CREATING.fetch_sub(1, Ordering::Relaxed);
    lap(2, &mut t);
    if cache == vk::PipelineCache::null() {
        DATA.with(|b| *b.borrow_mut() = decoded);
        return r;
    }
    if let Some(p) = &path {
        // The creation added nothing when the cache's size is unchanged
        // (the data itself, ~2 MB, is read back only when it grew).
        let mut size = 0usize;
        let sized = unsafe { (d.fp_v1_0().get_pipeline_cache_data)(d.handle(), cache, &mut size, std::ptr::null_mut()) } == vk::Result::SUCCESS;
        let got = if sized && size == data.len() && !(whole && !file.is_empty()) && !slow {
            Ok(None)
        } else {
            unsafe { d.get_pipeline_cache_data(cache) }.map(Some)
        };
        lap(3, &mut t);
        match got {
            Ok(None) => {
                STATS[0].fetch_add(1, Ordering::Relaxed);
                touch_later(p);
            }
            Ok(Some(new)) => match new {
                new if new.len() != data.len() => {
                    let enc = encode(&new);
                    if write_file(p, &enc) {
                        STATS[1].fetch_add(1, Ordering::Relaxed);
                        STATS[2].fetch_add(enc.len() as u64, Ordering::Relaxed);
                    }
                }
                new if whole && !file.is_empty() && !(slow && new != *data) => {
                    // A file written whole: store it without its shared block.
                    STATS[0].fetch_add(1, Ordering::Relaxed);
                    let enc = encode(&new);
                    if enc.len() < file.len() {
                        write_file(p, &enc);
                    }
                }
                new if slow && new != *data => {
                    // Refused data compiled again (`SLOW_CREATION`).
                    let enc = encode(&new);
                    if write_file(p, &enc) {
                        STATS[1].fetch_add(1, Ordering::Relaxed);
                        STATS[2].fetch_add(enc.len() as u64, Ordering::Relaxed);
                        if REFRESHED.fetch_add(1, Ordering::Relaxed) == 0 {
                            crate::info!("pipeline cache: the driver refused {kind}{key:016x}'s stored data (its creation compiled for {} ms): rewritten, as are later ones", tc.elapsed().as_millis());
                        }
                    }
                }
                _ => {
                    STATS[0].fetch_add(1, Ordering::Relaxed);
                    touch_later(p);
                }
            },
            Err(e) => crate::warn!("pipeline cache: reading the data of {kind}{key:016x} failed ({e})"),
        }
        lap(4, &mut t);
    }
    unsafe { d.destroy_pipeline_cache(cache, None) };
    lap(5, &mut t);
    DATA.with(|b| *b.borrow_mut() = decoded);
    r
}

/// Stored binaries the driver refused (made anew; the startup preload counts them, `gpu::preload`).
pub(crate) fn pb_refused() -> u64 {
    PB[2].load(Ordering::Relaxed)
}

/// Which form a pipeline's binary file is in, by its header alone (`pb_file_form`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PbForm {
    /// No file.
    Missing,
    /// `DSPBIN04` with a pipeline key, made under this device's global key: used when the key of
    /// the create info now matches (`create_with`).
    Keyed,
    /// A file without a pipeline key (`DSPBIN03`, which every store made before 2026-12-10 holds,
    /// or a `DSPBIN04` stored with no key): its pipeline compiles once and is stored again with its
    /// key (`old_format_recapture`).
    OldFormat,
    /// Another global key (a device or driver the store was not made for), a key longer than the
    /// extension allows, a file too short or not a binary file: compiled and stored again too.
    Other,
}

/// The form of the binary file at `path` for a device whose global key is `global`, from the first
/// bytes only (magic, global key, fingerprint, key length: no body read, no hash check; a damaged
/// body is found when the pipeline is made, `decode_pb`).
pub(crate) fn pb_file_form(path: &Path, global: &[u8]) -> PbForm {
    use std::io::Read;
    let Ok(f) = std::fs::File::open(path) else { return PbForm::Missing };
    let mut head = Vec::with_capacity(8 + 4 + global.len() + 8 + 4);
    if f.take((8 + 4 + global.len() + 8 + 4) as u64).read_to_end(&mut head).is_err() {
        return PbForm::Other;
    }
    pb_head_form(&head, global)
}

pub(crate) fn pb_head_form(head: &[u8], global: &[u8]) -> PbForm {
    let keyed = match head.get(..8) {
        Some(m) if m == PB_MAGIC => true,
        Some(m) if m == PB_MAGIC_V3 => false,
        _ => return PbForm::Other,
    };
    let Some(gl) = head.get(8..12).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize) else { return PbForm::Other };
    if gl != global.len() || head.get(12..12 + gl) != Some(global) {
        return PbForm::Other;
    }
    if !keyed {
        return PbForm::OldFormat;
    }
    // (After the global key: the fingerprint, 8 bytes, then the pipeline key's length.)
    let at = 12 + gl + 8;
    match head.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize) {
        Some(0) => PbForm::OldFormat,
        Some(n) if n <= super::vk::pbin::MAX_KEY => PbForm::Keyed,
        _ => PbForm::Other,
    }
}

/// Pipelines found stored without a pipeline key and not yet stored again (`old_format_recapture`).
static OLD_FORMAT: Mutex<Option<std::collections::HashSet<(char, u64)>>> = Mutex::new(None);

fn note_old_format(kind: char, key: u64) {
    OLD_FORMAT.lock().get_or_insert_with(Default::default).insert((kind, key));
}

/// A pipeline stored again with its key is no longer one of them.
fn old_format_done(kind: char, key: u64) {
    if let Some(s) = OLD_FORMAT.lock().as_mut() {
        s.remove(&(kind, key));
    }
}

/// How many pipelines were found stored without a key and are not yet stored again.
pub(crate) fn old_format_pending() -> usize {
    OLD_FORMAT.lock().as_ref().map_or(0, |s| s.len())
}

/// Whether the store holds what makes the pipeline of `key` without a
/// compile in this session's mode: its binaries with pipeline binaries on
/// (a `DSPBIN04` file with a pipeline key: a file made before keys were kept
/// compiles once and is stored again with its key, so it does not count, and is
/// named in the status line as `old_format_recapture`), else its cache file.
/// Cost: one small file read of the header with binaries on (a stat before), at each
/// asking, which is per pipeline wanted, none per draw or dispatch.
pub fn stored_cheap(kind: char, key: u64) -> bool {
    if let Some(pb) = ctx().pbin.as_ref() {
        let Some(dir) = BIN_DIR.get() else { return false };
        match pb_file_form(&dir.join(format!("{kind}{key:016x}.pb")), &pb.global) {
            PbForm::Keyed => true,
            PbForm::OldFormat => {
                note_old_format(kind, key);
                false
            }
            PbForm::Missing | PbForm::Other => false,
        }
    } else {
        DIR.get().is_some_and(|dir| dir.join(format!("{kind}{key:016x}.bin")).exists())
    }
}

/// How `create_with` has a pipeline made: through `cache`, with its
/// binaries captured (VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR in a
/// VkPipelineCreateFlags2CreateInfoKHR with the create info's own flags),
/// or from `binaries` (a VkPipelineBinaryInfoKHR in its chain, no cache).
pub struct Via<'a> {
    pub cache: vk::PipelineCache,
    pub capture: bool,
    pub binaries: Option<&'a [super::vk::pbin::Binary]>,
}

thread_local! {
    /// What this thread is having the driver compile (`Crumb`): named in the log when the
    /// driver faults inside it (`exception::veh_body`; the driver's compiler crashed so in
    /// mass rebuilds: FINDINGS.md 2026-11-15 evening), with its stages' SPIR-V saved into the
    /// run directory under `DS_PIPELINE_CRUMBS=1`.
    static CRUMB: std::cell::RefCell<Option<(String, Vec<(&'static str, Vec<u32>)>)>> = const { std::cell::RefCell::new(None) };
    /// The driver stopped on a debug break in this thread's compile and it was stepped over
    /// (`exception`, under the port's host): at most one a compile, and such a compile's
    /// binaries are not kept for later sessions (the second review of 2026-11-25).
    static STEPPED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The fault handler may step over a driver's debug break in this thread's compile: the first in
/// a compile only (true, and noted), never a second one.
pub fn note_stepped_break() -> bool {
    STEPPED.with(|s| !s.replace(true))
}

/// This thread's compile had a debug break stepped over (`note_stepped_break`).
pub fn stepped_in_compile() -> bool {
    STEPPED.with(|s| s.get())
}

/// A pipeline compile's note (`CRUMB`) for as long as it lives.
pub struct Crumb;

impl Crumb {
    pub fn set(what: impl FnOnce() -> String, code: impl FnOnce() -> Vec<(&'static str, Vec<u32>)>) -> Crumb {
        static KEEP: OnceLock<bool> = OnceLock::new();
        let keep = *KEEP.get_or_init(|| std::env::var("DS_PIPELINE_CRUMBS").ok().as_deref() == Some("1"));
        let code = if keep { code() } else { Vec::new() };
        let what = what();
        inflight_mark(crumb_key(&what));
        STEPPED.with(|s| s.set(false));
        CRUMB.with(|c| {
            if let Ok(mut g) = c.try_borrow_mut() {
                *g = Some((what, code));
            }
        });
        Crumb
    }
}

impl Drop for Crumb {
    fn drop(&mut self) {
        inflight_mark(None);
        CRUMB.with(|c| {
            if let Ok(mut g) = c.try_borrow_mut() {
                *g = None;
            }
        });
    }
}

/// The compiles in flight, kept on disk (`inflight/inflight-<pid>.bin` in the store, 2026-11-24
/// night): a slot per compiling thread holds the pipeline it has the driver compile (`Crumb`),
/// cleared when that compile ends; a clean shutdown removes the file (`clear_crash_suspects`). A
/// session that ended otherwise, by an exit inside the driver no fault handler sees (a player's
/// sessions on NVIDIA's 621.40 ended in their background compiles with nothing in their logs), a
/// hang report (a compile that does not return) or from outside, leaves it, and the next start
/// lists those compiles as suspects (`confirm_left_suspects`): the same compile cannot end every
/// session. The launcher removes the files of the steps it ends when it closes (its
/// `end_for_close`): those ends are the player's.
struct Inflight {
    file: std::fs::File,
    next: std::sync::atomic::AtomicU32,
}

static INFLIGHT: OnceLock<Option<Inflight>> = OnceLock::new();
/// The file: the driver's pipeline cache id (ASCII, zero-padded), then a slot a thread: the kind
/// (a byte), seven bytes of padding, the key (little-endian).
const INFLIGHT_HEADER: u64 = 128;
const INFLIGHT_SLOT: u64 = 16;
const INFLIGHT_SLOTS: u32 = 256;

thread_local! {
    static INFLIGHT_SLOT_OF: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// The files' folder (apart from the store's thousands of pipeline files: a start lists it).
fn inflight_dir() -> Option<PathBuf> {
    DIR.get().map(|d| d.join("inflight"))
}

fn inflight_file(pid: u32) -> Option<PathBuf> {
    inflight_dir().map(|d| d.join(format!("inflight-{pid}.bin")))
}

fn inflight() -> Option<&'static Inflight> {
    INFLIGHT
        .get_or_init(|| {
            use std::os::windows::fs::FileExt;
            if READ_ONLY.load(Ordering::Relaxed) {
                return None;
            }
            let (_, id) = IDENTITY.get()?;
            std::fs::create_dir_all(inflight_dir()?).ok()?;
            let f = std::fs::OpenOptions::new().create(true).write(true).truncate(true).open(inflight_file(std::process::id())?).ok()?;
            let mut header = [0u8; INFLIGHT_HEADER as usize];
            let n = id.len().min(header.len());
            header[..n].copy_from_slice(&id.as_bytes()[..n]);
            f.seek_write(&header, 0).ok()?;
            f.set_len(INFLIGHT_HEADER + INFLIGHT_SLOTS as u64 * INFLIGHT_SLOT).ok()?;
            Some(Inflight { file: f, next: std::sync::atomic::AtomicU32::new(0) })
        })
        .as_ref()
}

/// This thread's compile in flight (`Crumb`): `Some` as it begins, `None` as it ends.
fn inflight_mark(what: Option<(char, u64)>) {
    use std::os::windows::fs::FileExt;
    let Some(f) = inflight() else { return };
    let slot = INFLIGHT_SLOT_OF.with(|s| {
        s.get().unwrap_or_else(|| {
            let n = f.next.fetch_add(1, Ordering::Relaxed);
            s.set(Some(n));
            n
        })
    });
    if slot >= INFLIGHT_SLOTS {
        return;
    }
    let mut b = [0u8; INFLIGHT_SLOT as usize];
    if let Some((kind, key)) = what {
        b[0] = kind as u8;
        b[8..16].copy_from_slice(&key.to_le_bytes());
    }
    let _ = f.file.seek_write(&b, INFLIGHT_HEADER + slot as u64 * INFLIGHT_SLOT);
}

/// The compiles a dead session's `inflight-<pid>.bin` holds: its cache id and the pipelines, each
/// once (two threads can compile one pipeline at once: one session's evidence counts once).
fn inflight_left(path: &Path) -> Option<(String, Vec<(char, u64)>)> {
    let b = std::fs::read(path).ok()?;
    let header = b.get(..INFLIGHT_HEADER as usize)?;
    let id = String::from_utf8_lossy(&header[..header.iter().position(|&c| c == 0).unwrap_or(header.len())]).into_owned();
    let mut v: Vec<(char, u64)> = Vec::new();
    for s in b[INFLIGHT_HEADER as usize..].chunks_exact(INFLIGHT_SLOT as usize) {
        if let (k @ (b'g' | b'c'), Ok(key)) = (s[0], <[u8; 8]>::try_from(&s[8..16])) {
            let e = (k as char, u64::from_le_bytes(key));
            if !v.contains(&e) {
                v.push(e);
            }
        }
    }
    Some((id, v))
}

/// The driver faulted on this thread (`exception::veh_body`, at first chance): what it was
/// compiling, with the files its SPIR-V went to.
pub fn crumb_report() -> Option<String> {
    CRUMB.with(|c| {
        let g = c.try_borrow().ok()?;
        let (what, code) = g.as_ref()?;
        let mut files = Vec::new();
        if let Some(dir) = crate::run_dir() {
            for (stage, words) in code {
                let p = dir.join(format!("fault-{stage}-{:016x}.spv", fingerprint(&[words])));
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                if std::fs::write(&p, bytes).is_ok() {
                    files.push(p.display().to_string());
                }
            }
        }
        Some(if files.is_empty() { what.clone() } else { format!("{what}; SPIR-V in {}", files.join(", ")) })
    })
}

/// Pipelines whose compile crashed the driver (`crashed.txt` in the store, 2026-11-21): the
/// fault handler appends the faulting compile's key with the driver's pipeline cache id
/// (`note_crash`), and background compiles (`draw::precompile_gfx_translations`, the launcher's
/// preparation through it) leave them out under that driver: a pipeline the driver's compiler
/// cannot make ends one session, not every session that would make it ahead (NVIDIA's compiler
/// crashed on one pipeline in two boots and on others of its vertex stage: FINDINGS.md
/// 2026-11-21 afternoon). Since 2026-11-21 night no creation makes one (`create_with`): the draw
/// or dispatch that needs it goes without it, as a crash there would come back every session.
/// Another driver (cache id) reads none of the lines.
static CRASHED: OnceLock<parking_lot::RwLock<Crashed>> = OnceLock::new();

/// The crash list as read (`crashed_set`): `background` every listed pipeline (background
/// compiles leave them out); `foreground` those a creation of any kind refuses: confirmed by a
/// fatal report once, or a suspect two sessions left. A suspect alone (a session that died
/// without its fatal report, or was ended from outside, after the driver faulted at first chance
/// in a compile it may have taken itself) holds back only background compiles: until the review
/// of 2026-11-21 night one became a refusal everywhere, its draws or dispatches dropped in every
/// later session.
#[derive(Default)]
pub struct Crashed {
    background: std::collections::HashSet<(char, u64)>,
    foreground: std::collections::HashSet<(char, u64)>,
}

impl Crashed {
    pub fn len(&self) -> usize {
        self.background.len()
    }
}

/// The marker of a suspect's line in `crashed.txt` (after the cache id).
const SUSPECT_MARK: &str = "suspect:";

/// The compute step's or the store check's process: every compile in it is a background one.
static BACKGROUND_PROCESS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// This process compiles only ahead of use (the compute step, the store check): `crashed_skip`
/// applies the background rule to all of it.
pub fn background_process() {
    BACKGROUND_PROCESS.store(true, Ordering::Relaxed);
}

/// Whether this thread compiles ahead of use: the background list's, precompile's, compile-ahead's
/// and the background compiles' workers, or any thread of a background process.
fn background_thread() -> bool {
    thread_local! {
        static BG: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    }
    if BACKGROUND_PROCESS.load(Ordering::Relaxed) {
        return true;
    }
    BG.with(|b| {
        if let Some(v) = b.get() {
            return v;
        }
        let n = crate::log::thread_name();
        let v = ["gpu-prep", "gpu-precompile", "gpu-compile", "gpu-async", "gpu-gfxasync"].iter().any(|p| n.starts_with(p));
        b.set(Some(v));
        v
    })
}
/// Background compiles left out for a pipeline that crashed the driver (status).
pub static CRASH_SKIPS: AtomicU64 = AtomicU64::new(0);

fn crashed_file() -> Option<PathBuf> {
    DIR.get().map(|d| d.join("crashed.txt"))
}

fn crashed_set() -> Option<&'static parking_lot::RwLock<Crashed>> {
    let (_, id) = IDENTITY.get()?;
    Some(CRASHED.get_or_init(|| {
        confirm_left_suspects();
        let mut s = Crashed::default();
        let mut suspects: std::collections::HashMap<(char, u64), u32> = std::collections::HashMap::new();
        if let Some(t) = crashed_file().and_then(|p| std::fs::read_to_string(p).ok()) {
            let mut named = 0;
            for l in t.lines() {
                let mut w = l.split_whitespace();
                let (Some(k), Some(cid)) = (w.next(), w.next()) else { continue };
                let suspect = w.next() == Some(SUSPECT_MARK);
                let mut ch = k.chars();
                if let (true, Some(kind @ ('g' | 'c')), Ok(key)) = (cid == id, ch.next(), u64::from_str_radix(ch.as_str(), 16)) {
                    // (Each listed line in the log: which pipeline and shaders, for a player's
                    // report.)
                    if named < 16 {
                        named += 1;
                        crate::info!("pipeline cache: crashed.txt lists {}", l.chars().take(400).collect::<String>());
                    }
                    s.background.insert((kind, key));
                    if suspect {
                        let n = suspects.entry((kind, key)).or_insert(0);
                        *n += 1;
                        if *n >= 2 {
                            s.foreground.insert((kind, key));
                        }
                    } else {
                        s.foreground.insert((kind, key));
                    }
                }
            }
        }
        if !s.background.is_empty() {
            crate::info!(
                "pipeline cache: {} pipelines whose compile crashed this driver are left out of background compiles, {} of them out of every creation (crashed.txt)",
                s.background.len(),
                s.foreground.len()
            );
        }
        parking_lot::RwLock::new(s)
    }))
}

/// `DS_SIM_COMPILER_CRASH=<n>` (a test): pipelines whose key n divides crash in their compile
/// (`create_with`); with `DS_SIM_COMPILER_CRASH_THREADS=<prefix>` only on threads whose name
/// starts with it (`gpu-prep`: the background list's workers, as the full injected run of
/// 2026-11-21 night met every crash).
fn sim_compiler_crash() -> Option<u64> {
    static N: OnceLock<Option<u64>> = OnceLock::new();
    static PREFIX: OnceLock<Option<String>> = OnceLock::new();
    let n = (*N.get_or_init(|| std::env::var("DS_SIM_COMPILER_CRASH").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&n| n >= 2)))?;
    match PREFIX.get_or_init(|| std::env::var("DS_SIM_COMPILER_CRASH_THREADS").ok().filter(|p| !p.is_empty())) {
        Some(p) if !crate::log::thread_name().starts_with(p.as_str()) => None,
        _ => Some(n),
    }
}

thread_local! {
    /// This thread makes the injected compiler crash now (`DS_SIM_COMPILER_CRASH`): the fatal
    /// report lists it as a driver's crash, though it lands in our code.
    static SIM_CRASHING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread's fault is the injected compiler crash (`exception`'s fatal report).
pub fn sim_crash_now() -> bool {
    SIM_CRASHING.with(|c| c.get())
}

/// Whether a creation leaves pipeline `key` of `kind` out: its compile crashed this driver in an
/// earlier session (`Crashed`: a background compile by any listing, a creation for use only when
/// confirmed; counted).
pub fn crashed_skip(kind: char, key: u64) -> bool {
    let bg = background_thread();
    let hit = crashed_set().is_some_and(|s| {
        let s = s.read();
        if bg { s.background.contains(&(kind, key)) } else { s.foreground.contains(&(kind, key)) }
    });
    if hit {
        CRASH_SKIPS.fetch_add(1, Ordering::Relaxed);
    }
    hit
}

/// The pipeline a crumb's text names: `graphics pipeline g<16 hex>...` or `compute pipeline
/// c<16 hex>`.
fn crumb_key(what: &str) -> Option<(char, u64)> {
    let rest = what.split("pipeline ").nth(1)?;
    let kind = rest.chars().next().filter(|k| matches!(k, 'g' | 'c'))?;
    let hex = rest.get(1..17)?;
    Some((kind, u64::from_str_radix(hex, 16).ok()?))
}

#[cfg(test)]
mod crash_tests {
    #[test]
    fn crumb_keys() {
        let g = "graphics pipeline g317775312c680825: vs 0x100a276d00 (translation e7560359797a10f9), ps 0x100c8bb500";
        assert_eq!(super::crumb_key(g), Some(('g', 0x317775312c680825)));
        assert_eq!(super::crumb_key("compute pipeline c00000000deadbeef"), Some(('c', 0xdeadbeef)));
        assert_eq!(super::crumb_key("graphics pipeline x317775312c680825"), None);
        assert_eq!(super::crumb_key("graphics pipeline g3177"), None);
        assert_eq!(super::crumb_key("something else"), None);
    }
}

/// The fault handler (`exception::veh_body`): the driver faulted inside the compile this
/// thread's crumb names (`graphics pipeline g<key>` or `compute pipeline c<key>`); its key goes
/// to `crashed.txt` with the driver's pipeline cache id.
pub fn note_crash() {
    if let (Some(line), Some(path)) = (crash_line(), crashed_file()) {
        append_line(&path, &line);
    }
}

/// The crash list's line for what this thread's crumb names: `<kind><key> <cache id> <what>`.
fn crash_line() -> Option<String> {
    if READ_ONLY.load(Ordering::Relaxed) {
        return None;
    }
    let what = CRUMB.with(|c| c.try_borrow().ok().and_then(|g| g.as_ref().map(|(w, _)| w.clone())))?;
    let (kind, key) = crumb_key(&what)?;
    let (_, id) = IDENTITY.get()?;
    Some(format!("{kind}{key:016x} {id} {}", what.replace(['\n', '\r'], " ")))
}

fn append_line(path: &Path, line: &str) {
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(f, "{line}");
    }
}

/// The suspected compiles (`crash-suspect.txt`): a fault inside the driver at its first chance,
/// which the driver's own handlers may still take. A fatal end confirms it (`note_crash` from the
/// fault report); a clean shutdown drops this process's (`clear_crash_suspects`); a session that
/// ended neither way left its suspects, which the next session confirms (`confirm_left_suspects`).
/// Until 2026-11-21 night the first chance went straight to the crash list, so a fault the driver
/// handled itself would have left a pipeline out for good.
fn suspect_file() -> Option<PathBuf> {
    DIR.get().map(|d| d.join("crash-suspect.txt"))
}

/// A fault inside the driver at its first chance, while this thread compiles (`exception`).
pub fn note_crash_suspect() {
    if let (Some(line), Some(path)) = (crash_line(), suspect_file()) {
        append_line(&path, &format!("pid={} {line}", std::process::id()));
    }
}

/// A clean shutdown: this process's suspects were handled by the driver, not fatal; its compiles
/// in flight (`Inflight`) ended with it.
pub fn clear_crash_suspects() {
    if INFLIGHT.get().is_some_and(|f| f.is_some())
        && let Some(p) = inflight_file(std::process::id())
    {
        let _ = std::fs::remove_file(p);
    }
    clear_first_chance_suspects();
}

/// A session found hung (`crate::hung`): its first-chance suspects go as at a clean end, its
/// compiles in flight stay for the next start (a compile that does not return is what the
/// compute step's and the self-play's watches end a session for: the review of 2026-11-24 night).
pub fn clear_crash_suspects_keep_inflight() {
    clear_first_chance_suspects();
}

fn clear_first_chance_suspects() {
    // (A read-only session, `DS_STORE_READONLY`, made no note there and rewrites no list.)
    if super::storero::active() {
        return;
    }
    let Some(path) = suspect_file() else { return };
    let Ok(t) = std::fs::read_to_string(&path) else { return };
    let mine = format!("pid={} ", std::process::id());
    let rest: String = t.lines().filter(|l| !l.starts_with(&mine)).map(|l| format!("{l}\n")).collect();
    let _ = if rest.is_empty() { std::fs::remove_file(&path) } else { std::fs::write(&path, rest) };
}

/// At this session's start (`crashed_set`): suspects other sessions left, which ended neither by
/// a clean exit nor through the fault report (a fail-fast exit, or ended from outside), go to the
/// crash list as suspects (`Crashed`); a session still running keeps its own.
fn confirm_left_suspects() {
    let (Some(path), Some(crashed)) = (suspect_file(), crashed_file()) else { return };
    if READ_ONLY.load(Ordering::Relaxed) {
        return;
    }
    // (Pipelines a dead session's own first-chance note named: its compiles in flight below are
    // not counted again for that session.)
    let mut noted: std::collections::HashSet<(u32, String)> = std::collections::HashSet::new();
    if let Ok(t) = std::fs::read_to_string(&path) {
        let mut kept = String::new();
        for l in t.lines() {
            let Some((pid, line)) = l.split_once(' ') else { continue };
            let pid = pid.strip_prefix("pid=").and_then(|p| p.parse::<u32>().ok()).unwrap_or(0);
            if pid == std::process::id() || process_alive(pid) {
                kept.push_str(l);
                kept.push('\n');
                continue;
            }
            // (`<kind><key> <cache id> suspect: <what>`.)
            let mut w = line.splitn(3, ' ');
            if let (Some(k), Some(cid)) = (w.next(), w.next()) {
                append_line(&crashed, &format!("{k} {cid} {SUSPECT_MARK} {}", w.next().unwrap_or("")));
                noted.insert((pid, k.to_string()));
            }
        }
        let _ = if kept.is_empty() { std::fs::remove_file(&path) } else { std::fs::write(&path, kept) };
    }
    // Compiles in flight when a session ended without a clean exit (`Inflight`): each dead
    // session's file claimed by renaming it first (several processes start at once: the evidence
    // counts once).
    let Some(dir) = inflight_dir() else { return };
    let Ok(rd) = std::fs::read_dir(&dir) else { return };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let Some(pid) = name.strip_prefix("inflight-").and_then(|s| s.strip_suffix(".bin")).and_then(|s| s.parse::<u32>().ok()) else { continue };
        if pid == std::process::id() || process_alive(pid) {
            continue;
        }
        let claimed = dir.join(format!("inflight-{pid}.claimed-{}", std::process::id()));
        if std::fs::rename(e.path(), &claimed).is_err() {
            continue;
        }
        if let Some((cid, pipelines)) = inflight_left(&claimed) {
            for (kind, key) in pipelines {
                let k = format!("{kind}{key:016x}");
                if !noted.contains(&(pid, k.clone())) {
                    crate::warn!("pipeline cache: {k} was being compiled when an earlier session (process {pid}) ended without a clean exit: a suspect (crashed.txt)");
                    append_line(&crashed, &format!("{k} {cid} {SUSPECT_MARK} in flight when session {pid} ended"));
                }
            }
        }
        let _ = std::fs::remove_file(&claimed);
    }
}

/// Whether process `pid` still runs (a suspect's session beside this one).
fn process_alive(pid: u32) -> bool {
    use windows_sys::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    if pid == 0 {
        return false;
    }
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            return false;
        }
        let mut code = 0u32;
        let ok = GetExitCodeProcess(h, &mut code) != 0;
        windows_sys::Win32::Foundation::CloseHandle(h);
        ok && code == 259 // STILL_ACTIVE
    }
}

/// Creates the pipeline of `key` (`kind` 'c' compute, 'g' graphics) through
/// the store: with pipeline binaries on (`vk::pipeline_binaries`), from its
/// stored binaries when it has them (and they were made from the same code,
/// `fp`), else made anew with its binaries captured into the store; without
/// them through its cache file (`with_cache`). `info`: the pipeline's create info (a
/// VkComputePipelineCreateInfo or VkGraphicsPipelineCreateInfo as `create` builds it, without
/// capture flags or binaries in its chain), valid for the call: its pipeline key is stored with the
/// binaries and compared before they are used (`check_key`). Cost per creation with binaries on: one
/// driver key query (hashing the create info; nothing compiled), none per frame, draw or dispatch.
pub fn create_with(kind: char, key: u64, fp: u64, info: *const std::ffi::c_void, create: impl Fn(Via) -> Result<vk::Pipeline, String>) -> Result<vk::Pipeline, String> {
    // (A pipeline whose compile crashed this driver before (`crashed.txt`) is not made again,
    // however it is asked for: its draw or dispatch goes without it. Until 2026-11-21 night only
    // background compiles left it out, so a draw needing it crashed every session that reached
    // it, and a preparation step begun again after such a crash would have met it again.)
    if crashed_skip(kind, key) {
        return Err(format!("{kind}{key:016x} left out: its compile crashed this graphics driver before (crashed.txt)"));
    }
    // (`DS_SIM_COMPILER_CRASH=<n>`, a test of a driver whose compiler crashes on some pipelines,
    // as NVIDIA's did on a few here and on the other PC: a pipeline whose key n divides faults
    // inside its compile, its note set, as that crash does. The fault handler records it in
    // crashed.txt and the process ends; each session meets it again until it is left out.)
    if let Some(n) = sim_compiler_crash() {
        if kind != 'q' && key % n == 0 {
            crate::warn!("pipeline cache: {kind}{key:016x} faults now in its compile (DS_SIM_COMPILER_CRASH={n})");
            crate::log::try_flush();
            // (`DS_SIM_COMPILER_CRASH_MODE=abort`: a fail-fast exit no fault handler sees, as the
            // sessions on NVIDIA's 621.40 ended: only the compiles in flight tell, `Inflight`.)
            if std::env::var("DS_SIM_COMPILER_CRASH_MODE").ok().as_deref() == Some("abort") {
                std::process::abort();
            }
            // (`DS_SIM_COMPILER_CRASH_MODE=breakpoint`: a breakpoint inside another module, as
            // NVIDIA's 621.40 compiler stops on one (status 0x80000003), then the compile goes
            // on as a debugger-only break does: under the port's host it is stepped over, without
            // a debugger it ends the process.)
            if std::env::var("DS_SIM_COMPILER_CRASH_MODE").ok().as_deref() == Some("breakpoint") {
                // SAFETY: a deliberate breakpoint exception, as the driver's own.
                unsafe { windows_sys::Win32::System::Diagnostics::Debug::DebugBreak() };
            } else {
                SIM_CRASHING.with(|c| c.set(true));
                // SAFETY: none; a deliberate access violation, as the driver's own crash.
                unsafe { std::ptr::write_volatile(std::ptr::without_provenance_mut::<u64>(8), 0) };
            }
        }
    }
    let Some(pb) = ctx().pbin.as_ref() else {
        return with_cache(kind, key, |cache| create(Via { cache, capture: false, binaries: None }));
    };
    let path = BIN_DIR.get().map(|dir| dir.join(format!("{kind}{key:016x}.pb")));
    // (Under the validation layer the driver refuses some graphics
    // pipelines' binaries that it takes without the layer (2026-11-08
    // night): such a boot keeps the files as they are.)
    // (Nor does the launcher's probe change them: a refused binary stays, the pipeline made without
    // capturing.)
    let keep = ctx().validation || READ_ONLY.load(Ordering::Relaxed);
    let mut cur = CurrentKey { pb, info, kind, key, got: None };
    if let Some(p) = &path {
        let t = std::time::Instant::now();
        let stored = std::fs::read(p).ok().and_then(|b| decode_pb(&b, &pb.global, fp));
        PB[7].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if let Some((stored, stored_key)) = stored {
            // (Vulkan, vkGetPipelineKeyKHR: matching pipeline keys mean identical binary contents.
            // Only a match uses the stored binaries; any other result compiles this one pipeline
            // and, below, captures its binaries again. Never a switch for the whole store.)
            let check = check_key(&stored_key, cur.get());
            match check {
                KeyCheck::Differs => {
                    KEY[1].fetch_add(1, Ordering::Relaxed);
                }
                KeyCheck::Unkeyed => {
                    KEY[2].fetch_add(1, Ordering::Relaxed);
                }
                // (No key from the driver: counted by `CurrentKey::get`.)
                KeyCheck::NoKeyNow | KeyCheck::Match => {}
            }
            if keep && check != KeyCheck::Match {
                // (Validation layer or a read-only session: the file stays as it is, the pipeline made for this session.)
                crate::perfhud::note_shader(true);
                CREATING.fetch_add(1, Ordering::Relaxed);
                let r = create(Via { cache: vk::PipelineCache::null(), capture: false, binaries: None });
                CREATING.fetch_sub(1, Ordering::Relaxed);
                return r;
            }
            if check == KeyCheck::Match {
                let tb = std::time::Instant::now();
                let shared_ok = stored.iter().all(|part| match part {
                    super::vk::pbin::Part::Shared(k) => pb.has_shared(k) || load_shared(pb, k).is_some_and(|(file, offset)| pb.share(k, &file[offset..]).is_ok()),
                    super::vk::pbin::Part::Own(..) => true,
                });
                // (`DS_SIM_PB_REFUSE=1`, a test: every stored binary refused, as the other PC's
                // driver refused the preparation's.)
                let shared_ok = shared_ok && !sim_refuse();
                let r = match shared_ok.then(|| pb.from_parts(&stored)) {
                    Some(Ok((handles, own))) => {
                        PB[8].fetch_add(tb.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        let tc = std::time::Instant::now();
                        CREATING.fetch_add(1, Ordering::Relaxed);
                        let r = create(Via { cache: vk::PipelineCache::null(), capture: false, binaries: Some(&handles) });
                        CREATING.fetch_sub(1, Ordering::Relaxed);
                        PB[9].fetch_add(tc.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        let td = std::time::Instant::now();
                        pb.destroy(&own);
                        PB[10].fetch_add(td.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        r
                    }
                    Some(Err(e)) => Err(format!("binaries from their data: {e}")),
                    None if sim_refuse() => Err("refused (DS_SIM_PB_REFUSE)".to_string()),
                    None => Err("a shared binary is missing".to_string()),
                };
                match r {
                    Ok(pipe) => {
                        PB[0].fetch_add(1, Ordering::Relaxed);
                        KEY[0].fetch_add(1, Ordering::Relaxed);
                        PB[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        touch_later(p);
                        return Ok(pipe);
                    }
                    Err(e) => {
                        // (The driver refused binaries whose pipeline key matched: this pipeline's
                        // are made again, no count of refusals switches the store's binaries off.)
                        if PB[2].fetch_add(1, Ordering::Relaxed) < 8 {
                            crate::warn!("pipeline cache: the binaries of {kind}{key:016x} were not used ({e}); made anew");
                        }
                        if keep {
                            crate::perfhud::note_shader(true);
                            CREATING.fetch_add(1, Ordering::Relaxed);
                            let r = create(Via { cache: vk::PipelineCache::null(), capture: false, binaries: None });
                            CREATING.fetch_sub(1, Ordering::Relaxed);
                            return r;
                        }
                        discard_refused(p);
                    }
                }
            }
        }
    }
    // (Made with CAPTURE_DATA, without a cache object (VUID 09617), its
    // binaries then captured from it: what the driver's internal cache holds,
    // when it holds it, `pbin::Fns::probe`, gives the same.)
    crate::perfhud::note_shader(true);
    CREATING.fetch_add(1, Ordering::Relaxed);
    sim_compile_delay();
    let r = create(Via { cache: vk::PipelineCache::null(), capture: true, binaries: None });
    CREATING.fetch_sub(1, Ordering::Relaxed);
    // (A compile whose driver stopped on a debug break that was stepped over: made for this
    // session, its binaries not kept, as the break may have been an assertion.)
    let stepped = stepped_in_compile();
    if stepped {
        crate::warn!("pipeline cache: {kind}{key:016x}'s binaries not kept: its compile had a driver debug break stepped over");
    }
    if let (Ok(pipe), Some(p), false) = (&r, &path, stepped) {
        let t = std::time::Instant::now();
        match pb.capture(*pipe, &|k| shared_path(pb.shared_prefix, k).is_some_and(|p| p.exists())) {
            Ok(bins) => {
                // (With the key of this create info; none when the driver gave none.)
                let pkey = cur.get().map(|k| k.to_vec()).unwrap_or_default();
                for (key, data) in &bins {
                    if data.len() >= SHARED_MIN {
                        store_shared(pb, key, data);
                    }
                }
                let enc = encode_pb(&pb.global, fp, &pkey, &bins);
                if write_file(p, &enc) {
                    PB[3].fetch_add(1, Ordering::Relaxed);
                    PB[4].fetch_add(enc.len() as u64, Ordering::Relaxed);
                    if !pkey.is_empty() {
                        old_format_done(kind, key);
                    }
                }
            }
            Err(e) => {
                if PB[6].fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::warn!("pipeline cache: capturing the binaries of {kind}{key:016x} failed ({e})");
                }
            }
        }
        PB[5].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    r
}

/// A pipeline file whose binaries the driver refused goes, so the next capture stores it again
/// (not in a read-only session, `DS_STORE_READONLY`: it is made anew for this session only).
fn discard_refused(p: &Path) {
    if !super::storero::active() {
        let _ = std::fs::remove_file(p);
    }
}

/// The code fingerprint of a pipeline made from translations: `fingerprint` of its parts and the digest of the modes its modules are
/// declared with (`offer_modes::Modes`: maximal reconvergence, the float controls; `spirv_code::module_modes`): binaries made under other
/// modes are not taken for modules declared with these.
pub fn translated_fingerprint(parts: &[&[u32]]) -> u64 {
    let h = fingerprint(parts);
    let d = super::offer_modes::current().digest_bits();
    fingerprint(&[&[h as u32, (h >> 32) as u32], &[0x4d52_4331, d as u32, (d >> 32) as u32]])
}

/// A pipeline's code fingerprint (`create_with`): its stages' SPIR-V words
/// and any other words that shape it.
pub fn fingerprint(parts: &[&[u32]]) -> u64 {
    let mut h = 0x9E37_79B9_7F4A_7C15u64;
    for p in parts {
        h = (h.rotate_left(5) ^ p.len() as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
        for &w in p.iter() {
            h = (h.rotate_left(5) ^ w as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
        }
    }
    h
}

pub(super) fn fnv64(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Shared binaries have the same compatibility scope as the files that refer to them.
fn shared_path(prefix: u64, key: &[u8]) -> Option<PathBuf> {
    BIN_DIR.get().map(|d| d.join(format!("v2-{prefix:016x}-{}.shared", hex(key))))
}

fn encode_shared(global: &[u8], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + global.len() + data.len() + 8);
    out.extend_from_slice(&(global.len() as u32).to_le_bytes());
    out.extend_from_slice(global);
    out.extend_from_slice(data);
    out.extend_from_slice(&fnv64(data).to_le_bytes());
    out
}

fn shared_header_matches(file: &[u8], global: &[u8]) -> bool {
    file.starts_with(&(global.len() as u32).to_le_bytes()) && file.get(4..4 + global.len()) == Some(global)
}

/// Stores a shared binary's data once (`SHARED_MIN`).
fn store_shared(pb: &super::vk::pbin::Fns, key: &[u8], data: &[u8]) {
    let Some(path) = shared_path(pb.shared_prefix, key) else { return };
    if !path.exists() {
        write_file(&path, &encode_shared(&pb.global, data));
    }
}

fn load_shared(pb: &super::vk::pbin::Fns, key: &[u8]) -> Option<(Vec<u8>, usize)> {
    let path = shared_path(pb.shared_prefix, key)?;
    let mut file = std::fs::read(&path).ok()?;
    // The filename hash is only a lookup hint. Check the exact key before using the payload.
    if !shared_header_matches(&file, &pb.global) {
        return None;
    }
    let offset = 4 + pb.global.len();
    if let Some((data, checksum)) = file.get(offset..).and_then(|data| data.split_last_chunk::<8>()) {
        if fnv64(data) == u64::from_le_bytes(*checksum) {
            file.truncate(file.len() - 8);
            return Some((file, offset));
        }
    }
    // A damaged payload for this key can be captured again.
    if !READ_ONLY.load(Ordering::Relaxed) {
        let _ = std::fs::remove_file(path);
    }
    None
}

/// A pipeline binary file (`PB_MAGIC`); shared data stored once apart. `pkey`: the pipeline key
/// of the create info the binaries were made from (empty: none was given).
fn encode_pb(global: &[u8], fp: u64, pkey: &[u8], bins: &[(Vec<u8>, Vec<u8>)]) -> Vec<u8> {
    let mut w = Vec::with_capacity(96 + bins.iter().map(|b| b.0.len() + b.1.len().min(SHARED_MIN) + 12).sum::<usize>());
    w.extend_from_slice(PB_MAGIC);
    w.extend_from_slice(&(global.len() as u32).to_le_bytes());
    w.extend_from_slice(global);
    w.extend_from_slice(&fp.to_le_bytes());
    w.extend_from_slice(&(pkey.len() as u32).to_le_bytes());
    w.extend_from_slice(pkey);
    w.extend_from_slice(&(bins.len() as u32).to_le_bytes());
    for (k, d) in bins {
        w.extend_from_slice(&(k.len() as u32).to_le_bytes());
        w.extend_from_slice(k);
        if d.is_empty() || d.len() >= SHARED_MIN {
            // Shared data is written by the capture caller. An empty payload refers to an existing file.
            w.extend_from_slice(&u64::MAX.to_le_bytes());
        } else {
            w.extend_from_slice(&(d.len() as u64).to_le_bytes());
            w.extend_from_slice(d);
        }
    }
    let h = fnv64(&w);
    w.extend_from_slice(&h.to_le_bytes());
    w
}

/// `encode_pb`'s inverse: the binaries and the file's pipeline key (empty for a `DSPBIN03` file
/// or one stored without a key); None for another global key, other code (`fp`) or a damaged file.
fn decode_pb(b: &[u8], global: &[u8], fp: u64) -> Option<(Vec<super::vk::pbin::Part>, Vec<u8>)> {
    if b.len() < 8 + 4 + 4 + 8 || (&b[..8] != PB_MAGIC && &b[..8] != PB_MAGIC_V3) {
        return None;
    }
    let with_key = &b[..8] == PB_MAGIC;
    let (body, tail) = b.split_at(b.len() - 8);
    if fnv64(body) != u64::from_le_bytes(tail.try_into().ok()?) {
        return None;
    }
    let mut at = 8usize;
    let mut take = |n: usize| -> Option<&[u8]> {
        let s = body.get(at..at.checked_add(n)?)?;
        at += n;
        Some(s)
    };
    let gl = u32::from_le_bytes(take(4)?.try_into().ok()?) as usize;
    if take(gl)? != global {
        PB_OTHER_KEY.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    if u64::from_le_bytes(take(8)?.try_into().ok()?) != fp {
        PB_STALE.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let pkey = if with_key {
        let kl = u32::from_le_bytes(take(4)?.try_into().ok()?) as usize;
        if kl > super::vk::pbin::MAX_KEY {
            return None;
        }
        take(kl)?.to_vec()
    } else {
        Vec::new()
    };
    let n = u32::from_le_bytes(take(4)?.try_into().ok()?) as usize;
    if n == 0 || n > 64 {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let kl = u32::from_le_bytes(take(4)?.try_into().ok()?) as usize;
        let k = take(kl)?.to_vec();
        let dl = u64::from_le_bytes(take(8)?.try_into().ok()?);
        if dl == u64::MAX {
            out.push(super::vk::pbin::Part::Shared(k));
        } else {
            let d = take(dl as usize)?.to_vec();
            out.push(super::vk::pbin::Part::Own(k, d));
        }
    }
    Some((out, pkey))
}

/// What the pipeline-key check of a stored pipeline found: `stored` is the key its file holds
/// (empty: none), `current` the key of the create info now (None: the driver gave none).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeyCheck {
    /// The same create info: its binaries are used.
    Match,
    /// Another create info (a changed driver compile input, module, layout or state): this one
    /// pipeline compiles and its binaries are captured again.
    Differs,
    /// A file made before keys were kept: compiled and captured again, with a key.
    Unkeyed,
    /// The driver gave no key now: compiled, nothing can be compared.
    NoKeyNow,
}

pub(crate) fn check_key(stored: &[u8], current: Option<&[u8]>) -> KeyCheck {
    match current {
        None => KeyCheck::NoKeyNow,
        Some(_) if stored.is_empty() => KeyCheck::Unkeyed,
        Some(c) if c == stored => KeyCheck::Match,
        Some(_) => KeyCheck::Differs,
    }
}

/// The key of the current create info, asked once per creation, only where it is needed (a
/// stored file to compare, or a capture to store); a failed query is counted once per creation
/// and logged for the first few.
struct CurrentKey<'a> {
    pb: &'a super::vk::pbin::Fns,
    info: *const std::ffi::c_void,
    kind: char,
    key: u64,
    got: Option<Option<Vec<u8>>>,
}

impl CurrentKey<'_> {
    fn get(&mut self) -> Option<&[u8]> {
        if self.got.is_none() {
            let t = std::time::Instant::now();
            let r = self.pb.pipeline_key(self.info);
            KEY[4].fetch_add(1, Ordering::Relaxed);
            PB[11].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if let Err(e) = &r {
                if KEY[3].fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::warn!("pipeline cache: the pipeline key of {}{:016x} was not given ({e}): its binaries are not compared", self.kind, self.key);
                }
            }
            self.got = Some(r.ok());
        }
        self.got.as_ref().and_then(|k| k.as_deref())
    }
}

/// One status line.
pub fn status() -> String {
    let s: Vec<u64> = STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let l: Vec<u64> = LAPS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let n = l[7].max(1) as f64 * 1000.0;
    format!(
        "    pipeline cache files: {} pipelines from their file, {} written ({} MiB; {} of them after the driver refused their data), {} pruned; {} creations, us each: file read {:.0}, decode {:.0}, cache object {:.0}, creation {:.0}, its size or data {:.0}, write or last-use mark {:.0}, destroy {:.0}; shader modules before them: {} at {:.0} us{}\n",
        s[0],
        s[1],
        s[2] >> 20,
        REFRESHED.load(Ordering::Relaxed),
        s[3],
        l[7],
        l[6] as f64 / n,
        l[0] as f64 / n,
        l[1] as f64 / n,
        l[2] as f64 / n,
        l[3] as f64 / n,
        l[4] as f64 / n,
        l[5] as f64 / n,
        MODULES[0].load(Ordering::Relaxed),
        MODULES[1].load(Ordering::Relaxed) as f64 / MODULES[0].load(Ordering::Relaxed).max(1) as f64 / 1000.0,
        match (CRASH_SKIPS.load(Ordering::Relaxed), CRASHED.get().map_or(0, |s| s.read().len())) {
            (0, 0) => String::new(),
            (n, m) => format!("; {n} background compiles left out, their pipeline having crashed this driver ({m} listed in crashed.txt)"),
        }
    ) + &{
        let b: Vec<u64> = PB.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        if super::vk::try_ctx().is_none_or(|c| c.pbin.is_none()) {
            String::new()
        } else {
            format!(
                "    pipeline binaries: {} pipelines made from them ({:.0} us each: file {:.0}, binary objects {:.0}, pipeline {:.0}, destroy {:.0}), {} refused or failed, {} of other code; {} captured ({} MiB, {:.0} us each), {} captures failed; pipeline keys: {} matched, {} differed (compiled again), {} stored files without a key (compiled again), {} not given by the driver ({:.0} us a query); old_format_recapture: {} files found without a pipeline key (not counted as stored cheaply) not yet stored again\n",
                b[0],
                b[1] as f64 / b[0].max(1) as f64 / 1000.0,
                b[7] as f64 / b[0].max(1) as f64 / 1000.0,
                b[8] as f64 / b[0].max(1) as f64 / 1000.0,
                b[9] as f64 / b[0].max(1) as f64 / 1000.0,
                b[10] as f64 / b[0].max(1) as f64 / 1000.0,
                b[2],
                PB_STALE.load(Ordering::Relaxed),
                b[3],
                b[4] >> 20,
                b[5] as f64 / (b[3] + b[6]).max(1) as f64 / 1000.0,
                b[6],
                KEY[0].load(Ordering::Relaxed),
                KEY[1].load(Ordering::Relaxed),
                KEY[2].load(Ordering::Relaxed),
                KEY[3].load(Ordering::Relaxed),
                b[11] as f64 / KEY[4].load(Ordering::Relaxed).max(1) as f64 / 1000.0,
                old_format_pending()
            )
        }
    }
}

/// `ThreadId::as_u64` is unstable: a stable number per thread from its debug
/// form.
trait ThreadIdNumber {
    fn as_u64_compat(&self) -> u64;
}

impl ThreadIdNumber for std::thread::ThreadId {
    fn as_u64_compat(&self) -> u64 {
        format!("{self:?}").bytes().filter(u8::is_ascii_digit).fold(0u64, |a, b| a.wrapping_mul(10).wrapping_add((b - b'0') as u64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Files decoded one after another into one buffer (the block kept in
    /// place when the offset repeats) come back as decoded fresh.
    #[test]
    fn decode_reuses_the_block() {
        let _blocks = crate::mem::test_state::PCACHE.lock();
        let block: Vec<u8> = (0..(MIN_BLOCK + 3000)).map(|i| (i * 7 + i / 300) as u8).collect();
        let h = hash64(&block);
        BLOCKS.lock().push((h, std::sync::Arc::new(block.clone())));
        let file = |pre: &[u8], post: &[u8]| {
            let mut f = Vec::new();
            f.extend_from_slice(MAGIC);
            f.extend_from_slice(&(pre.len() as u32).to_le_bytes());
            f.extend_from_slice(&(block.len() as u32).to_le_bytes());
            f.extend_from_slice(&h.to_le_bytes());
            f.extend_from_slice(pre);
            f.extend_from_slice(post);
            f
        };
        let whole = |pre: &[u8], post: &[u8]| [pre, &block[..], post].concat();
        let mut d = Decoded::default();
        for (pre, post) in [(&[1u8; 36][..], &[2u8; 500][..]), (&[3u8; 36][..], &[4u8; 20][..]), (&[5u8; 40][..], &[6u8; 900][..]), (&[7u8; 36][..], &[8u8; 3000][..])] {
            assert!(decode_into(&file(pre, post), &mut d));
            assert_eq!(d.data, whole(pre, post));
        }
    }

    #[test]
    fn pipeline_binary_shared_payload_requires_the_exact_compatibility_key() {
        let key = b"compatibility plus features";
        let data = b"shared pipeline binary";
        let file = encode_shared(key, data);
        assert!(shared_header_matches(&file, key));
        assert!(!shared_header_matches(&file, b"compatibility plus featureS"));
        assert!(!shared_header_matches(&file, b"compatibility plus feature"));
        assert!(!shared_header_matches(&file, data));
        assert!(!shared_header_matches(&file[..4 + key.len() - 1], key));
        assert_eq!(&file[4 + key.len()..file.len() - 8], data);
    }

    /// Two pipelines' data sharing a 1.5 MiB block at different offsets:
    /// `discover` finds it, and stored without it the data comes back whole.
    #[test]
    fn shared_block_round_trip() {
        let _blocks = crate::mem::test_state::PCACHE.lock();
        // xorshift64 bytes, with a short repeated pattern at the window the
        // search starts from (as the driver's data may hold).
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut block: Vec<u8> = (0..(3 << 19))
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect();
        let pat: Vec<u8> = block[700_000..700_200].to_vec();
        block[100..300].copy_from_slice(&pat);
        let a: Vec<u8> = [&b"header-a"[..], &block, &[7u8; 300]].concat();
        let b: Vec<u8> = [&[9u8; 5000][..], &block, &b"tail-b"[..]].concat();
        let found = discover(&a, &b).expect("block");
        assert_eq!(found, block);
        let h = hash64(&found);
        BLOCKS.lock().push((h, Arc::new(found)));
        for data in [&a, &b] {
            let enc = encode(data);
            assert!(enc.starts_with(MAGIC) && enc.len() < data.len() / 100);
            assert_eq!(decode(&enc).as_deref(), Some(&data[..]));
        }
        // Data without the block is stored whole.
        let c = b"short pipeline data".to_vec();
        assert_eq!(decode(&encode(&c)).as_deref(), Some(&c[..]));
    }
}

#[cfg(test)]
mod pipeline_binary_tests {
    use super::*;
    use crate::gpu::vk::pbin::Part;

    const GLOBAL: &[u8] = b"global-key-of-a-device";

    fn bins() -> Vec<(Vec<u8>, Vec<u8>)> {
        vec![(vec![1u8; 32], vec![9u8; 300]), (vec![2u8; 20], vec![7u8; 10])]
    }

    /// A file as `DSPBIN03` wrote it: no pipeline key after the fingerprint.
    fn v3_file(fp: u64) -> Vec<u8> {
        let mut w = Vec::new();
        w.extend_from_slice(PB_MAGIC_V3);
        w.extend_from_slice(&(GLOBAL.len() as u32).to_le_bytes());
        w.extend_from_slice(GLOBAL);
        w.extend_from_slice(&fp.to_le_bytes());
        w.extend_from_slice(&1u32.to_le_bytes());
        w.extend_from_slice(&4u32.to_le_bytes());
        w.extend_from_slice(b"kkkk");
        w.extend_from_slice(&3u64.to_le_bytes());
        w.extend_from_slice(b"abc");
        let h = fnv64(&w);
        w.extend_from_slice(&h.to_le_bytes());
        w
    }

    /// Every value of the check: same key, another key (a different length too), a file with no
    /// key, and a driver that gave none now.
    #[test]
    fn pipeline_binary_key_check_every_value() {
        let k1 = [1u8; 32];
        let mut k2 = k1;
        k2[31] ^= 1;
        assert_eq!(check_key(&k1, Some(&k1)), KeyCheck::Match);
        assert_eq!(check_key(&k1, Some(&k2)), KeyCheck::Differs);
        assert_eq!(check_key(&k1, Some(&k1[..16])), KeyCheck::Differs);
        assert_eq!(check_key(&k1[..16], Some(&k1)), KeyCheck::Differs);
        assert_eq!(check_key(&[], Some(&k1)), KeyCheck::Unkeyed);
        assert_eq!(check_key(&k1, None), KeyCheck::NoKeyNow);
        assert_eq!(check_key(&[], None), KeyCheck::NoKeyNow);
        // Only a match uses the binaries: the three others compile this one pipeline.
        for (stored, now) in [(&k1[..], Some(&k2[..])), (&[][..], Some(&k1[..])), (&k1[..], None)] {
            assert_ne!(check_key(stored, now), KeyCheck::Match);
        }
    }

    /// The file keeps the pipeline key; the binaries come back as they went in (must change
    /// nothing for them); another global key, other code or damage still refuse the file.
    #[test]
    fn pipeline_binary_file_keeps_the_key() {
        let _blocks = crate::mem::test_state::PCACHE.lock();
        let key = [0xABu8; 32];
        for pkey in [&key[..], &key[..1], &[][..]] {
            let enc = encode_pb(GLOBAL, 77, pkey, &bins());
            assert!(enc.starts_with(PB_MAGIC));
            let (parts, got) = decode_pb(&enc, GLOBAL, 77).expect("decodes");
            assert_eq!(got, pkey);
            assert_eq!(parts.len(), 2);
            assert!(matches!(&parts[0], Part::Own(k, d) if k == &vec![1u8; 32] && d == &vec![9u8; 300]));
            assert!(matches!(&parts[1], Part::Own(k, d) if k == &vec![2u8; 20] && d == &vec![7u8; 10]));
            assert!(decode_pb(&enc, b"another-device", 77).is_none());
            assert!(decode_pb(&enc, GLOBAL, 78).is_none());
            let mut bad = enc.clone();
            let mid = bad.len() / 2;
            bad[mid] ^= 0xFF;
            assert!(decode_pb(&bad, GLOBAL, 77).is_none());
        }
        // A key longer than VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR is no key: the file is refused.
        let long = encode_pb(GLOBAL, 77, &[5u8; 33], &bins());
        assert!(decode_pb(&long, GLOBAL, 77).is_none());
        // A shared binary stays a shared part.
        // (Empty data marks a shared binary stored before, `pbin::Fns::capture`.)
        let enc = encode_pb(GLOBAL, 77, &key, &[(vec![3u8; 8], Vec::new())]);
        let (parts, _) = decode_pb(&enc, GLOBAL, 77).unwrap();
        assert!(matches!(&parts[0], Part::Shared(k) if k == &vec![3u8; 8]));
    }

    /// A store made before keys were kept (`DSPBIN03`, binaries-mode.txt or not): the file still
    /// reads, with no key, so its pipeline compiles and is captured again with one.
    #[test]
    fn pipeline_binary_old_store_without_keys_recaptures() {
        let f = v3_file(5);
        let (parts, key) = decode_pb(&f, GLOBAL, 5).expect("an old file reads");
        assert!(key.is_empty());
        assert!(matches!(&parts[0], Part::Own(k, d) if k == b"kkkk" && d == b"abc"));
        let now = [4u8; 32];
        assert_eq!(check_key(&key, Some(&now)), KeyCheck::Unkeyed);
        // Its recapture is a file with the key, which then matches.
        let (_, key2) = decode_pb(&encode_pb(GLOBAL, 5, &now, &bins()), GLOBAL, 5).unwrap();
        assert_eq!(check_key(&key2, Some(&now)), KeyCheck::Match);
        // The old file's own checks still hold: other code is refused.
        assert!(decode_pb(&f, GLOBAL, 6).is_none());
    }

    /// The form of a binary file by its header, for every value: a keyed `DSPBIN04` file is the one
    /// kind that counts as stored cheaply; a `DSPBIN03` file, a `DSPBIN04` file with no key, another
    /// device's file, a key longer than the extension's maximum, a cut or foreign file do not.
    #[test]
    fn pipeline_binary_stored_cheap_forms() {
        let _blocks = crate::mem::test_state::PCACHE.lock();
        let key = [0xABu8; 32];
        let v4 = |g: &[u8], pk: &[u8]| encode_pb(g, 9, pk, &bins());
        // (Every length of a key up to the maximum: keyed.)
        for n in 1..=32usize {
            assert_eq!(pb_head_form(&v4(GLOBAL, &key[..n]), GLOBAL), PbForm::Keyed, "key of {n} bytes");
        }
        // No key: the old form of its own, `old_format_recapture`.
        assert_eq!(pb_head_form(&v4(GLOBAL, &[]), GLOBAL), PbForm::OldFormat);
        assert_eq!(pb_head_form(&v3_file(9), GLOBAL), PbForm::OldFormat);
        // A key longer than VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR.
        assert_eq!(pb_head_form(&v4(GLOBAL, &[1u8; 33]), GLOBAL), PbForm::Other);
        // Another device or driver's file, in either form.
        assert_eq!(pb_head_form(&v4(b"another-device", &key), GLOBAL), PbForm::Other);
        assert_eq!(pb_head_form(&v3_file(9), b"another-device"), PbForm::Other);
        // Cut short at every length (the header alone is read: a file shorter than it), foreign magic, empty.
        let full = v4(GLOBAL, &key);
        let head = 8 + 4 + GLOBAL.len() + 8 + 4;
        for n in 0..head {
            assert_eq!(pb_head_form(&full[..n], GLOBAL), PbForm::Other, "cut at {n}");
        }
        assert_eq!(pb_head_form(&full[..head], GLOBAL), PbForm::Keyed, "the header alone says Keyed");
        let mut foreign = full.clone();
        foreign[..8].copy_from_slice(b"DSPCDDP1");
        assert_eq!(pb_head_form(&foreign, GLOBAL), PbForm::Other);
        // From a real file: the file's form, and a missing file.
        let dir = std::env::temp_dir().join(format!("pb-form-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (a, b, c) = (dir.join("a.pb"), dir.join("b.pb"), dir.join("c.pb"));
        std::fs::write(&a, &full).unwrap();
        std::fs::write(&b, v3_file(9)).unwrap();
        assert_eq!(pb_file_form(&a, GLOBAL), PbForm::Keyed);
        assert_eq!(pb_file_form(&b, GLOBAL), PbForm::OldFormat);
        assert_eq!(pb_file_form(&c, GLOBAL), PbForm::Missing);
        let _ = std::fs::remove_file(&a);
        let _ = std::fs::remove_file(&b);
        let _ = std::fs::remove_dir(&dir);
        // Old-format files are named, and stored again with their key they are not.
        note_old_format('c', 0x1234);
        note_old_format('c', 0x1234);
        note_old_format('g', 0x1234);
        let n = old_format_pending();
        assert!(n >= 2);
        old_format_done('c', 0x1234);
        assert_eq!(old_format_pending(), n - 1);
        old_format_done('g', 0x1234);
        // A file stored again without a key (the driver gave none) is still the old form: `create_with` only
        // calls `old_format_done` for a non-empty key.
        let src = code(include_str!("pcache.rs").split("mod pipeline_binary_tests {").next().unwrap());
        assert!(src.contains("if !pkey.is_empty() {") && src.contains("old_format_done(kind, key);"));
        assert!(src.contains("old_format_recapture: {} files found without a pipeline key"));
    }

    /// The exit of the check's read for every mix of what four pipelines can be, and that a driver's
    /// refusal outranks a changed key.
    #[test]
    fn pipeline_binary_check_read_exit_every_mix() {
        for served in 0..=4u32 {
            for compiled in 0..=(4 - served) {
                for rekeyed in 0..=(4 - served - compiled) {
                    for errors in 0..=(4 - served - compiled - rekeyed) {
                        let missing = 4 - served - compiled - rekeyed - errors;
                        let c = ReadCounts { served, compiled, rekeyed, missing, errors };
                        let got = read_exit(&c, false);
                        let want = if served >= 3 {
                            0
                        } else if errors == 0 && compiled > 0 {
                            20
                        } else if errors == 0 && rekeyed > 0 {
                            23
                        } else {
                            21
                        };
                        assert_eq!(got, want, "{c:?}");
                        // The probe says 22 only when none of the four is stored and nothing else happened.
                        let p = read_exit(&c, true);
                        assert_eq!(p, if want == 21 && missing == 4 { 22 } else { want }, "probe {c:?}");
                    }
                }
            }
        }
        // Only keys changed: not a refusal.
        assert_eq!(read_exit(&ReadCounts { served: 0, compiled: 0, rekeyed: 4, missing: 0, errors: 0 }, false), 23);
        // A refusal and a changed key together: a refusal.
        assert_eq!(read_exit(&ReadCounts { served: 1, compiled: 1, rekeyed: 2, missing: 0, errors: 0 }, false), 20);
        // Three served: the store works, whatever the fourth was.
        assert_eq!(read_exit(&ReadCounts { served: 3, compiled: 0, rekeyed: 1, missing: 0, errors: 0 }, false), 0);
    }

    /// Non-comment lines of a source file.
    fn code(text: &str) -> String {
        text.lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("
")
    }

    /// No store-wide off switch is left: no code writes, reads or copies binaries-mode.txt, no
    /// session count turns binaries off, so a store that has the file (binaries = off) is used as
    /// any other and its pipelines are checked one by one.
    #[test]
    fn pipeline_binary_no_store_wide_off_switch() {
        let pc = code(include_str!("pcache.rs").split("mod pipeline_binary_tests {").next().unwrap());
        for gone in ["binaries-mode", "fn turn_binaries_off", "fn binaries_off_for", "fn note_refusal", "note_refusal()", "turn_binaries_off("] {
            assert!(!pc.contains(gone), "pcache.rs still has `{gone}`");
        }
        let vk = code(include_str!("vk/mod.rs"));
        assert!(!vk.contains("binaries-mode") && !vk.contains("binaries_off_for") && !vk.contains("store_off"), "vk::init reads the old mode file");
        let launcher = code(include_str!("../../../launcher/src/shaders.rs"));
        assert!(!launcher.contains("binaries-mode"), "the launcher copies or reads the old mode file");
    }

    /// Pipelines whose create info has no VkPipelineBinaryInfoKHR of binaries and no capture flag
    /// are what `create_with` is given: both call sites pass the create info itself.
    #[test]
    fn pipeline_binary_call_sites_pass_their_create_info() {
        let exec = code(include_str!("exec.rs"));
        assert!(exec.contains("&ci as *const vk::ComputePipelineCreateInfo as *const std::ffi::c_void, make)"));
        let draw = code(include_str!("exec/draw.rs"));
        assert!(draw.contains("create_with('g', hkey, fp, &gpci as *const vk::GraphicsPipelineCreateInfo as *const std::ffi::c_void"));
    }
}

/// `dsport --pb-test` (diagnosis): pipeline binaries on one small compute
/// pipeline with no title running: made, its binaries probed from the
/// driver's internal cache, then made with CAPTURE_DATA and its binaries
/// captured, each step logged before its call (the driver faulted in both
/// in runs, never under the validation layer).
/// `DS_SIM_COMPILE_DELAY_MS=<ms>[:<every>:<long ms>]` (a test, 2026-11-20): every pipeline the
/// driver compiles (not one from the store) takes that much longer, and every `every`-th one
/// `long ms` instead: a slower PC's driver (the other PC's took ~0.3 s a compute pipeline in its
/// menus, 3-21 s for its largest, 2026-11-19).
pub fn sim_compile_delay() {
    static D: OnceLock<Option<(u64, u64, u64)>> = OnceLock::new();
    static N: AtomicU64 = AtomicU64::new(0);
    let d = *D.get_or_init(|| {
        let v = std::env::var("DS_SIM_COMPILE_DELAY_MS").ok()?;
        let mut it = v.split(':').map(|x| x.trim().parse::<u64>().ok());
        let ms = it.next()??;
        Some((ms, it.next().flatten().unwrap_or(0), it.next().flatten().unwrap_or(ms)))
    });
    if let Some((ms, every, long)) = d {
        let n = N.fetch_add(1, Ordering::Relaxed) + 1;
        let w = if every > 0 && n % every == 0 { long } else { ms };
        std::thread::sleep(std::time::Duration::from_millis(w));
    }
}

/// `DS_SIM_PB_REFUSE=1` (a test of the fallback): stored binaries are treated as refused.
fn sim_refuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_SIM_PB_REFUSE").ok().as_deref() == Some("1"))
}

/// This device's shader binary id and pipeline cache id (`vk::init`; `offer::Offer::cache_identity`: the device's
/// shaderBinaryUUID or "none", and its pipelineCacheUUID, the ids Vulkan gives a stored binary or cache data to be valid for): the
/// store's binary mode is theirs, not the device's name or driver version.
static IDENTITY: OnceLock<(String, String)> = OnceLock::new();

pub fn set_identity(binary_id: &str, cache_id: &str) {
    let _ = IDENTITY.set((binary_id.to_string(), cache_id.to_string()));
}

// (Until 2026-12-10 the store had a pipeline-binary mode file, `binaries-mode.txt`, that switched
// binaries off for the card and driver after refusals: none of its code is left. A store that has
// the file keeps working, the file ignored: each pipeline's binaries are checked by their own
// pipeline key, `check_key`.)

/// `--pb-check write|read` (the launcher's check before a preparation, 2026-11-20): whether this
/// PC's driver takes what another process stored, as a game session must take the preparation's.
/// `write` makes the check's four compute pipelines through the store (their binaries, or with
/// binaries off their cache data, kept as any pipeline's); `read`, in the next process, makes
/// them again. Exit status of `read` (`read_exit`): 0 when at least three came from the store
/// without a compile, 20 when the driver compiled one again that it should have served (binaries
/// refused, binaries made for another driver key, or cache data that did not serve), 23 when what
/// was compiled again was only for its own pipeline key (the stored pipeline key is not the create
/// info's now, or the file had none: nothing the driver refused; this read stored those pipelines
/// again with their keys), 21 when nothing was stored; 1 Vulkan failed.
pub fn pb_check(phase: &str) -> i32 {
    // (No usable graphics card: the launcher ends the preparation at once, not after the steps
    // after it failed too.)
    if let Err(e) = super::vk::init() {
        crate::error!("pb-check: Vulkan: {e}");
        println!("pb-check = {}", crate::EXIT_NO_GPU);
        return crate::EXIT_NO_GPU as i32;
    }
    let c = ctx();
    // (`probe`, the launcher's at its start once a store is prepared: a read that changes nothing,
    // to find a store whose pipelines the driver no longer takes; 2026-11-20 night: this PC's
    // driver refused ~3,400 stored pipelines, binaries and cache data alike, after a Windows
    // session event, with the same driver and cache id.)
    let read = phase == "read" || phase == "probe";
    let binaries = c.pbin.is_some();
    let code = rdna::kernels::timestamp_store_many();
    let Ok(module) = (unsafe { c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Pcache) }) else { return 1 };
    let (mut served, mut compiled, mut rekeyed, mut missing) = (0u32, 0u32, 0u32, 0u32);
    let (mut errors, mut lost) = (0u32, false);
    for k in 0..4u32 {
        // (Four pipelines: the kernel's two buffers and k unused ones, so four layouts.)
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..2 + k)
            .map(|b| vk::DescriptorSetLayoutBinding::default().binding(b).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE))
            .collect();
        let Ok(set_layout) = (unsafe { c.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) }) else { return 1 };
        let layouts = [set_layout];
        let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 4 * (4 + 2 * rdna::kernels::TS_MANY) }];
        let Ok(layout) = (unsafe { c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&ranges), None) }) else { return 1 };
        let key = 0x5042_4348_4b00_0000u64 | k as u64;
        let fp = fingerprint(&[&code, &[k]]);
        // (This mode's file only: one the other mode left says nothing about this one.)
        let stored_before = stored_cheap('q', key);
        let pb = [PB[0].load(Ordering::Relaxed), PB[2].load(Ordering::Relaxed), PB_OTHER_KEY.load(Ordering::Relaxed)];
        let keys = [KEY[1].load(Ordering::Relaxed), KEY[2].load(Ordering::Relaxed)];
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        // (Cache data read: the driver must serve it without compiling, else the pipeline is not
        // made at all: pipelineCreationCacheControl.)
        let fail = read && !binaries;
        let flags = if fail { vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED } else { vk::PipelineCreateFlags::empty() };
        let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout).flags(flags);
        let make = |via: Via| -> Result<vk::Pipeline, String> {
            let mut ci = ci;
            let mut f2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(vk::PipelineCreateFlags2KHR::from_raw(ci.flags.as_raw() as u64 | super::vk::pbin::CAPTURE_DATA));
            if via.capture {
                ci = ci.push_next(&mut f2);
            }
            let bi;
            if let Some(b) = via.binaries {
                bi = super::vk::pbin::BinaryInfo { s_type: super::vk::pbin::ST_BINARY_INFO, p_next: ci.p_next, binary_count: b.len() as u32, p_binaries: b.as_ptr() };
                ci.p_next = &bi as *const super::vk::pbin::BinaryInfo as *const std::ffi::c_void;
            }
            unsafe { c.device.work_compute_pipelines(via.cache, &[ci], None, Site::Pcache) }.map(|v| v[0]).map_err(|(_, e)| format!("{e}"))
        };
        let r = create_with('q', key, fp, &ci as *const vk::ComputePipelineCreateInfo as *const std::ffi::c_void, make);
        let from_bins = PB[0].load(Ordering::Relaxed) > pb[0];
        let refused = PB[2].load(Ordering::Relaxed) > pb[1];
        let outcome = match (&r, binaries) {
            _ if !read => "made",
            (Ok(_), true) if from_bins => "from its binaries",
            (Ok(_), true) if refused => "its binaries refused, compiled again",
            // (Its stored pipeline key is not the create info's key now: that one pipeline compiles and is stored again.)
            (Ok(_), true) if KEY[1].load(Ordering::Relaxed) > keys[0] => "its pipeline key differs, compiled again",
            // (A file without a pipeline key: `old_format_recapture`.)
            (Ok(_), true) if KEY[2].load(Ordering::Relaxed) > keys[1] => "its stored file has no pipeline key, compiled again",
            // (Stored under another key of the driver's: the store is stale, as when refused. Stored
            // but for another fingerprint (the check's kernel changed in a new version) or damaged:
            // the check's own file is what does not hold, so it counts as not stored; the reviews
            // of 2026-11-21.)
            (Ok(_), true) if stored_before && PB_OTHER_KEY.load(Ordering::Relaxed) > pb[2] => "its stored binaries are for another driver key, compiled again",
            (Ok(_), true) if stored_before => "its stored file is stale or damaged, compiled",
            (Ok(_), true) => "no binaries stored, compiled",
            (Ok(_), false) => "served by its cache data",
            (Err(e), _) if e.contains("DEVICE_LOST") => "the device lost",
            (Err(e), false) if e.contains("COMPILE_REQUIRED") && stored_before => "its cache data did not serve it",
            (Err(e), false) if e.contains("COMPILE_REQUIRED") => "no cache data stored",
            (Err(_), _) => "failed",
        };
        crate::info!("pb-check {phase}: pipeline {k} ({}): {outcome}{}", if binaries { "binaries" } else { "cache data" }, r.as_ref().err().map(|e| format!(" ({e})")).unwrap_or_default());
        // (Errors are not refusals: a driver that fails pipelines, or a lost device, says nothing
        // about the store's way; the review of 2026-11-20: they had turned binaries off for good.)
        match outcome {
            "the device lost" => lost = true,
            "failed" => errors += 1,
            _ => {}
        }
        if read {
            match outcome {
                "from its binaries" | "served by its cache data" => served += 1,
                "no binaries stored, compiled" | "no cache data stored" | "its stored file is stale or damaged, compiled" => missing += 1,
                "its pipeline key differs, compiled again" | "its stored file has no pipeline key, compiled again" => rekeyed += 1,
                "the device lost" | "failed" => {}
                _ => compiled += 1,
            }
        }
        if let Ok(p) = r {
            unsafe { c.device.destroy_pipeline(p, None) };
        }
        unsafe {
            c.device.destroy_pipeline_layout(layout, None);
            c.device.destroy_descriptor_set_layout(set_layout, None);
        }
    }
    unsafe { c.device.destroy_shader_module(module, None) };
    if lost {
        crate::error!("pb-check {phase}: the graphics device was lost");
        println!("pb-check = 5");
        return crate::EXIT_DEVICE_LOST as i32;
    }
    if !read {
        // (The store not written, its drive full or its folder refusing writes: not the driver's
        // doing. Its own status, so the launcher says why and does not conclude that this PC's
        // driver keeps nothing (until 2026-11-20 night the read would have found nothing stored
        // and recorded "cannot help" for the driver for good).)
        let (fails, written) = (WRITE_FAILS.load(Ordering::Relaxed), WRITES_OK.load(Ordering::Relaxed));
        if fails > 0 && (store_full() || written == 0) {
            let code = if store_full() { crate::prepplay::EXIT_DISK_FULL } else { crate::prepplay::EXIT_UNWRITABLE };
            crate::error!("pb-check write: the store not written ({fails} files failed, {written} written, {} MiB free)", store_free_bytes().unwrap_or(0) >> 20);
            println!("pb-check = {code}");
            return code;
        }
        crate::info!("pb-check write: done ({}; {errors} failed)", if binaries { "binaries" } else { "cache data" });
        return if errors > 0 { 21 } else { 0 };
    }
    let code = read_exit(&ReadCounts { served, compiled, rekeyed, missing, errors }, phase == "probe");
    // (Binaries refused across processes: the pipelines that were compiled again have their binaries
    // and pipeline keys stored again by this read; nothing switches the store's binaries off.)
    crate::info!("pb-check {phase}: {served} served from the store, {compiled} compiled again (refused or another driver key), {rekeyed} compiled again for their pipeline key, {missing} not stored ({}): exit {code}", if binaries { "binaries" } else { "cache data" });
    println!("pb-check = {code}");
    code
}

/// What `pb_check`'s read found, by pipeline (four pipelines).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReadCounts {
    /// Made from the store without a compile.
    pub served: u32,
    /// The driver compiled it though the store held it for this pipeline key (binaries refused,
    /// binaries of another driver key, cache data that did not serve).
    pub compiled: u32,
    /// Compiled for its own pipeline key only (the stored key differs, or the file has none).
    pub rekeyed: u32,
    /// Not stored (or stale or damaged).
    pub missing: u32,
    /// Failed pipelines.
    pub errors: u32,
}

/// The exit status of a read (documented at `pb_check`): 0, 20, 23, 22 (a probe that found none
/// of the four stored) or 21. A pipeline compiled again for its key alone is not a refusal by the
/// driver (23); any pipeline the driver refused makes it 20 whatever else was found.
pub(crate) fn read_exit(c: &ReadCounts, probe: bool) -> i32 {
    if c.served >= 3 {
        0
    } else if c.errors == 0 && c.compiled > 0 {
        20
    } else if c.errors == 0 && c.rekeyed > 0 {
        23
    } else if probe && c.missing == 4 {
        // (The check's pipelines are not in the store: the probe cannot tell; the launcher has the
        // check run again at the next preparation.)
        22
    } else {
        21
    }
}

pub fn pb_test() -> i32 {
    if let Err(e) = super::vk::init() {
        crate::error!("pb-test: Vulkan: {e}");
        return 1;
    }
    let c = ctx();
    let Some(pb) = c.pbin.as_ref() else {
        crate::error!("pb-test: pipeline binaries are off (DS_PIPELINE_BINARIES=1)");
        return 1;
    };
    unsafe {
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..2)
            .map(|b| vk::DescriptorSetLayoutBinding::default().binding(b).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE))
            .collect();
        let Ok(set_layout) = c.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) else { return 1 };
        let layouts = [set_layout];
        let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 4 * (4 + 2 * rdna::kernels::TS_MANY) }];
        let Ok(layout) = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&ranges), None) else { return 1 };
        let code = rdna::kernels::timestamp_store_many();
        let Ok(module) = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Pcache) else { return 1 };
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
        crate::info!("pb-test: making the pipeline");
        let p1 = c.device.work_compute_pipelines(vk::PipelineCache::null(), &[ci], None, Site::Pcache);
        crate::info!("pb-test: made: {:?}", p1.as_ref().map(|v| v[0]).map_err(|e| e.1));
        if std::env::var("DS_PB_TEST").ok().as_deref() != Some("capture") {
            crate::info!("pb-test: probing its binaries by its create info");
            let r = pb.probe(&ci as *const vk::ComputePipelineCreateInfo as *const std::ffi::c_void);
            crate::info!("pb-test: probed: {:?}", r.as_ref().map(|v| v.iter().map(|b| (b.0.len(), b.1.len())).collect::<Vec<_>>()));
        }
        let mut f2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(vk::PipelineCreateFlags2KHR::from_raw(super::vk::pbin::CAPTURE_DATA));
        let ci2 = ci.push_next(&mut f2);
        crate::info!("pb-test: making it with CAPTURE_DATA");
        let p2 = c.device.work_compute_pipelines(vk::PipelineCache::null(), &[ci2], None, Site::Pcache);
        crate::info!("pb-test: made: {:?}", p2.as_ref().map(|v| v[0]).map_err(|e| e.1));
        if let Ok(v) = &p2 {
            crate::info!("pb-test: capturing its binaries");
            let r = pb.capture(v[0], &|_| false);
            crate::info!("pb-test: captured: {:?}", r.as_ref().map(|v| v.iter().map(|b| (b.0.len(), b.1.len())).collect::<Vec<_>>()));
        }
        c.device.destroy_shader_module(module, None);
    }
    crate::info!("pb-test: done");
    0
}

/// The read-only session's child process (`storero`'s tests): the store traffic of one session
/// on the stores `storero::tests` prepared.
#[cfg(test)]
mod storero_tests {
    use super::*;

    #[test]
    fn child() {
        let Some((ro, root)) = crate::gpu::storero::child() else { return };
        let dir = root.join("pipelines");
        set_dir(dir.clone());
        // (A read-only session creates no folder: a store that is not there is read as empty.)
        assert!(BIN_DIR.get().is_some());
        assert_eq!(write_file(&dir.join("c0000000000000007.bin"), b"pipeline bytes"), !ro);
        set_identity("device", "cache id");
        discard_refused(&dir.join("c0000000000000001.bin"));
        clear_crash_suspects_keep_inflight();
        // (The start-up prune and conversion run on a thread of their own.)
        std::thread::sleep(std::time::Duration::from_millis(1500));
    }
}
