//! The pipeline store (docs/NATIVE-DESIGN.md 9 step 3), in the single pipeline cache file's place:
//! one file a pipeline (`<kind><key>.pcd`) holding the data of an empty cache of its own that the
//! driver filled when it compiled the pipeline, the key a hash of what the driver is given (the
//! stages' code, the layout's bindings, the fixed state: `Key`). Each pipeline's data on this
//! driver carries the same ~2 MiB block (the driver's own), kept once (`<hash>.blk`, found by
//! comparing two pipelines' data) and left out of the files; a file's own part is checked by its
//! hash. A pipeline is made from its file with `FAIL_ON_PIPELINE_COMPILE_REQUIRED` where the
//! device has `pipelineCreationCacheControl`, so the driver says when the data does not make it
//! (another driver, other code under the key) and it is compiled and written again; without the
//! feature a creation from a file that took `SLOW` or longer counts as one. The driver's own cache
//! is off for the device while the store is on (`gpu::Gpu::new`), so a file's data makes its
//! pipeline alone (main found data the driver's reset cache lacked compiled anyway, 2026-11-08,
//! with that cache on). The files used longest ago go when the store is over its budget, on a
//! thread at the start; a file's use is marked by its time, set on a thread of its own.
//!
//! Measured on 2026-12-05 (NVIDIA 621.40, NATIVE-FINDINGS.md "The store's form"): another process
//! makes a pipeline from its file's data in ~0.3 ms holding ~0.10 MiB of host memory (from the
//! driver's binaries ~0.85 ms and ~2.26 MiB; through one whole cache kept alive ~1.46 MiB).

use ash::vk;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// A file: the magic, the shared block's offset and length in the data (u32 each; length 0:
/// none) and its hash, the hash of the file's own part, then that part (the data before and after
/// the block).
const MAGIC: &[u8; 8] = b"NPCD0001";
const HEADER: usize = 8 + 4 + 4 + 8 + 8;
/// The shortest block kept apart.
const MIN_BLOCK: usize = 1 << 20;
/// A creation from a file that took this long compiled (where the driver cannot be asked).
const SLOW: Duration = Duration::from_millis(20);
/// Blocks kept at the start (a driver makes one; the oldest go).
const BLOCKS_KEPT: usize = 8;

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

const PRIME: u64 = 0x100_0000_01b3;

/// A store key: a hash of what the driver is given, fed in order (FNV-1a by byte for the small
/// parts, a multiply-rotate step by word for code), its bits mixed at the end. A
/// `std::hash::Hasher`, so a `#[derive(Hash)]` state feeds it field by field, the same in every
/// build of the same types.
#[derive(Clone, Copy)]
pub struct Key(u64);

impl Key {
    pub fn new(kind: &[u8]) -> Key {
        let mut k = Key(0xcbf2_9ce4_8422_2325);
        k.bytes(kind);
        k
    }

    pub fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0 ^ x as u64).wrapping_mul(PRIME);
        }
    }

    /// Code, by word.
    pub fn words(&mut self, w: &[u32]) {
        self.u64(w.len() as u64);
        for &x in w {
            self.0 = (self.0.rotate_left(23) ^ x as u64).wrapping_mul(PRIME);
        }
    }

    pub fn u64(&mut self, x: u64) {
        self.bytes(&x.to_le_bytes());
    }

    /// The key.
    pub fn get(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        h ^ (h >> 33)
    }
}

impl std::hash::Hasher for Key {
    fn write(&mut self, bytes: &[u8]) {
        self.bytes(bytes)
    }

    fn finish(&self) -> u64 {
        self.get()
    }
}

/// A hash of data (blocks and files' own parts), by 8-byte word.
fn hash_bytes(b: &[u8]) -> u64 {
    let mut k = Key::new(b"");
    let mut it = b.chunks_exact(8);
    for c in &mut it {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        k.0 = (k.0.rotate_left(23) ^ w).wrapping_mul(PRIME);
    }
    k.bytes(it.remainder());
    k.get()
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

/// A run of `b` of at least MIN_BLOCK bytes that `a` also holds, grown from 64-byte windows near
/// the middle of `b` (each place in `a` tried: the data may repeat short patterns).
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

/// A file of `data`, without `block` (its offset, length and hash) when given.
fn pack(data: &[u8], block: Option<(usize, usize, u64)>) -> Vec<u8> {
    let (o, n, h) = block.unwrap_or((0, 0, 0));
    let mut out = Vec::with_capacity(HEADER + data.len() - n);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(o as u32).to_le_bytes());
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&h.to_le_bytes());
    out.extend_from_slice(&[0; 8]);
    out.extend_from_slice(&data[..o]);
    out.extend_from_slice(&data[o + n..]);
    let own = hash_bytes(&out[HEADER..]);
    out[24..32].copy_from_slice(&own.to_le_bytes());
    out
}

/// A file's data as decoded, and where its block lies in it (offset and hash; None: no block, or
/// not known to be in place).
#[derive(Default)]
struct Decoded {
    data: Vec<u8>,
    block_at: Option<(usize, u64)>,
}

thread_local! {
    /// This thread's buffer for a file's data (~2 MiB with the block, which a fresh allocation
    /// would commit page by page at every creation): when the last file of the thread put the
    /// same block at the same place, only the pipeline's own bytes around it are copied.
    static DATA: std::cell::RefCell<Decoded> = std::cell::RefCell::new(Decoded::default());
}

/// How a pipeline was made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Made {
    /// From its file, nothing compiled.
    Stored,
    /// Compiled: no file (or one that does not read: its block gone, its hash wrong).
    Compiled,
    /// Compiled: the driver refused its file's data (a driver update, other code under the key).
    Refused,
}

// `Store::stats`: counts and their times (ns) or bytes.
const S_STORED: usize = 0;
const S_COMPILED: usize = 2;
const S_REFUSED: usize = 4;
const S_WRITTEN: usize = 6;
const S_WRITE_FAILS: usize = 8;
const S_READ_NS: usize = 9;
const S_KEEP_NS: usize = 10;
const S_UNREADABLE: usize = 11;
const S_PRUNED: usize = 12;
const S_FILES: usize = 13;
const S_FILE_MIB: usize = 14;
const S_BLOCKS: usize = 15;

pub struct Store {
    dir: PathBuf,
    /// The driver says whether a file's data makes the pipeline (`pipelineCreationCacheControl`:
    /// `FAIL_ON_PIPELINE_COMPILE_REQUIRED`, the caches externally synchronized).
    ask: bool,
    read_only: bool,
    blocks: Mutex<Vec<(u64, Arc<Vec<u8>>)>>,
    /// The last data written whole: a shared block is found by comparing two.
    last_whole: Mutex<Option<Vec<u8>>>,
    touch: Arc<Mutex<Vec<PathBuf>>>,
    toucher: std::sync::Once,
    tmp: AtomicU64,
    /// [made from their files, ns; compiled without one, ns; refused and compiled, ns (the try
    /// and the compile); files written, bytes; write failures; ns reading and decoding files;
    /// ns reading the data back and writing it; files that did not read; files pruned at the
    /// start; files and MiB at the start; blocks].
    stats: [AtomicU64; 16],
    /// What the runtime logs (`take_notes`): blocks stored, write failures, the pruning.
    notes: Mutex<Vec<String>>,
}

impl Store {
    /// The store in `dir` (made if missing; None when it cannot be), `ask` the device's
    /// `pipelineCreationCacheControl`, `read_only` writing nothing. Its blocks are read, and the
    /// files used longest ago removed on a thread while it is over `budget` bytes.
    pub fn open(dir: PathBuf, ask: bool, read_only: bool, budget: u64) -> Option<Arc<Store>> {
        std::fs::create_dir_all(&dir).ok()?;
        let s = Arc::new(Store {
            dir,
            ask,
            read_only,
            blocks: Mutex::new(Vec::new()),
            last_whole: Mutex::new(None),
            touch: Arc::new(Mutex::new(Vec::new())),
            toucher: std::sync::Once::new(),
            tmp: AtomicU64::new(0),
            stats: Default::default(),
            notes: Mutex::new(Vec::new()),
        });
        s.load_blocks();
        let s2 = s.clone();
        let _ = std::thread::Builder::new().name("native-store-prune".into()).spawn(move || s2.prune(budget));
        Some(s)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn add(&self, i: usize, n: u64) {
        self.stats[i].fetch_add(n, Ordering::Relaxed);
    }

    fn add2(&self, i: usize, t: Duration) {
        self.stats[i].fetch_add(1, Ordering::Relaxed);
        self.stats[i + 1].fetch_add(t.as_nanos() as u64, Ordering::Relaxed);
    }

    fn note(&self, s: String) {
        let mut n = lock(&self.notes);
        if n.len() < 64 {
            n.push(s);
        }
    }

    /// The notes since the last call.
    pub fn take_notes(&self) -> Vec<String> {
        std::mem::take(&mut *lock(&self.notes))
    }

    fn block_path(&self, h: u64) -> PathBuf {
        self.dir.join(format!("{h:016x}.blk"))
    }

    /// The blocks stored so far, the newest BLOCKS_KEPT (by their files' times) kept.
    fn load_blocks(&self) {
        let Ok(rd) = std::fs::read_dir(&self.dir) else { return };
        let mut found: Vec<(std::time::SystemTime, u64, PathBuf)> = rd
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                let h = name.strip_suffix(".blk").and_then(|x| u64::from_str_radix(x, 16).ok())?;
                Some((e.metadata().ok()?.modified().ok()?, h, e.path()))
            })
            .collect();
        found.sort_by_key(|f| std::cmp::Reverse(f.0));
        for (i, (_, h, p)) in found.into_iter().enumerate() {
            if i >= BLOCKS_KEPT {
                if !self.read_only {
                    let _ = std::fs::remove_file(&p);
                }
                continue;
            }
            let _ = self.block(h);
        }
    }

    /// The block of hash `h` (from its file when first needed).
    fn block(&self, h: u64) -> Option<Arc<Vec<u8>>> {
        if let Some((_, b)) = lock(&self.blocks).iter().find(|(k, _)| *k == h) {
            return Some(b.clone());
        }
        let data = std::fs::read(self.block_path(h)).ok()?;
        if hash_bytes(&data) != h {
            return None;
        }
        let b = Arc::new(data);
        let mut g = lock(&self.blocks);
        if let Some((_, b)) = g.iter().find(|(k, _)| *k == h) {
            return Some(b.clone());
        }
        g.push((h, b.clone()));
        self.stats[S_BLOCKS].store(g.len() as u64, Ordering::Relaxed);
        Some(b)
    }

    /// A file of `data`: without a known block when it holds one (a new block is found by
    /// comparing it with the last data written whole, and stored).
    fn encode(&self, data: &[u8]) -> Vec<u8> {
        let known: Vec<(u64, Arc<Vec<u8>>)> = lock(&self.blocks).clone();
        for (h, b) in &known {
            if let Some(o) = find_from(data, b, 0) {
                return pack(data, Some((o, b.len(), *h)));
            }
        }
        if self.read_only {
            return pack(data, None);
        }
        let prev = lock(&self.last_whole).replace(data.to_vec());
        if let Some(prev) = prev {
            if let Some(b) = discover(&prev, data) {
                let h = hash_bytes(&b);
                if std::fs::write(self.block_path(h), &b).is_ok() {
                    self.note(format!("the pipeline store: a {} KiB block every pipeline's data holds is kept once ({h:016x}.blk)", b.len() >> 10));
                    let o = find_from(data, &b, 0);
                    let n = b.len();
                    {
                        let mut g = lock(&self.blocks);
                        g.push((h, Arc::new(b)));
                        self.stats[S_BLOCKS].store(g.len() as u64, Ordering::Relaxed);
                    }
                    *lock(&self.last_whole) = None;
                    if let Some(o) = o {
                        return pack(data, Some((o, n, h)));
                    }
                }
            }
        }
        pack(data, None)
    }

    /// A file's data into `out` (its buffer kept): false when the file does not read (not a
    /// store file, its own part's hash wrong, its block missing).
    fn decode_into(&self, file: &[u8], out: &mut Decoded) -> bool {
        if file.len() < HEADER || &file[..8] != MAGIC {
            return false;
        }
        let u32_at = |i: usize| u32::from_le_bytes(file[i..i + 4].try_into().unwrap()) as usize;
        let u64_at = |i: usize| u64::from_le_bytes(file[i..i + 8].try_into().unwrap());
        let (o, n, h, own) = (u32_at(8), u32_at(12), u64_at(16), u64_at(24));
        let rest = &file[HEADER..];
        if o > rest.len() || hash_bytes(rest) != own {
            return false;
        }
        if n == 0 {
            out.data.clear();
            out.data.extend_from_slice(rest);
            out.block_at = None;
            return true;
        }
        let Some(b) = self.block(h) else { return false };
        if b.len() != n {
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

    /// Whether the store holds a file for `key` (made from it unless the driver refuses it).
    pub fn has(&self, kind: char, key: u64) -> bool {
        self.dir.join(format!("{kind}{key:016x}.pcd")).exists()
    }

    /// The pipeline of `key` (`kind`: 'c' compute, 'g' graphics, 'i' the executor's own), made
    /// by `create` (given the cache and the creation flags to use) from its file when the driver
    /// takes it, else compiled through an empty cache of its own whose data becomes its file.
    pub fn make(&self, d: &ash::Device, kind: char, key: u64, create: &dyn Fn(vk::PipelineCache, vk::PipelineCreateFlags) -> Result<vk::Pipeline, vk::Result>) -> Result<(vk::Pipeline, Made), vk::Result> {
        let t0 = Instant::now();
        let path = self.dir.join(format!("{kind}{key:016x}.pcd"));
        let file = std::fs::read(&path).unwrap_or_default();
        // (Taken out of the thread's slot while in use: `create` could make another pipeline.)
        let mut dec = DATA.with(|b| std::mem::take(&mut *b.borrow_mut()));
        let readable = !file.is_empty() && self.decode_into(&file, &mut dec);
        if !file.is_empty() && !readable {
            self.add(S_UNREADABLE, 1);
        }
        self.add(S_READ_NS, t0.elapsed().as_nanos() as u64);
        let cflags = if self.ask { vk::PipelineCacheCreateFlags::EXTERNALLY_SYNCHRONIZED } else { vk::PipelineCacheCreateFlags::empty() };
        let mut refused = false;
        let mut tried = Duration::ZERO;
        if readable {
            let t = Instant::now();
            match unsafe { d.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().flags(cflags).initial_data(&dec.data), None) } {
                Ok(cache) => {
                    let flags = if self.ask { vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED } else { vk::PipelineCreateFlags::empty() };
                    let r = create(cache, flags);
                    let took = t.elapsed();
                    match r {
                        Ok(p) if self.ask || took < SLOW => {
                            unsafe { d.destroy_pipeline_cache(cache, None) };
                            DATA.with(|b| *b.borrow_mut() = dec);
                            self.touch_later(path);
                            self.add2(S_STORED, took);
                            return Ok((p, Made::Stored));
                        }
                        Ok(p) => {
                            // (Compiled although its data was given: the data read back and kept.)
                            DATA.with(|b| *b.borrow_mut() = dec);
                            self.keep(d, cache, &path);
                            unsafe { d.destroy_pipeline_cache(cache, None) };
                            self.add2(S_REFUSED, t0.elapsed());
                            return Ok((p, Made::Refused));
                        }
                        Err(vk::Result::PIPELINE_COMPILE_REQUIRED) => {
                            refused = true;
                            tried = took;
                            unsafe { d.destroy_pipeline_cache(cache, None) };
                        }
                        Err(e) => {
                            unsafe { d.destroy_pipeline_cache(cache, None) };
                            DATA.with(|b| *b.borrow_mut() = dec);
                            return Err(e);
                        }
                    }
                }
                Err(_) => refused = true,
            }
        }
        DATA.with(|b| *b.borrow_mut() = dec);
        let t = Instant::now();
        let cache = unsafe { d.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().flags(cflags), None) }.unwrap_or(vk::PipelineCache::null());
        let r = create(cache, vk::PipelineCreateFlags::empty());
        let took = t.elapsed();
        if cache != vk::PipelineCache::null() {
            if r.is_ok() {
                self.keep(d, cache, &path);
            }
            unsafe { d.destroy_pipeline_cache(cache, None) };
        }
        let p = r?;
        if refused {
            self.add2(S_REFUSED, took + tried);
        } else {
            self.add2(S_COMPILED, took);
        }
        Ok((p, if refused { Made::Refused } else { Made::Compiled }))
    }

    /// `cache`'s data written to `path`.
    fn keep(&self, d: &ash::Device, cache: vk::PipelineCache, path: &Path) {
        if self.read_only {
            return;
        }
        let t = Instant::now();
        if let Ok(data) = unsafe { d.get_pipeline_cache_data(cache) } {
            let enc = self.encode(&data);
            if self.write_file(path, &enc) {
                self.add(S_WRITTEN, 1);
                self.add(S_WRITTEN + 1, enc.len() as u64);
            }
        }
        self.add(S_KEEP_NS, t.elapsed().as_nanos() as u64);
    }

    /// A file written (a temporary name first: two threads may make the same pipeline).
    fn write_file(&self, p: &Path, bytes: &[u8]) -> bool {
        let tmp = p.with_extension(format!("{}.tmp", self.tmp.fetch_add(1, Ordering::Relaxed)));
        match std::fs::write(&tmp, bytes).and_then(|_| std::fs::rename(&tmp, p)) {
            Ok(()) => true,
            Err(e) => {
                if self.stats[S_WRITE_FAILS].fetch_add(1, Ordering::Relaxed) < 8 {
                    self.note(format!("the pipeline store: {} not written: {e}", p.display()));
                }
                let _ = std::fs::remove_file(&tmp);
                false
            }
        }
    }

    /// A file used as it was: its time set on the store's own thread (for the pruning; ~0.2 ms a
    /// file on the making thread otherwise).
    fn touch_later(&self, p: PathBuf) {
        if self.read_only {
            return;
        }
        let list = self.touch.clone();
        self.toucher.call_once(move || {
            let _ = std::thread::Builder::new().name("native-store-touch".into()).spawn(move || loop {
                std::thread::sleep(Duration::from_secs(2));
                let due = std::mem::take(&mut *lock(&list));
                for p in due {
                    if let Ok(f) = std::fs::File::options().write(true).open(&p) {
                        let _ = f.set_modified(std::time::SystemTime::now());
                    }
                }
            });
        });
        lock(&self.touch).push(p);
    }

    /// The files used longest ago removed while the store is over `budget` bytes (to three
    /// quarters of it), and temporary files of interrupted writes.
    fn prune(&self, budget: u64) {
        let Ok(rd) = std::fs::read_dir(&self.dir) else { return };
        let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = Vec::new();
        for e in rd.flatten() {
            let p = e.path();
            let Ok(m) = e.metadata() else { continue };
            let Ok(t) = m.modified() else { continue };
            match p.extension().and_then(|x| x.to_str()) {
                Some("pcd") => files.push((t, m.len(), p)),
                Some("tmp") if !self.read_only && t.elapsed().is_ok_and(|a| a > Duration::from_secs(3600)) => {
                    let _ = std::fs::remove_file(&p);
                }
                _ => {}
            }
        }
        let mut total: u64 = files.iter().map(|f| f.1).sum();
        self.stats[S_FILES].store(files.len() as u64, Ordering::Relaxed);
        self.stats[S_FILE_MIB].store(total >> 20, Ordering::Relaxed);
        if total <= budget || self.read_only {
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
        self.add(S_PRUNED, removed);
        self.note(format!("the pipeline store: {removed} files used longest ago removed, {} MiB left (its budget {} MiB)", total >> 20, budget >> 20));
    }

    /// The store's counts: pipelines made from their files, compiled without one, refused, and
    /// the files written.
    pub fn counts(&self) -> (u64, u64, u64, u64) {
        let g = |i: usize| self.stats[i].load(Ordering::Relaxed);
        (g(S_STORED), g(S_COMPILED), g(S_REFUSED), g(S_WRITTEN))
    }

    /// A line for the log.
    pub fn status(&self) -> String {
        let g = |i: usize| self.stats[i].load(Ordering::Relaxed);
        let each = |i: usize| if g(i) == 0 { 0.0 } else { g(i + 1) as f64 / g(i) as f64 / 1e6 };
        format!(
            "the pipeline store: {} made from their files ({:.2} ms each), {} compiled without one ({:.1} ms each), {} refused by the driver and compiled ({:.1} ms each); {} files written ({:.1} MiB), {} not written, {} that did not read; reading files {:.0} ms, keeping data {:.0} ms; at the start {} files of {} MiB, {} pruned, {} blocks; the driver asked: {}",
            g(S_STORED),
            each(S_STORED),
            g(S_COMPILED),
            each(S_COMPILED),
            g(S_REFUSED),
            each(S_REFUSED),
            g(S_WRITTEN),
            g(S_WRITTEN + 1) as f64 / 1048576.0,
            g(S_WRITE_FAILS),
            g(S_UNREADABLE),
            g(S_READ_NS) as f64 / 1e6,
            g(S_KEEP_NS) as f64 / 1e6,
            g(S_FILES),
            g(S_FILE_MIB),
            g(S_PRUNED),
            g(S_BLOCKS),
            self.ask
        )
    }
}

/// Whether the store is to be used: not with `DS_NATIVE_STORE=0` or `DS_NATIVE_COLD=1` (every
/// module unique to the boot: nothing a later boot could use).
pub fn wanted() -> bool {
    std::env::var("DS_NATIVE_STORE").ok().as_deref() != Some("0") && crate::gpu::cold().is_none()
}

/// The device made next serves a store (`set_device_for_store`, the runtime's, before
/// `gpu::Gpu::new`): the driver's own cache is turned off for it where the driver lets it be.
/// Tools' devices keep it.
static DEVICE_FOR_STORE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_device_for_store() {
    DEVICE_FOR_STORE.store(true, Ordering::Relaxed);
}

pub fn device_for_store() -> bool {
    DEVICE_FOR_STORE.load(Ordering::Relaxed) && wanted()
}

/// The store's budget: `DS_NATIVE_STORE_MIB`, 2048 by default.
pub fn budget() -> u64 {
    std::env::var("DS_NATIVE_STORE_MIB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(2048) << 20
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_and_decode() {
        let dir = std::env::temp_dir().join(format!("native-store-test-{}", std::process::id()));
        let s = Store::open(dir.clone(), true, false, 1 << 30).unwrap();
        // Two datas sharing a block of MIN_BLOCK + 100 bytes at different places.
        let block: Vec<u8> = (0..MIN_BLOCK + 100).map(|i| (i * 7 + i / 251) as u8).collect();
        let mut a = vec![1u8; 36];
        a.extend_from_slice(&block);
        a.extend_from_slice(&[2u8; 500]);
        let mut b = vec![3u8; 80];
        b.extend_from_slice(&block);
        b.extend_from_slice(&[4u8; 300]);
        let fa = s.encode(&a);
        assert_eq!(fa.len(), HEADER + a.len());
        let fb = s.encode(&b);
        assert_eq!(fb.len(), HEADER + 380);
        let mut out = Decoded::default();
        assert!(s.decode_into(&fb, &mut out));
        assert_eq!(out.data, b);
        assert!(s.decode_into(&fa, &mut out));
        assert_eq!(out.data, a);
        // The block in place: only the own bytes copied.
        let fc = s.encode(&b);
        assert!(s.decode_into(&fc, &mut out));
        assert!(s.decode_into(&fc, &mut out));
        assert_eq!(out.data, b);
        // A damaged file does not read.
        let mut bad = fc.clone();
        let last = bad.len() - 1;
        bad[last] ^= 1;
        assert!(!s.decode_into(&bad, &mut out));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn keys_differ() {
        let mut a = Key::new(b"c");
        a.words(&[1, 2, 3]);
        let mut b = Key::new(b"c");
        b.words(&[1, 2, 4]);
        assert_ne!(a.get(), b.get());
        let mut c = Key::new(b"c");
        c.words(&[1, 2, 3]);
        assert_eq!(a.get(), c.get());
    }
}
