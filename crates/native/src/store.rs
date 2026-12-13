//! The pipeline store (docs/NATIVE-DESIGN.md 9 step 3), in the single pipeline cache file's place:
//! a record a pipeline holding the data of an empty cache of its own that the driver filled when
//! it compiled the pipeline, the key a hash of what the driver is given (the stages' code, the
//! layout's bindings, the fixed state: `Key`). Each pipeline's data on this driver carries the
//! same ~2 MiB block (the driver's own), kept once (`<hash>.blk`, found by comparing two
//! pipelines' data) and left out of the records; a record's own part is checked by its hash. A
//! pipeline is made from its record with `FAIL_ON_PIPELINE_COMPILE_REQUIRED` where the device has
//! `pipelineCreationCacheControl`, so the driver says when the data does not make it (another
//! driver, other code under the key) and it is compiled and kept again; without the feature a
//! creation that took `SLOW` or longer counts as a compile. The driver's own cache is off for the
//! device while the store is on (`gpu::Gpu::new`), so a record's data makes its pipeline alone
//! (main found data the driver's reset cache lacked compiled anyway, 2026-11-08, with that cache
//! on).
//!
//! The records live in append-only packs (`pack-<n>.dat`, up to `PACK_MAX` each) named by an
//! append-only index (`index.dat`: fixed entries, a record put or its use in a session, each
//! checked by its hash, a torn tail dropped), read whole at the start: a file a pipeline cost
//! ~2.5 ms to open and read on a cold start on this NVMe drive (0.08 ms warm; the store's first
//! form, 2026-12-05), packs one open a session. A session's number is kept in `session.txt`, and
//! the index notes in which session each record was last used. At the start, when the packs are
//! over the budget (the most recently used records kept, to three quarters of it) or mostly
//! records written over again (all live ones kept), the records kept are copied to new packs under
//! a new index and the old packs removed.
//!
//! Measured on 2026-12-05 (NVIDIA 621.40, NATIVE-FINDINGS.md "The store's form"): another process
//! makes a pipeline from its data in ~0.3 ms holding ~0.10 MiB of host memory (from the driver's
//! binaries ~0.85 ms and ~2.26 MiB; through one whole cache kept alive ~1.46 MiB).

use ash::vk;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

/// A record's data: the magic, the shared block's offset and length in the data (u32 each;
/// length 0: none) and its hash, the hash of the record's own part, then that part (the data
/// before and after the block).
const MAGIC: &[u8; 8] = b"NPCD0001";
const HEADER: usize = 8 + 4 + 4 + 8 + 8;
/// The shortest block kept apart.
const MIN_BLOCK: usize = 1 << 20;
/// A creation from a record that took this long compiled (where the driver cannot be asked).
const SLOW: Duration = Duration::from_millis(20);
/// Blocks kept at the start (a driver makes one; the oldest go).
const BLOCKS_KEPT: usize = 8;
/// A pack's record: the magic, the pipeline's kind, three bytes of padding, its key and the
/// data's length, then the data (a pack reads without its index).
const REC_MAGIC: &[u8; 4] = b"NPRK";
const REC_HEADER: usize = 4 + 1 + 3 + 8 + 4 + 4;
/// A pack's size before the next is begun.
const PACK_MAX: u64 = 1 << 30;
/// An index entry: its type, the kind, padding, the session, the key, the record's offset, pack
/// and length, the hash of all before it (its low 32 bits), padding.
const IDX_LEN: usize = 40;
const IDX_PUT: u8 = 1;
const IDX_USE: u8 = 2;
/// Packs smaller than this are never compacted.
#[cfg(not(test))]
const COMPACT_MIN: u64 = 64 << 20;
#[cfg(test)]
const COMPACT_MIN: u64 = 1 << 10;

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

/// A hash of data (blocks, records' own parts, index entries), by 8-byte word.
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

/// A record's data of `data`, without `block` (its offset, length and hash) when given.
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

#[cfg(windows)]
fn read_at(f: &std::fs::File, buf: &mut [u8], off: u64) -> std::io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(f, buf, off)
}

#[cfg(unix)]
fn read_at(f: &std::fs::File, buf: &mut [u8], off: u64) -> std::io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(f, buf, off)
}

#[cfg(windows)]
fn write_at(f: &std::fs::File, buf: &[u8], off: u64) -> std::io::Result<usize> {
    std::os::windows::fs::FileExt::seek_write(f, buf, off)
}

#[cfg(unix)]
fn write_at(f: &std::fs::File, buf: &[u8], off: u64) -> std::io::Result<usize> {
    std::os::unix::fs::FileExt::write_at(f, buf, off)
}

fn read_exact_at(f: &std::fs::File, mut buf: &mut [u8], mut off: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        match read_at(f, buf, off)? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n => {
                buf = &mut buf[n..];
                off += n as u64;
            }
        }
    }
    Ok(())
}

fn write_all_at(f: &std::fs::File, mut buf: &[u8], mut off: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        match write_at(f, buf, off)? {
            0 => return Err(std::io::ErrorKind::WriteZero.into()),
            n => {
                buf = &buf[n..];
                off += n as u64;
            }
        }
    }
    Ok(())
}

/// An index entry of `t` for `kind`, `key` in `session` (a put's record at `loc`).
fn idx_entry(t: u8, kind: u8, session: u32, key: u64, loc: Loc) -> [u8; IDX_LEN] {
    let mut e = [0u8; IDX_LEN];
    e[0] = t;
    e[1] = kind;
    e[4..8].copy_from_slice(&session.to_le_bytes());
    e[8..16].copy_from_slice(&key.to_le_bytes());
    e[16..24].copy_from_slice(&loc.off.to_le_bytes());
    e[24..28].copy_from_slice(&loc.pack.to_le_bytes());
    e[28..32].copy_from_slice(&loc.len.to_le_bytes());
    let h = hash_bytes(&e[..32]) as u32;
    e[32..36].copy_from_slice(&h.to_le_bytes());
    e
}

fn pack_name(n: u32) -> String {
    format!("pack-{n:04}.dat")
}

/// A pack's record of `data` for `kind`, `key`.
fn record(kind: u8, key: u64, data: &[u8]) -> Vec<u8> {
    let mut rec = Vec::with_capacity(REC_HEADER + data.len());
    rec.extend_from_slice(REC_MAGIC);
    rec.push(kind);
    rec.extend_from_slice(&[0; 3]);
    rec.extend_from_slice(&key.to_le_bytes());
    rec.extend_from_slice(&(data.len() as u32).to_le_bytes());
    rec.extend_from_slice(&[0; 4]);
    rec.extend_from_slice(data);
    rec
}

/// A record's place: its pack, the data's offset in it and length.
#[derive(Clone, Copy, Default)]
struct Loc {
    pack: u32,
    off: u64,
    len: u32,
}

/// A pipeline's record and the last session that used it.
#[derive(Clone, Copy)]
struct Entry {
    loc: Loc,
    used: u32,
}

/// The pack appended to and its end.
struct Writer {
    cur: u32,
    end: u64,
}

/// A record's data as decoded, and where its block lies in it (offset and hash; None: no block,
/// or not known to be in place).
#[derive(Default)]
struct Decoded {
    data: Vec<u8>,
    block_at: Option<(usize, u64)>,
}

thread_local! {
    /// This thread's buffer for a record's data (~2 MiB with the block, which a fresh allocation
    /// would commit page by page at every creation): when the last record of the thread put the
    /// same block at the same place, only the pipeline's own bytes around it are copied.
    static DATA: std::cell::RefCell<Decoded> = std::cell::RefCell::new(Decoded::default());
}

/// How a pipeline was made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Made {
    /// From its record, nothing compiled.
    Stored,
    /// Compiled: no record (or one that does not read: its block gone, its hash wrong).
    Compiled,
    /// Compiled: the driver refused its record's data (a driver update, other code under the key).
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
const S_DROPPED: usize = 12;
const S_RECORDS: usize = 13;
const S_PACK_BYTES: usize = 14;
const S_BLOCKS: usize = 15;
const S_IMPORTED: usize = 16;
const S_OPEN_MS: usize = 17;
const S_IO_NS: usize = 18;
/// Pipelines left out: their compile crashed this driver before (`set_crash_lists`).
const S_LEFT_OUT: usize = 19;

/// Stores opened in this process (`Store::id`: a thread's read handles are its store's).
static OPENED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// This thread's read handles of packs (store, pack, handle): a handle's synchronous reads are
    /// serialized, so each worker reads through its own (~0.69 ms a record summed over twelve
    /// workers through one handle, a warm boot, 2026-12-05).
    static FILES: std::cell::RefCell<Vec<(u64, u32, std::fs::File)>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub struct Store {
    dir: PathBuf,
    /// The driver says whether a record's data makes the pipeline (`pipelineCreationCacheControl`:
    /// `FAIL_ON_PIPELINE_COMPILE_REQUIRED`, the caches externally synchronized).
    ask: bool,
    read_only: bool,
    /// The writer's lock (`writer_lock`), held while the store is open: its file's handle.
    _lock: Option<std::fs::File>,
    session: u32,
    /// This store among those opened in the process (`FILES`).
    id: u64,
    map: RwLock<HashMap<(u8, u64), Entry>>,
    /// The packs by number (read, and written where the store is), opened when first needed.
    packs: RwLock<Vec<Option<Arc<std::fs::File>>>>,
    writer: Mutex<Writer>,
    index: Mutex<Option<std::fs::File>>,
    /// Pipelines whose use in this session is not yet in the index (`flush_uses`).
    uses: Mutex<Vec<(u8, u64)>>,
    blocks: Mutex<Vec<(u64, Arc<Vec<u8>>)>>,
    /// The last data kept whole: a shared block is found by comparing two.
    last_whole: Mutex<Option<Vec<u8>>>,
    /// [made from their records, ns; compiled without one, ns; refused and compiled, ns (the try
    /// and the compile); records written, bytes; write failures; ns reading and decoding records;
    /// ns reading the data back and writing it; records that did not read; records dropped at the
    /// start; records and bytes of packs at the start; blocks; files of the first form imported;
    /// ms opening the store].
    stats: [AtomicU64; 20],
    /// What the runtime logs (`take_notes`): blocks stored, refusals, write failures, the
    /// compaction.
    notes: Mutex<Vec<String>>,
}

impl Store {
    /// The store in `dir` (made if missing; None when it cannot be), `ask` the device's
    /// `pipelineCreationCacheControl`, `read_only` writing nothing. Its blocks and index are read,
    /// files of the store's first form imported, and the packs compacted when they are over
    /// `budget` bytes or mostly records no session needs.
    pub fn open(dir: PathBuf, ask: bool, read_only: bool, budget: u64) -> Option<Arc<Store>> {
        let t = Instant::now();
        std::fs::create_dir_all(&dir).ok()?;
        // (One writer a store: the records go at offsets each writer keeps for itself, so two
        // writers would write over each other's. Another process holding it, a shader
        // preparation still stopping as the game starts or a game as a preparation starts,
        // leaves this one reading only: its records used, nothing written.)
        let (lock, waited) = if read_only { (Lock::Unlocked, Duration::ZERO) } else { writer_lock(&dir) };
        let busy = matches!(lock, Lock::Busy);
        let read_only = read_only || busy;
        let sp = dir.join("session.txt");
        let last: u32 = std::fs::read_to_string(&sp).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0);
        let session = last.wrapping_add(1).max(1);
        if !read_only && std::fs::write(&sp, session.to_string()).is_err() {
            return None;
        }
        let s = Store {
            dir,
            ask,
            read_only,
            _lock: match lock {
                Lock::Held(f) => Some(f),
                _ => None,
            },
            session,
            id: OPENED.fetch_add(1, Ordering::Relaxed),
            map: RwLock::new(HashMap::new()),
            packs: RwLock::new(Vec::new()),
            writer: Mutex::new(Writer { cur: 0, end: 0 }),
            index: Mutex::new(None),
            uses: Mutex::new(Vec::new()),
            blocks: Mutex::new(Vec::new()),
            last_whole: Mutex::new(None),
            stats: Default::default(),
            notes: Mutex::new(Vec::new()),
        };
        if busy {
            s.note(format!("the pipeline store: another process writes it (a shader preparation stopping, or a game): read only for this process, its new pipelines not kept (waited {:.1} s)", waited.as_secs_f64()));
        } else if waited >= Duration::from_secs(1) {
            s.note(format!("the pipeline store: waited {:.1} s for another process to let go of it (a shader preparation stopping)", waited.as_secs_f64()));
        }
        s.load_blocks();
        s.load_index();
        if !read_only {
            s.import_files();
            s.compact(budget);
        }
        let n = s.map.read().unwrap_or_else(|e| e.into_inner()).len() as u64;
        s.stats[S_RECORDS].store(n, Ordering::Relaxed);
        s.stats[S_OPEN_MS].store(t.elapsed().as_millis() as u64, Ordering::Relaxed);
        let s = Arc::new(s);
        if !read_only {
            let w = Arc::downgrade(&s);
            let _ = std::thread::Builder::new().name("native-store-uses".into()).spawn(move || loop {
                std::thread::sleep(Duration::from_secs(2));
                let Some(s) = w.upgrade() else { break };
                s.flush_uses();
            });
        }
        Some(s)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Whether nothing is written to it (asked for, or another process writes it).
    pub fn read_only(&self) -> bool {
        self.read_only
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

    /// The index read: the records it puts and their last uses; a torn or damaged tail dropped
    /// (and cut off the file); the packs it does not name removed; the writer placed at the end
    /// of the last pack.
    fn load_index(&self) {
        let path = self.dir.join("index.dat");
        let bytes = std::fs::read(&path).unwrap_or_default();
        let mut map = HashMap::new();
        let mut valid = 0usize;
        let mut named: HashSet<u32> = HashSet::new();
        for e in bytes.chunks_exact(IDX_LEN) {
            let u32_at = |i: usize| u32::from_le_bytes(e[i..i + 4].try_into().unwrap());
            let u64_at = |i: usize| u64::from_le_bytes(e[i..i + 8].try_into().unwrap());
            if hash_bytes(&e[..32]) as u32 != u32_at(32) {
                break;
            }
            let (t, kind, session, key) = (e[0], e[1], u32_at(4), u64_at(8));
            match t {
                IDX_PUT => {
                    let loc = Loc { off: u64_at(16), pack: u32_at(24), len: u32_at(28) };
                    named.insert(loc.pack);
                    map.insert((kind, key), Entry { loc, used: session });
                }
                IDX_USE => {
                    if let Some(x) = map.get_mut(&(kind, key)) {
                        x.used = x.used.max(session);
                    }
                }
                _ => break,
            }
            valid += IDX_LEN;
        }
        if !self.read_only {
            if valid < bytes.len() {
                // (Cut through a handle that may write anywhere: an appending one may not.)
                if let Ok(f) = std::fs::OpenOptions::new().write(true).open(&path) {
                    let _ = f.set_len(valid as u64);
                }
                self.note(format!("the pipeline store: the index's last {} bytes did not read (an interrupted write): dropped", bytes.len() - valid));
            }
            *lock(&self.index) = std::fs::OpenOptions::new().create(true).append(true).open(&path).ok();
        }
        // (Packs no entry names: a compaction interrupted before its index was in place.)
        let mut last: Option<(u32, u64)> = None;
        if let Ok(rd) = std::fs::read_dir(&self.dir) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                let Some(n) = name.strip_prefix("pack-").and_then(|x| x.strip_suffix(".dat")).and_then(|x| x.parse::<u32>().ok()) else { continue };
                if !named.contains(&n) {
                    if !self.read_only {
                        let _ = std::fs::remove_file(e.path());
                    }
                    continue;
                }
                let len = e.metadata().map(|m| m.len()).unwrap_or(0);
                if last.is_none_or(|(m, _)| n > m) {
                    last = Some((n, len));
                }
                self.add(S_PACK_BYTES, len);
            }
        }
        *lock(&self.writer) = match last {
            Some((n, len)) if len < PACK_MAX => Writer { cur: n, end: len },
            Some((n, _)) => Writer { cur: n + 1, end: 0 },
            None => Writer { cur: 0, end: 0 },
        };
        *self.map.write().unwrap_or_else(|e| e.into_inner()) = map;
    }

    /// Pack `n` (opened when first needed; made when `create`).
    fn pack_file(&self, n: u32, create: bool) -> Option<Arc<std::fs::File>> {
        if let Some(Some(f)) = self.packs.read().unwrap_or_else(|e| e.into_inner()).get(n as usize) {
            return Some(f.clone());
        }
        let mut g = self.packs.write().unwrap_or_else(|e| e.into_inner());
        if let Some(Some(f)) = g.get(n as usize) {
            return Some(f.clone());
        }
        let p = self.dir.join(pack_name(n));
        let f = if self.read_only { std::fs::File::open(&p).ok()? } else { std::fs::OpenOptions::new().read(true).write(true).create(create).truncate(false).open(&p).ok()? };
        let f = Arc::new(f);
        if g.len() <= n as usize {
            g.resize(n as usize + 1, None);
        }
        g[n as usize] = Some(f.clone());
        Some(f)
    }

    /// A record's data read from its pack, through this thread's handle of it (`FILES`).
    fn read_rec(&self, loc: Loc) -> Option<Vec<u8>> {
        let t = Instant::now();
        let mut buf = vec![0u8; loc.len as usize];
        let read = FILES.with(|c| {
            let mut c = c.borrow_mut();
            let i = match c.iter().position(|(id, p, _)| *id == self.id && *p == loc.pack) {
                Some(i) => i,
                None => {
                    let f = std::fs::File::open(self.dir.join(pack_name(loc.pack))).ok()?;
                    if c.len() >= 8 {
                        c.remove(0);
                    }
                    c.push((self.id, loc.pack, f));
                    c.len() - 1
                }
            };
            read_exact_at(&c[i].2, &mut buf, loc.off).ok()
        });
        self.add(S_IO_NS, t.elapsed().as_nanos() as u64);
        read.map(|_| buf)
    }

    /// A record of `data` appended for `kind`, `key` and put in the index: where it went.
    fn append(&self, kind: u8, key: u64, data: &[u8], used: u32) -> Option<Loc> {
        if self.read_only {
            return None;
        }
        let rec = record(kind, key, data);
        let n = rec.len() as u64;
        let (pack, off, f) = {
            let mut w = lock(&self.writer);
            if w.end > 0 && w.end + n > PACK_MAX {
                w.cur += 1;
                w.end = 0;
            }
            let f = self.pack_file(w.cur, true)?;
            let off = w.end;
            w.end += n;
            (w.cur, off, f)
        };
        if let Err(e) = write_all_at(&f, &rec, off) {
            if self.stats[S_WRITE_FAILS].fetch_add(1, Ordering::Relaxed) < 8 {
                self.note(format!("the pipeline store: a record not written to {}: {e}", pack_name(pack)));
            }
            return None;
        }
        let loc = Loc { pack, off: off + REC_HEADER as u64, len: data.len() as u32 };
        {
            let mut g = lock(&self.index);
            let Some(ix) = g.as_mut() else { return None };
            use std::io::Write;
            if let Err(e) = ix.write_all(&idx_entry(IDX_PUT, kind, used, key, loc)) {
                if self.stats[S_WRITE_FAILS].fetch_add(1, Ordering::Relaxed) < 8 {
                    self.note(format!("the pipeline store: the index not written: {e}"));
                }
                return None;
            }
        }
        self.map.write().unwrap_or_else(|e| e.into_inner()).insert((kind, key), Entry { loc, used });
        self.add(S_WRITTEN, 1);
        self.add(S_WRITTEN + 1, data.len() as u64);
        Some(loc)
    }

    /// The uses noted since the last call written to the index (on the store's own thread).
    fn flush_uses(&self) {
        let due = std::mem::take(&mut *lock(&self.uses));
        if due.is_empty() {
            return;
        }
        let mut buf = Vec::with_capacity(due.len() * IDX_LEN);
        for (kind, key) in due {
            buf.extend_from_slice(&idx_entry(IDX_USE, kind, self.session, key, Loc::default()));
        }
        if let Some(ix) = lock(&self.index).as_mut() {
            use std::io::Write;
            let _ = ix.write_all(&buf);
        }
    }

    /// The store's first form (a file a pipeline, `<kind><key>.pcd`) imported into the packs and
    /// its files removed, once.
    fn import_files(&self) {
        let Ok(rd) = std::fs::read_dir(&self.dir) else { return };
        let mut n = 0u64;
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.ends_with(".tmp") {
                let _ = std::fs::remove_file(e.path());
                continue;
            }
            let Some(stem) = name.strip_suffix(".pcd") else { continue };
            let (kind, hex) = stem.split_at(1);
            let (Some(kind), Ok(key)) = (kind.bytes().next(), u64::from_str_radix(hex, 16)) else { continue };
            let have = self.map.read().unwrap_or_else(|e| e.into_inner()).contains_key(&(kind, key));
            if !have {
                if let Ok(data) = std::fs::read(e.path()) {
                    if data.starts_with(MAGIC) && self.append(kind, key, &data, self.session).is_some() {
                        n += 1;
                    }
                }
            }
            let _ = std::fs::remove_file(e.path());
        }
        if n > 0 {
            self.add(S_IMPORTED, n);
            self.note(format!("the pipeline store: {n} pipelines of its first form (a file each) moved into its packs"));
        }
    }

    /// The packs rewritten when they are over `budget` bytes (the most recently used records kept,
    /// to three quarters of the budget) or mostly records written over again (all live ones kept):
    /// the records kept copied to new packs under a new index (put in place by one rename), then
    /// the old packs removed. Nothing changes when a step fails.
    fn compact(&self, budget: u64) {
        let total: u64 = self.stats[S_PACK_BYTES].load(Ordering::Relaxed);
        if total < COMPACT_MIN {
            return;
        }
        let mut entries: Vec<((u8, u64), Entry)> = self.map.read().unwrap_or_else(|e| e.into_inner()).iter().map(|(k, e)| (*k, *e)).collect();
        let size = |e: &Entry| REC_HEADER as u64 + e.loc.len as u64;
        let live: u64 = entries.iter().map(|(_, e)| size(e)).sum();
        if total <= budget && live * 2 >= total {
            return;
        }
        let cap = if live > budget { budget / 4 * 3 } else { live };
        entries.sort_by_key(|(_, e)| std::cmp::Reverse(e.used));
        let mut keep = Vec::new();
        let mut bytes = 0u64;
        for (k, e) in &entries {
            if bytes + size(e) <= cap {
                bytes += size(e);
                keep.push((*k, *e));
            }
        }
        let t = Instant::now();
        let first = lock(&self.writer).cur + 1;
        let abandon = |last: u32| {
            for n in first..=last {
                let _ = std::fs::remove_file(self.dir.join(pack_name(n)));
            }
        };
        let (mut cur, mut end) = (first, 0u64);
        let mut index = Vec::with_capacity(keep.len() * IDX_LEN);
        let mut map = HashMap::new();
        let mut out: Option<std::fs::File> = None;
        let mut old: HashMap<u32, Option<std::fs::File>> = HashMap::new();
        for (k, e) in &keep {
            let f = old.entry(e.loc.pack).or_insert_with(|| std::fs::File::open(self.dir.join(pack_name(e.loc.pack))).ok());
            let mut data = vec![0u8; e.loc.len as usize];
            if !f.as_ref().is_some_and(|f| read_exact_at(f, &mut data, e.loc.off).is_ok()) {
                continue;
            }
            let rec = record(k.0, k.1, &data);
            if end > 0 && end + rec.len() as u64 > PACK_MAX {
                cur += 1;
                end = 0;
                out = None;
            }
            if out.is_none() {
                out = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(self.dir.join(pack_name(cur))).ok();
            }
            if !out.as_ref().is_some_and(|f| write_all_at(f, &rec, end).is_ok()) {
                drop(out);
                abandon(cur);
                return;
            }
            let loc = Loc { pack: cur, off: end + REC_HEADER as u64, len: data.len() as u32 };
            index.extend_from_slice(&idx_entry(IDX_PUT, k.0, e.used, k.1, loc));
            map.insert(*k, Entry { loc, used: e.used });
            end += rec.len() as u64;
        }
        drop(out);
        drop(old);
        let tmp = self.dir.join("index.tmp");
        let path = self.dir.join("index.dat");
        if std::fs::write(&tmp, &index).is_err() {
            let _ = std::fs::remove_file(&tmp);
            abandon(cur);
            return;
        }
        // (The index's handle closed for the rename, the old packs' for their removal.)
        *lock(&self.index) = None;
        if std::fs::rename(&tmp, &path).is_err() {
            let _ = std::fs::remove_file(&tmp);
            abandon(cur);
            *lock(&self.index) = std::fs::OpenOptions::new().append(true).open(&path).ok();
            return;
        }
        self.packs.write().unwrap_or_else(|e| e.into_inner()).clear();
        for n in 0..first {
            let _ = std::fs::remove_file(self.dir.join(pack_name(n)));
        }
        *lock(&self.index) = std::fs::OpenOptions::new().append(true).open(&path).ok();
        let dropped = entries.len() - map.len();
        *lock(&self.writer) = Writer { cur, end };
        *self.map.write().unwrap_or_else(|e| e.into_inner()) = map;
        self.add(S_DROPPED, dropped as u64);
        self.note(format!(
            "the pipeline store compacted in {} ms: {} of {} pipelines kept ({} MiB of {} MiB of packs, {} MiB live; the budget {} MiB)",
            t.elapsed().as_millis(),
            entries.len() - dropped,
            entries.len(),
            bytes >> 20,
            total >> 20,
            live >> 20,
            budget >> 20
        ));
    }

    /// Records' data as kept: without a known block when it holds one (a new block is found by
    /// comparing it with the last data kept whole, and stored).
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

    /// A record's data into `out` (its buffer kept): false when it does not read (not a store
    /// record, its own part's hash wrong, its block missing).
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

    /// The records and the packs' bytes when the store was opened.
    pub fn size(&self) -> (u64, u64) {
        (self.stats[S_RECORDS].load(Ordering::Relaxed), self.stats[S_PACK_BYTES].load(Ordering::Relaxed))
    }

    /// Whether the store holds a record for `key` (made from it unless the driver refuses it).
    pub fn has(&self, kind: char, key: u64) -> bool {
        self.map.read().unwrap_or_else(|e| e.into_inner()).contains_key(&(kind as u8, key))
    }

    /// A small record of `kind` under `key`, not a pipeline's (the preparation's notes, kind 'p').
    pub fn put(&self, kind: char, key: u64, data: &[u8]) -> bool {
        self.append(kind as u8, key, data, self.session).is_some()
    }

    /// The data of a record `put` under `kind`, `key` (None: none, or it did not read); its use
    /// noted for this session.
    pub fn get(&self, kind: char, key: u64) -> Option<Vec<u8>> {
        let k = (kind as u8, key);
        let e = self.map.read().unwrap_or_else(|e| e.into_inner()).get(&k).copied()?;
        let data = self.read_rec(e.loc)?;
        if e.used < self.session && !self.read_only {
            if let Some(x) = self.map.write().unwrap_or_else(|e| e.into_inner()).get_mut(&k) {
                x.used = self.session;
            }
            lock(&self.uses).push(k);
        }
        Some(data)
    }

    /// The uses noted so far written to the index now (the preparation's end; else every 2 s).
    pub fn flush(&self) {
        self.flush_uses();
    }

    /// The pipeline of `key` (`kind`: 'c' compute, 'g' graphics, 'i' the executor's own), made
    /// by `create` (given the cache and the creation flags to use) from its record when the
    /// driver takes it, else compiled through an empty cache of its own whose data becomes its
    /// record.
    pub fn make(&self, d: &ash::Device, kind: char, key: u64, create: &dyn Fn(vk::PipelineCache, vk::PipelineCreateFlags) -> Result<vk::Pipeline, vk::Result>) -> Result<(vk::Pipeline, Made), vk::Result> {
        let t0 = Instant::now();
        let k = (kind as u8, key);
        if crashed_before(k) {
            if self.stats[S_LEFT_OUT].fetch_add(1, Ordering::Relaxed) < 8 {
                self.note(format!("the pipeline store: {kind}{key:016x} left out: its compile crashed this graphics driver before (crashed.txt)"));
            }
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        let entry = self.map.read().unwrap_or_else(|e| e.into_inner()).get(&k).copied();
        let file = entry.and_then(|e| self.read_rec(e.loc)).unwrap_or_default();
        // (Taken out of the thread's slot while in use: `create` could make another pipeline.)
        let mut dec = DATA.with(|b| std::mem::take(&mut *b.borrow_mut()));
        let readable = !file.is_empty() && self.decode_into(&file, &mut dec);
        if entry.is_some() && !readable {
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
                    let (r, stepped, culprit) = with_crumb(k, || create(cache, flags));
                    // (A crash the guard recovered from: the cache it used left as it is.)
                    let Some(r) = r else {
                        DATA.with(|b| *b.borrow_mut() = dec);
                        return Err(self.recovered(culprit));
                    };
                    let took = t.elapsed();
                    match r {
                        Ok(p) if self.ask || took < SLOW => {
                            unsafe { d.destroy_pipeline_cache(cache, None) };
                            DATA.with(|b| *b.borrow_mut() = dec);
                            if entry.is_some_and(|e| e.used < self.session) && !self.read_only {
                                if let Some(e) = self.map.write().unwrap_or_else(|e| e.into_inner()).get_mut(&k) {
                                    e.used = self.session;
                                }
                                lock(&self.uses).push(k);
                            }
                            self.add2(S_STORED, took);
                            return Ok((p, Made::Stored));
                        }
                        Ok(p) => {
                            // (Compiled although its data was given: the data read back and kept,
                            // unless a debug break was stepped over in the compile.)
                            DATA.with(|b| *b.borrow_mut() = dec);
                            if !stepped {
                                self.keep(d, cache, k);
                            }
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
            if refused && self.stats[S_REFUSED].load(Ordering::Relaxed) < 8 {
                self.note(format!("the pipeline store: the driver refused {kind}{key:016x}'s data: compiled again"));
            }
        }
        DATA.with(|b| *b.borrow_mut() = dec);
        let t = Instant::now();
        let cache = unsafe { d.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().flags(cflags), None) }.unwrap_or(vk::PipelineCache::null());
        let (r, stepped, culprit) = with_crumb(k, || create(cache, vk::PipelineCreateFlags::empty()));
        let Some(r) = r else { return Err(self.recovered(culprit)) };
        let took = t.elapsed();
        if cache != vk::PipelineCache::null() {
            // (Not after a debug break stepped over in the compile: its result is not trusted
            // beyond this session.)
            if r.is_ok() && !stepped {
                self.keep(d, cache, k);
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

    /// The driver crashed compiling `k` and the guard sent the thread back (`crashguard`): the
    /// pipeline listed as crashed and left out, the session going on; logged with the fault.
    fn recovered(&self, k: (u8, u64)) -> vk::Result {
        let n = note_recovered(k);
        let hooks = crate::crashguard::HOOKS.get();
        let what = crate::crashguard::taken().map_or_else(|| "a fault nothing handled".to_string(), |(c, a)| format!("exception {c:#010x} at {}", hooks.map_or_else(|| format!("{a:#x}"), |h| (h.describe)(a))));
        let line = format!(
            "the pipeline store: the driver crashed compiling {}{:016x} ({what}): the pipeline left out and listed (crashed.txt), the game goes on ({n} such this session, {MAX_RECOVERIES} at most)",
            k.0 as char, k.1
        );
        // (In the log at once as well as in the store's notes, which wait for its periodic line.)
        if let Some(f) = crate::gpu::LOG.get() {
            f(&format!("native exec: {line}"));
        }
        self.note(line);
        if let Some(h) = hooks {
            (h.recovered)();
        }
        vk::Result::ERROR_UNKNOWN
    }

    /// `cache`'s data kept as `k`'s record.
    fn keep(&self, d: &ash::Device, cache: vk::PipelineCache, k: (u8, u64)) {
        if self.read_only {
            return;
        }
        let t = Instant::now();
        if let Ok(data) = unsafe { d.get_pipeline_cache_data(cache) } {
            let enc = self.encode(&data);
            let _ = self.append(k.0, k.1, &enc, self.session);
        }
        self.add(S_KEEP_NS, t.elapsed().as_nanos() as u64);
    }

    /// The store's counts: pipelines made from their records, compiled without one, refused, and
    /// the records written.
    pub fn counts(&self) -> (u64, u64, u64, u64) {
        let g = |i: usize| self.stats[i].load(Ordering::Relaxed);
        (g(S_STORED), g(S_COMPILED), g(S_REFUSED), g(S_WRITTEN))
    }

    /// A line for the log.
    pub fn status(&self) -> String {
        let g = |i: usize| self.stats[i].load(Ordering::Relaxed);
        let each = |i: usize| if g(i) == 0 { 0.0 } else { g(i + 1) as f64 / g(i) as f64 / 1e6 };
        format!(
            "the pipeline store: {} made from their records ({:.2} ms each), {} compiled without one ({:.1} ms each), {} refused by the driver and compiled ({:.1} ms each); {} records written ({:.1} MiB), {} writes failed, {} records that did not read; reading records {:.0} ms (the reads {:.0} ms), keeping data {:.0} ms; at the start (session {}, opened in {} ms) {} pipelines in {} MiB of packs, {} dropped by a compaction, {} files of its first form imported, {} blocks; the driver asked: {}",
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
            g(S_IO_NS) as f64 / 1e6,
            g(S_KEEP_NS) as f64 / 1e6,
            self.session,
            g(S_OPEN_MS),
            g(S_RECORDS),
            g(S_PACK_BYTES) >> 20,
            g(S_DROPPED),
            g(S_IMPORTED),
            g(S_BLOCKS),
            self.ask
        )
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        let id = self.id;
        let _ = FILES.try_with(|c| c.borrow_mut().retain(|(s, _, _)| *s != id));
    }
}

/// A store's writer lock (`writer_lock`).
enum Lock {
    /// This process writes the store: the lock file's handle, the lock going with it (with the
    /// process too, a crashed one's included).
    Held(std::fs::File),
    /// Another process holds it.
    Busy,
    /// No lock to be had (the file not made, or its file system without locks): written as
    /// before the lock (2026-12-13).
    Unlocked,
}

/// Until when this process's stores wait for another process to let go of them
/// (`wait_for_writer_until`; half a second when not set).
static WRITER_WAIT_UNTIL: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

/// This process asked a shader preparation to stop (the game's start): its stores wait for the
/// preparation to let go of them until `t`, not half a second. The preparation holds them until
/// its jobs end (its grace, 10 s, and a second more), and a game that opened them for reading
/// only kept nothing all session (the review of 2026-12-13).
pub fn wait_for_writer_until(t: Instant) {
    let _ = WRITER_WAIT_UNTIL.set(t);
}

/// The lock of the store in `dir` (`writer.lock`), tried for half a second or until
/// `wait_for_writer_until`'s time, with the time waited: a store let go of in this process (its
/// last handle dropped) gives it back.
fn writer_lock(dir: &Path) -> (Lock, Duration) {
    let t = Instant::now();
    let Ok(f) = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(dir.join("writer.lock")) else { return (Lock::Unlocked, t.elapsed()) };
    let until = WRITER_WAIT_UNTIL.get().copied().unwrap_or(t).max(t + Duration::from_millis(500));
    loop {
        match f.try_lock() {
            Ok(()) => return (Lock::Held(f), t.elapsed()),
            Err(std::fs::TryLockError::WouldBlock) if Instant::now() < until => std::thread::sleep(Duration::from_millis(25)),
            Err(std::fs::TryLockError::WouldBlock) => return (Lock::Busy, t.elapsed()),
            Err(std::fs::TryLockError::Error(_)) => return (Lock::Unlocked, t.elapsed()),
        }
    }
}

/// The store in `dir` opened and let go of at once, as a session's start opens it: its packs
/// compacted now when they want it (records written over again, as a preparation after a driver
/// update leaves them), not at the game's start that follows, which would copy them before its
/// first frame (the review of 2026-12-13). Its notes, for the log.
pub fn compact_now(dir: PathBuf, budget: u64) -> Vec<String> {
    match Store::open(dir, false, false, budget) {
        Some(s) => s.take_notes(),
        None => vec!["the pipeline store could not be opened to compact it".to_string()],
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

// The driver compiler's crashes (2026-12-10, NATIVE-HARDWARE.md 8). Players' cards crashed in
// their drivers' compilers on some of main's pipelines (issues #5, #11 and #23: AMD's and NVIDIA's,
// 88 crashes on one PC): a pipeline whose compile crashes a driver crashes every session that
// makes it, the preparation's attempts included. Every pipeline of native's is made through
// `Store::make`, which names the one this thread has the driver compile (`crumb`, for the
// runtime's fault handler); a fault inside the driver then becomes a suspect (`note_crash_suspect`,
// at its first chance: the driver's own handlers may still take it), the fatal report confirms
// it (`note_crash`), a clean end drops this process's suspects (`clear_crash_suspects`), and a
// session that ended neither way left them for the next one to confirm (`set_crash_lists`). A
// listed pipeline is not made again under that driver (its draw or dispatch goes without it):
// one session ends, not every session. The idea is main's (its compiler-crash list); the code
// is native's own.

thread_local! {
    /// The pipeline this thread has the driver compile in `make`: (kind, key).
    static CRUMB: std::cell::Cell<Option<(u8, u64)>> = const { std::cell::Cell::new(None) };
    /// A debug break stepped over in this thread's compile (`note_stepped_break`).
    static STEPPED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The crash lists' folder and this device's driver (its version and pipeline cache id), and
/// the pipelines listed for that driver (`set_crash_lists`).
static CRASH_LISTS: std::sync::OnceLock<(PathBuf, String, HashSet<(u8, u64)>)> = std::sync::OnceLock::new();

/// The crash list (`crashed.txt`: `<kind><key> <driver> <what>`) and the suspects
/// (`crash-suspect.txt`: `pid=<pid>@<its creation time> <kind><key> <driver>`) in `dir`, for
/// `driver`: the suspects other processes left (sessions that ended neither cleanly nor by their
/// fatal report) confirmed first. A line for the log.
pub fn set_crash_lists(dir: &Path, driver: &str) -> String {
    let mine = format!("{} ", me());
    let sp = dir.join("crash-suspect.txt");
    let cp = dir.join("crashed.txt");
    let mut confirmed = 0;
    if let Ok(t) = std::fs::read_to_string(&sp) {
        // (Only the suspects of processes that have ended: one still running, a preparation
        // stopping beside a game or a game beside a preparation, clears its own at its clean end.
        // Confirmed from beside it, a pipeline would be left out for good, the review of
        // 2026-12-13.)
        let (left, kept): (Vec<&str>, Vec<&str>) = t.lines().filter(|l| !l.trim().is_empty()).partition(|l| !l.starts_with(&mine) && !suspect_runs(l));
        for l in &left {
            if let Some(rest) = l.split_once(' ').map(|x| x.1) {
                append_line(&cp, &format!("{rest} (a suspect its session left)"));
                confirmed += 1;
            }
        }
        let rest: String = kept.iter().map(|l| format!("{l}\n")).collect();
        let _ = if rest.is_empty() { std::fs::remove_file(&sp) } else { std::fs::write(&sp, rest) };
    }
    let mut set = HashSet::new();
    if let Ok(t) = std::fs::read_to_string(&cp) {
        for l in t.lines() {
            let mut w = l.split_whitespace();
            let (Some(k), Some(d)) = (w.next(), w.next()) else { continue };
            if d != driver || k.len() != 17 {
                continue;
            }
            if let Ok(key) = u64::from_str_radix(&k[1..], 16) {
                set.insert((k.as_bytes()[0], key));
            }
        }
    }
    let n = set.len();
    let _ = CRASH_LISTS.set((dir.to_path_buf(), driver.to_string(), set));
    format!("{n} pipelines whose compile crashed this driver are left out (crashed.txt){}", if confirmed > 0 { format!(", {confirmed} of them suspects the last session left") } else { String::new() })
}

/// This process in the suspects' lines: `pid=<pid>@<its creation time>`, so that a process given
/// a number again never passes for the one that wrote a line (Windows gives numbers out again
/// soon: a crashed session's suspect kept while another process had its number, the review of
/// 2026-12-13).
fn me() -> &'static str {
    static ME: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    ME.get_or_init(|| format!("pid={}@{}", std::process::id(), created_self()))
}

/// Whether the process that wrote suspect line `l` (`pid=<pid>[@<creation>] ...`) still runs: one
/// with that number, and that creation time where the line has one (a line without a process
/// number: no).
fn suspect_runs(l: &str) -> bool {
    let Some(id) = l.strip_prefix("pid=").and_then(|r| r.split(' ').next()) else { return false };
    let (pid, created) = match id.split_once('@') {
        Some((p, c)) => (p, c.parse::<u64>().ok().filter(|&c| c != 0)),
        None => (id, None),
    };
    pid.parse::<u32>().ok().is_some_and(|p| process_runs(p, created))
}

#[cfg(windows)]
fn created_of(h: windows_sys::Win32::Foundation::HANDLE) -> Option<u64> {
    use windows_sys::Win32::Foundation::FILETIME;
    let z = || FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut c, mut e, mut k, mut u) = (z(), z(), z(), z());
    // SAFETY: the handle is the caller's, the times written to locals.
    let ok = unsafe { windows_sys::Win32::System::Threading::GetProcessTimes(h, &mut c, &mut e, &mut k, &mut u) } != 0;
    ok.then(|| (c.dwHighDateTime as u64) << 32 | c.dwLowDateTime as u64)
}

#[cfg(windows)]
fn created_self() -> u64 {
    // SAFETY: the pseudo handle of this process needs no close.
    created_of(unsafe { windows_sys::Win32::System::Threading::GetCurrentProcess() }).unwrap_or(0)
}

#[cfg(windows)]
fn process_runs(pid: u32, created: Option<u64>) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, STILL_ACTIVE};
    use windows_sys::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    // SAFETY: a handle opened and closed here, the exit code written to a local.
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            return false;
        }
        let mut code = 0u32;
        let running = GetExitCodeProcess(h, &mut code) != 0 && code == STILL_ACTIVE as u32;
        let same = created.is_none_or(|c| created_of(h) == Some(c));
        CloseHandle(h);
        running && same
    }
}

#[cfg(unix)]
fn created_self() -> u64 {
    0
}

#[cfg(unix)]
fn process_runs(pid: u32, _created: Option<u64>) -> bool {
    std::path::Path::new(&format!("/proc/{pid}")).exists()
}

/// What this thread has the driver compile, for the fault handler: `<kind><key>`.
pub fn crumb() -> Option<String> {
    CRUMB.try_with(|c| c.get()).ok().flatten().map(|(k, key)| format!("native pipeline {}{key:016x}", k as char))
}

fn crash_line() -> Option<String> {
    let (k, key) = CRUMB.try_with(|c| c.get()).ok().flatten()?;
    let (_, driver, _) = CRASH_LISTS.get()?;
    Some(format!("{}{key:016x} {driver}", k as char))
}

fn append_line(path: &Path, line: &str) {
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(f, "{line}");
    }
}

/// A fault inside the driver at its first chance while this thread compiles (`crumb`).
pub fn note_crash_suspect() {
    if let (Some(line), Some((dir, _, _))) = (crash_line(), CRASH_LISTS.get()) {
        append_line(&dir.join("crash-suspect.txt"), &format!("{} {line}", me()));
    }
}

/// The fatal report of a fault inside the driver while this thread compiled: listed.
pub fn note_crash() {
    if let (Some(line), Some((dir, _, _))) = (crash_line(), CRASH_LISTS.get()) {
        append_line(&dir.join("crashed.txt"), &line);
    }
}

/// The compiles this session went on from when the driver crashed in them (`Store::recovered`).
pub fn recoveries() -> usize {
    lock(&RECOVERED).len()
}

/// A clean end (or a stop asked for): this process's suspects were faults the driver took.
pub fn clear_crash_suspects() {
    let Some((dir, _, _)) = CRASH_LISTS.get() else { return };
    let sp = dir.join("crash-suspect.txt");
    let Ok(t) = std::fs::read_to_string(&sp) else { return };
    let mine = format!("{} ", me());
    let rest: String = t.lines().filter(|l| !l.starts_with(&mine) && !l.trim().is_empty()).map(|l| format!("{l}\n")).collect();
    let _ = if rest.is_empty() { std::fs::remove_file(&sp) } else { std::fs::write(&sp, rest) };
}

/// A debug break inside the driver while this thread compiles (NVIDIA's compiler breaks when a
/// debugger is attached, and the runtime's host is one: main's issue #5): true for the first in
/// the compile (the fault handler steps over it, as without a debugger), whose data is then not
/// kept; false for another, or outside a compile.
pub fn note_stepped_break() -> bool {
    if CRUMB.try_with(|c| c.get()).ok().flatten().is_none() {
        return false;
    }
    STEPPED.try_with(|s| !s.replace(true)).unwrap_or(false)
}

/// Whether `k`'s compile crashed this driver before (in an earlier session, or in this one where
/// the guard recovered from it).
fn crashed_before(k: (u8, u64)) -> bool {
    CRASH_LISTS.get().is_some_and(|(_, _, set)| set.contains(&k)) || lock(&RECOVERED).contains(&k)
}

/// The pipelines whose compile crashed the driver in this session, the guard recovering from it
/// (`Store::recovered`).
static RECOVERED: Mutex<Vec<(u8, u64)>> = Mutex::new(Vec::new());

/// Recoveries in a session at most: past them a crash ends the session as before (so many
/// crashes say something is wrong beyond a pipeline left out).
const MAX_RECOVERIES: usize = 16;

/// `create` with this thread's crumb naming `k`, inside a guarded call (`crashguard`): its result
/// (`None`: a fault inside the driver that nothing handled, recovered from), whether a debug
/// break was stepped over in it, and the pipeline whose compile crashed when it was recovered
/// from (`k`, or one nested in it).
fn with_crumb<T>(k: (u8, u64), create: impl FnOnce() -> T) -> (Option<T>, bool, (u8, u64)) {
    let prev = CRUMB.try_with(|c| c.replace(Some(k))).ok().flatten();
    let prev_stepped = STEPPED.try_with(|s| s.replace(false)).unwrap_or(false);
    let r = if lock(&RECOVERED).len() < MAX_RECOVERIES {
        crate::crashguard::call(|| {
            crate::crashguard::sim_fault(k.1);
            create()
        })
    } else {
        Some(create())
    };
    // (A compile nested in this one runs inside this one's guard, and a crash in it comes back
    // here with its crumb still set, its frames abandoned: it is that pipeline that crashed and is
    // listed, this one only not made. No caller nests one today, the review of 2026-12-13.)
    let culprit = if r.is_none() { CRUMB.try_with(|c| c.get()).ok().flatten().unwrap_or(k) } else { k };
    let _ = CRUMB.try_with(|c| c.set(prev));
    (r, STEPPED.try_with(|s| s.replace(prev_stepped)).unwrap_or(false), culprit)
}

/// A recovered crash's pipeline `k` in the crash list (as its fatal report would have put it),
/// the session's own list too.
fn note_recovered(k: (u8, u64)) -> usize {
    let mut r = lock(&RECOVERED);
    r.push(k);
    if let Some((dir, driver, _)) = CRASH_LISTS.get() {
        append_line(&dir.join("crashed.txt"), &format!("{}{:016x} {driver} (the session went on)", k.0 as char, k.1));
    }
    r.len()
}

pub fn set_device_for_store() {
    DEVICE_FOR_STORE.store(true, Ordering::Relaxed);
}

pub fn device_for_store() -> bool {
    DEVICE_FOR_STORE.load(Ordering::Relaxed) && wanted()
}

/// The store's budget: `DS_NATIVE_STORE_MIB`, 4096 by default. (The preparation from the game's
/// files puts ~2.1 GiB in it, its compute pipelines ~1.07: under 2048 the next start dropped part of
/// it, 2026-12-05 night.)
pub fn budget() -> u64 {
    std::env::var("DS_NATIVE_STORE_MIB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(4096) << 20
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("native-store-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn pack_and_decode() {
        let dir = test_dir("pack");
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
        // A damaged record does not read.
        let mut bad = fc.clone();
        let last = bad.len() - 1;
        bad[last] ^= 1;
        assert!(!s.decode_into(&bad, &mut out));
        drop(s);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn records_survive_a_reopen() {
        let dir = test_dir("reopen");
        let s = Store::open(dir.clone(), true, false, 1 << 30).unwrap();
        let data: Vec<u8> = (0..5000u32).map(|i| (i * 13) as u8).collect();
        let enc = pack(&data, None);
        let loc = s.append(b'c', 42, &enc, s.session).unwrap();
        assert_eq!(s.read_rec(loc).unwrap(), enc);
        assert!(s.has('c', 42));
        assert!(!s.has('g', 42));
        drop(s);
        // A torn index tail is dropped; the record before it stays.
        {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new().append(true).open(dir.join("index.dat")).unwrap();
            f.write_all(&[7u8; 17]).unwrap();
        }
        let s = Store::open(dir.clone(), true, false, 1 << 30).unwrap();
        assert!(s.has('c', 42));
        let e = *s.map.read().unwrap().get(&(b'c', 42)).unwrap();
        assert_eq!(s.read_rec(e.loc).unwrap(), enc);
        assert_eq!(std::fs::metadata(dir.join("index.dat")).unwrap().len() as usize, IDX_LEN);
        assert_eq!(s.session, 2);
        drop(s);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn compaction_keeps_what_is_live() {
        let dir = test_dir("compact");
        let data = |k: u64, round: u8| -> Vec<u8> { (0..2000u32).map(|i| (i as u8) ^ (k as u8) ^ round).collect() };
        let s = Store::open(dir.clone(), true, false, 1 << 30).unwrap();
        for round in 0..3u8 {
            for k in 1..=20u64 {
                s.append(b'c', k, &data(k, round), s.session).unwrap();
            }
        }
        drop(s);
        // Two thirds written over: the live records copied, the old pack gone.
        let s = Store::open(dir.clone(), true, false, 1 << 30).unwrap();
        assert_eq!(s.stats[S_DROPPED].load(Ordering::Relaxed), 0);
        for k in 1..=20u64 {
            let e = *s.map.read().unwrap().get(&(b'c', k)).unwrap();
            assert_eq!(e.loc.pack, 1);
            assert_eq!(s.read_rec(e.loc).unwrap(), data(k, 2));
        }
        assert!(!dir.join(pack_name(0)).exists());
        assert_eq!(std::fs::metadata(dir.join("index.dat")).unwrap().len() as usize, 20 * IDX_LEN);
        for k in 21..=30u64 {
            s.append(b'c', k, &data(k, 0), s.session).unwrap();
        }
        drop(s);
        // Over the budget: the most recently used kept, to three quarters of it.
        let one = (REC_HEADER + 2000) as u64;
        let s = Store::open(dir.clone(), true, false, one * 12).unwrap();
        let kept: Vec<u64> = (1..=30u64).filter(|&k| s.has('c', k)).collect();
        assert_eq!(kept.len(), 9);
        assert!(kept.iter().all(|&k| k > 20));
        for &k in &kept {
            let e = *s.map.read().unwrap().get(&(b'c', k)).unwrap();
            assert_eq!(s.read_rec(e.loc).unwrap(), data(k, 0));
        }
        // New records go on after the kept ones.
        s.append(b'g', 7, &data(7, 9), s.session).unwrap();
        drop(s);
        let s = Store::open(dir.clone(), true, false, 1 << 30).unwrap();
        assert!(s.has('g', 7));
        assert_eq!(s.map.read().unwrap().len(), 10);
        let e = *s.map.read().unwrap().get(&(b'g', 7)).unwrap();
        assert_eq!(s.read_rec(e.loc).unwrap(), data(7, 9));
        drop(s);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn one_writer() {
        let dir = test_dir("writer");
        let a = Store::open(dir.clone(), true, false, 1 << 30).unwrap();
        let data: Vec<u8> = (0..3000u32).map(|i| (i * 5) as u8).collect();
        let enc = pack(&data, None);
        a.append(b'c', 9, &enc, a.session).unwrap();
        // A second store while the first writes: it reads the first's records and writes nothing.
        let b = Store::open(dir.clone(), true, false, 1 << 30).unwrap();
        assert!(b.read_only() && !a.read_only());
        assert!(b.has('c', 9));
        let e = *b.map.read().unwrap().get(&(b'c', 9)).unwrap();
        assert_eq!(b.read_rec(e.loc).unwrap(), enc);
        assert!(b.append(b'c', 10, &enc, b.session).is_none());
        assert_eq!(b.session, a.session + 1);
        drop(b);
        drop(a);
        // The first let go of: the next one writes, its session after the first's.
        let c = Store::open(dir.clone(), true, false, 1 << 30).unwrap();
        assert!(!c.read_only());
        assert!(c.append(b'c', 10, &enc, c.session).is_some());
        assert_eq!(c.session, 2);
        drop(c);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn waits_for_a_stopping_writer() {
        let dir = test_dir("waits");
        let a = Store::open(dir.clone(), true, false, 1 << 30).unwrap();
        assert!(!a.read_only());
        // (A process that asked a preparation to stop: its store waits for the preparation to let
        // go, here 1.2 s later, and writes, the wait in its notes from 1 s on. The time set for
        // the whole process, so another test's second store meanwhile waits until then too.)
        wait_for_writer_until(Instant::now() + Duration::from_secs(3));
        let h = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(1200));
            drop(a);
        });
        let t = Instant::now();
        let b = Store::open(dir.clone(), true, false, 1 << 30).unwrap();
        h.join().unwrap();
        assert!(!b.read_only());
        assert!(t.elapsed() >= Duration::from_millis(1100));
        assert!(b.take_notes().iter().any(|n| n.contains("waited")));
        drop(b);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn suspects_of_running_processes_kept() {
        let dir = test_dir("suspects");
        std::fs::create_dir_all(&dir).unwrap();
        let mut other = std::process::Command::new("cmd").args(["/c", "ping -n 30 127.0.0.1 > nul"]).spawn().unwrap();
        let (live, gone) = (other.id(), 4_294_967_292u32);
        // (This process's line as it writes them; a running process's without a creation time,
        // as lines before 2026-12-13 were; the same number with another creation time, a number
        // given out again; an ended process's.)
        let lines = format!("{} c00000000000000a1 drv\npid={live} c00000000000000a2 drv\npid={live}@1 c00000000000000a4 drv\npid={gone} c00000000000000a3 drv\n", me());
        std::fs::write(dir.join("crash-suspect.txt"), lines).unwrap();
        let said = set_crash_lists(&dir, "drv");
        let crashed = std::fs::read_to_string(dir.join("crashed.txt")).unwrap_or_default();
        let left = std::fs::read_to_string(dir.join("crash-suspect.txt")).unwrap_or_default();
        let _ = other.kill();
        let _ = other.wait();
        // This process's and a running one's stay suspects, an ended one's is confirmed, and so is
        // the one whose number another process has now.
        assert!(left.contains("a1 drv") && left.contains("a2 drv"), "{left}");
        assert!(!crashed.contains("a1 drv") && !crashed.contains("a2 drv"), "{crashed}");
        assert!(crashed.contains("c00000000000000a3 drv") && !left.contains("a3 drv"), "{crashed}");
        assert!(crashed.contains("c00000000000000a4 drv") && !left.contains("a4 drv"), "{crashed}");
        assert!(said.contains("2 of them suspects"), "{said}");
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

    /// The driver compiler's crash lists: a suspect another process left is confirmed at the
    /// opening, a listed pipeline of this driver is not made (its `create` never called), one of
    /// another driver is, a crumb names the compile in progress, and a clean end drops this
    /// process's suspects.
    #[test]
    fn crash_lists() {
        let dir = test_dir("crashes");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("crashed.txt"), "c00000000000000aa drv-a\ng00000000000000bb drv-b\n").unwrap();
        std::fs::write(dir.join("crash-suspect.txt"), "pid=4294967295 c00000000000000cc drv-a\n").unwrap();
        let said = set_crash_lists(&dir, "drv-a");
        assert!(said.starts_with("2 pipelines"), "{said}");
        assert!(!dir.join("crash-suspect.txt").exists());
        assert!(crashed_before((b'c', 0xaa)) && crashed_before((b'c', 0xcc)) && !crashed_before((b'g', 0xbb)));
        let (r, stepped, culprit) = with_crumb((b'g', 0xbb), || {
            assert_eq!(crumb().as_deref(), Some("native pipeline g00000000000000bb"));
            note_crash_suspect();
            note_stepped_break()
        });
        assert!(r == Some(true) && stepped && culprit == (b'g', 0xbb));
        assert_eq!(crumb(), None);
        let t = std::fs::read_to_string(dir.join("crash-suspect.txt")).unwrap();
        assert_eq!(t.trim(), format!("{} g00000000000000bb drv-a", me()));
        clear_crash_suspects();
        assert!(!dir.join("crash-suspect.txt").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
