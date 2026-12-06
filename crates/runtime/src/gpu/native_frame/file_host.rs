//! The saved-frame host: guest memory served from an NFSAVE1 or NFSAVE2 save, for the no-game replay.
//!
//! A save is a directory (see `Save`): `meta.txt`, one `cmd-<i>.nftrace` per frame (the commands, the existing
//! trace format), `blocks.bin` (deflated 64 KiB blocks), `blocks.idx` (where each block is, by hash), one
//! `frame-<i>.blocks` per frame (which blocks that frame's replay needs, as they were at the frame's start) and
//! `picture-<i>.png` (the old core's picture, a hint only).
//!
//! `FileHost` is the reader's `Host` over one frame of a save:
//! - Reads come from the frame's own blocks, inflated the first time a block is touched (and kept, so a loop of
//!   runs does not inflate again), or from the run's write overlay (what the replay itself wrote, byte by byte).
//! - A read of any byte that is in neither is a hole, never a silent zero: it is named `unsaved_read` with the
//!   address (`block_missing` and `block_unreadable` when the frame lists a block the save does not hold or whose
//!   bytes do not check), counted per 64 KiB range and printed once per range (`Hole`). The read returns zero so
//!   the reader goes on, but the hole stays on the list: the replay's result is only as whole as that list is empty.
//! - Writes go to the overlay only. `reset` drops the overlay, the holes and the counters at the start of a run.
//!
//! No guest memory is mapped: every address inside the guest's range is "valid" and "mapped" (the replay cannot
//! know more); what the stream really reads decides what is a hole.

use super::effects::{FlipInfo, Host};
use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// The save format's version tag (`format=` in meta.txt): NFSAVE2 adds `regs-<i>.bin`. NFSAVE1 is still read: its
/// frames replay with empty registers and the named hole `regs_not_saved`.
pub const FORMAT: &str = "NFSAVE2";
pub const FORMAT_V1: &str = "NFSAVE1";
/// A block is guest memory at an address aligned to this, this long (shorter only at the end of a mapping).
pub const BLOCK_BYTES: u64 = 65536;
const BLOCK_MASK: u64 = !(BLOCK_BYTES - 1);
const IDX_RECORD: usize = 32;
const LIST_RECORD: usize = 16;

/// The error a flip returns when the save names no display for its frame.
pub const ERR_NO_DISPLAY: i32 = i32::MIN;

pub const HOLE_UNSAVED_READ: &str = "unsaved_read";
pub const HOLE_BLOCK_MISSING: &str = "block_missing";
pub const HOLE_BLOCK_UNREADABLE: &str = "block_unreadable";
/// An NFSAVE1 frame: no registers were saved, every queue starts empty.
pub const HOLE_REGS_NOT_SAVED: &str = "regs_not_saved";

// ---------------------------------------------------------------------------------------------
// meta.txt
// ---------------------------------------------------------------------------------------------

/// The display buffer a frame flips to (`frame.<i>.display=<width>x<height>:<format code>:<address hex>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Display {
    pub width: u32,
    pub height: u32,
    /// The video-out pixel format word as the title set it: 64 bits wide (the save writes it whole).
    pub format: u64,
    pub address: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Meta {
    /// `FORMAT` or `FORMAT_V1`.
    pub format: String,
    pub screen: String,
    pub exe: String,
    pub frames: usize,
    /// Per frame: the flip ordinal.
    pub flip: Vec<u64>,
    /// Per frame: the display of its last flip; `None` when the save names none (a named hole: the old core's
    /// video-out port gave no display buffer for that flip, so the size and address are not known).
    pub display: Vec<Option<Display>>,
    /// Per frame: the holes the save tool named (`hole.<i>.<k>=<name> <address hex>`), carried to the replay's text.
    pub holes: Vec<Vec<(String, u64)>>,
}

fn parse_num(s: &str) -> Option<u64> {
    let s = s.trim();
    match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        Some(h) => u64::from_str_radix(h, 16).ok(),
        None => s.parse().ok(),
    }
}

fn parse_hex(s: &str) -> Option<u64> {
    let s = s.trim();
    u64::from_str_radix(s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s), 16).ok()
}

impl Meta {
    pub fn parse(text: &str) -> Result<Meta, String> {
        let mut kv: HashMap<&str, &str> = HashMap::new();
        for line in text.lines() {
            let line = line.trim_end_matches('\r');
            if line.trim().is_empty() {
                continue;
            }
            let (k, v) = line.split_once('=').ok_or_else(|| format!("meta.txt: line without '=': {line:?}"))?;
            kv.insert(k.trim(), v.trim());
        }
        let get = |k: &str| kv.get(k).copied().ok_or_else(|| format!("meta.txt: missing {k}"));
        let format = get("format")?;
        if format != FORMAT && format != FORMAT_V1 {
            return Err(format!("meta.txt: format={format}, this tool reads {FORMAT_V1} and {FORMAT}"));
        }
        let frames: usize = get("frames")?.parse().map_err(|_| "meta.txt: frames is not a number".to_string())?;
        let mut flip = Vec::new();
        let mut display = Vec::new();
        let mut holes = Vec::new();
        for i in 0..frames {
            let f = get(&format!("frame.{i}.flip"))?;
            flip.push(parse_num(f).ok_or_else(|| format!("meta.txt: frame.{i}.flip={f:?} is not a number"))?);
            match kv.get(format!("frame.{i}.display").as_str()).copied() {
                None => display.push(None),
                Some(d) => {
                    let bad = || format!("meta.txt: frame.{i}.display={d:?} is not <width>x<height>:<format code>:<address hex>");
                    let mut parts = d.split(':');
                    let (size, code, addr) = (parts.next().ok_or_else(bad)?, parts.next().ok_or_else(bad)?, parts.next().ok_or_else(bad)?);
                    if parts.next().is_some() {
                        return Err(bad());
                    }
                    let (w, h) = size.split_once('x').ok_or_else(bad)?;
                    display.push(Some(Display {
                        width: w.trim().parse().map_err(|_| bad())?,
                        height: h.trim().parse().map_err(|_| bad())?,
                        format: parse_num(code).ok_or_else(bad)?,
                        address: parse_hex(addr).ok_or_else(bad)?,
                    }));
                }
            }
            let mut hs = Vec::new();
            for k in 0.. {
                let Some(v) = kv.get(format!("hole.{i}.{k}").as_str()) else { break };
                let (name, addr) = v.split_once(' ').ok_or_else(|| format!("meta.txt: hole.{i}.{k}={v:?} is not <name> <address hex>"))?;
                hs.push((name.trim().to_string(), parse_hex(addr).ok_or_else(|| format!("meta.txt: hole.{i}.{k}={v:?} has a bad address"))?));
            }
            holes.push(hs);
        }
        Ok(Meta { format: format.to_string(), screen: get("screen")?.to_string(), exe: get("exe")?.to_string(), frames, flip, display, holes })
    }
}

// ---------------------------------------------------------------------------------------------
// The save on disk
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct IdxEntry {
    len: u32,
    clen: u32,
    offset: u64,
}

/// The first 8 bytes of the SHA-1 of a block, as the little-endian u64 the save's records hold.
pub fn block_hash(raw: &[u8]) -> u64 {
    let d = sha1(raw);
    u64::from_le_bytes(d[..8].try_into().unwrap())
}

/// A save opened for reading. Cheap to open (meta and the block index); blocks are read and inflated when first touched.
pub struct Save {
    pub dir: PathBuf,
    pub meta: Meta,
    idx: HashMap<u64, IdxEntry>,
    bin: Mutex<std::fs::File>,
    bin_len: u64,
    /// Per frame: its block list (address of the block to the block's hash), read when first asked for.
    frames: Mutex<HashMap<usize, Arc<HashMap<u64, u64>>>>,
    /// Inflated blocks by hash (Err: why the block is unreadable). Kept for the life of the save.
    raw: Mutex<HashMap<u64, Result<Arc<Vec<u8>>, String>>>,
    /// Blocks inflated so far (a run that touches no new block adds none).
    pub inflated: AtomicU64,
}

impl Save {
    pub fn open(dir: &Path) -> Result<Save, String> {
        let read = |name: &str| std::fs::read(dir.join(name)).map_err(|e| format!("{}: {e}", dir.join(name).display()));
        let meta = Meta::parse(&String::from_utf8(read("meta.txt")?).map_err(|_| "meta.txt is not UTF-8".to_string())?)?;
        let idx_bytes = read("blocks.idx")?;
        if idx_bytes.len() % IDX_RECORD != 0 {
            return Err(format!("blocks.idx: {} bytes is not a whole number of {IDX_RECORD}-byte records", idx_bytes.len()));
        }
        let mut idx = HashMap::new();
        for r in idx_bytes.chunks_exact(IDX_RECORD) {
            let hash = u64::from_le_bytes(r[24..32].try_into().unwrap());
            idx.entry(hash).or_insert(IdxEntry {
                len: u32::from_le_bytes(r[8..12].try_into().unwrap()),
                clen: u32::from_le_bytes(r[12..16].try_into().unwrap()),
                offset: u64::from_le_bytes(r[16..24].try_into().unwrap()),
            });
        }
        let bin_path = dir.join("blocks.bin");
        let bin = std::fs::File::open(&bin_path).map_err(|e| format!("{}: {e}", bin_path.display()))?;
        let bin_len = bin.metadata().map_err(|e| format!("{}: {e}", bin_path.display()))?.len();
        Ok(Save { dir: dir.to_path_buf(), meta, idx, bin: Mutex::new(bin), bin_len, frames: Mutex::new(HashMap::new()), raw: Mutex::new(HashMap::new()), inflated: AtomicU64::new(0) })
    }

    /// Each queue's registers at the start of frame `i` (`regs-<i>.bin`): None for an NFSAVE1 save (the replay then
    /// names `regs_not_saved`); an error when an NFSAVE2 save's file is missing or does not decode.
    pub fn regs(&self, i: usize) -> Result<Option<Vec<(u32, super::savefmt::RegSeed)>>, String> {
        if self.meta.format == FORMAT_V1 {
            return Ok(None);
        }
        super::savefmt::read_regs(&self.dir, i).map(Some)
    }

    /// The command trace of frame `i` (`cmd-<i>.nftrace`).
    pub fn trace_path(&self, i: usize) -> PathBuf {
        self.dir.join(format!("cmd-{i}.nftrace"))
    }

    /// The old core's picture of frame `i` (a hint, never a pass or fail).
    pub fn picture_path(&self, i: usize) -> PathBuf {
        self.dir.join(format!("picture-{i}.png"))
    }

    /// The blocks frame `i` needs: block address to hash.
    pub fn frame_blocks(&self, i: usize) -> Result<Arc<HashMap<u64, u64>>, String> {
        if i >= self.meta.frames {
            return Err(format!("frame {i} is not in this save ({} frames)", self.meta.frames));
        }
        if let Some(m) = self.frames.lock().get(&i) {
            return Ok(m.clone());
        }
        let path = self.dir.join(format!("frame-{i}.blocks"));
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if bytes.len() % LIST_RECORD != 0 {
            return Err(format!("{}: {} bytes is not a whole number of {LIST_RECORD}-byte records", path.display(), bytes.len()));
        }
        let mut m = HashMap::new();
        for r in bytes.chunks_exact(LIST_RECORD) {
            let addr = u64::from_le_bytes(r[0..8].try_into().unwrap());
            if addr & !BLOCK_MASK != 0 {
                return Err(format!("{}: block address {addr:#x} is not {BLOCK_BYTES}-byte aligned", path.display()));
            }
            m.insert(addr, u64::from_le_bytes(r[8..16].try_into().unwrap()));
        }
        let m = Arc::new(m);
        self.frames.lock().insert(i, m.clone());
        Ok(m)
    }

    /// The raw bytes of the block with this hash, inflated on first use. A block is accepted only when it inflates
    /// (zlib or raw deflate) to exactly its recorded length and its hash checks.
    pub(super) fn raw_block(&self, hash: u64) -> Result<Arc<Vec<u8>>, (&'static str, String)> {
        if let Some(r) = self.raw.lock().get(&hash) {
            return r.clone().map_err(|e| (HOLE_BLOCK_UNREADABLE, e));
        }
        let Some(e) = self.idx.get(&hash).copied() else {
            return Err((HOLE_BLOCK_MISSING, format!("hash {hash:016x} is not in blocks.idx")));
        };
        let r = self.inflate(hash, e);
        self.inflated.fetch_add(1, Ordering::Relaxed);
        self.raw.lock().insert(hash, r.clone());
        r.map_err(|e| (HOLE_BLOCK_UNREADABLE, e))
    }

    fn inflate(&self, hash: u64, e: IdxEntry) -> Result<Arc<Vec<u8>>, String> {
        if e.len == 0 || e.len as u64 > BLOCK_BYTES {
            return Err(format!("hash {hash:016x}: block length {} is outside 1..={BLOCK_BYTES}", e.len));
        }
        if e.offset.checked_add(e.clen as u64).is_none_or(|end| end > self.bin_len) {
            return Err(format!("hash {hash:016x}: bytes {}+{} are past the end of blocks.bin ({})", e.offset, e.clen, self.bin_len));
        }
        let mut z = vec![0u8; e.clen as usize];
        {
            let mut f = self.bin.lock();
            f.seek(SeekFrom::Start(e.offset)).and_then(|_| f.read_exact(&mut z)).map_err(|err| format!("hash {hash:016x}: blocks.bin: {err}"))?;
        }
        let limit = e.len as usize;
        let raw = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&z, limit)
            .ok()
            .filter(|v| v.len() == limit)
            .or_else(|| miniz_oxide::inflate::decompress_to_vec_with_limit(&z, limit).ok().filter(|v| v.len() == limit))
            .ok_or_else(|| format!("hash {hash:016x}: does not inflate to {limit} bytes"))?;
        let got = block_hash(&raw);
        if got != hash {
            return Err(format!("hash {hash:016x}: the inflated bytes hash to {got:016x}"));
        }
        Ok(Arc::new(raw))
    }
}

// ---------------------------------------------------------------------------------------------
// The host
// ---------------------------------------------------------------------------------------------

/// A read outside the saved bytes, per 64 KiB range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hole {
    pub kind: &'static str,
    /// The first address read in the range.
    pub first: u64,
    /// The range's start (a block address).
    pub start: u64,
    /// Reads that touched the range.
    pub reads: u64,
    /// Why, for a block the save lists but cannot give.
    pub detail: String,
}

impl Hole {
    pub fn line(&self) -> String {
        let mut s = format!("{} {:#x} range {:#x}..{:#x} reads {}", self.kind, self.first, self.start, self.start + BLOCK_BYTES - 1, self.reads);
        if !self.detail.is_empty() {
            s.push_str(&format!(" ({})", self.detail));
        }
        s
    }
}

struct OPage {
    data: Box<[u8; 4096]>,
    known: [u64; 64],
}

impl OPage {
    fn new() -> OPage {
        OPage { data: Box::new([0; 4096]), known: [0; 64] }
    }

    #[inline]
    fn is_known(&self, o: usize) -> bool {
        self.known[o >> 6] >> (o & 63) & 1 != 0
    }

    #[inline]
    fn set_known(&mut self, o: usize) {
        self.known[o >> 6] |= 1 << (o & 63);
    }
}

/// What one block address resolves to for this frame.
#[derive(Clone)]
enum Block {
    Data(Arc<Vec<u8>>),
    Hole(&'static str, String),
}

struct State {
    frame: usize,
    list: Arc<HashMap<u64, u64>>,
    overlay: HashMap<u64, OPage>,
    holes: BTreeMap<u64, Hole>,
    /// The last block resolved (a stream's reads stay in one block for long stretches).
    last: Option<(u64, Block)>,
    clock: u64,
}

pub struct FileHost {
    save: Arc<Save>,
    st: Mutex<State>,
    pub flips: AtomicU64,
    pub eops: AtomicU64,
    /// Flips accepted this run, in order: (handle, index, arg).
    pub flip_log: Mutex<Vec<(i32, i32, i64)>>,
    /// The frame's blocks are mapped in this process (`census::map_frame`, which the old core's stage preparation
    /// reads descriptors and code through): every write the walk makes is copied there too.
    mirror: std::sync::atomic::AtomicBool,
    /// The guest ranges written into the mapped copy since the last `take_mirrored`.
    mirrored: Mutex<super::issue::arena::RangeSet>,
}

impl FileHost {
    /// A host over frame `frame` of the save.
    pub fn new(save: Arc<Save>, frame: usize) -> Result<FileHost, String> {
        let list = save.frame_blocks(frame)?;
        Ok(FileHost {
            save,
            st: Mutex::new(State { frame, list, overlay: HashMap::new(), holes: BTreeMap::new(), last: None, clock: 0 }),
            flips: AtomicU64::new(0),
            eops: AtomicU64::new(0),
            flip_log: Mutex::new(Vec::new()),
            mirror: std::sync::atomic::AtomicBool::new(false),
            mirrored: Mutex::new(Default::default()),
        })
    }

    /// Whether the walk's writes are copied into the frame's mapped blocks as well (see `mirror`). A session has it on only around the frame's issue: the reader-only pass of the replay's text
    /// (`run_frame`) must not write into the mapped copy, which the recorder's dirty set would not see.
    pub fn set_mirror(&self, on: bool) {
        self.mirror.store(on, Ordering::Relaxed);
    }

    fn mirror_bytes(&self, a: u64, data: &[u8]) {
        if self.mirror.load(Ordering::Relaxed) && crate::mem::readable(a, data.len() as u64) {
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), a as *mut u8, data.len()) };
            self.mirrored.lock().add(a, a + data.len() as u64);
        }
    }

    /// The guest ranges written into the mapped copy since the last call (and forgets them): the save's bytes go back
    /// there for the next frame of a session.
    pub fn take_mirrored(&self) -> super::issue::arena::RangeSet {
        std::mem::take(&mut *self.mirrored.lock())
    }

    pub fn save(&self) -> &Arc<Save> {
        &self.save
    }

    /// Starts a run of frame `frame`: the overlay, the holes and the counters are dropped (the inflated blocks stay).
    pub fn reset(&self, frame: usize) -> Result<(), String> {
        let list = self.save.frame_blocks(frame)?;
        let mut st = self.st.lock();
        st.frame = frame;
        st.list = list;
        st.overlay.clear();
        st.holes.clear();
        st.last = None;
        st.clock = 0;
        self.flips.store(0, Ordering::Relaxed);
        self.eops.store(0, Ordering::Relaxed);
        self.flip_log.lock().clear();
        Ok(())
    }

    pub fn frame(&self) -> usize {
        self.st.lock().frame
    }

    /// The holes of this run, by range, in address order.
    pub fn holes(&self) -> Vec<Hole> {
        self.st.lock().holes.values().cloned().collect()
    }

    /// Puts dwords at `a` as the replay's own input (the saved command buffers): in the overlay, known.
    pub fn put(&self, a: u64, words: &[u32]) {
        let mut bytes = Vec::with_capacity(4 * words.len());
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        scatter(&mut self.st.lock().overlay, a, &bytes, None);
    }

    /// The bytes at `a` as the frame has them now (overlay over the frame's blocks); what is in neither is zero and a hole.
    pub(super) fn read_bytes(&self, a: u64, out: &mut [u8]) {
        let mut known = vec![false; out.len()];
        gather(&self.save, &mut self.st.lock(), a, out, &mut known);
    }

    fn write_bytes(&self, a: u64, data: &[u8]) {
        scatter(&mut self.st.lock().overlay, a, data, None);
        self.mirror_bytes(a, data);
    }
}

/// The block at `baddr` as this frame has it.
fn resolve(save: &Save, st: &mut State, baddr: u64) -> Block {
    if let Some((b, r)) = &st.last {
        if *b == baddr {
            return r.clone();
        }
    }
    let r = match st.list.get(&baddr) {
        None => Block::Hole(HOLE_UNSAVED_READ, String::new()),
        Some(&hash) => match save.raw_block(hash) {
            Ok(d) => Block::Data(d),
            Err((kind, why)) => Block::Hole(kind, why),
        },
    };
    st.last = Some((baddr, r.clone()));
    r
}

/// Reads `out.len()` bytes at `a`: overlay bytes first, then the frame's blocks. `known[i]` says byte i was found; the
/// others are zero and every range that has one is noted as a hole.
fn gather(save: &Save, st: &mut State, a: u64, out: &mut [u8], known: &mut [bool]) {
    let len = out.len();
    let mut i = 0usize;
    // The ranges this read already counted in (one read counts once in a range, however many pages it spans).
    let mut counted: Vec<u64> = Vec::new();
    while i < len {
        let addr = a.wrapping_add(i as u64);
        let off = (addr & 0xFFF) as usize;
        let n = (4096 - off).min(len - i);
        let mut missing = n;
        if let Some(p) = st.overlay.get(&(addr >> 12)) {
            for k in 0..n {
                if p.is_known(off + k) {
                    out[i + k] = p.data[off + k];
                    known[i + k] = true;
                    missing -= 1;
                } else {
                    out[i + k] = 0;
                    known[i + k] = false;
                }
            }
        } else {
            out[i..i + n].fill(0);
            known[i..i + n].fill(false);
        }
        if missing > 0 {
            let baddr = addr & BLOCK_MASK;
            let block = resolve(save, st, baddr);
            let mut first_bad = None;
            for k in 0..n {
                if known[i + k] {
                    continue;
                }
                let boff = (addr + k as u64 - baddr) as usize;
                match &block {
                    Block::Data(d) if boff < d.len() => {
                        out[i + k] = d[boff];
                        known[i + k] = true;
                    }
                    _ => {
                        first_bad.get_or_insert(addr + k as u64);
                    }
                }
            }
            if let Some(first) = first_bad {
                let (kind, detail) = match &block {
                    Block::Hole(k, d) => (*k, d.clone()),
                    Block::Data(_) => (HOLE_UNSAVED_READ, String::new()),
                };
                let again = counted.contains(&baddr);
                counted.push(baddr);
                st.holes.entry(baddr).and_modify(|h| h.reads += u64::from(!again)).or_insert(Hole { kind, first, start: baddr, reads: 1, detail });
            }
        }
        i += n;
    }
}

/// Writes bytes into the overlay (only those flagged in `known`, when given).
fn scatter(overlay: &mut HashMap<u64, OPage>, a: u64, data: &[u8], known: Option<&[bool]>) {
    let mut i = 0usize;
    while i < data.len() {
        let addr = a.wrapping_add(i as u64);
        let off = (addr & 0xFFF) as usize;
        let n = (4096 - off).min(data.len() - i);
        let page = overlay.entry(addr >> 12).or_insert_with(OPage::new);
        for k in 0..n {
            if known.is_none_or(|m| m[i + k]) {
                page.data[off + k] = data[i + k];
                page.set_known(off + k);
            }
        }
        i += n;
    }
}

impl Host for FileHost {
    fn valid(&self, a: u64, len: u64) -> bool {
        a >= crate::mem::GUEST_BASE && a.checked_add(len).is_some_and(|e| e <= crate::mem::GUEST_END)
    }

    fn mapped(&self, a: u64, len: u64) -> bool {
        self.valid(a, len)
    }

    fn rd32(&self, a: u64) -> u32 {
        let mut b = [0u8; 4];
        self.read_bytes(a, &mut b);
        u32::from_le_bytes(b)
    }

    fn rd64(&self, a: u64) -> u64 {
        let mut b = [0u8; 8];
        self.read_bytes(a, &mut b);
        u64::from_le_bytes(b)
    }

    fn wr32(&self, a: u64, v: u32) {
        self.write_bytes(a, &v.to_le_bytes());
    }

    fn wr64(&self, a: u64, v: u64) {
        self.write_bytes(a, &v.to_le_bytes());
    }

    fn fill32(&self, a: u64, v: u32, dwords: u64) {
        let chunk = 16384u64;
        let pattern: Vec<u8> = (0..chunk.min(dwords)).flat_map(|_| v.to_le_bytes()).collect();
        let mut done = 0u64;
        while done < dwords {
            let n = chunk.min(dwords - done);
            self.write_bytes(a + 4 * done, &pattern[..4 * n as usize]);
            done += n;
        }
    }

    /// As memmove does. Bytes the source does not have (holes, noted as reads) are not made known at the destination.
    fn copy(&self, dst: u64, src: u64, bytes: u64) {
        let n = bytes as usize;
        let mut data = vec![0u8; n];
        let mut known = vec![false; n];
        let mut st = self.st.lock();
        gather(&self.save, &mut st, src, &mut data, &mut known);
        scatter(&mut st.overlay, dst, &data, Some(&known));
        drop(st);
        // Only the bytes the source had (runs of them) reach the mapped copy.
        let mut i = 0;
        while i < n {
            if !known[i] {
                i += 1;
                continue;
            }
            let start = i;
            while i < n && known[i] {
                i += 1;
            }
            self.mirror_bytes(dst + start as u64, &data[start..i]);
        }
    }

    fn clock(&self) -> u64 {
        let mut st = self.st.lock();
        st.clock += 1;
        st.clock
    }

    fn shutting_down(&self) -> bool {
        false
    }

    fn eop(&self, _ctx: u32) {
        self.eops.fetch_add(1, Ordering::Relaxed);
    }

    /// The flip is accepted and answered with the display the save names for this frame (the pitch is not in the save: 0).
    fn flip(&self, handle: i32, index: i32, arg: i64) -> Result<FlipInfo, i32> {
        self.flip_log.lock().push((handle, index, arg));
        self.flips.fetch_add(1, Ordering::Relaxed);
        let i = self.st.lock().frame;
        let (flip, d) = (self.save.meta.flip[i], self.save.meta.display[i]);
        // The save names no display for this frame: the flip fails (counted as flip_failed), no size is guessed.
        let Some(d) = d else { return Err(ERR_NO_DISPLAY) };
        Ok(FlipInfo { display_ordinal: flip, address: d.address, width: d.width, height: d.height, pitch: 0, pixel_format: d.format })
    }

    fn display_busy(&self, _handle: i32, _index: i32) -> bool {
        false
    }

    fn note_flip(&self) -> u64 {
        self.flips.load(Ordering::Relaxed)
    }

    fn pause(&self, _spins: u32) {
        std::thread::yield_now();
    }

    /// A wait the saved stream does not satisfy is refused by name at once.
    fn wait_budget(&self) -> Duration {
        Duration::ZERO
    }
}

// ---------------------------------------------------------------------------------------------
// SHA-1 (the save's block hash; no crate for it in the build)
// ---------------------------------------------------------------------------------------------

pub fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476, 0xC3D2_E1F0];
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 80];
        for (i, c) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes(c.try_into().unwrap());
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | (!b & d), 0x5A82_7999),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(*wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = t;
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e]) {
            *x = x.wrapping_add(y);
        }
    }
    let mut out = [0u8; 20];
    for (i, x) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&x.to_be_bytes());
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Tests, and the test-only save writer (the contract's exact format)
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod testsave {
    use super::*;

    /// One frame of a test save.
    pub struct TestFrame {
        pub flip: u64,
        pub display: Display,
        /// The frame's commands, as a trace file's bytes.
        pub trace: Vec<u8>,
        /// The memory the frame needs: (block address, bytes; at most 65536).
        pub blocks: Vec<(u64, Vec<u8>)>,
    }

    /// How a test writer compresses a block.
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum Deflate {
        Zlib,
        Raw,
    }

    pub fn temp_dir(tag: &str) -> PathBuf {
        use std::sync::atomic::AtomicU32;
        static N: AtomicU32 = AtomicU32::new(0);
        let d = std::env::temp_dir().join(format!("nfsave-test-{}-{}-{}", std::process::id(), tag, N.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Writes an NFSAVE1 save into `dir` as the contract says: identical blocks stored once, blocks in any order.
    pub fn write(dir: &Path, screen: &str, frames: &[TestFrame], how: Deflate) {
        let mut bin: Vec<u8> = Vec::new();
        let mut idx: Vec<u8> = Vec::new();
        let mut stored: HashMap<u64, ()> = HashMap::new();
        let mut meta = format!("format={FORMAT_V1}\nscreen={screen}\nexe=test.exe\nframes={}\n", frames.len());
        for (i, f) in frames.iter().enumerate() {
            let mut list = Vec::new();
            for (addr, bytes) in &f.blocks {
                assert!(addr % BLOCK_BYTES == 0 && bytes.len() as u64 <= BLOCK_BYTES && !bytes.is_empty());
                let hash = block_hash(bytes);
                if stored.insert(hash, ()).is_none() {
                    let z = match how {
                        Deflate::Zlib => miniz_oxide::deflate::compress_to_vec_zlib(bytes, 6),
                        Deflate::Raw => miniz_oxide::deflate::compress_to_vec(bytes, 6),
                    };
                    idx.extend_from_slice(&addr.to_le_bytes());
                    idx.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                    idx.extend_from_slice(&(z.len() as u32).to_le_bytes());
                    idx.extend_from_slice(&(bin.len() as u64).to_le_bytes());
                    idx.extend_from_slice(&hash.to_le_bytes());
                    bin.extend_from_slice(&z);
                }
                list.extend_from_slice(&addr.to_le_bytes());
                list.extend_from_slice(&hash.to_le_bytes());
            }
            std::fs::write(dir.join(format!("frame-{i}.blocks")), list).unwrap();
            std::fs::write(dir.join(format!("cmd-{i}.nftrace")), &f.trace).unwrap();
            let pic = [10u8, 20, 30, 255].repeat(4);
            std::fs::write(dir.join(format!("picture-{i}.png")), crate::gpu::png::encode(2, 2, &pic)).unwrap();
            let d = f.display;
            meta.push_str(&format!("frame.{i}.flip={}\nframe.{i}.display={}x{}:{}:{:x}\n", f.flip, d.width, d.height, d.format, d.address));
        }
        std::fs::write(dir.join("blocks.bin"), bin).unwrap();
        std::fs::write(dir.join("blocks.idx"), idx).unwrap();
        std::fs::write(dir.join("meta.txt"), meta).unwrap();
    }

    pub fn display() -> Display {
        Display { width: 1920, height: 1080, format: 0x80000000, address: 0x4_2000_0000 }
    }
}

#[cfg(test)]
mod tests {
    use super::testsave::*;
    use super::*;
    use crate::gpu::native_frame::reader::Reader;
    use crate::gpu::native_frame::trace::{self, SharedBuf, TraceWriter};
    use crate::gpu::native_frame::{LabelBook, SparseHost};
    use crate::hle::libs::agc_cmd::{DS_MAGIC, op, pop};

    const B: u64 = 0x4_0000_0000;

    fn pkt(opcode: u32, payload: &[u32]) -> Vec<u32> {
        let mut v = vec![(3 << 30) | (((payload.len() as u32) - 1) << 16) | (opcode << 8)];
        v.extend_from_slice(payload);
        v
    }

    fn lo(a: u64) -> u32 {
        a as u32
    }

    fn hi(a: u64) -> u32 {
        (a >> 32) as u32
    }

    fn wait_eq(addr: u64, value: u32) -> Vec<u32> {
        pkt(op::WAIT_REG_MEM, &[(1 << 4) | 3, lo(addr), hi(addr), value, 0xFFFF_FFFF, 10])
    }

    fn write_label(addr: u64, value: u32) -> Vec<u32> {
        pkt(op::WRITE_DATA, &[5 << 8, lo(addr), hi(addr), value])
    }

    fn flip() -> Vec<u32> {
        pkt(op::NOP, &[DS_MAGIC, pop::FLIP, 1, 0, 0, 0, 0])
    }

    fn cat(parts: &[Vec<u32>]) -> Vec<u32> {
        parts.iter().flatten().copied().collect()
    }

    /// A trace file with one submission buffer at `base`.
    fn trace_of(base: u64, words: &[u32]) -> Vec<u8> {
        let buf = SharedBuf::default();
        let w = TraceWriter::with_writer(Box::new(buf.clone())).unwrap();
        w.set_active(true);
        w.record(crate::gpu::GFX, trace::KIND_SUBMISSION_START, 1, &[]);
        w.record(crate::gpu::GFX, trace::KIND_SUBMISSION_BUFFER, base, words);
        w.set_active(false);
        let b = buf.0.lock().clone();
        b
    }

    fn bytes_of(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn open(dir: &Path) -> Arc<Save> {
        Arc::new(Save::open(dir).expect("the save opens"))
    }

    #[test]
    fn sha1_known_vectors() {
        let hex = |d: [u8; 20]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert_eq!(hex(sha1(b"abc")), "a9993e364706816aba3e25717850c26c9cd0d89d");
        assert_eq!(hex(sha1(b"")), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        assert_eq!(hex(sha1(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")), "84983e441c3bd26ebaae4aa1f95129e5e54670f1");
    }

    #[test]
    fn meta_parse_and_refusals() {
        let ok = "format=NFSAVE1\nscreen=4-2v6\nexe=a.exe\nframes=1\nframe.0.flip=7\nframe.0.display=3840x2160:2:4_0000_0000\n";
        assert!(Meta::parse(ok).is_err(), "'_' is not hex");
        let ok = "format=NFSAVE1\nscreen=4-2v6\nexe=a.exe\nframes=1\nframe.0.flip=7\nframe.0.display=3840x2160:2:400000000\n";
        let m = Meta::parse(ok).unwrap();
        assert_eq!((m.screen.as_str(), m.frames, m.flip[0]), ("4-2v6", 1, 7));
        assert_eq!(m.display[0], Some(Display { width: 3840, height: 2160, format: 2, address: 0x4_0000_0000 }));
        assert_eq!(Meta::parse(&ok.replace("NFSAVE1", "NFSAVE2")).unwrap().format, "NFSAVE2");
        assert!(Meta::parse(&ok.replace("NFSAVE1", "NFSAVE3")).unwrap_err().contains("NFSAVE2"));
        // The live save writes the whole 64-bit pixel format word (seen: 9295429631463129088 for a 3840x2160 display).
        let wide = Meta::parse(&ok.replace(":2:", ":9295429631463129088:")).unwrap();
        assert_eq!(wide.display[0].unwrap().format, 9_295_429_631_463_129_088);
        assert!(Meta::parse(&ok.replace("frame.0.flip=7\n", "")).unwrap_err().contains("frame.0.flip"));
    }

    #[test]
    fn round_trip_through_the_file_host() {
        // A frame whose commands wait on a label the save holds, write one, and flip; replayed from the file it counts
        // what the same stream counts on a sparse memory that holds the same bytes, and it has no hole.
        let label_in = B + 0x1_0000 + 0x40;
        let label_out = B + 0x2_0000 + 0x10;
        let stream = cat(&[wait_eq(label_in, 0xABCD), write_label(label_out, 5), flip()]);
        let cmd = B + 0x10_0000;
        let mut block = vec![0u8; 65536];
        block[0x40..0x44].copy_from_slice(&0xABCDu32.to_le_bytes());
        let dir = temp_dir("rt");
        write(&dir, "title", &[TestFrame { flip: 9, display: display(), trace: trace_of(cmd, &stream), blocks: vec![(B + 0x1_0000, block.clone())] }], Deflate::Zlib);

        let save = open(&dir);
        assert_eq!((save.meta.screen.as_str(), save.meta.frames), ("title", 1));
        let host = Arc::new(FileHost::new(save.clone(), 0).unwrap());
        // Reads of the saved block, across its edges.
        assert_eq!(host.rd32(label_in), 0xABCD);
        assert_eq!(host.rd64(label_in), 0xABCD);
        assert_eq!(host.rd32(B + 0x1_0000 + 65532), 0);
        assert!(host.holes().is_empty());
        assert_eq!(save.inflated.load(Ordering::Relaxed), 1);

        let records = trace::parse(&std::fs::read(save.trace_path(0)).unwrap()).unwrap();
        host.reset(0).unwrap();
        let from_file = trace::replay_on(&records, host.clone(), &|a, w| host.put(a, w), &[]);
        // The same stream on a sparse memory that holds the label.
        let sparse = Arc::new(SparseHost::new());
        sparse.put(label_in, &[0xABCD]);
        let want = trace::replay_on(&records, sparse.clone(), &|a, w| sparse.put(a, w), &[]);
        let (a, b) = (trace::counts_of(&from_file, "gfx"), trace::counts_of(&want, "gfx"));
        assert_eq!((a.packets, a.waits, a.labels, a.flips, a.submits), (b.packets, b.waits, b.labels, b.flips, b.submits));
        assert_eq!((a.waits, a.labels, a.flips), (1, 1, 1));
        assert!(from_file.stops.is_empty());
        assert_eq!(trace::skips_of(&from_file, "gfx").count(name_wait_timeout()), 0, "the wait was satisfied by the saved word");
        assert!(host.holes().is_empty(), "{:?}", host.holes());
        // The write is in the overlay, the flip is the save's display.
        assert_eq!(host.rd32(label_out), 5);
        assert_eq!(host.flips.load(Ordering::Relaxed), 1);
        assert_eq!(host.flip(1, 0, 0).unwrap().display_ordinal, 9);
        assert_eq!(host.flip(1, 0, 0).unwrap().width, 1920);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn name_wait_timeout() -> &'static str {
        crate::gpu::native_frame::name::WAIT_TIMEOUT
    }

    #[test]
    fn a_read_outside_the_saved_blocks_is_a_hole_once_per_range() {
        let dir = temp_dir("hole");
        write(&dir, "title", &[TestFrame { flip: 1, display: display(), trace: trace_of(B, &[]), blocks: vec![(B + 0x1_0000, vec![7u8; 65536])] }], Deflate::Zlib);
        let host = FileHost::new(open(&dir), 0).unwrap();
        assert_eq!(host.rd32(B + 0x1_0010), 0x0707_0707);
        assert!(host.holes().is_empty());
        // Not in the frame's list: named, address kept, value zero (never invented).
        assert_eq!(host.rd32(B + 0x5_0008), 0);
        assert_eq!(host.rd64(B + 0x5_0100), 0);
        assert_eq!(host.rd32(B + 0x9_0000), 0);
        let h = host.holes();
        assert_eq!(h.len(), 2, "one per 64 KiB range: {h:?}");
        assert_eq!((h[0].kind, h[0].first, h[0].start, h[0].reads), (HOLE_UNSAVED_READ, B + 0x5_0008, B + 0x5_0000, 2));
        assert_eq!((h[1].first, h[1].reads), (B + 0x9_0000, 1));
        assert!(h[0].line().starts_with(&format!("unsaved_read {:#x} range", B + 0x5_0008)), "{}", h[0].line());
        // A read that starts inside a saved block and runs past its end is a hole for the bytes past it.
        host.reset(0).unwrap();
        assert_eq!(host.rd64(B + 0x1_0000 + 65532), 0x0000_0000_0707_0707);
        let h = host.holes();
        assert_eq!(h.len(), 1);
        assert_eq!(h[0].start, B + 0x2_0000);
        // A short block (the end of a mapping): the bytes past its length are holes.
        let _ = std::fs::remove_dir_all(&dir);
        let dir = temp_dir("short");
        write(&dir, "title", &[TestFrame { flip: 1, display: display(), trace: trace_of(B, &[]), blocks: vec![(B, vec![1u8; 100])] }], Deflate::Raw);
        let host = FileHost::new(open(&dir), 0).unwrap();
        assert_eq!(host.rd32(B + 96), 0x0101_0101);
        assert!(host.holes().is_empty());
        assert_eq!(host.rd32(B + 100), 0);
        assert_eq!(host.holes().len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_overlay_takes_writes_and_resets_between_runs() {
        let dir = temp_dir("overlay");
        let block = vec![0x11u8; 65536];
        write(&dir, "title", &[TestFrame { flip: 1, display: display(), trace: trace_of(B, &[]), blocks: vec![(B, block)] }], Deflate::Zlib);
        let host = FileHost::new(open(&dir), 0).unwrap();
        let (saved, unsaved) = (B + 0x20, B + 0x4_0000);
        host.wr32(saved, 0xDEAD_BEEF);
        host.wr32(unsaved, 0x1234_5678);
        host.wr64(unsaved + 8, 0x0102_0304_0506_0708);
        assert_eq!(host.rd32(saved), 0xDEAD_BEEF);
        assert_eq!(host.rd32(saved + 4), 0x1111_1111, "the rest of the block is the saved bytes");
        assert_eq!(host.rd32(unsaved), 0x1234_5678, "a written word is known: no hole");
        assert_eq!(host.rd64(unsaved + 8), 0x0102_0304_0506_0708);
        assert!(host.holes().is_empty());
        // A read of two written bytes and two never written is a hole for the last two only.
        assert_eq!(host.rd32(unsaved + 14), 0x0102);
        assert_eq!(host.holes().len(), 1);
        // memmove: the source's known bytes move, a source hole stays a hole at the destination.
        host.copy(B + 0x100, unsaved, 24);
        assert_eq!(host.rd32(B + 0x100), 0x1234_5678);
        host.reset(0).unwrap();
        assert!(host.holes().is_empty());
        assert_eq!(host.rd32(saved), 0x1111_1111, "the overlay is dropped with the run");
        assert_eq!(host.rd32(unsaved), 0);
        assert_eq!(host.holes().len(), 1, "after the reset the written word is unknown again");
        assert_eq!(host.flips.load(Ordering::Relaxed), 0);
        // The blocks are not inflated again by a second run.
        let inflated = host.save().inflated.load(Ordering::Relaxed);
        host.reset(0).unwrap();
        assert_eq!(host.rd32(saved), 0x1111_1111);
        assert_eq!(host.save().inflated.load(Ordering::Relaxed), inflated);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn frames_list_their_own_blocks_and_equal_blocks_are_stored_once() {
        let dir = temp_dir("frames");
        let same = vec![0x5Au8; 65536];
        let other = vec![0x6Bu8; 65536];
        let f0 = TestFrame { flip: 1, display: display(), trace: trace_of(B, &[]), blocks: vec![(B, same.clone()), (B + 0x1_0000, other.clone())] };
        // Frame 1: the same bytes at another address, and the first address with other bytes.
        let f1 = TestFrame { flip: 2, display: display(), trace: trace_of(B, &[]), blocks: vec![(B + 0x2_0000, same.clone()), (B, other.clone())] };
        write(&dir, "title", &[f0, f1], Deflate::Zlib);
        let idx = std::fs::read(dir.join("blocks.idx")).unwrap();
        assert_eq!(idx.len(), 2 * IDX_RECORD, "two distinct blocks, three listed");
        let save = open(&dir);
        let host = FileHost::new(save, 0).unwrap();
        assert_eq!(host.rd32(B), 0x5A5A_5A5A);
        assert_eq!(host.rd32(B + 0x1_0000), 0x6B6B_6B6B);
        assert_eq!(host.rd32(B + 0x2_0000), 0);
        assert_eq!(host.holes().len(), 1, "frame 0 does not list the third block");
        host.reset(1).unwrap();
        assert_eq!(host.rd32(B), 0x6B6B_6B6B);
        assert_eq!(host.rd32(B + 0x2_0000), 0x5A5A_5A5A);
        assert!(host.holes().is_empty());
        assert_eq!(host.rd32(B + 0x1_0000), 0, "frame 1 lists only what it touches");
        assert_eq!(host.holes().len(), 1);
        assert!(FileHost::new(open(&dir), 2).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_listed_block_the_save_cannot_give_is_a_named_hole() {
        let dir = temp_dir("bad");
        let a = vec![0x21u8; 65536];
        let b = vec![0x22u8; 65536];
        write(&dir, "title", &[TestFrame { flip: 1, display: display(), trace: trace_of(B, &[]), blocks: vec![(B, a.clone()), (B + 0x1_0000, b.clone())] }], Deflate::Zlib);
        // Corrupt the second block's bytes in blocks.bin (the first record's compressed length is where the second starts).
        let idx = std::fs::read(dir.join("blocks.idx")).unwrap();
        let second_off = u64::from_le_bytes(idx[IDX_RECORD + 16..IDX_RECORD + 24].try_into().unwrap()) as usize;
        let mut bin = std::fs::read(dir.join("blocks.bin")).unwrap();
        for x in &mut bin[second_off + 4..second_off + 12] {
            *x ^= 0xFF;
        }
        std::fs::write(dir.join("blocks.bin"), &bin).unwrap();
        // And list a block whose hash is nowhere in blocks.idx.
        let mut list = std::fs::read(dir.join("frame-0.blocks")).unwrap();
        list.extend_from_slice(&(B + 0x2_0000).to_le_bytes());
        list.extend_from_slice(&0x0BAD_0BAD_0BAD_0BADu64.to_le_bytes());
        std::fs::write(dir.join("frame-0.blocks"), &list).unwrap();
        let host = FileHost::new(open(&dir), 0).unwrap();
        assert_eq!(host.rd32(B), 0x2121_2121);
        assert_eq!(host.rd32(B + 0x1_0000), 0);
        assert_eq!(host.rd32(B + 0x2_0000), 0);
        let h = host.holes();
        assert_eq!(h.len(), 2);
        assert_eq!(h[0].kind, HOLE_BLOCK_UNREADABLE);
        assert_eq!(h[1].kind, HOLE_BLOCK_MISSING);
        // A listing that is not 64 KiB aligned, and one that is cut short, refuse at the start.
        let mut bad = list.clone();
        bad[0] = 4;
        std::fs::write(dir.join("frame-0.blocks"), &bad).unwrap();
        assert!(open(&dir).frame_blocks(0).unwrap_err().contains("aligned"));
        std::fs::write(dir.join("frame-0.blocks"), &list[..list.len() - 3]).unwrap();
        assert!(open(&dir).frame_blocks(0).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_replay_that_reads_an_unsaved_word_reports_the_hole_and_ends_the_wait() {
        let label = B + 0x7_0000 + 8;
        let stream = cat(&[wait_eq(label, 1), write_label(B + 0x1_0000, 2)]);
        let dir = temp_dir("replay-hole");
        write(&dir, "title", &[TestFrame { flip: 1, display: display(), trace: trace_of(B + 0x10_0000, &stream), blocks: vec![] }], Deflate::Zlib);
        let save = open(&dir);
        let host = Arc::new(FileHost::new(save.clone(), 0).unwrap());
        let records = trace::parse(&std::fs::read(save.trace_path(0)).unwrap()).unwrap();
        let report = trace::replay_on(&records, host.clone(), &|a, w| host.put(a, w), &[]);
        let holes = host.holes();
        assert_eq!(holes.len(), 1, "{holes:?}");
        assert_eq!((holes[0].kind, holes[0].first), (HOLE_UNSAVED_READ, label));
        assert!(report.stops.is_empty());
        // The overlay is dropped by the reset: the same run again gives the same hole list.
        host.reset(0).unwrap();
        let _ = trace::replay_on(&records, host.clone(), &|a, w| host.put(a, w), &[]);
        assert_eq!(host.holes(), holes);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_reader_runs_on_the_file_host_directly() {
        let dir = temp_dir("reader");
        let cmd = B + 0x10_0000;
        let stream = cat(&[write_label(B + 0x3_0000, 3), flip()]);
        write(&dir, "title", &[TestFrame { flip: 4, display: display(), trace: trace_of(cmd, &stream), blocks: vec![] }], Deflate::Zlib);
        let host = Arc::new(FileHost::new(open(&dir), 0).unwrap());
        host.put(cmd, &stream);
        let mut r = Reader::new("gfx", crate::gpu::GFX, false, host.clone(), Arc::new(LabelBook::default()));
        r.run(cmd, stream.len() as u32);
        assert_eq!((r.counts.labels, r.counts.flips), (1, 1));
        assert_eq!(host.rd32(B + 0x3_0000), 3);
        assert!(host.holes().is_empty());
        assert_eq!(bytes_of(&[1]).len(), 4);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
