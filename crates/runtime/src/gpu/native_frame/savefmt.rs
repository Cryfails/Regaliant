//! The saved-frame format NFSAVE2 (the contract between the save tool and the replay): a directory
//! holding a run of frames from one screen. NFSAVE1 (the same without `regs-<i>.bin`) is still read: its frames
//! replay with empty registers and the named hole `regs_not_saved`.
//!
//! - `meta.txt`: UTF-8 `key=value` lines: `format=NFSAVE2`, `screen=`, `exe=`, `frames=<count>`, then per
//!   frame i `frame.<i>.flip=<flip ordinal>`, `frame.<i>.display=<width>x<height>:<format code>:<address
//!   hex>` and the frame's named holes `hole.<i>.<k>=<name> <address hex>`. Numbers are decimal except
//!   addresses: hex digits with no `0x`.
//! - `cmd-<i>.nftrace`: frame i's commands in the NFTRACE1 format (`trace.rs`).
//! - `blocks.bin`: raw-deflate blocks (`miniz_oxide::deflate::compress_to_vec`) appended in any order. A
//!   block is guest memory at a 64 KiB aligned address, 65536 bytes (shorter only at the end of a mapping).
//! - `blocks.idx`: little-endian records of 32 bytes {addr u64, len u32, clen u32, offset u64 (into
//!   blocks.bin), hash u64}. The hash is `u64::from_le_bytes(sha1(raw block)[0..8])`. Identical blocks
//!   (same hash and length) are stored once: their records share the offset.
//! - `frame-<i>.blocks`: little-endian records of 16 bytes {addr u64, hash u64}: the guest memory frame i's
//!   replay needs as it was at the start of that frame. Later frames list only what they touch.
//! - `cpuw-<i>.pages` (optional, save tool v4): the sorted, distinct 4 KiB pages the CPU wrote during frame i (every
//!   submission interval, the tail and the take after the frame was written), little-endian u64 page addresses. `meta.txt`
//!   names it: `frame.<i>.cpuw=cpuw-<i>.pages pages=<count> failed_takes=<count>`. A page not listed was not written by
//!   the CPU in that window, unless a take failed (`failed_takes` > 0: the list is then incomplete and says so).
//! - `cpuv-<i>.bin` (optional): the versions of the pages the save names `cpu_rewrote_between_reads` that the replay can
//!   prove: the raw deflate (`miniz_oxide`) of records {page u64, first_sub u32, last_sub u32, bytes [u8; 4096]} sorted by
//!   (page, first_sub). A record says: submissions `first_sub..=last_sub` of the frame (the walk's submission numbers, in
//!   the order of the `START` records of `cmd-<i>.nftrace`) see the page with these bytes. `meta.txt` names it:
//!   `frame.<i>.cpuv=cpuv-<i>.bin versions=<count>`. No line: no versions were saved and the frame replays as before.
//! - `gimg-<i>.bin` (optional, save tool v6): the texels of the GPU-written images frame i reads, read back from the old
//!   core's Vulkan images at the frame's start hold: raw bytes, the images one after another, each level-major then layer,
//!   rows tightly packed (the bytes `vkCmdCopyImageToBuffer` writes for the image's `VkFormat`; a level's width and height
//!   are `max(1, w >> level)` and `max(1, h >> level)`). `meta.txt` names it: `frame.<i>.gimg=gimg-<i>.bin images=<n>
//!   bytes=<total>` and, per image k, `gimg.<i>.<k>=base=<hex> vkformat=<i32> width= height= layers= levels= offset=
//!   bytes= fnv=<hex16>` (`fnv`: FNV-1a 64 of the image's bytes). No line: nothing was read back.
//! - `regs-<i>.bin` (NFSAVE2): each queue's register state at the frame's start (`RegSeed`, `encode_regs`).
//! - `picture-<i>.png`: the old core's presented picture of frame i.
//!
//! Replay rule: a read of guest memory not covered by `frame-<i>.blocks` is a hole named `unsaved_read`
//! with its address, never zero-filled silently; writes go to a per-run overlay dropped at the next run.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

pub const FORMAT: &str = "NFSAVE2";
/// The earlier format: no `regs-<i>.bin`.
pub const FORMAT_V1: &str = "NFSAVE1";
/// Block size and alignment.
pub const BLOCK: u64 = 65536;
pub const IDX_BYTES: usize = 32;
pub const FRAME_BLOCK_BYTES: usize = 16;

/// The first 8 bytes of the SHA-1 of a raw block, little endian.
pub fn block_hash(raw: &[u8]) -> u64 {
    let d = sce_elf::nid::sha1(raw);
    u64::from_le_bytes(d[..8].try_into().unwrap())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdxRec {
    pub addr: u64,
    pub len: u32,
    pub clen: u32,
    pub offset: u64,
    pub hash: u64,
}

impl IdxRec {
    pub fn encode(&self) -> [u8; IDX_BYTES] {
        let mut b = [0u8; IDX_BYTES];
        b[0..8].copy_from_slice(&self.addr.to_le_bytes());
        b[8..12].copy_from_slice(&self.len.to_le_bytes());
        b[12..16].copy_from_slice(&self.clen.to_le_bytes());
        b[16..24].copy_from_slice(&self.offset.to_le_bytes());
        b[24..32].copy_from_slice(&self.hash.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8]) -> IdxRec {
        IdxRec {
            addr: u64::from_le_bytes(b[0..8].try_into().unwrap()),
            len: u32::from_le_bytes(b[8..12].try_into().unwrap()),
            clen: u32::from_le_bytes(b[12..16].try_into().unwrap()),
            offset: u64::from_le_bytes(b[16..24].try_into().unwrap()),
            hash: u64::from_le_bytes(b[24..32].try_into().unwrap()),
        }
    }
}

/// Writes `blocks.bin` and `blocks.idx` of one save: identical blocks are stored once.
pub struct BlockStore {
    dir: PathBuf,
    bin: BufWriter<File>,
    bin_len: u64,
    /// (hash, length) -> (offset, compressed length) of the stored copy.
    by_content: HashMap<(u64, u32), (u64, u32)>,
    idx: Vec<IdxRec>,
    have: HashSet<(u64, u64)>,
    /// Blocks offered, and blocks whose content was stored (the rest deduplicated).
    pub offered: u64,
    pub stored: u64,
}

impl BlockStore {
    /// Creates the store in `dir` (made if missing). Never overwrites: a directory that already holds a
    /// `blocks.bin` is refused.
    pub fn create(dir: &Path) -> std::io::Result<BlockStore> {
        std::fs::create_dir_all(dir)?;
        let f = std::fs::OpenOptions::new().write(true).create_new(true).open(dir.join("blocks.bin"))?;
        Ok(BlockStore { dir: dir.to_path_buf(), bin: BufWriter::new(f), bin_len: 0, by_content: HashMap::new(), idx: Vec::new(), have: HashSet::new(), offered: 0, stored: 0 })
    }

    /// Adds the block at `addr` and returns its hash. A block already stored at this address with this hash
    /// adds nothing; equal content at another address adds an index record only.
    pub fn add(&mut self, addr: u64, raw: &[u8]) -> std::io::Result<u64> {
        let hash = block_hash(raw);
        self.offered += 1;
        if !self.have.insert((addr, hash)) {
            return Ok(hash);
        }
        let key = (hash, raw.len() as u32);
        let (offset, clen) = match self.by_content.get(&key) {
            Some(&v) => v,
            None => {
                let z = miniz_oxide::deflate::compress_to_vec(raw, 3);
                self.bin.write_all(&z)?;
                let v = (self.bin_len, z.len() as u32);
                self.bin_len += z.len() as u64;
                self.by_content.insert(key, v);
                self.stored += 1;
                v
            }
        };
        self.idx.push(IdxRec { addr, len: raw.len() as u32, clen, offset, hash });
        Ok(hash)
    }

    /// Flushes `blocks.bin` and rewrites `blocks.idx` (so a save cut short is still readable).
    pub fn flush(&mut self) -> std::io::Result<()> {
        self.bin.flush()?;
        let mut out = Vec::with_capacity(self.idx.len() * IDX_BYTES);
        for r in &self.idx {
            out.extend_from_slice(&r.encode());
        }
        std::fs::write(self.dir.join("blocks.idx"), out)
    }

    /// Bytes of `blocks.bin` so far.
    pub fn bytes(&self) -> u64 {
        self.bin_len
    }

    pub fn records(&self) -> usize {
        self.idx.len()
    }
}

/// Writes `cpuw-<i>.pages` (`pages` sorted and distinct).
pub fn write_cpuw_pages(dir: &Path, i: usize, pages: &[u64]) -> std::io::Result<()> {
    let mut out = Vec::with_capacity(pages.len() * 8);
    for p in pages {
        out.extend_from_slice(&p.to_le_bytes());
    }
    std::fs::write(dir.join(format!("cpuw-{i}.pages")), out)
}

/// Reads `cpuw-<i>.pages`.
pub fn read_cpuw_pages(dir: &Path, i: usize) -> Result<Vec<u64>, String> {
    let path = dir.join(format!("cpuw-{i}.pages"));
    let raw = super::file_host::load::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    if raw.len() % 8 != 0 {
        return Err(format!("{} is truncated", path.display()));
    }
    Ok(raw.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect())
}

/// One version of a CPU-written page: submissions `first_sub..=last_sub` see `bytes` there (`cpuv-<i>.bin`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuVer {
    pub page: u64,
    pub first_sub: u32,
    pub last_sub: u32,
    /// Exactly `CPUV_PAGE` bytes.
    pub bytes: Vec<u8>,
}

/// The page size of `cpuv-<i>.bin`.
pub const CPUV_PAGE: usize = 4096;
/// One record of `cpuv-<i>.bin` before deflate.
const CPUV_REC: usize = 16 + CPUV_PAGE;

/// Encodes versions (sorted by page and first submission) as the raw deflate of their records.
pub fn encode_cpuv(vers: &[CpuVer]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(vers.len() * CPUV_REC);
    for v in vers {
        raw.extend_from_slice(&v.page.to_le_bytes());
        raw.extend_from_slice(&v.first_sub.to_le_bytes());
        raw.extend_from_slice(&v.last_sub.to_le_bytes());
        raw.extend_from_slice(&v.bytes);
    }
    miniz_oxide::deflate::compress_to_vec(&raw, 3)
}

/// Decodes `cpuv-<i>.bin`. A cut, unsorted or empty-range record is refused, never read as something else.
pub fn decode_cpuv(z: &[u8]) -> Result<Vec<CpuVer>, String> {
    let raw = miniz_oxide::inflate::decompress_to_vec(z).map_err(|e| format!("inflate: {e:?}"))?;
    if raw.len() % CPUV_REC != 0 {
        return Err("cpuv file is truncated".into());
    }
    let mut out: Vec<CpuVer> = Vec::with_capacity(raw.len() / CPUV_REC);
    for c in raw.chunks_exact(CPUV_REC) {
        let v = CpuVer {
            page: u64::from_le_bytes(c[0..8].try_into().unwrap()),
            first_sub: u32::from_le_bytes(c[8..12].try_into().unwrap()),
            last_sub: u32::from_le_bytes(c[12..16].try_into().unwrap()),
            bytes: c[16..].to_vec(),
        };
        if v.first_sub > v.last_sub {
            return Err(format!("cpuv file: page {:x} has the range {}..={}", v.page, v.first_sub, v.last_sub));
        }
        if out.last().is_some_and(|p| (p.page, p.first_sub) >= (v.page, v.first_sub)) {
            return Err("cpuv file: records are not sorted by (page, first submission)".into());
        }
        out.push(v);
    }
    Ok(out)
}

/// Writes `cpuv-<i>.bin`.
pub fn write_cpuv(dir: &Path, i: usize, vers: &[CpuVer]) -> std::io::Result<()> {
    std::fs::write(dir.join(format!("cpuv-{i}.bin")), encode_cpuv(vers))
}

/// Reads `cpuv-<i>.bin`.
pub fn read_cpuv(dir: &Path, i: usize) -> Result<Vec<CpuVer>, String> {
    let path = dir.join(format!("cpuv-{i}.bin"));
    decode_cpuv(&super::file_host::load::read(&path).map_err(|e| format!("{}: {e}", path.display()))?).map_err(|e| format!("{}: {e}", path.display()))
}

// ---------------------------------------------------------------------------------------------
// GPU image texels (`gimg-<i>.bin`, save tool v6)
// ---------------------------------------------------------------------------------------------

/// One GPU-written image read back at the frame's start: `data` is level-major then layer, rows tightly packed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedTexels {
    /// The T#'s guest base address.
    pub base: u64,
    /// The `VkFormat` the texels are in (the old core's image format).
    pub vkformat: i32,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    /// Slices of a 3D image (`layers` is 1 then, `levels` 1); 1 for a 2D image, an array or a cube.
    pub depth: u32,
    pub levels: u32,
    pub data: Vec<u8>,
}

/// A level's size in texels.
pub fn level_extent(width: u32, height: u32, level: u32) -> (u32, u32) {
    ((width >> level.min(31)).max(1), (height >> level.min(31)).max(1))
}

/// A level's size in texels and, for a 3D image of `depth` slices, its slice count: a level halves every extent, the depth
/// included, down to 1 (Vulkan spec, "Image Miplevel Sizing"). A 2D image (`depth` 1) has 1.
pub fn level_extent3(width: u32, height: u32, level: u32, depth: u32) -> (u32, u32, u32) {
    let (w, h) = level_extent(width, height, level);
    (w, h, (depth.max(1) >> level.min(31)).max(1))
}

impl SavedTexels {
    /// Texels of all levels and layers (the slices of every level of a 3D image).
    fn texels(&self) -> u64 {
        (0..self.levels).map(|l| level_extent3(self.width, self.height, l, self.depth)).map(|(w, h, d)| w as u64 * h as u64 * d as u64).sum::<u64>() * self.layers as u64
    }

    /// Bytes per texel the data holds (None: the data is not a whole number of texels, or empty).
    pub fn texel_bytes(&self) -> Option<u32> {
        let n = self.texels();
        (n > 0 && !self.data.is_empty() && self.data.len() as u64 % n == 0).then(|| (self.data.len() as u64 / n) as u32)
    }

    /// (byte offset, width, height) of one level of one layer. For a 3D image (`depth` > 1) the slices of the level follow
    /// each other, z-major, tightly packed: the offset is the start of the level's slice 0 (layer 0 only).
    pub fn region(&self, level: u32, layer: u32) -> Option<(u64, u32, u32)> {
        if level >= self.levels || layer >= self.layers {
            return None;
        }
        let tb = self.texel_bytes()? as u64;
        let at = |l: u32| level_extent(self.width, self.height, l);
        let before: u64 = (0..level).map(|l| level_extent3(self.width, self.height, l, self.depth)).map(|(w, h, d)| w as u64 * h as u64 * d as u64 * tb * self.layers as u64).sum();
        let (w, h) = at(level);
        Some((before + layer as u64 * w as u64 * h as u64 * tb, w, h))
    }
}

/// FNV-1a, 64 bits.
pub fn fnv1a64(data: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// One image's line in `meta.txt` (`gimg.<i>.<k>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GimgRec {
    pub base: u64,
    pub vkformat: i32,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    /// Slices of a 3D image; 1 otherwise (a line without `depth=` is 1).
    pub depth: u32,
    pub levels: u32,
    pub offset: u64,
    pub bytes: u64,
    pub fnv: u64,
    /// The frame whose file holds the bytes (`from=<j>` in the line): the image is the same, byte for byte, as the one the
    /// frame `j` stored at `offset` (a frame stores an image only when its bytes differ from the last one stored with the same
    /// base, format, size and levels). None: the bytes are in this frame's own file. `offset` is always the place in the file
    /// that holds them.
    pub from: Option<u32>,
}

/// What `meta.txt` says of a frame's `gimg-<i>.bin`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GimgMeta {
    /// Total bytes of the frame's own file (the records that have no `from`).
    pub bytes: u64,
    pub recs: Vec<GimgRec>,
}

impl GimgRec {
    fn text(&self) -> String {
        format!(
            "base={:x} vkformat={} width={} height={} layers={}{} levels={} offset={} bytes={} fnv={:016x}{}",
            self.base,
            self.vkformat,
            self.width,
            self.height,
            self.layers,
            if self.depth > 1 { format!(" depth={}", self.depth) } else { String::new() },
            self.levels,
            self.offset,
            self.bytes,
            self.fnv,
            self.from.map_or(String::new(), |j| format!(" from={j}"))
        )
    }

    fn parse(text: &str) -> Result<GimgRec, String> {
        let mut kv: HashMap<&str, &str> = HashMap::new();
        for t in text.split_whitespace() {
            let (k, v) = t.split_once('=').ok_or_else(|| format!("{t:?} is not key=value"))?;
            kv.insert(k, v);
        }
        let num = |k: &str| -> Result<u64, String> { kv.get(k).ok_or_else(|| format!("no {k}"))?.parse().map_err(|_| format!("{k} is not a number")) };
        let hex = |k: &str| -> Result<u64, String> { u64::from_str_radix(kv.get(k).ok_or_else(|| format!("no {k}"))?, 16).map_err(|_| format!("{k} is not hex")) };
        Ok(GimgRec {
            base: hex("base")?,
            vkformat: kv.get("vkformat").ok_or("no vkformat")?.parse().map_err(|_| "vkformat is not a number".to_string())?,
            width: num("width")? as u32,
            height: num("height")? as u32,
            layers: num("layers")? as u32,
            depth: if kv.contains_key("depth") { num("depth")? as u32 } else { 1 },
            levels: num("levels")? as u32,
            offset: num("offset")?,
            bytes: num("bytes")?,
            fnv: hex("fnv")?,
            from: if kv.contains_key("from") { Some(num("from")? as u32) } else { None },
        })
    }
}

/// The meta lines of frame `i`'s images, read back: `get` finds a key's value. None: no `frame.<i>.gimg` line. A line whose
/// count or total does not match the per-image lines is an error.
pub fn parse_gimg<'a>(i: usize, get: &dyn Fn(&str) -> Option<&'a str>) -> Result<Option<GimgMeta>, String> {
    let Some(line) = get(&format!("frame.{i}.gimg")) else { return Ok(None) };
    let bad = || format!("meta.txt: frame.{i}.gimg={line:?} is not gimg-<i>.bin images=<count> bytes=<total>");
    let mut parts = line.split_whitespace();
    if parts.next() != Some(&format!("gimg-{i}.bin")) {
        return Err(bad());
    }
    let (mut images, mut bytes) = (None, None);
    for t in parts {
        if let Some(n) = t.strip_prefix("images=") {
            images = n.parse::<u64>().ok();
        } else if let Some(n) = t.strip_prefix("bytes=") {
            bytes = n.parse::<u64>().ok();
        } else {
            return Err(bad());
        }
    }
    let (images, bytes) = (images.ok_or_else(bad)?, bytes.ok_or_else(bad)?);
    let mut recs = Vec::new();
    for k in 0..images {
        let text = get(&format!("gimg.{i}.{k}")).ok_or_else(|| format!("meta.txt: gimg.{i}.{k} is missing (frame.{i}.gimg says {images} images)"))?;
        recs.push(GimgRec::parse(text).map_err(|e| format!("meta.txt: gimg.{i}.{k}: {e}"))?);
    }
    if get(&format!("gimg.{i}.{images}")).is_some() {
        return Err(format!("meta.txt: gimg.{i}.{images} exists but frame.{i}.gimg says {images} images"));
    }
    if recs.iter().filter(|r| r.from.is_none()).map(|r| r.bytes).sum::<u64>() != bytes {
        return Err(format!("meta.txt: the gimg.{i} lines do not add up to the {bytes} bytes frame.{i}.gimg names"));
    }
    Ok(Some(GimgMeta { bytes, recs }))
}

/// Writes `gimg-<i>.bin` (the images one after another) and returns the meta record of each.
pub fn write_gimg(dir: &Path, i: usize, imgs: &[SavedTexels]) -> std::io::Result<GimgMeta> {
    write_gimg_with(dir, i, imgs, &vec![None; imgs.len()])
}

/// [`write_gimg`] where image `k` with `refs[k] = Some((frame, offset))` is not written: an earlier frame's file holds the same
/// bytes at `offset` (the caller compared them), and the record says so (`from`). Records of images written here have the
/// offset in this file. A frame stores an image only when its bytes changed, so a save stays small.
pub fn write_gimg_with(dir: &Path, i: usize, imgs: &[SavedTexels], refs: &[Option<(u32, u64)>]) -> std::io::Result<GimgMeta> {
    let f = std::fs::OpenOptions::new().write(true).create_new(true).open(dir.join(format!("gimg-{i}.bin")))?;
    let mut w = BufWriter::new(f);
    let mut recs = Vec::with_capacity(imgs.len());
    let mut at = 0u64;
    for (k, t) in imgs.iter().enumerate() {
        let (offset, from) = match refs.get(k).copied().flatten() {
            Some((frame, off)) => (off, Some(frame)),
            None => {
                w.write_all(&t.data)?;
                at += t.data.len() as u64;
                (at - t.data.len() as u64, None)
            }
        };
        recs.push(GimgRec {
            base: t.base,
            vkformat: t.vkformat,
            width: t.width,
            height: t.height,
            layers: t.layers,
            depth: t.depth,
            levels: t.levels,
            offset,
            bytes: t.data.len() as u64,
            fnv: fnv1a64(&t.data),
            from,
        });
    }
    w.flush()?;
    Ok(GimgMeta { bytes: at, recs })
}

/// The shape and bytes that make two saved images the same image: a frame's record of such an image is a reference to the file
/// of the frame that stored it (`GimgRec::from`).
pub type GimgIdentity = (u64, i32, u32, u32, u32, u32, u32, u64);

/// The identity of one saved image (its `fnv` is of `data`).
pub fn gimg_identity(t: &SavedTexels) -> GimgIdentity {
    (t.base, t.vkformat, t.width, t.height, t.layers, t.depth, t.levels, fnv1a64(&t.data))
}

impl GimgRec {
    pub fn identity(&self) -> GimgIdentity {
        (self.base, self.vkformat, self.width, self.height, self.layers, self.depth, self.levels, self.fnv)
    }
}

/// Gives the records of `later` that name frame `from` and have no offset yet (`u64::MAX`: that frame's file was written last)
/// the offset of the record of `origin` (that frame's own metadata) with the same identity. An error names a record `origin`
/// does not hold.
pub fn resolve_refs(later: &mut GimgMeta, origin: &GimgMeta, from: u32) -> Result<(), String> {
    for r in later.recs.iter_mut().filter(|r| r.from == Some(from) && r.offset == u64::MAX) {
        match origin.recs.iter().find(|o| o.from.is_none() && o.identity() == r.identity()) {
            Some(o) => r.offset = o.offset,
            None => return Err(format!("image {:x} ({}x{}) is not in the file of frame {from}", r.base, r.width, r.height)),
        }
    }
    Ok(())
}

/// Reads frame `i`'s images as `meta` describes them: an image with no `from` is in `gimg-<i>.bin`, one with `from=<j>` in
/// `gimg-<j>.bin`, at the record's offset. A cut file, a record outside its file, a byte count that is not a whole number of
/// texels or an `fnv` that does not match is an error, never an empty or short image.
pub fn read_gimg(dir: &Path, i: usize, meta: &GimgMeta) -> Result<Vec<SavedTexels>, String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut files: HashMap<u32, (std::fs::File, u64)> = HashMap::new();
    let mut out = Vec::with_capacity(meta.recs.len());
    for (k, r) in meta.recs.iter().enumerate() {
        let src = r.from.unwrap_or(i as u32);
        let path = dir.join(format!("gimg-{src}.bin"));
        if !files.contains_key(&src) {
            let f = std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let len = f.metadata().map_err(|e| format!("{}: {e}", path.display()))?.len();
            if src as usize == i && len != meta.bytes {
                return Err(format!("{}: {len} bytes, meta.txt says {}", path.display(), meta.bytes));
            }
            files.insert(src, (f, len));
        }
        let (f, len) = files.get_mut(&src).unwrap();
        let end = r.offset.checked_add(r.bytes).filter(|&e| e <= *len).ok_or_else(|| format!("{}: image {k} lies outside the file", path.display()))?;
        let mut data = vec![0u8; (end - r.offset) as usize];
        let t0 = std::time::Instant::now();
        f.seek(SeekFrom::Start(r.offset)).and_then(|_| f.read_exact(&mut data)).map_err(|e| format!("{}: {e}", path.display()))?;
        // The save-load line counts these bytes and this read time (one clock read per image, never per command).
        let ns = t0.elapsed().as_nanos() as u64;
        super::file_host::load::block(r.bytes, ns, ns);
        let t = SavedTexels { base: r.base, vkformat: r.vkformat, width: r.width, height: r.height, layers: r.layers, depth: r.depth, levels: r.levels, data };
        if t.texel_bytes().is_none() {
            return Err(format!("{}: image {k} ({:x}) holds {} bytes, not a whole number of texels of {}x{} x{} layers x{} levels", path.display(), r.base, r.bytes, r.width, r.height, r.layers, r.levels));
        }
        if fnv1a64(&t.data) != r.fnv {
            return Err(format!("{}: image {k} ({:x}) does not match its fnv", path.display(), r.base));
        }
        out.push(t);
    }
    Ok(out)
}

/// Writes `frame-<i>.blocks`.
pub fn write_frame_blocks(dir: &Path, i: usize, blocks: &[(u64, u64)]) -> std::io::Result<()> {
    let mut out = Vec::with_capacity(blocks.len() * FRAME_BLOCK_BYTES);
    for (a, h) in blocks {
        out.extend_from_slice(&a.to_le_bytes());
        out.extend_from_slice(&h.to_le_bytes());
    }
    std::fs::write(dir.join(format!("frame-{i}.blocks")), out)
}

// ---------------------------------------------------------------------------------------------
// Registers at the frame's start (NFSAVE2)
// ---------------------------------------------------------------------------------------------

/// Start of `regs-<i>.bin`.
pub const REGS_MAGIC: &[u8; 8] = b"NFREGS1\0";
/// Decoder limits (a corrupt length must not allocate without bound): dwords per register space, stack depth.
const MAX_SPACE_DWORDS: usize = 1 << 20;
const MAX_STACK: usize = 4096;

/// A SET_PREDICATION still in force, with every field of the packet: `op` (bits 18:16), `cond` (`pred_bool`, bit 8), `hint` (bit 12),
/// `cont` (`continue_bit`, bit 31), the 16-byte-aligned address, and the fourth payload dword this title's command library writes
/// (`count`, present when `has_count`). In `regs-<i>.bin` the `cond` word carries `cond | hint << 1 | cont << 2 | has_count << 3` (a
/// file written before these fields held 0 or 1 there; its `count` is taken as present when nonzero, since it had no flag).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PredSeed {
    pub op: u32,
    pub cond: u32,
    pub hint: u32,
    pub cont: u32,
    pub addr: u64,
    pub count: u32,
    pub has_count: bool,
}

/// One queue's command-processor state: the full register arrays, the fields a frame's packets read that earlier
/// frames set, the context stack and the predicate.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RegSeed {
    pub ctx: Vec<u32>,
    pub sh: Vec<u32>,
    pub uc: Vec<u32>,
    /// Pushed context register files, oldest first.
    pub stack: Vec<Vec<u32>>,
    pub index_base: u64,
    pub index_count: u32,
    pub num_instances: u32,
    pub draw_indirect_base: u64,
    pub dispatch_indirect_base: u64,
    pub pred: Option<PredSeed>,
}

/// `regs-<i>.bin`, little endian: `REGS_MAGIC`, queue count u32, then per queue: queue u32, ctx/sh/uc lengths u32 (dwords),
/// stack depth u32, index_base u64, index_count u32, num_instances u32, draw_indirect_base u64, dispatch_indirect_base
/// u64, pred present u32 (0 or 1), pred op u32, cond u32, addr u64, count u32; then the ctx, sh and uc words, then each
/// stack entry as a length u32 and its words.
pub fn encode_regs(seeds: &[(u32, RegSeed)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(REGS_MAGIC);
    out.extend_from_slice(&(seeds.len() as u32).to_le_bytes());
    for (q, s) in seeds {
        for v in [*q, s.ctx.len() as u32, s.sh.len() as u32, s.uc.len() as u32, s.stack.len() as u32] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&s.index_base.to_le_bytes());
        out.extend_from_slice(&s.index_count.to_le_bytes());
        out.extend_from_slice(&s.num_instances.to_le_bytes());
        out.extend_from_slice(&s.draw_indirect_base.to_le_bytes());
        out.extend_from_slice(&s.dispatch_indirect_base.to_le_bytes());
        let p = s.pred.unwrap_or_default();
        out.extend_from_slice(&(s.pred.is_some() as u32).to_le_bytes());
        out.extend_from_slice(&p.op.to_le_bytes());
        out.extend_from_slice(&(p.cond | p.hint << 1 | p.cont << 2 | (p.has_count as u32) << 3).to_le_bytes());
        out.extend_from_slice(&p.addr.to_le_bytes());
        out.extend_from_slice(&p.count.to_le_bytes());
        for w in s.ctx.iter().chain(&s.sh).chain(&s.uc) {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for e in &s.stack {
            out.extend_from_slice(&(e.len() as u32).to_le_bytes());
            for w in e {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
    }
    out
}

struct Cursor<'a>(&'a [u8]);

impl Cursor<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        if self.0.len() < n {
            return Err("regs file is truncated".into());
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn words(&mut self, n: usize) -> Result<Vec<u32>, String> {
        if n > MAX_SPACE_DWORDS {
            return Err(format!("regs file: {n} dwords in one array is over the limit"));
        }
        Ok(self.take(4 * n)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

pub fn decode_regs(bytes: &[u8]) -> Result<Vec<(u32, RegSeed)>, String> {
    let mut c = Cursor(bytes);
    if c.take(8)? != REGS_MAGIC {
        return Err("regs file: bad magic".into());
    }
    let n = c.u32()? as usize;
    let mut out = Vec::new();
    for _ in 0..n {
        let q = c.u32()?;
        let (nc, ns, nu, depth) = (c.u32()? as usize, c.u32()? as usize, c.u32()? as usize, c.u32()? as usize);
        if depth > MAX_STACK {
            return Err(format!("regs file: context stack depth {depth} is over the limit"));
        }
        let mut s = RegSeed { index_base: c.u64()?, index_count: c.u32()?, num_instances: c.u32()?, draw_indirect_base: c.u64()?, dispatch_indirect_base: c.u64()?, ..Default::default() };
        let (present, op, cond, addr, count) = (c.u32()?, c.u32()?, c.u32()?, c.u64()?, c.u32()?);
        s.pred = match present {
            0 => None,
            1 if cond & !0xF != 0 => return Err(format!("regs file: predicate flags {cond:#x}")),
            1 => Some(PredSeed { op, cond: cond & 1, hint: cond >> 1 & 1, cont: cond >> 2 & 1, addr, count, has_count: cond & 8 != 0 || count != 0 }),
            x => return Err(format!("regs file: predicate flag {x}")),
        };
        s.ctx = c.words(nc)?;
        s.sh = c.words(ns)?;
        s.uc = c.words(nu)?;
        for _ in 0..depth {
            let len = c.u32()? as usize;
            s.stack.push(c.words(len)?);
        }
        out.push((q, s));
    }
    if !c.0.is_empty() {
        return Err("regs file: bytes after the last queue".into());
    }
    Ok(out)
}

/// Writes `regs-<i>.bin`.
pub fn write_regs(dir: &Path, i: usize, seeds: &[(u32, RegSeed)]) -> std::io::Result<()> {
    std::fs::write(dir.join(format!("regs-{i}.bin")), encode_regs(seeds))
}

/// Reads `regs-<i>.bin`.
pub fn read_regs(dir: &Path, i: usize) -> Result<Vec<(u32, RegSeed)>, String> {
    let path = dir.join(format!("regs-{i}.bin"));
    decode_regs(&super::file_host::load::read(&path).map_err(|e| format!("{}: {e}", path.display()))?).map_err(|e| format!("{}: {e}", path.display()))
}

/// What one frame adds to `meta.txt`.
#[derive(Clone, Debug, Default)]
pub struct FrameMeta {
    pub flip: u64,
    /// (width, height, pixel format code, address) of the frame's last flip.
    pub display: Option<(u32, u32, u64, u64)>,
    /// Named holes: (name, address).
    pub holes: Vec<(String, u64)>,
    /// What the frame names that the device holds and `gimg-<i>.bin` has the texels of (not holes): (the kind the reader gives
    /// it, address), kinds as holes are named (`gpu_image_contents`, `target_contents`, `target_depth`, `target_stencil`,
    /// `target_htile`, `target_dcc`). A reader that cannot use the texels names the hole itself.
    pub gpu: Vec<(String, u64)>,
    /// The CPU-written page list written beside the frame (`cpuw-<i>.pages`): (pages listed, takes that failed).
    pub cpuw: Option<(u64, u32)>,
    /// The page versions written beside the frame (`cpuv-<i>.bin`): the count of records. None: no file.
    pub cpuv: Option<u64>,
    /// The image texels written beside the frame (`gimg-<i>.bin`). None: no file.
    pub gimg: Option<GimgMeta>,
    /// Spans `[start, end)` of texture memory that were not mapped when the frame ran and lie inside a partially-resident-texture
    /// aperture the title set (`sceKernelSetPrtAperture`): non-resident pages. A GPU read of one returns zero; the frame's
    /// texture readers read them so. (`nonres.<i>.<k>=<start hex> <end hex>`.)
    pub nonres: Vec<(u64, u64)>,
}

#[derive(Clone, Debug, Default)]
pub struct Meta {
    pub screen: String,
    pub exe: String,
    pub frames: Vec<FrameMeta>,
}

impl Meta {
    pub fn render(&self) -> String {
        let mut s = format!("format={FORMAT}\nscreen={}\nexe={}\nframes={}\n", self.screen, self.exe, self.frames.len());
        for (i, f) in self.frames.iter().enumerate() {
            s.push_str(&format!("frame.{i}.flip={}\n", f.flip));
            if let Some((w, h, fmt, a)) = f.display {
                s.push_str(&format!("frame.{i}.display={w}x{h}:{fmt}:{a:x}\n"));
            }
            if let Some((pages, failed)) = f.cpuw {
                s.push_str(&format!("frame.{i}.cpuw=cpuw-{i}.pages pages={pages} failed_takes={failed}\n"));
            }
            if let Some(n) = f.cpuv {
                s.push_str(&format!("frame.{i}.cpuv=cpuv-{i}.bin versions={n}\n"));
            }
            if let Some(g) = &f.gimg {
                s.push_str(&format!("frame.{i}.gimg=gimg-{i}.bin images={} bytes={}\n", g.recs.len(), g.bytes));
                for (k, r) in g.recs.iter().enumerate() {
                    s.push_str(&format!("gimg.{i}.{k}={}\n", r.text()));
                }
            }
            for (k, (name, a)) in f.holes.iter().enumerate() {
                s.push_str(&format!("hole.{i}.{k}={name} {a:x}\n"));
            }
            for (k, (lo, hi)) in f.nonres.iter().enumerate() {
                s.push_str(&format!("nonres.{i}.{k}={lo:x} {hi:x}\n"));
            }
            // What the device holds at a base and the file has the texels of: not a hole, read back as the frame's marker.
            for (k, (name, a)) in f.gpu.iter().enumerate() {
                s.push_str(&format!("gpu.{i}.{k}={name} {a:x}\n"));
            }
        }
        s
    }

    /// Rewrites `meta.txt` (after each frame, so a save cut short is still readable).
    pub fn write(&self, dir: &Path) -> std::io::Result<()> {
        std::fs::write(dir.join("meta.txt"), self.render())
    }
}

/// A saved run read back (tests, and the check that a save is whole).
pub struct SaveReader {
    dir: PathBuf,
    pub meta: HashMap<String, String>,
    idx: HashMap<(u64, u64), IdxRec>,
}

impl SaveReader {
    pub fn open(dir: &Path) -> Result<SaveReader, String> {
        let text = std::fs::read_to_string(dir.join("meta.txt")).map_err(|e| format!("meta.txt: {e}"))?;
        let meta: HashMap<String, String> = text.lines().filter_map(|l| l.split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect();
        if !matches!(meta.get("format").map(String::as_str), Some(FORMAT | FORMAT_V1)) {
            return Err("not an NFSAVE1 or NFSAVE2 save".into());
        }
        let raw = std::fs::read(dir.join("blocks.idx")).map_err(|e| format!("blocks.idx: {e}"))?;
        if raw.len() % IDX_BYTES != 0 {
            return Err("blocks.idx is truncated".into());
        }
        let idx = raw.chunks_exact(IDX_BYTES).map(IdxRec::decode).map(|r| ((r.addr, r.hash), r)).collect();
        Ok(SaveReader { dir: dir.to_path_buf(), meta, idx })
    }

    pub fn frames(&self) -> usize {
        self.meta.get("frames").and_then(|v| v.parse().ok()).unwrap_or(0)
    }

    /// Frame i's (address, hash) list.
    pub fn frame_blocks(&self, i: usize) -> Result<Vec<(u64, u64)>, String> {
        let raw = std::fs::read(self.dir.join(format!("frame-{i}.blocks"))).map_err(|e| format!("frame-{i}.blocks: {e}"))?;
        if raw.len() % FRAME_BLOCK_BYTES != 0 {
            return Err(format!("frame-{i}.blocks is truncated"));
        }
        Ok(raw.chunks_exact(FRAME_BLOCK_BYTES).map(|c| (u64::from_le_bytes(c[0..8].try_into().unwrap()), u64::from_le_bytes(c[8..16].try_into().unwrap()))).collect())
    }

    /// The raw block at `addr` with `hash`.
    pub fn block(&self, addr: u64, hash: u64) -> Result<Vec<u8>, String> {
        let r = self.idx.get(&(addr, hash)).ok_or_else(|| format!("no block {addr:x} with hash {hash:x}"))?;
        let bin = std::fs::read(self.dir.join("blocks.bin")).map_err(|e| format!("blocks.bin: {e}"))?;
        let z = bin.get(r.offset as usize..(r.offset + r.clen as u64) as usize).ok_or("block outside blocks.bin")?;
        let raw = miniz_oxide::inflate::decompress_to_vec(z).map_err(|e| format!("inflate: {e:?}"))?;
        if raw.len() != r.len as usize || block_hash(&raw) != hash {
            return Err(format!("block {addr:x} does not match its record"));
        }
        Ok(raw)
    }

    pub fn records(&self) -> usize {
        self.idx.len()
    }

    /// Frame i's CPU-written pages (sorted): None for a save with no `cpuw` line for the frame.
    pub fn cpuw_pages(&self, i: usize) -> Result<Option<Vec<u64>>, String> {
        match self.meta.get(&format!("frame.{i}.cpuw")) {
            None => Ok(None),
            Some(_) => read_cpuw_pages(&self.dir, i).map(Some),
        }
    }

    /// Frame i's page versions (`cpuv-<i>.bin`): None for a save with no `cpuv` line for the frame.
    pub fn cpu_versions(&self, i: usize) -> Result<Option<Vec<CpuVer>>, String> {
        match self.meta.get(&format!("frame.{i}.cpuv")) {
            None => Ok(None),
            Some(_) => read_cpuv(&self.dir, i).map(Some),
        }
    }

    /// Frame i's GPU image texels (`gimg-<i>.bin`): None for a save with no `gimg` line for the frame.
    pub fn gpu_images(&self, i: usize) -> Result<Option<Vec<SavedTexels>>, String> {
        match parse_gimg(i, &|k| self.meta.get(k).map(String::as_str))? {
            None => Ok(None),
            Some(m) => read_gimg(&self.dir, i, &m).map(Some),
        }
    }

    /// Frame i's registers: None for an NFSAVE1 save.
    pub fn regs(&self, i: usize) -> Result<Option<Vec<(u32, RegSeed)>>, String> {
        if self.meta.get("format").map(String::as_str) == Some(FORMAT_V1) {
            return Ok(None);
        }
        read_regs(&self.dir, i).map(Some)
    }

    /// Distinct stored offsets (blocks stored once however many records share them).
    pub fn distinct_offsets(&self) -> usize {
        self.idx.values().map(|r| r.offset).collect::<HashSet<_>>().len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("nfsave-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn block(seed: u8, len: usize) -> Vec<u8> {
        (0..len).map(|i| (i as u8).wrapping_mul(7).wrapping_add(seed)).collect()
    }

    #[test]
    fn block_store_round_trip() {
        let dir = scratch("rt");
        let mut s = BlockStore::create(&dir).unwrap();
        let a = block(1, BLOCK as usize);
        let b = block(2, 4096); // a short block at the end of a mapping
        let ha = s.add(0x10_0000, &a).unwrap();
        let hb = s.add(0x20_0000, &b).unwrap();
        s.flush().unwrap();
        write_frame_blocks(&dir, 0, &[(0x10_0000, ha), (0x20_0000, hb)]).unwrap();
        Meta { screen: "title".into(), exe: "dsport.exe".into(), frames: vec![FrameMeta { flip: 7, display: Some((1920, 1080, 0, 0x4_1000_0000)), holes: vec![("target_contents".into(), 0x4_1000_0000)], gpu: vec![], cpuw: None, cpuv: None, nonres: vec![], gimg: None }] }.write(&dir).unwrap();
        let r = SaveReader::open(&dir).unwrap();
        assert_eq!(r.frames(), 1);
        assert_eq!(r.meta["screen"], "title");
        assert_eq!(r.meta["frame.0.flip"], "7");
        assert_eq!(r.meta["frame.0.display"], "1920x1080:0:410000000");
        assert_eq!(r.meta["hole.0.0"], "target_contents 410000000");
        // A frame with no page list says nothing about one: the meta text has no cpuw line and no list is read.
        assert!(!std::fs::read_to_string(dir.join("meta.txt")).unwrap().contains("cpuw"));
        assert_eq!(r.cpuw_pages(0).unwrap(), None);
        // The same for the page versions: no `cpuv` line reads as None, and the text names nothing.
        assert!(!std::fs::read_to_string(dir.join("meta.txt")).unwrap().contains("cpuv"));
        assert_eq!(r.cpu_versions(0).unwrap(), None);
        let list = r.frame_blocks(0).unwrap();
        assert_eq!(list, vec![(0x10_0000, ha), (0x20_0000, hb)]);
        assert_eq!(r.block(0x10_0000, ha).unwrap(), a);
        assert_eq!(r.block(0x20_0000, hb).unwrap(), b);
        // The 32-byte records round trip.
        let rec = IdxRec { addr: 5, len: 6, clen: 7, offset: 8, hash: 9 };
        assert_eq!(IdxRec::decode(&rec.encode()), rec);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_cpu_written_page_list_round_trips() {
        let dir = scratch("cpuw");
        std::fs::create_dir_all(&dir).unwrap();
        let pages = vec![0x4_0000_1000u64, 0x4_0000_2000, 0x4_0003_0000];
        write_cpuw_pages(&dir, 1, &pages).unwrap();
        assert_eq!(read_cpuw_pages(&dir, 1).unwrap(), pages);
        write_cpuw_pages(&dir, 2, &[]).unwrap();
        assert_eq!(read_cpuw_pages(&dir, 2).unwrap(), Vec::<u64>::new());
        // A cut file is refused, never read short.
        let mut raw = std::fs::read(dir.join("cpuw-1.pages")).unwrap();
        raw.pop();
        std::fs::write(dir.join("cpuw-1.pages"), raw).unwrap();
        assert!(read_cpuw_pages(&dir, 1).is_err());
        // The meta line names the file, its count and the failed takes.
        let f = |c| FrameMeta { flip: 1, display: None, holes: vec![], gpu: vec![], cpuw: c, cpuv: None, nonres: vec![], gimg: None };
        let text = Meta { screen: "s".into(), exe: "e".into(), frames: vec![f(Some((3, 0))), f(None)] }.render();
        assert!(text.contains("frame.0.cpuw=cpuw-0.pages pages=3 failed_takes=0\n"), "{text}");
        assert!(!text.contains("frame.1.cpuw"), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_page_versions_round_trip() {
        let dir = scratch("cpuv");
        std::fs::create_dir_all(&dir).unwrap();
        let page = |seed: u8| -> Vec<u8> { block(seed, CPUV_PAGE) };
        let vers = vec![
            CpuVer { page: 0x4_0000_1000, first_sub: 0, last_sub: 0, bytes: page(1) },
            CpuVer { page: 0x4_0000_1000, first_sub: 1, last_sub: u32::MAX, bytes: page(2) },
            CpuVer { page: 0x4_0000_5000, first_sub: 3, last_sub: 4, bytes: page(3) },
        ];
        write_cpuv(&dir, 2, &vers).unwrap();
        assert_eq!(read_cpuv(&dir, 2).unwrap(), vers);
        write_cpuv(&dir, 3, &[]).unwrap();
        assert_eq!(read_cpuv(&dir, 3).unwrap(), Vec::<CpuVer>::new());
        // The meta line names the file and its count; a frame with none says nothing.
        let f = |c| FrameMeta { flip: 1, display: None, holes: vec![], gpu: vec![], cpuw: None, cpuv: c, nonres: vec![], gimg: None };
        let text = Meta { screen: "s".into(), exe: "e".into(), frames: vec![f(Some(3)), f(None)] }.render();
        assert!(text.contains("frame.0.cpuv=cpuv-0.bin versions=3
"), "{text}");
        assert!(!text.contains("frame.1.cpuv"), "{text}");
        // The reader follows the line.
        std::fs::write(dir.join("meta.txt"), "format=NFSAVE2
screen=s
exe=e
frames=1
frame.0.flip=1
").unwrap();
        std::fs::write(dir.join("blocks.idx"), []).unwrap();
        assert_eq!(SaveReader::open(&dir).unwrap().cpu_versions(0).unwrap(), None);
        std::fs::write(dir.join("meta.txt"), "format=NFSAVE2
screen=s
exe=e
frames=3
frame.0.flip=1
frame.1.flip=1
frame.2.flip=1
frame.2.cpuv=cpuv-2.bin versions=3
").unwrap();
        assert_eq!(SaveReader::open(&dir).unwrap().cpu_versions(2).unwrap(), Some(vers.clone()));
        // A cut file, an unsorted one and an empty range are refused, never read as something else.
        let z = encode_cpuv(&vers);
        assert!(decode_cpuv(&z[..z.len() - 3]).is_err());
        let unsorted = vec![vers[1].clone(), vers[0].clone()];
        assert!(decode_cpuv(&encode_cpuv(&unsorted)).is_err());
        let empty_range = vec![CpuVer { first_sub: 5, last_sub: 4, ..vers[0].clone() }];
        assert!(decode_cpuv(&encode_cpuv(&empty_range)).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Two images: 4x4 RGBA8 (VkFormat 37), 2 levels x 2 layers; and 5x3 R16 (VkFormat 70), 3 levels x 1 layer.
    fn gimg_images() -> Vec<SavedTexels> {
        let a = SavedTexels { base: 0x4_0010_0000, vkformat: 37, width: 4, height: 4, layers: 2, depth: 1, levels: 2, data: (0..(16 * 2 + 4 * 2) * 4).map(|i| (i * 3 + 1) as u8).collect() };
        let b = SavedTexels { base: 0x4_0020_0000, vkformat: 70, width: 5, height: 3, layers: 1, depth: 1, levels: 3, data: (0..(15 + 2 + 1) * 2).map(|i| (i * 7 + 5) as u8).collect() };
        vec![a, b]
    }

    /// A 3D image: one layer, one level, `depth` slices z-major. Its line names `depth=`; a line without it reads as 1.
    #[test]
    fn a_3d_image_round_trips_with_its_depth_and_a_2d_line_is_unchanged() {
        let dir = scratch("gimg3d");
        std::fs::create_dir_all(&dir).unwrap();
        let v = SavedTexels { base: 0x10_f84e_0000, vkformat: 109, width: 4, height: 3, layers: 1, depth: 5, levels: 1, data: (0..4 * 3 * 5 * 8).map(|i| (i * 5 + 2) as u8).collect() };
        assert_eq!((v.texel_bytes(), v.region(0, 0), v.region(0, 1)), (Some(8), Some((0, 4, 3)), None));
        let mut imgs = gimg_images();
        imgs.push(v.clone());
        let m = write_gimg(&dir, 0, &imgs).unwrap();
        assert_eq!(read_gimg(&dir, 0, &m).unwrap(), imgs);
        let f = FrameMeta { flip: 1, display: None, holes: vec![], gpu: vec![], cpuw: None, cpuv: None, nonres: vec![], gimg: Some(m.clone()) };
        let text = Meta { screen: "s".into(), exe: "e".into(), frames: vec![f] }.render();
        assert!(text.contains("layers=1 depth=5 levels=1"), "{text}");
        assert!(!text.lines().filter(|l| l.starts_with("gimg.0.0=") || l.starts_with("gimg.0.1=")).any(|l| l.contains("depth=")), "a 2D line has no depth: {text}");
        let kv: HashMap<String, String> = text.lines().filter_map(|l| l.split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect();
        assert_eq!(parse_gimg(0, &|k| kv.get(k).map(String::as_str)).unwrap(), Some(m));
        // A byte count that is not whole slices of texels is refused.
        let mut cut = v;
        cut.data.pop();
        assert_eq!(cut.texel_bytes(), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A frame stores an image only when its bytes changed: the same bytes in a later frame are a reference (`from`) to the file
    /// that holds them, read back as the image; a reference to the first frame's file takes its offset once that file is written.
    #[test]
    fn an_unchanged_image_is_a_reference_to_the_file_that_holds_it() {
        let dir = scratch("gimgref");
        std::fs::create_dir_all(&dir).unwrap();
        let imgs = gimg_images();
        // Frame 1 stores image 0 and refers to the first frame's file for image 1 (not written yet: no offset).
        let mut changed = imgs.clone();
        changed[0].data[0] ^= 0xFF;
        let m1 = write_gimg_with(&dir, 1, &changed, &[None, Some((0, u64::MAX))]).unwrap();
        assert_eq!((m1.bytes, m1.recs[0].from, m1.recs[1].from), (changed[0].data.len() as u64, None, Some(0)));
        // Frame 2 refers to frame 1's image 0 and to frame 0's image 1.
        let m2 = write_gimg_with(&dir, 2, &changed[..1], &[Some((1, m1.recs[0].offset))]).unwrap();
        assert_eq!(m2.bytes, 0);
        assert_eq!(read_gimg(&dir, 2, &m2).unwrap(), vec![changed[0].clone()]);
        // The first frame's file, written last, gives the offsets.
        let m0 = write_gimg(&dir, 0, &imgs).unwrap();
        let mut m1 = m1;
        resolve_refs(&mut m1, &m0, 0).unwrap();
        assert_eq!(m1.recs[1].offset, m0.recs[1].offset);
        assert_eq!(read_gimg(&dir, 1, &m1).unwrap(), changed);
        // The text carries `from=`, and a line without it reads as before.
        let f = |g| FrameMeta { flip: 1, display: None, holes: vec![], gpu: vec![], cpuw: None, cpuv: None, nonres: vec![(0x1000, 0x3000)], gimg: g };
        let text = Meta { screen: "s".into(), exe: "e".into(), frames: vec![f(Some(m0.clone())), f(Some(m1.clone()))] }.render();
        assert!(text.contains("fnv=") && text.lines().filter(|l| l.starts_with("gimg.1.") && l.contains(" from=0")).count() == 1, "{text}");
        assert!(text.contains("nonres.1.0=1000 3000\n"), "{text}");
        let kv: HashMap<String, String> = text.lines().filter_map(|l| l.split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect();
        assert_eq!(parse_gimg(1, &|k| kv.get(k).map(String::as_str)).unwrap(), Some(m1));
        // A reference whose image the first frame's file does not hold is an error.
        let mut other = write_gimg_with(&dir, 3, &imgs[..1], &[Some((0, u64::MAX))]).unwrap();
        other.recs[0].fnv ^= 1;
        assert!(resolve_refs(&mut other, &m0, 0).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A volume of several levels halves its slice count with each level (Vulkan spec, "Image Miplevel Sizing"): the levels'
    /// regions follow each other with their own depth.
    #[test]
    fn a_3d_image_of_several_levels_halves_its_slices_each_level() {
        let tb = 4u64;
        let texels = (4 * 4 * 8 + 2 * 2 * 4 + 1 * 1 * 2 + 1 * 1 * 1) as u64;
        let v = SavedTexels { base: 0x1000, vkformat: 37, width: 4, height: 4, layers: 1, depth: 8, levels: 4, data: vec![0; (texels * tb) as usize] };
        assert_eq!(v.texel_bytes(), Some(4));
        assert_eq!((v.region(0, 0), v.region(1, 0), v.region(2, 0), v.region(3, 0)), (Some((0, 4, 4)), Some((512, 2, 2)), Some((576, 1, 1)), Some((584, 1, 1))));
        assert_eq!(level_extent3(4, 4, 2, 8), (1, 1, 2));
        assert_eq!(level_extent3(4, 4, 5, 8), (1, 1, 1));
        assert_eq!(level_extent3(4, 4, 3, 1), (1, 1, 1));
    }

    #[test]
    fn the_gpu_image_texels_round_trip_and_a_cut_file_is_refused() {
        let dir = scratch("gimg");
        std::fs::create_dir_all(&dir).unwrap();
        let imgs = gimg_images();
        // The layout: level-major then layer, rows tightly packed, a level's size is max(1, w >> l) x max(1, h >> l).
        let a = &imgs[0];
        assert_eq!(a.texel_bytes(), Some(4));
        assert_eq!(a.region(0, 0), Some((0, 4, 4)));
        assert_eq!(a.region(0, 1), Some((64, 4, 4)));
        assert_eq!(a.region(1, 0), Some((128, 2, 2)));
        assert_eq!(a.region(1, 1), Some((144, 2, 2)));
        assert_eq!((a.region(2, 0), a.region(0, 2)), (None, None));
        let b = &imgs[1];
        assert_eq!((b.texel_bytes(), b.region(1, 0), b.region(2, 0)), (Some(2), Some((30, 2, 1)), Some((34, 1, 1))), "the 5x3 chain is 5x3, 2x1, 1x1");
        let m = write_gimg(&dir, 0, &imgs).unwrap();
        assert_eq!((m.recs.len(), m.bytes, m.recs[1].offset), (2, 160 + 36, 160));
        assert_eq!(std::fs::metadata(dir.join("gimg-0.bin")).unwrap().len(), 196);
        // Never overwrites a save's file.
        assert!(write_gimg(&dir, 0, &imgs).is_err());
        assert_eq!(read_gimg(&dir, 0, &m).unwrap(), imgs);
        // The meta text names the file, the count and the total, and one line per image; the reader follows it.
        let f = |g| FrameMeta { flip: 1, display: None, holes: vec![], gpu: vec![], cpuw: None, cpuv: None, nonres: vec![], gimg: g };
        let text = Meta { screen: "s".into(), exe: "e".into(), frames: vec![f(Some(m.clone())), f(None)] }.render();
        assert!(text.contains("frame.0.gimg=gimg-0.bin images=2 bytes=196\n"), "{text}");
        assert!(text.contains("gimg.0.1=base=400200000 vkformat=70 width=5 height=3 layers=1 levels=3 offset=160 bytes=36 fnv="), "{text}");
        assert!(!text.contains("frame.1.gimg"), "{text}");
        std::fs::write(dir.join("meta.txt"), &text).unwrap();
        std::fs::write(dir.join("blocks.idx"), []).unwrap();
        let r = SaveReader::open(&dir).unwrap();
        assert_eq!(r.gpu_images(0).unwrap(), Some(imgs.clone()));
        assert_eq!(r.gpu_images(1).unwrap(), None, "a frame with no gimg line has none");
        // A save with no gimg line at all (every earlier save) has none.
        std::fs::write(dir.join("meta.txt"), Meta { screen: "s".into(), exe: "e".into(), frames: vec![f(None)] }.render()).unwrap();
        assert_eq!(SaveReader::open(&dir).unwrap().gpu_images(0).unwrap(), None);
        // A cut file, a changed byte and a record outside the file are errors, never an empty or short image.
        let path = dir.join("gimg-0.bin");
        let whole = std::fs::read(&path).unwrap();
        std::fs::write(&path, &whole[..whole.len() - 1]).unwrap();
        assert!(read_gimg(&dir, 0, &m).unwrap_err().contains("meta.txt says"));
        let mut flipped = whole.clone();
        flipped[5] ^= 1;
        std::fs::write(&path, &flipped).unwrap();
        assert!(read_gimg(&dir, 0, &m).unwrap_err().contains("fnv"));
        std::fs::write(&path, &whole).unwrap();
        let mut far = m.clone();
        far.recs[1].offset = 190;
        assert!(read_gimg(&dir, 0, &far).unwrap_err().contains("outside"));
        let mut odd = m.clone();
        odd.recs[0].bytes = 159;
        odd.recs[1].offset = 159;
        odd.bytes = 195;
        assert!(read_gimg(&dir, 0, &odd).is_err());
        std::fs::remove_file(&path).unwrap();
        assert!(read_gimg(&dir, 0, &m).is_err());
        // Lines that do not agree are refused: a missing image line, an extra one, a total that does not add up.
        let kv = |s: &str| -> HashMap<String, String> { s.lines().filter_map(|l| l.split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect() };
        let ok = kv(&text);
        let parse = |h: &HashMap<String, String>| parse_gimg(0, &|k| h.get(k).map(String::as_str));
        assert_eq!(parse(&ok).unwrap(), Some(m.clone()));
        let mut h = ok.clone();
        h.remove("gimg.0.1");
        assert!(parse(&h).is_err());
        let mut h = ok.clone();
        h.insert("gimg.0.2".into(), ok["gimg.0.1"].clone());
        assert!(parse(&h).is_err());
        let mut h = ok.clone();
        h.insert("frame.0.gimg".into(), "gimg-0.bin images=2 bytes=197".into());
        assert!(parse(&h).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn regs_round_trip_and_refusals() {
        let seed = |k: u32| RegSeed {
            ctx: (0..0x2000u32).map(|i| i ^ k).collect(),
            sh: (0..0x400u32).map(|i| i + k).collect(),
            uc: (0..0x4000u32).map(|i| i.wrapping_mul(3) + k).collect(),
            stack: vec![vec![k; 0x2000], vec![k + 1; 0x2000]],
            index_base: 0x4_0030_0000 + k as u64,
            index_count: 77,
            num_instances: 3,
            draw_indirect_base: 0x4_0040_0000,
            dispatch_indirect_base: 0x4_0050_0000,
            pred: (k == 1).then_some(PredSeed { op: 2, cond: 1, hint: 1, cont: 1, addr: 0x4_0060_0000, count: 4, has_count: true }),
        };
        let seeds = vec![(crate::gpu::GFX, seed(0)), (0x50, seed(1))];
        let bytes = encode_regs(&seeds);
        assert_eq!(&bytes[..8], REGS_MAGIC);
        assert_eq!(decode_regs(&bytes).unwrap(), seeds);
        assert_eq!(decode_regs(&encode_regs(&[])).unwrap(), vec![]);
        // A cut file, a wrong magic, a wild length and trailing bytes are refused, never read as zeros.
        assert!(decode_regs(&bytes[..bytes.len() - 1]).is_err());
        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert!(decode_regs(&bad).is_err());
        let mut wild = bytes.clone();
        wild[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode_regs(&wild).is_err());
        let mut tail = bytes.clone();
        tail.push(0);
        assert!(decode_regs(&tail).is_err());
        // Through the files: NFSAVE2 reads them back, NFSAVE1 has none.
        let dir = scratch("regs");
        std::fs::create_dir_all(&dir).unwrap();
        write_regs(&dir, 3, &seeds).unwrap();
        assert_eq!(read_regs(&dir, 3).unwrap(), seeds);
        assert!(read_regs(&dir, 4).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn identical_blocks_are_stored_once() {
        let dir = scratch("dedupe");
        let mut s = BlockStore::create(&dir).unwrap();
        let a = block(3, BLOCK as usize);
        let h1 = s.add(0x10_0000, &a).unwrap();
        let size_after_first = s.bytes();
        // The same block again (a later frame): nothing is added.
        let h2 = s.add(0x10_0000, &a).unwrap();
        // The same content at another address: an index record, no new bytes.
        let h3 = s.add(0x30_0000, &a).unwrap();
        assert_eq!(h2, h1);
        assert_eq!(h3, h1);
        assert_eq!(s.bytes(), size_after_first);
        assert_eq!((s.records(), s.stored, s.offered), (2, 1, 3));
        s.flush().unwrap();
        let r = SaveReader::open_for_test(&dir);
        assert_eq!(r.records(), 2);
        assert_eq!(r.distinct_offsets(), 1);
        // A changed block at the same address is a new record and new bytes.
        let mut c = a.clone();
        c[100] ^= 0xFF;
        let h4 = s.add(0x10_0000, &c).unwrap();
        assert_ne!(h4, h1);
        assert!(s.bytes() > size_after_first);
        // Never overwrites a save.
        assert!(BlockStore::create(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    impl SaveReader {
        /// A reader of a directory with no meta.txt (store tests).
        fn open_for_test(dir: &Path) -> SaveReader {
            let raw = std::fs::read(dir.join("blocks.idx")).unwrap();
            let idx = raw.chunks_exact(IDX_BYTES).map(IdxRec::decode).map(|r| ((r.addr, r.hash), r)).collect();
            SaveReader { dir: dir.to_path_buf(), meta: HashMap::new(), idx }
        }
    }
}
