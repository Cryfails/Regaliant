//! The saved-frame format NFSAVE4 (the map event and plane registration extension; earlier versions still load): a directory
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
//! - NFSAVE3 (the image record rule): every image the game can write is a record in its own `VkFormat` with every level and layer
//!   (`vkCmdCopyImageToBuffer` packing). A block-compressed record (BC1 to BC7, `VkFormat` 131 to 146) holds each level as
//!   `ceil(w/4) x ceil(h/4)` blocks (Vulkan spec, "Buffer and Image Addressing"); its line carries `src=<own|chain|tail>,...`, one
//!   word a level: where the writer took the level's blocks from (the image's own bytes, the GPU-written view of the whole chain,
//!   the GPU-written view of the mip-tail block). `meta.txt` also carries `metab.<i>.<k>=<meta hex> <surface hex> dcc|htile`
//!   (the metadata address a target binds and the surface it belongs to), `note.<i>.<k>=<name> <address hex> <text>` (why a
//!   named hole is named, e.g. the levels a record lacks), `nonres` spans merged (union, sorted, disjoint) and, beside the frame,
//!   `cpur-<i>.bin` (`frame.<i>.cpur=cpur-<i>.bin releases=<n> versions=<m>`): the CPU page versions a read after a wait release
//!   sees (`encode_cpur`).
//! - Kernel map table (optional, no new format label: files named by meta lines, as `cpuw`/`cpuv` are; a save without the lines reads
//!   as before). `maps-<i>.bin`: the raw deflate (`miniz_oxide`) of the kernel's mapping table at the frame's hold (`mem::map_snapshot`),
//!   records of 40 bytes {start u64, size u64, phys u64, prot u32, mtype i32, kind u8, flags u8, 6 zero bytes} sorted by start and
//!   disjoint; `kind` and `prot` are the values the title's map calls gave the kernel (kind 0 Reserved, 1 Direct, 2 Flexible,
//!   3 Module, 4 Internal; prot bits 0x1 CPU read, 0x2 CPU write, 0x4 CPU exec, 0x10 GPU read, 0x20 GPU write, the word whole);
//!   `flags` bit 0 file map, bit 1 the host's own reservation, bit 2 `prot` has other bits. `cls-<i>.bin`: one byte per record of
//!   `frame-<i>.blocks`, same order: bits 0..=4 CPU read, CPU write, CPU exec, GPU read, GPU write, bits 5..=7 the kind; `0xFE`: no
//!   mapping under the block at the hold; `0xFF`: the block spans mapped and unmapped bytes or records of different class (the
//!   table is the exact answer). `meta.txt`: `frame.<i>.maps=maps-<i>.bin records=<n> gen=<g0>..<g1> changes_known=<0|1>
//!   cls=cls-<i>.bin` (`g0` the table's generation at the hold, `g1` at the frame's end, `changes_known` 0 when the kernel's change
//!   log no longer reached back to `g0`), `prt.<i>.<k>=<index 0..=2> <base hex> <size hex>` (the partially-resident-texture
//!   apertures the title set, `sceKernelSetPrtAperture`; set ones only) and `mapchg.<i>.<k>=<generation> <start hex> <end hex>` (the
//!   mapping changes between the hold and the frame's end: data, not holes).
//! - Hold pages and GPU write ranges (optional, no new format label; a save without the lines reads as before and the accessors return
//!   None). `cpuh-<i>.pages`: the 4 KiB pages the CPU's write marks held at the hold that starts frame i, as the tool's reset take
//!   there found them: the pages the CPU wrote (or another caller's take reset) between the tool's last take, after frame i-1 was
//!   written (for frame 0: the whole lead frame), and the hold. Sorted, strictly increasing, little-endian u64 page addresses, as
//!   `cpuw-<i>.pages`; `cpuw-<i>.pages` lists the pages written from the hold on, so a page in neither list was not written by the
//!   CPU between the previous take and the frame's end. Written only when the list is complete (no failed query, no earlier
//!   attempt at the hold). `meta.txt`: `frame.<i>.cpuh=cpuh-<i>.pages pages=<count>`.
//!   `gpuw-<i>.ranges`: the guest byte ranges the frame's own GPU work declared it writes (the ranges the engine books as GPU writes
//!   between the hold and the frame's end: a batch's declared writes and the write-backs of video-memory homes), little-endian records
//!   {start u64, end u64} (half-open), sorted, disjoint and not touching (merged). `meta.txt`:
//!   `frame.<i>.gpuw=gpuw-<i>.ranges ranges=<count> bytes=<sum of end - start>`.
//! - `regs-<i>.bin` (NFSAVE2): each queue's register state at the frame's start (`RegSeed`, `encode_regs`).
//! - `picture-<i>.png`: the old core's presented picture of frame i.
//!
//! Replay rule: a read of guest memory not covered by `frame-<i>.blocks` is a hole named `unsaved_read`
//! with its address, never zero-filled silently; writes go to a per-run overlay dropped at the next run.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

pub const FORMAT: &str = "NFSAVE4";
pub const FORMAT_V3: &str = "NFSAVE3";
/// The format before the image record rule (`gimg` records of block-compressed images, `metab` lines, `cpur-<i>.bin`): still read,
/// with its own loader rules (the uint-view route of `saved_block_fits`, the `gpu_image_contents` name a record's base gets).
pub const FORMAT_V2: &str = "NFSAVE2";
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
// CPU page versions seen after a wait release (`cpur-<i>.bin`, NFSAVE3)
// ---------------------------------------------------------------------------------------------

/// A wait of the frame's queues that released while the frame was recorded (`save::WaitRel`): the take made at its release
/// (`interval`, `seq`) bounds what the CPU had written then.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpurRel {
    pub queue: u32,
    pub nth: u32,
    pub interval: u32,
    pub seq: u32,
    pub at: u64,
    pub label: u64,
    pub reference: u64,
}

/// What a read of submission `sub` after the wait release `rel` (a 1-based index into `CpurFile::rels`) sees of a page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpurVer {
    pub page: u64,
    pub sub: u32,
    pub rel: u32,
    /// Exactly `CPUV_PAGE` bytes.
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CpurFile {
    pub rels: Vec<CpurRel>,
    pub vers: Vec<CpurVer>,
}

const CPUR_MAGIC: &[u8; 8] = b"NFCPUR1\0";
const CPUR_REL: usize = 40;
const CPUR_REC: usize = 16 + CPUV_PAGE;

/// Encodes `cpur-<i>.bin`: the raw deflate of the magic, the counts (u32 releases, u32 versions), the releases (queue, nth,
/// interval, seq u32; at, label, reference u64) and the versions (page u64, sub u32, rel u32, the page's bytes) sorted by
/// (page, sub, rel).
pub fn encode_cpur(f: &CpurFile) -> Vec<u8> {
    let mut raw = Vec::with_capacity(16 + f.rels.len() * CPUR_REL + f.vers.len() * CPUR_REC);
    raw.extend_from_slice(CPUR_MAGIC);
    raw.extend_from_slice(&(f.rels.len() as u32).to_le_bytes());
    raw.extend_from_slice(&(f.vers.len() as u32).to_le_bytes());
    for r in &f.rels {
        for v in [r.queue, r.nth, r.interval, r.seq] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        for v in [r.at, r.label, r.reference] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    for v in &f.vers {
        raw.extend_from_slice(&v.page.to_le_bytes());
        raw.extend_from_slice(&v.sub.to_le_bytes());
        raw.extend_from_slice(&v.rel.to_le_bytes());
        raw.extend_from_slice(&v.bytes);
    }
    miniz_oxide::deflate::compress_to_vec(&raw, 3)
}

/// Decodes `cpur-<i>.bin`. A cut file, a wrong magic or count, bytes after the last record, records out of order, a release
/// index the file has no entry for and a page that is not `CPUV_PAGE` bytes are refused, never read as something else.
pub fn decode_cpur(z: &[u8]) -> Result<CpurFile, String> {
    let raw = miniz_oxide::inflate::decompress_to_vec(z).map_err(|e| format!("inflate: {e:?}"))?;
    if raw.len() < 16 || &raw[..8] != CPUR_MAGIC {
        return Err("cpur file: bad magic".into());
    }
    let (nr, nv) = (u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize, u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize);
    if nr.checked_mul(CPUR_REL).zip(nv.checked_mul(CPUR_REC)).and_then(|(a, b)| a.checked_add(b)).and_then(|n| n.checked_add(16)) != Some(raw.len()) {
        return Err("cpur file: the length does not match its counts".into());
    }
    let u32at = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
    let u64at = |o: usize| u64::from_le_bytes(raw[o..o + 8].try_into().unwrap());
    let rels: Vec<CpurRel> = (0..nr)
        .map(|k| {
            let o = 16 + k * CPUR_REL;
            CpurRel { queue: u32at(o), nth: u32at(o + 4), interval: u32at(o + 8), seq: u32at(o + 12), at: u64at(o + 16), label: u64at(o + 24), reference: u64at(o + 32) }
        })
        .collect();
    let mut vers: Vec<CpurVer> = Vec::with_capacity(nv);
    for k in 0..nv {
        let o = 16 + nr * CPUR_REL + k * CPUR_REC;
        let v = CpurVer { page: u64at(o), sub: u32at(o + 8), rel: u32at(o + 12), bytes: raw[o + 16..o + CPUR_REC].to_vec() };
        if v.rel == 0 || v.rel as usize > nr {
            return Err(format!("cpur file: page {:x} names release {} of {nr}", v.page, v.rel));
        }
        if vers.last().is_some_and(|p| (p.page, p.sub, p.rel) >= (v.page, v.sub, v.rel)) {
            return Err("cpur file: records are not sorted by (page, submission, release)".into());
        }
        vers.push(v);
    }
    Ok(CpurFile { rels, vers })
}

/// Writes `cpur-<i>.bin`.
pub fn write_cpur(dir: &Path, i: usize, f: &CpurFile) -> std::io::Result<()> {
    std::fs::write(dir.join(format!("cpur-{i}.bin")), encode_cpur(f))
}

/// Reads `cpur-<i>.bin`.
pub fn read_cpur(dir: &Path, i: usize) -> Result<CpurFile, String> {
    let path = dir.join(format!("cpur-{i}.bin"));
    decode_cpur(&super::file_host::load::read(&path).map_err(|e| format!("{}: {e}", path.display()))?).map_err(|e| format!("{}: {e}", path.display()))
}

/// The union of spans `[lo, hi)`: sorted, disjoint, touching spans joined (the same set of addresses). The save merges a frame's
/// non-resident spans so a replay loads one line for each run of pages, not one for each page the walk saw.
pub fn merge_spans(mut v: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    v.retain(|s| s.0 < s.1);
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for s in v {
        match out.last_mut() {
            Some(l) if s.0 <= l.1 => l.1 = l.1.max(s.1),
            _ => out.push(s),
        }
    }
    out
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

/// The block of a block-compressed `VkFormat` (BC1 to BC7, raw values 131 to 146): (block width, block height, bytes a block).
///
/// Vulkan spec, "Buffer and Image Addressing": for a block-compressed format a texel block is the addressable unit,
/// `rowLength` and `imageHeight` count texels in whole blocks and a buffer holds `ceil(width / blockWidth)` blocks a row; the
/// "Compatible Formats" table gives BC1 (RGB and RGBA) and BC4 as 64 bits a block and BC2, BC3, BC5, BC6H and BC7 as 128 bits.
/// The values: BC1_RGB 131/132, BC1_RGBA 133/134, BC2 135/136, BC3 137/138, BC4 139/140, BC5 141/142, BC6H 143/144, BC7 145/146.
pub fn block_of(vkformat: i32) -> Option<(u32, u32, u32)> {
    let c = super::images::format_table::color(ash::vk::Format::from_raw(vkformat))?;
    c.compressed().then_some((c.block.width, c.block.height, c.block.bytes))
}

/// A level's size in addressable units (texels, or blocks for a block-compressed format of block `bw` x `bh`), and the slice
/// count of a 3D image of `depth` slices (`level_extent3`).
pub fn level_units(width: u32, height: u32, level: u32, depth: u32, bw: u32, bh: u32) -> (u32, u32, u32) {
    let (w, h, d) = level_extent3(width, height, level, depth);
    (w.div_ceil(bw.max(1)), h.div_ceil(bh.max(1)), d)
}

/// Where a block-compressed level's blocks came from (`GimgRec::srcs`, two bits a level in the writer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LevelSrc {
    /// The image's own bytes at the hold (the guest upload and every block copy already applied).
    Own = 0,
    /// A block copy pending at the hold from the GPU-written view of the whole chain.
    Chain = 1,
    /// Blocks of the GPU-written view of the mip-tail block, newer than the image's last upload.
    Tail = 2,
}

/// The `src=` words of the levels in `bits` (two bits a level, `LevelSrc`).
pub fn srcs_text(bits: u64, levels: u32) -> String {
    (0..levels.min(32))
        .map(|l| match (bits >> (2 * l)) & 3 {
            0 => "own",
            1 => "chain",
            _ => "tail",
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// The levels of `text` (`own,chain,tail,...`) as bits; a word that is none of the three, or a count that is not `levels`, is an error.
pub fn parse_srcs(text: &str, levels: u32) -> Result<u64, String> {
    let words: Vec<&str> = text.split(',').collect();
    if words.len() as u32 != levels || levels > 32 {
        return Err(format!("src={text:?} does not name {levels} levels"));
    }
    let mut bits = 0u64;
    for (l, w) in words.iter().enumerate() {
        bits |= match *w {
            "own" => 0,
            "chain" => 1,
            "tail" => 2,
            _ => return Err(format!("src={text:?}: {w:?} is not own, chain or tail")),
        } << (2 * l);
    }
    Ok(bits)
}

impl SavedTexels {
    /// The block of the record's format (`block_of`): None for a format of single texels.
    pub fn block(&self) -> Option<(u32, u32, u32)> {
        block_of(self.vkformat)
    }

    fn unit(&self) -> (u32, u32) {
        self.block().map_or((1, 1), |b| (b.0, b.1))
    }

    /// Units (texels, or blocks) of one layer of one level, every slice of it.
    fn level_unit_count(&self, level: u32) -> u64 {
        let (bw, bh) = self.unit();
        let (w, h, d) = level_units(self.width, self.height, level, self.depth, bw, bh);
        w as u64 * h as u64 * d as u64
    }

    /// Units of all levels and layers (the slices of every level of a 3D image).
    fn texels(&self) -> u64 {
        (0..self.levels).map(|l| self.level_unit_count(l)).sum::<u64>() * self.layers as u64
    }

    /// Bytes per unit the data holds (None: the data is not a whole number of units, or empty). A unit is a texel, or a block
    /// for a block-compressed format, whose size is the format's own: the data must be exactly that many bytes.
    pub fn texel_bytes(&self) -> Option<u32> {
        let n = self.texels();
        if let Some((_, _, bb)) = self.block() {
            return (n > 0 && self.data.len() as u64 == n * bb as u64).then_some(bb);
        }
        (n > 0 && !self.data.is_empty() && self.data.len() as u64 % n == 0).then(|| (self.data.len() as u64 / n) as u32)
    }

    /// Bytes of one layer of `level` (every slice of a 3D level).
    pub fn level_len(&self, level: u32) -> Option<u64> {
        Some(self.level_unit_count(level) * self.texel_bytes()? as u64)
    }

    /// (byte offset, width, height) of one level of one layer; width and height are the level's size in texels (a block-compressed
    /// level's edge extent reaches the subresource edge: Vulkan spec, `VkBufferImageCopy`, `imageExtent`). For a 3D image
    /// (`depth` > 1) the slices of the level follow each other, z-major, tightly packed: the offset is the start of the level's
    /// slice 0 (layer 0 only).
    pub fn region(&self, level: u32, layer: u32) -> Option<(u64, u32, u32)> {
        if level >= self.levels || layer >= self.layers {
            return None;
        }
        let tb = self.texel_bytes()? as u64;
        let before: u64 = (0..level).map(|l| self.level_unit_count(l) * tb * self.layers as u64).sum();
        let (w, h) = level_extent(self.width, self.height, level);
        Some((before + layer as u64 * self.level_unit_count(level) * tb, w, h))
    }
}

/// A tail-resident level of a block-compressed image's layout: (mip, x, y, width, height, partial): its position inside the tail
/// block and its size in blocks, and whether its size in texels is not a whole number of blocks.
pub type TailLevel = (u32, u32, u32, u32, u32, bool);

/// The partial-block tail levels whose blocks the record takes from the GPU-written tail view: all of them when the view's write
/// generation is newer than the image's last upload (`Image::upload_gen`), none otherwise (the image's own bytes stand). A pure
/// write-generation rule: no position or size is computed here (the T#'s own layout gave them), no hardware math.
pub fn partial_tail_levels(levels: &[TailLevel], tail_gen: u64, upload_gen: u64) -> Vec<TailLevel> {
    if tail_gen > upload_gen {
        levels.iter().copied().filter(|l| l.5).collect()
    } else {
        Vec::new()
    }
}

/// Copies a `cols` x `rows` rectangle of `bb`-byte units from `src` (rows of `src_cols` units; the rectangle starts at unit
/// (`sx`, `sy`)) into `dst` (rows of `dst_cols` units; starting at (`dx`, `dy`)). False, nothing copied, when either rectangle
/// reaches outside its buffer: a splice never writes or reads past a record.
#[allow(clippy::too_many_arguments)]
pub fn splice_units(dst: &mut [u8], dst_cols: u32, dx: u32, dy: u32, src: &[u8], src_cols: u32, sx: u32, sy: u32, cols: u32, rows: u32, bb: u32) -> bool {
    let (bb, cols64, rows64) = (bb as u64, cols as u64, rows as u64);
    let fits = |len: usize, stride: u32, x: u32, y: u32| (x as u64 + cols64) <= stride as u64 && (y as u64 + rows64) * stride as u64 * bb <= len as u64;
    if cols == 0 || rows == 0 || !fits(dst.len(), dst_cols, dx, dy) || !fits(src.len(), src_cols, sx, sy) {
        return false;
    }
    let row_bytes = (cols64 * bb) as usize;
    for r in 0..rows as u64 {
        let d = (((dy as u64 + r) * dst_cols as u64 + dx as u64) * bb) as usize;
        let s = (((sy as u64 + r) * src_cols as u64 + sx as u64) * bb) as usize;
        dst[d..d + row_bytes].copy_from_slice(&src[s..s + row_bytes]);
    }
    true
}

/// One rectangle of blocks of a block-compressed record to take from a GPU-written view (`apply_block_edit`).
#[derive(Clone, Copy, Debug)]
pub struct BlockEdit<'a> {
    pub level: u32,
    pub layer: u32,
    /// The source: rows of `src_cols` blocks, the rectangle at (`sx`, `sy`).
    pub src: &'a [u8],
    pub src_cols: u32,
    pub sx: u32,
    pub sy: u32,
    /// The rectangle's size in blocks (clipped to the record's level).
    pub cols: u32,
    pub rows: u32,
    pub from: LevelSrc,
}

/// Writes a block rectangle into level `edit.level`, layer `edit.layer` of a block-compressed record and marks the level in
/// `srcs` (two bits a level). The pure byte splice the record builder is made of: the writer reads the views, this puts
/// their blocks where the record's level holds them. Errors name what does not fit; nothing is half written.
pub fn apply_block_edit(rec: &mut SavedTexels, srcs: &mut u64, edit: &BlockEdit) -> Result<(), String> {
    let Some((_, _, bb)) = rec.block() else { return Err("not a block-compressed record".into()) };
    let (off, _, _) = rec.region(edit.level, edit.layer).ok_or_else(|| format!("no level {} layer {}", edit.level, edit.layer))?;
    let (bw, bh) = (rec.width.max(1), rec.height.max(1));
    let (cols_l, rows_l, _) = level_units(bw, bh, edit.level, 1, 4, 4);
    let (cols, rows) = (edit.cols.min(cols_l), edit.rows.min(rows_l));
    let len = (cols_l as u64 * rows_l as u64 * bb as u64) as usize;
    let at = off as usize;
    let dst = rec.data.get_mut(at..at + len).ok_or("level outside the record")?;
    if !splice_units(dst, cols_l, 0, 0, edit.src, edit.src_cols, edit.sx, edit.sy, cols, rows, bb) {
        return Err(format!("level {} layer {}: the {}x{} blocks at ({}, {}) do not fit the source", edit.level, edit.layer, cols, rows, edit.sx, edit.sy));
    }
    if edit.level < 32 {
        *srcs = (*srcs & !(3u64 << (2 * edit.level))) | ((edit.from as u64) << (2 * edit.level));
    }
    Ok(())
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

/// The guest layout recorded by the producer for a saved stencil plane. The
/// image record supplies the plane base and dimensions. The byte counts here
/// describe the guest allocations, independent of the packed readback size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedStencilLayout {
    pub sw_mode: u32,
    pub bytes: u64,
    pub htile: Option<SavedStencilHtile>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedStencilHtile {
    pub base: u64,
    pub bytes: u64,
    pub depth_sw_mode: u32,
    pub pipe_aligned: bool,
}

/// Optional per-record depth provenance. The native reader understands the
/// field when present. The protected capture producer still emits its old records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedDepthLayout {
    pub sw_mode: u32,
    pub bytes: u64,
    pub linear_pitch: Option<u32>,
    pub htile: Option<(SavedStencilHtile, bool)>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SavedPlaneLayouts {
    pub depth: Option<SavedDepthLayout>,
    pub stencil: Option<SavedStencilLayout>,
    pub producer_refusal: Option<&'static str>,
    /// A capture record with no explicit provenance fields.
    pub allow_consumer_layout: bool,
}

/// A record's producer identifies the aspect of the graphics DB state in
/// this hold's regs file. A `from=` field changes only the storage of bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SavedDbProducer {
    Depth,
    Stencil,
}

pub(super) fn parse_saved_db_producer(line: &str) -> Result<Option<SavedDbProducer>, String> {
    let mut terms = line.split_whitespace().filter_map(|t| t.strip_prefix("db_producer="));
    let Some(term) = terms.next() else { return Ok(None) };
    if terms.next().is_some() {
        return Err("duplicate db_producer".into());
    }
    match term {
        "depth" => Ok(Some(SavedDbProducer::Depth)),
        "stencil" => Ok(Some(SavedDbProducer::Stencil)),
        _ => Err("bad db_producer".into()),
    }
}

pub fn parse_saved_depth(line: &str) -> Result<Option<SavedDepthLayout>, String> {
    let mut terms = line.split_whitespace().filter_map(|t| t.strip_prefix("depth_layout="));
    let Some(term) = terms.next() else { return Ok(None) };
    if terms.next().is_some() {
        return Err("duplicate depth_layout".into());
    }
    let parse = || {
        let mut f = term.split(',');
        let sw_mode: u32 = f.next()?.parse().ok()?;
        let bytes: u64 = f.next()?.parse().ok()?;
        let linear_pitch = match f.next()? {
            "-" => None,
            pitch => Some(pitch.parse::<u32>().ok().filter(|&pitch| pitch != 0)?),
        };
        let htile = match f.next() {
            None => None,
            Some(base) => {
                let meta = SavedStencilHtile {
                    base: u64::from_str_radix(base, 16).ok()?,
                    bytes: f.next()?.parse().ok()?,
                    depth_sw_mode: f.next()?.parse().ok()?,
                    pipe_aligned: f.next()?.parse().ok()?,
                };
                if meta.base == 0 || meta.bytes == 0 || meta.base.checked_add(meta.bytes).is_none() || meta.depth_sw_mode >= 32 {
                    return None;
                }
                Some((meta, f.next()?.parse().ok()?))
            }
        };
        (f.next().is_none() && sw_mode < 32 && bytes != 0 && (sw_mode == 0) == linear_pitch.is_some())
            .then_some(SavedDepthLayout { sw_mode, bytes, linear_pitch, htile })
    };
    parse().map(Some).ok_or_else(|| "bad depth_layout".into())
}

impl SavedStencilLayout {
    fn parse(text: &str) -> Option<Self> {
        let mut fields = text.split(',');
        let sw_mode = fields.next()?.parse().ok()?;
        let bytes = fields.next()?.parse().ok()?;
        let htile = match fields.next() {
            None => None,
            Some(base) => Some(SavedStencilHtile {
                base: u64::from_str_radix(base, 16).ok()?,
                bytes: fields.next()?.parse().ok()?,
                depth_sw_mode: fields.next()?.parse().ok()?,
                pipe_aligned: fields.next()?.parse().ok()?,
            }),
        };
        (fields.next().is_none() && sw_mode < 32 && bytes != 0 && htile.is_none_or(|h| {
            h.base != 0 && h.bytes != 0 && h.base.checked_add(h.bytes).is_some() && h.depth_sw_mode < 32
        })).then_some(Self { sw_mode, bytes, htile })
    }

    fn text(self) -> String {
        let mut text = format!("{},{}", self.sw_mode, self.bytes);
        if let Some(h) = self.htile {
            text.push_str(&format!(",{:x},{},{},{}", h.base, h.bytes, h.depth_sw_mode, h.pipe_aligned));
        }
        text
    }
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
    /// A block-compressed record's `src=` words (`LevelSrc`, two bits a level); None: the line has none (every record of a format
    /// of single texels, and every NFSAVE2 line).
    pub srcs: Option<u64>,
    /// Optional producer provenance. A legacy record supplies no stencil layout proof.
    pub stencil_layout: Option<SavedStencilLayout>,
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
            self.from.map_or(String::new(), |j| format!(" from={j}")),
        ) + &self.srcs.map_or(String::new(), |b| format!(" src={}", srcs_text(b, self.levels)))
            + &self.stencil_layout.map_or(String::new(), |layout| format!(" stencil_layout={}", layout.text()))
    }

    fn parse(text: &str) -> Result<GimgRec, String> {
        let mut kv: HashMap<&str, &str> = HashMap::new();
        for t in text.split_whitespace() {
            let (k, v) = t.split_once('=').ok_or_else(|| format!("{t:?} is not key=value"))?;
            if kv.insert(k, v).is_some() && k == "stencil_layout" {
                return Err("duplicate stencil_layout".to_string());
            }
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
            srcs: match kv.get("src") {
                Some(t) => Some(parse_srcs(t, num("levels")? as u32)?),
                None => None,
            },
            stencil_layout: match kv.get("stencil_layout") {
                Some(text) => Some(SavedStencilLayout::parse(text).ok_or("bad stencil_layout")?),
                None => None,
            },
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
    write_gimg_full(dir, i, imgs, refs, &[])
}

/// [`write_gimg_with`] where image `k` with `srcs[k] = Some(bits)` carries the `src=` words of its levels (`LevelSrc`).
pub fn write_gimg_full(dir: &Path, i: usize, imgs: &[SavedTexels], refs: &[Option<(u32, u64)>], srcs: &[Option<u64>]) -> std::io::Result<GimgMeta> {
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
            srcs: srcs.get(k).copied().flatten(),
            stencil_layout: None,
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
            return Err(format!(
                "{}: image {k} ({:x}) holds {} bytes, not {} (a whole number of {}) of {}x{} x{} layers x{} levels",
                path.display(),
                r.base,
                r.bytes,
                if t.block().is_some() { "the exact sum of its blocks" } else { "a whole number of texels" },
                if t.block().is_some() { "blocks" } else { "texels" },
                r.width,
                r.height,
                r.layers,
                r.levels
            ));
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
// The kernel map table at the hold (`maps-<i>.bin`, `cls-<i>.bin`, `prt` and `mapchg` lines)
// ---------------------------------------------------------------------------------------------

use crate::mem::{MapChange, MapOperation, MapRec, VmaKind, MAP_FLAG_EXTRA_PROT, MAP_FLAG_FILE, MAP_FLAG_HOST_HOLE, PROT_KNOWN};

/// One record of `maps-<i>.bin` before deflate.
const MAP_REC: usize = 40;
/// The class byte of a block with no mapping under it at the hold.
pub const CLS_UNMAPPED: u8 = 0xFE;
/// The class byte of a block over mapped and unmapped bytes, or over records of different class.
pub const CLS_MIXED: u8 = 0xFF;
/// The partially-resident-texture apertures the kernel keeps (`sceKernelSetPrtAperture`: index 0 to 2).
pub const PRT_SLOTS: u32 = 3;

/// The class byte of memory of `kind` (`VmaKind::code`) with the title's protection word `prot`: bits 0..=4 CPU read, CPU write, CPU exec,
/// GPU read, GPU write (the kernel's `PROT_*` bits, the two GPU ones moved down by one), bits 5..=7 the kind. Other protection bits are
/// not in the byte (the record keeps the whole word and flags them).
pub fn class_byte(kind: u8, prot: u32) -> u8 {
    ((prot & 7) | ((prot >> 1) & 0x18)) as u8 | kind << 5
}

/// Whether `c` is a class byte a writer makes: the two marks, or a kind a record can have.
pub fn class_byte_valid(c: u8) -> bool {
    c == CLS_UNMAPPED || c == CLS_MIXED || VmaKind::from_code(c >> 5).is_some()
}

/// What `meta.txt` says of a frame's `maps-<i>.bin`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MapsMeta {
    /// Records in `maps-<i>.bin`.
    pub records: u64,
    /// The table's generation at the hold and at the frame's end.
    pub gen0: u64,
    pub gen1: u64,
    /// The kernel's change log still reached back to `gen0` at the frame's end (`mapchg` lists every change in between).
    pub changes_known: bool,
}

impl MapsMeta {
    /// The `frame.<i>.maps=` line (no newline).
    pub fn line(&self, i: usize) -> String {
        format!("frame.{i}.maps=maps-{i}.bin records={} gen={}..{} changes_known={} cls=cls-{i}.bin", self.records, self.gen0, self.gen1, self.changes_known as u8)
    }

    /// Parses the value of `frame.<i>.maps`; every token must be there exactly once and the file names must be frame `i`'s.
    pub fn parse(i: usize, v: &str) -> Result<MapsMeta, String> {
        let bad = || format!("meta.txt: frame.{i}.maps={v:?} is not maps-<i>.bin records=<n> gen=<g0>..<g1> changes_known=<0|1> cls=cls-<i>.bin");
        let mut t = v.split_whitespace();
        if t.next() != Some(&format!("maps-{i}.bin")) {
            return Err(bad());
        }
        let num = |tok: Option<&str>, key: &str| tok.and_then(|x| x.strip_prefix(key)).and_then(|n| n.parse::<u64>().ok());
        let records = num(t.next(), "records=").ok_or_else(bad)?;
        let (g0, g1) = t.next().and_then(|x| x.strip_prefix("gen=")).and_then(|x| x.split_once("..")).ok_or_else(bad)?;
        let (gen0, gen1) = (g0.parse::<u64>().map_err(|_| bad())?, g1.parse::<u64>().map_err(|_| bad())?);
        let changes_known = match num(t.next(), "changes_known=") {
            Some(0) => false,
            Some(1) => true,
            _ => return Err(bad()),
        };
        if t.next() != Some(&format!("cls=cls-{i}.bin")) || t.next().is_some() || gen1 < gen0 {
            return Err(bad());
        }
        Ok(MapsMeta { records, gen0, gen1, changes_known })
    }
}

/// Parses frame `i`'s `prt.<i>.<k>` lines: index 0 to 2 (a third aperture is the last the kernel has), a size, each index once.
pub fn parse_prt<'a>(i: usize, get: &dyn Fn(&str) -> Option<&'a str>) -> Result<Vec<(u32, u64, u64)>, String> {
    let mut out: Vec<(u32, u64, u64)> = Vec::new();
    for k in 0.. {
        let Some(v) = get(&format!("prt.{i}.{k}")) else { break };
        let bad = || format!("meta.txt: prt.{i}.{k}={v:?} is not <index 0..=2> <base hex> <size hex>");
        let mut p = v.split_whitespace();
        let (idx, base, size) = (p.next().ok_or_else(bad)?, p.next().ok_or_else(bad)?, p.next().ok_or_else(bad)?);
        let hex = |x: &str| u64::from_str_radix(x, 16).map_err(|_| bad());
        let index: u32 = idx.parse().map_err(|_| bad())?;
        let (base, size) = (hex(base)?, hex(size)?);
        if p.next().is_some() || index >= PRT_SLOTS || size == 0 || base.checked_add(size).is_none() || out.iter().any(|o| o.0 == index) {
            return Err(bad());
        }
        out.push((index, base, size));
    }
    Ok(out)
}

/// A captured plane declaration or retirement on the same clock as the kernel
/// map log. A hold entry establishes existence at the hold. A declaration
/// without a size supplies chronology by guest base; its extent still needs
/// the native layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct MapPlane {
    pub generation: u64,
    pub image: u64,
    pub aspect: u32,
    pub start: u64,
    pub end: Option<u64>,
    pub change: PlaneChange,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PlaneChange {
    Hold,
    Register,
    Retire,
}

/// NFSAVE1–3 have only three fields. NFSAVE4 appends the operation and
/// operands; a protection operation preserves the backing of each affected VMA.
pub fn parse_map_changes<'a>(i: usize, get: &dyn Fn(&str) -> Option<&'a str>) -> Result<Vec<MapChange>, String> {
    let mut out = Vec::new();
    for k in 0.. {
        let Some(v) = get(&format!("mapchg.{i}.{k}")) else { break };
        let bad = || format!("meta.txt: invalid mapchg.{i}.{k}={v:?}");
        let mut p = v.split_whitespace();
        let (g, lo, hi) = (p.next().ok_or_else(bad)?, p.next().ok_or_else(bad)?, p.next().ok_or_else(bad)?);
        let generation = g.parse::<u64>().map_err(|_| bad())?;
        let hex = |word| u64::from_str_radix(word, 16).map_err(|_| bad());
        let (start, end) = (hex(lo)?, hex(hi)?);
        if start >= end { return Err(bad()); }
        let operation = match p.next() {
            None => None,
            Some("map") => {
                let kind = p.next().and_then(|kind| kind.parse().ok()).and_then(VmaKind::from_code).ok_or_else(bad)?;
                let prot = u32::try_from(hex(p.next().ok_or_else(bad)?)?).map_err(|_| bad())?;
                let physical = match p.next().ok_or_else(bad)? {
                    "-" if kind != VmaKind::Direct => None,
                    word if kind == VmaKind::Direct => {
                        let start_phys = hex(word)?;
                        start_phys.checked_add(end - start).ok_or_else(bad)?;
                        Some(start_phys)
                    }
                    _ => return Err(bad()),
                };
                Some(MapOperation::Map { kind, prot, physical })
            }
            Some("unmap") => Some(MapOperation::Unmap),
            Some("protect-begin") => Some(MapOperation::ProtectBegin),
            Some("protect") => {
                let prot = u32::try_from(hex(p.next().ok_or_else(bad)?)?).map_err(|_| bad())?;
                let through = hex(p.next().ok_or_else(bad)?)?;
                if !(start < through && through <= end) { return Err(bad()); }
                Some(MapOperation::Protect { prot, end: through })
            }
            Some("host-write") => Some(MapOperation::HostWrite),
            Some(_) => return Err(bad()),
        };
        if p.next().is_some() { return Err(bad()); }
        out.push(MapChange { generation, start, end, operation });
    }
    Ok(out)
}

fn render_map_change(s: &mut String, frame: usize, index: usize, change: MapChange) {
    use std::fmt::Write;
    let MapChange { generation, start, end, operation } = change;
    write!(s, "mapchg.{frame}.{index}={generation} {start:x} {end:x}").unwrap();
    match operation {
        None => (),
        Some(MapOperation::Map { kind, prot, physical: Some(physical) }) =>
            write!(s, " map {} {prot:x} {physical:x}", kind.code()).unwrap(),
        Some(MapOperation::Map { kind, prot, physical: None }) =>
            write!(s, " map {} {prot:x} -", kind.code()).unwrap(),
        Some(MapOperation::Unmap) => s.push_str(" unmap"),
        Some(MapOperation::ProtectBegin) => s.push_str(" protect-begin"),
        Some(MapOperation::Protect { prot, end }) => write!(s, " protect {prot:x} {end:x}").unwrap(),
        Some(MapOperation::HostWrite) => s.push_str(" host-write"),
    }
    s.push('\n');
}

pub fn parse_map_planes<'a>(frame: usize, get: &dyn Fn(&str) -> Option<&'a str>) -> Result<Vec<MapPlane>, String> {
    let mut planes = Vec::new();
    for index in 0.. {
        let key = format!("mapplane.{frame}.{index}");
        let Some(value) = get(&key) else { break };
        let bad = || format!("meta.txt: invalid {key}={value:?}");
        let mut words = value.split_whitespace();
        let generation = words.next().and_then(|word| word.parse().ok()).ok_or_else(bad)?;
        let mut hex = || words.next().and_then(|word| u64::from_str_radix(word, 16).ok()).ok_or_else(bad);
        let image = hex()?;
        let aspect = u32::try_from(hex()?).map_err(|_| bad())?;
        let start = hex()?;
        let end = match words.next().ok_or_else(bad)? {
            "-" => None,
            word => Some(u64::from_str_radix(word, 16).map_err(|_| bad())?),
        };
        let change = match words.next() {
            Some("hold") => PlaneChange::Hold,
            Some("register") => PlaneChange::Register,
            Some("retire") => PlaneChange::Retire,
            _ => return Err(bad()),
        };
        use ash::vk::ImageAspectFlags as Aspect;
        if end.is_some_and(|end| start >= end) || ![Aspect::COLOR, Aspect::DEPTH, Aspect::STENCIL, Aspect::METADATA]
            .iter().any(|flag| flag.as_raw() == aspect) || words.next().is_some()
        {
            return Err(bad());
        }
        planes.push(MapPlane { generation, image, aspect, start, end, change });
    }
    Ok(planes)
}

/// Encodes the map table (sorted, disjoint) as the raw deflate of its 40-byte records.
pub fn encode_maps(recs: &[MapRec]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(recs.len() * MAP_REC);
    for r in recs {
        raw.extend_from_slice(&r.start.to_le_bytes());
        raw.extend_from_slice(&r.size.to_le_bytes());
        raw.extend_from_slice(&r.phys.to_le_bytes());
        raw.extend_from_slice(&r.prot.to_le_bytes());
        raw.extend_from_slice(&r.mtype.to_le_bytes());
        raw.push(r.kind);
        raw.push(r.flags);
        raw.extend_from_slice(&[0u8; 6]);
    }
    miniz_oxide::deflate::compress_to_vec(&raw, 3)
}

/// Decodes `maps-<i>.bin`. A cut file, an unknown kind, unknown flag bits, flags that disagree with the protection word, a non-zero
/// padding byte, an empty or overflowing record, and records not sorted by start or overlapping are refused, never read as something else.
pub fn decode_maps(z: &[u8]) -> Result<Vec<MapRec>, String> {
    let raw = miniz_oxide::inflate::decompress_to_vec(z).map_err(|e| format!("inflate: {e:?}"))?;
    if raw.len() % MAP_REC != 0 {
        return Err("maps file is truncated".into());
    }
    let mut out: Vec<MapRec> = Vec::with_capacity(raw.len() / MAP_REC);
    for c in raw.chunks_exact(MAP_REC) {
        let r = MapRec {
            start: u64::from_le_bytes(c[0..8].try_into().unwrap()),
            size: u64::from_le_bytes(c[8..16].try_into().unwrap()),
            phys: u64::from_le_bytes(c[16..24].try_into().unwrap()),
            prot: u32::from_le_bytes(c[24..28].try_into().unwrap()),
            mtype: i32::from_le_bytes(c[28..32].try_into().unwrap()),
            kind: c[32],
            flags: c[33],
        };
        if VmaKind::from_code(r.kind).is_none() {
            return Err(format!("maps file: record at {:x} has the unknown kind {}", r.start, r.kind));
        }
        if r.flags & !(MAP_FLAG_FILE | MAP_FLAG_HOST_HOLE | MAP_FLAG_EXTRA_PROT) != 0 || (r.flags & MAP_FLAG_EXTRA_PROT != 0) != (r.prot & !PROT_KNOWN != 0) {
            return Err(format!("maps file: record at {:x} has the flags {:#x} for the protection {:#x}", r.start, r.flags, r.prot));
        }
        if c[34..].iter().any(|&b| b != 0) {
            return Err(format!("maps file: record at {:x} has a non-zero padding byte", r.start));
        }
        if r.size == 0 || r.start.checked_add(r.size).is_none() {
            return Err(format!("maps file: record at {:x} has the size {:#x}", r.start, r.size));
        }
        if out.last().is_some_and(|p| p.end() > r.start) {
            return Err("maps file: records are not sorted by start and disjoint".into());
        }
        out.push(r);
    }
    Ok(out)
}

/// Writes `maps-<i>.bin`.
pub fn write_maps(dir: &Path, i: usize, recs: &[MapRec]) -> std::io::Result<()> {
    std::fs::write(dir.join(format!("maps-{i}.bin")), encode_maps(recs))
}

/// Reads `maps-<i>.bin`.
pub fn read_maps(dir: &Path, i: usize) -> Result<Vec<MapRec>, String> {
    let path = dir.join(format!("maps-{i}.bin"));
    decode_maps(&super::file_host::load::read(&path).map_err(|e| format!("{}: {e}", path.display()))?).map_err(|e| format!("{}: {e}", path.display()))
}

/// Writes `cls-<i>.bin`: the class bytes, raw.
pub fn write_cls(dir: &Path, i: usize, cls: &[u8]) -> std::io::Result<()> {
    std::fs::write(dir.join(format!("cls-{i}.bin")), cls)
}

/// Checks class bytes: each is a mark or a known kind with its bits.
pub fn check_cls(cls: &[u8]) -> Result<(), String> {
    match cls.iter().position(|&c| !class_byte_valid(c)) {
        Some(k) => Err(format!("class byte {k} is {:#x}: no such kind", cls[k])),
        None => Ok(()),
    }
}

/// Reads `cls-<i>.bin`; a byte no writer makes is refused.
pub fn read_cls(dir: &Path, i: usize) -> Result<Vec<u8>, String> {
    let path = dir.join(format!("cls-{i}.bin"));
    let raw = super::file_host::load::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    check_cls(&raw).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(raw)
}

// ---------------------------------------------------------------------------------------------
// Hold pages and GPU write ranges (`cpuh-<i>.pages`, `gpuw-<i>.ranges`)
// ---------------------------------------------------------------------------------------------

/// One record of `gpuw-<i>.ranges`: start and end (half-open), little-endian u64.
const GPUW_REC: usize = 16;

/// The page addresses `pages` as a hold list: each rounded down to its 4 KiB page, sorted, distinct.
pub fn normalise_pages(pages: &[u64]) -> Vec<u64> {
    let mut v: Vec<u64> = pages.iter().map(|&p| p & !(CPUV_PAGE as u64 - 1)).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// `(start, length)` ranges as the half-open ranges `gpuw-<i>.ranges` holds: empty ones dropped, overlapping and touching ones merged,
/// sorted; a range running past the address space ends at its top.
pub fn merge_ranges(ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = ranges.iter().filter(|r| r.1 != 0).map(|&(a, n)| (a, a.saturating_add(n))).collect();
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(v.len());
    for (s, e) in v {
        match out.last_mut() {
            Some(l) if s <= l.1 => l.1 = l.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

/// Writes `cpuh-<i>.pages` (`pages` from `normalise_pages`).
pub fn write_cpuh_pages(dir: &Path, i: usize, pages: &[u64]) -> std::io::Result<()> {
    let mut out = Vec::with_capacity(pages.len() * 8);
    for p in pages {
        out.extend_from_slice(&p.to_le_bytes());
    }
    std::fs::write(dir.join(format!("cpuh-{i}.pages")), out)
}

/// Reads `cpuh-<i>.pages`: a cut file, a page address that is not 4 KiB aligned and pages not strictly increasing are refused.
pub fn read_cpuh_pages(dir: &Path, i: usize) -> Result<Vec<u64>, String> {
    let path = dir.join(format!("cpuh-{i}.pages"));
    let raw = super::file_host::load::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    decode_cpuh(&raw).map_err(|e| format!("{}: {e}", path.display()))
}

fn decode_cpuh(raw: &[u8]) -> Result<Vec<u64>, String> {
    if raw.len() % 8 != 0 {
        return Err("truncated".into());
    }
    let v: Vec<u64> = raw.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    if let Some(p) = v.iter().find(|&&p| p % CPUV_PAGE as u64 != 0) {
        return Err(format!("page {p:x} is not 4 KiB aligned"));
    }
    if v.windows(2).any(|w| w[0] >= w[1]) {
        return Err("pages are not strictly increasing".into());
    }
    Ok(v)
}

/// Writes `gpuw-<i>.ranges` (`ranges` from `merge_ranges`).
pub fn write_gpuw_ranges(dir: &Path, i: usize, ranges: &[(u64, u64)]) -> std::io::Result<()> {
    let mut out = Vec::with_capacity(ranges.len() * GPUW_REC);
    for (s, e) in ranges {
        out.extend_from_slice(&s.to_le_bytes());
        out.extend_from_slice(&e.to_le_bytes());
    }
    std::fs::write(dir.join(format!("gpuw-{i}.ranges")), out)
}

/// Reads `gpuw-<i>.ranges`: a cut file, an empty range, and ranges unsorted, overlapping or touching (a writer merges them) are refused.
pub fn read_gpuw_ranges(dir: &Path, i: usize) -> Result<Vec<(u64, u64)>, String> {
    let path = dir.join(format!("gpuw-{i}.ranges"));
    let raw = super::file_host::load::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    decode_gpuw(&raw).map_err(|e| format!("{}: {e}", path.display()))
}

fn decode_gpuw(raw: &[u8]) -> Result<Vec<(u64, u64)>, String> {
    if raw.len() % GPUW_REC != 0 {
        return Err("truncated".into());
    }
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(raw.len() / GPUW_REC);
    for c in raw.chunks_exact(GPUW_REC) {
        let (s, e) = (u64::from_le_bytes(c[0..8].try_into().unwrap()), u64::from_le_bytes(c[8..16].try_into().unwrap()));
        if s >= e {
            return Err(format!("range {s:x}..{e:x} is empty or reversed"));
        }
        if out.last().is_some_and(|p| p.1 >= s) {
            return Err(format!("range {s:x}..{e:x} is not after the one before it (unsorted, overlapping or touching)"));
        }
        out.push((s, e));
    }
    Ok(out)
}

/// Parses the value of `frame.<i>.cpuh`: the page count.
pub fn parse_cpuh(i: usize, v: &str) -> Result<u64, String> {
    let bad = || format!("meta.txt: frame.{i}.cpuh={v:?} is not cpuh-<i>.pages pages=<count>");
    let mut t = v.split_whitespace();
    if t.next() != Some(&format!("cpuh-{i}.pages")) {
        return Err(bad());
    }
    let n = t.next().and_then(|x| x.strip_prefix("pages=")).and_then(|n| n.parse::<u64>().ok()).ok_or_else(bad)?;
    if t.next().is_some() {
        return Err(bad());
    }
    Ok(n)
}

/// Parses the value of `frame.<i>.gpuw`: (range count, total bytes).
pub fn parse_gpuw(i: usize, v: &str) -> Result<(u64, u64), String> {
    let bad = || format!("meta.txt: frame.{i}.gpuw={v:?} is not gpuw-<i>.ranges ranges=<count> bytes=<total>");
    let mut t = v.split_whitespace();
    if t.next() != Some(&format!("gpuw-{i}.ranges")) {
        return Err(bad());
    }
    let num = |tok: Option<&str>, key: &str| tok.and_then(|x| x.strip_prefix(key)).and_then(|n| n.parse::<u64>().ok());
    let (n, bytes) = (num(t.next(), "ranges=").ok_or_else(bad)?, num(t.next(), "bytes=").ok_or_else(bad)?);
    if t.next().is_some() {
        return Err(bad());
    }
    Ok((n, bytes))
}

/// Checks the pages of `cpuh-<i>.pages` against the meta's count (`parse_cpuh`).
pub fn check_cpuh(i: usize, pages: &[u64], meta_count: u64) -> Result<(), String> {
    if pages.len() as u64 != meta_count {
        return Err(format!("cpuh-{i}.pages holds {} pages, meta.txt says {meta_count}", pages.len()));
    }
    Ok(())
}

/// Checks the ranges of `gpuw-<i>.ranges` against the meta's count and byte total (`parse_gpuw`).
pub fn check_gpuw(i: usize, ranges: &[(u64, u64)], meta: (u64, u64)) -> Result<(), String> {
    let bytes: u64 = ranges.iter().map(|r| r.1 - r.0).fold(0u64, |a, b| a.saturating_add(b));
    if ranges.len() as u64 != meta.0 || bytes != meta.1 {
        return Err(format!("gpuw-{i}.ranges holds {} ranges and {bytes} bytes, meta.txt says {} and {}", ranges.len(), meta.0, meta.1));
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Registers at the frame's start (NFSAVE2)
// ---------------------------------------------------------------------------------------------

/// Start of `regs-<i>.bin`.
pub const REGS_MAGIC: &[u8; 8] = b"NFREGS1\0";
/// Start of a `regs-<i>.bin` of version 2: each queue also carries its SET_BASE state (`IndirectSeed`); version 1 (above) records none.
pub const REGS_MAGIC_V2: &[u8; 8] = b"NFREGS2\0";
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

/// A SET_BASE base_index 5 base (PAL `PFP_SET_BASE_base_index_enum` 5 `indirect_data_base`) of one shader type, as a queue's state holds it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DataBase {
    /// No SET_BASE of this base_index and shader type has come since the queue began: the queue holds none.
    #[default]
    Absent,
    /// A SET_BASE set it (the address, its low 3 bits zero).
    Set(u64),
    /// The source of the state did not record it (a file of version 1, the old core's snapshot): whether the queue held one is not known.
    Unrecorded,
}

/// The SET_BASE state a queue keeps beyond the draw and dispatch indirect bases of `RegSeed`: the base_index 5 base of each shader type (graphics,
/// compute) and which indirect-draw bases an undecoded SET_BASE may have changed (`Reader::bases_unknown`: bit 0 the draw base, bit 1 the dispatch base).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndirectSeed {
    pub data_base: [DataBase; 2],
    pub unknown: u8,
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
    /// The SET_BASE state beyond the two indirect-draw bases. None: the source did not record it (a version 1 file, the old core): the base_index 5
    /// base of both shader types is then `DataBase::Unrecorded` and no undecoded SET_BASE is assumed.
    pub indirect: Option<IndirectSeed>,
}

/// `regs-<i>.bin`, little endian: `REGS_MAGIC`, queue count u32, then per queue: queue u32, ctx/sh/uc lengths u32 (dwords),
/// stack depth u32, index_base u64, index_count u32, num_instances u32, draw_indirect_base u64, dispatch_indirect_base
/// u64, pred present u32 (0 or 1), pred op u32, cond u32, addr u64, count u32; then the ctx, sh and uc words, then each
/// stack entry as a length u32 and its words.
///
/// Version 2 (`REGS_MAGIC_V2`, written only when a queue has an `IndirectSeed`; else version 1 as before, byte for byte) adds after `count`: indirect
/// present u32 (0 or 1), graphics and compute base_index 5 state u32 each (0 absent, 1 set, 2 unrecorded), their addresses u64 each (0 unless set),
/// and the undecoded-base mark u32 (bits 1:0). A queue with no `IndirectSeed` writes zeros there (read back as not recorded).
pub fn encode_regs(seeds: &[(u32, RegSeed)]) -> Vec<u8> {
    let v2 = seeds.iter().any(|(_, s)| s.indirect.is_some());
    let mut out = Vec::new();
    out.extend_from_slice(if v2 { REGS_MAGIC_V2 } else { REGS_MAGIC });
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
        if v2 {
            let i = s.indirect.unwrap_or_default();
            out.extend_from_slice(&(s.indirect.is_some() as u32).to_le_bytes());
            let enc = |b: DataBase| match b {
                DataBase::Absent => (0u32, 0u64),
                DataBase::Set(a) => (1, a),
                DataBase::Unrecorded => (2, 0),
            };
            let (g, c) = (enc(i.data_base[0]), enc(i.data_base[1]));
            out.extend_from_slice(&g.0.to_le_bytes());
            out.extend_from_slice(&c.0.to_le_bytes());
            out.extend_from_slice(&g.1.to_le_bytes());
            out.extend_from_slice(&c.1.to_le_bytes());
            out.extend_from_slice(&(i.unknown as u32).to_le_bytes());
        }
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
    let v2 = match c.take(8)? {
        m if m == REGS_MAGIC => false,
        m if m == REGS_MAGIC_V2 => true,
        _ => return Err("regs file: bad magic".into()),
    };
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
        if v2 {
            let (present, gt, ct, ga, ca, unknown) = (c.u32()?, c.u32()?, c.u32()?, c.u64()?, c.u64()?, c.u32()?);
            let dec = |tag: u32, addr: u64, which: &str| match (tag, addr) {
                (0, 0) => Ok(DataBase::Absent),
                (1, a) if a & 7 == 0 => Ok(DataBase::Set(a)),
                (2, 0) => Ok(DataBase::Unrecorded),
                _ => Err(format!("regs file: the {which} base_index 5 base has state {tag} and address {addr:#x}")),
            };
            s.indirect = match present {
                0 if (gt, ct, ga, ca, unknown) != (0, 0, 0, 0, 0) => return Err("regs file: SET_BASE fields set on a queue that records none".into()),
                0 => None,
                1 if unknown & !3 != 0 => return Err(format!("regs file: undecoded SET_BASE mark {unknown:#x}")),
                1 => Some(IndirectSeed { data_base: [dec(gt, ga, "graphics")?, dec(ct, ca, "compute")?], unknown: unknown as u8 }),
                x => return Err(format!("regs file: SET_BASE record flag {x}")),
            };
        }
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
    /// aperture the title set (`sceKernelSetPrtAperture`): non-resident pages. A fetch of one gets the device's value for a non-resident region
    /// (`prt_nonresident_device_value`, owner G391: no source defines the console's); the frame's texture readers read them as zero bytes, which
    /// is that value on a strict sparse device (Vulkan `residencyNonResidentStrict`). (`nonres.<i>.<k>=<start hex> <end hex>`.)
    pub nonres: Vec<(u64, u64)>,
    /// The metadata a target binds and the surface it belongs to (`metab.<i>.<k>=<meta hex> <surface hex> dcc|htile`): what a
    /// question such as "is DCC enabled where this surface is bound as a target" is answered from the save itself.
    pub metab: Vec<(u64, u64, &'static str)>,
    /// Why a named hole is named (`note.<i>.<k>=<name> <address hex> <text>`), e.g. the levels a record lacks.
    pub notes: Vec<(String, u64, String)>,
    /// The wait-release page versions written beside the frame (`cpur-<i>.bin`): (releases, versions). None: no file.
    pub cpur: Option<(u64, u64)>,
    /// The pages the CPU's write marks held at the frame's hold (`cpuh-<i>.pages`): the count. None: no file.
    pub cpuh: Option<u64>,
    /// The guest ranges the frame's GPU work declared it writes (`gpuw-<i>.ranges`): (ranges, bytes). None: no file.
    pub gpuw: Option<(u64, u64)>,
    /// The kernel map table written beside the frame (`maps-<i>.bin`, `cls-<i>.bin`). None: no files.
    pub maps: Option<MapsMeta>,
    /// The apertures the title had set at the hold (`prt.<i>.<k>=<index> <base hex> <size hex>`): (index 0..=2, base, size).
    pub prt: Vec<(u32, u64, u64)>,
    /// The mapping changes between the hold and the frame's end (`mapchg.<i>.<k>=<generation> <start hex> <end hex>`).
    pub mapchg: Vec<MapChange>,
    pub map_planes: Vec<MapPlane>,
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
            if let Some(n) = f.cpuh {
                s.push_str(&format!("frame.{i}.cpuh=cpuh-{i}.pages pages={n}\n"));
            }
            if let Some((n, bytes)) = f.gpuw {
                s.push_str(&format!("frame.{i}.gpuw=gpuw-{i}.ranges ranges={n} bytes={bytes}\n"));
            }
            if let Some(n) = f.cpuv {
                s.push_str(&format!("frame.{i}.cpuv=cpuv-{i}.bin versions={n}\n"));
            }
            if let Some((rels, vers)) = f.cpur {
                s.push_str(&format!("frame.{i}.cpur=cpur-{i}.bin releases={rels} versions={vers}
"));
            }
            if let Some(m) = &f.maps {
                s.push_str(&m.line(i));
                s.push('\n');
            }
            for (k, (index, base, size)) in f.prt.iter().enumerate() {
                s.push_str(&format!("prt.{i}.{k}={index} {base:x} {size:x}\n"));
            }
            for (k, change) in f.mapchg.iter().copied().enumerate() {
                render_map_change(&mut s, i, k, change);
            }
            for (k, MapPlane { generation, image, aspect, start, end, change }) in f.map_planes.iter().enumerate() {
                let end = end.map_or_else(|| "-".into(), |end| format!("{end:x}"));
                let op = match change {
                    PlaneChange::Hold => "hold",
                    PlaneChange::Register => "register",
                    PlaneChange::Retire => "retire",
                };
                s.push_str(&format!("mapplane.{i}.{k}={generation} {image:x} {aspect:x} {start:x} {end} {op}\n"));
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
            for (k, (meta, surface, kind)) in f.metab.iter().enumerate() {
                s.push_str(&format!("metab.{i}.{k}={meta:x} {surface:x} {kind}\n"));
            }
            for (k, (name, a, text)) in f.notes.iter().enumerate() {
                s.push_str(&format!("note.{i}.{k}={name} {a:x} {text}\n"));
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
        if !matches!(meta.get("format").map(String::as_str), Some(FORMAT | FORMAT_V3 | FORMAT_V2 | FORMAT_V1)) {
            return Err("not an NFSAVE1, NFSAVE2, NFSAVE3 or NFSAVE4 save".into());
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

    /// Frame i's hold pages (`cpuh-<i>.pages`, sorted): None for a save with no `cpuh` line for the frame; a file the line names that is
    /// missing, cut, unsorted, not page aligned or holds another count is an error, never an empty list.
    pub fn cpu_hold_pages(&self, i: usize) -> Result<Option<Vec<u64>>, String> {
        let Some(v) = self.meta.get(&format!("frame.{i}.cpuh")) else { return Ok(None) };
        let n = parse_cpuh(i, v)?;
        let pages = read_cpuh_pages(&self.dir, i)?;
        check_cpuh(i, &pages, n)?;
        Ok(Some(pages))
    }

    /// Frame i's GPU write ranges (`gpuw-<i>.ranges`, half-open, sorted, merged): None for a save with no `gpuw` line for the frame; a file
    /// the line names that is missing, cut, unsorted, overlapping or holds another count or byte total is an error.
    pub fn gpu_writes(&self, i: usize) -> Result<Option<Vec<(u64, u64)>>, String> {
        let Some(v) = self.meta.get(&format!("frame.{i}.gpuw")) else { return Ok(None) };
        let m = parse_gpuw(i, v)?;
        let ranges = read_gpuw_ranges(&self.dir, i)?;
        check_gpuw(i, &ranges, m)?;
        Ok(Some(ranges))
    }

    /// Frame i's kernel map table (`maps-<i>.bin`): None for a save with no `maps` line for the frame; a file the line names that is
    /// missing, does not decode or holds another count is an error.
    pub fn maps(&self, i: usize) -> Result<Option<Vec<MapRec>>, String> {
        let Some(v) = self.meta.get(&format!("frame.{i}.maps")) else { return Ok(None) };
        let m = MapsMeta::parse(i, v)?;
        let recs = read_maps(&self.dir, i)?;
        if recs.len() as u64 != m.records {
            return Err(format!("maps-{i}.bin holds {} records, meta.txt says {}", recs.len(), m.records));
        }
        Ok(Some(recs))
    }

    /// Frame i's block class bytes (`cls-<i>.bin`): None for a save with no `maps` line for the frame; a file the line names that is
    /// missing, has a byte no writer makes or is not one byte for each record of `frame-<i>.blocks` is an error.
    pub fn block_classes(&self, i: usize) -> Result<Option<Vec<u8>>, String> {
        if !self.meta.contains_key(&format!("frame.{i}.maps")) {
            return Ok(None);
        }
        let cls = read_cls(&self.dir, i)?;
        let listed = std::fs::metadata(self.dir.join(format!("frame-{i}.blocks"))).map_err(|e| format!("frame-{i}.blocks: {e}"))?.len() / FRAME_BLOCK_BYTES as u64;
        if cls.len() as u64 != listed {
            return Err(format!("cls-{i}.bin holds {} bytes, frame-{i}.blocks lists {listed} blocks", cls.len()));
        }
        Ok(Some(cls))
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
        Meta { screen: "title".into(), exe: "dsport.exe".into(), frames: vec![FrameMeta { flip: 7, display: Some((1920, 1080, 0, 0x4_1000_0000)), holes: vec![("target_contents".into(), 0x4_1000_0000)], gpu: vec![], cpuw: None, cpuv: None, nonres: vec![], gimg: None, ..Default::default() }] }.write(&dir).unwrap();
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
        let f = |c| FrameMeta { flip: 1, display: None, holes: vec![], gpu: vec![], cpuw: c, cpuv: None, nonres: vec![], gimg: None, ..Default::default() };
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
        let f = |c| FrameMeta { flip: 1, display: None, holes: vec![], gpu: vec![], cpuw: None, cpuv: c, nonres: vec![], gimg: None, ..Default::default() };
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

    #[test]
    fn stencil_layout_is_optional_and_belongs_to_each_saved_image_record() {
        let plain = "base=1000 vkformat=13 width=32 height=32 layers=1 levels=1 offset=0 bytes=1024 fnv=0000000000000000";
        assert_eq!(GimgRec::parse(plain).unwrap().stencil_layout, None);
        for layout in ["24,65536", "27,65536,20000,16384,24,true", "27,65536,20000,16384,24,false"] {
            let record = GimgRec::parse(&format!("{plain} stencil_layout={layout}")).unwrap();
            assert!(record.stencil_layout.is_some());
            assert!(record.text().ends_with(&format!(" stencil_layout={layout}")));
            assert_eq!(GimgRec::parse(&record.text()).unwrap(), record);
        }
        for bad in ["24", "24,65536,20000", "24,65536,20000,16384,24,maybe", "24,65536,20000,16384,24,true,0"] {
            assert!(GimgRec::parse(&format!("{plain} stencil_layout={bad}")).is_err());
        }
        assert!(GimgRec::parse(&format!("{plain} stencil_layout=24,65536 stencil_layout=27,65536")).is_err());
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
        let f = FrameMeta { flip: 1, display: None, holes: vec![], gpu: vec![], cpuw: None, cpuv: None, nonres: vec![], gimg: Some(m.clone()), ..Default::default() };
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
        let f = |g| FrameMeta { flip: 1, display: None, holes: vec![], gpu: vec![], cpuw: None, cpuv: None, nonres: vec![(0x1000, 0x3000)], gimg: g, ..Default::default() };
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
        let f = |g| FrameMeta { flip: 1, display: None, holes: vec![], gpu: vec![], cpuw: None, cpuv: None, nonres: vec![], gimg: g, ..Default::default() };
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
            indirect: None,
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

    /// `regs-<i>.bin` version 2 (piece cpbaseseed): the SET_BASE state of each queue. Every state of each field, a queue with none beside one with, the
    /// version 1 bytes unchanged when no queue records, an older file loading with the field not recorded, and every malformed field refused by name.
    #[test]
    fn regs_version_2_carries_the_set_base_state_and_version_1_files_load_as_not_recorded() {
        let plain = |k: u64| RegSeed { index_base: k, ctx: vec![1; 8], sh: vec![2; 4], uc: vec![3; 4], stack: vec![vec![4; 8]], ..Default::default() };
        // No queue records: version 1, byte for byte what an older tool wrote, and it loads with the field not recorded.
        let v1 = encode_regs(&[(crate::gpu::GFX, plain(1)), (0x50, plain(2))]);
        assert_eq!(&v1[..8], REGS_MAGIC);
        let back = decode_regs(&v1).unwrap();
        assert!(back.iter().all(|(_, s)| s.indirect.is_none()));
        // Every state of the three fields, a queue without next to one with.
        for g in [DataBase::Absent, DataBase::Set(0x4_0000_0008), DataBase::Unrecorded] {
            for c in [DataBase::Absent, DataBase::Set(0x4_0001_0000), DataBase::Unrecorded] {
                for unknown in 0u8..4 {
                    let with = RegSeed { indirect: Some(IndirectSeed { data_base: [g, c], unknown }), ..plain(3) };
                    let seeds = vec![(crate::gpu::GFX, with), (0x50, plain(4))];
                    let bytes = encode_regs(&seeds);
                    assert_eq!(&bytes[..8], REGS_MAGIC_V2);
                    assert_eq!(decode_regs(&bytes).unwrap(), seeds, "{g:?} {c:?} {unknown}");
                    assert!(decode_regs(&bytes[..bytes.len() - 1]).is_err());
                }
            }
        }
        // Malformed v2 fields. The first queue's block starts after magic, count and the 15 header words of `encode_regs`.
        let seeds = vec![(crate::gpu::GFX, RegSeed { indirect: Some(IndirectSeed { data_base: [DataBase::Set(0x4_0000_0000), DataBase::Absent], unknown: 1 }), ..plain(5) })];
        let good = encode_regs(&seeds);
        let at = 8 + 4 + 4 * 5 + 8 + 4 + 4 + 8 + 8 + 4 * 3 + 8 + 4;
        let word = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        assert_eq!((word(&good, at), word(&good, at + 4), word(&good, at + 8), word(&good, at + 28)), (1, 1, 0, 1), "layout: present, graphics tag, compute tag, mark");
        let set = |o: usize, v: u32| {
            let mut b = good.clone();
            b[o..o + 4].copy_from_slice(&v.to_le_bytes());
            b
        };
        for (o, v, what) in [(at, 2, "present flag"), (at + 4, 3, "state tag"), (at + 4, 0, "absent with an address"), (at + 28, 4, "mark bits"), (at + 12, 4, "base low bits")] {
            assert!(decode_regs(&set(o, v)).is_err(), "{what}");
        }
        // A queue that records nothing beside one that does (version 2): it decodes as not recorded; fields set on it are refused.
        let two = encode_regs(&[(crate::gpu::GFX, plain(8)), (0x51, RegSeed { indirect: Some(IndirectSeed::default()), ..plain(9) })]);
        assert_eq!(&two[..8], REGS_MAGIC_V2);
        let again = decode_regs(&two).unwrap();
        assert_eq!((again[0].1.indirect, again[1].1.indirect), (None, Some(IndirectSeed::default())));
        let mut dirty = two.clone();
        dirty[at + 4..at + 8].copy_from_slice(&2u32.to_le_bytes());
        assert!(decode_regs(&dirty).is_err(), "fields set on a queue that records none");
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

    fn bc_rec(vkformat: i32, w: u32, h: u32, layers: u32, levels: u32) -> SavedTexels {
        let (bw, bh, bb) = block_of(vkformat).unwrap();
        let units: u64 = (0..levels).map(|l| level_units(w, h, l, 1, bw, bh)).map(|(a, b, d)| a as u64 * b as u64 * d as u64).sum::<u64>() * layers as u64;
        SavedTexels { base: 0x4000_0000, vkformat, width: w, height: h, layers, depth: 1, levels, data: vec![0; (units * bb as u64) as usize] }
    }

    /// A block-compressed record holds each level as `ceil(w/4) x ceil(h/4)` blocks of the format's own size, and the byte sum is exact.
    #[test]
    fn a_block_compressed_record_is_counted_in_blocks_and_its_byte_sum_is_exact() {
        // BC7 2048x2048, 12 levels: 512x512, 256x256, ..., 1x1 blocks (the last level's 4x4 texels, then 2x2 and 1x1, are one block each).
        let r = bc_rec(145, 2048, 2048, 1, 12);
        assert_eq!(r.data.len(), 349_527 * 16);
        assert_eq!(r.data.len(), 5_592_432);
        assert_eq!(r.texel_bytes(), Some(16));
        assert_eq!(r.region(0, 0), Some((0, 2048, 2048)));
        assert_eq!(r.region(1, 0), Some((512 * 512 * 16, 1024, 1024)));
        assert_eq!(r.region(11, 0), Some((5_592_432 - 16, 1, 1)));
        assert_eq!(r.level_len(0), Some(512 * 512 * 16));
        // One byte more or less is not a record.
        let mut cut = r.clone();
        cut.data.pop();
        assert_eq!(cut.texel_bytes(), None);
        let mut long = r;
        long.data.push(0);
        assert_eq!(long.texel_bytes(), None);
        // A BC1 level of 2x2 texels is one 8-byte block; its region extent is the 2x2 texels (the edge of the subresource).
        let r = bc_rec(133, 2, 2, 1, 2);
        assert_eq!((r.data.len(), r.texel_bytes()), (16, Some(8)));
        assert_eq!((r.region(0, 0), r.region(1, 0), r.level_len(0)), (Some((0, 2, 2)), Some((8, 1, 1)), Some(8)));
        // Layers follow each other inside a level, levels are major.
        let r = bc_rec(139, 8, 8, 3, 2);
        assert_eq!((r.region(0, 1), r.region(1, 0), r.region(1, 2)), (Some((32, 8, 8)), Some((96, 4, 4)), Some((112, 4, 4))));
        assert_eq!((block_of(130), block_of(131), block_of(146), block_of(147)), (None, Some((4, 4, 8)), Some((4, 4, 16)), None));
        // The record's lines carry `src=` words and read back; a wrong word or count is refused.
        assert_eq!(parse_srcs(&srcs_text(0b10_01_00, 3), 3), Ok(0b10_01_00));
        assert_eq!(srcs_text(0b10_01_00, 3), "own,chain,tail");
        assert!(parse_srcs("own,chain", 3).is_err() && parse_srcs("own,chain,heap", 3).is_err());
    }

    #[test]
    fn a_block_edit_splices_blocks_into_one_level_and_marks_its_source() {
        let mut r = bc_rec(133, 8, 8, 1, 2);
        let mut srcs = 0u64;
        // A 2x2-block source (8 bytes a block) written into level 0 (2x2 blocks); level 1 is one block.
        let src: Vec<u8> = (0..4u8).flat_map(|b| [b + 1; 8]).collect();
        apply_block_edit(&mut r, &mut srcs, &BlockEdit { level: 0, layer: 0, src: &src, src_cols: 2, sx: 0, sy: 0, cols: 2, rows: 2, from: LevelSrc::Chain }).unwrap();
        assert_eq!(&r.data[..32], &src[..]);
        assert_eq!(srcs, 1);
        // One block taken from the middle of a larger source (a tail block's view) into level 1.
        let big: Vec<u8> = (0..16u8).flat_map(|b| [b + 10; 8]).collect();
        apply_block_edit(&mut r, &mut srcs, &BlockEdit { level: 1, layer: 0, src: &big, src_cols: 4, sx: 2, sy: 1, cols: 1, rows: 1, from: LevelSrc::Tail }).unwrap();
        assert_eq!(&r.data[32..40], &[16u8; 8]);
        assert_eq!(srcs, 1 | (2 << 2));
        assert_eq!(&r.data[..32], &src[..], "the other level is as it was");
        // A rectangle past the source, a missing level and a record of single texels are refused, nothing written.
        let before = r.data.clone();
        assert!(apply_block_edit(&mut r, &mut srcs, &BlockEdit { level: 0, layer: 0, src: &big, src_cols: 4, sx: 3, sy: 0, cols: 2, rows: 1, from: LevelSrc::Tail }).is_err());
        assert!(apply_block_edit(&mut r, &mut srcs, &BlockEdit { level: 5, layer: 0, src: &big, src_cols: 4, sx: 0, sy: 0, cols: 1, rows: 1, from: LevelSrc::Tail }).is_err());
        assert_eq!(r.data, before);
        let mut plain = SavedTexels { base: 1, vkformat: 37, width: 2, height: 2, layers: 1, depth: 1, levels: 1, data: vec![0; 16] };
        assert!(apply_block_edit(&mut plain, &mut srcs, &BlockEdit { level: 0, layer: 0, src: &big, src_cols: 4, sx: 0, sy: 0, cols: 1, rows: 1, from: LevelSrc::Tail }).is_err());
        assert!(!splice_units(&mut [0u8; 8], 1, 0, 0, &[0u8; 8], 1, 0, 0, 2, 1, 8), "a rectangle wider than its rows");
    }

    /// A block-compressed record through the file: the exact byte sum is checked, the `src=` words and the new lines read back.
    #[test]
    fn a_block_record_and_the_nfsave3_lines_round_trip() {
        let dir = scratch("bcrec");
        std::fs::create_dir_all(&dir).unwrap();
        let mut r = bc_rec(145, 16, 16, 1, 3);
        r.data.iter_mut().enumerate().for_each(|(i, b)| *b = (i % 253) as u8);
        let m = write_gimg_full(&dir, 0, &[r.clone()], &[None], &[Some(0b10_01_00)]).unwrap();
        assert_eq!(read_gimg(&dir, 0, &m).unwrap(), vec![r.clone()]);
        let f = FrameMeta {
            flip: 1,
            gimg: Some(m.clone()),
            metab: vec![(0x9000, 0x1000, "dcc"), (0xa000, 0x2000, "htile")],
            notes: vec![("gpu_image_levels_not_saved".into(), 0x1000, "levels 9..=11".into())],
            nonres: merge_spans(vec![(0x3000, 0x4000), (0x1000, 0x2000), (0x2000, 0x3000), (0x8000, 0x9000), (0x8800, 0x8900)]),
            cpur: Some((2, 5)),
            ..Default::default()
        };
        let text = Meta { screen: "s".into(), exe: "e".into(), frames: vec![f.clone()] }.render();
        assert!(text.starts_with("format=NFSAVE4\n"), "{text}");
        assert!(text.contains("src=own,chain,tail\n") && text.contains("metab.0.1=a000 2000 htile\n") && text.contains("note.0.0=gpu_image_levels_not_saved 1000 levels 9..=11\n"), "{text}");
        assert!(text.contains("nonres.0.0=1000 4000\n") && text.contains("nonres.0.1=8000 9000\n") && !text.contains("nonres.0.2"), "{text}");
        assert!(text.contains("frame.0.cpur=cpur-0.bin releases=2 versions=5\n"), "{text}");
        let kv: HashMap<String, String> = text.lines().filter_map(|l| l.split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect();
        assert_eq!(parse_gimg(0, &|k| kv.get(k).map(String::as_str)).unwrap(), Some(m.clone()));
        // A record that is a byte short of its blocks is refused with the exact-sum message.
        let path = dir.join("gimg-0.bin");
        let whole = std::fs::read(&path).unwrap();
        std::fs::write(&path, &whole[..whole.len() - 1]).unwrap();
        assert!(read_gimg(&dir, 0, &m).is_err());
        std::fs::write(&path, &whole).unwrap();
        let mut odd = m.clone();
        odd.recs[0].bytes -= 1;
        odd.recs[0].fnv = fnv1a64(&whole[..whole.len() - 1]);
        assert!(read_gimg(&dir, 0, &odd).unwrap_err().contains("exact sum of its blocks"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_wait_release_versions_round_trip_and_a_cut_file_is_refused() {
        let f = CpurFile {
            rels: vec![CpurRel { queue: 0, nth: 1, interval: 2, seq: 3, at: 0x4000, label: 0x5000, reference: 7 }, CpurRel { queue: 1, nth: 0, interval: 3, seq: 9, at: 0x4010, label: 0x5008, reference: 8 }],
            vers: vec![
                CpurVer { page: 0x1000, sub: 1, rel: 1, bytes: vec![1; CPUV_PAGE] },
                CpurVer { page: 0x1000, sub: 2, rel: 2, bytes: vec![2; CPUV_PAGE] },
                CpurVer { page: 0x3000, sub: 0, rel: 1, bytes: vec![3; CPUV_PAGE] },
            ],
        };
        let z = encode_cpur(&f);
        assert_eq!(decode_cpur(&z).unwrap(), f);
        assert_eq!(decode_cpur(&encode_cpur(&CpurFile::default())).unwrap(), CpurFile::default());
        // A cut deflate stream, a wrong magic, a count that does not fit, an unsorted pair and a release the file lacks are refused.
        assert!(decode_cpur(&z[..z.len() / 2]).is_err());
        let raw = miniz_oxide::inflate::decompress_to_vec(&z).unwrap();
        let re = |b: &[u8]| miniz_oxide::deflate::compress_to_vec(b, 1);
        assert!(decode_cpur(&re(&raw[..raw.len() - 1])).is_err());
        let mut bad = raw.clone();
        bad[0] = b'X';
        assert!(decode_cpur(&re(&bad)).is_err());
        let mut swapped = f.clone();
        swapped.vers.swap(0, 1);
        assert!(decode_cpur(&encode_cpur(&swapped)).is_err());
        let mut nowait = f.clone();
        nowait.vers[2].rel = 3;
        assert!(decode_cpur(&encode_cpur(&nowait)).is_err());
        let dir = scratch("cpur");
        std::fs::create_dir_all(&dir).unwrap();
        write_cpur(&dir, 2, &f).unwrap();
        assert_eq!(read_cpur(&dir, 2).unwrap(), f);
        assert!(read_cpur(&dir, 3).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The tail levels of partial blocks come from the GPU-written tail view only when it is newer than the image's last upload.
    #[test]
    fn partial_tail_levels_follow_the_write_generation_of_the_view_against_the_upload() {
        // BC1 16x16, 5 levels: the last three (4x4, 2x2, 1x1 texels) sit in the tail block; 2x2 and 1x1 are partial blocks.
        let levels: Vec<TailLevel> = vec![(2, 0, 0, 1, 1, false), (3, 1, 0, 1, 1, true), (4, 2, 0, 1, 1, true)];
        let upload_first = partial_tail_levels(&levels, 9, 5);
        assert_eq!(upload_first, vec![(3, 1, 0, 1, 1, true), (4, 2, 0, 1, 1, true)], "the view was written after the upload: taken");
        assert!(partial_tail_levels(&levels, 5, 9).is_empty(), "the upload is newer: the image's own bytes stand");
        assert!(partial_tail_levels(&levels, 7, 7).is_empty(), "the same generation is not newer");
        // Applied to a record: the taken level carries `src=tail`, the others stay `own`.
        let mut r = bc_rec(133, 16, 16, 1, 5);
        let mut srcs = 0u64;
        let tail_view: Vec<u8> = (0..8 * 4).map(|i| i as u8 + 1).collect();
        for l in &upload_first {
            apply_block_edit(&mut r, &mut srcs, &BlockEdit { level: l.0, layer: 0, src: &tail_view, src_cols: 4, sx: l.1, sy: l.2, cols: l.3, rows: l.4, from: LevelSrc::Tail }).unwrap();
        }
        assert_eq!(srcs_text(srcs, 5), "own,own,own,tail,tail");
        let (o3, _, _) = r.region(3, 0).unwrap();
        assert_eq!(&r.data[o3 as usize..o3 as usize + 8], &tail_view[8..16], "level 3's block is the tail view's block at (1, 0)");
    }

    #[test]
    fn merged_spans_are_the_same_addresses_in_fewer_lines() {
        assert_eq!(merge_spans(vec![(0x3000, 0x4000), (0x1000, 0x2000), (0x2000, 0x3000)]), vec![(0x1000, 0x4000)]);
        assert_eq!(merge_spans(vec![(0x5000, 0x6000), (0x1000, 0x3000), (0x2000, 0x2800), (0x4000, 0x4000)]), vec![(0x1000, 0x3000), (0x5000, 0x6000)]);
        assert_eq!(merge_spans(vec![]), vec![]);
        // A run of 50 000 one-page spans is one line.
        let pages: Vec<(u64, u64)> = (0..50_000u64).map(|p| (p * 0x1000, (p + 1) * 0x1000)).collect();
        assert_eq!(merge_spans(pages), vec![(0, 50_000 * 0x1000)]);
    }

    impl SaveReader {
        /// A reader of a directory with no meta.txt (store tests).
        fn open_for_test(dir: &Path) -> SaveReader {
            let raw = std::fs::read(dir.join("blocks.idx")).unwrap();
            let idx = raw.chunks_exact(IDX_BYTES).map(IdxRec::decode).map(|r| ((r.addr, r.hash), r)).collect();
            SaveReader { dir: dir.to_path_buf(), meta: HashMap::new(), idx }
        }
    }
    // ---- the kernel map table files ----

    #[test]
    fn nfsave4_round_trips_map_operations_and_plane_generations() {
        use ash::vk::ImageAspectFlags as Aspect;
        let start = crate::mem::GUEST_BASE;
        let end = start + (2 * crate::mem::PAGE);
        let operations = [
            MapOperation::Map { kind: VmaKind::Direct, prot: 0, physical: Some(0) },
            MapOperation::Map { kind: VmaKind::Reserved, prot: 0, physical: None },
            MapOperation::Map { kind: VmaKind::Flexible, prot: crate::mem::PROT_GPU_READ, physical: None },
            MapOperation::Map { kind: VmaKind::Module, prot: crate::mem::PROT_CPU_READ, physical: None },
            MapOperation::Map { kind: VmaKind::Internal, prot: crate::mem::PROT_CPU_WRITE, physical: None },
            MapOperation::ProtectBegin,
            MapOperation::Protect { prot: u32::MAX, end: start + crate::mem::PAGE },
            MapOperation::Protect { prot: 0, end },
            MapOperation::HostWrite,
            MapOperation::Unmap,
        ];
        let mapchg: Vec<_> = operations.into_iter().enumerate().map(|(i, operation)| MapChange {
            generation: i as u64 + 1, start, end, operation: Some(operation),
        }).collect();
        let map_planes = vec![
            MapPlane { generation: 0, image: start, aspect: Aspect::DEPTH.as_raw(), start, end: Some(end), change: PlaneChange::Hold },
            MapPlane { generation: 3, image: start, aspect: Aspect::STENCIL.as_raw(), start: end, end: None, change: PlaneChange::Register },
            MapPlane { generation: 7, image: start, aspect: Aspect::STENCIL.as_raw(), start: end, end: None, change: PlaneChange::Retire },
            MapPlane { generation: 8, image: start, aspect: Aspect::METADATA.as_raw(), start: end, end: None, change: PlaneChange::Register },
            MapPlane { generation: 10, image: start, aspect: Aspect::COLOR.as_raw(), start, end: Some(end), change: PlaneChange::Register },
        ];
        let frame = FrameMeta { flip: 1, mapchg: mapchg.clone(), map_planes: map_planes.clone(), ..Default::default() };
        let text = Meta { screen: "test".into(), exe: "test.exe".into(), frames: vec![frame] }.render();
        let loaded = super::super::file_host::Meta::parse(&text).unwrap();
        assert_eq!(loaded.format, FORMAT);
        assert_eq!(loaded.map_changes[0], mapchg);
        assert_eq!(loaded.map_planes[0], map_planes);
        assert_eq!(loaded.mapchg[0], mapchg.iter().copied().map(MapChange::range).collect::<Vec<_>>());
        for bad in [" map 5 0 -", " map 1 0 -", " map 2 0 0", " map 1 10 ffffffffffffffff",
            " protect 0 0", " unknown", " unmap extra"]
        {
            let record = format!("1 {start:x} {end:x}{bad}");
            assert!(parse_map_changes(0, &|key| (key == "mapchg.0.0").then_some(record.as_str())).is_err(), "{bad}");
        }
        for bad in ["1 1 0 1 2 register", "1 1 1 2 1 hold", "1 1 1 1 - unknown", "1 1 1 1 - retire extra"] {
            assert!(parse_map_planes(0, &|key| (key == "mapplane.0.0").then_some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn pre_nfsave4_loads_the_same_ranges_and_has_no_operation_or_plane_generation() {
        for format in [FORMAT_V1, FORMAT_V2, FORMAT_V3] {
            let text = format!("format={format}\nscreen=test\nexe=test.exe\nframes=1\nframe.0.flip=5\nmapchg.0.0=7 10000 14000\n");
            let loaded = super::super::file_host::Meta::parse(&text).unwrap();
            assert_eq!(loaded.mapchg[0], vec![(7, 0x10000, 0x14000)]);
            assert_eq!(loaded.map_changes[0], vec![MapChange { generation: 7, start: 0x10000, end: 0x14000, operation: None }]);
            assert!(loaded.map_planes[0].is_empty());
        }
    }

    fn rec(start: u64, size: u64, kind: VmaKind, prot: u32) -> MapRec {
        let flags = if prot & !PROT_KNOWN != 0 { MAP_FLAG_EXTRA_PROT } else { 0 };
        MapRec { start, size, phys: 0, prot, mtype: 0, kind: kind.code(), flags }
    }

    /// Every class of record round trips through `maps-<i>.bin` and its meta lines; the class byte holds the kernel's bits and kind.
    #[test]
    fn map_table_files_round_trip() {
        let (rw, gpu) = (crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE, crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE);
        let recs = vec![
            rec(0x4_0000_0000, 0x1_0000, VmaKind::Internal, rw),
            rec(0x8_0000_0000, 0x2_0000, VmaKind::Module, crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_EXEC),
            MapRec { phys: 0x1234_0000, mtype: 3, ..rec(0x10_0000_0000, 0x40_0000, VmaKind::Direct, rw | gpu) },
            rec(0x10_0040_0000, 0x4000, VmaKind::Flexible, gpu),
            rec(0x20_0000_0000, 0x10_0000_0000, VmaKind::Reserved, 0),
            MapRec { flags: MAP_FLAG_FILE, ..rec(0x30_0000_0000, 0x4000, VmaKind::Flexible, rw) },
            MapRec { flags: MAP_FLAG_HOST_HOLE, ..rec(0x40_0000_0000, 0x4000, VmaKind::Reserved, 0) },
            rec(0x50_0000_0000, 0x4000, VmaKind::Flexible, rw | 0x100),
        ];
        let dir = scratch("maps");
        std::fs::create_dir_all(&dir).unwrap();
        write_maps(&dir, 2, &recs).unwrap();
        assert_eq!(read_maps(&dir, 2).unwrap(), recs);
        write_maps(&dir, 3, &[]).unwrap();
        assert_eq!(read_maps(&dir, 3).unwrap(), vec![]);
        // The class byte: CPU read, write, exec, GPU read, GPU write, then the kind.
        assert_eq!(class_byte(VmaKind::Direct.code(), rw | gpu), 0b001_11011);
        assert_eq!(class_byte(VmaKind::Flexible.code(), gpu), 0b010_11000);
        assert_eq!(class_byte(VmaKind::Module.code(), crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_EXEC), 0b011_00101);
        assert_eq!(class_byte(VmaKind::Reserved.code(), 0), 0);
        assert_eq!(class_byte(VmaKind::Internal.code(), rw), 0b100_00011);
        assert!(class_byte_valid(class_byte(VmaKind::Internal.code(), rw | gpu | 0x100)) && class_byte_valid(CLS_UNMAPPED) && class_byte_valid(CLS_MIXED));
        assert!(!class_byte_valid(0b101_00000) && !class_byte_valid(0xFD));
        // The meta lines: render and parse back.
        let f = FrameMeta {
            flip: 1,
            maps: Some(MapsMeta { records: recs.len() as u64, gen0: 40, gen1: 43, changes_known: true }),
            prt: vec![(0, 0x10_0000_0000, 0xec_0000_0000), (2, 0x4000, 0x8000)],
            mapchg: vec![
                MapChange { generation: 41, start: 0x10_0000_0000, end: 0x10_0001_0000, operation: None },
                MapChange { generation: 43, start: 0x20_0000, end: 0x30_0000, operation: None },
            ],
            ..Default::default()
        };
        let text = Meta { screen: "t".into(), exe: "x.exe".into(), frames: vec![f.clone()] }.render();
        let kv: HashMap<&str, &str> = text.lines().filter_map(|l| l.split_once('=')).collect();
        assert_eq!(kv["frame.0.maps"], "maps-0.bin records=8 gen=40..43 changes_known=1 cls=cls-0.bin");
        assert_eq!(kv["prt.0.1"], "2 4000 8000");
        assert_eq!(kv["mapchg.0.1"], "43 200000 300000");
        assert_eq!(MapsMeta::parse(0, kv["frame.0.maps"]).unwrap(), f.maps.clone().unwrap());
        assert_eq!(parse_prt(0, &|k| kv.get(k).copied()).unwrap(), f.prt);
        assert_eq!(parse_map_changes(0, &|k| kv.get(k).copied()).unwrap(), f.mapchg);
        let none = Meta { screen: "t".into(), exe: "x.exe".into(), frames: vec![FrameMeta { flip: 1, ..Default::default() }] }.render();
        assert!(!none.contains("maps") && !none.contains("prt.") && !none.contains("mapchg"), "a frame with none names none: {none}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A cut, unsorted, overlapping, unknown-kind, bad-flag or padded maps file, a count the meta does not match, a class byte no
    /// writer makes, an aperture index 3 and a malformed maps line are refused.
    #[test]
    fn map_table_files_refuse_what_they_cannot_read() {
        let a = rec(0x1_0000, 0x1_0000, VmaKind::Flexible, 3);
        let b = rec(0x4_0000, 0x1_0000, VmaKind::Flexible, 3);
        let z = encode_maps(&[a, b]);
        assert!(decode_maps(&z).is_ok());
        let raw = |recs: &[MapRec]| miniz_oxide::inflate::decompress_to_vec(&encode_maps(recs)).unwrap();
        let deflate = |r: &[u8]| miniz_oxide::deflate::compress_to_vec(r, 3);
        assert!(decode_maps(&z[..z.len() - 3]).is_err(), "cut");
        let r = raw(&[a, b]);
        assert!(decode_maps(&deflate(&r[..r.len() - 1])).is_err(), "a record cut short");
        assert!(decode_maps(&encode_maps(&[b, a])).is_err(), "unsorted");
        assert!(decode_maps(&encode_maps(&[a, MapRec { start: 0x1_8000, ..b }])).is_err(), "overlapping");
        assert!(decode_maps(&encode_maps(&[MapRec { kind: 9, ..a }])).is_err(), "an unknown kind");
        assert!(decode_maps(&encode_maps(&[MapRec { flags: 0x10, ..a }])).is_err(), "an unknown flag bit");
        assert!(decode_maps(&encode_maps(&[MapRec { prot: 0x103, ..a }])).is_err(), "other protection bits not flagged");
        assert!(decode_maps(&encode_maps(&[MapRec { flags: MAP_FLAG_EXTRA_PROT, ..a }])).is_err(), "a flag the protection word does not show");
        assert!(decode_maps(&encode_maps(&[MapRec { size: 0, ..a }])).is_err(), "an empty record");
        assert!(decode_maps(&encode_maps(&[MapRec { start: u64::MAX - 1, ..a }])).is_err(), "an overflowing record");
        let mut padded = raw(&[a]);
        padded[39] = 1;
        assert!(decode_maps(&deflate(&padded)).is_err(), "padding");
        assert!(decode_maps(&[0xff, 0xff, 0xff]).is_err(), "not deflate");
        // The class bytes.
        let dir = scratch("maps-bad");
        std::fs::create_dir_all(&dir).unwrap();
        write_cls(&dir, 0, &[0x61, CLS_UNMAPPED, CLS_MIXED]).unwrap();
        assert_eq!(read_cls(&dir, 0).unwrap(), vec![0x61, CLS_UNMAPPED, CLS_MIXED]);
        write_cls(&dir, 1, &[0xA0]).unwrap();
        assert!(read_cls(&dir, 1).is_err(), "kind 5");
        assert!(read_cls(&dir, 7).is_err(), "a file that is not there");
        // The meta lines.
        let ok = "maps-0.bin records=3 gen=1..2 changes_known=0 cls=cls-0.bin";
        assert!(MapsMeta::parse(0, ok).is_ok());
        for bad in ["maps-1.bin records=3 gen=1..2 changes_known=0 cls=cls-0.bin", "maps-0.bin records=x gen=1..2 changes_known=0 cls=cls-0.bin", "maps-0.bin records=3 gen=2..1 changes_known=0 cls=cls-0.bin", "maps-0.bin records=3 gen=1..2 changes_known=2 cls=cls-0.bin", "maps-0.bin records=3 gen=1..2 changes_known=0 cls=cls-1.bin", "maps-0.bin records=3 gen=1..2 changes_known=0 cls=cls-0.bin extra", "maps-0.bin records=3 gen=1..2 changes_known=0"] {
            assert!(MapsMeta::parse(0, bad).is_err(), "{bad}");
        }
        let prt = |lines: &[&'static str]| {
            let kv: HashMap<String, &str> = lines.iter().enumerate().map(|(k, l)| (format!("prt.0.{k}"), *l)).collect();
            parse_prt(0, &|k| kv.get(k).copied())
        };
        assert_eq!(prt(&["0 4000 8000", "1 0 4000", "2 10000 4000"]).unwrap().len(), 3);
        assert!(prt(&["3 4000 8000"]).is_err(), "index 3");
        assert!(prt(&["0 4000 0"]).is_err(), "an aperture not set is not listed");
        assert!(prt(&["0 4000 8000", "0 4000 8000"]).is_err(), "an index twice");
        assert!(prt(&["0 zz 8000"]).is_err() && prt(&["0 4000"]).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `SaveReader::maps` and `block_classes`: a save with the lines reads them back; one without reads None (an old save unchanged);
    /// a count or length that disagrees with the meta or the block list is an error.
    #[test]
    fn save_reader_reads_the_map_table_and_old_saves_read_as_before() {
        let dir = scratch("maps-reader");
        let mut s = BlockStore::create(&dir).unwrap();
        let h = s.add(0x10_0000, &block(1, BLOCK as usize)).unwrap();
        s.flush().unwrap();
        write_frame_blocks(&dir, 0, &[(0x10_0000, h), (0x20_0000, h)]).unwrap();
        write_frame_blocks(&dir, 1, &[(0x10_0000, h)]).unwrap();
        let recs = vec![rec(0x10_0000, 0x1_0000, VmaKind::Direct, 0x33)];
        write_maps(&dir, 0, &recs).unwrap();
        write_cls(&dir, 0, &[class_byte(1, 0x33), CLS_UNMAPPED]).unwrap();
        let m = MapsMeta { records: 1, gen0: 5, gen1: 5, changes_known: true };
        let frames = vec![FrameMeta { flip: 1, maps: Some(m), ..Default::default() }, FrameMeta { flip: 2, ..Default::default() }];
        Meta { screen: "t".into(), exe: "x.exe".into(), frames }.write(&dir).unwrap();
        let r = SaveReader::open(&dir).unwrap();
        assert_eq!(r.maps(0).unwrap(), Some(recs.clone()));
        assert_eq!(r.block_classes(0).unwrap(), Some(vec![0x3B, CLS_UNMAPPED]));
        assert_eq!((r.maps(1).unwrap(), r.block_classes(1).unwrap()), (None, None), "no line: None, as an old save reads");
        // Another count in the meta, and a class file of the wrong length.
        let text = std::fs::read_to_string(dir.join("meta.txt")).unwrap();
        std::fs::write(dir.join("meta.txt"), text.replace("records=1", "records=2")).unwrap();
        assert!(SaveReader::open(&dir).unwrap().maps(0).is_err());
        std::fs::write(dir.join("meta.txt"), &text).unwrap();
        write_cls(&dir, 0, &[0x61]).unwrap();
        assert!(SaveReader::open(&dir).unwrap().block_classes(0).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---- the hold pages and the GPU write ranges ----

    /// `cpuh-<i>.pages` and `gpuw-<i>.ranges` round trip with their meta lines; the writer's lists are sorted, distinct and merged; the
    /// reader returns them, and a save without the lines (an old save, or a frame that names none) reads None.
    #[test]
    fn hold_pages_and_gpu_ranges_round_trip() {
        // Pages: rounded down to their 4 KiB page, sorted, distinct.
        assert_eq!(normalise_pages(&[0x3123, 0x1000, 0x1FFF, 0x3000, 0x2000]), vec![0x1000, 0x2000, 0x3000]);
        assert!(normalise_pages(&[]).is_empty());
        // Ranges: (start, length), empties dropped, overlapping and touching merged, a range past the top ends at the top.
        assert_eq!(merge_ranges(&[(0x5000, 0x1000), (0x1000, 0x1000), (0x1800, 0x1000), (0x2800, 0), (0x6000, 0x400), (0x9000, 0x10)]), vec![(0x1000, 0x2800), (0x5000, 0x6400), (0x9000, 0x9010)]);
        assert_eq!(merge_ranges(&[(u64::MAX - 8, 100), (0x10, 0x10)]), vec![(0x10, 0x20), (u64::MAX - 8, u64::MAX)]);
        assert!(merge_ranges(&[(0x10, 0)]).is_empty());
        let dir = scratch("hold-gpuw");
        let mut s = BlockStore::create(&dir).unwrap();
        let h = s.add(0x10_0000, &block(1, BLOCK as usize)).unwrap();
        s.flush().unwrap();
        for i in 0..3 {
            write_frame_blocks(&dir, i, &[(0x10_0000, h)]).unwrap();
        }
        let pages = normalise_pages(&[0x7_0000, 0x7_1000, 0x20_0000, 0x7_0010]);
        let ranges = merge_ranges(&[(0x10_0000, 0x2_0000), (0x11_0000, 0x2_0000), (0x40_0000, 0x40)]);
        write_cpuh_pages(&dir, 0, &pages).unwrap();
        write_gpuw_ranges(&dir, 0, &ranges).unwrap();
        // Frame 1 has an empty list of each: a list that is empty is a list (nothing was found), not an absent one.
        write_cpuh_pages(&dir, 1, &[]).unwrap();
        write_gpuw_ranges(&dir, 1, &[]).unwrap();
        assert_eq!(read_cpuh_pages(&dir, 0).unwrap(), pages);
        assert_eq!(read_gpuw_ranges(&dir, 0).unwrap(), ranges);
        let total: u64 = ranges.iter().map(|r| r.1 - r.0).sum();
        let f = |cpuh, gpuw| FrameMeta { flip: 1, cpuh, gpuw, ..Default::default() };
        let frames = vec![f(Some(pages.len() as u64), Some((ranges.len() as u64, total))), f(Some(0), Some((0, 0))), f(None, None)];
        let meta = Meta { screen: "t".into(), exe: "x.exe".into(), frames };
        let text = meta.render();
        let kv: HashMap<&str, &str> = text.lines().filter_map(|l| l.split_once('=')).collect();
        assert_eq!(kv["frame.0.cpuh"], "cpuh-0.pages pages=3");
        assert_eq!(kv["frame.0.gpuw"], format!("gpuw-0.ranges ranges=2 bytes={total}"));
        assert_eq!(parse_cpuh(0, kv["frame.0.cpuh"]).unwrap(), 3);
        assert_eq!(parse_gpuw(0, kv["frame.0.gpuw"]).unwrap(), (2, total));
        assert!(!text.contains("frame.2.cpuh") && !text.contains("frame.2.gpuw"), "a frame with none names none: {text}");
        meta.write(&dir).unwrap();
        let r = SaveReader::open(&dir).unwrap();
        assert_eq!(r.cpu_hold_pages(0).unwrap(), Some(pages.clone()));
        assert_eq!(r.gpu_writes(0).unwrap(), Some(ranges.clone()));
        assert_eq!((r.cpu_hold_pages(1).unwrap(), r.gpu_writes(1).unwrap()), (Some(vec![]), Some(vec![])));
        assert_eq!((r.cpu_hold_pages(2).unwrap(), r.gpu_writes(2).unwrap()), (None, None), "no line: None, as an old save reads");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A cut, unaligned, unsorted, duplicated, empty, reversed, overlapping or touching list, a count or byte total the meta does not
    /// match, a missing file the meta names, and a malformed meta line are refused by name.
    #[test]
    fn hold_pages_and_gpu_ranges_refuse_what_they_cannot_read() {
        let dir = scratch("hold-gpuw-bad");
        std::fs::create_dir_all(&dir).unwrap();
        let le = |v: &[u64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        // Pages.
        std::fs::write(dir.join("cpuh-0.pages"), le(&[0x1000, 0x2000])).unwrap();
        assert_eq!(read_cpuh_pages(&dir, 0).unwrap(), vec![0x1000, 0x2000]);
        let mut cut = le(&[0x1000, 0x2000]);
        cut.pop();
        for (name, raw, why) in [("cut", cut, "truncated"), ("unaligned", le(&[0x1000, 0x2010]), "aligned"), ("unsorted", le(&[0x2000, 0x1000]), "strictly increasing"), ("duplicate", le(&[0x1000, 0x1000]), "strictly increasing")] {
            std::fs::write(dir.join("cpuh-1.pages"), raw).unwrap();
            let e = read_cpuh_pages(&dir, 1).unwrap_err();
            assert!(e.contains("cpuh-1.pages") && e.contains(why), "{name}: {e}");
        }
        assert!(read_cpuh_pages(&dir, 9).is_err(), "a file that is not there");
        assert!(check_cpuh(0, &[0x1000], 2).is_err() && check_cpuh(0, &[0x1000], 1).is_ok());
        // Ranges.
        std::fs::write(dir.join("gpuw-0.ranges"), le(&[0x1000, 0x2000, 0x3000, 0x4000])).unwrap();
        assert_eq!(read_gpuw_ranges(&dir, 0).unwrap(), vec![(0x1000, 0x2000), (0x3000, 0x4000)]);
        let mut cut = le(&[0x1000, 0x2000]);
        cut.truncate(15);
        for (name, raw, why) in [
            ("cut", cut, "truncated"),
            ("empty", le(&[0x1000, 0x1000]), "empty or reversed"),
            ("reversed", le(&[0x2000, 0x1000]), "empty or reversed"),
            ("unsorted", le(&[0x3000, 0x4000, 0x1000, 0x2000]), "not after"),
            ("overlapping", le(&[0x1000, 0x3000, 0x2000, 0x4000]), "not after"),
            ("touching", le(&[0x1000, 0x2000, 0x2000, 0x3000]), "not after"),
        ] {
            std::fs::write(dir.join("gpuw-1.ranges"), raw).unwrap();
            let e = read_gpuw_ranges(&dir, 1).unwrap_err();
            assert!(e.contains("gpuw-1.ranges") && e.contains(why), "{name}: {e}");
        }
        assert!(read_gpuw_ranges(&dir, 9).is_err(), "a file that is not there");
        assert!(check_gpuw(0, &[(0x1000, 0x2000)], (2, 0x1000)).is_err() && check_gpuw(0, &[(0x1000, 0x2000)], (1, 0x2000)).is_err() && check_gpuw(0, &[(0x1000, 0x2000)], (1, 0x1000)).is_ok());
        // The meta lines.
        assert_eq!(parse_cpuh(2, "cpuh-2.pages pages=7").unwrap(), 7);
        for bad in ["cpuh-1.pages pages=7", "cpuh-2.pages pages=x", "cpuh-2.pages", "cpuh-2.pages pages=7 extra", "pages=7"] {
            assert!(parse_cpuh(2, bad).is_err(), "{bad}");
        }
        assert_eq!(parse_gpuw(2, "gpuw-2.ranges ranges=3 bytes=64").unwrap(), (3, 64));
        for bad in ["gpuw-1.ranges ranges=3 bytes=64", "gpuw-2.ranges ranges=3", "gpuw-2.ranges bytes=64 ranges=3", "gpuw-2.ranges ranges=3 bytes=-1", "gpuw-2.ranges ranges=3 bytes=64 extra"] {
            assert!(parse_gpuw(2, bad).is_err(), "{bad}");
        }
        // A reader on a save whose meta names a count the file does not hold, or a file that is missing.
        let mut s = BlockStore::create(&dir).unwrap();
        let h = s.add(0x10_0000, &block(1, BLOCK as usize)).unwrap();
        s.flush().unwrap();
        write_frame_blocks(&dir, 0, &[(0x10_0000, h)]).unwrap();
        let meta = |c: u64, g: (u64, u64)| Meta { screen: "t".into(), exe: "x.exe".into(), frames: vec![FrameMeta { flip: 1, cpuh: Some(c), gpuw: Some(g), ..Default::default() }] };
        meta(3, (2, 0x2000)).write(&dir).unwrap();
        let r = SaveReader::open(&dir).unwrap();
        assert!(r.cpu_hold_pages(0).unwrap_err().contains("meta.txt says 3"));
        assert!(r.gpu_writes(0).is_ok());
        meta(2, (2, 0x2001)).write(&dir).unwrap();
        assert!(SaveReader::open(&dir).unwrap().gpu_writes(0).unwrap_err().contains("meta.txt says 2 and 8193"));
        std::fs::remove_file(dir.join("cpuh-0.pages")).unwrap();
        assert!(SaveReader::open(&dir).unwrap().cpu_hold_pages(0).is_err(), "a named file that is missing is not an empty list");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
