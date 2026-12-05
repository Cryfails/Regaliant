//! The saved-frame format NFSAVE1 (the contract between the save tool and the replay): a directory
//! holding a run of frames from one screen.
//!
//! - `meta.txt`: UTF-8 `key=value` lines: `format=NFSAVE1`, `screen=`, `exe=`, `frames=<count>`, then per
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
//! - `picture-<i>.png`: the old core's presented picture of frame i.
//!
//! Replay rule: a read of guest memory not covered by `frame-<i>.blocks` is a hole named `unsaved_read`
//! with its address, never zero-filled silently; writes go to a per-run overlay dropped at the next run.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

pub const FORMAT: &str = "NFSAVE1";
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

/// Writes `frame-<i>.blocks`.
pub fn write_frame_blocks(dir: &Path, i: usize, blocks: &[(u64, u64)]) -> std::io::Result<()> {
    let mut out = Vec::with_capacity(blocks.len() * FRAME_BLOCK_BYTES);
    for (a, h) in blocks {
        out.extend_from_slice(&a.to_le_bytes());
        out.extend_from_slice(&h.to_le_bytes());
    }
    std::fs::write(dir.join(format!("frame-{i}.blocks")), out)
}

/// What one frame adds to `meta.txt`.
#[derive(Clone, Debug, Default)]
pub struct FrameMeta {
    pub flip: u64,
    /// (width, height, pixel format code, address) of the frame's last flip.
    pub display: Option<(u32, u32, u64, u64)>,
    /// Named holes: (name, address).
    pub holes: Vec<(String, u64)>,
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
            for (k, (name, a)) in f.holes.iter().enumerate() {
                s.push_str(&format!("hole.{i}.{k}={name} {a:x}\n"));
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
        if meta.get("format").map(String::as_str) != Some(FORMAT) {
            return Err("not an NFSAVE1 save".into());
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
        Meta { screen: "title".into(), exe: "dsport.exe".into(), frames: vec![FrameMeta { flip: 7, display: Some((1920, 1080, 0, 0x4_1000_0000)), holes: vec![("target_contents".into(), 0x4_1000_0000)] }] }.write(&dir).unwrap();
        let r = SaveReader::open(&dir).unwrap();
        assert_eq!(r.frames(), 1);
        assert_eq!(r.meta["screen"], "title");
        assert_eq!(r.meta["frame.0.flip"], "7");
        assert_eq!(r.meta["frame.0.display"], "1920x1080:0:410000000");
        assert_eq!(r.meta["hole.0.0"], "target_contents 410000000");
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
