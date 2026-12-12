//! The saved-frame host: guest memory served from an NFSAVE1 or NFSAVE2 save, for the no-game replay.
//!
//! A save is a directory (see `Save`): `meta.txt`, one `cmd-<i>.nftrace` per frame (the commands, the existing
//! trace format), `blocks.bin` (deflated 64 KiB blocks), `blocks.idx` (where each block is, by hash), one
//! `frame-<i>.blocks` per frame (which blocks that frame's replay needs, as they were at the frame's start) and
//! `picture-<i>.png` (the old core's picture, a hint only).
//!
//! `FileHost` is the reader's `Host` over one frame of a save:
//! - Reads come from the frame's own blocks, inflated the first time a block is touched (and kept, so a loop of
//!   runs does not inflate again), or from what the replay itself wrote, byte by byte. Both live in one table of
//!   64 KiB blocks (`saved_mem`) and are read by pointer: no lock, no allocation and no byte loop on a read whose
//!   bytes are all known, and `view` hands the reader a command buffer or a register table in place.
//! - A read of any byte that is in neither is a hole, never a silent zero: it is named `unsaved_read` with the
//!   address (`block_missing` and `block_unreadable` when the frame lists a block the save does not hold or whose
//!   bytes do not check), counted per 64 KiB range and printed once per range (`Hole`). The read returns zero so
//!   the reader goes on, but the hole stays on the list: the replay's result is only as whole as that list is empty.
//! - Writes go to the block's memory, never to the saved file. `reset` puts the blocks back as the frame started and
//!   drops the holes and the counters at the start of a run.
//!
//! No guest memory is mapped: every address inside the guest's range is "valid" and "mapped" (the replay cannot
//! know more); what the stream really reads decides what is a hole.

use super::effects::{FlipInfo, Host, Words};
use super::saved_mem::{BLOCK_MASK, Blk, SavedMem};
use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// The save format's version tag (`format=` in meta.txt): NFSAVE2 adds `regs-<i>.bin`. NFSAVE1 is still read: its
/// frames replay with empty registers and the named hole `regs_not_saved`.
pub use super::savefmt::{FORMAT, FORMAT_V1, FORMAT_V2, FORMAT_V3};
/// A block is guest memory at an address aligned to this, this long (shorter only at the end of a mapping).
pub const BLOCK_BYTES: u64 = super::saved_mem::BLOCK as u64;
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
    /// Per frame: the count of page versions `cpuv-<i>.bin` holds (`frame.<i>.cpuv=cpuv-<i>.bin versions=<n>`); `None`: the
    /// save has no such file for the frame.
    pub cpuv: Vec<Option<u64>>,
    /// Per frame: the GPU image texels `gimg-<i>.bin` holds (`frame.<i>.gimg=...` and its `gimg.<i>.<k>` lines); `None`: the
    /// save has no such file for the frame.
    pub gimg: Vec<Option<super::savefmt::GimgMeta>>,
    saved_plane_sources: Vec<Vec<SavedPlaneSource>>,
    /// Per frame: the spans of texture memory that were not mapped and lie in a PRT aperture (`nonres.<i>.<k>=<start hex> <end hex>`):
    /// non-resident pages (a fetch of one gets the device's value for a non-resident region, Vulkan `residencyNonResidentStrict`: "as if the
    /// resource was populated with 0"; counted `prt_nonresident_device_value`, owner G391).
    pub nonres: Vec<Vec<(u64, u64)>>,
    /// Per frame: the metadata surfaces of its targets (`metab.<i>.<k>=<meta hex> <surface hex> dcc|htile`), NFSAVE3.
    pub metab: Vec<Vec<(u64, u64, String)>>,
    /// Per frame: why named holes are named (`note.<i>.<k>=<name> <address hex> <text>`), NFSAVE3.
    pub notes: Vec<Vec<(String, u64, String)>>,
    /// Per frame: the wait-release versions `cpur-<i>.bin` holds (`frame.<i>.cpur=cpur-<i>.bin releases=<n> versions=<m>`),
    /// NFSAVE3; `None`: no such file for the frame.
    pub cpur: Vec<Option<(u64, u64)>>,
    /// Per frame: the page count of `cpuh-<i>.pages` (`frame.<i>.cpuh=cpuh-<i>.pages pages=<n>`); `None`: the save has none for the frame.
    pub cpuh: Vec<Option<u64>>,
    /// Per frame: the (ranges, bytes) of `gpuw-<i>.ranges` (`frame.<i>.gpuw=gpuw-<i>.ranges ranges=<n> bytes=<b>`); `None`: none.
    pub gpuw: Vec<Option<(u64, u64)>>,
    /// Per frame: the kernel map table `maps-<i>.bin` and block classes `cls-<i>.bin` (`frame.<i>.maps=...`); `None`: the save
    /// has none for the frame (a save from before the writer took them).
    pub maps: Vec<Option<super::savefmt::MapsMeta>>,
    /// Per frame: the PRT apertures the title had set at the hold (`prt.<i>.<k>=<index 0..=2> <base hex> <size hex>`).
    pub prt: Vec<Vec<(u32, u64, u64)>>,
    /// Per frame: the mapping changes between the hold and the frame's end (`mapchg.<i>.<k>=<generation> <start hex> <end hex>`).
    pub mapchg: Vec<Vec<(u64, u64, u64)>>,
    pub map_changes: Vec<Vec<crate::mem::MapChange>>,
    pub map_planes: Vec<Vec<super::savefmt::MapPlane>>,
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
    pub(super) fn sparse_map_evidence(&self, frames: &[usize]) -> SparseMapEvidence {
        use crate::mem::MapOperation;
        let mut ranges = super::issue::arena::RangeSet::default();
        let mut host_writes = super::issue::arena::RangeSet::default();
        let mut previous: Option<usize> = None;
        for &frame in frames {
            let Some(meta) = self.maps[frame].as_ref().filter(|meta| meta.changes_known) else {
                return SparseMapEvidence::Incomplete;
            };
            if let Some(prev) = previous {
                let prev_meta = self.maps[prev].as_ref().expect("previous frame was checked");
                if prev_meta.gen1 != meta.gen0 || self.prt[prev] != self.prt[frame] {
                    return SparseMapEvidence::Incomplete;
                }
            }
            let mut generation = meta.gen0;
            for change in &self.map_changes[frame] {
                if generation.checked_add(1) != Some(change.generation) {
                    return SparseMapEvidence::Incomplete;
                }
                generation = change.generation;
                // mem::MapOperation preserves mappings on a HostWrite. A
                // depth remap can still need backing evidence for a touched plane.
                let affected = if change.operation == Some(MapOperation::HostWrite) { &mut host_writes } else { &mut ranges };
                affected.add(change.start, change.end);
            }
            if generation != meta.gen1 {
                return SparseMapEvidence::Incomplete;
            }
            previous = Some(frame);
        }
        SparseMapEvidence::Complete { ranges, host_writes }
    }

    pub fn parse(text: &str) -> Result<Meta, String> {
        let mut kv: HashMap<&str, &str> = HashMap::new();
        for line in text.lines() {
            let line = line.trim_end_matches('\r');
            if line.trim().is_empty() {
                continue;
            }
            let (k, v) = line.split_once('=').ok_or_else(|| format!("meta.txt: line without '=': {line:?}"))?;
            if kv.insert(k.trim(), v.trim()).is_some() && k.trim().starts_with("gimg.") {
                return Err(format!("meta.txt: duplicate {}", k.trim()));
            }
        }
        let get = |k: &str| kv.get(k).copied().ok_or_else(|| format!("meta.txt: missing {k}"));
        let format = get("format")?;
        if !matches!(format, FORMAT | FORMAT_V3 | FORMAT_V2 | FORMAT_V1) {
            return Err(format!("meta.txt: format={format}, this tool reads {FORMAT_V1}, {FORMAT_V2}, {FORMAT_V3} and {FORMAT}"));
        }
        let frames: usize = get("frames")?.parse().map_err(|_| "meta.txt: frames is not a number".to_string())?;
        let mut flip = Vec::new();
        let mut display = Vec::new();
        let mut holes = Vec::new();
        let mut cpuv = Vec::new();
        let mut gimg = Vec::new();
        let mut saved_plane_sources = Vec::new();
        let mut nonres = Vec::new();
        let (mut metab, mut notes, mut cpur) = (Vec::new(), Vec::new(), Vec::new());
        let (mut maps, mut prt, mut mapchg) = (Vec::new(), Vec::new(), Vec::new());
        let (mut map_changes, mut map_planes) = (Vec::new(), Vec::new());
        let (mut cpuh, mut gpuw) = (Vec::new(), Vec::new());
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
            cpuv.push(match kv.get(format!("frame.{i}.cpuv").as_str()).copied() {
                None => None,
                Some(v) => {
                    let n = v.split_whitespace().find_map(|t| t.strip_prefix("versions=")).and_then(|n| n.parse().ok());
                    Some(n.ok_or_else(|| format!("meta.txt: frame.{i}.cpuv={v:?} is not cpuv-<i>.bin versions=<count>"))?)
                }
            });
            cpur.push(match kv.get(format!("frame.{i}.cpur").as_str()).copied() {
                None => None,
                Some(v) => {
                    let bad = || format!("meta.txt: frame.{i}.cpur={v:?} is not cpur-<i>.bin releases=<count> versions=<count>");
                    let field = |p: &str| v.split_whitespace().find_map(|t| t.strip_prefix(p)).and_then(|n| n.parse::<u64>().ok());
                    Some((field("releases=").ok_or_else(bad)?, field("versions=").ok_or_else(bad)?))
                }
            });
            cpuh.push(match kv.get(format!("frame.{i}.cpuh").as_str()).copied() {
                None => None,
                Some(v) => Some(super::savefmt::parse_cpuh(i, v)?),
            });
            gpuw.push(match kv.get(format!("frame.{i}.gpuw").as_str()).copied() {
                None => None,
                Some(v) => Some(super::savefmt::parse_gpuw(i, v)?),
            });
            maps.push(match kv.get(format!("frame.{i}.maps").as_str()).copied() {
                None => None,
                Some(v) => Some(super::savefmt::MapsMeta::parse(i, v)?),
            });
            prt.push(super::savefmt::parse_prt(i, &|k| kv.get(k).copied())?);
            let changes = super::savefmt::parse_map_changes(i, &|k| kv.get(k).copied())?;
            mapchg.push(changes.iter().copied().map(crate::mem::MapChange::range).collect());
            map_changes.push(changes);
            map_planes.push(super::savefmt::parse_map_planes(i, &|k| kv.get(k).copied())?);
            let g = super::savefmt::parse_gimg(i, &|k| kv.get(k).copied())?;
            let sources = (0..g.as_ref().map_or(0, |m| m.recs.len())).map(|k| {
                let line = kv[format!("gimg.{i}.{k}").as_str()];
                Ok(SavedPlaneSource {
                    depth: super::savefmt::parse_saved_depth(line)?,
                    producer: super::savefmt::parse_saved_db_producer(line)?,
                })
            }).collect::<Result<Vec<_>, String>>()?;
            saved_plane_sources.push(sources);
            let mut hs = Vec::new();
            for k in 0.. {
                let Some(v) = kv.get(format!("hole.{i}.{k}").as_str()) else { break };
                let (name, addr) = v.split_once(' ').ok_or_else(|| format!("meta.txt: hole.{i}.{k}={v:?} is not <name> <address hex>"))?;
                hs.push((name.trim().to_string(), parse_hex(addr).ok_or_else(|| format!("meta.txt: hole.{i}.{k}={v:?} has a bad address"))?));
            }
            // What the device holds and the save has the texels of (`gpu.<i>.<k>`): the reader names it as the save named it
            // before it held the texels, so a surface the texels do not fit is refused as it was.
            for k in 0.. {
                let Some(v) = kv.get(format!("gpu.{i}.{k}").as_str()) else { break };
                let (name, addr) = v.split_once(' ').ok_or_else(|| format!("meta.txt: gpu.{i}.{k}={v:?} is not <name> <address hex>"))?;
                hs.push((name.trim().to_string(), parse_hex(addr).ok_or_else(|| format!("meta.txt: gpu.{i}.{k}={v:?} has a bad address"))?));
            }
            // The device's image at a base the frame's file holds the texels of is GPU contents there: where no line names it, the
            // frame names it `gpu_image_contents` (the guest bytes at the base are not its contents, the texels in `gimg-<i>.bin`
            // are). A save written before the `gpu.<i>.<k>` lines, or one that lost them, reads the same.
            // (NFSAVE3 names every image it covers itself, in its `gpu.<i>.<k>` lines: nothing is added for a record.)
            if let Some(g) = g.as_ref().filter(|_| matches!(format, FORMAT_V1 | FORMAT_V2)) {
                for r in &g.recs {
                    if r.base != 0 && !hs.iter().any(|(n, a)| *a == r.base && matches!(n.as_str(), "gpu_image_contents" | "target_contents" | "target_depth" | "target_stencil")) {
                        hs.push(("gpu_image_contents".to_string(), r.base));
                    }
                }
            }
            gimg.push(g);
            holes.push(hs);
            let mut spans = Vec::new();
            for k in 0.. {
                let Some(v) = kv.get(format!("nonres.{i}.{k}").as_str()) else { break };
                let bad = || format!("meta.txt: nonres.{i}.{k}={v:?} is not <start hex> <end hex>");
                let (lo, hi) = v.split_once(' ').ok_or_else(bad)?;
                let (lo, hi) = (parse_hex(lo).ok_or_else(bad)?, parse_hex(hi).ok_or_else(bad)?);
                if lo >= hi {
                    return Err(bad());
                }
                spans.push((lo, hi));
            }
            nonres.push(spans);
            let mut mb = Vec::new();
            for k in 0.. {
                let Some(v) = kv.get(format!("metab.{i}.{k}").as_str()) else { break };
                let bad = || format!("meta.txt: metab.{i}.{k}={v:?} is not <meta hex> <surface hex> dcc|htile");
                let mut p = v.split_whitespace();
                let (m, sfc, kind) = (p.next().ok_or_else(bad)?, p.next().ok_or_else(bad)?, p.next().ok_or_else(bad)?);
                if p.next().is_some() || !matches!(kind, "dcc" | "htile") {
                    return Err(bad());
                }
                mb.push((parse_hex(m).ok_or_else(bad)?, parse_hex(sfc).ok_or_else(bad)?, kind.to_string()));
            }
            metab.push(mb);
            let mut ns = Vec::new();
            for k in 0.. {
                let Some(v) = kv.get(format!("note.{i}.{k}").as_str()) else { break };
                let bad = || format!("meta.txt: note.{i}.{k}={v:?} is not <name> <address hex> <text>");
                let mut p = v.splitn(3, ' ');
                let (name, addr, text) = (p.next().ok_or_else(bad)?, p.next().ok_or_else(bad)?, p.next().unwrap_or(""));
                ns.push((name.to_string(), parse_hex(addr).ok_or_else(bad)?, text.to_string()));
            }
            notes.push(ns);
        }
        Ok(Meta { format: format.to_string(), screen: get("screen")?.to_string(), exe: get("exe")?.to_string(), frames, flip, display, holes, cpuv, gimg, saved_plane_sources, nonres, metab, notes, cpur, cpuh, gpuw, maps, prt, mapchg, map_changes, map_planes })
    }

    /// The offline census needs only the record header to verify which DB
    /// producer layout it names, even for a multi-gigabyte packed image file.
    pub(super) fn saved_plane_layouts(
        &self, frame: usize, record: usize,
        db: Option<Result<super::images::depth_layout::SavedDbTarget, &'static str>>,
    ) -> super::savefmt::SavedPlaneLayouts {
        let source = self.saved_plane_sources[frame][record];
        let image = &self.gimg[frame].as_ref().unwrap().recs[record];
        let evidence = super::savefmt::SavedPlaneLayouts {
            depth: source.depth, stencil: image.stencil_layout, ..Default::default()
        };
        match source.producer {
            Some(producer) => super::images::depth_layout::saved_gimg_db_evidence(db, image, producer, evidence),
            None => evidence,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SavedPlaneSource {
    depth: Option<super::savefmt::SavedDepthLayout>,
    producer: Option<super::savefmt::SavedDbProducer>,
}

// ---------------------------------------------------------------------------------------------
// The save on disk
// ---------------------------------------------------------------------------------------------

/// What loading the save costs: the files it read, their bytes, the wall time in those reads, and the blocks' inflating and
/// hashing (the replay prints one line from it, `replay_cli`). Per file and per block, never per command: one clock read and
/// three relaxed adds each.
pub(super) mod load {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::time::Instant;

    static FILES: AtomicU64 = AtomicU64::new(0);
    static BYTES: AtomicU64 = AtomicU64::new(0);
    static READ_NS: AtomicU64 = AtomicU64::new(0);
    static INFLATE_NS: AtomicU64 = AtomicU64::new(0);

    /// A whole save file, counted.
    pub fn read(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
        let t = Instant::now();
        let r = std::fs::read(path);
        READ_NS.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        FILES.fetch_add(1, Relaxed);
        if let Ok(b) = &r {
            BYTES.fetch_add(b.len() as u64, Relaxed);
        }
        r
    }

    /// One block's compressed bytes read from `blocks.bin` and the inflate and hash check after it (`read_ns` the read alone).
    pub fn block(clen: u64, read_ns: u64, total_ns: u64) {
        BYTES.fetch_add(clen, Relaxed);
        READ_NS.fetch_add(read_ns, Relaxed);
        INFLATE_NS.fetch_add(total_ns.saturating_sub(read_ns), Relaxed);
    }

    /// (files, bytes, seconds in file reads, seconds inflating and hashing blocks).
    pub fn totals() -> (u64, u64, f64, f64) {
        (FILES.load(Relaxed), BYTES.load(Relaxed), READ_NS.load(Relaxed) as f64 * 1e-9, INFLATE_NS.load(Relaxed) as f64 * 1e-9)
    }
}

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

/// The threads that inflate blocks together: the machine's, up to 8 (a block inflates and checks by itself).
pub(super) fn inflate_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).clamp(1, 8)
}

/// The graphics WAIT_REG_MEM packets the frozen save build's Agc writer made with its wait argument in the operation field.
///
/// The saves come only from the old-core build whose `sceAgcDcbWaitRegMem` wrote its argument to bits 7:6 of the control word
/// (`control = func & 7 | 1 << 4 | (argument & 3) << 6 | cache_policy << 25`, bits 9:8 always 0; the compute writer passes 0),
/// and the title's graphics waits carry the value 1 there: memory-space waits on a label (a 40-bit address in dwords 2 and 3,
/// aligned to the width, poll interval clamped to 1..=0xFFFF). The engine decodes bits 7:6 per the PM4 headers (operation 1
/// is `wr_wait_wr_reg`, which holds register addresses in dwords 2 and 3 and has no memory-space form) and bits 9:8 as the
/// engine select (0 micro engine, 1 prefetch parser); the port's own writer now puts that argument in bits 9:8 and keeps the
/// operation 0. This rewrites exactly what the old writer's argument 1 would be in the port's writer: bits 7:6 cleared and
/// bit 8 set. Only the save loader converts; the decoder is never changed. A packet converts only when every field matches
/// the old writer's output: a graphics-queue buffer, the exact header of the 32-bit (`0xC0053C00`) or 64-bit (`0xC0079300`)
/// form (shader type graphics, no predicate), control without bits other than the function, memory space 1, operation 1 and
/// the cache policy, an address in dword 2 above the 18 bits a register address of operation 1 can hold and aligned the way the
/// writer aligns it, and a poll interval inside the writer's clamp. Any other packet, whatever its operation (a PM4-correct
/// operation 2 or 3, a compute queue's operation 1), is left as it is. The records are walked packet by packet, as the reader
/// walks them. Returns the packets converted. Cost: one pass over a frame's trace dwords when the save's frame loads; nothing
/// per frame in the replay loops.
pub fn convert_old_writer_waits(records: &mut [super::trace::Record]) -> u32 {
    scan_old_writer_waits(records).converted
}

/// A graphics wait in the old writer's shape (`scan_old_writer_waits`) whose argument is 2 or 3, with bits 9:8 clear.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmbiguousWait {
    /// The guest address of the buffer the packet is in and the packet's dword offset in it.
    pub base: u64,
    pub dword: usize,
    /// Control bits 7:6: 2 or 3.
    pub argument: u32,
}

/// What the loader's pass over one frame's graphics waits found: the packets it converted, and the ambiguous ones it left.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct OldWriterWaits {
    pub converted: u32,
    pub ambiguous: Vec<AmbiguousWait>,
}

/// `convert_old_writer_waits` and the named count `old_writer_wait_ambiguous`. The old writer put its argument in bits 7:6, and
/// the PM4 headers put the operation there: a packet whose argument is 1 can only be the old writer's (operation 1 has no
/// memory-space form), so it converts. A packet in the old writer's shape (same checks as the conversion's, `writer_form`) whose
/// bits 7:6 are 2 or 3 and bits 9:8 are 0 reads as PM4 operation 2 or 3 as well, and a trace does not record who wrote a packet:
/// the loader cannot tell the old writer's argument from a PM4 operation, so it converts neither way and names the packet
/// (`old_writer_wait_ambiguous`: buffer base, dword offset, bits 7:6). The packet stays as the trace holds it and the decoder reads it as it
/// reads any packet of that operation (operation 2 runs as the plain wait, `wait_op_cond_as_wait`; operation 3 runs as the plain memory
/// wait the headers define); nothing is converted from a guess. A trace in PM4 form (operations 0 and 3 as the headers define
/// them, engine select in bits 9:8) has no such packet but a deliberate operation 2 or 3. Cost: the same one pass over a frame's
/// trace dwords when the save's frame loads; one compare per wait packet more; nothing per frame in the replay loops.
pub fn scan_old_writer_waits(records: &mut [super::trace::Record]) -> OldWriterWaits {
    use super::trace::{KIND_INDIRECT_BUFFER, KIND_SUBMISSION_BUFFER};
    const HDR32: u32 = 0xC005_3C00;
    const HDR64: u32 = 0xC007_9300;
    let mut found = OldWriterWaits::default();
    for r in records.iter_mut() {
        if r.queue != crate::gpu::GFX || !(r.kind == KIND_SUBMISSION_BUFFER || r.kind == KIND_INDIRECT_BUFFER) {
            continue;
        }
        let w = &mut r.words;
        let mut at = 0usize;
        while at < w.len() {
            let h = w[at];
            let total = match h >> 30 {
                3 => {
                    let count = (h >> 16) & 0x3FFF;
                    if count == 0x3FFF {
                        1
                    } else {
                        count as usize + 2
                    }
                }
                2 => 1,
                0 => ((h >> 16) & 0x3FFF) as usize + 2,
                _ => break,
            };
            if at + total > w.len() {
                break;
            }
            if h == HDR32 || h == HDR64 {
                let wide = h == HDR64;
                let p = &w[at..at + total];
                let (control, addr, poll) = (p[1], p[2], p[total - 1]);
                let shape = addr & if wide { 7 } else { 3 } == 0 && addr > 0x3FFFF && (1..=0xFFFF).contains(&poll);
                let body = control & !(7 | 3 << 25);
                if body == 0x50 && shape {
                    w[at + 1] = (control & !0xC0) | 1 << 8;
                    found.converted += 1;
                } else if (body == 0x90 || body == 0xD0) && shape {
                    found.ambiguous.push(AmbiguousWait { base: r.base, dword: at, argument: (control >> 6) & 3 });
                }
            }
            at += total;
        }
    }
    found
}

/// The printed form of one frame's ambiguous waits: the count, then up to four packets (buffer base, dword offset, bits 7:6).
fn ambiguous_text(name: &str, frame: usize, v: &[AmbiguousWait]) -> String {
    let at = v.iter().take(4).map(|w| format!(" {:#x}+{} arg {}", w.base, w.dword, w.argument)).collect::<String>();
    let more = if v.len() > 4 { " ..." } else { "" };
    format!("save waits old_writer_wait_ambiguous: {name} frame {frame}: {}{}{more}", v.len(), if v.is_empty() { String::new() } else { format!(" at{at}") })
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
    /// Inflated blocks by hash (Err: the hole's name and why the block is unreadable), for the test tools' `raw_block` only: the
    /// replay's own reads go through `inflate_block` and keep nothing here.
    raw: Mutex<HashMap<u64, Result<Arc<Vec<u8>>, (&'static str, String)>>>,
    /// Blocks inflated so far (a run that touches no new block adds none).
    pub inflated: AtomicU64,
    /// Time spent inflating and checking blocks, added up over every thread (nanoseconds): what the replay's load costs on the CPU.
    pub inflate_ns: AtomicU64,
    /// Blocks a reset inflated again from the file (`reinflate_block`), and the time that took (nanoseconds, over every thread).
    pub reinflated: AtomicU64,
    pub reinflate_ns: AtomicU64,
    /// Per frame whose command trace `records` loaded: the graphics waits it converted (`convert_old_writer_waits`).
    converted: Mutex<BTreeMap<usize, u32>>,
    /// Per frame whose command trace `records` loaded: the old-writer-shaped waits with argument 2 or 3 it left (`old_writer_wait_ambiguous`).
    ambiguous: Mutex<BTreeMap<usize, Vec<AmbiguousWait>>>,
}

impl Save {
    pub fn open(dir: &Path) -> Result<Save, String> {
        let read = |name: &str| load::read(&dir.join(name)).map_err(|e| format!("{}: {e}", dir.join(name).display()));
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
        Ok(Save { dir: dir.to_path_buf(), meta, idx, bin: Mutex::new(bin), bin_len, frames: Mutex::new(HashMap::new()), raw: Mutex::new(HashMap::new()), inflated: AtomicU64::new(0), inflate_ns: AtomicU64::new(0), reinflated: AtomicU64::new(0), reinflate_ns: AtomicU64::new(0), converted: Mutex::new(BTreeMap::new()), ambiguous: Mutex::new(BTreeMap::new()) })
    }

    /// Each queue's registers at the start of frame `i` (`regs-<i>.bin`): None for an NFSAVE1 save (the replay then
    /// names `regs_not_saved`); an error when an NFSAVE2 save's file is missing or does not decode.
    pub fn regs(&self, i: usize) -> Result<Option<Vec<(u32, super::savefmt::RegSeed)>>, String> {
        if self.meta.format == FORMAT_V1 {
            return Ok(None);
        }
        super::savefmt::read_regs(&self.dir, i).map(Some)
    }

    /// The wait-release page versions of frame `i` (`cpur-<i>.bin`, NFSAVE3): None for a save with no such file for the frame. A file
    /// the meta names that is missing, does not decode or holds other counts is an error, never an empty list. The replay counts
    /// them and does not serve a read from them: a read after a CPU wait stays refused (`read_after_cpu_wait`) until a serve rule
    /// is planned.
    pub fn cpur(&self, i: usize) -> Result<Option<super::savefmt::CpurFile>, String> {
        match self.meta.cpur.get(i) {
            Some(Some((rels, vers))) => {
                let f = super::savefmt::read_cpur(&self.dir, i)?;
                if f.rels.len() as u64 != *rels || f.vers.len() as u64 != *vers {
                    return Err(format!("cpur-{i}.bin holds {} releases and {} versions, meta.txt says {rels} and {vers}", f.rels.len(), f.vers.len()));
                }
                Ok(Some(f))
            }
            _ => Ok(None),
        }
    }

    /// The page versions of frame `i` (`cpuv-<i>.bin`): None for a save with no such file for the frame. A file the meta
    /// names that is missing or does not decode is an error, never an empty list.
    pub fn cpu_versions(&self, i: usize) -> Result<Option<Vec<super::savefmt::CpuVer>>, String> {
        match self.meta.cpuv.get(i) {
            Some(Some(n)) => {
                let v = super::savefmt::read_cpuv(&self.dir, i)?;
                if v.len() as u64 != *n {
                    return Err(format!("cpuv-{i}.bin holds {} versions, meta.txt says {n}", v.len()));
                }
                Ok(Some(v))
            }
            _ => Ok(None),
        }
    }

    /// The pages the CPU's write marks held at frame `i`'s hold (`cpuh-<i>.pages`, sorted, 4 KiB page addresses): None for a save with no
    /// such file for the frame. A file the meta names that is missing, cut, unsorted, not page aligned or holds another count is an
    /// error, never an empty list.
    pub fn cpu_hold_pages(&self, i: usize) -> Result<Option<Vec<u64>>, String> {
        match self.meta.cpuh.get(i) {
            Some(Some(n)) => {
                let pages = super::savefmt::read_cpuh_pages(&self.dir, i)?;
                super::savefmt::check_cpuh(i, &pages, *n)?;
                Ok(Some(pages))
            }
            _ => Ok(None),
        }
    }

    /// The guest ranges frame `i`'s GPU work declared it writes (`gpuw-<i>.ranges`, half-open `(start, end)`, sorted and merged): None for
    /// a save with no such file for the frame. A file the meta names that is missing, cut, unsorted, overlapping or holds another count
    /// or byte total is an error, never an empty list.
    pub fn gpu_writes(&self, i: usize) -> Result<Option<Vec<(u64, u64)>>, String> {
        match self.meta.gpuw.get(i) {
            Some(Some(m)) => {
                let r = super::savefmt::read_gpuw_ranges(&self.dir, i)?;
                super::savefmt::check_gpuw(i, &r, *m)?;
                Ok(Some(r))
            }
            _ => Ok(None),
        }
    }

    /// The kernel's mapping table at frame `i`'s hold (`maps-<i>.bin`): None for a save with no such file for the frame. A file the meta
    /// names that is missing, cut, unsorted, overlapping or holds another count of records is an error, never an empty list.
    pub fn maps(&self, i: usize) -> Result<Option<Vec<crate::mem::MapRec>>, String> {
        match self.meta.maps.get(i) {
            Some(Some(m)) => {
                let v = super::savefmt::read_maps(&self.dir, i)?;
                if v.len() as u64 != m.records {
                    return Err(format!("maps-{i}.bin holds {} records, meta.txt says {}", v.len(), m.records));
                }
                Ok(Some(v))
            }
            _ => Ok(None),
        }
    }

    /// The class byte of each block of frame `i`'s `frame-<i>.blocks`, in its order (`cls-<i>.bin`, `savefmt::class_byte`): None for
    /// a save with no map table for the frame. A file the meta names that is missing, has a byte no writer makes, or is not one byte
    /// for each listed block is an error.
    pub fn block_classes(&self, i: usize) -> Result<Option<Vec<u8>>, String> {
        if !matches!(self.meta.maps.get(i), Some(Some(_))) {
            return Ok(None);
        }
        let cls = super::savefmt::read_cls(&self.dir, i)?;
        let path = self.dir.join(format!("frame-{i}.blocks"));
        let listed = std::fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?.len() / super::savefmt::FRAME_BLOCK_BYTES as u64;
        if cls.len() as u64 != listed {
            return Err(format!("cls-{i}.bin holds {} bytes, frame-{i}.blocks lists {listed} blocks", cls.len()));
        }
        Ok(Some(cls))
    }

    /// The packed values and layout evidence of each requesting hold's own record.
    pub fn gpu_images(&self, i: usize) -> Result<Vec<(super::savefmt::SavedTexels, super::savefmt::SavedPlaneLayouts)>, String> {
        use super::images::depth_layout::{SavedDbTarget, saved_db_evidence};
        use super::savefmt::{GimgRec, SavedPlaneLayouts};
        let Some(Some(m)) = self.meta.gimg.get(i) else { return Ok(Vec::new()) };
        let identity = |r: &GimgRec| {
            ((r.base, r.vkformat, r.width, r.height, r.layers, r.depth, r.levels), (r.offset, r.bytes, r.fnv))
        };
        let mut origins = HashMap::new();
        for (k, r) in m.recs.iter().enumerate() {
            let Some(frame) = r.from else { continue };
            let records = origins.entry(frame).or_insert_with(|| self.meta.gimg.get(frame as usize)
                .and_then(Option::as_ref)
                .into_iter().flat_map(|m| &m.recs).filter(|r| r.from.is_none())
                .map(identity).collect::<std::collections::HashSet<_>>());
            // 'from' deduplicates packed bytes. Its origin's layout is never used.
            if !records.contains(&identity(r)) {
                return Err(format!("gimg.{i}.{k} has no matching stored record in frame {frame}"));
            }
        }
        // Only a record naming its producer can take proof from the hold's DB
        // state. A legacy record waits for the bind requesting its packed
        // texels (gpu/replay.rs::plan_gimg). The from= field is byte storage.
        let sources = &self.meta.saved_plane_sources[i];
        let seeds = if m.recs.iter().any(|r| r.stencil_layout.is_some()) {
            self.regs(i)?
        } else if sources.iter().any(|s| s.producer.is_some()) {
            self.regs(i).ok().flatten()
        } else {
            None
        };
        let mut gfx = seeds.iter().flatten().filter(|(queue, _)| *queue == crate::gpu::GFX);
        let db = gfx.next().filter(|_| gfx.next().is_none()).and_then(|(_, seed)| SavedDbTarget::from_seed(seed));
        let records = super::savefmt::read_gimg(&self.dir, i, m)?;
        Ok(records.into_iter().enumerate().map(|(k, texels)| {
            let source = sources[k];
            let mut evidence = SavedPlaneLayouts {
                depth: source.depth, stencil: m.recs[k].stencil_layout, producer_refusal: None,
                allow_consumer_layout: source.producer.is_none()
                    && source.depth.is_none() && m.recs[k].stencil_layout.is_none(),
            };
            if let Some(producer) = source.producer {
                evidence = saved_db_evidence(db, &texels, producer, evidence);
            }
            (texels, evidence)
        }).collect())
    }

    /// The command trace of frame `i` (`cmd-<i>.nftrace`).
    pub fn trace_path(&self, i: usize) -> PathBuf {
        self.dir.join(format!("cmd-{i}.nftrace"))
    }

    /// The command records of frame `i` as the replay runs them: the trace file parsed, then the old writer's graphics waits
    /// converted (`convert_old_writer_waits`; the count is kept per frame, `converted_waits_text`). Every reader of a save's
    /// trace goes through here; `trace::parse` and the engine's decoder are unchanged.
    pub fn records(&self, i: usize) -> Result<Vec<super::trace::Record>, String> {
        let path = self.trace_path(i);
        let bytes = load::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut records = super::trace::parse(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        let found = scan_old_writer_waits(&mut records);
        self.converted.lock().insert(i, found.converted);
        self.ambiguous.lock().insert(i, found.ambiguous);
        Ok(records)
    }

    /// One line a frame whose records were loaded: how many old-writer waits the loader converted (the count printed per save).
    pub fn converted_waits_text(&self) -> String {
        let name = self.dir.display().to_string();
        let name = name.rsplit(['/', '\\']).next().unwrap_or("").to_string();
        let g = self.converted.lock();
        if g.is_empty() {
            return format!("save waits converted (old writer op1 to engine 1): {name}: no frame loaded; save waits old_writer_wait_ambiguous: {name}: no frame loaded");
        }
        let conv = g.iter().map(|(i, n)| format!("save waits converted (old writer op1 to engine 1): {name} frame {i}: {n}")).collect::<Vec<_>>().join("; ");
        let amb = self.ambiguous.lock().iter().map(|(i, v)| ambiguous_text(&name, *i, v)).collect::<Vec<_>>().join("; ");
        format!("{conv}; {amb}")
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
        let bytes = load::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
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

    /// The raw bytes of the block with this hash, inflated on first use and kept for the life of the save (the test tools
    /// that walk every block of a frame, `census.rs`; the replay itself holds no copy: `inflate_block`). A block is accepted
    /// only when it inflates (zlib or raw deflate) to exactly its recorded length and its hash checks.
    pub(super) fn raw_block(&self, hash: u64) -> Result<Arc<Vec<u8>>, (&'static str, String)> {
        if let Some(r) = self.raw.lock().get(&hash) {
            return r.clone();
        }
        let r = self.inflate_block(hash).map(Arc::new);
        self.raw.lock().insert(hash, r.clone());
        r
    }

    /// The length of the block with this hash, from `blocks.idx`: no byte of `blocks.bin` is read (the arena sizes its runs
    /// and the host knows how much a block holds before either inflates it).
    pub(super) fn block_len(&self, hash: u64) -> Result<u32, (&'static str, String)> {
        let Some(e) = self.idx.get(&hash) else {
            return Err((HOLE_BLOCK_MISSING, format!("hash {hash:016x} is not in blocks.idx")));
        };
        if e.len == 0 || e.len as u64 > BLOCK_BYTES {
            return Err((HOLE_BLOCK_UNREADABLE, format!("hash {hash:016x}: block length {} is outside 1..={BLOCK_BYTES}", e.len)));
        }
        Ok(e.len)
    }

    /// The block with this hash inflated and checked, owned by the caller: nothing of it stays here. The replay takes a
    /// block's bytes into the place that uses them (the host's block memory, the arena's staging) and goes back to the file
    /// for them when it needs them again (`reset`), so the save holds no second copy of the saved memory.
    pub(super) fn inflate_block(&self, hash: u64) -> Result<Vec<u8>, (&'static str, String)> {
        let Some(e) = self.idx.get(&hash).copied() else {
            return Err((HOLE_BLOCK_MISSING, format!("hash {hash:016x} is not in blocks.idx")));
        };
        let t = std::time::Instant::now();
        let r = self.inflate(hash, e);
        self.inflate_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.inflated.fetch_add(1, Ordering::Relaxed);
        r.map_err(|e| (HOLE_BLOCK_UNREADABLE, e))
    }

    /// Inflates each of the blocks `hashes` names (no hash twice: the caller groups the addresses that list the same block) once,
    /// by up to `inflate_threads()` threads, and hands the bytes of `hashes[k]` to `sink(k, bytes)` where the caller wants them
    /// (the arena's staging). Nothing is kept here. Returns the blocks that did not inflate: (k, the hole's name, why), in order
    /// of k; the sink is not called for them.
    pub(super) fn inflate_each<F: Fn(usize, &[u8]) + Sync>(&self, hashes: &[u64], sink: F) -> Vec<(usize, &'static str, String)> {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let bad: Mutex<Vec<(usize, &'static str, String)>> = Mutex::new(Vec::new());
        let work = || {
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= hashes.len() {
                    break;
                }
                match self.inflate_block(hashes[k]) {
                    Ok(d) => sink(k, &d),
                    Err((kind, why)) => bad.lock().push((k, kind, why)),
                }
            }
        };
        let threads = inflate_threads().min(hashes.len());
        if threads > 1 {
            std::thread::scope(|sc| {
                for _ in 0..threads {
                    sc.spawn(work);
                }
            });
        } else {
            work();
        }
        let mut v = bad.into_inner();
        v.sort_by_key(|b| b.0);
        v
    }

    /// `inflate_block` for a block already counted (a reset puts the pages a write touched back from the file). A block that
    /// does not inflate any more (the file changed or went bad since) is an error with its reason: the reset names a hole.
    pub(super) fn reinflate_block(&self, hash: u64) -> Result<Vec<u8>, String> {
        let Some(e) = self.idx.get(&hash).copied() else {
            return Err(format!("hash {hash:016x} is not in blocks.idx"));
        };
        let t = std::time::Instant::now();
        let r = self.inflate(hash, e);
        self.reinflate_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.reinflated.fetch_add(1, Ordering::Relaxed);
        r
    }

    fn inflate(&self, hash: u64, e: IdxEntry) -> Result<Vec<u8>, String> {
        if e.len == 0 || e.len as u64 > BLOCK_BYTES {
            return Err(format!("hash {hash:016x}: block length {} is outside 1..={BLOCK_BYTES}", e.len));
        }
        if e.offset.checked_add(e.clen as u64).is_none_or(|end| end > self.bin_len) {
            return Err(format!("hash {hash:016x}: bytes {}+{} are past the end of blocks.bin ({})", e.offset, e.clen, self.bin_len));
        }
        let t0 = std::time::Instant::now();
        let mut z = vec![0u8; e.clen as usize];
        {
            let mut f = self.bin.lock();
            f.seek(SeekFrom::Start(e.offset)).and_then(|_| f.read_exact(&mut z)).map_err(|err| format!("hash {hash:016x}: blocks.bin: {err}"))?;
        }
        let read_ns = t0.elapsed().as_nanos() as u64;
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
        load::block(e.clen as u64, read_ns, t0.elapsed().as_nanos() as u64);
        Ok(raw)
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

struct State {
    frame: usize,
    list: Arc<HashMap<u64, u64>>,
    holes: BTreeMap<u64, Hole>,
    clock: u64,
}

pub struct FileHost {
    save: Arc<Save>,
    st: Mutex<State>,
    /// The frame's memory: saved blocks by address, the replay's writes on top (see `saved_mem`).
    mem: SavedMem,
    pub flips: AtomicU64,
    pub eops: AtomicU64,
    /// Flips accepted this run, in order: (handle, index, arg).
    pub flip_log: Mutex<Vec<(i32, i32, i64)>>,
    /// Whether the guest ranges the walk writes are noted (`set_mirror`, `take_mirrored`).
    mirror: std::sync::atomic::AtomicBool,
    /// The guest ranges written since the last `take_mirrored`, while writes are noted.
    mirrored: Mutex<super::issue::arena::RangeSet>,
    /// While set (`set_adopt_inflated`): the frame's addresses by the hash they list, for the upload to put each block it inflates
    /// into the host's own block memory too.
    adopt: Mutex<Option<Arc<HashMap<u64, Vec<u64>>>>>,
    /// Every change of the CPU view's bytes (a write of the walk, another frame) is noted here, for the readers that
    /// remember what they read.
    vers: Arc<super::issue::arena::PageVersions>,
    /// The pages the CPU wrote in the frame (`cpuw-<i>.pages`), read once per frame (`frame_start_stale`).
    cpuw: Mutex<Option<(usize, Arc<std::collections::HashSet<u64>>)>>,
    /// What the walk wrote this run (`wr32`, `wr64`, fills and copies): a word in it holds the frame's own value.
    wrote: Mutex<super::issue::arena::RangeSet>,
    /// What the reader-only pass of the frame wrote (`keep_planned_writes`): the words the frame's own commands set. A wait on
    /// such a word on a page the CPU rewrote waits for that write (`frame_start_stale`).
    planned: Mutex<super::issue::arena::RangeSet>,
    /// The frame's saved map table, read once per frame (`Host::pointer_extent`).
    maps: super::ptrext::SavedMaps,
}

/// NFSAVE4 records map generations and submission ordinals on separate
/// clocks. A complete log can prove a range was untouched for the session.
/// It cannot order a touching change against a recorded image use.
pub(super) enum SparseMapEvidence {
    Incomplete,
    Complete { ranges: super::issue::arena::RangeSet, host_writes: super::issue::arena::RangeSet },
}

impl SparseMapEvidence {
    pub(super) fn may_change(&self, range: super::compute::GuestRange, depth: bool) -> bool {
        range.len != 0 && match self {
            Self::Incomplete => true,
            Self::Complete { ranges, host_writes } => {
                let end = range.base.saturating_add(range.len);
                ranges.overlaps(range.base, end) || (depth && host_writes.overlaps(range.base, end))
            }
        }
    }
}

impl FileHost {
    /// A host over frame `frame` of the save.
    pub fn new(save: Arc<Save>, frame: usize) -> Result<FileHost, String> {
        let list = save.frame_blocks(frame)?;
        Ok(FileHost {
            save,
            st: Mutex::new(State { frame, list, holes: BTreeMap::new(), clock: 0 }),
            mem: SavedMem::new(),
            flips: AtomicU64::new(0),
            eops: AtomicU64::new(0),
            flip_log: Mutex::new(Vec::new()),
            mirror: std::sync::atomic::AtomicBool::new(false),
            mirrored: Mutex::new(Default::default()),
            adopt: Mutex::new(None),
            vers: Arc::new(Default::default()),
            cpuw: Mutex::new(None),
            wrote: Mutex::new(Default::default()),
            planned: Mutex::new(Default::default()),
            maps: Default::default(),
        })
    }

    /// The change stamps of the frame's memory.
    pub fn versions(&self) -> Arc<super::issue::arena::PageVersions> {
        self.vers.clone()
    }

    /// Whether the walk's writes are noted for the next frame's upload (see `mirror`). A session has it on only around the frame's issue: the reader-only pass of the replay's text
    /// (`run_frame`) writes nowhere but the host's overlay, which the recorder's dirty set would not see.
    pub fn set_mirror(&self, on: bool) {
        self.mirror.store(on, Ordering::Relaxed);
    }

    /// Turns on (or off) the host taking the blocks the arena's upload inflates: each block the upload inflates for the device is put,
    /// from that same inflate, into the host's own block memory at every address the frame lists it at, so the walk's first reads of
    /// it inflate nothing (on the walk's thread, one block at a time). Only blocks the host holds none of are put (a block the walk
    /// wrote is never replaced). Cost: the host's block memory holds every listed address, not only the ones the walk reads; one copy of
    /// the block per address, made by the thread that inflated it. It is the one copy of the saved memory the replay keeps.
    pub fn set_adopt_inflated(&self, on: bool) {
        let index = on.then(|| {
            let st = self.st.lock();
            let mut by_hash: HashMap<u64, Vec<u64>> = HashMap::new();
            for (&addr, &hash) in st.list.iter() {
                by_hash.entry(hash).or_default().push(addr);
            }
            Arc::new(by_hash)
        });
        *self.adopt.lock() = index;
    }

    /// The index `set_adopt_inflated` made, None while it is off.
    pub(super) fn adopt_index(&self) -> Option<Arc<HashMap<u64, Vec<u64>>>> {
        self.adopt.lock().clone()
    }

    /// Puts the block with this hash, as the upload inflated it, into the host's memory at the addresses `index` gives for it.
    pub(super) fn adopt_block(&self, index: &HashMap<u64, Vec<u64>>, hash: u64, data: &[u8]) {
        for &baddr in index.get(&hash).into_iter().flatten() {
            if self.mem.find(baddr).is_some() {
                continue;
            }
            let b = self.mem.get_or_insert(baddr, || Blk::new(Some(hash), HOLE_UNSAVED_READ));
            b.resolve_slice(data, HOLE_UNSAVED_READ);
        }
    }

    /// Notes the guest range the walk wrote (while `set_mirror` is on): the next frame of a session sends the save's bytes there again.
    fn mirror_bytes(&self, a: u64, data: &[u8]) {
        if self.mirror.load(Ordering::Relaxed) {
            self.mirrored.lock().add(a, a.saturating_add(data.len() as u64));
        }
    }

    /// The guest ranges written since the last call (and forgets them): the save's bytes go back there for the next frame
    /// of a session.
    pub fn take_mirrored(&self) -> super::issue::arena::RangeSet {
        std::mem::take(&mut *self.mirrored.lock())
    }

    pub fn save(&self) -> &Arc<Save> {
        &self.save
    }

    pub(super) fn sparse_map_evidence(&self, frames: &[usize]) -> SparseMapEvidence {
        self.save.meta.sparse_map_evidence(frames)
    }

    pub(super) fn replay_map_changes(&self, frame: usize) -> &[(u64, u64, u64)] {
        &self.save.meta.mapchg[frame]
    }

    /// Starts a run of frame `frame`: the writes, the holes and the counters are dropped (the inflated blocks stay).
    pub fn reset(&self, frame: usize) -> Result<(), String> {
        let list = self.save.frame_blocks(frame)?;
        let mut st = self.st.lock();
        // The same frame: its blocks are put back (the pages a write touched). Another frame: another list, so none stay.
        if Arc::ptr_eq(&st.list, &list) {
            self.mem.restore(&|hash| self.save.reinflate_block(hash));
        } else {
            self.mem.clear();
        }
        st.frame = frame;
        st.list = list;
        st.holes.clear();
        st.clock = 0;
        *self.wrote.lock() = Default::default();
        self.flips.store(0, Ordering::Relaxed);
        self.eops.store(0, Ordering::Relaxed);
        self.flip_log.lock().clear();
        drop(st);
        self.vers.changed_all();
        Ok(())
    }

    pub fn frame(&self) -> usize {
        self.st.lock().frame
    }

    /// The holes of this run, by range, in address order.
    pub fn holes(&self) -> Vec<Hole> {
        self.st.lock().holes.values().cloned().collect()
    }

    /// Puts dwords at `a` as the replay's own input (the saved command buffers): written, known.
    pub fn put(&self, a: u64, words: &[u32]) {
        #[cfg(target_endian = "little")]
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, 4 * words.len()) };
        #[cfg(not(target_endian = "little"))]
        let bytes: &[u8] = &words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        self.scatter(a, bytes, None);
    }

    /// The bytes at `a` as the frame has them now (writes over the frame's blocks); what is in neither is zero and a hole.
    pub(super) fn read_bytes(&self, a: u64, out: &mut [u8]) {
        self.gather(a, out, None);
    }

    /// The offline plane scan requires all bytes of each operand. It uses
    /// an isolated host so these reads do not change the replay's hole ledger.
    pub(super) fn read_saved_exact(&self, a: u64, out: &mut [u8]) -> Result<(), &'static str> {
        if !self.valid(a, out.len() as u64) {
            return Err(HOLE_UNSAVED_READ);
        }
        if out.len() <= 32 {
            let mut known = [false; 32];
            let known = &mut known[..out.len()];
            self.gather(a, out, Some(known));
            return known.iter().all(|&byte| byte).then_some(()).ok_or(HOLE_UNSAVED_READ);
        }
        let mut known = vec![false; out.len().min(BLOCK_BYTES as usize)];
        for (i, chunk) in out.chunks_mut(BLOCK_BYTES as usize).enumerate() {
            let present = &mut known[..chunk.len()];
            self.gather(a + i as u64 * BLOCK_BYTES, chunk, Some(present));
            if !present.iter().all(|&byte| byte) {
                return Err(HOLE_UNSAVED_READ);
            }
        }
        Ok(())
    }

    /// Replay diagnostic input already resident in the host. Leave the block
    /// cache and canonical hole ledger untouched when data is missing.
    pub(super) fn what_if_byte(&self, addr: u64) -> Option<u8> {
        self.fast::<1>(addr).map(|[byte]| byte)
    }

    /// Read the command-time CPU view for replay diagnostics without counting a canonical hole.
    /// Merge a lazily loaded saved block under the same lock as ordinary CPU reads and writes.
    pub(super) fn what_if_word(&self, addr: u64) -> Option<u32> {
        if let Some(bytes) = self.fast::<4>(addr) {
            return Some(u32::from_le_bytes(bytes));
        }
        let state = self.st.lock();
        self.block_for_read(&state, addr & BLOCK_MASK)?;
        self.fast::<4>(addr).map(u32::from_le_bytes)
    }

    /// Read the replay's current CPU bytes without populating its cache or
    /// adding canonical holes. A block in the saved index can supply bytes
    /// even when the normal walk has never read that block.
    pub(super) fn read_for_what_if(&self, a: u64, out: &mut [u8]) -> Result<(), &'static str> {
        let mut filled = 0;
        while filled < out.len() {
            let addr = a.checked_add(filled as u64).ok_or("address_overflow")?;
            let base = addr & BLOCK_MASK;
            let offset = (addr - base) as usize;
            let count = (BLOCK_BYTES as usize - offset).min(out.len() - filled);
            let resident = self.mem.find(base);
            if resident.is_some_and(|block| block.known_range(offset, count)) {
                let block = resident.unwrap();
                for (i, byte) in out[filled..filled + count].iter_mut().enumerate() {
                    *byte = unsafe { std::ptr::read_volatile(block.ptr(offset + i)) };
                }
            } else {
                let hash = self.st.lock().list.get(&base).copied();
                let saved = hash.map(|hash| self.save.inflate_block(hash)).transpose()
                    .map_err(|(kind, _)| kind)?;
                for (i, byte) in out[filled..filled + count].iter_mut().enumerate() {
                    let off = offset + i;
                    *byte = if let Some(block) = resident.filter(|block| block.known_range(off, 1)) {
                        unsafe { std::ptr::read_volatile(block.ptr(off)) }
                    } else {
                        *saved.as_ref().and_then(|block| block.get(off)).ok_or(HOLE_UNSAVED_READ)?
                    };
                }
            }
            filled += count;
        }
        Ok(())
    }

    /// Replay metadata can lie outside the device arena's listed ranges.
    /// Read bytes the host actually holds, loading their saved block if needed.
    /// An incomplete read leaves the canonical hole ledger alone.
    pub(super) fn what_if_metadata(&self, addr: u64, mut out: &mut [u8]) -> Option<()> {
        addr.checked_add(out.len() as u64)?;
        let mut addr = addr;
        while !out.is_empty() {
            let base = addr & BLOCK_MASK;
            let offset = (addr - base) as usize;
            let len = out.len().min(BLOCK_BYTES as usize - offset);
            let block = self.mem.find(base).filter(|block| block.known_range(offset, len));
            let block = block.or_else(|| self.block_for_read(&self.st.lock(), base))?;
            if !block.known_range(offset, len) {
                return None;
            }
            // Match fast(): these bytes can also be present in the host's CPU writes.
            for (i, byte) in out[..len].iter_mut().enumerate() {
                *byte = unsafe { std::ptr::read_volatile(block.ptr(offset + i)) };
            }
            out = &mut out[len..];
            addr += len as u64;
        }
        Some(())
    }

    fn write_bytes(&self, a: u64, data: &[u8]) {
        self.scatter(a, data, None);
        self.wrote.lock().add(a, a.saturating_add(data.len() as u64));
        self.mirror_bytes(a, data);
    }

    /// Keeps what the walk wrote so far as the frame's own writes (`planned`): called at the end of the reader-only pass, which
    /// walks every queue's commands once and so knows every word the frame sets before the session's walk waits on one.
    pub fn keep_planned_writes(&self) {
        let w = self.wrote.lock().clone();
        *self.planned.lock() = w;
    }

    /// The pages the CPU wrote during frame `frame` (`cpuw-<i>.pages`); empty for a save that lists none (the CPU's writes are
    /// then unknown and a word is taken as the save holds it).
    fn cpu_written_pages(&self, frame: usize) -> Arc<std::collections::HashSet<u64>> {
        let mut g = self.cpuw.lock();
        if let Some((f, s)) = g.as_ref() {
            if *f == frame {
                return s.clone();
            }
        }
        let set: Arc<std::collections::HashSet<u64>> = Arc::new(if self.save.dir.join(format!("cpuw-{frame}.pages")).exists() { super::savefmt::read_cpuw_pages(&self.save.dir, frame).unwrap_or_default().into_iter().collect() } else { Default::default() });
        *g = Some((frame, set.clone()));
        set
    }

    /// A read of `N` bytes inside one block whose bytes are all known: by pointer, no lock.
    #[inline]
    fn fast<const N: usize>(&self, a: u64) -> Option<[u8; N]> {
        let off = (a & (BLOCK_BYTES - 1)) as usize;
        if off + N > BLOCK_BYTES as usize {
            return None;
        }
        let b = self.mem.find(a)?;
        if !b.known_range(off, N) {
            return None;
        }
        Some(unsafe { std::ptr::read_volatile(b.ptr(off) as *const [u8; N]) })
    }

    /// The block at `baddr` for a read of bytes it may not hold: made from the frame's list when it is not there yet,
    /// its saved data merged in (inflated on first use). None: the frame does not list the address.
    fn block_for_read<'a>(&'a self, st: &State, baddr: u64) -> Option<&'a Blk> {
        let b = match self.mem.find(baddr) {
            Some(b) => b,
            None => {
                let hash = *st.list.get(&baddr)?;
                self.mem.get_or_insert(baddr, || Blk::new(Some(hash), HOLE_UNSAVED_READ))
            }
        };
        if !b.resolved() {
            let got = match b.hash {
                Some(h) => self.save.inflate_block(h),
                None => Err((HOLE_UNSAVED_READ, String::new())),
            };
            b.resolve(got, HOLE_UNSAVED_READ);
        }
        Some(b)
    }

    /// Reads `out.len()` bytes at `a`: the replay's writes first, then the frame's blocks. `known[i]` (when given) says
    /// byte i was found; the others are zero and every range that has one is noted as a hole (once per read).
    fn gather(&self, a: u64, out: &mut [u8], mut known: Option<&mut [bool]>) {
        let len = out.len();
        let mut st = self.st.lock();
        let mut i = 0usize;
        // The ranges this read already counted in (one read counts once in a range, however many blocks' worth it spans).
        let mut counted: Vec<u64> = Vec::new();
        while i < len {
            let addr = a.wrapping_add(i as u64);
            let baddr = addr & BLOCK_MASK;
            let off = (addr - baddr) as usize;
            let n = (BLOCK_BYTES as usize - off).min(len - i);
            // A block that holds the bytes the replay wrote is not inflated for them.
            let mut blk = self.mem.find(baddr);
            if !blk.is_some_and(|b| b.bits_all(off, n)) {
                blk = self.block_for_read(&st, baddr);
            }
            let mut first_bad = None;
            match blk {
                Some(b) => {
                    let saved = b.len().clamp(off, off + n) - off;
                    unsafe { std::ptr::copy_nonoverlapping(b.ptr(off) as *const u8, out[i..].as_mut_ptr(), saved) };
                    if let Some(k) = known.as_deref_mut() {
                        k[i..i + saved].fill(true);
                    }
                    for k in saved..n {
                        let ok = b.bit(off + k);
                        out[i + k] = if ok { unsafe { *b.ptr(off + k) } } else { 0 };
                        if let Some(kn) = known.as_deref_mut() {
                            kn[i + k] = ok;
                        }
                        if !ok {
                            first_bad.get_or_insert(addr + k as u64);
                        }
                    }
                }
                None => {
                    out[i..i + n].fill(0);
                    if let Some(k) = known.as_deref_mut() {
                        k[i..i + n].fill(false);
                    }
                    first_bad = Some(addr);
                }
            }
            if let Some(first) = first_bad {
                let (kind, detail) = match blk.and_then(|b| b.info()) {
                    Some(info) => (info.kind, info.detail.clone()),
                    None => (HOLE_UNSAVED_READ, String::new()),
                };
                let again = counted.contains(&baddr);
                counted.push(baddr);
                st.holes.entry(baddr).and_modify(|h| h.reads += u64::from(!again)).or_insert(Hole { kind, first, start: baddr, reads: 1, detail });
            }
            i += n;
        }
    }

    /// Writes bytes (only those flagged in `known`, when given). A block the frame lists is not inflated for a write.
    fn scatter(&self, a: u64, data: &[u8], known: Option<&[bool]>) {
        let mut i = 0usize;
        while i < data.len() {
            let addr = a.wrapping_add(i as u64);
            let baddr = addr & BLOCK_MASK;
            let off = (addr - baddr) as usize;
            let n = (BLOCK_BYTES as usize - off).min(data.len() - i);
            let blk = match self.mem.find(baddr) {
                Some(b) => b,
                None => {
                    let hash = self.st.lock().list.get(&baddr).copied();
                    self.mem.get_or_insert(baddr, || Blk::new(hash, HOLE_UNSAVED_READ))
                }
            };
            // A block whose saved data is not merged yet: the merge must not run under this write.
            let _g = (!blk.resolved()).then(|| self.st.lock());
            match known {
                None => blk.write(off, &data[i..i + n]),
                Some(k) => blk.write_known(off, &data[i..i + n], &k[i..i + n]),
            }
            i += n;
        }
        self.vers.changed(a, a.wrapping_add(data.len() as u64));
    }
}

/// The answer to a flip of frame `frame`: the display the save names for it (the pitch is not in the save: 0). The save names no display
/// for the frame: the flip fails (counted as flip_failed), no size is guessed. Shared by every host that plays a save's flips.
pub(crate) fn flip_info(meta: &Meta, frame: usize) -> Result<FlipInfo, i32> {
    let (flip, d) = (meta.flip[frame], meta.display[frame]);
    let Some(d) = d else { return Err(ERR_NO_DISPLAY) };
    Ok(FlipInfo { display_ordinal: flip, address: d.address, width: d.width, height: d.height, pitch: 0, pixel_format: d.format })
}

impl Host for FileHost {
    fn valid(&self, a: u64, len: u64) -> bool {
        a >= crate::mem::GUEST_BASE && a.checked_add(len).is_some_and(|e| e <= crate::mem::GUEST_END)
    }

    fn mapped(&self, a: u64, len: u64) -> bool {
        self.valid(a, len)
    }

    /// The save's map table of the frame the host runs (`ptrext::SavedMaps`).
    fn pointer_extent(&self, base: u64, write: bool) -> Result<u64, &'static str> {
        self.maps.extent(&self.save, self.frame(), base, write)
    }

    fn rd32(&self, a: u64) -> u32 {
        if let Some(b) = self.fast::<4>(a) {
            return u32::from_le_bytes(b);
        }
        let mut b = [0u8; 4];
        self.gather(a, &mut b, None);
        u32::from_le_bytes(b)
    }

    fn rd64(&self, a: u64) -> u64 {
        if let Some(b) = self.fast::<8>(a) {
            return u64::from_le_bytes(b);
        }
        let mut b = [0u8; 8];
        self.gather(a, &mut b, None);
        u64::from_le_bytes(b)
    }

    /// The dwords in place when they lie in one block and every byte of them is known: no lock, no copy. Otherwise
    /// None, and the reader reads dword by dword (what is not known is named a hole there).
    fn view(&self, a: u64, dwords: u64) -> Option<Words> {
        let bytes = usize::try_from(dwords).ok()?.checked_mul(4)?;
        let off = (a & (BLOCK_BYTES - 1)) as usize;
        if bytes == 0 || off + bytes > BLOCK_BYTES as usize {
            return None;
        }
        let b = self.mem.find(a)?;
        b.known_range(off, bytes).then(|| Words::new(b.ptr(off) as *const u8, bytes / 4))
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
        self.gather(src, &mut data, Some(&mut known));
        self.scatter(dst, &data, Some(&known));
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
            self.wrote.lock().add(dst + start as u64, dst + i as u64);
            self.mirror_bytes(dst + start as u64, &data[start..i]);
        }
    }

    /// The save's `cpuw` pages are the pages the CPU wrote during the frame; a wait's word is read from the frame-start block
    /// (never from a version of the page), so a word of such a page that the frame's own commands set (`planned`) is the value
    /// from before the CPU's reset until the walk writes it (see [`Host::frame_start_stale`]). A word no command of the frame
    /// sets has no later value to wait for: it stays as the save holds it. Cost: a set lookup per page of each wait, replay only.
    fn frame_start_stale(&self, a: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let frame = self.st.lock().frame;
        let pages = self.cpu_written_pages(frame);
        if pages.is_empty() {
            return false;
        }
        let end = a.saturating_add(len);
        let mut p = a & !0xFFF;
        let mut on_cpu_page = false;
        while p < end {
            if pages.contains(&p) {
                on_cpu_page = true;
                break;
            }
            p += 0x1000;
        }
        on_cpu_page && !self.wrote.lock().covers(a, end) && self.planned.lock().overlaps(a, end)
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
        flip_info(&self.save.meta, i)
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
    use crate::gpu::native_frame::regs::Space;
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

    // ---- the old writer's waits (`convert_old_writer_waits`)

    fn rec(queue: u32, words: Vec<u32>) -> trace::Record {
        trace::Record { queue, kind: trace::KIND_SUBMISSION_BUFFER, base: 0x2_0000_0000, words }
    }

    /// The old writer's 32-bit wait: header, control, address lo and hi, reference, mask, poll.
    fn old_wait(control: u32, addr_lo: u32, addr_hi: u32, reference: u32, poll: u32) -> Vec<u32> {
        vec![0xC005_3C00, control, addr_lo, addr_hi, reference, 0xFFFF_FFFF, poll]
    }

    #[test]
    fn the_old_writers_graphics_waits_become_engine_one_and_nothing_else_changes() {
        // The bytes of the saves: the title's func-3 wait and the 4-2 save's func-5 wait.
        let title = old_wait(0x53, 0x4175_7E00, 0x10, 980, 0x190);
        let wait_4_2 = old_wait(0x55, 0x34FF_E5B8, 0x14, 1, 0x190);
        let mut words = pkt(op::WRITE_DATA, &[5 << 8, 0x1000, 0, 7]);
        words.extend(&title);
        words.extend(wait_4_2.iter().copied());
        let before = words.clone();
        let mut records = vec![rec(crate::gpu::GFX, words)];
        assert_eq!(convert_old_writer_waits(&mut records), 2);
        let after = &records[0].words;
        assert_eq!(after.len(), before.len());
        let at = 5; // the first wait follows the 5-dword WRITE_DATA
        assert_eq!(after[at + 1], 0x113, "operation 1 cleared, engine 1: the port's writer's argument 1");
        assert_eq!(after[at + 7 + 1], 0x115);
        let mut expect = before.clone();
        expect[at + 1] = 0x113;
        expect[at + 7 + 1] = 0x115;
        assert_eq!(after, &expect, "every other dword stays");
        // Running it again finds nothing: the result is the port's own writer's form.
        assert_eq!(convert_old_writer_waits(&mut records), 0);
    }

    #[test]
    fn the_wide_form_of_the_old_writer_converts_too() {
        let wide = vec![0xC007_9300, 0x55 | 1 << 25, 0x4175_7E08, 0x10, 1, 0, 0xFFFF_FFFF, 0, 0x190];
        let mut records = vec![rec(crate::gpu::GFX, wide.clone())];
        assert_eq!(convert_old_writer_waits(&mut records), 1);
        assert_eq!(records[0].words[1], 0x115 | 1 << 25, "the cache policy stays");
        assert_eq!(&records[0].words[2..], &wide[2..]);
        // An address the wide writer would have aligned to 8 is not this packet.
        let mut odd = vec![rec(crate::gpu::GFX, vec![0xC007_9300, 0x55, 0x4175_7E04, 0x10, 1, 0, 0xFFFF_FFFF, 0, 0x190])];
        assert_eq!(convert_old_writer_waits(&mut odd), 0);
    }

    #[test]
    fn waits_the_old_writer_did_not_write_are_left_alone() {
        let ok = old_wait(0x53, 0x4175_7E00, 0x10, 980, 0x190);
        let cases: Vec<(&str, trace::Record)> = vec![
            ("operation 0", rec(crate::gpu::GFX, old_wait(0x13, 0x4175_7E00, 0x10, 980, 0x190))),
            ("engine 1 (the port's writer)", rec(crate::gpu::GFX, old_wait(0x113, 0x4175_7E00, 0x10, 980, 0x190))),
            ("operation 3", rec(crate::gpu::GFX, old_wait(0xD3, 0x4175_7E00, 0x10, 980, 0x190))),
            ("operation 2", rec(crate::gpu::GFX, old_wait(0x93, 0x4175_7E00, 0x10, 980, 0x190))),
            ("a register space wait", rec(crate::gpu::GFX, old_wait(0x43, 0x4175_7E00, 0x10, 980, 0x190))),
            ("operation 1 on a compute queue", rec(0x50, ok.clone())),
            ("a compute packet header", rec(crate::gpu::GFX, { let mut v = ok.clone(); v[0] = 0xC005_3C02; v })),
            ("operation 1 with a register-sized dword 2", rec(crate::gpu::GFX, old_wait(0x53, 0x1000, 0, 980, 0x190))),
            ("an unaligned address", rec(crate::gpu::GFX, old_wait(0x53, 0x4175_7E02, 0x10, 980, 0x190))),
            ("poll 0", rec(crate::gpu::GFX, old_wait(0x53, 0x4175_7E00, 0x10, 980, 0))),
            ("poll over the clamp", rec(crate::gpu::GFX, old_wait(0x53, 0x4175_7E00, 0x10, 980, 0x1_0000))),
            ("a reserved control bit", rec(crate::gpu::GFX, old_wait(0x53 | 1 << 12, 0x4175_7E00, 0x10, 980, 0x190))),
        ];
        for (what, r) in cases {
            let mut records = vec![r.clone()];
            assert_eq!(convert_old_writer_waits(&mut records), 0, "{what}");
            assert_eq!(records[0], r, "{what}");
        }
        // A header-looking dword inside another packet's payload is data, not a packet.
        let inside = pkt(op::WRITE_DATA, &[5 << 8, 0x1000, 0, 0xC005_3C00, 0x53, 0x4175_7E00, 0x10, 980, 0xFFFF_FFFF, 0x190]);
        let mut records = vec![rec(crate::gpu::GFX, inside.clone())];
        assert_eq!(convert_old_writer_waits(&mut records), 0);
        assert_eq!(records[0].words, inside);
        // A packet cut off by the end of the record is not read past it.
        let mut cut = ok.clone();
        cut.truncate(5);
        let mut records = vec![rec(crate::gpu::GFX, cut.clone())];
        assert_eq!(convert_old_writer_waits(&mut records), 0);
        assert_eq!(records[0].words, cut);
    }

    #[test]
    fn old_writer_shaped_waits_with_argument_two_or_three_are_counted_and_left_as_they_are() {
        let a2 = old_wait(0x93, 0x4175_7E00, 0x10, 980, 0x190);
        let a3 = old_wait(0xD5, 0x34FF_E5B8, 0x14, 1, 0x190);
        let a1 = old_wait(0x53, 0x4175_7E00, 0x10, 980, 0x190);
        let wide3 = vec![0xC007_9300, 0xD5 | 1 << 25, 0x4175_7E08, 0x10, 1, 0, 0xFFFF_FFFF, 0, 0x190];
        let words = [a2.clone(), a1.clone(), a3.clone(), wide3.clone()].concat();
        let mut records = vec![rec(crate::gpu::GFX, words.clone())];
        let found = scan_old_writer_waits(&mut records);
        assert_eq!(found.converted, 1, "argument 1 still converts");
        assert_eq!(
            found.ambiguous,
            vec![
                AmbiguousWait { base: 0x2_0000_0000, dword: 0, argument: 2 },
                AmbiguousWait { base: 0x2_0000_0000, dword: 14, argument: 3 },
                AmbiguousWait { base: 0x2_0000_0000, dword: 21, argument: 3 },
            ]
        );
        let mut expect = words.clone();
        expect[7 + 1] = 0x113;
        assert_eq!(records[0].words, expect, "only the argument 1 packet changed; arguments 2 and 3 are left as the trace holds them");
        // The wrapper the tests and tools already use still returns the converted count.
        let mut again = vec![rec(crate::gpu::GFX, words)];
        assert_eq!(convert_old_writer_waits(&mut again), 1);
    }

    #[test]
    fn a_pm4_form_trace_and_non_writer_shapes_give_no_ambiguous_wait() {
        // The port's own writer: operation 0, engine 0 or 1. Operation 3 with the engine select set is a PM4 packet, not this shape.
        let pm4 = [old_wait(0x13, 0x4175_7E00, 0x10, 980, 0x190), old_wait(0x113, 0x4175_7E00, 0x10, 980, 0x190), old_wait(0x1D3, 0x4175_7E00, 0x10, 980, 0x190)].concat();
        let mut records = vec![rec(crate::gpu::GFX, pm4.clone())];
        assert!(scan_old_writer_waits(&mut records).ambiguous.is_empty());
        assert_eq!(records[0].words, pm4);
        let cases: Vec<(&str, trace::Record)> = vec![
            ("a compute queue", rec(0x50, old_wait(0x93, 0x4175_7E00, 0x10, 980, 0x190))),
            ("a register-space wait", rec(crate::gpu::GFX, old_wait(0x83, 0x4175_7E00, 0x10, 980, 0x190))),
            ("a register-sized dword 2", rec(crate::gpu::GFX, old_wait(0x93, 0x1000, 0, 980, 0x190))),
            ("an unaligned address", rec(crate::gpu::GFX, old_wait(0xD3, 0x4175_7E02, 0x10, 980, 0x190))),
            ("poll 0", rec(crate::gpu::GFX, old_wait(0x93, 0x4175_7E00, 0x10, 980, 0))),
            ("a reserved control bit", rec(crate::gpu::GFX, old_wait(0x93 | 1 << 12, 0x4175_7E00, 0x10, 980, 0x190))),
            ("a compute packet header", rec(crate::gpu::GFX, { let mut v = old_wait(0x93, 0x4175_7E00, 0x10, 980, 0x190); v[0] = 0xC005_3C02; v })),
        ];
        for (what, r) in cases {
            let mut records = vec![r.clone()];
            assert!(scan_old_writer_waits(&mut records).ambiguous.is_empty(), "{what}");
            assert_eq!(records[0], r, "{what}");
        }
        // A header-looking dword inside another packet's payload is data.
        let inside = pkt(op::WRITE_DATA, &[5 << 8, 0x1000, 0, 0xC005_3C00, 0x93, 0x4175_7E00, 0x10, 980, 0xFFFF_FFFF, 0x190]);
        let mut records = vec![rec(crate::gpu::GFX, inside)];
        assert!(scan_old_writer_waits(&mut records).ambiguous.is_empty());
    }

    #[test]
    fn the_ambiguous_wait_text_names_the_count_and_the_packets() {
        let w = |dword, argument| AmbiguousWait { base: 0x2_0000_0000, dword, argument };
        assert_eq!(ambiguous_text("title", 3, &[]), "save waits old_writer_wait_ambiguous: title frame 3: 0");
        assert_eq!(ambiguous_text("title", 3, &[w(5, 2)]), "save waits old_writer_wait_ambiguous: title frame 3: 1 at 0x200000000+5 arg 2");
        let many: Vec<_> = (0..6).map(|i| w(i, 3)).collect();
        let t = ambiguous_text("4-2", 3, &many);
        assert!(t.starts_with("save waits old_writer_wait_ambiguous: 4-2 frame 3: 6 at "), "{t}");
        assert!(t.ends_with(" ..."), "{t}");
    }

    #[test]
    fn a_converted_wait_runs_as_a_plain_wait_and_a_pm4_correct_trace_converts_nothing() {
        let old = old_wait(0x53, 0x4175_7E00, 0x10, 980, 0x190);
        let report = trace::replay(&[rec(crate::gpu::GFX, old.clone())]);
        assert_eq!(trace::skips_of(&report, "gfx").count(crate::gpu::native_frame::name::WAIT_OP_WRITE_REG_MEMORY_SPACE), 1, "unconverted: the PM4 decoder refuses operation 1 in memory space");
        let mut records = vec![rec(crate::gpu::GFX, old)];
        assert_eq!(convert_old_writer_waits(&mut records), 1);
        let report = trace::replay(&records);
        let skips = trace::skips_of(&report, "gfx");
        assert_eq!(skips.count(crate::gpu::native_frame::name::WAIT_OP_WRITE_REG_MEMORY_SPACE), 0);
        assert_eq!(skips.count(crate::gpu::native_frame::name::WAIT_ENGINE_UNKNOWN), 0);
        assert_eq!(trace::counts_of(&report, "gfx").waits, 1);
        // A trace the port's own writer made (operation 0, engine 0 or 1) converts nothing.
        let mut pm4 = vec![rec(crate::gpu::GFX, [old_wait(0x13, 0x4175_7E00, 0x10, 980, 0x190), old_wait(0x113, 0x4175_7E00, 0x10, 980, 0x190)].concat())];
        let same = pm4.clone();
        assert_eq!(convert_old_writer_waits(&mut pm4), 0);
        assert_eq!(pm4, same);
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
        assert!(Meta::parse(&ok.replace("NFSAVE1", "NFSAVE5")).unwrap_err().contains("NFSAVE3"));

        // The live save writes the whole 64-bit pixel format word (seen: 9295429631463129088 for a 3840x2160 display).
        let wide = Meta::parse(&ok.replace(":2:", ":9295429631463129088:")).unwrap();
        assert_eq!(wide.display[0].unwrap().format, 9_295_429_631_463_129_088);
        assert!(Meta::parse(&ok.replace("frame.0.flip=7\n", "")).unwrap_err().contains("frame.0.flip"));
        // The GPU image texels: no line, none; a line, its records; a line that does not agree with its records, an error.
        assert_eq!(m.gimg, vec![None]);
        let with = format!("{ok}frame.0.gimg=gimg-0.bin images=1 bytes=64\ngimg.0.0=base=400100000 vkformat=37 width=4 height=4 layers=1 levels=1 offset=0 bytes=64 fnv=00000000000000ab\n");
        let g = Meta::parse(&with).unwrap().gimg[0].clone().unwrap();
        assert_eq!((g.bytes, g.recs.len(), g.recs[0].base, g.recs[0].fnv), (64, 1, 0x4_0010_0000, 0xab));
        assert!(Meta::parse(&with.replace("images=1", "images=2")).is_err());
        // The names the device's images cover (`gpu.<i>.<k>`) join the frame's holes after its hole lines, as the reader's markers.
        let named = format!("{ok}hole.0.0=read_after_cpu_wait 1000
gpu.0.0=target_depth 400100000
gpu.0.1=target_dcc 7000
");
        let h = &Meta::parse(&named).unwrap().holes[0];
        assert_eq!(h, &vec![("read_after_cpu_wait".to_string(), 0x1000), ("target_depth".to_string(), 0x4_0010_0000), ("target_dcc".to_string(), 0x7000)]);
        assert!(Meta::parse(&format!("{ok}gpu.0.0=target_depth
")).is_err());
        // A frame whose file holds the texels of an image names its base GPU contents where no line does (`gpu_image_contents`).
        let synth = Meta::parse(&with).unwrap();
        assert_eq!(synth.holes[0], vec![("gpu_image_contents".to_string(), 0x4_0010_0000)]);
        // NFSAVE3: the new lines parse; the base of a record gets no `gpu_image_contents` name of its own (NFSAVE2 keeps that rule).
        let v3 = format!("{}{with}metab.0.0=9000 1000 dcc
metab.0.1=a000 2000 htile
note.0.0=gpu_image_levels_not_saved 400100000 levels 9..=11 of the T#
frame.0.cpur=cpur-0.bin releases=2 versions=5
", "").replace("NFSAVE1", "NFSAVE3");
        let m3 = Meta::parse(&v3).unwrap();
        assert_eq!((m3.metab[0].clone(), m3.cpur[0], m3.notes[0][0].2.as_str()), (vec![(0x9000, 0x1000, "dcc".to_string()), (0xa000, 0x2000, "htile".to_string())], Some((2, 5)), "levels 9..=11 of the T#"));
        assert!(m3.holes[0].is_empty(), "{:?}", m3.holes);
        assert!(Meta::parse(&v3.replace("NFSAVE3", "NFSAVE2")).unwrap().holes[0].iter().any(|(n, _)| n == "gpu_image_contents"));
        assert!(Meta::parse(&v3.replace("htile", "stencil")).is_err() && Meta::parse(&v3.replace("releases=2", "releases=x")).is_err());
        // The lines the save tool writes read back: `render` of a frame with covered names, `parse` of it.
        let f = crate::gpu::native_frame::savefmt::FrameMeta { flip: 7, display: None, holes: vec![("cpu_rewrote_between_reads".into(), 0x2000)], gpu: vec![("target_depth".into(), 0x3000), ("target_dcc".into(), 0x4000)], cpuw: None, cpuv: None, nonres: vec![], gimg: None, ..Default::default() };
        let text = crate::gpu::native_frame::savefmt::Meta { screen: "t".into(), exe: "x.exe".into(), frames: vec![f] }.render();
        let back = Meta::parse(&text).unwrap();
        assert_eq!(back.holes[0], vec![("cpu_rewrote_between_reads".to_string(), 0x2000), ("target_depth".to_string(), 0x3000), ("target_dcc".to_string(), 0x4000)]);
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
        // Every write of the walk is noted for the readers that remember what they read; a read changes nothing.
        let vers = host.versions();
        let s0 = vers.stamp();
        assert_eq!(host.rd32(saved), 0x1111_1111);
        assert!(vers.unchanged(&[(saved, 4)], s0));
        host.wr32(saved, 0xDEAD_BEEF);
        assert!(!vers.unchanged(&[(saved, 4)], s0), "the written page");
        assert!(vers.unchanged(&[(unsaved, 4)], s0), "another page");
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
        let s1 = vers.stamp();
        host.reset(0).unwrap();
        assert!(!vers.unchanged(&[], s1), "a run's reset changes everything");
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

    /// Where it matters: a block that inflated for the first read and no longer inflates at a reset (the file went bad since) is
    /// a named hole (`block_unreadable`) from then on, never zeros made up for it, while a block that still inflates is put back.
    #[test]
    fn a_block_that_does_not_inflate_again_at_a_reset_is_a_named_hole() {
        let dir = temp_dir("reinflate");
        let (a, b) = (vec![0x31u8; 65536], vec![0x32u8; 65536]);
        write(&dir, "title", &[TestFrame { flip: 1, display: display(), trace: trace_of(B, &[]), blocks: vec![(B, a), (B + 0x1_0000, b)] }], Deflate::Zlib);
        let host = FileHost::new(open(&dir), 0).unwrap();
        // Both blocks inflate for their first read, and the walk writes into each.
        assert_eq!(host.rd32(B), 0x3131_3131);
        assert_eq!(host.rd32(B + 0x1_0000), 0x3232_3232);
        host.wr32(B + 0x20, 0xDEAD_BEEF);
        host.wr32(B + 0x1_0020, 0xDEAD_BEEF);
        // The second block's bytes go bad in blocks.bin (the first record's compressed length is where the second starts).
        let idx = std::fs::read(dir.join("blocks.idx")).unwrap();
        let second_off = u64::from_le_bytes(idx[IDX_RECORD + 16..IDX_RECORD + 24].try_into().unwrap()) as usize;
        let mut bin = std::fs::read(dir.join("blocks.bin")).unwrap();
        for x in &mut bin[second_off + 4..second_off + 12] {
            *x ^= 0xFF;
        }
        std::fs::write(dir.join("blocks.bin"), &bin).unwrap();
        host.reset(0).unwrap();
        assert!(host.holes().is_empty());
        assert_eq!(host.rd32(B + 0x20), 0x3131_3131, "the block that still inflates is put back");
        assert!(host.holes().is_empty());
        assert_eq!(host.rd32(B + 0x1_0020), 0, "the block that does not is unknown, not made up");
        let h = host.holes();
        assert_eq!(h.len(), 1);
        assert_eq!((h[0].kind, h[0].start), (HOLE_BLOCK_UNREADABLE, B + 0x1_0000));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Where it matters: blocks the upload inflated and the host adopted are read without another inflate, at every address that
    /// lists them; where it must change nothing: a block the walk already wrote into keeps its write, and what the host reads is
    /// the same bytes either way.
    #[test]
    fn a_block_the_upload_inflated_is_adopted_by_the_host_and_read_without_inflating() {
        let dir = temp_dir("adopt");
        let (a, b) = (vec![0x51u8; 65536], vec![0x52u8; 65536]);
        // The same block listed at two addresses, and one more.
        write(&dir, "title", &[TestFrame { flip: 1, display: display(), trace: trace_of(B, &[]), blocks: vec![(B, a.clone()), (B + 0x1_0000, a.clone()), (B + 0x2_0000, b)] }], Deflate::Zlib);
        let host = FileHost::new(open(&dir), 0).unwrap();
        host.wr32(B + 0x2_0020, 0xCAFE_F00D);
        host.set_adopt_inflated(true);
        let index = host.adopt_index().expect("on");
        let hashes: Vec<u64> = index.keys().copied().collect();
        let lost = host.save().inflate_each(&hashes, |k, d| host.adopt_block(&index, hashes[k], d));
        assert!(lost.is_empty());
        host.set_adopt_inflated(false);
        assert!(host.adopt_index().is_none());
        let inflated = host.save().inflated.load(Ordering::Relaxed);
        assert_eq!(inflated, 2, "one inflate per distinct block");
        assert_eq!(host.rd32(B + 0x40), 0x5151_5151);
        assert_eq!(host.rd32(B + 0x1_0040), 0x5151_5151, "the second address of the same block");
        assert_eq!(host.rd32(B + 0x2_0020), 0xCAFE_F00D, "the walk's write over an adopted address stays");
        assert_eq!(host.rd32(B + 0x2_0040), 0x5252_5252);
        assert!(host.holes().is_empty());
        assert_eq!(host.save().inflated.load(Ordering::Relaxed), inflated + 1, "only the block the walk had written into was inflated for its read");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The blocks are inflated once each and handed to the sink by their place in the list; one that does not inflate is returned
    /// by name and the sink never sees it.
    #[test]
    fn inflate_each_gives_every_block_once_and_names_the_one_that_fails() {
        let dir = temp_dir("each");
        let blocks: Vec<(u64, Vec<u8>)> = (0..6u64).map(|i| (B + i * 0x1_0000, vec![0x40 + i as u8; 65536])).collect();
        write(&dir, "title", &[TestFrame { flip: 1, display: display(), trace: trace_of(B, &[]), blocks: blocks.clone() }], Deflate::Zlib);
        let idx = std::fs::read(dir.join("blocks.idx")).unwrap();
        let off = u64::from_le_bytes(idx[IDX_RECORD + 16..IDX_RECORD + 24].try_into().unwrap()) as usize;
        let mut bin = std::fs::read(dir.join("blocks.bin")).unwrap();
        for x in &mut bin[off + 4..off + 12] {
            *x ^= 0xFF;
        }
        std::fs::write(dir.join("blocks.bin"), &bin).unwrap();
        let save = open(&dir);
        let list = save.frame_blocks(0).unwrap();
        let hashes: Vec<u64> = blocks.iter().map(|(a, _)| list[a]).collect();
        let seen: Mutex<Vec<(usize, u8, usize)>> = Mutex::new(Vec::new());
        let lost = save.inflate_each(&hashes, |k, d| seen.lock().push((k, d[0], d.len())));
        let mut seen = seen.into_inner();
        seen.sort_unstable();
        assert_eq!(lost.len(), 1);
        assert_eq!((lost[0].0, lost[0].1), (1, HOLE_BLOCK_UNREADABLE));
        let want: Vec<(usize, u8, usize)> = (0..6).filter(|&k| k != 1).map(|k| (k, 0x40 + k as u8, 65536)).collect();
        assert_eq!(seen, want);
        assert_eq!(save.inflated.load(Ordering::Relaxed), 6, "each block was inflated once");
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

    /// The file host without its in-place views: every reader read goes dword by dword, as it did before the views.
    struct NoView(Arc<FileHost>);

    impl Host for NoView {
        fn valid(&self, a: u64, len: u64) -> bool {
            self.0.valid(a, len)
        }
        fn mapped(&self, a: u64, len: u64) -> bool {
            self.0.mapped(a, len)
        }
        fn rd32(&self, a: u64) -> u32 {
            self.0.rd32(a)
        }
        fn rd64(&self, a: u64) -> u64 {
            self.0.rd64(a)
        }
        fn wr32(&self, a: u64, v: u32) {
            self.0.wr32(a, v)
        }
        fn wr64(&self, a: u64, v: u64) {
            self.0.wr64(a, v)
        }
        fn fill32(&self, a: u64, v: u32, dwords: u64) {
            self.0.fill32(a, v, dwords)
        }
        fn copy(&self, dst: u64, src: u64, bytes: u64) {
            self.0.copy(dst, src, bytes)
        }
        fn clock(&self) -> u64 {
            self.0.clock()
        }
        fn shutting_down(&self) -> bool {
            false
        }
        fn eop(&self, ctx: u32) {
            self.0.eop(ctx)
        }
        fn flip(&self, handle: i32, index: i32, arg: i64) -> Result<FlipInfo, i32> {
            self.0.flip(handle, index, arg)
        }
        fn display_busy(&self, handle: i32, index: i32) -> bool {
            self.0.display_busy(handle, index)
        }
        fn note_flip(&self) -> u64 {
            self.0.note_flip()
        }
        fn pause(&self, spins: u32) {
            self.0.pause(spins)
        }
        fn wait_budget(&self) -> Duration {
            Duration::ZERO
        }
    }

    /// A frame whose commands load register tables (in the saved block, across its end, and in an unsaved range) and
    /// whose submission buffer is longer than the fetch size (so the packets are read as they execute).
    fn table_frame() -> (PathBuf, Vec<u32>, u64) {
        let saved = B + 0x1_0000;
        let cmd = B + 0x10_0000;
        let mut block = vec![0u8; 65536];
        // Pairs {register, value} at 0x100 (3 pairs), and at the very end of the block: one inside, one past it.
        for (i, (r, v)) in [(5u32, 0x111u32), (0x10003, 0x222), (7, 0x333)].into_iter().enumerate() {
            block[0x100 + 8 * i..0x100 + 8 * i + 4].copy_from_slice(&r.to_le_bytes());
            block[0x100 + 8 * i + 4..0x100 + 8 * i + 8].copy_from_slice(&v.to_le_bytes());
        }
        block[65528..65532].copy_from_slice(&9u32.to_le_bytes());
        block[65532..65536].copy_from_slice(&0x444u32.to_le_bytes());
        let ld = |op: u32, t: u64, n: u32| pkt(op, &[lo(t), hi(t), n]);
        let mut parts = vec![
            ld(op::LOAD_CONTEXT_REG_INDEX, saved + 0x100, 3),
            ld(op::LOAD_SH_REG_INDEX, saved + 65528, 2),
            ld(op::LOAD_UCONFIG_REG, B + 0x7_0000 + 0x40, 2),
        ];
        for k in 0..300u32 {
            parts.push(pkt(op::SET_CONTEXT_REG, &[0x100 + (k & 0xFF), k, k + 1]));
        }
        parts.push(ld(op::LOAD_CONTEXT_REG_INDEX, saved + 0x100, 2));
        let stream = cat(&parts);
        assert!(stream.len() > 512 + 300, "a buffer longer than the fetch size");
        let dir = temp_dir("tables");
        write(&dir, "title", &[TestFrame { flip: 1, display: display(), trace: trace_of(cmd, &stream), blocks: vec![(saved, block)] }], Deflate::Zlib);
        (dir, stream, cmd)
    }

    fn run_tables(host: Arc<dyn Host>, stream: &[u32], cmd: u64, put: &dyn Fn(u64, &[u32])) -> Reader {
        put(cmd, stream);
        let mut r = Reader::new("gfx", crate::gpu::GFX, false, host, Arc::new(LabelBook::default()));
        r.run(cmd, stream.len() as u32);
        r
    }

    #[test]
    fn register_tables_and_long_buffers_read_in_place_equal_dword_by_dword() {
        let (dir, stream, cmd) = table_frame();
        let save = open(&dir);
        let direct = Arc::new(FileHost::new(save.clone(), 0).unwrap());
        let a = run_tables(direct.clone(), &stream, cmd, &|x, w| direct.put(x, w));
        let plain = Arc::new(FileHost::new(save.clone(), 0).unwrap());
        let view_less: Arc<dyn Host> = Arc::new(NoView(plain.clone()));
        let b = run_tables(view_less, &stream, cmd, &|x, w| plain.put(x, w));
        // The registers, the counts and the named holes are the same.
        assert_eq!((&a.regs.ctx, &a.regs.sh, &a.regs.uc), (&b.regs.ctx, &b.regs.sh, &b.regs.uc));
        assert_eq!((a.counts.packets, a.counts.draws), (b.counts.packets, b.counts.draws));
        assert_eq!(direct.holes(), plain.holes());
        assert_eq!(a.reg(Space::Ctx, 5), 0x111);
        assert_eq!(a.reg(Space::Ctx, 0x10003 & 0xFFFF), 0x222, "the register index is masked to 16 bits");
        assert_eq!(a.reg(Space::Ctx, 0x1FF), 255);
        // The table across the block's end: its first pair is read, the second is outside the saved bytes and named.
        assert_eq!(a.reg(Space::Sh, 9), 0x444);
        let h = direct.holes();
        assert!(h.iter().any(|x| x.kind == HOLE_UNSAVED_READ && x.start == B + 0x2_0000), "{h:?}");
        assert!(h.iter().any(|x| x.kind == HOLE_UNSAVED_READ && x.start == B + 0x7_0000), "{h:?}");
        assert_eq!(h.len(), 2, "{h:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_view_is_given_only_for_bytes_that_are_all_known_and_names_nothing() {
        let dir = temp_dir("view");
        let mut block = vec![0u8; 65536];
        block[..16].copy_from_slice(&bytes_of(&[1, 2, 3, 4]));
        write(&dir, "title", &[TestFrame { flip: 1, display: display(), trace: trace_of(B, &[]), blocks: vec![(B + 0x1_0000, block), (B + 0x3_0000, vec![9u8; 100])] }], Deflate::Zlib);
        let host = FileHost::new(open(&dir), 0).unwrap();
        let saved = B + 0x1_0000;
        assert!(host.view(saved, 4).is_none(), "a block not read yet is not in place: the reader reads dwords, which inflates it");
        assert_eq!(host.rd32(saved), 1);
        let v = host.view(saved, 4).expect("known bytes, one block");
        assert_eq!(v.to_vec(), vec![1, 2, 3, 4]);
        assert_eq!(v.get(3), 4);
        // Across the end of the block, into unsaved bytes: no view, and asking named no hole.
        assert!(host.view(saved + 65532, 2).is_none());
        assert!(host.view(B + 0x5_0000, 1).is_none());
        // A short block: only its saved bytes.
        assert_eq!(host.rd32(B + 0x3_0000), 0x0909_0909);
        assert!(host.view(B + 0x3_0000, 25).is_some());
        assert!(host.view(B + 0x3_0000, 26).is_none());
        assert!(host.holes().is_empty(), "{:?}", host.holes());
        // The words the replay wrote are known wherever they are, and the view shows them.
        host.put(B + 0x6_0010, &[7, 8, 9]);
        assert_eq!(host.view(B + 0x6_0010, 3).unwrap().to_vec(), vec![7, 8, 9]);
        assert!(host.view(B + 0x6_0010, 4).is_none());
        assert!(host.holes().is_empty());
        // After a reset the writes are gone.
        host.reset(0).unwrap();
        assert!(host.view(B + 0x6_0010, 3).is_none());
        assert_eq!(host.view(saved, 4).unwrap().to_vec(), vec![1, 2, 3, 4]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_write_does_not_inflate_a_block_and_the_saved_bytes_merge_under_it() {
        let dir = temp_dir("merge");
        write(&dir, "title", &[TestFrame { flip: 1, display: display(), trace: trace_of(B, &[]), blocks: vec![(B, vec![0x11u8; 65536])] }], Deflate::Zlib);
        let host = FileHost::new(open(&dir), 0).unwrap();
        host.wr32(B + 0x20, 0xDEAD_BEEF);
        assert_eq!(host.save().inflated.load(Ordering::Relaxed), 0, "a write alone inflates nothing");
        assert_eq!(host.rd32(B + 0x20), 0xDEAD_BEEF, "the written word is known without the saved data");
        assert_eq!(host.save().inflated.load(Ordering::Relaxed), 0);
        assert_eq!(host.rd32(B + 0x24), 0x1111_1111, "a byte the replay did not write is the saved one");
        assert_eq!(host.rd32(B + 0x20), 0xDEAD_BEEF, "and the merge did not undo the write");
        assert_eq!(host.save().inflated.load(Ordering::Relaxed), 1);
        assert!(host.holes().is_empty());
        host.reset(0).unwrap();
        assert_eq!(host.rd32(B + 0x20), 0x1111_1111);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn every_listed_block_is_reachable_and_a_read_outside_them_is_still_named() {
        let dir = temp_dir("reach");
        let blocks: Vec<(u64, Vec<u8>)> = (0..40u64).map(|i| (B + 0x10_0000 + i * 0x1_0000 * 3, vec![i as u8 + 1; 65536])).collect();
        write(&dir, "title", &[TestFrame { flip: 1, display: display(), trace: trace_of(B, &[]), blocks: blocks.clone() }], Deflate::Zlib);
        let host = FileHost::new(open(&dir), 0).unwrap();
        // The blocks, in any order, none read before.
        for (a, d) in blocks.iter().rev() {
            assert_eq!(host.rd32(*a + 0x1234), u32::from_ne_bytes([d[0]; 4]));
        }
        assert!(host.holes().is_empty());
        // The gaps between them, and addresses far from any block (the top of the guest range and past it).
        for a in [B + 0x10_0000 + 0x1_0000, B + 0x10_0000 + 0x2_0000, B, crate::mem::GUEST_END - 0x1_0000, crate::mem::GUEST_END + 0x5_0000] {
            assert_eq!(host.rd32(a + 8), 0);
            assert_eq!(host.rd64(a + 8), 0);
        }
        let h = host.holes();
        assert_eq!(h.len(), 5, "{h:?}");
        assert!(h.iter().all(|x| x.kind == HOLE_UNSAVED_READ && x.reads == 2), "{h:?}");
        // A write far outside lands and is known; the neighbouring byte is still a hole.
        host.wr32(crate::mem::GUEST_END + 0x5_0010, 77);
        assert_eq!(host.rd32(crate::mem::GUEST_END + 0x5_0010), 77);
        assert_eq!(host.holes().len(), 5);
        assert_eq!(host.rd32(crate::mem::GUEST_END + 0x5_0014), 0);
        assert_eq!(host.holes().iter().find(|x| x.start == crate::mem::GUEST_END + 0x5_0000).unwrap().reads, 3);
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    fn fixrsparse_map_generations_do_not_prove_submission_order() {
        use super::super::compute::GuestRange;

        let header = "format=NFSAVE4\nscreen=test\nexe=test.exe\nframes=2\nframe.0.flip=1\nframe.1.flip=2\n";
        let capture = |lines: &str| Meta::parse(&format!("{header}{lines}")).unwrap();
        let a = "frame.0.maps=maps-0.bin records=0 gen=7..10 changes_known=1 cls=cls-0.bin\n";
        let b = "frame.1.maps=maps-1.bin records=0 gen=10..11 changes_known=1 cls=cls-1.bin\n";
        let changes = "mapchg.0.0=8 10000 14000 unmap\nmapchg.0.1=9 14000 18000 host-write\nmapchg.0.2=10 20000 24000\nmapchg.1.0=11 28000 2c000 map 1 10 40000\n";
        let joined = format!("{a}{b}{changes}");
        let range = |base| GuestRange { base, len: 0x4000 };
        let exact = capture(&joined).sparse_map_evidence(&[0, 1]);
        assert!(exact.may_change(range(0x1_0000), false)); // unmap
        assert!(!exact.may_change(range(0x1_4000), false)); // a host write preserves color residency
        assert!(exact.may_change(range(0x1_4000), true)); // it may still touch depth backing
        assert!(exact.may_change(range(0x2_0000), false)); // range-only change
        assert!(exact.may_change(range(0x2_8000), false)); // later frame map
        assert!(!exact.may_change(range(0x2_4000), false)); // touching edges do not overlap

        for incomplete in [String::new(), joined.replace("changes_known=1", "changes_known=0"),
            joined.replace("gen=10..11", "gen=11..11"), joined.replace("=9 14000", "=10 14000"),
            format!("{joined}prt.1.0=0 10000 4000\n")]
        {
            let proof = capture(&incomplete).sparse_map_evidence(&[0, 1]);
            assert!(matches!(proof, SparseMapEvidence::Incomplete), "{incomplete}");
            assert!(proof.may_change(range(0x3_0000), false));
        }
    }

    /// A save written with the map table reads back through `Save` (records, class bytes, apertures, changes); one without the lines
    /// reads as before; an aperture index 3 or a missing file the meta names is refused.
    #[test]
    fn the_save_reads_the_map_table_and_old_saves_read_as_before() {
        use crate::gpu::native_frame::savefmt as sf;
        use crate::mem::{MapRec, VmaKind};
        let dir = temp_dir("maps");
        let stream = cat(&[flip()]);
        let frame = |blocks: Vec<(u64, Vec<u8>)>| TestFrame { flip: 1, display: display(), trace: trace_of(B + 0x10_0000, &stream), blocks };
        write(&dir, "title", &[frame(vec![(B + 0x1_0000, vec![1u8; 64]), (B + 0x3_0000, vec![2u8; 64])]), frame(vec![(B + 0x1_0000, vec![1u8; 64])])], Deflate::Zlib);
        // No map lines yet: an old save.
        let old = open(&dir);
        assert_eq!((old.maps(0).unwrap(), old.block_classes(0).unwrap(), old.meta.maps.clone(), old.meta.prt.clone(), old.meta.mapchg.clone()), (None, None, vec![None, None], vec![vec![], vec![]], vec![vec![], vec![]]));
        let recs = vec![
            MapRec { start: B, size: 0x2_0000, phys: 0x10_0000, prot: 0x33, mtype: 3, kind: VmaKind::Direct.code(), flags: 0 },
            MapRec { start: B + 0x2_0000, size: 0x1_0000, phys: 0, prot: 0x10, mtype: 0, kind: VmaKind::Flexible.code(), flags: 0 },
        ];
        sf::write_maps(&dir, 0, &recs).unwrap();
        let cls = vec![sf::class_byte(VmaKind::Direct.code(), 0x33), sf::CLS_UNMAPPED];
        sf::write_cls(&dir, 0, &cls).unwrap();
        let meta = std::fs::read_to_string(dir.join("meta.txt")).unwrap();
        let lines = "frame.0.maps=maps-0.bin records=2 gen=7..9 changes_known=1 cls=cls-0.bin\nprt.0.0=0 1000000000 ec00000000\nprt.0.1=2 4000 8000\nmapchg.0.0=8 10000 14000\n";
        // (A frame's lines come before the next frame's keys: order does not matter to the reader.)
        std::fs::write(dir.join("meta.txt"), format!("{meta}{lines}")).unwrap();
        let s = open(&dir);
        assert_eq!(s.maps(0).unwrap(), Some(recs.clone()));
        assert_eq!(s.block_classes(0).unwrap(), Some(cls));
        assert_eq!((s.maps(1).unwrap(), s.block_classes(1).unwrap()), (None, None), "frame 1 names none");
        assert_eq!(s.meta.maps[0], Some(sf::MapsMeta { records: 2, gen0: 7, gen1: 9, changes_known: true }));
        assert_eq!(s.meta.prt[0], vec![(0, 0x10_0000_0000, 0xec_0000_0000), (2, 0x4000, 0x8000)]);
        assert_eq!(s.meta.mapchg[0], vec![(8, 0x1_0000, 0x1_4000)]);
        // The same lines without the files, an index 3, and a wrong count are refused.
        std::fs::remove_file(dir.join("cls-0.bin")).unwrap();
        assert!(open(&dir).block_classes(0).is_err(), "a named file that is missing is not an empty list");
        std::fs::write(dir.join("meta.txt"), format!("{meta}{}", lines.replace("prt.0.1=2", "prt.0.1=3"))).unwrap();
        assert!(Save::open(&dir).is_err(), "an aperture index 3");
        std::fs::write(dir.join("meta.txt"), format!("{meta}{}", lines.replace("records=2", "records=3"))).unwrap();
        assert!(open(&dir).maps(0).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A save written with the hold pages and the GPU write ranges reads them back through `Save`; one without the lines reads None as
    /// before; a count or a byte total the meta does not match, a missing file and an overlapping list are refused.
    #[test]
    fn the_save_reads_the_hold_pages_and_gpu_write_ranges_and_old_saves_read_none() {
        use crate::gpu::native_frame::savefmt as sf;
        let dir = temp_dir("holdw");
        let stream = cat(&[flip()]);
        let frame = |blocks: Vec<(u64, Vec<u8>)>| TestFrame { flip: 1, display: display(), trace: trace_of(B + 0x10_0000, &stream), blocks };
        write(&dir, "title", &[frame(vec![(B + 0x1_0000, vec![1u8; 64])]), frame(vec![(B + 0x1_0000, vec![1u8; 64])])], Deflate::Zlib);
        let old = open(&dir);
        assert_eq!((old.cpu_hold_pages(0).unwrap(), old.gpu_writes(0).unwrap(), old.meta.cpuh.clone(), old.meta.gpuw.clone()), (None, None, vec![None, None], vec![None, None]));
        let pages = sf::normalise_pages(&[B + 0x5000, B + 0x6000, B + 0x6008]);
        let ranges = sf::merge_ranges(&[(B + 0x2_0000, 0x1000), (B + 0x2_0800, 0x1000), (B + 0x9_0000, 0x10)]);
        sf::write_cpuh_pages(&dir, 0, &pages).unwrap();
        sf::write_gpuw_ranges(&dir, 0, &ranges).unwrap();
        let meta = std::fs::read_to_string(dir.join("meta.txt")).unwrap();
        let lines = format!("frame.0.cpuh=cpuh-0.pages pages=2\nframe.0.gpuw=gpuw-0.ranges ranges=2 bytes={}\n", ranges.iter().map(|r| r.1 - r.0).sum::<u64>());
        std::fs::write(dir.join("meta.txt"), format!("{meta}{lines}")).unwrap();
        let s = open(&dir);
        assert_eq!(s.cpu_hold_pages(0).unwrap(), Some(pages));
        assert_eq!(s.gpu_writes(0).unwrap(), Some(ranges.clone()));
        assert_eq!((s.cpu_hold_pages(1).unwrap(), s.gpu_writes(1).unwrap()), (None, None), "frame 1 names none");
        assert_eq!((s.meta.cpuh[0], s.meta.gpuw[0]), (Some(2), Some((2, 0x1800 + 0x10))));
        // A count the file does not hold, a byte total that differs, a file that is missing, an overlapping list.
        std::fs::write(dir.join("meta.txt"), format!("{meta}{}", lines.replace("pages=2", "pages=3"))).unwrap();
        assert!(open(&dir).cpu_hold_pages(0).is_err());
        std::fs::write(dir.join("meta.txt"), format!("{meta}{}", lines.replace("ranges=2", "ranges=3"))).unwrap();
        assert!(open(&dir).gpu_writes(0).is_err());
        std::fs::write(dir.join("meta.txt"), format!("{meta}{lines}")).unwrap();
        let le = |v: &[u64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        std::fs::write(dir.join("gpuw-0.ranges"), le(&[0x1000, 0x3000, 0x2000, 0x4000])).unwrap();
        assert!(open(&dir).gpu_writes(0).is_err(), "overlapping");
        std::fs::remove_file(dir.join("cpuh-0.pages")).unwrap();
        assert!(open(&dir).cpu_hold_pages(0).is_err(), "a named file that is missing is not an empty list");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
