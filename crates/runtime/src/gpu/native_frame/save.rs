//! The saved-frame tool (save side): finds the guest memory one frame touches and writes it, the frame's commands,
//! each queue's registers at the frame's start and the old core's picture as an NFSAVE2 save (`savefmt`).
//!
//! Run in an old-core boot (`DS_NATIVE_FRAME` unset; the old core draws as it does). `gpu::replay` holds the title at
//! frame boundaries, lets the old core run one frame (recording its CP writes and the command words it fetched), and
//! when the queues are idle calls `analyse`: a dry run of the native `Reader` over the frame's commands on a
//! recording host. The host never blocks and never touches the guest: CP reads are logged by 64 KiB block, writes go
//! to an overlay, waits are answered from the overlay or refused at once. A collector at every draw and dispatch adds
//! what the commands point at (descriptor chains, V#/T#/S# extents, constant buffers, index buffers, indirect
//! arguments, shader code) using the old core's own stage preparation over the native register file. What the
//! collector cannot size or does not hold is a named hole, never a guess.
//!
//! Registers: each queue's whole register state at the hold before the frame (`replay`'s `Ctl::Seed`) seeds its reader
//! in the dry walk and, from the file, in the replay.
//!
//! Frame-start content: the blocks earlier frames touched are copied at the hold before the frame (`StartCopy`). At
//! the end hold a touched block in that copy is the live bytes with the copy laid over the frame's own effects (its CP
//! writes, the GPU's declared writes, the command words the CP fetched; the replay redoes those itself).
//!
//! The CPU's writes: the title runs on while the frame is recorded, so a live byte may be newer than what a command read.
//! `replay` resets the CPU's write marks at the hold and at every submission (`mem::save_take`), copies the pages found
//! written at each take (`CpuTakes`: version `i` of a page is its bytes as submission `i` was queued) and takes the tail
//! at the frame's end. A byte a submission reads then has the content of the latest version at or before it; a page
//! first written after its first read has the hold's copy; a page never written is the live bytes. What stays unknown is
//! named: `cpu_start_not_saved` (written after its first read and not in the copy), `cpu_rewrote_between_reads` (two
//! submissions that read it saw different bytes; the first one's are saved), `read_after_cpu_wait` (a queue waited on a
//! label the frame does not write, and the CPU wrote the page after the read's submission), `cpu_version_not_kept` (the
//! version cap was reached), `cpu_take_failed`, and `cpu_write_after_frame` (written after the tail take, while the frame
//! was analysed and written, and saved from live memory) and `cpu_write_unseen` (at the frame's end a page of a saved block
//! differs from what the tool predicts there, its last kept version or the hold's copy, and no take reported it: a writer
//! write watching does not see; `unseen_candidates`). Other holes: `gpu_write_not_undone`, `cp_write_not_undone` (blocks
//! outside the copy only), `gpu_home_not_written_back`, `pred_open_at_start`, `regs_walk_differs`.

use super::effects::{FlipInfo, Host, LabelBook};
use super::reader::{CommandCtx, CommandHook, Reader};
use super::regs::Regs;
use super::savefmt::{self, BLOCK, BlockStore, CpuVer, FrameMeta, RegSeed};
use super::trace::{SharedBuf, TraceWriter};
use super::FlipSink;
use crate::gpu::shaders::{self, Prepared, RegRead, Resolved};
use crate::hle::libs::agc_cmd::op;
use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

// ---------------------------------------------------------------------------------------------
// Guest memory, and the layers over it
// ---------------------------------------------------------------------------------------------

/// The guest memory the tool reads (the live process, or a fake in tests).
pub trait GuestMem: Send + Sync {
    fn valid(&self, a: u64, len: u64) -> bool;
    fn mapped(&self, a: u64, len: u64) -> bool;
    /// Reads `out.len()` bytes at `a` (the caller checked `mapped`).
    fn read(&self, a: u64, out: &mut [u8]);
    /// Reads `out.len()` bytes at `a` only if every byte can be read without ever waiting on another thread (a page the host
    /// holds is not read); false, and `out` unspecified, otherwise. For memory the tool copies that no command named.
    fn read_unheld(&self, a: u64, out: &mut [u8]) -> bool {
        self.read(a, out);
        true
    }
    /// The end of the run of adjacent accessible mappings holding `a`.
    fn span_end(&self, a: u64) -> Option<u64>;
    /// Whether every byte of [a, a + len) lies inside one partially-resident-texture aperture the title set
    /// (`sceKernelSetPrtAperture`): unmapped pages there are non-resident. No source defines what the console returns for a fetch of one
    /// (only `BLEND_ZERO_PRT` set defines zero; the title never sets it; `PRT_DEFAULT` does not exist; KB R548, R553), and owner G391 (12-10) rules
    /// that the engine does not stop for want of a console: the read is accepted and gets the device's value for a non-resident region (Vulkan
    /// `residencyNonResidentStrict`: "as if the resource was populated with 0"), counted by image format as `prt_nonresident_device_value`.
    /// No aperture: false.
    fn prt(&self, _a: u64, _len: u64) -> bool {
        false
    }
    /// The reach of a pointer no proof bounds (`ptrext`): the run of GPU-readable mappings in the game's own map table from `a`, cut at
    /// the shader's 32-bit length. The default (memory with no map table): `global_extent_no_map_table`.
    fn pointer_extent(&self, _a: u64) -> Result<u64, &'static str> {
        Err(super::ptrext::name::GLOBAL_EXTENT_NO_MAP_TABLE)
    }
}

pub struct LiveMem;

impl GuestMem for LiveMem {
    fn valid(&self, a: u64, len: u64) -> bool {
        a >= crate::mem::GUEST_BASE && a.checked_add(len).is_some_and(|e| e <= crate::mem::GUEST_END)
    }
    fn mapped(&self, a: u64, len: u64) -> bool {
        self.valid(a, len) && crate::mem::readable(a, len)
    }
    fn read(&self, a: u64, out: &mut [u8]) {
        unsafe { std::ptr::copy_nonoverlapping(a as *const u8, out.as_mut_ptr(), out.len()) }
    }
    fn read_unheld(&self, a: u64, out: &mut [u8]) -> bool {
        crate::gpu::replay::read_whole_unheld(a, out)
    }
    fn span_end(&self, a: u64) -> Option<u64> {
        crate::mem::readable_span(a).map(|(_, e)| e)
    }
    fn pointer_extent(&self, a: u64) -> Result<u64, &'static str> {
        super::ptrext::live_map_extent(a, false).map(|n| n.min(super::ptrext::SHADER_LEN_MAX))
    }

    fn prt(&self, a: u64, len: u64) -> bool {
        let end = a.saturating_add(len);
        crate::hle::kernel::ps5::PRT_APERTURES.lock().iter().any(|&(b, n)| n != 0 && b <= a && end <= b.saturating_add(n))
    }
}

const PAGE: u64 = 4096;

struct Page {
    data: [u8; PAGE as usize],
    have: [u8; PAGE as usize / 8],
}

/// Bytes laid over guest memory (sparse, 4 KiB pages with a per-byte mask).
#[derive(Default)]
pub struct ByteOverlay {
    pages: HashMap<u64, Box<Page>>,
}

impl ByteOverlay {
    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    pub fn write(&mut self, a: u64, bytes: &[u8]) {
        let mut at = a;
        let mut rest = bytes;
        while !rest.is_empty() {
            let off = (at % PAGE) as usize;
            let n = rest.len().min(PAGE as usize - off);
            let p = self.pages.entry(at / PAGE).or_insert_with(|| Box::new(Page { data: [0; PAGE as usize], have: [0; PAGE as usize / 8] }));
            p.data[off..off + n].copy_from_slice(&rest[..n]);
            for k in off..off + n {
                p.have[k / 8] |= 1 << (k % 8);
            }
            at += n as u64;
            rest = &rest[n..];
        }
    }

    /// Copies the overlaid bytes of [a, a + out.len()) into `out`; returns how many bytes were covered.
    pub fn apply(&self, a: u64, out: &mut [u8]) -> usize {
        if self.pages.is_empty() || out.is_empty() {
            return 0;
        }
        let mut covered = 0;
        let end = a + out.len() as u64;
        let mut page = a / PAGE;
        while page * PAGE < end {
            if let Some(p) = self.pages.get(&page) {
                let lo = (page * PAGE).max(a);
                let hi = ((page + 1) * PAGE).min(end);
                for x in lo..hi {
                    let k = (x % PAGE) as usize;
                    if p.have[k / 8] & (1 << (k % 8)) != 0 {
                        out[(x - a) as usize] = p.data[k];
                        covered += 1;
                    }
                }
            }
            page += 1;
        }
        covered
    }
}

/// Blocks copied at a hold: guest memory as it was at the start of a frame.
#[derive(Default)]
pub struct StartCopy {
    /// Block address (64 KiB aligned) to its bytes.
    pub blocks: HashMap<u64, Vec<u8>>,
    /// Blocks where a home still held GPU results not yet in guest memory at the copy.
    pub home_stale: HashSet<u64>,
}

/// Copies the candidate blocks (address, length) up to `cap` raw bytes; a block past the cap, or not mapped now, is
/// left out (the analysis names it). `stale`: whether a home holds unwritten GPU results in the range.
pub fn copy_blocks(cand: &BTreeMap<u64, u32>, mem: &dyn GuestMem, cap: u64, stale: &dyn Fn(u64, u64) -> bool) -> StartCopy {
    let mut c = StartCopy::default();
    let mut total = 0u64;
    for (&addr, &len) in cand {
        if total + len as u64 > cap {
            break;
        }
        if !mem.mapped(addr, len as u64) {
            continue;
        }
        let mut v = vec![0u8; len as usize];
        mem.read(addr, &mut v);
        total += len as u64;
        if stale(addr, len as u64) {
            c.home_stale.insert(addr);
        }
        c.blocks.insert(addr, v);
    }
    c
}

/// What `fill_blocks` did.
#[derive(Default, Debug, PartialEq, Eq)]
pub struct FillStats {
    /// Blocks added to the copy, and their bytes.
    pub added: u64,
    pub bytes: u64,
    /// Blocks left out because the guest cannot be read there now (a page the host holds, an unreadable page).
    pub skipped: u64,
    /// The copy reached its cap: the blocks after the one that did not fit are not in it.
    pub capped: bool,
    /// The blocks left out because a page of them is held by the host (the GPU's newer words are elsewhere): a plain read waits
    /// until the host serves the page, which the caller may do for these (`replay::serve_held_blocks`).
    pub held: Vec<u64>,
}

/// Adds to `copy` every block of `runs` (sorted, disjoint [start, end) guest ranges: the memory the CPU's writes are
/// watched in) that it does not hold, up to `cap` bytes in all. A saved frame reads memory no earlier frame touched, and
/// the CPU may write a page of it after the read: the page's bytes at the hold are then the only source of what the read
/// saw, and a block that is not in the copy names the page `cpu_start_not_saved`. Copying every block of the watched memory
/// covers every page the CPU can be seen to write, whatever the frame reads. A block is left out where a page of it is
/// held by the host or cannot be read (the blocks the frame touches there stay named by the analysis), and from the first
/// block that does not fit the cap. A block starts at a 64 KiB multiple inside its run and is as long as `span_end` says
/// (at most `BLOCK`), the length the analysis uses.
pub fn fill_blocks(copy: &mut StartCopy, runs: &[(u64, u64)], mem: &dyn GuestMem, cap: u64, stale: &dyn Fn(u64, u64) -> bool) -> FillStats {
    let mut st = FillStats::default();
    let mut total: u64 = copy.blocks.values().map(|b| b.len() as u64).sum();
    for &(s, e) in runs {
        let mut key = s.div_ceil(BLOCK) * BLOCK;
        while key < e {
            let at = key;
            key += BLOCK;
            if copy.blocks.contains_key(&at) || !mem.mapped(at, 1) {
                continue;
            }
            let len = (mem.span_end(at).unwrap_or(at + 1) - at).min(BLOCK);
            if total + len > cap {
                st.capped = true;
                return st;
            }
            if !mem.mapped(at, len) {
                st.skipped += 1;
                continue;
            }
            let mut v = vec![0u8; len as usize];
            if !mem.read_unheld(at, &mut v) {
                st.skipped += 1;
                st.held.push(at);
                continue;
            }
            total += len;
            st.added += 1;
            st.bytes += len;
            if stale(at, len) {
                copy.home_stale.insert(at);
            }
            copy.blocks.insert(at, v);
        }
    }
    st
}

/// Sorts and merges ranges [start, end).
fn merged(mut r: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    r.retain(|x| x.1 > x.0);
    r.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(r.len());
    for (s, e) in r {
        match out.last_mut() {
            Some(l) if s <= l.1 => l.1 = l.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

/// Lays the guest bytes kept at the GPU's first write over them (`FrameInput::gpu_before`) into `before`, except over the
/// pages the CPU wrote in the frame. Returns the merged ranges laid: the bytes the save knows the start of.
fn lay_gpu_before(before: &mut ByteOverlay, kept: &[(u64, Vec<u8>)], cpu: Option<&CpuIndex>) -> Vec<(u64, u64)> {
    let mut laid: Vec<(u64, u64)> = Vec::new();
    for (a, bytes) in kept {
        let end = a + bytes.len() as u64;
        // The parts of [a, end) that lie on no page the CPU wrote.
        let mut at = *a;
        while at < end {
            let page = at & !(PAGE - 1);
            let next = (page + PAGE).min(end);
            let cpu_wrote = cpu.is_some_and(|c| c.pages.binary_search_by_key(&page, |p| p.0).is_ok());
            if !cpu_wrote {
                before.write(at, &bytes[(at - a) as usize..(next - a) as usize]);
                match laid.last_mut() {
                    Some(l) if l.1 == at => l.1 = next,
                    _ => laid.push((at, next)),
                }
            }
            at = next;
        }
    }
    merged(laid)
}

/// What the CPU wrote while a frame was recorded (`replay`), by interval: interval `i` is the time between take `i - 1` and
/// take `i`, made as submission `i` was queued (interval 0 starts at the hold); the interval after the last submission is
/// the tail, up to the frame's end.
#[derive(Default)]
pub struct CpuTakes {
    /// (interval, address of a run's first page, the run's pages as they were at that take).
    pub dirty: Vec<(u32, u64, Box<[u8]>)>,
    /// Pages found written whose bytes were not kept (the cap): (interval, page).
    pub lost: Vec<(u32, u64)>,
    /// Pages found written in the tail (their bytes are not needed: no submission reads after the tail).
    pub tail: Vec<u64>,
    /// Takes that failed: their intervals (what the CPU wrote then is unknown).
    pub failed: Vec<u32>,
    /// The order the takes were made in (a counter over all takes, submissions' and releases'): one for each `dirty` run and
    /// each `lost` page, as the takes' order inside one interval. Empty (a save of the tests): the order of the lists.
    pub seqs: Vec<u32>,
    pub lost_seqs: Vec<u32>,
    /// The waits that released while the frame was recorded, each with the take made at its release.
    pub rel: Vec<WaitRel>,
}

/// A wait on a label (WAIT_REG_MEM) of the frame's that the command processor saw released, and the take made then: the CPU's
/// writes up to the release are in the takes up to (`interval`, `seq`). `nth`: how many times its queue had reached the packet
/// `at` before in the frame (a packet a buffer runs again waits again).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaitRel {
    pub queue: u32,
    pub at: u64,
    pub nth: u32,
    pub label: u64,
    pub reference: u64,
    pub interval: u32,
    pub seq: u32,
}

/// Set in the submission number of a read that the walk made after a wait of its queue that could not pass (the CPU or a
/// shader releases the label): the read happened after that release, so the CPU's writes up to then may be what it saw.
const POST_WAIT: u64 = 1 << 31;

/// A read's tag: its submission (bits 0..31), `POST_WAIT`, and in the upper half the wait release the walk knew for that wait
/// (an index into `CpuTakes::rel`, plus one; 0: none).
fn tag_sub(tag: u64) -> u32 {
    (tag & 0x7FFF_FFFF) as u32
}

fn tag_rel(tag: u64) -> u32 {
    (tag >> 32) as u32
}

/// Where a run is not kept.
const NO_RUN: u32 = u32::MAX;
/// The tail's interval number.
const TAIL: u32 = u32::MAX;

/// Which bytes a page has: its live ones, a version (run, page in the run), or the hold's copy.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Sel {
    Live,
    Ver(u32, u32),
    Snap,
}

/// The pages the CPU wrote in the frame, with their versions by interval.
struct CpuIndex {
    takes: Arc<CpuTakes>,
    /// (interval, run, page in the run), by page and interval; run `NO_RUN`: not kept (or the tail).
    ents: Vec<(u32, u32, u32)>,
    /// The take each entry was made by (`CpuTakes::seqs`): the order of the entries of one interval.
    seqs: Vec<u32>,
    /// (page, first entry, end entry), by page.
    pages: Vec<(u64, u32, u32)>,
}

impl CpuIndex {
    fn build(takes: Arc<CpuTakes>) -> CpuIndex {
        // (page, interval, take, run, page in the run)
        let mut flat: Vec<(u64, u32, u32, u32, u32)> = Vec::new();
        for (run, (interval, at, bytes)) in takes.dirty.iter().enumerate() {
            let seq = takes.seqs.get(run).copied().unwrap_or(0);
            for k in 0..bytes.len() / PAGE as usize {
                flat.push((at + k as u64 * PAGE, *interval, seq, run as u32, k as u32));
            }
        }
        flat.extend(takes.lost.iter().enumerate().map(|(n, &(i, p))| (p & !(PAGE - 1), i, takes.lost_seqs.get(n).copied().unwrap_or(0), NO_RUN, 0)));
        flat.extend(takes.tail.iter().map(|&p| (p & !(PAGE - 1), TAIL, u32::MAX, NO_RUN, 0)));
        flat.sort_by_key(|e| (e.0, e.1, e.2));
        let mut ents = Vec::with_capacity(flat.len());
        let mut seqs = Vec::with_capacity(flat.len());
        let mut pages: Vec<(u64, u32, u32)> = Vec::new();
        for (page, interval, seq, run, k) in flat {
            match pages.last_mut() {
                Some(l) if l.0 == page => l.2 += 1,
                _ => pages.push((page, ents.len() as u32, ents.len() as u32 + 1)),
            }
            ents.push((interval, run, k));
            seqs.push(seq);
        }
        CpuIndex { takes, ents, seqs, pages }
    }

    /// The latest entry of page `i` at interval `r` or before.
    fn at(&self, i: usize, r: u32) -> Option<(u32, u32, u32)> {
        let e = &self.ents[self.pages[i].1 as usize..self.pages[i].2 as usize];
        let n = e.partition_point(|x| x.0 <= r);
        n.checked_sub(1).map(|k| e[k])
    }

    /// What the content at read `r` is: the version, or the hold's copy before the first write.
    fn sel_at(&self, i: usize, r: u32) -> Sel {
        sel_of(self.at(i, r))
    }

    /// The latest entry of page `i` made by the take of the wait release `rel` (index into `takes.rel`, plus one; 0: none) or
    /// before it, when the release is later than submission `r`'s own take; else `at(i, r)`: a read after a wait that released
    /// before its submission was queued sees what that submission saw.
    fn at_rel(&self, i: usize, r: u32, rel: u32) -> Option<(u32, u32, u32)> {
        let Some(w) = rel.checked_sub(1).and_then(|k| self.takes.rel.get(k as usize)).filter(|w| w.interval > r) else { return self.at(i, r) };
        let (lo, hi) = (self.pages[i].1 as usize, self.pages[i].2 as usize);
        let n = (lo..hi).take_while(|&k| (self.ents[k].0, self.seqs[k]) <= (w.interval, w.seq)).count();
        n.checked_sub(1).map(|k| self.ents[lo + k])
    }

    /// Whether page `i` was written after interval `r`.
    fn written_after(&self, i: usize, r: u32) -> bool {
        self.ents[self.pages[i].2 as usize - 1].0 > r
    }
}

fn sel_of(e: Option<(u32, u32, u32)>) -> Sel {
    match e {
        None => Sel::Snap,
        Some((_, NO_RUN, _)) => Sel::Live,
        Some((_, run, k)) => Sel::Ver(run, k),
    }
}

/// Which content the CPU layer gives a read.
#[derive(Clone, Copy)]
enum CpuMode {
    /// A read of submission `r` in the walk (after the wait released by `rel`, a `CpuTakes::rel` index plus one, or 0).
    At(u32, u32),
    /// What the page is saved as.
    Saved,
    /// This content for the page at the start of the range.
    One(Sel),
}

/// What the frame's start looked like where the live memory no longer shows it, layer by layer (bottom first): the CPU
/// layer (the page's version at the read, or the hold's copy where it was first written after the read), the CP writes
/// undone, the copy at the hold inside the frame's own effects, the command words as the CP fetched them. Lazy: nothing
/// is materialised over the copy.
#[derive(Default)]
pub struct StartView {
    before: ByteOverlay,
    snap: Option<Arc<StartCopy>>,
    /// Merged ranges of the frame's effects (CP writes, GPU writes).
    effects: Vec<(u64, u64)>,
    fetched: ByteOverlay,
    /// Merged ranges of the command words as fetched.
    fetched_ranges: Vec<(u64, u64)>,
    cpu: Option<CpuIndex>,
    /// What each page of `cpu` is saved as (set once the walk is done).
    sel: std::sync::OnceLock<Vec<Sel>>,
}

impl StartView {
    /// The bytes the save holds: the CPU layer by what the page's first read saw.
    pub fn apply(&self, a: u64, out: &mut [u8]) {
        self.apply_mode(a, out, CpuMode::Saved);
    }

    /// The bytes a read of submission `sub` sees in the walk.
    fn apply_at(&self, a: u64, out: &mut [u8], sub: u32, rel: u32) {
        self.apply_mode(a, out, CpuMode::At(sub, rel));
    }

    fn apply_mode(&self, a: u64, out: &mut [u8], mode: CpuMode) {
        self.cpu_apply(a, out, mode);
        self.before.apply(a, out);
        if let Some(c) = &self.snap {
            let end = a + out.len() as u64;
            let mut i = self.effects.partition_point(|e| e.1 <= a);
            while let Some(&(s, e)) = self.effects.get(i).filter(|e| e.0 < end) {
                let (lo, hi) = (s.max(a), e.min(end));
                let mut x = lo;
                while x < hi {
                    let key = x & !(BLOCK - 1);
                    let next = (key + BLOCK).min(hi);
                    if let Some(b) = c.blocks.get(&key) {
                        let off = (x - key) as usize;
                        if off < b.len() {
                            let n = ((next - x) as usize).min(b.len() - off);
                            out[(x - a) as usize..][..n].copy_from_slice(&b[off..off + n]);
                        }
                    }
                    x = next;
                }
                i += 1;
            }
        }
        self.fetched.apply(a, out);
    }

    /// The bytes of `sel` for the page at `page`, if it has any.
    fn sel_bytes<'a>(&'a self, ci: &'a CpuIndex, sel: Sel, page: u64) -> Option<&'a [u8]> {
        match sel {
            Sel::Live => None,
            Sel::Ver(run, k) => ci.takes.dirty.get(run as usize)?.2.get(k as usize * PAGE as usize..(k as usize + 1) * PAGE as usize),
            Sel::Snap => self.sel_bytes_snap(page),
        }
    }

    /// Whether the hold's copy has the bytes of `page`.
    fn snap_has(&self, page: u64) -> bool {
        self.sel_bytes_snap(page).is_some()
    }

    fn sel_bytes_snap(&self, page: u64) -> Option<&[u8]> {
        let key = page & !(BLOCK - 1);
        let b = self.snap.as_ref()?.blocks.get(&key)?;
        let off = (page - key) as usize;
        (off < b.len()).then(|| &b[off..b.len().min(off + PAGE as usize)])
    }

    fn cpu_apply(&self, a: u64, out: &mut [u8], mode: CpuMode) {
        let Some(ci) = &self.cpu else { return };
        if out.is_empty() {
            return;
        }
        if let CpuMode::One(sel) = mode {
            if let Some(src) = self.sel_bytes(ci, sel, a & !(PAGE - 1)) {
                let n = src.len().min(out.len());
                out[..n].copy_from_slice(&src[..n]);
            }
            return;
        }
        let end = a + out.len() as u64;
        let saved = self.sel.get();
        let mut i = ci.pages.partition_point(|p| p.0 + PAGE <= a);
        while let Some(&(page, ..)) = ci.pages.get(i).filter(|p| p.0 < end) {
            let sel = match mode {
                CpuMode::At(r, rel) => sel_of(ci.at_rel(i, r, rel)),
                _ => saved.map_or(Sel::Live, |s| s[i]),
            };
            if let Some(src) = self.sel_bytes(ci, sel, page) {
                let (lo, hi) = (page.max(a), (page + PAGE).min(end));
                let from = (lo - page) as usize;
                let n = ((hi - lo) as usize).min(src.len().saturating_sub(from));
                if n > 0 {
                    out[(lo - a) as usize..][..n].copy_from_slice(&src[from..from + n]);
                }
            }
            i += 1;
        }
    }

    /// Whether what the page is saved as does not depend on the live bytes (a version or the hold's copy).
    fn saved_apart_from_live(&self, page: u64) -> bool {
        let Some(ci) = &self.cpu else { return false };
        let Some(sel) = self.sel.get() else { return false };
        ci.pages.binary_search_by_key(&page, |p| p.0).is_ok_and(|i| sel[i] != Sel::Live)
    }
}

/// How the recording host learns what a flip names (the video-out port's display buffer).
pub type DisplayFn = Box<dyn Fn(i32) -> Option<FlipInfo> + Send + Sync>;

struct NullSink;
impl FlipSink for NullSink {
    fn flip(&self, _ordinal: u64, _address: u64, _width: u32, _height: u32, _format: u32) {}
}

#[derive(Default)]
struct Inner {
    overlay: ByteOverlay,
    /// 64 KiB block numbers the CP reads touched.
    touched: HashSet<u64>,
    last_block: u64,
    holes: Vec<(String, u64)>,
    hole_seen: HashSet<(String, u64)>,
    flips: Vec<FlipInfo>,
    clock: u64,
    eops: u64,
    /// The guest ranges read (merged while adjacent in one submission) and the submission that read them.
    reads: Vec<(u64, u64, u64)>,
    /// The queues where a wait could not pass (it waits on something the walk cannot answer: a label the CPU or a shader
    /// writes): what a queue reads after such a wait is read after the CPU released it (`POST_WAIT`).
    waited: HashSet<u32>,
    /// The wait release the walk knows for each queue's last wait that could not pass (`CpuTakes::rel` index plus one).
    released: HashMap<u32, u32>,
    /// Set by `wait_packet` for the wait that is about to be skipped, taken by `wait_budget`.
    pending_rel: u32,
    /// How many times each (queue, packet) was reached in the walk.
    reached: HashMap<(u32, u64), u32>,
}

impl Inner {
    fn hole(&mut self, name: &str, a: u64) {
        if self.hole_seen.insert((name.to_string(), a)) {
            self.holes.push((name.to_string(), a));
        }
    }

    fn note_read(&mut self, a: u64, len: u64, sub: u64) {
        let e = a + len;
        match self.reads.last_mut() {
            Some(l) if l.2 == sub && a <= l.1 && e >= l.0 => {
                l.0 = l.0.min(a);
                l.1 = l.1.max(e);
            }
            _ => self.reads.push((a, e, sub)),
        }
    }

    fn touch(&mut self, a: u64, len: u64) {
        let (first, last) = (a / BLOCK, (a + len.max(1) - 1) / BLOCK);
        for b in first..=last {
            if b != self.last_block || self.touched.is_empty() {
                self.touched.insert(b);
                self.last_block = b;
            }
        }
    }
}

/// The host of the dry run. Reads see, from the top: the run's own writes (overlay), the frame-start view (the
/// command words as fetched, the hold's copy inside the frame's effects, the CP writes undone), guest memory. Every read of guest memory is logged by block.
/// Nothing blocks: the wait budget is zero.
pub struct RecHost {
    mem: Arc<dyn GuestMem>,
    start: Arc<StartView>,
    inner: Mutex<Inner>,
    display: DisplayFn,
    /// The submission being run (its index in the frame) and its queue.
    cur_sub: std::sync::atomic::AtomicU32,
    cur_queue: std::sync::atomic::AtomicU32,
}

impl RecHost {
    pub fn new(mem: Arc<dyn GuestMem>, start: Arc<StartView>, display: DisplayFn) -> RecHost {
        RecHost {
            mem,
            start,
            inner: Mutex::new(Inner { last_block: u64::MAX, ..Default::default() }),
            display,
            cur_sub: std::sync::atomic::AtomicU32::new(0),
            cur_queue: std::sync::atomic::AtomicU32::new(0),
        }
    }

    /// The tag of what `queue` reads now: after a wait of its queue that could not pass, `POST_WAIT` and the release the
    /// frame's takes hold for that wait (upper half); else 0.
    fn wait_tag(&self, queue: u32) -> u64 {
        let g = self.inner.lock();
        if g.waited.contains(&queue) { POST_WAIT | (g.released.get(&queue).copied().unwrap_or(0) as u64) << 32 } else { 0 }
    }

    /// Submission `sub` of `queue` runs next: its reads see the CPU's writes as of its queueing.
    fn begin_submission(&self, sub: u32, queue: u32) {
        self.cur_sub.store(sub, std::sync::atomic::Ordering::Relaxed);
        self.cur_queue.store(queue, std::sync::atomic::Ordering::Relaxed);
    }

    fn read_into(&self, a: u64, out: &mut [u8]) {
        let len = out.len() as u64;
        if !self.mem.mapped(a, len) {
            out.fill(0);
            self.inner.lock().hole("unmapped_read", a);
            return;
        }
        let sub = self.cur_sub.load(std::sync::atomic::Ordering::Relaxed);
        let wt = self.wait_tag(self.cur_queue.load(std::sync::atomic::Ordering::Relaxed));
        self.mem.read(a, out);
        self.start.apply_at(a, out, sub, tag_rel(wt));
        let mut g = self.inner.lock();
        let covered = g.overlay.apply(a, out);
        if covered < out.len() {
            g.touch(a, len);
            g.note_read(a, len, sub as u64 | wt);
        }
    }

    fn write_bytes(&self, a: u64, bytes: &[u8]) {
        self.inner.lock().overlay.write(a, bytes);
    }

    fn hole(&self, name: &str, a: u64) {
        self.inner.lock().hole(name, a);
    }
}

impl Host for RecHost {
    fn valid(&self, a: u64, len: u64) -> bool {
        self.mem.valid(a, len)
    }
    fn mapped(&self, a: u64, len: u64) -> bool {
        self.mem.mapped(a, len)
    }
    fn rd32(&self, a: u64) -> u32 {
        let mut b = [0u8; 4];
        self.read_into(a, &mut b);
        u32::from_le_bytes(b)
    }
    fn rd64(&self, a: u64) -> u64 {
        let mut b = [0u8; 8];
        self.read_into(a, &mut b);
        u64::from_le_bytes(b)
    }
    fn wr32(&self, a: u64, v: u32) {
        self.write_bytes(a, &v.to_le_bytes());
    }
    fn wr64(&self, a: u64, v: u64) {
        self.write_bytes(a, &v.to_le_bytes());
    }
    fn fill32(&self, a: u64, v: u32, dwords: u64) {
        let chunk: Vec<u8> = (0..1024).flat_map(|_| v.to_le_bytes()).collect();
        let mut left = dwords * 4;
        let mut at = a;
        while left > 0 {
            let n = left.min(chunk.len() as u64);
            self.write_bytes(at, &chunk[..n as usize]);
            at += n;
            left -= n;
        }
    }
    fn copy(&self, dst: u64, src: u64, bytes: u64) {
        if bytes > 256 << 20 {
            self.hole("copy_too_large", src);
            return;
        }
        let mut data = vec![0u8; bytes as usize];
        self.read_into(src, &mut data);
        self.write_bytes(dst, &data);
    }
    fn clock(&self) -> u64 {
        let mut g = self.inner.lock();
        g.clock += 1;
        g.clock
    }
    fn shutting_down(&self) -> bool {
        false
    }
    fn eop(&self, _ctx: u32) {
        self.inner.lock().eops += 1;
    }
    fn flip(&self, _handle: i32, index: i32, _arg: i64) -> Result<FlipInfo, i32> {
        match (self.display)(index) {
            Some(info) => {
                let mut g = self.inner.lock();
                g.flips.push(info);
                let mut out = info;
                out.display_ordinal = g.flips.len() as u64;
                Ok(out)
            }
            None => Err(-1),
        }
    }
    fn display_busy(&self, _handle: i32, _index: i32) -> bool {
        false
    }
    fn note_flip(&self) -> u64 {
        self.inner.lock().flips.len() as u64
    }
    fn pause(&self, _spins: u32) {}
    fn wait_budget(&self) -> Duration {
        // (Asked only where a wait did not pass: the walk has zero budget.)
        let queue = self.cur_queue.load(std::sync::atomic::Ordering::Relaxed);
        let mut g = self.inner.lock();
        g.waited.insert(queue);
        // (A wait that is not a packet of the frame's buffers has no release the takes know.)
        let rel = std::mem::take(&mut g.pending_rel);
        g.released.insert(queue, rel);
        Duration::ZERO
    }

    fn wait_packet(&self, at: u64, label: u64, reference: u64, met: bool) {
        let queue = self.cur_queue.load(std::sync::atomic::Ordering::Relaxed);
        let mut g = self.inner.lock();
        let n = g.reached.entry((queue, at)).or_insert(0);
        *n += 1;
        let nth = *n - 1;
        g.pending_rel = 0;
        if met || nth != 0 {
            return;
        }
        // (The take made at the release of this very wait: the packet, the label and the value it waited for agree.)
        if let Some(cpu) = &self.start.cpu {
            if let Some(k) = cpu.takes.rel.iter().position(|w| w.queue == queue && w.at == at && w.nth == 0 && w.label == label && w.reference == reference) {
                g.pending_rel = k as u32 + 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The collector
// ---------------------------------------------------------------------------------------------

/// Why a range is in the saved set (bits; a block may have several).
/// The most bytes a shader object's header declares (`Collector::header`): the capture's own limit for a stage's header record
/// is smaller (`MAX_HEADER_BYTES`); a header beyond this is not one.
const MAX_HEADER_EXTENT: u32 = 0x10000;

pub mod origin {
    /// Read by the walk of the commands (register tables, labels, command buffers).
    pub const CP: u32 = 1;
    pub const CODE: u32 = 2;
    /// Descriptor chains: user-data tables, V#/T#/S# words, pointer chains.
    pub const DESCRIPTOR: u32 = 4;
    pub const BUFFER: u32 = 8;
    pub const TEXTURE: u32 = 16;
    pub const INDEX: u32 = 32;
    pub const INDIRECT: u32 = 64;
    pub const NAMES: [(u32, &str); 7] = [(CP, "cp"), (CODE, "code"), (DESCRIPTOR, "descriptors"), (BUFFER, "buffers"), (TEXTURE, "textures"), (INDEX, "index"), (INDIRECT, "indirect")];
}

#[derive(Default)]
pub struct Touch {
    /// [start, end) guest ranges and their origin bits.
    pub ranges: Vec<(u64, u64, u32)>,
    /// The submission each range was found in (parallel to `ranges`).
    pub range_subs: Vec<u64>,
    /// The submission being walked.
    pub cur_sub: u64,
    pub holes: Vec<(String, u64)>,
    hole_seen: HashSet<(String, u64)>,
    code_seen: HashSet<u64>,
    pub draws: u64,
    pub dispatches: u64,
    /// The T#s of textures whose base GPU work wrote (their guest bytes are not their contents), distinct by value.
    pub gpu_tex: Vec<crate::gpu::desc::Tsharp>,
    gpu_tex_seen: HashSet<crate::gpu::desc::Tsharp>,
    /// The image a target's metadata address (DCC, HTILE) belongs to: (metadata address, the image's base).
    pub meta_base: Vec<(u64, u64)>,
    /// The same pairs with the metadata's kind (`metab.<i>.<k>` lines of the save): (metadata address, the image's base, "dcc" or "htile").
    pub meta_pairs: Vec<(u64, u64, &'static str)>,
    /// Spans of texture memory not mapped that lie inside a PRT aperture (`Collector::texture`): non-resident (a fetch of one gets the device's
    /// value, see `prt_nonresident_device_value`; the replay reads them as zero bytes, the value of a strict sparse device).
    pub nonresident: Vec<(u64, u64)>,
}

impl Touch {
    pub fn hole(&mut self, name: &str, a: u64) {
        if self.hole_seen.insert((name.to_string(), a)) {
            self.holes.push((name.to_string(), a));
        }
    }

    /// Adds [start, start + len), clipped to the mapped memory; what is not mapped is the named hole `unmapped`.
    pub fn range(&mut self, mem: &dyn GuestMem, start: u64, len: u64, origin: u32, unmapped: &str) {
        if let Some(a) = self.range_open(mem, start, len, origin) {
            self.hole(unmapped, a);
        }
    }

    /// `range` without the hole: adds the mapped prefix of [start, start + len) and returns the first unmapped byte, or
    /// None if all of it is mapped.
    pub fn range_open(&mut self, mem: &dyn GuestMem, start: u64, len: u64, origin: u32) -> Option<u64> {
        if len == 0 || start == 0 {
            return None;
        }
        let end = start.saturating_add(len);
        let mut a = start;
        while a < end {
            match mem.span_end(a) {
                Some(e) if e > a => {
                    let to = e.min(end);
                    self.ranges.push((a, to, origin));
                    self.range_subs.push(self.cur_sub);
                    a = to;
                }
                _ => return Some(a),
            }
        }
        None
    }

    /// Adds every mapped part of [start, start + len) and returns the unmapped spans (page granular: the memory map's own unit),
    /// in address order. `range_open` stops at the first gap; a texture's gap is one span of its memory and what follows it is
    /// the texture's too.
    pub fn range_gaps(&mut self, mem: &dyn GuestMem, start: u64, len: u64, origin: u32) -> Vec<(u64, u64)> {
        let mut gaps: Vec<(u64, u64)> = Vec::new();
        if len == 0 || start == 0 {
            return gaps;
        }
        let end = start.saturating_add(len);
        let mut a = start;
        while a < end {
            match mem.span_end(a) {
                Some(e) if e > a => {
                    let to = e.min(end);
                    self.ranges.push((a, to, origin));
                    self.range_subs.push(self.cur_sub);
                    a = to;
                }
                _ => {
                    // Unmapped: on to the next page that is mapped (the map's unit is the page).
                    let from = a;
                    a = (a / PAGE + 1) * PAGE;
                    while a < end && !mem.span_end(a).is_some_and(|e| e > a) {
                        a += PAGE;
                    }
                    gaps.push((from, a.min(end)));
                }
            }
        }
        gaps
    }

    /// Joins the ranges added since entry `from` that touch the one before them (same origin and submission).
    fn join_from(&mut self, from: usize) {
        let mut w = from;
        for r in from..self.ranges.len() {
            let (cur, sub) = (self.ranges[r], self.range_subs[r]);
            if w > from && self.ranges[w - 1].1 == cur.0 && self.ranges[w - 1].2 == cur.2 && self.range_subs[w - 1] == sub {
                self.ranges[w - 1].1 = cur.1;
            } else {
                self.ranges[w] = cur;
                self.range_subs[w] = sub;
                w += 1;
            }
        }
        self.ranges.truncate(w);
        self.range_subs.truncate(w);
    }
}

/// The native register file as the stage preparation's register view.
struct RegView<'a>(&'a Regs);

impl RegRead for RegView<'_> {
    fn sh(&self, i: u32) -> u32 {
        self.0.sh.get(i as usize).copied().unwrap_or(0)
    }
    fn ctx(&self, a: u32) -> u32 {
        a.checked_sub(0x28000).and_then(|o| self.0.ctx.get((o / 4) as usize)).copied().unwrap_or(0)
    }
}

const CS_PGM_LO: u32 = 0x20C;
const MAX_MULTI: u64 = 1 << 16;

/// Seen by the readers of every queue at each draw and dispatch.
pub struct Collector {
    touch: Arc<Mutex<Touch>>,
    mem: Arc<dyn GuestMem>,
    /// Whether GPU work wrote an image at a base (its guest bytes are not its contents).
    gpu_image: Arc<dyn Fn(u64) -> bool + Send + Sync>,
    /// The walk's host and the queue this collector sees: what a command reads after a wait of its queue that could not
    /// pass is marked `POST_WAIT`.
    waits: Option<(Arc<RecHost>, u32)>,
    /// (image base, bytes) of the surfaces the device held as guest memory at the frame's start (`FrameInput::backed`).
    backed: Arc<Vec<(u64, u64)>>,
    /// The bases the device held GPU-written contents at (`FrameInput::wrote`).
    wrote: Option<Arc<Vec<u64>>>,
}

fn addr64(lo: u32, hi: u32) -> u64 {
    lo as u64 | ((hi as u64 & 0xFFFF_FFFF) << 32)
}

impl Collector {
    pub fn new(touch: Arc<Mutex<Touch>>, mem: Arc<dyn GuestMem>, gpu_image: Arc<dyn Fn(u64) -> bool + Send + Sync>) -> Collector {
        Collector { touch, mem, gpu_image, waits: None, backed: Arc::new(Vec::new()), wrote: None }
    }

    /// The surfaces the device held as guest memory at the frame's start.
    pub fn backed_by(mut self, backed: Arc<Vec<(u64, u64)>>) -> Collector {
        self.backed = backed;
        self
    }

    /// The bases the device held GPU-written contents at, at the frame's start.
    pub fn wrote_by(mut self, wrote: Option<Arc<Vec<u64>>>) -> Collector {
        self.wrote = wrote;
        self
    }

    /// Whether the device held GPU-written contents at `base` when the frame started (true when that is not known).
    fn device_wrote(&self, base: u64) -> bool {
        self.wrote.as_ref().is_none_or(|w| w.binary_search(&base).is_ok())
    }

    /// The bytes of the surface at `base` that guest memory holds as the frame's start contents (`FrameInput::backed`).
    fn backed_len(&self, base: u64) -> Option<u64> {
        self.backed.binary_search_by_key(&base, |e| e.0).ok().map(|k| self.backed[k].1)
    }

    /// This collector sees `queue`'s commands, walked on `host`.
    pub fn waiting_on(mut self, host: Arc<RecHost>, queue: u32) -> Collector {
        self.waits = Some((host, queue));
        self
    }

    fn code(&self, t: &mut Touch, addr: u64) {
        if addr == 0 || !t.code_seen.insert(addr) {
            return;
        }
        match crate::hle::libs::agc::shader_code_size(addr) {
            Some(n) => {
                t.range(&*self.mem, addr, n as u64, origin::CODE, "code_unmapped");
                // The shader object's header lies after the code; a replay's record of the stage reads all of it.
                self.header(t, addr, n as u64);
            }
            None => t.hole("shader_code_size_unknown", addr),
        }
    }

    /// The header of the shader object whose code is `code_size` bytes at `code`: the game lays it out at the next 256-byte
    /// boundary after the code (`census::locate_header`: its magic, version and code size), and its declared extent (the u32
    /// at +0x40) holds the register pairs and the semantic arrays the stage's record is made from. The whole extent is saved
    /// with the code: a header that crosses into a block no command touched is otherwise a stage whose record cannot be read
    /// in the replay (`header_unreadable`, a block the save does not hold). No header laid out so, or none readable: nothing
    /// is added (the stage has none, as an eboot's has not), and an extent the object's own limit (`MAX_HEADER_EXTENT`)
    /// does not allow is the named hole `header_extent_unproven`.
    fn header(&self, t: &mut Touch, code: u64, code_size: u64) {
        let h = code + ((code_size + 255) & !255);
        let rd = |a: u64| -> Option<u32> {
            self.mem.mapped(a, 4).then(|| {
                let mut b = [0u8; 4];
                self.mem.read(a, &mut b);
                u32::from_le_bytes(b)
            })
        };
        if rd(h) != Some(super::census::MAGIC) || rd(h + 4) != Some(0x18) || u64::from(rd(h + 0x44).unwrap_or(u32::MAX)) != code_size {
            return;
        }
        match rd(h + 0x40) {
            Some(extent) if (0x5C..=MAX_HEADER_EXTENT).contains(&extent) => t.range(&*self.mem, h, u64::from(extent), origin::CODE, "header_unmapped"),
            _ => t.hole("header_extent_unproven", h),
        }
    }

    /// One resolved resource of a prepared stage.
    pub fn resolved(&self, t: &mut Touch, r: &Resolved) {
        match r {
            Resolved::Buffer(v) if v.base != 0 => {
                match v.isa_bytes() {
                    Some(bytes) => t.range(&*self.mem, v.base, bytes, origin::BUFFER, "buffer_unmapped"),
                    None => t.hole(super::draw::refusal::BUFFER_UNBOUNDED, v.base),
                }
            }
            Resolved::Buffer(_) => {}
            Resolved::Global(base, Some(n)) => t.range(&*self.mem, *base, *n, origin::BUFFER, "buffer_unmapped"),
            // A pointer no proof bounds is bound by the game's GPU-visible mapping that holds its base (`ptrext`): the save holds those
            // bytes. A base the rule refuses stays the named hole.
            Resolved::Global(base, None) if *base != 0 => match self.mem.pointer_extent(*base) {
                Ok(n) => t.range(&*self.mem, *base, n, origin::BUFFER, "buffer_unmapped"),
                Err(_) => t.hole(super::draw::refusal::BUFFER_UNBOUNDED_GLOBAL, *base),
            },
            Resolved::Global(_, None) => {}
            Resolved::Image(tex) => self.texture(t, tex),
            Resolved::ImageTable(entries) => {
                for tex in entries.iter().flatten() {
                    self.texture(t, tex);
                }
            }
            // A sampler's words are in the descriptor chain's reads.
            Resolved::Sampler(_) => {}
        }
    }

    fn texture(&self, t: &mut Touch, tex: &crate::gpu::desc::Tsharp) {
        if tex.base == 0 {
            return;
        }
        // (A surface no GPU work wrote before the frame is guest memory at the frame's start, whatever the frame does to it.)
        if (self.gpu_image)(tex.base) && self.backed_len(tex.base).is_none() && self.device_wrote(tex.base) {
            // A multisampled T# (type 14 or 15 of the T# word 3 TYPE field, "2D MSAA" and "2D MSAA array") is named, not saved: the
            // old core's image key holds no sample count, and `vkCmdCopyImageToBuffer` takes only a 1-sample source (Vulkan spec,
            // vkCmdCopyImageToBuffer, "srcImage must have a sample count equal to VK_SAMPLE_COUNT_1_BIT", VUID-vkCmdCopyImageToBuffer-
            // srcImage-07973).
            if matches!(tex.ty, 14 | 15) {
                t.hole("gpu_image_msaa_not_saved", tex.base);
                return;
            }
            t.hole("gpu_image_contents", tex.base);
            if t.gpu_tex_seen.insert(*tex) {
                t.gpu_tex.push(*tex);
            }
            return;
        }
        // The view's levels only (BASE_LEVEL..=LAST_LEVEL) of each layer: a mip the view cannot reach is not read, so it
        // is neither saved nor a hole. One hole per run of unmapped layers, at the run's first unmapped byte; layers
        // mapped after a gap are saved. 3D, no layout or a bad level range take the whole range.
        if let Some((slice, layers, lo, hi)) = crate::gpu::images::guest_view_extent(tex) {
            let n0 = t.ranges.len();
            let mut in_gap = false;
            for l in 0..layers as u64 {
                let gaps = t.range_gaps(&*self.mem, tex.base + l * slice + lo, hi - lo, origin::TEXTURE);
                match self.unresolved(t, &gaps) {
                    Some(a) if !in_gap => {
                        in_gap = true;
                        t.hole("texture_unmapped", a);
                    }
                    Some(_) => {}
                    None => in_gap = false,
                }
            }
            t.join_from(n0);
            return;
        }
        match crate::gpu::images::guest_size(tex).filter(|&n| n > 0) {
            Some(n) => {
                let gaps = t.range_gaps(&*self.mem, tex.base, n, origin::TEXTURE);
                if let Some(a) = self.unresolved(t, &gaps) {
                    t.hole("texture_unmapped", a);
                }
            }
            None => t.hole("texture_size_unknown", tex.base),
        }
    }

    /// The unmapped spans of a texture: those inside a PRT aperture are non-resident pages (the
    /// title's `sceKernelSetPrtAperture`; a source defines the value of a fetch of one only with `BLEND_ZERO_PRT` set,
    /// which the title never sets, KB R548, R553; RDNA 2 ISA, sampler word `blend_zero_prt`: "For PRT fetches, zero out texel if not
    /// resident"; a Vulkan sparse image's non-resident reads are "as if the resource was populated with 0",
    /// `residencyNonResidentStrict`). They are recorded as such (`Touch::nonresident`) and are no hole of the save; the replay keeps the
    /// zero bytes for every fetch (the device's value for a non-resident region) and counts each read of such a layer as
    /// `prt_nonresident_device_value` (the census suffixes keep the S# `BLEND_ZERO_PRT` and TFE differences visible). Returns the first byte of the first span outside every aperture: that is
    /// `texture_unmapped` (what the GPU returns there is not known).
    fn unresolved(&self, t: &mut Touch, gaps: &[(u64, u64)]) -> Option<u64> {
        let mut first = None;
        for &(lo, hi) in gaps {
            if self.mem.prt(lo, hi - lo) {
                t.nonresident.push((lo, hi));
            } else if first.is_none() {
                first = Some(lo);
            }
        }
        first
    }

    /// A prepared stage: its code, the guest ranges its resolution read, its resources.
    pub fn prepared(&self, t: &mut Touch, p: &Prepared) {
        self.code(t, p.addr);
        for &(a, n) in p.reads.iter() {
            t.range(&*self.mem, a, n, origin::DESCRIPTOR, "descriptor_unmapped");
        }
        for &(a, _) in p.unread.iter() {
            t.hole("resolver_unread", a);
        }
        for l in p.data_loads.iter() {
            t.range(&*self.mem, l.addr, 4 * l.dwords as u64, origin::BUFFER, "buffer_unmapped");
        }
        for r in p.resources.iter() {
            self.resolved(t, r);
        }
    }

    /// Render and depth targets live in GPU images, not in guest memory: their contents at the frame start are
    /// named holes (the direction leaves them out first), except a surface no GPU work had written at the hold: the device
    /// held it as its guest bytes, which are saved (`surface`).
    fn targets(&self, t: &mut Touch, regs: &Regs) {
        let ctx = |a: u32| regs.ctx.get(((a - 0x28000) / 4) as usize).copied().unwrap_or(0);
        let base = |lo: u32, hi: u32| ((ctx(lo) as u64) << 8) | ((ctx(hi) as u64 & 0xFF) << 40);
        let mask = ctx(0x28238);
        for i in 0..8u32 {
            let info = ctx(0x28C70 + 0x3C * i);
            if (info >> 2) & 0x1F == 0 || (mask >> (4 * i)) & 0xF == 0 {
                continue;
            }
            let color = base(0x28C60 + 0x3C * i, 0x28E40 + 4 * i);
            // CB_COLORn_ATTRIB (0x28C74 + 0x3C n) NUM_SAMPLES, bits 14:12 (AMD's gfx10.3 register database, `CB_COLOR0_ATTRIB`).
            let msaa = (ctx(0x28C74 + 0x3C * i) >> 12) & 7 != 0;
            let color_backed = self.msaa_surface(t, "target_contents", color, msaa);
            if info & (1 << 28) != 0 {
                let dcc = base(0x28C94 + 0x3C * i, 0x28EA0 + 4 * i);
                // (The image the device holds is plain: a surface that is guest memory has no metadata state of its own either.)
                if !color_backed {
                    t.hole("target_dcc", dcc);
                }
                t.meta_base.push((dcc, color));
                t.meta_pairs.push((dcc, color, "dcc"));
            }
            let cmask = base(0x28C7C + 0x3C * i, 0x28E60 + 4 * i);
            if cmask != 0 {
                t.hole("target_cmask", cmask);
            }
        }
        let zinfo = ctx(0x28040);
        if zinfo & 3 != 0 {
            let depth = base(0x28048, 0x28068);
            // DB_Z_INFO (0x28040) NUM_SAMPLES, bits 3:2 (the same register database, `DB_Z_INFO`).
            let msaa = (zinfo >> 2) & 3 != 0;
            let depth_backed = self.msaa_surface(t, "target_depth", depth, msaa);
            // (DB_STENCIL_INFO.FORMAT, bit 0, says whether the target has a stencil plane: none is no plane, and no hole.)
            if ctx(0x28044) & 1 != 0 {
                self.msaa_surface(t, "target_stencil", base(0x2804C, 0x2806C), msaa);
            }
            if zinfo & (1 << 29) != 0 {
                let htile = base(0x28014, 0x28078);
                if !depth_backed {
                    t.hole("target_htile", htile);
                }
                t.meta_base.push((htile, depth));
                t.meta_pairs.push((htile, depth, "htile"));
            }
        }
    }

    /// [`Collector::surface`] where a multisampled target the device holds as an image is named `gpu_image_msaa_not_saved` (no
    /// record is made of it: see `texture`), and nothing else is claimed of it.
    fn msaa_surface(&self, t: &mut Touch, name: &str, base: u64, msaa: bool) -> bool {
        if msaa && !matches!(self.backed_len(base), Some(_) if base != 0) {
            t.hole("gpu_image_msaa_not_saved", base);
            return false;
        }
        self.surface(t, name, base)
    }

    /// A target surface's contents at the frame's start: guest memory when the device held it as such (`backed_len`: the
    /// surface is read as memory, its bytes saved), else the named hole `name` (GPU contents). Whether guest memory holds it.
    fn surface(&self, t: &mut Touch, name: &str, base: u64) -> bool {
        match self.backed_len(base) {
            Some(n) if base != 0 => {
                t.range(&*self.mem, base, n, origin::TEXTURE, "target_unmapped");
                true
            }
            _ => {
                t.hole(name, base);
                false
            }
        }
    }

    fn draw(&self, t: &mut Touch, c: &CommandCtx) {
        t.draws += 1;
        let p = |i: usize| c.payload.get(i).copied().unwrap_or(0);
        let index_type = c.regs.uc.get(crate::hle::libs::agc_cmd::REG_VGT_INDEX_TYPE as usize).copied().unwrap_or(0);
        let size = crate::gpu::desc::index_element_width(index_type).map(|s| s as u64);
        let index = |t: &mut Touch, base: u64, count: u64| match size {
            Some(sz) => t.range(&*self.mem, base, count * sz, origin::INDEX, "index_unmapped"),
            None => t.hole("index_type_unsupported", c.at),
        };
        match c.opcode {
            op::DRAW_INDEX_2 => index(t, addr64(p(1), p(2)), p(3) as u64),
            op::DRAW_INDEX_OFFSET_2 => index(t, c.index_base + p(1) as u64 * size.unwrap_or(0), p(2) as u64),
            op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI => index(t, c.index_base, c.index_count as u64),
            _ => {}
        }
        match c.opcode {
            op::DRAW_INDIRECT => t.range(&*self.mem, c.draw_indirect_base + p(0) as u64, 16, origin::INDIRECT, "indirect_unmapped"),
            op::DRAW_INDEX_INDIRECT => t.range(&*self.mem, c.draw_indirect_base + p(0) as u64, 20, origin::INDIRECT, "indirect_unmapped"),
            op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI => {
                if p(3) & (1 << 30) != 0 {
                    t.range(&*self.mem, addr64(p(5), p(6)), 4, origin::INDIRECT, "indirect_unmapped");
                }
                let rec = if c.opcode == op::DRAW_INDEX_INDIRECT_MULTI { 20 } else { 16 };
                let stride = if p(7) != 0 { p(7) as u64 } else { rec };
                let most = (p(4) as u64).min(MAX_MULTI);
                if most > 0 {
                    t.range(&*self.mem, c.draw_indirect_base + p(0) as u64, (most - 1) * stride + rec, origin::INDIRECT, "indirect_unmapped");
                }
            }
            _ => {}
        }
        let view = RegView(c.regs);
        let ngg = shaders::ngg_addr_of(&view);
        if ngg != 0 {
            match shaders::prepare_ngg(&view) {
                Ok(prep) => self.prepared(t, &prep),
                Err(_) => t.hole("stage_prepare_failed", ngg),
            }
        }
        let ps = shaders::ps_addr_of(&view);
        if ps != 0 {
            match shaders::prepare_ps(&view) {
                Ok(prep) => self.prepared(t, &prep),
                Err(_) => t.hole("stage_prepare_failed", ps),
            }
        }
        self.targets(t, c.regs);
    }

    fn dispatch(&self, t: &mut Touch, c: &CommandCtx) {
        t.dispatches += 1;
        let p = |i: usize| c.payload.get(i).copied().unwrap_or(0);
        let initiator = if c.opcode == op::DISPATCH_DIRECT {
            p(3)
        } else {
            let (a, initiator) = if c.payload.len() >= 3 { (addr64(p(0), p(1)), p(2)) } else { (c.dispatch_indirect_base + p(0) as u64, p(1)) };
            t.range(&*self.mem, a, 12, origin::INDIRECT, "indirect_unmapped");
            initiator
        };
        let view = RegView(c.regs);
        match shaders::prepare_compute(&view, initiator & (1 << 15) == 0) {
            Ok(prep) => self.prepared(t, &prep),
            Err(_) => {
                let cs = ((view.sh(CS_PGM_LO) as u64) | ((view.sh(CS_PGM_LO + 1) as u64 & 0xFF) << 32)) << 8;
                if cs != 0 {
                    t.hole("stage_prepare_failed", cs);
                }
            }
        }
    }
}

impl CommandHook for Collector {
    fn command(&mut self, c: &CommandCtx) {
        let touch = self.touch.clone();
        let mut t = touch.lock();
        let wt = self.waits.as_ref().map_or(0, |(h, q)| h.wait_tag(*q));
        t.cur_sub = (t.cur_sub & 0x7FFF_FFFF) | wt;
        match c.opcode {
            op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT => self.dispatch(&mut t, c),
            _ => self.draw(&mut t, c),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// One frame: analysis and files
// ---------------------------------------------------------------------------------------------

/// What the old core's run of one frame left to the tool.
#[derive(Default)]
pub struct FrameInput {
    /// The frame's submissions in the order they were queued: (queue, command buffers (address, dwords)).
    pub subs: Vec<(u32, Vec<(u64, u32)>)>,
    /// Command buffers the CP copied when it began them, as copied.
    pub fetched: Vec<(u64, Vec<u32>)>,
    /// CP write targets and their contents before the frame's first write to each, in the order first written.
    pub before: Vec<(u64, Vec<u8>)>,
    /// CP writes too large to undo: (address, bytes).
    pub unrestored: Vec<(u64, u64)>,
    /// Command buffers the CP fetched again with other words than the kept first copy: named holes.
    pub refetched_changed: Vec<u64>,
    /// Each queue's registers at the hold before the frame: (queue, state).
    pub regs: Vec<(u32, RegSeed)>,
    /// The candidate blocks as copied at that hold; None: nothing was copied (the blocks are then the live bytes with
    /// the CP writes undone and carry no snapshot holes: tests only, a save always copies).
    pub start_copy: Option<Arc<StartCopy>>,
    /// What GPU work declared it wrote into guest memory during the frame: (address, bytes).
    pub gpu_writes: Vec<(u64, u64)>,
    /// The guest bytes at the moment GPU work first declared a write over them, for the parts of the frame's GPU writes
    /// that lie outside the hold's copy (`replay::note_gpu_before`): (address, bytes). Guest memory holds the frame's start
    /// there until a write-back (the GPU's results reach it later), so these are the contents before. Kept only where
    /// nothing else changed the bytes first: the CPU's writes (a page the CPU wrote in the frame, which the CPU layer
    /// answers for) and the CP's own writes (`cp_known`, `before`) leave the block named.
    pub gpu_before: Vec<(u64, Vec<u8>)>,
    /// Merged ranges whose first write in the frame was a CP write the `before` list keeps the contents before of: the start
    /// is `before`'s there, whatever GPU work wrote over them after (`replay::Before::Cp`).
    pub cp_known: Vec<(u64, u64)>,
    /// What the CPU wrote while the frame was recorded, by interval (None: not recorded, tests only: live bytes stand).
    pub cpu: Option<Arc<CpuTakes>>,
    /// The surfaces the device held as plain guest memory at the hold (`Images::guest_backed`: no GPU work had written them):
    /// (base, bytes), sorted by base. Their frame-start contents are guest memory's, which the frame's reads save.
    pub backed: Vec<(u64, u64)>,
    /// The bases where the device held GPU-written contents at the hold, sorted (`Images::device_wrote_bases`); None: not known
    /// (tests, a lead frame): a texture the GPU wrote is then GPU contents. A texture at a base not in it is guest memory at the
    /// frame's start, whatever the frame does to it, whether or not an image was cached there.
    pub wrote: Option<Vec<u64>>,
}

pub struct Analysis {
    /// The frame's commands, NFTRACE1.
    pub trace: Vec<u8>,
    /// Blocks to save: (address, length, origin bits).
    pub blocks: Vec<(u64, u32, u32)>,
    pub holes: Vec<(String, u64)>,
    pub display: Option<FlipInfo>,
    pub draws: u64,
    pub dispatches: u64,
    pub packets: u64,
    /// The registers at the frame's start (written as `regs-<i>.bin`).
    pub start_regs: Vec<(u32, RegSeed)>,
    /// The readers' registers when the walk ended (the check against the old core's: `walk_differs`).
    pub end_regs: Vec<(u32, RegSeed)>,
    /// The guest ranges the walk read from memory and the collector added, merged (`post_holes`).
    pub read_ranges: Vec<(u64, u64)>,
    /// The versions of the pages named `cpu_rewrote_between_reads` that the replay can prove (`cpu_versions`; written as
    /// `cpuv-<i>.bin`). The holes still name those pages.
    pub cpuv: Vec<CpuVer>,
    /// The T#s of the textures the frame reads that GPU work wrote (`gpu_image_contents`), distinct by value, in the order
    /// the walk met them: the save tool reads those images back (`gimg-<i>.bin`).
    pub gpu_textures: Vec<crate::gpu::desc::Tsharp>,
    /// The image base each target metadata address belongs to (`Touch::meta_base`).
    pub meta_bases: Vec<(u64, u64)>,
    /// The metadata pairs with their kind (`Touch::meta_pairs`): written as `metab.<i>.<k>` lines.
    pub meta_pairs: Vec<(u64, u64, &'static str)>,
    /// Texture memory that was not mapped and lies in a PRT aperture (`Touch::nonresident`): written as `nonres.<i>.<k>` lines.
    pub nonresident: Vec<(u64, u64)>,
    /// The page versions reads after a wait release see (`cpur-<i>.bin`); empty when no read is by release.
    pub cpur: savefmt::CpurFile,
    start: Arc<StartView>,
}

impl Analysis {
    pub fn bytes(&self) -> u64 {
        self.blocks.iter().map(|b| b.1 as u64).sum()
    }

    /// Blocks and bytes by origin (a block counts under every origin that reached it).
    pub fn by_origin(&self) -> Vec<(&'static str, u64, u64)> {
        origin::NAMES
            .iter()
            .map(|&(bit, name)| {
                let (n, b) = self.blocks.iter().filter(|x| x.2 & bit != 0).fold((0, 0), |(n, b), x| (n + 1, b + x.1 as u64));
                (name, n, b)
            })
            .collect()
    }
}

fn queue_name(id: u32) -> String {
    if id == crate::gpu::GFX { "gfx".to_string() } else { format!("acb{id:#x}") }
}

/// The dry run over one frame's commands (see the module documentation).
pub fn analyse(input: &FrameInput, mem: Arc<dyn GuestMem>, gpu_image: Arc<dyn Fn(u64) -> bool + Send + Sync>, display: DisplayFn) -> Analysis {
    let mut before = ByteOverlay::default();
    let cpu = input.cpu.clone().map(CpuIndex::build);
    // The earlier first-written lands last: its contents stand where targets overlap.
    for (a, bytes) in input.before.iter().rev() {
        before.write(*a, bytes);
    }
    // The guest bytes at the first GPU write over them, over the CP's list: a CP write noted after a GPU write of the same
    // bytes read them as the GPU left them, the first note read the frame's start. (Not over a page the CPU wrote in the
    // frame: the CPU layer says what that page is saved as, and these bytes were taken at some point inside the frame.)
    let mut known = lay_gpu_before(&mut before, &input.gpu_before, cpu.as_ref());
    known.extend(input.cp_known.iter().copied());
    let known = merged(known);
    let mut fetched = ByteOverlay::default();
    let mut fetched_ranges = Vec::new();
    // The command words as the CP fetched them stand over everything.
    for (base, words) in &input.fetched {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        fetched.write(*base, &bytes);
        fetched_ranges.push((*base, *base + bytes.len() as u64));
    }
    // What the frame itself does to memory, and what the replay redoes: its CP writes and the GPU's declared writes.
    let gpu_ranges = merged(input.gpu_writes.iter().map(|&(a, n)| (a, a.saturating_add(n))).collect());
    let effects = merged(
        input
            .before
            .iter()
            .map(|(a, b)| (*a, *a + b.len() as u64))
            .chain(input.unrestored.iter().map(|&(a, n)| (a, a.saturating_add(n))))
            .chain(gpu_ranges.iter().copied())
            .collect(),
    );
    let start = Arc::new(StartView { before, snap: input.start_copy.clone(), effects, fetched, fetched_ranges: merged(fetched_ranges), cpu, sel: Default::default() });
    let host = Arc::new(RecHost::new(mem.clone(), start.clone(), display));
    let backed = Arc::new(input.backed.clone());
    let wrote = input.wrote.clone().map(Arc::new);
    let book = Arc::new(LabelBook::default());
    let touch = Arc::new(Mutex::new(Touch::default()));
    let sink = SharedBuf::default();
    let trace = Arc::new(TraceWriter::with_writer(Box::new(sink.clone())).expect("the in-memory trace sink takes the magic"));
    trace.set_active(true);
    let mut readers: Vec<Reader> = Vec::new();
    for (sub, (queue, bufs)) in input.subs.iter().enumerate() {
        let i = match readers.iter().position(|r| r.queue == *queue) {
            Some(i) => i,
            None => {
                let mut r = Reader::new(&queue_name(*queue), *queue, *queue != crate::gpu::GFX, host.clone(), book.clone());
                r.trace = Some(trace.clone());
                r.sink = Some(Arc::new(NullSink));
                r.hook = Some(Box::new(Collector::new(touch.clone(), mem.clone(), gpu_image.clone()).backed_by(backed.clone()).wrote_by(wrote.clone()).waiting_on(host.clone(), *queue)));
                // (A queue with no entry was created during the frame: the old core started it at zero too.)
                if let Some((_, seed)) = input.regs.iter().find(|(q, _)| q == queue) {
                    r.seed(seed);
                    if let Some(p) = seed.pred {
                        host.hole("pred_open_at_start", p.addr);
                    }
                }
                readers.push(r);
                readers.len() - 1
            }
        };
        host.begin_submission(sub as u32, *queue);
        touch.lock().cur_sub = sub as u64;
        readers[i].run_submission(bufs);
    }
    trace.set_active(false);
    let packets: u64 = readers.iter().map(|r| r.counts.packets).sum();
    let end_regs: Vec<(u32, RegSeed)> = readers.iter().map(|r| (r.queue, r.state())).collect();
    drop(readers);

    let (cp_blocks, mut holes, display, rec_reads) = {
        let mut g = host.inner.lock();
        (g.touched.clone(), g.holes.clone(), g.flips.last().copied(), std::mem::take(&mut g.reads))
    };
    let mut t = std::mem::take(&mut *touch.lock());
    holes.extend(std::mem::take(&mut t.holes));
    // What each page the CPU wrote is saved as, and what stays unknown about it.
    let mut cpuv = Vec::new();
    let mut cpur = savefmt::CpurFile::default();
    if let Some(ci) = &start.cpu {
        let reads: Vec<(u64, u64, u64)> = rec_reads.iter().copied().chain(t.ranges.iter().zip(&t.range_subs).map(|(r, &sub)| (r.0, r.1, sub))).collect();
        let (sel, named, rel_reads) = resolve_cpu(ci, &start, &*mem, &reads);
        let _ = start.sel.set(sel);
        holes.extend(named);
        holes.extend(ci.takes.failed.iter().map(|&i| ("cpu_take_failed".to_string(), i as u64)));
        cpuv = cpu_versions(ci, &start, &holes);
        cpur = cpu_rel_versions(ci, &start, &rel_reads);
    }
    let read_ranges = merged(rec_reads.iter().map(|r| (r.0, r.1)).chain(t.ranges.iter().map(|r| (r.0, r.1))).collect());
    // Every touched block, with the reasons.
    let mut want: BTreeMap<u64, u32> = BTreeMap::new();
    for b in cp_blocks {
        *want.entry(b * BLOCK).or_default() |= origin::CP;
    }
    for &(s, e, o) in &t.ranges {
        let mut b = s / BLOCK;
        while b * BLOCK < e {
            *want.entry(b * BLOCK).or_default() |= o;
            b += 1;
        }
    }
    let snap = input.start_copy.as_deref();
    let in_copy = |b: u64| snap.is_some_and(|c| c.blocks.contains_key(&b));
    // A CP write too large to undo that lands in a touched block outside the hold's copy: that block holds the write's result.
    for &(a, n) in &input.unrestored {
        let (first, last) = (a / BLOCK, (a + n.max(1) - 1) / BLOCK);
        if want.range(first * BLOCK..=last * BLOCK).any(|(&b, _)| !in_copy(b)) {
            holes.push(("cp_write_not_undone".to_string(), a));
        }
    }
    for &a in &input.refetched_changed {
        holes.push(("cmd_refetched_changed".to_string(), a));
    }
    let mut blocks = Vec::with_capacity(want.len());
    for (addr, o) in want {
        if !mem.mapped(addr, 1) {
            holes.push(("block_start_unmapped".to_string(), addr));
            continue;
        }
        let end = mem.span_end(addr).unwrap_or(addr + 1);
        let len = (end - addr).min(BLOCK) as u32;
        blocks.push((addr, len, o));
        let Some(snap) = snap else { continue };
        match snap.blocks.get(&addr).filter(|b| b.len() == len as usize) {
            Some(_) => {
                if snap.home_stale.contains(&addr) {
                    holes.push(("gpu_home_not_written_back".to_string(), addr));
                }
            }
            None => {
                // A block outside the copy: the live bytes, so the GPU's writes in it are undone only where the bytes before
                // were kept (`lay_gpu_before`, `FrameInput::cp_known`). A GPU range with a byte not known names the block.
                let end = addr + len as u64;
                let mut at = gpu_ranges.partition_point(|r| r.1 <= addr);
                while let Some(r) = gpu_ranges.get(at).filter(|r| r.0 < end) {
                    if !covered_by(&known, r.0.max(addr), r.1.min(end)) {
                        holes.push(("gpu_write_not_undone".to_string(), addr));
                        break;
                    }
                    at += 1;
                }
            }
        }
    }
    let bytes = std::mem::take(&mut *sink.0.lock());
    Analysis { trace: bytes, blocks, holes, display, draws: t.draws, dispatches: t.dispatches, packets, start_regs: input.regs.clone(), end_regs, read_ranges, cpuv, gpu_textures: std::mem::take(&mut t.gpu_tex), meta_bases: std::mem::take(&mut t.meta_base), meta_pairs: std::mem::take(&mut t.meta_pairs), nonresident: std::mem::take(&mut t.nonresident), cpur, start }
}

/// The parts of [s, e) outside the merged sorted `ranges`.
fn outside_ranges(s: u64, e: u64, ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let mut at = s;
    let mut i = ranges.partition_point(|r| r.1 <= s);
    while at < e {
        match ranges.get(i).filter(|r| r.0 < e) {
            Some(&(lo, hi)) => {
                if lo > at {
                    out.push((at, lo));
                }
                at = at.max(hi);
                i += 1;
            }
            None => {
                out.push((at, e));
                break;
            }
        }
    }
    out
}

/// What each page the CPU wrote is saved as: the content its first read saw (`CpuIndex`), and the holes that remain.
/// `reads`: the guest ranges read and the submission that read each (`POST_WAIT` set: read after a wait of its queue that
/// could not pass).
/// The third value: the reads of pages named `read_after_cpu_wait` because of a wait release: (page index in `ci`, the read's
/// submission, the release, a 1-based index into `CpuTakes::rel`), for `cpur-<i>.bin` (`cpu_rel_versions`).
#[allow(clippy::type_complexity)]
fn resolve_cpu(ci: &CpuIndex, start: &StartView, mem: &dyn GuestMem, reads: &[(u64, u64, u64)]) -> (Vec<Sel>, Vec<(String, u64)>, Vec<(usize, u32, u32)>) {
    // The reads of each page: (submission, the wait release the read follows or 0, whether it follows a wait that could not
    // pass). A read after a wait the walk could not pass sees what the CPU had written when the wait released.
    let mut by_page: Vec<Vec<(u32, u32, bool)>> = vec![Vec::new(); ci.pages.len()];
    for &(s0, e0, tag) in reads {
        let point = (tag_sub(tag), tag_rel(tag), tag & POST_WAIT != 0);
        // (The command words the CP fetched stand over what the CPU wrote (`apply_mode`): a byte of them depends on no take.)
        for (s, e) in outside_ranges(s0, e0, &start.fetched_ranges) {
            let mut i = ci.pages.partition_point(|p| p.0 + PAGE <= s);
            while let Some(&(_page, ..)) = ci.pages.get(i).filter(|p| p.0 < e) {
                let v = &mut by_page[i];
                if v.last() != Some(&point) {
                    v.push(point);
                }
                i += 1;
            }
        }
    }
    let usable = |sel: Sel, page: u64| match sel {
        Sel::Live => false,
        Sel::Ver(..) => true,
        Sel::Snap => start.snap_has(page),
    };
    // Whether the page's bytes differ between two contents, in the layers the save and the walk see them in.
    let differs = |page: u64, a: Sel, b: Sel| {
        let mut x = vec![0u8; PAGE as usize];
        if mem.mapped(page, PAGE) {
            mem.read(page, &mut x);
        }
        let mut y = x.clone();
        start.apply_mode(page, &mut x, CpuMode::One(a));
        start.apply_mode(page, &mut y, CpuMode::One(b));
        x != y
    };
    let mut sel = vec![Sel::Live; ci.pages.len()];
    let mut holes = Vec::new();
    let mut rel_reads: Vec<(usize, u32, u32)> = Vec::new();
    for (i, points) in by_page.iter_mut().enumerate() {
        if points.is_empty() {
            continue;
        }
        points.sort_unstable();
        points.dedup();
        let page = ci.pages[i].0;
        // What a read sees: the latest take by its submission's queueing, or by the release of the wait it follows when that
        // came later (`at_rel`).
        let seen = |p: &(u32, u32, bool)| ci.at_rel(i, p.0, p.1);
        let first = seen(&points[0]);
        let s0 = sel_of(first);
        match s0 {
            Sel::Snap if !usable(s0, page) => holes.push(("cpu_start_not_saved".to_string(), page)),
            Sel::Live => holes.push(("cpu_version_not_kept".to_string(), page)),
            _ => sel[i] = s0,
        }
        // Reads that see other bytes than the first: the page's versions by submission are kept for them
        // (`cpu_rewrote_between_reads`), but a read that sees what a wait's release made of the page is no submission's
        // version: that is a read the save cannot give its own bytes (`read_after_cpu_wait`).
        if usable(s0, page) {
            let mut other = false;
            let mut by_release = false;
            for p in &points[1..] {
                let c = seen(p);
                if c != first && usable(sel_of(c), page) && differs(page, s0, sel_of(c)) {
                    other = true;
                    by_release |= p.1 != 0 && c != ci.at(i, p.0);
                }
            }
            by_release |= other && points[0].1 != 0 && first != ci.at(i, points[0].0);
            if other {
                holes.push((if by_release { "read_after_cpu_wait" } else { "cpu_rewrote_between_reads" }.to_string(), page));
                if by_release {
                    // The versions the reads by release see (kept for `cpur-<i>.bin`, not served: the hole stays).
                    rel_reads.extend(points.iter().filter(|p| p.1 != 0 && seen(p) != ci.at(i, p.0)).map(|p| (i, p.0, p.1)));
                }
            }
        }
        // A read after a wait whose release the takes do not know may see what the CPU wrote up to the release, later than the
        // submission's queueing: a page written after the read's submission is not proven to be the version the read saw.
        // A write after the read's submission that leaves the bytes as they were (a ring slot written again with its own words) is no
        // different content: every later entry of the page is a kept version or the tail that equals the version the read is saved
        // with, so whichever of them the read saw, it saw these bytes. A later take whose bytes were not kept proves nothing.
        let unchanged_after = |r: u32| -> bool {
            let here = sel_of(ci.at(i, r));
            if !usable(here, page) {
                return false;
            }
            ci.ents[ci.pages[i].1 as usize..ci.pages[i].2 as usize].iter().filter(|e| e.0 > r).all(|e| {
                let later = sel_of(Some(*e));
                match later {
                    Sel::Ver(..) => !differs(page, here, later),
                    Sel::Live if e.0 == TAIL => !differs(page, here, Sel::Live),
                    _ => false,
                }
            })
        };
        if points.iter().any(|p| p.2 && p.1 == 0 && ci.written_after(i, p.0) && !unchanged_after(p.0)) {
            holes.push(("read_after_cpu_wait".to_string(), page));
        }
    }
    (sel, holes, rel_reads)
}

/// The versions of pages that reads after a wait release see (`cpur-<i>.bin`), with the frame's releases: for each (page, submission,
/// release) of `reads` the version `CpuIndex::at_rel` selects, as the walk sees it (`apply_mode`: the frame's own effects undone),
/// when the version is kept and whole. A page the command words as fetched cover is left out, as in `cpu_versions`. The holes are
/// not touched: a read after a wait stays `read_after_cpu_wait` until a serve rule is planned.
fn cpu_rel_versions(ci: &CpuIndex, start: &StartView, reads: &[(usize, u32, u32)]) -> savefmt::CpurFile {
    let mut vers: Vec<savefmt::CpurVer> = Vec::new();
    for &(i, sub, rel) in reads {
        let page = ci.pages[i].0;
        let at = page.checked_add(PAGE).unwrap_or(page);
        if start.fetched_ranges.iter().any(|x| x.0 < at && page < x.1) {
            continue;
        }
        let sel = sel_of(ci.at_rel(i, sub, rel));
        let usable = match sel {
            Sel::Live => false,
            Sel::Ver(..) => true,
            Sel::Snap => start.snap_has(page),
        };
        if usable && start.sel_bytes(ci, sel, page).is_some_and(|b| b.len() == PAGE as usize) {
            let mut bytes = vec![0u8; PAGE as usize];
            start.apply_mode(page, &mut bytes, CpuMode::One(sel));
            vers.push(savefmt::CpurVer { page, sub, rel, bytes });
        }
    }
    vers.sort_by_key(|v| (v.page, v.sub, v.rel));
    vers.dedup_by_key(|v| (v.page, v.sub, v.rel));
    let rels = ci.takes.rel.iter().map(|w| savefmt::CpurRel { queue: w.queue, nth: w.nth, interval: w.interval, seq: w.seq, at: w.at, label: w.label, reference: w.reference }).collect();
    savefmt::CpurFile { rels, vers }
}

/// The versions of the pages named `cpu_rewrote_between_reads` that the replay can prove, for `cpuv-<i>.bin`.
///
/// A page the frame reads in two submissions that see different bytes is saved as what the first read saw, and named. The
/// walk's own model says what each submission sees (`CpuIndex::at`: interval `r` is the CPU's writes as of submission `r`'s
/// queueing), so every usable version of the page is recorded with the submissions that see it: the hold's copy before the
/// first write, then each kept take until the next one's interval. A page the frame's effects (CP writes, undone bytes, GPU
/// writes) overlap is recorded with them undone (the bytes the replay finds at the frame's start); a page the command words
/// as fetched cover is left out. A version that is not kept (`Live`, a lost take or
/// the tail), or whose bytes the save does not have in full, gets no record. The holes are not touched.
fn cpu_versions(ci: &CpuIndex, start: &StartView, holes: &[(String, u64)]) -> Vec<CpuVer> {
    let mut pages: Vec<u64> = holes.iter().filter(|(n, _)| n == "cpu_rewrote_between_reads").map(|&(_, a)| a & !(PAGE - 1)).collect();
    pages.sort_unstable();
    pages.dedup();
    let meets = |r: &[(u64, u64)], page: u64| {
        let i = r.partition_point(|x| x.1 <= page);
        r.get(i).is_some_and(|x| x.0 < page + PAGE)
    };
    let mut out = Vec::new();
    for page in pages {
        let Ok(i) = ci.pages.binary_search_by_key(&page, |p| p.0) else { continue };
        // (Command words the CP fetched stand over the page whatever the CPU wrote: the replay takes those from the fetch.)
        if meets(&start.fetched_ranges, page) {
            continue;
        }
        let e = &ci.ents[ci.pages[i].1 as usize..ci.pages[i].2 as usize];
        // (first, last, what the submissions first..=last see), by `at`'s own definition.
        let mut spans: Vec<(u32, u32, Sel)> = Vec::new();
        if e[0].0 > 0 {
            spans.push((0, e[0].0 - 1, Sel::Snap));
        }
        for (j, ent) in e.iter().enumerate() {
            let next = e.get(j + 1).map(|n| n.0);
            // `at` takes the last entry of an interval: an entry the next one shares its interval with is never seen.
            if next == Some(ent.0) {
                continue;
            }
            spans.push((ent.0, next.map_or(u32::MAX, |n| n - 1), sel_of(Some(*ent))));
        }
        for (first_sub, last_sub, sel) in spans {
            let usable = match sel {
                Sel::Live => false,
                Sel::Ver(..) => true,
                Sel::Snap => start.snap_has(page),
            };
            if !usable {
                continue;
            }
            if start.sel_bytes(ci, sel, page).is_some_and(|b| b.len() == PAGE as usize) {
                // The page as the walk sees it for these submissions (`apply_mode`): the version's bytes with the frame's own
                // effects laid over them as the start of the frame (a CP write undone, a GPU write undone from the hold's copy), so a
                // page the GPU also writes holds what the CPU wrote and nothing the frame redoes. The replay swaps a page only
                // while no device work of the frame has written it (`guest::rewrote_pages`), so the swap puts back no result.
                let mut bytes = vec![0u8; PAGE as usize];
                start.apply_mode(page, &mut bytes, CpuMode::One(sel));
                out.push(CpuVer { page, first_sub, last_sub, bytes });
            }
        }
    }
    out
}

/// The pages the CPU wrote after the frame's tail take (`post`: while the frame was analysed and written) that the frame
/// reads and whose saved bytes are the live ones: named `cpu_write_after_frame`.
pub fn post_holes(a: &Analysis, post: &[u64]) -> Vec<(String, u64)> {
    let in_ranges = |r: &[(u64, u64)], lo: u64, hi: u64| {
        let i = r.partition_point(|x| x.1 <= lo);
        r.get(i).is_some_and(|x| x.0 < hi)
    };
    post.iter()
        .filter(|&&p| in_ranges(&a.read_ranges, p, p + PAGE))
        .filter(|&&p| !covered_by(&a.start.fetched_ranges, p, p + PAGE))
        .filter(|&&p| !a.start.saved_apart_from_live(p))
        .map(|&p| ("cpu_write_after_frame".to_string(), p))
        .collect()
}

/// The cross-check of the takes, made at the frame's end (armed saves only): for every page of a saved block, the bytes the
/// tool predicts there now (the last kept version of the page, or the hold's copy when no take reported it) against the live
/// bytes. A page that differs was changed by a writer no take saw. Left out, because the live bytes legitimately differ or
/// the tool has no prediction: pages the frame's own effects cover (CP writes, GPU writes), blocks whose home was stale at
/// the copy, pages reported in the tail or past the version cap (their bytes are not kept), and pages outside the copy that
/// no take reported (the tool has no frame-start content for them). The caller keeps the result until the take that follows
/// (`unseen_holes`): a write between the tail take and this read shows in that take.
pub fn unseen_candidates(a: &Analysis, mem: &dyn GuestMem) -> Vec<u64> {
    let Some(ci) = &a.start.cpu else { return Vec::new() };
    let effects = &a.start.effects;
    let in_effects = |p: u64| {
        let i = effects.partition_point(|x| x.1 <= p);
        effects.get(i).is_some_and(|x| x.0 < p + PAGE)
    };
    let mut out = Vec::new();
    let mut live = Vec::new();
    for &(addr, len, _) in &a.blocks {
        if !mem.mapped(addr, len as u64) {
            continue;
        }
        if a.start.snap.as_ref().is_some_and(|c| c.home_stale.contains(&addr)) {
            continue;
        }
        live.resize(len as usize, 0);
        mem.read(addr, &mut live);
        let mut off = 0usize;
        while off < live.len() {
            let page = addr + off as u64;
            let n = (PAGE as usize).min(live.len() - off);
            let predicted: Option<&[u8]> = match ci.pages.binary_search_by_key(&page, |p| p.0) {
                Ok(k) => match ci.ents[ci.pages[k].2 as usize - 1] {
                    (TAIL, ..) | (_, NO_RUN, _) => None,
                    (_, run, j) => a.start.sel_bytes(ci, Sel::Ver(run, j), page),
                },
                Err(_) => a.start.sel_bytes_snap(page),
            };
            if let Some(p) = predicted {
                let m = n.min(p.len());
                if m > 0 && live[off..off + m] != p[..m] && !in_effects(page) {
                    out.push(page);
                }
            }
            off += PAGE as usize;
        }
    }
    out
}

/// The pages of `unseen_candidates` that the take after them did not report (`post`: written since the tail take, so
/// explained by the write between the two) are the named hole `cpu_write_unseen`.
pub fn unseen_holes(cands: &[u64], post: &[u64]) -> Vec<(String, u64)> {
    let post: HashSet<u64> = post.iter().map(|&p| p & !(PAGE - 1)).collect();
    cands.iter().filter(|p| !post.contains(p)).map(|&p| ("cpu_write_unseen".to_string(), p)).collect()
}

/// Whether one merged range holds all of [lo, hi).
fn covered_by(r: &[(u64, u64)], lo: u64, hi: u64) -> bool {
    let i = r.partition_point(|x| x.1 <= lo);
    r.get(i).is_some_and(|x| x.0 <= lo && hi <= x.1)
}

/// The first register of each queue where the walk's end state differs from the old core's state at the next hold:
/// the hole `regs_walk_differs` with the register's address (0 when a carried field or the context stack differs).
pub fn walk_differs(walk: &[(u32, RegSeed)], old: &[(u32, RegSeed)]) -> Vec<(String, u64)> {
    use super::regs::{CTX_BASE, SH_BASE, UC_BASE};
    let mut out = Vec::new();
    for (q, w) in walk {
        let Some((_, o)) = old.iter().find(|(oq, _)| oq == q) else { continue };
        let first = |a: &[u32], b: &[u32], base: u32| a.iter().zip(b).position(|(x, y)| x != y).map(|k| (base + 4 * k as u32) as u64);
        let at = first(&w.ctx, &o.ctx, CTX_BASE).or_else(|| first(&w.sh, &o.sh, SH_BASE)).or_else(|| first(&w.uc, &o.uc, UC_BASE)).or_else(|| {
            let carried = |s: &RegSeed| (s.index_base, s.index_count, s.num_instances, s.draw_indirect_base, s.dispatch_indirect_base, s.stack.len());
            (carried(w) != carried(o)).then_some(0)
        });
        if let Some(a) = at {
            out.push(("regs_walk_differs".to_string(), a));
        }
    }
    out
}

/// Writes frame `i`: its commands, its blocks (as at the frame start; identical ones stored once) and its block list.
pub fn write_frame(dir: &Path, i: usize, store: &mut BlockStore, a: &Analysis, mem: &dyn GuestMem) -> std::io::Result<()> {
    std::fs::write(dir.join(format!("cmd-{i}.nftrace")), &a.trace)?;
    let mut list = Vec::with_capacity(a.blocks.len());
    let mut buf = Vec::new();
    for &(addr, len, _) in &a.blocks {
        buf.resize(len as usize, 0);
        mem.read(addr, &mut buf);
        a.start.apply(addr, &mut buf);
        list.push((addr, store.add(addr, &buf)?));
    }
    savefmt::write_frame_blocks(dir, i, &list)?;
    savefmt::write_regs(dir, i, &a.start_regs)?;
    if !a.cpuv.is_empty() {
        savefmt::write_cpuv(dir, i, &a.cpuv)?;
    }
    if !a.cpur.vers.is_empty() {
        savefmt::write_cpur(dir, i, &a.cpur)?;
    }
    store.flush()
}

/// The kernel's map data taken at a saved frame's hold (`mem::map_snapshot`, `ps5::prt_apertures`), once per frame.
#[derive(Clone, Debug, Default)]
pub struct FrameMaps {
    /// `MAP_GEN` the table is of.
    pub generation: u64,
    pub recs: Vec<crate::mem::MapRec>,
    /// The apertures at the hold: (base, size) for index 0 to 2; size 0 is not set.
    pub prt: [(u64, u64); 3],
}

/// The class byte of each block of `blocks` ((address, length), in the order of `frame-<i>.blocks`) from the map table `maps`
/// (sorted, disjoint: `mem::map_snapshot_in`): `savefmt::class_byte` of the record the whole block lies in (or of the records
/// it spans when they have one class); `CLS_UNMAPPED` when no record overlaps the block; `CLS_MIXED` when it covers a gap or
/// records of different class. One binary search per block, then the records the block spans.
pub fn class_bytes(blocks: &[(u64, u32)], maps: &[crate::mem::MapRec]) -> Vec<u8> {
    blocks
        .iter()
        .map(|&(addr, len)| {
            let end = addr.saturating_add(len.max(1) as u64);
            let first = maps.partition_point(|r| r.end() <= addr);
            let mut at = addr;
            let mut class: Option<u8> = None;
            for r in maps[first..].iter().take_while(|r| r.start < end) {
                let c = savefmt::class_byte(r.kind, r.prot);
                if r.start > at || class.is_some_and(|k| k != c) {
                    return savefmt::CLS_MIXED;
                }
                class = Some(c);
                at = r.end();
            }
            match class {
                None => savefmt::CLS_UNMAPPED,
                Some(_) if at < end => savefmt::CLS_MIXED,
                Some(c) => c,
            }
        })
        .collect()
}

/// What `write_maps` adds to the frame's `meta.txt` entry.
pub struct MapsWritten {
    pub maps: savefmt::MapsMeta,
    /// Blocks with no mapping at the hold and blocks over mixed classes (`CLS_UNMAPPED`, `CLS_MIXED`): a save's check expects none.
    pub unmapped: u64,
    pub mixed: u64,
    pub prt: Vec<(u32, u64, u64)>,
    pub mapchg: Vec<crate::mem::MapChange>,
}

/// Writes `maps-<i>.bin` and `cls-<i>.bin` beside frame `i` (`blocks`: the frame's blocks as `write_frame` listed them) and returns
/// their meta lines. `changes`: what `mem::changes_since(maps.generation)` answered at the frame's end (the generation it ends at and
/// the changes since the hold), None when the change log no longer reached back; `now`: the generation then. Once per saved frame.
pub fn write_maps(dir: &Path, i: usize, blocks: &[(u64, u32)], maps: &FrameMaps, changes: Option<(u64, Vec<crate::mem::MapChange>)>, now: u64) -> std::io::Result<MapsWritten> {
    savefmt::write_maps(dir, i, &maps.recs)?;
    let cls = class_bytes(blocks, &maps.recs);
    savefmt::write_cls(dir, i, &cls)?;
    let (gen1, known, mapchg) = match changes {
        Some((g, v)) => (g, true, v),
        None => (now, false, Vec::new()),
    };
    let prt = maps.prt.iter().enumerate().filter(|(_, p)| p.1 != 0).map(|(k, p)| (k as u32, p.0, p.1)).collect();
    let count = |m: u8| cls.iter().filter(|&&c| c == m).count() as u64;
    Ok(MapsWritten { unmapped: count(savefmt::CLS_UNMAPPED), mixed: count(savefmt::CLS_MIXED), maps: savefmt::MapsMeta { records: maps.recs.len() as u64, gen0: maps.generation, gen1: gen1.max(maps.generation), changes_known: known }, prt, mapchg })
}

/// What `meta.txt` says about a frame.
pub fn frame_meta(a: &Analysis, flip: u64, extra_holes: &[(String, u64)]) -> FrameMeta {
    let mut holes = a.holes.clone();
    holes.extend_from_slice(extra_holes);
    // (NFSAVE3: the non-resident spans are the union of the frame's, sorted and disjoint: one line for each run of pages, the same
    // addresses; the metadata pairs are listed once each.)
    let mut metab = a.meta_pairs.clone();
    metab.sort_unstable();
    metab.dedup();
    FrameMeta {
        flip,
        display: a.display.map(|d| (d.width, d.height, d.pixel_format, d.address)),
        holes,
        gpu: Vec::new(),
        cpuw: None,
        cpuh: None,
        gpuw: None,
        cpuv: (!a.cpuv.is_empty()).then_some(a.cpuv.len() as u64),
        nonres: savefmt::merge_spans(a.nonresident.clone()),
        gimg: None,
        metab,
        notes: Vec::new(),
        cpur: (!a.cpur.vers.is_empty()).then_some((a.cpur.rels.len() as u64, a.cpur.vers.len() as u64)),
        maps: None,
        prt: Vec::new(),
        mapchg: Vec::new(),
        map_planes: Vec::new(),
    }
}

/// The pages the CPU wrote during a frame (armed saves only), sorted and distinct: every page of every submission
/// interval's takes (kept versions and lost ones), the tail and the take after the frame was written (`post`). Failed takes
/// are not pages: the caller counts them (`CpuTakes::failed`) and the list says so in `meta.txt`.
pub fn cpu_written_pages(takes: &CpuTakes, post: &[u64]) -> Vec<u64> {
    let mut v: Vec<u64> = Vec::new();
    for (_, at, bytes) in &takes.dirty {
        v.extend((0..bytes.len() as u64 / PAGE).map(|k| (at & !(PAGE - 1)) + k * PAGE));
    }
    v.extend(takes.lost.iter().map(|&(_, p)| p & !(PAGE - 1)));
    v.extend(takes.tail.iter().map(|&p| p & !(PAGE - 1)));
    v.extend(post.iter().map(|&p| p & !(PAGE - 1)));
    v.sort_unstable();
    v.dedup();
    v
}

/// The counting mode's line for one frame.
pub fn count_line(i: usize, a: &Analysis, mapped: (u64, u64, u64)) -> String {
    let mib = |b: u64| format!("{:.1}", b as f64 / (1 << 20) as f64);
    let origins: Vec<String> = a.by_origin().iter().map(|(n, c, b)| format!("{n} {c} ({} MiB)", mib(*b))).collect();
    format!(
        "save-count: frame {i}: {} touched blocks, {} MiB (by origin, overlapping: {}); mapped GPU-visible {} MiB direct + {} MiB flexible in {} mappings; {} named holes; {} draws, {} dispatches, {} packets",
        a.blocks.len(),
        mib(a.bytes()),
        origins.join(", "),
        mib(mapped.0),
        mib(mapped.1),
        mapped.2,
        a.holes.len(),
        a.draws,
        a.dispatches,
        a.packets
    )
}

/// The save's `exe=` value: the running executable's file name.
pub fn exe_name() -> String {
    std::env::current_exe().ok().and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned())).unwrap_or_else(|| "unknown".to_string())
}

/// Production inputs of `analyse`: the video-out port's display buffer and the image cache.
pub fn live_display() -> DisplayFn {
    Box::new(|index| {
        crate::hle::libs::videoout::display_buffer(index).map(|(b, a)| FlipInfo { display_ordinal: 0, address: b.addr, width: a.width, height: a.height, pitch: a.pitch, pixel_format: a.pixel_format })
    })
}

pub fn live_gpu_image() -> Arc<dyn Fn(u64) -> bool + Send + Sync> {
    Arc::new(|base| crate::gpu::exec::enabled() && crate::gpu::images::with(|im| im.gpu_written_at(base)))
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::desc::Tsharp;
    use crate::hle::libs::agc_cmd::{DS_MAGIC, op, pop};
    use super::super::savefmt::SaveReader;

    /// A sparse fake guest: pages written by tests, a list of mapped runs.
    #[derive(Default)]
    struct FakeMem {
        pages: Mutex<HashMap<u64, Vec<u8>>>,
        runs: Vec<(u64, u64)>,
        /// Pages (4 KiB) a `read_unheld` refuses.
        held: Mutex<Vec<u64>>,
    }

    impl FakeMem {
        fn new(runs: &[(u64, u64)]) -> Arc<FakeMem> {
            Arc::new(FakeMem { pages: Mutex::new(HashMap::new()), runs: runs.to_vec(), held: Mutex::new(Vec::new()) })
        }
        fn put(&self, a: u64, bytes: &[u8]) {
            let mut g = self.pages.lock();
            for (i, b) in bytes.iter().enumerate() {
                g.entry((a + i as u64) / 4096).or_insert_with(|| vec![0; 4096])[((a + i as u64) % 4096) as usize] = *b;
            }
        }
        fn put_words(&self, a: u64, words: &[u32]) {
            let b: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            self.put(a, &b);
        }
        fn run(&self, a: u64) -> Option<(u64, u64)> {
            self.runs.iter().copied().find(|r| r.0 <= a && a < r.1)
        }
    }

    impl GuestMem for FakeMem {
        fn valid(&self, _a: u64, _len: u64) -> bool {
            true
        }
        fn mapped(&self, a: u64, len: u64) -> bool {
            self.run(a).is_some_and(|r| a + len <= r.1)
        }
        fn read(&self, a: u64, out: &mut [u8]) {
            let g = self.pages.lock();
            for (i, o) in out.iter_mut().enumerate() {
                *o = g.get(&((a + i as u64) / 4096)).map_or(0, |p| p[((a + i as u64) % 4096) as usize]);
            }
        }
        fn read_unheld(&self, a: u64, out: &mut [u8]) -> bool {
            let held = self.held.lock().clone();
            if (a / 4096..=(a + out.len() as u64 - 1) / 4096).any(|p| held.contains(&(p * 4096))) {
                return false;
            }
            self.read(a, out);
            true
        }
        fn span_end(&self, a: u64) -> Option<u64> {
            self.run(a).map(|r| r.1)
        }
    }

    const BASE: u64 = 0x4_0000_0000;

    fn pkt(opcode: u32, payload: &[u32]) -> Vec<u32> {
        let mut v = vec![(3 << 30) | (((payload.len() as u32) - 1) << 16) | (opcode << 8)];
        v.extend_from_slice(payload);
        v
    }

    fn cat(parts: &[Vec<u32>]) -> Vec<u32> {
        parts.iter().flatten().copied().collect()
    }

    fn no_gpu_image() -> Arc<dyn Fn(u64) -> bool + Send + Sync> {
        Arc::new(|_| false)
    }

    fn no_display() -> DisplayFn {
        Box::new(|_| Some(FlipInfo { display_ordinal: 0, address: 0x4_1000_0000, width: 1920, height: 1080, pitch: 1920, pixel_format: 0 }))
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("nfsave-frame-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn lo(a: u64) -> u32 {
        a as u32
    }
    fn hi(a: u64) -> u32 {
        (a >> 32) as u32
    }

    /// The frame used by the tests: a label write, an indexed draw with its index buffer, an indirect dispatch,
    /// and a flip.
    fn frame(mem: &FakeMem) -> (FrameInput, u64, u64, u64) {
        let (cmd, label, index, args) = (BASE, BASE + 0x20_0000, BASE + 0x30_0000, BASE + 0x40_0000);
        let words = cat(&[
            // WRITE_DATA to memory (dst 5): the label.
            pkt(op::WRITE_DATA, &[5 << 8, lo(label), hi(label), 0x77]),
            pkt(op::INDEX_BASE, &[lo(index), hi(index)]),
            pkt(op::INDEX_BUFFER_SIZE, &[100]),
            // INDEX_TYPE 0 = 16-bit indices.
            pkt(op::INDEX_TYPE, &[0]),
            // DRAW_INDEX_2: max size, index base lo/hi, count, initiator. 50 indices of 2 bytes at `index`.
            pkt(op::DRAW_INDEX_2, &[100, lo(index), hi(index), 50, 0]),
            // DISPATCH_INDIRECT with an address: 12 bytes of arguments at `args`.
            pkt(op::DISPATCH_INDIRECT, &[lo(args), hi(args), 0]),
            pkt(op::NOP, &[DS_MAGIC, pop::FLIP, 1, 0, 0, 0, 0]),
        ]);
        mem.put_words(cmd, &words);
        mem.put_words(label, &[0x11]);
        mem.put_words(index, &[0xABCD_EF01]);
        mem.put_words(args, &[1, 1, 1]);
        let input = FrameInput { subs: vec![(crate::gpu::GFX, vec![(cmd, words.len() as u32)])], ..Default::default() };
        (input, label, index, args)
    }

    fn mem() -> Arc<FakeMem> {
        FakeMem::new(&[(BASE, BASE + 0x50_0000)])
    }

    impl FrameInput {
        fn clone_for_test(&self) -> FrameInput {
            FrameInput { subs: self.subs.clone(), cpu: self.cpu.clone(), ..Default::default() }
        }
    }

    #[test]
    fn dry_run_finds_the_touched_blocks() {
        let m = mem();
        let (input, label, index, args) = frame(&m);
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        let at: Vec<u64> = a.blocks.iter().map(|b| b.0).collect();
        // The command buffer, the index buffer and the indirect arguments are touched; the label only written.
        assert!(at.contains(&(BASE / BLOCK * BLOCK)), "command buffer block: {at:x?}");
        assert!(at.contains(&(index / BLOCK * BLOCK)), "index block: {at:x?}");
        assert!(at.contains(&(args / BLOCK * BLOCK)), "indirect block: {at:x?}");
        assert!(!at.contains(&(label / BLOCK * BLOCK)), "a block only written is not read: {at:x?}");
        let origin_of = |addr: u64| a.blocks.iter().find(|b| b.0 == addr / BLOCK * BLOCK).unwrap().2;
        assert_ne!(origin_of(index) & origin::INDEX, 0);
        assert_ne!(origin_of(args) & origin::INDIRECT, 0);
        assert_eq!((a.draws, a.dispatches), (1, 1));
        // The flip named the display buffer.
        assert_eq!(a.display.map(|d| (d.width, d.height, d.address)), Some((1920, 1080, 0x4_1000_0000)));
        // The commands are NFTRACE1 and parse back: the submission start and the buffer.
        let recs = super::super::trace::parse(&a.trace).unwrap();
        assert!(recs.iter().any(|r| r.kind == super::super::trace::KIND_SUBMISSION_BUFFER && r.base == BASE));
        // A draw with no pixel stage bound, no shader registered and no target: the only holes are none.
        assert!(a.holes.is_empty(), "{:?}", a.holes);
    }

    #[test]
    fn counting_mode_prints_blocks_bytes_and_mapped() {
        let m = mem();
        let (input, ..) = frame(&m);
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        let line = count_line(2, &a, (3 << 20, 1 << 20, 9));
        assert!(line.starts_with(&format!("save-count: frame 2: {} touched blocks, ", a.blocks.len())), "{line}");
        assert!(line.contains("mapped GPU-visible 3.0 MiB direct + 1.0 MiB flexible in 9 mappings"), "{line}");
        assert!(line.contains("1 draws, 1 dispatches"), "{line}");
        assert!(a.bytes() > 0 && a.bytes() <= a.blocks.len() as u64 * BLOCK);
        // Counting writes no file.
        assert!(!std::env::temp_dir().join("nfsave-frame-count").exists());
    }

    #[test]
    fn a_write_during_the_frame_does_not_change_the_saved_block() {
        // The frame's CP write changed a word in a block the draw reads (the index buffer): the live memory holds the
        // value after the write, the kept before-image the value the frame started with.
        let m = mem();
        let (mut input, _label, index, _args) = frame(&m);
        m.put_words(index, &[0x2222_2222]); // after the frame's write
        input.before.push((index, 0x1111_1111u32.to_le_bytes().to_vec())); // before it
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        let dir = scratch("start");
        std::fs::create_dir_all(&dir).unwrap();
        let mut store = BlockStore::create(&dir).unwrap();
        write_frame(&dir, 0, &mut store, &a, &*m).unwrap();
        savefmt::Meta { screen: "test".into(), exe: "x.exe".into(), frames: vec![frame_meta(&a, 1, &[])] }.write(&dir).unwrap();
        let r = SaveReader::open(&dir).unwrap();
        let list = r.frame_blocks(0).unwrap();
        let (_, h) = list.iter().find(|b| b.0 == index / BLOCK * BLOCK).copied().unwrap();
        let raw = r.block(index / BLOCK * BLOCK, h).unwrap();
        let off = (index % BLOCK) as usize;
        assert_eq!(u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()), 0x1111_1111, "the block holds the frame-start word");
        // The command file is there and parses.
        assert!(super::super::trace::parse(&std::fs::read(dir.join("cmd-0.nftrace")).unwrap()).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_save_replays_on_the_file_host_block_for_block() {
        // The round trip of the contract: this writer saves a frame, the replay side's file host reads it back.
        use super::super::file_host::{FileHost, Save, HOLE_UNSAVED_READ};
        let m = mem();
        let (input, label, index, _args) = frame(&m);
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        let dir = scratch("roundtrip");
        std::fs::create_dir_all(&dir).unwrap();
        let mut store = BlockStore::create(&dir).unwrap();
        write_frame(&dir, 0, &mut store, &a, &*m).unwrap();
        // A second frame that names no display (the old core's port gave none): the save omits the display line.
        let mut b = analyse(&input, m.clone(), no_gpu_image(), no_display());
        b.display = None;
        write_frame(&dir, 1, &mut store, &b, &*m).unwrap();
        savefmt::Meta {
            screen: "round trip".into(),
            exe: "x.exe".into(),
            frames: vec![frame_meta(&a, 11, &[]), frame_meta(&b, 12, &[("target_contents".to_string(), 0x4_1000_0000)])],
        }
        .write(&dir)
        .unwrap();

        let save = Arc::new(Save::open(&dir).unwrap());
        assert_eq!((save.meta.screen.as_str(), save.meta.frames, save.meta.flip.clone()), ("round trip", 2, vec![11, 12]));
        let d = save.meta.display[0].unwrap();
        assert_eq!((d.width, d.height, d.format, d.address), (1920, 1080, 0, 0x4_1000_0000));
        assert_eq!(save.meta.display[1], None, "no display is a named hole, not a guessed one");
        assert_eq!(save.meta.holes[1], vec![("target_contents".to_string(), 0x4_1000_0000)]);

        // Block for block: every block the writer listed reads back equal through the host, with no hole.
        let host = FileHost::new(save.clone(), 0).unwrap();
        let r = SaveReader::open(&dir).unwrap();
        let list = r.frame_blocks(0).unwrap();
        assert!(!list.is_empty());
        for &(addr, hash) in &list {
            let want = r.block(addr, hash).unwrap();
            let mut live = vec![0u8; want.len()];
            m.read(addr, &mut live);
            assert_eq!(want, live, "writer's block {addr:x} is the live memory");
            for off in (0..want.len()).step_by(8) {
                let got = host.rd64(addr + off as u64);
                assert_eq!(got.to_le_bytes(), want[off..off + 8], "block {addr:x}+{off:x}");
            }
        }
        assert!(host.holes().is_empty(), "{:?}", host.holes());
        assert_eq!(host.rd32(index), 0xABCD_EF01);

        // A block the writer did not save (the label block was only written) is a named hole, never silent zero.
        assert_eq!(host.rd32(label), 0);
        let h = host.holes();
        assert_eq!(h.len(), 1);
        assert_eq!((h[0].kind, h[0].first), (HOLE_UNSAVED_READ, label));

        // The saved commands replay on the host: the same counts the dry run made, and the flip is answered.
        host.reset(0).unwrap();
        let records = super::super::trace::parse(&std::fs::read(save.trace_path(0)).unwrap()).unwrap();
        let host = Arc::new(host);
        // (An NFSAVE3 save: the registers come from the file.)
        assert_eq!(save.meta.format, savefmt::FORMAT);
        let seeds = save.regs(0).unwrap().expect("an NFSAVE3 frame has its registers");
        let rep = super::super::trace::replay_on(&records, host.clone(), &|a, w| host.put(a, w), &seeds);
        let q = rep.queue("gfx").unwrap().counts;
        assert_eq!((q.draws, q.dispatches, q.flips), (a.draws, a.dispatches, 1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The index block, a snapshot of the live memory as the frame's start, then the CPU writes the index word.
    fn cpu_write_setup() -> (Arc<FakeMem>, FrameInput, StartCopy, u64, u64) {
        let m = mem();
        let (input, _label, index, args) = frame(&m);
        let first = analyse(&input, m.clone(), no_gpu_image(), no_display());
        let cand: BTreeMap<u64, u32> = first.blocks.iter().map(|b| (b.0, b.1)).collect();
        let snap = copy_blocks(&cand, &*m, u64::MAX, &|_, _| false);
        assert_eq!(snap.blocks.len(), 3, "the command, index and indirect blocks");
        // The CPU changes the index word after the hold, outside anything the frame itself does.
        m.put_words(index, &[0x2222_2222]);
        (m, input, snap, index, args)
    }

    fn saved_word(a: &Analysis, m: &FakeMem, name: &str, at: u64) -> u32 {
        let dir = scratch(name);
        std::fs::create_dir_all(&dir).unwrap();
        let mut store = BlockStore::create(&dir).unwrap();
        write_frame(&dir, 0, &mut store, a, m).unwrap();
        savefmt::Meta { screen: "t".into(), exe: "x.exe".into(), frames: vec![frame_meta(a, 1, &[])] }.write(&dir).unwrap();
        let r = SaveReader::open(&dir).unwrap();
        let (_, h) = r.frame_blocks(0).unwrap().iter().find(|b| b.0 == at / BLOCK * BLOCK).copied().unwrap();
        let raw = r.block(at / BLOCK * BLOCK, h).unwrap();
        let off = (at % BLOCK) as usize;
        let _ = std::fs::remove_dir_all(&dir);
        u32::from_le_bytes(raw[off..off + 4].try_into().unwrap())
    }

    #[test]
    fn a_gpu_write_is_not_a_hole_and_a_missing_block_is_named() {
        let (m, mut input, snap, index, args) = cpu_write_setup();
        // (1) A word the CPU changed after the hold that no take saw: the takes are what know the CPU's writes (see the
        // cpu_* tests), so this frame names nothing and the block keeps the live word.
        let full = Arc::new(StartCopy { blocks: snap.blocks.clone(), ..Default::default() });
        input.start_copy = Some(full.clone());
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(a.holes.is_empty(), "{:?}", a.holes);
        assert_eq!(saved_word(&a, &m, "cpu1", index), 0x2222_2222);
        // (2) The same word inside a noted GPU range: the replay redoes the write, so the block holds the start word.
        input.gpu_writes = vec![(index, 4)];
        let b = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(b.holes.is_empty(), "{:?}", b.holes);
        assert_eq!(saved_word(&b, &m, "cpu2", index), 0xABCD_EF01, "the exact frame-start word");
        // (3) A touched block missing from the copy: a GPU write over it is named; with none there is no hole.
        let mut part = StartCopy::default();
        for (a, v) in &snap.blocks {
            if *a != args / BLOCK * BLOCK {
                part.blocks.insert(*a, v.clone());
            }
        }
        input.gpu_writes = vec![(args, 4)];
        input.start_copy = Some(Arc::new(part));
        let c = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(c.holes.contains(&("gpu_write_not_undone".to_string(), args / BLOCK * BLOCK)), "{:?}", c.holes);
        assert!(!c.holes.iter().any(|h| h.0 == "block_not_snapshotted" || h.0 == "cpu_write_during_frame"), "{:?}", c.holes);
        input.gpu_writes.clear();
        let c2 = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(c2.holes.is_empty(), "a block outside the copy that nothing wrote is the live bytes: {:?}", c2.holes);
        // A CP write kept in `before` with no GPU range (the save does not take the CP's own writes as the GPU's): the block it
        // sits in stays unnamed, though outside the copy.
        input.before = vec![(args, 0x1u32.to_le_bytes().to_vec())];
        let c3 = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(!c3.holes.iter().any(|h| h.0 == "gpu_write_not_undone"), "{:?}", c3.holes);
        input.before.clear();
        // (4) The copy says a home held GPU results at the hold: named.
        let mut homed = StartCopy::default();
        for (a, v) in &snap.blocks {
            homed.blocks.insert(*a, v.clone());
        }
        homed.home_stale.insert(index / BLOCK * BLOCK);
        input.gpu_writes = vec![(index, 4)];
        input.start_copy = Some(Arc::new(homed));
        let d = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert_eq!(d.holes, vec![("gpu_home_not_written_back".to_string(), index / BLOCK * BLOCK)], "{:?}", d.holes);
        // (5) A big CP write over a block in the copy is no hole (the copy holds the start); over one outside it, still is.
        let mut e = FrameInput { subs: input.subs.clone(), ..Default::default() };
        e.start_copy = Some(Arc::new(StartCopy { blocks: snap.blocks.clone(), ..Default::default() }));
        e.unrestored.push((index, 1 << 20));
        let g = analyse(&e, m.clone(), no_gpu_image(), no_display());
        assert!(!g.holes.iter().any(|h| h.0 == "cp_write_not_undone"), "{:?}", g.holes);
        assert_eq!(saved_word(&g, &m, "cpu5", index), 0xABCD_EF01, "the copy stands over the big write's range");
        e.start_copy = Some(Arc::new(StartCopy::default()));
        let h = analyse(&e, m.clone(), no_gpu_image(), no_display());
        assert!(h.holes.iter().any(|x| x.0 == "cp_write_not_undone"), "{:?}", h.holes);
    }

    /// A frame of gfx submissions, one command buffer each: submission k draws the index buffer when `reads[k]`, and is a
    /// NOP otherwise. The index word is `v0` in the live memory.
    fn frame_of(m: &FakeMem, reads: &[bool], v0: u32) -> (FrameInput, u64) {
        let index = BASE + 0x30_0000;
        let subs = reads
            .iter()
            .enumerate()
            .map(|(k, &r)| {
                let cmd = BASE + 0x100 * k as u64;
                let words = if r {
                    cat(&[
                        pkt(op::INDEX_BASE, &[lo(index), hi(index)]),
                        pkt(op::INDEX_BUFFER_SIZE, &[100]),
                        pkt(op::INDEX_TYPE, &[0]),
                        pkt(op::DRAW_INDEX_2, &[100, lo(index), hi(index), 50, 0]),
                    ])
                } else {
                    pkt(op::NOP, &[0])
                };
                m.put_words(cmd, &words);
                (crate::gpu::GFX, vec![(cmd, words.len() as u32)])
            })
            .collect();
        m.put_words(index, &[v0]);
        (FrameInput { subs, ..Default::default() }, index)
    }

    /// A page whose first word is `v`.
    fn page_with(v: u32) -> Box<[u8]> {
        let mut b = vec![0u8; 4096];
        b[..4].copy_from_slice(&v.to_le_bytes());
        b.into_boxed_slice()
    }

    /// A hold's copy holding the index block with the word `v`.
    fn copy_with(index: u64, v: u32) -> Arc<StartCopy> {
        let mut blk = vec![0u8; BLOCK as usize];
        blk[(index % BLOCK) as usize..][..4].copy_from_slice(&v.to_le_bytes());
        let mut c = StartCopy::default();
        c.blocks.insert(index / BLOCK * BLOCK, blk);
        Arc::new(c)
    }

    fn cpu_holes(a: &Analysis) -> Vec<(String, u64)> {
        a.holes.iter().filter(|h| h.0.starts_with("cpu_") || h.0 == "read_after_cpu_wait").cloned().collect()
    }

    #[test]
    fn a_read_gets_the_version_of_its_submission_and_a_later_rewrite_changes_nothing() {
        // Version 0 is read by submission 0, the CPU rewrote the page at 2: the live word is the rewrite, the saved one v0.
        let m = mem();
        let (mut input, index) = frame_of(&m, &[true, false, false], 0x2222_2222);
        let page = index & !4095;
        input.cpu = Some(Arc::new(CpuTakes { dirty: vec![(0, page, page_with(0x0A0A)), (2, page, page_with(0x2222_2222))], ..Default::default() }));
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(a.holes.is_empty(), "{:?}", a.holes);
        assert_eq!(saved_word(&a, &m, "ver0", index), 0x0A0A);
        // The same with the hold's copy present and different: the version still wins (it is newer than the hold).
        input.start_copy = Some(copy_with(index, 0x1111));
        let b = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(b.holes.is_empty(), "{:?}", b.holes);
        assert_eq!(saved_word(&b, &m, "ver0b", index), 0x0A0A);
    }

    #[test]
    fn a_page_first_written_after_its_read_is_the_copy_or_a_named_hole() {
        let m = mem();
        let (mut input, index) = frame_of(&m, &[false, true, false], 0x2222_2222);
        let page = index & !4095;
        // Written at interval 2 (after submission 1 read it).
        input.cpu = Some(Arc::new(CpuTakes { dirty: vec![(2, page, page_with(0x2222_2222))], ..Default::default() }));
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert_eq!(cpu_holes(&a), vec![("cpu_start_not_saved".to_string(), page)], "{:?}", a.holes);
        // In the hold's copy: its bytes, no hole.
        input.start_copy = Some(copy_with(index, 0x0B0B));
        let b = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(cpu_holes(&b).is_empty(), "{:?}", b.holes);
        assert_eq!(saved_word(&b, &m, "late", index), 0x0B0B);
        // Written in the tail only: the same.
        input.cpu = Some(Arc::new(CpuTakes { tail: vec![page], ..Default::default() }));
        let c = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(cpu_holes(&c).is_empty(), "{:?}", c.holes);
        assert_eq!(saved_word(&c, &m, "tail", index), 0x0B0B);
        input.start_copy = None;
        let d = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert_eq!(cpu_holes(&d), vec![("cpu_start_not_saved".to_string(), page)]);
    }

    /// A page a frame reads in a block no earlier frame touched, and the CPU writes after the read: the copy of the earlier
    /// frames' blocks lacks it (`cpu_start_not_saved`); the copy of every block of the watched memory has its start bytes.
    #[test]
    fn a_page_in_a_block_no_earlier_frame_touched_is_saved_from_the_copy_of_all_the_watched_memory() {
        let m = mem();
        let (mut input, index) = frame_of(&m, &[false, true, false], 0x0B0B);
        let page = index & !4095;
        input.cpu = Some(Arc::new(CpuTakes { dirty: vec![(2, page, page_with(0x2222_2222))], ..Default::default() }));
        let runs = [(BASE, BASE + 0x50_0000)];
        let stale = |_: u64, _: u64| false;
        // The earlier frames touched nothing here: the copy of their blocks is empty, and the page is named.
        let mut early = copy_blocks(&BTreeMap::new(), &*m, u64::MAX, &stale);
        assert!(early.blocks.is_empty());
        input.start_copy = Some(Arc::new(StartCopy::default()));
        let before = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert_eq!(cpu_holes(&before), vec![("cpu_start_not_saved".to_string(), page)], "{:?}", before.holes);
        // Every block of the watched runs is copied at the hold, then the CPU writes the page.
        let st = fill_blocks(&mut early, &runs, &*m, u64::MAX, &stale);
        assert_eq!((st.added, st.skipped, st.capped), (0x50_0000 / BLOCK, 0, false), "{st:?}");
        m.put_words(index, &[0x2222_2222]);
        input.start_copy = Some(Arc::new(early));
        let after = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(cpu_holes(&after).is_empty(), "{:?}", after.holes);
        assert_eq!(saved_word(&after, &m, "fillcopy", index), 0x0B0B, "the word at the hold, not the CPU's later write");
    }

    #[test]
    fn the_fill_keeps_what_the_copy_has_skips_held_and_unmapped_blocks_and_stops_at_its_cap() {
        let m = FakeMem::new(&[(BASE, BASE + 3 * BLOCK), (BASE + 5 * BLOCK, BASE + 6 * BLOCK + 0x1000)]);
        m.put_words(BASE, &[1]);
        m.put_words(BASE + BLOCK, &[2]);
        m.put_words(BASE + 2 * BLOCK, &[3]);
        let none = |_: u64, _: u64| false;
        // A block the copy holds is kept as it is; a held block is left out and counted; the unmapped gap holds none.
        let mut c = StartCopy::default();
        c.blocks.insert(BASE, vec![9u8; BLOCK as usize]);
        c.home_stale.insert(BASE);
        m.held.lock().push(BASE + BLOCK + 0x3000);
        let runs = [(BASE, BASE + 3 * BLOCK), (BASE + 5 * BLOCK, BASE + 6 * BLOCK + 0x1000)];
        let st = fill_blocks(&mut c, &runs, &*m, u64::MAX, &|a, _| a == BASE + 2 * BLOCK);
        assert_eq!((st.added, st.skipped, st.capped), (3, 1, false), "{st:?}");
        assert_eq!(st.held, vec![BASE + BLOCK], "the held block is named for the caller to read as the host serves it");
        let mut keys: Vec<u64> = c.blocks.keys().copied().collect();
        keys.sort_unstable();
        assert_eq!(keys, vec![BASE, BASE + 2 * BLOCK, BASE + 5 * BLOCK, BASE + 6 * BLOCK], "the held block is not in it");
        assert_eq!(c.blocks[&(BASE + 6 * BLOCK)].len(), 0x1000, "the last block is as long as its run");
        assert_eq!(c.blocks[&BASE][0], 9, "an earlier frame's block is not copied again");
        assert_eq!(c.blocks[&(BASE + 2 * BLOCK)][..4], 3u32.to_le_bytes());
        assert_eq!(c.blocks[&(BASE + 5 * BLOCK)].len(), BLOCK as usize);
        assert!(c.home_stale.contains(&(BASE + 2 * BLOCK)) && c.home_stale.contains(&BASE), "the stale mark is made per block copied");
        // The cap: the blocks after the first that does not fit are not copied, and it says so.
        let mut d = StartCopy::default();
        m.held.lock().clear();
        let st = fill_blocks(&mut d, &runs, &*m, 2 * BLOCK, &none);
        assert_eq!((st.added, st.capped), (2, true), "{st:?}");
    }

    #[test]
    fn a_page_the_cpu_never_wrote_is_exact_as_live_bytes_even_outside_the_copy() {
        let m = mem();
        let (mut input, index) = frame_of(&m, &[true, false], 0x3333);
        // Another page was written (never read), the copy holds nothing: the read page is not written, so no hole.
        input.cpu = Some(Arc::new(CpuTakes { dirty: vec![(0, BASE + 0x40_0000, page_with(7))], ..Default::default() }));
        input.start_copy = Some(Arc::new(StartCopy::default()));
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(a.holes.is_empty(), "{:?}", a.holes);
        assert_eq!(saved_word(&a, &m, "unwritten", index), 0x3333);
    }

    #[test]
    fn different_bytes_between_two_reads_are_named_and_the_first_is_saved() {
        let m = mem();
        let (mut input, index) = frame_of(&m, &[true, false, true], 0x2222);
        let page = index & !4095;
        input.cpu = Some(Arc::new(CpuTakes { dirty: vec![(0, page, page_with(0x0A0A)), (2, page, page_with(0x2222))], ..Default::default() }));
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert_eq!(cpu_holes(&a), vec![("cpu_rewrote_between_reads".to_string(), page)], "{:?}", a.holes);
        assert_eq!(saved_word(&a, &m, "rewrote", index), 0x0A0A);
        // A rewrite with the same bytes is no hole.
        input.cpu = Some(Arc::new(CpuTakes { dirty: vec![(0, page, page_with(0x0A0A)), (2, page, page_with(0x0A0A))], ..Default::default() }));
        let b = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(cpu_holes(&b).is_empty(), "{:?}", b.holes);
    }

    #[test]
    fn the_versions_of_a_rewritten_page_are_saved_beside_its_hole() {
        let m = mem();
        // Submissions 0 and 2 read the page; the CPU wrote it once, at interval 1 (after submission 0 was queued).
        let (mut input, index) = frame_of(&m, &[true, false, true], 0x2222);
        let page = index & !4095;
        let off = (index - page) as usize;
        input.start_copy = Some(copy_with(index, 0x0C0C));
        input.cpu = Some(Arc::new(CpuTakes { dirty: vec![(1, page, page_with(0x0B0B))], ..Default::default() }));
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert_eq!(cpu_holes(&a), vec![("cpu_rewrote_between_reads".to_string(), page)], "the hole stays: {:?}", a.holes);
        assert_eq!(a.cpuv.len(), 2, "{:?}", a.cpuv.iter().map(|v| (v.page, v.first_sub, v.last_sub)).collect::<Vec<_>>());
        let word = |v: &CpuVer, at: usize| u32::from_le_bytes(v.bytes[at..at + 4].try_into().unwrap());
        // Before the first write: the hold's copy, for submission 0 alone (interval 1 is the write).
        assert_eq!((a.cpuv[0].page, a.cpuv[0].first_sub, a.cpuv[0].last_sub), (page, 0, 0));
        assert_eq!(word(&a.cpuv[0], off), 0x0C0C);
        // From the write on: the version, for every submission that follows.
        assert_eq!((a.cpuv[1].page, a.cpuv[1].first_sub, a.cpuv[1].last_sub), (page, 1, u32::MAX));
        assert_eq!(word(&a.cpuv[1], 0), 0x0B0B);
        assert!(a.cpuv.iter().all(|v| v.bytes.len() == 4096));
        // The meta line and the file follow the count.
        assert_eq!(frame_meta(&a, 1, &[]).cpuv, Some(2));
        let dir = scratch("cpuv-file");
        std::fs::create_dir_all(&dir).unwrap();
        let mut store = BlockStore::create(&dir).unwrap();
        write_frame(&dir, 0, &mut store, &a, &*m).unwrap();
        savefmt::Meta { screen: "t".into(), exe: "x.exe".into(), frames: vec![frame_meta(&a, 1, &[])] }.write(&dir).unwrap();
        assert_eq!(SaveReader::open(&dir).unwrap().cpu_versions(0).unwrap(), Some(a.cpuv.clone()));
        let _ = std::fs::remove_dir_all(&dir);

        // Two kept versions read by submissions 0 and 2: each one's span runs to the next one's interval.
        input.start_copy = None;
        input.cpu = Some(Arc::new(CpuTakes { dirty: vec![(0, page, page_with(0x0A0A)), (2, page, page_with(0x2222))], ..Default::default() }));
        let b = analyse(&input, m.clone(), no_gpu_image(), no_display());
        let spans: Vec<(u32, u32)> = b.cpuv.iter().map(|v| (v.first_sub, v.last_sub)).collect();
        assert_eq!(spans, vec![(0, 1), (2, u32::MAX)]);
        assert_eq!((word(&b.cpuv[0], 0), word(&b.cpuv[1], 0)), (0x0A0A, 0x2222));
        // A version that is not kept (a lost take, the tail) gets no record, and the spans before it end where it starts.
        let (mut input4, index4) = frame_of(&m, &[true, false, true, false], 0x2222);
        assert_eq!(index4, index);
        input4.cpu = Some(Arc::new(CpuTakes { dirty: vec![(0, page, page_with(0x0A0A)), (2, page, page_with(0x2222))], lost: vec![(3, page)], tail: vec![page], ..Default::default() }));
        let c = analyse(&input4, m.clone(), no_gpu_image(), no_display());
        assert_eq!(cpu_holes(&c), vec![("cpu_rewrote_between_reads".to_string(), page)], "{:?}", c.holes);
        let spans: Vec<(u32, u32)> = c.cpuv.iter().map(|v| (v.first_sub, v.last_sub)).collect();
        assert_eq!(spans, vec![(0, 1), (2, 2)], "the lost take and the tail have no record");
    }

    #[test]
    fn a_page_in_the_frames_own_effects_gets_versions_as_the_frame_started() {
        let m = mem();
        let (mut input, index) = frame_of(&m, &[true, false, true], 0x2222);
        let page = index & !4095;
        input.start_copy = Some(copy_with(index, 0x0C0C));
        input.cpu = Some(Arc::new(CpuTakes { dirty: vec![(1, page, page_with(0x0B0B))], ..Default::default() }));
        // A GPU write elsewhere on the page: the versions are the CPU's bytes, the frame's effects undone as the frame starts them.
        input.gpu_writes = vec![(page + 0x800, 4)];
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert_eq!(cpu_holes(&a), vec![("cpu_rewrote_between_reads".to_string(), page)], "the hole stays: {:?}", a.holes);
        assert_eq!(a.cpuv.len(), 2, "{:?}", a.cpuv.len());
        assert_eq!(frame_meta(&a, 1, &[]).cpuv, Some(2));
        // A CP write undone on it: the version holds the bytes the hold's copy has there (the frame's start), not the CPU's.
        input.gpu_writes.clear();
        input.before = vec![(page + 0x900, vec![7, 7, 7, 7])];
        let mut c0 = StartCopy::default();
        let mut blk = vec![0u8; BLOCK as usize];
        blk[(index % BLOCK) as usize..][..4].copy_from_slice(&0x0C0Cu32.to_le_bytes());
        blk[(page % BLOCK) as usize + 0x900..][..4].copy_from_slice(&[1, 2, 3, 4]);
        c0.blocks.insert(index / BLOCK * BLOCK, blk);
        input.start_copy = Some(Arc::new(c0));
        let b = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert_eq!(b.cpuv.len(), 2);
        assert!(b.cpuv.iter().all(|v| v.bytes[0x900..0x904] == [1, 2, 3, 4]), "the effect is undone in every version");
        // Nothing on the page: the versions are recorded (the control of the same input).
        input.before.clear();
        input.start_copy = Some(copy_with(index, 0x0C0C));
        let c = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert_eq!(c.cpuv.len(), 2);
    }

    #[test]
    fn a_read_after_a_wait_the_cpu_releases_names_a_page_written_after_it() {
        let m = mem();
        let (mut input, index) = frame_of(&m, &[false, true, false], 0x2222);
        let page = index & !4095;
        // Submission 0 waits on a label nobody writes (the CPU would release it); submission 1 reads the page and the CPU
        // writes it again at 2.
        let label = BASE + 0x20_0000;
        let wait = pkt(op::WAIT_REG_MEM, &[(1 << 4) | 3, lo(label), hi(label), 1, 0xFFFF_FFFF, 10]);
        m.put_words(BASE, &wait);
        input.subs[0].1 = vec![(BASE, wait.len() as u32)];
        input.cpu = Some(Arc::new(CpuTakes { dirty: vec![(1, page, page_with(0x0A0A)), (2, page, page_with(0x2222))], ..Default::default() }));
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert_eq!(cpu_holes(&a), vec![("read_after_cpu_wait".to_string(), page)], "{:?}", a.holes);
        assert_eq!(saved_word(&a, &m, "wait", index), 0x0A0A);
        // A later write of the same bytes is no different content: every later entry equals the version the read is saved with.
        input.cpu = Some(Arc::new(CpuTakes { dirty: vec![(1, page, page_with(0x2222)), (2, page, page_with(0x2222))], ..Default::default() }));
        let same = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(cpu_holes(&same).is_empty(), "{:?}", same.holes);
        // A later take that was not kept proves nothing: the hole stays.
        input.cpu = Some(Arc::new(CpuTakes { dirty: vec![(1, page, page_with(0x2222))], lost: vec![(2, page)], ..Default::default() }));
        let lost = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert_eq!(cpu_holes(&lost), vec![("read_after_cpu_wait".to_string(), page)], "{:?}", lost.holes);
        input.cpu = Some(Arc::new(CpuTakes { dirty: vec![(1, page, page_with(0x0A0A)), (2, page, page_with(0x2222))], ..Default::default() }));
        // The same without the wait: none.
        input.subs[0].1 = vec![(BASE + 0x800, 1)];
        m.put_words(BASE + 0x800, &pkt(op::NOP, &[0]));
        let b = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(cpu_holes(&b).is_empty(), "{:?}", b.holes);
    }

    #[test]
    fn a_read_after_a_wait_sees_what_the_cpu_had_written_when_the_wait_released() {
        let m = mem();
        let (mut input, index) = frame_of(&m, &[false, true, false], 0x2222);
        let page = index & !4095;
        let label = BASE + 0x20_0000;
        let wait = pkt(op::WAIT_REG_MEM, &[(1 << 4) | 3, lo(label), hi(label), 1, 0xFFFF_FFFF, 10]);
        m.put_words(BASE, &wait);
        input.subs[0].1 = vec![(BASE, wait.len() as u32)];
        let rel = |interval: u32, seq: u32, reference: u64| WaitRel { queue: crate::gpu::GFX, at: BASE, nth: 0, label, reference, interval, seq };
        // Takes: submission 1's (0x0A0A), the release's (the CPU wrote the page between submission 1's queueing and the release:
        // 0x2222), submission 2's (written again after the release: 0x3333).
        let takes = |release: WaitRel| {
            Arc::new(CpuTakes {
                dirty: vec![(1, page, page_with(0x0A0A)), (2, page, page_with(0x2222)), (2, page, page_with(0x3333))],
                seqs: vec![1, 2, 3],
                rel: vec![release],
                ..Default::default()
            })
        };
        // The release is known and later than the submission that reads: the read saw the page as of the release, and that
        // is what is saved; the write after the release is not what it saw. No hole.
        input.cpu = Some(takes(rel(2, 2, 1)));
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(cpu_holes(&a).is_empty(), "{:?}", a.holes);
        assert_eq!(saved_word(&a, &m, "wait-rel", index), 0x2222);
        // A release no later than the submission's own queueing: the submission's own bytes, and no hole either.
        input.cpu = Some(takes(rel(1, 1, 1)));
        let b = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(cpu_holes(&b).is_empty(), "{:?}", b.holes);
        assert_eq!(saved_word(&b, &m, "wait-rel", index), 0x0A0A);
        // A release recorded for another value of the label is not this wait's: the hole stays.
        input.cpu = Some(takes(rel(2, 2, 7)));
        let c = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert_eq!(cpu_holes(&c), vec![("read_after_cpu_wait".to_string(), page)], "{:?}", c.holes);
        // The same read where the bytes are command words the CP fetched (they stand over what the CPU wrote): nothing the CPU
        // wrote reaches the walk there, so no hole.
        input.fetched = vec![(page, vec![0u32; 1024])];
        let d = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(cpu_holes(&d).is_empty(), "{:?}", d.holes);
    }

    #[test]
    fn the_command_processors_names_are_the_walks_queue_numbers_and_no_save_means_no_release() {
        let _state = crate::mem::test_state::SAVE.lock();
        use crate::gpu::replay::{queue_of, wait_reached};
        assert_eq!((queue_of("gpu-gfx"), queue_of("gpu-acb0x28"), queue_of("gpu-acb0x40")), (Some(crate::gpu::GFX), Some(0x28), Some(0x40)));
        assert_eq!((queue_of("gpu-acb0x"), queue_of("gpu-acbz"), queue_of("other")), (None, None, None));
        // No frame is being recorded: a command processor reaching a wait is not counted.
        assert_eq!(wait_reached("gpu-gfx", 1, 0x1000), None);
    }

    #[test]
    fn only_a_read_made_after_the_wait_is_a_read_after_it() {
        let m = mem();
        let (mut input, index) = frame_of(&m, &[true], 0x0A0A);
        let page = index & !4095;
        let label = BASE + 0x20_0000;
        let wait = pkt(op::WAIT_REG_MEM, &[(1 << 4) | 3, lo(label), hi(label), 1, 0xFFFF_FFFF, 10]);
        let draw = cat(&[
            pkt(op::INDEX_BASE, &[lo(index), hi(index)]),
            pkt(op::INDEX_BUFFER_SIZE, &[100]),
            pkt(op::INDEX_TYPE, &[0]),
            pkt(op::DRAW_INDEX_2, &[100, lo(index), hi(index), 50, 0]),
        ]);
        // One submission whose page the CPU writes again after it was queued.
        input.cpu = Some(Arc::new(CpuTakes { dirty: vec![(0, page, page_with(0x0A0A)), (1, page, page_with(0x2222))], ..Default::default() }));
        let named = |a: &Analysis| a.holes.iter().any(|h| h.0 == "read_after_cpu_wait");
        // The wait first, then the read: after it.
        let after = cat(&[wait.clone(), draw.clone()]);
        m.put_words(BASE, &after);
        input.subs[0].1 = vec![(BASE, after.len() as u32)];
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(named(&a), "{:?}", a.holes);
        // The read first, then the wait: the read happened before the release.
        let before = cat(&[draw, wait]);
        m.put_words(BASE, &before);
        input.subs[0].1 = vec![(BASE, before.len() as u32)];
        let b = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(!named(&b), "{:?}", b.holes);
    }

    #[test]
    fn the_cpu_written_page_list_is_what_the_takes_reported() {
        let two = || vec![0u8; 2 * PAGE as usize].into_boxed_slice();
        // Interval 0: a run of two pages; interval 2: one of them again and a page elsewhere (kept versions); a lost page;
        // the tail; the take after the frame was written (a page already listed and a new one).
        let takes = CpuTakes {
            dirty: vec![(0, BASE + 0x1000, two()), (2, BASE + 0x2000, page_with(1)), (2, BASE + 0x9_0000, page_with(2))],
            lost: vec![(1, BASE + 0x7000)],
            tail: vec![BASE + 0x3000, BASE + 0x2000],
            failed: vec![5],
            ..Default::default()
        };
        let post = [BASE + 0x9_0000, BASE + 0x20_0000];
        let want = vec![BASE + 0x1000, BASE + 0x2000, BASE + 0x3000, BASE + 0x7000, BASE + 0x9_0000, BASE + 0x20_0000];
        assert_eq!(cpu_written_pages(&takes, &post), want, "sorted, distinct, exactly the reported pages");
        // Nothing reported: an empty list (a save with no CPU writes), not a missing one.
        assert!(cpu_written_pages(&CpuTakes::default(), &[]).is_empty());
        // Written and read back through the file, with the failed takes named in the meta line.
        let dir = scratch("cpuw-list");
        std::fs::create_dir_all(&dir).unwrap();
        savefmt::write_cpuw_pages(&dir, 0, &want).unwrap();
        assert_eq!(savefmt::read_cpuw_pages(&dir, 0).unwrap(), want);
        let m = mem();
        let a = analyse(&frame(&m).0, m.clone(), no_gpu_image(), no_display());
        let mut fm = frame_meta(&a, 1, &[]);
        assert_eq!(fm.cpuw, None, "frame_meta alone adds no page list");
        fm.cpuw = Some((want.len() as u64, takes.failed.len() as u32));
        let text = savefmt::Meta { screen: "t".into(), exe: "e".into(), frames: vec![fm] }.render();
        assert!(text.contains("frame.0.cpuw=cpuw-0.pages pages=6 failed_takes=1
"), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn versions_past_the_cap_and_failed_takes_are_named() {
        let m = mem();
        let (mut input, index) = frame_of(&m, &[true], 0x44);
        let page = index & !4095;
        input.cpu = Some(Arc::new(CpuTakes { lost: vec![(0, page)], failed: vec![3], ..Default::default() }));
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert_eq!(cpu_holes(&a), vec![("cpu_version_not_kept".to_string(), page), ("cpu_take_failed".to_string(), 3)], "{:?}", a.holes);
        assert_eq!(saved_word(&a, &m, "lost", index), 0x44, "the live bytes");
    }

    #[test]
    fn pages_written_after_the_frame_are_named_only_where_the_save_took_live_bytes() {
        let m = mem();
        let (mut input, index) = frame_of(&m, &[true, false], 0x2222);
        let page = index & !4095;
        input.cpu = Some(Arc::new(CpuTakes { dirty: vec![(0, page, page_with(0x0A0A))], ..Default::default() }));
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        let unread = BASE + 0x10_0000;
        // The version page: saved apart from live. The command page: read, live. A page nothing read: not named.
        let named = post_holes(&a, &[BASE, page, unread]);
        assert_eq!(named, vec![("cpu_write_after_frame".to_string(), BASE)]);
        // Command words the CP fetched are not live bytes either.
        let mut with_fetch = input.clone_for_test();
        with_fetch.fetched = vec![(BASE, vec![0; 0x400])];
        let b = analyse(&with_fetch, m.clone(), no_gpu_image(), no_display());
        assert!(post_holes(&b, &[BASE]).is_empty());
    }

    #[test]
    fn a_page_changed_with_no_take_reporting_it_is_named_cpu_write_unseen() {
        // The hold's copy has the index page as 0x1111; the live word is 0x2222 at the frame's end and no take saw a write.
        let m = mem();
        let (mut input, index) = frame_of(&m, &[true, false], 0x2222);
        let page = index & !4095;
        input.cpu = Some(Arc::new(CpuTakes::default()));
        input.start_copy = Some(copy_with(index, 0x1111));
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        let cands = unseen_candidates(&a, &*m);
        assert_eq!(cands, vec![page]);
        assert_eq!(unseen_holes(&cands, &[]), vec![("cpu_write_unseen".to_string(), page)]);
        // A write between the tail take and the read shows in the take after them: explained, not named.
        assert!(unseen_holes(&cands, &[page]).is_empty());
        // A page whose last kept version is not the live bytes is named the same way.
        input.start_copy = None;
        input.cpu = Some(Arc::new(CpuTakes { dirty: vec![(0, page, page_with(0x0A0A))], ..Default::default() }));
        let b = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert_eq!(unseen_candidates(&b, &*m), vec![page]);
    }

    #[test]
    fn a_page_every_write_to_which_was_seen_names_nothing_new() {
        let m = mem();
        let (mut input, index) = frame_of(&m, &[true, false], 0x2222);
        let page = index & !4095;
        // The copy equals the live bytes: nothing changed.
        input.cpu = Some(Arc::new(CpuTakes::default()));
        input.start_copy = Some(copy_with(index, 0x2222));
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(unseen_candidates(&a, &*m).is_empty());
        // Changed, and a take kept the new bytes as the last version.
        input.start_copy = Some(copy_with(index, 0x1111));
        input.cpu = Some(Arc::new(CpuTakes { dirty: vec![(0, page, page_with(0x1111)), (1, page, page_with(0x2222))], ..Default::default() }));
        let b = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(unseen_candidates(&b, &*m).is_empty(), "{:?}", b.holes);
        // Changed, and reported in the tail or lost past the cap: reported, their bytes are not kept.
        input.cpu = Some(Arc::new(CpuTakes { tail: vec![page], ..Default::default() }));
        let c = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(unseen_candidates(&c, &*m).is_empty());
        input.cpu = Some(Arc::new(CpuTakes { lost: vec![(0, page)], ..Default::default() }));
        let d = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(unseen_candidates(&d, &*m).is_empty());
        // Changed under the frame's own effects (a declared GPU write over it): the live bytes legitimately differ.
        input.cpu = Some(Arc::new(CpuTakes::default()));
        input.gpu_writes = vec![(index, 4)];
        let e = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(unseen_candidates(&e, &*m).is_empty());
        // No takes recorded (no save armed: tests only): nothing is checked.
        input.gpu_writes.clear();
        input.cpu = None;
        let f = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(unseen_candidates(&f, &*m).is_empty());
        // A page outside the copy that no take reported has no frame-start content: not checked.
        input.cpu = Some(Arc::new(CpuTakes::default()));
        input.start_copy = Some(Arc::new(StartCopy::default()));
        let g = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(unseen_candidates(&g, &*m).is_empty());
    }

    #[test]
    fn a_carried_over_register_reaches_the_dry_walk_and_the_replay() {
        use super::super::file_host::Save;
        use crate::hle::libs::agc_cmd::REG_VGT_INDEX_TYPE;
        let m = mem();
        // The frame only has DRAW_INDEX_OFFSET_2: the index base and type were set by an earlier frame.
        let idx = BASE + 0x30_FF00;
        let words = cat(&[pkt(op::DRAW_INDEX_OFFSET_2, &[100, 16, 60, 0])]);
        m.put_words(BASE, &words);
        let mut uc = vec![0u32; super::super::regs::UC_DWORDS];
        uc[REG_VGT_INDEX_TYPE as usize] = 1; // 32-bit indices
        let seed = RegSeed { ctx: vec![0; super::super::regs::CTX_DWORDS], sh: vec![0; super::super::regs::SH_DWORDS], uc, index_base: idx, num_instances: 1, ..Default::default() };
        let subs = vec![(crate::gpu::GFX, vec![(BASE, words.len() as u32)])];
        let input = FrameInput { subs: subs.clone(), regs: vec![(crate::gpu::GFX, seed.clone())], ..Default::default() };
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        let at: Vec<u64> = a.blocks.iter().map(|b| b.0).collect();
        // 60 indices of 4 bytes from index 16 reach into the next block; at 2 bytes they would not.
        assert!(at.contains(&(idx / BLOCK * BLOCK)) && at.contains(&(idx / BLOCK * BLOCK + BLOCK)), "{at:x?}");
        assert!(a.holes.is_empty(), "{:?}", a.holes);
        assert_eq!(a.start_regs.len(), 1);
        // The walk ended with the register state it started with (the frame sets none).
        assert!(walk_differs(&a.end_regs, &[(crate::gpu::GFX, seed.clone())]).is_empty());
        let mut changed = seed.clone();
        changed.sh[0x10] = 1;
        assert_eq!(walk_differs(&a.end_regs, &[(crate::gpu::GFX, changed)]), vec![("regs_walk_differs".to_string(), super::super::regs::SH_BASE as u64 + 0x40)]);
        // The same frame with no registers (an empty file host start): the base is 0, the first index is not in mapped
        // memory, and that is a named read, not a silent skip.
        let bare = analyse(&FrameInput { subs, ..Default::default() }, m.clone(), no_gpu_image(), no_display());
        assert!(bare.holes.contains(&("index_unmapped".to_string(), 0x20)), "{:?}", bare.holes);

        // The save writes the registers; the replay on the file host reports no hole.
        let dir = scratch("regs-roundtrip");
        std::fs::create_dir_all(&dir).unwrap();
        let mut store = BlockStore::create(&dir).unwrap();
        write_frame(&dir, 0, &mut store, &a, &*m).unwrap();
        savefmt::Meta { screen: "regs".into(), exe: "x.exe".into(), frames: vec![frame_meta(&a, 5, &[("target_contents".to_string(), 0x4_1000_0000)])] }.write(&dir).unwrap();
        let save = Arc::new(Save::open(&dir).unwrap());
        assert_eq!(save.regs(0).unwrap(), Some(vec![(crate::gpu::GFX, seed)]));
        let host = Arc::new(super::super::file_host::FileHost::new(save.clone(), 0).unwrap());
        let run = super::super::replay_cli::run_frame(&host, 0, 1).unwrap();
        assert_eq!(run.holes, 0, "{}", run.text);
        assert!(!run.text.contains("regs_not_saved"), "{}", run.text);
        // The same save as NFSAVE1: no registers, and the replay says so once.
        let meta = std::fs::read_to_string(dir.join("meta.txt")).unwrap().replace("format=NFSAVE4", "format=NFSAVE1");
        std::fs::write(dir.join("meta.txt"), meta).unwrap();
        std::fs::remove_file(dir.join("regs-0.bin")).unwrap();
        let v1 = Arc::new(Save::open(&dir).unwrap());
        assert_eq!(v1.regs(0).unwrap(), None);
        let host = Arc::new(super::super::file_host::FileHost::new(v1, 0).unwrap());
        let run = super::super::replay_cli::run_frame(&host, 0, 1).unwrap();
        assert_eq!(run.holes, 1, "{}", run.text);
        assert_eq!(run.text.matches("regs_not_saved").count(), 1, "{}", run.text);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_copy_respects_its_cap_and_leaves_out_unmapped_blocks() {
        let m = mem();
        let cand: BTreeMap<u64, u32> = [(BASE, BLOCK as u32), (BASE + BLOCK, BLOCK as u32), (BASE + 0x100_0000, BLOCK as u32)].into_iter().collect();
        let c = copy_blocks(&cand, &*m, BLOCK, &|a, _| a == BASE);
        assert_eq!(c.blocks.keys().copied().collect::<Vec<_>>(), vec![BASE], "one block fits the cap");
        assert!(c.home_stale.contains(&BASE));
        let c = copy_blocks(&cand, &*m, u64::MAX, &|_, _| false);
        assert_eq!(c.blocks.len(), 2, "the unmapped block is left out");
    }

    #[test]
    fn a_missing_extent_is_a_named_hole() {
        let m = mem();
        let touch = Arc::new(Mutex::new(Touch::default()));
        let c = Collector::new(touch.clone(), m.clone(), no_gpu_image());
        let mut t = touch.lock();
        // A T# whose format the sizing does not know: no size, so a hole with the base, and nothing added.
        let mut w = [0u32; 8];
        w[0] = ((BASE + 0x1000) >> 8) as u32;
        w[1] = (0x1FF << 20) | ((((BASE + 0x1000) >> 40) as u32) & 0xFF);
        let tex = Tsharp::decode(&w);
        assert!(crate::gpu::images::guest_size(&tex).is_none(), "test setup: the size must be unknown");
        c.resolved(&mut t, &Resolved::Image(tex));
        assert_eq!(t.holes, vec![("texture_size_unknown".to_string(), tex.base)]);
        assert!(t.ranges.is_empty());
        // A mapping cannot supply the size of an unknown view.
        c.resolved(&mut t, &Resolved::Global(0x9_0000_0000, None));
        c.resolved(&mut t, &Resolved::Global(BASE + 0x2000, None));
        assert!(t.holes.contains(&(super::super::draw::refusal::BUFFER_UNBOUNDED_GLOBAL.to_string(), 0x9_0000_0000)));
        assert!(t.holes.contains(&(super::super::draw::refusal::BUFFER_UNBOUNDED_GLOBAL.to_string(), BASE + 0x2000)));
        assert!(t.ranges.is_empty());
        // A sized range running off its mapping keeps the mapped part and names the rest.
        c.resolved(&mut t, &Resolved::Global(BASE + 0x4F_0000, Some(0x20_0000)));
        assert!(t.holes.contains(&("buffer_unmapped".to_string(), BASE + 0x50_0000)));
        // A GPU-written image is a hole whatever its size.
        let g = Collector::new(touch.clone(), m.clone(), Arc::new(|b| b == BASE + 0x5000));
        let mut w2 = w;
        w2[0] = ((BASE + 0x5000) >> 8) as u32;
        g.resolved(&mut t, &Resolved::Image(Tsharp::decode(&w2)));
        assert!(t.holes.contains(&("gpu_image_contents".to_string(), BASE + 0x5000)));
        // The collector keeps that T# for the save tool's read back, once however often the frame binds it; a texture the
        // GPU did not write is not kept.
        let gtex = Tsharp::decode(&w2);
        g.resolved(&mut t, &Resolved::Image(gtex));
        g.resolved(&mut t, &Resolved::ImageTable(vec![Some(gtex), None]));
        g.resolved(&mut t, &Resolved::Image(Tsharp::decode(&w)));
        assert_eq!(t.gpu_tex, vec![gtex]);
        let mut w3 = w2;
        w3[2] ^= 1 << 14;
        g.resolved(&mut t, &Resolved::Image(Tsharp::decode(&w3)));
        assert_eq!(t.gpu_tex.len(), 2, "another view of the same base is another T#");
    }

    /// A multisampled image is named, not saved (`gpu_image_msaa_not_saved`): a T# of type 14 or 15, CB_COLORn_ATTRIB.NUM_SAMPLES
    /// above 0 and DB_Z_INFO.NUM_SAMPLES above 0, each a hole of its own at the surface's base with no `gpu_image_contents`,
    /// `target_contents` or `target_depth` beside it (those would claim a record). A one-sample surface is named as before.
    #[test]
    fn a_multisampled_gpu_image_is_named_and_never_claimed() {
        let m = mem();
        let touch = Arc::new(Mutex::new(Touch::default()));
        let wrote: Arc<dyn Fn(u64) -> bool + Send + Sync> = Arc::new(|_| true);
        let g = Collector::new(touch.clone(), m.clone(), wrote.clone());
        let mut w = [0u32; 8];
        w[0] = ((BASE + 0x5000) >> 8) as u32;
        w[1] = (56 << 20) | (((BASE + 0x5000) >> 40) as u32 & 0xFF) | (3 << 30);
        w[2] = 15 | (15 << 14);
        w[3] = (9 << 20) | (14 << 28);
        for ty in [14u32, 15] {
            w[3] = (w[3] & 0x0FFF_FFFF) | (ty << 28);
            g.resolved(&mut touch.lock(), &Resolved::Image(Tsharp::decode(&w)));
        }
        {
            let t = touch.lock();
            assert_eq!(t.holes, vec![("gpu_image_msaa_not_saved".to_string(), BASE + 0x5000)], "{:?}", t.holes);
            assert!(t.gpu_tex.is_empty(), "no T# is kept for a read back");
        }
        // Targets: colour slot 0 with 2 samples (ATTRIB bits 14:12 = 1), slot 1 with one; depth with 4 samples (Z_INFO bits 3:2 = 2).
        let mut ctx = vec![0u32; 0x4000];
        let at = |a: u32| ((a - 0x28000) / 4) as usize;
        ctx[at(0x28238)] = 0xFF;
        for (slot, base, samples) in [(0u32, BASE + 0x10_0000, 1u32), (1, BASE + 0x20_0000, 0)] {
            ctx[at(0x28C70 + 0x3C * slot)] = 1 << 2;
            ctx[at(0x28C60 + 0x3C * slot)] = (base >> 8) as u32;
            ctx[at(0x28C74 + 0x3C * slot)] = samples << 12;
        }
        ctx[at(0x28040)] = 3 | (2 << 2);
        ctx[at(0x28048)] = ((BASE + 0x30_0000) >> 8) as u32;
        let regs = Regs { ctx, sh: Vec::new(), uc: Vec::new(), wstat: Vec::new(), ..Regs::fresh() };
        let touch2 = Arc::new(Mutex::new(Touch::default()));
        Collector::new(touch2.clone(), m, wrote).targets(&mut touch2.lock(), &regs);
        let holes = touch2.lock().holes.clone();
        assert!(holes.contains(&("gpu_image_msaa_not_saved".to_string(), BASE + 0x10_0000)), "{holes:?}");
        assert!(holes.contains(&("gpu_image_msaa_not_saved".to_string(), BASE + 0x30_0000)), "{holes:?}");
        assert!(holes.contains(&("target_contents".to_string(), BASE + 0x20_0000)), "the one-sample slot is named as before: {holes:?}");
        assert!(!holes.iter().any(|h| (h.0 == "target_contents" && h.1 == BASE + 0x10_0000) || (h.0 == "target_depth" && h.1 == BASE + 0x30_0000)), "{holes:?}");
    }

    /// A T# for a block-compressed (BC1) texture of `size` texels, sw 9, `levels` levels, view levels `base_level..=last`.
    fn bc1(base: u64, size: u32, levels: u32, base_level: u32, last: u32, ty: u32, depth: u32) -> Tsharp {
        let mut w = [0u32; 8];
        w[0] = (base >> 8) as u32;
        w[1] = (169 << 20) | (((base >> 40) as u32) & 0xFF) | (((size - 1) & 3) << 30);
        w[2] = ((size - 1) >> 2) | ((size - 1) << 14);
        w[3] = (base_level << 12) | (last << 16) | (9 << 20) | (ty << 28);
        w[4] = depth - 1;
        w[5] = (levels - 1) << 4;
        Tsharp::decode(&w)
    }

    fn texture_run(mem: &Arc<FakeMem>, tex: Tsharp) -> Touch {
        let touch = Arc::new(Mutex::new(Touch::default()));
        let c = Collector::new(touch.clone(), mem.clone(), no_gpu_image());
        c.resolved(&mut touch.lock(), &Resolved::Image(tex));
        std::mem::take(&mut *touch.lock())
    }

    #[test]
    fn a_texture_is_saved_by_its_view_interval() {
        // BC1 2048x2048, 12 levels, sw 9: the tail block and levels 3.. are 0..0x10000, L2 to 0x30000, L1 to 0xB0000, L0 from
        // 0xB0000. The memory ends where L0 starts.
        let start = BASE + 0x50_0000 - 0xB_0000;
        let m = mem();
        let tex = |b: u32, l: u32| bc1(start, 2048, 12, b, l, 9, 1);
        let (slice, layers, lo, hi) = crate::gpu::images::guest_view_extent(&tex(0, 11)).unwrap();
        assert_eq!((layers, lo, hi), (1, 0, slice), "the whole chain: lo 0, hi the slice");
        assert_eq!(crate::gpu::images::guest_size(&tex(0, 11)), Some(slice));
        assert_eq!(crate::gpu::images::guest_view_extent(&tex(1, 11)), Some((slice, 1, 0, 0xB_0000)));
        // BASE_LEVEL 1, mapped to the L0 start: no hole, the range is exactly [base, base + 0xB0000).
        let t = texture_run(&m, tex(1, 11));
        assert!(t.holes.is_empty(), "{:?}", t.holes);
        assert_eq!(t.ranges, vec![(start, start + 0xB_0000, origin::TEXTURE)]);
        // BASE_LEVEL 2: [base, base + 0x30000).
        let t = texture_run(&m, tex(2, 11));
        assert!(t.holes.is_empty(), "{:?}", t.holes);
        assert_eq!(t.ranges, vec![(start, start + 0x3_0000, origin::TEXTURE)]);
        // A view of the middle levels: lo is the offset of LAST_LEVEL (level 2 starts at 0x10000).
        assert_eq!(crate::gpu::images::guest_view_extent(&tex(1, 2)), Some((slice, 1, 0x1_0000, 0xB_0000)));
        // The tail alone: one block.
        assert_eq!(crate::gpu::images::guest_view_extent(&tex(5, 11)), Some((slice, 1, 0, 0x1_0000)));
        // BASE_LEVEL 0: what today names, the first unmapped byte (the L0 start); the mapped prefix is saved.
        let t = texture_run(&m, tex(0, 11));
        assert_eq!(t.holes, vec![("texture_unmapped".to_string(), start + 0xB_0000)]);
        assert_eq!(t.ranges, vec![(start, start + 0xB_0000, origin::TEXTURE)]);
        // A bad level range (LAST_LEVEL below BASE_LEVEL, or past the resource's levels) takes the whole range, as today.
        for bad in [tex(3, 2), tex(0, 12)] {
            assert!(crate::gpu::images::guest_view_extent(&bad).is_none());
            let t = texture_run(&m, bad);
            assert_eq!(t.holes, vec![("texture_unmapped".to_string(), start + 0xB_0000)]);
            assert_eq!(t.ranges, vec![(start, start + 0xB_0000, origin::TEXTURE)]);
        }
    }

    #[test]
    fn a_texture_array_names_one_hole_per_run_of_unmapped_layers() {
        // BC1 2048x2048, 12 levels, a 2D array of 4 layers; layers 0-1 and 3 are mapped, layer 2 is not.
        let t4 = |b: u64, base_level: u32| bc1(b, 2048, 12, base_level, 11, 13, 4);
        let (slice, layers, lo, hi) = crate::gpu::images::guest_view_extent(&t4(BASE, 0)).unwrap();
        assert_eq!((layers, lo, hi), (4, 0, slice));
        let m = FakeMem::new(&[(BASE, BASE + 2 * slice), (BASE + 3 * slice, BASE + 4 * slice)]);
        let t = texture_run(&m, t4(BASE, 0));
        assert_eq!(t.holes, vec![("texture_unmapped".to_string(), BASE + 2 * slice)], "one hole, at the layer 2 start");
        assert_eq!(t.ranges, vec![(BASE, BASE + 2 * slice, origin::TEXTURE), (BASE + 3 * slice, BASE + 4 * slice, origin::TEXTURE)], "layers 0, 1 and 3 are saved");
        // Two unmapped layers in a row are one run: one hole.
        let m = FakeMem::new(&[(BASE, BASE + slice)]);
        let t = texture_run(&m, t4(BASE, 0));
        assert_eq!(t.holes, vec![("texture_unmapped".to_string(), BASE + slice)]);
        assert_eq!(t.ranges, vec![(BASE, BASE + slice, origin::TEXTURE)]);
        // A view that starts below level 0 reaches only the lower part of each layer: the gaps between the layers' views
        // are not holes, and each layer's interval is its own range.
        let (_, _, lo1, hi1) = crate::gpu::images::guest_view_extent(&t4(BASE, 1)).unwrap();
        assert!(hi1 < slice, "{slice:x} {lo1:x} {hi1:x}");
        let m = FakeMem::new(&[(BASE, BASE + 3 * slice + hi1)]);
        let t = texture_run(&m, t4(BASE, 1));
        assert!(t.holes.is_empty(), "{:?}", t.holes);
        assert_eq!(t.ranges.len(), 4);
        assert_eq!(t.ranges[3], (BASE + 3 * slice + lo1, BASE + 3 * slice + hi1, origin::TEXTURE));
    }

    /// A surface the device held as guest memory at the frame's start (no GPU work wrote it) is read as memory: its bytes are
    /// saved, and no hole names its contents, whether a target binds it or a shader samples it. A surface the device wrote stays
    /// the named hole.
    #[test]
    fn a_surface_the_device_held_as_guest_memory_is_saved_as_memory() {
        let m = mem();
        let touch = Arc::new(Mutex::new(Touch::default()));
        let gpu_wrote_it: Arc<dyn Fn(u64) -> bool + Send + Sync> = Arc::new(|_| true);
        let c = Collector::new(touch.clone(), m.clone(), gpu_wrote_it.clone()).backed_by(Arc::new(vec![(BASE + 0x1000, 0x2000)]));
        // A target at the backed base: its guest bytes are a saved range, no hole.
        assert!(c.surface(&mut touch.lock(), "target_contents", BASE + 0x1000));
        {
            let t = touch.lock();
            assert!(t.holes.is_empty(), "{:?}", t.holes);
            assert_eq!(t.ranges, vec![(BASE + 0x1000, BASE + 0x3000, origin::TEXTURE)]);
        }
        // A target the device wrote (no backed entry): the named hole.
        assert!(!c.surface(&mut touch.lock(), "target_depth", BASE + 0x8000));
        assert_eq!(touch.lock().holes, vec![("target_depth".to_string(), BASE + 0x8000)]);
        // A sampled texture at the backed base: read as memory (the walk of its levels), no `gpu_image_contents`.
        let t = bc1(BASE + 0x1000, 64, 1, 0, 0, 9, 1);
        let c = Collector::new(touch.clone(), m.clone(), gpu_wrote_it.clone()).backed_by(Arc::new(vec![(BASE + 0x1000, 0x2000)]));
        let before = touch.lock().holes.len();
        c.resolved(&mut touch.lock(), &Resolved::Image(t));
        assert!(touch.lock().holes[before..].iter().all(|h| h.0 != "gpu_image_contents"), "{:?}", touch.lock().holes);
        assert!(touch.lock().ranges.len() > 1);
        // The same texture with no backed entry is the GPU contents hole.
        let plain = Collector::new(touch.clone(), m.clone(), gpu_wrote_it.clone());
        plain.resolved(&mut touch.lock(), &Resolved::Image(bc1(BASE + 0x1000, 64, 1, 0, 0, 9, 1)));
        assert!(touch.lock().holes.iter().any(|h| h.0 == "gpu_image_contents"));
        // The hold knew the bases the device held GPU contents at: a texture at another base was guest memory then (no image was
        // cached there), whatever the frame did to it; a base in the list is GPU contents.
        let n = touch.lock().holes.len();
        let guest = Collector::new(touch.clone(), m.clone(), gpu_wrote_it.clone()).wrote_by(Some(Arc::new(vec![BASE + 0x9000])));
        guest.resolved(&mut touch.lock(), &Resolved::Image(bc1(BASE + 0x1000, 64, 1, 0, 0, 9, 1)));
        assert!(touch.lock().holes[n..].iter().all(|h| h.0 != "gpu_image_contents"), "{:?}", touch.lock().holes);
        let fresh = Arc::new(Mutex::new(Touch::default()));
        let held = Collector::new(fresh.clone(), m.clone(), gpu_wrote_it).wrote_by(Some(Arc::new(vec![BASE + 0x1000])));
        held.resolved(&mut fresh.lock(), &Resolved::Image(bc1(BASE + 0x1000, 64, 1, 0, 0, 9, 1)));
        assert!(fresh.lock().holes.iter().any(|h| h.0 == "gpu_image_contents"), "{:?}", fresh.lock().holes);
    }

    #[test]
    fn a_3d_texture_has_no_view_extent() {
        // 3D keeps the whole-range path (`guest_size`): the view's levels are not slices of one chain.
        assert!(crate::gpu::images::guest_view_extent(&bc1(BASE + 0x4F_0000, 64, 1, 0, 0, 10, 64)).is_none());
    }

    #[test]
    fn a_gpu_write_outside_the_copy_is_undone_by_the_bytes_kept_at_its_first_note() {
        let (m, mut input, snap, _index, args) = cpu_write_setup();
        let block = args / BLOCK * BLOCK;
        // The copy lacks the block of the indirect arguments: the block is the live bytes, and the GPU wrote over it.
        let mut part = StartCopy::default();
        for (a, v) in &snap.blocks {
            if *a != block {
                part.blocks.insert(*a, v.clone());
            }
        }
        input.start_copy = Some(Arc::new(part));
        let start = {
            let mut w = [0u8; 4];
            m.read(args, &mut w);
            w
        };
        let start_word = u32::from_le_bytes(start);
        m.put_words(args, &[0xDEAD_BEEF]);
        input.gpu_writes = vec![(args, 4)];
        let named = |a: &Analysis| a.holes.iter().any(|h| h.0 == "gpu_write_not_undone" && h.1 == block);
        // Nothing kept: named, and the block holds what the GPU left.
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(named(&a), "{:?}", a.holes);
        // The bytes at the first note kept: no hole, and the block holds the frame's start word.
        input.gpu_before = vec![(args, start.to_vec())];
        let b = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(!named(&b), "{:?}", b.holes);
        assert_eq!(saved_word(&b, &m, "gb1", args), start_word, "the exact frame-start word");
        // A range with a byte not kept stays named (the kept bytes cover only the first word).
        input.gpu_writes = vec![(args, 8)];
        let c = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(named(&c), "{:?}", c.holes);
        // A page the CPU wrote in the frame is the CPU layer's: the kept bytes are not laid over it, the block stays named.
        input.gpu_writes = vec![(args, 4)];
        input.cpu = Some(Arc::new(CpuTakes { dirty: vec![(0, args & !4095, page_with(0x1111))], ..Default::default() }));
        let d = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(named(&d), "{:?}", d.holes);
        input.cpu = None;
        // The GPU's write came first and a CP write over the same word kept the bytes as the GPU left them: the bytes kept
        // at the GPU's note stand over the CP list.
        input.before = vec![(args, 0xDEAD_BEEFu32.to_le_bytes().to_vec())];
        let e = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(!named(&e), "{:?}", e.holes);
        assert_eq!(saved_word(&e, &m, "gb2", args), start_word);
        // A CP write came first (its list holds the start) and the GPU wrote over it later: nothing was kept at the GPU's
        // note, and the range the CP list is the start of is known.
        input.gpu_before.clear();
        input.before = vec![(args, start.to_vec())];
        let f = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(named(&f), "{:?}", f.holes);
        input.cp_known = vec![(args, args + 4)];
        let g = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(!named(&g), "{:?}", g.holes);
        assert_eq!(saved_word(&g, &m, "gb3", args), start_word);
    }

    #[test]
    fn the_first_note_over_a_range_decides_what_the_frame_keeps() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::the_first_note_over_a_range_decides_what_the_frame_keeps")) {
            return;
        }
        use crate::gpu::replay::{Before, gpu_before_begin, gpu_before_take, note_gpu_before, set_gpu_noting};
        let _state = crate::mem::SAVE_STATE_TEST.lock();
        let mut copy = StartCopy::default();
        copy.blocks.insert(0x4_0000_0000, vec![0u8; BLOCK as usize]);
        gpu_before_begin(Some(Arc::new(copy)));
        set_gpu_noting(true);
        // Not noting: nothing is looked at.
        set_gpu_noting(false);
        note_gpu_before(0x5_0000_0000, 16, Before::Cp);
        set_gpu_noting(true);
        // A CP write the list keeps, first: the start is the list's, then a later GPU write over it adds nothing.
        note_gpu_before(0x5_0000_0000, 16, Before::Cp);
        note_gpu_before(0x5_0000_0008, 16, Before::Capture);
        // A write-back first, then a CP write over it: the CP list read what the GPU left, so it is not known.
        note_gpu_before(0x5_0001_0000, 16, Before::Mark);
        note_gpu_before(0x5_0001_0000, 32, Before::Cp);
        // A write-back or a store of fe2 marks its range: a CP write over it later is not the start's list.
        crate::gpu::replay::note_gpu_write_range(0x5_0002_0000, 16);
        note_gpu_before(0x5_0002_0000, 16, Before::Cp);
        // Inside the copy a capture keeps nothing; outside it and not mapped (not a guest address) keeps nothing either.
        note_gpu_before(0x4_0000_1000, 64, Before::Capture);
        note_gpu_before(0x6_0000_0000, 64, Before::Capture);
        set_gpu_noting(false);
        let (kept, cp) = gpu_before_take();
        assert!(kept.is_empty(), "{:?}", kept.iter().map(|k| (k.0, k.1.len())).collect::<Vec<_>>());
        // (The CP write's whole range, the unseen tail of the second CP range, nothing of the marked part.)
        assert_eq!(cp, vec![(0x5_0000_0000, 0x5_0000_0010), (0x5_0001_0010, 0x5_0001_0020)], "{cp:x?}");
        // The next frame starts empty.
        let (kept, cp) = gpu_before_take();
        assert!(kept.is_empty() && cp.is_empty());
    }

    /// The save's capture must never touch a page the host holds (no-access while the GPU's newer words are elsewhere): the
    /// host suspends a thread that reads one until front end 4's release thread serves it, and that thread held the
    /// capture's lock while the release thread's own note of the pages it released waited for it (both 449eee9a save boots
    /// ended with one held-page request never answered). Pages: 0 plain, 1 held (and truly no-access: a plain read of it
    /// would abort this test), 2 plain, 3 no-access that no one marked held (a hold that raced the check: a read that cannot
    /// fault fails and keeps what came before it).
    #[test]
    fn a_capture_never_reads_a_held_page() {
        use crate::gpu::replay::{read_unheld_for_test, set_held_for_test};
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect};
        let _state = crate::mem::SAVE_STATE_TEST.lock();
        let (base, size) = (0x6400_0000_0000u64, 5 * PAGE);
        let p = unsafe { VirtualAlloc(base as _, size as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!p.is_null(), "private test memory: {}", std::io::Error::last_os_error());
        for page in 0..5u64 {
            unsafe { std::ptr::write_bytes((base + page * PAGE) as *mut u8, 0x10 + page as u8, PAGE as usize) };
        }
        let mut old = 0;
        for page in [1u64, 3] {
            assert_ne!(unsafe { VirtualProtect((base + page * PAGE) as _, PAGE as usize, PAGE_NOACCESS, &mut old) }, 0);
        }
        set_held_for_test(&[base + PAGE]);
        // From the middle of page 0 to the middle of page 4.
        let got = read_unheld_for_test(base + 0x800, size - 0x1000);
        // Without a hold of page 3's, the read goes on past it to page 4 (its own run).
        let held_only = got.iter().map(|g| (g.0 - base, g.1.len(), g.1[0], *g.1.last().unwrap())).collect::<Vec<_>>();
        set_held_for_test(&[]);
        // Nothing marked held: pages 1 and 3 are unreadable and fail without a fault, what came before them is kept.
        let none = read_unheld_for_test(base, size).iter().map(|g| (g.0 - base, g.1.len(), g.1[0])).collect::<Vec<_>>();
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) };
        let page = PAGE as usize;
        assert_eq!(held_only, vec![(0x800, page - 0x800, 0x10, 0x10), (2 * PAGE, page, 0x12, 0x12), (4 * PAGE, page - 0x800, 0x14, 0x14)], "the held page and the one that failed keep nothing");
        assert_eq!(none, vec![(0, page, 0x10), (2 * PAGE, page, 0x12), (4 * PAGE, page, 0x14)]);
    }

    /// The hold copy's read of memory no command named (`GuestMem::read_unheld`): all of it or none, never a fault. Page 1 is
    /// held (and truly no-access), page 3 is no-access with no hold marked (a race with the check).
    #[test]
    fn a_hold_copy_read_is_all_of_a_range_or_none() {
        use crate::gpu::replay::set_held_for_test;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect};
        let _state = crate::mem::SAVE_STATE_TEST.lock();
        let (base, size) = (0x6500_0000_0000u64, 5 * PAGE);
        assert!(!unsafe { VirtualAlloc(base as _, size as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.is_null());
        for page in 0..5u64 {
            unsafe { std::ptr::write_bytes((base + page * PAGE) as *mut u8, 0x20 + page as u8, PAGE as usize) };
        }
        let mut old = 0;
        for page in [1u64, 3] {
            assert_ne!(unsafe { VirtualProtect((base + page * PAGE) as _, PAGE as usize, PAGE_NOACCESS, &mut old) }, 0);
        }
        set_held_for_test(&[base + PAGE]);
        let read = |from: u64, n: u64| {
            let mut out = vec![0u8; n as usize];
            LiveMem.read_unheld(base + from, &mut out).then_some((out[0], *out.last().unwrap()))
        };
        let results = (read(0, PAGE), read(0, 2 * PAGE), read(2 * PAGE, 2 * PAGE), read(4 * PAGE - 0x10, 0x20), read(2 * PAGE, PAGE), read(4 * PAGE, PAGE));
        set_held_for_test(&[]);
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) };
        assert_eq!(results.0, Some((0x20, 0x20)));
        assert_eq!(results.1, None, "a held page in the range: none of it");
        assert_eq!(results.2, None, "a page that cannot be read (no hold marked): none of it, and no fault");
        assert_eq!(results.3, None, "the range's first page is the unreadable one");
        assert_eq!(results.4, Some((0x22, 0x22)));
        assert_eq!(results.5, Some((0x24, 0x24)));
    }

    #[test]
    fn large_cp_writes_over_touched_blocks_are_named() {
        let m = mem();
        let (mut input, ..) = frame(&m);
        // A CP write too large to undo that lands in the index block.
        let index = BASE + 0x30_0000;
        input.unrestored.push((index, 1 << 20));
        // One that lands in a block nothing reads is no hole.
        input.unrestored.push((BASE + 0x4F_0000, 4096));
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(a.holes.iter().any(|h| h.0 == "cp_write_not_undone" && h.1 == index), "{:?}", a.holes);
        assert!(!a.holes.iter().any(|h| h.1 == BASE + 0x4F_0000), "{:?}", a.holes);
    }

    #[test]
    fn selector_off_old_path_unchanged_when_no_save_is_armed() {
        // Nothing records unless a save is armed: the old core's hooks are single flag tests.
        let _state = crate::mem::SAVE_STATE_TEST.lock();
        assert!(!crate::gpu::replay::fetch_recording());
        crate::gpu::replay::note_fetch(0x1000, &[1, 2, 3]);
        assert_eq!(crate::gpu::replay::fetched_len(), 0);
        crate::gpu::replay::note_cp_write(0x1000, 4);
        assert!(crate::hle::libs::videoout::SHOT_PATH.lock().is_none());
        // The tool's other hooks keep nothing either: the GPU's declared writes, a queue's register state (and
        // `Ctl::Seed` is queued only by a save's own hold, never otherwise).
        let mut w = crate::gpu::ranges::Ranges::default();
        w.insert(0x4_0000_0000, 0x1000);
        crate::gpu::replay::note_gpu_write(&w);
        crate::gpu::replay::note_gpu_write_range(0x4_0000_0000, 0x1000);
        crate::gpu::replay::note_seed(crate::gpu::GFX, RegSeed::default());
        assert_eq!(crate::gpu::replay::tool_state_len(), (0, 0));
        // Nor do the CPU takes: no page is noted, the other callers owe nothing, and a title submission with no tool armed
        // makes no take.
        crate::gpu::replay::note_submitted(crate::gpu::GFX, 1, &[(0x4_0000_0000, 4)]);
        crate::gpu::replay::hold();
        assert_eq!(crate::gpu::replay::cpu_state_len(), (0, 0, 0));
        assert_eq!(crate::mem::save_state_len(), (0, 0));
        // The cross-check of the takes is made by the armed save's own driver only: an analysis without takes checks nothing.
        let m0 = mem();
        let (input0, ..) = frame(&m0);
        let a0 = analyse(&input0, m0.clone(), no_gpu_image(), no_display());
        assert!(unseen_candidates(&a0, &*m0).is_empty());
        // The reader without a hook behaves as before: a draw is counted, nothing else.
        let m = mem();
        let (input, ..) = frame(&m);
        let host = Arc::new(RecHost::new(m.clone(), Arc::new(StartView::default()), no_display()));
        let mut r = Reader::new("gfx", crate::gpu::GFX, false, host, Arc::new(LabelBook::default()));
        r.sink = Some(Arc::new(NullSink));
        assert!(r.hook.is_none());
        r.run_submission(&input.subs[0].1);
        assert_eq!((r.counts.draws, r.counts.dispatches), (1, 1));
    }

    #[test]
    fn overlay_layers() {
        let mut o = ByteOverlay::default();
        o.write(4094, &[1, 2, 3, 4]);
        let mut out = [9u8; 6];
        assert_eq!(o.apply(4093, &mut out), 4);
        assert_eq!(out, [9, 1, 2, 3, 4, 9]);
        assert_eq!(ByteOverlay::default().apply(0, &mut out), 0);
    }

    /// A shader object's header that crosses into the next 64 KiB block is saved whole (the replay's record of the stage reads
    /// it all); an object with no header after its code, or one that declares an extent beyond the limit, adds nothing of it.
    #[test]
    fn a_shader_objects_header_is_saved_to_its_declared_extent() {
        let mem = FakeMem::new(&[(BASE, BASE + 0x20_0000)]);
        // Code of 0x500 bytes at the end of a block less 0x200: the header is at the next 256 byte boundary, 0x68 of its 0x168
        // bytes lie in the block after.
        let code = BASE + 0x1_0000 - 0x500 - 0x100;
        let h = code + 0x500u64.next_multiple_of(256);
        assert_eq!(h, BASE + 0x1_0000 - 0x100);
        mem.put_words(h, &[super::super::census::MAGIC, 0x18]);
        mem.put_words(h + 0x40, &[0x168, 0x500]);
        let touch = Arc::new(Mutex::new(Touch::default()));
        let c = Collector::new(touch.clone(), mem.clone(), Arc::new(|_| false));
        c.header(&mut touch.lock(), code, 0x500);
        assert_eq!(touch.lock().ranges, vec![(h, h + 0x168, origin::CODE)]);
        assert!(touch.lock().holes.is_empty());
        // No magic at the boundary: nothing is added.
        let other = Arc::new(Mutex::new(Touch::default()));
        let c = Collector::new(other.clone(), mem.clone(), Arc::new(|_| false));
        c.header(&mut other.lock(), code + 0x1000, 0x500);
        assert!(other.lock().ranges.is_empty() && other.lock().holes.is_empty());
        // An extent no header has: the named hole, no range.
        mem.put_words(h + 0x40, &[0x20_0000, 0x500]);
        let big = Arc::new(Mutex::new(Touch::default()));
        let c = Collector::new(big.clone(), mem.clone(), Arc::new(|_| false));
        c.header(&mut big.lock(), code, 0x500);
        assert!(big.lock().ranges.is_empty());
        assert_eq!(big.lock().holes, vec![("header_extent_unproven".to_string(), h)]);
    }
    /// `class_bytes`: a block inside one record, across two records of one class, across two classes, in a gap, partly in a gap, at
    /// a record's edge; and the files `write_maps` writes with the meta values it returns (a known change list, and an unknown one).
    #[test]
    fn class_bytes_follow_the_map_table() {
        use crate::mem::{MapRec, VmaKind, PROT_CPU_EXEC, PROT_CPU_READ, PROT_CPU_WRITE, PROT_GPU_READ, PROT_GPU_WRITE};
        let mk = |start: u64, size: u64, kind: VmaKind, prot: u32, mtype: i32| MapRec { start, size, phys: 0, prot, mtype, kind: kind.code(), flags: 0 };
        let (rw, gpu) = (PROT_CPU_READ | PROT_CPU_WRITE, PROT_GPU_READ | PROT_GPU_WRITE);
        let maps = vec![
            mk(0x10_0000, 0x20_0000, VmaKind::Direct, rw | gpu, 1),
            // Touches the first, same class, other memory type: a block over both has one class.
            mk(0x30_0000, 0x10_0000, VmaKind::Direct, rw | gpu, 2),
            // Touches it, another class (GPU only).
            mk(0x40_0000, 0x10_0000, VmaKind::Flexible, gpu, 0),
            // A gap, then code.
            mk(0x60_0000, 0x1_0000, VmaKind::Module, PROT_CPU_READ | PROT_CPU_EXEC, 0),
        ];
        let c_direct = savefmt::class_byte(VmaKind::Direct.code(), rw | gpu);
        let c_flex = savefmt::class_byte(VmaKind::Flexible.code(), gpu);
        let c_mod = savefmt::class_byte(VmaKind::Module.code(), PROT_CPU_READ | PROT_CPU_EXEC);
        let blocks: Vec<(u64, u32)> = vec![
            (0x10_0000, 0x1_0000),  // inside the first record
            (0x2F_0000, 0x2_0000),  // across the first two (one class)
            (0x3F_0000, 0x2_0000),  // across Direct and Flexible: mixed
            (0x50_0000, 0x1_0000),  // the gap after Flexible: no mapping
            (0x5F_0000, 0x2_0000),  // partly in the gap, partly in the module: mixed
            (0x60_0000, 0x1_0000),  // exactly the module
            (0x61_0000, 0x1_0000),  // after the last record: no mapping
            (0x0, 0x1_0000),        // before the first: no mapping
            (0x4F_0000, 0x1_0000),  // the last 64 KiB of Flexible
        ];
        let want = vec![c_direct, c_direct, savefmt::CLS_MIXED, savefmt::CLS_UNMAPPED, savefmt::CLS_MIXED, c_mod, savefmt::CLS_UNMAPPED, savefmt::CLS_UNMAPPED, c_flex];
        assert_eq!(class_bytes(&blocks, &maps), want);
        assert_eq!(class_bytes(&blocks, &[]), vec![savefmt::CLS_UNMAPPED; blocks.len()], "no table: nothing is mapped");
        // The files.
        let dir = std::env::temp_dir().join(format!("nfsave-test-classes-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fm = FrameMaps { generation: 9, recs: maps.clone(), prt: [(0x1000_0000, 0xec00_0000), (0, 0), (0x4000, 0x8000)] };
        let change = crate::mem::MapChange { generation: 10, start: 0x10_0000, end: 0x11_0000, operation: Some(crate::mem::MapOperation::Unmap) };
        let w = write_maps(&dir, 1, &blocks, &fm, Some((12, vec![change])), 99).unwrap();
        assert_eq!(w.maps, savefmt::MapsMeta { records: 4, gen0: 9, gen1: 12, changes_known: true });
        assert_eq!((w.unmapped, w.mixed), (3, 2));
        assert_eq!(w.prt, vec![(0, 0x1000_0000, 0xec00_0000), (2, 0x4000, 0x8000)], "set apertures only");
        assert_eq!(w.mapchg, vec![change]);
        assert_eq!(savefmt::read_maps(&dir, 1).unwrap(), maps);
        assert_eq!(savefmt::read_cls(&dir, 1).unwrap(), want);
        let w = write_maps(&dir, 2, &blocks, &fm, None, 99).unwrap();
        assert_eq!(w.maps, savefmt::MapsMeta { records: 4, gen0: 9, gen1: 99, changes_known: false });
        assert!(w.mapchg.is_empty());
        // Through the meta: what the frame says is what the reader parses.
        let f = FrameMeta { flip: 1, maps: Some(w.maps.clone()), prt: w.prt.clone(), mapchg: w.mapchg.clone(), ..Default::default() };
        let text = savefmt::Meta { screen: "t".into(), exe: "x.exe".into(), frames: vec![f] }.render();
        assert!(text.contains("frame.0.maps=maps-0.bin records=4 gen=9..99 changes_known=0 cls=cls-0.bin\nprt.0.0=0 10000000 ec000000\nprt.0.1=2 4000 8000\n"), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
