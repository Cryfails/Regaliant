//! Piece rcarry: the frame carry between saved frames of one live session.
//!
//! The player plays frames 0..=n of a save in one process. The engine (queues, readers, registers, images, store, rings, spine) is never
//! reset: it carries by itself, as in a boot. Between two frames the player does the game CPU's part only, by this rule (WARM-PLAN section 1):
//!
//! * A block `frame-<m>.blocks` lists for the first time is mapped and inflated whole, as frame 0's blocks were (it was unmapped: no native
//!   write can have landed in it).
//! * Every other listed block, per 4 KiB page `p`, with `last(p)` the frame whose saved bytes the player last put in `p`:
//!   `C` = `p` is in `cpuw-<k>.pages` for some `k` in `last(p)..=m` (the save's CPU-written pages: every interval, the tail and the post
//!   take). `G` = native work wrote `p`, or was booked to write it (unrun ranges and images), or raised a write of unknown extent, in
//!   the frames `last(p)..m-1` (what `Host::device_wrote` and `device_wrote_unknown` told the host).
//!   - C and not G: the player writes frame m's saved bytes of `p` (the game CPU's write: a plain store into the game's page).
//!   - C and G: the frame block is withheld and the page is named `carry_page_gpu_written`. A recorded submission
//!     version can restore intervals outside the known native and saved device writes. The host applies it at its START.
//!   - not C, not G, saved bytes differ from `last(p)`'s: not written; named `carry_page_changed_unlisted` (nothing the save lists or
//!     the engine did explains it).
//!   - not C and G: native's own result stands, no name. Not C, not G, bytes equal: nothing.
//! * Command words on G pages remain withheld except for a unique direct buffer rebuilt in a strictly later CPU interval.
//!   Only its verified trace bytes are restored. Ordinary reads still see the page hole and last(p) never advances for it.
//! * A `cpuw` list missing, or with `failed_takes` > 0, for a frame in the window: C is unknown and the session stops
//!   `carry_cpu_pages_unknown` before frame m.
//! * A written page that meets a surface the live image store holds is written and counted `carry_cpu_write_under_image` (live does not see
//!   a CPU write under a held surface).
//!
//! `last(p)` moves to m for a page the player wrote and for a page whose saved bytes equal the ones it holds (not C, not G, equal): never for
//! a named page and never for a G page, so a named page stays named until the save says more and G keeps covering every frame since `last(p)`.
//!
//! Native: the player only does the game CPU's writes; no old-core texel, no register reseed, no reset of the engine; a page the save cannot
//! attribute is named and never written.
//!
//! Cost (all off the clock, between frames, queues idle): per frame boundary one pass over the pages of the listed blocks (a set lookup per
//! frame of the window and a range-set lookup per frame since `last(p)`; blocks whose hash is unchanged inflate nothing for a page that
//! is not C), the changed blocks' two versions inflated on up to eight threads in chunks of 128 blocks (at most 2 x 8 MiB held at a time per
//! chunk), the new blocks inflated once. Measured on the saves by WARM-PLAN: 0-34 MiB of new blocks, 6-74 MiB of changed blocks, 2.2k-4.7k
//! CPU pages per boundary. In a boot: nothing (the carry exists only in the player).

#![allow(dead_code)] // the player (piece rplay) is the caller

use super::host::{REWRITE, ReplayHost};
use crate::gpu::native_frame::compute::GuestRange;
use crate::gpu::native_frame::file_host::{BLOCK_BYTES, Save};
use crate::gpu::native_frame::issue::arena::{
    CARRY_PAGE_CHANGED_UNLISTED, CARRY_PAGE_GPU_WRITTEN, RangeSet, non_resident_of, save_hole_besides_of,
};
use crate::gpu::native_frame::trace;
use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

/// The page of the save's `cpuw` lists and of the carry.
pub(crate) const PAGE: u64 = 4096;
/// The stop before frame m: the CPU's writes of a frame in the window are not known (no `cpuw` list, or a take failed).
pub(crate) const STOP_CPU_PAGES_UNKNOWN: &str = "carry_cpu_pages_unknown";
/// A block frame m lists whose bytes the save cannot give (a block the player holds): the page's content cannot be carried.
pub(crate) const STOP_BLOCK_UNREADABLE: &str = "carry_block_unreadable";
/// A block listed again with another length than the one mapped (a mapping does not change length).
pub(crate) const STOP_BLOCK_LENGTH: &str = "carry_block_length_changed";
/// Command buffer words of frame m at an address no saved block maps (the name the player uses for frame 0).
pub(crate) const STOP_CB_UNSAVED: &str = "replay_cb_unsaved";
/// The guest range refused a mapping or a write the carry made.
pub(crate) const STOP_GUEST_MEMORY: &str = "carry_guest_memory";
/// The count of pages the player wrote that meet a surface the live image store holds.
pub(crate) const CPU_WRITE_UNDER_IMAGE: &str = "carry_cpu_write_under_image";

/// Blocks inflated together while planning (the memory held at once is bounded by this).
const CHUNK: usize = 128;

// Replay diagnostics only. One sample per source per completed recording interval.
fn probing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LR_CARRY_PROBE").as_deref() == Ok("1"))
}

static SOURCES: Mutex<[u64; 5]> = Mutex::new([0; 5]);

pub(crate) fn source(bucket: usize, describe: impl FnOnce() -> String) {
    if !probing() {
        return;
    }
    let mut counts = SOURCES.lock();
    counts[bucket] += 1;
    if counts[bucket] == 1 {
        let ordinal = counts.iter().sum::<u64>();
        drop(counts);
        crate::info!("LR SOURCE ordinal={ordinal} bucket={bucket} {}", describe());
    }
}

/// Exact ranges written or booked in one frame, and whether a writer had unknown extent
/// (`ReplayHost::take_written`).
#[derive(Clone, Debug, Default)]
pub(crate) struct Written {
    pub ranges: RangeSet,
    pub unknown: bool,
}

impl Written {
    /// What the host kept since its last take.
    pub fn take(host: &ReplayHost) -> Written {
        let (ranges, unknown) = host.take_written();
        if probing() {
            let [bounded, unbounded, ranged, arena, lost] = std::mem::take(&mut *SOURCES.lock());
            crate::info!("LR SOURCES frame={} unknown={unknown} bounded={bounded} unbounded={unbounded} ranged={ranged} arena={arena} lost={lost}", host.frame());
        }
        Written { ranges, unknown }
    }
}

/// Why the session stops at a boundary: a name and what it was about.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Stop {
    pub name: &'static str,
    pub detail: String,
}

/// The carry into one frame, made by `Carry::plan` and done by `Carry::apply`.
#[derive(Debug, Default)]
pub(crate) struct Plan {
    pub frame: usize,
    /// Blocks listed for the first time, (address, hash), in address order: mapped and inflated whole.
    pub map: Vec<(u64, u64)>,
    /// The game CPU's pages: (page address, frame m's saved bytes of it), in address order.
    pub write: Vec<(u64, Vec<u8>)>,
    /// Command buffer words not over a G page: (address, bytes), in file order.
    pub words: Vec<(u64, Vec<u8>)>,
    /// Mixed-page portions, grouped by verified direct record so a held image can veto the entire group.
    rebuilt: Vec<Vec<(u64, Vec<u8>)>>,
    /// Bytes eligible for a scheduled CPU version on a mixed page, keyed by page.
    mixed: BTreeMap<u64, RangeSet>,
    /// The pages named, (name, page address), in address order.
    pub holes: Vec<(&'static str, u64)>,
    /// What was named, by name: one per page for the hole names, one per block for a block the save lists and cannot give.
    pub counts: BTreeMap<&'static str, u64>,
    /// The session stops before this frame (nothing else of the plan is to be done).
    pub stop: Option<Stop>,
    /// Blocks inflated while planning (changed blocks' two versions, and the blocks that hold a page to write).
    pub inflated: u64,
    /// Listed blocks whose hash equals the one `last` holds for every page (nothing inflated for them unless a page is written).
    pub same_hash_blocks: u64,
    /// Milliseconds the planning took.
    pub ms: f64,
}

/// Where the carry puts the game's memory: the process's own (`ProcessMem`) or a stand-in in the tests.
pub(crate) trait GuestMem: Sync {
    /// Maps `[start, start + size)` read-write.
    fn map(&self, start: u64, size: u64) -> Result<(), String>;
    /// Plain stores of `bytes` at `addr`. False: the range is not writable.
    fn write(&self, addr: u64, bytes: &[u8]) -> bool;
}

/// The process's guest memory: the kernel's own mapping call, then plain copies (what the game's CPU does).
pub(crate) struct ProcessMem;

impl GuestMem for ProcessMem {
    fn map(&self, start: u64, size: u64) -> Result<(), String> {
        crate::mem::MEM.lock().map(start, size, crate::mem::VmaKind::Flexible, 3, 0, 0, "carry").map(|_| ()).map_err(|e| format!("{e:?}"))
    }

    fn write(&self, addr: u64, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return true;
        }
        if !crate::mem::readable(addr, bytes.len() as u64) {
            return false;
        }
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), addr as *mut u8, bytes.len()) };
        true
    }
}

/// What `apply` needs besides the plan.
pub(crate) struct Env<'a> {
    pub mem: &'a dyn GuestMem,
    pub host: &'a ReplayHost,
    /// The installed image store's held ranges `(start, bytes)` (`live::held_ranges()`), taken once for the carry.
    pub held: &'a [(u64, u64)],
    /// Called once per name the carry counted, with the count (`lr::count::note_holes` in the player).
    pub note: &'a dyn Fn(&'static str, u64),
    /// The told ranges the host kept since the last carry (`ReplayHost::wrote_calls` since then), for the line.
    pub device_wrote_calls: u64,
}

/// What `apply` did.
#[derive(Debug, PartialEq)]
pub(crate) struct Applied {
    /// `carry frame <m> ms .. pages_written .. blocks_mapped .. holes <name n ...> device_wrote_calls ..`
    pub line: String,
    pub pages_written: u64,
    pub blocks_mapped: u64,
    pub counts: BTreeMap<&'static str, u64>,
}

/// The CPU-written pages of one frame, as the save lists them.
struct CpuW {
    /// None: no list (or one that does not read or does not match its count).
    pages: Option<HashSet<u64>>,
    /// `failed_takes=` of the meta line; None: no such line.
    failed: Option<u32>,
}

impl CpuW {
    fn known(&self) -> bool {
        self.pages.is_some() && self.failed == Some(0)
    }
}

/// A block the player holds: its length and, per 4 KiB page, the frame whose saved bytes it last put there.
struct Held {
    len: u64,
    last: Vec<u32>,
}

fn pages_of(len: u64) -> usize {
    len.div_ceil(PAGE) as usize
}

/// The 4 KiB page `i` of a block's bytes (the last page of a short block is short).
fn page_of(data: &[u8], i: usize) -> &[u8] {
    let s = (i * PAGE as usize).min(data.len());
    &data[s..((i + 1) * PAGE as usize).min(data.len())]
}

/// What a page needs, by C and G.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Act {
    Write,
    HoleGpuWritten,
    Nothing,
    Compare,
}

struct Job {
    addr: u64,
    hash: u64,
    /// (page index in the block, what it needs, the hash of the version `last(p)` holds).
    pages: Vec<(usize, Act, u64)>,
}

struct MixedEvidence<'a> {
    pages: HashSet<u64>,
    /// Frame k's saved device-write footprint, frames 0 to the planned one. None: the save has no footprint for it.
    saved_writes: Vec<Arc<Option<Vec<(u64, u64)>>>>,
    native: &'a [Written],
}

impl MixedEvidence<'_> {
    fn eligible(&self, first: usize, frame: usize, r: GuestRange) -> RangeSet {
        let mut allowed = RangeSet::default();
        let end = r.base + r.len;
        allowed.add(r.base, end);
        for (index, saved) in self.saved_writes.iter().enumerate().take(frame + 1).skip(first) {
            let Some(saved) = (**saved).as_ref() else { return RangeSet::default() };
            let start = saved.partition_point(|&(_, hi)| hi <= r.base);
            for &(lo, hi) in saved[start..].iter().take_while(|&&(lo, _)| lo < end) {
                allowed.remove(lo, hi);
            }
            if let Some(native) = self.native.get(index).filter(|_| index < frame) {
                if native.unknown {
                    return RangeSet::default();
                }
                for (lo, hi) in native.ranges.pieces(r.base, end) {
                    allowed.remove(lo, hi);
                }
            }
        }
        allowed
    }
}

/// The carry of one save: every frame's block list and `cpuw` list, read once, and the player's own record of what it put where.
pub(crate) struct Carry {
    save: Arc<Save>,
    lists: Vec<Arc<HashMap<u64, u64>>>,
    cpuw: Vec<CpuW>,
    blocks: BTreeMap<u64, Held>,
    /// Each frame's saved device-write footprint, read on first use (a mixed page needs frames `last(p)..=m` again at every later frame).
    gpuw: Vec<Option<Arc<Option<Vec<(u64, u64)>>>>>,
    /// The next frame to plan (frame 0 is the player's own load: the blocks of its list are held with `last` = 0).
    next: usize,
}

impl Carry {
    /// Reads every frame's block list and `cpuw` list (once). Frame 0's blocks are taken as mapped and inflated by the player.
    pub fn new(save: Arc<Save>) -> Result<Carry, String> {
        let frames = save.meta.frames;
        let mut lists = Vec::with_capacity(frames);
        for i in 0..frames {
            lists.push(save.frame_blocks(i)?);
        }
        let meta = std::fs::read_to_string(save.dir.join("meta.txt")).map_err(|e| format!("meta.txt: {e}"))?;
        let mut cpuw = Vec::with_capacity(frames);
        for i in 0..frames {
            let key = format!("frame.{i}.cpuw=");
            let line = meta.lines().find_map(|l| l.trim_end_matches('\r').strip_prefix(key.as_str()));
            let field = |name: &str| line.and_then(|l| l.split_whitespace().find_map(|t| t.strip_prefix(name))).and_then(|v| v.parse::<u32>().ok());
            let failed = field("failed_takes=");
            let pages = line
                .filter(|_| save.dir.join(format!("cpuw-{i}.pages")).exists())
                .and_then(|_| crate::gpu::native_frame::savefmt::read_cpuw_pages(&save.dir, i).ok())
                .filter(|p| field("pages=").is_none_or(|n| n as usize == p.len()))
                .map(|p| p.into_iter().collect::<HashSet<u64>>());
            cpuw.push(CpuW { pages, failed });
        }
        let mut blocks = BTreeMap::new();
        if let Some(first) = lists.first() {
            for (&addr, &hash) in first.iter() {
                if let Ok(len) = save.block_len(hash) {
                    blocks.insert(addr, Held { len: len as u64, last: vec![0; pages_of(len as u64)] });
                }
            }
        }
        let gpuw = vec![None; frames];
        Ok(Carry { save, lists, cpuw, blocks, gpuw, next: 1 })
    }

    /// The frames the save has.
    pub fn frames(&self) -> usize {
        self.lists.len()
    }

    /// Whether frame `k`'s CPU-written pages are known (a list that reads, with no failed take).
    pub fn cpu_pages_known(&self, k: usize) -> bool {
        self.cpuw.get(k).is_some_and(CpuW::known)
    }

    /// The carry into frame `m` (frames are planned in order from 1): `written[j]` is what the engine's work wrote in frame j, for every
    /// frame before `m`. Nothing is written or mapped here; the player's record of what it put where moves on as if the plan were done.
    /// Err: a call that is not in order, or a file that does not read; the plan's own `stop`: the session ends before the frame.
    pub fn plan(&mut self, m: usize, written: &[Written]) -> Result<Plan, String> {
        let t0 = Instant::now();
        if m == 0 || m != self.next || m >= self.lists.len() {
            return Err(format!("carry: frame {m} is not the next one (next {}, frames {})", self.next, self.lists.len()));
        }
        if written.len() < m {
            return Err(format!("carry: frame {m} needs the writes of frames 0..{m}, got {}", written.len()));
        }
        self.next = m + 1;
        let mut plan = Plan { frame: m, ..Plan::default() };
        let list = self.lists[m].clone();
        let mut listed: Vec<(u64, u64)> = list.iter().map(|(&a, &h)| (a, h)).collect();
        listed.sort_unstable();

        // Classify the listed blocks: new (mapped whole), held (page by page), or unreadable.
        let mut fresh: Vec<(u64, u64, u64)> = Vec::new();
        let mut held: Vec<(u64, u64)> = Vec::new();
        for (addr, hash) in listed {
            match self.save.block_len(hash) {
                Err((kind, why)) => {
                    if self.blocks.contains_key(&addr) {
                        plan.stop = Some(Stop { name: STOP_BLOCK_UNREADABLE, detail: format!("frame {m} block {addr:#x}: {kind}: {why}") });
                        plan.ms = t0.elapsed().as_secs_f64() * 1e3;
                        return Ok(plan);
                    }
                    // (A block never mapped that the save cannot give stays unmapped: the engine names the gap itself.)
                    *plan.counts.entry(kind).or_default() += 1;
                }
                Ok(len) => match self.blocks.get(&addr) {
                    None => fresh.push((addr, hash, len as u64)),
                    Some(b) if b.len != len as u64 => {
                        plan.stop = Some(Stop { name: STOP_BLOCK_LENGTH, detail: format!("frame {m} block {addr:#x}: {} bytes mapped, {len} listed", b.len) });
                        plan.ms = t0.elapsed().as_secs_f64() * 1e3;
                        return Ok(plan);
                    }
                    Some(_) => held.push((addr, hash)),
                },
            }
        }

        // C must be known for every frame in the window of every page that is looked at.
        if let Some(lo) = held.iter().filter_map(|(a, _)| self.blocks[a].last.iter().copied().min()).min() {
            for k in lo as usize..=m {
                if !self.cpu_pages_known(k) {
                    let why = match (&self.cpuw[k].pages, self.cpuw[k].failed) {
                        (None, _) => "no list".to_string(),
                        (_, None) => "no failed_takes".to_string(),
                        (_, Some(n)) => format!("failed_takes={n}"),
                    };
                    plan.stop = Some(Stop { name: STOP_CPU_PAGES_UNKNOWN, detail: format!("frame {k}: {why} (the window of frame {m} starts at frame {lo})") });
                    plan.ms = t0.elapsed().as_secs_f64() * 1e3;
                    return Ok(plan);
                }
            }
        }

        // The command buffer words, by the state before this boundary moves it (`last` of a held page, `m` for a page of a new block).
        for &(addr, hash, len) in &fresh {
            plan.map.push((addr, hash));
            self.blocks.insert(addr, Held { len, last: vec![m as u32; pages_of(len)] });
        }
        let mut holed: BTreeMap<u64, &'static str> = BTreeMap::new();
        if let Some(stop) = self.words_of(m, written, &mut plan, &mut holed)? {
            plan.stop = Some(stop);
            plan.ms = t0.elapsed().as_secs_f64() * 1e3;
            return Ok(plan);
        }

        // The pages of the held blocks.
        let mut jobs: Vec<Job> = Vec::with_capacity(held.len());
        for &(addr, hash) in &held {
            let blk = &self.blocks[&addr];
            let mut pages = Vec::with_capacity(blk.last.len());
            let mut same = true;
            for (i, &l) in blk.last.iter().enumerate() {
                let p = addr + i as u64 * PAGE;
                let l = l as usize;
                let (c, g) = (self.c_of(l, m, p), g_of(written, l, m, p));
                let act = match (c, g) {
                    (true, false) => Act::Write,
                    (true, true) => Act::HoleGpuWritten,
                    (false, true) => Act::Nothing,
                    (false, false) => Act::Compare,
                };
                let was = self.lists[l].get(&addr).copied();
                let Some(was) = was else {
                    plan.stop = Some(Stop { name: STOP_BLOCK_UNREADABLE, detail: format!("frame {l} no longer lists block {addr:#x} that holds a page put at frame {l}") });
                    plan.ms = t0.elapsed().as_secs_f64() * 1e3;
                    return Ok(plan);
                };
                same &= was == hash;
                pages.push((i, act, was));
            }
            if same {
                plan.same_hash_blocks += 1;
            }
            jobs.push(Job { addr, hash, pages });
        }
        let mut evidence = MixedEvidence { pages: HashSet::new(), saved_writes: Vec::new(), native: written };
        if jobs.iter().any(|j| j.pages.iter().any(|&(_, act, _)| act == Act::HoleGpuWritten)) {
            if let Some(versions) = self.save.cpu_versions(m)? {
                evidence.pages.extend(versions.iter().map(|v| v.page));
                if !evidence.pages.is_empty() {
                    for k in 0..=m {
                        if self.gpuw[k].is_none() {
                            self.gpuw[k] = Some(Arc::new(self.save.gpu_writes(k)?));
                        }
                        evidence.saved_writes.push(self.gpuw[k].clone().expect("just read"));
                    }
                }
            }
        }
        for chunk in jobs.chunks(CHUNK) {
            if let Some(stop) = self.do_chunk(m, chunk, &evidence, &mut plan, &mut holed) {
                plan.stop = Some(stop);
                plan.ms = t0.elapsed().as_secs_f64() * 1e3;
                return Ok(plan);
            }
        }

        plan.holes = holed.iter().map(|(&p, &n)| (n, p)).collect();
        for (n, _) in &plan.holes {
            *plan.counts.entry(*n).or_default() += 1;
        }
        plan.ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(plan)
    }

    /// C of page `p` over the frames `from..=m`.
    fn c_of(&self, from: usize, m: usize, p: u64) -> bool {
        (from..=m).any(|k| self.cpuw[k].pages.as_ref().is_some_and(|s| s.contains(&p)))
    }

    /// Frame m's command words. A GPU-touched page stays named even if a later direct submission is proven.
    /// Some(stop): words at an address no saved block maps.
    fn words_of(&self, m: usize, written: &[Written], plan: &mut Plan, holed: &mut BTreeMap<u64, &'static str>) -> Result<Option<Stop>, String> {
        let records = self.save.records(m)?;
        // Read extra evidence at most once per contributing frame, only on a candidate mixed page.
        let mut conflicts = HashMap::new();
        let mut budget = if probing() { 64 } else { 0 };
        for (index, r) in records.iter().enumerate().filter(|(_, r)| r.kind == trace::KIND_SUBMISSION_BUFFER || r.kind == trace::KIND_INDIRECT_BUFFER) {
            let mut mixed = Vec::new();
            let mut eligible = r.kind == trace::KIND_SUBMISSION_BUFFER;
            let mut earliest = m;
            let bytes: Vec<u8> = r.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let (start, end) = (r.base, r.base.saturating_add(bytes.len() as u64));
            let mut at = start;
            while at < end {
                let page = at & !(PAGE - 1);
                let to = (page + PAGE).min(end);
                let block = page & !(BLOCK_BYTES - 1);
                let held = self.blocks.get(&block).filter(|b| to <= block + b.len);
                let Some(held) = held else {
                    return Ok(Some(Stop { name: STOP_CB_UNSAVED, detail: format!("frame {m} queue {} words {at:#x}..{to:#x} lie in no saved block", r.queue) }));
                };
                let l = held.last[((page - block) / PAGE) as usize] as usize;
                if g_of(written, l, m, page) {
                    holed.entry(page).or_insert(CARRY_PAGE_GPU_WRITTEN);
                    if budget > 0 && r.kind == trace::KIND_SUBMISSION_BUFFER && r.queue == crate::gpu::GFX && at == start {
                        budget -= 1;
                        let booked = (l..m).rev().find(|&k| written[k].ranges.overlaps(page, page + PAGE));
                        let unknown = (l..m).rev().find(|&k| written[k].unknown);
                        let cpu = (l..=m).rev().find(|&k| self.c_of(k, k, page));
                        crate::info!("LR DIRECT frame={m} record={index} start={start:#x} end={end:#x} last={l} booked={booked:?} unknown={unknown:?} cpu={cpu:?}");
                    }
                    if eligible {
                        // The writer's own interval and the submission's interval have ambiguous ordering.
                        // Demand a complete CPU interval strictly between the last known write and this submission.
                        let last = (l..m).rev().find(|&k| written[k].ranges.overlaps(page, page + PAGE));
                        if let Some(g) = last.filter(|&g| {
                            !written[l..m].iter().any(|w| w.unknown)
                                && (l..=m).all(|k| self.cpu_pages_known(k))
                                && (g + 1..m).any(|k| self.c_of(k, k, page))
                        }) {
                            earliest = earliest.min(g);
                            mixed.push((at, to));
                        } else {
                            eligible = false;
                        }
                    }
                } else {
                    plan.words.push((at, bytes[(at - start) as usize..(to - start) as usize].to_vec()));
                }
                at = to;
            }
            if eligible && !mixed.is_empty() && self.direct_matches(m, earliest, &records, index, &bytes, &mut conflicts, plan) {
                plan.rebuilt.push(mixed.into_iter().map(|(at, to)| (at, bytes[(at - start) as usize..(to - start) as usize].to_vec())).collect());
            }
        }
        Ok(None)
    }

    /// A CPU page mark alone cannot identify a command. Require one direct fetch, its complete saved bytes,
    /// and no GPU or indirect alias from the previous writer through the new submission. The saved block
    /// includes the fetched overlay. It checks consistency, not authorship. Only the trace supplies bytes.
    fn direct_matches(
        &self,
        m: usize,
        earliest: usize,
        records: &[trace::Record],
        index: usize,
        bytes: &[u8],
        conflicts: &mut HashMap<usize, Option<RangeSet>>,
        plan: &mut Plan,
    ) -> bool {
        use crate::gpu::native_frame::compute::GuestRange;
        use crate::gpu::native_frame::issue::arena::save_hole_of;
        let r = &records[index];
        let start = r.base;
        let Some(end) = start.checked_add(bytes.len() as u64) else { return false };
        if start % 4 != 0 || !records[..index].iter().any(|s| s.kind == trace::KIND_SUBMISSION_START && s.queue == r.queue) {
            return false;
        }
        if records.iter().enumerate().any(|(i, s)| {
            i != index && !s.words.is_empty() && s.base < end && start < s.base.saturating_add(s.words.len() as u64 * 4)
        }) {
            return false;
        }
        let range = GuestRange { base: start, len: end - start };
        if save_hole_of(&self.save.meta.holes[m], range).is_some()
            || self.save.meta.nonres[m].iter().any(|&(a, b)| a < end && start < b)
        {
            return false;
        }
        for k in earliest..=m {
            let excluded = conflicts.entry(k).or_insert_with(|| {
                let mut set = RangeSet::default();
                for (a, b) in self.save.gpu_writes(k).ok()?? {
                    set.add(a, b);
                }
                if k != m {
                    for s in self.save.records(k).ok()? {
                        if s.kind == trace::KIND_INDIRECT_BUFFER {
                            set.add(s.base, s.base.checked_add(s.words.len() as u64 * 4)?);
                        }
                    }
                }
                Some(set)
            });
            if excluded.as_ref().is_none_or(|set| set.overlaps(start, end)) {
                return false;
            }
        }
        let mut at = start;
        while at < end {
            let block = at & !(BLOCK_BYTES - 1);
            let Some(&hash) = self.lists[m].get(&block) else { return false };
            let Ok(saved) = self.save.inflate_block(hash) else { return false };
            plan.inflated += 1;
            let to = block.saturating_add(BLOCK_BYTES).min(end);
            if saved.get((at - block) as usize..(to - block) as usize) != Some(&bytes[(at - start) as usize..(to - start) as usize]) {
                return false;
            }
            at = to;
        }
        true
    }

    /// The pages of up to `CHUNK` held blocks: the versions they need inflated on worker threads, then each page decided.
    fn do_chunk(&mut self, m: usize, chunk: &[Job], evidence: &MixedEvidence<'_>, plan: &mut Plan, holed: &mut BTreeMap<u64, &'static str>) -> Option<Stop> {
        // Which versions are needed: frame m's of a block with a page to write or to compare against another hash, and the other hash's.
        let mut want: Vec<u64> = Vec::new();
        let mut index: HashMap<u64, usize> = HashMap::new();
        let mut need = |h: u64, want: &mut Vec<u64>| {
            index.entry(h).or_insert_with(|| {
                want.push(h);
                want.len() - 1
            });
        };
        for j in chunk {
            for &(_, act, was) in &j.pages {
                match act {
                    Act::Write => need(j.hash, &mut want),
                    Act::Compare if was != j.hash => {
                        need(j.hash, &mut want);
                        need(was, &mut want);
                    }
                    _ => {}
                }
            }
        }
        let slots: Vec<Mutex<Option<Vec<u8>>>> = (0..want.len()).map(|_| Mutex::new(None)).collect();
        let failed = self.save.inflate_each(&want, |k, bytes| *slots[k].lock() = Some(bytes.to_vec()));
        if let Some((k, kind, why)) = failed.first() {
            return Some(Stop { name: STOP_BLOCK_UNREADABLE, detail: format!("frame {m} hash {:016x}: {kind}: {why}", want[*k]) });
        }
        plan.inflated += want.len() as u64;
        let data = |h: u64| -> Option<Vec<u8>> { index.get(&h).and_then(|&k| slots[k].lock().clone()) };
        for j in chunk {
            let (now, mut old_cache): (Option<Vec<u8>>, HashMap<u64, Option<Vec<u8>>>) = (data(j.hash), HashMap::new());
            for &(i, act, was) in &j.pages {
                let p = j.addr + i as u64 * PAGE;
                let blk = self.blocks.get_mut(&j.addr).expect("a held block");
                match act {
                    Act::Write => {
                        let now = now.as_ref().expect("a block with a page to write was inflated");
                        plan.write.push((p, page_of(now, i).to_vec()));
                        blk.last[i] = m as u32;
                    }
                    Act::HoleGpuWritten => {
                        holed.entry(p).or_insert(CARRY_PAGE_GPU_WRITTEN);
                        let end = blk.len.saturating_sub(i as u64 * PAGE).min(PAGE) + p;
                        let page = GuestRange { base: p, len: end - p };
                        let first = blk.last[i] as usize;
                        if evidence.pages.contains(&p)
                            && save_hole_besides_of(&self.save.meta.holes[m], page, REWRITE).is_none()
                            && !non_resident_of(&self.save.meta.nonres[m], page)
                            && !(first..=m).any(|k| self.save.meta.mapchg[k].iter().any(|&(_, lo, hi)| lo < end && p < hi))
                        {
                            let allowed = evidence.eligible(first, m, page);
                            if allowed.len() != 0 {
                                plan.mixed.insert(p, allowed);
                            }
                        }
                    }
                    Act::Nothing => {}
                    Act::Compare if was == j.hash => blk.last[i] = m as u32,
                    Act::Compare => {
                        let now = now.as_ref().expect("a block with a page to compare was inflated");
                        let old = old_cache.entry(was).or_insert_with(|| data(was));
                        let old = old.as_ref().expect("the version a page was last put from was inflated");
                        if page_of(now, i) == page_of(old, i) {
                            blk.last[i] = m as u32;
                        } else {
                            holed.entry(p).or_insert(CARRY_PAGE_CHANGED_UNLISTED);
                        }
                    }
                }
            }
        }
        None
    }

    /// Does the plan: maps and inflates the blocks listed for the first time, writes the CPU's pages and command buffer words, gives the host
    /// the frame's facts with the named pages, counts the names (`note`), and returns the carry line. Err: the stop (the plan's, or a mapping
    /// or a write the guest memory refused, or a block that did not inflate).
    pub fn apply(&self, plan: &Plan, env: &Env) -> Result<Applied, Stop> {
        let t0 = Instant::now();
        if let Some(stop) = &plan.stop {
            return Err(stop.clone());
        }
        let m = plan.frame;
        let guest = |what: String| Stop { name: STOP_GUEST_MEMORY, detail: format!("frame {m}: {what}") };
        // New blocks: inflated first (a block that does not inflate is never mapped, so no zero page appears), then mapped in runs and filled.
        let hashes: Vec<u64> = plan.map.iter().map(|&(_, h)| h).collect();
        let slots: Vec<Mutex<Option<Vec<u8>>>> = hashes.iter().map(|_| Mutex::new(None)).collect();
        let failed = self.save.inflate_each(&hashes, |k, bytes| *slots[k].lock() = Some(bytes.to_vec()));
        if let Some((k, kind, why)) = failed.first() {
            return Err(Stop { name: STOP_BLOCK_UNREADABLE, detail: format!("frame {m} block {:#x}: {kind}: {why}", plan.map[*k].0) });
        }
        let mut k = 0;
        while k < plan.map.len() {
            let start = plan.map[k].0;
            let mut size = slots[k].lock().as_ref().map_or(0, |d| d.len() as u64);
            let mut e = k + 1;
            // (A short block ends its run.)
            while e < plan.map.len() && size % BLOCK_BYTES == 0 && plan.map[e].0 == start + size {
                size += slots[e].lock().as_ref().map_or(0, |d| d.len() as u64);
                e += 1;
            }
            env.mem.map(start, size).map_err(|e| guest(format!("map {start:#x}+{size:#x}: {e}")))?;
            for i in k..e {
                let d = slots[i].lock().take().unwrap_or_default();
                if !env.mem.write(plan.map[i].0, &d) {
                    return Err(guest(format!("write of block {:#x}", plan.map[i].0)));
                }
            }
            k = e;
        }
        // The game CPU's pages, then its command buffer words (which are the newer bytes where both land).
        // (The held surfaces as disjoint sorted `[start, end)`: a page meets one when the last interval that starts below the page's end reaches into it.)
        let mut held: Vec<(u64, u64)> = env.held.iter().map(|&(s, len)| (s, s.saturating_add(len))).filter(|&(s, e)| s < e).collect();
        held.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(held.len());
        for (s, e) in held {
            match merged.last_mut() {
                Some(last) if s <= last.1 => last.1 = last.1.max(e),
                _ => merged.push((s, e)),
            }
        }
        let under = |p: u64| {
            let n = merged.partition_point(|&(s, _)| s < p + PAGE);
            n > 0 && merged[n - 1].1 > p
        };
        let mut under_image = 0u64;
        for (p, bytes) in &plan.write {
            if !env.mem.write(*p, bytes) {
                return Err(guest(format!("write of page {p:#x}")));
            }
            if under(*p) {
                under_image += 1;
            }
        }
        for (a, bytes) in &plan.words {
            if !env.mem.write(*a, bytes) {
                return Err(guest(format!("write of command buffer words at {a:#x}")));
            }
        }
        let mut restored = 0;
        for group in &plan.rebuilt {
            if group.iter().any(|(a, _)| under(*a & !(PAGE - 1))) {
                continue;
            }
            for (a, bytes) in group {
                if !env.mem.write(*a, bytes) {
                    return Err(guest(format!("write of rebuilt direct command words at {a:#x}")));
                }
                restored += 1;
            }
        }
        // The host applies the clipped versions at their recorded STARTs. Held image bytes remain protected.
        let extra: Vec<(String, u64)> = plan.holes.iter().map(|&(n, p)| (n.to_string(), p)).collect();
        let mut mixed = plan.mixed.clone();
        mixed.retain(|&p, allowed| {
            let first = merged.partition_point(|&(_, end)| end <= p);
            for &(start, end) in merged[first..].iter().take_while(|&&(start, _)| start < p + PAGE) {
                allowed.remove(start, end);
            }
            allowed.len() != 0
        });
        env.host.set_frame_with_mixed(m, extra, mixed).map_err(guest)?;
        let mut counts = plan.counts.clone();
        if under_image > 0 {
            counts.insert(CPU_WRITE_UNDER_IMAGE, under_image);
        }
        for (name, n) in &counts {
            (env.note)(*name, *n);
        }
        let holes = if counts.is_empty() { "none".to_string() } else { counts.iter().map(|(n, c)| format!("{n} {c}")).collect::<Vec<_>>().join(" ") };
        let ms = plan.ms + t0.elapsed().as_secs_f64() * 1e3;
        let (pages_written, blocks_mapped) = (plan.write.len() as u64, plan.map.len() as u64);
        let line = format!("carry frame {m} ms {ms:.1} pages_written {pages_written} blocks_mapped {blocks_mapped} holes {holes} device_wrote_calls {}", env.device_wrote_calls);
        let line = if restored == 0 { line } else { format!("{line} restored_direct_spans {restored}") };
        Ok(Applied { line, pages_written, blocks_mapped, counts })
    }
}

/// G of page `p` for the frames `from..m`: the engine's work wrote it, was booked to, or raised a write of unknown extent.
fn g_of(written: &[Written], from: usize, m: usize, p: u64) -> bool {
    (from..m).any(|j| written[j].unknown || written[j].ranges.overlaps(p, p + PAGE))
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::effects::SparseHost;
    use crate::gpu::native_frame::file_host::testsave::{Deflate, TestFrame, display, temp_dir, write};
    use crate::gpu::native_frame::issue::arena::{save_hole_of};
    use crate::gpu::native_frame::compute::GuestRange;
    use crate::gpu::native_frame::effects::Host;
    use std::sync::atomic::Ordering;

    /// Block addresses of the fake saves (64 KiB aligned).
    const A: u64 = 0x10_0000_0000;
    const B: u64 = 0x10_0001_0000;
    const D: u64 = 0x10_0002_0000;

    /// A 64 KiB block of 16 pages, page i filled with `fill[i]`.
    fn block(fill: [u8; 16]) -> Vec<u8> {
        fill.iter().flat_map(|&v| vec![v; PAGE as usize]).collect()
    }

    /// Sixteen pages that all hold `v`, except the pages named, which hold the given values.
    fn base(v: u8, set: &[(usize, u8)]) -> [u8; 16] {
        let mut f = [v; 16];
        for &(i, x) in set {
            f[i] = x;
        }
        f
    }

    fn rec_bytes(records: &[(u32, u32, u64, Vec<u32>)]) -> Vec<u8> {
        let mut out = trace::MAGIC.to_vec();
        for (queue, kind, base, words) in records {
            out.extend_from_slice(&queue.to_le_bytes());
            out.extend_from_slice(&kind.to_le_bytes());
            out.extend_from_slice(&base.to_le_bytes());
            out.extend_from_slice(&(words.len() as u32).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            for w in words {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out
    }

    struct FakeFrame {
        blocks: Vec<(u64, [u8; 16])>,
        trace: Vec<u8>,
    }

    fn frame(blocks: Vec<(u64, [u8; 16])>) -> FakeFrame {
        FakeFrame { blocks, trace: rec_bytes(&[]) }
    }

    /// `cpuw[i]`: the pages (as addresses) of frame i's list and its failed takes; None: no list for the frame.
    fn fake_save(tag: &str, frames: &[FakeFrame], cpuw: &[Option<(Vec<u64>, u32)>]) -> (Arc<Save>, std::path::PathBuf) {
        let dir = temp_dir(tag);
        let tf: Vec<TestFrame> = frames
            .iter()
            .enumerate()
            .map(|(i, f)| TestFrame { flip: i as u64 + 1, display: display(), trace: f.trace.clone(), blocks: f.blocks.iter().map(|(a, fill)| (*a, block(*fill))).collect() })
            .collect();
        write(&dir, "carry", &tf, Deflate::Zlib);
        let mut meta = std::fs::read_to_string(dir.join("meta.txt")).unwrap();
        for (i, c) in cpuw.iter().enumerate() {
            if let Some((pages, failed)) = c {
                crate::gpu::native_frame::savefmt::write_cpuw_pages(&dir, i, pages).unwrap();
                meta.push_str(&format!("frame.{i}.cpuw=cpuw-{i}.pages pages={} failed_takes={failed}\n", pages.len()));
            }
        }
        std::fs::write(dir.join("meta.txt"), meta).unwrap();
        (Arc::new(Save::open(&dir).expect("the fake save opens")), dir)
    }

    fn pg(block: u64, i: u64) -> u64 {
        block + i * PAGE
    }

    fn none() -> Written {
        Written::default()
    }

    fn wrote(pages: &[u64]) -> Written {
        let mut w = Written::default();
        for &p in pages {
            w.ranges.add(p, p + PAGE);
        }
        w
    }

    fn unknown() -> Written {
        Written { ranges: RangeSet::default(), unknown: true }
    }

    fn okcpu(pages: &[u64]) -> Option<(Vec<u64>, u32)> {
        Some((pages.to_vec(), 0))
    }

    /// A stand-in guest memory: mapped runs with bytes.
    #[derive(Default)]
    struct FakeMem {
        runs: Mutex<Vec<(u64, Vec<u8>)>>,
        maps: Mutex<Vec<(u64, u64)>>,
        refuse_map: bool,
    }

    impl FakeMem {
        fn with(blocks: &[(u64, [u8; 16])]) -> FakeMem {
            let m = FakeMem::default();
            for (a, fill) in blocks {
                m.runs.lock().push((*a, block(*fill)));
            }
            m
        }

        fn read(&self, addr: u64, len: usize) -> Vec<u8> {
            let runs = self.runs.lock();
            let (s, d) = runs.iter().find(|(s, d)| *s <= addr && addr + len as u64 <= s + d.len() as u64).expect("mapped");
            d[(addr - s) as usize..(addr - s) as usize + len].to_vec()
        }

        fn mapped(&self, addr: u64) -> bool {
            self.runs.lock().iter().any(|(s, d)| *s <= addr && addr < s + d.len() as u64)
        }
    }

    impl GuestMem for FakeMem {
        fn map(&self, start: u64, size: u64) -> Result<(), String> {
            if self.refuse_map {
                return Err("refused".into());
            }
            self.maps.lock().push((start, size));
            self.runs.lock().push((start, vec![0; size as usize]));
            Ok(())
        }

        fn write(&self, addr: u64, bytes: &[u8]) -> bool {
            let mut runs = self.runs.lock();
            match runs.iter_mut().find(|(s, d)| *s <= addr && addr + bytes.len() as u64 <= *s + d.len() as u64) {
                Some((s, d)) => {
                    d[(addr - *s) as usize..(addr - *s) as usize + bytes.len()].copy_from_slice(bytes);
                    true
                }
                None => false,
            }
        }
    }

    fn done(dir: std::path::PathBuf) {
        let _ = std::fs::remove_dir_all(dir);
    }

    fn writes(plan: &Plan) -> Vec<(u64, u8)> {
        plan.write.iter().map(|(p, b)| (*p, b[0])).collect()
    }

    /// Two frames, block A listed in both: page 3 is CPU-written in frame 1 and not G -> written with frame 1's bytes; a page that is not C
    /// and not G and whose bytes are equal is neither written nor named.
    #[test]
    fn a_cpu_page_the_engine_did_not_write_is_written_with_frame_m_bytes() {
        let f0 = base(1, &[]);
        let f1 = base(1, &[(3, 9), (4, 7)]);
        let (save, dir) = fake_save("w1", &[frame(vec![(A, f0)]), frame(vec![(A, f1)])], &[okcpu(&[]), okcpu(&[pg(A, 3)])]);
        let mut c = Carry::new(save).unwrap();
        let p = c.plan(1, &[none()]).unwrap();
        assert_eq!(p.stop, None);
        assert_eq!(writes(&p), vec![(pg(A, 3), 9)], "only the CPU page is written, with frame 1's bytes");
        assert_eq!(p.write[0].1, vec![9u8; PAGE as usize]);
        assert!(p.map.is_empty() && p.words.is_empty());
        // Page 4 changed (7 against 1), was not C and not G: named, not written.
        assert_eq!(p.holes, vec![(CARRY_PAGE_CHANGED_UNLISTED, pg(A, 4))]);
        assert_eq!(p.counts.get(CARRY_PAGE_CHANGED_UNLISTED), Some(&1));
        done(dir);
    }

    /// C and G -> not written, named carry_page_gpu_written; and the same page again at the next frame while no CPU page lets it go.
    #[test]
    fn a_cpu_page_the_engine_also_wrote_is_named_and_not_written() {
        let (f0, f1, f2) = (base(1, &[]), base(1, &[(5, 8)]), base(1, &[(5, 8)]));
        let (save, dir) = fake_save("w2", &[frame(vec![(A, f0)]), frame(vec![(A, f1)]), frame(vec![(A, f2)])], &[okcpu(&[]), okcpu(&[pg(A, 5)]), okcpu(&[])]);
        let mut c = Carry::new(save).unwrap();
        let p = c.plan(1, &[wrote(&[pg(A, 5) + 8])]).unwrap();
        assert!(p.write.is_empty(), "{:?}", writes(&p));
        assert!(p.mixed.is_empty(), "an old save cannot prove CPU intervals");
        assert_eq!(p.holes, vec![(CARRY_PAGE_GPU_WRITTEN, pg(A, 5))]);
        assert_eq!(p.counts.get(CARRY_PAGE_GPU_WRITTEN), Some(&1));
        // Frame 2: nothing wrote it again and no CPU list of frame 2 names it, but frame 1's does and last(p) is still frame 0: still C, still G.
        let p = c.plan(2, &[wrote(&[pg(A, 5)]), none()]).unwrap();
        assert!(p.write.is_empty());
        assert_eq!(p.holes, vec![(CARRY_PAGE_GPU_WRITTEN, pg(A, 5))], "a named page stays named");
        done(dir);
    }

    #[test]
    fn mixed_resources_restore_parameters_before_release_and_keep_native_bytes_through_copy() {
        use crate::gpu::native_frame::effects::LabelBook;
        use crate::gpu::native_frame::reader::Reader;
        use crate::gpu::native_frame::savefmt::{CpuVer, write_cpuv, write_gpuw_ranges};

        // Words and packet layouts from the joined diagnosis. The test supplies the write
        // evidence missing from that capture and uses stand-in source and destination buffers.
        let parameters = A + 0x830;
        let label = parameters + 8;
        let neighbor = A + 0x880;
        let copies = [0xb4_u32, 0xb4, 0, 0];
        let release = [0xc0064900, 0x528, 0x40010000, label as u32, (label >> 32) as u32, 1, 0, 0];
        let wait = [0xc0053c00, 0x15, label as u32, (label >> 32) as u32, 1, u32::MAX, 0x190];
        let parameter_range = GuestRange { base: parameters, len: 16 };
        let neighbor_range = GuestRange { base: neighbor, len: 4 };
        let frames = [frame(vec![(A, base(7, &[]))]), frame(vec![(A, base(7, &[(0, 9)]))])];
        let (save, dir) = fake_save("mixed-resource", &frames, &[okcpu(&[]), okcpu(&[A])]);
        drop(save);
        let mut first = CpuVer { page: A, first_sub: 0, last_sub: 0, bytes: vec![0x55; PAGE as usize] };
        for (i, word) in copies.iter().enumerate() {
            let off = (parameters - A) as usize + 4 * i;
            first.bytes[off..off + 4].copy_from_slice(&word.to_le_bytes());
        }
        let mut second = first.clone();
        second.first_sub = 1;
        second.last_sub = 2;
        second.bytes[(neighbor - A) as usize..(neighbor - A) as usize + 4].fill(0xaa);
        // A later CPU version contains the pre-release bytes for this word.
        // It must never undo the release while the wait depends on it.
        write_cpuv(&dir, 1, &[first, second]).unwrap();
        write_gpuw_ranges(&dir, 0, &[(neighbor, neighbor + 4)]).unwrap();
        write_gpuw_ranges(&dir, 1, &[]).unwrap();
        let meta_path = dir.join("meta.txt");
        let mut meta = std::fs::read_to_string(&meta_path).unwrap();
        meta.push_str("frame.1.cpuv=cpuv-1.bin versions=2\nframe.0.gpuw=gpuw-0.ranges ranges=1 bytes=4\nframe.1.gpuw=gpuw-1.ranges ranges=0 bytes=0\n");
        std::fs::write(meta_path, meta).unwrap();
        let save = Arc::new(Save::open(&dir).unwrap());
        let versions = save.cpu_versions(1).unwrap().unwrap();

        let mut carry = Carry::new(save.clone()).unwrap();
        let unknown_plan = carry.plan(1, &[unknown()]).unwrap();
        assert_eq!(unknown_plan.holes, [(CARRY_PAGE_GPU_WRITTEN, A)]);
        assert!(unknown_plan.mixed.is_empty(), "a saved footprint cannot narrow an unknown native writer");

        for neighbor_value in [0x1122_3344, 0xfedc_ba98] {
            let mem = Arc::new(SparseHost::new());
            let host = Arc::new(ReplayHost::over(mem.clone(), save.clone(), 0).unwrap());
            host.set_recording(true);
            host.wr32(neighbor, neighbor_value);
            let native = [Written::take(&host)];
            assert_eq!(native[0].ranges.ranges(), [(neighbor, neighbor + 4)]);
            let mut carry = Carry::new(save.clone()).unwrap();
            let plan = carry.plan(1, &native).unwrap();
            assert_eq!(plan.holes, [(CARRY_PAGE_GPU_WRITTEN, A)]);
            assert!(plan.write.is_empty());
            carry.apply(&plan, &Env { mem: &FakeMem::default(), host: &host, held: &[], note: &|_, _| {}, device_wrote_calls: 0 }).unwrap();
            assert_eq!(host.save_hole(parameter_range), Some(CARRY_PAGE_GPU_WRITTEN));
            host.watch_versions(&versions, Some(&[]), &native);
            let store = |addr, bytes: &[u8]| {
                assert_eq!(bytes.len() % 4, 0);
                for (i, word) in bytes.chunks_exact(4).enumerate() {
                    mem.wr32(addr + 4 * i as u64, u32::from_le_bytes(word.try_into().unwrap()));
                }
                true
            };
            host.before_submission(0, false, &[]);
            assert!(host.install_version(&versions[0], None, store));
            assert_eq!(host.save_hole(parameter_range), None);
            assert_eq!(std::array::from_fn::<_, 4, _>(|i| host.rd32(parameters + 4 * i as u64)), copies);

            for (i, word) in release.into_iter().chain(wait).enumerate() {
                mem.wr32(D + 4 * i as u64, word);
            }
            let mut reader = Reader::new("mixed resource", crate::gpu::GFX, false, host.clone(), Arc::new(LabelBook::default()));
            reader.run(D, release.len() as u32);
            assert_eq!(reader.counts.release_mem, 1);
            assert_eq!(host.rd32(label), 1);

            host.before_submission(1, false, &[]);
            assert!(host.install_version(&versions[1], Some(&versions[0]), store));
            reader.run(D + 4 * release.len() as u64, wait.len() as u32);
            assert_eq!(reader.counts.waits, 1);
            assert!(reader.stops.is_empty() && reader.skips.is_empty(), "{:?}", reader.skips);
            assert_eq!(host.save_hole(parameter_range), None);
            assert_eq!(std::array::from_fn::<_, 4, _>(|i| host.rd32(parameters + 4 * i as u64)), [0xb4, 0xb4, 1, 0]);

            let source = D + PAGE;
            let expected: Vec<u32> = (0..0xb4_u32).map(|i| i.wrapping_mul(0x1234_5678)).collect();
            for (i, word) in expected.iter().enumerate() {
                mem.wr32(source + 4 * i as u64, *word);
            }
            let words = host.rd32(parameters).min(host.rd32(parameters + 4));
            host.copy(B, source, 4 * u64::from(words));
            let copied: Vec<_> = (0..u64::from(words)).map(|i| host.rd32(B + 4 * i)).collect();
            assert_eq!(copied, expected);
            assert_eq!(host.rd32(neighbor), neighbor_value);
            assert_eq!(host.save_hole(neighbor_range), Some(CARRY_PAGE_GPU_WRITTEN));
        }
        done(dir);
    }

    /// device_wrote_unknown in a frame since last(p): every C page is named, and a page that is not C is left alone (not C and G: nothing).
    #[test]
    fn a_write_of_unknown_extent_names_every_cpu_page() {
        let (f0, f1) = (base(1, &[]), base(2, &[]));
        let c1 = [pg(A, 0), pg(A, 7), pg(A, 15)];
        let (save, dir) = fake_save("w3", &[frame(vec![(A, f0)]), frame(vec![(A, f1)])], &[okcpu(&[]), okcpu(&c1)]);
        let mut c = Carry::new(save).unwrap();
        let p = c.plan(1, &[unknown()]).unwrap();
        assert!(p.write.is_empty());
        assert_eq!(p.holes, c1.iter().map(|&a| (CARRY_PAGE_GPU_WRITTEN, a)).collect::<Vec<_>>(), "exactly the C pages; the other 13 changed pages are not C and G: nothing");
        assert_eq!(p.counts.get(CARRY_PAGE_GPU_WRITTEN), Some(&3));
        assert_eq!(p.counts.get(CARRY_PAGE_CHANGED_UNLISTED), None);
        done(dir);
    }

    /// Not C, changed, not G -> carry_page_changed_unlisted; not C and G -> nothing; not C, not G and unchanged -> nothing.
    #[test]
    fn a_changed_page_nothing_explains_is_named_and_an_explained_one_is_not() {
        let (f0, f1) = (base(1, &[]), base(1, &[(2, 5), (6, 5), (9, 5)]));
        let (save, dir) = fake_save("w4", &[frame(vec![(A, f0)]), frame(vec![(A, f1)])], &[okcpu(&[]), okcpu(&[])]);
        let mut c = Carry::new(save).unwrap();
        // Page 6 was written by the engine in frame 0: native's own result stands. Pages 2 and 9 changed with no explanation.
        let p = c.plan(1, &[wrote(&[pg(A, 6)])]).unwrap();
        assert!(p.write.is_empty());
        assert_eq!(p.holes, vec![(CARRY_PAGE_CHANGED_UNLISTED, pg(A, 2)), (CARRY_PAGE_CHANGED_UNLISTED, pg(A, 9))]);
        assert_eq!(p.counts.len(), 1);
        assert_eq!(p.counts[CARRY_PAGE_CHANGED_UNLISTED], 2);
        done(dir);
    }

    /// Must change nothing: a frame that lists the same bytes, with no CPU page and no engine write, writes, maps and names nothing, and
    /// the equal block hash inflates nothing at all.
    #[test]
    fn an_equal_block_hash_inflates_nothing_and_changes_nothing() {
        let f = base(4, &[(1, 6)]);
        let (save, dir) = fake_save("w5", &[frame(vec![(A, f)]), frame(vec![(A, f)])], &[okcpu(&[]), okcpu(&[])]);
        let before = save.inflated.load(Ordering::Relaxed);
        let mut c = Carry::new(save.clone()).unwrap();
        let p = c.plan(1, &[none()]).unwrap();
        assert_eq!(save.inflated.load(Ordering::Relaxed), before, "no block was inflated");
        assert_eq!((p.inflated, p.same_hash_blocks), (0, 1));
        assert!(p.write.is_empty() && p.map.is_empty() && p.words.is_empty() && p.holes.is_empty() && p.counts.is_empty() && p.stop.is_none());
        done(dir);
    }

    /// A block listed for the first time is mapped whole (its bytes put in by apply, as frame 0's were), and its pages count as put at frame m:
    /// a CPU page of the block at the frame after is compared with these bytes.
    #[test]
    fn a_first_listed_block_is_mapped_whole() {
        let (fa, fb) = (base(1, &[]), base(3, &[(0, 4), (15, 5)]));
        let (save, dir) = fake_save("w6", &[frame(vec![(A, fa)]), frame(vec![(A, fa), (B, fb), (D, fb)]), frame(vec![(B, fb)])], &[okcpu(&[]), okcpu(&[pg(B, 2)]), okcpu(&[])]);
        let mut c = Carry::new(save.clone()).unwrap();
        let p = c.plan(1, &[none()]).unwrap();
        assert_eq!(p.map.len(), 2);
        assert_eq!(p.map.iter().map(|m| m.0).collect::<Vec<_>>(), vec![B, D]);
        assert!(p.write.is_empty(), "a CPU page of a block mapped now is in the bytes mapped: nothing more to write");
        assert!(p.holes.is_empty());
        let rhost = replay_host(&save);
        let mem = FakeMem::with(&[(A, fa)]);
        let noted = Mutex::new(Vec::new());
        let note = |n: &'static str, k: u64| noted.lock().push((n, k));
        let env = Env { mem: &mem, host: &rhost, held: &[], note: &note, device_wrote_calls: 17 };
        let a = c.apply(&p, &env).unwrap();
        assert_eq!((a.pages_written, a.blocks_mapped), (0, 2));
        assert_eq!(mem.maps.lock().clone(), vec![(B, 2 * BLOCK_BYTES)], "adjacent blocks are one run");
        assert_eq!(mem.read(B, 65536), block(fb));
        assert_eq!(mem.read(D + 15 * PAGE, 4096), vec![5u8; 4096]);
        assert!(a.line.starts_with("carry frame 1 ms ") && a.line.ends_with(" pages_written 0 blocks_mapped 2 holes none device_wrote_calls 17"), "{}", a.line);
        assert!(noted.lock().is_empty());
        done(dir);
    }

    fn replay_host(save: &Arc<Save>) -> ReplayHost {
        ReplayHost::over(Arc::new(SparseHost::new()), save.clone(), 0).unwrap()
    }

    /// A page CPU-written in frame k, its block not listed in k+1 and listed in k+2: written at k+2 (C covers last(p)..=k+2). Without the
    /// CPU list of frame k the same page is named changed_unlisted instead.
    #[test]
    fn a_page_written_while_its_block_was_not_listed_is_written_when_the_block_comes_back() {
        let (f0, f2) = (base(1, &[]), base(1, &[(8, 6)]));
        for listed in [true, false] {
            let cpu1: Vec<u64> = if listed { vec![pg(A, 8)] } else { vec![] };
            let (save, dir) = fake_save(if listed { "w7a" } else { "w7b" }, &[frame(vec![(A, f0)]), frame(vec![(B, base(2, &[]))]), frame(vec![(A, f2)])], &[okcpu(&[]), okcpu(&cpu1), okcpu(&[])]);
            let mut c = Carry::new(save).unwrap();
            let p1 = c.plan(1, &[none()]).unwrap();
            assert!(p1.write.is_empty() && p1.holes.is_empty(), "A is not listed in frame 1");
            let p2 = c.plan(2, &[none(), none()]).unwrap();
            if listed {
                assert_eq!(writes(&p2), vec![(pg(A, 8), 6)]);
                assert!(p2.holes.is_empty());
            } else {
                assert!(p2.write.is_empty());
                assert_eq!(p2.holes, vec![(CARRY_PAGE_CHANGED_UNLISTED, pg(A, 8))]);
            }
            done(dir);
        }
    }

    /// last(p) moves to m for a written page: the next frame's window starts there (G before it no longer counts, C from its own frame does).
    #[test]
    fn a_written_page_is_the_new_last_version_for_the_next_frame() {
        let (f0, f1, f2) = (base(1, &[]), base(1, &[(3, 9)]), base(1, &[(3, 9), (4, 2)]));
        let (save, dir) = fake_save("w8", &[frame(vec![(A, f0)]), frame(vec![(A, f1)]), frame(vec![(A, f2)])], &[okcpu(&[]), okcpu(&[pg(A, 3)]), okcpu(&[])]);
        let mut c = Carry::new(save).unwrap();
        let p1 = c.plan(1, &[none()]).unwrap();
        assert_eq!(writes(&p1), vec![(pg(A, 3), 9)]);
        // Frame 2: the window of page 3 starts at frame 1 (where it was put), whose CPU list names it: C, not G (the engine wrote it in frame 0, before
        // `last`), so it is written again with frame 2's bytes. Page 4 changed with no explanation: named. The other pages are equal: nothing.
        let p2 = c.plan(2, &[wrote(&[pg(A, 3)]), none()]).unwrap();
        assert_eq!(writes(&p2), vec![(pg(A, 3), 9)]);
        assert_eq!(p2.holes, vec![(CARRY_PAGE_CHANGED_UNLISTED, pg(A, 4))]);
        done(dir);
    }

    /// A G page keeps its window: a page the engine wrote in frame 0 and that the CPU writes in frame 2 is named at frame 2 (last(p) is still 0).
    #[test]
    fn an_engine_written_page_stays_g_for_a_later_cpu_write() {
        let (f0, f1, f2) = (base(1, &[]), base(1, &[]), base(1, &[(5, 3)]));
        let (save, dir) = fake_save("w9", &[frame(vec![(A, f0)]), frame(vec![(A, f1)]), frame(vec![(A, f2)])], &[okcpu(&[]), okcpu(&[]), okcpu(&[pg(A, 5)])]);
        let mut c = Carry::new(save).unwrap();
        let p1 = c.plan(1, &[wrote(&[pg(A, 5)])]).unwrap();
        assert!(p1.holes.is_empty() && p1.write.is_empty(), "not C and G at frame 1: native's result stands");
        let p2 = c.plan(2, &[wrote(&[pg(A, 5)]), none()]).unwrap();
        assert!(p2.write.is_empty());
        assert_eq!(p2.holes, vec![(CARRY_PAGE_GPU_WRITTEN, pg(A, 5))]);
        done(dir);
    }

    /// A cpuw list missing, or a take that failed, for a frame in the window: the session stops before the frame; a frame whose window holds
    /// only good lists plans.
    #[test]
    fn a_cpu_list_that_is_missing_or_incomplete_stops_the_carry() {
        let (f0, f1) = (base(1, &[]), base(2, &[]));
        let cases: [(&str, Vec<Option<(Vec<u64>, u32)>>); 3] = [("missing", vec![okcpu(&[]), None]), ("failed", vec![okcpu(&[]), Some((vec![], 2))]), ("earlier", vec![None, okcpu(&[])])];
        for (tag, cpuw) in cases {
            let (save, dir) = fake_save(&format!("w10{tag}"), &[frame(vec![(A, f0)]), frame(vec![(A, f1)])], &cpuw);
            let mut c = Carry::new(save).unwrap();
            let p = c.plan(1, &[none()]).unwrap();
            let stop = p.stop.clone().unwrap_or_else(|| panic!("{tag}: no stop"));
            assert_eq!(stop.name, STOP_CPU_PAGES_UNKNOWN, "{tag}");
            assert!(p.write.is_empty() && p.holes.is_empty() && p.map.is_empty());
            // apply refuses with the same stop and touches nothing.
            let host = replay_host(&c.save);
            let mem = FakeMem::default();
            let env = Env { mem: &mem, host: &host, held: &[], note: &|_, _| {}, device_wrote_calls: 0 };
            assert_eq!(c.apply(&p, &env).unwrap_err(), stop);
            assert!(mem.runs.lock().is_empty());
            done(dir);
        }
        // No frame needs the list when nothing held is listed (every block is new): no stop.
        let (save, dir) = fake_save("w10new", &[frame(vec![(A, f0)]), frame(vec![(B, f1)])], &[okcpu(&[]), None]);
        let mut c = Carry::new(save).unwrap();
        let p = c.plan(1, &[none()]).unwrap();
        assert_eq!((p.stop.is_none(), p.map.len()), (true, 1));
        done(dir);
    }

    /// Frames are planned in order and once; the engine's writes of every earlier frame are needed.
    #[test]
    fn planning_out_of_order_is_an_error() {
        let (f0, f1) = (base(1, &[]), base(1, &[]));
        let (save, dir) = fake_save("w11", &[frame(vec![(A, f0)]), frame(vec![(A, f1)]), frame(vec![(A, f1)])], &[okcpu(&[]), okcpu(&[]), okcpu(&[])]);
        let mut c = Carry::new(save).unwrap();
        assert!(c.plan(0, &[]).is_err() && c.plan(2, &[none(), none()]).is_err() && c.plan(1, &[]).is_err());
        assert!(c.plan(1, &[none()]).is_ok());
        assert!(c.plan(1, &[none()]).is_err(), "frame 1 was planned");
        assert!(c.plan(3, &[none(), none(), none()]).is_err(), "the save has 3 frames");
        assert!(c.plan(2, &[none(), none()]).is_ok());
        done(dir);
    }

    /// Command buffer words: written like C pages; over a G page they are not written and the page is counted.
    #[test]
    fn command_buffer_words_over_a_g_page_are_not_written_and_are_counted() {
        let f = base(1, &[]);
        let tr = rec_bytes(&[
            (0, trace::KIND_SUBMISSION_START, 0, vec![]),
            (0, trace::KIND_SUBMISSION_BUFFER, pg(A, 1) + 16, vec![0xAABB_CCDD, 2, 3]),
            (0, trace::KIND_INDIRECT_BUFFER, pg(A, 6) + 4092, vec![7, 8]),
        ]);
        let frames = [frame(vec![(A, f)]), FakeFrame { blocks: vec![(A, f)], trace: tr }];
        let (save, dir) = fake_save("w12", &frames, &[okcpu(&[]), okcpu(&[])]);
        let mut c = Carry::new(save.clone()).unwrap();
        // Page 6 was written by the engine: the second record's first word (page 6's last) is held back, its second word (page 7) is written.
        let p = c.plan(1, &[wrote(&[pg(A, 6)])]).unwrap();
        assert_eq!(p.stop, None);
        assert_eq!(p.words, vec![(pg(A, 1) + 16, [0xAABB_CCDDu32, 2, 3].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()), (pg(A, 7), 8u32.to_le_bytes().to_vec())]);
        assert_eq!(p.holes, vec![(CARRY_PAGE_GPU_WRITTEN, pg(A, 6))]);
        assert_eq!(p.counts[CARRY_PAGE_GPU_WRITTEN], 1);
        let host = replay_host(&save);
        let mem = FakeMem::with(&[(A, f)]);
        let env = Env { mem: &mem, host: &host, held: &[], note: &|_, _| {}, device_wrote_calls: 0 };
        c.apply(&p, &env).unwrap();
        assert_eq!(mem.read(pg(A, 1) + 16, 4), 0xAABB_CCDDu32.to_le_bytes().to_vec());
        assert_eq!(mem.read(pg(A, 6) + 4092, 4), vec![1u8; 4], "the G page keeps the engine's bytes");
        assert_eq!(mem.read(pg(A, 7), 4), 8u32.to_le_bytes().to_vec());
        // The host answers the page as named, for a read inside it.
        assert_eq!(host.save_hole(GuestRange { base: pg(A, 6) + 100, len: 4 }), Some(CARRY_PAGE_GPU_WRITTEN));
        assert_eq!(host.save_hole(GuestRange { base: pg(A, 5), len: 4 }), None);
        done(dir);
    }

    /// A label in the old packet is a control word in the next packet. A separate GPU word shares the page.
    fn mixed_command_case(case: &str) {
        use crate::gpu::native_frame::savefmt::{write_cpuw_pages, write_gpuw_ranges};
        let dir = temp_dir("mixed-command");
        let at = A + 64;
        let words = vec![0xc005_3c00, 0x13, B as u32, (B >> 32) as u32, 13, u32::MAX, 400];
        let bytes = words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>();
        let mut after = block(base(1, &[(0, 8)]));
        after[64..64 + bytes.len()].copy_from_slice(&bytes);
        if case == "mismatch" {
            after[64] ^= 1;
        }
        let mut cmds = vec![(0, trace::KIND_SUBMISSION_START, 0, vec![]), (0, trace::KIND_SUBMISSION_BUFFER, at, words.clone())];
        match case {
            "duplicate" => cmds.push(cmds[1].clone()),
            "alias" => cmds.push((0, trace::KIND_INDIRECT_BUFFER, at + 4, vec![words[1]])),
            "indirect" => cmds[1].1 = trace::KIND_INDIRECT_BUFFER,
            _ => {}
        }
        let interim = if case == "prior_indirect" { rec_bytes(&[(0, trace::KIND_INDIRECT_BUFFER, at, words)]) } else { rec_bytes(&[]) };
        let frames = [
            TestFrame { flip: 1, display: display(), trace: rec_bytes(&[]), blocks: vec![(A, block(base(1, &[])))] },
            TestFrame { flip: 2, display: display(), trace: interim, blocks: vec![(A, block(base(1, &[])))] },
            TestFrame { flip: 3, display: display(), trace: rec_bytes(&cmds), blocks: vec![(A, after)] },
        ];
        write(&dir, "mixed", &frames, Deflate::Zlib);
        let mut meta = std::fs::read_to_string(dir.join("meta.txt")).unwrap();
        for k in 0..3 {
            let cpu = if k == 1 && case != "no_middle" || k == 2 && case == "no_middle" { vec![A] } else { vec![] };
            write_cpuw_pages(&dir, k, &cpu).unwrap();
            meta.push_str(&format!("frame.{k}.cpuw=cpuw-{k}.pages pages={} failed_takes=0\n", cpu.len()));
            if k == 1 && case == "missing_gpu" {
                continue;
            }
            let start = if (case == "gpu" && k == 2) || (case == "prior_gpu" && k == 1) { at + 4 } else { B };
            write_gpuw_ranges(&dir, k, &[(start, start + 4)]).unwrap();
            meta.push_str(&format!("frame.{k}.gpuw=gpuw-{k}.ranges ranges=1 bytes=4\n"));
        }
        if case == "hole" {
            meta.push_str(&format!("hole.2.0=cmd_refetched_changed {at:x}\n"));
        }
        std::fs::write(dir.join("meta.txt"), meta).unwrap();
        let save = Arc::new(Save::open(&dir).unwrap());
        let host = replay_host(&save);
        host.set_recording(true);
        host.device_wrote(at + 4, at + 8);
        host.device_wrote(A + 512, A + 516);
        let w = Written::take(&host);
        let mut carry = Carry::new(save).unwrap();
        let first = carry.plan(1, std::slice::from_ref(&w)).unwrap();
        assert!(first.stop.is_none() && first.write.is_empty());
        let second = match case {
            "unknown" => unknown(),
            "late" => wrote(&[A]),
            _ => none(),
        };
        let p = carry.plan(2, &[w, second]).unwrap();
        assert_eq!(p.stop, None);
        assert_eq!(p.holes, vec![(CARRY_PAGE_GPU_WRITTEN, A)]);
        assert!(p.write.is_empty() && p.words.is_empty());
        let mem = FakeMem::with(&[(A, base(1, &[]))]);
        assert!(mem.write(at + 16, &11u32.to_le_bytes()));
        assert!(mem.write(A + 512, &42u32.to_le_bytes()));
        let old = mem.read(at, bytes.len());
        let held = if case == "held" { vec![(at, 4)] } else { vec![] };
        let env = Env { mem: &mem, host: &host, held: &held, note: &|_, _| {}, device_wrote_calls: 2 };
        let applied = carry.apply(&p, &env).unwrap();
        assert_eq!(applied.line.contains("restored_direct_spans 1"), case == "clean", "{case}");
        assert_eq!(mem.read(at, bytes.len()), if case == "clean" { bytes } else { old }, "{case}");
        assert_eq!(mem.read(A + 512, 4), 42u32.to_le_bytes().to_vec());
        assert_eq!(host.save_hole_besides(GuestRange { base: at, len: 4 }, "cmd_refetched_changed"), Some(CARRY_PAGE_GPU_WRITTEN));
        done(dir);
    }

    #[test]
    fn mixed_command_restores_only_the_unique_rebuilt_direct_span() {
        mixed_command_case("clean");
    }

    #[test]
    fn mixed_command_preserves_ambiguous_native_bytes() {
        for case in ["no_middle", "late", "unknown", "prior_indirect", "prior_gpu", "gpu", "missing_gpu", "alias", "indirect", "duplicate", "mismatch", "hole", "held"] {
            mixed_command_case(case);
        }
    }

    /// Words at an address no block maps stop the carry by the player's own name.
    #[test]
    fn command_buffer_words_in_no_saved_block_stop_the_carry() {
        let f = base(1, &[]);
        let tr = rec_bytes(&[(0, trace::KIND_SUBMISSION_BUFFER, 0x20_0000_0000, vec![1, 2])]);
        let (save, dir) = fake_save("w13", &[frame(vec![(A, f)]), FakeFrame { blocks: vec![(A, f)], trace: tr }], &[okcpu(&[]), okcpu(&[])]);
        let mut c = Carry::new(save).unwrap();
        let p = c.plan(1, &[none()]).unwrap();
        assert_eq!(p.stop.as_ref().map(|s| s.name), Some(STOP_CB_UNSAVED));
        done(dir);
    }

    /// apply: the CPU page is stored with frame m's bytes (and nothing else changes), the host answers the carry page holes inside the page and the
    /// frame's display, the names are counted once each, and a written page under a held surface is counted.
    #[test]
    fn apply_writes_the_cpu_pages_names_the_holes_and_counts_under_images() {
        let (f0, f1) = (base(1, &[]), base(1, &[(3, 9), (5, 8), (10, 6), (11, 6)]));
        let cpu1 = [pg(A, 3), pg(A, 5), pg(A, 11)];
        let (save, dir) = fake_save("w14", &[frame(vec![(A, f0)]), frame(vec![(A, f1)])], &[okcpu(&[]), okcpu(&cpu1)]);
        let mut c = Carry::new(save.clone()).unwrap();
        // Page 5 is C and G (the engine wrote it): named. Page 3 and 11 are written, 11 under a held surface. Page 10 changed unlisted.
        let p = c.plan(1, &[wrote(&[pg(A, 5)])]).unwrap();
        let host = replay_host(&save);
        let mem = FakeMem::with(&[(A, f0)]);
        let noted = Mutex::new(Vec::new());
        let note = |n: &'static str, k: u64| noted.lock().push((n, k));
        let held = [(pg(A, 11) + 0x800, 0x100u64), (pg(A, 14), 0x1000)];
        let env = Env { mem: &mem, host: &host, held: &held, note: &note, device_wrote_calls: 5 };
        let a = c.apply(&p, &env).unwrap();
        assert_eq!((a.pages_written, a.blocks_mapped), (2, 0));
        let mut want = block(f0);
        want[3 * 4096..4 * 4096].fill(9);
        want[11 * 4096..12 * 4096].fill(6);
        assert_eq!(mem.read(A, 65536), want, "pages 3 and 11 hold frame 1's bytes; 5 (named) and 10 (named) keep what was there");
        assert_eq!(*noted.lock(), vec![(CPU_WRITE_UNDER_IMAGE, 1), (CARRY_PAGE_CHANGED_UNLISTED, 1), (CARRY_PAGE_GPU_WRITTEN, 1)]);
        assert!(a.line.contains(" pages_written 2 blocks_mapped 0 holes carry_cpu_write_under_image 1 carry_page_changed_unlisted 1 carry_page_gpu_written 1 device_wrote_calls 5"), "{}", a.line);
        assert_eq!(host.frame(), 1);
        assert_eq!(host.save_hole(GuestRange { base: pg(A, 5) + 0xFFC, len: 4 }), Some(CARRY_PAGE_GPU_WRITTEN));
        assert_eq!(host.save_hole(GuestRange { base: pg(A, 10), len: 8 }), Some(CARRY_PAGE_CHANGED_UNLISTED));
        assert_eq!(host.save_hole_at(pg(A, 5)), Some(CARRY_PAGE_GPU_WRITTEN));
        assert_eq!(host.display(0).unwrap().address, 0x4_2000_0000);
        // (The same names answer through the saved arena's own table.)
        let table: Vec<(String, u64)> = plan_table(&p);
        assert_eq!(save_hole_of(&table, GuestRange { base: pg(A, 5) + 4, len: 4 }), Some(CARRY_PAGE_GPU_WRITTEN));
        // A mapping the guest memory refuses stops the carry by name.
        let (f0, f1) = (base(1, &[]), base(2, &[]));
        let (save2, dir2) = fake_save("w14b", &[frame(vec![(A, f0)]), frame(vec![(B, f1)])], &[okcpu(&[]), okcpu(&[])]);
        let mut c2 = Carry::new(save2.clone()).unwrap();
        let p2 = c2.plan(1, &[none()]).unwrap();
        let host2 = replay_host(&save2);
        let refusing = FakeMem { refuse_map: true, ..FakeMem::default() };
        let env2 = Env { mem: &refusing, host: &host2, held: &[], note: &|_, _| {}, device_wrote_calls: 0 };
        assert_eq!(c2.apply(&p2, &env2).unwrap_err().name, STOP_GUEST_MEMORY);
        assert!(!mem.mapped(B));
        done(dir);
        done(dir2);
    }

    fn plan_table(p: &Plan) -> Vec<(String, u64)> {
        p.holes.iter().map(|&(n, a)| (n.to_string(), a)).collect()
    }

    /// A save that has one frame has nothing to carry; frame lists and cpuw lists are read once (the carry holds them).
    #[test]
    fn a_one_frame_save_has_no_boundary() {
        let (save, dir) = fake_save("w15", &[frame(vec![(A, base(1, &[]))])], &[okcpu(&[])]);
        let mut c = Carry::new(save).unwrap();
        assert_eq!(c.frames(), 1);
        assert!(c.cpu_pages_known(0) && !c.cpu_pages_known(1));
        assert!(c.plan(1, &[none()]).is_err());
        done(dir);
    }
}
