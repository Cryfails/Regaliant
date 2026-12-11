//! Native's own write tracking of guest memory regions (its textures, `tex`), when native runs on
//! its own (`super::own`, NATIVE-DESIGN.md 7o): main's (`gpu::track` and its copy cache,
//! `gpu::precache`) is not used then. A region turns written by:
//! - the guest write watch's marks: every take of them through `take` (the textures' checks, the
//!   mirror's looks, `ww`) tells the regions on the pages it took, the taker's own region apart
//!   (a take resets the OS's marks, so the others would not see those pages again);
//! - the memory system's announcements (`crate::memhooks`): file reads, decompression and saves
//!   written into guest memory by the host (`host_write`), mapping and protection changes
//!   (`remapped`);
//! - the executor's write-backs landed in guest memory (`landed`: the gathers' stores into
//!   imported memory leave no write-watch mark).
//!
//! A region keeps the ranges written since its last `take_dirty`, up to `MAX_PARTS`, then the
//! whole region. A take another thread made just before a check may tell the check's region only
//! after the check read it: the region then stays written and its next check reads those parts.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

const PAGE: u64 = 4096;
/// The regions are indexed by the MiBs they cover.
const BUCKET_SHIFT: u32 = 20;
/// Written ranges kept a region before it counts as written all over.
const MAX_PARTS: usize = 64;

struct Region {
    base: u64,
    size: u64,
    dirty: bool,
    whole: bool,
    parts: Vec<(u64, u64)>,
}

impl Region {
    fn mark(&mut self, part: Option<(u64, u64)>) {
        self.dirty = true;
        match part {
            Some(p) if !self.whole && self.parts.len() < MAX_PARTS => self.parts.push(p),
            _ => {
                self.whole = true;
                self.parts.clear();
            }
        }
    }
}

#[derive(Default)]
struct Track {
    regions: Vec<Option<Region>>,
    free: Vec<u32>,
    buckets: HashMap<u64, Vec<u32>>,
}

impl Track {
    /// Calls `f` on every region overlapping [base, base+len) once.
    fn each_overlapping(&mut self, base: u64, len: u64, mut f: impl FnMut(u32, &mut Region)) {
        if len == 0 || self.buckets.is_empty() {
            return;
        }
        let end = base.saturating_add(len);
        let (b0, b1) = (base >> BUCKET_SHIFT, (end - 1) >> BUCKET_SHIFT);
        let mut seen: Vec<u32> = Vec::new();
        for b in b0..=b1 {
            let Some(ids) = self.buckets.get(&b) else { continue };
            for &id in ids {
                if seen.contains(&id) {
                    continue;
                }
                seen.push(id);
                if let Some(Some(r)) = self.regions.get_mut(id as usize) {
                    if r.base < end && base < r.base + r.size {
                        f(id, r);
                    }
                }
            }
        }
    }
}

static TRACK: Mutex<Option<Track>> = Mutex::new(None);

/// Counts since boot: [regions made, takes of marks, pages they took, regions told by takes,
/// host writes, mapping changes, landed ranges, regions the last three marked].
static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

fn add(i: usize, n: u64) {
    STATS[i].fetch_add(n, Ordering::Relaxed);
}

/// Watches guest [base, base+size): its id.
pub fn watch(base: u64, size: u64) -> Option<u32> {
    if size == 0 {
        return None;
    }
    let mut g = TRACK.lock();
    let t = g.get_or_insert_with(Track::default);
    let r = Region { base, size, dirty: false, whole: false, parts: Vec::new() };
    let id = match t.free.pop() {
        Some(id) => {
            t.regions[id as usize] = Some(r);
            id
        }
        None => {
            t.regions.push(Some(r));
            (t.regions.len() - 1) as u32
        }
    };
    for b in base >> BUCKET_SHIFT..=(base + size - 1) >> BUCKET_SHIFT {
        t.buckets.entry(b).or_default().push(id);
    }
    add(0, 1);
    Some(id)
}

/// Forgets a region.
pub fn unwatch(id: u32) {
    let mut g = TRACK.lock();
    let Some(t) = g.as_mut() else { return };
    let Some(r) = t.regions.get_mut(id as usize).and_then(|r| r.take()) else { return };
    for b in r.base >> BUCKET_SHIFT..=(r.base + r.size - 1) >> BUCKET_SHIFT {
        if let Some(ids) = t.buckets.get_mut(&b) {
            ids.retain(|&x| x != id);
            if ids.is_empty() {
                t.buckets.remove(&b);
            }
        }
    }
    t.free.push(id);
}

/// Pages a caller took for region `id` and leaves to its next check (the texture audit's take
/// after its check): marked on the region again.
pub fn mark_region(id: u32, pages: &[u64]) {
    let mut g = TRACK.lock();
    let Some(r) = g.as_mut().and_then(|t| t.regions.get_mut(id as usize)).and_then(|r| r.as_mut()) else { return };
    for &p in pages {
        r.mark(Some((p, PAGE)));
    }
}

/// What was written in the region since the last call (None: nothing; Some(None): unknown parts,
/// read it all), its marks cleared.
pub fn take_dirty(id: u32) -> Option<Option<Vec<(u64, u64)>>> {
    let mut g = TRACK.lock();
    let r = g.as_mut()?.regions.get_mut(id as usize)?.as_mut()?;
    if !r.dirty {
        return None;
    }
    r.dirty = false;
    let whole = std::mem::replace(&mut r.whole, false);
    let parts = std::mem::take(&mut r.parts);
    Some((!whole).then_some(parts))
}

/// The pages of guest [base, base+size) the CPU wrote since their write-watch marks were last
/// taken, into `out` (None: the write watch cannot tell, treat it all as written); the regions on
/// them but `except` (the taker's) told. `who`: the caller (`mem::WW_WHO_NAMES`; statistics).
pub fn take(base: u64, size: u64, out: &mut Vec<u64>, except: Option<u32>, who: usize) -> Option<()> {
    let first = out.len();
    let r = crate::mem::take_written(base, size, out, who);
    add(1, 1);
    match r {
        Some(()) => {
            if out.len() > first {
                add(2, (out.len() - first) as u64);
                cpu_pages(&out[first..], except);
            }
        }
        None => {
            super::ww::zero_clear(base, size, super::ww::ZC_UNTOLD);
            mark(base, size, except, 3)
        }
    }
    r
}

/// Pages a take found written: the regions on them but `except` marked.
fn cpu_pages(pages: &[u64], except: Option<u32>) {
    let mut g = TRACK.lock();
    let Some(t) = g.as_mut() else { return };
    if t.buckets.is_empty() {
        return;
    }
    let mut told = 0u64;
    // (Runs of consecutive pages as one range: a take's pages come sorted.)
    let mut i = 0;
    while i < pages.len() {
        let mut j = i + 1;
        while j < pages.len() && pages[j] == pages[j - 1] + PAGE {
            j += 1;
        }
        let (a, n) = (pages[i], (j - i) as u64 * PAGE);
        t.each_overlapping(a, n, |id, r| {
            if Some(id) != except {
                r.mark(Some((a, n)));
                told += 1;
            }
        });
        i = j;
    }
    add(3, told);
}

/// Marks the regions overlapping [base, base+len) but `except` written there (stat `i`).
fn mark(base: u64, len: u64, except: Option<u32>, i: usize) {
    let mut g = TRACK.lock();
    let Some(t) = g.as_mut() else { return };
    let mut n = 0u64;
    t.each_overlapping(base, len, |id, r| {
        if Some(id) != except {
            r.mark(Some((base, len)));
            n += 1;
        }
    });
    add(i, n);
}

/// The host writes guest [base, base+len) (a file read, decompression, a save; `memhooks`): the
/// regions there are written. Before the write and again after it (`host_write_end`): a check
/// between the two reads the first bytes only.
pub fn host_write(base: u64, len: u64) {
    add(4, 1);
    mark(base, len, None, 7);
}

pub fn host_write_end(base: u64, len: u64) {
    mark(base, len, None, 7);
}

/// The mapping or protection of guest [base, base+len) changed (`memhooks`).
pub fn remapped(base: u64, len: u64) {
    add(5, 1);
    mark(base, len, None, 7);
}

/// The executor's write-backs of [base, base+len) are in guest memory.
pub fn landed(base: u64, len: u64) {
    super::ww::zero_clear(base, len, super::ww::ZC_LANDED);
    add(6, 1);
    mark(base, len, None, 7);
}

/// One line for the window's report.
pub fn line() -> String {
    let s = |i: usize| STATS[i].load(Ordering::Relaxed);
    let live = TRACK.lock().as_ref().map_or(0, |t| t.regions.iter().flatten().count());
    format!(
        "{live} regions watched ({} made); {} takes of the write watch's marks ({} pages, {} regions told), {} host writes, {} mapping changes, {} write-back ranges landed ({} regions marked by the last three)",
        s(0),
        s(1),
        s(2),
        s(3),
        s(4),
        s(5),
        s(6),
        s(7)
    )
}
