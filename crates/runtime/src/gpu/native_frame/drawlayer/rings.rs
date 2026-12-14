//! The per-thread rings of draw records, the loader counters and the one capped line per flip.
//!
//! A title thread appends its own draws to its own ring (one lock per draw, never contended while the draw lane is
//! not draining). The draw lane drains every ring at a flip (`drain_draws`). A ring keeps its newest `DRAW_CAP` draws
//! and counts the ones it dropped; nothing here waits for the reader.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;

use super::sites::{SITES, SITE_COUNT};
use super::state::{field_names, ClearEvent, DrawRecord};

/// Records one thread's ring keeps. At about 700 bytes a record, a ring is under 1 MiB, and only threads that draw have one.
pub(crate) const DRAW_CAP: usize = 1024;
/// Descriptor copies one thread's ring keeps.
pub(crate) const COPY_CAP: usize = 512;
/// Clears one thread's ring keeps.
pub(crate) const CLEAR_CAP: usize = 256;
/// Lines the drawlayer prints in a boot.
pub(crate) const LINE_CAP: u32 = 600;

/// One 32-byte image descriptor the title copied into a material block (`+a82534`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DescriptorCopy {
    pub thread: u32,
    pub flip: u64,
    /// The texture object the descriptor came from.
    pub texture: u64,
    /// Where the descriptor goes in the material block (`rax + rsi * 4`).
    pub destination: u64,
    pub words: [u32; 8],
}

/// One clear the title stated (`+9133f0`), in the order the thread stated it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ClearRecord {
    pub thread: u32,
    pub flip: u64,
    pub encoder: u64,
    pub command_buffer: u64,
    pub event: ClearEvent,
}

/// A sampler the title built (the constructor `+902550` has 45 call sites; each stores its two returned qwords): the words
/// and where the title stores them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SamplerWords {
    /// The table the words are stored into (the site's base register): the words go to `table + offset` and
    /// `table + offset + 8`.
    pub table: u64,
    pub offset: u32,
    /// The `SITES` index of the store that saw them.
    pub site: u16,
    pub words: [u64; 2],
}

impl SamplerWords {
    /// The address of the first word.
    pub(crate) fn destination(&self) -> u64 {
        self.table.wrapping_add(u64::from(self.offset))
    }
}

struct Inner {
    draws: VecDeque<DrawRecord>,
    copies: VecDeque<DescriptorCopy>,
    clears: VecDeque<ClearRecord>,
    dropped_draws: u64,
    dropped_copies: u64,
}

pub(crate) struct ThreadRing {
    inner: Mutex<Inner>,
}

impl ThreadRing {
    pub(crate) fn new() -> ThreadRing {
        ThreadRing {
            inner: Mutex::new(Inner {
                draws: VecDeque::new(),
                copies: VecDeque::new(),
                clears: VecDeque::new(),
                dropped_draws: 0,
                dropped_copies: 0,
            }),
        }
    }

    /// Appends a record. Returns true when the ring was full and its oldest record went.
    pub(crate) fn push_draw(&self, record: DrawRecord) -> bool {
        let mut inner = self.inner.lock();
        let full = inner.draws.len() >= DRAW_CAP;
        if full {
            inner.draws.pop_front();
            inner.dropped_draws += 1;
        }
        inner.draws.push_back(record);
        full
    }

    pub(crate) fn push_copy(&self, copy: DescriptorCopy) {
        let mut inner = self.inner.lock();
        if inner.copies.len() >= COPY_CAP {
            inner.copies.pop_front();
            inner.dropped_copies += 1;
        }
        inner.copies.push_back(copy);
    }

    pub(crate) fn push_clear(&self, clear: ClearRecord) {
        let mut inner = self.inner.lock();
        if inner.clears.len() >= CLEAR_CAP {
            inner.clears.pop_front();
        }
        inner.clears.push_back(clear);
    }

    /// Moves every clear the ring holds into `out`.
    pub(crate) fn take_clears(&self, out: &mut Vec<ClearRecord>) {
        let mut inner = self.inner.lock();
        out.extend(inner.clears.drain(..));
    }

    /// Moves everything the ring holds into `draws` and `copies`.
    pub(crate) fn take(&self, draws: &mut Vec<DrawRecord>, copies: &mut Vec<DescriptorCopy>) {
        let mut inner = self.inner.lock();
        draws.extend(inner.draws.drain(..));
        copies.extend(inner.copies.drain(..));
    }

    pub(crate) fn dropped(&self) -> (u64, u64) {
        let inner = self.inner.lock();
        (inner.dropped_draws, inner.dropped_copies)
    }

    pub(crate) fn held(&self) -> (usize, usize) {
        let inner = self.inner.lock();
        (inner.draws.len(), inner.copies.len())
    }
}

static RINGS: Mutex<Vec<Arc<ThreadRing>>> = Mutex::new(Vec::new());

/// A new ring for the calling thread, kept by the registry so the draw lane can drain it.
pub(crate) fn register() -> Arc<ThreadRing> {
    let ring = Arc::new(ThreadRing::new());
    RINGS.lock().push(Arc::clone(&ring));
    ring
}

/// Takes every held draw record of every thread, oldest draw number first, into `out`. Returns how many it added.
pub(crate) fn drain_draws(out: &mut Vec<DrawRecord>) -> usize {
    let start = out.len();
    let mut copies = Vec::new();
    for ring in RINGS.lock().iter() {
        ring.take(out, &mut copies);
    }
    out[start..].sort_by_key(|record| record.order);
    out.len() - start
}

/// Takes every held descriptor copy of every thread into `out`. Returns how many it added.
pub(crate) fn drain_descriptor_copies(out: &mut Vec<DescriptorCopy>) -> usize {
    let start = out.len();
    let mut draws = Vec::new();
    for ring in RINGS.lock().iter() {
        ring.take(&mut draws, out);
    }
    out.len() - start
}

/// Takes every held clear of every thread into `out`, oldest first by flip then thread. Returns how many it added.
pub(crate) fn drain_clears(out: &mut Vec<ClearRecord>) -> usize {
    let start = out.len();
    for ring in RINGS.lock().iter() {
        ring.take_clears(out);
    }
    out[start..].sort_by_key(|clear| (clear.flip, clear.thread));
    out.len() - start
}

/// Draws dropped by full rings, summed over every thread.
pub(crate) fn dropped_draws() -> u64 {
    RINGS.lock().iter().map(|ring| ring.dropped().0).sum()
}

static DRAW_NUMBER: AtomicU64 = AtomicU64::new(0);

/// The next draw number (all threads).
pub(crate) fn next_order() -> u64 {
    DRAW_NUMBER.fetch_add(1, Relaxed)
}

/// The loader's counts (counts only: no title memory is kept).
pub(crate) struct Loader {
    pub factory: AtomicU64,
    pub ready: AtomicU64,
    pub not_ready: AtomicU64,
    pub freed: AtomicU64,
    pub freed_with_payload: AtomicU64,
    pub descriptor_copies: AtomicU64,
    pub samplers: AtomicU64,
}

pub(crate) static LOADER: Loader = Loader {
    factory: AtomicU64::new(0),
    ready: AtomicU64::new(0),
    not_ready: AtomicU64::new(0),
    freed: AtomicU64::new(0),
    freed_with_payload: AtomicU64::new(0),
    descriptor_copies: AtomicU64::new(0),
    samplers: AtomicU64::new(0),
};

impl Loader {
    fn total(&self) -> u64 {
        [&self.factory, &self.ready, &self.not_ready, &self.freed, &self.descriptor_copies, &self.samplers]
            .iter()
            .map(|counter| counter.load(Relaxed))
            .sum()
    }

    pub(crate) fn text(&self) -> String {
        format!(
            "NFRAME LIVE drawlayer loader factory={} ready={} not_ready={} freed={} freed_with_payload={} descriptor_copies={} samplers={}",
            self.factory.load(Relaxed), self.ready.load(Relaxed), self.not_ready.load(Relaxed), self.freed.load(Relaxed),
            self.freed_with_payload.load(Relaxed), self.descriptor_copies.load(Relaxed), self.samplers.load(Relaxed),
        )
    }
}

static SAMPLER_EVENTS: Mutex<Vec<SamplerWords>> = Mutex::new(Vec::new());
const SAMPLER_CAP: usize = 128;

pub(crate) fn note_sampler(event: SamplerWords) {
    LOADER.samplers.fetch_add(1, Relaxed);
    let mut events = SAMPLER_EVENTS.lock();
    if events.len() < SAMPLER_CAP {
        events.push(event);
    }
}

/// The sampler words the title built (the first `SAMPLER_CAP`).
pub(crate) fn samplers() -> Vec<SamplerWords> {
    SAMPLER_EVENTS.lock().clone()
}

// ---------------------------------------------------------------- the line per flip

static DRAWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static COMPLETE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static MISSING: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
/// Hits of every site, per flip parity (what the hooks saw, draw or not).
static SITE_HITS: [[AtomicU64; SITE_COUNT]; 2] = [const { [const { AtomicU64::new(0) }; SITE_COUNT] }; 2];
static SITE_LINES: AtomicU32 = AtomicU32::new(0);
static LAST_FLIP: AtomicU64 = AtomicU64::new(u64::MAX);
static LINES: AtomicU32 = AtomicU32::new(0);
static LOADER_PRINTED: AtomicU64 = AtomicU64::new(0);
static PRESETS_PRINTED: AtomicU64 = AtomicU64::new(0);

/// The line for one flip: the draws the hooks saw, how many had every needed piece of state, and the pieces any draw
/// lacked.
pub(crate) fn line_text(draws: u64, complete: u64, missing: u32, flip: u64, dropped: u64) -> String {
    format!(
        "NFRAME LIVE drawlayer draws={draws} complete={complete} missing={} flip={flip} dropped={dropped}",
        field_names(missing)
    )
}

/// Counts one hit of site `index` for the sites line. The same relaxed add every hook pays.
pub(crate) fn note_site(flip: u64, index: usize) {
    roll(flip);
    if let Some(counter) = SITE_HITS[(flip & 1) as usize].get(index) {
        counter.fetch_add(1, Relaxed);
    }
}

/// The sites line of one flip: `<hook>@<rva>=<hits>` for every site that was hit, in table order.
pub(crate) fn sites_text(flip: u64, hits: &[u64]) -> String {
    let mut text = format!("NFRAME LIVE drawlayer sites flip={flip}");
    let mut any = false;
    for (site, &count) in SITES.iter().zip(hits) {
        if count != 0 {
            text.push_str(&format!("{}{:?}@{:x}={count}", if any { "," } else { " " }, site.hook, site.rva));
            any = true;
        }
    }
    if !any {
        text.push_str(" none");
    }
    text
}

/// Counts one draw for the flip line. The first draw of a new flip prints the line of the flip before it, when the line
/// is on (`DS_LIVE_DRAWLAYER=1`).
pub(crate) fn note_draw(flip: u64, missing: u32) {
    roll(flip);
    let slot = (flip & 1) as usize;
    DRAWS[slot].fetch_add(1, Relaxed);
    if missing == 0 {
        COMPLETE[slot].fetch_add(1, Relaxed);
    }
    MISSING[slot].fetch_or(missing, Relaxed);
}

fn roll(flip: u64) {
    let last = LAST_FLIP.load(Relaxed);
    if last == flip {
        return;
    }
    if LAST_FLIP.compare_exchange(last, flip, Relaxed, Relaxed).is_ok() && last != u64::MAX {
        emit(last);
    }
}

fn emit(flip: u64) {
    let slot = (flip & 1) as usize;
    let draws = DRAWS[slot].swap(0, Relaxed);
    let complete = COMPLETE[slot].swap(0, Relaxed);
    let missing = MISSING[slot].swap(0, Relaxed);
    let hits: Vec<u64> = SITE_HITS[slot].iter().map(|counter| counter.swap(0, Relaxed)).collect();
    if (draws == 0 && hits.iter().all(|&count| count == 0)) || !super::requested() {
        return;
    }
    if LINES.fetch_add(1, Relaxed) >= LINE_CAP {
        return;
    }
    if draws != 0 {
        crate::info!("{}", line_text(draws, complete, missing, flip, dropped_draws()));
    }
    if SITE_LINES.fetch_add(1, Relaxed) < LINE_CAP {
        crate::info!("{}", sites_text(flip, &hits));
    }
    // The feed (unit FW): the join's counters and the register answers since the last line.
    let delta = super::feed::delta();
    let (answered, unanswered) = super::answer::take_delta();
    if delta.iter().any(|&count| count != 0) || answered != "-" || unanswered != "-" {
        crate::info!("{}", super::feed::line_text(flip, &delta, &answered, &unanswered));
    }
    let total = LOADER.total();
    if LOADER_PRINTED.swap(total, Relaxed) != total {
        crate::info!("{}", LOADER.text());
    }
    let presets = super::presets::stats();
    if PRESETS_PRINTED.swap(presets.total(), Relaxed) != presets.total() {
        crate::info!("{}", presets.text());
    }
}
