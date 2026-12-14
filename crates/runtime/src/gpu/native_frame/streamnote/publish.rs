//! The title's completed texture chunks as resource-entry facts of the native frame (portload79: `TEXTURE_CHUNK` reached the native
//! engine only as a freshness event; the old core's `images::stream_chunk_done` was its one consumer and ran under the native reader).
//!
//! A native PC engine takes a texture upload as an explicit event from the game's streaming code. The hook (`engine::tex_chunk_hook`,
//! `CTexture::SetCurrentStreamingChunk` after its copy) names a guest range whose bytes are final. With the native reader selected the
//! engine records it here as a [`Publication`]:
//! * the range and the texture's memory base (`[texture+0x98]`),
//! * the event number of the freshness table before the chunk's event was raised (the event itself is `copyfresh`'s, raised by
//!   `streamnote::chunk_span_into` exactly once),
//! * the direct memory that held the bytes then: `mem::direct_backing_runs` under one map lock at the generation read just before,
//!   every run's lifetime and exposure. A range not wholly covered by direct runs, or a map that changed during the read, has no
//!   snapshot: its lifetime is unproven and the publication is never taken as current.
//!
//! The first descriptor use after the publication claims it (`images/fresh.rs`): a use that makes the texture's image (no surface held at
//! the texture's base), or a held pure copy an event named since its stamp (retired; the use makes it again). The claim re-checks
//! every run with `mem::direct_backings_current` (one lock): all current, the image is made from the chunk's own completed bytes
//! (`use_current`, a data-access fact: it does not say the upload was recorded, that the GPU finished it or that it was presented);
//! any run released or reused, the bytes there are no longer the chunk's (`use_lifetime_stale`); no snapshot, `use_unproven`. A claimed
//! publication is removed, so one publication serves at most one use (no second callback, no readiness carried past its use).
//!
//! Nothing here supplies a format or dimensions: those come from the descriptor that binds the bytes. Nothing invents bytes: the image is
//! made by the normal creation path from guest memory. A publication no use claims stays pending (counted) until the same range is
//! published again (`superseded`) or the bounded ledger drops its oldest (`dropped`).
//!
//! Cost: per chunk one map lock for the snapshot and one ledger lock; per first creation of a texture one ledger lock and one hash
//! lookup (none when the ledger is empty); per stale use one ledger lock and a scan of the publications newer than the stamp.

use crate::mem::{BackingRun, DirectBacking};
use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

/// Publications held at most; past it the oldest goes (counted, never served).
pub const LIMIT: usize = 4096;

/// One completed chunk the title's streaming code published.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Publication {
    /// The texture's memory base (`[texture+0x98]`).
    pub texture: u64,
    pub start: u64,
    pub len: u64,
    /// The freshness table's event number before the chunk's event: the chunk's event is numbered above it.
    pub before: u64,
    /// The direct memory under `[start, start + len)` at publication, in address order; `None` when no snapshot proves it.
    pub backing: Option<Vec<DirectBacking>>,
    /// Whether `before` is the exact event number before the chunk's own event ([`Publications::settle`]). A publication is entered
    /// before its event is raised (so a use that sees the event always finds it), and is settled after, once the event's number is
    /// read back from the table's log. Unsettled, its order against a copy's stamp is unproven: any stale copy over it claims it.
    pub settled: bool,
}

/// What one claim found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Claim {
    /// Publications whose memory kept its lifetime: the use reads the chunk's completed bytes.
    pub current: u64,
    /// Publications whose memory was released or reused since: not the chunk's bytes any more.
    pub lifetime_stale: u64,
    /// Publications with no lifetime snapshot.
    pub unproven: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub published: u64,
    pub backing_unknown: u64,
    pub use_current: u64,
    pub use_lifetime_stale: u64,
    pub use_unproven: u64,
    pub superseded: u64,
    pub dropped: u64,
    /// Surfaces holding GPU-made contents kept at a flip: every event over them predates their stamp (`images/fresh.rs`).
    pub gpu_newer_kept: u64,
    /// Publications whose event number was read back from the table's log (exact order against the stamps).
    pub order_settled: u64,
    /// Publications whose event number could not be named (log lost, or the range appeared twice): left unsettled.
    pub order_unproven: u64,
    /// Publications claimed by memory at the first judgement of a held copy ([`Publications::claim_held`]).
    pub held_claims: u64,
}

#[derive(Default)]
struct Inner {
    /// By `(before, serial)`: oldest first.
    by_event: BTreeMap<(u64, u64), Publication>,
    /// Keys of the publications not yet settled.
    unsettled: Vec<(u64, u64)>,
    by_texture: HashMap<u64, Vec<(u64, u64)>>,
    by_range: HashMap<(u64, u64), (u64, u64)>,
    serial: u64,
    n: Counts,
}

impl Inner {
    fn remove(&mut self, key: (u64, u64)) -> Option<Publication> {
        let p = self.by_event.remove(&key)?;
        self.unsettled.retain(|k| *k != key);
        if let Some(keys) = self.by_texture.get_mut(&p.texture) {
            keys.retain(|k| *k != key);
            if keys.is_empty() {
                self.by_texture.remove(&p.texture);
            }
        }
        if self.by_range.get(&(p.start, p.len)) == Some(&key) {
            self.by_range.remove(&(p.start, p.len));
        }
        Some(p)
    }

    fn judge(&mut self, keys: Vec<(u64, u64)>, current: &dyn Fn(&[DirectBacking]) -> Vec<bool>) -> Claim {
        let taken: Vec<Publication> = keys.into_iter().filter_map(|k| self.remove(k)).collect();
        let mut claim = Claim::default();
        let all: Vec<DirectBacking> = taken.iter().filter_map(|p| p.backing.as_deref()).flatten().copied().collect();
        let live = if all.is_empty() { Vec::new() } else { current(&all) };
        let mut at = 0;
        for p in &taken {
            match &p.backing {
                None => claim.unproven += 1,
                Some(runs) => {
                    let ok = live.get(at..at + runs.len()).is_some_and(|v| v.len() == runs.len() && v.iter().all(|c| *c));
                    at += runs.len();
                    if ok {
                        claim.current += 1;
                    } else {
                        claim.lifetime_stale += 1;
                    }
                }
            }
        }
        self.n.use_current += claim.current;
        self.n.use_lifetime_stale += claim.lifetime_stale;
        self.n.use_unproven += claim.unproven;
        claim
    }
}

/// The ledger of publications no use has claimed yet.
#[derive(Default)]
pub struct Publications {
    inner: Mutex<Inner>,
}

impl Publications {
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The chunk `[start, start + len)` of the texture at `texture` holds its final bytes; `before` is the freshness table's event
    /// number read before its event; `backing` the snapshot ([`snapshot`]). An earlier unclaimed publication of the same range is
    /// superseded (the newer bytes are the chunk's).
    pub(crate) fn publish(&self, texture: u64, start: u64, len: u64, before: u64, backing: Option<Vec<DirectBacking>>) {
        self.put(texture, start, len, before, backing, true);
    }

    /// [`Publications::publish`] entered BEFORE the chunk's event is raised, `before` read just ahead of it: the order against a stamp is
    /// not exact until [`Publications::settle`]. A chunk of no bytes raises no event and is not entered.
    pub(crate) fn publish_unsettled(&self, texture: u64, start: u64, len: u64, before: u64, backing: Option<Vec<DirectBacking>>) {
        if len != 0 {
            self.put(texture, start, len, before, backing, false);
        }
    }

    /// The chunk's event was raised and is numbered `event` in the table's log (`None`: it could not be named). The publication this
    /// call entered (its `before`) takes the exact number: its event is above exactly the stamps below `event`. Nothing if a use
    /// already claimed it or a newer publication of the range replaced it.
    pub(crate) fn settle(&self, start: u64, len: u64, before: u64, event: Option<u64>) {
        let mut g = self.lock();
        let Some(key) = g.by_range.get(&(start, len)).copied() else { return };
        if key.0 != before || !g.by_event.get(&key).is_some_and(|p| !p.settled) {
            return;
        }
        let Some(event) = event.filter(|e| *e > before) else {
            g.n.order_unproven += 1;
            return;
        };
        let Some(mut p) = g.remove(key) else { return };
        p.before = event - 1;
        p.settled = true;
        let key = (p.before, key.1);
        g.by_texture.entry(p.texture).or_default().push(key);
        g.by_range.insert((p.start, p.len), key);
        g.by_event.insert(key, p);
        g.n.order_settled += 1;
    }

    fn put(&self, texture: u64, start: u64, len: u64, before: u64, backing: Option<Vec<DirectBacking>>, settled: bool) {
        let mut g = self.lock();
        g.n.published += 1;
        g.n.backing_unknown += u64::from(backing.is_none());
        if let Some(old) = g.by_range.get(&(start, len)).copied() {
            g.remove(old);
            g.n.superseded += 1;
        }
        while g.by_event.len() >= LIMIT {
            let Some(&oldest) = g.by_event.keys().next() else { break };
            g.remove(oldest);
            g.n.dropped += 1;
        }
        g.serial += 1;
        let key = (before, g.serial);
        g.by_event.insert(key, Publication { texture, start, len, before, backing, settled });
        if !settled {
            g.unsettled.push(key);
        }
        g.by_texture.entry(texture).or_default().push(key);
        g.by_range.insert((start, len), key);
    }

    /// The first descriptor use of the texture at `base` makes its image (none is held there): every publication of that texture is
    /// claimed by it. Nothing when the ledger is empty.
    pub(crate) fn claim_first(&self, base: u64, current: &dyn Fn(&[DirectBacking]) -> Vec<bool>) -> Claim {
        let mut g = self.lock();
        let Some(keys) = g.by_texture.get(&base).cloned() else { return Claim::default() };
        g.judge(keys, current)
    }

    /// A held copy made at `stamp` over `ranges` (`(start, len)`) is made again at this use: the publications over its memory whose event
    /// came after the stamp are claimed by it. One published before the stamp is already in the copy and is not this use's.
    pub(crate) fn claim_since(&self, ranges: &[(u64, u64)], stamp: u64, current: &dyn Fn(&[DirectBacking]) -> Vec<bool>) -> Claim {
        let mut g = self.lock();
        if g.by_event.is_empty() {
            return Claim::default();
        }
        let meets = |p: &Publication| meets(ranges, p);
        // `before >= stamp`: the chunk's event (numbered above `before`) is above the stamp.
        let mut keys: Vec<(u64, u64)> = g.by_event.range((stamp, 0)..).filter(|(_, p)| meets(p)).map(|(k, _)| *k).collect();
        // An unsettled one numbered below the stamp may still have its event above it (the stamp fell between the `before` read and the
        // event): the stale copy over it claims it rather than leave it stranded.
        keys.extend(g.unsettled.iter().filter(|k| k.0 < stamp && g.by_event.get(*k).is_some_and(|p| meets(p))).copied());
        g.judge(keys, current)
    }

    /// A held copy made at `stamp` over `ranges` was judged and kept: the publications over its memory numbered below the stamp are in
    /// its bytes, and this use claims them by memory, whatever base they were published under (a descriptor's base need not be
    /// `[texture+0x98]`, so [`Publications::claim_first`] alone strands them). `before < stamp` says the stamp was read after the hook
    /// read `before`, so after the title's copy finished: settled or not, the chunk's bytes were final when the copy was read.
    pub(crate) fn claim_held(&self, ranges: &[(u64, u64)], stamp: u64, current: &dyn Fn(&[DirectBacking]) -> Vec<bool>) -> Claim {
        let mut g = self.lock();
        if g.by_event.is_empty() || stamp == 0 {
            return Claim::default();
        }
        let keys: Vec<(u64, u64)> = g.by_event.range(..(stamp, 0)).filter(|(_, p)| meets(ranges, p)).map(|(k, _)| *k).collect();
        let claim = g.judge(keys, current);
        g.n.held_claims += claim.current + claim.lifetime_stale + claim.unproven;
        claim
    }

    /// A surface with GPU-made contents was kept at a flip because every event over it predates its stamp.
    pub fn note_gpu_newer_kept(&self, n: u64) {
        if n > 0 {
            self.lock().n.gpu_newer_kept += n;
        }
    }

    pub fn counts(&self) -> Counts {
        self.lock().n
    }

    pub fn pending(&self) -> usize {
        self.lock().by_event.len()
    }

    /// The `NFRAME LIVE` fields of this ledger.
    pub fn row(&self) -> String {
        let (n, pending) = {
            let g = self.lock();
            (g.n, g.by_event.len())
        };
        format!(
            "stream_pub_published={} stream_pub_backing_unknown={} stream_pub_use_current={} stream_pub_use_lifetime_stale={} stream_pub_use_unproven={} stream_pub_superseded={} stream_pub_dropped={} stream_pub_pending={pending} stream_pub_gpu_newer_kept={} stream_pub_order_settled={} stream_pub_order_unproven={} stream_pub_held_claims={} stream_pub_alias_events={}",
            n.published, n.backing_unknown, n.use_current, n.use_lifetime_stale, n.use_unproven, n.superseded, n.dropped, n.gpu_newer_kept, n.order_settled, n.order_unproven,
            n.held_claims, super::hook::ALIAS_EVENTS.load(std::sync::atomic::Ordering::Relaxed)
        )
    }
}

static GLOBAL: std::sync::OnceLock<Publications> = std::sync::OnceLock::new();

/// The engine's ledger (the hook publishes into it, the live store claims from it).
pub fn global() -> &'static Publications {
    GLOBAL.get_or_init(Publications::default)
}

/// The direct memory under `[start, start + len)` now: one `mem::direct_backing_runs` read at the map generation read just before it
/// (`None` if the map changed during the read), and only when its runs cover the whole range with no gap.
pub(crate) fn snapshot(start: u64, len: u64) -> Option<Vec<DirectBacking>> {
    let end = start.checked_add(len)?;
    // A map change during the read is a race, not a fact about this range: read once more at the new generation.
    for _ in 0..2 {
        let generation = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
        if let Some(runs) = crate::mem::direct_backing_runs(generation, &[(start, end)]) {
            return covering(&runs, start, end);
        }
    }
    None
}

/// Whether a publication meets any of `ranges` (`(start, len)`).
fn meets(ranges: &[(u64, u64)], p: &Publication) -> bool {
    ranges.iter().any(|&(s, l)| s < p.start.saturating_add(p.len) && p.start < s.saturating_add(l))
}

/// The number of the event `[start, start + len)` raised after `before` was read, from the table's log: the log holds every event
/// back to back (`before + 1 + position`). `None` when the log lost them, the range is not there, or it is there twice (another
/// writer raised the same range: which one is ours is not named).
pub(crate) fn event_number(table: &crate::gpu::native_frame::copyfresh::Freshness, before: u64, start: u64, len: u64) -> Option<u64> {
    use crate::gpu::native_frame::copyfresh::Since;
    let end = start.saturating_add(len);
    match table.events_since(before) {
        Since::Ranges(new, upto) => {
            let mut at = new.iter().enumerate().filter(|(_, r)| **r == (start, end)).map(|(i, _)| i as u64);
            let (first, second) = (at.next()?, at.next());
            let event = before.checked_add(1)?.checked_add(first)?;
            (second.is_none() && event <= upto).then_some(event)
        }
        Since::Lost(_) => None,
    }
}

/// The runs' backings when they lie back to back from `start` to `end`; a gap, an overlap or no run is `None`.
pub(crate) fn covering(runs: &[BackingRun], start: u64, end: u64) -> Option<Vec<DirectBacking>> {
    let mut at = start;
    let mut out = Vec::with_capacity(runs.len());
    for r in runs {
        if r.guest != at || r.backing.len == 0 {
            return None;
        }
        out.push(r.backing);
        at = r.end();
    }
    (at == end && !out.is_empty()).then_some(out)
}

/// The live re-check of a claim: each backing's physical allocation still has the lifetime it had at publication (not released, not
/// reused) and is still mapped as direct memory. Not `mem::direct_backings_current`: that also asks that no CPU writer was ever exposed
/// (the DCC fill proof), and a chunk's memory always has one, the title's own copy that wrote it, so no claim could ever be current
/// (pm11li L14803: 68 stale, 0 current). A CPU write after the publication is not this fact's: it is an event of its own or the named
/// hole `live_copy_freshness_unproven`. A map that keeps changing under the read is not current (the safe side).
pub(crate) fn current(backings: &[DirectBacking]) -> Vec<bool> {
    for _ in 0..2 {
        let generation = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
        let views = {
            let mem = crate::mem::MEM.lock();
            backings.iter().map(|b| guest_view(mem.vmas.values().map(|v| (v.kind == crate::mem::VmaKind::Direct && v.prot != 0, v.start, v.size, v.phys)), *b)).collect::<Vec<_>>()
        };
        let ranges: Vec<(u64, u64)> = views.iter().flatten().copied().collect();
        let Some(runs) = crate::mem::direct_backing_runs(generation, &ranges) else { continue };
        return backings.iter().zip(&views).map(|(b, v)| v.is_some_and(|(lo, hi)| lifetime_kept(*b, &runs, lo, hi))).collect();
    }
    vec![false; backings.len()]
}

/// A guest range `[lo, hi)` that maps all of `b`'s physical memory through one direct view (`(direct and accessible, guest start,
/// size, physical)`); `None` when no view maps it whole.
pub(crate) fn guest_view(views: impl Iterator<Item = (bool, u64, u64, u64)>, b: DirectBacking) -> Option<(u64, u64)> {
    let end = b.physical.checked_add(b.len)?;
    views
        .filter(|&(direct, _, size, phys)| direct && phys <= b.physical && phys.checked_add(size).is_some_and(|e| end <= e))
        .map(|(_, start, _, phys)| start + (b.physical - phys))
        .next()
        .and_then(|lo| Some((lo, lo.checked_add(b.len)?)))
}

/// Whether the runs read now over guest `[lo, hi)` are `b`'s memory with `b`'s lifetime: back to back over the whole range, physically
/// contiguous from `b.physical`. The exposure count and the writer proof are not compared (`current`).
pub(crate) fn lifetime_kept(b: DirectBacking, runs: &[BackingRun], lo: u64, hi: u64) -> bool {
    let mut mine: Vec<BackingRun> = runs.iter().filter(|r| r.guest >= lo && r.end() <= hi).copied().collect();
    mine.dedup();
    let Some(now) = covering(&mine, lo, hi) else { return false };
    let mut physical = b.physical;
    for n in now {
        if n.physical != physical || n.lifetime != b.lifetime {
            return false;
        }
        physical += n.len;
    }
    physical == b.physical + b.len
}

#[cfg(test)]
mod tests;
