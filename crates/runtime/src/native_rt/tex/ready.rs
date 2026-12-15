//! Optional preparation of complete sampled texture parts. No staging allocation, device
//! command or host-write ticket belongs to this worker.

use super::{PIECE, Plan};
use crate::gpu::{
    desc::Tsharp,
    images::{ImageKey, Images},
};
use crate::native_rt::watch;
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::{Duration, Instant};

const QUEUE: usize = 128;
const HISTORY: usize = 256;
const KEEP: Duration = Duration::from_millis(500);
const WORK: Duration = Duration::from_millis(8);
const COPY: usize = 1 << 20;
const MAX_BYTES: usize = PIECE * 2;

static TX: OnceLock<mpsc::SyncSender<Event>> = OnceLock::new();
static CACHE: Mutex<Vec<Piece>> = Mutex::new(Vec::new());
static CACHED: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_DEMAND: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
const HINTS: usize = 0;
const DROPPED: usize = 1;
const MATCHED: usize = 2;
const PREPARED: usize = 3;
const READY_BYTES: usize = 4;
const USED: usize = 5;
const USED_BYTES: usize = 6;
const NOT_READY: usize = 7;
const STALE: usize = 8;

fn add(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Ordering::Relaxed);
}

pub(super) fn line() -> String {
    let [hints, drops, matched, prepared, bytes, used, copied, misses, stale] = std::array::from_fn(|i| COUNTS[i].load(Ordering::Relaxed));
    format!(
        "; texture preparation: {hints} ranges, {drops} hints dropped, {matched} covered pieces, {prepared} prepared ({} KiB), {used} parts used ({} KiB), {misses} first fills without ready parts, {stale} stale pieces",
        bytes >> 10,
        copied >> 10
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Range {
    lo: u64,
    hi: u64,
}

impl Range {
    fn new(lo: u64, len: u64) -> Option<Self> {
        let hi = lo.checked_add(len)?;
        (hi > lo).then_some(Self { lo, hi })
    }

    fn len(self) -> u64 {
        self.hi - self.lo
    }

    fn contains(self, r: Self) -> bool {
        self.lo <= r.lo && r.hi <= self.hi
    }

    fn intersection(self, r: Self) -> Option<Self> {
        let (lo, hi) = (self.lo.max(r.lo), self.hi.min(r.hi));
        (lo < hi).then_some(Self { lo, hi })
    }
}

#[derive(Clone, Copy)]
struct Hint {
    range: Range,
    mapping: u64,
    at: Instant,
    final_copy: bool,
}

enum Event {
    Range(Hint),
    View([u32; 8]),
}

pub(super) fn start() {
    if std::env::var("DS_NATIVE_TEX_READY").ok().as_deref() == Some("0") {
        return;
    }
    let (tx, rx) = mpsc::sync_channel(QUEUE);
    if std::thread::Builder::new().name("native-tex-ready".into()).spawn(move || worker(rx)).is_ok() {
        let _ = TX.set(tx);
    }
}

pub(super) fn tracking() -> bool {
    TX.get().is_some()
}

pub(super) fn active() -> bool {
    BYTES.load(Ordering::Relaxed) != 0
}

pub(super) fn saw_hints() -> bool {
    COUNTS[HINTS].load(Ordering::Relaxed) != 0
}

fn offer(tx: &mpsc::SyncSender<Event>, event: Event) {
    if tx.try_send(event).is_err() {
        add(DROPPED, 1);
    }
}

pub(super) fn completed(base: u64, len: u64, final_copy: bool) {
    let Some(tx) = TX.get() else { return };
    let Some(range) = Range::new(base, len).filter(|r| crate::gpu::cp::valid(r.lo, r.len())) else { return };
    let mapping = crate::mem::MAP_GEN.load(Ordering::SeqCst);
    add(HINTS, 1);
    offer(tx, Event::Range(Hint { range, mapping, at: Instant::now(), final_copy }));
}

pub(super) fn view(raw: [u32; 8]) {
    if let Some(tx) = TX.get() {
        offer(tx, Event::View(raw));
    }
}

/// Demand fills keep priority through the regular filler job's last staging write.
pub(super) struct Demand;

impl Demand {
    pub(super) fn start() -> Option<Arc<Self>> {
        if !saw_hints() {
            return None;
        }
        ACTIVE_DEMAND.fetch_add(1, Ordering::SeqCst);
        Some(Arc::new(Self))
    }
}

impl Drop for Demand {
    fn drop(&mut self) {
        ACTIVE_DEMAND.fetch_sub(1, Ordering::SeqCst);
    }
}

fn can_work(until: Instant) -> bool {
    Instant::now() < until && ACTIVE_DEMAND.load(Ordering::SeqCst) == 0
}

struct Bytes(usize);

impl Bytes {
    fn reserve(n: usize, limit: usize) -> Option<Self> {
        BYTES.fetch_update(Ordering::AcqRel, Ordering::Acquire, |held| held.checked_add(n).filter(|&total| total <= limit)).ok()?;
        Some(Self(n))
    }
}

impl Drop for Bytes {
    fn drop(&mut self) {
        BYTES.fetch_sub(self.0, Ordering::Release);
    }
}

fn budget(available: u64) -> usize {
    // Leave host headroom and use at most one sixteenth of the space above it.
    ((available.saturating_sub(512 << 20) / 16) as usize).min(MAX_BYTES)
}

fn host_budget() -> usize {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of_val(&status) as u32;
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
        return 0;
    }
    budget(status.ullAvailPhys.min(status.ullAvailPageFile))
}

struct ViewPlan {
    raw: [u32; 8],
    key: ImageKey,
    range: Range,
}

impl ViewPlan {
    fn new(raw: [u32; 8]) -> Option<(Self, Plan)> {
        let t = Tsharp::decode(&raw);
        let key = Images::key_of(&t)?;
        let plan = Plan::of(&key, &t).ok()?;
        let range = Range::new(key.base, plan.size).filter(|r| crate::gpu::cp::valid(r.lo, r.len()))?;
        Some((Self { raw, key, range }, plan))
    }
}

struct Part {
    /// Physical mip/layer. Dropping the top mip changes the index in Plan, not this layout.
    level_layer: (u32, u32),
    tiled: Range,
    offset: usize,
    packed: usize,
}

pub(super) struct Piece {
    raw: [u32; 8],
    key: ImageKey,
    range: Range,
    mapping: u64,
    source: Arc<watch::Source>,
    expires: Instant,
    parts: Vec<Part>,
    bytes: Vec<u8>,
    _budget: Bytes,
}

impl Piece {
    fn current(&self, now: Instant) -> bool {
        now < self.expires && self.source.current() && crate::mem::table_view_held_for(self.mapping, self.range.lo, self.range.hi)
    }

    fn usable(&self) -> bool {
        self.current(Instant::now()) && import_free(self.range) && !::native::exec::held_any(self.range.lo, self.range.len()) && self.source.clean()
    }
}

/// Move ready pieces to the demand path without waiting for any speculative thread.
pub(super) fn take(key: &ImageKey, raw: &[u32; 8]) -> Vec<Piece> {
    if CACHED.load(Ordering::Acquire) != 0 {
        if let Some(mut cache) = CACHE.try_lock() {
            let mut pieces = Vec::new();
            let mut i = 0;
            while i < cache.len() {
                if cache[i].key == *key && cache[i].raw == *raw {
                    pieces.push(cache.swap_remove(i));
                } else {
                    i += 1;
                }
            }
            CACHED.store(cache.len(), Ordering::Release);
            if !pieces.is_empty() {
                return pieces;
            }
        }
    }
    if saw_hints() {
        add(NOT_READY, 1);
    }
    Vec::new()
}

/// Called with the existing first fill's guest-reader guard and its actual mapped parts.
/// Return the parts still to be detiled by demand.
pub(super) fn copy(pieces: &[Piece], key: &ImageKey, plan: &Plan, parts: &[(usize, usize)], mapped: &[bool], dst: &mut [u8]) -> Vec<(usize, usize)> {
    let valid: Vec<_> = pieces
        .iter()
        .filter(|p| {
            let valid = p.usable();
            if !valid {
                add(STALE, 1);
            }
            valid
        })
        .collect();
    let mut remaining = Vec::new();
    for (&(i, at), &mapped) in parts.iter().zip(mapped) {
        if !mapped {
            continue;
        }
        let (offset, len) = plan.range(i);
        let tiled = Range::new(key.base + offset, len);
        let packed = plan.packed(i) as usize;
        let found = valid.iter().find_map(|p| {
            let part = p.parts.iter().find(|part| part.level_layer == plan.level_layer(i) && Some(part.tiled) == tiled && part.packed == packed)?;
            Some(&p.bytes[part.offset..part.offset + packed])
        });
        if let Some(bytes) = found {
            dst[at..at + packed].copy_from_slice(bytes);
            add(USED, 1);
            add(USED_BYTES, packed as u64);
        } else {
            remaining.push((i, at));
        }
    }
    remaining
}

pub(super) fn expire() {
    if CACHED.load(Ordering::Acquire) != 0 {
        if let Some(mut cache) = CACHE.try_lock() {
            let now = Instant::now();
            cache.retain(|p| p.current(now));
            CACHED.store(cache.len(), Ordering::Release);
        }
    }
}

fn trim<T>(q: &mut VecDeque<T>) {
    if q.len() == HISTORY {
        q.pop_front();
    }
}

fn worker(rx: mpsc::Receiver<Event>) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    let mut hints = VecDeque::<Hint>::new();
    let mut views = VecDeque::<ViewPlan>::new();
    loop {
        let result = if hints.is_empty() && CACHED.load(Ordering::Acquire) == 0 {
            rx.recv().map_err(|_| mpsc::RecvTimeoutError::Disconnected)
        } else {
            rx.recv_timeout(KEEP)
        };
        let event = match result {
            Ok(event) => event,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                expire();
                hints.clear();
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
        };
        let now = Instant::now();
        let until = now + WORK;
        hints.retain(|h| now.duration_since(h.at) < KEEP);
        expire();
        match event {
            Event::Range(hint) if now.duration_since(hint.at) < KEEP => {
                trim(&mut hints);
                hints.push_back(hint);
                for view in views.iter().rev().filter(|v| v.range.intersection(hint.range).is_some()) {
                    if !can_work(until) || CACHED.load(Ordering::Acquire) >= 2 {
                        break;
                    }
                    if let Ok(plan) = Plan::of(&view.key, &Tsharp::decode(&view.raw)) {
                        prepare(view, &plan, &hints, Some(hint.range), until);
                    }
                }
            }
            Event::View(raw) => {
                if let Some(i) = views.iter().position(|v| v.raw == raw) {
                    let view = views.remove(i).unwrap();
                    views.push_back(view);
                    continue;
                }
                let Some((view, plan)) = ViewPlan::new(raw) else { continue };
                if can_work(until) && CACHED.load(Ordering::Acquire) < 2 {
                    prepare(&view, &plan, &hints, None, until);
                }
                trim(&mut views);
                views.push_back(view);
            }
            _ => {}
        }
    }
}

/// Keep current, touching/overlapping completion ranges together. Clip to the view before
/// checking the mapping generations. A remap of another texture does not break the join.
fn covered(view: Range, hints: &VecDeque<Hint>) -> Vec<(Range, bool)> {
    covered_in(view, hints, crate::mem::table_view_held_for)
}

fn covered_in(view: Range, hints: &VecDeque<Hint>, mapping_holds: impl Fn(u64, u64, u64) -> bool) -> Vec<(Range, bool)> {
    let mut ranges: Vec<_> = hints
        .iter()
        .filter_map(|h| {
            let r = view.intersection(h.range)?;
            mapping_holds(h.mapping, r.lo, r.hi).then_some((r, h.final_copy))
        })
        .collect();
    ranges.sort_unstable_by_key(|(r, _)| r.lo);
    let mut unions: Vec<(Range, bool)> = Vec::new();
    for (r, final_copy) in ranges {
        match unions.last_mut() {
            Some((prev, preferred)) if r.lo <= prev.hi => {
                prev.hi = prev.hi.max(r.hi);
                *preferred |= final_copy;
            }
            _ => unions.push((r, final_copy)),
        }
    }
    unions.sort_by_key(|&(r, final_copy)| (!final_copy, std::cmp::Reverse(r.len())));
    unions
}

fn prepare(view: &ViewPlan, plan: &Plan, hints: &VecDeque<Hint>, trigger: Option<Range>, until: Instant) {
    let mapping = crate::mem::MAP_GEN.load(Ordering::SeqCst);
    for (coverage, _) in covered(view.range, hints) {
        if !can_work(until) || CACHED.load(Ordering::Acquire) >= 2 {
            break;
        }
        if trigger.is_none_or(|h| coverage.intersection(h).is_some()) {
            prepare_covered(view, plan, coverage, mapping, until);
        }
    }
}

fn prepare_covered(view: &ViewPlan, plan: &Plan, coverage: Range, mapping: u64, until: Instant) {
    let mut ranges = Vec::new();
    let mut base = u64::MAX;
    let mut end = 0;
    let mut packed = 0;
    for i in 0..plan.parts() {
        if !can_work(until) {
            return;
        }
        let (offset, len) = plan.range(i);
        let Some(r) = Range::new(view.key.base + offset, len).filter(|&r| coverage.contains(r)) else { continue };
        let n = plan.packed(i) as usize;
        let (lo, hi) = (base.min(r.lo), end.max(r.hi));
        if ranges.len() >= HISTORY {
            break;
        }
        if n == 0 || packed + n > PIECE || hi - lo > PIECE as u64 {
            continue;
        }
        ranges.push((i, Part { level_layer: plan.level_layer(i), tiled: r, offset: packed, packed: n }));
        (base, end, packed) = (lo, hi, packed + n);
    }
    let Some(range) = Range::new(base, end.saturating_sub(base)) else { return };
    if CACHE.lock().iter().any(|p| p.key == view.key && p.raw == view.raw && p.current(Instant::now()) && p.range.contains(range)) {
        return;
    }
    add(MATCHED, 1);
    if !cpu_mapping(range, mapping) {
        return;
    }
    let limit = host_budget();
    if BYTES.load(Ordering::Acquire) > limit {
        let mut cache = CACHE.lock();
        cache.clear();
        CACHED.store(0, Ordering::Release);
    }
    let Some(budget) = Bytes::reserve(packed, limit) else { return };
    let Some(scratch_budget) = Bytes::reserve(range.len() as usize, limit) else { return };
    let Some(source) = watch::source(range.lo, range.len()) else { return };
    let Some(tiled) = snapshot(range, mapping, &source, until) else { return };
    let mut bytes = vec![0; packed];
    for (i, p) in &ranges {
        let offset = (p.tiled.lo - range.lo) as usize;
        let src = &tiled[offset..offset + p.tiled.len() as usize];
        if !plan.detile_snapshot(src, *i, &mut bytes[p.offset..p.offset + p.packed], || source.current() && can_work(until)) {
            return;
        }
    }
    drop(tiled);
    drop(scratch_budget);
    let piece = Piece {
        raw: view.raw,
        key: view.key,
        range,
        mapping,
        source,
        expires: Instant::now() + KEEP,
        parts: ranges.into_iter().map(|(_, p)| p).collect(),
        bytes,
        _budget: budget,
    };
    if can_work(until) && crate::mem::GUEST_READERS.try_read().is_some_and(|_reader| piece.usable()) {
        let mut cache = CACHE.lock();
        add(PREPARED, 1);
        add(READY_BYTES, piece.bytes.len() as u64);
        cache.push(piece);
        CACHED.store(cache.len(), Ordering::Release);
    }
}

/// Speculate only on private, write-watched guest mappings with no alias views or imports.
/// GPU-write permission is common on the title's direct pools. Actual GPU ownership is
/// tracked separately from that permission.
fn cpu_mapping(range: Range, mapping: u64) -> bool {
    use crate::mem::{PROT_CPU_READ, VmaKind};
    if !crate::mem::write_watched()
        || crate::sections::on()
        || !import_free(range)
        || crate::mem::host_pieces(range.lo, range.hi).any(|(a, _)| crate::mem::view_window(a))
    {
        return false;
    }
    let Some(mem) = crate::mem::MEM.try_lock() else { return false };
    let mut at = range.lo;
    while at < range.hi {
        let Some(v) = mem.find(at) else { return false };
        if v.slots != 0 || !matches!(v.kind, VmaKind::Direct | VmaKind::Flexible) || v.prot & PROT_CPU_READ == 0 {
            return false;
        }
        at = v.end();
    }
    crate::mem::table_view_held_for(mapping, range.lo, range.hi)
}

fn import_free(range: Range) -> bool {
    use crate::native_rt::exec::MARKS_BASE;
    let in_import_window = range.lo < MARKS_BASE + rdna::kernels::MARK_SPAN_BYTES && MARKS_BASE < range.hi;
    // A live-range query alone misses an import which was both made and retired
    // during preparation. Require the ownership notification in that address window.
    (!in_import_window || watch::gpu_import_tracking()) && !crate::gpu::imports_may_cover(range.lo, range.len())
}

fn snapshot(range: Range, mapping: u64, source: &watch::Source, until: Instant) -> Option<Vec<u8>> {
    use windows_sys::Win32::System::{Diagnostics::Debug::ReadProcessMemory, Threading::GetCurrentProcess};
    // Forward all pre-existing marks to the refresh regions. Our independent version
    // still sees every subsequent CPU take, host write, landing and remap.
    let mut pages = Vec::new();
    let mut at = range.lo;
    while at < range.hi {
        if !source.current() || !can_work(until) {
            return None;
        }
        let _reader = crate::mem::GUEST_READERS.try_read()?;
        if !crate::mem::table_view_held_for(mapping, range.lo, range.hi) || !import_free(range) {
            return None;
        }
        let end = (at + COPY as u64).min(range.hi);
        pages.clear();
        watch::take_for_preparation(at, end - at, source, &mut pages)?;
        at = end;
    }
    let mut out = vec![0; range.len() as usize];
    for (i, chunk) in out.chunks_mut(COPY).enumerate() {
        if !can_work(until) || !source.current() {
            return None;
        }
        let _reader = crate::mem::GUEST_READERS.try_read()?;
        if !crate::mem::table_view_held_for(mapping, range.lo, range.hi) || !import_free(range) {
            return None;
        }
        let at = range.lo + (i * COPY) as u64;
        let mut read = 0;
        // A hosted hold may change protection outside the mapping lock. A failed/short
        // kernel copy discards the speculation instead of faulting on our worker.
        let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), at as _, chunk.as_mut_ptr().cast(), chunk.len(), &mut read) };
        if ok == 0 || read != chunk.len() {
            return None;
        }
    }
    let _reader = crate::mem::GUEST_READERS.try_read()?;
    (crate::mem::table_view_held_for(mapping, range.lo, range.hi) && source.clean()).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hint(lo: u64, len: u64, mapping: u64, final_copy: bool) -> Hint {
        Hint { range: Range::new(lo, len).unwrap(), at: Instant::now(), mapping, final_copy }
    }

    #[test]
    fn preparation_needs_every_byte_and_joins_chunks_in_either_order() {
        let view = Range::new(0x1000, 0x1000).unwrap();
        let whole = Range::new(0x1100, 0x400).unwrap();
        let left = hint(0x1100, 0x180, 1, false);
        let right = hint(0x1280, 0x280, 1, true);
        let map = |generation, _, _| generation == 1;
        for mut ranges in [VecDeque::from([left]), VecDeque::from([right])] {
            assert!(!covered_in(view, &ranges, map).iter().any(|(r, _)| r.contains(whole)));
            ranges.push_back(if ranges.front().unwrap().final_copy { left } else { right });
            assert_eq!(covered_in(view, &ranges, map), vec![(whole, true)]);
        }
        let ranges = VecDeque::from([left, hint(0x1281, 0x27f, 1, true)]);
        assert!(!covered_in(view, &ranges, map).iter().any(|(r, _)| r.contains(whole)));
    }

    #[test]
    fn preparation_drops_old_mapping_coverage_at_the_same_address() {
        let view = Range::new(0x1000, 0x300).unwrap();
        let ranges = VecDeque::from([hint(0x1000, 0x200, 1, true), hint(0x1200, 0x100, 2, false)]);
        let covered = covered_in(view, &ranges, |generation, _, _| generation == 2);
        assert_eq!(covered, vec![(Range::new(0x1200, 0x100).unwrap(), false)]);
    }

    #[test]
    fn preparation_drops_hints_when_queue_full_and_requires_a_sampled_plan() {
        let (tx, rx) = mpsc::sync_channel(1);
        offer(&tx, Event::Range(hint(0x1800, 0x400, 0, false)));
        offer(&tx, Event::View([0; 8]));
        assert!(matches!(rx.try_recv(), Ok(Event::Range(_))));
        assert!(matches!(rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        assert!(ViewPlan::new([0; 8]).is_none());
    }

    #[test]
    fn preparation_budget_shrinks_with_host_headroom() {
        assert_eq!(budget(512 << 20), 0);
        assert_eq!(budget(768 << 20), 16 << 20);
        assert_eq!(budget(8 << 30), MAX_BYTES);
    }
}
