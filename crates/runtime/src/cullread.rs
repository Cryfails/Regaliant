//! The title's CPU reads of its GPU culling results. Its job threads read the index counts the
//! index-culling compute (`xprindexculling`) writes into the indirect draw arguments (20-byte
//! records) and drop the objects that read 0 from the depth pre-pass's visibility mask
//! (`cmp dword ptr [r10+rbx*4], 0` at eboot+0xad91de: r10 the records, rbx the record's first
//! dword, both overwritten right after).
//!
//! Each frame the GPU clears the records (`cs_memset32`) and the culls (237 dispatches a frame
//! on the graphics queue at Forlorn Outpost, recorded in parallel chunks) add the counts. The
//! title submits them earlier in the frame and reads them without a fence: the console's GPU has
//! run them by then. Ours runs behind and its write-backs land batch by batch, so a read could
//! find the clear's zeros or part of the counts, and a visible object read 0 for one frame: in
//! the intro cutscene the enclosing box missed the depth pre-pass, its colour pass (depth
//! EQUAL) drew nothing and the sky flashed (FINDINGS 2026-11-14); at Forlorn Outpost wall pieces
//! went missing for a frame, showing black or the beams behind them (the user's videos,
//! 2026-11-15). The wait (`read_wait`, 2026-11-15): a read waits until the GPU work submitted
//! so far that writes the array has completed (an inline check of two counters; the call only
//! while a writer is in flight). The hold: a blank record (the clear's state; a culled object's
//! record keeps its other words: instances, first index and instance, with a count of 0) read
//! non-zero within the last `HOLD_FLIPS` flips, in the same array, reads as non-zero (a static
//! 1; the title only tests it) instead of 0, for the culls not yet submitted at the read. Real
//! culls pass as they are (a hold of every recent zero kept culled objects visible for two
//! more flips: in the four-cutscene script ~270 a flip and the title's GPU memory ~300 MB
//! higher).
//!
//! The view masks (2026-11-15): the title's frustum culling also runs on the GPU. Per object set
//! a dispatch (eboot+0xa1f930) writes four bit masks (a bit an object) and publishes them in the
//! set's block of the render context's table (slots 0-3; shadow views use slots 4+ and 0x18+).
//! The CPU then walks them without a fence: the index culls (eboot+0xa1f560: a dispatch and an
//! argument record per set bit, in bit order), the reads above (eboot+0xa1f020, the same
//! numbering) and the draws (eboot+0xa1f290). The console's GPU has run that small dispatch long
//! before; ours writes the masks back a batch later, so a walk could find part of a mask and bits
//! landed during or after it: the culls numbered fewer objects than the reads and draws (records
//! past them blank, later ones shifted), and walls went missing for a frame or were drawn with
//! other objects' triangles (the user's 0.1.0 videos 3 and 4). Each walk now first waits for the
//! GPU work in flight that writes the masks it reads (`wait_masks`).
//!
//! One array is read (0x1008a9ea10) where this was measured; the table still keys entries by
//! array (a hash of r10 picks a slot of `HOLD_LEN` entries, r10's low half tags the entry), so
//! a view with arrays of its own would not hold another's objects.
//!
//! The hold is an inline insertion (`hold_code`: the read runs ~3,400 times a frame in the
//! tunnel; a hook's register save would cost more). Diagnosis (`DS_CULLREAD_DIAG`, a hook in
//! its place, DIAGNOSTICS.md): 1 the same hold, with reads, zeros and holds logged per flip and
//! array; 0 no hold; 2 the hold with held reads sampled for a refill; 3 the hold with record 0's
//! words logged at its 0 reads; 4 the hold with each read waiting for the GPU work in flight
//! that writes the array (at most 100 ms); 5 that wait without the hold; 7 as 4, and first a
//! wait until the graphics command processor has run every title submission queued before the
//! read (at most 100 ms; not while it polls a label); 8 as 4, with one in 4 reads of a set
//! record at 0 that read non-zero lately read again for up to 3 ms; 9 as 4, counting records
//! whose first-instance field changed since their last read (it is a per-frame offset: ~40%
//! change every flip); 10 as 4, with the graphics queue's backlog of title submissions not yet
//! run at the flip's reads and at its set zero reads of records seen lately.

use std::sync::atomic::{AtomicU64, Ordering};

use iced_x86::code_asm::{CodeAssembler, IcedError};

use crate::gpu::native_observe::{self as obs, U, Tag, code::{disposition, kind}, visibility as vis};

/// Flips a non-zero read holds a record.
pub const HOLD_FLIPS: u32 = 2;
/// Records a slot covers (dword index of the first word; the title's arrays have 75,000).
const HOLD_BITS: u32 = 17;
pub const HOLD_LEN: u32 = 1 << HOLD_BITS;
/// Slots (one per array, by hash).
const SLOT_BITS: u32 = 2;
const HASH: u64 = 0x9E37_79B9_7F4A_7C15;

/// Per array slot and record (its first dword's index): the flip of its last non-zero read
/// (high half) and the array's address (low half); 0: none.
fn table() -> &'static [AtomicU64] {
    static T: std::sync::OnceLock<Box<[AtomicU64]>> = std::sync::OnceLock::new();
    T.get_or_init(|| (0..(HOLD_LEN as usize) << SLOT_BITS).map(|_| AtomicU64::new(0)).collect())
}

fn entry(r10: u64, rbx: u64) -> &'static AtomicU64 {
    let slot = r10.wrapping_mul(HASH) >> (64 - SLOT_BITS);
    &table()[((slot << HOLD_BITS) + rbx) as usize]
}

static ONE: u32 = 1;

/// The inline hold's addresses: the table, the current flip's counter and the word a held read
/// is pointed at.
fn hold_addrs() -> (u64, u64, u64) {
    (table().as_ptr() as u64, crate::hle::libs::videoout::QUEUED_FLIP.as_ptr() as u64, &ONE as *const u32 as u64)
}

/// The array the title reads (its first byte; 0 until its first read: `read_wait`).
static ARRAY: AtomicU64 = AtomicU64::new(0);
/// The title's arrays: 75,000 dwords.
const ARRAY_BYTES: u64 = 75_000 * 4;
/// The latest batch submitted that writes the array (u64::MAX until the array is known, so the
/// first reads take `read_wait`).
static ARRAY_SEQ: AtomicU64 = AtomicU64::new(u64::MAX);
/// Reads that waited for the GPU's writes to the array, their total wait (us), waits that timed
/// out (100 ms).
static READ_WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether [a, a + n) overlaps the array the title reads (false until its first read).
#[inline]
pub fn array_overlaps(a: u64, n: u64) -> bool {
    let x = ARRAY.load(Ordering::Relaxed);
    x != 0 && a < x + ARRAY_BYTES && x < a + n
}

/// A batch submitted with its guest writes noted (`exec`): one that writes the array is the
/// latest a read of it waits for.
#[inline]
pub fn note_submitted(seq: u64, writes: &crate::gpu::ranges::Ranges) {
    let a = ARRAY.load(Ordering::Relaxed);
    if a != 0 && writes.overlaps(a, ARRAY_BYTES) {
        ARRAY_SEQ.fetch_max(seq, Ordering::AcqRel);
    }
}

/// The title's read at `r10` when the inline check found the array unknown, another array, or
/// a batch writing it not completed: waits until the GPU work submitted so far that writes the
/// array has completed (its write-backs in guest memory), at most 100 ms. The console's GPU has
/// run the culls the title submitted earlier in the frame by the time it reads them (it reads
/// without a fence); ours runs behind and its write-backs land batch by batch, so a read could
/// find the clear's zeros or part of the culls' counts: a visible object then missed the depth
/// pre-pass for a frame (a wall missing, what is behind it drawn instead: the user's 0.1.0
/// videos of 2026-11-14).
pub extern "sysv64" fn read_wait(r10: u64) {
    read_wait_inner(r10, None);
}

extern "sysv64" fn read_wait_observed(r10: u64, observed: &mut DepthObservation) {
    read_wait_inner(r10, obs::capture(obs::group::VISIBILITY).then_some(observed));
}

#[inline(always)]
fn read_wait_inner(r10: u64, mut observed: Option<&mut DepthObservation>) {
    if ARRAY.load(Ordering::Acquire) == 0 && ARRAY.compare_exchange(0, r10, Ordering::AcqRel, Ordering::Acquire).is_ok() {
        // (Batches submitted from now on are noted; earlier ones are found by their ranges.)
        let seq = crate::gpu::exec::pending_writes(r10, ARRAY_BYTES).unwrap_or(0);
        let _ = ARRAY_SEQ.compare_exchange(u64::MAX, seq, Ordering::AcqRel, Ordering::Acquire);
        crate::gpu::titlemap::note_title_read(r10, ARRAY_BYTES);
    }
    let Some(seq) = crate::gpu::exec::pending_writes(r10, ARRAY_BYTES) else {
        if let Some(o) = observed {
            o.result = vis::NO_PENDING;
        }
        return;
    };
    let done = crate::gpu::exec::done_now();
    if let Some(o) = observed.as_deref_mut() {
        o.pending_seq = seq;
        o.completed = done;
        o.result = vis::ALREADY_COMPLETE;
    }
    if seq <= done {
        return;
    }
    let t = std::time::Instant::now();
    let gr = crate::gpu::flightrec::gpu_read_begin();
    let start = observed.is_some().then(obs::now);
    let ok = crate::gpu::exec::wait_done_for(seq, std::time::Duration::from_millis(100));
    let elapsed = start.map(|start| obs::now().saturating_sub(start));
    crate::gpu::flightrec::guest_gpu_read(gr);
    READ_WAITS[0].fetch_add(1, Ordering::Relaxed);
    let waited = t.elapsed();
    READ_WAITS[1].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
    if !ok {
        READ_WAITS[2].fetch_add(1, Ordering::Relaxed);
    }
    if let (Some(o), Some(elapsed)) = (observed, elapsed) {
        o.elapsed = elapsed;
        o.result = wait_result(ok, waited);
    }
}

/// Normal title reads share the validated array verdict. For an index outside the array,
/// wait for the dword actually addressed by the displaced x86 comparison.
fn depth_wait_range(array: u64, index: u64) -> (u64, u64) {
    if index < ARRAY_BYTES / 4 && array.checked_add(ARRAY_BYTES).is_some() {
        (array, ARRAY_BYTES)
    } else {
        (array.wrapping_add(index.wrapping_mul(4)), 4)
    }
}

extern "sysv64" fn native_depth_wait(array: u64, index: u64) {
    let (start, len) = depth_wait_range(array, index);
    live_wait(vis::DEPTH, start, len, true);
}

extern "sysv64" fn native_depth_wait_observed(array: u64, index: u64, observed: &mut DepthObservation) {
    let (start, len) = depth_wait_range(array, index);
    if let Some(result) = live_wait(vis::DEPTH, start, len, true) {
        observed.result = result;
    }
}

/// With the native frame's live engine installed, the wait for the native writers of [start, start+len) (the live write
/// table, then the writers' batches on their timelines): the walk's result code, None when no live engine is installed
/// (the walk then does what it always did).
fn live_wait(site: u64, start: u64, len: u64, cached: bool) -> Option<u64> {
    live_wait_observed(site, start, len, cached, |_| {})
}

fn live_wait_observed(
    site: u64,
    start: u64,
    len: u64,
    cached: bool,
    observe: impl FnOnce(crate::gpu::native_frame::live::Wait),
) -> Option<u64> {
    use crate::gpu::native_frame::live::{self, Wait};
    let w = if cached { live::wait_for_writers_cached(start, len) } else { live::wait_for_writers(start, len) };
    if let Some(verdict) = w {
        observe(verdict);
    }
    match w {
        Some(Wait::NoWriter) => Some(vis::NO_PENDING),
        Some(Wait::Done) => Some(vis::WAITED),
        // The rule for a CPU read of GPU output (`live::Hooks::wait_for_writers`): any other outcome is logged and counted (`cpu_read_unrun`) and the
        // read carries on (owner G485): the game reads the memory as it is and gets `NO_PENDING`. Only `DS_LIVE_CPU_READ_STOP=1` restores the stop.
        Some(stop) => live::refuse_cpu_read(site, start, len, stop),
        // A native boot without live consumers runs no GPU work, so no writer is pending, and the old executor's table
        // (`exec::pending_writes`, which a native boot never fills) is not asked.
        None if crate::gpu::native_frame::selected() => Some(vis::NO_PENDING),
        None => None,
    }
}

fn wait_result(ok: bool, waited: std::time::Duration) -> u64 {
    if ok {
        vis::WAITED
    } else if waited >= std::time::Duration::from_millis(100) {
        vis::TIMED_OUT
    } else {
        vis::NOT_COMPLETED
    }
}

/// Status line: the reads' waits and the view masks' walks' waits.
pub fn status() -> String {
    let w: Vec<u64> = READ_WAITS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let m: Vec<u64> = MASK_WAITS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let c: Vec<u64> = MASK_CMP.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let mut out = String::new();
    if w[0] > 0 {
        out += &format!("    culling results read by the title: {} reads waited for the GPU's writes ({} ms in all, {} after 100 ms)\n", w[0], w[1] / 1000, w[2]);
    }
    let s: Vec<u64> = MASK_SUB_WAITS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    if m[0] > 0 || s[0] > 0 {
        out += &format!(
            "    view masks walked by the title: {} walks waited for the GPU's writes ({} ms in all, {} after 100 ms){}\n",
            m[0],
            m[1] / 1000,
            m[2],
            if s[0] > 0 || s[3] > 0 { format!("; `maskwait sub`: {} blank walks waited for the graphics CP to take up earlier submissions ({} ms in all, {} given up, {} of them after 100 ms), {} left alone as known empty passes", s[0], s[1] / 1000, s[2], s[4], s[3]) } else { String::new() }
        );
    }
    let d: Vec<u64> = DECAL_WAITS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    if d[0] > 0 {
        out += &format!("    static sections' decal masks walked by the title: {} walks, {} waited for the GPU's writes ({} ms in all, {} after 100 ms), {} with no GPU write known, {} blank at the walk (`decalwait` {})
", d[0], d[1], d[2] / 1000, d[3], d[4], d[5], DECAL_WAIT.load(Ordering::Relaxed));
    }
    if c.iter().any(|&x| x > 0) {
        out += &format!("    view masks at the reads against the culls' walk: {} the same, {} changed\n", c[0], c[1]);
        out += &format!("    cull masks at the draws against the culls' walk, word for word: {} the same, {} changed\n", MASK_CMP_DRAW[0].load(Ordering::Relaxed), MASK_CMP_DRAW[1].load(Ordering::Relaxed));
    }
    out
}

/// A view's mask slot in a set's block of the table: the title's choice by a pass descriptor's
/// view kind and index (as eboot+0xa1f020, eboot+0xa1f290 and eboot+0xa1f560 make it).
fn mask_slot(kind: u32, idx: i32) -> Option<u64> {
    match kind {
        0 => (idx >= 0).then(|| idx as u64 + 4),
        1 => Some(1),
        3 => Some(2),
        4 => Some(3),
        6 => (idx >= 0).then(|| idx as u64 + 0x18),
        k if k < 7 => Some(0),
        _ => None,
    }
}

/// The source pass mask's slot of a culling read by the pass's kind (the table at eboot+0x2382418,
/// kinds 1-4; the reads leave the others).
const READ_PASS_SLOT: [Option<u64>; 7] = [None, Some(1), Some(0), Some(2), Some(3), None, None];

/// Walks of the view masks that waited for the GPU's writes: [walks, us, waits given up after
/// 100 ms].
static MASK_WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn rd32(a: u64) -> Option<u32> {
    crate::gpu::cp::guest_readable(a, 4).then(|| unsafe { std::ptr::read_volatile(a as *const u32) })
}

fn rd64(a: u64) -> Option<u64> {
    crate::gpu::cp::guest_readable(a, 8).then(|| unsafe { std::ptr::read_volatile(a as *const u64) })
}

/// The view masks in request order as (address, wait bytes), and the set's raw object count.
fn masks_of(set: u64, ctx: u64, slots: &[Option<u64>]) -> (Vec<(u64, u64)>, Option<u64>) {
    masks_of_with(set, ctx, slots, |_| {})
}

#[derive(Clone, Copy)]
struct MaskSource {
    request: usize,
    slot: u64,
    set_index: u32,
    table_block: u64,
}

/// Dword extent needed to hold the requested object bits. Title dereferences are unobserved.
fn mask_footprint(count: u64) -> u64 {
    count.div_ceil(32) * 4
}

fn masks_at(
    slots: &[Option<u64>],
    table_block: u64,
    wait_bytes: u64,
    mut read: impl FnMut(u64) -> Option<u64>,
    mut found: impl FnMut(usize, u64),
) -> Vec<(u64, u64)> {
    slots
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(request, slot)| {
            let slot = slot.filter(|&slot| slot < 0x2d0 / 8)?;
            let mask = read(table_block + 8 * slot).filter(|&mask| mask != 0)?;
            found(request, slot);
            Some((mask, wait_bytes))
        })
        .collect()
}

fn masks_of_with(
    set: u64,
    ctx: u64,
    slots: &[Option<u64>],
    mut found: impl FnMut(MaskSource),
) -> (Vec<(u64, u64)>, Option<u64>) {
    let (Some(objs), Some(idx), Some(tab)) = (rd64(set + 0x38), rd32(set + 0x198), rd64(ctx + 0x58)) else { return (Vec::new(), None) };
    if objs == 0 || tab == 0 || !crate::gpu::cp::guest_readable(objs + 100, 2) {
        return (Vec::new(), None);
    }
    let count = unsafe { std::ptr::read_volatile((objs + 100) as *const u16) } as u64;
    let bytes = mask_footprint(count).max(4);
    let block = idx as u64 * 0x2d0 + tab;
    let masks = masks_at(slots, block, bytes, rd64, |request, slot| {
        found(MaskSource { request, slot, set_index: idx, table_block: block });
    });
    (masks, Some(count))
}

/// Whether the walks wait (the `maskwait` control command; on by default).
pub static MASK_WAIT_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// `maskwait sub` (the default since 2026-11-21; `maskwait on` without it): a walk whose masks
/// are all blank first waits for the graphics command processor to take up the title's earlier
/// submissions (at most 100 ms), as `decalwait sub` does: a cull the title submitted that our
/// command processor has not recorded yet has no GPU write in flight to wait for, and after a
/// level load, where it runs behind, the walks read masks it has not written yet (frames with
/// no world geometry in alternate flips: FINDINGS.md 2026-11-21 afternoon).
pub static MASK_WAIT_SUB: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// The sub waits: [walks that waited, us, given up (100 ms, or the command processor waiting),
/// blank walks left alone as known empty passes, given up after the full 100 ms].
static MASK_SUB_WAITS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Whether `maskwait sub` trusts its table of known empty passes (`maskwait subhard`: not, every
/// blank walk waits; diagnosis, 2026-11-21: flashes after teleports).
pub static MASK_KNOWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// `maskwait subload` (the default since 2026-11-21 evening; `maskwait sub` at every walk): the
/// catch-up only within LOAD_WINDOW_FLIPS of the title's last level load (its "Loading world"
/// line, `note_level_load`), where the walks meet masks our graphics CP has not recorded; at every
/// walk it cost the 1-1 walk ~2-3% at 59.94 Hz (FINDINGS.md 2026-11-21 evening).
pub static MASK_LOAD_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
/// The flip of the title's last level load (+1; 0: none yet).
static LOAD_FLIP: AtomicU64 = AtomicU64::new(0);
const LOAD_WINDOW_FLIPS: u64 = 1800;

/// The title printed that it loads a world (`fs::console_write`).
pub fn note_level_load() {
    LOAD_FLIP.store(crate::gpu::FRAMES.load(Ordering::Relaxed) + 1, Ordering::Relaxed);
}

/// `maskwait suball` (diagnosis, 2026-11-21): every walk with no write of its masks in flight
/// waits for the catch-up, blank or not, without the table: after a teleport the masks still
/// hold the last view's bits, not blank.
pub static MASK_ALL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Waits until the GPU work in flight that writes these masks has completed (at most 100 ms).
/// `DS_MASKWAIT=off|on|sub|subhard|suball` (boot): the `maskwait` control's setting from the start.
fn mask_env() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        let Ok(v) = std::env::var("DS_MASKWAIT") else { return };
        let v = v.trim().to_string();
        MASK_WAIT_ON.store(v != "off" && v != "0", Ordering::Relaxed);
        MASK_WAIT_SUB.store(v.starts_with("sub"), Ordering::Relaxed);
        MASK_KNOWN.store(v != "subhard", Ordering::Relaxed);
        MASK_ALL.store(v == "suball", Ordering::Relaxed);
        MASK_LOAD_ONLY.store(v == "subload", Ordering::Relaxed);
        crate::info!("cullread: maskwait {v} (DS_MASKWAIT)");
    });
}

struct WalkObservation {
    site: u64,
    entry: u64,
    ranges: [u64; 2],
}

impl WalkObservation {
    fn entry(site: u64) -> Self {
        let entry = if obs::capture(obs::group::VISIBILITY) {
            vis::range(0, site, vis::WALK_ENTRY, U, U, disposition::OBSERVED)
        } else {
            0
        };
        Self { site, entry, ranges: [0; 2] }
    }

    fn inputs(&self, set: u64, ctx: u64, descriptor: u64, count: Option<u64>) {
        if self.entry != 0 {
            obs::words(self.entry, vis::WALK_INPUT, &[set, ctx, descriptor, count.unwrap_or(U)]);
        }
    }

    fn gap(&self, reason: u64) {
        if self.entry != 0 {
            obs::emit(Tag::Gap, self.entry, [reason, self.site, kind::SIDE_EFFECT, U, U, U, U, U]);
        }
    }

    fn extents(&mut self, masks: &[(u64, u64)]) {
        if self.entry == 0 {
            return;
        }
        for (i, &(base, bytes)) in masks.iter().enumerate() {
            if base.checked_add(bytes).is_some() {
                self.ranges[i] = vis::range(self.entry, self.site, vis::WALK_EXTENT, base, bytes, disposition::UNPROVEN);
            } else {
                self.gap(vis::RANGE_UNKNOWN);
            }
        }
        if masks.is_empty() {
            self.gap(vis::RANGE_UNKNOWN);
            self.wait(masks, vis::WALK_DECISION, U, 0, vis::NO_RANGE);
        }
    }

    fn start(&self) -> Option<u64> {
        (self.entry != 0).then(obs::now)
    }

    fn wait(&self, masks: &[(u64, u64)], reason: u64, seq: u64, elapsed: u64, result: u64) {
        if self.entry == 0 {
            return;
        }
        let (base, bytes) = if let &[(base, bytes)] = masks { (base, bytes) } else { (U, U) };
        let queue = if reason == vis::QUEUE_CATCH_UP { crate::gpu::GFX as u64 } else { U };
        let id = obs::emit(Tag::Wait, self.entry, [reason, queue, seq, kind::SIDE_EFFECT, base, bytes, elapsed, result]);
        if id != 0 {
            for range in self.ranges.into_iter().filter(|&range| range != 0) {
                obs::words(range, vis::WAIT_LINK, &[id]);
            }
        }
    }

    fn port_read(&self, evidence: u64, base: u64, bytes: u64) {
        if self.entry != 0 {
            vis::range(self.entry, self.site, evidence, base, bytes, disposition::OBSERVED);
        }
    }
}

fn wait_masks(masks: &[(u64, u64)], walk: &WalkObservation, trace: Option<&DrawMaskTrace>) {
    if crate::gpu::native_frame::selected() {
        if masks.is_empty() {
            // WalkObservation already reports that no range was resolved.
            return;
        }
        // (The live engine's writers are waited for on their own timelines, each mask on its own.)
        let mut live = None;
        for (range, &(m, n)) in masks.iter().enumerate() {
            let result = if let Some(trace) = trace {
                let before = crate::gpu::FRAMES.load(Ordering::Relaxed);
                live_wait_observed(walk.site, m, n, false, |verdict| {
                    trace.verdict(range, (m, n), before, verdict);
                })
            } else {
                live_wait(walk.site, m, n, false)
            };
            if let Some(r) = result {
                live = Some(match (live, r) {
                    (Some(vis::TIMED_OUT), _) | (_, vis::TIMED_OUT) => vis::TIMED_OUT,
                    (Some(vis::WAITED), _) | (_, vis::WAITED) => vis::WAITED,
                    _ => vis::NO_PENDING,
                });
            }
        }
        if let Some(r) = live {
            walk.wait(masks, vis::WRITER, U, 0, r);
        }
        return;
    }
    if crate::gpu::tune::title_wb() != 0 {
        // (The title table's census: ranges the title reads, `titlemap::note_title_read`.)
        for &(m, n) in masks {
            crate::gpu::titlemap::note_title_read(m, n);
        }
    }
    mask_env();
    if !MASK_WAIT_ON.load(Ordering::Relaxed) {
        if !masks.is_empty() {
            walk.wait(masks, vis::WALK_DECISION, U, 0, vis::DISABLED);
        }
        return;
    }
    // (Only when every mask is blank, as a cull's output reads before it is written, and not
    // for masks found blank once the CP had caught up and their writes landed (empty passes):
    // waiting at every walk cost 2-4% turning at Castlewall, run -140027, and at every blank
    // one ~2%, run -141101.)
    let flip = crate::gpu::FRAMES.load(Ordering::Relaxed);
    // (A write the graphics CP recorded and the GPU has not finished is waited for below: its
    // cull is taken up. One already done may be the last frame's.)
    let done = crate::gpu::exec::done_now();
    let recorded = masks.iter().any(|&(m, n)| crate::gpu::exec::pending_writes(m, n).is_some_and(|s| s > done));
    let all = MASK_ALL.load(Ordering::Relaxed);
    let in_window = !MASK_LOAD_ONLY.load(Ordering::Relaxed) || {
        let l = LOAD_FLIP.load(Ordering::Relaxed);
        l != 0 && flip < l + LOAD_WINDOW_FLIPS
    };
    let sub = MASK_WAIT_SUB.load(Ordering::Relaxed) && in_window && !recorded && !masks.is_empty() && (all || masks.iter().all(|&(m, n)| bytes_blank(m, n, walk)));
    let sub = sub && {
        let known = !all && MASK_KNOWN.load(Ordering::Relaxed) && masks.iter().all(|&(m, _)| known_blank(m, flip));
        if known {
            MASK_SUB_WAITS[3].fetch_add(1, Ordering::Relaxed);
            walk.wait(masks, vis::WALK_DECISION, U, 0, vis::TRUSTED_BLANK);
        }
        !known
    };
    // (Whether the CP had taken up every submission made before this walk: then a cull of this
    // mask, if the title made one, is recorded, and its write is waited for below.)
    let mut caught = false;
    if sub {
        let t = std::time::Instant::now();
        let gr = crate::gpu::flightrec::gpu_read_begin();
        let start = walk.start();
        let w = crate::gpu::wait_gfx_caught_up(std::time::Duration::from_millis(100));
        let elapsed = start.map(|start| obs::now().saturating_sub(start));
        crate::gpu::flightrec::guest_gpu_read(gr);
        match w {
            None => {
                caught = true;
                walk.wait(masks, vis::QUEUE_CATCH_UP, U, 0, vis::ALREADY_COMPLETE);
            }
            Some(ok) => {
                caught = ok;
                MASK_SUB_WAITS[0].fetch_add(1, Ordering::Relaxed);
                MASK_SUB_WAITS[1].fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
                let mut result = vis::WAITED;
                if !ok {
                    MASK_SUB_WAITS[2].fetch_add(1, Ordering::Relaxed);
                    result = wait_result(false, t.elapsed());
                    if result == vis::TIMED_OUT {
                        MASK_SUB_WAITS[4].fetch_add(1, Ordering::Relaxed);
                    }
                }
                if let Some(elapsed) = elapsed {
                    walk.wait(masks, vis::QUEUE_CATCH_UP, U, elapsed, result);
                }
            }
        }
    }
    let latest = masks.iter().filter_map(|&(m, n)| crate::gpu::exec::pending_writes(m, n)).max();
    if let Some(seq) = latest.filter(|&s| s > crate::gpu::exec::done_now()) {
        let t = std::time::Instant::now();
        let gr = crate::gpu::flightrec::gpu_read_begin();
        let start = walk.start();
        let ok = crate::gpu::exec::wait_done_for(seq, std::time::Duration::from_millis(100));
        let elapsed = start.map(|start| obs::now().saturating_sub(start));
        crate::gpu::flightrec::guest_gpu_read(gr);
        MASK_WAITS[0].fetch_add(1, Ordering::Relaxed);
        let waited = t.elapsed();
        MASK_WAITS[1].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
        if !ok {
            MASK_WAITS[2].fetch_add(1, Ordering::Relaxed);
        }
        if let Some(elapsed) = elapsed {
            walk.wait(masks, vis::WRITER, seq, elapsed, wait_result(ok, waited));
        }
    } else if !masks.is_empty() {
        let result = if latest.is_some() { vis::ALREADY_COMPLETE } else { vis::NO_PENDING };
        walk.wait(masks, vis::WRITER, latest.unwrap_or(U), 0, result);
    }
    // (Still blank once the CP had taken up the submissions before the walk and the writes
    // landed: an empty pass, known for a while. Requiring no backlog at all marked few in steady
    // play, where the CP is rarely idle: run -142932.)
    if sub && caught && masks.iter().all(|&(m, n)| bytes_blank(m, n, walk)) {
        for &(m, _) in masks {
            note_known_blank(m, flip);
        }
    }
}

/// Masks found blank once the graphics CP had caught up and their GPU writes had landed (empty
/// passes), by a hash of the address: (address >> 4) << 20 | flip (20 bits). Such a mask walked
/// blank again within KNOWN_BLANK_FLIPS waits for nothing (a collision only costs a wait).
static KNOWN_BLANK: [AtomicU64; 4096] = [const { AtomicU64::new(0) }; 4096];
const KNOWN_BLANK_FLIPS: u64 = 120;

fn known_blank_slot(m: u64) -> &'static AtomicU64 {
    &KNOWN_BLANK[((m >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 52) as usize]
}

fn known_blank(m: u64, flip: u64) -> bool {
    let v = known_blank_slot(m).load(Ordering::Relaxed);
    v != 0 && v >> 20 == (m >> 4) & ((1 << 44) - 1) && flip.wrapping_sub(v) & 0xF_FFFF <= KNOWN_BLANK_FLIPS
}

fn note_known_blank(m: u64, flip: u64) {
    known_blank_slot(m).store(((m >> 4) & ((1 << 44) - 1)) << 20 | (flip & 0xF_FFFF), Ordering::Relaxed);
}

/// The static sections' projected decals (2026-11-20, the equipment menu's wall flicker): each
/// section's decal cull (eboot+0xa20ce0, the "XPR_ProjectedDecalCull" job) has the GPU write a
/// visibility mask, one bit a decal, and stores its pointer at the section's block + 0x160 of the
/// render context's table; the section's decal draws (eboot+0xa20ca0 -> eboot+0xadabb0) walk it on
/// the CPU, unfenced as the meshes' masks are. Read before our GPU's write landed, the mask held
/// none or part of the section's decals: the walls lost their decals for a frame (a flat roughness
/// layer and the lighting with it).
/// Walks: [seen, waited, us, waits given up after 100 ms, no GPU write known, mask blank at the walk].
static DECAL_WAITS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// The decal walks' wait (`decalwait off|on|sub`): 0 none (diagnosis), 1 for the GPU's writes in
/// flight (the default), 2 first for the graphics command processor to take up the title's earlier
/// submissions too.
pub static DECAL_WAIT: AtomicU64 = AtomicU64::new(1);

/// The title's draws of one static section's decals (eboot+0xa20cae, past the walk's early out:
/// rdi the section, rsi the render context): wait for the GPU's writes of the section's decal mask.
pub extern "sysv64" fn decal_mask_wait(regs: *const u64, _arg: u32) {
    let mut walk = WalkObservation::entry(vis::DECAL);
    let r = |i: usize| unsafe { *regs.add(i) };
    let (set, ctx) = (r(7), r(6));
    DECAL_WAITS[0].fetch_add(1, Ordering::Relaxed);
    let mode = DECAL_WAIT.load(Ordering::Relaxed);
    let (Some(tab), Some(idx), Some(info)) = (rd64(ctx + 0x58), rd32(set + 0x198), rd64(set + 0x40)) else {
        walk.inputs(set, ctx, U, None);
        walk.extents(&[]);
        return;
    };
    if tab == 0 || info == 0 {
        walk.inputs(set, ctx, info, None);
        walk.extents(&[]);
        return;
    }
    let (mask, count) = (rd64(tab + 0x160 + idx as u64 * 0x2d0), rd32(info));
    walk.inputs(set, ctx, info, count.map(u64::from));
    let (Some(mask), Some(count)) = (mask, count) else {
        walk.extents(&[]);
        return;
    };
    if mask == 0 || count == 0 {
        walk.extents(&[]);
        return;
    }
    let bytes = (count as u64).div_ceil(32) * 4;
    let masks = [(mask, bytes)];
    walk.extents(&masks);
    if let Some(r) = live_wait(walk.site, mask, bytes, false) {
        walk.wait(&masks, vis::WRITER, U, 0, r);
        return;
    }
    if mode >= 2 {
        let gr = crate::gpu::flightrec::gpu_read_begin();
        let start = walk.start();
        let wall = start.map(|_| std::time::Instant::now());
        let caught = crate::gpu::wait_gfx_caught_up(std::time::Duration::from_millis(100));
        let elapsed = start.map(|start| obs::now().saturating_sub(start));
        crate::gpu::flightrec::guest_gpu_read(gr);
        if let Some((elapsed, wall)) = elapsed.zip(wall) {
            let (elapsed, result) = match caught {
                None => (0, vis::ALREADY_COMPLETE),
                Some(true) => (elapsed, vis::WAITED),
                Some(false) => (elapsed, wait_result(false, wall.elapsed())),
            };
            walk.wait(&masks, vis::QUEUE_CATCH_UP, U, elapsed, result);
        }
    }
    if mode >= 1 {
        match crate::gpu::exec::pending_writes(mask, bytes) {
            Some(seq) if seq > crate::gpu::exec::done_now() => {
                let t = std::time::Instant::now();
                let gr = crate::gpu::flightrec::gpu_read_begin();
                let start = walk.start();
                let ok = crate::gpu::exec::wait_done_for(seq, std::time::Duration::from_millis(100));
                let elapsed = start.map(|start| obs::now().saturating_sub(start));
                crate::gpu::flightrec::guest_gpu_read(gr);
                DECAL_WAITS[1].fetch_add(1, Ordering::Relaxed);
                let waited = t.elapsed();
                DECAL_WAITS[2].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
                if !ok {
                    DECAL_WAITS[3].fetch_add(1, Ordering::Relaxed);
                }
                if let Some(elapsed) = elapsed {
                    walk.wait(&masks, vis::WRITER, seq, elapsed, wait_result(ok, waited));
                }
            }
            Some(seq) => walk.wait(&masks, vis::WRITER, seq, 0, vis::ALREADY_COMPLETE),
            None => {
                DECAL_WAITS[4].fetch_add(1, Ordering::Relaxed);
                walk.wait(&masks, vis::WRITER, U, 0, vis::NO_PENDING);
            }
        }
    } else {
        walk.wait(&masks, vis::WALK_DECISION, U, 0, vis::DISABLED);
    }
    // (Read in place: an allocation a walk, in normal play, for this counter only, and a count
    // read from guest memory unbounded; the release review of 2026-11-20 night.)
    if mask_blank(mask, count as u64, &walk) {
        DECAL_WAITS[5].fetch_add(1, Ordering::Relaxed);
    }
}

/// Whether the `n` bytes at `m` (at most 8 KiB) are all zero, read in place.
fn bytes_blank(m: u64, n: u64, walk: &WalkObservation) -> bool {
    if n == 0 || n > 8192 || !crate::gpu::cp::guest_readable(m, n) {
        return false;
    }
    let b = unsafe { std::slice::from_raw_parts(m as *const u8, n as usize) };
    if walk.entry == 0 {
        return b.iter().all(|&x| x == 0);
    }
    let first = b.iter().position(|&x| x != 0);
    walk.port_read(vis::PORT_BYTES_BLANK, m, first.map_or(n, |i| i as u64 + 1));
    first.is_none()
}

/// Whether the first `count` bits at `m` (at most 65,536) are all clear, read in place.
fn mask_blank(m: u64, count: u64, walk: &WalkObservation) -> bool {
    if count == 0 || count > 1 << 16 {
        return false;
    }
    let words = count.div_ceil(64) as usize;
    if !crate::gpu::cp::guest_readable(m, 8 * words as u64) {
        return false;
    }
    let w = unsafe { std::slice::from_raw_parts(m as *const u64, words) };
    let clear = |(k, &x): (usize, &u64)| {
        x & if (k as u64 + 1) * 64 <= count { u64::MAX } else { (1u64 << (count % 64)) - 1 } == 0
    };
    if walk.entry == 0 {
        return w.iter().enumerate().all(clear);
    }
    let first = w.iter().enumerate().position(|item| !clear(item));
    walk.port_read(vis::PORT_MASK_BLANK, m, 8 * first.map_or(words, |i| i + 1) as u64);
    first.is_none()
}

/// Diagnosis (`DS_CULLREAD_DIAG`): per view mask (its address), the bits the culls' walk found;
/// the reads' walks against them: [the same, changed].
static WALKED: parking_lot::Mutex<Option<std::collections::HashMap<u64, u64>>> = parking_lot::Mutex::new(None);
static MASK_CMP: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Diagnosis (`DS_CULLREAD_DIAG`, 2026-11-18 night): per cull mask, its words at the culls' walk
/// (and when); the draws' walks of that mask against them, word for word: [the same, changed,
/// logged].
static WALKED_WORDS: parking_lot::Mutex<Option<std::collections::HashMap<u64, (Vec<u64>, f64)>>> = parking_lot::Mutex::new(None);
static MASK_CMP_DRAW: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn mask_words(m: u64, count: u64, walk: &WalkObservation) -> Option<Vec<u64>> {
    let words = count.div_ceil(64) as usize;
    if words == 0 || !crate::gpu::cp::guest_readable(m, 8 * words as u64) {
        return None;
    }
    let w = unsafe { std::slice::from_raw_parts(m as *const u64, words) };
    let values = w.iter().enumerate().map(|(k, &x)| x & if (k as u64 + 1) * 64 <= count { u64::MAX } else { (1u64 << (count % 64)) - 1 }).collect();
    walk.port_read(vis::PORT_DIAG_WORDS, m, 8 * words as u64);
    Some(values)
}

fn mask_bits(m: u64, count: u64, walk: &WalkObservation) -> u64 {
    let words = count.div_ceil(64) as usize;
    if words == 0 || !crate::gpu::cp::guest_readable(m, 8 * words as u64) {
        return 0;
    }
    let w = unsafe { std::slice::from_raw_parts(m as *const u64, words) };
    let bits = w.iter().enumerate().map(|(k, &x)| (x & if (k as u64 + 1) * 64 <= count { u64::MAX } else { (1u64 << (count % 64)) - 1 }).count_ones() as u64).sum();
    walk.port_read(vis::PORT_DIAG_BITS, m, 8 * words as u64);
    bits
}

fn diag_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| holds() && std::env::var_os("DS_CULLREAD_DIAG").is_some())
}

/// The title's index culls of one object set (eboot+0xa1f560, its entry: rdi the set, rsi the
/// render context, rdx the cull pass's descriptor): the view mask they walk.
pub extern "sysv64" fn mask_wait_cull(regs: *const u64, _arg: u32) {
    let mut walk = WalkObservation::entry(vis::VIEW_CULL);
    let r = |i: usize| unsafe { *regs.add(i) };
    let (set, ctx, desc) = (r(7), r(6), r(2));
    let (Some(kind), Some(idx)) = (rd32(desc + 0x44), rd32(desc + 0x48)) else {
        walk.inputs(set, ctx, desc, None);
        walk.gap(vis::DESCRIPTOR_UNKNOWN);
        walk.extents(&[]);
        return;
    };
    let (masks, count) = masks_of(set, ctx, &[mask_slot(kind, idx as i32)]);
    walk.inputs(set, ctx, desc, count);
    walk.extents(&masks);
    wait_masks(&masks, &walk, None);
    if diag_on() {
        if let Some(&(m, _)) = masks.first() {
            WALKED.lock().get_or_insert_with(std::collections::HashMap::new).insert(m, mask_bits(m, count.unwrap_or(0), &walk));
            if let Some(w) = mask_words(m, count.unwrap_or(0), &walk) {
                WALKED_WORDS.lock().get_or_insert_with(std::collections::HashMap::new).insert(m, (w, crate::log::elapsed_ms()));
            }
        }
    }
}

/// The title's culling reads of one object set (eboot+0xa1f020, its entry: rdi the set, rsi the
/// render context, rdx the draw pass's descriptor, whose +8 is the cull pass's): the view mask and
/// the source pass mask they walk.
pub extern "sysv64" fn mask_wait_read(regs: *const u64, _arg: u32) {
    let mut walk = WalkObservation::entry(vis::VIEW_READ);
    let r = |i: usize| unsafe { *regs.add(i) };
    let (set, ctx, draw) = (r(7), r(6), r(2));
    let Some(cull) = rd64(draw + 8).filter(|&c| c != 0) else {
        walk.inputs(set, ctx, draw, None);
        walk.gap(vis::DESCRIPTOR_UNKNOWN);
        walk.extents(&[]);
        return;
    };
    let (Some(kind), Some(idx), Some(pass)) = (rd32(cull + 0x44), rd32(cull + 0x48), rd32(draw + 0x20)) else {
        walk.inputs(set, ctx, draw, None);
        walk.gap(vis::DESCRIPTOR_UNKNOWN);
        walk.extents(&[]);
        return;
    };
    let (masks, count) = masks_of(set, ctx, &[mask_slot(kind, idx as i32), READ_PASS_SLOT.get(pass as usize).copied().flatten()]);
    walk.inputs(set, ctx, draw, count);
    walk.extents(&masks);
    wait_masks(&masks, &walk, None);
    if diag_on() {
        if let Some(&(m, _)) = masks.first() {
            if let Some(b) = WALKED.lock().as_mut().and_then(|w| w.remove(&m)) {
                MASK_CMP[(b != mask_bits(m, count.unwrap_or(0), &walk)) as usize].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

fn observe_draw(regs: *const u64, set: u64, ctx: u64, draw: u64, cull: u64, draw_fields: (u64, u64), view_fields: (u64, u64)) {
    use crate::gpu::native_observe::{self as obs, Tag, U, code, upper};
    let site = code::upper::DRAW_WALK;
    let id = upper::invocation(site, unsafe { *regs.add(4) }, true, ctx, U, false);
    if id == 0 {
        return;
    }
    let (draw_kind, draw_index) = draw_fields;
    let (view_kind, view_index) = view_fields;
    obs::emit(Tag::Identity, id, [set, U, U, U, U, draw, U, U]);
    obs::words(id, code::words::SITE, &[draw_kind, draw_index, cull, view_kind, view_index]);
    upper::missing(id, site, &[draw_kind, draw_index, cull]);
    if cull != 0 {
        upper::missing(id, site, &[view_kind, view_index]);
    }
    upper::gap(id, site, code::upper::NO_CURSOR, 1);
}

/// `DS_NATIVE_MASK_WALK=on` samples from boot. A positive decimal flip delays only the success samples.
fn mask_walk_sample_from() -> Option<u64> {
    static FROM: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *FROM.get_or_init(|| {
        let setting = std::env::var("DS_NATIVE_MASK_WALK").ok()?;
        if setting == "on" {
            Some(0)
        } else {
            setting.parse().ok().filter(|&flip| flip > 0)
        }
    })
}

const MASK_WALK_SAMPLES: u64 = 4;

struct MaskWalkBudget {
    samples: [AtomicU64; 3],
    first_stop: std::sync::Once,
}

impl MaskWalkBudget {
    const fn new() -> Self {
        Self {
            samples: [const { AtomicU64::new(0) }; 3],
            first_stop: std::sync::Once::new(),
        }
    }

    fn report(&self, count: u64, sample: bool, stop: bool, write: impl FnOnce()) {
        if stop {
            // The first actual stop is written before any traced contender enters the fatal path.
            self.first_stop.call_once(write);
        } else if sample {
            let class = (count != 0) as usize + (count > 32) as usize;
            if self.samples[class]
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                    (n < MASK_WALK_SAMPLES).then(|| n + 1)
                })
                .is_ok()
            {
                write();
            }
        }
    }
}

struct DrawMaskTrace {
    sample_from: u64,
    set: u64,
    ctx: u64,
    draw: u64,
    cull: u64,
    draw_view: (u32, u32),
    cull_view: Option<(u32, u32)>,
    count: u64,
    sources: [Option<MaskSource>; 2],
}

impl DrawMaskTrace {
    fn verdict(
        &self,
        range: usize,
        (start, wait_bytes): (u64, u64),
        before: u64,
        verdict: crate::gpu::native_frame::live::Wait,
    ) {
        static BUDGET: MaskWalkBudget = MaskWalkBudget::new();
        let Some(source) = self.sources[range] else {
            return;
        };
        let (role, descriptor, (view_kind, view_index)) = if source.request == 0 {
            ("draw", self.draw, self.draw_view)
        } else if let Some(view) = self.cull_view {
            ("cull", self.cull, view)
        } else {
            return;
        };
        let stop = verdict.stop_name().is_some();
        BUDGET.report(
            self.count,
            before >= self.sample_from,
            stop,
            || {
                let after = crate::gpu::FRAMES.load(Ordering::Relaxed);
                let Self { set, ctx, draw, cull, count, .. } = self;
                let MaskSource { slot, set_index, table_block, .. } = source;
                let footprint = mask_footprint(*count);
                let site = vis::VIEW_DRAW;
                let view_index = view_index as i32;
                let (action, level) = if stop {
                    ("stop", crate::log::Level::Error)
                } else {
                    let next = self.sources.get(range + 1).is_some_and(Option::is_some);
                    (if next { "next_mask" } else { "permit_walk" }, crate::log::Level::Info)
                };
                if crate::log::enabled(level) {
                    crate::log::write(level, format_args!(
                        "NFRAME LIVE mask_walk site={site:#x} range={start:#x}+{wait_bytes:#x} flip_before={before} flip_after={after} set={set:#x} set_index={set_index} ctx={ctx:#x} draw={draw:#x} cull={cull:#x} request={role} descriptor={descriptor:#x} view_kind={view_kind} view_index={view_index} table_block={table_block:#x} slot={slot} range_index={range} raw_count={count} footprint_bytes={footprint} verdict={verdict:?} action={action} title_deref=unobserved",
                    ));
                }
            },
        );
    }
}

/// The title's draws of one object set's pass (eboot+0xa1f290, its entry: rdi the set, rsi the
/// render context, rdx the draw pass's descriptor): the pass's view mask and, with GPU culling,
/// the cull pass's.
pub extern "sysv64" fn mask_wait_draw(regs: *const u64, _arg: u32) {
    let upper = obs::capture(obs::group::UPPER);
    let mut walk = WalkObservation::entry(vis::VIEW_DRAW);
    let r = |i: usize| unsafe { *regs.add(i) };
    let (set, ctx, draw) = (r(7), r(6), r(2));
    let fields = (rd32(draw + 0x20), rd32(draw + 0x24));
    let (Some(kind), Some(idx)) = fields else {
        if upper {
            observe_draw(regs, set, ctx, draw, U, (fields.0.map_or(U, u64::from), fields.1.map_or(U, u64::from)), (U, U));
        }
        walk.inputs(set, ctx, draw, None);
        walk.gap(vis::DESCRIPTOR_UNKNOWN);
        walk.extents(&[]);
        return;
    };
    let cull_read = rd64(draw + 8);
    let cull = cull_read.unwrap_or(0);
    let view = if cull != 0 { rd32(cull + 0x44).zip(rd32(cull + 0x48)) } else { None };
    let cull_slot = view.and_then(|(k, i)| mask_slot(k, i as i32));
    if upper {
        observe_draw(regs, set, ctx, draw, cull_read.unwrap_or(U), (kind.into(), idx.into()),
            view.map_or((U, U), |(k, i)| (k.into(), i.into())));
    }
    let slots = [mask_slot(kind, idx as i32), cull_slot];
    let mut trace = mask_walk_sample_from().map(|sample_from| DrawMaskTrace {
        sample_from,
        set,
        ctx,
        draw,
        cull,
        draw_view: (kind, idx),
        cull_view: view,
        count: 0,
        sources: [None; 2],
    });
    let (masks, count) = if let Some(trace) = trace.as_mut() {
        let mut sources = trace.sources.iter_mut();
        let (masks, count) = masks_of_with(set, ctx, &slots, |source| {
            if let Some(out) = sources.next() {
                *out = Some(source);
            }
        });
        trace.count = count.unwrap_or(0);
        (masks, count)
    } else {
        masks_of(set, ctx, &slots)
    };
    walk.inputs(set, ctx, draw, count);
    walk.extents(&masks);
    wait_masks(&masks, &walk, trace.as_ref());
    if diag_on() && cull_slot.is_some() {
        let (cm, count) = masks_of(set, ctx, &[cull_slot]);
        if let (Some(&(m, _)), Some(count)) = (cm.first(), count) {
            let now = mask_words(m, count, &walk);
            let g = WALKED_WORDS.lock();
            if let (Some((then, at)), Some(now)) = (g.as_ref().and_then(|t| t.get(&m)), now) {
                let changed: u32 = then.iter().zip(now.iter()).map(|(a, b)| (a ^ b).count_ones()).sum::<u32>() + (then.len() != now.len()) as u32;
                MASK_CMP_DRAW[(changed != 0) as usize].fetch_add(1, Ordering::Relaxed);
                if changed != 0 && MASK_CMP_DRAW[2].fetch_add(1, Ordering::Relaxed) < 2000 {
                    crate::info!("cull read: the draws walked cull mask {m:#x} with {changed} of its {count} bits changed since the culls' walk ({:.1} ms before)", crate::log::elapsed_ms() - at);
                }
            }
        }
    }
}

/// The original hold followed by the displaced comparison on an unarmed boot.
pub fn hold_code(counter: u64) -> Vec<u8> {
    hold_code_with(counter, holds())
}

fn hold_code_with(counter: u64, holding: bool) -> Vec<u8> {
    let assemble = || -> Result<Vec<u8>, IcedError> {
        let mut a = CodeAssembler::new(64)?;
        hold_body(&mut a, counter, false, None, holding)?;
        a.assemble(0)
    };
    assemble().expect("culling read hold: assembly")
}

#[repr(C)]
struct DepthObservation {
    array: u64,
    index: u64,
    gate_seq: u64,
    completed: u64,
    pending_seq: u64,
    elapsed: u64,
    result: u64,
    port_dwords: u64,
    held: u64,
}

const DEPTH_FRAME: i32 = std::mem::size_of::<DepthObservation>() as i32;
const GATE_SEQ: i32 = std::mem::offset_of!(DepthObservation, gate_seq) as i32;
const COMPLETED: i32 = std::mem::offset_of!(DepthObservation, completed) as i32;
const PENDING_SEQ: i32 = std::mem::offset_of!(DepthObservation, pending_seq) as i32;
const ELAPSED: i32 = std::mem::offset_of!(DepthObservation, elapsed) as i32;
const DEPTH_RESULT: i32 = std::mem::offset_of!(DepthObservation, result) as i32;
const PORT_DWORDS: i32 = std::mem::offset_of!(DepthObservation, port_dwords) as i32;
const HELD: i32 = std::mem::offset_of!(DepthObservation, held) as i32;

// Preserve x87, SSE and any enabled AVX or AVX-512 state. Compute the standard
// XSAVE layout at boot. Hosts without extended vector state use the old frame.
#[derive(Clone, Copy)]
pub(crate) struct VectorState {
    mask: u32,
    bytes: i32,
}

pub(crate) fn vector_state() -> Option<VectorState> {
    use std::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv};

    if __cpuid(1).ecx & (1 << 27) == 0 {
        return None;
    }
    let mask = unsafe { _xgetbv(0) } as u32 & 0xe7;
    if mask & !3 == 0 {
        return None;
    }
    let mut bytes = 576;
    for feature in [2, 5, 6, 7] {
        if mask & (1 << feature) != 0 {
            let layout = __cpuid_count(0xd, feature);
            bytes = bytes.max(layout.ebx + layout.eax);
        }
    }
    Some(VectorState { mask, bytes: bytes as i32 })
}

pub(crate) fn save_vector(a: &mut CodeAssembler, state: Option<VectorState>) -> Result<(), IcedError> {
    use iced_x86::code_asm::{eax, edx, ptr, qword_ptr, rsp};

    if let Some(state) = state {
        a.and(rsp, -64)?;
        a.sub(rsp, (state.bytes + 63) & !63)?;
        for offset in (512..576).step_by(8) {
            a.mov(qword_ptr(rsp + offset), 0)?;
        }
        a.mov(eax, state.mask)?;
        a.xor(edx, edx)?;
        a.xsave64(ptr(rsp))?;
    } else {
        a.and(rsp, -16)?;
        a.sub(rsp, 512)?;
        a.fxsave64(ptr(rsp))?;
    }
    Ok(())
}

pub(crate) fn restore_vector(a: &mut CodeAssembler, state: Option<VectorState>) -> Result<(), IcedError> {
    use iced_x86::code_asm::{eax, edx, ptr, rsp};

    if let Some(state) = state {
        a.mov(eax, state.mask)?;
        a.xor(edx, edx)?;
        a.xrstor64(ptr(rsp))?;
    } else {
        a.fxrstor64(ptr(rsp))?;
    }
    Ok(())
}

/// Replacement for the fingerprinted compare. At zero it replays the
/// original insert and the displaced bytes.
pub(crate) fn hold_observe_code(counter: u64, compare: &[u8]) -> Result<(Vec<u8>, u64), IcedError> {
    hold_observe_code_with(counter, compare, holds())
}

fn hold_observe_code_with(counter: u64, compare: &[u8], holding: bool) -> Result<(Vec<u8>, u64), IcedError> {
    use iced_x86::code_asm::*;

    let mut a = CodeAssembler::new(64)?;
    let mut original = a.create_label();
    let mut exit = a.create_label();
    let state = vector_state();

    // Both branches overwrite the incoming flags at the title comparison.
    a.lea(rsp, ptr(rsp - 0x80))?;
    a.push(rax)?;
    a.mov(rax, obs::group_word())?;
    a.test(dword_ptr(rax), obs::group::VISIBILITY)?;
    a.jz(original)?;
    a.mov(rax, obs::capture_word())?;
    a.cmp(dword_ptr(rax), 0)?;
    a.jz(original)?;
    a.pop(rax)?;

    a.lea(rsp, ptr(rsp - DEPTH_FRAME))?;
    a.mov(qword_ptr(rsp), r10)?;
    a.mov(qword_ptr(rsp + 8), rbx)?;
    for offset in [GATE_SEQ, COMPLETED, PENDING_SEQ] {
        a.mov(qword_ptr(rsp + offset), -1)?;
    }
    a.mov(qword_ptr(rsp + ELAPSED), 0)?;
    a.mov(qword_ptr(rsp + DEPTH_RESULT), vis::FAST as i32)?;
    a.mov(qword_ptr(rsp + PORT_DWORDS), 0)?;
    a.mov(qword_ptr(rsp + HELD), 0)?;

    hold_body(&mut a, counter, true, state, holding)?;
    let mut compare_ip = a.create_label();
    a.set_label(&mut compare_ip)?;
    a.db(compare)?;
    a.pushfq()?;
    for r in [rax, rcx, rdx, rsi, rdi, r8, r9, r10, r11, rbp] {
        a.push(r)?;
    }
    a.mov(rbp, rsp)?;
    save_vector(&mut a, state)?;
    a.lea(rdi, ptr(rbp + 88))?;
    a.lea(rsi, ptr(r10 + rbx * 4))?;
    a.mov(rdx, qword_ptr(rbp + 80))?;
    a.shr(rdx, 6)?;
    a.and(edx, 1)?;
    a.mov(rax, record_depth as *const () as u64)?;
    a.call(rax)?;
    restore_vector(&mut a, state)?;
    a.mov(rsp, rbp)?;
    for r in [rbp, r11, r10, r9, r8, rdi, rsi, rdx, rcx, rax] {
        a.pop(r)?;
    }
    a.popfq()?;
    a.lea(rsp, ptr(rsp + DEPTH_FRAME + 0x80))?;
    a.jmp(exit)?;

    a.set_label(&mut original)?;
    a.pop(rax)?;
    a.lea(rsp, ptr(rsp + 0x80))?;
    hold_body(&mut a, counter, false, None, holding)?;
    a.db(compare)?;
    a.set_label(&mut exit)?;
    a.nop()?;
    let built = a.assemble_options(0, iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS)?;
    let offset = built.label_ip(&compare_ip)?;
    Ok((built.inner.code_buffer, offset))
}

extern "sysv64" fn record_depth(o: &DepthObservation, effective: u64, zero: u64) {
    if !obs::capture(obs::group::VISIBILITY) {
        return;
    }
    let start = obs::now();
    let logical = o.array.wrapping_add(o.index.wrapping_mul(4));
    let id = vis::range(0, vis::DEPTH, vis::TITLE_COMPARE, logical, 4, disposition::OBSERVED);
    if id == 0 {
        return;
    }
    // Effective address, zero predicate, held flag, original array, dword index.
    obs::words(id, vis::DEPTH_COMPARE, &[effective, zero, o.held, o.array, o.index]);
    // Inline array sequence, checked completion bound, slow-path candidate, outcome.
    obs::words(id, vis::DEPTH_WRITER, &[o.gate_seq, o.completed, o.pending_seq, o.result]);
    if o.result == vis::WAITED || o.result == vis::TIMED_OUT || o.result == vis::NOT_COMPLETED {
        obs::emit(Tag::Wait, id, [vis::WRITER, U, o.pending_seq, kind::DRAW, logical, 4, o.elapsed, o.result]);
    }
    if o.port_dwords != 0 {
        vis::range(id, vis::DEPTH, vis::PORT_READ, logical, o.port_dwords * 4, disposition::OBSERVED);
    }
    // Callback body only. The trampoline and this row add further cost.
    obs::words(id, vis::DEPTH_COST, &[obs::now().saturating_sub(start)]);
}

/// Whether the inline read inserts hold a zero read for a record read non-zero lately (the old core's boot): not in a native boot.
fn holds() -> bool {
    !crate::gpu::native_frame::selected()
}

/// With an observation frame, the caller already stepped over the red zone.
fn hold_body(a: &mut CodeAssembler, counter: u64, observed: bool, xstate: Option<VectorState>, holding: bool) -> Result<(), IcedError> {
    use iced_x86::code_asm::*;

    let wait = match (holding, observed) {
        (true, true) => read_wait_observed as *const () as u64,
        (true, false) => read_wait as *const () as u64,
        (false, true) => native_depth_wait_observed as *const () as u64,
        (false, false) => native_depth_wait as *const () as u64,
    };
    let mut done_l = a.create_label();
    let mut hold = holding.then(|| a.create_label());
    if !observed {
        a.lea(rsp, ptr(rsp - 0x80))?;
    }
    a.push(rax)?;
    a.push(rcx)?;
    a.push(rdx)?;
    if let Some(hold) = hold {
        let mut slow = a.create_label();
        // The old core can skip the call when its latest array writer has completed.
        a.mov(rax, &ARRAY as *const AtomicU64 as u64)?;
        a.cmp(r10, qword_ptr(rax))?;
        a.jne(slow)?;
        a.mov(rax, &ARRAY_SEQ as *const AtomicU64 as u64)?;
        a.mov(rax, qword_ptr(rax))?;
        a.mov(rcx, crate::gpu::exec::done_atomic_addr())?;
        if observed {
            a.mov(rcx, qword_ptr(rcx))?;
            a.mov(qword_ptr(rsp + 24 + GATE_SEQ), rax)?;
            a.mov(qword_ptr(rsp + 24 + COMPLETED), rcx)?;
            a.cmp(rax, rcx)?;
        } else {
            a.cmp(rax, qword_ptr(rcx))?;
        }
        a.jbe(hold)?;
        a.set_label(&mut slow)?;
    }
    if observed {
        a.mov(qword_ptr(rsp + 24 + DEPTH_RESULT), -1)?;
    }
    // Preserve the other caller-saved registers, rbx, rbp and vector state.
    for r in [rsi, rdi, r8, r9, r10, r11, rbx, rbp] {
        a.push(r)?;
    }
    a.mov(rbp, rsp)?;
    save_vector(a, xstate)?;
    a.mov(rdi, r10)?;
    if holding {
        if observed {
            a.lea(rsi, ptr(rbp + 88))?;
        }
    } else {
        a.mov(rsi, rbx)?;
        if observed {
            a.lea(rdx, ptr(rbp + 88))?;
        }
    }
    a.mov(rax, wait)?;
    a.call(rax)?;
    restore_vector(a, xstate)?;
    a.mov(rsp, rbp)?;
    for r in [rbp, rbx, r11, r10, r9, r8, rdi, rsi] {
        a.pop(r)?;
    }
    // The hold hands the title a static 1 for a read of 0: a default for output the GPU has not written. A native engine hands the game
    // what the GPU wrote or nothing (`live::Hooks`): no hold in a native boot.
    if let Some(mut hold) = hold {
        let (tab, flip, one) = hold_addrs();
        let mut zero = a.create_label();
        a.set_label(&mut hold)?;
        a.cmp(rbx, HOLD_LEN as i32)?;
        a.jae(done_l)?;
        // The entry: slot (r10 * HASH) >> (64 - SLOT_BITS), then the record.
        a.mov(rax, HASH)?;
        a.imul_2(rax, r10)?;
        a.shr(rax, 64 - SLOT_BITS)?;
        a.shl(rax, HOLD_BITS)?;
        a.add(rax, rbx)?;
        a.mov(rdx, tab)?;
        a.lea(rdx, ptr(rdx + rax * 8))?;
        a.mov(rcx, flip)?;
        a.mov(ecx, dword_ptr(rcx))?;
        a.mov(eax, dword_ptr(r10 + rbx * 4))?;
        if observed {
            a.mov(qword_ptr(rsp + 24 + PORT_DWORDS), 1)?;
        }
        a.test(eax, eax)?;
        a.jz(zero)?;
        // Seen: (flip << 32) | r10's low half.
        a.shl(rcx, 32)?;
        a.mov(eax, r10d)?;
        a.or(rax, rcx)?;
        a.mov(qword_ptr(rdx), rax)?;
        a.jmp(done_l)?;
        a.set_label(&mut zero)?;
        // Only a blank record (the clear's state; a culled object's record keeps its other
        // words) ...
        a.mov(eax, dword_ptr(r10 + rbx * 4 + 4))?;
        a.or(eax, dword_ptr(r10 + rbx * 4 + 8))?;
        a.or(eax, dword_ptr(r10 + rbx * 4 + 12))?;
        a.or(eax, dword_ptr(r10 + rbx * 4 + 16))?;
        if observed {
            a.mov(qword_ptr(rsp + 24 + PORT_DWORDS), 5)?;
        }
        a.jnz(done_l)?;
        // ... read non-zero lately in the same array.
        a.mov(rax, qword_ptr(rdx))?;
        a.test(rax, rax)?;
        a.jz(done_l)?;
        a.cmp(eax, r10d)?;
        a.jne(done_l)?;
        a.shr(rax, 32)?;
        a.sub(ecx, eax)?;
        a.cmp(ecx, HOLD_FLIPS as i32)?;
        a.ja(done_l)?;
        a.mov(rax, counter)?;
        a.lock().inc(qword_ptr(rax))?;
        if observed {
            a.mov(qword_ptr(rsp + 24 + HELD), 1)?;
        }
        a.mov(r10, one)?;
        a.lea(rax, ptr(rbx * 4))?;
        a.sub(r10, rax)?;
    }
    a.set_label(&mut done_l)?;
    a.pop(rdx)?;
    a.pop(rcx)?;
    a.pop(rax)?;
    if !observed {
        a.lea(rsp, ptr(rsp + 0x80))?;
    }
    Ok(())
}

/// Diagnosis: per flip, each array's reads, zeros and holds; mode 2's sampled holds (still 0,
/// refilled) and the refills' total wait.
static FLIP: AtomicU64 = AtomicU64::new(0);
static SAMPLED: AtomicU64 = AtomicU64::new(0);
static REFILL: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static REFILL_US: AtomicU64 = AtomicU64::new(0);
/// Mode 9: per record (its index), the first-instance field last read, and per flip [reads whose
/// record now holds another first instance, of those reading 0, zero reads whose record kept it].
fn last_first() -> &'static [std::sync::atomic::AtomicU32] {
    static T: std::sync::OnceLock<Box<[std::sync::atomic::AtomicU32]>> = std::sync::OnceLock::new();
    T.get_or_init(|| (0..(HOLD_LEN as usize) / 5 + 1).map(|_| std::sync::atomic::AtomicU32::new(0)).collect())
}
static MOVED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Mode 10, per flip: [the graphics queue's backlog at the first read (u64::MAX: none yet), the
/// largest, set zero reads seen lately with a backlog, without].
static BACKLOG: [AtomicU64; 4] = [AtomicU64::new(u64::MAX), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
/// Mode 8: the lowest and highest first-dword index of the flip's set zero reads seen lately.
static SET_SEEN_IDX: [AtomicU64; 2] = [AtomicU64::new(u64::MAX), AtomicU64::new(0)];
/// Zero reads by (record blank, read non-zero within `HOLD_FLIPS`): index blank << 1 | seen.
static ZERO_KIND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static STATS: parking_lot::Mutex<Vec<(u64, u64, u64, u64)>> = parking_lot::Mutex::new(Vec::new());

fn mode() -> u32 {
    static M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("DS_CULLREAD_DIAG").ok().and_then(|v| v.parse().ok()).unwrap_or(1))
}

/// Mode 4 and 5's waits: reads that found GPU writes to the array in flight, their total wait
/// (us), waits that timed out.
static WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Mode 7's waits for the graphics command processor to take up the title's submissions made
/// before the read: reads that waited, total us, waits given up (a label poll or 100 ms).
static SUB_WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Mode 7: the read waits until the graphics command processor has run every title submission
/// queued before it (the culls the title submitted earlier in the frame recorded and handed to
/// the GPU), unless it polls a label (at most 100 ms).
fn wait_submitted() {
    let t = std::time::Instant::now();
    match crate::gpu::wait_gfx_caught_up(std::time::Duration::from_millis(100)) {
        None => {}
        Some(ok) => {
            SUB_WAITS[0].fetch_add(1, Ordering::Relaxed);
            SUB_WAITS[1].fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
            if !ok {
                SUB_WAITS[2].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// Modes 4, 5 and 7: the read waits until the GPU work in flight that writes the array (its
/// 75,000 dwords from r10) has completed, at most 100 ms (the title's reads then see the
/// culling's whole result for the work submitted so far, as the console's timing gives them).
fn wait_pending(r10: u64) {
    let Some(seq) = crate::gpu::exec::pending_writes(r10, 75_000 * 4) else { return };
    if seq <= crate::gpu::exec::done_now() {
        return;
    }
    let t = std::time::Instant::now();
    let ok = crate::gpu::exec::wait_done_for(seq, std::time::Duration::from_millis(100));
    WAITS[0].fetch_add(1, Ordering::Relaxed);
    WAITS[1].fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
    if !ok {
        WAITS[2].fetch_add(1, Ordering::Relaxed);
    }
}

/// Diagnosis: at the read (before it), the hold of `hold_code` (unless mode 0 or 5) and the log.
pub extern "sysv64" fn read_hook(regs: *const u64, _arg: u32) {
    if !holds() {
        return;
    }
    let r = |i: usize| unsafe { *regs.add(i) };
    let (rbx, r10) = (r(3), r(10));
    if mode() == 7 {
        wait_submitted();
    }
    if mode() >= 4 {
        wait_pending(r10);
    }
    let v = unsafe { std::ptr::read_volatile(r10.wrapping_add(rbx.wrapping_mul(4)) as *const u32) };
    let flip = crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed);
    let last = FLIP.swap(flip, Ordering::Relaxed);
    let mut held = false;
    // Zero reads: is the whole 20-byte record zero (the clear's state) or are its other words
    // set (instances, first index or instance: written for a culled object)?
    let w = |k: u64| unsafe { std::ptr::read_volatile(r10.wrapping_add(rbx.wrapping_mul(4) + 4 * k) as *const u32) };
    let blank = v == 0 && (1..5).all(|k| w(k) == 0);
    if v == 0 {
        let seen = rbx < HOLD_LEN as u64 && {
            let e = entry(r10, rbx).load(Ordering::Relaxed);
            e != 0 && e & 0xFFFF_FFFF == r10 & 0xFFFF_FFFF && (flip as u32).wrapping_sub((e >> 32) as u32) <= HOLD_FLIPS
        };
        ZERO_KIND[(blank as usize) << 1 | seen as usize].fetch_add(1, Ordering::Relaxed);
        if mode() == 10 && !blank && seen {
            let b = crate::gpu::gfx_backlog();
            BACKLOG[if b > 0 { 2 } else { 3 }].fetch_add(1, Ordering::Relaxed);
        }
        if mode() == 9 && !blank && rbx < HOLD_LEN as u64 && rbx % 5 == 0 {
            let first = w(4);
            let prev = last_first()[(rbx / 5) as usize].load(Ordering::Relaxed);
            MOVED[if prev != 0 && prev != first { 1 } else { 2 }].fetch_add(1, Ordering::Relaxed);
        }
        // Mode 8: a set record read 0 though non-zero lately: one in 4 is read again for up
        // to 3 ms (a count that lands later, or one the culls computed as 0?), and the record
        // indices of these reads are kept for the flip's line.
        if mode() == 8 && !blank && seen {
            SET_SEEN_IDX[0].fetch_min(rbx, Ordering::Relaxed);
            SET_SEEN_IDX[1].fetch_max(rbx, Ordering::Relaxed);
            if SAMPLED.fetch_add(1, Ordering::Relaxed) % 4 == 0 {
                let t = std::time::Instant::now();
                let a = r10.wrapping_add(rbx.wrapping_mul(4)) as *const u32;
                while unsafe { std::ptr::read_volatile(a) } == 0 && t.elapsed() < std::time::Duration::from_millis(3) {
                    std::hint::spin_loop();
                }
                let filled = unsafe { std::ptr::read_volatile(a) } != 0;
                REFILL[filled as usize].fetch_add(1, Ordering::Relaxed);
                if filled {
                    REFILL_US.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
                }
            }
        }
        if rbx == 0 && mode() == 3 {
            crate::info!("cull read: flip {flip}: record 0 reads 0: [{} {} {} {}] after it", w(1), w(2), w(3), w(4));
        }
    }
    if mode() == 10 {
        let b = crate::gpu::gfx_backlog();
        let _ = BACKLOG[0].compare_exchange(u64::MAX, b, Ordering::Relaxed, Ordering::Relaxed);
        BACKLOG[1].fetch_max(b, Ordering::Relaxed);
    }
    // Mode 9: the record's first instance against the one it held at its last read.
    if mode() == 9 && rbx < HOLD_LEN as u64 && rbx % 5 == 0 {
        let first = w(4);
        if first != 0 || v != 0 {
            let prev = last_first()[(rbx / 5) as usize].swap(first, Ordering::Relaxed);
            if prev != 0 && prev != first {
                MOVED[0].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    if mode() != 0 && mode() != 5 && rbx < HOLD_LEN as u64 {
        let e = entry(r10, rbx);
        if v != 0 {
            e.store((flip << 32) | (r10 & 0xFFFF_FFFF), Ordering::Relaxed);
        } else if blank {
            let seen = e.load(Ordering::Relaxed);
            if seen != 0 && seen & 0xFFFF_FFFF == r10 & 0xFFFF_FFFF && (flip as u32).wrapping_sub((seen >> 32) as u32) <= HOLD_FLIPS {
                held = true;
                // Mode 2: one held read in 16 is read again for up to 2 ms: does the GPU's
                // refill reach it (a read inside the clear's window) or does it stay 0 (a cull)?
                if mode() == 2 && SAMPLED.fetch_add(1, Ordering::Relaxed) % 16 == 0 {
                    let t = std::time::Instant::now();
                    let a = r10.wrapping_add(rbx.wrapping_mul(4)) as *const u32;
                    while unsafe { std::ptr::read_volatile(a) } == 0 && t.elapsed() < std::time::Duration::from_millis(2) {
                        std::hint::spin_loop();
                    }
                    let filled = unsafe { std::ptr::read_volatile(a) } != 0;
                    REFILL[filled as usize].fetch_add(1, Ordering::Relaxed);
                    if filled {
                        REFILL_US.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
                    }
                }
                // The displaced `cmp dword ptr [r10+rbx*4], 0` then reads ONE.
                unsafe { *(regs.add(10) as *mut u64) = (&ONE as *const u32 as u64).wrapping_sub(rbx.wrapping_mul(4)) };
            }
        }
    }
    let mut s = STATS.lock();
    if last != flip && last != 0 && !s.is_empty() {
        let line: Vec<String> = s.iter().map(|(a, n, z, h)| format!("{a:#x}: {n} reads, {z} zero, {h} held")).collect();
        let (stay, fill) = (REFILL[0].swap(0, Ordering::Relaxed), REFILL[1].swap(0, Ordering::Relaxed));
        let refill = if stay + fill > 0 {
            if mode() == 8 {
                let (lo, hi) = (SET_SEEN_IDX[0].swap(u64::MAX, Ordering::Relaxed), SET_SEEN_IDX[1].swap(0, Ordering::Relaxed));
                format!("; sampled set zeros seen lately (records {}..{}): {fill} refilled (mean {} us), {stay} still 0 after 3 ms", lo / 5, hi / 5, REFILL_US.swap(0, Ordering::Relaxed) / fill.max(1))
            } else {
                format!("; sampled holds: {fill} refilled (mean {} us), {stay} still 0 after 2 ms", REFILL_US.swap(0, Ordering::Relaxed) / fill.max(1))
            }
        } else {
            String::new()
        };
        let k: Vec<u64> = ZERO_KIND.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect();
        let w: Vec<u64> = WAITS.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect();
        let sw: Vec<u64> = SUB_WAITS.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect();
        let mut waits = if mode() >= 4 { format!("; waits for the GPU's writes: {} ({} us, {} timed out)", w[0], w[1], w[2]) } else { String::new() };
        if mode() == 7 {
            waits += &format!("; waits for the graphics CP to take up earlier submissions: {} ({} us, {} given up)", sw[0], sw[1], sw[2]);
        }
        if mode() == 9 {
            let m: Vec<u64> = MOVED.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect();
            waits += &format!("; records holding another first instance than at their last read: {} (set zero reads: {} moved, {} kept)", m[0], m[1], m[2]);
        }
        if mode() == 10 {
            let b: Vec<u64> = BACKLOG.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect();
            waits += &format!("; graphics submissions not yet run at the reads: first {}, most {}; set zero reads seen lately with a backlog {}, without {}", b[0], b[1], b[2], b[3]);
            BACKLOG[0].store(u64::MAX, Ordering::Relaxed);
        }
        crate::info!(
            "cull read: flip {last}: {}{refill}; zero records: blank {} ({} seen lately), set {} ({} seen lately){waits}",
            line.join("; "),
            k[2] + k[3],
            k[3],
            k[0] + k[1],
            k[1]
        );
        s.clear();
    }
    let i = match s.iter().position(|e| e.0 == r10) {
        Some(i) => i,
        None => {
            s.push((r10, 0, 0, 0));
            s.len() - 1
        }
    };
    s[i].1 += 1;
    s[i].2 += (v == 0) as u64;
    s[i].3 += held as u64;
}

#[cfg(test)]
mod mask_walk_tests {
    use super::*;

    #[test]
    fn mask_walk_keeps_slot_after_missing_request_and_preserves_waits() {
        let requests = [Some(1), Some(2)];
        let mut reads = Vec::new();
        let mut resolved = Vec::new();
        let masks = masks_at(
            &requests,
            0,
            mask_footprint(0).max(4),
            |addr| {
                reads.push(addr);
                (addr == 16).then_some(128)
            },
            |request, slot| resolved.push((request, slot)),
        );
        assert_eq!(resolved, [(1, 2)]);
        assert_eq!(masks, [(128, 4)]);
        assert_eq!(reads, [8, 16]);

        for (count, bytes) in [(0, 0), (1, 4), (32, 4), (33, 8), (65535, 8192)] {
            assert_eq!(mask_footprint(count), bytes);
            assert_eq!(mask_footprint(count).max(4), count.div_ceil(32).max(1) * 4);
        }
    }

    #[test]
    fn mask_walk_stop_has_its_own_budget() {
        let budget = MaskWalkBudget::new();
        let mut rows = 0;
        budget.report(0, false, false, || rows += 1);
        assert_eq!(rows, 0);
        for count in [0, 1, 33] {
            for _ in 0..=MASK_WALK_SAMPLES {
                budget.report(count, true, false, || rows += 1);
            }
        }
        assert_eq!(rows, 3 * MASK_WALK_SAMPLES);
        budget.report(0, false, true, || rows += 1);
        budget.report(1, true, true, || rows += 1);
        assert_eq!(rows, 3 * MASK_WALK_SAMPLES + 1);
    }
}

#[cfg(test)]
mod hold_assembly_tests {
    use super::*;

    const COUNTER: u64 = 0x1122_3344_5566_7788;

    fn assemble(f: impl FnOnce(&mut CodeAssembler) -> Result<(), IcedError>) -> Vec<u8> {
        let mut a = CodeAssembler::new(64).unwrap();
        f(&mut a).unwrap();
        a.assemble(0).unwrap()
    }

    #[test]
    fn native_form_assembles_through_every_caller() {
        assert!(!hold_code_with(COUNTER, false).is_empty());
        for state in [None, vector_state()] {
            for observed in [false, true] {
                assemble(|a| hold_body(a, COUNTER, observed, state, false));
            }
        }
        let compare = [0x41u8, 0x39, 0x04, 0x9a];
        let (native, _) = hold_observe_code_with(COUNTER, &compare, false).unwrap();
        let (holding, _) = hold_observe_code_with(COUNTER, &compare, true).unwrap();
        assert!(native.len() < holding.len());
    }

    #[test]
    fn native_depth_wait_assembles_without_legacy_gate() {
        let legacy_addresses = [
            &ARRAY as *const AtomicU64 as u64,
            &ARRAY_SEQ as *const AtomicU64 as u64,
            crate::gpu::exec::done_atomic_addr(),
        ];
        for state in [None, vector_state()] {
            for observed in [false, true] {
                let native = assemble(|a| hold_body(a, COUNTER, observed, state, false));
                let legacy = assemble(|a| hold_body(a, COUNTER, observed, state, true));
                let immediates = |code: &[u8]| {
                    iced_x86::Decoder::new(64, code, iced_x86::DecoderOptions::NONE)
                        .into_iter()
                        .filter(|i| i.op1_kind() == iced_x86::OpKind::Immediate64)
                        .map(|i| i.immediate64())
                        .collect::<Vec<_>>()
                };
                let native = immediates(&native);
                let legacy = immediates(&legacy);
                for addr in legacy_addresses {
                    assert!(legacy.contains(&addr));
                    assert!(!native.contains(&addr));
                }
                let wait = if observed {
                    native_depth_wait_observed as *const () as u64
                } else {
                    native_depth_wait as *const () as u64
                };
                assert!(native.contains(&wait));
            }
        }
    }

    #[test]
    fn native_depth_wait_covers_the_compared_dword() {
        let array = 0x1008a9ea10;
        let words = ARRAY_BYTES / 4;
        assert_eq!(depth_wait_range(array, 0), (array, ARRAY_BYTES));
        assert_eq!(depth_wait_range(array, words - 1), (array, ARRAY_BYTES));
        assert_eq!(depth_wait_range(array, words), (array + ARRAY_BYTES, 4));
        assert_eq!(depth_wait_range(array, u64::MAX), (array - 4, 4));
    }

    /// The fault at 8ddf5746: the old body without the hold put two labels on one instruction.
    #[test]
    fn old_body_without_the_hold_reproduces_the_label_error() {
        let mut a = CodeAssembler::new(64).unwrap();
        let built = legacy_hold_body(&mut a, COUNTER, false, None, false).and_then(|_| a.assemble(0).map(|_| ()));
        assert!(format!("{:?}", built.unwrap_err()).contains("Only one label per instruction"));
    }

    #[test]
    fn hold_form_is_byte_for_byte_the_old_body() {
        for state in [None, vector_state()] {
            for observed in [false, true] {
                let new = assemble(|a| hold_body(a, COUNTER, observed, state, true));
                let old = assemble(|a| legacy_hold_body(a, COUNTER, observed, state, true));
                assert_eq!(new, old, "observed {observed}");
            }
        }
    }

fn legacy_hold_body(a: &mut CodeAssembler, counter: u64, observed: bool, xstate: Option<VectorState>, holding: bool) -> Result<(), IcedError> {
        use iced_x86::code_asm::*;
    
        let (tab, flip, one) = hold_addrs();
        let (array, array_seq, done) = (&ARRAY as *const AtomicU64 as u64, &ARRAY_SEQ as *const AtomicU64 as u64, crate::gpu::exec::done_atomic_addr());
        let wait = if observed {
            read_wait_observed as *const () as u64
        } else {
            read_wait as *const () as u64
        };
        let mut zero = a.create_label();
        let mut done_l = a.create_label();
        let mut slow = a.create_label();
        let mut hold = a.create_label();
        if !observed {
            a.lea(rsp, ptr(rsp - 0x80))?;
        }
        a.push(rax)?;
        a.push(rcx)?;
        a.push(rdx)?;
        // The wait: nothing to do while r10 is the known array and its latest writer completed.
        a.mov(rax, array)?;
        a.cmp(r10, qword_ptr(rax))?;
        a.jne(slow)?;
        a.mov(rax, array_seq)?;
        a.mov(rax, qword_ptr(rax))?;
        a.mov(rcx, done)?;
        if observed {
            a.mov(rcx, qword_ptr(rcx))?;
            a.mov(qword_ptr(rsp + 24 + GATE_SEQ), rax)?;
            a.mov(qword_ptr(rsp + 24 + COMPLETED), rcx)?;
            a.cmp(rax, rcx)?;
        } else {
            a.cmp(rax, qword_ptr(rcx))?;
        }
        a.jbe(hold)?;
        a.set_label(&mut slow)?;
        if observed {
            a.mov(qword_ptr(rsp + 24 + DEPTH_RESULT), -1)?;
        }
        // `read_wait(r10)`: the other caller-saved registers, rbx and rbp (the stack's
        // alignment), the SSE state.
        for r in [rsi, rdi, r8, r9, r10, r11, rbx, rbp] {
            a.push(r)?;
        }
        a.mov(rbp, rsp)?;
        save_vector(a, xstate)?;
        a.mov(rdi, r10)?;
        if observed {
            a.lea(rsi, ptr(rbp + 88))?;
        }
        a.mov(rax, wait)?;
        a.call(rax)?;
        restore_vector(a, xstate)?;
        a.mov(rsp, rbp)?;
        for r in [rbp, rbx, r11, r10, r9, r8, rdi, rsi] {
            a.pop(r)?;
        }
        a.set_label(&mut hold)?;
        // The hold hands the title a static 1 for a read of 0: a default for output the GPU has not written. A native engine hands the game
        // what the GPU wrote or nothing (`live::Hooks`): no hold in a native boot.
        if holding {
            a.cmp(rbx, HOLD_LEN as i32)?;
            a.jae(done_l)?;
            // The entry: slot (r10 * HASH) >> (64 - SLOT_BITS), then the record.
            a.mov(rax, HASH)?;
            a.imul_2(rax, r10)?;
            a.shr(rax, 64 - SLOT_BITS)?;
            a.shl(rax, HOLD_BITS)?;
            a.add(rax, rbx)?;
            a.mov(rdx, tab)?;
            a.lea(rdx, ptr(rdx + rax * 8))?;
            a.mov(rcx, flip)?;
            a.mov(ecx, dword_ptr(rcx))?;
            a.mov(eax, dword_ptr(r10 + rbx * 4))?;
            if observed {
                a.mov(qword_ptr(rsp + 24 + PORT_DWORDS), 1)?;
            }
            a.test(eax, eax)?;
            a.jz(zero)?;
            // Seen: (flip << 32) | r10's low half.
            a.shl(rcx, 32)?;
            a.mov(eax, r10d)?;
            a.or(rax, rcx)?;
            a.mov(qword_ptr(rdx), rax)?;
            a.jmp(done_l)?;
            a.set_label(&mut zero)?;
            // Only a blank record (the clear's state; a culled object's record keeps its other
            // words) ...
            a.mov(eax, dword_ptr(r10 + rbx * 4 + 4))?;
            a.or(eax, dword_ptr(r10 + rbx * 4 + 8))?;
            a.or(eax, dword_ptr(r10 + rbx * 4 + 12))?;
            a.or(eax, dword_ptr(r10 + rbx * 4 + 16))?;
            if observed {
                a.mov(qword_ptr(rsp + 24 + PORT_DWORDS), 5)?;
            }
            a.jnz(done_l)?;
            // ... read non-zero lately in the same array.
            a.mov(rax, qword_ptr(rdx))?;
            a.test(rax, rax)?;
            a.jz(done_l)?;
            a.cmp(eax, r10d)?;
            a.jne(done_l)?;
            a.shr(rax, 32)?;
            a.sub(ecx, eax)?;
            a.cmp(ecx, HOLD_FLIPS as i32)?;
            a.ja(done_l)?;
            a.mov(rax, counter)?;
            a.lock().inc(qword_ptr(rax))?;
            if observed {
                a.mov(qword_ptr(rsp + 24 + HELD), 1)?;
            }
            a.mov(r10, one)?;
            a.lea(rax, ptr(rbx * 4))?;
            a.sub(r10, rax)?;
        }
        a.set_label(&mut done_l)?;
        a.pop(rdx)?;
        a.pop(rcx)?;
        a.pop(rax)?;
        if !observed {
            a.lea(rsp, ptr(rsp + 0x80))?;
        }
        Ok(())
    }
}
